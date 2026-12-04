use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::Arc;

use parking_lot::Mutex;

use crate::error::{Result, VectorSearchError};
use crate::index::VectorAccess;
use crate::metrics::Metrics;
use crate::storage::multi_arena::MultiArena;
use crate::storage::point_blobs::BlobRef;
use crate::storage::postings::Postings;
use crate::storage::segmented_blobs::{SegmentedBlobs, DEFAULT_SEGMENT_BYTES};
use crate::storage::spaces_meta::{
    self, DtypeParams, SpaceMeta, SpacesManifest, DEFAULT_SEGMENT_SLOTS,
};
use crate::storage::{snapshot, CollectionLock, Generation, IdMap, Wal, WalRecord, WalTxn};
use crate::types::{
    CollectionConfig, Payload, PointId, VectorData, VectorKind, VectorSpaceConfig, VectorView,
};

use super::{
    Inner, NamedMeta, NamedPoint, NamedSnapshot, NamedSnapshotPoint, NamedSpaceMeta, NamedStore,
};

/// File holding the append-only point vectors inside each segment directory.
const BLOBS_FILE: &str = "points.bin";
/// File holding the append-only JSON payloads inside each segment directory.
const PAYLOADS_FILE: &str = "payloads.bin";
/// Directory holding the per-space postings.
const POSTINGS_DIR: &str = "postings";
/// Reserved directory holding the JSON payload stream. Vector bytes live in
/// each declared space's own `segments/` tree.
const PAYLOAD_SPACE: &str = "_payloads";

/// State staged for a compacted generation.
struct StagedNamedState {
    points: Vec<Option<NamedPoint>>,
    reverse: IdMap,
    norms: HashMap<String, HashMap<u32, f32>>,
    blob_lens: Vec<(String, u64)>,
    arena_lens: Vec<(String, u64)>,
    arena_slots: Vec<(String, u64)>,
    payloads_len: u64,
    /// Per dense-ANN space: the new generation's slots carrying it, ascending.
    /// Same definition `rebuild_ann` derives, computed once here so the graph
    /// migration and the later rebuild cannot disagree.
    live_slots: BTreeMap<String, Vec<u32>>,
    /// Graphs already migrated onto the new slot numbering. A space listed
    /// here is adopted instead of rebuilt; anything absent falls back to a
    /// full rebuild from the authoritative column.
    remapped_ann: BTreeMap<String, crate::index::HnswIndex>,
    /// Field indexes rebuilt from the staged payloads and already persisted
    /// into the staged generation. `None` when the collection declares none.
    payload_indexes: Option<crate::storage::PayloadIndexManager>,
}

/// Slot table copied out of [`Inner`] for the staging phase.
///
/// `NamedPoint` stores its payload inline, so this copies the payload values
/// too — that is the price of releasing `inner` and keeping reads served. It is
/// still pure memory work: no I/O, no parsing, no re-encoding.
struct CompactionPlan {
    points: Vec<Option<NamedPoint>>,
    norms: HashMap<String, HashMap<u32, f32>>,
    /// Live rows at plan time. Checked against `inner` before publishing.
    live_count: u64,
    /// Next LSN at plan time. Checked against `inner` before publishing.
    next_lsn: u64,
}

#[cfg(test)]
mod stage_probe {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    /// Whether *some* compaction is between plan and publish. Global rather
    /// than thread-local because the observation is cross-thread by nature:
    /// a reader must be able to tell that the compactor is staging. Bumped
    /// into an epoch as well so a test can wait for a transition instead of
    /// sleeping.
    static STAGE_ACTIVE: AtomicBool = AtomicBool::new(false);
    static STAGE_EPOCH: AtomicU64 = AtomicU64::new(0);

    pub(crate) fn enter() {
        STAGE_ACTIVE.store(true, Ordering::Release);
        STAGE_EPOCH.fetch_add(1, Ordering::AcqRel);
    }

    pub(crate) fn leave() {
        STAGE_ACTIVE.store(false, Ordering::Release);
    }

    pub(crate) fn active() -> bool {
        STAGE_ACTIVE.load(Ordering::Acquire)
    }

    pub(crate) fn epoch() -> u64 {
        STAGE_EPOCH.load(Ordering::Acquire)
    }
}

#[cfg(test)]
pub(crate) fn compaction_stage_active() -> bool {
    stage_probe::active()
}

#[cfg(test)]
pub(crate) fn compaction_stage_epoch() -> u64 {
    stage_probe::epoch()
}

#[cfg(test)]
static STAGE_PAUSE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Hold the staging phase open for `ms` milliseconds (test only).
///
/// The "reads are served while staging" assertion must not depend on how fast a
/// machine stages, so the test extends the window artificially instead of
/// hoping the data volume is big enough.
#[cfg(test)]
pub(crate) fn set_stage_pause_ms(ms: u64) {
    STAGE_PAUSE_MS.store(ms, std::sync::atomic::Ordering::Release);
}

#[cfg(test)]
fn stage_pause() {
    let ms = STAGE_PAUSE_MS.load(std::sync::atomic::Ordering::Acquire);
    if ms > 0 {
        std::thread::sleep(std::time::Duration::from_millis(ms));
    }
}

/// Brackets the staging phase and carries the plan's invariants into publish.
struct PlanGuard {
    live_count: u64,
    next_lsn: u64,
}

impl PlanGuard {
    fn new(plan: &CompactionPlan) -> Self {
        #[cfg(test)]
        stage_probe::enter();
        Self {
            live_count: plan.live_count,
            next_lsn: plan.next_lsn,
        }
    }

    /// Leaves the staging window. `publish` re-checks `live_count`/`next_lsn`
    /// against `inner` before it publishes anything.
    fn finish(&self) {
        #[cfg(test)]
        stage_probe::leave();
    }
}

impl Drop for PlanGuard {
    fn drop(&mut self) {
        self.finish();
    }
}

mod compaction;
mod layout;
mod open;
mod payload;
mod replay;
mod spaces;
mod status;

use layout::*;
