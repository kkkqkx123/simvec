use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::Arc;

use parking_lot::Mutex;

use crate::error::{Result, VectorSearchError};
use crate::metrics::Metrics;
use crate::storage::multi_arena::MultiArena;
use crate::storage::point_blobs::BlobRef;
use crate::storage::postings::Postings;
use crate::storage::segmented_blobs::{SegmentedBlobs, DEFAULT_SEGMENT_BYTES};
use crate::storage::spaces_meta::{
    self, DtypeParams, SpaceMeta, SpacesManifest, DEFAULT_SEGMENT_SLOTS,
};
use crate::storage::{snapshot, CollectionLock, Generation, IdMap, Wal, WalRecord, WalTxn};
use crate::types::{Payload, PointId, VectorData};

use super::{Inner, KindMeta, KindPoint, KindSnapshot, KindSnapshotPoint, KindStore};

/// File holding the append-only point vectors inside each segment directory.
const BLOBS_FILE: &str = "points.bin";
/// File holding the append-only JSON payloads inside each segment directory.
const PAYLOADS_FILE: &str = "payloads.bin";
/// Directory holding the persisted sparse postings (space-scoped).
const POSTINGS_DIR: &str = "postings";
/// Space name used by single-space kind collections.
const KIND_SPACE: &str = "";

/// State staged for a compacted generation, kept out of the serving store
/// until the manifest is published.
struct StagedKindState {
    points: Vec<Option<KindPoint>>,
    reverse: IdMap,
    norms: HashMap<u32, f32>,
    blobs_len: u64,
    arena_slots: u64,
    payloads_len: u64,
}

mod compaction;
mod layout;
mod open;
mod payload;
mod replay;
mod spaces;
mod status;

use layout::*;
