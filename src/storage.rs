//! Per-collection storage assembly.
//!
//! A collection root contains `generation.bin`, the shared `wal/`, and a
//! type marker. The published `generations/g<id>/` directory holds `meta.bin`
//! plus one physical segment directory per slot range:
//! - `segments/<start>/vectors.bin`   dense row-major f32 for this segment
//! - `segments/<start>/keys.bin`      local offset -> point id directory
//! - `segments/<start>/tombstones.bin` deleted flags (survive WAL truncation)
//! - `segments/<start>/id_tracker.bin` authoritative id -> offset directory + versions
//! - `segments/<start>/payloads_store/` block-based payload storage (tracker + pages)
//! - `segments.json`                  segment boundaries, counts and persisted lsns
//!
//! The id directory lives in the per-segment trackers; there is no
//! whole-generation snapshot file. The generation manifest is the commit
//! point; compaction stages a whole
//! new generation and publishes it by replacing that manifest.
//!
//! Readers snapshot the mmap-backed `ArcSwap` views and scan without the
//! store lock. Mutations go through the commit queue
//! ([`CollectionStore::apply_txn`]): one short write-lock critical section
//! assigns the lsn and the slots, the queue worker flushes the whole backlog
//! with a single WAL fsync and then applies it in lsn order, and the caller
//! returns only once its transaction is applied. A crash at any point
//! recovers by idempotent replay in log order — which rebuilds exactly the
//! slot numbering the live store used, because reserve and replay walk the
//! log in the same order.
//!
//! This module hosts the store type itself plus its lifecycle and
//! mutation/read paths; orthogonal concerns live in sibling modules:
//! - [`queue`]       commit queue: group commit plus the single applier
//! - [`tombstones`]   lock-free tombstone table
//! - [`compaction`]   physical tombstone reclamation
//! - [`index_lifecycle`]  ANN index load/build/publish/drop
//! - [`search`]       exact scan and ANN search execution

mod compaction;
mod data_files;
mod directory;
pub(crate) mod fault;
mod filter_bitmap;
pub(crate) mod generation;
mod id_map;
mod index_lifecycle;
mod keys;
mod meta;
pub(crate) mod multi_arena;
mod payload_index;
mod payload_key;
pub(crate) mod payload_store;
pub(crate) mod point_blobs;
pub(crate) mod postings;
pub(crate) mod quant;
mod queue;
mod search;
mod segment_hnsw;
mod segment_ivf;
pub(crate) mod segment_payloads;
pub(crate) mod segmented_blobs;
pub(crate) mod segments;
pub(crate) mod snapshot;
pub(crate) mod space_ann;
pub(crate) mod space_quant;
pub(crate) mod spaces_meta;
mod tombstones;
pub(crate) mod vectors;
mod wal;
mod wal_ack;

mod store_maintenance;
mod store_open;
mod store_payload;
mod store_read;
mod store_write;

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Weak};

use arc_swap::ArcSwap;
use memmap2::Mmap;
use parking_lot::{Mutex, RwLock};

pub(crate) use generation::{CollectionLock, Generation};
pub(crate) use meta::Meta;
pub(crate) use payload_index::PayloadIndexManager;
pub(crate) use segment_payloads::SegmentPayloadStore;
pub use snapshot::{restore_snapshot, verify_snapshot, SnapshotInfo};
pub(crate) use tombstones::TombstoneBits;
pub use wal::{Wal, WalPoint, WalRecord, WalTxn, DEFAULT_SEGMENT_BYTES};
pub(crate) use wal_ack::{WalAckPinGuard, WalAckPins};

use self::data_files::DataFiles;
use self::filter_bitmap::FilterBitmap;
pub(crate) use self::id_map::IdMap;
use self::keys::Keys;
use self::quant::QuantStore;
use self::queue::CommitQueue;
use self::snapshot::{copy_snapshot_file, SnapshotFileSink, WalCopy};
use self::vectors::Vectors;

use crate::error::{Result, VectorSearchError};
use crate::metrics::Metrics;
use crate::types::{IvfConfig, Payload, PointId, StorageConfig};

// Storage tuning (WAL checkpoint size, compaction threshold, meta save
// interval, payload page geometry) lives in `types::StorageConfig` and is
// supplied by the engine when a collection is opened or created.

/// Touch every page of a memory mapping so a cached placement primes the
/// page cache on open. Strided reads fault pages in without pulling the
/// whole file through the CPU; the accumulation keeps the reads from being
/// optimized away. Portable across targets, unlike an OS-specific prefetch
/// flag.
pub(crate) fn warm_mmap(mapping: &Mmap) {
    let mut probe = 0u64;
    let mut offset = 0;
    while offset < mapping.len() {
        probe = probe.wrapping_add(mapping[offset] as u64);
        offset += 4096;
    }
    std::hint::black_box(probe);
}

/// In-memory mutable state, guarded by the store's `RwLock`.
struct StoreInner {
    meta: Meta,
    /// Live id directory of the appendable tail and recently touched ids.
    /// Frozen segments serve their ids from [`segments::ColdIdTracker`]
    /// views below instead of resident hash entries; every lookup consults
    /// the hot map first so a rewritten id is never shadowed by its retired
    /// frozen entry.
    reverse: IdMap,
    /// Frozen-segment id directories, sorted by segment start. Built from
    /// the per-segment trackers at open, extended at every checkpoint
    /// publish for newly frozen segments, and rebuilt by compaction.
    /// Overwrites and deletes retire entries in place; the views stay
    /// consistent without a rebuild because frozen segments never take
    /// point writes.
    cold: Vec<segments::ColdIdTracker>,
    /// Ids reserved by the commit queue's reserve step for transactions that
    /// are not applied yet. Presence only — slot numbers are assigned at
    /// apply time in log order, so live and replay derive identical numbers
    /// by construction. An id stays here from reserve until the applier
    /// publishes it, letting a concurrent transaction upserting the same id
    /// share the forthcoming slot instead of counting a second one.
    reserved: IdMap<()>,
    /// Next log sequence number to hand out. Initialized above the water mark
    /// replayed at open, so a replayed record can never collide with a new
    /// one.
    next_lsn: u64,
    /// IVF configuration for `Ivf` collections. Mirrors the persisted
    /// `meta.index`; the engine may still override it at runtime via
    /// [`CollectionStore::set_ivf_config`].
    ivf_config: Option<IvfConfig>,
    /// Last measured drift ratio, exposed via `CollectionInfo`.
    last_drift_ratio: Option<f64>,
    /// Last applied lsn for every known id, including deleted ids. A
    /// replayed record older than its id's water mark is dropped instead of
    /// overwriting newer state with a resurrected WAL segment.
    versions: IdMap<u64>,
    /// Slot-indexed pre-filter bitmap for equality payload conditions.
    filter_bitmap: FilterBitmap,
    /// Declared per-field payload indexes (MapIndex / NumericIndex).
    payload_indexes: PayloadIndexManager,
    /// Highest applied LSN per dense segment index. Advanced on every
    /// applied batch for the segments its slots touch; drives the flush
    /// water mark without a global stop-the-world pass.
    segment_applied: Vec<u64>,
    /// Highest durable LSN per dense segment index. Advanced by checkpoint
    /// once the segment files covering it are synced; the WAL ack is the
    /// minimum over all segments, clamped by live pins.
    segment_persisted: Vec<u64>,
    /// Scan hint for reclaiming dead slots of the appendable tail. Not
    /// persisted: it is derived state, rebuilt identically by WAL replay, and
    /// reset at every durable boundary (open, checkpoint, compaction) so live
    /// and replay never diverge on a slot number.
    free_cursor: u32,
    /// True while [`CollectionStore::replay_wal`] runs. Replay rebuilds the
    /// state the log already produced, so an upsert of a known id writes back
    /// into its own slot instead of appending a new one.
    replaying: bool,
}

impl StoreInner {
    /// Ensure per-segment water marks cover `segment_count` segments.
    pub(super) fn ensure_segment_len(&mut self, segment_count: usize) {
        if self.segment_applied.len() < segment_count {
            self.segment_applied.resize(segment_count, 0);
        }
        if self.segment_persisted.len() < segment_count {
            self.segment_persisted.resize(segment_count, 0);
        }
    }

    /// Live slot for `id`: hot tail map first, then frozen cold views. The
    /// hot map always wins so a rewritten id is never shadowed by its
    /// retired frozen entry.
    pub(super) fn lookup_slot(&self, id: &PointId) -> Option<u32> {
        if let Some(slot) = self.reverse.get(id) {
            return Some(slot);
        }
        self.cold.iter().find_map(|c| c.find_id(id))
    }

    /// Highest water mark for `id`, including retired frozen entries.
    pub(super) fn lookup_version(&self, id: &PointId) -> Option<u64> {
        if let Some(version) = self.versions.get_value(id) {
            return Some(version);
        }
        self.cold.iter().find_map(|c| c.version_id(id))
    }

    /// Largest numeric id held by any frozen segment, including retired
    /// entries. A greater numeric id can skip every cold scan: it is
    /// provably absent from all frozen views, and the hot maps decide alone.
    pub(super) fn frozen_numeric_max(&self) -> Option<u64> {
        self.cold.iter().filter_map(|c| c.max_numeric()).max()
    }

    /// Whether `id` is known live in either directory side.
    pub(super) fn contains_id(&self, id: &PointId) -> bool {
        self.reverse.contains_key(id) || self.cold.iter().any(|c| c.find_id(id).is_some())
    }

    /// Remove a live id, retiring its frozen entry when it lives in a cold
    /// segment. Returns the freed slot, if the id was live.
    pub(super) fn remove_id(&mut self, id: &PointId) -> Option<u32> {
        if let Some(slot) = self.reverse.remove(id) {
            return Some(slot);
        }
        self.cold.iter().find_map(|c| c.mark_free(id))
    }

    /// Directory snapshot for compaction planning: hot entries plus cold
    /// views, with hot shadowing stale cold entries that a flush race left
    /// behind (they converge at the next checkpoint refresh).
    pub(super) fn directory_snapshot(&self) -> Vec<segments::TrackerPoint> {
        let mut hot_ids = std::collections::HashSet::new();
        let mut out = Vec::with_capacity(self.versions.len() + self.cold.len());
        for (id, version) in self.versions.iter() {
            hot_ids.insert(id.clone());
            match self.reverse.get(&id) {
                Some(slot) => out.push((id.to_string(), slot, version, 0, false)),
                None => out.push((id.to_string(), 0, 0, version, true)),
            }
        }
        for cold in &self.cold {
            for entry in cold.dir_entries() {
                if hot_ids.contains(&entry.id) {
                    continue;
                }
                out.push((
                    entry.id.to_string(),
                    entry.offset + cold.start,
                    entry.point_lsn,
                    entry.delete_lsn,
                    entry.free,
                ));
            }
        }
        out
    }

    /// Live slots held by the cold views, for open-time filter/index
    /// registration without re-reading payload files.
    pub(super) fn cold_live_slots(&self) -> Vec<u32> {
        self.cold.iter().flat_map(|c| c.live_slots()).collect()
    }

    /// Live ids across both directory sides. Used by replay to reconcile
    /// `meta.live_count` instead of trusting it.
    pub(super) fn live_id_count(&self) -> u64 {
        self.reverse.len() as u64 + self.cold.iter().map(|c| c.live_len() as u64).sum::<u64>()
    }

    /// Extend the cold views from the published per-segment trackers for
    /// every frozen segment that has none yet, draining hot entries whose
    /// tracker entry agrees (same live slot). Hot entries a flush race
    /// left newer than their tracker stay hot and shadow the stale cold
    /// entry until the next refresh converges them.
    ///
    /// Runs at open (before WAL replay), at checkpoint publish and after
    /// compaction commit. Frozen slots are never written by live traffic,
    /// so a drained entry cannot go stale behind the view.
    pub(super) fn refresh_cold_views(
        &mut self,
        dir: &std::path::Path,
        generation: u64,
    ) -> Result<()> {
        let segment_slots = self.meta.segment_slots;
        if segment_slots == 0 {
            return Ok(());
        }
        let frozen_end = segments::immutable_end(self.meta.next_slot, segment_slots);
        let mut start = 0u32;
        while (start as u64) < frozen_end as u64 {
            if !self.cold.iter().any(|c| c.start == start) {
                if let Some(entries) = segments::read_one_tracker(dir, generation, start)? {
                    for entry in &entries {
                        if entry.free {
                            continue;
                        }
                        let id = PointId::from(entry.id.as_str());
                        if self.reverse.get(&id) == Some(start + entry.offset) {
                            self.reverse.remove(&id);
                            self.versions.remove_value(&id);
                        }
                    }
                    let view = segments::ColdIdTracker::build(start, entries);
                    // An empty tracker carries no ids; skip the view so the
                    // cold list only names segments with directory content.
                    if view.is_empty() {
                        continue;
                    }
                    let position = self
                        .cold
                        .iter()
                        .position(|c| c.start > start)
                        .unwrap_or(self.cold.len());
                    self.cold.insert(position, view);
                }
            }
            start += segment_slots;
        }
        Ok(())
    }

    /// Minimum durable LSN over all tracked segments, or the generation
    /// water mark when no segment has been tracked yet.
    pub(super) fn min_persisted(&self, fallback: u64) -> u64 {
        if self.segment_persisted.is_empty() {
            return fallback;
        }
        self.segment_persisted
            .iter()
            .copied()
            .min()
            .unwrap_or(fallback)
    }
}

thread_local! {
    /// True on the commit-queue worker thread: joining itself in `Drop` would
    /// deadlock, so shutdown skips the join there.
    static COMMIT_WORKER: Cell<bool> = const { Cell::new(false) };
    /// True while the worker applies a batch. `apply_txn` must never run on
    /// that thread: the worker is the only applier, so waiting for its own
    /// batch would deadlock.
    static APPLYING: Cell<bool> = const { Cell::new(false) };
}

fn set_applying(value: bool) {
    APPLYING.with(|applying| applying.set(value));
}

fn is_commit_worker() -> bool {
    COMMIT_WORKER.with(|worker| worker.get())
}

fn set_commit_worker(value: bool) {
    COMMIT_WORKER.with(|worker| worker.set(value));
}

/// Guard the invariant that the apply path never enqueues a transaction.
fn assert_not_applying() {
    debug_assert!(
        !APPLYING.with(|applying| applying.get()),
        "the commit-queue apply path must not enqueue transactions"
    );
}

/// A single opened collection.
pub struct CollectionStore {
    dir: PathBuf,
    /// Cross-process single-writer lock on `dir`, shared by in-process handles.
    _dir_lock: CollectionLock,
    /// Set when a generation manifest was published but the in-memory
    /// switch did not finish. The collection stays readable but refuses
    /// further mutations until it is reopened from the published manifest.
    generation_poisoned: AtomicBool,
    /// Published generation. Its lsn bounds every WAL replay.
    generation: RwLock<Generation>,
    /// File-backed handles of the published generation, swapped as a unit.
    files: ArcSwap<DataFiles>,
    /// Engine-level storage tuning this collection was opened with. Sourced
    /// from [`StorageConfig`]; never persisted per collection.
    storage: StorageConfig,
    inner: RwLock<StoreInner>,
    wal: Wal,
    /// Live WAL acknowledge pins. Snapshots and copies pin the log before
    /// capturing files so a concurrent checkpoint cannot unlink the segments
    /// they still need. Truncation always clamps to the lowest pin.
    wal_pins: WalAckPins,
    /// Commit queue: group commit for the WAL plus the single applier thread.
    /// Shared with that thread, which observes the store through a weak
    /// reference so a dropped collection is never kept alive by it.
    queue: Arc<CommitQueue>,
    /// Weak self-reference, so the commit-queue worker can observe the store
    /// without keeping it alive past the last user.
    self_weak: Weak<CollectionStore>,
    /// Slots inserted while no index was published and a build was in
    /// flight; drained into the index on publish so probe search never
    /// misses them. A mutex-guarded queue: `register_slot` runs under the
    /// store write lock per point, and cloning an `ArcSwap` snapshot on every
    /// push made bulk inserts quadratic in the pending backlog.
    pending: Mutex<Vec<u32>>,
    /// Serializes index build/drain vs compaction. Lock order:
    /// build_mutex or compact_mutex (never both held simultaneously).
    build_mutex: Mutex<()>,
    compact_mutex: Mutex<()>,
    /// Set while an index build is in flight (routes inserts to `pending`).
    building: AtomicBool,
    /// Bulk-load window opened by the caller around a large insert run.
    /// While set, fresh slots stay in `pending` without incremental graph
    /// inserts and post-mutation maintenance scheduling is skipped; the
    /// caller closes the window before draining and building.
    bulk_loading: AtomicBool,
    /// Compaction invalidated a published index and a rebuild should be
    /// scheduled by the engine maintenance worker.
    needs_rebuild: AtomicBool,
    /// Monotonic counter bumped on every applied mutation batch. Compaction
    /// uses it to detect that no write raced its temp-file rewrite phase, so
    /// the commit can swap the files without re-validating every slot.
    mutations: AtomicU64,
    /// Tombstones added since the last whole-store HNSW repair.
    hnsw_tombstones_pending: AtomicU64,
    /// Segment flushes since open, counted per segment.
    #[cfg(test)]
    segment_flushes: AtomicU64,
    /// Last failed maintenance flush. Reads and writes continue; the WAL
    /// watermark stays put until a later flush succeeds.
    maintenance_error: Mutex<Option<String>>,
    /// Maintenance failures observed on this handle. Clearing the message
    /// keeps the count and timestamp so flapping stays visible.
    maintenance_error_count: AtomicU64,
    /// Unix millis of the last maintenance failure, 0 when none observed.
    last_maintenance_error_unix_ms: AtomicU64,
    /// Transactions since the last meta.bin save. Used to amortize fsync
    /// cost; the WAL guarantees crash safety independently.
    txns_since_last_save: AtomicU64,
    /// Microseconds the last checkpoint held the queue gate. The gated
    /// section is publication only: tracker renames plus small metadata
    /// writes (`meta.bin`, indexes, generation lsn, the log marker). Those
    /// metadata writes still fsync, so this is bounded by the in-flight
    /// drain and a handful of small fsyncs — milliseconds, not microseconds
    /// — and `truncate_through` runs after the gate reopens. A jump into the
    /// seconds range means a data-segment flush was moved back inside the
    /// gate, which is the regression this counter exists to catch.
    last_gate_wait_us: AtomicU64,
    /// In-flight index build progress: slots incorporated so far / total
    /// slots targeted. Reset at build start, finalized at completion;
    /// surfaced through [`crate::types::IndexInfo`].
    build_inserted: AtomicU64,
    build_points_total: AtomicU64,
    /// Operational metrics (counters and latency histograms), wait-free.
    metrics: Arc<Metrics>,
}

impl CollectionStore {
    /// Load the published file set as one guard. Read passes must keep the
    /// guard alive until every derived view has been captured.
    fn data(&self) -> arc_swap::Guard<Arc<DataFiles>> {
        self.files.load()
    }

    /// Owned handle for mutations, which run under the store write lock and
    /// therefore cannot race a generation swap.
    fn data_arc(&self) -> Arc<DataFiles> {
        self.files.load_full()
    }

    /// Directory holding the currently published generation's data files.
    pub fn data_dir(&self) -> PathBuf {
        self.data_arc().dir.clone()
    }

    /// Open or close the bulk-load window around a large insert run.
    pub fn set_bulk_loading(&self, enabled: bool) {
        self.bulk_loading.store(enabled, AtomicOrdering::Relaxed);
    }

    /// Whether the bulk-load window is currently open.
    pub fn is_bulk_loading(&self) -> bool {
        self.bulk_loading.load(AtomicOrdering::Relaxed)
    }

    /// Copy the serving generation and every surviving WAL segment into
    /// `dest`, with a checksummed manifest.
    ///
    /// The maintenance lock and the queue gate are held for the whole copy: no
    /// checkpoint can truncate the log, no compaction can swap the generation
    /// and no config write can replace `meta.bin` while files are being read.
    /// The store read lock is not taken, because the copy reads the file tree
    /// only. A WAL acknowledge pin covers the same window, so no segment being
    /// copied can be unlinked. Because the copied WAL is complete, the
    /// manifest's replay floor pins a self-consistent restore point.
    pub fn snapshot_to(&self, dest: impl AsRef<Path>) -> Result<SnapshotInfo> {
        self.snapshot_capture(None, dest)
    }

    /// Take a snapshot that reuses unchanged files from a verified base
    /// snapshot. Reuse is a hard link: the destination remains a complete,
    /// self-contained directory tree, but only changed files are copied.
    /// Every candidate is checked by generation, length and CRC before it is
    /// linked, so a rewritten file can never be mistaken for an old one.
    pub fn snapshot_to_incremental(
        &self,
        base: impl AsRef<Path>,
        dest: impl AsRef<Path>,
    ) -> Result<SnapshotInfo> {
        let base = base.as_ref();
        let base_info = snapshot::verify_snapshot(base)?;
        self.snapshot_capture(Some((base, base_info)), dest)
    }

    fn snapshot_capture(
        &self,
        base: Option<(&Path, SnapshotInfo)>,
        dest: impl AsRef<Path>,
    ) -> Result<SnapshotInfo> {
        self.snapshot_capture_inner(base, dest.as_ref(), |_| {})
    }

    fn snapshot_capture_inner(
        &self,
        base: Option<(&Path, SnapshotInfo)>,
        dest: &Path,
        on_copy: impl FnOnce(&Self),
    ) -> Result<SnapshotInfo> {
        if dest.exists() {
            return Err(VectorSearchError::InvalidConfig(format!(
                "snapshot destination {} already exists",
                dest.display()
            )));
        }
        self.ensure_not_poisoned()?;
        let _maintenance = self.compact_mutex.lock();
        let _gate = self.queue.quiesce();
        // The copy reads the file tree only. Compaction, checkpoint and index
        // builds all take `compact_mutex` first and the gate has stopped the
        // applier, so the tree stays stable without the store read lock.
        let generation = self.generation.read().clone();
        let pin = self.pin_wal_ack(generation.lsn());
        pin.set(generation.lsn());
        debug_assert_eq!(pin.version(), generation.lsn());
        let _pin = pin;

        std::fs::create_dir_all(dest)?;
        let mut files = Vec::new();
        let mut reused_files = 0;
        let mut sink = SnapshotFileSink {
            files: &mut files,
            reused: &mut reused_files,
        };
        let mut copy = |src: &Path, rel: &str| -> Result<()> {
            copy_snapshot_file(
                src,
                dest,
                rel,
                generation.id(),
                base.as_ref(),
                &mut sink,
                None,
            )
        };
        copy(&self.dir.join("generation.bin"), "generation.bin")?;
        on_copy(self);
        let generation_rel = format!("{}/g{:020}", generation::GENERATIONS_DIR, generation.id());
        copy(&generation.path(), &generation_rel)?;
        drop(copy);
        // The log file is copied to its valid prefix and bound to the
        // current generation id like every other file.
        let wal_dir = self.dir.join("wal");
        let valid_end = self.wal.valid_range().map(|(_, end)| end).unwrap_or(0);
        let wal_copy = WalCopy {
            root: &wal_dir,
            valid_end,
        };
        copy_snapshot_file(
            &wal_dir,
            dest,
            "wal",
            generation.id(),
            base.as_ref(),
            &mut sink,
            Some(&wal_copy),
        )?;

        let info = SnapshotInfo {
            version: snapshot::SNAPSHOT_FORMAT_VERSION,
            generation: generation.id(),
            lsn: generation.lsn(),
            reused_files,
            files,
        };
        snapshot::write_info(&dest.join(snapshot::SNAPSHOT_MANIFEST_FILE), &info)?;
        generation::sync_tree(dest)?;
        Ok(info)
    }

    /// Test-only: `snapshot_to` with `probe` invoked inside the copy window.
    #[cfg(test)]
    pub(crate) fn snapshot_with_probe(
        &self,
        dest: impl AsRef<Path>,
        probe: impl FnOnce(&Self),
    ) -> Result<SnapshotInfo> {
        self.snapshot_capture_inner(None, dest.as_ref(), probe)
    }

    /// Whether a generation publish left the in-memory switch unfinished.
    /// Such a collection stays readable but must be reopened before more
    /// writes are accepted.
    pub fn is_poisoned(&self) -> bool {
        self.generation_poisoned.load(AtomicOrdering::Acquire)
    }

    fn ensure_not_poisoned(&self) -> Result<()> {
        if self.is_poisoned() {
            return Err(VectorSearchError::Internal(format!(
                "collection {} must be reopened after an interrupted generation publish",
                self.dir.display()
            )));
        }
        Ok(())
    }

    /// Last maintenance failure, used by the public maintenance status.
    pub fn maintenance_error(&self) -> Option<String> {
        self.maintenance_error.lock().clone()
    }

    /// Maintenance failures observed on this handle.
    pub fn maintenance_error_count(&self) -> u64 {
        self.maintenance_error_count
            .load(AtomicOrdering::Relaxed)
    }

    /// Unix millis of the last maintenance failure, 0 when none observed.
    pub fn last_maintenance_error_unix_ms(&self) -> u64 {
        self.last_maintenance_error_unix_ms
            .load(AtomicOrdering::Relaxed)
    }

    pub(crate) fn record_maintenance_error(&self, error: &str) {
        *self.maintenance_error.lock() = Some(error.to_string());
        self.maintenance_error_count
            .fetch_add(1, AtomicOrdering::Relaxed);
        self.last_maintenance_error_unix_ms
            .store(crate::metrics::unix_ms_now(), AtomicOrdering::Relaxed);
        tracing::warn!(error, collection_dir = %self.dir.display(), "segment flush failed");
    }

    pub(crate) fn clear_maintenance_error(&self) {
        *self.maintenance_error.lock() = None;
    }

    /// Durable segment water marks and the last maintenance failure.
    pub fn maintenance_status(&self) -> crate::types::MaintenanceStatus {
        let quota_used = self.memory_estimate();
        let inner = self.inner.read();
        let error = self.maintenance_error();
        let segment_slots = inner.meta.segment_slots;
        let segments = if segment_slots == 0 {
            Vec::new()
        } else {
            (0..inner.segment_persisted.len())
                .map(|index| crate::types::SegmentDurability {
                    start: index as u32 * segment_slots,
                    applied_lsn: inner
                        .segment_applied
                        .get(index)
                        .copied()
                        .unwrap_or(inner.meta.last_applied_txn),
                    persisted_lsn: inner.segment_persisted[index],
                })
                .collect()
        };
        crate::types::MaintenanceStatus {
            healthy: error.is_none(),
            persisted_lsn: inner.min_persisted(inner.meta.last_applied_txn),
            wal_blob_bytes: self.wal.blob_bytes(),
            wal_bytes: self.wal.appended_bytes(),
            gate_wait_ms: self.last_gate_wait_us.load(AtomicOrdering::Relaxed) / 1000,
            error,
            maintenance_error_count: self
                .maintenance_error_count
                .load(AtomicOrdering::Relaxed),
            last_maintenance_error_unix_ms: self
                .last_maintenance_error_unix_ms
                .load(AtomicOrdering::Relaxed),
            segments,
            by_space: std::collections::BTreeMap::new(),
            quota_used_bytes: quota_used,
            quota_soft_bytes: inner.meta.soft_bytes,
            quota_hard_bytes: inner.meta.max_bytes,
            quota_soft_exceeded: inner.meta.soft_bytes.is_some_and(|soft| quota_used > soft),
        }
    }

    /// Pin the WAL acknowledge at `version` for the lifetime of the guard.
    /// Callers capture files first under the pin, then release it.
    pub(crate) fn pin_wal_ack(&self, version: u64) -> WalAckPinGuard {
        self.wal_pins.pin(version)
    }

    /// Test-only: lowest live pin.
    #[cfg(test)]
    pub(crate) fn lowest_wal_pin(&self) -> Option<u64> {
        self.wal_pins.lowest()
    }

    /// Truncate the WAL through `watermark`, clamped by live pins.
    ///
    /// A live pin at or below the watermark holds the truncate back to just
    /// below that pin, so a snapshot or copy window keeps the segments it
    /// still reads. A clamped value of zero truncates nothing.
    pub(crate) fn truncate_wal_through(&self, watermark: u64) -> Result<()> {
        let effective = self.wal_pins.clamp(watermark);
        if effective == 0 && watermark != 0 {
            return Ok(());
        }
        self.wal.truncate_through(effective)
    }

    /// Snapshot-facing view of the flush water mark: the minimum durable
    /// LSN over all segments, clamped by live pins.
    pub fn durable_wal_floor(&self) -> u64 {
        let inner = self.inner.read();
        let floor = inner.min_persisted(inner.meta.last_applied_txn);
        self.wal_pins.clamp(floor)
    }

    /// Per-segment live/tombstone accounting for the current generation.
    pub(crate) fn segment_entries(&self) -> Vec<segments::SegmentEntry> {
        let inner = self.inner.read();
        let tombstones = self.data_arc().tombstones.load();
        let fallback = inner.meta.last_applied_txn;
        let next_slot = inner.meta.next_slot;
        let segment_slots = inner.meta.segment_slots;
        segments::derive_entries(
            next_slot,
            segment_slots,
            |s| tombstones.bit(s),
            |index| {
                (
                    inner
                        .segment_applied
                        .get(index)
                        .copied()
                        .unwrap_or(fallback),
                    inner
                        .segment_persisted
                        .get(index)
                        .copied()
                        .unwrap_or(fallback),
                )
            },
        )
    }

    /// Starts of frozen segments whose garbage ratio meets `threshold`.
    /// When the engine tuning carries a vacuum minimum, segments holding
    /// fewer vectors (live plus tombstoned) than that bound stay out even
    /// when their ratio is high; `None` keeps the historical ratio-only
    /// selection.
    pub(crate) fn segments_needing_compaction(&self, threshold: f64) -> Vec<u32> {
        segments::select_for_compaction(
            &self.segment_entries(),
            threshold,
            self.storage.vacuum_min_vectors,
        )
    }

    /// Prime the page cache with the vector columns and quantization codes
    /// when their placement requests it. Runs once at the end of open;
    /// fresh files are already hot from writing, and cold placements keep
    /// faulting on first use so large rarely queried collections never pay
    /// an open-time stall. Graph files stay heap-resident by construction
    /// and need no warming here.
    pub(crate) fn prefetch_if_cached(&self) {
        let (vector_cached, quant_cached) = {
            let inner = self.inner.read();
            let vector_cached = inner
                .meta
                .vector_memory
                .is_some_and(|placement| placement.populate_on_open());
            let quant_cached = inner
                .meta
                .quantization_config
                .as_ref()
                .and_then(|config| config.memory_placement())
                .map_or(vector_cached, |placement| {
                    placement.populate_on_open()
                });
            (vector_cached, quant_cached)
        };
        if !vector_cached && !quant_cached {
            return;
        }
        let files = self.data_arc();
        if vector_cached {
            for mapping in files.vectors.snapshot() {
                warm_mmap(&mapping);
            }
        }
        if quant_cached {
            if let Some(quant) = files.quant.read().as_ref() {
                for mapping in quant.snapshot().iter() {
                    warm_mmap(mapping);
                }
            }
        }
    }
}

impl Drop for CollectionStore {
    fn drop(&mut self) {
        self.queue.shutdown();
    }
}

impl std::fmt::Debug for CollectionStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = self.inner.read();
        f.debug_struct("CollectionStore")
            .field("dir", &self.dir)
            .field("collection", &inner.meta.collection)
            .field("vector_size", &inner.meta.vector_size)
            .field("distance", &inner.meta.distance)
            .field("next_slot", &inner.meta.next_slot)
            .field("live_count", &inner.meta.live_count)
            .field("tombstone_count", &inner.meta.tombstone_count)
            .field("slot_capacity", &inner.meta.slot_capacity)
            .finish()
    }
}

#[cfg(test)]
mod tests;
