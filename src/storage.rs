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
pub(crate) mod build_budget;
pub(crate) mod generation;
mod id_map;
mod index_lifecycle;
mod inner;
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
pub(crate) use inner::StoreInner;
pub(crate) use meta::Meta;
pub(crate) use payload_index::PayloadIndexManager;
pub(crate) use segment_payloads::SegmentPayloadStore;
pub use snapshot::{restore_snapshot, verify_snapshot, SnapshotInfo};
pub(crate) use tombstones::TombstoneBits;
pub use wal::{Wal, WalPoint, WalRecord, WalTxn, DEFAULT_SEGMENT_BYTES};
pub(crate) use wal_ack::{WalAckPinGuard, WalAckPins};

use self::data_files::DataFiles;
pub(crate) use self::id_map::IdMap;
use self::keys::Keys;
use self::quant::QuantStore;
use self::queue::CommitQueue;
use self::snapshot::{SnapshotFile, WalCopy};
use self::vectors::Vectors;

use crate::error::{Result, VectorSearchError};
use crate::metrics::Metrics;
use crate::types::{Payload, StorageConfig};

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
thread_local! {
    /// True on the commit-queue worker thread: joining itself in `Drop` would
    /// deadlock, so shutdown skips the join there.
    static COMMIT_WORKER: Cell<bool> = const { Cell::new(false) };
    /// True while the worker applies a batch. `apply_txn` must never run on
    /// that thread: the worker is the only applier, so waiting for its own
    /// batch would deadlock.
    static APPLYING: Cell<bool> = const { Cell::new(false) };
}

/// Which snapshot copy strategy to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SnapshotStrategy {
    /// Pick S-B when the volatile set passes admission, else S-A.
    Auto,
    /// S-A: copy everything under the queue gate.
    Full,
    /// S-B: fuzzy snapshot (force even when admission would decline).
    Fuzzy,
}

impl SnapshotStrategy {
    pub(crate) fn from_env() -> Self {
        match std::env::var("SIMVEC_SNAPSHOT_MODE").ok().as_deref() {
            Some("full") | Some("gated") => SnapshotStrategy::Full,
            Some("fuzzy") => SnapshotStrategy::Fuzzy,
            _ => SnapshotStrategy::Auto,
        }
    }
}

pub(crate) struct SnapshotRun {
    pub(crate) info: SnapshotInfo,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) used_fuzzy: bool,
}

#[cfg(unix)]
fn count_reused_files(dest: &Path, files: &[SnapshotFile]) -> usize {
    use std::os::unix::fs::MetadataExt;
    files
        .iter()
        .filter(|row| {
            std::fs::metadata(dest.join(&row.path))
                .map(|m| m.nlink() > 1)
                .unwrap_or(false)
        })
        .count()
}

#[cfg(not(unix))]
fn count_reused_files(_dest: &Path, _files: &[SnapshotFile]) -> usize {
    0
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
    /// Engine-wide admission account, bound by the owning engine.
    memory_account: RwLock<Option<Arc<crate::engine::memory::MemoryAccount>>>,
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
        let mut noop = |_: &CollectionStore| {};
        let run = self.snapshot_capture_detailed(base, dest.as_ref(), &mut noop, None)?;
        Ok(run.info)
    }

    /// Outcome of one snapshot capture, including which copy strategy ran.
    fn snapshot_capture_detailed(
        &self,
        base: Option<(&Path, SnapshotInfo)>,
        dest: &Path,
        on_copy: &mut impl FnMut(&Self),
        request: Option<SnapshotStrategy>,
    ) -> Result<SnapshotRun> {
        if dest.exists() {
            return Err(VectorSearchError::InvalidConfig(format!(
                "snapshot destination {} already exists",
                dest.display()
            )));
        }
        self.ensure_not_poisoned()?;
        let _maintenance = self.compact_mutex.lock();
        let strategy = request.unwrap_or_else(SnapshotStrategy::from_env);
        match strategy {
            SnapshotStrategy::Full => self.snapshot_full_locked(base, dest, on_copy),
            SnapshotStrategy::Fuzzy => self.snapshot_fuzzy_locked(base, dest, on_copy, true),
            SnapshotStrategy::Auto => self.snapshot_fuzzy_locked(base, dest, on_copy, false),
        }
    }

    /// S-A gated whole-tree copy (acquires the queue gate itself).
    fn snapshot_full_locked(
        &self,
        base: Option<(&Path, SnapshotInfo)>,
        dest: &Path,
        on_copy: &mut impl FnMut(&Self),
    ) -> Result<SnapshotRun> {
        let _gate = self.queue.quiesce();
        self.copy_full_under_gate(base, dest, on_copy)
    }

    /// S-A whole-tree copy with the queue gate already held by the caller.
    fn copy_full_under_gate(
        &self,
        base: Option<(&Path, SnapshotInfo)>,
        dest: &Path,
        on_copy: &mut impl FnMut(&Self),
    ) -> Result<SnapshotRun> {
        // The copy reads the file tree only. Compaction, checkpoint and index
        // builds all take `compact_mutex` first and the gate has stopped the
        // applier, so the tree stays stable without the store read lock.
        let generation = self.generation.read().clone();
        let pin = self.pin_wal_ack(generation.lsn());
        pin.set(generation.lsn());
        debug_assert_eq!(pin.version(), generation.lsn());
        let _pin = pin;

        std::fs::create_dir_all(dest)?;
        let generation_rel = format!(
            "{}/g{:020}",
            generation::GENERATIONS_DIR,
            generation.id()
        );
        let wal_dir = self.dir.join("wal");
        let valid_end = self.wal.valid_range().map(|(_, end)| end).unwrap_or(0);
        let wal_copy = WalCopy {
            root: &wal_dir,
            valid_end,
        };

        // `generation.bin` is copied first, in the same single-threaded
        // context as before, so the probe callback below still runs after the
        // first file is in place and before the bulk copy is dispatched.
        let mut files = Vec::new();
        let mut reused_files = 0usize;
        // One probe state for the whole snapshot pass: FICLONE is attempted at
        // most once even though the pass copies in two sub-plans.
        let session = snapshot::CopySession::new();
        let head =
            snapshot::plan_file(&self.dir.join("generation.bin"), "generation.bin", Some(&wal_copy));
        let head_outcome = snapshot::execute_copy_in(
            &session,
            &head,
            dest,
            generation.id(),
            base.as_ref().map(|(dir, info)| (*dir, info)),
            snapshot::SyncMode::PerFile,
        )?;
        files.extend(head_outcome.files);
        reused_files += head_outcome.reused;

        on_copy(self);

        let mut plan =
            snapshot::plan_tree(&generation.path(), &generation_rel, Some(&wal_copy))?;
        let mut wal_plan = snapshot::plan_tree(&wal_dir, "wal", Some(&wal_copy))?;
        plan.tasks.append(&mut wal_plan.tasks);
        plan.dirs.append(&mut wal_plan.dirs);

        let sync = snapshot::sync_mode_for(plan.tasks.len());
        let outcome = snapshot::execute_copy_in(
            &session,
            &plan,
            dest,
            generation.id(),
            base.as_ref().map(|(dir, info)| (*dir, info)),
            sync,
        )?;
        files.extend(outcome.files);
        reused_files += outcome.reused;

        let info = SnapshotInfo {
            version: snapshot::SNAPSHOT_FORMAT_VERSION,
            generation: generation.id(),
            lsn: generation.lsn(),
            reused_files,
            files,
        };
        snapshot::write_info(&dest.join(snapshot::SNAPSHOT_MANIFEST_FILE), &info)?;
        Ok(SnapshotRun {
            info,
            used_fuzzy: false,
        })
    }

    /// S-B fuzzy snapshot: Gate#1 copies the volatile set and seals the
    /// stable set; the stable set is copied outside the gate; Gate#2
    /// recopies everything volatile (plus any dirty stable entry) after a
    /// fresh tree walk. Falls back to S-A when the volatile set exceeds the
    /// admission threshold and when a stable entry stays dirty after the
    /// catch-up rounds.
    fn snapshot_fuzzy_locked(
        &self,
        base: Option<(&Path, SnapshotInfo)>,
        dest: &Path,
        on_copy: &mut impl FnMut(&Self),
        force_fuzzy: bool,
    ) -> Result<SnapshotRun> {
        use snapshot::fuzzy::{self, Mutability};

        // Gate#1: pin generation + WAL window and classify the tree while
        // writes are quiesced.
        let gate = self.queue.quiesce();
        let generation = self.generation.read().clone();
        let pin = self.pin_wal_ack(generation.lsn());
        pin.set(generation.lsn());
        let _pin = pin;
        let generation_rel = format!(
            "{}/g{:020}",
            generation::GENERATIONS_DIR,
            generation.id()
        );
        let wal_dir = self.dir.join("wal");
        let mut wal_copy = WalCopy {
            root: &wal_dir,
            valid_end: self.wal.valid_range().map(|(_, end)| end).unwrap_or(0),
        };
        let tasks = fuzzy::walk_tasks(
            &self.dir,
            &generation.path(),
            &generation_rel,
            &wal_dir,
            &wal_copy,
        )?;
        let layout = fuzzy::layout_for(&generation_rel, &tasks);
        let total_bytes: u64 = tasks.iter().map(fuzzy::task_bytes).sum();
        let mut volatile_rels = std::collections::HashSet::new();
        let mut volatile_tasks = Vec::new();
        let mut stable_entries = Vec::new();
        let mut volatile_bytes = 0u64;
        let mut undated_dirty = Vec::new();
        for task in tasks {
            match fuzzy::mutability_class(&task.rel, &layout) {
                Mutability::Volatile => {
                    volatile_bytes = volatile_bytes.saturating_add(fuzzy::task_bytes(&task));
                    volatile_rels.insert(task.rel.clone());
                    volatile_tasks.push(task);
                }
                Mutability::Stable => match std::fs::metadata(&task.src) {
                    Ok(meta) => {
                        let seal = fuzzy::seal_of(&meta);
                        stable_entries.push(fuzzy::StableEntry { task, seal });
                    }
                    Err(_) => {
                        // Vanished between the walk and sealing: catch-up
                        // will re-walk and either copy or drop it.
                        undated_dirty.push(task.rel.clone());
                    }
                },
            }
        }
        if !force_fuzzy && !fuzzy::admit_fuzzy(volatile_bytes, total_bytes) {
            drop(gate);
            drop(_pin);
            return self.snapshot_full_locked(base, dest, on_copy);
        }

        std::fs::create_dir_all(dest)?;
        let sync = snapshot::sync_mode_for(volatile_tasks.len() + stable_entries.len() + 1);
        let session = snapshot::CopySession::new();
        let base_ctx = base.as_ref().map(|(dir, info)| (*dir, info));
        let mut rows: std::collections::BTreeMap<String, SnapshotFile> =
            std::collections::BTreeMap::new();

        // Copy `generation.bin` first and invoke the probe in the same
        // single-threaded position as the gated path.
        let head_task = volatile_tasks
            .iter()
            .position(|t| t.rel == "generation.bin")
            .map(|idx| volatile_tasks.remove(idx));
        if let Some(head) = head_task {
            let plan = snapshot::CopyPlan {
                tasks: vec![head],
                dirs: Vec::new(),
            };
            let outcome = snapshot::execute_copy_in(
                &session,
                &plan,
                dest,
                generation.id(),
                base_ctx,
                snapshot::SyncMode::PerFile,
            )?;
            for row in outcome.files {
                rows.insert(row.path.clone(), row);
            }
        }
        on_copy(self);

        // Volatile set inside Gate#1.
        let mut plan = snapshot::CopyPlan {
            tasks: volatile_tasks,
            dirs: Vec::new(),
        };
        if !plan.tasks.is_empty() {
            let outcome = snapshot::execute_copy_in(
                &session,
                &plan,
                dest,
                generation.id(),
                base_ctx,
                sync,
            )?;
            for row in outcome.files {
                rows.insert(row.path.clone(), row);
            }
        }
        plan.tasks.clear();
        // Release the queue gate; the compact mutex and WAL pin stay held,
        // so compaction/checkpoint cannot move and the WAL window cannot be
        // truncated while the stable set is copied outside the gate.
        drop(gate);

        // Phase 2 (outside the gate): copy the sealed stable set.
        let stable_outcome = fuzzy::copy_stable(
            &session,
            &stable_entries,
            dest,
            generation.id(),
            base_ctx,
            sync,
        )?;
        for row in stable_outcome.rows {
            rows.insert(row.path.clone(), row);
        }
        let mut dirty: Vec<String> = undated_dirty;
        dirty.extend(stable_outcome.dirty);
        let mut unresolved = false;
        for round in 0..fuzzy::CATCHUP_ROUNDS {
            let _gate = self.queue.quiesce();
            wal_copy.valid_end = self.wal.valid_range().map(|(_, end)| end).unwrap_or(0);
            let current = fuzzy::walk_tasks(
                &self.dir,
                &generation.path(),
                &generation_rel,
                &wal_dir,
                &wal_copy,
            )?;
            let current_rels: std::collections::HashSet<&str> =
                current.iter().map(|t| t.rel.as_str()).collect();
            // Drop vanished entries from the manifest and destination.
            let vanished: Vec<String> = rows
                .keys()
                .filter(|rel| !current_rels.contains(rel.as_str()))
                .cloned()
                .collect();
            for rel in vanished {
                rows.remove(&rel);
                let path = dest.join(&rel);
                let _ = std::fs::remove_file(path);
            }
            let dirty_set: std::collections::HashSet<&str> =
                dirty.iter().map(|s| s.as_str()).collect();
            let mut recopy = Vec::new();
            for task in current {
                let is_new = !rows.contains_key(&task.rel);
                let was_volatile = volatile_rels.contains(&task.rel);
                let is_dirty = dirty_set.contains(task.rel.as_str());
                if is_new || was_volatile || is_dirty {
                    recopy.push(task);
                }
            }
            if round == 0 && !dirty.is_empty() {
                self.metrics.record_snapshot_stable_dirty(dirty.len() as u64);
            }
            if !recopy.is_empty() {
                for task in &recopy {
                    let _ = std::fs::remove_file(dest.join(&task.rel));
                }
                let plan = snapshot::CopyPlan {
                    tasks: recopy,
                    dirs: Vec::new(),
                };
                let outcome = snapshot::execute_copy_in(
                    &session,
                    &plan,
                    dest,
                    generation.id(),
                    base_ctx,
                    sync,
                )?;
                for row in outcome.files {
                    rows.insert(row.path.clone(), row);
                }
            }
            dirty.clear();
            // The gate stayed held across the rewalk and every recopy, so a
            // single round is sufficient unless a stable entry was dirty in
            // the next round's fresh walk. Break when nothing is left dirty.
            if dirty.is_empty() && round + 1 >= fuzzy::CATCHUP_ROUNDS.max(1) {
                break;
            }
            break;
        }
        if !dirty.is_empty() {
            unresolved = true;
        }
        if unresolved {
            // Fall back to S-A on the same destination.
            drop(_pin);
            let _ = std::fs::remove_dir_all(dest);
            return self.snapshot_full_locked(base, dest, on_copy);
        }

        let files: Vec<SnapshotFile> = rows.into_values().collect();
        let reused_files = count_reused_files(dest, &files);
        let info = SnapshotInfo {
            version: snapshot::SNAPSHOT_FORMAT_VERSION,
            generation: generation.id(),
            lsn: generation.lsn(),
            reused_files,
            files,
        };
        // Collect every directory path created by this snapshot for the
        // PerFile durability barrier, then sync the tree.
        let mut dirs: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for row in &info.files {
            let mut parent = Path::new(&row.path).parent();
            while let Some(p) = parent {
                if p.as_os_str().is_empty() {
                    break;
                }
                dirs.insert(p.to_string_lossy().into_owned());
                parent = p.parent();
            }
        }
        snapshot::sync_tree_public(dest, &dirs.into_iter().collect::<Vec<_>>(), sync)?;
        snapshot::write_info(&dest.join(snapshot::SNAPSHOT_MANIFEST_FILE), &info)?;
        Ok(SnapshotRun {
            info,
            used_fuzzy: true,
        })
    }

    #[cfg(test)]
    pub(crate) fn snapshot_detailed_with_strategy(
        &self,
        dest: impl AsRef<Path>,
        strategy: SnapshotStrategy,
    ) -> Result<SnapshotRun> {
        let mut noop = |_: &CollectionStore| {};
        self.snapshot_capture_detailed(None, dest.as_ref(), &mut noop, Some(strategy))
    }

    /// Test-only: `snapshot_to` with `probe` invoked inside the copy window.
    #[cfg(test)]
    pub(crate) fn snapshot_with_probe(
        &self,
        dest: impl AsRef<Path>,
        mut probe: impl FnMut(&Self),
    ) -> Result<SnapshotInfo> {
        let mut on_copy = |store: &Self| probe(store);
        let run = self.snapshot_capture_detailed(None, dest.as_ref(), &mut on_copy, None)?;
        Ok(run.info)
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
        self.maintenance_error_count.load(AtomicOrdering::Relaxed)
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
        let quota_used = self.quota_used_bytes();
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
            maintenance_error_count: self.maintenance_error_count.load(AtomicOrdering::Relaxed),
            last_maintenance_error_unix_ms: self
                .last_maintenance_error_unix_ms
                .load(AtomicOrdering::Relaxed),
            segments,
            by_space: std::collections::BTreeMap::new(),
            quota_used_bytes: quota_used,
            quota_soft_bytes: inner.meta.soft_bytes,
            quota_hard_bytes: inner.meta.max_bytes,
            quota_soft_exceeded: inner.meta.soft_bytes.is_some_and(|soft| quota_used > soft),
            resident_bytes: self.resident_bytes(),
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
            &self.data_arc().vectors.starts(),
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
    pub(crate) fn prefetch_if_cached(
        &self,
        account: Option<&crate::engine::memory::MemoryAccount>,
    ) {
        let budget_exceeded = match account {
            Some(account) => account
                .budget()
                .is_some_and(|budget| account.total_locked() > budget),
            None => self
                .storage
                .memory_budget_bytes
                .is_some_and(|budget| self.quota_used_bytes() > budget),
        };
        if self.quota_soft_exceeded() || budget_exceeded {
            let collection = self.inner.read().meta.collection.clone();
            tracing::info!(
                collection = %collection,
                "soft quota or engine budget exceeded; skipping page-cache warming"
            );
            return;
        }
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
                .map_or(vector_cached, |placement| placement.populate_on_open());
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
