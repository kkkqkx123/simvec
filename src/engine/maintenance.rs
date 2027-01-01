use std::collections::HashSet;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;

use parking_lot::Mutex;

use super::*;

mod scheduler;

use super::{LocalVectorEngine, MaintenanceJob, StoreRegistry};
use crate::error::Result;
use crate::metrics::MetricsSnapshot;
use crate::storage::CollectionStore;
use crate::types::IndexConfig;
use scheduler::maintenance_sweep;
pub(in crate::engine) use scheduler::{
    bulk_maintenance_loop, priority_maintenance_loop, shared_maintenance_loop, MaintenanceWorkerCtx,
};

impl LocalVectorEngine {
    /// Build and publish the IVF index of a collection synchronously.
    /// Returns whether a usable index is now published. This is also the
    /// entry point used by the maintenance worker.
    pub fn build_index(&self, collection: &str) -> Result<bool> {
        let store = self.store(collection)?;
        let built = store.build_index()?;
        store.reconcile_engine_budget();
        Ok(built)
    }

    /// Build or rebuild quantized storage for a collection.
    ///
    /// Scalar quantization refreshes the global min/max/scale; Binary is a
    /// no-op (bits are already per-vector); Product retrains `M` codebooks
    /// (256 centroids per subspace via k-means) and recodes every live vector.
    /// Returns whether quantization is now ready for search.
    pub fn build_quantization(&self, collection: &str) -> Result<bool> {
        let store = self.store(collection)?;
        let built = store.build_quantization()?;
        store.reconcile_engine_budget();
        Ok(built)
    }

    /// Whether quantization is active and ready for the collection.
    pub fn has_quantization(&self, collection: &str) -> bool {
        self.store(collection).is_ok_and(|s| s.has_quantization())
    }

    /// Drop the published IVF/HNSW index structures only; the collection data
    /// remains and queries fall back to exact scan. This is not a data clear.
    /// To delete points use collection-level deletion; to delete the whole
    /// collection and its directory use [`Engine::delete_collection`].
    pub fn drop_index(&self, collection: &str) -> Result<()> {
        let store = self.store(collection)?;
        store.drop_index()?;
        store.reconcile_engine_budget();
        Ok(())
    }

    /// Alias making the non-destructive semantics explicit.
    pub fn drop_published_index(&self, collection: &str) -> Result<()> {
        self.drop_index(collection)
    }

    /// Whether an IVF index is published for the collection.
    pub fn has_index(&self, collection: &str) -> bool {
        self.store(collection).is_ok_and(|s| s.has_index())
    }

    /// Manually compact a collection (remove tombstoned slots).
    pub fn compact_collection(&self, collection: &str) -> Result<u64> {
        let handle = self.require_handle(collection)?;
        let live = if let Some(named) = handle.as_named() {
            named.compact()?
        } else if let Some(kind) = handle.as_kind() {
            kind.compact()?
        } else {
            handle.as_dense().expect("dense handle").compact()?
        };
        handle.reconcile_memory_budget();
        Ok(live)
    }

    /// Drain slots waiting in the HNSW pending queue into the published
    /// graph immediately, instead of waiting for the next maintenance tick.
    /// No-op when no HNSW index is published or nothing is pending.
    pub fn drain_pending(&self, collection: &str) -> Result<()> {
        self.store(collection)?.drain_pending_hnsw();
        Ok(())
    }

    /// Open or close the bulk-load window for a dense collection.
    pub fn set_bulk_loading(&self, collection: &str, enabled: bool) -> Result<()> {
        self.store(collection)?.set_bulk_loading(enabled);
        Ok(())
    }

    /// Durability state of a collection. Dense stores report per-segment water
    /// marks in `segments`; named/kind stores instead report real per-space
    /// state in `by_space` — no more hardcoded `healthy/lsn=0`.
    pub fn maintenance_status(&self, collection: &str) -> Result<crate::types::MaintenanceStatus> {
        if let Some(named) = self.named_store(collection)? {
            let by_space = named.space_status();
            let lsn = by_space
                .values()
                .map(|s| s.persisted_lsn)
                .max()
                .unwrap_or(0);
            let used = named.quota_used_bytes();
            let soft = named.soft_bytes();
            return Ok(crate::types::MaintenanceStatus {
                healthy: !named.is_poisoned(),
                persisted_lsn: lsn,
                wal_blob_bytes: named.wal_blob_bytes(),
                wal_bytes: named.wal_bytes(),
                gate_wait_ms: named.gate_wait_us() / 1000,
                error: named.maintenance_error(),
                maintenance_error_count: named.maintenance_error_count(),
                last_maintenance_error_unix_ms: named.last_maintenance_error_unix_ms(),
                segments: Vec::new(),
                by_space,
                quota_used_bytes: used,
                quota_soft_bytes: soft,
                quota_hard_bytes: named.max_bytes(),
                quota_soft_exceeded: soft.is_some_and(|s| used > s),
                resident_bytes: named.memory_bytes(),
            });
        }
        if let Some(kind) = self.kind_store(collection)? {
            let by_space = kind.space_status();
            let lsn = by_space
                .values()
                .map(|s| s.persisted_lsn)
                .max()
                .unwrap_or(0);
            let used = kind.quota_used_bytes();
            let soft = kind.soft_bytes();
            return Ok(crate::types::MaintenanceStatus {
                healthy: !kind.is_poisoned(),
                persisted_lsn: lsn,
                wal_blob_bytes: kind.wal_blob_bytes(),
                wal_bytes: kind.wal_bytes(),
                gate_wait_ms: kind.gate_wait_us() / 1000,
                error: kind.maintenance_error(),
                maintenance_error_count: kind.maintenance_error_count(),
                last_maintenance_error_unix_ms: kind.last_maintenance_error_unix_ms(),
                segments: Vec::new(),
                by_space,
                quota_used_bytes: used,
                quota_soft_bytes: soft,
                quota_hard_bytes: kind.max_bytes(),
                quota_soft_exceeded: soft.is_some_and(|s| used > s),
                resident_bytes: kind.memory_bytes(),
            });
        }
        Ok(self.store(collection)?.maintenance_status())
    }

    /// Operational metrics snapshot for a collection.
    pub fn collection_metrics(&self, collection: &str) -> Result<MetricsSnapshot> {
        if let Some(named) = self.named_store(collection)? {
            return Ok(named.metrics().snapshot());
        }
        if let Some(kind) = self.kind_store(collection)? {
            return Ok(kind.metrics().snapshot());
        }
        Ok(self.store(collection)?.metrics().snapshot())
    }

    /// Zero a collection's operational metrics and restart its stats window.
    ///
    /// The reset is not atomic as a group (see [`crate::metrics::Metrics`]);
    /// a snapshot concurrent with it may mix old and new values.
    pub fn reset_collection_metrics(&self, collection: &str) -> Result<()> {
        if let Some(named) = self.named_store(collection)? {
            named.metrics().reset();
            return Ok(());
        }
        if let Some(kind) = self.kind_store(collection)? {
            kind.metrics().reset();
            return Ok(());
        }
        self.store(collection)?.metrics().reset();
        Ok(())
    }

    /// Engine-level process metrics: stats-window anchor, maintenance
    /// queue depth by job kind, OS resource gauges, aggregate maintenance
    /// failures and root-filesystem disk usage.
    pub fn process_metrics(&self) -> crate::types::ProcessMetrics {
        let (page_faults_minor, page_faults_major) = read_process_faults();
        let (rss_bytes, num_threads, open_fds) = read_process_resources();
        let guard = self.in_flight.lock();
        let (pending_build, pending_checkpoint, pending_compact, pending_drain) =
            count_maintenance_kinds(&guard);
        let pending_total = guard.len() as u64;
        drop(guard);
        let (maintenance_error_count, maintenance_last_error_unix_ms) =
            self.aggregate_maintenance_errors();
        crate::types::ProcessMetrics {
            started_unix_ms: self.started_unix_ms,
            uptime_ms: crate::metrics::unix_ms_now().saturating_sub(self.started_unix_ms),
            maintenance_jobs_pending: pending_total,
            maintenance_pending_build: pending_build,
            maintenance_pending_checkpoint: pending_checkpoint,
            maintenance_pending_compact: pending_compact,
            maintenance_pending_drain: pending_drain,
            page_faults_minor,
            page_faults_major,
            rss_bytes,
            num_threads,
            open_fds,
            maintenance_error_count,
            maintenance_last_error_unix_ms,
            disk: read_disk_usage(&self.root_dir),
            memory_budget_bytes: self.memory_account.budget(),
            memory_used_bytes: self.memory_account.used(),
            memory_reserved_bytes: self.memory_account.reserved(),
            memory_over_budget: self.memory_account.over_budget(),
        }
    }

    /// Sum maintenance failures over all loaded collections. The per-collection
    /// detail stays in `maintenance_status`; the process total is what alerts
    /// on. Returns `(total_count, newest_error_unix_ms)`.
    fn aggregate_maintenance_errors(&self) -> (u64, u64) {
        let mut total = 0u64;
        let mut newest = 0u64;
        for handle in self.stores.read().values() {
            let (count, last) = match handle {
                SpaceHandle::Dense(store) => (
                    store.maintenance_error_count(),
                    store.last_maintenance_error_unix_ms(),
                ),
                SpaceHandle::Named(store) => (
                    store.maintenance_error_count(),
                    store.last_maintenance_error_unix_ms(),
                ),
                SpaceHandle::Kind(store) => (
                    store.maintenance_error_count(),
                    store.last_maintenance_error_unix_ms(),
                ),
            };
            total = total.saturating_add(count);
            newest = newest.max(last);
        }
        (total, newest)
    }

    /// Schedule a background compaction for `collection` once its tombstone
    /// ratio crosses the threshold. Deduplicated through the in-flight set so
    /// bursts of mutations do not flood the maintenance queue. Bulk jobs wait
    /// on the bulk queue; a queued checkpoint for the same collection runs
    /// first through the pool guard.
    pub(super) fn maybe_schedule_compaction(&self, collection: &str, store: &CollectionStore) {
        let Some(jobs) = self.jobs_bulk.as_ref() else {
            return;
        };
        if !store.needs_compaction() {
            return;
        }
        let key = format!("compact:{collection}");
        let mut guard = self.in_flight.lock();
        if guard.contains(&key) {
            return;
        }
        guard.insert(key.clone());
        if jobs
            .send(MaintenanceJob::Compact(collection.to_string()))
            .is_err()
        {
            guard.remove(&key);
        }
    }

    /// Schedule a background WAL checkpoint once the log outgrows its byte
    /// threshold. Insert-heavy workloads never cross the tombstone ratio, so
    /// this is the only trigger that bounds log growth there.
    pub(super) fn maybe_schedule_checkpoint(&self, collection: &str, store: &CollectionStore) {
        let Some(jobs) = self.jobs_priority.as_ref() else {
            return;
        };
        if !store.needs_checkpoint() {
            return;
        }
        let key = format!("checkpoint:{collection}");
        let mut guard = self.in_flight.lock();
        if guard.contains(&key) {
            return;
        }
        guard.insert(key.clone());
        if jobs
            .send(MaintenanceJob::Checkpoint(collection.to_string()))
            .is_err()
        {
            guard.remove(&key);
        }
    }

    /// Ask the maintenance worker to drain a large HNSW pending backlog. The
    /// drain is incremental and off the caller's thread; the previous
    /// synchronous guardrail stalled a single batch for seconds.
    pub(super) fn maybe_schedule_drain(&self, collection: &str, store: &CollectionStore) {
        let Some(jobs) = self.jobs_priority.as_ref() else {
            return;
        };
        if store.pending_len() < PENDING_DRAIN_ENQUEUE {
            return;
        }
        let key = format!("drain:{collection}");
        let mut guard = self.in_flight.lock();
        if guard.contains(&key) {
            return;
        }
        guard.insert(key.clone());
        if jobs
            .send(MaintenanceJob::Drain(collection.to_string()))
            .is_err()
        {
            guard.remove(&key);
        }
    }

    /// Post-mutation hook, run after the store locks are released: keep the
    /// pending backlog bounded by scheduling a background drain, schedule a
    /// compaction or WAL checkpoint when either threshold is crossed, and
    /// incrementally repair the HNSW graph if it has stale references to
    /// tombstoned slots.
    pub(super) fn after_mutation(&self, collection: &str, store: &Arc<CollectionStore>) {
        // Bulk-load window keeps WAL checkpoints (full suppression lets the
        // log grow, proven by the vec-bench retest) and only suppresses
        // drain/build work: incremental graph inserts are already skipped by
        // the store, so scheduling them here would only contend with the
        // load. Compaction and repair are deferred to the explicit optimize
        // after the window closes.
        if store.is_bulk_loading() {
            self.maybe_schedule_checkpoint(collection, store);
            return;
        }
        self.maybe_schedule_drain(collection, store);
        // Repair HNSW references to tombstoned slots in batches: the sweep
        // takes `build_mutex` and walks every segment, while
        // `apply_delete_slot_locked` already heals the graph that held the
        // deleted slot.
        if store.hnsw_repair_due() {
            if let Err(e) = store.repair_hnsw() {
                tracing::warn!(
                    collection = %collection,
                    error = %e,
                    "HNSW graph repair failed; will rebuild on next compaction"
                );
            }
        }
        self.maybe_schedule_compaction(collection, store);
        self.maybe_schedule_checkpoint(collection, store);
    }

    /// Run one maintenance sweep immediately: post-compaction rebuilds,
    /// drift-triggered rebuilds and exact-scan-to-IVF promotion. Normally
    /// driven by the worker's idle tick; also useful for administrative
    /// tooling and tests.
    pub fn run_maintenance_sweep(&self) {
        let (Some(priority), Some(bulk)) = (self.jobs_priority.as_ref(), self.jobs_bulk.as_ref())
        else {
            return;
        };
        maintenance_sweep(&self.stores, priority, bulk, &self.in_flight);
    }

    /// Enqueue an index build unless one is already scheduled/running for the
    /// collection.
    pub(super) fn schedule_build(
        name: &str,
        jobs: &Sender<MaintenanceJob>,
        in_flight: &Mutex<HashSet<String>>,
    ) {
        let key = format!("build:{name}");
        let mut guard = in_flight.lock();
        if guard.contains(&key) {
            return;
        }
        guard.insert(key.clone());
        if jobs.send(MaintenanceJob::Build(name.to_string())).is_err() {
            guard.remove(&key);
        }
    }

    /// Mutation-driven compaction signal for named/kind collections. Dense
    /// stores go through `maybe_schedule_compaction` (segment garbage ratios);
    /// named/kind use the dead-slot ratio exposed by `needs_compaction`. Both
    /// share the `compact:{name}` dedup key, so bursts never flood the queue.
    pub(super) fn after_named_kind_mutation(&self, collection: &str) {
        let (Some(priority), Some(bulk)) = (self.jobs_priority.as_ref(), self.jobs_bulk.as_ref())
        else {
            return;
        };
        let needs = {
            let handles = self.stores.read();
            match handles.get(collection) {
                Some(SpaceHandle::Named(store)) => store.needs_compaction(),
                Some(SpaceHandle::Kind(store)) => store.needs_compaction(),
                _ => false,
            }
        };
        if needs {
            Self::schedule_compaction(collection, bulk, &self.in_flight);
        }
        let needs_checkpoint = {
            let handles = self.stores.read();
            match handles.get(collection) {
                Some(SpaceHandle::Named(store)) => store.needs_checkpoint(),
                Some(SpaceHandle::Kind(store)) => store.needs_checkpoint(),
                _ => false,
            }
        };
        if needs_checkpoint {
            Self::schedule_checkpoint(collection, priority, &self.in_flight);
        }
    }

    /// Enqueue a named/kind checkpoint unless one is already scheduled.
    pub(super) fn schedule_checkpoint(
        name: &str,
        jobs: &Sender<MaintenanceJob>,
        in_flight: &Mutex<HashSet<String>>,
    ) {
        let key = format!("checkpoint:{name}");
        let mut guard = in_flight.lock();
        if guard.contains(&key) {
            return;
        }
        guard.insert(key.clone());
        if jobs
            .send(MaintenanceJob::Checkpoint(name.to_string()))
            .is_err()
        {
            guard.remove(&key);
        }
    }

    pub(super) fn record_space_maintenance_error(
        stores: &StoreRegistry,
        name: &str,
        message: &str,
    ) {
        match stores.read().get(name) {
            Some(SpaceHandle::Dense(store)) => store.record_maintenance_error(message),
            Some(SpaceHandle::Named(store)) => store.record_maintenance_error(message),
            Some(SpaceHandle::Kind(store)) => store.record_maintenance_error(message),
            _ => {}
        }
    }

    pub(super) fn clear_space_maintenance_error(stores: &StoreRegistry, name: &str) {
        match stores.read().get(name) {
            Some(SpaceHandle::Dense(store)) => store.clear_maintenance_error(),
            Some(SpaceHandle::Named(store)) => store.clear_maintenance_error(),
            Some(SpaceHandle::Kind(store)) => store.clear_maintenance_error(),
            _ => {}
        }
    }

    /// Enqueue a compaction unless one is already scheduled/running. The
    /// `compact:{name}` key deduplicates against the mutation-driven path.
    pub(super) fn schedule_compaction(
        name: &str,
        jobs: &Sender<MaintenanceJob>,
        in_flight: &Mutex<HashSet<String>>,
    ) {
        let key = format!("compact:{name}");
        let mut guard = in_flight.lock();
        if guard.contains(&key) {
            return;
        }
        guard.insert(key.clone());
        if jobs
            .send(MaintenanceJob::Compact(name.to_string()))
            .is_err()
        {
            guard.remove(&key);
        }
    }
}

/// Per-collection execution guard: at most one maintenance job runs for a
/// collection at a time, no matter how many pool threads exist. Returns
/// whether the caller now owns the slot; a loser re-queues its job instead
/// of running it, so gates that assumed the old single worker stay safe.
#[cfg(test)]
mod worker_tests;

/// Split the deduplicated maintenance queue by job kind.
/// Every queue key is namespaced, so a collection name containing a colon
/// cannot be mistaken for a job class.
fn count_maintenance_kinds(keys: &HashSet<String>) -> (u64, u64, u64, u64) {
    let mut build = 0u64;
    let mut checkpoint = 0u64;
    let mut compact = 0u64;
    let mut drain = 0u64;
    for key in keys {
        if let Some((kind, _)) = key.split_once(':') {
            match kind {
                "build" => build += 1,
                "checkpoint" => checkpoint += 1,
                "compact" => compact += 1,
                "drain" => drain += 1,
                _ => {}
            }
        }
    }
    (build, checkpoint, compact, drain)
}

/// Process-wide RSS, thread and fd gauges from `/proc/self` (Linux only).
///
/// `rss_bytes` comes from `VmRSS` in `status` (kB to bytes); thread count
/// from `Threads`; fds from counting `/proc/self/fd`. Returns `None`s where
/// the files are unavailable (non-Linux, containers without proc, errors).
fn read_process_resources() -> (Option<u64>, Option<u64>, Option<u64>) {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/self/status").ok();
        let (mut rss, mut threads) = (None, None);
        if let Some(text) = text {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    rss = rest
                        .split_whitespace()
                        .next()
                        .and_then(|v| v.parse::<u64>().ok())
                        .map(|kb| kb.saturating_mul(1024));
                } else if let Some(rest) = line.strip_prefix("Threads:") {
                    threads = rest
                        .split_whitespace()
                        .next()
                        .and_then(|v| v.parse::<u64>().ok());
                }
            }
        }
        let fds = std::fs::read_dir("/proc/self/fd")
            .ok()
            .map(|entries| entries.count() as u64);
        (rss, threads, fds)
    }
    #[cfg(not(target_os = "linux"))]
    {
        (None, None, None)
    }
}

/// Process-wide page-fault counters from `/proc/self/stat` (Linux only).
///
/// Fields 10 (`minflt`) and 12 (`majflt`) of the stat line; the `comm`
/// field may contain spaces and parentheses, so parsing starts after the
/// last `)`. Returns `(None, None)` where the file is unavailable.
fn read_process_faults() -> (Option<u64>, Option<u64>) {
    let Ok(stat) = std::fs::read_to_string("/proc/self/stat") else {
        return (None, None);
    };
    let Some(rest) = stat.rsplit(')').next() else {
        return (None, None);
    };
    // After `comm)`: state ppid pgrp session tty_nr tpgid flags minflt
    // cminflt majflt ... — indices 0..=9 here, so minflt=7, majflt=9.
    let fields: Vec<&str> = rest.split_whitespace().collect();
    let minor = fields.get(7).and_then(|v| v.parse::<u64>().ok());
    let major = fields.get(9).and_then(|v| v.parse::<u64>().ok());
    (minor, major)
}

/// Soft watermark: cross it and writes still succeed, but plan for cleanup.
const DISK_SOFT_RATIO: f64 = 0.85;
/// Hard watermark: cross it and ENOSPC is imminent.
const DISK_HARD_RATIO: f64 = 0.95;

/// Classify a used ratio into a watermark state.
fn classify_watermark(used_ratio: f64) -> crate::types::DiskWatermark {
    use crate::types::DiskWatermark;
    if used_ratio >= DISK_HARD_RATIO {
        DiskWatermark::Hard
    } else if used_ratio >= DISK_SOFT_RATIO {
        DiskWatermark::Soft
    } else {
        DiskWatermark::Ok
    }
}

/// Disk usage of the filesystem holding `root` (`statvfs`, unix only).
///
/// `avail_bytes` uses `f_bavail` (unprivileged-available), matching "how
/// much more can the engine still write". A `total_bytes` of zero means an
/// unusable mount and reports `used_ratio` 0 rather than NaN. Returns `None`
/// where `statvfs` is unavailable (wasm, Windows) or on any error.
#[cfg(unix)]
pub(crate) fn read_disk_usage(root: &std::path::Path) -> Option<crate::types::DiskUsage> {
    let c_root = std::ffi::CString::new(root.as_os_str().as_encoded_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c_root.as_ptr(), &mut stat) } != 0 {
        return None;
    }
    let frsize = stat.f_frsize.max(1) as u64;
    let total_bytes = stat.f_blocks.saturating_mul(frsize);
    let avail_bytes = stat.f_bavail.saturating_mul(frsize);
    let used_ratio = if total_bytes == 0 {
        0.0
    } else {
        (1.0 - avail_bytes as f64 / total_bytes as f64).clamp(0.0, 1.0)
    };
    Some(crate::types::DiskUsage {
        total_bytes,
        avail_bytes,
        used_ratio,
        watermark: classify_watermark(used_ratio),
    })
}

#[cfg(not(unix))]
pub(crate) fn read_disk_usage(_root: &std::path::Path) -> Option<crate::types::DiskUsage> {
    None
}

#[cfg(test)]
mod disk_tests {
    use super::*;
    use crate::types::DiskWatermark;

    #[test]
    fn watermark_thresholds() {
        assert_eq!(classify_watermark(0.0), DiskWatermark::Ok);
        assert_eq!(classify_watermark(0.84), DiskWatermark::Ok);
        assert_eq!(classify_watermark(0.85), DiskWatermark::Soft);
        assert_eq!(classify_watermark(0.94), DiskWatermark::Soft);
        assert_eq!(classify_watermark(0.95), DiskWatermark::Hard);
        assert_eq!(classify_watermark(1.0), DiskWatermark::Hard);
    }

    #[cfg(unix)]
    #[test]
    fn disk_usage_reads_root() {
        let usage = read_disk_usage(std::path::Path::new(".")).expect("statvfs on cwd");
        assert!(usage.total_bytes > 0);
        assert!(usage.used_ratio >= 0.0 && usage.used_ratio <= 1.0);
        assert_eq!(
            usage.watermark,
            classify_watermark(usage.used_ratio),
            "reported watermark must match the classification"
        );
    }

    #[test]
    fn queue_kinds_split_by_prefix() {
        let keys: HashSet<String> = [
            "build:docs",
            "build:checkpoint:docs",
            "compact:docs",
            "checkpoint:docs",
            "drain:docs",
            "checkpoint:other",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        assert_eq!(count_maintenance_kinds(&keys), (2, 2, 1, 1));
        assert_eq!(
            count_maintenance_kinds(&HashSet::from(["checkpoint:checkpoint:docs".to_string()])),
            (0, 1, 0, 0)
        );
        assert_eq!(count_maintenance_kinds(&HashSet::new()), (0, 0, 0, 0));
    }
}
