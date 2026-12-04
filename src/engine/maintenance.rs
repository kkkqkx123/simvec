use std::collections::HashSet;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;

use parking_lot::Mutex;

use super::*;
use super::{LocalVectorEngine, MaintenanceJob, StoreRegistry};
use crate::error::Result;
use crate::metrics::MetricsSnapshot;
use crate::storage::CollectionStore;
use crate::types::IndexConfig;

impl LocalVectorEngine {
    /// Build and publish the IVF index of a collection synchronously.
    /// Returns whether a usable index is now published. This is also the
    /// entry point used by the maintenance worker.
    pub fn build_index(&self, collection: &str) -> Result<bool> {
        let store = self.store(collection)?;
        store.build_index()
    }

    /// Build or rebuild quantized storage for a collection.
    ///
    /// Scalar quantization refreshes the global min/max/scale; Binary is a
    /// no-op (bits are already per-vector); Product retrains `M` codebooks
    /// (256 centroids per subspace via k-means) and recodes every live vector.
    /// Returns whether quantization is now ready for search.
    pub fn build_quantization(&self, collection: &str) -> Result<bool> {
        let store = self.store(collection)?;
        store.build_quantization()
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
        self.store(collection)?.drop_index()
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
        if let Some(named) = self.named_store(collection)? {
            return named.compact();
        }
        if let Some(kind) = self.kind_store(collection)? {
            return kind.compact();
        }
        self.store(collection)?.compact()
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
                gate_wait_ms: (named.gate_wait_us() / 1000) as u64,
                error: named.maintenance_error(),
                segments: Vec::new(),
                by_space,
                quota_used_bytes: used,
                quota_soft_bytes: soft,
                quota_hard_bytes: named.max_bytes(),
                quota_soft_exceeded: soft.is_some_and(|s| used > s),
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
                gate_wait_ms: (kind.gate_wait_us() / 1000) as u64,
                error: kind.maintenance_error(),
                segments: Vec::new(),
                by_space,
                quota_used_bytes: used,
                quota_soft_bytes: soft,
                quota_hard_bytes: kind.max_bytes(),
                quota_soft_exceeded: soft.is_some_and(|s| used > s),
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
        let mut guard = in_flight.lock();
        if guard.contains(name) {
            return;
        }
        guard.insert(name.to_string());
        if jobs.send(MaintenanceJob::Build(name.to_string())).is_err() {
            guard.remove(name);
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
            Some(SpaceHandle::Named(store)) => store.record_maintenance_error(message),
            Some(SpaceHandle::Kind(store)) => store.record_maintenance_error(message),
            _ => {}
        }
    }

    pub(super) fn clear_space_maintenance_error(stores: &StoreRegistry, name: &str) {
        match stores.read().get(name) {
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
fn try_begin_collection(executing: &Mutex<HashSet<String>>, name: &str) -> bool {
    executing.lock().insert(name.to_string())
}

/// Release the execution slot and the queue dedup key after a job finishes.
/// Both removals happen together so `wait_for_collection_jobs` (which polls
/// the dedup set) still observes queued-or-running as one state.
fn finish_job(
    in_flight: &Mutex<HashSet<String>>,
    executing: &Mutex<HashSet<String>>,
    job: &MaintenanceJob,
) {
    in_flight.lock().remove(&job.inflight_key());
    if !job.collection().is_empty() {
        executing.lock().remove(job.collection());
    }
}

/// Whether a checkpoint-priority job for `name` is queued or running. Bulk
/// workers consult this before starting: when a checkpoint waits, the bulk
/// job goes back to its queue instead of racing it.
fn checkpoint_queued(in_flight: &Mutex<HashSet<String>>, name: &str) -> bool {
    let guard = in_flight.lock();
    guard.contains(&format!("checkpoint:{name}")) || guard.contains(&format!("drain:{name}"))
}

/// Execute one maintenance job. The caller owns the collection's execution
/// slot; this only does the work and releases both bookkeeping sets.
fn run_job(
    stores: &StoreRegistry,
    job: MaintenanceJob,
    in_flight: &Arc<Mutex<HashSet<String>>>,
    executing: &Arc<Mutex<HashSet<String>>>,
) {
    match job {
        MaintenanceJob::Build(name) => {
            let store = stores.read().get(&name).and_then(|h| h.as_dense().cloned());
            if let Some(store) = store {
                match store.build_index() {
                    Ok(published) => {
                        tracing::debug!(collection = %name, published, "maintenance build done")
                    }
                    Err(e) => tracing::warn!(
                        collection = %name,
                        error = %e,
                        "maintenance build failed"
                    ),
                }
            }
            finish_job(in_flight, executing, &MaintenanceJob::Build(name));
        }
        MaintenanceJob::Compact(name) => {
            // Three-way dispatch. Dense/named/kind each own a
            // `compact()`; the named/kind variants reuse the same
            // staging→publish→poison→switch→truncate sequence as the
            // manual `compact_collection` path, under the same commit gate.
            let handle = stores.read().get(&name).cloned();
            let result = match handle {
                Some(SpaceHandle::Dense(store)) => store.compact(),
                Some(SpaceHandle::Named(store)) => store.compact(),
                Some(SpaceHandle::Kind(store)) => store.compact(),
                None => {
                    finish_job(in_flight, executing, &MaintenanceJob::Compact(name));
                    return;
                }
            };
            match result {
                Ok(live) => {
                    LocalVectorEngine::clear_space_maintenance_error(stores, &name);
                    tracing::debug!(collection = %name, live, "maintenance compaction done")
                }
                Err(e) => {
                    LocalVectorEngine::record_space_maintenance_error(
                        stores,
                        &name,
                        &e.to_string(),
                    );
                    tracing::warn!(collection = %name, error = %e, "maintenance compaction failed")
                }
            }
            finish_job(in_flight, executing, &MaintenanceJob::Compact(name));
        }
        MaintenanceJob::Checkpoint(name) => {
            let handle = stores.read().get(&name).cloned();
            let outcome = match handle {
                Some(SpaceHandle::Dense(store)) => store.checkpoint().map(|live| live.to_string()),
                Some(SpaceHandle::Named(store)) => store.checkpoint().map(|_| String::new()),
                Some(SpaceHandle::Kind(store)) => store.checkpoint().map(|_| String::new()),
                None => {
                    finish_job(in_flight, executing, &MaintenanceJob::Checkpoint(name));
                    return;
                }
            };
            match outcome {
                Ok(live) => {
                    LocalVectorEngine::clear_space_maintenance_error(stores, &name);
                    tracing::debug!(collection = %name, live, "maintenance wal checkpoint done")
                }
                Err(e) => {
                    LocalVectorEngine::record_space_maintenance_error(
                        stores,
                        &name,
                        &e.to_string(),
                    );
                    tracing::warn!(collection = %name, error = %e, "maintenance wal checkpoint failed")
                }
            }
            finish_job(in_flight, executing, &MaintenanceJob::Checkpoint(name));
        }
        MaintenanceJob::Drain(name) => {
            let store = stores.read().get(&name).and_then(|h| h.as_dense().cloned());
            if let Some(store) = store {
                store.drain_pending_hnsw();
            }
            finish_job(in_flight, executing, &MaintenanceJob::Drain(name));
        }
        MaintenanceJob::Shutdown => {}
    }
}

/// Drain pending HNSW slots into the graph before a sweep, so freshly
/// inserted points are incorporated into the graph structure (the sweep may
/// then decide whether a full rebuild is warranted).
fn drain_all_pending(stores: &StoreRegistry) {
    let handles = stores.read();
    for handle in handles.values().filter_map(|h| h.as_dense()) {
        if matches!(handle.meta().index, IndexConfig::Hnsw(_)) {
            handle.drain_pending_hnsw();
        }
    }
}

/// Take the next job from a shared receiver with a short lock. The lock is
/// released before the caller runs anything, so a blocking job never pins
/// the queue for its siblings.
fn recv_shared(
    rx: &Mutex<Receiver<MaintenanceJob>>,
    timeout: std::time::Duration,
) -> std::result::Result<MaintenanceJob, RecvTimeoutError> {
    rx.lock().recv_timeout(timeout)
}

/// Re-queue a job the worker could not run now (lost the execution guard or
/// yielding to a checkpoint). The dedup key stays held, so no duplicate is
/// scheduled; a short sleep keeps the re-queue from hot-spinning.
fn requeue(tx: &Sender<MaintenanceJob>, job: MaintenanceJob) {
    if tx.send(job).is_err() {
        return;
    }
    std::thread::sleep(std::time::Duration::from_millis(1));
}

/// Serial worker: serves the priority queue first and the bulk queue when it
/// is empty. This is the whole pool exactly when `maintenance_build_workers`
/// is zero, preserving the historical behavior.
#[allow(clippy::too_many_arguments)]
pub(super) fn shared_maintenance_loop(
    priority_rx: Arc<Mutex<Receiver<MaintenanceJob>>>,
    bulk_rx: Arc<Mutex<Receiver<MaintenanceJob>>>,
    stores: StoreRegistry,
    priority_tx: Sender<MaintenanceJob>,
    bulk_tx: Sender<MaintenanceJob>,
    in_flight: Arc<Mutex<HashSet<String>>>,
    executing: Arc<Mutex<HashSet<String>>>,
    tick: std::time::Duration,
) {
    let mut bulk_alive = true;
    let mut last_sweep = std::time::Instant::now();
    // Short poll so a `Shutdown` on either queue wakes the worker promptly
    // even while it blocks on the priority side.
    let poll = std::time::Duration::from_millis(100).min(tick);
    loop {
        match recv_shared(&priority_rx, poll) {
            Ok(MaintenanceJob::Shutdown) => break,
            Ok(job) => {
                debug_assert!(job.is_priority());
                if try_begin_collection(&executing, job.collection()) {
                    run_job(&stores, job, &in_flight, &executing);
                } else {
                    requeue(&priority_tx, job);
                }
                continue;
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
        if last_sweep.elapsed() >= tick {
            drain_all_pending(&stores);
            maintenance_sweep(&stores, &priority_tx, &bulk_tx, &in_flight);
            last_sweep = std::time::Instant::now();
        }
        if !bulk_alive {
            continue;
        }
        match bulk_rx.lock().try_recv() {
            Ok(MaintenanceJob::Shutdown) => break,
            Ok(job) => {
                if checkpoint_queued(&in_flight, job.collection()) {
                    requeue(&bulk_tx, job);
                    continue;
                }
                if try_begin_collection(&executing, job.collection()) {
                    run_job(&stores, job, &in_flight, &executing);
                } else {
                    requeue(&bulk_tx, job);
                }
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => bulk_alive = false,
        }
    }
}

/// Priority-pool worker: serves only checkpoint/drain jobs. The first thread
/// also runs the idle-tick sweep; the rest only serve the queue.
#[allow(clippy::too_many_arguments)]
pub(super) fn priority_maintenance_loop(
    rx: Arc<Mutex<Receiver<MaintenanceJob>>>,
    stores: StoreRegistry,
    priority_tx: Sender<MaintenanceJob>,
    bulk_tx: Sender<MaintenanceJob>,
    in_flight: Arc<Mutex<HashSet<String>>>,
    executing: Arc<Mutex<HashSet<String>>>,
    tick: std::time::Duration,
    sweep: bool,
) {
    // Non-sweeping threads poll briefly so `Shutdown` stays responsive.
    let wait = if sweep {
        tick
    } else {
        std::time::Duration::from_millis(500)
    };
    loop {
        match recv_shared(&rx, wait) {
            Ok(MaintenanceJob::Shutdown) => {
                // One `Shutdown` wakes one thread; forward it so every
                // sibling sharing this receiver stops too.
                let _ = priority_tx.send(MaintenanceJob::Shutdown);
                break;
            }
            Ok(job) => {
                if try_begin_collection(&executing, job.collection()) {
                    run_job(&stores, job, &in_flight, &executing);
                } else {
                    requeue(&priority_tx, job);
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                if sweep {
                    drain_all_pending(&stores);
                    maintenance_sweep(&stores, &priority_tx, &bulk_tx, &in_flight);
                }
            }
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
}

/// Bulk-pool worker: serves only build/compact jobs and yields to a queued
/// checkpoint for the same collection before starting.
pub(super) fn bulk_maintenance_loop(
    rx: Arc<Mutex<Receiver<MaintenanceJob>>>,
    stores: StoreRegistry,
    bulk_tx: Sender<MaintenanceJob>,
    in_flight: Arc<Mutex<HashSet<String>>>,
    executing: Arc<Mutex<HashSet<String>>>,
) {
    let wait = std::time::Duration::from_millis(500);
    loop {
        match recv_shared(&rx, wait) {
            Ok(MaintenanceJob::Shutdown) => {
                let _ = bulk_tx.send(MaintenanceJob::Shutdown);
                break;
            }
            Ok(job) => {
                if checkpoint_queued(&in_flight, job.collection()) {
                    requeue(&bulk_tx, job);
                    continue;
                }
                if try_begin_collection(&executing, job.collection()) {
                    run_job(&stores, job, &in_flight, &executing);
                } else {
                    requeue(&bulk_tx, job);
                }
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
}

/// One periodic pass over all collections. Checkpoint-class signals go to
/// the priority queue, build/compact signals to the bulk queue.
pub(super) fn maintenance_sweep(
    stores: &StoreRegistry,
    priority: &Sender<MaintenanceJob>,
    bulk: &Sender<MaintenanceJob>,
    in_flight: &Arc<Mutex<HashSet<String>>>,
) {
    let handles = stores.read();
    for (name, handle) in handles.iter() {
        // Scratch, backup, and quarantine handles are never maintained:
        // only serving collections get builds and compactions.
        if name.contains(".rebuild-") || name.contains(".old-") || name.contains(".suspect-") {
            continue;
        }
        // Named/kind collections have no ANN build/promotion lifecycle,
        // but they do accumulate dead slots and need background compaction.
        // Schedule it from the same periodic sweep; the mutation hook
        // can also enqueue earlier via the same dedup key.
        match handle {
            SpaceHandle::Named(store) => {
                if store.needs_compaction() {
                    tracing::info!(collection = %name, "named garbage ratio warrants compaction");
                    LocalVectorEngine::schedule_compaction(name, bulk, in_flight);
                }
                if store.needs_checkpoint() {
                    LocalVectorEngine::schedule_checkpoint(name, priority, in_flight);
                }
                continue;
            }
            SpaceHandle::Kind(store) => {
                if store.needs_compaction() {
                    tracing::info!(collection = %name, "kind garbage ratio warrants compaction");
                    LocalVectorEngine::schedule_compaction(name, bulk, in_flight);
                }
                if store.needs_checkpoint() {
                    LocalVectorEngine::schedule_checkpoint(name, priority, in_flight);
                }
                continue;
            }
            SpaceHandle::Dense(_) => {}
        }

        let Some(store) = handle.as_dense() else {
            continue;
        };
        // Bulk-load window defers all builds to the explicit optimize;
        // check before consuming the rebuild flag so it survives the window.
        if store.is_bulk_loading() {
            continue;
        }
        // Compaction invalidated a previously published index: restore it
        // regardless of promotion switches.
        if store.take_needs_rebuild() {
            LocalVectorEngine::schedule_build(name, bulk, in_flight);
            continue;
        }

        let meta = store.meta();
        match meta.index {
            IndexConfig::Flat => continue,
            IndexConfig::Ivf(_) => sweep_ivf(name, store, bulk, in_flight),
            IndexConfig::Hnsw(_) => sweep_hnsw(name, store, bulk, in_flight),
        }
    }
}

/// IVF maintenance: drift-triggered rebuilds and opt-in exact-scan
/// promotion.
pub(super) fn sweep_ivf(
    name: &str,
    store: &Arc<CollectionStore>,
    bulk: &Sender<MaintenanceJob>,
    in_flight: &Arc<Mutex<HashSet<String>>>,
) {
    // Bulk-load window defers builds to the explicit optimize after the
    // window closes; checkpoints still flow via `after_mutation`.
    if store.is_bulk_loading() {
        return;
    }
    let Some(config) = store.ivf_config_opt() else {
        return;
    };

    match store.ivf_state() {
        Some((index, _)) => {
            // Drift maintenance keeps any published index fresh; it does
            // not depend on the auto-promotion switch.
            if !index.should_check_drift() {
                return;
            }
            let ratio = store.measure_drift(&index);
            store.record_drift(ratio);
            tracing::debug!(collection = %name, drift = ratio, "drift check");
            if ratio > config.drift_threshold {
                tracing::info!(
                    collection = %name,
                    drift = ratio,
                    threshold = config.drift_threshold,
                    "drift threshold exceeded; scheduling rebuild"
                );
                LocalVectorEngine::schedule_build(name, bulk, in_flight);
            }
        }
        None => {
            // Promotion check: build once the collection is large enough
            // and automatic promotion is enabled.
            if config.auto_promotion && store.count() >= config.min_build_points.max(1) {
                LocalVectorEngine::schedule_build(name, bulk, in_flight);
            }
        }
    }
}

/// HNSW maintenance: promote from exact scan once the collection outgrows
/// `full_scan_threshold` (Qdrant semantics: automatic, no separate switch);
/// keep a published graph fresh by scheduling rebuilds while pending slots
/// remain, or when overwrite-driven staleness crosses
/// `HnswConfig::stale_rebuild_ratio`. Overwrite upserts keep the node's old
/// graph position and only erode recall slowly, so the ratio is an optional
/// trigger rather than a correctness requirement.
pub(super) fn sweep_hnsw(
    name: &str,
    store: &Arc<CollectionStore>,
    bulk: &Sender<MaintenanceJob>,
    in_flight: &Arc<Mutex<HashSet<String>>>,
) {
    if store.is_bulk_loading() {
        return;
    }
    let Some(config) = store.hnsw_config_opt() else {
        return;
    };
    if store.has_index() {
        // Index is published but slots are not incorporated into the graph
        // yet (fresh writes routed to pending, or gaps found on open). The
        // maintenance tick drains pending before sweeping, so whatever is
        // still queued here exceeded one drain: rebuild only when the backlog
        // is a large share of the graph, otherwise leave it to the next drain.
        let pending = store.pending_len();
        if pending > 0 {
            let nodes = store
                .index_info()
                .map_or(0, |info| info.built_at_live_count as usize);
            if CollectionStore::pending_warrants_rebuild(pending, nodes) {
                tracing::info!(
                    collection = %name,
                    pending,
                    nodes,
                    "HNSW pending backlog warrants rebuild"
                );
                LocalVectorEngine::schedule_build(name, bulk, in_flight);
                return;
            }
        }
        // Staleness upkeep: overwrite upserts since the build, relative to
        // the live count at build time. `stale_ratio` is count-based.
        if let (Some(threshold), Some(info)) = (config.stale_rebuild_ratio, store.index_info()) {
            if info.built_at_live_count > 0 {
                let ratio = info
                    .stale_ratio
                    .unwrap_or(info.stale_overwrite_count as f64 / info.built_at_live_count as f64);
                if ratio > threshold {
                    tracing::info!(
                        collection = %name,
                        stale = info.stale_overwrite_count,
                        built_at = info.built_at_live_count,
                        ratio,
                        threshold,
                        "stale overwrite ratio exceeded; scheduling HNSW rebuild"
                    );
                    LocalVectorEngine::schedule_build(name, bulk, in_flight);
                }
            }
        }
        return;
    }
    let threshold = config
        .full_scan_threshold
        .unwrap_or(HNSW_PROMOTION_DEFAULT)
        .max(1);
    if store.count() >= threshold as u64 {
        tracing::info!(
            collection = %name,
            count = store.count(),
            threshold,
            "full scan threshold reached; scheduling HNSW build"
        );
        LocalVectorEngine::schedule_build(name, bulk, in_flight);
    }
}

#[cfg(test)]
mod worker_tests {
    use super::*;

    #[test]
    fn job_queue_routing_matches_class() {
        assert!(MaintenanceJob::Checkpoint("c".to_string()).is_priority());
        assert!(MaintenanceJob::Drain("c".to_string()).is_priority());
        assert!(!MaintenanceJob::Build("c".to_string()).is_priority());
        assert!(!MaintenanceJob::Compact("c".to_string()).is_priority());
        assert_eq!(
            MaintenanceJob::Build("c".to_string()).inflight_key(),
            "c".to_string()
        );
        assert_eq!(
            MaintenanceJob::Compact("c".to_string()).inflight_key(),
            "compact:c".to_string()
        );
        assert_eq!(
            MaintenanceJob::Checkpoint("c".to_string()).collection(),
            "c"
        );
    }

    #[test]
    fn execution_guard_is_per_collection() {
        let executing = Mutex::new(HashSet::new());
        assert!(try_begin_collection(&executing, "a"));
        assert!(!try_begin_collection(&executing, "a"));
        assert!(try_begin_collection(&executing, "b"));
        let in_flight = Mutex::new(HashSet::from([
            "compact:a".to_string(),
            "checkpoint:a".to_string(),
        ]));
        assert!(checkpoint_queued(&in_flight, "a"));
        assert!(!checkpoint_queued(&in_flight, "b"));
        finish_job(
            &in_flight,
            &executing,
            &MaintenanceJob::Checkpoint("a".to_string()),
        );
        assert!(!checkpoint_queued(&in_flight, "a"));
        assert!(!executing.lock().contains("a"));
        assert!(executing.lock().contains("b"));
    }
}
