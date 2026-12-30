//! Maintenance job routing, execution guards and worker loop helpers.

use super::*;

pub(super) fn try_begin_collection(executing: &Mutex<HashSet<String>>, name: &str) -> bool {
    executing.lock().insert(name.to_string())
}

/// Release the execution slot and the queue dedup key after a job finishes.
/// Both removals happen together so `wait_for_collection_jobs` (which polls
/// the dedup set) still observes queued-or-running as one state.
pub(super) fn finish_job(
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
pub(super) fn checkpoint_queued(in_flight: &Mutex<HashSet<String>>, name: &str) -> bool {
    let guard = in_flight.lock();
    guard.contains(&format!("checkpoint:{name}")) || guard.contains(&format!("drain:{name}"))
}

/// Execute one maintenance job. The caller owns the collection's execution
/// slot; this only does the work and releases both bookkeeping sets.
pub(super) fn run_job(
    stores: &StoreRegistry,
    job: MaintenanceJob,
    in_flight: &Arc<Mutex<HashSet<String>>>,
    executing: &Arc<Mutex<HashSet<String>>>,
) {
    match job {
        MaintenanceJob::Build(name) => {
            let store = stores.read().get(&name).and_then(|h| h.as_dense().cloned());
            if let Some(store) = store {
                if store.quota_soft_exceeded() {
                    store.metrics().record_quota_soft_degraded();
                    tracing::info!(
                        collection = %name,
                        "soft byte quota exceeded; skipping automatic index build"
                    );
                    finish_job(in_flight, executing, &MaintenanceJob::Build(name));
                    return;
                }
                match store.build_index() {
                    Ok(published) => {
                        tracing::debug!(collection = %name, published, "maintenance build done")
                    }
                    Err(e) => {
                        store.metrics().record_index_build_failure();
                        LocalVectorEngine::record_space_maintenance_error(
                            stores,
                            &name,
                            &e.to_string(),
                        );
                        tracing::warn!(
                            collection = %name,
                            error = %e,
                            "maintenance build failed"
                        )
                    }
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
            let soft = match &handle {
                Some(SpaceHandle::Dense(store)) => {
                    store.quota_soft_exceeded().then(|| {
                        store.metrics().record_quota_soft_degraded();
                    })
                }
                Some(SpaceHandle::Named(store)) => {
                    store.quota_soft_exceeded().then(|| {
                        store.metrics().record_quota_soft_degraded();
                    })
                }
                Some(SpaceHandle::Kind(store)) => {
                    store.quota_soft_exceeded().then(|| {
                        store.metrics().record_quota_soft_degraded();
                    })
                }
                None => None,
            };
            if soft.is_some() {
                tracing::info!(
                    collection = %name,
                    "soft byte quota exceeded; skipping automatic compaction"
                );
                finish_job(in_flight, executing, &MaintenanceJob::Compact(name));
                return;
            }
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
                    if let Some(handle) = stores.read().get(&name) {
                        handle.reconcile_memory_budget();
                    }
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
            let dense_checkpoint = matches!(handle.as_ref(), Some(SpaceHandle::Dense(_)));
            let outcome = match &handle {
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
                    if let Some(handle) = stores.read().get(&name) {
                        handle.reconcile_memory_budget();
                    }
                    LocalVectorEngine::clear_space_maintenance_error(stores, &name);
                    tracing::debug!(collection = %name, live, "maintenance wal checkpoint done")
                }
                Err(e) => {
                    // Dense checkpoint failures are recorded inside the store,
                    // so repeating them here would inflate the failure count.
                    if !dense_checkpoint {
                        LocalVectorEngine::record_space_maintenance_error(
                            stores,
                            &name,
                            &e.to_string(),
                        );
                    }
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
pub(super) fn drain_all_pending(stores: &StoreRegistry) {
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
pub(super) fn recv_shared(
    rx: &Mutex<Receiver<MaintenanceJob>>,
    timeout: std::time::Duration,
) -> std::result::Result<MaintenanceJob, RecvTimeoutError> {
    rx.lock().recv_timeout(timeout)
}

/// Re-queue a job the worker could not run now (lost the execution guard or
/// yielding to a checkpoint). The dedup key stays held, so no duplicate is
/// scheduled; a short sleep keeps the re-queue from hot-spinning.
pub(super) fn requeue(tx: &Sender<MaintenanceJob>, job: MaintenanceJob) {
    if tx.send(job).is_err() {
        return;
    }
    std::thread::sleep(std::time::Duration::from_millis(1));
}

/// Serial worker: serves the priority queue first and the bulk queue when it
/// is empty. This is the whole pool exactly when `maintenance_build_workers`
/// is zero, preserving the historical behavior.
/// Shared worker state for maintenance threads: the registry every job runs
/// against plus the queues and bookkeeping shared by all pool modes. Groups
/// the handles thread entry points otherwise thread as separate parameters.
pub(in crate::engine) struct MaintenanceWorkerCtx {
    pub stores: StoreRegistry,
    pub priority_tx: Sender<MaintenanceJob>,
    pub bulk_tx: Sender<MaintenanceJob>,
    pub in_flight: Arc<Mutex<HashSet<String>>>,
    pub executing: Arc<Mutex<HashSet<String>>>,
    pub tick: std::time::Duration,
}

/// Serial worker: serves the priority queue first and the bulk queue when it
/// is empty. This is the whole pool exactly when `maintenance_build_workers`
/// is zero, preserving the historical behavior.
pub(in crate::engine) fn shared_maintenance_loop(
    priority_rx: Arc<Mutex<Receiver<MaintenanceJob>>>,
    bulk_rx: Arc<Mutex<Receiver<MaintenanceJob>>>,
    ctx: MaintenanceWorkerCtx,
) {
    let mut bulk_alive = true;
    let mut last_sweep = std::time::Instant::now();
    // Short poll so a `Shutdown` on either queue wakes the worker promptly
    // even while it blocks on the priority side.
    let poll = std::time::Duration::from_millis(100).min(ctx.tick);
    loop {
        match recv_shared(&priority_rx, poll) {
            Ok(MaintenanceJob::Shutdown) => break,
            Ok(job) => {
                debug_assert!(job.is_priority());
                if try_begin_collection(&ctx.executing, job.collection()) {
                    run_job(&ctx.stores, job, &ctx.in_flight, &ctx.executing);
                } else {
                    requeue(&ctx.priority_tx, job);
                }
                continue;
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
        if last_sweep.elapsed() >= ctx.tick {
            drain_all_pending(&ctx.stores);
            maintenance_sweep(&ctx.stores, &ctx.priority_tx, &ctx.bulk_tx, &ctx.in_flight);
            last_sweep = std::time::Instant::now();
        }
        if !bulk_alive {
            continue;
        }
        match bulk_rx.lock().try_recv() {
            Ok(MaintenanceJob::Shutdown) => break,
            Ok(job) => {
                if checkpoint_queued(&ctx.in_flight, job.collection()) {
                    requeue(&ctx.bulk_tx, job);
                    continue;
                }
                if try_begin_collection(&ctx.executing, job.collection()) {
                    run_job(&ctx.stores, job, &ctx.in_flight, &ctx.executing);
                } else {
                    requeue(&ctx.bulk_tx, job);
                }
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => bulk_alive = false,
        }
    }
}

/// Priority-pool worker: serves only checkpoint/drain jobs. The first thread
/// also runs the idle-tick sweep; the rest only serve the queue.
pub(in crate::engine) fn priority_maintenance_loop(
    rx: Arc<Mutex<Receiver<MaintenanceJob>>>,
    ctx: MaintenanceWorkerCtx,
    sweep: bool,
) {
    // Non-sweeping threads poll briefly so `Shutdown` stays responsive.
    let wait = if sweep {
        ctx.tick
    } else {
        std::time::Duration::from_millis(500)
    };
    loop {
        match recv_shared(&rx, wait) {
            Ok(MaintenanceJob::Shutdown) => {
                // One `Shutdown` wakes one thread; forward it so every
                // sibling sharing this receiver stops too.
                let _ = ctx.priority_tx.send(MaintenanceJob::Shutdown);
                break;
            }
            Ok(job) => {
                if try_begin_collection(&ctx.executing, job.collection()) {
                    run_job(&ctx.stores, job, &ctx.in_flight, &ctx.executing);
                } else {
                    requeue(&ctx.priority_tx, job);
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                if sweep {
                    drain_all_pending(&ctx.stores);
                    maintenance_sweep(&ctx.stores, &ctx.priority_tx, &ctx.bulk_tx, &ctx.in_flight);
                }
            }
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
}

/// Bulk-pool worker: serves only build/compact jobs and yields to a queued
/// checkpoint for the same collection before starting.
pub(in crate::engine) fn bulk_maintenance_loop(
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
/// `full_scan_threshold` (automatic, no separate switch);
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
                // Ingestion backoff: wait until a whole segment of new live
                // points has accumulated before paying for a full rebuild.
                // The per-tick incremental drain still runs, so visibility
                // converges without the rebuild; the final state is reached
                // by an explicit optimize or build.
                let built_at = store
                    .index_info()
                    .map_or(0, |info| info.built_at_live_count);
                let live = store.count();
                let segment_slots = store.meta().segment_slots as u64;
                if segment_slots != 0 && live.saturating_sub(built_at) < segment_slots {
                    tracing::debug!(
                        collection = %name,
                        pending,
                        nodes,
                        live,
                        built_at,
                        segment_slots,
                        "HNSW rebuild deferred until one segment accumulates"
                    );
                    return;
                }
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
