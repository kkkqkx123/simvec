use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use parking_lot::{RwLock, RwLockWriteGuard};

use crate::error::ErrorCategory;

use super::histogram::{unix_ms_now, window_ms_from_env, PowerLatencyHistogram, WindowedHistogram};
use super::snapshot::MetricsSnapshot;
use super::types::{
    error_category_index, slow_query_log_due, slow_query_threshold_ms, ErrorBreakdown, IndexTier,
    SearchPath, SearchRetry, ERROR_CATEGORIES,
};

/// Acquire a write guard on an adjacency/list lock while measuring the
/// wait time, when lock metrics are compiled in and a recorder is attached.
///
/// Instrumentation points: HNSW adjacency writes (`insert`, `link_neighbor`,
/// `repair`) and IVF list membership writes (`assign_slot`).
#[cfg(feature = "lock-metrics")]
pub(crate) fn timed_write_lock<'a, T>(
    recorder: Option<&'a Metrics>,
    lock: &'a RwLock<T>,
) -> RwLockWriteGuard<'a, T> {
    let started = std::time::Instant::now();
    let guard = lock.write();
    if let Some(metrics) = recorder {
        metrics.record_lock_wait(started.elapsed());
    }
    guard
}

#[cfg(not(feature = "lock-metrics"))]
pub(crate) fn timed_write_lock<'a, T>(
    recorder: Option<&'a Metrics>,
    lock: &'a RwLock<T>,
) -> RwLockWriteGuard<'a, T> {
    let _ = recorder;
    lock.write()
}

/// Cumulative per-collection operational metrics.
///
/// All recording methods are wait-free and safe to call concurrently.
#[derive(Debug)]
pub struct Metrics {
    /// Unix millis when this stats window started (0 on wasm32, where the
    /// wall clock is unavailable). Reset refreshes it.
    started_unix_ms: AtomicU64,
    txns_applied: AtomicU64,
    points_upserted: AtomicU64,
    points_deleted: AtomicU64,
    apply_txn_latency: PowerLatencyHistogram,
    /// Windowed apply latency over the trailing window
    /// (`SIMVEC_METRICS_WINDOW_SECS`, default 300 s; 0 disables).
    apply_txn_window: WindowedHistogram,
    /// Enqueue-to-worker-take delay per transaction: the queueing share of
    /// a writer's wait, excluding the WAL flush and the record apply.
    apply_queueing_latency: PowerLatencyHistogram,
    /// One WAL group-commit flush (fsync) on the commit-queue worker.
    wal_flush_latency: PowerLatencyHistogram,
    /// Record-apply phase of one transaction (inside `apply_queued_txn`).
    apply_records_latency: PowerLatencyHistogram,
    /// One upsert key/id publication inside `apply_upsert_locked`.
    apply_upsert_keys_latency: PowerLatencyHistogram,
    /// One upsert vector write inside `apply_upsert_locked`.
    apply_upsert_vector_latency: PowerLatencyHistogram,
    /// One upsert payload write inside `apply_upsert_locked`.
    apply_upsert_payload_latency: PowerLatencyHistogram,
    /// One upsert index registration inside `apply_upsert_locked`.
    apply_upsert_index_latency: PowerLatencyHistogram,

    search_total: AtomicU64,
    search_exact: AtomicU64,
    search_ivf: AtomicU64,
    search_hnsw: AtomicU64,
    search_quantized: AtomicU64,
    search_filtered: AtomicU64,
    /// Searches at or above the slow-query threshold. Only grows when the
    /// threshold is configured; the stderr line and tracing event fire
    /// alongside this count.
    slow_queries: AtomicU64,
    /// Searches that failed at the engine boundary (validation, corruption).
    ///
    /// Counted in the engine wrappers rather than the store so the op-type
    /// attribution (search vs upsert vs delete) is exact.
    search_errors: AtomicU64,
    search_nprobe_retries: AtomicU64,
    search_iterative_expansions: AtomicU64,
    search_ef_retries: AtomicU64,
    /// Adjacency reads where the version double-read protocol detected a
    /// concurrent mutation and reloaded the neighborhood (HNSW only).
    search_version_reloads: AtomicU64,
    /// Distinct nodes touched across every HNSW probe pass of one query,
    /// summed over all queries. Divide by `search_hnsw` for the average
    /// probe cost per ANN query.
    search_candidates_visited: AtomicU64,
    /// Adjacency lists decoded across every HNSW probe pass.
    search_candidates_decoded: AtomicU64,
    /// Single-point reads (`get`): total calls including misses.
    get_total: AtomicU64,
    /// Single-point reads that failed (missing collection is counted at the
    /// engine boundary before a collection `Metrics` is reachable, so this
    /// covers store-level failures only).
    get_errors: AtomicU64,
    /// Point latency of one `get` call.
    get_latency: PowerLatencyHistogram,
    /// Paged scans (`scroll`/`scroll_by_filter`): total page calls.
    scroll_total: AtomicU64,
    /// Paged scans that failed at the store.
    scroll_errors: AtomicU64,
    /// Point latency of one `scroll` page call.
    scroll_latency: PowerLatencyHistogram,
    search_latency: PowerLatencyHistogram,
    /// Windowed search latency over the trailing window.
    search_window: WindowedHistogram,
    /// Exact-search parallel scan (distance over live slots).
    search_exact_scan_latency: PowerLatencyHistogram,
    /// Exact-search heap merge plus top-K sort.
    search_exact_merge_latency: PowerLatencyHistogram,
    /// Exact-search result materialization (`finish_scored`).
    search_exact_finish_latency: PowerLatencyHistogram,

    /// Adjacency/list write-lock acquisitions. Only incremented with the
    /// `lock-metrics` feature enabled.
    adjacency_write_locks: AtomicU64,
    /// Cumulative wait time of those acquisitions, in nanoseconds.
    adjacency_lock_wait_nanos: AtomicU64,

    upsert_errors: AtomicU64,
    delete_errors: AtomicU64,
    /// Per-category error counts (indexed by [`error_category_index`]),
    /// one array per operation type.
    search_error_kinds: [AtomicU64; ERROR_CATEGORIES],
    upsert_error_kinds: [AtomicU64; ERROR_CATEGORIES],
    delete_error_kinds: [AtomicU64; ERROR_CATEGORIES],

    hnsw_builds: AtomicU64,
    ivf_builds: AtomicU64,
    index_build_failures: AtomicU64,
    index_load_fallbacks: AtomicU64,
    hnsw_build_latency: PowerLatencyHistogram,
    ivf_build_latency: PowerLatencyHistogram,

    compactions: AtomicU64,
    compaction_race_retries: AtomicU64,
    compaction_contended: AtomicU64,
    compaction_space_rejections: AtomicU64,
    compaction_latency: PowerLatencyHistogram,
    /// Windowed compaction latency over the trailing window.
    compaction_window: WindowedHistogram,

    checkpoints: AtomicU64,
    checkpoint_latency: PowerLatencyHistogram,
    /// Windowed checkpoint latency over the trailing window.
    checkpoint_window: WindowedHistogram,
    quota_soft_hits: AtomicU64,
    quota_soft_degraded: AtomicU64,
    quota_hard_rejects: AtomicU64,
    /// Builds and drains skipped because the build or engine budget refused
    /// admission (the collection keeps serving exact scan).
    build_budget_skips: AtomicU64,
    /// Queries whose requested ef_search was clamped by the configured cap.
    ef_search_clamps: AtomicU64,

    /// WAL batch flushes. Paired with `wal_txns_flushed` this is the group
    /// size: a ratio above 1 means concurrent writers shared an fsync.
    wal_flushes: AtomicU64,
    /// Transactions carried by those flushes.
    wal_txns_flushed: AtomicU64,
    /// Queue depth observed at the last flush (gauge).
    apply_queue_depth: AtomicU64,
    /// Cumulative time writers spent waiting for flush + apply, nanoseconds.
    apply_wait_nanos: AtomicU64,
    /// Transactions cancelled while still queued because the applier made no
    /// progress within the stall budget. Definite failures: never logged,
    /// never applied, safe to retry.
    commit_cancelled: AtomicU64,
    /// Transactions whose failure is *uncertain*: the record was already in
    /// the WAL (append started, or `Logged` when the queue was poisoned), so
    /// replay on reopen decides whether they take effect.
    commit_outcome_uncertain: AtomicU64,
    /// Stable files observed modified during the lock-free snapshot phase and
    /// recopied under the catch-up gate.
    snapshot_stable_dirty_total: AtomicU64,
}

impl Default for Metrics {
    fn default() -> Self {
        Self {
            started_unix_ms: AtomicU64::new(unix_ms_now()),
            txns_applied: AtomicU64::new(0),
            points_upserted: AtomicU64::new(0),
            points_deleted: AtomicU64::new(0),
            apply_txn_latency: PowerLatencyHistogram::new(),
            apply_txn_window: WindowedHistogram::new(window_ms_from_env()),
            apply_queueing_latency: PowerLatencyHistogram::new(),
            wal_flush_latency: PowerLatencyHistogram::new(),
            apply_records_latency: PowerLatencyHistogram::new(),
            apply_upsert_keys_latency: PowerLatencyHistogram::new(),
            apply_upsert_vector_latency: PowerLatencyHistogram::new(),
            apply_upsert_payload_latency: PowerLatencyHistogram::new(),
            apply_upsert_index_latency: PowerLatencyHistogram::new(),
            search_total: AtomicU64::new(0),
            search_exact: AtomicU64::new(0),
            search_ivf: AtomicU64::new(0),
            search_hnsw: AtomicU64::new(0),
            search_quantized: AtomicU64::new(0),
            search_filtered: AtomicU64::new(0),
            slow_queries: AtomicU64::new(0),
            search_errors: AtomicU64::new(0),
            search_nprobe_retries: AtomicU64::new(0),
            search_iterative_expansions: AtomicU64::new(0),
            search_ef_retries: AtomicU64::new(0),
            search_version_reloads: AtomicU64::new(0),
            search_candidates_visited: AtomicU64::new(0),
            search_candidates_decoded: AtomicU64::new(0),
            get_total: AtomicU64::new(0),
            get_errors: AtomicU64::new(0),
            get_latency: PowerLatencyHistogram::new(),
            scroll_total: AtomicU64::new(0),
            scroll_errors: AtomicU64::new(0),
            scroll_latency: PowerLatencyHistogram::new(),
            search_latency: PowerLatencyHistogram::new(),
            search_window: WindowedHistogram::new(window_ms_from_env()),
            search_exact_scan_latency: PowerLatencyHistogram::new(),
            search_exact_merge_latency: PowerLatencyHistogram::new(),
            search_exact_finish_latency: PowerLatencyHistogram::new(),
            adjacency_write_locks: AtomicU64::new(0),
            adjacency_lock_wait_nanos: AtomicU64::new(0),
            upsert_errors: AtomicU64::new(0),
            delete_errors: AtomicU64::new(0),
            search_error_kinds: [const { AtomicU64::new(0) }; ERROR_CATEGORIES],
            upsert_error_kinds: [const { AtomicU64::new(0) }; ERROR_CATEGORIES],
            delete_error_kinds: [const { AtomicU64::new(0) }; ERROR_CATEGORIES],
            hnsw_builds: AtomicU64::new(0),
            ivf_builds: AtomicU64::new(0),
            index_build_failures: AtomicU64::new(0),
            index_load_fallbacks: AtomicU64::new(0),
            hnsw_build_latency: PowerLatencyHistogram::new(),
            ivf_build_latency: PowerLatencyHistogram::new(),
            compactions: AtomicU64::new(0),
            compaction_race_retries: AtomicU64::new(0),
            compaction_contended: AtomicU64::new(0),
            compaction_space_rejections: AtomicU64::new(0),
            compaction_latency: PowerLatencyHistogram::new(),
            compaction_window: WindowedHistogram::new(window_ms_from_env()),
            checkpoints: AtomicU64::new(0),
            checkpoint_latency: PowerLatencyHistogram::new(),
            checkpoint_window: WindowedHistogram::new(window_ms_from_env()),
            quota_soft_hits: AtomicU64::new(0),
            quota_soft_degraded: AtomicU64::new(0),
            quota_hard_rejects: AtomicU64::new(0),
            build_budget_skips: AtomicU64::new(0),
            ef_search_clamps: AtomicU64::new(0),
            wal_flushes: AtomicU64::new(0),
            wal_txns_flushed: AtomicU64::new(0),
            apply_queue_depth: AtomicU64::new(0),
            apply_wait_nanos: AtomicU64::new(0),
            commit_cancelled: AtomicU64::new(0),
            commit_outcome_uncertain: AtomicU64::new(0),
            snapshot_stable_dirty_total: AtomicU64::new(0),
        }
    }
}

impl Metrics {
    /// Record one successfully applied WAL transaction.
    pub fn record_apply_txn(&self, points_upserted: u64, points_deleted: u64, elapsed: Duration) {
        self.txns_applied.fetch_add(1, Ordering::Relaxed);
        self.points_upserted
            .fetch_add(points_upserted, Ordering::Relaxed);
        self.points_deleted
            .fetch_add(points_deleted, Ordering::Relaxed);
        let nanos = elapsed.as_nanos() as u64;
        self.apply_txn_latency.record(nanos);
        self.apply_txn_window.record(nanos);
    }

    /// Record one transaction's queueing delay (enqueue to worker-take).
    pub fn record_apply_queueing(&self, elapsed: Duration) {
        self.apply_queueing_latency
            .record(elapsed.as_nanos() as u64);
    }

    /// Record one WAL group-commit flush on the commit-queue worker.
    pub fn record_wal_flush_latency(&self, elapsed: Duration) {
        self.wal_flush_latency.record(elapsed.as_nanos() as u64);
    }

    /// Record one transaction's record-apply phase.
    pub fn record_apply_records(&self, elapsed: Duration) {
        self.apply_records_latency.record(elapsed.as_nanos() as u64);
    }

    /// Record one upsert key/id publication.
    pub fn record_apply_upsert_keys(&self, elapsed: Duration) {
        self.apply_upsert_keys_latency
            .record(elapsed.as_nanos() as u64);
    }

    /// Record one upsert vector write.
    pub fn record_apply_upsert_vector(&self, elapsed: Duration) {
        self.apply_upsert_vector_latency
            .record(elapsed.as_nanos() as u64);
    }

    /// Record one upsert payload write.
    pub fn record_apply_upsert_payload(&self, elapsed: Duration) {
        self.apply_upsert_payload_latency
            .record(elapsed.as_nanos() as u64);
    }

    /// Record one upsert index registration.
    pub fn record_apply_upsert_index(&self, elapsed: Duration) {
        self.apply_upsert_index_latency
            .record(elapsed.as_nanos() as u64);
    }

    /// Record one exact-search parallel scan stage.
    pub fn record_search_exact_scan(&self, elapsed: Duration) {
        self.search_exact_scan_latency
            .record(elapsed.as_nanos() as u64);
    }

    /// Record one exact-search heap-merge plus sort stage.
    pub fn record_search_exact_merge(&self, elapsed: Duration) {
        self.search_exact_merge_latency
            .record(elapsed.as_nanos() as u64);
    }

    /// Record one exact-search result-materialization stage.
    pub fn record_search_exact_finish(&self, elapsed: Duration) {
        self.search_exact_finish_latency
            .record(elapsed.as_nanos() as u64);
    }

    /// Record one completed search with the path it took and its effective
    /// top-K width. Emits a slow-query line when `SIMVEC_SLOW_QUERY_MS` is
    /// set and the query met the threshold (record-only; never cancels).
    /// Threshold hits always bump the slow-query counter and emit a tracing
    /// event; the stderr line is throttled to one per second process-wide.
    /// Structured fields carry `threshold_ms` so a log scraper can tell a
    /// barely-over hit from a tail outlier without re-reading the env.
    pub fn record_search(&self, path: SearchPath, filtered: bool, k: usize, elapsed: Duration) {
        self.search_total.fetch_add(1, Ordering::Relaxed);
        match path {
            SearchPath::Exact => &self.search_exact,
            SearchPath::Ivf => &self.search_ivf,
            SearchPath::Hnsw => &self.search_hnsw,
            SearchPath::Quantized => &self.search_quantized,
        }
        .fetch_add(1, Ordering::Relaxed);
        if filtered {
            self.search_filtered.fetch_add(1, Ordering::Relaxed);
        }
        let nanos = elapsed.as_nanos() as u64;
        self.search_latency.record(nanos);
        self.search_window.record(nanos);
        if let Some(threshold_ms) = slow_query_threshold_ms() {
            let elapsed_ms = elapsed.as_millis() as u64;
            if elapsed_ms >= threshold_ms {
                self.slow_queries.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(
                    path = path.as_str(),
                    filtered,
                    k,
                    threshold_ms,
                    elapsed_ms = elapsed.as_secs_f64() * 1000.0,
                    "slow query"
                );
                if slow_query_log_due() {
                    eprintln!(
                        "[simvec-slow-query] path={} filtered={} k={} threshold_ms={} elapsed_ms={:.2}",
                        path.as_str(),
                        filtered,
                        k,
                        threshold_ms,
                        elapsed.as_secs_f64() * 1000.0
                    );
                }
            }
        }
    }

    /// Record one single-point `get`: success or miss counts alike; only
    /// store-level failures count as errors and must be recorded separately
    /// via `record_get_error` by the caller.
    pub fn record_get(&self, elapsed: Duration) {
        self.get_total.fetch_add(1, Ordering::Relaxed);
        self.get_latency.record(elapsed.as_nanos() as u64);
    }

    /// Record one failed `get` at the store (also bumps the total).
    pub fn record_get_error(&self, elapsed: Duration) {
        self.get_total.fetch_add(1, Ordering::Relaxed);
        self.get_errors.fetch_add(1, Ordering::Relaxed);
        self.get_latency.record(elapsed.as_nanos() as u64);
    }

    /// Record one paged `scroll`/`scroll_by_filter` page.
    pub fn record_scroll(&self, elapsed: Duration) {
        self.scroll_total.fetch_add(1, Ordering::Relaxed);
        self.scroll_latency.record(elapsed.as_nanos() as u64);
    }

    /// Record one failed `scroll` page at the store (also bumps the total).
    pub fn record_scroll_error(&self, elapsed: Duration) {
        self.scroll_total.fetch_add(1, Ordering::Relaxed);
        self.scroll_errors.fetch_add(1, Ordering::Relaxed);
        self.scroll_latency.record(elapsed.as_nanos() as u64);
    }

    /// Record the probe cost of one HNSW pass (summed over the segments of
    /// that pass). Every accuracy-retry pass of a query records its own.
    pub fn record_probe_stats(&self, visited: u64, decoded: u64) {
        self.search_candidates_visited
            .fetch_add(visited, Ordering::Relaxed);
        self.search_candidates_decoded
            .fetch_add(decoded, Ordering::Relaxed);
    }

    /// Record an accuracy fallback triggered during a filtered search.
    pub fn record_search_retry(&self, retry: SearchRetry) {
        let counter = match retry {
            SearchRetry::NprobeDoubling => &self.search_nprobe_retries,
            SearchRetry::IterativeExpansion => &self.search_iterative_expansions,
            SearchRetry::EfDoubling => &self.search_ef_retries,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    /// Record one adjacency read where the version double-read protocol
    /// detected a concurrent mutation and reloaded the neighborhood.
    pub fn record_version_reload(&self) {
        self.search_version_reloads.fetch_add(1, Ordering::Relaxed);
    }

    /// Record one sampled adjacency/list write-lock acquisition with the
    /// time spent waiting for it.
    ///
    /// A no-op unless the `lock-metrics` feature is compiled in; the
    /// feature keeps the hot mutation paths free of timing overhead by
    /// default.
    pub fn record_lock_wait(&self, waited: Duration) {
        #[cfg(feature = "lock-metrics")]
        {
            self.adjacency_write_locks.fetch_add(1, Ordering::Relaxed);
            self.adjacency_lock_wait_nanos
                .fetch_add(waited.as_nanos() as u64, Ordering::Relaxed);
        }
        #[cfg(not(feature = "lock-metrics"))]
        {
            let _ = waited;
        }
    }

    /// Record a failed search (engine boundary).
    pub fn record_search_error(&self) {
        self.search_errors.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a failed search with its coarse error category (engine
    /// boundary). Also bumps the total counter.
    pub fn record_search_error_kind(&self, category: ErrorCategory) {
        self.search_errors.fetch_add(1, Ordering::Relaxed);
        self.search_error_kinds[error_category_index(category)].fetch_add(1, Ordering::Relaxed);
    }

    /// Record a failed upsert (engine boundary).
    pub fn record_upsert_error(&self) {
        self.upsert_errors.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a failed upsert with its coarse error category (engine
    /// boundary). Also bumps the total counter.
    pub fn record_upsert_error_kind(&self, category: ErrorCategory) {
        self.upsert_errors.fetch_add(1, Ordering::Relaxed);
        self.upsert_error_kinds[error_category_index(category)].fetch_add(1, Ordering::Relaxed);
    }

    /// Record a failed delete (engine boundary).
    pub fn record_delete_error(&self) {
        self.delete_errors.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a failed delete with its coarse error category (engine
    /// boundary). Also bumps the total counter.
    pub fn record_delete_error_kind(&self, category: ErrorCategory) {
        self.delete_errors.fetch_add(1, Ordering::Relaxed);
        self.delete_error_kinds[error_category_index(category)].fetch_add(1, Ordering::Relaxed);
    }

    /// Record a successful ANN index build of `tier`.
    pub fn record_index_build(&self, tier: IndexTier, elapsed: Duration) {
        match tier {
            IndexTier::Hnsw => {
                self.hnsw_builds.fetch_add(1, Ordering::Relaxed);
                self.hnsw_build_latency.record(elapsed.as_nanos() as u64);
            }
            IndexTier::Ivf => {
                self.ivf_builds.fetch_add(1, Ordering::Relaxed);
                self.ivf_build_latency.record(elapsed.as_nanos() as u64);
            }
        }
    }

    /// Record an ANN index build that failed after it was scheduled.
    pub fn record_index_build_failure(&self) {
        self.index_build_failures.fetch_add(1, Ordering::Relaxed);
    }

    /// Record that a persisted index failed validation on open and the
    /// collection fell back to exact scan.
    pub fn record_index_load_fallback(&self) {
        self.index_load_fallbacks.fetch_add(1, Ordering::Relaxed);
    }

    /// Record one committed compaction.
    pub fn record_compaction(&self, elapsed: Duration) {
        self.compactions.fetch_add(1, Ordering::Relaxed);
        let nanos = elapsed.as_nanos() as u64;
        self.compaction_latency.record(nanos);
        self.compaction_window.record(nanos);
    }

    /// Record a discarded compaction commit attempt (a concurrent write
    /// raced the temp-file rewrite phase).
    pub fn record_compaction_race_retry(&self) {
        self.compaction_race_retries.fetch_add(1, Ordering::Relaxed);
    }

    /// Record that compaction had to rewrite files while holding the store
    /// write lock after exhausting its lock-free attempts.
    pub fn record_compaction_contended(&self) {
        self.compaction_contended.fetch_add(1, Ordering::Relaxed);
    }

    /// Record that compaction was refused before writing anything because the
    /// target volume could not hold the temp files.
    pub fn record_compaction_space_rejection(&self) {
        self.compaction_space_rejections
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record one soft quota crossing (warn only, write still succeeds).
    pub fn record_quota_soft_hit(&self) {
        self.quota_soft_hits.fetch_add(1, Ordering::Relaxed);
    }

    /// Record one automatic bulk maintenance job skipped due to the soft
    /// byte quota.
    pub fn record_quota_soft_degraded(&self) {
        self.quota_soft_degraded.fetch_add(1, Ordering::Relaxed);
    }

    /// Record one hard quota rejection (growth refused).
    pub fn record_quota_hard_reject(&self) {
        self.quota_hard_rejects.fetch_add(1, Ordering::Relaxed);
    }

    /// Record one build or drain skipped by budget admission (`begin_build`
    /// refused). Exact scan keeps serving, so this is a degradation signal,
    /// not an error.
    pub fn record_build_budget_skip(&self) {
        self.build_budget_skips.fetch_add(1, Ordering::Relaxed);
    }

    /// Record one query whose effective ef_search was clamped to the
    /// configured cap.
    pub fn record_ef_search_clamp(&self) {
        self.ef_search_clamps.fetch_add(1, Ordering::Relaxed);
    }

    /// Record one committed WAL checkpoint (derived files flushed and the log
    /// truncated).
    pub fn record_checkpoint(&self, elapsed: Duration) {
        self.checkpoints.fetch_add(1, Ordering::Relaxed);
        let nanos = elapsed.as_nanos() as u64;
        self.checkpoint_latency.record(nanos);
        self.checkpoint_window.record(nanos);
    }

    /// Record one group-commit flush: `txns` transactions shared a single
    /// WAL fsync.
    pub fn record_wal_flush(&self, txns: usize) {
        self.wal_flushes.fetch_add(1, Ordering::Relaxed);
        self.wal_txns_flushed
            .fetch_add(txns as u64, Ordering::Relaxed);
    }

    /// Record the commit-queue depth observed when a flush started.
    pub fn record_apply_queue_depth(&self, depth: u64) {
        self.apply_queue_depth.store(depth, Ordering::Relaxed);
    }

    /// Record one transaction cancelled while still queued (definite
    /// failure: it never reached the WAL and can be retried immediately).
    pub fn record_commit_cancelled(&self) {
        self.commit_cancelled.fetch_add(1, Ordering::Relaxed);
    }

    /// Record `txns` transactions settled as *uncertain*: durable in the WAL,
    /// outcome decided by replay on reopen.
    pub fn record_commit_outcome_uncertain(&self, txns: u64) {
        self.commit_outcome_uncertain
            .fetch_add(txns, Ordering::Relaxed);
    }

    /// Record `files` stable snapshot entries that failed their seal check
    /// during the lock-free phase and had to be recopied under the gate.
    pub fn record_snapshot_stable_dirty(&self, files: u64) {
        self.snapshot_stable_dirty_total
            .fetch_add(files, Ordering::Relaxed);
    }

    /// Record how long one writer waited between enqueue and apply.
    pub fn record_apply_wait(&self, waited: Duration) {
        self.apply_wait_nanos
            .fetch_add(waited.as_nanos() as u64, Ordering::Relaxed);
    }

    /// Take a point-in-time snapshot. Counters may be slightly skewed
    /// relative to each other under concurrent recording.
    pub fn snapshot(&self) -> MetricsSnapshot {
        let started_unix_ms = self.started_unix_ms.load(Ordering::Relaxed);
        MetricsSnapshot {
            started_unix_ms,
            uptime_ms: unix_ms_now().saturating_sub(started_unix_ms),
            txns_applied: self.txns_applied.load(Ordering::Relaxed),
            points_upserted: self.points_upserted.load(Ordering::Relaxed),
            points_deleted: self.points_deleted.load(Ordering::Relaxed),
            apply_txn: self.apply_txn_latency.summary(),
            apply_txn_window: self.apply_txn_window.summary(),
            apply_queueing: self.apply_queueing_latency.summary(),
            wal_flush: self.wal_flush_latency.summary(),
            apply_records: self.apply_records_latency.summary(),
            apply_upsert_keys: self.apply_upsert_keys_latency.summary(),
            apply_upsert_vector: self.apply_upsert_vector_latency.summary(),
            apply_upsert_payload: self.apply_upsert_payload_latency.summary(),
            apply_upsert_index: self.apply_upsert_index_latency.summary(),

            search_total: self.search_total.load(Ordering::Relaxed),
            search_exact: self.search_exact.load(Ordering::Relaxed),
            search_ivf: self.search_ivf.load(Ordering::Relaxed),
            search_hnsw: self.search_hnsw.load(Ordering::Relaxed),
            search_quantized: self.search_quantized.load(Ordering::Relaxed),
            search_filtered: self.search_filtered.load(Ordering::Relaxed),
            search_errors: self.search_errors.load(Ordering::Relaxed),
            search_nprobe_retries: self.search_nprobe_retries.load(Ordering::Relaxed),
            search_iterative_expansions: self.search_iterative_expansions.load(Ordering::Relaxed),
            search_ef_retries: self.search_ef_retries.load(Ordering::Relaxed),
            search_version_reloads: self.search_version_reloads.load(Ordering::Relaxed),
            search_candidates_visited: self.search_candidates_visited.load(Ordering::Relaxed),
            search_candidates_decoded: self.search_candidates_decoded.load(Ordering::Relaxed),
            slow_queries: self.slow_queries.load(Ordering::Relaxed),
            get_total: self.get_total.load(Ordering::Relaxed),
            get_errors: self.get_errors.load(Ordering::Relaxed),
            get: self.get_latency.summary(),
            scroll_total: self.scroll_total.load(Ordering::Relaxed),
            scroll_errors: self.scroll_errors.load(Ordering::Relaxed),
            scroll: self.scroll_latency.summary(),
            search: self.search_latency.summary(),
            search_window: self.search_window.summary(),
            search_exact_scan: self.search_exact_scan_latency.summary(),
            search_exact_merge: self.search_exact_merge_latency.summary(),
            search_exact_finish: self.search_exact_finish_latency.summary(),

            adjacency_write_locks: self.adjacency_write_locks.load(Ordering::Relaxed),
            adjacency_lock_wait_nanos: self.adjacency_lock_wait_nanos.load(Ordering::Relaxed),

            upsert_errors: self.upsert_errors.load(Ordering::Relaxed),
            delete_errors: self.delete_errors.load(Ordering::Relaxed),
            search_errors_by_kind: self.errors_by_kind(&self.search_error_kinds),
            upsert_errors_by_kind: self.errors_by_kind(&self.upsert_error_kinds),
            delete_errors_by_kind: self.errors_by_kind(&self.delete_error_kinds),

            hnsw_builds: self.hnsw_builds.load(Ordering::Relaxed),
            ivf_builds: self.ivf_builds.load(Ordering::Relaxed),
            index_build_failures: self.index_build_failures.load(Ordering::Relaxed),
            index_load_fallbacks: self.index_load_fallbacks.load(Ordering::Relaxed),
            hnsw_build: self.hnsw_build_latency.summary(),
            ivf_build: self.ivf_build_latency.summary(),

            compactions: self.compactions.load(Ordering::Relaxed),
            compaction_race_retries: self.compaction_race_retries.load(Ordering::Relaxed),
            compaction_contended: self.compaction_contended.load(Ordering::Relaxed),
            compaction_space_rejections: self.compaction_space_rejections.load(Ordering::Relaxed),
            compaction: self.compaction_latency.summary(),
            compaction_window: self.compaction_window.summary(),

            checkpoints: self.checkpoints.load(Ordering::Relaxed),
            checkpoint: self.checkpoint_latency.summary(),
            checkpoint_window: self.checkpoint_window.summary(),
            quota_soft_hits: self.quota_soft_hits.load(Ordering::Relaxed),
            quota_soft_degraded: self.quota_soft_degraded.load(Ordering::Relaxed),
            quota_hard_rejects: self.quota_hard_rejects.load(Ordering::Relaxed),
            build_budget_skips: self.build_budget_skips.load(Ordering::Relaxed),
            ef_search_clamps: self.ef_search_clamps.load(Ordering::Relaxed),

            wal_flushes: self.wal_flushes.load(Ordering::Relaxed),
            wal_txns_flushed: self.wal_txns_flushed.load(Ordering::Relaxed),
            apply_queue_depth: self.apply_queue_depth.load(Ordering::Relaxed),
            apply_wait_nanos: self.apply_wait_nanos.load(Ordering::Relaxed),
            commit_cancelled: self.commit_cancelled.load(Ordering::Relaxed),
            commit_outcome_uncertain: self.commit_outcome_uncertain.load(Ordering::Relaxed),
            snapshot_stable_dirty_total: self
                .snapshot_stable_dirty_total
                .load(Ordering::Relaxed),
        }
    }

    fn errors_by_kind(&self, counters: &[AtomicU64; ERROR_CATEGORIES]) -> ErrorBreakdown {
        let mut breakdown = ErrorBreakdown::default();
        for (idx, counter) in counters.iter().enumerate() {
            let value = counter.load(Ordering::Relaxed);
            match idx {
                0 => breakdown.invalid_config = value,
                1 => breakdown.not_found = value,
                2 => breakdown.capacity = value,
                3 => breakdown.insufficient_space = value,
                4 => breakdown.corrupt_data = value,
                5 => breakdown.io = value,
                _ => breakdown.other = value,
            }
        }
        breakdown
    }

    /// Zero every counter and histogram and restart the stats window.
    ///
    /// Not atomic as a group: a snapshot concurrent with a reset may mix old
    /// and new values (comparable to `pg_stat_reset`). Recording during a
    /// reset is safe — every slot is a plain atomic.
    pub fn reset(&self) {
        self.started_unix_ms.store(unix_ms_now(), Ordering::Relaxed);
        for counter in [
            &self.txns_applied,
            &self.points_upserted,
            &self.points_deleted,
            &self.search_total,
            &self.search_exact,
            &self.search_ivf,
            &self.search_hnsw,
            &self.search_quantized,
            &self.search_filtered,
            &self.slow_queries,
            &self.search_errors,
            &self.search_nprobe_retries,
            &self.search_iterative_expansions,
            &self.search_ef_retries,
            &self.search_version_reloads,
            &self.search_candidates_visited,
            &self.search_candidates_decoded,
            &self.get_total,
            &self.get_errors,
            &self.scroll_total,
            &self.scroll_errors,
            &self.adjacency_write_locks,
            &self.adjacency_lock_wait_nanos,
            &self.upsert_errors,
            &self.delete_errors,
            &self.hnsw_builds,
            &self.ivf_builds,
            &self.index_build_failures,
            &self.index_load_fallbacks,
            &self.compactions,
            &self.compaction_race_retries,
            &self.compaction_contended,
            &self.compaction_space_rejections,
            &self.checkpoints,
            &self.quota_soft_hits,
            &self.quota_soft_degraded,
            &self.quota_hard_rejects,
            &self.build_budget_skips,
            &self.ef_search_clamps,
            &self.wal_flushes,
            &self.wal_txns_flushed,
            &self.apply_queue_depth,
            &self.apply_wait_nanos,
            &self.commit_cancelled,
            &self.commit_outcome_uncertain,
            &self.snapshot_stable_dirty_total,
        ] {
            counter.store(0, Ordering::Relaxed);
        }
        for array in [
            &self.search_error_kinds,
            &self.upsert_error_kinds,
            &self.delete_error_kinds,
        ] {
            for counter in array {
                counter.store(0, Ordering::Relaxed);
            }
        }
        for histogram in [
            &self.apply_txn_latency,
            &self.apply_queueing_latency,
            &self.wal_flush_latency,
            &self.apply_records_latency,
            &self.apply_upsert_keys_latency,
            &self.apply_upsert_vector_latency,
            &self.apply_upsert_payload_latency,
            &self.apply_upsert_index_latency,
            &self.search_latency,
            &self.search_exact_scan_latency,
            &self.search_exact_merge_latency,
            &self.search_exact_finish_latency,
            &self.get_latency,
            &self.scroll_latency,
            &self.hnsw_build_latency,
            &self.ivf_build_latency,
            &self.compaction_latency,
            &self.checkpoint_latency,
        ] {
            histogram.reset();
        }
        // Restart trailing windows from now.
        self.search_window.reset();
        self.apply_txn_window.reset();
        self.compaction_window.reset();
        self.checkpoint_window.reset();
    }
}
