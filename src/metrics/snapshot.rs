use serde::Serialize;

use super::histogram::{LatencySummary, WindowedSummary};
use super::types::ErrorBreakdown;

/// Serializable snapshot of [`Metrics`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct MetricsSnapshot {
    /// Unix millis when this stats window started (0 on wasm32).
    pub started_unix_ms: u64,
    /// Milliseconds since `started_unix_ms` at snapshot time.
    pub uptime_ms: u64,
    // Mutations.
    /// Transactions applied to the store since start.
    pub txns_applied: u64,
    /// Points upserted since start.
    pub points_upserted: u64,
    /// Points deleted since start.
    pub points_deleted: u64,
    /// Apply latency of one transaction on the commit-queue worker. The WAL
    /// fsync that precedes it is shared by the whole batch and is billed to
    /// the writers through `apply_wait_nanos`.
    pub apply_txn: LatencySummary,
    /// Windowed apply latency over the trailing window
    /// (`window_ms: 0` when windowing is disabled).
    pub apply_txn_window: WindowedSummary,
    /// Enqueue-to-worker-take delay per transaction.
    pub apply_queueing: LatencySummary,
    /// One WAL group-commit flush on the commit-queue worker.
    pub wal_flush: LatencySummary,
    /// Record-apply phase of one transaction.
    pub apply_records: LatencySummary,
    /// One upsert key/id publication.
    pub apply_upsert_keys: LatencySummary,
    /// One upsert vector write.
    pub apply_upsert_vector: LatencySummary,
    /// One upsert payload write.
    pub apply_upsert_payload: LatencySummary,
    /// One upsert index registration.
    pub apply_upsert_index: LatencySummary,

    // Searches.
    /// Total searches served across all paths.
    pub search_total: u64,
    /// Searches served by the exact (brute-force) path.
    pub search_exact: u64,
    /// Searches served by the IVF path.
    pub search_ivf: u64,
    /// Searches served by the HNSW path.
    pub search_hnsw: u64,
    /// Searches served by the quantized path.
    pub search_quantized: u64,
    /// Searches that ran with a filter predicate applied.
    pub search_filtered: u64,
    /// Searches that failed at the engine boundary.
    pub search_errors: u64,
    /// Filtered searches where IVF doubled its probe width.
    pub search_nprobe_retries: u64,
    /// Filtered searches where HNSW resumed from discarded candidates.
    pub search_iterative_expansions: u64,
    /// Filtered searches where HNSW doubled `ef`.
    pub search_ef_retries: u64,
    /// HNSW adjacency reads where the version double-read detected a
    /// concurrent mutation and reloaded the neighborhood.
    pub search_version_reloads: u64,
    /// Distinct nodes touched across every HNSW probe pass of one query,
    /// summed over all queries.
    pub search_candidates_visited: u64,
    /// Adjacency lists decoded across every HNSW probe pass, summed.
    pub search_candidates_decoded: u64,
    /// Slow-query threshold hits observed while the threshold is configured.
    pub slow_queries: u64,
    /// Single-point `get` calls (hits, misses and failures).
    pub get_total: u64,
    /// Failed `get` calls at the store.
    pub get_errors: u64,
    /// Single-point `get` latency.
    pub get: LatencySummary,
    /// Paged `scroll` calls (both plain and filtered).
    pub scroll_total: u64,
    /// Failed `scroll` pages at the store.
    pub scroll_errors: u64,
    /// `scroll` page latency (failed pages excluded).
    pub scroll: LatencySummary,
    /// End-to-end search latency across all serving paths.
    pub search: LatencySummary,
    /// Windowed search latency over the trailing window
    /// (`window_ms: 0` when windowing is disabled).
    pub search_window: WindowedSummary,
    /// Exact-search parallel scan (distance over live slots).
    pub search_exact_scan: LatencySummary,
    /// Exact-search heap merge plus top-K sort.
    pub search_exact_merge: LatencySummary,
    /// Exact-search result materialization.
    pub search_exact_finish: LatencySummary,

    /// Adjacency/list write-lock acquisitions; only grows with the
    /// `lock-metrics` feature enabled (stays 0 otherwise).
    pub adjacency_write_locks: u64,
    /// Cumulative wait time of those acquisitions, in nanoseconds.
    pub adjacency_lock_wait_nanos: u64,

    /// Upserts that failed at the engine boundary (validation, WAL, IO).
    pub upsert_errors: u64,
    /// Deletes that failed at the engine boundary.
    pub delete_errors: u64,
    /// Failed searches by coarse error category.
    pub search_errors_by_kind: ErrorBreakdown,
    /// Failed upserts by coarse error category.
    pub upsert_errors_by_kind: ErrorBreakdown,
    /// Failed deletes by coarse error category.
    pub delete_errors_by_kind: ErrorBreakdown,

    // Index lifecycle.
    /// HNSW indexes built (initial build or rebuild).
    pub hnsw_builds: u64,
    /// IVF indexes built (initial build or rebuild).
    pub ivf_builds: u64,
    /// ANN builds scheduled by maintenance that failed.
    pub index_build_failures: u64,
    /// Persisted indexes rejected on open, degrading to exact scan.
    pub index_load_fallbacks: u64,
    /// Duration of one whole HNSW index build.
    pub hnsw_build: LatencySummary,
    /// Duration of one whole IVF index build.
    pub ivf_build: LatencySummary,

    // Compaction.
    /// Compactions that ran to completion.
    pub compactions: u64,
    /// Compactions lost to a racing compact/segment swap and re-run.
    pub compaction_race_retries: u64,
    /// Compactions that observed contention with writes while running.
    pub compaction_contended: u64,
    /// Compactions refused up front because the target volume lacked space
    /// for the temp files.
    pub compaction_space_rejections: u64,
    /// Duration of one whole compaction run.
    pub compaction: LatencySummary,
    /// Windowed compaction latency over the trailing window.
    pub compaction_window: WindowedSummary,

    // WAL checkpoints.
    /// Checkpoints completed since store start.
    pub checkpoints: u64,
    /// One checkpoint (data files made durable, WAL trimmed).
    pub checkpoint: LatencySummary,
    /// Windowed checkpoint latency over the trailing window.
    pub checkpoint_window: WindowedSummary,
    /// Soft quota crossings observed (writes still succeeded).
    pub quota_soft_hits: u64,
    /// Automatic bulk maintenance jobs skipped because the soft byte quota
    /// was crossed.
    pub quota_soft_degraded: u64,
    /// Hard quota rejections observed (growth refused).
    pub quota_hard_rejects: u64,
    /// Builds and drains skipped because build/engine budget admission
    /// refused; the collection keeps serving exact scan.
    #[serde(default)]
    pub build_budget_skips: u64,
    /// Queries whose requested ef_search was clamped by the configured
    /// `max_query_ef_search` cap.
    #[serde(default)]
    pub ef_search_clamps: u64,

    // Commit queue.
    /// WAL batch flushes. Compare with `wal_txns_flushed` for the group size.
    pub wal_flushes: u64,
    /// Transactions carried by those flushes.
    pub wal_txns_flushed: u64,
    /// Queue depth observed at the last flush (gauge, not a counter).
    pub apply_queue_depth: u64,
    /// Cumulative time writers spent waiting for flush + apply, nanoseconds.
    pub apply_wait_nanos: u64,
    /// Transactions cancelled while still queued after a stall timeout:
    /// definite failures, never logged, safe to retry.
    #[serde(default)]
    pub commit_cancelled: u64,
    /// Transactions settled as uncertain: the record may be in the WAL, and
    /// replay on reopen decides whether they take effect.
    #[serde(default)]
    pub commit_outcome_uncertain: u64,
    /// Stable snapshot files whose seal changed during the lock-free copy
    /// phase and were recopied under the catch-up gate (expected zero).
    #[serde(default)]
    pub snapshot_stable_dirty_total: u64,
}
