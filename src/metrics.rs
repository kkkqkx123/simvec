//! Operational metrics for the local vector engine.
//!
//! Self-contained and wait-free: counters and latency histograms are plain
//! atomics, so recording never blocks the search or write paths. The crate
//! intentionally does not depend on a monitoring stack; [`MetricsSnapshot`]
//! is serializable so an embedder (sync / server layer) can
//! forward values into its own observability layer.
//!
//! Units: JSON snapshots carry nanoseconds (`*_nanos`, `*_ms` where named)
//! and plain counts; OpenMetrics renders every latency summary in seconds
//! (`*_sum` seconds, `*_count` observations, quantiles 0.5/0.95/0.99).
//! Exact min/max stay JSON-only because OpenMetrics summaries carry no
//! min/max fields.
//!
//! Instrumented paths, per collection:
//! - mutations: applied transactions, upserted/deleted points, apply latency
//!   (the in-memory/mmap apply of one transaction on the commit-queue
//!   worker; the WAL fsync it waits for is billed to the writer instead)
//! - searches: exact/IVF/HNSW path split, filtered queries, latency, and the
//!   accuracy-fallback retries that signal recall degradation under filters
//! - point reads: single-point `get` and paged `scroll` counts, errors and latency
//! - index lifecycle: build counts and latencies per tier, load-time
//!   fallbacks to exact scan
//! - compaction: commits, race retries, contended write-lock fallbacks,
//!   latency
//! - commit queue: group-commit flush counts and group size, queue depth, and
//!   cumulative writer wait time
//! - lock contention: adjacency/list write-lock acquisition counts and wait
//!   times (compiled in only with the `lock-metrics` feature, off by
//!   default), plus the version-double-read reloads observed on the HNSW
//!   search path

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

use parking_lot::{RwLock, RwLockWriteGuard};
use serde::Serialize;

use crate::error::ErrorCategory;

/// Number of power-of-two buckets in [`PowerLatencyHistogram`]. Bucket `i`
/// covers `[2^i, 2^(i+1))` nanoseconds; 64 buckets cover every `u64`.
const LATENCY_BUCKETS: usize = 64;

/// Wait-free latency histogram with power-of-two nanosecond buckets.
///
/// Trades percentile precision (factor-of-two bucket bounds) for wait-free
/// recording on hot search paths. Exact min/max are tracked alongside, so
/// outliers are never lost to bucket rounding.
///
/// Any duration fits without dynamic allocation. Percentile estimates are
/// reported as the upper bound of the bucket holding the target rank, i.e.
/// within a factor of two of the true value.
#[derive(Debug)]
pub struct PowerLatencyHistogram {
    count: AtomicU64,
    total_nanos: AtomicU64,
    min_nanos: AtomicU64,
    max_nanos: AtomicU64,
    buckets: [AtomicU64; LATENCY_BUCKETS],
}

impl Default for PowerLatencyHistogram {
    fn default() -> Self {
        Self::new()
    }
}

impl PowerLatencyHistogram {
    const fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
            total_nanos: AtomicU64::new(0),
            min_nanos: AtomicU64::new(u64::MAX),
            max_nanos: AtomicU64::new(0),
            buckets: [const { AtomicU64::new(0) }; LATENCY_BUCKETS],
        }
    }

    /// Record one observation.
    fn record(&self, nanos: u64) {
        self.count.fetch_add(1, Ordering::Relaxed);
        self.total_nanos.fetch_add(nanos, Ordering::Relaxed);
        self.min_nanos.fetch_min(nanos, Ordering::Relaxed);
        self.max_nanos.fetch_max(nanos, Ordering::Relaxed);
        let idx = if nanos == 0 {
            0
        } else {
            63 - nanos.leading_zeros() as usize
        };
        self.buckets[idx].fetch_add(1, Ordering::Relaxed);
    }

    /// Fold `other` into `self` (window-snapshot merging).
    fn merge_from(&self, other: &PowerLatencyHistogram) {
        let count = other.count.load(Ordering::Relaxed);
        if count == 0 {
            return;
        }
        self.count.fetch_add(count, Ordering::Relaxed);
        self.total_nanos
            .fetch_add(other.total_nanos.load(Ordering::Relaxed), Ordering::Relaxed);
        self.min_nanos
            .fetch_min(other.min_nanos.load(Ordering::Relaxed), Ordering::Relaxed);
        self.max_nanos
            .fetch_max(other.max_nanos.load(Ordering::Relaxed), Ordering::Relaxed);
        for (dst, src) in self.buckets.iter().zip(other.buckets.iter()) {
            dst.fetch_add(src.load(Ordering::Relaxed), Ordering::Relaxed);
        }
    }
    fn percentile(&self, total: u64, q: f64) -> Option<u64> {
        if total == 0 {
            return None;
        }
        let target = ((total as f64) * q).ceil() as u64;
        let mut cum = 0u64;
        for (i, bucket) in self.buckets.iter().enumerate() {
            cum += bucket.load(Ordering::Relaxed);
            if cum >= target {
                return Some(if i + 1 >= LATENCY_BUCKETS {
                    u64::MAX
                } else {
                    1u64 << (i + 1)
                });
            }
        }
        Some(u64::MAX)
    }

    fn summary(&self) -> LatencySummary {
        let count = self.count.load(Ordering::Relaxed);
        let total_nanos = self.total_nanos.load(Ordering::Relaxed);
        let (min_nanos, max_nanos) = if count == 0 {
            (None, None)
        } else {
            (
                Some(self.min_nanos.load(Ordering::Relaxed)),
                Some(self.max_nanos.load(Ordering::Relaxed)),
            )
        };
        LatencySummary {
            count,
            total_nanos,
            min_nanos,
            max_nanos,
            p50_nanos: self.percentile(count, 0.50),
            p95_nanos: self.percentile(count, 0.95),
            p99_nanos: self.percentile(count, 0.99),
        }
    }

    /// Zero every observation. Used by [`Metrics::reset`].
    fn reset(&self) {
        self.count.store(0, Ordering::Relaxed);
        self.total_nanos.store(0, Ordering::Relaxed);
        self.min_nanos.store(u64::MAX, Ordering::Relaxed);
        self.max_nanos.store(0, Ordering::Relaxed);
        for bucket in &self.buckets {
            bucket.store(0, Ordering::Relaxed);
        }
    }
}

/// Aggregate view of one latency histogram.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct LatencySummary {
    pub count: u64,
    pub total_nanos: u64,
    /// Smallest observation, or `None` when nothing was recorded.
    pub min_nanos: Option<u64>,
    /// Largest observation, or `None` when nothing was recorded.
    pub max_nanos: Option<u64>,
    pub p50_nanos: Option<u64>,
    pub p95_nanos: Option<u64>,
    pub p99_nanos: Option<u64>,
}

impl LatencySummary {
    /// Mean latency in nanoseconds, or `None` when nothing was recorded.
    pub fn avg_nanos(&self) -> Option<u64> {
        (self.count != 0).then(|| self.total_nanos / self.count)
    }
}

/// Number of time slices in a [`WindowedHistogram`] ring. Six slices make a
/// single stale-pollution event (the CAS-loser case below) cost at most
/// one sixth of the window.
const WINDOW_SLOTS: usize = 6;

#[derive(Debug)]
struct WindowSlot {
    /// Slice epoch + 1; 0 = empty slot.
    stamp: AtomicU64,
    hist: PowerLatencyHistogram,
}

/// Time-sliced ring of histograms covering the trailing `window_ms`.
///
/// Recording is wait-free within a slice (plain atomic ops). Rotation at a
/// slice boundary uses one CAS: the winner clears the slot and stamps the
/// new epoch, a loser records into the fresh slice without clearing — that
/// pollutes at most one slice of the window, the documented precision bound
/// of this P2 feature. Snapshots merge the buckets of every slot still
/// inside the window and recompute percentiles on the merged distribution.
#[derive(Debug)]
pub struct WindowedHistogram {
    /// Window length in milliseconds; 0 disables windowing entirely.
    window_ms: u64,
    slice_ms: u64,
    /// Monotonic-millis anchor (see [`mono_now_ms`]).
    origin_ms: AtomicU64,
    slots: [WindowSlot; WINDOW_SLOTS],
}

/// Windowed view of one latency series.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct WindowedSummary {
    /// Configured window length, milliseconds; 0 = windowing disabled.
    pub window_ms: u64,
    /// How much of the window actually holds samples — right after start or
    /// reset this is below `window_ms`.
    pub coverage_ms: u64,
    /// Merged summary across the active slices.
    pub summary: LatencySummary,
}

impl WindowedHistogram {
    fn new(window_ms: u64) -> Self {
        Self {
            window_ms,
            slice_ms: (window_ms / WINDOW_SLOTS as u64).max(1),
            origin_ms: AtomicU64::new(mono_now_ms()),
            slots: [const {
                WindowSlot {
                    stamp: AtomicU64::new(0),
                    hist: PowerLatencyHistogram::new(),
                }
            }; WINDOW_SLOTS],
        }
    }

    /// Record one observation, or drop it when windowing is disabled.
    fn record(&self, nanos: u64) {
        if self.window_ms == 0 {
            return;
        }
        let epoch = mono_now_ms()
            .saturating_sub(self.origin_ms.load(Ordering::Relaxed))
            / self.slice_ms;
        let slot = &self.slots[epoch as usize % WINDOW_SLOTS];
        let stamp = epoch + 1;
        let old = slot.stamp.load(Ordering::Relaxed);
        if old != stamp {
            // Slice boundary: the CAS winner clears the stale histogram and
            // stamps the new epoch; losers record anyway (≤ one slice of
            // stale-sample pollution).
            if slot
                .stamp
                .compare_exchange(old, stamp, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                slot.hist.reset();
            }
        }
        slot.hist.record(nanos);
    }

    /// Merge every slot still inside the window into one summary.
    fn summary(&self) -> WindowedSummary {
        if self.window_ms == 0 {
            return WindowedSummary::default();
        }
        let current_epoch = mono_now_ms()
            .saturating_sub(self.origin_ms.load(Ordering::Relaxed))
            / self.slice_ms;
        let merged = PowerLatencyHistogram::new();
        let mut active = 0u64;
        for slot in &self.slots {
            let stamp = slot.stamp.load(Ordering::Relaxed);
            if stamp == 0 {
                continue;
            }
            let epoch = stamp - 1;
            if current_epoch.saturating_sub(epoch) < WINDOW_SLOTS as u64 {
                merged.merge_from(&slot.hist);
                active += 1;
            }
        }
        WindowedSummary {
            window_ms: self.window_ms,
            coverage_ms: active * self.slice_ms,
            summary: merged.summary(),
        }
    }

    /// Drop every observation and restart the window origin.
    fn reset(&self) {
        self.origin_ms.store(mono_now_ms(), Ordering::Relaxed);
        for slot in &self.slots {
            slot.stamp.store(0, Ordering::Relaxed);
            slot.hist.reset();
        }
    }
}

/// Monotonic milliseconds since process start (0 on wasm32, which has no
/// `Instant`). Tests may pin the value through the thread-local override.
pub(crate) fn mono_now_ms() -> u64 {
    #[cfg(test)]
    {
        let pinned = CLOCK_MS.with(|c| c.get());
        if let Some(ms) = pinned {
            return ms;
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        0
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        static START: OnceLock<std::time::Instant> = OnceLock::new();
        START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_millis() as u64
    }
}

// Test-only wall clock pin for deterministic window rotation tests.
#[cfg(test)]
thread_local! {
    static CLOCK_MS: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Search execution path taken for a query.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum SearchPath {
    Exact,
    Ivf,
    Hnsw,
    Quantized,
}

impl SearchPath {
    /// Stable lowercase name for logs and OpenMetrics.
    pub fn as_str(&self) -> &'static str {
        match self {
            SearchPath::Exact => "exact",
            SearchPath::Ivf => "ivf",
            SearchPath::Hnsw => "hnsw",
            SearchPath::Quantized => "quantized",
        }
    }
}

/// One-shot execution statistics of a single search, returned by
/// `LocalVectorEngine::search_stats` and the CLI `explain --exec` path.
///
/// `candidates_visited`/`candidates_decoded` are `None` when the serving
/// path exposes no probe statistics (exact/quantized scans); they count the
/// work of every accuracy-retry pass of one query.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct SearchExecStats {
    /// Serving path actually taken (`exact`/`ivf`/`hnsw`/`quantized`).
    pub path: String,
    pub filtered: bool,
    /// Effective top-K width the query ran with.
    pub k: usize,
    /// Hits returned after threshold/paging post-processing.
    pub results: usize,
    /// Accuracy fallback passes taken (nprobe doubling, iterative
    /// expansion, ef doubling).
    pub retries: u64,
    pub candidates_visited: Option<u64>,
    pub candidates_decoded: Option<u64>,
    pub elapsed_ms: f64,
}

/// Per-category error counts for one operation type.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct ErrorBreakdown {
    pub invalid_config: u64,
    pub not_found: u64,
    pub capacity: u64,
    pub insufficient_space: u64,
    pub corrupt_data: u64,
    pub io: u64,
    pub other: u64,
}

/// Category slot order for the per-category atomic arrays on [`Metrics`].
fn error_category_index(category: ErrorCategory) -> usize {
    match category {
        ErrorCategory::InvalidConfig => 0,
        ErrorCategory::NotFound => 1,
        ErrorCategory::Capacity => 2,
        ErrorCategory::InsufficientSpace => 3,
        ErrorCategory::CorruptData => 4,
        ErrorCategory::Io => 5,
        ErrorCategory::Other => 6,
    }
}

const ERROR_CATEGORIES: usize = 7;

/// Slow-query threshold in milliseconds from `SIMVEC_SLOW_QUERY_MS`.
///
/// Parsed once per process (like `SIMVEC_QUERY_PROFILE`); `None` disables
/// the check entirely. Logging only records outliers — it never cancels or
/// retries a legitimately slow query. Stderr lines are throttled to one per
/// second process-wide so a hot workload cannot flood the log; the counter
/// still counts every hit and the tracing event still fires per hit.
fn slow_query_threshold_ms() -> Option<u64> {
    static THRESHOLD: OnceLock<Option<u64>> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        std::env::var("SIMVEC_SLOW_QUERY_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&ms| ms > 0)
    })
}

/// Whether a slow-query stderr line may fire now (at most one per second).
fn slow_query_log_due() -> bool {
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    let now = unix_ms_now();
    let last = LAST_MS.load(Ordering::Relaxed);
    if now.saturating_sub(last) < 1000 {
        return false;
    }
    LAST_MS
        .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
}

/// Accuracy fallback triggered because a filter left too few results.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchRetry {
    /// IVF widened the probe width (`nprobe` doubling).
    NprobeDoubling,
    /// HNSW resumed from candidates discarded by a previous pass.
    IterativeExpansion,
    /// HNSW doubled `ef` as the last resort.
    EfDoubling,
}

/// ANN index tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexTier {
    Hnsw,
    Ivf,
}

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
    quota_hard_rejects: AtomicU64,

    /// WAL batch flushes. Paired with `wal_txns_flushed` this is the group
    /// size: a ratio above 1 means concurrent writers shared an fsync.
    wal_flushes: AtomicU64,
    /// Transactions carried by those flushes.
    wal_txns_flushed: AtomicU64,
    /// Queue depth observed at the last flush (gauge).
    apply_queue_depth: AtomicU64,
    /// Cumulative time writers spent waiting for flush + apply, nanoseconds.
    apply_wait_nanos: AtomicU64,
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
            quota_hard_rejects: AtomicU64::new(0),
            wal_flushes: AtomicU64::new(0),
            wal_txns_flushed: AtomicU64::new(0),
            apply_queue_depth: AtomicU64::new(0),
            apply_wait_nanos: AtomicU64::new(0),
        }
    }
}

/// Trailing window length for [`WindowedHistogram`], from
/// `SIMVEC_METRICS_WINDOW_SECS` (default 300 s; 0 disables windowing).
fn window_ms_from_env() -> u64 {
    std::env::var("SIMVEC_METRICS_WINDOW_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|secs| secs.saturating_mul(1000))
        .unwrap_or(300_000)
}

/// Wall-clock millis since the unix epoch, or 0 on platforms without a
/// usable clock (wasm32-unknown-unknown panics in `SystemTime::now`).
pub(crate) fn unix_ms_now() -> u64 {
    #[cfg(target_arch = "wasm32")]
    {
        0
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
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
        self.search_error_kinds[error_category_index(category)]
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record a failed upsert (engine boundary).
    pub fn record_upsert_error(&self) {
        self.upsert_errors.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a failed upsert with its coarse error category (engine
    /// boundary). Also bumps the total counter.
    pub fn record_upsert_error_kind(&self, category: ErrorCategory) {
        self.upsert_errors.fetch_add(1, Ordering::Relaxed);
        self.upsert_error_kinds[error_category_index(category)]
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record a failed delete (engine boundary).
    pub fn record_delete_error(&self) {
        self.delete_errors.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a failed delete with its coarse error category (engine
    /// boundary). Also bumps the total counter.
    pub fn record_delete_error_kind(&self, category: ErrorCategory) {
        self.delete_errors.fetch_add(1, Ordering::Relaxed);
        self.delete_error_kinds[error_category_index(category)]
            .fetch_add(1, Ordering::Relaxed);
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

    /// Record one hard quota rejection (growth refused).
    pub fn record_quota_hard_reject(&self) {
        self.quota_hard_rejects.fetch_add(1, Ordering::Relaxed);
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
            quota_hard_rejects: self.quota_hard_rejects.load(Ordering::Relaxed),

            wal_flushes: self.wal_flushes.load(Ordering::Relaxed),
            wal_txns_flushed: self.wal_txns_flushed.load(Ordering::Relaxed),
            apply_queue_depth: self.apply_queue_depth.load(Ordering::Relaxed),
            apply_wait_nanos: self.apply_wait_nanos.load(Ordering::Relaxed),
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
            &self.quota_hard_rejects,
            &self.wal_flushes,
            &self.wal_txns_flushed,
            &self.apply_queue_depth,
            &self.apply_wait_nanos,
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

/// Serializable snapshot of [`Metrics`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct MetricsSnapshot {
    /// Unix millis when this stats window started (0 on wasm32).
    pub started_unix_ms: u64,
    /// Milliseconds since `started_unix_ms` at snapshot time.
    pub uptime_ms: u64,
    // Mutations.
    pub txns_applied: u64,
    pub points_upserted: u64,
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
    pub search_total: u64,
    pub search_exact: u64,
    pub search_ivf: u64,
    pub search_hnsw: u64,
    pub search_quantized: u64,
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
    pub get: LatencySummary,
    /// Paged `scroll` calls (both plain and filtered).
    pub scroll_total: u64,
    /// Failed `scroll` pages at the store.
    pub scroll_errors: u64,
    pub scroll: LatencySummary,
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
    pub hnsw_builds: u64,
    pub ivf_builds: u64,
    /// ANN builds scheduled by maintenance that failed.
    pub index_build_failures: u64,
    /// Persisted indexes rejected on open, degrading to exact scan.
    pub index_load_fallbacks: u64,
    pub hnsw_build: LatencySummary,
    pub ivf_build: LatencySummary,

    // Compaction.
    pub compactions: u64,
    pub compaction_race_retries: u64,
    pub compaction_contended: u64,
    /// Compactions refused up front because the target volume lacked space
    /// for the temp files.
    pub compaction_space_rejections: u64,
    pub compaction: LatencySummary,
    /// Windowed compaction latency over the trailing window.
    pub compaction_window: WindowedSummary,

    // WAL checkpoints.
    pub checkpoints: u64,
    pub checkpoint: LatencySummary,
    /// Windowed checkpoint latency over the trailing window.
    pub checkpoint_window: WindowedSummary,
    /// Soft quota crossings observed (writes still succeeded).
    pub quota_soft_hits: u64,
    /// Hard quota rejections observed (growth refused).
    pub quota_hard_rejects: u64,

    // Commit queue.
    /// WAL batch flushes. Compare with `wal_txns_flushed` for the group size.
    pub wal_flushes: u64,
    /// Transactions carried by those flushes.
    pub wal_txns_flushed: u64,
    /// Queue depth observed at the last flush (gauge, not a counter).
    pub apply_queue_depth: u64,
    /// Cumulative time writers spent waiting for flush + apply, nanoseconds.
    pub apply_wait_nanos: u64,
}

impl MetricsSnapshot {
    /// Render this snapshot as OpenMetrics text, ready to serve from an
    /// HTTP endpoint. Pure formatting — no dependencies, no I/O.
    ///
    /// `prefix` is the metric name prefix (e.g. `simvec`); `labels` is a
    /// pre-joined label list without braces (e.g. `collection="c"`), or
    /// empty. Latency summaries are exported as OpenMetrics `summary`
    /// families (seconds, quantiles 0.5/0.95/0.99 plus `_sum`/`_count`);
    /// exact min/max stay in the JSON snapshot only. The output ends with
    /// the OpenMetrics `# EOF` sentinel.
    pub fn to_openmetrics(&self, prefix: &str, labels: &str) -> String {
        let mut out = String::with_capacity(8 * 1024);
        // Queue depth and process-window gauges.
        om_gauge(&mut out, prefix, labels, "apply_queue_depth", self.apply_queue_depth as f64);
        om_gauge(&mut out, prefix, labels, "uptime_seconds", self.uptime_ms as f64 / 1e3);
        // Mutations.
        om_counter(&mut out, prefix, labels, "txns_applied", self.txns_applied);
        om_counter(&mut out, prefix, labels, "points_upserted", self.points_upserted);
        om_counter(&mut out, prefix, labels, "points_deleted", self.points_deleted);
        // Searches.
        om_counter(&mut out, prefix, labels, "search_total", self.search_total);
        om_counter(&mut out, prefix, labels, "search_exact", self.search_exact);
        om_counter(&mut out, prefix, labels, "search_ivf", self.search_ivf);
        om_counter(&mut out, prefix, labels, "search_hnsw", self.search_hnsw);
        om_counter(&mut out, prefix, labels, "search_quantized", self.search_quantized);
        om_counter(&mut out, prefix, labels, "search_filtered", self.search_filtered);
        om_counter(&mut out, prefix, labels, "slow_queries", self.slow_queries);
        om_counter(&mut out, prefix, labels, "search_errors", self.search_errors);
        om_counter(&mut out, prefix, labels, "search_nprobe_retries", self.search_nprobe_retries);
        om_counter(&mut out, prefix, labels, "search_iterative_expansions", self.search_iterative_expansions);
        om_counter(&mut out, prefix, labels, "search_ef_retries", self.search_ef_retries);
        om_counter(&mut out, prefix, labels, "search_version_reloads", self.search_version_reloads);
        om_counter(&mut out, prefix, labels, "search_candidates_visited", self.search_candidates_visited);
        om_counter(&mut out, prefix, labels, "search_candidates_decoded", self.search_candidates_decoded);
        om_counter(&mut out, prefix, labels, "get_total", self.get_total);
        om_counter(&mut out, prefix, labels, "get_errors", self.get_errors);
        om_counter(&mut out, prefix, labels, "scroll_total", self.scroll_total);
        om_counter(&mut out, prefix, labels, "scroll_errors", self.scroll_errors);
        // Lock contention.
        om_counter(&mut out, prefix, labels, "adjacency_write_locks", self.adjacency_write_locks);
        om_counter(&mut out, prefix, labels, "adjacency_lock_wait_nanos", self.adjacency_lock_wait_nanos);
        // Error totals and categories.
        om_counter(&mut out, prefix, labels, "upsert_errors", self.upsert_errors);
        om_counter(&mut out, prefix, labels, "delete_errors", self.delete_errors);
        om_error_breakdown(&mut out, prefix, labels, "search_errors_by_kind", &self.search_errors_by_kind);
        om_error_breakdown(&mut out, prefix, labels, "upsert_errors_by_kind", &self.upsert_errors_by_kind);
        om_error_breakdown(&mut out, prefix, labels, "delete_errors_by_kind", &self.delete_errors_by_kind);
        // Index lifecycle.
        om_counter(&mut out, prefix, labels, "hnsw_builds", self.hnsw_builds);
        om_counter(&mut out, prefix, labels, "ivf_builds", self.ivf_builds);
        om_counter(&mut out, prefix, labels, "index_build_failures", self.index_build_failures);
        om_counter(&mut out, prefix, labels, "index_load_fallbacks", self.index_load_fallbacks);
        // Compaction.
        om_counter(&mut out, prefix, labels, "compactions", self.compactions);
        om_counter(&mut out, prefix, labels, "compaction_race_retries", self.compaction_race_retries);
        om_counter(&mut out, prefix, labels, "compaction_contended", self.compaction_contended);
        om_counter(&mut out, prefix, labels, "compaction_space_rejections", self.compaction_space_rejections);
        // Checkpoints and quotas.
        om_counter(&mut out, prefix, labels, "checkpoints", self.checkpoints);
        om_counter(&mut out, prefix, labels, "quota_soft_hits", self.quota_soft_hits);
        om_counter(&mut out, prefix, labels, "quota_hard_rejects", self.quota_hard_rejects);
        // Commit queue.
        om_counter(&mut out, prefix, labels, "wal_flushes", self.wal_flushes);
        om_counter(&mut out, prefix, labels, "wal_txns_flushed", self.wal_txns_flushed);
        om_counter(&mut out, prefix, labels, "apply_wait_nanos", self.apply_wait_nanos);
        // Trailing windows: metadata gauges plus the merged distribution.
        for (name, window) in [
            ("search_window", &self.search_window),
            ("apply_txn_window", &self.apply_txn_window),
            ("compaction_window", &self.compaction_window),
            ("checkpoint_window", &self.checkpoint_window),
        ] {
            let length_name = format!("{name}_ms");
            let coverage_name = format!("{name}_coverage_ms");
            om_gauge(&mut out, prefix, labels, &length_name, window.window_ms as f64);
            om_gauge(
                &mut out,
                prefix,
                labels,
                &coverage_name,
                window.coverage_ms as f64,
            );
            om_summary(&mut out, prefix, labels, name, &window.summary);
        }
        // Latency summaries (seconds).
        for (name, summary) in [
            ("apply_txn", &self.apply_txn),
            ("apply_queueing", &self.apply_queueing),
            ("wal_flush", &self.wal_flush),
            ("apply_records", &self.apply_records),
            ("apply_upsert_keys", &self.apply_upsert_keys),
            ("apply_upsert_vector", &self.apply_upsert_vector),
            ("apply_upsert_payload", &self.apply_upsert_payload),
            ("apply_upsert_index", &self.apply_upsert_index),
            ("search", &self.search),
            ("search_exact_scan", &self.search_exact_scan),
            ("search_exact_merge", &self.search_exact_merge),
            ("search_exact_finish", &self.search_exact_finish),
            ("get", &self.get),
            ("scroll", &self.scroll),
            ("hnsw_build", &self.hnsw_build),
            ("ivf_build", &self.ivf_build),
            ("compaction", &self.compaction),
            ("checkpoint", &self.checkpoint),
        ] {
            om_summary(&mut out, prefix, labels, name, summary);
        }
        out.push_str("# EOF\n");
        out
    }
}

fn om_counter(out: &mut String, prefix: &str, labels: &str, name: &str, value: u64) {
    out.push_str(&format!("# TYPE {prefix}_{name} counter\n"));
    om_counter_sample(out, prefix, labels, name, value);
}

fn om_counter_sample(out: &mut String, prefix: &str, labels: &str, name: &str, value: u64) {
    let sample = if name.ends_with("_total") {
        name.to_string()
    } else {
        format!("{name}_total")
    };
    out.push_str(&format!("{prefix}_{sample}{{{labels}}} {value}\n"));
}

fn om_gauge(out: &mut String, prefix: &str, labels: &str, name: &str, value: f64) {
    out.push_str(&format!("# TYPE {prefix}_{name} gauge\n"));
    out.push_str(&format!("{prefix}_{name}{{{labels}}} {}\n", om_number(value)));
}

/// One OpenMetrics number: integral values stay integral.
fn om_number(value: f64) -> String {
    if value.fract() == 0.0 && value.abs() < 9.0e15 {
        format!("{}", value as i64)
    } else {
        format!("{value}")
    }
}

/// Merge the caller's label list with an extra `key="value"` pair.
fn om_label_pairs(labels: &str, extra: &str) -> String {
    if labels.is_empty() {
        extra.to_string()
    } else {
        format!("{labels},{extra}")
    }
}

fn om_join_labels(labels: &str, extra: &str) -> String {
    format!("{{{}}}", om_label_pairs(labels, extra))
}

fn om_summary(
    out: &mut String,
    prefix: &str,
    labels: &str,
    name: &str,
    summary: &LatencySummary,
) {
    out.push_str(&format!("# TYPE {prefix}_{name} summary\n"));
    for (quantile, nanos) in [
        ("0.5", summary.p50_nanos),
        ("0.95", summary.p95_nanos),
        ("0.99", summary.p99_nanos),
    ] {
        if let Some(nanos) = nanos {
            let q = om_join_labels(labels, &format!("quantile=\"{quantile}\""));
            out.push_str(&format!(
                "{prefix}_{name}{q} {}\n",
                om_number(nanos as f64 / 1e9)
            ));
        }
    }
    let seconds = summary.total_nanos as f64 / 1e9;
    out.push_str(&format!(
        "{prefix}_{name}_sum{{{labels}}} {}\n",
        om_number(seconds)
    ));
    out.push_str(&format!(
        "{prefix}_{name}_count{{{labels}}} {}\n",
        summary.count
    ));
}

fn om_error_breakdown(
    out: &mut String,
    prefix: &str,
    labels: &str,
    name: &str,
    breakdown: &ErrorBreakdown,
) {
    out.push_str(&format!("# TYPE {prefix}_{name} counter\n"));
    for (kind, value) in [
        ("invalid_config", breakdown.invalid_config),
        ("not_found", breakdown.not_found),
        ("capacity", breakdown.capacity),
        ("insufficient_space", breakdown.insufficient_space),
        ("corrupt_data", breakdown.corrupt_data),
        ("io", breakdown.io),
        ("other", breakdown.other),
    ] {
        let lbl = om_label_pairs(labels, &format!("kind=\"{kind}\""));
        om_counter_sample(out, prefix, &lbl, name, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_percentiles_within_factor_of_two() {
        let h = PowerLatencyHistogram::new();
        for ns in [100u64, 200, 300] {
            h.record(ns);
        }
        let s = h.summary();
        assert_eq!(s.count, 3);
        assert_eq!(s.total_nanos, 600);
        assert_eq!(s.avg_nanos(), Some(200));
        // Exact min/max survive the bucket rounding.
        assert_eq!(s.min_nanos, Some(100));
        assert_eq!(s.max_nanos, Some(300));
        // Median is 200ns; bucket upper bounds are powers of two.
        assert_eq!(s.p50_nanos, Some(256));
        assert_eq!(s.p99_nanos, Some(512));
    }

    #[test]
    fn histogram_empty_summary() {
        let h = PowerLatencyHistogram::new();
        assert_eq!(h.summary(), LatencySummary::default());
    }

    #[test]
    fn histogram_extreme_durations_stay_in_range() {
        let h = PowerLatencyHistogram::new();
        h.record(0);
        h.record(u64::MAX);
        let s = h.summary();
        // Rank 1 is the 0ns sample in bucket 0 ([1, 2)); the max-latency
        // sample saturates the last bucket.
        assert_eq!(s.p50_nanos, Some(2));
        assert_eq!(s.p99_nanos, Some(u64::MAX));
        assert_eq!(s.min_nanos, Some(0));
        assert_eq!(s.max_nanos, Some(u64::MAX));
    }

    #[test]
    fn histogram_reset_clears_observations() {
        let h = PowerLatencyHistogram::new();
        h.record(42);
        h.reset();
        assert_eq!(h.summary(), LatencySummary::default());
    }

    #[test]
    fn metrics_record_and_snapshot() {
        let m = Metrics::default();
        m.record_apply_txn(3, 1, Duration::from_micros(10));
        m.record_search(SearchPath::Hnsw, true, 10, Duration::from_micros(20));
        m.record_search(SearchPath::Exact, false, 5, Duration::from_micros(5));
        m.record_search_retry(SearchRetry::IterativeExpansion);
        m.record_version_reload();
        m.record_probe_stats(120, 40);
        m.record_probe_stats(30, 10);
        m.record_index_build(IndexTier::Ivf, Duration::from_millis(4));
        m.record_index_build_failure();
        m.record_index_load_fallback();
        m.record_apply_queueing(Duration::from_micros(3));
        m.record_wal_flush_latency(Duration::from_micros(4));
        m.record_apply_records(Duration::from_micros(6));
        m.record_search_exact_scan(Duration::from_micros(7));
        m.record_search_exact_merge(Duration::from_micros(8));
        m.record_search_exact_finish(Duration::from_micros(9));
        m.record_compaction(Duration::from_millis(8));
        m.record_compaction_race_retry();
        m.record_search_error_kind(crate::error::ErrorCategory::CorruptData);
        m.record_upsert_error_kind(crate::error::ErrorCategory::Capacity);
        m.record_delete_error_kind(crate::error::ErrorCategory::Other);

        let s = m.snapshot();
        assert_eq!(s.txns_applied, 1);
        assert_eq!(s.points_upserted, 3);
        assert_eq!(s.points_deleted, 1);
        assert_eq!(s.search_total, 2);
        assert_eq!(s.search_hnsw, 1);
        assert_eq!(s.search_exact, 1);
        assert_eq!(s.search_filtered, 1);
        assert_eq!(s.search_iterative_expansions, 1);
        assert_eq!(s.search_version_reloads, 1);
        assert_eq!(s.search_candidates_visited, 150);
        assert_eq!(s.search_candidates_decoded, 50);
        // Lock metrics stay zero unless the `lock-metrics` feature records
        // them; the fields must exist in every build for downstream samplers.
        assert_eq!(s.adjacency_write_locks, 0);
        assert_eq!(s.adjacency_lock_wait_nanos, 0);
        assert_eq!(s.ivf_builds, 1);
        assert_eq!(s.index_build_failures, 1);
        assert_eq!(s.index_load_fallbacks, 1);
        assert_eq!(s.compactions, 1);
        assert_eq!(s.compaction_race_retries, 1);
        assert_eq!(s.search_errors, 1);
        assert_eq!(s.upsert_errors, 1);
        assert_eq!(s.delete_errors, 1);
        assert_eq!(s.search_errors_by_kind.corrupt_data, 1);
        assert_eq!(s.upsert_errors_by_kind.capacity, 1);
        assert_eq!(s.delete_errors_by_kind.other, 1);
        assert_eq!(s.search.min_nanos, Some(5_000));
        assert_eq!(s.search.max_nanos, Some(20_000));
        assert!(s.started_unix_ms > 0 || cfg!(target_arch = "wasm32"));

        // Snapshot is JSON serializable for downstream forwarding.
        let json = serde_json::to_string(&s).unwrap();
        assert!(json.contains("\"search_total\":2"));
    }

    #[test]
    fn metrics_reset_restarts_the_window() {
        let m = Metrics::default();
        m.record_search(SearchPath::Hnsw, false, 10, Duration::from_millis(1));
        m.record_probe_stats(7, 3);
        m.record_upsert_error_kind(crate::error::ErrorCategory::Io);
        m.reset();
        let s = m.snapshot();
        assert_eq!(s.search_total, 0);
        assert_eq!(s.search_candidates_visited, 0);
        assert_eq!(s.upsert_errors, 0);
        assert_eq!(s.upsert_errors_by_kind.io, 0);
        assert_eq!(s.search.count, 0);
        assert_eq!(s.search.min_nanos, None);
        assert_eq!(s.search.max_nanos, None);
    }

    #[test]
    fn slow_query_log_respects_threshold() {
        // Threshold parsing is process-global; exercise only the disabled
        // path here (no env set in tests) and the record call must not panic.
        let m = Metrics::default();
        m.record_search(SearchPath::Exact, false, 1, Duration::from_secs(0));
        assert_eq!(m.snapshot().search_total, 1);
    }

    #[test]
    fn openmetrics_rendering_is_well_formed() {
        let m = Metrics::default();
        m.record_search(SearchPath::Hnsw, true, 10, Duration::from_millis(2));
        m.record_upsert_error_kind(crate::error::ErrorCategory::CorruptData);
        let s = m.snapshot();
        let text = s.to_openmetrics("simvec", "collection=\"c\"");
        assert!(text.contains("# TYPE simvec_search_total counter"));
        assert!(text.contains("simvec_search_total{collection=\"c\"} 1"));
        assert!(text.contains("# TYPE simvec_search summary"));
        assert!(text.contains("simvec_search{collection=\"c\",quantile=\"0.5\"}"));
        assert!(text.contains("simvec_search_sum{collection=\"c\"}"));
        assert!(text.contains("simvec_search_count{collection=\"c\"} 1"));
        assert!(text.contains(
            "simvec_upsert_errors_by_kind_total{collection=\"c\",kind=\"corrupt_data\"} 1"
        ));
        assert!(text.contains("# TYPE simvec_search_window_ms gauge"));
        assert!(text.contains("# TYPE simvec_search_window summary"));
        // 2ms -> 0.002 seconds.
        assert!(text.contains("0.002"));
        assert!(text.ends_with("# EOF\n"));
        // Empty labels stay syntactically valid.
        let bare = s.to_openmetrics("simvec", "");
        assert!(bare.contains("simvec_search_total{} 1"));
    }

    #[test]
    fn windowed_histogram_rotates_and_evicts() {
        CLOCK_MS.with(|c| c.set(Some(0)));
        let h = WindowedHistogram::new(6_000); // 6 slices × 1 s
        h.record(100);
        let s = h.summary();
        assert_eq!(s.window_ms, 6_000);
        assert_eq!(s.summary.count, 1);
        assert_eq!(s.summary.max_nanos, Some(100));
        // Two slices later both samples are still inside the window.
        CLOCK_MS.with(|c| c.set(Some(2_500)));
        h.record(300);
        let s = h.summary();
        assert_eq!(s.summary.count, 2);
        assert_eq!(s.coverage_ms, 2_000); // two active slices (epoch 0 and 2)
        // Past the full window: only the fresh sample survives.
        CLOCK_MS.with(|c| c.set(Some(60_000)));
        h.record(500);
        let s = h.summary();
        assert_eq!(s.summary.count, 1);
        assert_eq!(s.summary.min_nanos, Some(500));
        CLOCK_MS.with(|c| c.set(None));
    }

    #[test]
    fn windowed_histogram_disabled_drops_records() {
        let h = WindowedHistogram::new(0);
        h.record(1);
        let s = h.summary();
        assert_eq!(s.window_ms, 0);
        assert_eq!(s.summary.count, 0);
    }

    #[test]
    fn windowed_histogram_reset_clears_samples() {
        CLOCK_MS.with(|c| c.set(Some(0)));
        let h = WindowedHistogram::new(6_000);
        h.record(100);
        h.reset();
        let s = h.summary();
        assert_eq!(s.summary.count, 0);
        assert_eq!(s.coverage_ms, 0);
        CLOCK_MS.with(|c| c.set(None));
    }

    #[test]
    fn metrics_snapshot_carries_window_summaries() {
        let m = Metrics::default();
        m.record_search(SearchPath::Hnsw, false, 5, Duration::from_micros(20));
        m.record_apply_txn(1, 0, Duration::from_micros(30));
        let s = m.snapshot();
        // Default env config enables a 300 s window.
        assert_eq!(s.search_window.window_ms, 300_000);
        assert_eq!(s.search_window.summary.count, 1);
        assert_eq!(s.apply_txn_window.summary.count, 1);
        // JSON stays serializable with the new fields.
        let json = serde_json::to_string(&s).unwrap();
        assert!(json.contains("\"search_window\""));
        // Reset zeroes the windows alongside the cumulative counters.
        m.reset();
        let s = m.snapshot();
        assert_eq!(s.search_total, 0);
        assert_eq!(s.search_window.summary.count, 0);
        assert_eq!(s.apply_txn_window.summary.count, 0);
    }

    #[test]
    fn maintenance_windows_track_records() {
        let m = Metrics::default();
        m.record_checkpoint(Duration::from_micros(40));
        m.record_compaction(Duration::from_micros(50));
        let s = m.snapshot();
        assert_eq!(s.checkpoints, 1);
        assert_eq!(s.compactions, 1);
        assert_eq!(s.checkpoint_window.summary.count, 1);
        assert_eq!(s.compaction_window.summary.count, 1);
        assert_eq!(s.slow_queries, 0);
        let text = s.to_openmetrics("simvec", "collection=\"c\"");
        assert!(text.contains("simvec_slow_queries_total{collection=\"c\"} 0"));
        m.reset();
        let s = m.snapshot();
        assert_eq!(s.checkpoints, 0);
        assert_eq!(s.compactions, 0);
        assert_eq!(s.checkpoint_window.summary.count, 0);
        assert_eq!(s.compaction_window.summary.count, 0);
    }
}
