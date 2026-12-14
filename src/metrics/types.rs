use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::error::ErrorCategory;

use super::histogram::unix_ms_now;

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
pub(crate) fn error_category_index(category: ErrorCategory) -> usize {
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

pub(crate) const ERROR_CATEGORIES: usize = 7;

/// Slow-query threshold in milliseconds from `SIMVEC_SLOW_QUERY_MS`.
///
/// Parsed once per process (like `SIMVEC_QUERY_PROFILE`); `None` disables
/// the check entirely. Logging only records outliers — it never cancels or
/// retries a legitimately slow query. Stderr lines are throttled to one per
/// second process-wide so a hot workload cannot flood the log; the counter
/// still counts every hit and the tracing event still fires per hit.
pub(crate) fn slow_query_threshold_ms() -> Option<u64> {
    static THRESHOLD: OnceLock<Option<u64>> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        std::env::var("SIMVEC_SLOW_QUERY_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&ms| ms > 0)
    })
}

/// Whether a slow-query stderr line may fire now (at most one per second).
pub(crate) fn slow_query_log_due() -> bool {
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
