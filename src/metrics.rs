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

mod histogram;
mod openmetrics;
mod recorder;
mod snapshot;
mod types;

#[cfg(feature = "wasm")]
pub(crate) use histogram::mono_now_ms;
pub(crate) use histogram::unix_ms_now;
#[cfg(test)]
pub(crate) use histogram::CLOCK_MS;
pub use histogram::{LatencySummary, PowerLatencyHistogram, WindowedHistogram, WindowedSummary};

pub use types::{ErrorBreakdown, IndexTier, SearchExecStats, SearchPath, SearchRetry};

pub(crate) use recorder::timed_write_lock;
pub use recorder::Metrics;

pub use snapshot::MetricsSnapshot;

#[cfg(test)]
use std::time::Duration;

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
