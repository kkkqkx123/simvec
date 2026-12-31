use super::histogram::LatencySummary;
use super::snapshot::MetricsSnapshot;
use super::types::ErrorBreakdown;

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
        om_gauge(
            &mut out,
            prefix,
            labels,
            "apply_queue_depth",
            self.apply_queue_depth as f64,
        );
        om_gauge(
            &mut out,
            prefix,
            labels,
            "uptime_seconds",
            self.uptime_ms as f64 / 1e3,
        );
        // Mutations.
        om_counter(&mut out, prefix, labels, "txns_applied", self.txns_applied);
        om_counter(
            &mut out,
            prefix,
            labels,
            "points_upserted",
            self.points_upserted,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "points_deleted",
            self.points_deleted,
        );
        // Searches.
        om_counter(&mut out, prefix, labels, "search_total", self.search_total);
        om_counter(&mut out, prefix, labels, "search_exact", self.search_exact);
        om_counter(&mut out, prefix, labels, "search_ivf", self.search_ivf);
        om_counter(&mut out, prefix, labels, "search_hnsw", self.search_hnsw);
        om_counter(
            &mut out,
            prefix,
            labels,
            "search_quantized",
            self.search_quantized,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "search_filtered",
            self.search_filtered,
        );
        om_counter(&mut out, prefix, labels, "slow_queries", self.slow_queries);
        om_counter(
            &mut out,
            prefix,
            labels,
            "search_errors",
            self.search_errors,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "search_nprobe_retries",
            self.search_nprobe_retries,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "search_iterative_expansions",
            self.search_iterative_expansions,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "search_ef_retries",
            self.search_ef_retries,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "search_version_reloads",
            self.search_version_reloads,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "search_candidates_visited",
            self.search_candidates_visited,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "search_candidates_decoded",
            self.search_candidates_decoded,
        );
        om_counter(&mut out, prefix, labels, "get_total", self.get_total);
        om_counter(&mut out, prefix, labels, "get_errors", self.get_errors);
        om_counter(&mut out, prefix, labels, "scroll_total", self.scroll_total);
        om_counter(
            &mut out,
            prefix,
            labels,
            "scroll_errors",
            self.scroll_errors,
        );
        // Lock contention.
        om_counter(
            &mut out,
            prefix,
            labels,
            "adjacency_write_locks",
            self.adjacency_write_locks,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "adjacency_lock_wait_nanos",
            self.adjacency_lock_wait_nanos,
        );
        // Error totals and categories.
        om_counter(
            &mut out,
            prefix,
            labels,
            "upsert_errors",
            self.upsert_errors,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "delete_errors",
            self.delete_errors,
        );
        om_error_breakdown(
            &mut out,
            prefix,
            labels,
            "search_errors_by_kind",
            &self.search_errors_by_kind,
        );
        om_error_breakdown(
            &mut out,
            prefix,
            labels,
            "upsert_errors_by_kind",
            &self.upsert_errors_by_kind,
        );
        om_error_breakdown(
            &mut out,
            prefix,
            labels,
            "delete_errors_by_kind",
            &self.delete_errors_by_kind,
        );
        // Index lifecycle.
        om_counter(&mut out, prefix, labels, "hnsw_builds", self.hnsw_builds);
        om_counter(&mut out, prefix, labels, "ivf_builds", self.ivf_builds);
        om_counter(
            &mut out,
            prefix,
            labels,
            "index_build_failures",
            self.index_build_failures,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "index_load_fallbacks",
            self.index_load_fallbacks,
        );
        // Compaction.
        om_counter(&mut out, prefix, labels, "compactions", self.compactions);
        om_counter(
            &mut out,
            prefix,
            labels,
            "compaction_race_retries",
            self.compaction_race_retries,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "compaction_contended",
            self.compaction_contended,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "compaction_space_rejections",
            self.compaction_space_rejections,
        );
        // Checkpoints and quotas.
        om_counter(&mut out, prefix, labels, "checkpoints", self.checkpoints);
        om_counter(
            &mut out,
            prefix,
            labels,
            "quota_soft_hits",
            self.quota_soft_hits,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "quota_soft_degraded",
            self.quota_soft_degraded,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "quota_hard_rejects",
            self.quota_hard_rejects,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "build_budget_skips",
            self.build_budget_skips,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "ef_search_clamps",
            self.ef_search_clamps,
        );
        // Commit queue.
        om_counter(&mut out, prefix, labels, "wal_flushes", self.wal_flushes);
        om_counter(
            &mut out,
            prefix,
            labels,
            "wal_txns_flushed",
            self.wal_txns_flushed,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "apply_wait_nanos",
            self.apply_wait_nanos,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "commit_cancelled_total",
            self.commit_cancelled,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "commit_outcome_uncertain_total",
            self.commit_outcome_uncertain,
        );
        om_counter(
            &mut out,
            prefix,
            labels,
            "snapshot_stable_dirty_total",
            self.snapshot_stable_dirty_total,
        );
        // Trailing windows: metadata gauges plus the merged distribution.
        for (name, window) in [
            ("search_window", &self.search_window),
            ("apply_txn_window", &self.apply_txn_window),
            ("compaction_window", &self.compaction_window),
            ("checkpoint_window", &self.checkpoint_window),
        ] {
            let length_name = format!("{name}_ms");
            let coverage_name = format!("{name}_coverage_ms");
            om_gauge(
                &mut out,
                prefix,
                labels,
                &length_name,
                window.window_ms as f64,
            );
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
    out.push_str(&format!(
        "{prefix}_{name}{{{labels}}} {}\n",
        om_number(value)
    ));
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

fn om_summary(out: &mut String, prefix: &str, labels: &str, name: &str, summary: &LatencySummary) {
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
