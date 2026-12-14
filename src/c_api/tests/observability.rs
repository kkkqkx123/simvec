use super::*;

/// `simvec_process_metrics` returns the engine-level gauges as JSON:
/// window anchor, queue depth and (unix) disk usage.
#[test]
fn process_metrics_reports_engine_gauges() {
    unsafe {
        let handle = open_engine();
        let mut out: *mut c_char = ptr::null_mut();
        assert_eq!(maintenance::simvec_process_metrics(handle, &mut out), OK);
        let metrics: serde_json::Value =
            serde_json::from_str(&take_string(out)).expect("process metrics json");
        assert!(
            metrics.get("uptime_ms").and_then(|v| v.as_u64()).is_some(),
            "uptime_ms must be a number: {metrics}"
        );
        assert!(
            metrics
                .get("maintenance_jobs_pending")
                .and_then(|v| v.as_u64())
                .is_some(),
            "maintenance_jobs_pending must be a number: {metrics}"
        );
        #[cfg(unix)]
        {
            let disk = metrics
                .get("disk")
                .and_then(|d| d.as_object())
                .unwrap_or_else(|| panic!("unix must report disk usage: {metrics}"));
            assert!(disk
                .get("total_bytes")
                .and_then(|v| v.as_u64())
                .is_some_and(|t| t > 0));
            assert!(disk.get("watermark").and_then(|v| v.as_str()).is_some());
        }
        close_engine(handle);
    }
}

/// Text renderers expose the same snapshots without a monitoring dependency.
#[test]
fn openmetrics_symbols_render_text() {
    unsafe {
        let handle = open_engine();
        let name = cstr("om");
        let config = cstr(r#"{"vector_size":2,"distance":"Cosine","index":"Flat"}"#);
        assert_eq!(
            collections::simvec_create_collection(handle, name.as_ptr(), config.as_ptr()),
            OK
        );

        let mut out: *mut c_char = ptr::null_mut();
        assert_eq!(
            maintenance::simvec_collection_metrics_openmetrics(handle, name.as_ptr(), &mut out),
            OK
        );
        let collection_text = take_string(out);
        assert!(collection_text.contains("# TYPE simvec_search_total counter"));
        assert!(collection_text.contains("collection=\"om\""));
        assert!(collection_text.contains("# TYPE simvec_search_window summary"));

        assert_eq!(
            maintenance::simvec_process_metrics_openmetrics(handle, &mut out),
            OK
        );
        let process_text = take_string(out);
        assert!(process_text.contains("# TYPE simvec_uptime_seconds gauge"));
        assert!(process_text.ends_with("# EOF\n"));
        close_engine(handle);
    }
}

/// `simvec_collection_reset_metrics` zeroes the cumulative snapshot.
#[test]
fn reset_metrics_zeroes_the_snapshot() {
    unsafe {
        let handle = open_engine();
        let name = cstr("reset");
        let config = cstr(r#"{"vector_size":2,"distance":"Cosine","index":"Flat"}"#);
        assert_eq!(
            collections::simvec_create_collection(handle, name.as_ptr(), config.as_ptr()),
            OK
        );
        let ops =
            cstr(r#"[{"op":"upsert","collection":"reset","point":{"id":"1","vector":[1.0,0.0]}}]"#);
        assert_eq!(write::simvec_apply_txn(handle, ops.as_ptr()), OK);

        let mut out: *mut c_char = ptr::null_mut();
        assert_eq!(
            maintenance::simvec_collection_metrics(handle, name.as_ptr(), &mut out),
            OK
        );
        let before: serde_json::Value =
            serde_json::from_str(&take_string(out)).expect("metrics json");
        assert_eq!(before.get("txns_applied").and_then(|v| v.as_u64()), Some(1));

        assert_eq!(
            maintenance::simvec_collection_reset_metrics(handle, name.as_ptr()),
            OK
        );
        assert_eq!(
            maintenance::simvec_collection_metrics(handle, name.as_ptr(), &mut out),
            OK
        );
        let after: serde_json::Value =
            serde_json::from_str(&take_string(out)).expect("metrics json");
        assert_eq!(after.get("txns_applied").and_then(|v| v.as_u64()), Some(0));
        assert_eq!(after.get("search_total").and_then(|v| v.as_u64()), Some(0));

        // Bad collection name maps to NOTFOUND.
        assert_eq!(
            maintenance::simvec_collection_reset_metrics(handle, cstr("nope").as_ptr()),
            NOTFOUND
        );
        close_engine(handle);
    }
}

/// `simvec_collection_search_stats` returns the serving path and probe
/// counts for one real query.
#[test]
fn search_stats_reports_execution_shape() {
    unsafe {
        let handle = open_engine();
        let name = cstr("stats");
        let config = cstr(r#"{"vector_size":2,"distance":"Cosine","index":"Flat"}"#);
        assert_eq!(
            collections::simvec_create_collection(handle, name.as_ptr(), config.as_ptr()),
            OK
        );
        let ops =
            cstr(r#"[{"op":"upsert","collection":"stats","point":{"id":"1","vector":[1.0,0.0]}}]"#);
        assert_eq!(write::simvec_apply_txn(handle, ops.as_ptr()), OK);

        let query = cstr(r#"{"vector":[1.0,0.0],"limit":5}"#);
        let mut out: *mut c_char = ptr::null_mut();
        assert_eq!(
            read::simvec_collection_search_stats(handle, name.as_ptr(), query.as_ptr(), &mut out),
            OK
        );
        let stats: serde_json::Value =
            serde_json::from_str(&take_string(out)).expect("search stats json");
        assert!(
            stats.get("path").and_then(|v| v.as_str()).is_some(),
            "path must be a string: {stats}"
        );
        assert_eq!(stats.get("results").and_then(|v| v.as_u64()), Some(1));
        assert_eq!(stats.get("k").and_then(|v| v.as_u64()), Some(5));
        assert!(
            stats.get("elapsed_ms").and_then(|v| v.as_f64()).is_some(),
            "elapsed_ms must be a number: {stats}"
        );

        // Malformed query JSON is rejected with the misuse code.
        assert_eq!(
            read::simvec_collection_search_stats(
                handle,
                name.as_ptr(),
                cstr("{bad").as_ptr(),
                &mut out
            ),
            MISUSE
        );
        close_engine(handle);
    }
}
