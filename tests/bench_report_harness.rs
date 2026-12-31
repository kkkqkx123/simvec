//! Self-test for the shared report harness in `benches/report.rs`.
//!
//! The report benches are `harness = false` binaries, so their unit tests
//! cannot live inside them; this integration test pulls `report.rs` in with
//! `#[path = ...]` and exercises the failure/isolation rules directly.

#[path = "../benches/report.rs"]
#[allow(dead_code)]
mod report;

use report::{report_reps, repeat, Row, Status};

fn ok_row(loaded: f64, files: u64) -> Row {
    Row::new().timing("snap_ms", loaded).fixed("files", files)
}

#[test]
fn median_handles_odd_and_even_lengths() {
    assert_eq!(report::median(&mut [3.0, 1.0, 2.0]), Some(2.0));
    assert_eq!(report::median(&mut [4.0, 1.0, 3.0, 2.0]), Some(2.5));
    assert_eq!(report::median(&mut []), None);
}

#[test]
fn repeat_converts_panics_to_errors_and_continues() {
    let mut calls = 0;
    let out: Vec<Result<u32, String>> = repeat(3, || {
        calls += 1;
        match calls {
            1 => Ok(1),
            2 => panic!("injected panic"),
            _ => Err("injected error".to_string()),
        }
    });
    assert_eq!(calls, 3);
    assert_eq!(out[0], Ok(1));
    assert!(out[1].as_ref().unwrap_err().contains("panic: injected panic"));
    assert_eq!(out[2], Err("injected error".to_string()));
}

#[test]
fn err_rep_skips_the_case_with_first_error() {
    let status = report_reps(
        "err_case",
        vec![Ok(ok_row(1.0, 10)), Err("boom".to_string()), Ok(ok_row(1.0, 10))],
        None,
        1,
    );
    assert_eq!(status, Status::Skipped("boom".to_string()));
}

#[test]
fn panicking_rep_skips_only_its_own_case() {
    let reps = repeat(3, || {
        let n = std::sync::atomic::AtomicUsize::new(0);
        let _ = n.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(ok_row(2.0, 5))
    });
    assert!(report_reps("ok_case", reps, None, 1) == Status::Ok);
    let panics = repeat(2, || -> Result<Row, String> { panic!("kaboom") });
    let status = report_reps("panic_case", panics, None, 1);
    assert!(matches!(status, Status::Skipped(ref m) if m.contains("panic: kaboom")));
}

#[test]
fn deterministic_column_difference_is_a_mismatch() {
    let status = report_reps(
        "mismatch_case",
        vec![Ok(ok_row(1.0, 10)), Ok(ok_row(1.0, 11))],
        None,
        1,
    );
    assert!(
        matches!(status, Status::Skipped(ref m) if m.contains("mismatch: files 10/11")),
        "unexpected status: {status:?}"
    );
}

#[test]
fn load_guard_marks_rows_invalid_but_keeps_status_valid_values() {
    let status = report_reps(
        "load_case",
        vec![Ok(ok_row(1.0, 10)), Ok(ok_row(2.0, 10))],
        Some(100.0),
        1,
    );
    assert!(matches!(status, Status::Invalid(ref m) if m.contains("load")));
    // Under the 0.75 x ncpu threshold the row is ok.
    let status = report_reps(
        "load_case",
        vec![Ok(ok_row(1.0, 10)), Ok(ok_row(2.0, 10))],
        Some(0.0),
        1,
    );
    assert_eq!(status, Status::Ok);
    // A deterministic mismatch outranks the load guard.
    let status = report_reps(
        "load_mismatch",
        vec![Ok(ok_row(1.0, 10)), Ok(ok_row(2.0, 11))],
        Some(100.0),
        1,
    );
    assert!(matches!(status, Status::Skipped(ref m) if m.contains("mismatch")));
}

#[test]
fn summary_counts_ok_skipped_invalid() {
    let statuses = vec![
        Status::Ok,
        Status::Invalid("load".to_string()),
        Status::Skipped("boom".to_string()),
        Status::Ok,
    ];
    let non_ok = report::summary(&statuses);
    assert_eq!(non_ok, 2);
}
