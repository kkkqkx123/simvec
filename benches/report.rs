//! Shared report harness for the report-style benchmark binaries
//! (`concurrent_write_bench`, `snapshot_window_bench`,
//! `compaction_io_vs_garbage`, `wal_replay_bench`, `alloc_stats_bench`).
//!
//! Each binary pulls this in with one line:
//! `#[path = "report.rs"] mod report;`
//! It is not a bench target itself (`autobenches = false` in Cargo.toml).
//!
//! # Contract
//!
//! * A failing or panicking repetition never aborts the run: the case is
//!   reported as `skipped: <first error>` and the remaining cases still run.
//! * Time columns are reported as the median over `SIMVEC_BENCH_REPEATS`
//!   repetitions (default 3; the `QUICK` gear keeps 3) with all raw values in
//!   the `runs` column (`t1/t2/t3`) so a median can be audited.
//! * Deterministic columns (bytes written, live points, …) must be equal in
//!   every repetition; a difference is reported as `mismatch: <col> v1/v2/…`
//!   and the row is not valid evidence.
//! * Load guard: when the 1-minute host load exceeds `0.75 × ncpu` the case
//!   is still executed and printed, but marked `invalid: load …` because the
//!   numbers are not comparable. `SIMVEC_BENCH_IGNORE_LOAD=1` turns the guard
//!   off (the load column is still printed).
//! * The process exits 0 whenever it ran to completion; the table footer
//!   `cases=N ok=N skipped=N invalid=N` is the summary.
//!
//! Environment: `SIMVEC_BENCH_REPEATS` (repetitions), `SIMVEC_BENCH_IGNORE_LOAD`
//! (disable the load guard), `SIMVEC_BENCH_DETERMINISM` (alloc_stats_bench
//! only: run the whole pipeline twice and require identical alloc counters).

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::sync::Once;
use std::time::Duration;

/// Outcome of one reported case.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    Ok,
    /// Ran and printed, but the environment makes the numbers non-comparable.
    Invalid(String),
    /// Could not produce a valid measurement (error, panic, or mismatch).
    Skipped(String),
}

impl Status {
    fn label(&self) -> String {
        match self {
            Status::Ok => "ok".to_string(),
            Status::Invalid(reason) => format!("invalid: {reason}"),
            Status::Skipped(reason) => format!("skipped: {reason}"),
        }
    }

    fn is_ok(&self) -> bool {
        matches!(self, Status::Ok)
    }
    fn is_invalid(&self) -> bool {
        matches!(self, Status::Invalid(_))
    }
}

/// One repetition's observation for a case.
///
/// `timings` are timing columns in milliseconds (median over repetitions,
/// raw values in `runs`); `fixed` are deterministic columns whose values must
/// agree across repetitions.
#[derive(Clone, Debug)]
pub struct Row {
    pub timings: Vec<(&'static str, f64)>,
    pub fixed: Vec<(&'static str, String)>,
}

impl Row {
    pub fn new() -> Self {
        Row {
            timings: Vec::new(),
            fixed: Vec::new(),
        }
    }
    pub fn timing(mut self, name: &'static str, ms: f64) -> Self {
        self.timings.push((name, ms));
        self
    }
    pub fn fixed(mut self, name: &'static str, value: impl ToString) -> Self {
        self.fixed.push((name, value.to_string()));
        self
    }
}

/// Number of repetitions per case (`SIMVEC_BENCH_REPEATS`, default 3).
pub fn repeats() -> usize {
    std::env::var("SIMVEC_BENCH_REPEATS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| *n >= 1)
        .unwrap_or(3)
}

/// Whether the caller asked for the determinism double-run (alloc bench).
pub fn determinism() -> bool {
    matches!(std::env::var("SIMVEC_BENCH_DETERMINISM").as_deref(), Ok("1") | Ok("true"))
}

/// 1-minute load average from `/proc/loadavg` (`None` off Linux).
pub fn load_avg() -> Option<f32> {
    let text = std::fs::read_to_string("/proc/loadavg").ok()?;
    text.split_whitespace().next()?.parse::<f32>().ok()
}

/// Logical CPU count (`nproc` equivalent).
pub fn ncpu() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Load guard verdict for one case.
pub fn load_guard(load: Option<f32>, ncpu: usize) -> Status {
    let Some(load) = load else {
        return Status::Ok;
    };
    let threshold = 0.75 * ncpu.max(1) as f32;
    if load > threshold {
        let ignore = matches!(
            std::env::var("SIMVEC_BENCH_IGNORE_LOAD").as_deref(),
            Ok("1") | Ok("true")
        );
        if ignore {
            Status::Ok
        } else {
            Status::Invalid(format!(
                "load {load:.2} > {threshold:.2} (0.75 x {ncpu} cores)"
            ))
        }
    } else {
        Status::Ok
    }
}

/// Run `f` `n` times, turning a panic into `Err("panic: …")`.
pub fn repeat<T, F: FnMut() -> Result<T, String>>(n: usize, mut f: F) -> Vec<Result<T, String>> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(&mut f));
        out.push(match attempt {
            Ok(result) => result,
            Err(payload) => Err(format!("panic: {}", panic_message(payload))),
        });
    }
    out
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

/// Median of a non-empty slice (average of the two middle values for even n).
pub fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = values.len();
    Some(if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    })
}

/// Median wall-clock milliseconds over repetitions, for callers that time
/// their own runs and only need the summary number.
pub fn median_ms(values: &mut [f64]) -> f64 {
    median(values).unwrap_or(f64::NAN)
}

fn print_header_once() {
    static HEADER: Once = Once::new();
    HEADER.call_once(|| {
        println!(
            "{:<28} | {:<18} | {:>12} | {:<28} | {:>6} | {}",
            "case", "metric", "median", "runs", "load", "status"
        );
    });
}

fn load_text(load: Option<f32>) -> String {
    load.map(|l| format!("{l:.2}")).unwrap_or_else(|| "n/a".to_string())
}

/// Run one case `repeats()` times through `f`, print its rows, and return the
/// case status (for the footer summary).
pub fn run_case<F>(case: &str, mut f: F) -> Status
where
    F: FnMut() -> Result<Row, String>,
{
    print_header_once();
    let n = repeats();
    let load = load_avg();
    let ncpu = ncpu();
    let reps = repeat(n, &mut f);
    report_reps(case, reps, load, ncpu)
}

/// Print a set of already-collected repetitions (exposed for tests and for
/// callers that need custom repetition scheduling).
pub fn report_reps(
    case: &str,
    reps: Vec<Result<Row, String>>,
    load: Option<f32>,
    ncpu: usize,
) -> Status {
    print_header_once();
    let load_col = load_text(load);

    // A failed repetition makes the whole case skipped: report the first error.
    if let Some(Err(err)) = reps.iter().find(|r| r.is_err()) {
        let status = Status::Skipped(err.clone());
        println!(
            "{:<28} | {:<18} | {:>12} | {:<28} | {:>6} | {}",
            case, "-", "-", "-", load_col, status.label()
        );
        return status;
    }
    let rows: Vec<&Row> = reps.iter().map(|r| r.as_ref().unwrap()).collect();
    if rows.is_empty() {
        let status = Status::Skipped("no repetitions".to_string());
        println!(
            "{:<28} | {:<18} | {:>12} | {:<28} | {:>6} | {}",
            case, "-", "-", "-", load_col, status.label()
        );
        return status;
    }

    // Deterministic columns must agree across every repetition.
    let mut fixed_names: Vec<&'static str> = Vec::new();
    for row in &rows {
        for (name, _) in &row.fixed {
            if !fixed_names.contains(name) {
                fixed_names.push(name);
            }
        }
    }
    let mut mismatch: Option<String> = None;
    for name in &fixed_names {
        let mut values: Vec<&str> = Vec::with_capacity(rows.len());
        for row in &rows {
            let mut found = None;
            for (n, v) in row.fixed.iter() {
                if *n == *name {
                    found = Some(v.as_str());
                    break;
                }
            }
            values.push(found.unwrap_or("<missing>"));
        }
        if values.iter().any(|v| *v != values[0]) {
            mismatch = Some(format!("{name} {}", values.join("/")));
            break;
        }
    }

    let guard = load_guard(load, ncpu);
    let status = if let Some(m) = mismatch {
        Status::Skipped(format!("mismatch: {m}"))
    } else {
        guard
    };

    // Timing columns: median over the repetitions, all raw values in `runs`.
    let mut timing_names: Vec<&'static str> = Vec::new();
    for row in &rows {
        for (name, _) in &row.timings {
            if !timing_names.contains(name) {
                timing_names.push(name);
            }
        }
    }
    for &name in &timing_names {
        let mut values: Vec<f64> = Vec::with_capacity(rows.len());
        for row in &rows {
            let mut found = None;
            for (n, v) in row.timings.iter() {
                if *n == name {
                    found = Some(*v);
                    break;
                }
            }
            values.push(found.unwrap_or(f64::NAN));
        }
        let runs = values
            .iter()
            .map(|v| format!("{v:.2}"))
            .collect::<Vec<_>>()
            .join("/");
        let med = median(&mut values).unwrap_or(f64::NAN);
        println!(
            "{:<28} | {:<18} | {:>12} | {:<28} | {:>6} | {}",
            case,
            name,
            format!("{med:.2}"),
            runs,
            load_col,
            status.label()
        );
    }
    // Deterministic columns: first value in `median`, `runs` shows the
    // identical repetition count.
    for name in &fixed_names {
        let mut value = "-";
        'outer: for r in &rows {
            for (n, v) in r.fixed.iter() {
                if *n == *name {
                    value = v.as_str();
                    break 'outer;
                }
            }
        }
        println!(
            "{:<28} | {:<18} | {:>12} | {:<28} | {:>6} | {}",
            case,
            name,
            value,
            format!("x{}", rows.len()),
            load_col,
            status.label()
        );
    }
    if timing_names.is_empty() && fixed_names.is_empty() {
        println!(
            "{:<28} | {:<18} | {:>12} | {:<28} | {:>6} | {}",
            case, "-", "-", "-", load_col, status.label()
        );
    }
    status
}

/// Print the footer summary and return the number of non-ok cases.
pub fn summary(statuses: &[Status]) -> usize {
    let ok = statuses.iter().filter(|s| s.is_ok()).count();
    let invalid = statuses.iter().filter(|s| s.is_invalid()).count();
    let skipped = statuses.len() - ok - invalid;
    println!(
        "cases={} ok={} skipped={} invalid={}",
        statuses.len(),
        ok,
        skipped,
        invalid
    );
    statuses.len() - ok
}

/// Wall-clock milliseconds of a closure.
pub fn timed_ms<T>(f: impl FnOnce() -> T) -> (T, f64) {
    let start = std::time::Instant::now();
    let out = f();
    (out, start.elapsed().as_secs_f64() * 1000.0)
}

/// Convenience wrapper for `Duration` -> milliseconds.
pub fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// Group helper used only to keep column names consistent across benches.
pub fn fixed_map(row: &Row) -> BTreeMap<&'static str, String> {
    row.fixed.iter().cloned().collect()
}
