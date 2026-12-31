//! Snapshot window cost: copy size/time plus the write stall it causes.
//!
//! `snapshot_to` holds the maintenance lock and the queue gate for the whole
//! copy, so concurrent writers block. A streaming tar or a no-WAL snapshot
//! would only be justified when that window measurably stalls writes, so
//! this bench reports both sides:
//!
//! - `snap_ms` / `snap_bytes`: wall time and total bytes of one
//!   `snapshot_to` on a steady-state collection.
//! - `base_p50_us` / `base_max_us`: per-op apply latency with no snapshot
//!   running (same op shape, same thread count).
//! - `window_max_us`: worst per-op apply latency observed while the
//!   snapshot copy window is open, plus how many ops overlapped it.
//!
//! Trigger rule (3.8): streaming/no-WAL snapshots fire only when the window
//! measurably blocks writes — i.e. `window_max_us` far above `base_max_us`
//! on the same machine in the same gear. Numbers are never comparable
//! across machines or gears.
//!
//! Report harness (`report.rs`, see its header for the full contract): each
//! case runs `SIMVEC_BENCH_REPEATS` times (default 3, also in QUICK) against
//! the same store into distinct destination directories (non-destructive);
//! time columns are medians with all raw values printed in `runs`;
//! deterministic columns (`snap_bytes`, `snap_files`, `manifest_entries`)
//! must be equal across repetitions or the row is `mismatch`. Rows are marked
//! `invalid` when the 1-minute host load exceeds `0.75 x ncpu`.
//!
//! Run: `QUICK=1 cargo bench --bench snapshot_window_bench` for the
//! seconds-long gear, without `QUICK` for the promotion-scale gear.

#[path = "quick.rs"]
#[allow(dead_code)]
mod quick;

#[path = "report.rs"]
#[allow(dead_code)]
mod report;

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Instant;

use simvec::storage::{CollectionStore, WalPoint, WalRecord};
use simvec::types::{CollectionConfig, DistanceMetric, VectorPoint};

const DIM: usize = 64;
const SEGMENT_SLOTS: u32 = 1_024;

fn point(id: u64) -> VectorPoint {
    VectorPoint::new(
        id,
        (0..DIM)
            .map(|i| ((id as usize * 17 + i * 7) % 251) as f32 / 251.0)
            .collect(),
    )
}

fn walk_stats(dir: &Path) -> (u64, u64) {
    let mut total = 0u64;
    let mut files = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        let Ok(read) = std::fs::read_dir(&current) else {
            continue;
        };
        for entry in read.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if let Ok(meta) = std::fs::metadata(&path) {
                total += meta.len();
                files += 1;
            }
        }
    }
    (total, files)
}

fn manifest_entries(path: &Path) -> Option<usize> {
    let text = std::fs::read_to_string(path).ok()?;
    let json: serde_json::Value = serde_json::from_str(&text).ok()?;
    json.get("files").and_then(|f| f.as_array()).map(|a| a.len())
}

fn percentile(mut xs: Vec<u128>, q: f64) -> u128 {
    if xs.is_empty() {
        return 0;
    }
    xs.sort_unstable();
    xs[((xs.len() as f64 * q) as usize).min(xs.len() - 1)]
}

/// Apply `n` single-point upserts from `first_id`, returning per-op latencies
/// in microseconds. Stops early when `stop` is set (lets the main thread end
/// the writer after the snapshot finishes).
fn writer_loop(
    store: &Arc<CollectionStore>,
    first_id: u64,
    n: u64,
    stop: &AtomicBool,
    barrier: Option<&Barrier>,
) -> Result<Vec<u128>, String> {
    let mut lat = Vec::with_capacity(n.min(4096) as usize);
    // Warmup op before the barrier: proves this thread is inside the apply
    // path when the main thread opens the snapshot window. The warmup is
    // NOT counted: it completes before the window opens.
    let upsert = |id: u64| -> Result<(), String> {
        let point = WalPoint::from_point(&point(id)).map_err(|e| format!("wal point: {e}"))?;
        store
            .apply_ops(&[WalRecord::Upsert { point }])
            .map_err(|e| format!("upsert {id}: {e}"))
    };
    upsert(first_id)?;
    if let Some(barrier) = barrier {
        barrier.wait();
    }
    for i in 1..n {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let started = Instant::now();
        upsert(first_id + i)?;
        lat.push(started.elapsed().as_micros());
    }
    Ok(lat)
}

fn run(
    store: &Arc<CollectionStore>,
    live: u64,
    writers: u64,
    per_writer: u64,
    snap_dir: &Path,
) -> Result<report::Row, String> {
    // Baseline: same writer shape with no snapshot running.
    let stop = AtomicBool::new(false);
    let base = writer_loop(store, live + 100_000, writers * per_writer, &stop, None)?;
    let base_p50 = percentile(base.clone(), 0.50);
    let base_max = base.iter().copied().max().unwrap_or(0);

    // Window run: writers overlap exactly one snapshot_to. A barrier
    // holds the snapshot until every writer has finished one warmup op, so
    // the overlap does not depend on thread-startup timing. Writers then
    // loop unboundedly until the window closes: whatever they manage under
    // load is genuinely in-window (a fixed op count can finish early under
    // a starved scheduler and measure nothing).
    let stopped = Arc::new(AtomicBool::new(false));
    let barrier = Arc::new(Barrier::new(writers as usize + 1));
    let handles: Vec<_> = (0..writers)
        .map(|w| {
            let store = Arc::clone(store);
            let stopped = Arc::clone(&stopped);
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                writer_loop(
                    &store,
                    live + 200_000 + w * per_writer,
                    u64::MAX,
                    &stopped,
                    Some(&barrier),
                )
            })
        })
        .collect();
    barrier.wait();
    let started = Instant::now();
    let snapshot_result = store
        .snapshot_to(snap_dir)
        .map_err(|e| format!("snapshot_to: {e}"));
    let snap_ms = started.elapsed().as_secs_f64() * 1e3;
    stopped.store(true, Ordering::Relaxed);
    let mut window = Vec::new();
    let mut writer_err: Option<String> = None;
    for h in handles {
        match h.join() {
            Ok(Ok(mut lat)) => window.append(&mut lat),
            Ok(Err(e)) => {
                writer_err.get_or_insert(e);
            }
            Err(_) => {
                writer_err.get_or_insert("writer panicked".to_string());
            }
        }
    }
    snapshot_result?;
    if let Some(e) = writer_err {
        return Err(e);
    }
    let mut window_sorted = window.clone();
    window_sorted.sort_unstable();
    let window_p50 = percentile(window_sorted, 0.50);
    let window_max = window.iter().copied().max().unwrap_or(0);
    let (snap_bytes, snap_files) = walk_stats(snap_dir);
    let entries = manifest_entries(&snap_dir.join("snapshot.json"))
        .ok_or_else(|| "snapshot.json missing or unparsable".to_string())?;

    Ok(report::Row::new()
        .timing("snap_ms", snap_ms)
        .timing("base_p50_us", base_p50 as f64)
        .timing("base_max_us", base_max as f64)
        .timing("window_p50_us", window_p50 as f64)
        .timing("window_max_us", window_max as f64)
        .timing("window_ops", window.len() as f64)
        .fixed("snap_bytes", snap_bytes)
        .fixed("snap_files", snap_files)
        .fixed("manifest_entries", entries))
}

fn main() {
    let live = quick::scale(20_000, 2_000) as u64;
    let writers = quick::scale(4, 2) as u64;
    let per_writer = quick::scale(200, 50) as u64;

    // Steady state: full collection plus one checkpoint, then a small WAL
    // tail so the snapshot also copies live log segments.
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("bench");
    let store = Arc::new(
        CollectionStore::create_with_segment_slots(
            &root,
            "bench",
            &CollectionConfig::new(DIM, DistanceMetric::Euclid),
            SEGMENT_SLOTS,
        )
        .expect("create"),
    );
    for id in 1..=live {
        store
            .apply_ops(&[WalRecord::Upsert {
                point: WalPoint::from_point(&point(id)).expect("wal point"),
            }])
            .expect("upsert");
    }
    store.checkpoint().expect("checkpoint");
    for id in live + 1..=live + 200 {
        store
            .apply_ops(&[WalRecord::Upsert {
                point: WalPoint::from_point(&point(id)).expect("wal point"),
            }])
            .expect("upsert");
    }

    println!("\nsnapshot window (live={live}, writers={writers}, dim={DIM})");
    let reps = report::repeats();
    let dests: Vec<_> = (0..reps)
        .map(|i| dir.path().join(format!("snap-{i}")))
        .collect();
    let mut next = 0usize;
    let status = report::run_case("snapshot_window", || {
        let snap_dir = &dests[next % dests.len()];
        next += 1;
        run(&store, live, writers, per_writer, snap_dir)
    });
    report::summary(&[status]);
}
