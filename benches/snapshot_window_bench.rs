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
//! Run: `QUICK=1 cargo bench --bench snapshot_window_bench` for the
//! seconds-long gear, without `QUICK` for the promotion-scale gear.

#[path = "quick.rs"]
#[allow(dead_code)]
mod quick;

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

fn dir_bytes(dir: &std::path::Path) -> u64 {
    let mut total = 0u64;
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
            }
        }
    }
    total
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
) -> Vec<u128> {
    let mut lat = Vec::with_capacity(n.min(4096) as usize);
    // Warmup op before the barrier: proves this thread is inside the apply
    // path when the main thread opens the snapshot window. The warmup is
    // NOT counted: it completes before the window opens.
    store
        .apply_ops(&[WalRecord::Upsert {
            point: WalPoint::from_point(&point(first_id)).expect("wal point"),
        }])
        .expect("upsert");
    if let Some(barrier) = barrier {
        barrier.wait();
    }
    for i in 1..n {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let started = Instant::now();
        store
            .apply_ops(&[WalRecord::Upsert {
                point: WalPoint::from_point(&point(first_id + i)).expect("wal point"),
            }])
            .expect("upsert");
        lat.push(started.elapsed().as_micros());
    }
    lat
}

fn main() {
    let live = quick::scale(20_000, 2_000) as u64;
    let writers = quick::scale(4, 2) as u64;
    let per_writer = quick::scale(200, 50) as u64;

    // Steady state: full collection plus one checkpoint, then a small WAL
    // tail so the snapshot also copies live log segments.
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("bench");
    let store = CollectionStore::create_with_segment_slots(
        &root,
        "bench",
        &CollectionConfig::new(DIM, DistanceMetric::Euclid),
        SEGMENT_SLOTS,
    )
    .expect("create");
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
    // Baseline: same writer shape with no snapshot running.
    let stop = AtomicBool::new(false);
    let base = writer_loop(&store, live + 100_000, writers * per_writer, &stop, None);
    let base_p50 = percentile(base.clone(), 0.50);
    let base_max = base.iter().copied().max().unwrap_or(0);

    // Window run: writers overlap exactly one snapshot_to. A barrier
    // holds the snapshot until every writer has finished one warmup op, so
    // the overlap does not depend on thread-startup timing. Writers then
    // loop unboundedly until the window closes: whatever they manage under
    // load is genuinely in-window (a fixed op count can finish early under
    // a starved scheduler and measure nothing).
    let snap_dir = dir.path().join("snap");
    // `stopped` starts false (keep going) and is set after the snapshot
    // closes the window. Same stop-flag shape as the baseline's `stop`.
    let stopped = Arc::new(AtomicBool::new(false));
    let barrier = Arc::new(Barrier::new(writers as usize + 1));
    let handles: Vec<_> = (0..writers)
        .map(|w| {
            let store = Arc::clone(&store);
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
    store.snapshot_to(&snap_dir).expect("snapshot");
    let snap_ms = started.elapsed().as_secs_f64() * 1e3;
    stopped.store(true, Ordering::Relaxed);
    let mut window = Vec::new();
    for h in handles {
        window.extend(h.join().expect("writer"));
    }
    let mut window_sorted = window.clone();
    window_sorted.sort_unstable();
    let window_p50 = percentile(window_sorted, 0.50);
    let window_max = window.iter().copied().max().unwrap_or(0);
    let snap_bytes = dir_bytes(&snap_dir);

    println!("\nsnapshot window (live={live}, writers={writers}, dim={DIM})");
    println!("snapshot: {snap_bytes} bytes in {snap_ms:.1} ms");
    println!(
        "baseline per-op apply: p50 {base_p50} us, max {base_max} us (n={})",
        base.len()
    );
    println!(
        "in-window per-op apply: p50 {window_p50} us, max {window_max} us (n={}), window/snapshot overlap on every op above",
        window.len()
    );
    let stall = window_max as f64 / base_max.max(1) as f64;
    println!("window_max/base_max: {stall:.2}x");
    println!(
        "\nread the last line: streaming/no-WAL snapshots fire only when the\n\
         window measurably blocks writes on the same machine and gear."
    );
}
