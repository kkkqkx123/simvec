//! WAL append bottleneck bench: isolate the log's group-commit cost from the
//! queue and the apply path, with production-shaped payloads.
//!
//! Each function appends fixed-size batches of 1536-dim upserts and reports
//! per-batch latency — the same quantity `insert_profile.py` measures as FFI
//! time, so the two are directly comparable. The WAL directory comes from
//! `WAL_BENCH_DIR` (default: a fresh tempdir), so the *same binary* runs the
//! *same workload* on different filesystems: that disk-vs-tmpfs pair is the
//! counterfactual that decides whether a cost is device-bound or layout
//! work. A layout rewrite is only justified when (a) append dominates the
//! end-to-end batch and (b) the counterfactual moves it.
//!
//! Run: `QUICK=1 cargo bench --bench wal_append_bench` for the seconds-long
//! gear; full gear runs batch 100/1000/5000.
//! Counterfactual: `WAL_BENCH_DIR=/dev/shm cargo bench --bench wal_append_bench`
//! against the default disk run on the same machine, back to back.

#[path = "quick.rs"]
#[allow(dead_code)]
mod quick;

use std::time::Instant;

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use simvec::storage::{Wal, WalPoint, WalRecord};
use simvec::types::VectorPoint;

/// Production vector width: the append cost scales with record bytes.
const DIM: usize = 1536;
const FULL_BATCHES: &[usize] = &[100, 1000, 5000];

fn point(id: u64) -> VectorPoint {
    VectorPoint::new(
        id,
        (0..DIM)
            .map(|i| ((id as usize * 31 + i) % 100) as f32 / 100.0)
            .collect(),
    )
}

/// Append `iters` batches of `batch` records; returns the total elapsed.
fn append_batches(wal: &Wal, batch: usize, iters: u64) -> std::time::Duration {
    // LSNs and point ids continue across calls: every record is new, so no
    // batch replays another. State lives in statics because `iter_custom`
    // takes `FnMut` and the closure already borrows the log.
    static NEXT_LSN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let start = Instant::now();
    for _ in 0..iters {
        let base = NEXT_ID.fetch_add(batch as u64, std::sync::atomic::Ordering::Relaxed);
        let mut records = Vec::with_capacity(batch);
        for i in 0..batch as u64 {
            let lsn = NEXT_LSN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            records.push((
                lsn,
                vec![WalRecord::Upsert {
                    point: WalPoint::from_point(&point(base + i)).unwrap(),
                }],
            ));
        }
        let refs: Vec<(u64, &[WalRecord])> = records
            .iter()
            .map(|(id, ops)| (*id, ops.as_slice()))
            .collect();
        wal.append_batch(black_box(&refs)).unwrap();
    }
    start.elapsed()
}

fn bench_wal_append(c: &mut Criterion) {
    let batches: Vec<usize> = if quick::quick_mode() {
        vec![100]
    } else {
        FULL_BATCHES.to_vec()
    };
    let mut group = quick::benchmark_group(c, "wal_append");
    // Few huge samples: one batch-5000 append is ~1s, so the criterion
    // defaults would take all day. Ten samples is enough to see the device
    // flush distribution (p50 vs tail).
    group.sample_size(10);
    for batch in batches {
        group.throughput(Throughput::Elements(batch as u64));
        group.bench_function(BenchmarkId::new("append_batch", batch), |b| {
            let holder = match std::env::var("WAL_BENCH_DIR") {
                Ok(root) => tempfile::tempdir_in(root).unwrap(),
                Err(_) => tempfile::tempdir().unwrap(),
            };
            let wal = Wal::open_or_create(&holder.path().join("wal"), 64 * 1024 * 1024).unwrap();
            // Warm up: file creation and the first mapping are one-time
            // costs, not steady-state append costs.
            append_batches(&wal, batch, 2);
            b.iter_custom(|iters| append_batches(&wal, batch, iters))
        });
    }
    group.finish();
}

/// Bench entry point: registers the WAL append-throughput benchmarks.
criterion_group!(benches, bench_wal_append);
criterion_main!(benches);
