//! Minimal WAL append driver for profilers (perf, strace).
//!
//! Criterion's harness gets in the way of `perf record`/`strace -c` (extra
//! threads, arg parsing, warmup heuristics), so this example does exactly
//! one thing: append `iters` batches of `batch` production-shaped records to
//! a WAL in `dir`, printing per-batch milliseconds. Point it at disk vs
//! tmpfs for the device-bound counterfactual; wrap it in perf/strace to see
//! where the time really goes.
//!
//! Usage: `wal_profile_drive <batch> <iters> <dir>`
//! Example: `perf record -F 99 -g ./wal_profile_drive 100 30 /tmp/walprof`

use std::time::Instant;

use simvec::storage::{Wal, WalPoint, WalRecord};
use simvec::types::VectorPoint;

const DIM: usize = 1536;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let batch: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(100);
    let iters: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(30);
    let dir = args
        .get(3)
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("walprof"));
    std::fs::create_dir_all(&dir).unwrap();
    let wal = Wal::open_or_create(&dir.join("wal"), 64 * 1024 * 1024).unwrap();

    let mut lsn = 0u64;
    let mut id = 0u64;
    let mut one_batch = || {
        let mut records = Vec::with_capacity(batch);
        for _ in 0..batch {
            lsn += 1;
            id += 1;
            records.push((
                lsn,
                vec![WalRecord::Upsert {
                    point: WalPoint::from_point(&VectorPoint::new(
                        id,
                        (0..DIM)
                            .map(|i| ((id as usize * 31 + i) % 100) as f32 / 100.0)
                            .collect(),
                    ))
                    .unwrap(),
                }],
            ));
        }
        let refs: Vec<(u64, &[WalRecord])> = records
            .iter()
            .map(|(l, ops)| (*l, ops.as_slice()))
            .collect();
        let start = Instant::now();
        wal.append_batch(&refs).unwrap();
        start.elapsed()
    };
    // Warm up: file creation and the first mapping are one-time costs.
    one_batch();
    one_batch();
    let mut total = std::time::Duration::ZERO;
    for _ in 0..iters {
        let dt = one_batch();
        total += dt;
        println!("batch_ms={:.2}", dt.as_secs_f64() * 1e3);
    }
    eprintln!(
        "batches={} batch={} mean_batch_ms={:.2}",
        iters,
        batch,
        total.as_secs_f64() * 1e3 / iters as f64
    );
}
