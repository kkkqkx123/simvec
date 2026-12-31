//! WAL replay cost: scan vs apply split, and what a record index would save.
//!
//! The replay path scans the single log mapping sequentially and then
//! applies every record above the generation floor. A sparse offset index
//! would only remove the *scan* part, so this bench reports the two parts
//! separately:
//!
//! - `scan_ms`: `Wal::open_or_create` + `replay` with a no-op visitor over
//!   the same `wal/` directory (pure sequential decode, no apply).
//! - `open_ms`: full `CollectionStore::open` (scan + apply + index load).
//!
//! Trigger rule (3.8): the sparse index is only justified when `scan_ms`
//! dominates `open_ms` *and* reopen latency is a startup bottleneck. Numbers
//! are comparable only on the same machine and in the same gear.
//!
//! Report harness (`report.rs`, see its header for the full contract): the
//! fixture is built once per configuration and re-opened
//! `SIMVEC_BENCH_REPEATS` times (default 3, also in QUICK) — reopening is
//! non-destructive; time columns are medians with all raw values in `runs`;
//! `txns`, `wal_bytes` and `live_window` are deterministic columns and must
//! agree across repetitions or the case is `mismatch`. Rows are `invalid`
//! when the 1-minute host load exceeds `0.75 x ncpu`.
//!
//! Run: `QUICK=1 cargo bench --bench wal_replay_bench` for the seconds-long
//! gear, without `QUICK` for the promotion-scale gear.

#[path = "quick.rs"]
#[allow(dead_code)]
mod quick;

#[path = "report.rs"]
#[allow(dead_code)]
mod report;

use std::time::Instant;

use simvec::storage::{CollectionStore, Wal, WalPoint, WalRecord};
use simvec::types::{CollectionConfig, DistanceMetric, VectorPoint};

const DIM: usize = 64;
const SEGMENT_SLOTS: u32 = 1_024;

fn point(id: u64, blob: bool) -> VectorPoint {
    let v: Vec<f32> = (0..DIM)
        .map(|i| ((id as usize * 17 + i * 7) % 251) as f32 / 251.0)
        .collect();
    let p = VectorPoint::new(id, v);
    if blob {
        p.with_payload_kv("body", serde_json::json!("x".repeat(512)))
    } else {
        p
    }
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

/// Build a collection with `live` un-checkpointed upserts and return its
/// root directory. Nothing is checkpointed, so the WAL carries everything.
fn build_fixture(live: u64, blob: bool) -> Result<tempfile::TempDir, String> {
    let dir = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;
    let root = dir.path().join("bench");
    let storage = simvec::types::StorageConfig {
        // A small initial capacity forces file growth during the fixture,
        // which is what a production log looks like after sustained writes.
        wal_segment_bytes: 64 * 1024,
        ..simvec::types::StorageConfig::default()
    };
    let store = CollectionStore::create_with_storage_and_slots(
        &root,
        "bench",
        &CollectionConfig::new(DIM, DistanceMetric::Euclid),
        SEGMENT_SLOTS,
        &storage,
    )
    .map_err(|e| format!("create: {e}"))?;
    for id in 1..=live {
        store
            .apply_ops(&[WalRecord::Upsert {
                point: WalPoint::from_point(&point(id, blob)).map_err(|e| format!("wal point: {e}"))?,
            }])
            .map_err(|e| format!("upsert {id}: {e}"))?;
        // Keep WAL batches production-shaped: a tight loop lets the commit
        // queue coalesce everything into one giant batch. Yielding
        // periodically restores multi-batch logs.
        if id % 97 == 0 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    if store.count() != live {
        return Err(format!("fixture count {} != {live}", store.count()));
    }
    drop(store);
    Ok(dir)
}

/// One reopen measurement against an existing fixture directory.
fn reopen(root: &std::path::Path, live: u64) -> Result<report::Row, String> {
    let wal_dir = root.join("wal");
    let wal_bytes = dir_bytes(&wal_dir);

    // Pure scan cost: decode every record, apply nothing.
    let started = Instant::now();
    let wal = Wal::open_or_create(&wal_dir, 64 * 1024).map_err(|e| format!("wal open: {e}"))?;
    let (win_start, win_end) = wal
        .valid_range()
        .ok_or_else(|| "the log has no valid window".to_string())?;
    let mut decoded = 0u64;
    wal.replay(|_| {
        decoded += 1;
        Ok(())
    })
    .map_err(|e| format!("replay: {e}"))?;
    let scan_ms = started.elapsed().as_secs_f64() * 1e3;
    if decoded != live {
        return Err(format!("decoded {decoded} != {live}"));
    }
    drop(wal);

    // Full open cost: scan + apply + derived loads.
    let started = Instant::now();
    let store = CollectionStore::open(root).map_err(|e| format!("open: {e}"))?;
    let open_ms = started.elapsed().as_secs_f64() * 1e3;
    let count = store.count();
    drop(store);
    if count != live {
        return Err(format!("reopened count {count} != {live}"));
    }
    let scan_open = scan_ms / open_ms.max(1e-9);
    let scan_mbps = (wal_bytes as f64 / 1e6) / (scan_ms / 1e3).max(1e-9);
    Ok(report::Row::new()
        .timing("scan_ms", scan_ms)
        .timing("open_ms", open_ms)
        .timing("scan/open", scan_open)
        .timing("scan_MB/s", scan_mbps)
        .fixed("txns", live)
        .fixed("wal_bytes", wal_bytes)
        .fixed("live_window", win_end - win_start))
}

fn main() {
    let live = quick::scale(20_000, 2_000) as u64;
    println!(
        "\nwal replay cost (live={live}, dim={DIM}, wal_segment_bytes=64KiB, repeats={})",
        report::repeats()
    );
    let mut statuses = Vec::new();
    for blob in [false, true] {
        let case = if blob { "blob" } else { "plain" };
        // Fixture is built once per configuration; each repetition is a
        // fresh reopen of the same directory (non-destructive).
        let dir = match build_fixture(live, blob) {
            Ok(dir) => dir,
            Err(e) => {
                statuses.push(report::report_reps(
                    case,
                    vec![Err(e)],
                    report::load_avg(),
                    report::ncpu(),
                ));
                continue;
            }
        };
        let root = dir.path().join("bench");
        statuses.push(report::run_case(case, || reopen(&root, live)));
        drop(dir);
    }
    report::summary(&statuses);
    println!(
        "\nread the scan/open column: a sparse offset index only removes the scan\n\
         part. It fires only when scan dominates open AND reopen latency is a\n\
         measured startup bottleneck (see the plan's 3.8 trigger rule)."
    );
}
