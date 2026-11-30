//! WAL replay cost: scan vs apply split, and what a segment index would save.
//!
//! The replay path scans every WAL segment mmap sequentially and then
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
//! Run: `QUICK=1 cargo bench --bench wal_replay_bench` for the seconds-long
//! gear, without `QUICK` for the promotion-scale gear.

#[path = "quick.rs"]
#[allow(dead_code)]
mod quick;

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
fn build_fixture(live: u64, blob: bool) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("bench");
    let mut storage = simvec::types::StorageConfig::default();
    // Small log segments force multi-segment replay, which is what an
    // offset index would accelerate.
    storage.wal_segment_bytes = 64 * 1024;
    let store = CollectionStore::create_with_storage_and_slots(
        &root,
        "bench",
        &CollectionConfig::new(DIM, DistanceMetric::Euclid),
        SEGMENT_SLOTS,
        &storage,
    )
    .expect("create");
    for id in 1..=live {
        store
            .apply_ops(&[WalRecord::Upsert {
                point: WalPoint::from_point(&point(id, blob)).expect("wal point"),
            }])
            .expect("upsert");
        // Keep WAL batches production-shaped: a tight loop lets the commit
        // queue coalesce everything into one giant batch (and one giant
        // segment, since a segment always grows to fit a batch). Yielding
        // periodically restores multi-batch, multi-segment logs.
        if id % 97 == 0 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    assert_eq!(store.count(), live);
    drop(store);
    dir
}

struct Row {
    txns: u64,
    wal_bytes: u64,
    segments: usize,
    scan_ms: f64,
    open_ms: f64,
}

fn run_case(live: u64, blob: bool) -> Row {
    let dir = build_fixture(live, blob);
    let root = dir.path().join("bench");
    let wal_dir = root.join("wal");
    let wal_bytes = dir_bytes(&wal_dir);

    // Pure scan cost: decode every record, apply nothing.
    if std::env::var("WAL_LS").is_ok() {
        let mut names: Vec<_> = std::fs::read_dir(&wal_dir)
            .unwrap()
            .flatten()
            .map(|e| {
                let len = e.metadata().map(|m| m.len()).unwrap_or(0);
                format!("{}:{len}", e.file_name().to_string_lossy())
            })
            .collect();
        names.sort();
        eprintln!("wal dir: {names:?}");
    }
    let started = Instant::now();
    let wal = Wal::open_or_create(&wal_dir, 64 * 1024).expect("wal open");
    let segments = wal.segment_names().len();
    let mut decoded = 0u64;
    wal.replay(|_| {
        decoded += 1;
        Ok(())
    })
    .expect("replay");
    let scan_ms = started.elapsed().as_secs_f64() * 1e3;
    assert_eq!(decoded, live, "every un-checkpointed txn must decode");
    drop(wal);

    // Full open cost: scan + apply + derived loads.
    let started = Instant::now();
    let store = CollectionStore::open(&root).expect("open");
    let open_ms = started.elapsed().as_secs_f64() * 1e3;
    assert_eq!(store.count(), live);

    Row {
        txns: live,
        wal_bytes,
        segments,
        scan_ms,
        open_ms,
    }
}

fn main() {
    let live = quick::scale(20_000, 2_000) as u64;
    println!("\nwal replay cost (live={live}, dim={DIM}, wal_segment_bytes=64KiB)");
    println!(
        "{:>8} {:>6} {:>10} {:>9} {:>10} {:>9} {:>10}",
        "blob", "txns", "wal_bytes", "segments", "scan_ms", "open_ms", "scan/open"
    );
    for blob in [false, true] {
        let row = run_case(live, blob);
        let ratio = row.scan_ms / row.open_ms.max(1e-9);
        let mbs = (row.wal_bytes as f64 / 1e6) / (row.scan_ms / 1e3).max(1e-9);
        println!(
            "{:>8} {:>6} {:>10} {:>9} {:>10.1} {:>9.1} {:>10.2}  ({mbs:.1} MB/s scan)",
            if blob { "yes" } else { "no" },
            row.txns,
            row.wal_bytes,
            row.segments,
            row.scan_ms,
            row.open_ms,
            ratio,
        );
    }
    println!(
        "\nread the scan/open column: a sparse offset index only removes the scan\n\
         part. It fires only when scan dominates open AND reopen latency is a\n\
         measured startup bottleneck (see the plan's 3.8 trigger rule)."
    );
}
