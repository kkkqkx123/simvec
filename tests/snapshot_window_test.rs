//! Snapshot window under concurrent writes.
//!
//! `snapshot_to` holds the maintenance lock and the queue gate for the whole
//! copy, so writers that arrive mid-copy block until it finishes. This test
//! pins the correctness side of that window (no timing thresholds): every
//! write applied before or during the snapshot is visible afterwards, and
//! the snapshot itself verifies.

use std::sync::Arc;
use std::thread;

use simvec::storage::{verify_snapshot, CollectionStore, WalPoint, WalRecord};
use simvec::types::{CollectionConfig, DistanceMetric, VectorPoint};

const DIM: usize = 16;
const SEGMENT_SLOTS: u32 = 64;

fn point(id: u64) -> VectorPoint {
    VectorPoint::new(
        id,
        (0..DIM)
            .map(|i| ((id as usize + i) % 100) as f32 / 100.0)
            .collect(),
    )
}

#[test]
fn snapshot_window_keeps_concurrent_writes() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("col");
    let store = CollectionStore::create_with_segment_slots(
        &root,
        "col",
        &CollectionConfig::new(DIM, DistanceMetric::Euclid),
        SEGMENT_SLOTS,
    )
    .unwrap();
    for id in 1..=200u64 {
        store
            .apply_ops(&[WalRecord::Upsert {
                point: WalPoint::from_point(&point(id)).unwrap(),
            }])
            .unwrap();
    }
    store.checkpoint().unwrap();

    // Four writers append disjoint id ranges while the main thread copies.
    let snap_dir = dir.path().join("snap");
    let handles: Vec<_> = (0..4u64)
        .map(|w| {
            let store = Arc::clone(&store);
            thread::spawn(move || {
                for id in 1_000 + w * 100..1_000 + (w + 1) * 100 {
                    store
                        .apply_ops(&[WalRecord::Upsert {
                            point: WalPoint::from_point(&point(id)).unwrap(),
                        }])
                        .unwrap();
                }
            })
        })
        .collect();
    store.snapshot_to(&snap_dir).unwrap();
    for handle in handles {
        handle.join().unwrap();
    }

    // Everything applied before or during the copy is visible after it, and
    // the snapshot manifest verifies against the copied tree.
    assert_eq!(store.count(), 600);
    for id in [1u64, 200, 1_000, 1_099, 1_399] {
        assert!(
            store.slot_of(&id.into()).is_some(),
            "id {id} lost across the snapshot window"
        );
    }
    let info = verify_snapshot(&snap_dir).unwrap();
    assert!(!info.files.is_empty());
}
