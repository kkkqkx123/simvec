//! Regression tests for named and kind collections exposing a dead-slot
//! garbage ratio and participating in the background maintenance pipeline
//! (worker three-way dispatch + sweep scheduling).
//!
//! These tests verify the deterministic pieces: the `needs_compaction`
//! threshold (ratio >= 0.2 AND absolute garbage >= 1000), that compaction
//! reclaims slots and clears the trigger, and that the three-way sync path
//! (`compact_collection`) keeps results correct for both store kinds.

use std::collections::BTreeMap;

use simvec::types::{CollectionConfig, DistanceMetric, PointId, VectorData, VectorSpaceConfig};
use simvec::LocalVectorEngine;

const DIM: usize = 4;

fn named_config() -> CollectionConfig {
    let spaces = BTreeMap::from([(
        "v".to_string(),
        VectorSpaceConfig::dense(DIM, DistanceMetric::Cosine),
    )]);
    CollectionConfig::with_named(spaces)
}

/// Write `total` points then delete `removed` of them, leaving garbage slots.
fn make_garbage_named(engine: &LocalVectorEngine, total: u64, removed: u64) {
    let points: Vec<_> = (0..total)
        .map(|i| {
            simvec::types::VectorPoint::with_named(
                i,
                "v",
                VectorData::dense(vec![i as f32 % 1.0 + 0.1; DIM]),
            )
        })
        .collect();
    engine.upsert_batch("c", &points).unwrap();
    // Delete directly on the store to avoid the engine's mutation hook
    // scheduling the background worker mid-test (racy for threshold checks).
    let store = engine.named_store("c").unwrap().unwrap();
    let ids: Vec<PointId> = (0..removed).map(PointId::from).collect();
    store.delete_batch(&ids).unwrap();
}

#[test]
fn named_needs_compaction_threshold_and_reclaim() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine.create_collection("c", &named_config()).unwrap();

    // 1500 slots, 1200 deleted -> ratio 0.8, garbage 1200 >= 1000.
    make_garbage_named(&engine, 1500, 1200);
    let store = engine.named_store("c").unwrap().unwrap();
    assert!(
        store.needs_compaction(),
        "high dead-slot ratio must trigger compaction"
    );
    assert_eq!(store.count(), 300);

    // Small collections must not thrash: 10 slots / 2 deleted.
    engine.compact_collection("c").unwrap();
    assert!(!store.needs_compaction(), "compaction clears the trigger");

    let small = tempfile::tempdir().unwrap();
    let engine2 = LocalVectorEngine::open(small.path()).unwrap();
    engine2.create_collection("c", &named_config()).unwrap();
    make_garbage_named(&engine2, 10, 2);
    let store2 = engine2.named_store("c").unwrap().unwrap();
    assert!(
        !store2.needs_compaction(),
        "small garbage count must not trigger compaction"
    );
}

#[test]
fn kind_needs_compaction_threshold_and_reclaim() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine
        .create_collection("c", &CollectionConfig::with_sparse(DistanceMetric::Dot))
        .unwrap();

    let points: Vec<_> = (0..1500)
        .map(|i| {
            simvec::types::VectorPoint::with_data(
                i,
                VectorData::sparse(vec![(i % 7) as u32], vec![1.0]),
            )
        })
        .collect();
    engine.upsert_batch("c", &points).unwrap();
    let ids: Vec<PointId> = (0..1200).map(PointId::from).collect();
    engine.delete_batch("c", &ids).unwrap();

    let store = engine.kind_store("c").unwrap().unwrap();
    assert!(
        store.needs_compaction(),
        "kind garbage must trigger compaction"
    );
    assert_eq!(store.count(), 300);
    engine.compact_collection("c").unwrap();
    assert!(!store.needs_compaction());
    assert_eq!(store.count(), 300, "compaction must preserve live points");
}

#[test]
fn sweep_schedules_without_breaking_queries() {
    // Exercise the three-way sweep dispatch: named/kind stores with garbage
    // are enqueued, dense stores use the ANN lifecycle. The enqueue itself
    // must not disturb subsequent queries under the gate-serial compaction.
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine.create_collection("c", &named_config()).unwrap();
    make_garbage_named(&engine, 1500, 1200);
    engine.run_maintenance_sweep();

    let query = simvec::types::SearchQuery::with_named("v", VectorData::dense(vec![0.2; DIM]), 5);
    let results = engine.search("c", &query).unwrap();
    assert_eq!(
        results.len(),
        5,
        "queries remain functional after sweep enqueue"
    );
}
