//! Compaction of a named dense space must migrate the ANN topology instead of
//! rebuilding it, without costing recall and without breaking the on-disk
//! graph for a later reopen.
//!
//! Compaction re-packs live points into a dense prefix, so every slot number
//! moves. The graph is a derived structure, so the safe fallback is always a
//! full `O(N log N)` rebuild — but that rebuild is the most expensive part of a
//! compaction, and the topology does not depend on the numbering. These tests
//! pin the observable contract of migrating it instead:
//!
//! - results after a compaction still match brute force (recall is preserved,
//!   not just "the graph is still trained");
//! - the migrated graph is written as an ordinary `hnsw.bin`, so a reopen
//!   loads it rather than rebuilding;
//! - `maintenance_status` reports the space as trained and not needing a
//!   rebuild, which is what tells the maintenance sweep no work is owed.

use std::collections::{BTreeMap, HashSet};

use simvec::types::{
    CollectionConfig, DistanceMetric, HnswConfig, IndexConfig, PointId, SearchQuery, VectorData,
    VectorPoint, VectorSpaceConfig,
};
use simvec::LocalVectorEngine;

const DIM: usize = 8;
const POINTS: u64 = 1500;

fn vector(i: u64) -> Vec<f32> {
    (0..DIM)
        .map(|d| {
            let mut z = (i * 1_000_003 + d as u64 * 79_219).wrapping_add(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    1.0 - dot / (na * nb)
}

fn config() -> CollectionConfig {
    let space = VectorSpaceConfig::dense(DIM, DistanceMetric::Cosine).with_index(
        IndexConfig::Hnsw(HnswConfig {
            m: 16,
            ef_construct: 100,
            ef_search: 100,
            ..HnswConfig::default()
        }),
    );
    CollectionConfig::with_named(BTreeMap::from([("v".to_string(), space)]))
}

fn points(ids: impl Iterator<Item = u64>) -> Vec<VectorPoint> {
    ids.map(|i| VectorPoint::with_named(i, "v", VectorData::dense(vector(i))))
        .collect()
}

fn queries(n: u64) -> Vec<Vec<f32>> {
    (0..n)
        .map(|i| {
            vector(i * 31 + 7)
                .into_iter()
                .map(|x| x + 0.013)
                .collect()
        })
        .collect()
}

fn recall(
    engine: &LocalVectorEngine,
    collection: &str,
    live: &[u64],
    probes: &[Vec<f32>],
    k: usize,
) -> f64 {
    let mut total = 0.0;
    for probe in probes {
        let mut truth: Vec<(f32, u64)> = live
            .iter()
            .map(|id| (cosine_distance(probe, &vector(*id)), *id))
            .collect();
        truth.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let expected: HashSet<String> = truth
            .iter()
            .take(k)
            .map(|(_, id)| id.to_string())
            .collect();
        let query = SearchQuery::with_named("v", VectorData::dense(probe.clone()), k);
        let got: HashSet<String> = engine
            .search(collection, &query)
            .unwrap()
            .into_iter()
            .map(|r| r.id.to_string())
            .collect();
        total += expected.intersection(&got).count() as f64 / k as f64;
    }
    total / probes.len() as f64
}

#[test]
fn compaction_preserves_ann_recall_and_reload() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine.create_collection("c", &config()).unwrap();
    engine
        .upsert_batch("c", &points(0..POINTS))
        .unwrap();
    // Publish the graph (a checkpoint does that for a named dense space).
    engine.compact_collection("c").unwrap();

    let probes = queries(25);
    let all: Vec<u64> = (0..POINTS).collect();
    let before = recall(&engine, "c", &all, &probes, 10);
    assert!(before >= 0.9, "the reference graph must be good: {before}");

    // Reclaim 30% of the slots, then compact again: this is the pass that used
    // to rebuild the graph from scratch.
    let deleted: Vec<u64> = all.iter().copied().filter(|id| id % 10 < 3).collect();
    for id in &deleted {
        engine.delete("c", &PointId::from(id.to_string())).unwrap();
    }
    let live: Vec<u64> = all.iter().copied().filter(|id| id % 10 >= 3).collect();
    engine.compact_collection("c").unwrap();

    let after = recall(&engine, "c", &live, &probes, 10);
    assert!(
        after >= before * 0.95,
        "compaction must not cost recall: before {before}, after {after}"
    );
    assert!(after >= 0.9, "recall collapsed after compaction: {after}");

    // The space reports a trained graph that needs no rebuild; that verdict is
    // exactly the migrated row hash matching the compacted slot set.
    let status = engine.maintenance_status("c").unwrap();
    let space = status.by_space.get("v").expect("dense space status");
    assert!(space.ann_trained, "the migrated graph must stay trained");
    assert!(
        !space.ann_needs_rebuild,
        "a migrated graph covers the compacted rows already"
    );
    assert_eq!(space.live_count, live.len() as u64);

    // Reopen: the migrated topology was saved as an ordinary `hnsw.bin`, so it
    // must load as trained and serve the same recall.
    drop(engine);
    let reopened = LocalVectorEngine::open(dir.path()).unwrap();
    let status = reopened.maintenance_status("c").unwrap();
    assert!(
        status.by_space.get("v").unwrap().ann_trained,
        "the migrated graph must reload from disk"
    );
    let after_reopen = recall(&reopened, "c", &live, &probes, 10);
    assert!(
        after_reopen >= before * 0.95,
        "reopened recall regressed: before {before}, after {after_reopen}"
    );
}
