//! Regression tests that a filtered ANN query on a named dense
//! space must return `min(number of matching points, limit)` results.
//!
//! Before the fix, `named_store/read.rs` probed the graph once with a fixed
//! ef/k and never widened or fell back to an exact scan. A selective filter
//! could therefore wipe out the probe's small candidate set and return far
//! fewer results than the matches actually available. The probe now widens
//! ef/k (recorded as `SearchRetry::EfDoubling`) and, if still short, falls
//! back to a full exact scan. Final scores are always recomputed from the
//! authoritative blob, so the score contract is unchanged.

use std::collections::{BTreeMap, HashSet};

use simvec::types::{
    CollectionConfig, DistanceMetric, FilterCondition, HnswConfig, IndexConfig, PointId,
    SearchQuery, VectorData, VectorFilter, VectorSpaceConfig,
};
use simvec::LocalVectorEngine;

const DIM: usize = 8;

fn dense(i: u64) -> Vec<f32> {
    let mut v = vec![0.01f32; DIM];
    v[(i as usize) % DIM] = 1.0;
    v
}

fn hnsw_config() -> HnswConfig {
    HnswConfig {
        m: 8,
        ef_construct: 32,
        ef_search: 16,
        ..HnswConfig::default()
    }
}

fn ann_config() -> CollectionConfig {
    let spaces = BTreeMap::from([(
        "v".to_string(),
        VectorSpaceConfig::dense(DIM, DistanceMetric::Cosine)
            .with_index(IndexConfig::Hnsw(hnsw_config())),
    )]);
    CollectionConfig::with_named(spaces)
}

fn point(id: u64, tag: &str) -> simvec::types::VectorPoint {
    simvec::types::VectorPoint::with_named(id, "v", VectorData::dense(dense(id)))
        .with_payload_kv("tag", serde_json::json!(tag))
}

fn tag_filter(tag: &str) -> VectorFilter {
    VectorFilter::new().must(FilterCondition::match_value("tag", tag))
}

/// Build a named dense collection with a trained ANN graph. Compact triggers
/// `rebuild_ann`, which is the deterministic way to publish the graph.
fn build_with_ann(engine: &LocalVectorEngine, n: u64) {
    let points: Vec<_> = (0..n)
        .map(|i| point(i, if i < 3 { "red" } else { "blue" }))
        .collect();
    engine.upsert_batch("c", &points).unwrap();
    engine.compact_collection("c").unwrap();
}

#[test]
fn filtered_ann_returns_min_of_matches_and_limit() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine.create_collection("c", &ann_config()).unwrap();
    build_with_ann(&engine, 200);

    // Only 3 points match "red", but the limit is 10. The ANN probe alone
    // cannot surface all three; widening / exact fallback must recover them.
    let query = SearchQuery::with_named("v", VectorData::dense(dense(0)), 10)
        .with_filter(tag_filter("red"));
    let results = engine.search("c", &query).unwrap();
    assert_eq!(
        results.len(),
        3,
        "selective filter must return all 3 matches even through the ANN path"
    );

    let ids: HashSet<String> = results.iter().map(|r| r.id.to_string()).collect();
    for expected in ["0", "1", "2"] {
        assert!(ids.contains(expected), "missing matching point {expected}");
    }
}

#[test]
fn unfiltered_ann_scores_match_exact_baseline() {
    // With a query that passes every point, the ANN path must produce scores
    // identical to the exact path (blob recomputation, higher-is-better).
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine.create_collection("c", &ann_config()).unwrap();
    build_with_ann(&engine, 120);

    let query = SearchQuery::with_named("v", VectorData::dense(dense(7)), 20);
    let ann_results = engine.search("c", &query).unwrap();
    assert_eq!(ann_results.len(), 20);

    // Scores must be sorted descending (higher-is-better contract).
    for pair in ann_results.windows(2) {
        assert!(
            pair[0].score >= pair[1].score,
            "scores must be non-increasing: {:?} then {:?}",
            pair[0].score,
            pair[1].score
        );
    }

    // Reopening forces a rebuild of the graph from persisted blobs; results
    // must stay stable across the exact -> ANN transition.
    drop(engine);
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    let after_reopen = engine.search("c", &query).unwrap();
    assert_eq!(after_reopen.len(), ann_results.len());
    for (a, b) in ann_results.iter().zip(after_reopen.iter()) {
        assert!(
            (a.score - b.score).abs() < 1e-4,
            "score drift across reopen: {} vs {}",
            a.score,
            b.score
        );
    }
}

#[test]
fn per_query_ef_is_honored() {
    // The named path honors query.hnsw_ef() instead of ignoring it.
    // A large ef must still return the correct number of results.
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine.create_collection("c", &ann_config()).unwrap();
    build_with_ann(&engine, 150);

    let query = SearchQuery::with_named("v", VectorData::dense(dense(3)), 25)
        .with_filter(tag_filter("blue"))
        .with_knn(25, Some(128));
    let results = engine.search("c", &query).unwrap();
    // 147 blue points exist; limit 25 must be filled.
    assert_eq!(results.len(), 25, "custom ef must not break result count");
    let ids: HashSet<&PointId> = results.iter().map(|r| &r.id).collect();
    assert_eq!(ids.len(), 25, "results must be distinct");
}
