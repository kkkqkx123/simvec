//! One `SearchQuery` semantic across dense / named / kind collections.
//!
//! I-1: dense paths read the *effective* threshold and limit (methods), not
//! the raw fields, so a query deserialized from JSON with only `search_mode`
//! set behaves exactly like one built with `with_range`/`with_knn`.
//! I-2: non-finite thresholds are rejected at every store entry.
//! I-3: `TopK(n)` is accepted on named/kind as `limit = n ∧ no threshold`.

use std::collections::BTreeMap;

use simvec::types::{
    CollectionConfig, DistanceMetric, IndexConfig, SearchMode, SearchQuery, SearchResult,
    VectorData, VectorPoint, VectorSpaceConfig,
};
use simvec::{LocalVectorEngine, VectorSearchError};

const DIM: usize = 8;
const N: u64 = 60;
const ALL: usize = (N as usize) + 10;

fn dense(i: u64) -> Vec<f32> {
    let mut v = vec![0.0f32; DIM];
    let base = (i as usize) % DIM;
    v[base] = 1.0;
    for (j, x) in v.iter_mut().enumerate() {
        if j != base {
            *x = (((i as usize) * 31 + j * 17) % 97) as f32 * 0.01;
        }
    }
    v
}

fn ids(results: &[SearchResult]) -> Vec<String> {
    results.iter().map(|r| r.id.to_string()).collect()
}

fn seed_dense(engine: &LocalVectorEngine, name: &str) {
    engine
        .create_collection(name, &CollectionConfig::new(DIM, DistanceMetric::Cosine))
        .unwrap();
    let points: Vec<_> = (0..N)
        .map(|i| VectorPoint::with_data(i, VectorData::dense(dense(i))))
        .collect();
    engine.upsert_batch(name, &points).unwrap();
}

fn seed_named(engine: &LocalVectorEngine, name: &str) {
    let spaces = BTreeMap::from([(
        "dense".to_string(),
        VectorSpaceConfig::dense(DIM, DistanceMetric::Cosine).with_index(IndexConfig::Flat),
    )]);
    engine
        .create_collection(name, &CollectionConfig::with_named(spaces))
        .unwrap();
    let points: Vec<_> = (0..N)
        .map(|i| VectorPoint::with_named(i, "dense", VectorData::dense(dense(i))))
        .collect();
    engine.upsert_batch(name, &points).unwrap();
}

/// A query that only sets `search_mode` — exactly what JSON deserialization
/// produces — leaving `score_threshold`/`limit` at their structural defaults.
fn range_from_json(
    data: VectorData,
    radius: f32,
    max_results: Option<usize>,
    limit: usize,
) -> SearchQuery {
    let mut q = match data {
        VectorData::Dense(v) => SearchQuery::new(v, limit),
        other => SearchQuery::with_data(other, limit),
    };
    q.search_mode = Some(SearchMode::Range {
        radius,
        max_results,
    });
    q
}

#[test]
fn dense_range_from_json_matches_with_range() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    seed_dense(&engine, "d");

    let probe = dense(7);
    let built = SearchQuery::new(probe.clone(), 10).with_range(0.5, Some(3));
    let from_json = range_from_json(VectorData::dense(probe), 0.5, Some(3), 10);

    let a = engine.search("d", &built).unwrap();
    let b = engine.search("d", &from_json).unwrap();
    assert_eq!(ids(&a), ids(&b), "builder and JSON paths must agree on ids");
    for (x, y) in a.iter().zip(b.iter()) {
        assert!(
            (x.score - y.score).abs() <= 1e-6,
            "scores must be bit-equal"
        );
    }
    assert_eq!(a.len(), 3, "max_results caps the result set");
    assert!(a.iter().all(|r| r.score >= 0.5), "threshold is applied");
}

#[test]
fn dense_range_without_max_results_falls_back_to_limit() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    seed_dense(&engine, "d");

    let q = range_from_json(VectorData::dense(dense(11)), 0.5, None, 5);
    let got = engine.search("d", &q).unwrap();
    assert_eq!(got.len(), 5, "max_results = None falls back to limit=5");
}

#[test]
fn dense_range_threshold_is_inclusive() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    seed_dense(&engine, "d");

    // radius = -inf would keep everything but is rejected; use a score that
    // exactly matches a real point to verify the `>=` (inclusive) boundary.
    let all = engine
        .search("d", &SearchQuery::new(dense(3), ALL))
        .unwrap();
    let boundary = all[10].score;
    let q = range_from_json(VectorData::dense(dense(3)), boundary, None, ALL);
    let got = engine.search("d", &q).unwrap();
    assert!(
        got.iter().any(|r| (r.score - boundary).abs() <= 1e-6),
        "a point exactly at radius must be retained (`>=`)"
    );
    assert!(got.iter().all(|r| r.score >= boundary - 1e-6));
}

#[test]
fn topk_and_limit_are_the_same_query() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    seed_dense(&engine, "d");

    let mut topk = SearchQuery::new(dense(5), 99);
    topk.limit = 99;
    topk.search_mode = Some(SearchMode::TopK(5));
    let plain = SearchQuery::new(dense(5), 5);

    let a = engine.search("d", &topk).unwrap();
    let b = engine.search("d", &plain).unwrap();
    assert_eq!(ids(&a), ids(&b), "TopK(5) ≡ limit=5, no threshold");
    assert_eq!(a.len(), 5);
}

#[test]
fn named_and_dense_agree_on_range_from_json() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    seed_dense(&engine, "d");
    seed_named(&engine, "n");

    let probe = dense(13);
    let mut qd = range_from_json(VectorData::dense(probe.clone()), 0.5, Some(4), 10);
    let mut qn = SearchQuery::with_named("dense", VectorData::dense(probe), 10);
    qn.search_mode = Some(SearchMode::Range {
        radius: 0.5,
        max_results: Some(4),
    });
    // Keep the shared fields identical.
    qd.with_payload = Some(false);
    qn.with_payload = Some(false);

    let a = engine.search("d", &qd).unwrap();
    let b = engine.search("n", &qn).unwrap();
    assert_eq!(ids(&a), ids(&b), "dense and named agree from the JSON path");
    for (x, y) in a.iter().zip(b.iter()) {
        assert!((x.score - y.score).abs() <= 1e-4);
    }
}

#[test]
fn non_finite_threshold_is_rejected_everywhere() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    seed_dense(&engine, "d");
    seed_named(&engine, "n");
    engine
        .create_collection("s", &CollectionConfig::with_sparse(DistanceMetric::Dot))
        .unwrap();
    let (idx, val) = (vec![1u32, 2], vec![1.0f32, 0.5]);
    engine
        .upsert_batch(
            "s",
            &[VectorPoint::with_data(1, VectorData::sparse(idx, val))],
        )
        .unwrap();

    let bad = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    for value in bad {
        // dense via score_threshold field
        let mut q = SearchQuery::new(dense(1), 5);
        q.score_threshold = Some(value);
        assert!(matches!(
            engine.search("d", &q).unwrap_err(),
            VectorSearchError::InvalidConfig(_)
        ));
        // dense via Range radius
        let q = range_from_json(VectorData::dense(dense(1)), value, None, 5);
        assert!(matches!(
            engine.search("d", &q).unwrap_err(),
            VectorSearchError::InvalidConfig(_)
        ));
        // named via score_threshold field
        let mut q = SearchQuery::with_named("dense", VectorData::dense(dense(1)), 5);
        q.score_threshold = Some(value);
        assert!(matches!(
            engine.search("n", &q).unwrap_err(),
            VectorSearchError::InvalidConfig(_)
        ));
        // named via Range radius
        let mut q = SearchQuery::with_named("dense", VectorData::dense(dense(1)), 5);
        q.search_mode = Some(SearchMode::Range {
            radius: value,
            max_results: None,
        });
        assert!(matches!(
            engine.search("n", &q).unwrap_err(),
            VectorSearchError::InvalidConfig(_)
        ));
        // kind (sparse) via score_threshold field
        let mut q = SearchQuery::with_data(VectorData::sparse(vec![1], vec![1.0]), 5);
        q.score_threshold = Some(value);
        assert!(matches!(
            engine.search("s", &q).unwrap_err(),
            VectorSearchError::InvalidConfig(_)
        ));
        // kind (sparse) via Range radius
        let mut q = SearchQuery::with_data(VectorData::sparse(vec![1], vec![1.0]), 5);
        q.search_mode = Some(SearchMode::Range {
            radius: value,
            max_results: None,
        });
        assert!(matches!(
            engine.search("s", &q).unwrap_err(),
            VectorSearchError::InvalidConfig(_)
        ));
    }
}

#[test]
fn topk_is_accepted_on_named_and_ignores_threshold() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    seed_named(&engine, "n");

    let mut q = SearchQuery::with_named("dense", VectorData::dense(dense(1)), 5);
    q.search_mode = Some(SearchMode::TopK(5));
    q.score_threshold = Some(0.99);
    assert_eq!(engine.search("n", &q).unwrap().len(), 5);
}
