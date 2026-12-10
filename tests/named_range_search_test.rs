//! `SearchMode::Range` on named and kind (exact-scan) collections.
//!
//! `Range` semantics in simvec are "`radius` = public score lower bound,
//! `max_results` = result cap (falling back to `limit`)". Both halves were
//! already implemented on the exact-scan read paths
//! (`SearchQuery::score_threshold` / `SearchQuery::effective_limit`), but a
//! whitelist — `reject_exact_query_controls` — rejected `Range` together with
//! `TopK`. The whitelist now admits both (`TopK` is an alias of `KNN`), while
//! dense-only `nprobe`/`quantization` controls stay rejected.
//!
//! The oracle used here is "the engine's own unlimited exact scan": a plain
//! `KNN` query with `limit >= live rows` visits every point and scores it
//! through the reference path, so filtering that ranking by `score >= radius`
//! and truncating it is exactly what a brute-force enumeration produces.

use std::collections::BTreeMap;

use simvec::types::{
    CollectionConfig, DistanceMetric, FilterCondition, IndexConfig, MultiConfig, SearchMode,
    SearchQuery, SearchResult, VectorData, VectorFilter, VectorPoint, VectorSpaceConfig,
};
use simvec::{LocalVectorEngine, VectorSearchError};

const DIM: usize = 8;
const N: u64 = 200;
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

fn sparse(i: u64) -> (Vec<u32>, Vec<f32>) {
    // Deterministic, overlapping term sets so posting scans see real
    // competition between points.
    let a = (i % 24) as u32;
    let b = ((i * 7 + 3) % 24) as u32;
    (vec![a, b, 42], vec![1.0, 0.5 + (i % 5) as f32 * 0.1, 0.25])
}

fn multi(i: u64) -> Vec<Vec<f32>> {
    vec![dense(i), dense(i + 1), dense(i + 2)]
}

fn flat(vs: usize, metric: DistanceMetric) -> VectorSpaceConfig {
    VectorSpaceConfig::dense(vs, metric).with_index(IndexConfig::Flat)
}

fn named_config() -> CollectionConfig {
    let spaces = BTreeMap::from([
        ("dense".to_string(), flat(DIM, DistanceMetric::Cosine)),
        (
            "sparse".to_string(),
            VectorSpaceConfig::sparse(DistanceMetric::Dot),
        ),
        (
            "multi".to_string(),
            VectorSpaceConfig::multi(DIM, DistanceMetric::Cosine, MultiConfig::new(4))
                .with_index(IndexConfig::Flat),
        ),
    ]);
    CollectionConfig::with_named(spaces)
}

fn named_point(i: u64) -> VectorPoint {
    let (idx, val) = sparse(i);
    VectorPoint::with_named(i, "dense", VectorData::dense(dense(i)))
        .with_named_vector("sparse", VectorData::sparse(idx, val))
        .with_named_vector("multi", VectorData::multi(multi(i)))
        .with_payload_kv("bucket", serde_json::json!(format!("b{}", i % 3)))
}

fn seed_named(engine: &LocalVectorEngine, name: &str) {
    engine.create_collection(name, &named_config()).unwrap();
    let points: Vec<_> = (0..N).map(named_point).collect();
    engine.upsert_batch(name, &points).unwrap();
}

fn ids(results: &[SearchResult]) -> Vec<String> {
    results.iter().map(|r| r.id.to_string()).collect()
}

fn as_pairs(results: Vec<SearchResult>) -> Vec<(String, f32)> {
    results
        .into_iter()
        .map(|r| (r.id.to_string(), r.score))
        .collect()
}

/// Unlimited exact ranking of one named space — the oracle for `Range`.
fn ranking(
    engine: &LocalVectorEngine,
    collection: &str,
    space: &str,
    query: VectorData,
) -> Vec<(String, f32)> {
    as_pairs(
        engine
            .search(collection, &SearchQuery::with_named(space, query, ALL))
            .unwrap(),
    )
}

/// Apply the documented `Range` contract to an unlimited ranking.
fn expect_range(
    all: &[(String, f32)],
    radius: f32,
    cap: Option<usize>,
    limit: usize,
) -> Vec<String> {
    let mut kept: Vec<String> = all
        .iter()
        .filter(|(_, score)| *score >= radius)
        .map(|(id, _)| id.clone())
        .collect();
    kept.truncate(cap.unwrap_or(limit));
    kept
}

/// Pick a `radius` that keeps at least `floor` rows while still excluding some
/// (the highest such score, so the split is a real bound, not a degenerate one).
fn split_radius(all: &[(String, f32)], floor: usize) -> f32 {
    let n = all.len();
    for (_, score) in all.iter() {
        let kept = all.iter().filter(|(_, other)| *other >= *score).count();
        if kept >= floor && kept < n {
            return *score;
        }
    }
    all[n - 1].1
}

#[test]
fn range_returns_exactly_the_points_above_radius() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    seed_named(&engine, "c");

    let probe = dense(7);
    let all = ranking(&engine, "c", "dense", VectorData::dense(probe.clone()));
    assert_eq!(
        all.len(),
        N as usize,
        "the oracle must see every live point"
    );

    let radius = split_radius(&all, 20);
    let uncapped: Vec<&(String, f32)> = all.iter().filter(|(_, s)| *s >= radius).collect();
    assert!(
        uncapped.len() > 10 && uncapped.len() < all.len(),
        "the radius must leave a real, strict subset: {} of {}",
        uncapped.len(),
        all.len()
    );
    // `limit` is 10 and `max_results` is absent, so that is the effective cap.
    let expected: Vec<String> = uncapped.iter().take(10).map(|(id, _)| id.clone()).collect();

    let query =
        SearchQuery::with_named("dense", VectorData::dense(probe), 10).with_range(radius, None);
    let got = engine.search("c", &query).unwrap();
    assert_eq!(
        ids(&got),
        expected,
        "the result must be the oracle's `score >= radius` prefix, in order"
    );
    assert!(
        got.iter().all(|r| r.score >= radius),
        "no result may fall below radius"
    );
}

#[test]
fn range_max_results_caps_the_result_set() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    seed_named(&engine, "c");

    let probe = dense(11);
    let all = ranking(&engine, "c", "dense", VectorData::dense(probe.clone()));
    let radius = split_radius(&all, 20);
    let expected = expect_range(&all, radius, Some(3), 10);
    assert_eq!(
        expected.len(),
        3,
        "the oracle must have more than three to give"
    );
    assert_eq!(
        expected,
        all.iter()
            .take(3)
            .map(|(id, _)| id.clone())
            .collect::<Vec<_>>(),
        "the cap keeps the globally best three"
    );

    let query =
        SearchQuery::with_named("dense", VectorData::dense(probe), 50).with_range(radius, Some(3));
    let got = engine.search("c", &query).unwrap();
    assert_eq!(ids(&got), expected, "max_results caps the page");
}

#[test]
fn range_without_max_results_falls_back_to_limit() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    seed_named(&engine, "c");

    let probe = dense(13);
    let all = ranking(&engine, "c", "dense", VectorData::dense(probe.clone()));
    let radius = split_radius(&all, 20);
    let query = SearchQuery::with_named("dense", VectorData::dense(probe.clone()), 5)
        .with_range(radius, None);
    let got = engine.search("c", &query).unwrap();
    assert_eq!(got.len(), 5, "max_results: None falls back to query.limit");

    // ...and a dense collection with the same parameters agrees on the count.
    engine
        .create_collection("d", &CollectionConfig::new(DIM, DistanceMetric::Cosine))
        .unwrap();
    let points: Vec<_> = (0..N)
        .map(|i| VectorPoint::with_data(i, VectorData::dense(dense(i))))
        .collect();
    engine.upsert_batch("d", &points).unwrap();
    let dense_got = engine
        .search("d", &SearchQuery::new(probe, 5).with_range(radius, None))
        .unwrap();
    assert_eq!(
        dense_got.len(),
        got.len(),
        "named and dense agree on the cap"
    );
}

#[test]
fn range_on_sparse_space_matches_bruteforce() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    seed_named(&engine, "c");

    let (idx, val) = sparse(5);
    let probe = VectorData::sparse(idx, val);
    let all = ranking(&engine, "c", "sparse", probe.clone());
    assert_eq!(all.len(), N as usize);
    let radius = split_radius(&all, 10);
    let expected = expect_range(&all, radius, None, 10);
    assert!(!expected.is_empty(), "the radius must keep something");

    let query = SearchQuery::with_named("sparse", probe, 10).with_range(radius, None);
    let got = engine.search("c", &query).unwrap();
    assert_eq!(ids(&got), expected, "sparse range must match the oracle");
    assert!(got.iter().all(|r| r.score >= radius));
}

#[test]
fn range_on_multi_space_matches_bruteforce() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    seed_named(&engine, "c");

    let probe = VectorData::multi(multi(9));
    let all = ranking(&engine, "c", "multi", probe.clone());
    assert_eq!(all.len(), N as usize);
    let radius = split_radius(&all, 20);
    let uncapped: Vec<&(String, f32)> = all.iter().filter(|(_, s)| *s >= radius).collect();
    assert!(
        uncapped.len() > 10 && uncapped.len() < all.len(),
        "the radius must leave a real, strict subset: {} of {}",
        uncapped.len(),
        all.len()
    );
    let expected = expect_range(&all, radius, None, 10);

    let query = SearchQuery::with_named("multi", probe, 10).with_range(radius, None);
    let got = engine.search("c", &query).unwrap();
    assert_eq!(ids(&got), expected, "multi range must match the oracle");
}

#[test]
fn range_respects_filter_and_offset() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    seed_named(&engine, "c");

    let filter = VectorFilter::new().must(FilterCondition::match_value("bucket", "b1"));
    let probe = dense(3);
    // Oracle: the same unlimited scan, but filtered.
    let all = as_pairs(
        engine
            .search(
                "c",
                &SearchQuery::with_named("dense", VectorData::dense(probe.clone()), ALL)
                    .with_filter(filter.clone()),
            )
            .unwrap(),
    );
    assert!(all.len() > 20, "the filter must keep a usable subset");

    // A bound that leaves more than offset + limit rows behind the filter.
    let radius = split_radius(&all, 10);
    let expected: Vec<String> = all
        .iter()
        .filter(|(_, score)| *score >= radius)
        .map(|(id, _)| id.clone())
        .skip(3)
        .take(4)
        .collect();
    assert_eq!(
        expected.len(),
        4,
        "the page must be full for this assertion"
    );

    let query = SearchQuery::with_named("dense", VectorData::dense(probe), 4)
        .with_range(radius, Some(4))
        .with_filter(filter)
        .with_offset(3);
    let got = engine.search("c", &query).unwrap();
    assert_eq!(
        ids(&got),
        expected,
        "the filter screens first and the offset skips afterwards"
    );
}

#[test]
fn range_matches_dense_collection_semantics() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    seed_named(&engine, "c");

    // Same rows, same metric, but a single-space dense collection.
    engine
        .create_collection("d", &CollectionConfig::new(DIM, DistanceMetric::Cosine))
        .unwrap();
    let points: Vec<_> = (0..N)
        .map(|i| VectorPoint::with_data(i, VectorData::dense(dense(i))))
        .collect();
    engine.upsert_batch("d", &points).unwrap();

    let probe = dense(21);
    let named = engine
        .search(
            "c",
            &SearchQuery::with_named("dense", VectorData::dense(probe.clone()), 10)
                .with_range(0.5, Some(12)),
        )
        .unwrap();
    let dense = engine
        .search("d", &SearchQuery::new(probe, 10).with_range(0.5, Some(12)))
        .unwrap();
    assert!(!named.is_empty(), "the radius must leave results behind");
    assert_eq!(ids(&named), ids(&dense), "identical id order");
    for (a, b) in named.iter().zip(dense.iter()) {
        assert!(
            (a.score - b.score).abs() <= 1e-4,
            "score {} vs {} for {}",
            a.score,
            b.score,
            a.id
        );
    }
}

#[test]
fn range_rejects_non_finite_radius() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    seed_named(&engine, "c");

    for radius in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let query = SearchQuery::with_named("dense", VectorData::dense(dense(1)), 10)
            .with_range(radius, None);
        let err = engine.search("c", &query).unwrap_err();
        assert!(
            matches!(err, VectorSearchError::InvalidConfig(ref msg) if msg.contains("finite")),
            "radius {radius} must be rejected, got {err:?}"
        );
    }
}

#[test]
fn topk_search_mode_matches_limit_without_threshold() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    seed_named(&engine, "c");

    // TopK(n) is accepted on named and ignores a caller-supplied threshold:
    // it is exactly `limit = n ∧ score_threshold = None`.
    let mut topk = SearchQuery::with_named("dense", VectorData::dense(dense(1)), 5);
    topk.search_mode = Some(SearchMode::TopK(5));
    topk.score_threshold = Some(0.99);
    let got = engine.search("c", &topk).unwrap();
    assert_eq!(got.len(), 5, "TopK(5) returns exactly five rows");

    let plain = SearchQuery::with_named("dense", VectorData::dense(dense(1)), 5);
    assert_eq!(
        ids(&got),
        ids(&engine.search("c", &plain).unwrap()),
        "TopK(5) is bit-for-bit the plain limit=5, no-threshold query"
    );

    // The guard still bites on the genuinely dense-only knobs.
    let mut nprobe = SearchQuery::with_named("dense", VectorData::dense(dense(1)), 5);
    nprobe.nprobe = Some(4);
    assert!(matches!(
        engine.search("c", &nprobe).unwrap_err(),
        VectorSearchError::InvalidConfig(_)
    ));
    let mut quant = SearchQuery::with_named("dense", VectorData::dense(dense(1)), 5);
    quant.quantization = Some(Default::default());
    assert!(matches!(
        engine.search("c", &quant).unwrap_err(),
        VectorSearchError::InvalidConfig(_)
    ));
}

#[test]
fn range_is_allowed_on_kind_collections() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();

    // Sparse kind collection.
    engine
        .create_collection("s", &CollectionConfig::with_sparse(DistanceMetric::Dot))
        .unwrap();
    let points: Vec<_> = (0..N)
        .map(|i| {
            let (idx, val) = sparse(i);
            VectorPoint::with_data(i, VectorData::sparse(idx, val))
        })
        .collect();
    engine.upsert_batch("s", &points).unwrap();
    let (idx, val) = sparse(5);
    let probe = VectorData::sparse(idx, val);
    let all = as_pairs(
        engine
            .search("s", &SearchQuery::with_data(probe.clone(), ALL))
            .unwrap(),
    );
    assert_eq!(all.len(), N as usize);
    let radius = split_radius(&all, 10);
    let expected = expect_range(&all, radius, None, 10);
    assert!(!expected.is_empty());
    let got = engine
        .search(
            "s",
            &SearchQuery::with_data(probe, 10).with_range(radius, None),
        )
        .unwrap();
    assert_eq!(ids(&got), expected, "sparse kind collection honors Range");

    // Multi kind collection.
    engine
        .create_collection(
            "m",
            &CollectionConfig::with_multi(DIM, DistanceMetric::Cosine, MultiConfig::new(4)),
        )
        .unwrap();
    let points: Vec<_> = (0..N)
        .map(|i| VectorPoint::with_data(i, VectorData::multi(multi(i))))
        .collect();
    engine.upsert_batch("m", &points).unwrap();
    let probe = VectorData::multi(multi(9));
    let all = as_pairs(
        engine
            .search("m", &SearchQuery::with_data(probe.clone(), ALL))
            .unwrap(),
    );
    let radius = split_radius(&all, 20);
    let expected = expect_range(&all, radius, None, 10);
    let got = engine
        .search(
            "m",
            &SearchQuery::with_data(probe, 10).with_range(radius, None),
        )
        .unwrap();
    assert_eq!(ids(&got), expected, "multi kind collection honors Range");

    // TopK is admitted on kind collections too, as a KNN alias.
    let mut topk = SearchQuery::with_data(VectorData::multi(multi(1)), 5);
    topk.search_mode = Some(SearchMode::TopK(5));
    assert_eq!(engine.search("m", &topk).unwrap().len(), 5);
}
