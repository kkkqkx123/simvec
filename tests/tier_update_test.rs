//! Online graph/quantization tier update: validation, exact-scan transition,
//! rebuild convergence, budget fallback and crash consistency, for
//! single-space and named layouts.

use std::collections::BTreeMap;

use simvec::types::{
    CollectionConfig, DistanceMetric, HnswConfig, IndexConfig, QuantizationConfig,
    SearchQuery, VectorData, VectorPoint, VectorSpaceConfig,
};
use simvec::LocalVectorEngine;

const DIM: usize = 8;

fn unit(i: u64) -> VectorPoint {
    let mut v = vec![0.0f32; DIM];
    v[(i as usize) % DIM] = 1.0;
    for (j, x) in v.iter_mut().enumerate() {
        if j != (i as usize) % DIM {
            *x = ((i as usize * 7 + j * 13) % 100) as f32 * 0.001;
        }
    }
    VectorPoint::new(i, v)
}

fn hnsw(m: usize, ef: usize) -> HnswConfig {
    HnswConfig {
        m,
        ef_construct: ef,
        ef_search: 32,
        ..HnswConfig::default()
    }
}

fn query_vec() -> Vec<f32> {
    unit(3).vector().to_vec()
}

fn top_ids(results: &[simvec::types::SearchResult]) -> Vec<String> {
    results.iter().map(|r| r.id.to_string()).collect()
}

fn named_spaces() -> BTreeMap<String, VectorSpaceConfig> {
    BTreeMap::from([
        (
            "d".to_string(),
            VectorSpaceConfig::dense(DIM, DistanceMetric::Cosine),
        ),
        (
            "s".to_string(),
            VectorSpaceConfig::sparse(DistanceMetric::Dot),
        ),
    ])
}

fn named_point(i: u64) -> VectorPoint {
    VectorPoint::with_named(i, "d", VectorData::dense(unit(i).vector().to_vec()))
        .with_named_vector(
            "s",
            VectorData::sparse(vec![(i % 4) as u32], vec![1.0]),
        )
}

fn named_point_with_multi(i: u64) -> VectorPoint {
    named_point(i).with_named_vector(
        "m",
        VectorData::Multi(simvec::types::MultiVector::new(vec![
            unit(i).vector().to_vec(),
        ])),
    )
}

#[test]
fn dense_rejects_illegal_and_out_of_scope_updates() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine
        .create_collection(
            "c",
            &CollectionConfig::new(DIM, DistanceMetric::Cosine).with_hnsw(hnsw(8, 32)),
        )
        .unwrap();
    engine
        .upsert_batch("c", &(0..20).map(unit).collect::<Vec<_>>())
        .unwrap();
    assert!(engine.build_index("c").unwrap());
    assert!(engine.has_index("c"));
    let baseline = engine
        .search("c", &SearchQuery::new(query_vec(), 5))
        .unwrap();
    assert_eq!(baseline.len(), 5);

    let current = engine.collection_config("c").unwrap().unwrap();
    // Illegal collection-level graph parameters share the creation entry point.
    let mut bad = current.clone();
    bad.index = IndexConfig::Hnsw(HnswConfig::new(16, 20));
    assert!(engine.update_index_and_quantization("c", &bad).is_err());
    // Illegal collection-level quantization parameters.
    let mut bad = current.clone();
    bad.quantization_config = Some(QuantizationConfig::scalar(0.1));
    assert!(engine.update_index_and_quantization("c", &bad).is_err());
    // Dimension, distance and quota changes are out of scope.
    let mut bad = current.clone();
    bad.vector_size = DIM + 1;
    bad.vectors = BTreeMap::from([(
        simvec::types::DEFAULT_VECTOR_NAME.to_string(),
        VectorSpaceConfig::dense(DIM + 1, DistanceMetric::Cosine),
    )]);
    assert!(engine.update_index_and_quantization("c", &bad).is_err());
    let mut bad = current.clone();
    bad.max_points = Some(10);
    assert!(engine.update_index_and_quantization("c", &bad).is_err());
    // Adding a space is out of scope.
    let mut bad = current.clone();
    bad.vectors.insert(
        "extra".to_string(),
        VectorSpaceConfig::dense(DIM, DistanceMetric::Cosine),
    );
    assert!(engine.update_index_and_quantization("c", &bad).is_err());
    // Per-space tiers on a single-space collection must stay at the
    // collection level.
    let mut bad = current.clone();
    bad.vectors = BTreeMap::from([(
        simvec::types::DEFAULT_VECTOR_NAME.to_string(),
        VectorSpaceConfig::dense(DIM, DistanceMetric::Cosine)
            .with_index(IndexConfig::Hnsw(hnsw(8, 32))),
    )]);
    assert!(engine.update_index_and_quantization("c", &bad).is_err());

    // Rejections leave the serving graph untouched.
    assert!(engine.has_index("c"));
    let after = engine
        .search("c", &SearchQuery::new(query_vec(), 5))
        .unwrap();
    assert_eq!(top_ids(&after), top_ids(&baseline));
}

#[test]
fn dense_flat_to_hnsw_is_exact_then_rebuilt() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine
        .create_collection("c", &CollectionConfig::new(DIM, DistanceMetric::Cosine))
        .unwrap();
    engine
        .upsert_batch("c", &(0..60).map(unit).collect::<Vec<_>>())
        .unwrap();
    let baseline = engine
        .search("c", &SearchQuery::new(query_vec(), 5))
        .unwrap();
    assert_eq!(baseline.len(), 5);

    let mut new = engine.collection_config("c").unwrap().unwrap();
    new.index = IndexConfig::Hnsw(hnsw(8, 32));
    engine.update_index_and_quantization("c", &new).unwrap();

    // The new declaration is visible while no graph is published yet.
    let published = engine.collection_config("c").unwrap().unwrap();
    assert!(matches!(published.index, IndexConfig::Hnsw(_)));
    assert!(!engine.has_index("c"));
    // Before the rebuild every query is an exact scan.
    let during = engine
        .search("c", &SearchQuery::new(query_vec(), 5))
        .unwrap();
    assert_eq!(top_ids(&during), top_ids(&baseline));

    assert!(engine.build_index("c").unwrap());
    assert!(engine.has_index("c"));
    let rebuilt = engine
        .search("c", &SearchQuery::new(query_vec(), 5))
        .unwrap();
    assert_eq!(top_ids(&rebuilt), top_ids(&baseline));
    for (got, want) in rebuilt.iter().zip(baseline.iter()) {
        assert!((got.score - want.score).abs() < 1e-4);
    }
    // Scores still come from the authoritative columns.
    let info = engine.collection_info("c").unwrap();
    assert!(matches!(info.config.index, IndexConfig::Hnsw(_)));
}

#[test]
fn dense_hnsw_to_flat_and_quant_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine
        .create_collection(
            "c",
            &CollectionConfig::new(DIM, DistanceMetric::Cosine).with_hnsw(hnsw(8, 32)),
        )
        .unwrap();
    engine
        .upsert_batch("c", &(0..40).map(unit).collect::<Vec<_>>())
        .unwrap();
    assert!(engine.build_index("c").unwrap());
    let baseline = engine
        .search("c", &SearchQuery::new(query_vec(), 5))
        .unwrap();

    // Dropping the tier returns to exact scan with identical results.
    let mut new = engine.collection_config("c").unwrap().unwrap();
    new.index = IndexConfig::Flat;
    engine.update_index_and_quantization("c", &new).unwrap();
    assert!(!engine.has_index("c"));
    let flat = engine
        .search("c", &SearchQuery::new(query_vec(), 5))
        .unwrap();
    assert_eq!(top_ids(&flat), top_ids(&baseline));

    // Adding quantization on Flat trains codes without publishing a graph.
    let mut new = engine.collection_config("c").unwrap().unwrap();
    new.quantization_config = Some(QuantizationConfig::scalar(0.99));
    engine.update_index_and_quantization("c", &new).unwrap();
    engine.build_index("c").unwrap();
    assert!(engine.has_quantization("c"));
    assert!(!engine.has_index("c"));
    let quantized = engine
        .search("c", &SearchQuery::new(query_vec(), 5))
        .unwrap();
    assert_eq!(top_ids(&quantized), top_ids(&baseline));
}

#[test]
fn dense_noop_update_keeps_serving_graph() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine
        .create_collection(
            "c",
            &CollectionConfig::new(DIM, DistanceMetric::Cosine).with_hnsw(hnsw(8, 32)),
        )
        .unwrap();
    engine
        .upsert_batch("c", &(0..20).map(unit).collect::<Vec<_>>())
        .unwrap();
    assert!(engine.build_index("c").unwrap());
    let current = engine.collection_config("c").unwrap().unwrap();
    engine
        .update_index_and_quantization("c", &current)
        .unwrap();
    assert!(engine.has_index("c"));
}

#[test]
fn dense_budget_overrun_update_stays_exact() {
    let dir = tempfile::tempdir().unwrap();
    let storage = simvec::types::StorageConfig {
        build_memory_budget_bytes: Some(1),
        ..Default::default()
    };
    let engine = LocalVectorEngine::open_with_storage(dir.path(), storage).unwrap();
    engine
        .create_collection("c", &CollectionConfig::new(DIM, DistanceMetric::Cosine))
        .unwrap();
    engine
        .upsert_batch("c", &(0..20).map(unit).collect::<Vec<_>>())
        .unwrap();
    let baseline = engine
        .search("c", &SearchQuery::new(query_vec(), 5))
        .unwrap();

    let mut new = engine.collection_config("c").unwrap().unwrap();
    new.index = IndexConfig::Hnsw(hnsw(8, 32));
    engine.update_index_and_quantization("c", &new).unwrap();
    // Over budget: no graph is built, exact scan keeps serving.
    assert!(!engine.build_index("c").unwrap());
    assert!(!engine.has_index("c"));
    let served = engine
        .search("c", &SearchQuery::new(query_vec(), 5))
        .unwrap();
    assert_eq!(top_ids(&served), top_ids(&baseline));
    // The new declaration is visible while the status still reports exact scan.
    let info = engine.collection_info("c").unwrap();
    assert!(matches!(info.config.index, IndexConfig::Hnsw(_)));
    let status = engine.maintenance_status("c").unwrap();
    assert!(status.healthy);
    assert!(status.error.is_none());
}

#[test]
fn dense_update_crash_never_pairs_new_decl_with_old_graph() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("vec");
    {
        let engine = LocalVectorEngine::open(&root).unwrap();
        engine
            .create_collection(
                "c",
                &CollectionConfig::new(DIM, DistanceMetric::Cosine).with_hnsw(hnsw(8, 32)),
            )
            .unwrap();
        engine
            .upsert_batch("c", &(0..30).map(unit).collect::<Vec<_>>())
            .unwrap();
        assert!(engine.build_index("c").unwrap());
        assert!(engine.has_index("c"));
        // Retune the graph without rebuilding, then drop before any build.
        let mut new = engine.collection_config("c").unwrap().unwrap();
        new.index = IndexConfig::Hnsw(hnsw(16, 64));
        engine.update_index_and_quantization("c", &new).unwrap();
        assert!(!engine.has_index("c"));
    }
    // Reopening serves the new declaration with no stale graph: either the old
    // declaration with a rebuilt graph or the new one with exact scan.
    {
        let engine = LocalVectorEngine::open(&root).unwrap();
        let published = engine.collection_config("c").unwrap().unwrap();
        assert!(matches!(published.index, IndexConfig::Hnsw(_)));
        assert!(!engine.has_index("c"));
        let results = engine
            .search("c", &SearchQuery::new(query_vec(), 5))
            .unwrap();
        assert_eq!(results.len(), 5);
        assert!(engine.build_index("c").unwrap());
        assert!(engine.has_index("c"));
    }
}

#[test]
fn named_dense_tier_update_rebuilds_through_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine
        .create_collection("c", &CollectionConfig::with_named(named_spaces()))
        .unwrap();
    engine
        .upsert_batch("c", &(0..40).map(named_point).collect::<Vec<_>>())
        .unwrap();
    let query = SearchQuery::with_named("d", VectorData::dense(query_vec()), 5);
    let baseline = engine.search("c", &query).unwrap();
    assert_eq!(baseline.len(), 5);

    let mut new = engine.collection_config("c").unwrap().unwrap();
    new.vectors.get_mut("d").map(|space| {
        *space = VectorSpaceConfig::dense(DIM, DistanceMetric::Cosine)
            .with_index(IndexConfig::Hnsw(hnsw(8, 32)))
            .with_quantization(QuantizationConfig::scalar(0.99));
    });
    engine.update_index_and_quantization("c", &new).unwrap();

    // New per-space declaration, no trained graph yet, exact fallback.
    let published = engine.collection_config("c").unwrap().unwrap();
    assert!(matches!(
        published.vectors["d"].index(),
        Some(IndexConfig::Hnsw(_))
    ));
    assert!(published.vectors["d"].quantization().is_some());
    let during = engine.search("c", &query).unwrap();
    assert_eq!(top_ids(&during), top_ids(&baseline));

    // The existing checkpoint path rebuilds the space from its column.
    let named = engine.named_store("c").unwrap().unwrap();
    named.checkpoint().unwrap();
    let status = engine.maintenance_status("c").unwrap();
    assert!(status.by_space["d"].ann_trained);
    assert_eq!(status.by_space["d"].quantization, "ready");
    let rebuilt = engine.search("c", &query).unwrap();
    assert_eq!(top_ids(&rebuilt), top_ids(&baseline));
}

#[test]
fn named_rejects_sparse_multi_and_scope_misuse() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    let mut spaces = named_spaces();
    spaces.insert(
        "m".to_string(),
        VectorSpaceConfig::multi(
            DIM,
            DistanceMetric::Cosine,
            simvec::types::MultiConfig::new(4),
        ),
    );
    engine
        .create_collection("c", &CollectionConfig::with_named(spaces))
        .unwrap();
    engine
        .upsert_batch("c", &(0..10).map(named_point_with_multi).collect::<Vec<_>>())
        .unwrap();
    let current = engine.collection_config("c").unwrap().unwrap();

    // Touching the sparse threshold is misuse.
    let mut bad = current.clone();
    bad.vectors.get_mut("s").map(|space| {
        *space = VectorSpaceConfig::sparse(DistanceMetric::Dot)
            .with_sparse_full_scan_threshold(10);
    });
    assert!(engine.update_index_and_quantization("c", &bad).is_err());
    // Sparse spaces cannot gain a graph or quantization.
    let mut bad = current.clone();
    bad.vectors.get_mut("m").map(|space| {
        *space = VectorSpaceConfig::multi(
            DIM,
            DistanceMetric::Cosine,
            simvec::types::MultiConfig::new(4),
        )
        .with_quantization(QuantizationConfig::scalar(0.99));
    });
    assert!(engine.update_index_and_quantization("c", &bad).is_err());
    // The collection tier stays Flat for named layouts.
    let mut bad = current.clone();
    bad.index = IndexConfig::Hnsw(hnsw(8, 32));
    assert!(engine.update_index_and_quantization("c", &bad).is_err());
    // Adding a space is out of scope.
    let mut bad = current.clone();
    bad.vectors.insert(
        "extra".to_string(),
        VectorSpaceConfig::dense(DIM, DistanceMetric::Cosine),
    );
    assert!(engine.update_index_and_quantization("c", &bad).is_err());
    // An identical config is a no-op success.
    engine
        .update_index_and_quantization("c", &current)
        .unwrap();
}

#[test]
fn named_update_crash_serves_new_decl_without_old_graph() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("vec");
    let baseline: Vec<String>;
    {
        let engine = LocalVectorEngine::open(&root).unwrap();
        engine
            .create_collection("c", &CollectionConfig::with_named(named_spaces()))
            .unwrap();
        engine
            .upsert_batch("c", &(0..20).map(named_point).collect::<Vec<_>>())
            .unwrap();
        let query = SearchQuery::with_named("d", VectorData::dense(query_vec()), 5);
        baseline = top_ids(&engine.search("c", &query).unwrap());
        let mut new = engine.collection_config("c").unwrap().unwrap();
        new.vectors.get_mut("d").map(|space| {
            *space = VectorSpaceConfig::dense(DIM, DistanceMetric::Cosine)
                .with_index(IndexConfig::Hnsw(hnsw(8, 32)));
        });
        engine.update_index_and_quantization("c", &new).unwrap();
    }
    // Reopening serves the new declaration in both interleavings: either the
    // update's manifest with no derived files (exact scan) or a post-update
    // checkpoint that already rebuilt the graphs for the new declaration.
    // A new declaration paired with a stale graph cannot occur because the
    // update discards the derived files before publishing.
    {
        let engine = LocalVectorEngine::open(&root).unwrap();
        let published = engine.collection_config("c").unwrap().unwrap();
        assert!(matches!(
            published.vectors["d"].index(),
            Some(IndexConfig::Hnsw(_))
        ));
        assert!(engine.maintenance_status("c").unwrap().healthy);
        let query = SearchQuery::with_named("d", VectorData::dense(query_vec()), 5);
        let results = engine.search("c", &query).unwrap();
        assert_eq!(top_ids(&results), baseline);
    }
}

#[test]
fn kind_update_accepts_noop_and_rejects_tiers() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine
        .create_collection(
            "s",
            &CollectionConfig::with_sparse(DistanceMetric::Dot),
        )
        .unwrap();
    let current = engine.collection_config("s").unwrap().unwrap();
    engine
        .update_index_and_quantization("s", &current)
        .unwrap();
    let mut bad = current.clone();
    bad.index = IndexConfig::Hnsw(hnsw(8, 32));
    assert!(engine.update_index_and_quantization("s", &bad).is_err());
}

#[test]
fn dense_flat_to_ivf_is_exact_then_rebuilt() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine
        .create_collection("c", &CollectionConfig::new(DIM, DistanceMetric::Cosine))
        .unwrap();
    engine
        .upsert_batch("c", &(0..40).map(unit).collect::<Vec<_>>())
        .unwrap();
    let baseline = engine
        .search("c", &SearchQuery::new(query_vec(), 5))
        .unwrap();
    let mut ivf = simvec::types::IvfConfig::default();
    ivf.min_build_points = 1;
    let mut new = engine.collection_config("c").unwrap().unwrap();
    new.index = IndexConfig::Ivf(Some(ivf));
    engine.update_index_and_quantization("c", &new).unwrap();
    let published = engine.collection_config("c").unwrap().unwrap();
    assert!(matches!(published.index, IndexConfig::Ivf(_)));
    assert!(!engine.has_index("c"));
    let during = engine
        .search("c", &SearchQuery::new(query_vec(), 5))
        .unwrap();
    assert_eq!(top_ids(&during), top_ids(&baseline));
    assert!(engine.build_index("c").unwrap());
    assert!(engine.has_index("c"));
    let rebuilt = engine
        .search("c", &SearchQuery::new(query_vec(), 5))
        .unwrap();
    assert_eq!(top_ids(&rebuilt), top_ids(&baseline));
    for (got, want) in rebuilt.iter().zip(baseline.iter()) {
        assert!((got.score - want.score).abs() < 1e-4);
    }
}

#[test]
fn dense_product_and_binary_quant_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine
        .create_collection("c", &CollectionConfig::new(DIM, DistanceMetric::Cosine))
        .unwrap();
    engine
        .upsert_batch("c", &(0..40).map(unit).collect::<Vec<_>>())
        .unwrap();
    let baseline = engine
        .search("c", &SearchQuery::new(query_vec(), 5))
        .unwrap();
    let mut new = engine.collection_config("c").unwrap().unwrap();
    new.quantization_config = Some(QuantizationConfig::product(
        simvec::types::CompressionRatio::X8,
    ));
    engine.update_index_and_quantization("c", &new).unwrap();
    engine.build_index("c").unwrap();
    assert!(engine.has_quantization("c"));
    let served = engine
        .search("c", &SearchQuery::new(query_vec(), 5))
        .unwrap();
    assert_eq!(top_ids(&served), top_ids(&baseline));
    let mut new = engine.collection_config("c").unwrap().unwrap();
    new.quantization_config = Some(QuantizationConfig::binary());
    engine.update_index_and_quantization("c", &new).unwrap();
    engine.build_index("c").unwrap();
    assert!(engine.has_quantization("c"));
    let served = engine
        .search("c", &SearchQuery::new(query_vec(), 5))
        .unwrap();
    assert_eq!(top_ids(&served), top_ids(&baseline));
}

#[test]
fn multi_kind_update_accepts_noop_and_rejects_tiers() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine
        .create_collection(
            "m",
            &CollectionConfig::with_multi(
                DIM,
                DistanceMetric::Cosine,
                simvec::types::MultiConfig::new(4),
            ),
        )
        .unwrap();
    let current = engine.collection_config("m").unwrap().unwrap();
    engine
        .update_index_and_quantization("m", &current)
        .unwrap();
    let mut bad = current.clone();
    bad.index = IndexConfig::Hnsw(hnsw(8, 32));
    assert!(engine.update_index_and_quantization("m", &bad).is_err());
    let mut bad = current.clone();
    bad.quantization_config = Some(QuantizationConfig::scalar(0.99));
    assert!(engine.update_index_and_quantization("m", &bad).is_err());
}

#[test]
fn named_per_space_ivf_update_rebuilds_through_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine
        .create_collection("c", &CollectionConfig::with_named(named_spaces()))
        .unwrap();
    engine
        .upsert_batch("c", &(0..40).map(named_point).collect::<Vec<_>>())
        .unwrap();
    let query = SearchQuery::with_named("d", VectorData::dense(query_vec()), 5);
    let baseline = engine.search("c", &query).unwrap();
    let mut ivf = simvec::types::IvfConfig::default();
    ivf.min_build_points = 1;
    let mut new = engine.collection_config("c").unwrap().unwrap();
    if let Some(space) = new.vectors.get_mut("d") {
        *space = VectorSpaceConfig::dense(DIM, DistanceMetric::Cosine)
            .with_index(IndexConfig::Ivf(Some(ivf)));
    }
    engine.update_index_and_quantization("c", &new).unwrap();
    let published = engine.collection_config("c").unwrap().unwrap();
    assert!(matches!(
        published.vectors["d"].index(),
        Some(IndexConfig::Ivf(_))
    ));
    let during = engine.search("c", &query).unwrap();
    assert_eq!(top_ids(&during), top_ids(&baseline));
    let named = engine.named_store("c").unwrap().unwrap();
    named.checkpoint().unwrap();
    let rebuilt = engine.search("c", &query).unwrap();
    assert_eq!(top_ids(&rebuilt), top_ids(&baseline));
}
