use crate::error::VectorSearchError;
use crate::types::*;

#[test]
fn test_hnsw_config_default() {
    let cfg = HnswConfig::default();
    assert_eq!(cfg.m, 16);
    assert_eq!(cfg.ef_construct, 100);
    assert!(cfg.full_scan_threshold.is_none());
}

#[test]
fn test_hnsw_config_new() {
    let cfg = HnswConfig::new(32, 200);
    assert_eq!(cfg.m, 32);
    assert_eq!(cfg.ef_construct, 200);
}

#[test]
fn test_hnsw_config_builder() {
    let cfg = HnswConfig::new(16, 100)
        .with_full_scan_threshold(10000)
        .with_max_indexing_threads(4);
    assert_eq!(cfg.full_scan_threshold, Some(10000));
    assert_eq!(cfg.max_indexing_threads, Some(4));
}

#[test]
fn test_hnsw_config_validate() {
    assert!(HnswConfig::default().validate().is_ok());
    // Boundary: ef_construct == max(2m, 4) is accepted.
    assert!(HnswConfig::new(8, 16).validate().is_ok());
    assert!(HnswConfig::new(2, 4).validate().is_ok());
    assert!(HnswConfig::new(1, 4).validate().is_ok());

    let err = HnswConfig::new(16, 20).validate().unwrap_err();
    assert!(matches!(err, VectorSearchError::InvalidConfig(_)));
    assert!(HnswConfig::new(2, 3).validate().is_err());
}

#[test]
fn test_quantization_config_scalar() {
    let cfg = QuantizationConfig::scalar(0.99);
    match cfg.quant_type {
        QuantizationType::Scalar { .. } => {}
        _ => panic!("expected Scalar"),
    }
}

#[test]
fn test_quantization_config_product() {
    let cfg = QuantizationConfig::product(CompressionRatio::X8);
    match cfg.quant_type {
        QuantizationType::Product { compression, .. } => {
            assert!(matches!(compression, CompressionRatio::X8));
        }
        _ => panic!("expected Product"),
    }
}

#[test]
fn test_quantization_config_binary() {
    let cfg = QuantizationConfig::binary();
    match cfg.quant_type {
        QuantizationType::Binary { .. } => {}
        _ => panic!("expected Binary"),
    }
}

#[test]
fn test_collection_config_new() {
    let cfg = CollectionConfig::new(768, DistanceMetric::Cosine);
    assert_eq!(cfg.vector_size, 768);
    assert_eq!(cfg.distance, DistanceMetric::Cosine);
}

#[test]
fn test_collection_config_with_index_type() {
    let cfg = CollectionConfig::new(384, DistanceMetric::Euclid).with_index_type(IndexType::FLAT);
    assert_eq!(cfg.index, IndexConfig::Flat);
    assert_eq!(cfg.index_type(), IndexType::FLAT);
}

#[test]
fn test_collection_config_with_hnsw() {
    let hnsw = HnswConfig::new(32, 200);
    let cfg = CollectionConfig::new(128, DistanceMetric::Dot).with_hnsw(hnsw.clone());
    assert_eq!(cfg.index, IndexConfig::Hnsw(hnsw));
    assert_eq!(cfg.index_type(), IndexType::HNSW);
}

#[test]
fn test_collection_config_tier_switch_resets() {
    let cfg = CollectionConfig::new(128, DistanceMetric::Cosine)
        .with_hnsw(HnswConfig::new(32, 200))
        .with_index_type(IndexType::FLAT);
    assert_eq!(cfg.index, IndexConfig::Flat);
    let cfg = cfg.with_index_type(IndexType::IVF);
    assert_eq!(cfg.index, IndexConfig::Ivf(None));
    let ivf = IvfConfig::default();
    let cfg = cfg.with_ivf(ivf.clone());
    assert_eq!(cfg.index, IndexConfig::Ivf(Some(ivf)));
    let cfg = cfg.with_index_type(IndexType::HNSW);
    assert_eq!(cfg.index, IndexConfig::Hnsw(HnswConfig::default()));
}

#[test]
fn test_collection_config_serde_roundtrip() {
    for cfg in [
        CollectionConfig::new(64, DistanceMetric::Cosine),
        CollectionConfig::new(64, DistanceMetric::Cosine).with_index_type(IndexType::FLAT),
        CollectionConfig::new(64, DistanceMetric::Cosine).with_index_type(IndexType::IVF),
        CollectionConfig::new(64, DistanceMetric::Cosine).with_ivf(IvfConfig::default()),
    ] {
        let json = serde_json::to_string(&cfg).expect("serialize");
        let back: CollectionConfig = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(cfg, back);
    }
}

#[test]
fn test_collection_config_with_quantization() {
    let q = QuantizationConfig::scalar(0.99);
    let cfg = CollectionConfig::new(1536, DistanceMetric::Cosine).with_quantization(q);
    assert!(cfg.quantization_config.is_some());
}

#[test]
fn test_collection_config_default() {
    let cfg = CollectionConfig::default();
    assert_eq!(cfg.vector_size, 1536);
    assert_eq!(cfg.distance, DistanceMetric::Cosine);
}

#[test]
fn test_index_type_default() {
    assert_eq!(IndexType::default(), IndexType::HNSW);
}

#[test]
fn test_distance_metric_default() {
    assert_eq!(DistanceMetric::default(), DistanceMetric::Cosine);
}

#[test]
fn test_scan_limit_config_defaults() {
    let hnsw = HnswConfig::default();
    assert_eq!(hnsw.iterative_max_rounds, None);
    assert_eq!(hnsw.max_scan_tuples, None);
    let ivf = IvfConfig::default();
    assert_eq!(ivf.max_probes, None);
    // Missing fields fall back to engine defaults on deserialization.
    let hnsw: HnswConfig = serde_json::from_str(r#"{"m": 16, "ef_construct": 100}"#).unwrap();
    assert_eq!(hnsw.iterative_max_rounds, None);
    assert_eq!(hnsw.max_scan_tuples, None);
    assert_eq!(hnsw.ef_search, 40);
    let ivf: IvfConfig = serde_json::from_str(
        r#"{
                "min_build_points": 1,
                "sample_limit": 10,
                "kmeans_max_iter": 1,
                "drift_threshold": 0.1,
                "drift_check_interval": 1,
                "default_nprobe": 4,
                "auto_promotion": false
            }"#,
    )
    .unwrap();
    assert_eq!(ivf.max_probes, None);
    assert_eq!(ivf.default_nprobe, 4);
}

#[test]
fn test_hnsw_config_validate_scan_limits() {
    let cfg = HnswConfig::new(16, 100)
        .with_iterative_max_rounds(1)
        .with_max_scan_tuples(1);
    assert!(cfg.validate().is_ok());

    let err = HnswConfig::new(16, 100)
        .with_iterative_max_rounds(0)
        .validate()
        .unwrap_err();
    assert!(matches!(err, VectorSearchError::InvalidConfig(_)));

    let err = HnswConfig::new(16, 100)
        .with_max_scan_tuples(0)
        .validate()
        .unwrap_err();
    assert!(matches!(err, VectorSearchError::InvalidConfig(_)));
}

#[test]
fn test_ivf_config_validate_and_effective_max_probes() {
    assert!(IvfConfig::default().validate().is_ok());
    assert!(IvfConfig::default().with_max_probes(1).validate().is_ok());
    let err = IvfConfig::default()
        .with_max_probes(0)
        .validate()
        .unwrap_err();
    assert!(matches!(err, VectorSearchError::InvalidConfig(_)));

    // The cap never exceeds the list count and never drops below one.
    let with_cap = |max_probes| IvfConfig {
        max_probes,
        ..IvfConfig::default()
    };
    assert_eq!(with_cap(Some(2)).effective_max_probes(8), 2);
    assert_eq!(with_cap(Some(16)).effective_max_probes(8), 8);
    assert_eq!(with_cap(None).effective_max_probes(8), 8);
    assert_eq!(with_cap(None).effective_max_probes(0), 1);
}

#[test]
fn test_vector_size_upper_bound_rejected() {
    let mut cfg = CollectionConfig::new(MAX_VECTOR_SIZE, DistanceMetric::Cosine);
    assert!(cfg.validate_kind().is_ok());
    cfg.vector_size = MAX_VECTOR_SIZE + 1;
    cfg.vectors = std::collections::BTreeMap::from([(
        DEFAULT_VECTOR_NAME.to_string(),
        VectorSpaceConfig::dense(MAX_VECTOR_SIZE + 1, DistanceMetric::Cosine),
    )]);
    assert!(cfg.validate_kind().is_err());
}

#[test]
fn test_scalar_quantile_range_tightened() {
    assert!(QuantizationConfig::scalar(0.5).validate(64).is_ok());
    assert!(QuantizationConfig::scalar(0.99).validate(64).is_ok());
    assert!(QuantizationConfig::scalar(0.49).validate(64).is_err());
    assert!(QuantizationConfig::scalar(0.0).validate(64).is_err());
}

#[test]
fn test_sparse_threshold_and_memory_roundtrip() {
    let space = VectorSpaceConfig::sparse(DistanceMetric::Dot)
        .with_sparse_full_scan_threshold(1000)
        .with_memory(Memory::Cached);
    assert_eq!(space.sparse_full_scan_threshold(), Some(1000));
    assert_eq!(space.memory(), Some(Memory::Cached));
    let json = serde_json::to_string(&space).unwrap();
    let back: VectorSpaceConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(back, space);
    let bad = VectorSpaceConfig::sparse(DistanceMetric::Dot).with_sparse_full_scan_threshold(0);
    let cfg =
        CollectionConfig::with_named(std::collections::BTreeMap::from([("s".to_string(), bad)]));
    assert!(cfg.validate_kind().is_err());
}

#[test]
fn test_binary_quantization_roundtrip() {
    let cfg = QuantizationConfig::binary().with_memory(Memory::Cached);
    assert_eq!(cfg.memory_placement(), Some(Memory::Cached));
    let json = serde_json::to_string(&cfg).unwrap();
    let back: QuantizationConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(back, cfg);
}

#[test]
fn test_memory_populate_on_open() {
    assert!(!Memory::Cold.populate_on_open());
    assert!(Memory::Cached.populate_on_open());
}

#[test]
fn test_storage_config_new_knobs() {
    let config = StorageConfig::default();
    assert_eq!(config.vacuum_min_vectors, None);
    assert_eq!(config.hnsw_repair_tombstone_batch, None);
    assert!(config.validate().is_ok());
    let gated = StorageConfig {
        vacuum_min_vectors: Some(1000),
        hnsw_repair_tombstone_batch: Some(512),
        ..StorageConfig::default()
    };
    assert!(gated.validate().is_ok());
    let bad = StorageConfig {
        vacuum_min_vectors: Some(0),
        ..StorageConfig::default()
    };
    assert!(bad.validate().is_err());
    let bad = StorageConfig {
        hnsw_repair_tombstone_batch: Some(0),
        ..StorageConfig::default()
    };
    assert!(bad.validate().is_err());
}

#[test]
fn test_per_space_tier_params_validated() {
    // Collection-level tier with illegal parameters is rejected.
    let cfg = CollectionConfig::new(8, DistanceMetric::Cosine).with_hnsw(HnswConfig::new(16, 20));
    assert!(cfg.validate_kind().is_err());
    // Per-space override with illegal parameters is rejected on named paths too.
    let space = VectorSpaceConfig::dense(8, DistanceMetric::Cosine)
        .with_index(IndexConfig::Hnsw(HnswConfig::new(16, 20)));
    let cfg =
        CollectionConfig::with_named(std::collections::BTreeMap::from([("d".to_string(), space)]));
    assert!(cfg.validate_kind().is_err());
    // Per-space illegal quantization is rejected against the space dimension.
    let space = VectorSpaceConfig::dense(8, DistanceMetric::Cosine)
        .with_quantization(QuantizationConfig::scalar(0.1));
    let cfg =
        CollectionConfig::with_named(std::collections::BTreeMap::from([("d".to_string(), space)]));
    assert!(cfg.validate_kind().is_err());
    // Legal tiers keep passing on every path.
    let space = VectorSpaceConfig::dense(8, DistanceMetric::Cosine)
        .with_index(IndexConfig::Hnsw(HnswConfig::new(16, 100)))
        .with_quantization(QuantizationConfig::scalar(0.99));
    let cfg =
        CollectionConfig::with_named(std::collections::BTreeMap::from([("d".to_string(), space)]));
    assert!(cfg.validate_kind().is_ok());
}

#[test]
fn test_ivf_lists_zero_rejected() {
    let ivf = IvfConfig {
        lists: Some(0),
        ..IvfConfig::default()
    };
    assert!(ivf.validate().is_err());
    let cfg = CollectionConfig::new(8, DistanceMetric::Cosine).with_ivf(IvfConfig {
        lists: Some(0),
        ..IvfConfig::default()
    });
    assert!(cfg.validate_kind().is_err());
}

#[test]
fn test_tier_update_accepts_dense_index_and_quant_changes() {
    let current = CollectionConfig::new(8, DistanceMetric::Cosine);
    // Flat -> HNSW.
    let new = CollectionConfig::new(8, DistanceMetric::Cosine).with_hnsw(HnswConfig::new(16, 100));
    assert!(new.validate_tier_update(&current).is_ok());
    // Adding quantization.
    let new = CollectionConfig::new(8, DistanceMetric::Cosine)
        .with_quantization(QuantizationConfig::scalar(0.99));
    assert!(new.validate_tier_update(&current).is_ok());
    // Identical declarations are a no-op success.
    assert!(current.validate_tier_update(&current).is_ok());
}

#[test]
fn test_tier_update_rejects_illegal_and_out_of_scope_changes() {
    let current = CollectionConfig::new(8, DistanceMetric::Cosine);
    // Illegal graph parameters share the creation-time entry point.
    let bad = CollectionConfig::new(8, DistanceMetric::Cosine).with_hnsw(HnswConfig::new(16, 20));
    assert!(bad.validate_tier_update(&current).is_err());
    // Illegal quantization parameters.
    let bad = CollectionConfig::new(8, DistanceMetric::Cosine)
        .with_quantization(QuantizationConfig::scalar(0.1));
    assert!(bad.validate_tier_update(&current).is_err());
    // Dimension, distance and quota changes are out of scope.
    let mut bad = current.clone();
    bad.vector_size = 16;
    bad.vectors = std::collections::BTreeMap::from([(
        DEFAULT_VECTOR_NAME.to_string(),
        VectorSpaceConfig::dense(16, DistanceMetric::Cosine),
    )]);
    assert!(bad.validate_tier_update(&current).is_err());
    let mut bad = current.clone();
    bad.distance = DistanceMetric::Dot;
    assert!(bad.validate_tier_update(&current).is_err());
    let mut bad = current.clone();
    bad.max_points = Some(10);
    assert!(bad.validate_tier_update(&current).is_err());
    // Per-space tiers on a single-space collection must stay at the
    // collection level.
    let mut bad = current.clone();
    bad.vectors = std::collections::BTreeMap::from([(
        DEFAULT_VECTOR_NAME.to_string(),
        VectorSpaceConfig::dense(8, DistanceMetric::Cosine)
            .with_index(IndexConfig::Hnsw(HnswConfig::default())),
    )]);
    assert!(bad.validate_tier_update(&current).is_err());
}

#[test]
fn test_tier_update_rejects_sparse_multi_and_named_misuse() {
    // Sparse single-type collections reject any tier change.
    let current = CollectionConfig::with_sparse(DistanceMetric::Dot);
    assert!(current.validate_tier_update(&current).is_ok());
    let mut bad = current.clone();
    bad.index = IndexConfig::Hnsw(HnswConfig::default());
    assert!(bad.validate_tier_update(&current).is_err());
    // Named layouts: dense per-space tiers may change, everything else must
    // stay identical.
    let spaces = || {
        std::collections::BTreeMap::from([
            (
                "d".to_string(),
                VectorSpaceConfig::dense(8, DistanceMetric::Cosine),
            ),
            (
                "s".to_string(),
                VectorSpaceConfig::sparse(DistanceMetric::Dot),
            ),
        ])
    };
    let current = CollectionConfig::with_named(spaces());
    let mut new = CollectionConfig::with_named(spaces());
    if let Some(space) = new.vectors.get_mut("d") {
        *space = VectorSpaceConfig::dense(8, DistanceMetric::Cosine)
            .with_index(IndexConfig::Hnsw(HnswConfig::new(16, 100)))
            .with_quantization(QuantizationConfig::scalar(0.99));
    }
    assert!(new.validate_tier_update(&current).is_ok());
    // Touching the sparse space is misuse.
    let mut bad = CollectionConfig::with_named(spaces());
    if let Some(space) = bad.vectors.get_mut("s") {
        *space = VectorSpaceConfig::sparse(DistanceMetric::Dot).with_sparse_full_scan_threshold(10);
    }
    assert!(bad.validate_tier_update(&current).is_err());
    // Collection-level tiers stay Flat for named layouts.
    let mut bad = new.clone();
    bad.index = IndexConfig::Hnsw(HnswConfig::default());
    assert!(bad.validate_tier_update(&current).is_err());
    // Adding or removing a space is out of scope.
    let mut bad = new.clone();
    bad.vectors.insert(
        "extra".to_string(),
        VectorSpaceConfig::dense(8, DistanceMetric::Cosine),
    );
    assert!(bad.validate_tier_update(&current).is_err());
}

#[test]
fn test_storage_config_memory_and_query_caps_validate() {
    let mut cfg = StorageConfig::default();
    assert!(cfg.memory_budget_bytes.is_none());
    assert!(cfg.max_query_limit.is_none());
    assert!(cfg.max_query_ef_search.is_none());
    assert!(cfg.max_payload_bytes.is_none());
    assert!(cfg.validate().is_ok());

    for bad in [
        StorageConfig {
            memory_budget_bytes: Some(0),
            ..StorageConfig::default()
        },
        StorageConfig {
            max_query_limit: Some(0),
            ..StorageConfig::default()
        },
        StorageConfig {
            max_query_ef_search: Some(0),
            ..StorageConfig::default()
        },
        StorageConfig {
            max_payload_bytes: Some(0),
            ..StorageConfig::default()
        },
    ] {
        assert!(matches!(
            bad.validate(),
            Err(VectorSearchError::InvalidConfig(_))
        ));
    }

    cfg.max_query_limit = Some(10);
    assert!(cfg.validate_query_window(3, 7).is_ok());
    assert!(cfg.validate_query_window(4, 7).is_err());
    cfg.max_query_ef_search = Some(32);
    assert_eq!(cfg.cap_ef_search(64), 32);
    assert_eq!(cfg.cap_ef_search(8), 8);
    // Oversampling and retry doubling are clamped through the same cap.
    assert_eq!(cfg.cap_ef_search(cfg.cap_ef_search(16) * 4), 32);
    assert_eq!(cfg.cap_ef_search(cfg.cap_ef_search(32) * 2), 32);
}

#[test]
fn test_max_points_zero_rejected_by_quota_validation() {
    let mut cfg = CollectionConfig::new(8, DistanceMetric::Cosine);
    cfg.max_points = Some(0);
    assert!(matches!(
        cfg.validate_quota(),
        Err(VectorSearchError::InvalidConfig(_))
    ));
}

#[test]
fn test_memory_default_is_cold() {
    assert_eq!(Memory::default(), Memory::Cold);
    assert!(Memory::Cached.populate_on_open());
    assert!(!Memory::Cold.populate_on_open());
}

#[test]
fn test_memory_pinned_is_cached_compat_alias_and_rejected_for_dense() {
    for raw in ["\"pinned\"", "\"Pinned\""] {
        let memory: Memory = serde_json::from_str(raw).unwrap();
        assert_eq!(memory, Memory::Pinned);
        assert!(memory.populate_on_open());
        assert!(validate_dense_vector_memory(&memory).is_err());
    }
    assert!(validate_dense_vector_memory(&Memory::Cached).is_ok());
    assert!(validate_dense_vector_memory(&Memory::Cold).is_ok());
}
