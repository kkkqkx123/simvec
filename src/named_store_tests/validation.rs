use super::*;

// Store-level validation ------------------------------------------------

#[test]
fn named_store_upsert_record_requires_named_payload() {
    let point = VectorPoint::new("p1", vec![1.0]);
    assert!(crate::named_store::named_upsert_record(&point).is_err());
}

#[test]
fn named_store_full_replacement_drops_postings() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = NamedStore::create(
        dir.path(),
        "c",
        &spaces(),
        None,
        &IndexConfig::Flat,
        &Default::default(),
    )
    .expect("create");
    store
        .upsert_batch(&[point("p1", vec![1.0, 0.0, 0.0, 0.0], vec![(5, 2.0)])])
        .expect("upsert");
    store
        .upsert_batch(&[point("p1", vec![0.0, 1.0, 0.0, 0.0], vec![(6, 1.0)])])
        .expect("upsert");
    let results = store
        .search(&named_query(
            "keywords",
            VectorData::sparse(vec![5], vec![1.0]),
        ))
        .expect("search");
    assert!(results.is_empty());
    let results = store
        .search(&named_query(
            "keywords",
            VectorData::sparse(vec![6], vec![1.0]),
        ))
        .expect("search");
    assert_eq!(results.len(), 1);
}

#[test]
fn named_collection_create_validates_layout_before_opening_storage() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = LocalVectorEngine::open(dir.path()).expect("open");

    let empty = CollectionConfig::with_named(BTreeMap::new());
    assert!(engine.create_collection("empty", &empty).is_err());

    let mut multi = named_config();
    multi.vectors.insert(
        "multi".to_string(),
        crate::types::VectorSpaceConfig::multi(
            4,
            DistanceMetric::Cosine,
            crate::types::MultiConfig::new(2),
        ),
    );
    assert!(engine.create_collection("multi", &multi).is_ok());

    let mut ann = named_config();
    ann.index = crate::types::IndexConfig::Hnsw(Default::default());
    assert!(engine.create_collection("ann", &ann).is_err());

    let mut quantized = named_config();
    quantized.quantization_config = Some(crate::types::QuantizationConfig::binary());
    assert!(engine.create_collection("quantized", &quantized).is_err());
}

#[test]
fn named_collection_accepts_topk_as_knn_alias() {
    // I-3: TopK(n) is now accepted on named collections as `limit = n` with
    // no threshold (a plain KNN alias); only the genuinely dense-only knobs
    // (nprobe, per-query quantization) remain rejected on exact-scan stores.
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = LocalVectorEngine::open(dir.path()).expect("open");
    engine
        .create_collection("named", &named_config())
        .expect("create");
    let query = named_query("text", VectorData::dense(vec![1.0, 0.0, 0.0, 0.0]))
        .with_search_mode(crate::types::SearchMode::TopK(5));
    assert!(engine.search("named", &query).is_ok());

    let mut nprobe = named_query("text", VectorData::dense(vec![1.0, 0.0, 0.0, 0.0]));
    nprobe.nprobe = Some(4);
    assert!(engine.search("named", &nprobe).is_err());
}

#[test]
fn named_coordinated_upsert_is_durable() {
    let dir = tempfile::tempdir().unwrap();
    {
        let engine = LocalVectorEngine::open(dir.path()).unwrap();
        engine.create_collection("named", &named_config()).unwrap();
        engine
            .apply_txn(vec![crate::TxnOp::Upsert {
                collection: "named".to_string(),
                point: point("p1", vec![1.0, 0.0, 0.0, 0.0], vec![(1, 1.0)]),
            }])
            .expect("apply txn");
    }
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    assert_eq!(engine.count("named").unwrap(), 1);
    assert!(engine.get("named", &PointId::from("p1")).unwrap().is_some());
}

#[test]
fn named_patch_preserves_other_spaces() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine.create_collection("named", &named_config()).unwrap();
    engine
        .upsert(
            "named",
            point("p1", vec![1.0, 0.0, 0.0, 0.0], vec![(1, 1.0)]),
        )
        .unwrap();
    engine
        .update_named_vectors(
            "named",
            &PointId::from("p1"),
            BTreeMap::from([(
                "keywords".to_string(),
                VectorData::sparse(vec![2], vec![1.0]),
            )]),
        )
        .expect("patch");
    let point = engine.get("named", &PointId::from("p1")).unwrap().unwrap();
    assert_eq!(point.vectors.len(), 2);
    assert!(point.space("text").is_some());
    let hits = engine
        .search(
            "named",
            &named_query("keywords", VectorData::sparse(vec![1], vec![1.0])),
        )
        .unwrap();
    assert!(hits.is_empty());
}

#[test]
fn named_multi_space_and_multi_target_fusion() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    let mut config = named_config();
    config.vectors.insert(
        "late".to_string(),
        VectorSpaceConfig::multi(2, DistanceMetric::Dot, crate::types::MultiConfig::new(2)),
    );
    engine.create_collection("named", &config).unwrap();
    let point = VectorPoint::with_named("p1", "text", VectorData::dense(vec![1.0, 0.0, 0.0, 0.0]))
        .with_named_vector("keywords", VectorData::sparse(vec![1], vec![1.0]))
        .with_named_vector(
            "late",
            VectorData::multi(vec![vec![1.0, 0.0], vec![0.0, 1.0]]),
        );
    engine.upsert("named", point).unwrap();

    let hits = engine
        .search(
            "named",
            &named_query("late", VectorData::multi(vec![vec![1.0, 0.0]])),
        )
        .unwrap();
    assert_eq!(hits.len(), 1);

    let fused = engine
        .search(
            "named",
            &named_query("text", VectorData::dense(vec![1.0, 0.0, 0.0, 0.0]))
                .with_named_vector("keywords", VectorData::sparse(vec![1], vec![1.0]))
                .with_vector(true),
        )
        .unwrap();
    assert_eq!(fused.len(), 1);
    assert_eq!(fused[0].vectors.len(), 3);
}

#[test]
fn fusion_configs_are_configurable_and_effective() {
    use crate::types::{FusionConfig, SearchResult};

    let a = || {
        vec![
            SearchResult::new("p1", 1.0).with_named_vector("s1", VectorData::dense(vec![1.0])),
            SearchResult::new("p2", 0.5).with_named_vector("s1", VectorData::dense(vec![0.0])),
        ]
    };
    let b = || {
        vec![
            SearchResult::new("p2", 1.0).with_named_vector("s2", VectorData::dense(vec![1.0])),
            SearchResult::new("p1", 0.5).with_named_vector("s2", VectorData::dense(vec![0.0])),
        ]
    };

    // Equal weights: both appear once at the top; union carries both spaces.
    let even = crate::types::query::fuse_rankings(
        vec![a(), b()],
        &FusionConfig::Rrf {
            k: None,
            weights: vec![],
        },
        0,
        10,
    );
    assert_eq!(even.len(), 2);
    assert!(even.iter().all(|r| r.vectors.len() == 2));

    // Weighting a disjoint second list heavily promotes its sole result.
    let only_p2 =
        || vec![SearchResult::new("p2", 1.0).with_named_vector("s2", VectorData::dense(vec![1.0]))];
    let weighted = crate::types::query::fuse_rankings(
        vec![a(), only_p2()],
        &FusionConfig::Rrf {
            k: None,
            weights: vec![1.0, 100.0],
        },
        0,
        10,
    );
    assert_eq!(weighted[0].id, PointId::from("p2"));

    // DBSF is a usable alternative fusion that still returns both points.
    let dbsf = crate::types::query::fuse_rankings(
        vec![a(), b()],
        &FusionConfig::Dbsf { weights: vec![] },
        0,
        10,
    );
    assert_eq!(dbsf.len(), 2);
}

#[test]
fn with_vector_spaces_filters_echoed_spaces() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine.create_collection("named", &named_config()).unwrap();
    engine
        .upsert(
            "named",
            point("p1", vec![1.0, 0.0, 0.0, 0.0], vec![(1, 1.0)]),
        )
        .unwrap();
    let query = named_query("text", VectorData::dense(vec![1.0, 0.0, 0.0, 0.0]))
        .with_vector(true)
        .with_vector_spaces(vec!["keywords".to_string()]);
    let hits = engine.search("named", &query).unwrap();
    assert_eq!(hits.len(), 1);
    assert!(hits[0].vectors.contains_key("keywords"));
    assert!(!hits[0].vectors.contains_key("text"));
}

#[test]
fn invalid_patch_never_reaches_wal_and_reopen_succeeds() {
    let dir = tempfile::tempdir().unwrap();
    {
        let engine = LocalVectorEngine::open(dir.path()).unwrap();
        engine.create_collection("named", &named_config()).unwrap();
        engine
            .upsert(
                "named",
                point("p1", vec![1.0, 0.0, 0.0, 0.0], vec![(1, 1.0)]),
            )
            .unwrap();
        // Patching an unknown space is rejected before the WAL append.
        let bad = BTreeMap::from([(
            "nope".to_string(),
            VectorData::dense(vec![1.0, 0.0, 0.0, 0.0]),
        )]);
        assert!(engine
            .update_named_vectors("named", &PointId::from("p1"), bad)
            .is_err());
    }
    let reopened = LocalVectorEngine::open(dir.path()).unwrap();
    assert_eq!(reopened.count("named").unwrap(), 1);
}

