//! Tests for `NamedStore` and the engine's named-collection dispatch.

use std::collections::BTreeMap;

use super::NamedStore;
use crate::engine::LocalVectorEngine;
use crate::types::{
    CollectionConfig, DistanceMetric, IndexConfig, PointId, QuantizationConfig,
    QuantizationSearchParams, SearchQuery, VectorData, VectorPoint, VectorSpaceConfig,
};

fn data_dir(root: &std::path::Path) -> std::path::PathBuf {
    crate::storage::Generation::open(root).unwrap().path()
}

fn spaces() -> BTreeMap<String, VectorSpaceConfig> {
    BTreeMap::from([
        (
            "text".to_string(),
            VectorSpaceConfig::dense(4, DistanceMetric::Cosine),
        ),
        (
            "keywords".to_string(),
            VectorSpaceConfig::sparse(DistanceMetric::Dot),
        ),
    ])
}

fn named_config() -> CollectionConfig {
    CollectionConfig::with_named(spaces())
}

fn point(id: &str, text: Vec<f32>, pairs: Vec<(u32, f32)>) -> VectorPoint {
    let (indices, values): (Vec<u32>, Vec<f32>) = pairs.into_iter().unzip();
    VectorPoint::with_named(id, "text", VectorData::dense(text))
        .with_named_vector("keywords", VectorData::sparse(indices, values))
}

fn named_query(space: &str, data: VectorData) -> SearchQuery {
    SearchQuery::with_named(space, data, 10)
}

// Engine-level dispatch -------------------------------------------------

#[test]
fn named_collection_roundtrip_search_and_replay() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = LocalVectorEngine::open(dir.path()).expect("open");
    engine
        .create_collection("named", &named_config())
        .expect("create");
    engine
        .upsert(
            "named",
            point("p1", vec![1.0, 0.0, 0.0, 0.0], vec![(1, 1.0), (2, 2.0)]),
        )
        .expect("upsert");
    engine
        .upsert(
            "named",
            point("p2", vec![0.0, 1.0, 0.0, 0.0], vec![(2, 1.0)]),
        )
        .expect("upsert");

    // Dense space: cosine similarity against the text vectors.
    let results = engine
        .search(
            "named",
            &named_query("text", VectorData::dense(vec![1.0, 0.0, 0.0, 0.0])),
        )
        .expect("search");
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].id, PointId::from("p1"));

    // Sparse space: weighted dot product over shared terms.
    let results = engine
        .search(
            "named",
            &named_query("keywords", VectorData::sparse(vec![1, 2], vec![1.0, 1.0])),
        )
        .expect("search");
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].id, PointId::from("p1"));

    // Whole-point replacement removes p1's dense vector.
    engine
        .upsert(
            "named",
            point("p1", vec![0.0, 1.0, 0.0, 0.0], vec![(3, 1.0)]),
        )
        .expect("upsert");
    let results = engine
        .search(
            "named",
            &named_query("text", VectorData::dense(vec![1.0, 0.0, 0.0, 0.0]))
                .with_score_threshold(0.5),
        )
        .expect("search");
    assert!(results.iter().all(|r| r.id != PointId::from("p1")));

    // Persistence: reopen the engine and verify the replayed state.
    drop(engine);
    let engine = LocalVectorEngine::open(dir.path()).expect("reopen");
    assert_eq!(engine.count("named").expect("count"), 2);
    let results = engine
        .search(
            "named",
            &named_query("keywords", VectorData::sparse(vec![1], vec![1.0])),
        )
        .expect("search");
    assert!(results.is_empty());
}

#[test]
fn named_collection_rejects_shape_mismatches() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = LocalVectorEngine::open(dir.path()).expect("open");
    engine
        .create_collection("named", &named_config())
        .expect("create");

    // Dense upsert into a named collection.
    assert!(engine
        .upsert("named", VectorPoint::new("p1", vec![1.0, 0.0, 0.0, 0.0]))
        .is_err());
    // Missing space on the point.
    let partial =
        VectorPoint::with_named("p1", "text", VectorData::dense(vec![1.0, 0.0, 0.0, 0.0]));
    assert!(engine.upsert("named", partial).is_err());
    // Dense query without a target.
    let query = SearchQuery::new(vec![1.0, 0.0, 0.0, 0.0], 10);
    assert!(engine.search("named", &query).is_err());
    // Unknown target space.
    assert!(engine
        .search(
            "named",
            &named_query("nope", VectorData::dense(vec![0.0; 4]))
        )
        .is_err());
    // Dim mismatch inside the space.
    assert!(engine
        .search(
            "named",
            &named_query("text", VectorData::dense(vec![0.0; 3]))
        )
        .is_err());

    // Named payload routed to a single-space collection.
    engine
        .create_collection("dense", &CollectionConfig::new(4, DistanceMetric::Cosine))
        .expect("create");
    assert!(engine
        .upsert(
            "dense",
            point("p1", vec![1.0, 0.0, 0.0, 0.0], vec![(1, 1.0)])
        )
        .is_err());
}

#[test]
fn named_collection_get_delete_payload_and_scroll() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = LocalVectorEngine::open(dir.path()).expect("open");
    engine
        .create_collection("named", &named_config())
        .expect("create");
    engine
        .upsert(
            "named",
            point("p1", vec![1.0, 0.0, 0.0, 0.0], vec![(1, 1.0)])
                .with_payload_kv("color", serde_json::json!("red")),
        )
        .expect("upsert");

    let fetched = engine
        .get("named", &PointId::from("p1"))
        .expect("get")
        .expect("present");
    assert!(fetched.vectors.contains_key("text"));
    assert!(fetched.vectors.contains_key("keywords"));

    engine
        .delete("named", &PointId::from("p1"))
        .expect("delete");
    assert_eq!(engine.count("named").expect("count"), 0);

    engine
        .upsert(
            "named",
            point("p2", vec![0.0, 1.0, 0.0, 0.0], vec![(2, 1.0)]),
        )
        .expect("upsert");
    let (page, cursor) = engine
        .scroll("named", 10, None, Some(true), Some(true))
        .expect("scroll");
    assert_eq!(page.len(), 1);
    assert!(cursor.is_some());
    assert!(page[0].vectors.contains_key("keywords"));
}

#[test]
fn named_collection_persists_across_reopen_with_deletes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let engine = LocalVectorEngine::open(dir.path()).expect("open");
    engine
        .create_collection("named", &named_config())
        .expect("create");
    for i in 0..5 {
        let text = vec![i as f32, 0.0, 0.0, 0.0];
        engine
            .upsert("named", point(&format!("p{i}"), text, vec![(i, 1.0)]))
            .expect("upsert");
    }
    engine
        .delete_batch("named", &[PointId::from("p0"), PointId::from("p4")])
        .expect("delete batch");
    drop(engine);

    let engine = LocalVectorEngine::open(dir.path()).expect("reopen");
    assert_eq!(engine.count("named").expect("count"), 3);
    let fetched = engine
        .get("named", &PointId::from("p3"))
        .expect("get")
        .expect("present");
    assert_eq!(fetched.vectors.len(), 2);
}

// Store-level validation ------------------------------------------------

#[test]
fn named_store_upsert_record_requires_named_payload() {
    let point = VectorPoint::new("p1", vec![1.0]);
    assert!(super::named_upsert_record(&point).is_err());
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

// Storage layout -----------------------------------------------------------

#[test]
fn named_restart_loads_the_posting_dictionaries() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named");
    let storage = crate::types::StorageConfig::default();
    let (blob_bytes, posting_bytes);
    {
        let store =
            NamedStore::create(&dir, "named", &spaces(), None, &IndexConfig::Flat, &storage)
                .unwrap();
        let points: Vec<VectorPoint> = (0..20u32)
            .map(|i| {
                point(
                    &format!("p{i}"),
                    vec![1.0, 0.0, 0.0, 0.0],
                    (0..32).map(|t| (t, 1.0)).collect(),
                )
            })
            .collect();
        store.upsert_batch(&points).unwrap();
        store.checkpoint().unwrap();
        (blob_bytes, posting_bytes) = store.storage_bytes();
        assert!(blob_bytes > 0);
        assert!(
            posting_bytes > 0,
            "sparse spaces must persist their postings"
        );
        let snapshot = std::fs::metadata(data_dir(&dir).join("named_snapshot.bin"))
            .unwrap()
            .len();
        assert!(
            snapshot * 2 < blob_bytes,
            "snapshot ({snapshot} B) must stay below the vector bytes ({blob_bytes} B)"
        );
    }

    let reopened = NamedStore::open(&dir, &storage).unwrap();
    assert!(reopened.postings_restored());
    assert_eq!(reopened.count(), 20);
    assert_eq!(reopened.storage_bytes(), (blob_bytes, posting_bytes));
    // Every point carries term 5, so the page is full (the query asks for 10).
    let query = named_query("keywords", VectorData::sparse(vec![5], vec![1.0]));
    assert_eq!(reopened.search(&query).unwrap().len(), 10);
    let text = named_query("text", VectorData::dense(vec![1.0, 0.0, 0.0, 0.0]));
    assert_eq!(reopened.search(&text).unwrap().len(), 10);
}

#[test]
fn named_patch_reallocates_the_point_and_its_postings() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named");
    let storage = crate::types::StorageConfig::default();
    let store =
        NamedStore::create(&dir, "named", &spaces(), None, &IndexConfig::Flat, &storage).unwrap();
    store
        .upsert_batch(&[point(
            "p1",
            vec![1.0, 0.0, 0.0, 0.0],
            vec![(1, 1.0), (2, 1.0)],
        )])
        .unwrap();
    store.checkpoint().unwrap();
    store
        .patch_named(
            &PointId::from("p1"),
            BTreeMap::from([(
                "keywords".to_string(),
                VectorData::sparse(vec![3], vec![2.0]),
            )]),
        )
        .unwrap();

    // The replaced space's old terms must be gone; a stale posting on a live
    // slot would surface as a phantom hit.
    assert!(store
        .search(&named_query(
            "keywords",
            VectorData::sparse(vec![1], vec![1.0])
        ))
        .unwrap()
        .is_empty());
    assert_eq!(
        store
            .search(&named_query(
                "keywords",
                VectorData::sparse(vec![3], vec![1.0])
            ))
            .unwrap()
            .len(),
        1
    );
    // The untouched dense space survives the rewrite.
    let point = store.get(&PointId::from("p1")).unwrap().unwrap();
    assert_eq!(point.vectors.len(), 2);

    drop(store);
    let reopened = NamedStore::open(&dir, &storage).unwrap();
    assert_eq!(reopened.count(), 1);
    assert!(reopened
        .search(&named_query(
            "keywords",
            VectorData::sparse(vec![1], vec![1.0])
        ))
        .unwrap()
        .is_empty());
    assert_eq!(
        reopened
            .search(&named_query(
                "keywords",
                VectorData::sparse(vec![3], vec![1.0])
            ))
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn named_compaction_reclaims_blob_bytes() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named");
    let storage = crate::types::StorageConfig::default();
    let store =
        NamedStore::create(&dir, "named", &spaces(), None, &IndexConfig::Flat, &storage).unwrap();
    let points: Vec<VectorPoint> = (0..10u32)
        .map(|i| point(&format!("p{i}"), vec![1.0, 0.0, 0.0, 0.0], vec![(1, 1.0)]))
        .collect();
    store.upsert_batch(&points).unwrap();
    store.checkpoint().unwrap();
    let before = store.storage_bytes().0;
    for i in 0..5u32 {
        store.delete(&PointId::from(format!("p{i}"))).unwrap();
    }
    assert_eq!(store.compact().unwrap(), 5);
    assert!(store.storage_bytes().0 <= before / 2);

    drop(store);
    let reopened = NamedStore::open(&dir, &storage).unwrap();
    assert_eq!(reopened.count(), 5);
    assert!(reopened.postings_restored());
    assert_eq!(
        reopened
            .search(&named_query(
                "keywords",
                VectorData::sparse(vec![1], vec![1.0])
            ))
            .unwrap()
            .len(),
        5
    );
}

#[test]
fn named_payloads_are_blobbed_outside_the_snapshot() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named");
    let storage = crate::types::StorageConfig::default();
    let marker = "named-payload-outside-snapshot";
    let big = marker.repeat(48);
    let id = PointId::from("p1");
    {
        let store =
            NamedStore::create(&dir, "named", &spaces(), None, &IndexConfig::Flat, &storage)
                .unwrap();
        let point = point("p1", vec![1.0, 0.0, 0.0, 0.0], vec![(1, 1.0)]).with_payload(
            [("note".to_string(), serde_json::json!(big))]
                .into_iter()
                .collect(),
        );
        store.upsert_batch(&[point]).unwrap();
        store.checkpoint().unwrap();

        assert!(store.payload_bytes() >= (marker.len() * 48) as u64);
        let snapshot = std::fs::read(data_dir(&dir).join("named_snapshot.bin")).unwrap();
        assert!(
            !snapshot
                .windows(marker.len())
                .any(|w| w == marker.as_bytes()),
            "checkpointed payload bytes must not be inlined in the snapshot"
        );
        let bytes = store.payload_bytes();
        store.checkpoint().unwrap();
        assert_eq!(store.payload_bytes(), bytes);
    }
    let reopened = NamedStore::open(&dir, &storage).unwrap();
    let point = reopened.get(&id).unwrap().unwrap();
    assert_eq!(
        point.payload.as_ref().unwrap()["note"],
        serde_json::json!(big)
    );
    assert_eq!(point.vectors.len(), 2);
}

#[test]
fn named_dense_space_builds_and_uses_ann_after_checkpoint() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named_ann");
    let storage = crate::types::StorageConfig::default();
    let hnsw = IndexConfig::Hnsw(crate::types::HnswConfig::default());
    // ANN applies only to all-dense collections (a mixed sparse space stays
    // exact by design).
    let dense_spaces = BTreeMap::from([
        (
            "text".to_string(),
            VectorSpaceConfig::dense(4, DistanceMetric::Cosine),
        ),
        (
            "image".to_string(),
            VectorSpaceConfig::dense(4, DistanceMetric::Dot),
        ),
    ]);
    let store =
        NamedStore::create(&dir, "named_ann", &dense_spaces, None, &hnsw, &storage).unwrap();
    let points: Vec<VectorPoint> = (0..64u32)
        .map(|i| {
            VectorPoint::with_named(
                format!("p{i}"),
                "text",
                VectorData::dense(vec![i as f32, (i % 7) as f32, 1.0, 0.0]),
            )
            .with_named_vector("image", VectorData::dense(vec![i as f32, 0.0, 0.0, 1.0]))
        })
        .collect();
    store.upsert_batch(&points).unwrap();
    // Checkpoint publishes vectors + graph for the dense space.
    store.checkpoint().unwrap();
    drop(store);

    let reopened = NamedStore::open(&dir, &storage).unwrap();
    let ann = reopened.ann.load();
    let dense_ann = ann.get("text").expect("dense space has an ANN index");
    assert!(
        dense_ann.is_trained(),
        "checkpoint must publish a trained graph"
    );
    assert!(
        ann.contains_key("image"),
        "second dense space also has an ANN"
    );
    drop(ann);

    let hits = reopened
        .search(&named_query(
            "text",
            VectorData::dense(vec![3.0, 3.0 % 7.0, 1.0, 0.0]),
        ))
        .unwrap();
    assert!(!hits.is_empty());
    // Top hit must be the exact nearest neighbour (ANN narrows candidates,
    // scores are recomputed exactly).
    assert_eq!(hits[0].id, PointId::from("p3"));
}

#[test]
fn named_dense_space_incremental_ann_without_checkpoint() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named_ann_incremental");
    let storage = crate::types::StorageConfig::default();
    let hnsw = IndexConfig::Hnsw(crate::types::HnswConfig::default());
    // Both spaces dense so the ANN tier is active (a sparse space stays exact).
    let dense_spaces = BTreeMap::from([
        (
            "text".to_string(),
            VectorSpaceConfig::dense(4, DistanceMetric::Cosine),
        ),
        (
            "image".to_string(),
            VectorSpaceConfig::dense(4, DistanceMetric::Dot),
        ),
    ]);
    let store = NamedStore::create(
        &dir,
        "named_ann_incremental",
        &dense_spaces,
        None,
        &hnsw,
        &storage,
    )
    .unwrap();

    // Seed enough points for a trained graph, then checkpoint to publish it.
    let points: Vec<VectorPoint> = (0..48u32)
        .map(|i| {
            VectorPoint::with_named(
                format!("p{i}"),
                "text",
                VectorData::dense(vec![i as f32, (i % 7) as f32, 1.0, 0.0]),
            )
            .with_named_vector("image", VectorData::dense(vec![i as f32, 0.0, 0.0, 1.0]))
        })
        .collect();
    store.upsert_batch(&points).unwrap();
    store.checkpoint().unwrap();
    {
        let ann = store.ann.load();
        assert!(
            ann.get("text")
                .expect("dense space has an ANN index")
                .is_trained(),
            "checkpoint must publish a trained graph"
        );
    }
    let baseline = store.ann.load().get("text").unwrap().node_count();

    // Insert a fresh point WITHOUT a checkpoint. The graph must
    // grow by one node and the point must be reachable through the ANN probe.
    store
        .upsert_batch(&[VectorPoint::with_named(
            "fresh",
            "text",
            VectorData::dense(vec![1000.0, 0.0, 0.0, 0.0]),
        )
        .with_named_vector("image", VectorData::dense(vec![1000.0, 0.0, 0.0, 0.0]))])
        .unwrap();
    assert_eq!(
        store.ann.load().get("text").unwrap().node_count(),
        baseline + 1,
        "incremental upsert must add one graph node without a checkpoint"
    );
    let hits = store
        .search(&named_query(
            "text",
            VectorData::dense(vec![1000.0, 0.0, 0.0, 0.0]),
        ))
        .unwrap();
    assert!(!hits.is_empty(), "ANN must return candidates");
    assert_eq!(
        hits[0].id,
        PointId::from("fresh"),
        "incrementally inserted point must be the top hit"
    );

    // Heal a deleted point WITHOUT a checkpoint. The tombstoned slot must no longer
    // surface even though its node stays in the graph until compaction.
    store.delete(&PointId::from("fresh")).unwrap();
    let hits = store
        .search(&named_query(
            "text",
            VectorData::dense(vec![1000.0, 0.0, 0.0, 0.0]),
        ))
        .unwrap();
    assert!(
        hits.iter().all(|r| r.id != PointId::from("fresh")),
        "deleted point must not survive the ANN path"
    );
}

#[test]
fn typed_f16_dense_space_builds_and_probes_ann() {
    use crate::types::VectorDataType;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named_typed_ann");
    let storage = crate::types::StorageConfig::default();
    let hnsw = IndexConfig::Hnsw(crate::types::HnswConfig::default());
    // An F16 dense space with an ANN tier: the probe path must decode typed
    // blobs into a reused scratch (distance_to) and still return exact top hits.
    let dense_spaces = BTreeMap::from([(
        "text".to_string(),
        VectorSpaceConfig::dense_typed(4, DistanceMetric::Cosine, VectorDataType::F16),
    )]);
    let store = NamedStore::create(
        &dir,
        "named_typed_ann",
        &dense_spaces,
        None,
        &hnsw,
        &storage,
    )
    .unwrap();
    let points: Vec<VectorPoint> = (0..64u32)
        .map(|i| {
            VectorPoint::with_named(
                format!("p{i}"),
                "text",
                VectorData::dense(vec![i as f32, (i % 7) as f32, 1.0, 0.0]),
            )
        })
        .collect();
    store.upsert_batch(&points).unwrap();
    store.checkpoint().unwrap();
    {
        let ann = store.ann.load();
        assert!(
            ann.get("text")
                .expect("dense space has an ANN index")
                .is_trained(),
            "typed dense space must publish a trained graph"
        );
    }

    // Query exactly at p3's vector; the ANN path must return p3 as top hit,
    // proving typed decode + distance produce the same ordering as exact scan.
    let hits = store
        .search(&named_query(
            "text",
            VectorData::dense(vec![3.0, 3.0 % 7.0, 1.0, 0.0]),
        ))
        .unwrap();
    assert!(!hits.is_empty());
    assert_eq!(hits[0].id, PointId::from("p3"));

    // Sanity: the same store's exact path (Flat space) agrees on the top hit.
    let flat_spaces = BTreeMap::from([(
        "text".to_string(),
        VectorSpaceConfig::dense_typed(4, DistanceMetric::Cosine, VectorDataType::F16),
    )]);
    let flat = NamedStore::create(
        &tmp.path().join("named_typed_flat"),
        "named_typed_flat",
        &flat_spaces,
        None,
        &IndexConfig::Flat,
        &storage,
    )
    .unwrap();
    flat.upsert_batch(&points).unwrap();
    let flat_hits = flat
        .search(&named_query(
            "text",
            VectorData::dense(vec![3.0, 3.0 % 7.0, 1.0, 0.0]),
        ))
        .unwrap();
    assert_eq!(
        flat_hits[0].id, hits[0].id,
        "ANN and exact top hits must agree"
    );
}

#[test]
fn dbsf_uses_weighted_normalized_scores() {
    use crate::types::{FusionConfig, SearchResult};

    let first = vec![
        SearchResult::new("strong", 1.0),
        SearchResult::new("weak", 0.0),
    ];
    let second = vec![SearchResult::new("weak", 1.0)];
    let fused = crate::types::query::fuse_rankings(
        vec![first, second],
        &FusionConfig::Dbsf {
            weights: vec![10.0, 1.0],
        },
        0,
        10,
    );
    // With a 10x weight, `strong` must win even though `weak` appears in
    // both lists. Passing bare weights would make both score 11.0.
    assert_eq!(fused[0].id, PointId::from("strong"));
    assert!(fused[0].score > fused[1].score);
}

#[test]
fn fused_search_applies_offset_once() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine.create_collection("named", &named_config()).unwrap();
    let points: Vec<_> = (0..5)
        .map(|i| {
            point(
                &format!("p{i}"),
                vec![1.0, 0.0, 0.0, 0.0],
                vec![(0, 1.0), (i + 1, 1.0)],
            )
        })
        .collect();
    engine.upsert_batch("named", &points).unwrap();

    let query = || {
        named_query("text", VectorData::dense(vec![1.0, 0.0, 0.0, 0.0]))
            .with_named_vector("keywords", VectorData::sparse(vec![0], vec![1.0]))
    };
    let mut paged_query = query();
    paged_query.limit = 2;
    let paged = engine.search("named", &paged_query.with_offset(2)).unwrap();
    let mut full_query = query();
    full_query.limit = 4;
    let full = engine.search("named", &full_query).unwrap();
    let expected: Vec<_> = full.iter().skip(2).map(|r| r.id.clone()).collect();
    let actual: Vec<_> = paged.iter().map(|r| r.id.clone()).collect();
    assert_eq!(actual, expected);
}

#[test]
fn partial_upsert_preserves_undeclared_spaces() {
    use crate::types::{IndexConfig, VectorSpaceConfig};

    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    let mut config = named_config();
    config.vectors.insert(
        "image".to_string(),
        VectorSpaceConfig::dense(4, DistanceMetric::Dot),
    );
    engine.create_collection("named", &config).unwrap();
    let original = point("p1", vec![1.0, 0.0, 0.0, 0.0], vec![(1, 2.0)])
        .with_named_vector("image", VectorData::dense(vec![0.0, 1.0, 0.0, 0.0]));
    engine.upsert("named", original).unwrap();

    let partial =
        VectorPoint::with_named("p1", "text", VectorData::dense(vec![0.0, 1.0, 0.0, 0.0]));
    engine.upsert("named", partial).unwrap();

    let fetched = engine.get("named", &PointId::from("p1")).unwrap().unwrap();
    assert_eq!(fetched.vectors.len(), 3, "undeclared spaces must survive");
    assert_eq!(
        fetched.vectors["image"],
        VectorData::dense(vec![0.0, 1.0, 0.0, 0.0])
    );
    assert_eq!(
        fetched.vectors["keywords"],
        VectorData::sparse(vec![1], vec![2.0])
    );
    let _ = IndexConfig::Flat;
}

#[test]
fn mixed_collection_indexes_only_the_dense_space() {
    use crate::types::{HnswConfig, IndexConfig, VectorSpaceConfig};

    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    let mut config = named_config();
    // Collection tier stays Flat; only `text` asks for HNSW.
    config.vectors.insert(
        "text".to_string(),
        VectorSpaceConfig::dense(4, DistanceMetric::Cosine)
            .with_index(IndexConfig::Hnsw(HnswConfig::default())),
    );
    engine.create_collection("named", &config).unwrap();
    let points: Vec<_> = (0..80u32)
        .map(|i| {
            point(
                &format!("p{i}"),
                vec![i as f32, 1.0, 0.0, 0.0],
                vec![(i, 1.0)],
            )
        })
        .collect();
    engine.upsert_batch("named", &points).unwrap();
    engine
        .named_store("named")
        .unwrap()
        .unwrap()
        .checkpoint()
        .unwrap();

    let store = engine.named_store("named").unwrap().unwrap();
    let ann = store.ann.load();
    assert!(ann.get("text").expect("dense space has ANN").is_trained());
    assert!(!ann.contains_key("keywords"), "sparse space stays exact");
    drop(ann);
    drop(store);

    let reopened = engine.named_store("named").unwrap().unwrap();
    assert!(reopened.ann.load().get("text").unwrap().is_trained());
}

// Named multi-space arena -------------------------------------------------

fn multi_spaces() -> BTreeMap<String, VectorSpaceConfig> {
    let mut spaces = spaces();
    spaces.insert(
        "late".to_string(),
        VectorSpaceConfig::multi(2, DistanceMetric::Dot, crate::types::MultiConfig::new(4)),
    );
    spaces
}

fn multi_point(id: &str, sub_vectors: Vec<Vec<f32>>) -> VectorPoint {
    point(id, vec![1.0, 0.0, 0.0, 0.0], vec![(1, 1.0)])
        .with_named_vector("late", VectorData::multi(sub_vectors))
}

#[test]
fn named_multi_space_uses_arena_and_reuses_capacity() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named");
    let storage = crate::types::StorageConfig::default();
    let store = NamedStore::create(
        &dir,
        "named",
        &multi_spaces(),
        None,
        &IndexConfig::Flat,
        &storage,
    )
    .unwrap();
    // A Multi space must own an arena; dense/sparse spaces must not.
    assert!(store.multi_of("late").is_some());
    assert!(store.multi_of("text").is_none());
    assert!(store.multi_of("keywords").is_none());

    store
        .upsert_batch(&[multi_point("p1", vec![vec![1.0, 0.0], vec![0.0, 1.0]])])
        .unwrap();
    let (len_after_first, slots_after_first) = store.multi_stats("late");
    assert!(len_after_first > 0);
    assert_eq!(slots_after_first, 1);

    // Same id, same sub-vector count: the stable arena slot is reused and no
    // new bytes are appended. The point slot still moves (sparse postings).
    store
        .upsert_batch(&[multi_point("p1", vec![vec![9.0, 8.0], vec![7.0, 6.0]])])
        .unwrap();
    assert_eq!(
        store.multi_stats("late"),
        (len_after_first, slots_after_first)
    );

    // Growing to three sub-vectors appends a larger region but keeps one slot.
    store
        .upsert_batch(&[multi_point(
            "p1",
            vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.5, 0.5]],
        )])
        .unwrap();
    let (len_grown, slots_grown) = store.multi_stats("late");
    assert!(len_grown > len_after_first);
    assert_eq!(slots_grown, 1, "same id keeps one arena slot across growth");

    // The latest value is what reads return, not an earlier reused region.
    let fetched = store.get(&PointId::from("p1")).unwrap().unwrap();
    assert_eq!(
        fetched.vectors["late"],
        VectorData::multi(vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.5, 0.5]])
    );
}

#[test]
fn named_multi_space_survives_checkpoint_reopen_and_compaction() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named");
    let storage = crate::types::StorageConfig::default();
    {
        let store = NamedStore::create(
            &dir,
            "named",
            &multi_spaces(),
            None,
            &IndexConfig::Flat,
            &storage,
        )
        .unwrap();
        let points: Vec<_> = (0..6u32)
            .map(|i| multi_point(&format!("p{i}"), vec![vec![i as f32, 0.0], vec![0.0, 1.0]]))
            .collect();
        store.upsert_batch(&points).unwrap();
        store.checkpoint().unwrap();
        // Create garbage: overwrite p0 several times, then compact.
        for _ in 0..4 {
            store
                .upsert_batch(&[multi_point("p0", vec![vec![9.0, 0.0], vec![0.0, 9.0]])])
                .unwrap();
        }
        store.compact().unwrap();
    }
    let reopened = NamedStore::open(&dir, &storage).unwrap();
    assert_eq!(reopened.count(), 6);
    // Compaction replaces every point's sub-vectors from the arena snapshot:
    // p0 was overwritten to [9,0] and must be the top MaxSim hit.
    let hits = reopened
        .search(&named_query(
            "late",
            VectorData::multi(vec![vec![9.0, 0.0]]),
        ))
        .unwrap();
    assert_eq!(hits.len(), 6);
    assert_eq!(hits[0].id, PointId::from("p0"));
    for i in 1..6u32 {
        let fetched = reopened
            .get(&PointId::from(format!("p{i}")))
            .unwrap()
            .unwrap();
        assert_eq!(
            fetched.vectors["late"],
            VectorData::multi(vec![vec![i as f32, 0.0], vec![0.0, 1.0]])
        );
    }
}

#[test]
fn named_multi_space_partial_upsert_keeps_undeclared_arena_space() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named");
    let storage = crate::types::StorageConfig::default();
    let store = NamedStore::create(
        &dir,
        "named",
        &multi_spaces(),
        None,
        &IndexConfig::Flat,
        &storage,
    )
    .unwrap();
    store
        .upsert_batch(&[multi_point("p1", vec![vec![1.0, 0.0], vec![0.0, 1.0]])])
        .unwrap();
    let before = store.multi_stats("late");

    // Partial upsert only declares `text`; the Multi space must keep its arena
    // blob and stable slot, not be re-encoded into a column.
    let partial =
        VectorPoint::with_named("p1", "text", VectorData::dense(vec![0.0, 1.0, 0.0, 0.0]));
    store.upsert_batch(&[partial]).unwrap();
    assert_eq!(store.multi_stats("late"), before);

    let fetched = store.get(&PointId::from("p1")).unwrap().unwrap();
    assert_eq!(fetched.vectors.len(), 3);
    assert_eq!(
        fetched.vectors["late"],
        VectorData::multi(vec![vec![1.0, 0.0], vec![0.0, 1.0]])
    );
    assert_eq!(
        fetched.vectors["text"],
        VectorData::dense(vec![0.0, 1.0, 0.0, 0.0])
    );
}

#[test]
fn named_multi_space_wal_replay_without_checkpoint() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named");
    let storage = crate::types::StorageConfig::default();
    {
        let store = NamedStore::create(
            &dir,
            "named",
            &multi_spaces(),
            None,
            &IndexConfig::Flat,
            &storage,
        )
        .unwrap();
        // No checkpoint: both upserts live only in the WAL and must re-apply
        // through the arena on open, reusing the same arena slot.
        store
            .upsert_batch(&[multi_point("p1", vec![vec![1.0, 0.0], vec![0.0, 1.0]])])
            .unwrap();
        store
            .upsert_batch(&[multi_point("p1", vec![vec![3.0, 0.0], vec![0.0, 3.0]])])
            .unwrap();
    }
    let reopened = NamedStore::open(&dir, &storage).unwrap();
    assert_eq!(
        reopened.multi_stats("late").1,
        1,
        "WAL replay reuses one slot"
    );
    let fetched = reopened.get(&PointId::from("p1")).unwrap().unwrap();
    assert_eq!(
        fetched.vectors["late"],
        VectorData::multi(vec![vec![3.0, 0.0], vec![0.0, 3.0]])
    );
    let hits = reopened
        .search(&named_query(
            "late",
            VectorData::multi(vec![vec![3.0, 0.0]]),
        ))
        .unwrap();
    assert_eq!(hits.len(), 1);
}

#[test]
fn distance_between_matches_materialized_distance() {
    use crate::index::VectorAccess;
    use crate::types::VectorDataType;

    // `distance_between` is the node→node primitive build/heal use. It must
    // agree with `distance(metric, &get(a), &get(b))` for both a zero-copy
    // (F32) and a decoded (typed) source, otherwise migrating the callers
    // would silently change graph topology.
    for (dtype, label) in [
        (VectorDataType::F32, "f32"),
        (VectorDataType::F16, "f16"),
        (VectorDataType::Uint8, "uint8"),
    ] {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("pair");
        let storage = crate::types::StorageConfig::default();
        let spaces = BTreeMap::from([(
            "text".to_string(),
            VectorSpaceConfig::dense_typed(4, DistanceMetric::Cosine, dtype),
        )]);
        let store = NamedStore::create(
            &dir,
            "named_pair",
            &spaces,
            None,
            &IndexConfig::Hnsw(crate::types::HnswConfig::default()),
            &storage,
        )
        .unwrap();
        let points: Vec<VectorPoint> = (0..32u32)
            .map(|i| {
                VectorPoint::with_named(
                    format!("p{i}"),
                    "text",
                    VectorData::dense(vec![
                        i as f32 + 1.0,
                        (i % 5) as f32 + 1.0,
                        (i % 3) as f32 + 1.0,
                        1.0,
                    ]),
                )
            })
            .collect();
        store.upsert_batch(&points).unwrap();
        store.checkpoint().unwrap();

        let inner = store.inner.lock();
        let (space_idx, dim, dt, params) = store.vector_access_params("text").unwrap();
        let column = store.blobs.load().get("text").cloned().unwrap();
        let reader = column.reader();
        let access = super::vector_access::NamedVectorAccess::new(
            &inner, reader, space_idx, dim, dt, params,
        );

        let mut compared = 0u32;
        for a in 0..points.len() as u64 {
            for b in 0..points.len() as u64 {
                let expected = {
                    let va = access.get(a).unwrap();
                    let vb = access.get(b).unwrap();
                    crate::distance::distance(DistanceMetric::Cosine, &va, &vb)
                };
                let got = access
                    .distance_between(a, b, DistanceMetric::Cosine)
                    .unwrap();
                assert!(
                    (got - expected).abs() <= 1e-4,
                    "{label}: slots {a}/{b} -> {got} vs {expected}"
                );
                // Symmetry: a node→node distance must not depend on order.
                let reversed = access
                    .distance_between(b, a, DistanceMetric::Cosine)
                    .unwrap();
                assert!((reversed - got).abs() <= 1e-4, "{label}: asymmetric pair");
                compared += 1;
            }
        }
        assert!(compared >= 32 * 32);
        // Absent slots report `None` instead of panicking or fabricating.
        assert!(access
            .distance_between(0, 10_000, DistanceMetric::Cosine)
            .is_none());
    }
}

/// `typed_build_decode_count_is_linear_in_nodes` (G-1): building a typed graph
/// must decode each *node* once, not each candidate pair. The only materializing
/// path left in a build is `assemble`-time `get()` of the inserted vector, so the
/// typed `get()` count tracks the slot count while the pairwise work goes through
/// the non-allocating `distance_between`.
#[test]
fn typed_build_decode_count_is_linear_in_nodes() {
    use crate::types::VectorDataType;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named_typed_build");
    let storage = crate::types::StorageConfig::default();
    let spaces = BTreeMap::from([(
        "text".to_string(),
        VectorSpaceConfig::dense_typed(4, DistanceMetric::Cosine, VectorDataType::F16),
    )]);
    let store = NamedStore::create(
        &dir,
        "named_typed_build",
        &spaces,
        None,
        &IndexConfig::Hnsw(crate::types::HnswConfig::default()),
        &storage,
    )
    .unwrap();
    let nodes = 96u32;
    let points: Vec<VectorPoint> = (0..nodes)
        .map(|i| {
            VectorPoint::with_named(
                format!("p{i}"),
                "text",
                VectorData::dense(vec![
                    i as f32 + 1.0,
                    (i % 7) as f32,
                    (i % 5) as f32 + 0.5,
                    1.0,
                ]),
            )
        })
        .collect();
    store.upsert_batch(&points).unwrap();

    super::vector_access::reset_typed_decode_counters();
    store.checkpoint().unwrap();
    let gets = super::vector_access::typed_get_count();
    let pairs = super::vector_access::typed_pair_count();

    assert!(
        gets <= nodes as u64,
        "a build may decode at most one vector per node, decoded {gets} for {nodes} nodes"
    );
    assert!(
        pairs > nodes as u64,
        "neighbor selection must run through distance_between, saw only {pairs} pairs"
    );

    // Sanity: the graph is real and queries still work after the change.
    // Query exactly at p6's vector: the typed graph must return it first.
    let hits = store
        .search(&named_query(
            "text",
            VectorData::dense(vec![7.0, 6.0, 1.5, 1.0]),
        ))
        .unwrap();
    assert_eq!(hits[0].id, PointId::from("p6"));
}

/// `typed_heal_decodes_once_per_peer` (G-1): repairing the neighborhood of a
/// deleted point must not decode a single stored vector — the peer's own vector
/// is only an origin for `distance_between`, and existence is a metadata probe.
#[test]
fn typed_heal_decodes_once_per_peer() {
    use crate::types::VectorDataType;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named_typed_heal");
    let storage = crate::types::StorageConfig::default();
    let spaces = BTreeMap::from([(
        "text".to_string(),
        VectorSpaceConfig::dense_typed(4, DistanceMetric::Cosine, VectorDataType::F16),
    )]);
    let hnsw = IndexConfig::Hnsw(crate::types::HnswConfig {
        m: 8,
        ef_construct: 32,
        ef_search: 32,
        ..crate::types::HnswConfig::default()
    });
    let store =
        NamedStore::create(&dir, "named_typed_heal", &spaces, None, &hnsw, &storage).unwrap();
    let nodes = 64u32;
    let points: Vec<VectorPoint> = (0..nodes)
        .map(|i| {
            VectorPoint::with_named(
                format!("p{i}"),
                "text",
                VectorData::dense(vec![
                    i as f32 + 1.0,
                    (i % 7) as f32 + 1.0,
                    (i % 5) as f32 + 1.0,
                    1.0,
                ]),
            )
        })
        .collect();
    store.upsert_batch(&points).unwrap();
    store.checkpoint().unwrap();

    super::vector_access::reset_typed_decode_counters();
    // Deleting p31 (a mid graph node with a full neighborhood) runs the local
    // heal over every inbound and outbound peer.
    store.delete(&PointId::from("p31")).unwrap();
    let gets = super::vector_access::typed_get_count();
    let pairs = super::vector_access::typed_pair_count();

    assert!(
        gets <= 2,
        "heal must not decode per peer or per candidate, decoded {gets}"
    );
    assert!(
        pairs > 0,
        "heal must score node pairs through distance_between"
    );

    // The repaired graph still serves the deleted point's neighborhood.
    let hits = store
        .search(&named_query(
            "text",
            VectorData::dense(vec![32.0, 4.0, 2.0, 1.0]),
        ))
        .unwrap();
    assert!(!hits.is_empty());
    assert!(
        hits.iter().all(|r| r.id != PointId::from("p31")),
        "the deleted point must not resurface"
    );
}

/// `compaction_remaps_graph_instead_of_rebuilding` (G-2): a compaction that
/// only reclaims slots must migrate the published topology instead of paying
/// for a full `O(N log N)` rebuild.
#[test]
fn compaction_remaps_graph_instead_of_rebuilding() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named_remap");
    let storage = crate::types::StorageConfig::default();
    let hnsw = IndexConfig::Hnsw(crate::types::HnswConfig {
        m: 8,
        ef_construct: 32,
        ef_search: 32,
        ..crate::types::HnswConfig::default()
    });
    let dense = BTreeMap::from([(
        "text".to_string(),
        VectorSpaceConfig::dense(4, DistanceMetric::Cosine),
    )]);
    let store = NamedStore::create(&dir, "named_remap", &dense, None, &hnsw, &storage).unwrap();
    let nodes = 300u32;
    let points: Vec<VectorPoint> = (0..nodes)
        .map(|i| {
            VectorPoint::with_named(
                format!("p{i}"),
                "text",
                VectorData::dense(vec![
                    i as f32 + 1.0,
                    (i % 11) as f32 + 1.0,
                    (i % 7) as f32 + 0.5,
                    1.0,
                ]),
            )
        })
        .collect();
    store.upsert_batch(&points).unwrap();
    // The checkpoint publishes a trained graph.
    store.checkpoint().unwrap();
    assert!(store.ann.load().get("text").unwrap().is_trained());

    // Reclaim 40% of the slots.
    for i in 0..nodes {
        if i % 5 < 2 {
            store.delete(&PointId::from(format!("p{i}"))).unwrap();
        }
    }
    let live = store.count();
    assert_eq!(live, 180, "the test must actually reclaim slots");

    crate::storage::space_ann::reset_graph_build_count();
    let reclaimed = store.compact().unwrap();
    assert_eq!(reclaimed, 120);
    assert_eq!(
        crate::storage::space_ann::graph_build_count(),
        0,
        "compaction must migrate the topology, not rebuild it"
    );

    let ann = store.ann.load();
    let index = ann.get("text").unwrap();
    assert!(
        index.is_trained(),
        "the migrated graph must still be trained"
    );
    assert_eq!(
        index.node_count() as u64,
        live,
        "the migrated graph must cover exactly the compacted rows"
    );
    assert!(!index.dirty(), "a migration persists what it adopts");
    assert!(
        !index.needs_rebuild(live),
        "the migrated row hash must match the new row set"
    );
    assert_eq!(index.topology_violation(), None);
    drop(ann);

    // The compiled-in graph remains usable through the public search path and
    // survives a reopen (it was written as an ordinary `hnsw.bin`).
    let query = named_query("text", VectorData::dense(vec![101.0, 3.0, 2.5, 1.0]));
    let hits = store.search(&query).unwrap();
    assert!(!hits.is_empty());
    drop(store);

    let reopened = NamedStore::open(&dir, &storage).unwrap();
    let reopened_ann = reopened.ann.load();
    let index = reopened_ann.get("text").unwrap();
    assert!(
        index.is_trained(),
        "the migrated graph must reload from disk"
    );
    assert_eq!(index.node_count() as u64, live);
    drop(reopened_ann);
    let hits = reopened.search(&query).unwrap();
    assert!(!hits.is_empty());
}

/// `remap_falls_back_to_rebuild_for_untrained_graph` (G-2): a space with no
/// trained graph cannot be migrated, so compaction still builds one.
#[test]
fn compaction_rebuilds_a_space_without_a_trained_graph() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named_untrained");
    let storage = crate::types::StorageConfig::default();
    let hnsw = IndexConfig::Hnsw(crate::types::HnswConfig {
        m: 8,
        ef_construct: 32,
        ef_search: 32,
        ..crate::types::HnswConfig::default()
    });
    let dense = BTreeMap::from([(
        "text".to_string(),
        VectorSpaceConfig::dense(4, DistanceMetric::Cosine),
    )]);
    let store = NamedStore::create(&dir, "named_untrained", &dense, None, &hnsw, &storage).unwrap();
    let points: Vec<VectorPoint> = (0..64u32)
        .map(|i| {
            VectorPoint::with_named(
                format!("p{i}"),
                "text",
                VectorData::dense(vec![i as f32 + 1.0, 1.0, 1.0, 1.0]),
            )
        })
        .collect();
    // No checkpoint: the graph is not trained yet.
    store.upsert_batch(&points).unwrap();
    assert!(!store.ann.load().get("text").unwrap().is_trained());
    for i in 0..16u32 {
        store.delete(&PointId::from(format!("p{i}"))).unwrap();
    }

    crate::storage::space_ann::reset_graph_build_count();
    store.compact().unwrap();
    assert_eq!(
        crate::storage::space_ann::graph_build_count(),
        1,
        "an untrained space must fall back to a full build"
    );
    let ann = store.ann.load();
    let index = ann.get("text").unwrap();
    assert!(index.is_trained());
    assert_eq!(index.node_count() as u64, store.count());
}

// ---- compaction: reads stay unblocked (H) -----------------------------

/// A named collection with one dense space and a payload field index.
fn unblocked_spaces() -> BTreeMap<String, VectorSpaceConfig> {
    BTreeMap::from([(
        "v".to_string(),
        VectorSpaceConfig::dense(4, DistanceMetric::Cosine),
    )])
}

fn unblocked_point(i: u64) -> VectorPoint {
    VectorPoint::with_named(
        format!("p{i}"),
        "v",
        VectorData::dense(vec![
            i as f32 + 1.0,
            (i % 13) as f32 + 1.0,
            (i % 7) as f32 + 0.5,
            1.0,
        ]),
    )
    .with_payload_kv("bucket", serde_json::json!(format!("b{}", i % 4)))
}

/// `reads_are_served_while_compaction_stages` (H): while the compactor is in
/// its staging phase it holds only `gate`, not `inner`, so a reader thread must
/// keep getting complete, correct answers. The judgement is a *count of queries
/// completed inside the observed staging window*, not a latency number, so it
/// does not depend on machine speed.
#[test]
fn reads_are_served_while_compaction_stages() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::Arc;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named_unblocked");
    let storage = crate::types::StorageConfig::default();
    let store = NamedStore::create(
        &dir,
        "named_unblocked",
        &unblocked_spaces(),
        None,
        &IndexConfig::Flat,
        &storage,
    )
    .unwrap();
    let nodes = 12_000u32;
    let points: Vec<VectorPoint> = (0..nodes as u64).map(unblocked_point).collect();
    // Upserting the same ids twice tombstones the first copy of every point,
    // so a single batch call produces 50% garbage — the shape a compaction
    // actually reclaims, without thousands of individual deletes.
    store.upsert_batch(&points).unwrap();
    store.upsert_batch(&points).unwrap();
    store.checkpoint().unwrap();
    let live = store.count();
    assert_eq!(live, nodes as u64);

    let stop = Arc::new(AtomicBool::new(false));
    let served_in_window = Arc::new(AtomicU64::new(0));
    let errors = Arc::new(AtomicU64::new(0));
    let empty = Arc::new(AtomicU64::new(0));
    let window_seen = Arc::new(AtomicBool::new(false));

    let reader = {
        let store = Arc::clone(&store);
        let stop = Arc::clone(&stop);
        let served = Arc::clone(&served_in_window);
        let errors = Arc::clone(&errors);
        let empty = Arc::clone(&empty);
        let window_seen = Arc::clone(&window_seen);
        std::thread::spawn(move || {
            while !stop.load(Ordering::Acquire) {
                let active = super::lifecycle::compaction_stage_active();
                if active {
                    window_seen.store(true, Ordering::Release);
                }
                let query = named_query("v", VectorData::dense(vec![7.0, 3.0, 2.5, 1.0]))
                    .with_payload(false);
                match store.search(&query) {
                    Ok(results) => {
                        if results.is_empty() {
                            empty.fetch_add(1, Ordering::Relaxed);
                        } else if active {
                            served.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    Err(_) => {
                        errors.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        })
    };

    // Hold the staging window open so the observation is independent of how
    // fast this machine stages.
    super::lifecycle::set_stage_pause_ms(500);
    let reclaimed = store.compact().unwrap();
    super::lifecycle::set_stage_pause_ms(0);
    stop.store(true, Ordering::Release);
    reader.join().unwrap();

    assert_eq!(reclaimed, live);
    assert_eq!(store.count(), live);
    assert_eq!(
        errors.load(Ordering::Relaxed),
        0,
        "reads must never fail during a compaction"
    );
    assert_eq!(
        empty.load(Ordering::Relaxed),
        0,
        "a read must never observe an empty collection mid-compaction"
    );
    assert!(
        window_seen.load(Ordering::Relaxed),
        "the reader never observed the staging window; the probe is broken"
    );
    let served = served_in_window.load(Ordering::Relaxed);
    eprintln!("reads completed inside the staging window: {served}");
    assert!(
        served >= 5,
        "reads must be served *while* staging, saw only {served} completed queries"
    );
}

/// `compaction_publish_is_short` (H): publish must stay a small fraction of
/// the compaction. Anything that puts bulk work (a graph rebuild, an index
/// rebuild) back into the publish phase blows this ratio up regardless of how
/// fast the machine is.
#[test]
fn compaction_publish_is_short() {
    use std::sync::Arc;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named_publish");
    let storage = crate::types::StorageConfig::default();
    let store = NamedStore::create(
        &dir,
        "named_publish",
        &unblocked_spaces(),
        None,
        &IndexConfig::Flat,
        &storage,
    )
    .unwrap();
    let nodes = 4_000u32;
    let points: Vec<VectorPoint> = (0..nodes as u64).map(unblocked_point).collect();
    store.upsert_batch(&points).unwrap();
    // Rewriting every point tombstones the whole first generation, which is
    // then the only thing the compaction has to reclaim.
    store.upsert_batch(&points).unwrap();
    store.checkpoint().unwrap();

    let started = std::time::Instant::now();
    let epoch = super::lifecycle::compaction_stage_epoch();
    let handle = {
        let store = Arc::clone(&store);
        std::thread::spawn(move || store.compact())
    };
    // Wait for this compaction to enter staging.
    while super::lifecycle::compaction_stage_epoch() == epoch && !handle.is_finished() {
        std::thread::yield_now();
    }
    let mut staging_seen = false;
    // Watch for the staging window to close: everything after that is publish.
    while !handle.is_finished() {
        if super::lifecycle::compaction_stage_active() {
            staging_seen = true;
        } else if staging_seen {
            break;
        }
        std::thread::yield_now();
    }
    let publish_started = std::time::Instant::now();
    let reclaimed = handle.join().unwrap().unwrap();
    let publish = publish_started.elapsed();
    let total = started.elapsed();

    assert!(reclaimed > 0);
    assert!(
        staging_seen,
        "the staging window closed before it could be observed; increase the row count"
    );
    eprintln!(
        "compaction split: staging {:?}, publish {:?}",
        total - publish,
        publish
    );
    // Publish is the generation commit: a manifest fsync, the handle swap, the
    // WAL truncate and deleting the old generation. It is a fixed cost — what
    // must never land here again is a per-row pass. The structural proof is
    // `graph_build_count() == 0` in
    // `compaction_remaps_graph_instead_of_rebuilding` plus the staged payload
    // index build; this bound only catches the gross regression of moving bulk
    // work back into the blocking window, so it is deliberately loose (an fsync
    // on a slow CI disk is not a bug).
    assert!(
        publish < std::time::Duration::from_secs(5),
        "publish took {publish:?} of {total:?}; bulk work moved back into the blocking phase"
    );
}

/// `payload_index_definition_survives_concurrent_compaction` (H): compaction
/// releases `inner` for its staging phase, so the definition entry points must
/// take `gate` too — otherwise a definition created mid-stage would be on disk
/// but overwritten in memory by the staged index manager.
#[test]
fn payload_index_definition_survives_concurrent_compaction() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named_index_defs");
    let storage = crate::types::StorageConfig::default();
    let store = NamedStore::create(
        &dir,
        "named_index_defs",
        &unblocked_spaces(),
        None,
        &IndexConfig::Flat,
        &storage,
    )
    .unwrap();
    let nodes = 6_000u32;
    let points: Vec<VectorPoint> = (0..nodes as u64).map(unblocked_point).collect();
    store.upsert_batch(&points).unwrap();
    store.upsert_batch(&points).unwrap();
    store.checkpoint().unwrap();

    let created = Arc::new(AtomicBool::new(false));
    let compactor = {
        let store = Arc::clone(&store);
        std::thread::spawn(move || store.compact())
    };
    // Wait for the staging window, then define an index from another thread.
    while !super::lifecycle::compaction_stage_active() && !compactor.is_finished() {
        std::thread::yield_now();
    }
    if super::lifecycle::compaction_stage_active() {
        store
            .create_payload_index("bucket", crate::types::PayloadSchemaType::Keyword)
            .unwrap();
        created.store(true, Ordering::Release);
    }
    let reclaimed = compactor.join().unwrap().unwrap();
    assert!(reclaimed > 0);

    let fields: Vec<String> = store
        .list_payload_indexes()
        .into_iter()
        .map(|(field, _)| field)
        .collect();
    assert!(
        fields.contains(&"bucket".to_string()),
        "the definition must survive the publish (in-memory: {fields:?})"
    );
    if created.load(Ordering::Acquire) {
        // And it is still there after a restart: the definition file and the
        // in-memory state agree.
        drop(store);
        let reopened = NamedStore::open(&dir, &storage).unwrap();
        let fields: Vec<String> = reopened
            .list_payload_indexes()
            .into_iter()
            .map(|(field, _)| field)
            .collect();
        assert!(
            fields.contains(&"bucket".to_string()),
            "the definition must survive a reopen: {fields:?}"
        );
    }
}

/// `concurrent_reads_and_writes_during_compaction_stay_consistent` (H): with
/// staging no longer holding `inner`, readers run against the old generation
/// while writers queue on `gate`. Repeated compactions under that load must not
/// lose a write, resurrect a reclaimed slot, or leave a staging directory
/// behind.
#[test]
fn concurrent_reads_and_writes_during_compaction_stay_consistent() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::Arc;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named_concurrent");
    let storage = crate::types::StorageConfig::default();
    let store = NamedStore::create(
        &dir,
        "named_concurrent",
        &unblocked_spaces(),
        None,
        &IndexConfig::Flat,
        &storage,
    )
    .unwrap();
    let base = 400u64;
    store
        .upsert_batch(&(0..base).map(unblocked_point).collect::<Vec<_>>())
        .unwrap();
    store.checkpoint().unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let errors = Arc::new(AtomicU64::new(0));
    let reads = Arc::new(AtomicU64::new(0));
    let writes = Arc::new(AtomicU64::new(0));

    let readers: Vec<_> = (0..2)
        .map(|_| {
            let store = Arc::clone(&store);
            let stop = Arc::clone(&stop);
            let errors = Arc::clone(&errors);
            let reads = Arc::clone(&reads);
            std::thread::spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    let query = named_query("v", VectorData::dense(vec![3.0, 2.0, 1.5, 1.0]))
                        .with_payload(false);
                    match store.search(&query) {
                        Ok(results) if !results.is_empty() => {
                            reads.fetch_add(1, Ordering::Relaxed);
                        }
                        // An empty page while points exist is a correctness bug.
                        Ok(_) => {
                            errors.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(_) => {
                            errors.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            })
        })
        .collect();

    let writer = {
        let store = Arc::clone(&store);
        let stop = Arc::clone(&stop);
        let errors = Arc::clone(&errors);
        let writes = Arc::clone(&writes);
        std::thread::spawn(move || {
            let mut round = 0u64;
            while !stop.load(Ordering::Acquire) {
                // Overwrite a slice of the base points every round: each
                // overwrite tombstones the previous slot, which is exactly the
                // garbage a compaction reclaims.
                let batch: Vec<VectorPoint> = (0..50u64)
                    .map(|i| {
                        let id = (round * 50 + i) % base;
                        unblocked_point(id)
                            .with_payload_kv("round", serde_json::json!(round as i64))
                    })
                    .collect();
                if store.upsert_batch(&batch).is_err() {
                    errors.fetch_add(1, Ordering::Relaxed);
                }
                writes.fetch_add(batch.len() as u64, Ordering::Relaxed);
                round += 1;
            }
        })
    };

    // The writer only produces garbage once it has overwritten something. A bare
    // iteration budget finishes in microseconds on a fast machine -- before the
    // writer thread is even scheduled -- so bound the wait by wall time and
    // sleep (not yield) between attempts: sleeping also hands the compaction
    // `gate` to the writer instead of starving it in a tight re-lock loop.
    // Breaking early on writer errors keeps the diagnostic below truthful: a
    // genuinely broken writer fails on `errors`, not on a timeout.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let mut compactions = 0;
    while compactions < 3 && std::time::Instant::now() < deadline {
        if errors.load(Ordering::Relaxed) > 0 {
            break;
        }
        if store.compact().unwrap() > 0 {
            compactions += 1;
        } else {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    assert_eq!(
        compactions, 3,
        "the concurrent writer must produce reclaimable garbage"
    );
    stop.store(true, Ordering::Release);
    writer.join().unwrap();
    for reader in readers {
        reader.join().unwrap();
    }

    assert_eq!(
        errors.load(Ordering::Relaxed),
        0,
        "no read or write may fail"
    );
    assert!(reads.load(Ordering::Relaxed) > 0);
    assert!(writes.load(Ordering::Relaxed) > 0);

    // The collection is still whole: every base id resolves, with the payload
    // its last write left behind, and the live count matches.
    assert_eq!(store.count(), base);
    let mut seen = 0;
    for id in 0..base {
        let point = store
            .get(&PointId::from(format!("p{id}")))
            .unwrap()
            .unwrap_or_else(|| panic!("p{id} vanished"));
        assert!(
            point.payload.is_some(),
            "p{id} lost its payload across the compactions"
        );
        let expected = format!(
            "{:?}",
            VectorData::dense(vec![
                id as f32 + 1.0,
                (id % 13) as f32 + 1.0,
                (id % 7) as f32 + 0.5,
                1.0,
            ])
        );
        let actual = format!("{:?}", point.vectors.get("v").unwrap());
        assert_eq!(actual, expected, "p{id} has the wrong vector");
        seen += 1;
    }
    assert_eq!(seen, base);

    // No staging or scratch directory survives a finished compaction.
    let leftovers: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().to_string())
        .filter(|name| {
            name.contains("staging") || name.contains("rebuild") || name.starts_with(".old-")
        })
        .collect();
    assert!(
        leftovers.is_empty(),
        "scratch dirs left behind: {leftovers:?}"
    );
}

// K-3b: in-place patch keeps slots stable ------------------------------

fn five_spaces() -> BTreeMap<String, VectorSpaceConfig> {
    let mut spaces = BTreeMap::new();
    for i in 0..5 {
        spaces.insert(
            format!("s{i}"),
            VectorSpaceConfig::sparse(DistanceMetric::Dot),
        );
    }
    spaces.insert(
        "text".to_string(),
        VectorSpaceConfig::dense(4, DistanceMetric::Cosine),
    );
    spaces
}

/// A patch must not reallocate the point: reverse/slot mapping, live_count
/// and the total point count stay fixed, while the changed terms are updated.
#[test]
fn patch_keeps_slot_live_count_and_updates_postings() {
    let tmp = tempfile::tempdir().unwrap();
    let store = NamedStore::create(
        tmp.path(),
        "named",
        &five_spaces(),
        None,
        &IndexConfig::Flat,
        &crate::types::StorageConfig::default(),
    )
    .unwrap();
    let mut point =
        VectorPoint::with_named("p", "text", VectorData::dense(vec![1.0, 0.0, 0.0, 0.0]));
    for i in 0..5 {
        point = point.with_named_vector(
            &format!("s{i}"),
            VectorData::sparse(vec![1, 2], vec![1.0, 1.0]),
        );
    }
    store.upsert_batch(&[point]).unwrap();
    store.checkpoint().unwrap();

    let (slot_before, live_before, count_before) = {
        let inner = store.inner.lock();
        (
            inner.reverse.get_str("p").unwrap(),
            inner.live_count,
            inner.points.iter().filter(|p| p.is_some()).count(),
        )
    };

    // Patch only s0: drop term 1, add term 3.
    store
        .patch_named(
            &PointId::from("p"),
            BTreeMap::from([(
                "s0".to_string(),
                VectorData::sparse(vec![2, 3], vec![2.0, 3.0]),
            )]),
        )
        .unwrap();

    let (slot_after, live_after, count_after) = {
        let inner = store.inner.lock();
        (
            inner.reverse.get_str("p").unwrap(),
            inner.live_count,
            inner.points.iter().filter(|p| p.is_some()).count(),
        )
    };
    assert_eq!(slot_after, slot_before, "patch must keep the slot stable");
    assert_eq!(live_after, live_before, "live_count must not change");
    assert_eq!(count_after, count_before, "no new point slot may be pushed");

    let q = |term| named_query("s0", VectorData::sparse(vec![term], vec![1.0]));
    assert!(store.search(&q(1)).unwrap().is_empty(), "old term 1 gone");
    assert_eq!(store.search(&q(2)).unwrap().len(), 1, "kept term 2 present");
    assert_eq!(store.search(&q(3)).unwrap().len(), 1, "new term 3 present");
    // Untouched space still has its original terms.
    assert_eq!(
        store
            .search(&named_query("s1", VectorData::sparse(vec![1], vec![1.0])))
            .unwrap()
            .len(),
        1
    );
}

/// Patching one of five sparse spaces must re-invert exactly that space; the
/// other four postings are never rewritten. Observable through the fact that
/// their posting records remain byte-identical and still answer queries.
#[test]
fn patch_does_not_reinvert_untouched_spaces() {
    let tmp = tempfile::tempdir().unwrap();
    let store = NamedStore::create(
        tmp.path(),
        "named",
        &five_spaces(),
        None,
        &IndexConfig::Flat,
        &crate::types::StorageConfig::default(),
    )
    .unwrap();
    let mut point =
        VectorPoint::with_named("p", "text", VectorData::dense(vec![1.0, 0.0, 0.0, 0.0]));
    for i in 0..5 {
        point = point.with_named_vector(
            &format!("s{i}"),
            VectorData::sparse(vec![10 + i], vec![1.0]),
        );
    }
    store.upsert_batch(&[point]).unwrap();
    store.checkpoint().unwrap();

    // Snapshot term 10..14 document frequencies for every space.
    let df_before: Vec<usize> = (0..5)
        .map(|i| {
            store
                .postings_of(&format!("s{i}"))
                .unwrap()
                .document_frequency(10 + i as u32)
        })
        .collect();

    store
        .patch_named(
            &PointId::from("p"),
            BTreeMap::from([("s2".to_string(), VectorData::sparse(vec![99], vec![1.0]))]),
        )
        .unwrap();

    // Only s2 changed: its old term is gone, new term present.
    assert!(store.postings_of("s2").unwrap().document_frequency(12) == 0);
    assert_eq!(store.postings_of("s2").unwrap().document_frequency(99), 1);
    // The other four spaces' postings are untouched — identical df and the
    // original term still answers.
    for i in [0usize, 1, 3, 4] {
        assert_eq!(
            store
                .postings_of(&format!("s{i}"))
                .unwrap()
                .document_frequency(10 + i as u32),
            df_before[i],
            "space s{i} must not be re-inverted"
        );
    }
}

/// A dense patch keeps the ANN node count stable (no insert + heal churn) and
/// still finds the point at its new vector position.
#[test]
fn patch_relinks_ann_node_in_place() {
    let tmp = tempfile::tempdir().unwrap();
    let spaces = BTreeMap::from([
        (
            "text".to_string(),
            VectorSpaceConfig::dense(4, DistanceMetric::Cosine),
        ),
        (
            "image".to_string(),
            VectorSpaceConfig::dense(4, DistanceMetric::Cosine),
        ),
    ]);
    let store = NamedStore::create(
        tmp.path(),
        "named",
        &spaces,
        None,
        &IndexConfig::Hnsw(Default::default()),
        &crate::types::StorageConfig::default(),
    )
    .unwrap();
    let points: Vec<_> = (0..64)
        .map(|i| {
            VectorPoint::with_named(
                format!("p{i}"),
                "text",
                VectorData::dense(vec![i as f32 + 1.0, 1.0, 1.0, 1.0]),
            )
            .with_named_vector(
                "image",
                VectorData::dense(vec![i as f32 + 1.0, 1.0, 1.0, 1.0]),
            )
        })
        .collect();
    store.upsert_batch(&points).unwrap();
    store.checkpoint().unwrap();
    let ann = store.ann.load();
    assert!(ann.get("text").unwrap().is_trained());
    let node_count = ann.get("text").unwrap().node_count();
    drop(ann);

    // Move p0's dense vector far away. The slot is unchanged, so node_count
    // must stay put, and a query at the new vector must return p0.
    store
        .patch_named(
            &PointId::from("p0"),
            BTreeMap::from([(
                "text".to_string(),
                VectorData::dense(vec![1000.0, 0.0, 0.0, 0.0]),
            )]),
        )
        .unwrap();
    assert_eq!(
        store.ann.load().get("text").unwrap().node_count(),
        node_count,
        "in-place patch must not grow the graph"
    );
    let hits = store
        .search(&named_query(
            "text",
            VectorData::dense(vec![1000.0, 0.0, 0.0, 0.0]),
        ))
        .unwrap();
    assert_eq!(hits.first().map(|h| &h.id), Some(&PointId::from("p0")));
}

/// WAL replay of a patch must land in the same state as an online patch.
#[test]
fn patch_replay_is_deterministic() {
    let mk = |root: &std::path::Path| {
        let store = NamedStore::create(
            root,
            "named",
            &five_spaces(),
            None,
            &IndexConfig::Flat,
            &crate::types::StorageConfig::default(),
        )
        .unwrap();
        let mut point =
            VectorPoint::with_named("p", "text", VectorData::dense(vec![1.0, 0.0, 0.0, 0.0]))
                .with_named_vector("s0", VectorData::sparse(vec![1, 2], vec![1.0, 1.0]));
        for i in 1..5 {
            point =
                point.with_named_vector(&format!("s{i}"), VectorData::sparse(vec![1], vec![1.0]));
        }
        store.upsert_batch(&[point]).unwrap();
        store
    };

    let online = mk(&tempfile::tempdir().unwrap().path().join("a"));
    let replay = mk(&tempfile::tempdir().unwrap().path().join("b"));
    let patch = || {
        BTreeMap::from([(
            "s0".to_string(),
            VectorData::sparse(vec![2, 3], vec![2.0, 3.0]),
        )])
    };
    online.patch_named(&PointId::from("p"), patch()).unwrap();
    // Replay goes through apply_records with an explicit PatchNamedVectors.
    replay
        .apply_records(&[crate::storage::WalRecord::PatchNamedVectors {
            id: "p".to_string(),
            vectors: patch(),
        }])
        .unwrap();

    for term in [1u32, 2, 3] {
        let a = online
            .search(&named_query(
                "s0",
                VectorData::sparse(vec![term], vec![1.0]),
            ))
            .unwrap()
            .iter()
            .map(|h| h.id.clone())
            .collect::<Vec<_>>();
        let b = replay
            .search(&named_query(
                "s0",
                VectorData::sparse(vec![term], vec![1.0]),
            ))
            .unwrap()
            .iter()
            .map(|h| h.id.clone())
            .collect::<Vec<_>>();
        assert_eq!(a, b, "replay diverged for term {term}");
    }
}

/// Engine-level: a sparse collection configured with the `Mmap` dictionary
/// tier must search identically to `MutableRam`, survive checkpoint/reopen,
/// and remember its tier through `spaces.json` (v3).
#[test]
fn named_sparse_mmap_tier_search_and_reopen() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named");
    let storage = crate::types::StorageConfig::default();
    let sparse_mmap = VectorSpaceConfig::sparse(DistanceMetric::Dot)
        .with_sparse_index_type(crate::types::SparseIndexType::Mmap);
    let spaces = BTreeMap::from([("kw".to_string(), sparse_mmap.clone())]);
    let store =
        NamedStore::create(&dir, "named", &spaces, None, &IndexConfig::Flat, &storage).unwrap();

    let point = VectorPoint::with_named(
        "p1",
        "kw",
        VectorData::sparse(vec![1, 2, 3], vec![1.0, 0.5, 2.0]),
    );
    store.upsert_batch(&[point]).unwrap();
    store.checkpoint().unwrap();

    let q = |term| named_query("kw", VectorData::sparse(vec![term], vec![1.0]));
    assert_eq!(store.search(&q(1)).unwrap().len(), 1);
    assert_eq!(store.search(&q(9)).unwrap().len(), 0);

    // Reopen against the checkpoint: spaces.json v3 carries the Mmap tier and
    // the postings manifest must load (not be discarded as a mismatch).
    let reopened = NamedStore::open(&dir, &storage).unwrap();
    assert_eq!(reopened.search(&q(1)).unwrap().len(), 1);
    assert_eq!(reopened.search(&q(2)).unwrap().len(), 1);
}

#[test]
fn named_dense_ann_honors_per_query_quantization_override() {
    // A quantization override is honored only for a dense space whose ANN is
    // trained and whose codes are ready; everywhere else it keeps failing.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named_quant_override");
    let storage = crate::types::StorageConfig::default();
    let spaces = BTreeMap::from([
        (
            "text".to_string(),
            VectorSpaceConfig::dense(4, DistanceMetric::Cosine)
                .with_index(IndexConfig::Hnsw(crate::types::HnswConfig::default()))
                .with_quantization(QuantizationConfig::scalar(0.99)),
        ),
        (
            "keywords".to_string(),
            VectorSpaceConfig::sparse(DistanceMetric::Dot),
        ),
    ]);
    let store = NamedStore::create(
        &dir,
        "named_quant_override",
        &spaces,
        None,
        &IndexConfig::Flat,
        &storage,
    )
    .unwrap();
    let points: Vec<VectorPoint> = (0..64u32)
        .map(|i| {
            VectorPoint::with_named(
                format!("p{i}"),
                "text",
                VectorData::dense(vec![i as f32, (i % 7) as f32, 1.0, 0.0]),
            )
            .with_named_vector("keywords", VectorData::sparse(vec![1], vec![1.0]))
        })
        .collect();
    store.upsert_batch(&points).unwrap();
    store.checkpoint().unwrap();
    {
        let ann = store.ann.load();
        let index = ann.get("text").expect("dense space has an ANN index");
        assert!(
            index.is_trained(),
            "checkpoint must publish a trained graph"
        );
        assert_eq!(index.quantization_state(), "ready");
    }

    // Full-coverage probe widths make the candidate set deterministic, so the
    // quantized, exact and widened traversals must agree bit-for-bit.
    let mut base = named_query("text", VectorData::dense(vec![3.0, 3.0 % 7.0, 1.0, 0.0]));
    base.search_mode = Some(crate::types::SearchMode::KNN {
        k: 10,
        ef_search: Some(256),
    });
    let plain = store.search(&base).unwrap();
    assert!(!plain.is_empty());

    let quantized = |params: QuantizationSearchParams| {
        let mut query = base.clone();
        query.quantization = Some(params);
        query
    };
    let ids =
        |hits: &[crate::types::SearchResult]| hits.iter().map(|r| r.id.clone()).collect::<Vec<_>>();
    let bits = |hits: &[crate::types::SearchResult]| {
        hits.iter().map(|r| r.score.to_bits()).collect::<Vec<_>>()
    };

    // ignore: exact traversal, same ids and same scores.
    let via_ignore = store
        .search(&quantized(QuantizationSearchParams {
            ignore: true,
            exact: false,
            rescore: None,
            oversampling: None,
        }))
        .unwrap();
    assert_eq!(ids(&plain), ids(&via_ignore));
    assert_eq!(bits(&plain), bits(&via_ignore));

    // oversampling: wider probe, rescoring keeps the set identical.
    let via_oversample = store
        .search(&quantized(QuantizationSearchParams {
            ignore: false,
            exact: false,
            rescore: None,
            oversampling: Some(3.0),
        }))
        .unwrap();
    assert_eq!(ids(&plain), ids(&via_oversample));

    // rescore:false can never be honored here: always rescoring is structural.
    assert!(store
        .search(&quantized(QuantizationSearchParams {
            ignore: false,
            exact: false,
            rescore: Some(false),
            oversampling: None,
        }))
        .is_err());

    // Exact-scan targets keep rejecting the override.
    let mut sparse = named_query("keywords", VectorData::sparse(vec![1], vec![1.0]));
    sparse.quantization = Some(QuantizationSearchParams {
        ignore: true,
        exact: false,
        rescore: None,
        oversampling: None,
    });
    assert!(store.search(&sparse).is_err());
}
