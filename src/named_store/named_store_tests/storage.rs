use super::*;

// Storage layout -----------------------------------------------------------

#[test]
fn named_checkpoint_records_metrics() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named");
    let storage = crate::types::StorageConfig::default();
    let store =
        NamedStore::create(&dir, "named", &spaces(), None, &IndexConfig::Flat, &storage).unwrap();
    store
        .upsert_batch(&[point(
            "p1",
            vec![1.0, 0.0, 0.0, 0.0],
            vec![(1, 1.0)],
        )])
        .unwrap();
    store.metrics().reset();

    store.checkpoint().unwrap();
    let snapshot = store.metrics().snapshot();
    assert_eq!(snapshot.checkpoints, 1);
    assert_eq!(snapshot.checkpoint_window.summary.count, 1);
}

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
