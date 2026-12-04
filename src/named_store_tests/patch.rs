use super::*;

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
