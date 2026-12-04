use super::*;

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
        let access = crate::named_store::vector_access::NamedVectorAccess::new(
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

    crate::named_store::vector_access::reset_typed_decode_counters();
    store.checkpoint().unwrap();
    let gets = crate::named_store::vector_access::typed_get_count();
    let pairs = crate::named_store::vector_access::typed_pair_count();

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

    crate::named_store::vector_access::reset_typed_decode_counters();
    // Deleting p31 (a mid graph node with a full neighborhood) runs the local
    // heal over every inbound and outbound peer.
    store.delete(&PointId::from("p31")).unwrap();
    let gets = crate::named_store::vector_access::typed_get_count();
    let pairs = crate::named_store::vector_access::typed_pair_count();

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

