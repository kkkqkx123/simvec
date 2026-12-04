use super::*;

#[test]
fn test_numeric_index_range_accelerated_search() {
    use crate::types::{
        ConditionType, FilterCondition, PayloadSchemaType, RangeCondition, SearchQuery,
        VectorFilter,
    };

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_num");
    let store = CollectionStore::create(&store_dir, "col_num", &config(2)).unwrap();
    for (id, price) in [(1u64, 10.0f64), (2, 50.0), (3, 120.0)] {
        let mut p = HashMap::new();
        p.insert("price".to_string(), serde_json::json!(price));
        upsert_logged(&store, &point_with_payload(id, 2, p));
    }
    assert!(store.list_payload_indexes().is_empty());
    store
        .create_payload_index("price", PayloadSchemaType::Float)
        .unwrap();
    assert_eq!(
        store.list_payload_indexes(),
        vec![("price".to_string(), PayloadSchemaType::Float)]
    );

    // Range filter via the numeric index mask; identical results must
    // hold with and without the index because the post-filter still
    // re-evaluates the full filter. All vectors score identically, so
    // ties break by slot ascending.
    let make_query = || {
        SearchQuery::new(vec![0.5, 0.5], 10).with_filter(VectorFilter::new().must(
            FilterCondition {
                field: "price".to_string(),
                condition: ConditionType::Range(RangeCondition::new().gt(20.0).lte(130.0)),
            },
        ))
    };
    let hits = store
        .search(&make_query())
        .unwrap()
        .into_iter()
        .map(|r| r.id)
        .collect::<Vec<_>>();
    assert_eq!(hits, vec![PointId::Num(2), PointId::Num(3)]);

    // Definitions survive reopen and contents rebuild from payloads.
    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    let hits = reopened
        .search(&make_query())
        .unwrap()
        .into_iter()
        .map(|r| r.id)
        .collect::<Vec<_>>();
    assert_eq!(hits, vec![PointId::Num(2), PointId::Num(3)]);
    assert!(reopened.delete_payload_index("price").unwrap());
    assert!(!reopened.delete_payload_index("price").unwrap());
    assert!(reopened.list_payload_indexes().is_empty());
}


#[test]
fn test_field_index_contents_survive_checkpoint_and_fallback_rebuild() {
    use crate::types::{
        FilterCondition, GeoPoint, GeoRadius, PayloadSchemaType, SearchQuery, VectorFilter,
    };

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_fields");
    let store = CollectionStore::create(&store_dir, "col_fields", &config(2)).unwrap();
    store
        .create_payload_index("title", PayloadSchemaType::Text)
        .unwrap();
    store
        .create_payload_index("location", PayloadSchemaType::Geo)
        .unwrap();
    store
        .create_payload_index("active", PayloadSchemaType::Bool)
        .unwrap();
    for (id, title, lat, active) in [
        (1u64, "hello world", 48.8566, true),
        (2, "rust vector", 45.7640, false),
        (3, "hello rust", 48.8600, true),
    ] {
        let payload = HashMap::from([
            ("title".to_string(), serde_json::json!(title)),
            (
                "location".to_string(),
                serde_json::json!({ "lat": lat, "lon": 2.3522 }),
            ),
            ("active".to_string(), serde_json::json!(active)),
        ]);
        upsert_logged(&store, &point_with_payload(id, 2, payload));
    }
    store.checkpoint().unwrap();

    let generation = store.data_dir();
    let index_file = generation.join("field_indexes.bin");
    assert!(
        index_file.exists(),
        "checkpoint must publish field postings"
    );

    let query = || {
        SearchQuery::new(vec![0.5, 0.5], 10).with_filter(
            VectorFilter::new()
                .must(FilterCondition::match_value("title", "hello world"))
                .must(FilterCondition::geo_radius(
                    "location",
                    GeoRadius::new(GeoPoint::new(48.8566, 2.3522), 100.0),
                ))
                .must(FilterCondition::match_value("active", "true")),
        )
    };
    let expected: Vec<_> = store
        .search(&query())
        .unwrap()
        .into_iter()
        .map(|hit| hit.id)
        .collect();
    assert_eq!(expected, vec![PointId::Num(1)]);

    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    let actual: Vec<_> = reopened
        .search(&query())
        .unwrap()
        .into_iter()
        .map(|hit| hit.id)
        .collect();
    assert_eq!(actual, expected);

    // A damaged derived index is discarded and rebuilt, not fatal.
    std::fs::write(&index_file, b"not a snapshot").unwrap();
    drop(reopened);
    let rebuilt = CollectionStore::open(&store_dir).unwrap();
    let actual: Vec<_> = rebuilt
        .search(&query())
        .unwrap()
        .into_iter()
        .map(|hit| hit.id)
        .collect();
    assert_eq!(actual, expected);
}


/// Pending slots accumulate while an HNSW graph is published, then the
/// drain moves them into the graph itself: the queue empties and the
/// points stay reachable with only the graph answering.
#[test]
fn test_drain_pending_empty_backlog_and_stay_visible() {
    use crate::types::{IndexType, SearchQuery};

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_d");
    let cfg = config(2).with_index_type(IndexType::HNSW);
    let store = CollectionStore::create(&store_dir, "col_d", &cfg).unwrap();

    // Build the graph over the first block of points.
    for id in 0..40u64 {
        upsert_logged(&store, &VectorPoint::new(id, vec![id as f32 * 0.01, 1.0]));
    }
    assert!(store.build_index().unwrap(), "HNSW graph must publish");
    assert_eq!(store.pending_len(), 0, "build adopts its own slots");

    // Later writes are queued instead of being inserted inline.
    for id in 40..60u64 {
        upsert_logged(&store, &VectorPoint::new(id, vec![id as f32 * 0.01, 1.0]));
    }
    assert_eq!(store.pending_len(), 20, "post-publish writes are pending");

    store.drain_pending_hnsw();
    assert_eq!(store.pending_len(), 0, "drain must empty the queue");

    // With an empty queue the graph is the only index that can answer, so
    // a hit proves the drained points landed in it.
    let hits = store.search(&SearchQuery::new(vec![0.55, 1.0], 3)).unwrap();
    assert!(!hits.is_empty(), "drained points must stay reachable");
    for hit in &hits {
        assert!(
            store.get(&hit.id).unwrap().is_some(),
            "hit {} must resolve to a live point",
            hit.id
        );
    }
}


/// Draining a Flat collection must not publish ANN graphs or hide slots.
/// Segment 0's slots never enter `pending` (they fall through
/// `register_slot` without queuing), so any published graph reroutes search
/// into the ANN path where segment 0 becomes invisible. Flat is permanent
/// exact scan: drain (and build) must leave every slot searchable.
#[test]
fn test_flat_drain_keeps_exact_scan_complete() {
    use crate::types::{IndexType, SearchQuery};

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_flat");
    let cfg = config(2).with_index_type(IndexType::FLAT);
    let store =
        CollectionStore::create_with_segment_slots(&store_dir, "col_flat", &cfg, 4).unwrap();
    for id in 0..10u64 {
        upsert_logged(&store, &point(id, 2));
    }
    store.drain_pending_hnsw();
    assert!(
        !store.build_index().unwrap(),
        "flat must not publish an index"
    );
    let hits = store.search(&SearchQuery::new(vec![0.0, 1.0], 10)).unwrap();
    assert_eq!(hits.len(), 10, "flat drain must not hide segment 0");
    let mut ids: Vec<u64> = hits
        .iter()
        .map(|h| match h.id {
            crate::types::PointId::Num(n) => n,
            _ => panic!("flat test uses numeric ids"),
        })
        .collect();
    ids.sort_unstable();
    assert_eq!(ids, (0..10u64).collect::<Vec<_>>());
}


/// A corrupt segment graph only removes acceleration for that segment.
#[test]
fn test_segment_graph_corruption_is_isolated() {
    use crate::types::{IndexType, SearchQuery};

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_seg_iso");
    let cfg = config(2).with_index_type(IndexType::HNSW);
    {
        let store =
            CollectionStore::create_with_segment_slots(&store_dir, "col_seg_iso", &cfg, 4).unwrap();
        for id in 0..9u64 {
            upsert_logged(&store, &VectorPoint::new(id, vec![id as f32 * 0.01, 1.0]));
        }
        store.build_index().unwrap();
        assert!(store.has_index());
        let data = store.data_dir();
        std::fs::write(crate::storage::segment_hnsw::file_path(&data, 0), b"broken").unwrap();
    }
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert!(reopened.has_index(), "the intact segment still has a graph");
    let hits = reopened
        .search(&SearchQuery::new(vec![0.0, 1.0], 9))
        .unwrap();
    assert_eq!(
        hits.len(),
        9,
        "the corrupt segment falls back to exact scan"
    );
}


/// Per-segment IVF files are independent derived artifacts.
#[test]
fn test_segment_ivf_corruption_is_isolated() {
    use crate::types::{IvfConfig, SearchQuery};

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_seg_ivf_iso");
    let cfg = config(2).with_ivf(IvfConfig {
        min_build_points: 1,
        ..IvfConfig::default()
    });
    {
        let store =
            CollectionStore::create_with_segment_slots(&store_dir, "col_seg_ivf_iso", &cfg, 4)
                .unwrap();
        for id in 0..9u64 {
            upsert_logged(&store, &VectorPoint::new(id, vec![id as f32 * 0.01, 1.0]));
        }
        store.build_index().unwrap();
        assert!(store.has_index());
        let data = store.data_dir();
        std::fs::write(crate::storage::segment_ivf::file_path(&data, 4), b"broken").unwrap();
    }
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert!(
        reopened.has_index(),
        "the intact segment still has an IVF index"
    );
    let hits = reopened
        .search(&SearchQuery::new(vec![0.0, 1.0], 9))
        .unwrap();
    assert_eq!(
        hits.len(),
        9,
        "the corrupt segment falls back to exact scan"
    );
}


/// Quantization codes are published with the segment graph.
#[test]
fn test_segment_quant_file_travels_with_the_graph() {
    use crate::types::QuantizationConfig;

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_seg_quant");
    let cfg = config(2).with_quantization(QuantizationConfig::scalar(0.99));
    {
        let store =
            CollectionStore::create_with_segment_slots(&store_dir, "col_seg_quant", &cfg, 4)
                .unwrap();
        for id in 0..8u64 {
            upsert_logged(&store, &VectorPoint::new(id, vec![id as f32 * 0.01, 1.0]));
        }
        store.build_index().unwrap();
        assert!(crate::storage::quant::segment_file_path(&store.data_dir(), 0).exists());
    }
    let reopened = CollectionStore::open(&store_dir).unwrap();
    let segments = reopened.data_arc().hnsw_segments.load();
    assert!(segments[0].quant.is_some(), "segment codes rehydrated");
}


/// Segment-local repair rebuilds only the affected graph.
#[test]
fn test_segment_hnsw_repair_rebuilds_affected_graph() {
    use crate::types::IndexType;

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_seg_repair");
    let cfg = config(2).with_index_type(IndexType::HNSW);
    let store =
        CollectionStore::create_with_segment_slots(&store_dir, "col_seg_repair", &cfg, 4).unwrap();
    for id in 0..8u64 {
        upsert_logged(&store, &VectorPoint::new(id, vec![id as f32 * 0.01, 1.0]));
    }
    store.build_index().unwrap();
    delete_logged(&store, &PointId::Num(1));

    assert!(store.repair_hnsw().unwrap() > 0);
    assert!(store.get(&PointId::Num(1)).unwrap().is_none());
}


/// A graph with no tombstone must not be walked: the repair reports no work
/// and leaves the published structure untouched.
#[test]
fn test_repair_skips_graph_without_tombstones() {
    use crate::types::IndexType;

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_rp");
    let cfg = config(2).with_index_type(IndexType::HNSW);
    let store = CollectionStore::create(&store_dir, "col_rp", &cfg).unwrap();
    for id in 0..12u64 {
        upsert_logged(&store, &VectorPoint::new(id, vec![id as f32, 1.0]));
    }
    assert!(store.build_index().unwrap(), "HNSW graph must publish");

    assert_eq!(
        store.repair_hnsw().unwrap(),
        0,
        "zero tombstones must early-exit"
    );

    // Tombstone one slot: now the repair does real work.
    store
        .apply_ops(&[WalRecord::Delete {
            point_id: "3".to_string(),
        }])
        .unwrap();
    assert!(
        store.repair_hnsw().unwrap() > 0,
        "a tombstoned neighbour must be repaired"
    );
}


/// The whole-store graph repair takes `build_mutex` and walks every segment,
/// so it runs per batch of deletes rather than per mutation.
#[test]
fn test_hnsw_repair_is_batched_by_tombstones() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_repair_batch");
    let store = CollectionStore::create(&store_dir, "col_repair_batch", &config(4)).unwrap();
    for id in 0..300u64 {
        upsert_logged(&store, &point(id, 4));
    }
    assert!(
        !store.hnsw_repair_due(),
        "upserts alone must never schedule a graph repair"
    );

    // One below the batch threshold still leaves the repair to the per-delete
    // local heal in `apply_delete_slot_locked`.
    for id in 0..255u64 {
        delete_logged(&store, &PointId::Num(id));
    }
    assert!(!store.hnsw_repair_due(), "255 tombstones are still batched");
    delete_logged(&store, &PointId::Num(255));
    assert!(store.hnsw_repair_due(), "the 256th delete must trip it");

    store.repair_hnsw().unwrap();
    assert!(
        !store.hnsw_repair_due(),
        "a completed sweep consumes the backlog"
    );
}


/// A wide-vector collection must not pay for a 25 MiB first segment: the
/// segment slot count is derived from the dimension, and `vectors.bin` starts
/// out at the resulting size.
#[test]
fn test_wide_vectors_get_smaller_segments() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_wide");
    let store = CollectionStore::create(&store_dir, "col_wide", &config(768)).unwrap();
    let meta = store.meta();
    assert_eq!(meta.segment_slots, 1365);
    // One segment, sized by the target rather than by a fixed slot count.
    let expected = meta.slot_capacity * 768 * 4;
    assert_eq!(
        std::fs::metadata(store.data_dir().join("segments/0000000000/vectors.bin"))
            .unwrap()
            .len(),
        expected
    );
    assert!(
        expected <= 8 * 1024 * 1024,
        "first segment is {expected} bytes"
    );

    // A narrow collection keeps the historical 8192-slot segment.
    let narrow_dir = dir.path().join("col_narrow");
    let narrow = CollectionStore::create(&narrow_dir, "col_narrow", &config(8)).unwrap();
    assert_eq!(
        narrow.meta().segment_slots,
        crate::storage::meta::SEGMENT_SLOTS_DEFAULT
    );
}


/// Over-budget builds and compaction staging keep exact scan available:
/// the index build is skipped, search still covers every live point, and
/// compaction rewrites only the authoritative data without heap graphs.
#[test]
fn test_build_budget_skips_graphs_but_keeps_exact_scan_and_compaction() {
    use crate::types::{IndexType, SearchQuery, StorageConfig};
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_budget");
    let cfg = config(2).with_index_type(IndexType::HNSW);
    let storage = StorageConfig {
        build_memory_budget_bytes: Some(1),
        ..StorageConfig::default()
    };
    let store = CollectionStore::create_with_storage_and_slots(
        &store_dir,
        "col_budget",
        &cfg,
        4,
        &storage,
    )
    .unwrap();
    for id in 0..9u64 {
        upsert_logged(&store, &VectorPoint::new(id, vec![id as f32 * 0.01, 1.0]));
    }
    assert!(
        !store.build_index().unwrap(),
        "over-budget build must skip"
    );
    assert!(!store.has_index());
    let query = SearchQuery::new(vec![0.0, 1.0], 9);
    assert_eq!(store.search(&query).unwrap().len(), 9);
    store
        .apply_ops(&[WalRecord::Delete {
            point_id: "0".to_string(),
        }])
        .unwrap();
    store
        .apply_ops(&[WalRecord::Delete {
            point_id: "1".to_string(),
        }])
        .unwrap();
    store.checkpoint().unwrap();
    assert_eq!(store.compact().unwrap(), 7);
    assert!(!store.has_index());
    assert_eq!(store.search(&query).unwrap().len(), 7);
}
