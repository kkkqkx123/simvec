//! Regression tests that `maintenance_status` must expose real per-space
//! state for named/kind collections instead of hardcoded `healthy:true,
//! persisted_lsn:0, segments:[]`. Dense stores keep their `segments` view and
//! report an empty `by_space`.

use std::collections::BTreeMap;

use simvec::types::{
    CollectionConfig, DistanceMetric, MaintenanceStatus, PointId, VectorData, VectorPoint,
    VectorSpaceConfig,
};
use simvec::LocalVectorEngine;

const DIM: usize = 4;

fn named_config() -> CollectionConfig {
    let spaces = BTreeMap::from([
        (
            "d".to_string(),
            VectorSpaceConfig::dense(DIM, DistanceMetric::Cosine),
        ),
        (
            "s".to_string(),
            VectorSpaceConfig::sparse(DistanceMetric::Dot),
        ),
    ]);
    CollectionConfig::with_named(spaces)
}

#[test]
fn named_collection_reports_per_space_status() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine.create_collection("c", &named_config()).unwrap();
    let points: Vec<VectorPoint> = (0..10)
        .map(|i| {
            VectorPoint::with_named(i, "d", VectorData::dense(vec![i as f32; DIM]))
                .with_named_vector("s", VectorData::sparse(vec![(i % 4) as u32], vec![1.0]))
        })
        .collect();
    engine.upsert_batch("c", &points).unwrap();

    let status = engine.maintenance_status("c").unwrap();
    assert_eq!(status.by_space.len(), 2, "both spaces reported");
    let dense = &status.by_space["d"];
    assert_eq!(dense.kind, "dense");
    assert!(!dense.ann_trained, "no ANN configured");
    assert_eq!(dense.postings_source, "none");
    assert_eq!(dense.live_count, 10);
    assert!((dense.garbage_ratio - 0.0).abs() < 1e-9);

    let sparse = &status.by_space["s"];
    assert_eq!(sparse.kind, "sparse");
    assert_eq!(sparse.live_count, 10);
    // Postings for a freshly rebuilt (never checkpointed) index are "rebuilt".
    assert!(sparse.postings_source == "rebuilt" || sparse.postings_source == "none");

    // Water marks must not exceed the generation lsn.
    assert!(status.persisted_lsn >= dense.persisted_lsn);
}

#[test]
fn sparse_kind_collection_reports_single_space() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine
        .create_collection("c", &CollectionConfig::with_sparse(DistanceMetric::Dot))
        .unwrap();
    let points: Vec<VectorPoint> = (0..8)
        .map(|i| VectorPoint::with_data(i, VectorData::sparse(vec![(i % 3) as u32], vec![1.0])))
        .collect();
    engine.upsert_batch("c", &points).unwrap();

    let status = engine.maintenance_status("c").unwrap();
    assert_eq!(status.by_space.len(), 1);
    let space = &status.by_space["sparse"];
    assert_eq!(space.kind, "sparse");
    assert_eq!(space.live_count, 8);
    assert!(!space.ann_trained, "sparse has no ANN");
}

#[test]
fn dense_collection_keeps_segments_and_empty_by_space() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine
        .create_collection("c", &CollectionConfig::new(DIM, DistanceMetric::Cosine))
        .unwrap();
    let status = engine.maintenance_status("c").unwrap();
    assert!(
        status.by_space.is_empty(),
        "dense collections report state in segments, not by_space"
    );
}

#[test]
fn maintenance_status_is_forward_compatible() {
    // An old JSON payload without `by_space` must still deserialize (serde
    // default), so older consumers/state files keep working.
    let old = r#"{
        "healthy": true,
        "persisted_lsn": 42,
        "wal_blob_bytes": 0,
        "gate_wait_ms": 0,
        "error": null,
        "segments": []
    }"#;
    let parsed: MaintenanceStatus = serde_json::from_str(old).unwrap();
    assert_eq!(parsed.persisted_lsn, 42);
    assert!(parsed.by_space.is_empty());

    // And it round-trips with the new field present.
    let json = serde_json::to_string(&parsed).unwrap();
    assert!(json.contains("by_space"));
}

/// A named dense space with an ANN tier must report whether the published
/// graph still matches the authoritative rows. Writes mark it dirty; the
/// checkpoint that persists the graph clears both flags.
#[test]
fn ann_space_reports_rebuild_and_dirty_state() {
    use simvec::types::{HnswConfig, IndexConfig};

    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    let spaces = BTreeMap::from([(
        "v".to_string(),
        VectorSpaceConfig::dense(DIM, DistanceMetric::Cosine)
            .with_index(IndexConfig::Hnsw(HnswConfig::default())),
    )]);
    engine
        .create_collection("c", &CollectionConfig::with_named(spaces))
        .unwrap();

    let points: Vec<VectorPoint> = (0..200)
        .map(|i| VectorPoint::with_named(i, "v", VectorData::dense(vec![0.01 * i as f32; DIM])))
        .collect();
    engine.upsert_batch("c", &points).unwrap();
    // Compaction is the deterministic "checkpoint + rebuild" trigger: it
    // rebuilds every dense space's graph before publishing the generation.
    engine.delete("c", &PointId::from(0u64)).unwrap();
    engine.compact_collection("c").unwrap();

    let status = engine.maintenance_status("c").unwrap();
    let space = &status.by_space["v"];
    assert!(space.ann_trained, "compaction publishes a trained graph");
    assert!(!space.ann_needs_rebuild, "a rebuilt graph matches its rows");
    assert!(!space.ann_dirty, "a rebuilt graph is durable");

    // A single upsert is applied incrementally: the graph already covers the
    // new row, so it must be re-persisted (dirty) but not rebuilt.
    engine
        .upsert(
            "c",
            VectorPoint::with_named(999, "v", VectorData::dense(vec![0.5; DIM])),
        )
        .unwrap();
    let status = engine.maintenance_status("c").unwrap();
    let space = &status.by_space["v"];
    assert!(
        !space.ann_needs_rebuild,
        "incremental inserts keep the graph current, so no rebuild is queued"
    );
    assert!(space.ann_dirty, "the topology outran its durable copy");

    engine.delete("c", &PointId::from(1u64)).unwrap();
    engine.compact_collection("c").unwrap();
    let status = engine.maintenance_status("c").unwrap();
    let space = &status.by_space["v"];
    assert!(!space.ann_needs_rebuild);
    assert!(!space.ann_dirty);
}

/// A Multi space overwrites in place and abandons its reserved region when a
/// point's sub-vector count grows, which slot-based ratios cannot see.
#[test]
fn multi_space_reports_byte_level_garbage() {
    use simvec::types::MultiConfig;

    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    let spaces = BTreeMap::from([(
        "m".to_string(),
        VectorSpaceConfig::multi(4, DistanceMetric::Cosine, MultiConfig::new(4)),
    )]);
    engine
        .create_collection("c", &CollectionConfig::with_named(spaces))
        .unwrap();

    let small = VectorData::multi(vec![vec![1.0, 0.0, 0.0, 0.0]]);
    engine
        .upsert("c", VectorPoint::with_named(1, "m", small))
        .unwrap();
    let status = engine.maintenance_status("c").unwrap();
    assert_eq!(status.by_space["m"].blob_garbage_bytes, 0, "first write");

    // Same point, more sub-vectors than the reserved capacity: the arena moves
    // the region and the old bytes become garbage while the point stays live.
    let grown = VectorData::multi(vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0],
    ]);
    engine
        .upsert("c", VectorPoint::with_named(1, "m", grown))
        .unwrap();

    let status = engine.maintenance_status("c").unwrap();
    let space = &status.by_space["m"];
    assert!(
        space.blob_garbage_bytes > 0,
        "a moved arena region is garbage: {space:?}"
    );
    assert!(space.blob_garbage_ratio > 0.0 && space.blob_garbage_ratio < 1.0);
    // The new version also tombstones the previous point slot, so the two
    // ratios are independent signals: the slot ratio reports the version, the
    // byte ratio reports the abandoned arena region.
    assert!(space.garbage_ratio > 0.0);
}

/// Older state files predate the ANN/quantization/garbage fields.
#[test]
fn space_status_is_forward_compatible() {
    let old = r#"{
        "kind": "dense",
        "persisted_lsn": 7,
        "postings_source": "none",
        "ann_trained": true,
        "garbage_ratio": 0.1,
        "live_count": 9
    }"#;
    let parsed: simvec::types::SpaceStatus = serde_json::from_str(old).unwrap();
    assert!(parsed.ann_trained);
    assert!(!parsed.ann_needs_rebuild);
    assert!(!parsed.ann_dirty);
    assert_eq!(parsed.quantization, "off");
    assert_eq!(parsed.blob_garbage_bytes, 0);
}
