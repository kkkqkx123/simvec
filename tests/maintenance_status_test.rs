//! Regression tests that `maintenance_status` must expose real per-space
//! state for named/kind collections instead of hardcoded `healthy:true,
//! persisted_lsn:0, segments:[]`. Dense stores keep their `segments` view and
//! report an empty `by_space`.

use std::collections::BTreeMap;

use simvec::types::{
    CollectionConfig, DistanceMetric, MaintenanceStatus, VectorData, VectorPoint,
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
