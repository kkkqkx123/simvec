use std::collections::BTreeMap;

use super::*;
use crate::types::{
    CollectionConfig, DistanceMetric, MultiConfig, SearchQuery, SparseModifier, VectorData,
    VectorDataType, VectorPoint, VectorSpaceConfig,
};

fn engine_with_points() -> MemoryEngine {
    let engine = MemoryEngine::new();
    let config = CollectionConfig::new(2, DistanceMetric::Dot);
    engine.create_collection("docs", &config).unwrap();
    engine
        .upsert("docs", VectorPoint::new("a", vec![1.0, 0.0]))
        .unwrap();
    engine
        .upsert("docs", VectorPoint::new("b", vec![0.0, 1.0]))
        .unwrap();
    engine
}

#[test]
fn memory_search_scores_higher_is_better() {
    let engine = engine_with_points();
    let results = engine
        .search("docs", &SearchQuery::new(vec![1.0, 0.0], 10))
        .unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].id.to_string(), "a");
}

#[test]
fn memory_rejects_dimension_mismatch() {
    let engine = engine_with_points();
    let err = engine
        .upsert("docs", VectorPoint::new("c", vec![1.0]))
        .unwrap_err();
    assert!(matches!(
        err,
        VectorSearchError::InvalidVectorDimension { .. }
    ));
}

#[test]
fn memory_apply_txn_groups_by_collection() {
    let engine = MemoryEngine::new();
    let config = CollectionConfig::new(2, DistanceMetric::Dot);
    engine.create_collection("a", &config).unwrap();
    engine.create_collection("b", &config).unwrap();
    engine
        .apply_txn(vec![
            MemoryTxnOp::Upsert {
                collection: "b".to_string(),
                point: VectorPoint::new("p1", vec![1.0, 0.0]),
            },
            MemoryTxnOp::Upsert {
                collection: "a".to_string(),
                point: VectorPoint::new("p2", vec![0.0, 1.0]),
            },
        ])
        .unwrap();
    assert_eq!(engine.count("a").unwrap(), 1);
    assert_eq!(engine.count("b").unwrap(), 1);
}

#[test]
fn memory_snapshot_roundtrip() {
    let engine = engine_with_points();
    let snapshot = engine.export_snapshot().unwrap();
    let restored = MemoryEngine::new();
    restored.import_snapshot(snapshot).unwrap();
    assert_eq!(restored.count("docs").unwrap(), 2);
}

#[test]
fn memory_snapshot_rejects_bad_version() {
    let engine = MemoryEngine::new();
    let err = engine
        .import_snapshot(MemorySnapshot {
            version: 999,
            collections: Vec::new(),
        })
        .unwrap_err();
    assert!(matches!(err, VectorSearchError::InvalidConfig(_)));
}

#[test]
fn memory_revision_advances_on_change_only() {
    let engine = MemoryEngine::new();
    assert_eq!(engine.revision(), 0);
    let config = CollectionConfig::new(2, DistanceMetric::Dot);
    engine.create_collection("docs", &config).unwrap();
    let after_create = engine.revision();
    assert!(after_create > 0);
    engine
        .search("docs", &SearchQuery::new(vec![1.0, 0.0], 10))
        .unwrap();
    assert_eq!(engine.revision(), after_create);
    engine.delete("docs", &PointId::from("missing")).unwrap();
    assert_eq!(engine.revision(), after_create);
    engine
        .upsert("docs", VectorPoint::new("a", vec![1.0, 0.0]))
        .unwrap();
    assert!(engine.revision() > after_create);
}

#[test]
fn memory_collection_snapshot_roundtrip() {
    let engine = engine_with_points();
    let entry = engine.export_collection("docs").unwrap();
    assert_eq!(entry.name, "docs");
    assert_eq!(entry.points.len(), 2);
    let restored = MemoryEngine::new();
    restored.import_collection(entry).unwrap();
    assert_eq!(restored.count("docs").unwrap(), 2);
    assert!(restored.export_snapshot().unwrap().version == 1);
}

#[test]
fn memory_export_orders_points_by_id() {
    let engine = MemoryEngine::new();
    let config = CollectionConfig::new(2, DistanceMetric::Dot);
    engine.create_collection("docs", &config).unwrap();
    engine
        .upsert("docs", VectorPoint::new("b", vec![0.0, 1.0]))
        .unwrap();
    engine
        .upsert("docs", VectorPoint::new("a", vec![1.0, 0.0]))
        .unwrap();
    let snapshot = engine.export_snapshot().unwrap();
    let ids: Vec<String> = snapshot.collections[0]
        .points
        .iter()
        .map(|p| p.id.to_string())
        .collect();
    assert_eq!(ids, vec!["a".to_string(), "b".to_string()]);
}

#[test]
fn memory_engine_supports_sparse_and_idf_configs() {
    let engine = MemoryEngine::new();
    let config = CollectionConfig::with_sparse(DistanceMetric::Dot);
    engine.create_collection("sparse", &config).unwrap();
    engine
        .upsert(
            "sparse",
            VectorPoint::with_data("a", VectorData::sparse(vec![5, 1], vec![3.0, 2.0])),
        )
        .unwrap();
    engine
        .upsert(
            "sparse",
            VectorPoint::with_data("b", VectorData::sparse(vec![1], vec![1.0])),
        )
        .unwrap();
    let results = engine
        .search(
            "sparse",
            &SearchQuery::with_data(VectorData::sparse(vec![1, 5], vec![1.0, 1.0]), 10),
        )
        .unwrap();
    assert_eq!(results[0].id.to_string(), "a");
    assert!((results[0].score - 5.0).abs() < 1e-5);

    let mut idf = CollectionConfig::with_sparse(DistanceMetric::Dot);
    idf.vectors.insert(
        crate::types::DEFAULT_VECTOR_NAME.to_string(),
        VectorSpaceConfig::sparse_typed(DistanceMetric::Dot, SparseModifier::Idf, VectorDataType::F32),
    );
    engine.create_collection("idf", &idf).unwrap();
    engine
        .upsert(
            "idf",
            VectorPoint::with_data("common", VectorData::sparse(vec![1], vec![1.0])),
        )
        .unwrap();
    engine
        .upsert(
            "idf",
            VectorPoint::with_data("common2", VectorData::sparse(vec![1], vec![1.0])),
        )
        .unwrap();
    engine
        .upsert(
            "idf",
            VectorPoint::with_data("rare", VectorData::sparse(vec![2], vec![1.0])),
        )
        .unwrap();
    let results = engine
        .search(
            "idf",
            &SearchQuery::with_data(VectorData::sparse(vec![1, 2], vec![1.0, 1.0]), 10),
        )
        .unwrap();
    assert_eq!(results[0].id.to_string(), "rare");
}

#[test]
fn memory_engine_supports_named_spaces_patch_and_fusion() {
    let engine = MemoryEngine::new();
    let config = CollectionConfig::with_named(BTreeMap::from([
        ("text".to_string(), VectorSpaceConfig::dense(2, DistanceMetric::Dot)),
        ("tags".to_string(), VectorSpaceConfig::sparse(DistanceMetric::Dot)),
    ]));
    engine.create_collection("named", &config).unwrap();
    engine
        .upsert(
            "named",
            VectorPoint::with_named("p1", "text", VectorData::dense(vec![1.0, 0.0]))
                .with_named_vector("tags", VectorData::sparse(vec![1], vec![2.0])),
        )
        .unwrap();
    engine
        .upsert(
            "named",
            VectorPoint::with_named("p2", "text", VectorData::dense(vec![0.0, 1.0]))
                .with_named_vector("tags", VectorData::sparse(vec![1], vec![1.0])),
        )
        .unwrap();

    let dense = engine
        .search(
            "named",
            &SearchQuery::with_named("text", VectorData::dense(vec![1.0, 0.0]), 10),
        )
        .unwrap();
    assert_eq!(dense[0].id.to_string(), "p1");
    let sparse = engine
        .search(
            "named",
            &SearchQuery::with_named("tags", VectorData::sparse(vec![1], vec![1.0]), 10),
        )
        .unwrap();
    assert_eq!(sparse[0].id.to_string(), "p1");
    assert!((sparse[0].score - 2.0).abs() < 1e-5);

    // Partial upsert keeps the undeclared space.
    engine
        .upsert(
            "named",
            VectorPoint::with_named("p1", "text", VectorData::dense(vec![0.0, 0.5])),
        )
        .unwrap();
    let sparse = engine
        .search(
            "named",
            &SearchQuery::with_named("tags", VectorData::sparse(vec![1], vec![1.0]), 10),
        )
        .unwrap();
    assert_eq!(sparse[0].id.to_string(), "p1");

    engine
        .update_named_vectors(
            "named",
            &PointId::from("p2"),
            BTreeMap::from([("text".to_string(), VectorData::dense(vec![2.0, 0.0]))]),
        )
        .unwrap();
    let dense = engine
        .search(
            "named",
            &SearchQuery::with_named("text", VectorData::dense(vec![1.0, 0.0]), 10),
        )
        .unwrap();
    assert_eq!(dense[0].id.to_string(), "p2");

    let fused = engine
        .search(
            "named",
            &SearchQuery::with_named("text", VectorData::dense(vec![1.0, 0.0]), 10)
                .with_named_vector("tags", VectorData::sparse(vec![1], vec![1.0])),
        )
        .unwrap();
    assert_eq!(fused.len(), 2);
    assert!(fused.iter().any(|hit| hit.id.to_string() == "p1"));
    assert!(fused.iter().any(|hit| hit.id.to_string() == "p2"));

    let snapshot = engine.export_snapshot().unwrap();
    let restored = MemoryEngine::new();
    restored.import_snapshot(snapshot).unwrap();
    assert_eq!(restored.count("named").unwrap(), 2);
    assert!((restored.collection_metrics("named").unwrap().search_total as u64) == 0);
}

#[test]
fn memory_engine_supports_multi_vectors() {
    let engine = MemoryEngine::new();
    let config = CollectionConfig::with_multi(2, DistanceMetric::Dot, MultiConfig::new(4));
    engine.create_collection("multi", &config).unwrap();
    engine
        .upsert(
            "multi",
            VectorPoint::with_data(
                "a",
                VectorData::multi(vec![vec![1.0, 0.0], vec![0.0, 1.0]]),
            ),
        )
        .unwrap();
    engine
        .upsert(
            "multi",
            VectorPoint::with_data("b", VectorData::multi(vec![vec![0.0, 1.0]])),
        )
        .unwrap();
    let results = engine
        .search(
            "multi",
            &SearchQuery::with_data(VectorData::multi(vec![vec![1.0, 0.0], vec![0.0, 1.0]]), 10),
        )
        .unwrap();
    assert_eq!(results[0].id.to_string(), "a");
    assert!((results[0].score - 2.0).abs() < 1e-5);
    assert_eq!(results[1].id.to_string(), "b");
    assert!((results[1].score - 1.0).abs() < 1e-5);
}

#[test]
fn memory_maintenance_status_is_healthy() {
    let engine = engine_with_points();
    let status = engine.maintenance_status("docs").unwrap();
    assert!(status.healthy);
    assert_eq!(status.persisted_lsn, 0);
    assert!(status.segments.is_empty());
}

#[test]
fn memory_collection_metrics_are_recorded() {
    let engine = engine_with_points();
    engine
        .search("docs", &SearchQuery::new(vec![1.0, 0.0], 2))
        .unwrap();
    engine
        .delete("docs", &crate::types::PointId::from("a".to_string()))
        .unwrap();

    let snapshot = engine.collection_metrics("docs").unwrap();
    assert_eq!(snapshot.txns_applied, 3, "two upserts + one delete");
    assert_eq!(snapshot.points_upserted, 2);
    assert_eq!(snapshot.points_deleted, 1);
    assert_eq!(snapshot.search_total, 1);
    assert_eq!(snapshot.search_exact, 1);
    assert_eq!(snapshot.search.count, 1);
}

#[test]
fn memory_collection_metrics_record_failures() {
    let engine = engine_with_points();
    assert!(engine
        .upsert("docs", VectorPoint::new("bad", vec![1.0]))
        .is_err());
    assert!(engine
        .search("docs", &SearchQuery::new(vec![1.0], 2))
        .is_err());

    let snapshot = engine.collection_metrics("docs").unwrap();
    assert_eq!(snapshot.upsert_errors, 1);
    assert_eq!(snapshot.upsert_errors_by_kind.invalid_config, 1);
    assert_eq!(snapshot.search_errors, 1);
    assert_eq!(snapshot.search_errors_by_kind.invalid_config, 1);
}
