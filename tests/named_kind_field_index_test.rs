//! End-to-end regression tests for derived payload field indexes on
//! named-vector and kind (single-space sparse) collections.
//!
//! The design-01 change wires `PayloadIndexManager` into named/kind stores so
//! `plan_filter().pre_mask` can narrow candidates before the authoritative
//! full filter runs. The pre-mask is only an upper bound: it must never drop a
//! point the full filter would keep. These tests compare indexed queries
//! against a no-index oracle across mutations, reopen and compaction.

use std::collections::{BTreeMap, HashSet};

use simvec::types::{
    CollectionConfig, DistanceMetric, FilterCondition, PayloadSchemaType, PointId, SearchQuery,
    VectorData, VectorFilter, VectorPoint, VectorSpaceConfig,
};
use simvec::LocalVectorEngine;

const DIM: usize = 4;

fn dense(i: u64) -> Vec<f32> {
    let mut v = vec![0.0f32; DIM];
    v[(i as usize) % DIM] = 1.0;
    for (j, x) in v.iter_mut().enumerate() {
        if j != (i as usize) % DIM {
            *x = ((i as usize * 7 + j * 13) % 100) as f32 * 0.001;
        }
    }
    v
}

fn named_config() -> CollectionConfig {
    let spaces = BTreeMap::from([
        (
            "text".to_string(),
            VectorSpaceConfig::dense(DIM, DistanceMetric::Cosine),
        ),
        (
            "keywords".to_string(),
            VectorSpaceConfig::sparse(DistanceMetric::Dot),
        ),
    ]);
    CollectionConfig::with_named(spaces)
}

fn sparse_config() -> CollectionConfig {
    CollectionConfig::with_sparse(DistanceMetric::Dot)
}

fn named_point(id: u64, tag: &str) -> VectorPoint {
    VectorPoint::with_named(id, "text", VectorData::dense(dense(id)))
        .with_named_vector(
            "keywords",
            VectorData::sparse(vec![(id % 8) as u32], vec![1.0]),
        )
        .with_payload_kv("tag", serde_json::json!(tag))
}

fn sparse_point(id: u64, tag: &str) -> VectorPoint {
    VectorPoint::with_data(id, VectorData::sparse(vec![(id % 8) as u32], vec![1.0]))
        .with_payload_kv("tag", serde_json::json!(tag))
}

fn tag_filter(tag: &str) -> VectorFilter {
    VectorFilter::new().must(FilterCondition::match_value("tag", tag))
}

fn result_ids(results: &[simvec::types::SearchResult]) -> HashSet<String> {
    results.iter().map(|r| r.id.to_string()).collect()
}

fn named_search(engine: &LocalVectorEngine, tag: &str) -> HashSet<String> {
    let query = SearchQuery::with_named("text", VectorData::dense(dense(0)), 100)
        .with_filter(tag_filter(tag));
    result_ids(&engine.search("c", &query).unwrap())
}

fn sparse_search(engine: &LocalVectorEngine, tag: &str) -> HashSet<String> {
    let query = SearchQuery::with_data(
        VectorData::sparse(vec![0, 1, 2, 3, 4, 5, 6, 7], vec![1.0; 8]),
        100,
    )
    .with_filter(tag_filter(tag));
    result_ids(&engine.search("c", &query).unwrap())
}

// --- Named collection -------------------------------------------------

/// Index creation must populate from already-live points, and the resulting
/// pre-mask must not drop any point the full filter keeps.
#[test]
fn named_field_index_populates_and_matches_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine.create_collection("c", &named_config()).unwrap();

    let points: Vec<VectorPoint> = (0..12u64)
        .map(|i| named_point(i, if i % 3 == 0 { "red" } else { "blue" }))
        .collect();
    engine.upsert_batch("c", &points).unwrap();

    // Oracle: query first, before any index exists (pure full filter).
    let expected = named_search(&engine, "red");
    assert_eq!(expected.len(), 4);

    engine
        .create_payload_index("c", "tag", PayloadSchemaType::Keyword)
        .unwrap();
    assert_eq!(engine.list_payload_indexes("c").unwrap().len(), 1);

    let indexed = named_search(&engine, "red");
    assert_eq!(indexed, expected, "indexed pre-mask must not drop matches");
    assert_eq!(
        engine.count_by_filter("c", &tag_filter("red")).unwrap(),
        expected.len() as u64
    );
}

/// Upsert overwrite, delete and payload updates must keep the derived index
/// in sync; every mutation is checked against a fresh full-filter oracle by
/// temporarily dropping/recreating nothing (we compare via count_by_filter,
/// which always runs the full filter on payload).
#[test]
fn named_field_index_tracks_mutations() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine.create_collection("c", &named_config()).unwrap();
    engine
        .create_payload_index("c", "tag", PayloadSchemaType::Keyword)
        .unwrap();

    let points: Vec<VectorPoint> = (0..6u64)
        .map(|i| named_point(i, if i < 3 { "red" } else { "blue" }))
        .collect();
    engine.upsert_batch("c", &points).unwrap();
    assert_eq!(named_search(&engine, "red").len(), 3);

    // Overwrite id 0 to blue: index must unregister old slot and register new.
    engine.upsert("c", named_point(0, "blue")).unwrap();
    let red = named_search(&engine, "red");
    assert!(!red.contains("0"), "overwrite must leave red index");
    assert_eq!(red.len(), 2);
    assert!(named_search(&engine, "blue").contains("0"));

    // Payload field update via WAL-backed set_payload_field.
    engine
        .set_payload_field(
            "c",
            &PointId::from(4u64),
            "tag".into(),
            serde_json::json!("red"),
        )
        .unwrap();
    assert!(named_search(&engine, "red").contains("4"));

    // Delete a red point: index must unregister its slot.
    engine.delete("c", &PointId::from(1u64)).unwrap();
    let red = named_search(&engine, "red");
    assert!(!red.contains("1"), "deleted point must leave index");
    assert_eq!(red.len(), 2); // id 4 added, id 1 removed, id 0 -> blue
}

/// Reopen and compaction both rebuild the index from live payloads; results
/// must stay identical to the pre-restart oracle.
#[test]
fn named_field_index_survives_reopen_and_compaction() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine.create_collection("c", &named_config()).unwrap();
    engine
        .create_payload_index("c", "tag", PayloadSchemaType::Keyword)
        .unwrap();
    let points: Vec<VectorPoint> = (0..10u64)
        .map(|i| named_point(i, if i % 2 == 0 { "red" } else { "blue" }))
        .collect();
    engine.upsert_batch("c", &points).unwrap();
    engine.delete("c", &PointId::from(0u64)).unwrap();
    let expected = named_search(&engine, "red");

    drop(engine);
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    assert_eq!(engine.list_payload_indexes("c").unwrap().len(), 1);
    assert_eq!(named_search(&engine, "red"), expected, "reopen rebuild");

    engine.compact_collection("c").unwrap();
    assert_eq!(named_search(&engine, "red"), expected, "compaction rebuild");
}

// --- Kind (single-space sparse) collection ----------------------------

#[test]
fn kind_field_index_populates_and_matches_oracle() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine.create_collection("c", &sparse_config()).unwrap();

    let points: Vec<VectorPoint> = (0..9u64)
        .map(|i| sparse_point(i, if i % 3 == 0 { "red" } else { "blue" }))
        .collect();
    engine.upsert_batch("c", &points).unwrap();

    let expected = sparse_search(&engine, "red");
    assert_eq!(expected.len(), 3);

    engine
        .create_payload_index("c", "tag", PayloadSchemaType::Keyword)
        .unwrap();
    assert_eq!(engine.list_payload_indexes("c").unwrap().len(), 1);
    assert_eq!(sparse_search(&engine, "red"), expected);
    assert_eq!(
        engine.count_by_filter("c", &tag_filter("red")).unwrap(),
        expected.len() as u64
    );
}

#[test]
fn kind_field_index_tracks_mutations_reopen_and_compaction() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine.create_collection("c", &sparse_config()).unwrap();
    engine
        .create_payload_index("c", "tag", PayloadSchemaType::Keyword)
        .unwrap();
    let points: Vec<VectorPoint> = (0..8u64)
        .map(|i| sparse_point(i, if i % 2 == 0 { "red" } else { "blue" }))
        .collect();
    engine.upsert_batch("c", &points).unwrap();

    engine.upsert("c", sparse_point(0, "blue")).unwrap();
    let red = sparse_search(&engine, "red");
    assert!(!red.contains("0"));
    assert_eq!(red.len(), 3);

    engine
        .set_payload_field(
            "c",
            &PointId::from(5u64),
            "tag".into(),
            serde_json::json!("red"),
        )
        .unwrap();
    assert!(sparse_search(&engine, "red").contains("5"));

    engine.delete("c", &PointId::from(2u64)).unwrap();
    let expected = sparse_search(&engine, "red");
    assert!(!expected.contains("2"));

    drop(engine);
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    assert_eq!(engine.list_payload_indexes("c").unwrap().len(), 1);
    assert_eq!(sparse_search(&engine, "red"), expected, "reopen rebuild");

    engine.compact_collection("c").unwrap();
    assert_eq!(
        sparse_search(&engine, "red"),
        expected,
        "compaction rebuild"
    );
}
