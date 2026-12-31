//! End-to-end checks for the memory-limits hardening decisions
//! (`docs/plan/memory-limits-hardening.md`).
//!
//! Focuses on behavior that crosses store/engine boundaries: engine-wide budget
//! admission, soft-quota degradation vs. space reclamation, query caps, payload
//! caps, and `Memory::Pinned` compatibility.

use std::collections::BTreeMap;
use std::thread;
use std::time::{Duration, Instant};

use simvec::storage::{CollectionStore, WalPoint, WalRecord};
use simvec::types::{
    CollectionConfig, DistanceMetric, HnswConfig, Memory, Payload, PointId, SearchQuery,
    StorageConfig, VectorData, VectorPoint, VectorSpaceConfig,
};
use simvec::{LocalVectorEngine, VectorSearchError};

const DIM: usize = 4;

fn unit(i: u64) -> Vec<f32> {
    let mut v = vec![0.0f32; DIM];
    v[(i as usize) % DIM] = 1.0;
    v
}

fn pts(range: std::ops::Range<u64>) -> Vec<VectorPoint> {
    range.map(|i| VectorPoint::new(i, unit(i))).collect()
}

fn named_config() -> CollectionConfig {
    CollectionConfig::with_named(BTreeMap::from([(
        "v".to_string(),
        VectorSpaceConfig::dense(DIM, DistanceMetric::Cosine),
    )]))
}

#[test]
fn engine_budget_blocks_growth_and_compaction_restores_headroom() {
    let dir = tempfile::tempdir().unwrap();
    // Measure an actual collection's estimate to choose a meaningful budget.
    let probe = LocalVectorEngine::open(dir.path()).unwrap();
    probe
        .create_collection("c", &CollectionConfig::new(DIM, DistanceMetric::Cosine))
        .unwrap();
    probe.upsert_batch("c", &pts(0..30)).unwrap();
    let estimate = probe.maintenance_status("c").unwrap().quota_used_bytes;
    assert!(estimate > 0);
    drop(probe);

    // Budget = estimate + small slack: fits existing data, rejects further growth.
    let storage = StorageConfig {
        memory_budget_bytes: Some(estimate + 128),
        ..StorageConfig::default()
    };
    let engine = LocalVectorEngine::open_with_storage(dir.path(), storage).unwrap();
    assert!(!engine.process_metrics().memory_over_budget);
    assert!(engine.upsert_batch("c", &pts(30..40)).is_err());

    // Deleting frees slots; compaction rewrites the generation and reconciles
    // the engine account so growth is admitted again.
    engine.delete_batch("c", &pts(0..25).iter().map(|p| p.id.clone()).collect::<Vec<_>>()).unwrap();
    engine.compact_collection("c").unwrap();
    assert_eq!(engine.count("c").unwrap(), 5);
    assert!(!engine.process_metrics().memory_over_budget);
    assert!(engine.upsert_batch("c", &pts(30..35)).is_ok());
    assert_eq!(engine.count("c").unwrap(), 10);
}

#[test]
fn opening_over_budget_succeeds_and_reads_stay_available() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine
        .create_collection("c", &CollectionConfig::new(DIM, DistanceMetric::Cosine))
        .unwrap();
    engine.upsert_batch("c", &pts(0..10)).unwrap();
    drop(engine);

    let storage = StorageConfig {
        memory_budget_bytes: Some(1),
        ..StorageConfig::default()
    };
    let engine = LocalVectorEngine::open_with_storage(dir.path(), storage).unwrap();
    let metrics = engine.process_metrics();
    assert_eq!(metrics.memory_budget_bytes, Some(1));
    assert!(metrics.memory_used_bytes > 1);
    assert!(metrics.memory_over_budget);
    assert_eq!(engine.count("c").unwrap(), 10);
    assert!(!engine.search("c", &SearchQuery::new(unit(2), 3)).unwrap().is_empty());
    assert!(matches!(
        engine.upsert_batch("c", &pts(10..11)),
        Err(VectorSearchError::InsufficientSpace { .. })
    ));
}

#[test]
fn soft_quota_skips_automatic_build_but_allows_automatic_compaction() {
    let dir = tempfile::tempdir().unwrap();
    let storage = StorageConfig {
        maintenance_tick_secs: 1,
        ..StorageConfig::default()
    };
    let engine = LocalVectorEngine::open_with_storage(dir.path(), storage).unwrap();
    let mut cfg = named_config();
    cfg.soft_bytes = Some(1);
    engine.create_collection("c", &cfg).unwrap();

    let points: Vec<_> = (0..1500)
        .map(|i| {
            VectorPoint::with_named(
                i,
                "v",
                VectorData::dense(vec![i as f32 % 1.0 + 0.1; DIM]),
            )
        })
        .collect();
    engine.upsert_batch("c", &points).unwrap();
    let ids: Vec<PointId> = (0..1200).map(PointId::from).collect();
    engine.delete_batch("c", &ids).unwrap();
    assert!(engine.maintenance_status("c").unwrap().by_space["v"].garbage_ratio > 0.7);

    // The maintenance worker must still compact a soft-over-quota collection;
    // otherwise it could never leave the degraded state.
    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline {
        let status = engine.maintenance_status("c").unwrap();
        if status.by_space["v"].garbage_ratio == 0.0 {
            break;
        }
        thread::sleep(Duration::from_millis(200));
    }
    assert_eq!(
        engine.maintenance_status("c").unwrap().by_space["v"].garbage_ratio,
        0.0,
        "automatic compaction must reclaim a soft-over-quota collection"
    );
    assert_eq!(engine.count("c").unwrap(), 300);

    // Automatic Build stays gated by the soft quota and is counted.
    let dense_dir = tempfile::tempdir().unwrap();
    let dense_storage = StorageConfig {
        maintenance_tick_secs: 1,
        ..StorageConfig::default()
    };
    let dense_engine = LocalVectorEngine::open_with_storage(dense_dir.path(), dense_storage).unwrap();
    let mut dense_cfg = CollectionConfig::new(DIM, DistanceMetric::Cosine)
        .with_hnsw(HnswConfig::new(4, 16).with_full_scan_threshold(1));
    dense_cfg.soft_bytes = Some(1);
    dense_engine.create_collection("c", &dense_cfg).unwrap();
    dense_engine.upsert_batch("c", &pts(0..10)).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if dense_engine.collection_metrics("c").unwrap().quota_soft_degraded > 0 {
            break;
        }
        thread::sleep(Duration::from_millis(200));
    }
    assert!(
        dense_engine.collection_metrics("c").unwrap().quota_soft_degraded > 0,
        "automatic build skipped by soft quota must be counted"
    );
    assert!(!dense_engine.has_index("c"));
}

#[test]
fn query_limit_ef_cap_and_payload_cap_are_enforced() {
    let dir = tempfile::tempdir().unwrap();
    let storage = StorageConfig {
        max_query_limit: Some(4),
        max_query_ef_search: Some(8),
        max_payload_bytes: Some(16),
        ..StorageConfig::default()
    };
    let engine = LocalVectorEngine::open_with_storage(dir.path(), storage).unwrap();
    engine
        .create_collection(
            "c",
            &CollectionConfig::new(DIM, DistanceMetric::Cosine)
                .with_hnsw(HnswConfig::new(4, 16)),
        )
        .unwrap();
    engine
        .upsert_batch("c", &pts(0..20).into_iter().map(|p| p.with_payload_kv("k", serde_json::json!("ok"))).collect::<Vec<_>>())
        .unwrap();

    assert_eq!(
        engine.search("c", &SearchQuery::new(unit(1), 4)).unwrap().len(),
        4
    );
    assert!(matches!(
        engine.search("c", &SearchQuery::new(unit(1), 5)),
        Err(VectorSearchError::InvalidConfig(_))
    ));
    assert!(matches!(
        engine.search("c", &SearchQuery::new(unit(1), 4).with_offset(1)),
        Err(VectorSearchError::InvalidConfig(_))
    ));
    assert!(engine.build_index("c").unwrap());
    // ef oversampling is clamped by the hard ef cap, not rejected.
    assert_eq!(
        engine.search("c", &SearchQuery::new(unit(1), 4)).unwrap().len(),
        4
    );

    assert!(matches!(
        engine.upsert("c", VectorPoint::new(99, unit(99)).with_payload_kv("k", serde_json::json!("a".repeat(64)))),
        Err(VectorSearchError::InvalidConfig(_))
    ));
}

#[test]
fn pinned_memory_alias_accepted_for_named_and_rejected_for_dense() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();

    // Legacy `"Pinned"` JSON must deserialize and still be rejected for dense.
    let mut legacy_json =
        serde_json::to_value(CollectionConfig::new(DIM, DistanceMetric::Cosine)).unwrap();
    legacy_json["vectors"][""]["memory"] = serde_json::json!("Pinned");
    let legacy: CollectionConfig = serde_json::from_value(legacy_json).unwrap();
    assert!(matches!(
        engine.create_collection("dense_pinned", &legacy),
        Err(VectorSearchError::InvalidConfig(_))
    ));

    // Dense spaces of named collections are dense vector storage too.
    let dense_space = VectorSpaceConfig::dense(DIM, DistanceMetric::Cosine)
        .with_memory(Memory::Pinned);
    let named_dense = CollectionConfig::with_named(BTreeMap::from([(
        "v".to_string(),
        dense_space,
    )]));
    assert!(matches!(
        engine.create_collection("named_dense_pinned", &named_dense),
        Err(VectorSearchError::InvalidConfig(_))
    ));

    // Other components accept Pinned as a Cached compatibility alias.
    let sparse_space =
        VectorSpaceConfig::sparse(DistanceMetric::Dot).with_memory(Memory::Pinned);
    let named_cfg = CollectionConfig::with_named(BTreeMap::from([(
        "s".to_string(),
        sparse_space,
    )]));
    engine.create_collection("named_pinned", &named_cfg).unwrap();
    engine
        .upsert_batch(
            "named_pinned",
            &[VectorPoint::with_named(
                1,
                "s",
                VectorData::sparse(vec![1], vec![1.0]),
            )],
        )
        .unwrap();
    assert_eq!(engine.count("named_pinned").unwrap(), 1);

    // Verify the enum serializes/deserializes as the legacy lowercase alias.
    assert_eq!(serde_json::to_string(&Memory::Pinned).unwrap(), "\"pinned\"");
    assert_eq!(
        serde_json::from_str::<Memory>("\"Pinned\"").unwrap(),
        Memory::Pinned
    );
}

fn sparse_named_config() -> CollectionConfig {
    CollectionConfig::with_named(BTreeMap::from([(
        "s".to_string(),
        VectorSpaceConfig::sparse(DistanceMetric::Dot),
    )]))
}

#[test]
fn sparse_terms_are_charged_in_the_write_projection() {
    // A batch introducing many new terms grows the in-memory dictionary and
    // doc_freq map, so its projection must charge per nonzero term instead
    // of the bare per-point floor: a small sparse point fits the hard quota
    // while a thousand-term point does not.
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    engine.create_collection("probe", &sparse_named_config()).unwrap();
    let empty_quota = engine.maintenance_status("probe").unwrap().quota_used_bytes;
    engine.delete_collection("probe").unwrap();

    let mut cfg = sparse_named_config();
    cfg.max_bytes = Some(empty_quota + 5_000);
    engine.create_collection("c", &cfg).unwrap();
    engine
        .upsert_batch(
            "c",
            &[VectorPoint::with_named(
                1,
                "s",
                VectorData::sparse(vec![1], vec![1.0]),
            )],
        )
        .unwrap();
    let indices: Vec<u32> = (0..1000).collect();
    let values = vec![1.0f32; indices.len()];
    assert!(matches!(
        engine.upsert_batch(
            "c",
            &[VectorPoint::with_named(
                2,
                "s",
                VectorData::sparse(indices, values),
            )],
        ),
        Err(VectorSearchError::InsufficientSpace { .. })
    ));
}

#[test]
fn payload_only_write_respects_the_hard_byte_quota() {
    // set_payload carries no upsert, but its bytes still count against the
    // collection hard quota and the engine projection.
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    let cfg = CollectionConfig::new(DIM, DistanceMetric::Cosine);
    engine.create_collection("probe", &cfg).unwrap();
    engine.upsert_batch("probe", &pts(0..1)).unwrap();
    let used = engine.maintenance_status("probe").unwrap().quota_used_bytes;
    engine.delete_collection("probe").unwrap();

    let mut cfg = CollectionConfig::new(DIM, DistanceMetric::Cosine);
    cfg.max_bytes = Some(used + 50_000);
    engine.create_collection("c", &cfg).unwrap();
    engine.upsert_batch("c", &pts(0..1)).unwrap();
    let small: Payload = [("k".to_string(), serde_json::json!("ok"))].into_iter().collect();
    engine.set_payload("c", &PointId::Num(0), small).unwrap();
    let large: Payload = [
        ("k".to_string(), serde_json::json!("x".repeat(60_000))),
    ]
    .into_iter()
        .collect();
    assert!(matches!(
        engine.set_payload("c", &PointId::Num(0), large),
        Err(VectorSearchError::InsufficientSpace { .. })
    ));
}

#[test]
fn standalone_store_enforces_its_configured_engine_budget() {
    // Opening a dense store directly (no engine) binds a local account from
    // the storage budget, so growth is rejected instead of silently
    // unenforced.
    let dir = tempfile::tempdir().unwrap();
    let storage = StorageConfig {
        memory_budget_bytes: Some(1),
        ..StorageConfig::default()
    };
    let store_dir = dir.path().join("col");
    let store = CollectionStore::create_with_storage(
        &store_dir,
        "col",
        &CollectionConfig::new(DIM, DistanceMetric::Cosine),
        &storage,
    )
    .unwrap();
    let point = pts(0..1).into_iter().next().unwrap();
    let result = store.apply_ops(&[WalRecord::Upsert {
        point: WalPoint::from_point(&point).unwrap(),
    }]);
    assert!(matches!(
        result,
        Err(VectorSearchError::InsufficientSpace { .. })
    ));
}
