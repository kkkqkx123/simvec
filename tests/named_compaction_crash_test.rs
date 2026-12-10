//! Crash window: a named compaction that dies *after* staging but *before*
//! the generation publish must leave the previous generation serving.
//!
//! The point is `named_compaction_staged` (see `src/storage/fault.rs`): every
//! staged column, arena, posting list, payload, migrated graph and the snapshot
//! are already fsynced and the staging directory is fully built, but
//! `generation.bin` still names the old generation. That is the only window a
//! compaction is allowed to die in — anything later must poison the store.
//!
//! The crash runs in a child process (this binary re-invoked with
//! `--exact crash_child --ignored`) because the fault point aborts. The parent
//! only asserts on what a real crash leaves behind: the collection reopens with
//! the old data, is not poisoned, and a follow-up compaction succeeds.

use std::path::Path;
use std::process::Command;

use simvec::types::{
    CollectionConfig, DistanceMetric, PointId, SearchQuery, VectorData, VectorPoint,
    VectorSpaceConfig,
};
use simvec::LocalVectorEngine;

const CHILD_DIR: &str = "SIMVEC_CRASH_TEST_DIR";
const CHILD_TEST: &str = "crash_child";
const COLLECTION: &str = "c";
const POINTS: u64 = 600;

fn config() -> CollectionConfig {
    let space = VectorSpaceConfig::dense(4, DistanceMetric::Cosine);
    CollectionConfig::with_named(std::collections::BTreeMap::from([("v".to_string(), space)]))
}

fn point(i: u64) -> VectorPoint {
    VectorPoint::with_named(
        i,
        "v",
        VectorData::dense(vec![
            i as f32 + 1.0,
            (i % 11) as f32 + 1.0,
            (i % 5) as f32 + 0.5,
            1.0,
        ]),
    )
    .with_payload_kv("bucket", serde_json::json!(format!("b{}", i % 3)))
}

/// Seed a collection with a reclaimable first generation.
fn seed(dir: &Path) {
    let engine = LocalVectorEngine::open(dir).unwrap();
    engine.create_collection(COLLECTION, &config()).unwrap();
    let points: Vec<VectorPoint> = (0..POINTS).map(point).collect();
    engine.upsert_batch(COLLECTION, &points).unwrap();
    // Rewriting every id tombstones the first generation, so the compaction has
    // slots to reclaim.
    engine.upsert_batch(COLLECTION, &points).unwrap();
}

#[test]
#[ignore = "spawned by the parent test as a crash child"]
fn crash_child() {
    let Ok(dir) = std::env::var(CHILD_DIR) else {
        // Not the child of a crash test: nothing to do.
        return;
    };
    let engine = LocalVectorEngine::open(Path::new(&dir)).unwrap();
    // Aborts inside staging, before the generation publish.
    let _ = engine.compact_collection(COLLECTION);
    panic!("the armed fault point did not fire");
}

#[test]
fn named_compaction_crash_during_stage_keeps_old_generation() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("crash");
    seed(&dir);

    let status = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", CHILD_TEST, "--ignored", "--nocapture"])
        .env(CHILD_DIR, &dir)
        .env("SIMVEC_FAULT", "named_compaction_staged")
        .status()
        .unwrap();
    assert!(
        !status.success(),
        "the child must abort at the staging fault point, got {status:?}"
    );

    // Reopen: the old generation is still the published one.
    let engine = LocalVectorEngine::open(&dir).unwrap();
    assert!(
        engine.maintenance_status(COLLECTION).unwrap().healthy,
        "a crash before the publish must not poison the collection"
    );
    let query = SearchQuery::with_named("v", VectorData::dense(vec![7.0, 3.0, 2.5, 1.0]), 10);
    let results = engine.search(COLLECTION, &query).unwrap();
    assert!(!results.is_empty(), "the old generation must still serve");
    // Every id is still there, with its payload: a staging crash must not lose
    // or half-apply anything.
    for i in 0..POINTS {
        let point = engine
            .get(COLLECTION, &PointId::from(i.to_string()))
            .unwrap()
            .unwrap_or_else(|| panic!("p{i} vanished after the crash"));
        assert_eq!(
            point
                .payload
                .as_ref()
                .and_then(|p| p.get("bucket"))
                .cloned(),
            Some(serde_json::json!(format!("b{}", i % 3)))
        );
    }

    // And the collection remains compactable: the leftover staging directory is
    // ignored rather than treated as the serving generation.
    let reclaimed = engine.compact_collection(COLLECTION).unwrap();
    assert_eq!(
        reclaimed, POINTS,
        "the retry reclaims the whole first generation"
    );
    let status = engine.maintenance_status(COLLECTION).unwrap();
    assert!(status.by_space.get("v").unwrap().live_count == POINTS);
}
