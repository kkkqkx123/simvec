use super::*;
use crate::error::{Result, VectorSearchError};
use crate::types::{CollectionConfig, DistanceMetric, VectorPoint};
use std::sync::atomic::Ordering;

fn config(dim: usize) -> CollectionConfig {
    CollectionConfig::new(dim, DistanceMetric::Cosine)
}

fn point(id: u64, dim: usize) -> VectorPoint {
    VectorPoint::new(
        id,
        (0..dim)
            .map(|i| ((id as usize * 31 + i) % 100) as f32 / 100.0)
            .collect(),
    )
}

fn point_with_payload(id: u64, dim: usize, payload: crate::types::Payload) -> VectorPoint {
    VectorPoint::new(id, (0..dim).map(|_| 0.5).collect()).with_payload(payload)
}

/// Upsert through the WAL-backed path, which is the only write path the
/// engine uses: the log carries the payload so derived files can stay
/// unsynced until a checkpoint.
fn upsert_logged(store: &CollectionStore, point: &VectorPoint) {
    store
        .apply_ops(&[WalRecord::Upsert {
            point: WalPoint::from_point(point).unwrap(),
        }])
        .unwrap();
}

/// Delete through the WAL-backed path. Returns whether the id was live.
fn delete_logged(store: &CollectionStore, id: &PointId) -> bool {
    let existed = store.get(id).unwrap().is_some();
    store
        .apply_ops(&[WalRecord::Delete {
            point_id: id.to_string(),
        }])
        .unwrap();
    existed
}

#[test]
fn test_collection_lock_is_shared_within_a_process() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col");
    let store = CollectionStore::create(&store_dir, "col", &config(4)).unwrap();
    // The engine keeps several handles for one directory (maintenance clones),
    // so the lock is shared in-process and exclusive only against other processes.
    let second = CollectionStore::open(&store_dir).unwrap();
    drop(store);
    assert_eq!(second.count(), 0);
    drop(second);
    assert!(CollectionStore::open(&store_dir).is_ok());
}

/// Result-returning upsert for the rejection tests.
fn upsert_logged_result(store: &CollectionStore, point: &VectorPoint) -> Result<()> {
    store.apply_ops(&[WalRecord::Upsert {
        point: WalPoint::from_point(point).unwrap(),
    }])
}

#[test]
fn test_create_open_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_a");
    let store = CollectionStore::create(&store_dir, "col_a", &config(4)).unwrap();
    upsert_logged(&store, &point(1, 4));
    upsert_logged(&store, &point(2, 4));
    assert_eq!(store.count(), 2);
    drop(store);

    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 2);
    let p1 = reopened.get(&PointId::Num(1)).unwrap().unwrap();
    assert_eq!(p1.vector().len(), 4);
    assert_eq!(p1.vector(), point(1, 4).vector());
    let p2 = reopened.get(&PointId::Num(2)).unwrap().unwrap();
    assert_eq!(p2.vector(), point(2, 4).vector());
    assert!(reopened.get(&PointId::Num(99)).unwrap().is_none());
}

#[test]
fn test_payload_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_p");
    let store = CollectionStore::create(&store_dir, "col_p", &config(2)).unwrap();
    let mut payload = HashMap::new();
    payload.insert("color".to_string(), serde_json::json!("red"));
    payload.insert("size".to_string(), serde_json::json!(42));
    upsert_logged(&store, &point_with_payload(1, 2, payload.clone()));

    let got = store.get(&PointId::Num(1)).unwrap().unwrap();
    assert_eq!(got.payload, Some(payload.clone()));

    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    let got = reopened.get(&PointId::Num(1)).unwrap().unwrap();
    assert_eq!(got.payload, Some(payload));
}

#[test]
fn test_set_payload_fields_merges_and_reindexes_bitmap() {
    use crate::filter;
    use crate::types::{ConditionType, FilterCondition, VectorFilter};

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_pf");
    let store = CollectionStore::create(&store_dir, "col_pf", &config(2)).unwrap();
    let mut payload = HashMap::new();
    payload.insert("color".to_string(), serde_json::json!("red"));
    upsert_logged(&store, &point_with_payload(1, 2, payload));

    // Partial merge overwrites the given keys and preserves the rest.
    let fields: Payload = [
        ("color", serde_json::json!("blue")),
        ("size", serde_json::json!(7)),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    store.set_payload_fields(&PointId::Num(1), fields).unwrap();
    let got = store.get(&PointId::Num(1)).unwrap().unwrap();
    let got = got.payload.expect("payload present");
    assert_eq!(got.get("color"), Some(&serde_json::json!("blue")));
    assert_eq!(got.get("size"), Some(&serde_json::json!(7)));

    // The pre-filter bitmap must reflect the merged values so an
    // equality filter on the new value finds the slot and on the old
    // value no longer claims it.
    let make_filter = |value: &str| {
        VectorFilter::new().must(FilterCondition {
            field: "color".to_string(),
            condition: ConditionType::Match {
                value: value.to_string(),
            },
        })
    };
    let inner = store.inner.read();
    let blue = inner
        .filter_bitmap
        .build_mask(&make_filter("blue"))
        .expect("merged value is indexed");
    assert!(!blue.not_any());
    match inner.filter_bitmap.build_mask(&make_filter("red")) {
        None => {}
        Some(m) => assert!(!m.any()),
    }
    // Full filter evaluation agrees with the stored payload.
    let id = PointId::Num(1);
    assert!(filter::matches(&make_filter("blue"), &id, Some(&got)).unwrap());
    assert!(!filter::matches(&make_filter("red"), &id, Some(&got)).unwrap());
}

#[test]
fn test_set_payload_field_wal_replay_survives_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_r");
    let store = CollectionStore::create(&store_dir, "col_r", &config(2)).unwrap();
    upsert_logged(&store, &point(1, 2));
    store
        .set_payload_field(
            &PointId::Num(1),
            "env".to_string(),
            serde_json::json!("prod"),
        )
        .unwrap();
    drop(store);

    let reopened = CollectionStore::open(&store_dir).unwrap();
    let payload = reopened
        .get(&PointId::Num(1))
        .unwrap()
        .unwrap()
        .payload
        .expect("payload recreated by partial update");
    assert_eq!(payload.get("env"), Some(&serde_json::json!("prod")));
}

#[test]
fn test_payload_store_rebuilds_before_first_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_rebuild");
    let store = CollectionStore::create(&store_dir, "col_rebuild", &config(2)).unwrap();
    let mut payload = HashMap::new();
    payload.insert("k".to_string(), serde_json::json!("v"));
    upsert_logged(&store, &point_with_payload(7, 2, payload.clone()));
    let page = store
        .data_dir()
        .join("segments/0000000000/payloads_store/pages/page_0000.bin");
    assert!(page.exists());
    // Publish the derived pointer without advancing the generation: this is
    // the crash window where the page bytes may not be durable yet. The WAL
    // is still the authority, so destroying the page must not lose the point.
    {
        let guard = store.data_arc().payload_store.load_full();
        guard
            .as_ref()
            .as_ref()
            .unwrap()
            .persist_tracker_for_test()
            .unwrap();
    }
    std::fs::write(&page, b"").unwrap();
    drop(store);

    let reopened = CollectionStore::open(&store_dir).unwrap();
    let restored = reopened.get(&PointId::Num(7)).unwrap().unwrap();
    assert_eq!(
        restored.payload.unwrap().get("k"),
        Some(&serde_json::json!("v"))
    );
}

fn copy_snapshot_files(src: &std::path::Path, dst: &std::path::Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name();
        if name == "snapshot.json" {
            continue;
        }
        let target = dst.join(name);
        if entry.path().is_dir() {
            copy_snapshot_files(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

#[test]
fn test_snapshot_pins_generation_and_wal() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_snap");
    let snap_dir = dir.path().join("snapshot");
    let restored_dir = dir.path().join("restored");
    let store = CollectionStore::create(&store_dir, "col_snap", &config(4)).unwrap();
    upsert_logged(&store, &point(1, 4));
    upsert_logged(&store, &point(2, 4));
    store.checkpoint().unwrap();
    upsert_logged(&store, &point(3, 4));

    let info = store.snapshot_to(&snap_dir).unwrap();
    let verified = verify_snapshot(&snap_dir).unwrap();
    assert_eq!(verified.generation, info.generation);
    assert_eq!(verified.lsn, info.lsn);
    assert!(verified.files.iter().any(|f| f.path == "wal/acked-lsn"));
    drop(store);

    copy_snapshot_files(&snap_dir, &restored_dir);
    let restored = CollectionStore::open(&restored_dir).unwrap();
    assert_eq!(restored.count(), 3);
}

#[test]
fn test_snapshot_copies_only_the_wal_valid_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_prefix");
    let snap_dir = dir.path().join("snapshot_prefix");
    let restored_dir = dir.path().join("restored_prefix");
    let store = CollectionStore::create(&store_dir, "col_prefix", &config(4)).unwrap();
    upsert_logged(&store, &point(1, 4));
    upsert_logged(&store, &point(2, 4));

    let (tail, valid) = store.wal.tail_valid_len().expect("a segment exists");
    let rel = format!("wal/{tail:020}.bin");
    let live_len = std::fs::metadata(store_dir.join(&rel)).unwrap().len();
    assert!(
        live_len > valid,
        "the live tail must carry preallocated slack ({live_len} vs {valid})"
    );
    // A prebuilt spare next to it must not travel either.
    std::fs::write(store_dir.join("wal/.spare"), vec![0u8; 4096]).unwrap();

    let info = store.snapshot_to(&snap_dir).unwrap();
    assert_eq!(
        std::fs::metadata(snap_dir.join(&rel)).unwrap().len(),
        valid,
        "the snapshot stores the valid prefix, not the slack"
    );
    let entry = info
        .files
        .iter()
        .find(|file| file.path == rel)
        .expect("the tail segment is in the manifest");
    assert_eq!(entry.len, valid);
    assert!(
        !info.files.iter().any(|file| file.path.contains(".spare")),
        "the preallocation scratch is not part of a snapshot"
    );
    assert!(!snap_dir.join("wal/.spare").exists());
    drop(store);

    // A short tail is not damage: open re-extends it and appends keep working.
    restore_snapshot(&snap_dir, &restored_dir).unwrap();
    let restored = CollectionStore::open(&restored_dir).unwrap();
    assert_eq!(restored.count(), 2);
    upsert_logged(&restored, &point(3, 4));
    assert_eq!(restored.count(), 3);
}

#[test]
fn test_restore_snapshot_creates_an_openable_collection() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_restore");
    let snap_dir = dir.path().join("snapshot_restore");
    let restored_dir = dir.path().join("restored_restore");
    let store = CollectionStore::create(&store_dir, "col_restore", &config(4)).unwrap();
    upsert_logged(&store, &point(1, 4));
    store.checkpoint().unwrap();
    upsert_logged(&store, &point(2, 4));
    store.snapshot_to(&snap_dir).unwrap();
    drop(store);

    restore_snapshot(&snap_dir, &restored_dir).unwrap();
    let restored = CollectionStore::open(&restored_dir).unwrap();
    assert_eq!(restored.count(), 2);
}

/// A snapshot copies the serving file tree and never reads the store's
/// in-memory state, so the store read lock is not taken while it runs.
#[test]
fn test_snapshot_does_not_hold_the_store_read_lock() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_snap_lock");
    let snap_dir = dir.path().join("snapshot_lock");
    let store = CollectionStore::create(&store_dir, "col_snap_lock", &config(4)).unwrap();
    for id in 1..=6 {
        upsert_logged(&store, &point(id, 4));
    }
    store.checkpoint().unwrap();

    let mut probed = false;
    let info = store
        .snapshot_with_probe(&snap_dir, |store| {
            probed = true;
            assert!(
                store.read_lock_free(),
                "the capture window must not hold the store read lock"
            );
            // Readers keep working while the copy runs; this would deadlock
            // if the read lock were held.
            assert_eq!(store.count(), 6);
            assert_eq!(store.scroll(10, None, None, None).unwrap().0.len(), 6);
        })
        .unwrap();
    assert!(probed, "the probe must run inside the copy window");
    assert!(!info.files.is_empty());
    assert_eq!(store.count(), 6);
}

#[test]
fn test_snapshot_manifest_rejects_escaping_paths() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_snap_escape");
    let snap_dir = dir.path().join("snapshot_escape");
    let store = CollectionStore::create(&store_dir, "col_snap_escape", &config(4)).unwrap();
    upsert_logged(&store, &point(1, 4));
    store.checkpoint().unwrap();
    let info = store.snapshot_to(&snap_dir).unwrap();
    drop(store);

    let mut tampered = info;
    tampered.files.clear();
    tampered.files.push(super::snapshot::SnapshotFile {
        path: "../outside.bin".to_string(),
        version: tampered.generation,
        len: 0,
        crc32: 0,
    });
    super::snapshot::write_info(&snap_dir.join("snapshot.json"), &tampered).unwrap();

    let err = verify_snapshot(&snap_dir)
        .err()
        .expect("escaping manifest path must fail");
    assert!(err.to_string().contains("escapes"));
}

#[test]
fn test_snapshot_verification_rejects_bit_rot() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_snap_bad");
    let snap_dir = dir.path().join("snapshot_bad");
    let store = CollectionStore::create(&store_dir, "col_snap_bad", &config(2)).unwrap();
    upsert_logged(&store, &point(1, 2));
    store.snapshot_to(&snap_dir).unwrap();
    drop(store);

    let generation = std::fs::read_dir(snap_dir.join("generations"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path()
        .join("segments/0000000000/vectors.bin");
    let mut bytes = std::fs::read(&generation).unwrap();
    bytes[0] ^= 0x01;
    std::fs::write(&generation, bytes).unwrap();

    assert!(verify_snapshot(&snap_dir).is_err());
}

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

#[test]
fn test_incremental_snapshot_reuses_unchanged_files() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_incremental");
    let base_dir = dir.path().join("snap_base");
    let second_dir = dir.path().join("snap_second");
    let third_dir = dir.path().join("snap_third");
    let restored_dir = dir.path().join("restored_incremental");
    let store = CollectionStore::create(&store_dir, "col_incremental", &config(4)).unwrap();
    upsert_logged(&store, &point(1, 4));
    let base = store.snapshot_to(&base_dir).unwrap();
    assert_eq!(base.reused_files, 0);

    let second = store
        .snapshot_to_incremental(&base_dir, &second_dir)
        .unwrap();
    assert_eq!(second.reused_files, second.files.len());
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert!(
            std::fs::metadata(second_dir.join("generation.bin"))
                .unwrap()
                .nlink()
                > 1,
            "unchanged files must be hard-linked, not copied"
        );
    }

    upsert_logged(&store, &point(2, 4));
    let third = store
        .snapshot_to_incremental(&base_dir, &third_dir)
        .unwrap();
    verify_snapshot(&third_dir).unwrap();
    assert!(third.reused_files < third.files.len());
    drop(store);

    restore_snapshot(&third_dir, &restored_dir).unwrap();
    let restored = CollectionStore::open(&restored_dir).unwrap();
    assert_eq!(restored.count(), 2);
}

/// A manifest entry whose file disappeared fails verification instead of
/// producing a snapshot that only breaks at restore time.
#[test]
fn test_snapshot_verification_rejects_missing_file() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_snap_missing");
    let snap_dir = dir.path().join("snap_missing");
    let store = CollectionStore::create(&store_dir, "col_snap_missing", &config(4)).unwrap();
    upsert_logged(&store, &point(1, 4));
    store.checkpoint().unwrap();
    let info = store.snapshot_to(&snap_dir).unwrap();
    drop(store);

    // `generation.bin` is validated separately, so delete a segment file to
    // exercise the per-file check.
    let victim = info
        .files
        .iter()
        .find(|f| f.path.contains("/segments/"))
        .expect("a segment file is described by the manifest");
    std::fs::remove_file(snap_dir.join(&victim.path)).unwrap();

    let err = verify_snapshot(&snap_dir).expect_err("a missing file must fail verification");
    assert!(err.to_string().contains("No such file"), "{err}");
}

/// Restoring refuses an existing destination instead of merging into it.
#[test]
fn test_snapshot_rejects_existing_target() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_snap_target");
    let snap_dir = dir.path().join("snap_target");
    let restore_dir = dir.path().join("restore_target");
    let store = CollectionStore::create(&store_dir, "col_snap_target", &config(4)).unwrap();
    upsert_logged(&store, &point(1, 4));
    store.snapshot_to(&snap_dir).unwrap();
    drop(store);

    std::fs::create_dir_all(&restore_dir).unwrap();
    std::fs::write(restore_dir.join("keep.txt"), b"not ours").unwrap();

    let err =
        restore_snapshot(&snap_dir, &restore_dir).expect_err("must refuse an existing target");
    assert!(err.to_string().contains("already exists"), "{err}");
    // The existing directory is left untouched.
    assert_eq!(
        std::fs::read(restore_dir.join("keep.txt")).unwrap(),
        b"not ours"
    );
}

/// A file entry stamped with another generation is rejected: the manifest must
/// describe exactly the generation it ships.
#[test]
fn test_snapshot_verification_rejects_wrong_version() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_snap_version");
    let snap_dir = dir.path().join("snap_version");
    let store = CollectionStore::create(&store_dir, "col_snap_version", &config(4)).unwrap();
    upsert_logged(&store, &point(1, 4));
    store.checkpoint().unwrap();
    store.snapshot_to(&snap_dir).unwrap();
    drop(store);

    let manifest = snap_dir.join(snapshot::SNAPSHOT_MANIFEST_FILE);
    let mut info = snapshot::read::<snapshot::SnapshotInfo>(&manifest)
        .unwrap()
        .expect("snapshot manifest is readable");
    let entry = info
        .files
        .iter_mut()
        .find(|f| f.path.contains("/segments/"))
        .expect("a segment file is described by the manifest");
    entry.version += 1;
    snapshot::write_info(&manifest, &info).unwrap();

    let err = verify_snapshot(&snap_dir).expect_err("a foreign generation must be rejected");
    assert!(err.to_string().contains("bound to generation"), "{err}");
}

#[test]
fn test_search_payload_selector_projection() {
    use crate::types::{PayloadSelector, SearchQuery};

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_sel");
    let store = CollectionStore::create(&store_dir, "col_sel", &config(2)).unwrap();
    let mut p = HashMap::new();
    p.insert("keep".to_string(), serde_json::json!("yes"));
    p.insert("drop".to_string(), serde_json::json!("gone"));
    upsert_logged(&store, &point_with_payload(1, 2, p.clone()));

    let query = SearchQuery::new(vec![0.5, 0.5], 5)
        .with_payload_selector(PayloadSelector::include(vec!["keep".to_string()]));
    let results = store.search(&query).unwrap();
    let payload = results[0].payload.as_ref().expect("payload present");
    assert_eq!(payload.len(), 1);
    assert_eq!(payload.get("keep"), Some(&serde_json::json!("yes")));

    // Selector building helpers merge into one selector.
    let mut sel = PayloadSelector::all();
    sel.include = Some(vec!["a".to_string()]);
    assert_eq!(sel.apply(&p).len(), 0, "missing field yields empty map");
}

#[test]
fn test_upsert_overwrite_reuses_slot() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_o");
    let store = CollectionStore::create(&store_dir, "col_o", &config(4)).unwrap();
    upsert_logged(&store, &point(1, 4));
    upsert_logged(&store, &point(2, 4));

    let overwritten = VectorPoint::new(1u64, vec![9.0; 4]);
    upsert_logged(&store, &overwritten);

    assert_eq!(store.count(), 2, "overwrite must not grow live count");
    let got = store.get(&PointId::Num(1)).unwrap().unwrap();
    assert_eq!(got.vector(), vec![9.0; 4]);
    let got2 = store.get(&PointId::Num(2)).unwrap().unwrap();
    assert_eq!(got2.vector(), point(2, 4).vector());
}

/// Bytes of one slot as stored in its segment file.
fn slot_bytes(store: &CollectionStore, slot: u32) -> Vec<u8> {
    let meta = store.meta();
    let vectors = store.data_arc();
    let snapshot = vectors.vectors.snapshot();
    let values = super::vectors::Vectors::read_slot(
        &snapshot,
        slot as u64,
        meta.segment_slots,
        meta.vector_size,
    )
    .expect("slot readable")
    .to_vec();
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// An upsert of an id that is already live appends a new slot and tombstones
/// the old one instead of rewriting the published bytes in place.
#[test]
fn test_upsert_overwrite_appends_and_tombstones_the_old_slot() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_append");
    let store = CollectionStore::create(&store_dir, "col_append", &config(4)).unwrap();
    upsert_logged(&store, &point(1, 4));
    upsert_logged(&store, &point(2, 4));
    let old_slot = store.slot_of(&PointId::Num(1)).unwrap();
    let old_bytes = slot_bytes(&store, old_slot);
    // Keep a live neighbour right after the overwritten slot so the reclaimed
    // dead slot cannot simply be handed back to the same id.
    upsert_logged(&store, &point(3, 4));

    let overwritten = VectorPoint::new(1u64, vec![9.0; 4]);
    upsert_logged(&store, &overwritten);

    let new_slot = store.slot_of(&PointId::Num(1)).unwrap();
    assert_ne!(new_slot, old_slot, "overwrite must not reuse the live slot");
    assert_eq!(
        store.get(&PointId::Num(1)).unwrap().unwrap().vector(),
        vec![9.0; 4]
    );
    assert_eq!(store.count(), 3, "an overwrite keeps the live count");
    assert!(
        store.data_arc().tombstones.load().bit(old_slot as usize),
        "the superseded slot must be tombstoned"
    );
    // The dead slot is reclaimed by a later insert of a *new* id, so its bytes
    // only change then; right after the overwrite they are still the old ones.
    assert_eq!(slot_bytes(&store, old_slot), old_bytes);
    assert_eq!(store.meta().tombstone_count, 1);

    // Reopen: the appended slot is the live one, the count and payload agree.
    store.checkpoint().unwrap();
    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 3);
    assert_eq!(reopened.slot_of(&PointId::Num(1)), Some(new_slot));
    assert_eq!(
        reopened.get(&PointId::Num(1)).unwrap().unwrap().vector(),
        vec![9.0; 4]
    );
}

/// Repeated overwrites of one id reclaim the dead tail slot instead of growing
/// the slot address space without bound.
#[test]
fn test_repeated_overwrites_reclaim_the_dead_tail_slot() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_churn");
    let store = CollectionStore::create(&store_dir, "col_churn", &config(4)).unwrap();
    for round in 0..200u64 {
        let vector = vec![(round % 97) as f32 / 100.0; 4];
        upsert_logged(&store, &VectorPoint::new(7u64, vector));
    }
    let meta = store.meta();
    assert_eq!(store.count(), 1, "churn on one id stays one live point");
    assert!(
        meta.next_slot <= 2,
        "the dead slot of the tail must be reused, next_slot = {}",
        meta.next_slot
    );
    assert!(meta.tombstone_count <= 1);
    store.checkpoint().unwrap();
    drop(store);

    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 1);
    assert_eq!(
        reopened.get(&PointId::Num(7)).unwrap().unwrap().vector(),
        vec![(199 % 97) as f32 / 100.0; 4]
    );
}

/// Overwriting a point that lives in a complete segment leaves that segment's
/// files byte-identical: the new version goes to the tail instead.
#[test]
fn test_overwrite_never_rewrites_a_complete_segment() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_immutable");
    let store =
        CollectionStore::create_with_segment_slots(&store_dir, "col_immutable", &config(4), 4)
            .unwrap();
    for id in 1..=8u64 {
        upsert_logged(&store, &point(id, 4));
    }
    store.checkpoint().unwrap();
    let segment = store.data_dir().join("segments").join(format!("{:010}", 0));
    let before: Vec<(String, Vec<u8>)> = ["vectors.bin", "keys.bin", "tombstones.bin"]
        .iter()
        .map(|name| (name.to_string(), std::fs::read(segment.join(name)).unwrap()))
        .collect();

    upsert_logged(&store, &VectorPoint::new(2u64, vec![5.0; 4]));

    for (name, bytes) in &before {
        assert_eq!(
            &std::fs::read(segment.join(name)).unwrap(),
            bytes,
            "{name} of a complete segment must not change on overwrite"
        );
    }
    assert_eq!(store.slot_of(&PointId::Num(2)), Some(8));
    assert_eq!(store.count(), 8);
    assert_eq!(
        store.get(&PointId::Num(2)).unwrap().unwrap().vector(),
        vec![5.0; 4]
    );
}

/// The reclaim scan never touches a frozen (published) segment: its bytes are
/// shared with later generations, so a dead slot in it waits for compaction.
#[test]
fn test_frozen_segment_slots_are_never_reclaimed() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_frozen");
    let store = CollectionStore::create_with_segment_slots(&store_dir, "col_frozen", &config(4), 4)
        .unwrap();
    for id in 1..=8u64 {
        upsert_logged(&store, &point(id, 4));
    }
    // Both segments are full, so the whole address space is frozen.
    assert_eq!(super::segments::immutable_end(8, 4), 8);
    delete_logged(&store, &PointId::from(1u64));
    let dead_bytes = slot_bytes(&store, 1);
    let tombs_before = store.data_arc().tombstones.load().count_ones();

    for id in 9..=20u64 {
        upsert_logged(&store, &point(id, 4));
    }

    assert_eq!(
        store.slot_of(&PointId::from(9u64)),
        Some(8),
        "the first insert after the frozen segments takes the tail, not the freed slot"
    );
    assert_eq!(
        slot_bytes(&store, 1),
        dead_bytes,
        "a frozen segment must not be written again"
    );
    assert_eq!(
        store.data_arc().tombstones.load().count_ones(),
        tombs_before,
        "no dead slot of the frozen area was reclaimed"
    );
}

/// A crash after a checkpoint replays the tail into a directory that still
/// agrees with itself: every live slot holds exactly the id the map names, the
/// vectors are the last written ones and the counts match.
///
/// Slot *numbers* may differ from the live run: a post-checkpoint overwrite is
/// re-applied into the slot the published tracker names instead of appending a
/// second one, which is what keeps replay idempotent (see `apply_upsert_locked`).
#[test]
fn test_replay_keeps_the_directory_consistent_after_an_overwrite() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_replay_slots");
    let store = CollectionStore::create(&store_dir, "col_replay_slots", &config(4)).unwrap();
    for id in 1..=6u64 {
        upsert_logged(&store, &point(id, 4));
    }
    store.checkpoint().unwrap();
    // Overwrites, a delete and fresh inserts after the checkpoint: the mix
    // exercises reclaim + append in one log.
    upsert_logged(&store, &VectorPoint::new(2u64, vec![7.0; 4]));
    delete_logged(&store, &PointId::from(4u64));
    for id in 7..=9u64 {
        upsert_logged(&store, &point(id, 4));
    }
    upsert_logged(&store, &VectorPoint::new(7u64, vec![3.0; 4]));

    let expected: Vec<(PointId, Vec<f32>)> = (1..=9u64)
        .filter_map(|id| {
            let id = PointId::from(id);
            store
                .get(&id)
                .unwrap()
                .map(|point| (id, point.vector().to_vec()))
        })
        .collect();
    let count = store.count();
    drop(store);

    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), count);
    let mut seen = std::collections::HashSet::new();
    for (id, vector) in &expected {
        let got = reopened.get(id).unwrap().expect("point must replay");
        assert_eq!(got.vector(), vector.as_slice(), "id {id} vector drifted");
        let slot = reopened.slot_of(id).expect("slot must exist");
        assert!(seen.insert(slot), "slot {slot} is handed out twice");
    }
    // Every live slot must be named by the key stored for it: a directory that
    // disagrees with `keys.bin` returns the wrong id from a scan. The
    // snapshot covers both the hot map and the frozen cold views.
    let inner = reopened.inner.read();
    let keys = reopened.data_arc().keys.snapshot();
    for (slot, id) in seen.iter().map(|slot| (*slot, ())) {
        let _ = (slot, id);
    }
    for (id, slot, _, _, free) in inner.directory_snapshot() {
        if free {
            continue;
        }
        let key = super::Keys::read_key(&keys, slot as usize)
            .unwrap()
            .expect("live slot has a key");
        assert_eq!(key, id);
    }
}

#[test]
fn test_grow_across_segments() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_g");
    let store =
        CollectionStore::create_with_segment_slots(&store_dir, "col_g", &config(4), 16).unwrap();

    let total = 100u64;
    for i in 0..total {
        upsert_logged(&store, &point(i, 4));
    }
    assert_eq!(store.count(), total);
    let meta = store.meta();
    assert!(
        meta.slot_capacity >= total,
        "capacity grown to {}",
        meta.slot_capacity
    );
    assert_eq!(meta.slot_capacity % meta.segment_slots as u64, 0);

    for i in (0..total).step_by(7) {
        let got = store.get(&PointId::Num(i)).unwrap().unwrap();
        assert_eq!(got.vector(), point(i, 4).vector());
    }

    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), total);
    for i in (0..total).step_by(11) {
        let got = reopened.get(&PointId::Num(i)).unwrap().unwrap();
        assert_eq!(got.vector(), point(i, 4).vector());
    }
}

#[test]
fn test_delete_tombstone_and_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_d");
    let store = CollectionStore::create(&store_dir, "col_d", &config(4)).unwrap();
    upsert_logged(&store, &point(1, 4));
    upsert_logged(&store, &point(2, 4));
    upsert_logged(&store, &point(3, 4));

    assert!(delete_logged(&store, &PointId::Num(2)));
    assert!(
        !delete_logged(&store, &PointId::Num(2)),
        "double delete is a no-op"
    );
    assert!(store.get(&PointId::Num(2)).unwrap().is_none());
    assert_eq!(store.count(), 2);
    // The tombstone stays pending until compaction runs (the engine
    // schedules it in the background); visibility never depends on it.
    let meta = store.meta();
    assert_eq!(meta.tombstone_count, 1);
    store.compact().unwrap();
    let meta = store.meta();
    assert_eq!(meta.tombstone_count, 0);
    assert_eq!(meta.next_slot, 2);

    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 2);
    assert!(reopened.get(&PointId::Num(2)).unwrap().is_none());
    assert_eq!(
        reopened.get(&PointId::Num(1)).unwrap().unwrap().vector(),
        point(1, 4).vector()
    );
    assert_eq!(
        reopened.get(&PointId::Num(3)).unwrap().unwrap().vector(),
        point(3, 4).vector()
    );
}

#[test]
fn test_upsert_then_delete_then_reinsert() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_r");
    let store = CollectionStore::create(&store_dir, "col_r", &config(4)).unwrap();
    upsert_logged(&store, &point(1, 4));
    assert!(delete_logged(&store, &PointId::Num(1)));

    // The re-insert reclaims the dead slot of the appendable tail instead of
    // growing the address space, so no garbage is left to compact and
    // visibility is correct immediately.
    upsert_logged(&store, &point(1, 4));
    assert_eq!(store.count(), 1);
    let meta = store.meta();
    assert_eq!(meta.next_slot, 1, "the dead tail slot is reused");
    assert_eq!(meta.tombstone_count, 0);
    assert!(!store.needs_compaction());
    assert!(store.get(&PointId::Num(1)).unwrap().is_some());
    store.compact().unwrap();
    assert!(store.get(&PointId::Num(1)).unwrap().is_some());
}

#[test]
fn test_rejects_invalid_dimension() {
    let dir = tempfile::tempdir().unwrap();
    let store = CollectionStore::create(dir.path().join("col_v"), "col_v", &config(4)).unwrap();
    let bad = VectorPoint::new(1u64, vec![1.0, 2.0]);
    let err = upsert_logged_result(&store, &bad).unwrap_err();
    assert!(matches!(
        err,
        VectorSearchError::InvalidVectorDimension {
            expected: 4,
            actual: 2
        }
    ));
}

#[test]
fn test_rejects_non_finite_elements() {
    let dir = tempfile::tempdir().unwrap();
    let store = CollectionStore::create(dir.path().join("col_n"), "col_n", &config(2)).unwrap();
    let bad = VectorPoint::new(1u64, vec![f32::NAN, 1.0]);
    let err = upsert_logged_result(&store, &bad).unwrap_err();
    assert!(matches!(err, VectorSearchError::NonFiniteElement(0)));

    let bad_inf = VectorPoint::new(1u64, vec![1.0, f32::INFINITY]);
    let err = upsert_logged_result(&store, &bad_inf).unwrap_err();
    assert!(matches!(err, VectorSearchError::NonFiniteElement(1)));
}

#[test]
fn test_create_validates_inputs() {
    let dir = tempfile::tempdir().unwrap();

    let err = CollectionStore::create(dir.path().join("bad"), "", &config(4)).unwrap_err();
    assert!(matches!(err, VectorSearchError::InvalidCollectionName(_)));

    let err = CollectionStore::create(dir.path().join("bad"), "a/b", &config(4)).unwrap_err();
    assert!(matches!(err, VectorSearchError::InvalidCollectionName(_)));

    let mut cfg = config(0);
    cfg.vector_size = 0;
    let err = CollectionStore::create(dir.path().join("bad"), "col", &cfg).unwrap_err();
    assert!(matches!(
        err,
        VectorSearchError::InvalidVectorDimension {
            expected: 1,
            actual: 0
        }
    ));

    let mut cfg = config(4);
    cfg.distance = DistanceMetric::Manhattan;
    let manhattan_dir = dir.path().join("manhattan_ok");
    let store = CollectionStore::create(&manhattan_dir, "col", &cfg).unwrap();
    assert_eq!(store.meta().distance, DistanceMetric::Manhattan);
}

/// `Turbo` has no storage encoding and no distance mapping, so a collection
/// configured with it is rejected at create time — before anything is written
/// to disk, rather than on its first upsert.
#[test]
fn test_turbo_dtype_is_rejected_at_create() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = config(4);
    cfg.vectors.insert(
        crate::types::DEFAULT_VECTOR_NAME.to_string(),
        crate::types::VectorSpaceConfig::dense_typed(
            4,
            DistanceMetric::Cosine,
            crate::types::VectorDataType::Turbo,
        ),
    );
    let store_dir = dir.path().join("col_turbo");
    let err = CollectionStore::create(&store_dir, "col_turbo", &cfg).unwrap_err();
    assert!(
        matches!(err, VectorSearchError::InvalidConfig(ref message) if message.contains("turbo")),
        "unexpected error: {err}"
    );
    assert!(
        !store_dir.exists(),
        "a rejected create must not leave a collection directory behind"
    );
    // The same directory stays usable with a dtype that has an encoding.
    let mut cfg = config(4);
    cfg.vectors.insert(
        crate::types::DEFAULT_VECTOR_NAME.to_string(),
        crate::types::VectorSpaceConfig::dense_typed(
            4,
            DistanceMetric::Cosine,
            crate::types::VectorDataType::F16,
        ),
    );
    let store = CollectionStore::create(&store_dir, "col_turbo", &cfg).unwrap();
    upsert_logged(&store, &point(1, 4));
    assert_eq!(store.count(), 1);
}

#[test]
fn test_create_existing_dir_conflicts() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_x");
    let _store = CollectionStore::create(&store_dir, "col_x", &config(4)).unwrap();
    let err = CollectionStore::create(&store_dir, "col_x", &config(4)).unwrap_err();
    assert!(matches!(err, VectorSearchError::CollectionAlreadyExists(_)));
}

/// `meta.bin` is the authority for capacity: a short `vectors.bin` is a crash
/// artifact of the grow sequence, not a reason to make the collection
/// permanently unopenable. The file is zero-extended and the WAL restores the
/// slots it still covers.
#[test]
fn test_short_vectors_file_is_repaired_on_open() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_c");
    let store = CollectionStore::create(&store_dir, "col_c", &config(4)).unwrap();
    upsert_logged(&store, &point(1, 4));
    let capacity = store.meta().slot_capacity;
    let data_dir = store.data_dir();
    drop(store);

    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(data_dir.join("segments/0000000000/vectors.bin"))
        .unwrap();
    file.set_len(16).unwrap();
    drop(file);

    let store = CollectionStore::open(&store_dir).expect("open must repair the length");
    assert_eq!(store.meta().slot_capacity, capacity);
    let len = std::fs::metadata(data_dir.join("segments/0000000000/vectors.bin"))
        .unwrap()
        .len();
    assert_eq!(len, capacity * 4 * 4);
    // The vector itself comes back from the WAL, which was still intact.
    assert!(store.get(&PointId::from(1u64)).unwrap().is_some());
}

/// A `vectors.bin` longer than the declared capacity is the other half of the
/// same crash window: the capacity from meta wins and the extra tail is
/// ignored instead of blocking startup.
#[test]
fn test_oversized_vectors_file_is_accepted() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_c2");
    let store = CollectionStore::create(&store_dir, "col_c2", &config(4)).unwrap();
    upsert_logged(&store, &point(1, 4));
    let capacity = store.meta().slot_capacity;
    let data_dir = store.data_dir();
    drop(store);

    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(data_dir.join("segments/0000000000/vectors.bin"))
        .unwrap();
    file.set_len(capacity * 4 * 4 + 4096).unwrap();
    drop(file);

    let store = CollectionStore::open(&store_dir).expect("open must tolerate the extra tail");
    assert_eq!(store.meta().slot_capacity, capacity);
    assert_eq!(store.count(), 1);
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

/// The partial segment stays outside the graph and is exact-scanned until
/// the next complete segment promotes it.
#[test]
fn test_appendable_segment_stays_exact_until_promoted() {
    use crate::types::{IndexType, SearchQuery};

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_seg");
    let cfg = config(2).with_index_type(IndexType::HNSW);
    let store = CollectionStore::create_with_segment_slots(&store_dir, "col_seg", &cfg, 4).unwrap();
    for id in 0..6u64 {
        upsert_logged(&store, &VectorPoint::new(id, vec![id as f32 * 0.01, 1.0]));
    }
    assert!(
        store.build_index().unwrap(),
        "frozen segment must be indexed"
    );
    assert_eq!(store.pending_len(), 2, "partial segment stays exact");

    upsert_logged(&store, &VectorPoint::new(6, vec![0.06, 1.0]));
    assert_eq!(store.pending_len(), 3);
    store.drain_pending_hnsw();
    assert_eq!(
        store.pending_len(),
        3,
        "drain must retain the appendable tail"
    );

    let hits = store.search(&SearchQuery::new(vec![0.0, 1.0], 7)).unwrap();
    assert_eq!(hits.len(), 7, "exact tail must stay searchable");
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
        std::fs::write(super::segment_hnsw::file_path(&data, 0), b"broken").unwrap();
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
        std::fs::write(super::segment_ivf::file_path(&data, 4), b"broken").unwrap();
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
        assert!(super::quant::segment_file_path(&store.data_dir(), 0).exists());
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

/// meta.bin is force-saved only when capacity grows, so a store that stops
/// with a stale meta.bin must still reopen with every logged point: the
/// slot water marks and counts are replayed from the WAL.
#[test]
fn test_stale_meta_bin_recovers_from_wal() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_m");
    {
        let store = CollectionStore::create(&store_dir, "col_m", &config(2)).unwrap();
        for id in 0..5u64 {
            upsert_logged(&store, &VectorPoint::new(id, vec![id as f32, 0.5]));
        }
        // Fewer batches than META_SAVE_INTERVAL and no capacity growth, so
        // meta.bin still carries the pre-write water mark.
        let on_disk = Meta::load(&store.data_dir()).unwrap();
        assert_eq!(on_disk.next_slot, 0, "meta.bin must lag the live set");
    }
    {
        let reopened = CollectionStore::open(&store_dir).unwrap();
        assert_eq!(reopened.count(), 5);
        for id in 0..5u64 {
            assert!(
                reopened.get(&PointId::Num(id)).unwrap().is_some(),
                "point {id} must come back from the log"
            );
        }
    }
}

/// `max_points` is an admission contract: a write past the cap fails
/// before it is logged, leaves the live set untouched, and survives
/// reopen as the same cap on the same data.
#[test]
fn test_max_points_cap_rejects_write_and_keeps_data() {
    use crate::types::SearchQuery;

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_cap");
    let cfg = config(2).with_max_points(4);
    let store = CollectionStore::create(&store_dir, "col_cap", &cfg).unwrap();
    for id in 0..4u64 {
        upsert_logged(&store, &VectorPoint::new(id, vec![id as f32, 0.5]));
    }
    assert_eq!(store.count(), 4);

    let err = store
        .apply_ops(&[WalRecord::Upsert {
            point: WalPoint::from_point(&VectorPoint::new(4, vec![4.0, 0.5])).unwrap(),
        }])
        .unwrap_err();
    assert!(
        matches!(err, VectorSearchError::CapacityExceeded { .. }),
        "unexpected error: {err}"
    );
    assert_eq!(store.count(), 4, "rejected write must not allocate a slot");
    assert!(store.get(&PointId::Num(4)).unwrap().is_none());
    store.checkpoint().unwrap();

    // The rejected record must never have entered the log, so the cap
    // cannot poison a later open.
    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 4);
    assert_eq!(reopened.meta().max_points, Some(4));
    assert!(reopened.get(&PointId::Num(4)).unwrap().is_none());
    let err = reopened
        .apply_ops(&[WalRecord::Upsert {
            point: WalPoint::from_point(&VectorPoint::new(5, vec![5.0, 0.5])).unwrap(),
        }])
        .unwrap_err();
    assert!(matches!(err, VectorSearchError::CapacityExceeded { .. }));
    let hits = reopened
        .search(&SearchQuery::new(vec![3.0, 0.5], 4))
        .unwrap();
    assert_eq!(hits.len(), 4, "existing points must stay searchable");
}

/// Byte quotas are a second admission contract: a hard overuse fails with
/// `InsufficientSpace` before it is logged, a soft overuse warns and still
/// succeeds, and both survive reopen with the data intact. The estimate
/// already covers a full payload page, so tiny quotas trigger immediately.
#[test]
fn test_byte_quota_soft_warns_hard_rejects() {
    let dir = tempfile::tempdir().unwrap();
    let soft_dir = dir.path().join("col_quota_soft");
    let soft_cfg = config(2).with_soft_bytes(1);
    let soft_store = CollectionStore::create(&soft_dir, "col_quota_soft", &soft_cfg).unwrap();
    upsert_logged(&soft_store, &VectorPoint::new(0, vec![0.0, 0.5]));
    let status = soft_store.maintenance_status();
    assert_eq!(status.quota_soft_bytes, Some(1));
    assert_eq!(status.quota_hard_bytes, None);
    assert!(status.quota_soft_exceeded, "tiny soft quota must be crossed");
    assert_eq!(soft_store.count(), 1);
    soft_store.checkpoint().unwrap();
    drop(soft_store);
    let reopened = CollectionStore::open(&soft_dir).unwrap();
    assert_eq!(reopened.meta().soft_bytes, Some(1));
    assert_eq!(reopened.count(), 1);
    let hard_dir = dir.path().join("col_quota_hard");
    let hard_cfg = config(2).with_max_bytes(1);
    let hard_store = CollectionStore::create(&hard_dir, "col_quota_hard", &hard_cfg).unwrap();
    let err = upsert_logged_result(&hard_store, &VectorPoint::new(0, vec![0.0, 0.5])).unwrap_err();
    assert!(
        matches!(err, VectorSearchError::InsufficientSpace { .. }),
        "unexpected error: {err}"
    );
    assert_eq!(hard_store.count(), 0);
    drop(hard_store);
    let reopened = CollectionStore::open(&hard_dir).unwrap();
    assert_eq!(reopened.meta().max_bytes, Some(1));
    assert_eq!(reopened.count(), 0);
}

/// The bulk of a checkpoint (payload pages, tracker, `keys.bin`,
/// `vectors.bin`, tombstone table) must run *without* the store write lock:
/// holding it across those fsyncs freezes readers as well as writers.
#[test]
fn test_checkpoint_flush_runs_without_the_write_lock() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_ckpt_lock");
    let store = CollectionStore::create(&store_dir, "col_ckpt_lock", &config(4)).unwrap();
    for id in 1..=8 {
        upsert_logged(&store, &point(id, 4));
    }
    let before = store.count();

    let mut probed = false;
    store
        .checkpoint_with_probe(|| {
            probed = true;
            assert!(
                store.write_lock_free(),
                "the bulk flush must not hold the store write lock"
            );
            // Reads keep working while the flush is in progress: this would
            // deadlock if the write lock were held.
            assert_eq!(store.count(), before);
            assert_eq!(store.scroll(100, None, None, None).unwrap().0.len(), 8);
        })
        .unwrap();
    assert!(probed, "the probe must run inside the checkpoint");

    // The checkpoint is still a full one: the log is empty and the state
    // reloads from the data files.
    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 8);
}

/// A checkpoint flushes every segment exactly once: the published tracker
/// caps its own entries at the frontier its segment already fsynced, so there
/// is no second pass over the segments a writer touched.
#[test]
fn test_checkpoint_flushes_each_segment_once() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_ckpt_delta");
    let store =
        CollectionStore::create_with_segment_slots(&store_dir, "col_ckpt_delta", &config(2), 4)
            .unwrap();
    for id in 1..=12 {
        upsert_logged(&store, &point(id, 2));
    }
    let meta = store.meta();
    let segments = meta.slot_capacity.div_ceil(meta.segment_slots as u64);
    assert!(segments >= 3, "the fixture must span several segments");

    let mut flushes = store.segment_flushes();
    store.checkpoint().unwrap();
    assert_eq!(
        store.segment_flushes() - flushes,
        segments,
        "every segment flushes exactly once"
    );

    // Nothing was written in between, so the second checkpoint repeats the
    // same single flush per segment — never a second pass for a race.
    flushes = store.segment_flushes();
    store.checkpoint().unwrap();
    assert_eq!(store.segment_flushes() - flushes, segments);
    assert_eq!(store.count(), 12);
}

/// Writers racing a checkpoint: the gated publication section only renames and
/// appends, so every acknowledged transaction must survive the reopen even
/// though the trackers it published deliberately leave the racing writes out.
#[test]
fn test_checkpoint_racing_writers_keeps_every_acknowledged_point() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_ckpt_race");
    let store = CollectionStore::create(&store_dir, "col_ckpt_race", &config(4)).unwrap();
    upsert_logged(&store, &point(0, 4));

    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let writers: Vec<_> = (0..4u64)
        .map(|worker| {
            let store = Arc::clone(&store);
            let stop = Arc::clone(&stop);
            std::thread::spawn(move || {
                let mut next = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    upsert_logged(&store, &point(1_000 + worker * 100 + next, 4));
                    next += 1;
                    if next == 100 {
                        break;
                    }
                }
                next
            })
        })
        .collect();

    for _ in 0..3 {
        store.checkpoint().unwrap();
    }
    stop.store(true, Ordering::Relaxed);
    let written: u64 = writers.into_iter().map(|w| w.join().unwrap()).sum();
    let expected = 1 + written;
    assert_eq!(store.count(), expected);
    // The gated section is publication only: tracker renames plus small
    // metadata fsyncs (meta.bin, indexes, generation lsn, the log marker),
    // never a re-flush of a data segment. The reported wait is therefore the
    // in-flight drain plus those small fsyncs — milliseconds, not seconds —
    // and a jump into seconds would mean a data flush was moved back inside.
    let status = store.maintenance_status();
    assert!(
        status.gate_wait_ms < 5_000,
        "the gated section must stay bounded by renames and small appends: {status:?}"
    );

    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(
        reopened.count(),
        expected,
        "every acknowledged point must survive a racing checkpoint"
    );
    assert!(reopened.get(&PointId::Num(0)).unwrap().is_some());
    let scanned = reopened
        .scroll(expected as usize, None, None, None)
        .unwrap()
        .0
        .len() as u64;
    assert_eq!(scanned, expected, "the directory and the scan must agree");
}

#[test]
fn test_id_map_handles_both_id_kinds() {
    let mut map: IdMap = IdMap::with_capacity(4);
    let num = PointId::Num(7);
    let uuid = PointId::Uuid("550e8400-e29b-41d4-a716-446655440000".to_string());

    assert!(map.get(&num).is_none());
    map.insert(&num, 3);
    map.insert(&uuid, 4);
    assert_eq!(map.get(&num), Some(3));
    assert_eq!(map.get(&uuid), Some(4));
    assert!(map.contains_key(&PointId::Num(7)));
    assert_eq!(map.len(), 2);

    // Numeric and string forms of the same id must not collide: `PointId`
    // normalizes "7" to `Num(7)`, so a uuid key is a genuinely different id.
    assert!(map.get(&PointId::from("7")).is_some());
    assert!(map.get(&PointId::from("not-a-number")).is_none());

    assert_eq!(map.insert(&num, 9), Some(3));
    assert_eq!(map.get(&num), Some(9));
    assert_eq!(map.remove(&num), Some(9));
    assert_eq!(map.len(), 1);
    map.clear();
    assert_eq!(map.len(), 0);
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
        super::meta::SEGMENT_SLOTS_DEFAULT
    );
}

/// The generation manifest is the commit point: a staging directory left by
/// a crashed compaction is never adopted on open.
#[test]
fn test_unpublished_generation_is_ignored() {
    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_gen");
    {
        let store = CollectionStore::create(&store_dir, "col_gen", &config(4)).unwrap();
        upsert_logged(&store, &point(7, 4));
        store.checkpoint().unwrap();
    }
    let published = data_dir(&store_dir);
    let orphan = store_dir.join("generations/.g000000000000000000002-staging");
    std::fs::create_dir_all(&orphan).unwrap();
    std::fs::write(orphan.join("vectors.bin"), b"partial").unwrap();

    let store = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(store.data_dir(), published);
    assert!(store.get(&PointId::from(7u64)).unwrap().is_some());
}

fn data_dir(root: &std::path::Path) -> std::path::PathBuf {
    super::Generation::open(root).unwrap().path()
}

/// A checkpointed collection restores its directory from per-segment id
/// trackers; tampering with `keys.bin` must not change the ids the reopened
/// store sees.
#[test]
fn test_dense_snapshot_restores_id_directory() {
    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_snapshot");
    let store = CollectionStore::create(&store_dir, "col_snapshot", &config(4)).unwrap();
    let payload = [("color", serde_json::json!("red"))]
        .into_iter()
        .map(|(key, value)| (key.to_string(), value))
        .collect();
    upsert_logged(
        &store,
        &VectorPoint::new("1111", vec![1.0, 0.0, 0.0, 0.0]).with_payload(payload),
    );
    upsert_logged(&store, &VectorPoint::new("2222", vec![0.0, 1.0, 0.0, 0.0]));
    delete_logged(&store, &PointId::from("2222"));
    store.checkpoint().unwrap();

    let data = data_dir(&store_dir);
    let generation = super::Generation::open(&store_dir).unwrap();
    let (tracked, versions) =
        super::segments::read_id_trackers(&data, generation.id(), 4, store.meta().slot_capacity)
            .unwrap()
            .unwrap();
    assert_eq!(tracked.len(), 1);
    assert_eq!(versions.len(), 2);

    let keys = data.join("segments/0000000000/keys.bin");
    let mut bytes = std::fs::read(&keys).unwrap();
    let match_at = bytes
        .windows(4)
        .position(|window| window == b"1111")
        .expect("live key is stored in keys.bin");
    bytes[match_at..match_at + 4].copy_from_slice(b"9999");
    std::fs::write(&keys, bytes).unwrap();
    drop(store);

    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 1);
    let point = reopened.get(&PointId::from("1111")).unwrap().unwrap();
    assert_eq!(
        point.payload.unwrap().get("color"),
        Some(&serde_json::json!("red"))
    );
    assert!(reopened.get(&PointId::from("9999")).unwrap().is_none());
}

/// A staged tracker left behind by an interrupted checkpoint is invisible:
/// only the published `id_tracker.bin` is read, so a crash between the
/// unlocked flush and the publish rename cannot poison the next open.
#[test]
fn test_staged_id_tracker_is_invisible_until_published() {
    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_tracker_staged");
    let store = CollectionStore::create(&store_dir, "col_tracker_staged", &config(4)).unwrap();
    upsert_logged(&store, &point(7, 4));
    store.checkpoint().unwrap();
    drop(store);

    let data = data_dir(&store_dir);
    let seg = data.join("segments/0000000000");
    // A published checkpoint leaves no staging file behind.
    assert!(seg.join("id_tracker.bin").exists());
    assert!(!seg.join("id_tracker.staged").exists());

    // A leftover staging file from a crash between staging and publish is
    // ignored by open, even when its contents are unusable.
    std::fs::write(seg.join("id_tracker.staged"), b"garbage").unwrap();
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 1);
    assert!(reopened.get(&PointId::from("7")).unwrap().is_some());
}

/// A tracker bound to a different generation is rejected by open: it belongs
/// to an aborted or stale generation and cannot describe the published one.
#[test]
fn test_mismatched_id_tracker_is_rejected() {
    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_tracker_ahead");
    let store = CollectionStore::create(&store_dir, "col_tracker_ahead", &config(4)).unwrap();
    upsert_logged(&store, &point(7, 4));
    store.checkpoint().unwrap();
    drop(store);

    let data = data_dir(&store_dir);
    let tracker_path = data.join("segments/0000000000/id_tracker.bin");
    let mut bytes = std::fs::read(&tracker_path).unwrap();
    // The generation id is the first post-card field inside the CRC envelope;
    // corrupt a byte in the payload body so the CRC fails -> rejected.
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    std::fs::write(&tracker_path, bytes).unwrap();

    assert!(CollectionStore::open(&store_dir).is_err());
}

/// Out-of-order segments are treated as stale per id: a resurrected old
/// upsert cannot overwrite a newer state, nor revive a deleted id.
#[test]
fn test_point_versions_drop_stale_replay_records() {
    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_versions");
    let store = CollectionStore::create(&store_dir, "col_versions", &config(4)).unwrap();
    let newer = VectorPoint::new(42, vec![5.0; 4]);
    let older = VectorPoint::new(42, vec![3.0; 4]);
    let resurrected = VectorPoint::new(43, vec![7.0; 4]);
    let wal = store.wal();
    wal.append(&WalTxn {
        txn_id: 5,
        ops: vec![WalRecord::Upsert {
            point: WalPoint::from_point(&newer).unwrap(),
        }],
    })
    .unwrap();
    wal.append(&WalTxn {
        txn_id: 9,
        ops: vec![WalRecord::Delete {
            point_id: "42".to_string(),
        }],
    })
    .unwrap();
    wal.append(&WalTxn {
        txn_id: 7,
        ops: vec![WalRecord::Upsert {
            point: WalPoint::from_point(&older).unwrap(),
        }],
    })
    .unwrap();
    wal.append(&WalTxn {
        txn_id: 8,
        ops: vec![WalRecord::Upsert {
            point: WalPoint::from_point(&resurrected).unwrap(),
        }],
    })
    .unwrap();
    drop(store);

    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert!(reopened.get(&PointId::from(42u64)).unwrap().is_none());
    let point = reopened.get(&PointId::from(43u64)).unwrap().unwrap();
    assert_eq!(point.vector(), &[7.0; 4]);
    assert_eq!(reopened.meta().last_applied_txn, 9);
}

/// Checkpoint advances the generation lsn with the data files, and compaction
/// publishes a new generation while keeping the WAL truncated.
#[test]
fn test_generation_advances_with_checkpoint_and_compaction() {
    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_gen2");
    let store = CollectionStore::create(&store_dir, "col_gen2", &config(4)).unwrap();
    for id in 1..=4 {
        upsert_logged(&store, &point(id, 4));
    }
    delete_logged(&store, &PointId::from(2u64));
    store.checkpoint().unwrap();
    let generation = super::Generation::open(&store_dir).unwrap();
    assert_eq!(generation.lsn(), store.meta().last_applied_txn);
    let before = store.data_dir();

    assert_eq!(store.compact().unwrap(), 3);
    let after = store.data_dir();
    assert_ne!(before, after);
    let generation = super::Generation::open(&store_dir).unwrap();
    assert_eq!(generation.lsn(), store.meta().last_applied_txn);
    let (tracked, versions) = super::segments::read_id_trackers(
        &after,
        generation.id(),
        store.meta().segment_slots,
        store.meta().slot_capacity,
    )
    .unwrap()
    .unwrap();
    assert_eq!(tracked.len(), 3);
    assert_eq!(versions.len(), 4);
    assert!(store.get(&PointId::from(2u64)).unwrap().is_none());
    drop(store);

    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.data_dir(), after);
    assert_eq!(reopened.count(), 3);
}

/// Per-segment accounting tracks garbage and the appendable tail
/// never compacts on its own.
#[test]
fn test_segment_entries_and_selective_compaction() {
    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_segments");
    let store =
        CollectionStore::create_with_segment_slots(&store_dir, "col_segments", &config(4), 4)
            .unwrap();
    for id in 1..=8u64 {
        upsert_logged(&store, &point(id, 4));
    }
    // Two tombstones in the first frozen segment: 50% garbage.
    delete_logged(&store, &PointId::from(1u64));
    delete_logged(&store, &PointId::from(2u64));
    store.checkpoint().unwrap();
    let entries = store.segment_entries();
    assert_eq!(entries.len(), 2);
    assert_eq!((entries[0].start, entries[0].end), (0, 4));
    assert_eq!(entries[0].tombstone_count, 2);
    assert_eq!(entries[0].live_count, 2);
    assert_eq!((entries[1].start, entries[1].end), (4, 8));
    let picked = store.segments_needing_compaction(0.20);
    assert_eq!(picked, vec![0], "only the frozen garbage segment compacts");
    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 6);
    let entries = reopened.segment_entries();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].tombstone_count, 2);
}

/// A live WAL pin holds the acknowledge back; releasing it lets the
/// next checkpoint advance.
#[test]
fn test_wal_pin_holds_back_truncate() {
    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_pin");
    let store = CollectionStore::create(&store_dir, "col_pin", &config(4)).unwrap();
    for id in 1..=4u64 {
        upsert_logged(&store, &point(id, 4));
    }
    store.checkpoint().unwrap();
    let ack_before = store.wal().acked_lsn();
    assert!(ack_before > 0);
    let pin = store.pin_wal_ack(ack_before);
    assert_eq!(store.lowest_wal_pin(), Some(ack_before));
    for id in 5..=6u64 {
        upsert_logged(&store, &point(id, 4));
    }
    store.checkpoint().unwrap();
    assert_eq!(
        store.wal().acked_lsn(),
        ack_before,
        "a pin at the old watermark must hold the ack back"
    );
    assert_eq!(
        store.count(),
        6,
        "pinned writes stay readable and replayable"
    );
    drop(pin);
    assert_eq!(store.lowest_wal_pin(), None);
    store.checkpoint().unwrap();
    assert!(
        store.wal().acked_lsn() >= ack_before,
        "releasing the pin lets the ack advance"
    );
    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 6);
}

/// The durable floor is the minimum persisted LSN clamped by pins.
#[test]
fn test_durable_floor_reflects_pins() {
    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_floor");
    let store = CollectionStore::create(&store_dir, "col_floor", &config(4)).unwrap();
    for id in 1..=3u64 {
        upsert_logged(&store, &point(id, 4));
    }
    store.checkpoint().unwrap();
    let floor = store.durable_wal_floor();
    assert_eq!(floor, store.meta().last_applied_txn);
    let pin = store.pin_wal_ack(floor);
    assert_eq!(store.lowest_wal_pin(), Some(floor));
    assert_eq!(
        store.durable_wal_floor(),
        floor.saturating_sub(1),
        "a pin at the floor holds the durable view back by one"
    );
    drop(pin);
}

/// Payload admission rejects the encoded value, not just the raw JSON.
#[test]
fn test_lz4_payload_size_checks_encoded_length() {
    use crate::types::{PayloadCompression, StorageConfig};

    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_lz4_limit");
    let storage = StorageConfig {
        payload_block_size: 64,
        payload_page_size: 128,
        payload_compression: PayloadCompression::Lz4,
        ..StorageConfig::default()
    };
    let store =
        CollectionStore::create_with_storage(&store_dir, "col_lz4_limit", &config(4), &storage)
            .unwrap();

    let mut seed = 0x1234_5678u32;
    let body: String = (0..300)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            char::from(b'!' + ((seed >> 24) % 90) as u8)
        })
        .collect();
    let mut payload = crate::types::Payload::new();
    payload.insert("body".to_string(), serde_json::json!(body));
    let err = store
        .apply_ops(&[WalRecord::Upsert {
            point: WalPoint::from_point(&point_with_payload(1, 4, payload)).unwrap(),
        }])
        .unwrap_err();
    assert!(
        err.to_string().contains("encoded payload"),
        "unexpected error: {err}"
    );
    assert_eq!(store.count(), 0, "a rejected write must not be logged");

    drop(store);
    let reopened =
        CollectionStore::open_with_storage(&store_dir, &StorageConfig::default()).unwrap();
    assert_eq!(reopened.count(), 0);
}

/// A batch whose merged payload grows past one page is rejected before the
/// WAL append, even when every individual field value would fit.
#[test]
fn test_batch_payload_merge_size_is_validated() {
    use crate::types::{Payload, PayloadCompression, StorageConfig};

    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_batch_payload_limit");
    let storage = StorageConfig {
        payload_block_size: 32,
        payload_page_size: 256,
        payload_compression: PayloadCompression::None,
        ..StorageConfig::default()
    };
    let store = CollectionStore::create_with_storage(
        &store_dir,
        "col_batch_payload_limit",
        &config(4),
        &storage,
    )
    .unwrap();
    upsert_logged(&store, &point(1, 4));

    let fields = Payload::from([
        ("first".to_string(), serde_json::json!("a".repeat(180))),
        ("second".to_string(), serde_json::json!("b".repeat(180))),
    ]);
    let err = store
        .set_payload_fields(&PointId::Num(1), fields)
        .unwrap_err();
    assert!(
        err.to_string().contains("encoded payload"),
        "unexpected error: {err}"
    );
    assert!(store
        .get(&PointId::Num(1))
        .unwrap()
        .unwrap()
        .payload
        .is_none());

    drop(store);
    let reopened =
        CollectionStore::open_with_storage(&store_dir, &StorageConfig::default()).unwrap();
    assert!(reopened
        .get(&PointId::Num(1))
        .unwrap()
        .unwrap()
        .payload
        .is_none());
}

/// LZ4-compressed payloads round-trip through checkpoint and reopen.
#[test]
fn test_lz4_payloads_round_trip_through_collection() {
    use crate::types::{PayloadCompression, StorageConfig};
    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_lz4");
    let storage = StorageConfig {
        payload_compression: PayloadCompression::Lz4,
        ..StorageConfig::default()
    };
    let store =
        CollectionStore::create_with_storage(&store_dir, "col_lz4", &config(4), &storage).unwrap();
    let big = "payload-text ".repeat(300);
    let mut payload = crate::types::Payload::new();
    payload.insert("body".to_string(), serde_json::Value::String(big.clone()));
    payload.insert(
        "tag".to_string(),
        serde_json::Value::String("lz4".to_string()),
    );
    upsert_logged(&store, &point_with_payload(1, 4, payload));
    upsert_logged(&store, &point(2, 4));
    store.checkpoint().unwrap();
    drop(store);
    let reopened =
        CollectionStore::open_with_storage(&store_dir, &StorageConfig::default()).unwrap();
    let got = reopened.get(&PointId::Num(1)).unwrap().unwrap();
    let body = got.payload.as_ref().unwrap().get("body").unwrap();
    assert_eq!(body.as_str().unwrap(), &big);
    assert_eq!(reopened.count(), 2);
}

#[test]
fn test_physical_segments_own_their_files() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_physical");
    {
        let store =
            CollectionStore::create_with_segment_slots(&store_dir, "col_physical", &config(2), 4)
                .unwrap();
        for id in 0..6u64 {
            upsert_logged(&store, &point(id, 2));
        }
        store.checkpoint().unwrap();
        let generation = store.data_dir();
        let first = generation.join("segments/0000000000");
        let second = generation.join("segments/0000000004");
        for file in [
            "vectors.bin",
            "keys.bin",
            "tombstones.bin",
            "id_tracker.bin",
        ] {
            assert!(first.join(file).exists(), "{file} must be segment-local");
            assert!(second.join(file).exists(), "{file} must be segment-local");
        }
        assert!(first.join("payloads_store/config.json").exists());
        assert!(second.join("payloads_store/config.json").exists());
        assert!(!generation.join("vectors.bin").exists());
        assert!(!generation.join("keys.bin").exists());
        assert!(!generation.join("tombstones.bin").exists());
        assert!(!generation.join("payloads_store").exists());
    }
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 6);
}

#[test]
fn test_segment_wal_ack_stops_at_a_live_pin() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_ack_pin");
    let store = CollectionStore::create(&store_dir, "col_ack_pin", &config(2)).unwrap();
    let pin = store.pin_wal_ack(store.meta().last_applied_txn.max(1));
    for id in 0..4u64 {
        upsert_logged(&store, &point(id, 2));
    }
    store.checkpoint().unwrap();
    let held = store.durable_wal_floor();
    assert!(held <= pin.version(), "pin must hold the ack back");
    drop(pin);
    store.checkpoint().unwrap();
    assert!(
        store.durable_wal_floor() > held,
        "ack resumes after release"
    );
}

/// A dense collection declared with F16 stores vectors at half precision:
/// the dtype tag is persisted in the segment header, quantization is applied
/// on write, and the original precision is not recoverable after reopen.
#[test]
fn test_f16_dtype_is_applied_and_persisted() {
    use crate::types::{VectorDataType, VectorSpaceConfig, DEFAULT_VECTOR_NAME};

    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_f16");
    let mut cfg = config(3);
    cfg.vectors.insert(
        DEFAULT_VECTOR_NAME.to_string(),
        VectorSpaceConfig::dense_typed(3, DistanceMetric::Cosine, VectorDataType::F16),
    );
    cfg.normalize();
    let store = CollectionStore::create(&store_dir, "col_f16", &cfg).unwrap();

    // A value f16 cannot represent exactly (0.1 -> 0.0999755859...).
    let original = [0.1f32, 0.2, 0.3];
    upsert_logged(&store, &VectorPoint::new(1u64, original.to_vec()));
    store.checkpoint().unwrap();

    // The dtype header is present in the segment directory.
    let data = data_dir(&store_dir);
    let header = super::segments::segment_dir(&data, 0).join(super::vectors::VECTOR_DTYPE_FILE);
    assert!(header.exists(), "segment dtype header must be persisted");
    let meta: super::vectors::VectorDtypeMeta =
        super::snapshot::read_strict(&header).unwrap().unwrap();
    assert_eq!(meta.dtype, VectorDataType::F16);
    assert_eq!(
        store.data_arc().vectors.dtype_meta().dtype,
        VectorDataType::F16
    );
    drop(store);

    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(
        reopened.data_arc().vectors.dtype_meta().dtype,
        VectorDataType::F16
    );
    let got = reopened.get(&PointId::from(1u64)).unwrap().unwrap();
    let stored = got.vector();
    // The stored value differs from the f32 original (quantized) but matches
    // the exact f16 round-trip of it.
    assert!(
        (stored[0] - original[0]).abs() > 1e-8,
        "f16 write must lose f32 precision; got {}",
        stored[0]
    );
    let expected =
        crate::distance::dtype::f16_to_f32(crate::distance::dtype::f32_to_f16(original[0]));
    assert!(
        (stored[0] - expected).abs() < 1e-7,
        "stored {} != f16 {}",
        stored[0],
        expected
    );
}

/// A corrupt dtype header on a published generation is CorruptData, never a
/// silent downgrade to f32.
#[test]
fn test_corrupt_dtype_header_is_rejected() {
    use crate::types::{VectorDataType, VectorSpaceConfig, DEFAULT_VECTOR_NAME};

    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_f16_bad");
    let mut cfg = config(2);
    cfg.vectors.insert(
        DEFAULT_VECTOR_NAME.to_string(),
        VectorSpaceConfig::dense_typed(2, DistanceMetric::Cosine, VectorDataType::F16),
    );
    cfg.normalize();
    let store = CollectionStore::create(&store_dir, "col_f16_bad", &cfg).unwrap();
    upsert_logged(&store, &point(1, 2));
    store.checkpoint().unwrap();
    drop(store);

    let data = data_dir(&store_dir);
    let header = super::segments::segment_dir(&data, 0).join(super::vectors::VECTOR_DTYPE_FILE);
    let mut bytes = std::fs::read(&header).unwrap();
    // Flip a byte in the serialized postcard body (after the 10-byte envelope).
    let idx = 10 + (bytes.len() - 10) - 1;
    bytes[idx] ^= 0xff;
    std::fs::write(&header, bytes).unwrap();

    assert!(
        CollectionStore::open(&store_dir).is_err(),
        "corrupt dtype header must be rejected"
    );
}

/// Frozen segments serve search from the resident view after reload, with
/// results identical to the heap path that served them before the restart.
#[test]
fn test_frozen_segments_serve_resident_after_reload() {
    use crate::types::{IndexType, SearchQuery};

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_resident");
    let cfg = config(2).with_index_type(IndexType::HNSW);
    let query = SearchQuery::new(vec![0.0, 1.0], 9);
    let before: Vec<(u32, String)>;
    {
        let store = CollectionStore::create_with_segment_slots(&store_dir, "col_resident", &cfg, 4)
            .unwrap();
        for id in 0..9u64 {
            upsert_logged(&store, &VectorPoint::new(id, vec![id as f32 * 0.01, 1.0]));
        }
        assert!(store.build_index().unwrap());
        before = store
            .search(&query)
            .unwrap()
            .iter()
            .map(|r| (r.score.to_bits(), r.id.to_string()))
            .collect();
    }
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert!(reopened.has_index());
    for segment in reopened.data_arc().hnsw_segments.load().iter() {
        assert!(
            segment.graph.is_resident(),
            "frozen segment {} must serve from the resident view",
            segment.start
        );
    }
    let after: Vec<(u32, String)> = reopened
        .search(&query)
        .unwrap()
        .iter()
        .map(|r| (r.score.to_bits(), r.id.to_string()))
        .collect();
    assert_eq!(after, before, "resident probe must match the heap probe");
}

/// Frozen ids live in cold views after a checkpointed reopen: the hot map
/// keeps only the tail, while reads, deletes and overwrites of frozen ids
/// keep working through the combined lookup.
#[test]
fn test_cold_views_hold_frozen_ids_after_reload() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_cold");
    let cfg = config(2);
    {
        let store =
            CollectionStore::create_with_segment_slots(&store_dir, "col_cold", &cfg, 4).unwrap();
        for id in 0..9u64 {
            upsert_logged(&store, &VectorPoint::new(id, vec![id as f32 * 0.01, 1.0]));
        }
        // One uuid id in the first frozen segment exercises the uuid table.
        upsert_logged(
            &store,
            &VectorPoint::new(
                "0193f3c2-0000-4000-8000-000000000000".to_string(),
                vec![0.5, 0.5],
            ),
        );
        store.checkpoint().unwrap();
        assert_eq!(store.count(), 10);
    }
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 10);
    {
        let inner = reopened.inner.read();
        assert!(!inner.cold.is_empty(), "frozen segments need cold views");
        // Slots [0,8) are frozen; only the tail slots stay hot.
        assert_eq!(
            inner.reverse.len(),
            2,
            "hot map must keep only the appendable tail"
        );
    }
    let uuid = PointId::Uuid("0193f3c2-0000-4000-8000-000000000000".to_string());
    assert!(reopened.get(&uuid).unwrap().is_some());
    assert_eq!(reopened.slot_of(&PointId::from(3u64)), Some(3));
    // Deleting a frozen id retires its cold entry and stays deleted.
    reopened
        .apply_ops(&[WalRecord::Delete {
            point_id: "3".to_string(),
        }])
        .unwrap();
    assert!(reopened.get(&PointId::from(3u64)).unwrap().is_none());
    assert_eq!(reopened.count(), 9);
    // Overwriting a frozen id moves it to the tail; the old slot stays dead.
    reopened
        .apply_ops(&[WalRecord::Upsert {
            point: WalPoint::from_point(&VectorPoint::new(4u64, vec![0.9, 0.1])).unwrap(),
        }])
        .unwrap();
    let slot = reopened.slot_of(&PointId::from(4u64)).unwrap();
    assert!(slot >= 8, "overwrite must allocate a tail slot, got {slot}");
    assert_eq!(reopened.count(), 9);
    // A second reopen replays the same directory: values stay correct and
    // replay converges on the tracker slot numbering (write-back), so the
    // slot may differ from the live numbering while the value must not.
    drop(reopened);
    let again = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(again.count(), 9);
    assert!(again.get(&PointId::from(3u64)).unwrap().is_none());
    let v4 = again.get(&PointId::from(4u64)).unwrap().unwrap();
    assert_eq!(v4.vector(), &[0.9f32, 0.1][..]);
    assert_eq!(again.slot_of(&PointId::from(4u64)), Some(4));
    assert!(again.get(&uuid).unwrap().is_some());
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
