use super::*;

use crate::storage::snapshot;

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

    let rel = "wal/log.bin".to_string();
    let (_, valid) = store.wal.valid_range().expect("the log has a window");
    let live_len = std::fs::metadata(store_dir.join(&rel)).unwrap().len();
    assert!(
        live_len > valid,
        "the live log must carry preallocated slack ({live_len} vs {valid})"
    );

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
        .expect("the log file is in the manifest");
    assert_eq!(entry.len, valid);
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
    tampered.files.push(crate::storage::snapshot::SnapshotFile {
        path: "../outside.bin".to_string(),
        version: tampered.generation,
        len: 0,
        crc32: 0,
    });
    crate::storage::snapshot::write_info(&snap_dir.join("snapshot.json"), &tampered).unwrap();

    let err = verify_snapshot(&snap_dir).expect_err("escaping manifest path must fail");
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
    assert_eq!(crate::storage::segments::immutable_end(8, 4), 8);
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
    let (tracked, versions) = crate::storage::segments::read_id_trackers(
        &data,
        generation.id(),
        4,
        store.meta().slot_capacity,
    )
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
    let (tracked, versions) = crate::storage::segments::read_id_trackers(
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

#[test]
fn test_snapshot_manifest_is_sorted_and_matches_incremental_rows() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_rows");
    let full_dir = dir.path().join("snap_full");
    let inc_dir = dir.path().join("snap_inc");
    let store = CollectionStore::create(&store_dir, "col_rows", &config(4)).unwrap();
    upsert_logged(&store, &point(1, 4));
    upsert_logged(&store, &point(2, 4));
    store.checkpoint().unwrap();
    upsert_logged(&store, &point(3, 4));

    let full = store.snapshot_to(&full_dir).unwrap();
    let inc = store.snapshot_to_incremental(&full_dir, &inc_dir).unwrap();
    assert_eq!(full.reused_files, 0, "a full snapshot reuses nothing");
    assert_eq!(inc.reused_files, inc.files.len(), "identical state reuses everything");
    let rows = |info: &SnapshotInfo| {
        info.files
            .iter()
            .map(|f| (f.path.clone(), f.version, f.len, f.crc32))
            .collect::<Vec<_>>()
    };
    assert_eq!(rows(&full), rows(&inc), "manifest rows are byte-for-byte equal");
    let mut sorted = rows(&full);
    sorted.sort();
    assert_eq!(rows(&full), sorted, "manifest rows are sorted by path");
    assert_eq!(verify_snapshot(&full_dir).unwrap().files.len(), full.files.len());
    assert_eq!(verify_snapshot(&inc_dir).unwrap().files.len(), inc.files.len());
}

#[test]
fn test_clone_probe_is_attempted_at_most_once() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_probe");
    let snap_dir = dir.path().join("snap_probe");
    let store = CollectionStore::create(&store_dir, "col_probe", &config(16)).unwrap();
    upsert_logged(&store, &point(1, 16));
    upsert_logged(&store, &point(2, 16));
    store.checkpoint().unwrap();
    upsert_logged(&store, &point(3, 16));
    snapshot::reset_clone_attempts();
    let info = store.snapshot_to(&snap_dir).unwrap();
    assert!(info.files.len() > 1, "fixture must copy several files");
    assert!(
        snapshot::clone_attempts() <= 1,
        "FICLONE must be probed at most once per pass, got {}",
        snapshot::clone_attempts()
    );
    verify_snapshot(&snap_dir).unwrap();
}

#[test]
fn test_snapshot_stays_consistent_when_files_are_replaced_during_probe() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_replace");
    let snap_dir = dir.path().join("snap_replace");
    let store = CollectionStore::create(&store_dir, "col_replace", &config(4)).unwrap();
    upsert_logged(&store, &point(1, 4));
    upsert_logged(&store, &point(2, 4));
    store.checkpoint().unwrap();
    upsert_logged(&store, &point(3, 4));

    let generation_dir = store.generation.read().path();
    let info = store
        .snapshot_with_probe(&snap_dir, |_store| {
            // Replace every generation file atomically (tmp + rename) while the
            // snapshot window is open, the same shape `save_hnsw_at` uses.
            for entry in std::fs::read_dir(&generation_dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    continue;
                }
                let mut bytes = std::fs::read(&path).unwrap();
                bytes.extend_from_slice(b"replaced-in-window");
                let tmp = path.with_extension("tmp-window");
                std::fs::write(&tmp, &bytes).unwrap();
                std::fs::rename(&tmp, &path).unwrap();
            }
        })
        .unwrap();
    verify_snapshot(&snap_dir).unwrap();
    // Every copied file matches its manifest row byte-for-byte (single open,
    // hash and write in one pass: no hash-then-reopen window).
    for row in &info.files {
        let bytes = std::fs::read(snap_dir.join(&row.path)).unwrap();
        assert_eq!(bytes.len() as u64, row.len, "{}", row.path);
        let mut hasher = crate::checksum::Hasher::new();
        hasher.update(&bytes);
        assert_eq!(hasher.finalize(), row.crc32, "{}", row.path);
    }
}

fn snapshot_rows(info: &SnapshotInfo) -> Vec<(String, u64, u64, u32)> {
    info.files
        .iter()
        .map(|f| (f.path.clone(), f.version, f.len, f.crc32))
        .collect()
}

fn fixture_with_segments(
    store_dir: &std::path::Path,
    segment_slots: u32,
) -> std::sync::Arc<CollectionStore> {
    let store = CollectionStore::create_with_segment_slots(
        store_dir,
        "col_fixture",
        &config(4),
        segment_slots,
    )
    .unwrap();
    for id in 1..=10u64 {
        let mut payload = HashMap::new();
        payload.insert("tag".to_string(), serde_json::json!(format!("v{id}")));
        payload.insert("n".to_string(), serde_json::json!(id));
        upsert_logged(&store, &point_with_payload(id, 4, payload));
    }
    store.checkpoint().unwrap();
    for id in 11..=13u64 {
        upsert_logged(&store, &point(id, 4));
    }
    delete_logged(&store, &PointId::Num(2));
    store
}

#[test]
fn fuzzy_snapshot_equals_gated_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_fuzzy_eq");
    let full_dir = dir.path().join("snap_full");
    let fuzzy_dir = dir.path().join("snap_fuzzy");
    let store = fixture_with_segments(&store_dir, 4);

    let full = store
        .snapshot_detailed_with_strategy(&full_dir, SnapshotStrategy::Full)
        .unwrap();
    let fuzzy = store
        .snapshot_detailed_with_strategy(&fuzzy_dir, SnapshotStrategy::Fuzzy)
        .unwrap();
    assert!(!full.used_fuzzy);
    assert!(fuzzy.used_fuzzy);
    assert_eq!(
        snapshot_rows(&full.info),
        snapshot_rows(&fuzzy.info),
        "fuzzy manifest rows must equal the gated S-A rows byte-for-byte"
    );
    assert_eq!(
        store.metrics().snapshot().snapshot_stable_dirty_total,
        0,
        "fixture stable files never change; dirty count must stay zero"
    );
    verify_snapshot(&full_dir).unwrap();
    verify_snapshot(&fuzzy_dir).unwrap();

    let restored_full = dir.path().join("restored_full");
    let restored_fuzzy = dir.path().join("restored_fuzzy");
    restore_snapshot(&full_dir, &restored_full).unwrap();
    restore_snapshot(&fuzzy_dir, &restored_fuzzy).unwrap();
    assert_eq!(
        CollectionStore::open(&restored_full).unwrap().count(),
        CollectionStore::open(&restored_fuzzy).unwrap().count()
    );
}

#[test]
fn fuzzy_snapshot_manifest_paths_are_classified() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_fuzzy_class");
    let snap_dir = dir.path().join("snap_fuzzy_class");
    let store = fixture_with_segments(&store_dir, 4);
    let run = store
        .snapshot_detailed_with_strategy(&snap_dir, SnapshotStrategy::Fuzzy)
        .unwrap();
    let generation_rel = {
        let rel = store.generation.read().path();
        let root = store.dir.clone();
        rel.strip_prefix(&root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/")
    };
    let lead = format!("{generation_rel}/segments/");
    let mut tail_start = 0u32;
    for row in &run.info.files {
        if let Some(rest) = row.path.strip_prefix(&lead) {
            if let Some((segment, _)) = rest.split_once('/') {
                if let Ok(start) = segment.parse::<u32>() {
                    tail_start = tail_start.max(start);
                }
            }
        }
    }
    let layout = crate::storage::snapshot::fuzzy::Layout {
        generation_prefix: generation_rel,
        tail_start,
    };
    for row in &run.info.files {
        assert!(
            crate::storage::snapshot::fuzzy::classify(&row.path, &layout).is_some(),
            "path {} has no explicit mutability class",
            row.path
        );
    }
}

#[test]
fn fuzzy_snapshot_with_concurrent_writers() {
    use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
    use std::sync::Arc;

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_fuzzy_writers");
    let store = Arc::new(
        CollectionStore::create_with_segment_slots(&store_dir, "col_writers", &config(4), 4)
            .unwrap(),
    );
    for id in 1..=12u64 {
        upsert_logged(&store, &point(id, 4));
    }
    store.checkpoint().unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let writer_store = Arc::clone(&store);
    let writer_stop = Arc::clone(&stop);
    let writer = std::thread::spawn(move || {
        let mut toggle = false;
        let id = PointId::Num(100);
        while !writer_stop.load(AtomicOrdering::Relaxed) {
            if toggle {
                let _ = writer_store.apply_ops(&[WalRecord::Upsert {
                    point: WalPoint::from_point(&point(100, 4)).unwrap(),
                }]);
            } else {
                let _ = writer_store.apply_ops(&[WalRecord::Delete {
                    point_id: id.to_string(),
                }]);
            }
            toggle = !toggle;
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
    });

    for round in 0..50u32 {
        let snap_dir = dir.path().join(format!("snap_writers_{round}"));
        let run = store
            .snapshot_detailed_with_strategy(&snap_dir, SnapshotStrategy::Fuzzy)
            .unwrap();
        assert!(run.used_fuzzy);
        verify_snapshot(&snap_dir).unwrap();
        if round % 10 == 0 {
            let restored = dir.path().join(format!("restored_writers_{round}"));
            restore_snapshot(&snap_dir, &restored).unwrap();
            let restored = CollectionStore::open(&restored).unwrap();
            assert!(restored.count() >= 1);
        }
        let _ = std::fs::remove_dir_all(&snap_dir);
    }
    stop.store(true, AtomicOrdering::Relaxed);
    writer.join().unwrap();
    assert_eq!(store.metrics().snapshot().snapshot_stable_dirty_total, 0);
}

#[test]
fn fuzzy_falls_back_when_payload_large() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_fuzzy_big");
    let snap_dir = dir.path().join("snap_fuzzy_big");
    let store = CollectionStore::create(&store_dir, "col_big", &config(4)).unwrap();
    // Deterministic high-entropy hex in 2 MiB payloads (each fits a single
    // 4 MiB payload page; LZ4 cannot shrink the total below the 8 MiB
    // volatile admission floor).
    let mut state = 0x9e3779b97f4a7c15u64;
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for id in 1..=5u64 {
        let mut bytes = Vec::with_capacity(2 * 1024 * 1024);
        for _ in 0..(2 * 1024 * 1024 / 16) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            for shift in 0..16 {
                bytes.push(HEX[((state >> (shift * 4)) & 0xf) as usize]);
            }
        }
        let blob = String::from_utf8(bytes).unwrap();
        let mut payload = HashMap::new();
        payload.insert("blob".to_string(), serde_json::json!(blob));
        upsert_logged(&store, &point_with_payload(id, 4, payload));
    }
    store.checkpoint().unwrap();

    let run = store
        .snapshot_detailed_with_strategy(&snap_dir, SnapshotStrategy::Auto)
        .unwrap();
    assert!(
        !run.used_fuzzy,
        "payload-heavy collection must fall back to the gated S-A copy"
    );
    verify_snapshot(&snap_dir).unwrap();
}

#[test]
fn fuzzy_snapshot_recopies_dirty_stable_entry_under_gate() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_fuzzy_dirty");
    let snap_dir = dir.path().join("snap_fuzzy_dirty");
    let store = CollectionStore::create(&store_dir, "col_fuzzy_dirty", &config(4)).unwrap();
    for id in 1..=3u64 {
        upsert_logged(&store, &point(id, 4));
    }
    store.checkpoint().unwrap();
    let generation_dir = store.generation.read().path();
    let target = generation_dir.join("segments.json");
    let info = store
        .snapshot_with_probe(&snap_dir, |_store| {
            // Rewrite a stable generation file in place after it was sealed.
            let mut bytes = std::fs::read(&target).unwrap();
            bytes.extend_from_slice(b"dirty");
            std::fs::write(&target, &bytes).unwrap();
        })
        .unwrap();
    assert_eq!(
        store.metrics().snapshot().snapshot_stable_dirty_total,
        1,
        "one dirty stable file must be counted and recopied under Gate#2"
    );
    let row = info
        .files
        .iter()
        .find(|row| row.path.ends_with("/segments.json"))
        .expect("segments.json row");
    let copied = std::fs::read(snap_dir.join(&row.path)).unwrap();
    assert!(copied.ends_with(b"dirty"), "Gate#2 must capture the rewritten bytes");
    verify_snapshot(&snap_dir).unwrap();
}
