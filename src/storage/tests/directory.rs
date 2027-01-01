use super::*;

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

/// The appendable tail is graphed at build time, so no per-query exact
/// scan remains for it: slots written after the build stay in `pending`
/// until the next drain, and every point stays searchable either way.
#[test]
fn test_appendable_segment_graphed_at_build() {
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
    assert_eq!(store.pending_len(), 0, "built tail leaves no residue");

    upsert_logged(&store, &VectorPoint::new(6, vec![0.06, 1.0]));
    assert_eq!(store.pending_len(), 1);
    store.drain_pending_hnsw();
    assert_eq!(
        store.pending_len(),
        1,
        "drain must retain the post-build tail"
    );

    let hits = store.search(&SearchQuery::new(vec![0.0, 1.0], 7)).unwrap();
    assert_eq!(hits.len(), 7, "graphed tail must stay searchable");
}

/// Complete segments share one graph per group of consecutive segments, so
/// a multi-segment collection fans out to groups instead of segments. Group
/// files live at the generation root; legacy per-segment files for covered
/// ranges are removed by the publish.
#[test]
fn test_grouped_graphs_cover_multiple_segments() {
    use crate::types::{IndexType, SearchQuery};

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_grp");
    let cfg = config(2).with_index_type(IndexType::HNSW);
    let store = CollectionStore::create_with_segment_slots(&store_dir, "col_grp", &cfg, 4).unwrap();
    // 40 points with 4-slot segments: 10 complete segments form two groups.
    for id in 0..40u64 {
        upsert_logged(&store, &VectorPoint::new(id, vec![id as f32 * 0.01, 1.0]));
    }
    assert!(store.build_index().unwrap());
    let graphs = store.data_arc().hnsw_segments.load();
    assert_eq!(graphs.len(), 2, "ten segments must serve as two groups");
    assert_eq!((graphs[0].start, graphs[0].end), (0, 32));
    assert_eq!((graphs[1].start, graphs[1].end), (32, 40));
    assert!(store.data_dir().join("hnsw_grp_0000000000.bin").exists());
    assert!(store.data_dir().join("hnsw_grp_0000000032.bin").exists());
    let mut legacy = 0;
    for seg in std::fs::read_dir(store.data_dir().join("segments"))
        .unwrap()
        .flatten()
    {
        for entry in std::fs::read_dir(seg.path()).unwrap().flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("hnsw_seg_") {
                legacy += 1;
            }
        }
    }
    assert_eq!(legacy, 0, "covered per-segment graphs must be removed");
    let hits = store.search(&SearchQuery::new(vec![0.0, 1.0], 40)).unwrap();
    assert_eq!(hits.len(), 40, "grouped graphs must stay searchable");
    // Reopening serves the same graphs from the group files.
    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.data_arc().hnsw_segments.load().len(), 2);
    let hits = reopened
        .search(&SearchQuery::new(vec![0.0, 1.0], 40))
        .unwrap();
    assert_eq!(hits.len(), 40, "reopened groups must stay searchable");
}

/// Draining into a partially filled group rebuilds that group (not one
/// segment); slots written after the drain stay exact-scanned.
#[test]
fn test_drain_rebuilds_the_group_not_one_segment() {
    use crate::types::{IndexType, SearchQuery};

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_grp_drain");
    let cfg = config(2).with_index_type(IndexType::HNSW);
    let store =
        CollectionStore::create_with_segment_slots(&store_dir, "col_grp_drain", &cfg, 4).unwrap();
    for id in 0..40u64 {
        upsert_logged(&store, &VectorPoint::new(id, vec![id as f32 * 0.01, 1.0]));
    }
    assert!(store.build_index().unwrap());
    for id in 40..44u64 {
        upsert_logged(&store, &VectorPoint::new(id, vec![id as f32 * 0.01, 1.0]));
    }
    store.drain_pending_hnsw();
    let graphs = store.data_arc().hnsw_segments.load();
    assert_eq!(graphs.len(), 2, "drain must rebuild the group in place");
    assert_eq!((graphs[0].start, graphs[0].end), (0, 32));
    assert_eq!((graphs[1].start, graphs[1].end), (32, 44));
    assert_eq!(store.pending_len(), 0, "drained slots leave no residue");
    let hits = store.search(&SearchQuery::new(vec![0.0, 1.0], 44)).unwrap();
    assert_eq!(hits.len(), 44, "drained group must stay searchable");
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

/// C-A: clean leading segments keep their inode across compaction; the first
/// segment containing garbage is rewritten along with everything after it.
#[test]
fn test_compaction_reuses_clean_prefix_files() {
    use std::os::unix::fs::MetadataExt;

    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_prefix_reuse");
    let store =
        CollectionStore::create_with_segment_slots(&store_dir, "col_prefix_reuse", &config(4), 4)
            .unwrap();
    for id in 1..=12u64 {
        let mut payload = HashMap::new();
        payload.insert("tag".to_string(), serde_json::json!(format!("p{id}")));
        upsert_logged(&store, &point_with_payload(id, 4, payload));
    }
    store.checkpoint().unwrap();
    // Garbage only in the last (third) segment; segments 0 and 4 are clean.
    for id in 9..=12u64 {
        delete_logged(&store, &PointId::from(id));
    }
    store.checkpoint().unwrap();
    let old_gen = store.generation.read().path();
    let inode = |gen: &std::path::Path, seg: &str, file: &str| {
        std::fs::metadata(gen.join("segments").join(seg).join(file))
            .unwrap()
            .ino()
    };
    let old0 = inode(&old_gen, "0000000000", "vectors.bin");
    let old4 = inode(&old_gen, "0000000004", "vectors.bin");
    let old8 = inode(&old_gen, "0000000008", "vectors.bin");
    let old0_keys = inode(&old_gen, "0000000000", "keys.bin");
    let old0_payload = inode(&old_gen, "0000000000", "payloads_store/config.json");
    // Captured before compaction: the superseded generation directory is
    // removed by a background thread once its last reader releases it, so
    // reading its metadata after `compact()` returns would race that cleanup.
    let old0_tracker = inode(&old_gen, "0000000000", "id_tracker.bin");

    assert_eq!(store.compact().unwrap(), 8);
    let new_gen = store.generation.read().path();
    assert_eq!(
        inode(&new_gen, "0000000000", "vectors.bin"),
        old0,
        "clean segment 0 vectors must be hard-linked"
    );
    assert_eq!(
        inode(&new_gen, "0000000004", "vectors.bin"),
        old4,
        "clean segment 4 vectors must be hard-linked"
    );
    assert_eq!(
        inode(&new_gen, "0000000000", "keys.bin"),
        old0_keys,
        "clean segment 0 keys must be hard-linked"
    );
    assert_eq!(
        inode(&new_gen, "0000000000", "payloads_store/config.json"),
        old0_payload,
        "clean segment 0 payload store must be hard-linked"
    );
    assert_ne!(
        inode(&new_gen, "0000000000", "id_tracker.bin"),
        old0_tracker,
        "id trackers are rewritten even for reused segments"
    );
    // Segment 8 held the garbage and must be rewritten (or dropped when all
    // of its rows were dead).
    let new8 = new_gen.join("segments/0000000008/vectors.bin");
    if new8.exists() {
        assert_ne!(new8.metadata().unwrap().ino(), old8);
    }
    assert_eq!(store.count(), 8);
    assert_eq!(
        store.get(&PointId::from(1u64)).unwrap().unwrap().payload.unwrap().get("tag"),
        Some(&serde_json::json!("p1"))
    );
    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 8);
    assert_eq!(
        reopened.get(&PointId::from(5u64)).unwrap().unwrap().payload.unwrap().get("tag"),
        Some(&serde_json::json!("p5"))
    );
}

/// C-B: clean frozen segments keep their files even when they sit *behind* a
/// garbage segment. Only victims (garbage holders + the appendable tail) are
/// rewritten; the victim with no dead rows left collapses into a hole (an
/// absent segment start), which is the sparse layout.
#[test]
fn test_sparse_compaction_keeps_clean_middle_segments() {
    use std::os::unix::fs::MetadataExt;

    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_sparse_tail");
    let store =
        CollectionStore::create_with_segment_slots(&store_dir, "col_sparse_tail", &config(4), 4)
            .unwrap();
    for id in 1..=12u64 {
        let mut payload = HashMap::new();
        payload.insert("tag".to_string(), serde_json::json!(format!("p{id}")));
        upsert_logged(&store, &point_with_payload(id, 4, payload));
    }
    store.checkpoint().unwrap();
    // Garbage only in segment 0; segments 4 and 8 are clean, 8 is the tail.
    for id in 1..=4u64 {
        delete_logged(&store, &PointId::from(id));
    }
    store.checkpoint().unwrap();
    let old_gen = store.generation.read().path();
    let inode = |gen: &std::path::Path, seg: &str, file: &str| {
        std::fs::metadata(gen.join("segments").join(seg).join(file))
            .unwrap()
            .ino()
    };
    let old4_vec = inode(&old_gen, "0000000004", "vectors.bin");
    let old4_keys = inode(&old_gen, "0000000004", "keys.bin");
    let old4_payload = inode(&old_gen, "0000000004", "payloads_store/config.json");

    assert_eq!(store.compact().unwrap(), 8);
    let new_gen = store.generation.read().path();

    // Segment 0 held only dead rows after relocation: absent, no directory.
    assert!(
        !new_gen.join("segments/0000000000").exists(),
        "a victim segment with no surviving row must not exist in the new generation"
    );
    // The clean frozen segment in the middle is hard-linked, not rewritten.
    assert_eq!(inode(&new_gen, "0000000004", "vectors.bin"), old4_vec);
    assert_eq!(inode(&new_gen, "0000000004", "keys.bin"), old4_keys);
    assert_eq!(
        inode(&new_gen, "0000000004", "payloads_store/config.json"),
        old4_payload
    );
    // The tail was rewritten at its own start (its rows stay in place).
    assert!(new_gen.join("segments/0000000008/vectors.bin").exists());

    let meta = store.meta();
    assert_eq!(meta.format_version, 2, "compaction publishes the sparse format");
    assert_eq!(meta.live_count, 8);
    assert_eq!(meta.next_slot, 12);
    assert_eq!(meta.slot_capacity, 12);
    // The hole [0, 4) is dead address space: live + tombstone == next_slot.
    assert_eq!(meta.tombstone_count, 4);
    assert_eq!(meta.live_count + meta.tombstone_count, meta.next_slot);

    assert_eq!(store.count(), 8);
    for id in 1..=4u64 {
        assert!(store.get(&PointId::from(id)).unwrap().is_none());
    }
    for id in 5..=12u64 {
        let got = store.get(&PointId::from(id)).unwrap().expect("live row readable");
        assert_eq!(
            got.payload.unwrap().get("tag"),
            Some(&serde_json::json!(format!("p{id}")))
        );
    }
    use crate::SearchQuery;
    let hits = store
        .search(&SearchQuery::new(point(9, 4).vector().to_vec(), 3))
        .unwrap();
    assert!(!hits.is_empty(), "search must still see the relocated rows");

    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 8);
    let got = reopened.get(&PointId::from(11u64)).unwrap().unwrap();
    assert_eq!(
        got.payload.unwrap().get("tag"),
        Some(&serde_json::json!("p11"))
    );
}

/// C-B: two adjacent victim segments collapse into one hole-filled layout;
/// writing on top of a sparse generation grows a fresh segment above the
/// highest existing start, and a second compaction is a no-op for garbage.
#[test]
fn test_sparse_layout_accepts_writes_and_recompaction() {
    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_sparse_mid");
    let store =
        CollectionStore::create_with_segment_slots(&store_dir, "col_sparse_mid", &config(4), 4)
            .unwrap();
    for id in 1..=16u64 {
        let mut payload = HashMap::new();
        payload.insert("tag".to_string(), serde_json::json!(format!("p{id}")));
        upsert_logged(&store, &point_with_payload(id, 4, payload));
    }
    store.checkpoint().unwrap();
    // Segments 4 and 8 become fully dead; 0 stays clean, 12 is the tail.
    for id in 5..=12u64 {
        delete_logged(&store, &PointId::from(id));
    }
    store.checkpoint().unwrap();
    assert_eq!(store.compact().unwrap(), 8);
    let gen = store.generation.read().path();
    assert!(!gen.join("segments/0000000004").exists());
    assert!(!gen.join("segments/0000000008").exists());
    assert!(gen.join("segments/0000000000").exists());
    assert!(gen.join("segments/0000000012").exists());
    let meta = store.meta();
    assert_eq!(meta.live_count, 8);
    assert_eq!(meta.next_slot, 16);
    assert_eq!(meta.slot_capacity, 16);
    assert_eq!(meta.live_count + meta.tombstone_count, meta.next_slot);

    // No existing segment carries garbage: the planner sees nothing to do and
    // a second explicit compaction rewrites no row set (same live count, same
    // hole-only dead count).
    assert!(store.segments_needing_compaction(0.2).is_empty());
    assert_eq!(store.compact().unwrap(), 8);
    assert_eq!(store.meta().tombstone_count, 8);
    let gen = store.generation.read().path();

    // New writes land above the highest existing start (16), growing segment
    // 16; the hole stays untouched.
    upsert_logged(&store, &point_with_payload(17, 4, {
        let mut payload = HashMap::new();
        payload.insert("tag".to_string(), serde_json::json!("p17"));
        payload
    }));
    upsert_logged(&store, &point(1, 4));
    assert_eq!(store.count(), 9, "re-upserting a live id must not add a row");
    assert!(gen.join("segments/0000000016").exists(), "append grows past the tail");
    assert_eq!(store.meta().next_slot, 18);
    // Unbounded growth doubles the address space from 16 to 32 slots.
    assert_eq!(store.meta().slot_capacity, 32);
    assert_eq!(
        store.meta().live_count + store.meta().tombstone_count,
        store.meta().next_slot
    );
    for id in [13u64, 14, 15, 16, 17] {
        assert!(store.get(&PointId::from(id)).unwrap().is_some(), "row {id} readable");
    }
    for id in 5..=12u64 {
        assert!(store.get(&PointId::from(id)).unwrap().is_none(), "row {id} gone");
    }

    // Compaction of a sparse generation with a hole *below* the tail and a
    // grown tail segment keeps the hole and reclaims the new garbage.
    delete_logged(&store, &PointId::from(13u64));
    store.checkpoint().unwrap();
    assert_eq!(store.compact().unwrap(), 8);
    assert!(store.get(&PointId::from(13u64)).unwrap().is_none());
    assert_eq!(store.count(), 8);

    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 8);
    let got = reopened.get(&PointId::from(17u64)).unwrap().unwrap();
    assert_eq!(
        got.payload.unwrap().get("tag"),
        Some(&serde_json::json!("p17"))
    );
    for id in [1u64, 2, 3, 4, 14, 15, 16] {
        assert!(reopened.get(&PointId::from(id)).unwrap().is_some(), "row {id} survived reopen");
    }
}

/// Format step B5: a v1 (dense) generation still opens on this binary; a
/// future version is refused through the stable corruption path.
#[test]
fn test_meta_format_version_window_and_reopen_v1() {
    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_fmt");
    let store = CollectionStore::create_with_segment_slots(&store_dir, "col_fmt", &config(4), 4)
        .unwrap();
    for id in 1..=6u64 {
        upsert_logged(&store, &point(id, 4));
    }
    store.checkpoint().unwrap();
    assert_eq!(store.meta().format_version, 2);
    let gen = store.generation.read().path();
    drop(store);

    // A dense v1 generation: the new reader's sparse path is a superset.
    let mut meta = Meta::load(&gen).unwrap();
    meta.format_version = 1;
    meta.save(&gen).unwrap();
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 6, "v1 dense generation must open");
    drop(reopened);

    let mut meta = Meta::load(&gen).unwrap();
    meta.format_version = 3;
    meta.save(&gen).unwrap();
    let err = CollectionStore::open(&store_dir).unwrap_err();
    match err {
        VectorSearchError::CorruptData(message) => {
            assert!(
                message.contains("unsupported format version 3"),
                "unexpected message: {message}"
            );
        }
        other => panic!("expected CorruptData, got {other:?}"),
    }
}
