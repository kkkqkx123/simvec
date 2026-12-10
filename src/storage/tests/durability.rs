use super::*;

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

/// A checkpoint flushes every dirty segment exactly once, and a clean
/// segment costs no file writes: the published tracker caps its own entries
/// at the frontier its segment already fsynced, so there is no second pass
/// over written segments and no rewrite of untouched ones.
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
    // Only segments holding slots have new bytes; the empty tail segment
    // past the slot frontier is clean and costs no file writes.
    let used = meta.next_slot.div_ceil(meta.segment_slots as u64);

    let mut flushes = store.segment_flushes();
    store.checkpoint().unwrap();
    assert_eq!(
        store.segment_flushes() - flushes,
        used,
        "every dirty segment flushes exactly once"
    );

    // Nothing was written in between, so the second checkpoint flushes
    // nothing: every frontier already equals its persisted mark.
    flushes = store.segment_flushes();
    store.checkpoint().unwrap();
    assert_eq!(store.segment_flushes() - flushes, 0);
    assert_eq!(store.count(), 12);

    // One more point dirties only its own tail segment.
    upsert_logged(&store, &point(13, 2));
    flushes = store.segment_flushes();
    store.checkpoint().unwrap();
    assert_eq!(store.segment_flushes() - flushes, 1);
    assert_eq!(store.count(), 13);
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
