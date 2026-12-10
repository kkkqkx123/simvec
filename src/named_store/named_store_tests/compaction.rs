use super::*;

// ---- compaction: reads stay unblocked (H) -----------------------------

/// A named collection with one dense space and a payload field index.
fn unblocked_spaces() -> BTreeMap<String, VectorSpaceConfig> {
    BTreeMap::from([(
        "v".to_string(),
        VectorSpaceConfig::dense(4, DistanceMetric::Cosine),
    )])
}

fn unblocked_point(i: u64) -> VectorPoint {
    VectorPoint::with_named(
        format!("p{i}"),
        "v",
        VectorData::dense(vec![
            i as f32 + 1.0,
            (i % 13) as f32 + 1.0,
            (i % 7) as f32 + 0.5,
            1.0,
        ]),
    )
    .with_payload_kv("bucket", serde_json::json!(format!("b{}", i % 4)))
}

/// `reads_are_served_while_compaction_stages` (H): while the compactor is in
/// its staging phase it holds only `gate`, not `inner`, so a reader thread must
/// keep getting complete, correct answers. The judgement is a *count of queries
/// completed inside the observed staging window*, not a latency number, so it
/// does not depend on machine speed.
#[test]
fn reads_are_served_while_compaction_stages() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::Arc;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named_unblocked");
    let storage = crate::types::StorageConfig::default();
    let store = NamedStore::create(
        &dir,
        "named_unblocked",
        &unblocked_spaces(),
        None,
        &IndexConfig::Flat,
        &storage,
    )
    .unwrap();
    let nodes = 12_000u32;
    let points: Vec<VectorPoint> = (0..nodes as u64).map(unblocked_point).collect();
    // Upserting the same ids twice tombstones the first copy of every point,
    // so a single batch call produces 50% garbage — the shape a compaction
    // actually reclaims, without thousands of individual deletes.
    store.upsert_batch(&points).unwrap();
    store.upsert_batch(&points).unwrap();
    store.checkpoint().unwrap();
    let live = store.count();
    assert_eq!(live, nodes as u64);

    let stop = Arc::new(AtomicBool::new(false));
    let served_in_window = Arc::new(AtomicU64::new(0));
    let errors = Arc::new(AtomicU64::new(0));
    let empty = Arc::new(AtomicU64::new(0));
    let window_seen = Arc::new(AtomicBool::new(false));

    let reader = {
        let store = Arc::clone(&store);
        let stop = Arc::clone(&stop);
        let served = Arc::clone(&served_in_window);
        let errors = Arc::clone(&errors);
        let empty = Arc::clone(&empty);
        let window_seen = Arc::clone(&window_seen);
        std::thread::spawn(move || {
            while !stop.load(Ordering::Acquire) {
                let active = crate::named_store::lifecycle::compaction_stage_active();
                if active {
                    window_seen.store(true, Ordering::Release);
                }
                let query = named_query("v", VectorData::dense(vec![7.0, 3.0, 2.5, 1.0]))
                    .with_payload(false);
                match store.search(&query) {
                    Ok(results) => {
                        if results.is_empty() {
                            empty.fetch_add(1, Ordering::Relaxed);
                        } else if active {
                            served.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    Err(_) => {
                        errors.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        })
    };

    // Hold the staging window open so the observation is independent of how
    // fast this machine stages.
    crate::named_store::lifecycle::set_stage_pause_ms(500);
    let reclaimed = store.compact().unwrap();
    crate::named_store::lifecycle::set_stage_pause_ms(0);
    stop.store(true, Ordering::Release);
    reader.join().unwrap();

    assert_eq!(reclaimed, live);
    assert_eq!(store.count(), live);
    assert_eq!(
        errors.load(Ordering::Relaxed),
        0,
        "reads must never fail during a compaction"
    );
    assert_eq!(
        empty.load(Ordering::Relaxed),
        0,
        "a read must never observe an empty collection mid-compaction"
    );
    assert!(
        window_seen.load(Ordering::Relaxed),
        "the reader never observed the staging window; the probe is broken"
    );
    let served = served_in_window.load(Ordering::Relaxed);
    eprintln!("reads completed inside the staging window: {served}");
    assert!(
        served >= 5,
        "reads must be served *while* staging, saw only {served} completed queries"
    );
}

/// `compaction_publish_is_short` (H): publish must stay a small fraction of
/// the compaction. Anything that puts bulk work (a graph rebuild, an index
/// rebuild) back into the publish phase blows this ratio up regardless of how
/// fast the machine is.
#[test]
fn compaction_publish_is_short() {
    use std::sync::Arc;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named_publish");
    let storage = crate::types::StorageConfig::default();
    let store = NamedStore::create(
        &dir,
        "named_publish",
        &unblocked_spaces(),
        None,
        &IndexConfig::Flat,
        &storage,
    )
    .unwrap();
    let nodes = 4_000u32;
    let points: Vec<VectorPoint> = (0..nodes as u64).map(unblocked_point).collect();
    store.upsert_batch(&points).unwrap();
    // Rewriting every point tombstones the whole first generation, which is
    // then the only thing the compaction has to reclaim.
    store.upsert_batch(&points).unwrap();
    store.checkpoint().unwrap();

    let started = std::time::Instant::now();
    let epoch = crate::named_store::lifecycle::compaction_stage_epoch();
    let handle = {
        let store = Arc::clone(&store);
        std::thread::spawn(move || store.compact())
    };
    // Wait for this compaction to enter staging.
    while crate::named_store::lifecycle::compaction_stage_epoch() == epoch && !handle.is_finished()
    {
        std::thread::yield_now();
    }
    let mut staging_seen = false;
    // Watch for the staging window to close: everything after that is publish.
    while !handle.is_finished() {
        if crate::named_store::lifecycle::compaction_stage_active() {
            staging_seen = true;
        } else if staging_seen {
            break;
        }
        std::thread::yield_now();
    }
    let publish_started = std::time::Instant::now();
    let reclaimed = handle.join().unwrap().unwrap();
    let publish = publish_started.elapsed();
    let total = started.elapsed();

    assert!(reclaimed > 0);
    assert!(
        staging_seen,
        "the staging window closed before it could be observed; increase the row count"
    );
    eprintln!(
        "compaction split: staging {:?}, publish {:?}",
        total - publish,
        publish
    );
    // Publish is the generation commit: a manifest fsync, the handle swap, the
    // WAL truncate and deleting the old generation. It is a fixed cost — what
    // must never land here again is a per-row pass. The structural proof is
    // `graph_build_count() == 0` in
    // `compaction_remaps_graph_instead_of_rebuilding` plus the staged payload
    // index build; this bound only catches the gross regression of moving bulk
    // work back into the blocking window, so it is deliberately loose (an fsync
    // on a slow CI disk is not a bug).
    assert!(
        publish < std::time::Duration::from_secs(5),
        "publish took {publish:?} of {total:?}; bulk work moved back into the blocking phase"
    );
}

/// `payload_index_definition_survives_concurrent_compaction` (H): compaction
/// releases `inner` for its staging phase, so the definition entry points must
/// take `gate` too — otherwise a definition created mid-stage would be on disk
/// but overwritten in memory by the staged index manager.
#[test]
fn payload_index_definition_survives_concurrent_compaction() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named_index_defs");
    let storage = crate::types::StorageConfig::default();
    let store = NamedStore::create(
        &dir,
        "named_index_defs",
        &unblocked_spaces(),
        None,
        &IndexConfig::Flat,
        &storage,
    )
    .unwrap();
    let nodes = 6_000u32;
    let points: Vec<VectorPoint> = (0..nodes as u64).map(unblocked_point).collect();
    store.upsert_batch(&points).unwrap();
    store.upsert_batch(&points).unwrap();
    store.checkpoint().unwrap();

    let created = Arc::new(AtomicBool::new(false));
    let compactor = {
        let store = Arc::clone(&store);
        std::thread::spawn(move || store.compact())
    };
    // Wait for the staging window, then define an index from another thread.
    while !crate::named_store::lifecycle::compaction_stage_active() && !compactor.is_finished() {
        std::thread::yield_now();
    }
    if crate::named_store::lifecycle::compaction_stage_active() {
        store
            .create_payload_index("bucket", crate::types::PayloadSchemaType::Keyword)
            .unwrap();
        created.store(true, Ordering::Release);
    }
    let reclaimed = compactor.join().unwrap().unwrap();
    assert!(reclaimed > 0);

    let fields: Vec<String> = store
        .list_payload_indexes()
        .into_iter()
        .map(|(field, _)| field)
        .collect();
    assert!(
        fields.contains(&"bucket".to_string()),
        "the definition must survive the publish (in-memory: {fields:?})"
    );
    if created.load(Ordering::Acquire) {
        // And it is still there after a restart: the definition file and the
        // in-memory state agree.
        drop(store);
        let reopened = NamedStore::open(&dir, &storage).unwrap();
        let fields: Vec<String> = reopened
            .list_payload_indexes()
            .into_iter()
            .map(|(field, _)| field)
            .collect();
        assert!(
            fields.contains(&"bucket".to_string()),
            "the definition must survive a reopen: {fields:?}"
        );
    }
}

/// `concurrent_reads_and_writes_during_compaction_stay_consistent` (H): with
/// staging no longer holding `inner`, readers run against the old generation
/// while writers queue on `gate`. Repeated compactions under that load must not
/// lose a write, resurrect a reclaimed slot, or leave a staging directory
/// behind.
#[test]
fn concurrent_reads_and_writes_during_compaction_stay_consistent() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::Arc;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("named_concurrent");
    let storage = crate::types::StorageConfig::default();
    let store = NamedStore::create(
        &dir,
        "named_concurrent",
        &unblocked_spaces(),
        None,
        &IndexConfig::Flat,
        &storage,
    )
    .unwrap();
    let base = 400u64;
    store
        .upsert_batch(&(0..base).map(unblocked_point).collect::<Vec<_>>())
        .unwrap();
    store.checkpoint().unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let errors = Arc::new(AtomicU64::new(0));
    let reads = Arc::new(AtomicU64::new(0));
    let writes = Arc::new(AtomicU64::new(0));

    let readers: Vec<_> = (0..2)
        .map(|_| {
            let store = Arc::clone(&store);
            let stop = Arc::clone(&stop);
            let errors = Arc::clone(&errors);
            let reads = Arc::clone(&reads);
            std::thread::spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    let query = named_query("v", VectorData::dense(vec![3.0, 2.0, 1.5, 1.0]))
                        .with_payload(false);
                    match store.search(&query) {
                        Ok(results) if !results.is_empty() => {
                            reads.fetch_add(1, Ordering::Relaxed);
                        }
                        // An empty page while points exist is a correctness bug.
                        Ok(_) => {
                            errors.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(_) => {
                            errors.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            })
        })
        .collect();

    let writer = {
        let store = Arc::clone(&store);
        let stop = Arc::clone(&stop);
        let errors = Arc::clone(&errors);
        let writes = Arc::clone(&writes);
        std::thread::spawn(move || {
            let mut round = 0u64;
            while !stop.load(Ordering::Acquire) {
                // Overwrite a slice of the base points every round: each
                // overwrite tombstones the previous slot, which is exactly the
                // garbage a compaction reclaims.
                let batch: Vec<VectorPoint> = (0..50u64)
                    .map(|i| {
                        let id = (round * 50 + i) % base;
                        unblocked_point(id)
                            .with_payload_kv("round", serde_json::json!(round as i64))
                    })
                    .collect();
                if store.upsert_batch(&batch).is_err() {
                    errors.fetch_add(1, Ordering::Relaxed);
                }
                writes.fetch_add(batch.len() as u64, Ordering::Relaxed);
                round += 1;
            }
        })
    };

    // The writer only produces garbage once it has overwritten something. A bare
    // iteration budget finishes in microseconds on a fast machine -- before the
    // writer thread is even scheduled -- so bound the wait by wall time and
    // sleep (not yield) between attempts: sleeping also hands the compaction
    // `gate` to the writer instead of starving it in a tight re-lock loop.
    // Breaking early on writer errors keeps the diagnostic below truthful: a
    // genuinely broken writer fails on `errors`, not on a timeout.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let mut compactions = 0;
    while compactions < 3 && std::time::Instant::now() < deadline {
        if errors.load(Ordering::Relaxed) > 0 {
            break;
        }
        if store.compact().unwrap() > 0 {
            compactions += 1;
        } else {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    assert_eq!(
        compactions, 3,
        "the concurrent writer must produce reclaimable garbage"
    );
    stop.store(true, Ordering::Release);
    writer.join().unwrap();
    for reader in readers {
        reader.join().unwrap();
    }

    assert_eq!(
        errors.load(Ordering::Relaxed),
        0,
        "no read or write may fail"
    );
    assert!(reads.load(Ordering::Relaxed) > 0);
    assert!(writes.load(Ordering::Relaxed) > 0);

    // The collection is still whole: every base id resolves, with the payload
    // its last write left behind, and the live count matches.
    assert_eq!(store.count(), base);
    let mut seen = 0;
    for id in 0..base {
        let point = store
            .get(&PointId::from(format!("p{id}")))
            .unwrap()
            .unwrap_or_else(|| panic!("p{id} vanished"));
        assert!(
            point.payload.is_some(),
            "p{id} lost its payload across the compactions"
        );
        let expected = format!(
            "{:?}",
            VectorData::dense(vec![
                id as f32 + 1.0,
                (id % 13) as f32 + 1.0,
                (id % 7) as f32 + 0.5,
                1.0,
            ])
        );
        let actual = format!("{:?}", point.vectors.get("v").unwrap());
        assert_eq!(actual, expected, "p{id} has the wrong vector");
        seen += 1;
    }
    assert_eq!(seen, base);

    // No staging or scratch directory survives a finished compaction.
    let leftovers: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().to_string())
        .filter(|name| {
            name.contains("staging") || name.contains("rebuild") || name.starts_with(".old-")
        })
        .collect();
    assert!(
        leftovers.is_empty(),
        "scratch dirs left behind: {leftovers:?}"
    );
}
