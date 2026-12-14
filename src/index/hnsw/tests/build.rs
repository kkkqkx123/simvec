use super::*;

#[test]
pub(super) fn test_insert_and_probe_finds_blobs() {
    let data = blobs(15);
    let vectors: Vec<Vec<f32>> = data.iter().map(|(v, _)| v.clone()).collect();
    let (_dir, mmaps) = mmap_from(&vectors);
    let slots: Vec<u32> = (0..data.len() as u32).collect();

    let index = HnswIndex::build(
        &IndexBuildParams::new("col", DIM, DistanceMetric::Euclid, &slots, &mmaps, 128),
        &config(),
    )
    .unwrap();

    assert_eq!(index.node_count(), data.len());

    // Every query's top-10 must come from its own blob: the blobs sit
    // 50 units apart while members stay within ~1 unit of their center,
    // so cross-blob hits in the top-10 would indicate broken navigation.
    for (blob, center) in [[0.0f32; DIM], [50.0; DIM]].iter().enumerate() {
        let q = *center;
        let mut hits = index
            .probe_candidates_with_stats(
                24,
                10,
                &HnswSearchContext {
                    query: &q,
                    tombstones: Some(&all_live(data.len())),
                    vectors: &crate::index::MmapVectorAccess::new(&mmaps, 128, DIM),
                    segment_slots: 128,
                    slot_base: 0,
                    filter_mask: None,
                    quant: None,
                    query_norm: None,
                },
            )
            .unwrap()
            .0;
        assert!(hits.len() >= 10, "expected results");
        hits.sort_by(|a, b| b.0.total_cmp(&a.0));
        for &(_, slot) in hits.iter().take(10) {
            assert_eq!(
                data[slot as usize].1, blob,
                "slot {slot} from the wrong blob"
            );
        }
    }
}

#[test]
pub(super) fn test_incremental_insert_reaches_graph() {
    let data = blobs(10);
    let mut vectors: Vec<Vec<f32>> = data.iter().map(|(v, _)| v.clone()).collect();
    let (_dir, mmaps) = mmap_from(&vectors);
    let slots: Vec<u32> = (0..data.len() as u32).collect();
    let index = HnswIndex::build(
        &IndexBuildParams::new("col", DIM, DistanceMetric::Euclid, &slots, &mmaps, 256),
        &config(),
    )
    .unwrap();

    // Insert one extra far-away point through the incremental path.
    vectors.push(vec![-100.0; DIM]);
    let (_dir2, mmaps2) = mmap_from(&vectors);
    let new_slot = data.len() as u32;
    let v = vec![-100.0f32; DIM];
    index.insert(new_slot, &v, &mmaps2, 256, 0);
    assert_eq!(index.node_count(), data.len() + 1);

    let hits = index
        .probe_candidates_with_stats(
            64,
            5,
            &HnswSearchContext {
                query: &[-100.0; DIM],
                tombstones: Some(&all_live(vectors.len())),
                vectors: &crate::index::MmapVectorAccess::new(&mmaps2, 256, DIM),
                segment_slots: 256,
                slot_base: 0,
                filter_mask: None,
                quant: None,
                query_norm: None,
            },
        )
        .unwrap()
        .0;
    assert!(
        hits.iter().any(|&(_, s)| s == new_slot),
        "incrementally inserted point must be reachable"
    );
}

#[test]
pub(super) fn test_overwrite_insert_counts_staleness() {
    let data = blobs(6);
    let vectors: Vec<Vec<f32>> = data.iter().map(|(v, _)| v.clone()).collect();
    let (_dir, mmaps) = mmap_from(&vectors);
    let slots: Vec<u32> = (0..data.len() as u32).collect();
    let index = HnswIndex::build(
        &IndexBuildParams::new("col", DIM, DistanceMetric::Euclid, &slots, &mmaps, 64),
        &config(),
    )
    .unwrap();
    assert_eq!(index.overwrites_since_build(), 0);

    let before = index.node_count();
    for _ in 0..3 {
        index.insert(0, &vectors[0], &mmaps, 64, 0);
    }
    assert_eq!(index.node_count(), before, "overwrite keeps the position");
    assert_eq!(
        index.overwrites_since_build(),
        3,
        "each overwrite must bump the staleness counter"
    );
}

#[test]
pub(super) fn test_dedicated_pool_build_matches_sequential_topology() {
    let data = blobs(12);
    let vectors: Vec<Vec<f32>> = data.iter().map(|(v, _)| v.clone()).collect();
    let (_dir, mmaps) = mmap_from(&vectors);
    let slots: Vec<u32> = (0..data.len() as u32).collect();

    let sequential = HnswIndex::build(
        &IndexBuildParams::new("col", DIM, DistanceMetric::Euclid, &slots, &mmaps, 128),
        &config(),
    )
    .unwrap();
    let threaded_cfg = HnswConfig {
        max_indexing_threads: Some(1),
        ..config()
    };
    let threaded = HnswIndex::build(
        &IndexBuildParams::new("col", DIM, DistanceMetric::Euclid, &slots, &mmaps, 128),
        &threaded_cfg,
    )
    .unwrap();

    type Topology = (Option<(u32, i32)>, Vec<(u32, u8, Vec<Vec<u32>>)>);
    fn topology(index: &HnswIndex) -> Topology {
        let p = index.to_persisted();
        (
            p.entry,
            p.nodes
                .into_iter()
                .map(|n| (n.slot, n.level, n.neighbors))
                .collect(),
        )
    }
    assert_eq!(
        topology(&sequential),
        topology(&threaded),
        "a dedicated single-thread pool must not change the built graph"
    );
}

#[test]
pub(super) fn test_multiworker_build_registers_all_and_keeps_recall() {
    let n = 50;
    let mut vectors: Vec<Vec<f32>> = Vec::with_capacity(n);
    let mut state = SplitMix64::new(7);
    for _ in 0..n {
        vectors.push(
            (0..DIM)
                .map(|_| (state.next_u64() % 1000) as f32 / 100.0)
                .collect(),
        );
    }
    let (_dir, mmaps) = mmap_from(&vectors);
    let slots: Vec<u32> = (0..n as u32).collect();
    let workers_cfg = HnswConfig {
        max_indexing_threads: Some(4),
        ..config()
    };
    let index = HnswIndex::build(
        &IndexBuildParams::new("col", DIM, DistanceMetric::Euclid, &slots, &mmaps, 128),
        &workers_cfg,
    )
    .unwrap();
    assert_eq!(
        index.node_count(),
        n,
        "every slot must be registered exactly once"
    );

    let q = vec![5.0f32; DIM];
    let mut exact: Vec<(f32, u32)> = vectors
        .iter()
        .enumerate()
        .map(|(i, v)| {
            (
                crate::distance::distance(DistanceMetric::Euclid, &q, v),
                i as u32,
            )
        })
        .collect();
    exact.sort_by(|a, b| a.0.total_cmp(&b.0));
    let truth: HashSet<u32> = exact[..5].iter().map(|&(_, s)| s).collect();

    let hits = index
        .probe_candidates_with_stats(
            32,
            5,
            &HnswSearchContext {
                query: &q,
                tombstones: Some(&all_live(n)),
                vectors: &crate::index::MmapVectorAccess::new(&mmaps, 128, DIM),
                segment_slots: 128,
                slot_base: 0,
                filter_mask: None,
                quant: None,
                query_norm: None,
            },
        )
        .unwrap()
        .0;
    let found = hits.iter().filter(|&&(_, s)| truth.contains(&s)).count();
    assert!(
        found >= 3,
        "concurrent build must keep the recall bar, got {found}/5"
    );
}

#[test]
pub(super) fn test_multiworker_build_with_more_workers_than_points() {
    let data = blobs(12);
    let vectors: Vec<Vec<f32>> = data.iter().map(|(v, _)| v.clone()).collect();
    let (_dir, mmaps) = mmap_from(&vectors);
    let slots: Vec<u32> = (0..data.len() as u32).collect();
    let workers_cfg = HnswConfig {
        max_indexing_threads: Some(8),
        ..config()
    };
    let index = HnswIndex::build(
        &IndexBuildParams::new("col", DIM, DistanceMetric::Euclid, &slots, &mmaps, 128),
        &workers_cfg,
    )
    .unwrap();
    assert_eq!(index.node_count(), data.len());
    assert!(
        index.to_persisted().entry.is_some(),
        "exactly one entry point must survive concurrent first inserts"
    );
}

#[test]
pub(super) fn test_stale_ratio_tracks_overwrite_count() {
    let data = blobs(6);
    let vectors: Vec<Vec<f32>> = data.iter().map(|(v, _)| v.clone()).collect();
    let (_dir, mmaps) = mmap_from(&vectors);
    let slots: Vec<u32> = (0..data.len() as u32).collect();
    let index = HnswIndex::build(
        &IndexBuildParams::new("col", DIM, DistanceMetric::Euclid, &slots, &mmaps, 64),
        &config(),
    )
    .unwrap();
    assert_eq!(index.stale_ratio(), 0.0);

    // Each already-present insert bumps the count, so the ratio is count /
    // built_at_live_count. Magnitude no longer matters: the distance-delta
    // leg was removed with N1a (overwrites go to appended slots).
    // `blobs(6)` yields 6 vectors per blob across two blobs = 12 live points.
    let base = data.len() as f64;
    index.insert(0, &vectors[0], &mmaps, 64, 0);
    assert!((index.stale_ratio() - 1.0 / base).abs() < 1e-9);

    index.insert(1, &vectors[1], &mmaps, 64, 0);
    assert!((index.stale_ratio() - 2.0 / base).abs() < 1e-9);
}

#[test]
pub(super) fn test_concurrent_insert_and_probe_exercises_version_reload() {
    // Writers keep mutating adjacency lists while a reader hammers the
    // probe path; the concurrent phase must stay correct under that overlap.
    // The reload branch itself is then exercised deterministically by
    // injecting a version change between the two snapshots, so the assertion
    // no longer depends on hitting a scheduler-timing window.
    let base = blobs(30);
    let mut vectors: Vec<Vec<f32>> = base.iter().map(|(v, _)| v.clone()).collect();
    // Extra slots inserted by the writer threads, clustered on blob 1 so
    // reverse-links keep mutating the same hub neighborhoods. Sized for
    // `ROUNDS` contention rounds below; only the inserted prefix counts in
    // the final node assertion.
    const ROUNDS: usize = 8;
    const PER_ROUND: usize = 100;
    let extra: Vec<Vec<f32>> = (0..ROUNDS * PER_ROUND)
        .map(|i| {
            let mut v = vec![50.0f32; DIM];
            v[i % DIM] += (i % 11) as f32 * 0.1;
            v
        })
        .collect();
    vectors.extend(extra.iter().cloned());
    let (_dir, mmaps) = mmap_from(&vectors);

    let initial: Vec<u32> = (0..base.len() as u32).collect();
    let metrics = Arc::new(Metrics::default());
    let mut index = HnswIndex::build(
        &IndexBuildParams::new("col", DIM, DistanceMetric::Euclid, &initial, &mmaps, 256),
        &config(),
    )
    .unwrap();
    index.set_metrics(Arc::clone(&metrics));
    let index = Arc::new(index);

    let first_extra = base.len() as u32;
    let total_slots = vectors.len();
    // Contention is sampled in bounded rounds with fresh slots per round:
    // concurrent inserts must not panic or change the expected node count,
    // while a real version change may or may not land mid-read on a given
    // schedule. The deterministic injection below covers the reload branch.
    let extra = std::sync::Arc::new(extra);
    let mut inserted: u32 = 0;
    for _ in 0..ROUNDS {
        let round_base = first_extra + inserted;
        let round_off = inserted as usize;
        let round_extra = std::sync::Arc::clone(&extra);
        let writer_mmaps = mmaps.clone();
        let writer_index = Arc::clone(&index);
        let writer = std::thread::spawn(move || {
            for i in 0..PER_ROUND as u32 {
                writer_index.insert(
                    round_base + i,
                    &round_extra[round_off + i as usize],
                    &writer_mmaps,
                    256,
                    0,
                );
            }
        });

        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let reader_index = Arc::clone(&index);
        let reader_stop = Arc::clone(&stop);
        // Like the writer, the reader needs its own owned segment list: a
        // `move` closure captures by value and borrows its own capture, so
        // sharing the outer `mmaps` across rounds would be a use-after-move.
        let reader_mmaps = mmaps.clone();
        let reader = std::thread::spawn(move || {
            while !reader_stop.load(std::sync::atomic::Ordering::Relaxed) {
                for _ in 0..50 {
                    let _ = reader_index.probe_candidates_with_stats(
                        8,
                        5,
                        &HnswSearchContext {
                            query: &[50.0; DIM],
                            tombstones: Some(&all_live(total_slots)),
                            vectors: &crate::index::MmapVectorAccess::new(&reader_mmaps, 256, DIM),
                            segment_slots: 256,
                            slot_base: 0,
                            filter_mask: None,
                            quant: None,
                            query_norm: None,
                        },
                    );
                }
            }
        });

        writer.join().unwrap();
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        reader.join().unwrap();
        inserted += PER_ROUND as u32;
    }

    assert_eq!(index.node_count(), base.len() + inserted as usize);
    // Force the double-read mismatch on a fresh probe, then reload the
    // neighborhood and keep the same result contract as any other probe.
    index
        .inject_version_change
        .store(true, std::sync::atomic::Ordering::Release);
    let hits = index
        .probe_candidates_with_stats(
            8,
            5,
            &HnswSearchContext {
                query: &[50.0; DIM],
                tombstones: Some(&all_live(total_slots)),
                vectors: &crate::index::MmapVectorAccess::new(&mmaps, total_slots as u32, DIM),
                segment_slots: total_slots as u32,
                slot_base: 0,
                filter_mask: None,
                quant: None,
                query_norm: None,
            },
        )
        .unwrap()
        .0;
    assert!(hits.iter().all(|(_, slot)| (*slot as usize) < total_slots));
    assert!(
        !index
            .inject_version_change
            .load(std::sync::atomic::Ordering::Acquire),
        "injected version change must be consumed by the reload path"
    );
    assert!(
        metrics.snapshot().search_version_reloads > 0,
        "write/read contention must exercise the version double-read reload path"
    );
}
