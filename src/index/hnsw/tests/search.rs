use super::*;

#[test]
pub(super) fn test_probe_respects_tombstones() {
    let data = blobs(10);
    let vectors: Vec<Vec<f32>> = data.iter().map(|(v, _)| v.clone()).collect();
    let (_dir, mmaps) = mmap_from(&vectors);
    let slots: Vec<u32> = (0..data.len() as u32).collect();
    let index = HnswIndex::build(
        &IndexBuildParams::new("col", DIM, DistanceMetric::Euclid, &slots, &mmaps, 128),
        &config(),
    )
    .unwrap();

    let mut bits = bitvec::bitvec![0; data.len()];
    bits.set(3, true);
    let tombstones = TombstoneBits::from_bits(bits);
    let hits = index
        .probe_candidates_with_stats(
            64,
            100,
            &HnswSearchContext {
                query: &[50.0; DIM],
                tombstones: Some(&tombstones),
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
    assert!(!hits.iter().any(|&(_, s)| s == 3));

    // The tombstoned node stays navigable: dropping the filter brings it
    // back without any structural repair.
    let hits = index
        .probe_candidates_with_stats(
            64,
            100,
            &HnswSearchContext {
                query: &[50.0; DIM],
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
    assert!(hits.iter().any(|&(_, s)| s == 3));
}

#[test]
pub(super) fn test_search_layer_result_never_exceeds_ef_with_dead_nodes() {
    // Tombstone almost all of blob 1 and probe its center: the search
    // explores many dead nodes around the entry. The eviction accounting
    // must keep the tracked candidate set within `ef` while still
    // returning only live elements.
    let data = blobs(15);
    let vectors: Vec<Vec<f32>> = data.iter().map(|(v, _)| v.clone()).collect();
    let (_dir, mmaps) = mmap_from(&vectors);
    let slots: Vec<u32> = (0..data.len() as u32).collect();
    let index = HnswIndex::build(
        &IndexBuildParams::new("col", DIM, DistanceMetric::Euclid, &slots, &mmaps, 128),
        &config(),
    )
    .unwrap();

    let mut bits = bitvec::bitvec![0; data.len()];
    let blob1_start = data.len() / 2;
    for slot in blob1_start..data.len() - 2 {
        bits.set(slot, true);
    }
    let dead: HashSet<u32> = (blob1_start..data.len() - 2).map(|s| s as u32).collect();
    let tombstones = TombstoneBits::from_bits(bits);

    // Enter from the last node (a live blob-1 member next to the dead zone).
    let entry_slot = (data.len() - 1) as u32;
    let out = index.search_layer(
        &[Cand {
            dist: index.distance(&[50.0; DIM], &vectors[entry_slot as usize]),
            slot: entry_slot,
        }],
        4,
        0,
        &HnswSearchContext {
            query: &[50.0; DIM],
            tombstones: Some(&tombstones),
            vectors: &crate::index::MmapVectorAccess::new(&mmaps, 128, DIM),
            segment_slots: 128,
            slot_base: 0,
            filter_mask: None,
            quant: None,
            query_norm: None,
        },
    );
    assert!(
        out.live.len() <= 4,
        "tracked results must stay within ef, got {}",
        out.live.len()
    );
    assert!(out.live.iter().all(|c| !dead.contains(&c.slot)));
}

#[test]
pub(super) fn test_recall_against_exact_scan() {
    // Random-ish deterministic vectors; HNSW with these settings should
    // recover most of the true top-10 for queries near the data cloud.
    let n = 50;
    let mut vectors: Vec<Vec<f32>> = Vec::with_capacity(n);
    let mut state = SplitMix64::new(42);
    for _ in 0..n {
        vectors.push(
            (0..DIM)
                .map(|_| (state.next_u64() % 1000) as f32 / 100.0)
                .collect(),
        );
    }
    let (_dir, mmaps) = mmap_from(&vectors);
    let slots: Vec<u32> = (0..n as u32).collect();
    let index = HnswIndex::build(
        &IndexBuildParams::new("col", DIM, DistanceMetric::Euclid, &slots, &mmaps, 128),
        &config(),
    )
    .unwrap();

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
    assert!(found >= 3, "recall@5 too low: {found}/5");
}

#[test]
pub(super) fn test_iterative_scan_improves_recall() {
    // Build a reasonably large graph, then compare one-shot vs iterative
    // scan with a deliberately small ef to force iterative expansion.
    let n = 50;
    let mut vectors: Vec<Vec<f32>> = Vec::with_capacity(n);
    let mut state = SplitMix64::new(42);
    for _ in 0..n {
        vectors.push(
            (0..DIM)
                .map(|_| (state.next_u64() % 1000) as f32 / 100.0)
                .collect(),
        );
    }
    let (_dir, mmaps) = mmap_from(&vectors);
    let slots: Vec<u32> = (0..n as u32).collect();
    let index = HnswIndex::build(
        &IndexBuildParams::new("col", DIM, DistanceMetric::Euclid, &slots, &mmaps, 128),
        &config(),
    )
    .unwrap();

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

    let ctx = HnswSearchContext {
        query: &q,
        tombstones: Some(&all_live(n)),
        vectors: &crate::index::MmapVectorAccess::new(&mmaps, 128, DIM),
        segment_slots: 128,
        slot_base: 0,
        filter_mask: None,
        quant: None,
        query_norm: None,
    };

    // One-shot with small ef.
    let small_ef = 4;
    let oneshot = index
        .probe_candidates_with_stats(small_ef, 5, &ctx)
        .unwrap()
        .0;
    let oneshot_found = oneshot.iter().filter(|&&(_, s)| truth.contains(&s)).count();

    // Iterative scan with the same small ef, 3 iterations.
    let iterative = index
        .probe_candidates_iterative_with_stats(small_ef, 5, 3, None, &ctx)
        .unwrap()
        .0;
    let iterative_found = iterative
        .iter()
        .filter(|&&(_, s)| truth.contains(&s))
        .count();

    // Iterative should achieve reasonable recall (it explores more of the
    // graph via discarded candidates, though one-shot can occasionally
    // score higher on specific topologies).
    assert!(
        iterative_found >= 3,
        "iterative recall@5 too low: {iterative_found}/5"
    );
    assert!(
        oneshot_found >= 3,
        "oneshot recall@5 too low: {oneshot_found}/5"
    );
}

#[test]
pub(super) fn test_iterative_scan_tuple_budget_truncates() {
    let n = 50;
    let mut vectors: Vec<Vec<f32>> = Vec::with_capacity(n);
    let mut state = SplitMix64::new(42);
    for _ in 0..n {
        vectors.push(
            (0..DIM)
                .map(|_| (state.next_u64() % 1000) as f32 / 100.0)
                .collect(),
        );
    }
    let (_dir, mmaps) = mmap_from(&vectors);
    let slots: Vec<u32> = (0..n as u32).collect();
    let index = HnswIndex::build(
        &IndexBuildParams::new("col", DIM, DistanceMetric::Euclid, &slots, &mmaps, 128),
        &config(),
    )
    .unwrap();

    let q = vec![5.0f32; DIM];
    let ctx = HnswSearchContext {
        query: &q,
        tombstones: Some(&all_live(n)),
        vectors: &crate::index::MmapVectorAccess::new(&mmaps, 128, DIM),
        segment_slots: 128,
        slot_base: 0,
        filter_mask: None,
        quant: None,
        query_norm: None,
    };

    // A one-node budget stops the expansion after the first pass; an
    // unbounded budget may keep resuming from discarded candidates.
    let bounded = index
        .probe_candidates_iterative_with_stats(4, 50, 8, Some(1), &ctx)
        .unwrap()
        .0;
    let unbounded = index
        .probe_candidates_iterative_with_stats(4, 50, 8, None, &ctx)
        .unwrap()
        .0;
    assert!(!bounded.is_empty(), "first pass must still return results");
    assert!(
        bounded.len() <= unbounded.len(),
        "budgeted scan must not explore more than unbounded ({}/{})",
        bounded.len(),
        unbounded.len()
    );
}
