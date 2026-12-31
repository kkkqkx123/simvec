use super::*;
use crate::storage::postings::Postings;

fn postings_with(df_terms: &[(u32, u32)]) -> Postings {
    let dir = tempfile::tempdir().unwrap();
    // Keep the tempdir alive by leaking it: the test is short-lived and
    // Postings holds mmap handles into the directory.
    let path = dir.keep();
    let p = Postings::open(&path, None).unwrap();
    for (term, count) in df_terms {
        for slot in 0..*count {
            p.index(slot, &[*term], &[1.0]).unwrap();
        }
    }
    p.flush(Some(1)).unwrap();
    p
}

#[test]
fn idf_none_keeps_weights_unchanged() {
    let p = postings_with(&[(1, 2)]);
    let weights = apply_idf_weights(SparseModifier::None, &[1, 2], &[0.5, 2.0], &p, 100);
    assert_eq!(weights, vec![0.5, 2.0]);
}

#[test]
fn idf_upweights_rare_terms_and_downweights_common_terms() {
    // live=100: term 1 is rare (df=1), term 2 is common (df=90).
    let p = postings_with(&[(1, 1), (2, 90)]);
    let weights = apply_idf_weights(SparseModifier::Idf, &[1, 2], &[1.0, 1.0], &p, 100);
    // idf(rare) = ln((100-1+0.5)/(1+0.5)+1) = ln(67.33) ~ 4.2
    // idf(common) = ln((100-90+0.5)/(90+0.5)+1) = ln(1.116) ~ 0.11
    assert!(
        weights[0] > weights[1] * 10.0,
        "rare term must dominate: {weights:?}"
    );
    assert!(weights[0] > 1.0, "rare term upweighted: {weights:?}");
    assert!(weights[1] > 0.0 && weights[1] < 1.0);
}

#[test]
fn planner_prefers_full_scan_when_df_sum_exceeds_live() {
    // One frequent term with df=100; Σdf = 100 > 2*live = 20.
    let p = postings_with(&[(1, 100)]);
    assert!(
        !prefer_posting_scan(&p, &[1], 10, None, None),
        "fat posting should prefer a full scan"
    );
}

#[test]
fn planner_prefers_postings_for_rare_terms() {
    let p = postings_with(&[(1, 1), (2, 2)]);
    assert!(
        prefer_posting_scan(&p, &[1, 2], 1000, None, None),
        "rare terms should use postings"
    );
}

#[test]
fn planner_prefers_full_scan_for_selective_filter() {
    // Rare terms would normally take the posting path, but a filter whose
    // cardinality upper bound is below the threshold must force a scan.
    let p = postings_with(&[(1, 1), (2, 2)]);
    assert!(!prefer_posting_scan(&p, &[1, 2], 1000, Some(42), None));
    assert!(!prefer_posting_scan(&p, &[1, 2], 1000, Some(4999), None));
    assert!(prefer_posting_scan(&p, &[1, 2], 1000, Some(5000), None));
}

#[test]
fn planner_honors_per_space_threshold_override() {
    let p = postings_with(&[(1, 1), (2, 2)]);
    assert!(!prefer_posting_scan(&p, &[1, 2], 1000, Some(42), Some(100)));
    assert!(prefer_posting_scan(&p, &[1, 2], 1000, Some(42), Some(40)));
}

#[test]
fn topk_collector_matches_truncate_topk_including_ties() {
    // Scores descend with repeats at the boundary: ties keep the smaller
    // slots, exactly like the sort-based truncation.
    let input: Vec<(u32, f32)> = (0..50u32)
        .map(|slot| (slot, ((50 - slot) / 5) as f32))
        .collect();
    // need == 0 is unreachable in the search paths (limit 0 returns early)
    // and intentionally collects nothing here, unlike truncate_topk which
    // sorts in place; every reachable window must match it exactly.
    let mut empty = TopKCollector::new(0, 0);
    empty.push(1, 1.0);
    assert!(empty.finish().is_empty());
    for (offset, limit) in [(0, 1), (0, 7), (3, 7), (40, 7), (0, 100)] {
        let mut expected = input.clone();
        truncate_topk(&mut expected, offset, limit);
        let mut collector = TopKCollector::new(offset, limit);
        for (slot, score) in &input {
            collector.push(*slot, *score);
        }
        assert_eq!(collector.finish(), expected, "offset={offset} limit={limit}");
    }
}

fn sorted_top(scores: Vec<(u32, f32)>, k: usize) -> Vec<(u32, f32)> {
    let mut s = scores;
    truncate_topk(&mut s, 0, k);
    s
}

#[test]
fn pruned_single_term_dot_matches_exact_topk() {
    // 200 slots, distinct weights so the early-out actually fires.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.keep();
    let p = Postings::open(&path, None).unwrap();
    for slot in 0..200u32 {
        p.index(slot, &[7], &[(slot as f32) * 0.01]).unwrap();
    }
    p.flush(Some(1)).unwrap();

    let exact =
        sparse_candidate_scores(&p, &HashMap::new(), &[7], &[1.0], DistanceMetric::Dot, None)
            .unwrap();
    let pruned = sparse_candidate_scores_pruned(
        &p,
        &HashMap::new(),
        &[7],
        &[1.0],
        DistanceMetric::Dot,
        10,
        None,
    )
    .unwrap();
    assert_eq!(sorted_top(exact, 10), sorted_top(pruned, 10));
}

/// Negative query weights make the bound non-monotone, so the pruned
/// entry point must delegate to the exact accumulation and still return
/// every candidate.
#[test]
fn pruned_disables_itself_for_negative_weights() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.keep();
    let p = Postings::open(&path, None).unwrap();
    for slot in 0..20u32 {
        p.index(slot, &[3, 4], &[1.0, 2.0]).unwrap();
    }
    p.flush(Some(1)).unwrap();
    let exact_multi = sparse_candidate_scores(
        &p,
        &HashMap::new(),
        &[3, 4],
        &[1.0, 1.0],
        DistanceMetric::Dot,
        None,
    )
    .unwrap();
    let via_pruned_multi = sparse_candidate_scores_pruned(
        &p,
        &HashMap::new(),
        &[3, 4],
        &[1.0, 1.0],
        DistanceMetric::Dot,
        5,
        None,
    )
    .unwrap();
    assert_eq!(sorted_top(exact_multi, 5), sorted_top(via_pruned_multi, 5));

    // Negative query weight disables pruning: full candidate set returned.
    let exact_neg = sparse_candidate_scores(
        &p,
        &HashMap::new(),
        &[3],
        &[-1.0],
        DistanceMetric::Dot,
        None,
    )
    .unwrap();
    let via_pruned_neg = sparse_candidate_scores_pruned(
        &p,
        &HashMap::new(),
        &[3],
        &[-1.0],
        DistanceMetric::Dot,
        5,
        None,
    )
    .unwrap();
    assert_eq!(sorted_top(exact_neg, 20), sorted_top(via_pruned_neg, 20));
}

/// A two-term Dot query is pruned as well, and pruning must not change a
/// single score: the merge keeps per-term weights of slots that share a
/// term while leaving others behind.
#[test]
fn pruned_multiterm_dot_matches_exact() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.keep();
    let p = Postings::open(&path, None).unwrap();
    // Term 1 is rare and heavy, term 2 is common and light; half the
    // slots carry both, the rest only the common term.
    for slot in 0..120u32 {
        let mut indices = vec![2u32];
        let mut values = vec![0.01 * slot as f32];
        if slot % 3 == 0 {
            indices.push(1);
            values.push(1.0 + slot as f32 * 0.5);
        }
        p.index(slot, &indices, &values).unwrap();
    }
    p.flush(Some(1)).unwrap();

    let query_indices = [1u32, 2];
    let query_values = [1.0f32, 0.5];
    let exact = sparse_candidate_scores(
        &p,
        &HashMap::new(),
        &query_indices,
        &query_values,
        DistanceMetric::Dot,
        None,
    )
    .unwrap();
    let pruned = sparse_candidate_scores_pruned(
        &p,
        &HashMap::new(),
        &query_indices,
        &query_values,
        DistanceMetric::Dot,
        8,
        None,
    )
    .unwrap();
    let exact_top = sorted_top(exact, 8);
    let pruned_top = sorted_top(pruned, 8);
    assert_eq!(exact_top.len(), 8);
    assert_eq!(exact_top, pruned_top);
}

/// A filter must not resurrect pruned-away slots: rejected candidates are
/// advanced past, accepted ones are scored exactly as the unpruned path.
#[test]
fn pruned_multiterm_respects_filter() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.keep();
    let p = Postings::open(&path, None).unwrap();
    for slot in 0..60u32 {
        p.index(slot, &[5, 6], &[slot as f32 * 0.1, 0.5]).unwrap();
    }
    p.flush(Some(1)).unwrap();
    let keep_even = |slot: u32| -> Result<bool> { Ok(slot.is_multiple_of(2)) };
    let mut exact_accept = keep_even;
    let exact = sparse_candidate_scores(
        &p,
        &HashMap::new(),
        &[5, 6],
        &[1.0, 1.0],
        DistanceMetric::Dot,
        Some(&mut exact_accept),
    )
    .unwrap();
    let mut pruned_accept = keep_even;
    let pruned = sparse_candidate_scores_pruned(
        &p,
        &HashMap::new(),
        &[5, 6],
        &[1.0, 1.0],
        DistanceMetric::Dot,
        5,
        Some(&mut pruned_accept),
    )
    .unwrap();
    let exact_top = sorted_top(exact, 5);
    assert_eq!(exact_top, sorted_top(pruned, 5));
    assert!(exact_top.iter().all(|(slot, _)| slot % 2 == 0));
}

/// Scoring with a preprocessed MultiQueryScorer must match the
/// un-cached `max_sim` path within 1e-4 for every metric.
#[test]
fn multi_query_scorer_matches_naive_max_sim() {
    use crate::types::{MultiVector, VectorData};

    let query = MultiVector::new(vec![
        vec![0.2, 0.5, -0.1, 0.9],
        vec![1.0, 0.0, 0.3, 0.4],
        vec![0.0, 0.7, 0.7, 0.0],
    ]);
    // Deterministic pseudo-random stored sub-vectors.
    let stored: Vec<f32> = (0..(6 * 4))
        .map(|i| ((i * 37 + 11) % 97) as f32 / 97.0 - 0.5)
        .collect();

    for metric in [
        DistanceMetric::Cosine,
        DistanceMetric::Dot,
        DistanceMetric::Euclid,
        DistanceMetric::Manhattan,
    ] {
        let baseline = max_sim(&query, &stored, 4, metric);
        let view = VectorData::Multi(query.clone());
        let scorer = MultiQueryScorer::new(&query, metric);
        let optimized = match &view {
            VectorData::Multi(mv) => scorer.score(mv, &stored, 4),
            _ => unreachable!(),
        };
        assert!(
            (baseline - optimized).abs() < 1e-4,
            "{metric:?}: baseline {baseline} vs scorer {optimized}"
        );
    }
}

/// Zero-norm query sub-vectors must keep the naive zero-score edge case.
#[test]
fn multi_query_scorer_zero_norm_matches() {
    use crate::types::MultiVector;
    let query = MultiVector::new(vec![vec![0.0; 4], vec![1.0, 0.0, 0.0, 0.0]]);
    let stored = vec![0.1f32, 0.2, 0.3, 0.4, 0.9, 0.0, 0.0, 0.0];
    let baseline = max_sim(&query, &stored, 4, DistanceMetric::Cosine);
    let scorer = MultiQueryScorer::new(&query, DistanceMetric::Cosine);
    let optimized = scorer.score(&query, &stored, 4);
    assert!((baseline - optimized).abs() < 1e-4);
}
