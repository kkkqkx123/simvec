use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::error::{Result, VectorSearchError};
use crate::storage::postings::{PostingCursor, Postings};
use crate::types::{DistanceMetric, SparseModifier, VectorData, VectorView};

/// Multiply each query weight by its inverse document frequency.
///
/// Uses Qdrant's smoothed formula `ln((n - df + 0.5)/(df + 0.5) + 1)` with
/// `n = live` and `df` from the posting index. Only the query side changes:
/// stored posting weights and sparse norms are left untouched, so cosine
/// scoring stays internally consistent (the query norm is computed from the
/// adjusted weights by the caller). Negative/zero df is clamped to keep the
/// logarithm well-defined.
pub(crate) fn apply_idf_weights(
    modifier: SparseModifier,
    indices: &[u32],
    values: &[f32],
    postings: &Postings,
    live: u64,
) -> Vec<f32> {
    if modifier != SparseModifier::Idf {
        return values.to_vec();
    }
    let n = live as f64;
    indices
        .iter()
        .zip(values.iter())
        .map(|(term, weight)| {
            let df = postings.document_frequency(*term) as f64;
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0)
                .max(f64::MIN_POSITIVE)
                .ln();
            *weight * idf as f32
        })
        .collect()
}

/// Score a query against a stored vector borrowed from the blob file.
#[allow(dead_code)]
pub(crate) fn score_view(
    query: &VectorData,
    stored: &VectorView<'_>,
    metric: crate::types::DistanceMetric,
) -> f32 {
    score_view_with_norm(query, stored, metric, None)
}

/// Same as [`score_view`], but lets a full-scan caller pass a query norm that
/// was computed once per query instead of once per candidate.
pub(crate) fn score_view_with_norm(
    query: &VectorData,
    stored: &VectorView<'_>,
    metric: crate::types::DistanceMetric,
    query_norm: Option<f32>,
) -> f32 {
    match (query, stored) {
        (
            VectorData::Sparse {
                indices: q_idx,
                values: q_val,
            },
            VectorView::Sparse {
                indices: d_idx,
                values: d_val,
            },
        ) => sparse_score_with_norm(q_idx, q_val, d_idx, d_val, metric, query_norm),
        (VectorData::Multi(q), VectorView::Multi { flat, dim }) => max_sim(q, flat, *dim, metric),
        (VectorData::Dense(q), VectorView::Dense(d)) => dense_similarity(q, d, metric),
        _ => 0.0,
    }
}

/// Accumulate dot contributions directly from posting lists.
///
/// This avoids reconstructing and merging every candidate's sparse vector.
/// `accept` is evaluated lazily for each posting hit that first appears and
/// its verdict cached per slot, so a filter never forces a full scan of live
/// slots — only slots that actually share a query term are tested. A `None`
/// accept means no filter and every posting hit is accumulated.
///
/// Postings still hold tombstoned slots (removing one entry would rewrite the
/// record that contains it); those candidates are dropped by the caller, which
/// is where the live slot table is consulted anyway.
pub(crate) fn sparse_candidate_scores(
    postings: &Postings,
    norms: &HashMap<u32, f32>,
    indices: &[u32],
    values: &[f32],
    metric: DistanceMetric,
    mut accept: Option<&mut dyn FnMut(u32) -> Result<bool>>,
) -> Result<Vec<(u32, f32)>> {
    let mut scores: HashMap<u32, f32> = HashMap::new();
    let mut verdicts: HashMap<u32, bool> = HashMap::new();
    // `visit` cannot propagate an error out of its callback, so the first one
    // is parked here and re-raised before returning.
    let mut failure: Option<VectorSearchError> = None;
    for (index, weight) in indices.iter().zip(values.iter()) {
        postings.visit(*index, |slot, stored_weight| {
            if failure.is_some() {
                return;
            }
            if let Some(accept) = accept.as_mut() {
                let keep = match verdicts.entry(slot) {
                    std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                    std::collections::hash_map::Entry::Vacant(entry) => match accept(slot) {
                        Ok(verdict) => *entry.insert(verdict),
                        Err(error) => {
                            failure = Some(error);
                            return;
                        }
                    },
                };
                if !keep {
                    return;
                }
            }
            *scores.entry(slot).or_default() += *weight * stored_weight;
        });
    }
    if let Some(error) = failure {
        return Err(error);
    }
    if metric == DistanceMetric::Cosine {
        let query_norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();
        if query_norm == 0.0 {
            return Ok(Vec::new());
        }
        for (slot, score) in scores.iter_mut() {
            let stored_norm = norms.get(slot).copied().unwrap_or(0.0);
            *score = if stored_norm == 0.0 {
                0.0
            } else {
                *score / (query_norm * stored_norm)
            };
        }
    }
    // Zero-contribution candidates are not results: an all-zero query must
    // not surface every point sharing a term with a score of zero.
    Ok(scores
        .into_iter()
        .filter(|(_, score)| *score != 0.0)
        .collect())
}

/// Wrapper giving `f32` a total order for the min-heap without a new crate.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ScoreKey(f32);

impl Eq for ScoreKey {}

impl PartialOrd for ScoreKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ScoreKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Top-K posting accumulation with an early-out bound.
///
/// The bound stays exact by covering every query shape explicitly:
///
/// - **Dot, all query weights non-negative**: a candidate's score is
///   `Σ_term q_w · w_term`, and each term's contribution for a slot that has
///   not been finalized yet is bounded by `q_w · cursor.max_next_weight()`.
///   Summing that bound over all terms gives a sound upper bound on any
///   unvisited slot, so once the retained `top_k` worst score exceeds it,
///   traversal stops.
/// - **Negative weights**: the bound is not monotone (a negative weight makes
///   the largest stored weight the *worst* contribution), so pruning is
///   disabled, matching Qdrant.
/// - **Cosine**: the score divides by the stored norm, so a single weight
///   bound no longer bounds the score. Disabled; enabling it first needs a
///   scale conversion plus a point-by-point proof against the exact path.
///
/// Slots are finalized in ascending order: a slot is scored once every cursor
/// that contains it has contributed, which is exactly when the merge leaves it
/// behind. Rejected slots (filter) still advance their cursors.
pub(crate) fn sparse_candidate_scores_pruned(
    postings: &Postings,
    norms: &HashMap<u32, f32>,
    indices: &[u32],
    values: &[f32],
    metric: DistanceMetric,
    top_k: usize,
    mut accept: Option<&mut dyn FnMut(u32) -> Result<bool>>,
) -> Result<Vec<(u32, f32)>> {
    let prunable = metric == DistanceMetric::Dot
        && top_k > 0
        && !indices.is_empty()
        && indices.len() == values.len()
        && values.iter().all(|w| *w >= 0.0);
    if !prunable {
        return sparse_candidate_scores(postings, norms, indices, values, metric, accept);
    }

    // One cursor per term; each yields postings in ascending slot order and
    // knows the largest weight it still has to hand out.
    let mut cursors: Vec<PostingCursor> =
        indices.iter().map(|term| postings.cursor(*term)).collect();
    // Min-heap of the retained top-K partial scores (higher-is-better).
    let mut heap: BinaryHeap<std::cmp::Reverse<ScoreKey>> = BinaryHeap::new();
    let mut scores: HashMap<u32, f32> = HashMap::new();
    let mut current: Vec<Option<(u32, f32)>> =
        cursors.iter_mut().map(|cursor| cursor.next()).collect();
    let mut failure: Option<VectorSearchError> = None;

    loop {
        let Some(min_slot) = current.iter().flatten().map(|(slot, _)| *slot).min() else {
            break;
        };
        if heap.len() >= top_k {
            // Sound upper bound for `min_slot` and everything after it: each
            // cursor still holds its current posting plus the tail behind it,
            // so the best possible remaining score is the weighted sum of
            // those per-term maxima.
            let bound: f32 = (0..cursors.len())
                .map(|i| {
                    let pending = current[i].map_or(0.0, |(_, weight)| weight);
                    values[i] * cursors[i].max_next_weight().max(pending)
                })
                .sum();
            let worst = heap
                .peek()
                .map(|std::cmp::Reverse(ScoreKey(value))| *value)
                .unwrap_or(f32::NEG_INFINITY);
            if worst >= bound {
                break;
            }
        }
        // Accumulate every cursor sitting on `min_slot`, then advance exactly
        // those; the others are strictly beyond it, so this score is final.
        let mut score = 0.0f32;
        for i in 0..cursors.len() {
            let Some((slot, stored_weight)) = current[i] else {
                continue;
            };
            if slot != min_slot {
                continue;
            }
            score += values[i] * stored_weight;
            current[i] = cursors[i].next();
        }
        if let Some(accept) = accept.as_mut() {
            match accept(min_slot) {
                Ok(true) => {}
                Ok(false) => continue,
                Err(error) => {
                    failure = Some(error);
                    break;
                }
            }
        }
        // Zero-contribution candidates are not results: an all-zero query must
        // not surface every point sharing a term with a score of zero. Same
        // rule as the exact path, so both agree on this edge case.
        if score == 0.0 {
            continue;
        }
        scores.insert(min_slot, score);
        if heap.len() < top_k {
            heap.push(std::cmp::Reverse(ScoreKey(score)));
        } else if let Some(&std::cmp::Reverse(ScoreKey(worst))) = heap.peek() {
            if score > worst {
                heap.pop();
                heap.push(std::cmp::Reverse(ScoreKey(score)));
            }
        }
    }
    if let Some(error) = failure {
        return Err(error);
    }
    Ok(scores.into_iter().collect())
}

/// Estimate whether direct posting accumulation is cheaper than a full scan
/// of live points. The persisted document frequency gives the selectivity of
/// the rarest query term; a term present in most points makes posting
/// accumulation more expensive than one filtered pass over the live set.
/// The verdict only chooses an execution path — every path applies the full
/// filter to each candidate.
pub(crate) fn prefer_posting_scan(
    postings: &Postings,
    indices: &[u32],
    live: u64,
    filter_cardinality_max: Option<usize>,
) -> bool {
    // An empty query has no posting hits at all; taking the posting path
    // yields an empty candidate set instead of a full scan of zero scores.
    if indices.is_empty() || live == 0 {
        return true;
    }
    // A high-selectivity filter leaves very few candidates. Scanning those
    // directly is cheaper than walking posting lists that ignore the filter
    // and re-testing each hit. Qdrant uses a full-scan threshold on the
    // cardinality upper bound; we mirror that with the same default.
    const FULL_SCAN_THRESHOLD: usize = 5000;
    if filter_cardinality_max.is_some_and(|max| max < FULL_SCAN_THRESHOLD) {
        return false;
    }
    // Cost of the posting path scales with the total postings visited across
    // all query terms, not the rarest single term. Sum document frequencies
    // (deduplicated terms) and compare against the live set: a sum far above
    // the live count means accumulation touches more entries than a filtered
    // full scan would visit points, so prefer the scan. This fixes the old
    // `max_df <= 2*live` test (df <= live made it almost always true).
    let df_sum: u64 = indices
        .iter()
        .map(|term| postings.document_frequency(*term) as u64)
        .sum();
    df_sum <= live.saturating_mul(2)
}

/// Keep only the best `offset + limit` entries in score order, leaving the
/// tail unexamined. The surviving prefix is fully sorted so callers can
/// apply offset and limit directly. Ties break by ascending slot.
pub(crate) fn truncate_topk(scored: &mut Vec<(u32, f32)>, offset: usize, limit: usize) {
    let need = offset.saturating_add(limit);
    if need == 0 || scored.len() <= need {
        scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        return;
    }
    scored.select_nth_unstable_by(need, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    scored.truncate(need);
    scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
}

/// Sparse similarity: merge two strictly-increasing index lists.
///
/// `Dot` returns the raw weighted overlap; `Cosine` divides it by both
/// vector norms. Other metrics are rejected by collection validation and
/// never reach this function.
#[allow(dead_code)]
pub(crate) fn sparse_score(
    q_idx: &[u32],
    q_val: &[f32],
    d_idx: &[u32],
    d_val: &[f32],
    metric: crate::types::DistanceMetric,
) -> f32 {
    let query_norm = if metric == crate::types::DistanceMetric::Cosine {
        Some(q_val.iter().map(|v| v * v).sum::<f32>().sqrt())
    } else {
        None
    };
    sparse_score_with_norm(q_idx, q_val, d_idx, d_val, metric, query_norm)
}

/// `sparse_score` with a caller-supplied query L2 norm. A full scan over many
/// points must not recompute the same norm for every candidate.
pub(crate) fn sparse_score_with_norm(
    q_idx: &[u32],
    q_val: &[f32],
    d_idx: &[u32],
    d_val: &[f32],
    metric: crate::types::DistanceMetric,
    query_norm: Option<f32>,
) -> f32 {
    use crate::types::DistanceMetric::{Cosine, Dot};
    let mut qi = 0usize;
    let mut di = 0usize;
    let mut dot = 0f32;
    while qi < q_idx.len() && di < d_idx.len() {
        match q_idx[qi].cmp(&d_idx[di]) {
            std::cmp::Ordering::Less => qi += 1,
            std::cmp::Ordering::Greater => di += 1,
            std::cmp::Ordering::Equal => {
                dot += q_val[qi] * d_val[di];
                qi += 1;
                di += 1;
            }
        }
    }
    match metric {
        Dot => dot,
        Cosine => {
            let q_norm =
                query_norm.unwrap_or_else(|| q_val.iter().map(|v| v * v).sum::<f32>().sqrt());
            let d_norm = d_val.iter().map(|v| v * v).sum::<f32>().sqrt();
            let denom = q_norm * d_norm;
            if denom == 0.0 {
                0.0
            } else {
                dot / denom
            }
        }
        crate::types::DistanceMetric::Euclid | crate::types::DistanceMetric::Manhattan => {
            unreachable!("sparse distance metric was validated at collection creation")
        }
    }
}

/// Dense similarity remapped onto the crate-wide higher-is-better contract.
/// Uses the single shared conversion so exact-scan stores and multi spaces
/// report scores comparable with the dense ANN path under the same metric.
fn dense_similarity(query: &[f32], stored: &[f32], metric: crate::types::DistanceMetric) -> f32 {
    let distance = crate::distance::distance(metric, query, stored);
    crate::distance::to_score(metric, distance)
}

/// Exact MaxSim: for every query sub-vector take the best-matching stored
/// sub-vector and sum the per-query bests. The stored sub-vectors are walked
/// in place out of the blob mapping — one allocation-free pass per pair set.
/// The metric branch is resolved once into a score-conversion function pointer
/// rather than re-matched for every sub-vector pair, and inner dense
/// operations reuse the shared SIMD kernel.
fn max_sim(
    query: &crate::types::MultiVector,
    stored: &[f32],
    dim: usize,
    metric: crate::types::DistanceMetric,
) -> f32 {
    max_sim_with_norms(query, None, stored, dim, metric)
}

/// MaxSim core with optional precomputed query sub-vector norms.
///
/// For Cosine, `distance_cosine` recomputes `|q|` for every (query, stored)
/// sub-vector pair. When the same query is scored against many points, that
/// term is invariant and can be computed once per query. `q_norms[i]` caches
/// the norm of the `i`-th query sub-vector; `None` keeps the original
/// `distance()` path (other metrics expose no query-side invariant worth
/// caching, so they stay untouched to match `naive` exactly).
fn max_sim_with_norms(
    query: &crate::types::MultiVector,
    q_norms: Option<&[f32]>,
    stored: &[f32],
    dim: usize,
    metric: crate::types::DistanceMetric,
) -> f32 {
    use crate::types::DistanceMetric::{Cosine, Dot, Euclid, Manhattan};
    let to_score: fn(f32) -> f32 = match metric {
        Dot => |d| -d,
        Cosine => |d| 1.0 - d,
        Euclid | Manhattan => |d| 1.0 / (1.0 + d.sqrt()),
    };
    let dim = dim.max(1);
    let cosine_norms = if metric == Cosine { q_norms } else { None };
    let mut total = 0f32;
    for (i, q) in query.vectors().enumerate() {
        let Some(best) = stored
            .chunks_exact(dim)
            .map(|d| {
                let dist = if let Some(norms) = cosine_norms {
                    // Equivalent to `distance_cosine(q, d)` but with |q|
                    // taken from the per-query cache instead of recomputed.
                    let mut dot = 0f32;
                    let mut norm_d = 0f32;
                    for (x, y) in q.iter().zip(d) {
                        dot += x * y;
                        norm_d += y * y;
                    }
                    let denom = norms[i] * norm_d.sqrt();
                    if denom == 0.0 {
                        1.0
                    } else {
                        1.0 - (dot / denom).clamp(-1.0, 1.0)
                    }
                } else {
                    crate::distance::distance(metric, q, d)
                };
                to_score(dist)
            })
            .max_by(|a, b| a.total_cmp(b))
        else {
            return 0.0;
        };
        total += best;
    }
    total
}

/// Per-query preprocessed state for Multi (MaxSim) scoring.
///
/// Mirrors Qdrant's `TMetric::preprocess`: the invariant query-side work (the
/// L2 norm of each query sub-vector under Cosine) is computed exactly once in
/// [`MultiQueryScorer::new`] and reused for every candidate point. Exact /
/// ANN-candidate rescoring share one scorer, so the query norm is never
/// recomputed per pair. Non-Cosine metrics carry no cache and delegate to the
/// unchanged kernel, keeping the `naive` 1e-4 contract.
pub(crate) struct MultiQueryScorer {
    q_norms: Option<Vec<f32>>,
    metric: crate::types::DistanceMetric,
}

impl MultiQueryScorer {
    /// Preprocess the query: cache per-sub-vector norms for Cosine.
    pub(crate) fn new(
        query: &crate::types::MultiVector,
        metric: crate::types::DistanceMetric,
    ) -> Self {
        let q_norms = if metric == crate::types::DistanceMetric::Cosine {
            Some(
                query
                    .vectors()
                    .map(|q| q.iter().map(|x| x * x).sum::<f32>().sqrt())
                    .collect(),
            )
        } else {
            None
        };
        Self { q_norms, metric }
    }

    /// Score one point's stored sub-vectors against the preprocessed query.
    pub(crate) fn score(
        &self,
        query: &crate::types::MultiVector,
        stored: &[f32],
        dim: usize,
    ) -> f32 {
        max_sim_with_norms(query, self.q_norms.as_deref(), stored, dim, self.metric)
    }
}

#[cfg(test)]
mod tests {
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
            !prefer_posting_scan(&p, &[1], 10, None),
            "fat posting should prefer a full scan"
        );
    }

    #[test]
    fn planner_prefers_postings_for_rare_terms() {
        let p = postings_with(&[(1, 1), (2, 2)]);
        assert!(
            prefer_posting_scan(&p, &[1, 2], 1000, None),
            "rare terms should use postings"
        );
    }

    #[test]
    fn planner_prefers_full_scan_for_selective_filter() {
        // Rare terms would normally take the posting path, but a filter whose
        // cardinality upper bound is below the threshold must force a scan.
        let p = postings_with(&[(1, 1), (2, 2)]);
        assert!(!prefer_posting_scan(&p, &[1, 2], 1000, Some(42)));
        assert!(!prefer_posting_scan(&p, &[1, 2], 1000, Some(4999)));
        assert!(prefer_posting_scan(&p, &[1, 2], 1000, Some(5000)));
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
        let keep_even = |slot: u32| -> Result<bool> { Ok(slot % 2 == 0) };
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
}
