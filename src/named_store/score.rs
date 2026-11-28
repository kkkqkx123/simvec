use std::collections::HashMap;

use crate::error::Result;
use crate::kind_store::sparse_candidate_scores_pruned;
use crate::storage::postings::Postings;
use crate::types::DistanceMetric;

/// Score a (query, stored) payload pair within one named space.
///
/// Dense, sparse and multi spaces share one implementation; the crate-wide
/// higher-is-better contract is preserved for every kind.
#[allow(dead_code)]
pub(crate) fn score_pair(
    query: &crate::types::VectorData,
    stored: &crate::types::VectorView<'_>,
    metric: DistanceMetric,
) -> f32 {
    score_pair_with_norm(query, stored, metric, None)
}

/// `score_pair` with a precomputed sparse query norm for full-scan callers.
pub(crate) fn score_pair_with_norm(
    query: &crate::types::VectorData,
    stored: &crate::types::VectorView<'_>,
    metric: DistanceMetric,
    query_norm: Option<f32>,
) -> f32 {
    crate::kind_store::score_view_with_norm(query, stored, metric, query_norm)
}

/// Accumulate sparse candidates directly from one space's posting lists.
pub(crate) fn sparse_scores(
    space_index: &Postings,
    norms: &HashMap<u32, f32>,
    indices: &[u32],
    values: &[f32],
    metric: DistanceMetric,
    top_k: usize,
    accept: Option<&mut dyn FnMut(u32) -> Result<bool>>,
) -> Result<Vec<(u32, f32)>> {
    sparse_candidate_scores_pruned(
        space_index, norms, indices, values, metric, top_k, accept,
    )
}
