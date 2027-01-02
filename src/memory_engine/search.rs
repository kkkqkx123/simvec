use std::collections::HashMap;

use crate::distance::{distance, to_score};
use crate::error::{Result, VectorSearchError};
use crate::types::{
    DistanceMetric, MultiVector, SearchMode, SearchQuery, SearchResult, SparseModifier, VectorData,
    VectorKind, VectorPoint, VectorSpaceConfig, DEFAULT_VECTOR_NAME,
};

use super::{op_elapsed, op_start, project_payload, MemoryCollection, MemoryEngine};

struct QueryPrep {
    query: VectorData,
    metric: DistanceMetric,
    kind: VectorKind,
    /// Sparse query norm for Cosine, computed once per query.
    sparse_q_norm: Option<f32>,
    /// Per-sub-vector query norms for Multi Cosine MaxSim.
    multi_q_norms: Option<Vec<f32>>,
}

fn sparse_score(
    q_idx: &[u32],
    q_val: &[f32],
    d_idx: &[u32],
    d_val: &[f32],
    metric: DistanceMetric,
    q_norm: Option<f32>,
) -> f32 {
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
        DistanceMetric::Dot => dot,
        DistanceMetric::Cosine => {
            let q_norm = q_norm.unwrap_or_else(|| q_val.iter().map(|v| v * v).sum::<f32>().sqrt());
            let d_norm = d_val.iter().map(|v| v * v).sum::<f32>().sqrt();
            let denom = q_norm * d_norm;
            if denom == 0.0 {
                0.0
            } else {
                dot / denom
            }
        }
        DistanceMetric::Euclid | DistanceMetric::Manhattan => {
            unreachable!("sparse distance metric was validated at collection creation")
        }
    }
}

fn max_sim_with_norms(
    query: &MultiVector,
    q_norms: Option<&[f32]>,
    stored: &[f32],
    dim: usize,
    metric: DistanceMetric,
) -> f32 {
    let to_score_fn: fn(f32) -> f32 = match metric {
        DistanceMetric::Dot => |d| -d,
        DistanceMetric::Cosine => |d| 1.0 - d,
        DistanceMetric::Euclid | DistanceMetric::Manhattan => |d| 1.0 / (1.0 + d.sqrt()),
    };
    let dim = dim.max(1);
    let cosine_norms = if metric == DistanceMetric::Cosine {
        q_norms
    } else {
        None
    };
    let mut total = 0f32;
    for (i, q) in query.vectors().enumerate() {
        let Some(best) = stored
            .chunks_exact(dim)
            .map(|d| {
                let dist = if let Some(norms) = cosine_norms {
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
                    distance(metric, q, d)
                };
                to_score_fn(dist)
            })
            .max_by(|a, b| a.total_cmp(b))
        else {
            return 0.0;
        };
        total += best;
    }
    total
}

fn space_limits(space: &VectorSpaceConfig) -> (usize, usize) {
    match space {
        VectorSpaceConfig::Dense {
            vector_size,
            multi_config,
            ..
        } => (
            *vector_size,
            multi_config.map_or(1, |multi| multi.max_vectors_per_point),
        ),
        VectorSpaceConfig::Sparse { .. } => (space.vector_size(), 1),
    }
}

fn prepare_query(
    collection: &MemoryCollection,
    space_name: &str,
    space: &VectorSpaceConfig,
    raw: &VectorData,
) -> Result<QueryPrep> {
    if raw.kind() != space.kind() {
        return Err(VectorSearchError::InvalidConfig(format!(
            "space {space_name:?} kind is {}, query kind is {}",
            space.kind().as_name(),
            raw.kind().as_name()
        )));
    }
    let (dim, max_vectors) = space_limits(space);
    let mut query = raw.clone().normalized();
    query.validate(dim, max_vectors)?;
    let metric = space.distance();
    let mut sparse_q_norm = None;
    let mut multi_q_norms = None;
    match &mut query {
        VectorData::Sparse { indices, values } => {
            if let Some(modifier) = space.modifier() {
                if modifier == SparseModifier::Idf {
                    let mut df: HashMap<u32, u32> = HashMap::new();
                    for point in collection.points.values() {
                        if let Some(VectorData::Sparse {
                            indices: d_indices, ..
                        }) = point.space(space_name)
                        {
                            for term in d_indices {
                                *df.entry(*term).or_default() += 1;
                            }
                        }
                    }
                    let n = collection.points.len() as f64;
                    for (term, weight) in indices.iter().zip(values.iter_mut()) {
                        let df = f64::from(df.get(term).copied().unwrap_or(0));
                        let idf = ((n - df + 0.5) / (df + 0.5) + 1.0)
                            .max(f64::MIN_POSITIVE)
                            .ln();
                        *weight *= idf as f32;
                    }
                }
            }
            if metric == DistanceMetric::Cosine {
                sparse_q_norm = Some(values.iter().map(|v| v * v).sum::<f32>().sqrt());
            }
        }
        VectorData::Multi(multi) => {
            if metric == DistanceMetric::Cosine {
                multi_q_norms = Some(
                    multi
                        .vectors()
                        .map(|q| q.iter().map(|x| x * x).sum::<f32>().sqrt())
                        .collect(),
                );
            }
        }
        VectorData::Dense(_) => {}
    }
    Ok(QueryPrep {
        query,
        metric,
        kind: space.kind(),
        sparse_q_norm,
        multi_q_norms,
    })
}

fn score_stored(prep: &QueryPrep, stored: &VectorData) -> f32 {
    match (&prep.query, stored) {
        (VectorData::Dense(q), VectorData::Dense(d)) => {
            let dist = distance(prep.metric, q, d);
            to_score(prep.metric, dist)
        }
        (
            VectorData::Sparse {
                indices: q_idx,
                values: q_val,
            },
            VectorData::Sparse {
                indices: d_idx,
                values: d_val,
            },
        ) => sparse_score(
            q_idx,
            q_val,
            d_idx,
            d_val,
            prep.metric,
            prep.sparse_q_norm,
        ),
        (VectorData::Multi(q), VectorData::Multi(d)) => {
            max_sim_with_norms(q, prep.multi_q_norms.as_deref(), &d.flat, d.dim, prep.metric)
        }
        _ => 0.0,
    }
}

fn build_result(
    collection: &MemoryCollection,
    point: &VectorPoint,
    score: f32,
    query: &SearchQuery,
) -> SearchResult {
    let mut result = SearchResult::new(point.id.clone(), score);
    let with_payload = query
        .with_payload
        .unwrap_or(crate::types::DEFAULT_WITH_PAYLOAD);
    if with_payload {
        if let Some(payload) = project_payload(point.payload.clone(), query) {
            result = result.with_payload(payload);
        }
    }
    let with_vector = query.with_vector.unwrap_or(false);
    if with_vector {
        if collection.config.is_named_layout() {
            for (space, data) in &point.vectors {
                if query
                    .vector_spaces
                    .as_ref()
                    .is_some_and(|allowed| !allowed.iter().any(|name| name == space))
                {
                    continue;
                }
                result = result.with_named_vector(space.clone(), data.clone());
            }
        } else if let Some(data) = point.vectors.get(DEFAULT_VECTOR_NAME) {
            match data {
                VectorData::Dense(vector) => {
                    result.vector = Some(vector.clone());
                }
                other => {
                    result.data = Some(other.clone());
                }
            }
        }
    }
    result
}

impl MemoryEngine {
    /// Exact-scan search across dense, sparse, multi and named spaces.
    /// Scores follow the crate-wide higher-is-better contract.
    pub fn search(&self, collection: &str, query: &SearchQuery) -> Result<Vec<SearchResult>> {
        query.validate_nonempty()?;
        query.validate_thresholds()?;
        crate::types::query::reject_exact_query_controls(query)?;
        let started = op_start();
        let result = self.with_collection(collection, |c| {
            let offset = query.offset.unwrap_or(0);
            let limit = query.effective_limit();
            let results = if query.vectors.len() > 1 {
                search_fused(c, query, offset, limit)?
            } else {
                search_single(c, query, true)?
            };
            c.metrics.record_search(
                crate::metrics::SearchPath::Exact,
                query.filter.is_some(),
                limit,
                op_elapsed(started),
            );
            Ok(results)
        });
        if let Err(err) = &result {
            if let Ok(collections) = self.collections.read() {
                if let Some(c) = collections.get(collection) {
                    c.metrics.record_search_error_kind(err.category());
                }
            }
        }
        result
    }
}

fn search_fused(
    collection: &MemoryCollection,
    query: &SearchQuery,
    offset: usize,
    limit: usize,
) -> Result<Vec<SearchResult>> {
    let budget = limit
        .saturating_mul(4)
        .max(limit.saturating_add(offset));
    let mut rankings = Vec::with_capacity(query.vectors.len());
    for target in &query.vectors {
        let mut single = query.clone();
        single.vectors = vec![target.clone()];
        single.offset = None;
        match &mut single.search_mode {
            Some(SearchMode::TopK(k)) | Some(SearchMode::KNN { k, .. }) => *k = budget,
            Some(SearchMode::Range { max_results, .. }) => *max_results = Some(budget),
            None => single.limit = budget,
        }
        rankings.push(search_single(collection, &single, false)?);
    }
    let config = query.fusion.clone().unwrap_or_default();
    Ok(crate::types::query::fuse_rankings(
        rankings, &config, offset, limit,
    ))
}

fn search_single(
    collection: &MemoryCollection,
    query: &SearchQuery,
    _record_metrics: bool,
) -> Result<Vec<SearchResult>> {
    let target = &query.vectors[0];
    let space_name = target.space.as_str();
    let space = collection.config.vectors.get(space_name).ok_or_else(|| {
        VectorSearchError::InvalidConfig(format!("unknown named-vector space {space_name}"))
    })?;
    let prep = prepare_query(collection, space_name, space, &target.data)?;
    let offset = query.offset.unwrap_or(0);
    let limit = query.effective_limit();
    if limit == 0 {
        return Ok(Vec::new());
    }
    let threshold = query.score_threshold();
    let mut scored: Vec<(f32, &VectorPoint)> = Vec::new();
    for point in collection.points.values() {
        if let Some(filter) = &query.filter {
            if !crate::filter::matches(filter, &point.id, point.payload.as_ref())? {
                continue;
            }
        }
        let Some(stored) = point.vectors.get(space_name) else {
            continue;
        };
        if stored.kind() != prep.kind {
            continue;
        }
        let score = score_stored(&prep, stored);
        if threshold.is_some_and(|bound| score < bound) {
            continue;
        }
        scored.push((score, point));
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let results = scored
        .into_iter()
        .skip(offset)
        .take(limit)
        .map(|(score, point)| build_result(collection, point, score, query))
        .collect();
    Ok(results)
}
