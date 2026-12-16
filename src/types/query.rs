use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{Result, VectorSearchError};
use crate::filter_cond::{PayloadSelector, PointId, VectorFilter};
use crate::types::config::DEFAULT_VECTOR_NAME;
use crate::types::point::{Payload, VectorData};

/// Default for `with_payload`: payloads are echoed unless opted out.
pub const DEFAULT_WITH_PAYLOAD: bool = true;

/// Result-count semantics of a search.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SearchMode {
    /// Exactly `k` results, ignoring every score threshold. Equivalent to
    /// `limit = k ∧ score_threshold = None`; on exact-scan (named/kind)
    /// collections it is simply an alias of `KNN`.
    TopK(usize),
    /// HNSW-style kNN search with an optional per-query `ef_search` recall knob.
    KNN {
        /// Number of results to return.
        k: usize,
        /// Per-query HNSW search width overriding the collection default.
        ef_search: Option<usize>,
    },
    /// Radius search: all points whose (higher-is-better) score is at least
    /// `radius`, capped at `max_results` (falling back to `limit`).
    Range {
        /// Minimum (higher-is-better) score a hit must reach.
        radius: f32,
        /// Optional cap on returned hits (falls back to `limit`).
        max_results: Option<usize>,
    },
}

/// Per-search quantization controls.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct QuantizationSearchParams {
    /// Bypass quantized traversal entirely for this query.
    pub ignore: bool,
    /// Force the exact-scan path instead of ANN.
    pub exact: bool,
    /// Rescore ANN candidates with authoritative vectors (default true).
    pub rescore: Option<bool>,
    /// Candidate multiplier applied during quantized traversal.
    pub oversampling: Option<f64>,
}

impl QuantizationSearchParams {
    /// Whether ANN candidates should be rescored with exact vectors.
    pub fn default_rescore(&self, _quant_type: &crate::types::QuantizationType) -> bool {
        // Quantized traversal is only a candidate generator; survivors are
        // rescored with exact vectors unless the caller explicitly opts out,
        // so returned scores keep the exact-score contract on every method.
        self.rescore.unwrap_or(true)
    }
}

/// One query vector and the space it targets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NamedVectorQuery {
    /// Target space name (e.g. [`DEFAULT_VECTOR_NAME`] for dense collections).
    pub space: String,
    /// Query vector data for the target space.
    pub data: VectorData,
}

/// Default RRF smoothing constant.
pub const DEFAULT_RRF_K: usize = 2;

/// How multiple target rankings are fused into one result list.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum FusionConfig {
    /// Reciprocal rank fusion. Weights are per target; a missing weight
    /// defaults to 1.0. `k` defaults to [`DEFAULT_RRF_K`] when omitted.
    Rrf {
        /// RRF smoothing constant; defaults to [`DEFAULT_RRF_K`].
        #[serde(default)]
        k: Option<usize>,
        /// Per-target weights; a missing weight defaults to 1.0.
        #[serde(default)]
        weights: Vec<f32>,
    },
    /// Distribution-based score fusion: each list is normalized to [0,1]
    /// using mean ± 3σ, then the (optionally weighted) scores are summed.
    Dbsf {
        /// Optional per-target weights applied to the normalized scores.
        #[serde(default)]
        weights: Vec<f32>,
    },
}

impl Default for FusionConfig {
    fn default() -> Self {
        Self::Rrf {
            k: None,
            weights: Vec::new(),
        }
    }
}

fn fusion_weight(weights: &[f32], target: usize) -> f32 {
    weights.get(target).copied().unwrap_or(1.0)
}

/// Fuse per-target result lists into one ranked list. Each input list is
/// already ordered by its own score (best first). Vector maps of repeated ids
/// are merged so callers receive the union of all targeted spaces.
pub fn fuse_rankings(
    rankings: Vec<Vec<SearchResult>>,
    config: &FusionConfig,
    offset: usize,
    limit: usize,
) -> Vec<SearchResult> {
    use std::collections::HashMap;

    let mut fused: HashMap<PointId, (f32, SearchResult)> = HashMap::new();
    match config {
        FusionConfig::Rrf { k, weights } => {
            let k = k.unwrap_or(DEFAULT_RRF_K);
            for (target, list) in rankings.into_iter().enumerate() {
                let weight = fusion_weight(weights, target);
                if weight <= 0.0 {
                    continue;
                }
                for (rank, result) in list.into_iter().enumerate() {
                    let contribution = 1.0 / ((rank as f32 + 1.0) / weight + k as f32 - 1.0);
                    merge_fused(&mut fused, result, contribution);
                }
            }
        }
        FusionConfig::Dbsf { weights } => {
            let normalized: Vec<(f32, Vec<SearchResult>)> = rankings
                .into_iter()
                .enumerate()
                .map(|(target, list)| (fusion_weight(weights, target), normalize_distr(list)))
                .collect();
            for (weight, list) in normalized {
                for result in list {
                    // The contribution is the normalized score times the
                    // space weight; passing the bare weight would reduce DBSF
                    // to a co-occurrence count and discard every score.
                    let contribution = weight * result.score;
                    merge_fused(&mut fused, result, contribution);
                }
            }
        }
    }
    let mut ranked: Vec<(f32, SearchResult)> = fused.into_values().collect();
    ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.id.cmp(&b.1.id)));
    ranked
        .into_iter()
        .skip(offset)
        .take(limit)
        .map(|(score, mut result)| {
            result.score = score;
            result
        })
        .collect()
}

fn merge_fused(
    fused: &mut std::collections::HashMap<PointId, (f32, SearchResult)>,
    result: SearchResult,
    contribution: f32,
) {
    match fused.get_mut(&result.id) {
        Some((score, best)) => {
            *score += contribution;
            for (space, data) in result.vectors {
                best.vectors.insert(space, data);
            }
        }
        None => {
            fused.insert(result.id.clone(), (contribution, result));
        }
    }
}

/// Normalize a scored list to [0,1] using mean ± 3σ (Welford one-pass).
fn normalize_distr(mut list: Vec<SearchResult>) -> Vec<SearchResult> {
    if list.len() < 2 {
        if let Some(one) = list.first_mut() {
            one.score = 0.5;
        }
        return list;
    }
    let n = list.len() as f32;
    let mean = list.iter().map(|r| r.score).sum::<f32>() / n;
    let variance = list
        .iter()
        .map(|r| (r.score - mean) * (r.score - mean))
        .sum::<f32>()
        / (n - 1.0);
    let std_dev = variance.sqrt();
    let min = mean - 3.0 * std_dev;
    let max = mean + 3.0 * std_dev;
    if min == max {
        for r in &mut list {
            r.score = 0.5;
        }
        return list;
    }
    for r in &mut list {
        r.score = (r.score - min) / (max - min);
    }
    list
}

/// One search request against one or more named spaces.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchQuery {
    /// Query vectors, one per targeted space. Single-space collections carry
    /// exactly one entry for [`DEFAULT_VECTOR_NAME`].
    pub vectors: Vec<NamedVectorQuery>,
    /// Maximum results to return; see [`Self::effective_limit`] for the mode-aware value.
    pub limit: usize,
    /// Number of results to skip for pagination.
    pub offset: Option<usize>,
    /// Minimum (higher-is-better) score; ignored by `TopK`.
    pub score_threshold: Option<f32>,
    /// Payload filter applied before scoring.
    pub filter: Option<VectorFilter>,
    /// Echo payloads in results (default true).
    pub with_payload: Option<bool>,
    /// Echo vectors in results.
    pub with_vector: Option<bool>,
    /// IVF probe count; dense collections only.
    pub nprobe: Option<usize>,
    /// Result-count mode: `TopK`, `KNN` or `Range`.
    pub search_mode: Option<SearchMode>,
    /// Structured payload selector overriding `with_payload` when set.
    pub payload_selector: Option<PayloadSelector>,
    /// Per-query quantization controls; `None` uses engine defaults.
    pub quantization: Option<QuantizationSearchParams>,
    /// How multiple target rankings are combined. Defaults to weighted RRF
    /// when absent. Serde-defaulted to keep the JSON boundary compatible.
    #[serde(default)]
    pub fusion: Option<FusionConfig>,
    /// When `with_vector` is set, restrict the echoed spaces to this list.
    /// Empty/absent means all spaces.
    #[serde(default)]
    pub vector_spaces: Option<Vec<String>>,
}

impl SearchQuery {
    fn empty(vectors: Vec<NamedVectorQuery>, limit: usize) -> Self {
        Self {
            vectors,
            limit,
            offset: None,
            score_threshold: None,
            filter: None,
            with_payload: Some(true),
            with_vector: None,
            nprobe: None,
            search_mode: None,
            payload_selector: None,
            quantization: None,
            fusion: None,
            vector_spaces: None,
        }
    }

    /// Build a dense query against the default space.
    pub fn new(vector: Vec<f32>, limit: usize) -> Self {
        Self::empty(
            vec![NamedVectorQuery {
                space: DEFAULT_VECTOR_NAME.to_string(),
                data: VectorData::Dense(vector),
            }],
            limit,
        )
    }

    /// Build a non-dense query for a single-space collection.
    pub fn with_data(data: VectorData, limit: usize) -> Self {
        Self::empty(
            vec![NamedVectorQuery {
                space: DEFAULT_VECTOR_NAME.to_string(),
                data,
            }],
            limit,
        )
    }

    /// Build a query targeting one named space.
    pub fn with_named(name: impl Into<String>, data: VectorData, limit: usize) -> Self {
        Self::empty(
            vec![NamedVectorQuery {
                space: name.into(),
                data,
            }],
            limit,
        )
    }

    /// Add another named target. Multi-target searches fuse their rankings.
    pub fn with_named_vector(mut self, name: impl Into<String>, data: VectorData) -> Self {
        self.vectors.push(NamedVectorQuery {
            space: name.into(),
            data,
        });
        self
    }

    /// Reject a query without any target before a dense path indexes `primary`.
    pub fn validate_nonempty(&self) -> Result<()> {
        if self.vectors.is_empty() {
            return Err(VectorSearchError::InvalidConfig(
                "query must declare at least one vector".to_string(),
            ));
        }
        Ok(())
    }

    /// Reject non-finite score bounds at every store entry.
    ///
    /// JSON/protobuf inputs are structurally finite (no `NaN`/`Infinity`
    /// literals in either format), but the C ABI and CLI pass raw `f32`
    /// values, so a non-finite bound can reach the Rust boundary. Validating
    /// here — once, at the store entry — gives JSON, C ABI and CLI callers the
    /// same guard without trusting each transport to pre-check.
    ///
    /// `score_threshold()` is the effective bound: on `Range` it is `radius`,
    /// otherwise the `score_threshold` field (and `None` for `TopK`, whose
    /// contract is "ignore thresholds"). A `Range` radius is checked a second
    /// time under its own message because existing tests pin that wording.
    pub fn validate_thresholds(&self) -> Result<()> {
        if let Some(SearchMode::Range { radius, .. }) = &self.search_mode {
            if !radius.is_finite() {
                return Err(VectorSearchError::InvalidConfig(
                    "range radius must be finite".to_string(),
                ));
            }
        }
        if let Some(threshold) = self.score_threshold() {
            if !threshold.is_finite() {
                return Err(VectorSearchError::InvalidConfig(
                    "score threshold must be finite".to_string(),
                ));
            }
        }
        if let Some(filter) = &self.filter {
            // Mixed-kind range bounds would otherwise flow into planning
            // and the exact scan's swallowing post-filter; reject them at
            // the boundary like the other malformed-query guards above.
            // Bare-filter paths surface the same error from the evaluator.
            filter.validate_ranges()?;
        }
        Ok(())
    }

    /// The first query vector; dense paths always use this one.
    pub fn primary(&self) -> &VectorData {
        &self.vectors[0].data
    }

    /// Dense shortcut for the primary target.
    pub fn primary_vector(&self) -> &[f32] {
        match self.primary() {
            VectorData::Dense(vector) => vector,
            _ => &[],
        }
    }

    /// Exactly one target, used by exact-scan stores.
    pub fn single_target(&self) -> Result<(&str, &VectorData)> {
        match self.vectors.as_slice() {
            [query] => Ok((&query.space, &query.data)),
            _ => Err(VectorSearchError::InvalidConfig(
                "this collection accepts exactly one query vector".to_string(),
            )),
        }
    }

    /// Sets a result offset for pagination.
    pub fn with_offset(mut self, offset: usize) -> Self {
        self.offset = Some(offset);
        self
    }

    /// Sets the minimum (higher-is-better) score.
    pub fn with_score_threshold(mut self, threshold: f32) -> Self {
        self.score_threshold = Some(threshold);
        self
    }

    /// Attaches a payload filter.
    pub fn with_filter(mut self, filter: VectorFilter) -> Self {
        self.filter = Some(filter);
        self
    }

    /// Controls payload echoing in results.
    pub fn with_payload(mut self, with_payload: bool) -> Self {
        self.with_payload = Some(with_payload);
        self
    }

    /// Controls vector echoing in results.
    pub fn with_vector(mut self, with_vector: bool) -> Self {
        self.with_vector = Some(with_vector);
        self
    }

    /// Restrict the echoed named spaces when `with_vector` is enabled.
    pub fn with_vector_spaces(mut self, spaces: Vec<String>) -> Self {
        self.vector_spaces = Some(spaces);
        self
    }

    /// Configure how multiple target rankings are fused.
    pub fn with_fusion(mut self, fusion: FusionConfig) -> Self {
        self.fusion = Some(fusion);
        self
    }

    /// Sets the IVF probe count (dense collections only).
    pub fn with_nprobe(mut self, nprobe: usize) -> Self {
        self.nprobe = Some(nprobe);
        self
    }

    /// Configures per-query quantization controls.
    pub fn with_quantization_params(mut self, params: QuantizationSearchParams) -> Self {
        self.quantization = Some(params);
        self
    }

    /// Forces the exact-scan path when true (quantization `exact`).
    pub fn with_exact(mut self, exact: bool) -> Self {
        let params = self.quantization.get_or_insert_with(Default::default);
        params.exact = exact;
        self
    }

    /// Keeps only the listed payload fields in results.
    pub fn with_payload_include(mut self, fields: Vec<String>) -> Self {
        let mut sel = self.payload_selector.take().unwrap_or_default();
        sel.include = Some(fields);
        self.payload_selector = Some(sel);
        self
    }

    /// Sets a full payload projection.
    pub fn with_payload_selector(mut self, selector: PayloadSelector) -> Self {
        self.payload_selector = Some(selector);
        self
    }

    /// Drops the listed payload fields from results.
    pub fn with_payload_exclude(mut self, fields: Vec<String>) -> Self {
        let mut sel = self.payload_selector.take().unwrap_or_default();
        sel.exclude = Some(fields);
        self.payload_selector = Some(sel);
        self
    }

    /// The mode-aware result cap: `Range.max_results` when set, else the
    /// `TopK`/`KNN` `k`, else the raw `limit`.
    pub fn effective_limit(&self) -> usize {
        match &self.search_mode {
            Some(SearchMode::Range {
                max_results: Some(max),
                ..
            }) => *max,
            Some(SearchMode::TopK(k)) => *k,
            Some(SearchMode::KNN { k, .. }) => *k,
            _ => self.limit,
        }
    }

    /// The per-query `ef_search` knob of the `KNN` mode, when set.
    pub fn hnsw_ef(&self) -> Option<usize> {
        match &self.search_mode {
            Some(SearchMode::KNN { ef_search, .. }) => *ef_search,
            _ => None,
        }
    }

    /// The effective score bound: `radius` on `Range`, `None` on `TopK`,
    /// otherwise the `score_threshold` field.
    pub fn score_threshold(&self) -> Option<f32> {
        match &self.search_mode {
            Some(SearchMode::Range { radius, .. }) => Some(*radius),
            // `TopK(n)` means "exactly n, ignore every threshold" — it must
            // not inherit a stray `score_threshold` the caller happened to
            // set, which would contradict its contract.
            Some(SearchMode::TopK(_)) => None,
            _ => self.score_threshold,
        }
    }

    /// Sets the raw search mode.
    pub fn with_search_mode(mut self, mode: SearchMode) -> Self {
        self.search_mode = Some(mode);
        self
    }

    /// kNN search for `k` results with an optional `ef_search` recall knob.
    pub fn with_knn(mut self, k: usize, ef_search: Option<usize>) -> Self {
        self.search_mode = Some(SearchMode::KNN { k, ef_search });
        self.limit = k;
        self
    }

    /// Radius search: keep scores at or above `radius`, capped at `max_results`.
    pub fn with_range(mut self, radius: f32, max_results: Option<usize>) -> Self {
        self.search_mode = Some(SearchMode::Range {
            radius,
            max_results,
        });
        self.score_threshold = Some(radius);
        if let Some(max) = max_results {
            self.limit = max;
        }
        self
    }
}

/// One hit of a search: point id, higher-is-better score and optional echoes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    /// Id of the matched point.
    pub id: PointId,
    /// Higher-is-better similarity score.
    pub score: f32,
    /// Payload echo when `with_payload` was requested.
    pub payload: Option<Payload>,
    /// Dense payload for FFI convenience. Named results also carry `vectors`.
    pub vector: Option<Vec<f32>>,
    /// Full [`VectorData`] echo, set by [`Self::with_data`].
    #[serde(default)]
    pub data: Option<VectorData>,
    /// Full named vector map echoed back when `with_vector` is requested.
    #[serde(default)]
    pub vectors: BTreeMap<String, VectorData>,
}

impl SearchResult {
    /// Builds a hit with only id and score set.
    pub fn new(id: impl Into<PointId>, score: f32) -> Self {
        Self {
            id: id.into(),
            score,
            payload: None,
            vector: None,
            data: None,
            vectors: BTreeMap::new(),
        }
    }

    /// Attaches the point payload.
    pub fn with_payload(mut self, payload: Payload) -> Self {
        self.payload = Some(payload);
        self
    }

    /// Attaches the dense vector echo.
    pub fn with_vector(mut self, vector: Vec<f32>) -> Self {
        self.vector = Some(vector);
        self
    }

    /// Attaches the full [`VectorData`] echo.
    pub fn with_data(mut self, data: VectorData) -> Self {
        self.data = Some(data);
        self
    }

    /// Registers one named vector echo under `space`.
    pub fn with_named_vector(mut self, space: impl Into<String>, data: VectorData) -> Self {
        self.vectors.insert(space.into(), data);
        self
    }
}

/// Reject unsupported search controls on named/kind (exact-scan) collections.
///
/// `SearchMode::KNN` is allowed: its `ef_search` is a genuine ANN recall knob
/// that the named dense path now honors, and its `k` is just the result
/// count.
///
/// `SearchMode::Range` is allowed as well, because the exact-scan read paths
/// already implement exactly its semantics — no per-kind adapter is needed:
///
/// - `radius` maps to [`SearchQuery::score_threshold`], and both
///   `named_store::read` and `kind_store::read` drop every candidate whose
///   (public, higher-is-better) score falls below it;
/// - `max_results` maps to [`SearchQuery::effective_limit`], which already
///   falls back to `limit` when the caller passes `None`.
///
/// So `Range` on an exact-scan collection is bit-for-bit the same contract as
/// on a dense collection, which is what makes it safe to admit here.
///
/// `SearchMode::TopK(n)` is admitted: it is just `KNN` with `limit = n` and
/// every threshold ignored (see [`SearchQuery::score_threshold`]), so the
/// threshold+cap model here expresses it exactly. `nprobe` (IVF-only) and
/// per-query `quantization` remain dense-only.
///
/// A non-finite `radius` is rejected for `Range`: `score < +inf` never holds,
/// so `radius = +inf` would silently return an empty page, and `NaN` makes
/// every comparison false. (`validate_thresholds` already rejects it at the
/// store entry; this is a second line of defence for direct internal callers.)
pub(crate) fn reject_exact_query_controls(query: &SearchQuery) -> crate::error::Result<()> {
    if let Some(SearchMode::Range { radius, .. }) = &query.search_mode {
        if !radius.is_finite() {
            return Err(VectorSearchError::InvalidConfig(
                "range radius must be finite".to_string(),
            ));
        }
    }
    if query.nprobe.is_some() || query.quantization.is_some() {
        return Err(VectorSearchError::InvalidConfig(
            "nprobe and quantization controls only apply to dense collections".to_string(),
        ));
    }
    Ok(())
}

/// A search response: one page of hits plus an optional total count.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResults {
    /// Hits of this page, ordered by descending score.
    pub results: Vec<SearchResult>,
    /// Total matching count when the engine can report it.
    pub total: Option<u64>,
}

impl SearchResults {
    /// Builds a response, setting `total` to the number of hits.
    pub fn new(results: Vec<SearchResult>) -> Self {
        let total = Some(results.len() as u64);
        Self { results, total }
    }

    /// True when the response contains no hits.
    pub fn is_empty(&self) -> bool {
        self.results.is_empty()
    }

    /// Number of hits in this page.
    pub fn len(&self) -> usize {
        self.results.len()
    }
}

impl From<Vec<SearchResult>> for SearchResults {
    fn from(results: Vec<SearchResult>) -> Self {
        Self::new(results)
    }
}

/// Batch of independent searches submitted in one call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchSearchQuery {
    /// Independent search queries executed in one call.
    pub queries: Vec<SearchQuery>,
}

impl BatchSearchQuery {
    /// Creates a batch from independent search queries.
    pub fn new(queries: Vec<SearchQuery>) -> Self {
        Self { queries }
    }
}

impl From<Vec<SearchQuery>> for BatchSearchQuery {
    fn from(queries: Vec<SearchQuery>) -> Self {
        Self::new(queries)
    }
}
