use std::collections::HashMap;

use crate::error::{Result, VectorSearchError};
use crate::filter;
use crate::types::query::reject_exact_query_controls;
use crate::types::{SearchMode, SearchQuery, SearchResult, VectorData};

use super::{score_pair_with_norm, sparse_scores, NamedStore, TopKCollector};

impl NamedStore {
    /// Exact-scan search. A query with multiple named targets fuses their
    /// per-space rankings with reciprocal rank fusion.
    pub fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>> {
        self.search_impl(query, &mut None, true)
    }

    /// Like [`Self::search`], but also reports how the query executed.
    /// The dense-space ANN probe reports layer-0 beam counts in
    /// `candidates_visited`/`decoded` (summed over widening rounds);
    /// `path` is `hnsw` when a trained ANN actually served the query,
    /// `exact` otherwise.
    pub fn search_with_stats(
        &self,
        query: &SearchQuery,
    ) -> Result<(Vec<SearchResult>, crate::metrics::SearchExecStats)> {
        let mut stats = Some(crate::metrics::SearchExecStats::default());
        let results = self.search_impl(query, &mut stats, true)?;
        Ok((results, stats.unwrap_or_default()))
    }

    fn search_impl(
        &self,
        query: &SearchQuery,
        sink: &mut Option<crate::metrics::SearchExecStats>,
        record_metrics: bool,
    ) -> Result<Vec<SearchResult>> {
        self.search_impl_inner(query, sink, record_metrics, true)
    }

    /// Shared search path. `enforce_window` is false only for the internal
    /// per-target queries widened by fused search: the caller's window was
    /// already validated against `max_query_limit`, and the internal
    /// candidate budget is deliberately wider than the returned page.
    fn search_impl_inner(
        &self,
        query: &SearchQuery,
        sink: &mut Option<crate::metrics::SearchExecStats>,
        record_metrics: bool,
        enforce_window: bool,
    ) -> Result<Vec<SearchResult>> {
        query.validate_nonempty()?;
        query.validate_thresholds()?;
        if enforce_window {
            self.storage.validate_query_window(
                query.offset.unwrap_or(0),
                query.effective_limit(),
            )?;
        }
        if query.vectors.len() > 1 {
            return self.search_fused(query, sink, record_metrics);
        }
        let started = std::time::Instant::now();
        let (target, data) = query.single_target()?;
        let space = self.space_meta(target).ok_or_else(|| {
            VectorSearchError::InvalidConfig(format!("unknown named-vector space {target}"))
        })?;
        if data.kind() != space.kind {
            return Err(VectorSearchError::InvalidConfig(format!(
                "space {target} kind is {}, query kind is {}",
                space.kind.as_name(),
                data.kind().as_name()
            )));
        }
        // Per-query controls: `nprobe` stays rejected on named collections
        // (no IVF tier exists here). A quantization override is honored only
        // for a dense space whose ANN is trained and whose codes are ready —
        // `ignore`/`exact` switch that probe to exact traversal and
        // `oversampling` widens it; everywhere else the override is rejected
        // below, so an unhonorable request never drops silently.
        // `rescore: false` is always rejected: named paths rescore every
        // survivor from the authoritative column by construction.
        let mut quant_exact = false;
        let mut quant_oversample = 1usize;
        if query.nprobe.is_some() || query.quantization.is_some() {
            let params = query.quantization.clone().unwrap_or_default();
            let ann_ready = matches!(space.kind, crate::types::VectorKind::Dense)
                && self
                    .ann
                    .load()
                    .get(target)
                    .filter(|index| index.is_trained())
                    .is_some_and(|index| index.quantization_state() == "ready");
            if query.nprobe.is_some() || params.rescore == Some(false) || !ann_ready {
                reject_exact_query_controls(query)?;
            } else {
                quant_exact = params.ignore || params.exact;
                quant_oversample = params
                    .oversampling
                    .map(|o| (o.max(1.0).ceil() as usize).max(1))
                    .unwrap_or(1);
            }
        }
        let max_vectors = space
            .multi_config
            .map_or(1, |multi| multi.max_vectors_per_point);
        let mut owned = data.clone().normalized();
        owned.validate(space.vector_size, max_vectors)?;

        let inner = self.inner.lock();
        // Apply the sparse query-weight modifier once, up front, so the
        // posting and full-scan paths score with identical weights.
        if let VectorData::Sparse { indices, values } = &mut owned {
            if let Some(postings) = self.postings_of(target) {
                let adjusted = crate::kind_store::apply_idf_weights(
                    space.modifier,
                    indices.as_slice(),
                    values.as_slice(),
                    &postings,
                    inner.live_count,
                );
                *values = adjusted;
            }
        }
        let limit = query.effective_limit();
        let offset = query.offset.unwrap_or(0);
        if limit == 0 {
            return Ok(Vec::new());
        }
        // Derived field indexes may narrow candidates via a pre-filter mask;
        // the full filter still runs on every surviving candidate. Id
        // conditions resolve through the point directory even when no
        // field index is declared.
        let filter_plan = query.filter.as_ref().map(|filter| {
            inner.payload_indexes.plan_filter_with_ids(
                filter,
                inner.points.len(),
                Some(&|id| inner.reverse.get(id)),
            )
        });
        let filter_cardinality_max = filter_plan.as_ref().map(|plan| plan.cardinality_max());
        let pre_mask = filter_plan.and_then(|plan| plan.pre_mask);
        // Filter verdicts are computed lazily and cached per slot; only slots
        // a posting reaches (or a full scan visits) are ever tested.
        let mut verdicts: HashMap<u32, bool> = HashMap::new();
        let mut accept = |slot: u32| -> Result<bool> {
            if let Some(verdict) = verdicts.get(&slot) {
                return Ok(*verdict);
            }
            if let Some(mask) = &pre_mask {
                if slot as usize >= mask.len() || !mask[slot as usize] {
                    verdicts.insert(slot, false);
                    return Ok(false);
                }
            }
            let verdict = match (&query.filter, inner.points[slot as usize].as_ref()) {
                (Some(filter), Some(point)) => {
                    filter::matches(filter, &point.id, point.payload.as_ref())?
                }
                (Some(_), None) => false,
                (None, _) => true,
            };
            verdicts.insert(slot, verdict);
            Ok(verdict)
        };

        let metric = space.distance;
        let threshold = query.score_threshold();
        let mut candidates: Vec<(u32, f32)> = Vec::new();
        let mut full_scan = false;
        if let VectorData::Sparse { indices, values } = &owned {
            let space_index = self.postings_of(target);
            let norms = inner.norms.get(target);
            if let (Some(space_index), Some(norms)) = (space_index, norms) {
                full_scan = !crate::kind_store::prefer_posting_scan(
                    &space_index,
                    indices,
                    inner.live_count,
                    filter_cardinality_max,
                    space.sparse_full_scan_threshold,
                );
                if !full_scan {
                    let top_k = offset.saturating_add(limit);
                    candidates = sparse_scores(
                        &space_index,
                        norms,
                        indices,
                        values,
                        metric,
                        top_k,
                        Some(&mut accept),
                    )?;
                }
            } else {
                candidates = Vec::new();
            }
        }
        // Whether a trained dense ANN actually served this query; drives
        // the metrics path attribution at the exit below.
        let mut used_ann = false;
        if full_scan || !matches!(owned, VectorData::Sparse { .. }) {
            // Dense spaces with a trained ANN probe the graph for candidates;
            // untrained/absent graphs fall back to a full exact scan. A
            // graph probe has no knowledge of the filter, so a selective filter
            // can leave far fewer survivors than `limit`. We widen ef/k a few
            // times and, if that is still not enough, fall back to a full exact
            // scan. Final scores are always recomputed from the authoritative
            // blob below, so widening/fallback never changes a result's score.
            if let crate::types::VectorData::Dense(values) = &owned {
                let ann_guard = self.ann.load();
                let ann = ann_guard.get(target).filter(|index| index.is_trained());
                // Probe the graph against the authoritative columnar blob
                // store, not a duplicate vector file. Bind the column Arc
                // locally so the reader's borrow spans the whole probe loop.
                let column = self.blobs.load().get(target).cloned();
                let access = column.as_ref().and_then(|column| {
                    let (idx, dim, dt, qp) = self.vector_access_params(target)?;
                    let reader = column.reader();
                    Some(super::vector_access::NamedVectorAccess::new(
                        &inner, reader, idx, dim, dt, qp,
                    ))
                });
                if let (Some(index), Some(access)) = (ann, access.as_ref()) {
                    let needed = offset.saturating_add(limit);
                    // The cardinality upper bound (when a derived field index
                    // is present) tells us how many points can possibly match;
                    // asking the graph for more than that is pointless.
                    let target_n = filter_cardinality_max
                        .map(|c| c.min(needed))
                        .unwrap_or(needed);
                    // Per-query ef takes precedence; otherwise use the
                    // previous default. The graph config default is a floor.
                    let mut ef = query
                        .hnsw_ef()
                        .unwrap_or_else(|| (limit.saturating_mul(8)).clamp(32, 512));
                    ef = self.storage.cap_ef_search_counted(ef, &self.metrics);
                    let mut k = limit.saturating_mul(4).max(ef);
                    // A honored oversampling widens the probe the same way
                    // dense collections do; rescoring stays exact because
                    // probe scores are discarded below.
                    ef = self
                        .storage
                        .cap_ef_search_counted(ef.saturating_mul(quant_oversample), &self.metrics);
                    let mut hits: Vec<(f32, u32)> = Vec::new();
                    let mut rounds = 0usize;
                    let mut kept = 0usize;
                    let mut visited: u64 = 0;
                    let mut decoded: u64 = 0;
                    let dense_query_norm = crate::distance::query_norm_for_search(metric, values);
                    loop {
                        let probe = if quant_exact {
                            index.probe_exact_with_stats(values, ef, k, access, dense_query_norm)
                        } else {
                            index.probe_with_stats(values, ef, k, access, dense_query_norm)
                        };
                        let (batch, batch_visited, batch_decoded) = match probe {
                            Ok(ok) => ok,
                            Err(_) => break,
                        };
                        visited = visited.saturating_add(batch_visited);
                        decoded = decoded.saturating_add(batch_decoded);
                        hits = batch;
                        kept = hits
                            .iter()
                            .filter(|(_, slot)| {
                                inner
                                    .points
                                    .get(*slot as usize)
                                    .and_then(|p| p.as_ref())
                                    .is_some()
                                    && accept(*slot).unwrap_or(false)
                            })
                            .count();
                        if kept >= target_n || rounds >= 3 {
                            break;
                        }
                        rounds += 1;
                        ef = self.storage.cap_ef_search_counted(ef.saturating_mul(2), &self.metrics);
                        k = k.saturating_mul(2).max(needed.saturating_add(ef));
                    }
                    if rounds > 0 {
                        self.metrics
                            .record_search_retry(crate::metrics::SearchRetry::EfDoubling);
                        if let Some(s) = sink.as_mut() {
                            s.retries += 1;
                        }
                    }
                    if kept >= target_n {
                        candidates = hits.into_iter().map(|(_score, slot)| (slot, 0.0)).collect();
                        used_ann = true;
                        self.metrics.record_probe_stats(visited, decoded);
                        if let Some(s) = sink.as_mut() {
                            s.candidates_visited =
                                Some(s.candidates_visited.unwrap_or(0).saturating_add(visited));
                            s.candidates_decoded =
                                Some(s.candidates_decoded.unwrap_or(0).saturating_add(decoded));
                        }
                    }
                    // else: too few filter-passing candidates even after
                    // widening — fall through to a full exact scan below.
                }
            }
            if !used_ann {
                candidates = (0..inner.points.len() as u32)
                    .filter(|slot| inner.points[*slot as usize].is_some())
                    .map(|slot| (slot, 0.0))
                    .collect();
            }
        }

        // One borrow of the target column / arena for the whole scoring pass.
        let space_blobs = self.space_blobs(target);
        let reader = space_blobs.reader();
        let arena_map = self.multi_of(target).and_then(|arena| arena.map());
        let arena_maps = self.multi_maps();
        let multi_dim = if arena_map.is_some() {
            Some(space.vector_size)
        } else {
            None
        };
        let space_index = self.order_of(target);
        // The posting accumulator already produced the exact score for every
        // candidate on this path. Decoding the point blob again would only
        // re-read unrelated spaces and allocate, so skip it entirely.
        let posting_scored = matches!(&owned, VectorData::Sparse { .. }) && !full_scan;
        let query_norm = match (&owned, full_scan, metric) {
            (VectorData::Sparse { values, .. }, true, crate::types::DistanceMetric::Cosine) => {
                Some(values.iter().map(|v| v * v).sum::<f32>().sqrt())
            }
            _ => None,
        };
        // Preprocess the Multi query once (Cosine sub-vector norms).
        let multi_scorer = match &owned {
            VectorData::Multi(mv) => Some(crate::kind_store::MultiQueryScorer::new(mv, metric)),
            _ => None,
        };
        let (dtype, dtype_params) = self
            .dtype_map
            .get(target)
            .copied()
            .unwrap_or((crate::types::VectorDataType::F32, Default::default()));
        let params = crate::distance::dtype::QuantParams {
            scale: dtype_params.scale,
            zero_point: dtype_params.zero_point,
        };
        let mut scratch = Vec::new();
        let mut collector = TopKCollector::new(offset, limit);
        for (slot, sparse_score) in candidates {
            if !accept(slot)? {
                continue;
            }
            let Some(point) = inner.points[slot as usize].as_ref() else {
                continue;
            };
            // A point missing the target space is not a candidate for it.
            let Some(index) = space_index else {
                continue;
            };
            let score = if posting_scored {
                sparse_score
            } else if let (Some(scorer), VectorData::Multi(mv), Some(map), Some(dim)) =
                (&multi_scorer, &owned, &arena_map, multi_dim)
            {
                // Multi path: preprocessed query, arena-backed sub-vectors.
                let Some(blob) = point.blobs.get(&index) else {
                    continue;
                };
                let Some(flat) = crate::storage::multi_arena::multi_slice(map, *blob, dim) else {
                    continue;
                };
                scorer.score(mv, flat, dim)
            } else {
                let Some(blob) = point.blobs.get(&index) else {
                    continue;
                };
                let stored = {
                    let Some(entry) = reader.bytes(*blob) else {
                        continue;
                    };
                    let Some(view) = crate::storage::point_blobs::view_for_score(
                        entry,
                        dtype,
                        params,
                        &mut scratch,
                    ) else {
                        continue;
                    };
                    view
                };
                score_pair_with_norm(&owned, &stored, metric, query_norm)
            };
            if threshold.is_some_and(|bound| score < bound) {
                continue;
            }
            collector.push(slot, score);
        }

        let scored = collector.finish();

        let with_payload = query
            .with_payload
            .unwrap_or(crate::types::DEFAULT_WITH_PAYLOAD);
        let with_vector = query.with_vector.unwrap_or(false);
        let results: Vec<SearchResult> = scored
            .into_iter()
            .skip(offset)
            .take(limit)
            .filter_map(|(slot, score)| {
                let point = inner.points[slot as usize].as_ref()?;
                let mut result = SearchResult::new(point.id.clone(), score);
                if with_payload {
                    if let Some(payload) = &point.payload {
                        let payload = match &query.payload_selector {
                            Some(selector) => selector.apply(payload),
                            None => payload.clone(),
                        };
                        result = result.with_payload(payload);
                    }
                }
                if with_vector {
                    for (index, blob) in &point.blobs {
                        let Some(space) = self.space_at(*index) else {
                            continue;
                        };
                        if query
                            .vector_spaces
                            .as_ref()
                            .is_some_and(|allowed| !allowed.iter().any(|name| name == space))
                        {
                            continue;
                        }
                        if let Some(data) = self.data_of_space(space, *blob, &arena_maps) {
                            result = result.with_named_vector(space, data);
                        }
                    }
                }
                Some(result)
            })
            .collect();
        let path = if used_ann {
            crate::metrics::SearchPath::Hnsw
        } else {
            crate::metrics::SearchPath::Exact
        };
        let elapsed = started.elapsed();
        if record_metrics {
            self.metrics.record_search(
                path,
                query.filter.is_some(),
                query.effective_limit(),
                elapsed,
            );
        }
        if let Some(s) = sink.as_mut() {
            s.path = path.as_str().to_string();
            s.filtered = query.filter.is_some();
            s.k = query.effective_limit();
            s.results = results.len();
            s.elapsed_ms = elapsed.as_secs_f64() * 1000.0;
        }
        Ok(results)
    }

    /// Fuse per-space rankings with RRF. Each target shares the query's
    /// filters, paging and payload projection; only the vector target differs.
    fn search_fused(
        &self,
        query: &SearchQuery,
        sink: &mut Option<crate::metrics::SearchExecStats>,
        record_metrics: bool,
    ) -> Result<Vec<SearchResult>> {
        let started = std::time::Instant::now();
        // Each target is searched independently with its own filter, threshold
        // and per-target candidate budget; only the final paging is applied by
        // the query-layer fusion of these per-target rankings. Subspace passes
        // fill their own execution stats but do not record collection metrics:
        // the fused query is the one query visible to callers.
        let mut rankings: Vec<Vec<SearchResult>> = Vec::with_capacity(query.vectors.len());
        let mut retries = 0u64;
        let mut visited = 0u64;
        let mut decoded = 0u64;
        let mut has_visited = false;
        let mut has_decoded = false;
        let mut used_ann = false;
        let limit = query.effective_limit();
        let budget = limit
            .saturating_mul(4)
            .max(limit.saturating_add(query.offset.unwrap_or(0)));
        for target in &query.vectors {
            let mut single = query.clone();
            single.vectors = vec![target.clone()];
            single.offset = None;
            match &mut single.search_mode {
                Some(SearchMode::TopK(k)) | Some(SearchMode::KNN { k, .. }) => *k = budget,
                Some(SearchMode::Range { max_results, .. }) => *max_results = Some(budget),
                None => single.limit = budget,
            }
            let mut sub_stats = Some(crate::metrics::SearchExecStats::default());
            rankings.push(self.search_impl_inner(&single, &mut sub_stats, false, false)?);
            let sub = sub_stats.unwrap_or_default();
            retries = retries.saturating_add(sub.retries);
            used_ann |= sub.path == crate::metrics::SearchPath::Hnsw.as_str();
            if let Some(v) = sub.candidates_visited {
                has_visited = true;
                visited = visited.saturating_add(v);
            }
            if let Some(d) = sub.candidates_decoded {
                has_decoded = true;
                decoded = decoded.saturating_add(d);
            }
        }
        let config = query.fusion.clone().unwrap_or_default();
        let offset = query.offset.unwrap_or(0);
        let results = crate::types::query::fuse_rankings(rankings, &config, offset, limit);
        let elapsed = started.elapsed();
        let path = if used_ann {
            crate::metrics::SearchPath::Hnsw
        } else {
            crate::metrics::SearchPath::Exact
        };
        if record_metrics {
            self.metrics
                .record_search(path, query.filter.is_some(), limit, elapsed);
        }
        if let Some(s) = sink.as_mut() {
            s.path = path.as_str().to_string();
            s.filtered = query.filter.is_some();
            s.k = limit;
            s.results = results.len();
            s.retries = retries;
            s.candidates_visited = has_visited.then_some(visited);
            s.candidates_decoded = has_decoded.then_some(decoded);
            s.elapsed_ms = elapsed.as_secs_f64() * 1000.0;
        }
        Ok(results)
    }
}
