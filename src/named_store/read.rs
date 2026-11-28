use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

use crate::error::{Result, VectorSearchError};
use crate::filter;
use crate::types::query::reject_exact_query_controls;
use crate::types::{
    PointId, SearchMode, SearchQuery, SearchResult, VectorData, VectorFilter, VectorPoint,
    VectorSpaceConfig,
};

use super::{score_pair_with_norm, sparse_scores, truncate_topk, NamedStore};


impl NamedStore {
    /// Declared named-vector spaces.
    pub fn spaces(&self) -> BTreeMap<String, VectorSpaceConfig> {
        self.spaces
            .iter()
            .map(|(name, meta)| {
                let space = match meta.kind {
                    crate::types::VectorKind::Sparse => VectorSpaceConfig::sparse(meta.distance),
                    crate::types::VectorKind::Multi => VectorSpaceConfig::multi(
                        meta.vector_size,
                        meta.distance,
                        meta.multi_config
                            .unwrap_or_else(|| crate::types::MultiConfig::new(1)),
                    ),
                    crate::types::VectorKind::Dense => {
                        VectorSpaceConfig::dense(meta.vector_size, meta.distance)
                    }
                };
                (name.clone(), space)
            })
            .collect()
    }

    /// Directory backing this collection.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Directory holding the published generation's data files.
    pub fn data_dir(&self) -> std::path::PathBuf {
        self.generation.read().path()
    }

    /// Engine-level storage tuning.
    pub fn storage_config(&self) -> &crate::types::StorageConfig {
        &self.storage
    }

    /// Admission cap mirrored from the collection configuration.
    pub fn max_points(&self) -> Option<u64> {
        self.max_points
    }

    /// Number of live points.
    pub fn count(&self) -> u64 {
        self.inner.lock().live_count
    }

    /// Operational counters for this collection.
    pub fn metrics(&self) -> &crate::metrics::Metrics {
        &self.metrics
    }

    /// Whether every sparse space's dictionary came from disk at open. `false`
    /// means at least one was rebuilt from the snapshot, which is what a crash
    /// between the manifest write and the snapshot leaves behind.
    pub fn postings_restored(&self) -> bool {
        self.postings
            .load()
            .values()
            .all(|space| space.was_restored())
    }

    /// (bytes of the vector blob files plus Multi arenas, bytes of all
    /// posting buckets).
    pub fn storage_bytes(&self) -> (u64, u64) {
        let blob_bytes: u64 = self.blobs.load().values().map(|blobs| blobs.len()).sum();
        let arena_bytes: u64 = self.multi.load().values().map(|arena| arena.len()).sum();
        (
            blob_bytes + arena_bytes,
            self.postings
                .load()
                .values()
                .map(|space| space.disk_bytes())
                .sum(),
        )
    }

    /// Committed JSON bytes held in `payloads.bin`, outside the snapshot.
    pub fn payload_bytes(&self) -> u64 {
        self.payloads.load().len()
    }

    /// Approximate resident size: the point directory, the norm caches, the
    /// posting dictionaries and the pending posting window. The vectors
    /// themselves live in the mapped blob file.
    pub fn memory_bytes(&self) -> u64 {
        let inner = self.inner.lock();
        let directory = inner.points.capacity() as u64
            * std::mem::size_of::<Option<super::NamedPoint>>() as u64;
        let norms: u64 = inner
            .norms
            .values()
            .map(|space| space.capacity() as u64 * std::mem::size_of::<(u32, f32)>() as u64)
            .sum();
        let postings: u64 = self
            .postings
            .load()
            .values()
            .map(|space| space.memory_bytes())
            .sum();
        let arena: u64 = self
            .multi
            .load()
            .values()
            .map(|arena| arena.mapped_bytes())
            .sum();
        directory
            + norms
            + postings
            + self.blobs.load().values().map(|blobs| blobs.mapped_bytes()).sum::<u64>()
            + arena
    }

    /// Decode one space's vector for result materialization. Multi spaces read
    /// from their arena mapping; every other kind decodes the column blob.
    /// `arena_maps` is loaded once per query/scroll.
    fn data_of_space(
        &self,
        space: &str,
        blob: crate::storage::point_blobs::BlobRef,
        arena_maps: &std::collections::HashMap<String, Arc<memmap2::Mmap>>,
    ) -> Option<crate::types::VectorData> {
        if let (Some(map), Some(meta)) = (arena_maps.get(space), self.spaces.get(space)) {
            let flat = crate::storage::multi_arena::multi_slice(map, blob, meta.vector_size)?
                .to_vec();
            return Some(crate::types::VectorData::Multi(
                crate::types::MultiVector {
                    flat,
                    dim: meta.vector_size,
                },
            ));
        }
        let column = self.space_blobs(space);
        let reader = column.reader();
        let bytes = reader.bytes(blob)?;
        self.decode_space_data(space, bytes)
    }

    /// Number of live points matching `filter`. Pure read.
    pub fn count_by_filter(&self, filter: &VectorFilter) -> Result<u64> {
        let inner = self.inner.lock();
        let mut count = 0u64;
        for (slot, point) in inner
            .points
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.is_some().then_some((i, p.as_ref().expect("live point"))))
        {
            let _ = slot;
            if filter::matches(filter, &point.id, point.payload.as_ref())? {
                count += 1;
            }
        }
        Ok(count)
    }

    /// Exact-scan search. A query with multiple named targets fuses their
    /// per-space rankings with reciprocal rank fusion.
    pub fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>> {
        if query.vectors.len() > 1 {
            return self.search_fused(query);
        }
        let started = std::time::Instant::now();
        let (target, data) = query.single_target()?;
        reject_exact_query_controls(query)?;
        let space = self.spaces.get(target).ok_or_else(|| {
            VectorSearchError::InvalidConfig(format!("unknown named-vector space {target}"))
        })?;
        if data.kind() != space.kind {
            return Err(VectorSearchError::InvalidConfig(format!(
                "space {target} kind is {}, query kind is {}",
                space.kind.as_name(),
                data.kind().as_name()
            )));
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
        // the full filter still runs on every surviving candidate.
        let filter_plan = query.filter.as_ref().and_then(|filter| {
            if inner.payload_indexes.is_empty() {
                None
            } else {
                Some(
                    inner
                        .payload_indexes
                        .plan_filter(filter, inner.points.len()),
                )
            }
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
        if full_scan || !matches!(owned, VectorData::Sparse { .. }) {
            // Dense spaces with a trained ANN probe the graph for candidates;
            // untrained/absent graphs fall back to a full exact scan. The
            // probe only narrows candidates — final scores are recomputed from
            // the authoritative blob encoding below, so recall loss from the
            // approximation never changes a returned result's score.
            let ann_hits = if let crate::types::VectorData::Dense(values) = &owned {
                self.ann
                    .load()
                    .get(target)
                    .filter(|index| index.is_trained())
                    .and_then(|index| {
                        let ef = (limit.saturating_mul(8)).clamp(32, 512);
                        index.probe(values, ef, limit.saturating_mul(4).max(ef)).ok()
                    })
            } else {
                None
            };
            if let Some(hits) = ann_hits {
                candidates = hits
                    .into_iter()
                    .map(|(_score, slot)| (slot, 0.0))
                    .collect();
            } else {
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
        let mut scored: Vec<(u32, f32)> = Vec::new();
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
            } else {
                let Some(blob) = point.blobs.get(&index) else {
                    continue;
                };
                let stored = if let (Some(map), Some(dim)) = (&arena_map, multi_dim) {
                    let Some(flat) =
                        crate::storage::multi_arena::multi_slice(map, *blob, dim)
                    else {
                        continue;
                    };
                    crate::types::VectorView::Multi { flat, dim }
                } else {
                    let Some(entry) = reader.bytes(*blob) else {
                        continue;
                    };
                    let Some(view) = crate::storage::point_blobs::view_for_score(
                        entry, dtype, params, &mut scratch,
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
            scored.push((slot, score));
        }

        truncate_topk(&mut scored, offset, limit);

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
        self.metrics.record_search(
            crate::metrics::SearchPath::Exact,
            query.filter.is_some(),
            started.elapsed(),
        );
        Ok(results)
    }

    /// Fuse per-space rankings with RRF. Each target shares the query's
    /// filters, paging and payload projection; only the vector target differs.
    fn search_fused(&self, query: &SearchQuery) -> Result<Vec<SearchResult>> {
        let started = std::time::Instant::now();
        // Each target is searched independently with its own filter, threshold
        // and per-target candidate budget; only the final paging is applied by
        // the query-layer fusion of these per-target rankings.
        let mut rankings: Vec<Vec<SearchResult>> = Vec::with_capacity(query.vectors.len());
        // RRF/DBSF need candidates beyond the final page: each target gets a
        // deeper budget, while offset is applied once after fusion.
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
            rankings.push(self.search(&single)?);
        }
        let config = query.fusion.clone().unwrap_or_default();
        let offset = query.offset.unwrap_or(0);
        let results = crate::types::query::fuse_rankings(rankings, &config, offset, limit);
        self.metrics.record_search(
            crate::metrics::SearchPath::Exact,
            query.filter.is_some(),
            started.elapsed(),
        );
        Ok(results)
    }

    /// Fetch a point by id.
    pub fn get(&self, point_id: &PointId) -> Result<Option<VectorPoint>> {
        let inner = self.inner.lock();
        let Some(slot) = inner.reverse.get(point_id) else {
            return Ok(None);
        };
        let Some(point) = inner.points[slot as usize].as_ref() else {
            return Ok(None);
        };
        let arena_maps = self.multi_maps();
        let mut vectors = BTreeMap::new();
        for (index, blob) in &point.blobs {
            let Some(space) = self.space_at(*index) else {
                continue;
            };
            if let Some(data) = self.data_of_space(space, *blob, &arena_maps) {
                vectors.insert(space.to_string(), data);
            }
        }
        Ok(Some(VectorPoint {
            id: point.id.clone(),
            vectors,
            payload: point.payload.clone(),
        }))
    }

    /// Paginated scan over live points in slot order.
    pub fn scroll(
        &self,
        limit: usize,
        offset: Option<&PointId>,
        with_payload: Option<bool>,
        with_vector: Option<bool>,
    ) -> Result<(Vec<VectorPoint>, Option<PointId>)> {
        self.scroll_impl(limit, offset, with_payload, with_vector, None)
    }

    /// Paginated scan over live points matching `filter`, in slot order.
    /// `limit` counts only matching points; the cursor is the last match.
    pub fn scroll_by_filter(
        &self,
        filter: &VectorFilter,
        limit: usize,
        offset: Option<&PointId>,
        with_payload: Option<bool>,
        with_vector: Option<bool>,
    ) -> Result<(Vec<VectorPoint>, Option<PointId>)> {
        self.scroll_impl(limit, offset, with_payload, with_vector, Some(filter))
    }

    fn scroll_impl(
        &self,
        limit: usize,
        offset: Option<&PointId>,
        with_payload: Option<bool>,
        with_vector: Option<bool>,
        filter: Option<&VectorFilter>,
    ) -> Result<(Vec<VectorPoint>, Option<PointId>)> {
        let inner = self.inner.lock();
        let start_slot = match offset {
            Some(cursor) => inner
                .reverse
                .get(cursor)
                .map(|slot| slot + 1)
                .unwrap_or(inner.points.len() as u32),
            None => 0,
        };
        let with_payload = with_payload.unwrap_or(true);
        let with_vector = with_vector.unwrap_or(false);
        let arena_maps = self.multi_maps();
        let mut points = Vec::new();
        let mut cursor = None;
        for slot in start_slot as usize..inner.points.len() {
            let Some(point) = inner.points[slot].as_ref() else {
                continue;
            };
            if let Some(filter) = filter {
                if !filter::matches(filter, &point.id, point.payload.as_ref())? {
                    continue;
                }
            }
            let vectors = if with_vector {
                let mut vectors = BTreeMap::new();
                for (index, blob) in &point.blobs {
                    let Some(space) = self.space_at(*index) else {
                        continue;
                    };
                    if let Some(data) = self.data_of_space(space, *blob, &arena_maps) {
                        vectors.insert(space.to_string(), data);
                    }
                }
                vectors
            } else {
                BTreeMap::new()
            };
            points.push(VectorPoint {
                id: point.id.clone(),
                vectors,
                payload: with_payload.then(|| point.payload.clone()).flatten(),
            });
            cursor = Some(point.id.clone());
            if points.len() >= limit {
                break;
            }
        }
        Ok((points, cursor))
    }
}
