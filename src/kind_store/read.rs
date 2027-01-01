use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use crate::error::{Result, VectorSearchError};
use crate::filter;
use crate::types::query::reject_exact_query_controls;
use crate::types::{
    PointId, SearchQuery, SearchResult, VectorData, VectorFilter, VectorKind, VectorPoint,
};

use super::{
    prefer_posting_scan, score_view_with_norm, sparse_candidate_scores_pruned, Inner, KindStore,
    TopKCollector,
};

impl KindStore {
    /// Collection kind served by this store.
    pub fn kind(&self) -> VectorKind {
        self.kind
    }

    /// Declared `vector_size` (vocabulary bound / sub-vector dimension).
    pub fn vector_size(&self) -> usize {
        self.dim
    }

    /// Declared distance metric.
    pub fn distance(&self) -> crate::types::DistanceMetric {
        self.distance
    }

    /// Decode a vector blob into an owned payload, honouring the space dtype.
    fn decode_blob_data(&self, bytes: &[u8]) -> Result<crate::types::VectorData> {
        if self.dtype == crate::types::VectorDataType::F32 {
            return crate::storage::point_blobs::decode_vector(bytes)
                .map(|view| view.to_data())
                .ok_or_else(|| {
                    crate::error::VectorSearchError::CorruptData("bad f32 vector blob".to_string())
                });
        }
        let params = crate::distance::dtype::QuantParams {
            scale: self.dtype_params.scale,
            zero_point: self.dtype_params.zero_point,
        };
        crate::storage::point_blobs::decode_vector_typed(bytes, params)
    }

    /// Per-point sub-vector cap for Multi collections (`0` for Sparse).
    pub fn max_vectors_per_point(&self) -> usize {
        self.max_vectors_per_point
    }

    /// Sparse full-scan threshold, if configured.
    pub fn sparse_full_scan_threshold(&self) -> Option<usize> {
        self.sparse_full_scan_threshold
    }

    /// Requested memory placement, if configured.
    pub fn memory(&self) -> Option<crate::types::Memory> {
        self.memory
    }

    /// Admission cap mirrored from the collection configuration.
    pub fn max_points(&self) -> Option<u64> {
        self.max_points
    }

    /// Soft byte quota mirrored from the collection configuration.
    pub fn soft_bytes(&self) -> Option<u64> {
        self.soft_bytes
    }

    /// Hard byte quota mirrored from the collection configuration.
    pub fn max_bytes(&self) -> Option<u64> {
        self.max_bytes
    }

    /// Current byte estimate for the quota check. Sums mapped blob, posting,
    /// payload and WAL bytes without taking the point lock.
    pub fn quota_used_bytes(&self) -> u64 {
        let (vectors, postings) = self.storage_bytes();
        let postings_heap = self.postings.load().heap_bytes();
        let aux = self
            .payload_index_bytes
            .load(Ordering::Relaxed)
            .saturating_add(self.norms_bytes.load(Ordering::Relaxed));
        vectors
            .saturating_add(postings)
            .saturating_add(postings_heap)
            .saturating_add(self.payload_bytes())
            .saturating_add(aux)
            .saturating_add(self.wal.appended_bytes())
            .saturating_add(self.wal.blob_bytes())
    }

    /// Refresh lock-free quota caches from `inner`; caller holds the lock.
    pub(crate) fn refresh_memory_caches(&self, inner: &Inner) {
        self.payload_resident_bytes.store(
            inner.resident_payload_bytes,
            Ordering::Relaxed,
        );
        self.payload_index_bytes.store(
            inner.payload_indexes.estimated_bytes(),
            Ordering::Relaxed,
        );
        let norms = inner.norms.capacity() as u64
            * std::mem::size_of::<(u32, f32)>() as u64;
        self.norms_bytes.store(norms, Ordering::Relaxed);
    }

    /// Whether the collection's admission estimate has crossed its optional
    /// soft byte quota.
    pub fn quota_soft_exceeded(&self) -> bool {
        self.soft_bytes
            .is_some_and(|soft| self.quota_used_bytes() > soft)
    }

    /// Prime the page cache with the vector column whose placement requests
    /// it, unless a soft quota or the engine budget is already exceeded.
    /// Postings and payload pages stay demand-paged.
    pub(crate) fn prefetch_if_cached(
        &self,
        account: Option<&crate::engine::memory::MemoryAccount>,
    ) {
        let budget_exceeded = match account {
            Some(account) => account
                .budget()
                .is_some_and(|budget| account.total_locked() > budget),
            None => self
                .storage
                .memory_budget_bytes
                .is_some_and(|budget| self.quota_used_bytes() > budget),
        };
        if self.quota_soft_exceeded() || budget_exceeded {
            tracing::info!(
                collection = %self.name,
                "soft quota or engine budget exceeded; skipping page-cache warming"
            );
            return;
        }
        if !self.memory.is_some_and(|p| p.populate_on_open()) {
            return;
        }
        let blobs = self.blobs.load();
        for mapping in blobs.mappings() {
            crate::storage::warm_mmap(&mapping);
        }
        if let Some(arena) = self.multi.load().as_ref() {
            if let Some(mapping) = arena.map() {
                crate::storage::warm_mmap(&mapping);
            }
        }
    }

    /// Register this collection with the standalone account created at open
    /// when a budget was configured. Engine-driven opens replace it via
    /// `bind_memory_account` before any write.
    pub(crate) fn register_standalone_account(&self) {
        if let Some(account) = self.memory_account() {
            account.register(&self.name, self.quota_used_bytes());
        }
    }

    /// Bind the engine-wide admission account.
    pub(crate) fn bind_memory_account(&self, account: Arc<crate::engine::memory::MemoryAccount>) {
        *self.memory_account.write() = Some(account);
    }

    pub(crate) fn memory_account(
        &self,
    ) -> Option<Arc<crate::engine::memory::MemoryAccount>> {
        self.memory_account.read().clone()
    }

    /// Reserve write growth against the engine budget before the WAL append.
    pub(crate) fn reserve_engine_budget(
        &self,
        projected: u64,
    ) -> Result<Option<crate::engine::memory::MemoryReservation>> {
        let Some(account) = self.memory_account() else {
            return Ok(None);
        };
        let current = self.quota_used_bytes();
        account
            .try_reserve_write(&self.name, current, projected)
            .map(Some)
    }

    /// Publish the collection's current estimate after space was reclaimed.
    /// The version is captured before the estimate so a write committing in
    /// between is never overwritten by this older snapshot.
    pub(crate) fn reconcile_engine_budget(&self) {
        if let Some(account) = self.memory_account() {
            let version = account.version(&self.name);
            let bytes = self.quota_used_bytes();
            account.reconcile_if_current(&self.name, bytes, version);
        }
    }

    /// Conservative per-point growth for the quota projection: dtype-aware
    /// vector bytes, multiplied by the multi sub-vector cap when applicable,
    /// plus a fixed directory and payload overhead.
    pub(crate) fn quota_per_point_bytes(&self) -> u64 {
        let vectors = if self.kind == crate::types::VectorKind::Multi {
            self.dtype.bytes_per_vector(self.dim) as u64
                * self.max_vectors_per_point.max(1) as u64
        } else if self.kind == crate::types::VectorKind::Dense {
            self.dtype.bytes_per_vector(self.dim) as u64
        } else {
            0
        };
        vectors.saturating_add(1024).max(1024)
    }

    /// Enforce the byte quota pair. Hard overuse fails with
    /// `InsufficientSpace`; soft overuse records a hit and warns.
    /// `payload_bytes` carries the batch's upsert payload JSON length on
    /// top of the conservative per-point projection, so large payloads
    /// cannot bypass the quota.
    pub(crate) fn check_byte_quota(&self, fresh: u64, payload_bytes: u64) -> Result<bool> {
        let soft = self.soft_bytes;
        let hard = self.max_bytes;
        if soft.is_none() && hard.is_none() {
            return Ok(false);
        }
        let projected = self
            .quota_used_bytes()
            .saturating_add(fresh.saturating_mul(self.quota_per_point_bytes()))
            .saturating_add(payload_bytes);
        let soft_hit = soft.is_some_and(|s| projected > s);
        if soft_hit {
            self.metrics.record_quota_soft_hit();
            tracing::warn!(collection = %self.name, projected, soft = ?soft, hard = ?hard, "byte soft quota crossed; writes still succeed");
        }
        if let Some(hard) = hard {
            if projected > hard {
                self.metrics.record_quota_hard_reject();
                return Err(VectorSearchError::InsufficientSpace {
                    operation: format!("upsert into {}", self.name),
                    needed: projected,
                    available: hard,
                });
            }
        }
        Ok(soft_hit)
    }

    /// Directory backing this collection.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Directory holding the published generation's data files.
    pub fn data_dir(&self) -> std::path::PathBuf {
        self.generation.read().path()
    }

    /// Engine-level storage tuning (unused today; kept for symmetry with the
    /// dense store's checkpoint schedule).
    pub fn storage_config(&self) -> &crate::types::StorageConfig {
        &self.storage
    }

    /// Number of live points.
    pub fn count(&self) -> u64 {
        self.inner.lock().live_count
    }

    /// Whether the dead-slot ratio warrants a background compaction.
    /// Mirrors the named-store trigger: tombstoned-slot ratio plus a minimum
    /// absolute garbage count to avoid thrashing small collections.
    pub fn needs_compaction(&self) -> bool {
        const COMPACTION_THRESHOLD: f64 = 0.2;
        const MIN_GARBAGE: u64 = 1000;
        let inner = self.inner.lock();
        let len = inner.points.len() as u64;
        let garbage = len.saturating_sub(inner.live_count);
        garbage >= MIN_GARBAGE && (garbage as f64 / len as f64) >= COMPACTION_THRESHOLD
    }

    /// Operational counters for this collection.
    pub fn metrics(&self) -> &crate::metrics::Metrics {
        &self.metrics
    }

    /// Whether the posting dictionary came from disk at open. `false` means it
    /// was rebuilt from the snapshot because the manifest did not match it —
    /// the state a crash between the manifest write and the snapshot leaves.
    pub fn postings_restored(&self) -> bool {
        self.postings.load().was_restored()
    }

    /// (bytes of the vector blob file plus the Multi arena, bytes of the
    /// posting buckets). All are on disk, not resident.
    pub fn storage_bytes(&self) -> (u64, u64) {
        let blob_bytes = self.blobs.load().len();
        let arena_bytes = self.multi().map_or(0, |arena| arena.stored_bytes());
        (
            blob_bytes.saturating_add(arena_bytes),
            self.postings.load().disk_bytes(),
        )
    }

    /// Committed JSON bytes held in `payloads.bin`, outside the snapshot.
    pub fn payload_bytes(&self) -> u64 {
        self.payloads
            .load()
            .len()
            .max(self.payload_resident_bytes.load(Ordering::Relaxed))
    }

    /// Lower-bound resident heap estimate: point directory, norm cache,
    /// heap posting dictionary/pending window, payload bytes and payload
    /// field indexes. Mapped blobs/arenas are excluded.
    pub fn memory_bytes(&self) -> u64 {
        let inner = self.inner.lock();
        let directory =
            inner.points.capacity() as u64 * std::mem::size_of::<Option<super::KindPoint>>() as u64;
        let norms = inner.norms.capacity() as u64
            * std::mem::size_of::<(u32, f32)>() as u64;
        directory
            .saturating_add(norms)
            .saturating_add(inner.resident_payload_bytes)
            .saturating_add(inner.payload_indexes.estimated_bytes())
            .saturating_add(self.postings.load().heap_bytes())
    }

    /// Number of live points matching `filter`. Pure read.
    pub fn count_by_filter(&self, filter: &VectorFilter) -> Result<u64> {
        let inner = self.inner.lock();
        let mut count = 0u64;
        for slot in inner
            .points
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.is_some().then_some(i))
        {
            let point = inner.points[slot].as_ref().expect("live point");
            if filter::matches(filter, &point.id, point.payload.as_ref())? {
                count += 1;
            }
        }
        Ok(count)
    }
}

impl KindStore {
    /// Exact-scan top-k search over the collection.
    pub fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>> {
        query.validate_nonempty()?;
        query.validate_thresholds()?;
        self.storage.validate_query_window(
            query.offset.unwrap_or(0),
            query.effective_limit(),
        )?;
        let started = std::time::Instant::now();
        let (space, data) = query.single_target()?;
        if space != crate::types::DEFAULT_VECTOR_NAME {
            return Err(VectorSearchError::InvalidConfig(
                "kind collection queries must target the default space".to_string(),
            ));
        }
        reject_exact_query_controls(query)?;
        let mut owned = data.clone().normalized();
        self.validate_data(&owned)?;

        let inner = self.inner.lock();
        // Apply the sparse query-weight modifier once, up front, so both the
        // posting-accumulation and full-scan paths score with identical
        // weights. Only the query side changes; norms/postings stay raw.
        if let VectorData::Sparse { indices, values } = &mut owned {
            let adjusted = crate::kind_store::apply_idf_weights(
                self.modifier,
                indices.as_slice(),
                values.as_slice(),
                &self.postings.load(),
                inner.live_count,
            );
            *values = adjusted;
        }
        let limit = query.effective_limit();
        let offset = query.offset.unwrap_or(0);
        if limit == 0 {
            return Ok(Vec::new());
        }
        // Derived field indexes may narrow the candidate set via a pre-filter
        // mask. The mask is only an upper bound: the full filter still runs on
        // every surviving candidate. Id conditions resolve through the point
        // directory even when no field index is declared.
        let filter_plan = query.filter.as_ref().map(|filter| {
            inner.payload_indexes.plan_filter_with_ids(
                filter,
                inner.points.len(),
                Some(&|id| inner.reverse.get(id)),
            )
        });
        let filter_cardinality_max = filter_plan.as_ref().map(|plan| plan.cardinality_max());
        let pre_mask = filter_plan.and_then(|plan| plan.pre_mask);
        // Filter verdicts are computed lazily and cached per slot: only slots
        // that a posting actually reaches (or that a full scan visits) are
        // tested, never the whole slot table up front.
        let mut verdicts: HashMap<u32, bool> = HashMap::new();
        let mut accept = |slot: u32| -> Result<bool> {
            if let Some(verdict) = verdicts.get(&slot) {
                return Ok(*verdict);
            }
            // A slot excluded by the index mask cannot satisfy the filter;
            // skip the JSON parse entirely.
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

        // Cost choice: compare posting hits with the live point count. When
        // postings are denser than the live set, a pre-filtered full scan is
        // cheaper than accumulating a fat inverted map; otherwise accumulate
        // directly from postings. Both paths share the same lazy filter cache.
        let threshold = query.score_threshold();
        let mut candidates: Vec<(u32, f32)> = Vec::new();
        let mut full_scan = false;
        if let VectorData::Sparse { indices, values } = &owned {
            full_scan = !prefer_posting_scan(
                &self.postings.load(),
                indices,
                inner.live_count,
                filter_cardinality_max,
                self.sparse_full_scan_threshold,
            );
            if !full_scan {
                let top_k = offset.saturating_add(limit);
                candidates = sparse_candidate_scores_pruned(
                    &self.postings.load(),
                    &inner.norms,
                    indices,
                    values,
                    self.distance,
                    top_k,
                    Some(&mut accept),
                )?;
            }
        }
        if full_scan || !matches!(owned, VectorData::Sparse { .. }) {
            candidates = (0..inner.points.len() as u32)
                .filter(|slot| inner.points[*slot as usize].is_some())
                .map(|slot| (slot, 0.0))
                .collect();
        }

        // One borrow of the blob mapping for the whole scoring pass.
        let blobs_guard = self.blobs.load();
        let reader = blobs_guard.reader();
        let arena_map = self.multi().and_then(|arena| arena.map());
        let posting_scored = matches!(&owned, VectorData::Sparse { .. }) && !full_scan;
        let query_norm = match (&owned, full_scan, self.distance) {
            (VectorData::Sparse { values, .. }, true, crate::types::DistanceMetric::Cosine) => {
                Some(values.iter().map(|v| v * v).sum::<f32>().sqrt())
            }
            _ => None,
        };
        // Preprocess the Multi query once (Cosine sub-vector norms) so
        // MaxSim does not recompute |q| for every candidate pair.
        let multi_scorer = match &owned {
            VectorData::Multi(mv) => {
                Some(crate::kind_store::MultiQueryScorer::new(mv, self.distance))
            }
            _ => None,
        };
        let params = crate::distance::dtype::QuantParams {
            scale: self.dtype_params.scale,
            zero_point: self.dtype_params.zero_point,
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
            let score = if posting_scored {
                sparse_score
            } else if let (Some(scorer), VectorData::Multi(mv)) = (&multi_scorer, &owned) {
                // Multi path: score with the preprocessed query (norm cached
                // once per query). Fetch the stored sub-vectors from the arena.
                let map = arena_map.as_ref().ok_or_else(|| {
                    VectorSearchError::CorruptData("multi vector point has no arena".to_string())
                })?;
                let flat = crate::storage::multi_arena::multi_slice(map, point.blob, self.dim)
                    .ok_or_else(|| {
                        VectorSearchError::CorruptData(
                            "multi vector references an invalid arena range".to_string(),
                        )
                    })?;
                scorer.score(mv, flat, self.dim)
            } else {
                let view = {
                    let bytes = reader.bytes(point.blob).ok_or_else(|| {
                        VectorSearchError::CorruptData(
                            "point references a missing vector blob".to_string(),
                        )
                    })?;
                    crate::storage::point_blobs::view_for_score(
                        bytes,
                        self.dtype,
                        params,
                        &mut scratch,
                    )
                    .ok_or_else(|| {
                        VectorSearchError::CorruptData("undecodable vector blob".to_string())
                    })?
                };
                score_view_with_norm(&owned, &view, self.distance, query_norm)
            };
            // Online threshold pruning: a candidate below the bound never
            // enters the TopK selection, reducing work before the sort.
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
                    let data = self.point_data(point.blob, arena_map.as_deref())?;
                    result = result.with_data(data);
                }
                Some(result)
            })
            .collect();
        drop(reader);
        self.metrics.record_search(
            crate::metrics::SearchPath::Exact,
            query.filter.is_some(),
            query.effective_limit(),
            started.elapsed(),
        );
        Ok(results)
    }

    /// Decode one point's vector from either the multi arena or the blob
    /// column. `arena_map` is loaded once per query/scroll.
    fn point_data(
        &self,
        blob: crate::storage::point_blobs::BlobRef,
        arena_map: Option<&memmap2::Mmap>,
    ) -> Option<crate::types::VectorData> {
        if let Some(map) = arena_map {
            let flat = crate::storage::multi_arena::multi_slice(map, blob, self.dim)?.to_vec();
            return Some(crate::types::VectorData::Multi(crate::types::MultiVector {
                flat,
                dim: self.dim,
            }));
        }
        self.blobs.load().reader().to_data(blob)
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
        let arena_map = self.multi().and_then(|arena| arena.map());
        let Some(data) = self.point_data(point.blob, arena_map.as_deref()) else {
            return Ok(None);
        };
        Ok(Some(VectorPoint {
            id: point.id.clone(),
            vectors: BTreeMap::from([(crate::types::DEFAULT_VECTOR_NAME.to_string(), data)]),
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
        self.scroll_inner(None, limit, offset, with_payload, with_vector)
    }

    /// Fetch one page of points, optionally filtered.
    ///
    /// `filter` counts only matching points; the cursor is the last match.
    fn scroll_inner(
        &self,
        filter: Option<&VectorFilter>,
        limit: usize,
        offset: Option<&PointId>,
        with_payload: Option<bool>,
        with_vector: Option<bool>,
    ) -> Result<(Vec<VectorPoint>, Option<PointId>)> {
        self.storage.validate_query_window(0, limit)?;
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
        let blobs_guard = self.blobs.load();
        let reader = if with_vector {
            Some(blobs_guard.reader())
        } else {
            None
        };
        let mut points = Vec::new();
        let mut cursor = None;
        for point in inner.points.iter().skip(start_slot as usize).flatten() {
            if let Some(filter) = filter {
                if !filter::matches(filter, &point.id, point.payload.as_ref())? {
                    continue;
                }
            }
            let vectors = match reader.as_ref() {
                Some(reader) => {
                    let bytes = reader.bytes(point.blob);
                    let data = match bytes {
                        Some(bytes) => self.decode_blob_data(bytes),
                        None => continue,
                    };
                    match data {
                        Ok(data) => {
                            BTreeMap::from([(crate::types::DEFAULT_VECTOR_NAME.to_string(), data)])
                        }
                        Err(_) => continue,
                    }
                }
                None => BTreeMap::new(),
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

    /// Paginated scan over live points matching `filter`, in slot order.
    pub fn scroll_by_filter(
        &self,
        filter: &VectorFilter,
        limit: usize,
        offset: Option<&PointId>,
        with_payload: Option<bool>,
        with_vector: Option<bool>,
    ) -> Result<(Vec<VectorPoint>, Option<PointId>)> {
        self.scroll_inner(Some(filter), limit, offset, with_payload, with_vector)
    }
}
