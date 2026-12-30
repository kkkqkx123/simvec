use crate::distance::{distance, to_score};
use crate::error::{Result, VectorSearchError};
use crate::types::{PointId, SearchQuery, SearchResult, VectorFilter, VectorPoint};

use super::{op_elapsed, op_start, project_payload, validate_point, MemoryEngine};

#[derive(Clone)]
struct ScoredId {
    score: f32,
    id: PointId,
}

impl PartialEq for ScoredId {
    fn eq(&self, other: &Self) -> bool {
        self.score.total_cmp(&other.score) == std::cmp::Ordering::Equal
    }
}

impl Eq for ScoredId {}

impl PartialOrd for ScoredId {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ScoredId {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score.total_cmp(&other.score)
    }
}

impl MemoryEngine {
    /// Upsert a single point.
    pub fn upsert(&self, collection: &str, point: VectorPoint) -> Result<()> {
        let started = op_start();
        self.with_collection_mut(collection, |c| {
            validate_point(&c.config, &point)
                .inspect_err(|e| c.metrics.record_upsert_error_kind(e.category()))?;
            let existing_payload_bytes = c
                .points
                .get(&point.id)
                .map_or(0, |old| super::serialized_payload_bytes(old.payload.as_ref()));
            let new_payload_bytes = super::serialized_payload_bytes(point.payload.as_ref());
            if c.config.soft_bytes.is_some() || c.config.max_bytes.is_some() {
                let grows = !c.points.contains_key(&point.id);
                let projected = c
                    .quota_used_bytes()
                    .saturating_sub(existing_payload_bytes)
                    .saturating_add(new_payload_bytes)
                    .saturating_add(if grows { c.per_point_bytes() } else { 0 });
                if let Err(error) = c.check_byte_quota(collection, projected) {
                    c.metrics.record_upsert_error_kind(error.category());
                    return Err(error);
                }
            }
            if let Some(cap) = c.config.max_points {
                let grows = !c.points.contains_key(&point.id);
                if grows && c.points.len() as u64 >= cap {
                    let error = VectorSearchError::CapacityExceeded {
                        collection: collection.to_string(),
                        max_points: cap,
                        requested: c.points.len() as u64 + 1,
                    };
                    c.metrics.record_upsert_error_kind(error.category());
                    return Err(error);
                }
            }
            c.points.insert(point.id.clone(), point);
            c.payload_bytes = c
                .payload_bytes
                .saturating_sub(existing_payload_bytes)
                .saturating_add(new_payload_bytes);
            c.metrics
                .record_apply_txn(1, 0, op_elapsed(started));
            self.bump_revision();
            Ok(())
        })
    }

    /// Upsert a batch of points.
    pub fn upsert_batch(&self, collection: &str, points: &[VectorPoint]) -> Result<()> {
        for point in points {
            self.upsert(collection, point.clone())?;
        }
        Ok(())
    }

    /// Delete a point by id. Deleting a missing id is a no-op.
    pub fn delete(&self, collection: &str, point_id: &PointId) -> Result<()> {
        let started = op_start();
        self.with_collection_mut(collection, |c| {
            let removed = c.points.remove(point_id);
            let removed = match removed {
                Some(point) => {
                    c.payload_bytes = c
                        .payload_bytes
                        .saturating_sub(super::serialized_payload_bytes(point.payload.as_ref()));
                    true
                }
                None => false,
            };
            if removed {
                self.bump_revision();
            }
            c.metrics
                .record_apply_txn(0, u64::from(removed), op_elapsed(started));
            Ok(())
        })
    }

    /// Delete a batch of points.
    pub fn delete_batch(&self, collection: &str, point_ids: &[PointId]) -> Result<()> {
        let started = op_start();
        self.with_collection_mut(collection, |c| {
            let mut removed = 0u64;
            for id in point_ids {
                if let Some(point) = c.points.remove(id) {
                    c.payload_bytes = c
                        .payload_bytes
                        .saturating_sub(super::serialized_payload_bytes(point.payload.as_ref()));
                    removed += 1;
                }
            }
            if removed > 0 {
                self.bump_revision();
            }
            c.metrics.record_apply_txn(0, removed, op_elapsed(started));
            Ok(())
        })
    }

    /// Delete every point matching the filter. Returns the number deleted.
    pub fn delete_by_filter(&self, collection: &str, filter: &VectorFilter) -> Result<u64> {
        let started = op_start();
        self.with_collection_mut(collection, |c| {
            let mut doomed = Vec::new();
            for (id, point) in &c.points {
                let matched = crate::filter::matches(filter, id, point.payload.as_ref())
                    .inspect_err(|e| c.metrics.record_delete_error_kind(e.category()))?;
                if matched {
                    doomed.push(id.clone());
                }
            }
            let count = doomed.len() as u64;
            for id in doomed {
                if let Some(point) = c.points.remove(&id) {
                    c.payload_bytes = c
                        .payload_bytes
                        .saturating_sub(super::serialized_payload_bytes(point.payload.as_ref()));
                }
            }
            if count > 0 {
                self.bump_revision();
            }
            c.metrics.record_apply_txn(0, count, op_elapsed(started));
            Ok(count)
        })
    }

    /// Exact-scan search. Scores follow the crate-wide higher-is-better contract.
    /// Kernel dispatch degrades to the scalar baseline on wasm32.
    pub fn search(&self, collection: &str, query: &SearchQuery) -> Result<Vec<SearchResult>> {
        query.validate_nonempty()?;
        query.validate_thresholds()?;
        if query.vectors.len() != 1
            || query.vectors[0].space != crate::types::DEFAULT_VECTOR_NAME
            || query.vectors[0].data.kind() != crate::types::VectorKind::Dense
        {
            return Err(VectorSearchError::InvalidConfig(
                "memory engine supports single-space dense queries only".to_string(),
            ));
        }
        let started = op_start();
        self.with_collection(collection, |c| {
            if query.primary_vector().len() != c.config.vector_size {
                let error = VectorSearchError::InvalidVectorDimension {
                    expected: c.config.vector_size,
                    actual: query.primary_vector().len(),
                };
                c.metrics.record_search_error_kind(error.category());
                return Err(error);
            }
            for (idx, v) in query.primary_vector().iter().enumerate() {
                if !v.is_finite() {
                    let error = VectorSearchError::NonFiniteElement(idx);
                    c.metrics.record_search_error_kind(error.category());
                    return Err(error);
                }
            }
            let offset = query.offset.unwrap_or(0);
            let limit = query.effective_limit();
            let k = offset.saturating_add(limit);
            let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<ScoredId>> =
                std::collections::BinaryHeap::with_capacity(k.min(c.points.len()));
            for point in c.points.values() {
                if let Some(filter) = &query.filter {
                    let matched = crate::filter::matches(filter, &point.id, point.payload.as_ref())
                        .inspect_err(|e| c.metrics.record_search_error_kind(e.category()))?;
                    if !matched {
                        continue;
                    }
                }
                let dist = distance(c.config.distance, query.primary_vector(), point.vector());
                let score = to_score(c.config.distance, dist);
                if let Some(threshold) = query.score_threshold() {
                    if score < threshold {
                        continue;
                    }
                }
                if k == 0 {
                    continue;
                }
                let item = ScoredId {
                    score,
                    id: point.id.clone(),
                };
                if heap.len() < k {
                    heap.push(std::cmp::Reverse(item));
                } else if heap
                    .peek()
                    .is_some_and(|std::cmp::Reverse(worst)| item.score > worst.score)
                {
                    heap.pop();
                    heap.push(std::cmp::Reverse(item));
                }
            }
            let mut top: Vec<ScoredId> = heap
                .into_iter()
                .map(|std::cmp::Reverse(item)| item)
                .collect();
            top.sort_by(|a, b| b.score.total_cmp(&a.score));
            let with_payload = query.with_payload.unwrap_or(true);
            let with_vector = query.with_vector.unwrap_or(false);
            let results: Vec<SearchResult> = top
                .into_iter()
                .skip(offset)
                .take(limit)
                .filter_map(|item| {
                    let point = c.points.get(&item.id)?;
                    let mut result = SearchResult::new(point.id.clone(), item.score);
                    if with_payload {
                        result.payload = project_payload(point.payload.clone(), query);
                    }
                    if with_vector {
                        result.vector = Some(point.vector().to_vec());
                    }
                    Some(result)
                })
                .collect();
            c.metrics.record_search(
                crate::metrics::SearchPath::Exact,
                query.filter.is_some(),
                limit,
                op_elapsed(started),
            );
            Ok(results)
        })
    }

    /// Fetch a point by id. Records `get` latency and failures.
    pub fn get(&self, collection: &str, point_id: &PointId) -> Result<Option<VectorPoint>> {
        let started = super::op_start();
        let result = self.with_collection(collection, |c| Ok(c.points.get(point_id).cloned()));
        let elapsed = super::op_elapsed(started);
        // Metrics live behind the collection lock; a missing collection has no
        // `Metrics` to record into, so only store-level outcomes are counted.
        if let Ok(coll) = self.collections.read() {
            if let Some(c) = coll.get(collection) {
                if result.is_ok() {
                    c.metrics.record_get(elapsed);
                } else {
                    c.metrics.record_get_error(elapsed);
                }
            }
        }
        result
    }

    /// Number of live points.
    pub fn count(&self, collection: &str) -> Result<u64> {
        self.with_collection(collection, |c| Ok(c.live_count()))
    }

    /// Number of live points matching `filter`. Pure read.
    pub fn count_by_filter(&self, collection: &str, filter: &VectorFilter) -> Result<u64> {
        self.with_collection(collection, |c| {
            let mut count = 0u64;
            for (id, point) in &c.points {
                if crate::filter::matches(filter, id, point.payload.as_ref())? {
                    count += 1;
                }
            }
            Ok(count)
        })
    }

    /// Paginated scan ordered by point id string. Records `scroll` latency.
    pub fn scroll(
        &self,
        collection: &str,
        limit: usize,
        offset: Option<&PointId>,
        with_payload: Option<bool>,
        with_vector: Option<bool>,
    ) -> Result<(Vec<VectorPoint>, Option<PointId>)> {
        let started = super::op_start();
        let result = self.with_collection(collection, |c| {
            let mut ids: Vec<&PointId> = c.points.keys().collect();
            ids.sort_by_key(|a| a.to_string());
            let mut skipping = offset.is_some();
            let mut results = Vec::new();
            let mut last: Option<PointId> = None;
            for id in ids {
                if skipping {
                    if Some(id) == offset {
                        skipping = false;
                    }
                    continue;
                }
                if let Some(point) = c.points.get(id) {
                    last = Some(id.clone());
                    let vectors = if with_vector.unwrap_or(false) {
                        point.vectors.clone()
                    } else {
                        Default::default()
                    };
                    results.push(VectorPoint {
                        id: id.clone(),
                        vectors,
                        payload: if with_payload.unwrap_or(true) {
                            point.payload.clone()
                        } else {
                            None
                        },
                    });
                    if results.len() >= limit {
                        break;
                    }
                }
            }
            Ok((results, last))
        });
        let elapsed = super::op_elapsed(started);
        if let Ok(coll) = self.collections.read() {
            if let Some(c) = coll.get(collection) {
                if result.is_ok() {
                    c.metrics.record_scroll(elapsed);
                } else {
                    c.metrics.record_scroll_error(elapsed);
                }
            }
        }
        result
    }

    /// Paginated scan over points matching `filter`, ordered by id string.
    /// `limit` counts only matching points; the cursor is the last match.
    /// A short page does not imply exhaustion: page until an empty page.
    /// Records `scroll` latency.
    pub fn scroll_by_filter(
        &self,
        collection: &str,
        filter: &VectorFilter,
        limit: usize,
        offset: Option<&PointId>,
        with_payload: Option<bool>,
        with_vector: Option<bool>,
    ) -> Result<(Vec<VectorPoint>, Option<PointId>)> {
        let started = super::op_start();
        let result = self.with_collection(collection, |c| {
            let mut ids: Vec<&PointId> = c.points.keys().collect();
            ids.sort_by_key(|a| a.to_string());
            let mut skipping = offset.is_some();
            let mut results = Vec::new();
            let mut last: Option<PointId> = None;
            for id in ids {
                if skipping {
                    if Some(id) == offset {
                        skipping = false;
                    }
                    continue;
                }
                if let Some(point) = c.points.get(id) {
                    if !crate::filter::matches(filter, id, point.payload.as_ref())? {
                        continue;
                    }
                    last = Some(id.clone());
                    let vectors = if with_vector.unwrap_or(false) {
                        point.vectors.clone()
                    } else {
                        Default::default()
                    };
                    results.push(VectorPoint {
                        id: id.clone(),
                        vectors,
                        payload: if with_payload.unwrap_or(true) {
                            point.payload.clone()
                        } else {
                            None
                        },
                    });
                    if results.len() >= limit {
                        break;
                    }
                }
            }
            Ok((results, last))
        });
        let elapsed = super::op_elapsed(started);
        if let Ok(coll) = self.collections.read() {
            if let Some(c) = coll.get(collection) {
                if result.is_ok() {
                    c.metrics.record_scroll(elapsed);
                } else {
                    c.metrics.record_scroll_error(elapsed);
                }
            }
        }
        result
    }
}
