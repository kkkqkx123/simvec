use std::collections::HashMap;

use super::{LocalVectorEngine, SpaceHandle, TxnOp};
use crate::error::{Result, VectorSearchError};
use crate::storage::{WalPoint, WalRecord};
use crate::types::{
    Payload, PayloadSchemaType, PointId, SearchQuery, SearchResult, VectorFilter, VectorPoint,
};

impl LocalVectorEngine {
    /// Upsert a point (WAL-backed).
    pub fn upsert(&self, collection: &str, point: VectorPoint) -> Result<()> {
        match self.require_handle(collection)? {
            SpaceHandle::Named(named) => {
                let result = named
                    .upsert_batch(std::slice::from_ref(&point))
                    .inspect_err(|e| named.metrics().record_upsert_error_kind(e.category()));
                if result.is_ok() {
                    self.after_named_kind_mutation(collection);
                }
                result
            }
            SpaceHandle::Kind(kind) => {
                let result = kind
                    .upsert_batch(std::slice::from_ref(&point))
                    .inspect_err(|e| kind.metrics().record_upsert_error_kind(e.category()));
                if result.is_ok() {
                    self.after_named_kind_mutation(collection);
                }
                result
            }
            SpaceHandle::Dense(store) => {
                let record = match WalPoint::from_point(&point) {
                    Ok(point) => WalRecord::Upsert { point },
                    Err(e) => {
                        store.metrics().record_upsert_error_kind(e.category());
                        return Err(e);
                    }
                };
                let result = store.apply_ops(&[record]);
                if let Err(e) = &result {
                    store.metrics().record_upsert_error_kind(e.category());
                }
                result?;
                self.after_mutation(collection, &store);
                Ok(())
            }
        }
    }

    /// Upsert a batch of points (WAL-backed, single transaction).
    pub fn upsert_batch(&self, collection: &str, points: &[VectorPoint]) -> Result<()> {
        match self.require_handle(collection)? {
            SpaceHandle::Named(named) => {
                let result = named
                    .upsert_batch(points)
                    .inspect_err(|e| named.metrics().record_upsert_error_kind(e.category()));
                if result.is_ok() {
                    self.after_named_kind_mutation(collection);
                }
                result
            }
            SpaceHandle::Kind(kind) => {
                let result = kind
                    .upsert_batch(points)
                    .inspect_err(|e| kind.metrics().record_upsert_error_kind(e.category()));
                if result.is_ok() {
                    self.after_named_kind_mutation(collection);
                }
                result
            }
            SpaceHandle::Dense(store) => {
                let ops: Result<Vec<_>> = points
                    .iter()
                    .map(|p| {
                        Ok(WalRecord::Upsert {
                            point: WalPoint::from_point(p)?,
                        })
                    })
                    .collect();
                let ops = match ops {
                    Ok(ops) => ops,
                    Err(e) => {
                        store.metrics().record_upsert_error_kind(e.category());
                        return Err(e);
                    }
                };
                let result = store.apply_ops(&ops);
                if let Err(e) = &result {
                    store.metrics().record_upsert_error_kind(e.category());
                }
                result?;
                self.after_mutation(collection, &store);
                Ok(())
            }
        }
    }

    /// Replace selected named spaces of an existing point.
    pub fn update_named_vectors(
        &self,
        collection: &str,
        point_id: &PointId,
        vectors: std::collections::BTreeMap<String, crate::types::VectorData>,
    ) -> Result<()> {
        match self.require_handle(collection)? {
            SpaceHandle::Named(named) => named.patch_named(point_id, vectors),
            _ => Err(VectorSearchError::InvalidConfig(format!(
                "collection {collection} is not a named-vectors collection"
            ))),
        }
    }

    /// Delete a point by id (WAL-backed). Deleting a missing id is a no-op.
    pub fn delete(&self, collection: &str, point_id: &PointId) -> Result<()> {
        match self.require_handle(collection)? {
            SpaceHandle::Named(named) => {
                let result = named
                    .delete(point_id)
                    .inspect_err(|e| named.metrics().record_delete_error_kind(e.category()));
                if result.is_ok() {
                    self.after_named_kind_mutation(collection);
                }
                result
            }
            SpaceHandle::Kind(kind) => {
                let result = kind
                    .delete(point_id)
                    .inspect_err(|e| kind.metrics().record_delete_error_kind(e.category()));
                if result.is_ok() {
                    self.after_named_kind_mutation(collection);
                }
                result
            }
            SpaceHandle::Dense(store) => {
                let result = store.apply_ops(&[WalRecord::Delete {
                    point_id: point_id.to_string(),
                }]);
                if let Err(e) = &result {
                    store.metrics().record_delete_error_kind(e.category());
                }
                result?;
                self.after_mutation(collection, &store);
                Ok(())
            }
        }
    }

    /// Delete a batch of points (WAL-backed, single transaction).
    pub fn delete_batch(&self, collection: &str, point_ids: &[PointId]) -> Result<()> {
        match self.require_handle(collection)? {
            SpaceHandle::Named(named) => {
                let result = named
                    .delete_batch(point_ids)
                    .inspect_err(|e| named.metrics().record_delete_error_kind(e.category()));
                if result.is_ok() {
                    self.after_named_kind_mutation(collection);
                }
                result
            }
            SpaceHandle::Kind(kind) => {
                let result = kind
                    .delete_batch(point_ids)
                    .inspect_err(|e| kind.metrics().record_delete_error_kind(e.category()));
                if result.is_ok() {
                    self.after_named_kind_mutation(collection);
                }
                result
            }
            SpaceHandle::Dense(store) => {
                let result = store.apply_ops(&[WalRecord::DeleteBatch {
                    point_ids: point_ids.iter().map(|id| id.to_string()).collect(),
                }]);
                if let Err(e) = &result {
                    store.metrics().record_delete_error_kind(e.category());
                }
                result?;
                self.after_mutation(collection, &store);
                Ok(())
            }
        }
    }

    /// Delete every point matching `filter`. Returns the number deleted.
    pub fn delete_by_filter(&self, collection: &str, filter: &VectorFilter) -> Result<u64> {
        match self.require_handle(collection)? {
            SpaceHandle::Named(named) => {
                let result = named
                    .delete_by_filter(filter)
                    .inspect_err(|e| named.metrics().record_delete_error_kind(e.category()));
                if result.is_ok() {
                    self.after_named_kind_mutation(collection);
                }
                result
            }
            SpaceHandle::Kind(kind) => {
                let result = kind
                    .delete_by_filter(filter)
                    .inspect_err(|e| kind.metrics().record_delete_error_kind(e.category()));
                if result.is_ok() {
                    self.after_named_kind_mutation(collection);
                }
                result
            }
            SpaceHandle::Dense(store) => {
                let deleted = match store.delete_by_filter(filter) {
                    Ok(deleted) => deleted,
                    Err(e) => {
                        store.metrics().record_delete_error_kind(e.category());
                        return Err(e);
                    }
                };
                self.after_mutation(collection, &store);
                Ok(deleted)
            }
        }
    }

    /// Exact full-scan search.
    ///
    /// Output scores follow the crate-wide contract: higher is better
    /// (cosine similarity, inner product, and `1/(1+distance)` for euclid).
    pub fn search(&self, collection: &str, query: &SearchQuery) -> Result<Vec<SearchResult>> {
        match self.require_handle(collection)? {
            SpaceHandle::Named(named) => named
                .search(query)
                .inspect_err(|e| named.metrics().record_search_error_kind(e.category())),
            SpaceHandle::Kind(kind) => kind
                .search(query)
                .inspect_err(|e| kind.metrics().record_search_error_kind(e.category())),
            SpaceHandle::Dense(store) => {
                let results = store.search(query);
                if let Err(e) = &results {
                    store.metrics().record_search_error_kind(e.category());
                }
                results
            }
        }
    }

    /// Run one search and report how it executed ([`SearchExecStats`]).
    ///
    /// The search runs to completion (it is the same work a normal `search`
    /// does); the hits are counted and dropped, only the execution
    /// statistics are returned. Dense collections report the serving path
    /// plus HNSW probe counts; named/kind collections report the path their
    /// metrics attribute the query to and leave probe counts `None`.
    ///
    /// [`SearchExecStats`]: crate::metrics::SearchExecStats
    pub fn search_stats(
        &self,
        collection: &str,
        query: &SearchQuery,
    ) -> Result<crate::metrics::SearchExecStats> {
        match self.require_handle(collection)? {
            SpaceHandle::Named(named) => {
                let (results, mut stats) = named
                    .search_with_stats(query)
                    .inspect_err(|e| named.metrics().record_search_error_kind(e.category()))?;
                stats.results = results.len();
                Ok(stats)
            }
            SpaceHandle::Kind(kind) => {
                // Kind collections have no ANN tier: every query is an
                // exact scan, so the stats are filled here.
                let started = std::time::Instant::now();
                let results = kind
                    .search(query)
                    .inspect_err(|e| kind.metrics().record_search_error_kind(e.category()))?;
                Ok(crate::metrics::SearchExecStats {
                    path: crate::metrics::SearchPath::Exact.as_str().to_string(),
                    filtered: query.filter.is_some(),
                    k: query.effective_limit(),
                    results: results.len(),
                    retries: 0,
                    candidates_visited: None,
                    candidates_decoded: None,
                    elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                })
            }
            SpaceHandle::Dense(store) => match store.search_with_stats(query) {
                Ok((results, mut stats)) => {
                    stats.results = results.len();
                    Ok(stats)
                }
                Err(e) => {
                    store.metrics().record_search_error_kind(e.category());
                    Err(e)
                }
            },
        }
    }

    /// Fetch a point by id. Point-read latency and failures are recorded
    /// in the collection `Metrics` (`get_total/get_errors/get`).
    pub fn get(&self, collection: &str, point_id: &PointId) -> Result<Option<VectorPoint>> {
        match self.require_handle(collection)? {
            SpaceHandle::Named(named) => {
                let started = std::time::Instant::now();
                let result = named.get(point_id);
                let elapsed = started.elapsed();
                if result.is_ok() {
                    named.metrics().record_get(elapsed);
                } else {
                    named.metrics().record_get_error(elapsed);
                }
                result
            }
            SpaceHandle::Kind(kind) => {
                let started = std::time::Instant::now();
                let result = kind.get(point_id);
                let elapsed = started.elapsed();
                if result.is_ok() {
                    kind.metrics().record_get(elapsed);
                } else {
                    kind.metrics().record_get_error(elapsed);
                }
                result
            }
            SpaceHandle::Dense(store) => {
                let started = std::time::Instant::now();
                let result = store.get(point_id);
                let elapsed = started.elapsed();
                if result.is_ok() {
                    store.metrics().record_get(elapsed);
                } else {
                    store.metrics().record_get_error(elapsed);
                }
                result
            }
        }
    }

    /// Number of live points in a collection.
    pub fn count(&self, collection: &str) -> Result<u64> {
        Ok(match self.require_handle(collection)? {
            SpaceHandle::Named(named) => named.count(),
            SpaceHandle::Kind(kind) => kind.count(),
            SpaceHandle::Dense(store) => store.count(),
        })
    }

    /// Number of live points matching `filter`. Pure read.
    pub fn count_by_filter(&self, collection: &str, filter: &VectorFilter) -> Result<u64> {
        match self.require_handle(collection)? {
            SpaceHandle::Named(named) => named.count_by_filter(filter),
            SpaceHandle::Kind(kind) => kind.count_by_filter(filter),
            SpaceHandle::Dense(store) => store.count_by_filter(filter),
        }
    }

    /// Replace the payload for a single point. The point must exist and not
    /// be tombstoned. The entire payload map is replaced atomically.
    pub fn set_payload(
        &self,
        collection: &str,
        point_id: &PointId,
        payload: Payload,
    ) -> Result<()> {
        match self.require_handle(collection)? {
            SpaceHandle::Named(named) => named.set_payload(point_id, payload),
            SpaceHandle::Kind(kind) => kind.set_payload(point_id, payload),
            SpaceHandle::Dense(store) => store.set_payload(point_id, payload),
        }
    }

    /// Remove specific keys from a point's payload. The remaining keys are
    /// preserved. If the point has no payload this is a no-op.
    pub fn delete_payload(
        &self,
        collection: &str,
        point_id: &PointId,
        keys: Vec<String>,
    ) -> Result<()> {
        match self.require_handle(collection)? {
            SpaceHandle::Named(named) => named.delete_payload_keys(point_id, &keys),
            SpaceHandle::Kind(kind) => kind.delete_payload_keys(point_id, &keys),
            SpaceHandle::Dense(store) => store.delete_payload_keys(point_id, keys),
        }
    }

    /// Set a single field on a point's payload (merge semantics). A missing
    /// payload is created containing just this field; all other keys are
    /// preserved. Applied atomically via a WAL-backed transaction.
    pub fn set_payload_field(
        &self,
        collection: &str,
        point_id: &PointId,
        key: String,
        value: serde_json::Value,
    ) -> Result<()> {
        self.set_payload_fields(collection, point_id, Payload::from([(key, value)]))
    }

    /// Merge the given fields into a point's payload within one WAL-backed
    /// transaction: keys in `fields` overwrite their previous values while
    /// all other keys are preserved. A missing payload is created.
    pub fn set_payload_fields(
        &self,
        collection: &str,
        point_id: &PointId,
        fields: Payload,
    ) -> Result<()> {
        match self.require_handle(collection)? {
            SpaceHandle::Named(named) => named.set_payload_fields(point_id, fields),
            SpaceHandle::Kind(kind) => kind.set_payload_fields(point_id, fields),
            SpaceHandle::Dense(store) => store.set_payload_fields(point_id, fields),
        }
    }

    /// Create a payload field index on a collection. The index is populated
    /// synchronously and its definition persisted with the collection.
    pub fn create_payload_index(
        &self,
        collection: &str,
        field: &str,
        schema: PayloadSchemaType,
    ) -> Result<()> {
        let handle = self.require_handle(collection)?;
        let result = match &handle {
            SpaceHandle::Dense(store) => store.create_payload_index(field, schema),
            SpaceHandle::Kind(store) => store.create_payload_index(field, schema),
            SpaceHandle::Named(store) => store.create_payload_index(field, schema),
        };
        if result.is_ok() {
            handle.reconcile_memory_budget();
        }
        result
    }

    /// Drop the payload field index on `field`. Returns whether it existed.
    pub fn delete_payload_index(&self, collection: &str, field: &str) -> Result<bool> {
        let handle = self.require_handle(collection)?;
        let result = match &handle {
            SpaceHandle::Dense(store) => store.delete_payload_index(field),
            SpaceHandle::Kind(store) => store.delete_payload_index(field),
            SpaceHandle::Named(store) => store.delete_payload_index(field),
        };
        if result.as_ref().is_ok_and(|deleted| *deleted) {
            handle.reconcile_memory_budget();
        }
        result
    }

    /// All declared payload indexes as `(field, schema_type)` pairs.
    pub fn list_payload_indexes(
        &self,
        collection: &str,
    ) -> Result<Vec<(String, PayloadSchemaType)>> {
        match self.require_handle(collection)? {
            SpaceHandle::Dense(store) => Ok(store.list_payload_indexes()),
            SpaceHandle::Kind(store) => Ok(store.list_payload_indexes()),
            SpaceHandle::Named(store) => Ok(store.list_payload_indexes()),
        }
    }

    /// Paginated scan over live points in slot order. Page latency and
    /// failures are recorded in the collection `Metrics` (`scroll_*`).
    ///
    /// Returns up to `limit` points starting after `offset` (the last
    /// point_id from the previous page).
    pub fn scroll(
        &self,
        collection: &str,
        limit: usize,
        offset: Option<&PointId>,
        with_payload: Option<bool>,
        with_vector: Option<bool>,
    ) -> Result<(Vec<VectorPoint>, Option<PointId>)> {
        match self.require_handle(collection)? {
            SpaceHandle::Named(named) => {
                let started = std::time::Instant::now();
                let result = named.scroll(limit, offset, with_payload, with_vector);
                let elapsed = started.elapsed();
                if result.is_ok() {
                    named.metrics().record_scroll(elapsed);
                } else {
                    named.metrics().record_scroll_error(elapsed);
                }
                result
            }
            SpaceHandle::Kind(kind) => {
                let started = std::time::Instant::now();
                let result = kind.scroll(limit, offset, with_payload, with_vector);
                let elapsed = started.elapsed();
                if result.is_ok() {
                    kind.metrics().record_scroll(elapsed);
                } else {
                    kind.metrics().record_scroll_error(elapsed);
                }
                result
            }
            SpaceHandle::Dense(store) => {
                let started = std::time::Instant::now();
                let result = store.scroll(limit, offset, with_payload, with_vector);
                let elapsed = started.elapsed();
                if result.is_ok() {
                    store.metrics().record_scroll(elapsed);
                } else {
                    store.metrics().record_scroll_error(elapsed);
                }
                result
            }
        }
    }

    /// Paginated scan over live points matching `filter`, in slot order.
    /// `limit` counts only matching points; the cursor is the last match.
    /// A short page does not imply exhaustion: page until an empty page.
    /// Page latency and failures are recorded as `scroll` metrics.
    pub fn scroll_by_filter(
        &self,
        collection: &str,
        filter: &VectorFilter,
        limit: usize,
        offset: Option<&PointId>,
        with_payload: Option<bool>,
        with_vector: Option<bool>,
    ) -> Result<(Vec<VectorPoint>, Option<PointId>)> {
        match self.require_handle(collection)? {
            SpaceHandle::Named(named) => {
                let started = std::time::Instant::now();
                let result =
                    named.scroll_by_filter(filter, limit, offset, with_payload, with_vector);
                let elapsed = started.elapsed();
                if result.is_ok() {
                    named.metrics().record_scroll(elapsed);
                } else {
                    named.metrics().record_scroll_error(elapsed);
                }
                result
            }
            SpaceHandle::Kind(kind) => {
                let started = std::time::Instant::now();
                let result =
                    kind.scroll_by_filter(filter, limit, offset, with_payload, with_vector);
                let elapsed = started.elapsed();
                if result.is_ok() {
                    kind.metrics().record_scroll(elapsed);
                } else {
                    kind.metrics().record_scroll_error(elapsed);
                }
                result
            }
            SpaceHandle::Dense(store) => {
                let started = std::time::Instant::now();
                let result =
                    store.scroll_by_filter(filter, limit, offset, with_payload, with_vector);
                let elapsed = started.elapsed();
                if result.is_ok() {
                    store.metrics().record_scroll(elapsed);
                } else {
                    store.metrics().record_scroll_error(elapsed);
                }
                result
            }
        }
    }

    /// Commit protocol entry for coordinated transactions.
    ///
    /// Ops are grouped by collection and each collection receives one WAL
    /// transaction. Collections are processed in lexicographic order so a
    /// crash always advances the per-collection water marks in a
    /// deterministic order. Replay is idempotent, so graph WAL replay may
    /// re-apply the same ops without double-applying data.
    ///
    /// The caller's transaction id is intentionally not carried into the
    /// per-collection logs: each collection assigns its own log sequence
    /// numbers, which is what keeps the log order, the apply order and the
    /// slot numbering of every collection consistent on its own. No atomicity
    /// is promised across collections — a crash can leave one collection
    /// committed and another not, and replay converges each one.
    pub fn apply_txn(&self, ops: Vec<TxnOp>) -> Result<()> {
        let mut by_collection: HashMap<String, Vec<WalRecord>> = HashMap::new();
        for op in ops {
            match op {
                TxnOp::Upsert { collection, point } => {
                    let record = match self.require_handle(&collection)? {
                        SpaceHandle::Named(_) => crate::named_store::named_upsert_record(&point)?,
                        SpaceHandle::Kind(_) => kind_upsert_record(&point)?,
                        SpaceHandle::Dense(_) => WalRecord::Upsert {
                            point: WalPoint::from_point(&point)?,
                        },
                    };
                    by_collection.entry(collection).or_default().push(record);
                }
                TxnOp::Delete {
                    collection,
                    point_id,
                } => by_collection
                    .entry(collection)
                    .or_default()
                    .push(WalRecord::Delete {
                        point_id: point_id.to_string(),
                    }),
            }
        }

        let mut names: Vec<String> = by_collection.keys().cloned().collect();
        names.sort_unstable();
        for name in names {
            let ops = by_collection.remove(&name).expect("key present");
            match self.require_handle(&name)? {
                SpaceHandle::Named(named) => named.apply_records(&ops)?,
                SpaceHandle::Kind(kind) => kind.apply_records(&ops)?,
                SpaceHandle::Dense(store) => {
                    store.apply_txn(&ops)?;
                    self.maybe_schedule_compaction(&name, &store);
                }
            }
        }
        Ok(())
    }
}

/// WAL record for a kind-collection upsert inside a coordinated transaction.
fn kind_upsert_record(point: &VectorPoint) -> Result<WalRecord> {
    crate::kind_store::kind_upsert_record(point)
}
