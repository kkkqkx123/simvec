use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use crate::error::{Result, VectorSearchError};
use crate::filter;
use crate::types::{PointId, VectorFilter, VectorPoint, VectorSpaceConfig};

use super::{Inner, NamedStore};

impl NamedStore {
    /// Declared named-vector spaces.
    pub fn spaces(&self) -> BTreeMap<String, VectorSpaceConfig> {
        let spaces = self.spaces.read();
        spaces
            .iter()
            .map(|(name, meta)| {
                let mut space = match meta.kind {
                    crate::types::VectorKind::Sparse => {
                        let mut sparse = VectorSpaceConfig::sparse_typed(
                            meta.distance,
                            meta.modifier,
                            meta.sparse_datatype,
                        )
                        .with_sparse_index_type(meta.sparse_index_type)
                        .with_sparse_dtype_params(meta.sparse_dtype_params);
                        if let Some(threshold) = meta.sparse_full_scan_threshold {
                            sparse = sparse.with_sparse_full_scan_threshold(threshold);
                        }
                        sparse
                    }
                    crate::types::VectorKind::Multi => VectorSpaceConfig::multi(
                        meta.vector_size,
                        meta.distance,
                        meta.multi_config
                            .unwrap_or_else(|| crate::types::MultiConfig::new(1)),
                    ),
                    crate::types::VectorKind::Dense => {
                        let dtype = self
                            .dtype_map
                            .get(name)
                            .map_or(crate::types::VectorDataType::F32, |(dtype, _)| *dtype);
                        VectorSpaceConfig::dense_typed(meta.vector_size, meta.distance, dtype)
                    }
                };
                if let Some(index) = Some(meta.index.clone()) {
                    space = match space {
                        VectorSpaceConfig::Dense { .. } => space.with_index(index),
                        VectorSpaceConfig::Sparse { .. } => space,
                    };
                }
                if let Some(quant) = meta.quantization.clone() {
                    space = match space {
                        VectorSpaceConfig::Dense { .. } => space.with_quantization(quant),
                        VectorSpaceConfig::Sparse { .. } => space,
                    };
                }
                if let Some(memory) = meta.memory {
                    space = space.with_memory(memory);
                }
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

    /// Soft byte quota mirrored from the collection configuration.
    pub fn soft_bytes(&self) -> Option<u64> {
        self.soft_bytes
    }

    /// Hard byte quota mirrored from the collection configuration.
    pub fn max_bytes(&self) -> Option<u64> {
        self.max_bytes
    }

    /// Current byte estimate for the quota check. Sums mapped vector and
    /// arena bytes, posting bytes, payload bytes and WAL bytes without
    /// taking the point lock, so the commit path can call it while `inner`
    /// is held.
    pub fn quota_used_bytes(&self) -> u64 {
        let (vectors, postings) = self.storage_bytes();
        let postings_heap: u64 = self
            .postings
            .load()
            .values()
            .map(|space| space.heap_bytes())
            .sum();
        let aux = self
            .payload_index_bytes
            .load(Ordering::Relaxed)
            .saturating_add(self.norms_bytes.load(Ordering::Relaxed));
        let ann_bytes: u64 = self
            .ann
            .load()
            .values()
            .map(|space| space.accounted_bytes())
            .sum();
        vectors
            .saturating_add(postings)
            .saturating_add(postings_heap)
            .saturating_add(self.payload_bytes())
            .saturating_add(aux)
            .saturating_add(ann_bytes)
            .saturating_add(self.wal.appended_bytes())
            .saturating_add(self.wal.blob_bytes())
    }

    /// Refresh the lock-free quota caches from `inner` after a mutation batch
    /// changed point payloads, field indexes or sparse norms. Callers must
    /// hold the inner lock.
    pub(crate) fn refresh_memory_caches(&self, inner: &Inner) {
        self.payload_resident_bytes.store(
            inner.resident_payload_bytes,
            Ordering::Relaxed,
        );
        self.payload_index_bytes.store(
            inner.payload_indexes.estimated_bytes(),
            Ordering::Relaxed,
        );
        let norms: u64 = inner
            .norms
            .values()
            .map(|space| {
                space.capacity() as u64 * std::mem::size_of::<(u32, f32)>() as u64
            })
            .sum();
        self.norms_bytes.store(norms, Ordering::Relaxed);
    }

    /// Whether the collection's admission estimate has crossed its optional
    /// soft byte quota.
    pub fn quota_soft_exceeded(&self) -> bool {
        self.soft_bytes
            .is_some_and(|soft| self.quota_used_bytes() > soft)
    }

    /// Prime the page cache with vector columns whose placement requests it,
    /// unless a soft quota or the engine budget is already exceeded.
    /// Postings dictionaries and payload pages stay demand-paged.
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
        let spaces = self.spaces.read();
        let blobs = self.blobs.load();
        let multi = self.multi.load();
        for (name, space) in spaces.iter() {
            if !space.memory.is_some_and(|p| p.populate_on_open()) {
                continue;
            }
            if let Some(column) = blobs.get(name) {
                for mapping in column.mappings() {
                    crate::storage::warm_mmap(&mapping);
                }
            }
            if let Some(arena) = multi.get(name) {
                if let Some(mapping) = arena.map() {
                    crate::storage::warm_mmap(&mapping);
                }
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

    /// Conservative per-point growth for the quota projection. Sums each
    /// dense/multi space's actual encoded vector bytes (dtype-aware; multi
    /// multiplied by its sub-vector cap) plus a fixed directory and payload
    /// overhead; sparse postings only grow it.
    pub(crate) fn quota_per_point_bytes(&self) -> u64 {
        let spaces = self.spaces.read();
        let mut total: u64 = 512;
        for (name, meta) in spaces.iter() {
            let dtype = self
                .dtype_map
                .get(name)
                .map_or(crate::types::VectorDataType::F32, |(dtype, _)| *dtype);
            let vectors = match meta.kind {
                crate::types::VectorKind::Dense => {
                    dtype.bytes_per_vector(meta.vector_size) as u64
                }
                crate::types::VectorKind::Multi => {
                    let per_vector = dtype.bytes_per_vector(meta.vector_size) as u64;
                    let count = meta
                        .multi_config
                        .map_or(1, |cfg| cfg.max_vectors_per_point.max(1) as u64);
                    per_vector.saturating_mul(count)
                }
                crate::types::VectorKind::Sparse => 0,
            };
            total = total.saturating_add(vectors);
        }
        total.max(1024)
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

    /// Number of live points.
    pub fn count(&self) -> u64 {
        self.inner.lock().live_count
    }

    /// Whether the dead-slot ratio warrants a background compaction.
    /// Uses the tombstoned-slot ratio plus a minimum absolute garbage count
    /// to avoid thrashing small collections. Byte-level garbage (vector
    /// bytes, arena slack, posting tombstones) is observable through the
    /// maintenance status but deliberately excluded from the trigger: with a
    /// whole-generation rewrite as the only compaction, waking it for a few
    /// kilobytes of arena slack would rewrite megabytes of live bytes.
    /// Only serving collections are ever asked; scratch/quarantine handles
    /// are skipped by the maintenance sweep.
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
        let arena_bytes: u64 = self
            .multi
            .load()
            .values()
            .map(|arena| arena.stored_bytes())
            .sum();
        (
            blob_bytes + arena_bytes,
            self.postings
                .load()
                .values()
                .map(|space| space.disk_bytes())
                .sum(),
        )
    }

    /// Payload bytes charged to the quota: committed JSON bytes held in
    /// `payloads.bin` plus the larger current serialized size of live
    /// in-memory payloads (which includes payloads not yet checkpointed).
    pub fn payload_bytes(&self) -> u64 {
        self.payloads
            .load()
            .len()
            .max(self.payload_resident_bytes.load(Ordering::Relaxed))
    }

    /// Lower-bound estimate of heap structures held resident: the point
    /// directory, norm caches, heap posting dictionaries/pending window,
    /// live payload bytes, payload field indexes, named ANN graphs and the
    /// quantization codebook. Mapped vector blobs/arenas, posting bucket
    /// files and quant code files are deliberately excluded (they are counted
    /// by `quota_used_bytes`).
    pub fn memory_bytes(&self) -> u64 {
        let inner = self.inner.lock();
        let directory = inner.points.capacity() as u64
            * std::mem::size_of::<Option<super::NamedPoint>>() as u64;
        let norms: u64 = inner
            .norms
            .values()
            .map(|space| space.capacity() as u64 * std::mem::size_of::<(u32, f32)>() as u64)
            .sum();
        let ann_bytes: u64 = self
            .ann
            .load()
            .values()
            .map(|space| space.resident_bytes())
            .sum();
        directory
            .saturating_add(norms)
            .saturating_add(inner.resident_payload_bytes)
            .saturating_add(inner.payload_indexes.estimated_bytes())
            .saturating_add(ann_bytes)
            .saturating_add(
                self.postings
                    .load()
                    .values()
                    .map(|space| space.heap_bytes())
                    .sum::<u64>(),
            )
    }

    /// Decode one space's vector for result materialization. Multi spaces read
    /// from their arena mapping; every other kind decodes the column blob.
    /// `arena_maps` is loaded once per query/scroll.
    pub(super) fn data_of_space(
        &self,
        space: &str,
        blob: crate::storage::point_blobs::BlobRef,
        arena_maps: &std::collections::HashMap<String, Arc<memmap2::Mmap>>,
    ) -> Option<crate::types::VectorData> {
        if let (Some(map), Some(meta)) = (arena_maps.get(space), self.space_meta(space)) {
            let flat =
                crate::storage::multi_arena::multi_slice(map, blob, meta.vector_size)?.to_vec();
            return Some(crate::types::VectorData::Multi(crate::types::MultiVector {
                flat,
                dim: meta.vector_size,
            }));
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
        let arena_maps = self.multi_maps();
        let mut points = Vec::new();
        let mut cursor = None;
        for point in inner.points.iter().skip(start_slot as usize).flatten() {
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
