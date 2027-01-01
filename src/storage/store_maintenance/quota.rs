use std::sync::Arc;

use crate::error::{Result, VectorSearchError};
use crate::types::IndexConfig;

use super::super::{CollectionStore, StoreInner};

impl CollectionStore {
    /// Byte estimate for the quota check without taking the store lock.
    /// The caller must hold `inner`; all other handles are lock-free.
    ///
    /// Per-slot terms are charged against the physical layout rather than the
    /// slot address space: a sparse generation (C-B) leaves holes — absent
    /// segments that own no files — inside `[0, slot_capacity)`, and its
    /// `next_slot` high-water mark still spans them. Two bases follow from the
    /// layout invariants:
    ///
    /// * `physical_slots = |S| × segment_slots` — full-width files of every
    ///   present segment (`vectors.bin`, `keys.bin`, `tombstones.bin`).
    /// * `allocated_existing = physical_slots − (slot_capacity − next_slot)` —
    ///   allocated slots inside present segments only: holes lie below
    ///   `next_slot` and every address `>= next_slot` belongs to a present
    ///   segment (possibly a trailing empty one materialised by unbounded
    ///   growth), so this counts payload pointer table / payload page /
    ///   HNSW node coverage without any hole or unallocated tail.
    ///
    /// In a dense generation `physical_slots == slot_capacity` and
    /// `allocated_existing == next_slot`, so its estimate is unchanged to the
    /// byte. `quant.bin` stays on `slot_capacity`: it is still one dense file
    /// mapped over the whole address space.
    pub(crate) fn estimate_locked(&self, inner: &StoreInner) -> u64 {
        let meta = &inner.meta;
        let dim = meta.vector_size;
        let data = self.data_arc();
        let vectors = &data.vectors;
        let dtype = vectors.dtype_meta();
        let segment_slots = meta.segment_slots as u64;
        let physical_slots = vectors.existing_segment_count() as u64 * segment_slots;
        let allocated_existing = physical_slots
            .saturating_sub(meta.slot_capacity.saturating_sub(meta.next_slot));
        let mut total = physical_slots * dtype.bytes_per_vector(dim) as u64;
        // Payload pointer table: 12 bytes per allocated slot of a present segment.
        total += allocated_existing * 12;
        // Payload data area: one page per `blocks_per_page` slots, sized by
        // the configured payload geometry rather than the historical default.
        let blocks_per_page =
            (self.storage.payload_page_size / self.storage.payload_block_size).max(1) as u64;
        // An empty collection owns no payload page; only allocated slots (or
        // an already materialised page) create one.
        let pages = allocated_existing.div_ceil(blocks_per_page);
        // The slot-based page count is a lower-bound layout estimate; large
        // payloads can consume many blocks per slot. Use the actual
        // materialised page bytes across all present payload segments when
        // that is larger, so payload-heavy collections are not under-counted.
        let actual_payload_bytes = {
            let ps_guard = data.payload_store.load();
            ps_guard
                .as_ref()
                .as_ref()
                .map_or(0, |ps| ps.allocated_bytes())
        };
        total += (pages * self.storage.payload_page_size as u64).max(actual_payload_bytes);
        // Directory files: keys (8 B/slot) plus the tombstone bitmap
        // (1 bit/slot, rounded up to whole bytes), both full-width per
        // present segment.
        total += physical_slots * 8 + physical_slots.div_ceil(8);
        // HNSW graph: Arc node per allocated slot actually covered by a
        // published graph plus per-layer adjacency up to 2*m. A collection
        // configured for HNSW but still exact-scanning (never built, skipped
        // under a tight build budget, or after drop_index) owns no graph
        // bytes and must not be charged for them: otherwise a tight
        // build budget keeps rejecting the very build that would create it.
        if let IndexConfig::Hnsw(hnsw) = &meta.index {
            let covered: u64 = data
                .hnsw_segments
                .load()
                .iter()
                .map(|segment| segment.end as u64)
                .max()
                .unwrap_or(0);
            let per_node = 64 + (2 * hnsw.m as u64 + 1) * 4;
            total += allocated_existing.min(covered) * per_node;
        }
        // Quantized codes: derived file plus in-memory codebook for Product.
        // Charged only once the quant store exists (a configured but not yet
        // built quantization owns no code file yet).
        if let Some(qc) = meta.quantization_config.as_ref() {
            if let Some(q) = data.quant.read().as_ref() {
                total += meta.slot_capacity * qc.quant_bytes_per_vector(meta.vector_size) as u64;
                let snap = q.meta_snapshot();
                if let Some(cb) = snap.codebook.as_ref() {
                    total += cb.len() as u64 * 4;
                }
            }
        }
        // IVF lists/centroids are resident heap state owned by the segment
        // index, not covered by the vector-file terms above.
        let ivf_bytes: u64 = data
            .ivf_segments
            .load()
            .iter()
            .map(|segment| segment.index.memory_bytes())
            .sum();
        total = total.saturating_add(ivf_bytes);
        // Auxiliary in-memory filter structures not backed by files.
        total = total.saturating_add(inner.filter_bitmap.allocated_bytes() as u64);
        total = total.saturating_add(inner.payload_indexes.estimated_bytes());
        total += self.wal.appended_bytes();
        total
    }

    /// Conservative admission estimate for the collection in bytes.
    ///
    /// Covers the dense vector area (allocated capacity), the payload data
    /// pages, the payload pointer table, the directory files, the published
    /// HNSW graph (node table plus adjacency estimates), filter bitmaps,
    /// payload indexes and the current WAL. It is an admission estimate, not
    /// an RSS measurement.
    pub fn quota_used_bytes(&self) -> u64 {
        let inner = self.inner.read();
        self.estimate_locked(&inner)
    }

    /// Lower-bound estimate of heap structures held resident for this
    /// collection: frozen id views, hot-tail id maps, filter bitmaps,
    /// payload index structures, in-memory quantization codebook, IVF heap
    /// state and only *materialized* HNSW heap graphs. Mmap-backed serving
    /// views (frozen HNSW segments) and the OS page cache are deliberately
    /// excluded, so this complements rather than replaces the admission
    /// estimate.
    pub fn resident_bytes(&self) -> u64 {
        let inner = self.inner.read();
        let cold: usize = inner.cold.iter().map(|view| view.memory_bytes()).sum();
        let mut total = cold as u64;
        total = total.saturating_add(inner.filter_bitmap.allocated_bytes() as u64);
        total = total.saturating_add(inner.payload_indexes.estimated_bytes());
        // Hot tail directory (reverse id->slot, versions, reserved ids).
        total = total
            .saturating_add(inner.reverse.heap_bytes())
            .saturating_add(inner.versions.heap_bytes())
            .saturating_add(inner.reserved.heap_bytes());
        drop(inner);
        let data = self.data_arc();
        if let Some(q) = data.quant.read().as_ref() {
            if let Some(codebook) = q.meta_snapshot().codebook.as_ref() {
                total = total.saturating_add(codebook.len() as u64 * 4);
            }
        }
        let ivf_bytes: u64 = data
            .ivf_segments
            .load()
            .iter()
            .map(|segment| segment.index.memory_bytes())
            .sum();
        total = total.saturating_add(ivf_bytes);
        // Only materialized (heap) graphs count; frozen segments serve from
        // an mmap-backed resident view with no heap nodes.
        let hnsw_bytes: u64 = data
            .hnsw_segments
            .load()
            .iter()
            .filter(|segment| !segment.graph.is_resident())
            .map(|segment| {
                let per_node = 64 + (2 * segment.graph.m() as u64 + 1) * 4;
                segment.graph.node_count() as u64 * per_node
            })
            .sum();
        total = total.saturating_add(hnsw_bytes);
        // Pending HNSW slots queued for exact scan.
        let pending_capacity = self.pending.lock().capacity() as u64;
        total = total.saturating_add(pending_capacity.saturating_mul(4));
        total
    }

    /// Whether the collection's admission estimate has crossed its optional
    /// soft byte quota.
    pub fn quota_soft_exceeded(&self) -> bool {
        let inner = self.inner.read();
        let used = self.estimate_locked(&inner);
        inner.meta.soft_bytes.is_some_and(|soft| used > soft)
    }

    /// Register this collection with the standalone account created at open
    /// when a budget was configured. Engine-driven opens replace the
    /// standalone account via `bind_memory_account` before any write, so
    /// this only matters for direct store use.
    pub(crate) fn register_standalone_account(&self) {
        if let Some(account) = self.memory_account() {
            let collection = self.inner.read().meta.collection.clone();
            account.register(&collection, self.quota_used_bytes());
        }
    }

    /// Bind the engine-wide admission account.
    pub(crate) fn bind_memory_account(&self, account: Arc<crate::engine::memory::MemoryAccount>) {
        *self.memory_account.write() = Some(account);
    }

    /// Rebind the persisted collection identity after a directory was renamed
    /// into a serving name (promote/restore). Ledger charges and reservations
    /// are keyed by this identity, so it must match the engine's collection
    /// name; the update is persisted so a reopen uses the same key.
    pub(crate) fn bind_serving_name(&self, name: &str) -> Result<()> {
        let mut inner = self.inner.write();
        if inner.meta.collection == name {
            return Ok(());
        }
        inner.meta.collection = name.to_string();
        inner.meta.save(&self.data_dir())?;
        Ok(())
    }

    pub(crate) fn memory_account(
        &self,
    ) -> Option<Arc<crate::engine::memory::MemoryAccount>> {
        self.memory_account.read().clone()
    }

    /// Admit a derived index/quant build against the per-collection and
    /// engine budgets. Callers must hold the build locks.
    pub(crate) fn begin_build(
        &self,
        plan: crate::storage::build_budget::BuildPlan,
    ) -> Option<crate::storage::build_budget::BuildGuard> {
        let (collection, used) = {
            let inner = self.inner.read();
            (inner.meta.collection.clone(), self.estimate_locked(&inner))
        };
        let guard = crate::storage::build_budget::begin_build(
            used,
            &self.storage,
            self.memory_account(),
            &collection,
            plan,
        );
        if guard.is_none() {
            self.metrics.record_build_budget_skip();
        }
        guard
    }

    /// Reserve the growth of a write against the engine budget. The caller
    /// holds `inner` and must commit or drop the returned guard.
    pub(crate) fn reserve_engine_budget_locked(
        &self,
        inner: &StoreInner,
        fresh: u64,
        payload_bytes: u64,
    ) -> Result<Option<crate::engine::memory::MemoryReservation>> {
        let Some(account) = self.memory_account() else {
            return Ok(None);
        };
        let current = self.estimate_locked(inner);
        let projected = self.quota_projection_locked(inner, fresh, payload_bytes);
        account
            .try_reserve_write(&inner.meta.collection, current, projected)
            .map(Some)
    }

    /// Publish the collection's current estimate back to the engine account
    /// after checkpoint/compaction reclaimed space. The version is captured
    /// before the estimate so a write committing in between is never
    /// overwritten by this older snapshot.
    pub(crate) fn reconcile_engine_budget(&self) {
        if let Some(account) = self.memory_account() {
            let collection = self.inner.read().meta.collection.clone();
            let version = account.version(&collection);
            let bytes = self.quota_used_bytes();
            account.reconcile_if_current(&collection, bytes, version);
        }
    }

    /// Projected estimate after `fresh` new slots. Overwrites allocate a
    /// fresh slot, so the live admission count undercounts bytes; callers
    /// pass the upsert count, not the new-id count.
    pub(crate) fn quota_projection_locked(
        &self,
        inner: &StoreInner,
        fresh: u64,
        payload_bytes: u64,
    ) -> u64 {
        if fresh == 0 && payload_bytes == 0 {
            return self.estimate_locked(inner);
        }
        let meta = &inner.meta;
        let dim = meta.vector_size;
        let data = self.data_arc();
        let stride = data.vectors.dtype_meta().bytes_per_vector(dim) as u64;
        let segment_slots = meta.segment_slots as u64;
        let physical_slots = data.vectors.existing_segment_count() as u64 * segment_slots;
        let allocated = physical_slots
            .saturating_sub(meta.slot_capacity.saturating_sub(meta.next_slot));
        let next_slot = meta.next_slot.saturating_add(fresh);
        // `Vectors::grow_to` materialises whole segments, so a quota-bound
        // growth can add more address space than the batch strictly needs.
        // Project that full capacity step (vectors, keys, tombstones and
        // quant codes) instead of only `fresh * stride`.
        let projected_capacity = if next_slot > meta.slot_capacity {
            let seg = segment_slots.max(1);
            next_slot
                .div_ceil(seg)
                .saturating_mul(seg)
                .max(meta.slot_capacity)
        } else {
            meta.slot_capacity
        };
        let capacity_growth = projected_capacity.saturating_sub(meta.slot_capacity);
        let mut extra = capacity_growth.saturating_mul(stride);
        extra = extra.saturating_add(capacity_growth.saturating_mul(8));
        // Tombstone bitmap rounds each absolute capacity up to whole bytes.
        extra = extra.saturating_add(
            projected_capacity
                .div_ceil(8)
                .saturating_sub(meta.slot_capacity.div_ceil(8)),
        );
        if let Some(qc) = meta.quantization_config.as_ref() {
            if data.quant.read().is_some() {
                extra = extra.saturating_add(
                    capacity_growth.saturating_mul(qc.quant_bytes_per_vector(dim) as u64),
                );
            }
        }
        // Payload field indexes only resize when the slot address space
        // actually grows (`ensure_capacity` calls `resize(new_capacity)`).
        // A write that fits the existing capacity must not be charged the
        // latent gap between the live-sized structure and `slot_capacity`.
        if capacity_growth > 0 {
            extra = extra.saturating_add(
                inner
                    .payload_indexes
                    .estimated_bytes_at_capacity(projected_capacity)
                    .saturating_sub(inner.payload_indexes.estimated_bytes()),
            );
            // Equality filter bitmaps grow with the slot range: charge one
            // full-width bitmap's worth (1 bit per new slot) as a conservative
            // lower bound for the fields that see new values.
            extra = extra.saturating_add(capacity_growth.div_ceil(8));
        }
        // Per allocated slot terms: payload pointer table plus HNSW nodes.
        extra = extra.saturating_add(fresh.saturating_mul(12));
        if let IndexConfig::Hnsw(hnsw) = &meta.index {
            if !data.hnsw_segments.load().is_empty() {
                let per_node = 64 + (2 * hnsw.m as u64 + 1) * 4;
                extra = extra.saturating_add(fresh.saturating_mul(per_node));
            }
        }
        // Payload data pages grow stepwise; charge the page boundary delta in
        // addition to the raw payload bytes supplied by the caller. Both the
        // new slots (one block floor each) and the payload's own blocks can
        // cross a page boundary.
        let block_bytes = self.storage.payload_block_size.max(1) as u64;
        let blocks_per_page =
            (self.storage.payload_page_size as u64 / block_bytes).max(1);
        let payload_blocks = payload_bytes.div_ceil(block_bytes);
        let pages_now = allocated.div_ceil(blocks_per_page);
        let pages_next = allocated
            .saturating_add(fresh)
            .saturating_add(payload_blocks)
            .div_ceil(blocks_per_page);
        extra = extra.saturating_add(
            pages_next
                .saturating_sub(pages_now)
                .saturating_mul(self.storage.payload_page_size as u64),
        );
        // WAL record body: the serialized vector row plus per-record framing.
        // The payload JSON bytes are covered by `payload_bytes` below.
        extra = extra.saturating_add(fresh.saturating_mul(stride));
        extra = extra.saturating_add(fresh.saturating_mul(64));
        if payload_bytes > 0 {
            extra = extra.saturating_add(64);
        }
        self.estimate_locked(inner)
            .saturating_add(extra)
            .saturating_add(payload_bytes)
    }

    /// Enforce the byte quota pair. Hard overuse fails with
    /// `InsufficientSpace`; soft overuse records a hit and warns.
    /// Returns whether the soft quota is crossed. Replay bypasses this:
    /// only the pre-log admission path calls it. `payload_bytes` carries
    /// the batch's upsert payload JSON length on top of the conservative
    /// vector-stride projection, so large payloads cannot bypass the quota.
    pub(crate) fn check_byte_quota_locked(
        &self,
        inner: &StoreInner,
        fresh: u64,
        payload_bytes: u64,
    ) -> Result<bool> {
        let soft = inner.meta.soft_bytes;
        let hard = inner.meta.max_bytes;
        if soft.is_none() && hard.is_none() {
            return Ok(false);
        }
        let projected = self.quota_projection_locked(inner, fresh, payload_bytes);
        let soft_hit = soft.is_some_and(|s| projected > s);
        if soft_hit {
            self.metrics.record_quota_soft_hit();
            tracing::warn!(collection = %inner.meta.collection, projected, soft = ?soft, hard = ?hard, "byte soft quota crossed; writes still succeed");
        }
        if let Some(hard) = hard {
            if projected > hard {
                self.metrics.record_quota_hard_reject();
                return Err(VectorSearchError::InsufficientSpace {
                    operation: format!("upsert into {}", inner.meta.collection),
                    needed: projected,
                    available: hard,
                });
            }
        }
        Ok(soft_hit)
    }

    /// Grow storage to accommodate `needed_slots` slots (0-indexed high water).
    ///
    /// `max_points` is enforced against the live-id set by admission
    /// validation before the WAL append; capacity growth itself must accept
    /// overwrites that allocate a fresh slot at the live cap.
    pub(crate) fn ensure_capacity(&self, inner: &mut StoreInner, needed_slots: u64) -> Result<()> {
        if needed_slots <= inner.meta.slot_capacity {
            return Ok(());
        }
        // Quota admission happened before the WAL append (`apply_txn`), which
        // is the only place a byte quota rejection may return a definite
        // error. This function runs on the apply path (and on replay) after
        // the record is durable: rejecting here would turn a clean quota
        // decision into a poisoned commit queue / U-class uncertain outcome.
        // `needed_slots` is also an address-space high-water, not a fresh
        // slot count, so it must never be fed to the admission projection.
        //
        // Bulk inserts arrive in segment-sized batches, so growing exactly to
        // `needed_slots` would grow and checkpoint on every batch: each growth
        // checkpoints every payload segment, which is O(segments) fsyncs per
        // batch and drifts with the collection size. Double the address space
        // when no byte quota constrains it so growth (and its checkpoint) is
        // logarithmic; quota checks above still gate on `needed_slots`, and
        // quota-bound collections keep exact growth.
        let current = inner.meta.slot_capacity;
        let seg = inner.meta.segment_slots as u64;
        let engine_budgeted = self
            .memory_account
            .read()
            .as_ref()
            .is_some_and(|account| account.budget().is_some());
        let unbounded = inner.meta.max_bytes.is_none()
            && inner.meta.soft_bytes.is_none()
            && !engine_budgeted;
        let target = if unbounded && seg > 0 && current > 0 {
            needed_slots
                .max(current.saturating_mul(2))
                .max(current.saturating_add(seg))
        } else {
            needed_slots
        };
        let meta = &mut inner.meta;
        // `max_points` is enforced by `validate_admission_locked` against the
        // live-id set before the WAL append. Capacity growth is triggered by
        // any upsert (including overwrites, which allocate a fresh slot), so
        // re-checking `live_count + 1` here would reject a legal overwrite at
        // the cap once the address space needs another segment.
        let data = self.data_arc();
        data.vectors.grow_to(target)?;
        let new_capacity = data.vectors.slot_capacity();
        data.keys.grow_to(new_capacity)?;
        if let Some(q) = data.quant.read().as_ref() {
            // Quant file growth mirrors vectors capacity; zero-fill new range.
            if let Err(e) = q.grow_to(new_capacity) {
                tracing::warn!(error = %e, "quant grow_to failed; rebuild will recreate the file");
            }
        }

        let next = data.tombstones.load().resized(new_capacity as usize);
        data.tombstones.store(Arc::new(next));

        meta.slot_capacity = new_capacity;
        inner.filter_bitmap.resize(new_capacity as usize);
        inner.payload_indexes.resize(new_capacity as usize);
        // Growth only allocates the new address space; durability of the new
        // slots comes from the WAL plus the regular checkpoint, so no full
        // payload sync happens here.
        let ps_guard = data.payload_store.load();
        if let Some(ps) = ps_guard.as_ref().as_ref() {
            let _ = ps.ensure_segments(new_capacity);
        }
        Ok(())
    }
}
