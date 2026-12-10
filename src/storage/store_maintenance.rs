use std::collections::BTreeMap;
use std::sync::atomic::Ordering as AtomicOrdering;
use std::sync::Arc;

use rayon::prelude::*;

use super::quant::QuantStore;
use super::WalRecord;
use super::{CollectionStore, StoreInner};

use crate::error::{Result, VectorSearchError};
use crate::types::{IndexConfig, QuantizationConfig};

use super::*;

/// Deletes to accumulate before `after_mutation` runs a whole-store HNSW
/// repair. The sweep takes `build_mutex` and counts tombstones across every
/// segment; each delete already heals the graph that held the deleted slot.
const HNSW_REPAIR_TOMBSTONE_BATCH: u64 = 256;

impl CollectionStore {
    /// Whether the tombstone ratio has crossed the compaction threshold.
    ///
    /// The engine polls this after mutations and schedules a background
    /// compaction; visibility of data never depends on compaction having run.
    pub fn needs_compaction(&self) -> bool {
        !self
            .segments_needing_compaction(self.storage.compaction_threshold)
            .is_empty()
    }

    /// Whether the WAL has grown past the checkpoint threshold.
    ///
    /// Tombstone-driven compaction never fires on insert-heavy workloads, so
    /// this size-based trigger is what bounds replay time and log growth.
    pub fn needs_checkpoint(&self) -> bool {
        self.wal.appended_bytes() >= self.storage.wal_checkpoint_bytes
    }

    /// Checkpoint: make every derived file durable, persist the payload
    /// store and truncate the WAL.
    ///
    /// The bulk flush runs without the store lock and without the queue gate:
    /// it fsyncs the payload pages, the payload tracker/bitmask, `keys.bin`
    /// and `vectors.bin`, then persists the tombstone table, while appendable
    /// segments keep receiving writes. Whatever a writer changes meanwhile
    /// stays in the WAL. Readers keep taking the read lock throughout, so a
    /// multi-second fsync storm does not freeze search or scroll.
    ///
    /// The queue gate is closed only for the part that must not race a
    /// transaction: re-syncing the segments a writer touched, publishing the
    /// id trackers, `meta.bin` (written from the *live* state, so a concurrent
    /// `set_quantization_config` or `set_hnsw_config` is not overwritten by a
    /// stale copy), the WAL checkpoint marker (its own append fsyncs
    /// everything preceding it) and the truncate.
    ///
    /// Ordering: data files, then tombstones, then `meta.bin`, then the
    /// marker, then the truncate. A crash at any point leaves the log intact,
    /// so recovery replays forward from a state that is already consistent.
    ///
    /// The `compact_mutex` is held for the whole call: it is the collection's
    /// maintenance-exclusive lock, so compaction (which rewrites the files
    /// this pass flushes) cannot swap them under the flush.
    ///
    /// A published ANN index is not rebuilt here: it is a derived structure
    /// refreshed by the maintenance worker on its own schedule, exactly like
    /// after ordinary mutations.
    pub fn checkpoint(&self) -> Result<u64> {
        self.checkpoint_inner(|| {})
    }

    fn checkpoint_inner(&self, on_flush: impl FnOnce()) -> Result<u64> {
        self.ensure_not_poisoned()?;
        let started = std::time::Instant::now();
        // Compaction and index builds rewrite or replace the files flushed
        // below, so they must not run concurrently with this pass.
        let _maintenance = self.compact_mutex.lock();
        // The bulk flush runs before the gate: appendable segments keep
        // receiving writes while the expensive fsyncs happen, and whatever
        // lands meanwhile stays in the WAL until the gated re-sync below.
        // The live count is reported from the publish point, after the gate
        // drained the queue, so a checkpoint racing queued writes still
        // reports every transaction it waited for.
        let bulk_capacity = self.inner.read().meta.slot_capacity;

        on_flush();
        self.flush_data_files(bulk_capacity)?;
        // Every dirty byte is fsynced, but the tracker rename and the manifest
        // advance have not happened yet: a crash here must leave the log able
        // to replay the difference.
        fault::fault_point("checkpoint_after_flush");

        // Close the queue gate for the publication itself: the log is
        // truncated below, so no transaction may be queued — or halfway
        // through the worker — while the marks are published. No fsync
        // happens here any more: each staged tracker caps its own entries at
        // the frontier its segment had already fsynced (`write_id_tracker`),
        // so a writer that raced the bulk flush is replayed instead of being
        // waited for. That is what keeps this section bounded by renames and
        // small appends rather than by a second flush of the hot segment.
        let gate_started = std::time::Instant::now();
        let _gate = self.queue.quiesce();
        let mut inner = self.inner.write();
        // Everything at or below this mark is durable in every segment. It is
        // the checkpoint's publishable frontier, and it is what the generation
        // and the truncate below may claim: a racing write above it stays in
        // the log even though it is already applied in memory.
        let durable = inner.min_persisted(inner.meta.last_applied_txn);
        let data_dir = self.data_dir();
        // A visible tracker must always name bytes that are already durable.
        // The staged files satisfy that by construction, so the rename needs
        // no re-flush behind it.
        let generation_id = self.generation.read().id();
        segments::publish_id_trackers(
            &data_dir,
            inner.meta.segment_slots,
            inner.segment_persisted.len(),
        )?;
        // The trackers are visible but the manifest still names the old
        // frontier: open must tolerate a tracker that is ahead of it.
        fault::fault_point("checkpoint_after_tracker_publish");
        inner.meta.save(&data_dir)?;
        // A checkpoint is a durable boundary: dropping the reclaim hint keeps
        // live allocation and WAL replay starting from the same scan point.
        inner.free_cursor = 0;
        // Newly frozen segments move from the hot map to cold views built
        // from the trackers just published above; the tail stays hot.
        inner.refresh_cold_views(&data_dir, generation_id)?;
        {
            let tombstones = self.data_arc().tombstones.load();
            let watermark = inner.meta.last_applied_txn;
            let applied = &inner.segment_applied;
            let persisted = &inner.segment_persisted;
            let entries = segments::derive_entries(
                inner.meta.next_slot,
                inner.meta.segment_slots,
                |s| tombstones.bit(s),
                |index| {
                    (
                        applied.get(index).copied().unwrap_or(watermark),
                        persisted.get(index).copied().unwrap_or(watermark),
                    )
                },
            );
            segments::write_with_entries(
                &data_dir,
                generation_id,
                inner.meta.segment_slots,
                inner.meta.next_slot,
                &entries,
            )?;
        }
        // The published trackers are the authoritative id directory for this
        // generation and were renamed in above, before the manifest advances.
        // A crash can therefore only leave them ahead of the manifest, which
        // open tolerates: it caps each point's water mark at the tracker's own
        // frontier and replay re-applies anything newer.
        // The field posting file is derived too, but keeping it at the same
        // generation/lsn as the checkpoint avoids a full rebuild at open. A
        // crash before the manifest advance leaves it ahead of the manifest
        // and open discards it.
        inner
            .payload_indexes
            .save(&data_dir, generation_id, inner.meta.last_applied_txn)?;
        // Publish the generation's lsn before the WAL watermark: recovery
        // never replays past what this generation's files contain. It is the
        // durable frontier, not the applied one, because the trackers above
        // were allowed to leave racing writes unpublished.
        self.generation.write().set_lsn(durable)?;
        self.txns_since_last_save.store(0, AtomicOrdering::Relaxed);
        // Marker first (this append itself fsyncs the log), then truncate
        // through the water mark clamped by live pins. A snapshot pin holds
        // the truncate back so its copy window keeps the segments it needs;
        // the marker segment itself always survives because its LSN is above
        // every truncate water mark.
        //
        // The marker takes a freshly allocated LSN, never the watermark:
        // reusing the watermark would duplicate the previous tail's LSN and
        // break segment-name continuity on a rollover. The generation lsn
        // stays at the watermark (the files contain exactly that); the marker
        // is a no-op whose segment survives the truncate below.
        let watermark = inner.meta.last_applied_txn;
        // Each segment's persisted lsn was advanced independently by
        // flush_segment to its own applied frontier. Do not flatten them to a
        // single watermark: the ACK must be the minimum over real per-segment
        // durable points so a segment that lagged cannot be cut out of the log.
        let marker_lsn = inner.next_lsn;
        inner.next_lsn = marker_lsn + 1;
        if let Err(e) = self.wal.append(&WalTxn {
            txn_id: marker_lsn,
            ops: vec![WalRecord::Compact],
        }) {
            // The gate is closed and `inner` is held: no other LSN can be
            // allocated concurrently, so the number is safely returned.
            inner.next_lsn = marker_lsn;
            return Err(e);
        }
        // The in-memory water mark stays at the watermark (the files contain
        // exactly that); the marker is a no-op whose LSN was consumed from
        // `next_lsn`, so a back-to-back checkpoint naturally allocates a new
        // one. Replay converges on the same numbering.
        let effective = self.wal_pins.clamp(durable);
        let live_now = inner.meta.live_count;
        let collection = inner.meta.collection.clone();
        drop(inner);
        drop(_gate);
        self.last_gate_wait_us.store(
            gate_started.elapsed().as_micros() as u64,
            AtomicOrdering::Relaxed,
        );
        if effective != 0 || watermark == 0 {
            self.wal.truncate_through(effective)?;
        }
        self.clear_maintenance_error();
        self.metrics.record_checkpoint(started.elapsed());
        tracing::debug!(
            collection = %collection,
            live = live_now,
            "wal checkpoint committed"
        );
        Ok(live_now)
    }

    /// Flush every data file touched since the last checkpoint.
    ///
    /// Takes no store lock, so readers are unaffected and appendable segments
    /// keep receiving writes. Whatever this pass misses stays in the WAL until
    /// the gated re-sync that precedes the water mark publish.
    fn flush_data_files(&self, slot_capacity: u64) -> Result<()> {
        let segment_slots = self.inner.read().meta.segment_slots;
        if segment_slots == 0 {
            return Ok(());
        }
        let count = slot_capacity.div_ceil(segment_slots as u64) as usize;
        // Flush independent physical segments in parallel. Each segment owns
        // disjoint files and only takes short inner read/write locks, so no
        // segment's fsync blocks another's. A failure in any segment is
        // recorded once and aborts the pass; already-durable segments keep
        // their advanced persisted marks.
        let result: Result<()> = (0..count)
            .into_par_iter()
            .try_for_each(|index| self.flush_segment(index, segment_slots, slot_capacity));
        if let Err(err) = result {
            self.record_maintenance_error(&err.to_string());
            return Err(err);
        }
        Ok(())
    }

    /// Flush one segment's dirty files and stage its id tracker.
    ///
    /// The frontier is captured in a short metadata read; fsyncs run outside
    /// the store lock so writers in other segments keep going. A failure
    /// leaves this segment's persisted mark untouched, so the WAL ack cannot
    /// advance past bytes this segment has not written.
    ///
    /// The tracker is **staged only**: while the queue gate is open a
    /// concurrent write could enter it before its bytes are fsynced.
    /// `publish_id_trackers` renames it in under the gate.
    fn flush_segment(&self, index: usize, segment_slots: u32, slot_capacity: u64) -> Result<()> {
        let (frontier, persisted, start, end) = {
            let inner = self.inner.read();
            (
                inner
                    .segment_applied
                    .get(index)
                    .copied()
                    .unwrap_or(inner.meta.last_applied_txn),
                inner
                    .segment_persisted
                    .get(index)
                    .copied()
                    .unwrap_or(inner.meta.last_applied_txn),
                index as u32 * segment_slots,
                ((index as u32 * segment_slots) as u64 + segment_slots as u64).min(slot_capacity)
                    as u32,
            )
        };
        // A segment whose frontier has not advanced since its last flush
        // holds no new bytes: skip every file write for it. A write racing
        // this check stays in the WAL and is flushed by a later pass.
        if frontier <= persisted {
            let mut inner = self.inner.write();
            inner.ensure_segment_len(index + 1);
            return Ok(());
        }
        #[cfg(test)]
        self.segment_flushes.fetch_add(1, AtomicOrdering::Relaxed);
        let data = self.data_arc();
        if let Some(ps) = data.payload_store.load().as_ref().as_ref() {
            ps.checkpoint_segment(index)?;
        }
        data.keys.sync_segment(index)?;
        data.vectors.sync_segment(index)?;
        data.tombstones
            .load()
            .save_segment(data.dir(), start, segment_slots, slot_capacity)?;
        let generation = self.generation.read().id();
        segments::write_id_tracker(&data, start, end, &self.inner.read(), generation, frontier)?;
        let mut inner = self.inner.write();
        inner.ensure_segment_len(index + 1);
        inner.segment_persisted[index] = inner.segment_persisted[index].max(frontier);
        Ok(())
    }

    /// Test-only: run a checkpoint with a probe invoked at the start of the
    /// unlocked flush, so a test can assert which locks that phase holds.
    #[cfg(test)]
    pub(crate) fn checkpoint_with_probe(&self, probe: impl FnOnce()) -> Result<u64> {
        self.checkpoint_inner(probe)
    }

    /// Test-only: whether the store write lock is currently free.
    #[cfg(test)]
    pub(crate) fn write_lock_free(&self) -> bool {
        match self.inner.try_write() {
            Some(guard) => {
                drop(guard);
                true
            }
            None => false,
        }
    }

    /// Test-only: whether the store read lock is currently free.
    #[cfg(test)]
    pub(crate) fn read_lock_free(&self) -> bool {
        match self.inner.try_read() {
            Some(guard) => {
                drop(guard);
                true
            }
            None => false,
        }
    }

    /// Test-only: how many segment flush passes have run, counted per segment.
    #[cfg(test)]
    pub(crate) fn segment_flushes(&self) -> u64 {
        self.segment_flushes.load(AtomicOrdering::Relaxed)
    }

    /// Byte estimate for the quota check without taking the store lock.
    /// The caller must hold `inner`; all other handles are lock-free.
    pub(super) fn estimate_locked(&self, inner: &StoreInner) -> u64 {
        let meta = &inner.meta;
        let dim = meta.vector_size;
        let dtype = self.data_arc().vectors.dtype_meta();
        let mut total = meta.slot_capacity * dtype.bytes_per_vector(dim) as u64;
        // Payload pointer table: 12 bytes per slot.
        total += meta.next_slot * 12;
        // Payload data area: one page per `blocks_per_page` slots, sized by
        // the configured payload geometry rather than the historical default.
        let blocks_per_page =
            (self.storage.payload_page_size / self.storage.payload_block_size).max(1) as u64;
        let pages = meta.next_slot.div_ceil(blocks_per_page).max(1);
        total += pages * self.storage.payload_page_size as u64;
        // Directory file: keys (8 B/slot) plus the tombstone bitmap
        // (1 bit/slot, rounded up to whole bytes).
        total += meta.slot_capacity * 8 + meta.slot_capacity.div_ceil(8);
        // HNSW graph: Arc node per slot plus per-layer adjacency up to 2*m.
        if let IndexConfig::Hnsw(hnsw) = &meta.index {
            let per_node = 64 + (2 * hnsw.m as u64 + 1) * 4;
            total += meta.next_slot * per_node;
        }
        // Quantized codes: derived file plus in-memory codebook for Product.
        if let Some(qc) = meta.quantization_config.as_ref() {
            total += meta.slot_capacity * qc.quant_bytes_per_vector(meta.vector_size) as u64;
            let data = self.data_arc();
            if let Some(q) = data.quant.read().as_ref() {
                let snap = q.meta_snapshot();
                if let Some(cb) = snap.codebook.as_ref() {
                    total += cb.len() as u64 * 4;
                }
            };
        }
        total += self.wal.appended_bytes();
        total
    }

    /// Estimated resident index footprint in bytes.
    ///
    /// Covers the dense vector area (allocated capacity), the payload data
    /// pages, the payload pointer table, the directory files, the published
    /// HNSW graph (node table plus adjacency estimates) and the current WAL.
    /// It is an admission estimate, not an accounting figure: callers use it
    /// to judge whether a collection fits the host before writing.
    pub fn memory_estimate(&self) -> u64 {
        let inner = self.inner.read();
        self.estimate_locked(&inner)
    }

    /// Projected estimate after `fresh` new slots. Overwrites allocate a
    /// fresh slot, so the live admission count undercounts bytes; callers
    /// pass the upsert count, not the new-id count.
    pub(super) fn quota_projection_locked(
        &self,
        inner: &StoreInner,
        fresh: u64,
        payload_bytes: u64,
    ) -> u64 {
        let dim = inner.meta.vector_size;
        let stride = self.data_arc().vectors.dtype_meta().bytes_per_vector(dim) as u64;
        self.estimate_locked(inner)
            .saturating_add(fresh.saturating_mul(stride))
            .saturating_add(payload_bytes)
    }

    /// Enforce the byte quota pair. Hard overuse fails with
    /// `InsufficientSpace`; soft overuse records a hit and warns.
    /// Returns whether the soft quota is crossed. Replay bypasses this:
    /// only the pre-log admission path calls it. `payload_bytes` carries
    /// the batch's upsert payload JSON length on top of the conservative
    /// vector-stride projection, so large payloads cannot bypass the quota.
    pub(super) fn check_byte_quota_locked(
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

    /// Incrementally repair the HNSW graph by removing references to
    /// tombstoned slots from adjacency lists.
    ///
    /// This is an alternative to full rebuild after compaction: instead of
    /// invalidating the entire index, only nodes with stale references are
    /// touched. The repair is idempotent and can be called repeatedly as
    /// tombstones accumulate.
    ///
    /// Returns the number of nodes whose adjacency lists were modified,
    /// or 0 if no index is published or no repair was needed.
    pub fn repair_hnsw(&self) -> Result<usize> {
        let data = self.data_arc();
        let segments = data.hnsw_segments.load();
        if segments.is_empty() {
            // No published graph: nothing can be stale, so the backlog that
            // triggers the next sweep stays empty as well.
            self.hnsw_tombstones_pending
                .store(0, AtomicOrdering::Relaxed);
            return Ok(0);
        }
        let (dim, metric, segment_slots, next_slot, name, config) = {
            let inner = self.inner.read();
            (
                inner.meta.vector_size,
                inner.meta.distance,
                inner.meta.segment_slots,
                inner.meta.next_slot,
                inner.meta.collection.clone(),
                match &inner.meta.index {
                    IndexConfig::Hnsw(cfg) => cfg.clone(),
                    _ => crate::types::HnswConfig::default(),
                },
            )
        };
        let boundary = super::segments::immutable_end(next_slot, segment_slots);
        let group_slots = super::segments::hnsw_group_slots(segment_slots);
        let tombstones = data.tombstones.load();
        let vectors = data.vectors.snapshot();
        let _guard = self.build_mutex.lock();
        // Partition published entries: complete-region entries regroup by
        // frame (one rebuild covers the whole current frame, absorbing
        // stale partial ranges left over from an earlier tail era), while
        // tail entries keep per-entry handling below.
        let mut frames: BTreeMap<u32, Vec<super::segment_hnsw::SegmentHnsw>> = BTreeMap::new();
        let mut tail_entries: Vec<super::segment_hnsw::SegmentHnsw> = Vec::new();
        for segment in segments.iter() {
            if segment.start >= boundary {
                tail_entries.push(segment.clone());
            } else {
                frames
                    .entry(super::segments::hnsw_group_start(
                        segment.start as u64,
                        segment_slots,
                    ))
                    .or_default()
                    .push(segment.clone());
            }
        }
        let mut repaired = 0usize;
        let mut graphs = Vec::with_capacity(segments.len() + frames.len());
        for (gstart, members) in frames {
            let gend = (gstart as u64 + group_slots).min(boundary as u64) as u32;
            let dirty = members.iter().any(|member| {
                let len = (member.end - member.start).max(1) as usize;
                let dead = (member.start..member.end)
                    .filter(|slot| tombstones.bit(*slot as usize))
                    .count();
                let drift = dead as f64 / len as f64;
                // A few tombstones are repaired through their complete inbound
                // neighborhoods; a dense stale graph is cheaper to rebuild.
                // Heals materialize a resident segment once, then run on the
                // heap graph for the rest of this pass.
                !member.graph.covers_all(len) || drift > 0.25 || member.graph.stale_ratio() > 0.25
            });
            if dirty {
                if let Some(rebuilt) = self.rebuild_segment_hnsw(
                    crate::storage::index_lifecycle::SegmentBuildSpec {
                        start: gstart,
                        end: gend,
                        name: &name,
                        dim,
                        metric,
                        segment_slots,
                        grouped: true,
                    },
                    &config,
                )? {
                    graphs.push(rebuilt);
                    repaired += (gend - gstart) as usize;
                    continue;
                }
            }
            for mut member in members {
                let dead = (member.start..member.end)
                    .filter(|slot| tombstones.bit(*slot as usize))
                    .count();
                if dead > 0 {
                    let metrics = self.metrics_arc();
                    let dtype = data.vectors.dtype_meta();
                    for slot in member.start..member.end {
                        if tombstones.bit(slot as usize) {
                            member.graph.heal_deleted_with_dtype(
                                slot - member.start,
                                &crate::index::hnsw::SegmentVectors {
                                    vectors: &vectors,
                                    segment_slots,
                                    slot_base: member.start,
                                    dtype,
                                },
                                |global| tombstones.bit(global as usize),
                                &metrics,
                            );
                        }
                    }
                    repaired += dead;
                }
                graphs.push(member);
            }
        }
        // Tail entries keep the per-entry discipline: heal live
        // neighborhoods, rebuild only the tail range when too stale.
        for segment in tail_entries {
            let len = (segment.end - segment.start).max(1) as usize;
            let dead = (segment.start..segment.end)
                .filter(|slot| tombstones.bit(*slot as usize))
                .count();
            let drift = dead as f64 / len as f64;
            // A few tombstones are repaired through their complete inbound
            // neighborhoods; a dense stale graph is cheaper to rebuild.
            // Heals materialize a resident segment once, then run on the
            // heap graph for the rest of this pass.
            if !segment.graph.covers_all(len) || drift > 0.25 || segment.graph.stale_ratio() > 0.25
            {
                if let Some(rebuilt) = self.rebuild_segment_hnsw(
                    crate::storage::index_lifecycle::SegmentBuildSpec {
                        start: segment.start,
                        end: segment.end,
                        name: &name,
                        dim,
                        metric,
                        segment_slots,
                        grouped: false,
                    },
                    &config,
                )? {
                    graphs.push(rebuilt);
                    repaired += len;
                    continue;
                }
            } else if dead > 0 {
                let mut segment = segment;
                let metrics = self.metrics_arc();
                let dtype = data.vectors.dtype_meta();
                for slot in segment.start..segment.end {
                    if tombstones.bit(slot as usize) {
                        segment.graph.heal_deleted_with_dtype(
                            slot - segment.start,
                            &crate::index::hnsw::SegmentVectors {
                                vectors: &vectors,
                                segment_slots,
                                slot_base: segment.start,
                                dtype,
                            },
                            |global| tombstones.bit(global as usize),
                            &metrics,
                        );
                    }
                }
                repaired += dead;
                graphs.push(segment);
                continue;
            }
            graphs.push(segment);
        }
        data.hnsw_segments.store(Arc::new(graphs));
        // The sweep consumed every tombstone that existed when it started.
        // Deletes applied while it ran re-increment the counter, so the next
        // batch is still detected.
        self.hnsw_tombstones_pending
            .store(0, AtomicOrdering::Relaxed);
        Ok(repaired)
    }

    /// Whether enough deletes accumulated to justify a whole-store graph
    /// repair. Cheap: one relaxed load, no locks. The batch comes from the
    /// engine tuning and defaults to the historical constant when unset.
    pub(crate) fn hnsw_repair_due(&self) -> bool {
        let batch = self
            .storage
            .hnsw_repair_tombstone_batch
            .unwrap_or(HNSW_REPAIR_TOMBSTONE_BATCH);
        self.hnsw_tombstones_pending.load(AtomicOrdering::Relaxed) >= batch
    }

    /// Grow storage to accommodate `needed_slots` slots (0-indexed high water).
    ///
    /// Refuses to grow past the collection's optional `max_points` cap: the
    /// cap is the caller's admission contract, so an over-limit upsert fails
    /// loudly instead of silently allocating index memory the host may not
    /// have.
    pub(super) fn ensure_capacity(&self, inner: &mut StoreInner, needed_slots: u64) -> Result<()> {
        if needed_slots <= inner.meta.slot_capacity {
            return Ok(());
        }
        if inner.meta.max_bytes.is_some() || inner.meta.soft_bytes.is_some() {
            let growth = needed_slots.saturating_sub(inner.meta.slot_capacity);
            let projected = self.quota_projection_locked(inner, growth, 0);
            if let Some(soft) = inner.meta.soft_bytes {
                if projected > soft {
                    self.metrics.record_quota_soft_hit();
                }
            }
            if let Some(hard) = inner.meta.max_bytes {
                if projected > hard {
                    self.metrics.record_quota_hard_reject();
                    return Err(VectorSearchError::InsufficientSpace {
                        operation: format!("grow {}", inner.meta.collection),
                        needed: projected,
                        available: hard,
                    });
                }
            }
        }
        // Bulk inserts arrive in segment-sized batches, so growing exactly to
        // `needed_slots` would grow and checkpoint on every batch: each growth
        // checkpoints every payload segment, which is O(segments) fsyncs per
        // batch and drifts with the collection size. Double the address space
        // when no byte quota constrains it so growth (and its checkpoint) is
        // logarithmic; quota checks above still gate on `needed_slots`, and
        // quota-bound collections keep exact growth.
        let current = inner.meta.slot_capacity;
        let seg = inner.meta.segment_slots as u64;
        let unbounded = inner.meta.max_bytes.is_none() && inner.meta.soft_bytes.is_none();
        let target = if unbounded && seg > 0 && current > 0 {
            needed_slots
                .max(current.saturating_mul(2))
                .max(current.saturating_add(seg))
        } else {
            needed_slots
        };
        let meta = &mut inner.meta;
        if let Some(cap) = meta.max_points {
            // The cap bounds live points, not the slot address space: a
            // reclaimed or tombstoned slot still occupies an address, so
            // comparing the frontier would reject writes the admission path
            // already accepted.
            let live = meta.live_count + 1;
            if live > cap {
                return Err(VectorSearchError::CapacityExceeded {
                    collection: meta.collection.clone(),
                    max_points: cap,
                    requested: live,
                });
            }
        }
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

    /// Build or rebuild quantization from the current live set.
    ///
    /// Heavy work (collecting vectors and training codebooks) runs without
    /// holding the store write lock, under the same `build_mutex` that
    /// serializes index builds and compaction. The product codebook requires
    /// k-means; scalar/binary need only a range scan.
    pub fn build_quantization(&self) -> Result<bool> {
        self.ensure_not_poisoned()?;
        if let Some(budget) = self.storage.build_memory_budget_bytes {
            let estimate = self.memory_estimate();
            if estimate > budget {
                let collection = self.inner.read().meta.collection.clone();
                tracing::info!(collection = %collection, estimate, budget, "quant build budget exceeded; serving exact vectors");
                return Ok(false);
            }
        }
        let qc = {
            let inner = self.inner.read();
            match &inner.meta.quantization_config {
                Some(qc) => qc.clone(),
                _ => return Ok(false),
            }
        };
        // Exclusive with compaction and index builds (order: compact -> build)
        // so slot numbers stay stable and quant files are not rewritten
        // concurrently by compaction.
        let _compact_guard = self.compact_mutex.lock();
        let _guard = self.build_mutex.lock();
        let (dim, distance, segment_slots, next_slot) = {
            let inner = self.inner.read();
            (
                inner.meta.vector_size,
                inner.meta.distance,
                inner.meta.segment_slots,
                inner.meta.next_slot,
            )
        };
        let data = self.data_arc();
        // If store has no quant yet, create one now.
        {
            let mut qguard = data.quant.write();
            if qguard.is_none() {
                let capacity = self.inner.read().meta.slot_capacity;
                *qguard = Some(QuantStore::create(
                    data.dir(),
                    dim,
                    distance,
                    &qc,
                    segment_slots,
                    capacity,
                )?);
            }
        }
        let live: Vec<u32> = {
            let tomb = data.tombstones.load();
            (0..next_slot as u32)
                .filter(|&s| !tomb.bit(s as usize))
                .collect()
        };
        if live.is_empty() {
            return Ok(false);
        }
        let vsnap = data.vectors.snapshot();
        // Delegate training to QuantStore. No external cancellation source is
        // wired yet; rebuild checks the flag cooperatively.
        let stopped = std::sync::atomic::AtomicBool::new(false);
        let quant_store = data.quant.read();
        let qs = quant_store.as_ref().expect("quant store exists");
        qs.rebuild(
            &vsnap,
            segment_slots,
            &live,
            dim,
            &stopped,
            data.vectors.dtype_meta(),
        )?;
        Ok(true)
    }

    /// Whether quantization is active and ready for search.
    pub fn has_quantization(&self) -> bool {
        self.data_arc()
            .quant
            .read()
            .as_ref()
            .is_some_and(|q| q.is_ready())
    }

    /// Quantization config in effect, if any.
    pub fn quantization_config(&self) -> Option<crate::types::QuantizationConfig> {
        self.inner.read().meta.quantization_config.clone()
    }

    /// Replace quantization config at runtime (engine setting). Persists to
    /// `meta.bin` and creates or replaces the quant files accordingly.
    ///
    /// Crash-safe order: quant files are created/synced first, then `meta.bin`
    /// is swapped. If the process crashes before `meta.bin` is durable the
    /// collection reopens without quantization (fallback to exact); orphan
    /// quant files are discarded on the next open.
    pub fn set_quantization_config(&self, config: QuantizationConfig) -> Result<()> {
        self.ensure_not_poisoned()?;
        config.validate(self.inner.read().meta.vector_size)?;
        // Create quant files before persisting meta, so a crash
        // cannot leave meta claiming quantization while files are missing.
        let new_quant = {
            // Pre-create the store while not holding the inner write lock.
            let (dim, distance, segment_slots, slot_capacity) = {
                let inner = self.inner.read();
                (
                    inner.meta.vector_size,
                    inner.meta.distance,
                    inner.meta.segment_slots,
                    inner.meta.slot_capacity,
                )
            };
            let data = self.data_arc();
            let mut qguard = data.quant.write();
            if qguard.is_none() {
                *qguard = Some(QuantStore::create(
                    data.dir(),
                    dim,
                    distance,
                    &config,
                    segment_slots,
                    slot_capacity,
                )?);
            } else if qguard.as_ref().is_some_and(|q| q.config() != &config) {
                // Config type changed: recreate files.
                *qguard = None;
                let _ = std::fs::remove_file(data.dir().join("quant.bin"));
                let _ = std::fs::remove_file(data.dir().join("quant_meta.bin"));
                *qguard = Some(QuantStore::create(
                    data.dir(),
                    dim,
                    distance,
                    &config,
                    segment_slots,
                    slot_capacity,
                )?);
            }
            // Hold the quant guard briefly to ensure files are durable before
            // meta claims them; QuantStore::create already fsyncs.
            drop(qguard);
            Some(config.clone())
        };
        let mut inner = self.inner.write();
        inner.meta.quantization_config = new_quant;
        inner.meta.save(&self.data_dir())?;
        // Route the marker through the commit queue so it carries a freshly
        // allocated LSN in queue order: reusing `last_applied_txn` here could
        // duplicate a concurrent transaction's LSN and break segment-name
        // continuity. Replay for `Quantize` is a no-op because quant files
        // are derived and rebuildable.
        // Best-effort: WAL failure after meta save is still recoverable
        // (open discards corrupt quant files and falls back to exact).
        drop(inner);
        let _ = self.apply_ops(&[WalRecord::Quantize]);
        Ok(())
    }
}
