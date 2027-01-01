use std::sync::atomic::Ordering as AtomicOrdering;

use rayon::prelude::*;

use crate::error::Result;

use super::super::*;
use super::super::{CollectionStore, WalRecord};

impl CollectionStore {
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
        // Every address of the generation must carry a usable per-segment
        // water mark before `min_persisted` reduces over them. Unbounded
        // growth appends trailing empty segments (`vectors.grow` materialises
        // their directories) and a reopen rebuilds the arrays only up to the
        // allocated frontier, so those cells may be missing or default to 0.
        // The bulk flush's early-return branch resizes them to 0 as well; a 0
        // would pin `min_persisted` — and therefore the generation lsn — to 0
        // while the WAL ack advances, and the next open would reject the
        // collection as corrupt (`WAL ack N is newer than generation lsn 0`).
        // A present segment with no allocated slot holds no bytes, so its
        // mark is the current applied frontier; a sparse hole holds no files
        // at all and stays `u64::MAX` durable so the ACK ignores it.
        if inner.meta.segment_slots > 0 {
            let segment_slots = inner.meta.segment_slots;
            let starts = self.data_arc().vectors.starts();
            let needed = starts
                .iter()
                .map(|&start| start as usize / segment_slots as usize + 1)
                .max()
                .unwrap_or(0);
            inner.ensure_segment_len(needed);
            let next_slot = inner.meta.next_slot;
            let applied_watermark = inner.meta.last_applied_txn;
            for index in 0..needed {
                let start = index as u64 * u64::from(segment_slots);
                if starts.binary_search(&(start as u32)).is_err() {
                    inner.segment_applied[index] = 0;
                    inner.segment_persisted[index] = u64::MAX;
                } else if start >= next_slot {
                    inner.segment_applied[index] =
                        inner.segment_applied[index].max(applied_watermark);
                    inner.segment_persisted[index] =
                        inner.segment_persisted[index].max(applied_watermark);
                }
            }
        }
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
                &self.data_arc().vectors.starts(),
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
        self.reconcile_engine_budget();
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
        // Flush independent physical segments in parallel. Each segment owns
        // disjoint files and only takes short inner read/write locks, so no
        // segment's fsync blocks another's. A failure in any segment is
        // recorded once and aborts the pass; already-durable segments keep
        // their advanced persisted marks.
        //
        // Sparse generations only materialise some of the address space: the
        // work list is the existing segment set, never `0..count` (a hole has
        // no files and no bytes to make durable).
        let starts = self.data_arc().vectors.starts();
        let result: Result<()> = starts
            .into_par_iter()
            .try_for_each(|start| {
                self.flush_segment((start / segment_slots) as usize, segment_slots, slot_capacity)
            });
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
}
