use crate::error::Result;
use crate::types::{IvfConfig, PointId};

use super::filter_bitmap::FilterBitmap;
use super::id_map::IdMap;
use super::meta::Meta;
use super::payload_index::PayloadIndexManager;
use super::segments;

/// In-memory mutable state, guarded by the store's `RwLock`.
pub(crate) struct StoreInner {
    pub(super) meta: Meta,
    /// Live id directory of the appendable tail and recently touched ids.
    /// Frozen segments serve their ids from [`segments::ColdIdTracker`]
    /// views below instead of resident hash entries; every lookup consults
    /// the hot map first so a rewritten id is never shadowed by its retired
    /// frozen entry.
    pub(super) reverse: IdMap,
    /// Frozen-segment id directories, sorted by segment start. Built from
    /// the per-segment trackers at open, extended at every checkpoint
    /// publish for newly frozen segments, and rebuilt by compaction.
    /// Overwrites and deletes retire entries in place; the views stay
    /// consistent without a rebuild because frozen segments never take
    /// point writes.
    pub(super) cold: Vec<segments::ColdIdTracker>,
    /// Ids reserved by the commit queue's reserve step for transactions that
    /// are not applied yet, with the number of outstanding reservations.
    /// Slot numbers are assigned at apply time in log order, so live and
    /// replay derive identical numbers by construction. An id stays here from
    /// reserve until the applier publishes it, letting a concurrent
    /// transaction upserting the same id share the forthcoming slot instead
    /// of counting a second one.
    ///
    /// The count matters because a queued ticket can still be cancelled
    /// before the worker takes it: every reserve increments, the publish
    /// drops the whole entry (the id is known from then on), and a cancelled
    /// or rolled-back batch decrements once per upsert. A plain presence set
    /// would lose the reservation of a later ticket sharing the id the moment
    /// an earlier one is cancelled, and `max_points` admission would then
    /// admit one point too many.
    pub(super) reserved: IdMap<u32>,
    /// Next log sequence number to hand out. Initialized above the water mark
    /// replayed at open, so a replayed record can never collide with a new
    /// one.
    pub(super) next_lsn: u64,
    /// IVF configuration for `Ivf` collections. Mirrors the persisted
    /// `meta.index`; the engine may still override it at runtime via
    /// [`CollectionStore::set_ivf_config`].
    pub(super) ivf_config: Option<IvfConfig>,
    /// Last measured drift ratio, exposed via `CollectionInfo`.
    pub(super) last_drift_ratio: Option<f64>,
    /// Last applied lsn for every known id, including deleted ids. A
    /// replayed record older than its id's water mark is dropped instead of
    /// overwriting newer state with a resurrected WAL segment.
    pub(super) versions: IdMap<u64>,
    /// Slot-indexed pre-filter bitmap for equality payload conditions.
    pub(super) filter_bitmap: FilterBitmap,
    /// Declared per-field payload indexes (MapIndex / NumericIndex).
    pub(super) payload_indexes: PayloadIndexManager,
    /// Highest applied LSN per dense segment index. Advanced on every
    /// applied batch for the segments its slots touch; drives the flush
    /// water mark without a global stop-the-world pass.
    pub(super) segment_applied: Vec<u64>,
    /// Highest durable LSN per dense segment index. Advanced by checkpoint
    /// once the segment files covering it are synced; the WAL ack is the
    /// minimum over all segments, clamped by live pins.
    pub(super) segment_persisted: Vec<u64>,
    /// Scan hint for reclaiming dead slots of the appendable tail. Not
    /// persisted: it is derived state, rebuilt identically by WAL replay, and
    /// reset at every durable boundary (open, checkpoint, compaction) so live
    /// and replay never diverge on a slot number.
    pub(super) free_cursor: u32,
    /// True while [`CollectionStore::replay_wal`] runs. Replay rebuilds the
    /// state the log already produced, so an upsert of a known id writes back
    /// into its own slot instead of appending a new one.
    pub(super) replaying: bool,
    /// Fresh slots admitted but not yet applied (or definitively settled).
    /// Dense `apply_txn` adds the batch's upsert count here and clears it
    /// after the queued ticket settles. Per-collection byte quota admission
    /// projects over `next_slot + inflight_fresh + fresh` so concurrent
    /// writers cannot each pass against the same applied state and jointly
    /// overshoot `max_bytes` (the engine ledger already reserves per-batch
    /// deltas on its own).
    pub(super) inflight_fresh: u64,
    /// Upsert/set-payload bytes admitted but not yet applied; same purpose as
    /// [`Self::inflight_fresh`] for the payload projection term.
    pub(super) inflight_payload_bytes: u64,
}

impl StoreInner {
    /// Ensure per-segment water marks cover `segment_count` segments.
    pub(super) fn ensure_segment_len(&mut self, segment_count: usize) {
        if self.segment_applied.len() < segment_count {
            self.segment_applied.resize(segment_count, 0);
        }
        if self.segment_persisted.len() < segment_count {
            self.segment_persisted.resize(segment_count, 0);
        }
    }

    /// Live slot for `id`: hot tail map first, then frozen cold views. The
    /// hot map always wins so a rewritten id is never shadowed by its
    /// retired frozen entry.
    pub(super) fn lookup_slot(&self, id: &PointId) -> Option<u32> {
        if let Some(slot) = self.reverse.get(id) {
            return Some(slot);
        }
        self.cold.iter().find_map(|c| c.find_id(id))
    }

    /// Highest water mark for `id`, including retired frozen entries.
    pub(super) fn lookup_version(&self, id: &PointId) -> Option<u64> {
        if let Some(version) = self.versions.get_value(id) {
            return Some(version);
        }
        self.cold.iter().find_map(|c| c.version_id(id))
    }

    /// Largest numeric id held by any frozen segment, including retired
    /// entries. A greater numeric id can skip every cold scan: it is
    /// provably absent from all frozen views, and the hot maps decide alone.
    pub(super) fn frozen_numeric_max(&self) -> Option<u64> {
        self.cold.iter().filter_map(|c| c.max_numeric()).max()
    }

    /// Whether `id` is known live in either directory side.
    pub(super) fn contains_id(&self, id: &PointId) -> bool {
        self.reverse.contains_key(id) || self.cold.iter().any(|c| c.find_id(id).is_some())
    }

    /// Remove a live id, retiring its frozen entry when it lives in a cold
    /// segment. Returns the freed slot, if the id was live.
    pub(super) fn remove_id(&mut self, id: &PointId) -> Option<u32> {
        if let Some(slot) = self.reverse.remove(id) {
            return Some(slot);
        }
        self.cold.iter().find_map(|c| c.mark_free(id))
    }

    /// Directory snapshot for compaction planning: hot entries plus cold
    /// views, with hot shadowing stale cold entries that a flush race left
    /// behind (they converge at the next checkpoint refresh).
    pub(super) fn directory_snapshot(&self) -> Vec<segments::TrackerPoint> {
        let mut hot_ids = std::collections::HashSet::new();
        let mut out = Vec::with_capacity(self.versions.len() + self.cold.len());
        for (id, version) in self.versions.iter() {
            hot_ids.insert(id.clone());
            match self.reverse.get(&id) {
                Some(slot) => out.push((id.to_string(), slot, version, 0, false)),
                None => out.push((id.to_string(), 0, 0, version, true)),
            }
        }
        for cold in &self.cold {
            for entry in cold.dir_entries() {
                if hot_ids.contains(&entry.id) {
                    continue;
                }
                out.push((
                    entry.id.to_string(),
                    entry.offset + cold.start,
                    entry.point_lsn,
                    entry.delete_lsn,
                    entry.free,
                ));
            }
        }
        out
    }

    /// Live slots held by the cold views, for open-time filter/index
    /// registration without re-reading payload files.
    pub(super) fn cold_live_slots(&self) -> Vec<u32> {
        self.cold.iter().flat_map(|c| c.live_slots()).collect()
    }

    /// Live ids across both directory sides. Used by replay to reconcile
    /// `meta.live_count` instead of trusting it.
    pub(super) fn live_id_count(&self) -> u64 {
        self.reverse.len() as u64 + self.cold.iter().map(|c| c.live_len() as u64).sum::<u64>()
    }

    /// Extend the cold views from the published per-segment trackers for
    /// every frozen segment that has none yet, draining hot entries whose
    /// tracker entry agrees (same live slot). Hot entries a flush race
    /// left newer than their tracker stay hot and shadow the stale cold
    /// entry until the next refresh converges them.
    ///
    /// Runs at open (before WAL replay), at checkpoint publish and after
    /// compaction commit. Frozen slots are never written by live traffic,
    /// so a drained entry cannot go stale behind the view.
    pub(super) fn refresh_cold_views(
        &mut self,
        dir: &std::path::Path,
        generation: u64,
    ) -> Result<()> {
        let segment_slots = self.meta.segment_slots;
        if segment_slots == 0 {
            return Ok(());
        }
        let frozen_end = segments::immutable_end(self.meta.next_slot, segment_slots);
        let mut start = 0u32;
        while (start as u64) < frozen_end as u64 {
            if !self.cold.iter().any(|c| c.start == start) {
                if let Some(entries) = segments::read_one_tracker(dir, generation, start)? {
                    for entry in &entries {
                        if entry.free {
                            continue;
                        }
                        let id = PointId::from(entry.id.as_str());
                        if self.reverse.get(&id) == Some(start + entry.offset) {
                            self.reverse.remove(&id);
                            self.versions.remove_value(&id);
                        }
                    }
                    let view = segments::ColdIdTracker::build(start, entries);
                    // An empty tracker carries no ids; skip the view so the
                    // cold list only names segments with directory content.
                    if view.is_empty() {
                        continue;
                    }
                    let position = self
                        .cold
                        .iter()
                        .position(|c| c.start > start)
                        .unwrap_or(self.cold.len());
                    self.cold.insert(position, view);
                }
            }
            start += segment_slots;
        }
        Ok(())
    }

    /// Minimum durable LSN over all tracked segments, or the generation
    /// water mark when no segment has been tracked yet.
    pub(super) fn min_persisted(&self, fallback: u64) -> u64 {
        if self.segment_persisted.is_empty() {
            return fallback;
        }
        self.segment_persisted
            .iter()
            .copied()
            .min()
            .unwrap_or(fallback)
    }
}
