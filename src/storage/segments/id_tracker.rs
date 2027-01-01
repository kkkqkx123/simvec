//! Per-segment id directory: the authoritative id -> slot mapping plus
//! per-id water marks, and the read-only sorted views built from it.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};

use super::{segment_dir, segment_path};
use crate::error::{Result, VectorSearchError};
use crate::storage::snapshot;
use crate::storage::{DataFiles, IdMap, StoreInner};
use crate::types::PointId;

/// One external id's authoritative placement inside a segment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct IdTrackerEntry {
    pub id: String,
    pub offset: u32,
    pub point_lsn: u64,
    pub delete_lsn: u64,
    pub free: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct IdTracker {
    generation: u64,
    /// Applied frontier this tracker describes.
    ///
    /// A published tracker is only visible after every byte it names is
    /// durable, so `lsn` doubles as the "trust ceiling" for the per-id water
    /// marks below: a point newer than `lsn` cannot be assumed durable, and
    /// [`read_id_trackers`] caps its version so WAL replay re-applies it.
    lsn: u64,
    entries: Vec<IdTrackerEntry>,
}

/// Persist one segment's id tracker after its data files are durable.
///
/// `generation` is the id of the generation the tracker belongs to; binding it
/// (rather than a slot water mark) lets open reject a tracker that was left
/// behind by an aborted staging attempt. `lsn` is the segment's applied
/// frontier at the moment the tracker was built; because the publish rename
/// only happens with the queue gate closed, every entry it names is at or
/// below that frontier and already durable.
///
/// The file is written to [`ID_TRACKER_STAGED_FILE`], never over the published
/// one: checkpoints flush outside the queue gate, where writers may still
/// append to this segment. Rather than waiting for those writers and flushing
/// again, every entry newer than `lsn` is published as *unknown* (free, zero
/// water marks) — replay then re-derives it from the log, and the checkpoint
/// publishes a generation frontier that stops below it. That is what makes
/// "visible tracker ⇒ the bytes it names are durable" an invariant of the file
/// itself instead of a property of the lock the publisher happens to hold.
pub(in crate::storage) fn write_id_tracker(
    data: &DataFiles,
    start: u32,
    end: u32,
    inner: &StoreInner,
    generation: u64,
    lsn: u64,
) -> Result<()> {
    let keys = data.keys.snapshot();
    let tombstones = data.tombstones.load();
    let mut entries = Vec::new();
    for offset in 0..(end - start) {
        let slot = start + offset;
        let Ok(Some(id_text)) = crate::storage::keys::Keys::read_key(&keys, slot as usize) else {
            continue;
        };
        let id = PointId::from(id_text.as_str());
        // Frozen ids resolve from the cold views through the same combined
        // lookup the read path uses, so a staged tracker never loses them.
        let live = inner.lookup_slot(&id) == Some(slot);
        let deleted = tombstones.bit(slot as usize);
        let version = inner.lookup_version(&id).unwrap_or(0);
        // A tracker may only name state at or below its own frontier: `lsn`
        // was captured before this segment's fsync, so a write that landed
        // while the fsync ran is newer than any byte this file can vouch for.
        // Such an id is published as *unknown* — free, with no water mark —
        // so replay re-derives it from the log instead of trusting a mapping
        // whose bytes may still be in the page cache.
        if version > lsn {
            entries.push(IdTrackerEntry {
                id: id_text,
                offset,
                point_lsn: 0,
                delete_lsn: 0,
                free: true,
            });
            continue;
        }
        entries.push(IdTrackerEntry {
            id: id_text,
            offset,
            point_lsn: if live { version } else { 0 },
            delete_lsn: if deleted { version } else { 0 },
            free: !live || deleted,
        });
    }
    snapshot::write_staged(
        &segment_dir(data.dir(), start).join(ID_TRACKER_STAGED_FILE),
        &IdTracker {
            generation,
            lsn,
            entries,
        },
    )
}

/// File name of a segment's authoritative id directory.
pub(crate) const ID_TRACKER_FILE: &str = "id_tracker.bin";

/// Read one segment's tracker entries. Missing files report `None` (the
/// segment never checkpointed); a present file with a bad envelope, a
/// foreign generation or a version mismatch is `CorruptData`, exactly like
/// the whole-generation reader. Used by the cold-view refresh, which only
/// needs the frozen segments instead of rebuilding the whole directory.
pub(crate) fn read_one_tracker(
    dir: &Path,
    generation: u64,
    start: u32,
) -> Result<Option<Vec<IdTrackerEntry>>> {
    let path = segment_path(dir, start).join(ID_TRACKER_FILE);
    if !path.exists() {
        return Ok(None);
    }
    let tracker = snapshot::read::<IdTracker>(&path)?.ok_or_else(|| {
        VectorSearchError::CorruptData(format!("id tracker in segment {start} failed its checksum"))
    })?;
    if tracker.generation != generation {
        return Err(VectorSearchError::CorruptData(format!(
            "id tracker in segment {start} belongs to generation {}, expected {generation}",
            tracker.generation
        )));
    }
    Ok(Some(tracker.entries))
}

/// File name of a tracker waiting for its publish rename.
pub(crate) const ID_TRACKER_STAGED_FILE: &str = "id_tracker.staged";

/// Publish the staged trackers of a checkpoint.
///
/// Runs inside the queue gate after the re-flush: every staged tracker now
/// describes exactly the bytes on disk, so renaming them visible is safe. A
/// partially published set is still consistent — each segment's tracker is
/// self-contained, and the ACK is the minimum over segments.
pub(crate) fn publish_id_trackers(dir: &Path, segment_slots: u32, count: usize) -> Result<()> {
    if segment_slots == 0 {
        return Ok(());
    }
    for index in 0..count {
        let seg_dir = segment_path(dir, index as u32 * segment_slots);
        let staged = seg_dir.join(ID_TRACKER_STAGED_FILE);
        if !staged.exists() {
            continue;
        }
        std::fs::rename(&staged, seg_dir.join(ID_TRACKER_FILE))?;
        std::fs::File::open(&seg_dir)?.sync_all()?;
    }
    Ok(())
}

/// One point's directory entry handed to a tracker writer (id, global slot,
/// point lsn, delete lsn, free).
pub(crate) type TrackerPoint = (String, u32, u64, u64, bool);

/// Write id trackers for a freshly built generation from an explicit list of
/// points, grouped by their segment. Used by compaction, which knows the final
/// slot of every live point but has no live `StoreInner` to read from.
///
/// The whole staging directory is unpublished, so these trackers are written
/// directly rather than staged.
/// `retired_start` is the segment that carries free (deleted) entry records.
/// They have no slot of their own; in a sparse generation start 0 may be a
/// hole, so they are parked on the lowest existing segment (`new_starts[0]`)
/// rather than materialising a directory for absent slot address space.
pub(crate) fn write_trackers_from_points(
    dir: &Path,
    generation: u64,
    lsn: u64,
    segment_slots: u32,
    points: &[TrackerPoint],
    retired_start: u32,
) -> Result<()> {
    if segment_slots == 0 {
        return Ok(());
    }
    let mut grouped: BTreeMap<u32, Vec<IdTrackerEntry>> = BTreeMap::new();
    for (id, slot, point_lsn, delete_lsn, free) in points {
        let start = if *free && *slot == 0 {
            retired_start
        } else {
            (*slot / segment_slots) * segment_slots
        };
        grouped.entry(start).or_default().push(IdTrackerEntry {
            id: id.clone(),
            offset: slot.saturating_sub(start),
            point_lsn: *point_lsn,
            delete_lsn: *delete_lsn,
            free: *free,
        });
    }
    for (start, entries) in grouped {
        snapshot::write(
            &segment_dir(dir, start).join(ID_TRACKER_FILE),
            &IdTracker {
                generation,
                lsn,
                entries,
            },
        )?;
    }
    Ok(())
}

/// Reconstruct the id->slot directory and per-id water marks from the
/// per-segment id trackers.
///
/// Trackers are the authoritative directory of a published generation, replacing
/// the old whole-generation snapshot. Every physical segment must carry one:
/// a missing or mismatched tracker is `CorruptData` because the id directory
/// cannot be safely reconstructed from slot files alone (tombstoned slots keep
/// their key, so a scan cannot tell which id currently owns a live slot).
/// Returns `None` only for a brand-new generation that has never checkpointed
/// (no segment tracker exists yet); the caller then rebuilds from WAL replay.
pub(crate) fn read_id_trackers(
    dir: &Path,
    generation: u64,
    segment_slots: u32,
    slot_capacity: u64,
) -> Result<Option<(IdMap, IdMap<u64>)>> {
    if segment_slots == 0 {
        return Ok(None);
    }
    let count = slot_capacity.div_ceil(segment_slots as u64) as usize;
    let mut reverse = IdMap::with_capacity(slot_capacity as usize);
    let mut versions = IdMap::<u64>::default();
    let mut found = false;
    for index in 0..count {
        let start = index as u32 * segment_slots;
        let path = segment_path(dir, start).join(ID_TRACKER_FILE);
        if !path.exists() {
            // A segment that never received a checkpoint has no tracker;
            // its slots are rebuilt from the WAL.
            continue;
        }
        // The file exists but failed the CRC/format envelope: a committed
        // id directory is not reconstructable from slot files, so this is
        // corruption, not a silent fallback to WAL replay.
        let tracker = snapshot::read::<IdTracker>(&path)?.ok_or_else(|| {
            VectorSearchError::CorruptData(format!(
                "id tracker in segment {start} failed its checksum"
            ))
        })?;
        if tracker.generation != generation {
            return Err(VectorSearchError::CorruptData(format!(
                "id tracker in segment {start} belongs to generation {}, expected {generation}",
                tracker.generation
            )));
        }
        found = true;
        for entry in tracker.entries {
            let id = PointId::from(entry.id.as_str());
            // Cap the point water mark at the tracker's own frontier: a point
            // newer than that is not guaranteed durable, so replay must be
            // allowed to re-apply it instead of skipping it as stale.
            let point_lsn = entry.point_lsn.min(tracker.lsn);
            let version = point_lsn.max(entry.delete_lsn);
            versions.insert_value(&id, version);
            if entry.free {
                continue;
            }
            reverse.insert(&id, start + entry.offset);
        }
    }
    Ok(if found {
        Some((reverse, versions))
    } else {
        None
    })
}

/// One frozen tracker's read-only view: its entries sorted by id for
/// binary search, without a hash table.
///
/// Frozen segments never take point writes (an upsert allocates a new slot
/// and tombstones the old one), so their directory can live in sorted
/// order and answer lookups with a binary search instead of a resident
/// hash entry per id. The appendable tail keeps the existing hash map;
/// numeric and uuid ids stay in separate sorted tables so numeric reads
/// never allocate, mirroring the hot [`IdMap`] split. Tombstone flags use
/// atomics so overwrites and deletes can retire a frozen entry through a
/// shared reference, exactly like the hot map's interior mutability.
/// Live slot data of one frozen id. `free` flips exactly once (live to
/// retired) through [`ColdIdTracker::mark_free`]; no path ever un-frees.
#[derive(Debug)]
pub(crate) struct ColdSlot {
    pub offset: u32,
    pub point_lsn: u64,
    pub delete_lsn: u64,
    pub free: AtomicBool,
}

impl Clone for ColdSlot {
    fn clone(&self) -> Self {
        Self {
            offset: self.offset,
            point_lsn: self.point_lsn,
            delete_lsn: self.delete_lsn,
            free: AtomicBool::new(self.free.load(Ordering::Relaxed)),
        }
    }
}

/// Directory entry handed to compaction planning: id plus slot, water marks
/// and liveness, with retired entries kept for their delete water marks.
#[derive(Debug, Clone)]
pub(crate) struct ColdDirEntry {
    pub id: PointId,
    pub offset: u32,
    pub point_lsn: u64,
    pub delete_lsn: u64,
    pub free: bool,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct ColdIdTracker {
    pub start: u32,
    numeric: Vec<(u64, ColdSlot)>,
    uuid: Vec<(String, ColdSlot)>,
}

impl ColdIdTracker {
    /// Build the sorted view from one segment's tracker entries. Tombstoned
    /// entries are kept with their water marks so replay and version checks
    /// observe the same versions as the hash-backed path. Ids normalize
    /// exactly like [`PointId::from`], so `"42"` and `42` land in the same
    /// numeric table the hot [`IdMap`] would have used.
    pub(crate) fn build(start: u32, entries: Vec<IdTrackerEntry>) -> Self {
        let mut numeric = Vec::new();
        let mut uuid = Vec::new();
        for e in entries {
            let slot = ColdSlot {
                offset: e.offset,
                point_lsn: e.point_lsn,
                delete_lsn: e.delete_lsn,
                free: AtomicBool::new(e.free),
            };
            match e.id.parse::<u64>() {
                Ok(n) => numeric.push((n, slot)),
                Err(_) => uuid.push((e.id, slot)),
            }
        }
        numeric.sort_by_key(|(n, _)| *n);
        uuid.sort_by(|(a, _), (b, _)| a.cmp(b));
        Self {
            start,
            numeric,
            uuid,
        }
    }

    fn slot_of(entry: &ColdSlot, start: u32) -> Option<u32> {
        if entry.free.load(Ordering::Relaxed) {
            None
        } else {
            Some(start + entry.offset)
        }
    }

    /// Largest numeric id held by this frozen segment, including retired
    /// entries, so a greater numeric id is provably absent from it.
    pub(crate) fn max_numeric(&self) -> Option<u64> {
        self.numeric.last().map(|&(n, _)| n)
    }

    /// Live slot for `id`, or `None` when the id is unknown or retired.
    /// Numeric lookups never allocate, mirroring the hot map.
    pub(crate) fn find_id(&self, id: &PointId) -> Option<u32> {
        match id {
            PointId::Num(n) => self
                .numeric
                .binary_search_by_key(n, |&(k, _)| k)
                .ok()
                .and_then(|i| Self::slot_of(&self.numeric[i].1, self.start)),
            PointId::Uuid(u) => self
                .uuid
                .binary_search_by(|(key, _)| key.as_str().cmp(u.as_str()))
                .ok()
                .and_then(|i| Self::slot_of(&self.uuid[i].1, self.start)),
        }
    }

    /// Live slot for text ids (WAL records and snapshots carry them as
    /// strings). Normalizes exactly like [`PointId::from`].
    #[cfg(test)]
    pub(crate) fn find(&self, id: &str) -> Option<u32> {
        self.find_id(&PointId::from(id))
    }

    /// Highest water mark recorded for `id`, including retired entries.
    pub(crate) fn version_id(&self, id: &PointId) -> Option<u64> {
        let entry = match id {
            PointId::Num(n) => self
                .numeric
                .binary_search_by_key(n, |&(k, _)| k)
                .ok()
                .map(|i| &self.numeric[i].1),
            PointId::Uuid(u) => self
                .uuid
                .binary_search_by(|(key, _)| key.as_str().cmp(u.as_str()))
                .ok()
                .map(|i| &self.uuid[i].1),
        }?;
        Some(entry.point_lsn.max(entry.delete_lsn))
    }

    /// Retire a frozen entry (overwrite or delete of a frozen id). Returns
    /// the retired slot when the entry was live; already-retired or unknown
    /// ids report `None` so the caller never tombstones twice.
    pub(crate) fn mark_free(&self, id: &PointId) -> Option<u32> {
        let (offset, free) = match id {
            PointId::Num(n) => self
                .numeric
                .binary_search_by_key(n, |&(k, _)| k)
                .ok()
                .map(|i| (self.numeric[i].1.offset, &self.numeric[i].1.free))?,
            PointId::Uuid(u) => self
                .uuid
                .binary_search_by(|(key, _)| key.as_str().cmp(u.as_str()))
                .ok()
                .map(|i| (self.uuid[i].1.offset, &self.uuid[i].1.free))?,
        };
        free.compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed)
            .ok()
            .map(|_| self.start + offset)
    }

    /// Every live entry as compaction directory input, with retired entries
    /// kept for their delete water marks.
    pub(crate) fn dir_entries(&self) -> Vec<ColdDirEntry> {
        let mut out = Vec::with_capacity(self.numeric.len() + self.uuid.len());
        for (n, slot) in &self.numeric {
            out.push(ColdDirEntry {
                id: PointId::Num(*n),
                offset: slot.offset,
                point_lsn: slot.point_lsn,
                delete_lsn: slot.delete_lsn,
                free: slot.free.load(Ordering::Relaxed),
            });
        }
        for (id, slot) in &self.uuid {
            out.push(ColdDirEntry {
                id: PointId::Uuid(id.clone()),
                offset: slot.offset,
                point_lsn: slot.point_lsn,
                delete_lsn: slot.delete_lsn,
                free: slot.free.load(Ordering::Relaxed),
            });
        }
        out
    }

    /// Global slots of the live entries, for open-time filter/index
    /// registration without re-reading the payload files.
    pub(crate) fn live_slots(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for slot in self
            .numeric
            .iter()
            .map(|(_, s)| s)
            .chain(self.uuid.iter().map(|(_, s)| s))
        {
            if !slot.free.load(Ordering::Relaxed) {
                out.push(self.start + slot.offset);
            }
        }
        out
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.numeric.len() + self.uuid.len()
    }

    /// Live entries across both tables.
    pub(crate) fn live_len(&self) -> usize {
        let live = |slot: &ColdSlot| !slot.free.load(Ordering::Relaxed);
        self.numeric.iter().filter(|(_, s)| live(s)).count()
            + self.uuid.iter().filter(|(_, s)| live(s)).count()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.numeric.is_empty() && self.uuid.is_empty()
    }

    /// Heap estimate of the view: one slot header plus the owned uuid bytes
    /// (numeric ids are inline). Used to prove the sorted view is cheaper
    /// than a hash entry per id, and for the dense resident estimate.
    pub(crate) fn memory_bytes(&self) -> usize {
        self.numeric.len() * (size_of::<u64>() + size_of::<ColdSlot>())
            + self
                .uuid
                .iter()
                .map(|(id, _)| id.len() + size_of::<ColdSlot>())
                .sum::<usize>()
    }
}
