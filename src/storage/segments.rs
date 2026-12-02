//! Logical segment view of dense serving files.
//!
//! `vectors.bin` is already mapped segment by segment. This module publishes
//! the boundary between completed segments and the one segment still being
//! appended to, so ANN builds and searches share one definition of what is
//! frozen. The manifest is derived from `meta.bin`; a stale or missing copy
//! is rewritten instead of being treated as authoritative.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};

use super::snapshot;
use super::{DataFiles, IdMap, StoreInner};
use crate::error::{Result, VectorSearchError};
use crate::types::PointId;

const SEGMENTS_FILE: &str = "segments.json";
const FORMAT_VERSION: u32 = 1;

/// Per-segment persisted accounting. Derived from `meta.bin` plus the
/// tombstone table; the manifest is never authoritative over them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub(crate) struct SegmentEntry {
    /// First slot of the segment.
    pub start: u32,
    /// One past the last slot covered by this entry.
    pub end: u32,
    /// Slot capacity of the segment, independent of how much is used.
    pub capacity: u32,
    /// Live slots in `[start, end)`.
    pub live_count: u64,
    /// Tombstoned slots in `[start, end)`.
    pub tombstone_count: u64,
    /// Highest LSN applied to slots of this segment.
    pub applied_lsn: u64,
    /// Highest LSN known durable for this segment at publish time.
    pub persisted_lsn: u64,
}

impl SegmentEntry {
    /// Fraction of garbage in the segment, for compaction planning.
    pub(crate) fn garbage_ratio(&self) -> f64 {
        let total = self.live_count + self.tombstone_count;
        if total == 0 {
            return 0.0;
        }
        self.tombstone_count as f64 / total as f64
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Manifest {
    version: u32,
    /// Generation this accounting describes. A manifest left behind by another
    /// generation is discarded instead of being trusted.
    generation: u64,
    segment_slots: u32,
    next_slot: u64,
    #[serde(default)]
    segments: Vec<SegmentEntry>,
}

/// Frozen prefix and appendable tail of one published generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SegmentSet {
    pub immutable_end: u32,
    pub appendable_from: u32,
}

/// Slots below this boundary may be indexed; the rest are scanned exactly.
///
/// A collection that has not filled its first segment has no appendable tail:
/// forcing it to exact scan would make every small collection permanently
/// ineligible for ANN. Once at least one full segment exists, only the final
/// partial segment stays appendable.
pub(crate) fn immutable_end(next_slot: u64, segment_slots: u32) -> u32 {
    if segment_slots == 0 || next_slot == 0 {
        return 0;
    }
    let full = (next_slot / segment_slots as u64) * segment_slots as u64;
    if full == 0 {
        next_slot.min(u32::MAX as u64) as u32
    } else {
        full.min(u32::MAX as u64) as u32
    }
}

/// First slot of the segment still being appended to.
///
/// Everything below it belongs to a **complete** segment: the segment filled
/// every slot it covers, so its files are final and may be shared with a later
/// generation byte-for-byte. Unlike [`immutable_end`], a collection that has
/// not filled its first segment counts the whole thing as the tail — it has no
/// complete segment yet, so its dead slots are reclaimable.
pub(crate) fn tail_base(next_slot: u64, segment_slots: u32) -> u32 {
    if segment_slots == 0 {
        return next_slot.min(u32::MAX as u64) as u32;
    }
    let base = (next_slot / segment_slots as u64) * segment_slots as u64;
    base.min(u32::MAX as u64) as u32
}

impl SegmentSet {
    pub(crate) fn new(next_slot: u64, segment_slots: u32) -> Self {
        let end = immutable_end(next_slot, segment_slots);
        Self {
            immutable_end: end,
            appendable_from: end,
        }
    }
}

/// Directory holding one physical segment. Creating it on demand lets a
/// newly appended segment own all of its files without a generation-wide
/// rename.
pub(crate) fn segment_dir(generation: &Path, start: u32) -> PathBuf {
    let dir = segment_path(generation, start);
    if let Err(err) = std::fs::create_dir_all(&dir) {
        tracing::warn!(error = %err, path = %dir.display(), "cannot create segment directory");
    }
    dir
}

/// Path of one physical segment without creating it. Read paths use this so
/// opening a store never mutates the directory it is inspecting.
pub(crate) fn segment_path(generation: &Path, start: u32) -> PathBuf {
    generation.join("segments").join(format!("{start:010}"))
}

/// Every published physical segment directory of a generation.
pub(crate) fn segment_dirs(generation: &Path) -> Vec<PathBuf> {
    let root = generation.join("segments");
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    dirs.sort();
    dirs
}

/// Which segment a slot belongs to.
pub(crate) fn segment_index(slot: u64, segment_slots: u32) -> usize {
    if segment_slots == 0 {
        return 0;
    }
    (slot / segment_slots as u64) as usize
}

/// Slot range covered by one segment index, clipped to `next_slot`.
pub(crate) fn segment_range(index: usize, segment_slots: u32, next_slot: u64) -> (u32, u32) {
    if segment_slots == 0 {
        return (0, next_slot.min(u32::MAX as u64) as u32);
    }
    let start = index as u64 * segment_slots as u64;
    let end = ((index as u64 + 1) * segment_slots as u64).min(next_slot);
    (
        start.min(u32::MAX as u64) as u32,
        end.min(u32::MAX as u64) as u32,
    )
}

/// Derive per-segment live/tombstone counts by scanning the tombstone table.
///
/// The caller passes a slot predicate so this module stays decoupled from the
/// tombstone representation; production passes the live tombstone bits.
/// `watermarks(index)` returns `(applied_lsn, persisted_lsn)` for the segment,
/// because a flush advances each segment independently — stamping every entry
/// with one global number would claim durability a lagging segment does not
/// have.
pub(crate) fn derive_entries(
    next_slot: u64,
    segment_slots: u32,
    mut is_tombstoned: impl FnMut(usize) -> bool,
    watermarks: impl Fn(usize) -> (u64, u64),
) -> Vec<SegmentEntry> {
    if segment_slots == 0 || next_slot == 0 {
        return Vec::new();
    }
    let count = next_slot.div_ceil(segment_slots as u64) as usize;
    let mut entries = Vec::with_capacity(count);
    for index in 0..count {
        let (start, end) = segment_range(index, segment_slots, next_slot);
        let mut live = 0u64;
        let mut tomb = 0u64;
        for slot in start..end {
            if is_tombstoned(slot as usize) {
                tomb += 1;
            } else {
                live += 1;
            }
        }
        let (applied_lsn, persisted_lsn) = watermarks(index);
        entries.push(SegmentEntry {
            start,
            end,
            capacity: segment_slots,
            live_count: live,
            tombstone_count: tomb,
            applied_lsn,
            persisted_lsn,
        });
    }
    entries
}

/// Segments whose garbage ratio meets `threshold`.
///
/// The appendable tail is excluded while a frozen segment exists in front of
/// it: it is still receiving writes, so compacting it would race the write path
/// without reclaiming stable garbage. A collection that has **only** the tail
/// (never filled one segment) is the exception — excluding it would mean a
/// small collection could never reclaim garbage at all, so the tail is
/// eligible when it is the sole entry.
pub(crate) fn select_for_compaction(entries: &[SegmentEntry], threshold: f64) -> Vec<u32> {
    if entries.is_empty() {
        return Vec::new();
    }
    let appendable = entries.last().map(|e| e.start).unwrap_or(0);
    entries
        .iter()
        .filter(|e| e.start != appendable || entries.len() == 1)
        .filter(|e| e.garbage_ratio() >= threshold && e.tombstone_count > 0)
        .map(|e| e.start)
        .collect()
}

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
pub(super) fn write_id_tracker(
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
        let Ok(Some(id_text)) = super::keys::Keys::read_key(&keys, slot as usize) else {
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
pub(crate) fn write_trackers_from_points(
    dir: &Path,
    generation: u64,
    lsn: u64,
    segment_slots: u32,
    points: &[TrackerPoint],
) -> Result<()> {
    if segment_slots == 0 {
        return Ok(());
    }
    let mut grouped: BTreeMap<u32, Vec<IdTrackerEntry>> = BTreeMap::new();
    for (id, slot, point_lsn, delete_lsn, free) in points {
        let start = (*slot / segment_slots) * segment_slots;
        grouped.entry(start).or_default().push(IdTrackerEntry {
            id: id.clone(),
            offset: *slot - start,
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

/// Publish the derived segment manifest for a generation.
pub(crate) fn write(dir: &Path, generation: u64, segment_slots: u32, next_slot: u64) -> Result<()> {
    snapshot::write(
        &dir.join(SEGMENTS_FILE),
        &Manifest {
            version: FORMAT_VERSION,
            generation,
            segment_slots,
            next_slot,
            segments: Vec::new(),
        },
    )
}

/// Publish the manifest together with per-segment accounting.
pub(crate) fn write_with_entries(
    dir: &Path,
    generation: u64,
    segment_slots: u32,
    next_slot: u64,
    entries: &[SegmentEntry],
) -> Result<()> {
    snapshot::write(
        &dir.join(SEGMENTS_FILE),
        &Manifest {
            version: FORMAT_VERSION,
            generation,
            segment_slots,
            next_slot,
            segments: entries.to_vec(),
        },
    )
}

/// Load persisted per-segment accounting, if the manifest carries current data.
///
/// Any disagreement — generation, layout marker, segment width, slot frontier —
/// makes the whole accounting stale, which the caller resolves by falling back
/// to the generation floor.
pub(crate) fn read_entries(
    dir: &Path,
    generation: u64,
    segment_slots: u32,
    next_slot: u64,
) -> Vec<SegmentEntry> {
    let Ok(Some(manifest)) = snapshot::read::<Manifest>(&dir.join(SEGMENTS_FILE)) else {
        return Vec::new();
    };
    if manifest.version != FORMAT_VERSION
        || manifest.generation != generation
        || manifest.segment_slots != segment_slots
        || manifest.next_slot != next_slot
    {
        return Vec::new();
    }
    manifest.segments
}

/// Load the segment manifest, refreshing it when it disagrees with `meta.bin`.
pub(crate) fn read_or_derive(
    dir: &Path,
    generation: u64,
    segment_slots: u32,
    next_slot: u64,
) -> Result<SegmentSet> {
    let valid = snapshot::read::<Manifest>(&dir.join(SEGMENTS_FILE))?.filter(|m| {
        m.version == FORMAT_VERSION
            && m.generation == generation
            && m.segment_slots == segment_slots
    });
    if !valid.is_some_and(|m| m.next_slot == next_slot) {
        write(dir, generation, segment_slots, next_slot)?;
    }
    Ok(SegmentSet::new(next_slot, segment_slots))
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
    /// than a hash entry per id.
    #[cfg(test)]
    pub(crate) fn memory_bytes(&self) -> usize {
        self.numeric.len() * (size_of::<u64>() + size_of::<ColdSlot>())
            + self
                .uuid
                .iter()
                .map(|(id, _)| id.len() + size_of::<ColdSlot>())
                .sum::<usize>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundary_keeps_only_the_partial_tail_appendable() {
        assert_eq!(immutable_end(3, 4), 3);
        assert_eq!(immutable_end(4, 4), 4);
        assert_eq!(immutable_end(5, 4), 4);
        assert_eq!(immutable_end(8, 4), 8);
    }

    #[test]
    fn manifest_reports_a_stale_slot_count() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), 3, 4, 5).unwrap();
        let set = read_or_derive(dir.path(), 3, 4, 8).unwrap();
        assert_eq!(set.immutable_end, 8);
        let stored = snapshot::read::<Manifest>(&dir.path().join(SEGMENTS_FILE))
            .unwrap()
            .unwrap();
        assert_eq!(stored.next_slot, 8);
    }

    #[test]
    fn entries_split_slots_and_report_garbage() {
        let tomb = [false, true, false, false, true, true, false, false];
        let entries = derive_entries(
            8,
            4,
            |s| tomb[s],
            |index| (9 + index as u64, 8 + index as u64),
        );
        assert_eq!(entries.len(), 2);
        assert_eq!((entries[0].start, entries[0].end), (0, 4));
        assert_eq!(entries[0].capacity, 4);
        assert_eq!(entries[0].live_count, 3);
        assert_eq!(entries[0].tombstone_count, 1);
        assert_eq!(entries[0].applied_lsn, 9);
        assert_eq!(entries[0].persisted_lsn, 8);
        assert_eq!((entries[1].start, entries[1].end), (4, 8));
        assert_eq!(entries[1].live_count, 2);
        assert_eq!(entries[1].tombstone_count, 2);
        let picked = select_for_compaction(&entries, 0.20);
        assert_eq!(picked, vec![0]);
    }

    #[test]
    fn the_appendable_tail_is_selected_only_as_the_sole_segment() {
        // A single-segment collection is all tail: it must stay eligible, or
        // a small collection could never reclaim garbage.
        let tomb = [true, true, false, false];
        let single = derive_entries(4, 4, |s| tomb[s], |_| (5, 5));
        assert_eq!(select_for_compaction(&single, 0.10), vec![0]);
        // With a frozen segment in front, only that one is eligible; the tail
        // keeps receiving writes.
        let tomb = [true, true, false, false, true, true, false, false];
        let two = derive_entries(8, 4, |s| tomb[s], |_| (9, 9));
        assert_eq!(select_for_compaction(&two, 0.10), vec![0]);
    }

    #[test]
    fn entries_round_trip_through_the_manifest() {
        let dir = tempfile::tempdir().unwrap();
        let entries = derive_entries(4, 4, |_| false, |_| (7, 6));
        write_with_entries(dir.path(), 3, 4, 4, &entries).unwrap();
        let loaded = read_entries(dir.path(), 3, 4, 4);
        assert_eq!(loaded, entries);
        // A different frontier or generation makes the accounting stale.
        assert!(read_entries(dir.path(), 3, 4, 8).is_empty());
        assert!(read_entries(dir.path(), 4, 4, 4).is_empty());
    }

    #[test]
    fn cold_tracker_matches_hash_lookups() {
        let entries = vec![
            IdTrackerEntry {
                id: "42".to_string(),
                offset: 0,
                point_lsn: 7,
                delete_lsn: 0,
                free: false,
            },
            IdTrackerEntry {
                id: "deleted".to_string(),
                offset: 1,
                point_lsn: 5,
                delete_lsn: 9,
                free: true,
            },
            IdTrackerEntry {
                id: "0193f3c2-0000-4000-8000-000000000000".to_string(),
                offset: 3,
                point_lsn: 11,
                delete_lsn: 0,
                free: false,
            },
        ];
        let cold = ColdIdTracker::build(100, entries);
        assert_eq!(cold.len(), 3);
        assert!(!cold.is_empty());
        let num = PointId::Num(42);
        let gone = PointId::Uuid("deleted".to_string());
        let uuid = PointId::Uuid("0193f3c2-0000-4000-8000-000000000000".to_string());
        let missing = PointId::Uuid("missing".to_string());
        assert_eq!(cold.find("42"), Some(100));
        assert_eq!(cold.find_id(&num), Some(100));
        assert_eq!(cold.find("deleted"), None);
        assert_eq!(cold.find_id(&gone), None);
        assert_eq!(cold.find("0193f3c2-0000-4000-8000-000000000000"), Some(103));
        assert_eq!(cold.find_id(&uuid), Some(103));
        assert_eq!(cold.find("missing"), None);
        assert_eq!(cold.find_id(&missing), None);
        assert_eq!(cold.version_id(&gone), Some(9));
        assert_eq!(cold.version_id(&num), Some(7));
        assert_eq!(cold.version_id(&missing), None);
        // Numeric ids are inline; only uuid ids carry owned bytes.
        let expect: usize = size_of::<u64>()
            + size_of::<ColdSlot>()
            + "deleted".len()
            + size_of::<ColdSlot>()
            + "0193f3c2-0000-4000-8000-000000000000".len()
            + size_of::<ColdSlot>();
        assert_eq!(cold.memory_bytes(), expect);
        // Retiring is one-way and reports the retired slot once.
        assert_eq!(cold.mark_free(&num), Some(100));
        assert_eq!(cold.find_id(&num), None);
        assert_eq!(cold.mark_free(&num), None);
        assert_eq!(cold.mark_free(&missing), None);
        // Delete water marks survive retirement for compaction planning.
        let dir: Vec<ColdDirEntry> = cold.dir_entries();
        assert_eq!(dir.len(), 3);
        assert!(dir.iter().any(|e| e.id == gone && e.free));
        assert_eq!(cold.live_slots(), vec![103]);
    }
}
