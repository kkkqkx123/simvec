//! Logical segment view of dense serving files.
//!
//! `vectors.bin` is already mapped segment by segment. This module publishes
//! the boundary between completed segments and the one segment still being
//! appended to, so ANN builds and searches share one definition of what is
//! frozen. The manifest is derived from `meta.bin`; a stale or missing copy
//! is rewritten instead of being treated as authoritative.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::snapshot;
use crate::error::Result;
mod id_tracker;

pub(in crate::storage) use id_tracker::{
    publish_id_trackers, read_id_trackers, read_one_tracker, write_id_tracker,
    write_trackers_from_points, ColdIdTracker, TrackerPoint,
};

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

/// How many consecutive storage segments share one HNSW graph.
///
/// Query fan-out is per graph, not per segment: every published graph is
/// probed with the full `ef`, so one graph per segment costs `segments x
/// ef` distance evaluations per query. Grouping keeps the per-graph build
/// bounded (one group rebuilds at most this many segments) while cutting
/// the fan-out by the same factor. A single collection-wide graph would
/// minimize fan-out but concentrate every incremental build into one
/// ever-growing graph; groups keep each rebuild cheap.
pub(crate) const HNSW_GROUP_SEGMENTS: u32 = 8;

/// Slots covered by one HNSW group: [`HNSW_GROUP_SEGMENTS`] storage
/// segments. The last group of a generation may be shorter.
pub(crate) fn hnsw_group_slots(segment_slots: u32) -> u64 {
    HNSW_GROUP_SEGMENTS as u64 * segment_slots.max(1) as u64
}

/// Frame start of the HNSW group containing `slot`: the slot aligned down
/// to a multiple of the group width.
pub(crate) fn hnsw_group_start(slot: u64, segment_slots: u32) -> u32 {
    let width = hnsw_group_slots(segment_slots);
    ((slot / width) * width).min(u32::MAX as u64) as u32
}

/// Partition the complete prefix `[0, boundary)` into HNSW group extents.
/// Frames are stable across growth: sealing more segments appends groups
/// without moving the old ones. The last group may be shorter than a full
/// frame; the appendable tail is never part of a group.
pub(crate) fn hnsw_group_ranges(boundary: u32, segment_slots: u32) -> Vec<(u32, u32)> {
    let width = hnsw_group_slots(segment_slots);
    let mut ranges = Vec::new();
    let mut start = 0u64;
    while start < boundary as u64 {
        let end = (start + width).min(boundary as u64);
        ranges.push((start as u32, end as u32));
        start = end;
    }
    ranges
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
///
/// HNSW graphs group complete segments: [`hnsw_group_start`] aligns a slot
/// down to its group frame and [`hnsw_group_ranges`] partitions the complete
/// prefix into group extents. Frames are stable — a segment always belongs
/// to the same group — so sealing more segments never moves an old group.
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

/// Starts of the physical segments that exist in a generation, ascending.
///
/// The directory listing *is* the existence table of a generation: a dense
/// generation has every `start = index * segment_slots`, a sparse one (after
/// C-B incremental compaction) is an arbitrary subset of those starts. Every
/// per-segment store (vectors, keys, payloads, tombstones, trackers) opens
/// exactly the segments named here and treats the rest as absent.
pub(crate) fn segment_starts(generation: &Path) -> Vec<u32> {
    let mut starts: Vec<u32> = segment_dirs(generation)
        .into_iter()
        .filter_map(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .and_then(|name| name.parse::<u32>().ok())
        })
        .collect();
    starts.sort_unstable();
    starts.dedup();
    starts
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

/// Derive per-segment live/tombstone counts by scanning the tombstone table.
///
/// The caller passes the generation's existing segment starts (`starts`, from
/// [`segment_starts`]) and a slot predicate so this module stays decoupled
/// from the tombstone representation; production passes the live tombstone
/// bits. `watermarks(index)` returns `(applied_lsn, persisted_lsn)` for the
/// segment (`index = start / segment_slots`), because a flush advances each
/// segment independently — stamping every entry with one global number would
/// claim durability a lagging segment does not have.
///
/// Entries are emitted for existing segments only. An absent segment start
/// (sparse-layout hole) has no directory, no live row and no files: listing it
/// would make a garbage-ratio planner chase a segment that does not exist.
/// Garbage held by an existing segment is measured inside `[start, end)`, so
/// the hole ranges never dilute a real segment's ratio.
pub(crate) fn derive_entries(
    next_slot: u64,
    segment_slots: u32,
    starts: &[u32],
    mut is_tombstoned: impl FnMut(usize) -> bool,
    watermarks: impl Fn(usize) -> (u64, u64),
) -> Vec<SegmentEntry> {
    if segment_slots == 0 || next_slot == 0 {
        return Vec::new();
    }
    let mut entries = Vec::with_capacity(starts.len());
    for &start in starts {
        if u64::from(start) >= next_slot {
            continue;
        }
        let end = (u64::from(start) + segment_slots as u64).min(next_slot) as u32;
        let mut live = 0u64;
        let mut tomb = 0u64;
        for slot in start..end {
            if is_tombstoned(slot as usize) {
                tomb += 1;
            } else {
                live += 1;
            }
        }
        let (applied_lsn, persisted_lsn) = watermarks(start as usize / segment_slots as usize);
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
pub(crate) fn select_for_compaction(
    entries: &[SegmentEntry],
    threshold: f64,
    min_vectors: Option<u64>,
) -> Vec<u32> {
    if entries.is_empty() {
        return Vec::new();
    }
    let appendable = entries.last().map(|e| e.start).unwrap_or(0);
    entries
        .iter()
        .filter(|e| e.start != appendable || entries.len() == 1)
        .filter(|e| e.garbage_ratio() >= threshold && e.tombstone_count > 0)
        .filter(|e| min_vectors.is_none_or(|m| e.live_count + e.tombstone_count >= m))
        .map(|e| e.start)
        .collect()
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

#[cfg(test)]
mod tests;
