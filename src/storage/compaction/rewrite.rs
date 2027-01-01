//! Generation staging helpers: slot planning and file rewriting.

use super::*;
use crate::storage::StoreInner;

/// Build the sparse relocation plan for one compaction attempt.
///
/// Layout model (see `docs/plan/compaction-sparse-layout.md`):
///
/// * The old generation is the set of existing segment starts `starts`
///   (ascending); each covers `[start, min(start + c, next_slot))`.
/// * **Victims** `V` are every segment holding at least one dead slot plus the
///   appendable tail (the highest start — it receives writes, so it can never
///   be shared). A segment with no dead slot that is not the tail is a *clean
///   frozen* segment: it keeps its slot numbering identity and is hard-linked
///   into the new generation (zero bytes written).
/// * Victim live rows are flattened in `(segment, local)` order and repacked
///   into the **highest** `m = ceil(L / c)` victim starts: row `j` lands on
///   `V[k - m + j / c] + (j % c)`. Packing into the topmost victim starts
///   keeps the partially filled segment at the highest start — the new
///   appendable tail — so the new generation never carries a half-empty
///   *frozen* segment (that would be permanent, unreclaimable-looking garbage).
///   The unused victim starts below become holes (absent segments).
/// * New segment set = clean frozen starts ∪ used victim starts: clean
///   segments in the middle of the address space stay exactly where they are,
///   which is what makes the segment set **sparse**.
/// * A hole's slot range is dead in the new tombstone table; there is no dead
///   padding anywhere because the only partial segment is the tail.
pub(super) fn build_plan(
    meta: &Meta,
    dtype: crate::storage::vectors::VectorDtypeMeta,
    tombstones: &TombstoneBits,
    inner: &StoreInner,
    starts: &[u32],
) -> CompactionPlan {
    let c = meta.segment_slots.max(1);
    let next_slot = meta.next_slot;
    let starts: Vec<u32> = starts
        .iter()
        .copied()
        .filter(|&start| u64::from(start) < next_slot)
        .collect();

    struct SegInfo {
        start: u32,
        end: u32,
        live: u64,
        dead: u64,
    }
    let infos: Vec<SegInfo> = starts
        .iter()
        .map(|&start| {
            let end = (u64::from(start) + c as u64).min(next_slot) as u32;
            let mut live = 0u64;
            let mut dead = 0u64;
            for slot in start..end {
                if tombstones.bit(slot as usize) {
                    dead += 1;
                } else {
                    live += 1;
                }
            }
            SegInfo {
                start,
                end,
                live,
                dead,
            }
        })
        .collect();
    let tail = infos.last().map(|info| info.start);
    let is_victim = |info: &SegInfo| info.dead > 0 || Some(info.start) == tail;

    let mut victims: Vec<u32> = Vec::new();
    let mut non_victims: Vec<u32> = Vec::new();
    let mut victim_live: u64 = 0;
    for info in &infos {
        if is_victim(info) {
            victims.push(info.start);
            victim_live += info.live;
        } else {
            non_victims.push(info.start);
        }
    }
    let used_count = (victim_live.div_ceil(c as u64) as usize).min(victims.len());
    let used_victims: &[u32] = &victims[victims.len() - used_count..];

    // New segment set: clean frozen starts plus the victim starts that receive
    // rows. A generation with nothing left to hold stays as one empty segment
    // at start 0 so the write path always has a materialised tail segment.
    let mut new_starts: Vec<u32> = non_victims.clone();
    new_starts.extend_from_slice(used_victims);
    new_starts.sort_unstable();
    new_starts.dedup();
    let synthetic_empty = new_starts.is_empty();
    if synthetic_empty {
        new_starts.push(0);
    }
    let highest = *new_starts.last().expect("new segment set is never empty");
    let (new_capacity, new_next_slot) = if synthetic_empty {
        (c as u64, 0u64)
    } else if used_victims.contains(&highest) {
        // The highest new start is a repacked victim segment: it is the new
        // appendable tail. Its rows end the allocated frontier; the rest of
        // its slot range is unallocated address space, like every legacy tail.
        let rows_last = victim_live - (used_count as u64 - 1) * c as u64;
        (highest as u64 + c as u64, highest as u64 + rows_last)
    } else {
        // Only reachable with zero victim rows: the highest existing start is
        // a clean frozen segment and the frontier is its end.
        (highest as u64 + c as u64, highest as u64 + c as u64)
    };

    let mut map = vec![u32::MAX; next_slot as usize];
    let mut live_slots: Vec<(u32, u32)> = Vec::with_capacity(victim_live as usize);
    // Identity rows of clean frozen segments.
    for info in &infos {
        if is_victim(info) {
            continue;
        }
        for slot in info.start..info.end {
            map[slot as usize] = slot;
            live_slots.push((slot, slot));
        }
    }
    // Packed victim rows: ascending old order -> ascending new address.
    let mut j: u64 = 0;
    for info in &infos {
        if !is_victim(info) {
            continue;
        }
        for slot in info.start..info.end {
            if tombstones.bit(slot as usize) {
                continue;
            }
            let seg = used_victims[(j / c as u64) as usize];
            let new_slot = seg + (j % c as u64) as u32;
            map[slot as usize] = new_slot;
            live_slots.push((slot, new_slot));
            j += 1;
        }
    }
    debug_assert_eq!(j, victim_live);
    live_slots.sort_unstable_by_key(|&(_, new)| new);
    let live_count = live_slots.len() as u64;

    // New tombstone table: every slot below the allocated frontier that no
    // live row landed on is dead. With rows packed into the topmost victim
    // starts that is exactly the hole ranges (absent segments); a generation
    // with no victims and no holes leaves the table empty.
    let mut new_live = vec![false; new_next_slot as usize];
    for &(_, new_slot) in &live_slots {
        new_live[new_slot as usize] = true;
    }
    let new_tombstones = TombstoneBits::from_dead(
        new_capacity as usize,
        new_next_slot as usize,
        |slot| new_live[slot],
    );

    CompactionPlan {
        meta: meta.clone(),
        meta_dtype: dtype,
        dim: meta.vector_size,
        segment_slots: meta.segment_slots,
        next_slot: meta.next_slot,
        tombstone_count: meta.tombstone_count,
        new_capacity,
        new_next_slot,
        new_starts,
        reused_starts: non_victims,
        map,
        live_count,
        live_slots,
        new_tombstones,
        // Hot entries plus cold views, with hot shadowing stale cold
        // entries; retired frozen ids keep their delete water marks.
        points: inner.directory_snapshot(),
    }
}

/// ANN artifacts built into the staged generation.
pub(super) struct StagedIndex {
    pub(super) ivf: Vec<SegmentIvf>,
    pub(super) hnsw: Vec<SegmentHnsw>,
}

/// One entry of a rebuilt directory file: blob for `slot` with `flags`.
pub(crate) struct DirEntry {
    pub slot: u32,
    pub blob: Vec<u8>,
    pub flags: u8,
}

/// Write a complete directory file (header + record array + blob area) to
/// `path`, then fsync.
pub(super) fn write_dir_file(
    path: &Path,
    magic: [u8; 4],
    rec_size: usize,
    rec_capacity: u64,
    entries: &[DirEntry],
) -> Result<()> {
    let blob_len: u64 = entries.iter().map(|e| e.blob.len() as u64).sum();

    let mut file = File::create(path)?;
    let mut header = Vec::with_capacity(HEADER_LEN);
    header.extend_from_slice(&magic);
    header.extend_from_slice(&FILE_VERSION.to_le_bytes());
    // The record stride is part of the file, so a reader never has to agree
    // with the writer's compile-time constant.
    header.extend_from_slice(&(rec_size as u32).to_le_bytes());
    header.extend_from_slice(&0u32.to_le_bytes());
    header.extend_from_slice(&rec_capacity.to_le_bytes());
    header.extend_from_slice(&blob_len.to_le_bytes());
    file.write_all(&header)?;

    let rec_array_len = rec_capacity as usize * rec_size;
    file.write_all(&vec![0u8; rec_array_len])?;

    let mut blob_offset = 0u32;
    for e in entries {
        let rec_start = HEADER_LEN + e.slot as usize * rec_size;
        let mut rec = Vec::with_capacity(rec_size);
        rec.extend_from_slice(&blob_offset.to_le_bytes());
        rec.extend_from_slice(&(e.blob.len() as u32).to_le_bytes());
        if rec_size >= 12 {
            rec.push(e.flags);
            rec.extend_from_slice(&[0u8; 3]);
        }
        rec.truncate(rec_size);
        write_at(&mut file, &rec, rec_start as u64)?;
        if !e.blob.is_empty() {
            let blob_start = HEADER_LEN + rec_array_len + blob_offset as usize;
            write_at(&mut file, &e.blob, blob_start as u64)?;
        }
        blob_offset += e.blob.len() as u32;
    }
    file.sync_all()?;
    Ok(())
}

/// Write one staged segment's `vectors.bin`: full segment width, with the
/// relocated rows placed at their local slot.
///
/// `rows` holds `(local_slot, old_slot)` pairs for the rows that landed in
/// this segment (ascending local slot); everything else in the segment stays
/// zero — dead slots and hole padding are unreadable by construction (their
/// tombstones are set and no live slot addresses them).
pub(super) fn write_vectors_file(
    path: &Path,
    dim: usize,
    segment_slots: u32,
    rows: &[(u32, u32)],
    old_vectors: &[Arc<Mmap>],
    dtype: crate::storage::vectors::VectorDtypeMeta,
) -> Result<()> {
    let stride = dtype.bytes_per_vector(dim);
    let total = segment_slots as usize * stride;
    let mut file = File::create(path)?;
    file.set_len(total as u64)?;
    file.sync_all()?;

    for &(local, old_slot) in rows {
        let bytes = crate::storage::vectors::Vectors::read_slot_bytes(
            old_vectors,
            u64::from(old_slot),
            segment_slots,
            dim,
            dtype,
        )
        .ok_or_else(|| {
            VectorSearchError::CorruptData(format!(
                "slot {old_slot} out of vectors.bin range"
            ))
        })?;
        let dst = local as usize * stride;
        if dst + bytes.len() > total {
            return Err(VectorSearchError::Internal(
                "compaction vector write out of bounds".to_string(),
            ));
        }
        write_at(&mut file, bytes, dst as u64)?;
    }
    file.sync_all()?;
    Ok(())
}

/// Build one HNSW graph per group of completed segments of the staged
/// generation, mirroring the live build grouping so the compacted
/// generation serves the same fan-out shape.
pub(super) fn stage_hnsw_segments(
    store: &CollectionStore,
    dir: &Path,
    meta: &Meta,
    config: &HnswConfig,
    dtype: crate::storage::vectors::VectorDtypeMeta,
) -> Result<Vec<SegmentHnsw>> {
    let boundary = segments::immutable_end(meta.next_slot, meta.segment_slots);
    if boundary == 0 {
        return Ok(Vec::new());
    }
    let vectors = Vectors::open_with_dtype(
        dir,
        meta.vector_size,
        meta.segment_slots,
        meta.slot_capacity,
        dtype,
    )?;
    let snapshot = vectors.snapshot();
    let name = meta.collection.as_str();
    let mut graphs = Vec::new();
    for (start, end) in segments::hnsw_group_ranges(boundary, meta.segment_slots) {
        // Sparse layout: only slots whose segment exists hold a vector. A
        // group frame that straddles holes keeps its frame coordinates (node
        // ids stay `slot - start`) but inserts existing rows only; a frame
        // with no rows at all publishes no graph (exact scan covers nothing).
        let local: Vec<u32> = (start..end)
            .filter(|slot| {
                Vectors::read_slot_bytes(
                    &snapshot,
                    u64::from(*slot),
                    meta.segment_slots,
                    meta.vector_size,
                    dtype,
                )
                .is_some()
            })
            .map(|slot| slot - start)
            .collect();
        if local.is_empty() {
            continue;
        }
        let index = HnswIndex::build(
            &IndexBuildParams::new(
                name,
                meta.vector_size,
                meta.distance,
                &local,
                &snapshot,
                meta.segment_slots,
            )
            .with_dtype(dtype)
            .with_slot_base(start),
            config,
        )?;
        persist::save_hnsw_at(
            &segment_hnsw::group_file_path(dir, start),
            &index.to_persisted(),
        )?;
        let quant = {
            let data = store.data_arc();
            let guard = data.quant.read();
            match guard.as_ref() {
                Some(q) if q.is_ready() => q.write_segment_file(
                    &crate::storage::quant::group_file_path(dir, start),
                    &snapshot,
                    meta.segment_slots,
                    start,
                    end - start,
                    dtype,
                )?,
                _ => false,
            }
        };
        let quant = if quant {
            let data = store.data_arc();
            let guard = data.quant.read();
            guard
                .as_ref()
                .map(|q| {
                    crate::storage::quant::QuantStore::load_segment_file(
                        &crate::storage::quant::group_file_path(dir, start),
                        meta.segment_slots,
                        q.bytes_per_vector(),
                    )
                })
                .transpose()?
                .flatten()
        } else {
            None
        };
        // Serve the staged file from its resident view, matching the live
        // rebuild path; the heap graph above only existed to run the build.
        let Some(frozen) = crate::index::hnsw::FrozenHnsw::open(
            &segment_hnsw::group_file_path(dir, start),
            config,
        )?
        else {
            continue;
        };
        graphs.push(SegmentHnsw::resident(
            start,
            end,
            frozen,
            config.clone(),
            quant,
        ));
    }
    Ok(graphs)
}

#[cfg(unix)]
pub(super) fn write_at(file: &mut File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.write_all_at(buf, offset)
}

#[cfg(not(unix))]
pub(super) fn write_at(file: &mut File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(offset))?;
    file.write_all(buf)
}

/// Recursive size of `dir` in bytes, or 0 when it does not exist.
pub(super) fn dir_len(dir: &Path) -> u64 {
    let mut total = 0u64;
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        total += match std::fs::metadata(&path) {
            Ok(m) if m.is_dir() => dir_len(&path),
            Ok(m) => m.len(),
            Err(_) => 0,
        };
    }
    total
}

/// Bytes available on the volume holding `path`.
#[cfg(unix)]
pub(super) fn available_bytes(path: &Path) -> Option<u64> {
    let c_path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) };
    if rc != 0 {
        return None;
    }
    Some(stat.f_bavail as u64 * stat.f_frsize as u64)
}

#[cfg(not(unix))]
pub(super) fn available_bytes(_path: &Path) -> Option<u64> {
    None
}
