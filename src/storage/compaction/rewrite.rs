//! Generation staging helpers: slot planning and file rewriting.

use super::*;
use crate::storage::StoreInner;

pub(super) fn build_plan(
    meta: &Meta,
    dtype: crate::storage::vectors::VectorDtypeMeta,
    tombstones: &TombstoneBits,
    inner: &StoreInner,
) -> CompactionPlan {
    let (new_capacity, map) =
        plan_slots(|s| !tombstones.bit(s), meta.next_slot, meta.segment_slots);
    let live_count = map.iter().filter(|s| **s != u32::MAX).count() as u64;
    CompactionPlan {
        meta: meta.clone(),
        meta_dtype: dtype,
        dim: meta.vector_size,
        segment_slots: meta.segment_slots,
        next_slot: meta.next_slot,
        tombstone_count: meta.tombstone_count,
        new_capacity,
        map,
        live_count,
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

/// Compute the old-slot -> new-slot mapping for all live slots.
///
/// `is_live(slot)` reports whether the slot survives compaction. Returns the
/// new capacity (segment-aligned, at least one segment) and the mapping array:
/// `map[old_slot] = new_slot` for live slots.
pub(super) fn plan_slots(
    mut is_live: impl FnMut(usize) -> bool,
    next_slot: u64,
    segment_slots: u32,
) -> (u64, Vec<u32>) {
    let mut map = vec![u32::MAX; next_slot as usize];
    let mut live = 0u32;
    for (slot, entry) in map.iter_mut().enumerate() {
        if is_live(slot) {
            *entry = live;
            live += 1;
        }
    }
    let new_capacity = (live as u64).max(1).div_ceil(segment_slots as u64) * segment_slots as u64;
    (new_capacity, map)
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

/// Build a fresh dense `vectors.bin` at `path` (temp file) containing the
/// vectors of the live slots in new-slot order.
pub(super) fn write_vectors_file(
    path: &Path,
    dim: usize,
    segment_slots: u32,
    new_capacity: u64,
    old_vectors: &[Arc<Mmap>],
    map: &[u32],
    dtype: crate::storage::vectors::VectorDtypeMeta,
) -> Result<()> {
    let stride = dtype.bytes_per_vector(dim);
    let total = new_capacity as usize * stride;
    let mut file = File::create(path)?;
    file.set_len(total as u64)?;
    file.sync_all()?;

    for (old_slot, new_slot) in map.iter().enumerate() {
        if *new_slot == u32::MAX {
            continue;
        }
        let seg_idx = old_slot / segment_slots as usize;
        let in_seg = old_slot % segment_slots as usize;
        let seg = old_vectors.get(seg_idx).ok_or_else(|| {
            VectorSearchError::CorruptData(format!("slot {old_slot} out of vectors.bin range"))
        })?;
        let offset = in_seg * stride;
        let end = offset + stride;
        if end > seg.len() {
            return Err(VectorSearchError::CorruptData(format!(
                "slot {old_slot} out of vectors.bin range"
            )));
        }
        let bytes = &seg[offset..end];
        let dst = *new_slot as usize * stride;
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
        let local: Vec<u32> = (0..end - start).collect();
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
