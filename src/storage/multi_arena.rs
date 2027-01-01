//! Per-space multi-vector arena: flattened sub-vectors plus per-point offsets.
//!
//! A point's N sub-vectors are stored contiguously in `vectors.bin`. Each
//! slot has a fixed-size record in `offsets.bin`:
//!
//! ```text
//! offsets.bin: [u64 off][u32 count][u32 capacity] per slot (16 bytes)
//! vectors.bin: f32 rows, `dim` values per sub-vector
//! ```
//!
//! Updates reuse the reserved capacity when the new sub-vector count fits;
//! otherwise they append a larger region at the tail and rewrite the offset.
//! Offsets are written after vectors and the whole arena is fsynced at
//! checkpoint, so an interrupted append is discarded by replay/snapshot
//! truncation exactly like the other blob stores.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::{Mmap, MmapOptions};
use parking_lot::RwLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::error::{Result, VectorSearchError};
use crate::storage::point_blobs::BlobRef;

/// Bytes of one offset record.
const OFFSET_RECORD_BYTES: usize = 16;

pub(crate) struct MultiArena {
    dir: PathBuf,
    vectors: std::fs::File,
    offsets: std::fs::File,
    state: RwLock<ArenaState>,
    dirty: AtomicBool,
    /// Bytes abandoned by a region move: a point whose sub-vector count grows
    /// past its reserved capacity gets a fresh tail region and the old one is
    /// never reused. Slot-based garbage ratios cannot see this, because the
    /// point stays live and the slot count does not change.
    garbage: AtomicU64,
}

struct ArenaState {
    vec_len: u64,
    slots: u64,
    map: Option<Arc<Mmap>>,
}

impl MultiArena {
    pub(crate) fn create(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let vectors = open_file(&dir.join("vectors.bin"), true)?;
        let offsets = open_file(&dir.join("offsets.bin"), true)?;
        vectors.sync_all()?;
        offsets.sync_all()?;
        Ok(Self {
            dir: dir.to_path_buf(),
            vectors,
            offsets,
            state: RwLock::new(ArenaState {
                vec_len: 0,
                slots: 0,
                map: None,
            }),
            dirty: AtomicBool::new(false),
            garbage: AtomicU64::new(0),
        })
    }

    pub(crate) fn open(dir: &Path, vec_len: u64, slots: u64) -> Result<Self> {
        let vectors = open_file(&dir.join("vectors.bin"), false)?;
        let offsets = open_file(&dir.join("offsets.bin"), false)?;
        let actual_vec = vectors.metadata()?.len();
        let actual_off = offsets.metadata()?.len();
        let expected_off = slots * OFFSET_RECORD_BYTES as u64;
        if actual_vec < vec_len || actual_off < expected_off {
            return Err(VectorSearchError::CorruptData(format!(
                "multi arena {} is shorter than its snapshot ({actual_vec}/{vec_len} vectors, {actual_off}/{expected_off} offsets)",
                dir.display()
            )));
        }
        // Anything beyond the committed prefix is a crash tail.
        if actual_vec > vec_len {
            vectors.set_len(vec_len)?;
        }
        if actual_off > expected_off {
            offsets.set_len(expected_off)?;
        }
        let map = map_all(&vectors, vec_len)?;
        let garbage = garbage_from_offsets(&offsets, slots, vec_len)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            vectors,
            offsets,
            state: RwLock::new(ArenaState {
                vec_len,
                slots,
                map,
            }),
            dirty: AtomicBool::new(false),
            garbage: AtomicU64::new(garbage),
        })
    }

    /// Write (or overwrite) one point's sub-vectors, returning the byte range
    /// inside `vectors.bin` as a `BlobRef` whose `len` is the sub-vector count.
    pub(crate) fn put(&self, slot: u32, dim: usize, values: &[f32]) -> Result<BlobRef> {
        if dim == 0 || !values.len().is_multiple_of(dim) {
            return Err(VectorSearchError::InvalidConfig(
                "multi arena expects a non-empty, dimension-aligned vector".to_string(),
            ));
        }
        let count = (values.len() / dim) as u32;
        let bytes = encode_f32(values);
        let mut state = self.state.write();
        let record_off = slot as u64 * OFFSET_RECORD_BYTES as u64;
        let existing = if (slot as u64) < state.slots {
            let mut raw = [0u8; OFFSET_RECORD_BYTES];
            read_at(&self.offsets, &mut raw, record_off)?;
            Some((
                u64::from_le_bytes(raw[0..8].try_into().expect("8 bytes")),
                u32::from_le_bytes(raw[8..12].try_into().expect("4 bytes")),
                u32::from_le_bytes(raw[12..16].try_into().expect("4 bytes")),
            ))
        } else {
            None
        };
        let (off, capacity, abandoned) = match existing {
            Some((off, _, capacity)) if bytes.len() as u64 <= capacity as u64 => (off, capacity, 0),
            // The point outgrew its reserved region: allocate at the tail and
            // count the old region's bytes as garbage (it is never reused).
            Some((_, _, capacity)) => (state.vec_len, bytes.len() as u32, capacity as u64),
            None => (state.vec_len, bytes.len() as u32, 0),
        };
        write_at(&self.vectors, &bytes, off)?;
        let end = off + bytes.len() as u64;
        if end > state.vec_len {
            state.vec_len = end;
        }
        // Queries may run before the first checkpoint, so keep the mapping
        // current on growth rather than only in `sync()`.
        if state
            .map
            .as_ref()
            .is_none_or(|map| (map.len() as u64) < state.vec_len)
        {
            state.map = map_all(&self.vectors, state.vec_len)?;
        }
        let mut record = Vec::with_capacity(OFFSET_RECORD_BYTES);
        record.extend_from_slice(&off.to_le_bytes());
        record.extend_from_slice(&count.to_le_bytes());
        record.extend_from_slice(&capacity.to_le_bytes());
        write_at(&self.offsets, &record, record_off)?;
        if slot as u64 >= state.slots {
            state.slots = slot as u64 + 1;
        }
        drop(state);
        if abandoned > 0 {
            self.garbage.fetch_add(abandoned, Ordering::Relaxed);
        }
        self.dirty.store(true, Ordering::Relaxed);
        Ok(BlobRef { off, len: count })
    }

    /// Load the current mapping. The caller keeps the `Arc` alive while it
    /// borrows rows out of it, so scoring stays zero-copy.
    pub(crate) fn map(&self) -> Option<Arc<Mmap>> {
        self.state.read().map.clone()
    }

    pub(crate) fn len(&self) -> u64 {
        self.state.read().vec_len
    }

    pub(crate) fn slots(&self) -> u64 {
        self.state.read().slots
    }

    /// Bytes occupied by this arena on disk: the vector region plus every
    /// slot's fixed-size offset record.
    pub(crate) fn stored_bytes(&self) -> u64 {
        let state = self.state.read();
        state
            .vec_len
            .saturating_add(state.slots.saturating_mul(OFFSET_RECORD_BYTES as u64))
    }

    pub(crate) fn mapped_bytes(&self) -> u64 {
        self.state.read().vec_len
    }

    /// Bytes abandoned by region moves, counted since the arena was opened.
    /// Recomputed from the offset records at open, so a restart does not lose
    /// the accumulated value and a crash tail cannot inflate it.
    pub(crate) fn garbage_bytes(&self) -> u64 {
        self.garbage.load(Ordering::Relaxed)
    }

    /// Abandoned bytes as a fraction of the mapped arena, `0.0` when empty.
    pub(crate) fn garbage_ratio(&self) -> f64 {
        let mapped = self.mapped_bytes();
        if mapped == 0 {
            0.0
        } else {
            self.garbage_bytes() as f64 / mapped as f64
        }
    }

    pub(crate) fn sync(&self) -> Result<()> {
        if !self.dirty.load(Ordering::Relaxed) {
            return Ok(());
        }
        let mut state = self.state.write();
        self.vectors.set_len(state.vec_len)?;
        self.vectors.sync_all()?;
        self.offsets.sync_all()?;
        state.map = map_all(&self.vectors, state.vec_len)?;
        drop(state);
        self.dirty.store(false, Ordering::Relaxed);
        Ok(())
    }

    #[allow(dead_code)]
    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }
}

/// Bytes of a `vectors.bin` prefix that no live offset record points at.
///
/// The arena only ever appends, and a region is abandoned exactly when its
/// point outgrew the reserved capacity, so `mapped − Σ capacity` is the exact
/// garbage at open time. Saturates at 0 for a truncated or partially written
/// file instead of reporting a bogus negative.
fn garbage_from_offsets(offsets: &std::fs::File, slots: u64, vec_len: u64) -> Result<u64> {
    let mut live_capacity: u64 = 0;
    for slot in 0..slots {
        let mut raw = [0u8; OFFSET_RECORD_BYTES];
        read_at(offsets, &mut raw, slot * OFFSET_RECORD_BYTES as u64)?;
        live_capacity = live_capacity
            .saturating_add(u32::from_le_bytes(raw[12..16].try_into().expect("4 bytes")) as u64);
    }
    Ok(vec_len.saturating_sub(live_capacity))
}

/// Borrow one point's sub-vectors out of an arena mapping.
pub(crate) fn multi_slice(map: &Mmap, blob: BlobRef, dim: usize) -> Option<&[f32]> {
    if dim == 0 {
        return None;
    }
    let start = blob.off as usize;
    let end = start.checked_add(blob.len as usize * dim * 4)?;
    if end > map.len() {
        return None;
    }
    let (prefix, floats, _) = unsafe { map[start..end].align_to::<f32>() };
    if !prefix.is_empty() || floats.len() != blob.len as usize * dim {
        return None;
    }
    Some(floats)
}

fn encode_f32(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

fn open_file(path: &Path, create: bool) -> Result<std::fs::File> {
    use std::fs::OpenOptions;
    let mut opts = OpenOptions::new();
    opts.read(true).write(true);
    if create {
        opts.create(true).truncate(false);
    }
    Ok(opts.open(path)?)
}

fn map_all(file: &std::fs::File, len: u64) -> Result<Option<Arc<Mmap>>> {
    if len == 0 {
        return Ok(None);
    }
    Ok(Some(Arc::new(unsafe {
        MmapOptions::new().len(len as usize).map(file)?
    })))
}

fn read_at(file: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(not(unix))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut handle = file;
        handle.seek(SeekFrom::Start(offset))?;
        handle.read_exact(buf)
    }
}

fn write_at(file: &std::fs::File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.write_all_at(buf, offset)
    }
    #[cfg(not(unix))]
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut handle = file;
        handle.seek(SeekFrom::Start(offset))?;
        handle.write_all(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuse_capacity_then_append_and_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("arena");
        let (a, b, c);
        {
            let arena = MultiArena::create(&root).unwrap();
            a = arena.put(0, 2, &[1.0, 2.0, 3.0, 4.0]).unwrap();
            assert_eq!(a.len, 2);
            b = arena.put(0, 2, &[9.0, 8.0, 7.0, 6.0]).unwrap();
            assert_eq!(b.off, a.off, "update must reuse reserved capacity");
            c = arena.put(0, 2, &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0]).unwrap();
            assert_eq!(c.len, 3);
            assert!(c.off > a.off, "growth must append a new region");
            arena.sync().unwrap();
        }
        let arena = MultiArena::open(&root, 40, 1).unwrap();
        assert_eq!(arena.slots(), 1);
        let map = arena.map().unwrap();
        assert_eq!(
            multi_slice(&map, c, 2).unwrap(),
            &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0]
        );
    }

    #[test]
    fn garbage_bytes_tracks_region_moves_and_survives_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("arena");
        {
            let arena = MultiArena::create(&root).unwrap();
            // First write reserves capacity = 4 floats = 16 bytes.
            arena.put(0, 2, &[1.0, 2.0, 3.0, 4.0]).unwrap();
            assert_eq!(arena.garbage_bytes(), 0, "no move yet");
            // Shrink: still fits, so the region is reused and nothing is lost.
            arena.put(0, 2, &[9.0, 8.0]).unwrap();
            assert_eq!(arena.garbage_bytes(), 0, "in-place reuse is not garbage");
            // Grow past capacity: the 16-byte region is abandoned.
            arena.put(0, 2, &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0]).unwrap();
            assert_eq!(arena.garbage_bytes(), 16);
            let ratio = arena.garbage_ratio();
            assert!(ratio > 0.0 && ratio < 1.0, "ratio: {ratio}");
            arena.sync().unwrap();
            assert_eq!(arena.garbage_bytes(), 16);
        }
        let reopened = MultiArena::open(&root, 40, 1).unwrap();
        assert_eq!(
            reopened.garbage_bytes(),
            16,
            "garbage is recomputed from the offset records at open"
        );
    }
}
