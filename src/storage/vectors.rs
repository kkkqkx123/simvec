//! Dense vectors stored as one mmap-backed file per physical segment, with
//! the declared element dtype's native byte width.
//!
//! The generation directory owns `segments/<start>/vectors.bin`, where each
//! file covers exactly one segment's slot range. A global slot is resolved as
//! `segment.start + local_offset`, and a read guard is an ordered list of the
//! segment mappings so a search sees one consistent generation.

use std::borrow::Cow;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use memmap2::{Mmap, MmapOptions};
use parking_lot::RwLock;

use serde::{Deserialize, Serialize};

use crate::error::{Result, VectorSearchError};
use crate::types::VectorDataType;

use super::segments::{segment_dir, segment_path};
use super::snapshot;

/// Shared zero-length-ish mapping standing in for an **absent** segment in a
/// snapshot. One byte is mapped (no OS allows a zero-length map), which is
/// shorter than any row stride: every `read_*` path bounds-checks
/// `offset + stride <= mapping.len()` and reports `None`, exactly like a slot
/// past the end of a real segment. No data of an absent segment is readable,
/// and no live slot addresses one.
fn empty_mapping() -> Arc<Mmap> {
    static EMPTY: std::sync::OnceLock<Arc<Mmap>> = std::sync::OnceLock::new();
    Arc::clone(EMPTY.get_or_init(|| {
        let mapping = MmapOptions::new()
            .len(1)
            .map_anon()
            .expect("anonymous one-byte mapping for absent segments")
            .make_read_only()
            .expect("read-only view of the absent-segment mapping");
        Arc::new(mapping)
    }))
}

/// Per-segment element dtype header, written as a checksummed sidecar
/// (`vector_dtype.bin`) inside each segment directory. It is authoritative
/// layout metadata: a corrupt header is `CorruptData`, never silently
/// downgraded to f32.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) struct VectorDtypeMeta {
    pub dtype: VectorDataType,
    pub scale: f32,
    pub zero_point: f32,
}

impl VectorDtypeMeta {
    /// Bytes occupied by one stored row, including binary packing.
    pub(crate) fn bytes_per_vector(&self, dim: usize) -> usize {
        match self.dtype {
            VectorDataType::F32 => dim * 4,
            VectorDataType::F16 => dim * 2,
            VectorDataType::Uint8 => dim,
            VectorDataType::Binary => dim.div_ceil(8),
        }
    }

    pub(crate) fn params(&self) -> crate::distance::dtype::QuantParams {
        crate::distance::dtype::QuantParams {
            scale: self.scale,
            zero_point: self.zero_point,
        }
    }
}

impl Default for VectorDtypeMeta {
    fn default() -> Self {
        Self {
            dtype: VectorDataType::F32,
            scale: 1.0,
            zero_point: 0.0,
        }
    }
}

pub(crate) const VECTOR_DTYPE_FILE: &str = "vector_dtype.bin";

/// Encode one row into the declared element dtype's native bytes. Storing
/// those bytes directly (instead of an f32 round-trip) makes f16/uint8/binary
/// collections actually smaller on disk and in the page cache.
fn encode_for_storage(values: &[f32], meta: VectorDtypeMeta) -> Result<Vec<u8>> {
    crate::distance::dtype::encode_typed(values, meta.dtype, meta.params())
}

/// One physical segment's vector file.
struct VectorSegment {
    path: PathBuf,
    file: parking_lot::Mutex<File>,
    slots: u32,
    stride: usize,
    mapping: Arc<Mmap>,
    dirty: std::sync::atomic::AtomicBool,
}

impl VectorSegment {
    fn create(path: &Path, dim: usize, slots: u32, dtype: VectorDtypeMeta) -> Result<Self> {
        let file = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(path)?;
        let len = segment_bytes(dim, slots, dtype);
        file.set_len(len)?;
        file.sync_all()?;
        Self::from_file(file, path.to_path_buf(), dim, slots, dtype, len)
    }

    fn open(path: &Path, dim: usize, slots: u32, dtype: VectorDtypeMeta) -> Result<Self> {
        let file = File::options().read(true).write(true).open(path)?;
        let expected = segment_bytes(dim, slots, dtype);
        let actual = file.metadata()?.len();
        if actual < expected {
            file.set_len(expected)?;
            file.sync_all()?;
        }
        Self::from_file(file, path.to_path_buf(), dim, slots, dtype, expected)
    }

    fn from_file(
        file: File,
        path: PathBuf,
        dim: usize,
        slots: u32,
        dtype: VectorDtypeMeta,
        len: u64,
    ) -> Result<Self> {
        let stride = dtype.bytes_per_vector(dim);
        let mapping = Arc::new(unsafe { MmapOptions::new().len(len as usize).map(&file)? });
        Ok(Self {
            path,
            file: parking_lot::Mutex::new(file),
            slots,
            stride,
            mapping,
            dirty: std::sync::atomic::AtomicBool::new(false),
        })
    }

    fn write(&self, local: u32, bytes: &[u8]) -> Result<()> {
        if bytes.len() != self.stride || local as u64 >= self.slots as u64 {
            return Err(VectorSearchError::Internal(format!(
                "vector write outside segment {}: local {local}, stride {}, got {}",
                self.path.display(),
                self.stride,
                bytes.len()
            )));
        }
        let offset = local as u64 * self.stride as u64;
        write_at(&self.file.lock(), bytes, offset)?;
        self.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    fn sync(&self) -> Result<bool> {
        if !self.dirty.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(false);
        }
        self.file.lock().sync_all()?;
        self.dirty
            .store(false, std::sync::atomic::Ordering::Relaxed);
        Ok(true)
    }
}

/// All dense vector files of one generation.
pub struct Vectors {
    dir: PathBuf,
    dim: usize,
    segment_slots: u32,
    /// Element dtype declared for this space, with affine params.
    dtype_meta: VectorDtypeMeta,
    /// Per-segment vector files, indexed by `slot / segment_slots`.
    ///
    /// The vector length is `ceil(slot_capacity / segment_slots)` and each
    /// slot is `None` when that segment is **absent** from this generation:
    /// C-B incremental compaction only relocates victim segments, so a sparse
    /// generation exists at an arbitrary subset of the `segment_slots`-aligned
    /// starts. A `None` slot covers dead address space only — its row range is
    /// marked dead in the tombstone table, so no live slot ever addresses it.
    /// Snapshots expose the absent entries as a shared empty mapping, keeping
    /// `snapshot() -> Vec<Arc<Mmap>>` and every `slot / c` reader unchanged.
    segments: RwLock<Vec<Option<Arc<VectorSegment>>>>,
    /// Number of `Some` entries in `segments` (the present-segment count
    /// `|S|`). Cached so quota estimation can derive the physical slot
    /// footprint without taking the lock or allocating. Only construction and
    /// `grow` change the table; compaction publishes a fresh `Vectors`.
    existing_segments: AtomicU32,
}

impl Vectors {
    /// Create the first physical segment of a new generation (default f32).
    /// Kept as the convenience wrapper for callers that need plain f32; the
    /// dense store uses `create_with_dtype` and named ANN no longer keeps a
    /// vector copy.
    #[allow(dead_code)]
    pub fn create(dir: &Path, dim: usize, segment_slots: u32) -> Result<Self> {
        Self::create_with_dtype(dir, dim, segment_slots, VectorDtypeMeta::default())
    }

    /// Create with an explicit element dtype, persisting a checksummed header
    /// in each segment directory.
    pub fn create_with_dtype(
        dir: &Path,
        dim: usize,
        segment_slots: u32,
        dtype_meta: VectorDtypeMeta,
    ) -> Result<Self> {
        let seg_dir = segment_dir(dir, 0);
        let path = seg_dir.join("vectors.bin");
        let segment = VectorSegment::create(&path, dim, segment_slots, dtype_meta)?;
        snapshot::write(&seg_dir.join(VECTOR_DTYPE_FILE), &dtype_meta)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            dim,
            segment_slots,
            dtype_meta,
            segments: RwLock::new(vec![Some(Arc::new(segment))]),
            existing_segments: AtomicU32::new(1),
        })
    }

    /// Open every serving segment declared by the slot capacity (default f32).
    pub fn open(dir: &Path, dim: usize, segment_slots: u32, slot_capacity: u64) -> Result<Self> {
        Self::open_with_dtype(
            dir,
            dim,
            segment_slots,
            slot_capacity,
            VectorDtypeMeta::default(),
        )
    }

    /// Open with an explicit expected dtype. A present-but-corrupt header is
    /// `CorruptData`; a missing header on a newly created generation is fine.
    pub fn open_with_dtype(
        dir: &Path,
        dim: usize,
        segment_slots: u32,
        slot_capacity: u64,
        expected: VectorDtypeMeta,
    ) -> Result<Self> {
        if segment_slots == 0 {
            return Err(VectorSearchError::InvalidConfig(
                "segment_slots must be positive".to_string(),
            ));
        }
        let count = slot_capacity.div_ceil(segment_slots as u64).max(1) as usize;
        let mut segments: Vec<Option<Arc<VectorSegment>>> = Vec::with_capacity(count);
        let mut dtype_meta = expected;
        let mut header_checked = false;
        for index in 0..count {
            // Tolerant open: a segment directory that does not exist is a
            // sparse-layout hole, not damage. `segment_path` never creates
            // directories, so opening a generation never mutates it.
            let seg_dir = segment_path(dir, index as u32 * segment_slots);
            if !seg_dir.is_dir() {
                segments.push(None);
                continue;
            }
            let header_path = seg_dir.join(VECTOR_DTYPE_FILE);
            if let Some(meta) = snapshot::read_strict::<VectorDtypeMeta>(&header_path)? {
                if !header_checked {
                    dtype_meta = meta;
                    header_checked = true;
                } else if meta != dtype_meta {
                    return Err(VectorSearchError::CorruptData(format!(
                        "segment {} dtype header disagrees with the reference segment",
                        index
                    )));
                }
            }
            let path = seg_dir.join("vectors.bin");
            if !path.exists() {
                segments.push(None);
                continue;
            }
            segments.push(Some(Arc::new(VectorSegment::open(
                &path,
                dim,
                segment_slots,
                dtype_meta,
            )?)));
        }
        let existing = segments.iter().filter(|segment| segment.is_some()).count() as u32;
        Ok(Self {
            dir: dir.to_path_buf(),
            dim,
            segment_slots,
            dtype_meta,
            segments: RwLock::new(segments),
            existing_segments: AtomicU32::new(existing),
        })
    }

    /// Full dtype header (type + affine params), for carrying metadata across
    /// compaction into a freshly staged generation.
    pub fn dtype_meta(&self) -> VectorDtypeMeta {
        self.dtype_meta
    }

    /// Address-space bound of this generation: `(highest existing segment
    /// start) + segment_slots`, or `segment_slots` when nothing exists yet.
    ///
    /// Sparse generations keep this equal to `ceil_len * segment_slots` where
    /// `ceil_len` is the length of the dense `Option` vector, so the value is
    /// always slot-capacity-aligned and `next_slot <= slot_capacity` holds.
    pub fn slot_capacity(&self) -> u64 {
        self.segments.read().len() as u64 * self.segment_slots as u64
    }

    /// Starts of the physical segments present in this generation, ascending.
    pub fn starts(&self) -> Vec<u32> {
        self.segments
            .read()
            .iter()
            .enumerate()
            .filter_map(|(index, segment)| {
                segment
                    .is_some()
                    .then_some(index as u32 * self.segment_slots)
            })
            .collect()
    }

    /// Number of physical segments present in this generation (`|S|`).
    ///
    /// Sparse generations leave holes in the address space, so
    /// `existing_segment_count() × segment_slots` is the physical slot
    /// footprint of the per-segment files and can be far below
    /// `slot_capacity()` (the address-space bound). Quota estimation uses it
    /// as the basis for per-slot file charges.
    pub fn existing_segment_count(&self) -> u32 {
        self.existing_segments.load(Ordering::Relaxed)
    }

    /// One read guard covering every slot address of the generation, in slot
    /// order. Absent segments appear as [`empty_mapping`]: their rows read as
    /// `None`, so a scan over the snapshot skips them without a special case.
    pub fn snapshot(&self) -> Vec<Arc<Mmap>> {
        self.segments
            .read()
            .iter()
            .map(|segment| match segment {
                Some(segment) => Arc::clone(&segment.mapping),
                None => empty_mapping(),
            })
            .collect()
    }

    /// Append one physical segment at the next segment-aligned start.
    ///
    /// The top of the table is always materialised by compaction (a fully
    /// dead generation is staged as one empty segment at start 0), so growth
    /// only ever appends past the highest existing start.
    pub fn grow(&self) -> Result<()> {
        let mut segments = self.segments.write();
        let index = segments.len() as u32;
        let seg_dir = segment_dir(&self.dir, index * self.segment_slots);
        let path = seg_dir.join("vectors.bin");
        let segment = VectorSegment::create(&path, self.dim, self.segment_slots, self.dtype_meta)?;
        snapshot::write(&seg_dir.join(VECTOR_DTYPE_FILE), &self.dtype_meta)?;
        segments.push(Some(Arc::new(segment)));
        // `grow` only appends `Some` entries; publish the new count while the
        // write guard is still held so no reader can observe a table/count
        // mismatch through this lock.
        self.existing_segments.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    pub fn grow_to(&self, target_slots: u64) -> Result<()> {
        while self.slot_capacity() < target_slots {
            self.grow()?;
        }
        Ok(())
    }

    pub fn write_slot(&self, slot: u64, data: &[f32]) -> Result<()> {
        let index = (slot / self.segment_slots as u64) as usize;
        let local = (slot % self.segment_slots as u64) as u32;
        let segments = self.segments.read();
        let Some(segment) = segments.get(index).and_then(|segment| segment.as_ref()) else {
            return Err(VectorSearchError::Internal(format!(
                "slot {slot} addresses an absent vector segment"
            )));
        };
        let stored = encode_for_storage(data, self.dtype_meta)?;
        segment.write(local, &stored)
    }

    /// Flush one physical segment. Absent segments hold no bytes: `Ok(false)`.
    pub fn sync_segment(&self, index: usize) -> Result<bool> {
        let segments = self.segments.read();
        let Some(segment) = segments.get(index).and_then(|segment| segment.as_ref()) else {
            return Ok(false);
        };
        segment.sync()
    }

    /// Native encoded bytes of one row in a captured snapshot.
    pub fn read_slot_bytes(
        snapshot: &[Arc<Mmap>],
        slot: u64,
        segment_slots: u32,
        dim: usize,
        dtype: VectorDtypeMeta,
    ) -> Option<&[u8]> {
        if segment_slots == 0 {
            return None;
        }
        let index = (slot / segment_slots as u64) as usize;
        let local = slot % segment_slots as u64;
        let segment = snapshot.get(index)?;
        let stride = dtype.bytes_per_vector(dim);
        let offset = local as usize * stride;
        let end = offset + stride;
        if stride == 0 || end > segment.len() {
            return None;
        }
        Some(&segment[offset..end])
    }

    /// Decode one row to f32, borrowing raw f32 rows and materializing typed
    /// rows into the caller's value. Distance paths should pass a reused
    /// scratch through `decode_typed_into` instead of allocating per candidate.
    pub fn read_slot_cow(
        snapshot: &[Arc<Mmap>],
        slot: u64,
        segment_slots: u32,
        dim: usize,
        dtype: VectorDtypeMeta,
    ) -> Result<Option<Cow<'_, [f32]>>> {
        if segment_slots == 0 {
            return Ok(None);
        }
        let index = (slot / segment_slots as u64) as usize;
        let local = slot % segment_slots as u64;
        let Some(segment) = snapshot.get(index) else {
            return Ok(None);
        };
        Self::read_mapped_cow(segment, local, dim, dtype)
    }

    /// Decode one row from an already-resolved segment mapping. Lets callers
    /// that iterate a segment's local range skip the per-slot division.
    pub(crate) fn read_mapped_cow(
        mapping: &Mmap,
        local: u64,
        dim: usize,
        dtype: VectorDtypeMeta,
    ) -> Result<Option<Cow<'_, [f32]>>> {
        let stride = dtype.bytes_per_vector(dim);
        let offset = local as usize * stride;
        let end = offset + stride;
        if stride == 0 || end > mapping.len() {
            return Ok(None);
        }
        let bytes = &mapping[offset..end];
        if dtype.dtype == VectorDataType::F32 {
            return Ok(Some(Cow::Borrowed(unsafe {
                std::slice::from_raw_parts(bytes.as_ptr() as *const f32, dim)
            })));
        }
        let mut scratch = Vec::with_capacity(dim);
        crate::distance::dtype::decode_typed_into(
            dtype.dtype,
            dim,
            bytes,
            dtype.params(),
            &mut scratch,
        )?;
        Ok(Some(Cow::Owned(scratch)))
    }

    /// Borrowed f32 view of a row. Only valid for collections whose stored
    /// dtype is f32; typed collections go through [`Self::read_slot_cow`].
    pub fn read_slot(
        snapshot: &[Arc<Mmap>],
        slot: u64,
        segment_slots: u32,
        dim: usize,
    ) -> Option<&[f32]> {
        Self::read_slot_bytes(
            snapshot,
            slot,
            segment_slots,
            dim,
            VectorDtypeMeta::default(),
        )
        .map(|bytes| unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, dim) })
    }
}

fn segment_bytes(dim: usize, slots: u32, dtype: VectorDtypeMeta) -> u64 {
    dtype.bytes_per_vector(dim) as u64 * slots as u64
}

#[cfg(unix)]
fn write_at(file: &File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.write_all_at(buf, offset)
}

#[cfg(not(unix))]
fn write_at(file: &File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    let mut guard = file;
    guard.seek(SeekFrom::Start(offset))?;
    guard.write_all(buf)
}

impl std::fmt::Debug for Vectors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Vectors")
            .field("dir", &self.dir)
            .field("dim", &self.dim)
            .field("segment_slots", &self.segment_slots)
            .field("slot_capacity", &self.slot_capacity())
            .finish()
    }
}
