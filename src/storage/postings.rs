//! `postings/` — persisted sparse postings for exact-scan collections (v2).
//!
//! The sparse inverted index keeps the same query semantics as the original
//! in-memory map but persists each term's posting list in a compact envelope:
//! slots are sorted and delta-bitpacked in blocks of [`BLOCK_SIZE`], weights
//! are encoded with the space's declared datatype (F32 or F16), and every
//! record carries a CRC32C trailer. The dictionary is published through a
//! versioned, checksummed manifest bound to a checkpoint lsn.
//!
//! ```text
//! record (one term, appended to a bucket file):
//!   [u32 term][u32 count][u8 weight_tag][u8 reserved]
//!   for each block of <= 128 sorted postings:
//!     [u16 block_len][u8 slot_bits][packed deltas][weights: block_len * weight_size]
//!   [u32 crc32c over all preceding bytes of the record]
//! bucket files:  postings/<bucket:010>.bin  (records concatenated ascending by term)
//! manifest.bin:  {version=2, lsn, buckets, terms, doc_freq} (snapshot envelope)
//! ```
//!
//! All of this is **derived** data: no legacy reader exists. A manifest with
//! an unknown version, a stale lsn or a bad CRC is discarded wholesale and the
//! postings are rebuilt from the authoritative snapshot plus WAL. That is why
//! a soft flush needs no manifest — it appends bytes and nothing else, and the
//! next open truncates buckets back to the lengths the manifest recorded.
//!
//! Two kinds of state, and the split is the point:
//!
//! - **pending**: postings applied since the last flush, in memory, bounded by
//!   [`SOFT_FLUSH_BYTES`] so a write burst cannot grow the heap without bound.
//! - **chains**: for each term, the list of `(offset, len, count)` records
//!   written so far. Appending is O(1) per term, and a soft flush only
//!   appends: a term that has been flushed many times is never rewritten
//!   inline, so a writer never pays for a whole-bucket rewrite. Records are
//!   merged per term at the checkpoint (`merge_chains`), the commit point.
//!
//! Deleted points leave their postings behind. Readers filter at the point
//! where the slot's liveness is already known; document frequency is
//! recomputed over live slots at each checkpoint, and compaction — which
//! renumbers slots anyway — rebuilds the index from scratch.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::{Mmap, MmapOptions};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::error::{Result, VectorSearchError};
use crate::types::{SparseIndexType, VectorDataType};

/// Terms covered by one bucket file, as a power of two exponent.
const BUCKET_SHIFT: u32 = 10;

/// Deltas in one bitpacked block. The tail block is stored the same way but is
/// usually smaller; there is no special remainder format — a block simply
/// carries its own length and bit width.
const BLOCK_SIZE: usize = 128;

/// Pending postings size at which the write path flushes without waiting for
/// a checkpoint.
const SOFT_FLUSH_BYTES: usize = 8 * 1024 * 1024;

/// File name of the term dictionary.
const MANIFEST_FILE: &str = "manifest.bin";

/// On-disk manifest format version. Anything else is discarded (derived data,
/// no legacy read path).
const FORMAT_VERSION: u32 = 3;

/// Nominal in-memory size of one pending posting, used only for the soft-flush
/// byte budget (the on-disk representation is compressed).
const PENDING_POSTING_BYTES: usize = 8;

// Test-only counter of posting-record body decodes. Used by the K-1 cold-open
// test to assert that mapping an `Mmap` dictionary does not read bucket bodies.
#[cfg(test)]
thread_local! {
    /// Test-only counter of posting-record body decodes on this thread. Used
    /// by the K-1 cold-open test to assert that mapping an `Mmap` dictionary
    /// does not read bucket bodies. Thread-local (not a process-wide atomic)
    /// so concurrently running tests cannot pollute each other's counts: every
    /// open/decode in that test is synchronous on the test thread.
    static BODY_READS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Affine parameters for `Uint8` posting weights: `value = (q - zero_point) * scale`.
///
/// Mirrors [`crate::distance::dtype::QuantParams`] for dense typed vectors. A
/// sparse space that declares `datatype: uint8` persists these params in
/// `spaces.json`; every posting of that space is encoded/decoded through the
/// same affine map, so the error bound (half a quantum, `scale / 2`) is
/// derivable from the space's configuration rather than a hidden constant.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WeightParams {
    pub scale: f32,
    pub zero_point: f32,
}

impl Default for WeightParams {
    fn default() -> Self {
        Self {
            scale: 1.0,
            zero_point: 0.0,
        }
    }
}

impl From<crate::types::SparseDtypeParams> for WeightParams {
    fn from(params: crate::types::SparseDtypeParams) -> Self {
        Self {
            scale: params.scale,
            zero_point: params.zero_point,
        }
    }
}

/// Weight encoding stored in a record header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum WeightEncoding {
    #[default]
    F32,
    F16,
    /// One-byte weights for a sparse space that explicitly declares
    /// `datatype: uint8`. Mirrors Qdrant's `Weight for u8`: the value is
    /// truncated to a byte, so the space is "declared-lossy" — a space that
    /// does not declare uint8 is never quantised silently.
    Uint8,
}

impl WeightEncoding {
    fn from_datatype(dtype: VectorDataType) -> Self {
        match dtype {
            VectorDataType::F16 => Self::F16,
            VectorDataType::Uint8 => Self::Uint8,
            _ => Self::F32,
        }
    }

    fn from_tag(tag: u8) -> Result<Self> {
        match tag {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Uint8),
            other => Err(VectorSearchError::CorruptData(format!(
                "unknown posting weight encoding {other}"
            ))),
        }
    }

    fn tag(self) -> u8 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Uint8 => 2,
        }
    }

    fn size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Uint8 => 1,
        }
    }

    /// Encode one weight. Only `Uint8` uses `params`; F32/F16 are lossless
    /// (F16 to its own precision) and ignore the affine map.
    fn encode_weight(self, value: f32, params: &WeightParams, out: &mut Vec<u8>) {
        match self {
            Self::F32 => out.extend_from_slice(&value.to_le_bytes()),
            Self::F16 => {
                out.extend_from_slice(&crate::distance::dtype::f32_to_f16(value).to_le_bytes())
            }
            Self::Uint8 => {
                // Affine quantisation: q = round(value / scale + zero_point),
                // clamped to a byte. `value = (q - zero_point) * scale` on read,
                // so the error is bounded by scale/2. A non-positive scale is
                // rejected at config time; fall back to identity here only as
                // a defensive guard for a hand-built WeightParams.
                let scale = if params.scale > 0.0 && params.scale.is_finite() {
                    params.scale
                } else {
                    1.0
                };
                let byte = (value / scale + params.zero_point)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                out.push(byte);
            }
        }
    }

    fn decode_weight(self, bytes: &[u8], params: &WeightParams) -> Result<f32> {
        match self {
            Self::F32 => {
                let raw: [u8; 4] = bytes
                    .try_into()
                    .map_err(|_| VectorSearchError::CorruptData("short f32 weight".into()))?;
                Ok(f32::from_le_bytes(raw))
            }
            Self::F16 => {
                let raw: [u8; 2] = bytes
                    .try_into()
                    .map_err(|_| VectorSearchError::CorruptData("short f16 weight".into()))?;
                Ok(crate::distance::dtype::f16_to_f32(u16::from_le_bytes(raw)))
            }
            Self::Uint8 => {
                let raw = bytes
                    .first()
                    .copied()
                    .ok_or_else(|| VectorSearchError::CorruptData("short u8 weight".into()))?;
                Ok((raw as f32 - params.zero_point) * params.scale)
            }
        }
    }
}

/// One posting in the pending window. `#[repr(C)]` is retained for an efficient
/// in-memory layout, but records on disk are compressed — never reinterpreted.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Posting {
    slot: u32,
    weight: f32,
}

/// Byte header of a record before its blocks.
const RECORD_HEADER: usize = 4 + 4 + 1 + 1;

/// One stored record: its offset inside the bucket, total byte length and the
/// number of postings (used for df accounting).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct Chain {
    off: u32,
    len: u32,
    count: u32,
}

/// An open bucket file. The mapping grows by remapping the file after an
/// append — one `mmap` per dirty bucket per flush, not per posting.
struct Bucket {
    file: File,
    map: Option<Arc<Mmap>>,
    len: u64,
}

impl Bucket {
    fn open(path: &Path, len: u64) -> Result<Self> {
        let file = if len == 0 {
            OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(path)?
        } else {
            OpenOptions::new().read(true).write(true).open(path)?
        };
        let actual = file.metadata()?.len();
        if actual < len {
            return Err(VectorSearchError::CorruptData(format!(
                "posting bucket {} holds {actual} bytes but the manifest records {len}",
                path.display()
            )));
        }
        if actual > len {
            file.set_len(len)?;
        }
        let map = map_file(&file, len)?;
        Ok(Self { file, map, len })
    }

    fn remap(&mut self) -> Result<()> {
        self.map = map_file(&self.file, self.len)?;
        Ok(())
    }
}

#[derive(Default)]
struct State {
    /// bucket -> term -> record list. In `Mmap` mode this stays empty for
    /// checkpointed terms (they live in `dict_map`); pending writes still
    /// accumulate here and are merged at the next checkpoint.
    dict: HashMap<u32, HashMap<u32, Vec<Chain>>>,
    /// Mmap'd fixed-width dictionary of checkpointed terms (`Mmap` mode only).
    dict_map: Option<DictMap>,
    /// Number of dictionary entries in `dict_map`.
    dict_len: u32,
    /// Dictionary storage tier for this segment.
    index_type: SparseIndexType,
    /// Number of distinct slots known for each term (checkpoint value + pending).
    doc_freq: HashMap<u32, u32>,
    /// term -> postings applied since the last flush.
    pending: HashMap<u32, Vec<Posting>>,
    pending_bytes: usize,
    /// Open bucket files, plus their durable length.
    buckets: HashMap<u32, Bucket>,
    lens: HashMap<u32, u64>,
    /// Encoding used for newly written records.
    encoding: WeightEncoding,
    /// Affine parameters for `Uint8` weights; identity for F32/F16.
    params: WeightParams,
}

/// Slots per physical segment. A segment owns an independent bucket set so a
/// hot term's rewrites stay within one directory instead of rewriting a
/// single, ever-growing per-space bucket. Compaction renumbers slots densely,
/// which re-partitions segments and reclaims tombstoned document frequency.
const SEGMENT_SLOTS: u32 = 65_536;

/// Directory name of one segment: `postings/seg-<id>/`.
fn segment_dir_name(seg_id: u32) -> String {
    format!("seg-{seg_id:06}")
}

/// Persisted dictionary of a single segment: everything needed to answer a
/// lookup without reading the bucket files beyond their mapped bytes.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
struct SegmentMeta {
    buckets: Vec<(u32, u64)>,
    /// bucket -> (term -> record list). Kept for `MutableRam`; in `Mmap` mode
    /// the dictionary lives in `dict.bin` and this is empty.
    terms: Vec<(u32, Vec<(u32, Vec<Chain>)>)>,
    /// term -> distinct document count at the checkpoint.
    doc_freq: Vec<(u32, u32)>,
    /// Number of entries in `dict.bin` (`Mmap` mode); 0 for `MutableRam`.
    #[serde(default)]
    dict_len: u32,
    /// Tier that wrote this segment; a mismatch with the requested tier
    /// discards the derived index (no legacy read path).
    #[serde(default)]
    index_type: u8,
}

/// Top-level manifest. It aggregates every segment of one space and is the
/// single commit point, bound to the snapshot lsn.
#[derive(Debug, Default, Serialize, Deserialize)]
struct Manifest {
    version: u32,
    lsn: u64,
    /// Weight encoding at checkpoint time; keeps a restored index writing in
    /// the same format even if a caller passes a different default.
    weight_encoding: u8,
    segment_slots: u32,
    /// seg_id -> segment dictionary.
    segments: Vec<(u32, SegmentMeta)>,
}

/// One entry of the mmap'd term-dictionary header array (K-1). Fixed width so
/// a cold open can binary-search a term without materialising the whole map.
/// `term` is the open u32 dimension id, `off`/`len`/`count` describe the single
/// merged posting record in the term's bucket file.
const DICT_ENTRY_BYTES: usize = 20;

#[derive(Debug, Clone, Copy)]
struct DictEntry {
    term: u32,
    off: u32,
    len: u32,
    count: u32,
}

impl DictEntry {
    fn encode(&self) -> [u8; DICT_ENTRY_BYTES] {
        let mut buf = [0u8; DICT_ENTRY_BYTES];
        buf[0..4].copy_from_slice(&self.term.to_le_bytes());
        buf[4..8].copy_from_slice(&self.off.to_le_bytes());
        buf[8..12].copy_from_slice(&self.len.to_le_bytes());
        buf[12..16].copy_from_slice(&self.count.to_le_bytes());
        // bytes 16..20 reserved for forward compatibility
        buf
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < DICT_ENTRY_BYTES {
            return None;
        }
        Some(Self {
            term: u32::from_le_bytes(bytes[0..4].try_into().ok()?),
            off: u32::from_le_bytes(bytes[4..8].try_into().ok()?),
            len: u32::from_le_bytes(bytes[8..12].try_into().ok()?),
            count: u32::from_le_bytes(bytes[12..16].try_into().ok()?),
        })
    }
}

/// A memory-mapped, sorted term-dictionary header array for one segment (K-1).
/// Keeps only the mapping resident; lookups are a binary search over fixed-width
/// entries, so a segment with 100k terms costs no per-term heap allocation on
/// open. Bucket bodies are mapped separately and read on demand.
struct DictMap {
    map: Mmap,
    len: usize,
}

impl DictMap {
    fn open(path: &Path, len: u32) -> Result<Self> {
        if len == 0 {
            return Err(VectorSearchError::CorruptData(
                "empty postings dict should not be mapped".to_string(),
            ));
        }
        let file = File::open(path)?;
        let expected = len as usize * DICT_ENTRY_BYTES;
        if file.metadata()?.len() as usize != expected {
            return Err(VectorSearchError::CorruptData(format!(
                "postings dict {} has {} bytes, expected {expected}",
                path.display(),
                file.metadata()?.len()
            )));
        }
        let map = unsafe { MmapOptions::new().map(&file)? };
        Ok(Self {
            map,
            len: len as usize,
        })
    }

    /// Binary search for `term`, returning its chain when present.
    fn find(&self, term: u32) -> Option<Chain> {
        let mut lo = 0usize;
        let mut hi = self.len;
        while lo < hi {
            let mid = (lo + hi) / 2;
            let entry = DictEntry::decode(&self.map[mid * DICT_ENTRY_BYTES..])?;
            match entry.term.cmp(&term) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => {
                    return Some(Chain {
                        off: entry.off,
                        len: entry.len,
                        count: entry.count,
                    })
                }
            }
        }
        None
    }

    #[cfg(test)]
    fn mapped_bytes(&self) -> u64 {
        self.map.len() as u64
    }

    /// Iterate every `(term, chain)` in the mapping, ascending by term.
    fn entries(&self) -> impl Iterator<Item = (u32, Chain)> + '_ {
        (0..self.len).filter_map(move |i| {
            let entry = DictEntry::decode(&self.map[i * DICT_ENTRY_BYTES..])?;
            Some((
                entry.term,
                Chain {
                    off: entry.off,
                    len: entry.len,
                    count: entry.count,
                },
            ))
        })
    }
}

/// One physical segment: its own directory and bucket state.
struct Segment {
    state: Mutex<State>,
}

/// Persisted sparse postings of one space, split across physical segments.
pub struct Postings {
    dir: PathBuf,
    segment_slots: u32,
    /// Guarded as a whole so `index(&self)` can lazily create a segment without
    /// forcing every caller to hold a mutable reference.
    segments: Mutex<BTreeMap<u32, Segment>>,
    encoding: WeightEncoding,
    /// Affine parameters for `Uint8` posting weights.
    params: WeightParams,
    /// Dictionary storage tier selected for this space.
    index_type: SparseIndexType,
    /// Whether `open` loaded any dictionary instead of starting empty.
    restored: bool,
}

impl Postings {
    /// Open with the historical F32 weight encoding. Convenience for callers
    /// that do not declare a sparse datatype (tests, dense-only tooling).
    #[allow(dead_code)]
    pub fn open(dir: &Path, snapshot_lsn: Option<u64>) -> Result<Self> {
        Self::open_with_datatype(dir, snapshot_lsn, VectorDataType::F32)
    }

    /// Open the postings of one space with the space's declared datatype and
    /// default (identity) affine parameters.
    ///
    /// `snapshot_lsn` is the lsn of the snapshot the caller restored. Only a
    /// manifest carrying exactly that lsn describes postings the caller did
    /// not already rebuild, so anything else is discarded.
    pub fn open_with_datatype(
        dir: &Path,
        snapshot_lsn: Option<u64>,
        datatype: VectorDataType,
    ) -> Result<Self> {
        Self::open_with_params(dir, snapshot_lsn, datatype, WeightParams::default())
    }

    /// Open with the space's declared datatype and its affine `Uint8` params.
    pub fn open_with_params(
        dir: &Path,
        snapshot_lsn: Option<u64>,
        datatype: VectorDataType,
        params: WeightParams,
    ) -> Result<Self> {
        Self::open_with_index_type(
            dir,
            snapshot_lsn,
            datatype,
            params,
            SparseIndexType::MutableRam,
        )
    }

    /// Full constructor: datatype, affine params and term-dictionary tier.
    pub fn open_with_index_type(
        dir: &Path,
        snapshot_lsn: Option<u64>,
        datatype: VectorDataType,
        params: WeightParams,
        index_type: SparseIndexType,
    ) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let manifest = crate::storage::snapshot::read::<Manifest>(&dir.join(MANIFEST_FILE))?;
        let encoding = WeightEncoding::from_datatype(datatype);
        // Only a manifest that is current, version-matched and whose segments
        // all load describes postings the caller has not already rebuilt.
        let loaded = match manifest {
            Some(manifest)
                if manifest.version == FORMAT_VERSION && Some(manifest.lsn) == snapshot_lsn =>
            {
                match load_segments(dir, &manifest, &params, index_type) {
                    Ok(segments) => Some((segments, manifest)),
                    Err(error) => {
                        tracing::warn!(
                            error = %error,
                            dir = %dir.display(),
                            "discarding an unreadable postings index; it will be rebuilt"
                        );
                        None
                    }
                }
            }
            _ => None,
        };
        let (segments, restored_encoding, segment_slots) = match loaded {
            Some((segments, manifest)) => (
                segments,
                WeightEncoding::from_tag(manifest.weight_encoding).unwrap_or(encoding),
                if manifest.segment_slots == 0 {
                    SEGMENT_SLOTS
                } else {
                    manifest.segment_slots
                },
            ),
            None => (BTreeMap::new(), encoding, SEGMENT_SLOTS),
        };
        let restored = !segments.is_empty();
        let postings = Self {
            dir: dir.to_path_buf(),
            segment_slots,
            segments: Mutex::new(segments),
            encoding: restored_encoding,
            params,
            index_type,
            restored,
        };
        postings.prune_unlisted()?;
        Ok(postings)
    }

    /// Segment id owning `slot`.
    #[inline]
    fn segment_of(&self, slot: u32) -> u32 {
        slot / self.segment_slots
    }

    /// Filesystem directory of one segment.
    fn seg_dir(&self, seg_id: u32) -> PathBuf {
        self.dir.join(segment_dir_name(seg_id))
    }

    /// Ensure a segment exists, creating its directory lazily on first write.
    /// Returns nothing; callers re-lock the map to borrow the segment.
    fn ensure_segment(&self, seg_id: u32) -> Result<()> {
        let mut segments = self.segments.lock();
        if !segments.contains_key(&seg_id) {
            std::fs::create_dir_all(self.seg_dir(seg_id))?;
            segments.insert(
                seg_id,
                Segment {
                    state: Mutex::new(State {
                        encoding: self.encoding,
                        params: self.params,
                        index_type: self.index_type,
                        ..State::default()
                    }),
                },
            );
        }
        Ok(())
    }

    /// Whether the dictionary came from disk (rather than starting empty).
    pub fn was_restored(&self) -> bool {
        self.restored
    }

    /// Drop orphan files: legacy flat bucket files at the root (the old
    /// per-collection layout) and bucket files inside a segment directory
    /// that its loaded dictionary does not mention.
    fn prune_unlisted(&self) -> Result<()> {
        let known: std::collections::BTreeSet<u32> = self.segments.lock().keys().copied().collect();
        // The top level now holds only the manifest and `seg-*` directories.
        // Remove legacy flat buckets and any segment directory not in the
        // loaded manifest (a discard rebuilds everything from the snapshot).
        for entry in std::fs::read_dir(&self.dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if name == MANIFEST_FILE {
                continue;
            }
            if let Some(stem) = name.strip_prefix("seg-") {
                if let Ok(seg_id) = stem.parse::<u32>() {
                    if !known.contains(&seg_id) {
                        let _ = std::fs::remove_dir_all(entry.path());
                    }
                }
                continue;
            }
            if name.ends_with(".bin") || name.ends_with(".rewrite") {
                let _ = std::fs::remove_file(entry.path());
            }
        }
        // Within each known segment, drop buckets not present in its dictionary.
        for seg_id in &known {
            let listed: Vec<u64> = {
                let segments = self.segments.lock();
                let state = segments.get(seg_id).expect("id from map").state.lock();
                state.lens.keys().map(|bucket| *bucket as u64).collect()
            };
            let dir = self.seg_dir(*seg_id);
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries {
                let entry = entry?;
                let name = entry.file_name();
                let Some(name) = name.to_str() else { continue };
                let Some(stem) = name.strip_suffix(".bin") else {
                    continue;
                };
                let Ok(bucket) = stem.parse::<u64>() else {
                    continue;
                };
                if !listed.contains(&bucket) {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
        Ok(())
    }

    /// Stage one point's postings. Flushes early once the pending window
    /// reaches [`SOFT_FLUSH_BYTES`].
    pub fn index(&self, slot: u32, indices: &[u32], values: &[f32]) -> Result<()> {
        if indices.is_empty() {
            return Ok(());
        }
        let seg_id = self.segment_of(slot);
        self.ensure_segment(seg_id)?;
        let flush = {
            let segments = self.segments.lock();
            let mut state = segments
                .get(&seg_id)
                .expect("segment ensured above")
                .state
                .lock();
            for (index, value) in indices.iter().zip(values.iter()) {
                state.pending.entry(*index).or_default().push(Posting {
                    slot,
                    weight: *value,
                });
            }
            state.pending_bytes += indices.len() * PENDING_POSTING_BYTES;
            state.pending_bytes >= SOFT_FLUSH_BYTES
        };
        if flush {
            self.flush(None)?;
        }
        Ok(())
    }

    /// Differentially replace one slot's postings (K-3a + K-3b).
    ///
    /// `old_indices` are the terms the slot previously carried; `indices` /
    /// `values` are its new terms. Only the symmetric difference is touched:
    /// this slot's posting is removed from every old term and appended to every
    /// new term — O(old nnz + new nnz), never a full re-inversion of the point.
    ///
    /// Two storage tiers are handled:
    /// - **pending**: drop this slot's posting under old terms, clear stale
    ///   pending postings under new terms (replay idempotence), then append the
    ///   authoritative values.
    /// - **flushed records**: append-only, so a stale posting cannot be hidden
    ///   by a slot tombstone when the slot stays live (K-3b). The affected
    ///   buckets are rewritten without this slot at the commit boundary. This
    ///   is why K-3a alone only saves a constant factor under the old "new slot"
    ///   scheme; combined with K-3b it removes the need to re-invert untouched
    ///   spaces entirely.
    ///
    /// Passing `old_indices = &[]` is a safe upsert: it still clears any stale
    /// pending postings for `slot` under each new term before appending.
    pub fn update_slot(
        &self,
        slot: u32,
        old_indices: &[u32],
        indices: &[u32],
        values: &[f32],
    ) -> Result<()> {
        let seg_id = self.segment_of(slot);
        self.ensure_segment(seg_id)?;
        let dir = self.seg_dir(seg_id);
        let flush = {
            let segments = self.segments.lock();
            let mut state = segments
                .get(&seg_id)
                .expect("segment ensured above")
                .state
                .lock();

            // Mmap mode keeps checkpointed terms out of the heap; materialise
            // them so the rewrite/df pass sees the full dictionary.
            state.materialize_dict()?;

            // Physically drop this slot from flushed records of old terms. Only
            // buckets the slot actually appears in are rewritten; untouched
            // spaces/terms are not read at all.
            let mut dirty: Vec<u32> = old_indices
                .iter()
                .filter(|term| {
                    state
                        .dict
                        .get(&bucket_of(**term))
                        .and_then(|terms| terms.get(*term))
                        .is_some()
                })
                .map(|term| bucket_of(*term))
                .collect();
            dirty.sort_unstable();
            dirty.dedup();
            for bucket in dirty {
                state.rewrite_bucket_excluding(&dir, bucket, Some((slot, old_indices)))?;
            }

            let mut removed: usize = 0;
            let mut added: usize = 0;

            // Drop this slot's pending postings under removed terms.
            for term in old_indices {
                if let Some(list) = state.pending.get_mut(term) {
                    let before = list.len();
                    list.retain(|p| p.slot != slot);
                    removed += before - list.len();
                }
                if state.pending.get(term).is_some_and(Vec::is_empty) {
                    state.pending.remove(term);
                }
            }

            // For every new term, clear any stale pending posting for this
            // slot (replay safety) before appending the authoritative value.
            for (index, value) in indices.iter().zip(values.iter()) {
                let list = state.pending.entry(*index).or_default();
                let before = list.len();
                list.retain(|p| p.slot != slot);
                removed += before - list.len();
                list.push(Posting {
                    slot,
                    weight: *value,
                });
                added += 1;
            }
            // Recompute the flushed document-frequency baseline so a removed
            // term loses this slot's count immediately. Pending postings are
            // added separately by `document_frequency()`, so exclude them here.
            refresh_doc_freq_flushed(&mut state)?;
            state.pending_bytes = state
                .pending_bytes
                .saturating_add(added * PENDING_POSTING_BYTES)
                .saturating_sub(removed * PENDING_POSTING_BYTES);
            // Re-publish the mmap dictionary after the rewrite (offsets changed)
            // and drop the materialised heap table so serving stays cold.
            if state.index_type == SparseIndexType::Mmap {
                write_dict_bin(&dir, &state)?;
                state.dict_len = state.dict.values().map(|terms| terms.len()).sum::<usize>() as u32;
                state.dict_map = if state.dict_len == 0 {
                    None
                } else {
                    Some(DictMap::open(&dir.join("dict.bin"), state.dict_len)?)
                };
                state.dict.clear();
            }
            state.pending_bytes >= SOFT_FLUSH_BYTES
        };
        if flush {
            self.flush(None)?;
        }
        Ok(())
    }

    /// Distinct documents known for `term` across all segments: checkpointed
    /// frequencies plus the pending window. Slots are globally unique and
    /// partitioned by segment, so summing segment counts is exact.
    pub fn document_frequency(&self, term: u32) -> usize {
        let segments = self.segments.lock();
        segments
            .values()
            .map(|segment| {
                let state = segment.state.lock();
                let pending = state.pending.get(&term).map_or(0, Vec::len);
                state.doc_freq.get(&term).copied().unwrap_or(0) as usize + pending
            })
            .sum()
    }

    /// Largest document frequency among the query terms.
    #[allow(dead_code)]
    pub fn max_document_frequency(&self, terms: &[u32]) -> usize {
        terms
            .iter()
            .map(|term| self.document_frequency(*term))
            .max()
            .unwrap_or(0)
    }

    /// Stream one term's postings with a reliable upper bound on the next
    /// weight. Used by the top-k pruning path.
    ///
    /// Unlike `visit`, this never materializes the whole posting list: each
    /// checkpointed record is CRC-checked and block-indexed upfront (one small
    /// metadata per 128-entry block) and entries are decoded one block at a
    /// time, merged across records, segments and the pending window in slot
    /// order. Retained allocation is bounded by the block size times the
    /// number of sources instead of scaling with document frequency; the
    /// emitted sequence, skip behavior and remaining-weight bound match the
    /// old materialized cursor exactly.
    pub fn cursor(&self, term: u32) -> PostingCursor {
        struct Source {
            map: Arc<Mmap>,
            start: usize,
            len: usize,
            params: WeightParams,
        }
        // Gather exactly the sources `visit` reads: per-segment pending plus
        // the heap and mapped chains of the already-open bucket. Locks are
        // released before any decode so a hot term never blocks writers.
        let mut pending: Vec<(u32, f32)> = Vec::new();
        let mut sources: Vec<Source> = Vec::new();
        {
            let segments = self.segments.lock();
            for segment in segments.values() {
                let state = segment.state.lock();
                if let Some(list) = state.pending.get(&term) {
                    pending.extend(list.iter().map(|p| (p.slot, p.weight)));
                }
                // Checkpointed chains: heap `dict` in MutableRam mode, mmap
                // binary search in Mmap mode (cold open, no per-term heap
                // entry). In Mmap mode a soft flush appends new chains to
                // the heap `dict` while the older chain still lives in
                // `dict_map`; both must be read. Same gathering as `visit`.
                let mut chains: Vec<Chain> = Vec::new();
                if let Some(heap) = state
                    .dict
                    .get(&bucket_of(term))
                    .and_then(|terms| terms.get(&term))
                {
                    chains.extend_from_slice(heap);
                }
                if state.index_type == SparseIndexType::Mmap {
                    if let Some(chain) = state.dict_map.as_ref().and_then(|m| m.find(term)) {
                        chains.push(chain);
                    }
                }
                if chains.is_empty() {
                    continue;
                }
                let Some(bucket) = state.buckets.get(&bucket_of(term)) else {
                    continue;
                };
                let Some(map) = bucket.map.as_ref() else {
                    continue;
                };
                for chain in &chains {
                    let start = chain.off as usize;
                    let end = start.saturating_add(chain.len as usize);
                    if end > map.len() {
                        tracing::warn!(term, "posting record out of range; skipping");
                        continue;
                    }
                    sources.push(Source {
                        map: Arc::clone(map),
                        start,
                        len: chain.len as usize,
                        params: state.params,
                    });
                }
            }
        }
        let mut streams: Vec<TermStream> = Vec::new();
        if !pending.is_empty() {
            streams.push(TermStream::pending(pending));
        }
        for source in sources {
            match RecordStream::open(source.map, source.start, source.len, source.params) {
                Ok(stream) => streams.push(TermStream::Record(stream)),
                Err(error) => tracing::warn!(term, error = %error, "posting record failed decode; skipping"),
            }
        }
        PostingCursor { streams }
    }

    /// Visit every posting of `term`, both flushed and pending. Pending values
    /// are yielded first; flushed blocks are yielded in their stored (slot
    /// ascending) order.
    pub fn visit(&self, term: u32, mut f: impl FnMut(u32, f32)) {
        let segments = self.segments.lock();
        for segment in segments.values() {
            let state = segment.state.lock();
            if let Some(pending) = state.pending.get(&term) {
                for posting in pending {
                    f(posting.slot, posting.weight);
                }
            }
            // Checkpointed chains: heap `dict` in MutableRam mode, mmap binary
            // search in Mmap mode (cold open, no per-term heap entry). In Mmap
            // mode a soft flush appends new chains to the heap `dict` while the
            // older chain still lives in `dict_map`; both must be read.
            let mut chains: Vec<Chain> = Vec::new();
            if let Some(heap) = state
                .dict
                .get(&bucket_of(term))
                .and_then(|terms| terms.get(&term))
            {
                chains.extend_from_slice(heap);
            }
            if state.index_type == SparseIndexType::Mmap {
                if let Some(chain) = state.dict_map.as_ref().and_then(|m| m.find(term)) {
                    chains.push(chain);
                }
            }
            if chains.is_empty() {
                continue;
            }
            let Some(bucket) = state.buckets.get(&bucket_of(term)) else {
                continue;
            };
            let Some(map) = bucket.map.as_ref() else {
                continue;
            };
            for chain in &chains {
                let start = chain.off as usize;
                let end = start.saturating_add(chain.len as usize);
                if end > map.len() {
                    tracing::warn!(term, "posting record out of range; skipping");
                    continue;
                }
                if let Err(error) = decode_record(&map[start..end], &state.params, &mut f) {
                    tracing::warn!(term, error = %error, "posting record failed decode; skipping");
                }
            }
        }
    }

    /// Append the pending window to the bucket files. `lsn` is `Some` only at
    /// a checkpoint: it is what makes the appended postings durable.
    ///
    /// Every slot is treated as live for document-frequency accounting; use
    /// [`Postings::flush_checkpoint`] from a store that knows its tombstones.
    pub fn flush(&self, lsn: Option<u64>) -> Result<()> {
        self.flush_inner(lsn, None)
    }

    /// Checkpoint flush with the caller's liveness predicate.
    ///
    /// Two things differ from a plain `flush(Some(lsn))`:
    ///
    /// - **df excludes tombstones.** Posting records keep deleted slots (a
    ///   record cannot be edited in place), so summing record counts
    ///   over-reports document frequency and skews both IDF and the
    ///   postings-vs-scan planner. At a checkpoint the store holds the live
    ///   slot table anyway, so df is recomputed over live slots only.
    /// - **chains are merged here, not in the write path.** A term that was
    ///   flushed many times accumulates one record per flush; merging them
    ///   rewrites the whole bucket, so it belongs to the commit point instead
    ///   of a soft flush that a writer is waiting on.
    pub fn flush_checkpoint(&self, lsn: u64, is_live: impl Fn(u32) -> bool) -> Result<()> {
        self.flush_inner(Some(lsn), Some(&is_live))
    }

    fn flush_inner(&self, lsn: Option<u64>, is_live: Option<&dyn Fn(u32) -> bool>) -> Result<()> {
        let seg_ids: Vec<u32> = self.segments.lock().keys().copied().collect();
        for seg_id in &seg_ids {
            let dir = self.seg_dir(*seg_id);
            let segments = self.segments.lock();
            let state = segments.get(seg_id).expect("id from map").state.lock();
            flush_segment(&dir, state)?;
        }
        let Some(lsn) = lsn else {
            return Ok(());
        };
        // A checkpoint merges multi-chain terms, recomputes df per segment and
        // publishes a single manifest aggregating all segments. Compaction
        // renumbers slots, so this recomputation also reclaims dead df.
        let mut snapshot: Vec<(u32, SegmentMeta, u8)> = Vec::new();
        for seg_id in &seg_ids {
            let dir = self.seg_dir(*seg_id);
            let segments = self.segments.lock();
            let segment = segments.get(seg_id).expect("id from map");
            let mut state = segment.state.lock();
            // Mmap mode keeps checkpointed terms out of the heap; materialise
            // them for the checkpoint's merge/df pass, publish a fresh dict.bin,
            // then drop the heap table again so serving stays cold.
            state.materialize_dict()?;
            merge_chains(&dir, &mut state)?;
            match is_live {
                Some(is_live) => refresh_doc_freq_live(&mut state, is_live)?,
                None => refresh_doc_freq(&mut state)?,
            }
            if state.index_type == SparseIndexType::Mmap {
                write_dict_bin(&dir, &state)?;
                state.dict_len = state.dict.values().map(|terms| terms.len()).sum::<usize>() as u32;
                // Reload the mapping so it reflects the just-written file.
                state.dict_map = if state.dict_len == 0 {
                    None
                } else {
                    Some(DictMap::open(&dir.join("dict.bin"), state.dict_len)?)
                };
                // Drop the materialised heap dictionary; pending is drained.
                state.dict.clear();
            }
            snapshot.push((*seg_id, state_to_meta(&state), state.encoding.tag()));
        }
        write_manifest(&self.dir, lsn, self.encoding, self.segment_slots, snapshot)
    }

    /// Bytes the postings occupy on disk plus the pending window.
    pub fn disk_bytes(&self) -> u64 {
        let segments = self.segments.lock();
        segments
            .values()
            .map(|segment| {
                let state = segment.state.lock();
                state.lens.values().sum::<u64>() + state.pending_bytes as u64
            })
            .sum()
    }

    /// Resident bytes: the dictionary plus the pending window.
    pub fn memory_bytes(&self) -> u64 {
        self.disk_bytes()
    }

    /// Number of distinct terms the dictionary knows (summed across segments).
    #[cfg(test)]
    pub fn term_count(&self) -> usize {
        let segments = self.segments.lock();
        segments
            .values()
            .map(|segment| {
                let state = segment.state.lock();
                let heap: usize = state.dict.values().map(|terms| terms.len()).sum();
                heap + state.dict_len as usize
            })
            .sum()
    }

    /// Bytes of term-dictionary header arrays currently memory-mapped (K-1).
    /// Zero in `MutableRam` mode; positive after a cold `Mmap` open.
    #[cfg(test)]
    pub fn mapped_bytes(&self) -> u64 {
        let segments = self.segments.lock();
        segments
            .values()
            .map(|segment| {
                segment
                    .state
                    .lock()
                    .dict_map
                    .as_ref()
                    .map_or(0, |m| m.mapped_bytes())
            })
            .sum()
    }
}

/// Flush one segment's pending window into its bucket files. Extracted from
/// the old single-index flush; identical durability semantics (append only,
/// no rewrite), scoped to one segment directory. Merging a term's accumulated
/// records is deferred to [`merge_chains`] at the checkpoint, so a soft flush
/// never rewrites a bucket while a writer waits.
fn flush_segment(dir: &Path, mut state: parking_lot::MutexGuard<'_, State>) -> Result<()> {
    if state.pending.is_empty() {
        return Ok(());
    }

    let mut by_bucket: BTreeMap<u32, Vec<(u32, Vec<Posting>)>> = BTreeMap::new();
    for (term, postings) in std::mem::take(&mut state.pending) {
        by_bucket
            .entry(bucket_of(term))
            .or_default()
            .push((term, postings));
    }
    state.pending_bytes = 0;

    for (bucket_id, mut records) in by_bucket {
        records.sort_unstable_by_key(|(term, _)| *term);
        if let Err(error) = append_bucket(&mut state, dir, bucket_id, &records) {
            requeue(&mut state, records);
            return Err(error);
        }
    }
    Ok(())
}

/// Merge every term that accumulated more than one record into a single
/// record per term, bucket by bucket. Checkpoint-only: this rewrites whole
/// bucket files, which is affordable once per commit point but not in the
/// middle of a write burst.
///
/// The chain count between two checkpoints is therefore bounded by the number
/// of flushes in that window instead of by a hard cap, and a lookup after a
/// checkpoint reads exactly one record per term and segment.
fn merge_chains(dir: &Path, state: &mut State) -> Result<()> {
    let mut dirty_buckets: Vec<u32> = Vec::new();
    for (bucket_id, terms) in &state.dict {
        if terms.values().any(|chains| chains.len() > 1) {
            dirty_buckets.push(*bucket_id);
        }
    }
    dirty_buckets.sort_unstable();
    for bucket_id in dirty_buckets {
        state.rewrite_bucket_excluding(dir, bucket_id, None)?;
    }
    Ok(())
}

/// Per-block metadata from a record pre-walk: where the block starts, how
/// many entries it holds, the slot chain state around it and its maximum
/// decoded weight. Indexing blocks upfront bounds retained memory to one
/// small metadata per 128-entry block instead of one entry per posting.
#[derive(Debug, Clone, Copy)]
struct BlockMeta {
    /// Byte offset of the block header (`u16 len`, `u8 bits`) in the body.
    off: usize,
    /// Entries in this block.
    len: usize,
    /// Slot preceding this block's first delta (deltas chain across blocks).
    prev_slot: u32,
    /// Maximum decoded weight in this block.
    max_weight: f32,
}

/// Index one record's blocks without retaining entries: verifies the CRC and
/// walks every block with the same checks in the same order as
/// `decode_record`, keeping one small metadata per block. A corrupt record
/// errors so the caller skips it whole, mirroring `visit`.
fn index_record_blocks(
    bytes: &[u8],
    params: &WeightParams,
) -> Result<(WeightEncoding, Vec<BlockMeta>)> {
    #[cfg(test)]
    BODY_READS.with(|cell| cell.set(cell.get() + 1));
    if bytes.len() < RECORD_HEADER + 4 {
        return Err(VectorSearchError::CorruptData(
            "short posting record".into(),
        ));
    }
    let (body, crc_bytes) = bytes.split_at(bytes.len() - 4);
    let expected = u32::from_le_bytes(
        crc_bytes
            .try_into()
            .map_err(|_| VectorSearchError::CorruptData("short posting crc".into()))?,
    );
    if crate::checksum::hash(body) != expected {
        return Err(VectorSearchError::CorruptData(
            "posting crc mismatch".into(),
        ));
    }
    let count = u32::from_le_bytes(
        body[4..8]
            .try_into()
            .map_err(|_| VectorSearchError::CorruptData("short posting count".into()))?,
    ) as usize;
    let encoding = WeightEncoding::from_tag(body[8])?;
    let mut metas = Vec::new();
    let mut pos = RECORD_HEADER;
    let mut seen = 0usize;
    let mut slot = 0u32;
    while seen < count {
        if pos + 3 > body.len() {
            return Err(VectorSearchError::CorruptData(
                "short posting block header".into(),
            ));
        }
        let block_len = u16::from_le_bytes(
            body[pos..pos + 2]
                .try_into()
                .map_err(|_| VectorSearchError::CorruptData("short block len".into()))?,
        ) as usize;
        let block_off = pos;
        pos += 2;
        if block_len == 0 {
            return Err(VectorSearchError::CorruptData("empty posting block".into()));
        }
        let bits = body[pos];
        pos += 1;
        if bits > 32 {
            return Err(VectorSearchError::CorruptData(format!(
                "invalid posting bit width {bits}"
            )));
        }
        let packed_len = (block_len * bits as usize + 7) / 8;
        if pos + packed_len > body.len() {
            return Err(VectorSearchError::CorruptData(
                "short bitpacked block".into(),
            ));
        }
        let packed_base = pos;
        pos += packed_len;
        let weight_bytes = block_len * encoding.size();
        if pos + weight_bytes > body.len() {
            return Err(VectorSearchError::CorruptData("short weight block".into()));
        }
        let weight_base = pos;
        let weight_size = encoding.size();
        let prev_slot = slot;
        let mut max_weight = f32::NEG_INFINITY;
        // Inline LSB-first delta decode, same bit order as the writer: no
        // per-block temporary, so the walk retains only block metadata.
        for i in 0..block_len {
            let mut delta = 0u32;
            let base = i * bits as usize;
            for bit in 0..bits as usize {
                let p = base + bit;
                // `packed_len` was bounds-checked above, so this is in range.
                if body[packed_base + p / 8] & (1 << (p % 8)) != 0 {
                    delta |= 1u32 << bit;
                }
            }
            slot = slot
                .checked_add(delta)
                .ok_or_else(|| VectorSearchError::CorruptData("posting slot overflow".into()))?;
            let chunk = &body[weight_base + i * weight_size..weight_base + (i + 1) * weight_size];
            let weight = encoding.decode_weight(chunk, params)?;
            max_weight = max_weight.max(weight);
        }
        pos += weight_bytes;
        seen += block_len;
        metas.push(BlockMeta {
            off: block_off,
            len: block_len,
            prev_slot,
            max_weight,
        });
    }
    Ok((encoding, metas))
}

/// Decode one indexed block into `out`. The bytes were already validated by
/// the pre-walk and are immutable, so this repeats the same decode and only
/// fails defensively.
fn decode_indexed_block(
    body: &[u8],
    meta: &BlockMeta,
    encoding: WeightEncoding,
    params: &WeightParams,
    out: &mut [(u32, f32)],
) -> Result<usize> {
    let mut pos = meta.off;
    let block_len = u16::from_le_bytes(
        body.get(pos..pos + 2)
            .ok_or_else(|| VectorSearchError::CorruptData("short block len".into()))?
            .try_into()
            .map_err(|_| VectorSearchError::CorruptData("short block len".into()))?,
    ) as usize;
    pos += 2;
    if block_len != meta.len {
        return Err(VectorSearchError::CorruptData(
            "posting block changed under cursor".into(),
        ));
    }
    let bits = *body
        .get(pos)
        .ok_or_else(|| VectorSearchError::CorruptData("short posting block header".into()))?;
    pos += 1;
    if bits > 32 {
        return Err(VectorSearchError::CorruptData(format!(
            "invalid posting bit width {bits}"
        )));
    }
    let packed_len = (block_len * bits as usize + 7) / 8;
    let packed = body
        .get(pos..pos + packed_len)
        .ok_or_else(|| VectorSearchError::CorruptData("short bitpacked block".into()))?;
    pos += packed_len;
    let weight_bytes = block_len * encoding.size();
    let weights = body
        .get(pos..pos + weight_bytes)
        .ok_or_else(|| VectorSearchError::CorruptData("short weight block".into()))?;
    // The writer caps blocks at `BLOCK_SIZE` and the pre-walk validated this
    // record, so a larger block means bytes no encoder produced; staying
    // bounded matters more than streaming the impossible.
    if block_len > out.len() {
        return Err(VectorSearchError::CorruptData(
            "posting block exceeds cursor buffer".into(),
        ));
    }
    let mut slot = meta.prev_slot;
    let weight_size = encoding.size();
    // Same inline LSB-first delta decode as the pre-walk: no temporary.
    for i in 0..block_len {
        let mut delta = 0u32;
        let base = i * bits as usize;
        for bit in 0..bits as usize {
            let p = base + bit;
            if packed[p / 8] & (1 << (p % 8)) != 0 {
                delta |= 1u32 << bit;
            }
        }
        slot = slot
            .checked_add(delta)
            .ok_or_else(|| VectorSearchError::CorruptData("posting slot overflow".into()))?;
        let chunk = &weights[i * weight_size..(i + 1) * weight_size];
        out[i] = (slot, encoding.decode_weight(chunk, params)?);
    }
    Ok(block_len)
}

/// One lazily decoded checkpointed record: blocks indexed upfront, entries
/// decoded one 128-entry block at a time. The bucket mapping is held by `Arc`
/// so the cursor needs no lock while streaming.
struct RecordStream {
    map: Arc<Mmap>,
    start: usize,
    body_len: usize,
    encoding: WeightEncoding,
    params: WeightParams,
    blocks: Vec<BlockMeta>,
    /// Suffix maximum of block maxima from each block onward (raw weights).
    block_suffix_max: Vec<f32>,
    next_block: usize,
    buf: [(u32, f32); BLOCK_SIZE],
    /// Suffix maximum within `buf` from each position onward (raw weights).
    buf_rem_max: [f32; BLOCK_SIZE],
    buf_len: usize,
    buf_pos: usize,
}

impl RecordStream {
    fn open(map: Arc<Mmap>, start: usize, len: usize, params: WeightParams) -> Result<Self> {
        let bytes: &[u8] = &map[start..start + len];
        let body_len = bytes.len().saturating_sub(4);
        let (encoding, blocks) = index_record_blocks(bytes, &params)?;
        let mut block_suffix_max = vec![f32::NEG_INFINITY; blocks.len()];
        let mut running = f32::NEG_INFINITY;
        for (i, meta) in blocks.iter().enumerate().rev() {
            running = running.max(meta.max_weight);
            block_suffix_max[i] = running;
        }
        let mut stream = Self {
            map,
            start,
            body_len,
            encoding,
            params,
            blocks,
            block_suffix_max,
            next_block: 0,
            buf: [(0, 0.0); BLOCK_SIZE],
            buf_rem_max: [f32::NEG_INFINITY; BLOCK_SIZE],
            buf_len: 0,
            buf_pos: 0,
        };
        stream.fill_buf()?;
        Ok(stream)
    }

    fn fill_buf(&mut self) -> Result<()> {
        self.buf_len = 0;
        self.buf_pos = 0;
        if self.next_block >= self.blocks.len() {
            return Ok(());
        }
        let meta = self.blocks[self.next_block];
        let body: &[u8] = &self.map[self.start..self.start + self.body_len];
        let n = decode_indexed_block(body, &meta, self.encoding, &self.params, &mut self.buf)?;
        self.next_block += 1;
        let mut running = f32::NEG_INFINITY;
        for i in (0..n).rev() {
            running = running.max(self.buf[i].1);
            self.buf_rem_max[i] = running;
        }
        self.buf_len = n;
        Ok(())
    }

    fn head(&self) -> Option<(u32, f32)> {
        if self.buf_pos < self.buf_len {
            Some(self.buf[self.buf_pos])
        } else {
            None
        }
    }

    fn advance(&mut self) {
        if self.buf_pos < self.buf_len {
            self.buf_pos += 1;
        }
        if self.buf_pos >= self.buf_len {
            // Blocks were validated upfront and bytes are immutable, so a
            // decode failure here is impossible; exhaust defensively.
            self.fill_buf().unwrap_or_else(|_| {
                self.next_block = self.blocks.len();
            });
        }
    }

    /// Raw maximum weight over everything not yet emitted.
    fn remaining_max(&self) -> f32 {
        let mut best = f32::NEG_INFINITY;
        if self.buf_pos < self.buf_len {
            best = best.max(self.buf_rem_max[self.buf_pos]);
        }
        if self.next_block < self.block_suffix_max.len() {
            best = best.max(self.block_suffix_max[self.next_block]);
        }
        best
    }

    fn skip_to(&mut self, id: u32) {
        // Linear block walk: blocks and in-block slots are ascending, so
        // draining entries below `id` block by block always lands on the
        // first slot >= `id`, including duplicates spanning blocks.
        loop {
            if self.buf_pos >= self.buf_len {
                if self.next_block >= self.blocks.len() {
                    return;
                }
                if self.fill_buf().is_err() {
                    self.next_block = self.blocks.len();
                    return;
                }
                if self.buf_len == 0 {
                    return;
                }
            }
            while self.buf_pos < self.buf_len && self.buf[self.buf_pos].0 < id {
                self.buf_pos += 1;
            }
            if self.buf_pos < self.buf_len {
                return;
            }
            // Buffer drained without reaching `id`: decode the next block.
        }
    }

    fn remaining_len(&self) -> usize {
        let mut n = self.buf_len.saturating_sub(self.buf_pos);
        for meta in self.blocks.iter().skip(self.next_block) {
            n += meta.len;
        }
        n
    }
}

/// The pending window of one term: small and transient, so it stays a sorted
/// vector with a suffix-maximum array instead of block streaming.
struct PendingStream {
    entries: Vec<(u32, f32)>,
    suffix_max: Vec<f32>,
    pos: usize,
}

impl PendingStream {
    fn new(mut entries: Vec<(u32, f32)>) -> Self {
        entries.sort_unstable_by_key(|(slot, _)| *slot);
        let mut suffix_max = vec![f32::NEG_INFINITY; entries.len()];
        let mut running = f32::NEG_INFINITY;
        for (i, entry) in entries.iter().enumerate().rev() {
            running = running.max(entry.1);
            suffix_max[i] = running;
        }
        Self {
            entries,
            suffix_max,
            pos: 0,
        }
    }

    fn head(&self) -> Option<(u32, f32)> {
        self.entries.get(self.pos).copied()
    }

    fn advance(&mut self) {
        if self.pos < self.entries.len() {
            self.pos += 1;
        }
    }

    fn remaining_max(&self) -> f32 {
        self.suffix_max.get(self.pos).copied().unwrap_or(f32::NEG_INFINITY)
    }

    fn skip_to(&mut self, id: u32) {
        while self.pos < self.entries.len() && self.entries[self.pos].0 < id {
            self.pos += 1;
        }
    }
}

/// One ascending source inside a term cursor.
enum TermStream {
    Pending(PendingStream),
    Record(RecordStream),
}

impl TermStream {
    fn pending(entries: Vec<(u32, f32)>) -> Self {
        Self::Pending(PendingStream::new(entries))
    }

    fn head(&self) -> Option<(u32, f32)> {
        match self {
            Self::Pending(stream) => stream.head(),
            Self::Record(stream) => stream.head(),
        }
    }

    fn advance(&mut self) {
        match self {
            Self::Pending(stream) => stream.advance(),
            Self::Record(stream) => stream.advance(),
        }
    }

    fn remaining_max(&self) -> f32 {
        match self {
            Self::Pending(stream) => stream.remaining_max(),
            Self::Record(stream) => stream.remaining_max(),
        }
    }

    fn skip_to(&mut self, id: u32) {
        match self {
            Self::Pending(stream) => stream.skip_to(id),
            Self::Record(stream) => stream.skip_to(id),
        }
    }

    fn remaining_len(&self) -> usize {
        match self {
            Self::Pending(stream) => stream.entries.len().saturating_sub(stream.pos),
            Self::Record(stream) => stream.remaining_len(),
        }
    }

    fn exhausted(&self) -> bool {
        self.head().is_none()
    }
}

/// A streaming posting list with a cursor for top-k traversal.
///
/// Entries are yielded in ascending slot order across the pending window and
/// every checkpointed record; duplicates (same slot in several sources) are
/// emitted once per occurrence, exactly as the old materialized scan did.
pub struct PostingCursor {
    streams: Vec<TermStream>,
}

impl PostingCursor {
    /// Skip to the first posting with slot >= `id`.
    #[allow(dead_code)]
    pub fn skip_to(&mut self, id: u32) {
        for stream in &mut self.streams {
            stream.skip_to(id);
        }
    }

    /// Next `(slot, weight)` in ascending slot order.
    pub fn next(&mut self) -> Option<(u32, f32)> {
        let mut best: Option<usize> = None;
        for (i, stream) in self.streams.iter().enumerate() {
            match (stream.head(), best) {
                (Some(_), None) => best = Some(i),
                (Some((slot, _)), Some(b)) => {
                    if slot < self.streams[b].head().map_or(u32::MAX, |(s, _)| s) {
                        best = Some(i);
                    }
                }
                _ => {}
            }
        }
        let i = best?;
        let item = self.streams[i].head();
        self.streams[i].advance();
        item
    }

    /// Reliable upper bound on the weight of any remaining posting. Stored
    /// weights are exact after decode (F16 is rounded once at write time), so
    /// this bound is safe for pruning. Matches the old suffix-maximum bound:
    /// the global floor stays 0.0, so an all-negative remainder still
    /// reports 0.0 exactly as before.
    pub fn max_next_weight(&self) -> f32 {
        let mut best = f32::NEG_INFINITY;
        for stream in &self.streams {
            best = best.max(stream.remaining_max());
        }
        if best == f32::NEG_INFINITY {
            0.0
        } else {
            best.max(0.0)
        }
    }

    /// Remaining posting count.
    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.streams.iter().map(|stream| stream.remaining_len()).sum()
    }

    /// Whether no postings remain.
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.streams.iter().all(|stream| stream.exhausted())
    }
}

impl State {
    /// Load the mmap'd dictionary back into the heap table. Called only at a
    /// checkpoint (merge/df/write); serving reads use `dict_map` directly.
    fn materialize_dict(&mut self) -> Result<()> {
        if self.index_type != SparseIndexType::Mmap {
            return Ok(());
        }
        if let Some(map) = self.dict_map.as_ref() {
            for (term, chain) in map.entries() {
                self.dict
                    .entry(bucket_of(term))
                    .or_default()
                    .insert(term, vec![chain]);
            }
        }
        Ok(())
    }

    fn open_bucket(&mut self, dir: &Path, bucket_id: u32) -> Result<&mut Bucket> {
        if !self.buckets.contains_key(&bucket_id) {
            let len = self.lens.get(&bucket_id).copied().unwrap_or(0);
            let bucket = Bucket::open(&bucket_path(dir, bucket_id), len)?;
            self.buckets.insert(bucket_id, bucket);
        }
        Ok(self
            .buckets
            .get_mut(&bucket_id)
            .expect("bucket opened above"))
    }

    /// Collapse one bucket into a single compressed record per term.
    ///
    /// `exclude`, when `Some((slot, terms))`, drops this slot's posting only
    /// from the listed terms (the symmetric difference of an in-place patch).
    /// This is the K-3b case: the slot stays live, so a stale posting cannot be
    /// hidden by a tombstone and must be physically removed from the record.
    /// Other terms sharing the bucket are left untouched.
    fn rewrite_bucket_excluding(
        &mut self,
        dir: &Path,
        bucket_id: u32,
        exclude: Option<(u32, &[u32])>,
    ) -> Result<()> {
        let merged: BTreeMap<u32, Vec<Posting>> = {
            let Some(terms) = self.dict.get(&bucket_id) else {
                return Ok(());
            };
            let Some(bucket) = self.buckets.get(&bucket_id) else {
                return Ok(());
            };
            let Some(map) = bucket.map.as_ref() else {
                return Ok(());
            };
            let mut merged: BTreeMap<u32, Vec<Posting>> = BTreeMap::new();
            for (term, chains) in terms {
                let mut postings = Vec::new();
                for chain in chains {
                    let start = chain.off as usize;
                    let end = start.saturating_add(chain.len as usize);
                    if end > map.len() {
                        return Err(VectorSearchError::CorruptData(format!(
                            "posting record for term {term} out of range"
                        )));
                    }
                    decode_record(&map[start..end], &self.params, &mut |slot, weight| {
                        let drop = exclude
                            .map(|(target, terms)| slot == target && terms.contains(term))
                            .unwrap_or(false);
                        if !drop {
                            postings.push(Posting { slot, weight })
                        }
                    })?;
                }
                merged.insert(*term, postings);
            }
            merged
        };
        if merged.is_empty() {
            return Ok(());
        }

        let mut buffer = Vec::new();
        let mut placed: Vec<(u32, Chain)> = Vec::with_capacity(merged.len());
        for (term, postings) in &merged {
            let record = encode_record(*term, postings, self.encoding, &self.params)?;
            placed.push((
                *term,
                Chain {
                    off: buffer.len() as u32,
                    len: record.len() as u32,
                    count: postings.len() as u32,
                },
            ));
            buffer.extend_from_slice(&record);
        }

        // Publish through a temporary file and a rename so a crash leaves
        // either the old bucket or the new one.
        let tmp = dir.join(format!("{bucket_id:010}.rewrite"));
        {
            let mut file = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&tmp)?;
            std::io::Write::write_all(&mut file, &buffer)?;
            file.sync_all()?;
        }
        std::fs::rename(&tmp, bucket_path(dir, bucket_id))?;
        File::open(dir)?.sync_all()?;

        let bucket = self.buckets.get_mut(&bucket_id).expect("bucket present");
        bucket.file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(bucket_path(dir, bucket_id))?;
        bucket.len = buffer.len() as u64;
        bucket.remap()?;
        self.lens.insert(bucket_id, bucket.len);
        let terms = self.dict.get_mut(&bucket_id).expect("terms present");
        for (term, chain) in placed {
            terms.insert(term, vec![chain]);
        }
        Ok(())
    }
}

/// Append one bucket's records and register their chains.
fn append_bucket(
    state: &mut State,
    dir: &Path,
    bucket_id: u32,
    records: &[(u32, Vec<Posting>)],
) -> Result<()> {
    let mut buffer = Vec::new();
    let mut placed: Vec<(u32, Chain)> = Vec::with_capacity(records.len());
    for (term, postings) in records {
        let record = encode_record(*term, postings, state.encoding, &state.params)?;
        placed.push((
            *term,
            Chain {
                off: buffer.len() as u32,
                len: record.len() as u32,
                count: postings.len() as u32,
            },
        ));
        buffer.extend_from_slice(&record);
    }

    let base = {
        let bucket = state.open_bucket(dir, bucket_id)?;
        let base = bucket.len;
        if base + buffer.len() as u64 > u32::MAX as u64 {
            return Err(VectorSearchError::Internal(format!(
                "posting bucket {bucket_id} would exceed 4 GiB"
            )));
        }
        write_all_at(&bucket.file, &buffer, base)?;
        bucket.len = base + buffer.len() as u64;
        bucket.file.sync_all()?;
        bucket.remap()?;
        base
    };
    state.lens.insert(bucket_id, base + buffer.len() as u64);

    let terms = state.dict.entry(bucket_id).or_default();
    for (term, chain) in placed {
        terms.entry(term).or_default().push(Chain {
            off: base as u32 + chain.off,
            len: chain.len,
            count: chain.count,
        });
    }
    Ok(())
}

/// Recompute per-term distinct document counts from flushed and pending
/// postings, counting every slot (tests, and callers without a live table).
/// Checkpoint-only.
fn refresh_doc_freq(state: &mut State) -> Result<()> {
    refresh_doc_freq_with(state, &|_| true)
}

/// Recompute `doc_freq` from flushed records only, ignoring the pending
/// window. Used after an in-place `update_slot` rewrites records: `doc_freq`
/// is the flushed checkpoint value and `document_frequency()` adds pending on
/// top, so counting pending here would double-count it.
fn refresh_doc_freq_flushed(state: &mut State) -> Result<()> {
    let mut docs: HashMap<u32, HashSet<u32>> = HashMap::new();
    for (bucket_id, terms) in &state.dict {
        let Some(bucket) = state.buckets.get(bucket_id) else {
            continue;
        };
        let Some(map) = bucket.map.as_ref() else {
            continue;
        };
        for (term, chains) in terms {
            let set = docs.entry(*term).or_default();
            for chain in chains {
                let start = chain.off as usize;
                let end = start.saturating_add(chain.len as usize);
                if end > map.len() {
                    return Err(VectorSearchError::CorruptData(format!(
                        "posting record for term {term} lies beyond its bucket"
                    )));
                }
                decode_record(&map[start..end], &state.params, &mut |slot, _| {
                    set.insert(slot);
                })?;
            }
        }
    }
    state.doc_freq = docs
        .into_iter()
        .filter(|(_, slots)| !slots.is_empty())
        .map(|(term, slots)| (term, slots.len() as u32))
        .collect();
    Ok(())
}

/// Same as [`refresh_doc_freq`], but only counts slots the caller still
/// serves. Deleted points keep their postings, so a df that includes them
/// understates IDF and biases the planner towards the posting path.
fn refresh_doc_freq_live(state: &mut State, is_live: &dyn Fn(u32) -> bool) -> Result<()> {
    refresh_doc_freq_with(state, is_live)
}

fn refresh_doc_freq_with(state: &mut State, is_live: &dyn Fn(u32) -> bool) -> Result<()> {
    let mut docs: HashMap<u32, HashSet<u32>> = HashMap::new();
    for (term, postings) in &state.pending {
        let set = docs.entry(*term).or_default();
        for posting in postings {
            if is_live(posting.slot) {
                set.insert(posting.slot);
            }
        }
    }
    for (bucket_id, terms) in &state.dict {
        let Some(bucket) = state.buckets.get(bucket_id) else {
            continue;
        };
        let Some(map) = bucket.map.as_ref() else {
            continue;
        };
        for (term, chains) in terms {
            let set = docs.entry(*term).or_default();
            for chain in chains {
                let start = chain.off as usize;
                let end = start.saturating_add(chain.len as usize);
                if end > map.len() {
                    return Err(VectorSearchError::CorruptData(format!(
                        "posting record for term {term} lies beyond its bucket"
                    )));
                }
                decode_record(&map[start..end], &state.params, &mut |slot, _| {
                    if is_live(slot) {
                        set.insert(slot);
                    }
                })?;
            }
        }
    }
    state.doc_freq = docs
        .into_iter()
        .filter(|(_, slots)| !slots.is_empty())
        .map(|(term, slots)| (term, slots.len() as u32))
        .collect();
    Ok(())
}

/// Build the persisted dictionary of one segment from its in-memory state.
fn state_to_meta(state: &State) -> SegmentMeta {
    // In Mmap mode the term dictionary is published via dict.bin; the heap
    // `dict` holds only pending deltas, so the manifest's JSON term table is
    // intentionally empty and `dict_len` records the mmap entry count.
    let (terms, dict_len) = match state.index_type {
        SparseIndexType::Mmap => (Vec::new(), state.dict_len),
        SparseIndexType::MutableRam => (
            state
                .dict
                .iter()
                .map(|(bucket, terms)| {
                    (
                        *bucket,
                        terms
                            .iter()
                            .map(|(term, chains)| (*term, chains.clone()))
                            .collect::<Vec<_>>(),
                    )
                })
                .collect(),
            0,
        ),
    };
    let index_type = match state.index_type {
        SparseIndexType::MutableRam => 0,
        SparseIndexType::Mmap => 1,
    };
    SegmentMeta {
        buckets: state
            .lens
            .iter()
            .map(|(bucket, len)| (*bucket, *len))
            .collect(),
        terms,
        doc_freq: state
            .doc_freq
            .iter()
            .map(|(term, count)| (*term, *count))
            .collect(),
        dict_len,
        index_type,
    }
}

/// Persist one segment's term dictionary as a fixed-width, term-sorted header
/// array (`dict.bin`). Written at the checkpoint commit point, after chains
/// are merged, from the authoritative heap `dict`. In Mmap mode `open` maps
/// this file and never materialises a per-term heap entry.
fn write_dict_bin(dir: &Path, state: &State) -> Result<()> {
    let mut entries: Vec<(u32, Chain)> = Vec::new();
    for (bucket, terms) in &state.dict {
        let _ = bucket;
        for (term, chains) in terms {
            // After merge_chains each term has exactly one chain; take the
            // last if more than one (all are equivalent positions).
            if let Some(chain) = chains.last() {
                entries.push((*term, *chain));
            }
        }
    }
    entries.sort_unstable_by_key(|(term, _)| *term);
    let mut bytes = Vec::with_capacity(entries.len() * DICT_ENTRY_BYTES);
    for (term, chain) in entries {
        bytes.extend_from_slice(
            &DictEntry {
                term,
                off: chain.off,
                len: chain.len,
                count: chain.count,
            }
            .encode(),
        );
    }
    let path = dir.join("dict.bin");
    let tmp = dir.join("dict.bin.rewrite");
    {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp)?;
        std::io::Write::write_all(&mut file, &bytes)?;
        file.sync_all()?;
    }
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

fn write_manifest(
    dir: &Path,
    lsn: u64,
    encoding: WeightEncoding,
    segment_slots: u32,
    snapshot: Vec<(u32, SegmentMeta, u8)>,
) -> Result<()> {
    // A segment with no dictionary is omitted; it will be lazily recreated on
    // the first write. Keep ordering deterministic for reproducible files.
    let mut segments = snapshot;
    segments.sort_unstable_by_key(|(seg_id, _, _)| *seg_id);
    let segments = segments
        .into_iter()
        .filter(|(_, meta, _)| !meta.buckets.is_empty() || !meta.doc_freq.is_empty())
        .map(|(seg_id, meta, _)| (seg_id, meta))
        .collect();
    let manifest = Manifest {
        version: FORMAT_VERSION,
        lsn,
        weight_encoding: encoding.tag(),
        segment_slots,
        segments,
    };
    crate::storage::snapshot::write(&dir.join(MANIFEST_FILE), &manifest)
}

/// Restore one segment's state from its persisted dictionary and directory.
fn load_segment_state(
    dir: &Path,
    meta: SegmentMeta,
    encoding: WeightEncoding,
    params: &WeightParams,
    index_type: SparseIndexType,
) -> Result<State> {
    // A segment written by a different tier is derived data we cannot safely
    // reinterpret; fail the whole load so `open` rebuilds it from the snapshot.
    let written = match meta.index_type {
        0 => SparseIndexType::MutableRam,
        1 => SparseIndexType::Mmap,
        _ => {
            return Err(VectorSearchError::CorruptData(
                "unknown sparse index tier in postings manifest".to_string(),
            ))
        }
    };
    if written != index_type {
        return Err(VectorSearchError::CorruptData(format!(
            "postings segment was written as {} but requested {}",
            written.as_name(),
            index_type.as_name()
        )));
    }
    let mut state = State::default();
    state.encoding = encoding;
    state.params = *params;
    state.index_type = index_type;
    for (bucket_id, len) in &meta.buckets {
        if *len == 0 {
            continue;
        }
        let bucket = Bucket::open(&bucket_path(dir, *bucket_id), *len)?;
        state.buckets.insert(*bucket_id, bucket);
        state.lens.insert(*bucket_id, *len);
    }
    match index_type {
        SparseIndexType::MutableRam => {
            for (bucket_id, terms) in meta.terms {
                let len = state.lens.get(&bucket_id).copied().unwrap_or(0);
                let mut entries = HashMap::with_capacity(terms.len());
                for (term, chains) in terms {
                    for chain in &chains {
                        let end = chain.off as u64 + chain.len as u64;
                        if end > len {
                            return Err(VectorSearchError::CorruptData(format!(
                                "posting record for term {term} lies beyond its bucket"
                            )));
                        }
                    }
                    entries.insert(term, chains);
                }
                state.dict.insert(bucket_id, entries);
            }
        }
        SparseIndexType::Mmap => {
            // Cold open: map the fixed-width dictionary, keep no per-term heap
            // entry. The bucket bodies are mapped lazily by `Bucket::open` above
            // only via their length — `map_file` maps them, but the dictionary
            // itself is never expanded into a HashMap.
            state.dict_len = meta.dict_len;
            state.dict_map = if meta.dict_len == 0 {
                None
            } else {
                Some(DictMap::open(&dir.join("dict.bin"), meta.dict_len)?)
            };
        }
    }
    state.doc_freq = meta.doc_freq.into_iter().collect();
    Ok(state)
}

/// Restore every segment recorded in the top-level manifest. Any bad segment
/// fails the whole load so `open` discards all of them and rebuilds from the
/// authoritative snapshot — postings are derived data.
fn load_segments(
    dir: &Path,
    manifest: &Manifest,
    params: &WeightParams,
    index_type: SparseIndexType,
) -> Result<BTreeMap<u32, Segment>> {
    let encoding = WeightEncoding::from_tag(manifest.weight_encoding)?;
    let mut segments = BTreeMap::new();
    for (seg_id, meta) in &manifest.segments {
        let seg_dir = dir.join(segment_dir_name(*seg_id));
        let state = load_segment_state(
            &seg_dir,
            SegmentMeta::clone(meta),
            encoding,
            params,
            index_type,
        )?;
        segments.insert(
            *seg_id,
            Segment {
                state: Mutex::new(state),
            },
        );
    }
    Ok(segments)
}

/// Put unflushed records back after a failed append.
fn requeue(state: &mut State, records: Vec<(u32, Vec<Posting>)>) {
    for (term, postings) in records {
        state.pending_bytes += postings.len() * PENDING_POSTING_BYTES;
        state.pending.entry(term).or_default().extend(postings);
    }
}

fn bucket_of(term: u32) -> u32 {
    term >> BUCKET_SHIFT
}

fn bucket_path(dir: &Path, bucket_id: u32) -> PathBuf {
    dir.join(format!("{bucket_id:010}.bin"))
}

fn map_file(file: &File, len: u64) -> Result<Option<Arc<Mmap>>> {
    if len == 0 {
        return Ok(None);
    }
    let map = unsafe { MmapOptions::new().len(len as usize).map(file)? };
    Ok(Some(Arc::new(map)))
}

/// Bit width needed to represent `max` (0 when max == 0).
fn bit_width(max: u32) -> u8 {
    if max == 0 {
        0
    } else {
        (32 - max.leading_zeros()) as u8
    }
}

/// LSB-first bitpacking of non-negative deltas.
fn pack_deltas(values: &[u32], bits: u8) -> Vec<u8> {
    if bits == 0 || values.is_empty() {
        return Vec::new();
    }
    let total_bits = values.len() * bits as usize;
    let mut out = vec![0u8; (total_bits + 7) / 8];
    for (i, &value) in values.iter().enumerate() {
        let base = i * bits as usize;
        for bit in 0..bits as usize {
            if (value >> bit) & 1 != 0 {
                let pos = base + bit;
                out[pos / 8] |= 1 << (pos % 8);
            }
        }
    }
    out
}

fn unpack_deltas(bytes: &[u8], n: usize, bits: u8) -> Result<Vec<u32>> {
    if bits == 0 {
        return Ok(vec![0u32; n]);
    }
    let total_bits = n
        .checked_mul(bits as usize)
        .ok_or_else(|| VectorSearchError::CorruptData("posting block bit count overflow".into()))?;
    let needed = (total_bits + 7) / 8;
    if bytes.len() < needed {
        return Err(VectorSearchError::CorruptData(format!(
            "short bitpacked block: need {needed} bytes, have {}",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let base = i * bits as usize;
        let mut value = 0u32;
        for bit in 0..bits as usize {
            let pos = base + bit;
            if bytes[pos / 8] & (1 << (pos % 8)) != 0 {
                value |= 1u32 << bit;
            }
        }
        out.push(value);
    }
    Ok(out)
}

/// Encode one term's posting list into a self-describing CRC-protected record.
fn encode_record(
    term: u32,
    postings: &[Posting],
    encoding: WeightEncoding,
    params: &WeightParams,
) -> Result<Vec<u8>> {
    let mut sorted = postings.to_vec();
    sorted.sort_unstable_by_key(|p| p.slot);
    let mut out = Vec::with_capacity(RECORD_HEADER + postings.len() * 4);
    out.extend_from_slice(&term.to_le_bytes());
    out.extend_from_slice(&(sorted.len() as u32).to_le_bytes());
    out.push(encoding.tag());
    out.push(0);

    let mut prev_slot = 0u32;
    for block in sorted.chunks(BLOCK_SIZE) {
        let mut deltas = Vec::with_capacity(block.len());
        for posting in block {
            deltas.push(posting.slot - prev_slot);
            prev_slot = posting.slot;
        }
        let width = bit_width(deltas.iter().copied().max().unwrap_or(0));
        out.extend_from_slice(&(block.len() as u16).to_le_bytes());
        out.push(width);
        out.extend_from_slice(&pack_deltas(&deltas, width));
        for posting in block {
            encoding.encode_weight(posting.weight, params, &mut out);
        }
    }

    let crc = crate::checksum::hash(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(out)
}

/// Decode one record, invoking `f` for every `(slot, weight)`. The CRC is
/// verified first; a mismatch rejects the whole record.
fn decode_record(bytes: &[u8], params: &WeightParams, f: &mut impl FnMut(u32, f32)) -> Result<()> {
    #[cfg(test)]
    BODY_READS.with(|cell| cell.set(cell.get() + 1));
    if bytes.len() < RECORD_HEADER + 4 {
        return Err(VectorSearchError::CorruptData(
            "short posting record".into(),
        ));
    }
    let (body, crc_bytes) = bytes.split_at(bytes.len() - 4);
    let expected = u32::from_le_bytes(
        crc_bytes
            .try_into()
            .map_err(|_| VectorSearchError::CorruptData("short posting crc".into()))?,
    );
    if crate::checksum::hash(body) != expected {
        return Err(VectorSearchError::CorruptData(
            "posting crc mismatch".into(),
        ));
    }

    let count = u32::from_le_bytes(
        body[4..8]
            .try_into()
            .map_err(|_| VectorSearchError::CorruptData("short posting count".into()))?,
    ) as usize;
    let encoding = WeightEncoding::from_tag(body[8])?;
    let mut pos = RECORD_HEADER;
    let mut seen = 0usize;
    let mut slot = 0u32;
    while seen < count {
        if pos + 3 > body.len() {
            return Err(VectorSearchError::CorruptData(
                "short posting block header".into(),
            ));
        }
        let block_len = u16::from_le_bytes(
            body[pos..pos + 2]
                .try_into()
                .map_err(|_| VectorSearchError::CorruptData("short block len".into()))?,
        ) as usize;
        pos += 2;
        if block_len == 0 {
            return Err(VectorSearchError::CorruptData("empty posting block".into()));
        }
        let bits = body[pos];
        pos += 1;
        if bits > 32 {
            return Err(VectorSearchError::CorruptData(format!(
                "invalid posting bit width {bits}"
            )));
        }
        let packed_len = (block_len * bits as usize + 7) / 8;
        if pos + packed_len > body.len() {
            return Err(VectorSearchError::CorruptData(
                "short bitpacked block".into(),
            ));
        }
        let deltas = unpack_deltas(&body[pos..pos + packed_len], block_len, bits)?;
        pos += packed_len;
        let weight_bytes = block_len * encoding.size();
        if pos + weight_bytes > body.len() {
            return Err(VectorSearchError::CorruptData("short weight block".into()));
        }
        for (delta, chunk) in deltas
            .iter()
            .zip(body[pos..pos + weight_bytes].chunks_exact(encoding.size()))
        {
            slot = slot
                .checked_add(*delta)
                .ok_or_else(|| VectorSearchError::CorruptData("posting slot overflow".into()))?;
            f(slot, encoding.decode_weight(chunk, params)?);
        }
        pos += weight_bytes;
        seen += block_len;
    }
    Ok(())
}

#[cfg(unix)]
fn write_all_at(file: &File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.write_all_at(buf, offset)
}

#[cfg(not(unix))]
fn write_all_at(file: &File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    let mut handle = file;
    handle.seek(SeekFrom::Start(offset))?;
    handle.write_all(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn open(dir: &Path, lsn: Option<u64>) -> Postings {
        Postings::open(dir, lsn).unwrap()
    }

    fn collect(postings: &Postings, term: u32) -> Vec<(u32, f32)> {
        let mut out = Vec::new();
        postings.visit(term, |slot, weight| out.push((slot, weight)));
        out
    }

    #[test]
    fn pending_postings_are_visible_before_a_flush() {
        let dir = tempfile::tempdir().unwrap();
        let postings = open(dir.path(), None);
        postings.index(0, &[5, 9], &[0.5, 1.5]).unwrap();
        assert_eq!(postings.document_frequency(5), 1);
        assert_eq!(postings.max_document_frequency(&[5, 9, 11]), 1);
        assert_eq!(collect(&postings, 5), vec![(0, 0.5)]);
        assert_eq!(collect(&postings, 9), vec![(0, 1.5)]);
        assert!(collect(&postings, 11).is_empty());
    }

    #[test]
    fn a_checkpointed_index_reopens_without_rebuilding() {
        let dir = tempfile::tempdir().unwrap();
        {
            let postings = open(dir.path(), None);
            postings.index(3, &[1, 2], &[0.25, 0.75]).unwrap();
            postings.index(4, &[2], &[1.0]).unwrap();
            postings.flush(Some(7)).unwrap();
        }
        let reopened = open(dir.path(), Some(7));
        assert_eq!(reopened.term_count(), 2);
        assert_eq!(collect(&reopened, 2), vec![(3, 0.75), (4, 1.0)]);
        assert_eq!(reopened.document_frequency(1), 1);
        assert_eq!(reopened.document_frequency(2), 2);
    }

    #[test]
    fn a_stale_manifest_discards_the_postings() {
        let dir = tempfile::tempdir().unwrap();
        {
            let postings = open(dir.path(), None);
            postings.index(3, &[1], &[0.25]).unwrap();
            postings.flush(Some(7)).unwrap();
        }
        let reopened = open(dir.path(), Some(6));
        assert_eq!(reopened.term_count(), 0);
        assert_eq!(reopened.document_frequency(1), 0);
        assert!(collect(&reopened, 1).is_empty());
        assert_eq!(
            std::fs::read_dir(dir.path()).unwrap().count(),
            1,
            "only the manifest may survive a discard"
        );
    }

    #[test]
    fn a_soft_flush_keeps_the_last_checkpoint_as_the_durable_point() {
        let dir = tempfile::tempdir().unwrap();
        {
            let postings = open(dir.path(), None);
            postings.index(1, &[1], &[1.0]).unwrap();
            postings.flush(Some(4)).unwrap();
            postings.index(2, &[1], &[2.0]).unwrap();
            postings.flush(None).unwrap();
            assert_eq!(postings.document_frequency(1), 1);
        }
        let reopened = open(dir.path(), Some(4));
        assert_eq!(
            collect(&reopened, 1),
            vec![(1, 1.0)],
            "postings appended after the checkpoint are not durable"
        );
    }

    #[test]
    fn terms_are_spread_over_buckets() {
        let dir = tempfile::tempdir().unwrap();
        let postings = open(dir.path(), None);
        let terms = [0u32, 1, (1 << BUCKET_SHIFT) - 1, 1 << BUCKET_SHIFT, 1 << 30];
        for (i, term) in terms.iter().enumerate() {
            postings
                .index(i as u32, std::slice::from_ref(term), &[1.0])
                .unwrap();
        }
        postings.flush(Some(1)).unwrap();
        // All test slots (0..5) live in segment 0; the three distinct terms
        // map to three distinct buckets inside that segment directory.
        let seg_dir = dir.path().join(segment_dir_name(0));
        let files = std::fs::read_dir(&seg_dir)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_name().to_str().unwrap_or("").ends_with(".bin"))
            .count();
        assert_eq!(files, 3);
        for (i, term) in terms.iter().enumerate() {
            assert_eq!(collect(&postings, *term), vec![(i as u32, 1.0)]);
        }
    }

    #[test]
    fn repeated_flushes_collapse_into_one_record_per_term() {
        let dir = tempfile::tempdir().unwrap();
        let postings = open(dir.path(), None);
        const FLUSHES: u32 = 12;
        for round in 0..FLUSHES {
            postings.index(round, &[7], &[1.0]).unwrap();
            postings.flush(None).unwrap();
        }
        // A soft flush only appends: the term keeps one chain per flush, and
        // nothing is rewritten while a writer may be waiting.
        {
            let segments = postings.segments.lock();
            let state = segments.get(&0).expect("segment 0").state.lock();
            let chains = state.dict.get(&bucket_of(7)).unwrap().get(&7).unwrap();
            assert_eq!(chains.len(), FLUSHES as usize, "soft flushes append only");
        }
        postings.flush(Some(1)).unwrap();
        {
            let segments = postings.segments.lock();
            let state = segments.get(&0).expect("segment 0").state.lock();
            let chains = state.dict.get(&bucket_of(7)).unwrap().get(&7).unwrap();
            assert_eq!(chains.len(), 1, "checkpoint merges the chains: {chains:?}");
        }
        let weights: Vec<u32> = collect(&postings, 7).into_iter().map(|(s, _)| s).collect();
        assert_eq!(weights.len(), FLUSHES as usize);
        assert_eq!(weights, (0..FLUSHES).collect::<Vec<_>>());
    }

    #[test]
    fn live_predicate_excludes_tombstoned_slots_from_document_frequency() {
        let dir = tempfile::tempdir().unwrap();
        let postings = open(dir.path(), None);
        for slot in 0..5u32 {
            postings.index(slot, &[7], &[1.0]).unwrap();
        }
        // Three of the five slots are tombstoned.
        postings.flush_checkpoint(1, |slot| slot < 2).unwrap();
        assert_eq!(postings.document_frequency(7), 2);
        // A term whose postings are all dead reports zero, not a phantom df.
        postings.index(9, &[11], &[1.0]).unwrap();
        postings.flush_checkpoint(2, |slot| slot != 9).unwrap();
        assert_eq!(postings.document_frequency(11), 0);
    }

    #[test]
    fn document_frequencies_survive_a_checkpoint() {
        let dir = tempfile::tempdir().unwrap();
        {
            let postings = open(dir.path(), None);
            postings.index(1, &[7], &[1.0]).unwrap();
            postings.index(2, &[7, 8], &[1.0, 1.0]).unwrap();
            postings.flush(Some(4)).unwrap();
        }
        let reopened = open(dir.path(), Some(4));
        assert!(reopened.was_restored());
        assert_eq!(reopened.document_frequency(7), 2);
        assert_eq!(reopened.document_frequency(8), 1);
        assert_eq!(reopened.max_document_frequency(&[7, 8]), 2);
    }

    #[test]
    fn a_corrupt_manifest_makes_open_start_empty() {
        let dir = tempfile::tempdir().unwrap();
        {
            let postings = open(dir.path(), None);
            postings.index(1, &[1], &[1.0]).unwrap();
            postings.flush(Some(2)).unwrap();
        }
        let seg_dir = dir.path().join(segment_dir_name(0));
        let bucket = bucket_path(&seg_dir, bucket_of(1));
        let len = std::fs::metadata(&bucket).unwrap().len();
        std::fs::write(&bucket, vec![0u8; len as usize - 4]).unwrap();
        let reopened = open(dir.path(), Some(2));
        assert_eq!(reopened.term_count(), 0, "a short bucket forces a rebuild");
        assert!(collect(&reopened, 1).is_empty());
    }

    #[test]
    fn f16_weights_roundtrip_within_tolerance() {
        let dir = tempfile::tempdir().unwrap();
        {
            let postings =
                Postings::open_with_datatype(dir.path(), None, VectorDataType::F16).unwrap();
            postings.index(0, &[1, 2], &[0.25, 1.75]).unwrap();
            postings.flush(Some(3)).unwrap();
        }
        let reopened =
            Postings::open_with_datatype(dir.path(), Some(3), VectorDataType::F16).unwrap();
        let got = collect(&reopened, 1);
        assert_eq!(got.len(), 1);
        assert!((got[0].1 - 0.25).abs() < 1e-3, "f16 weight: {:?}", got[0]);
    }

    #[test]
    fn update_slot_diffs_only_changed_terms() {
        let dir = tempfile::tempdir().unwrap();
        let postings = open(dir.path(), None);
        // Slot 7 initially carries terms 1 and 2; slot 8 carries term 3.
        postings.index(7, &[1, 2], &[1.0, 2.0]).unwrap();
        postings.index(8, &[3], &[3.0]).unwrap();

        // Replace slot 7's postings: term 1 dropped, term 2 changed, term 4 new.
        postings
            .update_slot(7, &[1, 2], &[2, 4], &[2.5, 4.0])
            .unwrap();

        let t1 = collect(&postings, 1);
        let t2 = collect(&postings, 2);
        let t3 = collect(&postings, 3);
        let t4 = collect(&postings, 4);
        assert!(
            t1.iter().all(|(s, _)| *s != 7),
            "term 1 no longer has slot 7"
        );
        assert_eq!(t2, vec![(7, 2.5)], "term 2 updated in place");
        assert_eq!(t3, vec![(8, 3.0)], "untouched slot/term survives");
        assert_eq!(t4, vec![(7, 4.0)], "new term indexed");
    }

    #[test]
    fn update_slot_replay_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let postings = open(dir.path(), None);
        // Replaying the same new value twice must not duplicate a posting.
        postings.update_slot(5, &[], &[9], &[1.0]).unwrap();
        postings.update_slot(5, &[], &[9], &[1.0]).unwrap();
        assert_eq!(collect(&postings, 9), vec![(5, 1.0)]);
    }

    #[test]
    fn uint8_sparse_weights_round_trip_within_one_byte() {
        // Integer weights in [0,255] are exact; fractional weights round to
        // the nearest byte (error <= 0.5), which is the documented bound.
        let dir = tempfile::tempdir().unwrap();
        {
            let postings =
                Postings::open_with_datatype(dir.path(), None, VectorDataType::Uint8).unwrap();
            postings.index(0, &[1, 2], &[12.0, 200.4]).unwrap();
            postings.flush(Some(3)).unwrap();
        }
        let reopened =
            Postings::open_with_datatype(dir.path(), Some(3), VectorDataType::Uint8).unwrap();
        let got = collect(&reopened, 1);
        assert_eq!(got.len(), 1);
        assert!((got[0].1 - 12.0).abs() < 1e-6, "exact byte: {:?}", got[0]);
        let got2 = collect(&reopened, 2);
        assert!(
            (got2[0].1 - 200.0).abs() <= 0.5,
            "rounded byte: {:?}",
            got2[0]
        );
    }

    #[test]
    fn uint8_sparse_affine_scale_preserves_small_weights() {
        // With scale=0.01 and zero_point=0, weights in [0,1] map to bytes
        // [0,100], so a TF-IDF-normalised weight of 0.731 survives to within
        // half a quantum (0.005) instead of collapsing to 0 or 1.
        let dir = tempfile::tempdir().unwrap();
        let params = WeightParams {
            scale: 0.01,
            zero_point: 0.0,
        };
        {
            let postings =
                Postings::open_with_params(dir.path(), None, VectorDataType::Uint8, params)
                    .unwrap();
            postings.index(0, &[1, 2], &[0.731, 0.005]).unwrap();
            postings.flush(Some(7)).unwrap();
        }
        let reopened =
            Postings::open_with_params(dir.path(), Some(7), VectorDataType::Uint8, params).unwrap();
        let got = collect(&reopened, 1);
        assert_eq!(got.len(), 1);
        assert!(
            (got[0].1 - 0.731).abs() <= params.scale / 2.0 + 1e-6,
            "affine weight within scale/2: {:?}",
            got[0]
        );
        let got2 = collect(&reopened, 2);
        assert!((got2[0].1 - 0.005).abs() <= params.scale / 2.0 + 1e-6);
    }

    #[test]
    fn uint8_sparse_requires_explicit_datatype() {
        // Without a uint8 declaration a fractional weight keeps f32 precision;
        // no space is silently quantised to a byte.
        let dir = tempfile::tempdir().unwrap();
        {
            let postings = open(dir.path(), None); // F32 default
            postings.index(0, &[1], &[0.123456]).unwrap();
            postings.flush(Some(3)).unwrap();
        }
        let reopened = open(dir.path(), Some(3));
        let got = collect(&reopened, 1);
        assert!((got[0].1 - 0.123456).abs() < 1e-6, "f32 kept: {:?}", got[0]);
    }

    #[test]
    fn delta_bitpacking_roundtrips_large_sorted_slots() {
        let dir = tempfile::tempdir().unwrap();
        let postings = open(dir.path(), None);
        // One term (42) with 300 postings at large, non-contiguous slots so
        // deltas span multiple bit widths and cross a block boundary.
        let slots: Vec<u32> = (0..300u32).map(|i| i * 7 + 1).collect();
        for (i, &slot) in slots.iter().enumerate() {
            postings.index(slot, &[42], &[slot as f32]).unwrap();
            let _ = i;
        }
        postings.flush(Some(1)).unwrap();
        let got = collect(&postings, 42);
        assert_eq!(got.len(), slots.len());
        let mut got_slots: Vec<u32> = got.iter().map(|(s, _)| *s).collect();
        got_slots.sort_unstable();
        assert_eq!(got_slots, slots);
        for (slot, weight) in &got {
            assert_eq!(*weight, *slot as f32);
        }
    }

    #[test]
    fn postings_span_segments_and_queries_merge_across_them() {
        let dir = tempfile::tempdir().unwrap();
        {
            let postings = open(dir.path(), None);
            // Two slots, one in each of two segments.
            let s0 = 1u32;
            let s1 = SEGMENT_SLOTS + 2;
            postings.index(s0, &[11], &[1.0]).unwrap();
            postings.index(s1, &[11, 12], &[2.0, 3.0]).unwrap();
            postings.flush(Some(9)).unwrap();
        }
        let reopened = open(dir.path(), Some(9));
        assert!(reopened.was_restored());
        let mut got = collect(&reopened, 11);
        got.sort_unstable_by_key(|(slot, _)| *slot);
        assert_eq!(got, vec![(1, 1.0), (SEGMENT_SLOTS + 2, 2.0)]);
        assert_eq!(collect(&reopened, 12), vec![(SEGMENT_SLOTS + 2, 3.0)]);
        // df sums across segments: term 11 has one doc in each segment.
        assert_eq!(reopened.document_frequency(11), 2);
        assert_eq!(reopened.document_frequency(12), 1);
        assert_eq!(
            reopened.segments.lock().len(),
            2,
            "two physical segments must be persisted"
        );
    }

    #[test]
    fn cursor_exposes_reliable_max_next_weight_and_skip_to() {        let dir = tempfile::tempdir().unwrap();
        let postings = open(dir.path(), None);
        postings.index(0, &[1], &[1.0]).unwrap();
        postings.index(1, &[1], &[5.0]).unwrap();
        postings.index(2, &[1], &[3.0]).unwrap();
        let mut cursor = postings.cursor(1);
        assert_eq!(cursor.max_next_weight(), 5.0);
        cursor.skip_to(2);
        assert_eq!(cursor.next(), Some((2, 3.0)));
        assert_eq!(cursor.max_next_weight(), 0.0);
        assert!(cursor.is_empty());
    }

    #[test]
    fn cursor_streams_match_visit_across_blocks_chains_and_segments() {
        // Enough postings to span several 128-entry blocks, split into two
        // flushed chains (two records for the same term) plus a pending tail,
        // with one slot in the second physical segment.
        let dir = tempfile::tempdir().unwrap();
        let postings = open(dir.path(), None);
        for slot in (0..300u32).step_by(3) {
            let weight = 1.0 + (slot % 7) as f32 * 0.5;
            postings.index(slot, &[42], &[weight]).unwrap();
        }
        postings.flush(None).unwrap();
        for slot in (1..300u32).step_by(3) {
            let weight = 2.0 + (slot % 5) as f32 * 0.25;
            postings.index(slot, &[42], &[weight]).unwrap();
        }
        postings.flush(None).unwrap();
        // Pending tail (never flushed) and a second-segment slot.
        for slot in (2..60u32).step_by(3) {
            postings.index(slot, &[42], &[9.0]).unwrap();
        }
        postings.index(SEGMENT_SLOTS + 4, &[42], &[7.0]).unwrap();
        let mut expected = collect(&postings, 42);
        expected.sort_unstable_by_key(|(slot, _)| *slot);
        let mut cursor = postings.cursor(42);
        assert_eq!(cursor.len(), expected.len());
        // The bound must equal the old suffix-maximum bound at every step.
        let remaining = expected.clone();
        let mut drained = Vec::new();
        while let Some(item) = cursor.next() {
            drained.push(item);
            let pos = drained.len();
            let tail_max = remaining[pos..]
                .iter()
                .map(|(_, w)| *w)
                .fold(f32::NEG_INFINITY, f32::max)
                .max(0.0);
            assert_eq!(cursor.max_next_weight(), tail_max);
            assert_eq!(cursor.len(), remaining.len() - pos);
        }
        assert_eq!(drained, expected);
        assert!(cursor.is_empty());
    }

    #[test]
    fn cursor_skip_to_matches_linear_scan() {
        let dir = tempfile::tempdir().unwrap();
        let postings = open(dir.path(), None);
        for slot in (0..400u32).step_by(5) {
            postings.index(slot, &[7], &[slot as f32 * 0.01 + 1.0]).unwrap();
        }
        postings.flush(None).unwrap();
        for slot in (2..400u32).step_by(5) {
            postings.index(slot, &[7], &[slot as f32 * 0.01 + 2.0]).unwrap();
        }
        let mut expected = collect(&postings, 7);
        expected.sort_unstable_by_key(|(slot, _)| *slot);
        for probe in [0u32, 1, 7, 150, 301, 399, 400, 10_000] {
            let mut cursor = postings.cursor(7);
            cursor.skip_to(probe);
            let mut got = Vec::new();
            while let Some(item) = cursor.next() {
                got.push(item);
            }
            let want: Vec<(u32, f32)> = expected
                .iter()
                .copied()
                .filter(|(slot, _)| *slot >= probe)
                .collect();
            assert_eq!(got, want, "skip_to({probe}) diverged");
        }
        // Unknown term streams nothing.
        let mut cursor = postings.cursor(999);
        assert_eq!(cursor.next(), None);
        assert_eq!(cursor.max_next_weight(), 0.0);
        assert!(cursor.is_empty());
        assert_eq!(cursor.len(), 0);
    }

    fn mmap(dir: &Path, lsn: Option<u64>) -> Postings {
        Postings::open_with_index_type(
            dir,
            lsn,
            VectorDataType::F32,
            WeightParams::default(),
            SparseIndexType::Mmap,
        )
        .unwrap()
    }

    #[test]
    fn mmap_postings_match_ram_results() {
        let ram_dir = tempfile::tempdir().unwrap();
        let map_dir = tempfile::tempdir().unwrap();
        {
            let ram = open(ram_dir.path(), None);
            let map = mmap(map_dir.path(), None);
            for slot in 0..40u32 {
                let idx = vec![1u32, 2, 3];
                let vals = vec![slot as f32 * 0.1, 2.0, -1.0];
                ram.index(slot, &idx, &vals).unwrap();
                map.index(slot, &idx, &vals).unwrap();
            }
            ram.flush_checkpoint(5, |_| true).unwrap();
            map.flush_checkpoint(5, |_| true).unwrap();
        }
        let ram = open(ram_dir.path(), Some(5));
        let map = mmap(map_dir.path(), Some(5));
        for term in [1u32, 2, 3, 99] {
            let mut a = collect(&ram, term);
            let mut b = collect(&map, term);
            a.sort_unstable_by_key(|(s, _)| *s);
            b.sort_unstable_by_key(|(s, _)| *s);
            assert_eq!(a, b, "term {term} diverges between MutableRam and Mmap");
        }
        assert!(map.mapped_bytes() > 0, "Mmap open must map the dictionary");
    }

    #[test]
    fn mmap_postings_open_is_cold() {
        let dir = tempfile::tempdir().unwrap();
        {
            let map = mmap(dir.path(), None);
            for slot in 0..100u32 {
                map.index(slot, &[1000 + slot], &[1.0]).unwrap();
            }
            map.flush_checkpoint(9, |_| true).unwrap();
        }
        BODY_READS.with(|cell| cell.set(0));
        // Cold open must map the dictionary but not decode any bucket body.
        let reopened = mmap(dir.path(), Some(9));
        assert!(reopened.mapped_bytes() > 0);
        assert_eq!(reopened.term_count(), 100);
        BODY_READS.with(|cell| {
            assert_eq!(cell.get(), 0, "cold open must not read posting bodies");
        });
    }

    #[test]
    fn mmap_postings_survives_reopen_and_compaction() {
        let dir = tempfile::tempdir().unwrap();
        {
            let map = mmap(dir.path(), None);
            map.index(1, &[1, 2], &[1.0, 2.0]).unwrap();
            map.flush_checkpoint(11, |_| true).unwrap();
        }
        // Reopen, mutate one term through update_slot, checkpoint again — the
        // dictionary mapping is republished and results stay correct.
        {
            let map = mmap(dir.path(), Some(11));
            map.update_slot(1, &[1], &[3], &[4.0]).unwrap();
            map.flush_checkpoint(12, |_| true).unwrap();
        }
        let map = mmap(dir.path(), Some(12));
        assert_eq!(collect(&map, 1), vec![]);
        assert_eq!(collect(&map, 2), vec![(1, 2.0)]);
        assert_eq!(collect(&map, 3), vec![(1, 4.0)]);
        assert!(map.mapped_bytes() > 0);
    }
}
