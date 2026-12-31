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

use std::collections::{BTreeMap, HashMap};
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::{Mmap, MmapOptions};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::error::{Result, VectorSearchError};
use crate::types::{SparseIndexType, VectorDataType};

mod api;
mod codec;
mod cursor;
mod stats;

use codec::{decode_record, encode_record, write_all_at, Posting, WeightEncoding, WeightParams};
pub use cursor::PostingCursor;
use persist::{
    bucket_of, flush_segment, load_segments, map_file, merge_chains, state_to_meta, write_dict_bin,
    write_manifest,
};
mod persist;
use cursor::{RecordStream, TermStream};
use stats::{refresh_doc_freq, refresh_doc_freq_flushed, refresh_doc_freq_live};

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

/// Conservative per-nonzero write projection for admission accounting: a new
/// term occurrence can add a dictionary entry (48 B in `heap_bytes`), a
/// doc_freq entry (16 B) and a pending posting entry (24 B), on top of the
/// stored index/weight pair. Write admission charges this per sparse nonzero
/// so a batch introducing many new terms cannot pass the quota check before
/// its heap growth exists.
pub(crate) const SPARSE_TERM_PROJECTION_BYTES: u64 = 48 + 16 + 24 + 8;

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
/// bucket -> (term -> record list). Kept for `MutableRam`; in `Mmap` mode
/// the dictionary lives in `dict.bin` and this is empty.
type TermChains = Vec<(u32, Vec<Chain>)>;

/// lookup without reading the bucket files beyond their mapped bytes.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
struct SegmentMeta {
    buckets: Vec<(u32, u64)>,
    /// bucket -> (term -> record list). Kept for `MutableRam`; in `Mmap` mode
    /// the dictionary lives in `dict.bin` and this is empty.
    terms: Vec<(u32, TermChains)>,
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

/// Flush one segment's pending window into its bucket files. Extracted from
/// the old single-index flush; identical durability semantics (append only,
/// no rewrite), scoped to one segment directory. Merging a term's accumulated
/// records is deferred to [`merge_chains`] at the checkpoint, so a soft flush
/// never rewrites a bucket while a writer waits.
#[cfg(test)]
mod tests;
