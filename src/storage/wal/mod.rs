//! `wal/` — segmented append-only transaction log per collection.
//!
//! The log is a directory of segment files named after the first `txn_id`
//! they contain (`00000000000000000001.bin`), so lexical order is lsn order
//! and the name doubles as the segment's lower bound. Segments are
//! preallocated to [`Wal::segment_bytes`] on creation and served through
//! memory maps: appends stream encoded records into the active mapping with
//! one `flush_range` per group-commit batch, and replay walks read-only
//! mappings sequentially instead of buffering decoded transactions.
//!
//! On-disk segment format (version 1):
//!
//! ```text
//! header (32 B): [magic 4 = "SVWC"][version u32 = 1][seed u32]
//!                [first_lsn u64][reserved u64][reserved u64]
//! record:       [u32 len][u32 crc][postcard bytes][0..7 zero padding]
//! ```
//!
//! Records are 8-byte aligned. The CRC of each record chains the previous
//! record's CRC (the segment seed for the first record) over the length
//! prefix, the payload and the padding, so reusing a file under a new name
//! fails verification instead of replaying stale entries. A zero length
//! prefix is never emitted by a writer; it marks preallocated slack (or a
//! torn tail) and ends the valid prefix. Only the last segment may end
//! mid-record.
//!
//! A batch is never split across segments. If the active segment cannot hold
//! the whole batch, the log rolls over to a fresh preallocated segment named
//! after the batch's first transaction (fresh LSNs are guaranteed by the
//! commit queue, so the name is always strictly above the previous tail).
//! A batch bigger than a fresh segment grows that segment before writing.
//!
//! Rollover reuses a prebuilt spare file (`.spare`, capacity-matched) when
//! one is available, so steady-state appends never create files on the
//! critical path; the spare is replenished after the rollover. If the spare
//! is missing or capacity-mismatched, the segment is created directly.
//!
//! Replay is idempotent: upserts overwrite by point id, deletes of missing
//! points are no-ops, and `Compact` checkpoints only advance the water mark.
//! A truncated final record (crash mid-append) or a zero prefix in the last
//! segment stops the replay silently and is treated as end of log — but only
//! in the *last* segment: in any earlier segment the log continues after it,
//! so the same damage is reported as `CorruptData` instead of silently
//! dropping the tail.
//!
//! Segments exist so that discarding logged history is `unlink`, not
//! `set_len(0)` on a file that then keeps growing: [`Wal::truncate_through`]
//! removes every segment whose whole lsn range is at or below a durable water
//! mark (the checkpoint's `last_applied_txn`), together with the blob shard
//! named after that segment, and [`Wal::truncate`] wipes the
//! directory for the paths that rewrite every derived file anyway. Both paths
//! publish the water mark in `wal/acked-lsn` *before* unlinking, bound to the
//! generation whose files it describes. A store binds its generation at open
//! and after a compaction publish; an ack from a different generation is
//! ignored, because only that generation's manifest knows which operations
//! its files contain.

use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use memmap2::MmapMut;

use crate::error::Result;

use super::wal_blobs::WalBlobs;

mod ack;
mod append;
mod record;
mod replay;
mod segment;
mod truncate;

pub use record::{WalPoint, WalRecord, WalTxn};

use ack::read_ack;
use replay::{walk_tail_prefix, walk_valid_prefix};
use segment::{list_segments, normalize_capacity, segment_path, ActiveSegment};

/// Maximum accepted single-record size (guards against corrupt length fields).
const MAX_RECORD_LEN: u32 = 512 * 1024 * 1024;

/// Segment file extension. Names are zero-padded `txn_id`s so that a plain
/// lexical sort of the directory is lsn order.
const SEGMENT_EXT: &str = "bin";
const SEGMENT_NAME_DIGITS: usize = 20;

/// Prebuilt spare segment file, capacity-matched on use. A different
/// extension keeps it out of the segment listing.
const SPARE_NAME: &str = ".spare";

/// Segments kept as one transaction log; the bytes after which a new segment
/// is started. Default mirrors `StorageConfig::wal_segment_bytes`.
pub const DEFAULT_SEGMENT_BYTES: u64 = 64 * 1024 * 1024;

/// Segment format version written into every header.
const SEG_VERSION: u32 = 1;
/// Segment magic: `SVWC`.
const SEG_MAGIC: [u8; 4] = *b"SVWC";
/// Segment header length in bytes.
const SEG_HEADER_LEN: u64 = 32;
/// Record alignment in bytes.
const RECORD_ALIGN: u64 = 8;
/// Record framing: `[u32 len][u32 crc]` before the payload.
const RECORD_HEADER_LEN: u64 = 8;

/// Data payloads at or below this size travel inside the WAL record itself
/// instead of the blob file, so small mutations pay a single fsync.
const INLINE_LIMIT: usize = 1024;

/// Mutable WAL state: the segment directory listing plus the append handle.
#[derive(Default)]
struct WalState {
    /// Segment names (first `txn_id` of each) in ascending order.
    segments: Vec<u64>,
    /// Valid data bytes per sealed (closed) segment, in `segments` order
    /// excluding the active tail. Closed segments are immutable, so their
    /// valid length never changes after rollover.
    sealed_valid: Vec<u64>,
    /// Handle of the highest segment, mapped for append. `None` after the
    /// segment was retired by a truncation, so the next append creates one.
    active: Option<ActiveSegment>,
    /// Highest `txn_id` known to live in the active segment. Used by
    /// [`Wal::truncate_through`] to decide whether that segment — the one
    /// whose upper bound no segment name encodes — is fully covered by the
    /// water mark. `u64::MAX` while unknown (a segment that was never fully
    /// read and never appended to), which makes the check conservative.
    active_last_lsn: u64,
    /// Length of the valid prefix of the active segment, from its start.
    /// Everything at or beyond it is preallocated slack or a torn tail.
    /// `None` only before the first replay or append establishes it.
    active_valid_len: Option<u64>,
    /// CRC chaining value at the valid frontier: the segment seed for an
    /// empty segment, otherwise the last valid record's CRC. Lets appends
    /// chain without re-walking the segment. `None` until established by
    /// open, rollover or replay.
    active_crc: Option<u32>,
}

/// Segmented append-only WAL directory. Every durable mutation goes through
/// [`Wal::append_batch`], one visibility publish + one flush per batch.
pub struct Wal {
    dir: PathBuf,
    segment_bytes: u64,
    /// Append-only blob file holding the vector/payload bytes referenced by
    /// the reference-form records in the log.
    blobs: WalBlobs,
    state: parking_lot::Mutex<WalState>,
    /// Valid data bytes held by the log. Drives the size-based checkpoint
    /// schedule: a pure-insert workload never crosses a tombstone ratio, so
    /// without it the log would grow without bound. Preallocated slack is
    /// not counted, only records.
    appended_bytes: std::sync::atomic::AtomicU64,
    /// Generation the watermark belongs to. An ack written by another
    /// generation describes a different set of data files and is ignored.
    ack_generation: AtomicU64,
    /// Generation whose log this is. Zero until the owning store binds it.
    generation: AtomicU64,
    /// Highest lsn whose effects are durable in the data files. Only
    /// advanced by checkpoint/truncation paths, never by ordinary appends.
    acked_lsn: AtomicU64,
    /// Test-only: fail the next batch append, to exercise the failure paths.
    #[cfg(test)]
    fail_next_append: std::sync::atomic::AtomicBool,
}

impl Wal {
    /// Open (or create) the log directory for appending.
    ///
    /// `segment_bytes` is the preallocation size at which a new segment is
    /// started; it is not persisted, so changing it applies to the next
    /// rollover only. Existing segments are length-walked (never verified)
    /// to recover their valid prefixes and the valid-byte total; any damage
    /// is reported by replay, not by open.
    pub fn open_or_create(dir: &Path, segment_bytes: u64) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let segments = list_segments(dir)?;
        let capacity = normalize_capacity(segment_bytes);
        let mut sealed_valid = Vec::with_capacity(segments.len());
        let mut total_valid = 0u64;
        let mut tail_valid = 0u64;
        let mut tail_crc = None;
        for (index, name) in segments.iter().enumerate() {
            if index + 1 == segments.len() {
                // The tail is walked leniently (torn tails tolerated) and
                // yields the chaining CRC, so the first append needs no scan.
                let (valid, crc) = walk_tail_prefix(dir, *name);
                tail_valid = valid;
                tail_crc = crc;
                total_valid += valid;
            } else {
                // An unreadable segment file reads as empty here; replay
                // reports the damage with its segment context.
                let valid = walk_valid_prefix(dir, *name).unwrap_or_default();
                total_valid += valid;
                sealed_valid.push(valid);
            }
        }
        let active = match segments.last() {
            Some(name) => {
                let file = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(segment_path(dir, *name))?;
                // `mmap` refuses a zero-length file and a short file would
                // remap on every append. Both are expected: a crash between
                // creating a segment and writing its header, and a snapshot
                // that copied only the valid prefix. Replay treats either as
                // an empty tail, so extend back to the preallocated capacity;
                // `append_batch` rewrites a missing header.
                let len = file.metadata()?.len();
                if len < capacity {
                    file.set_len(capacity)?;
                    if len < SEG_HEADER_LEN {
                        tail_valid = 0;
                        tail_crc = None;
                    }
                }
                // The mapping must cover the whole file (including slack) so
                // appends never remap on the fast path.
                let mmap = unsafe { MmapMut::map_mut(&file)? };
                Some(ActiveSegment { mmap, file })
            }
            None => None,
        };
        let (ack_generation, ack_lsn) = read_ack(dir);
        let blobs = WalBlobs::open_or_create(dir)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            segment_bytes: capacity,
            blobs,
            ack_generation: AtomicU64::new(ack_generation),
            generation: AtomicU64::new(0),
            state: parking_lot::Mutex::new(WalState {
                // An existing tail segment may hold transactions this process
                // has not read; `replay_after` refines the bound.
                active_last_lsn: if segments.is_empty() { 0 } else { u64::MAX },
                active_valid_len: if segments.is_empty() {
                    None
                } else {
                    Some(tail_valid)
                },
                sealed_valid,
                segments,
                active,
                active_crc: tail_crc,
            }),
            appended_bytes: std::sync::atomic::AtomicU64::new(total_valid),
            acked_lsn: AtomicU64::new(ack_lsn),
            #[cfg(test)]
            fail_next_append: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Test-only: make the next batch append fail without writing anything,
    /// the way a failing flush would.
    #[cfg(test)]
    pub fn fail_next_append_for_test(&self) {
        self.fail_next_append
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Segment preallocation size (bytes). New segments start at this size.
    pub fn segment_bytes(&self) -> u64 {
        self.segment_bytes
    }

    /// Bind this log to the generation whose files it is replayed into.
    /// An ack from a different generation is discarded: only the generation
    /// manifest can say which operations its files already contain.
    pub fn bind_generation(&self, generation: u64) {
        self.generation.store(generation, AtomicOrdering::Release);
    }

    /// Highest lsn already covered by the bound generation's data files.
    pub fn acked_lsn(&self) -> u64 {
        if self.ack_generation.load(AtomicOrdering::Acquire)
            != self.generation.load(AtomicOrdering::Acquire)
        {
            return 0;
        }
        self.acked_lsn.load(AtomicOrdering::Acquire)
    }

    /// Generation that published the current watermark.
    pub fn ack_generation(&self) -> u64 {
        self.ack_generation.load(AtomicOrdering::Acquire)
    }

    /// Replay everything newer than an explicit floor.
    ///
    /// Exact-scan stores pass their published generation's lsn instead of the
    /// WAL watermark: only a generation can say which operations are already
    /// reflected in its snapshot.
    pub fn read_all_from(&self, floor: u64) -> Result<(Vec<WalTxn>, u64)> {
        let mut txns = Vec::new();
        // An lsn of zero means "nothing checkpointed": transaction zero is
        // valid for the exact-scan stores, so replay the whole log.
        let last_txn = self.replay_after((floor > 0).then_some(floor), |txn| {
            txns.push(txn.clone());
            Ok(())
        })?;
        Ok((txns, last_txn.max(floor)))
    }

    /// Valid data bytes currently held in the log. Drives the size-based
    /// checkpoint schedule.
    pub fn appended_bytes(&self) -> u64 {
        self.appended_bytes
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Bytes held by live blob shards under `wal/`.
    ///
    /// Kept separate from [`Wal::appended_bytes`] on purpose: truncating WAL
    /// segments does not reclaim blobs, so folding this into the checkpoint
    /// trigger would add fsyncs without freeing anything. Reported instead, so
    /// unbounded growth is observable.
    pub fn blob_bytes(&self) -> u64 {
        self.blobs.len()
    }

    /// Segment names currently present, ascending. Observability only.
    pub fn segment_names(&self) -> Vec<u64> {
        self.state.lock().segments.clone()
    }

    /// Name and valid byte length of the segment being appended to, if any.
    ///
    /// Everything past the valid length is preallocated slack.
    pub(crate) fn tail_valid_len(&self) -> Option<(u64, u64)> {
        let state = self.state.lock();
        let name = *state.segments.last()?;
        Some((name, state.active_valid_len.unwrap_or(0)))
    }

    /// Path of the segment the log is currently appending to, if any. Used by
    /// crash-injection tests that append a torn record directly.
    pub fn active_segment_path(&self) -> Option<PathBuf> {
        self.state
            .lock()
            .segments
            .last()
            .map(|name| segment_path(&self.dir, *name))
    }

    /// Valid prefix length of the active segment, if any. Test-only hook so
    /// crash-injection tests can place torn bytes exactly at the frontier.
    #[cfg(test)]
    pub fn active_valid_len_for_test(&self) -> Option<u64> {
        self.state.lock().active_valid_len
    }

    /// Directory holding the segments.
    pub fn path(&self) -> &Path {
        &self.dir
    }
}

impl std::fmt::Debug for Wal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Wal")
            .field("dir", &self.dir)
            .field("segment_bytes", &self.segment_bytes)
            .finish()
    }
}

/// Framed length of a record holding `data_len` payload bytes, 8-aligned.
fn random_seed() -> u32 {
    // Cheap non-cryptographic seed: address entropy plus time. Uniqueness per
    // segment is what matters (a reused file fails CRC), not randomness.
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    std::time::SystemTime::now().hash(&mut hasher);
    std::thread::current().id().hash(&mut hasher);
    (hasher.finish() & 0xffff_ffff) as u32
}

#[cfg(test)]
mod tests;
