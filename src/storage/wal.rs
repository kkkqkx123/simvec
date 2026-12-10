//! `wal/` — single-file append-only transaction log per collection.
//!
//! The log is one preallocated file (`log.bin`): a 64-byte header carrying
//! the valid window and the CRC chain value at it, followed by framed
//! records (`[u32 len][u32 crc][postcard bytes][0..7 zero padding]`).
//! Records are 8-byte aligned and the CRC of each record chains the previous
//! record's CRC (the header's `start_crc` for the first live record) over the
//! length prefix, the payload and the padding, so a file reused under a new
//! identity fails verification instead of replaying stale entries. A zero
//! length prefix is never emitted by a writer; it marks preallocated slack
//! (or a torn tail) and ends the valid prefix.
//!
//! A batch is appended at the verified frontier with one visibility publish
//! plus one flush. There is no rollover: when the frontier nears the end of
//! the file it grows in place (growth extends slack, never the valid
//! prefix, so it needs no sync — a crash-shortened file replays its short
//! length as a torn tail).
//!
//! Replay is idempotent: upserts overwrite by point id, deletes of missing
//! points are no-ops, and `Compact` checkpoints only advance the water mark.
//! A truncated final record (crash mid-append) or a zero prefix stops the
//! open walk silently and is treated as end of log. Damage *behind* the
//! verified frontier — framing that parses but a CRC that does not match,
//! with live bytes after it — is bit rot, not a torn tail, and replays as
//! `CorruptData`.
//!
//! Dropping the acked prefix advances `valid_start` in the header (synced
//! before anything else changes) and, once garbage dominates the file,
//! copies the live window verbatim into a staging file that is atomically
//! renamed over the log. The copy keeps every stored CRC: the new header
//! carries the chain value at the cut, so verification continues unbroken.
//! No live record is ever rewritten outside that threshold-triggered copy.
//!
//! The water mark lives in `wal/acked-lsn` exactly as before: it is
//! published *before* the prefix it covers may disappear, bound to the
//! generation whose files it describes. A store binds its generation at open
//! and after a compaction publish; an ack from a different generation is
//! ignored, because only that generation's manifest knows which operations
//! its files contain.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use crate::error::Result;

mod ack;
mod append;
mod file;
mod record;
mod replay;
mod truncate;

pub use record::{WalPoint, WalRecord, WalTxn};

use ack::read_ack;
use file::OpenedLog;

/// Initial log capacity (and growth step). Not persisted: changing it
/// applies to the next growth or compaction only. Small enough that an
/// empty collection does not carry tens of megabytes of apparent size;
/// large writes still grow on demand and checkpoint at the byte threshold.
pub const DEFAULT_SEGMENT_BYTES: u64 = 4 * 1024 * 1024;

/// Maximum accepted single-record size (guards against corrupt length fields).
const MAX_RECORD_LEN: u32 = 512 * 1024 * 1024;

/// Log file magic: `SVWL`.
const LOG_MAGIC: [u8; 4] = *b"SVWL";
/// Log header format version.
const LOG_VERSION: u32 = 1;
/// Log header length in bytes: magic, version, seed, valid window, chain
/// value at the window start, header checksum, reserved.
const LOG_HEADER_LEN: u64 = 64;
/// Record alignment in bytes.
const RECORD_ALIGN: u64 = 8;
/// Record framing: `[u32 len][u32 crc]` before the payload.
const RECORD_HEADER_LEN: u64 = 8;

/// Mutable WAL state: the single file handle plus the replay water mark.
/// The valid window, the chain value and the damage list live on the open
/// handle itself ([`OpenedLog`]); this lock guards handle swaps (wipe,
/// compaction) against concurrent readers of those fields.
struct WalState {
    /// Open handle and mapping of `log.bin`. `None` after a whole-log wipe,
    /// so the next append creates the file.
    log: Option<OpenedLog>,
    /// Highest `txn_id` known to the log. `None` while unknown (never
    /// replayed and never appended to), which keeps the truncation decision
    /// conservative.
    last_lsn: Option<u64>,
}

/// Single-file append-only WAL. Every durable mutation goes through
/// [`Wal::append_batch`], one visibility publish + one flush per batch.
pub struct Wal {
    dir: PathBuf,
    /// Initial file capacity and growth step. Not persisted.
    file_capacity: u64,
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
    /// Open (or create) the log for appending.
    ///
    /// `file_capacity` is the initial preallocation size and the unit by
    /// which the file grows; it is not persisted, so changing it applies to
    /// the next growth only. Existing files keep their valid window (never
    /// rewritten at open) and recover the frontier, the chaining CRC and the
    /// valid-byte total with one walk; any damage is reported by replay, not
    /// by open.
    pub fn open_or_create(dir: &Path, file_capacity: u64) -> Result<Self> {
        let opened = file::open_or_create_file(dir, file_capacity)?;
        let (ack_generation, ack_lsn) = read_ack(dir);
        let data_bytes = opened.data_bytes;
        Ok(Self {
            dir: dir.to_path_buf(),
            file_capacity: file::normalize_capacity(file_capacity),
            state: parking_lot::Mutex::new(WalState {
                // An existing log may hold transactions this process has
                // not read; `replay_after` refines the bound.
                last_lsn: None,
                log: Some(opened),
            }),
            appended_bytes: std::sync::atomic::AtomicU64::new(data_bytes),
            ack_generation: AtomicU64::new(ack_generation),
            generation: AtomicU64::new(0),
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

    /// Initial file capacity (bytes). New growth starts from this size.
    pub fn segment_bytes(&self) -> u64 {
        self.file_capacity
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

    /// Bytes held by live WAL data besides the log file.
    ///
    /// The log is a single file with inline records and no sidecars, so this
    /// is always zero. Kept so the observability surface stays stable while
    /// the storage layout stays single-file.
    pub fn blob_bytes(&self) -> u64 {
        0
    }

    /// Valid window of the log, as `(valid_start, valid_end)` offsets.
    /// Everything before `valid_start` is acked (or never written);
    /// everything at or past `valid_end` is preallocated slack or a torn
    /// tail. `None` only after a whole-log wipe, before the next append.
    pub fn valid_range(&self) -> Option<(u64, u64)> {
        let state = self.state.lock();
        let log = state.log.as_ref()?;
        Some((log.valid_start, log.valid_end))
    }

    /// Path of the single log file. Used by crash-injection tests that
    /// append a torn record directly.
    pub fn wal_file_path(&self) -> PathBuf {
        file::log_path(&self.dir)
    }

    /// Valid frontier length, for test placement of torn bytes.
    #[cfg(test)]
    pub(crate) fn valid_end_for_test(&self) -> Option<u64> {
        let state = self.state.lock();
        Some(state.log.as_ref()?.valid_end)
    }

    /// Directory holding the log.
    pub fn path(&self) -> &Path {
        &self.dir
    }
}

impl std::fmt::Debug for Wal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Wal")
            .field("dir", &self.dir)
            .field("file_capacity", &self.file_capacity)
            .finish()
    }
}

/// Framed length of a record holding `data_len` payload bytes, 8-aligned.
pub(super) fn random_seed() -> u32 {
    // Cheap non-cryptographic seed: address entropy plus time. Uniqueness per
    // file is what matters (a reused file fails verification), not randomness.
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    std::time::SystemTime::now().hash(&mut hasher);
    std::thread::current().id().hash(&mut hasher);
    (hasher.finish() & 0xffff_ffff) as u32
}

#[cfg(test)]
mod tests;
