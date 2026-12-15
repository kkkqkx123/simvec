//! Single-file WAL storage: `wal/log.bin` creation, header, growth and
//! prefix-reclaim compaction.
//!
//! The log is one preallocated file. The header carries the valid window
//! (`valid_start`) and the CRC chain value at it (`start_crc`), so dropping
//! the acked prefix neither rewrites live records (their stored CRCs chain
//! through the dropped bytes) nor needs a second file. Reclaim is a
//! threshold-triggered verbatim copy to a staging file plus an atomic
//! rename — the same stage-and-swap shape as the ack watermark — never an
//! in-place rewrite.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use memmap2::{Mmap, MmapMut};

use super::{LOG_HEADER_LEN, LOG_MAGIC, LOG_VERSION, RECORD_ALIGN};
use crate::error::{Result, VectorSearchError};

/// Log file name inside the WAL directory.
pub(super) const LOG_FILE_NAME: &str = "log.bin";
/// Compaction staging file. Leftover files are never opened; `open` removes
/// them before mapping the log.
const COMPACT_TMP_NAME: &str = "log.compact-tmp";

/// A log opened for appending: the file handle plus its full mapping.
pub(super) struct OpenedLog {
    pub(super) file: File,
    pub(super) mmap: MmapMut,
    /// Offset of the first live record, from the header.
    pub(super) valid_start: u64,
    /// One past the last verified byte, from the open walk.
    pub(super) valid_end: u64,
    /// CRC chain value at `valid_end`. `None` only for a file that was
    /// never headed: the next append rewrites the header first.
    pub(super) crc: Option<u32>,
    /// CRC chain value at `valid_start`: the header's `start_crc`. Replay
    /// chains the window from here; a truncation cut moves it forward.
    pub(super) start_crc: u32,
    /// Seed the header carries (chain start for an empty log, file identity).
    pub(super) seed: u32,
    /// Offsets of records whose framing parses but whose CRC failed, all
    /// behind the verified frontier. Replay reports them as `CorruptData`
    /// (bit rot with live data after it); a failure exactly at the frontier
    /// is a torn tail and stays silent.
    pub(super) damaged: Vec<u64>,
    /// Framed data bytes in `[valid_start, valid_end)`.
    pub(super) data_bytes: u64,
}

/// Normalize a capacity: at least header plus one minimal record, 8-byte
/// aligned.
pub(super) fn normalize_capacity(capacity: u64) -> u64 {
    let min = LOG_HEADER_LEN + RECORD_ALIGN;
    let capacity = capacity.max(1).max(min);
    (capacity.div_ceil(RECORD_ALIGN)) * RECORD_ALIGN
}

/// Path of the single log file.
pub(super) fn log_path(dir: &Path) -> PathBuf {
    dir.join(LOG_FILE_NAME)
}

/// Make WAL file removals and creations durable as a directory change, not
/// just as file writes.
pub(super) fn sync_dir(dir: &Path) -> Result<()> {
    File::open(dir)?.sync_all()?;
    Ok(())
}

/// Write the log header: magic, version, seed, valid window and the chain
/// value at the window start, checksummed. A torn header fails verification
/// instead of parking the valid window over live records.
pub(super) fn write_header(file: &File, seed: u32, valid_start: u64, start_crc: u32) -> Result<()> {
    let mut header = [0u8; LOG_HEADER_LEN as usize];
    header[0..4].copy_from_slice(&LOG_MAGIC);
    header[4..8].copy_from_slice(&LOG_VERSION.to_le_bytes());
    header[8..12].copy_from_slice(&seed.to_le_bytes());
    header[12..20].copy_from_slice(&valid_start.to_le_bytes());
    header[20..24].copy_from_slice(&start_crc.to_le_bytes());
    let mut checked = [0u8; 16];
    checked[0..4].copy_from_slice(&seed.to_le_bytes());
    checked[4..12].copy_from_slice(&valid_start.to_le_bytes());
    checked[12..16].copy_from_slice(&start_crc.to_le_bytes());
    header[24..28].copy_from_slice(&crate::checksum::hash(&checked).to_le_bytes());
    let mut handle = file.try_clone()?;
    use std::io::{Seek, SeekFrom};
    handle.seek(SeekFrom::Start(0))?;
    handle.write_all(&header)?;
    handle.sync_all()?;
    Ok(())
}

/// Read and verify the log header. Returns `None` for an all-zero header:
/// a crash between file creation and the header write. Anything else that
/// does not verify is `CorruptData` — a synced header cannot tear, so only
/// bit rot gets here, and parking the window on a guessed offset could
/// silently skip live records.
pub(super) fn read_header(bytes: &[u8]) -> Result<Option<(u32, u64, u32)>> {
    if bytes.len() < LOG_HEADER_LEN as usize {
        return Ok(None);
    }
    let header = &bytes[..LOG_HEADER_LEN as usize];
    if header.iter().all(|b| *b == 0) {
        return Ok(None);
    }
    if header[0..4] != LOG_MAGIC {
        return Err(VectorSearchError::CorruptData(
            "wal log has a bad magic".to_string(),
        ));
    }
    if u32::from_le_bytes(header[4..8].try_into().expect("version slice")) != LOG_VERSION {
        return Err(VectorSearchError::CorruptData(
            "wal log has an unsupported version".to_string(),
        ));
    }
    let seed = u32::from_le_bytes(header[8..12].try_into().expect("seed slice"));
    let valid_start = u64::from_le_bytes(header[12..20].try_into().expect("valid-start slice"));
    let start_crc = u32::from_le_bytes(header[20..24].try_into().expect("start-crc slice"));
    let expected = u32::from_le_bytes(header[24..28].try_into().expect("header-crc slice"));
    let mut checked = [0u8; 16];
    checked[0..4].copy_from_slice(&seed.to_le_bytes());
    checked[4..12].copy_from_slice(&valid_start.to_le_bytes());
    checked[12..16].copy_from_slice(&start_crc.to_le_bytes());
    if crate::checksum::hash(&checked) != expected {
        return Err(VectorSearchError::CorruptData(
            "wal log header failed its checksum".to_string(),
        ));
    }
    if valid_start < LOG_HEADER_LEN || valid_start % RECORD_ALIGN != 0 {
        return Err(VectorSearchError::CorruptData(format!(
            "wal log valid-start {valid_start} is outside the record area"
        )));
    }
    Ok(Some((seed, valid_start, start_crc)))
}

/// Map the log read-only. A zero-length file maps as empty, which keeps a
/// crash-created log tolerable.
pub(super) fn map_log(path: &Path) -> Result<Option<Mmap>> {
    let file = File::open(path)?;
    if file.metadata()?.len() == 0 {
        return Ok(None);
    }
    Ok(Some(unsafe { Mmap::map(&file)? }))
}

/// Open (or create) the single log file and establish the valid window.
///
/// A missing file is created with `capacity` preallocated and a synced
/// header. A short file (a snapshot that copied only the valid prefix, or a
/// crash between creation and preallocation) is extended back to capacity;
/// extending needs no sync — a crash-shortened file replays its short
/// length as a torn tail, which is always safe. Leftover compaction staging
/// files are removed: they are never opened.
pub(super) fn open_or_create_file(dir: &Path, capacity: u64) -> Result<OpenedLog> {
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(COMPACT_TMP_NAME);
    if tmp.exists() {
        std::fs::remove_file(&tmp)?;
    }
    let capacity = normalize_capacity(capacity);
    let path = log_path(dir);
    let existed = path.exists();
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        // Existing content must survive reopening: the header check below
        // decides whether this is a fresh log.
        .truncate(false)
        .open(&path)?;
    if !existed {
        file.set_len(capacity)?;
        let seed = super::random_seed();
        write_header(&file, seed, LOG_HEADER_LEN, seed)?;
        sync_dir(dir)?;
        let mmap = unsafe { MmapMut::map_mut(&file)? };
        return Ok(OpenedLog {
            file,
            mmap,
            valid_start: LOG_HEADER_LEN,
            valid_end: LOG_HEADER_LEN,
            crc: Some(seed),
            start_crc: seed,
            seed,
            damaged: Vec::new(),
            data_bytes: 0,
        });
    }
    let len = file.metadata()?.len();
    if len < capacity {
        file.set_len(capacity)?;
    }
    if len < LOG_HEADER_LEN {
        // Never headed: the next append rewrites the header first.
        let mmap = unsafe { MmapMut::map_mut(&file)? };
        return Ok(OpenedLog {
            file,
            mmap,
            valid_start: LOG_HEADER_LEN,
            valid_end: LOG_HEADER_LEN,
            crc: None,
            start_crc: 0,
            seed: super::random_seed(),
            damaged: Vec::new(),
            data_bytes: 0,
        });
    }
    let mmap = unsafe { MmapMut::map_mut(&file)? };
    let (seed, valid_start, start_crc) = match read_header(&mmap)? {
        Some(header) => header,
        None => {
            // All-zero header: created but never headed. Same as a short
            // file — the next append rewrites it.
            return Ok(OpenedLog {
                file,
                mmap,
                valid_start: LOG_HEADER_LEN,
                valid_end: LOG_HEADER_LEN,
                crc: None,
                start_crc: 0,
                seed: super::random_seed(),
                damaged: Vec::new(),
                data_bytes: 0,
            });
        }
    };
    let (valid_end, crc, damaged, data_bytes) =
        super::replay::walk_log_prefix(&mmap, valid_start, start_crc)?;
    Ok(OpenedLog {
        file,
        mmap,
        valid_start,
        valid_end,
        crc: Some(crc),
        start_crc,
        seed,
        damaged,
        data_bytes,
    })
}

/// Grow the mapping so `[..end)` fits. Growth extends preallocated slack,
/// never the valid prefix, so it needs no sync: a crash-shortened file
/// replays its short length as a torn tail.
pub(super) fn grow_for(log: &mut OpenedLog, end: u64, step: u64) -> Result<()> {
    if end <= log.mmap.len() as u64 {
        return Ok(());
    }
    let new_len = normalize_capacity(end.max(log.mmap.len() as u64 + step.max(1)));
    log.file.set_len(new_len)?;
    log.mmap = unsafe { MmapMut::map_mut(&log.file)? };
    Ok(())
}

/// Copy the live window verbatim into a staging file and atomically swap it
/// in, resetting the valid window to the header. Records keep their stored
/// CRCs: the new header carries the chain value at the cut, so verification
/// continues unbroken. Returns the reopened handle.
///
/// Crash windows: before the rename the old file is intact; after it the
/// new file is complete and synced. A leftover staging file is removed at
/// the next open and never read.
pub(super) fn compact_prefix(
    dir: &Path,
    log: &mut OpenedLog,
    start_crc_at_cut: u32,
    step: u64,
) -> Result<()> {
    let live = log.valid_end - log.valid_start;
    let tmp_path = dir.join(COMPACT_TMP_NAME);
    let _ = std::fs::remove_file(&tmp_path);
    let tmp = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&tmp_path)?;
    tmp.set_len(normalize_capacity(LOG_HEADER_LEN + live))?;
    write_header(&tmp, log.seed, LOG_HEADER_LEN, start_crc_at_cut)?;
    {
        let mut staging = unsafe { MmapMut::map_mut(&tmp)? };
        staging[LOG_HEADER_LEN as usize..LOG_HEADER_LEN as usize + live as usize]
            .copy_from_slice(&log.mmap[log.valid_start as usize..log.valid_end as usize]);
        staging.flush()?;
    }
    tmp.sync_all()?;
    drop(tmp);
    std::fs::rename(&tmp_path, log_path(dir))?;
    sync_dir(dir)?;
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(log_path(dir))?;
    let mut mmap = unsafe { MmapMut::map_mut(&file)? };
    let want = normalize_capacity(LOG_HEADER_LEN + live).max(step);
    if (mmap.len() as u64) < want {
        file.set_len(want)?;
        mmap = unsafe { MmapMut::map_mut(&file)? };
    }
    log.file = file;
    log.mmap = mmap;
    log.valid_start = LOG_HEADER_LEN;
    log.valid_end = LOG_HEADER_LEN + live;
    // The copy carries verified bytes verbatim, so no damage survives the
    // rebase; the chain at the frontier is unchanged.
    log.damaged.clear();
    Ok(())
}

/// Remove the log and any compaction staging: test-teardown whole-log wipe.
pub(super) fn remove_log(dir: &Path) -> Result<()> {
    match std::fs::remove_file(log_path(dir)) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    match std::fs::remove_file(dir.join(COMPACT_TMP_NAME)) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    Ok(())
}
