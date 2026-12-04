//! WAL segment file management: naming, preallocation, spare files and
//! directory durability.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use memmap2::{Mmap, MmapMut};

use super::{
    RECORD_ALIGN, SEGMENT_EXT, SEGMENT_NAME_DIGITS, SEG_HEADER_LEN, SEG_MAGIC, SEG_VERSION,
    SPARE_NAME,
};
use crate::error::Result;

/// Open handle of the segment currently being appended to.
pub(super) struct ActiveSegment {
    pub(super) mmap: MmapMut,
    pub(super) file: File,
}
/// Normalize a segment capacity: at least header plus one minimal record,
/// 8-byte aligned.
pub(super) fn normalize_capacity(segment_bytes: u64) -> u64 {
    let min = SEG_HEADER_LEN + RECORD_ALIGN;
    let capacity = segment_bytes.max(1).max(min);
    (capacity + RECORD_ALIGN - 1) / RECORD_ALIGN * RECORD_ALIGN
}
/// Map one segment for reading. A zero-length file is an empty view rather
/// than a mapping error, which keeps a crash-created segment tolerable.
pub(super) fn map_segment(path: &Path) -> Result<Option<Mmap>> {
    let file = File::open(path)?;
    if file.metadata()?.len() == 0 {
        return Ok(None);
    }
    Ok(Some(unsafe { Mmap::map(&file)? }))
}
/// Create and preallocate a segment file with a valid (zeroed) body.
pub(super) fn create_segment_file(path: &Path, capacity: u64) -> Result<()> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(path)?;
    file.set_len(capacity)?;
    file.sync_all()?;
    drop(file);
    Ok(())
}
/// Write the segment header: magic, version, seed and first lsn.
pub(super) fn write_segment_header(path: &Path, seed: u32, first_lsn: u64) -> Result<()> {
    let mut header = [0u8; SEG_HEADER_LEN as usize];
    header[0..4].copy_from_slice(&SEG_MAGIC);
    header[4..8].copy_from_slice(&SEG_VERSION.to_le_bytes());
    header[8..12].copy_from_slice(&seed.to_le_bytes());
    header[12..20].copy_from_slice(&first_lsn.to_le_bytes());
    let mut file = OpenOptions::new().write(true).open(path)?;
    file.write_all(&header)?;
    file.sync_all()?;
    Ok(())
}
/// Consume the prebuilt spare file when its capacity matches.
pub(super) fn take_spare(dir: &Path, target: &Path, capacity: u64) -> Result<bool> {
    let spare = dir.join(SPARE_NAME);
    let meta = match std::fs::metadata(&spare) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e.into()),
    };
    if meta.len() != capacity {
        return Ok(false);
    }
    match std::fs::rename(&spare, target) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
    }
}
/// Prebuild the spare segment file for the next rollover. Best-effort: a
/// missing spare only means the next rollover creates its file directly.
/// A stale spare from a previous capacity is replaced.
pub(super) fn make_spare(dir: &Path, capacity: u64) -> Result<()> {
    let spare = dir.join(SPARE_NAME);
    if spare.exists() {
        if std::fs::metadata(&spare)
            .map(|meta| meta.len())
            .unwrap_or(0)
            == capacity
        {
            return Ok(());
        }
        let _ = std::fs::remove_file(&spare);
    }
    let tmp = dir.join(".spare.tmp");
    let _ = std::fs::remove_file(&tmp);
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&tmp)?;
    file.set_len(capacity)?;
    file.sync_all()?;
    drop(file);
    match std::fs::rename(&tmp, &spare) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let _ = std::fs::remove_file(&tmp);
        }
        Err(e) => return Err(e.into()),
    }
    sync_dir(dir)
}
/// Make WAL segment removals and new segment names durable as a directory
/// change, not just as file writes.
pub(super) fn sync_dir(dir: &Path) -> Result<()> {
    File::open(dir)?.sync_all()?;
    Ok(())
}
pub(super) fn segment_file_name(name: u64) -> String {
    format!(
        "{:0width$}.{}",
        name,
        SEGMENT_EXT,
        width = SEGMENT_NAME_DIGITS
    )
}
pub(super) fn segment_path(dir: &Path, name: u64) -> PathBuf {
    dir.join(segment_file_name(name))
}
pub(super) fn list_segments(dir: &Path) -> Result<Vec<u64>> {
    let mut names = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let file_name = entry.file_name();
        let Some(file_name) = file_name.to_str() else {
            continue;
        };
        let Some(stem) = file_name.strip_suffix(&format!(".{SEGMENT_EXT}")) else {
            continue;
        };
        match stem.parse::<u64>() {
            Ok(name) => names.push(name),
            Err(_) => tracing::warn!(
                file = file_name,
                "ignoring unrecognized file in the wal directory"
            ),
        }
    }
    names.sort_unstable();
    names.dedup();
    Ok(names)
}
/// Pick the name for a new segment: the first transaction it will hold, but
/// always strictly above the existing tail so names stay ascending.
pub(super) fn next_segment_name(segments: &[u64], first_txn: u64) -> u64 {
    match segments.last() {
        Some(last) => first_txn.max(last.saturating_add(1)),
        None => first_txn,
    }
}
pub(super) fn remove_segment(dir: &Path, name: u64) -> Result<()> {
    match std::fs::remove_file(segment_path(dir, name)) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}
