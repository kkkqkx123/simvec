//! WAL replay: sequential segment scanning and the public replay entry points.

use std::path::Path;

use super::record::{chain_crc, record_total_len, restore_txn, WalTxn, WalTxnOnDisk};
use super::segment::{map_segment, segment_file_name, segment_path};
use super::{
    MAX_RECORD_LEN, RECORD_HEADER_LEN, SEG_HEADER_LEN, SEG_MAGIC, SEG_VERSION, Wal,
};
use crate::error::{Result, VectorSearchError};

impl Wal {
    /// Replay all records in order, invoking `f` for each decoded transaction.
    ///
    /// Returns the highest `txn_id` seen. A truncated final record (crash
    /// mid-append), a zero prefix (preallocated slack) or a checksum mismatch
    /// on the final record stops the replay silently — nothing after a torn
    /// record can be trusted; anything else that is malformed is reported as
    /// `CorruptData`.
    pub fn replay(&self, f: impl FnMut(&WalTxn) -> Result<()>) -> Result<u64> {
        self.replay_after(None, f)
    }

    /// Replay transactions with `txn_id > after`. Used when a snapshot has
    /// already covered every earlier transaction; skipped records still
    /// advance the returned high-water mark.
    pub fn replay_after(
        &self,
        after: Option<u64>,
        mut f: impl FnMut(&WalTxn) -> Result<()>,
    ) -> Result<u64> {
        let segments = self.state.lock().segments.clone();
        let mut last_txn = 0u64;
        let mut valid_len = SEG_HEADER_LEN;
        let mut tail_crc = None;
        // Decode reference-form records and restore inline values from their
        // fsynced blobs before handing them to the caller. A missing/corrupt
        // blob is CorruptData, never a silent fallback.
        let blobs = &self.blobs;
        let mut restore = |disk: &WalTxnOnDisk| -> Result<()> {
            let txn = restore_txn(blobs, disk)?;
            f(&txn)
        };
        for (index, name) in segments.iter().enumerate() {
            let last_segment = index + 1 == segments.len();
            let path = segment_path(&self.dir, *name);
            let mapped = map_segment(&path)?;
            let bytes: &[u8] = mapped.as_deref().unwrap_or(&[]);
            let (segment_last_txn, segment_valid_len, segment_crc) = read_segment_bytes(
                bytes,
                last_segment,
                after,
                &path,
                *name,
                &mut restore,
                last_txn,
            )?;
            // Segment names are lower bounds on their first transaction. A
            // closed segment must end exactly before the next one starts:
            // a gap means a segment was lost, an overlap means a name was
            // reused. Either way replaying only the surviving segments would
            // silently drop or duplicate committed transactions. LSNs are
            // allocated densely by the commit queue, so holes cannot occur.
            if !last_segment {
                if let Some(next) = segments.get(index + 1) {
                    let expected = segment_last_txn.checked_add(1).unwrap_or(u64::MAX);
                    if *next != expected {
                        return Err(VectorSearchError::CorruptData(format!(
                            "wal segments are not contiguous: {} ends at lsn {}, next segment starts at {}",
                            segment_file_name(*name),
                            segment_last_txn,
                            segment_file_name(*next),
                        )));
                    }
                }
            }
            last_txn = segment_last_txn;
            if last_segment {
                valid_len = segment_valid_len;
                tail_crc = Some(segment_crc);
            }
        }
        // The log's highest lsn and valid tail are now known: the first
        // repairs the truncation decision, the second keeps future appends
        // behind every torn record we just skipped, and the third lets the
        // next append chain its CRC without re-walking the segment.
        let mut state = self.state.lock();
        state.active_last_lsn = last_txn;
        if !segments.is_empty() {
            state.active_valid_len = Some(valid_len);
            state.active_crc = tail_crc;
        }
        Ok(last_txn)
    }
}

pub(super) fn read_segment_bytes(
    bytes: &[u8],
    last_segment: bool,
    after: Option<u64>,
    path: &Path,
    name: u64,
    f: &mut impl FnMut(&WalTxnOnDisk) -> Result<()>,
    mut last_txn: u64,
) -> Result<(u64, u64, u32)> {
    if bytes.len() < SEG_HEADER_LEN as usize {
        if last_segment {
            return Ok((last_txn, 0, 0));
        }
        return Err(VectorSearchError::CorruptData(format!(
            "wal segment {} is shorter than its header",
            path.display()
        )));
    }
    if &bytes[0..4] != SEG_MAGIC {
        if last_segment && bytes.iter().all(|b| *b == 0) {
            // Fully preallocated but never headed: a crash between file
            // creation and header write. Treat as an empty tail; the next
            // append rewrites the header.
            return Ok((last_txn, 0, 0));
        }
        return Err(VectorSearchError::CorruptData(format!(
            "wal segment {} has a bad magic",
            path.display()
        )));
    }
    if u32::from_le_bytes(bytes[4..8].try_into().expect("version slice")) != SEG_VERSION {
        return Err(VectorSearchError::CorruptData(format!(
            "wal segment {} has an unsupported version",
            path.display()
        )));
    }
    let seed = u32::from_le_bytes(bytes[8..12].try_into().expect("seed slice"));
    let first_lsn = u64::from_le_bytes(bytes[12..20].try_into().expect("first-lsn slice"));
    if first_lsn != name {
        return Err(VectorSearchError::CorruptData(format!(
            "wal segment {} header first-lsn {first_lsn} disagrees with its name",
            path.display()
        )));
    }
    let mut crc = seed;
    let mut offset = SEG_HEADER_LEN;
    let len = bytes.len() as u64;
    while offset + RECORD_HEADER_LEN <= len {
        let record_len = u32::from_le_bytes(
            bytes[offset as usize..offset as usize + 4]
                .try_into()
                .expect("len slice"),
        );
        if record_len == 0 {
            // Preallocated slack: end of the valid prefix.
            break;
        }
        if record_len > MAX_RECORD_LEN {
            return Err(VectorSearchError::CorruptData(format!(
                "wal record length {record_len} exceeds limit"
            )));
        }
        let framed = record_total_len(record_len as usize);
        if offset + framed > len {
            if last_segment {
                break; // truncated trailing record from a crash
            }
            return Err(VectorSearchError::CorruptData(format!(
                "wal segment {} ends mid-record before the log does",
                segment_file_name(name)
            )));
        }
        let data_start = (offset + RECORD_HEADER_LEN) as usize;
        let data_end = data_start + record_len as usize;
        let pad = (framed - RECORD_HEADER_LEN - record_len as u64) as usize;
        // Padding is always written as zeros; non-zero padding is damage,
        // handled exactly like a checksum mismatch below.
        let pad_ok = bytes[data_end..data_end + pad].iter().all(|b| *b == 0);
        let mut len_le = [0u8; 4];
        len_le.copy_from_slice(&bytes[offset as usize..offset as usize + 4]);
        let expected = chain_crc(crc, &len_le, &bytes[data_start..data_end], pad);
        let stored = u32::from_le_bytes(
            bytes[offset as usize + 4..offset as usize + 8]
                .try_into()
                .expect("crc slice"),
        );
        if !pad_ok || expected != stored {
            // Torn write or bit rot. In the tail segment nothing after it can
            // be trusted either, so the replay simply ends; in an earlier
            // segment the log continues, which makes it real corruption.
            if last_segment {
                break;
            }
            return Err(VectorSearchError::CorruptData(format!(
                "wal segment {} failed its checksum before the log ended",
                segment_file_name(name)
            )));
        }
        crc = stored;
        let txn: WalTxnOnDisk = postcard::from_bytes(&bytes[data_start..data_end])?;
        if after.is_none_or(|lsn| txn.txn_id > lsn) {
            f(&txn)?;
        }
        last_txn = txn.txn_id.max(last_txn);
        offset += framed;
    }
    Ok((last_txn, offset, crc))
}
/// Lenient tail walk for open: like replay of the last segment (zero prefix,
/// truncation and checksum mismatch all end the prefix silently), but without
/// decoding. Returns the valid prefix and the chaining CRC at it (`None` when
/// the file cannot be read at all).
pub(super) fn walk_tail_prefix(dir: &Path, name: u64) -> (u64, Option<u32>) {
    let Ok(Some(bytes)) = map_segment(&segment_path(dir, name)) else {
        return (0, None);
    };
    if bytes.len() < SEG_HEADER_LEN as usize
        || &bytes[0..4] != SEG_MAGIC
        || u32::from_le_bytes(bytes[4..8].try_into().expect("version slice")) != SEG_VERSION
        || u64::from_le_bytes(bytes[12..20].try_into().expect("first-lsn slice")) != name
    {
        return (0, None);
    }
    let seed = u32::from_le_bytes(bytes[8..12].try_into().expect("seed slice"));
    let mut crc = seed;
    let mut offset = SEG_HEADER_LEN;
    let len = bytes.len() as u64;
    while offset + RECORD_HEADER_LEN <= len {
        let record_len = u32::from_le_bytes(
            bytes[offset as usize..offset as usize + 4]
                .try_into()
                .expect("len slice"),
        );
        if record_len == 0 || record_len > MAX_RECORD_LEN {
            break;
        }
        let framed = record_total_len(record_len as usize);
        if offset + framed > len {
            break;
        }
        let data_start = (offset + RECORD_HEADER_LEN) as usize;
        let data_end = data_start + record_len as usize;
        let pad = (framed - RECORD_HEADER_LEN - record_len as u64) as usize;
        let pad_ok = bytes[data_end..data_end + pad].iter().all(|b| *b == 0);
        let mut len_le = [0u8; 4];
        len_le.copy_from_slice(&bytes[offset as usize..offset as usize + 4]);
        let expected = chain_crc(crc, &len_le, &bytes[data_start..data_end], pad);
        let stored = u32::from_le_bytes(
            bytes[offset as usize + 4..offset as usize + 8]
                .try_into()
                .expect("crc slice"),
        );
        if !pad_ok || expected != stored {
            break;
        }
        crc = stored;
        offset += framed;
    }
    (offset, Some(crc))
}
/// Length-walk a segment file without verifying checksums: used at open to
/// recover valid prefixes and the valid-byte total. Never fails; any damage
/// is reported later by replay with its segment context.
pub(super) fn walk_valid_prefix(dir: &Path, name: u64) -> Result<u64> {
    let Some(bytes) = map_segment(&segment_path(dir, name))? else {
        return Ok(0);
    };
    if bytes.len() < SEG_HEADER_LEN as usize
        || &bytes[0..4] != SEG_MAGIC
        || u32::from_le_bytes(bytes[4..8].try_into().expect("version slice")) != SEG_VERSION
    {
        return Ok(0);
    }
    if u64::from_le_bytes(bytes[12..20].try_into().expect("first-lsn slice")) != name {
        return Ok(0);
    }
    let mut offset = SEG_HEADER_LEN;
    let len = bytes.len() as u64;
    while offset + RECORD_HEADER_LEN <= len {
        let record_len = u32::from_le_bytes(
            bytes[offset as usize..offset as usize + 4]
                .try_into()
                .expect("len slice"),
        );
        if record_len == 0 || record_len > MAX_RECORD_LEN {
            break;
        }
        let framed = record_total_len(record_len as usize);
        if offset + framed > len {
            break;
        }
        offset += framed;
    }
    Ok(offset)
}
