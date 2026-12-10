//! WAL replay: one sequential walk over the single log file.
//!
//! Replay reads exactly the verified window `[valid_start, valid_end)`:
//! bytes past the frontier (stale torn writes, preallocated slack) are never
//! examined, so a torn tail is silent by construction. Any failure *inside*
//! the window — a length that does not parse, a truncated frame, a CRC or
//! padding mismatch, an undecodable transaction — is `CorruptData`: open
//! verified every byte in the window, so nothing in it can be torn.

use super::record::{chain_crc, record_total_len, restore_txn, WalTxn, WalTxnOnDisk};
use super::{Wal, MAX_RECORD_LEN, RECORD_HEADER_LEN};
use crate::error::{Result, VectorSearchError};

impl Wal {
    /// Replay all records in order, invoking `f` for each decoded transaction.
    ///
    /// Returns the highest `txn_id` seen.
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
        // The whole walk runs under the state lock: every replay caller runs
        // at open time while nothing else runs, and the window, the chain
        // base and the mapping cannot shift under the walk (a compaction
        // swaps the mapping under this same lock).
        let mut state = self.state.lock();
        let Some(log) = state.log.as_ref() else {
            return Ok(0);
        };
        let mut restore = |disk: &WalTxnOnDisk| -> Result<()> {
            let txn = restore_txn(disk)?;
            f(&txn)
        };
        let last_txn = read_log_window(
            &log.mmap,
            log.valid_start,
            log.valid_end,
            log.start_crc,
            after,
            &mut restore,
        )?;
        // The log's highest lsn is now known: it repairs the truncation
        // decision for a log that was opened but never read.
        let prev = state.last_lsn;
        state.last_lsn = Some(prev.map_or(last_txn, |p| p.max(last_txn)));
        Ok(last_txn)
    }
}

pub(super) fn read_log_window(
    bytes: &[u8],
    start: u64,
    end: u64,
    base_crc: u32,
    after: Option<u64>,
    f: &mut impl FnMut(&WalTxnOnDisk) -> Result<()>,
) -> Result<u64> {
    if end < start || end > bytes.len() as u64 {
        return Err(VectorSearchError::CorruptData(format!(
            "wal valid window [{start}, {end}) is outside the log file"
        )));
    }
    let mut last_txn = 0u64;
    let mut offset = start;
    // The chain starts at the window's own base value, snapshotted with the
    // window under the state lock: it is the chain the truncation cut there
    // (or the header seed for a never-truncated log).
    let mut crc = base_crc;
    while offset < end {
        if offset + RECORD_HEADER_LEN > end {
            return Err(VectorSearchError::CorruptData(
                "wal valid window ends mid-record".to_string(),
            ));
        }
        let record_len = u32::from_le_bytes(
            bytes[offset as usize..offset as usize + 4]
                .try_into()
                .expect("len slice"),
        );
        if record_len == 0 {
            return Err(VectorSearchError::CorruptData(
                "wal valid window holds a zero prefix".to_string(),
            ));
        }
        if record_len > MAX_RECORD_LEN {
            return Err(VectorSearchError::CorruptData(format!(
                "wal record length {record_len} exceeds limit"
            )));
        }
        let framed = record_total_len(record_len as usize);
        if offset + framed > end {
            return Err(VectorSearchError::CorruptData(
                "wal valid window ends mid-record".to_string(),
            ));
        }
        let data_start = (offset + RECORD_HEADER_LEN) as usize;
        let data_end = data_start + record_len as usize;
        let pad = (framed - RECORD_HEADER_LEN - record_len as u64) as usize;
        // Padding is always written as zeros; non-zero padding fails the
        // checksum exactly like a torn payload.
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
            return Err(VectorSearchError::CorruptData(format!(
                "wal record at offset {offset} failed its checksum"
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
    Ok(last_txn)
}

/// Open-time frontier walk: verify records from `start` with the chain
/// `start_crc`, without decoding. Returns the verified frontier, the chain
/// at it, the offsets of CRC-failed records behind it (framing parses, so
/// the walk continues past them) and the framed data bytes.
///
/// Stops silently at a zero prefix, a short tail or a frame that overruns
/// the file: all are torn tails. A length exceeding the limit stops the walk
/// too: a frame that claims more than the limit is never a valid record,
/// and a torn length prefix at the frontier is the expected crash shape.
pub(super) fn walk_log_prefix(
    bytes: &[u8],
    start: u64,
    start_crc: u32,
) -> Result<(u64, u32, Vec<u64>, u64)> {
    let mut crc = start_crc;
    let mut offset = start;
    // Damaged offsets with the chain value *before* them.
    let mut damaged: Vec<(u64, u32)> = Vec::new();
    // Start of the latest verified record, if any.
    let mut last_verified: Option<u64> = None;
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
            break;
        }
        let framed = record_total_len(record_len as usize);
        if offset + framed > len {
            break; // truncated trailing record from a crash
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
            // Framing parses but the checksum does not. Remember the offset
            // with the chain before it and continue: whether it is loud is
            // decided below, once the walk knows whether verified records
            // follow it.
            damaged.push((offset, crc));
        } else {
            last_verified = Some(offset);
        }
        // Chain the *stored* value forward, not the recomputed one: the
        // writer chained the next record from what it stored here. Payload
        // bit rot (the common shape) therefore verifies loudly on the
        // records after it; only damage to the CRC field itself cascades,
        // which is indistinguishable from a torn tail anyway.
        crc = stored;
        offset += framed;
    }
    // Damage with no verified record after it sits at the effective
    // frontier: a torn tail, silent by construction. Everything from the
    // first such damage on is outside the valid window — never replayed,
    // never flagged. Damage with verified records after it is bit rot and
    // stays listed for a loud replay.
    let mut loud: Vec<u64> = Vec::new();
    let mut valid_end = offset;
    let mut frontier_crc = crc;
    for (d, before) in damaged {
        if last_verified.is_none_or(|v| d > v) {
            // First silent damage truncates the window; anything after it
            // is stale torn bytes outside the frontier.
            valid_end = valid_end.min(d);
            frontier_crc = before;
            break;
        }
        loud.push(d);
    }
    Ok((
        valid_end,
        frontier_crc,
        loud,
        valid_end.saturating_sub(start),
    ))
}
