//! WAL truncation: whole-log wipe and watermark prefix truncation.
//!
//! Dropping the acked prefix advances the valid window in the header and,
//! once garbage dominates the file, copies the live window verbatim into a
//! staging file that is atomically renamed over the log. The copy keeps
//! every stored CRC: the new header carries the chain value at the cut, so
//! verification continues unbroken. No live record is ever rewritten outside
//! that threshold-triggered copy.

use std::sync::atomic::Ordering as AtomicOrdering;

use crate::error::Result;
use crate::storage::fault;

use super::ack::write_ack;
use super::record::WalTxnOnDisk;
use super::Wal;

impl Wal {
    /// Remove the whole log: the file is unlinked and the next append
    /// starts a fresh one.
    ///
    /// Test teardown only. Production paths — checkpoint and compaction —
    /// truncate through a water mark ([`Wal::truncate_through`]) so a live
    /// snapshot pin keeps the window it still needs.
    pub fn truncate(&self) -> Result<()> {
        // Every record is being dropped because the data files already
        // contain the whole log. Publish that fact before unlinking so a
        // crash cannot leave a reused file replayable.
        crate::storage::fault::fault_point("wal_before_truncate");
        let mut state = self.state.lock();
        let covered = state.last_lsn.unwrap_or(0);
        let new_ack = self.acked_lsn().max(covered);
        let generation = self.generation.load(AtomicOrdering::Acquire);
        write_ack(&self.dir, generation, new_ack)?;
        self.ack_generation
            .store(generation, AtomicOrdering::Release);
        super::file::remove_log(&self.dir)?;
        super::file::sync_dir(&self.dir)?;
        state.log = None;
        state.last_lsn = None;
        drop(state);
        self.acked_lsn.store(new_ack, AtomicOrdering::Release);
        self.appended_bytes.store(0, AtomicOrdering::Relaxed);
        Ok(())
    }

    /// Drop every record at or below `watermark` by advancing the valid
    /// window, compacting the file when garbage dominates it.
    ///
    /// The caller has just made everything up to `watermark` durable in the
    /// data files. That watermark is published before anything else moves:
    /// if a covered prefix survives a crash, replay skips it instead of
    /// overwriting newer state with old operations.
    ///
    /// The cut walk (decode of the dropped prefix) runs outside the state
    /// lock on a read-only mapping, so concurrent appends never stall on a
    /// checkpoint's truncate; the publish below re-checks the window and
    /// re-walks on a race. Truncations serialize in practice (one checkpoint
    /// or compaction per collection at a time), so the re-walk is a
    /// termination-guaranteed fallback, not a loop.
    ///
    /// This is the checkpoint's truncate: the covered prefix exists only to
    /// be re-read.
    pub fn truncate_through(&self, watermark: u64) -> Result<()> {
        // Nothing has been removed yet: a crash here must leave a log that
        // still carries every record the data files do not.
        crate::storage::fault::fault_point("wal_before_truncate");
        let (cut, cut_crc) = loop {
            // Snapshot the window; a missing log means a concurrent wipe
            // already dropped everything.
            let (start, end, base) = {
                let state = self.state.lock();
                match state.log.as_ref() {
                    Some(log) => (log.valid_start, log.valid_end, log.start_crc),
                    None => return Ok(()),
                }
            };
            let mapped = super::file::map_log(&super::file::log_path(&self.dir))?;
            let bytes: &[u8] = mapped.as_deref().unwrap_or(&[]);
            let (cut, cut_crc) = cut_offset_in(bytes, start, end, base, watermark)?;
            let state = self.state.lock();
            match state.log.as_ref() {
                Some(log) if log.valid_start == start && log.valid_end >= end => {
                    break (cut, cut_crc);
                }
                Some(_) => continue,
                None => return Ok(()),
            }
        };
        let mut state = self.state.lock();
        let Some(log) = state.log.as_mut() else {
            // Wiped between the walk and the publish: nothing to cut.
            return Ok(());
        };
        // The caller has just made everything up to `watermark` durable in
        // the data files. Publish that watermark before moving the window:
        // a crash here leaves old bytes behind that replay will skip.
        let new_ack = self.acked_lsn().max(watermark);
        let generation = self.generation.load(AtomicOrdering::Acquire);
        write_ack(&self.dir, generation, new_ack)?;
        self.ack_generation
            .store(generation, AtomicOrdering::Release);
        self.acked_lsn.store(new_ack, AtomicOrdering::Release);
        // The ACK is durable, so any covered prefix may now disappear.
        fault::fault_point("wal_after_ack_before_blob_gc");
        let dropped = cut - log.valid_start;
        log.valid_start = cut;
        log.start_crc = cut_crc;
        log.damaged.retain(|off| *off >= cut);
        super::file::write_header(&log.file, log.seed, log.valid_start, cut_crc)?;
        if dropped > 0 {
            let kept = self.appended_bytes.load(AtomicOrdering::Relaxed);
            self.appended_bytes
                .store(kept.saturating_sub(dropped), AtomicOrdering::Relaxed);
        }
        // Reclaim the file once garbage dominates it: a verbatim copy of
        // the live window plus an atomic rename. The header (with the chain
        // at the cut) is already durable, so a crash before the rename
        // leaves the old file serving the same window, and a crash after it
        // leaves the compacted file.
        let file_len = log.mmap.len() as u64;
        if log.valid_start - super::LOG_HEADER_LEN > file_len / 2
            && file_len > self.file_capacity
        {
            super::file::compact_prefix(&self.dir, log, cut_crc, self.file_capacity)?;
        }
        drop(state);
        Ok(())
    }
}

/// Offset of the first record with `txn_id > watermark` in `[start, end)`,
/// plus the chain value there. Decodes only the dropped prefix: records stop
/// being read the moment one survives the water mark.
fn cut_offset_in(
    bytes: &[u8],
    start: u64,
    end: u64,
    base_crc: u32,
    watermark: u64,
) -> Result<(u64, u32)> {
    let mut crc = base_crc;
    let mut offset = start;
    while offset < end {
        let (record_len, framed) = frame_at(bytes, offset, end, "wal truncate cut walk")?;
        let data_start = (offset + super::RECORD_HEADER_LEN) as usize;
        let data_end = data_start + record_len as usize;
        let txn: WalTxnOnDisk = postcard::from_bytes(&bytes[data_start..data_end])?;
        if txn.txn_id > watermark {
            return Ok((offset, crc));
        }
        let mut len_le = [0u8; 4];
        len_le.copy_from_slice(&bytes[offset as usize..offset as usize + 4]);
        let pad = (framed - super::RECORD_HEADER_LEN - record_len as u64) as usize;
        crc = super::record::chain_crc(crc, &len_le, &bytes[data_start..data_end], pad);
        offset += framed;
    }
    Ok((end, crc))
}

/// Framing of the record at `offset`, checked against `limit`.
fn frame_at(bytes: &[u8], offset: u64, limit: u64, what: &str) -> Result<(u64, u64)> {
    use crate::error::VectorSearchError;
    if offset + super::RECORD_HEADER_LEN > limit {
        return Err(VectorSearchError::CorruptData(format!(
            "{what} ends mid-record at {offset}"
        )));
    }
    let record_len = u32::from_le_bytes(
        bytes[offset as usize..offset as usize + 4]
            .try_into()
            .expect("len slice"),
    );
    if record_len == 0 || record_len > super::MAX_RECORD_LEN {
        return Err(VectorSearchError::CorruptData(format!(
            "{what} hit an unframed offset {offset}"
        )));
    }
    let framed = super::record::record_total_len(record_len as usize);
    if offset + framed > limit {
        return Err(VectorSearchError::CorruptData(format!(
            "{what} ends mid-record at {offset}"
        )));
    }
    Ok((record_len as u64, framed))
}
