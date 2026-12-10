//! WAL append path: encode-first group commit into the single log file.

use super::record::{chain_crc, record_total_len, WalRecord, WalRecordOnDisk, WalTxnOnDisk};
use super::{Wal, MAX_RECORD_LEN, RECORD_HEADER_LEN};
use crate::error::{Result, VectorSearchError};

impl Wal {
    /// Append a single transaction (one visibility publish + one flush).
    pub fn append(&self, txn: &super::record::WalTxn) -> Result<()> {
        self.append_batch(&[(txn.txn_id, &txn.ops)])
    }

    /// Append a batch of transactions with a single visibility publish and a
    /// single flush.
    ///
    /// The batch is the unit of group commit: everything handed in here
    /// becomes durable together, and none of it is applied unless the whole
    /// batch is durable.
    ///
    /// Records carry their data inline and are encoded once per transaction,
    /// then streamed into the mapping in order — then one `flush_range` plus
    /// one data flush makes the batch durable. On failure nothing is
    /// published: the valid frontier still points at the pre-batch prefix,
    /// so the torn bytes are preallocated slack again rather than a corrupt
    /// log. LSNs are freshly allocated by the commit queue, so batches are
    /// always strictly newer than the log tail.
    pub fn append_batch(&self, batch: &[(u64, &[WalRecord])]) -> Result<()> {
        if batch.is_empty() {
            return Ok(());
        }
        // Encode first: the exact total sizes the write, so no estimator can
        // drift from the real encoding and the frontier only moves for bytes
        // that are fully staged.
        let mut encoded: Vec<(u64, Vec<u8>)> = Vec::with_capacity(batch.len());
        let mut first_txn = u64::MAX;
        let mut last_txn = 0u64;
        let mut total = 0u64;
        for (txn_id, ops) in batch.iter() {
            first_txn = first_txn.min(*txn_id);
            last_txn = last_txn.max(*txn_id);
            let mut disk_ops = Vec::with_capacity(ops.len());
            for op in ops.iter() {
                disk_ops.push(match op {
                    WalRecord::Upsert { point } => WalRecordOnDisk::Upsert {
                        id: point.id.clone(),
                        point: point.clone(),
                    },
                    WalRecord::SetPayload { point_id, payload } => WalRecordOnDisk::SetPayload {
                        point_id: point_id.clone(),
                        payload: payload.clone(),
                    },
                    WalRecord::UpsertVectors {
                        id,
                        vectors,
                        payload,
                    } => WalRecordOnDisk::UpsertVectors {
                        id: id.clone(),
                        vectors: vectors.clone(),
                        payload: payload.clone(),
                    },
                    WalRecord::PatchNamedVectors { id, vectors } => {
                        WalRecordOnDisk::PatchNamedVectors {
                            id: id.clone(),
                            vectors: vectors.clone(),
                        }
                    }
                    WalRecord::Delete { point_id } => WalRecordOnDisk::Delete {
                        point_id: point_id.clone(),
                    },
                    WalRecord::DeleteBatch { point_ids } => WalRecordOnDisk::DeleteBatch {
                        point_ids: point_ids.clone(),
                    },
                    WalRecord::Compact => WalRecordOnDisk::Compact,
                    WalRecord::Quantize => WalRecordOnDisk::Quantize,
                    WalRecord::DeletePayloadKeys { point_id, keys } => {
                        WalRecordOnDisk::DeletePayloadKeys {
                            point_id: point_id.clone(),
                            keys: keys.clone(),
                        }
                    }
                    WalRecord::SetPayloadField {
                        point_id,
                        key,
                        value,
                    } => WalRecordOnDisk::SetPayloadField {
                        point_id: point_id.clone(),
                        key: key.clone(),
                        value: value.clone(),
                    },
                });
            }
            let bytes = postcard::to_stdvec(&WalTxnOnDisk {
                txn_id: *txn_id,
                ops: disk_ops,
            })?;
            if bytes.len() > MAX_RECORD_LEN as usize {
                return Err(VectorSearchError::Internal(format!(
                    "wal record too large: {} bytes",
                    bytes.len()
                )));
            }
            total += record_total_len(bytes.len());
            encoded.push((*txn_id, bytes));
        }

        let mut state = self.state.lock();
        #[cfg(test)]
        if self
            .fail_next_append
            .swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            return Err(VectorSearchError::Internal(
                "test-injected wal append failure".to_string(),
            ));
        }
        if state.log.is_none() {
            state.log = Some(super::file::open_or_create_file(
                &self.dir,
                self.file_capacity,
            )?);
            state.last_lsn = None;
        }
        let log = state.log.as_mut().expect("log opened above");
        // A file that was never headed (crash between creation and header
        // write, or a short file) is reheaded before any record is framed.
        // The header write goes through a separate handle; the mapping
        // already covers the file, so no remap is needed.
        if log.crc.is_none() {
            let seed = super::random_seed();
            super::file::write_header(&log.file, seed, super::LOG_HEADER_LEN, seed)?;
            log.valid_start = super::LOG_HEADER_LEN;
            log.valid_end = super::LOG_HEADER_LEN;
            log.damaged.clear();
            log.seed = seed;
            log.crc = Some(seed);
            log.start_crc = seed;
        }
        let append_start = log.valid_end;
        let mut crc = log.crc.expect("chain established above");
        // Growth extends preallocated slack, never the valid prefix; the
        // mapping is refreshed to cover the new length.
        let end = append_start + total;
        super::file::grow_for(log, end, self.file_capacity)?;
        let mut offset = append_start;
        for (_, bytes) in &encoded {
            let data_len = bytes.len() as u64;
            let framed = record_total_len(bytes.len());
            let mmap_len = log.mmap.len();
            let dst = &mut log.mmap[offset as usize..(offset + framed) as usize];
            debug_assert!(offset + framed <= mmap_len as u64);
            dst[0..4].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
            // CRC chains the previous record (or the window's chain value):
            // it covers the length prefix, the payload and the zero padding.
            let pad = (framed - RECORD_HEADER_LEN - data_len) as usize;
            crc = chain_crc(crc, &(bytes.len() as u32).to_le_bytes(), bytes, pad);
            dst[4..8].copy_from_slice(&crc.to_le_bytes());
            dst[8..8 + bytes.len()].copy_from_slice(bytes);
            for b in &mut dst[8 + bytes.len()..] {
                *b = 0;
            }
            offset += framed;
        }
        // One visibility publish + one flush for the whole batch. The file
        // length is unchanged on the steady-state path (preallocated slack
        // only), so a data flush is sufficient; growth and file creation
        // sync where they change length or directory entries.
        log.mmap
            .flush_range(append_start as usize, total as usize)?;
        log.file.sync_data()?;
        log.valid_end = end;
        log.crc = Some(crc);
        log.damaged.retain(|off| *off < append_start);
        let prev = state.last_lsn;
        state.last_lsn = Some(prev.map_or(last_txn, |p| p.max(last_txn)));
        drop(state);
        self.appended_bytes
            .fetch_add(total, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
}
