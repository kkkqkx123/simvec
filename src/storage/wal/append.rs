//! WAL append path: group-commit batch encoding, CRC framing and rollover.

use memmap2::MmapMut;
use std::fs::{File, OpenOptions};

use super::record::{
    chain_crc, record_total_len, WalRecord, WalRecordOnDisk, WalTxn, WalTxnOnDisk, MAX_REF,
};
use super::segment::{
    create_segment_file, make_spare, next_segment_name, normalize_capacity, remove_segment,
    segment_path, take_spare, write_segment_header,
};
use super::{
    random_seed, ActiveSegment, Wal, WalState, INLINE_LIMIT, MAX_RECORD_LEN, RECORD_HEADER_LEN,
    SEG_HEADER_LEN,
};
use crate::error::{Result, VectorSearchError};
use crate::storage::wal_blobs::{BlobInput, BlobRefSpec};

impl Wal {
    /// Append a single transaction (one visibility publish + one flush).
    pub fn append(&self, txn: &WalTxn) -> Result<()> {
        self.append_batch(&[(txn.txn_id, &txn.ops)])
    }

    /// Append a batch of transactions with a single visibility publish and a
    /// single flush.
    ///
    /// The batch is the unit of group commit: everything handed in here
    /// becomes durable together, and none of it is applied unless the whole
    /// batch is durable.
    ///
    /// Records are encoded per transaction and streamed into the active
    /// mapping in order — no whole-batch buffer is ever assembled — then one
    /// `flush_range` makes the batch visible. On failure nothing is published:
    /// `active_valid_len` still points at the pre-batch prefix, so the torn
    /// bytes are preallocated slack again rather than a corrupt log.
    pub fn append_batch(&self, batch: &[(u64, &[WalRecord])]) -> Result<()> {
        if batch.is_empty() {
            return Ok(());
        }
        // Serialize all data-bearing records into blobs first, fsync them,
        // then encode a reference-form transaction. A WAL record therefore
        // never reaches disk before the blob it points at is durable.
        // Each staged blob remembers the (txn index, op index) of the disk
        // record whose reference field must be filled after the append.
        let mut pending_blobs: Vec<BlobInput> = Vec::new();
        let mut blob_targets: Vec<(usize, usize)> = Vec::new();
        let mut staged: Vec<Vec<WalRecordOnDisk>> = Vec::with_capacity(batch.len());
        for (txn_idx, (txn_id, ops)) in batch.iter().enumerate() {
            let mut disk_ops = Vec::with_capacity(ops.len());
            for (op_idx, op) in ops.iter().enumerate() {
                let mut stage = |kind: u8, payload: Vec<u8>| -> Result<StagedPayload> {
                    if payload.len() <= INLINE_LIMIT {
                        return Ok(StagedPayload::Inline(payload));
                    }
                    blob_targets.push((txn_idx, op_idx));
                    pending_blobs.push(BlobInput {
                        kind,
                        version: *txn_id,
                        payload,
                    });
                    Ok(StagedPayload::Ref(MAX_REF))
                };
                let disk = match op {
                    WalRecord::Upsert { point } => match stage(
                        crate::storage::wal_blobs::kind::DENSE_UPSERT,
                        postcard::to_stdvec(point)?,
                    )? {
                        StagedPayload::Inline(data) => WalRecordOnDisk::UpsertInline {
                            id: point.id.clone(),
                            data,
                        },
                        StagedPayload::Ref(blob) => WalRecordOnDisk::UpsertRef {
                            id: point.id.clone(),
                            blob,
                        },
                    },
                    WalRecord::SetPayload { point_id, payload } => match stage(
                        crate::storage::wal_blobs::kind::PAYLOAD_SET,
                        postcard::to_stdvec(payload)?,
                    )? {
                        StagedPayload::Inline(data) => WalRecordOnDisk::SetPayloadInline {
                            point_id: point_id.clone(),
                            data,
                        },
                        StagedPayload::Ref(blob) => WalRecordOnDisk::SetPayloadRef {
                            point_id: point_id.clone(),
                            blob,
                        },
                    },
                    WalRecord::UpsertVectors {
                        id,
                        vectors,
                        payload,
                    } => match stage(
                        crate::storage::wal_blobs::kind::VECTORS_UPSERT,
                        postcard::to_stdvec(&(vectors, payload))?,
                    )? {
                        StagedPayload::Inline(data) => WalRecordOnDisk::UpsertVectorsInline {
                            id: id.clone(),
                            data,
                        },
                        StagedPayload::Ref(blob) => WalRecordOnDisk::UpsertVectorsRef {
                            id: id.clone(),
                            blob,
                        },
                    },
                    WalRecord::PatchNamedVectors { id, vectors } => match stage(
                        crate::storage::wal_blobs::kind::NAMED_PATCH,
                        postcard::to_stdvec(vectors)?,
                    )? {
                        StagedPayload::Inline(data) => {
                            WalRecordOnDisk::PatchNamedVectorsInline {
                                id: id.clone(),
                                data,
                            }
                        }
                        StagedPayload::Ref(blob) => WalRecordOnDisk::PatchNamedVectorsRef {
                            id: id.clone(),
                            blob,
                        },
                    },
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
                };
                disk_ops.push(disk);
            }
            staged.push(disk_ops);
        }
        // Size the batch with a strict upper bound instead of a full first
        // encoding: every varint is at most 10 bytes, so the estimate only
        // overshoots and the rollover decision stays valid. The single real
        // encoding happens after the blob references are filled, and the
        // exact total is measured again from it.
        let mut first_txn = u64::MAX;
        let mut last_txn = 0u64;
        let mut total = 0u64;
        for ((txn_id, _), ops) in batch.iter().zip(staged.iter()) {
            first_txn = first_txn.min(*txn_id);
            last_txn = last_txn.max(*txn_id);
            total += estimate_txn_len(*txn_id, ops);
        }
        let mut encoded: Vec<(u64, Vec<u8>)> = Vec::with_capacity(batch.len());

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
        let valid_len = state.active_valid_len.unwrap_or(0);
        // Roll over before writing, so a segment grows past the threshold
        // only by the size of one batch. The new segment is named after the
        // first transaction it will hold; LSNs are freshly allocated by the
        // commit queue, so the name is always strictly above the old tail.
        let needs_segment = match &state.active {
            Some(_) => valid_len + total > self.segment_bytes,
            None => true,
        };
        let mut rolled = false;
        if needs_segment {
            self.roll_over_locked(&mut state, first_txn, total)?;
            rolled = true;
        }
        let cached_crc = state.active_crc;
        let append_start_snapshot = state.active_valid_len.unwrap_or(0);
        let tail_name = *state.segments.last().expect("active segment is listed");
        // A tail that never got its header (crash between file creation and
        // header write) is reheaded before any record is framed. The header
        // write goes through a separate file handle; the mapping already
        // covers the file, so no remap is needed.
        if cached_crc.is_none() || append_start_snapshot < SEG_HEADER_LEN {
            let seed = random_seed();
            write_segment_header(&segment_path(&self.dir, tail_name), seed, tail_name)?;
            state.active_valid_len = Some(SEG_HEADER_LEN);
            state.active_crc = Some(seed);
        }
        // Blobs belong to the segment whose records reference them, so the
        // shard follows the segment name chosen by the rollover above.
        let refs = self.blobs.append_many(tail_name, &pending_blobs)?;
        for (blob_ref, (txn_idx, op_idx)) in refs.into_iter().zip(blob_targets) {
            let disk_op = &mut staged[txn_idx][op_idx];
            let slot = match disk_op {
                WalRecordOnDisk::UpsertRef { blob, .. }
                | WalRecordOnDisk::SetPayloadRef { blob, .. }
                | WalRecordOnDisk::UpsertVectorsRef { blob, .. }
                | WalRecordOnDisk::PatchNamedVectorsRef { blob, .. } => blob,
                _ => unreachable!("blob target points to a non-reference record"),
            };
            *slot = blob_ref;
        }
        for ((txn_id, _), ops) in batch.iter().zip(staged.iter()) {
            let final_bytes = postcard::to_stdvec(&WalTxnOnDisk {
                txn_id: *txn_id,
                ops: ops.clone(),
            })?;
            encoded.push((*txn_id, final_bytes));
        }
        total = 0;
        for (_, bytes) in &encoded {
            if bytes.len() > MAX_RECORD_LEN as usize {
                return Err(VectorSearchError::Internal(format!(
                    "wal record too large: {} bytes",
                    bytes.len()
                )));
            }
            total += record_total_len(bytes.len());
        }
        let append_start = state.active_valid_len.unwrap_or(SEG_HEADER_LEN);
        let mut crc = state.active_crc.expect("crc established above");
        let active = state.active.as_mut().expect("active segment opened above");
        // A batch bigger than a fresh segment grows it before writing; the
        // growth extends preallocated slack, never the valid prefix.
        let end = append_start + total;
        if end > active.mmap.len() as u64 {
            active.file.set_len(end)?;
            active.mmap = unsafe { MmapMut::map_mut(&active.file)? };
        }
        let mut offset = append_start;
        for (_, bytes) in &encoded {
            let data_len = bytes.len() as u64;
            let framed = record_total_len(bytes.len());
            let mmap_len = active.mmap.len();
            let dst = &mut active.mmap[offset as usize..(offset + framed) as usize];
            debug_assert!(offset + framed <= mmap_len as u64);
            dst[0..4].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
            // CRC chains the previous record (or the seed): it covers the
            // length prefix, the payload and the zero padding.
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
        // only), so a data flush is sufficient; growth and rollover paths
        // sync fully where they change length or directory entries.
        active
            .mmap
            .flush_range(append_start as usize, total as usize)?;
        active.file.sync_data()?;
        state.active_last_lsn = state.active_last_lsn.max(last_txn);
        state.active_valid_len = Some(end);
        state.active_crc = Some(crc);
        drop(state);
        // Rebuild the spare outside the WAL state lock: preallocating and
        // fsyncing 64 MiB must not block readers inspecting segment names.
        if rolled {
            let _ = make_spare(&self.dir, self.segment_bytes);
        }
        self.appended_bytes
            .fetch_add(total, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Roll over to a fresh segment while holding the state lock. The closed
    /// segment keeps its exact valid prefix; the spare file is consumed when
    /// capacity matches, otherwise the segment is preallocated directly.
    fn roll_over_locked(
        &self,
        state: &mut WalState,
        first_txn: u64,
        batch_total: u64,
    ) -> Result<bool> {
        // Seal the closed segment: truncate it to its valid prefix so no
        // torn tail or preallocated slack survives inside a segment that
        // replay will later treat as a middle segment (where any damage is
        // corruption, never a tolerated tail). Batches were already flushed
        // on append; the truncate only drops slack, never valid records.
        // The handle stays in place until the replacement is fully prepared,
        // so a failure here cannot strand an untracked active segment.
        if !state.segments.is_empty() {
            let closed_valid = state.active_valid_len.unwrap_or(0);
            if let Some(active) = state.active.as_ref() {
                active.file.set_len(closed_valid)?;
                active.file.sync_all()?;
            }
            // `sealed_valid` stays parallel to `segments[..len-1]`. A failed
            // truncate can leave a listed segment without an open handle, in
            // which case the entry is already there and must not be doubled.
            if state.sealed_valid.len() < state.segments.len() {
                state.sealed_valid.push(closed_valid);
            }
        }
        let name = next_segment_name(&state.segments, first_txn);
        let capacity = normalize_capacity(self.segment_bytes.max(SEG_HEADER_LEN + batch_total));
        let path = segment_path(&self.dir, name);
        let seed = random_seed();
        let header = (|| -> Result<()> {
            if !take_spare(&self.dir, &path, capacity)? {
                create_segment_file(&path, capacity)?;
            }
            // The directory entry has to be durable before any record in it
            // can be considered committed.
            File::open(&self.dir)?.sync_all()?;
            write_segment_header(&path, seed, name)?;
            File::open(&path)?.sync_all()?;
            Ok(())
        })();
        if let Err(error) = header {
            // A named but unheaded segment would block every later rollover
            // with the same name. Remove it; the previous active handle is
            // still registered and serving.
            remove_segment(&self.dir, name)?;
            return Err(error);
        }
        let file = OpenOptions::new().read(true).write(true).open(&path)?;
        let mmap = unsafe { MmapMut::map_mut(&file)? };
        state.segments.push(name);
        state.active = Some(ActiveSegment { mmap, file });
        state.active_last_lsn = 0;
        state.active_valid_len = Some(SEG_HEADER_LEN);
        state.active_crc = Some(seed);
        Ok(true)
    }
}

enum StagedPayload {
    Inline(Vec<u8>),
    Ref(BlobRefSpec),
}

/// Upper bound on one transaction's framed length, without serializing.
///
/// Every postcard varint is at most 10 bytes and every length prefix is
/// counted with that width, so the estimate only ever overshoots: the
/// rollover decision made from it stays valid, and the exact total is
/// measured again from the single real encoding. A batch that still exceeds
/// a fresh segment grows it, so even a miscount stays correct.
pub(super) fn estimate_txn_len(txn_id: u64, ops: &[WalRecordOnDisk]) -> u64 {
    let _ = txn_id;
    // Transaction id plus the ops vector prefix, both varints.
    let mut payload = 20u64;
    for op in ops {
        payload += estimate_op_len(op);
    }
    record_total_len(payload as usize)
}

fn estimate_op_len(op: &WalRecordOnDisk) -> u64 {
    /// Maximum postcard varint width (u64).
    const VARINT: u64 = 10;
    /// Per-record structural overhead (discriminant plus field tags).
    const OVERHEAD: u64 = 32;
    /// Upper bound for one blob reference (three u64, two u32, one u8).
    const REF: u64 = 3 * VARINT + 2 * 5 + 1;
    /// Upper bound for one length-prefixed string.
    fn text(s: &str) -> u64 {
        s.len() as u64 + VARINT
    }
    match op {
        WalRecordOnDisk::UpsertRef { id, .. }
        | WalRecordOnDisk::UpsertVectorsRef { id, .. }
        | WalRecordOnDisk::PatchNamedVectorsRef { id, .. } => OVERHEAD + text(id) + REF,
        WalRecordOnDisk::SetPayloadRef { point_id, .. } => OVERHEAD + text(point_id) + REF,
        WalRecordOnDisk::UpsertInline { id, data }
        | WalRecordOnDisk::UpsertVectorsInline { id, data }
        | WalRecordOnDisk::PatchNamedVectorsInline { id, data } => {
            OVERHEAD + text(id) + data.len() as u64 + VARINT
        }
        WalRecordOnDisk::SetPayloadInline { point_id, data } => {
            OVERHEAD + text(point_id) + data.len() as u64 + VARINT
        }
        WalRecordOnDisk::Delete { point_id } => OVERHEAD + text(point_id),
        WalRecordOnDisk::DeleteBatch { point_ids } => {
            OVERHEAD + VARINT + point_ids.iter().map(|s| text(s)).sum::<u64>()
        }
        WalRecordOnDisk::Compact | WalRecordOnDisk::Quantize => OVERHEAD,
        WalRecordOnDisk::DeletePayloadKeys { point_id, keys } => {
            OVERHEAD + text(point_id) + VARINT + keys.iter().map(|s| text(s)).sum::<u64>()
        }
        WalRecordOnDisk::SetPayloadField {
            point_id,
            key,
            value,
        } => OVERHEAD + text(point_id) + text(key) + text(value),
    }
}
