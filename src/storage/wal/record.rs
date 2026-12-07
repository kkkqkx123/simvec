//! WAL record model and reference-form codec.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::{RECORD_ALIGN, RECORD_HEADER_LEN};
use crate::error::{Result, VectorSearchError};
use crate::storage::wal_blobs::{BlobRefSpec, WalBlobs};
use crate::types::VectorPoint;

/// One transaction: a batch of operations applied atomically to a collection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalTxn {
    pub txn_id: u64,
    pub ops: Vec<WalRecord>,
}

/// A point as persisted in the WAL. The id is a string and the payload is
/// JSON-encoded because postcard cannot encode untagged enums (`PointId`,
/// `serde_json::Value`) — same choice as `keys.bin`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalPoint {
    pub id: String,
    pub vector: Vec<f32>,
    /// JSON-encoded payload.
    pub payload: Option<String>,
}

impl WalPoint {
    pub fn from_point(point: &VectorPoint) -> Result<Self> {
        if point.vectors.len() != 1
            || !point
                .vectors
                .contains_key(crate::types::DEFAULT_VECTOR_NAME)
        {
            return Err(VectorSearchError::InvalidConfig(
                "dense WAL upserts must carry exactly the default vector space".to_string(),
            ));
        }
        let payload = match &point.payload {
            Some(p) => Some(serde_json::to_string(p)?),
            None => None,
        };
        Ok(Self {
            id: point.id.to_string(),
            vector: point.vector().to_vec(),
            payload,
        })
    }

    pub fn to_point(&self) -> Result<VectorPoint> {
        let payload = match &self.payload {
            Some(s) => Some(serde_json::from_str(s)?),
            None => None,
        };
        let mut point = VectorPoint::new(self.id.clone(), self.vector.clone());
        point.payload = payload;
        Ok(point)
    }
}

/// A single mutation logged in the WAL.
///
/// Delete variants keep point ids as strings on purpose: the binary codec
/// cannot encode the untagged point id enum, so the typed boundary ends at
/// the transaction entry and replay converts back exactly once.
///
/// Payload variants are keyed by external point id, never by slot: live apply
/// and replay resolve the id through the same id tracker, so the two paths
/// cannot disagree about which slot a payload belongs to.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WalRecord {
    Upsert {
        point: WalPoint,
    },
    Delete {
        point_id: String,
    },
    DeleteBatch {
        point_ids: Vec<String>,
    },
    /// Checkpoint marker written after the data files are durable. Replay
    /// ignores the payload but keeps advancing the water mark. Markers always
    /// carry freshly allocated LSNs (never the checkpoint watermark), so they
    /// can never collide with an existing segment name.
    Compact,
    /// Quantization state change (codebook / scale update). Replay is idempotent
    /// — the derived `quant.bin` files are rebuildable, so this record only
    /// advances the water mark and triggers no in-memory mutation on replay.
    Quantize,
    /// Replace the entire payload for a point. The payload is JSON-encoded
    /// because postcard cannot encode `serde_json::Value` (untagged enum).
    SetPayload {
        point_id: String,
        payload: Option<String>,
    },
    /// Remove specific keys from a point's payload. The remaining keys are
    /// preserved; if the point has no payload this is a no-op.
    DeletePayloadKeys {
        point_id: String,
        keys: Vec<String>,
    },
    /// Set a single key on a point's payload (merge semantics). A missing
    /// payload is created containing just this key; all other keys are
    /// preserved. The value is JSON-encoded because postcard cannot encode
    /// `serde_json::Value` (untagged enum).
    SetPayloadField {
        point_id: String,
        key: String,
        value: String,
    },
    /// Upsert a point with one or more named vector spaces. Kind collections
    /// require exactly the default space; named collections accept the full
    /// declared map. The dense store rejects this variant.
    UpsertVectors {
        id: String,
        vectors: BTreeMap<String, crate::types::VectorData>,
        /// JSON-encoded payload.
        payload: Option<String>,
    },
    /// Replace selected named spaces of an existing point, preserving all
    /// other spaces and the point's slot.
    PatchNamedVectors {
        id: String,
        vectors: BTreeMap<String, crate::types::VectorData>,
    },
}

/// Reference-form of a WAL record: data-bearing variants store a blob
/// reference instead of inline vectors/JSON, so the log carries only the
/// identity, the version and a pointer to an already-fsynced blob.
///
/// The `Inline` variants carry small payloads directly and skip the blob
/// file entirely. Variants are only ever appended here, never reordered:
/// postcard numbers them by position, so existing segments keep decoding
/// under newer binaries.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) enum WalRecordOnDisk {
    /// Dense upsert. The blob is a postcard-encoded `WalPoint`.
    UpsertRef {
        id: String,
        blob: crate::storage::wal_blobs::BlobRefSpec,
    },
    Delete {
        point_id: String,
    },
    DeleteBatch {
        point_ids: Vec<String>,
    },
    Compact,
    Quantize,
    /// Payload set. The blob is a postcard-encoded `Option<String>`.
    SetPayloadRef {
        point_id: String,
        blob: crate::storage::wal_blobs::BlobRefSpec,
    },
    DeletePayloadKeys {
        point_id: String,
        keys: Vec<String>,
    },
    SetPayloadField {
        point_id: String,
        key: String,
        value: String,
    },
    /// Named upsert. Blob is postcard `(BTreeMap<String, VectorData>, Option<String>)`.
    UpsertVectorsRef {
        id: String,
        blob: crate::storage::wal_blobs::BlobRefSpec,
    },
    /// Named patch. Blob is postcard `BTreeMap<String, VectorData>`.
    PatchNamedVectorsRef {
        id: String,
        blob: crate::storage::wal_blobs::BlobRefSpec,
    },
    /// Dense upsert with a small body. `data` is postcard-encoded `WalPoint`.
    UpsertInline { id: String, data: Vec<u8> },
    /// Payload set with a small body. `data` is postcard `Option<String>`.
    SetPayloadInline {
        point_id: String,
        data: Vec<u8>,
    },
    /// Named upsert with a small body. `data` is postcard
    /// `(BTreeMap<String, VectorData>, Option<String>)`.
    UpsertVectorsInline { id: String, data: Vec<u8> },
    /// Named patch with a small body. `data` is postcard
    /// `BTreeMap<String, VectorData>`.
    PatchNamedVectorsInline { id: String, data: Vec<u8> },
}

/// On-disk transaction: reference-form records whose data fields point at
/// fsynced blobs rather than inlining vectors and JSON.
#[derive(Serialize, Deserialize)]
pub(super) struct WalTxnOnDisk {
    pub(super) txn_id: u64,
    pub(super) ops: Vec<WalRecordOnDisk>,
}

/// Placeholder reference installed while staging records, replaced by the
/// real offset once the batch's blobs have been appended.
/// Maximum varint width for a reference. Sizing uses this so a rollover is
/// decided conservatively before the real offsets are known; the final
/// encoding is measured again and is always no longer than the estimate.
pub(super) const MAX_REF: BlobRefSpec = BlobRefSpec {
    shard: u64::MAX,
    offset: u64::MAX,
    length: u32::MAX,
    crc32c: u32::MAX,
    version: u64::MAX,
    kind: u8::MAX,
};
pub(super) fn record_total_len(data_len: usize) -> u64 {
    ((RECORD_HEADER_LEN as usize + data_len).div_ceil(RECORD_ALIGN as usize)
        * RECORD_ALIGN as usize) as u64
}
/// Chained CRC: `prev` is the previous record's CRC (or the segment seed),
/// covering the length prefix, the payload and the zero padding.
pub(super) fn chain_crc(prev: u32, len_le: &[u8; 4], data: &[u8], pad: usize) -> u32 {
    let mut hasher = crate::checksum::Hasher::new_with_initial(prev);
    hasher.update(len_le);
    hasher.update(data);
    if pad > 0 {
        static ZEROES: [u8; 7] = [0; 7];
        hasher.update(&ZEROES[..pad]);
    }
    hasher.finalize()
}

/// Read one mapped segment, feeding transactions to `f`. Returns the highest
/// lsn seen so far and the end of its valid prefix. Records are framed, so a
/// sequential walk over the mapping is enough to resume at any floor without
/// buffering decoded transactions.
/// Restore a reference-form transaction into the inline `WalTxn` that the
/// apply paths consume. Each reference is read from its blob, length/header/
/// CRC verified, then decoded back into the original record. Any mismatch is
/// `CorruptData` — replay must never substitute an old or empty value.
pub(super) fn restore_txn(blobs: &WalBlobs, disk: &WalTxnOnDisk) -> Result<WalTxn> {
    use crate::storage::wal_blobs::kind as blob_kind;
    let mut ops = Vec::with_capacity(disk.ops.len());
    for record in &disk.ops {
        let op = match record {
            WalRecordOnDisk::UpsertRef { id, blob } => {
                if blob.kind != blob_kind::DENSE_UPSERT {
                    return Err(VectorSearchError::CorruptData(format!(
                        "blob kind {} for upsert of {id}",
                        blob.kind
                    )));
                }
                let bytes = blobs.read(blob)?;
                let point: WalPoint = postcard::from_bytes(&bytes)?;
                if point.id != *id {
                    return Err(VectorSearchError::CorruptData(format!(
                        "blob id {} does not match WAL id {id}",
                        point.id
                    )));
                }
                WalRecord::Upsert { point }
            }
            WalRecordOnDisk::SetPayloadRef { point_id, blob } => {
                if blob.kind != blob_kind::PAYLOAD_SET {
                    return Err(VectorSearchError::CorruptData(format!(
                        "blob kind {} for payload of {point_id}",
                        blob.kind
                    )));
                }
                let bytes = blobs.read(blob)?;
                let payload: Option<String> = postcard::from_bytes(&bytes)?;
                WalRecord::SetPayload {
                    point_id: point_id.clone(),
                    payload,
                }
            }
            WalRecordOnDisk::UpsertVectorsRef { id, blob } => {
                if blob.kind != blob_kind::VECTORS_UPSERT {
                    return Err(VectorSearchError::CorruptData(format!(
                        "blob kind {} for vectors of {id}",
                        blob.kind
                    )));
                }
                let bytes = blobs.read(blob)?;
                let (vectors, payload): (
                    BTreeMap<String, crate::types::VectorData>,
                    Option<String>,
                ) = postcard::from_bytes(&bytes)?;
                WalRecord::UpsertVectors {
                    id: id.clone(),
                    vectors,
                    payload,
                }
            }
            WalRecordOnDisk::PatchNamedVectorsRef { id, blob } => {
                if blob.kind != blob_kind::NAMED_PATCH {
                    return Err(VectorSearchError::CorruptData(format!(
                        "blob kind {} for named patch of {id}",
                        blob.kind
                    )));
                }
                let bytes = blobs.read(blob)?;
                let vectors: BTreeMap<String, crate::types::VectorData> =
                    postcard::from_bytes(&bytes)?;
                WalRecord::PatchNamedVectors {
                    id: id.clone(),
                    vectors,
                }
            }
            WalRecordOnDisk::Delete { point_id } => WalRecord::Delete {
                point_id: point_id.clone(),
            },
            WalRecordOnDisk::UpsertInline { id, data } => {
                let point: WalPoint = postcard::from_bytes(data)?;
                if point.id != *id {
                    return Err(VectorSearchError::CorruptData(format!(
                        "inline id {} does not match WAL id {id}",
                        point.id
                    )));
                }
                WalRecord::Upsert { point }
            }
            WalRecordOnDisk::SetPayloadInline { point_id, data } => {
                let payload: Option<String> = postcard::from_bytes(data)?;
                WalRecord::SetPayload {
                    point_id: point_id.clone(),
                    payload,
                }
            }
            WalRecordOnDisk::UpsertVectorsInline { id, data } => {
                let (vectors, payload): (
                    BTreeMap<String, crate::types::VectorData>,
                    Option<String>,
                ) = postcard::from_bytes(data)?;
                WalRecord::UpsertVectors {
                    id: id.clone(),
                    vectors,
                    payload,
                }
            }
            WalRecordOnDisk::PatchNamedVectorsInline { id, data } => {
                let vectors: BTreeMap<String, crate::types::VectorData> =
                    postcard::from_bytes(data)?;
                WalRecord::PatchNamedVectors {
                    id: id.clone(),
                    vectors,
                }
            }
            WalRecordOnDisk::DeleteBatch { point_ids } => WalRecord::DeleteBatch {
                point_ids: point_ids.clone(),
            },
            WalRecordOnDisk::Compact => WalRecord::Compact,
            WalRecordOnDisk::Quantize => WalRecord::Quantize,
            WalRecordOnDisk::DeletePayloadKeys { point_id, keys } => WalRecord::DeletePayloadKeys {
                point_id: point_id.clone(),
                keys: keys.clone(),
            },
            WalRecordOnDisk::SetPayloadField {
                point_id,
                key,
                value,
            } => WalRecord::SetPayloadField {
                point_id: point_id.clone(),
                key: key.clone(),
                value: value.clone(),
            },
        };
        ops.push(op);
    }
    Ok(WalTxn {
        txn_id: disk.txn_id,
        ops,
    })
}
