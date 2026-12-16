//! WAL record model with inline data.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::{RECORD_ALIGN, RECORD_HEADER_LEN};
use crate::error::{Result, VectorSearchError};
use crate::types::VectorPoint;

/// One transaction: a batch of operations applied atomically to a collection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalTxn {
    /// Monotonic transaction id assigned by the WAL.
    pub txn_id: u64,
    /// Operations applied atomically in this transaction.
    pub ops: Vec<WalRecord>,
}

/// A point as persisted in the WAL. The id is a string and the payload is
/// JSON-encoded because postcard cannot encode untagged enums (`PointId`,
/// `serde_json::Value`) — same choice as `keys.bin`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalPoint {
    /// External point id.
    pub id: String,
    /// Dense vector in the default vector space.
    pub vector: Vec<f32>,
    /// JSON-encoded payload.
    pub payload: Option<String>,
}

impl WalPoint {
    /// Build a WAL point from an in-memory `VectorPoint`, validating that it
    /// carries exactly the default vector space and JSON-encoding the payload.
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

    /// Restore an in-memory `VectorPoint` from the stored fields, decoding
    /// the JSON payload.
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
    /// Full-point dense upsert.
    Upsert {
        /// The point to upsert.
        point: WalPoint,
    },
    /// Deletes a single point by external id.
    Delete {
        /// External point id of the point to delete.
        point_id: String,
    },
    /// Deletes many points in one batch.
    DeleteBatch {
        /// External point ids of the points to delete.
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
        /// External point id of the point to update.
        point_id: String,
        /// JSON-encoded replacement payload; `None` clears the payload.
        payload: Option<String>,
    },
    /// Remove specific keys from a point's payload. The remaining keys are
    /// preserved; if the point has no payload this is a no-op.
    DeletePayloadKeys {
        /// External point id of the point to update.
        point_id: String,
        /// Payload keys to remove.
        keys: Vec<String>,
    },
    /// Set a single key on a point's payload (merge semantics). A missing
    /// payload is created containing just this key; all other keys are
    /// preserved. The value is JSON-encoded because postcard cannot encode
    /// `serde_json::Value` (untagged enum).
    SetPayloadField {
        /// External point id of the point to update.
        point_id: String,
        /// Payload key to set.
        key: String,
        /// JSON-encoded value to store under `key`.
        value: String,
    },
    /// Upsert a point with one or more named vector spaces. Kind collections
    /// require exactly the default space; named collections accept the full
    /// declared map. The dense store rejects this variant.
    UpsertVectors {
        /// External point id of the point being upserted.
        id: String,
        /// Named vector spaces carried by the point.
        vectors: BTreeMap<String, crate::types::VectorData>,
        /// JSON-encoded payload.
        payload: Option<String>,
    },
    /// Replace selected named spaces of an existing point, preserving all
    /// other spaces and the point's slot.
    PatchNamedVectors {
        /// External point id of the point being patched.
        id: String,
        /// Named spaces to replace, preserving all others.
        vectors: BTreeMap<String, crate::types::VectorData>,
    },
}

/// On-disk form of a single mutation. Data travels inside the record
/// itself, so one group-commit batch pays one visibility publish plus one
/// flush. Variants are only ever appended here, never reordered or removed
/// without a checkpoint-drained upgrade: postcard numbers them by position.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) enum WalRecordOnDisk {
    /// Dense upsert carrying the full point.
    Upsert {
        id: String,
        point: WalPoint,
    },
    Delete {
        point_id: String,
    },
    DeleteBatch {
        point_ids: Vec<String>,
    },
    Compact,
    Quantize,
    /// Payload set carrying the full JSON payload.
    SetPayload {
        point_id: String,
        payload: Option<String>,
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
    /// Named upsert carrying the full space map and payload.
    UpsertVectors {
        id: String,
        vectors: BTreeMap<String, crate::types::VectorData>,
        payload: Option<String>,
    },
    /// Named patch carrying the full patched space map.
    PatchNamedVectors {
        id: String,
        vectors: BTreeMap<String, crate::types::VectorData>,
    },
}

/// On-disk transaction carrying inline vectors and JSON.
#[derive(Serialize, Deserialize)]
pub(super) struct WalTxnOnDisk {
    pub(super) txn_id: u64,
    pub(super) ops: Vec<WalRecordOnDisk>,
}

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

/// Restore an on-disk transaction into the `WalTxn` that the apply paths
/// consume. Any id mismatch is `CorruptData`.
pub(super) fn restore_txn(disk: &WalTxnOnDisk) -> Result<WalTxn> {
    let mut ops = Vec::with_capacity(disk.ops.len());
    for record in &disk.ops {
        let op = match record {
            WalRecordOnDisk::Upsert { id, point } => {
                if point.id != *id {
                    return Err(VectorSearchError::CorruptData(format!(
                        "wal id {} does not match record id {id}",
                        point.id
                    )));
                }
                WalRecord::Upsert {
                    point: point.clone(),
                }
            }
            WalRecordOnDisk::SetPayload { point_id, payload } => WalRecord::SetPayload {
                point_id: point_id.clone(),
                payload: payload.clone(),
            },
            WalRecordOnDisk::UpsertVectors {
                id,
                vectors,
                payload,
            } => WalRecord::UpsertVectors {
                id: id.clone(),
                vectors: vectors.clone(),
                payload: payload.clone(),
            },
            WalRecordOnDisk::PatchNamedVectors { id, vectors } => WalRecord::PatchNamedVectors {
                id: id.clone(),
                vectors: vectors.clone(),
            },
            WalRecordOnDisk::Delete { point_id } => WalRecord::Delete {
                point_id: point_id.clone(),
            },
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
