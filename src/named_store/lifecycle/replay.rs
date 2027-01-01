//! Split out of the named-store lifecycle.

use super::*;

impl NamedStore {
    pub(super) fn replay_txn(&self, txn: &WalTxn) -> Result<()> {
        let mut inner = self.inner.lock();
        // Replay mutates authoritative rows without going through the
        // incremental ANN maintenance, so every published graph is marked
        // unknown and gets rebuilt at the next checkpoint. Without this the
        // graph's row hash would still claim the pre-replay row set.
        let mut touched_vectors = false;
        for record in &txn.ops {
            match record {
                WalRecord::UpsertVectors {
                    id,
                    vectors,
                    payload,
                } => {
                    self.apply_upsert(&mut inner, id.clone(), vectors.clone(), payload.clone())?;
                    touched_vectors = true;
                }
                WalRecord::PatchNamedVectors { id, vectors } => {
                    self.apply_patch(&mut inner, id.clone(), vectors.clone())?;
                    touched_vectors = true;
                }
                WalRecord::Delete { point_id } => {
                    if let Some(slot) = inner.reverse.get_str(point_id) {
                        inner.tombstone_slot(slot);
                        touched_vectors = true;
                    }
                }
                WalRecord::DeleteBatch { point_ids } => {
                    for point_id in point_ids {
                        if let Some(slot) = inner.reverse.get_str(point_id) {
                            inner.tombstone_slot(slot);
                            touched_vectors = true;
                        }
                    }
                }
                WalRecord::SetPayload { point_id, payload } => {
                    let Some(slot) = inner.reverse.get_str(point_id) else {
                        continue;
                    };
                    let delta = if let Some(Some(point)) = inner.points.get_mut(slot as usize) {
                        let payload = payload
                            .as_ref()
                            .map(|p| serde_json::from_str(p))
                            .transpose()?;
                        point.replace_payload(payload)
                    } else {
                        0
                    };
                    inner.apply_payload_delta(delta);
                }
                WalRecord::DeletePayloadKeys { point_id, keys } => {
                    let Some(slot) = inner.reverse.get_str(point_id) else {
                        continue;
                    };
                    let delta = if let Some(Some(point)) = inner.points.get_mut(slot as usize) {
                        if let Some(payload) = &mut point.payload {
                            for key in keys {
                                payload.remove(key);
                            }
                        }
                        point.touch_payload()
                    } else {
                        0
                    };
                    inner.apply_payload_delta(delta);
                }
                WalRecord::SetPayloadField {
                    point_id,
                    key,
                    value,
                } => {
                    let Some(slot) = inner.reverse.get_str(point_id) else {
                        continue;
                    };
                    let delta = if let Some(Some(point)) = inner.points.get_mut(slot as usize) {
                        let payload = point.payload.get_or_insert_with(Default::default);
                        let value: serde_json::Value = serde_json::from_str(value)?;
                        payload.insert(key.clone(), value);
                        point.touch_payload()
                    } else {
                        0
                    };
                    inner.apply_payload_delta(delta);
                }
                WalRecord::Compact => {}
                WalRecord::Upsert { .. } | WalRecord::Quantize => {
                    return Err(VectorSearchError::CorruptData(format!(
                        "unexpected WAL record in named collection {}",
                        self.dir.display()
                    )));
                }
            }
        }
        if touched_vectors {
            for index in self.ann.load().values() {
                index.mark_needs_rebuild();
            }
        }
        Ok(())
    }

    /// Apply an already-validated upsert as a pure state transition.
    ///
    /// Space names, kinds, dimensions, capacity and payload JSON were checked
    /// in `write::validate_records` before the WAL append, so replay never
    /// re-validates a persisted transaction.
    /// Decode one space's encoded vector into an owned payload (fetch paths).
    pub(in crate::named_store) fn decode_space_data(
        &self,
        space: &str,
        bytes: &[u8],
    ) -> Option<crate::types::VectorData> {
        let (dtype, params) = self
            .dtype_map
            .get(space)
            .copied()
            .unwrap_or((crate::types::VectorDataType::F32, DtypeParams::default()));
        if dtype == crate::types::VectorDataType::F32 {
            return crate::storage::point_blobs::decode_vector(bytes).map(|v| v.to_data());
        }
        let qparams = crate::distance::dtype::QuantParams {
            scale: params.scale,
            zero_point: params.zero_point,
        };
        crate::storage::point_blobs::decode_vector_typed(bytes, qparams).ok()
    }
}
