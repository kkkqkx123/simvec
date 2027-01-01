//! Split out of the kind-store lifecycle.

use super::*;

impl KindStore {
    pub(in crate::kind_store) fn apply_upsert(
        &self,
        inner: &mut Inner,
        id: String,
        data: VectorData,
        payload: Option<String>,
    ) -> Result<()> {
        let payload: Option<Payload> = payload
            .as_ref()
            .map(|p| serde_json::from_str(p))
            .transpose()?;
        // Sparse overwrites allocate a new slot and tombstone the old one:
        // postings are keyed by slot. Multi has no postings and its arena can
        // reuse capacity in place, so an existing id keeps its slot.
        let existing = inner.reverse.get_str(&id);
        let reuse_slot = self.multi().is_some() && existing.is_some();
        let slot = if reuse_slot {
            existing.expect("checked above")
        } else {
            if let Some(slot) = existing {
                inner.tombstone_slot(slot);
                self.unregister_slot_index(inner, slot);
            }
            inner.points.len() as u32
        };
        let params = crate::distance::dtype::QuantParams {
            scale: self.dtype_params.scale,
            zero_point: self.dtype_params.zero_point,
        };
        let blob = if let (Some(arena), VectorData::Multi(multi)) = (self.multi(), &data) {
            arena.put(slot, self.dim, &multi.flat)?
        } else {
            let (encoded, _) =
                crate::storage::point_blobs::encode_vector_typed(&data, self.dtype, params)?;
            self.blobs.load().append(&encoded)?
        };
        if let VectorData::Sparse { indices, values } = &data {
            inner.index_sparse(&self.postings.load(), slot, indices, values)?;
        }
        inner.reverse.insert_str(&id, slot);
        let payload_bytes = KindPoint::payload_len(payload.as_ref());
        let point = KindPoint {
            id: PointId::from(id),
            blob,
            payload,
            payload_bytes,
            payload_blob: None,
        };
        if reuse_slot {
            if let Some(old) = inner.points[slot as usize].take() {
                inner.resident_payload_bytes = inner
                    .resident_payload_bytes
                    .saturating_sub(old.payload_bytes);
            }
            inner.points[slot as usize] = Some(point);
            inner.resident_payload_bytes = inner
                .resident_payload_bytes
                .saturating_add(payload_bytes);
        } else {
            inner.points.push(Some(point));
            inner.resident_payload_bytes = inner
                .resident_payload_bytes
                .saturating_add(payload_bytes);
            inner.live_count += 1;
        }
        self.sync_slot_index(inner, slot);
        Ok(())
    }

    pub(in crate::kind_store) fn validate_data(&self, data: &VectorData) -> Result<()> {
        if data.kind() != self.kind {
            return Err(VectorSearchError::InvalidConfig(format!(
                "collection kind is {}, payload kind is {}",
                self.kind.as_name(),
                data.kind().as_name()
            )));
        }
        data.validate(self.dim, self.max_vectors_per_point.max(1))
    }

    /// Structural validation of a decoded view (snapshot restore). Everything
    /// that could make a query wrong — kind mismatch, ragged arrays, terms
    /// beyond the declared bound — is checked here; the array contents were
    /// validated when the point was written.
    pub(super) fn check_view(&self, data: &crate::types::VectorView<'_>) -> Result<()> {
        use crate::types::VectorView;
        if data.kind() != self.kind {
            return Err(VectorSearchError::CorruptData(format!(
                "collection kind is {}, stored payload kind is {}",
                self.kind.as_name(),
                data.kind().as_name()
            )));
        }
        match data {
            VectorView::Dense(values) => {
                if values.len() != self.dim {
                    return Err(VectorSearchError::CorruptData(format!(
                        "stored dense vector has {} values, expected {}",
                        values.len(),
                        self.dim
                    )));
                }
            }
            VectorView::Sparse { indices, values } => {
                if indices.len() != values.len() {
                    return Err(VectorSearchError::CorruptData(
                        "stored sparse vector is ragged".to_string(),
                    ));
                }
                if let Some(&last) = indices.last() {
                    if last as usize >= self.dim {
                        return Err(VectorSearchError::CorruptData(format!(
                            "stored sparse term {last} exceeds the vocabulary bound {}",
                            self.dim
                        )));
                    }
                }
            }
            VectorView::Multi { flat, dim } => {
                if *dim != self.dim {
                    return Err(VectorSearchError::CorruptData(format!(
                        "stored multi dimension {dim} differs from the declared {}",
                        self.dim
                    )));
                }
                let count = flat.len() / (*dim).max(1);
                let cap = self.max_vectors_per_point.max(1);
                if count == 0 || count > cap {
                    return Err(VectorSearchError::CorruptData(format!(
                        "stored multi vector has {count} sub-vectors, limit {cap}"
                    )));
                }
            }
        }
        Ok(())
    }
}
