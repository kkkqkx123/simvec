//! Split out of the named-store lifecycle.

use super::*;

impl NamedStore {
    pub(super) fn view_space<'a>(
        &self,
        space: &str,
        bytes: &'a [u8],
        scratch: &'a mut Vec<f32>,
    ) -> Option<crate::types::VectorView<'a>> {
        let (dtype, params) = self
            .dtype_map
            .get(space)
            .copied()
            .unwrap_or((crate::types::VectorDataType::F32, DtypeParams::default()));
        let qparams = crate::distance::dtype::QuantParams {
            scale: params.scale,
            zero_point: params.zero_point,
        };
        crate::storage::point_blobs::view_for_score(bytes, dtype, qparams, scratch)
    }

    /// Encode one space's vector with that space's element dtype.
    pub(super) fn encode_space(&self, space: &str, data: &VectorData) -> Result<Vec<u8>> {
        let (dtype, params) = self
            .dtype_map
            .get(space)
            .copied()
            .unwrap_or((crate::types::VectorDataType::F32, DtypeParams::default()));
        let qparams = crate::distance::dtype::QuantParams {
            scale: params.scale,
            zero_point: params.zero_point,
        };
        Ok(crate::storage::point_blobs::encode_vector_typed(data, dtype, qparams)?.0)
    }

    /// Store one space's vector for a point. Multi spaces go to their arena,
    /// reusing `slot_hint` (the point's previous arena slot, when it had one)
    /// so capacity is reused in place; every other kind appends to its column.
    /// Returns the blob handle and, for a Multi space, the arena slot used.
    pub(super) fn store_space(
        &self,
        space: &str,
        data: &VectorData,
        slot_hint: Option<u32>,
    ) -> Result<(BlobRef, Option<u32>)> {
        if let VectorData::Multi(multi) = data {
            let meta = self.space_meta(space).ok_or_else(|| {
                VectorSearchError::InvalidConfig(format!("unknown named-vector space {space}"))
            })?;
            let arena = self.multi_of(space).ok_or_else(|| {
                VectorSearchError::Internal(format!("missing Multi arena for space {space}"))
            })?;
            let slot = slot_hint.unwrap_or_else(|| arena.slots() as u32);
            let blob = arena.put(slot, meta.vector_size, &multi.flat)?;
            return Ok((blob, Some(slot)));
        }
        let bytes = self.encode_space(space, data)?;
        Ok((self.space_blobs(space).append(&bytes)?, None))
    }

    pub(in crate::named_store) fn apply_upsert(
        &self,
        inner: &mut Inner,
        id: String,
        vectors: BTreeMap<String, VectorData>,
        payload: Option<String>,
    ) -> Result<()> {
        let payload: Option<Payload> = payload
            .as_ref()
            .map(|p| serde_json::from_str(p))
            .transpose()?;
        let old_slot = inner.reverse.get_str(&id);
        let old_point = old_slot.and_then(|s| inner.points[s as usize].clone());
        let slot = inner.points.len() as u32;
        let mut stored: BTreeMap<u16, BlobRef> = BTreeMap::new();
        let mut arena_slots: BTreeMap<u16, u32> = BTreeMap::new();
        for (space, data) in &vectors {
            let index = self.order_of(space).ok_or_else(|| {
                VectorSearchError::InvalidConfig(format!("unknown named-vector space {space}"))
            })?;
            let hint = old_point
                .as_ref()
                .and_then(|p| p.arena_slots.get(&index).copied());
            let (blob, arena_slot) = self.store_space(space, data, hint)?;
            stored.insert(index, blob);
            if let Some(slot) = arena_slot {
                arena_slots.insert(index, slot);
            }
            if let VectorData::Sparse { indices, values } = data {
                if let Some(postings) = self.postings_of(space) {
                    inner.index_sparse(&postings, space, slot, indices, values)?;
                }
            }
        }
        // A partial upsert keeps every undeclared space byte-for-byte. Their
        // postings must be rebound to the new slot, but their vectors are not
        // re-encoded or copied. Multi spaces keep both their arena blob and
        // their stable arena slot, so capacity is still reused in place.
        if let Some(old) = old_point {
            for (index, blob) in &old.blobs {
                if stored.contains_key(index) {
                    continue;
                }
                stored.insert(*index, *blob);
                if let Some(arena_slot) = old.arena_slots.get(index) {
                    arena_slots.insert(*index, *arena_slot);
                    continue;
                }
                let Some(space) = self.space_at(*index) else {
                    continue;
                };
                let Some(postings) = self.postings_of(space) else {
                    continue;
                };
                let column = self.space_blobs(space);
                let reader = column.reader();
                let bytes = reader.bytes(*blob).ok_or_else(|| {
                    VectorSearchError::CorruptData(format!(
                        "point {id} references a missing {space} blob"
                    ))
                })?;
                let mut scratch = Vec::new();
                let view = self.view_space(space, bytes, &mut scratch).ok_or_else(|| {
                    VectorSearchError::CorruptData(format!("undecodable {space} vector"))
                })?;
                inner.index_view(&postings, space, slot, view)?;
            }
        }
        if let Some(old_slot) = old_slot {
            inner.tombstone_slot(old_slot);
            self.unregister_slot_index(inner, old_slot);
        }
        let payload_bytes = NamedPoint::payload_len(payload.as_ref());
        inner.reverse.insert_str(&id, slot);
        inner.points.push(Some(NamedPoint {
            id: PointId::from(id),
            blobs: stored,
            arena_slots,
            payload,
            payload_bytes,
            payload_blob: None,
        }));
        inner.resident_payload_bytes = inner
            .resident_payload_bytes
            .saturating_add(payload_bytes);
        inner.live_count += 1;
        self.sync_slot_index(inner, slot);
        Ok(())
    }

    /// Apply an already-validated named-space patch. Only the targeted
    /// columns are re-encoded; untouched columns are reused by reference.
    ///
    /// K-3b: the point keeps its slot. New blobs are appended to their columns
    /// and `inner.points[slot]` is updated in place, exactly as a payload
    /// update does. Untouched sparse spaces do zero work; patched sparse
    /// spaces get a differential `update_slot` (old terms removed, new terms
    /// upserted) instead of a full re-inversion. Returns the patched slot when
    /// a dense space changed its vector (so the caller can rewire its ANN
    /// node), or `None` for a sparse/Multi-only patch.
    pub(in crate::named_store) fn apply_patch(
        &self,
        inner: &mut Inner,
        id: String,
        vectors: BTreeMap<String, VectorData>,
    ) -> Result<Option<u32>> {
        let Some(slot) = inner.reverse.get_str(&id) else {
            return Ok(None);
        };
        let Some(existing) = inner.points[slot as usize].clone() else {
            return Err(VectorSearchError::CorruptData(format!(
                "point {id} has no slot"
            )));
        };
        let mut stored = existing.blobs.clone();
        let mut arena_slots = existing.arena_slots.clone();
        let mut dense_changed = false;

        // Decode each patched sparse space's OLD term set from its current
        // blob before we overwrite the handle, so the posting update can be
        // a symmetric-difference rather than a full re-inversion.
        let mut sparse_old: BTreeMap<u16, Vec<u32>> = BTreeMap::new();
        for (space, data) in &vectors {
            let index = self.order_of(space).ok_or_else(|| {
                VectorSearchError::CorruptData(format!("patch targets unknown space {space}"))
            })?;
            if matches!(data, VectorData::Sparse { .. }) {
                if let Some(old_blob) = existing.blobs.get(&index) {
                    let column = self.space_blobs(space);
                    let reader = column.reader();
                    if let Some(bytes) = reader.bytes(*old_blob) {
                        let mut scratch = Vec::new();
                        if let Some(VectorView::Sparse { indices, .. }) =
                            self.view_space(space, bytes, &mut scratch)
                        {
                            sparse_old.insert(index, indices.to_vec());
                        }
                    }
                }
            }
            if matches!(data, VectorData::Dense(_) | VectorData::Multi(_)) {
                dense_changed = true;
            }
        }

        for (space, data) in &vectors {
            let index = self.order_of(space).ok_or_else(|| {
                VectorSearchError::CorruptData(format!("patch targets unknown space {space}"))
            })?;
            let hint = existing.arena_slots.get(&index).copied();
            let (blob, arena_slot) = self.store_space(space, data, hint)?;
            stored.insert(index, blob);
            match arena_slot {
                Some(arena_slot) => {
                    arena_slots.insert(index, arena_slot);
                }
                None => {
                    arena_slots.remove(&index);
                }
            }
            // Differential posting update for the patched sparse space only.
            // Untouched spaces are never re-inverted. `update_slot` is called
            // with old_slot == new_slot (in-place), which is the K-3b case.
            if let VectorData::Sparse { indices, values } = data {
                if let Some(postings) = self.postings_of(space) {
                    let old = sparse_old.get(&index).map(Vec::as_slice).unwrap_or(&[]);
                    postings.update_slot(slot, old, indices, values)?;
                    let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt();
                    inner
                        .norms
                        .entry(space.clone())
                        .or_default()
                        .insert(slot, norm);
                }
            }
        }

        // In-place point update: no tombstone, no push, no live_count change,
        // no reverse remap. The slot is stable across the patch.
        let point = inner.points[slot as usize]
            .as_mut()
            .ok_or_else(|| VectorSearchError::CorruptData(format!("point {id} has no slot")))?;
        point.blobs = stored;
        point.arena_slots = arena_slots;
        // Payload and id are unchanged by a vector patch.
        self.sync_slot_index(inner, slot);
        Ok(if dense_changed { Some(slot) } else { None })
    }

    /// Validate a patch against the declared spaces before it reaches the WAL.
    pub(in crate::named_store) fn validate_patch(
        &self,
        vectors: &BTreeMap<String, VectorData>,
    ) -> Result<()> {
        for (name, data) in vectors {
            let Some(space) = self.space_meta(name) else {
                return Err(VectorSearchError::InvalidConfig(format!(
                    "unknown named-vector space {name}"
                )));
            };
            if data.kind() != space.kind {
                return Err(VectorSearchError::InvalidConfig(format!(
                    "space {name} kind is {}, payload kind is {}",
                    space.kind.as_name(),
                    data.kind().as_name()
                )));
            }
            let max_vectors = space
                .multi_config
                .map_or(1, |multi| multi.max_vectors_per_point);
            data.validate(space.vector_size, max_vectors)?;
        }
        Ok(())
    }

    /// Validate a whole point against the declared space set.
    pub(in crate::named_store) fn validate_vectors(
        &self,
        vectors: &BTreeMap<String, VectorData>,
    ) -> Result<()> {
        let spaces = self.spaces.read();
        if vectors.len() != spaces.len() {
            return Err(VectorSearchError::InvalidConfig(format!(
                "named point carries {} spaces but the collection declares {}",
                vectors.len(),
                spaces.len()
            )));
        }
        for (name, data) in vectors {
            let Some(space) = spaces.get(name) else {
                return Err(VectorSearchError::InvalidConfig(format!(
                    "unknown named-vector space {name}"
                )));
            };
            if data.kind() != space.kind {
                return Err(VectorSearchError::InvalidConfig(format!(
                    "space {name} kind is {}, payload kind is {}",
                    space.kind.as_name(),
                    data.kind().as_name()
                )));
            }
            let max_vectors = space
                .multi_config
                .map_or(1, |multi| multi.max_vectors_per_point);
            data.validate(space.vector_size, max_vectors)?;
        }
        Ok(())
    }

    /// Structural validation of a stored space vector (snapshot restore).
    pub(super) fn check_view(
        &self,
        space: &str,
        data: &crate::types::VectorView<'_>,
    ) -> Result<()> {
        use crate::types::VectorView;
        let Some(meta) = self.space_meta(space) else {
            return Err(VectorSearchError::CorruptData(format!(
                "stored payload references unknown space {space}"
            )));
        };
        if data.kind() != meta.kind {
            return Err(VectorSearchError::CorruptData(format!(
                "space {space} kind is {}, stored payload kind is {}",
                meta.kind.as_name(),
                data.kind().as_name()
            )));
        }
        match data {
            VectorView::Dense(values) => {
                if values.len() != meta.vector_size {
                    return Err(VectorSearchError::CorruptData(format!(
                        "space {space} holds {} values, expected {}",
                        values.len(),
                        meta.vector_size
                    )));
                }
            }
            VectorView::Sparse { indices, values } => {
                if indices.len() != values.len() {
                    return Err(VectorSearchError::CorruptData(format!(
                        "space {space} holds a ragged sparse vector"
                    )));
                }
                if let Some(&last) = indices.last() {
                    if last as usize >= meta.vector_size {
                        return Err(VectorSearchError::CorruptData(format!(
                            "space {space} term {last} exceeds the vocabulary bound {}",
                            meta.vector_size
                        )));
                    }
                }
            }
            VectorView::Multi { flat, dim } => {
                if *dim != meta.vector_size {
                    return Err(VectorSearchError::CorruptData(format!(
                        "space {space} multi dimension {dim} differs from the declared {}",
                        meta.vector_size
                    )));
                }
                let count = flat.len() / (*dim).max(1);
                let cap = meta
                    .multi_config
                    .map_or(1, |multi| multi.max_vectors_per_point)
                    .max(1);
                if count == 0 || count > cap {
                    return Err(VectorSearchError::CorruptData(format!(
                        "space {space} multi vector has {count} sub-vectors, limit {cap}"
                    )));
                }
            }
        }
        Ok(())
    }
}
