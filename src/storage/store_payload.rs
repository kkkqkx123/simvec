use std::collections::HashMap;

use super::WalRecord;
use super::{CollectionStore, StoreInner};

use crate::error::{Result, VectorSearchError};
use crate::types::{Payload, PointId};


fn serialized_payload_len(payload: Option<&Payload>) -> u64 {
    payload.map_or(0, |payload| {
        serde_json::to_vec(payload)
            .map(|bytes| bytes.len() as u64)
            .unwrap_or(0)
    })
}

impl CollectionStore {
    /// Read the payload for a slot from PayloadStore.
    pub(super) fn read_payload_at(&self, slot: u32) -> Result<Option<Payload>> {
        let data = self.data_arc();
        let ps_guard = data.payload_store.load();
        let ps = ps_guard
            .as_ref()
            .as_ref()
            .expect("PayloadStore must be present");
        ps.get(slot)
    }

    /// Reject a payload that cannot fit in a single payload page.
    ///
    /// Called on the admission path (before the WAL append): a record that is
    /// logged but cannot be applied would stay in the log forever and make
    /// every later `open` fail while replaying it.
    pub(super) fn validate_payload_size(&self, payload: Option<&Payload>) -> Result<()> {
        let Some(payload) = payload else {
            return Ok(());
        };
        let bytes = serde_json::to_vec(payload)?;
        self.validate_json_bytes(&bytes)
    }

    pub(super) fn validate_json_bytes(&self, json: &[u8]) -> Result<()> {
        if let Some(max) = self.storage.max_payload_bytes {
            if json.len() as u64 > max {
                return Err(VectorSearchError::InvalidConfig(format!(
                    "payload size {} exceeds max_payload_bytes {max}",
                    json.len()
                )));
            }
        }
        self.validate_json_page_fit(json)
    }

    /// Check that an encoded value fits in one payload page (the dense page
    /// ceiling), irrespective of the optional `max_payload_bytes` cap.
    fn validate_json_page_fit(&self, json: &[u8]) -> Result<()> {
        let data = self.data_arc();
        let ps_guard = data.payload_store.load();
        let Some(ps) = ps_guard.as_ref().as_ref() else {
            return Ok(());
        };
        ps.validate_json_bytes(json)
    }

    /// Revalidate a whole batch against the payload state it will be applied
    /// to. Single-op admission checks cannot see payload growth accumulated by
    /// earlier ops in the same transaction, so this runs before the WAL append
    /// and rejects the entire batch if any encoded value would not fit a page.
    pub(super) fn validate_batch_payloads(&self, batch: &[super::queue::Ticket]) -> Result<()> {
        let inner = self.inner.write();
        let data = self.data_arc();
        let payload_guard = data.payload_store.load();
        let Some(ps) = payload_guard.as_ref().as_ref() else {
            return Ok(());
        };
        let mut working: HashMap<PointId, Option<Payload>> = HashMap::new();
        for ticket in batch {
            for op in &ticket.ops {
                let (id, next) = match op {
                    WalRecord::Upsert { point } => {
                        let id = PointId::from(point.id.as_str());
                        let payload = match &point.payload {
                            Some(json) => Some(serde_json::from_str::<Payload>(json)?),
                            None => None,
                        };
                        (id, payload)
                    }
                    WalRecord::SetPayload { point_id, payload } => {
                        let id = PointId::from(point_id.as_str());
                        let payload = match payload {
                            Some(json) => Some(serde_json::from_str::<Payload>(json)?),
                            None => None,
                        };
                        (id, payload)
                    }
                    WalRecord::DeletePayloadKeys { point_id, keys } => {
                        let id = PointId::from(point_id.as_str());
                        let mut current = self.current_payload_locked(&inner, ps, &working, &id)?;
                        if let Some(payload) = current.as_mut() {
                            for key in keys {
                                payload.remove(key.as_str());
                            }
                        }
                        (id, current)
                    }
                    WalRecord::SetPayloadField {
                        point_id,
                        key,
                        value,
                    } => {
                        let id = PointId::from(point_id.as_str());
                        let mut current = self.current_payload_locked(&inner, ps, &working, &id)?;
                        let payload = current.get_or_insert_with(Payload::new);
                        payload.insert(key.clone(), serde_json::from_str(value)?);
                        (id, current)
                    }
                    WalRecord::Delete { point_id } => {
                        working.insert(PointId::from(point_id.as_str()), None);
                        continue;
                    }
                    WalRecord::DeleteBatch { point_ids } => {
                        for point_id in point_ids {
                            working.insert(PointId::from(point_id.as_str()), None);
                        }
                        continue;
                    }
                    _ => continue,
                };
                if let Some(payload) = next.as_ref() {
                    let bytes = serde_json::to_vec(payload)?;
                    if let Some(max) = self.storage.max_payload_bytes {
                        if bytes.len() as u64 > max {
                            return Err(VectorSearchError::InvalidConfig(format!(
                                "payload size {} exceeds max_payload_bytes {max}",
                                bytes.len()
                            )));
                        }
                    }
                    ps.validate_json_bytes(&bytes)?;
                }
                working.insert(id, next);
            }
        }
        Ok(())
    }

    /// Net positive payload growth of a batch relative to the payloads it will
    /// replace. Upserts allocate a new slot, so their new payload is charged in
    /// full; whole-payload and field replacements are charged only by the
    /// positive delta, so replacing a payload with a smaller or equal one is
    /// not treated as growth and remains admissible when over budget.
    pub(super) fn payload_growth_projection_locked(
        &self,
        inner: &StoreInner,
        ops: &[WalRecord],
    ) -> Result<u64> {
        let data = self.data_arc();
        let ps_guard = data.payload_store.load();
        let Some(ps) = ps_guard.as_ref().as_ref() else {
            return Ok(0);
        };
        let mut working: HashMap<PointId, Option<Payload>> = HashMap::new();
        let mut growth = 0u64;
        for op in ops {
            match op {
                WalRecord::Upsert { point } => {
                    let id = PointId::from(point.id.as_str());
                    let parsed = point
                        .payload
                        .as_ref()
                        .map(|json| serde_json::from_str::<Payload>(json))
                        .transpose()?;
                    let new_len = point.payload.as_ref().map_or(0, |s| s.len() as u64);
                    growth = growth.saturating_add(new_len);
                    working.insert(id, parsed);
                }
                WalRecord::SetPayload { point_id, payload } => {
                    let id = PointId::from(point_id.as_str());
                    let parsed = payload
                        .as_ref()
                        .map(|json| serde_json::from_str::<Payload>(json))
                        .transpose()?;
                    let old = self.current_payload_locked(inner, ps, &working, &id)?;
                    let old_len = serialized_payload_len(old.as_ref());
                    let new_len = serialized_payload_len(parsed.as_ref());
                    growth = growth.saturating_add(new_len.saturating_sub(old_len));
                    working.insert(id, parsed);
                }
                WalRecord::SetPayloadField {
                    point_id,
                    key,
                    value,
                } => {
                    let id = PointId::from(point_id.as_str());
                    let old = self.current_payload_locked(inner, ps, &working, &id)?;
                    let old_len = serialized_payload_len(old.as_ref());
                    let value: serde_json::Value = serde_json::from_str(value)?;
                    let mut payload = old.unwrap_or_default();
                    payload.insert(key.clone(), value);
                    let new_len = serialized_payload_len(Some(&payload));
                    growth = growth.saturating_add(new_len.saturating_sub(old_len));
                    working.insert(id, Some(payload));
                }
                WalRecord::DeletePayloadKeys { point_id, keys } => {
                    let id = PointId::from(point_id.as_str());
                    let old = self.current_payload_locked(inner, ps, &working, &id)?;
                    let old_len = serialized_payload_len(old.as_ref());
                    let mut payload = old;
                    if let Some(payload) = payload.as_mut() {
                        for key in keys {
                            payload.remove(key.as_str());
                        }
                    }
                    let new_len = serialized_payload_len(payload.as_ref());
                    growth = growth.saturating_add(new_len.saturating_sub(old_len));
                    working.insert(id, payload);
                }
                WalRecord::Delete { point_id } => {
                    working.insert(PointId::from(point_id.as_str()), None);
                }
                WalRecord::DeleteBatch { point_ids } => {
                    for point_id in point_ids {
                        working.insert(PointId::from(point_id.as_str()), None);
                    }
                }
                _ => {}
            }
        }
        Ok(growth)
    }

    fn current_payload_locked(
        &self,
        inner: &StoreInner,
        ps: &super::SegmentPayloadStore,
        working: &HashMap<PointId, Option<Payload>>,
        id: &PointId,
    ) -> Result<Option<Payload>> {
        if let Some(current) = working.get(id) {
            return Ok(current.clone());
        }
        let Some(slot) = inner.lookup_slot(id) else {
            return Ok(None);
        };
        if self.data_arc().tombstones.load().bit(slot as usize) {
            return Ok(None);
        }
        ps.get(slot)
    }

    /// Write a payload for a slot to PayloadStore.
    pub(super) fn write_payload_at(
        &self,
        slot: u32,
        payload: Option<&Payload>,
        lsn: u64,
    ) -> Result<()> {
        let data = self.data_arc();
        let ps_guard = data.payload_store.load();
        let ps = ps_guard
            .as_ref()
            .as_ref()
            .expect("PayloadStore must be present");
        ps.put_at(slot, payload, lsn)
    }

    /// Delete specific keys from a slot's payload in PayloadStore.
    pub(super) fn delete_keys_at(&self, slot: u32, keys: &[&str], lsn: u64) -> Result<()> {
        let data = self.data_arc();
        let ps_guard = data.payload_store.load();
        let ps = ps_guard
            .as_ref()
            .as_ref()
            .expect("PayloadStore must be present");
        ps.delete_keys_at(slot, keys, lsn)
    }

    /// Merge the given fields into a slot's payload in PayloadStore.
    pub(super) fn merge_payload_at(&self, slot: u32, partial: &Payload, lsn: u64) -> Result<()> {
        let data = self.data_arc();
        let ps_guard = data.payload_store.load();
        let ps = ps_guard
            .as_ref()
            .as_ref()
            .expect("PayloadStore must be present");
        ps.merge_at(
            slot,
            partial.iter().map(|(k, v)| (k.clone(), v.clone())),
            lsn,
        )
    }

    /// Re-index a slot's pre-filter structures after a non-upsert payload
    /// mutation (`SetPayload`/`SetPayloadField`/`DeletePayloadKeys`). The
    /// bitmap is conservative but must reflect current values: `build_mask`
    /// ANDs condition masks together, so an unregistered value would
    /// produce an all-zero candidate mask and wrongly exclude matches.
    pub(super) fn refresh_filter_bitmap_locked(&self, inner: &mut StoreInner, slot: u32) {
        let payload = self.read_payload_at(slot).ok().flatten();
        inner.filter_bitmap.register_slot(slot, payload.as_ref());
        inner.payload_indexes.register_slot(slot, payload.as_ref());
    }

    /// Replace the payload for a single point. The point must exist and not
    /// be tombstoned. The entire payload map is replaced atomically via a
    /// WAL-backed transaction.
    pub fn set_payload(&self, id: &PointId, payload: Payload) -> Result<()> {
        self.live_slot_of(id)?;
        let json = serde_json::to_string(&payload)?;
        self.apply_ops(&[WalRecord::SetPayload {
            point_id: id.to_string(),
            payload: Some(json),
        }])
    }

    /// Set a single field on a point's payload (merge semantics). A missing
    /// payload is created containing just this field; all other keys are
    /// preserved. Applied atomically via a WAL-backed transaction.
    pub fn set_payload_field(
        &self,
        id: &PointId,
        key: String,
        value: serde_json::Value,
    ) -> Result<()> {
        self.set_payload_fields(id, Payload::from([(key, value)]))
    }

    /// Merge the given fields into a point's payload within one WAL-backed
    /// transaction: keys in `fields` overwrite their previous values while
    /// all other keys are preserved. A missing payload is created. The point
    /// must exist and not be tombstoned.
    pub fn set_payload_fields(&self, id: &PointId, fields: Payload) -> Result<()> {
        if fields.is_empty() {
            return Ok(());
        }
        self.live_slot_of(id)?;
        let mut ops = Vec::with_capacity(fields.len());
        for (key, value) in fields {
            let json = serde_json::to_string(&value)?;
            ops.push(WalRecord::SetPayloadField {
                point_id: id.to_string(),
                key,
                value: json,
            });
        }
        self.apply_ops(&ops)
    }

    /// Remove specific keys from a point's payload. The remaining keys are
    /// preserved. If the point has no payload this is a no-op.
    pub fn delete_payload_keys(&self, id: &PointId, keys: Vec<String>) -> Result<()> {
        self.live_slot_of(id)?;
        self.apply_ops(&[WalRecord::DeletePayloadKeys {
            point_id: id.to_string(),
            keys,
        }])
    }

    /// Resolve a live point's slot or fail with `InvalidPointId`.
    pub(super) fn live_slot_of(&self, id: &PointId) -> Result<u32> {
        let data = self.data_arc();
        let slot = self
            .inner
            .read()
            .lookup_slot(id)
            .ok_or_else(|| VectorSearchError::InvalidPointId(id.to_string()))?;
        if data.tombstones.load().bit(slot as usize) {
            return Err(VectorSearchError::InvalidPointId(format!(
                "point {} is tombstoned",
                id
            )));
        }
        Ok(slot)
    }

    /// Create a payload field index. The index is populated from the
    /// current live set synchronously (under the store write lock) and its
    /// definition persisted to `payload_indexes.json`, so a restart or
    /// concurrent search either sees the complete index or none.
    pub fn create_payload_index(
        &self,
        field: &str,
        schema: crate::types::PayloadSchemaType,
    ) -> Result<()> {
        if field == "_id" {
            return Err(VectorSearchError::InvalidConfig(
                "payload index on reserved field '_id' is not allowed".to_string(),
            ));
        }
        let mut inner = self.inner.write();
        let capacity = inner.meta.slot_capacity as usize;
        inner.payload_indexes.declare(field, schema, capacity)?;
        // Populate from the current live payloads; registration for slots
        // without an indexable value on `field` is a no-op.
        let data = self.data_arc();
        let tombstones = data.tombstones.load();
        for slot in 0..inner.meta.next_slot as u32 {
            if tombstones.bit(slot as usize) {
                continue;
            }
            let payload = self.read_payload_at(slot).ok().flatten();
            inner.payload_indexes.register_slot(slot, payload.as_ref());
        }
        let data_dir = self.data_dir();
        let generation = self.generation.read().clone();
        inner.payload_indexes.save_defs(&data_dir)?;
        inner
            .payload_indexes
            .save(&data_dir, generation.id(), generation.lsn())?;
        Ok(())
    }

    /// Drop the payload field index on `field`. Returns whether it existed.
    /// The persisted definitions are updated only after successful removal.
    pub fn delete_payload_index(&self, field: &str) -> Result<bool> {
        let mut inner = self.inner.write();
        if !inner.payload_indexes.delete(field) {
            return Ok(false);
        }
        let data_dir = self.data_dir();
        inner.payload_indexes.save_defs(&data_dir)?;
        let generation = self.generation.read().clone();
        inner
            .payload_indexes
            .save(&data_dir, generation.id(), generation.lsn())?;
        Ok(true)
    }

    /// All declared payload indexes as `(field, schema_type)` pairs.
    pub fn list_payload_indexes(&self) -> Vec<(String, crate::types::PayloadSchemaType)> {
        self.inner
            .read()
            .payload_indexes
            .defs()
            .into_iter()
            .map(|d| (d.field, d.schema))
            .collect()
    }
}
