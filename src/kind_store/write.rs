use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use crate::error::{Result, VectorSearchError};
use crate::filter;
use crate::storage::{WalRecord, WalTxn};
use crate::types::{Payload, PointId, VectorData, VectorFilter, VectorPoint};

use super::{Inner, KindStore};

/// Decode a serialized payload to confirm it is valid before it reaches the
/// WAL. Applying already-validated records then only decodes trusted bytes.
fn validate_payload(payload: Option<&str>, max_payload_bytes: Option<u64>) -> Result<()> {
    if let Some(payload) = payload {
        if let Some(max) = max_payload_bytes {
            if payload.len() as u64 > max {
                return Err(VectorSearchError::InvalidConfig(format!(
                    "payload size {} exceeds max_payload_bytes {max}",
                    payload.len()
                )));
            }
        }
        serde_json::from_str::<Payload>(payload)?;
    }
    Ok(())
}

/// Admission projection for sparse growth in one record: every nonzero term
/// can add a dictionary entry, a doc_freq entry and a pending posting, so
/// the projection charges the shared per-term constant per nonzero.
fn validate_merged_payload(payload: &Payload, max_payload_bytes: Option<u64>) -> Result<()> {
    if let Some(max) = max_payload_bytes {
        let len = serde_json::to_string(payload)?.len() as u64;
        if len > max {
            return Err(VectorSearchError::InvalidConfig(format!(
                "payload size {len} exceeds max_payload_bytes {max}"
            )));
        }
    }
    Ok(())
}

fn sparse_projection_bytes(vectors: &BTreeMap<String, VectorData>) -> u64 {
    vectors.values().fold(0u64, |acc, data| match data {
        VectorData::Sparse { indices, .. } => acc.saturating_add(
            (indices.len() as u64)
                .saturating_mul(crate::storage::postings::SPARSE_TERM_PROJECTION_BYTES),
        ),
        _ => acc,
    })
}


fn payload_serialized_len(payload: Option<&Payload>) -> u64 {
    payload.map_or(0, |payload| {
        serde_json::to_vec(payload)
            .map(|bytes| bytes.len() as u64)
            .unwrap_or(0)
    })
}

/// Current payload for one id while simulating a batch's earlier records.
fn simulated_current_payload(
    inner: &Inner,
    simulated: &HashMap<String, Option<Payload>>,
    id: &str,
) -> Option<Payload> {
    if let Some(payload) = simulated.get(id) {
        return payload.clone();
    }
    inner
        .reverse
        .get_str(id)
        .and_then(|slot| inner.points.get(slot as usize))
        .and_then(|point| point.as_ref())
        .and_then(|point| point.payload.clone())
}

/// Payload bytes an append-only payload stream will grow by for a record
/// batch. Named/kind payloads are written to `payloads.bin` as fresh blobs on
/// replacement and old blobs are reclaimed only by compaction, so every
/// record that dirties a point's payload appends its full new serialized
/// size. Charging only the logical delta would let a smaller/equal replacement
/// over an already over-budget collection keep growing the file unbounded.
fn payload_growth_projection(inner: &Inner, records: &[WalRecord]) -> u64 {
    let mut simulated: HashMap<String, Option<Payload>> = HashMap::new();
    let mut growth = 0u64;
    for record in records {
        match record {
            WalRecord::UpsertVectors { id, payload, .. } => {
                let parsed = payload
                    .as_deref()
                    .and_then(|json| serde_json::from_str::<Payload>(json).ok());
                let new_len = parsed
                    .as_ref()
                    .map_or(0, |p| payload_serialized_len(Some(p)))
                    .max(payload.as_ref().map_or(0, |s| s.len() as u64));
                growth = growth.saturating_add(new_len);
                simulated.insert(id.clone(), parsed);
            }
            WalRecord::SetPayload { point_id, payload } => {
                let parsed = payload
                    .as_deref()
                    .and_then(|json| serde_json::from_str::<Payload>(json).ok());
                let new_len = parsed
                    .as_ref()
                    .map_or(0, |p| payload_serialized_len(Some(p)))
                    .max(payload.as_ref().map_or(0, |s| s.len() as u64));
                growth = growth.saturating_add(new_len);
                simulated.insert(point_id.clone(), parsed);
            }
            WalRecord::SetPayloadField {
                point_id,
                key,
                value,
            } => {
                let old = simulated_current_payload(inner, &simulated, point_id);
                if let Some(parsed_value) = serde_json::from_str::<serde_json::Value>(value).ok() {
                    let mut payload = old.unwrap_or_default();
                    payload.insert(key.clone(), parsed_value);
                    growth = growth.saturating_add(payload_serialized_len(Some(&payload)));
                    simulated.insert(point_id.clone(), Some(payload));
                }
            }
            WalRecord::DeletePayloadKeys { point_id, keys } => {
                let mut payload = simulated_current_payload(inner, &simulated, point_id);
                if let Some(payload) = payload.as_mut() {
                    for key in keys {
                        payload.remove(key.as_str());
                    }
                }
                growth = growth.saturating_add(payload_serialized_len(payload.as_ref()));
                simulated.insert(point_id.clone(), payload);
            }
            WalRecord::Delete { point_id } => {
                simulated.insert(point_id.clone(), None);
            }
            WalRecord::DeleteBatch { point_ids } => {
                for point_id in point_ids {
                    simulated.insert(point_id.clone(), None);
                }
            }
            _ => {}
        }
    }
    growth
}

impl KindStore {
    /// WAL-backed upsert of a batch of points.
    pub fn upsert_batch(&self, points: &[VectorPoint]) -> Result<()> {
        if points.is_empty() {
            return Ok(());
        }
        let mut records = Vec::with_capacity(points.len());
        for point in points {
            records.push(kind_upsert_record(point)?);
        }
        self.commit(records)
    }

    /// WAL-backed delete by id. Deleting a missing id is a no-op.
    pub fn delete(&self, point_id: &PointId) -> Result<()> {
        self.delete_batch(std::slice::from_ref(point_id))
    }

    /// WAL-backed delete of a batch of ids.
    pub fn delete_batch(&self, point_ids: &[PointId]) -> Result<()> {
        if point_ids.is_empty() {
            return Ok(());
        }
        let records = point_ids
            .iter()
            .map(|id| WalRecord::Delete {
                point_id: id.to_string(),
            })
            .collect();
        self.commit(records)
    }

    /// WAL-backed delete of every point matching `filter`.
    pub fn delete_by_filter(&self, filter: &VectorFilter) -> Result<u64> {
        let mut records = Vec::new();
        {
            let inner = self.inner.lock();
            for point in inner.points.iter().flatten() {
                if filter::matches(filter, &point.id, point.payload.as_ref())? {
                    records.push(WalRecord::Delete {
                        point_id: point.id.to_string(),
                    });
                }
            }
        }
        let deleted = records.len() as u64;
        if deleted > 0 {
            self.commit(records)?;
        }
        Ok(deleted)
    }

    /// Apply a coordinated transaction. The records are split per collection
    /// by the engine, but durability still belongs to this store: they are
    /// appended to the collection WAL before being applied in memory.
    pub fn apply_records(&self, records: &[WalRecord]) -> Result<()> {
        self.commit(records.to_vec())
    }

    /// Commit `records` to the WAL and apply them in order.
    fn commit(&self, records: Vec<WalRecord>) -> Result<()> {
        self.commit_records(records, Instant::now())
    }

    fn commit_records(&self, records: Vec<WalRecord>, started: Instant) -> Result<()> {
        let _gate = self.gate.lock();
        let mut inner = self.inner.lock();
        self.commit_records_locked(&mut inner, records, started)
    }

    /// Resolve the target id and log/apply the payload edit in one gate. A
    /// concurrent overwrite cannot retire the point between lookup and commit.
    fn commit_for_point(
        &self,
        point_id: &PointId,
        build: impl FnOnce(String) -> Result<Vec<WalRecord>>,
    ) -> Result<()> {
        let started = Instant::now();
        let _gate = self.gate.lock();
        let mut inner = self.inner.lock();
        if !inner.reverse.contains_str(&point_id.to_string()) {
            return Err(VectorSearchError::Internal(format!(
                "point {point_id} not found"
            )));
        }
        let records = build(point_id.to_string())?;
        self.commit_records_locked(&mut inner, records, started)
    }

    fn commit_records_locked(
        &self,
        inner: &mut Inner,
        records: Vec<WalRecord>,
        started: Instant,
    ) -> Result<()> {
        self.ensure_not_poisoned()?;
        // Validate everything that can reject a request (shape, kind,
        // capacity, payload JSON) before the WAL append. Once appended,
        // apply is a pure state transition that cannot fail on bad input.
        self.validate_records(inner, &records)?;
        let upserts = records
            .iter()
            .filter(|record| matches!(record, WalRecord::UpsertVectors { .. }))
            .count() as u64;
        let deletes = records
            .iter()
            .filter(|record| {
                matches!(
                    record,
                    WalRecord::Delete { .. } | WalRecord::DeleteBatch { .. }
                )
            })
            .count() as u64;
        let projected_add: u64 = records
            .iter()
            .map(|record| match record {
                WalRecord::UpsertVectors { vectors, .. } => self
                    .quota_per_point_bytes()
                    .saturating_add(sparse_projection_bytes(vectors)),
                _ => 0,
            })
            .sum::<u64>()
            .saturating_add(payload_growth_projection(inner, &records));
        let memory_reservation = if projected_add > 0 {
            let projected = self.quota_used_bytes().saturating_add(projected_add);
            self.reserve_engine_budget(projected)?
        } else {
            None
        };
        // The LSN is consumed only by a durable append: bumping it before the
        // append would leave a hole on failure and break segment-name
        // continuity. The gate serializes commits, so no race is possible.
        let txn_id = inner.next_lsn;
        self.wal.append(&WalTxn {
            txn_id,
            ops: records.clone(),
        })?;
        inner.next_lsn += 1;
        // The record is durable from here on, including on error returns
        // below: reconcile the engine ledger on every exit path so charges
        // never lag work that reached the WAL.
        let _ledger_guard =
            crate::engine::memory::scope_guard(|| self.reconcile_engine_budget());
        for record in records {
            match record {
                WalRecord::UpsertVectors {
                    id,
                    vectors,
                    payload,
                } => {
                    let data = kind_data(&vectors)?;
                    self.apply_upsert(inner, id, data, payload)?;
                }
                WalRecord::Delete { point_id } => {
                    if let Some(slot) = inner.reverse.get_str(&point_id) {
                        inner.tombstone_slot(slot);
                        self.unregister_slot_index(inner, slot);
                    }
                }
                WalRecord::DeleteBatch { point_ids } => {
                    for point_id in point_ids {
                        if let Some(slot) = inner.reverse.get_str(&point_id) {
                            inner.tombstone_slot(slot);
                            self.unregister_slot_index(inner, slot);
                        }
                    }
                }
                WalRecord::SetPayload { point_id, payload } => {
                    // Live and replay share this id → slot resolution; a
                    // missing or tombstoned id is a no-op in both.
                    let Some(slot) = inner.reverse.get_str(&point_id) else {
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
                    self.sync_slot_index(inner, slot);
                }
                WalRecord::DeletePayloadKeys { point_id, keys } => {
                    let Some(slot) = inner.reverse.get_str(&point_id) else {
                        continue;
                    };
                    let delta = if let Some(Some(point)) = inner.points.get_mut(slot as usize) {
                        if let Some(payload) = &mut point.payload {
                            for key in keys {
                                payload.remove(&key);
                            }
                        }
                        point.touch_payload()
                    } else {
                        0
                    };
                    inner.apply_payload_delta(delta);
                    self.sync_slot_index(inner, slot);
                }
                WalRecord::SetPayloadField {
                    point_id,
                    key,
                    value,
                } => {
                    let Some(slot) = inner.reverse.get_str(&point_id) else {
                        continue;
                    };
                    let delta = if let Some(Some(point)) = inner.points.get_mut(slot as usize) {
                        let payload = point.payload.get_or_insert_with(Default::default);
                        let value: serde_json::Value = serde_json::from_str(&value)?;
                        payload.insert(key, value);
                        point.touch_payload()
                    } else {
                        0
                    };
                    inner.apply_payload_delta(delta);
                    self.sync_slot_index(inner, slot);
                }
                WalRecord::Upsert { .. }
                | WalRecord::PatchNamedVectors { .. }
                | WalRecord::Compact
                | WalRecord::Quantize => {
                    return Err(VectorSearchError::Internal(
                        "kind store commit received an unsupported record".to_string(),
                    ));
                }
            }
        }
        self.refresh_memory_caches(inner);
        self.metrics()
            .record_apply_txn(upserts, deletes, started.elapsed());
        if let Some(reservation) = memory_reservation {
            reservation.commit(&self.name, self.quota_used_bytes());
        }
        // The maintenance worker owns checkpoint scheduling so fsync does not
        // run on the writer's critical path.
        Ok(())
    }

    /// Validate a whole record batch before any byte reaches the WAL.
    ///
    /// Capacity is checked against a simulated live set so a batch that adds
    /// more points than `max_points` allows is rejected as a unit. Replay of
    /// an appended batch never re-runs these checks: only validated records
    /// can be persisted, and applying them is a pure state transition.
    fn validate_records(&self, inner: &Inner, records: &[WalRecord]) -> Result<()> {
        // Only the batch's own effect is tracked here: the live directory is
        // consulted per record, so a commit no longer clones every point id.
        let mut present: HashSet<String> = HashSet::new();
        let mut absent: HashSet<String> = HashSet::new();
        let mut projected_live = inner.live_count;
        let is_live = |id: &String, present: &HashSet<String>, absent: &HashSet<String>| {
            if present.contains(id) {
                true
            } else if absent.contains(id) {
                false
            } else {
                inner.reverse.contains_str(id)
            }
        };
        let mut simulated_payloads: HashMap<String, Option<Payload>> = HashMap::new();
        let current_payload = |id: &String, simulated: &HashMap<String, Option<Payload>>| {
            if let Some(payload) = simulated.get(id) {
                return payload.clone();
            }
            inner
                .reverse
                .get_str(id)
                .and_then(|slot| inner.points.get(slot as usize))
                .and_then(|point| point.as_ref())
                .and_then(|point| point.payload.clone())
        };
        for record in records {
            match record {
                WalRecord::UpsertVectors {
                    id,
                    vectors,
                    payload,
                } => {
                    let data = kind_data(vectors)?;
                    self.validate_data(&data)?;
                    validate_payload(payload.as_deref(), self.storage.max_payload_bytes)?;
                    let parsed_payload = payload
                        .as_deref()
                        .map(serde_json::from_str::<Payload>)
                        .transpose()?;
                    simulated_payloads.insert(id.clone(), parsed_payload);
                    if !is_live(id, &present, &absent) {
                        if let Some(cap) = self.max_points {
                            if projected_live >= cap {
                                return Err(VectorSearchError::CapacityExceeded {
                                    collection: self.name.clone(),
                                    max_points: cap,
                                    requested: projected_live.saturating_add(1),
                                });
                            }
                        }
                        present.insert(id.clone());
                        absent.remove(id);
                        projected_live = projected_live.saturating_add(1);
                    }
                }
                WalRecord::Delete { point_id } => {
                    if is_live(point_id, &present, &absent) {
                        present.remove(point_id);
                        absent.insert(point_id.clone());
                        simulated_payloads.insert(point_id.clone(), None);
                        projected_live = projected_live.saturating_sub(1);
                    }
                }
                WalRecord::DeleteBatch { point_ids } => {
                    for point_id in point_ids {
                        if is_live(point_id, &present, &absent) {
                            present.remove(point_id);
                            absent.insert(point_id.clone());
                            simulated_payloads.insert(point_id.clone(), None);
                            projected_live = projected_live.saturating_sub(1);
                        }
                    }
                }
                WalRecord::SetPayload { point_id, payload } => {
                    validate_payload(payload.as_deref(), self.storage.max_payload_bytes)?;
                    let parsed = payload
                        .as_deref()
                        .map(serde_json::from_str::<Payload>)
                        .transpose()?;
                    simulated_payloads.insert(point_id.clone(), parsed);
                }
                WalRecord::SetPayloadField {
                    point_id,
                    key,
                    value,
                } => {
                    let parsed_value: serde_json::Value = serde_json::from_str(value)?;
                    let mut payload = current_payload(point_id, &simulated_payloads)
                        .unwrap_or_default();
                    payload.insert(key.clone(), parsed_value);
                    validate_merged_payload(&payload, self.storage.max_payload_bytes)?;
                    simulated_payloads.insert(point_id.clone(), Some(payload));
                }
                WalRecord::DeletePayloadKeys { point_id, keys } => {
                    if let Some(mut payload) = current_payload(point_id, &simulated_payloads) {
                        for key in keys {
                            payload.remove(key.as_str());
                        }
                        simulated_payloads.insert(point_id.clone(), Some(payload));
                    } else {
                        simulated_payloads.insert(point_id.clone(), None);
                    }
                }
                WalRecord::Upsert { .. }
                | WalRecord::PatchNamedVectors { .. }
                | WalRecord::Compact
                | WalRecord::Quantize => {
                    return Err(VectorSearchError::Internal(
                        "kind store commit received an unsupported record".to_string(),
                    ));
                }
            }
        }
        let fresh = records
            .iter()
            .filter(|r| matches!(r, WalRecord::UpsertVectors { .. }))
            .count() as u64;
        // Payload-only batches are charged too: the second projection term
        // carries payload bytes plus sparse growth, so a batch with no
        // upserts still cannot bypass the hard byte quota through a large
        // payload.
        let extra_bytes: u64 = records
            .iter()
            .map(|r| match r {
                WalRecord::UpsertVectors { vectors, .. } => sparse_projection_bytes(vectors),
                _ => 0,
            })
            .sum::<u64>()
            .saturating_add(payload_growth_projection(inner, records));
        if fresh > 0 || extra_bytes > 0 {
            self.check_byte_quota(fresh, extra_bytes)?;
        }
        Ok(())
    }
}

impl KindStore {
    /// Replace the payload for a single point.
    pub fn set_payload(&self, point_id: &PointId, payload: Payload) -> Result<()> {
        let payload = Some(serde_json::to_string(&payload)?);
        self.commit_for_point(point_id, |id| {
            Ok(vec![WalRecord::SetPayload {
                point_id: id,
                payload,
            }])
        })
    }

    /// Remove specific keys from a point's payload.
    pub fn delete_payload_keys(&self, point_id: &PointId, keys: &[String]) -> Result<()> {
        self.commit_for_point(point_id, |id| {
            Ok(vec![WalRecord::DeletePayloadKeys {
                point_id: id,
                keys: keys.to_vec(),
            }])
        })
    }

    /// Merge the given fields into a point's payload.
    pub fn set_payload_fields(&self, point_id: &PointId, fields: Payload) -> Result<()> {
        let encoded: Result<Vec<_>> = fields
            .into_iter()
            .map(|(key, value)| Ok((key, serde_json::to_string(&value)?)))
            .collect();
        let encoded = encoded?;
        self.commit_for_point(point_id, |id| {
            Ok(encoded
                .into_iter()
                .map(|(key, value)| WalRecord::SetPayloadField {
                    point_id: id.clone(),
                    key,
                    value,
                })
                .collect())
        })
    }
}

/// Extract the single default-space payload expected by a kind collection.
pub(super) fn kind_data(vectors: &BTreeMap<String, VectorData>) -> Result<VectorData> {
    match vectors.len() {
        1 => vectors
            .get(crate::types::DEFAULT_VECTOR_NAME)
            .cloned()
            .ok_or_else(|| {
                VectorSearchError::InvalidConfig(
                    "kind collections require the default vector space".to_string(),
                )
            }),
        _ => Err(VectorSearchError::InvalidConfig(
            "kind collections accept exactly one vector space".to_string(),
        )),
    }
}

/// Build the WAL upsert record for a non-dense point.
pub fn kind_upsert_record(point: &VectorPoint) -> Result<WalRecord> {
    let data = kind_data(&point.vectors)?;
    let data = data.normalized();
    Ok(WalRecord::UpsertVectors {
        id: point.id.to_string(),
        vectors: BTreeMap::from([(crate::types::DEFAULT_VECTOR_NAME.to_string(), data)]),
        payload: point
            .payload
            .as_ref()
            .map(serde_json::to_string)
            .transpose()?,
    })
}

impl KindStore {
    /// Create a payload field index, populated synchronously from live points.
    /// Definitions persist in `payload_indexes.json`; contents are derived and
    /// rebuilt on open, so no content file needs an LSN binding here.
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
        let mut inner = self.inner.lock();
        let capacity = inner.points.len();
        inner.payload_indexes.declare(field, schema, capacity)?;
        // Populate from live payloads.
        let slots: Vec<u32> = (0..inner.points.len() as u32)
            .filter(|slot| inner.points[*slot as usize].is_some())
            .collect();
        for slot in slots {
            let payload = inner.points[slot as usize]
                .as_ref()
                .and_then(|p| p.payload.clone());
            inner.payload_indexes.register_slot(slot, payload.as_ref());
        }
        let saved = inner.payload_indexes.save_defs(&self.dir);
        self.refresh_memory_caches(&inner);
        saved?;
        Ok(())
    }

    /// Drop a payload field index.
    pub fn delete_payload_index(&self, field: &str) -> Result<bool> {
        let mut inner = self.inner.lock();
        if !inner.payload_indexes.delete(field) {
            return Ok(false);
        }
        let saved = inner.payload_indexes.save_defs(&self.dir);
        self.refresh_memory_caches(&inner);
        saved?;
        Ok(true)
    }

    /// All declared field indexes.
    pub fn list_payload_indexes(&self) -> Vec<(String, crate::types::PayloadSchemaType)> {
        self.inner
            .lock()
            .payload_indexes
            .defs()
            .into_iter()
            .map(|d| (d.field, d.schema))
            .collect()
    }

    /// Re-register one slot in the derived field indexes after a payload or
    /// point mutation. No-op when no indexes are declared.
    pub(super) fn sync_slot_index(&self, inner: &mut Inner, slot: u32) {
        if inner.payload_indexes.is_empty() {
            return;
        }
        let payload = inner
            .points
            .get(slot as usize)
            .and_then(|p| p.as_ref())
            .and_then(|p| p.payload.as_ref());
        inner.payload_indexes.register_slot(slot, payload);
    }

    /// Unregister a slot (tombstone) from the derived field indexes.
    pub(super) fn unregister_slot_index(&self, inner: &mut Inner, slot: u32) {
        if inner.payload_indexes.is_empty() {
            return;
        }
        inner.payload_indexes.unregister_slot(slot);
    }
}
