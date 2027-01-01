use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use crate::error::{Result, VectorSearchError};
use crate::filter;
use crate::storage::{WalRecord, WalTxn};
use crate::types::{Payload, PointId, VectorData, VectorFilter, VectorPoint};

use super::{Inner, NamedStore};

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
/// the projection charges the shared per-term constant per nonzero. Dense
/// and multi spaces contribute nothing here; their per-point projection
/// already covers the vector bytes.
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

impl NamedStore {
    /// WAL-backed upsert of a batch of named points. Each point must carry
    /// the full declared space set; the upsert replaces the point's whole
    /// named map.
    pub fn upsert_batch(&self, points: &[VectorPoint]) -> Result<()> {
        if points.is_empty() {
            return Ok(());
        }
        let mut records = Vec::with_capacity(points.len());
        for point in points {
            records.push(named_upsert_record(point)?);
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

    /// Replace selected named spaces of an existing point, preserving the
    /// point id, payload, slot and every undeclared space.
    pub fn patch_named(
        &self,
        point_id: &PointId,
        vectors: BTreeMap<String, VectorData>,
    ) -> Result<()> {
        if vectors.is_empty() {
            return Ok(());
        }
        let mut normalized = vectors;
        for data in normalized.values_mut() {
            *data = data.clone().normalized();
        }
        self.commit(vec![WalRecord::PatchNamedVectors {
            id: point_id.to_string(),
            vectors: normalized,
        }])
    }

    /// Apply a coordinated transaction. Records are pre-split per collection
    /// but are still appended to this collection's WAL before being applied.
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

    fn commit_for_point(
        &self,
        point_id: &PointId,
        build: impl FnOnce(String) -> Result<Vec<WalRecord>>,
    ) -> Result<()> {
        let started = Instant::now();
        let _gate = self.gate.lock();
        let mut inner = self.inner.lock();
        if !inner.reverse.contains_key(point_id) {
            return Err(VectorSearchError::InvalidConfig(format!(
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
        // Validate the entire batch before the WAL append so an illegal
        // upsert/patch can never be persisted (and then fail on replay).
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
                WalRecord::PatchNamedVectors { vectors, .. } => self
                    .patch_projection_bytes(vectors)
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
        // Collect slots whose ANN neighborhood must be maintained. Each
        // upsert allocates a fresh slot (append-only) and tombstones the old
        // one; each delete tombstones its slot; each in-place patch (K-3b)
        // keeps its slot but changes its vector, so it needs a replace. The
        // graph is updated once below, after every record is applied and the
        // vectors are readable.
        let mut ann_insert: Vec<u32> = Vec::new();
        let mut ann_heal: Vec<u32> = Vec::new();
        let mut ann_replace: Vec<u32> = Vec::new();
        for record in records {
            match record {
                WalRecord::UpsertVectors {
                    id,
                    vectors,
                    payload,
                } => {
                    let old = inner.reverse.get_str(&id);
                    self.apply_upsert(inner, id, vectors, payload)?;
                    let new_slot = (inner.points.len() - 1) as u32;
                    ann_insert.push(new_slot);
                    if let Some(old) = old {
                        ann_heal.push(old);
                    }
                }
                WalRecord::PatchNamedVectors { id, vectors } => {
                    // K-3b: the patch keeps its slot. Only dense spaces that
                    // actually changed a vector need an ANN rewiring; the
                    // in-place patch returns the slot so we can flag it.
                    if let Some(slot) = self.apply_patch(inner, id, vectors)? {
                        ann_replace.push(slot);
                    }
                }
                WalRecord::Delete { point_id } => {
                    if let Some(slot) = inner.reverse.get_str(&point_id) {
                        inner.tombstone_slot(slot);
                        self.unregister_slot_index(inner, slot);
                        ann_heal.push(slot);
                    }
                }
                WalRecord::DeleteBatch { point_ids } => {
                    for point_id in point_ids {
                        if let Some(slot) = inner.reverse.get_str(&point_id) {
                            inner.tombstone_slot(slot);
                            self.unregister_slot_index(inner, slot);
                            ann_heal.push(slot);
                        }
                    }
                }
                WalRecord::SetPayload { point_id, payload } => {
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
                                payload.remove(key.as_str());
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
                        payload.insert(key.clone(), value);
                        point.touch_payload()
                    } else {
                        0
                    };
                    inner.apply_payload_delta(delta);
                    self.sync_slot_index(inner, slot);
                }
                WalRecord::Upsert { .. } | WalRecord::Compact | WalRecord::Quantize => {
                    return Err(VectorSearchError::Internal(
                        "named store commit received an unsupported record".to_string(),
                    ));
                }
            }
        }
        // Apply incremental ANN maintenance while `inner` is still held
        // and every newly written vector is readable through its column.
        if !ann_insert.is_empty() || !ann_heal.is_empty() || !ann_replace.is_empty() {
            self.sync_ann_incremental(inner, &ann_insert, &ann_heal, &ann_replace);
        }
        self.refresh_memory_caches(inner);
        self.metrics()
            .record_apply_txn(upserts, deletes, started.elapsed());
        if let Some(reservation) = memory_reservation {
            reservation.commit(&self.name, self.quota_used_bytes());
        }
        // Checkpoint scheduling belongs to the maintenance worker: doing the
        // fsync here would put it inside the writer's lock hold and on its
        // critical path.
        Ok(())
    }

    /// Conservative vector-byte projection for an in-place patch. A patch
    /// appends new blobs without allocating a point slot, so the per-point
    /// projection (which is only multiplied by upsert count) does not cover
    /// it; charge the patched dense/multi spaces directly.
    fn patch_projection_bytes(&self, vectors: &BTreeMap<String, VectorData>) -> u64 {
        let spaces = self.spaces.read();
        let mut total = 0u64;
        for (space, data) in vectors {
            if !matches!(data, VectorData::Dense(_) | VectorData::Multi(_)) {
                continue;
            }
            let Some(meta) = spaces.get(space) else {
                continue;
            };
            let dtype = self
                .dtype_map
                .get(space)
                .map_or(crate::types::VectorDataType::F32, |(dtype, _)| *dtype);
            let count = if meta.kind == crate::types::VectorKind::Multi {
                meta.multi_config
                    .map_or(1, |cfg| cfg.max_vectors_per_point.max(1) as u64)
            } else {
                1
            };
            total = total.saturating_add(
                (dtype.bytes_per_vector(meta.vector_size) as u64).saturating_mul(count),
            );
        }
        total
    }

    /// Validate a whole record batch before any byte reaches the WAL.
    ///
    /// Space names, kinds, dimensions, capacity and payload JSON are all
    /// checked here against a simulated live set. Replay of an appended batch
    /// skips these checks: only validated records are ever persisted.
    fn validate_records(&self, inner: &Inner, records: &[WalRecord]) -> Result<()> {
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
                    validate_payload(payload.as_deref(), self.storage.max_payload_bytes)?;
                    let parsed_payload = payload
                        .as_deref()
                        .map(serde_json::from_str::<Payload>)
                        .transpose()?;
                    simulated_payloads.insert(id.clone(), parsed_payload);
                    let live = is_live(id, &present, &absent);
                    // An existing point may be upserted with a subset of its
                    // spaces; undeclared spaces are preserved. A new point
                    // must declare every space so no silent gap is possible.
                    if live {
                        self.validate_patch(vectors)?;
                    } else {
                        self.validate_vectors(vectors)?;
                    }
                    if !live {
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
                WalRecord::PatchNamedVectors { id, vectors } => {
                    self.validate_patch(vectors)?;
                    if !is_live(id, &present, &absent) {
                        return Err(VectorSearchError::InvalidConfig(format!(
                            "patch targets missing point {id}"
                        )));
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
                WalRecord::Upsert { .. } | WalRecord::Compact | WalRecord::Quantize => {
                    return Err(VectorSearchError::Internal(
                        "named store commit received an unsupported record".to_string(),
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
                WalRecord::PatchNamedVectors { vectors, .. } => sparse_projection_bytes(vectors)
                    .saturating_add(self.patch_projection_bytes(vectors)),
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

impl NamedStore {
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

/// Build the WAL upsert record for a named point.
pub fn named_upsert_record(point: &VectorPoint) -> Result<WalRecord> {
    if point.vectors.is_empty() {
        return Err(VectorSearchError::InvalidConfig(
            "named collection upserts must carry named-space vectors".to_string(),
        ));
    }
    if point.vectors.len() == 1
        && point
            .vectors
            .contains_key(crate::types::DEFAULT_VECTOR_NAME)
    {
        return Err(VectorSearchError::InvalidConfig(
            "named collection upserts must target declared named spaces".to_string(),
        ));
    }
    let mut vectors = point.vectors.clone();
    for data in vectors.values_mut() {
        *data = data.clone().normalized();
    }
    Ok(WalRecord::UpsertVectors {
        id: point.id.to_string(),
        vectors,
        payload: point
            .payload
            .as_ref()
            .map(serde_json::to_string)
            .transpose()?,
    })
}

impl NamedStore {
    /// Create a payload field index, populated synchronously from live points.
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
        // Take `gate` before `inner`, in the same order `commit_records` uses.
        // Compaction releases `inner` for its whole staging phase, so a
        // definition change that only held `inner` could land mid-stage and be
        // overwritten by the staged index manager at publish — leaving the
        // definition on disk but not in memory until a restart.
        let _gate = self.gate.lock();
        let mut inner = self.inner.lock();
        let capacity = inner.points.len();
        inner.payload_indexes.declare(field, schema, capacity)?;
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
        // Same lock order as `create_payload_index`; see the comment there.
        let _gate = self.gate.lock();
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

    pub(super) fn sync_slot_index(&self, inner: &mut Inner, slot: u32) {
        if inner.payload_indexes.is_empty() {
            return;
        }
        let payload = inner
            .points
            .get(slot as usize)
            .and_then(|p| p.as_ref())
            .and_then(|p| p.payload.clone());
        inner.payload_indexes.register_slot(slot, payload.as_ref());
    }

    pub(super) fn unregister_slot_index(&self, inner: &mut Inner, slot: u32) {
        if inner.payload_indexes.is_empty() {
            return;
        }
        inner.payload_indexes.unregister_slot(slot);
    }
}
