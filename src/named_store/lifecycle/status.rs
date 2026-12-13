//! Split out of the named-store lifecycle.

use super::*;

impl NamedStore {
    pub fn checkpoint(&self) -> Result<()> {
        self.ensure_not_poisoned()?;
        let started = std::time::Instant::now();
        let _gate = self.gate.lock();
        self.checkpoint_gate_wait_us.store(
            started.elapsed().as_micros() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        let mut inner = self.inner.lock();
        self.checkpoint_from_locked(&mut inner)
    }

    /// Whether the WAL has grown past the checkpoint threshold.
    pub fn needs_checkpoint(&self) -> bool {
        self.wal.appended_bytes() >= self.storage.wal_checkpoint_bytes
    }

    /// Bytes still held by the WAL's blob shards.
    pub fn wal_blob_bytes(&self) -> u64 {
        self.wal.blob_bytes()
    }

    /// Valid data bytes currently held by the WAL log.
    pub fn wal_bytes(&self) -> u64 {
        self.wal.appended_bytes()
    }

    /// Microseconds the last checkpoint waited for the write gate.
    pub fn gate_wait_us(&self) -> u64 {
        self.checkpoint_gate_wait_us
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Record a maintenance failure for operational status.
    pub(crate) fn record_maintenance_error(&self, message: &str) {
        *self.maintenance_error.lock() = Some(message.to_string());
    }

    /// Clear the recorded maintenance failure after a successful job.
    pub(crate) fn clear_maintenance_error(&self) {
        *self.maintenance_error.lock() = None;
    }

    /// Recorded maintenance failure, if any.
    pub(crate) fn maintenance_error(&self) -> Option<String> {
        self.maintenance_error.lock().clone()
    }

    /// Rebuild each dense space's ANN from the authoritative columnar blob
    /// store via [`VectorAccess`]. No duplicate `vectors.bin` is written.
    /// A graph that already covers the current row set (same slot-set hash as
    /// the last build) is not rebuilt by `SpaceAnn::rebuild_from_access`; only
    /// its topology and `rows.bin` sidecar are persisted. A space whose points
    /// never carry that space is left untrained.
    pub(super) fn rebuild_ann(&self, inner: &Inner) -> Result<()> {
        if self.ann.load().is_empty() {
            return Ok(());
        }
        let ann = self.ann.load();
        for (name, index) in ann.iter() {
            let Some((space_idx, dim, dtype, qparams)) = self.vector_access_params(name) else {
                continue;
            };
            let column = self.blobs.load().get(name).cloned().ok_or_else(|| {
                VectorSearchError::CorruptData(format!("missing vector column for {name}"))
            })?;
            let reader = column.reader();
            let access = crate::named_store::vector_access::NamedVectorAccess::new(
                inner, reader, space_idx, dim, dtype, qparams,
            );
            let mut slots: Vec<u32> = Vec::with_capacity(inner.live_count as usize);
            for (slot, point) in inner.points.iter().enumerate() {
                let Some(point) = point else { continue };
                // Metadata probe only: the build decodes each node's vector
                // once through `get()`, so an existence check here must not
                // add a second decode per node.
                if point.blobs.contains_key(&space_idx) && access.has_vector(slot as u64) {
                    slots.push(slot as u32);
                }
            }
            index.rebuild_from_access(&slots, &access)?;
        }
        Ok(())
    }

    /// Publish the authoritative space manifest for a generation/lsn pair.
    pub(super) fn write_spaces_manifest(
        &self,
        gen_dir: &Path,
        generation: u64,
        lsn: u64,
    ) -> Result<()> {
        let spaces = self
            .spaces
            .iter()
            .map(|(name, space)| {
                (
                    name.clone(),
                    SpaceMeta {
                        kind: space.kind,
                        distance: space.distance,
                        dim: space.vector_size,
                        multi_config: space.multi_config,
                        index: space.index.clone(),
                        quantization: space.quantization.clone(),
                        dtype: self
                            .dtype_map
                            .get(name)
                            .map_or(crate::types::VectorDataType::F32, |(dtype, _)| *dtype),
                        dtype_params: self
                            .dtype_map
                            .get(name)
                            .map_or(DtypeParams::default(), |(_, params)| *params),
                        modifier: space.modifier,
                        sparse_datatype: space.sparse_datatype,
                        sparse_index_type: space.sparse_index_type,
                        sparse_dtype_params: space.sparse_dtype_params,
                        sparse_full_scan_threshold: space.sparse_full_scan_threshold,
                        memory: space.memory,
                        segment_slots: DEFAULT_SEGMENT_SLOTS,
                    },
                )
            })
            .collect();
        spaces_meta::write(
            gen_dir,
            &SpacesManifest::new(
                &self.name,
                generation,
                lsn,
                spaces,
                self.space_order.clone(),
                self.max_points,
            ),
        )
    }

    pub(super) fn checkpoint_from_locked(&self, inner: &mut Inner) -> Result<()> {
        let lsn = inner.next_lsn.saturating_sub(1);
        for blobs in self.blobs.load().values() {
            blobs.sync()?;
        }
        for arena in self.multi.load().values() {
            arena.sync()?;
        }
        // Rebuild every dense space's ANN from the live columns. Any failure
        // leaves the previous graph intact and aborts the checkpoint before
        // the generation advances.
        self.rebuild_ann(inner)?;
        for postings in self.postings.load().values() {
            postings.flush_checkpoint(lsn, |slot| {
                inner
                    .points
                    .get(slot as usize)
                    .and_then(|point| point.as_ref())
                    .is_some()
            })?;
        }
        self.checkpoint_payloads(inner)?;
        let blob_lens = self
            .blobs
            .load()
            .iter()
            .map(|(name, blobs)| (name.clone(), blobs.len()))
            .collect();
        let arena_lens = self
            .multi
            .load()
            .iter()
            .map(|(name, arena)| (name.clone(), arena.len()))
            .collect();
        let arena_slots = self
            .multi
            .load()
            .iter()
            .map(|(name, arena)| (name.clone(), arena.slots()))
            .collect();
        let snapshot = NamedSnapshot {
            lsn,
            blob_lens,
            arena_lens,
            arena_slots,
            payloads_len: self.payloads.load().len(),
            points: inner
                .points
                .iter()
                .enumerate()
                .filter_map(|(slot, point)| {
                    point.as_ref().map(|point| NamedSnapshotPoint {
                        slot: slot as u32,
                        id: point.id.to_string(),
                        blobs: point
                            .blobs
                            .iter()
                            .map(|(index, blob)| (*index, *blob))
                            .collect(),
                        arena_slots: point
                            .arena_slots
                            .iter()
                            .map(|(index, slot)| (*index, *slot))
                            .collect(),
                        payload: point.payload_blob,
                        norms: self
                            .sparse_spaces()
                            .filter_map(|(space, index)| {
                                inner
                                    .norms
                                    .get(space)
                                    .and_then(|norms| norms.get(&(slot as u32)))
                                    .map(|norm| (index, *norm))
                            })
                            .collect(),
                    })
                })
                .collect(),
        };
        let gen_dir = self.generation.read().path();
        snapshot::write(&gen_dir.join("named_snapshot.bin"), &snapshot)?;
        // The authoritative manifest is written before the generation commit
        // point advances so a published generation always has a matching one.
        let generation_id = self.generation.read().id();
        self.write_spaces_manifest(&gen_dir, generation_id, lsn)?;
        // Persist derived field-index contents bound to this generation+lsn;
        // a stale/missing file is rebuilt from the authoritative payloads.
        inner.payload_indexes.save(&gen_dir, generation_id, lsn)?;
        self.generation.write().set_lsn(lsn)?;
        self.wal.truncate_through(lsn)?;
        Ok(())
    }
}
