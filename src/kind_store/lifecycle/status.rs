//! Split out of the kind-store lifecycle.

use super::*;

impl KindStore {
    /// Flushes kind spaces and advances the persisted checkpoint.
    pub fn checkpoint(&self) -> Result<()> {
        self.ensure_not_poisoned()?;
        let started = std::time::Instant::now();
        let _gate = self.gate.lock();
        self.checkpoint_gate_wait_us.store(
            started.elapsed().as_micros() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        let mut inner = self.inner.lock();
        let result = self.checkpoint_from_locked(&mut inner);
        if result.is_ok() {
            self.reconcile_engine_budget();
            self.metrics().record_checkpoint(started.elapsed());
        }
        result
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
        self.maintenance_error_count
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.last_maintenance_error_unix_ms.store(
            crate::metrics::unix_ms_now(),
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    /// Clear the recorded maintenance failure after a successful job.
    pub(crate) fn clear_maintenance_error(&self) {
        *self.maintenance_error.lock() = None;
    }

    /// Recorded maintenance failure, if any.
    pub(crate) fn maintenance_error(&self) -> Option<String> {
        self.maintenance_error.lock().clone()
    }

    /// Maintenance failures observed on this handle.
    pub(crate) fn maintenance_error_count(&self) -> u64 {
        self.maintenance_error_count
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Unix millis of the last maintenance failure, 0 when none observed.
    pub(crate) fn last_maintenance_error_unix_ms(&self) -> u64 {
        self.last_maintenance_error_unix_ms
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(super) fn checkpoint_from_locked(&self, inner: &mut Inner) -> Result<()> {
        let lsn = inner.next_lsn.saturating_sub(1);
        self.blobs.load().sync()?;
        if let Some(arena) = self.multi().as_ref() {
            arena.sync()?;
        }
        // The manifest carries `lsn`: it is the promise that these postings
        // describe exactly the snapshot written below. df excludes tombstones
        // so IDF and the postings-vs-scan planner see live frequencies only.
        self.postings.load().flush_checkpoint(lsn, |slot| {
            inner
                .points
                .get(slot as usize)
                .and_then(|point| point.as_ref())
                .is_some()
        })?;
        self.checkpoint_payloads(inner)?;
        let snapshot = KindSnapshot {
            lsn,
            blobs_len: self
                .multi()
                .as_ref()
                .map_or_else(|| self.blobs.load().len(), |arena| arena.len()),
            arena_slots: self.multi().as_ref().map_or(0, |arena| arena.slots()),
            payloads_len: self.payloads.load().len(),
            points: inner
                .points
                .iter()
                .enumerate()
                .filter_map(|(slot, point)| {
                    point.as_ref().map(|point| KindSnapshotPoint {
                        slot: slot as u32,
                        id: point.id.to_string(),
                        blob: point.blob,
                        payload: point.payload_blob,
                        norm: inner.norms.get(&(slot as u32)).copied(),
                    })
                })
                .collect(),
        };
        let gen_dir = self.generation.read().path();
        snapshot::write(&gen_dir.join("kind_snapshot.bin"), &snapshot)?;
        // Write the authoritative space manifest with the new lsn before the
        // generation commit point advances, so a published generation always
        // has a manifest whose lsn matches generation.bin.
        let mut spaces = BTreeMap::new();
        spaces.insert(
            KIND_SPACE.to_string(),
            SpaceMeta {
                kind: self.kind,
                distance: self.distance,
                dim: self.dim,
                multi_config: if self.kind == crate::types::VectorKind::Multi {
                    Some(crate::types::MultiConfig::new(
                        self.max_vectors_per_point.max(1),
                    ))
                } else {
                    None
                },
                index: crate::types::IndexConfig::Flat,
                quantization: None,
                dtype: self.dtype,
                dtype_params: self.dtype_params,
                modifier: self.modifier,
                sparse_datatype: self.sparse_datatype,
                sparse_index_type: self.sparse_index_type,
                sparse_dtype_params: self.sparse_dtype_params,
                sparse_full_scan_threshold: self.sparse_full_scan_threshold,
                memory: self.memory,
                segment_slots: DEFAULT_SEGMENT_SLOTS,
            },
        );
        spaces_meta::write(
            &gen_dir,
            &SpacesManifest::new(
                &self.name,
                self.generation.read().id(),
                lsn,
                spaces,
                BTreeMap::from([(KIND_SPACE.to_string(), 0u16)]),
                self.max_points,
            ),
        )?;
        // Persist derived field-index contents bound to this generation+lsn.
        // `field_indexes.bin` is acceleration only: a stale/missing file is
        // ignored on open and rebuilt from the authoritative payloads.
        inner
            .payload_indexes
            .save(&gen_dir, self.generation.read().id(), lsn)?;
        // Bind the WAL watermark to this generation before it can be advanced.
        self.generation.write().set_lsn(lsn)?;
        // Everything up to `lsn` is durable in the snapshot, so whole segments
        // covered by it can be unlinked instead of rewritten.
        self.wal.truncate_through(lsn)?;
        Ok(())
    }
}
