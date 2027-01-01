//! Split out of the named-store lifecycle.

use super::*;
use crate::storage::space_ann::SpaceAnn;
use crate::storage::space_quant::SpaceQuant;
use crate::types::IndexConfig;
use std::sync::Arc;

impl NamedStore {
    /// Flushes named spaces and advances the persisted checkpoint.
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
        if self.quota_soft_exceeded() {
            self.metrics()
                .record_quota_soft_degraded();
            tracing::info!(
                collection = %self.name,
                "soft byte quota exceeded; skipping automatic ANN rebuild"
            );
            return Ok(());
        }
        let ann = self.ann.load();
        let sample_bytes = crate::storage::build_budget::sample_budget_bytes(
            &self.storage,
            self.quota_used_bytes(),
            self.memory_account().as_ref(),
        );
        // Graph transient bytes are per space (only points carrying that
        // space become nodes), while the training sample is gathered,
        // consumed and dropped one space at a time, so the plan charges it
        // once rather than once per space. Named spaces never train Product
        // codes, so no codebook term belongs in this plan.
        let mut plan = crate::storage::build_budget::BuildPlan::default();
        let mut any_quant = false;
        for (name, space_ann) in ann.iter() {
            let live_in_space = self
                .vector_access_params(name)
                .map(|(space_idx, _, _, _)| {
                    inner
                        .points
                        .iter()
                        .filter(|point| {
                            point
                                .as_ref()
                                .is_some_and(|point| point.blobs.contains_key(&space_idx))
                        })
                        .count() as u64
                })
                .unwrap_or(0);
            plan.accumulate(crate::storage::build_budget::hnsw_plan(
                space_ann.graph_config(),
                live_in_space,
            ));
            any_quant |= space_ann.has_quant();
        }
        if any_quant {
            plan = plan.with_sample(sample_bytes);
        }
        if any_quant && sample_bytes == 0 {
            self.metrics().record_build_budget_skip();
            tracing::info!(
                collection = %self.name,
                "no sample budget left; skipping named ANN rebuild"
            );
            return Ok(());
        }
        let build_guard = match crate::storage::build_budget::begin_build(
            self.quota_used_bytes(),
            &self.storage,
            self.memory_account(),
            &self.name,
            plan,
        ) {
            Some(guard) => guard,
            None => {
                self.metrics().record_build_budget_skip();
                return Ok(());
            }
        };
        let sample = build_guard.sample_bytes;
        for (name, index) in ann.iter() {
            let build_started = std::time::Instant::now();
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
            match index.rebuild_from_access_with_budget(&slots, &access, sample) {
                Ok(rebuilt) => {
                    if rebuilt {
                        self.metrics().record_index_build(
                            crate::metrics::IndexTier::Hnsw,
                            build_started.elapsed(),
                        );
                    }
                }
                Err(VectorSearchError::InsufficientSpace { .. }) => {
                    tracing::info!(
                        collection = %self.name,
                        space = %name,
                        "sample budget exceeded; skipping space ANN rebuild"
                    );
                }
                Err(e) => return Err(e),
            }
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
        let spaces = self.spaces.read();
        self.write_spaces_manifest_from(gen_dir, generation, lsn, &spaces)
    }

    /// Manifest writer over an explicit space map, so the tier update can
    /// publish declarations it has not installed in memory yet.
    pub(super) fn write_spaces_manifest_from(
        &self,
        gen_dir: &Path,
        generation: u64,
        lsn: u64,
        spaces: &BTreeMap<String, NamedSpaceMeta>,
    ) -> Result<()> {
        let spaces = spaces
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
                            .iter()
                            .filter_map(|(space, index)| {
                                inner
                                    .norms
                                    .get(space)
                                    .and_then(|norms| norms.get(&(slot as u32)))
                                    .map(|norm| (*index, *norm))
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

    /// Replace the ANN tier and quantization declarations of the dense spaces.
    ///
    /// Pure declaration swap: authoritative columns, arenas, postings and
    /// payloads are untouched, only the per-space index and quantization
    /// declarations change, resolved exactly like creation (a per-space
    /// override wins, otherwise the collection tier applies). Derived graphs
    /// and codes of the changed spaces are discarded first (on disk), so a
    /// crash at any point leaves either the old or the new declaration paired
    /// with no derived files — exact scan in both cases, never a new
    /// declaration served by graphs built for the old one. The single atomic
    /// `spaces.json` write publishes the declaration; the in-memory maps swap
    /// last, with the ANN map first so a concurrent reader can only fall back
    /// to exact scan, never to a stale graph.
    ///
    /// The next checkpoint rebuilds the changed spaces from the authoritative
    /// columns and persists the fresh graphs; until then queries fall back to
    /// exact scan while `spaces()` and `collection_info` already report the
    /// new declaration. A declaration identical to the published one is a
    /// no-op success.
    pub fn update_index_and_quantization(&self, new_config: &CollectionConfig) -> Result<()> {
        self.ensure_not_poisoned()?;
        let resolve = |current: &BTreeMap<String, NamedSpaceMeta>| -> Result<BTreeMap<String, NamedSpaceMeta>> {
            let mut updated = current.clone();
            for (name, space_cfg) in &new_config.vectors {
                let Some(meta) = updated.get_mut(name) else {
                    return Err(VectorSearchError::InvalidConfig(format!(
                        "unknown named-vector space {name}"
                    )));
                };
                if meta.kind != VectorKind::Dense {
                    continue;
                }
                meta.index = space_cfg
                    .index()
                    .cloned()
                    .unwrap_or_else(|| new_config.index.clone());
                meta.quantization = space_cfg.quantization().cloned();
            }
            for (name, meta) in &updated {
                if meta.kind != VectorKind::Dense {
                    continue;
                }
                match &meta.index {
                    IndexConfig::Hnsw(hnsw) => hnsw.validate().map_err(|err| {
                        VectorSearchError::InvalidConfig(format!("space {name:?}: {err}"))
                    })?,
                    IndexConfig::Ivf(Some(ivf)) => ivf.validate().map_err(|err| {
                        VectorSearchError::InvalidConfig(format!("space {name:?}: {err}"))
                    })?,
                    IndexConfig::Ivf(None) | IndexConfig::Flat => {}
                }
                if let Some(qc) = &meta.quantization {
                    qc.validate(meta.vector_size).map_err(|err| {
                        VectorSearchError::InvalidConfig(format!("space {name:?}: {err}"))
                    })?;
                }
            }
            Ok(updated)
        };
        let changed = |current: &BTreeMap<String, NamedSpaceMeta>,
                       updated: &BTreeMap<String, NamedSpaceMeta>| {
            updated
                .iter()
                .filter(|(name, meta)| {
                    current.get(*name).is_none_or(|old| {
                        old.index != meta.index || old.quantization != meta.quantization
                    })
                })
                .map(|(name, _)| name.clone())
                .collect::<Vec<_>>()
        };
        if changed(&self.spaces.read(), &resolve(&self.spaces.read())?).is_empty() {
            return Ok(());
        }
        // Serialize with checkpoint/compaction/writes: no derived file for the
        // old declaration may be written once the new one is published.
        let _gate = self.gate.lock();
        let updated = resolve(&self.spaces.read())?;
        let current = self.spaces.read().clone();
        let changed = changed(&current, &updated);
        if changed.is_empty() {
            return Ok(());
        }
        // Discard derived files of the changed spaces before publishing, so a
        // crash leaves the old manifest with missing (rebuilt) files rather
        // than the new manifest with stale graphs. The trained in-memory
        // graphs keep serving until the swap below.
        let generation = self.generation.read();
        let gen_dir = generation.path();
        let gen_id = generation.id();
        let gen_lsn = generation.lsn();
        drop(generation);
        for name in &changed {
            for dir in [
                SpaceAnn::ann_dir(&gen_dir, name),
                SpaceQuant::quant_dir(&gen_dir, name),
            ] {
                if dir.exists() {
                    std::fs::remove_dir_all(&dir)?;
                }
            }
        }
        // The manifest stays bound to the published generation lsn: the tier
        // declarations apply to any data, so no lsn advance is needed and the
        // generation file remains the single commit point.
        self.write_spaces_manifest_from(&gen_dir, gen_id, gen_lsn, &updated)?;
        // Fresh untrained instances: the next checkpoint rebuilds them from
        // the authoritative columns. The map swaps before the space metas so
        // a concurrent reader sees no graph rather than a stale one.
        {
            let mut ann_map = (*self.ann.load_full()).clone();
            for name in &changed {
                let meta = &updated[name];
                if let Some(hnsw) = SpaceAnn::hnsw_config(&meta.index) {
                    ann_map.insert(
                        name.clone(),
                        Arc::new(SpaceAnn::create(
                            &gen_dir,
                            name,
                            meta.vector_size,
                            meta.distance,
                            hnsw,
                            meta.quantization.as_ref(),
                        )?),
                    );
                } else {
                    ann_map.remove(name);
                }
            }
            self.ann.store(Arc::new(ann_map));
        }
        *self.spaces.write() = updated;
        Ok(())
    }
}
