//! Split out of the named-store lifecycle.

use super::*;

impl NamedStore {
    pub(super) fn plan_compaction(&self, inner: &Inner) -> CompactionPlan {
        CompactionPlan {
            points: inner.points.clone(),
            norms: inner.norms.clone(),
            live_count: inner.live_count,
            next_lsn: inner.next_lsn,
        }
    }

    /// Reclaim tombstoned slots by building and publishing a complete new
    /// generation. A failure leaves the serving generation and its WAL intact.
    ///
    /// Runs in three phases so reads are only blocked for `O(1)` work:
    ///
    /// | phase | locks | work |
    /// | --- | --- | --- |
    /// | plan | `gate` + `inner` | copy the slot table out of `Inner` |
    /// | stage | `gate` only | all blob/posting/payload/ANN I/O and fsync |
    /// | publish | `gate` + `inner` | publish the generation, swap the handles |
    ///
    /// Writers are excluded for the whole call by `gate`, so `inner.points`
    /// cannot change while the `inner` lock is released — which is what makes
    /// it safe to serve reads from the old generation during staging.
    ///
    /// The rewrite covers the whole generation: while payloads are updated
    /// in place per slot, no segment-level reuse may spare untouched
    /// segments, so every compaction repacks all live slots and rebuilds all
    /// derived indexes.
    pub fn compact(&self) -> Result<u64> {
        self.ensure_not_poisoned()?;
        let started = std::time::Instant::now();
        let _gate = self.gate.lock();
        // Plan: copy the serving slot table, then release `inner` so readers
        // keep being served for the whole staging pass.
        let (plan, reclaimed) = {
            let inner = self.inner.lock();
            let reclaimed = (inner.points.len() as u64).saturating_sub(inner.live_count);
            if reclaimed == 0 {
                return Ok(0);
            }
            (self.plan_compaction(&inner), reclaimed)
        };
        let lsn = plan.next_lsn.saturating_sub(1);
        let guard = PlanGuard::new(&plan);
        let staged = self.generation.read().stage()?;
        let staged_state = match self.stage_from_plan(plan, &staged, lsn) {
            Ok(state) => state,
            Err(e) => {
                staged.discard();
                return Err(e);
            }
        };

        // Reopen every staged column and arena before publishing the generation.
        let staged_lens: HashMap<String, u64> = staged_state.blob_lens.iter().cloned().collect();
        let staged_arena_lens: HashMap<String, u64> =
            staged_state.arena_lens.iter().cloned().collect();
        let staged_arena_slots: HashMap<String, u64> =
            staged_state.arena_slots.iter().cloned().collect();
        let spaces = self.spaces.read();
        let staged_blobs = open_space_blobs(staged.path(), &spaces, &staged_lens)?;
        let staged_multi = open_multi_arenas(
            staged.path(),
            &spaces,
            &staged_arena_lens,
            &staged_arena_slots,
        )?;
        let payloads = SegmentedBlobs::open(
            &payload_root(staged.path()),
            PAYLOADS_FILE,
            DEFAULT_SEGMENT_BYTES,
            staged_state.payloads_len,
        )?;
        let postings = open_postings(staged.path(), &spaces, Some(lsn))?;
        drop((staged_blobs, staged_multi, payloads, postings));
        // Publish: re-take `inner` for the O(1) switch. `gate` excluded every
        // writer for the whole call, so the staged plan must still describe the
        // serving state; anything else means an unlocked mutation path exists
        // and publishing would lose it.
        guard.finish();
        let mut inner = self.inner.lock();
        if inner.live_count != guard.live_count || inner.next_lsn != guard.next_lsn {
            staged.discard();
            return Err(VectorSearchError::Internal(format!(
                "compaction plan invalidated while staging: live_count {} -> {}, next_lsn {} -> {}",
                guard.live_count, inner.live_count, guard.next_lsn, inner.next_lsn
            )));
        }
        let old_generation = self.generation.read().clone();
        let next_generation = old_generation.clone().publish(staged, lsn)?;
        self.generation_poisoned
            .store(true, std::sync::atomic::Ordering::Release);
        self.wal.bind_generation(next_generation.id());

        let data_dir = next_generation.path();
        self.blobs.store(Arc::new(open_space_blobs(
            &data_dir,
            &spaces,
            &staged_lens,
        )?));
        self.multi.store(Arc::new(open_multi_arenas(
            &data_dir,
            &spaces,
            &staged_arena_lens,
            &staged_arena_slots,
        )?));
        self.payloads.store(Arc::new(SegmentedBlobs::open(
            &payload_root(&data_dir),
            PAYLOADS_FILE,
            DEFAULT_SEGMENT_BYTES,
            staged_state.payloads_len,
        )?));
        self.postings
            .store(Arc::new(open_postings(&data_dir, &spaces, Some(lsn))?));
        // The space map cannot change under the gate: compaction is the only
        // writer excluded here besides the tier update, which also takes it.
        // Drop the guard before the rebuild below so the ANN pass sees the
        // same declarations through its own short locks.
        drop(spaces);
        *self.generation.write() = next_generation;
        inner.points = staged_state.points;
        inner.reverse = staged_state.reverse;
        inner.norms = staged_state.norms;
        inner.resident_payload_bytes = inner
            .points
            .iter()
            .flatten()
            .map(|point| point.payload_bytes)
            .sum();
        let slot_capacity = inner.points.len() as u64;
        let new_ann = {
            let spaces = self.spaces.read();
            build_ann_map_open(&data_dir, &spaces, slot_capacity)?
        };
        // Adopt the graphs migrated during staging *before* publishing the map,
        // so `rebuild_ann` below sees a graph that already covers the new rows
        // and only has to refresh quantized codes. A failure here is not fatal:
        // the space keeps its untrained index and the rebuild below produces a
        // fresh graph from the authoritative column.
        for (name, index) in staged_state.remapped_ann {
            let (Some(ann), Some(slots)) = (new_ann.get(&name), staged_state.live_slots.get(&name))
            else {
                continue;
            };
            if let Err(error) = ann.adopt_remapped(index, slots) {
                tracing::warn!(
                    space = %name,
                    %error,
                    "adopting the migrated hnsw graph failed; falling back to a rebuild"
                );
            }
        }
        self.ann.store(Arc::new(new_ann));
        self.rebuild_ann(&inner)?;
        // The field indexes were rebuilt from the staged payloads and written
        // to the staged generation during staging; publish only installs the
        // in-memory manager.
        if let Some(indexes) = staged_state.payload_indexes {
            inner.payload_indexes = indexes;
        }
        self.refresh_memory_caches(&inner);
        // Release `inner` before the last two steps: neither the WAL truncate
        // nor deleting the old generation reads in-memory state, and both are
        // fsync-bound, so keeping the lock would put I/O back into the window
        // that blocks readers.
        drop(inner);

        self.wal.truncate_through(lsn)?;
        old_generation.retire()?;
        self.generation_poisoned
            .store(false, std::sync::atomic::Ordering::Release);
        self.reconcile_engine_budget();
        self.metrics().record_compaction(started.elapsed());
        Ok(reclaimed)
    }
    /// Build the data files, postings, payload indexes and snapshot of a
    /// compacted generation without touching the serving state.
    ///
    /// Consumes the plan: the staged slot table takes ownership of every point
    /// payload, so a compaction never holds `inner` and never copies a payload
    /// twice.
    pub(super) fn stage_from_plan(
        &self,
        plan: CompactionPlan,
        staged: &crate::storage::generation::StagedGeneration,
        lsn: u64,
    ) -> Result<StagedNamedState> {
        let dir = staged.path();
        let spaces = self.spaces.read();
        let staging_blobs = create_space_blobs(dir, &spaces)?;
        let staging_multi = create_multi_arenas(dir, &spaces)?;
        let staging_payloads =
            SegmentedBlobs::create(&payload_root(dir), PAYLOADS_FILE, DEFAULT_SEGMENT_BYTES)?;
        let postings = open_postings(dir, &spaces, None)?;
        drop(spaces);
        let old_blobs = self.blobs.load_full();
        // One mapping per Multi space, held for the whole compaction pass.
        let old_multi_maps = self.multi_maps();
        let CompactionPlan {
            points: planned,
            norms: planned_norms,
            ..
        } = plan;

        // New slot numbering (live points packed into a dense prefix) and the
        // per-space row sets that dense ANN graphs have to cover. Derived in
        // one pass so the graph migration and the rebuild that may follow it
        // can never disagree about which slots exist.
        let mut remap: Vec<Option<u32>> = vec![None; planned.len()];
        let mut live_slots: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        {
            let ann = self.ann.load();
            let mut cursor = 0u32;
            for (old_slot, point) in planned.iter().enumerate() {
                let Some(point) = point else { continue };
                remap[old_slot] = Some(cursor);
                if !ann.is_empty() {
                    for index in point.blobs.keys() {
                        let Some(space) = self.space_at(*index) else {
                            continue;
                        };
                        if ann.contains_key(space) {
                            live_slots
                                .entry(space.to_string())
                                .or_default()
                                .push(cursor);
                        }
                    }
                }
                cursor += 1;
            }
        }

        // Migrate the dense ANN graphs onto the new numbering while the old
        // generation is still published: this is what keeps a graph rebuild
        // out of the publish step.
        let remapped_ann = self.stage_remapped_graphs(&planned, &remap, &live_slots);

        let mut points = Vec::with_capacity(planned.len());
        let mut reverse = IdMap::with_capacity(planned.len());
        let mut norms: HashMap<String, HashMap<u32, f32>> = HashMap::new();

        for (old_slot, point) in planned.into_iter().enumerate() {
            let Some(point) = point else { continue };
            let slot = points.len() as u32;
            let mut stored: BTreeMap<u16, BlobRef> = BTreeMap::new();
            let mut arena_slots: BTreeMap<u16, u32> = BTreeMap::new();
            for (index, old_ref) in &point.blobs {
                let space = self.space_at(*index).ok_or_else(|| {
                    VectorSearchError::CorruptData(format!("unknown space index {index}"))
                })?;
                if let (Some(map), Some(meta), Some(arena)) = (
                    old_multi_maps.get(space),
                    self.space_meta(space),
                    staging_multi.get(space),
                ) {
                    // Multi space: read the flattened sub-vectors from the old
                    // arena and repack them into the staging arena at the
                    // compacted (dense) slot, which also resets stale capacity.
                    let flat =
                        crate::storage::multi_arena::multi_slice(map, *old_ref, meta.vector_size)
                            .ok_or_else(|| {
                            VectorSearchError::CorruptData(format!(
                                "point {} references a missing Multi vector during compaction",
                                point.id
                            ))
                        })?;
                    let blob = arena.put(slot, meta.vector_size, flat)?;
                    stored.insert(*index, blob);
                    arena_slots.insert(*index, slot);
                } else {
                    let old_store = old_blobs.get(space).ok_or_else(|| {
                        VectorSearchError::CorruptData(format!("missing vector column for {space}"))
                    })?;
                    let old_reader = old_store.reader();
                    let old_bytes = old_reader.bytes(*old_ref).ok_or_else(|| {
                        VectorSearchError::CorruptData(format!(
                            "point {} references a missing vector blob during compaction",
                            point.id
                        ))
                    })?;
                    let blob = staging_blobs
                        .get(space)
                        .expect("staged column exists")
                        .append(old_bytes)?;
                    stored.insert(*index, blob);
                }
            }
            for (space, space_norms) in &planned_norms {
                if let Some(norm) = space_norms.get(&(old_slot as u32)) {
                    norms.entry(space.clone()).or_default().insert(slot, *norm);
                }
            }
            let payload_blob = match &point.payload {
                Some(payload) => Some(staging_payloads.append(&serde_json::to_vec(payload)?)?),
                None => None,
            };
            // Re-invert every sparse space on the compacted slot. Posting
            // lists are keyed by slot, so untouched spaces need rebinding too.
            for (index, blob) in &stored {
                let Some(space) = self.space_at(*index) else {
                    continue;
                };
                let Some(space_postings) = postings.get(space) else {
                    continue;
                };
                let staged_column = staging_blobs.get(space).expect("staged column exists");
                let reader = staged_column.reader();
                let bytes = reader.bytes(*blob).expect("staged blob present");
                if let Some(crate::types::VectorView::Sparse { indices, values }) =
                    crate::storage::point_blobs::decode_vector(bytes)
                {
                    space_postings.index(slot, indices, values)?;
                }
            }
            reverse.insert(&point.id, slot);
            let payload_bytes = NamedPoint::payload_len(point.payload.as_ref());
            points.push(Some(NamedPoint {
                id: point.id,
                blobs: stored,
                arena_slots,
                payload_blob,
                payload: point.payload,
                payload_bytes,
            }));
        }

        for blobs in staging_blobs.values() {
            blobs.sync()?;
        }
        for arena in staging_multi.values() {
            arena.sync()?;
        }
        staging_payloads.sync()?;
        for space_postings in postings.values() {
            space_postings.flush(Some(lsn))?;
        }

        // Everything the new generation needs is durable at this point and
        // nothing has been published: the crash window a compaction can legally
        // die in. Reopening must therefore serve the previous generation
        // unchanged (the staging directory is ignored on open).
        crate::storage::fault::fault_point("named_compaction_staged");
        #[cfg(test)]
        stage_pause();

        // Field indexes are keyed by the compacted slots and derived from the
        // payloads, so they are built here (off the `inner` lock) and written
        // to the staged generation. Publish only installs them.
        let payload_indexes = self.stage_payload_indexes(&points, dir, staged.id(), lsn)?;

        let snapshot = NamedSnapshot {
            lsn,
            blob_lens: staging_blobs
                .iter()
                .map(|(name, blobs)| (name.clone(), blobs.len()))
                .collect(),
            arena_lens: staging_multi
                .iter()
                .map(|(name, arena)| (name.clone(), arena.len()))
                .collect(),
            arena_slots: staging_multi
                .iter()
                .map(|(name, arena)| (name.clone(), arena.slots()))
                .collect(),
            payloads_len: staging_payloads.len(),
            points: points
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
                                norms
                                    .get(space)
                                    .and_then(|space_norms| space_norms.get(&(slot as u32)))
                                    .map(|norm| (*index, *norm))
                            })
                            .collect(),
                    })
                })
                .collect(),
        };
        snapshot::write(&dir.join("named_snapshot.bin"), &snapshot)?;
        self.write_spaces_manifest(dir, staged.id(), lsn)?;
        Ok(StagedNamedState {
            points,
            reverse,
            norms,
            blob_lens: snapshot.blob_lens,
            arena_lens: snapshot.arena_lens,
            arena_slots: snapshot.arena_slots,
            payloads_len: snapshot.payloads_len,
            live_slots,
            remapped_ann,
            payload_indexes,
        })
    }

    /// Rebuild every declared field index from `points` and persist the result
    /// into `dir`, which is the generation the compaction is about to publish.
    /// Returns `None` when the collection declares no field index.
    ///
    /// The checkpointed content file of the *serving* generation is
    /// deliberately not consulted: it is bound to another generation id and
    /// would be discarded anyway.
    pub(super) fn stage_payload_indexes(
        &self,
        points: &[Option<NamedPoint>],
        dir: &Path,
        generation: u64,
        lsn: u64,
    ) -> Result<Option<crate::storage::PayloadIndexManager>> {
        let defs = crate::storage::PayloadIndexManager::load_defs(&self.dir);
        if defs.is_empty() {
            return Ok(None);
        }
        let mut indexes = crate::storage::PayloadIndexManager::new();
        for def in &defs {
            let _ = indexes.declare(&def.field, def.schema, points.len());
        }
        let live: Vec<u32> = (0..points.len() as u32)
            .filter(|slot| points[*slot as usize].is_some())
            .collect();
        let payloads: HashMap<u32, crate::types::Payload> = live
            .iter()
            .filter_map(|slot| {
                points[*slot as usize]
                    .as_ref()
                    .and_then(|point| point.payload.clone())
                    .map(|payload| (*slot, payload))
            })
            .collect();
        let payloads = std::sync::Arc::new(payloads);
        indexes.rebuild(
            points.len(),
            {
                let payloads = payloads.clone();
                move |slot| payloads.get(&slot).cloned()
            },
            live.into_iter(),
        );
        indexes.save(dir, generation, lsn)?;
        Ok(Some(indexes))
    }

    /// Migrate every trained dense-space graph onto the compacted slot
    /// numbering. Runs while the old generation's blobs are still the
    /// published ones — `remap_topology` only compares old-slot distances, so
    /// the authoritative column read here is the correct source.
    ///
    /// A space is left out (and therefore rebuilt after the switch) when it has
    /// no trained graph, when the migration declines, or when the migrated node
    /// set does not cover the new rows exactly.
    pub(super) fn stage_remapped_graphs(
        &self,
        points: &[Option<NamedPoint>],
        remap: &[Option<u32>],
        live_slots: &BTreeMap<String, Vec<u32>>,
    ) -> BTreeMap<String, crate::index::HnswIndex> {
        let mut out = BTreeMap::new();
        if live_slots.is_empty() {
            return out;
        }
        let old_ann = self.ann.load();
        let old_blobs = self.blobs.load();
        for (name, slots) in live_slots {
            let Some(ann) = old_ann.get(name) else {
                continue;
            };
            if !ann.is_trained() {
                continue;
            }
            let Some((space_idx, dim, dtype, qparams)) = self.vector_access_params(name) else {
                continue;
            };
            let Some(column) = old_blobs.get(name) else {
                continue;
            };
            let reader = column.reader();
            let access = crate::named_store::vector_access::NamedVectorAccess::from_points(
                points, reader, space_idx, dim, dtype, qparams,
            );
            if let Some((index, orphaned)) = ann.remap_into(slots, remap, &access) {
                if !orphaned.is_empty() {
                    tracing::debug!(
                        space = %name,
                        orphaned = orphaned.len(),
                        "compaction migrated the hnsw topology and repaired ground edges"
                    );
                }
                out.insert(name.clone(), index);
            }
        }
        out
    }
}
