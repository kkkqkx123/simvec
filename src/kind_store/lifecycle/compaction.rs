//! Split out of the kind-store lifecycle.

use super::*;

impl KindStore {
    /// Rewrites the whole generation and returns the new generation id.
    pub fn compact(&self) -> Result<u64> {
        self.ensure_not_poisoned()?;
        let started = std::time::Instant::now();
        let _gate = self.gate.lock();
        let mut inner = self.inner.lock();
        let reclaimed = (inner.points.len() as u64).saturating_sub(inner.live_count);
        if reclaimed == 0 {
            return Ok(0);
        }
        let lsn = inner.next_lsn.saturating_sub(1);
        let staged = self.generation.read().stage()?;
        let staged_state = match self.stage_compaction(&inner, &staged, lsn) {
            Ok(state) => state,
            Err(e) => {
                staged.discard();
                return Err(e);
            }
        };

        // Open the staged files before publication: a failure here must not
        // leave a manifest pointing at a generation the process cannot serve.
        let staged_seg_root = spaces_meta::segment_dir(staged.path(), KIND_SPACE, 0)
            .parent()
            .expect("segment dir has a parent")
            .to_path_buf();
        let blobs = SegmentedBlobs::open(
            &staged_seg_root,
            BLOBS_FILE,
            DEFAULT_SEGMENT_BYTES,
            staged_state.blobs_len,
        )?;
        let payloads = SegmentedBlobs::open(
            &staged_seg_root,
            PAYLOADS_FILE,
            DEFAULT_SEGMENT_BYTES,
            staged_state.payloads_len,
        )?;
        let postings = Postings::open_with_index_type(
            &staged
                .path()
                .join("spaces")
                .join(KIND_SPACE)
                .join(POSTINGS_DIR),
            Some(lsn),
            self.sparse_datatype,
            self.sparse_dtype_params.into(),
            self.sparse_index_type,
        )?;
        let staged_arena = if self.multi().is_some() {
            Some(MultiArena::open(
                &arena_root(staged.path()),
                staged_state.blobs_len,
                staged_state.arena_slots,
            )?)
        } else {
            None
        };
        drop((blobs, payloads, postings, staged_arena));
        let old_generation = self.generation.read().clone();
        let next_generation = old_generation.clone().publish(staged, lsn)?;
        self.generation_poisoned
            .store(true, std::sync::atomic::Ordering::Release);
        self.wal.bind_generation(next_generation.id());

        let data_dir = next_generation.path();
        let seg_root = spaces_meta::segment_dir(&data_dir, KIND_SPACE, 0)
            .parent()
            .expect("segment dir has a parent")
            .to_path_buf();
        self.blobs.store(Arc::new(SegmentedBlobs::open(
            &seg_root,
            BLOBS_FILE,
            DEFAULT_SEGMENT_BYTES,
            staged_state.blobs_len,
        )?));
        if self.multi().is_some() {
            self.multi.store(Arc::new(Some(Arc::new(MultiArena::open(
                &arena_root(&data_dir),
                staged_state.blobs_len,
                staged_state.arena_slots,
            )?))));
        }
        self.payloads.store(Arc::new(SegmentedBlobs::open(
            &seg_root,
            PAYLOADS_FILE,
            DEFAULT_SEGMENT_BYTES,
            staged_state.payloads_len,
        )?));
        self.postings.store(Arc::new(Postings::open_with_index_type(
            &data_dir.join("spaces").join(KIND_SPACE).join(POSTINGS_DIR),
            Some(lsn),
            self.sparse_datatype,
            self.sparse_dtype_params.into(),
            self.sparse_index_type,
        )?));
        let next_generation_id = next_generation.id();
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
        self.rebuild_payload_indexes_in(&mut inner);
        self.refresh_memory_caches(&inner);
        inner
            .payload_indexes
            .save(&data_dir, next_generation_id, lsn)?;

        // The published generation owns its snapshot; replay from its lsn even
        // if the checkpoint crash window leaves old WAL segments behind.
        self.wal.truncate_through(lsn)?;
        old_generation.retire()?;
        self.generation_poisoned
            .store(false, std::sync::atomic::Ordering::Release);
        self.reconcile_engine_budget();
        self.metrics().record_compaction(started.elapsed());
        Ok(reclaimed)
    }

    /// Build the data files, postings and snapshot of a compacted generation
    /// without touching the serving state.
    pub(super) fn stage_compaction(
        &self,
        inner: &Inner,
        staged: &crate::storage::generation::StagedGeneration,
        lsn: u64,
    ) -> Result<StagedKindState> {
        let dir = staged.path();
        let staging_seg_root = spaces_meta::segment_dir(dir, KIND_SPACE, 0)
            .parent()
            .expect("segment dir has a parent")
            .to_path_buf();
        let staging_blobs =
            SegmentedBlobs::create(&staging_seg_root, BLOBS_FILE, DEFAULT_SEGMENT_BYTES)?;
        let staging_payloads =
            SegmentedBlobs::create(&staging_seg_root, PAYLOADS_FILE, DEFAULT_SEGMENT_BYTES)?;
        let staging_arena = if self.multi().is_some() {
            Some(MultiArena::create(&arena_root(dir))?)
        } else {
            None
        };
        let postings = Postings::open_with_index_type(
            &dir.join("spaces").join(KIND_SPACE).join(POSTINGS_DIR),
            None,
            self.sparse_datatype,
            self.sparse_dtype_params.into(),
            self.sparse_index_type,
        )?;
        let mut points = Vec::with_capacity(inner.live_count as usize);
        let mut reverse = IdMap::with_capacity(inner.live_count as usize);
        let mut norms = HashMap::with_capacity(inner.norms.len());

        {
            let old_blobs = self.blobs.load();
            let old_reader = old_blobs.reader();
            let old_map = self.multi().and_then(|arena| arena.map());
            for (old_slot, point) in inner.points.iter().enumerate() {
                let Some(point) = point else { continue };
                let slot = points.len() as u32;
                let bytes = old_reader.bytes(point.blob).ok_or_else(|| {
                    VectorSearchError::CorruptData(format!(
                        "point {} references a missing vector blob during compaction",
                        point.id
                    ))
                })?;
                if let Some(norm) = inner.norms.get(&(old_slot as u32)) {
                    norms.insert(slot, *norm);
                }
                let blob = if let (Some(arena), Some(map)) = (&staging_arena, &old_map) {
                    let flat = crate::storage::multi_arena::multi_slice(map, point.blob, self.dim)
                        .ok_or_else(|| {
                            VectorSearchError::CorruptData(format!(
                                "point {} references a missing multi vector during compaction",
                                point.id
                            ))
                        })?;
                    arena.put(slot, self.dim, flat)?
                } else {
                    staging_blobs.append(bytes)?
                };
                let payload_blob = match &point.payload {
                    Some(payload) => Some(staging_payloads.append(&serde_json::to_vec(payload)?)?),
                    None => None,
                };
                {
                    let new_reader = staging_blobs.reader();
                    if let Some(crate::types::VectorView::Sparse { indices, values }) =
                        new_reader.view(blob)
                    {
                        postings.index(slot, indices, values)?;
                    }
                }
                reverse.insert(&point.id, slot);
                let payload_bytes = KindPoint::payload_len(point.payload.as_ref());
                points.push(Some(KindPoint {
                    id: point.id.clone(),
                    blob,
                    payload_blob,
                    payload: point.payload.clone(),
                    payload_bytes,
                }));
            }
        }
        staging_blobs.sync()?;
        if let Some(arena) = &staging_arena {
            arena.sync()?;
        }
        staging_payloads.sync()?;
        postings.flush(Some(lsn))?;

        let snapshot = KindSnapshot {
            lsn,
            blobs_len: staging_arena
                .as_ref()
                .map_or_else(|| staging_blobs.len(), |arena| arena.len()),
            arena_slots: staging_arena.as_ref().map_or(0, |arena| arena.slots()),
            payloads_len: staging_payloads.len(),
            points: points
                .iter()
                .enumerate()
                .filter_map(|(slot, point)| {
                    point.as_ref().map(|point| KindSnapshotPoint {
                        slot: slot as u32,
                        id: point.id.to_string(),
                        blob: point.blob,
                        payload: point.payload_blob,
                        norm: norms.get(&(slot as u32)).copied(),
                    })
                })
                .collect(),
        };
        snapshot::write(&dir.join("kind_snapshot.bin"), &snapshot)?;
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
            dir,
            &SpacesManifest::new(
                &self.name,
                staged.id(),
                lsn,
                spaces,
                BTreeMap::from([(KIND_SPACE.to_string(), 0u16)]),
                self.max_points,
            ),
        )?;
        Ok(StagedKindState {
            points,
            reverse,
            norms,
            blobs_len: snapshot.blobs_len,
            arena_slots: snapshot.arena_slots,
            payloads_len: snapshot.payloads_len,
        })
    }
}
