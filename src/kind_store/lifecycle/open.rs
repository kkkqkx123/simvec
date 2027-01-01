//! Split out of the kind-store lifecycle.

use super::*;
use parking_lot::RwLock;

impl KindStore {
    /// Create a new kind collection directory (`kind.bin` marker + WAL).
    pub fn create(
        dir: &Path,
        name: &str,
        config: &crate::types::CollectionConfig,
        storage: &crate::types::StorageConfig,
    ) -> Result<Arc<Self>> {
        storage.validate()?;
        config.validate_kind()?;
        config.validate_quota()?;
        std::fs::create_dir_all(dir)?;
        let dir_lock = CollectionLock::acquire(dir)?;
        let dtype = config
            .default_space()
            .map_or(crate::types::VectorDataType::F32, |space| space.dtype());
        let modifier = config
            .default_space()
            .and_then(|space| space.modifier())
            .unwrap_or_default();
        let sparse_datatype = config
            .default_space()
            .and_then(|space| space.sparse_datatype())
            .unwrap_or_default();
        let sparse_index_type = config
            .default_space()
            .and_then(|space| space.sparse_index_type())
            .unwrap_or_default();
        let sparse_dtype_params = config
            .default_space()
            .and_then(|space| space.sparse_dtype_params())
            .unwrap_or_default();
        let sparse_full_scan_threshold = config
            .default_space()
            .and_then(|space| space.sparse_full_scan_threshold());
        let memory = config.default_space().and_then(|space| space.memory());
        let dtype_params = DtypeParams::default();
        let meta = KindMeta {
            collection: name.to_string(),
            kind: config.kind,
            vector_size: config.vector_size,
            distance: config.distance,
            max_vectors_per_point: config.multi_config.map_or(0, |c| c.max_vectors_per_point),
            max_points: config.max_points,
            soft_bytes: config.soft_bytes,
            max_bytes: config.max_bytes,
        };
        let bytes = postcard::to_stdvec(&meta)?;
        std::fs::write(dir.join("kind.bin"), &bytes)?;
        let generation = Generation::create(dir)?;
        let wal = Wal::open_or_create(&dir.join("wal"), storage.wal_segment_bytes)?;
        wal.bind_generation(generation.id());
        let data_dir = generation.path();
        // `spaces.json` is the authoritative layout: every immutable space
        // parameter and the segment width live here, not in the root marker.
        let mut spaces = BTreeMap::new();
        spaces.insert(
            KIND_SPACE.to_string(),
            SpaceMeta {
                kind: config.kind,
                distance: config.distance,
                dim: config.vector_size,
                multi_config: config.multi_config,
                index: config.index.clone(),
                quantization: config.quantization_config.clone(),
                dtype,
                dtype_params,
                modifier,
                sparse_datatype,
                sparse_index_type,
                sparse_dtype_params,
                sparse_full_scan_threshold,
                memory,
                segment_slots: DEFAULT_SEGMENT_SLOTS,
            },
        );
        let mut manifest = SpacesManifest::new(
            name,
            generation.id(),
            generation.lsn(),
            spaces,
            BTreeMap::from([(KIND_SPACE.to_string(), 0u16)]),
            config.max_points,
        );
        manifest.soft_bytes = config.soft_bytes;
        manifest.max_bytes = config.max_bytes;
        spaces_meta::write(&data_dir, &manifest)?;
        let seg_root = spaces_meta::segment_dir(&data_dir, KIND_SPACE, 0)
            .parent()
            .expect("segment dir has a parent")
            .to_path_buf();
        let blobs = SegmentedBlobs::create(&seg_root, BLOBS_FILE, DEFAULT_SEGMENT_BYTES)?;
        let payloads = SegmentedBlobs::create(&seg_root, PAYLOADS_FILE, DEFAULT_SEGMENT_BYTES)?;
        let multi = if config.kind == crate::types::VectorKind::Multi {
            Some(Arc::new(MultiArena::create(&arena_root(&data_dir))?))
        } else {
            None
        };
        let postings = Postings::open_with_index_type(
            &data_dir.join("spaces").join(KIND_SPACE).join(POSTINGS_DIR),
            None,
            sparse_datatype,
            sparse_dtype_params.into(),
            sparse_index_type,
        )?;
        let store = Arc::new(Self {
            dir: dir.to_path_buf(),
            _dir_lock: dir_lock,
            generation_poisoned: AtomicBool::new(false),
            name: name.to_string(),
            kind: config.kind,
            dim: config.vector_size,
            max_vectors_per_point: meta.max_vectors_per_point,
            distance: config.distance,
            dtype,
            dtype_params,
            modifier,
            sparse_datatype,
            sparse_index_type,
            sparse_dtype_params,
            sparse_full_scan_threshold,
            memory,
            max_points: meta.max_points,
            soft_bytes: meta.soft_bytes,
            max_bytes: meta.max_bytes,
            payload_resident_bytes: AtomicU64::new(0),
            payload_index_bytes: AtomicU64::new(0),
            norms_bytes: AtomicU64::new(0),
            inner: Mutex::new(Inner::default()),
            wal,
            storage: storage.clone(),
            memory_account: RwLock::new(
                storage.memory_budget_bytes.map(|budget| {
                    Arc::new(crate::engine::memory::MemoryAccount::new(Some(budget)))
                }),
            ),
            gate: Mutex::new(()),
            checkpoint_gate_wait_us: AtomicU64::new(0),
            maintenance_error: Mutex::new(None),
            maintenance_error_count: AtomicU64::new(0),
            last_maintenance_error_unix_ms: AtomicU64::new(0),
            metrics: Metrics::default(),
            generation: parking_lot::RwLock::new(generation),
            blobs: arc_swap::ArcSwap::from(Arc::new(blobs)),
            payloads: arc_swap::ArcSwap::from(Arc::new(payloads)),
            postings: arc_swap::ArcSwap::from(Arc::new(postings)),
            multi: arc_swap::ArcSwap::from_pointee(multi),
        });
        store.register_standalone_account();
        Ok(store)
    }

    /// Open an existing kind collection: map the vector file, load the posting
    /// dictionary, then replay whatever the snapshot does not cover.
    pub fn open(dir: &Path, storage: &crate::types::StorageConfig) -> Result<Arc<Self>> {
        Self::open_with_warm(dir, storage, true)
    }

    /// Internal open with explicit control over page-cache warming. The engine
    /// defers warming until the shared memory account is populated.
    pub(crate) fn open_with_warm(
        dir: &Path,
        storage: &crate::types::StorageConfig,
        warm_on_open: bool,
    ) -> Result<Arc<Self>> {
        storage.validate()?;
        let dir_lock = CollectionLock::acquire(dir)?;
        let generation = Generation::open(dir)?;
        let data_dir = generation.path();
        // The space manifest is authoritative: configuration and segment width
        // are read from it, never from the root type marker. A generation
        // without one is an unrecognized layout and is rejected.
        let manifest = spaces_meta::read(&data_dir, generation.id(), generation.lsn())?;
        let space = manifest.spaces.get(KIND_SPACE).ok_or_else(|| {
            VectorSearchError::CorruptData(format!(
                "spaces.json for {} has no default kind space",
                dir.display()
            ))
        })?;
        let wal = Wal::open_or_create(&dir.join("wal"), storage.wal_segment_bytes)?;
        wal.bind_generation(generation.id());
        let snapshot_path = data_dir.join("kind_snapshot.bin");
        let snapshot = snapshot::read::<KindSnapshot>(&snapshot_path)?;
        if generation.lsn() == 0 && snapshot.is_none() {
            // A newly created collection has no checkpoint yet.
        } else {
            let lsn = snapshot
                .as_ref()
                .ok_or_else(|| {
                    VectorSearchError::CorruptData(format!(
                        "published generation {} has no snapshot",
                        generation.lsn()
                    ))
                })?
                .lsn;
            if lsn != generation.lsn() {
                return Err(VectorSearchError::CorruptData(format!(
                    "snapshot lsn {lsn} differs from generation lsn {}",
                    generation.lsn()
                )));
            }
        }
        let snapshot_lsn = snapshot.as_ref().map(|snapshot| snapshot.lsn);
        let seg_root = spaces_meta::segment_dir(&data_dir, KIND_SPACE, 0)
            .parent()
            .expect("segment dir has a parent")
            .to_path_buf();
        let segment_bytes = DEFAULT_SEGMENT_BYTES;
        let blobs = SegmentedBlobs::open(
            &seg_root,
            BLOBS_FILE,
            segment_bytes,
            snapshot.as_ref().map_or(0, |snapshot| snapshot.blobs_len),
        )?;
        // Without a published snapshot no payload reference is reachable, so
        // the whole file is an uncommitted tail and can be discarded.
        let payloads = SegmentedBlobs::open(
            &seg_root,
            PAYLOADS_FILE,
            segment_bytes,
            snapshot
                .as_ref()
                .map_or(0, |snapshot| snapshot.payloads_len),
        )?;
        let postings = Postings::open_with_index_type(
            &data_dir.join("spaces").join(KIND_SPACE).join(POSTINGS_DIR),
            snapshot_lsn,
            space.sparse_datatype,
            space.sparse_dtype_params.into(),
            space.sparse_index_type,
        )?;
        let multi = if space.kind == crate::types::VectorKind::Multi {
            Some(Arc::new(MultiArena::open(
                &arena_root(&data_dir),
                snapshot.as_ref().map_or(0, |snapshot| snapshot.blobs_len),
                snapshot.as_ref().map_or(0, |snapshot| snapshot.arena_slots),
            )?))
        } else {
            None
        };
        // The dictionary is only usable when the same checkpoint wrote the
        // snapshot; otherwise every live point has to be re-inverted from its
        // blob (a crash between the two files, or a first-ever open).
        let rebuild_postings = !postings.was_restored();
        let store = Arc::new(Self {
            dir: dir.to_path_buf(),
            _dir_lock: dir_lock,
            generation_poisoned: AtomicBool::new(false),
            name: manifest.collection.clone(),
            kind: space.kind,
            dim: space.dim,
            max_vectors_per_point: space.multi_config.map_or(0, |c| c.max_vectors_per_point),
            distance: space.distance,
            dtype: space.dtype,
            dtype_params: space.dtype_params,
            modifier: space.modifier,
            sparse_datatype: space.sparse_datatype,
            sparse_index_type: space.sparse_index_type,
            sparse_dtype_params: space.sparse_dtype_params,
            sparse_full_scan_threshold: space.sparse_full_scan_threshold,
            memory: space.memory,
            max_points: manifest.max_points,
            soft_bytes: manifest.soft_bytes,
            max_bytes: manifest.max_bytes,
            payload_resident_bytes: AtomicU64::new(0),
            payload_index_bytes: AtomicU64::new(0),
            norms_bytes: AtomicU64::new(0),
            inner: Mutex::new(Inner::default()),
            wal,
            storage: storage.clone(),
            memory_account: RwLock::new(
                storage.memory_budget_bytes.map(|budget| {
                    Arc::new(crate::engine::memory::MemoryAccount::new(Some(budget)))
                }),
            ),
            gate: Mutex::new(()),
            checkpoint_gate_wait_us: AtomicU64::new(0),
            maintenance_error: Mutex::new(None),
            maintenance_error_count: AtomicU64::new(0),
            last_maintenance_error_unix_ms: AtomicU64::new(0),
            metrics: Metrics::default(),
            generation: parking_lot::RwLock::new(generation),
            blobs: arc_swap::ArcSwap::from(Arc::new(blobs)),
            payloads: arc_swap::ArcSwap::from(Arc::new(payloads)),
            postings: arc_swap::ArcSwap::from(Arc::new(postings)),
            multi: arc_swap::ArcSwap::from_pointee(multi),
        });
        if let Some(snapshot) = snapshot {
            store.restore_snapshot(snapshot, rebuild_postings)?;
        }
        let floor = store.generation.read().lsn();
        let (txns, last) = store.wal.read_all_from(floor)?;
        for txn in &txns {
            store.replay_txn(txn)?;
        }
        if last > floor {
            store.inner.lock().next_lsn = last.saturating_add(1);
        }
        // Payload field indexes are derived state: declare persisted defs and
        // rebuild contents from the authoritative (restored + replayed)
        // payloads. Replay-time incremental sync above was a no-op until the
        // defs existed, so this full pass is what makes the index complete.
        store.rebuild_payload_indexes();
        store.register_standalone_account();
        if warm_on_open {
            store.prefetch_if_cached(None);
        }
        Ok(store)
    }

    /// Declare persisted field-index definitions and rebuild their contents
    /// from every live point's payload. Called on open and after compaction.
    pub(crate) fn rebuild_payload_indexes(&self) {
        let mut inner = self.inner.lock();
        self.rebuild_payload_indexes_in(&mut inner);
        self.refresh_memory_caches(&inner);
    }

    /// Rebuild field-index contents from `inner`'s live payloads with the
    /// caller holding the inner lock (open and compaction paths).
    pub(super) fn rebuild_payload_indexes_in(&self, inner: &mut Inner) {
        let defs = crate::storage::PayloadIndexManager::load_defs(&self.dir);
        if defs.is_empty() {
            return;
        }
        // Reset any partially-declared manager from a prior replay.
        inner.payload_indexes = crate::storage::PayloadIndexManager::new();
        let capacity = inner.points.len();
        for def in &defs {
            // Ignore duplicate/reserved defs defensively; create path rejects.
            let _ = inner
                .payload_indexes
                .declare(&def.field, def.schema, capacity);
        }
        // Prefer a checkpointed content file bound to this exact generation
        // and lsn. If it is missing or stale, rebuild from live payloads.
        let gen = self.generation.read();
        let restored = crate::storage::PayloadIndexManager::load(&gen.path(), gen.id(), gen.lsn())
            .is_some_and(|data| inner.payload_indexes.restore(data, gen.id(), gen.lsn()));
        drop(gen);
        if restored {
            // WAL replay after the checkpoint may have touched slots; fold
            // every live payload in again so replayed mutations are reflected.
            let live: Vec<u32> = (0..inner.points.len() as u32)
                .filter(|slot| inner.points[*slot as usize].is_some())
                .collect();
            for slot in live {
                let payload = inner.points[slot as usize]
                    .as_ref()
                    .and_then(|p| p.payload.clone());
                inner.payload_indexes.register_slot(slot, payload.as_ref());
            }
            return;
        }
        let live: Vec<u32> = (0..inner.points.len() as u32)
            .filter(|slot| inner.points[*slot as usize].is_some())
            .collect();
        let payloads: std::collections::HashMap<u32, crate::types::Payload> = live
            .iter()
            .filter_map(|slot| {
                inner.points[*slot as usize]
                    .as_ref()
                    .and_then(|p| p.payload.clone())
                    .map(|payload| (*slot, payload))
            })
            .collect();
        inner.payload_indexes.rebuild(
            capacity,
            |slot| payloads.get(&slot).cloned(),
            live.into_iter(),
        );
    }

    pub(super) fn restore_snapshot(
        &self,
        snapshot: KindSnapshot,
        rebuild_postings: bool,
    ) -> Result<()> {
        let mut inner = self.inner.lock();
        let capacity = snapshot.points.iter().map(|p| p.slot).max().unwrap_or(0) + 1;
        inner.points.resize(capacity as usize, None);
        for point in snapshot.points {
            let payload = self.load_payload(point.payload)?;
            // Structural check only: the bytes were validated before they were
            // logged, and re-validating them fully would decode every vector
            // this snapshot exists to avoid decoding.
            {
                if let Some(arena) = self.multi().as_ref() {
                    let map = arena.map().ok_or_else(|| {
                        VectorSearchError::CorruptData("empty multi arena".to_string())
                    })?;
                    let flat = crate::storage::multi_arena::multi_slice(&map, point.blob, self.dim)
                        .ok_or_else(|| {
                            VectorSearchError::CorruptData(format!(
                                "snapshot slot {} references a missing multi vector",
                                point.slot
                            ))
                        })?;
                    self.check_view(&crate::types::VectorView::Multi {
                        flat,
                        dim: self.dim,
                    })?;
                } else {
                    let blobs_guard = self.blobs.load();
                    let reader = blobs_guard.reader();
                    let view = reader.view(point.blob).ok_or_else(|| {
                        VectorSearchError::CorruptData(format!(
                            "snapshot slot {} references a missing vector blob",
                            point.slot
                        ))
                    })?;
                    self.check_view(&view)?;
                    if rebuild_postings {
                        inner.index_view(&self.postings.load(), point.slot, view)?;
                    }
                }
            }
            inner.reverse.insert_str(&point.id, point.slot);
            if let Some(norm) = point.norm {
                inner.norms.insert(point.slot, norm);
            }
            let payload_bytes = KindPoint::payload_len(payload.as_ref());
            inner.points[point.slot as usize] = Some(KindPoint {
                id: PointId::from(point.id),
                blob: point.blob,
                payload_blob: point.payload,
                payload,
                payload_bytes,
            });
            inner.resident_payload_bytes = inner
                .resident_payload_bytes
                .saturating_add(payload_bytes);
            inner.live_count += 1;
        }
        inner.next_lsn = snapshot.lsn.saturating_add(1);
        Ok(())
    }
}
