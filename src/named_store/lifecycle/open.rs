//! Split out of the named-store lifecycle.

use super::*;
use parking_lot::RwLock;

impl NamedStore {
    /// Creates a named store with the given spaces and opens it for use.
    pub fn create(
        dir: &Path,
        name: &str,
        spaces: &BTreeMap<String, VectorSpaceConfig>,
        max_points: Option<u64>,
        index: &crate::types::IndexConfig,
        storage: &crate::types::StorageConfig,
    ) -> Result<Arc<Self>> {
        Self::create_with_quota(
            dir,
            name,
            spaces,
            max_points,
            crate::types::QuotaLimits::default(),
            index,
            storage,
        )
    }

    /// Create with explicit byte quotas. The original arity stays as a
    /// thin forwarder so existing callers keep compiling.
    pub fn create_with_quota(
        dir: &Path,
        name: &str,
        spaces: &BTreeMap<String, VectorSpaceConfig>,
        max_points: Option<u64>,
        quotas: crate::types::QuotaLimits,
        index: &crate::types::IndexConfig,
        storage: &crate::types::StorageConfig,
    ) -> Result<Arc<Self>> {
        storage.validate()?;
        let mut config = CollectionConfig::with_named(spaces.clone());
        config.max_points = max_points;
        config.soft_bytes = quotas.soft_bytes;
        config.max_bytes = quotas.max_bytes;
        config.index = index.clone();
        config.validate_kind()?;
        config.validate_quota()?;
        std::fs::create_dir_all(dir)?;
        let dir_lock = CollectionLock::acquire(dir)?;
        let meta = NamedMeta {
            collection: name.to_string(),
            spaces: spaces
                .iter()
                .map(|(name, config)| {
                    (
                        name.clone(),
                        NamedSpaceMeta {
                            kind: config.kind(),
                            vector_size: config.vector_size(),
                            distance: config.distance(),
                            multi_config: config.multi_config(),
                            index: config.index().cloned().unwrap_or_else(|| index.clone()),
                            quantization: config.quantization().cloned(),
                            modifier: config.modifier().unwrap_or_default(),
                            sparse_datatype: config.sparse_datatype().unwrap_or_default(),
                            sparse_index_type: config.sparse_index_type().unwrap_or_default(),
                            sparse_dtype_params: config.sparse_dtype_params().unwrap_or_default(),
                            sparse_full_scan_threshold: config.sparse_full_scan_threshold(),
                            memory: config.memory(),
                        },
                    )
                })
                .collect(),
            max_points,
            soft_bytes: quotas.soft_bytes,
            max_bytes: quotas.max_bytes,
        };
        let bytes = postcard::to_stdvec(&meta)?;
        std::fs::write(dir.join("named.bin"), &bytes)?;
        let generation = Generation::create(dir)?;
        let wal = Wal::open_or_create(&dir.join("wal"), storage.wal_segment_bytes)?;
        wal.bind_generation(generation.id());
        let data_dir = generation.path();
        // spaces.json is the authoritative layout: all declared spaces, their
        // index/quantization selection and segment width are recorded here.
        let dtype_map = build_dtype_map(spaces);
        let space_order = space_order_from_config(spaces);
        let spaces_meta_map = build_space_meta(spaces, index);
        let mut manifest = SpacesManifest::new(
            name,
            generation.id(),
            generation.lsn(),
            spaces_meta_map,
            space_order.clone(),
            max_points,
        );
        manifest.soft_bytes = quotas.soft_bytes;
        manifest.max_bytes = quotas.max_bytes;
        spaces_meta::write(&data_dir, &manifest)?;
        let blobs = create_space_blobs(&data_dir, &meta.spaces)?;
        let multi = create_multi_arenas(&data_dir, &meta.spaces)?;
        let payloads = SegmentedBlobs::create(
            &payload_root(&data_dir),
            PAYLOADS_FILE,
            DEFAULT_SEGMENT_BYTES,
        )?;
        let postings = open_postings(&data_dir, &meta.spaces, None)?;
        let ann = build_ann_map(&data_dir, &meta.spaces)?;
        let store = Arc::new(Self {
            dir: dir.to_path_buf(),
            _dir_lock: dir_lock,
            generation_poisoned: AtomicBool::new(false),
            name: name.to_string(),
            spaces: RwLock::new(meta.spaces),
            space_order,
            max_points,
            soft_bytes: quotas.soft_bytes,
            max_bytes: quotas.max_bytes,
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
            ann: arc_swap::ArcSwap::from_pointee(ann),
            multi: arc_swap::ArcSwap::from(Arc::new(multi)),
            dtype_map,
        });
        store.register_standalone_account();
        Ok(store)
    }

    /// Open an existing named collection: map each space's column, load the
    /// per-space dictionaries, then replay what the snapshot does not cover.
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
        let wal = Wal::open_or_create(&dir.join("wal"), storage.wal_segment_bytes)?;
        wal.bind_generation(generation.id());
        let data_dir = generation.path();
        // Rebuild the space declarations from the authoritative manifest.
        let manifest = spaces_meta::read(&data_dir, generation.id(), generation.lsn())?;
        let spaces: BTreeMap<String, NamedSpaceMeta> = manifest
            .spaces
            .iter()
            .map(|(name, space)| {
                (
                    name.clone(),
                    NamedSpaceMeta {
                        kind: space.kind,
                        vector_size: space.dim,
                        distance: space.distance,
                        multi_config: space.multi_config,
                        index: space.index.clone(),
                        quantization: space.quantization.clone(),
                        modifier: space.modifier,
                        sparse_datatype: space.sparse_datatype,
                        sparse_index_type: space.sparse_index_type,
                        sparse_dtype_params: space.sparse_dtype_params,
                        sparse_full_scan_threshold: space.sparse_full_scan_threshold,
                        memory: space.memory,
                    },
                )
            })
            .collect();
        let meta = NamedMeta {
            collection: manifest.collection.clone(),
            spaces: spaces.clone(),
            max_points: manifest.max_points,
            soft_bytes: manifest.soft_bytes,
            max_bytes: manifest.max_bytes,
        };
        let space_order = manifest.space_order.clone();
        let dtype_map: BTreeMap<String, (crate::types::VectorDataType, DtypeParams)> = manifest
            .spaces
            .iter()
            .map(|(name, space)| (name.clone(), (space.dtype, space.dtype_params)))
            .collect();
        let snapshot_path = data_dir.join("named_snapshot.bin");
        let snapshot = snapshot::read::<NamedSnapshot>(&snapshot_path)?;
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
        let blob_lens: HashMap<String, u64> = snapshot
            .as_ref()
            .map(|snapshot| snapshot.blob_lens.iter().cloned().collect())
            .unwrap_or_default();
        let arena_lens: HashMap<String, u64> = snapshot
            .as_ref()
            .map(|snapshot| snapshot.arena_lens.iter().cloned().collect())
            .unwrap_or_default();
        let arena_slots: HashMap<String, u64> = snapshot
            .as_ref()
            .map(|snapshot| snapshot.arena_slots.iter().cloned().collect())
            .unwrap_or_default();
        let blobs = open_space_blobs(&data_dir, &meta.spaces, &blob_lens)?;
        let multi = open_multi_arenas(&data_dir, &meta.spaces, &arena_lens, &arena_slots)?;
        let payloads = SegmentedBlobs::open(
            &payload_root(&data_dir),
            PAYLOADS_FILE,
            DEFAULT_SEGMENT_BYTES,
            snapshot
                .as_ref()
                .map_or(0, |snapshot| snapshot.payloads_len),
        )?;
        let postings = open_postings(&data_dir, &meta.spaces, snapshot_lsn)?;
        let rebuild_postings = postings.values().any(|space| !space.was_restored());
        // Quantized codes are sized by slot capacity, which the snapshot fixes.
        let slot_capacity = snapshot.as_ref().map_or(0, |snapshot| {
            snapshot
                .points
                .iter()
                .map(|point| point.slot)
                .max()
                .map_or(0, |slot| u64::from(slot) + 1)
        });
        let ann = build_ann_map_open(&data_dir, &meta.spaces, slot_capacity)?;
        let store = Arc::new(Self {
            dir: dir.to_path_buf(),
            _dir_lock: dir_lock,
            generation_poisoned: AtomicBool::new(false),
            name: meta.collection.clone(),
            spaces: RwLock::new(meta.spaces),
            space_order,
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
            ann: arc_swap::ArcSwap::from_pointee(ann),
            multi: arc_swap::ArcSwap::from(Arc::new(multi)),
            dtype_map,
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
        store.rebuild_payload_indexes();
        store.register_standalone_account();
        if warm_on_open {
            store.prefetch_if_cached(None);
        }
        Ok(store)
    }

    /// Declare persisted field-index defs and rebuild contents from all live
    /// points' payloads. Payload is shared across spaces, so one manager serves
    /// the whole collection; slot keys are the global point slots.
    pub(crate) fn rebuild_payload_indexes(&self) {
        let mut inner = self.inner.lock();
        self.rebuild_payload_indexes_in(&mut inner);
        self.refresh_memory_caches(&inner);
    }

    /// Rebuild field-index contents from `inner`'s live payloads, assuming the
    /// caller already holds the inner lock (open and compaction paths).
    pub(super) fn rebuild_payload_indexes_in(&self, inner: &mut Inner) {
        let defs = crate::storage::PayloadIndexManager::load_defs(&self.dir);
        if defs.is_empty() {
            return;
        }
        inner.payload_indexes = crate::storage::PayloadIndexManager::new();
        let capacity = inner.points.len();
        for def in &defs {
            let _ = inner
                .payload_indexes
                .declare(&def.field, def.schema, capacity);
        }
        // Prefer a checkpointed content file bound to this generation+lsn;
        // rebuild from live payloads when it is missing or stale.
        let gen = self.generation.read();
        let restored = crate::storage::PayloadIndexManager::load(&gen.path(), gen.id(), gen.lsn())
            .is_some_and(|data| inner.payload_indexes.restore(data, gen.id(), gen.lsn()));
        drop(gen);
        let live: Vec<u32> = (0..inner.points.len() as u32)
            .filter(|slot| inner.points[*slot as usize].is_some())
            .collect();
        if restored {
            // Fold live payloads in again to reflect any WAL replay after the
            // checkpoint the restored file describes.
            for slot in &live {
                let payload = inner.points[*slot as usize]
                    .as_ref()
                    .and_then(|p| p.payload.clone());
                inner.payload_indexes.register_slot(*slot, payload.as_ref());
            }
            return;
        }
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
        snapshot: NamedSnapshot,
        rebuild_postings: bool,
    ) -> Result<()> {
        let spaces = self.spaces.read();
        let mut inner = self.inner.lock();
        let capacity = snapshot.points.iter().map(|p| p.slot).max().unwrap_or(0) + 1;
        inner.points.resize(capacity as usize, None);
        let blobs_map = self.blobs.load_full();
        // One arena mapping per Multi space, held for the whole restore pass.
        let multi_maps = self.multi_maps();
        for point in snapshot.points {
            let payload = self.load_payload(point.payload)?;
            let point_arena_slots: HashMap<u16, u32> = point.arena_slots.into_iter().collect();
            let mut stored: BTreeMap<u16, BlobRef> = BTreeMap::new();
            let mut arena_slots: BTreeMap<u16, u32> = BTreeMap::new();
            for (index, blob) in point.blobs {
                let space = self.space_at(index).ok_or_else(|| {
                    VectorSearchError::CorruptData(format!(
                        "snapshot slot {} references unknown space index {index}",
                        point.slot
                    ))
                })?;
                if let (Some(map), Some(meta)) = (multi_maps.get(space), spaces.get(space)) {
                    // Multi space: the blob points into the arena, not the
                    // column. Structural check only — contents were validated
                    // on write. An old snapshot without an arena slot is a
                    // layout this build cannot serve; reject it rather than
                    // silently misreading the blob column.
                    let slot = point_arena_slots.get(&index).copied().ok_or_else(|| {
                        VectorSearchError::CorruptData(format!(
                            "snapshot slot {} has a Multi space {space} without an arena slot",
                            point.slot
                        ))
                    })?;
                    let flat =
                        crate::storage::multi_arena::multi_slice(map, blob, meta.vector_size)
                            .ok_or_else(|| {
                                VectorSearchError::CorruptData(format!(
                                    "snapshot slot {} references a missing Multi vector in {space}",
                                    point.slot
                                ))
                            })?;
                    self.check_view(
                        space,
                        &crate::types::VectorView::Multi {
                            flat,
                            dim: meta.vector_size,
                        },
                    )?;
                    arena_slots.insert(index, slot);
                } else {
                    let store = blobs_map.get(space).ok_or_else(|| {
                        VectorSearchError::CorruptData(format!("missing vector column for {space}"))
                    })?;
                    let reader = store.reader();
                    let bytes = reader.bytes(blob).ok_or_else(|| {
                        VectorSearchError::CorruptData(format!(
                            "snapshot slot {} references a missing vector blob",
                            point.slot
                        ))
                    })?;
                    let mut scratch = Vec::new();
                    let view = self.view_space(space, bytes, &mut scratch).ok_or_else(|| {
                        VectorSearchError::CorruptData(format!(
                            "snapshot slot {} holds an undecodable {space} vector",
                            point.slot
                        ))
                    })?;
                    self.check_view(space, &view)?;
                    if rebuild_postings {
                        if let Some(postings) = self.postings_of(space) {
                            inner.index_view(&postings, space, point.slot, view)?;
                        }
                    }
                }
                stored.insert(index, blob);
            }
            inner.reverse.insert_str(&point.id, point.slot);
            for (index, norm) in point.norms {
                if let Some(space) = self.space_at(index) {
                    inner
                        .norms
                        .entry(space.to_string())
                        .or_default()
                        .insert(point.slot, norm);
                }
            }
            let payload_bytes = NamedPoint::payload_len(payload.as_ref());
            inner.points[point.slot as usize] = Some(NamedPoint {
                id: PointId::from(point.id),
                blobs: stored,
                arena_slots,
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
