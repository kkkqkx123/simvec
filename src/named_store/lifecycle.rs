use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use parking_lot::Mutex;

use crate::error::{Result, VectorSearchError};
use crate::metrics::Metrics;
use crate::storage::multi_arena::MultiArena;
use crate::storage::point_blobs::BlobRef;
use crate::storage::postings::Postings;
use crate::storage::segmented_blobs::{SegmentedBlobs, DEFAULT_SEGMENT_BYTES};
use crate::storage::spaces_meta::{
    self, DtypeParams, SpaceMeta, SpacesManifest, DEFAULT_SEGMENT_SLOTS,
};
use crate::storage::{snapshot, CollectionLock, Generation, IdMap, Wal, WalRecord, WalTxn};
use crate::types::{CollectionConfig, Payload, PointId, VectorData, VectorKind, VectorSpaceConfig};

use super::{
    Inner, NamedMeta, NamedPoint, NamedSnapshot, NamedSnapshotPoint, NamedSpaceMeta, NamedStore,
};

/// File holding the append-only point vectors inside each segment directory.
const BLOBS_FILE: &str = "points.bin";
/// File holding the append-only JSON payloads inside each segment directory.
const PAYLOADS_FILE: &str = "payloads.bin";
/// Directory holding the per-space postings.
const POSTINGS_DIR: &str = "postings";
/// Reserved directory holding the JSON payload stream. Vector bytes live in
/// each declared space's own `segments/` tree.
const PAYLOAD_SPACE: &str = "_payloads";

/// State staged for a compacted generation.
struct StagedNamedState {
    points: Vec<Option<NamedPoint>>,
    reverse: IdMap,
    norms: HashMap<String, HashMap<u32, f32>>,
    blob_lens: Vec<(String, u64)>,
    arena_lens: Vec<(String, u64)>,
    arena_slots: Vec<(String, u64)>,
    payloads_len: u64,
}

impl NamedStore {
    /// Create a new named collection directory (`named.bin` marker + WAL).
    pub fn create(
        dir: &Path,
        name: &str,
        spaces: &BTreeMap<String, VectorSpaceConfig>,
        max_points: Option<u64>,
        index: &crate::types::IndexConfig,
        storage: &crate::types::StorageConfig,
    ) -> Result<Arc<Self>> {
        let mut config = CollectionConfig::with_named(spaces.clone());
        config.max_points = max_points;
        config.index = index.clone();
        config.validate_kind()?;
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
                            index: config
                                .index()
                                .cloned()
                                .unwrap_or_else(|| index.clone()),
                            quantization: config.quantization().cloned(),
                            modifier: config.modifier().unwrap_or_default(),
                            sparse_datatype: config.sparse_datatype().unwrap_or_default(),
                        },
                    )
                })
                .collect(),
            max_points,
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
        spaces_meta::write(
            &data_dir,
            &SpacesManifest::new(
                name,
                generation.id(),
                generation.lsn(),
                spaces_meta_map,
                space_order.clone(),
                max_points,
            ),
        )?;
        let blobs = create_space_blobs(&data_dir, &meta.spaces)?;
        let multi = create_multi_arenas(&data_dir, &meta.spaces)?;
        let payloads = SegmentedBlobs::create(&payload_root(&data_dir), PAYLOADS_FILE, DEFAULT_SEGMENT_BYTES)?;
        let postings = open_postings(&data_dir, &meta.spaces, None)?;
        let ann = build_ann_map(&data_dir, &meta.spaces)?;
        Ok(Arc::new(Self {
            dir: dir.to_path_buf(),
            _dir_lock: dir_lock,
            generation_poisoned: AtomicBool::new(false),
            name: name.to_string(),
            spaces: meta.spaces,
            space_order,
            max_points,
            inner: Mutex::new(Inner::default()),
            wal,
            storage: storage.clone(),
            gate: Mutex::new(()),
            metrics: Metrics::default(),
            generation: parking_lot::RwLock::new(generation),
            blobs: arc_swap::ArcSwap::from(Arc::new(blobs)),
            payloads: arc_swap::ArcSwap::from(Arc::new(payloads)),
            postings: arc_swap::ArcSwap::from(Arc::new(postings)),
            ann: arc_swap::ArcSwap::from_pointee(ann),
            multi: arc_swap::ArcSwap::from(Arc::new(multi)),
            dtype_map,
        }))
    }

    /// Open an existing named collection: map each space's column, load the
    /// per-space dictionaries, then replay what the snapshot does not cover.
    pub fn open(dir: &Path, storage: &crate::types::StorageConfig) -> Result<Arc<Self>> {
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
                    },
                )
            })
            .collect();
        let meta = NamedMeta {
            collection: manifest.collection.clone(),
            spaces: spaces.clone(),
            max_points: manifest.max_points,
        };
        let space_order = manifest.space_order.clone();
        let dtype_map: BTreeMap<
            String,
            (crate::types::VectorDataType, DtypeParams),
        > = manifest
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
        let slot_capacity = snapshot
            .as_ref()
            .map(|snapshot| {
                snapshot
                    .points
                    .iter()
                    .map(|point| point.slot as u64 + 1)
                    .max()
                    .unwrap_or(1)
            })
            .unwrap_or(1);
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
            snapshot.as_ref().map_or(0, |snapshot| snapshot.payloads_len),
        )?;
        let postings = open_postings(&data_dir, &meta.spaces, snapshot_lsn)?;
        let rebuild_postings = postings.values().any(|space| !space.was_restored());
        let ann = build_ann_map_open(&data_dir, &meta.spaces, slot_capacity)?;
        let store = Arc::new(Self {
            dir: dir.to_path_buf(),
            _dir_lock: dir_lock,
            generation_poisoned: AtomicBool::new(false),
            name: meta.collection.clone(),
            spaces: meta.spaces,
            space_order,
            max_points: meta.max_points,
            inner: Mutex::new(Inner::default()),
            wal,
            storage: storage.clone(),
            gate: Mutex::new(()),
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
        Ok(store)
    }

    /// Declare persisted field-index defs and rebuild contents from all live
    /// points' payloads. Payload is shared across spaces, so one manager serves
    /// the whole collection; slot keys are the global point slots.
    pub(crate) fn rebuild_payload_indexes(&self) {
        let mut inner = self.inner.lock();
        self.rebuild_payload_indexes_in(&mut inner);
    }

    /// Rebuild field-index contents from `inner`'s live payloads, assuming the
    /// caller already holds the inner lock (open and compaction paths).
    fn rebuild_payload_indexes_in(&self, inner: &mut Inner) {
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
            .is_some_and(|data| {
                inner
                    .payload_indexes
                    .restore(data, gen.id(), gen.lsn())
            });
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

    fn restore_snapshot(&self, snapshot: NamedSnapshot, rebuild_postings: bool) -> Result<()> {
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
                if let (Some(map), Some(meta)) = (multi_maps.get(space), self.spaces.get(space)) {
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
                    let flat = crate::storage::multi_arena::multi_slice(
                        map, blob, meta.vector_size,
                    )
                    .ok_or_else(|| {
                        VectorSearchError::CorruptData(format!(
                            "snapshot slot {} references a missing Multi vector in {space}",
                            point.slot
                        ))
                    })?;
                    self.check_view(space, &crate::types::VectorView::Multi {
                        flat,
                        dim: meta.vector_size,
                    })?;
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
            inner.points[point.slot as usize] = Some(NamedPoint {
                id: PointId::from(point.id),
                blobs: stored,
                arena_slots,
                payload_blob: point.payload,
                payload,
            });
            inner.live_count += 1;
        }
        inner.next_lsn = snapshot.lsn.saturating_add(1);
        Ok(())
    }

    /// Publish a snapshot of the live state and drop the WAL it covers.
    ///
    /// Same ordering contract as `KindStore`: data files, then the posting
    /// manifests, then the snapshot that references them, then the log.
    pub fn checkpoint(&self) -> Result<()> {
        self.ensure_not_poisoned()?;
        let _gate = self.gate.lock();
        let mut inner = self.inner.lock();
        self.checkpoint_from_locked(&mut inner)
    }

    /// Rebuild each dense space's ANN from the live points. Reads vectors out
    /// of the committed blob stream through one reader pass; a space whose
    /// points never carry that space is simply left untrained.
    fn rebuild_ann(&self, inner: &Inner) -> Result<()> {
        if self.ann.load().is_empty() {
            return Ok(());
        }
        let blobs_map = self.blobs.load_full();
        let ann = self.ann.load();
        for (name, index) in ann.iter() {
            let Some(space_idx) = self.order_of(name) else { continue };
            let (dtype, dtype_params) = self
                .dtype_map
                .get(name)
                .copied()
                .unwrap_or((crate::types::VectorDataType::F32, DtypeParams::default()));
            let qparams = crate::distance::dtype::QuantParams {
                scale: dtype_params.scale,
                zero_point: dtype_params.zero_point,
            };
            let typed = dtype != crate::types::VectorDataType::F32;
            let store = blobs_map.get(name).ok_or_else(|| {
                VectorSearchError::CorruptData(format!("missing vector column for {name}"))
            })?;
            let reader = store.reader();
            let mut arena: Vec<Box<[f32]>> = Vec::new();
            let mut slots: Vec<u32> = Vec::with_capacity(inner.live_count as usize);
            for (slot, point) in inner.points.iter().enumerate() {
                let Some(point) = point else { continue };
                let Some(blob) = point.blobs.get(&space_idx) else { continue };
                let Some(bytes) = reader.bytes(*blob) else { continue };
                if typed {
                    if let Ok(crate::types::VectorData::Dense(values)) =
                        crate::storage::point_blobs::decode_vector_typed(bytes, qparams)
                    {
                        arena.push(values.into_boxed_slice());
                        slots.push(slot as u32);
                    }
                } else if matches!(
                    crate::storage::point_blobs::decode_vector(bytes),
                    Some(crate::types::VectorView::Dense(_))
                ) {
                    slots.push(slot as u32);
                }
            }
            if typed {
                let rows: Vec<(u32, &[f32])> = slots
                    .into_iter()
                    .zip(arena.iter())
                    .map(|(slot, values)| (slot, values.as_ref()))
                    .collect();
                index.rebuild(&rows)?;
            } else {
                let mut rows: Vec<(u32, &[f32])> = Vec::with_capacity(slots.len());
                for slot in slots {
                    let point = inner.points[slot as usize].as_ref().expect("live slot");
                    let blob = point.blobs.get(&space_idx).expect("entry present");
                    let bytes = reader.bytes(*blob).expect("blob present");
                    if let Some(crate::types::VectorView::Dense(values)) =
                        crate::storage::point_blobs::decode_vector(bytes)
                    {
                        rows.push((slot, values));
                    }
                }
                index.rebuild(&rows)?;
            }
        }
        Ok(())
    }

    /// Publish the authoritative space manifest for a generation/lsn pair.
    fn write_spaces_manifest(&self, gen_dir: &Path, generation: u64, lsn: u64) -> Result<()> {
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
            postings.flush(Some(lsn))?;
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
                        blobs: point.blobs.iter().map(|(index, blob)| (*index, *blob)).collect(),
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
        inner
            .payload_indexes
            .save(&gen_dir, generation_id, lsn)?;
        self.generation.write().set_lsn(lsn)?;
        self.wal.truncate_through(lsn)?;
        Ok(())
    }

    /// Reclaim tombstoned slots by building and publishing a complete new
    /// generation. A failure leaves the serving generation and its WAL intact.
    pub fn compact(&self) -> Result<u64> {
        self.ensure_not_poisoned()?;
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

        // Reopen every staged column and arena before publishing the generation.
        let staged_lens: HashMap<String, u64> = staged_state.blob_lens.iter().cloned().collect();
        let staged_arena_lens: HashMap<String, u64> =
            staged_state.arena_lens.iter().cloned().collect();
        let staged_arena_slots: HashMap<String, u64> =
            staged_state.arena_slots.iter().cloned().collect();
        let staged_blobs = open_space_blobs(staged.path(), &self.spaces, &staged_lens)?;
        let staged_multi =
            open_multi_arenas(staged.path(), &self.spaces, &staged_arena_lens, &staged_arena_slots)?;
        let payloads = SegmentedBlobs::open(
            &payload_root(staged.path()),
            PAYLOADS_FILE,
            DEFAULT_SEGMENT_BYTES,
            staged_state.payloads_len,
        )?;
        let postings = open_postings(staged.path(), &self.spaces, Some(lsn))?;
        drop((staged_blobs, staged_multi, payloads, postings));
        let old_generation = self.generation.read().clone();
        let next_generation = old_generation.clone().publish(staged, lsn)?;
        self.generation_poisoned
            .store(true, std::sync::atomic::Ordering::Release);
        self.wal.bind_generation(next_generation.id());

        let data_dir = next_generation.path();
        self.blobs.store(Arc::new(open_space_blobs(
            &data_dir, &self.spaces, &staged_lens,
        )?));
        self.multi.store(Arc::new(open_multi_arenas(
            &data_dir,
            &self.spaces,
            &staged_arena_lens,
            &staged_arena_slots,
        )?));
        self.payloads.store(Arc::new(SegmentedBlobs::open(
            &payload_root(&data_dir),
            PAYLOADS_FILE,
            DEFAULT_SEGMENT_BYTES,
            staged_state.payloads_len,
        )?));
        self.postings.store(Arc::new(open_postings(
            &data_dir, &self.spaces, Some(lsn),
        )?));
        let next_generation_id = next_generation.id();
        *self.generation.write() = next_generation;
        inner.points = staged_state.points;
        inner.reverse = staged_state.reverse;
        inner.norms = staged_state.norms;
        let ann_capacity = inner.points.len() as u64;
        let new_ann = build_ann_map_open(&data_dir, &self.spaces, ann_capacity)?;
        self.ann.store(Arc::new(new_ann));
        self.rebuild_ann(&inner)?;
        self.rebuild_payload_indexes_in(&mut inner);
        inner
            .payload_indexes
            .save(&data_dir, next_generation_id, lsn)?;

        self.wal.truncate_through(lsn)?;
        old_generation.retire()?;
        self.generation_poisoned
            .store(false, std::sync::atomic::Ordering::Release);
        Ok(reclaimed)
    }

    /// Build the data files, postings and snapshot of a compacted generation
    /// without touching the serving state.
    fn stage_compaction(
        &self,
        inner: &Inner,
        staged: &crate::storage::generation::StagedGeneration,
        lsn: u64,
    ) -> Result<StagedNamedState> {
        let dir = staged.path();
        let staging_blobs = create_space_blobs(dir, &self.spaces)?;
        let staging_multi = create_multi_arenas(dir, &self.spaces)?;
        let staging_payloads =
            SegmentedBlobs::create(&payload_root(dir), PAYLOADS_FILE, DEFAULT_SEGMENT_BYTES)?;
        let postings = open_postings(dir, &self.spaces, None)?;
        let old_blobs = self.blobs.load_full();
        // One mapping per Multi space, held for the whole compaction pass.
        let old_multi_maps = self.multi_maps();
        let mut points = Vec::with_capacity(inner.live_count as usize);
        let mut reverse = IdMap::with_capacity(inner.live_count as usize);
        let mut norms: HashMap<String, HashMap<u32, f32>> = HashMap::new();

        for (old_slot, point) in inner.points.iter().enumerate() {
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
                    self.spaces.get(space),
                    staging_multi.get(space),
                ) {
                    // Multi space: read the flattened sub-vectors from the old
                    // arena and repack them into the staging arena at the
                    // compacted (dense) slot, which also resets stale capacity.
                    let flat = crate::storage::multi_arena::multi_slice(map, *old_ref, meta.vector_size)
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
            for (space, space_norms) in &inner.norms {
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
                let Some(space) = self.space_at(*index) else { continue };
                let Some(space_postings) = postings.get(space) else { continue };
                let staged = staging_blobs.get(space).expect("staged column exists");
                let reader = staged.reader();
                let bytes = reader.bytes(*blob).expect("staged blob present");
                if let Some(crate::types::VectorView::Sparse { indices, values }) =
                    crate::storage::point_blobs::decode_vector(bytes)
                {
                    space_postings.index(slot, indices, values)?;
                }
            }
            reverse.insert(&point.id, slot);
            points.push(Some(NamedPoint {
                id: point.id.clone(),
                blobs: stored,
                arena_slots,
                payload_blob,
                payload: point.payload.clone(),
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
                        blobs: point.blobs.iter().map(|(index, blob)| (*index, *blob)).collect(),
                        arena_slots: point
                            .arena_slots
                            .iter()
                            .map(|(index, slot)| (*index, *slot))
                            .collect(),
                        payload: point.payload_blob,
                        norms: self
                            .sparse_spaces()
                            .filter_map(|(space, index)| {
                                norms
                                    .get(space)
                                    .and_then(|space_norms| space_norms.get(&(slot as u32)))
                                    .map(|norm| (index, *norm))
                            })
                            .collect(),
                    })
                })
                .collect(),
        };
        snapshot::write(&dir.join("named_snapshot.bin"), &snapshot)?;
        self.write_spaces_manifest(&dir, staged.id(), lsn)?;
        Ok(StagedNamedState {
            points,
            reverse,
            norms,
            blob_lens: snapshot.blob_lens,
            arena_lens: snapshot.arena_lens,
            arena_slots: snapshot.arena_slots,
            payloads_len: snapshot.payloads_len,
        })
    }

    /// Materialize one payload from its committed blob.
    fn load_payload(&self, blob: Option<BlobRef>) -> Result<Option<Payload>> {
        let Some(blob) = blob else {
            return Ok(None);
        };
        let payloads_guard = self.payloads.load();
        let reader = payloads_guard.reader();
        let bytes = reader.bytes(blob).ok_or_else(|| {
            VectorSearchError::CorruptData("snapshot references a missing payload blob".to_string())
        })?;
        Ok(Some(serde_json::from_slice(bytes)?))
    }

    /// Append JSON for changed payloads only; unchanged handles are reused so
    /// a checkpoint that follows a vector-only write does not grow the file.
    fn checkpoint_payloads(&self, inner: &mut Inner) -> Result<()> {
        for point in inner.points.iter_mut().flatten() {
            if point.payload.is_some() && point.payload_blob.is_none() {
                let bytes = serde_json::to_vec(point.payload.as_ref().expect("checked above"))?;
                point.payload_blob = Some(self.payloads.load().append(&bytes)?);
            }
        }
        self.payloads.load().sync()?;
        Ok(())
    }

    fn replay_txn(&self, txn: &WalTxn) -> Result<()> {
        let mut inner = self.inner.lock();
        for record in &txn.ops {
            match record {
                WalRecord::UpsertVectors {
                    id,
                    vectors,
                    payload,
                } => {
                    self.apply_upsert(&mut inner, id.clone(), vectors.clone(), payload.clone())?;
                }
                WalRecord::PatchNamedVectors { id, vectors } => {
                    self.apply_patch(&mut inner, id.clone(), vectors.clone())?;
                }
                WalRecord::Delete { point_id } => {
                    if let Some(slot) = inner.reverse.get_str(point_id) {
                        inner.tombstone_slot(slot);
                    }
                }
                WalRecord::DeleteBatch { point_ids } => {
                    for point_id in point_ids {
                        if let Some(slot) = inner.reverse.get_str(point_id) {
                            inner.tombstone_slot(slot);
                        }
                    }
                }
                WalRecord::SetPayload { point_id, payload } => {
                    let Some(slot) = inner.reverse.get_str(point_id) else {
                        continue;
                    };
                    if let Some(Some(point)) = inner.points.get_mut(slot as usize) {
                        let payload = payload
                            .as_ref()
                            .map(|p| serde_json::from_str(p))
                            .transpose()?;
                        point.replace_payload(payload);
                    }
                }
                WalRecord::DeletePayloadKeys { point_id, keys } => {
                    let Some(slot) = inner.reverse.get_str(point_id) else {
                        continue;
                    };
                    if let Some(Some(point)) = inner.points.get_mut(slot as usize) {
                        if let Some(payload) = &mut point.payload {
                            for key in keys {
                                payload.remove(key);
                            }
                        }
                        point.touch_payload();
                    }
                }
                WalRecord::SetPayloadField {
                    point_id,
                    key,
                    value,
                } => {
                    let Some(slot) = inner.reverse.get_str(point_id) else {
                        continue;
                    };
                    if let Some(Some(point)) = inner.points.get_mut(slot as usize) {
                        let payload = point.payload.get_or_insert_with(Default::default);
                        let value: serde_json::Value = serde_json::from_str(value)?;
                        payload.insert(key.clone(), value);
                        point.touch_payload();
                    }
                }
                WalRecord::Compact => {}
                WalRecord::Upsert { .. } | WalRecord::Quantize => {
                    return Err(VectorSearchError::CorruptData(format!(
                        "unexpected WAL record in named collection {}",
                        self.dir.display()
                    )));
                }
            }
        }
        Ok(())
    }

    /// Apply an already-validated upsert as a pure state transition.
    ///
    /// Space names, kinds, dimensions, capacity and payload JSON were checked
    /// in `write::validate_records` before the WAL append, so replay never
    /// re-validates a persisted transaction.
    /// Decode one space's encoded vector into an owned payload (fetch paths).
    pub(super) fn decode_space_data(&self, space: &str, bytes: &[u8]) -> Option<crate::types::VectorData> {
        let (dtype, params) = self
            .dtype_map
            .get(space)
            .copied()
            .unwrap_or((crate::types::VectorDataType::F32, DtypeParams::default()));
        if dtype == crate::types::VectorDataType::F32 {
            return crate::storage::point_blobs::decode_vector(bytes).map(|v| v.to_data());
        }
        let qparams = crate::distance::dtype::QuantParams {
            scale: params.scale,
            zero_point: params.zero_point,
        };
        crate::storage::point_blobs::decode_vector_typed(bytes, qparams).ok()
    }

    /// Decode one space's encoded vector into a borrowable view. The default
    /// f32 dtype is zero-copy (borrowed from `bytes`); typed encodings are
    /// decoded into `scratch`.
    fn view_space<'a>(
        &self,
        space: &str,
        bytes: &'a [u8],
        scratch: &'a mut Vec<f32>,
    ) -> Option<crate::types::VectorView<'a>> {
        let (dtype, params) = self
            .dtype_map
            .get(space)
            .copied()
            .unwrap_or((crate::types::VectorDataType::F32, DtypeParams::default()));
        let qparams = crate::distance::dtype::QuantParams {
            scale: params.scale,
            zero_point: params.zero_point,
        };
        crate::storage::point_blobs::view_for_score(bytes, dtype, qparams, scratch)
    }

    /// Encode one space's vector with that space's element dtype.
    fn encode_space(&self, space: &str, data: &VectorData) -> Result<Vec<u8>> {
        let (dtype, params) = self
            .dtype_map
            .get(space)
            .copied()
            .unwrap_or((crate::types::VectorDataType::F32, DtypeParams::default()));
        let qparams = crate::distance::dtype::QuantParams {
            scale: params.scale,
            zero_point: params.zero_point,
        };
        Ok(crate::storage::point_blobs::encode_vector_typed(data, dtype, qparams)?.0)
    }

    /// Store one space's vector for a point. Multi spaces go to their arena,
    /// reusing `slot_hint` (the point's previous arena slot, when it had one)
    /// so capacity is reused in place; every other kind appends to its column.
    /// Returns the blob handle and, for a Multi space, the arena slot used.
    fn store_space(
        &self,
        space: &str,
        data: &VectorData,
        slot_hint: Option<u32>,
    ) -> Result<(BlobRef, Option<u32>)> {
        if let VectorData::Multi(multi) = data {
            let meta = self.spaces.get(space).ok_or_else(|| {
                VectorSearchError::InvalidConfig(format!("unknown named-vector space {space}"))
            })?;
            let arena = self.multi_of(space).ok_or_else(|| {
                VectorSearchError::Internal(format!("missing Multi arena for space {space}"))
            })?;
            let slot = slot_hint.unwrap_or_else(|| arena.slots() as u32);
            let blob = arena.put(slot, meta.vector_size, &multi.flat)?;
            return Ok((blob, Some(slot)));
        }
        let bytes = self.encode_space(space, data)?;
        Ok((self.space_blobs(space).append(&bytes)?, None))
    }

    pub(super) fn apply_upsert(
        &self,
        inner: &mut Inner,
        id: String,
        vectors: BTreeMap<String, VectorData>,
        payload: Option<String>,
    ) -> Result<()> {
        let payload: Option<Payload> = payload
            .as_ref()
            .map(|p| serde_json::from_str(p))
            .transpose()?;
        let old_slot = inner.reverse.get_str(&id);
        let old_point = old_slot.and_then(|s| inner.points[s as usize].clone());
        let slot = inner.points.len() as u32;
        let mut stored: BTreeMap<u16, BlobRef> = BTreeMap::new();
        let mut arena_slots: BTreeMap<u16, u32> = BTreeMap::new();
        for (space, data) in &vectors {
            let index = self.order_of(space).ok_or_else(|| {
                VectorSearchError::InvalidConfig(format!("unknown named-vector space {space}"))
            })?;
            let hint = old_point
                .as_ref()
                .and_then(|p| p.arena_slots.get(&index).copied());
            let (blob, arena_slot) = self.store_space(space, data, hint)?;
            stored.insert(index, blob);
            if let Some(slot) = arena_slot {
                arena_slots.insert(index, slot);
            }
            if let VectorData::Sparse { indices, values } = data {
                if let Some(postings) = self.postings_of(space) {
                    inner.index_sparse(&postings, space, slot, indices, values)?;
                }
            }
        }
        // A partial upsert keeps every undeclared space byte-for-byte. Their
        // postings must be rebound to the new slot, but their vectors are not
        // re-encoded or copied. Multi spaces keep both their arena blob and
        // their stable arena slot, so capacity is still reused in place.
        if let Some(old) = old_point {
            for (index, blob) in &old.blobs {
                if stored.contains_key(index) {
                    continue;
                }
                stored.insert(*index, *blob);
                if let Some(arena_slot) = old.arena_slots.get(index) {
                    arena_slots.insert(*index, *arena_slot);
                    continue;
                }
                let Some(space) = self.space_at(*index) else { continue };
                let Some(postings) = self.postings_of(space) else { continue };
                let column = self.space_blobs(space);
                let reader = column.reader();
                let bytes = reader.bytes(*blob).ok_or_else(|| {
                        VectorSearchError::CorruptData(format!(
                            "point {id} references a missing {space} blob"
                        ))
                    })?;
                let mut scratch = Vec::new();
                let view = self.view_space(space, bytes, &mut scratch).ok_or_else(|| {
                    VectorSearchError::CorruptData(format!("undecodable {space} vector"))
                })?;
                inner.index_view(&postings, space, slot, view)?;
            }
        }
        if let Some(old_slot) = old_slot {
            inner.tombstone_slot(old_slot);
            self.unregister_slot_index(inner, old_slot);
        }
        inner.reverse.insert_str(&id, slot);
        inner.points.push(Some(NamedPoint {
            id: PointId::from(id),
            blobs: stored,
            arena_slots,
            payload,
            payload_blob: None,
        }));
        inner.live_count += 1;
        self.sync_slot_index(inner, slot);
        Ok(())
    }

    /// Apply an already-validated named-space patch. Only the targeted
    /// columns are re-encoded; untouched columns are reused by reference.
    pub(super) fn apply_patch(
        &self,
        inner: &mut Inner,
        id: String,
        vectors: BTreeMap<String, VectorData>,
    ) -> Result<()> {
        let Some(old_slot) = inner.reverse.get_str(&id) else {
            return Ok(());
        };
        let Some(existing) = inner.points[old_slot as usize].clone() else {
            return Err(VectorSearchError::CorruptData(format!(
                "point {id} has no slot"
            )));
        };
        let slot = inner.points.len() as u32;
        let mut stored = existing.blobs.clone();
        let mut arena_slots = existing.arena_slots.clone();
        for (space, data) in &vectors {
            let index = self.order_of(space).ok_or_else(|| {
                VectorSearchError::CorruptData(format!("patch targets unknown space {space}"))
            })?;
            let hint = existing.arena_slots.get(&index).copied();
            let (blob, arena_slot) = self.store_space(space, data, hint)?;
            stored.insert(index, blob);
            match arena_slot {
                Some(slot) => {
                    arena_slots.insert(index, slot);
                }
                None => {
                    // A non-Multi space overwrote a formerly Multi slot is not
                    // possible (kind is validated), but drop a stale entry
                    // defensively so the snapshot never references a dead arena.
                    arena_slots.remove(&index);
                }
            }
        }
        // Every sparse space is re-inverted on the new slot: postings are
        // keyed by slot, including spaces the patch did not touch. Multi
        // spaces have no postings; they keep their arena blob and slot.
        for (index, blob) in &stored {
            let Some(space) = self.space_at(*index) else { continue };
            let Some(postings) = self.postings_of(space) else { continue };
            let column = self.space_blobs(space);
            let reader = column.reader();
            let Some(bytes) = reader.bytes(*blob) else {
                // A Multi blob does not live in the column; skip its postings.
                continue;
            };
            let mut scratch = Vec::new();
            let Some(view) = self.view_space(space, bytes, &mut scratch) else {
                continue;
            };
            inner.index_view(&postings, space, slot, view)?;
        }
        inner.tombstone_slot(old_slot);
        self.unregister_slot_index(inner, old_slot);
        inner.reverse.insert_str(&id, slot);
        inner.points.push(Some(NamedPoint {
            id: existing.id,
            blobs: stored,
            arena_slots,
            payload_blob: existing.payload_blob,
            payload: existing.payload,
        }));
        inner.live_count += 1;
        self.sync_slot_index(inner, slot);
        Ok(())
    }

    /// Validate a patch against the declared spaces before it reaches the WAL.
    pub(super) fn validate_patch(&self, vectors: &BTreeMap<String, VectorData>) -> Result<()> {
        for (name, data) in vectors {
            let Some(space) = self.spaces.get(name) else {
                return Err(VectorSearchError::InvalidConfig(format!(
                    "unknown named-vector space {name}"
                )));
            };
            if data.kind() != space.kind {
                return Err(VectorSearchError::InvalidConfig(format!(
                    "space {name} kind is {}, payload kind is {}",
                    space.kind.as_name(),
                    data.kind().as_name()
                )));
            }
            let max_vectors = space
                .multi_config
                .map_or(1, |multi| multi.max_vectors_per_point);
            data.validate(space.vector_size, max_vectors)?;
        }
        Ok(())
    }

    /// Validate a whole point against the declared space set.
    pub(super) fn validate_vectors(&self, vectors: &BTreeMap<String, VectorData>) -> Result<()> {
        if vectors.len() != self.spaces.len() {
            return Err(VectorSearchError::InvalidConfig(format!(
                "named point carries {} spaces but the collection declares {}",
                vectors.len(),
                self.spaces.len()
            )));
        }
        for (name, data) in vectors {
            let Some(space) = self.spaces.get(name) else {
                return Err(VectorSearchError::InvalidConfig(format!(
                    "unknown named-vector space {name}"
                )));
            };
            if data.kind() != space.kind {
                return Err(VectorSearchError::InvalidConfig(format!(
                    "space {name} kind is {}, payload kind is {}",
                    space.kind.as_name(),
                    data.kind().as_name()
                )));
            }
            let max_vectors = space
                .multi_config
                .map_or(1, |multi| multi.max_vectors_per_point);
            data.validate(space.vector_size, max_vectors)?;
        }
        Ok(())
    }

    /// Structural validation of a stored space vector (snapshot restore).
    fn check_view(&self, space: &str, data: &crate::types::VectorView<'_>) -> Result<()> {
        use crate::types::VectorView;
        let Some(meta) = self.spaces.get(space) else {
            return Err(VectorSearchError::CorruptData(format!(
                "stored payload references unknown space {space}"
            )));
        };
        if data.kind() != meta.kind {
            return Err(VectorSearchError::CorruptData(format!(
                "space {space} kind is {}, stored payload kind is {}",
                meta.kind.as_name(),
                data.kind().as_name()
            )));
        }
        match data {
            VectorView::Dense(values) => {
                if values.len() != meta.vector_size {
                    return Err(VectorSearchError::CorruptData(format!(
                        "space {space} holds {} values, expected {}",
                        values.len(),
                        meta.vector_size
                    )));
                }
            }
            VectorView::Sparse { indices, values } => {
                if indices.len() != values.len() {
                    return Err(VectorSearchError::CorruptData(format!(
                        "space {space} holds a ragged sparse vector"
                    )));
                }
                if let Some(&last) = indices.last() {
                    if last as usize >= meta.vector_size {
                        return Err(VectorSearchError::CorruptData(format!(
                            "space {space} term {last} exceeds the vocabulary bound {}",
                            meta.vector_size
                        )));
                    }
                }
            }
            VectorView::Multi { flat, dim } => {
                if *dim != meta.vector_size {
                    return Err(VectorSearchError::CorruptData(format!(
                        "space {space} multi dimension {dim} differs from the declared {}",
                        meta.vector_size
                    )));
                }
                let count = flat.len() / (*dim).max(1);
                let cap = meta
                    .multi_config
                    .map_or(1, |multi| multi.max_vectors_per_point)
                    .max(1);
                if count == 0 || count > cap {
                    return Err(VectorSearchError::CorruptData(format!(
                        "space {space} multi vector has {count} sub-vectors, limit {cap}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Root of the shared payload column. Reserved so a user space can never
/// collide with it (validated in `CollectionConfig::validate_kind`).
fn payload_root(gen_dir: &Path) -> PathBuf {
    spaces_meta::segment_dir(gen_dir, PAYLOAD_SPACE, 0)
        .parent()
        .expect("segment dir has a parent")
        .to_path_buf()
}

/// Root of one space's vector column.
fn space_root(gen_dir: &Path, space: &str) -> PathBuf {
    spaces_meta::segment_dir(gen_dir, space, 0)
        .parent()
        .expect("segment dir has a parent")
        .to_path_buf()
}

/// Root of one Multi space's arena (`vectors.bin` + `offsets.bin`), a sibling
/// of that space's `segments/` directory.
fn arena_root(gen_dir: &Path, space: &str) -> PathBuf {
    space_root(gen_dir, space).join("arena")
}

/// Create one arena per declared Multi space.
fn create_multi_arenas(
    gen_dir: &Path,
    spaces: &BTreeMap<String, NamedSpaceMeta>,
) -> Result<BTreeMap<String, Arc<MultiArena>>> {
    spaces
        .iter()
        .filter(|(_, meta)| meta.kind == VectorKind::Multi)
        .map(|(name, _)| {
            Ok((
                name.clone(),
                Arc::new(MultiArena::create(&arena_root(gen_dir, name))?),
            ))
        })
        .collect()
}

/// Open one arena per declared Multi space at the committed lengths/slots.
fn open_multi_arenas(
    gen_dir: &Path,
    spaces: &BTreeMap<String, NamedSpaceMeta>,
    lens: &HashMap<String, u64>,
    slots: &HashMap<String, u64>,
) -> Result<BTreeMap<String, Arc<MultiArena>>> {
    spaces
        .iter()
        .filter(|(_, meta)| meta.kind == VectorKind::Multi)
        .map(|(name, _)| {
            Ok((
                name.clone(),
                Arc::new(MultiArena::open(
                    &arena_root(gen_dir, name),
                    lens.get(name).copied().unwrap_or(0),
                    slots.get(name).copied().unwrap_or(0),
                )?),
            ))
        })
        .collect()
}

fn create_space_blobs(
    gen_dir: &Path,
    spaces: &BTreeMap<String, NamedSpaceMeta>,
) -> Result<BTreeMap<String, Arc<SegmentedBlobs>>> {
    spaces
        .keys()
        .map(|name| {
            Ok((
                name.clone(),
                Arc::new(SegmentedBlobs::create(
                    &space_root(gen_dir, name),
                    BLOBS_FILE,
                    DEFAULT_SEGMENT_BYTES,
                )?),
            ))
        })
        .collect()
}

fn open_space_blobs(
    gen_dir: &Path,
    spaces: &BTreeMap<String, NamedSpaceMeta>,
    lens: &HashMap<String, u64>,
) -> Result<BTreeMap<String, Arc<SegmentedBlobs>>> {
    spaces
        .keys()
        .map(|name| {
            Ok((
                name.clone(),
                Arc::new(SegmentedBlobs::open(
                    &space_root(gen_dir, name),
                    BLOBS_FILE,
                    DEFAULT_SEGMENT_BYTES,
                    lens.get(name).copied().unwrap_or(0),
                )?),
            ))
        })
        .collect()
}

fn space_order_from_config(spaces: &BTreeMap<String, VectorSpaceConfig>) -> BTreeMap<String, u16> {
    spaces
        .keys()
        .enumerate()
        .map(|(index, name)| (name.clone(), index as u16))
        .collect()
}

/// Build the authoritative per-space metadata recorded in `spaces.json`.
/// Per-space index/quantization override the collection tier, so a mixed
/// collection can keep sparse spaces on Flat while dense spaces own a graph.
fn build_space_meta(
    spaces: &BTreeMap<String, VectorSpaceConfig>,
    collection_index: &crate::types::IndexConfig,
) -> BTreeMap<String, SpaceMeta> {
    spaces
        .iter()
        .map(|(name, config)| {
            let dense = config.kind() == VectorKind::Dense;
            (
                name.clone(),
                SpaceMeta {
                    kind: config.kind(),
                    distance: config.distance(),
                    dim: config.vector_size(),
                    multi_config: config.multi_config(),
                    index: if dense {
                        config.index().unwrap_or(collection_index).clone()
                    } else {
                        crate::types::IndexConfig::Flat
                    },
                    quantization: if dense {
                        config.quantization().cloned()
                    } else {
                        None
                    },
                    dtype: config.dtype(),
                    dtype_params: DtypeParams::default(),
                    modifier: config.modifier().unwrap_or_default(),
                    sparse_datatype: config.sparse_datatype().unwrap_or_default(),
                    segment_slots: DEFAULT_SEGMENT_SLOTS,
                },
            )
        })
        .collect()
}

/// Derive the per-space element dtype and affine params from the declared
/// space configs. Sparse/multi spaces always report F32.
fn build_dtype_map(
    spaces: &BTreeMap<String, VectorSpaceConfig>,
) -> BTreeMap<String, (crate::types::VectorDataType, DtypeParams)> {
    spaces
        .iter()
        .map(|(name, config)| (name.clone(), (config.dtype(), DtypeParams::default())))
        .collect()
}

/// Build the ANN index map for dense spaces whose own config declares HNSW.
fn build_ann_map(
    gen_dir: &Path,
    spaces: &BTreeMap<String, NamedSpaceMeta>,
) -> Result<BTreeMap<String, Arc<crate::storage::space_ann::SpaceAnn>>> {
    let mut map = BTreeMap::new();
    for (name, meta) in spaces {
        if meta.kind != VectorKind::Dense {
            continue;
        }
        let Some(config) = crate::storage::space_ann::SpaceAnn::hnsw_config(&meta.index) else {
            continue;
        };
        map.insert(
            name.clone(),
            Arc::new(crate::storage::space_ann::SpaceAnn::create(
                gen_dir,
                name,
                meta.vector_size,
                meta.distance,
                config.clone(),
            )?),
        );
    }
    Ok(map)
}

/// Build the ANN index map on open, loading persisted graphs. Any bad graph
/// degrades to exact scan (handled inside `SpaceAnn::open`).
fn build_ann_map_open(
    gen_dir: &Path,
    spaces: &BTreeMap<String, NamedSpaceMeta>,
    slot_capacity: u64,
) -> Result<BTreeMap<String, Arc<crate::storage::space_ann::SpaceAnn>>> {
    let mut map = BTreeMap::new();
    for (name, meta) in spaces {
        if meta.kind != VectorKind::Dense {
            continue;
        }
        let Some(config) = crate::storage::space_ann::SpaceAnn::hnsw_config(&meta.index) else {
            continue;
        };
        map.insert(
            name.clone(),
            Arc::new(crate::storage::space_ann::SpaceAnn::open(
                gen_dir,
                name,
                meta.vector_size,
                meta.distance,
                config.clone(),
                slot_capacity,
            )?),
        );
    }
    Ok(map)
}

/// Open one postings store per sparse space, under `spaces/<space>/postings/`.
fn open_postings(
    dir: &Path,
    spaces: &BTreeMap<String, NamedSpaceMeta>,
    snapshot_lsn: Option<u64>,
) -> Result<HashMap<String, Arc<Postings>>> {
    let mut postings = HashMap::new();
    for (name, meta) in spaces {
        if meta.kind != VectorKind::Sparse {
            continue;
        }
        let space_dir = dir.join("spaces").join(name).join(POSTINGS_DIR);
        postings.insert(
            name.clone(),
            Arc::new(Postings::open_with_datatype(
                &space_dir,
                snapshot_lsn,
                meta.sparse_datatype,
            )?),
        );
    }
    Ok(postings)
}
