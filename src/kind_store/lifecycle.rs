use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64};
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
use crate::types::{Payload, PointId, VectorData};

use super::{Inner, KindMeta, KindPoint, KindSnapshot, KindSnapshotPoint, KindStore};

/// File holding the append-only point vectors inside each segment directory.
const BLOBS_FILE: &str = "points.bin";
/// File holding the append-only JSON payloads inside each segment directory.
const PAYLOADS_FILE: &str = "payloads.bin";
/// Directory holding the persisted sparse postings (space-scoped).
const POSTINGS_DIR: &str = "postings";
/// Space name used by single-space kind collections.
const KIND_SPACE: &str = "";

/// State staged for a compacted generation, kept out of the serving store
/// until the manifest is published.
struct StagedKindState {
    points: Vec<Option<KindPoint>>,
    reverse: IdMap,
    norms: HashMap<u32, f32>,
    blobs_len: u64,
    arena_slots: u64,
    payloads_len: u64,
}

impl KindStore {
    /// Create a new kind collection directory (`kind.bin` marker + WAL).
    pub fn create(
        dir: &Path,
        name: &str,
        config: &crate::types::CollectionConfig,
        storage: &crate::types::StorageConfig,
    ) -> Result<Arc<Self>> {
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
        Ok(Arc::new(Self {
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
            max_points: meta.max_points,
            soft_bytes: meta.soft_bytes,
            max_bytes: meta.max_bytes,
            inner: Mutex::new(Inner::default()),
            wal,
            storage: storage.clone(),
            gate: Mutex::new(()),
            checkpoint_gate_wait_us: AtomicU64::new(0),
            maintenance_error: Mutex::new(None),
            metrics: Metrics::default(),
            generation: parking_lot::RwLock::new(generation),
            blobs: arc_swap::ArcSwap::from(Arc::new(blobs)),
            payloads: arc_swap::ArcSwap::from(Arc::new(payloads)),
            postings: arc_swap::ArcSwap::from(Arc::new(postings)),
            multi: arc_swap::ArcSwap::from_pointee(multi),
        }))
    }

    /// Open an existing kind collection: map the vector file, load the posting
    /// dictionary, then replay whatever the snapshot does not cover.
    pub fn open(dir: &Path, storage: &crate::types::StorageConfig) -> Result<Arc<Self>> {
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
            max_points: manifest.max_points,
            soft_bytes: manifest.soft_bytes,
            max_bytes: manifest.max_bytes,
            inner: Mutex::new(Inner::default()),
            wal,
            storage: storage.clone(),
            gate: Mutex::new(()),
            checkpoint_gate_wait_us: AtomicU64::new(0),
            maintenance_error: Mutex::new(None),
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
        Ok(store)
    }

    /// Declare persisted field-index definitions and rebuild their contents
    /// from every live point's payload. Called on open and after compaction.
    pub(crate) fn rebuild_payload_indexes(&self) {
        let mut inner = self.inner.lock();
        self.rebuild_payload_indexes_in(&mut inner);
    }

    /// Rebuild field-index contents from `inner`'s live payloads with the
    /// caller holding the inner lock (open and compaction paths).
    fn rebuild_payload_indexes_in(&self, inner: &mut Inner) {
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

    fn restore_snapshot(&self, snapshot: KindSnapshot, rebuild_postings: bool) -> Result<()> {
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
            inner.points[point.slot as usize] = Some(KindPoint {
                id: PointId::from(point.id),
                blob: point.blob,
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
    /// The gate blocks writers for the whole snapshot-and-truncate window: a
    /// commit appended between the two would otherwise exist only in the
    /// segments that are about to be unlinked.
    ///
    /// Order is data first, metadata last: `points.bin` and the posting
    /// manifest become durable before the snapshot that references them, and
    /// the WAL is cut back only once the snapshot is published. A crash in the
    /// middle costs the posting index (its manifest lsn no longer matches the
    /// snapshot, so it is rebuilt) but never a committed point.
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

    /// Reclaim tombstoned slots by building and publishing a complete new
    /// generation. Nothing in the serving generation is overwritten, so a
    /// failure leaves both the files and the WAL exactly as they were.
    /// The rewrite covers the whole generation: while payloads are updated
    /// in place per slot, no segment-level reuse may spare untouched
    /// segments.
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

        // Open the staged files before publication: a failure here must not
        // leave a manifest pointing at a generation the process cannot serve.
        let staged_seg_root = spaces_meta::segment_dir(&staged.path(), KIND_SPACE, 0)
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
        self.rebuild_payload_indexes_in(&mut inner);
        inner
            .payload_indexes
            .save(&data_dir, next_generation_id, lsn)?;

        // The published generation owns its snapshot; replay from its lsn even
        // if the checkpoint crash window leaves old WAL segments behind.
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
    ) -> Result<StagedKindState> {
        let dir = staged.path();
        let staging_seg_root = spaces_meta::segment_dir(&dir, KIND_SPACE, 0)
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
                    if let Some(view) = new_reader.view(blob) {
                        if let crate::types::VectorView::Sparse { indices, values } = view {
                            postings.index(slot, indices, values)?;
                        }
                    }
                }
                reverse.insert(&point.id, slot);
                points.push(Some(KindPoint {
                    id: point.id.clone(),
                    blob,
                    payload_blob,
                    payload: point.payload.clone(),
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
                segment_slots: DEFAULT_SEGMENT_SLOTS,
            },
        );
        spaces_meta::write(
            &dir,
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

    /// Append JSON for every payload changed since the last checkpoint and
    /// publish its handle in the point directory. Unchanged payloads keep
    /// their existing handle, so repeated checkpoints do not grow the file.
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
                    let data = super::write::kind_data(vectors)?;
                    self.apply_upsert(&mut inner, id.clone(), data, payload.clone())?;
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
                WalRecord::Upsert { .. }
                | WalRecord::PatchNamedVectors { .. }
                | WalRecord::Quantize => {
                    return Err(VectorSearchError::CorruptData(format!(
                        "unexpected WAL record in kind collection {}",
                        self.dir.display()
                    )));
                }
            }
        }
        Ok(())
    }

    /// Apply an already-validated upsert as a pure state transition.
    ///
    /// Shape, kind, capacity and payload JSON were checked in
    /// `write::validate_records` before the record was appended to the WAL.
    /// Replay therefore never re-validates and cannot reject a persisted
    /// transaction; appending the blob is the only fallible step left.
    pub(super) fn apply_upsert(
        &self,
        inner: &mut Inner,
        id: String,
        data: VectorData,
        payload: Option<String>,
    ) -> Result<()> {
        let payload: Option<Payload> = payload
            .as_ref()
            .map(|p| serde_json::from_str(p))
            .transpose()?;
        // Sparse overwrites allocate a new slot and tombstone the old one:
        // postings are keyed by slot. Multi has no postings and its arena can
        // reuse capacity in place, so an existing id keeps its slot.
        let existing = inner.reverse.get_str(&id);
        let reuse_slot = self.multi().is_some() && existing.is_some();
        let slot = if reuse_slot {
            existing.expect("checked above")
        } else {
            if let Some(slot) = existing {
                inner.tombstone_slot(slot);
                self.unregister_slot_index(inner, slot);
            }
            inner.points.len() as u32
        };
        let params = crate::distance::dtype::QuantParams {
            scale: self.dtype_params.scale,
            zero_point: self.dtype_params.zero_point,
        };
        let blob = if let (Some(arena), VectorData::Multi(multi)) = (self.multi(), &data) {
            arena.put(slot, self.dim, &multi.flat)?
        } else {
            let (encoded, _) =
                crate::storage::point_blobs::encode_vector_typed(&data, self.dtype, params)?;
            self.blobs.load().append(&encoded)?
        };
        if let VectorData::Sparse { indices, values } = &data {
            inner.index_sparse(&self.postings.load(), slot, indices, values)?;
        }
        inner.reverse.insert_str(&id, slot);
        let point = KindPoint {
            id: PointId::from(id),
            blob,
            payload,
            payload_blob: None,
        };
        if reuse_slot {
            inner.points[slot as usize] = Some(point);
        } else {
            inner.points.push(Some(point));
            inner.live_count += 1;
        }
        self.sync_slot_index(inner, slot);
        Ok(())
    }

    pub(super) fn validate_data(&self, data: &VectorData) -> Result<()> {
        if data.kind() != self.kind {
            return Err(VectorSearchError::InvalidConfig(format!(
                "collection kind is {}, payload kind is {}",
                self.kind.as_name(),
                data.kind().as_name()
            )));
        }
        data.validate(self.dim, self.max_vectors_per_point.max(1))
    }

    /// Structural validation of a decoded view (snapshot restore). Everything
    /// that could make a query wrong — kind mismatch, ragged arrays, terms
    /// beyond the declared bound — is checked here; the array contents were
    /// validated when the point was written.
    fn check_view(&self, data: &crate::types::VectorView<'_>) -> Result<()> {
        use crate::types::VectorView;
        if data.kind() != self.kind {
            return Err(VectorSearchError::CorruptData(format!(
                "collection kind is {}, stored payload kind is {}",
                self.kind.as_name(),
                data.kind().as_name()
            )));
        }
        match data {
            VectorView::Dense(values) => {
                if values.len() != self.dim {
                    return Err(VectorSearchError::CorruptData(format!(
                        "stored dense vector has {} values, expected {}",
                        values.len(),
                        self.dim
                    )));
                }
            }
            VectorView::Sparse { indices, values } => {
                if indices.len() != values.len() {
                    return Err(VectorSearchError::CorruptData(
                        "stored sparse vector is ragged".to_string(),
                    ));
                }
                if let Some(&last) = indices.last() {
                    if last as usize >= self.dim {
                        return Err(VectorSearchError::CorruptData(format!(
                            "stored sparse term {last} exceeds the vocabulary bound {}",
                            self.dim
                        )));
                    }
                }
            }
            VectorView::Multi { flat, dim } => {
                if *dim != self.dim {
                    return Err(VectorSearchError::CorruptData(format!(
                        "stored multi dimension {dim} differs from the declared {}",
                        self.dim
                    )));
                }
                let count = flat.len() / (*dim).max(1);
                let cap = self.max_vectors_per_point.max(1);
                if count == 0 || count > cap {
                    return Err(VectorSearchError::CorruptData(format!(
                        "stored multi vector has {count} sub-vectors, limit {cap}"
                    )));
                }
            }
        }
        Ok(())
    }
}

fn arena_root(gen_dir: &Path) -> PathBuf {
    spaces_meta::segment_dir(gen_dir, KIND_SPACE, 0)
        .parent()
        .expect("segment dir has a parent")
        .join("arena")
}
