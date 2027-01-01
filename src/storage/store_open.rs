use std::collections::HashSet;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use arc_swap::ArcSwap;
use parking_lot::{Mutex, RwLock};

use super::filter_bitmap::FilterBitmap;
use super::generation::Generation;
use super::keys::Keys;
use super::meta::Meta;
use super::payload_index::PayloadIndexManager;
use super::quant::QuantStore;
use super::queue::CommitQueue;
use super::tombstones::TombstoneBits;
use super::vectors::Vectors;
use super::{CollectionStore, DataFiles, StoreInner, WalAckPins};
use super::{Wal, WalRecord};

use crate::error::{Result, VectorSearchError};
use crate::metrics::Metrics;
use crate::types::{
    CollectionConfig, DistanceMetric, IndexConfig, PointId, StorageConfig, VectorPoint,
};

use super::*;

impl CollectionStore {
    /// Create a new collection directory and open it.
    pub fn create(
        dir: impl AsRef<Path>,
        collection: &str,
        config: &CollectionConfig,
    ) -> Result<Arc<Self>> {
        let slots = meta::default_segment_slots(config.vector_size);
        Self::create_with_segment_slots(dir, collection, config, slots)
    }

    /// Like [`CollectionStore::create`] but with an explicit segment slot count.
    #[doc(hidden)]
    pub fn create_with_segment_slots(
        dir: impl AsRef<Path>,
        collection: &str,
        config: &CollectionConfig,
        segment_slots: u32,
    ) -> Result<Arc<Self>> {
        Self::create_with_storage_and_slots(
            dir,
            collection,
            config,
            segment_slots,
            &StorageConfig::default(),
        )
    }

    /// Create a collection with explicit engine-level storage tuning.
    ///
    /// The tuning only affects this process: collection directories stay
    /// self-describing because the payload store records its own geometry in
    /// `payloads_store/config.json`.
    pub fn create_with_storage(
        dir: impl AsRef<Path>,
        collection: &str,
        config: &CollectionConfig,
        storage: &StorageConfig,
    ) -> Result<Arc<Self>> {
        let slots = meta::default_segment_slots(config.vector_size);
        Self::create_with_storage_and_slots(dir, collection, config, slots, storage)
    }

    /// Like [`CollectionStore::create_with_storage`] with an explicit segment
    /// slot count.
    #[doc(hidden)]
    pub fn create_with_storage_and_slots(
        dir: impl AsRef<Path>,
        collection: &str,
        config: &CollectionConfig,
        segment_slots: u32,
        storage: &StorageConfig,
    ) -> Result<Arc<Self>> {
        storage.validate()?;
        validate_collection_name(collection)?;
        if config.vector_size == 0 {
            return Err(VectorSearchError::InvalidVectorDimension {
                expected: 1,
                actual: config.vector_size,
            });
        }
        if !matches!(
            config.distance,
            DistanceMetric::Cosine
                | DistanceMetric::Euclid
                | DistanceMetric::Dot
                | DistanceMetric::Manhattan
        ) {
            return Err(VectorSearchError::UnsupportedMetric(config.distance));
        }
        match &config.index {
            IndexConfig::Hnsw(hnsw) => hnsw.validate()?,
            IndexConfig::Ivf(Some(ivf)) => ivf.validate()?,
            IndexConfig::Ivf(None) | IndexConfig::Flat => {}
        }
        if let Some(qc) = &config.quantization_config {
            qc.validate(config.vector_size)?;
        }
        // Single-space convenience fields win over the map, matching the
        // engine path: callers may tune dimension or distance without
        // restating the default space.
        let mut effective = config.clone();
        effective.normalize();
        effective.validate_kind()?;
        effective.validate_quota()?;
        if effective.max_points == Some(0) {
            return Err(VectorSearchError::InvalidConfig(
                "max_points must be >= 1 when set".to_string(),
            ));
        }

        let dir = dir.as_ref();
        if dir.exists() {
            return Err(VectorSearchError::CollectionAlreadyExists(
                collection.to_string(),
            ));
        }
        std::fs::create_dir_all(dir)?;
        let dir_lock = CollectionLock::acquire(dir)?;

        let mut meta = Meta::new_with_segment_slots(
            collection,
            effective.vector_size,
            effective.distance,
            segment_slots,
        );
        // The tier enum makes cross-tier residue unrepresentable.
        meta.index = effective.index.clone();
        // Persist quantization config alongside other tier settings.
        meta.quantization_config = effective.quantization_config.clone();
        // Persist the admission cap so it survives reopen.
        meta.max_points = effective.max_points;
        meta.soft_bytes = effective.soft_bytes;
        meta.max_bytes = effective.max_bytes;
        // The single dense space carries no separate manifest; its memory
        // request rides here so reopen can prime the vector columns.
        meta.vector_memory = effective.default_space().and_then(|space| space.memory());
        // The generation manifest is published last, so an interrupted create
        // leaves no partially described serving generation behind.
        let generation = Generation::create(dir)?;
        let data_dir = generation.path();
        meta.save(&data_dir)?;
        super::segments::write(&data_dir, generation.id(), meta.segment_slots, 0)?;

        let dtype = effective
            .default_space()
            .map_or(crate::types::VectorDataType::F32, |space| space.dtype());
        let dtype_meta = super::vectors::VectorDtypeMeta {
            dtype,
            scale: 1.0,
            zero_point: 0.0,
        };
        let vectors = Vectors::create_with_dtype(
            &data_dir,
            effective.vector_size,
            meta.segment_slots,
            dtype_meta,
        )?;
        let keys = Keys::create(&data_dir, meta.slot_capacity, meta.segment_slots)?;
        // Create quantized storage if requested. Scalar/Binary are ready immediately;
        // Product needs a codebook build before it becomes usable.
        let quant = if let Some(qc) = &effective.quantization_config {
            Some(QuantStore::create(
                &data_dir,
                effective.vector_size,
                effective.distance,
                qc,
                meta.segment_slots,
                meta.slot_capacity,
            )?)
        } else {
            None
        };

        let initial_tombstones = TombstoneBits::new(meta.slot_capacity as usize);
        // A fresh collection owns a valid, all-zero table so `open` never has
        // to guess whether a missing file means "nothing deleted".
        initial_tombstones.save_segments(&data_dir, meta.segment_slots, meta.slot_capacity)?;
        let slot_capacity = meta.slot_capacity;
        let wal = Wal::open_or_create(&dir.join("wal"), storage.wal_segment_bytes)?;
        wal.bind_generation(generation.id());
        // New collections always use the Gridstore-style PayloadStore.
        let payload_store = SegmentPayloadStore::create(
            &data_dir,
            meta.segment_slots,
            storage.payload_store_config(),
        )?;
        let files = ArcSwap::from(Arc::new(DataFiles {
            dir: data_dir,
            vectors,
            keys,
            tombstones: ArcSwap::from(Arc::new(initial_tombstones)),
            payload_store: ArcSwap::from(Arc::new(Some(payload_store))),
            quant: parking_lot::RwLock::new(quant),
            hnsw_segments: ArcSwap::from(Arc::new(Vec::new())),
            ivf_segments: ArcSwap::from(Arc::new(Vec::new())),
            segments: ArcSwap::from(Arc::new(super::segments::SegmentSet::new(
                0,
                meta.segment_slots,
            ))),
        }));
        let store = Arc::new_cyclic(|weak| Self {
            dir: dir.to_path_buf(),
            _dir_lock: dir_lock,
            generation_poisoned: AtomicBool::new(false),
            generation: RwLock::new(generation),
            files,
            storage: storage.clone(),
            memory_account: RwLock::new(
                storage.memory_budget_bytes.map(|budget| {
                    Arc::new(crate::engine::memory::MemoryAccount::new(Some(budget)))
                }),
            ),
            self_weak: weak.clone(),
            inner: RwLock::new(StoreInner {
                meta,
                reverse: IdMap::with_capacity(slot_capacity as usize),
                reserved: IdMap::default(),
                cold: Vec::new(),
                versions: IdMap::default(),
                next_lsn: 1,
                ivf_config: match &config.index {
                    IndexConfig::Ivf(opt) => opt.clone(),
                    _ => None,
                },
                last_drift_ratio: None,
                filter_bitmap: FilterBitmap::with_capacity(slot_capacity as usize),
                payload_indexes: PayloadIndexManager::new(),
                segment_applied: Vec::new(),
                segment_persisted: Vec::new(),
                free_cursor: 0,
                replaying: false,
                inflight_fresh: 0,
                inflight_payload_bytes: 0,
            }),
            wal,
            wal_pins: WalAckPins::new(),
            queue: Arc::new(CommitQueue::new()),
            pending: Mutex::new(Vec::new()),
            build_mutex: Mutex::new(()),
            compact_mutex: Mutex::new(()),
            building: AtomicBool::new(false),
            bulk_loading: AtomicBool::new(false),
            needs_rebuild: AtomicBool::new(false),
            mutations: AtomicU64::new(0),
            hnsw_tombstones_pending: AtomicU64::new(0),
            #[cfg(test)]
            segment_flushes: AtomicU64::new(0),
            maintenance_error: Mutex::new(None),
            maintenance_error_count: AtomicU64::new(0),
            last_maintenance_error_unix_ms: AtomicU64::new(0),
            txns_since_last_save: AtomicU64::new(0),
            last_gate_wait_us: AtomicU64::new(0),
            build_inserted: AtomicU64::new(0),
            build_points_total: AtomicU64::new(0),
            metrics: Arc::new(Metrics::default()),
        });
        store.register_standalone_account();
        Ok(store)
    }

    /// Open an existing collection directory, rebuilding the id->slot map and
    /// replaying the WAL (idempotent).
    pub fn open(dir: impl AsRef<Path>) -> Result<Arc<Self>> {
        Self::open_with_storage(dir, &StorageConfig::default())
    }

    /// Open an existing collection with explicit engine-level storage tuning.
    pub fn open_with_storage(dir: impl AsRef<Path>, storage: &StorageConfig) -> Result<Arc<Self>> {
        Self::open_with_warm(dir, storage, true)
    }

    /// Internal open with explicit control over page-cache warming. The engine
    /// defers warming until after all collections are loaded and the shared
    /// memory account is populated, so cross-collection budget limits apply.
    pub(crate) fn open_with_warm(
        dir: impl AsRef<Path>,
        storage: &StorageConfig,
        warm_on_open: bool,
    ) -> Result<Arc<Self>> {
        storage.validate()?;
        let dir = dir.as_ref();
        let dir_lock = CollectionLock::acquire(dir)?;
        let generation = Generation::open(dir)?;
        let data_dir = generation.path();
        let path = data_dir.join("meta.bin");
        if !path.exists() {
            return Err(VectorSearchError::CollectionIncomplete {
                dir: data_dir.clone(),
                file: "meta.bin".to_string(),
            });
        }
        let mut meta = Meta::load(&data_dir)?;
        // `meta.bin` is written before the generation manifest. If a crash
        // separates them, the manifest is the authority: reapplying the tail
        // is idempotent, while skipping it would lose committed writes.
        meta.last_applied_txn = meta.last_applied_txn.min(generation.lsn());
        let files = Arc::new(DataFiles::open(
            &data_dir,
            &meta,
            storage,
            generation.lsn(),
            generation.id(),
        )?);

        let mut reverse = IdMap::with_capacity(meta.slot_capacity as usize);
        let mut versions: IdMap<u64> = IdMap::default();
        let mut filter_bitmap = FilterBitmap::with_capacity(meta.slot_capacity as usize);
        let mut payload_indexes = PayloadIndexManager::new();
        let definitions = PayloadIndexManager::load_defs(&data_dir);
        let declare_all = |manager: &mut PayloadIndexManager| {
            for def in &definitions {
                let _ = manager.declare(&def.field, def.schema, meta.slot_capacity as usize);
            }
        };
        declare_all(&mut payload_indexes);
        // A published posting file is acceleration only. It must describe the
        // exact generation view; otherwise the payload store and WAL replay
        // rebuild the masks from scratch.
        let restored = PayloadIndexManager::load(&data_dir, generation.id(), generation.lsn())
            .is_some_and(|data| payload_indexes.restore(data, generation.id(), generation.lsn()));
        if !restored && !definitions.is_empty() {
            payload_indexes = PayloadIndexManager::new();
            declare_all(&mut payload_indexes);
        }
        // Per-segment id trackers are the authoritative id directory of a
        // published generation; the old whole-generation `dense_snapshot.bin`
        // is gone. A tracker records id -> offset plus point/delete water marks,
        // so a payload written after the checkpoint (which only touches the
        // live payload store) still leaves the directory intact, and WAL replay
        // from the generation lsn re-applies that write. `None` is returned only
        // for a generation that has never checkpointed; those slots are rebuilt
        // from keys.bin + a full WAL replay below.
        let restored = super::segments::read_id_trackers(
            &data_dir,
            generation.id(),
            meta.segment_slots,
            meta.slot_capacity,
        )?;
        // A generation that has committed a checkpoint (lsn > 0) must carry
        // an id directory. Missing trackers here mean a committed generation
        // lost its directory, which cannot be silently rebuilt from WAL alone.
        if restored.is_none() && generation.lsn() > 0 {
            return Err(VectorSearchError::CorruptData(format!(
                "generation {} at lsn {} has no segment id trackers",
                generation.id(),
                generation.lsn()
            )));
        }
        {
            let ps_guard = files.payload_store.load();
            let payload_store = ps_guard
                .as_ref()
                .as_ref()
                .expect("payload store is present");
            if let Some((tracked_reverse, tracked_versions)) = restored {
                reverse = tracked_reverse;
                versions = tracked_versions;
                for (_id, slot) in reverse.iter() {
                    if let Ok(Some(p)) = payload_store.get(slot) {
                        filter_bitmap.register_slot(slot, Some(&p));
                        payload_indexes.register_slot(slot, Some(&p));
                    }
                }
                meta.last_applied_txn = meta.last_applied_txn.max(generation.lsn());
            } else {
                let keys_view = files.keys.snapshot();
                let tombstone_view = files.tombstones.load();
                for slot in 0..meta.next_slot as usize {
                    if let Some(key) = Keys::read_key(&keys_view, slot)? {
                        // Tombstoned slots keep their key in `keys.bin` until
                        // compaction reclaims them, but they must not re-enter the
                        // live id map: a later upsert of the same id has to take a
                        // fresh slot instead of silently writing into a slot that
                        // stays invisible.
                        if tombstone_view.bit(slot) {
                            continue;
                        }
                        let id = PointId::from(key);
                        reverse.insert(&id, slot as u32);
                        versions.insert_value(&id, meta.last_applied_txn);
                        if let Ok(Some(p)) = payload_store.get(slot as u32) {
                            filter_bitmap.register_slot(slot as u32, Some(&p));
                            payload_indexes.register_slot(slot as u32, Some(&p));
                        }
                    }
                }
            }
        }

        let wal = Wal::open_or_create(&dir.join("wal"), storage.wal_segment_bytes)?;
        wal.bind_generation(generation.id());
        let generation_id = generation.id();

        let store = Arc::new_cyclic(|weak| Self {
            dir: dir.to_path_buf(),
            _dir_lock: dir_lock,
            generation_poisoned: AtomicBool::new(false),
            generation: RwLock::new(generation),
            files: ArcSwap::from(files),
            storage: storage.clone(),
            memory_account: RwLock::new(
                storage.memory_budget_bytes.map(|budget| {
                    Arc::new(crate::engine::memory::MemoryAccount::new(Some(budget)))
                }),
            ),
            self_weak: weak.clone(),
            inner: RwLock::new(StoreInner {
                ivf_config: match &meta.index {
                    IndexConfig::Ivf(opt) => opt.clone(),
                    _ => None,
                },
                meta,
                reverse,
                reserved: IdMap::default(),
                cold: Vec::new(),
                versions,
                next_lsn: 1,
                last_drift_ratio: None,
                filter_bitmap,
                payload_indexes,
                segment_applied: Vec::new(),
                segment_persisted: Vec::new(),
                free_cursor: 0,
                replaying: false,
                inflight_fresh: 0,
                inflight_payload_bytes: 0,
            }),
            wal,
            wal_pins: WalAckPins::new(),
            queue: Arc::new(CommitQueue::new()),
            pending: Mutex::new(Vec::new()),
            build_mutex: Mutex::new(()),
            compact_mutex: Mutex::new(()),
            building: AtomicBool::new(false),
            bulk_loading: AtomicBool::new(false),
            needs_rebuild: AtomicBool::new(false),
            mutations: AtomicU64::new(0),
            hnsw_tombstones_pending: AtomicU64::new(0),
            #[cfg(test)]
            segment_flushes: AtomicU64::new(0),
            maintenance_error: Mutex::new(None),
            maintenance_error_count: AtomicU64::new(0),
            last_maintenance_error_unix_ms: AtomicU64::new(0),
            txns_since_last_save: AtomicU64::new(0),
            last_gate_wait_us: AtomicU64::new(0),
            build_inserted: AtomicU64::new(0),
            build_points_total: AtomicU64::new(0),
            metrics: Arc::new(Metrics::default()),
        });
        // Build frozen id views before WAL replay: replay resolves known
        // ids through the same combined lookup as live traffic, and the
        // filter/index registration must cover frozen live slots too.
        {
            let mut inner = store.inner.write();
            inner.refresh_cold_views(&data_dir, generation_id)?;
            let live = inner.cold_live_slots();
            let files = store.data_arc();
            let ps_guard = files.payload_store.load();
            let payload_store = ps_guard
                .as_ref()
                .as_ref()
                .expect("payload store is present");
            for slot in live {
                if let Ok(Some(p)) = payload_store.get(slot) {
                    inner.filter_bitmap.register_slot(slot, Some(&p));
                    inner.payload_indexes.register_slot(slot, Some(&p));
                }
            }
        }
        store.replay_wal()?;
        store.load_index()?;
        store.register_standalone_account();
        if warm_on_open {
            store.prefetch_if_cached(None);
        }
        Ok(store)
    }

    /// Replay the WAL into memory. Idempotent: upserts overwrite by point id,
    /// deletes of missing points are no-ops, `Compact` only advances the
    /// water mark. Counts are reconciled against the actual slot state, which
    /// covers the crash window where the WAL was fsync'ed but `meta.bin` was
    /// not yet written.
    pub(super) fn replay_wal(&self) -> Result<()> {
        // The WAL watermark alone is not an authority: only the published
        // generation says which operations are already in its data files.
        // Checkpoints write the generation manifest before the WAL watermark,
        // so a larger watermark means a manifest from another generation.
        let generation_lsn = self.generation.read().lsn();
        let ack = self.wal.acked_lsn();
        if ack > generation_lsn {
            return Err(VectorSearchError::CorruptData(format!(
                "WAL ack {ack} is newer than generation lsn {generation_lsn}"
            )));
        }
        let floor = generation_lsn.max(ack);
        let (txns, last) = self.wal.read_all_from(floor)?;
        let mut inner = self.inner.write();
        inner.replaying = true;
        // Every tombstone write during replay replaces the table copy-on-write,
        // so pointer identity of the published table is an exact "untouched"
        // test with the cost of two refcount bumps. Comparing `count_ones()`
        // instead would also work today — replay re-applies every delete from
        // the generation floor, so a moved bit is corrected by the next open —
        // but it quietly depends on that invariant holding, while the identity
        // check asks the question that actually matters.
        let durable_tombstones = self.data_arc().tombstones.load_full();
        for txn in &txns {
            if let Err(err) = self.apply_records_locked(&mut inner, txn.txn_id, &txn.ops, None) {
                inner.replaying = false;
                return Err(err);
            }
        }
        inner.replaying = false;
        // Even an empty WAL carries information: the floor tells us how far
        // the data files have been checkpointed. Starting new lsns at 1 after
        // that point would collide with records that were truncated.
        let water_changed = inner.meta.last_applied_txn != last;
        inner.meta.last_applied_txn = inner.meta.last_applied_txn.max(last);
        inner.next_lsn = inner.meta.last_applied_txn + 1;
        // Files contain everything up to the generation floor; replayed tail
        // marks its segments applied, persisted stays at the floor until the
        // next checkpoint advances it.
        {
            let segment_slots = inner.meta.segment_slots;
            let next_slot = inner.meta.next_slot;
            let count = if segment_slots == 0 || next_slot == 0 {
                0
            } else {
                next_slot.div_ceil(segment_slots as u64) as usize
            };
            inner.ensure_segment_len(count);
            // Everything up to the generation floor is in the files, so every
            // segment starts applied there. Without this a checkpoint right
            // after open would see a frontier of 0 and publish a tracker that
            // declares the whole collection unknown.
            for cell in inner.segment_applied.iter_mut() {
                *cell = (*cell).max(floor);
            }
            // Prefer per-segment marks published by the last checkpoint;
            // fall back to the generation floor when the manifest carries
            // no current accounting. Entries are keyed by segment start: a
            // sparse generation has no entry for its holes, which stay
            // `u64::MAX` durable so the ACK frontier ignores them.
            let persisted = super::segments::read_entries(
                &self.data_dir(),
                self.generation.read().id(),
                segment_slots,
                next_slot,
            );
            if persisted.len() == count && count > 0 {
                for (cell, entry) in inner.segment_persisted.iter_mut().zip(persisted.iter()) {
                    *cell = entry.persisted_lsn;
                }
            } else {
                for cell in inner.segment_persisted.iter_mut() {
                    *cell = (*cell).max(floor);
                }
                for entry in &persisted {
                    let index = entry.start as usize / segment_slots as usize;
                    if let Some(cell) = inner.segment_persisted.get_mut(index) {
                        *cell = entry.persisted_lsn;
                    }
                }
            }
            let starts = self.data_arc().vectors.starts();
            for index in 0..count {
                let start = index as u32 * segment_slots;
                if starts.binary_search(&start).is_err() {
                    inner.segment_applied[index] = 0;
                    inner.segment_persisted[index] = u64::MAX;
                }
            }
        }
        let live = inner.live_id_count();
        let tombstone_table = self.data_arc().tombstones.load_full();
        let tomb = tombstone_table.count_ones();
        // `meta.bin` is the count `open` checks `tombstones.bin` against, so
        // the bitmap has to reach disk before the count does. Deferring that
        // write to the next checkpoint is not an option: replay puts every
        // segment at its persisted frontier, so `flush_segment` returns early
        // for all of them and would never publish these bits. A process that
        // exited in between used to leave "meta records N deletes, the bitmap
        // records none" behind, and the *following* open rejected the
        // collection as corrupt (data loss from the caller's point of view).
        let tombstones_stale = !Arc::ptr_eq(&durable_tombstones, &tombstone_table);
        let changed = water_changed || inner.meta.live_count != live || tombstones_stale;
        if tombstones_stale {
            // Only a segment holding allocated slots can own a bit; rewriting
            // the full capacity would create empty segment directories that
            // every later reader and compaction pass has to skip.
            let segment_slots = inner.meta.segment_slots;
            let slot_capacity = inner.meta.slot_capacity;
            let dir = self.data_dir();
            // Existing segments only: a sparse generation has no directory for
            // its holes and replay must not create one.
            if segment_slots > 0 {
                for start in self.data_arc().vectors.starts() {
                    if u64::from(start) >= inner.meta.next_slot
                        || u64::from(start) >= slot_capacity
                    {
                        continue;
                    }
                    tombstone_table.save_segment(&dir, start, segment_slots, slot_capacity)?;
                }
            }
        }
        inner.meta.live_count = live;
        inner.meta.tombstone_count = tomb;
        if changed {
            inner.meta.save(&self.data_dir())?;
        }
        Ok(())
    }
}

pub(super) fn validate_point(meta: &Meta, point: &VectorPoint) -> Result<()> {
    if point.vector().len() != meta.vector_size {
        return Err(VectorSearchError::InvalidVectorDimension {
            expected: meta.vector_size,
            actual: point.vector().len(),
        });
    }
    for (i, v) in point.vector().iter().enumerate() {
        if !v.is_finite() {
            return Err(VectorSearchError::NonFiniteElement(i));
        }
    }
    Ok(())
}

/// Reject, before the log append, upserts that would grow the live set past
/// the collection's optional [`max_points`](crate::types::CollectionConfig::max_points)
/// cap.
///
/// Admission has to close before the queue takes the transaction: the log is
/// authoritative, so a record that is guaranteed to fail while being applied
/// would sit in the WAL forever and make every later `open` fail. Ids already
/// present keep their slot, an id reserved by an in-flight transaction keeps
/// the slot that reservation took, and a batch listing the same new id twice
/// must only be counted once.
pub(super) fn validate_admission_locked(inner: &StoreInner, ops: &[WalRecord]) -> Result<()> {
    let Some(cap) = inner.meta.max_points else {
        return Ok(());
    };
    let mut new_ids: HashSet<&str> = HashSet::new();
    for op in ops {
        let WalRecord::Upsert { point } = op else {
            continue;
        };
        let id = PointId::from(point.id.as_str());
        if inner.contains_id(&id) || inner.reserved.contains_id(&id) {
            continue;
        }
        if !new_ids.insert(point.id.as_str()) {
            continue;
        }
        // Live points, not the slot frontier: an overwrite tombstones the old
        // slot instead of growing the live set, so `next_slot` outruns the
        // admitted count by design.
        let needed = inner.meta.live_count + inner.reserved.len() as u64 + new_ids.len() as u64;
        if needed > cap {
            return Err(VectorSearchError::CapacityExceeded {
                collection: inner.meta.collection.clone(),
                max_points: cap,
                requested: needed,
            });
        }
    }
    Ok(())
}

/// Number of upserted and deleted points in a WAL operation batch.
pub(super) fn count_ops(ops: &[WalRecord]) -> (u64, u64) {
    let mut upserts = 0u64;
    let mut deletes = 0u64;
    for op in ops {
        match op {
            WalRecord::Upsert { .. } => upserts += 1,
            WalRecord::Delete { .. } => deletes += 1,
            WalRecord::DeleteBatch { point_ids } => deletes += point_ids.len() as u64,
            WalRecord::Compact
            | WalRecord::Quantize
            | WalRecord::UpsertVectors { .. }
            | WalRecord::PatchNamedVectors { .. }
            | WalRecord::SetPayload { .. }
            | WalRecord::DeletePayloadKeys { .. }
            | WalRecord::SetPayloadField { .. } => {}
        }
    }
    (upserts, deletes)
}

pub(crate) fn validate_collection_name(name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(VectorSearchError::InvalidCollectionName(name.to_string()));
    }
    if name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
    {
        return Err(VectorSearchError::InvalidCollectionName(name.to_string()));
    }
    Ok(())
}
