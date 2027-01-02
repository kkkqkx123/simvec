use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self};
use std::sync::Arc;
use std::thread::Builder as ThreadBuilder;
use std::time::Duration;

use parking_lot::{Mutex, RwLock};

use super::maintenance::{
    bulk_maintenance_loop, priority_maintenance_loop, shared_maintenance_loop, MaintenanceWorkerCtx,
};
use super::{LocalVectorEngine, MaintenanceJob, SpaceHandle};
use crate::error::{Result, VectorSearchError};
use crate::storage::{CollectionLock, CollectionStore, SnapshotInfo};
use crate::types::{
    CollectionConfig, CollectionInfo, CollectionStatus, HnswConfig, IndexConfig, StorageConfig,
};

impl LocalVectorEngine {
    /// Open (or create) the engine root directory, loading every existing
    /// collection.
    ///
    /// A collection that fails to open (corrupt `meta.bin`, checksum failure,
    /// incomplete directory) is renamed to `<name>.suspect-<unix_ts>` and
    /// skipped instead of failing the whole engine: one damaged collection must
    /// not take every other collection offline. Only a failure to enumerate
    /// the root directory itself is fatal.
    ///
    /// Rebuild scratch (`*.rebuild-*`), publish backups (`*.old-*`), and
    /// quarantined (`.suspect-*`) directories are never loaded: they are
    /// invisible to search and only touched by publish, reverse recovery,
    /// and startup reconciliation.
    pub fn open(root_dir: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_storage(root_dir, StorageConfig::default())
    }

    /// Open (or create) the engine root directory with explicit engine-level
    /// storage tuning. Every collection loaded from disk adopts `storage`.
    ///
    /// The root is held exclusively for the engine's lifetime: a second process
    /// opening the same directory fails instead of enumerating collections that
    /// the first process owns but has not flushed. Quarantining a live
    /// collection as `<name>.suspect-<ts>` is only ever a repair for a directory
    /// no other process is serving.
    pub fn open_with_storage(root_dir: impl AsRef<Path>, storage: StorageConfig) -> Result<Self> {
        storage.validate()?;
        let root_dir = root_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&root_dir)?;
        let root_lock = CollectionLock::acquire(&root_dir).map_err(|err| {
            VectorSearchError::Internal(format!(
                "engine root {} is already open by another process; one process per engine \
                 directory is supported, so stop the other process (or point it at a different \
                 root) before opening it here: {err}",
                root_dir.display()
            ))
        })?;

        tracing::info!(
            "vector distance kernel: {}",
            crate::distance::kernel::selected()
        );

        let mut stores: HashMap<String, SpaceHandle> = HashMap::new();
        for entry in std::fs::read_dir(&root_dir)? {
            let entry = entry?;
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            if !path.join("generation.bin").exists() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.contains(".rebuild-") || name.contains(".old-") || name.contains(".suspect-") {
                continue;
            }
            let opened = if path.join("kind.bin").exists() {
                crate::kind_store::KindStore::open_with_warm(&path, &storage, false)
                    .map(SpaceHandle::Kind)
            } else if path.join("named.bin").exists() {
                crate::named_store::NamedStore::open_with_warm(&path, &storage, false)
                    .map(SpaceHandle::Named)
            } else {
                CollectionStore::open_with_warm(&path, &storage, false).map(SpaceHandle::Dense)
            };
            match opened {
                Ok(store) => {
                    stores.insert(name, store);
                }
                Err(err) => {
                    let quarantined = quarantine(&path, &name);
                    tracing::error!(
                        collection = %name,
                        error = %err,
                        quarantined = ?quarantined,
                        "collection failed to open; quarantined and skipped"
                    );
                }
            }
        }

        Ok(Self::assemble(root_dir, stores, storage, Some(root_lock)))
    }

    pub(super) fn assemble(
        root_dir: PathBuf,
        stores: HashMap<String, SpaceHandle>,
        storage: StorageConfig,
        root_lock: Option<CollectionLock>,
    ) -> Self {
        let (priority_tx, priority_rx) = mpsc::channel::<MaintenanceJob>();
        let (bulk_tx, bulk_rx) = mpsc::channel::<MaintenanceJob>();
        let memory_account = Arc::new(super::memory::MemoryAccount::new(
            storage.memory_budget_bytes,
        ));
        for (name, handle) in stores.iter() {
            handle.bind_memory_account(Arc::clone(&memory_account));
            memory_account.register(name, handle.quota_used_bytes());
        }
        // Warming is now gated by the complete cross-collection account, so
        // one large cached collection cannot push the engine over budget just
        // by being opened first.
        for handle in stores.values() {
            handle.prefetch_if_cached(&memory_account);
        }
        let stores = Arc::new(RwLock::new(stores));
        let in_flight = Arc::new(Mutex::new(HashSet::new()));
        // Running-per-collection guard: the queue dedup set covers
        // queued-or-running per job key, this covers running per collection,
        // so pooled workers never maintain the same collection at once.
        let executing = Arc::new(Mutex::new(HashSet::new()));
        let tick = Duration::from_secs(storage.maintenance_tick_secs.max(1));
        // Both receivers are shareable so the pooled mode can serve one
        // queue from several threads; the serial default moves them into a
        // single worker instead.
        let priority_rx = Arc::new(Mutex::new(priority_rx));
        let bulk_rx = Arc::new(Mutex::new(bulk_rx));

        // Priority pool first: checkpoint/drain jobs bound log growth, so
        // they get their own threads. The bulk pool stays empty (jobs share
        // the priority pool through one worker) exactly when the config
        // asks for the historical serial behavior.
        let checkpoint_workers = storage.maintenance_checkpoint_workers.max(1);
        let build_workers = storage.maintenance_build_workers;
        let mut workers = Vec::new();
        if build_workers == 0 {
            let handle = ThreadBuilder::new()
                .name("vector-maintenance".to_string())
                .spawn({
                    let worker_stores = Arc::clone(&stores);
                    let worker_in_flight = Arc::clone(&in_flight);
                    let worker_executing = Arc::clone(&executing);
                    let worker_priority = priority_tx.clone();
                    let worker_bulk = bulk_tx.clone();
                    move || {
                        shared_maintenance_loop(
                            priority_rx,
                            bulk_rx,
                            MaintenanceWorkerCtx {
                                stores: worker_stores,
                                priority_tx: worker_priority,
                                bulk_tx: worker_bulk,
                                in_flight: worker_in_flight,
                                executing: worker_executing,
                                tick,
                            },
                        );
                    }
                })
                .expect("spawn vector-maintenance thread");
            workers.push(handle);
        } else {
            for id in 0..checkpoint_workers {
                let handle = ThreadBuilder::new()
                    .name(format!("vector-maintenance-priority-{id}"))
                    .spawn({
                        let worker_stores = Arc::clone(&stores);
                        let worker_in_flight = Arc::clone(&in_flight);
                        let worker_executing = Arc::clone(&executing);
                        let worker_priority = priority_tx.clone();
                        let worker_bulk = bulk_tx.clone();
                        let worker_rx = Arc::clone(&priority_rx);
                        // Only the first priority thread runs the idle-tick
                        // sweep; the rest only serve queued checkpoints.
                        let sweep = id == 0;
                        move || {
                            priority_maintenance_loop(
                                worker_rx,
                                MaintenanceWorkerCtx {
                                    stores: worker_stores,
                                    priority_tx: worker_priority,
                                    bulk_tx: worker_bulk,
                                    in_flight: worker_in_flight,
                                    executing: worker_executing,
                                    tick,
                                },
                                sweep,
                            );
                        }
                    })
                    .expect("spawn maintenance priority thread");
                workers.push(handle);
            }
            for id in 0..build_workers {
                let handle = ThreadBuilder::new()
                    .name(format!("vector-maintenance-bulk-{id}"))
                    .spawn({
                        let worker_stores = Arc::clone(&stores);
                        let worker_in_flight = Arc::clone(&in_flight);
                        let worker_executing = Arc::clone(&executing);
                        let worker_bulk = bulk_tx.clone();
                        let worker_rx = Arc::clone(&bulk_rx);
                        move || {
                            bulk_maintenance_loop(
                                worker_rx,
                                worker_stores,
                                worker_bulk,
                                worker_in_flight,
                                worker_executing,
                            );
                        }
                    })
                    .expect("spawn maintenance bulk thread");
                workers.push(handle);
            }
        }

        Self {
            root_dir,
            started_unix_ms: crate::metrics::unix_ms_now(),
            root_lock,
            stores,
            storage,
            memory_account,
            default_ivf: RwLock::new(None),
            default_hnsw: RwLock::new(None),
            default_quantization: RwLock::new(None),
            jobs_priority: Some(priority_tx),
            jobs_bulk: Some(bulk_tx),
            workers: Mutex::new(workers),
            in_flight,
        }
    }

    /// Root directory backing this engine.
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Engine name, the same string [`VectorEngine::name`] reports.
    ///
    /// The async trait is not reachable from every caller (the CLI links the
    /// synchronous surface only), so the identity of the engine is also
    /// available here and the trait implementation delegates to it.
    pub fn engine_name(&self) -> &'static str {
        "simvec"
    }

    /// Version of the linked `simvec` crate.
    pub fn engine_version(&self) -> &'static str {
        env!("CARGO_PKG_VERSION")
    }

    /// Vector kinds this engine serves.
    pub fn supported_kinds(&self) -> Vec<crate::types::VectorKind> {
        vec![
            crate::types::VectorKind::Dense,
            crate::types::VectorKind::Sparse,
            crate::types::VectorKind::Multi,
        ]
    }

    /// Whether a collection may declare more than one named vector space.
    pub fn supports_named_spaces(&self) -> bool {
        true
    }

    /// Health snapshot without going through the async trait.
    ///
    /// A local engine reports unhealthy when any loaded collection is
    /// poisoned (a failed generation publish left the store read-only until
    /// reopen) or when the root filesystem crossed the hard disk watermark
    /// (ENOSPC imminent). Otherwise it is healthy by construction while open;
    /// the value carries the name/version so a caller can log one object.
    pub fn health(&self) -> crate::types::HealthStatus {
        for (name, handle) in self.stores.read().iter() {
            let poisoned = match handle {
                SpaceHandle::Dense(store) => store.is_poisoned(),
                SpaceHandle::Named(store) => store.is_poisoned(),
                SpaceHandle::Kind(store) => store.is_poisoned(),
            };
            if poisoned {
                return crate::types::HealthStatus::unhealthy(
                    self.engine_name(),
                    self.engine_version(),
                    format!("collection {name} is poisoned; reopen the engine"),
                );
            }
        }
        if let Some(disk) = super::maintenance::read_disk_usage(&self.root_dir) {
            if disk.watermark == crate::types::DiskWatermark::Hard {
                return crate::types::HealthStatus::unhealthy(
                    self.engine_name(),
                    self.engine_version(),
                    format!(
                        "disk hard watermark crossed: {:.1}% used, {} bytes avail",
                        disk.used_ratio * 100.0,
                        disk.avail_bytes
                    ),
                );
            }
        }
        crate::types::HealthStatus::healthy(self.engine_name(), self.engine_version())
    }

    /// Names of all loaded live collections. Rebuild scratch
    /// (`*.rebuild-*`), publish backups (`*.old-*`), and quarantined
    /// (`.suspect-*`) handles are tracked separately and never appear here,
    /// so metrics and maintenance sweeps only see serving data.
    pub fn collection_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.stores.read().keys().cloned().collect();
        names.retain(|name| {
            !name.contains(".rebuild-") && !name.contains(".old-") && !name.contains(".suspect-")
        });
        names.sort_unstable();
        names
    }

    /// Create a collection. Fails with
    /// [`VectorSearchError::CollectionAlreadyExists`] if it already exists.
    pub fn create_collection(&self, name: &str, config: &CollectionConfig) -> Result<()> {
        if self.collection_exists(name) {
            return Err(VectorSearchError::CollectionAlreadyExists(name.to_string()));
        }
        let mut config = config.clone();
        config.normalize();
        // Named layouts are exact-scan only. Validate before applying engine
        // defaults so a requested ANN tier or quantization is never silently
        // replaced by a default.
        if config.is_named_layout() {
            config.validate_kind()?;
            config.validate_quota()?;
            let spaces = config.vectors.clone();
            let dir = self.root_dir.join(name);
            let store = crate::named_store::NamedStore::create_with_quota(
                &dir,
                name,
                &spaces,
                config.max_points,
                crate::types::QuotaLimits {
                    soft_bytes: config.soft_bytes,
                    max_bytes: config.max_bytes,
                },
                &config.index,
                &self.storage,
            )?;
            self.insert_collection_handle(name, SpaceHandle::Named(store));
            return Ok(());
        }
        let mut effective = config;
        match &mut effective.index {
            IndexConfig::Hnsw(cfg) => {
                if *cfg == HnswConfig::default() {
                    if let Some(default) = &*self.default_hnsw.read() {
                        *cfg = default.clone();
                    }
                }
            }
            IndexConfig::Ivf(opt) => {
                if opt.is_none() {
                    if let Some(default) = &*self.default_ivf.read() {
                        *opt = Some(default.clone());
                    }
                }
            }
            IndexConfig::Flat => {}
        }
        // Apply default quantization when caller did not specify one (per-collection
        // TOML defaults or global quantization settings).
        if effective.quantization_config.is_none() {
            if let Some(default) = &*self.default_quantization.read() {
                effective.quantization_config = Some(default.clone());
            }
        }
        let dir = self.root_dir.join(name);
        if effective.kind != crate::types::VectorKind::Dense {
            // Kind collections never use ANN tiers or quantization; coerce
            // the default dense knobs instead of rejecting configs built
            // with the default `CollectionConfig::new`.
            effective.index = IndexConfig::Flat;
            effective.quantization_config = None;
            let store =
                crate::kind_store::KindStore::create(&dir, name, &effective, &self.storage)?;
            self.insert_collection_handle(name, SpaceHandle::Kind(store));
            return Ok(());
        }
        let store = CollectionStore::create_with_storage(&dir, name, &effective, &self.storage)?;
        self.insert_collection_handle(name, SpaceHandle::Dense(store));
        Ok(())
    }

    /// Bind the engine account, register the initial estimate and publish a
    /// newly created collection handle.
    pub(super) fn insert_collection_handle(&self, name: &str, handle: SpaceHandle) {
        handle.bind_memory_account(Arc::clone(&self.memory_account));
        self.memory_account
            .register(name, handle.quota_used_bytes());
        self.stores.write().insert(name.to_string(), handle);
    }

    /// Drop a collection and delete its directory. Destructive: all points and
    /// index files are removed. Contrast with [`Engine::drop_index`], which
    /// only discards the published graph and keeps the data for exact scan.
    ///
    /// Unloaded directories (rebuild temps, publish backups skipped at open)
    /// are removed from the filesystem directly, so recovery can delete
    /// scratch state without opening it first.
    ///
    /// The entry is unregistered before the directory is removed, then this
    /// waits (bounded) for already-queued maintenance jobs of the collection
    /// to finish: the worker holds its own handle and could otherwise still
    /// be writing derived files while the directory is torn down.
    pub fn delete_collection(&self, name: &str) -> Result<()> {
        let dir = {
            let mut stores = self.stores.write();
            match stores.remove(name) {
                Some(handle) => {
                    self.memory_account.unregister(name);
                    handle.dir().to_path_buf()
                }
                None => self.root_dir.join(name),
            }
        };
        if !dir.exists() {
            return Err(VectorSearchError::CollectionNotFound(name.to_string()));
        }
        self.wait_for_collection_jobs(name);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// Replace the ANN tier and quantization declarations of a collection.
    ///
    /// Online counterpart of the creation-time tier validation: the caller
    /// reads [`LocalVectorEngine::collection_config`] (or `collection_info`),
    /// edits the index/quantization declarations, and submits the whole
    /// config. Only dense index/quantization tiers may change — dimensions,
    /// distances, dtypes, the space set, payload indexes, admission caps and
    /// byte quotas must match the published config and are rejected instead
    /// of being silently ignored.
    ///
    /// The stores publish through their original paths (dense via the segment
    /// generation publish, named via its space-config publish) with the
    /// single generation file as the commit point. Derived graphs and codes
    /// are discarded before the publish, so queries fall back to exact scan
    /// until the background maintenance worker rebuilds them on its existing
    /// queues with unchanged priority and dedup semantics: the dense bulk
    /// queue via the post-compaction rebuild marker, named via a checkpoint.
    /// `collection_info` reports the new declaration while `maintenance_status`
    /// reports the rebuild progress; the two disagreeing is a transition, not
    /// an error. Sparse and multi collections accept only an identical config
    /// as a no-op; any effective change is rejected and the serving graphs
    /// keep working.
    ///
    /// The CLI and native bindings do not expose this yet; they follow once
    /// the engine behavior is stable.
    pub fn update_index_and_quantization(
        &self,
        collection: &str,
        config: &CollectionConfig,
    ) -> Result<()> {
        let handle = self.require_handle(collection)?;
        let current = self
            .collection_config(collection)?
            .ok_or_else(|| VectorSearchError::CollectionNotFound(collection.to_string()))?;
        let mut new_config = config.clone();
        new_config.normalize();
        new_config.validate_tier_update(&current)?;
        match &handle {
            SpaceHandle::Dense(store) => {
                store.update_index_and_quantization(
                    new_config.index.clone(),
                    new_config.quantization_config.clone(),
                )?;
                // The store raised the post-compaction rebuild marker; the
                // periodic sweep schedules the bulk build from it.
            }
            SpaceHandle::Named(store) => {
                store.update_index_and_quantization(&new_config)?;
                // Named ANN graphs rebuild inside a checkpoint, so the update
                // schedules one on the existing priority queue with its dedup key.
                if let Some(priority) = self.jobs_priority.as_ref() {
                    Self::schedule_checkpoint(collection, priority, &self.in_flight);
                }
            }
            SpaceHandle::Kind(_) => {
                // Validation above already rejected any effective change, so
                // an identical config is a no-op success.
            }
        }
        handle.reconcile_memory_budget();
        Ok(())
    }

    /// Block until background maintenance jobs already queued for `name`
    /// finish, so directory teardown never races derived-file writes.
    /// Bounded: a stuck worker only delays the removal, and any residual
    /// failure still surfaces as an error instead of being hidden.
    pub(super) fn wait_for_collection_jobs(&self, name: &str) {
        let keys = [
            name.to_string(),
            format!("build:{name}"),
            format!("compact:{name}"),
            format!("checkpoint:{name}"),
            format!("drain:{name}"),
        ];
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            {
                let guard = self.in_flight.lock();
                if keys.iter().all(|key| !guard.contains(key)) {
                    return;
                }
            }
            if std::time::Instant::now() >= deadline {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Names of all physical collections on disk, including loaded ones plus
    /// unloaded rebuild scratch (`*.rebuild-*`), publish backups (`*.old-*`),
    /// and quarantined (`.suspect-*`) directories. Startup recovery uses this
    /// to find orphaned temps without adopting them as logical indexes.
    pub fn list_collections(&self) -> Vec<String> {
        let mut names: std::collections::HashSet<String> =
            self.stores.read().keys().cloned().collect();
        if let Ok(entries) = std::fs::read_dir(&self.root_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_dir() || !path.join("generation.bin").exists() {
                    continue;
                }
                names.insert(entry.file_name().to_string_lossy().into_owned());
            }
        }
        let mut names: Vec<String> = names.into_iter().collect();
        names.sort_unstable();
        names
    }

    /// Whether a collection exists.
    pub fn collection_exists(&self, name: &str) -> bool {
        self.stores.read().contains_key(name)
    }

    /// The named store behind `collection`, when it is a named-vectors
    /// collection.
    /// Resolve the single handle for a collection. This is the one registry
    /// lookup every read/write entry point starts from.
    pub(super) fn handle(&self, collection: &str) -> Option<SpaceHandle> {
        self.stores.read().get(collection).cloned()
    }

    /// Require a collection handle, returning the standard not-found error.
    /// This is the single lookup every read/write entry point starts from.
    pub(super) fn require_handle(&self, collection: &str) -> Result<SpaceHandle> {
        self.handle(collection)
            .ok_or_else(|| VectorSearchError::CollectionNotFound(collection.to_string()))
    }

    /// Returns the named store behind `collection`, or `CollectionNotFound`.
    pub fn named_store(
        &self,
        collection: &str,
    ) -> Result<Option<Arc<crate::named_store::NamedStore>>> {
        Ok(self.handle(collection).and_then(|h| h.as_named().cloned()))
    }

    /// The kind store behind `collection`, when it is a Sparse/Multi
    /// collection.
    pub fn kind_store(
        &self,
        collection: &str,
    ) -> Result<Option<Arc<crate::kind_store::KindStore>>> {
        Ok(self.handle(collection).and_then(|h| h.as_kind().cloned()))
    }

    /// Collection configuration, or `None` if the collection does not exist.
    ///
    /// Dimension, distance, effective index type, quantization and the effective
    /// ANN configurations are read back from the persisted metadata.
    pub fn collection_config(&self, name: &str) -> Result<Option<CollectionConfig>> {
        if let Some(store) = self.named_store(name)? {
            // Named layouts keep the single-space fields at their defaults;
            // callers must read every parameter from `vectors` instead.
            let mut config = CollectionConfig::new(0, crate::types::DistanceMetric::Cosine);
            config.vectors = store.spaces();
            config.index = IndexConfig::Flat;
            config.max_points = store.max_points();
            config.soft_bytes = store.soft_bytes();
            config.max_bytes = store.max_bytes();
            return Ok(Some(config));
        }
        if let Some(store) = self.kind_store(name)? {
            let mut config = CollectionConfig::new(store.vector_size(), store.distance());
            config.kind = store.kind();
            match store.kind() {
                crate::types::VectorKind::Sparse => {}
                crate::types::VectorKind::Multi => {
                    config.multi_config = Some(crate::types::MultiConfig::new(
                        store.max_vectors_per_point(),
                    ));
                }
                crate::types::VectorKind::Dense => {}
            }
            config.index = IndexConfig::Flat;
            config.max_points = store.max_points();
            config.soft_bytes = store.soft_bytes();
            config.max_bytes = store.max_bytes();
            if let Some(space) = config.vectors.get_mut(crate::types::DEFAULT_VECTOR_NAME) {
                let old = std::mem::replace(
                    space,
                    crate::types::VectorSpaceConfig::sparse(store.distance()),
                );
                let mut updated = old;
                if let Some(threshold) = store.sparse_full_scan_threshold() {
                    updated = updated.with_sparse_full_scan_threshold(threshold);
                }
                if let Some(memory) = store.memory() {
                    updated = updated.with_memory(memory);
                }
                *space = updated;
            }
            return Ok(Some(config));
        }
        let Some(store) = self.handle(name).and_then(|h| h.as_dense().cloned()) else {
            return Ok(None);
        };
        let meta = store.meta();
        let mut config = CollectionConfig::new(meta.vector_size, meta.distance);
        config.index = meta.index.clone();
        config.quantization_config = meta.quantization_config.clone();
        config.max_points = meta.max_points;
        config.soft_bytes = meta.soft_bytes;
        config.max_bytes = meta.max_bytes;
        if let Some(memory) = meta.vector_memory {
            if let Some(space) = config.vectors.get_mut(crate::types::DEFAULT_VECTOR_NAME) {
                let old = std::mem::replace(
                    space,
                    crate::types::VectorSpaceConfig::dense(meta.vector_size, meta.distance),
                );
                *space = old.with_memory(memory);
            }
        }
        Ok(Some(config))
    }

    /// Detailed collection info.
    pub fn collection_info(&self, name: &str) -> Result<CollectionInfo> {
        if let Some(store) = self.named_store(name)? {
            let live = store.count();
            // Single-space fields carry no meaning for named layouts; the
            // authoritative layout is the per-space map.
            let mut config = CollectionConfig::new(0, crate::types::DistanceMetric::Cosine);
            config.vectors = store.spaces();
            config.index = IndexConfig::Flat;
            config.max_points = store.max_points();
            config.soft_bytes = store.soft_bytes();
            config.max_bytes = store.max_bytes();
            let used = store.memory_bytes();
            // Admission is authoritative in `quota_used_bytes` (mapped vectors +
            // postings + payload + WAL). `memory_bytes` is a separate resident
            // estimate and must not be added to it.
            let quota_used = store.quota_used_bytes();
            let soft_hit = store.soft_bytes().is_some_and(|soft| quota_used > soft);
            let poisoned = store.is_poisoned();
            return Ok(CollectionInfo {
                name: name.to_string(),
                vector_count: live,
                indexed_vector_count: live,
                points_count: live,
                segments_count: 0,
                config,
                status: if poisoned {
                    CollectionStatus::Red
                } else if soft_hit {
                    CollectionStatus::Yellow
                } else {
                    CollectionStatus::Green
                },
                index: None,
                memory_bytes: used,
                quota_used_bytes: quota_used,
                quota_soft_bytes: store.soft_bytes(),
                quota_hard_bytes: store.max_bytes(),
                quota_soft_exceeded: soft_hit,
            });
        }
        if let Some(store) = self.kind_store(name)? {
            let live = store.count();
            let mut config = CollectionConfig::new(store.vector_size(), store.distance());
            config.kind = store.kind();
            if store.kind() == crate::types::VectorKind::Multi {
                config.multi_config = Some(crate::types::MultiConfig::new(
                    store.max_vectors_per_point(),
                ));
            }
            config.index = IndexConfig::Flat;
            config.max_points = store.max_points();
            config.soft_bytes = store.soft_bytes();
            config.max_bytes = store.max_bytes();
            if let Some(space) = config.vectors.get_mut(crate::types::DEFAULT_VECTOR_NAME) {
                let old = std::mem::replace(
                    space,
                    crate::types::VectorSpaceConfig::sparse(store.distance()),
                );
                let mut updated = old;
                if let Some(threshold) = store.sparse_full_scan_threshold() {
                    updated = updated.with_sparse_full_scan_threshold(threshold);
                }
                if let Some(memory) = store.memory() {
                    updated = updated.with_memory(memory);
                }
                *space = updated;
            }
            let used = store.memory_bytes();
            // See the named branch: admission uses `quota_used_bytes` alone.
            let quota_used = store.quota_used_bytes();
            let soft_hit = store.soft_bytes().is_some_and(|soft| quota_used > soft);
            let poisoned = store.is_poisoned();
            return Ok(CollectionInfo {
                name: name.to_string(),
                vector_count: live,
                indexed_vector_count: live,
                points_count: live,
                segments_count: 0,
                config,
                status: if poisoned {
                    CollectionStatus::Red
                } else if soft_hit {
                    CollectionStatus::Yellow
                } else {
                    CollectionStatus::Green
                },
                index: None,
                memory_bytes: used,
                quota_used_bytes: quota_used,
                quota_soft_bytes: store.soft_bytes(),
                quota_hard_bytes: store.max_bytes(),
                quota_soft_exceeded: soft_hit,
            });
        }
        let store = self
            .handle(name)
            .and_then(|h| h.as_dense().cloned())
            .ok_or_else(|| VectorSearchError::CollectionNotFound(name.to_string()))?;
        let meta = store.meta();
        let live = store.count();
        let segments = (meta.next_slot as usize).div_ceil(meta.segment_slots as usize);
        let mut config = CollectionConfig::new(meta.vector_size, meta.distance);
        config.index = meta.index.clone();
        config.quantization_config = meta.quantization_config.clone();
        config.max_points = meta.max_points;
        config.soft_bytes = meta.soft_bytes;
        config.max_bytes = meta.max_bytes;
        if let Some(memory) = meta.vector_memory {
            if let Some(space) = config.vectors.get_mut(crate::types::DEFAULT_VECTOR_NAME) {
                let old = std::mem::replace(
                    space,
                    crate::types::VectorSpaceConfig::dense(meta.vector_size, meta.distance),
                );
                *space = old.with_memory(memory);
            }
        }
        let used = store.quota_used_bytes();
        let resident = store.resident_bytes();
        let soft_hit = meta.soft_bytes.is_some_and(|soft| used > soft);
        let poisoned = store.is_poisoned();
        Ok(CollectionInfo {
            name: meta.collection.clone(),
            vector_count: live,
            indexed_vector_count: live,
            points_count: live,
            segments_count: segments as u64,
            config,
            status: if poisoned {
                CollectionStatus::Red
            } else if soft_hit {
                CollectionStatus::Yellow
            } else {
                CollectionStatus::Green
            },
            index: store.index_info(),
            memory_bytes: resident,
            quota_used_bytes: used,
            quota_soft_bytes: meta.soft_bytes,
            quota_hard_bytes: meta.max_bytes,
            quota_soft_exceeded: soft_hit,
        })
    }

    pub(super) fn store(&self, collection: &str) -> Result<Arc<CollectionStore>> {
        self.handle(collection)
            .and_then(|h| h.as_dense().cloned())
            .ok_or_else(|| VectorSearchError::CollectionNotFound(collection.to_string()))
    }

    fn snapshot_store(&self, collection: &str) -> Result<Arc<CollectionStore>> {
        let handle = self
            .handle(collection)
            .ok_or_else(|| VectorSearchError::CollectionNotFound(collection.to_string()))?;
        handle.as_dense().cloned().ok_or_else(|| {
            VectorSearchError::InvalidConfig(
                "snapshot is supported for dense collections only".to_string(),
            )
        })
    }

    /// Take a point-in-time dense collection snapshot.
    ///
    /// Exact-scan stores have their own generation format and are not mixed
    /// into the dense snapshot envelope.
    pub fn snapshot_collection(
        &self,
        collection: &str,
        dest: impl AsRef<Path>,
    ) -> Result<SnapshotInfo> {
        self.snapshot_store(collection)?.snapshot_to(dest)
    }

    /// Take a dense snapshot that reuses unchanged files from `base`.
    pub fn snapshot_collection_incremental(
        &self,
        collection: &str,
        base: impl AsRef<Path>,
        dest: impl AsRef<Path>,
    ) -> Result<SnapshotInfo> {
        self.snapshot_store(collection)?
            .snapshot_to_incremental(base, dest)
    }
}

/// Move an unopenable collection directory out of the load path.
///
/// Renaming keeps the bytes around for offline recovery while making the
/// directory invisible to the loader (`*.suspect-*` is skipped). Returns the
/// new path on success.
fn quarantine(path: &Path, name: &str) -> Option<PathBuf> {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let target = path.with_file_name(format!("{name}.suspect-{stamp}"));
    match std::fs::rename(path, &target) {
        Ok(()) => Some(target),
        Err(err) => {
            tracing::error!(
                collection = %name,
                error = %err,
                "failed to quarantine unopenable collection; skipping in place"
            );
            None
        }
    }
}
