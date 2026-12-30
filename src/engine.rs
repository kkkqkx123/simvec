//! Local vector engine.
//!
//! Owns one collection directory per collection under a root directory and
//! keeps an in-memory registry of opened [`CollectionStore`]s. This is the
//! transport-independent engine surface; the sync coordinator wraps it
//! in an async shell (`VectorBackend::Local`).
//!
//! Every mutation is WAL-backed (see [`CollectionStore::apply_txn`]):
//! append + fsync before applying to memory, so crash recovery replays
//! idempotently. Coordinated graph transactions land in [`LocalVectorEngine::apply_txn`].

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::thread::JoinHandle;

use parking_lot::{Mutex, RwLock};

use crate::storage::{CollectionLock, CollectionStore};
use crate::types::{HnswConfig, IvfConfig, PointId, StorageConfig, VectorPoint};

/// A single operation of a coordinated transaction, grouped per collection.
#[derive(Debug, Clone)]
pub enum TxnOp {
    /// Upsert a point into a collection.
    Upsert {
        /// Target collection name.
        collection: String,
        /// Point payload (id, vector, payload) to write.
        point: VectorPoint,
    },
    /// Delete a point by id from a collection.
    Delete {
        /// Target collection name.
        collection: String,
        /// Id of the point to remove.
        point_id: PointId,
    },
}

/// Maintenance work scheduled for the background worker pool.
///
/// Checkpoint-priority jobs (`Checkpoint`, `Drain`) bound log growth and
/// pending backlogs; bulk jobs (`Build`, `Compact`) rebuild derived state.
/// Workers always serve the priority queue first, and a bulk job for a
/// collection with a queued checkpoint yields to it.
#[derive(Debug)]
enum MaintenanceJob {
    /// Build (or rebuild) the IVF index of a collection.
    Build(String),
    /// Physically reclaim tombstoned slots in a collection.
    Compact(String),
    /// Flush derived files, persist the payload store and truncate the WAL.
    Checkpoint(String),
    /// Drain the HNSW pending queue into the published graph.
    Drain(String),
    /// Stop the worker (sent on engine drop).
    Shutdown,
}

impl MaintenanceJob {
    /// Collection this job maintains. `Shutdown` never reaches a worker.
    fn collection(&self) -> &str {
        match self {
            Self::Build(name)
            | Self::Compact(name)
            | Self::Checkpoint(name)
            | Self::Drain(name) => name,
            Self::Shutdown => "",
        }
    }

    /// Whether this job belongs on the checkpoint-priority queue.
    fn is_priority(&self) -> bool {
        matches!(self, Self::Checkpoint(_) | Self::Drain(_))
    }

    /// Queue key used while the job waits. Every class namespaces its key so
    /// jobs for the same collection do not alias each other and the process
    /// metrics can classify queues without guessing from collection names.
    fn inflight_key(&self) -> String {
        match self {
            Self::Build(name) => format!("build:{name}"),
            Self::Compact(name) => format!("compact:{name}"),
            Self::Checkpoint(name) => format!("checkpoint:{name}"),
            Self::Drain(name) => format!("drain:{name}"),
            Self::Shutdown => String::new(),
        }
    }
}

/// Default live-point threshold above which HNSW collections are promoted
/// from exact scan to the published graph when the config leaves its threshold unset.
const HNSW_PROMOTION_DEFAULT: usize = 10_000;

/// Pending backlog at which mutations ask the maintenance worker to drain
/// the HNSW graph instead of draining inline. The drain is incremental and
/// runs off the caller's thread, so a write storm never stalls a single batch
/// for a multi-second synchronous graph insert.
const PENDING_DRAIN_ENQUEUE: usize = 4096;

/// The public engine API: the [`VectorEngine`](api) trait and transaction ops.
pub mod api;
mod core;
mod data;
mod defaults;
mod maintenance;
mod promote;

pub use self::api::VectorEngine;

/// The built-in (local) vector engine.
///
/// All operations are synchronous; the sync coordinator serializes
/// access through an async shell. Collection names must be valid path segments
/// (enforced by [`CollectionStore::create`]).
///
/// A background worker thread performs IVF scheduling: index builds,
/// post-compaction rebuilds and periodic drift checks. It holds only shared
/// handles to the collection map, so dropping the engine shuts it down.
/// A handle to one opened collection, regardless of its storage engine.
///
/// All three store kinds register here under a single collection name, so a
/// read or write dispatch resolves the collection once and matches a single
/// enum instead of probing three independent maps.
#[derive(Clone)]
pub enum SpaceHandle {
    /// Dense collection store backed by HNSW/IVF with exact-scan fallback.
    Dense(Arc<CollectionStore>),
    /// Kind store: multi-space typed collections.
    Kind(Arc<crate::kind_store::KindStore>),
    /// Named store: multi-space named collections.
    Named(Arc<crate::named_store::NamedStore>),
}

impl SpaceHandle {
    /// The dense store, when this handle is a dense collection. Maintenance
    /// and graph promotion are dense-only and use this accessor.
    pub fn as_dense(&self) -> Option<&Arc<CollectionStore>> {
        match self {
            Self::Dense(store) => Some(store),
            _ => None,
        }
    }

    /// Downcasts the handle to a named multi-space store.
    pub fn as_named(&self) -> Option<&Arc<crate::named_store::NamedStore>> {
        match self {
            Self::Named(store) => Some(store),
            _ => None,
        }
    }

    /// Downcasts the handle to a dense collection store.
    pub fn as_kind(&self) -> Option<&Arc<crate::kind_store::KindStore>> {
        match self {
            Self::Kind(store) => Some(store),
            _ => None,
        }
    }

    /// Bind the engine-wide memory account to the underlying store.
    pub(crate) fn bind_memory_account(&self, account: Arc<memory::MemoryAccount>) {
        match self {
            Self::Dense(store) => store.bind_memory_account(account),
            Self::Named(store) => store.bind_memory_account(account),
            Self::Kind(store) => store.bind_memory_account(account),
        }
    }

    /// Conservative admission estimate for this collection.
    pub(crate) fn quota_used_bytes(&self) -> u64 {
        match self {
            Self::Dense(store) => store.quota_used_bytes(),
            Self::Named(store) => store.quota_used_bytes(),
            Self::Kind(store) => store.quota_used_bytes(),
        }
    }

    /// Publish the collection's current estimate to the engine account after
    /// space was reclaimed.
    pub(crate) fn reconcile_memory_budget(&self) {
        match self {
            Self::Dense(store) => store.reconcile_engine_budget(),
            Self::Named(store) => store.reconcile_engine_budget(),
            Self::Kind(store) => store.reconcile_engine_budget(),
        }
    }

    /// Prime cached placements once the engine account knows all collections.
    pub(crate) fn prefetch_if_cached(&self, account: &crate::engine::memory::MemoryAccount) {
        match self {
            Self::Dense(store) => store.prefetch_if_cached(Some(account)),
            Self::Named(store) => store.prefetch_if_cached(Some(account)),
            Self::Kind(store) => store.prefetch_if_cached(Some(account)),
        }
    }

    /// Directory backing the collection, independent of store kind.
    pub fn dir(&self) -> &std::path::Path {
        match self {
            Self::Dense(store) => store.dir(),
            Self::Kind(store) => store.dir(),
            Self::Named(store) => store.dir(),
        }
    }
}

impl std::fmt::Debug for SpaceHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dense(_) => f.write_str("SpaceHandle::Dense"),
            Self::Kind(_) => f.write_str("SpaceHandle::Kind"),
            Self::Named(_) => f.write_str("SpaceHandle::Named"),
        }
    }
}

/// The single collection registry. A name maps to exactly one handle.
pub type StoreRegistry = Arc<RwLock<HashMap<String, SpaceHandle>>>;

/// The persistent local engine: collections, WAL durability, ANN indexes,
/// maintenance and snapshots under one `root_dir`.
pub struct LocalVectorEngine {
    root_dir: PathBuf,
    /// Unix millis when this engine instance was created; anchors the
    /// process-metrics uptime window (0 on wasm32).
    started_unix_ms: u64,
    /// Single registry of every opened collection, keyed by name.
    stores: StoreRegistry,
    /// Engine-level storage tuning applied to every collection this engine
    /// opens or creates.
    storage: StorageConfig,
    /// Engine-wide admission budget over every collection's estimate plus
    /// in-flight reservations. `None` when no budget is configured.
    memory_account: Arc<memory::MemoryAccount>,
    /// Applied to IVF collections created without an explicit IVF config.
    default_ivf: RwLock<Option<IvfConfig>>,
    /// Applied to HNSW collections created without an explicit HNSW config.
    default_hnsw: RwLock<Option<HnswConfig>>,
    /// Applied to collections created without an explicit quantization config.
    default_quantization: RwLock<Option<crate::types::QuantizationConfig>>,
    jobs_priority: Option<Sender<MaintenanceJob>>,
    /// Bulk queue (`Build`, `Compact`). `None` while bulk jobs share the
    /// priority pool (the `maintenance_build_workers == 0` default).
    jobs_bulk: Option<Sender<MaintenanceJob>>,
    workers: Mutex<Vec<JoinHandle<()>>>,
    /// Collections with a build already queued or running.
    in_flight: Arc<Mutex<HashSet<String>>>,
    /// Exclusive hold on the engine root directory, alive for the engine's
    /// lifetime.
    ///
    /// Collection directories carry their own lock, but only this one makes
    /// "one process owns this root" true. Without it a second process opens
    /// the root, enumerates collections it believes are unregistered, and
    /// quarantines every one of them as suspect. Opening the same root twice
    /// is therefore an error rather than a silent fork; handles inside one
    /// process share the lock by reference count.
    ///
    /// Declared last and released explicitly in `Drop`, after the worker pools
    /// have stopped. Releasing it earlier would let another process open the
    /// root while this one still holds collection locks — the quarantine path
    /// above.
    root_lock: Option<CollectionLock>,
}

impl std::fmt::Debug for LocalVectorEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalVectorEngine")
            .field("root_dir", &self.root_dir)
            .field("collection_count", &self.stores.read().len())
            .finish()
    }
}

impl Drop for LocalVectorEngine {
    fn drop(&mut self) {
        // Wake every pool thread: one `Shutdown` per thread per queue it
        // reads. Surplus messages are harmless; a thread that already
        // exited makes its send fail, and `Disconnected` breaks the loop.
        let threads = self.workers.lock().len();
        if let Some(jobs) = self.jobs_priority.take() {
            for _ in 0..threads {
                let _ = jobs.send(MaintenanceJob::Shutdown);
            }
        }
        if let Some(jobs) = self.jobs_bulk.take() {
            for _ in 0..threads {
                let _ = jobs.send(MaintenanceJob::Shutdown);
            }
        }
        for handle in self.workers.lock().drain(..) {
            let _ = handle.join();
        }
        // Release the root only after every pool thread has stopped touching
        // collections. Fields also drop in declaration order, which happens to
        // put this last; taking it here states the ordering instead of
        // depending on it.
        self.root_lock.take();
    }
}

/// Background maintenance loop: executes scheduled builds and, on each idle
/// tick, sweeps collections for post-compaction rebuilds, drift-triggered
/// rebuilds and exact-scan-to-IVF promotion.
pub(crate) mod memory;

#[cfg(test)]
#[path = "engine/tests.rs"]
mod tests;
