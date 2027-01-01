//! `NamedStore` — named-vectors collections.
//!
//! A named collection declares a map of vector spaces (dense or sparse, each
//! with its own dimension and distance metric). Points carry one vector per
//! declared space and every query targets exactly one space by name.
//!
//! The layout mirrors [`crate::kind_store::KindStore`]: the slot table and the
//! id directory stay in memory, point vectors live in an append-only mmap blob
//! (`points.bin`, one entry per declared space) and sparse postings live in
//! per-space bucket files (`postings/<space index>/`), and JSON payloads in
//! `payloads.bin`. Durability is the WAL plus a snapshot that references blobs
//! instead of inlining them. No ANN indexes, no quantization.

#[cfg(test)]
mod named_store_tests;

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::Arc;

use arc_swap::ArcSwap;
use parking_lot::{Mutex, RwLock};

use crate::error::{Result, VectorSearchError};
use crate::metrics::Metrics;
use crate::storage::multi_arena::MultiArena;
use crate::storage::point_blobs::BlobRef;
use crate::storage::postings::Postings;
use crate::storage::segmented_blobs::SegmentedBlobs;
use crate::storage::space_ann::SpaceAnn;
use crate::storage::{CollectionLock, Generation, IdMap, Wal};
use crate::types::{Payload, PointId, StorageConfig, VectorKind};

mod lifecycle;
mod read;
mod score;
mod search;
mod state;
mod vector_access;
mod write;

pub(crate) use self::score::score_pair_with_norm;
pub(crate) use self::score::sparse_scores;
pub use self::write::named_upsert_record;
pub(crate) use crate::kind_store::TopKCollector;

/// One live point of a named collection: a handle to its blob plus payload.
/// The vectors are decoded out of the blob on demand, per space.
#[derive(Debug, Clone)]
struct NamedPoint {
    id: PointId,
    /// One append-only handle per space (keyed by the persisted space index).
    /// Columns are independent, so patching one space never rewrites another.
    /// For a Multi space this `BlobRef` points into that space's `MultiArena`
    /// (`off` = byte offset in `vectors.bin`, `len` = sub-vector count).
    blobs: BTreeMap<u16, BlobRef>,
    /// Stable arena slot per Multi space (keyed by the persisted space index).
    /// Kept separate from the point slot: a mixed collection reallocates point
    /// slots on every upsert for sparse postings, but a Multi space can reuse
    /// its arena capacity in place as long as the point id is unchanged.
    arena_slots: BTreeMap<u16, u32>,
    payload: Option<Payload>,
    /// Serialized JSON size of `payload` (0 when absent). Cached so quota
    /// accounting sees uncheckpointed payloads without re-serializing every
    /// point on each write.
    payload_bytes: u64,
    /// Handle to the committed JSON bytes in `payloads.bin`; `None` until the
    /// current payload has been checkpointed.
    payload_blob: Option<BlobRef>,
}

impl NamedPoint {
    fn payload_len(payload: Option<&Payload>) -> u64 {
        payload.map_or(0, |payload| {
            serde_json::to_vec(payload)
                .map(|bytes| bytes.len() as u64)
                .unwrap_or(0)
        })
    }

    /// Replace the whole payload; returns the change in serialized bytes so
    /// the owning `Inner` can keep its resident total in sync.
    fn replace_payload(&mut self, payload: Option<Payload>) -> i64 {
        let old = self.payload_bytes;
        self.payload = payload;
        self.payload_blob = None;
        self.payload_bytes = Self::payload_len(self.payload.as_ref());
        self.payload_bytes as i64 - old as i64
    }

    /// Mark an in-place field edit dirty and refresh the cached byte size.
    fn touch_payload(&mut self) -> i64 {
        let old = self.payload_bytes;
        self.payload_blob = None;
        self.payload_bytes = Self::payload_len(self.payload.as_ref());
        self.payload_bytes as i64 - old as i64
    }
}

/// In-memory mutable state of a named collection.
#[derive(Debug, Default)]
struct Inner {
    /// Slot-indexed live points; `None` marks a tombstoned slot.
    points: Vec<Option<NamedPoint>>,
    /// Point id -> live slot directory.
    reverse: IdMap,
    /// Cached L2 norms of sparse vectors: space -> slot -> norm.
    norms: HashMap<String, HashMap<u32, f32>>,
    /// Derived payload field indexes keyed by global slot. Payload is shared
    /// across all spaces of a point, so one manager serves the collection.
    payload_indexes: crate::storage::PayloadIndexManager,
    /// Sum of `payload_bytes` over live points (cached current payload sizes,
    /// including payloads not yet checkpointed into `payloads.bin`).
    resident_payload_bytes: u64,
    next_lsn: u64,
    live_count: u64,
}

/// Persisted per-collection metadata (`named.bin`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct NamedMeta {
    collection: String,
    /// Declared spaces keyed by name, in stable (BTreeMap) order.
    spaces: BTreeMap<String, NamedSpaceMeta>,
    /// Admission cap mirrored from the collection configuration.
    #[serde(default)]
    max_points: Option<u64>,
    #[serde(default)]
    soft_bytes: Option<u64>,
    #[serde(default)]
    max_bytes: Option<u64>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct NamedSpaceMeta {
    kind: VectorKind,
    vector_size: usize,
    distance: crate::types::DistanceMetric,
    #[serde(default)]
    multi_config: Option<crate::types::MultiConfig>,
    /// Per-space index selection; dense spaces may own an HNSW graph.
    index: crate::types::IndexConfig,
    #[serde(default)]
    quantization: Option<crate::types::QuantizationConfig>,
    /// Sparse query-weight modifier (None/Idf); ignored for dense spaces.
    #[serde(default)]
    modifier: crate::types::SparseModifier,
    /// Sparse posting-weight datatype (F32/F16/Uint8); ignored for dense.
    #[serde(default)]
    sparse_datatype: crate::types::VectorDataType,
    /// Sparse term-dictionary tier; defaults to `MutableRam`.
    #[serde(default)]
    sparse_index_type: crate::types::SparseIndexType,
    /// Affine params for `Uint8` sparse posting weights.
    #[serde(default)]
    sparse_dtype_params: crate::types::SparseDtypeParams,
    /// Sparse full-scan threshold; `None` uses the engine default.
    #[serde(default)]
    sparse_full_scan_threshold: Option<usize>,
    /// Requested memory placement; `None` follows the engine default.
    #[serde(default)]
    memory: Option<crate::types::Memory>,
}

/// One checkpointed point. The vector map is referenced through `blob`: the
/// snapshot is a directory, not a copy of the data.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct NamedSnapshotPoint {
    slot: u32,
    id: String,
    /// Per-space vector handles, keyed by the persisted space index.
    blobs: Vec<(u16, BlobRef)>,
    /// Stable arena slot of each Multi space (space index -> slot). Older
    /// snapshots omit it because Multi spaces lived in the blob column.
    #[serde(default)]
    arena_slots: Vec<(u16, u32)>,
    /// Handle into `payloads.bin`, not an inlined JSON string.
    payload: Option<BlobRef>,
    /// Sparse norms by space index, so scoring needs no blob reads at open.
    #[serde(default)]
    norms: Vec<(u16, f32)>,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct NamedSnapshot {
    lsn: u64,
    /// Committed length of each space's `points.bin`.
    blob_lens: Vec<(String, u64)>,
    /// Committed vector-byte length of each Multi space's arena. Absent in
    /// snapshots written before Multi spaces moved into arenas.
    #[serde(default)]
    arena_lens: Vec<(String, u64)>,
    /// Number of offset records in each Multi space's arena.
    #[serde(default)]
    arena_slots: Vec<(String, u64)>,
    /// Length of `payloads.bin` this snapshot describes.
    payloads_len: u64,
    points: Vec<NamedSnapshotPoint>,
}

/// A single opened named-vectors collection.
pub struct NamedStore {
    dir: PathBuf,
    _dir_lock: CollectionLock,
    generation_poisoned: AtomicBool,
    name: String,
    /// Declared spaces. Behind a lock because an online tier update rewrites
    /// only the per-space index/quantization declarations while every other
    /// space parameter stays immutable; readers take the lock for one lookup.
    spaces: RwLock<BTreeMap<String, NamedSpaceMeta>>,
    /// Stable space index, the key a point blob uses for each space. Derived
    /// from the declaration order, which `BTreeMap` keeps across restarts.
    space_order: BTreeMap<String, u16>,
    inner: Mutex<Inner>,
    wal: Wal,
    /// Engine-level storage tuning this collection was opened with.
    storage: StorageConfig,
    /// Engine-wide admission account, bound by the owning engine.
    memory_account: RwLock<Option<Arc<crate::engine::memory::MemoryAccount>>>,
    /// Admission cap enforced before any mutation is logged.
    max_points: Option<u64>,
    /// Soft byte quota (warn only).
    soft_bytes: Option<u64>,
    /// Hard byte quota (reject growth).
    max_bytes: Option<u64>,
    /// Cached quota inputs derived from `Inner` so lock-free quota reads from
    /// the WAL/apply path never need to acquire the point lock (re-entrant
    /// calls while that lock is held would deadlock).
    payload_resident_bytes: AtomicU64,
    payload_index_bytes: AtomicU64,
    norms_bytes: AtomicU64,
    /// Serializes WAL append, in-memory apply and checkpoint/truncate.
    gate: Mutex<()>,
    /// Time spent waiting for the checkpoint gate, in microseconds.
    checkpoint_gate_wait_us: AtomicU64,
    /// Last maintenance failure reported by a background job.
    maintenance_error: Mutex<Option<String>>,
    /// Maintenance failures observed on this handle. Clearing the message
    /// keeps the count and timestamp so flapping stays visible.
    maintenance_error_count: AtomicU64,
    /// Unix millis of the last maintenance failure, 0 when none observed.
    last_maintenance_error_unix_ms: AtomicU64,
    /// Operational counters for the exact-scan path.
    metrics: Metrics,
    /// Published data generation. Its lsn bounds WAL replay.
    generation: RwLock<Generation>,
    /// Segmented append-only vector bytes, one column per space.
    blobs: ArcSwap<BTreeMap<String, Arc<SegmentedBlobs>>>,
    /// Segmented append-only JSON payload bytes.
    payloads: ArcSwap<SegmentedBlobs>,
    /// Sparse postings per space, keyed by space name. Dense and multi spaces
    /// have no entry.
    postings: ArcSwap<HashMap<String, Arc<Postings>>>,
    /// Per-space ANN indexes for dense spaces that declare an ANN tier. Spaces
    /// on Flat or non-dense kinds have no entry and use exact scan. Swapped as
    /// a whole on compaction so readers never see a half-rebuilt set.
    ann: ArcSwap<BTreeMap<String, Arc<SpaceAnn>>>,
    /// Per-space Multi-vector arenas. Dense and sparse spaces have no entry.
    /// Holds flattened sub-vectors plus per-point `{offset,count,capacity}`
    /// records so updates reuse capacity in place. Swapped as a whole on
    /// compaction so a query sees one consistent set of mappings.
    multi: ArcSwap<BTreeMap<String, Arc<MultiArena>>>,
    /// Per-space element storage type and its affine parameters. Dense spaces
    /// may use f16/uint8/binary; sparse/multi stay f32.
    dtype_map: BTreeMap<
        String,
        (
            crate::types::VectorDataType,
            crate::storage::spaces_meta::DtypeParams,
        ),
    >,
}

impl NamedStore {
    /// Whether a generation publish left the in-memory switch unfinished.
    pub fn is_poisoned(&self) -> bool {
        self.generation_poisoned
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Per-space durability/health snapshot for operational diagnostics.
    /// Reads immutable handles plus a short lock of the in-memory state; no
    /// disk I/O. Water marks are bounded by the generation lsn.
    pub fn space_status(&self) -> std::collections::BTreeMap<String, crate::types::SpaceStatus> {
        let mut out = std::collections::BTreeMap::new();
        let lsn = self.generation.read().lsn();
        let inner = self.inner.lock();
        let len = inner.points.len() as u64;
        let live = inner.live_count;
        let garbage = if len == 0 {
            0.0
        } else {
            (len.saturating_sub(live)) as f64 / len as f64
        };
        let ann = self.ann.load();
        let postings = self.postings.load();
        let multi = self.multi.load();
        let spaces = self.spaces.read();
        for (name, meta) in spaces.iter() {
            let index = ann.get(name);
            let ann_trained = index.map(|index| index.is_trained()).unwrap_or(false);
            let (ann_needs_rebuild, ann_dirty) = match index {
                Some(index) => {
                    let rows = if index.is_trained() {
                        0
                    } else {
                        // An untrained space only needs a build if some live
                        // point actually carries it; stop at the first hit.
                        let space_idx = self.order_of(name);
                        u64::from(match space_idx {
                            Some(idx) => inner
                                .points
                                .iter()
                                .flatten()
                                .any(|p| p.blobs.contains_key(&idx)),
                            None => false,
                        })
                    };
                    (index.needs_rebuild(rows), index.dirty())
                }
                None => (false, false),
            };
            let postings_source = match meta.kind {
                crate::types::VectorKind::Sparse => postings
                    .get(name)
                    .map(|p| if p.was_restored() { "disk" } else { "rebuilt" })
                    .unwrap_or("none")
                    .to_string(),
                _ => "none".to_string(),
            };
            // Only Multi spaces have in-place overwrite; a growing sub-vector
            // list abandons the old arena region, which slot ratios cannot see.
            let (blob_garbage_bytes, blob_garbage_ratio) = multi
                .get(name)
                .map(|arena| (arena.garbage_bytes(), arena.garbage_ratio()))
                .unwrap_or((0, 0.0));
            out.insert(
                name.clone(),
                crate::types::SpaceStatus {
                    kind: meta.kind.as_name().to_string(),
                    persisted_lsn: lsn,
                    postings_source,
                    ann_trained,
                    ann_needs_rebuild,
                    ann_dirty,
                    quantization: self.quantization_state(name),
                    garbage_ratio: garbage,
                    blob_garbage_bytes,
                    blob_garbage_ratio,
                    live_count: live,
                },
            );
        }
        out
    }

    /// Quantization state string for one space, consumed by `space_status`.
    /// Codes live next to the space's graph, so the ANN map is the single
    /// source: `"off"` when the space declares none (or only declares an
    /// unsupported kind), `"ready"` when codes are built, `"partial"` when the
    /// space configured codes but the file is missing or stale.
    fn quantization_state(&self, space: &str) -> String {
        match self.ann.load().get(space) {
            Some(index) => index.quantization_state().to_string(),
            // No ANN tier: any declared quantization is inert, because only
            // graph traversal reads codes.
            None => "off".to_string(),
        }
    }

    fn ensure_not_poisoned(&self) -> Result<()> {
        if self.is_poisoned() {
            return Err(VectorSearchError::Internal(format!(
                "collection {} must be reopened after an interrupted generation publish",
                self.dir.display()
            )));
        }
        Ok(())
    }
}

impl std::fmt::Debug for NamedStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NamedStore")
            .field("dir", &self.dir)
            .field("spaces", &self.spaces.read().keys().collect::<Vec<_>>())
            .finish()
    }
}

impl NamedStore {
    /// Space index used inside point blobs and as the postings directory name.
    fn order_of(&self, space: &str) -> Option<u16> {
        self.space_order.get(space).copied()
    }

    /// Clone one space's metadata under a short lock. Tier updates swap whole
    /// entries, so a clone is never torn between an old index and a new
    /// quantization.
    fn space_meta(&self, space: &str) -> Option<NamedSpaceMeta> {
        self.spaces.read().get(space).cloned()
    }

    /// Name of a space index stored in a blob.
    fn space_at(&self, index: u16) -> Option<&str> {
        self.space_order
            .iter()
            .find_map(|(name, slot)| (*slot == index).then_some(name.as_str()))
    }

    /// Sparse spaces in declaration order, with their indices. Owned because
    /// the space map sits behind a lock; the caller only needs names.
    fn sparse_spaces(&self) -> Vec<(String, u16)> {
        let spaces = self.spaces.read();
        spaces
            .iter()
            .filter(|&(_, meta)| meta.kind == VectorKind::Sparse)
            .map(|(name, _)| (name.clone(), self.order_of(name).unwrap_or(0)))
            .collect()
    }

    /// Postings of one space, if it is sparse.
    fn postings_of(&self, space: &str) -> Option<Arc<Postings>> {
        self.postings.load_full().get(space).cloned()
    }

    /// Vector column of one space. The map is published atomically on
    /// compaction, so a single load is consistent for a whole query.
    pub(crate) fn space_blobs(&self, space: &str) -> Arc<SegmentedBlobs> {
        self.blobs
            .load_full()
            .get(space)
            .cloned()
            .unwrap_or_else(|| panic!("missing vector column for space {space}"))
    }

    /// Multi-vector arena of one space, if it is a Multi space. The map is
    /// published atomically on compaction, so a single load is consistent for
    /// a whole query.
    pub(crate) fn multi_of(&self, space: &str) -> Option<Arc<MultiArena>> {
        self.multi.load_full().get(space).cloned()
    }

    /// (arena byte length, offset record count) of one Multi space, for
    /// diagnostics and tests.
    #[allow(dead_code)]
    pub(crate) fn multi_stats(&self, space: &str) -> (u64, u64) {
        self.multi_of(space)
            .map_or((0, 0), |arena| (arena.len(), arena.slots()))
    }

    /// One current mapping per Multi space, for a whole query/restore pass.
    pub(crate) fn multi_maps(&self) -> std::collections::HashMap<String, Arc<memmap2::Mmap>> {
        self.multi
            .load_full()
            .iter()
            .filter_map(|(name, arena)| arena.map().map(|map| (name.clone(), map)))
            .collect()
    }
}
