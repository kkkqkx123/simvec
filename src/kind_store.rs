//! `KindStore` — sparse and multi-vector collections.
//!
//! Dense collections run through [`crate::storage::CollectionStore`] with its
//! fixed-slot `vectors.bin` and the HNSW/IVF/quantization pipeline. Sparse
//! and Multi (late-interaction) payloads do not fit that pipeline: their data
//! is variable length and neither kind uses ANN indexes or quantization.
//! This module hosts a self-contained exact-scan engine for those kinds:
//!
//! - slot table with an id -> slot directory ([`IdMap`], split by id type);
//! - point vectors and JSON payloads in append-only mmap blob files
//!   ([`PointBlobs`]), so a reopen maps the data instead of deserializing a
//!   full snapshot;
//! - sparse postings in persisted bucket files ([`Postings`]), so a reopen
//!   loads a term dictionary instead of rebuilding the inverted index;
//! - weighted dot / Euclid / Manhattan scoring for Sparse and exact MaxSim
//!   for Multi, straight out of the mappings;
//! - WAL-backed durability by replaying the shared `wal/` record format
//!   (`WalRecord::UpsertVectors` carries the named payload map).
//!
//! What stays on the heap is the *directory* — slot -> (blob handle, payload)
//! plus the sparse term dictionary and norm cache — not the vectors. Only the
//! postings written since the last checkpoint are staged in memory.
//!
//! Nothing in the read path may assume a blob or a posting is unique to a live
//! slot: deleting or overwriting a point only unlinks the bytes, and
//! compaction is what rewrites the files. Queries filter tombstoned slots,
//! which is also what makes stale postings harmless.

#[cfg(test)]
#[path = "kind_store_tests.rs"]
mod tests;

use std::collections::HashMap;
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
use crate::storage::{CollectionLock, Generation, IdMap, Wal};
use crate::types::{Payload, PointId, StorageConfig, VectorKind};

mod lifecycle;
mod read;
mod score;
mod state;
mod write;

pub(crate) use self::score::apply_idf_weights;
pub(crate) use self::score::prefer_posting_scan;
#[allow(unused_imports)]
pub(crate) use self::score::score_view;
pub(crate) use self::score::score_view_with_norm;
pub(crate) use self::score::sparse_candidate_scores_pruned;
#[allow(unused_imports)]
pub(crate) use self::score::truncate_topk;
pub(crate) use self::score::TopKCollector;
pub(crate) use self::score::MultiQueryScorer;
pub use self::write::kind_upsert_record;

/// One live point of a Sparse/Multi collection.
#[derive(Debug, Clone)]
struct KindPoint {
    id: PointId,
    /// Handle to the vector bytes in `points.bin`.
    blob: BlobRef,
    payload: Option<Payload>,
    /// Serialized JSON size of `payload` (0 when absent), kept current across
    /// checkpoints so quota accounting sees uncheckpointed payload bytes.
    payload_bytes: u64,
    /// Handle to the committed JSON bytes in `payloads.bin`. `None` means the
    /// in-memory payload has changed since the last checkpoint.
    payload_blob: Option<BlobRef>,
}

impl KindPoint {
    fn payload_len(payload: Option<&Payload>) -> u64 {
        payload.map_or(0, |payload| {
            serde_json::to_vec(payload)
                .map(|bytes| bytes.len() as u64)
                .unwrap_or(0)
        })
    }

    fn replace_payload(&mut self, payload: Option<Payload>) -> i64 {
        let old = self.payload_bytes;
        self.payload = payload;
        self.payload_blob = None;
        self.payload_bytes = Self::payload_len(self.payload.as_ref());
        self.payload_bytes as i64 - old as i64
    }

    fn touch_payload(&mut self) -> i64 {
        let old = self.payload_bytes;
        self.payload_blob = None;
        self.payload_bytes = Self::payload_len(self.payload.as_ref());
        self.payload_bytes as i64 - old as i64
    }
}

/// In-memory mutable state of a kind collection.
#[derive(Debug, Default)]
struct Inner {
    /// Slot-indexed live points; `None` marks a tombstoned slot.
    points: Vec<Option<KindPoint>>,
    /// Point id -> live slot directory.
    reverse: IdMap,
    /// Cached L2 norm of each live sparse vector, indexed by slot. One `f32`
    /// per sparse slot, restored from the snapshot so scoring never has to
    /// read a blob at open.
    norms: HashMap<u32, f32>,
    /// Derived payload field indexes, keyed by global slot. Definitions are
    /// persisted in `payload_indexes.json`; contents are rebuilt from the
    /// authoritative payload stream on open and after compaction.
    payload_indexes: crate::storage::PayloadIndexManager,
    /// Sum of `payload_bytes` over live points (current serialized payloads,
    /// including ones not yet appended to `payloads.bin`).
    resident_payload_bytes: u64,
    next_lsn: u64,
    live_count: u64,
}

/// A single opened Sparse or Multi collection.
pub struct KindStore {
    dir: PathBuf,
    _dir_lock: CollectionLock,
    generation_poisoned: AtomicBool,
    name: String,
    kind: VectorKind,
    /// Dense dimension / sparse vocabulary bound / multi sub-vector dimension.
    dim: usize,
    /// Per-point sub-vector cap for Multi collections; `0` for Sparse.
    max_vectors_per_point: usize,
    distance: crate::types::DistanceMetric,
    /// Element storage type of dense vectors and its affine parameters.
    dtype: crate::types::VectorDataType,
    dtype_params: crate::storage::spaces_meta::DtypeParams,
    /// Sparse query-weight modifier (None/Idf); `None` for Multi.
    modifier: crate::types::SparseModifier,
    /// Sparse posting-weight datatype (F32/F16/Uint8); F32 for Dense/Multi.
    sparse_datatype: crate::types::VectorDataType,
    /// Sparse term-dictionary tier; `MutableRam` for Dense/Multi.
    sparse_index_type: crate::types::SparseIndexType,
    /// Affine params for `Uint8` sparse posting weights.
    sparse_dtype_params: crate::types::SparseDtypeParams,
    /// Sparse full-scan threshold; `None` uses the engine default.
    sparse_full_scan_threshold: Option<usize>,
    /// Requested memory placement; `None` follows the engine default.
    memory: Option<crate::types::Memory>,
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
    /// Segmented append-only vector bytes (`spaces/<space>/segments/<start>/points.bin`).
    blobs: ArcSwap<SegmentedBlobs>,
    /// Segmented append-only JSON payload bytes.
    payloads: ArcSwap<SegmentedBlobs>,
    /// Persisted sparse postings (`postings/`).
    postings: ArcSwap<Postings>,
    /// Multi-vector arena: flattened sub-vectors plus per-point offsets.
    /// `None` for sparse collections.
    multi: ArcSwap<Option<Arc<MultiArena>>>,
}

impl KindStore {
    /// Whether a generation publish left the in-memory switch unfinished.
    pub fn is_poisoned(&self) -> bool {
        self.generation_poisoned
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Single-space durability/health snapshot for operational diagnostics.
    /// A kind collection holds exactly one implicit space, keyed by
    /// its kind name. No disk I/O; water marks bounded by generation lsn.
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
        let postings_source = match self.kind {
            crate::types::VectorKind::Sparse => {
                if self.postings.load().was_restored() {
                    "disk"
                } else {
                    "rebuilt"
                }
            }
            _ => "none",
        }
        .to_string();
        let (blob_garbage_bytes, blob_garbage_ratio) = self
            .multi()
            .map(|arena| (arena.garbage_bytes(), arena.garbage_ratio()))
            .unwrap_or((0, 0.0));
        out.insert(
            self.kind.as_name().to_string(),
            crate::types::SpaceStatus {
                kind: self.kind.as_name().to_string(),
                persisted_lsn: lsn,
                postings_source,
                // kind collections (sparse/multi) never publish an ANN graph.
                ann_trained: false,
                ann_needs_rebuild: false,
                ann_dirty: false,
                quantization: "off".to_string(),
                garbage_ratio: garbage,
                blob_garbage_bytes,
                blob_garbage_ratio,
                live_count: live,
            },
        );
        out
    }

    /// (bytes, offset records) of the multi arena, for diagnostics/tests.
    #[allow(dead_code)]
    pub(crate) fn multi_stats(&self) -> (u64, u64) {
        self.multi()
            .map_or((0, 0), |arena| (arena.len(), arena.slots()))
    }

    pub(crate) fn multi(&self) -> Option<Arc<MultiArena>> {
        self.multi.load_full().as_ref().clone()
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

impl std::fmt::Debug for KindStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KindStore")
            .field("dir", &self.dir)
            .field("kind", &self.kind)
            .field("vector_size", &self.dim)
            .finish()
    }
}

/// Checkpointed live point. Slot ids stay stable across snapshots so the
/// slot-addressed payload records in the WAL remain valid; the vector itself
/// is referenced (`blob`), never inlined.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct KindSnapshotPoint {
    slot: u32,
    id: String,
    blob: BlobRef,
    /// Handle into `payloads.bin`, not an inlined JSON string.
    payload: Option<BlobRef>,
    /// Sparse L2 norm, so a reopen needs no blob reads to score.
    #[serde(default)]
    norm: Option<f32>,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct KindSnapshot {
    lsn: u64,
    /// Length of `points.bin` this snapshot describes; `PointBlobs::open`
    /// drops anything beyond it.
    blobs_len: u64,
    /// Number of offset records in the multi arena (0 for sparse).
    #[serde(default)]
    arena_slots: u64,
    /// Length of `payloads.bin` this snapshot describes.
    payloads_len: u64,
    points: Vec<KindSnapshotPoint>,
}

/// Persisted per-collection metadata (`kind.bin`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct KindMeta {
    collection: String,
    kind: VectorKind,
    vector_size: usize,
    distance: crate::types::DistanceMetric,
    /// Sub-vector cap for Multi collections; `0` for Sparse.
    max_vectors_per_point: usize,
    /// Admission cap mirrored from the collection configuration.
    #[serde(default)]
    max_points: Option<u64>,
    #[serde(default)]
    soft_bytes: Option<u64>,
    #[serde(default)]
    max_bytes: Option<u64>,
}
