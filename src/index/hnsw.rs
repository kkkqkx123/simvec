//! HNSW graph index.
//!
//! Ported from the bundled pgvector 0.8.x reference implementation
//! (`ref/pgvector/src/hnsw*.c`) and adapted to this engine's slot/mmap
//! storage model:
//!
//! - Nodes are slots; vector values stay in `vectors.bin` and are read
//!   through mmap snapshots exactly like the IVF and exact-scan paths.
//! - The graph is a *derived* structure: it can be rebuilt from the live set
//!   at any time, so persistence is a pure open-latency optimization and any
//!   validation failure falls back to exact scan.
//! - Tombstoned slots remain navigable but are never returned, mirroring
//!   pgvector's treatment of dead tuples between DELETE and VACUUM; physical
//!   reclamation happens on compaction followed by a wholesale rebuild.
//! - Inserts are incremental (paper Algorithm 1): no global retraining and
//!   no drift maintenance. Overwriting an existing slot keeps its position
//!   in the graph; distances are always computed against the live vector in
//!   `vectors.bin`, so a stale position only costs recall until the next
//!   rebuild fixes the topology. Overwrites are counted
//!   ([`HnswIndex::overwrites_since_build`]) so the optional ratio-based
//!   rebuild policy (`HnswConfig::stale_rebuild_ratio`) can observe and
//!   react to staleness instead of waiting for a compaction.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use parking_lot::{Mutex, RwLock};

use crate::index::VectorAccess;
use crate::metrics::Metrics;
use crate::storage::TombstoneBits;
use crate::types::{DistanceMetric, HnswConfig};

use bitvec::prelude::*;

mod build;
mod frozen;
mod heal;
mod maintain;
mod persist;
mod remap;
mod search;

pub(crate) use frozen::FrozenHnsw;

/// Default cap on iterative-scan expansion rounds when a filtered search
/// comes up short and `HnswConfig::iterative_max_rounds` is unset.
pub(crate) const DEFAULT_ITERATIVE_MAX_ROUNDS: usize = 3;

/// Optional quantized traversal state for the HNSW search context. When
/// present, graph traversal distances are computed against quantized codes
/// (quantized graph traversal); the caller rescores the survivors
/// with exact vectors. The context carries only the code width, a code
/// snapshot and the preprocessed query, so searches never hold the quant
/// read lock across the graph walk and rebuilds are never blocked.
pub(crate) struct HnswQuantCtx<'a> {
    pub bytes_per_vector: usize,
    /// Base added to local graph ids when indexing this code snapshot.
    pub slot_base: u32,
    pub snapshot: &'a [Arc<memmap2::Mmap>],
    pub query: &'a crate::storage::quant::QuantQuery<'a>,
}

/// Column addressing for one segment's vectors: the mapped files plus the
/// width, base and encoding needed to resolve slots. Bundles the raw
/// arguments every dtype-based mutation entry point needs to build its
/// [`MmapVectorAccess`].
pub(crate) struct SegmentVectors<'a> {
    pub vectors: &'a [Arc<memmap2::Mmap>],
    pub segment_slots: u32,
    pub slot_base: u32,
    pub dtype: crate::storage::vectors::VectorDtypeMeta,
}

/// Vector source for an access-based index build: the resolver plus the
/// segment addressing every insert/connect call needs alongside it.
/// Complements [`SegmentVectors`] (raw columns) for callers that already
/// resolved their vectors into a [`VectorAccess`].
pub(crate) struct BuildAccess<'a> {
    pub access: &'a dyn VectorAccess,
    pub segment_slots: u32,
    pub slot_base: u32,
}

pub(crate) struct HnswSearchContext<'a> {
    /// Query vector for this search. Owned by the caller; every probe in
    /// the search scores candidates against this one slice.
    pub query: &'a [f32],
    pub tombstones: Option<&'a TombstoneBits>,
    /// Authoritative vector source for graph traversal. Dense collections
    /// pass an `MmapVectorAccess`; named dense spaces pass a blob-backed
    /// source so no duplicate vector file is needed.
    pub vectors: &'a dyn crate::index::VectorAccess,
    /// Kept for the quantized traversal path, which reads its own snapshot
    /// with the same segment width. Unused by the exact vector path.
    pub segment_slots: u32,
    /// Global slot added to this graph's local node ids.
    pub slot_base: u32,
    pub filter_mask: Option<&'a BitVec>,
    pub quant: Option<HnswQuantCtx<'a>>,
    /// Precomputed `|query|` for Cosine, computed once per search and reused
    /// for every visited candidate (`None` for other metrics or when the
    /// caller did not precompute). Quantized traversal ignores it.
    pub query_norm: Option<f32>,
}

/// Per-thread reusable working sets for the search hot path.
///
/// The visited set is a generation array sized to the node table: marking
/// compares the slot generation instead of clearing, so successive queries
/// pay no reset pass. Heaps, the discard buffer, and the neighbor copy
/// buffer are cleared but keep their capacity across queries on the same
/// thread.
#[derive(Default)]
struct HnswQueryScratch {
    visited_gen: Vec<u32>,
    current_gen: u32,
    candidates: std::collections::BinaryHeap<std::cmp::Reverse<Cand>>,
    results: std::collections::BinaryHeap<Cand>,
    discarded: Vec<Cand>,
    neighbors: Vec<u32>,
}

impl HnswQueryScratch {
    fn prepare(&mut self, node_count: usize) {
        if self.visited_gen.len() < node_count {
            self.visited_gen.resize(node_count, 0);
        }
        self.current_gen = self.current_gen.wrapping_add(1);
        if self.current_gen == 0 {
            self.visited_gen.fill(0);
            self.current_gen = 1;
        }
        self.candidates.clear();
        self.results.clear();
        self.discarded.clear();
    }

    #[inline]
    fn mark_visited(&mut self, slot: u32) -> bool {
        let idx = slot as usize;
        if idx >= self.visited_gen.len() {
            self.visited_gen.resize(idx + 1, 0);
        }
        if self.visited_gen[idx] == self.current_gen {
            return false;
        }
        self.visited_gen[idx] = self.current_gen;
        true
    }
}

thread_local! {
    static QUERY_SCRATCH: std::cell::RefCell<HnswQueryScratch> =
        std::cell::RefCell::new(HnswQueryScratch::default());
}

/// Per-thread reusable buffers for neighbor selection.
///
/// The sorted pool and the pruned spill keep capacity across inserts on the
/// same thread; only the returned selection (at most one layer cap) is
/// freshly allocated.
#[derive(Default)]
struct HnswSelectScratch {
    sorted: Vec<Cand>,
    pruned: Vec<Cand>,
}

thread_local! {
    static SELECT_SCRATCH: std::cell::RefCell<HnswSelectScratch> =
        std::cell::RefCell::new(HnswSelectScratch::default());
}

/// Per-thread buffers for the reverse-link overflow path. The pool and the
/// selection output are both bounded by the layer cap plus one, so these two
/// buffers cover every call on this thread. They stay separate from
/// `SELECT_SCRATCH` because the pool is still borrowed while the selection
/// runs, which borrows the select scratch in turn.
#[derive(Default)]
struct HnswLinkScratch {
    pool: Vec<Cand>,
    selected: Vec<Cand>,
}

thread_local! {
    static LINK_SCRATCH: std::cell::RefCell<HnswLinkScratch> =
        std::cell::RefCell::new(HnswLinkScratch::default());
}

/// Hard cap for generated levels. `ml = 1/ln(m)` makes higher levels
/// exponentially unlikely; the cap only guards pathological RNG draws
/// (pgvector caps by page geometry, which does not apply here).
pub(crate) const MAX_LEVEL: u8 = 32;

/// Minimum connections per layer (> 0), mirroring pgvector `HNSW_MIN_M`.
const MIN_M: usize = 2;

/// Deterministic splitmix64; seeded from the collection name and live count
/// so builds are reproducible across restarts (same property as the IVF
/// k-means seeding).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform sample from (0, 1): 53 mantissa bits, nudged off zero so the
    /// logarithm in the level draw stays finite.
    fn next_open01(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        if u == 0.0 {
            f64::EPSILON
        } else {
            u
        }
    }
}

/// Entry point of the layered graph.
#[derive(Debug, Clone, Copy)]
struct EntryPoint {
    slot: u32,
    level: u8,
}

/// One graph node. Immutable after creation except for the adjacency lists,
/// which sit behind per-layer locks so searches never block on the store
/// lock (same concurrency shape as the IVF per-list locks).
///
/// Mirrors pgvector's `HnswElementData.version` field: a 4-bit counter
/// (cycling 1–15) incremented on every adjacency mutation. Concurrent readers
/// can snapshot the version before and after loading a neighborhood; if the
/// version changed, the loaded adjacency may be stale and the read should be
/// retried or the search widened. This detects the same class of anomalies
/// that pgvector guards against during vacuum-initiated neighbor rewrites
/// under concurrent iterative scans.
struct Node {
    level: u8,
    /// Adjacency per layer; one locked list per layer `0..=level`.
    neighbors: Vec<RwLock<Vec<u32>>>,
    /// Inbound edges per layer, derived from `neighbors` at load time and
    /// maintained alongside every forward-list mutation. Deletion uses it
    /// to reach every node pointing at the removed slot, not just the ones
    /// reachable from the removed node's own adjacency.
    reverse: Vec<RwLock<Vec<u32>>>,
    /// Monotonic counter (wrapping, 4-bit effective range 1–15) incremented
    /// every time any layer's adjacency list is mutated. Readers snapshot this
    /// before and after loading neighbors to detect concurrent modifications.
    version: std::sync::atomic::AtomicU8,
}

impl Node {
    fn new(level: u8) -> Self {
        Self {
            level,
            neighbors: (0..=level).map(|_| RwLock::new(Vec::new())).collect(),
            reverse: (0..=level).map(|_| RwLock::new(Vec::new())).collect(),
            version: std::sync::atomic::AtomicU8::new(1),
        }
    }

    /// Adjacency of `lc`. Callers only reach layer `lc` through links created
    /// at that layer, so `lc <= level` holds by construction; the clamp keeps
    /// a corrupted link from panicking.
    fn layer(&self, lc: u8) -> &RwLock<Vec<u32>> {
        &self.neighbors[(lc as usize).min(self.neighbors.len() - 1)]
    }

    /// Inbound edges of `lc`. Locked separately from `layer`: the mutation
    /// order is always forward lock first, then reverse lock, while search
    /// never touches the reverse lists.
    fn reverse(&self, lc: u8) -> &RwLock<Vec<u32>> {
        &self.reverse[(lc as usize).min(self.reverse.len() - 1)]
    }

    /// Snapshot the current version. Callers comparing before/after versions
    /// detect any adjacency mutation that occurred between the two reads.
    fn version(&self) -> u8 {
        self.version.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Bump the version after an adjacency mutation. The wrapping u8 naturally
    /// cycles through 1–15 then wraps to 0 and is immediately bumped back to 1,
    /// matching pgvector's 4-bit cycling semantics.
    fn bump_version(&self) {
        use std::sync::atomic::Ordering;
        let old = self.version.load(Ordering::Relaxed);
        // Ensure version is never 0 (pgvector convention: 0 means invalid).
        let new = if old == 0 || old == u8::MAX {
            1
        } else {
            old.wrapping_add(1)
        };
        self.version.store(new, Ordering::Release);
    }
}

/// Internal (distance, slot) pair ordered by distance for the heaps below.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Cand {
    dist: f32,
    slot: u32,
}

/// Result of a single search_layer pass, containing both the live top-ef
/// candidates and the discarded candidates that were evicted from the live
/// set. Discarded candidates can be used to resume search in iterative scan.
struct SearchLayerResult {
    /// Top-ef live candidates, closest first.
    live: Vec<Cand>,
    /// Discarded candidates that were evicted from the live set during the
    /// search. May contain duplicates across iterative calls.
    discarded: Vec<Cand>,
    /// Distinct nodes touched by this pass (including tombstoned and
    /// non-matching ones); feeds the iterative-scan tuple budget.
    visited: usize,
    /// Adjacency lists decoded by this pass (one per popped frontier
    /// node). Counted locally with the pass so the one-shot query profiler
    /// can report it without any per-query cost on the normal path.
    decoded: usize,
}

/// Layer-0 beam counts for the one-shot query profiler: distinct nodes
/// touched (one distance evaluation each) and adjacency lists decoded.
/// Greedy upper-layer descent and the entry-point evaluation are excluded;
/// both are a handful of nodes next to the beam width.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HnswProbeStats {
    pub visited: usize,
    pub decoded: usize,
}

impl Eq for Cand {}

impl Ord for Cand {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then(self.slot.cmp(&other.slot))
    }
}

impl PartialOrd for Cand {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// In-memory HNSW index for one collection.
///
/// Incremental mutation paths run serialized under the store write lock.
/// Builds may instead run several workers over disjoint slot ranges against
/// one shared instance; that path relies on the per-layer/per-node locks,
/// the mutex-guarded RNG, and [`Self::promote_lock`] serializing entry-point
/// publication (see `insert`). Search paths take short locks and an atomic
/// entry-point load, so concurrent searches never block mutations beyond
/// individual list updates.
pub(crate) struct HnswIndex {
    dim: usize,
    metric: DistanceMetric,
    /// Maximum connections per layer above the ground layer.
    m: usize,
    /// Ground-layer cap: `2 * m`, mirroring pgvector `HnswGetLayerM`.
    max_neighbors_0: usize,
    /// Build-time candidate list size.
    ef_construct: usize,
    /// Default layer-0 search width when a query carries none.
    ef_search: usize,
    /// Level assignment factor `1 / ln(m)` from the paper.
    ml: f64,
    /// Slot-indexed node table; `None` marks slots absent from the graph.
    nodes: RwLock<Vec<Option<Arc<Node>>>>,
    entry: RwLock<Option<EntryPoint>>,
    rng: Mutex<SplitMix64>,
    /// Seed this instance was created with. Kept so a topology migration can
    /// rebuild the same deterministic level sequence instead of inventing a
    /// new one (the level draw is seeded from the collection name and row
    /// count, so a remapped graph must continue that sequence).
    seed: u64,
    /// Serializes entry-point publication during concurrent builds (the
    /// counterpart of pgvector's `entryLock`). Unlike pgvector no second
    /// reader-facing lock is needed: the new entry is fully linked before
    /// its pointer becomes visible, and readers either observe the previous
    /// entry (still valid) or the new one with complete adjacency lists.
    promote_lock: Mutex<()>,
    built_at_live_count: AtomicU64,
    /// Overwrite upserts observed since this instance was created (build or
    /// reload). Each overwrite keeps the node's old graph position, so this
    /// is a staleness proxy: combined with `built_at_live_count` it feeds
    /// `HnswConfig::stale_rebuild_ratio`. It resets when a persisted graph
    /// is reloaded, i.e. the baseline restarts with the process.
    overwrites_since_build: AtomicU64,
    /// Iterative-scan expansion round cap, resolved from
    /// `HnswConfig::iterative_max_rounds` at construction (baked in like the
    /// other graph parameters; changes take effect on the next rebuild).
    iterative_max_rounds: usize,
    /// Cumulative visited-node cap for iterative scans, from
    /// `HnswConfig::max_scan_tuples`. `None` = unbounded.
    max_scan_tuples: Option<u64>,
    /// Per-collection metrics sink for lock-contention and version-reload
    /// diagnostics. Attached by the store after construction; `None` in
    /// standalone builds (benches, tests), which then record nothing.
    lock_metrics: Option<Arc<Metrics>>,
    /// Deleted nodes whose neighborhood was repaired locally instead of
    /// waiting for a segment rebuild. Diagnostic counters only.
    healed_nodes: AtomicU64,
    healed_edges: AtomicU64,
    /// Number of times inbound lists were rebuilt from forward adjacency.
    /// Load always derives inbound edges from the persisted forward lists;
    /// the counter makes that degradation visible.
    reverse_rebuilds: AtomicU64,
    /// Test-only: bump the version of the next visited node between the two
    /// version snapshots so the reload branch is deterministic rather than
    /// dependent on scheduler timing.
    #[cfg(test)]
    pub(super) inject_version_change: std::sync::atomic::AtomicBool,
}

impl HnswIndex {
    fn new(dim: usize, metric: DistanceMetric, config: &HnswConfig, seed: u64) -> Self {
        let m = config.m.max(MIN_M);
        Self {
            dim,
            metric,
            m,
            max_neighbors_0: m * 2,
            ef_construct: config.ef_construct.max(1),
            ef_search: config.ef_search.max(1),
            ml: 1.0 / (m as f64).ln(),
            nodes: RwLock::new(Vec::new()),
            entry: RwLock::new(None),
            rng: Mutex::new(SplitMix64::new(seed)),
            seed,
            promote_lock: Mutex::new(()),
            built_at_live_count: AtomicU64::new(0),
            overwrites_since_build: AtomicU64::new(0),
            iterative_max_rounds: config
                .iterative_max_rounds
                .unwrap_or(DEFAULT_ITERATIVE_MAX_ROUNDS)
                .max(1),
            max_scan_tuples: config.max_scan_tuples,
            lock_metrics: None,
            healed_nodes: AtomicU64::new(0),
            healed_edges: AtomicU64::new(0),
            reverse_rebuilds: AtomicU64::new(0),
            #[cfg(test)]
            inject_version_change: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Attach the owning collection's metrics sink. Called by the store
    /// right after construction, before the index is published.
    pub(crate) fn set_metrics(&mut self, metrics: Arc<Metrics>) {
        self.lock_metrics = Some(metrics);
    }

    /// Cap on iterative-scan expansion rounds for filtered searches.
    pub(crate) fn iterative_rounds(&self) -> usize {
        self.iterative_max_rounds
    }

    /// Cumulative visited-node cap for iterative scans.
    pub(crate) fn scan_tuple_budget(&self) -> Option<u64> {
        self.max_scan_tuples
    }

    pub(crate) fn node_count(&self) -> usize {
        self.nodes.read().iter().flatten().count()
    }

    /// Edges rewritten by local repair (test only). Used to prove a migration
    /// actually re-selected the neighborhoods it damaged.
    #[cfg(test)]
    pub(crate) fn healed_edges(&self) -> u64 {
        self.healed_edges.load(Ordering::Relaxed)
    }

    /// Structural self-check used by the topology-migration tests: every
    /// adjacency target must exist, lists must respect the layer cap and hold
    /// no duplicates, and the entry point must name a node of the same level.
    #[cfg(test)]
    pub(crate) fn topology_violation(&self) -> Option<String> {
        let nodes = self.nodes.read();
        for (slot, node) in nodes.iter().enumerate() {
            let Some(node) = node else { continue };
            for layer in 0..=node.level {
                let cap = self.layer_cap(layer);
                let list = node.layer(layer).read();
                if list.len() > cap {
                    return Some(format!(
                        "slot {slot} layer {layer}: degree {} over cap {cap}",
                        list.len()
                    ));
                }
                let mut seen = std::collections::HashSet::new();
                for &neighbor in list.iter() {
                    if nodes
                        .get(neighbor as usize)
                        .map(|node| node.is_none())
                        .unwrap_or(true)
                    {
                        return Some(format!(
                            "slot {slot} layer {layer}: dangling edge to {neighbor}"
                        ));
                    }
                    if !seen.insert(neighbor) {
                        return Some(format!(
                            "slot {slot} layer {layer}: duplicate edge to {neighbor}"
                        ));
                    }
                }
            }
        }
        let Some(entry) = *self.entry.read() else {
            return Some("no entry point".to_string());
        };
        match nodes
            .get(entry.slot as usize)
            .and_then(|node| node.as_ref())
        {
            None => Some(format!("entry slot {} is absent", entry.slot)),
            Some(node) if node.level != entry.level => Some(format!(
                "entry level {} does not match node level {}",
                entry.level, node.level
            )),
            Some(_) => None,
        }
    }

    /// Node ids this graph currently holds, ascending. Used to prove a
    /// topology migration covers exactly the caller's row set before its row
    /// hash is published.
    pub(crate) fn node_slots(&self) -> Vec<u32> {
        self.nodes
            .read()
            .iter()
            .enumerate()
            .filter_map(|(slot, node)| node.as_ref().map(|_| slot as u32))
            .collect()
    }

    pub(crate) fn built_at_live_count(&self) -> u64 {
        self.built_at_live_count.load(Ordering::Relaxed)
    }

    /// Overwrite upserts observed since this instance was built or reloaded.
    pub(crate) fn overwrites_since_build(&self) -> u64 {
        self.overwrites_since_build.load(Ordering::Relaxed)
    }

    /// Count an overwrite that keeps its graph position. Extracted so the
    /// resident serving path shares the heap path's staleness accounting
    /// without running a redundant re-insert.
    pub(crate) fn note_overwrite(&self) {
        self.overwrites_since_build.fetch_add(1, Ordering::Relaxed);
    }

    /// Carry observed overwrite staleness across a serving repair rebuild.
    /// A fresh full build starts from zero; an incremental repair that
    /// absorbed pending slots keeps the metric observable so the optional
    /// stale-ratio policy can still schedule a clean rebuild.
    pub(crate) fn add_overwrites(&self, count: u64) {
        self.overwrites_since_build.fetch_add(count, Ordering::Relaxed);
    }

    /// Reflect inbound edges after a forward adjacency replacement. The
    /// caller has already published `new` into the forward list; this keeps
    /// the reverse sets in sync and bumps the version only once both sides
    /// of the adjacency change are complete.
    pub(super) fn record_neighbor_change(&self, from: u32, layer: u8, old: &[u32], new: &[u32]) {
        if old == new {
            return;
        }
        for &target in old {
            if new.contains(&target) {
                continue;
            }
            if let Some(node) = self.node(target) {
                let mut inbound = node.reverse(layer).write();
                inbound.retain(|&source| source != from);
            }
        }
        for &target in new {
            if old.contains(&target) {
                continue;
            }
            if let Some(node) = self.node(target) {
                let mut inbound = node.reverse(layer).write();
                if !inbound.contains(&from) {
                    inbound.push(from);
                }
            }
        }
        if let Some(node) = self.node(from) {
            node.bump_version();
        }
    }

    /// Derive every inbound list from persisted forward adjacency. Forward
    /// links are the authority; an inconsistent stored inbound set is never
    /// trusted.
    pub(super) fn rebuild_reverse(&self) {
        let nodes = self.nodes.read();
        for node in nodes.iter().flatten() {
            for list in &node.reverse {
                list.write().clear();
            }
        }
        for (slot, node) in nodes.iter().enumerate() {
            let Some(node) = node else { continue };
            for (layer, list) in node.neighbors.iter().enumerate() {
                for &target in list.read().iter() {
                    if let Some(peer) = nodes.get(target as usize).and_then(|n| n.as_ref()) {
                        let mut inbound = peer.reverse(layer as u8).write();
                        if !inbound.contains(&(slot as u32)) {
                            inbound.push(slot as u32);
                        }
                    }
                }
            }
        }
        self.reverse_rebuilds.fetch_add(1, Ordering::Relaxed);
        drop(nodes);
    }

    pub(crate) fn default_ef(&self) -> usize {
        self.ef_search
    }

    /// Maximum connections per layer above the ground layer.
    pub(crate) fn m(&self) -> usize {
        self.m
    }

    /// Build-time candidate list size.
    pub(crate) fn ef_construct(&self) -> usize {
        self.ef_construct
    }

    fn layer_cap(&self, lc: u8) -> usize {
        if lc == 0 {
            self.max_neighbors_0
        } else {
            self.m
        }
    }

    fn node(&self, slot: u32) -> Option<Arc<Node>> {
        self.nodes.read().get(slot as usize).cloned().flatten()
    }

    /// Internal distance under this graph's metric. Production paths resolve
    /// vectors through [`crate::index::VectorAccess`] instead, so this only
    /// serves tests that reason about raw slices.
    #[cfg(test)]
    fn distance(&self, a: &[f32], b: &[f32]) -> f32 {
        crate::distance::distance(self.metric, a, b)
    }
}

#[cfg(test)]
mod tests;
