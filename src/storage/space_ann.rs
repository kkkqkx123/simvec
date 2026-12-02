//! Per-space ANN index for named dense spaces.
//!
//! Each dense space that declares an ANN tier owns an independent HNSW graph
//! under `spaces/<space>/ann/`. The graph is a *derived* structure: it stores
//! only topology (levels, adjacency, entry point), and reads vectors from the
//! space's **authoritative** columnar blob store at build and probe time via
//! [`VectorAccess`]. There is deliberately no `ann/vectors.bin` copy:
//! a missing, corrupt or untrained graph falls back to exact scan and never
//! affects correctness or other spaces.
//!
//! The graph's node ids are the collection's global slots (built with
//! `slot_base = 0`), so a probe result is directly usable as a slot into the
//! owning `NamedStore` after a liveness/filter check.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use arc_swap::ArcSwap;

use crate::error::Result;
use crate::index::hnsw::{HnswQuantCtx, HnswSearchContext};
use crate::index::persist::{load_hnsw_at, save_hnsw_at};
use crate::index::VectorAccess;
use crate::types::{DistanceMetric, HnswConfig, IndexConfig};

use super::space_quant::SpaceQuant;
use super::spaces_meta;

const ANN_DIR: &str = "ann";
const HNSW_FILE: &str = "hnsw.bin";
/// Sidecar recording which row set the persisted graph covers. Kept out of
/// `hnsw.bin` so the shared dense-segment format stays untouched.
const ROWS_FILE: &str = "rows.bin";

/// `rows_hash` = slot-set hash the graph covers, `rows` = live row count at
/// that build. Both are hints: a mismatch only costs a rebuild.
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
struct RowsState {
    #[serde(default)]
    rows_hash: u64,
    #[serde(default)]
    rows: u64,
}

/// One dense space's optional ANN index.
pub(crate) struct SpaceAnn {
    space: String,
    dim: usize,
    metric: DistanceMetric,
    config: HnswConfig,
    ann_dir: PathBuf,
    /// Optional per-space quantized codes. Training/encoding happens at a
    /// checkpoint; traversal uses them when ready and falls back to exact
    /// vector distances otherwise. Only populated when the space configures
    /// quantization *and* declares HNSW — codes are meaningless for an exact
    /// scan.
    quant: Option<Arc<SpaceQuant>>,
    index: ArcSwap<Option<HnswIndex>>,
    /// Hash of the slot set the published graph covers, maintained
    /// incrementally (`insert_point` adds, `delete_point` subtracts) so a
    /// checkpoint can tell whether the graph still matches the authoritative
    /// rows without hashing every vector. `0` means "unknown".
    graph_hash: AtomicU64,
    /// `graph_hash` value that was durable when `hnsw.bin` was last written.
    /// `graph_hash != persisted_hash` is exactly "the graph changed after its
    /// last durable write".
    persisted_hash: AtomicU64,
    /// Live rows the graph was last *built* from (0 for a graph built by an
    /// older version, which then triggers one rebuild).
    built_rows: AtomicU64,
    /// Slots inserted since the last full build. Used to force an occasional
    /// rebuild: incremental linking never re-routes existing neighbours, so a
    /// graph that grew a lot offers worse paths than a fresh one.
    inserted_since_build: AtomicU64,
}

use crate::index::HnswIndex;

#[cfg(test)]
thread_local! {
    /// Full graph builds (`HnswIndex::build_from_access`) on this thread.
    /// Topology migration must keep this at zero for a compaction, which is
    /// the whole point of `remap_into`. Thread-local so parallel tests cannot
    /// interfere.
    static GRAPH_BUILDS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn graph_build_count() -> u64 {
    GRAPH_BUILDS.with(|cell| cell.get())
}

#[cfg(test)]
pub(crate) fn reset_graph_build_count() {
    GRAPH_BUILDS.with(|cell| cell.set(0));
}

/// Hash contribution of one slot. Hash **the slot id only**, not the vector:
/// this store writes every vector change to a *new* slot (an upsert or patch
/// never mutates a live slot's vector), so the slot set captures every row
/// change while a delete can subtract without reading the vector it just
/// tombstoned. A future write path that mutates a slot in place must call
/// `mark_needs_rebuild` explicitly.
fn slot_hash(slot: u32) -> u64 {
    // splitmix-style finalizer: spreads consecutive slot ids over the 64-bit
    // space so summation does not degenerate into an ordered counter.
    let mut z = (u64::from(slot)).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Order-independent hash of a slot set: a plain wrapping sum, so the graph's
/// hash can be advanced one insert/delete at a time in O(1).
fn slots_hash(slots: &[u32]) -> u64 {
    slots
        .iter()
        .fold(0u64, |acc, slot| acc.wrapping_add(slot_hash(*slot)))
}

impl SpaceAnn {
    /// Extract the HNSW config from an index selection. Returns `None` for
    /// Flat (no ANN) and for IVF (handled by a future tier).
    pub(crate) fn hnsw_config(index: &IndexConfig) -> Option<HnswConfig> {
        match index {
            IndexConfig::Hnsw(config) => Some(config.clone()),
            _ => None,
        }
    }

    fn ann_dir(gen_dir: &Path, space: &str) -> PathBuf {
        spaces_meta::segment_dir(gen_dir, space, 0)
            .parent()
            .expect("segment dir has a parent")
            .parent()
            .expect("segments dir has a parent")
            .join(ANN_DIR)
    }

    /// Create an empty ANN index for a dense space. No vector file is created:
    /// all reads go through the caller-supplied authoritative source.
    pub(crate) fn create(
        gen_dir: &Path,
        space: &str,
        dim: usize,
        metric: DistanceMetric,
        config: HnswConfig,
        quantization: Option<&crate::types::QuantizationConfig>,
    ) -> Result<Self> {
        let ann_dir = Self::ann_dir(gen_dir, space);
        std::fs::create_dir_all(&ann_dir)?;
        // A fresh generation starts with no codes; capacity is grown on the
        // first build.
        let quant = match quantization.filter(|config| SpaceQuant::supports(config)) {
            Some(config) => Some(Arc::new(SpaceQuant::create(
                gen_dir, space, dim, metric, config, 0,
            )?)),
            None => None,
        };
        Ok(Self {
            space: space.to_string(),
            dim,
            metric,
            config,
            ann_dir,
            quant,
            index: ArcSwap::from_pointee(None),
            graph_hash: AtomicU64::new(0),
            persisted_hash: AtomicU64::new(0),
            built_rows: AtomicU64::new(0),
            inserted_since_build: AtomicU64::new(0),
        })
    }

    /// Open an ANN index, loading a persisted graph if present and valid.
    /// Any failure leaves the index untrained (exact-scan fallback).
    pub(crate) fn open(
        gen_dir: &Path,
        space: &str,
        dim: usize,
        metric: DistanceMetric,
        config: HnswConfig,
        quantization: Option<&crate::types::QuantizationConfig>,
        capacity: u64,
    ) -> Result<Self> {
        let ann_dir = Self::ann_dir(gen_dir, space);
        std::fs::create_dir_all(&ann_dir)?;
        let index = match load_hnsw_at(&ann_dir.join(HNSW_FILE)) {
            Ok(Some(data)) => HnswIndex::from_persisted(data, &config).ok(),
            _ => None,
        };
        // Only trust the sidecar when a graph was actually loaded; otherwise
        // the hashes would claim rows that no graph covers.
        let rows = if index.is_some() {
            Self::load_rows_state(&ann_dir)
        } else {
            RowsState::default()
        };
        let quant = match quantization.filter(|config| SpaceQuant::supports(config)) {
            // Missing, short or corrupt codes are recreated empty rather than
            // dropped: keeping the store means the next checkpoint rebuilds
            // them, while dropping it would disable quantization for the whole
            // generation.
            Some(config) => Some(Arc::new(
                match SpaceQuant::open(gen_dir, space, dim, metric, config, capacity)? {
                    Some(open) => open,
                    None => SpaceQuant::create(gen_dir, space, dim, metric, config, capacity)?,
                },
            )),
            None => None,
        };
        Ok(Self {
            space: space.to_string(),
            dim,
            metric,
            config,
            ann_dir,
            quant,
            index: ArcSwap::from_pointee(index),
            // The row set a durable graph covers is stored next to it, so a
            // reopen does not have to rebuild once to learn it. A missing or
            // unreadable sidecar leaves 0 = unknown, which forces one rebuild.
            graph_hash: AtomicU64::new(rows.rows_hash),
            persisted_hash: AtomicU64::new(rows.rows_hash),
            built_rows: AtomicU64::new(rows.rows),
            inserted_since_build: AtomicU64::new(0),
        })
    }

    /// Full rebuild from an authoritative vector source. `slots` are global
    /// slots; `access` resolves them. The graph is published atomically only
    /// after its topology is durable.
    pub(crate) fn rebuild_from_access(
        &self,
        slots: &[u32],
        access: &dyn VectorAccess,
    ) -> Result<()> {
        if slots.is_empty() {
            self.index.store(Arc::new(None));
            self.graph_hash.store(0, Ordering::Release);
            self.persisted_hash.store(0, Ordering::Release);
            self.built_rows.store(0, Ordering::Release);
            self.inserted_since_build.store(0, Ordering::Release);
            return Ok(());
        }
        let rows_hash = slots_hash(slots);
        let trained = self.index.load().is_some();
        let graph_hash = self.graph_hash.load(Ordering::Acquire);
        let persisted_hash = self.persisted_hash.load(Ordering::Acquire);
        let built_rows = self.built_rows.load(Ordering::Acquire);
        let inserted = self.inserted_since_build.load(Ordering::Acquire);
        // A graph that grew a lot through incremental inserts has worse paths
        // than a freshly built one (incremental linking never re-routes
        // existing neighbours), so it is rebuilt even though it is current.
        let overgrown = inserted >= 256 && inserted.saturating_mul(4) > built_rows.max(1);
        let graph_current = trained && graph_hash != 0 && graph_hash == rows_hash && !overgrown;
        if graph_current {
            // The topology already reflects the authoritative rows. Only the
            // file may be stale: persist it instead of rebuilding. This is the
            // whole point of maintaining the graph incrementally at write time.
            if persisted_hash != rows_hash {
                self.save_topology(rows_hash, slots.len() as u64)?;
            }
            self.rebuild_quant_if_needed(slots, access)?;
            return Ok(());
        }
        #[cfg(test)]
        GRAPH_BUILDS.with(|cell| cell.set(cell.get() + 1));
        let built = HnswIndex::build_from_access(
            &self.space,
            self.dim,
            self.metric,
            slots,
            access,
            u32::MAX, // segment width irrelevant: named sources have no quant
            0,        // slot_base: graph node ids are global slots
            None,
            &self.config,
        )?;
        self.index.store(Arc::new(Some(built)));
        self.built_rows.store(slots.len() as u64, Ordering::Release);
        self.inserted_since_build.store(0, Ordering::Release);
        self.save_topology(rows_hash, slots.len() as u64)?;
        // The graph was just rebuilt from the authoritative rows, so the codes
        // are rebuilt in the same pass: a traversal over a fresh graph with
        // stale codes would silently lose recall.
        self.rebuild_quant_if_needed(slots, access)?;
        Ok(())
    }

    /// Ensure the space's quantized codes cover `slots`. A no-op when the
    /// space has no codes or they already cover the live row count.
    ///
    /// Called from a checkpoint only, where the slot set is stable and the
    /// full encode pass is affordable; the write path keeps codes current one
    /// slot at a time in [`SpaceAnn::insert_point`].
    fn rebuild_quant_if_needed(&self, slots: &[u32], access: &dyn VectorAccess) -> Result<()> {
        let Some(quant) = self.quant.as_ref() else {
            return Ok(());
        };
        if quant.covers(slots.len() as u64) {
            return Ok(());
        }
        quant.rebuild(slots, access)
    }

    /// Migrate the published graph onto `slots` — the *new* generation's live
    /// slots for this space — using `old_to_new`, without rebuilding topology.
    ///
    /// `access` resolves **old** slots: the caller runs this while the old
    /// generation is still published, so distances are computed against the
    /// authoritative column that is about to be replaced (the bytes are
    /// identical, only the slot numbering moves).
    ///
    /// Returns `None` whenever the migration cannot be trusted — untrained
    /// graph, unmappable entry point, or a migrated node set that does not
    /// cover `slots` exactly — so the caller falls back to
    /// [`Self::rebuild_from_access`]. A migrated graph whose node set differed
    /// from `slots` would make the row hash claim rows it does not cover, which
    /// is exactly the failure mode the hash exists to prevent.
    pub(crate) fn remap_into(
        &self,
        slots: &[u32],
        old_to_new: &[Option<u32>],
        access: &dyn VectorAccess,
    ) -> Option<(HnswIndex, Vec<u32>)> {
        if slots.is_empty() {
            return None;
        }
        let guard = self.index.load_full();
        let index = guard.as_ref().as_ref()?;
        let remapped = match index.remap_topology(old_to_new, access) {
            Ok(Some(remapped)) => remapped,
            Ok(None) => return None,
            Err(error) => {
                tracing::warn!(
                    space = %self.space,
                    %error,
                    "hnsw topology migration failed; the space will be rebuilt instead"
                );
                return None;
            }
        };
        if remapped.index.node_slots() != slots {
            tracing::warn!(
                space = %self.space,
                nodes = remapped.index.node_count(),
                slots = slots.len(),
                "migrated graph does not cover the new row set; rebuilding"
            );
            return None;
        }
        Some((remapped.index, remapped.orphaned))
    }

    /// Publish a graph produced by [`Self::remap_into`] and record the row set
    /// it covers. `slots` must be the same slice passed to `remap_into`.
    pub(crate) fn adopt_remapped(&self, index: HnswIndex, slots: &[u32]) -> Result<()> {
        let rows_hash = slots_hash(slots);
        self.index.store(Arc::new(Some(index)));
        self.built_rows.store(slots.len() as u64, Ordering::Release);
        self.inserted_since_build.store(0, Ordering::Release);
        // `save_topology` also publishes `graph_hash`/`persisted_hash`, which
        // is what makes the following `rebuild_from_access` (issued by the
        // same compaction) a no-op for this space: the graph already covers
        // the authoritative rows, only the quantized codes may still lag.
        self.save_topology(rows_hash, slots.len() as u64)
    }

    /// Whether this space traverses quantized codes (observability + tests).
    pub(crate) fn quantization_state(&self) -> &'static str {
        match self.quant.as_ref() {
            Some(quant) => quant.state(),
            None => "off",
        }
    }

    /// Incrementally insert a point into an already-trained graph. `slot` is a
    /// global slot; `vector`/`access` come from the authoritative column.
    /// Marks the topology dirty so checkpoint persists it. A no-op when the
    /// graph is not trained — checkpoint then performs a full build.
    pub(crate) fn insert_point(&self, slot: u32, vector: &[f32], access: &dyn VectorAccess) {
        // Codes track the graph slot by slot, so a traversal never sees a code
        // that does not exist for a live node. Best effort: a write failure
        // only degrades recall, and `rebuild_quant_if_needed` repairs it at the
        // next checkpoint.
        if let Some(quant) = self.quant.as_ref() {
            if quant.is_ready() {
                if let Err(error) = quant.write_vector(slot, vector) {
                    tracing::warn!(
                        space = %self.space,
                        slot,
                        error = %error,
                        "quantized code write failed; recall may drop until the next checkpoint"
                    );
                }
            }
        }
        let guard = self.index.load_full();
        let Some(index) = guard.as_ref() else {
            return;
        };
        index.insert_with_access(slot, vector, access, u32::MAX, 0);
        // Advance the row hash by exactly this slot, so the checkpoint can see
        // that the graph already covers the new row and skip the rebuild.
        self.graph_hash.fetch_add(slot_hash(slot), Ordering::AcqRel);
        self.inserted_since_build.fetch_add(1, Ordering::AcqRel);
        if self.graph_hash.load(Ordering::Acquire) == 0 {
            // Two additions cancelled out; treat the hash as unknown rather
            // than risk a false "current" verdict.
            self.graph_hash.store(u64::MAX, Ordering::Release);
        }
    }

    /// Replace an existing node's vector in place (K-3b): the slot is kept,
    /// its neighbours are rewired to the new vector, and the quantized code
    /// is rewritten. The row set is unchanged, so the graph hash is left
    /// untouched — a checkpoint can still publish this topology as current.
    pub(crate) fn replace_point(&self, slot: u32, vector: &[f32], access: &dyn VectorAccess) {
        if let Some(quant) = self.quant.as_ref() {
            if quant.is_ready() {
                if let Err(error) = quant.write_vector(slot, vector) {
                    tracing::warn!(
                        space = %self.space,
                        slot,
                        error = %error,
                        "quantized code write failed during replace; recall may drop until the next checkpoint"
                    );
                }
            }
        }
        let guard = self.index.load_full();
        let Some(index) = guard.as_ref() else {
            return;
        };
        index.replace_point_with_access(slot, vector, access, 0);
    }

    /// Incrementally repair the graph after `slot` becomes non-live.
    pub(crate) fn delete_point(&self, slot: u32, access: &dyn VectorAccess) {
        let guard = self.index.load_full();
        let Some(index) = guard.as_ref() else {
            return;
        };
        index.heal_deleted_with_access(slot, access, 0, |_| false);
        if let Some(quant) = self.quant.as_ref() {
            if quant.is_ready() {
                quant.note_deleted();
            }
        }
        self.graph_hash.fetch_sub(slot_hash(slot), Ordering::AcqRel);
    }

    /// Persist the current topology plus the row set it covers.
    ///
    /// `hnsw.bin` is written first and the sidecar second: an interruption
    /// leaves a valid graph with an older/absent row state, which costs one
    /// rebuild at the next checkpoint instead of ever claiming a stale graph
    /// is current.
    fn save_topology(&self, rows_hash: u64, rows: u64) -> Result<()> {
        let guard = self.index.load_full();
        let Some(index) = guard.as_ref() else {
            return Ok(());
        };
        save_hnsw_at(&self.ann_dir.join(HNSW_FILE), &index.to_persisted())?;
        crate::storage::snapshot::write(
            &self.ann_dir.join(ROWS_FILE),
            &RowsState { rows_hash, rows },
        )?;
        self.graph_hash.store(rows_hash, Ordering::Release);
        self.persisted_hash.store(rows_hash, Ordering::Release);
        Ok(())
    }

    fn load_rows_state(ann_dir: &Path) -> RowsState {
        crate::storage::snapshot::read::<RowsState>(&ann_dir.join(ROWS_FILE))
            .ok()
            .flatten()
            .unwrap_or_default()
    }

    /// Force a full rebuild at the next checkpoint. Used by paths that change
    /// authoritative rows without going through the incremental maintenance
    /// (WAL replay, snapshot restore).
    pub(crate) fn mark_needs_rebuild(&self) {
        self.graph_hash.store(u64::MAX, Ordering::Release);
    }

    /// Hash of the rows the published graph covers (`None` when unknown).
    #[cfg(test)]
    pub(crate) fn graph_hash(&self) -> Option<u64> {
        match self.graph_hash.load(Ordering::Acquire) {
            0 | u64::MAX => None,
            hash => Some(hash),
        }
    }

    /// Structural self-check of the published graph (test only).
    #[cfg(test)]
    pub(crate) fn topology_violation(&self) -> Option<String> {
        self.index
            .load()
            .as_ref()
            .as_ref()
            .and_then(|index| index.topology_violation())
    }

    /// Number of nodes currently held by the published graph (test only).
    /// Incremental inserts grow it; deletes heal adjacency but keep the node
    /// until compaction, so callers must not expect it to shrink on delete.
    #[cfg(test)]
    pub(crate) fn node_count(&self) -> usize {
        self.index
            .load()
            .as_ref()
            .as_ref()
            .map_or(0, |index| index.node_count())
    }

    /// Test-only: persist the current topology to exercise open/reopen paths.
    #[cfg(test)]
    pub(crate) fn persist(&self) -> Result<bool> {
        let rows_hash = self.graph_hash.load(Ordering::Acquire);
        let rows = self.built_rows.load(Ordering::Acquire);
        let guard = self.index.load_full();
        if guard.as_ref().is_none() {
            return Ok(false);
        }
        self.save_topology(rows_hash, rows)?;
        Ok(true)
    }

    /// Approximate kNN probe over an authoritative vector source. Returns
    /// `(output_score, global_slot)` pairs. An untrained index returns no
    /// candidates, which callers treat as a signal to fall back to exact scan.
    /// Quantized traversal applies when codes are ready; use `probe_exact`
    /// for a per-query ignore that must bypass the codes.
    pub(crate) fn probe(
        &self,
        query: &[f32],
        ef: usize,
        k: usize,
        access: &dyn VectorAccess,
        query_norm: Option<f32>,
    ) -> Result<Vec<(f32, u32)>> {
        self.probe_impl(query, ef, k, access, true, query_norm)
    }

    /// Same as `probe` with quantized traversal disabled: the graph walk
    /// decodes the authoritative column. Scores stay approximate either way —
    /// callers rescore every survivor exactly — so this only changes which
    /// slots are visited, never a returned score.
    pub(crate) fn probe_exact(
        &self,
        query: &[f32],
        ef: usize,
        k: usize,
        access: &dyn VectorAccess,
        query_norm: Option<f32>,
    ) -> Result<Vec<(f32, u32)>> {
        self.probe_impl(query, ef, k, access, false, query_norm)
    }

    fn probe_impl(
        &self,
        query: &[f32],
        ef: usize,
        k: usize,
        access: &dyn VectorAccess,
        use_quant: bool,
        query_norm: Option<f32>,
    ) -> Result<Vec<(f32, u32)>> {
        let guard = self.index.load_full();
        let Some(index) = guard.as_ref() else {
            return Ok(Vec::new());
        };
        // Quantized traversal when codes are ready: the graph walk compares
        // codes instead of decoding the authoritative column. Candidate scores
        // are discarded by the caller, which rescoring makes exact, so this
        // only affects which slots are visited.
        if use_quant {
            if let Some(quant) = self.quant.as_ref() {
                if let Some(result) = quant.with_query(query, |qctx| {
                    let ctx = HnswSearchContext {
                        tombstones: None,
                        vectors: access,
                        segment_slots: u32::MAX,
                        slot_base: 0,
                        filter_mask: None,
                        quant: Some(HnswQuantCtx {
                            bytes_per_vector: qctx.bytes_per_vector,
                            slot_base: qctx.slot_base,
                            snapshot: qctx.snapshot,
                            query: qctx.query,
                        }),
                        query_norm,
                    };
                    index.probe_candidates(query, ef, k, &ctx)
                })? {
                    return result;
                }
            }
        }
        let ctx = HnswSearchContext {
            tombstones: None,
            vectors: access,
            segment_slots: u32::MAX,
            slot_base: 0,
            filter_mask: None,
            quant: None,
            query_norm,
        };
        index.probe_candidates(query, ef, k, &ctx)
    }

    /// Whether a trained graph is available.
    pub(crate) fn is_trained(&self) -> bool {
        self.index.load().as_ref().is_some()
    }

    /// Whether the published graph changed after its last durable write.
    /// This is the incremental-maintenance signal: the topology is current,
    /// but `hnsw.bin` still holds the previous one.
    pub(crate) fn dirty(&self) -> bool {
        if !self.is_trained() {
            return false;
        }
        match (
            self.graph_hash.load(Ordering::Acquire),
            self.persisted_hash.load(Ordering::Acquire),
        ) {
            (0, _) | (u64::MAX, _) => false,
            (graph, persisted) => graph != persisted,
        }
    }

    /// Whether the graph must be *rebuilt* (not merely re-persisted) at the
    /// next checkpoint: a space with points but no trained graph, or a graph
    /// whose covered row set is unknown.
    pub(crate) fn needs_rebuild(&self, live_rows: u64) -> bool {
        if !self.is_trained() {
            return live_rows > 0;
        }
        matches!(self.graph_hash.load(Ordering::Acquire), 0 | u64::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::MmapVectorAccess;
    use memmap2::{Mmap, MmapOptions};
    use std::io::Write;

    const DIM: usize = 3;

    /// Build a shared f32 mmap source for the test rows.
    fn mmap_source(dir: &Path, rows: &[(u32, Vec<f32>)]) -> (Vec<Arc<Mmap>>, Vec<f32>) {
        mmap_source_dim(dir, rows, DIM)
    }

    /// Same as [`mmap_source`] with an explicit dimensionality.
    fn mmap_source_dim(
        dir: &Path,
        rows: &[(u32, Vec<f32>)],
        dim: usize,
    ) -> (Vec<Arc<Mmap>>, Vec<f32>) {
        let max_slot = rows.iter().map(|(s, _)| *s).max().unwrap_or(0) as usize;
        let mut flat = vec![0.0f32; (max_slot + 1) * dim];
        for (slot, vec) in rows {
            flat[(*slot as usize) * dim..(*slot as usize + 1) * dim].copy_from_slice(vec);
        }
        let path = dir.join("rows.bin");
        let mut f = std::fs::File::create(&path).unwrap();
        let bytes =
            unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4) };
        f.write_all(bytes).unwrap();
        drop(f);
        let f = std::fs::File::open(&path).unwrap();
        let mmap = unsafe { MmapOptions::new().map(&f).unwrap() };
        (vec![Arc::new(mmap)], flat)
    }

    fn rows(n: u32) -> Vec<(u32, Vec<f32>)> {
        (0..n).map(|i| (i, vec![i as f32, 0.0, 1.0])).collect()
    }

    #[test]
    fn rebuild_probe_and_reopen_without_vectors_file() {
        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let config = HnswConfig::default();
        let ann = SpaceAnn::create(
            &gen,
            "dense",
            DIM,
            DistanceMetric::Euclid,
            config.clone(),
            None,
        )
        .unwrap();
        let owned = rows(30);
        let (segments, _flat) = mmap_source(dir.path(), &owned);
        let access = MmapVectorAccess::new(&segments, 1 << 20, DIM);
        let slots: Vec<u32> = owned.iter().map(|(s, _)| *s).collect();
        ann.rebuild_from_access(&slots, &access).unwrap();
        assert!(ann.is_trained());

        // No vectors.bin anywhere under the space ANN dir.
        let ann_dir = SpaceAnn::ann_dir(&gen, "dense");
        assert!(!ann_dir.join("vectors.bin").exists());
        assert!(ann_dir.join("hnsw.bin").exists());

        let hits = ann.probe(&[0.0, 0.0, 1.0], 32, 5, &access, None).unwrap();
        assert!(!hits.is_empty());

        let reopened =
            SpaceAnn::open(&gen, "dense", DIM, DistanceMetric::Euclid, config, None, 40).unwrap();
        assert!(reopened.is_trained());
        let hits2 = reopened
            .probe(&[0.0, 0.0, 1.0], 32, 5, &access, None)
            .unwrap();
        assert!(!hits2.is_empty());
    }

    #[test]
    fn incremental_insert_and_delete_affect_probe() {
        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let ann = SpaceAnn::create(
            &gen,
            "dense",
            DIM,
            DistanceMetric::Euclid,
            HnswConfig::default(),
            None,
        )
        .unwrap();
        let owned = rows(40);
        let (segments, _flat) = mmap_source(dir.path(), &owned);
        let access = MmapVectorAccess::new(&segments, 1 << 20, DIM);
        let slots: Vec<u32> = owned.iter().map(|(s, _)| *s).collect();
        ann.rebuild_from_access(&slots[..30], &access).unwrap();
        assert!(
            ann.graph_hash().is_some(),
            "a rebuild establishes the row hash"
        );
        assert!(!ann.dirty(), "a rebuild persists what it built");

        // Insert slot 30 incrementally: the graph covers the new row, so it is
        // dirty (not yet durable) but does not need a rebuild.
        ann.insert_point(30, &owned[30].1, &access);
        assert!(ann.dirty(), "the topology outran its durable copy");
        assert!(
            !ann.needs_rebuild(31),
            "incremental inserts keep the graph current"
        );
        let hits = ann.probe(&[30.0, 0.0, 1.0], 64, 1, &access, None).unwrap();
        assert!(
            hits.iter().any(|(_, slot)| *slot == 30),
            "inserted point must be reachable"
        );

        // Persist + reload keeps the incrementally inserted point.
        ann.persist().unwrap();
        let reopened = SpaceAnn::open(
            &gen,
            "dense",
            DIM,
            DistanceMetric::Euclid,
            HnswConfig::default(),
            None,
            40,
        )
        .unwrap();
        let hits2 = reopened
            .probe(&[30.0, 0.0, 1.0], 64, 1, &access, None)
            .unwrap();
        assert!(
            hits2.iter().any(|(_, slot)| *slot == 30),
            "persisted insert must survive reopen"
        );
    }

    #[test]
    fn quantized_probe_takes_the_code_path() {
        use crate::storage::space_quant::{SpaceQuant, QUANTIZED_PROBES};

        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let owned = rows(40);
        let (segments, _flat) = mmap_source(dir.path(), &owned);
        let access = MmapVectorAccess::new(&segments, 1 << 20, DIM);
        let slots: Vec<u32> = owned.iter().map(|(slot, _)| *slot).collect();
        let quantization = crate::types::QuantizationConfig::scalar(0.99);
        let ann = SpaceAnn::create(
            &gen,
            "dense",
            DIM,
            DistanceMetric::Euclid,
            HnswConfig::default(),
            Some(&quantization),
        )
        .unwrap();
        assert_eq!(ann.quantization_state(), "partial", "no codes yet");
        ann.rebuild_from_access(&slots, &access).unwrap();
        assert_eq!(ann.quantization_state(), "ready");

        // Codes are usable and the probe routes through them.
        QUANTIZED_PROBES.store(0, Ordering::Relaxed);
        let hits = ann.probe(&[0.0, 0.0, 1.0], 32, 5, &access, None).unwrap();
        assert!(!hits.is_empty());
        assert!(
            QUANTIZED_PROBES.load(Ordering::Relaxed) > 0,
            "a ready code store must be used for traversal"
        );
        // And a probe without codes still works (exact fallback).
        let stale = SpaceQuant::open(
            &gen,
            "dense",
            DIM,
            DistanceMetric::Euclid,
            &quantization,
            40,
        )
        .unwrap()
        .expect("codes reopen");
        assert!(stale.is_ready());
    }

    #[test]
    fn slot_set_hash_is_order_independent_and_member_sensitive() {
        let a = [1u32, 2, 3];
        let b = [3u32, 1, 2];
        assert_eq!(slots_hash(&a), slots_hash(&b), "the hash is a plain sum");
        assert_ne!(slots_hash(&a), slots_hash(&[1u32, 2, 3, 4]));
        assert_ne!(slots_hash(&[1u32]), slots_hash(&[2u32]));
        assert_ne!(slot_hash(7), slot_hash(8));
    }

    /// A checkpoint whose only change came from incremental maintenance must
    /// re-persist the graph, not rebuild it.
    #[test]
    fn checkpoint_after_incremental_writes_persists_without_rebuilding() {
        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let ann = SpaceAnn::create(
            &gen,
            "dense",
            DIM,
            DistanceMetric::Euclid,
            HnswConfig::default(),
            None,
        )
        .unwrap();
        let owned = rows(60);
        let (segments, _flat) = mmap_source(dir.path(), &owned);
        let access = MmapVectorAccess::new(&segments, 1 << 20, DIM);
        let all: Vec<u32> = owned.iter().map(|(slot, _)| *slot).collect();
        ann.rebuild_from_access(&all[..40], &access).unwrap();
        let built = ann.index.load_full();

        // Two incremental inserts, then the checkpoint that follows them.
        ann.insert_point(40, &owned[40].1, &access);
        ann.insert_point(41, &owned[41].1, &access);
        assert!(ann.dirty());
        ann.rebuild_from_access(&all[..42], &access).unwrap();

        assert!(
            std::sync::Arc::ptr_eq(&built, &ann.index.load_full()),
            "the published graph must survive a checkpoint unchanged"
        );
        assert!(!ann.dirty(), "the checkpoint persisted the increments");
        assert_eq!(ann.graph_hash(), Some(slots_hash(&all[..42])));

        // A checkpoint with no writes at all is a complete no-op.
        ann.rebuild_from_access(&all[..42], &access).unwrap();
        assert!(std::sync::Arc::ptr_eq(&built, &ann.index.load_full()));

        // The persisted row state survives a reopen: no rebuild is needed just
        // because the process restarted.
        let reopened = SpaceAnn::open(
            &gen,
            "dense",
            DIM,
            DistanceMetric::Euclid,
            HnswConfig::default(),
            None,
            64,
        )
        .unwrap();
        assert!(reopened.is_trained());
        assert!(!reopened.dirty());
        assert_eq!(reopened.graph_hash(), Some(slots_hash(&all[..42])));
    }

    /// Rows that change behind the incremental path (the WAL-replay case) must
    /// force a rebuild instead of being mistaken for a current graph.
    #[test]
    fn rows_changed_behind_the_graph_force_a_rebuild() {
        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let ann = SpaceAnn::create(
            &gen,
            "dense",
            DIM,
            DistanceMetric::Euclid,
            HnswConfig::default(),
            None,
        )
        .unwrap();
        let owned = rows(40);
        let (segments, _flat) = mmap_source(dir.path(), &owned);
        let access = MmapVectorAccess::new(&segments, 1 << 20, DIM);
        let all: Vec<u32> = owned.iter().map(|(slot, _)| *slot).collect();
        ann.rebuild_from_access(&all[..20], &access).unwrap();
        let built = ann.index.load_full();
        assert_eq!(ann.node_count(), 20);

        // 20 more rows appeared without any incremental insert.
        ann.rebuild_from_access(&all, &access).unwrap();
        assert!(
            !std::sync::Arc::ptr_eq(&built, &ann.index.load_full()),
            "an out-of-band row change must rebuild"
        );
        assert_eq!(ann.node_count(), 40, "the rebuilt graph covers every row");

        // An explicit "unknown" marker (WAL replay) forces a rebuild too.
        let current = ann.index.load_full();
        ann.mark_needs_rebuild();
        assert!(ann.needs_rebuild(40));
        ann.rebuild_from_access(&all, &access).unwrap();
        assert!(!std::sync::Arc::ptr_eq(&current, &ann.index.load_full()));
        assert!(!ann.needs_rebuild(40));
    }

    // ---- topology migration (compaction) ------------------------------

    const RDIM: usize = 8;

    /// Deterministic splitmix output in [-0.5, 0.5); distinct per (row, dim).
    fn noise(seed: u64) -> f32 {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }

    /// Well-spread, collision-free rows so recall comparisons mean something.
    fn spread_rows(n: u32) -> Vec<(u32, Vec<f32>)> {
        (0..n)
            .map(|i| {
                (
                    i,
                    (0..RDIM)
                        .map(|d| noise(1_000_003 * i as u64 + d as u64))
                        .collect(),
                )
            })
            .collect()
    }

    fn probes(n: u32) -> Vec<Vec<f32>> {
        (0..n)
            .map(|i| {
                (0..RDIM)
                    .map(|d| noise(7_777_777 * (i as u64 + 1) + d as u64))
                    .collect()
            })
            .collect()
    }

    /// Exact top-`k` ids for `query` over `rows`, nearest first.
    fn brute_force(rows: &[(u32, Vec<f32>)], query: &[f32], k: usize) -> Vec<u32> {
        let mut scored: Vec<(f32, u32)> = rows
            .iter()
            .map(|(slot, v)| {
                (
                    crate::distance::distance(DistanceMetric::Cosine, query, v),
                    *slot,
                )
            })
            .collect();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        scored.into_iter().take(k).map(|(_, slot)| slot).collect()
    }

    /// Mean recall@k of `probe` against brute force.
    fn recall_at_k(
        ann: &SpaceAnn,
        queries: &[Vec<f32>],
        rows: &[(u32, Vec<f32>)],
        access: &dyn VectorAccess,
        k: usize,
    ) -> f64 {
        let mut total = 0.0;
        for query in queries {
            let truth = brute_force(rows, query, k);
            let hits: Vec<u32> = ann
                .probe(query, 200, k, access, None)
                .unwrap()
                .into_iter()
                .map(|(_, slot)| slot)
                .collect();
            let found = truth.iter().filter(|slot| hits.contains(slot)).count();
            total += found as f64 / k as f64;
        }
        total / queries.len() as f64
    }

    /// Simulate compaction: keep the rows selected by `keep` and pack them into
    /// a dense prefix. Returns `(old_to_new, new_slots, new_rows)` where
    /// `new_rows` is expressed in the *new* slot numbering.
    fn compaction_view(
        owned: &[(u32, Vec<f32>)],
        keep: impl Fn(usize) -> bool,
    ) -> (Vec<Option<u32>>, Vec<u32>, Vec<(u32, Vec<f32>)>) {
        let mut map = vec![None; owned.len()];
        let mut slots: Vec<u32> = Vec::new();
        let mut rows: Vec<(u32, Vec<f32>)> = Vec::new();
        for (old, (_, vector)) in owned.iter().enumerate() {
            if !keep(old) {
                continue;
            }
            let new = slots.len() as u32;
            map[old] = Some(new);
            slots.push(new);
            rows.push((new, vector.clone()));
        }
        (map, slots, rows)
    }

    #[test]
    fn remapped_graph_keeps_topology_and_has_no_dangling_edges() {
        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let ann = SpaceAnn::create(
            &gen,
            "dense",
            RDIM,
            DistanceMetric::Cosine,
            HnswConfig::default(),
            None,
        )
        .unwrap();
        let owned = spread_rows(400);
        let (segments, _) = mmap_source_dim(dir.path(), &owned, RDIM);
        let access = MmapVectorAccess::new(&segments, 1 << 20, RDIM);
        let all: Vec<u32> = owned.iter().map(|(slot, _)| *slot).collect();
        ann.rebuild_from_access(&all, &access).unwrap();
        let before = ann.index.load_full();
        let builds = graph_build_count();

        let (map, kept, kept_rows) = compaction_view(&owned, |old| old % 2 == 0);
        // The migrated graph must be produced without touching the builder.
        let (index, _orphaned) = ann.remap_into(&kept, &map, &access).unwrap();
        assert_eq!(
            graph_build_count(),
            builds,
            "a migration must not rebuild the graph"
        );
        assert_eq!(
            index.node_slots(),
            kept,
            "every surviving slot must be present exactly once"
        );
        ann.adopt_remapped(index, &kept).unwrap();

        assert!(
            !std::sync::Arc::ptr_eq(&before, &ann.index.load_full()),
            "the migrated graph must replace the old one"
        );
        assert_eq!(ann.node_count(), kept.len());
        assert_eq!(ann.graph_hash(), Some(slots_hash(&kept)));
        assert!(!ann.dirty(), "the migration persisted what it adopted");
        assert_eq!(
            ann.topology_violation(),
            None,
            "a migrated graph must stay structurally valid"
        );

        // The migrated graph must be usable through the new numbering.
        let new_dir = dir.path().join("new");
        std::fs::create_dir_all(&new_dir).unwrap();
        let (new_segments, _) = mmap_source_dim(&new_dir, &kept_rows, RDIM);
        let new_access = MmapVectorAccess::new(&new_segments, 1 << 20, RDIM);
        let hits = ann
            .probe(&kept_rows[3].1, 64, 5, &new_access, None)
            .unwrap();
        assert!(!hits.is_empty());
        assert_eq!(hits[0].1, 3, "the exact-match row must come back first");
    }

    #[test]
    fn remap_drops_edges_to_deleted_slots_and_repairs_them() {
        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let ann = SpaceAnn::create(
            &gen,
            "dense",
            RDIM,
            DistanceMetric::Cosine,
            HnswConfig::default(),
            None,
        )
        .unwrap();
        let owned = spread_rows(400);
        let (segments, _) = mmap_source_dim(dir.path(), &owned, RDIM);
        let access = MmapVectorAccess::new(&segments, 1 << 20, RDIM);
        let all: Vec<u32> = owned.iter().map(|(slot, _)| *slot).collect();
        ann.rebuild_from_access(&all, &access).unwrap();

        // Reclaim 40% of the slots (a realistic post-delete garbage ratio).
        let (map, kept, kept_rows) = compaction_view(&owned, |old| old % 5 >= 2);
        let (index, orphaned) = ann.remap_into(&kept, &map, &access).unwrap();
        assert!(
            !orphaned.is_empty(),
            "reclaiming 40% of the slots must cost some node a ground edge"
        );
        assert!(
            index.healed_edges() > 0,
            "lost ground edges must be re-selected"
        );
        ann.adopt_remapped(index, &kept).unwrap();

        assert_eq!(ann.topology_violation(), None);
        assert_eq!(ann.node_count(), kept.len());

        // No migrated node may fall outside the compacted slot range.
        {
            let graph = ann.index.load_full();
            let graph = graph.as_ref().as_ref().expect("graph adopted");
            for slot in graph.node_slots() {
                assert!(
                    (slot as usize) < kept.len(),
                    "migrated node {slot} is outside the new slot range"
                );
            }
        }
        // Probing through the new numbering still works.
        let new_dir = dir.path().join("new");
        std::fs::create_dir_all(&new_dir).unwrap();
        let (new_segments, _) = mmap_source_dim(&new_dir, &kept_rows, RDIM);
        let new_access = MmapVectorAccess::new(&new_segments, 1 << 20, RDIM);
        let hits = ann
            .probe(&kept_rows[11].1, 64, 5, &new_access, None)
            .unwrap();
        assert!(!hits.is_empty());
        assert!(hits.iter().all(|(_, slot)| (*slot as usize) < kept.len()));
        assert_eq!(hits[0].1, 11);
    }

    #[test]
    fn remapped_graph_keeps_recall_after_compaction() {
        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let config = HnswConfig {
            m: 16,
            ef_construct: 100,
            ef_search: 100,
            ..HnswConfig::default()
        };
        let ann =
            SpaceAnn::create(&gen, "dense", RDIM, DistanceMetric::Cosine, config, None).unwrap();
        let owned = spread_rows(2000);
        let (segments, _) = mmap_source_dim(dir.path(), &owned, RDIM);
        let access = MmapVectorAccess::new(&segments, 1 << 20, RDIM);
        let all: Vec<u32> = owned.iter().map(|(slot, _)| *slot).collect();
        ann.rebuild_from_access(&all, &access).unwrap();

        let queries = probes(40);
        let before = recall_at_k(&ann, &queries, &owned, &access, 10);
        assert!(before >= 0.9, "the reference graph must be good: {before}");

        // Drop 30% of the rows and migrate.
        let (map, kept, kept_rows) = compaction_view(&owned, |old| old % 10 >= 3);
        let (index, _) = ann.remap_into(&kept, &map, &access).unwrap();
        ann.adopt_remapped(index, &kept).unwrap();

        // Probe with a source laid out on the *new* numbering.
        let new_dir = dir.path().join("new");
        std::fs::create_dir_all(&new_dir).unwrap();
        let (new_segments, _) = mmap_source_dim(&new_dir, &kept_rows, RDIM);
        let new_access = MmapVectorAccess::new(&new_segments, 1 << 20, RDIM);
        let after = recall_at_k(&ann, &queries, &kept_rows, &new_access, 10);
        assert!(
            after >= before * 0.95,
            "migration must not cost recall: before {before}, after {after}"
        );
        assert!(after >= 0.9, "migrated graph recall collapsed: {after}");
    }

    #[test]
    fn remap_declines_when_the_graph_cannot_be_migrated() {
        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let ann = SpaceAnn::create(
            &gen,
            "dense",
            RDIM,
            DistanceMetric::Cosine,
            HnswConfig::default(),
            None,
        )
        .unwrap();
        let owned = spread_rows(40);
        let (segments, _) = mmap_source_dim(dir.path(), &owned, RDIM);
        let access = MmapVectorAccess::new(&segments, 1 << 20, RDIM);
        let all: Vec<u32> = owned.iter().map(|(slot, _)| *slot).collect();

        // An untrained space has nothing to migrate: the caller must rebuild.
        assert!(ann
            .remap_into(&all, &vec![Some(0); all.len()], &access)
            .is_none());

        ann.rebuild_from_access(&all, &access).unwrap();
        // Every slot reclaimed: no entry point survives, so no migration.
        assert!(
            ann.remap_into(&all, &vec![None; all.len()], &access)
                .is_none(),
            "a fully reclaimed graph must decline instead of producing an empty one"
        );
        // A migration that does not cover the reported row set is refused too:
        // the row hash must never claim rows the graph does not hold.
        let truncated = &all[..10];
        assert!(ann
            .remap_into(truncated, &vec![Some(0); all.len()], &access)
            .is_none());
        // And an empty request is a caller error, not an empty graph.
        assert!(ann
            .remap_into(&[], &vec![None; all.len()], &access)
            .is_none());
    }
}
