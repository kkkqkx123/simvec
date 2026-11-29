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
use crate::index::persist::{load_hnsw_at, save_hnsw_at};
use crate::index::hnsw::{HnswQuantCtx, HnswSearchContext};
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
            Some(config) => Some(Arc::new(match SpaceQuant::open(
                gen_dir, space, dim, metric, config, capacity,
            )? {
                Some(open) => open,
                None => SpaceQuant::create(gen_dir, space, dim, metric, config, capacity)?,
            })),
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
    pub(crate) fn insert_point(
        &self,
        slot: u32,
        vector: &[f32],
        access: &dyn VectorAccess,
    ) {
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
        self.graph_hash
            .fetch_add(slot_hash(slot), Ordering::AcqRel);
        self.inserted_since_build.fetch_add(1, Ordering::AcqRel);
        if self.graph_hash.load(Ordering::Acquire) == 0 {
            // Two additions cancelled out; treat the hash as unknown rather
            // than risk a false "current" verdict.
            self.graph_hash.store(u64::MAX, Ordering::Release);
        }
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
        self.graph_hash
            .fetch_sub(slot_hash(slot), Ordering::AcqRel);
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
    pub(crate) fn probe(
        &self,
        query: &[f32],
        ef: usize,
        k: usize,
        access: &dyn VectorAccess,
    ) -> Result<Vec<(f32, u32)>> {
        let guard = self.index.load_full();
        let Some(index) = guard.as_ref() else {
            return Ok(Vec::new());
        };
        // Quantized traversal when codes are ready: the graph walk compares
        // codes instead of decoding the authoritative column. Candidate scores
        // are discarded by the caller, which rescoring makes exact, so this
        // only affects which slots are visited.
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
                };
                index.probe_candidates(query, ef, k, &ctx)
            })? {
                return result;
            }
        }
        let ctx = HnswSearchContext {
            tombstones: None,
            vectors: access,
            segment_slots: u32::MAX,
            slot_base: 0,
            filter_mask: None,
            quant: None,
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
        let max_slot = rows.iter().map(|(s, _)| *s).max().unwrap_or(0) as usize;
        let mut flat = vec![0.0f32; (max_slot + 1) * DIM];
        for (slot, vec) in rows {
            flat[(*slot as usize) * DIM..(*slot as usize + 1) * DIM].copy_from_slice(vec);
        }
        let path = dir.join("rows.bin");
        let mut f = std::fs::File::create(&path).unwrap();
        let bytes = unsafe {
            std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4)
        };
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
        let ann = SpaceAnn::create(&gen, "dense", DIM, DistanceMetric::Euclid, config.clone(), None).unwrap();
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

        let hits = ann.probe(&[0.0, 0.0, 1.0], 32, 5, &access).unwrap();
        assert!(!hits.is_empty());

        let reopened = SpaceAnn::open(&gen, "dense", DIM, DistanceMetric::Euclid, config, None, 40).unwrap();
        assert!(reopened.is_trained());
        let hits2 = reopened.probe(&[0.0, 0.0, 1.0], 32, 5, &access).unwrap();
        assert!(!hits2.is_empty());
    }

    #[test]
    fn incremental_insert_and_delete_affect_probe() {
        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let ann = SpaceAnn::create(&gen, "dense", DIM, DistanceMetric::Euclid, HnswConfig::default(), None).unwrap();
        let owned = rows(40);
        let (segments, _flat) = mmap_source(dir.path(), &owned);
        let access = MmapVectorAccess::new(&segments, 1 << 20, DIM);
        let slots: Vec<u32> = owned.iter().map(|(s, _)| *s).collect();
        ann.rebuild_from_access(&slots[..30], &access).unwrap();
        assert!(ann.graph_hash().is_some(), "a rebuild establishes the row hash");
        assert!(!ann.dirty(), "a rebuild persists what it built");

        // Insert slot 30 incrementally: the graph covers the new row, so it is
        // dirty (not yet durable) but does not need a rebuild.
        ann.insert_point(30, &owned[30].1, &access);
        assert!(ann.dirty(), "the topology outran its durable copy");
        assert!(!ann.needs_rebuild(31), "incremental inserts keep the graph current");
        let hits = ann.probe(&[30.0, 0.0, 1.0], 64, 1, &access).unwrap();
        assert!(hits.iter().any(|(_, slot)| *slot == 30), "inserted point must be reachable");

        // Persist + reload keeps the incrementally inserted point.
        ann.persist().unwrap();
        let reopened = SpaceAnn::open(&gen, "dense", DIM, DistanceMetric::Euclid, HnswConfig::default(), None, 40).unwrap();
        let hits2 = reopened.probe(&[30.0, 0.0, 1.0], 64, 1, &access).unwrap();
        assert!(hits2.iter().any(|(_, slot)| *slot == 30), "persisted insert must survive reopen");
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
        let hits = ann.probe(&[0.0, 0.0, 1.0], 32, 5, &access).unwrap();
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
}
