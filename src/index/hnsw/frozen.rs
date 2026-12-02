//! Frozen HNSW probe over a resident link view.
//!
//! Serving path for completed segments: traversal reads adjacency from the
//! [`MmapHnswLinks`] range table (plus the [`HnswLinkOverlay`]) instead of
//! heap `Node` objects, so an untouched frozen segment pays no per-node
//! `Arc`, no per-layer locks and no reverse edges. The traversal itself
//! mirrors [`HnswIndex::probe_candidates`] exactly — same greedy descent,
//! same beam discipline, same tombstone/filter/quant handling — so the only
//! observable difference from the heap path is resident memory, and the
//! differential test below pins candidate equality.
//!
//! Frozen graphs are immutable: any mutation (incremental insert into the
//! growing first segment, delete healing) materializes the segment back to a
//! heap graph first (see `materialize_index`). Overwrites only bump the
//! staleness counter, exactly like the heap path's already-present branch.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::Result;
use crate::index::persist::{HnswLinkOverlay, MmapHnswLinks};
use crate::index::VectorAccess;
use crate::types::{DistanceMetric, HnswConfig};

use super::{
    Cand, HnswQuantCtx, HnswQueryScratch, HnswSearchContext, SearchLayerResult, QUERY_SCRATCH,
};

thread_local! {
    /// Per-thread greedy-descent neighbor buffer for the frozen probe,
    /// mirroring the heap path's reuse discipline without sharing its
    /// buffer across the two backing implementations.
    static FROZEN_GREEDY_NEIGHBORS: std::cell::RefCell<Vec<u32>> =
        std::cell::RefCell::new(Vec::new());
}

/// Segment-local frozen graph: topology from the file, parameters resolved
/// the same way [`HnswIndex::from_persisted`] resolves them (widths from the
/// file, search-time knobs from the collection config).
pub(crate) struct FrozenHnsw {
    view: MmapHnswLinks,
    overlay: HnswLinkOverlay,
    dim: usize,
    metric: DistanceMetric,
    m: usize,
    ef_construct: usize,
    max_neighbors_0: usize,
    ef_search: usize,
    iterative_max_rounds: usize,
    max_scan_tuples: Option<u64>,
    built_at_live_count: AtomicU64,
    overwrites_since_build: AtomicU64,
}

impl Clone for FrozenHnsw {
    fn clone(&self) -> Self {
        Self {
            view: self.view.clone(),
            overlay: self.overlay.clone(),
            dim: self.dim,
            metric: self.metric,
            m: self.m,
            ef_construct: self.ef_construct,
            max_neighbors_0: self.max_neighbors_0,
            ef_search: self.ef_search,
            iterative_max_rounds: self.iterative_max_rounds,
            max_scan_tuples: self.max_scan_tuples,
            built_at_live_count: AtomicU64::new(self.built_at_live_count.load(Ordering::Relaxed)),
            overwrites_since_build: AtomicU64::new(
                self.overwrites_since_build.load(Ordering::Relaxed),
            ),
        }
    }
}

impl FrozenHnsw {
    /// Open one published segment file as a serving frozen graph. Missing or
    /// corrupt files report `None` (the caller falls back to exact scan or
    /// to a heap rebuild, exactly like the unpacking loader).
    pub(crate) fn open(path: &std::path::Path, config: &HnswConfig) -> Result<Option<Self>> {
        let Some(view) = MmapHnswLinks::open(path)? else {
            return Ok(None);
        };
        if view.dim() == 0 || view.m() < super::MIN_M {
            return Err(crate::error::VectorSearchError::CorruptData(
                "frozen graph invalid header".to_string(),
            ));
        }
        Ok(Some(Self {
            dim: view.dim(),
            metric: view.distance(),
            m: view.m(),
            ef_construct: view.ef_construct(),
            max_neighbors_0: view.m() * 2,
            ef_search: config.ef_search.max(1),
            iterative_max_rounds: config
                .iterative_max_rounds
                .unwrap_or(super::DEFAULT_ITERATIVE_MAX_ROUNDS)
                .max(1),
            max_scan_tuples: config.max_scan_tuples,
            built_at_live_count: AtomicU64::new(view.built_at_live_count()),
            overwrites_since_build: AtomicU64::new(0),
            view,
            overlay: HnswLinkOverlay::default(),
        }))
    }

    pub(crate) fn default_ef(&self) -> usize {
        self.ef_search
    }

    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    pub(crate) fn distance(&self) -> DistanceMetric {
        self.metric
    }

    pub(crate) fn m(&self) -> usize {
        self.m
    }

    pub(crate) fn ef_construct(&self) -> usize {
        self.ef_construct
    }

    pub(crate) fn iterative_rounds(&self) -> usize {
        self.iterative_max_rounds
    }

    pub(crate) fn scan_tuple_budget(&self) -> Option<u64> {
        self.max_scan_tuples
    }

    pub(crate) fn node_count(&self) -> usize {
        self.view.node_count()
    }

    pub(crate) fn built_at_live_count(&self) -> u64 {
        self.built_at_live_count.load(Ordering::Relaxed)
    }

    pub(crate) fn overwrites_since_build(&self) -> u64 {
        self.overwrites_since_build.load(Ordering::Relaxed)
    }

    /// Overwrites keep their graph position; only the staleness counter
    /// moves. Mirrors the heap path's already-present branch.
    pub(crate) fn note_overwrite(&self) {
        self.overwrites_since_build.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn stale_ratio(&self) -> f64 {
        let base = self.built_at_live_count.load(Ordering::Relaxed).max(1) as f64;
        self.overwrites_since_build.load(Ordering::Relaxed) as f64 / base
    }

    /// A frozen segment covers `[0, len)` exactly when the view holds that
    /// many dense-from-zero nodes.
    pub(crate) fn covers_all(&self, slots: usize) -> bool {
        self.view.node_count() >= slots
    }

    fn layer_cap(&self, lc: u8) -> usize {
        if lc == 0 {
            self.max_neighbors_0
        } else {
            self.m
        }
    }

    /// Materialize a heap graph for mutation. The overlay is applied on top
    /// of the decoded base so no overlay write is ever lost; today the
    /// overlay is always empty (mutations materialize first) and this is the
    /// merge primitive checkpoint will reuse.
    pub(crate) fn materialize_index(&self, config: &HnswConfig) -> Result<super::HnswIndex> {
        let persisted = self.view.to_persisted()?;
        let index = super::HnswIndex::from_persisted(persisted, config)?;
        for ((slot, layer), list) in self.overlay.iter() {
            if list.len() > self.layer_cap(*layer) {
                return Err(crate::error::VectorSearchError::CorruptData(format!(
                    "frozen overlay list over cap at slot {slot}"
                )));
            }
            if list.iter().any(|&s| s as usize >= index.node_count()) {
                return Err(crate::error::VectorSearchError::CorruptData(format!(
                    "frozen overlay adjacency violation at slot {slot}"
                )));
            }
            if let Some(node) = index.node(*slot) {
                let old: Vec<u32> = node.layer(*layer).read().clone();
                *node.layer(*layer).write() = list.clone();
                index.record_neighbor_change(*slot, *layer, &old, list);
            }
        }
        index.overwrites_since_build.store(
            self.overwrites_since_build.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        Ok(index)
    }

    /// Traversal distance for one local slot. Same source discipline as the
    /// heap path: quantized codes when a quant context is present, exact
    /// vectors otherwise.
    #[inline]
    fn cand_dist(
        &self,
        query: &[f32],
        qctx: Option<&HnswQuantCtx<'_>>,
        access: &dyn VectorAccess,
        segment_slots: u32,
        slot: u32,
        slot_base: u32,
        query_norm: Option<f32>,
    ) -> Option<f32> {
        let global = slot + slot_base;
        if let Some(q) = qctx {
            let code = crate::storage::quant::QuantStore::read_slot(
                q.snapshot,
                (slot + q.slot_base) as u64,
                segment_slots,
                q.bytes_per_vector,
            )?;
            return Some(
                crate::storage::quant::QuantStore::distance_quantized_for_query(q.query, code),
            );
        }
        access.distance_to_with_query_norm(global as u64, query, query_norm, self.metric)
    }

    /// Copy one adjacency list into the per-thread scratch buffer. The
    /// overlay wins; otherwise the compressed stream is decoded. No locks
    /// are taken: frozen topology is immutable.
    fn copy_neighbors(&self, slot: u32, layer: u8, out: &mut Vec<u32>) -> Result<()> {
        if let Some(list) = self.overlay.get(slot, layer) {
            out.extend_from_slice(list);
            return Ok(());
        }
        let idx = slot as usize;
        let level = self.view.level(idx)?;
        // Same clamp as the heap path's `Node::layer`: callers only reach a
        // layer through links created at that layer, so `layer <= level`
        // holds for well-formed files; a corrupt link degrades to the top
        // list instead of failing the query.
        let list = self
            .view
            .resolve(idx, layer.min(level), Some(&self.overlay))?;
        out.extend_from_slice(&list);
        Ok(())
    }

    fn greedy_step(
        &self,
        query: &[f32],
        start: Cand,
        layer: u8,
        access: &dyn VectorAccess,
        segment_slots: u32,
        qctx: Option<&HnswQuantCtx<'_>>,
        slot_base: u32,
        query_norm: Option<f32>,
    ) -> Cand {
        let mut best = start;
        loop {
            if best.slot as usize >= self.view.node_count() {
                return best;
            }
            // Same per-thread reuse as the heap path: the buffer keeps its
            // capacity across calls and no adjacency vector is allocated.
            let improved = FROZEN_GREEDY_NEIGHBORS.with(|cell| {
                let mut buf = cell.borrow_mut();
                buf.clear();
                if self.copy_neighbors(best.slot, layer, &mut buf).is_err() {
                    return false;
                }
                let mut improved = false;
                for &slot in buf.iter() {
                    let Some(dist) = self.cand_dist(
                        query,
                        qctx,
                        access,
                        segment_slots,
                        slot,
                        slot_base,
                        query_norm,
                    ) else {
                        continue;
                    };
                    if (Cand { dist, slot }).cmp(&best) == std::cmp::Ordering::Less {
                        best = Cand { dist, slot };
                        improved = true;
                    }
                }
                improved
            });
            if !improved {
                return best;
            }
        }
    }

    fn search_layer_with_scratch(
        &self,
        query: &[f32],
        entries: &[Cand],
        ef: usize,
        layer: u8,
        ctx: &HnswSearchContext<'_>,
        scratch: &mut HnswQueryScratch,
    ) -> SearchLayerResult {
        let live = |slot: u32| -> bool {
            match ctx.tombstones {
                Some(t) => !t.bit((slot + ctx.slot_base) as usize),
                None => true,
            }
        };
        let matches_filter = |slot: u32| -> bool {
            let slot = (slot + ctx.slot_base) as usize;
            ctx.filter_mask.is_none_or(|m| slot < m.len() && m[slot])
        };

        let node_count = self.view.node_count();
        scratch.prepare(node_count.max(entries.len() + ef));
        let initial_cap = (entries.len() + ef).max(16);
        if scratch.candidates.capacity() < initial_cap {
            scratch
                .candidates
                .reserve(initial_cap - scratch.candidates.capacity());
        }
        if scratch.results.capacity() < ef {
            scratch.results.reserve(ef - scratch.results.capacity());
        }
        let mut visited_count = 0usize;
        let mut live_results = 0usize;

        for &cand in entries {
            if !live(cand.slot) || !scratch.mark_visited(cand.slot) {
                continue;
            }
            visited_count += 1;
            scratch.candidates.push(std::cmp::Reverse(cand));
            if matches_filter(cand.slot) {
                scratch.results.push(cand);
                live_results += 1;
            }
        }

        while let Some(std::cmp::Reverse(c)) = scratch.candidates.pop() {
            if live_results >= ef {
                match scratch.results.peek() {
                    Some(furthest) if c.dist > furthest.dist => break,
                    _ => {}
                }
            }
            if c.slot as usize >= node_count {
                continue;
            }
            scratch.neighbors.clear();
            if self
                .copy_neighbors(c.slot, layer, &mut scratch.neighbors)
                .is_err()
            {
                continue;
            }
            for idx in 0..scratch.neighbors.len() {
                let slot = scratch.neighbors[idx];
                if !scratch.mark_visited(slot) || !live(slot) {
                    continue;
                }
                visited_count += 1;
                let Some(dist) = self.cand_dist(
                    query,
                    ctx.quant.as_ref(),
                    ctx.vectors,
                    ctx.segment_slots,
                    slot,
                    ctx.slot_base,
                    ctx.query_norm,
                ) else {
                    continue;
                };
                let cand = Cand { dist, slot };
                scratch.candidates.push(std::cmp::Reverse(cand));
                if !matches_filter(slot) {
                    continue;
                }
                scratch.results.push(cand);
                live_results += 1;
                while scratch.results.len() > ef {
                    let Some(evicted) = scratch.results.pop() else {
                        break;
                    };
                    live_results -= 1;
                    scratch.discarded.push(evicted);
                }
            }
        }

        let mut live_out: Vec<Cand> = scratch.results.drain().filter(|c| live(c.slot)).collect();
        live_out.sort_unstable_by(|a, b| a.dist.total_cmp(&b.dist));
        let discarded_out = scratch.discarded.split_off(0);
        SearchLayerResult {
            live: live_out,
            discarded: discarded_out,
            visited: visited_count,
        }
    }

    fn search_layer(
        &self,
        query: &[f32],
        entries: &[Cand],
        ef: usize,
        layer: u8,
        ctx: &HnswSearchContext<'_>,
    ) -> SearchLayerResult {
        QUERY_SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            self.search_layer_with_scratch(query, entries, ef, layer, ctx, &mut scratch)
        })
    }

    /// Approximate kNN: greedy descent to layer 1, full search at layer 0.
    /// Output shape matches the heap path: `(score, slot)` with output
    /// scores, unsorted.
    pub(crate) fn probe_candidates(
        &self,
        query: &[f32],
        ef: usize,
        k: usize,
        ctx: &HnswSearchContext<'_>,
    ) -> Result<Vec<(f32, u32)>> {
        let Some((slot, level)) = self.view.entry() else {
            return Ok(Vec::new());
        };
        let level = level as u8;
        let Some(dist) = self.cand_dist(
            query,
            ctx.quant.as_ref(),
            ctx.vectors,
            ctx.segment_slots,
            slot,
            ctx.slot_base,
            ctx.query_norm,
        ) else {
            return Ok(Vec::new());
        };

        let mut best = Cand { dist, slot };
        let mut lc = level;
        while lc > 0 {
            best = self.greedy_step(
                query,
                best,
                lc,
                ctx.vectors,
                ctx.segment_slots,
                ctx.quant.as_ref(),
                ctx.slot_base,
                ctx.query_norm,
            );
            lc -= 1;
        }

        let w = self.search_layer(query, &[best], ef.max(k), 0, ctx);
        Ok(w.live
            .into_iter()
            .map(|c| {
                (
                    crate::distance::to_score(self.metric, c.dist),
                    c.slot + ctx.slot_base,
                )
            })
            .collect())
    }

    /// Iterative kNN: identical resume discipline to the heap path.
    pub(crate) fn probe_candidates_iterative(
        &self,
        query: &[f32],
        ef: usize,
        k: usize,
        max_iterations: usize,
        max_scan_tuples: Option<u64>,
        ctx: &HnswSearchContext<'_>,
    ) -> Result<Vec<(f32, u32)>> {
        let Some((slot, level)) = self.view.entry() else {
            return Ok(Vec::new());
        };
        let level = level as u8;
        let Some(dist) = self.cand_dist(
            query,
            ctx.quant.as_ref(),
            ctx.vectors,
            ctx.segment_slots,
            slot,
            ctx.slot_base,
            ctx.query_norm,
        ) else {
            return Ok(Vec::new());
        };

        let mut best = Cand { dist, slot };
        let mut lc = level;
        while lc > 0 {
            best = self.greedy_step(
                query,
                best,
                lc,
                ctx.vectors,
                ctx.segment_slots,
                ctx.quant.as_ref(),
                ctx.slot_base,
                ctx.query_norm,
            );
            lc -= 1;
        }

        let mut all_results: Vec<Cand> = Vec::with_capacity(k + ef * max_iterations.max(1));
        let mut all_discarded: Vec<Cand> = Vec::with_capacity(ef * max_iterations.max(1));
        let mut current_entries = vec![best];
        let mut visited_total: u64 = 0;

        for _ in 0..max_iterations {
            let result = self.search_layer(query, &current_entries, ef, 0, ctx);
            all_results.extend(result.live);
            all_discarded.extend(result.discarded);
            visited_total += result.visited as u64;

            if all_results.len() >= k {
                break;
            }
            if all_discarded.is_empty() {
                break;
            }
            if max_scan_tuples.is_some_and(|cap| visited_total >= cap) {
                break;
            }
            current_entries.clear();
            std::mem::swap(&mut current_entries, &mut all_discarded);
        }

        all_results.sort_unstable_by(|a, b| a.dist.total_cmp(&b.dist));
        all_results.dedup_by_key(|c| c.slot);
        Ok(all_results
            .into_iter()
            .take(k)
            .map(|c| {
                (
                    crate::distance::to_score(self.metric, c.dist),
                    c.slot + ctx.slot_base,
                )
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::index::{IndexBuildParams, MmapVectorAccess};
    use crate::storage::TombstoneBits;

    const DIM: usize = 8;

    fn config() -> HnswConfig {
        HnswConfig {
            m: 8,
            ef_construct: 16,
            ef_search: 16,
            ..HnswConfig::default()
        }
    }

    fn blobs(n_per_blob: usize) -> Vec<Vec<f32>> {
        let mut out = Vec::new();
        for center in [[0.0f32; DIM], [50.0; DIM]] {
            for i in 0..n_per_blob {
                let mut v = center;
                v[i % DIM] += i as f32 * 0.1;
                out.push(v.to_vec());
            }
        }
        out
    }

    fn mmap_from(vectors: &[Vec<f32>]) -> (tempfile::TempDir, Vec<Arc<memmap2::Mmap>>) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vectors.bin");
        let mut bytes = Vec::with_capacity(vectors.len() * DIM * 4);
        for v in vectors {
            for x in v {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
        std::fs::write(&path, &bytes).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let mmap = unsafe { memmap2::Mmap::map(&file).unwrap() };
        (dir, vec![Arc::new(mmap)])
    }

    fn all_live(n: usize) -> TombstoneBits {
        TombstoneBits::from_bits(bitvec::bitvec![0; n])
    }

    fn scored_key(results: &[(f32, u32)]) -> Vec<(u32, u32)> {
        results
            .iter()
            .map(|(s, slot)| (s.to_bits(), *slot))
            .collect()
    }

    /// Same topology on both backings: unpacked heap graph vs resident
    /// frozen view must return identical candidates.
    #[test]
    fn frozen_probe_matches_heap_probe() {
        let vectors = blobs(15);
        let (_vdir, mmaps) = mmap_from(&vectors);
        let slots: Vec<u32> = (0..vectors.len() as u32).collect();
        let cfg = config();
        let heap = super::super::HnswIndex::build(
            &IndexBuildParams::new("col", DIM, DistanceMetric::Euclid, &slots, &mmaps, 128),
            &cfg,
        )
        .unwrap();

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hnsw_seg_0000000000.bin");
        crate::index::persist::save_hnsw_at(&path, &heap.to_persisted()).unwrap();
        let frozen = FrozenHnsw::open(&path, &cfg).unwrap().unwrap();
        assert_eq!(frozen.node_count(), heap.node_count());

        let tombstones = all_live(vectors.len());
        let access = MmapVectorAccess::new(&mmaps, 128, DIM);
        let ctx = HnswSearchContext {
            tombstones: Some(&tombstones),
            vectors: &access,
            segment_slots: 128,
            slot_base: 0,
            filter_mask: None,
            quant: None,
            query_norm: None,
        };
        for center in [
            [0.0f32; DIM],
            [50.0; DIM],
            vectors[3].clone().try_into().unwrap(),
        ] {
            let want = heap.probe_candidates(&center, 24, 10, &ctx).unwrap();
            let got = frozen.probe_candidates(&center, 24, 10, &ctx).unwrap();
            assert_eq!(scored_key(&got), scored_key(&want), "plain probe differs");
            let want_it = heap
                .probe_candidates_iterative(&center, 12, 10, 3, None, &ctx)
                .unwrap();
            let got_it = frozen
                .probe_candidates_iterative(&center, 12, 10, 3, None, &ctx)
                .unwrap();
            assert_eq!(
                scored_key(&got_it),
                scored_key(&want_it),
                "iterative probe differs"
            );
        }
    }

    /// Materializing a frozen graph restores a well-formed heap graph whose
    /// probe agrees with the frozen probe.
    #[test]
    fn frozen_materialize_restores_heap_graph() {
        let vectors = blobs(10);
        let (_vdir, mmaps) = mmap_from(&vectors);
        let slots: Vec<u32> = (0..vectors.len() as u32).collect();
        let cfg = config();
        let heap = super::super::HnswIndex::build(
            &IndexBuildParams::new("col", DIM, DistanceMetric::Euclid, &slots, &mmaps, 128),
            &cfg,
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hnsw_seg_0000000000.bin");
        crate::index::persist::save_hnsw_at(&path, &heap.to_persisted()).unwrap();
        let frozen = FrozenHnsw::open(&path, &cfg).unwrap().unwrap();

        let restored = frozen.materialize_index(&cfg).unwrap();
        assert!(restored.topology_violation().is_none());
        assert_eq!(restored.node_count(), frozen.node_count());

        let tombstones = all_live(vectors.len());
        let access = MmapVectorAccess::new(&mmaps, 128, DIM);
        let ctx = HnswSearchContext {
            tombstones: Some(&tombstones),
            vectors: &access,
            segment_slots: 128,
            slot_base: 0,
            filter_mask: None,
            quant: None,
            query_norm: None,
        };
        let center = [0.0f32; DIM];
        let want = frozen.probe_candidates(&center, 24, 10, &ctx).unwrap();
        let got = restored.probe_candidates(&center, 24, 10, &ctx).unwrap();
        assert_eq!(scored_key(&got), scored_key(&want));
    }

    /// The overlay merge applies on top of the decoded base without losing
    /// entries, and overlay reads win during serving.
    #[test]
    fn frozen_overlay_merge_applies_on_materialize() {
        let vectors = blobs(10);
        let (_vdir, mmaps) = mmap_from(&vectors);
        let slots: Vec<u32> = (0..vectors.len() as u32).collect();
        let cfg = config();
        let heap = super::super::HnswIndex::build(
            &IndexBuildParams::new("col", DIM, DistanceMetric::Euclid, &slots, &mmaps, 128),
            &cfg,
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hnsw_seg_0000000000.bin");
        crate::index::persist::save_hnsw_at(&path, &heap.to_persisted()).unwrap();
        let mut frozen = FrozenHnsw::open(&path, &cfg).unwrap().unwrap();

        // Rewrite node 0's ground layer to a single edge; serving sees the
        // overlay, and materializing keeps it.
        frozen.overlay.set(0, 0, vec![1]);
        let base: Vec<u32> = frozen.view.resolve(0, 0, None).unwrap();
        assert!(!base.is_empty());
        let served: Vec<u32> = frozen.view.resolve(0, 0, Some(&frozen.overlay)).unwrap();
        assert_eq!(served, vec![1]);

        let restored = frozen.materialize_index(&cfg).unwrap();
        assert!(restored.topology_violation().is_none());
        let node = restored.node(0).expect("node 0 materialized");
        assert_eq!(*node.layer(0).read(), vec![1]);
    }
}
