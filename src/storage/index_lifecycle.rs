//! ANN index lifecycle for a collection: rehydration on open, build/publish,
//! drop, drift measurement and introspection.
//!
//! Publication protocol (shared by both tiers):
//! - Heavy build/drain work runs off the store lock under `build_mutex` /
//!   `compact_mutex`, so compaction cannot interleave and slot numbers stay
//!   stable.
//! - A build claims its window and snapshots `next_slot` in one short
//!   store-write section, setting `building` there. `register_slot` runs under
//!   the same store write lock: an insert ordered before the snapshot is
//!   inside the built range, and one ordered after it observes `building` and
//!   is queued in `pending`.
//! - Publication (build or drain) swaps the segment list, reconciles
//!   `pending`, and clears `building` under the store write lock. The same
//!   lock also covers `drop_index`'s state clear and incremental segment
//!   registration, so no writer can store a stale clone over a publication.
//!   Every live slot below the published ranges is therefore either covered
//!   by a segment or exact-scanned through `pending`.
//! - Incremental first-segment insertion requires contiguous growth
//!   (`slot == covered`); slots separated from the covered prefix by pending
//!   gaps stay in `pending` instead of materializing a holed graph.
//!
//! Only completed segments enter the graph; slots in the partial tail segment
//! stay in `pending` and are exact-scanned until a rebuild promotes the
//! completed segment. A full tail segment's worth of pending slots schedules
//! that rebuild, bounding both graph churn and exact-scan work.

use std::sync::atomic::Ordering as AtomicOrdering;
use std::sync::Arc;

use super::segment_hnsw;
use super::segment_ivf;
use super::segments;
use super::CollectionStore;
use crate::error::Result;
use crate::types::{HnswConfig, IndexConfig, IndexInfo, IndexKind, IvfConfig, QuantizationConfig};

mod hnsw;
mod ivf;

/// Segment range plus the build inputs shared by every per-segment index
/// rebuild. Groups the seven values callers otherwise thread through each
/// `rebuild_segment_*` entry point.
pub(in crate::storage) struct SegmentBuildSpec<'a> {
    pub start: u32,
    pub end: u32,
    pub name: &'a str,
    pub dim: usize,
    pub metric: crate::types::DistanceMetric,
    pub segment_slots: u32,
    /// HNSW only (IVF ignores it): a complete-range group graph served from
    /// the generation-root group files vs the appendable-tail graph served
    /// from the legacy per-segment path at the tail boundary. Callers pass
    /// `true` for complete ranges (even a short last group) and `false`
    /// only for `[boundary, next_slot)`. Routing on an explicit flag keeps
    /// the build and the loader on the same file for every range shape,
    /// including a first group shorter than one storage segment.
    pub grouped: bool,
}

/// Resets the `building` flag on every exit unless the successful publication
/// path already cleared it under the store write lock. Early returns (empty
/// collection, budget refusal) and `?` errors must not leave the store stuck
/// in "build in flight" mode.
pub(super) struct BuildingGuard<'a> {
    flag: &'a std::sync::atomic::AtomicBool,
    armed: bool,
}

impl<'a> BuildingGuard<'a> {
    pub(super) fn new(flag: &'a std::sync::atomic::AtomicBool) -> Self {
        Self { flag, armed: true }
    }

    /// Disarm after a successful publication that cleared the flag itself.
    pub(super) fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for BuildingGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(false, AtomicOrdering::Release);
        }
    }
}

impl CollectionStore {
    /// Whether a pending backlog of `pending` slots warrants a full HNSW
    /// rebuild of a published graph with `nodes` nodes. Draining and
    /// rebuilding cost the same per node, so a rebuild only wins when a large
    /// share of the graph is absent; smaller backlogs are handled by the
    /// incremental drain.
    pub(crate) fn pending_warrants_rebuild(pending: usize, nodes: usize) -> bool {
        if pending == 0 {
            return false;
        }
        if nodes == 0 {
            return true;
        }
        pending * 2 >= nodes
    }

    /// Supply the IVF configuration after open. Collections persist their
    /// effective config, but the engine-provided
    /// runtime configuration takes precedence. Applies both to future builds
    /// and to any published index, so a rehydrated index immediately honors
    /// the runtime config.
    pub fn set_ivf_config(&self, config: IvfConfig) -> Result<()> {
        self.ensure_not_poisoned()?;
        let files = self.data_arc();
        config.validate()?;
        let mut inner = self.inner.write();
        match &mut inner.meta.index {
            IndexConfig::Ivf(slot) => {
                *slot = Some(config.clone());
                inner.ivf_config = Some(config.clone());
                inner.meta.save(&self.data_dir())?;
            }
            _ => {
                return Err(crate::error::VectorSearchError::InvalidConfig(
                    "ivf config requires the IVF tier".to_string(),
                ));
            }
        }
        drop(inner);
        for segment in files.ivf_segments.load().iter() {
            segment.index.set_config(config.clone());
        }
        Ok(())
    }

    /// Supply the HNSW configuration after open. Unlike the IVF counterpart
    /// this persists to `meta.bin` immediately: the published graph bakes its
    /// parameters in at build time, so changes only affect the next rebuild
    /// and memory must stay consistent with disk.
    pub fn set_hnsw_config(&self, config: HnswConfig) -> Result<()> {
        self.ensure_not_poisoned()?;
        config.validate()?;
        let mut inner = self.inner.write();
        match &mut inner.meta.index {
            IndexConfig::Hnsw(slot) => {
                *slot = config;
                inner.meta.save(&self.data_dir())
            }
            _ => Err(crate::error::VectorSearchError::InvalidConfig(
                "hnsw config requires the HNSW tier".to_string(),
            )),
        }
    }

    /// Rehydrate the persisted ANN tier matching the collection's index type
    /// if present and consistent with the live metadata; otherwise fall back
    /// to exact scan. Slots appended after the build (WAL replay) land in
    /// `pending` so approximate searches still see them.
    pub(super) fn load_index(&self) -> Result<()> {
        match self.inner.read().meta.index {
            IndexConfig::Ivf(_) => self.load_ivf(),
            IndexConfig::Hnsw(_) => self.load_hnsw(),
            IndexConfig::Flat => Ok(()),
        }
    }

    /// Route a freshly written slot into the published index (nearest IVF
    /// list / pending for HNSW) or, when no index is published but one
    /// is being built, into the pending set so approximate search never
    /// misses it. Runs under the store write lock; `segment_slots` is passed
    /// in because `inner` is already mutably borrowed by the caller.
    ///
    /// For published HNSW the slot is pushed to `pending` rather than
    /// inserted inline into the graph, so the upsert critical section stays
    /// O(1) instead of O(ef_construct) graph search.  Pending slots are
    /// scored by brute force in the segmented HNSW path for correct visibility, and
    /// drained into the graph by the maintenance worker on each tick.
    pub(super) fn register_slot(&self, slot: u32, vector: &[f32], segment_slots: u32) {
        // Writes to the partial tail segment stay out of the frozen index.
        // They are exact-scanned through `pending` until a rebuild promotes
        // the completed segment, which bounds graph churn per segment.
        let boundary = segments::immutable_end(slot as u64 + 1, segment_slots);
        if (slot as u64) >= boundary as u64 {
            let mut pending = self.pending.lock();
            pending.push(slot);
            if pending.len() >= segment_slots.max(1) as usize {
                self.needs_rebuild.store(true, AtomicOrdering::Relaxed);
            }
            return;
        }

        let files = self.data_arc();
        let segmented = files.hnsw_segments.load();
        if !segmented.is_empty() {
            // Frozen segments are immutable; only rows past the last built
            // segment need the exact-scan fallback.
            let covered = segmented
                .iter()
                .map(|segment| segment.end)
                .max()
                .unwrap_or(0);
            if slot < covered {
                // Overwrites keep their graph position but must still be
                // counted so staleness-based rebuilding can see them. The
                // serving graph stays resident; no mutation is needed.
                if let Some(target) = segmented.iter().find(|s| slot >= s.start && slot < s.end) {
                    target.graph.note_overwrite();
                }
                return;
            }
            {
                self.pending.lock().push(slot);
                // Before the first segment fills, the single growing graph
                // still takes incremental inserts. Pending remains authoritative
                // for search; a resident first segment materializes here so
                // the insert runs on the heap graph. Bulk loads skip this
                // incremental work and converge on the next explicit build.
                if self.is_bulk_loading() {
                    return;
                }
                // Incremental graph insertion requires contiguous growth:
                // when slots appended during a build window are still queued
                // in `pending`, a later slot must stay exact-scanned too
                // instead of materializing a graph with holes between the
                // published node table and the new node.
                if slot == covered && (slot as u64) < segment_slots as u64 {
                    let vsnap = files.vectors.snapshot();
                    let dtype = files.vectors.dtype_meta();
                    let mut graphs = (**segmented).clone();
                    if let Some(target) = graphs.iter_mut().find(|s| s.start == 0) {
                        // A frozen resident group is never materialized on
                        // the write path: the slot stays pending (exact scan)
                        // until a budgeted drain/build rebuilds the group.
                        if target.graph.insert_new(
                            slot - target.start,
                            vector,
                            &crate::index::hnsw::SegmentVectors {
                                vectors: &vsnap,
                                segment_slots,
                                slot_base: target.start,
                                dtype,
                            },
                        ) {
                            target.end = slot + 1;
                            files.hnsw_segments.store(Arc::new(graphs));
                        }
                    }
                }
            }
            return;
        }
        let ivf_segments = files.ivf_segments.load();
        if !ivf_segments.is_empty() {
            let covered = ivf_segments
                .iter()
                .map(|segment| segment.end)
                .max()
                .unwrap_or(0);
            if slot < covered {
                if let Some(target) = ivf_segments
                    .iter()
                    .find(|s| slot >= s.start && slot < s.end)
                {
                    target.index.assign_slot(slot - target.start, vector);
                    target.index.note_upsert();
                }
                return;
            }
            self.pending.lock().push(slot);
            if self.is_bulk_loading() {
                return;
            }
            // Same contiguity rule as HNSW: a gap of pending slots means the
            // appendable segment is not ready for incremental assignment;
            // exact-scan the new slot through `pending` instead.
            if slot == covered && (slot as u64) < segment_slots as u64 {
                let mut segments = (**ivf_segments).clone();
                if let Some(target) = segments.iter_mut().find(|s| s.start == 0) {
                    target.index.assign_slot(slot, vector);
                    target.index.note_upsert();
                    target.end = slot + 1;
                    files.ivf_segments.store(Arc::new(segments));
                }
            }
            return;
        }
        // No global published index exists: segment graphs are immutable, so
        // a slot that missed every segment above lands in `pending` (exact
        // scan) when a build is in flight, exactly like the appendable tail.
        if self.building.load(AtomicOrdering::Acquire) {
            self.pending.lock().push(slot);
        }
    }

    /// Build and publish the configured ANN tier from the current live set.
    /// Dispatches on the collection's `index`; returns whether a usable
    /// index is now published. When quantization is configured this also
    /// ensures `quant.bin` is trained before the index is built, under the
    /// same `build_mutex` so slot numbers stay stable.
    pub fn build_index(&self) -> Result<bool> {
        self.ensure_not_poisoned()?;
        // Train quantization first if needed (especially Product which needs a
        // codebook before HNSW/IVF can be usefully built). Scalar/Binary are
        // idempotent after incremental writes; rebuilding still refreshes the
        // global scale range.
        {
            let needs = {
                let inner = self.inner.read();
                inner.meta.quantization_config.as_ref().is_some()
            };
            let ready = self.has_quantization();
            if needs && !ready {
                // Product quantization not yet trained, or scalar missing.
                if let Err(e) = self.build_quantization() {
                    tracing::warn!(error = %e, "pre-index quant build failed; index builds on exact vectors");
                }
            } else if needs {
                // For scalar, periodically refresh the scale even when ready
                // if live set has grown significantly. For now trigger on
                // every build to keep the range accurate without extra cost
                // for small collections; larger collections grow via background
                // sweeps. Keep product rebuild lazy (already ready) to avoid
                // repeated k-means.
                let qc = self.inner.read().meta.quantization_config.clone().unwrap();
                if matches!(qc.quant_type, crate::types::QuantizationType::Scalar { .. }) {
                    if let Err(e) = self.build_quantization() {
                        tracing::warn!(error = %e, "scalar quant refresh failed; serving existing codes");
                    }
                }
            }
        }
        let index = self.inner.read().meta.index.clone();
        match index {
            IndexConfig::Hnsw(config) => self.build_hnsw_index(config),
            IndexConfig::Ivf(Some(config)) => self.build_ivf_index(config),
            IndexConfig::Ivf(None) | IndexConfig::Flat => Ok(false),
        }
    }

    /// Debug-only publication invariant, checked while the caller still holds
    /// the store write lock: every live slot below the build's `next_slot`
    /// snapshot must be either served by a published segment range or queued
    /// in `pending` (exact-scanned by search).
    #[cfg(debug_assertions)]
    pub(super) fn debug_assert_ann_coverage(&self, next_slot: u64, ranges: &[(u32, u32)]) {
        let pending = self.pending.lock();
        let mut queued = pending.clone();
        queued.sort_unstable();
        let tombstones = self.data_arc().tombstones.load();
        let limit = next_slot.min(u32::MAX as u64) as u32;
        for slot in 0..limit {
            if tombstones.bit(slot as usize) {
                continue;
            }
            let covered = ranges.iter().any(|&(start, end)| slot >= start && slot < end);
            if covered {
                continue;
            }
            debug_assert!(
                queued.binary_search(&slot).is_ok(),
                "slot {slot} uncovered after ANN publish (ranges={ranges:?}, pending={} slots)",
                pending.len()
            );
        }
    }

    /// Drop the published index and return to exact scan.
    pub fn drop_index(&self) -> Result<()> {
        let _guard = self.compact_mutex.lock();
        self.discard_derived_locked()
    }

    /// Clear published graphs/codes from memory and delete their files.
    ///
    /// Caller must hold `compact_mutex`: builds, checkpoints and compactions
    /// all take it, so no derived file for the old declaration can appear
    /// while a new one is being published.
    fn discard_derived_locked(&self) -> Result<()> {
        let files = self.data_arc();
        // Clear the in-memory publication state under the store write lock.
        // `register_slot` runs under the same lock: without it a concurrent
        // upsert can clone an old segment vector before the clear below and
        // store it afterwards, resurrecting a dropped index, or interleave
        // with `pending.clear()` after the drop and lose its own slot.
        {
            let _inner = self.inner.write();
            files.hnsw_segments.store(Arc::new(Vec::new()));
            files.ivf_segments.store(Arc::new(Vec::new()));
            self.pending.lock().clear();
            self.building.store(false, AtomicOrdering::Release);
            self.needs_rebuild.store(false, AtomicOrdering::Relaxed);
        }
        for dir in segments::segment_dirs(files.dir()) {
            for entry in std::fs::read_dir(dir)?.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if segment_hnsw::is_segment_file(&name)
                    || segment_ivf::is_segment_file(&name)
                    || super::quant::is_segment_file(&name)
                {
                    std::fs::remove_file(entry.path())?;
                }
            }
        }
        // Group graphs and group codes live at the generation root, not
        // inside a segment directory; the appendable-tail graph keeps the
        // legacy per-segment naming and was removed by the sweep above.
        for entry in std::fs::read_dir(files.dir())?.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if entry.path().is_file()
                && (segment_hnsw::is_group_file(&name) || super::quant::is_group_file(&name))
            {
                std::fs::remove_file(entry.path())?;
            }
        }
        Ok(())
    }

    /// Replace the ANN tier and quantization declarations of a dense collection.
    ///
    /// Pure declaration swap: authoritative vectors and payloads are untouched,
    /// only the space's index and quantization declarations change. Derived
    /// graphs and codes are discarded first (in memory and on disk), so a crash
    /// at any point leaves either the old or the new declaration paired with
    /// no derived files — exact scan in both cases, never a new declaration
    /// served by graphs built for the old one. The single atomic `meta.bin`
    /// write publishes the declaration and the in-memory swap happens last, so
    /// there is no poison window: a failed publish keeps the old declaration
    /// on disk and restores its derived files through the rebuild marker below.
    ///
    /// The maintenance sweep picks the collection back up through the existing
    /// rebuild marker and republishes fresh graphs on the bulk queue; until
    /// then queries fall back to exact scan while `collection_info` already
    /// reports the new declaration. A declaration identical to the published
    /// one is a no-op success.
    pub fn update_index_and_quantization(
        &self,
        index: IndexConfig,
        quantization: Option<QuantizationConfig>,
    ) -> Result<()> {
        self.ensure_not_poisoned()?;
        match &index {
            IndexConfig::Hnsw(hnsw) => hnsw.validate()?,
            IndexConfig::Ivf(Some(ivf)) => ivf.validate()?,
            IndexConfig::Ivf(None) | IndexConfig::Flat => {}
        }
        let dim = self.inner.read().meta.vector_size;
        if let Some(qc) = &quantization {
            qc.validate(dim)?;
        }
        {
            let inner = self.inner.read();
            if inner.meta.index == index && inner.meta.quantization_config == quantization {
                return Ok(());
            }
        }
        // Serialize with checkpoint/compaction/builds: no derived file for the
        // old declaration may be written once the new one is published.
        let _guard = self.compact_mutex.lock();
        // Re-check under the lock so two concurrent updates cannot discard twice.
        {
            let inner = self.inner.read();
            if inner.meta.index == index && inner.meta.quantization_config == quantization {
                return Ok(());
            }
        }
        self.discard_derived_locked()?;
        // Drop the top-level code files the tier sweep above keeps (per-segment
        // codes went with it). The in-memory store is cleared with them so a crash
        // before the manifest below reopens with no codes either way.
        {
            let files = self.data_arc();
            *files.quant.write() = None;
            let dir = files.dir().to_path_buf();
            for name in ["quant.bin", "quant_meta.bin"] {
                let _ = std::fs::remove_file(dir.join(name));
            }
        }
        let data_dir = self.data_dir();
        let (meta, ivf_config) = {
            let inner = self.inner.read();
            let mut meta = inner.meta.clone();
            meta.index = index;
            meta.quantization_config = quantization;
            let ivf = match &meta.index {
                IndexConfig::Ivf(opt) => opt.clone(),
                _ => None,
            };
            (meta, ivf)
        };
        if let Err(err) = meta.save(&data_dir) {
            // The old declaration is still on disk with no derived files; let
            // the background sweep restore them instead of stranding exact scan.
            self.needs_rebuild.store(true, AtomicOrdering::Relaxed);
            return Err(err);
        }
        {
            let mut inner = self.inner.write();
            inner.meta = meta;
            inner.ivf_config = ivf_config;
            inner.last_drift_ratio = None;
        }
        self.hnsw_tombstones_pending
            .store(0, AtomicOrdering::Relaxed);
        // The sweep treats this like a post-compaction invalidation: same bulk
        // queue, same dedup key, same rebuild path.
        self.needs_rebuild.store(true, AtomicOrdering::Relaxed);
        Ok(())
    }

    /// Whether an index is published.
    pub fn has_index(&self) -> bool {
        let files = self.data_arc();
        !files.hnsw_segments.load().is_empty() || !files.ivf_segments.load().is_empty()
    }

    /// Number of slots waiting in the pending queue (not yet incorporated
    /// into the published index). Used by the sweep to schedule rebuilds
    /// when the index is published but has pending gaps.
    pub(crate) fn pending_len(&self) -> usize {
        self.pending.lock().len()
    }

    /// Swap-and-reset the post-compaction rebuild flag.
    pub(crate) fn take_needs_rebuild(&self) -> bool {
        self.needs_rebuild.swap(false, AtomicOrdering::Relaxed)
    }

    pub(crate) fn ivf_config_opt(&self) -> Option<IvfConfig> {
        let inner = self.inner.read();
        if !matches!(inner.meta.index, IndexConfig::Ivf(_)) {
            return None;
        }
        inner.ivf_config.clone()
    }

    /// Effective HNSW configuration, or `None` when the collection is not an
    /// HNSW collection.
    pub(crate) fn hnsw_config_opt(&self) -> Option<HnswConfig> {
        let inner = self.inner.read();
        match &inner.meta.index {
            IndexConfig::Hnsw(cfg) => Some(cfg.clone()),
            _ => None,
        }
    }

    /// Current index state for [`CollectionInfo`](crate::types::CollectionInfo).
    pub fn index_info(&self) -> Option<IndexInfo> {
        let files = self.data_arc();
        let (building, build_inserted, build_points_total) = self.build_progress();
        let hnsw_segments = files.hnsw_segments.load();
        if !hnsw_segments.is_empty() {
            let nodes: u64 = hnsw_segments
                .iter()
                .map(|segment| segment.graph.built_at_live_count())
                .sum();
            let overwrites: u64 = hnsw_segments
                .iter()
                .map(|segment| segment.graph.overwrites_since_build())
                .sum();
            let stale = hnsw_segments
                .iter()
                .map(|segment| segment.graph.stale_ratio())
                .fold(0.0f64, f64::max);
            let first = &hnsw_segments[0].graph;
            return Some(IndexInfo {
                index_kind: IndexKind::Hnsw,
                lists: 0,
                nprobe_default: 0,
                m: first.m(),
                ef_construct: first.ef_construct(),
                ef_search_default: first.default_ef(),
                built_at_live_count: nodes,
                stale_overwrite_count: overwrites,
                stale_ratio: Some(stale),
                last_drift_ratio: None,
                building,
                build_inserted,
                build_points_total,
            });
        }
        let ivf_segments = files.ivf_segments.load();
        if !ivf_segments.is_empty() {
            let first = &ivf_segments[0].index;
            let lists: usize = ivf_segments
                .iter()
                .map(|segment| segment.index.list_count())
                .sum();
            return Some(IndexInfo {
                index_kind: IndexKind::Ivf,
                lists: lists as u32,
                nprobe_default: first.default_nprobe(),
                m: 0,
                ef_construct: 0,
                ef_search_default: 0,
                built_at_live_count: ivf_segments
                    .iter()
                    .map(|segment| segment.index.built_at_live_count())
                    .sum(),
                stale_overwrite_count: 0,
                stale_ratio: None,
                last_drift_ratio: self.inner.read().last_drift_ratio,
                building,
                build_inserted,
                build_points_total,
            });
        }
        // Nothing published: report a placeholder when an ANN tier is
        // configured, `None` for permanent exact-scan collections.
        let inner = self.inner.read();
        if matches!(inner.meta.index, IndexConfig::Flat) {
            None
        } else {
            Some(IndexInfo {
                index_kind: IndexKind::ExactScan,
                lists: 0,
                nprobe_default: 0,
                m: 0,
                ef_construct: 0,
                ef_search_default: 0,
                built_at_live_count: 0,
                stale_overwrite_count: 0,
                stale_ratio: None,
                last_drift_ratio: None,
                building,
                build_inserted,
                build_points_total,
            })
        }
    }
}
