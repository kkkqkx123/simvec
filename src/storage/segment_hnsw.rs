//! Per-segment HNSW files for dense collections.
//!
//! Each completed segment owns one graph whose node ids are local to that
//! segment. A missing or corrupt file only removes that segment's ANN
//! acceleration; its points stay searchable through the exact-scan fallback.
//!
//! Serving shape is [`SegmentGraph`]: a frozen segment serves search from a
//! resident [`FrozenHnsw`] view (compressed links, no heap nodes), while any
//! mutation (incremental insert into the growing first segment, delete
//! healing) materializes that segment back to a heap [`HnswIndex`] first.
//! Overwrites only bump the staleness counter either way.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;

use crate::error::Result;
use crate::index::hnsw::FrozenHnsw;
use crate::index::HnswIndex;
use crate::types::HnswConfig;

/// Serving graph of one segment: resident view until the first mutation.
#[derive(Clone)]
pub(super) enum SegmentGraph {
    Resident {
        frozen: FrozenHnsw,
        config: HnswConfig,
    },
    Materialized {
        index: Arc<HnswIndex>,
    },
}

impl SegmentGraph {
    /// Heap graph for mutation, materializing a frozen segment on demand.
    /// The caller must hold the store write lock or the build mutex (the
    /// same serialization the heap path already relied on); the swapped-in
    /// graph is published by replacing the whole segment list, exactly like
    /// the drain path does today.
    fn ensure_materialized(
        &mut self,
        metrics: &Arc<crate::metrics::Metrics>,
    ) -> Result<Arc<HnswIndex>> {
        match self {
            SegmentGraph::Materialized { index } => Ok(Arc::clone(index)),
            graph @ SegmentGraph::Resident { .. } => {
                let SegmentGraph::Resident { frozen, config } = graph else {
                    unreachable!("matched Resident");
                };
                let mut index = frozen.materialize_index(config)?;
                index.set_metrics(Arc::clone(metrics));
                let index = Arc::new(index);
                *graph = SegmentGraph::Materialized {
                    index: Arc::clone(&index),
                };
                Ok(index)
            }
        }
    }

    fn as_resident(&self) -> Option<&FrozenHnsw> {
        match self {
            SegmentGraph::Resident { frozen, .. } => Some(frozen),
            SegmentGraph::Materialized { .. } => None,
        }
    }

    /// Whether this segment still serves from the resident view.
    #[cfg(test)]
    pub(super) fn is_resident(&self) -> bool {
        matches!(self, SegmentGraph::Resident { .. })
    }

    pub(super) fn default_ef(&self) -> usize {
        match self {
            SegmentGraph::Resident { frozen, .. } => frozen.default_ef(),
            SegmentGraph::Materialized { index } => index.default_ef(),
        }
    }

    pub(super) fn iterative_rounds(&self) -> usize {
        match self {
            SegmentGraph::Resident { frozen, .. } => frozen.iterative_rounds(),
            SegmentGraph::Materialized { index } => index.iterative_rounds(),
        }
    }

    pub(super) fn scan_tuple_budget(&self) -> Option<u64> {
        match self {
            SegmentGraph::Resident { frozen, .. } => frozen.scan_tuple_budget(),
            SegmentGraph::Materialized { index } => index.scan_tuple_budget(),
        }
    }

    pub(super) fn m(&self) -> usize {
        match self {
            SegmentGraph::Resident { frozen, .. } => frozen.m(),
            SegmentGraph::Materialized { index } => index.m(),
        }
    }

    pub(super) fn ef_construct(&self) -> usize {
        match self {
            SegmentGraph::Resident { frozen, .. } => frozen.ef_construct(),
            SegmentGraph::Materialized { index } => index.ef_construct(),
        }
    }

    pub(super) fn node_count(&self) -> usize {
        match self {
            SegmentGraph::Resident { frozen, .. } => frozen.node_count(),
            SegmentGraph::Materialized { index } => index.node_count(),
        }
    }

    pub(super) fn built_at_live_count(&self) -> u64 {
        match self {
            SegmentGraph::Resident { frozen, .. } => frozen.built_at_live_count(),
            SegmentGraph::Materialized { index } => index.built_at_live_count(),
        }
    }

    pub(super) fn overwrites_since_build(&self) -> u64 {
        match self {
            SegmentGraph::Resident { frozen, .. } => frozen.overwrites_since_build(),
            SegmentGraph::Materialized { index } => index.overwrites_since_build(),
        }
    }

    pub(super) fn stale_ratio(&self) -> f64 {
        match self {
            SegmentGraph::Resident { frozen, .. } => frozen.stale_ratio(),
            SegmentGraph::Materialized { index } => index.stale_ratio(),
        }
    }

    /// Whether the node table covers every slot below `slots` with no holes.
    pub(super) fn covers_all(&self, slots: usize) -> bool {
        match self {
            // Resident views are dense from slot 0 by file construction.
            SegmentGraph::Resident { frozen, .. } => frozen.covers_all(slots),
            SegmentGraph::Materialized { index } => index.covers_all(slots),
        }
    }

    /// Overwrite of an already-graphed slot: keep the graph position and
    /// only count staleness, on either backing.
    pub(super) fn note_overwrite(&self) {
        match self {
            SegmentGraph::Resident { frozen, .. } => frozen.note_overwrite(),
            // Same early-return accounting as a re-insert that hits the
            // already-present branch.
            SegmentGraph::Materialized { index } => index.note_overwrite(),
        }
    }

    /// Insert a brand-new slot (growing first segment only). A resident
    /// segment materializes first; the caller publishes the swapped list.
    pub(super) fn insert_new(
        &mut self,
        slot: u32,
        vector: &[f32],
        vectors: &[Arc<Mmap>],
        segment_slots: u32,
        slot_base: u32,
        dtype: crate::storage::vectors::VectorDtypeMeta,
        metrics: &Arc<crate::metrics::Metrics>,
    ) {
        // A resident segment that already covers `slot` cannot take a truly
        // new slot; count it as an overwrite instead of materializing.
        if let Some(frozen) = self.as_resident() {
            if (slot as usize) < frozen.node_count() {
                frozen.note_overwrite();
                return;
            }
        }
        let Ok(index) = self.ensure_materialized(metrics) else {
            return;
        };
        index.insert_with_dtype(slot, vector, vectors, segment_slots, slot_base, dtype);
    }

    /// Delete healing for one slot. Materializes a resident segment first;
    /// the caller publishes the swapped list.
    pub(super) fn heal_deleted_with_dtype(
        &mut self,
        slot: u32,
        vectors: &[Arc<Mmap>],
        segment_slots: u32,
        slot_base: u32,
        deleted: impl Fn(u32) -> bool,
        dtype: crate::storage::vectors::VectorDtypeMeta,
        metrics: &Arc<crate::metrics::Metrics>,
    ) {
        let Ok(index) = self.ensure_materialized(metrics) else {
            return;
        };
        index.heal_deleted_with_dtype(
            slot,
            vectors,
            segment_slots,
            slot_base,
            deleted,
            dtype,
        );
    }

    pub(super) fn probe_candidates(
        &self,
        query: &[f32],
        ef: usize,
        k: usize,
        ctx: &crate::index::hnsw::HnswSearchContext<'_>,
    ) -> Result<Vec<(f32, u32)>> {
        match self {
            SegmentGraph::Resident { frozen, .. } => frozen.probe_candidates(query, ef, k, ctx),
            SegmentGraph::Materialized { index } => index.probe_candidates(query, ef, k, ctx),
        }
    }

    pub(super) fn probe_candidates_iterative(
        &self,
        query: &[f32],
        ef: usize,
        k: usize,
        max_iterations: usize,
        max_scan_tuples: Option<u64>,
        ctx: &crate::index::hnsw::HnswSearchContext<'_>,
    ) -> Result<Vec<(f32, u32)>> {
        match self {
            SegmentGraph::Resident { frozen, .. } => {
                frozen.probe_candidates_iterative(query, ef, k, max_iterations, max_scan_tuples, ctx)
            }
            SegmentGraph::Materialized { index } => {
                index.probe_candidates_iterative(query, ef, k, max_iterations, max_scan_tuples, ctx)
            }
        }
    }
}

/// One published segment graph.
#[derive(Clone)]
pub(super) struct SegmentHnsw {
    pub start: u32,
    pub end: u32,
    pub graph: SegmentGraph,
    /// Codes for this segment, indexed by segment-local slot. `None` means
    /// the graph is traversed with exact vectors.
    pub quant: Option<Arc<Vec<Arc<Mmap>>>>,
}

impl SegmentHnsw {
    /// Serving wrapper around a resident file view (open and rebuild paths).
    pub(super) fn resident(
        start: u32,
        end: u32,
        frozen: FrozenHnsw,
        config: HnswConfig,
        quant: Option<Arc<Vec<Arc<Mmap>>>>,
    ) -> Self {
        Self {
            start,
            end,
            graph: SegmentGraph::Resident { frozen, config },
            quant,
        }
    }
}

/// File holding the graph of the segment starting at `start`.
pub(crate) fn file_name(start: u32) -> String {
    format!("hnsw_seg_{start:010}.bin")
}

pub(crate) fn file_path(dir: &Path, start: u32) -> PathBuf {
    super::segments::segment_dir(dir, start).join(file_name(start))
}

pub(super) fn is_segment_file(name: &str) -> bool {
    name.starts_with("hnsw_seg_") && name.ends_with(".bin")
}
