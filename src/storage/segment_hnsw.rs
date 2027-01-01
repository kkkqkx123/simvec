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
use crate::index::hnsw::{FrozenHnsw, HnswProbeStats, SegmentVectors};
use crate::index::HnswIndex;
use crate::types::HnswConfig;

/// Serving graph of one segment: resident view until the first mutation.
/// The frozen variant is boxed: a memory-mapped resident view dwarfs the
/// shared heap pointer, and every dispatch goes through method calls that
/// auto-deref.
#[derive(Clone)]
pub(super) enum SegmentGraph {
    Resident {
        frozen: Box<FrozenHnsw>,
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
    ///
    /// Callers on the write/delete path must not use this: materializing a
    /// frozen group allocates one heap node per covered slot without any
    /// build reservation. Those paths keep the frozen serving view and leave
    /// the slot to exact scan / a budgeted group rebuild instead.
    #[allow(dead_code)]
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

    /// Bulk-add overwrite staleness when a serving repair rebuild replaces a
    /// graph that already observed overwrites.
    pub(super) fn add_overwrites(&self, count: u64) {
        if count == 0 {
            return;
        }
        match self {
            SegmentGraph::Resident { frozen, .. } => frozen.add_overwrites(count),
            SegmentGraph::Materialized { index } => index.add_overwrites(count),
        }
    }

    /// Insert a brand-new slot (growing first segment only) into an already
    /// materialized heap graph. Returns `false` when the segment serves from
    /// the frozen resident view: the caller must keep the slot pending /
    /// scheduled for a budgeted group rebuild instead of materializing the
    /// whole group on a write path.
    pub(super) fn insert_new(
        &mut self,
        slot: u32,
        vector: &[f32],
        source: &SegmentVectors<'_>,
    ) -> bool {
        match self {
            SegmentGraph::Resident { frozen, .. } => {
                if (slot as usize) < frozen.node_count() {
                    frozen.note_overwrite();
                }
                false
            }
            SegmentGraph::Materialized { index } => {
                index.insert_with_dtype(slot, vector, source);
                true
            }
        }
    }

    /// Delete healing for one slot on an already materialized heap graph.
    /// A frozen resident segment is left untouched (no heap materialization
    /// on the delete path): the tombstone filter already hides the slot and
    /// the periodic / compaction repair rebuilds the graph under the build
    /// budget.
    pub(super) fn heal_deleted_with_dtype(
        &mut self,
        slot: u32,
        source: &SegmentVectors<'_>,
        deleted: impl Fn(u32) -> bool,
    ) {
        if let SegmentGraph::Materialized { index } = self {
            index.heal_deleted_with_dtype(slot, source, deleted);
        }
    }

    /// Same fan-out as the segment-graph probe, plus the summed layer-0
    /// beam counts for the one-shot query profiler. The normal search path
    /// keeps calling the stats variant and ignores the counts unless the
    /// profiler is armed.
    pub(super) fn probe_candidates_with_stats(
        &self,
        ef: usize,
        k: usize,
        ctx: &crate::index::hnsw::HnswSearchContext<'_>,
    ) -> Result<(Vec<(f32, u32)>, HnswProbeStats)> {
        match self {
            SegmentGraph::Resident { frozen, .. } => frozen.probe_candidates_with_stats(ef, k, ctx),
            SegmentGraph::Materialized { index } => index.probe_candidates_with_stats(ef, k, ctx),
        }
    }

    /// Same fan-out as the iterative segment-graph probe, plus the summed
    /// layer-0 beam counts for the one-shot query profiler.
    pub(super) fn probe_candidates_iterative_with_stats(
        &self,
        ef: usize,
        k: usize,
        max_iterations: usize,
        max_scan_tuples: Option<u64>,
        ctx: &crate::index::hnsw::HnswSearchContext<'_>,
    ) -> Result<(Vec<(f32, u32)>, HnswProbeStats)> {
        match self {
            SegmentGraph::Resident { frozen, .. } => frozen.probe_candidates_iterative_with_stats(
                ef,
                k,
                max_iterations,
                max_scan_tuples,
                ctx,
            ),
            SegmentGraph::Materialized { index } => index.probe_candidates_iterative_with_stats(
                ef,
                k,
                max_iterations,
                max_scan_tuples,
                ctx,
            ),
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
            graph: SegmentGraph::Resident {
                frozen: Box::new(frozen),
                config,
            },
            quant,
        }
    }
}

/// File holding the graph of the group starting at `start`.
///
/// Group graphs live at the generation root, not inside a segment
/// directory: a group spans segments, so no single segment owns it. The
/// name cannot collide with per-segment `hnsw_seg_*` files (which only a
/// no-backcompat cleanup removes) or with the appendable-tail graph (which
/// keeps the per-segment naming at the tail boundary).
pub(crate) fn group_file_name(start: u32) -> String {
    format!("hnsw_grp_{start:010}.bin")
}

/// Path of one HNSW group graph without creating anything: read paths use
/// this so opening a store never mutates the directory it inspects.
pub(crate) fn group_file_path(dir: &Path, start: u32) -> PathBuf {
    dir.join(group_file_name(start))
}

pub(super) fn is_group_file(name: &str) -> bool {
    name.starts_with("hnsw_grp_") && name.ends_with(".bin")
}
pub(crate) fn file_name(start: u32) -> String {
    format!("hnsw_seg_{start:010}.bin")
}

pub(crate) fn file_path(dir: &Path, start: u32) -> PathBuf {
    super::segments::segment_dir(dir, start).join(file_name(start))
}

pub(super) fn is_segment_file(name: &str) -> bool {
    name.starts_with("hnsw_seg_") && name.ends_with(".bin")
}
