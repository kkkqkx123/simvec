//! Search execution for a collection: routing to the published ANN tier or
//! the exact parallel scan, plus shared post-processing.
//!
//! All paths take their metadata and per-file views inside one read-lock
//! acquisition (so a concurrent background compaction cannot produce a
//! mixed-generation view), run on immutable snapshots without locks, and
//! share identical post-processing through [`finish_candidates`]: payload
//! filter, score threshold, top-K, offset/limit. Scores and semantics are
//! therefore path-independent.

use std::cmp::Ordering;
use std::sync::Arc;
use std::time::Instant;

use bitvec::prelude::*;

use super::keys::KeysView;
use super::segment_hnsw::SegmentHnsw;
use super::segment_ivf;
use super::{CollectionStore, SegmentPayloadStore, TombstoneBits};
use crate::error::{Result, VectorSearchError};
use crate::metrics::{SearchExecStats, SearchPath};
use crate::types::{SearchQuery, SearchResult};

mod ann;
mod exact;
mod finish;
mod quantized;

/// Snapshot of the immutable views used by a single search pass. All
/// fields are captured under one `inner.read()` acquisition so a concurrent
/// background compaction (which swaps every file under the write lock) cannot
/// produce a mixed-generation view. The payload store reference is captured
/// atomically via `ArcSwap::load()` to prevent compaction from swapping it
/// during the search.
struct SearchSnapshot<'a> {
    dim: usize,
    segment_slots: u32,
    dtype_meta: crate::storage::vectors::VectorDtypeMeta,
    tombstones: &'a TombstoneBits,
    vsnap: &'a [Arc<memmap2::Mmap>],
    keysnap: &'a KeysView,
    filter_mask: Option<&'a BitVec>,
    /// Snapshot of the payload store. Held via a read lock for the search
    /// duration so a concurrent compaction cannot swap the store (and renumber
    /// slots) while we are reading payloads.
    payload_view: Option<&'a SegmentPayloadStore>,
    hnsw_segments: &'a [SegmentHnsw],
    ivf_segments: &'a [segment_ivf::SegmentIvf],
}

impl CollectionStore {
    /// Search: route to the published ANN tier (HNSW by default) or the
    /// exact full scan. All paths share identical post-processing (payload
    /// filter, score threshold, top-K, offset/limit) through
    /// [`Self::finish_candidates`], so scores and semantics are
    /// path-independent.
    pub fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>> {
        self.search_inner(query, &mut None)
    }

    /// Like [`Self::search`], but also reports how the query executed
    /// ([`SearchExecStats`]): serving path, accuracy-retry passes, HNSW
    /// probe counts and the wall-clock split. The search runs to
    /// completion; this is an introspection surface, not a dry run.
    pub fn search_with_stats(
        &self,
        query: &SearchQuery,
    ) -> Result<(Vec<SearchResult>, SearchExecStats)> {
        let mut stats = Some(SearchExecStats::default());
        let results = self.search_inner(query, &mut stats)?;
        Ok((results, stats.unwrap_or_default()))
    }

    fn search_inner(
        &self,
        query: &SearchQuery,
        sink: &mut Option<SearchExecStats>,
    ) -> Result<Vec<SearchResult>> {
        query.validate_nonempty()?;
        query.validate_thresholds()?;
        self.storage.validate_query_window(
            query.offset.unwrap_or(0),
            query.effective_limit(),
        )?;
        let started = Instant::now();
        // Take the metadata and all per-file views inside one read-lock
        // acquisition so a concurrent background compaction (which swaps
        // every file under the write lock) cannot produce a mixed-generation
        // view. Only the atomic loads happen under the lock; the actual scan
        // runs on immutable snapshots. `pending` must be captured here too:
        // a slot enters pending only after its key/payload/vector are
        // visible in the current file generations (both happen under the
        // store write lock), so a pending slot is always covered by these
        // snapshots. Loading it later could surface a slot whose key is
        // missing from the older key generation.
        //
        // The payload store is snapshotted atomically via ArcSwap so it
        // cannot be swapped by a concurrent compaction during the search.
        // One generation guard covers every file view below; compaction
        // cannot swap half of the file set into this search pass. The files
        // guard is loaded while holding the metadata read lock so a
        // concurrent publish cannot pair new metadata with old files.
        let (
            data,
            dim,
            metric,
            segment_slots,
            dtype_meta,
            next_slot,
            tombstones,
            vsnap,
            keysnap,
            filter_mask,
            pending,
            hnsw_segments,
            ivf_segments,
        ) = {
            let inner = self.inner.read();
            let data = self.data();
            if query.primary_vector().len() != inner.meta.vector_size {
                return Err(VectorSearchError::InvalidVectorDimension {
                    expected: inner.meta.vector_size,
                    actual: query.primary_vector().len(),
                });
            }
            let mask = query.filter.as_ref().and_then(|f| {
                let capacity = inner.meta.slot_capacity as usize;
                // Prefer per-field index acceleration (declared fields plus
                // id-directory resolution); when no condition could be
                // accelerated fall back to the auto-populated equality
                // bitmap, and finally to no mask at all.
                match inner.payload_indexes.plan_filter_with_ids(
                    f,
                    capacity,
                    Some(&|id| inner.lookup_slot(id)),
                ) {
                    plan if plan.pre_mask.is_some() => plan.pre_mask,
                    _ => inner.filter_bitmap.build_mask(f),
                }
            });
            let dtype_meta = data.vectors.dtype_meta();
            let tombstones = data.tombstones.load();
            let vsnap = data.vectors.snapshot();
            let keysnap = data.keys.snapshot();
            let pending = self.pending.lock().clone();
            let hnsw_segments = data.hnsw_segments.load();
            let ivf_segments = data.ivf_segments.load();
            (
                data,
                inner.meta.vector_size,
                inner.meta.distance,
                inner.meta.segment_slots,
                dtype_meta,
                inner.meta.next_slot,
                tombstones,
                vsnap,
                keysnap,
                mask,
                pending,
                hnsw_segments,
                ivf_segments,
            )
        };
        // Pure vector queries skip the payload snapshot: no filter and no
        // payload echo means the view is never read below.
        let need_payload = query.filter.is_some()
            || query
                .with_payload
                .unwrap_or(crate::types::DEFAULT_WITH_PAYLOAD);
        let ps_guard = need_payload.then(|| data.payload_store.load());
        let payload_view: Option<&SegmentPayloadStore> = ps_guard
            .as_ref()
            .and_then(|guard| (**guard).as_ref().as_ref());
        let filtered = query.filter.is_some();
        let snap = SearchSnapshot {
            dim,
            segment_slots,
            dtype_meta,
            tombstones: &tombstones,
            vsnap: &vsnap,
            keysnap: &keysnap,
            filter_mask: filter_mask.as_ref(),
            payload_view,
            hnsw_segments: &hnsw_segments,
            ivf_segments: &ivf_segments,
        };
        if !snap.hnsw_segments.is_empty() {
            let selective = snap
                .filter_mask
                .as_ref()
                .is_some_and(|m| m.count_ones() <= snap.hnsw_segments[0].graph.default_ef());
            let (results, path) = if selective {
                (
                    self.search_exact(query, &snap, metric, next_slot, filtered, started)?,
                    SearchPath::Exact,
                )
            } else {
                (
                    self.search_segmented_hnsw(query, &snap, &pending, started, sink.as_mut())?,
                    SearchPath::Hnsw,
                )
            };
            fill_exec_stats(
                sink,
                path,
                filtered,
                query.effective_limit(),
                results.len(),
                started,
            );
            return Ok(results);
        }
        if !snap.ivf_segments.is_empty() {
            let results = self.search_segmented_ivf(query, &snap, &pending, sink.as_mut());
            self.metrics.record_search(
                SearchPath::Ivf,
                filtered,
                query.effective_limit(),
                started.elapsed(),
            );
            if let Ok(results) = &results {
                fill_exec_stats(
                    sink,
                    SearchPath::Ivf,
                    filtered,
                    query.effective_limit(),
                    results.len(),
                    started,
                );
            }
            return results;
        }

        // Quantized path: when quantization is active and ready, do a coarse
        // quantized scan for `k * oversample` then rerank with exact vectors.
        // This is a derived storage optimization over the exact scan; recall is
        // traded for 4x-32x memory reduction. `quantization.ignore/exact`
        // opts out per query.
        let quant_params = query.quantization.clone().unwrap_or_default();
        if self.has_quantization() && !quant_params.ignore && !quant_params.exact {
            // Try the quantized path; if it fails (corrupt quant file) fall
            // back to exact scan transparently.
            let quant_result =
                self.search_quantized(query, &snap, metric, next_slot, filtered, started);
            if let Ok(results) = quant_result {
                fill_exec_stats(
                    sink,
                    SearchPath::Quantized,
                    filtered,
                    query.effective_limit(),
                    results.len(),
                    started,
                );
                return Ok(results);
            }
            // Fall through to exact on error.
        }

        let results = self.search_exact(query, &snap, metric, next_slot, filtered, started)?;
        fill_exec_stats(
            sink,
            SearchPath::Exact,
            filtered,
            query.effective_limit(),
            results.len(),
            started,
        );
        Ok(results)
    }
}

/// Fill the caller-visible execution stats after one search pass.
fn fill_exec_stats(
    sink: &mut Option<SearchExecStats>,
    path: SearchPath,
    filtered: bool,
    k: usize,
    results: usize,
    started: Instant,
) {
    if let Some(stats) = sink.as_mut() {
        stats.path = path.as_str().to_string();
        stats.filtered = filtered;
        stats.k = k;
        stats.results = results;
        stats.elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    }
}

/// A (score, slot) pair ordered by score for the top-K heap.
#[derive(Clone, Copy, Debug)]
struct ScoredSlot {
    score: f32,
    slot: u32,
}

impl PartialEq for ScoredSlot {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.slot == other.slot
    }
}

impl Eq for ScoredSlot {}

impl PartialOrd for ScoredSlot {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ScoredSlot {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then(self.slot.cmp(&other.slot))
    }
}
