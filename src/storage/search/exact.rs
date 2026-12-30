use std::collections::BinaryHeap;
use std::time::Instant;

use rayon::prelude::*;

use super::super::keys::Keys;
use super::super::vectors::Vectors;
use super::super::CollectionStore;
use crate::error::Result;
use crate::metrics::SearchPath;
use crate::types::{PointId, SearchQuery, SearchResult};

use super::{ScoredSlot, SearchSnapshot};

/// Scoring inputs shared by every slot evaluation of one exact scan: the
/// metric, the query and its precomputed norm (one norm per search instead
/// of one per slot). Bundles the three values callers otherwise thread
/// through each `exact_scan_step` call.
pub(super) struct ExactScoring<'a> {
    pub metric: crate::types::DistanceMetric,
    pub query: &'a SearchQuery,
    pub query_norm: Option<f32>,
}

/// Per-segment scan context shared by every slot evaluation of one exact
/// segment scan: heap width, the segment's vector mapping, the scoring
/// bundle and the shared snapshot. One reference replaces five loose
/// arguments on the hot per-slot call, and the scoring bundle is built once
/// per segment instead of once per slot.
pub(super) struct ExactScanEnv<'a, 'q> {
    pub k: usize,
    pub mapping: &'a std::sync::Arc<memmap2::Mmap>,
    pub snap: &'a SearchSnapshot<'a>,
    pub scoring: ExactScoring<'q>,
}

impl CollectionStore {
    /// Parallel exact scan with streaming top-K over every live slot.
    /// The parallel heap avoids materializing the full (score, slot) set,
    /// cutting peak memory to O(k). The heap only ever holds slots that
    /// already passed the full payload filter (bitmap pre-check plus
    /// `matches`), so the shared post-processing below must not filter a
    /// second time.
    pub(super) fn search_exact(
        &self,
        query: &SearchQuery,
        snap: &SearchSnapshot<'_>,
        metric: crate::types::DistanceMetric,
        next_slot: u64,
        filtered: bool,
        started: Instant,
    ) -> Result<Vec<SearchResult>> {
        let k = query
            .offset
            .unwrap_or(0)
            .saturating_add(query.effective_limit());
        let query_norm = crate::distance::query_norm_for_search(metric, query.primary_vector());
        let scan_started = Instant::now();
        // One task per segment instead of one range split per thread: the
        // local range walks slots in order, so no per-slot division is paid
        // to resolve the segment. Tasks merge the same way as before.
        let seg_slots = snap.segment_slots as u64;
        let stride = snap.dtype_meta.bytes_per_vector(snap.dim);
        let heap: BinaryHeap<std::cmp::Reverse<ScoredSlot>> = (0..snap.vsnap.len())
            .into_par_iter()
            .filter_map(|seg| {
                if seg_slots == 0 || stride == 0 {
                    return None;
                }
                let start = seg as u64 * seg_slots;
                if start >= next_slot {
                    return None;
                }
                let mapping = &snap.vsnap[seg];
                let local_end = (next_slot - start).min(mapping.len() as u64 / stride as u64);
                let env = ExactScanEnv {
                    k,
                    mapping,
                    snap,
                    scoring: ExactScoring {
                        metric,
                        query,
                        query_norm,
                    },
                };
                let mut acc = BinaryHeap::with_capacity(k.min(local_end as usize));
                for local in 0..local_end {
                    let slot = (start + local) as u32;
                    if snap.tombstones.bit(slot as usize) {
                        continue;
                    }
                    // The exact path only reads keys, vectors, tombstones,
                    // the filter mask and the payload view; the ANN segment
                    // slices are never touched, so the shared snapshot is
                    // passed through instead of being rebuilt per slot.
                    self.exact_scan_step(&mut acc, slot, local, &env);
                }
                Some(acc)
            })
            .reduce(
                BinaryHeap::new,
                |mut acc, other| {
                    for item in other.into_iter() {
                        if acc.len() < k {
                            acc.push(item);
                        } else if let Some(std::cmp::Reverse(min)) = acc.peek() {
                            if item.0 > *min {
                                acc.pop();
                                acc.push(item);
                            }
                        }
                    }
                    acc
                },
            );

        self.metrics
            .record_search_exact_scan(scan_started.elapsed());
        let merge_started = Instant::now();
        let mut candidates: Vec<(f32, u32)> = heap
            .into_iter()
            .map(|std::cmp::Reverse(s)| (s.score, s.slot))
            .collect();
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        self.metrics
            .record_search_exact_merge(merge_started.elapsed());

        self.metrics.record_search(
            SearchPath::Exact,
            filtered,
            query.effective_limit(),
            started.elapsed(),
        );
        // `finish_scored` ignores the filter mask and the ANN segment
        // slices, so the shared snapshot is reused as is.
        let finish_started = Instant::now();
        let scored = self.finish_scored(candidates, query, snap);
        self.metrics
            .record_search_exact_finish(finish_started.elapsed());
        scored
    }

    /// Single live-slot evaluation for the streaming exact scan.
    ///
    /// The payload filter is evaluated inline so the heap is only ever
    /// populated with candidates that pass the filter; stale data (missing
    /// key/payload) is silently skipped, mirroring the IVF index path's
    /// `filter_map` behaviour.
    pub(super) fn exact_scan_step(
        &self,
        heap: &mut BinaryHeap<std::cmp::Reverse<ScoredSlot>>,
        slot: u32,
        local: u64,
        env: &ExactScanEnv<'_, '_>,
    ) {
        let ExactScoring { query, .. } = &env.scoring;
        let mapping = env.mapping;
        let k = env.k;
        let snap = env.snap;
        let scoring = &env.scoring;
        let SearchSnapshot {
            keysnap,
            payload_view,
            filter_mask,
            ..
        } = snap;
        // Fast bitmap pre-filter for equality payload conditions: skipped
        // slots never pay the key/payload reads below. Slots without filter
        // coverage fall through to the full check, so the mask can only
        // remove work, never results.
        if let Some(mask) = filter_mask {
            if (slot as usize) >= mask.len() || !mask[slot as usize] {
                return;
            }
        }
        if let Some(filter) = &query.filter {
            let Some(id) = Keys::read_key_str(keysnap, slot as usize)
                .ok()
                .flatten()
                .map(PointId::from_key_str)
            else {
                return;
            };
            let payload = match payload_view {
                Some(ps) => ps.get(slot).ok().flatten(),
                None => self.read_payload_at(slot).ok().flatten(),
            };
            let ok = crate::filter::matches(filter, &id, payload.as_ref()).unwrap_or(false);
            if !ok {
                return;
            }
        }
        let Some(v) = Vectors::read_mapped_cow(mapping, local, snap.dim, snap.dtype_meta)
            .ok()
            .flatten()
        else {
            return;
        };
        let dist = crate::distance::distance_with_query_norm(
            scoring.metric,
            query.primary_vector(),
            &v,
            scoring.query_norm,
        );
        let score = crate::distance::to_score(scoring.metric, dist);
        let item = ScoredSlot { score, slot };
        if heap.len() < k {
            heap.push(std::cmp::Reverse(item));
        } else if let Some(std::cmp::Reverse(min)) = heap.peek() {
            if item > *min {
                heap.pop();
                heap.push(std::cmp::Reverse(item));
            }
        }
    }
}
