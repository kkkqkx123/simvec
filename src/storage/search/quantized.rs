use std::collections::BinaryHeap;
use std::sync::Arc;
use std::time::Instant;

use memmap2::Mmap;
use rayon::prelude::*;

use super::super::keys::Keys;
use super::super::quant::{QuantQuery, QuantStore};
use super::super::vectors::Vectors;
use super::super::CollectionStore;
use crate::error::{Result, VectorSearchError};
use crate::metrics::SearchPath;
use crate::types::{PointId, SearchQuery, SearchResult};

use super::{ScoredSlot, SearchSnapshot};

/// Scoring inputs shared by every slot evaluation of one quantized scan:
/// the payload filter plus the preprocessed query and the code snapshot it
/// scores against. Bundles the values the hot `quant_scan_step` otherwise
/// threads as separate parameters. The metric and per-search norm serve
/// only the exact fallback for slots without stored codes.
pub(super) struct QuantScoring<'a> {
    pub query: &'a SearchQuery,
    pub q_snap: &'a [Arc<Mmap>],
    pub bytes_per_vector: usize,
    pub qq: &'a QuantQuery<'a>,
    pub metric: crate::types::DistanceMetric,
    pub query_norm: Option<f32>,
}

impl CollectionStore {
    pub(super) fn search_quantized(
        &self,
        query: &SearchQuery,
        snap: &SearchSnapshot<'_>,
        metric: crate::types::DistanceMetric,
        next_slot: u64,
        filtered: bool,
        started: Instant,
    ) -> Result<Vec<SearchResult>> {
        // Preprocess under a short-lived read lock; the parallel scan below
        // holds only an owned snapshot Arc, never the quant lock, so
        // concurrent rebuilds are never blocked by searches.
        let (bytes_per_vector, q_snap_arc, oversample, rescore, qq) = {
            let data = self.data_arc();
            let quant_guard = data.quant.read();
            let Some(quant) = quant_guard.as_ref() else {
                return Err(VectorSearchError::Internal(
                    "quantization not active".to_string(),
                ));
            };
            if !quant.is_ready() {
                return Err(VectorSearchError::Internal(
                    "quantization not ready".to_string(),
                ));
            }
            let bytes = quant.bytes_per_vector();
            if bytes == 0 {
                return Err(VectorSearchError::Internal(
                    "quant bytes per vector is zero".to_string(),
                ));
            }
            let default_oversample = match &quant.config().quant_type {
                crate::types::QuantizationType::Scalar { .. } => 2usize,
                crate::types::QuantizationType::Binary { .. } => 4usize,
                crate::types::QuantizationType::Product { .. } => 3usize,
            };
            let params = query.quantization.clone().unwrap_or_default();
            let oversample = params
                .oversampling
                .map(|o| (o.max(1.0).ceil() as usize).max(1))
                .unwrap_or(default_oversample);
            let rescore = params.default_rescore(&quant.config().quant_type);
            let snap: Arc<Vec<Arc<Mmap>>> = Arc::clone(&quant.snapshot());
            let qq = quant.encode_query(query.primary_vector(), metric)?;
            (bytes, snap, oversample, rescore, qq)
        };
        let k = query
            .offset
            .unwrap_or(0)
            .saturating_add(query.effective_limit());
        // Saturating width, bounded by the slots that exist: oversample is
        // at least 1, so this still covers k whenever k itself fits.
        let quant_k = k
            .saturating_mul(oversample.max(1))
            .min(next_slot as usize);
        let query_norm = crate::distance::query_norm_for_search(metric, query.primary_vector());
        let scoring = QuantScoring {
            query,
            q_snap: &q_snap_arc,
            bytes_per_vector,
            qq: &qq,
            metric,
            query_norm,
        };
        let (heap, fallback): (BinaryHeap<std::cmp::Reverse<ScoredSlot>>, Vec<(f32, u32)>) = (0
            ..next_slot as u32)
            .into_par_iter()
            .filter(|s| !snap.tombstones.bit(*s as usize))
            .fold(
                || (BinaryHeap::new(), Vec::new()),
                |mut acc, s| {
                    self.quant_scan_step(&mut acc.0, &mut acc.1, s, quant_k, &scoring, snap);
                    acc
                },
            )
            .reduce(
                || (BinaryHeap::new(), Vec::new()),
                |mut acc, other| {
                    for item in other.0.into_iter() {
                        if acc.0.len() < quant_k {
                            acc.0.push(item);
                        } else if let Some(std::cmp::Reverse(min)) = acc.0.peek() {
                            if item.0 > *min {
                                acc.0.pop();
                                acc.0.push(item);
                            }
                        }
                    }
                    acc.1.extend(other.1);
                    acc
                },
            );

        let mut quant_candidates: Vec<(f32, u32)> = heap
            .into_iter()
            .map(|std::cmp::Reverse(s)| (s.score, s.slot))
            .collect();
        // Slots without stored codes fall back to exact distances so the
        // quantized scan still covers the full live set.
        // If both heaps are empty, no candidate passed the filter.
        if quant_candidates.is_empty() && fallback.is_empty() {
            self.metrics.record_search(
                SearchPath::Quantized,
                filtered,
                query.effective_limit(),
                started.elapsed(),
            );
            return self.finish_scored(
                Vec::new(),
                query,
                &SearchSnapshot {
                    dim: snap.dim,
                    segment_slots: snap.segment_slots,
                    dtype_meta: snap.dtype_meta,
                    tombstones: snap.tombstones,
                    vsnap: snap.vsnap,
                    keysnap: snap.keysnap,
                    filter_mask: None,
                    payload_view: snap.payload_view,
                    hnsw_segments: &[],
                    ivf_segments: &[],
                },
            );
        }
        quant_candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));

        // Without rescoring, return quantized-score results directly
        // (truncated to k). Quantized scores are internally consistent with
        // the metric; Binary Hamming is only coarsely monotonic in the true
        // distance, which `QuantizationSearchParams::rescore` documents.
        // Exact-fallback slots keep their exact scores even in this mode so
        // no live slot is silently dropped.
        let final_scored = if !rescore {
            quant_candidates.truncate(k);
            quant_candidates.extend(fallback);
            quant_candidates
        } else {
            // Rerank the code-ordered candidates with authoritative vectors
            // through the shared exact rescorer, then merge the exact
            // fallback slots that never had codes.
            let mut reranked = self.rescore_exact(quant_candidates, true, query, snap);
            reranked.extend(fallback);
            reranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            reranked
        };

        self.metrics.record_search(
            SearchPath::Quantized,
            filtered,
            query.effective_limit(),
            started.elapsed(),
        );
        // Candidates already passed the full payload filter inside
        // `quant_scan_step`; re-filtering here would repeat every
        // key/payload read.
        self.finish_scored(
            final_scored,
            query,
            &SearchSnapshot {
                dim: snap.dim,
                segment_slots: snap.segment_slots,
                dtype_meta: snap.dtype_meta,
                tombstones: snap.tombstones,
                vsnap: snap.vsnap,
                keysnap: snap.keysnap,
                filter_mask: None,
                payload_view: snap.payload_view,
                hnsw_segments: &[],
                ivf_segments: &[],
            },
        )
    }

    /// Hot inner-loop function; parameters are kept flat for zero-cost
    /// inlining in the parallel iterator closure.
    pub(super) fn quant_scan_step(
        &self,
        heap: &mut BinaryHeap<std::cmp::Reverse<ScoredSlot>>,
        fallback: &mut Vec<(f32, u32)>,
        slot: u32,
        k: usize,
        scoring: &QuantScoring<'_>,
        snap: &SearchSnapshot<'_>,
    ) {
        // Fast pre-filter via bitmap for equality payload conditions, when present.
        if let Some(mask) = snap.filter_mask {
            if (slot as usize) >= mask.len() || !mask[slot as usize] {
                return;
            }
        }
        // Full payload filter fallback when bitmap not built (range, compound, etc.).
        // When a bitmap is present it only covers equality predicates, so we
        // still need to verify the full filter against payload. For pure
        // equality filters this double-checks but keeps correctness simple; the
        // bitmap already eliminated most non-matching slots cheaply.
        if let Some(filter) = &scoring.query.filter {
            let Some(id) = Keys::read_key_str(snap.keysnap, slot as usize)
                .ok()
                .flatten()
                .map(PointId::from_key_str)
            else {
                return;
            };
            let payload = match snap.payload_view {
                Some(ps) => ps.get(slot).ok().flatten(),
                None => self.read_payload_at(slot).ok().flatten(),
            };
            let ok = crate::filter::matches(filter, &id, payload.as_ref()).unwrap_or(false);
            if !ok {
                return;
            }
        }
        let Some(code) = QuantStore::read_slot(
            scoring.q_snap,
            slot as u64,
            snap.segment_slots,
            scoring.bytes_per_vector,
        ) else {
            // No stored code covers this slot, so score it exactly to keep
            // the full live set visible. The rescore pass leaves these
            // exact scores unchanged.
            let Some(v) = Vectors::read_slot_cow(
                snap.vsnap,
                slot as u64,
                snap.segment_slots,
                snap.dim,
                snap.dtype_meta,
            )
            .ok()
            .flatten() else {
                return;
            };
            let dist = crate::distance::distance_with_query_norm(
                scoring.metric,
                scoring.query.primary_vector(),
                &v,
                scoring.query_norm,
            );
            fallback.push((crate::distance::to_score(scoring.metric, dist), slot));
            return;
        };
        // Hot path: preprocessed query + code bytes only, no locks.
        let score = QuantStore::score_quantized_for_query(scoring.qq, code);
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
