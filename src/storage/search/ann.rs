use rayon::prelude::*;
use std::sync::OnceLock;
use std::time::Instant;

use super::super::quant::QuantQuery;
use super::super::vectors::Vectors;
use super::super::CollectionStore;
use crate::error::Result;
use crate::index::hnsw::{HnswProbeStats, HnswQuantCtx, HnswSearchContext};
use crate::index::{IvfSearchContext, MmapVectorAccess};
use crate::metrics::{SearchExecStats, SearchPath, SearchRetry};
use crate::types::{SearchQuery, SearchResult};

use super::SearchSnapshot;

/// One-shot query profiler, armed by `SIMVEC_QUERY_PROFILE=1`.
///
/// When unset (the normal case) the search path pays no extra timing: the
/// flag is parsed once per process and every profile branch is skipped.
/// When armed, each HNSW search logs one line with the entry-criterion
/// numbers for the grouping review (segments, ef, merged candidates,
/// layer-0 visited/decoded counts) plus the probe/merge/finish split in
/// milliseconds. Diagnostic only; never part of correctness or timing
/// gates.
fn query_profile_enabled() -> bool {
    static ARMED: OnceLock<bool> = OnceLock::new();
    *ARMED.get_or_init(|| {
        std::env::var("SIMVEC_QUERY_PROFILE").is_ok_and(|v| !(v.is_empty() || v == "0"))
    })
}

/// One segment's probe output: candidate (score, segment-local id) pairs
/// plus the beam stats collected while probing.
type SegmentHits = (Vec<(f32, u32)>, HnswProbeStats);

/// One profiler line for a single HNSW pass. Bundles the same-typed widths
/// and timings so a call site cannot transpose them positionally.
/// `merge_ms` covers pending merge plus exact rescore (rescore only runs
/// with quantization); `stage` names the pass
/// (`probe`, `iterative`, `ef-doubling`).
struct ProfileEvent<'a> {
    stage: &'a str,
    segments: usize,
    ef: usize,
    k: usize,
    candidates: usize,
    stats: HnswProbeStats,
    probe_ms: f64,
    merge_ms: f64,
    finish_ms: f64,
}

/// Emit one profiler line. Diagnostic only.
fn log_query_profile(ev: ProfileEvent<'_>) {
    eprintln!(
        "[simvec-query-profile] stage={} segments={} ef={} k={} \
         candidates={} visited={} decoded={} \
         probe_ms={:.2} merge_ms={:.2} finish_ms={:.2}",
        ev.stage, ev.segments, ev.ef, ev.k, ev.candidates, ev.stats.visited,
        ev.stats.decoded, ev.probe_ms, ev.merge_ms, ev.finish_ms,
    );
}

impl CollectionStore {
    /// Probe every published IVF segment and merge the results before the
    /// shared filter / score / top-K tail. Probe width doubling is applied to
    /// all segments together so segment order cannot change the answer.
    pub(super) fn search_segmented_ivf(
        &self,
        query: &SearchQuery,
        snap: &SearchSnapshot<'_>,
        pending: &[u32],
        mut sink: Option<&mut SearchExecStats>,
    ) -> Result<Vec<SearchResult>> {
        let first = &snap.ivf_segments[0].index;
        let mut nprobe = first.clamp_nprobe(query.nprobe);
        let cap = first.max_probe_cap();
        let query_norm = crate::distance::query_norm_for_search(
            self.inner.read().meta.distance,
            query.primary_vector(),
        );
        loop {
            // Initial capacity is a hint only: bound it by the slots the
            // segments can actually probe (plus pending), never by the
            // caller's requested limit times the segment count.
            let covered_slots: usize = snap
                .ivf_segments
                .iter()
                .map(|segment| (segment.end - segment.start) as usize)
                .sum();
            let mut candidates = Vec::with_capacity(
                query
                    .effective_limit()
                    .saturating_mul(snap.ivf_segments.len().max(1))
                    .min(covered_slots.saturating_add(pending.len())),
            );
            for segment in snap.ivf_segments {
                let ctx = IvfSearchContext {
                    tombstones: snap.tombstones,
                    vectors: snap.vsnap,
                    segment_slots: snap.segment_slots,
                    slot_base: segment.start,
                    filter_mask: snap.filter_mask,
                    dtype_meta: snap.dtype_meta,
                    query_norm,
                };
                candidates.extend(segment.index.probe_candidates(
                    query.primary_vector(),
                    nprobe,
                    &[],
                    &ctx,
                )?);
            }
            let candidates = self.merge_pending(candidates, pending, query, snap);
            let results = self.finish_candidates(candidates, query, snap)?;
            let wanted = query.effective_limit();
            if query.filter.is_none() || results.len() >= wanted || nprobe >= cap {
                return Ok(results);
            }
            self.metrics
                .record_search_retry(SearchRetry::NprobeDoubling);
            if let Some(stats) = sink.as_deref_mut() {
                stats.retries += 1;
            }
            nprobe = (nprobe * 2).min(cap);
        }
    }

    /// Iterative expansion over every published segment graph: resume each
    /// segment from its discarded candidates with its own baked round cap
    /// and tuple budget, then merge the per-segment candidates before
    /// shared post-processing.
    pub(super) fn probe_segmented_hnsw_iterative(
        &self,
        query: &SearchQuery,
        ef: usize,
        snap: &SearchSnapshot<'_>,
        quant: Option<(&QuantQuery<'_>, usize)>,
    ) -> Result<(Vec<(f32, u32)>, HnswProbeStats)> {
        let query_norm = crate::distance::query_norm_for_search(
            self.inner.read().meta.distance,
            query.primary_vector(),
        );
        let limit = query.effective_limit();
        let query_vector = query.primary_vector();
        let access = MmapVectorAccess::new_with_dtype(
            snap.vsnap,
            snap.segment_slots,
            snap.dim,
            snap.dtype_meta,
        );
        // One task per segment: traversal is read-only against the shared
        // snapshot and merges in segment order, the same as the serial loop.
        // Thread-local traversal scratch keeps per-thread capacity. Beam
        // counts ride along with each segment so the profiler can sum them
        // with two integer adds per segment.
        let per_segment: Result<Vec<SegmentHits>> = snap
            .hnsw_segments
            .par_iter()
            .map(|segment| {
                let quant_ctx = match (quant, segment.quant.as_ref()) {
                    (Some((encoded, bytes)), Some(snapshot)) => Some(HnswQuantCtx {
                        bytes_per_vector: bytes,
                        slot_base: segment.start,
                        snapshot,
                        query: encoded,
                    }),
                    _ => None,
                };
                let ctx = HnswSearchContext {
                    query: query_vector,
                    tombstones: Some(snap.tombstones),
                    vectors: &access,
                    segment_slots: snap.segment_slots,
                    slot_base: segment.start,
                    filter_mask: snap.filter_mask,
                    quant: quant_ctx,
                    query_norm,
                };
                segment.graph.probe_candidates_iterative_with_stats(
                    ef,
                    limit,
                    segment.graph.iterative_rounds(),
                    segment.graph.scan_tuple_budget(),
                    &ctx,
                )
            })
            .collect();
        let mut candidates = Vec::new();
        let mut stats = HnswProbeStats::default();
        for (part, part_stats) in per_segment? {
            candidates.extend(part);
            stats.visited += part_stats.visited;
            stats.decoded += part_stats.decoded;
        }
        Ok((candidates, stats))
    }

    /// Probe every published segment graph with its own local-to-global slot
    /// base and merge the candidates before shared post-processing.
    pub(super) fn probe_segmented_hnsw(
        &self,
        query: &SearchQuery,
        ef: usize,
        snap: &SearchSnapshot<'_>,
        quant: Option<(&QuantQuery<'_>, usize)>,
    ) -> Result<(Vec<(f32, u32)>, HnswProbeStats)> {
        let query_norm = crate::distance::query_norm_for_search(
            self.inner.read().meta.distance,
            query.primary_vector(),
        );
        let limit = query.effective_limit();
        let query_vector = query.primary_vector();
        let access = MmapVectorAccess::new_with_dtype(
            snap.vsnap,
            snap.segment_slots,
            snap.dim,
            snap.dtype_meta,
        );
        // One task per segment: traversal is read-only against the shared
        // snapshot and merges in segment order, the same as the serial loop.
        // Beam counts ride along with each segment (two integer adds per
        // segment when summed below).
        let per_segment: Result<Vec<SegmentHits>> = snap
            .hnsw_segments
            .par_iter()
            .map(|segment| {
                let quant_ctx = match (quant, segment.quant.as_ref()) {
                    (Some((encoded, bytes)), Some(snapshot)) => Some(HnswQuantCtx {
                        bytes_per_vector: bytes,
                        slot_base: segment.start,
                        snapshot,
                        query: encoded,
                    }),
                    _ => None,
                };
                let ctx = HnswSearchContext {
                    query: query_vector,
                    tombstones: Some(snap.tombstones),
                    vectors: &access,
                    segment_slots: snap.segment_slots,
                    slot_base: segment.start,
                    filter_mask: snap.filter_mask,
                    quant: quant_ctx,
                    query_norm,
                };
                segment.graph.probe_candidates_with_stats(ef, limit, &ctx)
            })
            .collect();
        let mut candidates = Vec::new();
        let mut stats = HnswProbeStats::default();
        for (part, part_stats) in per_segment? {
            candidates.extend(part);
            stats.visited += part_stats.visited;
            stats.decoded += part_stats.decoded;
        }
        Ok((candidates, stats))
    }

    /// Segmented HNSW search: each completed segment contributes graph
    /// candidates and the appendable tail contributes exact-scanned pending
    /// slots. A short filtered result widens `ef` once, applied uniformly to
    /// every segment so segment order cannot change the answer.
    pub(super) fn search_segmented_hnsw(
        &self,
        query: &SearchQuery,
        snap: &SearchSnapshot<'_>,
        pending: &[u32],
        started: std::time::Instant,
        mut sink: Option<&mut SearchExecStats>,
    ) -> Result<Vec<SearchResult>> {
        let mut ef = query
            .hnsw_ef()
            .unwrap_or_else(|| snap.hnsw_segments[0].graph.default_ef());
        ef = self.storage.cap_ef_search_counted(ef, &self.metrics);
        let quant_params = query.quantization.clone().unwrap_or_default();
        let quant_enabled = self.has_quantization() && !quant_params.ignore && !quant_params.exact;
        let mut rescore = false;
        let mut encoded = None;
        let mut quant_bytes = 0usize;
        if quant_enabled {
            let data = self.data_arc();
            let guard = data.quant.read();
            if let Some(quant) = guard.as_ref().filter(|q| q.is_ready()) {
                match quant.encode_query(query.primary_vector(), self.inner.read().meta.distance) {
                    Ok(q) => {
                        quant_bytes = quant.bytes_per_vector();
                        let default_oversample = match &quant.config().quant_type {
                            crate::types::QuantizationType::Scalar { .. } => 2usize,
                            crate::types::QuantizationType::Binary { .. } => 4usize,
                            crate::types::QuantizationType::Product { .. } => 3usize,
                        };
                        let oversample = quant_params
                            .oversampling
                            .map(|o| (o.max(1.0).ceil() as usize).max(1))
                            .unwrap_or(default_oversample);
                        ef = self
                            .storage
                            .cap_ef_search_counted(ef.saturating_mul(oversample).max(ef), &self.metrics);
                        rescore = quant_params.default_rescore(&quant.config().quant_type);
                        encoded = Some(q);
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "quant encode_query failed; segment graphs use exact traversal")
                    }
                }
            }
        }
        let quant = encoded
            .as_ref()
            .filter(|_| snap.hnsw_segments.iter().any(|s| s.quant.is_some()))
            .map(|q| (q, quant_bytes));
        let do_rescore = quant.is_some() && rescore;
        let profile = query_profile_enabled();
        let segments = snap.hnsw_segments.len();
        let probe_started = profile.then(Instant::now);
        let (candidates, stats) = self.probe_segmented_hnsw(query, ef, snap, quant)?;
        if let Some(s) = sink.as_deref_mut() {
            s.candidates_visited = Some(s.candidates_visited.unwrap_or(0) + stats.visited as u64);
            s.candidates_decoded = Some(s.candidates_decoded.unwrap_or(0) + stats.decoded as u64);
        }
        self.metrics
            .record_probe_stats(stats.visited as u64, stats.decoded as u64);
        let probe_ms = probe_started.map(|t| t.elapsed().as_secs_f64() * 1000.0);
        let merge_started = profile.then(Instant::now);
        let candidates = self.merge_pending(candidates, pending, query, snap);
        let candidates = self.rescore_exact(candidates, do_rescore, query, snap);
        let merge_ms = merge_started.map(|t| t.elapsed().as_secs_f64() * 1000.0);
        let merged = profile.then_some(candidates.len());
        let finish_started = profile.then(Instant::now);
        let results = self.finish_candidates(candidates, query, snap)?;
        if profile {
            log_query_profile(ProfileEvent {
                stage: "probe",
                segments,
                ef,
                k: query.effective_limit(),
                candidates: merged.unwrap_or(results.len()),
                stats,
                probe_ms: probe_ms.unwrap_or(0.0),
                merge_ms: merge_ms.unwrap_or(0.0),
                finish_ms: finish_started
                    .map(|t| t.elapsed().as_secs_f64() * 1000.0)
                    .unwrap_or(0.0),
            });
        }
        let wanted = query.effective_limit();
        if query.filter.is_none()
            || results.len() >= wanted
            || ef >= snap.hnsw_segments[0].graph.node_count()
        {
            self.metrics.record_search(
                SearchPath::Hnsw,
                query.filter.is_some(),
                query.effective_limit(),
                started.elapsed(),
            );
            return Ok(results);
        }
        // Short filtered result: resume every segment from its discarded
        // candidates (pgvector-style iterative scan) before widening ef.
        self.metrics
            .record_search_retry(SearchRetry::IterativeExpansion);
        if let Some(s) = sink.as_deref_mut() {
            s.retries += 1;
        }
        let probe_started = profile.then(Instant::now);
        let (candidates, stats) = self.probe_segmented_hnsw_iterative(query, ef, snap, quant)?;
        if let Some(s) = sink.as_deref_mut() {
            s.candidates_visited = Some(s.candidates_visited.unwrap_or(0) + stats.visited as u64);
            s.candidates_decoded = Some(s.candidates_decoded.unwrap_or(0) + stats.decoded as u64);
        }
        self.metrics
            .record_probe_stats(stats.visited as u64, stats.decoded as u64);
        let probe_ms = probe_started.map(|t| t.elapsed().as_secs_f64() * 1000.0);
        let merge_started = profile.then(Instant::now);
        let candidates = self.merge_pending(candidates, pending, query, snap);
        let candidates = self.rescore_exact(candidates, do_rescore, query, snap);
        let merge_ms = merge_started.map(|t| t.elapsed().as_secs_f64() * 1000.0);
        let merged = profile.then_some(candidates.len());
        let finish_started = profile.then(Instant::now);
        let results = self.finish_candidates(candidates, query, snap)?;
        if profile {
            log_query_profile(ProfileEvent {
                stage: "iterative",
                segments,
                ef,
                k: query.effective_limit(),
                candidates: merged.unwrap_or(results.len()),
                stats,
                probe_ms: probe_ms.unwrap_or(0.0),
                merge_ms: merge_ms.unwrap_or(0.0),
                finish_ms: finish_started
                    .map(|t| t.elapsed().as_secs_f64() * 1000.0)
                    .unwrap_or(0.0),
            });
        }
        if results.len() >= wanted || ef >= snap.hnsw_segments[0].graph.node_count() {
            self.metrics.record_search(
                SearchPath::Hnsw,
                query.filter.is_some(),
                query.effective_limit(),
                started.elapsed(),
            );
            return Ok(results);
        }
        ef = self.storage.cap_ef_search_counted(
            ef.saturating_mul(2)
                .min(snap.hnsw_segments[0].graph.node_count().max(1)),
            &self.metrics,
        );
        let probe_started = profile.then(Instant::now);
        let (candidates, stats) = self.probe_segmented_hnsw(query, ef, snap, quant)?;
        if let Some(s) = sink {
            s.candidates_visited = Some(s.candidates_visited.unwrap_or(0) + stats.visited as u64);
            s.candidates_decoded = Some(s.candidates_decoded.unwrap_or(0) + stats.decoded as u64);
        }
        self.metrics
            .record_probe_stats(stats.visited as u64, stats.decoded as u64);
        let probe_ms = probe_started.map(|t| t.elapsed().as_secs_f64() * 1000.0);
        let merge_started = profile.then(Instant::now);
        let candidates = self.merge_pending(candidates, pending, query, snap);
        let candidates = self.rescore_exact(candidates, do_rescore, query, snap);
        let merge_ms = merge_started.map(|t| t.elapsed().as_secs_f64() * 1000.0);
        let merged = profile.then_some(candidates.len());
        let finish_started = profile.then(Instant::now);
        let results = self.finish_candidates(candidates, query, snap)?;
        if profile {
            log_query_profile(ProfileEvent {
                stage: "ef-doubling",
                segments,
                ef,
                k: query.effective_limit(),
                candidates: merged.unwrap_or(results.len()),
                stats,
                probe_ms: probe_ms.unwrap_or(0.0),
                merge_ms: merge_ms.unwrap_or(0.0),
                finish_ms: finish_started
                    .map(|t| t.elapsed().as_secs_f64() * 1000.0)
                    .unwrap_or(0.0),
            });
        }
        self.metrics.record_search(
            SearchPath::Hnsw,
            query.filter.is_some(),
            query.effective_limit(),
            started.elapsed(),
        );
        Ok(results)
    }

    /// Rescore ANN candidates with exact f32 vectors after quantized graph
    /// traversal, so returned scores and ordering are exact. No-op when the
    /// traversal was already exact (`do_rescore == false`).
    pub(super) fn rescore_exact(
        &self,
        candidates: Vec<(f32, u32)>,
        do_rescore: bool,
        query: &SearchQuery,
        snap: &SearchSnapshot<'_>,
    ) -> Vec<(f32, u32)> {
        if !do_rescore {
            return candidates;
        }
        let metric = self.inner.read().meta.distance;
        let query_norm = crate::distance::query_norm_for_search(metric, query.primary_vector());
        candidates
            .into_iter()
            .filter_map(|(_, slot)| {
                let v = Vectors::read_slot_cow(
                    snap.vsnap,
                    slot as u64,
                    snap.segment_slots,
                    snap.dim,
                    snap.dtype_meta,
                )
                .ok()
                .flatten()?;
                let dist = crate::distance::distance_with_query_norm(
                    metric,
                    query.primary_vector(),
                    &v,
                    query_norm,
                );
                Some((crate::distance::to_score(metric, dist), slot))
            })
            .collect()
    }
}
