//! IVF segment indexes: rehydration, build/publish, pending drain and drift.

use std::sync::atomic::Ordering as AtomicOrdering;
use std::sync::Arc;
use std::time::Instant;

use super::super::segment_ivf::{self, SegmentIvf};
use super::super::segments;
use super::super::vectors::Vectors;
use super::super::CollectionStore;
use super::{BuildingGuard, SegmentBuildSpec};
use crate::error::Result;
use crate::index::{persist, IndexBuildParams, IvfIndex};
use crate::metrics::IndexTier;
use crate::types::IvfConfig;

impl CollectionStore {
    pub(super) fn load_ivf(&self) -> Result<()> {
        let files = self.data_arc();
        let (dim, distance, next_slot, segment_slots) = {
            let inner = self.inner.read();
            (
                inner.meta.vector_size,
                inner.meta.distance,
                inner.meta.next_slot,
                inner.meta.segment_slots,
            )
        };
        let config = self.inner.read().ivf_config.clone().unwrap_or_default();
        let boundary = segments::immutable_end(next_slot, segment_slots);
        let step = segment_slots.max(1);
        let mut loaded = Vec::new();
        let mut missing = false;
        let mut uncovered: Vec<u32> = Vec::new();
        for start in (0..boundary).step_by(step as usize) {
            let end = (start + step).min(boundary);
            let Some(data) = persist::load_at(&segment_ivf::file_path(files.dir(), start))? else {
                missing = true;
                uncovered.extend(start..end);
                continue;
            };
            let covered = data.slot_list.len() as u32;
            if data.dim != dim || data.distance != distance || covered == 0 || covered > end - start
            {
                missing = true;
                uncovered.extend(start..end);
                continue;
            }
            if covered < end - start {
                missing = true;
                uncovered.extend(start + covered..end);
            }
            let mut index = IvfIndex::from_persisted(data, config.clone());
            index.set_metrics(self.metrics_arc());
            loaded.push(SegmentIvf {
                start,
                end: start + covered,
                index: Arc::new(index),
            });
        }
        {
            let tombstones = files.tombstones.load();
            let mut p = self.pending.lock();
            p.extend(
                uncovered
                    .into_iter()
                    .chain(boundary..next_slot as u32)
                    .filter(|slot| !tombstones.bit(*slot as usize)),
            );
        }
        if missing {
            self.metrics.record_index_load_fallback();
        }
        files.ivf_segments.store(Arc::new(loaded));
        Ok(())
    }
    /// Build one IVF file per completed dense segment. Each segment owns its
    /// own centroids and segment-local assignments.
    fn rebuild_segment_ivf(
        &self,
        spec: SegmentBuildSpec<'_>,
        config: &IvfConfig,
        sample_budget: u64,
    ) -> Result<Option<SegmentIvf>> {
        let SegmentBuildSpec {
            start,
            end,
            name,
            dim,
            metric,
            segment_slots,
            grouped: _,
        } = spec;
        let files = self.data_arc();
        let tombstones = files.tombstones.load();
        let vsnap = files.vectors.snapshot();
        let local: Vec<u32> = (start..end)
            .filter(|slot| !tombstones.bit(*slot as usize))
            .map(|slot| slot - start)
            .collect();
        if local.is_empty() {
            return Ok(None);
        }
        let mut index = IvfIndex::build(
            &IndexBuildParams::new(name, dim, metric, &local, &vsnap, segment_slots)
                .with_dtype(files.vectors.dtype_meta())
                .with_slot_base(start)
                .with_sample_budget(sample_budget),
            config,
        )?;
        index.set_metrics(self.metrics_arc());
        persist::save_at(
            &segment_ivf::file_path(files.dir(), start),
            &index.to_persisted(),
        )?;
        Ok(Some(SegmentIvf {
            start,
            end,
            index: Arc::new(index),
        }))
    }
    /// Build and publish an IVF index from the current live set.
    ///
    /// Heavy work (sampling + k-means) runs off the store lock under the
    /// `build_mutex`, so compaction cannot interleave and slot numbers
    /// stay stable. The build window and its slot snapshot are claimed in
    /// one short store-write section: `register_slot` runs under the same
    /// lock, so an insert ordered before the snapshot is inside the built
    /// range and an insert ordered after it observes `building == true` and
    /// lands in `pending`. Publication swaps the segments and reconciles
    /// `pending` under the same write lock, so probe search never misses a
    /// point.
    pub(super) fn build_ivf_index(&self, config: IvfConfig) -> Result<bool> {
        let files = self.data_arc();
        let _compact_guard = self.compact_mutex.lock();
        let _guard = self.build_mutex.lock();
        let _building = BuildingGuard::new(&self.building);

        let (dim, metric, segment_slots, next_slot, name) = {
            let inner = self.inner.write();
            self.building.store(true, AtomicOrdering::Release);
            (
                inner.meta.vector_size,
                inner.meta.distance,
                inner.meta.segment_slots,
                inner.meta.next_slot,
                inner.meta.collection.clone(),
            )
        };
        let boundary = segments::immutable_end(next_slot, segment_slots);
        if boundary == 0 {
            return Ok(false);
        }
        let step = segment_slots.max(1);
        let tombstones = files.tombstones.load();
        let total = (0..boundary)
            .filter(|slot| !tombstones.bit(*slot as usize))
            .count();
        drop(tombstones);
        if (total as u64) < config.min_build_points.max(1) {
            return Ok(false);
        }
        let sample_bytes = crate::storage::build_budget::sample_budget_bytes(
            &self.storage,
            self.quota_used_bytes(),
            self.memory_account().as_ref(),
        );
        if sample_bytes == 0 {
            self.metrics.record_build_budget_skip();
            tracing::info!(collection = %name, "no sample budget left; skipping IVF build");
            return Ok(false);
        }
        let segment_count = ((boundary as u64) + (step as u64) - 1) / (step as u64);
        let plan = crate::storage::build_budget::ivf_plan(
            &config,
            metric,
            dim as usize,
            total as u64,
            segment_count as usize,
            sample_bytes,
        );
        let guard = match self.begin_build(plan) {
            Some(guard) => guard,
            None => return Ok(false),
        };
        let sample_budget = guard.sample_bytes;

        self.build_points_total
            .store(total as u64, AtomicOrdering::Relaxed);
        self.build_inserted.store(0, AtomicOrdering::Relaxed);
        let build_started = Instant::now();
        let mut built = Vec::new();
        for start in (0..boundary).step_by(step as usize) {
            let end = (start + step).min(boundary);
            let live = {
                let tombstones = files.tombstones.load();
                (start..end)
                    .filter(|slot| !tombstones.bit(*slot as usize))
                    .count()
            };
            if let Some(segment) = self.rebuild_segment_ivf(
                SegmentBuildSpec {
                    start,
                    end,
                    name: &name,
                    dim,
                    metric,
                    segment_slots,
                    grouped: false,
                },
                &config,
                sample_budget,
            )? {
                built.push(segment);
            }
            self.build_inserted
                .fetch_add(live as u64, AtomicOrdering::Relaxed);
        }
        let published = !built.is_empty();
        self.build_inserted
            .store(total as u64, AtomicOrdering::Relaxed);
        let retained_len = {
            // Serialize publication with `register_slot`: no writer may clone
            // the old segment list and store it over this publication, and no
            // slot committed during the build may be dropped before it is
            // either covered by `built` or retained in `pending`.
            let _inner = self.inner.write();
            #[cfg(debug_assertions)]
            let ranges: Vec<(u32, u32)> = built.iter().map(|s| (s.start, s.end)).collect();
            files.ivf_segments.store(Arc::new(built));
            let mut pending = self.pending.lock();
            if published {
                // [0, boundary) is served by the fresh segments. Concurrent
                // inserts and the unbuilt partial tail stay exact-scanned.
                pending.retain(|slot| (*slot as u64) >= boundary as u64);
                let tail_end = next_slot.min(u32::MAX as u64) as u32;
                if boundary < tail_end {
                    // Defensive backfill: every live slot in the partial tail
                    // must be queued so the published index covers it.
                    let tombstones = files.tombstones.load();
                    let queued: std::collections::HashSet<u32> =
                        pending.iter().copied().collect();
                    let mut missing = Vec::new();
                    for slot in boundary..tail_end {
                        if !tombstones.bit(slot as usize) && !queued.contains(&slot) {
                            missing.push(slot);
                        }
                    }
                    pending.extend(missing);
                }
            }
            let len = pending.len();
            drop(pending);
            #[cfg(debug_assertions)]
            if published {
                self.debug_assert_ann_coverage(next_slot, &ranges);
            }
            self.building.store(false, AtomicOrdering::Release);
            len
        };
        _building.disarm();
        self.needs_rebuild
            .store(retained_len >= step as usize, AtomicOrdering::Relaxed);
        if published {
            self.metrics
                .record_index_build(IndexTier::Ivf, build_started.elapsed());
            tracing::info!(collection = %name, points = total, "IVF segment indexes published");
        }
        Ok(published)
    }
    /// Incorporate pending slots into segment-local IVF indexes. Completed
    /// segments are rebuilt; the still-growing first segment keeps taking
    /// incremental assignments, matching the HNSW drain's visibility rules.
    pub(super) fn drain_pending_ivf(&self, config: IvfConfig) {
        let files = self.data_arc();
        let (dim, metric, segment_slots, next_slot, name) = {
            let inner = self.inner.read();
            (
                inner.meta.vector_size,
                inner.meta.distance,
                inner.meta.segment_slots,
                inner.meta.next_slot,
                inner.meta.collection.clone(),
            )
        };
        let boundary = segments::immutable_end(next_slot, segment_slots);
        let pending: Vec<u32> = {
            let mut p = self.pending.lock();
            if p.is_empty() {
                return;
            }
            std::mem::take(&mut *p)
        };
        let step = segment_slots.max(1);
        let _guard = self.build_mutex.lock();
        let mut segments = (**files.ivf_segments.load()).clone();
        let mut rebuild_starts: Vec<u32> = Vec::new();
        let mut failed: Vec<u32> = Vec::new();

        for &slot in &pending {
            if (slot as u64) >= boundary as u64 {
                continue;
            }
            let local_segment = slot / step * step;
            if local_segment == 0 && slot < step {
                if let Some(target) = segments.iter_mut().find(|s| s.start == 0) {
                    if let Some(v) = Vectors::read_slot_cow(
                        &files.vectors.snapshot(),
                        slot as u64,
                        segment_slots,
                        dim,
                        files.vectors.dtype_meta(),
                    )
                    .ok()
                    .flatten()
                    {
                        target.index.assign_slot(slot - target.start, &v);
                        target.index.note_upsert();
                    }
                    target.end = target.end.max(slot + 1);
                    continue;
                }
            }
            if !rebuild_starts.contains(&local_segment) {
                rebuild_starts.push(local_segment);
            }
        }
        // Rebuilding completed segments trains k-means per segment: reserve
        // the whole drain pass once (one shared sample, per-segment
        // centroids) instead of sampling against an unreserved snapshot
        // per segment. The first segment's incremental assignments above
        // operate on the published index and need no reservation. A refused
        // reservation retains the pending slots for the next tick.
        let _build_guard = if rebuild_starts.is_empty() {
            None
        } else {
            let sample_bytes = crate::storage::build_budget::sample_budget_bytes(
                &self.storage,
                self.quota_used_bytes(),
                self.memory_account().as_ref(),
            );
            if sample_bytes == 0 {
                self.metrics.record_build_budget_skip();
                None
            } else {
                let live_in_segments: u64 = {
                    let tombstones = files.tombstones.load();
                    rebuild_starts
                        .iter()
                        .map(|&start| {
                            let end = (start + step).min(boundary);
                            (start..end)
                                .filter(|slot| !tombstones.bit(*slot as usize))
                                .count() as u64
                        })
                        .sum()
                };
                let plan = crate::storage::build_budget::ivf_plan(
                    &config,
                    metric,
                    dim as usize,
                    live_in_segments,
                    rebuild_starts.len(),
                    sample_bytes,
                );
                self.begin_build(plan)
            }
        };
        if _build_guard.is_none() && !rebuild_starts.is_empty() {
            for &start in &rebuild_starts {
                let end = (start + step).min(boundary);
                failed.extend(
                    pending
                        .iter()
                        .copied()
                        .filter(|slot| *slot >= start && *slot < end),
                );
            }
            rebuild_starts.clear();
        }
        let sample_budget = _build_guard
            .as_ref()
            .map(|guard| guard.sample_bytes)
            .unwrap_or(0);
        for start in rebuild_starts {
            let end = (start + step).min(boundary);
            match self.rebuild_segment_ivf(
                SegmentBuildSpec {
                    start,
                    end,
                    name: &name,
                    dim,
                    metric,
                    segment_slots,
                    grouped: false,
                },
                &config,
                sample_budget,
            ) {
                Ok(Some(segment)) => {
                    if let Some(existing) = segments.iter_mut().find(|s| s.start == start) {
                        *existing = segment;
                    } else {
                        segments.push(segment);
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    tracing::warn!(error = %e, "IVF segment rebuild failed");
                    failed.extend(
                        pending
                            .iter()
                            .copied()
                            .filter(|slot| *slot >= start && *slot < end),
                    );
                }
            }
        }
        segments.sort_by_key(|segment| segment.start);
        let retained_len = {
            // Publish and reconcile under the store write lock so a
            // concurrent `register_slot` cannot clone the pre-drain segment
            // list over this publication (losing slots that left `pending`
            // in this pass).
            let _inner = self.inner.write();
            #[cfg(debug_assertions)]
            let ranges: Vec<(u32, u32)> = segments.iter().map(|s| (s.start, s.end)).collect();
            files.ivf_segments.store(Arc::new(segments));
            let retained: Vec<u32> = pending
                .into_iter()
                .filter(|slot| (*slot as u64) >= boundary as u64 || failed.contains(slot))
                .collect();
            let mut p = self.pending.lock();
            p.extend(retained);
            let len = p.len();
            drop(p);
            #[cfg(debug_assertions)]
            if !ranges.is_empty() {
                self.debug_assert_ann_coverage(next_slot, &ranges);
            }
            len
        };
        self.needs_rebuild
            .store(retained_len >= step as usize, AtomicOrdering::Relaxed);
    }
    /// Measure the current drift ratio of the published IVF index.
    pub(crate) fn measure_drift(&self, index: &IvfIndex) -> f64 {
        let files = self.data_arc();
        let (next_slot, segment_slots, dim, metric) = {
            let inner = self.inner.read();
            (
                inner.meta.next_slot as u32,
                inner.meta.segment_slots,
                inner.meta.vector_size,
                inner.meta.distance,
            )
        };
        let sample_budget = crate::storage::build_budget::sample_budget_bytes(
            &self.storage,
            self.quota_used_bytes(),
            self.memory_account().as_ref(),
        );
        if sample_budget == 0 {
            // Drift measurement skipped for lack of sample budget: this is
            // not a build skip and must not inflate `build_budget_skips`.
            return 0.0;
        }
        let spherical_factor = crate::storage::build_budget::ivf_spherical_factor(metric);
        let max_samples = (sample_budget
            / (dim.max(1) as u64)
                .saturating_mul(4)
                .saturating_mul(spherical_factor)) as usize;
        if max_samples == 0 {
            return 0.0;
        }
        // Sampling decodes rows and (for Cosine/Dot) normalizes copies of
        // them; hold that transient peak in a build reservation for the
        // duration of the measurement instead of sampling unreserved.
        let _build_guard = match self.begin_build(crate::storage::build_budget::BuildPlan {
            extra: sample_budget.saturating_mul(spherical_factor),
            sample_bytes: sample_budget,
        }) {
            Some(guard) => guard,
            None => return 0.0,
        };
        let sample_limit = index.config().sample_limit.max(1).min(max_samples);
        let samples = IvfIndex::sample_plan(sample_limit, next_slot);
        if samples.is_empty() {
            return 0.0;
        }
        let tombstones = files.tombstones.load();
        let vsnap = files.vectors.snapshot();
        index.drift_ratio(
            &samples,
            &tombstones,
            &vsnap,
            segment_slots,
            0,
            files.vectors.dtype_meta(),
        )
    }

    /// Published IVF index plus its configuration, for the maintenance
    /// worker's drift checks. HNSW needs no equivalent: it has no global
    /// training state to drift away from.
    pub(crate) fn ivf_state(&self) -> Option<(Arc<IvfIndex>, IvfConfig)> {
        let files = self.data_arc();
        let segments = files.ivf_segments.load();
        let segment = segments.first()?;
        let config = self.inner.read().ivf_config.clone()?;
        Some((Arc::clone(&segment.index), config))
    }

    pub(crate) fn record_drift(&self, ratio: f64) {
        self.inner.write().last_drift_ratio = Some(ratio);
    }
}
