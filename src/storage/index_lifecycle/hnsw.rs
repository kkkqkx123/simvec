//! HNSW segment graphs: rehydration, build/publish and pending drain.

use std::sync::atomic::Ordering as AtomicOrdering;
use std::sync::Arc;
use std::time::Instant;

use super::super::segment_hnsw::{self, SegmentHnsw};
use super::super::segments;
use super::super::vectors::Vectors;
use super::super::CollectionStore;
use super::{BuildingGuard, SegmentBuildSpec};
use crate::error::Result;
use crate::index::{persist, HnswIndex, IndexBuildParams};
use crate::metrics::IndexTier;
use crate::types::{HnswConfig, IndexConfig};

impl CollectionStore {
    /// Rebuild one HNSW graph over `[start, end)` from its live rows.
    ///
    /// Local node ids are `0..end-start`; vectors are read from the global
    /// slot range so the graph file stays independent of the generation's
    /// slot numbering. `spec.grouped` routes complete-range groups to the
    /// generation-root group files and the appendable tail to the legacy
    /// per-segment path; a successful group publish removes the superseded
    /// per-segment files for its range (no backcompat: the loader only
    /// opens group files for complete ranges). The write lands first and
    /// the legacy delete follows, so a crash between them just leaves an
    /// ignored orphan for the next build to remove.
    pub(in crate::storage) fn rebuild_segment_hnsw(
        &self,
        spec: SegmentBuildSpec<'_>,
        config: &HnswConfig,
    ) -> Result<Option<SegmentHnsw>> {
        let SegmentBuildSpec {
            start,
            end,
            name,
            dim,
            metric,
            segment_slots,
            grouped,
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
        let built = HnswIndex::build(
            &IndexBuildParams::new(name, dim, metric, &local, &vsnap, segment_slots)
                .with_dtype(files.vectors.dtype_meta())
                .with_slot_base(start),
            config,
        )?;
        let (graph_path, quant_path) = if grouped {
            (
                segment_hnsw::group_file_path(files.dir(), start),
                super::super::quant::group_file_path(files.dir(), start),
            )
        } else {
            (
                segment_hnsw::file_path(files.dir(), start),
                super::super::quant::segment_file_path(files.dir(), start),
            )
        };
        persist::save_hnsw_at(&graph_path, &built.to_persisted())?;
        let quant = {
            let guard = files.quant.read();
            match guard.as_ref() {
                Some(q) if q.is_ready() => q.write_segment_file(
                    &quant_path,
                    &vsnap,
                    segment_slots,
                    start,
                    end - start,
                    files.vectors.dtype_meta(),
                )?,
                _ => false,
            }
        };
        let quant = if quant {
            let guard = files.quant.read();
            guard.as_ref().map(|q| {
                super::super::quant::QuantStore::load_segment_file(
                    &quant_path,
                    segment_slots,
                    q.bytes_per_vector(),
                )
            })
        } else {
            None
        };
        // Serve the freshly written file from its resident view: the heap
        // graph above only existed to run the build. A file this call just
        // wrote always opens; anything else degrades to no graph. A group
        // publish supersedes the legacy per-segment files for its range:
        // the loader below never opens them, so they are removed here (a
        // crash between the write and the remove just leaves an ignored
        // orphan for the next build).
        let Some(frozen) = crate::index::hnsw::FrozenHnsw::open(&graph_path, config)? else {
            return Ok(None);
        };
        if grouped {
            Self::remove_legacy_segment_files(files.dir(), start, end, segment_slots);
        }
        Ok(Some(SegmentHnsw::resident(
            start,
            end,
            frozen,
            config.clone(),
            quant.transpose()?.flatten(),
        )))
    }

    /// Delete legacy per-segment `hnsw_seg_*` / `quant_seg_*` files whose
    /// segment starts in `[start, end)`: a published group graph supersedes
    /// them. Missing files are fine (a crash between the group write and an
    /// earlier cleanup already removed them); failures only warn, the
    /// orphaned files stay invisible to the group-only loader.
    fn remove_legacy_segment_files(dir: &std::path::Path, start: u32, end: u32, step: u32) {
        let step = step.max(1);
        let mut seg = start;
        while seg < end {
            let seg_dir = segments::segment_path(dir, seg);
            for name in [
                segment_hnsw::file_name(seg),
                super::super::quant::segment_file_name(seg),
            ] {
                let path = seg_dir.join(&name);
                if path.exists() {
                    if let Err(err) = std::fs::remove_file(&path) {
                        tracing::warn!(error = %err, path = %path.display(), "legacy graph file not removed");
                    }
                }
            }
            seg = seg.saturating_add(step);
            if seg == u32::MAX {
                break;
            }
        }
    }
    pub(super) fn load_hnsw(&self) -> Result<()> {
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
        let config = match &self.inner.read().meta.index {
            IndexConfig::Hnsw(cfg) => cfg.clone(),
            _ => HnswConfig::default(),
        };
        let boundary = segments::immutable_end(next_slot, segment_slots);
        let mut loaded = Vec::new();
        let mut missing = false;
        let mut uncovered: Vec<u32> = Vec::new();
        // Complete ranges load as groups: one graph per run of consecutive
        // storage segments. Legacy per-segment files are never opened (a
        // group publish removes them); their absence is not damage.
        for (start, end) in segments::hnsw_group_ranges(boundary, segment_slots) {
            // Open the file straight into its resident serving view: no
            // heap unpack, no reverse edges. Damage still discards the file
            // and degrades that group to exact scan.
            let Some(frozen) = crate::index::hnsw::FrozenHnsw::open(
                &segment_hnsw::group_file_path(files.dir(), start),
                &config,
            )?
            else {
                missing = true;
                uncovered.extend(start..end);
                continue;
            };
            let covered = frozen.node_count() as u32;
            if frozen.dim() != dim
                || frozen.distance() != distance
                || covered == 0
                || covered > end - start
            {
                missing = true;
                uncovered.extend(start..end);
                continue;
            }
            if covered < end - start {
                // A graph published before later writes can legitimately be
                // shorter than the current segment. Keep it and exact-scan
                // the rest instead of discarding the whole segment.
                missing = true;
                uncovered.extend(start + covered..end);
            }
            let quant = {
                let guard = files.quant.read();
                match guard.as_ref() {
                    Some(q) => super::super::quant::QuantStore::load_segment_file(
                        &super::super::quant::group_file_path(files.dir(), start),
                        segment_slots,
                        q.bytes_per_vector(),
                    )?,
                    None => None,
                }
            };
            loaded.push(SegmentHnsw::resident(
                start,
                start + covered,
                frozen,
                config.clone(),
                quant,
            ));
        }
        // A tail graph published by a previous build serves
        // `[boundary, boundary + covered)`; only the remainder exact-scans.
        // An absent tail file is not damage (pre-tail generations never
        // wrote one), so it never sets the fallback flag: the slots stay in
        // `pending` and the next build republishes the tail.
        let mut tail_covered: u32 = 0;
        if boundary < next_slot as u32 {
            if let Some(frozen) = crate::index::hnsw::FrozenHnsw::open(
                &segment_hnsw::file_path(files.dir(), boundary),
                &config,
            )? {
                let covered = frozen.node_count() as u32;
                if frozen.dim() == dim
                    && frozen.distance() == distance
                    && covered > 0
                    && (covered as u64) <= next_slot - boundary as u64
                {
                    let quant = {
                        let guard = files.quant.read();
                        match guard.as_ref() {
                            Some(q) => super::super::quant::QuantStore::load_segment_file(
                                &super::super::quant::segment_file_path(files.dir(), boundary),
                                segment_slots,
                                q.bytes_per_vector(),
                            )?,
                            None => None,
                        }
                    };
                    tail_covered = covered;
                    loaded.push(SegmentHnsw::resident(
                        boundary,
                        boundary + covered,
                        frozen,
                        config.clone(),
                        quant,
                    ));
                }
            }
        }
        files.hnsw_segments.store(Arc::new(loaded));

        {
            let tombstones = files.tombstones.load();
            let mut p = self.pending.lock();
            p.extend(uncovered);
            for slot in boundary + tail_covered..next_slot as u32 {
                if !tombstones.bit(slot as usize) {
                    p.push(slot);
                }
            }
            if missing || p.len() >= segment_slots.max(1) as usize {
                self.needs_rebuild.store(true, AtomicOrdering::Relaxed);
            }
        }
        if missing {
            self.metrics.record_index_load_fallback();
        }
        Ok(())
    }
    /// Build one HNSW graph per group of complete segments, plus one for
    /// the appendable tail when it holds live points.
    ///
    /// Each graph is independent: a rebuild of one group never touches the
    /// others. Serving the tail through a graph instead of the exact-scan
    /// `pending` path changes only where distances come from for the same
    /// slots; later writes materialize the frozen view on first mutation and
    /// newer slots past the build snapshot stay in `pending` as before.
    pub(super) fn build_hnsw_index(&self, config: HnswConfig) -> Result<bool> {
        let _compact_guard = self.compact_mutex.lock();
        let _guard = self.build_mutex.lock();
        let _building = BuildingGuard::new(&self.building);

        // Claim the build window and snapshot `next_slot` in one store-write
        // critical section, serialized with `register_slot`. Capturing the
        // snapshot before setting `building` opens a window where a
        // concurrent insert is neither inside `[0, next_slot)` nor queued in
        // `pending`, and disappears from probe search once the index
        // publishes.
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
        let tombstones = self.data_arc().tombstones.load();
        let mut total = (0..boundary)
            .filter(|slot| !tombstones.bit(*slot as usize))
            .count();
        drop(tombstones);
        let plan = crate::storage::build_budget::hnsw_plan(&config, total as u64);
        let _build_guard = match self.begin_build(plan) {
            Some(guard) => guard,
            None => return Ok(false),
        };
        let build_started = Instant::now();
        self.build_points_total
            .store(total as u64, AtomicOrdering::Relaxed);
        self.build_inserted.store(0, AtomicOrdering::Relaxed);

        let groups = segments::hnsw_group_ranges(boundary, segment_slots);
        let mut built = Vec::with_capacity(groups.len() + 1);
        for (start, end) in groups {
            let live = {
                let tombstones = self.data_arc().tombstones.load();
                (start..end)
                    .filter(|slot| !tombstones.bit(*slot as usize))
                    .count()
            };
            if let Some(segment) = self.rebuild_segment_hnsw(
                SegmentBuildSpec {
                    start,
                    end,
                    name: &name,
                    dim,
                    metric,
                    segment_slots,
                    grouped: true,
                },
                &config,
            )? {
                built.push(segment);
            }
            self.build_inserted
                .fetch_add(live as u64, AtomicOrdering::Relaxed);
        }
        let published_tail = if next_slot > boundary as u64 {
            let tail_live = {
                let tombstones = self.data_arc().tombstones.load();
                (boundary..next_slot as u32)
                    .filter(|slot| !tombstones.bit(*slot as usize))
                    .count()
            };
            if tail_live == 0 {
                false
            } else if let Some(segment) = self.rebuild_segment_hnsw(
                SegmentBuildSpec {
                    start: boundary,
                    end: next_slot as u32,
                    name: &name,
                    dim,
                    metric,
                    segment_slots,
                    grouped: false,
                },
                &config,
            )? {
                total += tail_live;
                self.build_inserted
                    .fetch_add(tail_live as u64, AtomicOrdering::Relaxed);
                built.push(segment);
                true
            } else {
                false
            }
        } else {
            false
        };
        let published = !built.is_empty();
        let retained_len = {
            // Publication and `pending` reconciliation share the store write
            // lock with `register_slot`, so a concurrent writer cannot clone
            // the old graph list over the fresh publication or slip a new
            // slot between reconciliation and clearing `building`.
            let _inner = self.inner.write();
            let files = self.data_arc();
            #[cfg(debug_assertions)]
            let ranges: Vec<(u32, u32)> = built.iter().map(|s| (s.start, s.end)).collect();
            files.hnsw_segments.store(Arc::new(built));
            let mut pending = self.pending.lock();
            // Slots now served by the fresh graphs leave `pending`: traversal
            // reads live vectors, so values stay fresh and only the topology
            // is approximate — the same posture as the drain path. Slots that
            // arrived concurrently (at or past the build snapshot) are
            // retained, as is an unpublished tail.
            pending.retain(|slot| {
                (*slot as u64) >= next_slot
                    || (!published_tail && (*slot as u64) >= boundary as u64)
            });
            if published && !published_tail && next_slot > boundary as u64 {
                // Defensive backfill for a tail that was not published: any
                // live slot below the snapshot must stay exact-scanned.
                let tombstones = files.tombstones.load();
                let tail_end = next_slot.min(u32::MAX as u64) as u32;
                let queued: std::collections::HashSet<u32> = pending.iter().copied().collect();
                let mut missing = Vec::new();
                for slot in boundary..tail_end {
                    if !tombstones.bit(slot as usize) && !queued.contains(&slot) {
                        missing.push(slot);
                    }
                }
                pending.extend(missing);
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
        self.needs_rebuild.store(
            retained_len >= segment_slots.max(1) as usize,
            AtomicOrdering::Relaxed,
        );
        if published {
            self.metrics
                .record_index_build(IndexTier::Hnsw, build_started.elapsed());
            tracing::info!(collection = %name, points = total, "HNSW group graphs published");
        }
        Ok(published)
    }
    /// Drain pending slots into the published HNSW index in batch.
    ///
    /// Called by the maintenance worker on each idle tick.  Acquires only the
    /// `build_mutex` (not the store write lock) so concurrent upserts and
    /// searches are unblocked; new slots that arrive during the drain are
    /// left for the next tick.  If no HNSW index is published or pending
    /// is empty this is a no-op.
    pub(crate) fn drain_pending_hnsw(&self) {
        let ivf_config = match &self.inner.read().meta.index {
            IndexConfig::Ivf(Some(config)) => Some(config.clone()),
            _ => None,
        };
        if let Some(config) = ivf_config {
            self.drain_pending_ivf(config);
            return;
        }
        if !matches!(self.inner.read().meta.index, IndexConfig::Hnsw(_)) {
            // Flat (and unconfigured IVF) collections are permanent exact
            // scan: every live slot is already covered, so draining must not
            // publish default-config graphs. Publishing any graph reroutes
            // search into the ANN path, where segments that never entered
            // `pending` (e.g. segment 0, whose slots fall through
            // `register_slot` without queuing) become invisible. This mirrors
            // the `drain_all_pending` convention, which only drains HNSW.
            return;
        }
        let files = self.data_arc();
        let (dim, metric, segment_slots, next_slot, name, config) = {
            let inner = self.inner.read();
            (
                inner.meta.vector_size,
                inner.meta.distance,
                inner.meta.segment_slots,
                inner.meta.next_slot,
                inner.meta.collection.clone(),
                match &inner.meta.index {
                    IndexConfig::Hnsw(cfg) => cfg.clone(),
                    _ => HnswConfig::default(),
                },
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
        let group_slots = segments::hnsw_group_slots(segment_slots);
        let _guard = self.build_mutex.lock();
        let mut graphs = (**files.hnsw_segments.load()).clone();
        let vsnap = files.vectors.snapshot();
        let mut rebuild_starts: Vec<u32> = Vec::new();
        let mut carried_overwrites: Vec<(u32, u64)> = Vec::new();
        let mut retained_on_failure: Vec<u32> = Vec::new();

        for &slot in &pending {
            if (slot as u64) >= boundary as u64 {
                continue;
            }
            let group = segments::hnsw_group_start(slot as u64, segment_slots);
            if group == 0 && (slot as u64) < group_slots {
                // The first group is still growing: incremental adjacency
                // edits keep a materialized heap graph live under concurrent
                // reads. A frozen resident group is NOT materialized here: it
                // is rebuilt through the budgeted rebuild_starts path below
                // instead of allocating a whole heap graph outside any build
                // reservation. Observed overwrite staleness is carried onto
                // the repaired graph so the stale-ratio policy can still
                // schedule a clean fresh rebuild.
                if let Some(target) = graphs.iter_mut().find(|s| s.start == 0) {
                    if target.graph.is_resident() {
                        let stale = target.graph.overwrites_since_build();
                        if stale > 0 && !carried_overwrites.iter().any(|(g, _)| *g == group) {
                            carried_overwrites.push((group, stale));
                        }
                        if !rebuild_starts.contains(&group) {
                            rebuild_starts.push(group);
                        }
                        continue;
                    }
                    if let Some(vector) = Vectors::read_slot_cow(
                        &vsnap,
                        slot as u64,
                        segment_slots,
                        dim,
                        files.vectors.dtype_meta(),
                    )
                    .ok()
                    .flatten()
                    {
                        if !target.graph.insert_new(
                            slot - target.start,
                            &vector,
                            &crate::index::hnsw::SegmentVectors {
                                vectors: &vsnap,
                                segment_slots,
                                slot_base: target.start,
                                dtype: files.vectors.dtype_meta(),
                            },
                        ) {
                            if !rebuild_starts.contains(&group) {
                                rebuild_starts.push(group);
                            }
                            continue;
                        }
                    }
                    target.end = target.end.max(slot + 1);
                    continue;
                }
            }
            if !rebuild_starts.contains(&group) {
                rebuild_starts.push(group);
            }
        }

        // Rebuilding whole groups is a build like any other: reserve its
        // transient graph bytes before touching a group. The first-group
        // incremental inserts above operate on the already-resident graph
        // and need no reservation. A refused reservation retains the
        // pending slots for the next tick; exact scan covers them meanwhile.
        let _build_guard = if rebuild_starts.is_empty() {
            None
        } else {
            let live_in_groups: u64 = {
                let tombstones = files.tombstones.load();
                rebuild_starts
                    .iter()
                    .map(|&start| {
                        let end = (start as u64 + group_slots).min(boundary as u64) as u32;
                        (start..end).filter(|slot| !tombstones.bit(*slot as usize)).count()
                            as u64
                    })
                    .sum()
            };
            self.begin_build(crate::storage::build_budget::hnsw_plan(
                &config,
                live_in_groups,
            ))
        };
        if _build_guard.is_none() && !rebuild_starts.is_empty() {
            for &start in &rebuild_starts {
                let end = (start as u64 + group_slots).min(boundary as u64) as u32;
                retained_on_failure.extend(
                    pending
                        .iter()
                        .copied()
                        .filter(|slot| *slot >= start && *slot < end),
                );
            }
            rebuild_starts.clear();
        }

        for start in rebuild_starts {
            let end = (start as u64 + group_slots).min(boundary as u64) as u32;
            match self.rebuild_segment_hnsw(
                SegmentBuildSpec {
                    start,
                    end,
                    name: &name,
                    dim,
                    metric,
                    segment_slots,
                    grouped: true,
                },
                &config,
            ) {
                Ok(Some(segment)) => {
                    // A rebuilt group supersedes every published entry it
                    // covers, including stale partial ranges left over from
                    // an earlier tail era; the loader only ever opens one
                    // graph per group frame.
                    if let Some((_, stale)) = carried_overwrites.iter().find(|(g, _)| *g == start) {
                        segment.graph.add_overwrites(*stale);
                    }
                    graphs.retain(|s| s.end <= start || s.start >= end);
                    graphs.push(segment);
                }
                Ok(None) => {}
                Err(e) => {
                    tracing::warn!(error = %e, "HNSW group rebuild failed");
                    retained_on_failure.extend(
                        pending
                            .iter()
                            .copied()
                            .filter(|slot| *slot >= start && *slot < end),
                    );
                }
            }
        }
        graphs.sort_by_key(|segment| segment.start);
        let retained_len = {
            // Same publication protocol as a full build: serialize the graph
            // swap and pending reconciliation with `register_slot` under the
            // store write lock, so a concurrent writer cannot restore a stale
            // graph list after slots covered by this drain left `pending`.
            let _inner = self.inner.write();
            #[cfg(debug_assertions)]
            let ranges: Vec<(u32, u32)> = graphs.iter().map(|s| (s.start, s.end)).collect();
            files.hnsw_segments.store(Arc::new(graphs));
            let retained: Vec<u32> = pending
                .into_iter()
                .filter(|slot| {
                    (*slot as u64) >= boundary as u64 || retained_on_failure.contains(slot)
                })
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
        tracing::debug!(
            collection = %name,
            retained_len,
            "HNSW appendable tail retained for exact scan"
        );
    }
}
