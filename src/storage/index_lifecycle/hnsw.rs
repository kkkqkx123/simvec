//! HNSW segment graphs: rehydration, build/publish and pending drain.

use std::sync::atomic::Ordering as AtomicOrdering;
use std::sync::Arc;
use std::time::Instant;

use super::super::segment_hnsw::{self, SegmentHnsw};
use super::super::segments;
use super::super::vectors::Vectors;
use super::super::CollectionStore;
use super::SegmentBuildSpec;
use crate::error::Result;
use crate::index::{persist, HnswIndex, IndexBuildParams};
use crate::metrics::IndexTier;
use crate::types::{HnswConfig, IndexConfig};

impl CollectionStore {
    /// Rebuild one completed segment's HNSW graph from its live rows.
    ///
    /// Local node ids are `0..end-start`; vectors are read from the global
    /// slot range so the graph file stays independent of the generation's
    /// slot numbering.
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
        persist::save_hnsw_at(
            &segment_hnsw::file_path(files.dir(), start),
            &built.to_persisted(),
        )?;
        let quant = {
            let guard = files.quant.read();
            match guard.as_ref() {
                Some(q) if q.is_ready() => q.write_segment_file(
                    &super::super::quant::segment_file_path(files.dir(), start),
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
                    &super::super::quant::segment_file_path(files.dir(), start),
                    segment_slots,
                    q.bytes_per_vector(),
                )
            })
        } else {
            None
        };
        // Serve the freshly written file from its resident view: the heap
        // graph above only existed to run the build. A file this call just
        // wrote always opens; anything else degrades to no graph.
        let Some(frozen) = crate::index::hnsw::FrozenHnsw::open(
            &segment_hnsw::file_path(files.dir(), start),
            config,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(SegmentHnsw::resident(
            start,
            end,
            frozen,
            config.clone(),
            quant.transpose()?.flatten(),
        )))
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
        let step = segment_slots.max(1);
        for start in (0..boundary).step_by(step as usize) {
            let end = (start + step).min(boundary);
            // Open the file straight into its resident serving view: no
            // heap unpack, no reverse edges. Damage still discards the file
            // and degrades that segment to exact scan.
            let Some(frozen) = crate::index::hnsw::FrozenHnsw::open(
                &segment_hnsw::file_path(files.dir(), start),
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
                        &super::super::quant::segment_file_path(files.dir(), start),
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
        files.hnsw_segments.store(Arc::new(loaded));

        {
            let tombstones = files.tombstones.load();
            let mut p = self.pending.lock();
            p.extend(uncovered);
            for slot in boundary..next_slot as u32 {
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
    /// Build one HNSW file per completed segment.
    ///
    /// Each graph is independent: a rebuild of one segment never touches the
    /// others, and the appendable tail is left to exact scan.
    pub(super) fn build_hnsw_index(&self, config: HnswConfig) -> Result<bool> {
        let _compact_guard = self.compact_mutex.lock();
        let _guard = self.build_mutex.lock();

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
        if boundary == 0 {
            return Ok(false);
        }
        self.building.store(true, AtomicOrdering::Relaxed);
        let build_started = Instant::now();
        let step = segment_slots.max(1);
        let tombstones = self.data_arc().tombstones.load();
        let total = (0..boundary)
            .filter(|slot| !tombstones.bit(*slot as usize))
            .count();
        drop(tombstones);
        self.build_points_total
            .store(total as u64, AtomicOrdering::Relaxed);
        self.build_inserted.store(0, AtomicOrdering::Relaxed);

        let mut built = Vec::with_capacity((boundary / step) as usize + 1);
        for start in (0..boundary).step_by(step as usize) {
            let end = (start + step).min(boundary);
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
                },
                &config,
            )? {
                built.push(segment);
            }
            self.build_inserted
                .fetch_add(live as u64, AtomicOrdering::Relaxed);
        }
        let published = !built.is_empty();
        self.data_arc().hnsw_segments.store(Arc::new(built));
        self.building.store(false, AtomicOrdering::Relaxed);
        self.needs_rebuild.store(
            self.pending_len() >= segment_slots.max(1) as usize,
            AtomicOrdering::Relaxed,
        );
        if published {
            self.metrics
                .record_index_build(IndexTier::Hnsw, build_started.elapsed());
            tracing::info!(collection = %name, points = total, "HNSW segment graphs published");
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
        let _guard = self.build_mutex.lock();
        let mut graphs = (**files.hnsw_segments.load()).clone();
        let vsnap = files.vectors.snapshot();
        let mut rebuild_starts: Vec<u32> = Vec::new();
        let mut retained_on_failure: Vec<u32> = Vec::new();

        for &slot in &pending {
            if (slot as u64) >= boundary as u64 {
                continue;
            }
            let local_segment = slot / step * step;
            if local_segment == 0 && slot < step {
                // The first segment is still growing: incremental adjacency
                // edits keep the graph live under concurrent reads. A
                // resident first segment materializes here for the insert.
                if let Some(target) = graphs.iter_mut().find(|s| s.start == 0) {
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
                        let metrics = self.metrics_arc();
                        target.graph.insert_new(
                            slot - target.start,
                            &vector,
                            &crate::index::hnsw::SegmentVectors {
                                vectors: &vsnap,
                                segment_slots,
                                slot_base: target.start,
                                dtype: files.vectors.dtype_meta(),
                            },
                            &metrics,
                        );
                    }
                    target.end = target.end.max(slot + 1);
                    continue;
                }
            }
            if !rebuild_starts.contains(&local_segment) {
                rebuild_starts.push(local_segment);
            }
        }

        for start in rebuild_starts {
            let end = (start + step).min(boundary);
            match self.rebuild_segment_hnsw(
                SegmentBuildSpec {
                    start,
                    end,
                    name: &name,
                    dim,
                    metric,
                    segment_slots,
                },
                &config,
            ) {
                Ok(Some(segment)) => {
                    if let Some(existing) = graphs.iter_mut().find(|s| s.start == start) {
                        *existing = segment;
                    } else {
                        graphs.push(segment);
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    tracing::warn!(error = %e, "HNSW segment rebuild failed");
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
        files.hnsw_segments.store(Arc::new(graphs));

        let retained: Vec<u32> = pending
            .into_iter()
            .filter(|slot| (*slot as u64) >= boundary as u64 || retained_on_failure.contains(slot))
            .collect();
        let retained_len = retained.len();
        self.pending.lock().extend(retained);
        self.needs_rebuild
            .store(retained_len >= step as usize, AtomicOrdering::Relaxed);
        tracing::debug!(
            collection = %name,
            retained_len,
            "HNSW appendable tail retained for exact scan"
        );
    }
}
