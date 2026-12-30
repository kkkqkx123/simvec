use std::collections::BTreeMap;
use std::sync::atomic::Ordering as AtomicOrdering;
use std::sync::Arc;

use crate::error::Result;
use crate::types::{IndexConfig, QuantizationConfig};

use super::super::quant::QuantStore;
use super::super::{CollectionStore, WalRecord};

/// Deletes to accumulate before `after_mutation` runs a whole-store HNSW
/// repair. The sweep takes `build_mutex` and counts tombstones across every
/// segment; each delete already heals the graph that held the deleted slot.
const HNSW_REPAIR_TOMBSTONE_BATCH: u64 = 256;

impl CollectionStore {
    /// Incrementally repair the HNSW graph by removing references to
    /// tombstoned slots from adjacency lists.
    ///
    /// This is an alternative to full rebuild after compaction: instead of
    /// invalidating the entire index, only nodes with stale references are
    /// touched. The repair is idempotent and can be called repeatedly as
    /// tombstones accumulate.
    ///
    /// Returns the number of nodes whose adjacency lists were modified,
    /// or 0 if no index is published or no repair was needed.
    pub fn repair_hnsw(&self) -> Result<usize> {
        let data = self.data_arc();
        let segments = data.hnsw_segments.load();
        if segments.is_empty() {
            // No published graph: nothing can be stale, so the backlog that
            // triggers the next sweep stays empty as well.
            self.hnsw_tombstones_pending
                .store(0, AtomicOrdering::Relaxed);
            return Ok(0);
        }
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
                    _ => crate::types::HnswConfig::default(),
                },
            )
        };
        let boundary = super::super::segments::immutable_end(next_slot, segment_slots);
        let group_slots = super::super::segments::hnsw_group_slots(segment_slots);
        let tombstones = data.tombstones.load();
        let vectors = data.vectors.snapshot();
        let _guard = self.build_mutex.lock();
        // Partition published entries: complete-region entries regroup by
        // frame (one rebuild covers the whole current frame, absorbing
        // stale partial ranges left over from an earlier tail era), while
        // tail entries keep per-entry handling below.
        let mut frames: BTreeMap<u32, Vec<super::super::segment_hnsw::SegmentHnsw>> =
            BTreeMap::new();
        let mut tail_entries: Vec<super::super::segment_hnsw::SegmentHnsw> = Vec::new();
        for segment in segments.iter() {
            if segment.start >= boundary {
                tail_entries.push(segment.clone());
            } else {
                frames
                    .entry(super::super::segments::hnsw_group_start(
                        segment.start as u64,
                        segment_slots,
                    ))
                    .or_default()
                    .push(segment.clone());
            }
        }
        let mut repaired = 0usize;
        let mut graphs = Vec::with_capacity(segments.len() + frames.len());
        for (gstart, members) in frames {
            let gend = (gstart as u64 + group_slots).min(boundary as u64) as u32;
            let dirty = members.iter().any(|member| {
                let len = (member.end - member.start).max(1) as usize;
                let dead = (member.start..member.end)
                    .filter(|slot| tombstones.bit(*slot as usize))
                    .count();
                let drift = dead as f64 / len as f64;
                // A few tombstones are repaired through their complete inbound
                // neighborhoods; a dense stale graph is cheaper to rebuild.
                // Heals materialize a resident segment once, then run on the
                // heap graph for the rest of this pass.
                !member.graph.covers_all(len) || drift > 0.25 || member.graph.stale_ratio() > 0.25
            });
            if dirty {
                if let Some(rebuilt) = self.rebuild_segment_hnsw(
                    crate::storage::index_lifecycle::SegmentBuildSpec {
                        start: gstart,
                        end: gend,
                        name: &name,
                        dim,
                        metric,
                        segment_slots,
                        grouped: true,
                    },
                    &config,
                )? {
                    graphs.push(rebuilt);
                    repaired += (gend - gstart) as usize;
                    continue;
                }
            }
            for mut member in members {
                let dead = (member.start..member.end)
                    .filter(|slot| tombstones.bit(*slot as usize))
                    .count();
                if dead > 0 {
                    let metrics = self.metrics_arc();
                    let dtype = data.vectors.dtype_meta();
                    for slot in member.start..member.end {
                        if tombstones.bit(slot as usize) {
                            member.graph.heal_deleted_with_dtype(
                                slot - member.start,
                                &crate::index::hnsw::SegmentVectors {
                                    vectors: &vectors,
                                    segment_slots,
                                    slot_base: member.start,
                                    dtype,
                                },
                                |global| tombstones.bit(global as usize),
                                &metrics,
                            );
                        }
                    }
                    repaired += dead;
                }
                graphs.push(member);
            }
        }
        // Tail entries keep the per-entry discipline: heal live
        // neighborhoods, rebuild only the tail range when too stale.
        for segment in tail_entries {
            let len = (segment.end - segment.start).max(1) as usize;
            let dead = (segment.start..segment.end)
                .filter(|slot| tombstones.bit(*slot as usize))
                .count();
            let drift = dead as f64 / len as f64;
            // A few tombstones are repaired through their complete inbound
            // neighborhoods; a dense stale graph is cheaper to rebuild.
            // Heals materialize a resident segment once, then run on the
            // heap graph for the rest of this pass.
            if !segment.graph.covers_all(len) || drift > 0.25 || segment.graph.stale_ratio() > 0.25
            {
                if let Some(rebuilt) = self.rebuild_segment_hnsw(
                    crate::storage::index_lifecycle::SegmentBuildSpec {
                        start: segment.start,
                        end: segment.end,
                        name: &name,
                        dim,
                        metric,
                        segment_slots,
                        grouped: false,
                    },
                    &config,
                )? {
                    graphs.push(rebuilt);
                    repaired += len;
                    continue;
                }
            } else if dead > 0 {
                let mut segment = segment;
                let metrics = self.metrics_arc();
                let dtype = data.vectors.dtype_meta();
                for slot in segment.start..segment.end {
                    if tombstones.bit(slot as usize) {
                        segment.graph.heal_deleted_with_dtype(
                            slot - segment.start,
                            &crate::index::hnsw::SegmentVectors {
                                vectors: &vectors,
                                segment_slots,
                                slot_base: segment.start,
                                dtype,
                            },
                            |global| tombstones.bit(global as usize),
                            &metrics,
                        );
                    }
                }
                repaired += dead;
                graphs.push(segment);
                continue;
            }
            graphs.push(segment);
        }
        data.hnsw_segments.store(Arc::new(graphs));
        // The sweep consumed every tombstone that existed when it started.
        // Deletes applied while it ran re-increment the counter, so the next
        // batch is still detected.
        self.hnsw_tombstones_pending
            .store(0, AtomicOrdering::Relaxed);
        Ok(repaired)
    }

    /// Whether enough deletes accumulated to justify a whole-store graph
    /// repair. Cheap: one relaxed load, no locks. The batch comes from the
    /// engine tuning and defaults to the historical constant when unset.
    pub(crate) fn hnsw_repair_due(&self) -> bool {
        let batch = self
            .storage
            .hnsw_repair_tombstone_batch
            .unwrap_or(HNSW_REPAIR_TOMBSTONE_BATCH);
        self.hnsw_tombstones_pending.load(AtomicOrdering::Relaxed) >= batch
    }

    /// Build or rebuild quantization from the current live set.
    ///
    /// Heavy work (collecting vectors and training codebooks) runs without
    /// holding the store write lock, under the same `build_mutex` that
    /// serializes index builds and compaction. The product codebook requires
    /// k-means; scalar/binary need only a range scan.
    pub fn build_quantization(&self) -> Result<bool> {
        self.ensure_not_poisoned()?;
        let qc = {
            let inner = self.inner.read();
            match &inner.meta.quantization_config {
                Some(qc) => qc.clone(),
                _ => return Ok(false),
            }
        };
        // Exclusive with compaction and index builds (order: compact -> build)
        // so slot numbers stay stable and quant files are not rewritten
        // concurrently by compaction.
        let _compact_guard = self.compact_mutex.lock();
        let _guard = self.build_mutex.lock();
        let dim_preview = self.inner.read().meta.vector_size;
        let sample_bytes = crate::storage::build_budget::sample_budget_bytes(
            &self.storage,
            self.quota_used_bytes(),
            self.memory_account().as_ref(),
        );
        let needs_sample = !matches!(qc.quant_type, crate::types::QuantizationType::Binary { .. });
        if needs_sample && sample_bytes == 0 {
            tracing::info!(
                collection = %self.inner.read().meta.collection.clone(),
                "no sample budget left; skipping quantization build"
            );
            return Ok(false);
        }
        let sample_bytes = if needs_sample { sample_bytes } else { 0 };
        let plan = crate::storage::build_budget::quant_plan(
            &qc.quant_type,
            dim_preview,
            sample_bytes,
        );
        let guard = match self.begin_build(plan) {
            Some(guard) => guard,
            None => return Ok(false),
        };
        let (dim, distance, segment_slots, next_slot) = {
            let inner = self.inner.read();
            (
                inner.meta.vector_size,
                inner.meta.distance,
                inner.meta.segment_slots,
                inner.meta.next_slot,
            )
        };
        let data = self.data_arc();
        // If store has no quant yet, create one now.
        {
            let mut qguard = data.quant.write();
            if qguard.is_none() {
                let capacity = self.inner.read().meta.slot_capacity;
                *qguard = Some(QuantStore::create(
                    data.dir(),
                    dim,
                    distance,
                    &qc,
                    segment_slots,
                    capacity,
                )?);
            }
        }
        let live: Vec<u32> = {
            let tomb = data.tombstones.load();
            (0..next_slot as u32)
                .filter(|&s| !tomb.bit(s as usize))
                .collect()
        };
        if live.is_empty() {
            return Ok(false);
        }
        let vsnap = data.vectors.snapshot();
        // Delegate training to QuantStore. No external cancellation source is
        // wired yet; rebuild checks the flag cooperatively.
        let stopped = std::sync::atomic::AtomicBool::new(false);
        let quant_store = data.quant.read();
        let qs = quant_store.as_ref().expect("quant store exists");
        qs.rebuild(
            &vsnap,
            segment_slots,
            &live,
            dim,
            &stopped,
            data.vectors.dtype_meta(),
            guard.sample_bytes,
        )?;
        Ok(true)
    }

    /// Whether quantization is active and ready for search.
    pub fn has_quantization(&self) -> bool {
        self.data_arc()
            .quant
            .read()
            .as_ref()
            .is_some_and(|q| q.is_ready())
    }

    /// Quantization config in effect, if any.
    pub fn quantization_config(&self) -> Option<crate::types::QuantizationConfig> {
        self.inner.read().meta.quantization_config.clone()
    }

    /// Replace quantization config at runtime (engine setting). Persists to
    /// `meta.bin` and creates or replaces the quant files accordingly.
    ///
    /// Crash-safe order: quant files are created/synced first, then `meta.bin`
    /// is swapped. If the process crashes before `meta.bin` is durable the
    /// collection reopens without quantization (fallback to exact); orphan
    /// quant files are discarded on the next open.
    pub fn set_quantization_config(&self, config: QuantizationConfig) -> Result<()> {
        self.ensure_not_poisoned()?;
        config.validate(self.inner.read().meta.vector_size)?;
        // Create quant files before persisting meta, so a crash
        // cannot leave meta claiming quantization while files are missing.
        let new_quant = {
            // Pre-create the store while not holding the inner write lock.
            let (dim, distance, segment_slots, slot_capacity) = {
                let inner = self.inner.read();
                (
                    inner.meta.vector_size,
                    inner.meta.distance,
                    inner.meta.segment_slots,
                    inner.meta.slot_capacity,
                )
            };
            let data = self.data_arc();
            let mut qguard = data.quant.write();
            if qguard.is_none() {
                *qguard = Some(QuantStore::create(
                    data.dir(),
                    dim,
                    distance,
                    &config,
                    segment_slots,
                    slot_capacity,
                )?);
            } else if qguard.as_ref().is_some_and(|q| q.config() != &config) {
                // Config type changed: recreate files.
                *qguard = None;
                let _ = std::fs::remove_file(data.dir().join("quant.bin"));
                let _ = std::fs::remove_file(data.dir().join("quant_meta.bin"));
                *qguard = Some(QuantStore::create(
                    data.dir(),
                    dim,
                    distance,
                    &config,
                    segment_slots,
                    slot_capacity,
                )?);
            }
            // Hold the quant guard briefly to ensure files are durable before
            // meta claims them; QuantStore::create already fsyncs.
            drop(qguard);
            Some(config.clone())
        };
        let mut inner = self.inner.write();
        inner.meta.quantization_config = new_quant;
        inner.meta.save(&self.data_dir())?;
        // Route the marker through the commit queue so it carries a freshly
        // allocated LSN in queue order: reusing `last_applied_txn` here could
        // duplicate a concurrent transaction's LSN and break segment-name
        // continuity. Replay for `Quantize` is a no-op because quant files
        // are derived and rebuildable.
        // Best-effort: WAL failure after meta save is still recoverable
        // (open discards corrupt quant files and falls back to exact).
        drop(inner);
        let _ = self.apply_ops(&[WalRecord::Quantize]);
        Ok(())
    }
}
