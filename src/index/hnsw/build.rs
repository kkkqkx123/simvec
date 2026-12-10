use std::sync::atomic::Ordering;
use std::sync::Arc;

use crate::error::{Result, VectorSearchError};
use crate::index::IndexBuildParams;
use crate::index::{MmapVectorAccess, VectorAccess};
use crate::metrics::timed_write_lock;
use crate::types::HnswConfig;

use super::*;

impl HnswIndex {
    /// Build a fresh index by inserting the given live slots (off the store
    /// lock; `params.slots` must be sorted ascending).
    ///
    /// `HnswConfig::max_indexing_threads` selects the build shape:
    /// - unset/0: sequential insertion on the global rayon pool;
    /// - 1: sequential insertion on a dedicated single-thread pool;
    /// - n >= 2: n workers insert disjoint round-robin slot subsets into the
    ///   shared graph concurrently (entry-point publication serialized by
    ///   [`Self::promote_lock`]). Topology then depends on interleaving, so
    ///   only recall invariants hold — asserted by the multi-worker tests.
    ///
    /// `IndexBuildParams::progress`, when attached, is incremented once per
    /// processed slot and emits milestone debug logs.
    pub(crate) fn build(params: &IndexBuildParams<'_>, config: &HnswConfig) -> Result<Self> {
        let access = MmapVectorAccess::new_with_dtype(
            params.vectors,
            params.segment_slots,
            params.dim,
            params.dtype_meta,
        );
        let index = Self::build_from_access(
            params.collection,
            params.dim,
            params.metric,
            params.slots,
            &BuildAccess {
                access: &access,
                segment_slots: params.segment_slots,
                slot_base: params.slot_base,
            },
            params.progress,
            config,
        )?;
        Ok(index)
    }

    /// Build a fresh index from an arbitrary [`VectorAccess`] source. Used by
    /// named dense spaces, whose vectors live in the authoritative columnar
    /// blob store rather than a duplicate `vectors.bin`. The insertion
    /// algorithm is identical to [`Self::build`]; only the vector source is
    /// swapped. `slots` are global slots; `access` resolves them directly.
    pub(crate) fn build_from_access(
        collection: &str,
        dim: usize,
        metric: crate::types::DistanceMetric,
        slots: &[u32],
        source: &BuildAccess<'_>,
        progress: Option<&AtomicU64>,
        config: &HnswConfig,
    ) -> Result<Self> {
        config.validate()?;
        let mut seed = collection.len() as u64;
        for b in collection.as_bytes() {
            seed = seed.wrapping_mul(0x100_0000_01b3) ^ (*b as u64);
        }
        seed ^= slots.len() as u64;
        seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);

        let index = Self::new(dim, metric, config, seed);
        let total = slots.len() as u64;
        // Milestone for periodic progress logging: every ~10% of a large
        // build, at most every 10k slots on huge corpora.
        let milestone = (total / 10).max(10_000);
        let insert_one = |index: &Self, slot: u32| {
            if let Some(v) = source.access.get((slot + source.slot_base) as u64) {
                index.insert_with_access(
                    slot,
                    &v,
                    source.access,
                    source.segment_slots,
                    source.slot_base,
                );
            }
            if let Some(progress) = progress {
                let done = progress.fetch_add(1, Ordering::Relaxed) + 1;
                if done % milestone == 0 || done == total {
                    tracing::debug!(
                        collection = %collection,
                        done,
                        total,
                        "hnsw build progress"
                    );
                }
            }
        };

        let workers = match config.max_indexing_threads {
            Some(threads) if threads >= 2 => threads.min(slots.len().max(1)),
            _ => 1,
        };
        if workers > 1 {
            // Concurrent workers share one pool sized to their count; the
            // per-insert distance fan-outs also land on this pool. Pool
            // tasks are pure distance math and never take graph locks, so
            // nested joins cannot deadlock against worker progress.
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .map_err(|e| VectorSearchError::Internal(format!("hnsw build thread pool: {e}")))?;
            std::thread::scope(|scope| {
                let index_ref = &index;
                let pool_ref = &pool;
                for w in 0..workers {
                    scope.spawn(move || {
                        pool_ref.install(|| {
                            for (i, &slot) in slots.iter().enumerate() {
                                if i % workers == w {
                                    insert_one(index_ref, slot);
                                }
                            }
                        });
                    });
                }
            });
        } else if matches!(config.max_indexing_threads, Some(threads) if threads == 1) {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .map_err(|e| VectorSearchError::Internal(format!("hnsw build thread pool: {e}")))?;
            pool.install(|| {
                for &slot in slots {
                    insert_one(&index, slot);
                }
            });
        } else {
            for &slot in slots {
                insert_one(&index, slot);
            }
        }
        index
            .built_at_live_count
            .store(slots.len() as u64, Ordering::Relaxed);
        Ok(index)
    }

    /// Paper Algorithm 1 (insert). `vector` is the freshly written value of
    /// `slot`; all other node values come from the mmap snapshots.
    ///
    /// Inserting an already-present slot is a counted no-op: overwrite
    /// upserts keep their graph position (see the module docs for the
    /// trade-off) and bump [`Self::overwrites_since_build`].
    ///
    /// Safe to call concurrently for disjoint slots: node registration and
    /// adjacency updates take their own locks, and both entry-point
    /// transitions (first node, higher-level promotion) run under
    /// [`Self::promote_lock`] with a fresh re-read so concurrent builders
    /// can neither orphan a first node nor clobber an already-higher entry.
    /// Backwards-compatible mmap entry point. Dense callers keep their
    /// existing signature; the vector source is wrapped for the trait path.
    #[cfg(test)]
    pub(crate) fn insert(
        &self,
        slot: u32,
        vector: &[f32],
        vectors: &[Arc<memmap2::Mmap>],
        segment_slots: u32,
        slot_base: u32,
    ) {
        self.insert_with_dtype(
            slot,
            vector,
            &SegmentVectors {
                vectors,
                segment_slots,
                slot_base,
                dtype: crate::storage::vectors::VectorDtypeMeta::default(),
            },
        );
    }

    pub(crate) fn insert_with_dtype(&self, slot: u32, vector: &[f32], source: &SegmentVectors<'_>) {
        let access = MmapVectorAccess::new_with_dtype(
            source.vectors,
            source.segment_slots,
            self.dim,
            source.dtype,
        );
        self.insert_with_access(
            slot,
            vector,
            &access,
            source.segment_slots,
            source.slot_base,
        );
    }

    /// Insert a point resolving its neighbors' vectors through [`VectorAccess`].
    /// This is the single implementation shared by dense (mmap) and named
    /// (authoritative blob) spaces.
    pub(crate) fn insert_with_access(
        &self,
        slot: u32,
        vector: &[f32],
        access: &dyn VectorAccess,
        segment_slots: u32,
        slot_base: u32,
    ) {
        if self.node(slot).is_some() {
            self.note_overwrite();
            return;
        }

        let level = self.random_level();
        let node = Arc::new(Node::new(level));
        {
            let mut nodes = self.nodes.write();
            if slot as usize >= nodes.len() {
                nodes.resize(slot as usize + 1, None);
            }
            nodes[slot as usize] = Some(Arc::clone(&node));
        }

        // First node in the graph: claim it under the promotion lock so a
        // racing builder cannot leave two unlinked roots.
        if self.entry.read().is_none() {
            let claim = self.promote_lock.lock();
            if self.entry.read().is_none() {
                *self.entry.write() = Some(EntryPoint { slot, level });
                return;
            }
            drop(claim);
        }

        self.connect_slot(
            slot,
            level,
            &node,
            &HnswSearchContext {
                query: vector,
                tombstones: None,
                vectors: access,
                segment_slots,
                slot_base,
                filter_mask: None,
                quant: None,
                query_norm: None,
            },
        );

        if level > self.entry.read().map_or(0, |e| e.level) {
            // Publish the new higher entry under the promotion lock,
            // re-reading the latest state: another builder may have promoted
            // an even-higher entry in the meantime, and clobbering it would
            // strand its upper layers.
            let _publish = self.promote_lock.lock();
            if self.entry.read().as_ref().is_none_or(|e| level > e.level) {
                *self.entry.write() = Some(EntryPoint { slot, level });
            }
        }
    }

    /// Connect an already-materialised node at `slot` (with the given `level`)
    /// to the graph using `vector`. Shared by fresh inserts and in-place
    /// replacements: the entry-point claim is deliberately left to the caller
    /// so a replacement, which keeps its level, never moves the entry.
    fn connect_slot(&self, slot: u32, level: u8, node: &Arc<Node>, ctx: &HnswSearchContext<'_>) {
        // Snapshot the entry once. It may move upward while this connects;
        // descending from the stale (still valid) snapshot only risks missing
        // newer shortcuts, never correctness.
        let Some(entry) = *self.entry.read() else {
            return;
        };

        let Some(entry_dist) =
            ctx.vectors
                .distance_to((entry.slot + ctx.slot_base) as u64, ctx.query, self.metric)
        else {
            return;
        };
        let mut ep = vec![Cand {
            dist: entry_dist,
            slot: entry.slot,
        }];

        // Phase 1: greedy descent through layers above `level` (ef = 1).
        let mut lc = entry.level;
        while lc > level {
            let Some(&start) = ep.first() else {
                return;
            };
            let best = self.greedy_step(ctx, start, lc);
            ep = vec![best];
            lc -= 1;
        }

        // Phase 2: search + connect on each layer down to the ground.
        for layer in (0..=level.min(entry.level)).rev() {
            let result = self.search_layer(&ep, self.ef_construct, layer, ctx);
            let selected = self.select_neighbors(
                &result.live,
                self.layer_cap(layer),
                ctx.vectors,
                ctx.slot_base,
            );
            let previous = {
                let mut adjacency =
                    timed_write_lock(self.lock_metrics.as_deref(), node.layer(layer));
                let previous = adjacency.clone();
                *adjacency = selected.iter().map(|c| c.slot).collect();
                previous
            };
            let new: Vec<u32> = selected.iter().map(|c| c.slot).collect();
            self.record_neighbor_change(slot, layer, &previous, &new);
            for cand in &selected {
                self.link_neighbor(
                    cand.slot,
                    slot,
                    cand.dist,
                    layer,
                    ctx.vectors,
                    ctx.slot_base,
                );
            }
            ep = result.live;
        }
    }

    /// Replace the vector at an existing slot in place (K-3b): the slot and
    /// its level are unchanged, only the authoritative vector moved. Every
    /// edge into and out of the node is torn down first (the same local repair
    /// a delete performs), then the node is reconnected with the new vector.
    ///
    /// The node is never removed from `nodes`, so concurrent readers keep
    /// seeing a complete node set; between the two phases a traversal may
    /// observe a partially rewired neighbourhood, which is safe (no dangling
    /// edges — `link_neighbor` only ever adds live peers) and self-heals once
    /// the connect pass finishes. Callers hold the store write lock.
    pub(crate) fn replace_point_with_access(
        &self,
        slot: u32,
        vector: &[f32],
        access: &dyn VectorAccess,
        slot_base: u32,
    ) {
        let Some(node) = self.node(slot) else {
            return;
        };
        // Tear down: drop this node's edges and every peer's edge into it.
        // `deleted` is empty here — the node stays live, we only rewiring it.
        // Reuse the heal pass with a predicate that marks nobody deleted; it
        // still clears `slot`'s adjacency and reverse lists at the end.
        self.heal_deleted_with_access(slot, access, slot_base, |_| false);
        // Reconnect with the new vector, preserving the node's level.
        self.connect_slot(
            slot,
            node.level,
            &node,
            &HnswSearchContext {
                query: vector,
                tombstones: None,
                vectors: access,
                segment_slots: u32::MAX,
                slot_base,
                filter_mask: None,
                quant: None,
                query_norm: None,
            },
        );
    }

    /// Paper Algorithm 4 (SELECT-NEIGHBORS-HEURISTIC) with pgvector's
    /// keep-pruned-connections variant: discarded candidates backfill `r`
    /// up to `lm` so nodes never end up under-connected.
    ///
    /// Pairwise distances are measured between candidate vectors, not
    /// against the query.
    pub(super) fn select_neighbors(
        &self,
        candidates: &[Cand],
        lm: usize,
        access: &dyn VectorAccess,
        slot_base: u32,
    ) -> Vec<Cand> {
        let mut out = Vec::with_capacity(lm);
        self.select_neighbors_into(candidates, lm, access, slot_base, &mut out);
        out
    }

    /// Heuristic selection writing into a caller-provided buffer so hot paths
    /// (reverse-link overflow) select without a per-call allocation. The
    /// sorted pool and pruned spill still reuse the per-thread capacity; only
    /// `out` grows, once per thread, to the layer cap.
    pub(super) fn select_neighbors_into(
        &self,
        candidates: &[Cand],
        lm: usize,
        access: &dyn VectorAccess,
        slot_base: u32,
        out: &mut Vec<Cand>,
    ) {
        SELECT_SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            let mut sorted = std::mem::take(&mut scratch.sorted);
            let mut pruned = std::mem::take(&mut scratch.pruned);
            sorted.clear();
            pruned.clear();
            sorted.extend_from_slice(candidates);
            sorted.sort_unstable_by(|a, b| a.dist.total_cmp(&b.dist));
            out.clear();
            if sorted.len() <= lm {
                out.extend_from_slice(&sorted);
                scratch.sorted = sorted;
                scratch.pruned = pruned;
                return;
            }

            for cand in sorted.drain(..) {
                if out.len() == lm {
                    break;
                }
                // Only the *pair* distances need vectors. Probing existence
                // through `has_vector` keeps a typed source from decoding the
                // candidate just to test it, and every pairwise check below
                // goes through `distance_between`, which decodes both sides
                // into reused scratches instead of allocating one `Vec` per
                // pair (`lm` pairs per candidate).
                let cand_slot = (cand.slot + slot_base) as u64;
                if !access.has_vector(cand_slot) {
                    continue;
                }
                // Pairwise checks stay sequential: the fan-out is at most `lm`
                // distances (~microseconds), far below rayon task-routing cost.
                // Routing each check through the global pool made builds orders
                // of magnitude slower (every join wakes the worker threads) with
                // no compute to amortize it. Slot-level parallelism belongs to
                // the multi-worker build path, not this inner loop.
                let mut closer = true;
                for s in out.iter() {
                    let Some(pair_dist) = access.distance_between(
                        cand_slot,
                        (s.slot + slot_base) as u64,
                        self.metric,
                    ) else {
                        closer = false;
                        break;
                    };
                    // Strictly-farther-from-every-selected means diverse enough
                    // to keep (pgvector CheckElementCloser).
                    if pair_dist <= cand.dist {
                        closer = false;
                        break;
                    }
                }
                if closer {
                    out.push(cand);
                } else {
                    pruned.push(cand);
                }
            }
            for cand in pruned.drain(..) {
                if out.len() == lm {
                    break;
                }
                out.push(cand);
            }
            scratch.sorted = sorted;
            scratch.pruned = pruned;
        })
    }

    /// Add the reverse edge `neighbor -> slot`, shrinking the neighbor's
    /// list heuristically when it exceeds the layer cap (pgvector
    /// UpdateNeighborOnDisk + HnswUpdateConnection).
    pub(super) fn link_neighbor(
        &self,
        neighbor: u32,
        slot: u32,
        dist_to_neighbor: f32,
        layer: u8,
        access: &dyn VectorAccess,
        slot_base: u32,
    ) {
        let Some(node) = self.node(neighbor) else {
            return;
        };
        let lm = self.layer_cap(layer);
        let mut adj = timed_write_lock(self.lock_metrics.as_deref(), node.layer(layer));
        if adj.contains(&slot) {
            return;
        }
        if adj.len() < lm {
            let previous = adj.clone();
            adj.push(slot);
            drop(adj);
            self.record_neighbor_change(neighbor, layer, &previous, &[slot]);
            return;
        }

        // Overflow: reselect around the neighbor's own vector. The pool is
        // bounded by the layer cap (a few dozen entries), so the distance
        // fan-out stays sequential — rayon routing would dominate the work.
        // The pool and the selection output reuse the per-thread link buffers
        // and the adjacency list is rewritten in place (it was full, so the
        // reselected set fits), which removes every per-overflow allocation
        // from this hot path. Distances are node→node, so they come from
        // `distance_between` (no per-pair decode allocation for typed
        // sources); the neighbor's own vector is never materialized.
        let neighbor_slot = (neighbor + slot_base) as u64;
        if !access.has_vector(neighbor_slot) {
            return;
        }
        let previous = adj.clone();
        let mut new = Vec::with_capacity(lm);
        LINK_SCRATCH.with(|link_cell| {
            let mut link = link_cell.borrow_mut();
            let HnswLinkScratch { pool, selected } = &mut *link;
            pool.clear();
            pool.extend(adj.iter().filter_map(|&s| {
                let dist =
                    access.distance_between(neighbor_slot, (s + slot_base) as u64, self.metric)?;
                Some(Cand { dist, slot: s })
            }));
            pool.push(Cand {
                dist: dist_to_neighbor,
                slot,
            });
            self.select_neighbors_into(pool.as_slice(), lm, access, slot_base, selected);
            adj.clear();
            new.extend(selected.iter().map(|c| c.slot));
            adj.extend(new.iter().copied());
        });
        drop(adj);
        self.record_neighbor_change(neighbor, layer, &previous, &new);
    }

    pub(super) fn random_level(&self) -> u8 {
        let draw = -self.rng.lock().next_open01().ln() * self.ml;
        (draw as u8).min(MAX_LEVEL)
    }
}
