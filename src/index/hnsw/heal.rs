//! Deletion-local HNSW repair.
//!
//! Tombstoned nodes stay in the graph until compaction, but their neighbors
//! lose a useful shortcut when the node stops being a result. The inbound
//! lists maintained alongside forward adjacency let this pass reach every
//! node pointing at the removed slot, including links that are not reachable
//! through the removed node's own adjacency. Each touched node reselects its
//! neighborhood with the same diversity heuristic as insert, so no
//! segment-wide rebuild is needed for a single delete.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use super::*;
use crate::index::VectorAccess;

impl HnswIndex {
    /// Repair the layers of `slot` after it becomes non-live.
    ///
    /// `slot` is graph-local; `slot_base` maps it back to the global slot
    /// table used by `deleted`. Called under the store write lock, while
    /// searches may still traverse the graph under short per-layer locks.
    /// Backwards-compatible mmap entry point for dense callers.
    #[cfg(test)]
    pub(crate) fn heal_deleted(
        &self,
        slot: u32,
        vectors: &[Arc<memmap2::Mmap>],
        segment_slots: u32,
        slot_base: u32,
        deleted: impl Fn(u32) -> bool,
    ) {
        self.heal_deleted_with_dtype(
            slot,
            vectors,
            segment_slots,
            slot_base,
            deleted,
            crate::storage::vectors::VectorDtypeMeta::default(),
        );
    }

    pub(crate) fn heal_deleted_with_dtype(
        &self,
        slot: u32,
        vectors: &[Arc<memmap2::Mmap>],
        segment_slots: u32,
        slot_base: u32,
        deleted: impl Fn(u32) -> bool,
        dtype: crate::storage::vectors::VectorDtypeMeta,
    ) {
        let access =
            crate::index::MmapVectorAccess::new_with_dtype(vectors, segment_slots, self.dim, dtype);
        self.heal_deleted_with_access(slot, &access, slot_base, deleted);
    }

    /// Repair邻里 after `slot` becomes non-live, resolving vectors through
    /// [`VectorAccess`]. Shared by dense (mmap) and named (blob) spaces.
    pub(crate) fn heal_deleted_with_access(
        &self,
        slot: u32,
        access: &dyn VectorAccess,
        slot_base: u32,
        deleted: impl Fn(u32) -> bool,
    ) {
        let Some(node) = self.node(slot) else {
            return;
        };
        self.healed_nodes.fetch_add(1, Ordering::Relaxed);

        for layer in 0..=node.level {
            // Inbound and outbound links together form the complete local
            // neighborhood. Deleted peers are still repaired: their forward
            // lists must not retain an edge to the removed slot either.
            let outgoing: Vec<u32> = node.layer(layer).read().iter().copied().collect();
            let mut peers = outgoing.clone();
            for &source in node.reverse(layer).read().iter() {
                if source != slot && !peers.contains(&source) {
                    peers.push(source);
                }
            }

            for &peer_slot in &peers {
                if peer_slot == slot {
                    continue;
                }
                let Some(peer) = self.node(peer_slot) else {
                    continue;
                };
                let previous = {
                    let mut adjacency = peer.layer(layer).write();
                    let previous = adjacency.clone();
                    adjacency.retain(|&s| s != slot && !deleted(s + slot_base));
                    previous
                };
                // The peer's own vector is only ever used as the origin of the
                // reselect distances, so it is never materialized: existence is
                // a metadata probe and every distance below is node→node. For a
                // typed space that removes the per-candidate decode (and its
                // allocation) from this repair pass entirely.
                let peer_global = (peer_slot + slot_base) as u64;
                if !access.has_vector(peer_global) {
                    continue;
                }
                let cap = self.layer_cap(layer);
                let mut candidates = Vec::with_capacity(cap + peers.len());
                for &existing in &previous {
                    if existing == peer_slot || deleted(existing + slot_base) {
                        continue;
                    }
                    if let Some(dist) = access.distance_between(
                        peer_global,
                        (existing + slot_base) as u64,
                        self.metric,
                    ) {
                        candidates.push(Cand {
                            dist,
                            slot: existing,
                        });
                    }
                }
                for &other in &peers {
                    if other == peer_slot || other == slot || deleted(other + slot_base) {
                        continue;
                    }
                    if let Some(dist) = access.distance_between(
                        peer_global,
                        (other + slot_base) as u64,
                        self.metric,
                    ) {
                        candidates.push(Cand {
                            dist,
                            slot: other,
                        });
                    }
                }
                candidates.sort_unstable_by(|a, b| a.dist.total_cmp(&b.dist));
                candidates.dedup_by_key(|candidate| candidate.slot);
                let selected = self.select_neighbors(&candidates, cap, access, slot_base);
                let replacement: Vec<u32> = selected.iter().map(|c| c.slot).collect();
                {
                    let mut adjacency = peer.layer(layer).write();
                    *adjacency = replacement.clone();
                }
                self.record_neighbor_change(peer_slot, layer, &previous, &replacement);
                if previous != replacement {
                    self.healed_edges.fetch_add(
                        (previous.len() + replacement.len()) as u64,
                        Ordering::Relaxed,
                    );
                }
            }

            // Drop every edge out of the deleted node and its inbound index;
            // the tombstone filters results until compaction rebuilds the
            // whole topology.
            let previous = {
                let mut adjacency = node.layer(layer).write();
                let previous = adjacency.clone();
                adjacency.clear();
                previous
            };
            self.record_neighbor_change(slot, layer, &previous, &[]);
            node.reverse(layer).write().clear();
        }
    }
}
