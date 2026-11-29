//! Graph topology migration across a compaction re-slotting pass.
//!
//! Compaction re-packs live points into a dense prefix, so every slot number
//! moves (see `AGENTS.md`, "Background compaction"). Rebuilding the graph from
//! scratch afterwards is `O(N log N · ef_construct)` distance work — the most
//! expensive part of a compaction — even though the *topology* is unaffected by
//! renumbering. This module migrates the existing graph instead:
//!
//! - every node id goes through the caller's `old_to_new` map;
//! - adjacency entries pointing at reclaimed slots are dropped, and the nodes
//!   that lost an edge re-select their ground-layer neighbourhood from the
//!   surviving 2-hop candidates (the neighbours of the reclaimed nodes), using
//!   the *old* id space so distances are computed against the authoritative
//!   source that is still published at staging time;
//! - levels, the entry point and the deterministic level-draw seed are carried
//!   over, so incremental inserts after the migration behave as if the graph
//!   had never been rebuilt.
//!
//! Nothing here touches the persisted format: [`super::HnswIndex::to_persisted`]
//! still writes "node id = global slot", so the saved file is an ordinary
//! `hnsw.bin` for the new generation. Topology migration is an optimization,
//! never a requirement: when the graph cannot be migrated safely the caller
//! falls back to a full rebuild.

use std::sync::Arc;

use crate::error::Result;
use crate::index::VectorAccess;

use super::*;

/// A migrated graph plus the ids that needed edge repair.
pub(crate) struct RemappedGraph {
    pub(crate) index: HnswIndex,
    /// New-generation ids whose ground-layer neighbourhood had lost at least
    /// one edge to a reclaimed slot. Their adjacency in `index` already holds
    /// the repaired selection; the list is reported for observability and for
    /// tests that assert the repair actually ran.
    pub(crate) orphaned: Vec<u32>,
}

impl HnswIndex {
    /// Rebuild this graph with new node ids, keeping topology.
    ///
    /// `old_to_new[old_slot]` is the new id the point occupying `old_slot` got
    /// after compaction, or `None` when that slot was reclaimed. `access` must
    /// resolve **old** slots: distances are only ever compared within one slot
    /// space, and the vectors themselves are byte-identical before and after
    /// compaction.
    ///
    /// Returns `Ok(None)` when the graph cannot be migrated safely — no nodes
    /// survive the mapping, or no entry point can be chosen — so the caller
    /// falls back to a full rebuild. Any structural surprise is reported as
    /// `Err` and treated the same way by the caller: derived data must only
    /// ever degrade.
    pub(crate) fn remap_topology(
        &self,
        old_to_new: &[Option<u32>],
        access: &dyn VectorAccess,
    ) -> Result<Option<RemappedGraph>> {
        let nodes = self.nodes.read();
        if nodes.is_empty() {
            return Ok(None);
        }

        // New id -> old id, so a repaired selection expressed in the old slot
        // space can be written back into the right new node.
        let mut old_of_new: Vec<Option<u32>> = Vec::new();
        let mut new_of_old: Vec<Option<u32>> = vec![None; nodes.len()];
        for (old, node) in nodes.iter().enumerate() {
            if node.is_none() {
                continue;
            }
            let Some(new) = old_to_new.get(old).copied().flatten() else {
                continue;
            };
            if old_of_new.len() <= new as usize {
                old_of_new.resize(new as usize + 1, None);
            }
            // Two old nodes claiming one new id would silently merge two
            // neighbourhoods; refuse instead of guessing.
            if old_of_new[new as usize].is_some() {
                return Err(crate::error::VectorSearchError::CorruptData(format!(
                    "hnsw remap: new slot {new} claimed by two old slots"
                )));
            }
            old_of_new[new as usize] = Some(old as u32);
            new_of_old[old] = Some(new);
        }
        let live = old_of_new.iter().filter(|entry| entry.is_some()).count();
        if live == 0 {
            return Ok(None);
        }

        let config = self.config_snapshot();
        let index = Self::new(self.dim, self.metric, &config, self.seed);
        let mut remapped: Vec<Option<Arc<Node>>> = vec![None; old_of_new.len()];
        let mut damaged: Vec<(u32, u32)> = Vec::new();

        for (old, node) in nodes.iter().enumerate() {
            let Some(node) = node else { continue };
            let Some(new) = new_of_old[old] else { continue };
            let fresh = Arc::new(Node::new(node.level));
            let mut lost_ground_edge = false;
            for layer in 0..=node.level {
                let cap = self.layer_cap(layer);
                let source = node.layer(layer).read();
                let mut kept: Vec<u32> = Vec::with_capacity(source.len());
                for &neighbor in source.iter() {
                    let Some(mapped) = new_of_old
                        .get(neighbor as usize)
                        .copied()
                        .flatten()
                    else {
                        if layer == 0 {
                            lost_ground_edge = true;
                        }
                        continue;
                    };
                    // Two old neighbours can collapse onto one new id only if
                    // the caller produced a non-injective map; the guard above
                    // already rejects that, so this is pure belt-and-braces.
                    if kept.contains(&mapped) {
                        continue;
                    }
                    if kept.len() == cap {
                        if layer == 0 {
                            lost_ground_edge = true;
                        }
                        continue;
                    }
                    kept.push(mapped);
                }
                drop(source);
                *fresh.layer(layer).write() = kept;
            }
            if lost_ground_edge {
                damaged.push((old as u32, new));
            }
            remapped[new as usize] = Some(fresh);
        }

        {
            let mut guard = index.nodes.write();
            *guard = remapped;
        }

        // Entry point: follow the old one through the mapping; if it was
        // reclaimed, promote the highest surviving level (lowest id on ties),
        // matching the rule heal uses when it re-establishes an entry.
        let mapped_entry = self.entry.read().and_then(|entry| {
            new_of_old
                .get(entry.slot as usize)
                .copied()
                .flatten()
                .map(|slot| (slot, entry.level))
        });
        let entry = mapped_entry.or_else(|| {
            index
                .nodes
                .read()
                .iter()
                .enumerate()
                .filter_map(|(slot, node)| {
                    node.as_ref().map(|node| (slot as u32, node.level))
                })
                .max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)))
        });
        let Some((entry_slot, entry_level)) = entry else {
            return Ok(None);
        };
        *index.entry.write() = Some(EntryPoint {
            slot: entry_slot,
            level: entry_level,
        });

        // Ground-layer repair for nodes that lost edges. Candidates come from
        // two sources, both still expressed in the old slot space: the
        // surviving neighbours and the neighbourhoods of the reclaimed ones
        // (two hops through the deleted points). Upper layers are left alone —
        // they are traversal shortcuts only, and a lost shortcut costs no
        // reachability.
        let mut orphaned: Vec<u32> = Vec::with_capacity(damaged.len());
        let cap = self.layer_cap(0);
        let mut healed_edges = 0u64;
        for (old, new) in damaged {
            let Some(node) = nodes.get(old as usize).and_then(|node| node.as_ref()) else {
                continue;
            };
            let source: Vec<u32> = node.layer(0).read().clone();
            let mut pool: Vec<Cand> = Vec::with_capacity(cap * 2);
            let mut seen: Vec<u32> = Vec::with_capacity(cap * 2);
            for &neighbor in &source {
                match new_of_old.get(neighbor as usize).copied().flatten() {
                    Some(_) => {
                        if seen.contains(&neighbor) {
                            continue;
                        }
                        seen.push(neighbor);
                        if let Some(dist) =
                            access.distance_between(old as u64, neighbor as u64, self.metric)
                        {
                            pool.push(Cand {
                                dist,
                                slot: neighbor,
                            });
                        }
                    }
                    None => {
                        let Some(gone) = nodes.get(neighbor as usize).and_then(|n| n.as_ref())
                        else {
                            continue;
                        };
                        for &two_hop in gone.layer(0).read().iter() {
                            if two_hop as u32 == old {
                                continue;
                            }
                            if new_of_old.get(two_hop as usize).copied().flatten().is_none() {
                                continue;
                            }
                            if seen.contains(&two_hop) {
                                continue;
                            }
                            seen.push(two_hop);
                            if let Some(dist) =
                                access.distance_between(old as u64, two_hop as u64, self.metric)
                            {
                                pool.push(Cand {
                                    dist,
                                    slot: two_hop,
                                });
                            }
                        }
                    }
                }
            }
            if pool.is_empty() {
                continue;
            }
            let mut selected: Vec<Cand> = Vec::with_capacity(cap);
            self.select_neighbors_into(&pool, cap, access, 0, &mut selected);
            let replacement: Vec<u32> = selected
                .iter()
                .filter_map(|cand| new_of_old.get(cand.slot as usize).copied().flatten())
                .collect();
            if replacement.is_empty() {
                continue;
            }
            healed_edges += replacement.len() as u64;
            orphaned.push(new);
            if let Some(target) = index.nodes.read().get(new as usize).and_then(|n| n.clone()) {
                *target.layer(0).write() = replacement;
            }
        }

        // Inbound lists are derived from forward adjacency by construction.
        index.rebuild_reverse();
        index
            .built_at_live_count
            .store(live as u64, std::sync::atomic::Ordering::Relaxed);
        index
            .healed_nodes
            .store(orphaned.len() as u64, std::sync::atomic::Ordering::Relaxed);
        index
            .healed_edges
            .store(healed_edges, std::sync::atomic::Ordering::Relaxed);
        Ok(Some(RemappedGraph {
            index,
            orphaned,
        }))
    }

    /// Configuration sufficient to construct an equivalent instance.
    fn config_snapshot(&self) -> HnswConfig {
        HnswConfig {
            m: self.m,
            ef_construct: self.ef_construct,
            ef_search: self.ef_search,
            iterative_max_rounds: Some(self.iterative_max_rounds),
            max_scan_tuples: self.max_scan_tuples,
            ..HnswConfig::default()
        }
    }
}
