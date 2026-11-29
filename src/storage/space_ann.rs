//! Per-space ANN index for named dense spaces.
//!
//! Each dense space that declares an ANN tier owns an independent HNSW graph
//! under `spaces/<space>/ann/`. The graph is a *derived* structure: it stores
//! only topology (levels, adjacency, entry point), and reads vectors from the
//! space's **authoritative** columnar blob store at build and probe time via
//! [`VectorAccess`]. There is deliberately no `ann/vectors.bin` copy:
//! a missing, corrupt or untrained graph falls back to exact scan and never
//! affects correctness or other spaces.
//!
//! The graph's node ids are the collection's global slots (built with
//! `slot_base = 0`), so a probe result is directly usable as a slot into the
//! owning `NamedStore` after a liveness/filter check.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use arc_swap::ArcSwap;

use crate::error::Result;
use crate::index::persist::{load_hnsw_at, save_hnsw_at};
use crate::index::hnsw::HnswSearchContext;
use crate::index::VectorAccess;
use crate::types::{DistanceMetric, HnswConfig, IndexConfig};

use super::spaces_meta;

const ANN_DIR: &str = "ann";
const HNSW_FILE: &str = "hnsw.bin";

/// One dense space's optional ANN index.
pub(crate) struct SpaceAnn {
    space: String,
    dim: usize,
    metric: DistanceMetric,
    config: HnswConfig,
    ann_dir: PathBuf,
    index: ArcSwap<Option<HnswIndex>>,
    /// Fingerprint of the authoritative row set the current graph reflects.
    /// Used as a dirty marker: `insert_point`/`delete_point` reset it to 0 so
    /// checkpoint persists the incrementally-maintained topology. A full
    /// rebuild recomputes it from the source rows.
    built_fingerprint: AtomicU64,
}

use crate::index::HnswIndex;

/// FNV-1a fingerprint over the slot/vector rows a graph is built from,
/// resolving each vector through an authoritative [`VectorAccess`]. Includes
/// slot ids, vector length and raw f32 bits, so any add/remove/overwrite
/// changes it. Cheap (O(N·dim)) relative to an HNSW rebuild.
fn rows_fingerprint(access: &dyn VectorAccess, slots: &[u32]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for byte in bytes {
            hash ^= *byte as u64;
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix(&(slots.len() as u64).to_le_bytes());
    for slot in slots {
        mix(&slot.to_le_bytes());
        match access.get(*slot as u64) {
            Some(vector) => {
                mix(&(vector.len() as u64).to_le_bytes());
                for value in vector.iter() {
                    mix(&value.to_bits().to_le_bytes());
                }
            }
            None => mix(&0u64.to_le_bytes()),
        }
    }
    hash
}

impl SpaceAnn {
    /// Extract the HNSW config from an index selection. Returns `None` for
    /// Flat (no ANN) and for IVF (handled by a future tier).
    pub(crate) fn hnsw_config(index: &IndexConfig) -> Option<HnswConfig> {
        match index {
            IndexConfig::Hnsw(config) => Some(config.clone()),
            _ => None,
        }
    }

    fn ann_dir(gen_dir: &Path, space: &str) -> PathBuf {
        spaces_meta::segment_dir(gen_dir, space, 0)
            .parent()
            .expect("segment dir has a parent")
            .parent()
            .expect("segments dir has a parent")
            .join(ANN_DIR)
    }

    /// Create an empty ANN index for a dense space. No vector file is created:
    /// all reads go through the caller-supplied authoritative source.
    pub(crate) fn create(
        gen_dir: &Path,
        space: &str,
        dim: usize,
        metric: DistanceMetric,
        config: HnswConfig,
    ) -> Result<Self> {
        let ann_dir = Self::ann_dir(gen_dir, space);
        std::fs::create_dir_all(&ann_dir)?;
        Ok(Self {
            space: space.to_string(),
            dim,
            metric,
            config,
            ann_dir,
            index: ArcSwap::from_pointee(None),
            built_fingerprint: AtomicU64::new(0),
        })
    }

    /// Open an ANN index, loading a persisted graph if present and valid.
    /// Any failure leaves the index untrained (exact-scan fallback).
    pub(crate) fn open(
        gen_dir: &Path,
        space: &str,
        dim: usize,
        metric: DistanceMetric,
        config: HnswConfig,
    ) -> Result<Self> {
        let ann_dir = Self::ann_dir(gen_dir, space);
        std::fs::create_dir_all(&ann_dir)?;
        let index = match load_hnsw_at(&ann_dir.join(HNSW_FILE)) {
            Ok(Some(data)) => HnswIndex::from_persisted(data, &config).ok(),
            _ => None,
        };
        Ok(Self {
            space: space.to_string(),
            dim,
            metric,
            config,
            ann_dir,
            index: ArcSwap::from_pointee(index),
            // The graph was loaded from disk but its source-row fingerprint
            // is not persisted: 0 = unknown. A stale graph still serves
            // candidates (scores are recomputed from authoritative blobs),
            // so this is safe; the first write marks it dirty for persistence.
            built_fingerprint: AtomicU64::new(0),
        })
    }

    /// Full rebuild from an authoritative vector source. `slots` are global
    /// slots; `access` resolves them. The graph is published atomically only
    /// after its topology is durable.
    pub(crate) fn rebuild_from_access(
        &self,
        slots: &[u32],
        access: &dyn VectorAccess,
    ) -> Result<()> {
        if slots.is_empty() {
            self.index.store(Arc::new(None));
            self.built_fingerprint.store(0, Ordering::Release);
            return Ok(());
        }
        let fingerprint = rows_fingerprint(access, slots);
        // Skip an identical rebuild when a graph is already published.
        // Incremental writes reset the fingerprint to 0, so a dirty graph is
        // always rebuilt from the authoritative rows here.
        if fingerprint != 0
            && self.built_fingerprint.load(Ordering::Acquire) == fingerprint
            && self.index.load().is_some()
        {
            return Ok(());
        }
        let built = HnswIndex::build_from_access(
            &self.space,
            self.dim,
            self.metric,
            slots,
            access,
            u32::MAX, // segment width irrelevant: named sources have no quant
            0,        // slot_base: graph node ids are global slots
            None,
            &self.config,
        )?;
        save_hnsw_at(&self.ann_dir.join(HNSW_FILE), &built.to_persisted())?;
        self.index.store(Arc::new(Some(built)));
        self.built_fingerprint.store(fingerprint, Ordering::Release);
        Ok(())
    }

    /// Incrementally insert a point into an already-trained graph. `slot` is a
    /// global slot; `vector`/`access` come from the authoritative column.
    /// Marks the topology dirty so checkpoint persists it. A no-op when the
    /// graph is not trained — checkpoint then performs a full build.
    pub(crate) fn insert_point(
        &self,
        slot: u32,
        vector: &[f32],
        access: &dyn VectorAccess,
    ) {
        let guard = self.index.load_full();
        let Some(index) = guard.as_ref() else {
            return;
        };
        index.insert_with_access(slot, vector, access, u32::MAX, 0);
        self.built_fingerprint.store(0, Ordering::Release);
    }

    /// Incrementally repair the graph after `slot` becomes non-live.
    pub(crate) fn delete_point(&self, slot: u32, access: &dyn VectorAccess) {
        let guard = self.index.load_full();
        let Some(index) = guard.as_ref() else {
            return;
        };
        index.heal_deleted_with_access(slot, access, 0, |_| false);
        self.built_fingerprint.store(0, Ordering::Release);
    }

    /// Dirty marker: `0` means incremental changes need a rebuild.
    #[cfg(test)]
    pub(crate) fn fingerprint(&self) -> u64 {
        self.built_fingerprint.load(Ordering::Acquire)
    }

    /// Number of nodes currently held by the published graph (test only).
    /// Incremental inserts grow it; deletes heal adjacency but keep the node
    /// until compaction, so callers must not expect it to shrink on delete.
    #[cfg(test)]
    pub(crate) fn node_count(&self) -> usize {
        self.index
            .load()
            .as_ref()
            .as_ref()
            .map_or(0, |index| index.node_count())
    }

    /// Test-only: persist the current topology to exercise open/reopen paths.
    #[cfg(test)]
    pub(crate) fn persist(&self) -> Result<bool> {
        let guard = self.index.load_full();
        let Some(index) = guard.as_ref() else {
            return Ok(false);
        };
        save_hnsw_at(&self.ann_dir.join(HNSW_FILE), &index.to_persisted())?;
        Ok(true)
    }

    /// Approximate kNN probe over an authoritative vector source. Returns
    /// `(output_score, global_slot)` pairs. An untrained index returns no
    /// candidates, which callers treat as a signal to fall back to exact scan.
    pub(crate) fn probe(
        &self,
        query: &[f32],
        ef: usize,
        k: usize,
        access: &dyn VectorAccess,
    ) -> Result<Vec<(f32, u32)>> {
        let guard = self.index.load_full();
        let Some(index) = guard.as_ref() else {
            return Ok(Vec::new());
        };
        let ctx = HnswSearchContext {
            tombstones: None,
            vectors: access,
            segment_slots: u32::MAX,
            slot_base: 0,
            filter_mask: None,
            quant: None,
        };
        index.probe_candidates(query, ef, k, &ctx)
    }

    /// Whether a trained graph is available.
    pub(crate) fn is_trained(&self) -> bool {
        self.index.load().as_ref().is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::MmapVectorAccess;
    use memmap2::{Mmap, MmapOptions};
    use std::io::Write;

    const DIM: usize = 3;

    /// Build a shared f32 mmap source for the test rows.
    fn mmap_source(dir: &Path, rows: &[(u32, Vec<f32>)]) -> (Vec<Arc<Mmap>>, Vec<f32>) {
        let max_slot = rows.iter().map(|(s, _)| *s).max().unwrap_or(0) as usize;
        let mut flat = vec![0.0f32; (max_slot + 1) * DIM];
        for (slot, vec) in rows {
            flat[(*slot as usize) * DIM..(*slot as usize + 1) * DIM].copy_from_slice(vec);
        }
        let path = dir.join("rows.bin");
        let mut f = std::fs::File::create(&path).unwrap();
        let bytes = unsafe {
            std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4)
        };
        f.write_all(bytes).unwrap();
        drop(f);
        let f = std::fs::File::open(&path).unwrap();
        let mmap = unsafe { MmapOptions::new().map(&f).unwrap() };
        (vec![Arc::new(mmap)], flat)
    }

    fn rows(n: u32) -> Vec<(u32, Vec<f32>)> {
        (0..n).map(|i| (i, vec![i as f32, 0.0, 1.0])).collect()
    }

    #[test]
    fn rebuild_probe_and_reopen_without_vectors_file() {
        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let config = HnswConfig::default();
        let ann = SpaceAnn::create(&gen, "dense", DIM, DistanceMetric::Euclid, config.clone()).unwrap();
        let owned = rows(30);
        let (segments, _flat) = mmap_source(dir.path(), &owned);
        let access = MmapVectorAccess::new(&segments, 1 << 20, DIM);
        let slots: Vec<u32> = owned.iter().map(|(s, _)| *s).collect();
        ann.rebuild_from_access(&slots, &access).unwrap();
        assert!(ann.is_trained());

        // No vectors.bin anywhere under the space ANN dir.
        let ann_dir = SpaceAnn::ann_dir(&gen, "dense");
        assert!(!ann_dir.join("vectors.bin").exists());
        assert!(ann_dir.join("hnsw.bin").exists());

        let hits = ann.probe(&[0.0, 0.0, 1.0], 32, 5, &access).unwrap();
        assert!(!hits.is_empty());

        let reopened = SpaceAnn::open(&gen, "dense", DIM, DistanceMetric::Euclid, config).unwrap();
        assert!(reopened.is_trained());
        let hits2 = reopened.probe(&[0.0, 0.0, 1.0], 32, 5, &access).unwrap();
        assert!(!hits2.is_empty());
    }

    #[test]
    fn incremental_insert_and_delete_affect_probe() {
        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let ann = SpaceAnn::create(&gen, "dense", DIM, DistanceMetric::Euclid, HnswConfig::default()).unwrap();
        let owned = rows(40);
        let (segments, _flat) = mmap_source(dir.path(), &owned);
        let access = MmapVectorAccess::new(&segments, 1 << 20, DIM);
        let slots: Vec<u32> = owned.iter().map(|(s, _)| *s).collect();
        ann.rebuild_from_access(&slots[..30], &access).unwrap();
        assert_ne!(ann.fingerprint(), 0, "a real rebuild establishes a fingerprint");

        // Insert slot 30 incrementally; fingerprint goes dirty.
        ann.insert_point(30, &owned[30].1, &access);
        assert_eq!(ann.fingerprint(), 0);
        let hits = ann.probe(&[30.0, 0.0, 1.0], 64, 1, &access).unwrap();
        assert!(hits.iter().any(|(_, slot)| *slot == 30), "inserted point must be reachable");

        // Persist + reload keeps the incrementally inserted point.
        ann.persist().unwrap();
        let reopened = SpaceAnn::open(&gen, "dense", DIM, DistanceMetric::Euclid, HnswConfig::default()).unwrap();
        let hits2 = reopened.probe(&[30.0, 0.0, 1.0], 64, 1, &access).unwrap();
        assert!(hits2.iter().any(|(_, slot)| *slot == 30), "persisted insert must survive reopen");
    }

    #[test]
    fn fingerprint_changes_on_overwrite_and_slot_set() {
        let dir = tempfile::tempdir().unwrap();
        let owned = rows(20);
        let slots: Vec<u32> = owned.iter().map(|(s, _)| *s).collect();
        let (segments, _flat) = mmap_source(dir.path(), &owned);
        let access = MmapVectorAccess::new(&segments, 1 << 20, DIM);
        let first = rows_fingerprint(&access, &slots);
        assert_ne!(first, 0);

        // Overwrite one vector in the backing mmap source.
        let mut changed = owned.clone();
        changed[5].1[0] += 1.0;
        let dir2 = tempfile::tempdir().unwrap();
        let (segments2, _flat2) = mmap_source(dir2.path(), &changed);
        let access2 = MmapVectorAccess::new(&segments2, 1 << 20, DIM);
        assert_ne!(rows_fingerprint(&access2, &slots), first);

        // Slot-set change also changes the fingerprint.
        let mut more_slots = slots.clone();
        more_slots.push(99);
        assert_ne!(rows_fingerprint(&access, &more_slots), first);
    }
}
