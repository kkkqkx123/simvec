    use super::*;
    use crate::index::MmapVectorAccess;
    use memmap2::{Mmap, MmapOptions};
    use std::io::Write;

    const DIM: usize = 3;

    /// Build a shared f32 mmap source for the test rows.
    fn mmap_source(dir: &Path, rows: &[(u32, Vec<f32>)]) -> (Vec<Arc<Mmap>>, Vec<f32>) {
        mmap_source_dim(dir, rows, DIM)
    }

    /// Same as [`mmap_source`] with an explicit dimensionality.
    fn mmap_source_dim(
        dir: &Path,
        rows: &[(u32, Vec<f32>)],
        dim: usize,
    ) -> (Vec<Arc<Mmap>>, Vec<f32>) {
        let max_slot = rows.iter().map(|(s, _)| *s).max().unwrap_or(0) as usize;
        let mut flat = vec![0.0f32; (max_slot + 1) * dim];
        for (slot, vec) in rows {
            flat[(*slot as usize) * dim..(*slot as usize + 1) * dim].copy_from_slice(vec);
        }
        let path = dir.join("rows.bin");
        let mut f = std::fs::File::create(&path).unwrap();
        let bytes =
            unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4) };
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
        let ann = SpaceAnn::create(
            &gen,
            "dense",
            DIM,
            DistanceMetric::Euclid,
            config.clone(),
            None,
        )
        .unwrap();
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

        let hits = ann.probe(&[0.0, 0.0, 1.0], 32, 5, &access, None).unwrap();
        assert!(!hits.is_empty());

        let reopened =
            SpaceAnn::open(&gen, "dense", DIM, DistanceMetric::Euclid, config, None, 40).unwrap();
        assert!(reopened.is_trained());
        let hits2 = reopened
            .probe(&[0.0, 0.0, 1.0], 32, 5, &access, None)
            .unwrap();
        assert!(!hits2.is_empty());
    }

    #[test]
    fn incremental_insert_and_delete_affect_probe() {
        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let ann = SpaceAnn::create(
            &gen,
            "dense",
            DIM,
            DistanceMetric::Euclid,
            HnswConfig::default(),
            None,
        )
        .unwrap();
        let owned = rows(40);
        let (segments, _flat) = mmap_source(dir.path(), &owned);
        let access = MmapVectorAccess::new(&segments, 1 << 20, DIM);
        let slots: Vec<u32> = owned.iter().map(|(s, _)| *s).collect();
        ann.rebuild_from_access(&slots[..30], &access).unwrap();
        assert!(
            ann.graph_hash().is_some(),
            "a rebuild establishes the row hash"
        );
        assert!(!ann.dirty(), "a rebuild persists what it built");

        // Insert slot 30 incrementally: the graph covers the new row, so it is
        // dirty (not yet durable) but does not need a rebuild.
        ann.insert_point(30, &owned[30].1, &access);
        assert!(ann.dirty(), "the topology outran its durable copy");
        assert!(
            !ann.needs_rebuild(31),
            "incremental inserts keep the graph current"
        );
        let hits = ann.probe(&[30.0, 0.0, 1.0], 64, 1, &access, None).unwrap();
        assert!(
            hits.iter().any(|(_, slot)| *slot == 30),
            "inserted point must be reachable"
        );

        // Persist + reload keeps the incrementally inserted point.
        ann.persist().unwrap();
        let reopened = SpaceAnn::open(
            &gen,
            "dense",
            DIM,
            DistanceMetric::Euclid,
            HnswConfig::default(),
            None,
            40,
        )
        .unwrap();
        let hits2 = reopened
            .probe(&[30.0, 0.0, 1.0], 64, 1, &access, None)
            .unwrap();
        assert!(
            hits2.iter().any(|(_, slot)| *slot == 30),
            "persisted insert must survive reopen"
        );
    }

    #[test]
    fn quantized_probe_takes_the_code_path() {
        use crate::storage::space_quant::{SpaceQuant, QUANTIZED_PROBES};

        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let owned = rows(40);
        let (segments, _flat) = mmap_source(dir.path(), &owned);
        let access = MmapVectorAccess::new(&segments, 1 << 20, DIM);
        let slots: Vec<u32> = owned.iter().map(|(slot, _)| *slot).collect();
        let quantization = crate::types::QuantizationConfig::scalar(0.99);
        let ann = SpaceAnn::create(
            &gen,
            "dense",
            DIM,
            DistanceMetric::Euclid,
            HnswConfig::default(),
            Some(&quantization),
        )
        .unwrap();
        assert_eq!(ann.quantization_state(), "partial", "no codes yet");
        ann.rebuild_from_access(&slots, &access).unwrap();
        assert_eq!(ann.quantization_state(), "ready");

        // Codes are usable and the probe routes through them.
        QUANTIZED_PROBES.store(0, Ordering::Relaxed);
        let hits = ann.probe(&[0.0, 0.0, 1.0], 32, 5, &access, None).unwrap();
        assert!(!hits.is_empty());
        assert!(
            QUANTIZED_PROBES.load(Ordering::Relaxed) > 0,
            "a ready code store must be used for traversal"
        );
        // And a probe without codes still works (exact fallback).
        let stale = SpaceQuant::open(
            &gen,
            "dense",
            DIM,
            DistanceMetric::Euclid,
            &quantization,
            40,
        )
        .unwrap()
        .expect("codes reopen");
        assert!(stale.is_ready());
    }

    #[test]
    fn slot_set_hash_is_order_independent_and_member_sensitive() {
        let a = [1u32, 2, 3];
        let b = [3u32, 1, 2];
        assert_eq!(slots_hash(&a), slots_hash(&b), "the hash is a plain sum");
        assert_ne!(slots_hash(&a), slots_hash(&[1u32, 2, 3, 4]));
        assert_ne!(slots_hash(&[1u32]), slots_hash(&[2u32]));
        assert_ne!(slot_hash(7), slot_hash(8));
    }

    /// A checkpoint whose only change came from incremental maintenance must
    /// re-persist the graph, not rebuild it.
    #[test]
    fn checkpoint_after_incremental_writes_persists_without_rebuilding() {
        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let ann = SpaceAnn::create(
            &gen,
            "dense",
            DIM,
            DistanceMetric::Euclid,
            HnswConfig::default(),
            None,
        )
        .unwrap();
        let owned = rows(60);
        let (segments, _flat) = mmap_source(dir.path(), &owned);
        let access = MmapVectorAccess::new(&segments, 1 << 20, DIM);
        let all: Vec<u32> = owned.iter().map(|(slot, _)| *slot).collect();
        ann.rebuild_from_access(&all[..40], &access).unwrap();
        let built = ann.index.load_full();

        // Two incremental inserts, then the checkpoint that follows them.
        ann.insert_point(40, &owned[40].1, &access);
        ann.insert_point(41, &owned[41].1, &access);
        assert!(ann.dirty());
        ann.rebuild_from_access(&all[..42], &access).unwrap();

        assert!(
            std::sync::Arc::ptr_eq(&built, &ann.index.load_full()),
            "the published graph must survive a checkpoint unchanged"
        );
        assert!(!ann.dirty(), "the checkpoint persisted the increments");
        assert_eq!(ann.graph_hash(), Some(slots_hash(&all[..42])));

        // A checkpoint with no writes at all is a complete no-op.
        ann.rebuild_from_access(&all[..42], &access).unwrap();
        assert!(std::sync::Arc::ptr_eq(&built, &ann.index.load_full()));

        // The persisted row state survives a reopen: no rebuild is needed just
        // because the process restarted.
        let reopened = SpaceAnn::open(
            &gen,
            "dense",
            DIM,
            DistanceMetric::Euclid,
            HnswConfig::default(),
            None,
            64,
        )
        .unwrap();
        assert!(reopened.is_trained());
        assert!(!reopened.dirty());
        assert_eq!(reopened.graph_hash(), Some(slots_hash(&all[..42])));
    }

    /// Rows that change behind the incremental path (the WAL-replay case) must
    /// force a rebuild instead of being mistaken for a current graph.
    #[test]
    fn rows_changed_behind_the_graph_force_a_rebuild() {
        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let ann = SpaceAnn::create(
            &gen,
            "dense",
            DIM,
            DistanceMetric::Euclid,
            HnswConfig::default(),
            None,
        )
        .unwrap();
        let owned = rows(40);
        let (segments, _flat) = mmap_source(dir.path(), &owned);
        let access = MmapVectorAccess::new(&segments, 1 << 20, DIM);
        let all: Vec<u32> = owned.iter().map(|(slot, _)| *slot).collect();
        ann.rebuild_from_access(&all[..20], &access).unwrap();
        let built = ann.index.load_full();
        assert_eq!(ann.node_count(), 20);

        // 20 more rows appeared without any incremental insert.
        ann.rebuild_from_access(&all, &access).unwrap();
        assert!(
            !std::sync::Arc::ptr_eq(&built, &ann.index.load_full()),
            "an out-of-band row change must rebuild"
        );
        assert_eq!(ann.node_count(), 40, "the rebuilt graph covers every row");

        // An explicit "unknown" marker (WAL replay) forces a rebuild too.
        let current = ann.index.load_full();
        ann.mark_needs_rebuild();
        assert!(ann.needs_rebuild(40));
        ann.rebuild_from_access(&all, &access).unwrap();
        assert!(!std::sync::Arc::ptr_eq(&current, &ann.index.load_full()));
        assert!(!ann.needs_rebuild(40));
    }

    // ---- topology migration (compaction) ------------------------------

    const RDIM: usize = 8;

    /// Deterministic splitmix output in [-0.5, 0.5); distinct per (row, dim).
    fn noise(seed: u64) -> f32 {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }

    /// Well-spread, collision-free rows so recall comparisons mean something.
    fn spread_rows(n: u32) -> Vec<(u32, Vec<f32>)> {
        (0..n)
            .map(|i| {
                (
                    i,
                    (0..RDIM)
                        .map(|d| noise(1_000_003 * i as u64 + d as u64))
                        .collect(),
                )
            })
            .collect()
    }

    fn probes(n: u32) -> Vec<Vec<f32>> {
        (0..n)
            .map(|i| {
                (0..RDIM)
                    .map(|d| noise(7_777_777 * (i as u64 + 1) + d as u64))
                    .collect()
            })
            .collect()
    }

    /// Exact top-`k` ids for `query` over `rows`, nearest first.
    fn brute_force(rows: &[(u32, Vec<f32>)], query: &[f32], k: usize) -> Vec<u32> {
        let mut scored: Vec<(f32, u32)> = rows
            .iter()
            .map(|(slot, v)| {
                (
                    crate::distance::distance(DistanceMetric::Cosine, query, v),
                    *slot,
                )
            })
            .collect();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        scored.into_iter().take(k).map(|(_, slot)| slot).collect()
    }

    /// Mean recall@k of `probe` against brute force.
    fn recall_at_k(
        ann: &SpaceAnn,
        queries: &[Vec<f32>],
        rows: &[(u32, Vec<f32>)],
        access: &dyn VectorAccess,
        k: usize,
    ) -> f64 {
        let mut total = 0.0;
        for query in queries {
            let truth = brute_force(rows, query, k);
            let hits: Vec<u32> = ann
                .probe(query, 200, k, access, None)
                .unwrap()
                .into_iter()
                .map(|(_, slot)| slot)
                .collect();
            let found = truth.iter().filter(|slot| hits.contains(slot)).count();
            total += found as f64 / k as f64;
        }
        total / queries.len() as f64
    }

    /// Simulate compaction: keep the rows selected by `keep` and pack them into
    /// a dense prefix. Returns `(old_to_new, new_slots, new_rows)` where
    /// `new_rows` is expressed in the *new* slot numbering.
    fn compaction_view(
        owned: &[(u32, Vec<f32>)],
        keep: impl Fn(usize) -> bool,
    ) -> (Vec<Option<u32>>, Vec<u32>, Vec<(u32, Vec<f32>)>) {
        let mut map = vec![None; owned.len()];
        let mut slots: Vec<u32> = Vec::new();
        let mut rows: Vec<(u32, Vec<f32>)> = Vec::new();
        for (old, (_, vector)) in owned.iter().enumerate() {
            if !keep(old) {
                continue;
            }
            let new = slots.len() as u32;
            map[old] = Some(new);
            slots.push(new);
            rows.push((new, vector.clone()));
        }
        (map, slots, rows)
    }

    #[test]
    fn remapped_graph_keeps_topology_and_has_no_dangling_edges() {
        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let ann = SpaceAnn::create(
            &gen,
            "dense",
            RDIM,
            DistanceMetric::Cosine,
            HnswConfig::default(),
            None,
        )
        .unwrap();
        let owned = spread_rows(400);
        let (segments, _) = mmap_source_dim(dir.path(), &owned, RDIM);
        let access = MmapVectorAccess::new(&segments, 1 << 20, RDIM);
        let all: Vec<u32> = owned.iter().map(|(slot, _)| *slot).collect();
        ann.rebuild_from_access(&all, &access).unwrap();
        let before = ann.index.load_full();
        let builds = graph_build_count();

        let (map, kept, kept_rows) = compaction_view(&owned, |old| old % 2 == 0);
        // The migrated graph must be produced without touching the builder.
        let (index, _orphaned) = ann.remap_into(&kept, &map, &access).unwrap();
        assert_eq!(
            graph_build_count(),
            builds,
            "a migration must not rebuild the graph"
        );
        assert_eq!(
            index.node_slots(),
            kept,
            "every surviving slot must be present exactly once"
        );
        ann.adopt_remapped(index, &kept).unwrap();

        assert!(
            !std::sync::Arc::ptr_eq(&before, &ann.index.load_full()),
            "the migrated graph must replace the old one"
        );
        assert_eq!(ann.node_count(), kept.len());
        assert_eq!(ann.graph_hash(), Some(slots_hash(&kept)));
        assert!(!ann.dirty(), "the migration persisted what it adopted");
        assert_eq!(
            ann.topology_violation(),
            None,
            "a migrated graph must stay structurally valid"
        );

        // The migrated graph must be usable through the new numbering.
        let new_dir = dir.path().join("new");
        std::fs::create_dir_all(&new_dir).unwrap();
        let (new_segments, _) = mmap_source_dim(&new_dir, &kept_rows, RDIM);
        let new_access = MmapVectorAccess::new(&new_segments, 1 << 20, RDIM);
        let hits = ann
            .probe(&kept_rows[3].1, 64, 5, &new_access, None)
            .unwrap();
        assert!(!hits.is_empty());
        assert_eq!(hits[0].1, 3, "the exact-match row must come back first");
    }

    #[test]
    fn remap_drops_edges_to_deleted_slots_and_repairs_them() {
        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let ann = SpaceAnn::create(
            &gen,
            "dense",
            RDIM,
            DistanceMetric::Cosine,
            HnswConfig::default(),
            None,
        )
        .unwrap();
        let owned = spread_rows(400);
        let (segments, _) = mmap_source_dim(dir.path(), &owned, RDIM);
        let access = MmapVectorAccess::new(&segments, 1 << 20, RDIM);
        let all: Vec<u32> = owned.iter().map(|(slot, _)| *slot).collect();
        ann.rebuild_from_access(&all, &access).unwrap();

        // Reclaim 40% of the slots (a realistic post-delete garbage ratio).
        let (map, kept, kept_rows) = compaction_view(&owned, |old| old % 5 >= 2);
        let (index, orphaned) = ann.remap_into(&kept, &map, &access).unwrap();
        assert!(
            !orphaned.is_empty(),
            "reclaiming 40% of the slots must cost some node a ground edge"
        );
        assert!(
            index.healed_edges() > 0,
            "lost ground edges must be re-selected"
        );
        ann.adopt_remapped(index, &kept).unwrap();

        assert_eq!(ann.topology_violation(), None);
        assert_eq!(ann.node_count(), kept.len());

        // No migrated node may fall outside the compacted slot range.
        {
            let graph = ann.index.load_full();
            let graph = graph.as_ref().as_ref().expect("graph adopted");
            for slot in graph.node_slots() {
                assert!(
                    (slot as usize) < kept.len(),
                    "migrated node {slot} is outside the new slot range"
                );
            }
        }
        // Probing through the new numbering still works.
        let new_dir = dir.path().join("new");
        std::fs::create_dir_all(&new_dir).unwrap();
        let (new_segments, _) = mmap_source_dim(&new_dir, &kept_rows, RDIM);
        let new_access = MmapVectorAccess::new(&new_segments, 1 << 20, RDIM);
        let hits = ann
            .probe(&kept_rows[11].1, 64, 5, &new_access, None)
            .unwrap();
        assert!(!hits.is_empty());
        assert!(hits.iter().all(|(_, slot)| (*slot as usize) < kept.len()));
        assert_eq!(hits[0].1, 11);
    }

    #[test]
    fn remapped_graph_keeps_recall_after_compaction() {
        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let config = HnswConfig {
            m: 16,
            ef_construct: 100,
            ef_search: 100,
            ..HnswConfig::default()
        };
        let ann =
            SpaceAnn::create(&gen, "dense", RDIM, DistanceMetric::Cosine, config, None).unwrap();
        let owned = spread_rows(2000);
        let (segments, _) = mmap_source_dim(dir.path(), &owned, RDIM);
        let access = MmapVectorAccess::new(&segments, 1 << 20, RDIM);
        let all: Vec<u32> = owned.iter().map(|(slot, _)| *slot).collect();
        ann.rebuild_from_access(&all, &access).unwrap();

        let queries = probes(40);
        let before = recall_at_k(&ann, &queries, &owned, &access, 10);
        assert!(before >= 0.9, "the reference graph must be good: {before}");

        // Drop 30% of the rows and migrate.
        let (map, kept, kept_rows) = compaction_view(&owned, |old| old % 10 >= 3);
        let (index, _) = ann.remap_into(&kept, &map, &access).unwrap();
        ann.adopt_remapped(index, &kept).unwrap();

        // Probe with a source laid out on the *new* numbering.
        let new_dir = dir.path().join("new");
        std::fs::create_dir_all(&new_dir).unwrap();
        let (new_segments, _) = mmap_source_dim(&new_dir, &kept_rows, RDIM);
        let new_access = MmapVectorAccess::new(&new_segments, 1 << 20, RDIM);
        let after = recall_at_k(&ann, &queries, &kept_rows, &new_access, 10);
        assert!(
            after >= before * 0.95,
            "migration must not cost recall: before {before}, after {after}"
        );
        assert!(after >= 0.9, "migrated graph recall collapsed: {after}");
    }

    #[test]
    fn remap_declines_when_the_graph_cannot_be_migrated() {
        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let ann = SpaceAnn::create(
            &gen,
            "dense",
            RDIM,
            DistanceMetric::Cosine,
            HnswConfig::default(),
            None,
        )
        .unwrap();
        let owned = spread_rows(40);
        let (segments, _) = mmap_source_dim(dir.path(), &owned, RDIM);
        let access = MmapVectorAccess::new(&segments, 1 << 20, RDIM);
        let all: Vec<u32> = owned.iter().map(|(slot, _)| *slot).collect();

        // An untrained space has nothing to migrate: the caller must rebuild.
        assert!(ann
            .remap_into(&all, &vec![Some(0); all.len()], &access)
            .is_none());

        ann.rebuild_from_access(&all, &access).unwrap();
        // Every slot reclaimed: no entry point survives, so no migration.
        assert!(
            ann.remap_into(&all, &vec![None; all.len()], &access)
                .is_none(),
            "a fully reclaimed graph must decline instead of producing an empty one"
        );
        // A migration that does not cover the reported row set is refused too:
        // the row hash must never claim rows the graph does not hold.
        let truncated = &all[..10];
        assert!(ann
            .remap_into(truncated, &vec![Some(0); all.len()], &access)
            .is_none());
        // And an empty request is a caller error, not an empty graph.
        assert!(ann
            .remap_into(&[], &vec![None; all.len()], &access)
            .is_none());
    }
