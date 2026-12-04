use super::codec::{WeightParams, BODY_READS};
use super::persist::bucket_path;
use super::*;

    fn open(dir: &Path, lsn: Option<u64>) -> Postings {
        Postings::open(dir, lsn).unwrap()
    }

    fn collect(postings: &Postings, term: u32) -> Vec<(u32, f32)> {
        let mut out = Vec::new();
        postings.visit(term, |slot, weight| out.push((slot, weight)));
        out
    }

    #[test]
    fn pending_postings_are_visible_before_a_flush() {
        let dir = tempfile::tempdir().unwrap();
        let postings = open(dir.path(), None);
        postings.index(0, &[5, 9], &[0.5, 1.5]).unwrap();
        assert_eq!(postings.document_frequency(5), 1);
        assert_eq!(postings.max_document_frequency(&[5, 9, 11]), 1);
        assert_eq!(collect(&postings, 5), vec![(0, 0.5)]);
        assert_eq!(collect(&postings, 9), vec![(0, 1.5)]);
        assert!(collect(&postings, 11).is_empty());
    }

    #[test]
    fn a_checkpointed_index_reopens_without_rebuilding() {
        let dir = tempfile::tempdir().unwrap();
        {
            let postings = open(dir.path(), None);
            postings.index(3, &[1, 2], &[0.25, 0.75]).unwrap();
            postings.index(4, &[2], &[1.0]).unwrap();
            postings.flush(Some(7)).unwrap();
        }
        let reopened = open(dir.path(), Some(7));
        assert_eq!(reopened.term_count(), 2);
        assert_eq!(collect(&reopened, 2), vec![(3, 0.75), (4, 1.0)]);
        assert_eq!(reopened.document_frequency(1), 1);
        assert_eq!(reopened.document_frequency(2), 2);
    }

    #[test]
    fn a_stale_manifest_discards_the_postings() {
        let dir = tempfile::tempdir().unwrap();
        {
            let postings = open(dir.path(), None);
            postings.index(3, &[1], &[0.25]).unwrap();
            postings.flush(Some(7)).unwrap();
        }
        let reopened = open(dir.path(), Some(6));
        assert_eq!(reopened.term_count(), 0);
        assert_eq!(reopened.document_frequency(1), 0);
        assert!(collect(&reopened, 1).is_empty());
        assert_eq!(
            std::fs::read_dir(dir.path()).unwrap().count(),
            1,
            "only the manifest may survive a discard"
        );
    }

    #[test]
    fn a_soft_flush_keeps_the_last_checkpoint_as_the_durable_point() {
        let dir = tempfile::tempdir().unwrap();
        {
            let postings = open(dir.path(), None);
            postings.index(1, &[1], &[1.0]).unwrap();
            postings.flush(Some(4)).unwrap();
            postings.index(2, &[1], &[2.0]).unwrap();
            postings.flush(None).unwrap();
            assert_eq!(postings.document_frequency(1), 1);
        }
        let reopened = open(dir.path(), Some(4));
        assert_eq!(
            collect(&reopened, 1),
            vec![(1, 1.0)],
            "postings appended after the checkpoint are not durable"
        );
    }

    #[test]
    fn terms_are_spread_over_buckets() {
        let dir = tempfile::tempdir().unwrap();
        let postings = open(dir.path(), None);
        let terms = [0u32, 1, (1 << BUCKET_SHIFT) - 1, 1 << BUCKET_SHIFT, 1 << 30];
        for (i, term) in terms.iter().enumerate() {
            postings
                .index(i as u32, std::slice::from_ref(term), &[1.0])
                .unwrap();
        }
        postings.flush(Some(1)).unwrap();
        // All test slots (0..5) live in segment 0; the three distinct terms
        // map to three distinct buckets inside that segment directory.
        let seg_dir = dir.path().join(segment_dir_name(0));
        let files = std::fs::read_dir(&seg_dir)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_name().to_str().unwrap_or("").ends_with(".bin"))
            .count();
        assert_eq!(files, 3);
        for (i, term) in terms.iter().enumerate() {
            assert_eq!(collect(&postings, *term), vec![(i as u32, 1.0)]);
        }
    }

    #[test]
    fn repeated_flushes_collapse_into_one_record_per_term() {
        let dir = tempfile::tempdir().unwrap();
        let postings = open(dir.path(), None);
        const FLUSHES: u32 = 12;
        for round in 0..FLUSHES {
            postings.index(round, &[7], &[1.0]).unwrap();
            postings.flush(None).unwrap();
        }
        // A soft flush only appends: the term keeps one chain per flush, and
        // nothing is rewritten while a writer may be waiting.
        {
            let segments = postings.segments.lock();
            let state = segments.get(&0).expect("segment 0").state.lock();
            let chains = state.dict.get(&bucket_of(7)).unwrap().get(&7).unwrap();
            assert_eq!(chains.len(), FLUSHES as usize, "soft flushes append only");
        }
        postings.flush(Some(1)).unwrap();
        {
            let segments = postings.segments.lock();
            let state = segments.get(&0).expect("segment 0").state.lock();
            let chains = state.dict.get(&bucket_of(7)).unwrap().get(&7).unwrap();
            assert_eq!(chains.len(), 1, "checkpoint merges the chains: {chains:?}");
        }
        let weights: Vec<u32> = collect(&postings, 7).into_iter().map(|(s, _)| s).collect();
        assert_eq!(weights.len(), FLUSHES as usize);
        assert_eq!(weights, (0..FLUSHES).collect::<Vec<_>>());
    }

    #[test]
    fn live_predicate_excludes_tombstoned_slots_from_document_frequency() {
        let dir = tempfile::tempdir().unwrap();
        let postings = open(dir.path(), None);
        for slot in 0..5u32 {
            postings.index(slot, &[7], &[1.0]).unwrap();
        }
        // Three of the five slots are tombstoned.
        postings.flush_checkpoint(1, |slot| slot < 2).unwrap();
        assert_eq!(postings.document_frequency(7), 2);
        // A term whose postings are all dead reports zero, not a phantom df.
        postings.index(9, &[11], &[1.0]).unwrap();
        postings.flush_checkpoint(2, |slot| slot != 9).unwrap();
        assert_eq!(postings.document_frequency(11), 0);
    }

    #[test]
    fn document_frequencies_survive_a_checkpoint() {
        let dir = tempfile::tempdir().unwrap();
        {
            let postings = open(dir.path(), None);
            postings.index(1, &[7], &[1.0]).unwrap();
            postings.index(2, &[7, 8], &[1.0, 1.0]).unwrap();
            postings.flush(Some(4)).unwrap();
        }
        let reopened = open(dir.path(), Some(4));
        assert!(reopened.was_restored());
        assert_eq!(reopened.document_frequency(7), 2);
        assert_eq!(reopened.document_frequency(8), 1);
        assert_eq!(reopened.max_document_frequency(&[7, 8]), 2);
    }

    #[test]
    fn a_corrupt_manifest_makes_open_start_empty() {
        let dir = tempfile::tempdir().unwrap();
        {
            let postings = open(dir.path(), None);
            postings.index(1, &[1], &[1.0]).unwrap();
            postings.flush(Some(2)).unwrap();
        }
        let seg_dir = dir.path().join(segment_dir_name(0));
        let bucket = bucket_path(&seg_dir, bucket_of(1));
        let len = std::fs::metadata(&bucket).unwrap().len();
        std::fs::write(&bucket, vec![0u8; len as usize - 4]).unwrap();
        let reopened = open(dir.path(), Some(2));
        assert_eq!(reopened.term_count(), 0, "a short bucket forces a rebuild");
        assert!(collect(&reopened, 1).is_empty());
    }

    #[test]
    fn f16_weights_roundtrip_within_tolerance() {
        let dir = tempfile::tempdir().unwrap();
        {
            let postings =
                Postings::open_with_datatype(dir.path(), None, VectorDataType::F16).unwrap();
            postings.index(0, &[1, 2], &[0.25, 1.75]).unwrap();
            postings.flush(Some(3)).unwrap();
        }
        let reopened =
            Postings::open_with_datatype(dir.path(), Some(3), VectorDataType::F16).unwrap();
        let got = collect(&reopened, 1);
        assert_eq!(got.len(), 1);
        assert!((got[0].1 - 0.25).abs() < 1e-3, "f16 weight: {:?}", got[0]);
    }

    #[test]
    fn update_slot_diffs_only_changed_terms() {
        let dir = tempfile::tempdir().unwrap();
        let postings = open(dir.path(), None);
        // Slot 7 initially carries terms 1 and 2; slot 8 carries term 3.
        postings.index(7, &[1, 2], &[1.0, 2.0]).unwrap();
        postings.index(8, &[3], &[3.0]).unwrap();

        // Replace slot 7's postings: term 1 dropped, term 2 changed, term 4 new.
        postings
            .update_slot(7, &[1, 2], &[2, 4], &[2.5, 4.0])
            .unwrap();

        let t1 = collect(&postings, 1);
        let t2 = collect(&postings, 2);
        let t3 = collect(&postings, 3);
        let t4 = collect(&postings, 4);
        assert!(
            t1.iter().all(|(s, _)| *s != 7),
            "term 1 no longer has slot 7"
        );
        assert_eq!(t2, vec![(7, 2.5)], "term 2 updated in place");
        assert_eq!(t3, vec![(8, 3.0)], "untouched slot/term survives");
        assert_eq!(t4, vec![(7, 4.0)], "new term indexed");
    }

    #[test]
    fn update_slot_replay_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let postings = open(dir.path(), None);
        // Replaying the same new value twice must not duplicate a posting.
        postings.update_slot(5, &[], &[9], &[1.0]).unwrap();
        postings.update_slot(5, &[], &[9], &[1.0]).unwrap();
        assert_eq!(collect(&postings, 9), vec![(5, 1.0)]);
    }

    #[test]
    fn uint8_sparse_weights_round_trip_within_one_byte() {
        // Integer weights in [0,255] are exact; fractional weights round to
        // the nearest byte (error <= 0.5), which is the documented bound.
        let dir = tempfile::tempdir().unwrap();
        {
            let postings =
                Postings::open_with_datatype(dir.path(), None, VectorDataType::Uint8).unwrap();
            postings.index(0, &[1, 2], &[12.0, 200.4]).unwrap();
            postings.flush(Some(3)).unwrap();
        }
        let reopened =
            Postings::open_with_datatype(dir.path(), Some(3), VectorDataType::Uint8).unwrap();
        let got = collect(&reopened, 1);
        assert_eq!(got.len(), 1);
        assert!((got[0].1 - 12.0).abs() < 1e-6, "exact byte: {:?}", got[0]);
        let got2 = collect(&reopened, 2);
        assert!(
            (got2[0].1 - 200.0).abs() <= 0.5,
            "rounded byte: {:?}",
            got2[0]
        );
    }

    #[test]
    fn uint8_sparse_affine_scale_preserves_small_weights() {
        // With scale=0.01 and zero_point=0, weights in [0,1] map to bytes
        // [0,100], so a TF-IDF-normalised weight of 0.731 survives to within
        // half a quantum (0.005) instead of collapsing to 0 or 1.
        let dir = tempfile::tempdir().unwrap();
        let params = WeightParams {
            scale: 0.01,
            zero_point: 0.0,
        };
        {
            let postings =
                Postings::open_with_params(dir.path(), None, VectorDataType::Uint8, params)
                    .unwrap();
            postings.index(0, &[1, 2], &[0.731, 0.005]).unwrap();
            postings.flush(Some(7)).unwrap();
        }
        let reopened =
            Postings::open_with_params(dir.path(), Some(7), VectorDataType::Uint8, params).unwrap();
        let got = collect(&reopened, 1);
        assert_eq!(got.len(), 1);
        assert!(
            (got[0].1 - 0.731).abs() <= params.scale / 2.0 + 1e-6,
            "affine weight within scale/2: {:?}",
            got[0]
        );
        let got2 = collect(&reopened, 2);
        assert!((got2[0].1 - 0.005).abs() <= params.scale / 2.0 + 1e-6);
    }

    #[test]
    fn uint8_sparse_requires_explicit_datatype() {
        // Without a uint8 declaration a fractional weight keeps f32 precision;
        // no space is silently quantised to a byte.
        let dir = tempfile::tempdir().unwrap();
        {
            let postings = open(dir.path(), None); // F32 default
            postings.index(0, &[1], &[0.123456]).unwrap();
            postings.flush(Some(3)).unwrap();
        }
        let reopened = open(dir.path(), Some(3));
        let got = collect(&reopened, 1);
        assert!((got[0].1 - 0.123456).abs() < 1e-6, "f32 kept: {:?}", got[0]);
    }

    #[test]
    fn delta_bitpacking_roundtrips_large_sorted_slots() {
        let dir = tempfile::tempdir().unwrap();
        let postings = open(dir.path(), None);
        // One term (42) with 300 postings at large, non-contiguous slots so
        // deltas span multiple bit widths and cross a block boundary.
        let slots: Vec<u32> = (0..300u32).map(|i| i * 7 + 1).collect();
        for (i, &slot) in slots.iter().enumerate() {
            postings.index(slot, &[42], &[slot as f32]).unwrap();
            let _ = i;
        }
        postings.flush(Some(1)).unwrap();
        let got = collect(&postings, 42);
        assert_eq!(got.len(), slots.len());
        let mut got_slots: Vec<u32> = got.iter().map(|(s, _)| *s).collect();
        got_slots.sort_unstable();
        assert_eq!(got_slots, slots);
        for (slot, weight) in &got {
            assert_eq!(*weight, *slot as f32);
        }
    }

    #[test]
    fn postings_span_segments_and_queries_merge_across_them() {
        let dir = tempfile::tempdir().unwrap();
        {
            let postings = open(dir.path(), None);
            // Two slots, one in each of two segments.
            let s0 = 1u32;
            let s1 = SEGMENT_SLOTS + 2;
            postings.index(s0, &[11], &[1.0]).unwrap();
            postings.index(s1, &[11, 12], &[2.0, 3.0]).unwrap();
            postings.flush(Some(9)).unwrap();
        }
        let reopened = open(dir.path(), Some(9));
        assert!(reopened.was_restored());
        let mut got = collect(&reopened, 11);
        got.sort_unstable_by_key(|(slot, _)| *slot);
        assert_eq!(got, vec![(1, 1.0), (SEGMENT_SLOTS + 2, 2.0)]);
        assert_eq!(collect(&reopened, 12), vec![(SEGMENT_SLOTS + 2, 3.0)]);
        // df sums across segments: term 11 has one doc in each segment.
        assert_eq!(reopened.document_frequency(11), 2);
        assert_eq!(reopened.document_frequency(12), 1);
        assert_eq!(
            reopened.segments.lock().len(),
            2,
            "two physical segments must be persisted"
        );
    }

    #[test]
    fn cursor_exposes_reliable_max_next_weight_and_skip_to() {        let dir = tempfile::tempdir().unwrap();
        let postings = open(dir.path(), None);
        postings.index(0, &[1], &[1.0]).unwrap();
        postings.index(1, &[1], &[5.0]).unwrap();
        postings.index(2, &[1], &[3.0]).unwrap();
        let mut cursor = postings.cursor(1);
        assert_eq!(cursor.max_next_weight(), 5.0);
        cursor.skip_to(2);
        assert_eq!(cursor.next(), Some((2, 3.0)));
        assert_eq!(cursor.max_next_weight(), 0.0);
        assert!(cursor.is_empty());
    }

    #[test]
    fn cursor_streams_match_visit_across_blocks_chains_and_segments() {
        // Enough postings to span several 128-entry blocks, split into two
        // flushed chains (two records for the same term) plus a pending tail,
        // with one slot in the second physical segment.
        let dir = tempfile::tempdir().unwrap();
        let postings = open(dir.path(), None);
        for slot in (0..300u32).step_by(3) {
            let weight = 1.0 + (slot % 7) as f32 * 0.5;
            postings.index(slot, &[42], &[weight]).unwrap();
        }
        postings.flush(None).unwrap();
        for slot in (1..300u32).step_by(3) {
            let weight = 2.0 + (slot % 5) as f32 * 0.25;
            postings.index(slot, &[42], &[weight]).unwrap();
        }
        postings.flush(None).unwrap();
        // Pending tail (never flushed) and a second-segment slot.
        for slot in (2..60u32).step_by(3) {
            postings.index(slot, &[42], &[9.0]).unwrap();
        }
        postings.index(SEGMENT_SLOTS + 4, &[42], &[7.0]).unwrap();
        let mut expected = collect(&postings, 42);
        expected.sort_unstable_by_key(|(slot, _)| *slot);
        let mut cursor = postings.cursor(42);
        assert_eq!(cursor.len(), expected.len());
        // The bound must equal the old suffix-maximum bound at every step.
        let remaining = expected.clone();
        let mut drained = Vec::new();
        while let Some(item) = cursor.next() {
            drained.push(item);
            let pos = drained.len();
            let tail_max = remaining[pos..]
                .iter()
                .map(|(_, w)| *w)
                .fold(f32::NEG_INFINITY, f32::max)
                .max(0.0);
            assert_eq!(cursor.max_next_weight(), tail_max);
            assert_eq!(cursor.len(), remaining.len() - pos);
        }
        assert_eq!(drained, expected);
        assert!(cursor.is_empty());
    }

    #[test]
    fn cursor_skip_to_matches_linear_scan() {
        let dir = tempfile::tempdir().unwrap();
        let postings = open(dir.path(), None);
        for slot in (0..400u32).step_by(5) {
            postings.index(slot, &[7], &[slot as f32 * 0.01 + 1.0]).unwrap();
        }
        postings.flush(None).unwrap();
        for slot in (2..400u32).step_by(5) {
            postings.index(slot, &[7], &[slot as f32 * 0.01 + 2.0]).unwrap();
        }
        let mut expected = collect(&postings, 7);
        expected.sort_unstable_by_key(|(slot, _)| *slot);
        for probe in [0u32, 1, 7, 150, 301, 399, 400, 10_000] {
            let mut cursor = postings.cursor(7);
            cursor.skip_to(probe);
            let mut got = Vec::new();
            while let Some(item) = cursor.next() {
                got.push(item);
            }
            let want: Vec<(u32, f32)> = expected
                .iter()
                .copied()
                .filter(|(slot, _)| *slot >= probe)
                .collect();
            assert_eq!(got, want, "skip_to({probe}) diverged");
        }
        // Unknown term streams nothing.
        let mut cursor = postings.cursor(999);
        assert_eq!(cursor.next(), None);
        assert_eq!(cursor.max_next_weight(), 0.0);
        assert!(cursor.is_empty());
        assert_eq!(cursor.len(), 0);
    }

    fn mmap(dir: &Path, lsn: Option<u64>) -> Postings {
        Postings::open_with_index_type(
            dir,
            lsn,
            VectorDataType::F32,
            WeightParams::default(),
            SparseIndexType::Mmap,
        )
        .unwrap()
    }

    #[test]
    fn mmap_postings_match_ram_results() {
        let ram_dir = tempfile::tempdir().unwrap();
        let map_dir = tempfile::tempdir().unwrap();
        {
            let ram = open(ram_dir.path(), None);
            let map = mmap(map_dir.path(), None);
            for slot in 0..40u32 {
                let idx = vec![1u32, 2, 3];
                let vals = vec![slot as f32 * 0.1, 2.0, -1.0];
                ram.index(slot, &idx, &vals).unwrap();
                map.index(slot, &idx, &vals).unwrap();
            }
            ram.flush_checkpoint(5, |_| true).unwrap();
            map.flush_checkpoint(5, |_| true).unwrap();
        }
        let ram = open(ram_dir.path(), Some(5));
        let map = mmap(map_dir.path(), Some(5));
        for term in [1u32, 2, 3, 99] {
            let mut a = collect(&ram, term);
            let mut b = collect(&map, term);
            a.sort_unstable_by_key(|(s, _)| *s);
            b.sort_unstable_by_key(|(s, _)| *s);
            assert_eq!(a, b, "term {term} diverges between MutableRam and Mmap");
        }
        assert!(map.mapped_bytes() > 0, "Mmap open must map the dictionary");
    }

    #[test]
    fn mmap_postings_open_is_cold() {
        let dir = tempfile::tempdir().unwrap();
        {
            let map = mmap(dir.path(), None);
            for slot in 0..100u32 {
                map.index(slot, &[1000 + slot], &[1.0]).unwrap();
            }
            map.flush_checkpoint(9, |_| true).unwrap();
        }
        BODY_READS.with(|cell| cell.set(0));
        // Cold open must map the dictionary but not decode any bucket body.
        let reopened = mmap(dir.path(), Some(9));
        assert!(reopened.mapped_bytes() > 0);
        assert_eq!(reopened.term_count(), 100);
        BODY_READS.with(|cell| {
            assert_eq!(cell.get(), 0, "cold open must not read posting bodies");
        });
    }

    #[test]
    fn mmap_postings_survives_reopen_and_compaction() {
        let dir = tempfile::tempdir().unwrap();
        {
            let map = mmap(dir.path(), None);
            map.index(1, &[1, 2], &[1.0, 2.0]).unwrap();
            map.flush_checkpoint(11, |_| true).unwrap();
        }
        // Reopen, mutate one term through update_slot, checkpoint again — the
        // dictionary mapping is republished and results stay correct.
        {
            let map = mmap(dir.path(), Some(11));
            map.update_slot(1, &[1], &[3], &[4.0]).unwrap();
            map.flush_checkpoint(12, |_| true).unwrap();
        }
        let map = mmap(dir.path(), Some(12));
        assert_eq!(collect(&map, 1), vec![]);
        assert_eq!(collect(&map, 2), vec![(1, 2.0)]);
        assert_eq!(collect(&map, 3), vec![(1, 4.0)]);
        assert!(map.mapped_bytes() > 0);
    }
