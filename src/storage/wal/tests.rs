use super::record::{record_total_len, WalTxnOnDisk};
use super::segment::map_segment;
use super::*;
use crate::error::VectorSearchError;
use crate::types::{PointId, VectorPoint};
use std::io::Write;

fn txn(id: u64, point_id: u64) -> WalTxn {
    WalTxn {
        txn_id: id,
        ops: vec![WalRecord::Upsert {
            point: WalPoint::from_point(&VectorPoint::new(
                PointId::Num(point_id),
                vec![1.0, 2.0, 3.0],
            ))
            .unwrap(),
        }],
    }
}

fn big_txn(id: u64, point_id: u64) -> WalTxn {
    WalTxn {
        txn_id: id,
        ops: vec![WalRecord::Upsert {
            point: WalPoint::from_point(&VectorPoint::new(
                PointId::Num(point_id),
                vec![0.5; 400],
            ))
            .unwrap(),
        }],
    }
}

fn wal(dir: &Path) -> Wal {
    Wal::open_or_create(dir, DEFAULT_SEGMENT_BYTES).unwrap()
}

#[test]
fn test_append_replay_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = wal(&path);
    wal.append(&txn(1, 10)).unwrap();
    wal.append(&txn(2, 20)).unwrap();
    wal.append(&WalTxn {
        txn_id: 3,
        ops: vec![WalRecord::Delete {
            point_id: "10".to_string(),
        }],
    })
    .unwrap();

    let mut seen = Vec::new();
    let last = wal
        .replay(|t| {
            seen.push(t.txn_id);
            Ok(())
        })
        .unwrap();
    assert_eq!(last, 3);
    assert_eq!(seen, vec![1, 2, 3]);
}

#[test]
fn test_replay_ignores_truncated_tail() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = wal(&path);
    wal.append(&txn(1, 10)).unwrap();

    // Corrupt the tail: flip a payload byte of the last record so its
    // checksum no longer matches. The replay must stop after the valid
    // prefix instead of applying torn data.
    let segment = segment_path(&path, 1);
    let valid = wal.active_valid_len_for_test().unwrap();
    {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&segment)
            .unwrap();
        let mut mmap = unsafe { MmapMut::map_mut(&file).unwrap() };
        let last = (valid - 1) as usize;
        mmap[last] ^= 0xFF;
        mmap.flush().unwrap();
    }

    let mut seen = Vec::new();
    let last = wal
        .replay(|t| {
            seen.push(t.txn_id);
            Ok(())
        })
        .unwrap();
    assert_eq!(last, 0, "the torn tail contributes no transaction");
    assert!(seen.is_empty());
}

#[test]
fn test_appends_after_a_torn_tail_are_replayed() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let first = wal(&path);
    first.append(&txn(1, 10)).unwrap();
    let valid = first.active_valid_len_for_test().unwrap();
    {
        let segment = segment_path(&path, 1);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&segment)
            .unwrap();
        let mut mmap = unsafe { MmapMut::map_mut(&file).unwrap() };
        mmap[valid as usize] = 0xFF;
        mmap.flush().unwrap();
    }
    drop(first);

    let recovered = wal(&path);
    assert_eq!(recovered.replay(|_| Ok(())).unwrap(), 1);
    recovered.append(&txn(2, 20)).unwrap();
    drop(recovered);

    let reopened = wal(&path);
    let (txns, last) = reopened.read_all_from(0).unwrap();
    assert_eq!(last, 2);
    assert_eq!(
        txns.iter().map(|t| t.txn_id).collect::<Vec<_>>(),
        vec![1, 2]
    );
}

#[test]
fn test_torn_tail_does_not_survive_a_rollover() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let first = wal(&path);
    first.append(&txn(1, 10)).unwrap();
    // Extend the file past the valid prefix and plant a torn record
    // there. A reopen learns the valid prefix; the next append must
    // build on that prefix *before* closing the segment, or the stale
    // bytes become a corrupt middle segment on the following reopen.
    let valid = first.active_valid_len_for_test().unwrap();
    {
        use std::io::{Seek, SeekFrom};
        let segment = segment_path(&path, 1);
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&segment)
            .unwrap();
        file.set_len(valid + 16).unwrap();
        file.seek(SeekFrom::Start(valid)).unwrap();
        file.write_all(&[0xFF]).unwrap();
        file.sync_all().unwrap();
    }
    drop(first);

    let recovered = Wal::open_or_create(&path, 40).unwrap();
    assert_eq!(recovered.replay(|_| Ok(())).unwrap(), 1);
    recovered.append(&txn(2, 20)).unwrap();
    drop(recovered);

    let reopened = Wal::open_or_create(&path, DEFAULT_SEGMENT_BYTES).unwrap();
    let (txns, last) = reopened.read_all_from(0).unwrap();
    assert_eq!(last, 2);
    assert_eq!(
        txns.iter().map(|t| t.txn_id).collect::<Vec<_>>(),
        vec![1, 2]
    );
}

#[test]
fn test_replay_stops_at_checksum_mismatch() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = wal(&path);
    wal.append(&txn(1, 10)).unwrap();
    wal.append(&txn(2, 20)).unwrap();

    // Flip one payload byte of the second record: the length prefix still
    // parses but the checksum no longer matches, so the replay must stop
    // after the first record instead of applying torn data.
    let segment = segment_path(&path, 1);
    let file_len = wal.active_valid_len_for_test().unwrap();
    {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&segment)
            .unwrap();
        let mut mmap = unsafe { MmapMut::map_mut(&file).unwrap() };
        let last = (file_len - 1) as usize;
        mmap[last] ^= 0xFF;
        mmap.flush().unwrap();
    }

    let mut seen = Vec::new();
    let last = wal
        .replay(|t| {
            seen.push(t.txn_id);
            Ok(())
        })
        .unwrap();
    assert_eq!(last, 1);
    assert_eq!(seen, vec![1]);
}

#[test]
fn test_truncate_then_replay_empty() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = wal(&path);
    wal.append(&txn(7, 10)).unwrap();
    wal.truncate().unwrap();
    let last = wal.replay(|_| Ok(())).unwrap();
    assert_eq!(last, 0);
    assert!(wal.segment_names().is_empty());
    assert_eq!(wal.appended_bytes(), 0);
}

#[test]
fn test_replay_double_apply_is_idempotent() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = wal(&path);
    let t = txn(1, 10);
    wal.append(&t).unwrap();
    wal.append(&t).unwrap();

    let mut count = 0;
    wal.replay(|_| {
        count += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(count, 2);
}

#[test]
fn test_compact_checkpoint_replayable() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = wal(&path);
    wal.append(&txn(1, 10)).unwrap();
    wal.append(&WalTxn {
        txn_id: 2,
        ops: vec![WalRecord::Compact],
    })
    .unwrap();

    let mut seen = Vec::new();
    let last = wal
        .replay(|t| {
            seen.push((t.txn_id, t.ops.clone()));
            Ok(())
        })
        .unwrap();
    assert_eq!(last, 2);
    assert_eq!(seen.len(), 2);
    assert!(matches!(seen[1].1[0], WalRecord::Compact));
}

#[test]
fn test_segments_roll_over_and_replay_in_order() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    // Small segments force a rollover every couple of transactions.
    let wal = Wal::open_or_create(&path, 128).unwrap();
    let ids = append_until_segments(&wal, 2);
    let names = wal.segment_names();
    assert!(
        names.len() > 1,
        "the log must have rolled over, got {names:?}"
    );
    assert_eq!(names[0], 1, "first segment is named after its first txn");
    assert!(
        names.windows(2).all(|pair| pair[0] < pair[1]),
        "segment names must ascend: {names:?}"
    );

    let mut seen = Vec::new();
    let last = wal
        .replay(|t| {
            seen.push(t.txn_id);
            Ok(())
        })
        .unwrap();
    assert_eq!(last, *ids.last().unwrap());
    assert_eq!(seen, ids, "replay follows segment order");

    // A reopen must find the same log through the directory listing.
    drop(wal);
    let reopened = Wal::open_or_create(&path, 128).unwrap();
    assert_eq!(reopened.segment_names(), names);
    assert!(reopened.appended_bytes() > 0);
    let mut count = 0;
    assert_eq!(
        reopened
            .replay(|_| {
                count += 1;
                Ok(())
            })
            .unwrap(),
        ids.len() as u64
    );
    assert_eq!(count, ids.len());
}

#[test]
fn test_missing_wal_segment_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = Wal::open_or_create(&path, 128).unwrap();
    let ids = append_until_segments(&wal, 3);
    let names = wal.segment_names();
    assert!(names.len() >= 3, "need several segments, got {names:?}");
    // The untouched log must be valid; only the removed segment should
    // trigger the continuity check.
    assert_eq!(wal.replay(|_| Ok(())).unwrap(), *ids.last().unwrap());
    drop(wal);

    let missing = names[names.len() / 2];
    std::fs::remove_file(segment_path(&path, missing)).unwrap();
    let reopened = Wal::open_or_create(&path, 128).unwrap();
    let err = reopened.replay(|_| Ok(())).unwrap_err();
    assert!(
        err.to_string().contains("not contiguous"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_truncate_through_removes_only_covered_segments() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = Wal::open_or_create(&path, 128).unwrap();
    let ids = append_until_segments(&wal, 3);
    let names = wal.segment_names();
    assert!(names.len() >= 3, "need several segments, got {names:?}");
    // Highest lsn the log holds is learned by replay.
    assert_eq!(wal.replay(|_| Ok(())).unwrap(), *ids.last().unwrap());
    let before = wal.appended_bytes();

    // A water mark at the second segment's first lsn keeps it and
    // everything after it, and drops only the first segment.
    let watermark = names[1];
    wal.truncate_through(watermark.saturating_sub(1)).unwrap();
    let kept = wal.segment_names();
    assert!(
        !kept.contains(&names[0]),
        "the fully covered head segment must be unlinked"
    );
    assert!(
        kept.contains(&names[1]),
        "a segment that straddles the water mark stays"
    );
    assert!(wal.appended_bytes() < before);

    // Every surviving record is still replayable and ordered.
    let mut seen = Vec::new();
    wal.replay(|t| {
        seen.push(t.txn_id);
        Ok(())
    })
    .unwrap();
    assert!(seen.windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!(*seen.last().unwrap(), *ids.last().unwrap());
}

#[test]
fn test_truncate_through_keeps_a_segment_that_will_not_unlink() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = Wal::open_or_create(&path, 128).unwrap();
    let ids = append_until_segments(&wal, 3);
    assert_eq!(wal.replay(|_| Ok(())).unwrap(), *ids.last().unwrap());
    let names = wal.segment_names();
    // Replace the covered head segment with a directory of the same name:
    // `remove_file` then fails with EISDIR, which is the error path this
    // test is about (a permission failure behaves the same way).
    let head = segment_path(&path, names[0]);
    std::fs::remove_file(&head).unwrap();
    std::fs::create_dir(&head).unwrap();

    let err = wal.truncate_through(u64::MAX).expect_err("must report it");
    assert!(!err.to_string().is_empty(), "{err}");

    // The registry must still name every segment that is still there. If
    // it dropped the failed one, `active` would point at an unlisted
    // segment and the next append would panic on
    // `expect("active segment is listed")`.
    let kept = wal.segment_names();
    assert!(
        kept.contains(&names[0]),
        "a segment that would not unlink must stay listed: {kept:?}"
    );
    for name in &kept {
        assert!(
            segment_path(&path, *name).exists(),
            "{name} is listed but missing on disk"
        );
    }
    // The log stays usable after the failed unlink.
    wal.append(&txn(99, 990)).unwrap();
    assert!(wal.segment_names().len() > kept.len());
}

#[test]
fn test_open_tolerates_an_empty_tail_segment() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    // Large enough that the follow-up append does not roll over: a
    // rollover would seal the damaged segment, and a middle segment has
    // stricter replay rules than the tail.
    let capacity = 1 << 20;
    let segment = {
        let wal = Wal::open_or_create(&path, capacity).unwrap();
        wal.append(&txn(1, 10)).unwrap();
        segment_path(&path, wal.segment_names()[0])
    };
    // A crash between creating the segment and writing its header leaves
    // an empty file.
    std::fs::OpenOptions::new()
        .write(true)
        .open(&segment)
        .unwrap()
        .set_len(0)
        .unwrap();

    let wal = Wal::open_or_create(&path, capacity).expect("an empty tail is not corruption");
    assert_eq!(wal.replay(|_| Ok(())).unwrap(), 0);
    assert_eq!(wal.appended_bytes(), 0);
    // The mapping exists and the header is rewritten on the next append.
    wal.append(&txn(2, 20)).unwrap();
    let mut seen = Vec::new();
    wal.replay(|t| {
        seen.push(t.txn_id);
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, vec![2]);
}

#[test]
fn test_acked_replay_skips_checkpointed_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = Wal::open_or_create(&path, DEFAULT_SEGMENT_BYTES).unwrap();
    wal.append(&txn(1, 10)).unwrap();
    wal.append(&txn(2, 20)).unwrap();

    wal.truncate_through(2).unwrap();
    assert_eq!(wal.acked_lsn(), 2);
    wal.append(&txn(3, 30)).unwrap();

    let (txns, last) = wal.read_all_from(wal.acked_lsn()).unwrap();
    assert_eq!(last, 3);
    assert_eq!(txns.iter().map(|t| t.txn_id).collect::<Vec<_>>(), vec![3]);

    // The watermark survives reopen, so a resurrected old segment is
    // skipped on the next recovery too.
    drop(wal);
    let reopened = Wal::open_or_create(&path, DEFAULT_SEGMENT_BYTES).unwrap();
    assert_eq!(reopened.acked_lsn(), 2);
    assert_eq!(
        reopened
            .read_all_from(reopened.acked_lsn())
            .unwrap()
            .0
            .len(),
        1
    );
}

#[test]
fn test_truncate_through_drops_the_tail_when_fully_covered() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = wal(&path);
    wal.append(&txn(1, 1)).unwrap();
    wal.append(&txn(2, 2)).unwrap();
    assert_eq!(wal.segment_names().len(), 1);

    wal.truncate_through(2).unwrap();
    assert!(
        wal.segment_names().is_empty(),
        "a checkpoint covering the whole log empties it"
    );
    assert_eq!(wal.appended_bytes(), 0);
    // The retired segment is replaced by a fresh one on the next append.
    wal.append(&txn(3, 3)).unwrap();
    assert_eq!(wal.segment_names(), vec![3]);
    assert_eq!(wal.replay(|_| Ok(())).unwrap(), 3);
}

#[test]
fn test_ack_belongs_to_one_generation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let first = wal(&path);
    first.bind_generation(7);
    first.append(&txn(1, 10)).unwrap();
    first.truncate_through(1).unwrap();
    assert_eq!(first.ack_generation(), 7);
    assert_eq!(first.acked_lsn(), 1);
    drop(first);

    let reopened = wal(&path);
    assert_eq!(reopened.ack_generation(), 7);
    assert_eq!(reopened.acked_lsn(), 0, "unbound store cannot use the ack");
    reopened.bind_generation(8);
    assert_eq!(
        reopened.acked_lsn(),
        0,
        "another generation's ack must be ignored"
    );
    reopened.bind_generation(7);
    assert_eq!(reopened.acked_lsn(), 1);
}

#[test]
fn test_corrupt_middle_segment_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = Wal::open_or_create(&path, 128).unwrap();
    append_until_segments(&wal, 2);
    let names = wal.segment_names();
    assert!(names.len() >= 2, "need several segments, got {names:?}");
    drop(wal);

    // Corrupt the first segment while later segments still follow it: the
    // replay cannot treat that as a torn tail, because the log evidently
    // continues behind it.
    let segment = segment_path(&path, names[0]);
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&segment)
        .unwrap();
    let mut mmap = unsafe { MmapMut::map_mut(&file).unwrap() };
    // Flip a byte inside the first record's payload: the length prefix
    // still parses but the chained CRC no longer matches.
    mmap[(SEG_HEADER_LEN + RECORD_HEADER_LEN) as usize] ^= 0xFF;
    mmap.flush().unwrap();
    drop(mmap);

    let wal = Wal::open_or_create(&path, 128).unwrap();
    let error = wal.replay(|_| Ok(())).unwrap_err();
    assert!(
        matches!(error, VectorSearchError::CorruptData(_)),
        "mid-log damage must surface as CorruptData, got {error:?}"
    );
}

/// Append until the log holds at least `wanted` segments; returns the
/// committed lsn sequence. Encoding-size agnostic: rollover timing
/// depends on the framed record size, so tests grow the log instead of
/// assuming a fixed batch count per segment.
fn append_until_segments(wal: &Wal, wanted: usize) -> Vec<u64> {
    let mut id = 0u64;
    while wal.segment_names().len() < wanted {
        id += 1;
        assert!(id < 100, "rollover never happened");
        wal.append(&txn(id, id * 10)).unwrap();
    }
    (1..=id).collect()
}

#[test]
fn test_rollover_reuses_prebuilt_spare() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    // A spare is prebuilt after the first segment is created.
    let wal = Wal::open_or_create(&path, 128).unwrap();
    let ids = append_until_segments(&wal, 2);
    assert!(wal.segment_names().len() > 1);
    assert!(
        path.join(SPARE_NAME).exists(),
        "a spare segment must be prebuilt after a rollover"
    );
    let mut seen = Vec::new();
    let last = wal
        .replay(|t| {
            seen.push(t.txn_id);
            Ok(())
        })
        .unwrap();
    assert_eq!(last, *ids.last().unwrap());
    assert_eq!(seen, ids);
}

#[test]
fn test_header_first_lsn_mismatch_is_corrupt() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = wal(&path);
    wal.append(&txn(5, 10)).unwrap();
    drop(wal);

    // Rewrite the header's first-lsn so it disagrees with the file name.
    let segment = segment_path(&path, 5);
    {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&segment)
            .unwrap();
        let mut mmap = unsafe { MmapMut::map_mut(&file).unwrap() };
        mmap[12..20].copy_from_slice(&99u64.to_le_bytes());
        mmap.flush().unwrap();
    }

    let wal = Wal::open_or_create(&path, DEFAULT_SEGMENT_BYTES).unwrap();
    let error = wal.replay(|_| Ok(())).unwrap_err();
    assert!(
        matches!(error, VectorSearchError::CorruptData(_)),
        "header/name disagreement must be CorruptData, got {error:?}"
    );
}

#[test]
fn test_mapped_records_match_replay_order() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = Wal::open_or_create(&path, 128).unwrap();
    let ids = append_until_segments(&wal, 2);
    // Walk every segment mapping directly and check that framed records
    // decode to the next lsn in log order.
    let mut expected = 1u64;
    for name in wal.segment_names() {
        let mmap = map_segment(&segment_path(&path, name))
            .unwrap()
            .expect("segment has a header");
        let mut offset = SEG_HEADER_LEN as usize;
        while offset + RECORD_HEADER_LEN as usize <= mmap.len() {
            let record_len =
                u32::from_le_bytes(mmap[offset..offset + 4].try_into().expect("len slice"));
            if record_len == 0 {
                break;
            }
            let framed = record_total_len(record_len as usize) as usize;
            let txn: WalTxnOnDisk = postcard::from_bytes(
                &mmap[offset + RECORD_HEADER_LEN as usize
                    ..offset + RECORD_HEADER_LEN as usize + record_len as usize],
            )
            .unwrap();
            assert_eq!(txn.txn_id, expected, "record index order");
            expected += 1;
            offset += framed;
        }
    }
    assert_eq!(expected, ids.len() as u64 + 1);
}

/// A large WAL record carries only a blob reference, not the inline vector.
/// The blob shard is durable and replay restores the full point from it.
#[test]
fn test_reference_form_wal_restores_inline_point() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = Wal::open_or_create(&path, DEFAULT_SEGMENT_BYTES).unwrap();
    // A 400-wide vector (~1.6 KiB postcard) exceeds the inline limit.
    wal.append(&big_txn(1, 7)).unwrap();
    // The owning segment's blob shard exists and holds the vector bytes.
    assert!(test_blob_shards(&path).len() == 1);

    let mut restored = Vec::new();
    wal.replay(|t| {
        for op in &t.ops {
            if let WalRecord::Upsert { point } = op {
                restored.push(point.vector.clone());
            }
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(restored, vec![vec![0.5; 400]]);
}

/// Payloads below the inline limit skip the blob file entirely: small
/// mutations pay a single fsync, and replay restores them byte-identical.
#[test]
fn test_small_payloads_inline_without_blob_shard() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = Wal::open_or_create(&path, DEFAULT_SEGMENT_BYTES).unwrap();
    // `txn` upserts point 7 with vector [1.0, 2.0, 3.0]: far below the limit.
    wal.append(&txn(1, 7)).unwrap();
    wal.append(&WalTxn {
        txn_id: 2,
        ops: vec![WalRecord::SetPayload {
            point_id: "7".to_string(),
            payload: Some("{\"a\":1}".to_string()),
        }],
    })
    .unwrap();
    assert!(test_blob_shards(&path).is_empty());

    let mut restored = Vec::new();
    let mut payloads = Vec::new();
    wal.replay(|t| {
        for op in &t.ops {
            match op {
                WalRecord::Upsert { point } => restored.push(point.vector.clone()),
                WalRecord::SetPayload { payload, .. } => payloads.push(payload.clone()),
                _ => {}
            }
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(restored, vec![vec![1.0, 2.0, 3.0]]);
    assert_eq!(payloads, vec![Some("{\"a\":1}".to_string())]);
}

/// The size estimator is a strict upper bound on the framed encoding, so a
/// rollover decision made from it can only fire early, never late.
#[test]
fn test_estimate_bounds_final_encoding() {
    use super::append::estimate_txn_len;
    use super::record::{WalRecordOnDisk, MAX_REF};

    let ops = vec![
        WalRecordOnDisk::UpsertRef {
            id: "hello".to_string(),
            blob: MAX_REF,
        },
        WalRecordOnDisk::SetPayloadRef {
            point_id: "world".to_string(),
            blob: MAX_REF,
        },
        WalRecordOnDisk::UpsertVectorsRef {
            id: "nv".to_string(),
            blob: MAX_REF,
        },
        WalRecordOnDisk::PatchNamedVectorsRef {
            id: "np".to_string(),
            blob: MAX_REF,
        },
        WalRecordOnDisk::UpsertInline {
            id: "i".to_string(),
            data: vec![7u8; 100],
        },
        WalRecordOnDisk::SetPayloadInline {
            point_id: "j".to_string(),
            data: vec![8u8; 100],
        },
        WalRecordOnDisk::UpsertVectorsInline {
            id: "k".to_string(),
            data: vec![9u8; 100],
        },
        WalRecordOnDisk::PatchNamedVectorsInline {
            id: "l".to_string(),
            data: vec![10u8; 100],
        },
        WalRecordOnDisk::Delete {
            point_id: "d".to_string(),
        },
        WalRecordOnDisk::DeleteBatch {
            point_ids: vec!["a".to_string(), "bb".to_string()],
        },
        WalRecordOnDisk::Compact,
        WalRecordOnDisk::Quantize,
        WalRecordOnDisk::DeletePayloadKeys {
            point_id: "e".to_string(),
            keys: vec!["x".to_string()],
        },
        WalRecordOnDisk::SetPayloadField {
            point_id: "f".to_string(),
            key: "k".to_string(),
            value: "v".to_string(),
        },
    ];
    let txn = WalTxnOnDisk { txn_id: 42, ops };
    let actual = postcard::to_stdvec(&txn).unwrap();
    assert!(estimate_txn_len(42, &txn.ops) >= record_total_len(actual.len()));
}

fn test_blob_shards(dir: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| {
            path.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("blobs-") && n.ends_with(".bin"))
        })
        .collect();
    out.sort();
    out
}

/// Corrupting the blob a WAL record references must be CorruptData:
/// replay never silently substitutes an empty or stale vector.
#[test]
fn test_corrupt_blob_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = Wal::open_or_create(&path, DEFAULT_SEGMENT_BYTES).unwrap();
    // A wide vector exceeds the inline limit, so the record references a shard.
    wal.append(&big_txn(1, 7)).unwrap();
    drop(wal);

    let blob_path = test_blob_shards(&path)
        .into_iter()
        .next()
        .expect("one blob shard");
    let mut bytes = std::fs::read(&blob_path).unwrap();
    // Flip a byte in the payload area (past the 17-byte header).
    let target = 17.min(bytes.len() - 1);
    bytes[target] ^= 0xFF;
    std::fs::write(&blob_path, bytes).unwrap();

    let wal = Wal::open_or_create(&path, DEFAULT_SEGMENT_BYTES).unwrap();
    let error = wal.replay(|_| Ok(())).unwrap_err();
    assert!(
        matches!(error, VectorSearchError::CorruptData(_)),
        "a corrupt referenced blob must be CorruptData, got {error:?}"
    );
}
