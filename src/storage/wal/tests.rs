use std::fs::OpenOptions;
use std::path::Path;

use memmap2::MmapMut;

use super::record::{record_total_len, WalPoint, WalTxnOnDisk};
use super::*;
use crate::error::VectorSearchError;
use crate::types::{PointId, VectorPoint};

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
            point: WalPoint::from_point(&VectorPoint::new(PointId::Num(point_id), vec![0.5; 400]))
                .unwrap(),
        }],
    }
}

fn open_wal(dir: &Path) -> Wal {
    Wal::open_or_create(dir, DEFAULT_SEGMENT_BYTES).unwrap()
}

/// Append `n` transactions with contiguous ids; returns the id sequence.
fn append_many(wal: &Wal, n: u64) -> Vec<u64> {
    let mut ids = Vec::new();
    for id in 1..=n {
        wal.append(&txn(id, id * 10)).unwrap();
        ids.push(id);
    }
    ids
}

fn flip_byte(path: &Path, offset: usize) {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    let mut mmap = unsafe { MmapMut::map_mut(&file).unwrap() };
    mmap[offset] ^= 0xFF;
    mmap.flush().unwrap();
}

#[test]
fn test_append_replay_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = open_wal(&path);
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
    let wal = open_wal(&path);
    wal.append(&txn(1, 10)).unwrap();

    // Corrupt the tail: flip a payload byte of the last record so its
    // checksum no longer matches. The replay must stop after the valid
    // prefix instead of applying torn data.
    let log = wal.wal_file_path();
    let valid = wal.valid_end_for_test().unwrap();
    flip_byte(&log, (valid - 1) as usize);

    let mut seen = Vec::new();
    // Reopen so the open walk re-establishes the frontier past the damage.
    drop(wal);
    let wal = open_wal(&path);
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
    let first = open_wal(&path);
    first.append(&txn(1, 10)).unwrap();
    let valid = first.valid_end_for_test().unwrap();
    {
        let log = first.wal_file_path();
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&log)
            .unwrap();
        let mut mmap = unsafe { MmapMut::map_mut(&file).unwrap() };
        mmap[valid as usize] = 0xFF;
        mmap.flush().unwrap();
    }
    drop(first);

    let recovered = open_wal(&path);
    assert_eq!(recovered.replay(|_| Ok(())).unwrap(), 1);
    recovered.append(&txn(2, 20)).unwrap();
    drop(recovered);

    let reopened = open_wal(&path);
    let (txns, last) = reopened.read_all_from(0).unwrap();
    assert_eq!(last, 2);
    assert_eq!(
        txns.iter().map(|t| t.txn_id).collect::<Vec<_>>(),
        vec![1, 2]
    );
}

#[test]
fn test_stale_bytes_past_the_frontier_are_overwritten() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let first = open_wal(&path);
    first.append(&txn(1, 10)).unwrap();
    // Extend the file past the valid prefix and plant a torn record there.
    // A reopen learns the frontier; the next append must build on that
    // frontier, and the stale bytes must never replay.
    let valid = first.valid_end_for_test().unwrap();
    {
        use std::io::{Seek, SeekFrom, Write};
        let log = first.wal_file_path();
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&log)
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
    let wal = open_wal(&path);
    wal.append(&txn(1, 10)).unwrap();
    wal.append(&txn(2, 20)).unwrap();

    // Flip one payload byte of the second record: the length prefix still
    // parses but the checksum no longer matches. The second record is at the
    // frontier, so the replay stops after the first instead of applying torn
    // data.
    let log = wal.wal_file_path();
    let file_len = wal.valid_end_for_test().unwrap();
    flip_byte(&log, (file_len - 1) as usize);

    drop(wal);
    let wal = open_wal(&path);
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
    let wal = open_wal(&path);
    wal.append(&txn(7, 10)).unwrap();
    wal.truncate().unwrap();
    let last = wal.replay(|_| Ok(())).unwrap();
    assert_eq!(last, 0);
    assert!(wal.valid_range().is_none(), "the wiped log has no window");
    assert_eq!(wal.appended_bytes(), 0);
    // The next append recreates the file.
    wal.append(&txn(8, 80)).unwrap();
    assert!(wal.valid_range().is_some());
    assert_eq!(wal.replay(|_| Ok(())).unwrap(), 8);
}

#[test]
fn test_replay_double_apply_is_idempotent() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = open_wal(&path);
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
    let wal = open_wal(&path);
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
fn test_file_grows_and_replays_in_order() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    // A tiny capacity forces growth every couple of transactions.
    let wal = Wal::open_or_create(&path, 128).unwrap();
    let ids = append_many(&wal, 9);
    let (start, end) = wal.valid_range().unwrap();
    assert!(
        end - start > 128,
        "the log must have grown, got [{start}, {end})"
    );
    assert_eq!(wal.wal_file_path(), path.join("log.bin"));

    let mut seen = Vec::new();
    let last = wal
        .replay(|t| {
            seen.push(t.txn_id);
            Ok(())
        })
        .unwrap();
    assert_eq!(last, *ids.last().unwrap());
    assert_eq!(seen, ids, "replay follows log order");

    // A reopen finds the same log and frontier through the header.
    drop(wal);
    let reopened = Wal::open_or_create(&path, 128).unwrap();
    assert_eq!(reopened.valid_range(), Some((start, end)));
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
fn test_batch_bigger_than_the_file_grows_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = Wal::open_or_create(&path, 128).unwrap();
    wal.append(&big_txn(1, 7)).unwrap();
    let (start, end) = wal.valid_range().unwrap();
    assert!(end - start > 128, "a big batch must grow a tiny log");
    assert_eq!(wal.replay(|_| Ok(())).unwrap(), 1);
}

#[test]
fn test_truncate_through_advances_the_window() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = Wal::open_or_create(&path, 128).unwrap();
    let ids = append_many(&wal, 6);
    assert_eq!(wal.replay(|_| Ok(())).unwrap(), *ids.last().unwrap());
    let before = wal.appended_bytes();

    // A water mark at the third transaction keeps it and everything after
    // it, and drops the first two records from the window.
    wal.truncate_through(3).unwrap();
    let (start, _) = wal.valid_range().unwrap();
    assert!(
        start > LOG_HEADER_LEN,
        "covered records must leave the window"
    );
    assert!(wal.appended_bytes() < before);

    // Every surviving record is still replayable and ordered.
    let mut seen = Vec::new();
    wal.replay(|t| {
        seen.push(t.txn_id);
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, vec![4, 5, 6]);
    assert_eq!(*seen.last().unwrap(), *ids.last().unwrap());

    // Truncating nothing keeps the window.
    let window = wal.valid_range().unwrap();
    wal.truncate_through(0).unwrap();
    assert_eq!(wal.valid_range().unwrap(), window);
}

#[test]
fn test_truncate_through_drops_the_tail_when_fully_covered() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = open_wal(&path);
    wal.append(&txn(1, 1)).unwrap();
    wal.append(&txn(2, 2)).unwrap();

    wal.truncate_through(2).unwrap();
    let (start, end) = wal.valid_range().unwrap();
    assert_eq!(start, end, "a checkpoint covering the whole log empties it");
    assert_eq!(wal.appended_bytes(), 0);
    // Appending after a full truncation keeps working.
    wal.append(&txn(3, 3)).unwrap();
    assert_eq!(wal.replay(|_| Ok(())).unwrap(), 3);
}

#[test]
fn test_compaction_bounds_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = Wal::open_or_create(&path, 128).unwrap();
    append_many(&wal, 12);
    let grown = wal.valid_range().unwrap().1;
    assert!(grown > 128, "the log must have grown first");
    // Cover everything: garbage dominates the file, so the truncate
    // compacts it back near the live window instead of letting it grow
    // without bound.
    wal.truncate_through(u64::MAX).unwrap();
    let (start, end) = wal.valid_range().unwrap();
    assert_eq!((start, end), (LOG_HEADER_LEN, LOG_HEADER_LEN));
    let file_len = std::fs::metadata(path.join("log.bin")).unwrap().len();
    assert!(
        file_len < grown,
        "compaction must reclaim the file: {file_len} < {grown}"
    );
    assert_eq!(wal.replay(|_| Ok(())).unwrap(), 0);
    // The compacted log keeps serving appends and replays.
    wal.append(&txn(13, 130)).unwrap();
    let (txns, last) = wal.read_all_from(0).unwrap();
    assert_eq!(last, 13);
    assert_eq!(txns.len(), 1);
}

#[test]
fn test_compact_staging_leftover_is_removed_at_open() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = open_wal(&path);
    wal.append(&txn(1, 10)).unwrap();
    drop(wal);
    // A crash between the staging copy and the atomic rename leaves the
    // staging file behind. It must never open as a log.
    std::fs::write(path.join("log.compact-tmp"), vec![0xFFu8; 64]).unwrap();
    let reopened = open_wal(&path);
    assert!(!path.join("log.compact-tmp").exists());
    assert_eq!(reopened.replay(|_| Ok(())).unwrap(), 1);
}

#[test]
fn test_open_tolerates_a_short_log_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    // A snapshot copies only the valid prefix; open extends it back.
    let valid_end = {
        let wal = Wal::open_or_create(&path, 1 << 20).unwrap();
        wal.append(&txn(1, 10)).unwrap();
        wal.valid_end_for_test().unwrap()
    };
    let log = path.join("log.bin");
    let full = std::fs::read(&log).unwrap();
    std::fs::write(&log, &full[..valid_end as usize]).unwrap();

    let wal = Wal::open_or_create(&path, 1 << 20).expect("a short log is not corruption");
    assert_eq!(wal.replay(|_| Ok(())).unwrap(), 1);
    // The mapping covers the capacity again and appends work.
    wal.append(&txn(2, 20)).unwrap();
    let mut seen = Vec::new();
    wal.replay(|t| {
        seen.push(t.txn_id);
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, vec![1, 2]);
}

#[test]
fn test_open_tolerates_an_unheaded_log_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    // A crash between file creation and header write leaves an empty file.
    std::fs::create_dir_all(&path).unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path.join("log.bin"))
        .unwrap()
        .set_len(0)
        .unwrap();

    let wal = Wal::open_or_create(&path, 1 << 20).expect("an empty log is not corruption");
    assert_eq!(wal.replay(|_| Ok(())).unwrap(), 0);
    assert_eq!(wal.appended_bytes(), 0);
    // The header is rewritten on the next append.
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

    // The watermark survives reopen, so covered records are skipped on the
    // next recovery too.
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
fn test_ack_belongs_to_one_generation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let first = open_wal(&path);
    first.bind_generation(7);
    first.append(&txn(1, 10)).unwrap();
    first.truncate_through(1).unwrap();
    assert_eq!(first.ack_generation(), 7);
    assert_eq!(first.acked_lsn(), 1);
    drop(first);

    let reopened = open_wal(&path);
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
fn test_damage_behind_the_frontier_is_corrupt() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = Wal::open_or_create(&path, 128).unwrap();
    append_many(&wal, 4);
    drop(wal);

    // Corrupt the first record while later records still follow it: the log
    // evidently continues behind the damage, so this is bit rot, not a torn
    // tail, and must surface as CorruptData.
    let log = path.join("log.bin");
    flip_byte(&log, (LOG_HEADER_LEN + RECORD_HEADER_LEN) as usize);

    let wal = Wal::open_or_create(&path, 128).unwrap();
    let error = wal.replay(|_| Ok(())).unwrap_err();
    assert!(
        matches!(error, VectorSearchError::CorruptData(_)),
        "mid-log damage must surface as CorruptData, got {error:?}"
    );
}

#[test]
fn test_header_checksum_mismatch_is_corrupt() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = open_wal(&path);
    wal.append(&txn(5, 10)).unwrap();
    drop(wal);

    // Flip a byte of the valid-start window: the header checksum no longer
    // matches, so open must fail closed instead of guessing the window.
    flip_byte(&path.join("log.bin"), 12);

    let error = Wal::open_or_create(&path, DEFAULT_SEGMENT_BYTES).unwrap_err();
    assert!(
        matches!(error, VectorSearchError::CorruptData(_)),
        "a torn header must be CorruptData, got {error:?}"
    );
}

#[test]
fn test_mapped_records_match_replay_order() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = Wal::open_or_create(&path, 128).unwrap();
    let ids = append_many(&wal, 5);
    // Walk the log mapping directly and check that framed records decode to
    // the next lsn in log order.
    let mapped =
        unsafe { memmap2::Mmap::map(&std::fs::File::open(path.join("log.bin")).unwrap()) }.unwrap();
    let mut expected = 1u64;
    let mut offset = LOG_HEADER_LEN;
    let (start, end) = wal.valid_range().unwrap();
    assert_eq!(start, LOG_HEADER_LEN);
    while offset < end {
        let record_len = u32::from_le_bytes(
            mapped[offset as usize..offset as usize + 4]
                .try_into()
                .unwrap(),
        );
        assert!(record_len != 0);
        let framed = record_total_len(record_len as usize) as u64;
        let txn: WalTxnOnDisk = postcard::from_bytes(
            &mapped[offset as usize + RECORD_HEADER_LEN as usize
                ..offset as usize + RECORD_HEADER_LEN as usize + record_len as usize],
        )
        .unwrap();
        assert_eq!(txn.txn_id, expected, "record index order");
        expected += 1;
        offset += framed;
    }
    assert_eq!(expected, ids.len() as u64 + 1);
}

/// A large WAL record carries its vector inline in the log itself.
/// Replay restores the full point from the single durable write.
#[test]
fn test_reference_form_wal_restores_inline_point() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = Wal::open_or_create(&path, DEFAULT_SEGMENT_BYTES).unwrap();
    // A 400-wide vector travels inside the log; no sidecar file exists.
    wal.append(&big_txn(1, 7)).unwrap();
    assert!(no_sidecar_files(&path));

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

/// Small and large mutations share one durable write per batch: every
/// record is inline, and replay restores them byte-identical.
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
    assert!(no_sidecar_files(&path));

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

fn no_sidecar_files(dir: &Path) -> bool {
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|entry| entry.ok())
        .all(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            !(name.starts_with("blobs-") && name.ends_with(".bin"))
        })
}

/// Corrupting a WAL record behind the frontier must be CorruptData:
/// replay never silently substitutes an empty or stale vector.
#[test]
fn test_corrupt_record_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wal");
    let wal = Wal::open_or_create(&path, 128).unwrap();
    append_many(&wal, 2);
    drop(wal);

    // Corrupt the first record while a later record follows it: the replay
    // cannot treat that as a torn tail, so it must surface CorruptData.
    let log = path.join("log.bin");
    let mut bytes = std::fs::read(&log).unwrap();
    let target = (LOG_HEADER_LEN as usize + RECORD_HEADER_LEN as usize).min(bytes.len() - 1);
    bytes[target] ^= 0xFF;
    std::fs::write(&log, bytes).unwrap();

    let wal = Wal::open_or_create(&path, 128).unwrap();
    let error = wal.replay(|_| Ok(())).unwrap_err();
    assert!(
        matches!(error, VectorSearchError::CorruptData(_)),
        "a corrupt WAL record must be CorruptData, got {error:?}"
    );
}
