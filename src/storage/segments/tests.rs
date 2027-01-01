use super::id_tracker::{ColdDirEntry, ColdSlot, IdTrackerEntry};
use super::*;
use crate::types::PointId;

#[test]
fn boundary_keeps_only_the_partial_tail_appendable() {
    assert_eq!(immutable_end(3, 4), 3);
    assert_eq!(immutable_end(4, 4), 4);
    assert_eq!(immutable_end(5, 4), 4);
    assert_eq!(immutable_end(8, 4), 8);
}

#[test]
fn manifest_reports_a_stale_slot_count() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), 3, 4, 5).unwrap();
    let set = read_or_derive(dir.path(), 3, 4, 8).unwrap();
    assert_eq!(set.immutable_end, 8);
    let stored = snapshot::read::<Manifest>(&dir.path().join(SEGMENTS_FILE))
        .unwrap()
        .unwrap();
    assert_eq!(stored.next_slot, 8);
}

#[test]
fn entries_split_slots_and_report_garbage() {
    let tomb = [false, true, false, false, true, true, false, false];
    let entries = derive_entries(
        8,
        4,
        &[0, 4],
        |s| tomb[s],
        |index| (9 + index as u64, 8 + index as u64),
    );
    assert_eq!(entries.len(), 2);
    assert_eq!((entries[0].start, entries[0].end), (0, 4));
    assert_eq!(entries[0].capacity, 4);
    assert_eq!(entries[0].live_count, 3);
    assert_eq!(entries[0].tombstone_count, 1);
    assert_eq!(entries[0].applied_lsn, 9);
    assert_eq!(entries[0].persisted_lsn, 8);
    assert_eq!((entries[1].start, entries[1].end), (4, 8));
    assert_eq!(entries[1].live_count, 2);
    assert_eq!(entries[1].tombstone_count, 2);
    let picked = select_for_compaction(&entries, 0.20, None);
    assert_eq!(picked, vec![0]);
}

#[test]
fn vacuum_minimum_filters_small_segments() {
    let tomb = [false, true, false, false, true, true, false, false];
    let entries = derive_entries(
        8,
        4,
        &[0, 4],
        |s| tomb[s],
        |index| (9 + index as u64, 8 + index as u64),
    );
    // Eight vectors total per segment picture: a bound above that filters
    // everything, a bound below keeps the historical selection.
    assert!(select_for_compaction(&entries, 0.20, Some(9)).is_empty());
    assert_eq!(select_for_compaction(&entries, 0.20, Some(4)), vec![0]);
    assert_eq!(select_for_compaction(&entries, 0.20, None), vec![0]);
}

#[test]
fn the_appendable_tail_is_selected_only_as_the_sole_segment() {
    // A single-segment collection is all tail: it must stay eligible, or
    // a small collection could never reclaim garbage.
    let tomb = [true, true, false, false];
    let single = derive_entries(4, 4, &[0], |s| tomb[s], |_| (5, 5));
    assert_eq!(select_for_compaction(&single, 0.10, None), vec![0]);
    // With a frozen segment in front, only that one is eligible; the tail
    // keeps receiving writes.
    let tomb = [true, true, false, false, true, true, false, false];
    let two = derive_entries(8, 4, &[0, 4], |s| tomb[s], |_| (9, 9));
    assert_eq!(select_for_compaction(&two, 0.10, None), vec![0]);
}

#[test]
fn entries_round_trip_through_the_manifest() {
    let dir = tempfile::tempdir().unwrap();
    let entries = derive_entries(4, 4, &[0], |_| false, |_| (7, 6));
    write_with_entries(dir.path(), 3, 4, 4, &entries).unwrap();
    let loaded = read_entries(dir.path(), 3, 4, 4);
    assert_eq!(loaded, entries);
    // A different frontier or generation makes the accounting stale.
    assert!(read_entries(dir.path(), 3, 4, 8).is_empty());
    assert!(read_entries(dir.path(), 4, 4, 4).is_empty());
}

#[test]
fn cold_tracker_matches_hash_lookups() {
    let entries = vec![
        IdTrackerEntry {
            id: "42".to_string(),
            offset: 0,
            point_lsn: 7,
            delete_lsn: 0,
            free: false,
        },
        IdTrackerEntry {
            id: "deleted".to_string(),
            offset: 1,
            point_lsn: 5,
            delete_lsn: 9,
            free: true,
        },
        IdTrackerEntry {
            id: "0193f3c2-0000-4000-8000-000000000000".to_string(),
            offset: 3,
            point_lsn: 11,
            delete_lsn: 0,
            free: false,
        },
    ];
    let cold = ColdIdTracker::build(100, entries);
    assert_eq!(cold.len(), 3);
    assert!(!cold.is_empty());
    let num = PointId::Num(42);
    let gone = PointId::Uuid("deleted".to_string());
    let uuid = PointId::Uuid("0193f3c2-0000-4000-8000-000000000000".to_string());
    let missing = PointId::Uuid("missing".to_string());
    assert_eq!(cold.find("42"), Some(100));
    assert_eq!(cold.find_id(&num), Some(100));
    assert_eq!(cold.find("deleted"), None);
    assert_eq!(cold.find_id(&gone), None);
    assert_eq!(cold.find("0193f3c2-0000-4000-8000-000000000000"), Some(103));
    assert_eq!(cold.find_id(&uuid), Some(103));
    assert_eq!(cold.find("missing"), None);
    assert_eq!(cold.find_id(&missing), None);
    assert_eq!(cold.version_id(&gone), Some(9));
    assert_eq!(cold.version_id(&num), Some(7));
    assert_eq!(cold.version_id(&missing), None);
    // Numeric ids are inline; only uuid ids carry owned bytes.
    let expect: usize = size_of::<u64>()
        + size_of::<ColdSlot>()
        + "deleted".len()
        + size_of::<ColdSlot>()
        + "0193f3c2-0000-4000-8000-000000000000".len()
        + size_of::<ColdSlot>();
    assert_eq!(cold.memory_bytes(), expect);
    // Retiring is one-way and reports the retired slot once.
    assert_eq!(cold.mark_free(&num), Some(100));
    assert_eq!(cold.find_id(&num), None);
    assert_eq!(cold.mark_free(&num), None);
    assert_eq!(cold.mark_free(&missing), None);
    // Delete water marks survive retirement for compaction planning.
    let dir: Vec<ColdDirEntry> = cold.dir_entries();
    assert_eq!(dir.len(), 3);
    assert!(dir.iter().any(|e| e.id == gone && e.free));
    assert_eq!(cold.live_slots(), vec![103]);
}
