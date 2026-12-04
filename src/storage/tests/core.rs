use super::*;

#[test]
fn test_create_open_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_a");
    let store = CollectionStore::create(&store_dir, "col_a", &config(4)).unwrap();
    upsert_logged(&store, &point(1, 4));
    upsert_logged(&store, &point(2, 4));
    assert_eq!(store.count(), 2);
    drop(store);

    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 2);
    let p1 = reopened.get(&PointId::Num(1)).unwrap().unwrap();
    assert_eq!(p1.vector().len(), 4);
    assert_eq!(p1.vector(), point(1, 4).vector());
    let p2 = reopened.get(&PointId::Num(2)).unwrap().unwrap();
    assert_eq!(p2.vector(), point(2, 4).vector());
    assert!(reopened.get(&PointId::Num(99)).unwrap().is_none());
}

