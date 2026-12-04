use super::*;

#[test]
fn test_rejects_invalid_dimension() {
    let dir = tempfile::tempdir().unwrap();
    let store = CollectionStore::create(dir.path().join("col_v"), "col_v", &config(4)).unwrap();
    let bad = VectorPoint::new(1u64, vec![1.0, 2.0]);
    let err = upsert_logged_result(&store, &bad).unwrap_err();
    assert!(matches!(
        err,
        VectorSearchError::InvalidVectorDimension {
            expected: 4,
            actual: 2
        }
    ));
}

#[test]
fn test_rejects_non_finite_elements() {
    let dir = tempfile::tempdir().unwrap();
    let store = CollectionStore::create(dir.path().join("col_n"), "col_n", &config(2)).unwrap();
    let bad = VectorPoint::new(1u64, vec![f32::NAN, 1.0]);
    let err = upsert_logged_result(&store, &bad).unwrap_err();
    assert!(matches!(err, VectorSearchError::NonFiniteElement(0)));

    let bad_inf = VectorPoint::new(1u64, vec![1.0, f32::INFINITY]);
    let err = upsert_logged_result(&store, &bad_inf).unwrap_err();
    assert!(matches!(err, VectorSearchError::NonFiniteElement(1)));
}

#[test]
fn test_create_validates_inputs() {
    let dir = tempfile::tempdir().unwrap();

    let err = CollectionStore::create(dir.path().join("bad"), "", &config(4)).unwrap_err();
    assert!(matches!(err, VectorSearchError::InvalidCollectionName(_)));

    let err = CollectionStore::create(dir.path().join("bad"), "a/b", &config(4)).unwrap_err();
    assert!(matches!(err, VectorSearchError::InvalidCollectionName(_)));

    let mut cfg = config(0);
    cfg.vector_size = 0;
    let err = CollectionStore::create(dir.path().join("bad"), "col", &cfg).unwrap_err();
    assert!(matches!(
        err,
        VectorSearchError::InvalidVectorDimension {
            expected: 1,
            actual: 0
        }
    ));

    let mut cfg = config(4);
    cfg.distance = DistanceMetric::Manhattan;
    let manhattan_dir = dir.path().join("manhattan_ok");
    let store = CollectionStore::create(&manhattan_dir, "col", &cfg).unwrap();
    assert_eq!(store.meta().distance, DistanceMetric::Manhattan);
}

/// `Turbo` has no storage encoding and no distance mapping, so a collection
/// configured with it is rejected at create time — before anything is written
/// to disk, rather than on its first upsert.
#[test]
fn test_turbo_dtype_is_rejected_at_create() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = config(4);
    cfg.vectors.insert(
        crate::types::DEFAULT_VECTOR_NAME.to_string(),
        crate::types::VectorSpaceConfig::dense_typed(
            4,
            DistanceMetric::Cosine,
            crate::types::VectorDataType::Turbo,
        ),
    );
    let store_dir = dir.path().join("col_turbo");
    let err = CollectionStore::create(&store_dir, "col_turbo", &cfg).unwrap_err();
    assert!(
        matches!(err, VectorSearchError::InvalidConfig(ref message) if message.contains("turbo")),
        "unexpected error: {err}"
    );
    assert!(
        !store_dir.exists(),
        "a rejected create must not leave a collection directory behind"
    );
    // The same directory stays usable with a dtype that has an encoding.
    let mut cfg = config(4);
    cfg.vectors.insert(
        crate::types::DEFAULT_VECTOR_NAME.to_string(),
        crate::types::VectorSpaceConfig::dense_typed(
            4,
            DistanceMetric::Cosine,
            crate::types::VectorDataType::F16,
        ),
    );
    let store = CollectionStore::create(&store_dir, "col_turbo", &cfg).unwrap();
    upsert_logged(&store, &point(1, 4));
    assert_eq!(store.count(), 1);
}

#[test]
fn test_create_existing_dir_conflicts() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_x");
    let _store = CollectionStore::create(&store_dir, "col_x", &config(4)).unwrap();
    let err = CollectionStore::create(&store_dir, "col_x", &config(4)).unwrap_err();
    assert!(matches!(err, VectorSearchError::CollectionAlreadyExists(_)));
}

/// `meta.bin` is the authority for capacity: a short `vectors.bin` is a crash
/// artifact of the grow sequence, not a reason to make the collection
/// permanently unopenable. The file is zero-extended and the WAL restores the
/// slots it still covers.
#[test]
fn test_short_vectors_file_is_repaired_on_open() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_c");
    let store = CollectionStore::create(&store_dir, "col_c", &config(4)).unwrap();
    upsert_logged(&store, &point(1, 4));
    let capacity = store.meta().slot_capacity;
    let data_dir = store.data_dir();
    drop(store);

    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(data_dir.join("segments/0000000000/vectors.bin"))
        .unwrap();
    file.set_len(16).unwrap();
    drop(file);

    let store = CollectionStore::open(&store_dir).expect("open must repair the length");
    assert_eq!(store.meta().slot_capacity, capacity);
    let len = std::fs::metadata(data_dir.join("segments/0000000000/vectors.bin"))
        .unwrap()
        .len();
    assert_eq!(len, capacity * 4 * 4);
    // The vector itself comes back from the WAL, which was still intact.
    assert!(store.get(&PointId::from(1u64)).unwrap().is_some());
}

/// A `vectors.bin` longer than the declared capacity is the other half of the
/// same crash window: the capacity from meta wins and the extra tail is
/// ignored instead of blocking startup.
#[test]
fn test_oversized_vectors_file_is_accepted() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_c2");
    let store = CollectionStore::create(&store_dir, "col_c2", &config(4)).unwrap();
    upsert_logged(&store, &point(1, 4));
    let capacity = store.meta().slot_capacity;
    let data_dir = store.data_dir();
    drop(store);

    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(data_dir.join("segments/0000000000/vectors.bin"))
        .unwrap();
    file.set_len(capacity * 4 * 4 + 4096).unwrap();
    drop(file);

    let store = CollectionStore::open(&store_dir).expect("open must tolerate the extra tail");
    assert_eq!(store.meta().slot_capacity, capacity);
    assert_eq!(store.count(), 1);
}

/// `max_points` is an admission contract: a write past the cap fails
/// before it is logged, leaves the live set untouched, and survives
/// reopen as the same cap on the same data.
#[test]
fn test_max_points_cap_rejects_write_and_keeps_data() {
    use crate::types::SearchQuery;

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_cap");
    let cfg = config(2).with_max_points(4);
    let store = CollectionStore::create(&store_dir, "col_cap", &cfg).unwrap();
    for id in 0..4u64 {
        upsert_logged(&store, &VectorPoint::new(id, vec![id as f32, 0.5]));
    }
    assert_eq!(store.count(), 4);

    let err = store
        .apply_ops(&[WalRecord::Upsert {
            point: WalPoint::from_point(&VectorPoint::new(4, vec![4.0, 0.5])).unwrap(),
        }])
        .unwrap_err();
    assert!(
        matches!(err, VectorSearchError::CapacityExceeded { .. }),
        "unexpected error: {err}"
    );
    assert_eq!(store.count(), 4, "rejected write must not allocate a slot");
    assert!(store.get(&PointId::Num(4)).unwrap().is_none());
    store.checkpoint().unwrap();

    // The rejected record must never have entered the log, so the cap
    // cannot poison a later open.
    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 4);
    assert_eq!(reopened.meta().max_points, Some(4));
    assert!(reopened.get(&PointId::Num(4)).unwrap().is_none());
    let err = reopened
        .apply_ops(&[WalRecord::Upsert {
            point: WalPoint::from_point(&VectorPoint::new(5, vec![5.0, 0.5])).unwrap(),
        }])
        .unwrap_err();
    assert!(matches!(err, VectorSearchError::CapacityExceeded { .. }));
    let hits = reopened
        .search(&SearchQuery::new(vec![3.0, 0.5], 4))
        .unwrap();
    assert_eq!(hits.len(), 4, "existing points must stay searchable");
}

/// Byte quotas are a second admission contract: a hard overuse fails with
/// `InsufficientSpace` before it is logged, a soft overuse warns and still
/// succeeds, and both survive reopen with the data intact. The estimate
/// already covers a full payload page, so tiny quotas trigger immediately.
#[test]
fn test_byte_quota_soft_warns_hard_rejects() {
    let dir = tempfile::tempdir().unwrap();
    let soft_dir = dir.path().join("col_quota_soft");
    let soft_cfg = config(2).with_soft_bytes(1);
    let soft_store = CollectionStore::create(&soft_dir, "col_quota_soft", &soft_cfg).unwrap();
    upsert_logged(&soft_store, &VectorPoint::new(0, vec![0.0, 0.5]));
    let status = soft_store.maintenance_status();
    assert_eq!(status.quota_soft_bytes, Some(1));
    assert_eq!(status.quota_hard_bytes, None);
    assert!(
        status.quota_soft_exceeded,
        "tiny soft quota must be crossed"
    );
    assert_eq!(soft_store.count(), 1);
    soft_store.checkpoint().unwrap();
    drop(soft_store);
    let reopened = CollectionStore::open(&soft_dir).unwrap();
    assert_eq!(reopened.meta().soft_bytes, Some(1));
    assert_eq!(reopened.count(), 1);
    let hard_dir = dir.path().join("col_quota_hard");
    let hard_cfg = config(2).with_max_bytes(1);
    let hard_store = CollectionStore::create(&hard_dir, "col_quota_hard", &hard_cfg).unwrap();
    let err = upsert_logged_result(&hard_store, &VectorPoint::new(0, vec![0.0, 0.5])).unwrap_err();
    assert!(
        matches!(err, VectorSearchError::InsufficientSpace { .. }),
        "unexpected error: {err}"
    );
    assert_eq!(hard_store.count(), 0);
    drop(hard_store);
    let reopened = CollectionStore::open(&hard_dir).unwrap();
    assert_eq!(reopened.meta().max_bytes, Some(1));
    assert_eq!(reopened.count(), 0);
}

/// A dense collection declared with F16 stores vectors at half precision:
/// the dtype tag is persisted in the segment header, quantization is applied
/// on write, and the original precision is not recoverable after reopen.
#[test]
fn test_f16_dtype_is_applied_and_persisted() {
    use crate::types::{VectorDataType, VectorSpaceConfig, DEFAULT_VECTOR_NAME};

    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_f16");
    let mut cfg = config(3);
    cfg.vectors.insert(
        DEFAULT_VECTOR_NAME.to_string(),
        VectorSpaceConfig::dense_typed(3, DistanceMetric::Cosine, VectorDataType::F16),
    );
    cfg.normalize();
    let store = CollectionStore::create(&store_dir, "col_f16", &cfg).unwrap();

    // A value f16 cannot represent exactly (0.1 -> 0.0999755859...).
    let original = [0.1f32, 0.2, 0.3];
    upsert_logged(&store, &VectorPoint::new(1u64, original.to_vec()));
    store.checkpoint().unwrap();

    // The dtype header is present in the segment directory.
    let data = data_dir(&store_dir);
    let header = crate::storage::segments::segment_dir(&data, 0)
        .join(crate::storage::vectors::VECTOR_DTYPE_FILE);
    assert!(header.exists(), "segment dtype header must be persisted");
    let meta: crate::storage::vectors::VectorDtypeMeta =
        crate::storage::snapshot::read_strict(&header)
            .unwrap()
            .unwrap();
    assert_eq!(meta.dtype, VectorDataType::F16);
    assert_eq!(
        store.data_arc().vectors.dtype_meta().dtype,
        VectorDataType::F16
    );
    drop(store);

    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(
        reopened.data_arc().vectors.dtype_meta().dtype,
        VectorDataType::F16
    );
    let got = reopened.get(&PointId::from(1u64)).unwrap().unwrap();
    let stored = got.vector();
    // The stored value differs from the f32 original (quantized) but matches
    // the exact f16 round-trip of it.
    assert!(
        (stored[0] - original[0]).abs() > 1e-8,
        "f16 write must lose f32 precision; got {}",
        stored[0]
    );
    let expected =
        crate::distance::dtype::f16_to_f32(crate::distance::dtype::f32_to_f16(original[0]));
    assert!(
        (stored[0] - expected).abs() < 1e-7,
        "stored {} != f16 {}",
        stored[0],
        expected
    );
}

/// A corrupt dtype header on a published generation is CorruptData, never a
/// silent downgrade to f32.
#[test]
fn test_corrupt_dtype_header_is_rejected() {
    use crate::types::{VectorDataType, VectorSpaceConfig, DEFAULT_VECTOR_NAME};

    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_f16_bad");
    let mut cfg = config(2);
    cfg.vectors.insert(
        DEFAULT_VECTOR_NAME.to_string(),
        VectorSpaceConfig::dense_typed(2, DistanceMetric::Cosine, VectorDataType::F16),
    );
    cfg.normalize();
    let store = CollectionStore::create(&store_dir, "col_f16_bad", &cfg).unwrap();
    upsert_logged(&store, &point(1, 2));
    store.checkpoint().unwrap();
    drop(store);

    let data = data_dir(&store_dir);
    let header = crate::storage::segments::segment_dir(&data, 0)
        .join(crate::storage::vectors::VECTOR_DTYPE_FILE);
    let mut bytes = std::fs::read(&header).unwrap();
    // Flip a byte in the serialized postcard body (after the 10-byte envelope).
    let idx = 10 + (bytes.len() - 10) - 1;
    bytes[idx] ^= 0xff;
    std::fs::write(&header, bytes).unwrap();

    assert!(
        CollectionStore::open(&store_dir).is_err(),
        "corrupt dtype header must be rejected"
    );
}
