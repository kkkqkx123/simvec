use super::*;

#[test]
fn test_payload_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_p");
    let store = CollectionStore::create(&store_dir, "col_p", &config(2)).unwrap();
    let mut payload = HashMap::new();
    payload.insert("color".to_string(), serde_json::json!("red"));
    payload.insert("size".to_string(), serde_json::json!(42));
    upsert_logged(&store, &point_with_payload(1, 2, payload.clone()));

    let got = store.get(&PointId::Num(1)).unwrap().unwrap();
    assert_eq!(got.payload, Some(payload.clone()));

    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    let got = reopened.get(&PointId::Num(1)).unwrap().unwrap();
    assert_eq!(got.payload, Some(payload));
}


#[test]
fn test_set_payload_fields_merges_and_reindexes_bitmap() {
    use crate::filter;
    use crate::types::{ConditionType, FilterCondition, VectorFilter};

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_pf");
    let store = CollectionStore::create(&store_dir, "col_pf", &config(2)).unwrap();
    let mut payload = HashMap::new();
    payload.insert("color".to_string(), serde_json::json!("red"));
    upsert_logged(&store, &point_with_payload(1, 2, payload));

    // Partial merge overwrites the given keys and preserves the rest.
    let fields: Payload = [
        ("color", serde_json::json!("blue")),
        ("size", serde_json::json!(7)),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    store.set_payload_fields(&PointId::Num(1), fields).unwrap();
    let got = store.get(&PointId::Num(1)).unwrap().unwrap();
    let got = got.payload.expect("payload present");
    assert_eq!(got.get("color"), Some(&serde_json::json!("blue")));
    assert_eq!(got.get("size"), Some(&serde_json::json!(7)));

    // The pre-filter bitmap must reflect the merged values so an
    // equality filter on the new value finds the slot and on the old
    // value no longer claims it.
    let make_filter = |value: &str| {
        VectorFilter::new().must(FilterCondition {
            field: "color".to_string(),
            condition: ConditionType::Match {
                value: value.to_string(),
            },
        })
    };
    let inner = store.inner.read();
    let blue = inner
        .filter_bitmap
        .build_mask(&make_filter("blue"))
        .expect("merged value is indexed");
    assert!(!blue.not_any());
    match inner.filter_bitmap.build_mask(&make_filter("red")) {
        None => {}
        Some(m) => assert!(!m.any()),
    }
    // Full filter evaluation agrees with the stored payload.
    let id = PointId::Num(1);
    assert!(filter::matches(&make_filter("blue"), &id, Some(&got)).unwrap());
    assert!(!filter::matches(&make_filter("red"), &id, Some(&got)).unwrap());
}


#[test]
fn test_set_payload_field_wal_replay_survives_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_r");
    let store = CollectionStore::create(&store_dir, "col_r", &config(2)).unwrap();
    upsert_logged(&store, &point(1, 2));
    store
        .set_payload_field(
            &PointId::Num(1),
            "env".to_string(),
            serde_json::json!("prod"),
        )
        .unwrap();
    drop(store);

    let reopened = CollectionStore::open(&store_dir).unwrap();
    let payload = reopened
        .get(&PointId::Num(1))
        .unwrap()
        .unwrap()
        .payload
        .expect("payload recreated by partial update");
    assert_eq!(payload.get("env"), Some(&serde_json::json!("prod")));
}


#[test]
fn test_payload_store_rebuilds_before_first_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_rebuild");
    let store = CollectionStore::create(&store_dir, "col_rebuild", &config(2)).unwrap();
    let mut payload = HashMap::new();
    payload.insert("k".to_string(), serde_json::json!("v"));
    upsert_logged(&store, &point_with_payload(7, 2, payload.clone()));
    let page = store
        .data_dir()
        .join("segments/0000000000/payloads_store/pages/page_0000.bin");
    assert!(page.exists());
    // Publish the derived pointer without advancing the generation: this is
    // the crash window where the page bytes may not be durable yet. The WAL
    // is still the authority, so destroying the page must not lose the point.
    {
        let guard = store.data_arc().payload_store.load_full();
        guard
            .as_ref()
            .as_ref()
            .unwrap()
            .persist_tracker_for_test()
            .unwrap();
    }
    std::fs::write(&page, b"").unwrap();
    drop(store);

    let reopened = CollectionStore::open(&store_dir).unwrap();
    let restored = reopened.get(&PointId::Num(7)).unwrap().unwrap();
    assert_eq!(
        restored.payload.unwrap().get("k"),
        Some(&serde_json::json!("v"))
    );
}


#[test]
fn test_search_payload_selector_projection() {
    use crate::types::{PayloadSelector, SearchQuery};

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col_sel");
    let store = CollectionStore::create(&store_dir, "col_sel", &config(2)).unwrap();
    let mut p = HashMap::new();
    p.insert("keep".to_string(), serde_json::json!("yes"));
    p.insert("drop".to_string(), serde_json::json!("gone"));
    upsert_logged(&store, &point_with_payload(1, 2, p.clone()));

    let query = SearchQuery::new(vec![0.5, 0.5], 5)
        .with_payload_selector(PayloadSelector::include(vec!["keep".to_string()]));
    let results = store.search(&query).unwrap();
    let payload = results[0].payload.as_ref().expect("payload present");
    assert_eq!(payload.len(), 1);
    assert_eq!(payload.get("keep"), Some(&serde_json::json!("yes")));

    // Selector building helpers merge into one selector.
    let mut sel = PayloadSelector::all();
    sel.include = Some(vec!["a".to_string()]);
    assert_eq!(sel.apply(&p).len(), 0, "missing field yields empty map");
}


/// Payload admission rejects the encoded value, not just the raw JSON.
#[test]
fn test_lz4_payload_size_checks_encoded_length() {
    use crate::types::{PayloadCompression, StorageConfig};

    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_lz4_limit");
    let storage = StorageConfig {
        payload_block_size: 64,
        payload_page_size: 128,
        payload_compression: PayloadCompression::Lz4,
        ..StorageConfig::default()
    };
    let store =
        CollectionStore::create_with_storage(&store_dir, "col_lz4_limit", &config(4), &storage)
            .unwrap();

    let mut seed = 0x1234_5678u32;
    let body: String = (0..300)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            char::from(b'!' + ((seed >> 24) % 90) as u8)
        })
        .collect();
    let mut payload = crate::types::Payload::new();
    payload.insert("body".to_string(), serde_json::json!(body));
    let err = store
        .apply_ops(&[WalRecord::Upsert {
            point: WalPoint::from_point(&point_with_payload(1, 4, payload)).unwrap(),
        }])
        .unwrap_err();
    assert!(
        err.to_string().contains("encoded payload"),
        "unexpected error: {err}"
    );
    assert_eq!(store.count(), 0, "a rejected write must not be logged");

    drop(store);
    let reopened =
        CollectionStore::open_with_storage(&store_dir, &StorageConfig::default()).unwrap();
    assert_eq!(reopened.count(), 0);
}


/// A batch whose merged payload grows past one page is rejected before the
/// WAL append, even when every individual field value would fit.
#[test]
fn test_batch_payload_merge_size_is_validated() {
    use crate::types::{Payload, PayloadCompression, StorageConfig};

    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_batch_payload_limit");
    let storage = StorageConfig {
        payload_block_size: 32,
        payload_page_size: 256,
        payload_compression: PayloadCompression::None,
        ..StorageConfig::default()
    };
    let store = CollectionStore::create_with_storage(
        &store_dir,
        "col_batch_payload_limit",
        &config(4),
        &storage,
    )
    .unwrap();
    upsert_logged(&store, &point(1, 4));

    let fields = Payload::from([
        ("first".to_string(), serde_json::json!("a".repeat(180))),
        ("second".to_string(), serde_json::json!("b".repeat(180))),
    ]);
    let err = store
        .set_payload_fields(&PointId::Num(1), fields)
        .unwrap_err();
    assert!(
        err.to_string().contains("encoded payload"),
        "unexpected error: {err}"
    );
    assert!(store
        .get(&PointId::Num(1))
        .unwrap()
        .unwrap()
        .payload
        .is_none());

    drop(store);
    let reopened =
        CollectionStore::open_with_storage(&store_dir, &StorageConfig::default()).unwrap();
    assert!(reopened
        .get(&PointId::Num(1))
        .unwrap()
        .unwrap()
        .payload
        .is_none());
}


/// LZ4-compressed payloads round-trip through checkpoint and reopen.
#[test]
fn test_lz4_payloads_round_trip_through_collection() {
    use crate::types::{PayloadCompression, StorageConfig};
    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col_lz4");
    let storage = StorageConfig {
        payload_compression: PayloadCompression::Lz4,
        ..StorageConfig::default()
    };
    let store =
        CollectionStore::create_with_storage(&store_dir, "col_lz4", &config(4), &storage).unwrap();
    let big = "payload-text ".repeat(300);
    let mut payload = crate::types::Payload::new();
    payload.insert("body".to_string(), serde_json::Value::String(big.clone()));
    payload.insert(
        "tag".to_string(),
        serde_json::Value::String("lz4".to_string()),
    );
    upsert_logged(&store, &point_with_payload(1, 4, payload));
    upsert_logged(&store, &point(2, 4));
    store.checkpoint().unwrap();
    drop(store);
    let reopened =
        CollectionStore::open_with_storage(&store_dir, &StorageConfig::default()).unwrap();
    let got = reopened.get(&PointId::Num(1)).unwrap().unwrap();
    let body = got.payload.as_ref().unwrap().get("body").unwrap();
    assert_eq!(body.as_str().unwrap(), &big);
    assert_eq!(reopened.count(), 2);
}

