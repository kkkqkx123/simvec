    use super::*;
    use serde_json::json;

    fn temp_store() -> (PayloadStore, tempfile::TempDir) {
        let dir = tempfile::tempdir().expect("tempdir");
        let store =
            PayloadStore::create(dir.path(), StoreConfig::default()).expect("create payload store");
        (store, dir)
    }

    fn payload(kv: &[(&str, serde_json::Value)]) -> Payload {
        kv.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
    }

    #[test]
    fn test_put_and_get() {
        let (store, _dir) = temp_store();
        let p = payload(&[("color", json!("red")), ("size", json!(42))]);
        store.put(0, Some(&p)).unwrap();
        let got = store.get(0).unwrap().unwrap();
        assert_eq!(got.get("color"), Some(&json!("red")));
        assert_eq!(got.get("size"), Some(&json!(42)));
    }

    #[test]
    fn test_overwrite() {
        let (store, _dir) = temp_store();
        store.put(0, Some(&payload(&[("a", json!(1))]))).unwrap();
        store.put(0, Some(&payload(&[("b", json!(2))]))).unwrap();
        let got = store.get(0).unwrap().unwrap();
        assert!(!got.contains_key("a"));
        assert_eq!(got.get("b"), Some(&json!(2)));
    }

    #[test]
    fn test_delete_slot() {
        let (store, _dir) = temp_store();
        store.put(0, Some(&payload(&[("x", json!(1))]))).unwrap();
        store.put(0, None).unwrap();
        assert!(store.get(0).unwrap().is_none());
    }

    #[test]
    fn test_delete_keys() {
        let (store, _dir) = temp_store();
        store
            .put(
                0,
                Some(&payload(&[
                    ("a", json!(1)),
                    ("b", json!(2)),
                    ("c", json!(3)),
                ])),
            )
            .unwrap();
        store.delete_keys_at(0, &["b", "c"], 0).unwrap();
        let got = store.get(0).unwrap().unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got.get("a"), Some(&json!(1)));
    }

    #[test]
    fn test_multiple_slots() {
        let (store, _dir) = temp_store();
        for i in 0..100u32 {
            store.put(i, Some(&payload(&[("id", json!(i))]))).unwrap();
        }
        for i in 0..100u32 {
            let got = store.get(i).unwrap().unwrap();
            assert_eq!(got.get("id"), Some(&json!(i)));
        }
    }

    #[test]
    fn test_large_payload() {
        let (store, _dir) = temp_store();
        let big_value = "x".repeat(10_000);
        store
            .put(0, Some(&payload(&[("data", json!(big_value.clone()))])))
            .unwrap();
        let got = store.get(0).unwrap().unwrap();
        assert_eq!(got.get("data").unwrap().as_str().unwrap(), &big_value);
    }

    #[test]
    fn test_merge_creates_and_updates() {
        let (store, _dir) = temp_store();
        // A merge on an empty slot creates the payload.
        store.merge_at(0, [("a".to_string(), json!(1))], 0).unwrap();
        assert_eq!(store.get(0).unwrap().unwrap().get("a"), Some(&json!(1)));
        // Merging preserves the other keys and overwrites only given ones.
        store
            .merge_at(
                0,
                [
                    ("b".to_string(), json!("x")),
                    ("a".to_string(), json!(true)),
                ],
                0,
            )
            .unwrap();
        let got = store.get(0).unwrap().unwrap();
        assert_eq!(got.get("a"), Some(&json!(true)));
        assert_eq!(got.get("b"), Some(&json!("x")));
    }

    #[test]
    fn test_put_leaves_tracker_on_disk_stale_until_checkpoint() {
        let dir = tempfile::tempdir().expect("tempdir");
        {
            let store = PayloadStore::create(dir.path(), StoreConfig::default()).expect("create");
            // A burst of writes must not rewrite the whole pointer table per
            // point (the quadratic behavior that used to stall the engine).
            for i in 0..200u32 {
                store.put(i, Some(&payload(&[("id", json!(i))]))).unwrap();
            }
            // On-disk tracker is untouched: replay from WAL is the recovery
            // path, so per-point persistence is unnecessary.
            let persisted =
                Tracker::open_base(dir.path(), &store.config).expect("open persisted tracker");
            assert!(persisted.get(199).is_none());
            // The journal carries the same changes without rewriting the
            // whole pointer table on every write.
            let recovered = Tracker::open(dir.path(), &store.config).expect("replay journal");
            assert!(recovered.get(199).is_some());

            store.checkpoint().unwrap();
            let persisted =
                Tracker::open_base(dir.path(), &store.config).expect("open persisted tracker");
            assert_eq!(
                persisted.get(199).expect("slot 199 persisted"),
                store.tracker.read().get(199).expect("slot 199 in memory"),
            );
            let journal = dir.path().join("tracker.journal.bin");
            let journal_len = std::fs::metadata(&journal).map(|m| m.len()).unwrap();
            assert_eq!(journal_len, 0, "checkpoint must clear the journal");
        }
        {
            let store = PayloadStore::open(dir.path()).expect("open");
            for i in 0..200u32 {
                let got = store.get(i).unwrap().unwrap();
                assert_eq!(got.get("id"), Some(&json!(i)));
            }
        }
    }

    #[test]
    fn test_put_then_checkpoint_survives_reopen() {
        let dir = tempfile::tempdir().expect("tempdir");
        const SLOTS: u32 = 64;
        {
            let store = PayloadStore::create(dir.path(), StoreConfig::default()).expect("create");
            for i in 0..SLOTS {
                store.put(i, Some(&payload(&[("id", json!(i))]))).unwrap();
            }
            store.checkpoint().unwrap();
        }
        {
            // The checkpoint persists the data pages and the pointer table, so
            // reopening the store on its own still yields every write.
            let store = PayloadStore::open(dir.path()).expect("open");
            for i in 0..SLOTS {
                let got = store
                    .get(i)
                    .unwrap()
                    .unwrap_or_else(|| panic!("slot {i} lost"));
                assert_eq!(got.get("id"), Some(&json!(i)));
            }
        }
    }

    #[test]
    fn test_payload_checksum_detects_bit_rot() {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = StoreConfig::default();
        let pointer;
        {
            let store = PayloadStore::create(dir.path(), config.clone()).expect("create");
            store.put(0, Some(&payload(&[("x", json!(1))]))).unwrap();
            store.checkpoint().unwrap();
            pointer = store.tracker.read().get(0).unwrap();
        }
        let page = dir
            .path()
            .join("pages")
            .join(format!("page_{:04}.bin", pointer.page_id));
        let mut bytes = std::fs::read(&page).unwrap();
        let offset = pointer.block_offset as usize * config.block_size + PAYLOAD_HEADER_LEN;
        bytes[offset] ^= 0x01;
        std::fs::write(&page, bytes).unwrap();

        let err = PayloadStore::open(dir.path())
            .err()
            .expect("corrupt payload store must fail to open");
        assert!(
            err.to_string().contains("checksum"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_checkpoint_persists_overwrite_and_delete() {
        let dir = tempfile::tempdir().expect("tempdir");
        {
            let store = PayloadStore::create(dir.path(), StoreConfig::default()).expect("create");
            for i in 0..8u32 {
                store.put(i, Some(&payload(&[("id", json!(i))]))).unwrap();
            }
            store.checkpoint().unwrap();
            // Overwrite one slot, free another, then persist the new state.
            store
                .put(0, Some(&payload(&[("id", json!("zero"))])))
                .unwrap();
            store.put(3, None).unwrap();
            store.checkpoint().unwrap();
        }
        {
            let store = PayloadStore::open(dir.path()).expect("open");
            assert_eq!(
                store.get(0).unwrap().unwrap().get("id"),
                Some(&json!("zero"))
            );
            assert!(store.get(3).unwrap().is_none(), "freed slot stays free");
            // The bitmask persisted at the checkpoint made those blocks
            // reusable after reopen.
            store
                .put(3, Some(&payload(&[("id", json!("three"))])))
                .unwrap();
            assert_eq!(
                store.get(3).unwrap().unwrap().get("id"),
                Some(&json!("three"))
            );
        }
    }

    #[test]
    fn test_reopen() {
        let dir = tempfile::tempdir().expect("tempdir");
        {
            let store = PayloadStore::create(dir.path(), StoreConfig::default()).expect("create");
            store.put(0, Some(&payload(&[("x", json!(1))]))).unwrap();
            store.put(1, Some(&payload(&[("y", json!(2))]))).unwrap();
            store.checkpoint().unwrap();
        }
        {
            let store = PayloadStore::open(dir.path()).expect("open");
            assert_eq!(store.get(0).unwrap().unwrap().get("x"), Some(&json!(1)));
            assert_eq!(store.get(1).unwrap().unwrap().get("y"), Some(&json!(2)));
        }
    }

    #[test]
    fn test_reuse_freed_blocks() {
        let (store, _dir) = temp_store();
        // Write to slot 0, delete, write to slot 1 — slot 1 should reuse freed blocks.
        store.put(0, Some(&payload(&[("a", json!(1))]))).unwrap();
        store.put(0, None).unwrap();
        store.put(1, Some(&payload(&[("b", json!(2))]))).unwrap();
        assert_eq!(store.get(1).unwrap().unwrap().get("b"), Some(&json!(2)));
    }

    #[test]
    fn test_lz4_round_trip_and_reopen() {
        use crate::types::PayloadCompression as C;
        let dir = tempfile::tempdir().expect("tempdir");
        let config = StoreConfig {
            compression: C::Lz4,
            ..StoreConfig::default()
        };
        let big = "x".repeat(4_000);
        let value = payload(&[("data", json!(big.clone())), ("n", json!(7))]);
        {
            let store = PayloadStore::create(dir.path(), config.clone()).expect("create");
            store.put(0, Some(&value)).unwrap();
            store.put(1, Some(&payload(&[("k", json!("v"))]))).unwrap();
            store.checkpoint().unwrap();
            // The codec byte is present and the CRC covers it.
            let pointer = store.tracker.read().get(0).unwrap();
            let raw = store
                .pages
                .read()
                .read_value(&pointer, &store.config)
                .unwrap();
            assert_eq!(raw[4], CODEC_LZ4, "lz4 values carry the codec byte");
        }
        {
            let store = PayloadStore::open(dir.path()).expect("open");
            let got = store.get(0).unwrap().unwrap();
            assert_eq!(got.get("data").unwrap().as_str().unwrap(), &big);
            assert_eq!(got.get("n"), Some(&json!(7)));
        }
    }

    #[test]
    fn test_missing_codec_is_rejected() {
        let json = serde_json::to_vec(&payload(&[("legacy", json!(true))])).unwrap();
        let mut blob = Vec::with_capacity(PAYLOAD_CRC_LEN + json.len());
        blob.extend_from_slice(&crate::checksum::hash(&json).to_le_bytes());
        blob.extend_from_slice(&json);
        assert!(decode_payload_json(&blob).is_err());
    }

    #[test]
    fn test_codec_bit_rot_is_rejected_before_decode() {
        let json = serde_json::to_vec(&payload(&[("x", json!(1))])).unwrap();
        let mut framed = encode_payload_value(&json, crate::types::PayloadCompression::None);
        // Flip a JSON byte; the CRC over codec+data must fail first.
        let last = framed.len() - 1;
        framed[last] ^= 0x01;
        assert!(decode_payload_json(&framed).is_err());
    }
