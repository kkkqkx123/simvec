    use super::*;
    use serde_json::json;

    fn tiny() -> Payload {
        [("k".to_string(), json!("v"))].into_iter().collect()
    }

    #[test]
    fn test_cow_defers_reuse_until_checkpoint() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Tiny pages: 4 blocks of 64 bytes, so block reuse is observable.
        let config = StoreConfig {
            block_size: 64,
            page_size: 256,
            ..StoreConfig::default()
        };
        let store = PayloadStore::create(dir.path(), config).expect("create");
        let p = tiny();
        store.put(0, Some(&p)).unwrap();
        assert_eq!(store.bitmask.read().used_blocks(), 1);
        // Three overwrites without a checkpoint: each allocates fresh blocks
        // and none of the retired spans is reused in place.
        store.put(0, Some(&p)).unwrap();
        store.put(0, Some(&p)).unwrap();
        store.put(0, Some(&p)).unwrap();
        assert_eq!(store.pending_free.lock().len(), 3);
        assert_eq!(store.bitmask.read().used_blocks(), 4);
        // The checkpoint drains the retired spans back into the allocator.
        store.checkpoint().unwrap();
        assert!(store.pending_free.lock().is_empty());
        assert_eq!(store.bitmask.read().used_blocks(), 1);
        assert_eq!(store.get(0).unwrap().unwrap().get("k"), Some(&json!("v")));
    }

    #[test]
    fn test_cow_crash_between_tracker_and_bitmask_heals() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = PayloadStore::create(dir.path(), StoreConfig::default()).expect("create");
        let p = tiny();
        store.put(0, Some(&p)).unwrap();
        store.put(0, Some(&p)).unwrap();
        // Crash window: pages synced and tracker saved, but the retired
        // blocks never drained and the bitmask never persisted.
        store.pages.read().sync().unwrap();
        store
            .tracker
            .read()
            .save(&store.base_path, &store.config)
            .unwrap();
        drop(store);
        let reopened = PayloadStore::open(dir.path()).expect("open");
        // The live pointer validates; the retired span heals to free instead
        // of aliasing live data.
        assert_eq!(
            reopened.get(0).unwrap().unwrap().get("k"),
            Some(&json!("v"))
        );
        assert_eq!(reopened.bitmask.read().used_blocks(), 1);
    }
