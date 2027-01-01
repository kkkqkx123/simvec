//! C-B sparse-layout compaction with ANN indexes (HNSW and IVF).
//!
//! `CollectionStore` with a small `segment_slots` lets a handful of points
//! span several physical segments. Deleting every point of the low segments
//! makes them victims with no surviving row, so compaction leaves holes in
//! the slot address space. The index staging/loading path must publish graphs
//! only over rows that exist and still return the exact-scan ground truth
//! before and after reopen.

use std::collections::{HashMap, HashSet};

use simvec::storage::{CollectionStore, WalPoint, WalRecord};
use simvec::types::{
    CollectionConfig, DistanceMetric, HnswConfig, IvfConfig, PointId, SearchQuery, VectorPoint,
};

const DIM: usize = 8;
const SEGMENT_SLOTS: u32 = 8;

fn hnsw_config() -> HnswConfig {
    HnswConfig {
        m: 4,
        ef_construct: 8,
        ef_search: 16,
        ..HnswConfig::default()
    }
}

fn ivf_config() -> IvfConfig {
    IvfConfig {
        lists: Some(4),
        min_build_points: 1,
        sample_limit: 64,
        kmeans_max_iter: 5,
        drift_threshold: 10.0,
        drift_check_interval: u64::MAX,
        default_nprobe: 4,
        auto_promotion: false,
        max_probes: None,
    }
}

/// Two well-separated clusters with unique coordinates (no distance ties).
fn points(n: u64) -> Vec<VectorPoint> {
    let mut out = Vec::new();
    for id in 1..=n {
        let mut v = if id % 2 == 0 {
            [50.0f32; DIM]
        } else {
            [0.0f32; DIM]
        };
        for (d, value) in v.iter_mut().enumerate() {
            *value += (id as f32) * 0.01 + (d as f32) * 0.001;
        }
        let mut payload = HashMap::new();
        payload.insert("tag".to_string(), serde_json::json!(format!("p{id}")));
        out.push(VectorPoint::new(id, v.to_vec()).with_payload(payload));
    }
    out
}

fn upsert(store: &CollectionStore, point: &VectorPoint) {
    store
        .apply_ops(&[WalRecord::Upsert {
            point: WalPoint::from_point(point).unwrap(),
        }])
        .unwrap();
}

fn delete(store: &CollectionStore, id: u64) {
    store
        .apply_ops(&[WalRecord::Delete {
            point_id: PointId::from(id).to_string(),
        }])
        .unwrap();
}

/// Brute-force ground truth: ids ordered by (distance, id).
fn ground_truth(live: &[VectorPoint], query: &[f32], k: usize) -> Vec<String> {
    let mut scored: Vec<(f32, String)> = live
        .iter()
        .map(|p| {
            let d: f32 = p
                .vector()
                .iter()
                .zip(query.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum();
            (d, p.id.to_string())
        })
        .collect();
    scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then_with(|| a.1.cmp(&b.1)));
    scored.into_iter().take(k).map(|(_, id)| id).collect()
}

fn result_ids(store: &CollectionStore, query: &[f32], k: usize) -> Vec<String> {
    store
        .search(&SearchQuery::new(query.to_vec(), k))
        .unwrap()
        .into_iter()
        .map(|hit| hit.id.to_string())
        .collect()
}

fn run_case(config: CollectionConfig, expect_holes: usize) {
    let tmp = tempfile::tempdir().unwrap();
    let store_dir = tmp.path().join("col");
    let store =
        CollectionStore::create_with_segment_slots(&store_dir, "col", &config, SEGMENT_SLOTS)
            .unwrap();
    let all = points(48);
    for p in &all {
        upsert(&store, p);
    }
    assert!(store.build_index().unwrap(), "fixture must publish an ANN index");
    store.checkpoint().unwrap();

    // Kill every row of the lowest segments: victims with zero survivors left
    // become holes; the tail (ids 41..=48) is re-packed into the topmost used
    // victim start, which is where the surviving rows must stay searchable.
    for id in 1..=32u64 {
        delete(&store, id);
    }
    store.checkpoint().unwrap();
    let quota_before_compact = store.quota_used_bytes();
    assert_eq!(store.compact().unwrap(), 16);
    assert!(
        store.quota_used_bytes() < quota_before_compact,
        "sparse compaction must lower the byte estimate ({} -> {})",
        quota_before_compact,
        store.quota_used_bytes()
    );

    let meta = store.meta();
    assert_eq!(meta.live_count, 16);
    assert_eq!(meta.live_count + meta.tombstone_count, meta.next_slot);
    let gen = store.data_dir();
    let existing = std::fs::read_dir(gen.join("segments"))
        .unwrap()
        .flatten()
        .count();
    assert_eq!(
        existing, expect_holes,
        "fixture must produce a sparse segment set (found {existing} segment dirs)"
    );

    let live: Vec<VectorPoint> = all
        .iter()
        .filter(|p| (33..=48).contains(&p.id.to_string().parse::<u64>().unwrap()))
        .cloned()
        .collect();
    assert_eq!(live.len(), 16);

    for query in [vec![0.0f32; DIM], vec![50.0f32; DIM], vec![1.234f32; DIM]] {
        let want = ground_truth(&live, &query, 5);
        let got = result_ids(&store, &query, 5);
        assert_eq!(got, want, "compacted sparse generation must answer like exact scan");
    }

    // Reopen: the loader re-derives cold views, HNSW group coverage and the
    // IVF lists from the sparse files.
    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 16);
    let live_ids: HashSet<String> = live.iter().map(|p| p.id.to_string()).collect();
    for query in [vec![0.0f32; DIM], vec![50.0f32; DIM], vec![1.234f32; DIM]] {
        let want = ground_truth(&live, &query, 5);
        let got = result_ids(&reopened, &query, 5);
        assert_eq!(got, want, "reopened sparse generation must answer like exact scan");
        for id in &got {
            assert!(live_ids.contains(id), "deleted row {id} must never surface");
        }
    }
    for id in 1..=32u64 {
        assert!(reopened.get(&PointId::from(id)).unwrap().is_none());
    }
    for id in 33..=48u64 {
        let got = reopened.get(&PointId::from(id)).unwrap().expect("live row");
        assert_eq!(
            got.payload.unwrap().get("tag"),
            Some(&serde_json::json!(format!("p{id}")))
        );
    }

    // A second compaction over the sparse generation followed by new writes
    // and a reopen keeps everything consistent.
    delete(&reopened, 33);
    reopened.checkpoint().unwrap();
    assert_eq!(reopened.compact().unwrap(), 15);
    upsert(&reopened, &all[0]);
    assert_eq!(reopened.count(), 16);
    drop(reopened);
    let again = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(again.count(), 16);
    let got = again.get(&PointId::from(1u64)).unwrap().unwrap();
    assert_eq!(got.payload.unwrap().get("tag"), Some(&serde_json::json!("p1")));
    assert!(again.get(&PointId::from(33u64)).unwrap().is_none());
}

// 48 rows / 8 slots = six full segments {0, 8, 16, 24, 32, 40}. Deleting
// 1..=32 kills segments 0/8/16/24 outright; the tail (41..=48) is the highest
// victim start and re-packs in place, and clean segment 32 (rows 33..=40)
// keeps its files. The sparse generation therefore exists at exactly
// {32, 40}: four hole starts (0/8/16/24) carry dead address space only.
const SPARSE_SEGMENTS: usize = 2;

#[test]
fn sparse_compaction_with_hnsw_index() {
    run_case(
        CollectionConfig::new(DIM, DistanceMetric::Euclid).with_hnsw(hnsw_config()),
        SPARSE_SEGMENTS,
    );
}

#[test]
fn sparse_compaction_with_ivf_index() {
    run_case(
        CollectionConfig::new(DIM, DistanceMetric::Euclid).with_ivf(ivf_config()),
        SPARSE_SEGMENTS,
    );
}
