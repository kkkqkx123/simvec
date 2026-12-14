//! Observability regression tests: search execution stats (`search_stats`),
//! metrics reset, error-category breakdowns, WAL byte reporting and the
//! engine-level process metrics.

use std::time::Duration;

use simvec::metrics::{Metrics, SearchPath};
use simvec::types::{CollectionConfig, DiskWatermark, DistanceMetric, VectorPoint};
use simvec::{HnswConfig, LocalVectorEngine, SearchQuery};

const DIM: usize = 8;

fn dense_config() -> CollectionConfig {
    CollectionConfig::new(DIM, DistanceMetric::Euclid).with_hnsw(HnswConfig {
        m: 8,
        ef_construct: 16,
        ef_search: 16,
        ..HnswConfig::default()
    })
}

fn point(id: usize) -> VectorPoint {
    let mut v = vec![0.0f32; DIM];
    v[id % DIM] = (id + 1) as f32;
    v[(id + 3) % DIM] = 1.0;
    VectorPoint::new(format!("p{id}"), v)
}

fn seeded_engine(path: &std::path::Path, n: usize) -> LocalVectorEngine {
    let engine = LocalVectorEngine::open(path).unwrap();
    engine.create_collection("col", &dense_config()).unwrap();
    engine
        .upsert_batch("col", &(0..n).map(point).collect::<Vec<_>>())
        .unwrap();
    engine
}

fn query() -> SearchQuery {
    SearchQuery::new(vec![1.0; DIM], 5)
}

#[test]
fn search_stats_reports_path_and_probe_counts() {
    let dir = tempfile::tempdir().unwrap();
    let engine = seeded_engine(&dir.path().join("vec"), 60);

    // No published graph yet: the query is served by exact scan.
    let stats = engine.search_stats("col", &query()).unwrap();
    assert_eq!(stats.path, "exact");
    assert_eq!(stats.k, 5);
    assert!(stats.results > 0);
    assert!(stats.candidates_visited.is_none());

    // Publish the HNSW graph; the same query now takes the ANN path and
    // reports probe counts.
    assert!(engine.build_index("col").unwrap());
    let stats = engine.search_stats("col", &query()).unwrap();
    assert_eq!(stats.path, "hnsw");
    let visited = stats.candidates_visited.expect("hnsw reports probe counts");
    assert!(visited > 0);
    assert!(stats.candidates_decoded.expect("probe counts") > 0);

    // The cumulative probe counters moved with the query.
    let snapshot = engine.collection_metrics("col").unwrap();
    assert!(snapshot.search_candidates_visited >= visited);
    assert!(snapshot.search_hnsw >= 1);
    assert!(snapshot.search_exact >= 1);
}

#[test]
fn reset_collection_metrics_restarts_the_window() {
    let dir = tempfile::tempdir().unwrap();
    let engine = seeded_engine(&dir.path().join("vec"), 10);
    engine.search("col", &query()).unwrap();
    let before = engine.collection_metrics("col").unwrap();
    assert!(before.search_total >= 1);
    assert!(before.txns_applied >= 1);

    engine.reset_collection_metrics("col").unwrap();
    let after = engine.collection_metrics("col").unwrap();
    assert_eq!(after.search_total, 0);
    assert_eq!(after.txns_applied, 0);
    assert_eq!(after.search.count, 0);
    assert_eq!(after.search.min_nanos, None);
    assert_eq!(after.search.max_nanos, None);
    // Trailing windows restart alongside the cumulative counters.
    assert_eq!(after.search_window.summary.count, 0);
    assert_eq!(after.apply_txn_window.summary.count, 0);
}

#[test]
fn trailing_windows_track_recent_searches() {
    let dir = tempfile::tempdir().unwrap();
    let engine = seeded_engine(&dir.path().join("vec"), 5);
    engine.search("col", &query()).unwrap();
    engine.search("col", &query()).unwrap();
    let snapshot = engine.collection_metrics("col").unwrap();
    // Default window is 300 s; both searches fall inside it.
    assert_eq!(snapshot.search_window.window_ms, 300_000);
    assert_eq!(snapshot.search_window.summary.count, 2);
    assert!(snapshot.search_window.summary.max_nanos.is_some());
    // The mutation window saw the seeding transaction(s).
    assert!(snapshot.apply_txn_window.summary.count >= 1);
}

#[test]
fn named_fused_search_stats_count_one_query() {
    use simvec::types::{IndexConfig, VectorData, VectorSpaceConfig};
    use std::collections::BTreeMap;

    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    let spaces = BTreeMap::from([
        (
            "a".to_string(),
            VectorSpaceConfig::dense(DIM, DistanceMetric::Cosine).with_index(IndexConfig::Flat),
        ),
        (
            "b".to_string(),
            VectorSpaceConfig::dense(DIM, DistanceMetric::Cosine).with_index(IndexConfig::Flat),
        ),
    ]);
    engine
        .create_collection("c", &CollectionConfig::with_named(spaces))
        .unwrap();
    let points: Vec<VectorPoint> = (0..5u64)
        .map(|i| {
            let v = vec![0.1 * i as f32; DIM];
            VectorPoint::with_named(i, "a", VectorData::dense(v.clone()))
                .with_named_vector("b", VectorData::dense(v))
        })
        .collect();
    engine.upsert_batch("c", &points).unwrap();
    engine.reset_collection_metrics("c").unwrap();

    let query = SearchQuery::with_named("a", VectorData::dense(vec![1.0; DIM]), 3)
        .with_named_vector("b", VectorData::dense(vec![0.5; DIM]));
    let stats = engine.search_stats("c", &query).unwrap();
    assert_eq!(stats.path, "exact");
    assert_eq!(stats.k, 3);
    assert!(stats.results > 0);

    let snapshot = engine.collection_metrics("c").unwrap();
    assert_eq!(
        snapshot.search_total, 1,
        "a fused query is one query, not one per space plus one fused pass"
    );
    assert_eq!(snapshot.search_exact, 1);
}

#[test]
fn error_breakdowns_classify_failures() {
    let dir = tempfile::tempdir().unwrap();
    let engine = seeded_engine(&dir.path().join("vec"), 5);

    // Wrong dimension: an InvalidConfig-category search failure.
    let bad = SearchQuery::new(vec![1.0; DIM + 1], 5);
    assert!(engine.search("col", &bad).is_err());
    let snapshot = engine.collection_metrics("col").unwrap();
    assert_eq!(snapshot.search_errors, 1);
    assert_eq!(snapshot.search_errors_by_kind.invalid_config, 1);
    assert_eq!(snapshot.search_errors_by_kind.other, 0);
}

#[test]
fn maintenance_status_reports_wal_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let engine = seeded_engine(&dir.path().join("vec"), 10);
    let status = engine.maintenance_status("col").unwrap();
    assert!(status.wal_bytes > 0);
    assert!(status.healthy);
}

#[test]
fn process_metrics_report_queue_and_faults() {
    let dir = tempfile::tempdir().unwrap();
    let engine = seeded_engine(&dir.path().join("vec"), 5);
    let process = engine.process_metrics();
    assert_eq!(process.maintenance_jobs_pending, 0);
    if cfg!(target_os = "linux") {
        assert!(process.page_faults_minor.is_some());
        assert!(process.page_faults_major.is_some());
    }
    if cfg!(unix) {
        let disk = process.disk.expect("unix reports disk usage");
        assert!(disk.total_bytes > 0);
        assert!(disk.used_ratio >= 0.0 && disk.used_ratio <= 1.0);
        assert!(matches!(
            disk.watermark,
            DiskWatermark::Ok | DiskWatermark::Soft | DiskWatermark::Hard
        ));
    } else {
        assert!(process.disk.is_none());
    }
}

#[test]
fn latency_summary_min_max_track_observations() {
    let m = Metrics::default();
    m.record_search(SearchPath::Exact, false, 1, Duration::from_micros(7));
    m.record_search(SearchPath::Exact, false, 1, Duration::from_micros(3));
    let s = m.snapshot();
    assert_eq!(s.search.min_nanos, Some(3_000));
    assert_eq!(s.search.max_nanos, Some(7_000));
}

#[test]
fn named_ann_queries_attribute_to_the_hnsw_path() {
    use simvec::types::{IndexConfig, VectorData, VectorSpaceConfig};
    use std::collections::BTreeMap;

    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    let space = VectorSpaceConfig::dense(DIM, DistanceMetric::Cosine).with_index(
        IndexConfig::Hnsw(HnswConfig {
            m: 8,
            ef_construct: 32,
            ef_search: 32,
            ..HnswConfig::default()
        }),
    );
    engine
        .create_collection(
            "c",
            &CollectionConfig::with_named(BTreeMap::from([("v".to_string(), space)])),
        )
        .unwrap();
    let points: Vec<VectorPoint> = (0..1500u64)
        .map(|i| {
            let mut v = vec![0.0f32; DIM];
            v[(i % DIM as u64) as usize] = (i + 1) as f32;
            VectorPoint::with_named(i, "v", VectorData::dense(v))
        })
        .collect();
    engine.upsert_batch("c", &points).unwrap();
    // Compaction only stages a new generation (and thus publishes the graph)
    // when there is garbage to reclaim: delete a slice first.
    for id in [0u64, 1, 2, 3, 4] {
        engine
            .delete("c", &simvec::types::PointId::from(id.to_string()))
            .unwrap();
    }
    engine.compact_collection("c").unwrap();
    let status = engine.maintenance_status("c").unwrap();
    let space = status.by_space.get("v").expect("dense space status");
    assert!(
        space.ann_trained,
        "compact must publish the graph: {space:?}"
    );
    let snapshot = engine.collection_metrics("c").unwrap();
    assert!(
        snapshot.compactions >= 1,
        "named compaction must be counted"
    );
    assert!(
        snapshot.hnsw_builds >= 1,
        "a published named graph must have a recorded build"
    );

    let query = SearchQuery::with_named("v", VectorData::dense(vec![1.0; DIM]), 5);
    let stats = engine.search_stats("c", &query).unwrap();
    assert_eq!(
        stats.path, "hnsw",
        "named ANN serving must not read as exact"
    );
    let snapshot = engine.collection_metrics("c").unwrap();
    assert!(snapshot.search_hnsw >= 1);
}
