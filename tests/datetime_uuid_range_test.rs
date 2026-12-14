//! End-to-end coverage for datetime and uuid range filters: indexed search
//! must agree with the no-index oracle (which runs the full filter only),
//! across checkpoint/reopen, including normalization-tolerant candidates
//! the post-filter removes.

use simvec::storage::{CollectionStore, WalPoint, WalRecord};
use simvec::types::{
    CollectionConfig, DistanceMetric, FilterCondition, PointId, RangeBound, RangeCondition,
    SearchQuery, VectorFilter, VectorPoint,
};

const DIM: usize = 4;
const UUID_A: &str = "550e8400-e29b-41d4-a716-446655440000";
const UUID_B: &str = "6ba7b810-9dad-11d1-80b4-00c04fd430c8";
const UUID_C: &str = "6ba7b811-9dad-11d1-80b4-00c04fd430c8";

fn unit(i: u64) -> Vec<f32> {
    let mut v = vec![0.0f32; DIM];
    v[(i as usize) % DIM] = 1.0;
    for (j, x) in v.iter_mut().enumerate() {
        if j != (i as usize) % DIM {
            *x = ((i as usize * 7 + j * 13) % 100) as f32 * 0.001;
        }
    }
    v
}

fn point(id: u64, at: Option<&str>, trace: Option<&str>) -> VectorPoint {
    let mut p = VectorPoint::new(id, unit(id));
    if let Some(at) = at {
        p = p.with_payload_kv("at", serde_json::json!(at));
    }
    if let Some(trace) = trace {
        p = p.with_payload_kv("trace", serde_json::json!(trace));
    }
    p
}

fn seed() -> Vec<VectorPoint> {
    vec![
        point(1, Some("2024-01-10T00:00:00Z"), Some(UUID_A)),
        point(
            2,
            Some("2024-06-15T12:00:00Z"),
            Some(&UUID_B.to_ascii_uppercase()),
        ),
        point(3, Some("2024-11-20T00:00:00Z"), Some(UUID_C)),
        point(4, Some("not a date"), Some("not a uuid")),
        point(5, None, None),
        point(6, Some("2024-01-10T00:00:00Z"), Some(UUID_A)),
    ]
}

fn upsert_batch(store: &CollectionStore, points: &[VectorPoint]) {
    let ops: Vec<WalRecord> = points
        .iter()
        .map(|p| WalRecord::Upsert {
            point: WalPoint::from_point(p).unwrap(),
        })
        .collect();
    store.apply_ops(&ops).unwrap();
}

fn open_collection(dir: &std::path::Path, indexed: bool) -> std::sync::Arc<CollectionStore> {
    let store = CollectionStore::create(
        dir,
        "col",
        &CollectionConfig::new(DIM, DistanceMetric::Cosine),
    )
    .unwrap();
    if indexed {
        use simvec::types::PayloadSchemaType;
        store
            .create_payload_index("at", PayloadSchemaType::Datetime)
            .unwrap();
        store
            .create_payload_index("trace", PayloadSchemaType::Uuid)
            .unwrap();
    }
    upsert_batch(&store, &seed());
    store
}

fn search_ids(store: &CollectionStore, filter: VectorFilter) -> Vec<PointId> {
    let query = SearchQuery::new(unit(1), 10).with_filter(filter);
    let mut ids: Vec<PointId> = store
        .search(&query)
        .unwrap()
        .into_iter()
        .map(|r| r.id)
        .collect();
    ids.sort();
    ids
}

fn datetime_range(gte: &str, lt: &str) -> VectorFilter {
    VectorFilter::new().must(FilterCondition::range(
        "at",
        RangeCondition::new()
            .gte_bound(RangeBound::datetime(gte).unwrap())
            .lt_bound(RangeBound::datetime(lt).unwrap()),
    ))
}

fn uuid_range(gte: &str, lte: &str) -> VectorFilter {
    VectorFilter::new().must(FilterCondition::range(
        "trace",
        RangeCondition::new()
            .gte_bound(RangeBound::uuid(gte).unwrap())
            .lte_bound(RangeBound::uuid(lte).unwrap()),
    ))
}

fn filters() -> Vec<(&'static str, VectorFilter)> {
    vec![
        (
            "dt-h1",
            datetime_range("2024-01-01T00:00:00Z", "2024-07-01T00:00:00Z"),
        ),
        (
            "dt-empty",
            datetime_range("2025-01-01T00:00:00Z", "2026-01-01T00:00:00Z"),
        ),
        (
            "dt-match-full",
            VectorFilter::new().must(FilterCondition::match_value("at", "2024-01-10T00:00:00Z")),
        ),
        (
            "dt-match-day",
            VectorFilter::new().must(FilterCondition::match_value("at", "2024-01-10")),
        ),
        ("uuid-ab", uuid_range(UUID_A, UUID_B)),
        (
            "uuid-all",
            uuid_range(
                "00000000-0000-0000-0000-000000000000",
                "ffffffff-ffff-ffff-ffff-ffffffffffff",
            ),
        ),
        (
            "uuid-match-plain",
            VectorFilter::new().must(FilterCondition::match_value("trace", UUID_C)),
        ),
        // Non-canonical spelling never string-matches; the index may still
        // propose the slot and the post-filter removes it.
        (
            "uuid-match-nohyphen",
            VectorFilter::new().must(FilterCondition::match_value(
                "trace",
                UUID_A.replace('-', "").as_str(),
            )),
        ),
        (
            "uuid-match-garbage",
            VectorFilter::new().must(FilterCondition::match_value("trace", "not a uuid")),
        ),
        (
            "open-range",
            VectorFilter::new().must(FilterCondition::range("at", RangeCondition::new())),
        ),
    ]
}

#[test]
fn typed_ranges_match_oracle_and_reopen() {
    let tmp = tempfile::tempdir().unwrap();
    let indexed = open_collection(&tmp.path().join("indexed"), true);
    let oracle = open_collection(&tmp.path().join("oracle"), false);

    for (name, filter) in filters() {
        assert_eq!(
            search_ids(&indexed, filter.clone()),
            search_ids(&oracle, filter),
            "filter {name}"
        );
    }
    // Expected witness for the headline query, not just oracle equality.
    let first_half = search_ids(
        &indexed,
        datetime_range("2024-01-01T00:00:00Z", "2024-07-01T00:00:00Z"),
    );
    assert_eq!(
        first_half,
        vec![PointId::Num(1), PointId::Num(2), PointId::Num(6)]
    );

    // Mixed kinds fail closed on both paths.
    let mixed = VectorFilter::new().must(FilterCondition::range(
        "at",
        RangeCondition::new()
            .gte(1.0)
            .lt_bound(RangeBound::datetime("2024-01-01T00:00:00Z").unwrap()),
    ));
    let query = SearchQuery::new(unit(1), 10).with_filter(mixed);
    assert!(indexed.search(&query).is_err());
    assert!(oracle.search(&query).is_err());

    // Checkpoint, reopen, and confirm the persisted typed postings agree.
    indexed.checkpoint().unwrap();
    let dir = tmp.path().join("indexed");
    drop(indexed);
    let reopened = CollectionStore::open(&dir).unwrap();
    for (name, filter) in filters() {
        assert_eq!(
            search_ids(&reopened, filter.clone()),
            search_ids(&oracle, filter),
            "reopened {name}"
        );
    }
    drop(oracle);
}
