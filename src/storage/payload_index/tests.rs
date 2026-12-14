use super::*;
use crate::types::{GeoPoint, GeoRadius, MinShouldCondition, RangeCondition, ValuesCountCondition};
use serde_json::json;

fn manager() -> PayloadIndexManager {
    let mut m = PayloadIndexManager::new();
    m.declare("tag", PayloadSchemaType::Keyword, 4).unwrap();
    m.declare("size", PayloadSchemaType::Integer, 4).unwrap();
    for (slot, tag, size) in [(0, "red", 1), (1, "blue", 2), (2, "red", 2)] {
        let mut payload = Payload::new();
        payload.insert("tag".to_string(), json!(tag));
        payload.insert("size".to_string(), json!(size));
        m.register_slot(slot, Some(&payload));
    }
    m
}

#[test]
fn cardinality_is_exact_with_mask_and_unknown_without() {
    let m = manager();
    // Indexed "tag=red" matches two of four slots -> exact [2, 2].
    let filter = VectorFilter::new().must(FilterCondition::match_value("tag", "red"));
    let plan = m.plan_filter_with_ids(&filter, 4, None);
    assert_eq!(plan.cardinality, Cardinality::exact(2));
    assert_eq!(plan.cardinality_max(), 2);

    // An unindexed field cannot be accelerated -> unknown [0, 4].
    let filter = VectorFilter::new().must(FilterCondition::match_value("nope", "x"));
    let plan = m.plan_filter_with_ids(&filter, 4, None);
    assert_eq!(plan.cardinality, Cardinality::unknown(4));
    assert_eq!(plan.cardinality_max(), 4);
}

#[test]
fn must_not_excludes_indexed_matches() {
    let m = manager();
    let filter = VectorFilter::new().must_not(FilterCondition::match_value("tag", "red"));
    let mask = m
        .plan_filter_with_ids(&filter, 4, None)
        .pre_mask
        .expect("accelerated");
    assert!(!mask[0] && mask[1] && !mask[2] && mask[3]);
}

#[test]
fn should_unions_indexed_conditions() {
    let m = manager();
    let mut filter = VectorFilter::new();
    filter = filter.should(FilterCondition::match_value("tag", "red"));
    filter = filter.should(FilterCondition::match_value("tag", "blue"));
    let mask = m
        .plan_filter_with_ids(&filter, 4, None)
        .pre_mask
        .expect("accelerated");
    assert!(mask[0] && mask[1] && mask[2] && !mask[3]);
}

#[test]
fn min_should_keeps_slots_with_enough_matches() {
    let m = manager();
    let filter = VectorFilter {
        must: None,
        must_not: None,
        should: None,
        min_should: Some(MinShouldCondition {
            conditions: vec![
                FilterCondition::match_value("tag", "red"),
                FilterCondition::match_value("size", "2"),
            ],
            min_count: 2,
        }),
    };
    let mask = m
        .plan_filter_with_ids(&filter, 4, None)
        .pre_mask
        .expect("accelerated");
    assert!(!mask[0] && !mask[1] && mask[2] && !mask[3]);
}

#[test]
fn unindexed_should_clause_disables_narrowing() {
    let m = manager();
    let mut filter = VectorFilter::new();
    filter = filter.should(FilterCondition::match_value("tag", "red"));
    filter = filter.should(FilterCondition::match_value("ghost", "x"));
    assert!(m.plan_filter_with_ids(&filter, 4, None).pre_mask.is_none());
}

#[test]
fn checkpointed_postings_roundtrip() {
    let mut m = manager();
    m.register_slot(
        3,
        Some(&Payload::from([
            ("tag".to_string(), json!("green")),
            ("size".to_string(), json!(7)),
        ])),
    );
    let saved = m.export(11, 21);
    let mut opened = PayloadIndexManager::new();
    opened
        .declare("tag", PayloadSchemaType::Keyword, 4)
        .unwrap();
    opened
        .declare("size", PayloadSchemaType::Integer, 4)
        .unwrap();
    assert!(opened.restore(saved.clone(), 11, 21));
    let filter = VectorFilter::new()
        .must(FilterCondition::match_value("tag", "red"))
        .must(FilterCondition::range(
            "size",
            RangeCondition::new().gte(2.0),
        ));
    assert_eq!(
        m.plan_filter_with_ids(&filter, 4, None).pre_mask,
        opened.plan_filter_with_ids(&filter, 4, None).pre_mask
    );

    // A file from another generation / lsn must not be adopted.
    let mut stale = PayloadIndexManager::new();
    stale.declare("tag", PayloadSchemaType::Keyword, 4).unwrap();
    stale
        .declare("size", PayloadSchemaType::Integer, 4)
        .unwrap();
    assert!(!stale.restore(saved, 12, 21));
}

#[test]
fn text_geo_and_shape_indexes_answer_mixed_filters() {
    let mut m = PayloadIndexManager::new();
    m.declare("title", PayloadSchemaType::Text, 4).unwrap();
    m.declare("location", PayloadSchemaType::Geo, 4).unwrap();
    m.declare("active", PayloadSchemaType::Bool, 4).unwrap();
    m.declare("tags", PayloadSchemaType::Keyword, 4).unwrap();
    for (slot, title, lat, active, tags) in [
        (0, "hello world", 48.8566, true, vec!["hot"]),
        (1, "rust vector", 45.7640, false, vec!["cold", "new"]),
        (2, "hello rust", 48.8600, true, vec!["hot"]),
    ] {
        let payload = Payload::from([
            ("title".to_string(), json!(title)),
            ("location".to_string(), json!({ "lat": lat, "lon": 2.3522 })),
            ("active".to_string(), json!(active)),
            ("tags".to_string(), json!(tags)),
        ]);
        m.register_slot(slot, Some(&payload));
    }
    let filter = VectorFilter::new()
        .must(FilterCondition::match_value("title", "hello"))
        .must(FilterCondition::geo_radius(
            "location",
            GeoRadius::new(GeoPoint::new(48.8566, 2.3522), 100.0),
        ))
        .must(FilterCondition::match_value("active", "true"))
        .must(FilterCondition::values_count(
            "tags",
            ValuesCountCondition::new().gte(1),
        ));
    let mask = m
        .plan_filter_with_ids(&filter, 4, None)
        .pre_mask
        .expect("all indexed");
    assert!(mask[0] && !mask[1] && !mask[2] && !mask[3]);

    let is_null = m
        .plan_filter_with_ids(
            &VectorFilter::new().must(FilterCondition::is_null("tags")),
            4,
            None,
        )
        .pre_mask
        .expect("shape indexed");
    assert!(!is_null[0] && !is_null[1] && !is_null[2] && is_null[3]);
    assert!(m
        .plan_filter_with_ids(
            &VectorFilter::new().must(FilterCondition::is_null("missing")),
            4,
            None,
        )
        .pre_mask
        .is_none());
}

fn id_directory() -> std::collections::HashMap<crate::types::PointId, u32> {
    std::collections::HashMap::from([
        (crate::types::PointId::Num(10), 0),
        (crate::types::PointId::Num(11), 1),
        (crate::types::PointId::Num(12), 2),
    ])
}

#[test]
fn has_id_resolves_through_the_directory() {
    use crate::types::PointId;
    let m = manager();
    let dir = id_directory();
    let resolve = |id: &PointId| dir.get(id).copied();
    // Union of resolved slots; unknown ids contribute nothing.
    let filter = VectorFilter::new().must(FilterCondition::has_id(vec![
        PointId::Num(10),
        PointId::Num(12),
        PointId::Num(99),
    ]));
    let plan = m.plan_filter_with_ids(&filter, 4, Some(&resolve));
    let mask = plan.pre_mask.expect("directory accelerated");
    assert!(mask[0] && !mask[1] && mask[2] && !mask[3]);
    assert_eq!(plan.cardinality, Cardinality::exact(2));
    assert!(plan.indexes_used.iter().any(|s| s.contains("has_id")));

    // Empty id set matches nothing, exactly.
    let filter = VectorFilter::new().must(FilterCondition::has_id(vec![]));
    let plan = m.plan_filter_with_ids(&filter, 4, Some(&resolve));
    let mask = plan.pre_mask.expect("directory accelerated");
    assert!(mask.not_any());
    assert_eq!(plan.cardinality, Cardinality::exact(0));
}

#[test]
fn has_id_combines_with_field_masks() {
    use crate::types::PointId;
    let m = manager();
    let dir = id_directory();
    let resolve = |id: &PointId| dir.get(id).copied();
    // must HasId narrows the tag mask; the estimate stays exact because
    // the directory is authoritative.
    let filter = VectorFilter::new()
        .must(FilterCondition::match_value("tag", "red"))
        .must(FilterCondition::has_id(vec![
            PointId::Num(11),
            PointId::Num(12),
        ]));
    let plan = m.plan_filter_with_ids(&filter, 4, Some(&resolve));
    let mask = plan.pre_mask.expect("both accelerated");
    assert!(!mask[0] && !mask[1] && mask[2] && !mask[3]);
    assert_eq!(plan.cardinality, Cardinality::exact(1));

    // must_not HasId complements the resolved set.
    let filter = VectorFilter::new().must_not(FilterCondition::has_id(vec![PointId::Num(10)]));
    let plan = m.plan_filter_with_ids(&filter, 4, Some(&resolve));
    let mask = plan.pre_mask.expect("complement accelerated");
    assert!(!mask[0] && mask[1] && mask[2] && mask[3]);

    // should with a directory clause unions both sides.
    let mut filter = VectorFilter::new();
    filter = filter.should(FilterCondition::match_value("tag", "blue"));
    filter = filter.should(FilterCondition::has_id(vec![PointId::Num(10)]));
    let plan = m.plan_filter_with_ids(&filter, 4, Some(&resolve));
    let mask = plan.pre_mask.expect("union accelerated");
    assert!(mask[0] && mask[1] && !mask[2] && !mask[3]);
}

#[test]
fn has_id_without_resolver_stays_post_filter() {
    use crate::types::PointId;
    let m = manager();
    let filter = VectorFilter::new().must(FilterCondition::has_id(vec![PointId::Num(10)]));
    let plan = m.plan_filter_with_ids(&filter, 4, None);
    assert!(plan.pre_mask.is_none());
    assert_eq!(plan.remaining_must.len(), 1);
    assert_eq!(plan.cardinality, Cardinality::unknown(4));
}

#[test]
fn partial_coverage_yields_bounded_cardinality() {
    // One indexed plus one unindexed must: the mask is an upper bound, so
    // the estimate must not claim exactness.
    let m = manager();
    let filter = VectorFilter::new()
        .must(FilterCondition::match_value("tag", "red"))
        .must(FilterCondition::match_value("ghost", "x"));
    let plan = m.plan_filter_with_ids(&filter, 4, None);
    let mask = plan.pre_mask.expect("indexed clause still narrows");
    assert!(mask[0] && !mask[1] && mask[2] && !mask[3]);
    assert_eq!(
        plan.cardinality,
        Cardinality {
            min: 0,
            max: 2,
            exp: 1
        }
    );

    // An unaccelerated should group poisons exactness the same way.
    let mut filter = VectorFilter::new();
    filter = filter.must(FilterCondition::match_value("tag", "red"));
    filter = filter.should(FilterCondition::match_value("ghost", "x"));
    let plan = m.plan_filter_with_ids(&filter, 4, None);
    assert_eq!(
        plan.cardinality,
        Cardinality {
            min: 0,
            max: 2,
            exp: 1
        }
    );

    // Unknown filters keep the midpoint expectation.
    let plan = m.plan_filter_with_ids(&VectorFilter::new(), 4, None);
    assert_eq!(
        plan.cardinality,
        Cardinality {
            min: 0,
            max: 4,
            exp: 2
        }
    );
}

#[test]
fn bool_index_matches_evaluator_across_forms() {
    use crate::types::PointId;
    let mut m = PayloadIndexManager::new();
    m.declare("active", PayloadSchemaType::Bool, 6).unwrap();
    for (slot, value) in [
        (0, json!(true)),
        (1, json!(false)),
        (2, json!("true")),
        (3, json!("false")),
        (4, json!([true, "false"])),
    ] {
        let payload = Payload::from([("active".to_string(), value)]);
        m.register_slot(slot, Some(&payload));
    }
    // Stringified match unions both stored forms.
    let mask = m
        .plan_filter_with_ids(
            &VectorFilter::new().must(FilterCondition::match_value("active", "true")),
            6,
            None,
        )
        .pre_mask
        .expect("indexed");
    assert!(mask[0] && !mask[1] && mask[2] && !mask[3] && mask[4] && !mask[5]);
    // Typed multi-match keeps the forms apart.
    let mask = m
        .plan_filter_with_ids(
            &VectorFilter::new().must(FilterCondition::match_any("active", vec![json!(false)])),
            6,
            None,
        )
        .pre_mask
        .expect("indexed");
    assert!(!mask[0] && mask[1] && !mask[2] && !mask[3] && !mask[4] && !mask[5]);
    let mask = m
        .plan_filter_with_ids(
            &VectorFilter::new().must(FilterCondition::match_any(
                "active",
                vec![json!(true), json!("false")],
            )),
            6,
            None,
        )
        .pre_mask
        .expect("indexed");
    assert!(mask[0] && !mask[1] && !mask[2] && mask[3] && mask[4] && !mask[5]);

    // Every planned mask agrees with the full filter on all slots.
    let dir = id_directory();
    let resolve = |id: &PointId| dir.get(id).copied();
    for query in [
        FilterCondition::match_value("active", "true"),
        FilterCondition::match_value("active", "false"),
        FilterCondition::match_any("active", vec![json!(true)]),
        FilterCondition::match_any("active", vec![json!("false")]),
    ] {
        let filter = VectorFilter::new().must(query.clone());
        let mask = m
            .plan_filter_with_ids(&filter, 6, Some(&resolve))
            .pre_mask
            .expect("indexed");
        for slot in 0..6u32 {
            let payload = (slot < 5).then(|| {
                Payload::from([(
                    "active".to_string(),
                    [
                        json!(true),
                        json!(false),
                        json!("true"),
                        json!("false"),
                        json!([true, "false"]),
                    ][slot as usize]
                        .clone(),
                )])
            });
            let id = PointId::Num(slot as u64);
            let expected = crate::filter::matches(&filter, &id, payload.as_ref()).unwrap();
            assert_eq!(mask[slot as usize], expected, "slot {slot} for {query:?}");
        }
    }
}

#[test]
fn bool_index_survives_checkpoint_roundtrip() {
    let mut m = PayloadIndexManager::new();
    m.declare("active", PayloadSchemaType::Bool, 4).unwrap();
    m.register_slot(
        0,
        Some(&Payload::from([("active".to_string(), json!(true))])),
    );
    m.register_slot(
        1,
        Some(&Payload::from([("active".to_string(), json!("false"))])),
    );
    let saved = m.export(3, 7);
    let mut opened = PayloadIndexManager::new();
    opened
        .declare("active", PayloadSchemaType::Bool, 4)
        .unwrap();
    assert!(opened.restore(saved, 3, 7));
    let filter = VectorFilter::new().must(FilterCondition::match_value("active", "true"));
    assert_eq!(
        m.plan_filter_with_ids(&filter, 4, None).pre_mask,
        opened.plan_filter_with_ids(&filter, 4, None).pre_mask
    );
}

fn datetime_range(gte: &str, lt: &str) -> VectorFilter {
    use crate::types::RangeBound;
    VectorFilter::new().must(FilterCondition::range(
        "at",
        RangeCondition::new()
            .gte_bound(RangeBound::datetime(gte).unwrap())
            .lt_bound(RangeBound::datetime(lt).unwrap()),
    ))
}

fn uuid_range(gte: &str, lt: &str) -> VectorFilter {
    use crate::types::RangeBound;
    VectorFilter::new().must(FilterCondition::range(
        "trace",
        RangeCondition::new()
            .gte_bound(RangeBound::uuid(gte).unwrap())
            .lt_bound(RangeBound::uuid(lt).unwrap()),
    ))
}

#[test]
fn typed_indexes_agree_with_evaluator() {
    use crate::types::PointId;
    let mut m = PayloadIndexManager::new();
    m.declare("at", PayloadSchemaType::Datetime, 6).unwrap();
    m.declare("trace", PayloadSchemaType::Uuid, 6).unwrap();
    let stored = [
        (
            "2024-01-10T00:00:00Z",
            "550e8400-e29b-41d4-a716-446655440000",
        ),
        (
            "2024-06-15T12:00:00Z",
            "6BA7B810-9DAD-11D1-80B4-00C04FD430C8",
        ),
        ("not a date", "not a uuid"),
    ];
    for (slot, (at, trace)) in stored.iter().enumerate() {
        let payload = Payload::from([
            ("at".to_string(), json!(at)),
            ("trace".to_string(), json!(trace)),
        ]);
        m.register_slot(slot as u32, Some(&payload));
    }
    let queries = [
        datetime_range("2024-01-01T00:00:00Z", "2024-07-01T00:00:00Z"),
        datetime_range("2024-07-01T00:00:00Z", "2025-01-01T00:00:00Z"),
        VectorFilter::new().must(FilterCondition::match_value("at", "2024-06-15T12:00:00Z")),
        uuid_range(
            "00000000-0000-0000-0000-000000000000",
            "ffffffff-ffff-ffff-ffff-ffffffffffff",
        ),
        uuid_range(
            "6ba7b810-9dad-11d1-80b4-00c04fd430c8",
            "ffffffff-ffff-ffff-ffff-ffffffffffff",
        ),
        VectorFilter::new().must(FilterCondition::match_value(
            "trace",
            "550e8400e29b41d4a716446655440000",
        )),
    ];
    for filter in &queries {
        let mask = m
            .plan_filter_with_ids(filter, 6, None)
            .pre_mask
            .expect("indexed");
        for (slot, (at, trace)) in stored.iter().enumerate() {
            let payload = Payload::from([
                ("at".to_string(), json!(at)),
                ("trace".to_string(), json!(trace)),
            ]);
            let expected =
                crate::filter::matches(filter, &PointId::Num(slot as u64), Some(&payload)).unwrap();
            // One-sided agreement: normalization may admit extra candidates
            // (a differently-spelled but equal instant/id), which the full
            // filter removes; it must never drop a true match.
            assert!(!expected || mask[slot], "slot {slot} lost for {filter:?}");
        }
    }
    // Declined queries leave no mask: a numeric range on a datetime field
    // and a plain-string match on a uuid field stay post-filtered.
    let numeric_on_datetime = VectorFilter::new().must(FilterCondition::range(
        "at",
        RangeCondition::new().gte(10.0),
    ));
    assert!(m
        .plan_filter_with_ids(&numeric_on_datetime, 6, None)
        .pre_mask
        .is_none());
    let plain_on_uuid =
        VectorFilter::new().must(FilterCondition::match_value("trace", "not a uuid"));
    assert!(m
        .plan_filter_with_ids(&plain_on_uuid, 6, None)
        .pre_mask
        .is_none());
    // A foreign-typed bound degrades coverage instead of claiming exactness.
    let partial = VectorFilter::new()
        .must(FilterCondition::match_value(
            "trace",
            "550e8400-e29b-41d4-a716-446655440000",
        ))
        .must(FilterCondition::range(
            "at",
            RangeCondition::new().gte(10.0),
        ));
    let plan = m.plan_filter_with_ids(&partial, 6, None);
    assert!(plan.pre_mask.is_some());
    assert_ne!(plan.cardinality.min, plan.cardinality.max);
}

#[test]
fn typed_indexes_survive_checkpoint_roundtrip() {
    let mut m = PayloadIndexManager::new();
    m.declare("at", PayloadSchemaType::Datetime, 4).unwrap();
    m.declare("trace", PayloadSchemaType::Uuid, 4).unwrap();
    m.register_slot(
        0,
        Some(&Payload::from([
            ("at".to_string(), json!("2024-03-01T00:00:00Z")),
            (
                "trace".to_string(),
                json!("550e8400-e29b-41d4-a716-446655440000"),
            ),
        ])),
    );
    let saved = m.export(5, 9);
    let mut opened = PayloadIndexManager::new();
    opened
        .declare("at", PayloadSchemaType::Datetime, 4)
        .unwrap();
    opened.declare("trace", PayloadSchemaType::Uuid, 4).unwrap();
    assert!(opened.restore(saved, 5, 9));
    for filter in [
        datetime_range("2024-01-01T00:00:00Z", "2024-04-01T00:00:00Z"),
        uuid_range(
            "00000000-0000-0000-0000-000000000000",
            "ffffffff-ffff-ffff-ffff-ffffffffffff",
        ),
    ] {
        assert_eq!(
            m.plan_filter_with_ids(&filter, 4, None).pre_mask,
            opened.plan_filter_with_ids(&filter, 4, None).pre_mask
        );
    }
    // A stale generation never adopts new-variant contents.
    let mut stale = PayloadIndexManager::new();
    stale.declare("at", PayloadSchemaType::Datetime, 4).unwrap();
    stale.declare("trace", PayloadSchemaType::Uuid, 4).unwrap();
    assert!(!stale.restore(m.export(5, 9), 6, 9));
}
