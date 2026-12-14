use crate::types::*;

#[test]
fn test_geo_point_new() {
    let p = GeoPoint::new(1.0, 2.0);
    assert!((p.lat - 1.0).abs() < f64::EPSILON);
    assert!((p.lon - 2.0).abs() < f64::EPSILON);
}

#[test]
fn test_geo_radius_new() {
    let center = GeoPoint::new(0.0, 0.0);
    let r = GeoRadius::new(center, 100.0);
    assert!((r.radius - 100.0).abs() < f64::EPSILON);
}

#[test]
fn test_geo_bounding_box_new() {
    let tl = GeoPoint::new(1.0, 2.0);
    let br = GeoPoint::new(3.0, 4.0);
    let bbox = GeoBoundingBox::new(tl, br);
    assert!((bbox.top_left.lat - 1.0).abs() < f64::EPSILON);
}

#[test]
fn test_values_count_condition_default() {
    let v = ValuesCountCondition::default();
    assert!(v.gt.is_none());
    assert!(v.gte.is_none());
    assert!(v.lt.is_none());
    assert!(v.lte.is_none());
}

#[test]
fn test_values_count_condition_builder() {
    let v = ValuesCountCondition::new().gt(5).lt(10);
    assert_eq!(v.gt, Some(5));
    assert_eq!(v.lt, Some(10));
    assert!(v.gte.is_none());
    assert!(v.lte.is_none());
}

#[test]
fn test_range_condition_default() {
    let r = RangeCondition::default();
    assert!(r.gt.is_none());
    assert!(r.gte.is_none());
    assert!(r.lt.is_none());
    assert!(r.lte.is_none());
}

#[test]
fn test_range_condition_builder() {
    let r = RangeCondition::new().gte(1.5).lt(10.0);
    assert_eq!(r.gte, Some(RangeBound::Num(1.5)));
    assert_eq!(r.lt, Some(RangeBound::Num(10.0)));
    assert!(r.gt.is_none());
    assert!(r.lte.is_none());
}

#[test]
fn test_vector_filter_default() {
    let f = VectorFilter::default();
    assert!(f.must.is_none());
    assert!(f.must_not.is_none());
    assert!(f.should.is_none());
    assert!(f.min_should.is_none());
}

#[test]
fn test_vector_filter_must() {
    let f = VectorFilter::new()
        .must(FilterCondition::match_value("color", "red"))
        .must(FilterCondition::match_value("size", "large"));
    assert_eq!(f.must.as_ref().map(|v| v.len()), Some(2));
}

#[test]
fn test_vector_filter_must_not() {
    let f = VectorFilter::new().must_not(FilterCondition::is_null("deleted"));
    assert_eq!(f.must_not.as_ref().map(|v| v.len()), Some(1));
}

#[test]
fn test_vector_filter_should() {
    let f = VectorFilter::new()
        .should(FilterCondition::match_value("tag", "a"))
        .should(FilterCondition::match_value("tag", "b"));
    assert_eq!(f.should.as_ref().map(|v| v.len()), Some(2));
}

#[test]
fn test_filter_condition_match_value() {
    let c = FilterCondition::match_value("color", "blue");
    assert_eq!(c.field, "color");
    match c.condition {
        ConditionType::Match { value } => assert_eq!(value, "blue"),
        _ => panic!("expected Match"),
    }
}

#[test]
fn test_filter_condition_match_any() {
    let values = vec![serde_json::json!("a"), serde_json::json!("b")];
    let c = FilterCondition::match_any("tags", values);
    assert_eq!(c.field, "tags");
}

#[test]
fn test_filter_condition_range() {
    let range = RangeCondition::new().gt(10.0);
    let c = FilterCondition::range("price", range);
    assert_eq!(c.field, "price");
}

#[test]
fn test_filter_condition_is_empty() {
    let c = FilterCondition::is_empty("description");
    assert_eq!(c.field, "description");
    assert!(matches!(c.condition, ConditionType::IsEmpty));
}

#[test]
fn test_filter_condition_is_null() {
    let c = FilterCondition::is_null("deleted_at");
    assert!(matches!(c.condition, ConditionType::IsNull));
}

#[test]
fn test_filter_condition_has_id() {
    let ids = vec![PointId::from("1"), PointId::from("2")];
    let c = FilterCondition::has_id(ids);
    assert_eq!(c.field, "_id");
}

#[test]
fn test_filter_condition_geo_radius() {
    let center = GeoPoint::new(1.0, 2.0);
    let radius = GeoRadius::new(center, 500.0);
    let c = FilterCondition::geo_radius("location", radius);
    assert_eq!(c.field, "location");
}

#[test]
fn test_filter_condition_geo_bounding_box() {
    let tl = GeoPoint::new(1.0, 2.0);
    let br = GeoPoint::new(3.0, 4.0);
    let bbox = GeoBoundingBox::new(tl, br);
    let c = FilterCondition::geo_bounding_box("location", bbox);
    assert!(matches!(c.condition, ConditionType::GeoBoundingBox(_)));
}

#[test]
fn test_filter_condition_values_count() {
    let count = ValuesCountCondition::new().gt(2);
    let c = FilterCondition::values_count("tags", count);
    assert!(matches!(c.condition, ConditionType::ValuesCount(_)));
}

#[test]
fn test_filter_condition_contains() {
    let c = FilterCondition::contains("title", "rust");
    assert_eq!(c.field, "title");
    match c.condition {
        ConditionType::Contains { value } => assert_eq!(value, "rust"),
        _ => panic!("expected Contains"),
    }
}

#[test]
fn test_payload_selector_include() {
    let sel = PayloadSelector::include(vec!["a".into(), "b".into()]);
    assert_eq!(sel.include.as_ref().map(|v| v.len()), Some(2));
    assert!(sel.exclude.is_none());
}

#[test]
fn test_payload_selector_exclude() {
    let sel = PayloadSelector::exclude(vec!["c".into()]);
    assert_eq!(sel.exclude.as_ref().map(|v| v.len()), Some(1));
    assert!(sel.include.is_none());
}

#[test]
fn test_payload_selector_all() {
    let sel = PayloadSelector::all();
    assert!(sel.include.is_none());
    assert!(sel.exclude.is_none());
}

#[test]
fn test_min_should_condition() {
    let condition = FilterCondition::match_value("field", "val");
    let ms = MinShouldCondition {
        conditions: vec![condition],
        min_count: 1,
    };
    assert_eq!(ms.min_count, 1);
    assert_eq!(ms.conditions.len(), 1);
}

#[test]
fn test_range_bound_json_sniffing() {
    // Numbers stay numeric, preserving the existing wire shape.
    let r: RangeCondition = serde_json::from_str(r#"{"gte": 1.5, "lt": 10}"#).unwrap();
    assert_eq!(r.gte, Some(RangeBound::Num(1.5)));
    assert_eq!(r.lt, Some(RangeBound::Num(10.0)));
    // Datetime strings become microsecond timestamps.
    let r: RangeCondition = serde_json::from_str(r#"{"gte": "2024-01-01T00:00:00Z"}"#).unwrap();
    assert!(matches!(r.gte, Some(RangeBound::Datetime(_))));
    // Uuid strings normalize before datetime parsing is attempted.
    let r: RangeCondition =
        serde_json::from_str(r#"{"gte": "550E8400-E29B-41D4-A716-446655440000"}"#).unwrap();
    assert_eq!(
        r.gte,
        Some(RangeBound::Uuid(
            "550e8400-e29b-41d4-a716-446655440000".to_string()
        ))
    );
    // Mixed kinds are rejected at the boundary, not silently ordered.
    assert!(serde_json::from_str::<RangeCondition>(
        r#"{"gte": 1.5, "lt": "2024-01-01T00:00:00Z"}"#
    )
    .is_err());
    assert!(serde_json::from_str::<RangeCondition>(
        r#"{"gte": "2024-01-01T00:00:00Z", "lt": "550e8400-e29b-41d4-a716-446655440000"}"#
    )
    .is_err());
    // Neither a uuid nor a datetime.
    assert!(serde_json::from_str::<RangeCondition>(r#"{"gte": "not a bound"}"#).is_err());
    // Serialization writes back the canonical wire form.
    let text = serde_json::to_string(&r).unwrap();
    assert!(text.contains("550e8400-e29b-41d4-a716-446655440000"));
}

#[test]
fn test_range_typed_builders() {
    let r = RangeCondition::new()
        .gte_bound(RangeBound::datetime("2024-06-01").unwrap())
        .lt_bound(RangeBound::datetime("2024-07-01T00:00:00Z").unwrap());
    assert!(matches!(r.gte, Some(RangeBound::Datetime(_))));
    assert!(matches!(r.lt, Some(RangeBound::Datetime(_))));
    assert!(RangeBound::datetime("not a date").is_err());
    let r = RangeCondition::new()
        .gte_bound(RangeBound::uuid("6ba7b810-9dad-11d1-80b4-00c04fd430c8").unwrap());
    assert!(matches!(r.gte, Some(RangeBound::Uuid(_))));
    assert!(RangeBound::uuid("not-a-uuid").is_err());
}

#[test]
fn test_datetime_truncation_and_uuid_forms() {
    // Sub-microsecond input truncates to the same instant for both spellings.
    let a = RangeBound::datetime("2024-01-01T00:00:00.123456789Z").unwrap();
    let b = RangeBound::datetime("2024-01-01T00:00:00.123456Z").unwrap();
    assert_eq!(a, b);
    // Accepted uuid input forms share one canonical value.
    let hyphenated = RangeBound::uuid("550e8400-e29b-41d4-a716-446655440000").unwrap();
    assert_eq!(
        RangeBound::uuid("550e8400e29b41d4a716446655440000").unwrap(),
        hyphenated
    );
    assert_eq!(
        RangeBound::uuid("{550E8400-E29B-41D4-A716-446655440000}").unwrap(),
        hyphenated
    );
    assert_eq!(
        RangeBound::uuid("urn:uuid:550e8400-e29b-41d4-a716-446655440000").unwrap(),
        hyphenated
    );
    // Date-only input parses to midnight UTC.
    let midnight = RangeBound::datetime("2024-01-01").unwrap();
    let stamped = RangeBound::datetime("2024-01-01T00:00:00Z").unwrap();
    assert_eq!(midnight, stamped);
}
