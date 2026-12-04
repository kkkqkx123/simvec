    use super::*;
    use crate::types::{
        GeoPoint, GeoRadius, MinShouldCondition, RangeCondition, ValuesCountCondition,
    };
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
        let plan = m.plan_filter(&filter, 4);
        assert_eq!(plan.cardinality, Cardinality::exact(2));
        assert_eq!(plan.cardinality_max(), 2);

        // An unindexed field cannot be accelerated -> unknown [0, 4].
        let filter = VectorFilter::new().must(FilterCondition::match_value("nope", "x"));
        let plan = m.plan_filter(&filter, 4);
        assert_eq!(plan.cardinality, Cardinality::unknown(4));
        assert_eq!(plan.cardinality_max(), 4);
    }

    #[test]
    fn must_not_excludes_indexed_matches() {
        let m = manager();
        let filter = VectorFilter::new().must_not(FilterCondition::match_value("tag", "red"));
        let mask = m.plan_filter(&filter, 4).pre_mask.expect("accelerated");
        assert!(!mask[0] && mask[1] && !mask[2] && mask[3]);
    }

    #[test]
    fn should_unions_indexed_conditions() {
        let m = manager();
        let mut filter = VectorFilter::new();
        filter = filter.should(FilterCondition::match_value("tag", "red"));
        filter = filter.should(FilterCondition::match_value("tag", "blue"));
        let mask = m.plan_filter(&filter, 4).pre_mask.expect("accelerated");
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
        let mask = m.plan_filter(&filter, 4).pre_mask.expect("accelerated");
        assert!(!mask[0] && !mask[1] && mask[2] && !mask[3]);
    }

    #[test]
    fn unindexed_should_clause_disables_narrowing() {
        let m = manager();
        let mut filter = VectorFilter::new();
        filter = filter.should(FilterCondition::match_value("tag", "red"));
        filter = filter.should(FilterCondition::match_value("ghost", "x"));
        assert!(m.plan_filter(&filter, 4).pre_mask.is_none());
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
            m.plan_filter(&filter, 4).pre_mask,
            opened.plan_filter(&filter, 4).pre_mask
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
        let mask = m.plan_filter(&filter, 4).pre_mask.expect("all indexed");
        assert!(mask[0] && !mask[1] && !mask[2] && !mask[3]);

        let is_null = m
            .plan_filter(
                &VectorFilter::new().must(FilterCondition::is_null("tags")),
                4,
            )
            .pre_mask
            .expect("shape indexed");
        assert!(!is_null[0] && !is_null[1] && !is_null[2] && is_null[3]);
        assert!(m
            .plan_filter(
                &VectorFilter::new().must(FilterCondition::is_null("missing")),
                4,
            )
            .pre_mask
            .is_none());
    }
