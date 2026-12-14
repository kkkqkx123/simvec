use super::*;

#[test]
pub(super) fn test_persisted_roundtrip_preserves_topology() {
    let data = blobs(12);
    let vectors: Vec<Vec<f32>> = data.iter().map(|(v, _)| v.clone()).collect();
    let (_dir, mmaps) = mmap_from(&vectors);
    let slots: Vec<u32> = (0..data.len() as u32).collect();
    let original = HnswIndex::build(
        &IndexBuildParams::new("col", DIM, DistanceMetric::Euclid, &slots, &mmaps, 128),
        &config(),
    )
    .unwrap();

    let restored = HnswIndex::from_persisted(original.to_persisted(), &config()).unwrap();
    assert_eq!(restored.node_count(), original.node_count());
    assert_eq!(
        restored.built_at_live_count(),
        original.built_at_live_count()
    );
    assert_eq!(
        restored.default_ef(),
        original.default_ef(),
        "effective ef_search must survive the roundtrip"
    );

    let q = vec![50.0; DIM];
    let a = original
        .probe_candidates_with_stats(
            32,
            10,
            &HnswSearchContext {
                query: &q,
                tombstones: Some(&all_live(data.len())),
                vectors: &crate::index::MmapVectorAccess::new(&mmaps, 128, DIM),
                segment_slots: 128,
                slot_base: 0,
                filter_mask: None,
                quant: None,
                query_norm: None,
            },
        )
        .unwrap()
        .0;
    let b = restored
        .probe_candidates_with_stats(
            32,
            10,
            &HnswSearchContext {
                query: &q,
                tombstones: Some(&all_live(data.len())),
                vectors: &crate::index::MmapVectorAccess::new(&mmaps, 128, DIM),
                segment_slots: 128,
                slot_base: 0,
                filter_mask: None,
                quant: None,
                query_norm: None,
            },
        )
        .unwrap()
        .0;
    assert_eq!(a, b, "restored graph must answer identically");
}

#[test]
pub(super) fn test_from_persisted_rejects_corruption() {
    let data = blobs(10);
    let vectors: Vec<Vec<f32>> = data.iter().map(|(v, _)| v.clone()).collect();
    let (_dir, mmaps) = mmap_from(&vectors);
    let slots: Vec<u32> = (0..data.len() as u32).collect();
    let index = HnswIndex::build(
        &IndexBuildParams::new("col", DIM, DistanceMetric::Euclid, &slots, &mmaps, 64),
        &config(),
    )
    .unwrap();

    let mut persisted = index.to_persisted();
    persisted.nodes[2].neighbors[0][0] = 999;
    assert!(HnswIndex::from_persisted(persisted, &config()).is_err());

    let mut persisted = index.to_persisted();
    persisted.entry = Some((999, 0));
    assert!(HnswIndex::from_persisted(persisted, &config()).is_err());

    let mut persisted = index.to_persisted();
    persisted.nodes[1].level = 5;
    assert!(HnswIndex::from_persisted(persisted, &config()).is_err());
}
