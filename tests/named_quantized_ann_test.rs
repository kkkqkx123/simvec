//! Regression tests that a named dense space can actually *use* its
//! quantization tier.
//!
//! `spaces.json` has always persisted a per-space `quantization` selection,
//! but the named path used to keep it inert: no codes were written and graph
//! traversal always decoded exact f32 vectors. These tests pin the contract of
//! the new per-space code file:
//!
//! - codes are derived data: they narrow the candidate set, every returned
//!   score is still recomputed from the authoritative blob (1e-4 vs brute
//!   force);
//! - a missing/corrupt/short code file only degrades that space to exact
//!   traversal — it never poisons the collection or changes results;
//! - `space_status().by_space[...].quantization` reports the real state.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use simvec::types::{
    CollectionConfig, DistanceMetric, HnswConfig, IndexConfig, QuantizationConfig, SearchQuery,
    VectorData, VectorPoint, VectorSpaceConfig,
};
use simvec::LocalVectorEngine;

const DIM: usize = 16;
const POINTS: u64 = 400;

/// Deterministic pseudo-random vector, so brute force can recompute it.
fn vector(i: u64) -> Vec<f32> {
    (0..DIM)
        .map(|d| {
            let x = (i * 31 + d as u64 * 17) % 97;
            x as f32 / 97.0 - 0.5
        })
        .collect()
}

fn config(quantization: Option<QuantizationConfig>) -> CollectionConfig {
    let mut space = VectorSpaceConfig::dense(DIM, DistanceMetric::Cosine).with_index(
        IndexConfig::Hnsw(HnswConfig {
            m: 8,
            ef_construct: 64,
            ef_search: 64,
            ..HnswConfig::default()
        }),
    );
    if let Some(config) = quantization {
        space = space.with_quantization(config);
    }
    CollectionConfig::with_named(BTreeMap::from([("v".to_string(), space)]))
}

fn points() -> Vec<VectorPoint> {
    (0..POINTS)
        .map(|i| VectorPoint::with_named(i, "v", VectorData::dense(vector(i))))
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

/// Brute-force top-k over every point except `excluded`.
fn brute_force(query: &[f32], k: usize, excluded: &HashSet<u64>) -> Vec<(u64, f32)> {
    let mut scored: Vec<(u64, f32)> = (0..POINTS)
        .filter(|id| !excluded.contains(id))
        .map(|id| (id, cosine(query, &vector(id))))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    scored.truncate(k);
    scored
}

fn find_quant_dir(root: &Path) -> Option<PathBuf> {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if path.file_name().is_some_and(|name| name == "quant") {
                    return Some(path);
                }
                stack.push(path);
            }
        }
    }
    None
}

/// Build a collection with trained codes: compaction rebuilds the graph from
/// the authoritative rows, which is also where codes are encoded.
fn build(engine: &LocalVectorEngine, quantization: Option<QuantizationConfig>) -> CollectionConfig {
    let config = config(quantization);
    engine.create_collection("c", &config).unwrap();
    engine.upsert_batch("c", &points()).unwrap();
    engine
        .delete("c", &simvec::types::PointId::from(0u64))
        .unwrap();
    engine.compact_collection("c").unwrap();
    config
}

#[test]
fn quantized_named_space_keeps_scores_exact_and_recall_high() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    build(&engine, Some(QuantizationConfig::scalar(0.99)));

    let status = engine.maintenance_status("c").unwrap();
    let space = &status.by_space["v"];
    assert!(space.ann_trained, "graph trained");
    assert_eq!(
        space.quantization, "ready",
        "codes must be built by the checkpoint: {space:?}"
    );

    let query = vector(1_000);
    let excluded: HashSet<u64> = HashSet::from([0]);
    let expected = brute_force(&query, 10, &excluded);

    let results = engine
        .search(
            "c",
            &SearchQuery::with_named("v", VectorData::dense(query.clone()), 10),
        )
        .unwrap();
    assert_eq!(results.len(), 10);

    // Scores are recomputed from the authoritative blob even though the walk
    // compared quantized codes.
    for result in &results {
        let id: u64 = result.id.to_string().parse().unwrap();
        let truth = expected
            .iter()
            .find(|(expected_id, _)| *expected_id == id)
            .map(|(_, score)| *score)
            .unwrap_or_else(|| cosine(&query, &vector(id)));
        assert!(
            (result.score - truth).abs() < 1e-4,
            "point {id}: returned {} vs exact {truth}",
            result.score
        );
    }

    // Scalar int8 with rescoring may lose a neighbour or two, never more.
    let returned: HashSet<u64> = results
        .iter()
        .map(|result| result.id.to_string().parse().unwrap())
        .collect();
    let hits = expected
        .iter()
        .filter(|(id, _)| returned.contains(id))
        .count();
    assert!(
        hits >= 9,
        "recall@10 too low through quantized traversal: {hits}/10"
    );
}

#[test]
fn deleting_the_code_file_degrades_to_exact_traversal() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    build(&engine, Some(QuantizationConfig::binary()));
    let query = vector(2_000);
    let before = engine
        .search(
            "c",
            &SearchQuery::with_named("v", VectorData::dense(query.clone()), 5),
        )
        .unwrap();
    drop(engine);

    let quant_dir = find_quant_dir(dir.path()).expect("codes were written");
    std::fs::remove_dir_all(&quant_dir).unwrap();

    // A missing code file must reopen cleanly and answer from exact vectors.
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    let status = engine.maintenance_status("c").unwrap();
    assert_ne!(
        status.by_space["v"].quantization, "ready",
        "missing codes must not be reported as ready"
    );
    assert!(!status.by_space["v"].ann_needs_rebuild || status.by_space["v"].ann_trained);

    let after = engine
        .search(
            "c",
            &SearchQuery::with_named("v", VectorData::dense(query), 5),
        )
        .unwrap();
    assert_eq!(after.len(), 5);
    let before_ids: Vec<String> = before.iter().map(|r| r.id.to_string()).collect();
    let after_ids: Vec<String> = after.iter().map(|r| r.id.to_string()).collect();
    assert_eq!(
        before_ids, after_ids,
        "exact fallback returns the same hits"
    );
}

#[test]
fn corrupt_code_file_only_degrades_that_space() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    build(&engine, Some(QuantizationConfig::scalar(0.99)));
    drop(engine);

    let quant_dir = find_quant_dir(dir.path()).expect("codes were written");
    // Truncate the codes: the header stays valid, the body does not.
    std::fs::write(quant_dir.join("quant.bin"), [0u8; 8]).unwrap();

    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    let status = engine.maintenance_status("c").unwrap();
    assert_eq!(status.by_space["v"].quantization, "partial");
    assert!(
        status.healthy,
        "a corrupt derived file must not poison the store"
    );

    let results = engine
        .search(
            "c",
            &SearchQuery::with_named("v", VectorData::dense(vector(3_000)), 5),
        )
        .unwrap();
    assert_eq!(results.len(), 5, "queries keep working on exact vectors");
}

#[test]
fn quantization_off_is_reported_for_unquantized_spaces() {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path()).unwrap();
    build(&engine, None);
    let status = engine.maintenance_status("c").unwrap();
    assert_eq!(status.by_space["v"].quantization, "off");
}
