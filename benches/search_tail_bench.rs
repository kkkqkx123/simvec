//! Search-tail three-segment profile.
//!
//! Isolates the fixed assembly cost that `query-profile-20261202` attributes
//! to result width: distance math is the small head, `k` width dominates at
//! scale. One flat collection is inserted once, then every gear reuses it
//! (the vec-bench sweep shape: one insert, many query forms, same dataset
//! same `k` comparison).
//!
//! Orthogonal gears (`k` x `with_payload` x `with_vector`) separate three
//! segments without touching the hot path:
//! - `k=10` vs `k=100` at fixed switches: per-hit key read plus result
//!   allocation (the `finish_scored` tail slope);
//! - `with_payload` off vs on at fixed `k`: payload read cost;
//! - `with_vector` off vs on at fixed `k`: vector echo cost.
//!
//! No batch key read or compact-id path is implemented here: like the
//! followup plan, this bench only establishes whether the slope reproduces.
//! Run: `cargo bench -p simvec --bench search_tail_bench`
//!
//! Run convention: default inserts 10k points of dim 1536 (the synthetic
//! profile scale, non-normalized to match openai raw form); `QUICK=1`
//! drops to 1k points for a seconds-long smoke run. Numbers are only
//! comparable on the same machine.

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use simvec::{CollectionConfig, DistanceMetric, LocalVectorEngine, SearchQuery, VectorPoint};

#[path = "quick.rs"]
mod quick;

const DIM: usize = 1536;
const FULL_POINTS: usize = 10_000;
const QUICK_POINTS: usize = 1_000;
const SEED: u64 = 0x51AB;

fn raw_vectors(count: usize) -> Vec<Vec<f32>> {
    let mut rng = StdRng::seed_from_u64(SEED);
    (0..count)
        .map(|_| (0..DIM).map(|_| rng.gen_range(-1.0..1.0)).collect())
        .collect()
}

fn setup_engine(points: usize) -> (tempfile::TempDir, LocalVectorEngine, Vec<f32>) {
    let dir = tempfile::tempdir().unwrap();
    let engine = LocalVectorEngine::open(dir.path().join("vec")).unwrap();
    engine
        .create_collection(
            "tail",
            &CollectionConfig {
                vector_size: DIM,
                distance: DistanceMetric::Cosine,
                ..Default::default()
            },
        )
        .unwrap();
    let data = raw_vectors(points);
    // Real insert with globally unique ids, in default 1000-point batches
    // (the vec-bench default caliber, bulk window off).
    let mut next: usize = 0;
    for chunk in data.chunks(1000) {
        let batch: Vec<VectorPoint> = chunk
            .iter()
            .map(|v| {
                let id = next;
                next += 1;
                VectorPoint::new(format!("p{id}"), v.clone())
            })
            .collect();
        engine.upsert_batch("tail", &batch).unwrap();
    }
    let mut rng = StdRng::seed_from_u64(SEED + 1);
    let query: Vec<f32> = (0..DIM).map(|_| rng.gen_range(-1.0..1.0)).collect();
    (dir, engine, query)
}

fn search_tail(c: &mut Criterion) {
    let points = quick::scale(FULL_POINTS, QUICK_POINTS);
    let (_dir, engine, query) = setup_engine(points);
    // Warm-up so the first measured sample does not pay mmap faults.
    for k in [10usize, 100] {
        let _ = engine
            .search(
                "tail",
                &SearchQuery::new(query.clone(), k)
                    .with_payload(false)
                    .with_vector(false),
            )
            .unwrap();
    }

    let mut group = quick::benchmark_group(c, "search_tail");
    group.throughput(Throughput::Elements(1));
    // Orthodox matrix: k x with_payload x with_vector, one insert shared by
    // every gear. Same-dataset same-k pairs isolate one switch at a time:
    // k10 vs k100 at fixed switches is the per-hit tail slope, payload
    // on/off at fixed k is the payload segment, vector on/off at fixed k
    // is the echo segment.
    for k in [10usize, 100] {
        for with_payload in [false, true] {
            for with_vector in [false, true] {
                let name = format!("k{k}_payload{with_payload}_vector{with_vector}");
                group.bench_with_input(
                    BenchmarkId::from_parameter(name),
                    &(),
                    |b, _| {
                        b.iter(|| {
                            let out = engine
                                .search(
                                    "tail",
                                    &SearchQuery::new(query.clone(), k)
                                        .with_payload(with_payload)
                                        .with_vector(with_vector),
                                )
                                .unwrap();
                            black_box(out.len());
                        })
                    },
                );
            }
        }
    }
    group.finish();
}

criterion_group!(benches, search_tail);
criterion_main!(benches);
