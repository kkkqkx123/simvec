//! Allocation-counting report for build and search phases.
//!
//! Installs a process-local counting global allocator, then runs one ingest
//! batch phase, one HNSW index build and two query sets (unfiltered and
//! highly-selective filtered) against the local engine, printing per-phase
//! allocation counts and byte totals. Report-only: no assertions. This is
//! the "customize alloc hook" measurement route — no external dependency, zero
//! effect on library builds because the allocator lives in this binary.
//!
//! Report harness (`report.rs`, see its header for the full contract): every
//! phase is one row whose deterministic columns are `allocs`, `alloc_bytes`,
//! `frees`, `free_bytes` plus the time column `ms`. Allocation counters are
//! exact (a counter, not a sample), so they are printed as-is without a
//! median. A phase failure marks that phase and every later phase `skipped`
//! while the rows already obtained are still printed. With
//! `SIMVEC_BENCH_DETERMINISM=1` the whole pipeline runs twice and the two
//! runs' counters must be identical, otherwise the extra `determinism` row is
//! reported as a mismatch. Rows are `invalid` when the 1-minute host load
//! exceeds `0.75 x ncpu`.
//!
//! Run: `cargo bench -p simvec --bench alloc_stats_bench`
//!
//! Run convention: default is the full 10k-point run; `QUICK=1` shrinks to
//! 1k points / 20 queries for a seconds-long smoke run.

#[path = "report.rs"]
#[allow(dead_code)]
mod report;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use rand::{Rng, SeedableRng};

/// Counting wrapper around the system allocator; overhead is two relaxed
/// atomic adds per allocation, fine for a dedicated reporting binary.
struct CountingAllocator;

static ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
static DEALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
static DEALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = System.alloc(layout);
        if !ptr.is_null() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        DEALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        DEALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

#[derive(Clone, Copy, Default)]
struct Snapshot {
    alloc_count: u64,
    alloc_bytes: u64,
    dealloc_count: u64,
    dealloc_bytes: u64,
}

fn snapshot() -> Snapshot {
    Snapshot {
        alloc_count: ALLOC_COUNT.load(Ordering::Relaxed),
        alloc_bytes: ALLOC_BYTES.load(Ordering::Relaxed),
        dealloc_count: DEALLOC_COUNT.load(Ordering::Relaxed),
        dealloc_bytes: DEALLOC_BYTES.load(Ordering::Relaxed),
    }
}

fn delta_since(base: Snapshot) -> Snapshot {
    let now = snapshot();
    Snapshot {
        alloc_count: now.alloc_count - base.alloc_count,
        alloc_bytes: now.alloc_bytes - base.alloc_bytes,
        dealloc_count: now.dealloc_count - base.dealloc_count,
        dealloc_bytes: now.dealloc_bytes - base.dealloc_bytes,
    }
}

const DIM: usize = 64;
const POINTS: usize = 10_000;
const QUERIES: usize = 200;

const PHASE_NAMES: [&str; 4] = [
    "ingest (batched upsert)",
    "hnsw build",
    "search xN unfiltered",
    "search xN filtered-miss",
];

fn phase_row(s: Snapshot, ms: f64) -> report::Row {
    report::Row::new()
        .timing("ms", ms)
        .fixed("allocs", s.alloc_count)
        .fixed("alloc_bytes", s.alloc_bytes)
        .fixed("frees", s.dealloc_count)
        .fixed("free_bytes", s.dealloc_bytes)
}

/// Run every phase in order. On the first failure returns the index of the
/// failing phase together with the rows produced before it.
fn pipeline_inner(
    points: usize,
    n_queries: usize,
) -> Result<Vec<report::Row>, (usize, String, Vec<report::Row>)> {
    let mut out: Vec<report::Row> = Vec::new();
    let fail = |idx: usize, msg: String, rows: Vec<report::Row>| (idx, msg, rows);

    // Warm-up: engine open + first-touch pages, excluded from every phase.
    let t_started = Instant::now();
    let dir = match tempfile::tempdir() {
        Ok(d) => d,
        Err(e) => return Err(fail(0, format!("tempdir: {e}"), out)),
    };
    let engine = match simvec::LocalVectorEngine::open(dir.path().join("vec")) {
        Ok(e) => e,
        Err(e) => return Err(fail(0, format!("engine open: {e}"), out)),
    };
    let cfg = simvec::CollectionConfig::new(DIM, simvec::DistanceMetric::Euclid)
        .with_index_type(simvec::IndexType::HNSW);
    if let Err(e) = engine.create_collection("col", &cfg) {
        return Err(fail(0, format!("create_collection: {e}"), out));
    }
    eprintln!("[phase] setup: {:?}", t_started.elapsed());

    let mut rng = rand::rngs::StdRng::seed_from_u64(7);

    // Phase 1: batched ingest.
    let base = snapshot();
    let t_phase = Instant::now();
    for chunk in (0..points).step_by(1_000) {
        let batch: Vec<simvec::VectorPoint> = (chunk..(chunk + 1_000).min(points))
            .map(|i| {
                simvec::VectorPoint::new(
                    i as u64,
                    (0..DIM).map(|_| rng.gen_range(-1.0..1.0)).collect(),
                )
            })
            .collect();
        if let Err(e) = engine.upsert_batch("col", &batch) {
            return Err(fail(0, format!("upsert_batch: {e}"), out));
        }
    }
    let ms = t_phase.elapsed().as_secs_f64() * 1e3;
    eprintln!("[phase] ingest: {:?}", t_phase.elapsed());
    out.push(phase_row(delta_since(base), ms));

    // Phase 2: HNSW graph build.
    let base = snapshot();
    let t_phase = Instant::now();
    match engine.build_index("col") {
        Ok(true) => {}
        Ok(false) => return Err(fail(1, "build_index reported nothing to build".to_string(), out)),
        Err(e) => return Err(fail(1, format!("build_index: {e}"), out)),
    }
    let ms = t_phase.elapsed().as_secs_f64() * 1e3;
    eprintln!("[phase] build: {:?}", t_phase.elapsed());
    out.push(phase_row(delta_since(base), ms));

    let queries: Vec<Vec<f32>> = (0..n_queries)
        .map(|_| (0..DIM).map(|_| rng.gen_range(-1.0..1.0)).collect())
        .collect();

    // Phase 3: unfiltered ANN queries.
    let base = snapshot();
    let t_phase = Instant::now();
    for q in &queries {
        if let Err(e) = engine.search(
            "col",
            &simvec::SearchQuery::new(q.clone(), 10).with_knn(10, Some(40)),
        ) {
            return Err(fail(2, format!("search unfiltered: {e}"), out));
        }
    }
    let ms = t_phase.elapsed().as_secs_f64() * 1e3;
    eprintln!("[phase] search unfiltered: {:?}", t_phase.elapsed());
    out.push(phase_row(delta_since(base), ms));

    // Phase 4: highly-selective filtered queries (worst case: retry chain).
    let base = snapshot();
    let t_phase = Instant::now();
    let filter =
        simvec::VectorFilter::new().must(simvec::FilterCondition::match_value("tag", "missing"));
    for (i, q) in queries.iter().enumerate() {
        if let Err(e) = engine.search(
            "col",
            &simvec::SearchQuery::new(q.clone(), 10)
                .with_filter(filter.clone())
                .with_knn(10, Some(40)),
        ) {
            return Err(fail(3, format!("search filtered: {e}"), out));
        }
        if (i + 1) % 100 == 0 {
            eprintln!(
                "[phase] filtered {}/{}: {:?}",
                i + 1,
                n_queries,
                t_phase.elapsed()
            );
        }
    }
    let ms = t_phase.elapsed().as_secs_f64() * 1e3;
    eprintln!("[phase] search filtered: {:?}", t_phase.elapsed());
    out.push(phase_row(delta_since(base), ms));

    Ok(out)
}

fn run_catching(
    points: usize,
    n_queries: usize,
) -> Result<Vec<report::Row>, (usize, String, Vec<report::Row>)> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pipeline_inner(points, n_queries)
    })) {
        Ok(result) => result,
        Err(payload) => {
            let msg = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "non-string panic payload".to_string());
            Err((0, format!("panic: {msg}"), Vec::new()))
        }
    }
}

fn main() {
    // Fast smoke gears: full run keeps the issue's 10k-point scale, QUICK=1
    // drops to 1k points so the report finishes in seconds.
    let (points, n_queries) = if std::env::var("QUICK").is_ok() {
        (1_000, 20)
    } else {
        (POINTS, QUERIES)
    };

    println!(
        "\n=== allocation stats ({} points, dim {}, {} queries, repeats={}) ===",
        points, DIM, n_queries, report::repeats()
    );

    let load = report::load_avg();
    let ncpu = report::ncpu();
    let mut statuses = Vec::new();
    let first = run_catching(points, n_queries);
    let (rows, failed): (Vec<report::Row>, Option<(usize, String)>) = match &first {
        Ok(rows) => (rows.clone(), None),
        Err((idx, msg, rows)) => (rows.clone(), Some((*idx, msg.clone()))),
    };
    for (i, name) in PHASE_NAMES.iter().enumerate() {
        let res: Result<report::Row, String> = if let Some((idx, msg)) = &failed {
            if i < *idx {
                rows.get(i).cloned().ok_or_else(|| format!("missing row {i}"))
            } else if i == *idx {
                Err(msg.clone())
            } else {
                Err(format!("skipped after phase {idx} failed: {msg}"))
            }
        } else {
            rows.get(i).cloned().ok_or_else(|| format!("missing row {i}"))
        };
        statuses.push(report::report_reps(name, vec![res], load, ncpu));
    }

    if report::determinism() {
        let second = run_catching(points, n_queries);
        let status = match (&first, &second) {
            (Ok(a), Ok(b)) => {
                let mut mismatch = None;
                for (i, (ra, rb)) in a.iter().zip(b.iter()).enumerate() {
                    for (ca, cb) in ra.fixed.iter().zip(rb.fixed.iter()) {
                        if ca.0 != cb.0 || ca.1 != cb.1 {
                            mismatch = Some(format!(
                                "mismatch: phase {} {} {} vs {}",
                                PHASE_NAMES[i], ca.0, ca.1, cb.1
                            ));
                            break;
                        }
                    }
                    if mismatch.is_some() {
                        break;
                    }
                }
                match mismatch {
                    Some(m) => report::report_reps(
                        "determinism(run1==run2)",
                        vec![Err(m)],
                        load,
                        ncpu,
                    ),
                    None => report::report_reps(
                        "determinism(run1==run2)",
                        vec![Ok(report::Row::new().fixed("phases_equal", a.len()))],
                        load,
                        ncpu,
                    ),
                }
            }
            (Err((_, msg, _)), _) | (_, Err((_, msg, _))) => report::report_reps(
                "determinism(run1==run2)",
                vec![Err(format!("run failed: {msg}"))],
                load,
                ncpu,
            ),
        };
        statuses.push(status);
    }

    report::summary(&statuses);
}
