# simvec

[中文文档](README_zh.md)

`simvec` is a local vector search engine library for Rust: HNSW-first ANN search with exact-scan fallback, WAL-backed durability, and mmap-based vector storage — all in a single process, with no external services.

## Features

- **HNSW by default, exact scan before promotion.** Collections created with `CollectionConfig::new` use the HNSW tier; they serve brute-force exact scan until the live-point count crosses `full_scan_threshold` (default 10 000, matching Qdrant's default), then are automatically promoted to the published HNSW graph. `FLAT` collections stay on exact scan permanently.
- **HNSW index, plus opt-in IVF-Flat.** HNSW supports concurrent build (`max_indexing_threads`), iterative filtered-scan expansion, staleness rebuilds, and pending-slot draining. IVF-Flat is an explicit opt-in for large batch-oriented collections (`auto_promotion` off by default), with automatic `lists` selection, `nprobe` per query, and drift-triggered rebuilds.
- **WAL-backed durability.** Every mutation is appended and fsynced before it is applied to memory; replay is idempotent, so crash recovery can re-apply transactions without double-applying data. Coordinated transactions land in `LocalVectorEngine::apply_txn`.
- **Simulated two-phase publish.** Index builds write to `*.rebuild-*` scratch directories, publish atomically, and keep `.old-*` backups for reverse recovery (`restore_promote_backup`).
- **Payload storage with filtering.** Full JSON payloads, optional payload field indexes, and a rich filter language: match, range, values-count, geo (radius / bounding box), nested conditions, and `must` / `should` / `must_not` combinators.
- **SIMD distance kernels.** AVX2+FMA and AVX-512 on x86-64, NEON on aarch64, with a naive fallback that always serves as the correctness baseline. Metrics: Cosine, Euclid, Dot, Manhattan.
- **Quantization.** Scalar, binary and product quantization with k-means codebook training, used as a search accelerator (exact scores are always recomputed).
- **Tombstones and compaction.** Deletes are logical; `compact_collection` physically reclaims slots. A background maintenance worker runs builds, compaction, drift sweeps, and HNSW promotion every 30 s.
- **Metrics.** Per-collection `MetricsSnapshot` with search path counters (scan / IVF / HNSW, retries, fallbacks). Optional `lock-metrics` feature instruments lock wait times for contention investigations.

## Usage

```rust
use simvec::{
    CollectionConfig, DistanceMetric, LocalVectorEngine, SearchQuery, VectorPoint,
};

// Open (or create) an engine rooted at a directory. Every collection is a
// subdirectory; existing collections are loaded on open.
let engine = LocalVectorEngine::open("./data")?;

// Create a collection: 384-dim cosine, default HNSW tier.
let config = CollectionConfig::new(384, DistanceMetric::Cosine);
engine.create_collection("docs", &config)?;

// Upsert points (WAL-backed; fsync before applying to memory).
let point = VectorPoint::new("doc-1", vec![0.1; 384])
    .with_payload_kv("title", "hello".into());
engine.upsert("docs", point)?;

// Search. Scores follow the crate-wide contract: higher is better.
let query = SearchQuery::new(vec![0.1; 384], 10);
let results = engine.search("docs", &query)?;
for r in &results {
    println!("{} -> {}", r.id, r.score);
}
```

Filtering, kNN mode, range queries, pagination, and payload projection are builders on `SearchQuery`:

```rust
use simvec::{FilterCondition, SearchQuery, VectorFilter};

let filter = VectorFilter::new().must(FilterCondition::match_value("color", "red"));
let query = SearchQuery::new(vec![0.1; 384], 10)
    .with_knn(10, Some(64))                       // kNN with explicit ef_search
    .with_filter(filter)
    .with_score_threshold(0.5)
    .with_payload_include(vec!["title".into()]);
```

## Architecture

| Module | Responsibility |
|--------|----------------|
| `engine` | `LocalVectorEngine`: collection registry, WAL-backed mutations, background maintenance worker, publish / promote / recovery |
| `storage` | `CollectionStore`: one collection directory — vectors (mmap), payloads, WAL, tombstones, metadata, payload indexes, quantization, search |
| `index` | HNSW graph, IVF (k-means), and index persistence |
| `distance` | Distance kernels (AVX2 / AVX-512 / NEON / naive) and the score contract |
| `filter` / `filter_cond` | Filter evaluation and condition types |
| `metrics` | `MetricsSnapshot` and search-path instrumentation |
| `types` | Shared type surface (also used by the remote Qdrant backend) |

### Vector space model

A collection declares a `name -> space parameters` map. Each space independently selects dense, sparse or multi vectors with its own dimension and distance; a single-vector collection is just the map with the default empty-name space. Points carry every space in one `vectors` map, queries target one or more spaces, and multi-target searches fuse rankings with RRF. `VectorPoint::vector()` and `SearchQuery::primary_vector()` are read-only shortcuts for the dense single-space path.

Sparse spaces have no vocabulary bound and accept unsorted unique indices, which are normalized on write and on query; posting weights are accumulated directly during search with filter-aware skipping and top-k truncation. Multi vectors are stored as `flat + dim` and compared with MaxSim; Multi kind collections and named collections' Multi spaces both use a per-space offset arena (`vectors.bin` + `offsets.bin`) so updates reuse reserved capacity in place (named points keep a stable arena slot per space even when sparse postings force a new point slot). Each named space carries its own `index` and `quantization` configuration (via `with_index` / `with_quantization`): a dense space with HNSW gets its own graph plus, when quantized, its own scalar-int8 or binary code file (`spaces/<space>/quant/`) that accelerates graph traversal while every returned score is still recomputed from the authoritative vectors; Flat, sparse and multi spaces stay on exact scan, and unsupported combinations (including product quantization for a named space) are rejected at configuration time. Spaces are physically stored column-by-column, so a partial upsert of an existing point overwrites only the declared spaces and preserves the rest; new points must declare every space. Named search echoes the full vector map when `with_vector` is set, selected spaces can also be patched incrementally (`update_named_vectors`, also over C ABI). Kind and named collections are compacted **automatically in the background** once the tombstoned-slot ratio reaches 20% with at least 1000 dead slots (`needs_compaction`); `compact_collection` stays available to force a pass immediately or to reclaim below that threshold.

### Storage layout

Each collection is a directory under the engine root holding `generation.bin`, the shared `wal/`, `.lock` and a type marker; serving files live in `generations/g<20-digit id>/` and include `meta.bin`, `segments.json`, `vectors.bin` (mmap'd raw f32 rows), `keys.bin`, tombstones, payload store and per-segment index artifacts (`hnsw_seg_*`, `ivf_seg_*`, `quant_seg_*`). Deletes are tombstones; compaction builds a new generation in `.g*-staging/`, publishes the manifest, then switches in-memory handles. Rebuild scratch (`*.rebuild-*`), publish backups (`*.old-*`), and quarantined (`.suspect-*`) directories are never loaded into the serving registry — they exist only for crash recovery and inspection.

### Score contract

The engine ranks by an internal distance (smaller = nearer) and converts it to a similarity score on output. The score **is** the public contract: higher is better on every metric and backend, and `score_threshold` is a lower bound.

| metric | internal distance | output score |
|--------|-------------------|--------------|
| Euclid | `Σ(a-b)²` (squared, no sqrt) | `1/(1+sqrt(d²))` |
| Dot | `-Σ(a·b)` | `Σ(a·b)` |
| Cosine | `1 - similarity` clamped to `[-1, 1]` | `similarity` |
| Manhattan | `Σ\|a-b\|` | `1/(1+sqrt(d))` |

Cosine computes norms on the fly rather than normalizing at insert time: `vectors.bin` is the single copy of the data and `get()` / `with_vector` must return the original bytes.

## Feature flags

| Feature | Default | Description |
|---------|---------|-------------|
| `lock-metrics` | off | Compile in adjacency/list write-lock wait instrumentation; metrics flow through `MetricsSnapshot` |
| `simd_portable` | off | Portable `std::simd` kernel (unstable on stable Rust); currently delegates to `naive` as a placeholder until `std::simd` stabilizes |
| `wasm` | off | Browser in-memory engine via wasm-bindgen (`bindings/wasm`); no storage, index, or threading changes on the native path |

## Observability controls

| Control | Default | Meaning |
|---------|---------|---------|
| `SIMVEC_SLOW_QUERY_MS` | off | Count and log searches at or above this many milliseconds; logging never changes query behavior |
| `SIMVEC_METRICS_WINDOW_SECS` | 300 | Length of trailing latency windows for search, apply, checkpoint and compaction; `0` disables windows |
| `SIMVEC_QUERY_PROFILE` | off | One-shot HNSW probe breakdown on stderr for individual queries |

Latency percentiles use power-of-two nanosecond buckets, so p50/p95/p99 are bucket upper bounds within a factor of two; exact min/max are retained. `reset_collection_metrics` is not atomic as a group, like `pg_stat_reset`. On wasm, OS page-fault and disk gauges are `null` and trailing windows are empty. WASM uses the in-memory engine; its process gauges have no OS source.

## C API and language bindings

The `c_api` cargo feature exposes a stable C ABI over the same engine: every entry point returns an integer status code, inputs are borrowed, allocated outputs are released with `simvec_free_string`, and configs, queries, filters, payloads and results cross the boundary as JSON reusing the Rust serde shapes. The hand-maintained `include/simvec.h` mirrors the cbindgen output (`build.rs` regenerates it when cbindgen is available); build with `cargo build --features c_api`, default builds stay a plain Rust rlib. All five native bindings accept a partial `StorageConfig` (JSON/object) at open through `simvec_open_with_storage_json`, rejecting unknown fields.

`bindings/python` is a pure-Python ctypes wrapper over that C API. Platform wheels built by `tools/ci` embed the prebuilt `libsimvec` under `simvec/_native/<platform-key>/`; source checkouts still work by building the Rust dynamic library and pointing at it via `SIMVEC_LIB` (otherwise the loader checks the bundled directory and then `target/debug` / `target/release` next to the checkout). Configs, filters, payloads and queries are plain dicts, vectors accept any float sequence sent as contiguous float32 arrays, and `Engine` maps nonzero status codes to typed exceptions. Run the smoke tests with `SIMVEC_LIB=/path/to/libsimvec.so python -m pytest tests -q` from `bindings/python`.

`bindings/js` is the same shape in JavaScript with zero dependencies: it calls the C API through the Node.js built-in `node:ffi` module (Node 22+, run with `--experimental-ffi`), resolves `libsimvec` via `SIMVEC_LIB`, then the package-embedded `native/<platform-key>/` directory, then `target/debug` / `target/release`, and exposes an `Engine` class with camelCase methods and typed errors. Run the smoke tests with `SIMVEC_LIB=/path/to/libsimvec.so node --experimental-ffi --test tests/` from `bindings/js`.

`bindings/go` is a thin cgo wrapper over the same C API. The distributable module bundle built by `tools/ci/package_go.sh` embeds prebuilt static `libsimvec.a` archives under `native/<platform-key>/` and vendors `include/simvec.h` inside the module; a checkout also builds against `target/debug` / `target/release` (a C toolchain with cgo enabled is required). Configs, filters, payloads and queries are plain maps or serializable values encoded to the JSON shapes the Rust side already understands; vectors are `[]float32` slices crossing the boundary as contiguous arrays, with the `Float32s` helper for `[]float64` callers (narrowing conversion); point ids are strings. Method names follow Go exported camel case and map one-to-one onto the C API; all 13 non-zero status codes return typed errors wrapping `SimvecError` with the numeric code kept. `Engine` instances are safe for concurrent use except that `Close` must not run concurrently with in-flight calls. Build and test with:

```sh
cargo build --features c_api
cd bindings/go && go test ./...
```

Override the library location with `CGO_CFLAGS`, `CGO_LDFLAGS`, or `LD_LIBRARY_PATH` instead of relying on the bundled / default search paths.

`bindings/java` is a JNI wrapper over the same C API. The packaged jar built by `tools/ci/package_java.sh` embeds a self-contained JNI bridge (Rust static library linked in) for each platform under `io/simvec/native/<platform-key>/`, extracted to a temp cache and loaded at runtime; source checkouts still build the Rust dynamic library and the JNI bridge first (a C toolchain with the JDK headers is required for the bridge). The loader resolves the bridge by checking the `simvec.jni.lib` system property first, then the `SIMVEC_JNI_LIB` environment variable, then the classpath-bundled resource, then the `target/debug` and `target/release` outputs under the workspace root, and finally `java.library.path`; when `SIMVEC_LIB` names an explicit Rust library path, that file is preloaded so the bridge resolves against it. Configs, filters, payloads and queries are plain maps or lists encoded to the JSON shapes the Rust side already understands; vectors are `float[]` slices crossing the boundary as contiguous arrays, with `double[]` overloads copying with narrowing conversion; point ids are strings. Method names follow Java camel case and map one-to-one onto the C API; all 13 non-zero status codes throw typed subclasses of `SimvecError` with the numeric code kept in the message and in `getCode()`. `Engine` instances are safe for concurrent use (every method is synchronized). Build and test with:

```sh
cargo build --features c_api
sh bindings/java/scripts/build-native.sh
cd bindings/java && mvn test
```

`bindings/r` is an R package over the same C API. The packaged tarball built by `tools/ci/package_r.sh` embeds prebuilt static `libsimvec.a` archives under `inst/libs/<platform-key>/` and vendors `src/simvec.h`; installing it only needs a C compiler to build the thin R bridge. `configure` resolves the library by checking the `SIMVEC_LIB` environment variable first (naming the library file explicitly), then the bundled `inst/libs/<platform-key>/`, then the `target/debug` and `target/release` outputs under the workspace root. Configs, filters, payloads and queries are plain lists serialized with jsonlite to the JSON shapes the Rust side already understands; vectors are numeric vectors crossing the boundary as contiguous float32 arrays with narrowing conversion; point ids are strings; counts cross as doubles. Function names are snake case `simvec_*` and map one-to-one onto the C API; all 13 non-zero status codes signal their own typed conditions carrying the `simvec_error` base class and numeric code. Engines are environments holding one external pointer. Build, install and smoke-test with:

```sh
cargo build --features c_api
R CMD INSTALL bindings/r
Rscript bindings/r/tests/smoke.R
```

Prebuilt native packaging is implemented in `tools/ci/` and described in `docs/plan/prebuilt-native-packaging.md`: one build job per platform produces the cdylib, static archive and self-contained JNI bridge, and the packaging scripts embed them into platform-tagged wheels, a universal npm tarball, a Go module bundle, a universal jar and an R source package.

`bindings/wasm` is a browser in-memory engine built from the same crate with the `wasm` feature: pure WebAssembly with no native dynamic library and no filesystem, so collections live for the page session and disappear on reload unless the caller persists a snapshot. It supports single-space Dense, Sparse and Multi collections, named multi-space layouts, partial named updates (`updateNamedVectors`), multi-target queries and fusion, sparse IDF and Multi MaxSim through single-threaded linear exact scan; `engineInfo()` reports `supported_kinds: ["Dense", "Sparse", "Multi"]` and `supports_named_spaces: true`. Index building, quantization, compaction and maintenance are compatible no-ops that always report not-effective; `updateIndexAndQuantization`, temporary-collection promote/restore and default-config setters throw typed `InvalidConfigError` (list helpers return empty arrays, default getters return `null`), and file snapshots are replaced by JSON snapshot export/import. `health()`, `engineInfo()`, `searchNamed()`, `searchSparse()`, `searchVectorEx()`, `searchVectorPacked()` / `searchVectorPackedEx()`, `upsertBatchRaw()`, `maintenanceStatus()` and `setBulkLoading()` are available. Build with `npm run build` inside `bindings/wasm` (the Rust side needs the `wasm32-unknown-unknown` target installed); the npm package ships pure JS only and `pkg/` is built by the caller. Persistence is explicit via `exportSnapshot` / `importSnapshot`, with the optional `persist.js` helper covering OPFS writes (temp file with read-back verification plus move when supported, falling back to verified direct overwrite, retaining the previous good snapshot as `.bak`), existence checks, cleanup, quota, persistence permission and debounced auto-save with page-hide flushing. Run the smoke flow with `node tests/smoke.mjs` after building. Basic usage:

```js
const engine = await Engine.create();
engine.createCollection("docs", { vector_size: 2, distance: "Dot" });
engine.upsert("docs", "a", [1, 0], { color: "red" });
const hits = engine.searchVector("docs", [1, 0], 10);
engine.close();
```

## Command-line shell

`cli/` is the `simvec-cli` workspace member (`cargo install simvec-cli`). It
uses the public `LocalVectorEngine` API directly, so it needs no C toolchain and
does not change the C ABI or any binding. Engine and shell share one workspace,
one lockfile and one version, so the shell is always built against the engine in
this checkout.

```sh
sh scripts/build-cli.sh             # target/release/simvec
target/release/simvec ./data         # interactive
target/release/simvec ./data "count docs"
target/release/simvec --batch ./data < commands.txt
target/release/simvec -f setup.simvec --stats ./data
target/release/simvec --storage '{"wal_segment_bytes":1048576,"wal_checkpoint_bytes":1048576,
  "compaction_threshold":0.3,"meta_save_interval":8,"payload_block_size":128,
  "payload_page_size":131072}' ./data "list"
```

Dot commands control the shell (`.open`, `.path`, `.tables`, `.schema`, `.mode`,
`.bail`, `.read`, `.stats`, `.max-rows`, `.quit`), while other commands map
one-to-one to engine API calls and take JSON arguments. Results render as
`json` (default), `pretty`, `jsonl`, `csv` or `raw`; `--max-rows` truncates data
rows; `import`/`export` move points through JSON, JSONL and CSV; `bulk_loading`,
`spaces` and `path` expose bulk-ingest windows, per-space state and the engine
root. A scripted run stops at the first error and exits with a classified code
(`2` usage, `3` not found, `4` already exists, `5` invalid, `6` corrupt, `7`
capacity, `8` io); `--error-format json` makes failures machine readable. See
`cli/README.md` for the full command list.

## Testing and benchmarks

```sh
cargo test -p simvec          # unit + integration tests
cargo bench -p simvec         # criterion benchmarks
```

Benchmarks cover vector scan, IVF, HNSW build and ingest, concurrent search,
allocation statistics, and persistence CRC overhead.

## License

Apache-2.0
