# AGENTS.md

simvec is a local vector search engine. Dense collections use HNSW/IVF with exact-scan fallback; WAL provides durability and data files are primarily mmap-backed. The C ABI is built with `--features c_api` and all native bindings wrap it; `cli/` is a separate Cargo package that calls only the public Rust API.

## Commands

- `cargo build` builds the rlib; `cargo build --features c_api` builds the C ABI and must run before any binding test.
- `sh scripts/build-cli.sh` builds the CLI; `cargo test --manifest-path cli/Cargo.toml --target-dir target` runs CLI tests.
- `cargo test -p simvec` runs library and integration tests; `SIMVEC_FAULT=<point>[,<point>] cargo test` arms a crash window. Points are defined in `src/storage/fault.rs`; the matrix is in `tests/fault_injection_test.rs`.
- `cargo bench -p simvec` runs benchmarks; `QUICK=1` is a seconds-long smoke run and its numbers must not be compared with full benchmarks or across machines.
- No rustfmt/clippy config; defaults apply. `scripts/publish.sh [--dry-run]` publishes to crates.io.

## Layout

`src/engine` (LocalVectorEngine, maintenance worker) · `src/storage` (CollectionStore and sub-stores) · `src/index` (HNSW/IVF, persistence, vector access) · `src/distance` (distance kernels) · `src/kind_store`, `src/named_store` (multi-space) · `src/c_api` + `include/simvec.h` · `src/memory_engine` + `src/wasm_api` (wasm) · `cli/` · `bindings/{python,js,go,java,r,wasm}` · `docs/binding-matrix.md`.

## API rules

- **Score contract:** public scores are higher-is-better; internal distances are lower-is-better. New paths must preserve this contract.
- Read thresholds and limits only through `SearchQuery::score_threshold()` and `SearchQuery::effective_limit()`, never through raw fields. For `Range`, the bound is `radius` and the cap is `max_results` (falling back to `limit`). Every store entry point calls `validate_thresholds()` first; non-finite values return `InvalidConfig`. `TopK(n)` is `limit = n` with no threshold.
- `reject_exact_query_controls()` is the single query-control boundary: named/kind collections accept `KNN`, `Range` and `TopK`, but reject `nprobe` and per-query quantization overrides. Non-finite `radius` is `InvalidConfig` at every entry. Pagination always uses `query.limit`; the top-K heap width uses `effective_limit()`.
- `create` validates element dtypes; an encoding with no distance mapping (for example `Turbo`) is rejected at creation time.
- `naive` is the correctness baseline for distance kernels; new kernels must agree within 1e-4. `simd_portable` currently delegates to naive.
- `include/simvec.h` is committed. `build.rs` regenerates it only when `c_api` is enabled and cbindgen is available. After changing `src/c_api`, regenerate the header and update `docs/binding-matrix.md` plus affected bindings.
- Non-wasm bindings are FFI over the cdylib: build with `--features c_api` first, then point `SIMVEC_LIB` (or the fallback paths under `target/debug|release`) at it. JS needs Node 22+ `--experimental-ffi`; Java needs `build-native.sh` then `mvn test`; R uses `R CMD INSTALL`; wasm needs the `wasm32-unknown-unknown` target and `npm run build` in `bindings/wasm`.
- The CLI uses only public `LocalVectorEngine`/`types` APIs: no C ABI, no `c_api` feature, and no private core modules. JSON DTOs live in the CLI package and convert to public types.
- `target_arch = "wasm32"` compiles out `engine`/`storage`/`index`/`kind_store`/`named_store`/`c_api`; native-only code must stay behind those cfgs.

## Storage layout

- A collection root holds `generation.bin`, a shared `wal/`, `.lock`, and a type marker. Serving files live in `generations/g<20-digit id>/`; `.g*-staging/` is unpublished and ignored on open.
- Dense data is split into `segments/<start>/` directories containing `vectors.bin` + `vector_dtype.bin`, `keys.bin`, `tombstones.bin`, `id_tracker.bin`, and `payloads_store/`. `vectors.bin` stores native bytes for the declared dtype; the dtype header is authoritative layout metadata. Frozen segments serve id lookups from sorted cold views (binary search, numeric/uuid split); only the appendable tail stays in the hash map. Derived files include `segments.json`, `payload_indexes.json`, `field_indexes.bin`, optional quantization files, and per-segment `hnsw_seg_*` / `ivf_seg_*` / `quant_seg_*`.
- `field_indexes.bin` is bound to a generation and lsn. A version, lsn, or definition mismatch discards it and rebuilds from authoritative data.
- `kind`/`named` space configuration lives in checksummed `spaces.json` (v3) inside the generation: per-space `index`, `quantization`, `dtype`, plus sparse `sparse_index_type`, `sparse_datatype`, `sparse_dtype_params`, a persisted `space_order`, and the collection byte quotas `soft_bytes`/`max_bytes`. Vectors are columnar under `spaces/<space>/segments/<start>/points.bin`; sparse postings are under `spaces/<space>/postings/` (v3; the `Mmap` tier uses a sorted fixed-width `dict.bin` mapped and binary-searched instead of a resident `HashMap`); payloads use the reserved `_payloads` space.
- Multi vectors live in a per-space `MultiArena`: `spaces/<space>/arena/vectors.bin` holds flattened sub-vectors and `offsets.bin` holds `{offset, count, capacity}`. Capacity is reused in place when it fits and appended only when needed. A named point's `arena_slots` are separate from its point slot; compaction repacks both.
- Payloads use gridstore-style pages with a tracker, journal, and bitmask. Every value carries CRC and a codec byte; LZ4 is the default compression. Overwrites are copy-on-write: retired blocks drain at checkpoint after the new pointers are saved, so published pages stay immutable between checkpoints. Configuration is in `payloads_store/config.json`.
- File version is 1 everywhere. Bad magic, CRC, or version yields `CorruptData` or a discarded derived file; no legacy layout reader exists.
- `*.rebuild-*`, `.old-*`, and `.suspect-*` are crash-recovery scratch directories. They are never opened and should not be scanned as serving data in tests.

## Commits and recovery

- `generation.bin` (checksummed `{version, generation, lsn}`) is the single commit point. Dense checkpoint flushes dirty segments in parallel and advances each segment's persisted watermark independently. ACK is the minimum segment watermark, clamped by the generation lsn and live WAL pins, and is published in `wal/acked-lsn` before truncation. A single segment failure leaves ACK unadvanced and maintenance unhealthy without poisoning writes.
- A visible id tracker only names durable bytes: entries newer than a segment frontier are published as unknown and re-derived by WAL replay. The dense checkpoint gate covers publication only (tracker, `meta.bin`, `segments.json`, log marker), not the bulk fsync.
- The WAL is a directory: `wal/<20-digit first-lsn>.bin` with a 32-byte header, 8-byte-aligned records, chained CRC, and a zero length prefix for preallocated slack or a torn tail. A transaction never spans segments. Large fields are stored in `wal/blobs-<first-lsn>.bin` shards named after the segment whose records reference them; shards are removed with their segments during checkpoint truncation.
- Replay scans mmaps sequentially; there is no record index. Only the last segment may end mid-record. Damage in an earlier segment, or a gap/overlap in segment lsns, is `CorruptData`. Checkpoint and compaction markers use freshly allocated LSNs. The commit queue is the only bulk LSN assigner and rolls back on failure, so there are no holes.
- Each collection holds an advisory `flock` on the root `.lock` for its lifetime. Same-process handles share it by `(dev, ino)` with a refcount; another process fails immediately; the OS releases it on exit.
- Failure after generation publish but before the in-memory switch poisons the store, which stays read-only until reopen.
- Slot allocation is append-only. Overwriting an id allocates a new slot and tombstones the old one; a free slot in the appendable tail is preferred before `meta.next_slot`, and complete segments are never reclaimed. `meta.next_slot` is a high-water mark; capacity and admission use `live_count`. During replay, an upsert of a known id writes back into the tracker's slot to stay idempotent. Named `patch` is the only in-place exception: it does not allocate a slot or tombstone, and relinks the dense HNSW node while rewriting only the patched sparse spaces' postings.

## Indexes, maintenance, and observability

- Admission pairs point and byte quotas: `max_points` bounds live points with `CapacityExceeded`, `soft_bytes` only warns and degrades background work while writes still succeed, `max_bytes` rejects growth with `InsufficientSpace`. Estimates reuse `memory_estimate` plus WAL bytes; replay, reads, deletes, checkpoints and snapshots bypass quotas, and `CollectionInfo`/`MaintenanceStatus` report used, soft, hard and the soft-crossed flag with `Yellow` status.
- One `vector-maintenance` pool scans every `maintenance_tick_secs` (default 30) and serves two queues: priority (`Checkpoint`, `Drain`) and bulk (`Build`, `Compact`). `maintenance_build_workers == 0` (default) keeps one shared worker and the historical serial behavior; a positive value spawns a dedicated bulk pool beside the `maintenance_checkpoint_workers` priority pool. A per-collection execution guard keeps one job per collection at a time, bulk jobs yield to a queued same-collection checkpoint, and per-collection dedup keys prevent duplicate jobs. Named/kind WAL checkpoints are enqueued as `checkpoint:{name}` jobs, so the write path does not run fsync. `build_memory_budget_bytes` (default unset) skips dense index/quant builds and compaction graph staging over budget while keeping exact scan.
- Compaction stages a whole new generation and then publishes it, switches handles, poisons on failure, and truncates the WAL. Named/kind use the same path split into plan (short lock to copy the slot table), stage (gate only for all I/O), and publish (short lock for the O(1) handle swap). The plan is rechecked before publish and an inconsistent state returns `Internal`. Current compaction rewrites the whole generation; segment-level reuse is not available.
- Dense HNSW/IVF indexes are derived: one file per complete segment, with segment-local ids mapped through `slot_base`. A corrupt or missing file only drops ANN for that segment. Frozen segments serve search from a resident compressed-link view (no heap nodes); the first mutation of a segment materializes a heap graph, overwrites only bump staleness. Deletes heal affected neighborhoods; 256 accumulated tombstones trigger a whole-graph repair, and compaction is a full repair. Incomplete tails stay pending and are scanned exactly.
- HNSW auto-enables past `full_scan_threshold` (default 10000). Graph files store topology; adjacency is delta-varint compressed and read through mmap into the resident view (heap graphs only exist transiently for builds and mutated segments). Compaction migrates topology through `old_to_new` and repairs edges into reclaimed slots.
- Named dense spaces own `spaces/<space>/ann/hnsw.bin`, storing topology only and no vector copy. Build, probe, insert, and heal resolve vectors through `VectorAccess` from authoritative columns. Flat/sparse/multi spaces do not use dense ANN; multi uses exact MaxSim and sparse uses postings plus exact scan.
- Quantization affects only HNSW traversal order; returned scores are always recomputed from authoritative vectors. `decode_typed_into` is the zero-allocation typed decoder; ANN `distance_to` and `distance_between` use thread-local scratch buffers, while `get()` remains the materializing path.
- `maintenance_status` reports per-segment water marks for dense and per-space state for named/kind, including durable lsn, ANN state, garbage ratios, WAL blob bytes, gate wait, maintenance errors, and the byte quota tuple. New `SpaceStatus`, `CollectionInfo` and quota fields use `#[serde(default)]`.
- `snapshot_to` pins WAL ACK, copies the serving generation and WAL valid prefix under the maintenance lock and queue gate (not the store read lock), and writes a CRC-checked `snapshot.json`. It uses FICLONE when available and hard-links entries with matching version, length, and CRC; snapshots are always self-contained. The C ABI exports four snapshot functions; wasm uses its own OPFS JSON snapshot.

## Documentation maintenance

When project structure, build/test commands, architecture boundaries, or development conventions change, update this file in the same change: replace stale statements rather than appending a change history. Put incident reports, benchmark tables, and experiment notes in linked documents.
