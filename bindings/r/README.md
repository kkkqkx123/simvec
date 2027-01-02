# simvec R binding (C over libsimvec)

Thin R binding around the simvec C API. Prebuilt source packages built by
`tools/ci/package_r.sh` embed static `libsimvec.a` archives under
`inst/libs/<platform-key>/` and vendor `src/simvec.h`; installing them only
needs a C toolchain for the thin R bridge. Source checkouts can still build
the Rust dynamic library first and install against it.

```sh
cargo build --features c_api
R CMD INSTALL bindings/r
Rscript bindings/r/tests/smoke.R
```

`configure` resolves the library by checking the `SIMVEC_LIB` environment
variable first (naming the library file explicitly), then the bundled
`inst/libs/<platform-key>/libsimvec.a` (or bundled shared library), then the
`target/debug` and `target/release` outputs under the workspace root. Bundled
static archives are linked directly into the R bridge, so no runtime library
path is needed; the workspace dynamic fallback keeps its absolute run path.
Against a custom location later, override with `SIMVEC_LIB` at install time or
`LD_LIBRARY_PATH` at run time. A missing library fails `configure` with the
tried locations.

Configs, filters, payloads and queries are plain lists serialized with
jsonlite to the JSON shapes the Rust side already understands. Vectors
are numeric vectors crossing the boundary as contiguous float32 arrays
with narrowing conversion; keep ids as strings and convert integer ids
with `as.character` before calling.

Function names are snake case and map one-to-one onto the C API:

| R | C API |
|---|---|
| `simvec_create_collection` / `simvec_delete_collection` / `simvec_collection_exists` / `simvec_list_collections` / `simvec_collection_info` / `simvec_collection_config` / `simvec_update_index_and_quantization` | `simvec_create_collection` et al |
| `simvec_upsert` / `simvec_upsert_batch` / `simvec_upsert_batch_raw` / `simvec_delete` / `simvec_delete_batch` / `simvec_delete_by_filter` | `simvec_upsert` et al |
| `simvec_set_payload` / `simvec_merge_payload` / `simvec_set_payload_field` / `simvec_update_named_vectors` / `simvec_apply_txn` / `simvec_delete_payload_keys` | `simvec_set_payload` et al |
| `simvec_create_payload_index` / `simvec_delete_payload_index` / `simvec_list_payload_indexes` | `simvec_create_payload_index` et al |
| `simvec_search` / `simvec_search_named` / `simvec_search_sparse` / `simvec_search_vector` / `simvec_search_vector_ex` / `simvec_search_vector_packed` / `simvec_search_vector_packed_ex` / `simvec_get` / `simvec_count` / `simvec_count_by_filter` / `simvec_scroll` / `simvec_scroll_by_filter` | `simvec_search` et al |
| `simvec_health` / `simvec_engine_info` | `simvec_health` / `simvec_engine_info` |
| `simvec_build_index` / `simvec_build_quantization` / `simvec_has_index` / `simvec_has_quantization` / `simvec_drop_index` / `simvec_drop_published_index` / `simvec_compact` / `simvec_drain_pending` / `simvec_set_bulk_loading` / `simvec_collection_metrics` / `simvec_collection_metrics_openmetrics` / `simvec_process_metrics` / `simvec_process_metrics_openmetrics` / `simvec_reset_metrics` / `simvec_search_stats` / `simvec_maintenance_status` / `simvec_run_maintenance_sweep` | `simvec_build_*` et al |
| `simvec_promote_temp_collection` / `simvec_restore_promote_backup` / `simvec_list_temp_collections` / `simvec_list_old_backups` | `simvec_promote_temp_collection` et al |
| `simvec_snapshot_collection` / `simvec_snapshot_collection_incremental` / `simvec_verify_snapshot` / `simvec_restore_snapshot` | `simvec_snapshot_collection` et al |
| `simvec_set_default_hnsw_config` / `simvec_get_default_hnsw_config` / `simvec_set_default_ivf_config` / `simvec_get_default_ivf_config` / `simvec_set_default_quantization_config` / `simvec_get_default_quantization_config` | `simvec_set_default_*` et al |

Error mapping: all 13 non-zero status codes signal typed conditions carrying the
`simvec_error` base class (`simvec_generic_error`, `simvec_internal_error`,
`simvec_no_memory_error`, `simvec_io_error`, `simvec_corrupt_data_error`,
`simvec_not_found`, `simvec_already_exists`, `simvec_invalid_config`,
`simvec_invalid_dimension`, `simvec_misuse`, `simvec_non_finite_error`,
`simvec_capacity_exceeded`, `simvec_filter`), with the numeric code kept in the
message and in the `code` field. Use `simvec_code()` or the `is_not_found()` /
`is_corrupt_data()` / `is_io_error()` / `is_non_finite()` family to branch
without parsing message text. `simvec_search_vector_packed` keeps the legacy
options; `simvec_search_vector_packed_ex` adds explicit threshold, offset and
Range cap controls. `simvec_search_named` and `simvec_search_sparse` are
convenience wrappers over `simvec_search`. File snapshots are dense-only;
named/kind collections signal `simvec_invalid_config`. The
`simvec_last_code()` and `simvec_last_message()` accessors expose the
most recent native status without signalling, useful for logging around
handled failures.

Engines are environments holding one external pointer. `simvec_close()`
is idempotent, and a finalizer closes engines the caller forgot to close,
but explicit closing is still expected:

```r
engine <- simvec_open("./data")
on.exit(simvec_close(engine))
simvec_create_collection(engine, "docs", list(vector_size = 4, distance = "Cosine"))
simvec_upsert(engine, "docs", "1", c(1, 0, 0, 0), list(title = "hello"))
print(simvec_search_vector(engine, "docs", c(1, 0, 0, 0), 5))
```

`simvec_open()` accepts an optional partial `StorageConfig` as a named list
or JSON string; unknown fields are rejected:

```r
engine <- simvec_open("./data",
  storage = list(memory_budget_bytes = 2^30, max_query_limit = 100))
```

Notes: numeric vectors narrow from double to float32; counts cross as
doubles and stay exact below 2^53. Scalar string arguments must not be
`NA`; nested `NA` inside payloads serializes to JSON null. One-element
vectors inside batch JSON unbox to scalars under `auto_unbox`, so wrap
length-1 vectors in `I()` for single-dimension collections. The same
engine object must not be shared across parallel workers; use one engine
per process.

A platform-universal R source package with embedded static libraries is
produced by `tools/ci/package_r.sh` (see
`docs/plan/prebuilt-native-packaging.md`). For local development keep pairing
the `cargo build --features c_api` output above against the same checkout,
keeping binding and library from the same source.
