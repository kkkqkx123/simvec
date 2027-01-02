# simvec Python binding (ctypes over libsimvec)

Pure-Python ctypes wrapper around the simvec C API. Platform wheels built by
`tools/ci` embed the prebuilt `libsimvec` under `simvec/_native/<platform-key>/`;
source checkouts can still build the Rust dynamic library first and point the
wrapper at it.

```sh
cargo build --features c_api
SIMVEC_LIB=$PWD/target/debug/libsimvec.so python -m pytest bindings/python/tests -q
```

The loader resolves the library by checking `SIMVEC_LIB` first, then the
package-embedded `simvec/_native/<platform-key>/` directory, then the
`target/debug` and `target/release` outputs under the workspace root. A load
failure raises with the list of tried paths.

Configs, filters, payloads and queries are plain dicts serialized to the
JSON shapes the Rust side already understands. Vectors accept any
sequence of floats and cross the boundary as contiguous float32 arrays;
numpy arrays are used in place when available, otherwise the sequence is
copied into a temporary float32 buffer held for the duration of the call.

Method names map one-to-one onto the C API:

| Python | C API |
|---|---|
| `create_collection` / `delete_collection` / `collection_exists` / `list_collections` / `collection_info` / `collection_config` / `update_index_and_quantization` | `simvec_create_collection` et al |
| `upsert` / `upsert_batch` / `upsert_batch_raw` / `delete` / `delete_batch` / `delete_by_filter` | `simvec_upsert` et al |
| `set_payload` / `merge_payload` / `set_payload_field` / `update_named_vectors` / `apply_txn` / `delete_payload_keys` | `simvec_set_payload` et al |
| `create_payload_index` / `delete_payload_index` / `list_payload_indexes` | `simvec_create_payload_index` et al |
| `search` / `search_named` / `search_sparse` / `search_vector` / `search_vector_ex` / `search_vector_packed` / `search_vector_packed_ex` / `get` / `count` / `count_by_filter` / `scroll` / `scroll_by_filter` | `simvec_search` et al |
| `health` / `engine_info` | `simvec_health` / `simvec_engine_info` |
| `build_index` / `build_quantization` / `has_index` / `has_quantization` / `drop_index` / `drop_published_index` / `compact` / `drain_pending` / `set_bulk_loading` / `collection_metrics` / `collection_metrics_openmetrics` / `process_metrics` / `process_metrics_openmetrics` / `reset_metrics` / `search_stats` / `maintenance_status` / `run_maintenance_sweep` | `simvec_build_index` et al |
| `promote_temp_collection` / `restore_promote_backup` / `list_temp_collections` / `list_old_backups` | `simvec_promote_temp_collection` et al |
| `snapshot_collection` / `snapshot_collection_incremental` / `verify_snapshot` / `restore_snapshot` | `simvec_snapshot_collection` et al |
| `set_default_hnsw_config` / `get_default_hnsw_config` / `set_default_ivf_config` / `get_default_ivf_config` / `set_default_quantization_config` / `get_default_quantization_config` | `simvec_set_default_*` et al |

Error mapping: all 13 non-zero status codes raise typed subclasses of
`SimvecError` (`GenericError`, `InternalError`, `NoMemoryError`, `IoError`,
`CorruptDataError`, `NotFoundError`, `AlreadyExistsError`, `InvalidConfigError`,
`InvalidDimensionError`, `MisuseError`, `NonFiniteError`,
`CapacityExceededError`, `FilterError`), with the numeric code kept in the
message. `search_vector_packed` keeps the legacy non-negative threshold
options; `search_vector_packed_ex` adds explicit threshold, offset and
Range cap controls. File snapshots are dense-only; named/kind collections
raise `InvalidConfigError`.
The `last_code` and `last_message` properties expose the most recent
native status without raising, useful for logging around caught errors.

`Engine` supports context management and repeatable close:

```python
from simvec import Engine

with Engine("./data") as engine:
    engine.create_collection("docs", {"vector_size": 4, "distance": "Cosine"})
    engine.upsert("docs", "1", [1, 0, 0, 0], {"title": "hello"})
    print(engine.search_vector("docs", [1, 0, 0, 0], 5))

# Optional partial StorageConfig as a dict or JSON string; unknown fields are rejected.
with Engine("./data", storage={"memory_budget_bytes": 1 << 30, "max_query_limit": 100}) as engine:
    pass
```

Type hints ship with the package (`py.typed`, `engine.pyi`).

Query echo cost: `search_vector` returns ids and scores only on its hot
path (`with_payload=False`, `with_vector=False`). The `with_payload`
default (`True`) is frozen for compatibility, so pass both flags explicitly.
Echoing vectors serializes every candidate's full float array into the
result JSON -- at large `k` prefer fetching ids first and reading back
only the hits actually consumed (`get`, or a second targeted call)
instead of echoing every candidate.

Platform wheels are produced by `tools/ci/package_python.py` (see
`docs/plan/prebuilt-native-packaging.md`); they carry a platform tag and
contain exactly one `simvec/_native/<platform-key>/` library. For local
development keep pairing the `SIMVEC_LIB` override above with a
`cargo build --features c_api` output from the same checkout.
