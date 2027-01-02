# simvec JavaScript binding (node:ffi over libsimvec)

Zero-dependency wrapper around the simvec C API using the Node.js built-in
`node:ffi` module. npm packages built by `tools/ci` embed prebuilt native
libraries under `native/<platform-key>/`; source checkouts can still build the
Rust dynamic library first and point the wrapper at it.

```sh
cargo build --features c_api
SIMVEC_LIB=$PWD/target/debug/libsimvec.so node --experimental-ffi --test bindings/js/tests/
```

The loader resolves the library by checking `SIMVEC_LIB` first, then the
package-embedded `native/<platform-key>/` directory, then the `target/debug`
and `target/release` outputs under the workspace root. A load failure throws
with the list of tried paths.

`node:ffi` is experimental and requires the `--experimental-ffi` flag
(Node 22+). If permission flags are in use, also pass `--allow-ffi`.

Configs, filters, payloads and queries are plain objects serialized to the
JSON shapes the Rust side already understands. Vectors accept any float
sequence and cross the boundary as contiguous float32 arrays (`Float32Array`
is used as-is, other sequences are copied).

Method names follow JavaScript camelCase and map one-to-one onto the C API:

| JavaScript | C API |
|---|---|
| `createCollection` / `deleteCollection` / `collectionExists` / `listCollections` / `collectionInfo` / `collectionConfig` / `updateIndexAndQuantization` | `simvec_create_collection` et al |
| `upsert` / `upsertBatch` / `upsertBatchRaw` / `delete` / `deleteBatch` / `deleteByFilter` | `simvec_upsert` et al |
| `setPayload` / `mergePayload` / `setPayloadField` / `updateNamedVectors` / `applyTxn` / `deletePayloadKeys` | `simvec_set_payload` et al |
| `createPayloadIndex` / `deletePayloadIndex` / `listPayloadIndexes` | `simvec_create_payload_index` et al |
| `search` / `searchNamed` / `searchSparse` / `searchVector` / `searchVectorEx` / `searchVectorPacked` / `searchVectorPackedEx` / `get` / `count` / `countByFilter` / `scroll` / `scrollByFilter` | `simvec_search` et al |
| `health` / `engineInfo` | `simvec_health` / `simvec_engine_info` |
| `buildIndex` / `buildQuantization` / `hasIndex` / `hasQuantization` / `dropIndex` / `dropPublishedIndex` / `compact` / `drainPending` / `setBulkLoading` / `collectionMetrics` / `collectionMetricsOpenMetrics` / `processMetrics` / `processMetricsOpenMetrics` / `resetMetrics` / `searchStats` / `maintenanceStatus` / `runMaintenanceSweep` | `simvec_build_index` et al |
| `promoteTempCollection` / `restorePromoteBackup` / `listTempCollections` / `listOldBackups` | `simvec_promote_temp_collection` et al |
| `snapshotCollection` / `snapshotCollectionIncremental` / `verifySnapshot` / `restoreSnapshot` | `simvec_snapshot_collection` et al |
| `setDefaultHnswConfig` / `getDefaultHnswConfig` / `setDefaultIvfConfig` / `getDefaultIvfConfig` / `setDefaultQuantizationConfig` / `getDefaultQuantizationConfig` | `simvec_set_default_*` et al |

Error mapping: all 13 non-zero status codes throw typed subclasses of
`SimvecError` (`GenericError`, `InternalError`, `NoMemoryError`, `IoError`,
`CorruptDataError`, `NotFoundError`, `AlreadyExistsError`, `InvalidConfigError`,
`InvalidDimensionError`, `MisuseError`, `NonFiniteError`,
`CapacityExceededError`, `FilterError`), with the numeric code kept in the
message. `searchVectorPacked` keeps the legacy options; `searchVectorPackedEx`
adds explicit threshold, offset and Range cap controls. File snapshots are
dense-only; named/kind collections throw `InvalidConfigError`.
The `lastCode` and `lastMessage` getters expose the most recent native
status without throwing, useful for logging around caught errors.

Type declarations ship with the package (`src/engine.d.ts`,
`src/errors.d.ts`).

`Engine` supports explicit resource management:

```js
import { Engine } from "simvec";

{
  using engine = new Engine("./data");
  engine.createCollection("docs", { vector_size: 4, distance: "Cosine" });
  engine.upsert("docs", "1", [1, 0, 0, 0], { title: "hello" });
  console.log(engine.searchVector("docs", [1, 0, 0, 0], 5));
}
```

Or close manually with `engine.close()`, which is safe to call more than once.

Pass a partial `StorageConfig` (object or JSON string) as `options.storage` to
tune engine-level limits at open; unknown fields are rejected:

```js
const engine = new Engine("./data", {
  storage: { memory_budget_bytes: 1 << 30, max_query_limit: 100 },
});
```

npm tarballs are produced by `tools/ci/package_js.sh` with all staged
platforms embedded (see `docs/plan/prebuilt-native-packaging.md`). For local
development keep pairing the `SIMVEC_LIB` override above with a
`cargo build --features c_api` output from the same checkout.
