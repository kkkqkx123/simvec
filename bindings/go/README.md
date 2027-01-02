# simvec Go binding (cgo over libsimvec)

Thin Go wrapper around the simvec C API. Distributable module bundles built
by `tools/ci/package_go.sh` embed prebuilt static `libsimvec.a` archives under
`native/<platform-key>/` and vendor `include/simvec.h`; source checkouts can
still build the Rust library first and build/test against it. A C toolchain
with cgo enabled is required.

```sh
cargo build --features c_api
cd bindings/go && go test ./...
```

cgo declarations use the vendored `include/simvec.h`. Platform-specific
`#cgo LDFLAGS` files search `native/<platform-key>/` first and fall back to
`target/debug` / `target/release` under the workspace root, with matching run
paths embedded for the dynamic fallback. Against a custom library location,
override with `CGO_CFLAGS`, `CGO_LDFLAGS`, or `LD_LIBRARY_PATH` instead of
relying on the bundled / default search paths. A link failure names the
missing library rather than a list of tried paths, which is the one place
where this binding cannot mirror the dynamic loaders of the other two
bindings.

Configs, filters, payloads and queries are plain maps or serializable
values encoded to the JSON shapes the Rust side already understands.
Vectors are `[]float32` slices crossing the boundary as contiguous arrays;
use the `Float32s` helper to convert `[]float64` callers, noting the
narrowing conversion. Point ids are strings; convert integer ids with
`strconv.Itoa` before calling.

Method names follow Go exported camel case and map one-to-one onto the C API:

| Go | C API |
|---|---|
| `CreateCollection` / `DeleteCollection` / `CollectionExists` / `ListCollections` / `CollectionInfo` / `CollectionConfig` / `UpdateIndexAndQuantization` | `simvec_create_collection` et al |
| `Upsert` / `UpsertBatch` / `UpsertBatchRaw` / `Delete` / `DeleteBatch` / `DeleteByFilter` | `simvec_upsert` et al |
| `SetPayload` / `MergePayload` / `SetPayloadField` / `UpdateNamedVectors` / `ApplyTxn` / `DeletePayloadKeys` | `simvec_set_payload` et al |
| `CreatePayloadIndex` / `DeletePayloadIndex` / `ListPayloadIndexes` | `simvec_create_payload_index` et al |
| `Search` / `SearchNamed` / `SearchSparse` / `SearchVector` / `SearchVectorEx` / `SearchVectorPacked` / `SearchVectorPackedEx` / `Get` / `Count` / `CountByFilter` / `Scroll` / `ScrollByFilter` | `simvec_search` et al |
| `Health` / `EngineInfo` | `simvec_health` / `simvec_engine_info` |
| `BuildIndex` / `BuildQuantization` / `HasIndex` / `HasQuantization` / `DropIndex` / `DropPublishedIndex` / `Compact` / `DrainPending` / `SetBulkLoading` / `CollectionMetrics` / `CollectionMetricsOpenMetrics` / `ProcessMetrics` / `ProcessMetricsOpenMetrics` / `ResetMetrics` / `SearchStats` / `MaintenanceStatus` / `RunMaintenanceSweep` | `simvec_build_*` et al |
| `PromoteTempCollection` / `RestorePromoteBackup` / `ListTempCollections` / `ListOldBackups` | `simvec_promote_temp_collection` et al |
| `SnapshotCollection` / `SnapshotCollectionIncremental` / `VerifySnapshot` / `RestoreSnapshot` | `simvec_snapshot_collection` et al |
| `SetDefaultHnswConfig` / `GetDefaultHnswConfig` / `SetDefaultIvfConfig` / `GetDefaultIvfConfig` / `SetDefaultQuantizationConfig` / `GetDefaultQuantizationConfig` | `simvec_set_default_*` et al |

Error mapping: all 13 non-zero status codes return typed errors wrapping
`SimvecError` (`GenericError`, `InternalError`, `NoMemoryError`, `IoError`,
`CorruptDataError`, `NotFoundError`, `AlreadyExistsError`, `InvalidConfigError`,
`InvalidDimensionError`, `MisuseError`, `NonFiniteError`,
`CapacityExceededError`, `FilterError`), with the numeric code kept in the
message. Use the `IsNotFound` / `IsCorruptData` / `IsIoError` / `IsNonFinite`
family or `CodeOf` to branch without parsing message text.
`SearchVectorPacked` keeps the legacy options; `SearchVectorPackedEx` accepts
the full `SearchOptions` controls. File snapshots are dense-only; named/kind
collections return `InvalidConfigError`. The `LastCode` and `LastMessage` accessors
expose the most recent native status without returning an error, useful
for logging around handled failures.

`Engine` instances are safe for concurrent use except that `Close` must
not run concurrently with in-flight calls. `Close` is idempotent, and a
finalizer closes engines the caller forgot to close, but explicit closing
is still expected:

```go
engine, err := simvec.NewEngine("./data")
if err != nil {
    log.Fatal(err)
}
defer engine.Close()

err = engine.CreateCollection("docs", map[string]any{"vector_size": 4, "distance": "Cosine"})

// Optional partial StorageConfig as a map or JSON string; unknown fields fail open.
engine, err = simvec.NewEngineWithStorage("./data", map[string]any{
    "memory_budget_bytes": 1 << 30,
    "max_query_limit":     100,
})
```

A distributable module bundle with prebuilt static libraries is produced by
`tools/ci/package_go.sh` (see `docs/plan/prebuilt-native-packaging.md`). For
local development keep pairing the `cargo build --features c_api` output above
against the same checkout, keeping binding and library from the same source.
