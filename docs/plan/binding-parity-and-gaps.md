# 绑定补齐与一致性细化方案

本方案根据当前 C API 与 Python / JavaScript / Go / Java / R / WASM 六端绑定的差异制定。所有决策点均给出最终结论；“暂缓”表示本次不实现，但必须用明确错误或文档说明，不能留下模糊行为。安装/分发问题（把动态库打入 wheel、npm、Go 模块、Java 制品、R 包）本次不修改。

> 后续状态：上述“安装/打包暂缓”是当时的范围；跨平台预编译原生库内嵌打包已由 `docs/plan/prebuilt-native-packaging.md` 与 `tools/ci/` 实现（见 `docs/plan/prebuilt-native-packaging.md`）。

## 总体原则

1. **C API 是唯一契约源**：本机五端只做薄封装，不各自发明语义。
2. **保持向后兼容**：旧方法签名与行为不变；新能力通过新增方法或可选参数提供，不删除已有导出。
3. **错误必须可编程区分**：C API 的全部非零状态码在六端都有对应的类型化错误。
4. **无法支持的能力必须明确报错或文档化**：不使用“看起来成功”的静默降级。
5. **安装/打包暂缓**：不修改 wheel/npm/模块/制品打包方式，不内嵌动态库。

## 决策点与最终结论

### D1. 引擎健康与身份信息

**结论：新增两个 C API，并在六端全部暴露。**

- `simvec_health(engine, out)`：返回 `HealthStatus` 的 JSON，字段为
  `is_healthy`、`engine_name`、`engine_version`、`message`。
- `simvec_engine_info(engine, out)`：返回 JSON 对象：
  `{"name", "version", "supported_kinds", "supports_named_spaces"}`。
- 命名：Python `health()` / `engine_info()`；JS `health()` / `engineInfo()`；
  Go `Health()` / `EngineInfo()`；Java `health()` / `engineInfo()`；
  R `simvec_health()` / `simvec_engine_info()`；WASM `health()` / `engineInfo()`。
- WASM 的 `MemoryEngine` 没有文件和 poison 状态，恒返回健康；
  `supported_kinds` 只声明 `["Dense"]`，`supports_named_spaces` 为 `false`，
  与当前真实能力保持一致。
- `include/simvec.h` 同步手工补齐声明（当前环境无 cbindgen）。

### D2. 快照只支持 dense 集合

**结论：本次不实现 named/kind 快照，改为明确报错并文档化。**

- `LocalVectorEngine::snapshot_collection` 与
  `snapshot_collection_incremental` 在集合存在但不是 dense 时返回
  `InvalidConfig`，错误文本包含
  `snapshot is supported for dense collections only`。
- 集合不存在仍返回 `CollectionNotFound`。
- 不改变 C API 函数签名；五端自动继承新的明确错误。
- 更新 binding matrix 与相关 README，注明快照仅限 dense 集合。

### D3. 打包查询扩展选项

**结论：新增显式扩展接口，旧打包接口保持原行为。**

C API 的 `simvec_search_packed` 已支持完整的 `simvec_search_options_t`。绑定层新增：

- Python：`search_vector_packed_ex(collection, vector, limit=10, offset=0,
  has_score_threshold=False, score_threshold=0.0, max_results=0,
  with_vector=False, query_filter=None)`。
- JavaScript：`searchVectorPackedEx(collection, vector, options)`；
  `options` 字段与 `searchVectorEx` 对齐：`limit`、`offset`、
  `hasScoreThreshold`、`scoreThreshold`、`maxResults`、`withVector`、`filter`。
- Go：`SearchVectorPackedEx(collection string, vector []float32,
  opts *SearchOptions, filter any)`；复用现有 `SearchOptions`。
- Java：`searchVectorPackedEx(...)`，参数顺序与 `searchVectorEx` 对齐，
  并提供 `float[]` / `double[]` 重载。
- R：`simvec_search_vector_packed_ex(engine, collection, vector, limit = 10,
  offset = 0, has_score_threshold = FALSE, score_threshold = 0,
  max_results = 0, with_vector = FALSE, filter = NULL)`。
- 打包通道不返回 payload；`with_payload` 始终为 0。Go/Java/JS 若调用方
  显式传入 `withPayload/WithPayload` 为真，C API 仍会以
  `InvalidConfig` 拒绝，不静默吞掉。
- 旧 `search_vector_packed` / `searchVectorPacked` / `SearchVectorPacked` /
  `simvec_search_vector_packed` 保持原签名和语义，内部可委托新实现。

### D4. 错误类型补全

**结论：全部 13 个非零状态码都有具名类型；旧有类型名称不变。**

新增类型（语言内命名）：

| 状态码 | 通用名称 | R 条件类 | Go 类型 |
|---|---|---|---|
| 1 `SIMVEC_ERROR` | `GenericError` | `simvec_generic_error` | `GenericError` |
| 2 `SIMVEC_INTERNAL` | `InternalError` | `simvec_internal_error` | `InternalError` |
| 7 `SIMVEC_NOMEM` | `NoMemoryError` | `simvec_no_memory_error` | `NoMemoryError` |
| 10 `SIMVEC_IOERR` | `IoError` | `simvec_io_error` | `IoError` |
| 11 `SIMVEC_CORRUPT` | `CorruptDataError` | `simvec_corrupt_data_error` | `CorruptDataError` |
| 21 `SIMVEC_NON_FINITE` | `NonFiniteError` | `simvec_non_finite_error` | `NonFiniteError` |

- Python / JS / WASM：导出新异常类并加入 code→class 映射。
- Java：新增对应 `.java` 类；`SimvecError.raiseForCode` 映射，并补充
  `isGenericError`、`isInternalError`、`isNoMemory`、`isIoError`、
  `isCorruptData`、`isNonFinite` 静态辅助。
- Go：新增类型、`newError` 映射，并补充 `IsGenericError`、`IsInternalError`、
  `IsNoMemory`、`IsIoError`、`IsCorruptData`、`IsNonFinite`。
- R：新增条件类，并补充 `is_generic_error`、`is_internal_error`、
  `is_no_memory`、`is_io_error`、`is_corrupt_data`、`is_non_finite`。
- 更新各绑定 README 的错误章节：13 个非零状态码全部具名，不再写“7 个具名 + 6 个降级”。

### D5. R 导出与类型声明缺口

**结论：修复导出表，补齐类型声明。**

- `bindings/r/NAMESPACE`：
  - 移除不存在的 `export(simvec_search_packed)`；
  - 增加 `simvec_update_index_and_quantization`、`simvec_search_vector_packed`；
  - 增加本次新增的 `simvec_health`、`simvec_engine_info`、
    `simvec_search_vector_packed_ex`、`simvec_search_named`、
    `simvec_search_sparse` 及新错误条件辅助函数。
- Python `engine.pyi` 补齐 `process_metrics`、`reset_metrics`、`search_stats`
  以及本次新增方法。
- JS `engine.d.ts` 补齐 `resetMetrics`、`searchStats` 以及本次新增方法；
  `errors.d.ts` 补齐新异常类。
- WASM `index.d.ts` / `errors.d.ts` 随新增方法同步。

### D6. Java / R 检索便捷封装

**结论：补齐 named / sparse 单空间便捷方法，语义与 Python/JS/Go 对齐。**

- Java：
  - `searchNamed(String collection, String space, Object data, long limit,
    Map<String, Object> options)`；
  - `searchSparse(String collection, long[] indices, float[] values,
    long limit, Map<String, Object> options)`。
  - `options` 为 `null` 时按空映射处理，其余字段覆盖到查询文档顶层。
- R：
  - `simvec_search_named(engine, collection, space, data, limit, ...)`；
  - `simvec_search_sparse(engine, collection, indices, values, limit, ...)`。
  - 点号参数以命名列表合并到查询文档；稀疏 indices/values 使用 `I()`
    避免 `jsonlite(auto_unbox = TRUE)` 在单元素时退化为标量。
- 五端均支持通过通用 `search` 访问 named/sparse/multi-space；本次只补 Java/R
  缺少的便捷入口，不新增 C API。

### D7. WASM 能力边界与方法补齐

**结论：本次不在 `MemoryEngine` 中实现多空间/稀疏/多向量；补齐纯 JS/边界层可提供的方法，并明确文档限制。**

本次实现：

- `health()`、`engineInfo()`；
- `searchVectorEx(collection, vector, options)`：在 JS 层组装通用查询
  （支持 `limit`、`offset`、`hasScoreThreshold`、`scoreThreshold`、
  `maxResults`、`withPayload`、`withVector`、`filter`），由现有
  `MemoryEngine::search` 执行；
- `searchVectorPacked(collection, vector, options)`：基于通用查询结果组装
  `{ids, scores, vectors, dim}`，不伪造二进制缓冲；`withVector` 为假时
  `vectors` 为 `null`；
- `upsertBatchRaw(collection, ids, vectors, dim)`：在 JS 层校验长度后组装
  批量 points 调用现有批量写入；
- `setBulkLoading(collection, enabled)`：当前无批量装载窗口，方法验证集合存在
  后执行空操作；
- 其余 named/sparse/multi/kind、`updateNamedVectors`、
  `updateIndexAndQuantization`、`maintenanceStatus`、提升/备份、引擎默认配置
  仍不在 WASM 暴露。

暂缓但明确记录：

- `MemoryEngine` 完整多空间模型（named/sparse/multi/kind、融合查询）作为
  独立引擎任务，不在本绑定补齐中夹带实现。
- WASM README 与 binding matrix 必须明确“仅支持单空间 Dense 集合”，
  避免与“与本机五端一致”的表述混淆。

### D8. 文档同步

**结论：更新以下文档，保持与实现一致。**

- `docs/binding-matrix.md`：
  - 导出函数数从 69 更新为 71（新增 health / engine info）；
  - 更新错误章节为全量具名；
  - 增加 health / engine info、打包扩展查询、Java/R 便捷检索说明；
  - 明确 WASM 仅单空间 Dense 与本次新增方法。
- 六份绑定 README：更新方法表、错误说明、类型声明/限制说明。
- 根 README 中涉及导出数量、错误类型、WASM 能力边界的段落同步。
- 新增本方案文档。

### D9. 测试策略

**结论：优先跑可在本机执行的检查，无法在本机运行的绑定做静态核对并补测试代码。**

- Rust：`cargo test -p simvec` 覆盖 C API 新增 health/engine info、快照错误语义。
- 绑定：
  - Python smoke test 补 health/engine_info/新错误/打包扩展；
  - JS smoke test 补同样内容；
  - Go 测试补充新方法/错误类型，并运行 `go test ./...`；
  - Java 测试补充新方法/错误类型，并运行 `mvn test`；
  - R 环境不可用时至少做 NAMESPACE/函数/桥接符号静态核对，并在 smoke test
    中补新增调用；
  - WASM 环境不可用时至少做 JS 语法检查与 d.ts 对齐检查。
- 最后生成包含新增文件的 git patch。

### D10. 安装/分发

**结论：本次不修改。**

- 不添加内嵌动态库、wheel/npm/Go/Java/R 分发打包逻辑，不调整 `configure`。
- 保留现有 `SIMVEC_LIB`、cgo、JNI、R `configure` 行为。
- 仅修复 R `NAMESPACE` 导出错误；它属于绑定导出定义缺陷，不改变安装方式和产物形态。

## 实施顺序

1. C API：health / engine info + 头文件 + 测试。
2. 引擎：快照对非 dense 集合返回明确错误 + 测试。
3. 错误类型与导出/类型声明修复：R NAMESPACE、Python pyi、JS d.ts、六端错误类。
4. 打包扩展查询与 Java/R 便捷检索。
5. WASM 方法与限制文档。
6. 文档矩阵与各 README 同步。
7. 构建、测试、静态核对。
8. 生成 patch 文件。


## 后续补齐状态（实现记录）

- P0：Python / JS / Go / Java / R 五端均支持打开时传入部分 `StorageConfig`（未知字段拒绝），Python `upsert_batch_raw` 增加无 numpy 的纯 Python 回退。
- P1：WASM `MemoryEngine` 支持 Dense / Sparse / Multi 单空间与具名多空间、部分 upsert、`updateNamedVectors`、多目标融合、稀疏 IDF、Multi MaxSim；新增 `maintenanceStatus`、`updateIndexAndQuantization`（显式报错）、临时集合提升/恢复/列表、默认配置（setter 报错 / getter 返回 null）与 `searchNamed` / `searchSparse` / `searchVectorPackedEx` 边界方法；修复 wasm32 构建（tokio 目标依赖、32 位稀疏上界、存储配置模块条件编译）与 WASM 批量写入 JSON 点形状。
- P2：`docs/binding-matrix.md`、`README.md` / `README_zh.md`、`AGENTS.md` 与各绑定 README/类型声明同步；Go 绑定修复 Go 1.21 语法与过期测试断言。
