# 绑定功能矩阵：C API / Python / JavaScript / Go / Java / R / WASM

统计口径：C 侧以 `include/simvec.h` 与 `src/c_api` 对照为准，两者一致，共 72 个导出符号
（`grep -oE "simvec_[a-z0-9_]+\(" include/simvec.h | tr -d '(' | sort -u`）；
其中 70 个业务函数 + 2 个内部释放辅助 `simvec_free_string` / `simvec_free_buffer`；
`simvec_engine_t`、`simvec_error_code_t` 与 `simvec_search_options_t` 是类型名。
`simvec_health` 与 `simvec_engine_info` 返回 JSON 文本，分别暴露引擎健康快照与
名称/版本/支持类型/是否支持命名空间。新增的
`simvec_search_vector_ex` 与旧 `simvec_search_vector` 并存（后者委托前者，行为不变）。
新增的 `simvec_upsert_batch_raw` 与旧 `simvec_upsert_batch` 并存（前者走连续浮点缓冲加标识数组，
后者走 JSON 数组；无载荷批量走前者，需要载荷时走后者）。
新增的 `simvec_set_bulk_loading` 控制批量装载窗口，默认关闭。
新增的观测五符号 `simvec_process_metrics`（进程级指标 JSON）、
`simvec_collection_reset_metrics`（重置集合指标）与 `simvec_collection_search_stats`
（单查询执行统计 JSON），以及 `simvec_collection_metrics_openmetrics` 与
`simvec_process_metrics_openmetrics`（纯文本渲染）经 `include/simvec.h` 与六绑定全线暴露。
Python 侧看 `bindings/python/simvec/engine.py` 的 `Engine` 方法与 `_native.py` 的签名声明。
JavaScript 侧看 `bindings/js/src/engine.js` 的 `Engine` 方法与 `native.js` 的签名声明。
Go 侧看 `bindings/go/engine.go` 的 `Engine` 方法。
Java 侧看 `bindings/java/src/main/java/io/simvec/Engine.java` 的 `Engine` 方法与 `NativeLib` 的签名声明。
R 侧看 `bindings/r/R/simvec.R` 的 `simvec_*` 函数与 `src/simvecr.c` 的桥接声明。
WASM 侧看 `bindings/wasm/src/index.js` 的 `Engine` 方法与 `src/wasm_api.rs` 的边界声明，内存形态。
`Rust` 原生能力以 `src/engine.rs` 的 `LocalVectorEngine` 公开方法为准，内存形态以 `src/memory_engine.rs` 的 `MemoryEngine` 为准。

符号说明：表格中用“有”表示该层已封装可用，用“缺”表示该层未封装，
用“内部”表示仅在绑定实现内部使用、不对调用者暴露。

引擎级内存与查询上限（`StorageConfig` 的 `memory_budget_bytes`、`build_memory_budget_bytes`、
`max_query_limit`、`max_query_ef_search`、`max_payload_bytes`）由 Rust API 与命令行
`--storage` / `--storage-file` 配置，并经 C ABI 的 `simvec_open_with_storage_json`
（部分 JSON 合并到默认存储配置、未知字段拒绝）与五端本机绑定的可选 storage 参数透传：
Python `Engine(path, storage=...)`、JS `new Engine(dir, { storage })`、
Go `NewEngineWithStorage(dir, storage)`、Java `new Engine(dir, storage)`、
R `simvec_open(path, storage = ...)`；wasm 无文件/引擎配置，始终使用缺省不设限。
`process_metrics` JSON 中的 `memory_budget_bytes`、`memory_used_bytes`、`memory_reserved_bytes`、
`memory_over_budget` 以及 `collection_metrics` JSON 中的 `quota_soft_degraded`、
`build_budget_skips`、`ef_search_clamps` 随现有观测接口在原样透传的绑定中可见。

## 生命周期与错误原语

| 能力 | C API | Python Engine | JS Engine | Go Engine | Java Engine | R | 备注 |
|---|---|---|---|---|---|---|---|
| 打开引擎 | `simvec_open`、`simvec_open_with_storage_json` | `Engine(path, storage=...)` 构造器 | `new Engine(dirPath, { storage })` | `NewEngine(dir)` / `NewEngineWithStorage(dir, storage)` | `new Engine(dirPath)` / `new Engine(dirPath, storage)` | `simvec_open(path, storage = NULL)` 构造环境对象 | 五端齐全，均可传入部分 `StorageConfig`，未知字段拒绝 |
| 关闭引擎 | `simvec_close` | `close`，上下文管理器与析构兜底 | `close`，`closed` 属性与显式资源管理 | `Close`，`Closed` 查询与终结器兜底 | `close`，`isClosed` 查询、资源块写法与回收器兜底 | `simvec_close`，可重复调用与终结器兜底，`simvec_closed` 查询 | 五端齐全 |
| 释放返回字符串 | `simvec_free_string` | 内部调用 | 内部调用 | 内部调用 | 内部调用 | 内部调用 | 调用者不可见是正确设计 |
| 查询最近错误码 | `simvec_errcode` | `last_code` 只读属性 | `lastCode` 只读属性 | `LastCode` 只读访问 | `lastCode` 只读访问 | `simvec_last_code` | 异常之外可主动查询 |
| 查询最近错误文本 | `simvec_last_error` | `last_message` 只读属性 | `lastMessage` 只读属性 | `LastMessage` 只读访问 | `lastMessage` 只读访问 | `simvec_last_message` | 同上 |
| 无句柄错误文本 | `simvec_last_error_text` | 打开失败时内部读取 | 打开失败时内部读取 | 打开失败时内部读取 | 打开失败时内部读取 | 打开失败时内部读取 | 同上 |
| 引擎健康快照 | `simvec_health` | `health`，返回字典 | `health`，返回对象 | `Health`，返回映射 | `health`，返回映射 | `simvec_health`，返回列表 | 字段 `is_healthy`、`engine_name`、`engine_version`、`message` |
| 引擎身份与能力 | `simvec_engine_info` | `engine_info`，返回字典 | `engineInfo`，返回对象 | `EngineInfo`，返回映射 | `engineInfo`，返回映射 | `simvec_engine_info`，返回列表 | 字段 `name`、`version`、`supported_kinds`、`supports_named_spaces` |

## 集合管理

| 能力 | C API | Python Engine | JS Engine | Go Engine | Java Engine | R |
|---|---|---|---|---|---|---|
| 创建集合 | `simvec_create_collection` | `create_collection` | `createCollection` | `CreateCollection` | `createCollection` | `simvec_create_collection` |
| 删除集合 | `simvec_delete_collection` | `delete_collection` | `deleteCollection` | `DeleteCollection` | `deleteCollection` | `simvec_delete_collection` |
| 集合是否存在 | `simvec_collection_exists` | `collection_exists` | `collectionExists` | `CollectionExists` | `collectionExists` | `simvec_collection_exists` |
| 列出集合 | `simvec_list_collections` | `list_collections` | `listCollections` | `ListCollections` | `listCollections` | `simvec_list_collections` |
| 集合信息 | `simvec_collection_info` | `collection_info` | `collectionInfo` | `CollectionInfo` | `collectionInfo` | `simvec_collection_info` |
| 集合配置 | `simvec_collection_config` | `collection_config` | `collectionConfig` | `CollectionConfig` | `collectionConfig` | `simvec_collection_config` |
| 图与量化在线更新 | `simvec_update_index_and_quantization` | `update_index_and_quantization` | `updateIndexAndQuantization` | `UpdateIndexAndQuantization` | `updateIndexAndQuantization` | `simvec_update_index_and_quantization` |
| 提升临时集合 | `simvec_promote_temp_collection` | `promote_temp_collection` | `promoteTempCollection` | `PromoteTempCollection` | `promoteTempCollection` | `simvec_promote_temp_collection` |
| 恢复提升备份 | `simvec_restore_promote_backup` | `restore_promote_backup`，返回备份名 | `restorePromoteBackup`，返回备份名 | `RestorePromoteBackup`，返回备份名 | `restorePromoteBackup`，返回备份名 | `simvec_restore_promote_backup`，返回备份名 |
| 列出临时集合 | `simvec_list_temp_collections` | `list_temp_collections` | `listTempCollections` | `ListTempCollections` | `listTempCollections` | `simvec_list_temp_collections` |
| 列出备份代际 | `simvec_list_old_backups` | `list_old_backups` | `listOldBackups` | `ListOldBackups` | `listOldBackups` | `simvec_list_old_backups` |

该分组五端完全对齐，无缺口。

## 写入与载荷

| 能力 | C API | Python Engine | JS Engine | Go Engine | Java Engine | R |
|---|---|---|---|---|---|---|
| 单点写入 | `simvec_upsert` | `upsert`，支持任意浮点序列与 numpy 连续数组 | `upsert`，`Float32Array` 零拷贝，其余序列拷贝转换 | `Upsert`，`[]float32` 主形态另有 `Float32s` 辅助转换 | `upsert`，`float[]` 主形态另有 `double[]` 重载拷贝转换 | `simvec_upsert`，数值向量拷贝为连续单精度数组 |
| 批量写入 | `simvec_upsert_batch` | `upsert_batch` | `upsertBatch` | `UpsertBatch` | `upsertBatch` | `simvec_upsert_batch` |
| 原生批量写入（连续缓冲） | `simvec_upsert_batch_raw` | `upsert_batch_raw`，标识数组加二维连续数组 | `upsertBatchRaw`，标识数组加行主序连续区 | `UpsertBatchRaw`，标识数组加行主序连续区 | `upsertBatchRaw`，标识列表加扁平单精度数组 | `simvec_upsert_batch_raw`，标识列表加行主序扁平数组 |
| 按标识删除 | `simvec_delete` | `delete` | `delete` | `Delete` | `delete` | `simvec_delete` |
| 命名向量部分更新 | `simvec_update_named_vectors` | `update_named_vectors`，只覆盖声明的空间 | `updateNamedVectors`，只覆盖声明的空间 | `UpdateNamedVectors`，`map[string][]float32` | `updateNamedVectors`，只覆盖声明的空间 | `simvec_update_named_vectors`，只覆盖声明的空间 |
| 批量删除 | `simvec_delete_batch` | `delete_batch` | `deleteBatch` | `DeleteBatch` | `deleteBatch` | `simvec_delete_batch` |
| 按过滤器删除 | `simvec_delete_by_filter` | `delete_by_filter`，返回删除计数 | `deleteByFilter`，返回删除计数 | `DeleteByFilter`，返回删除计数 | `deleteByFilter`，返回删除计数 | `simvec_delete_by_filter`，返回删除计数 |
| 整体替换载荷 | `simvec_set_payload` | `set_payload` | `setPayload` | `SetPayload` | `setPayload` | `simvec_set_payload` |
| 合并载荷字段 | `simvec_merge_payload` | `merge_payload` | `mergePayload` | `MergePayload` | `mergePayload` | `simvec_merge_payload` |
| 单字段载荷直写 | `simvec_set_payload_field` | `set_payload_field`，值接受任意可序列化对象 | `setPayloadField`，值接受任意可序列化对象 | `SetPayloadField`，值接受任意可序列化值 | `setPayloadField`，值接受任意可序列化对象 | `simvec_set_payload_field`，值接受任意可序列化值 |
| 删除载荷字段 | `simvec_delete_payload_keys` | `delete_payload_keys` | `deletePayloadKeys` | `DeletePayloadKeys` | `deletePayloadKeys` | `simvec_delete_payload_keys` |
| 创建载荷索引 | `simvec_create_payload_index` | `create_payload_index` | `createPayloadIndex` | `CreatePayloadIndex` | `createPayloadIndex` | `simvec_create_payload_index` |
| 删除载荷索引 | `simvec_delete_payload_index` | `delete_payload_index`，返回是否命中 | `deletePayloadIndex`，返回是否命中 | `DeletePayloadIndex`，返回是否命中 | `deletePayloadIndex`，返回是否命中 | `simvec_delete_payload_index`，返回是否命中 |
| 列出载荷索引 | `simvec_list_payload_indexes` | `list_payload_indexes` | `listPayloadIndexes` | `ListPayloadIndexes`，具名 `PayloadIndex` 结构 | `listPayloadIndexes`，具名 `PayloadIndex` 记录列表 | `simvec_list_payload_indexes`，列表 |

该分组五端完全对齐。向量缓冲仅在调用期间持有，
不再随引擎实例长期累积。连续缓冲批量写入的标识统一走字符串数组，
向量统一为行主序单精度连续区，空数组视为空操作但仍校验集合存在。

命名向量相关能力（`with_vectors` 的多空间写入、`update_named_vectors` 的部分更新）
目前已覆盖 C API 与 Python / JS / Go / Java / R 五端；Java 与 R 的 `upsert` 仍走单空间签名，多空间写入仍经事务或批量载荷路径，

## 事务

| 能力 | C API | Python Engine | JS Engine | Go Engine | Java Engine | R |
|---|---|---|---|---|---|---|
| 跨集合提交 | `simvec_apply_txn`，操作数组走 JSON，单元素形状为带 `op` 区分的上报与删除描述 | `apply_txn`，操作字典列表透传 | `applyTxn`，操作对象列表透传 | `ApplyTxn`，操作列表透传 | `applyTxn`，操作列表透传 | `simvec_apply_txn`，操作列表透传 |

五端齐全。Rust 侧按集合分组后逐集合提交的语义保持不变。

提交队列（`CommitQueue`）的完成契约由 `apply_txn` 的文档注释定义，五个绑定
不改错误码（仍是 `SIMVEC_INTERNAL` / 内部错误），只靠稳定文案区分两类失败：

- **D 类（确定未生效，可立即重试）**：入队前校验/配额拒绝；工单仍在队列里
  被超时取消（`commit queue apply timed out; transaction cancelled before logging`）；
  工单被取走但尚未进入 `wal().append_batch` 时失败
  （`commit queue failed before logging: …`）。未入日志、未应用、以后也不会发生。
- **U 类（结果待定）**：已进入 `append_batch` 之后才失败
  （`commit outcome uncertain (durable in WAL, resolved by replay on reopen): …`）。
  事务已在 WAL 中，重开会回放决定最终是否生效；不可按未生效处理，按 id 重试是
  版本覆盖、幂等。

只有「仍在队列中」的工单会被超时取消，工单一旦被 worker 取走就不再超时，
因此超时只可能返回 D 类错误。两个计数可从集合指标读取：
`commit_cancelled`（取消的工单数，OpenMetrics `simvec_commit_cancelled_total`）
与 `commit_outcome_uncertain`（结算为 U 类的工单数，OpenMetrics
`simvec_commit_outcome_uncertain_total`）。

## 读取与检索

| 能力 | C API | Python Engine | JS Engine | Go Engine | Java Engine | R |
|---|---|---|---|---|---|---|
| 通用查询 | `simvec_search` | `search`，查询字典透传为 JSON | `search`，查询对象透传为 JSON | `Search`，查询映射透传为 JSON | `search`，查询映射透传为 JSON | `simvec_search`，查询列表透传为 JSON |
| Range 检索（经 JSON 查询） | `simvec_search`，`search_mode.Range` | `search`，传入 `search_mode` | 同左 | 同左 | 同左 | 同左；五端均可传，无需新符号 |
| 向量快捷查询 | `simvec_search_vector` | `search_vector`，含过滤器、分数阈值、载荷与向量开关 | `searchVector`，参数语义相同 | `SearchVector`，参数语义相同 | `searchVector`，参数语义相同 | `simvec_search_vector`，参数语义相同 |
| 扩展向量查询 | `simvec_search_vector_ex` | `search_vector_ex`，显式 `has_score_threshold`、负阈值、`offset`、`max_results` | `searchVectorEx`，语义相同 | `SearchVectorEx`，语义相同 | `searchVectorEx`，语义相同 | `simvec_search_vector_ex`，语义相同 |
| 二进制打包查询（旧版兼容） | `simvec_search_packed` ＋ `simvec_free_buffer`，支持完整查询选项；结果为二进制列式缓冲（id、分数、稠密向量），拒收载荷回包 | `search_vector_packed`，保留旧版非负阈值参数组合 | `searchVectorPacked`，保留旧版参数组合 | `SearchVectorPacked`，保留旧版参数组合 | `searchVectorPacked`，保留旧版参数组合 | `simvec_search_vector_packed`，保留旧版参数组合 |
| 二进制打包扩展查询 | `simvec_search_packed` | `search_vector_packed_ex`，显式阈值、偏移、Range 上限 | `searchVectorPackedEx`，语义相同 | `SearchVectorPackedEx`，语义相同 | `searchVectorPackedEx`，语义相同 | `simvec_search_vector_packed_ex`，语义相同 |
| 命名空间检索便捷方法 | `simvec_search` 的 `vectors[].space` | `search_named` | `searchNamed` | `SearchNamed` | `searchNamed`，选项映射覆盖查询顶层 | `simvec_search_named`，点号参数合并到查询顶层 |
| 稀疏检索便捷方法 | `simvec_search` 的 `Sparse` 数据 | `search_sparse` | `searchSparse` | `SearchSparse` | `searchSparse`，`long[]` 下标加 `float[]` 值 | `simvec_search_sparse`，下标/值使用 `I()` 保持数组形状 |
| 单点读取 | `simvec_get` | `get` | `get` | `Get` | `get` | `simvec_get` |
| 计数 | `simvec_count` | `count` | `count` | `Count` | `count` | `simvec_count`，以双精度返回 |
| 过滤计数 | `simvec_count_by_filter` | `count_by_filter`，返回匹配数 | `countByFilter`，返回匹配数 | `CountByFilter`，返回匹配数 | `countByFilter`，返回匹配数 | `simvec_count_by_filter`，以双精度返回匹配数 |
| 分页扫描 | `simvec_scroll` | `scroll`，偏移量可选 | `scroll`，偏移量可选 | `Scroll`，具名 `ScrollPage` 结构，偏移量可选 | `scroll`，具名 `ScrollPage` 记录，偏移量可选 | `simvec_scroll`，具名列表，偏移量可选 |
| 过滤分页扫描 | `simvec_scroll_by_filter` | `scroll_by_filter`，`limit` 仅计匹配，短页须翻至空页，游标为最后匹配 | `scrollByFilter`，语义相同 | `ScrollByFilter`，具名 `ScrollPage` 结构，语义相同 | `scrollByFilter`，具名 `ScrollPage` 记录，语义相同 | `simvec_scroll_by_filter`，具名列表，语义相同 |

该分组五端对齐。打包通道统一拒绝载荷回带，需要载荷时使用通用检索；
解析时校验魔数版本总长度与包体校验和，失败时按非法配置类错误上报并指引回退。
旧打包方法与新增扩展方法并存，扩展方法以 `has_score_threshold` 为准，可表达负阈值、
`offset` 与 `max_results`。Python / JS / Go 原有 named/sparse 便捷方法，Java 与 R
本次补齐 `searchNamed` / `searchSparse` 与 `simvec_search_named` / `simvec_search_sparse`。

该分组五端完全对齐，无缺口。

## 维护与指标

| 能力 | C API | Python Engine | JS Engine | Go Engine | Java Engine | R |
|---|---|---|---|---|---|---|
| 构建索引 | `simvec_build_index` | `build_index` | `buildIndex` | `BuildIndex`，返回是否生效 | `buildIndex`，返回是否生效 | `simvec_build_index`，返回是否生效 |
| 构建量化 | `simvec_build_quantization` | `build_quantization` | `buildQuantization` | `BuildQuantization`，返回是否生效 | `buildQuantization`，返回是否生效 | `simvec_build_quantization`，返回是否生效 |
| 索引是否存在 | `simvec_has_index` | `has_index` | `hasIndex` | `HasIndex` | `hasIndex` | `simvec_has_index` |
| 量化是否存在 | `simvec_has_quantization` | `has_quantization` | `hasQuantization` | `HasQuantization` | `hasQuantization` | `simvec_has_quantization` |
| 丢弃索引 | `simvec_drop_index` | `drop_index` | `dropIndex` | `DropIndex` | `dropIndex` | `simvec_drop_index` |
| 丢弃已发布索引 | `simvec_drop_published_index` | `drop_published_index` | `dropPublishedIndex` | `DropPublishedIndex` | `dropPublishedIndex` | `simvec_drop_published_index` |
| 压缩回收 | `simvec_compact` | `compact`，返回回收后存活数 | `compact`，返回回收后存活数 | `Compact`，返回回收后存活数 | `compact`，返回回收后存活数 | `simvec_compact`，返回回收后存活数 |
| 排空待处理队列 | `simvec_drain_pending` | `drain_pending` | `drainPending` | `DrainPending` | `drainPending` | `simvec_drain_pending` |
| 批量装载窗口 | `simvec_set_bulk_loading` | `set_bulk_loading` | `setBulkLoading` | `SetBulkLoading` | `setBulkLoading` | `simvec_set_bulk_loading` |
| 集合指标快照 | `simvec_collection_metrics` | `collection_metrics` | `collectionMetrics` | `CollectionMetrics` | `collectionMetrics` | `simvec_collection_metrics` |
| 集合指标 OpenMetrics 文本 | `simvec_collection_metrics_openmetrics` | `collection_metrics_openmetrics` | `collectionMetricsOpenMetrics` | `CollectionMetricsOpenMetrics` | `collectionMetricsOpenMetrics` | `simvec_collection_metrics_openmetrics` |
| 进程级指标（队列/缺页/磁盘） | `simvec_process_metrics` | `process_metrics` | `processMetrics` | `ProcessMetrics` | `processMetrics` | `simvec_process_metrics` |
| 进程指标 OpenMetrics 文本 | `simvec_process_metrics_openmetrics` | `process_metrics_openmetrics` | `processMetricsOpenMetrics` | `ProcessMetricsOpenMetrics` | `processMetricsOpenMetrics` | `simvec_process_metrics_openmetrics` |
| 重置集合指标 | `simvec_collection_reset_metrics` | `reset_metrics` | `resetMetrics` | `ResetMetrics` | `resetMetrics` | `simvec_reset_metrics` |
| 单查询执行统计 | `simvec_collection_search_stats` | `search_stats` | `searchStats` | `SearchStats` | `searchStats` | `simvec_search_stats` |
| 维护状态（段级水位） | `simvec_maintenance_status` | `maintenance_status` | `maintenanceStatus` | `MaintenanceStatus` | `maintenanceStatus` | `simvec_maintenance_status` |
| 全局维护扫描 | `simvec_run_maintenance_sweep` | `run_maintenance_sweep` | `runMaintenanceSweep` | `RunMaintenanceSweep` | `runMaintenanceSweep` | `simvec_run_maintenance_sweep` |

该分组五端完全对齐。存储调优仅经原生引擎入口可达，不经绑定暴露。

提交队列的两个新计数随集合指标快照给出：`commit_cancelled`（工单在入日志前
被超时取消，该次写未生效）与 `commit_outcome_uncertain`（工单已进入 WAL 后失败，
结果待重开回放确定）；OpenMetrics 名为 `simvec_commit_cancelled_total` 与
`simvec_commit_outcome_uncertain_total`。

## 文件快照

| 能力 | C API | Python Engine | JS Engine | Go Engine | Java Engine | R |
|---|---|---|---|---|---|---|
| 创建快照 | `simvec_snapshot_collection` | `snapshot_collection` | `snapshotCollection` | `SnapshotCollection` | `snapshotCollection` | `simvec_snapshot_collection` |
| 增量快照 | `simvec_snapshot_collection_incremental` | `snapshot_collection_incremental` | `snapshotCollectionIncremental` | `SnapshotCollectionIncremental` | `snapshotCollectionIncremental` | `simvec_snapshot_collection_incremental` |
| 校验快照 | `simvec_verify_snapshot` | `verify_snapshot` | `verifySnapshot` | `VerifySnapshot` | `verifySnapshot` | `simvec_verify_snapshot` |
| 恢复快照 | `simvec_restore_snapshot` | `restore_snapshot` | `restoreSnapshot` | `RestoreSnapshot` | `restoreSnapshot` | `simvec_restore_snapshot` |

快照元数据以 JSON 字符串返回，WASM 侧不暴露文件快照。
文件快照仅支持 dense 集合；named / kind 集合返回 `InvalidConfig`（错误文本包含
`snapshot is supported for dense collections only`），不存在的集合仍返回 `NotFound`。

## 引擎级默认配置

| 能力 | C API | Python Engine | JS Engine | Go Engine | Java Engine | R |
|---|---|---|---|---|---|---|
| 设置默认 HNSW 配置 | `simvec_set_default_hnsw_config` | `set_default_hnsw_config` | `setDefaultHnswConfig` | `SetDefaultHnswConfig` | `setDefaultHnswConfig` | `simvec_set_default_hnsw_config` |
| 读取默认 HNSW 配置 | `simvec_get_default_hnsw_config`，未设置时返回 JSON 空值 | `get_default_hnsw_config`，未设置时返回空 | `getDefaultHnswConfig`，未设置时返回空 | `GetDefaultHnswConfig`，未设置时返回空 | `getDefaultHnswConfig`，未设置时返回空 | `simvec_get_default_hnsw_config`，未设置时返回空 |
| 设置默认 IVF 配置 | `simvec_set_default_ivf_config` | `set_default_ivf_config` | `setDefaultIvfConfig` | `SetDefaultIvfConfig` | `setDefaultIvfConfig` | `simvec_set_default_ivf_config` |
| 读取默认 IVF 配置 | `simvec_get_default_ivf_config`，未设置时返回 JSON 空值 | `get_default_ivf_config`，未设置时返回空 | `getDefaultIvfConfig`，未设置时返回空 | `GetDefaultIvfConfig`，未设置时返回空 | `getDefaultIvfConfig`，未设置时返回空 | `simvec_get_default_ivf_config`，未设置时返回空 |
| 设置默认量化配置 | `simvec_set_default_quantization_config` | `set_default_quantization_config` | `setDefaultQuantizationConfig` | `SetDefaultQuantizationConfig` | `setDefaultQuantizationConfig` | `simvec_set_default_quantization_config` |
| 读取默认量化配置 | `simvec_get_default_quantization_config`，未设置时返回 JSON 空值 | `get_default_quantization_config`，未设置时返回空 | `getDefaultQuantizationConfig`，未设置时返回空 | `GetDefaultQuantizationConfig`，未设置时返回空 | `getDefaultQuantizationConfig`，未设置时返回空 | `simvec_get_default_quantization_config`，未设置时返回空 |

五端齐全。创建集合时未指定的配置段继续沿用引擎默认值。

## 错误码映射

C 侧共 14 个状态码（含 `OK`），其余 13 个非零状态码在六端全部有具名类型/条件，
基类 `SimvecError` / `simvec_error` 仍保留原始数字码。

已具名映射的全部 13 个非零码：通用错误 `GenericError`、内部错误 `InternalError`、
内存不足 `NoMemoryError`、输入输出错误 `IoError`、数据损坏 `CorruptDataError`、
未找到 `NotFoundError`、已存在 `AlreadyExistsError`、非法配置 `InvalidConfigError`、
非法维度 `InvalidDimensionError`、误用 `MisuseError`、非有限数值 `NonFiniteError`、
容量超限 `CapacityExceededError`、过滤器错误 `FilterError`。

R 对应条件类为 `simvec_generic_error`、`simvec_internal_error`、
`simvec_no_memory_error`、`simvec_io_error`、`simvec_corrupt_data_error`、
`simvec_not_found`、`simvec_already_exists`、`simvec_invalid_config`、
`simvec_invalid_dimension`、`simvec_misuse`、`simvec_non_finite_error`、
`simvec_capacity_exceeded`、`simvec_filter`。
Java 另提供 `codeOf`、`isNotFound`、`isCorruptData` 等辅助判断，
Go 另提供 `CodeOf`、`IsNotFound`、`IsCorruptData` 等辅助判断，
R 另提供 `simvec_code()`、`is_not_found()`、`is_corrupt_data()` 等辅助判断。
WASM 的异常类与映射集合与五端一致。

## Rust 原生能力对照

`LocalVectorEngine` 的健康与身份方法已通过 `simvec_health` 与
`simvec_engine_info` 进入 C API，五端与 WASM 均可用。跨集合事务、
单字段载荷直写、已发布索引独立丢弃、临时集合提升与备份恢复及相关列表、
引擎级默认配置读写均已补齐。`collection_names` 对应集合列表查询，
`root_dir` 由绑定构造参数保存路径覆盖，无需单独暴露。
存储调优仍仅经原生引擎入口可达，不经绑定暴露。
文件快照仅支持 dense 集合，named / kind 集合明确返回 `InvalidConfig`。

## 绑定基础设施对比

- 动态库定位：Python 与 JavaScript 一致，优先读环境变量中的显式路径，
  其次按包相对路径查找工作区构建产物，找不到时抛基类异常并列出尝试过的路径。
  Go 走编译期搜索路径与运行期搜索路径，默认指向工作区构建产物。
  Java 由桥接加载器按系统属性、环境变量、工作区构建产物、系统库路径的顺序定位桥接库，
  并预加载环境变量指定的 Rust 动态库，找不到时列出尝试过的路径。
  R 由 `configure` 在安装期解析显式路径或工作区构建产物并写入构建变量，
  运行期走系统库搜索路径与内嵌运行路径。
- 内存归属：五端一致，入参借用、出参由库分配并由绑定层统一释放，
  调用者不直接接触释放函数。
- 数据穿越：配置、过滤器、载荷、查询走 JSON 文本，向量走连续单精度数组。
  Python 额外接受 numpy 数组，JavaScript 额外接受 `Float32Array`，
  Java 主形态为 `float[]` 另有 `double[]` 重载拷贝转换，
  Go 主形态为 `[]float32` 另有 `Float32s` 辅助转换，
  R 主形态为数值向量由桥接层拷贝转换，计数以双精度返回。
- 资源管理：Python 用上下文管理器加可重复调用的关闭，
  JavaScript 用可重复调用的关闭加显式资源管理符号与是否关闭属性，
  Go 用可重复调用的关闭加是否关闭查询与终结器兜底，
  Java 用可重复调用的关闭加是否关闭查询、资源块写法与回收器兜底，
  R 用可重复调用的关闭加是否关闭查询与终结器兜底。
- 测试覆盖：五绑定烟囱测试场景对等，均覆盖集合、写入、读取、载荷索引、
  索引与量化维护、事务、批量与过滤删除、压缩、提升与默认配置全链路。
  另有 Rust 侧 C API 回归测试覆盖空指针、非法 JSON、正常往返与新增高级路径。
- 打包分发：源码检出默认由调用者构建并指定路径；`tools/ci/` 提供跨平台预编译
  原生库内嵌打包（Python 平台 wheel 内嵌 `simvec/_native/<platform-key>/`，
  npm 包内嵌 `native/<platform-key>/`，Go 模块包内嵌静态 `libsimvec.a`，
  Java jar 内嵌自包含 JNI 桥接，R 源码包内嵌静态 `libsimvec.a` 并由 `configure`
  优先选用）。设计细节与平台矩阵见 `docs/plan/prebuilt-native-packaging.md`。
- 类型描述：Python 随包提供类型存根与 `py.typed` 标记，
  JavaScript 随包提供类型声明，Java 随包提供具名 `ScrollPage` 与 `PayloadIndex` 记录，
  Go 随包提供具名 `ScrollPage` 与 `PayloadIndex` 结构，
  R 以具名列表返回分页与载荷索引；五者均与现有方法签名保持一致。

## WASM 绑定对照（内存形态）

WASM 为浏览器内存形态，与五端本机形态并存。`Rust` 侧是 `MemoryEngine` 加 `WasmEngine` 薄边界，`JS` 侧是 `bindings/wasm` 纯包。复杂值走 JSON 文本复用已有序列化形状，向量走单精度数组。符号含义与五端一致，另用“空操作”表示语义兼容但不生效，用“缺席”表示按设计不提供。

### 生命周期与错误

| 能力 | WASM | 备注 |
|---|---|---|
| 创建引擎 | 有，`new` 无路径 | 会话级内存 |
| 关闭引擎 | 有，`close` 可重复调用加 `closed` 查询 | 与 JS 一致 |
| 引擎健康快照 | 有，`health` | 恒健康，`engine_name=simvec`，版本取 crate 版本 |
| 引擎身份与能力 | 有，`engineInfo` | `supported_kinds=["Dense","Sparse","Multi"]`，`supports_named_spaces=true` |
| 错误查询 | 缺席 | 调用直接抛类型化异常 |
| 类型化异常 | 有，与本机五端同码 | 13 个非零状态码全部具名 |

### 集合管理

| 能力 | WASM | 备注 |
|---|---|---|
| 创建集合 | 有 | 同形 |
| 删除集合 | 有 | 同形 |
| 集合是否存在 | 有 | 布尔 |
| 列出集合 | 有 | 数组 |
| 集合信息 | 有 | 解析后结构 |
| 集合配置 | 有 | 解析后结构 |
| 图与量化在线更新 | 有（显式报错） | 抛 `InvalidConfigError`：内存形态不支持配置切换 |
| 提升临时集合 | 有（显式报错） | 抛 `InvalidConfigError`：无文件语义 |
| 恢复提升备份 | 有（显式报错） | 抛 `InvalidConfigError`：无文件语义 |
| 列出临时集合 | 有，返回空数组 | 无文件语义 |
| 列出备份代际 | 有，返回空数组 | 无文件语义 |

### 写入与载荷

| 能力 | WASM | 备注 |
|---|---|---|
| 单点写入 | 有 | 同形 |
| 批量写入 | 有 | 同形 |
| 原生批量写入（连续缓冲） | 有，`upsertBatchRaw` | JS 侧校验长度后组装批量点 |
| 命名向量部分更新 | 有，`updateNamedVectors` | 只覆盖声明空间，支持 Dense / Sparse / Multi 空间 |
| 按标识删除 | 有 | 同形 |
| 批量删除 | 有 | 同形 |
| 按过滤器删除 | 有，返回计数 | 同形 |
| 整体替换载荷 | 有 | 同形 |
| 合并载荷字段 | 有 | 同形 |
| 单字段载荷直写 | 有 | 同形 |
| 删除载荷字段 | 有 | 同形 |
| 创建载荷索引 | 有，仅声明 | 检索仍精确扫描 |
| 删除载荷索引 | 有，返回是否命中 | 同形 |
| 列出载荷索引 | 有 | 同形 |

### 事务

| 能力 | WASM | 备注 |
|---|---|---|
| 跨集合提交 | 有 | 按集合排序逐集合应用，单集合失败即停 |

### 读取与检索

| 能力 | WASM | 备注 |
|---|---|---|
| 通用查询 | 有 | 同形 |
| 向量快捷查询 | 有，`JS` 侧组装通用查询 | 单一检索入口 |
| 扩展向量查询 | 有，`searchVectorEx` | 支持显式阈值、偏移、`Range`/`TopK` 上限 |
| 打包形状查询 | 有，`searchVectorPacked` | 由通用查询组装 `{ids,scores,vectors,dim}`，非二进制缓冲 |
| 命名空间/稀疏/多向量查询 | 有 | 通用 `search` 支持多目标融合；另提供 `searchNamed` / `searchSparse` 便捷方法 |
| 打包形状查询扩展名 | 有，`searchVectorPackedEx` 别名 | 语义同 `searchVectorPacked` |
| 单点读取 | 有，缺失抛未找到 | 与本机一致 |
| 计数 | 有，宿主数字 | 同形 |
| 过滤计数 | 有，宿主数字 | 纯只读，与本机同语义 |
| 分页扫描 | 有，回点位数组加下一页标记 | 同形 |
| 过滤分页扫描 | 有，回点位数组加下一页标记 | `limit` 仅计匹配，短页须翻至空页 |

### 维护与指标

| 能力 | WASM | 备注 |
|---|---|---|
| 构建索引 | 空操作，返回未生效 | 内存精确扫描 |
| 构建量化 | 空操作，返回未生效 | 同上 |
| 索引是否存在 | 有，恒为假 | 同上 |
| 量化是否存在 | 有，恒为假 | 同上 |
| 丢弃索引 | 空操作，缺失集合抛未找到 | 同上 |
| 丢弃已发布索引 | 空操作，缺失集合抛未找到 | 同上 |
| 压缩回收 | 有，返回存活数 | 点位即时删除 |
| 排空待处理队列 | 空操作 | 无后台队列 |
| 批量装载窗口 | 空操作，仍校验集合存在 | 无批量装载窗口 |
| 集合指标快照 | 有（内存引擎真实计数） | 同形，含 `search_window`/`apply_txn_window` |
| 集合指标 OpenMetrics 文本 | 有 | 复用 Rust 侧纯文本渲染 |
| 进程级指标（队列/缺页/磁盘） | 有，OS 字段为 null | wasm 无进程文件系统 |
| 进程指标 OpenMetrics 文本 | 有 | OS 字段不产生样本 |
| 重置集合指标 | 有 | 同形 |
| 单查询执行统计 | 有，`path` 恒为 exact，探测数 null | 内存精确扫描 |
| 维护状态（段级水位） | 有，`maintenanceStatus` | 恒健康、无 WAL/段，仅返回配额字段 |
| 全局维护扫描 | 空操作 | 无后台线程 |

### 文件快照

| 能力 | WASM | 备注 |
|---|---|---|
| 创建/增量/校验/恢复文件快照 | 缺席 | 内存形态无文件段与 WAL；改用 JSON 快照导出/导入 |

### 引擎级默认配置

| 能力 | WASM | 备注 |
|---|---|---|
| 默认 HNSW 读写 | 有（显式报错 / 返回 null） | setter 抛 `InvalidConfigError`，getter 返回 `null` |
| 默认 IVF 读写 | 有（显式报错 / 返回 null） | 同上 |
| 默认量化读写 | 有（显式报错 / 返回 null） | 同上 |

### 多空间能力边界

WASM 的 `MemoryEngine` 现支持单空间 Dense / Sparse / Multi 集合与具名多空间布局，
包含 named 部分 upsert（保留未声明空间）、`updateNamedVectors`、多目标查询与融合排序、
稀疏 IDF 权重与 Multi MaxSim，全部走单线程精确扫描；`engineInfo()` 报告
`supported_kinds=["Dense","Sparse","Multi"]` 与 `supports_named_spaces=true`。
索引构建/量化/压实/维护仍为空操作或恒假；无文件段与 WAL，因此
`updateIndexAndQuantization`、提升/恢复显式报错，`maintenanceStatus` 仅返回配额与健康字段。

### 持久化

| 能力 | WASM | 备注 |
|---|---|---|
| 导出快照 | 有，版本一 JSON | 调用者自理存储 |
| 导入快照 | 有，先校验后替换 | 损坏拒绝 |
| 修订计数 | 有，单调递增 | 每次实际变更推进，只读不推进 |
| 分集合导出导入 | 有 | 不影响其他集合 |
| 单文件 OPFS 适配 | 有，可选 `persist.js` | 临时文件加读回验证，保留备份，缺失接口时回落报错 |
| 分片目录 OPFS 适配 | 有，可选 `persist.js` | 每集合一文件加清单 |
| 存在查询与删除 | 有 | 单文件管理 |
| 配额与持久许可 | 有 | 缺失接口时显式报错 |
| 自动保存 | 有，可选 `persist.js` | 防抖加页面隐藏刷盘，后台失败走回调 |

## Go 绑定对照

Go 绑定（`bindings/go`，cgo 薄封装）覆盖全部 70 个业务导出函数（另 2 个释放辅助为内部调用），逐一映射，
方法命名按 Go 首字母大写驼峰改写，语义与 Python 和 JavaScript 两绑定一致：
存在性查询返回布尔值，删除载荷索引返回是否命中，构建索引与构建量化返回是否生效，
过滤删除与压缩返回计数，查询与读取返回解析后的通用结构，默认配置未设置时返回空。

差异仅来自语言习惯：点标识只接受字符串，整数标识由调用者先转字符串；
向量主形态为 `[]float32`，另提供 `Float32s` 辅助转换双精度入参；
配置、过滤器、载荷、查询为可序列化值，统一序列化为 JSON 后透传；
输出的 JSON 文本解析为通用结构返回，其中分页扫描为具名 `ScrollPage` 结构，
载荷索引列表为具名 `PayloadIndex` 结构。

错误映射与现有绑定完全一致：13 个非零状态码返回具名包装错误并保留数字码，
另提供 `IsNotFound`、`IsCorruptData`、`IsIoError`、`IsNonFinite` 等辅助判断与 `CodeOf`。
本次新增 `Health`、`EngineInfo` 与 `SearchVectorPackedEx`。
资源管理为可重复调用的关闭加是否关闭查询与终结器兜底，另有只读的最近状态码与错误文本访问。
动态库定位走编译期搜索路径与运行期搜索路径，默认指向工作区构建产物，
调用者保持绑定与动态库来自同一检出；启用 cgo 与 C 工具链为前置要求。
冒烟测试与现有绑定场景对等，另加错误映射、重复关闭、小规模并发读写用例。

## Java 绑定对照

Java 绑定（`bindings/java`，JNI 薄封装）覆盖全部 70 个业务导出函数（另 2 个释放辅助为内部调用），
方法命名按 Java 首字母小写驼峰改写，语义与 Python、JavaScript、Go 绑定一致：
存在性查询返回布尔值，删除载荷索引返回是否命中，构建索引与构建量化返回是否生效，
过滤删除与压缩返回计数，查询与读取返回解析后的通用结构，默认配置未设置时返回空。

差异仅来自语言习惯：点标识只接受字符串，整数标识由调用者先转字符串；
向量主形态为 `float[]`，另提供 `double[]` 重载拷贝转换并在自述中注明窄化语义；
配置、过滤器、载荷、查询为通用映射或列表，统一序列化为 JSON 后透传；
输出的 JSON 文本解析为通用结构返回，其中分页扫描为具名 `ScrollPage` 记录，
载荷索引列表为具名 `PayloadIndex` 记录。文本穿越统一走标准 UTF-8 字节形态，
桥接层按字节长度构造结果，不经过改写版 UTF-8。

错误映射与现有绑定完全一致：13 个非零状态码抛出具名异常并保留数字码与 `getCode()` 访问，
另提供 `isNotFound`、`isCorruptData`、`isIoError`、`isNonFinite` 等辅助判断与 `codeOf`。
本次新增 `health`、`engineInfo`、`searchVectorPackedEx` 以及 `searchNamed` / `searchSparse`。
资源管理为互斥执行下的可重复调用关闭加是否关闭查询、资源块写法与回收器兜底，
另有只读的最近状态码与错误文本访问。动态库定位由桥接加载器按系统属性、
环境变量、工作区构建产物、系统库路径的顺序完成，调用者保持绑定、
桥接库、动态库三者来自同一检出；启用 C 工具链与 JDK 头文件为前置要求。
冒烟测试与现有绑定场景对等，另加错误映射、重复关闭、小规模并发读写用例。

## R 绑定对照

R 绑定（`bindings/r`，基础 R 外部指针加 C 桥接）覆盖全部 70 个业务导出函数（另 2 个释放辅助为内部调用），
函数命名按 R 小写下划线风格改写为 `simvec_*`，
语义与 Python、JavaScript、Go、Java 绑定一致：存在性查询返回逻辑值，
删除载荷索引返回是否命中，构建索引与构建量化返回是否生效，
过滤删除与压缩返回计数，查询与读取返回解析后的列表结构，
默认配置未设置时返回空。

差异仅来自语言习惯：点标识只接受字符向量，整数标识由调用者先转字符；
向量主形态为数值向量，由桥接层拷贝转换为连续单精度数组并在自述中注明窄化语义，
计数以双精度返回；配置、过滤器、载荷、查询为 R 列表，
统一经 jsonlite 序列化为 JSON 后透传；输出的 JSON 文本解析为列表返回，
其中分页扫描为含点位与下一页标记的具名列表，载荷索引列表为列表。

错误映射与现有绑定完全一致：13 个非零状态码发出具名条件并保留数字码，另提供
`simvec_code()` 与 `is_not_found()`、`is_corrupt_data()`、`is_io_error()` 等辅助判断。
本次修复 NAMESPACE 中错误的 `simvec_search_packed` 导出，补齐
`simvec_update_index_and_quantization`、`simvec_search_vector_packed` 与新方法导出；
新增 `simvec_health`、`simvec_engine_info`、`simvec_search_vector_packed_ex`、
`simvec_search_named`、`simvec_search_sparse`。
资源管理为可重复调用的关闭加是否关闭查询与终结器兜底，
另有只读的最近状态码与错误文本访问。动态库定位由 `configure`
在安装期解析显式路径或工作区构建产物并写入构建变量，
调用者保持绑定与动态库来自同一检出；启用 C 工具链为前置要求，
同一引擎对象不支持并发调用。冒烟测试与现有绑定场景对等。
