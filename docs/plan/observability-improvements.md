# 可观测性补齐：任务清单与修改方案

基于性能监控分析（P0/P1/P2 三级），本轮补齐指标与观测面缺口。原则：保持
wait-free 埋点、零第三方监控依赖、serde 默认值兼容（新字段一律
`#[serde(default)]` 或纯 Serialize 增量）、不改 c_api（新增字段经既有
`simvec_collection_metrics` JSON 自动透出；新增函数仅 Rust API + CLI，
FFI/绑定暴露为后续任务）。

## 任务清单

| ID | 任务 | 优先级 | 状态 |
|----|------|--------|------|
| T1 | 延迟摘要补 min/max | P0 | 已完成 |
| T2 | 指标快照时间基准 + 重置 API | P0 | 已完成 |
| T3 | HNSW 候选代价累计计数（visited/decoded） | P0 | 已完成 |
| T4 | wasm/memory_engine 真实指标 | P0 | 已完成 |
| T5 | 清理 metrics.rs 陈旧注释 | P0 | 已完成 |
| T6 | 阈值化慢查询日志 | P1 | 已完成 |
| T7 | 错误分类计数 | P1 | 已完成 |
| T8 | 查询执行统计 API（explain --exec）+ named/kind 路径归属修正 | P1 | 已完成 |
| T9 | WAL 字节水位 + 进程缺页/维护队列观测 | P1 | 已完成 |
| T10 | 滑动窗口直方图 | P2 | **推迟**（见下） |
| T11 | 零依赖 OpenMetrics 文本渲染 | P2 | 已完成 |
| T12 | 维护队列深度 | P2 | 已完成（并入 T9 进程指标） |
| T13 | 磁盘空间水位 gauge | P2 | **推迟**（见下） |

落地备注：新增 Rust API（`search_stats`/`reset_collection_metrics`/`process_metrics`）与 CLI
命令（`reset_metrics`/`process_metrics`/`explain --exec`）仅在 Rust + CLI 层；指标快照新字段经
既有 `simvec_collection_metrics` JSON 自动透出全部绑定。named/kind 的 compact 在无垃圾时提前
返回、不发布图（测试需先制造删除）——归属修正测试据此搭台。

## 修改方案（按实施顺序）

### T5 + T1 — metrics.rs：陈旧注释与延迟 min/max

* 删除 `PowerLatencyHistogram` 文档中对已移除 observability 模块
  `LatencyHistogram` 的引用（AGENTS.md 要求不留陈旧陈述）。
* `PowerLatencyHistogram` 增加 `min_nanos`（初值 `u64::MAX`）与
  `max_nanos` 两个原子量，`record` 用 `fetch_min/fetch_max` 更新；
  `LatencySummary` 增加 `min_nanos: Option<u64>`、`max_nanos: Option<u64>`
  （`None` 表示无样本）。零样本时保持全 `None`，既有测试断言不受影响。
* 验收：`histogram_percentiles_within_factor_of_two` 等用例断言
  min=100ns、max=300ns；空直方图 min/max 为 `None`。

### T2 — 时间基准与重置

* `Metrics` 用 `started_unix_ms: AtomicU64` 记录统计起点（经
  `unix_ms_now()` 捕获；`target_arch = "wasm32"` 上恒 0，避免
  `SystemTime::now` 在 wasm32-unknown-unknown 上 panic）。
* `MetricsSnapshot` 增加 `started_unix_ms: u64`、`uptime_ms: u64`（纯
  Serialize 增量，消费端向后兼容）。
* `Metrics::reset()`：清零全部计数器与直方图（含 min/max 哨兵复位）并
  刷新起点。并发语义：非原子成组复位，快照期间复位会得到混合值——与
  `pg_stat_reset` 相当，文档注明。
* `LocalVectorEngine::reset_collection_metrics(collection)`（dense/
  named/kind 三路）+ CLI `reset_metrics <collection>`。
* 验收：计数、直方图、起点复位可测；CLI 输出 JSON。

### T3 — HNSW 候选代价累计计数

* `Metrics` 增加 `search_candidates_visited`、`search_candidates_decoded`
  累计计数（`record_probe_stats(visited, decoded)`）；快照同名字段。
* 在 `storage/search/ann.rs` 的 HNSW 探测出口（首轮、iterative、
  ef-doubling 三处 `probe_segmented_hnsw*` 返回后）汇入累计值。
* 验收：单测 record 后 snapshot 计数正确；HNSW 路径调用点埋好。

### T4 — memory_engine 真实指标

* `MemoryCollection` 增加 `metrics: Metrics` 字段（随集合创建）。
* 打点：`upsert/upsert_batch/delete/delete_batch/delete_by_filter/
  apply_txn` 记 `record_apply_txn`；`search` 记 `record_search(Exact,…)`
  并传 `effective_limit()` 作为 k；错误记对应 error 计数。
* wasm32 上无 `Instant`：`memory_engine` 内置计时助手，wasm32 返回
  `Duration::ZERO`，原生返回真实耗时。
* `collection_metrics` 返回 `collection.metrics.snapshot()`（不再返回
  空快照）。
* 验收：`memory_engine_tests` 中断言快照计数非默认值。

### T6 — 慢查询日志

* `SIMVEC_SLOW_QUERY_MS`（进程级一次解析，`OnceLock<Option<u64>>`，
  语义与 `SIMVEC_QUERY_PROFILE` 一致）：查询耗时 ≥ 阈值时输出一行
  结构化日志到 stderr：`[simvec-slow-query] path=… filtered=… k=…
  elapsed_ms=…`。只记录不干预，与"不用超时掩盖合法慢服务"政策一致。
* 实现：`record_search` 签名扩为 `(path, filtered, k, elapsed)`，阈值
  判定与输出集中在 `metrics.rs`；全部 10 个调用点补传
  `query.effective_limit()`。
* 验收：单测覆盖阈值判定函数；设置环境变量跑一次搜索可观察输出
  （测试只测判定逻辑本身）。

### T7 — 错误分类计数

* `error.rs` 增加 `ErrorCategory`（`InvalidConfig`/`NotFound`/`Capacity`/
  `InsufficientSpace`/`CorruptData`/`Io`/`Other`）与
  `VectorSearchError::category()` 映射：
  * InvalidConfig：`InvalidConfig`、`InvalidCollectionName`、
    `InvalidVectorDimension`、`InvalidPointId`、`NonFiniteElement`、
    `UnsupportedMetric`、`Filter`
  * NotFound：`CollectionNotFound`、`CollectionIncomplete`
  * Capacity：`CapacityExceeded`；InsufficientSpace：`InsufficientSpace`
  * CorruptData：`CorruptData`；Io：`Io`
  * Other：`CollectionAlreadyExists`、`Serialization`、`Json`、`Internal`
* `Metrics` 三组分类计数（search/upsert/delete 各 7 个原子量），记录
  方法改为 `record_search_error_kind(&VectorSearchError)` 等，总数计数
  保持不变；`MetricsSnapshot` 增加
  `search/upsert/delete_errors_by_kind: ErrorBreakdown`（Serialize）。
* 埋点保持在引擎包装层（op-type 归属精确原则不变），`engine/data.rs`
  的 `inspect_err` 闭包把错误传入。
* 验收：各变体映射单测；snapshot 含分类字段。

### T8 — 查询执行统计 + 路径归属修正

* `metrics.rs` 增加 `SearchExecStats`（Serialize）：`path`（exact/ivf/
  hnsw/quantized）、`filtered`、`k`、`results`、`retries`、
  `candidates_visited`/`candidates_decoded`（`Option<u64>`，无探测统计
  的路径为 `None`）、`elapsed_ms`。
* `CollectionStore::search_with_stats`：`search` 重构为内部
  `search_inner(query, Option<&mut SearchExecStats>)`；分发器填 path/k/
  results/elapsed，HNSW 探测统计填 visited/decoded（其他路径留 `None`）。
* `LocalVectorEngine::search_stats(collection, query)`：dense 走
  `search_with_stats`；named/kind 跑现有搜索并填部分字段（无探测统计）。
* CLI `explain <collection> <query_json> [--exec]`：无 `--exec` 行为
  不变（纯计划，不执行）；带 `--exec` 在计划 JSON 上追加 `execution`
  对象（`search_stats` 结果）。
* 归属修正：named/kind 搜索在任一稠密空间实际走 ANN 探测时记录
  `SearchPath::Hnsw`（现状恒记 Exact，掩盖 HNSW 路径占比）。
* 验收：dense 集合 `explain --exec` 返回 visited/decoded；named 集合
  ANN 探测计入 Hnsw 计数；COMMANDS/README/测试同步。

### T9 + T12 — WAL 水位、缺页与维护队列

* `MaintenanceStatus` 增加 `#[serde(default)] wal_bytes: u64`：dense
  取 `wal.appended_bytes()`（既有原子计数），named/kind 取对应 WAL
  有效字节（若无则报 0 并注明）。写放大由宿主对 wal_bytes 与逻辑字节
  做差分推导。
* `types/info.rs` 增加 `ProcessMetrics`（Serialize）：`started_unix_ms`、
  `uptime_ms`、`maintenance_jobs_pending`（`in_flight` 去重集合大小，
  含排队与执行中）、`page_faults_minor/major: Option<u64>`（Linux 读
  `/proc/self/stat`，其余平台 `None`）。
* `LocalVectorEngine::process_metrics()` + CLI `process_metrics` 命令。
* 验收：Linux 下缺页计数随操作增长；pending 计数在作业入队后非零可测
  （或至少构造入队后 >0）；MaintenanceStatus 含 wal_bytes。

### T11 — OpenMetrics 渲染

* `MetricsSnapshot::to_openmetrics(name, extra_labels)`：纯格式化、无
  依赖；计数器输出 `counter`，延迟摘要输出 `summary`（quantile 0.5/
  0.95/0.99，纳秒转秒），`apply_queue_depth` 输出 `gauge`。单位与
  命名遵循 OpenMetrics（秒）。
* 验收：单测断言输出含 `# TYPE`、样本名与标签、数值转秒正确。

### CLI 与文档义务

* 新命令 `reset_metrics <collection>`、`process_metrics`；`explain`
  增加 `--exec` 可选参数。同步 `cli/src/commands.rs` 的 `COMMANDS`、
  `cli/README.md`、`cli/tests/`（`coverage.rs` 覆盖断言 + 对应行为
  用例）。
* AGENTS.md "Indexes, maintenance, and observability" 节补充
  `MaintenanceStatus` 新增 wal_bytes、ProcessMetrics 面（替换式更新，
  不留变更史）。
* `docs/binding-matrix.md`：本轮不动 c_api，指标快照新字段经既有
  `simvec_collection_metrics` 自动透出，无需矩阵行变更；新增 Rust/CLI
  面（reset/process_metrics/search_stats）的 FFI 与六绑定暴露列为
  后续任务（矩阵如有 CLI 列则补记）。

### 测试与验收总纲

* `cargo test -p simvec`、`cargo test -p simvec-cli` 全绿；
  `cargo build` 通过；`QUICK=1` 基准不回归（本轮无热路径开销新增：
  慢查询判定为一次 OnceLock 读；探测计数为两次 relaxed 原子加）。
* 新增字段全部向后兼容（Serialize 增量 / `#[serde(default)]`）。

## 推迟项（带触发条件）

> 三项的详细设计（数据结构、算法、ABI、测试与实施顺序）见同目录
> **`observability-deferred-design.md`**。**状态：三项均已实施**
> （T10 时间分片窗口直方图、T13 磁盘水位、C API/六绑定暴露），落地备注见该文档末尾。

* **T10 滑动窗口直方图**：需要环形缓冲多套直方图与快照合并语义，
  开销与复杂度高；宿主对累积快照做定时采样差分已可得到窗口分位近似。
  触发条件：宿主明确要求进程内窗口分位（如"最近 5 分钟 p99"）且采样
  差分方案被证伪。
  设计要点：时间分片环形 `PowerLatencyHistogram`（6 槽），记录路径 wait-free
  （仅切片边界一次 CAS），只对 `search`/`apply_txn` 开窗口（≈6.5 KB/集合）。
* **T13 磁盘空间水位 gauge**：`statvfs` 需引入 `libc`/`nix` 直接依赖或
  shell 调用，与零依赖原则冲突，属依赖决策（ADR 级）。触发条件：
  `compaction_space_rejections` 在生产负载中实际出现，需要主动告警先于
  拒绝发生；或项目接受 libc 依赖。
  **设计期发现**：`libc = "0.2"` 已是 `cfg(unix)` 直接依赖，unix 侧
  `statvfs` 零新增依赖，原推迟理由不成立；仅 Windows（需 `windows-sys`）
  保持推迟。设计要点：`ProcessMetrics.disk: Option<DiskUsage>`，
  on-demand 采集，水位常量 0.85/0.95。
* **新增函数的 c_api/绑定暴露**（reset/process_metrics/search_stats）：
  需重生成 `include/simvec.h` 并更新 `docs/binding-matrix.md` 与六绑定，
  单独一轮完成。触发条件：任一绑定用户需要该能力。
  设计要点：沿用 JSON 出参模式只加新符号；快照新字段已随既有
  `simvec_collection_metrics` 自动透出，绑定只需薄封装。
