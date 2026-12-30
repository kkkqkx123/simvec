# 内存上限治理方案

本文给出当前内存上限问题的细化修改方案，所有决策点均已定案，不再保留待选项。实施时按阶段提交，每个阶段自带测试与文档更新。
后续针对实现审查结果的口径修正与最终决策见 [`memory-limits-hardening.md`](memory-limits-hardening.md)；下表 D6/D7、D11、D19、D20、D25 已按加固方案回写定案结论。

## 背景与目标

当前内存控制是局部、可选的，且缺少进程/引擎级总预算。主要问题：

- `max_points`、`soft_bytes`、`max_bytes` 默认均为 `None`；`soft_bytes` 实际只告警，没有降级行为。
- `StorageConfig::build_memory_budget_bytes` 只覆盖 dense 集合的构建路径，且按集合总估算判断，不是构建增量。
- IVF/量化/Elkan k-means 的训练采样存在未受预算约束的临时内存；Elkan 阈值把元素数当字节数。
- 查询的 `limit`、`offset`、`ef_search` 无上限；exact scan 存在按 `segments × k` 预分配风险。
- `Memory::Pinned` 没有真正锁定内存；默认为 `None` 时实际是 demand paging，和枚举默认 `Cached` 不一致。
- 各 store 的配额估算公式不一致，memory engine 覆盖写入的大 payload 基本不计入配额。

目标：在不改变底层存储格式与正确性契约的前提下，建立“引擎总预算 + 集合准入配额 + 构建预留 + 查询上限 + 真实软降级”的完整内存治理，同时修正估算口径和文档。

非目标：不做 spill-to-disk 索引构建，不引入新的 ANN/量化算法，不改变 on-disk file version，不在本方案中扩展 C ABI 的引擎打开接口。

## 不变量与兼容性

- 公开分数契约不变：返回分数高于等于即更好；ANN/量化始终只是候选生成，最终分数由权威向量重算。
- 所有新增配置字段均带 `#[serde(default)]`；旧 JSON、旧配置、旧 collection 数据可直接读取；不修改 `meta.bin` / `spaces.json` / WAL / 数据文件格式版本。
- 所有新限制默认关闭（`None`）或保持现有默认行为；显式设置后才改变行为。
- 超预算时优先保证正确性：ANN/量化构建跳过并退回 exact scan；写入因硬上限失败时必须在写 WAL 之前拒绝。
- 任何自动跳过都不得把半成品派生文件发布为可用索引。

## 最终决策清单

| # | 决策点 | 最终决策 |
|---|---|---|
| D1 | 引擎级内存预算字段与默认值 | 在 `StorageConfig` 新增 `memory_budget_bytes: Option<u64>`，默认 `None`；设置时必须 `>= 1`。语义为同一引擎根目录下所有已加载集合的**准入估算总和 + 活跃构建预留**硬上限，不是 OS RSS。 |
| D2 | 引擎预算超限时打开行为 | 打开已有集合永不失败；若存量已超预算，正常打开并把 `memory_over_budget` 置真，允许读、删除、checkpoint、compaction（可回收空间），拒绝增长型写入和构建，直到 reconcile 后低于预算。 |
| D3 | 内存口径 | 统一以各 store 的 `quota_used_bytes()` 作为准入、配额和引擎预算的唯一口径。dense 新增该名称并保留 `memory_estimate()` 作为同值别名；`memory_bytes` 仅作展示，不参与准入计算。引擎预算不读取进程 RSS 做硬判定。 |
| D4 | 引擎预算预留机制 | 引擎持有 `MemoryAccount`（原子已用/已保留 + 集合账本）。写入准入在写 WAL 前按 `projected - current` 预留 delta；成功后 reconcile，失败/回滚释放；构建按本次构建增量预留并持有 guard 到构建结束；集合创建/删除/compaction 发布/checkpoint 后更新账本。 |
| D5 | 引擎预算错误类型 | 增长被引擎预算拒绝时返回 `InsufficientSpace { operation: "upsert into <name> (engine memory budget)", needed: <projected total>, available: <budget remaining> }`。每集合硬配额与引擎总预算同时检查，先触发者返回同一错误类型。 |
| D6 | `soft_bytes` 语义 | 实现真正的软降级：集合当前估算超过 `soft_bytes` 时，自动维护仅跳过 `Build` 类作业（含 named 自动 ANN 重建），**保留自动 `Compact`** 以回收死槽、使估算有机会回落到 `soft_bytes` 以下（其派生图重建仍受构建预算约束）；`Checkpoint`/`Drain` 保留；写入仍成功。手动调用 `build_index`、`build_quantization`、`compact_collection` 不受软配额阻止，只受硬限制和构建预算阻止。 |
| D7 | 软降级观测 | 新增每集合计数 `quota_soft_degraded: u64`（`MetricsSnapshot`、OpenMetrics），每次因软配额跳过自动 `Build` 作业加一；保留既有 `quota_soft_hits`。 |
| D8 | `build_memory_budget_bytes` 新语义 | 保留字段名。解释为每集合构建准入门槛：`当前 quota_used_bytes + 本次构建增量预留 <= build_memory_budget_bytes` 才构建；否则跳过构建并保持 exact scan。覆盖 dense `CollectionStore`、named `SpaceAnn`/`SpaceQuant` 重建；kind 无 ANN 无需接入。compaction 的数据重写不受此预算阻止，只跳过图/量化重建。 |
| D9 | 构建预算默认值 | 默认保持 `None`（不因现有行为突变而破坏兼容）；推荐在配置文档给出显式设置示例。`build_memory_budget_bytes` 仍按集合计算，引擎总预算负责跨集合聚合。 |
| D10 | 构建增量预留计算 | 新增内部 `BuildAdmission`：先计算 `build_extra = sample_bytes + normalized_copy_bytes + new_graph_bytes + codebook_bytes`（按实际构建类型取项），再同时通过每集合预算和 `MemoryAccount::try_reserve_build`；任一失败返回 `Ok(false)` 跳过构建并记录原因日志，不返回 fatal error。 |
| D11 | 构建采样预算 | 固定 `BUILD_SAMPLE_BUDGET_BYTES = 64 MiB`；有效采样预算由**剩余预算**决定：`min(64 MiB, min(per_collection_remaining, engine_headroom) / 4)`，无 1 MiB 下限。采样预算经 `BuildGuard` 透传且计入统一 `BuildPlan`，不超过构建增量预留；预算不足以容纳一条样本时跳过训练型构建，不把 0 抬成 1 条样本。 |
| D12 | IVF 采样上限 | `IvfConfig::validate` 新增 `sample_limit >= 1` 校验。实际采样条数 `min(config.sample_limit, max(1, sample_budget / (dim*4*spherical_factor)))`；Cosine/Dot 的 `spherical_factor = 2`（为归一化副本留预算），其他为 1。构建和漂移检查的所有采样路径共用该计算。 |
| D13 | 标量/乘积量化采样 | 标量：有效采样值数 `min(4_000_000, sample_budget / 4)`，再换算为 slot 数。乘积：每个子空间采样条数 `min(10_000, max(1, sample_budget / (subdim*4)))`；训练前把样本字节与 `256 * dim * 4` 字节 codebook 计入构建增量预留。`SpaceQuant` 使用同一计算，不复用固定常量。 |
| D14 | Elkan 阈值修正 | 将常量改为字节语义 `ELKAN_MEMORY_LIMIT_BYTES = 64 MiB`。`use_elkan` 条件按 `n * k * size_of::<f32>() * 2` 计算（`lower_bound` 矩阵加一轮临时 `AssignResult` 上界），使用 `checked_mul` 防溢出；超限或不安全时走 Lloyd。 |
| D15 | 查询结果上限 | `StorageConfig` 新增 `max_query_limit: Option<usize>`，默认 `None`，设置时 `>= 1`。在 dense/named/kind 的 `search`/`search_with_stats`/`scroll`/`scroll_by_filter` 入口检查 `offset.saturating_add(effective_limit())`（scroll 检查 `limit`）；超过返回 `InvalidConfig`，错误文本明确包含 window 与上限。 |
| D16 | 查询 ef 上限 | `StorageConfig` 新增 `max_query_ef_search: Option<usize>`，默认 `None`，设置时 `>= 1`。每查询/集合默认有效 `ef` 统一钳制为 `min(requested, cap)`，不报错；日志 debug 记录钳制。IVF `nprobe`/`max_probes` 与迭代轮数已有自身闭合上限，不再增加第二套上限。 |
| D17 | 查询分配策略 | exact scan 每个 segment 的 heap 初始容量为 `min(k, local_live_upper_bound)`；finish 阶段 heap 容量为 `min(k, candidates.len())`；ANN candidate `Vec::with_capacity` 上限与实际可用 slot 数取小，禁止按 `limit * segments` 无界预分配。结果集语义不变。 |
| D18 | memory engine 查询与存储修复 | memory engine `search` 改为流式 top-k heap（`offset + effective_limit` 为 k），只对最终页面克隆 payload/vector；`delete_by_filter`/`scroll` 只保留当前需要的条目。`upsert` 对覆盖写入也按完整 payload 序列化字节计入配额，`collection_info` 使用同一估算。memory engine 无 `StorageConfig`，不接引擎预算/查询上限，只做上述内部内存修复。 |
| D19 | `Memory` 放置语义 | 将 `Memory::default()` 改为 `Cold`，与缺省 `Option<Memory> == None` 的实际 demand-paged 行为对齐。`Pinned` 保留序列化兼容（别名 `"pinned"` / `"Pinned"`），降级为 `Cached` 的同义预热行为：不实现 `mlock`，文档明确不再承诺锁定内存；dense 向量空间（含命名集合的 dense 空间）仍拒绝 `Pinned`。 |
| D20 | 预热门控 | 打开时预热只在显式 `Cached`/`Pinned` 放置时执行；若设置 `memory_budget_bytes` 且**引擎账本在全部集合载入后的总占用**已超预算、或集合 `soft_bytes` 已超，跳过预热并记录日志；预算内正常预热。引擎打开先以 `warm_on_open = false` 载入各集合，在 `assemble()` 建立账本后统一预热；独立打开单集合时按该集合自身估算与软配额门控。 |
| D21 | 配额估算修复 | dense `estimate_locked` 增加 `FilterBitmap` 已分配字节与 `PayloadIndexManager` 估算字节；named/kind 每点增长按 dtype 实际向量字节计算，multi 乘以 `max_vectors_per_point`，并保留固定开销；named/kind `quota_used_bytes` 额外计入 `MutableRam` postings 堆字典估算；memory engine 计入完整 payload 字节。 |
| D22 | `max_points` 校验统一 | 将 `max_points == Some(0)` 拒绝逻辑移入 `CollectionConfig::validate_quota()`，使 dense/named/kind/memory engine 全部一致；保留 dense `store_open.rs` 的防御检查（可复用同一消息）。配额与 `max_points` 仍禁止在 tier update 中变更。 |
| D23 | payload 大小上限 | `StorageConfig` 新增 `max_payload_bytes: Option<u64>`，默认 `None`，设置时 `>= 1`。dense 有效上限为 `min(payload page 可容纳编码字节, max_payload_bytes)`；named/kind 在写入校验时检查序列化 JSON 字节不超过该字段（`None` 表示保持现状无上限）。超过返回 `InvalidConfig`。 |
| D24 | sparse 字典与 `doc_freq` | 默认仍为 `MutableRam`，不改变兼容行为；不迁移 `doc_freq` 到 mmap（避免格式变化）。在 `memory_bytes()`/`quota_used_bytes()` 中按 D21 计入字典与 `doc_freq` 的堆估算；文档明确高基数稀疏集合应显式选择 `Mmap`。 |
| D25 | 配置暴露与绑定 | `max_query_limit`、`max_query_ef_search`、`max_payload_bytes`、`memory_budget_bytes` 全部进入 `StorageConfig`，通过 Rust API 与 CLI `--storage`/`--storage-file` 暴露；C ABI/六绑定/wasm 不新增打开接口，使用默认 `None`，并在 `docs/binding-matrix.md` 与 `docs/configuration.md` 明确注明；`ProcessMetrics` 新字段随 JSON/OpenMetrics 透传。新增 Collection 字段无；`CollectionConfig` JSON 形状不变。 |
| D26 | 错误与指标兼容 | 不新增 `VectorSearchError` 变体；查询上限用 `InvalidConfig`，预算/配额用 `InsufficientSpace`，容量用 `CapacityExceeded`。新增指标/状态字段全部 `#[serde(default)]`，OpenMetrics 只增不改。 |
| D27 | 观测字段 | `ProcessMetrics` 增加 `memory_budget_bytes: Option<u64>`、`memory_used_bytes: u64`、`memory_reserved_bytes: u64`、`memory_over_budget: bool`；进程 OpenMetrics 增加对应 gauge/flag。`CollectionInfo`/`MaintenanceStatus` 保留现有配额字段，dense 的 `memory_bytes` 文档更新为展示估算。 |
| D28 | 文档更新范围 | 同批更新 `docs/configuration.md`（内存放置、配额、引擎调优、查询上限）、`AGENTS.md` 相关规则段、`cli/README.md`（若列出 `--storage` 字段）、`docs/binding-matrix.md`（若 `ProcessMetrics` JSON 字段影响绑定类型）。 |

## 分阶段实施

### 阶段 1：配置与校验（D1、D11–D16、D19、D22、D23、D25）

改动文件：

- `src/types/config/storage.rs`
  - 增加 `memory_budget_bytes`、`max_query_limit`、`max_query_ef_search`、`max_payload_bytes` 四个 `#[serde(default)]` 字段及 `Default` 赋值。
  - `validate()` 校验上述设置时非零；新增 `pub(crate) fn validate_query_window(&self, offset: usize, limit: usize) -> Result<()>` 和 `pub(crate) fn cap_ef_search(&self, requested: usize) -> usize`。
- `src/types/config.rs`
  - `validate_quota()` 增加 `max_points == Some(0)` 拒绝。
  - 新增单元测试覆盖每个新字段的默认值、非零校验、`offset+limit` 溢出/超限、`soft_bytes` 与 `max_bytes` 关系。
- `src/types/config/index.rs`
  - `IvfConfig::validate()` 增加 `sample_limit >= 1`；保持 `lists`/`max_probes` 现有校验。
- `src/types/config/memory.rs`
  - `impl Default for Memory` 改为 `Cold`；更新 `Pinned` 文档为兼容别名、不再承诺锁定内存；保留 `populate_on_open` 语义。
- `src/storage/store_open.rs`
  - 移除重复的 `max_points` 零值分支或改为调用统一校验（保持错误文本不变）。
- `docs/configuration.md` 第一阶段先同步配置字段表。

测试：配置反序列化旧 JSON（缺字段）通过；新字段零值拒绝；`InvalidConfig` 文本断言；dense 仍拒绝 `Memory::Pinned`，named/kind 接受但按 `Cached` 预热。

### 阶段 2：配额口径与真实软降级（D3、D6、D7、D21、D22、D24）

改动文件：

- `src/storage/filter_bitmap.rs`
  - 将测试用的 `allocated_bytes()` 提升为 `pub(crate)` 并纳入 `quota.rs` 估算。
- `src/storage/payload_index.rs`
  - 为 `PayloadIndexManager` 增加 `pub(crate) fn estimated_bytes(&self) -> u64`（按当前 capacity 与各字段向量/映射长度粗估，保守即可）。
- `src/storage/store_maintenance/quota.rs`
  - `estimate_locked` 增加 filter bitmap、payload index、稀疏/多向量非 dense 路径不适用项；新增 `pub fn quota_used_bytes(&self) -> u64` 并让 `memory_estimate` 委托它。
  - 引擎预算调用统一使用 `quota_used_bytes()`。
- `src/named_store/read.rs`、`src/kind_store/read.rs`
  - `quota_per_point_bytes` 改为按各空间 `dtype().bytes_per_vector(dim)` 计算，multi 再乘 `max_vectors_per_point`，保留至少 1024 字节固定开销；`quota_used_bytes` 计入 `posting.memory_bytes()` 的堆字典估算（`postings` 已有该接口，若为私有则提升可见性并涵盖 `doc_freq`）。
- `src/memory_engine/points.rs`、`src/memory_engine/lifecycle.rs`
  - 用同一 helper 计算 point 估算（向量 + 固定开销），维护当前 payload 字节总和或按全量 payload 计算，覆盖写入也计入完整 payload；`collection_info` 使用同一函数。
- `src/storage/compaction.rs`、`src/named_store/lifecycle/compaction.rs`、`src/kind_store/lifecycle/compaction.rs`
  - 发布/checkpoint 完成后调用引擎账本 reconcile（阶段 3 接入点，先留出练手）。
- `src/engine/maintenance.rs`、`src/engine/maintenance/scheduler.rs`
  - 在自动执行 `Build` 前检查集合 `quota_soft_exceeded`，命中则跳过并 `record_quota_soft_degraded`；自动 `Compact`、`Checkpoint`/`Drain` 不跳（见 D6）。
  - 手动 API `build_index`、`build_quantization`、`compact_collection` 不经过该跳过逻辑。
- `src/metrics/recorder.rs`、`src/metrics/snapshot.rs`、`src/metrics/openmetrics.rs`
  - 增加 `quota_soft_degraded` 计数与 JSON/OpenMetrics 输出（`#[serde(default)]`）。

测试：构造超软配额集合，自动维护不执行 build/compact、写入仍成功、`quota_soft_degraded` 增加；手动 build 仍执行；named/kind 配额估算含 dtype/multi 与 posting 堆；memory engine 覆盖大 payload 被硬配额拒绝；filter bitmap/payload index 计入 dense 估算。

### 阶段 3：引擎总预算与构建准入（D1、D2、D3、D4、D5、D8–D10）

新增模块与改动：

- 新增 `src/engine/memory.rs`
  - `pub(crate) struct MemoryAccount`：保存 `budget: Option<u64>`、`committed: AtomicU64`、`reserved: AtomicU64`、每集合账本（短锁 `Mutex<HashMap<String, u64>>`）。提供 `register/reconcile/unregister`、`try_reserve_write(collection, delta)`、`try_reserve_build(collection, extra)`、`used()/reserved()/over_budget()`；用 `compare_exchange` 循环保证原子上限检查，不在持锁时调用 store 锁。
  - `pub(crate) struct MemoryGuard`：Drop 时释放预留；成功提交后 `commit_reconcile` 把预留转为已提交。
- `src/engine/core.rs`
  - 打开引擎时创建 `Arc<MemoryAccount>`；打开所有集合后按 `quota_used_bytes()` 注册初始账本；创建/删除集合、快照恢复后 register/unregister。
  - 通过内部 `bind_memory_account(Arc<MemoryAccount>)` 注入已有句柄，不改变公开构造签名。
- `src/storage.rs`、`src/named_store.rs`、`src/kind_store.rs`
  - 持有 `Option<Arc<MemoryAccount>>` 与 `bind_memory_account`；写入准入（dense `validate_admission_locked` / `store_write.rs`、named `validate_records`、kind `validate_records`）在原有配额检查之后、写 WAL 之前预留 delta；提交/回滚路径 reconcile 或释放 guard。
  - dense/named/kind 的 checkpoint 与 compaction 发布完成后 reconcile 当前 `quota_used_bytes()`（允许回收后释放预算）。
- 构建准入（D8–D10）：
  - 抽取内部 helper（建议放 `src/storage/build_budget.rs` 或 `src/storage/store_maintenance/index.rs` 可共享函数）：
    `fn begin_build(store_used: u64, storage: &StorageConfig, account: Option<&Arc<MemoryAccount>>, collection: &str, extra: u64) -> Option<(BuildBudgetGuard)>`
    - 检查每集合 `build_memory_budget_bytes`：`store_used + extra <= budget`；
    - 检查引擎 `MemoryAccount::try_reserve_build(collection, extra)`；
    - 任一失败返回 `None` 并 log 原因（`"per-collection build budget"` 或 `"engine memory budget"`）。
  - dense `build_index`、`build_quantization`：在拿到 `compact_mutex`/`build_mutex` 之后重新检查（消除现有 TOCTOU）；失败 `Ok(false)`。
  - dense `compaction`：`stage_data` 完成后如需重建图/量化，先 `begin_build`，失败按现有 `StagedIndex { ivf: vec![], hnsw: vec![] }` 返回；数据文件照常发布。
  - named `rebuild_ann`、`SpaceAnn::rebuild_from_access` 调用点、`SpaceQuant` 重建：传入 `BuildAdmission` 参数或返回值，超预算跳过该空间构建并保留 `needs_rebuild` 标记，不中断其他空间；compaction 迁移路径同理。
  - 手动/自动构建统一走 helper；手动不会绕过引擎硬预算与每集合硬预算。
- `src/types/info.rs`、`src/metrics/openmetrics.rs`、`src/engine/maintenance.rs`
  - `ProcessMetrics` 增加 D27 的四个字段并填充；OpenMetrics 增加 gauge/flag；`serde(default)` 保证旧消费者可解析。

测试：两个集合共享引擎预算，第一个占满后第二个写入返回 `InsufficientSpace`；删除/compaction 回收后恢复；打开超预算集合成功但写入被拒且状态标记；并发写入只放行不超预算的组合；构建预留失败跳过且不影响 exact scan；建图过程持有预留直至结束；回滚释放预留。

### 阶段 4：构建期临时内存修复（D11–D14）

改动文件：

- `src/index.rs`（IVF 构建/漂移采样）
  - 抽出 `sample_budget_bytes(storage, dim)` 与 `effective_ivf_sample_limit(config, dim, metric, budget)`，用于 `IvfIndex::build` 与 `sample_plan` 相关路径。
  - 采样点数量按 D12 计算，确保解码 `Vec<Vec<f32>>` 字节受控；余弦/内积因子 2。
- `src/index/kmeans.rs`
  - 按 D14 修改 `use_elkan` 判断；新增溢出测试（构造大样本/大 k 仅测试估算函数，不实际分配）。
  - 保留 Elkan/Lloyd 算法本身；注释更新为字节口径。
- `src/storage/quant/rebuild.rs`、`src/storage/space_quant.rs`
  - 标量/PQ 采样按 D13 换算为字节预算；在采样与 codebook 分配前申请构建增量预留；codebook 大小计入 `build_extra`。
  - `PQ_TRAIN_SAMPLE` 作为上限保留，再被字节预算钳制。
- `src/types/config/storage.rs` 或新的 `src/storage/build_budget.rs`
  - 定义 `BUILD_SAMPLE_BUDGET_BYTES` 与计算 helper，避免三处漂移。

测试：设置极小 `build_memory_budget_bytes` 时构建直接跳过；高维 IVF/量化在默认预算下实际采样条数受字节上限；Elkan 判定边界值测试；固定样本下切换 Elkan/Lloyd 的既有确定性/召回测试更新并通过；构建失败后派生文件不发布、exact scan 可用。

### 阶段 5：查询上限与分配修复（D15–D18）

改动文件：

- `src/storage/search.rs`、`src/storage/store_read.rs`、`src/storage/search/ann.rs`、`src/named_store/search.rs`、`src/named_store/read.rs`、`src/kind_store/read.rs`、`src/kind_store/score.rs`
  - 搜索/滚动入口先调用 `storage.validate_query_window(offset, effective_limit)`；超限返回 `InvalidConfig`。
  - HNSW dense/named 有效 `ef` 统一经 `storage.cap_ef_search(effective)` 钳制；`search_stats`/`explain` 显示实际使用的 ef？至少执行路径使用钳制值。
- `src/storage/search/exact.rs`、`src/storage/search/finish.rs`、`src/storage/search/quantized.rs`
  - `BinaryHeap::with_capacity` 改为 `with_capacity(k.min(segment_live_upper_bound))` / `min(k, candidates.len())`；`k` 仍为 `offset + effective_limit` 保证分页语义。
  - ANN candidate 预分配 `Vec::with_capacity` 改为与实际候选上限取小（由 live/slot 上界决定）。
- `src/named_store/search.rs`
  - 精确扫描的 `scored` 收集改为流式 top-k（k 为 `offset+effective_limit`），过滤后只保留前 k 再组装结果。
- `src/memory_engine/points.rs`
  - 按 D18 改为流式 top-k heap，结果页才克隆 payload/vector；`scroll` 不构造超过需要的中间 Vec（当前按 id 排序仍受集合大小影响，可保留但避免额外全量克隆，文档标注）。

测试：`max_query_limit` 对 `KNN`、`Range`、`offset`、`scroll` 生效；边界值等于上限通过；`max_query_ef_search` 钳制后 `search_stats` 路径正常；大 `limit` 在小集合上不再预分配超大 heap（用估算/分配钩子或代码审查 + 小集合回归）；结果与未设上限一致。

### 阶段 6：payload 上限与文档收尾（D23、D24、D25–D28）

改动文件：

- `src/storage/store_payload.rs`、`src/storage/payload_store.rs`
  - `validate_json_bytes` 增加 `max_payload_bytes` 上限（dense 取 page 与配置较小值）。
- `src/named_store/write.rs`、`src/kind_store/write.rs`
  - `validate_payload` 接收 `&StorageConfig`，检查序列化 JSON 字节 <= `max_payload_bytes`（若设置）；错误为 `InvalidConfig`。
- `docs/configuration.md`
  - 更新内存放置（Pinned 为兼容别名、默认 Cold/demand-paged）、配额与准入（软配额真实降级范围）、引擎调优新增字段及校验、构建预算新语义、查询上限、payload 上限。
- `AGENTS.md`
  - 更新准入/维护/指标规则：引擎总预算、构建预留、软配额跳过自动 bulk、新增 StorageConfig 字段、`Memory` 语义、查询上限与错误类型。
- `cli/README.md` / `cli/tests/`
  - 确认 `--storage` 文档包含新增字段；补一条 CLI 测试用 `--storage` JSON 设置 `max_query_limit`/`memory_budget_bytes` 并可查询状态；若命令无变化则只改文档。
- `docs/binding-matrix.md` 及六绑定中解析 `ProcessMetrics`/`MetricsSnapshot` JSON 的类型
  - 仅补新增字段（serde default 兼容旧版本），不新增 C ABI 符号；若绑定是透传 JSON 则仅更新矩阵说明。

## 验证与提交顺序

每个阶段独立提交，提交前后运行：

1. `cargo test -p simvec --lib`（配置、配额、构建预算、查询上限单元测试）
2. `cargo test -p simvec --tests`（集成测试，含 named/kind/memory engine、compaction、维护调度）
3. `cargo test -p simvec-cli`；涉及 CLI 解析后运行 `sh scripts/build-cli.sh`
4. `cargo build --features c_api` 确认头文件无变化；若后续改动触及 C ABI 形状再运行对应绑定测试
5. 如改动 fault/recovery 路径，补跑 `SIMVEC_FAULT=<point> cargo test`

提交顺序固定为：配置与校验 → 配额口径/软降级 → 引擎总预算/构建准入 → 构建采样与 Elkan 修复 → 查询上限与分配修复 → payload 上限与文档/绑定收尾。前一阶段测试通过后再进入下一阶段，避免多组行为变更互相掩盖回归。

## 风险与回滚

- 引擎预算与预留涉及写路径、compaction 发布与并发，必须保持“先检查后写 WAL”，预留 guard 在任何错误分支都释放；用并发测试覆盖。
- 配额估算增加 aux 项会使既有集合的 `quota_used_bytes` 上升，可能触发原本未触发的软/硬配额；这是预期修正，但需在文档中写明升级影响，用户可调高配额或保持 `None`（默认不受影响）。
- `soft_bytes` 从只告警变为跳过自动构建，但自动压缩保留以回收死槽；派生图在压缩后仍可能因为软超限而不再重建，需要手动构建或在回收后由维护恢复，状态中显示 Yellow + `quota_soft_degraded` 计数。
- Elkan 阈值修正可能改变特定样本下 k-means 使用的算法分支，派生索引质量/构建耗时可能变化但不影响正确性；派生文件可重建，无需数据迁移。
- 所有新增配置默认关闭时行为与当前一致；如需回滚某阶段，因无持久化格式变化，可直接回退代码，已写配置 JSON 中的新字段会被旧版本忽略（或按旧版本未知字段策略处理，需在测试中验证）。

## 实施完成标准

- 四类新 `StorageConfig` 字段有校验、文档、CLI/JSON 测试。
- `soft_bytes` 有真实自动降级与指标；`build_memory_budget_bytes` 覆盖 dense/named/kind 构建路径且按增量判断。
- `memory_budget_bytes` 跨集合聚合生效，打开超预算不失败、增长被拒、回收后恢复。
- IVF/量化/Elkan 的采样与临时分配受字节预算约束，Elkan 阈值单位为字节。
- 查询窗口与 ef 上限生效，所有 store 的精确/ANN 分配不再按 `limit * segments` 无界预分配。
- memory engine 覆盖 payload 计入配额，搜索改为流式 top-k。
- 配额公式跨 dense/named/kind/memory engine 一致并通过测试；`Memory` 放置语义与文档一致。
- 文档、AGENTS、配置索引、绑定矩阵同步完成。
