# 内存上限治理加固：最终决策与实施计划

> 基线：`9948a9d`（`update mem limit 1`）及其 `docs/plan/memory-limits.md`（D1–D28）。
> 依据：对现行实现的源码审查与 588 项库单元测试结果，见工作区分析报告 `simvec-memory-limits-analysis.md`。
> 本文列出所有决策点的**最终决策**，不保留待选项；实施按阶段顺序推进，每阶段自带测试与文档同步。

## 1. 范围与不变量

本轮只修补现有内存上限治理的口径、策略、兼容性与覆盖缺口，不改变磁盘格式、file version、错误类型集合与公开分数契约。

保持不变的不变量：

- 引擎级五项 `StorageConfig` 上限仍为 `Option<u64>` / `Option<usize>`，默认 `None`，设置值必须 `>= 1`。
- 统一准入口径仍是各 store 的 `quota_used_bytes()`；不以进程 RSS 做硬判定。
- 增长型写入在写 WAL 前拒绝；构建超限只软跳过派生索引并保持 exact scan，不发布半成品图。
- 不新增 `VectorSearchError` 变体；不新增 C ABI 符号；文件版本仍为 1。
- 公开分数契约（高 better）、`SearchQuery::score_threshold()` / `effective_limit()`、`reject_exact_query_controls()` 边界不变。

与基线方案的关系：本文修订 `docs/plan/memory-limits.md` 中的 D6/D7、D11、D19、D20、D25 的实施结果，其余决策（D1–D5、D8–D10、D12–D18、D21–D24、D26–D28）维持不变；差异处同时回写基线文档与 `AGENTS.md`。

---

## 2. 最终决策清单

### A. 构建预算与峰值估算

| # | 决策点 | 最终决策 |
|---|---|---|
| **H1** | 采样预算基准 | **改为按剩余预算计算，取消 1 MiB 硬下限。** `sample_budget_bytes(storage, store_used, account)`：取每集合剩余 `build_memory_budget_bytes - store_used` 与引擎剩余 `budget - account.total_locked()` 中**已设置项的最小值**（均无设置则不受限），再取 `min(64 MiB, available / 4)`；无剩余时为 `0`。采样预算表示**单次解码后的 f32 样本字节**，由构建守卫透传，保证"预留多少就只用多少"。 |
| **H2** | 极小采样预算行为 | **不允许 `.max(1)` 把 0 元预算抬成 1 条样本。** `BuildGuard` 携带 `sample_bytes`；训练型构建（IVF k-means、scalar/PQ 量化、named ANN 训练）在 `sample_bytes == 0` 时直接跳过并返回 `Ok(false)`/`Ok(())`。非训练型构建（Binary 量化、HNSW 图构建）的 `sample_bytes` 为 0 且不受影响。 |
| **H3** | 构建增量估算统一入口 | **新增 `BuildPlan { extra, sample_bytes }` 与按构建类型计算的构造函数，全部构建点共享**（`src/storage/build_budget.rs`）。`begin_build` 接收 `BuildPlan`，返回携带 `sample_bytes` 的 `BuildGuard`；取消各调用点手算 `extra` 的重复口径。 |
| **H4** | HNSW 构建增量公式 | `extra = live * per_node(m) + rayon_threads * max(ef_construct, 2*m) * 16`，其中 `per_node(m) = 64 + (2m+1)*4`，`rayon_threads = rayon::current_num_threads()`。不再把 `next_slot * per_node` 与采样字节重复相加（旧实现既在 `quota_used_bytes` 中计入图，又重复加了一次全 slot 图，且未计并行临时缓冲）。 |
| **H5** | IVF 构建增量公式 | `spherical_factor = Cosine/Dot ? 2 : 1`；`lists = config.effective_lists(live)`；`segments = ceil(boundary / segment_slots)`；`extra = sample_bytes * spherical_factor + segments * (lists * dim * 4 + lists * 32)`。显式纳入质心与倒排桶元数据；`rebuild_segment_ivf` 与 compaction 的 `stage_indexes` 均使用 `guard.sample_bytes`。 |
| **H6** | 量化构建增量公式 | Scalar/Binary：`extra = sample_bytes`；Product：`extra = sample_bytes + 256 * dim * 4`（codebook）。`QuantStore::rebuild` 的 scalar `max_values` 与 PQ `max_train` 统一由 `sample_budget_bytes` 换算，保留 `SCALAR_SAMPLE_VALUES`/`PQ_TRAIN_SAMPLE` 作为上限。 |
| **H7** | named ANN 构建增量公式 | 按每个 dense 空间求和：`Σ over spaces (live_in_space * per_node(space.hnsw.m) + rayon_threads * max(space.hnsw.ef_construct, 2*m) * 16)`，再加该空间量化训练的 `sample_bytes` 与 PQ codebook；不再使用 `live_count * 128 + sample` 的粗估。 |
| **H8** | 引擎账本提交合并 | `MemoryReservation::commit` 对集合账本采用 `max(old, bytes)` 合并，避免同一集合并发写入时旧快照结果把账本压低；`MemoryAccount::reconcile` 保持覆盖式更新（用于 checkpoint/compaction/删除后的空间回收）。`MemoryAccount` 继续使用短临界区 `Mutex<AccountState>`（不改为 CAS），并新增 `headroom() -> Option<u64>` 供 H1 与预热门控使用。 |

### B. 软降级与兼容性

| # | 决策点 | 最终决策 |
|---|---|---|
| **H9** | 软超限时的自动维护 | **仅跳过自动 `Build`（及 named 的自动 ANN 重建），放行自动 `Compact`。** 删除 `scheduler.rs` 中 `MaintenanceJob::Compact` 分支的软超限拦截；`quota_soft_degraded` 只统计因软超限跳过的 Build。理由：compaction 是回收死槽、使 `quota_used_bytes` 回落到 `soft_bytes` 以下的主要手段，继续禁止会永久退化；compaction 的派生图重建仍受构建预算门控，不会额外突破上限。手动入口语义不变。 |
| **H10** | `Memory::Pinned` 兼容 | **恢复 `Pinned` 作为 `Cached` 的序列化兼容别名。** 枚举新增 `#[serde(alias = "Pinned", alias = "pinned")] Pinned`，`populate_on_open()` 对 `Cached | Pinned` 返回 `true`；恢复 `validate_dense_vector_memory()` 及 `src/types/config.rs` 中的调用，dense 向量空间（含命名集合中的 dense 空间）仍拒绝 `Pinned`，稀疏空间等非 dense 组件接受并按 `Cached` 预热。文档明确不再承诺 `mlock`；清理 `src/types/config/vectors.rs` 中残留的 pinned 注释并同步基线方案 D19。 |

### C. 预热门控与查询上限语义

| # | 决策点 | 最终决策 |
|---|---|---|
| **H11** | 预热门控统一 | dense/named/kind 三条打开路径统一门控：`quota_soft_exceeded()` 为真，或 `memory_budget_bytes` 已设置且**引擎账本总占用（或独立打开时的本集合估算）超过预算**，则跳过预热并记日志。dense/named/kind 各自提供 `prefetch_if_cached(&self, account: Option<&MemoryAccount>)` 与 `open_with_warm(dir, storage, warm_on_open)`；引擎打开时传 `warm_on_open = false`，在 `assemble()` 建立并注册账本后按 `Some(&account)` 统一预热一次；独立 `open`/`open_with_storage` 传 `true`，在打开末尾按 `None` 调用（按本集合预算门控）。named/kind 打开函数内的预热块移入各自方法，且预热发生在 WAL 回放与载荷索引重建之后。 |
| **H12** | `max_query_ef_search` 与量化 oversampling | **安全上限优先：保持对 oversampling 后的最终 ef 与重试倍增后的 ef 再次钳制，不放宽。** 在 `docs/configuration.md` 明确写出该上限覆盖 oversampling 与 ef 倍增重试，可能降低量化检索召回，建议按 `基础 ef × oversample` 量级配置；补单元测试固定该行为。memory engine 与 wasm 无 `StorageConfig`，不受该上限约束，文档同步注明。 |

### D. 暴露范围与测试覆盖

| # | 决策点 | 最终决策 |
|---|---|---|
| **H13** | C ABI / 六绑定 / wasm | **本轮不扩展引擎打开接口**（延续基线 D25）。`docs/binding-matrix.md` 与 `docs/configuration.md` 明确说明：经 C ABI、Python/JS/Go/Java/R 与 wasm 打开引擎时五项 `StorageConfig` 上限均为默认 `None`；需要上限须使用 Rust API 或 CLI `--storage` / `--storage-file`。`ProcessMetrics` 的四个新字段随 JSON 透传，不新增 C ABI 符号。 |
| **H14** | 测试补齐 | 新增集成测试 `tests/memory_limits_test.rs`，覆盖：跨集合引擎预算与回收恢复、打开超预算、并发写不突破预算、软超限下自动 Compact 放行且 Build 跳过、构建预算拒绝与 exact scan 回退、`max_query_limit` / `max_query_ef_search` / `max_payload_bytes`、`Memory::Pinned` 兼容与 dense 拒绝、named 预热门控。新增 CLI 测试用 `--storage` JSON 设置上限并验证。 |

---

## 3. 分阶段实施

### 阶段 1：构建预算与采样口径（H1–H8）

1. `src/engine/memory.rs`：`commit` 改 `max` 合并；新增 `headroom()` 与 `total_locked()` 的公开 `pub(crate)` 包装，补并发写与 headroom 单元测试。
2. `src/storage/build_budget.rs`：
   - `sample_budget_bytes(storage, store_used, account)` 按剩余预算计算，去掉 1 MiB 下限；
   - 新增 `BuildPlan` 与 `hnsw_plan` / `ivf_plan` / `quant_plan` / `named_hnsw_plan`；
   - `begin_build` 接收 `BuildPlan`，返回带 `sample_bytes` 的 `BuildGuard`；内部先扣减剩余预算再准入。
3. 调用点改造：
   - `src/storage/store_maintenance/quota.rs`：`begin_build` 接收 `BuildPlan`；
   - `src/storage/index_lifecycle/hnsw.rs`、`ivf.rs`：改用 `BuildPlan` 与 `guard.sample_bytes`；
   - `src/storage/store_maintenance/index.rs`、`src/storage/compaction.rs`：量化与 compaction 的派生索引重建改用同一 plan；
   - `src/named_store/lifecycle/status.rs`：`rebuild_ann` 按每空间公式计算 plan 并透传 `guard.sample_bytes`；
   - `src/index.rs`、`src/storage/quant/rebuild.rs`、`src/storage/space_quant.rs`：`sample_budget_bytes == 0` 时跳过训练型构建，移除强制 `.max(1)` 采样。
4. 单元测试覆盖：极小预算下训练型构建跳过、采样字节不超过预留、IVF centroids/HNSW 并行缓冲纳入 `extra`、`commit` 并发合并。

### 阶段 2：软降级与兼容别名（H9、H10）

1. `src/engine/maintenance/scheduler.rs`：Compact 分支移除软超限拦截，保留 Build 分支的跳过与指标计数。
2. `src/types/config/memory.rs`：恢复 `Pinned` 变体及 `#[serde(alias = "Pinned", alias = "pinned")]`、`validate_dense_vector_memory()`；`src/types/config.rs` 恢复 dense 校验调用。
3. 清理 `src/types/config/vectors.rs` 残留注释；更新 `src/types/tests/config.rs` 增加 `Pinned` 反序列化与 dense 拒绝测试。

### 阶段 3：预热门控与查询上限语义（H11、H12）

1. `src/storage.rs`、`src/storage/store_open.rs`：dense `prefetch_if_cached` 改为接受 `Option<&MemoryAccount>` 并加 `warmed` 标志。
2. `src/named_store/lifecycle/open.rs`、`src/named_store.rs`、`src/kind_store/lifecycle/open.rs`、`src/kind_store.rs`：预热逻辑抽成 `prefetch_if_cached`，加入软配额/引擎预算门控与 `warmed` 标志。
3. `src/engine/core.rs`：`assemble()` 注册账本后统一调用各 handle 的 `prefetch_if_cached(Some(&account))`。
4. `src/types/config/storage.rs`、`src/types/tests/config.rs`：补充 `cap_ef_search` 与 oversample 钳制的语义注释与测试。

### 阶段 4：测试与文档同步（H13、H14）

1. `tests/memory_limits_test.rs`、`cli/tests/` 新增用例。
2. 同步 `AGENTS.md`（软降级策略、`Pinned` 兼容、预热与 ef 语义）、`docs/plan/memory-limits.md`（修订 D6/D7/D11/D19/D20/D25）、`docs/configuration.md`、`docs/binding-matrix.md`、`cli/README.md`（如需）。

---

## 4. 验证计划

按阶段依次执行，前一阶段通过后再进入下一阶段：

1. `cargo test -p simvec --lib`
2. `cargo test -p simvec --tests`
3. `cargo test -p simvec-cli`
4. `cargo build --features c_api`（确认 C ABI 与头文件无形状变化）
5. 全部完成后基于 `git diff` 生成 patch 文件。

## 5. 风险与回滚

- 构建 `extra` 修正后估算上升，原本恰好贴近 `build_memory_budget_bytes` 的集合可能跳过构建；这是预期的保守修正，可通过提高预算或保持 `None` 规避。
- 放行自动 Compact 会增加软超限集合的后台 I/O，但避免永久退化，且 compaction 受既有构建预算与执行锁约束。
- 无持久化格式变化；若需回滚，直接回退代码即可，配置文件中的新字段保持兼容。
