# Named ANN 的 typed 解码优化与后续演进路线：完整设计方案（决策已定稿）

> 目标：兑现上一版 `ann-authoritative-vectors-design.md §7` 记录的 typed dtype 解码分配边界，
> 并针对用户追问的四项（D13 Multi 量化、D15 读不中断快照、delete 节点数、typed 解码）
> 给出对照 `qdrant@1.20.2` 的最终决策。**本轮实现 typed 解码，其余三项列为后续任务。**
>
> 事实源为代码；本文每一项决策都落到具体函数与验证。

## 0. qdrant@1.20.2 调研结论（代码证据）

| 主题 | qdrant 做法 | 代码证据 | 对 simvec 的结论 |
|---|---|---|---|
| delete 节点数 | 普通删除只打 tombstone（`deleted_vector_bitslice`），`total_vector_count` 含软删、`available_vector_count` 扣除；图拓扑原样保留，查询用 `NotDeletedChecker` 过滤。节点真正消失只在 optimizer：`GraphLayersHealer` 带 `old_to_new` 映射穿过"已删子图"找边界捷径重连，`save_into_builder` 过滤删除节点并重编号 | `vector_storage_base.rs:92-105,133-164`；`graph_layers_healer.rs:67-69,90-194,263-283`；`healing_builder.rs:84-101`（healer 仅在优化构建路径调用） | **simvec 与 qdrant 思路一致**：`delete_point` 就地 heal 邻接但 node_count 不变，查询侧 tombstone 过滤，compaction 全量重建。差异是 qdrant 用 `old_to_new` 增量迁移图、simvec 用全量 rebuild——性能取舍而非语义差异。**不需要改造** |
| D15 读不中断 | append-only 段（sealed 不可变）+ 组件级 `Arc<AtomicRefCell<…>>` 快照读（`with_view` pin 一致视图）+ `held_deletes` 版本 gate + optimizer 收尾一次性 `swap_new` 原子切换 | `as_view.rs:7-28`；`segment/mod.rs:81-84,108-112`；`held.rs:36-73`；`optimize.rs:459`；`local_shard/mod.rs:120,124` | simvec 的"短 gate + staging→publish→poison→switch→WAL-truncate"是保守收敛。改造需把 `Inner` 七状态 Arc 化，成本高。**列为后续任务** |
| D13 Multi 量化 | 已实现两套：通用 Scalar/PQ/Binary 复用 + TurboQuant 专用（Turbo4/8/16）。变长对齐用 `MultivectorOffset{start,count}` 偏移表 + 子向量逐个定长量化，量化域 MaxSim = max-then-sum，查询侧非对称预计算 | `quantized_multivector_storage/mod.rs:39,78,309-323`；`multi_turbo_query_scorer.rs:12,56`；`types.rs:2129,2166`；`named_vectors.rs:18` | simvec"无现成数据支撑"前提已失效，但引入量化是新磁盘格式，须走 ADR + versioning。**列为后续任务** |
| typed 解码 | `CowVector` 公共 API 一律 f32，转换只在 API 边界；metric 层泛型化直接对原始 f16/byte 切片打分（f16c SIMD），query 仅构造 scorer 时转一次；图内联存储直接对原始字节打分 | `named_vectors.rs:49-54,224-232`；`primitive.rs:14-40,76-91`；`metric_query_scorer.rs:17-87`；`graph_inline_dense_vector_storage.rs:80-84,151-171`；`generic_consts.rs:1-16` | simvec 的 typed 每次访问 `collect()` 分配。**本轮实现零分配就地打分**（见 §2） |

**总结论**：qdrant 的 typed 零分配依赖专用 typed metric 内核（f16c）+ 图内联存储，属较大改造。
simvec 保持 `naive` 为单一正确性基线（`AGENTS.md:21`）、distance 内核只接受 `&[f32]`，因此**不复制**
qdrant 的 typed SIMD 内核路线，而采用"就地解码到复用 scratch + 同一栈帧内打分"的等价零分配方案。

## 1. 决策点最终决策（ADR）

| 编号 | 决策点 | 最终决策 | 理由 |
|---|---|---|---|
| T1 | typed 解码零分配原语 | **新增 `decode_typed_into(dtype, dim, bytes, params, out: &mut Vec<f32>)`**：`out.clear()` 后逐元素写入，容量复用；`decode_typed` 改为包装它（单一事实源） | 消除每次 `collect()` 的堆分配；保持 naive 基线不变，无需新 SIMD 内核 |
| T2 | exact 打分路径 | `view_for_score` 改用 `decode_typed_into` 写入 scratch，去掉中间的 `decode_vector_typed` 分配 | 让 named/kind 的 exact 全扫描真正复用 scratch（`named_store/read.rs`、`kind_store/read.rs`、`lifecycle.rs` 三处调用点受益） |
| T3 | ANN probe 热路径 | **`VectorAccess` 新增 object-safe 方法 `distance_to(slot, query, metric) -> Option<f32>`**：默认实现走 `get()`（dense 零拷贝）；`NamedVectorAccess` 覆写为 typed 就地解码打分；`cand_dist` 改走它 | 把"解码 + 消费"放进同一 trait 调用，解码切片用调用方 scratch 且不逃逸，零分配；dense 行为逐字节不变 |
| T4 | scratch 存放位置 | `NamedVectorAccess::distance_to` 内用 `thread_local!` 的 `RefCell<Vec<f32>>`（定义在使用点，模块私有） | 既满足 trait 的 `Sync`（thread_local 每线程独立），又让借用不逃出 guard 生命周期 |
| T5 | build / heal 路径 | **本轮不改造**：仍走 `get()`（typed 返回 `Cow::Owned`，每次分配） | 这两条是低频路径（checkpoint 重建、删除修复），且 typed+ANN 是小众组合；改造需重写向量间距离循环，风险/收益不匹配。列为后续任务 |
| T6 | delete 节点数 | **不改造**，维持现有 heal + tombstone + compaction 全量重建 | 与 qdrant 语义一致（见 §0）；"增量 `old_to_new` 图迁移"列为后续任务 |
| T7 | D13 Multi 量化 | **后续任务**（本轮不做） | 新磁盘格式 + ADR + versioning；qdrant 已证明可行，但需独立排期与 benchmark |
| T8 | D15 读不中断快照 | **后续任务**（本轮不做） | `Inner` 七状态大规模 Arc 化，须独立 ADR |

## 2. typed 解码优化设计（T1–T4）

### 2.1 根因

`NamedVectorAccess::get()`（`src/named_store/vector_access.rs`）对 typed dtype 调用
`decode_vector_typed(bytes, params)` → `decode_typed(...)` → `.collect::<Vec<f32>>()`，
每次访问分配一个新 `Vec`。ANN 探测每个候选节点都要调用一次 `access.get()`，
typed+ANN 查询因此产生 O(visited × dim) 次堆分配。

`view_for_score`（`src/storage/point_blobs.rs:311`）虽接收 scratch，但内部先
`decode_vector_typed` 生成 owned `VectorData`，再 `*scratch = values` 移动赋值——
`decode_vector_typed` 的分配已经发生，scratch 只省了第二次拷贝，并非真正零分配。

### 2.2 零分配原语（T1）

```rust
// src/distance/dtype.rs（新）
pub fn decode_typed_into(
    dtype: VectorDataType,
    dim: usize,
    bytes: &[u8],
    params: QuantParams,
    out: &mut Vec<f32>,
) -> Result<()>;

// decode_typed 改为包装（单一事实源，naive 基线不变）
pub fn decode_typed(dtype, dim, bytes, params) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(dim);
    decode_typed_into(dtype, dim, bytes, params, &mut out)?;
    Ok(out)
}
```

各 dtype 分支（F32/F16/Uint8/Binary）先做与现有一致的长度校验，再 `out.clear()` 并逐元素写入。
Turbo 仍返回 `InvalidConfig`（不变）。`decode_typed` 的对外行为（含错误类型）完全不变，
`distance_typed` 与所有 naive 一致性测试继续通过。

### 2.3 ANN probe 零分配（T3/T4）

```rust
// src/index/vector_access.rs
pub(crate) trait VectorAccess: Sync {
    fn get(&self, global_slot: u64) -> Option<Cow<'_, [f32]>>;

    /// Internal distance (lower = nearer) from `query` to stored `global_slot`.
    /// Default materializes via `get` (zero-copy for dense mmap). Typed sources
    /// override to decode into a reused scratch within this call.
    fn distance_to(&self, global_slot: u64, query: &[f32], metric: DistanceMetric) -> Option<f32> {
        let v = self.get(global_slot)?;
        Some(crate::distance::distance(metric, query, &v))
    }
}
```

`cand_dist`（`src/index/hnsw/search.rs:17`）：

```rust
let v = access.get(global as u64)?;
Some(self.distance(query, &v))
// →
access.distance_to(global as u64, query, self.metric)
```

量化分支（`qctx`）保持原样——named 无 quant，dense 量化路径不触碰 access。

`NamedVectorAccess::distance_to`（覆写）：F32 用 `decode_vector` 零拷贝借用；typed 用
`thread_local! { static SCORE_SCRATCH: RefCell<Vec<f32>> }`，在 `with` 闭包内
`decode_typed_into` 后立刻 `distance(metric, query, &scratch)`。解码切片只在 guard 存活期间使用，
不逃逸——这是选择 `distance_to`（而非让 `get()` 借 scratch）的核心原因：`Cow<'_, [f32]>`
的借用会逃出 `RefCell` guard 生命周期，无法编译。

### 2.4 正确性论证

- **score 契约**：`distance_to` 内部仍调用 `crate::distance::distance(metric, query, &decoded)`，
  与 `HnswIndex::distance` 逐字节等价；typed 解码值来自同一 `decode_typed_into`，与 naive 基线同源。
- **dense 零回归**：`MmapVectorAccess` 用默认实现，`get()` 返回 `Cow::Borrowed`，
  与改造前的 `self.distance(query, &v)` 行为一致。
- **生命周期安全**：scratch 借用只在 `thread_local.with` 闭包内使用，返回值是 `f32`（Copy），无借用外泄。

## 3. 实施切片

| 切片 | 内容 | 独立验证 |
|---|---|---|
| I1 | `decode_typed_into` + `decode_typed` 包装 + dtype 单测 | dtype 模块测试全绿，naive 对齐 |
| I2 | `view_for_score` 改用 `decode_typed_into` | named/kind exact 测试全绿 |
| I3 | `VectorAccess::distance_to` + `NamedVectorAccess` 覆写 + `cand_dist` 改造 | HNSW 测试 + named ANN 测试全绿 |
| I4 | 文档 + 全量验证 | lib/集成/fault/c_api/CLI 全绿 |

## 4. 后续任务（本轮不实现，明确边界）

| 任务 | 触发条件 / 价值 | 所需前置 | 优先级 |
|---|---|---|---|
| **F1 · build/heal typed 零分配** ☑ | 触发条件已满足，已落地（`db7ab5d` + `70b1db7`）：`VectorAccess::{has_vector, distance_between}` + 双 scratch（`PAIR_A`/`PAIR_B`）重写 `build.rs`/`heal.rs` 的向量间距离；候选侧不再 `get()`，每节点解码次数实测 ≤ 1 | 本轮 T1/T3 的 scratch 机制 | 中 → 已交付 |
| **F2 · delete 增量图迁移** ☑ | 已落地（`f8d4ecb`）：`src/index/hnsw/remap.rs` 沿 `old_to_new` 迁移拓扑（丢边 + 地面层二跳重选），借鉴 qdrant `old_to_new` / `save_into_builder` 的思路；`GRAPH_BUILDS == 0` 证明未重建 | 需新增图拓扑的 slot 重映射逻辑 | 中 → 已交付 |
| **D13 · Multi 量化** | 有 Multi 规模/召回/cost benchmark 证据后；用 `MultivectorOffset{start,count}` + 子向量定长码 + 量化域 MaxSim，须新磁盘格式 ADR + versioning | 格式版本评审 + benchmark | 低 |
| **D15 · 读不中断快照** ☑ | 已按保守方案落地（`313d374`，`ann-authoritative-vectors-design.md` A14）：plan/stage/publish 三段，stage 只持 `gate`、读继续由旧代服务；**未**做 `Inner` 七状态 Arc 化（ADR 仍可另议） | 大规模重构 ADR（本次未需要） | 低 → 已交付 |

> 四项均为"能力补齐/性能优化"而非正确性缺陷。F1 / F2 / D15 已随 F–H 轮交付（见 `docs/plan/named-multi-sparse-fgh-execution.md`）；D13 仍待 benchmark 门槛证据与格式 ADR。

## 5. 验证矩阵

- `cargo test --offline -p simvec` 全绿：469 lib 单测（新增 3 个）+ 全部集成目标（fault injection 矩阵等），0 failed。
- `cargo build --offline --features c_api` 通过；CLI release 构建 + 5+2+4 测试全绿；无编译警告。
- 新增测试：`decode_typed_into_matches_owned_and_reuses_scratch`（四种 dtype 与 `decode_typed` 逐位一致 +
  scratch 容量复用）、`decode_typed_into_no_cross_vector_contamination`（连续解码无残留）、
  `typed_f16_dense_space_builds_and_probes_ann`（F16 ANN 与 exact top hit 一致）。

## 6. 状态表

| 切片 | 状态 | 证据 |
|---|---|---|
| I1 decode_typed_into | ☑ 已完成并验证 | `distance/dtype.rs` 新增原语 + `decode_typed` 包装；`decode_typed_into_matches_owned_and_reuses_scratch` / `no_cross_vector_contamination` 2 测试 |
| I2 view_for_score 复用 | ☑ 已完成并验证 | `point_blobs.rs` 去掉中间 `decode_vector_typed` 分配，直写 scratch；named/kind exact + checkpoint 全绿 |
| I3 distance_to + cand_dist | ☑ 已完成并验证 | `vector_access.rs` 新增 object-safe `distance_to`；`NamedVectorAccess` 覆写（thread_local scratch）；`cand_dist` 改走它；`typed_f16_dense_space_builds_and_probes_ann` 端到端验证 ANN/exact top hit 一致 |
| I4 文档 + 全量验证 | ☑ 已完成并验证 | 本文 + 全量 lib/集成/fault/c_api/CLI 全绿 |
| 后续：F1 / F2 / D15 | ☑ 已完成并验证 | F1 `distance_between` + 双 scratch（`typed_build_decode_count_is_linear_in_nodes`、`typed_heal_decodes_once_per_peer`）；F2 `hnsw/remap.rs` + `SpaceAnn::remap_into`（`compaction_remaps_graph_instead_of_rebuilding`、`remapped_graph_keeps_recall_after_compaction`）；D15 plan/stage/publish（`reads_are_served_while_compaction_stages`、`compaction_publish_is_short`、`named_compaction_crash_test.rs`） |
| 后续：D13（Multi 量化） | ⏸ 后续任务 | 见 §4，需新格式 ADR + benchmark 证据 |

（图例：☐ 未开始 / ☑ 已完成并验证 / ⏸ 后续任务）
