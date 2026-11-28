# 04 · Multi 点级 ANN / 量化（C-3'）

> 证据基线：`simvec d02e64b` / `Qdrant 23065a0`。关联决策：D8（AnnContext 复用）、D12（是否做点级图）、D13（量化路线）。
> **本主题的核心结论：点级 ANN 是重投入路线，设成本门槛后才启动；先做 query norm 单例 + scalar 量化 rescore 这类高性价比改动。**

## 1. 现状（代码核查）

**simvec Multi 存储**：`src/storage/multi_arena.rs:1-15,28`：每 space 一个 arena，`vectors.bin` 存 f32 展平子向量，`offsets.bin` 每槽 16B `{off:u64,count:u32,capacity:u32}`；`:99-148` put 容量够则原地复用、否则尾部追加；`:168-180` sync 先 fsync vectors 再 offsets；`:188-203` multi_slice 零拷贝。kind 读 `kind_store/read.rs:204,228-233`、named 读 `named_store/read.rs:283-289,133-148`。

**MaxSim**：`src/kind_store/score.rs:222-247` `max_sim` 每 query 子向量遍历 stored chunks 取 max 求和；metric 分支在循环外解析为函数指针，但**每个 pair 调 `distance()`**；`naive.rs:41-57` Cosine 每 pair 重算双方范数。named 委托 `named_store/score.rs:19-36`。
- **现成钩子**：`score_view_with_norm(..., query_norm: Option<f32>)` 已存在（`score.rs:19-24`），但 Multi 分支忽略它（`:36`）；`read.rs:206-211`、`named_store/read.rs:295-300` 仅为 Sparse 全扫预计算 query norm。

**HNSW 抽象写死**：`hnsw.rs:318-319,369,512-514` metric 为 `DistanceMetric`，`distance()` 固定 `crate::distance::distance(metric,a,b)`；`build.rs:41-53` 用 `Vectors::read_slot` 单条定长向量；`select_neighbors`/`link_neighbor`/`search.rs:19-42 cand_dist` 全部走该抽象。`spaces_meta.rs:62-64` 明确 multi 校验为 Flat，无 Multi HNSW 段。

**量化现状**：`quant.rs:1-15,78-88` `quant.bin` 分段 mmap，每槽定长码（scalar/binary/PQ），无多向量概念；`spaces_meta.rs:65-67` per-space quantization 仅 dense 透传，未对 multi 生效。可复用 rescore：`storage/search/quantized.rs:31-63,137-156`、`ann.rs:147-185,221 rescore_exact`、`HnswQuantCtx`（`hnsw.rs:45-57`）。

**Qdrant 对照**：
- MaxSim `query_scorer/mod.rs:71-91` 手写内层 max 循环；`multi_metric_query_scorer.rs:38-58` `new()` 对每个 query 子向量调一次 `TMetric::preprocess`（即 query norm 单例，Cosine 归一化后 similarity 退化为 dot）；`:87-99` 批量取向量；`mod.rs:23-40,105-135` 批处理/预取判据；SIMD 在 `spaces/simple_avx/sse/neon.rs`。
- 点级图 `graph_layers_builder.rs:468-524,571-647` 通过 `FilteredScorer::score_internal(a,b)`（`point_scorer.rs:91-92,195-219`）取两点分数；multi scorer 为 `MultiMetricQueryScorer::score_internal`（`:101-108`）取整组子向量 MaxSim；节点是 `PointOffsetType`，非子向量级。
- 量化 `quantized_multivector_storage/mod.rs:300-381`（`score_vector/point/internal_max_similarity`）；rescore 统一 `vector_index_search_common.rs:26-44 oversample` + `:47-88 postprocess`，由 `hnsw/read_view/search.rs:56,138-147` 调用。

## 2. 现有实现合理性评估（【可推翻】）

| 现有假设 | 问题 | 是否推翻 |
| --- | --- | --- |
| Multi 强制 Flat、全表 MaxSim | 大库成本不可控；但点级 ANN 是重投入 | 【可推翻但设门槛】，见 §5 |
| Cosine 每 pair 重算范数 | 现成 `query_norm` 钩子未用，浪费 | 【可推翻】立刻修 |
| HNSW metric 写死 f32(dim) | 塞不进 MaxSim | 【可推翻】需新 scorer 抽象（高成本） |
| per-space quantization 对 multi 不生效 | 配置与实现不一致（文档漂移面） | 【可推翻】落地 scalar 或明确拒绝 |
| 双份向量（见 03 D8） | 增量图需要向量来源 | 与 03 协同删除 |

## 3. 候选路线与权衡

| 决策 | 选项 A | 选项 B | 推荐与理由 |
| --- | --- | --- | --- |
| 点级图（D12） | 做（Qdrant 路线） | 不做，仅局部优化 | **B 先做**；设门槛（见 §5）后再评估 A |
| query norm 层 | 给 `score_view` 加参数 | 新建 `MultiQueryScorer`（持预归一化 query + arena） | **B**：避免边权/搜索两条路径各算一遍；对齐 Qdrant preprocess |
| 图抽象 | 复用 HnswIndex metric | 新 builder/scorer（仿 FilteredScorer） | 若做点级图则必须 B；代价 build/search/heal/persist 四处改 |
| 量化（D13） | scalar 逐子向量 + 现有 rescore | MaxSim 专用量化码 | **A 先行**；B 新 offsets+code 布局，规模大 |

## 4. 细化设计（分两步）

### 4.1 第一步：高性价比局部优化（无条件先做）

**A. query norm 单例（对齐 Qdrant `TMetric::preprocess`）**
```text
新增 MultiQueryScorer {
    query: Vec<Vec<f32>>,        // 已预归一化（Cosine）的子向量
    metric: DistanceMetric,
    arena: MmapArena, blobs: &BlobRef,
}
impl MultiQueryScorer {
    fn new(query, metric, ctx) { 对每个 query 子向量归一化一次 }  // 对应 preprocess
    fn score(&self, point_slot) -> f32 { MaxSim(预归一化query, 取子向量) }  // 内层用 dot
}
- 两条打分路径（exact / ANN 候选重算）共用同一 scorer，norm 只算一次。
- 保持 higher-is-better（走 to_score），与 naive 1e-4 一致。
```
- 落点：`src/kind_store/score.rs`、`src/named_store/score.rs`；`score_view_with_norm` 的 Multi 分支接入 scorer。
- 验收：Cosine MaxSim 分数与旧实现一致（1e-4）；bench 自对比显示每查询少 O(nq×nd) 次范数计算。

**B. scalar 量化 rescore（复用现有框架）**
```text
- 逐子向量 scalar 量化（每子向量一个定长码），存入 per-space quant 文件。
- 搜索：量化码算 MaxSim 候选（oversample）→ 用 MultiQueryScorer 精确重排。
- 复用 storage/search/quantized.rs 的 oversample + ann.rs 的 rescore_exact。
- 约束：per-space quantization 若声明为 multi 不支持的类型 → 配置期拒绝，不静默降级。
```
- 验收：量化 rescore 后 TopK 与精确一致（1e-4）；`naive` 基线不回退。

### 4.2 第二步：点级 ANN（仅在成本门槛满足时启动）

**门槛（全部满足才启动，否则停在第一步）**：
1. 单 Multi 空间 live 点数 > 10 000；
2. 平均子向量数 ≥ 16（否则 MaxSim 退化为普通 dot，点级图无收益）；
3. scalar 量化已 ready 且 rescore 生效；
4. ADR 通过 D12。

**设计**：
```text
- 图节点 = 点级 slot（非子向量），边权 = 两点 MaxSim：
    复用 03 的 AnnContext + 04 的 MultiQueryScorer::score_internal(a,b)。
- builder/scorer：仿 Qdrant FilteredScorer 新抽象（build/search/heal/persist 注入 scorer），
  不再走 HnswIndex 的 f32(dim) metric。
- 成本控制：select_neighbors 两两 MaxSim 是 O(nq×nd) 随机读 →
  (a) 均值向量近似做初选，再对候选做精确 MaxSim；
  (b) 构建期采样限流（子向量数上界来自 max_vectors_per_point）；
  (c) 仅对热点 space 建图。
- 持久化：图文件只存邻接（同 03 D8），向量来自 MultiArena。
- 失败/损坏：该 space 回落 exact，其它 space 不受影响；不 poison。
```

### 4.3 不变量

- query norm 每查询一次；Cosine 内层退化为 dot，但对外分数仍 higher-is-better。
- 量化 rescore 用精确 scorer，1e-4 对齐 naive；量化不改变 score 契约。
- 点级图若做：图规模随点数而非子向量数；错误图只降级该 space。

## 5. 实施切片与决策门

| 切片 | 内容 | 门槛 | 验收 |
| --- | --- | --- | --- |
| 04-a（先做） | MultiQueryScorer + query norm 单例 | 无 | 分数一致，性能自对比 |
| 04-b（先做） | scalar 量化 + rescore | 无 | TopK 一致，naive 基线 |
| 04-c（门控） | 点级图 scorer 抽象 | §4.2 门槛 + ADR D12 | 召回对照、构建成本可接受 |

**依赖**：04-a 复用 03 的 AnnContext；04-c 依赖 03 的增量图框架。

## 6. 开放问题（ADR）

1. **是否值得做点级 ANN**？（本设计倾向：先不做，用门槛约束；若 benchmark 显示 MaxSim 全扫不是瓶颈则永久不做）
2. query norm 单例是否改变"外部向量字节不变"的契约？（建议：仅在内存归一化，磁盘存原字节，符合 `AGENTS.md:19`）
3. 量化码布局与 MultiArena 变长子向量如何对齐？（建议：按子向量 index 一一对应 code，需新 offsets 映射）
4. 预取批处理（`is_read_with_prefetch_efficient`）是否在本阶段实现？（建议：点级图阶段再做）
