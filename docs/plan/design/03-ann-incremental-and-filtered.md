# 03 · ANN 增量维护与图内过滤（R-1、F-3'、P-1）

> 证据基线：`simvec d02e64b` / `Qdrant 23065a0`。关联决策：D4（下推边界）、D8（双份向量）、D9（增量实现）、D10（位图 vs checker）、D11（ef 归属）。
> **本主题含唯一正确性缺陷 R-1**：文档声称 F-3 最小修复已落地，代码实际无扩宽/无回退。

## 1. 现状（代码核查）

**dense 范例（可对齐的实现）**：
- HNSW 核心 `src/index/hnsw.rs:210-269`（`Node{level,neighbors,reverse,version}`）、`:317-366`（`HnswIndex`）；`build.rs:129-251` insert、`:259-430` 多样性与反向边重选；`heal.rs:23-133` 借 reverse 找全部入边修复；`search.rs:113-259` search_layer 支持 `tombstones+filter_mask`（但只约束结果，不剪枝 frontier），version 双读重试。
- 持久化 `src/index/persist.rs:91-121,146-168`：仅存前向邻接，加载时重建 reverse（`hnsw.rs:462-484`）。
- 增量：`storage/index_lifecycle.rs:381-479` upsert 时尾段入 pending、覆盖段 inline insert；`:696-803` drain 只对首个未封段增量插入，封段整段 rebuild；`store_write.rs:485-519` 删除即 heal；`store_maintenance.rs:18,377-456` 每 256 墓碑 sweep，drift>0.25 整段重建；**checkpoint 不重建图**（`:64-69`）。
- 过滤：`storage/search.rs:96-106` plan_filter 位图→`filter_mask`；`storage/search/ann.rs:144-215` `ef=query.hnsw_ef().unwrap_or(index.default_ef())`，短结果 iterative ef×2。

**named SpaceAnn（问题所在）**：
- `storage/space_ann.rs:36-44` `ArcSwap<Option<HnswIndex>>` + 自带 `ann/vectors.bin`；`:49-54` `hnsw_config` 只认 HNSW，IVF 返回 None；`:119-154` rebuild 先写向量 fsync 再 build/save；`:156-174` probe **无 filter、无 tombstone**，ef 由调用方给定。
- `named_store/lifecycle.rs:375-438` 每次 checkpoint 全量扫 live 重编所有 dense 空间；`:491-494,632` 调用；`:1414-1469` 按 per-space index 建 map。
- 过滤缺陷：`named_store/read.rs:255-275` 固定 `ef=(limit*8).clamp(32,512)`、`k=4*limit` 单次探测；`:206-220` 过滤在候选产出后逐槽判定，**无扩宽、无 exact 回退**；`:181` `reject_exact_query_controls` 拒绝 search_mode/nprobe/quantization。
- 用户 ef：`types/query.rs:393-398,479-487` `hnsw_ef` 仅 KNN 可用，named 被 reject 挡住。

**Qdrant 对照**：
- 构建 `graph_layers_builder.rs:468-647`；删除不改图，由 `graph_layers.rs:533-562` 搜索时配删除位图，重建时按 `missing_ratio<=0.3` heal（`graph_layers_healer.rs:67-190`）。
- 图内过滤 `point_scorer.rs:53-63,104-170` `FilteredScorer/ScorerFilters`；`optimized_filter.rs:14-112` 冷索引 1024 批量物化 vs 惰性；`filter_checks.rs:9-52` Full/Lazy 成本；`hnsw/.../filter_checks.rs:25-90` 用 Cardinality min/max 对 `full_scan_threshold + ef*m0` 判别；`sample_estimation.rs:5,22-48` Agresti-Coull 采样。
- ef：`types.rs:686-691` `SearchParams.hnsw_ef` per-query（min=1）。

## 2. 现有实现合理性评估（【可推翻】）

| 现有假设 | 问题 | 是否推翻 |
| --- | --- | --- |
| 每 checkpoint 全量重建（P-1） | O(空间数×N log N) + 全量 IO，wal_checkpoint_bytes 越低越频繁 | 【可推翻】增量维护 |
| `ann/vectors.bin` 与 blob 双份（D8） | 双份权威；checkpoint 全量重建正是为了维持这份副本 | 【可推翻】删除，改从列式 blob 读 |
| named slot 无段 base | dense heal 的 `covers_all`/段重映射不适用 | 【可推翻】SpaceAnn 自带轻量 insert/heal（D9） |
| probe 无 filter_mask/tombstones | 高选择性 filter 下候选被滤空，返回数远小于 limit（R-1） | 【可推翻】位图下推 + 补搜 |
| ef 硬编码、reject 全部 query controls | 用户无法调 ef；真正的范围查询被一刀切拒绝 | 【可推翻】解冻 KNN ef，保留对不支持项的拒绝 |
| "checkpoint 全量 save 原子 rename"是优点 | 增量需 version/LSN 幂等，否则错位图难恢复 | 保留原子性，增加版本校验 |

## 3. 候选路线与权衡

| 决策 | 选项 A | 选项 B | 推荐与理由 |
| --- | --- | --- | --- |
| R-1 修复 | 上层扩宽 ef/k 重试 + exact 回退 | 图内传 filter_mask（需改 probe） | **A 立即做**（正确性），B 作为阶段 C 深修 |
| 向量存储（D8） | 保留双份 | 删除 `ann/vectors.bin`，读权威列 | **B**：消除双权威，增量才有意义 |
| 增量实现（D9） | 复用 dense heal | SpaceAnn 自带 insert/heal + reverse | **B**：named slot 全局稀疏、无段 base |
| 图内过滤（D10） | 位图 mask | condition checker | **位图优先**，checker 仅在位图不可用时兜底 |
| ef（D11） | per-query 解冻 | per-space 默认 | **两者结合**：per-query 优先，per-space 默认兜底 |

## 4. 细化设计

### 4.1 R-1 立即修复（正确性，先于一切）

```text
// src/named_store/read.rs 的 ANN 分支
1. 计算 live_matching = cardinality(card) 或 count_by_filter(filter)（01 提供）。
2. 首次 probe：ef = query.hnsw_ef().unwrap_or(current default);
3. 过滤候选后若返回数 < min(live_matching, limit) 且距离上次已扩大：
   - 按 ef *= 2、k *= 2 重试，最多 3 轮；
   - 仍不足 → 整段回退 exact scan（枚举 live + full filter）。
4. 分数始终从权威 blob 重算（read.rs:280-300 已保证），回退不改变 higher-is-better。
5. Metrics 记录 SearchPath::AnnWidened / AnnFellBackExact。
```
- 验收：`named_filtered_ann_returns_min_of_matches_and_limit`；未过滤 ANN 分数仍由 blob 精确重算。
- 这一步**修正文档**：把 remediation `:8` 的"已落地"改为与代码一致的真实状态（见 06）。

### 4.2 删除双份向量（D8）

```text
- SpaceAnn 不再持有 ann/vectors.bin；probe 时通过回调从 NamedSpace 列式 blob / MultiArena 取向量：
    probe(values, ef, k, ctx: AnnContext{ space_blobs, arena_map, dtype })
- 持久化文件只含图（hnsw.bin）：[VHSC][v2][crc32][postcard{entry,nodes,version,built_lsn}]
- 打开时：图文件存在且 version 匹配 → 加载；否则标 needs_full_rebuild → exact scan（不 poison）。
```
- 与 04 的 Multi scorer 共用 `AnnContext`，为点级 Multi 图留接口。

### 4.3 增量维护（D9）

```text
状态机（每 dense 空间）：
[未训练] --checkpoint 首次建图--> [就绪(lsn)]
   --upsert--> 记录 dirty slot；inline insert（同 dense index_lifecycle）
   --delete--> heal 邻域（借 reverse）
   --checkpoint--> 只持久化增量（dirty 列表 + 新邻接 + version），原子 rename
   --dirty 超阈值(>0.25) / 图损坏 / version 不符--> [needs_full_rebuild]--> [重建]
不变量：
- 任何时刻 serving 的图版本与 lsn 一致；publish 后 switch 前失败 → 保留旧图，标记 needs_full_rebuild，不 poison 查询。
- checkpoint 增量失败 → ArcSwap 回滚到旧图，继续 exact；不阻断写入。
```

### 4.4 图内过滤（D10）+ ef（D11）

```text
- probe 扩展 HnswSearchContext（hnsw.rs:59-67）：filter_mask: Option<&BitVec>（来自 01 的 pre_mask）、tombstones。
- mask 用法：search_layer 在候选校验处跳过不在 mask 的点；可选按 01 的 Cardinality 选
  Full（mask 小，直接遍历）vs Lazy（图上惰性过滤），对齐 Qdrant filter_checks。
- ef：解冻 `reject_exact_query_controls` 对 KNN 的 hnsw_ef 拒绝；per-space 默认从 SpaceMeta.index 读。
- 保留对真正不支持项的拒绝（Range、nprobe、量化）。
```

### 4.5 不变量与验收

- 增量/图内过滤**不改变分数**：候选打分仍走 blob 精确重算。
- ANN 召回与 exact 对照（前 K 命中率），过滤 ANN 返回数量正确。
- checkpoint 耗时本机前后对比（`QUICK=1` 相对数，不跨机器）。
- 图损坏 → 该空间 exact，其它空间不受影响；不 poison。

## 5. 实施切片

| 切片 | 内容 | 依赖 | 验收 |
| --- | --- | --- | --- |
| 03-a（先做） | R-1 过滤扩宽 + exact 回退 + 文档订正 | 01 的基数（可用 count_by_filter 临时） | 过滤返回数正确 |
| 03-b | 删除 ann/vectors.bin，引入 AnnContext 回调 | 无 | 图文件只含图；roundtrip |
| 03-c | SpaceAnn 增量 insert/heal + 版本化持久化 | 03-b | checkpoint 不再全量重建 |
| 03-d | 图内 filter_mask + Full/Lazy + ef 解冻 | 01、03-c | 过滤召回与数量 |

## 6. 开放问题（ADR）

1. 双份向量删除后，增量建图的性能是否依赖 mmap 随机读？（可用批量预取缓解，见 04 的 prefetch）
2. 增量版本与 generation lsn 如何对齐？（建议图版本独立递增、持久化 built_lsn，checkpoint 原子发布）
3. 图内过滤的 Full/Lazy 判别阈值是否复用 `full_scan_threshold`？（建议复用，减少配置面）
4. 是否值得为 named 引入 Qdrant 式采样估计（`sample_estimation.rs`）？首版可用 01 的近似基数替代。
