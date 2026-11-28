# 02 · Posting 压缩 / IDF / datatype / 稀疏规划器（P-4、P-3'、C-5）

> 证据基线：`simvec d02e64b` / `Qdrant 23065a0`。关联决策：D3（基数）、D5（posting 粒度）、D6（编码）、D7（IDF 口径）、D16（触发指标，与 05 关联）。

## 1. 现状（代码核查）

**simvec posting**（`src/storage/postings.rs`）：
- 布局：`BUCKET_SHIFT=10`（1024 term/桶，`:59`），文件 `{bucket:010}.bin`，记录 `[u32 term][u32 count][(u32 slot, f32 w)*]`（`:84-85,516-532`）；`Posting{slot:u32,weight:f32}` 为 `#[repr(C)]`（`:72-82`）。
- 状态：`State{dict,doc_freq,pending,pending_bytes,buckets,lens}`（`:137-151`）；`Manifest{lsn,buckets,terms,doc_freq}`（`:155-163`）；CRC32C envelope 见 `snapshot.rs:16-27`。
- 写：`MAX_CHAINS=8`（`:67`）触发整桶 rewrite（`:417-504`）；`SOFT_FLUSH_BYTES=8MiB`（`:63`）早刷；checkpoint 才 `refresh_doc_freq`+写 manifest（`:328-376,568-640`）。
- 读：`visit(term, FnMut(slot,w))` 零拷贝 mmap 转 `&[Posting]`（`:284-323`）；墓碑不过滤，调用方按 slot 跳过（`:41-45`）。
- 打开：manifest.lsn 与 snapshot lsn 不等则整体丢弃重建（`:181-240`）；`doc_freq=checkpoint值+pending长度`，软刷字节未计入故**可能低估**（`:269-273`）。

**打分**（`src/kind_store/score.rs`）：`sparse_candidate_scores`（`:53-112`）逐 term `visit` 累加 `q_w*stored_w`，filter verdict 按 slot 缓存，Cosine 用 norms 归一化（`:92-105`）；`sparse_score_with_norm`（`:166-206`）双指针合并；`truncate_topk`（`:132-141`）已做 top-k。query norm 每查询算一次（修复了旧 P-3 一部分）。

**规划器**（`:120-127`）：`prefer_posting_scan = max_df <= live*2`，空查询或 live=0 走 posting。因 df≤live，条件近乎恒真 → 几乎永远走 posting（`named_store/read.rs:226-249`、`kind_store/read.rs:181-199` 调用）。

**配置**（`src/types/config/vectors.rs`）：`Sparse{distance}`（`:83-85`），无 modifier/datatype/on_disk；distance 仅 Dot/Cosine（`config.rs:173-177`）。

**Qdrant 对照**：
- 压缩 posting `compressed_posting_list.rs:17-20,52-63,347-420`：BitPacker4x 块长 128，strictly-sorted delta bitpack，尾块 `remainder` 未压缩；每 posting list 一份 `quantization_params`（`:350-351,419`）。
- datatype `sparse/src/common/types.rs:33-57(f32)/59-82(f16)/112-178(QuantizedU8)`；权重量化改变 max_next_weight 与 Cosine 分母。
- 点向量 `stored_sparse_vectors.rs:10-16,40-47`：indices delta-pack（`delta_pack.rs:17-55`），values 仍 f32，Blobstore 承载。
- 索引文件集 `vector_index_impl.rs:105-135`（含 VERSION 最后写表示构建完成 `:208-214`）；`IndicesTracker` 全局 DimId→段内 DimOffset（`indices_tracker.rs:14-73`）；`inverted_index.dat`（`mod.rs:26`）。
- 剪枝 `search_context.rs:349-410`：`max(weight,max_next_weight)*q_w<=min_score`；**负权重查询禁用剪枝**（`:70-73`）；压缩列表 `reliable_max_next_weight=false`（`:652-654`）。
- 二选一 `read_view/search.rs:281-310`：有 filter 且 `cardinality.max < full_scan_threshold` 走 plain_search（全扫），否则 posting search。
- IDF `data_types/modifier.rs:13-17`：公式 `ln((n-df+0.5)/(df+0.5)+1)`（`query_context.rs:98-100`），按 scope 全局/corpus 累积（`:177-208`），**只乘查询权重**（`:423-439`），段聚合 `segment/read_view/search.rs:515-545`。

## 2. 现有实现合理性评估（【可推翻】）

| 现有假设 | 问题 | 是否推翻 |
| --- | --- | --- |
| posting per-collection、全局 slot | 删除不回收，df 含墓碑（`postings.rs:41-45`）；长跑后 df 偏大、空间泄漏 | 【可推翻】改 per-segment，压实重建时算准 df |
| f32 定长 `(slot,weight)` | 体积为 Qdrant 数倍，无精度/体积权衡 | 【可推翻】分块 bitpack + datatype，保留 f32 开关 |
| `MAX_CHAINS=8` 整桶重写 | 热点词写放大 | 【可推翻】追加 + 后台合并 |
| `doc_freq` 含 pending 长度、软刷未计 | df 低估 → 规划器误判 | 【可推翻】df 与 posting 同源，checkpoint 重算 |
| `prefer_posting_scan`=`max_df<=2*live` | 忽略 term 交集、filter 选择度、chain 数；近乎恒真 | 【可推翻】见 §4.4 |
| IDF 无位置 | 无 modifier，无法表达检索质量权衡 | 新增（C-5） |

## 3. 候选路线与权衡

| 决策 | 选项 A | 选项 B | 推荐与理由 |
| --- | --- | --- | --- |
| 粒度（D5） | per-collection（现状） | per-segment + manifest 聚合 | **B**：与 dense 段模型一致，压实可回收 df；代价是查询需聚合多段 |
| 编码（D6） | f32 定长 | delta+bitpack（BitPacker4x 风格）+ f16 权重 | **B，保留 f32 开关**：2–4× 体积收益；f32 作为精度基线 |
| IDF（D7） | checkpoint 固化 df | 请求态实时统计（Qdrant），scope=global/per-space | **B**：固化 df 在删除/覆盖后漂移；只乘查询权重 |
| datatype | f32 | f16 / u8(min+scale) | f16 优先（半量、误差可控）；u8 仅限 Dot 且需独立验证 |
| on_disk | 已 mmap 桶 | 冷/热分层 + 按 term 聚簇 | 先不加开关；`visit` 是随机链跳转，冷数据下按 term 聚簇比开关更有效 |
| 规划器 | max_df 判据 | Σdf 上界 + filter 基数 + chain 数 | 见 §4.4 |

## 4. 细化设计

### 4.1 Posting v2 格式（派生数据，带版本 + CRC）

```text
文件：spaces/<space>/postings/<segment>/post-<chunk>.bin
信封：[magic "SPV2"][u32 version=2][u32 crc32c][postcard payload]   // 复用 CRC32C envelope
payload:
  term: u32
  ids:  ChunkedDeltaBitpack<id>   // 块 128，delta bitpack；尾块 remainder 未压缩
  weights: DatatypeWeights        // enum { F32(Vec<f32>), F16(Vec<f16>) }
  last_id: u32
  doc_freq: u32                   // 该 posting 精确长度（不含墓碑由 live_mask 过滤）
  quant_params: Option<{min,scale}> // u8 时存在
manifest:
  { version, generation, lsn, segments: [(seg_id, terms, bytes)],
    idf_stats: { n, df_sum_per_term } }
```

**兼容**：读到 v1/旧 magic → 丢弃重建（posting 是派生数据，不引入 legacy 路径）。

### 4.2 迭代器与剪枝

- 新增 `PostingCursor { skip_to(id), next()->(id,f32w), max_next_weight() }`；压缩列表的 `reliable_max_next_weight=false`，因此 `max_next_weight` 仅作为**宽松上界**，不用于硬剪枝（对齐 Qdrant：只有 RAM/精确列表才可靠）。
- top-k 剪枝沿用现有 `truncate_topk`，但改为在遍历中维护小根堆上界：`if (max_w * q_w) <= heap_min && reliable { skip }`。
- **负权重查询禁用剪枝**（`min_score` 无意义），与 Qdrant 一致。
- Cosine：norms 用现有每空间缓存（`kind_store.rs:94-97`、`named_store.rs:86-87`）；权重 datatype 若量化，Cosine 分母需用**反量化后**的值，避免尺度错误。

### 4.3 IDF（C-5）

```text
配置：SparseConfig { distance, modifier: None|Idf, datatype: F32|F16 }
统计：idf_stats 在 manifest 中按 space 维护 { n: live_count, df: per-term }，
      请求态计算 idf(term)=ln((n-df+0.5)/(df+0.5)+1)，乘到 query weight。
scope：先做 per-space global（n=该空间 live_count）；corpus scope 列为后续 ADR。
约束：只乘查询权重，不改索引权重（与 Qdrant 一致）；保留 sparse Cosine。
```
- 删除/覆盖后 df 由 live_mask 过滤，不固化；检查点重算 manifest 的 idf_stats。

### 4.4 规划器（P-3'）判据

```text
prefer_posting_scan(query, filter_ctx, live_count) -> bool {
  // 1. filter 基数来自 01 的 CardinalityEstimation
  if filter_ctx.card.max < FULL_SCAN_THRESHOLD { return false; }  // 全扫 exact
  // 2. posting 路径代价：Σ df(term)（去重 term 的 df 之和），不再用 max_df
  let df_sum: u64 = query.terms.iter().map(|t| df(t)).sum();
  // 3. chain/段数放大：跨段需聚合，chain 多则 postings 优势下降
  if df_sum > DF_SUM_SOFT_LIMIT { /* 评估 */ }
  // 4. 空查询 / live=0 → posting（保持）
  // 5. 高选择性 filter（max 小）→ 全扫；否则 postings
  return true;
}
```
- `FULL_SCAN_THRESHOLD` 默认 5000（对齐 Qdrant 条数语义），`DF_SUM_SOFT_LIMIT` 本机 bench 标定，不跨机器比较（约束 7）。
- 规划器单测：高选择性 filter → full_scan；高频词 → postings；两者 TopK/分数一致（1e-4）。

### 4.5 状态机与集成点

```text
[构建/重建] --checkpoint--> [就绪(manifest.lsn=snapshot.lsn)]
   --upsert(追加 posting，不刷 manifest，更新 pending df)--> [脏]
   --checkpoint(flush + refresh df + 写 manifest)--> [就绪]
   --manifest.lsn 不符 / CRC 坏 / 版本不符--> [丢弃]->[重建]
   --compaction--> [按新 slot/segment 全量重建]
```
- 修改点：`storage/postings.rs`（格式、写、读、df）、`types/config/vectors.rs`（modifier/datatype）、`types/config.rs`（校验）、`kind_store/score.rs`（规划器、剪枝、IDF 应用）、`named_store/read.rs`/`kind_store/read.rs`（full_scan 分支消费基数）。
- 快照：`manifest.bin` 与 snapshot lsn 一致的现有契约不变（`AGENTS.md:31`）。

### 4.6 不变量

- 派生索引：坏档一律丢弃重建，不 `CorruptData` 权威数据。
- 规划器只决定**路径**，不改变打分数学；posting 与 exact 路径 TopK/分数 1e-4 内一致。
- IDF 只影响查询权重；datatype 量化不破坏 `naive` 基线（F32 开关保留作对照）。
- 负权重禁用剪枝；Cosine 用反量化值做分母。

## 5. 实施切片

| 切片 | 内容 | 验收 |
| --- | --- | --- |
| 02-a | posting v2 格式（bitpack + F16 + CRC + manifest） | 体积对比、roundtrip、坏档重建 |
| 02-b | per-segment 聚合 + 追加/合并写 | 跨段查询结果一致；热点词写放大下降 |
| 02-c | IDF modifier + datatype 配置 | IDF 质量对比；F32/F16 分数一致 |
| 02-d | 规划器改判据 + 剪枝 + 负权重禁用 | 规划器单测；posting/exact 一致 |

**依赖**：02-d 依赖 01 的基数（D3），05 的 df 回收依赖 02-b。

## 6. 开放问题（ADR）

1. BitPacker4x 依赖引入 vs 自研简化 bitpack？（建议：先自研块 128 delta bitpack，避免重依赖；对齐 `naive` 内核风格）
2. per-segment posting 的跨段聚合延迟是否可接受？（小集合段少，影响有限）
3. u8 量化是否值得（误差 vs 收益）？建议列为后续，不在首版。
4. IDF 的 corpus scope 是否需要？（多集合共享词表的场景才需要）

---

## 7. 实现状态（最终落地记录，事实源为代码）

> 经两轮实现，§3 表格中 D5/D6/D7 与 datatypes 对应的切片 02-a/02-b/02-c/02-d 均已落地。
> 用户明确"无向后兼容需求、不升级版本、直接改格式"：posting 是派生数据，坏档一律丢弃重建。

**已实现（本轮全部切片）**：

- **02-a posting v2 格式**（`src/storage/postings.rs` 重写）：slot 排序后按 128 块 `delta-bitpack`，权重按 datatype 编码（F32/F16），每条记录带 CRC32C trailer，顶层 manifest 带 `version=2`、`weight_encoding`、lsn。读到未知版本/stale lsn/坏 CRC → 整索引丢弃重建，无 legacy 读路径。保留 chain 追加（`MAX_CHAINS`）与 `rewrite_bucket` 限幅合并。`FORMAT_VERSION=2` 语义已重新定义（无需兼容旧 v2）。
- **02-b per-segment 聚合**：posting 从 per-collection 改为物理分段——slot 按 `SEGMENT_SLOTS=65536` 路由到 `postings/seg-<id>/`，每段独立 bucket+chain；顶层 manifest 以 `segments: [(seg_id, SegmentMeta)]` 聚合；查询 `visit`/`document_frequency` 跨段合并；checkpoint 逐段 `refresh_doc_freq` 后写统一 manifest。compaction 的 `stage_compaction` 只写 live slot 并全量重建，**已回收墓碑 df**（设计 §3 D5 的目标）。`prune_unlisted` 清理未列出段目录与遗留平铺 bucket。
- **datatype 权重编码**（02-c）：F16 真正参与 posting 字节布局（`encode_weight`/`decode_weight` 用 `f32_to_f16`/`f16_to_f32`），manifest 固化 encoding 使 restored 索引保持同格式；`SpaceMeta`/`NamedSpaceMeta` 持久化 `sparse_datatype`，贯穿 config→manifest→`Postings::open_with_datatype`。`VectorDataType::Binary`/`Turbo` 在 `validate_kind` 被拒。
- **IDF**（D7）：`apply_idf_weights` 按 `ln((n-df+0.5)/(df+0.5)+1)` 只调整**查询权重**，在 named/kind read 层统一改写 `owned` 的 sparse values，posting 与 full-scan 路径共用同一组调整后的 query weights，保证一致；df 由当前 live set 请求态统计，不固化。
- **02-d 剪枝**：`PostingCursor` 暴露 `skip_to`/`next`/`max_next_weight`（剩余最大权重的可靠上界）；`sparse_candidate_scores_pruned` 在**可证明安全的窄条件**（单 term、Dot、q≥0）用上界 + 小根堆做 top-k 提前退出，其余情形（多 term 累积 / Cosine 需逐槽 norm / 负权重）回退精确路径，保证 posting 与 exact 一致（等价测试覆盖）。
- **规划器**（P-3'）：`prefer_posting_scan` 由 `max_df <= live*2`（近乎恒真）改为 `Σdf <= live*2`，并接入 01 的 filter 基数上界——高选择性 filter（`card.max < FULL_SCAN_THRESHOLD`）切 full-scan。
- 配置层 `SparseModifier::{None,Idf}` 与 `VectorSpaceConfig::Sparse{distance, modifier, datatype}` 均 `#[serde(default)]`。

**验证**：`cargo +1.97.0 test --offline -p simvec` 全绿（**461 lib 单测** + 全部集成测试 + 5 个 named/kind 字段索引端到端）；postings 12 个单测含跨段合并/df 累加/坏档重建/F16 往返/大 slot bitpack；`--features c_api` 与 `--features wasm` 编译通过。

**仍为后续（未在本轮实现，明确记录）**：

- `u8(min+scale)` 量化（D6 的第三选项，误差验证未做）。
- IDF 的 corpus scope（多集合共享词表）——当前仅 per-space global。
- 基于本机 bench 的 `DF_SUM_SOFT_LIMIT` 标定（§4.4 第 3 步，跨机器不比较）。
