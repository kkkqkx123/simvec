# 命名向量 / 多向量 / 稀疏向量：上一阶段方案落地核查

> 核查对象：`docs/plan/named-multi-sparse-remediation.md`（阶段 0–6）与它引用的两份分析文档。
> 核查基线：simvec `d02e64b`（`update advanced vec`，当前 HEAD）、上一提交 `57fc0cf`（`update doc`）；对照 Qdrant `23065a0`（v1.20.2，与既有分析文档基线一致）。
> 方法：以**当前代码**为准逐条复核，不采信文档中的“实施状态”自述；证据格式为 `路径:行号`。本文只做核查与结论，修改方案见 `docs/plan/named-multi-sparse-next-plan.md`。
>
> **本文是 `d02e64b` 时点的快照核查，结论已过期。** 阶段 3–6 及 F-3 扩宽/回退随后落地（`be27483` 基线），本轮又完成 A–E（文档收尾、可观测性、稀疏残余、per-space 量化、checkpoint 增量持久化）；当前状态见 `docs/analysis/named-multi-sparse-issue-list.md` §"落地状态总表"与 `docs/plan/named-multi-sparse-task-list.md`，本文保留作取证方法与基线对照，不再更新行号。

## 1. 结论摘要

**上一阶段方案并未全部完成。** 阶段 0–2 的绝大部分条目已落地，但存在三类未完成项：

1. **明确未实现**：阶段 3–6（P-7 字段索引、P-5/后台压实、P-1 ANN 增量、P-4 posting v2、C-5 IDF/datatype、O-1 可观测性、D-2 旧文档引用）仍是基线状态。
2. **文档声称完成但代码未兑现**：F-3“最小修复”在 remediation `:8` 被记为“已落地”，但 `named_store/read.rs` 的 ANN 探测后**没有任何过滤扩宽或 exact 回退**，与阶段 0 的验收标准不符。
3. **部分完成**：P-3 的 top-k 剪枝与 query norm 单例已做，但 `prefer_posting_scan` 判据未变；C-3 的 MultiArena 已落地，但 Multi ANN/量化未做。

| 阶段 | remediation 自述 | 代码核查结论 |
| --- | --- | --- |
| 0（F-1/F-2/F-3最小/D-1/D-2） | 已实现 | **部分**：F-1、F-2、D-1 已兑现；F-3 最小**未兑现**；D-2 未做 |
| 1（P-2/C-6） | 已实现 | 已兑现（C-6 每路 4× oversampling；P-2 因列式化后热路径不再解析行 blob） |
| 2（配置下沉/列式/MultiArena/部分 upsert） | 已实现 | 已兑现 |
| named multi arena 增强 | 已实现 | 已兑现 |
| 3（P-7/P-5/O-1） | 未实现 | 确认未实现 |
| 4（P-3/P-4/C-5） | 未实现 | 确认未实现（P-3 的剪枝/norm 已提前做了一部分） |
| 5（P-1/F-3深修/C-3 ANN量化） | 未实现 | 确认未实现 |
| 6（D-3/D-2 文档总检） | 未实现 | 确认未实现（D-1 已顺带修复） |

## 2. 已兑现条目（证据）

| 条目 | 证据 | 说明 |
| --- | --- | --- |
| F-1 DBSF 分数 | `src/types/query.rs:112-128`、`:143-159`、`:162-189` | `contribution = weight * result.score`，normalize_distr 结果被采用 |
| F-2 offset 单次应用 | `src/named_store/read.rs:420-432` | 每路子目标 `single.offset = None`，融合后 `fuse_rankings(..., offset, ...)` 在 `query.rs:131-135` 只 skip 一次 |
| C-6 候选预算 | `src/named_store/read.rs:415-427` | `budget = max(limit*4, limit+offset)`，写入每路 TopK/KNN/Range/limit |
| C-1 配置下沉 | `src/types/config/vectors.rs:65-82,182-203`；`src/types/config.rs:184-192`；`src/storage/spaces_meta.rs:41-43,55-77` | 每空间 `index`/`quantization`/`dtype`，`spaces.json` v2 含 `name->u16` 映射并纳入 checksum |
| C-4 空间索引显式化 | `src/storage/spaces_meta.rs:41-43,55-77` | `space_order: name -> u16` 持久化，不再只靠 BTreeMap 派生 |
| 列式 points.bin | `src/named_store/lifecycle.rs:25,1264-1335`；`src/named_store.rs:56` | `spaces/<space>/segments/<start>/points.bin`，每空间独立列 |
| C-2 部分 upsert | `src/named_store/write.rs:268-275`；`src/named_store/lifecycle.rs:991-1068,1025-1054` | 已存在点只覆盖声明空间、其余 blob/arena_slot 原样保留，posting 重绑到新 slot |
| C-3 MultiArena | `src/storage/multi_arena.rs:1-15,99-148,168-180`；`src/kind_store.rs:45,137,154`；`src/named_store.rs:28,189,267` | kind 与 named 双接入，`vectors.bin`+`offsets.bin`，capacity 复用原地覆写 |
| arena_slots 持久化 | `src/named_store.rs:57-61,124-146`；`src/named_store/lifecycle.rs:505-522` | 每空间稳定 arena 槽，快照带 serde default |
| P-2 热路径去重 | 列式后 `src/named_store/read.rs:280-300` | 只取目标列 `space_blobs(target)`；sparse posting 命中跳过 blob 解码。`named_entry`（`point_blobs.rs:224-236`）已 `#[allow(dead_code)]` |
| P-3 部分 | `src/kind_store/score.rs:132-141,149-206` | `truncate_topk` 保留 `offset+limit`；query norm 每查询算一次后传入 `sparse_score_with_norm` |
| D-1 README | `README.md:76`（`README_zh.md` 同步） | 已改为如实描述 per-space index/quantization 与 exact-scan 边界 |

## 3. 未兑现条目（证据）

### 3.1 F-3 最小修复：文档声称完成，代码未实现

- remediation `:8` 声称“探测得到候选后若带 filter：扩宽 ef/k 重试，达到上限仍不足则退回 exact scan”。
- 实际 `src/named_store/read.rs:255-263`：固定 `ef = clamp(limit*8,32,512)`、`k = max(limit*4,ef)` 单次探测；`:270-275` 仅 `.filter(|slot| points[slot].is_some())` 去掉空槽，过滤 verdict 在 `:204-220` 惰性计算但**不参与候选数量补偿**，无重试、无 exact 回退。
- `src/storage/space_ann.rs:159-174`：`probe` 仍构造 `HnswSearchContext { tombstones: None, filter_mask: None, quant: None }`。
- 影响：高选择性过滤下 named dense 返回数远小于 limit，且 remediation 的验收标准（返回数 = min(匹配点数, limit)）无法满足。这是**功能问题 + 文档漂移**。

### 3.2 阶段 3–6 未实现（与文档自述一致）

| 条目 | 证据 | 现状 |
| --- | --- | --- |
| P-7 字段索引 | `src/engine/data.rs:266-298` | named/kind 仍拒绝 `create_payload_index` |
| P-5 后台压实 | `src/engine/maintenance.rs:57-66,108-127,182-199,254-271,331-335` | 后台 worker/sweep 只处理 `as_dense()`，named/kind 仍须手动 `compact_collection` |
| O-1 可观测性 | `src/engine/maintenance.rs:76-92` | named/kind 硬编码 `healthy:true, persisted_lsn:0, segments:[]` |
| P-4 posting v2 | `src/storage/postings.rs:1-16,72-82,137-208` | 已是 bucket 文件 + mmap + manifest，但记录仍 `(u32 slot, f32 w)` 未压缩，无 datatype/IDF/on_disk/显式格式版本 |
| C-5 IDF/datatype | `src/types/config/vectors.rs:56-58`（全文无 modifier/datatype） | 稀疏仍只有 distance |
| P-1 ANN 增量 | `src/named_store/lifecycle.rs:375-438,491-494` | 每次 checkpoint 全量 `rebuild_ann`，遍历全部 live 点 |
| C-3 ANN/量化 | `src/storage/space_ann.rs:47-54,171`；`src/named_store/lifecycle.rs:77,156,456` | 只认 HNSW，IVF 返回 None，quant 仅透传不生效，无量化搜索 |
| MaxSim 向量化 | `src/kind_store/score.rs:222-247`；`src/named_store/score.rs:19-36` | 全表扫描；Cosine 每 pair 重算范数，无每查询一次的 query norm 缓存 |
| D-2 旧文档引用 | `docs/issue/storage-comparison-with-qdrant.md:3,7` | 仍引用不存在的 `docs/plan/storage-remediation-tasks.md` |

## 4. 核查方法说明与限制

- 本文为**静态代码核查**，未执行 `cargo test`；remediation `:7` 声称的测试全绿未经本次复核，不构成反证也不构成背书。
- 行号以 `d02e64b` 为准；后续提交会使行号漂移，结论以语义为准。
- 对照 Qdrant 版本 `23065a0` 与既有分析文档一致，故差异分析沿用既有证据链，不重复抓取。
