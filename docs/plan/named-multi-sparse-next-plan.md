# 命名向量 / 多向量 / 稀疏向量：遗留问题清单与下一阶段修改方案

> 输入：对 `d02e64b` 的逐条代码核查，结论见 `docs/plan/named-multi-sparse-status-audit.md`；差异分析基线见 `docs/analysis/named-multi-sparse-comparison.md`，原始问题清单见 `docs/analysis/named-multi-sparse-issue-list.md`。对照 Qdrant `23065a0`（v1.20.2）。
> 编号沿用 `issue-list.md`（F/P/C/O/D 前缀），并新增本次核查发现的 R 类（Remediation 文档与代码不符）。已修复的 F-1/F-2/C-1/C-2/C-4/C-6、MultiArena、列式化不再列入本方案，只在需要时作为上下文引用。
> 所有任务必须遵守 `AGENTS.md` 的六条实施约束（见本文 §6）。
>
> **本文已被取代（保留作历史方案）。** 本文阶段的条目随后在 `be27483` 基线上落地，本轮又完成 A–E 五个切片；现行任务清单、改法与验收在 `docs/plan/named-multi-sparse-task-list.md`，阶段级状态在 `docs/plan/named-multi-sparse-remediation.md`，逐条状态在 `docs/analysis/named-multi-sparse-issue-list.md` §"落地状态总表"。§1 的"当前仍然成立"以那三份文档为准。

## 1. 问题清单（当前仍然成立）

| ID | 级别 | 问题 | 证据（simvec / Qdrant） | 影响 |
| --- | --- | --- | --- | --- |
| R-1 | F | F-3“最小修复”文档声称已落地，但 named ANN 探测后对过滤**无扩宽、无 exact 回退**，过滤召回不可预期 | `named_store/read.rs:255-275`、`storage/space_ann.rs:159-174` vs remediation `:8` | 过滤+ANN 返回结果数远小于 limit；文档与代码矛盾 |
| F-3' | F | named dense ANN probe 不传 `filter_mask/tombstones`，高选择性过滤下候选被过滤后不补搜 | `storage/space_ann.rs:159-174` vs `storage/search.rs:96-105` | 见 R-1，属同一问题的代码面，深修见阶段 C |
| P-7 | P | named/kind 不支持 payload 字段索引，过滤逐候选解析 JSON，无位图/基数估计 | `engine/data.rs:266-298`、`named_store/read.rs:204-220` vs `field_index/mod.rs:68` | 高选择性过滤延迟 O(N) 不可控 |
| O-1 | O | named/kind 维护状态硬编码 `healthy:true, persisted_lsn:0, segments:[]`，posting/ANN/payload 水位不可见 | `engine/maintenance.rs:76-92` vs `segment/version_tracker.rs:8-28` | 故障排查无法区分“未 checkpoint”与“已损坏” |
| P-5 | P | named/kind 更新只追加、后台压实调度跳过，须手动 compact | `named_store/lifecycle.rs`（覆盖写新槽）、`engine/maintenance.rs:108-127,254-271,331-335` vs `segment_ops.rs:650-698` | 磁盘/内存随更新单调放大 |
| P-4 | P | sparse posting 虽已 mmap+manifest，但记录 `(u32 slot, f32)` 未压缩；无 datatype/IDF/on_disk/显式格式版本 | `storage/postings.rs:1-16,72-82,137-208` vs `compressed_posting_list.rs:17,350,372,407` | 磁盘体积数倍于 Qdrant，无法权衡精度/体积 |
| P-3' | P | `prefer_posting_scan` 判据 `max_df <= live*2` 近乎恒真，规划器仍形同虚设（剪枝与 norm 单例已做） | `kind_store/score.rs:120-127` vs `sparse_vector_index/read_view/search.rs:285-304` | 高选择性过滤/长 query 仍走全量 posting |
| C-5 | C | 稀疏配置无 modifier(IDF)/datatype | `types/config/vectors.rs:56-58` vs `data_types/modifier.rs:13`、`sparse_index_config.rs:71-90` | 检索质量与内存权衡能力低于 Qdrant |
| P-1 | P | 每次 checkpoint 全量重建所有 dense 空间 HNSW，并额外存 `ann/vectors.bin` 一份 | `named_store/lifecycle.rs:375-438,491-494`、`storage/space_ann.rs:71,119-137` | checkpoint 长停顿、向量双份存储 |
| C-3' | C | Multi 仍全表 MaxSim；无 query norm 缓存、无点级 ANN、无量化 | `kind_store/score.rs:222-247`、`named_store/score.rs:19-36` vs `query_scorer/mod.rs:71-102`、`graph_layers_builder.rs:496,609` | late-interaction 无法扩展到大数据量 |
| D-2 | D | 旧对比文档仍引用不存在的 `docs/plan/storage-remediation-tasks.md` | `docs/issue/storage-comparison-with-qdrant.md:3,7` | 文档链接失效 |
| D-3 | D | `AGENTS.md`/analysis 文档的“实施进展”在 F-3、P-3 上与代码不符 | remediation `:8,11`、`analysis/*` 进展段 | 后续维护者被误导 |

## 2. 阶段 A：正确性与可观测性（R-1 / F-3' / O-1 / D-2 / D-3）

**目标**：消除文档与代码的矛盾；让过滤+ANN 返回数可预期；named/kind 运维状态真实可见。

**改动**：

1. **R-1 二选一**（必须先决定，避免再次出现“文档声称完成”）：
   - 方案 A（推荐，最小正确）：在 `search_impl` 的 ANN 分支，当 `query.filter.is_some()` 时，探测后统计通过 verdict 的候选数；不足 `min(live_matching, limit)` 则按 `ef *= 2`（上限 4 轮）重探，仍不足则**整段回退 exact scan**。分数始终由 blob 重算（`read.rs:280-300` 已保证），故回退不改变分数契约。
   - 方案 B：把 `filter_mask` 传入 `SpaceAnn::probe`（扩展 `HnswSearchContext`），图内过滤；工作量大，与阶段 C 的 ANN 增量维护合并做。
   - 无论选哪个，**同步修正 remediation `:8` 与两份 analysis 的进展段**，改为与代码一致的真实状态。
2. **O-1**：`MaintenanceStatus` 增加 `by_space: BTreeMap<String, SpaceMaintenance>`（serde default 兼容），named/kind 返回每空间 `persisted_lsn`、posting 字典来源（disk/rebuilt）、ANN trained、blob/arena 垃圾比；`engine/maintenance.rs:76-92` 不再硬编码。C ABI 若暴露新字段按 `AGENTS.md:22` 重新生成 `include/simvec.h` 并同步 `docs/binding-matrix.md` 与五个绑定。
3. **D-2**：`docs/issue/storage-comparison-with-qdrant.md:3,7` 中不存在的引用改为指向 `docs/analysis/named-multi-sparse-comparison.md` 与本文；保留历史结论不回填。
4. **D-3**：`AGENTS.md:35` 与 analysis 进展段按阶段 A 结论替换陈旧断言，不追加变更历史（遵守 `AGENTS.md:37-39`）。

**验收**：新增回归 `named_filtered_ann_returns_min_of_matches_and_limit`（高选择性 filter 下返回数正确）；`maintenance_status` JSON 含非空 `by_space`；`cargo test -p simvec` 全绿；文档链接可解析。

**回滚**：纯代码+文档改动，不改磁盘格式，可单提交回退。

---

## 3. 阶段 B：稀疏与过滤能力（P-7 / P-3' / P-4 / C-5）

**目标**：named/kind 能用字段索引与基数估计；稀疏规划器真正二选一；posting 紧凑化 + IDF/datatype。

**改动**：

1. **P-7**：`engine/data.rs:266-298` 放开 named/kind 的 `create_payload_index`/`delete`/`list`，复用 `plan_filter` + `field_indexes.bin`（`storage/payload_index.rs:441`）；把 `named_store/read.rs:204-220`、`kind_store/read.rs:155-172` 的 verdict 计算接入位图；索引版本/lsn 不匹配仍丢弃重建。
2. **P-3'**：`kind_store/score.rs:120-127` 的 `prefer_posting_scan` 改为接收 `query_df_sum`、过滤基数估计（阶段 B.1 提供）与 live_count：高选择性 filter 走 filtered full-scan，高频词/长 query 走 postings；沿用已有的 `truncate_topk` 与 query norm 单例；负权重禁用剪枝（与 Qdrant 一致）。
3. **P-4**：`storage/postings.rs` 引入 posting v2：独立格式版本 + CRC envelope；term 头记录 `last_id/ids_len/chunks_count`；id delta-bitpack 分块，权重支持 f32/f16；提供 `on_disk` 选项。`MAX_CHAINS=8` 整桶重写改为追加 + 后台合并。打开时旧版本按 `AGENTS.md:26-28` 拒绝或作为派生重建，不引入静默 legacy 读路径。
4. **C-5**：`types/config/vectors.rs` 稀疏配置增加 `modifier: None|Idf` 与 datatype；IDF 统计在 checkpoint 时固化、重放用同口径；保留 simvec 独有的 sparse Cosine 并纳入成本模型。

**验收**：过滤结果逐点与阶段 A 一致；规划器单测覆盖“高选择性 filter→full-scan、高频词→postings”；posting 路径与 exact 路径 TopK/分数 1e-4 内一致（`naive` 基线）；本机 `QUICK=1` 记录内存/磁盘相对数据，不与跨机器比较。

**依赖**：阶段 A（基数估计）。**回滚**：posting v2 是派生数据可丢弃重建；字段索引可关闭。

---

## 4. 阶段 C：ANN 增量与 Multi 查询深化（P-1 / C-3' / F-3' 深修）

**目标**：checkpoint 不再全量重建图；过滤在图内生效；Multi 有 query norm 缓存与点级 ANN 评估。

**改动**：

1. **P-1**：`named_store/lifecycle.rs:375-438,491-494` 的 HNSW 改为增量维护（upsert 插入/删除修复邻域，复用 dense 主集合 heal 策略）；checkpoint 只持久化增量与版本。删除 `storage/space_ann.rs:71,119-137` 的 `ann/vectors.bin` 双份存储，向量权威留在列式 `vectors.bin`，ANN 只存图与版本。
2. **F-3' 深修**：结合阶段 A 的 `filter_mask` 方案 B，把过滤上下文传入图遍历；每空间支持用户 `ef_search`，`reject_exact_query_controls` 只对真正不支持的空间拒绝。
3. **C-3'**：`kind_store/score.rs:222-247` 的 MaxSim 把 query 范数每查询算一次（`TMetric::preprocess` 思路，对齐 `query_scorer/multi_metric_query_scorer.rs:37-73`）；评估点级 HNSW + MaxSim 边权（`graph_layers_builder.rs:496,609`），图规模随点数而非子向量数；量化 MaxSim 作为后续独立项（对齐 `quantized_multivector_storage/mod.rs:300-360`）。任何实现保持 higher-is-better 契约与 `naive` 1e-4 一致性。

**验收**：ANN 召回与 exact 对照；过滤 ANN 返回数量；checkpoint 耗时本机前后对比；量化 rescore 分数与精确分数对比；`naive` 基线不回退。

**依赖**：阶段 A、B。**回滚**：ANN/量化均为派生文件，删除即回退 exact scan。

---

## 5. 阶段 D：更新放大与运维收尾（P-5 / D-3 收尾）

**目标**：named/kind 更新垃圾能自动回收；文档与实现最终一致。

**改动**：

1. **P-5**：`engine/maintenance.rs:108-127,182-199,254-271,331-335` 让 named/kind 以“墓碑槽比例 + blob/arena 垃圾字节比例”触发后台压实；复用 dense 的 in-flight 去重与 `generation staging → fsync → publish → switch → WAL truncate` 顺序；`postings`/`arena` 的 flush 遵守 `AGENTS.md:31` 的顺序。
2. **D-3 收尾**：总检 `AGENTS.md`、`README.md`/`README_zh.md`、`docs/binding-matrix.md`、`include/simvec.h`、`docs/analysis/*`，确保不再出现“named dense 只走 exact scan”“named/kind 始终健康”等陈旧断言；C ABI 变更按 `AGENTS.md:22-23` 处理。

**验收**：连续更新后 blob/arena 增长趋稳；故障注入矩阵 `tests/fault_injection_test.rs` 不回退；`cargo build --features c_api`、`sh scripts/build-cli.sh`、`cargo test --manifest-path cli/Cargo.toml --target-dir target` 全绿。

**依赖**：阶段 A（可观测性提供垃圾比例指标）。**回滚**：压实调度可开关关闭，失败路径保持 poison 语义。

---

## 6. 实施约束（所有阶段必须遵守，来自 AGENTS.md）

1. score 契约：对外分数越高越好，内部距离越低越好（`AGENTS.md:19`）；转换走 `distance::to_score`。
2. 新距离内核必须与 `naive` 在 1e-4 内一致（`AGENTS.md:21`）。
3. 不引入 legacy 读路径：坏 magic/CRC 一律 `CorruptData`；派生文件可丢弃重建（`AGENTS.md:26-28`）。
4. WAL 连续性、LSN 分配、checkpoint/kind/named 刷盘顺序保持不变（`AGENTS.md:27-31`）。
5. 单集合单写者 `flock`、CLI 包边界、wasm cfg 门控不变（`AGENTS.md:23-25,30`）。
6. 任何磁盘格式改动必须带格式版本与 checksum，遵循 `docs/plan/long-term/versioning-and-migration.md` 的能力位方向；当前仍不提供跨版本兼容。

## 7. 明确不做

- 集群能力：shard 副本、Raft、WAL delta、远端对象存储（本地库范围外）。
- 为 named 空间引入 IVF 或第二套 ANN（当前只保留 HNSW；IVF 维持单空间范围，见 `AGENTS.md:35`）。
- 引入旧格式读取兼容分支；当前阶段直接拒绝旧 generation。
- 用 `QUICK=1` 与全量 benchmark 或跨机器数字作性能结论（`AGENTS.md:10`）。
- 改动 `generation.bin` 单一提交点、单写者 `flock`、发布后 poison 的恢复语义。

## 8. 与上一阶段方案的衔接

| 上一阶段条目 | 本方案状态 |
| --- | --- |
| F-1 / F-2 / C-1 / C-2 / C-4 / C-6 / MultiArena / 列式化 / D-1 | 已完成，不重复排期 |
| F-3 最小 | 未兑现 → R-1（阶段 A 二选一重做） |
| P-2 | 列式化后热路径已去重，不再单列 |
| P-3 | 剪枝/norm 已做 → P-3' 只补规划器 |
| P-7 / P-5 / O-1 / P-4 / P-1 / C-5 / C-3 ANN量化 / D-2 / D-3 | 保留，落入阶段 A–D |
