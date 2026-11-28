# 命名向量 / 多向量 / 稀疏向量：分阶段修改方案

本方案按 `docs/analysis/named-multi-sparse-issue-list.md` 的问题 ID 排期。分析依据见 `docs/analysis/named-multi-sparse-comparison.md`；对照基线为 Qdrant `23065a0`（v1.20.2）。

## 实施状态

- **阶段 0–2：已实现并通过回归**（`cargo +1.97.0 test -p simvec` 全绿；C ABI 构建、`sh scripts/build-cli.sh` 与 CLI 测试通过）。
  - 阶段 0/1：DBSF 贡献分数、fused offset 单次应用、`named_entry` 零分配游标、sparse posting 命中跳过 blob 解码、query norm 单例、tie-break 无分配比较均已落地；两处新增回归测试 `dbsf_uses_weighted_normalized_scores`、`fused_search_applies_offset_once`。
  - 阶段 2：`VectorSpaceConfig` per-space `index`/`quantization`；`spaces.json` v2 持久化 `space_order: name -> u16`；named 从行式 blob 改为**每空间列式 `points.bin`**；部分 upsert 保留未声明空间；patch 只重写目标列；每空间 ANN 配置生效（回归 `partial_upsert_preserves_undeclared_spaces`、`mixed_collection_indexes_only_the_dense_space`）；`MultiArena`（`vectors.bin`+`offsets.bin`）在 `VectorKind::Multi` kind 集合中提供 offsets、capacity 复用与原地更新（回归 `multi_updates_reuse_arena_capacity`）。
  - 附带修复：pre-existing 测试 `test_stale_ratio_tracks_overwrite_count` 的硬编码分母（`blobs(6)` 实际产出 12 点），改为按 `data.len()` 推导。
- **阶段 3–6：未实现**（过滤字段索引 / 后台压实、postings v2 与规划器、增量 HNSW 与量化、文档/绑定总检）。下表的“改动 / 验收”对这些阶段仍是待办规格。
- **named multi 空间后续增强（本次）：** 阶段 2 遗留的“named collection 内 multi 仍走列式 `points.bin`”已补齐——每个 Multi 空间接入独立 `MultiArena`（`spaces/<space>/arena/`），`NamedPoint` 增加 `arena_slots`（每空间稳定槽号，独立于点槽位），覆盖 create/open/checkpoint/restore/compaction/upsert/patch 与打分/get/with_vector/scroll 全路径；`NamedSnapshot` 新增 `arena_lens`/`arena_slots`（serde default，旧快照缺少时 Multi 空间明确报 `CorruptData`，无非预期降级）。回归：`named_multi_space_uses_arena_and_reuses_capacity`、`named_multi_space_survives_checkpoint_reopen_and_compaction`、`named_multi_space_partial_upsert_keeps_undeclared_arena_space`。
- 已知边界：per-space quantization 已配置/持久化，完整量化 rescore 属阶段 5；Multi 的 ANN（点级 MaxSim 图）仍属阶段 5。

## 排期原则

1. **先修错，再提速，再扩能力**：F 类 bug 不进入后续重构；性能改动不依赖未落地的格式重构。
2. **格式切换只做一次**：阶段 2 把空间配置下沉并改为按空间列式存储，顺带完成空间索引持久化；后续阶段在这套布局上加索引与量化，不再二次搬迁数据。
3. **不引入 legacy 读路径**：当前处于版本 1、无向后兼容的开发阶段（`AGENTS.md:26-28`，`docs/plan/long-term/versioning-and-migration.md`）。阶段 2/4 的磁盘格式变更以 `spaces.json` 格式版本递增表示，旧 generation 直接拒绝；不写“读旧格式再转换”的兼容分支。
4. **每个阶段自带回归**：`cargo test -p simvec`；涉及 C ABI 时按 `AGENTS.md:7,22-23` 先 `--features c_api` 构建、重新生成并提交 `include/simvec.h`、同步 `docs/binding-matrix.md` 与绑定测试；CLI 仍只依赖公开 API。
5. **benchmark 只做本机前后对比**：`QUICK=1` 冒烟 vs 全量、跨机器数字不可比（`AGENTS.md:10`）。

## 阶段 0：正确性与回归护栏（F-1、F-2、F-3 最小修复、D-1、D-2）

**目标**：所有合法查询得到正确结果；过滤 + ANN 不再静默少返回。

**改动**：

| 项 | 文件 | 动作 |
| --- | --- | --- |
| F-1 | `src/types/query.rs:113-123,142-158` | `FusionConfig::Dbsf` 分支把每条结果贡献改为 `weight * result.score`；`merge_fused` 接收已计算的 contribution，不再直接使用权重常量。保留 `normalize_distr` 的 ±3σ 归一化语义。 |
| F-2 | `src/named_store/read.rs:345-359` | `search_fused` 克隆单目标查询时清空 `offset`（只在融合后应用）；明确并记录 `score_threshold` 是“每路候选门槛”而非融合后门槛。 |
| F-3 最小 | `src/named_store/read.rs:215-238` | 探测得到候选后若带 filter：按现有 dense 主集合的迭代扩宽思路增大 `ef/k` 重试，达到上限仍不足则退回 exact scan；每次回退记入 `Metrics`。`SpaceAnn::probe` 的深层 filter mask 留到阶段 5。 |
| 回归 | `src/types/query.rs` 测试、`src/named_store_tests.rs` | 增加 DBSF 分数顺序断言、offset 分页断言、选择性 filter 下 ANN 返回数量断言。 |
| 文档 | `README.md`、`README_zh.md`、`docs/issue/storage-comparison-with-qdrant.md` | 修正 named dense ANN 描述；旧对比文档补交叉引用到本次两份文档，保留历史结论不回填。 |

**验收**：`cargo test -p simvec` 全绿；三项 bug 各有会失败的旧版本测试；未过滤 ANN 结果的分数仍由 blob 精确重算，符合 higher-is-better 契约。

**回滚**：按提交回退；本阶段不改磁盘格式，不影响已有 collection。

---

## 阶段 1：查询热路径去重（P-2、C-6）

**目标**：单空间查询只解码目标空间；融合有足够候选预算。

**改动**：

1. 在 `src/storage/point_blobs.rs` 新增零分配的 `named_entry(bytes, index) -> Option<&[u8]>`；`named_entries` 保留给 compaction/patch 等需要全量条目的路径。
2. `src/named_store/read.rs:268-271`：改用 `named_entry`。sparse posting 命中路径在分数已由 posting 给出时**完全跳过 blob 解码**，只检查槽位存活与空间是否存在；`view_for_score` 的 scratch 缓冲区移到候选循环外复用。
3. `src/kind_store/score.rs:160-162`：Cosine 的 query norm 每查询计算一次并沿调用链传入，替代逐候选重算。
4. `src/named_store/read.rs:351-355`：每路融合候选预算改为 `offset + limit` 或可配置的 oversampling（默认至少 `4*limit`），并记录到 `SearchQuery`/fusion 配置；与每路 `score_threshold` 语义分离。
5. `src/types/query.rs:126-130`：并列排序的 tie-break 不再在比较器里反复 `id.to_string()`，改用预计算键或借用比较。

**验收**：新增零分配断言或分配计数测试；`cargo bench -p simvec QUICK=1` 与本机改造前数据对比；fusion 回归测试保持通过。

**依赖**：阶段 0。**回滚**：纯代码改动，可单独回退。

---

## 阶段 2：配置下沉与按空间列式存储（C-1、C-4、P-6、C-2、C-3 的存储部分）

**目标**：每个空间拥有自己的 index/quantization/dtype 配置和物理向量记录；patch 只触碰目标空间；多向量支持 offsets 与原地更新。

**磁盘布局（新 generation 格式，`spaces.json` 版本递增）**：

```text
spaces/<space>/segments/<start>/
    vectors.bin          # dense: 定长槽位；multi: 展平子向量矩阵
    offsets.bin          # multi: 每点 {offset,count,capacity}
    deleted.bin          # 位图
    payloads/            # 与点记录分离
spaces/<space>/postings/ # sparse 倒排（阶段 4 换 v2 格式）
spaces/<space>/ann/      # dense HNSW（阶段 5 改增量维护）
spaces.json              # 每空间 index/quantization/dtype/name->u16 映射，纳入 checksum
```

**改动**：

1. `src/types/config/vectors.rs` / `src/storage/spaces_meta.rs`：每空间增加 `index`、`quantization`、`name→u16` 显式映射；`src/named_store/lifecycle.rs:1078-1108,423-458` 不再写死 `quantization: None`，`152-159` 不再取第一个空间的 index 当全集合配置。混合集合允许 dense 空间有 HNSW，sparse/multi 仍拒绝 ANN/量化。
2. `src/named_store/lifecycle.rs` / `src/kind_store/lifecycle.rs`：`apply_upsert` / `apply_patch` 按空间写各自记录；patch 只重写目标空间并只更新该空间的 posting；旧行式 `points.bin` 在新格式中不再作为权威数据。打开时 `spaces.json` 版本不匹配直接 `CorruptData`（无 legacy 路径）。
3. `src/engine/data.rs:71-81` 与 `src/named_store/write.rs`：实现部分空间 upsert 合并语义——新点必须声明全部空间，已存在点只覆盖传入空间、其余保留；`patch_named` 保留为兼容 API。C ABI 若暴露新语义，按 `AGENTS.md:22` 重新生成头文件并更新五个绑定与 binding matrix。
4. `src/types/point.rs` / `src/kind_store/lifecycle.rs`：Multi 写入改为 offsets 模型，`count <= capacity` 原地覆写，否则追加尾部；沿用 `BufferedOffsets` 式“offset 不越过已持久 vectors 长度”的不变量。
5. `AGENTS.md:26,35`：同批替换存储布局与 ANN 分层描述。

**验收**：

- 混合集合（dense HNSW + sparse + multi）创建/写入/reopen/快照/压实 roundtrip；
- `named_patch_preserves_other_spaces`、`named_patch_reallocates_the_point_and_its_postings` 按新布局重写后仍验证正确；
- 部分 upsert 的未知空间、维度错误在 WAL 之前被拒绝；
- 旧格式目录被明确拒绝，错误信息为 `CorruptData`，不出现静默降级；
- `cargo test --features c_api` 与绑定测试按规范执行。

**依赖**：阶段 1。**回滚**：格式切换属于破坏性变更，回退代码后需用旧版本代码打开旧数据；发布前用独立目录验证。

---

## 阶段 3：过滤索引与后台压实（P-7、P-5、O-1）

**目标**：named/kind 的集合也能用 payload 字段索引与基数估计；更新垃圾能被自动回收；维护状态可见。

**改动**：

1. `src/engine/data.rs:266-278`：放开 named/kind 的 `create_payload_index`/`delete_payload_index`，复用 `src/storage/filter_bitmap.rs` 与 `field_indexes.bin`；`plan_filter` 的结果接入 `src/named_store/read.rs:164-180` 与 `src/kind_store/read.rs:152-169` 的 verdict 缓存，位图按 slot 直接查。
2. `src/engine/maintenance.rs:78-95` 与调度逻辑：named/kind 以“墓碑槽比例 + blob 垃圾字节比例”触发后台压实；复用 dense 的 in-flight 去重与 `generation staging → fsync → publish → switch → WAL truncate` 顺序；posting flush 仍遵循 `AGENTS.md:31` 的顺序。
3. `maintenance_status`：按空间返回持久 lsn、posting 字典来源（磁盘/重建）、ANN trained 状态、blob 垃圾比例；serde 新增字段保持 default 兼容。

**验收**：过滤结果与阶段 2 逐点一致；高选择性过滤下返回数正确；连续更新后 blob 增长趋稳；故障注入矩阵 `tests/fault_injection_test.rs` 不回退。

**依赖**：阶段 2（列式布局）。**回滚**：字段索引是派生态可丢弃重建；压实调度可开关关闭。

---

## 阶段 4：稀疏索引 v2 与规划器（P-3、P-4、C-5）

**目标**：紧凑倒排、datatype 权衡、基于基数的路径选择与 top-k 剪枝。

**改动**：

1. `src/storage/postings.rs`：新 posting 格式带独立格式版本/CRC。每个 term 的头记录 `last_id / ids_len / chunks_count / quantization_params`；id 用 delta + bitpacking 分块，权重支持 f32/f16；`on_disk` 选项用 mmap load；manifest 保存紧凑字典而不是 `HashMap<u32, Vec<Chain>>` 全量常驻。`MAX_CHAINS` 整桶重写改为追加 + 后台合并。
2. 查询规划：`prefer_posting_scan` 扩展为接收 `query_df_sum`、过滤基数估计（阶段 3 提供）与 live count；高选择性过滤走 filtered full-scan，高频词/长 query 走 postings。倒排按 query 权重降序遍历，维护 top-k 上界；Cosine 用预计算 norms 把上界换算为正确尺度；负权重禁用剪枝（与 Qdrant 一致）。
3. `src/types/config/vectors.rs`：稀疏空间增加 `modifier: None | Idf` 与 datatype；IDF 统计在 checkpoint 时固化，重放时使用相同口径。保留 simvec 独有的 sparse Cosine。

**验收**：

- 同一批数据下 posting 路径与 exact 路径 TopK 及分数一致（1e-4 内，沿用 `naive` 基线）；
- 新增规划器单测：高选择性 filter 选择 full-scan、高频词选择 postings；
- 打开/CRC 损坏/manifest lsn 不匹配行为与 `AGENTS.md:28,31` 一致：派生索引丢弃重建，权威文件损坏即 `CorruptData`；
- 本机 `QUICK=1` 基准记录内存/磁盘占用，不与其他机器比较。

**依赖**：阶段 3（基数估计）、阶段 2（新格式）。**回滚**：索引 v2 是派生数据，可回退到阶段 2 的 postings 格式重新构建。

---

## 阶段 5：按空间 ANN 与量化（P-1、F-3 深修、C-3 的 ANN/量化部分）

**目标**：不再每次 checkpoint 全量重建；过滤在图内生效；dense/multi 空间可独立量化。

**改动**：

1. `src/storage/space_ann.rs` / `src/named_store/lifecycle.rs:348-420,460-467`：HNSW 改为增量维护（upsert 插入/删除修复邻域，复用 dense 主集合 heal 策略）；checkpoint 只持久化增量与版本，不再重建整图。删除 `ann/vectors.bin` 与 blob 的双重权威存储争议：向量留在列式 `vectors.bin`，ANN 只存图与版本。
2. `src/named_store/read.rs:215-238`：带 filter 时把过滤上下文传入图遍历（或至少按阶段 0 的扩宽策略达到可证明的候选量）；每空间支持用户 `ef_search`，保留 `reject_exact_query_controls` 对真正不支持的空间的拒绝。
3. `src/types/config/vectors.rs` / `src/storage/spaces_meta.rs`：按空间量化配置生效；先做 dense 的 scalar/binary（保证 rescore 使用精确向量、higher-is-better 契约不变），再评估 multi 的量化 MaxSim。IVF 暂不扩展到 named 空间（沿用 `AGENTS.md:35` 的范围选择）。
4. Multi ANN：在图构建器上接入 MaxSim 作为边权，图节点为点级（对齐 Qdrant 的点级建图），不做每个子向量建点。

**验收**：ANN 召回测试（与 exact 对照）、过滤 ANN 返回数量测试、量化 rescore 后分数与精确分数对比；`naive` 内核 1e-4 基线不回退；checkpoint 耗时本机前后对比。

**依赖**：阶段 2（列式布局）、阶段 3（过滤）。**回滚**：ANN/量化均为派生文件，删除后回退 exact scan，不影响权威数据。

---

## 阶段 6：文档、绑定与运维收尾（D-3、C-2 的绑定部分）

**目标**：所有对外描述与实现一致，绑定矩阵覆盖新 API。

**改动**：在对应阶段提交中已同步的部分做一次总检查：`AGENTS.md`（布局、命令、边界、gotchas）、`README.md`/`README_zh.md`、`docs/binding-matrix.md`、`include/simvec.h`、`docs/analysis/*` 的验收结论。若新增了公开 API，按 `AGENTS.md:22-23` 完成头文件生成与绑定测试。旧 `docs/issue/storage-comparison-with-qdrant.md` 保持历史原文 + 交叉引用。

**验收**：`cargo test -p simvec`、`cargo build --features c_api`、`sh scripts/build-cli.sh` 与 `cargo test --manifest-path cli/Cargo.toml --target-dir target` 全绿；文档中不再出现“named dense 只走 exact scan”。

---

## 问题 ID → 阶段映射

| 阶段 | 覆盖问题 |
| --- | --- |
| 0 | F-1、F-2、F-3（最小）、D-1、D-2 |
| 1 | P-2、C-6 |
| 2 | C-1、C-4、P-6、C-2、C-3（存储部分） |
| 3 | P-7、P-5、O-1 |
| 4 | P-3、P-4、C-5 |
| 5 | P-1、F-3（深修）、C-3（ANN/量化）、C-1（量化生效） |
| 6 | D-3、绑定与文档总检 |

## 明确不做

- 集群能力：shard 副本、Raft、WAL delta、远端对象存储（本地库范围外）。
- 为 named 空间引入 IVF 或量化以外的第二套 ANN（当前只保留 HNSW；IVF 维持单空间范围）。
- 引入旧格式读取兼容分支；当前阶段直接拒绝旧 generation。
- 用 `QUICK=1` 与全量 benchmark 或跨机器数字作性能结论。
- 改动 `generation.bin` 单一提交点、单写者 `flock`、发布后 poison 的恢复语义。
