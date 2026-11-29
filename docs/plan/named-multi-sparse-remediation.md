# 命名向量 / 多向量 / 稀疏向量：分阶段修改方案

本方案按 `docs/analysis/named-multi-sparse-issue-list.md` 的问题 ID 排期。分析依据见 `docs/analysis/named-multi-sparse-comparison.md`；对照基线为 Qdrant `23065a0`（v1.20.2）。

## 实施状态（复核基线 `be27483`，2026-11-29）

> 逐项结论以**代码**为唯一事实源。本版逐条读码取证，并在本机跑全量测试：`cargo test --offline --ignore-rust-version -p simvec` → **479 lib + 118 集成，0 failed**；`cargo build --offline --ignore-rust-version --features c_api` 通过且 `include/simvec.h` 无 diff（仓库要求 rustc ≥ 1.97，本机 1.93，故加该开关；发版仍应按 `AGENTS.md:7` 用满足版本的工具链复核）。本轮完成 A–E 五个切片后重跑；CLI 5+2+4 亦全绿。**该行是 A–E 轮的基线数字，F–H 收尾后为 492 lib + 130 集成，见下一段。**
>
> 逐条状态见 `docs/analysis/named-multi-sparse-issue-list.md` 的"落地状态总表"；本文件只做阶段级汇总与剩余排期。
>
> **F/G/H 收尾（基线 `313d374`）**：F（named/kind 放行 `Range`）、G-0/G-1（`VectorAccess::distance_between` + build/heal 节点级零分配）、G-2（压实沿 `old_to_new` 迁移图拓扑）、H（压实拆 plan/stage/publish，stage 期间读不被阻塞）均已落地。全量 `cargo test -p simvec` → **492 lib + 22 个集成文件 130 通过（另 2 例按设计 `#[ignore]`），0 failed**；`--features c_api` 通过且 `include/simvec.h` 无 diff；CLI 5+2+4 全绿。逐提交差异与偏差取舍见 `docs/plan/named-multi-sparse-fgh-execution.md`。
>
> 注：`docs/plan/design/06-observability-and-consistency.md:9,66` 与 `docs/plan/remaining-work-plan.md:39,121` 中"remediation `:8,11`"的行号引用是上一轮的历史记录，已随本节重写失效；其语义（F-3 曾误记为已落地）已由本节与状态表覆盖，行号不再维护。

| 阶段 | 覆盖问题 | 状态 | 证据 | 残余 |
| --- | --- | --- | --- | --- |
| 0 正确性与护栏 | F-1、F-2、F-3、D-1、D-2 | ☑ 全部兑现 | `src/types/query.rs:113-126`；`src/named_store/read.rs:307-370,531-549`；`tests/named_filtered_ann_test.rs`；`README.md:76`；`docs/issue/storage-comparison-with-qdrant.md:7` | F-3 采用"上层扩宽 + exact 回退"，图内过滤仍缺（D10） |
| 1 热路径去重 | P-2、C-6 | ☑ 兑现（换了实现路径） | 列式后只开目标列（`src/named_store.rs:316`、`read.rs:373-380`）；每路预算 `max(4*limit, limit+offset)`（`read.rs:531-537`）；`named_entry` 降级为 `dead_code` | — |
| 2 配置下沉 + 列式 | C-1、C-4、P-6、C-2、C-3（存储） | ☑ 兑现 | `spaces.json` v2 + `space_order` + checksum（`src/storage/spaces_meta.rs`）；每空间列式 `points.bin`；`MultiArena` + `arena_slots`；部分 upsert；**per-space 量化生效**（`src/storage/space_quant.rs`，`tests/named_quantized_ann_test.rs`） | P-6 patch 仍新槽（可接受：新槽=新版本，见 C-2） |
| 3 过滤索引 + 后台压实 + 观测 | P-7、P-5、O-1 | ☑ 兑现 | 字段索引三态分派（`src/engine/data.rs`）；后台压实（`NamedStore::needs_compaction`、`src/engine/maintenance.rs`）；`SpaceStatus` 增 `ann_needs_rebuild`/`ann_dirty`/`quantization`/`blob_garbage_bytes`/`blob_garbage_ratio`（`src/types/info.rs`），Multi arena 字节级垃圾（`src/storage/multi_arena.rs`）；`tests/maintenance_status_test.rs` 7 例 | 无 |
| 4 稀疏 v2 + 规划器 | P-3、P-4、C-5 | ☑ 兑现（两项明确不做） | v2 + CRC + bitpack + f32/f16（`postings.rs`）；Σdf + 基数规划器与**多词剪枝**（`kind_store/score.rs`，k 路归并 + 全局上界）；IDF/datatype（`config/vectors.rs`）；df 剔除墓碑（`flush_checkpoint`）；写路径不再整桶重写，改为 checkpoint 合并（`merge_chains`） | 字典 mmap 按需查找、流式游标（§"明确不做"，有取舍理由） |
| 5 按空间 ANN/量化 | P-1、F-3 深修、C-3（ANN/量化） | ☑ 兑现 | 删除 `ann/vectors.bin`；`VectorAccess` + `distance_to` 零分配打分；写路径增量 insert/heal；`ef` 解冻；**checkpoint 增量持久化**（槽位集哈希 + `rows.bin` sidecar，只有「行被旁路改动 / 增长 >25%」才重建）；**per-space 量化遍历**（`HnswQuantCtx`，候选仍精确 rescore） | 图内过滤未做（D10，ADR 决策） |
| 6 文档/绑定/运维收尾 | D-3、C-2 绑定部分 | ☑ 兑现 | `AGENTS.md` 已更新（含具名量化与增量持久化）；`README.md`/`README_zh.md` 压实与量化描述同步；`docs/binding-matrix.md` 计数 58 + 命名向量行 + Java/R 缺口如实登记；C ABI 无变更（头文件无 diff） | Java/R 绑定仍未封装 `update_named_vectors`（绑定层缺口，已登记，非本轮范围） |

**已按 ADR 收敛/不做**（不是遗漏，见 `docs/plan/remaining-work-plan.md §2.2`、`docs/plan/ann-authoritative-vectors-design.md §7`、`docs/plan/typed-decoding-and-followups.md §1`）：图内过滤 D10、Multi 点级 ANN D12、Multi 量化 D13、per-space ACK 水位 D17、段级压实（被 `PayloadStore::put_at` 原地写阻塞，`AGENTS.md:34`）。D15（压实读不中断）曾列在本清单，现已按 A14 落地，移出。

## 排期原则

1. **先修错，再提速，再扩能力**：F 类 bug 不进入后续重构；性能改动不依赖未落地的格式重构。
2. **格式切换只做一次**：阶段 2 把空间配置下沉并改为按空间列式存储，顺带完成空间索引持久化；后续阶段在这套布局上加索引与量化，不再二次搬迁数据。
3. **不引入 legacy 读路径**：当前处于版本 1、无向后兼容的开发阶段（`AGENTS.md:26-28`，`docs/plan/long-term/versioning-and-migration.md`）。阶段 2/4 的磁盘格式变更以 `spaces.json` 格式版本递增表示，旧 generation 直接拒绝；不写“读旧格式再转换”的兼容分支。
4. **每个阶段自带回归**：`cargo test -p simvec`；涉及 C ABI 时按 `AGENTS.md:7,22-23` 先 `--features c_api` 构建、重新生成并提交 `include/simvec.h`、同步 `docs/binding-matrix.md` 与绑定测试；CLI 仍只依赖公开 API。
5. **benchmark 只做本机前后对比**：`QUICK=1` 冒烟 vs 全量、跨机器数字不可比（`AGENTS.md:10`）。

## 剩余任务

> 逐项的执行细节（改哪个符号、为什么、如何验收、如何回退）在 `docs/plan/named-multi-sparse-task-list.md`；本节只留状态与顺序。

### 已完成（A–E，本轮）

| 切片 | 覆盖问题 | 结果 | 证据 |
| --- | --- | --- | --- |
| A 文档收尾 | D-3 残项 / D-4 / D-5 | ☑ | `README*.md` 压实描述；`docs/binding-matrix.md`（58 计数、命名向量行、Java/R 缺口如实登记） |
| B 可观测性 | O-1 残项 / O-2 / D16 | ☑ | `SpaceStatus` 五个新字段；`MultiArena::garbage_bytes`；`tests/maintenance_status_test.rs` 7 例 |
| C 稀疏残余 | P-4 / P-3 | ☑ | 多词剪枝（k 路归并 + 全局上界）、df 剔除墓碑、写路径不再整桶重写（checkpoint 合并）；单测 12 例 |
| D per-space 量化 | C-1 残项 / D13 | ☑ | `src/storage/space_quant.rs` + `QuantStore::rebuild_from_access` + 量化遍历；`tests/named_quantized_ann_test.rs` 4 例 |
| E checkpoint 增量持久化 | P-1 | ☑ | 槽位集哈希 + `rows.bin` sidecar + `mark_needs_rebuild`；单测 4 例（图和 Arc 指针在 checkpoint 后不变） |

验证（A–E 轮）：`cargo test --offline --ignore-rust-version -p simvec` → **479 lib + 118 集成，0 failed**；`--features c_api` 通过且 `include/simvec.h` 无 diff；CLI 5+2+4 全绿。F–H 轮收尾：492 lib + 130 集成（22 个文件，另 2 例 `#[ignore]`）、CLI 5+2+4，全绿。

### 本轮已完成（F–H，基线 `313d374`）

> 下面三节保留当时的方案与验收口径，末尾各加"落地情况"。与方案的偏差（`adopt_remapped` 拆分、图修复内移、`rebuild_ann` 靠哈希短路、`PlanPoint` 未采用）见 `docs/plan/named-multi-sparse-fgh-execution.md §6`。

#### R-F named/kind 的 Range 搜索（C-7）

- **改动**：放开 `src/types/query.rs:484-497` 对 `SearchMode::Range` 的拒绝，在 named/kind 的候选循环里按 radius 过滤（分数已由 exact/ANN 路径给出）；`nprobe` 仍拒绝（无 IVF）。
- **验收**：新增集成测试——named dense/sparse/multi 各一例，Range 结果 = “所有分数 ≥ 阈值”的精确集合（与 TopK 路径同源）；`SearchMode::TopK` 仍按现行为处理。
- **依赖**：无。**回滚**：纯逻辑。
- **落地情况（`0bb47d1`）**：☑ 只改白名单——候选循环未动，因为阈值过滤与 `offset+limit` 截断本来就在打分之后；额外挡住非有限 `radius`。`tests/named_range_search_test.rs` 10 例（含 kind、filter+offset、上限回退、dense 一致性、TopK 仍拒绝）。

#### R-G typed build/heal 零分配与图迁移（F1 / F2）

- **改动**：①`build.rs`/`heal.rs` 的向量间距离改走 `distance_between(slot_a, slot_b, metric)` + 双 thread-local scratch（`typed-decoding-and-followups.md §4 F1`）；②compaction 时用 `old_to_new` 映射迁移图拓扑，避免全量 build（同文 §4 F2，参考 `graph_layers_healer.rs`）。
- **验收**：typed dtype 空间的 checkpoint 重建分配次数下降（测试内计数或 `QUICK=1` 自比）；compaction 后召回不降；图文件仍为派生数据。
- **落地情况（`db7ab5d` + `70b1db7` + `f8d4ecb`）**：☑ F1 由 `VectorAccess::{has_vector, distance_between}` 兑现，build/heal 的候选侧不再 `get()`；顺带修掉 `rebuild_ann` 用 `get().is_some()` 判存在导致的每节点白解码。F2 由新 `src/index/hnsw/remap.rs`（沿 `old_to_new` 迁移 + 地面层二跳重选）与 `SpaceAnn::{remap_into, adopt_remapped}` 兑现，`GRAPH_BUILDS == 0` 即证明未重建；迁移被拒时回退 `rebuild_from_access`。证据：`typed_build_decode_count_is_linear_in_nodes`、`typed_heal_decodes_once_per_peer`、`compaction_remaps_graph_instead_of_rebuilding`、`remapped_graph_keeps_recall_after_compaction`、`tests/named_ann_compaction_test.rs`。

#### R-H 压实读不中断（D15）

- **改动**：按 `design/05` 与 `remaining-work-plan.md §2.3` 的保守收敛，先做“短 gate + 现有 stage/publish”的读路径改造试点（`inner` 七状态 Arc 化 → `NamedServing` ArcSwap 快照），或在 `design/05 §4.1` 的完整方案上出 ADR 后实施。
- **验收**：压实期间并发查询 P99 不出现秒级阻塞（本机自比，不做跨机结论）；poison 语义、WAL 截断顺序不变。
- **依赖**：R-E（图增量后压实重建成本下降，收益才明显）。**风险**：`Inner` 大规模重构，独立提交 + 独立回滚。
- **落地情况（`313d374`）**：☑ 按"保守收敛"路线落地，未做 `Inner` 七状态 Arc 化——`compact` 拆成 plan（持 `gate`+`inner`，只复制槽表）/ stage（只持 `gate`，读继续由旧代服务）/ publish（重取 `inner`，O(1) 句柄切换，先 `drop(inner)` 再截断 WAL 与回收旧代）；payload 索引与图迁移都挪进 stage，加 `PlanGuard` 校验 `live_count`/`next_lsn`，并给 `create_payload_index`/`delete_payload_index` 补 `gate`。证据：`reads_are_served_while_compaction_stages`、`compaction_publish_is_short`、`payload_index_definition_survives_concurrent_compaction`、`concurrent_reads_and_writes_during_compaction_stay_consistent`、`tests/named_compaction_crash_test.rs`（`named_compaction_staged` 故障点）。

### 不排期（决策不做）

Multi 点级 ANN（D12）、Multi 量化（D13，需先有 benchmark 门槛证据）、per-space ACK 水位（D17）、段级压实（被 `PayloadStore::put_at` 原地写阻塞）、集群能力。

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

**落地情况（`be27483`）**：☑ 全部兑现。F-1（`src/types/query.rs:113-126`）、F-2（`src/named_store/read.rs:531-549`）、F-3（`read.rs:307-370`，方案 A：ef/k 抬升 ≤3 轮后 exact 回退）、D-1（`README.md:76`）、D-2（`docs/issue/storage-comparison-with-qdrant.md:7`）；回归 `src/named_store_tests.rs:880,903`、`tests/named_filtered_ann_test.rs`。**未含**图内过滤（D10 决策后置）。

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

**落地情况（`be27483`）**：☑ 兑现，但实现路径与本节原文不同——列式化后热路径只开目标列（`src/named_store.rs:316`、`src/named_store/read.rs:373-380`），sparse posting 命中不再解码 blob，`named_entry` 已降级为 `#[allow(dead_code)]`；C-6 每路预算为 `max(4*limit, limit+offset)`（`read.rs:531-537`）。

---

## 阶段 2：配置下沉与按空间列式存储（C-1、C-4、P-6、C-2、C-3 的存储部分）

**目标**：每个空间拥有自己的 index/quantization/dtype 配置和物理向量记录；patch 只触碰目标空间；多向量支持 offsets 与原地更新。

**磁盘布局（新 generation 格式，`spaces.json` 版本递增）**：

```text
spaces/<space>/segments/<start>/
    points.bin           # 实际落地名（本方案原文写作 vectors.bin）：dense 定长槽位 / sparse 编码记录
    offsets.bin          # multi 不在列内：见下方 arena/
    deleted.bin          # 位图
    payloads/            # 与点记录分离
spaces/<space>/arena/    # multi: vectors.bin 扁平子向量 + offsets.bin {offset,count,capacity}
spaces/<space>/postings/ # sparse 倒排（阶段 4 换 v2 格式）
spaces/<space>/ann/      # dense HNSW（阶段 5 改增量维护；已无 vectors.bin）
spaces.json              # 每空间 index/quantization/dtype/name->u16 映射，纳入 checksum
```

> 落地时 schema 与本节草图的差异：点记录文件名为 `points.bin`（`src/named_store/lifecycle.rs:26`），Multi 向量独立在 `spaces/<space>/arena/`（`src/storage/multi_arena.rs`），不在列文件内。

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

**落地情况（`be27483` + 本轮 A–E）**：☑ 存储部分兑现且量化已生效。`spaces.json` v2（per-space `index`/`quantization`/`dtype` + `space_order` + checksum，`src/storage/spaces_meta.rs`）、列式 `points.bin`（`src/named_store.rs`）、`MultiArena` + `arena_slots`、部分 upsert 合并语义均已完成；per-space 量化由 `src/storage/space_quant.rs` 落地（`spaces/<space>/quant/`，只用于图遍历，分数始终由权威 blob 重算，缺/短/损坏文件降级为精确遍历），Product 对 named 明确 `InvalidConfig`。**残余**：patch 仍分配新槽并重倒排全部稀疏空间（`src/named_store/lifecycle.rs`），见 P-6 残余。

---

## 阶段 3：过滤索引与后台压实（P-7、P-5、O-1）

**目标**：named/kind 的集合也能用 payload 字段索引与基数估计；更新垃圾能被自动回收；维护状态可见。

**改动**：

1. `src/engine/data.rs:266-278`：放开 named/kind 的 `create_payload_index`/`delete_payload_index`，复用 `src/storage/filter_bitmap.rs` 与 `field_indexes.bin`；`plan_filter` 的结果接入 `src/named_store/read.rs:164-180` 与 `src/kind_store/read.rs:152-169` 的 verdict 缓存，位图按 slot 直接查。
2. `src/engine/maintenance.rs:78-95` 与调度逻辑：named/kind 以“墓碑槽比例 + blob 垃圾字节比例”触发后台压实；复用 dense 的 in-flight 去重与 `generation staging → fsync → publish → switch → WAL truncate` 顺序；posting flush 仍遵循 `AGENTS.md:31` 的顺序。
3. `maintenance_status`：按空间返回持久 lsn、posting 字典来源（磁盘/重建）、ANN trained 状态、blob 垃圾比例；serde 新增字段保持 default 兼容。

**验收**：过滤结果与阶段 2 逐点一致；高选择性过滤下返回数正确；连续更新后 blob 增长趋稳；故障注入矩阵 `tests/fault_injection_test.rs` 不回退。

**依赖**：阶段 2（列式布局）。**回滚**：字段索引是派生态可丢弃重建；压实调度可开关关闭。

**落地情况（`be27483` + 本轮 A–E）**：☑ P-7、P-5、O-1 全部兑现。字段索引三态分派（`src/engine/data.rs:326-358`，`tests/named_kind_field_index_test.rs`）、后台压实（`needs_compaction` + `src/engine/maintenance.rs`，`tests/background_compaction_test.rs`）、`by_space` 状态已完成；本轮补上 `ann_trained`/`ann_needs_rebuild`/`ann_dirty`/`quantization`/`garbage_ratio`/`blob_garbage_bytes`/`blob_garbage_ratio`/`live_count`（全部 `serde(default)`）与 `MultiArena::garbage_bytes`（含重开恢复），`tests/maintenance_status_test.rs` 扩到 7 例。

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

**落地情况（`be27483` + 本轮 A–E）**：☑ 主体兑现且写路径残余已清。v2 格式 + CRC/manifest 绑定 lsn（`src/storage/postings.rs`）、delta-bitpack、f32/f16 权重、Σdf + 基数阈值 5000 的规划器、**多 term + Dot + 非负权重的 k 路归并全局上界剪枝**（`src/kind_store/score.rs`）、`SparseModifier::Idf` + `datatype` 已完成；写路径彻底 append-only（`MAX_CHAINS` 删除，整桶重写移到 `flush_checkpoint` 的 `merge_chains`），df 剔除墓碑（`refresh_doc_freq_with`）。回归：`repeated_flushes_collapse_into_one_record_per_term`、`live_predicate_excludes_tombstoned_slots_from_document_frequency`、`pruned_multiterm_dot_matches_exact` 等。**残余**：`on_disk`/lazy 字典、per-posting 量化参数、`cursor` 流式化（热词 O(df) 物化排序）——均未排期，理由见 `docs/plan/named-multi-sparse-task-list.md §7`。

---

## 阶段 5：按空间 ANN 与量化（P-1、F-3 深修、C-3 的 ANN/量化部分）

**目标**：不再每次 checkpoint 全量重建；过滤在图内生效；dense/multi 空间可独立量化。

**改动**：

1. `src/storage/space_ann.rs` / `src/named_store/lifecycle.rs:348-420,460-467`：HNSW 改为增量维护（upsert 插入/删除修复邻域，复用 dense 主集合 heal 策略）；checkpoint 只持久化增量与版本，不再重建整图。删除 `ann/vectors.bin` 与 blob 的双重权威存储争议：向量留在列式 `points.bin`，ANN 只存图与版本。
2. `src/named_store/read.rs:215-238`：带 filter 时把过滤上下文传入图遍历（或至少按阶段 0 的扩宽策略达到可证明的候选量）；每空间支持用户 `ef_search`，保留 `reject_exact_query_controls` 对真正不支持的空间的拒绝。
3. `src/types/config/vectors.rs` / `src/storage/spaces_meta.rs`：按空间量化配置生效；先做 dense 的 scalar/binary（保证 rescore 使用精确向量、higher-is-better 契约不变），再评估 multi 的量化 MaxSim。IVF 暂不扩展到 named 空间（沿用 `AGENTS.md:35` 的范围选择）。
4. Multi ANN：在图构建器上接入 MaxSim 作为边权，图节点为点级（对齐 Qdrant 的点级建图），不做每个子向量建点。

**验收**：ANN 召回测试（与 exact 对照）、过滤 ANN 返回数量测试、量化 rescore 后分数与精确分数对比；`naive` 内核 1e-4 基线不回退；checkpoint 耗时本机前后对比。

**依赖**：阶段 2（列式布局）、阶段 3（过滤）。**回滚**：ANN/量化均为派生文件，删除后回退 exact scan，不影响权威数据。

**落地情况（`be27483` + 本轮 A–E）**：☑ ANN 与量化主体兑现。已删除 `ann/vectors.bin` 双份存储；新增 `VectorAccess: Sync` 与 typed 零分配 `distance_to`；写路径增量 insert/heal + checkpoint 增量持久化（槽位集哈希 `slots_hash` + `rows.bin` sidecar，图与 `Arc` 指针在 checkpoint 后不变）；per-space 量化生效（`src/storage/space_quant.rs` + `QuantStore::rebuild_from_access`，`tests/named_quantized_ann_test.rs` 4 例）；`ef` 解冻。**残余**：图内过滤未做（D10，现为上层扩宽 + exact 回退）；Multi 点级 ANN/量化按 D12/D13 不做；typed build/heal 的零分配与压实图迁移见 R-G。

---

## 阶段 6：文档、绑定与运维收尾（D-3、C-2 的绑定部分）

**目标**：所有对外描述与实现一致，绑定矩阵覆盖新 API。

**改动**：在对应阶段提交中已同步的部分做一次总检查：`AGENTS.md`（布局、命令、边界、gotchas）、`README.md`/`README_zh.md`、`docs/binding-matrix.md`、`include/simvec.h`、`docs/analysis/*` 的验收结论。若新增了公开 API，按 `AGENTS.md:22-23` 完成头文件生成与绑定测试。旧 `docs/issue/storage-comparison-with-qdrant.md` 保持历史原文 + 交叉引用。

**验收**：`cargo test -p simvec`、`cargo build --features c_api`、`sh scripts/build-cli.sh` 与 `cargo test --manifest-path cli/Cargo.toml --target-dir target` 全绿；文档中不再出现“named dense 只走 exact scan”。

**落地情况（`be27483` + 本轮 A–E）**：☑ 兑现。`AGENTS.md` 已替换旧描述并补上 per-space 量化落地细节；`include/simvec.h` 含 `simvec_update_named_vectors` 且五端封装，`--features c_api` 构建后头文件无 diff；`README.md`/`README_zh.md` 的压实与量化描述已更正；`docs/binding-matrix.md` 计数改为 58 并补齐命名向量行，Java/R 的缺口如实登记。

---

## 问题 ID → 阶段映射

| 阶段 | 覆盖问题 | 状态（A–H 后） |
| --- | --- | --- |
| 0 | F-1、F-2、F-3（最小）、D-1、D-2 | ☑ 全部兑现 |
| 1 | P-2、C-6 | ☑ 兑现 |
| 2 | C-1、C-4、P-6、C-2、C-3（存储部分） | ☑ C-4/C-2/C-3（存储）/C-1（含量化生效）兑现；P-6 仅余“不重倒排稀疏空间” |
| 3 | P-7、P-5、O-1 | ☑ 全部兑现 |
| 4 | P-3、P-4、C-5 | ☑ 兑现；余 `on_disk` 字典与 `cursor` 流式化（未排期） |
| 5 | P-1、F-3（深修）、C-3（ANN/量化）、C-1（量化生效） | ☑ P-1/C-1（量化）兑现；R-G（`distance_between` + 拓扑迁移）、R-H（plan/stage/publish）已补齐；D10 图内过滤仍按 ADR 不做 |
| 6 | D-3、绑定与文档总检 | ☑ 兑现（含 D-4、D-5） |
| 剩余切片 | R-F / R-G / R-H | ☑ 全部落地（基线 `313d374`），C-7 关闭 |
| 未排期残余 | P-3 字典 `on_disk` / `cursor` 流式化、P-4 per-posting 量化参数、P-6 稀疏空间按 id 寻址（避免重倒排） | ☐ 未排期（均有取舍理由，见各条"残余"列） |

## 明确不做

- 集群能力：shard 副本、Raft、WAL delta、远端对象存储（本地库范围外）。
- 为 named 空间引入 IVF 或量化以外的第二套 ANN（当前只保留 HNSW；IVF 维持单空间范围）。
- 引入旧格式读取兼容分支；当前阶段直接拒绝旧 generation。
- 用 `QUICK=1` 与全量 benchmark 或跨机器数字作性能结论。
- 改动 `generation.bin` 单一提交点、单写者 `flock`、发布后 poison 的恢复语义。
- **Multi 点级 ANN（D12）**：成本门槛未达且无 benchmark 证据；图节点为点级会改变 MaxSim 的边权语义，重开需先出 ADR。
- **Multi 量化（D13）**：需新量化文件格式 + versioning 评审 + 规模/召回/cost 证据；`typed-decoding-and-followups.md §4` 已列为门槛后项。
- **图内过滤（D10）**：以"上层扩宽 + exact 回退"替代（F-3 方案 A），保留 `AnnContext` 扩展点。
- **per-space ACK 水位（D17）**：首版按 generation lsn 一刀切，`by_space` 只做展示。
- **段级压实**：被 `PayloadStore::put_at` 原地写阻塞（`AGENTS.md:34`），需先解决 payload 不可变性。
