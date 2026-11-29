# 命名向量 / 多向量 / 稀疏向量：问题清单与任务输入

本文是 `docs/analysis/named-multi-sparse-comparison.md` 的执行输入。每条问题带证据、影响和可验收标准；分阶段落地顺序见 `docs/plan/named-multi-sparse-remediation.md`。

> **实施进展（本文保留基线证据与行号，不回填；当前状态见 §"落地状态总表"）：** 逐项落地状态以代码为唯一事实源。本版于 `be27483`（2026-11-29）逐条复核并跑通全量测试，随后在同一基线上完成 A–E 五个切片（文档收尾、可观测性、稀疏残余、per-space 量化、checkpoint 增量持久化），结果集中在下方"落地状态总表"；每条问题的验收标准保持原样，作为残余工作的判定依据（历史教训：旧版本曾误记 F-3 已做最小修复，实际长期未兑现，现已真正实现）。查询入口：`docs/plan/named-multi-sparse-task-list.md`、`docs/plan/named-multi-sparse-status-audit.md`、`docs/plan/design/README.md`、`docs/plan/remaining-work-plan.md`、`docs/plan/named-multi-sparse-remediation.md`。

基线：simvec `57fc0cf`（问题取证基线）/ 复核基线 `be27483`（当前 HEAD）/ Qdrant `23065a0`（v1.20.2）。证据 `src/…:行号` 为 simvec，`lib/…:行号` 为 Qdrant；补录的残余条目行号以 `be27483` 为准。

## 严重级别

| 级别 | 含义 |
| --- | --- |
| F | 功能性 bug：在合法 API 调用下产生错误结果，必须优先修 |
| P | 性能/容量问题：功能正确但成本随数据或更新次数失控 |
| C | 能力差距：对照 Qdrant 缺失的一等公民能力，影响适用面 |
| O | 运维/可观测性问题 |
| D | 文档漂移 |

## 落地状态总表（复核基线 `be27483`，2026-11-29 本轮 A–E 后已回填）

状态图例：☑ 已兑现（按本文原验收标准） / ◐ 部分兑现（有明确残余） / ☐ 未做 / ⛔ 决策不做（有 ADR）。复核方式：逐条读代码 + `cargo test --offline --ignore-rust-version -p simvec`（F–H 收尾实测 **492 lib + 22 个集成文件 130 通过（另 2 例按设计 `#[ignore]`），0 failed**；`--features c_api` 通过且 `include/simvec.h` 无 diff）。本轮改动明细见 `docs/plan/named-multi-sparse-task-list.md`。

| ID | 状态 | 证据（`be27483`） | 残余验收缺口 |
| --- | --- | --- | --- |
| F-1 | ☑ | `src/types/query.rs:113-126`（`contribution = weight * result.score`）；回归 `src/named_store_tests.rs:880` | — |
| F-2 | ☑ | `src/named_store/read.rs:531-549`（每路 `offset=None`，融合后 skip 一次）；回归 `src/named_store_tests.rs:903` | — |
| F-3 | ☑ | `src/named_store/read.rs:307-370`（ef/k 抬升 ≤3 轮 → exact 回退 → `SearchRetry::EfDoubling`）；`tests/named_filtered_ann_test.rs`（3 测试） | 采用方案 A（上层扩宽），图内过滤仍未做 → D10 |
| P-1 | ☑ | 双份向量已删（`src/storage/space_ann.rs`，无 `ann/vectors.bin`）；写路径增量 `src/named_store/write.rs`；checkpoint 只做增量持久化——槽位集哈希（`slots_hash`，插入/删除 O(1) 前进）+ `rows.bin` sidecar（`save_topology`，先图后 sidecar）+ WAL 回放 `mark_needs_rebuild`，拓扑与 `Arc` 指针在 checkpoint 后不变 | —（压缩编解码语义残留见 R-G） |
| P-2 | ☑ | 列式 `src/named_store.rs:52-60,316`；单次列借用 `src/named_store/read.rs:373-380`；posting 命中路径不再解码 blob | —（`named_entry` 已降级为 `dead_code`） |
| P-3 | ☑ | 规划器改为 Σdf + 过滤基数上界（`src/kind_store/score.rs`）；Dot + 非负权重下**多 term** k 路归并 + 全局上界剪枝（`sparse_candidate_scores_pruned`）；回归 `pruned_multiterm_dot_matches_exact` / `pruned_multiterm_respects_filter` / `pruned_disables_itself_for_negative_weights` | `Postings::cursor` 仍物化并按 slot 排序（热词 O(df) 分配），未排期；Cosine / 负权重仍回退全量累加 |
| P-4 | ☑ | v2 格式 + CRC/manifest 绑定 lsn；delta-bitpack；f32/f16 权重；写路径彻底 append-only（删 `MAX_CHAINS`），整桶重写移到 `flush_checkpoint` 的 `merge_chains`；df 剔除墓碑（`refresh_doc_freq_with` / `refresh_doc_freq_live`）；回归 `repeated_flushes_collapse_into_one_record_per_term` / `live_predicate_excludes_tombstoned_slots_from_document_frequency` | 字典仍全量常驻（`on_disk`/lazy 未做，未排期）；per-posting 量化参数未做 |
| P-5 | ☑ | `needs_compaction`（`src/named_store/read.rs:70-77`）；worker 三态分派 + sweep（`src/engine/maintenance.rs:254-271,410-417`）；`tests/background_compaction_test.rs`（3 测试） | 读不中断（D15）已随 plan/stage/publish 落地：`reads_are_served_while_compaction_stages`、`compaction_publish_is_short`、`concurrent_reads_and_writes_during_compaction_stay_consistent`、`named_compaction_crash_test.rs`；字节级垃圾比（D16）见 O-2 |
| P-6 | ◐ | 列式后只重写目标空间列（`src/named_store/lifecycle.rs:1120-1140`） | patch 仍分配新槽（`:1119`）并**重倒排全部稀疏空间**（`:1141-1150`，slot 寻址所限）；`named_patch_*` 语义测试按新布局保留 |
| P-7 | ☑ | `src/engine/data.rs:326-358` 三态分派；`tests/named_kind_field_index_test.rs`（5 测试） | 基数只做精确上界（D3 决策不做近似 + `explain`） |
| C-1 | ☑ | 每空间 `index`/`quantization`/`dtype`（`src/types/config/vectors.rs`）；`spaces.json` v2 + checksum；**per-space 量化已生效**：`src/storage/space_quant.rs`（`spaces/<space>/quant/{quant.bin,quant_meta.bin}`）+ `QuantStore::rebuild_from_access` + 量化遍历 + 候选精确 rescore；`tests/named_quantized_ann_test.rs`（4 测试） | per-query 覆盖仍按设计拒绝；Product 对 named 明确 `InvalidConfig`；D13 的 Multi 量化仍 ⛔ |
| C-2 | ☑ | 部分空间 upsert 合并语义（`src/named_store/write.rs:268-275`、`lifecycle.rs:1022-1075`：未声明空间 blob 原样保留，sparse posting 重绑新槽）；C ABI 已暴露 `simvec_update_named_vectors` | 未声明空间虽不重写向量，但 slot 迁移仍要重绑其 posting（与 P-6 同源） |
| C-3 | ◐ | `MultiArena`（`src/storage/multi_arena.rs`）+ `arena_slots` 解耦（`src/named_store.rs:58-61`）；Cosine query norm 单例（`src/kind_store/score.rs:436-463`） | 点级 ANN ⛔（D12）；Multi 量化 ⛔（D13）；Multi 仍全表 MaxSim，无 offsets 定位/预取 |
| C-4 | ☑ | `spaces.json` v2 `space_order` 持久化并纳入 checksum（`src/storage/spaces_meta.rs:42-68`） | — |
| C-5 | ☑ | `SparseModifier::{None,Idf}` + `datatype`（`src/types/config/vectors.rs`）；`apply_idf_weights`（`src/kind_store/score.rs`）；df 已剔除墓碑——checkpoint 用 live 谓词刷新，空 live 集直接归零，IDF 不再因墓碑虚高 | — |
| C-6 | ☑ | 每路预算 `max(4*limit, limit+offset)`（`src/named_store/read.rs:531-537`） | — |
| O-1 | ☑ | `SpaceStatus` + `by_space`；新增 `ann_trained`/`ann_needs_rebuild`/`ann_dirty`/`quantization`/`garbage_ratio`/`blob_garbage_bytes`/`blob_garbage_ratio`/`live_count`（全部 `serde(default)` 保持向前兼容）；`MultiArena::garbage_bytes` 在 `put` 增长时累加、重开时按 offsets 重算；`tests/maintenance_status_test.rs`（7 测试） | per-space ACK 水位按 D17 不做 |
| D-1 | ☑ | `README.md:76`、`README_zh.md:76` 改为每空间 `index`/`quantization` + exact 边界 | — |
| D-2 | ☑ | `docs/issue/storage-comparison-with-qdrant.md:7` 改为指向本文/`comparison`/`design`/`remaining-work-plan`，无裸链接 | — |
| D-3 | ☑ | `AGENTS.md` 已按新布局/新 ANN 语义替换旧描述，本轮补上 per-space 量化落地描述（`spaces/<space>/quant/`、只用于图遍历、缺文件降级精确遍历、Product 不支持）；README 压实描述（D-4）与 binding-matrix（D-5）已同步 | — |
| C-7（新增） | ☑ | `reject_exact_query_controls` 放行 `Range`（`radius` → `score_threshold`、`max_results` → `effective_limit`，均已在读路径实现），`TopK` 仍拒绝，非有限 `radius` → `InvalidConfig`；`tests/named_range_search_test.rs`（10 测试：named dense/sparse/multi 与 kind sparse/multi 对齐暴力枚举，含 filter+offset、上限回退、dense 集合一致性、TopK/nprobe 仍拒绝） | 已落地，见 R-F |
| O-2（新增） | ☑ | `ann_needs_rebuild`/`ann_dirty` 区分“图脏”与“待重建”；`blob_garbage_bytes`/`blob_garbage_ratio` 给出字节级膨胀（dense/sparse 一版本一 blob，字节比 ≡ 槽比；Multi 原地改写另有独立信号）；`tests/maintenance_status_test.rs::multi_space_reports_byte_level_garbage` | — |
| D-4（新增） | ☑ | `README.md` / `README_zh.md` 改为“named/kind 墓碑槽比 ≥20% 且 ≥1000 时后台自动压实，`compact_collection` 仍可手动触发”，与 `src/engine/maintenance.rs` 一致 | — |
| D-5（新增） | ☑ | `docs/binding-matrix.md` 计数改为 58（60 标识符 − 2 类型名），补“命名向量部分更新”行；按符号 diff 如实登记 Go 58/58、Java 57/58、R 57/58，共同缺 `simvec_update_named_vectors`（JNI 桥与 R `.Call` 均未建，属绑定层缺口而非缺一行） | — |

## F：功能性问题

### F-1 DBSF 融合丢弃归一化分数

- **级别**：F
- **证据**：`src/types/query.rs:113-123` 把 `normalize_distr(list)` 的每条结果交给 `merge_fused(result, weight)`；`src/types/query.rs:142-158` 的 `merge_fused` 只累加传入的 `contribution`，完全不读 `result.score`。
- **现象**：`FusionConfig::Dbsf` 下每个列表贡献的是常量权重（默认 1.0），`normalize_distr` 的结果被丢弃。最终排序退化为“被多少个列表命中 + id 字典序”，与文档中的“均值为中心、±3σ 归一化后加权求和”不符。
- **影响**：多空间融合查询的排序错误；现有测试 `src/named_store_tests.rs:393-446` 只断言结果数量为 2，无法发现该问题。
- **验收**：`fuse_rankings` 的单测给出两空间、分数不同、权重不同的输入，断言融合顺序与 `weight * normalized_score` 一致；DBSF 在权重为 0 时不贡献分数。

### F-2 多目标查询的 offset 被应用两次

- **级别**：F
- **证据**：`src/named_store/read.rs:345-359` 的 `search_fused` 克隆原始 query，只替换 `vectors`，保留 `offset`；每个单目标 `search` 在 `src/named_store/read.rs:292,298-301` 已按 `offset` 跳过；`src/types/query.rs:132-139` 的 `fuse_rankings` 又 `skip(offset)` 一次。
- **现象**：`with_offset(n)` 的多空间查询实际跳过 `2n` 条。
- **影响**：分页结果缺失，且重复 id 的融合机会被过早裁掉。
- **验收**：构造至少 3 个空间、每空间 10 个点的集合，`with_named_vector(...).with_offset(2)` 的结果等于各自 `offset=0` 融合后第 3.. 页；单目标分页行为不变。

### F-3 过滤条件下 ANN 候选不足时不扩宽

- **级别**：F（可按 P 处理，但表现是结果缺失）
- **证据**：`src/storage/space_ann.rs:159-174` 的 `probe` 使用 `tombstones: None`、`filter_mask: None`；`src/named_store/read.rs:215-238` 只做一次探测，候选被过滤后没有补搜。
- **现象**：named dense 空间在 HNSW 已训练后，若过滤器选择率低，`limit` 个候选可能只剩 0..几个通过过滤，返回数量远小于 `limit`。
- **影响**：过滤 + ANN 的召回不可预期；dense 主集合已有迭代扩宽，named 空间行为不一致。
- **验收**：带高度选择性 filter 的查询返回数等于满足过滤的点数与 `limit` 的较小值；未过滤查询的 ANN 结果分数仍由 blob 精确重算（合约为 higher-is-better）。

## P：性能与容量问题

### P-1 每次 checkpoint 全量重建所有 dense 空间的 HNSW

- **级别**：P
- **证据**：`src/named_store/lifecycle.rs:460-467` 在 `checkpoint_from_locked` 中无条件调用 `rebuild_ann`；`src/named_store/lifecycle.rs:348-420` 对每个 dense 空间遍历全部 live slot、解码 blob、调 `HnswIndex::build`，并逐段 fsync（`src/storage/space_ann.rs:119-154`）。
- **现象**：checkpoint 成本为 O(空间数 × N log N) 加全量 IO；`wal_checkpoint_bytes` 越低越频繁。
- **影响**：大集合写入呈周期性长停顿；磁盘上 dense 向量在 blob 与 `ann/vectors.bin` 各存一份。
- **验收**：增量插入/删除后 checkpoint 不再重建整图；用同一数据集比较 checkpoint 耗时与索引内存，给出基准； ANN 索引损坏仍回退 exact scan。

### P-2 行式 blob 在热路径反复解析全空间

- **级别**：P
- **证据**：`src/storage/point_blobs.rs:160-181` 的 `named_entries` 每次分配 `Vec`；`src/named_store/read.rs:268-271` 每个候选点都调用；`src/named_store/lifecycle.rs:372-417` 每个点每空间重复调用。
- **现象**：读一个空间要解析该点所有空间的条目；匹配只需 `find` 却先构造完整 Vec。
- **影响**：分配与字节遍历随空间数线性放大，尤其影响 sparse posting 路径（此时分数已由 posting 给出，解码纯属浪费）。
- **验收**：新增零分配的 `named_entry(bytes, index) -> Option<&[u8]>` 游标；单目标查询每个候选只定位目标空间；sparse posting 路径不再解码 blob；`cargo bench -p simvec QUICK=1` 无回归。

### P-3 稀疏查询规划形同虚设、无 top-k 剪枝

- **级别**：P
- **证据**：`src/kind_store/score.rs:108-115` 的 `prefer_posting_scan` 条件为 `max_df <= live*2`；`src/kind_store/score.rs:49-75` 把所有命中累加进 HashMap；`src/kind_store/read.rs:235` 全表排序。对照 `lib/segment/src/index/sparse_index/sparse_vector_index/read_view/search.rs:285-304`、`lib/sparse/src/index/search_context.rs:159,349-409`。
- **现象**：几乎恒走 postings；高选择性 filter 下仍遍历全部查询词 posting；无前缀上界剪枝和 top-k 早停；Cosine 的 query norm 在每次 `sparse_score` 调用中重算（`src/kind_store/score.rs:160-162`）。
- **影响**：过滤+稀疏、高频词、长 query 场景耗时不可控。
- **验收**：规划器接收“query df 总和 + filter 基数估计”并可选择 posting / filtered full-scan；倒排按 query 权重降序处理并维护 top-k 上界；Cosine 的 query norm 每查询只算一次；新增基于 `SIMVEC_FAULT` 之外的确定性回归测试（不比较跨机器 benchmark 数值）。

### P-4 倒排字典常驻内存、记录未压缩

- **级别**：P
- **证据**：`src/storage/postings.rs:137-163` 字典/`doc_freq`/`pending` 均为 HashMap；`src/storage/postings.rs:10-20` 记录为 `(u32 slot, f32 w)` 未压缩；`MAX_CHAINS=8` 触发整桶重写（`src/storage/postings.rs:65-67`）。Qdrant 用 BitPacker4x delta 压缩 + 权重 datatype + on_disk mmap（`lib/sparse/src/index/compressed_posting_list.rs:17,350,407`）。
- **现象**：词表大时字典内存高；posting 磁盘体积为 Qdrant 的数倍；热点词重写放大。
- **影响**：内存与磁盘成本随词表/更新次数失控；无法按 datatype 权衡精度与体积。
- **验收**：posting v2 格式有独立格式版本与 CRC；id delta-bitpack、权重支持 f32/f16；提供 `on_disk` 选项；打开时旧版本按现有策略拒绝或重建（不引入静默 legacy 读路径）。

### P-5 named/kind 更新持续追加且无后台压实

- **级别**：P
- **证据**：`src/named_store/lifecycle.rs:869-897` 覆盖写分配新槽位并追加 blob；`src/engine/maintenance.rs:78-95` 对 named/kind 只报告单段健康；压实需手动 `compact_collection`（`README.md` Vector space model 段）。
- **现象**：反复更新同一批点时 `points.bin` 与 `points: Vec<Option<NamedPoint>>` 单调增长。
- **影响**：磁盘放大和内存放大；与 Qdrant optimizer 的段级压实差距明显。
- **验收**：named/kind 接入后台压实调度（按墓碑率/ blob 垃圾率），与现有 dense 调度共用去重与 in-flight 逻辑；压实仍整代 staging + 原子发布；失败路径保持 poison 语义不变。

### P-6 patch 重写整行并重倒排全部稀疏空间

- **级别**：P
- **证据**：`src/named_store/lifecycle.rs:910-970`：读旧 blob → `rewrite_named` → 追加新 blob → 遍历**所有**条目对所有稀疏空间重新 `index_view`。
- **现象**：只改一个 dense 空间，也要重写同一行的其他空间；若集合有多个稀疏空间，patch 成本是 `空间数 × 该点词数`。
- **影响**：细粒度更新代价与空间数成正比。
- **验收**：列式化后 patch 只重写目标空间的向量记录，并为该空间单独更新 posting；其他空间字节不变；`named_patch_preserves_other_spaces` 与 `named_patch_reallocates_the_point_and_its_postings` 语义保留或按新设计改写。

### P-7 named/kind 不支持 payload 字段索引

- **级别**：P
- **证据**：`src/engine/data.rs:266-278` 对非 Dense 集合返回 “exact-scan collections do not support payload field indexes”；`src/kind_store/read.rs:152-169`、`src/named_store/read.rs:164-180` 逐候选解析 JSON。
- **现象**：过滤没有 bitmap/posting 加速，也没有基数估计。
- **影响**：大集合高选择性过滤的查询延迟不可控。
- **验收**：named/kind 能复用 `plan_filter` 与 `field_indexes.bin` 派生态；索引版本/lsn 不匹配时丢弃重建的现有规则不变；过滤结果与原实现逐点一致。

## C：能力差距

### C-1 index / quantization 未下沉到每空间

- **级别**：C
- **证据**：`src/types/config.rs:38-39,172-191` 集合级字段；`src/named_store/lifecycle.rs:1078-1108,423-458` 写 `quantization: None`；`src/named_store/lifecycle.rs:152-159` 打开时取第一个空间的 index 当全集合配置；对照 `lib/segment/src/types.rs:2221-2240,1830-1834`。
- **现象**：混合 dense+sparse 集合只能整体 Flat；named dense 不能单独设置 HNSW/量化。
- **影响**：无法表达 Qdrant 的一等命名空间能力。
- **验收**：`VectorSpaceConfig`/`SpaceMeta` 每空间可带 index 与 quantization；`spaces.json` checksum 覆盖新增字段；打开时按空间恢复配置；混合集合允许 dense 空间有 HNSW；非 dense 空间仍拒绝 ANN/量化。`AGENTS.md:35` 若改变需同批更新。

### C-2 整点 upsert 要求携带全部空间

- **级别**：C
- **证据**：`src/named_store/lifecycle.rs:996-1003`、`src/named_store/write.rs:21-33`；对照 Qdrant `update_vectors`（`lib/segment/src/segment/segment_ops.rs:82-110`）。
- **现象**：客户端想只更新 `text` 必须先读回并回写所有空间；`patch_named` 虽然是部分更新，但语义是“必须已存在点”，与 Qdrant 的 upsert 合并语义不同。
- **影响**：绑定层与远端行为不一致，增加写放大。
- **验收**：提供部分空间的 upsert 合并语义（明确定义缺失空间保留旧值 vs 删除），不破坏现有 `validate_vectors` 对未知空间/维度的校验；C ABI 与五个绑定按 `AGENTS.md:22-23` 同步。

### C-3 Multi 缺 offsets / 原地更新 / ANN / 量化

- **级别**：C
- **证据**：`src/types/point.rs:14-53`、`src/kind_store/score.rs:190-215`、`src/kind_store/read.rs:191-196`；对照 `lib/segment/src/vector_storage/multi_dense/appendable_mmap_multi_dense_vector_storage.rs:37-46,136-170`、`lib/segment/src/vector_storage/quantized/quantized_multivector_storage/mod.rs:300-360`。
- **现象**：Multi 只有单空间全表 MaxSim；无点级图、无向量化/预取、无量化。
- **影响**：late-interaction 无法扩展到大数据量。
- **验收**：先完成 offsets 与原地更新，再评估 point-level HNSW + MaxSim 作为边权、量化 MaxSim；任何实现必须保持 higher-is-better 分数契约和 `naive` 内核 1e-4 一致性（`AGENTS.md:19-21`）。

### C-4 空间索引是隐式 u16

- **级别**：C
- **证据**：`src/named_store/lifecycle.rs:1180-1188` 由 `BTreeMap` 名字顺序派生；`src/storage/point_blobs.rs:120-131` 用它作 blob 条目键；`src/named_store/lifecycle.rs:291-296` 打开时按它解释 blob。
- **现象**：当前无增删空间 API 所以稳定；未来一旦名字集合变化，旧 blob 全部错位且无版本位可检测。
- **影响**：阻碍空间演进和格式迁移。
- **验收**：把 `name -> u16` 映射写入 `spaces.json` 并纳入 checksum；改名/增删空间时禁止复用旧索引或显式迁移；与 `docs/plan/long-term/versioning-and-migration.md` 的能力位设计对齐。

### C-5 稀疏缺 IDF 与 datatype

- **级别**：C
- **证据**：simvec 的 Sparse 配置只有 distance（`src/types/config/vectors.rs:56-58`），posting 恒 f32；Qdrant 有 `Modifier::Idf`（`lib/segment/src/data_types/modifier.rs:13`）与索引 datatype（`lib/segment/src/index/sparse_index/sparse_index_config.rs:71-90`）。
- **现象**：无法用 IDF 加权或压缩权重精度。
- **影响**：检索质量与内存权衡能力低于 Qdrant；simvec 独有的 sparse Cosine 仍需保留。
- **验收**：SparseSpaceConfig 增加 modifier/datatype；IDF 的统计口径与 checkpoint/重放一致。

### C-6 多目标融合的候选预算过浅

- **级别**：C
- **证据**：`src/named_store/read.rs:351-355` 每个目标用最终 `limit` 搜索；Qdrant 通过 prefetch 显式控制每路深度（`lib/collection/src/operations/universal_query/collection_query.rs:99`）。
- **现象**：RRF 融合前每路只保留 `limit` 条，靠后的稳定候选被裁掉。
- **影响**：融合召回受限。
- **验收**：按 `offset + limit` 或可配置 oversampling 决定每路预算，且与每路 `score_threshold` 的语义明确区分。

## O：运维与可观测性

### O-1 named/kind 的维护状态固定“健康”

- **级别**：O
- **证据**：`src/engine/maintenance.rs:78-95` 对 named/kind 返回 `persisted_lsn: 0`、`segments: []`；对照 Qdrant 的按空间版本追踪（`lib/segment/src/segment/version_tracker.rs:8-28`）。
- **现象**：posting flush/ANN 生成/payload checkpoint 的落后量对运维不可见。
- **影响**：故障排查只能看日志，无法区分“未 checkpoint”与“已损坏”。
- **验收**：维护状态暴露每空间的持久 lsn、posting 字典来源（磁盘/重建）、ANN 是否 trained、blob 垃圾比例；字段保持 serde 兼容或按版本策略处理。

## D：文档漂移

### D-1 README 的 named dense 描述过期

- **级别**：D
- **证据**：`README.md` “Vector space model” 写 “Named dense spaces still use exact scan”；`src/storage/space_ann.rs:1-12` 和 `AGENTS.md:35` 已实现/规定每空间 HNSW。
- **验收**：README 与 `README_zh.md` 同步改为“named dense 每空间一个 HNSW，无 IVF/量化；sparse/multi 走 exact”。

### D-2 旧对比文档引用不存在的计划文件

- **级别**：D
- **证据**：`docs/issue/storage-comparison-with-qdrant.md:3,7` 引用 `docs/plan/storage-remediation-tasks.md`，该文件不存在；文中多处描述已由 `AGENTS.md` 覆盖。
- **验收**：保留历史结论但补交叉引用，指向 `docs/analysis/named-multi-sparse-comparison.md` 与本文；不回填过期数字。

### D-3 架构边界变化需同步 AGENTS.md

- **级别**：D
- **证据**：`AGENTS.md:37-39` 维护规则。
- **现象**：C-1/C-3/O-1 会改变空间配置、索引分层与维护边界。
- **验收**：对应阶段提交中同时替换 `AGENTS.md` 的陈旧描述，而不是追加变更历史；改 C ABI 时按 `AGENTS.md:22` 重新生成并提交 `include/simvec.h`，同步 `docs/binding-matrix.md` 与相关绑定。

### D-4（新增）README 压实描述与后台压实实现相反

- **级别**：D
- **证据**：`README.md:76`、`README_zh.md:76` 仍写 “kind/named compaction stays a manual `compact_collection` operation”；实现已把它们纳入后台 worker（`src/engine/maintenance.rs:254-271,410-417`），`AGENTS.md:34` 已如实描述。
- **现象**：读者会以为 named/kind 仍需人工压实，与 P-5 的交付相反。
- **验收**：两处 README 改为“named/kind 按墓碑槽比例（≥20% 且 ≥1000）自动压实，`compact_collection` 仍可手动触发”；不追加历史说明。

### D-5（新增）绑定矩阵未覆盖 `simvec_update_named_vectors` 且函数计数过期

- **级别**：D
- **证据**：`docs/binding-matrix.md:3` 统计口径“共 56 个导出函数”，`include/simvec.h` 当前导出 58 个；`simvec_update_named_vectors`（`include/simvec.h:704`）已被 Python/JS/Go/Java/R 封装（如 `bindings/python/simvec/engine.py`、`bindings/go/engine.go`），矩阵中无对应行。
- **现象**：C-2 的部分 upsert/patch 能力在矩阵上不可见，绑定的能力边界被低估。
- **验收**：矩阵补“命名向量部分更新”行（五端 + C ABI），并把函数计数更新为 58；R 侧自有辅助函数（`simvec_closed` 等）注明“非 C ABI 导出”。

## 残余验收补充（本轮 A–E 后仍有效的未满足项）

原验收标准不变；以下是**仍未满足部分**的精确判定口径，供残余任务引用（排期见 `docs/plan/named-multi-sparse-remediation.md` 的 R-F/R-G/R-H 与“不排期”清单）。P-1 / C-1 / C-5 / O-1 / O-2 / D-3 / D-4 / D-5 的残余条款已在本轮闭合，不再列出。

| ID | 未满足的验收条款 | 判定口径 |
| --- | --- | --- |
| P-3 | “倒排按 query 权重降序处理并维护 top-k 上界” | 多 term 全局上界已做（Dot + 非负权重）；未做的是 `cursor()` 改为流式游标——当前仍物化并按 slot 排序，热词 `O(df)` 分配；Cosine 需先做尺度换算才能复用同一上界 |
| P-4 | “提供 `on_disk` 选项” | 字典需支持按需 mmap/lazy 载入；当前打开即全量 `HashMap`（`src/storage/postings.rs`）。per-posting 量化参数同样未做 |
| P-6 | “patch 只重写目标空间的向量记录，并为该空间单独更新 posting” | 列式写入已满足；未满足的是“其他空间字节不变**且不重倒排**”——patch 仍新槽并重倒排全部稀疏空间（`src/named_store/lifecycle.rs`），需为稀疏空间引入按 id 寻址或 slot 稳定化 |
| C-3 | “先完成 offsets 与原地更新，再评估 point-level HNSW + 量化” | offsets/原地更新已满足；点级 ANN 按 D12 不做，量化按 D13 后置，需补 benchmark 门槛证据再重启 |
| C-7 | named/kind 的 `SearchMode::Range` | **已落地**：只放开白名单（`src/types/query.rs`），候选循环无需改动——阈值过滤与 `offset+limit` 截断原本就在，见 R-F |

## 实施约束（所有任务必须遵守）

1. score 契约：对外分数越高越好，内部距离越低越好（`AGENTS.md:19`）；转换走 `distance::to_score`。
2. 新距离内核必须与 `naive` 在 1e-4 内一致（`AGENTS.md:21`）。
3. 不引入 legacy 读路径：坏 magic/CRC 一律 `CorruptData`；派生文件可丢弃重建（`AGENTS.md:26-28`）。
4. WAL 连续性、LSN 分配、checkpoint/kind/named 刷盘顺序保持不变（`AGENTS.md:27-31`）。
5. 单集合单写者 `flock`、CLI 包边界、wasm cfg 门控不变（`AGENTS.md:23-25,30`）。
6. 任何磁盘格式改动必须带格式版本与 checksum，遵循 `docs/plan/long-term/versioning-and-migration.md` 的能力位方向；当前仍不提供跨版本兼容。
