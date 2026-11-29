# 命名向量 / 多向量 / 稀疏向量：剩余任务清单与修改方案

本文是 `docs/plan/named-multi-sparse-remediation.md` 的**执行层**文档：把剩余的 A–H 切片拆成可独立提交、可独立回退的改动单元，逐项写清「改哪个文件的哪个符号、为什么这样改、怎么验收、怎么回退」。

- 问题编号（F/P/C/O/D）来源：`docs/analysis/named-multi-sparse-issue-list.md`
- 阶段级现状与证据：`docs/plan/named-multi-sparse-remediation.md`（复核基线 `be27483`）
- 设计/ADR：`docs/plan/design/README.md`、`docs/plan/ann-authoritative-vectors-design.md`、`docs/plan/typed-decoding-and-followups.md`
- 对照实现：Qdrant `23065a0`（v1.20.2，depth=1）

执行顺序：**A → B → C → D → E**，均已完成；F/G/H 排在之后，本文给出方案但不在本轮落地。

## 0. 公共约束（每项都必须满足）

1. `cargo test --offline --ignore-rust-version -p simvec` 全绿。本轮收尾实测：**492 lib + 22 个集成文件 130 通过（另 2 例按设计 `#[ignore]`），0 failed**；`cargo build --features c_api` 通过且 `include/simvec.h` 无 diff；`sh scripts/build-cli.sh` 等价路径（`cargo test --manifest-path cli/Cargo.toml --target-dir target`）5+2+4 全绿。本机 rustc 1.93 低于仓库声明的 1.97，故带 `--ignore-rust-version`，发版仍需按 `AGENTS.md:7` 复核。
2. 涉及 C ABI 时：`cargo build --features c_api` → 提交重新生成的 `include/simvec.h` → 同步 `docs/binding-matrix.md` 与五个绑定（`AGENTS.md:22-23`）。本轮没有新增/删除导出函数，头文件无 diff。
3. 磁盘格式变更只在**派生数据**上做（ANN 图、量化码、postings 索引）；权威数据仍是列式 blob + snapshot + WAL。派生文件损坏只允许降级（exact scan / 未量化），不允许 poison 集合。
4. 不引入 legacy 读路径：格式变化用版本号表达，旧版本文件直接丢弃重建（`AGENTS.md:26-28`）。
5. 不改 `generation.bin` 单一提交点、单写者 `flock`、发布后 poison 语义、checkpoint 刷盘顺序（`blobs.sync → arena.sync → postings → payloads → snapshot → truncate_through`）。
6. 每项完成即回写本文 §9 状态表与 `issue-list.md` 的「落地状态总表」。

## 1. 任务清单总览

| 切片 | 目标 | 覆盖问题 | 风险 | 状态 |
| --- | --- | --- | --- | --- |
| A | 消除文档与代码的互相矛盾 | D-3 残项、D-4、D-5 | 无 | ☑ |
| B | 可观测性：ANN 脏状态与字节级垃圾 | O-1 残项、O-2、D16 | 低 | ☑ |
| C | 稀疏索引残余：多词剪枝、df 口径、写入放大 | P-4、P-3 | 中 | ☑ |
| D | per-space 量化生效 | C-1 残项、D13 | 中高 | ☑ |
| E | checkpoint 增量持久化 | P-1 | 中高 | ☑ |
| F | named/kind 的 Range 搜索 | C-7 | 低 | ☑ |
| G | typed build/heal 零分配与图迁移 | F1、F2 | 中 | ☑ |
| H | 压实读不中断 | D15 | 高 | ☑ |

依赖关系：B →（E 的可观测前提，已兑现：E 的 `dirty()`/`needs_rebuild()` 直接喂给 `SpaceStatus`）；E →（H 的收益前提）；D 依赖 A 的文档口径统一；C 与 F 相互独立。

---

## 2. A：文档收尾（D-3 残项 / D-4 / D-5）

### 2.1 问题

| 位置 | 现状 | 应为 |
| --- | --- | --- |
| `README.md:76`、`README_zh.md:76` | 仍写 named/kind 压实「必须手动调用 `compact_collection`」 | 后台压实已实现（≥20% 墓碑且 ≥1000 死槽，`NamedStore::needs_compaction`），`compact_collection` 仍可手动触发 |
| `docs/binding-matrix.md:3` | 导出函数计数写 56 | 实为 58（`include/simvec.h` 60 个 `simvec_*` 标识符 − 2 个类型名） |
| `docs/binding-matrix.md` 写入分组 | 缺「命名向量部分更新」一行 | 补 `simvec_update_named_vectors` |
| `docs/binding-matrix.md:304,324,348` | Go/Java/R 三处写「与 C API 全量对齐，52/50 个导出函数」 | 实测：Go 覆盖 58/58，Java 57/58，R 57/58，唯一缺口均是 `simvec_update_named_vectors` |

### 2.2 改动（已落地）

1. `README.md` / `README_zh.md`：改为「已后台自动压实（20% 墓碑且 ≥1000 死槽，`needs_compaction`），`compact_collection` 用于立即强制一次或调整阈值后回收」。
2. `docs/binding-matrix.md`：
   - 统计口径改成 58，并说明 60 个标识符里有 2 个类型名；
   - 新增「命名向量部分更新」行：`simvec_update_named_vectors` / Python `update_named_vectors` / JS `updateNamedVectors` / Go `UpdateNamedVectors` / **Java 缺 / R 缺**；
   - 在写入分组后补一段：Java 与 R 的整体缺口说明（需要同步 JNI 桥接与 R `.Call` 声明），不再宣称「全量对齐」；
   - Go/Java/R 三处计数改为实测值（58/58、57/58、57/58）。

### 2.3 验收

- `grep -n -i "manual .compact\|必须手动" README.md README_zh.md` 无命中 → 通过。
- `grep -c "simvec_update_named_vectors" docs/binding-matrix.md` = 2（行内 + C 列）→ 通过。
- `comm -23 <(头文件符号) <(各绑定符号)` 实测：Go 空集；Java/R 均只剩 `simvec_update_named_vectors` → 与矩阵一致。

### 2.4 回退

纯文档，`git revert` 即可。

---

## 3. B：可观测性补全（O-1 残项 / O-2 / D16）

### 3.1 问题

1. `SpaceStatus` 只有 `ann_trained`，无法区分「图已训练但与当前行不一致」与「图与行一致」，运维看不到「下次 checkpoint 会不会重建」。
2. `garbage_ratio` 是**槽位比**。Multi 空间的 arena 是「按 point 覆盖写 + 扩容搬移」，字节垃圾与槽位比完全脱钩：一个 point 的子向量从 1 条涨到 40 条会留下大量字节垃圾，而槽位比仍只反映版本墓碑。
3. `MultiArena` 里 `#[allow(dead_code)] fn dir()` 这类只为一处诊断存在却未接通的存根长期存在。

### 3.2 改动（已落地）

| 文件 | 改动 |
| --- | --- |
| `src/types/info.rs` | `SpaceStatus` 增 `ann_needs_rebuild`、`ann_dirty`、`quantization`、`blob_garbage_bytes`、`blob_garbage_ratio`，全部 `#[serde(default)]`；`quantization` 默认 `"off"`。doc comment 写明 dense/sparse 的字节垃圾等于槽位垃圾（每版本追加一个 blob），只有 Multi 有独立口径 |
| `src/storage/multi_arena.rs` | 新增 `garbage: AtomicU64`：`put` 在「扩容搬移」时把被弃区域的 capacity 字节累加；`open` 用 `vec_len − Σcapacity` 复算一次（`garbage_from_offsets`），重启不丢、崩溃不膨胀；暴露 `garbage_bytes()` / `garbage_ratio()` |
| `src/storage/space_ann.rs` | 暴露 `dirty()` / `needs_rebuild(live_rows)` / `quantization_state()`（E 落地后由行哈希派生） |
| `src/named_store.rs`、`src/kind_store.rs` | `space_status` 填充新字段；未训练空间用「首个携带该空间的活点」判断是否真的需要建图（避免混合集合里长期误报）；Multi 空间取 arena 的字节口径 |

### 3.3 验收

`tests/maintenance_status_test.rs`（7 例，含 3 例新增）：

1. `ann_space_reports_rebuild_and_dirty_state`：压实重建后 `ann_trained=true`、两标志 false；单点 upsert 后 `ann_dirty=true`、`ann_needs_rebuild=false`；再次压实后回 false。
2. `multi_space_reports_byte_level_garbage`：Multi 空间同一 id 从 1 条子向量涨到 3 条后 `blob_garbage_bytes>0`、`blob_garbage_ratio∈(0,1)`，且与 `garbage_ratio`（槽位/版本）互相独立。
3. `space_status_is_forward_compatible`：不含新字段的旧 JSON 仍可反序列化（`quantization` 回落 `"off"`）。
4. 单元：`garbage_bytes_tracks_region_moves_and_survives_reopen`（in-place 复用不产生垃圾、搬移 16 字节、reopen 后仍是 16）。

### 3.4 回退

全部新字段带 serde default，单独回退该提交不影响旧读者。

---

## 4. C：稀疏索引残余（P-4 / P-3）

### 4.1 问题与取舍

| 子项 | 改动前 | 本轮结果 |
| --- | --- | --- |
| C-a 多词剪枝 | 只有「单 term + Dot + 非负权重」能提前退出 | ☑ 改成 k 路归并 + 全局上界，覆盖全部非负权重 Dot 查询（含多词、含过滤） |
| C-b df 含墓碑 | `refresh_doc_freq` 数所有落盘 slot | ☑ checkpoint 传入 live 判定，df 只数活 slot（IDF 与规划器同时变准） |
| C-c 写入放大 | `MAX_CHAINS=8` 触发**写路径**整桶重写 | ☑ 写路径只追加，链合并在 checkpoint（`merge_chains`），`MAX_CHAINS` 常量删除 |
| C-d 字典常驻 | 每 bucket `HashMap<term, Vec<Chain>>` | ☐ 不改：收益 ~10–20B/term，风险高于收益（见 §7） |
| C-e 流式游标 | `cursor()` 物化整条 posting list 再排序 | ☐ 不改：剪枝需要剩余权重上界，流式化必须把 per-block max 写进 v3（见 §7） |

### 4.2 C-a 多词剪枝（`src/kind_store/score.rs`）

1. 启用条件：`Dot`、`top_k>0`、term 非空、`indices.len()==values.len()`、**所有**权重 ≥ 0；否则原样回落 `sparse_candidate_scores`（Cosine 的分母含每点范数，单 term 权重上界不再单调；负权重使上界失效 —— 与 Qdrant 一致禁用）。
2. 每个 term 一个 `PostingCursor`（按 slot 升序 + 后缀最大权重）。
3. 多路归并：取当前最小 slot，把所有停在该 slot 的 cursor 贡献累加得到**终局**分数，随后只推进这些 cursor。
4. 上界：`Σ_term q_w · max(cursor.max_next_weight(), 当前未消费权重)`，对「尚未终局的任意 slot」成立。
5. 提前退出：持有 `top_k` 且 `worst >= bound` 即停止。
6. 边界：零分候选不入结果（与 exact 路径同规则，修掉全零查询返回整表的回归）；被过滤拒绝的 slot 照常推进 cursor。

正确性依据写进函数 doc：非负权重 + 归并序 ⇒ 上界单调不增，退出条件只剪「不可能进入 top-k」的尾部。

### 4.3 C-b / C-c（`src/storage/postings.rs`）

- 新增 `Postings::flush_checkpoint(lsn, is_live)`；`flush(Option<lsn>)` 保留并委托（测试与无活表调用）。
- `refresh_doc_freq_with(state, is_live)`：只把活 slot 计入 df，全死 term 的 df 归 0（`document_frequency` 返回 0，不再报幽灵频率）。
- `flush_segment` 只追加、不再整桶重写；`merge_chains(dir, state)` 在 checkpoint 把「链数 > 1」的 term 合并成单条记录，合并后一次查找只读一条记录。
- 调用点改为带活判定的版本：`src/named_store/lifecycle.rs`（`checkpoint_from_locked`）、`src/kind_store/lifecycle.rs`（`checkpoint_from_locked`）；压实 staging 路径保持 `flush(Some(lsn))`（staging 里全是活槽）。

### 4.4 验收

1. `kind_store/score.rs` 单测：`pruned_multiterm_dot_matches_exact`（2 term、1/3 重叠、权重差异大，TopK 与 exact 完全一致）、`pruned_multiterm_respects_filter`（过滤下结果与 exact 一致且全为偶数槽）、`pruned_single_term_dot_matches_exact_topk`、`pruned_disables_itself_for_negative_weights`。
2. `postings.rs` 单测：`repeated_flushes_collapse_into_one_record_per_term`（12 次软 flush 后链数 12 → checkpoint 后 1）、`live_predicate_excludes_tombstoned_slots_from_document_frequency`。
3. 回归：`cargo test -p simvec` 全绿（其中 `sparse_empty_and_zero_weight_queries_return_no_results` 曾因剪枝路径新增而失败，已由「零分不入结果」修正）。

### 4.5 回退

postings 是派生数据：回退代码后删除 `postings/` 目录即可按旧格式重建。

---

## 5. D：per-space 量化生效（C-1 残项 / D13）

### 5.1 问题

`spaces.json` 早已持久化每空间 `quantization`，但 named dense 空间**只保存配置、不生成也不使用量化码**：`SpaceAnn::rebuild_from_access` 传 `quant = None`，查询走全精度遍历。对照 Qdrant 每 segment 独立 `quantized_vectors`。

### 5.2 方案与落地

新增 `src/storage/space_quant.rs`（`SpaceQuant`），复用既有 `QuantStore` 文件格式与编解码，把作用域从「集合」降到「空间」：

| 关注点 | 落地方式 |
| --- | --- |
| 目录 | `spaces/<space>/quant/{quant.bin, quant_meta.bin}`（与 `ann/` 同级） |
| 结构 | `QuantStore::create(dir, dim, metric, config, segment_slots = u32::MAX, capacity)`，槽位是全局 slot，`slot_base = 0`，等价「单段」 |
| 构建 | 新增 `QuantStore::rebuild_from_access(slots, access, dim, stopped)`：Scalar 用 stride 采样定 `min/scale`（沿用 quantile 逻辑），Binary 直接置 ready，**Product 返回 `InvalidConfig`**；`SpaceQuant::rebuild` 先按最高槽位 `grow_to` 再编码 |
| 触发 | checkpoint 时若码未覆盖活行数（`covers()`）→ 全量重建；写路径对每个新 slot 增量 `write_slot`（`SpaceAnn::insert_point` 内，删除走 `note_deleted`） |
| 使用 | `SpaceAnn::probe` 内构造 `HnswQuantCtx`（`bytes_per_vector`/`slot_base=0`/`snapshot`/`QuantQuery`），图遍历用 `distance_quantized_for_query`；调用方无需改动 |
| 精度 | 候选集仍由权威列**精确重算**（`named_store/read.rs` 现有 rescore），量化只影响「谁进候选」 |
| 降级 | 三个层次：文件缺失/长度不等于 `capacity × bytes_per_vector`/meta 损坏 → `open` 返回 `None` → **重建为空的未就绪码**（不是丢弃配置），该空间立即退回 exact 遍历并在下次 checkpoint 重建 |
| 新鲜度 | `create` 后显式 `mark_stale()`：零填充的新文件绝不允许被当成 ready，否则遍历会把所有点比到标定下界 |
| 观测 | `SpaceStatus.quantization` = `"off"` / `"ready"` / `"partial"` |

配套文档：`AGENTS.md:35` 的「staged later」替换为完整描述（scalar/binary、仅遍历用、缺文件降级、Product 不支持、per-query 覆盖仍拒绝）；`README.md`/`README_zh.md` 的向量空间模型段落同步。

### 5.3 验收

`tests/named_quantized_ann_test.rs`（4 例）+ 单元 3 例：

1. `quantized_named_space_keeps_scores_exact_and_recall_high`：400 点 dim16、HNSW + scalar(0.99)，压实后 `quantization=="ready"`；返回分数与暴力精确余弦 1e-4 内；recall@10 ≥ 9。
2. `deleting_the_code_file_degrades_to_exact_traversal`：删掉 `quant/` 后 reopen 不报错、状态不再是 ready、结果与删除前一致。
3. `corrupt_code_file_only_degrades_that_space`：`quant.bin` 截断成 8 字节 → 状态 `"partial"`、`healthy==true`、查询仍返回 limit 条。
4. `quantization_off_is_reported_for_unquantized_spaces`。
5. 单元：`quantized_probe_takes_the_code_path`（`QUANTIZED_PROBES` 计数器证明遍历真的走了量化码，而不是静默回落）、`scalar_codes_build_persist_and_reopen`、`binary_codes_and_missing_directory_degrade_to_none`、`product_quantization_is_not_supported_for_named_spaces`。

### 5.4 回退

量化是派生数据：回退代码后 `spaces.json` 里的 `quantization` 仍在但不再生成/读取 `quant/`；残留目录不参与 snapshot，不影响打开（可在压实或手工清理时删除）。

---

## 6. E：checkpoint 增量持久化（P-1 残余）

### 6.1 问题

改动前：`insert_point`/`delete_point` 把 `built_fingerprint` 置 0，`rebuild_from_access` 见指纹不等就**整图重建**。结果是「只要有一次写入，checkpoint 就 O(N log N)」，增量维护的收益只体现在两次 checkpoint 之间的查询上。

### 6.2 方案与落地（`src/storage/space_ann.rs`）

1. **指纹换成可增量维护的槽位集哈希**：`slot_hash(slot)`（splitmix 终混）求和；`insert_point` 加、`delete_point` 减，O(1)。
   - 只哈希槽位、不哈希向量：本存储的向量变更**总是写新槽**（upsert / patch 都分配新槽），槽位集合已完整刻画行集合；这样删除时无需读取刚被墓碑的向量（`tombstone_slot` 已把点取走，读不到）。
   - 该不变式写进函数 doc：未来若出现「原地改向量」，必须显式 `mark_needs_rebuild`。
2. **两个哈希 + 行数**：`graph_hash`（图覆盖的行）、`persisted_hash`（上次落盘的行）、`built_rows`、`inserted_since_build`。
3. **checkpoint 决策树**（`rebuild_from_access`）：
   - 行集为空 → 清空图与哈希；
   - 已训练 && `graph_hash == 当前行哈希` && 未「长得太多」→ **只落盘拓扑**（`save_topology`：先 `hnsw.bin`，后 sidecar `rows.bin`），不重建；
   - 否则 → 全量重建并刷新全部状态。
   - 「长得太多」：`inserted_since_build ≥ 256 && inserted × 4 > built_rows`（≈25%）。增量插入从不重连旧邻居，增长过多的图路径质量会下降，必须偶尔重建。
4. **行状态 sidecar**：`spaces/<space>/ann/rows.bin` 记录 `{rows_hash, rows}`。放在独立文件而不是扩展共享的 `PersistedHnsw`，避免改动 dense 段级 HNSW 格式；写序「图 → sidecar」保证中断时只会多一次重建，绝不会把陈旧图当成最新。
5. **旁路改动置脏**：`mark_needs_rebuild()` 把 `graph_hash` 置 `u64::MAX`（未知）。WAL 重放（`replay_txn`）在有任何向量记录时对全部空间调用它 —— 重放绕过增量维护，不置脏就会让旧哈希冒充最新。
6. `dirty()` = 已训练 && `graph_hash != persisted_hash`（拓扑跑在持久化副本前面）；`needs_rebuild()` = 未训练但有点，或图的行集未知。二者直接喂给 `SpaceStatus`（B 的字段）。

### 6.3 验收

`src/storage/space_ann.rs` 单测 4 例（第 5 条是回归要求，非新增用例）：

1. `checkpoint_after_incremental_writes_persists_without_rebuilding`：40 行建图 + 2 次增量插入后 checkpoint，**发布的图 Arc 指针不变**（没重建）、`dirty()==false`、`graph_hash == slots_hash(42 行)`；再 checkpoint 一次完全 no-op；reopen 后 `dirty()==false`（sidecar 生效，重启不再重建）。
2. `rows_changed_behind_the_graph_force_a_rebuild`：不经过增量插入直接把行集从 20 扩到 40 → 必须重建（Arc 变化、节点数 40）；`mark_needs_rebuild()` 后也必须重建。
3. `incremental_insert_and_delete_affect_probe`：建图后 `graph_hash` 有值且不脏；一次增量插入后 `dirty()==true`、`needs_rebuild()==false`。
4. `slot_set_hash_is_order_independent_and_member_sensitive`。
5. 回归：`cargo test -p simvec` 全绿；`tests/named_filtered_ann_test.rs` 的「重新打开会重建」注释已更新为「重新打开不重建」。

### 6.4 回退

图是派生文件：回退代码后删除 `spaces/*/ann/`（`hnsw.bin` + `rows.bin`）即按全量重建恢复。

## 7. 明确不做（本轮）

| 项 | 不做的理由 |
| --- | --- |
| C-d 稀疏字典 mmap 按需查找 | `manifest.bin` 走 `snapshot::read` 反序列化成 owned 结构；改成 mmap 需要自定义编码 + 二分查找层，收益 ~10–20B/term，风险高于收益 |
| C-e 流式 posting 游标 | 剪枝需要剩余权重上界，流式化必须把 per-block max 写进 v3 格式；与 C-a 收益重叠，留待有 benchmark 证据时再做 |
| Multi 点级 ANN（D12）、Multi 量化（D13） | 已由 ADR 决策不做；量化需先有 benchmark 门槛证据 |
| 具名空间的 Product 量化 | 需要码本训练调度，named 路径没有；配置会被 `SpaceQuant::supports` 过滤，状态报 `"off"` |
| per-space ACK 水位（D17）、段级压实 | 被 `PayloadStore::put_at` 原地写与单 WAL 提交点阻塞（`AGENTS.md:34`） |
| 图内过滤（D10） | 现方案「上层扩宽 + exact 回退」已保证正确性；图内 mask 需要 HNSW 双阶段遍历，收益与复杂度不匹配 |
| Java/R 绑定的命名向量封装 | 需要同步 JNI 桥接与 R `.Call` 声明，单独提交；本轮只在 `docs/binding-matrix.md` 如实登记缺口 |
| 集群能力（shard/副本/Raft/远端对象存储） | 本地库范围外 |

## 8. F/G/H（已落地）

> 细化到「改哪个符号、验收测试名、提交拆分、放弃判据」的方案见 `docs/plan/named-multi-sparse-fgh-plan.md`，落地差异见 `docs/plan/named-multi-sparse-fgh-execution.md`；本节只留一句话目标。
>
> **下一阶段（I/J/K/L：查询语义统一、阈值表达力、稀疏 on_disk 与槽稳定 patch、Multi 量化）见 `docs/plan/named-multi-sparse-ijk-plan.md`。**

- **F（C-7）**：放开 `SearchMode::Range` 于 named/kind：`reject_exact_query_controls` 只保留 `nprobe` 拒绝；候选循环按 radius 过滤（分数已精确）。验收：Range 结果 == 「分数 ≥ 阈值」的精确集合，named dense/sparse/multi 各一例。
- **G（F1/F2）**：`build.rs`/`heal.rs` 的向量间距离改走 `distance_between(slot_a, slot_b, metric)` + 双 thread-local scratch；压实用 `old_to_new` 迁移图拓扑而非重建。验收：typed dtype 空间 checkpoint 分配次数下降、压实后召回不降。
- **H（D15）**：`NamedServing` ArcSwap 快照替代长 gate，先做「短 gate + stage/publish」试点。依赖 E（增量后压实重建成本下降，收益才显现）。风险最高，独立提交 + 独立回滚。

## 9. 状态表

| 切片 | 状态 | 证据 |
| --- | --- | --- |
| A | ☑ | `README.md:76`、`README_zh.md:76`、`docs/binding-matrix.md`（58 计数 + 命名向量行 + Java/R 缺口说明） |
| B | ☑ | `src/types/info.rs` 新增 5 字段；`MultiArena::garbage_bytes`；`tests/maintenance_status_test.rs` 7 例 |
| C | ☑ | `kind_store/score.rs` 多词剪枝；`postings.rs::flush_checkpoint` + `merge_chains`；单测 12 例 |
| D | ☑ | `src/storage/space_quant.rs`；`QuantStore::rebuild_from_access`；`SpaceAnn` 量化遍历；`tests/named_quantized_ann_test.rs` 4 例 |
| E | ☑ | `SpaceAnn` 槽位集哈希 + `rows.bin` sidecar + `mark_needs_rebuild`；单测 4 例 |
| F | ☑ | `reject_exact_query_controls` 放行 `Range`；`tests/named_range_search_test.rs` 10 例 |
| G | ☑ | `VectorAccess::{has_vector, distance_between}` + `NamedVectorAccess` 双 scratch；`index/hnsw/remap.rs` + `SpaceAnn::{remap_into, adopt_remapped}` + `compact` 接线；单测 6 例 + `tests/named_ann_compaction_test.rs` |
| H | ☑ | `compact` 拆 plan/stage/publish + payload 索引挪到 stage + 定义入口补 `gate` + `named_compaction_staged` 故障点；单测 4 例 + `tests/named_compaction_crash_test.rs` |

F/G/H 的细化方案与落地差异见 `docs/plan/named-multi-sparse-fgh-plan.md`（原文）与 `docs/plan/named-multi-sparse-fgh-execution.md`（执行记录）。实测收尾：**492 lib + 22 个集成文件 130 通过（另 2 例按设计 `#[ignore]`），0 failed**；`cargo test --manifest-path cli/Cargo.toml` 11 通过；`include/simvec.h` 无 diff。
