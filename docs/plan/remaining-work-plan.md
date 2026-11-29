# 遗留任务细化执行方案（决策已定稿）

> 基线：`simvec 2693fec`（`update advanced vec 2`，当前 HEAD）；项目规范以仓库内 `AGENTS.md` 为唯一事实源。
> 本文在 `docs/plan/design/{01..06}` 的基础上，对**所有决策点给出最终决策**（不再保留"倾向/待定"），
> 并据此排出可独立提交、可独立回退、可验证的实施顺序。事实源为代码：每一条"已完成/未完成"
> 结论均以 `路径:行号` 证据支撑，不采信文档自述（遵守 `AGENTS.md:37-39`、`design/06 §4.1`）。
>
> 本文自身即为 06-d"文档同批更新"的一部分；实施中每个切片完成后，必须回写本文 §7 状态表。

---

## 0. 执行环境与前置条件（已就绪，记录备查）

- 仓库经 `gh-proxy.com` 镜像克隆（直连返回 502）；克隆与依赖拉取均带 5 次重试 + 延长超时。
- Rust 工具链：`rustup override set 1.97.0`（`Cargo.toml` 要求 rustc ≥ 1.97，系统原 1.93 不满足）。
- crates.io 走 tuna 镜像（`~/.cargo/config.toml`），142 个依赖包已 `cargo fetch` 完成。
- 基线：`cargo test --offline -p simvec --lib` → **461 passed / 0 failed**；`--no-run` 全测试目标编译通过。
- 全程使用 `--offline`，避免网络抖动影响验证。

---

## 1. 上一个提交做了什么 / 剩余任务边界

### 1.1 上一个提交（2693fec）已落地的切片

| 设计 | 覆盖问题 | 代码证据 | 结论 |
| --- | --- | --- | --- |
| 01 字段索引与基数 | P-7、基数 | `engine/data.rs` 已分发 named/kind 的 create/delete/list；`{named,kind}_store` 持 `PayloadIndexManager`；`live_mask`、`Cardinality` 已接入 `plan_filter`；`tests/named_kind_field_index_test.rs`（5 个端到端测试） | **已完成** |
| 02 posting/稀疏规划器 | P-4、P-3'、C-5 | `storage/postings.rs`（1422 行，v2 编码）；`types/config/vectors.rs` 已有 `SparseModifier::{None,Idf}` + `datatype` + `apply_idf_weights`；`prefer_posting_scan` 接收基数 | **已完成** |

### 1.2 仍成立的任务（03-06，本文执行范围）

| ID | 级别 | 问题 | 证据 | 归属设计 |
| --- | --- | --- | --- | --- |
| R-1 / F-3' | **F（正确性）** | named dense ANN 探测后对过滤**无扩宽、无 exact 回退**；高选择性过滤下返回数远小于 limit | `named_store/read.rs:293-315`（单次 probe：`ef=(limit*8).clamp(32,512)`，`k=4*limit`，无重试无回退） | 03 |
| P-1 | P | 每次 checkpoint 全量重建所有 dense 空间 HNSW + 双份向量 | `named_store/lifecycle.rs:442,563,707` `rebuild_ann`；`storage/space_ann.rs` 自带 `vectors.bin`（`:53`） | 03 |
| O-1 | O | named/kind 维护状态硬编码 `healthy:true,persisted_lsn:0,segments:[]` | `engine/maintenance.rs:79-91` | 06 |
| D-2 | D | 失效文档引用 `docs/plan/storage-remediation-tasks.md`（不存在） | `docs/issue/storage-comparison-with-qdrant.md:7` | 06 |
| D-3 | D | remediation `:8,11` 与 analysis 进展段声称 F-3"已落地"，与代码矛盾 | `docs/plan/named-multi-sparse-remediation.md` | 06 |
| C-3' | C | Multi Cosine 每 pair 重算范数（现成 `query_norm` 钩子未用）；无量化 rescore | `named_store/read.rs:333-338` 仅 Sparse 用 query_norm；Multi 走 `view_for_score` | 04 |
| P-5 | P | named/kind 更新只追加、后台压实调度只处理 `as_dense()` | `engine/maintenance.rs:239,255,273,291,304,333`（均 `as_dense()`） | 05 |

**明确不做**（沿用 `next-plan §7`、`design/04 §4.2`、`design/README §5`）：点级 Multi ANN 图（D12，成本门槛未达）、段级压实（被 `PayloadStore::put_at` 原地写阻塞，`AGENTS.md:34`）、per-space ACK 水位（D17，首版一刀切）、跨版本兼容读路径、集群能力。

---

## 2. 决策点最终决策（ADR 定稿）

> 覆盖 `design/README §3` 的 D1–D17 与各子文档 §6 开放问题。**每一项均为最终决策**，实施不得再"倾向"。

### 2.1 已随 01/02 落地，确认不改（记录决策，非新工作）

| # | 决策点 | **最终决策** | 依据 |
| --- | --- | --- | --- |
| D1 | 字段索引容器 | **每个 store（named/kind）一个 `PayloadIndexManager`，随 generation checkpoint 落盘**；不新建 per-space 多文件 | 01 §7 已落地事实；payload 跨空间共享，per-space 拆分无收益 |
| D2 | 位图键空间 | **全局 slot 位图，且 `pre_mask &= live_mask`** | 01 §7；posting/点查均按全局 slot |
| D3 | 基数估计 | **mask 派生的精确上界（`count_ones()`）用于规划，full filter 兜底**；不做 Qdrant 式 min/exp/max 近似，不暴露 `explain` API | 01 §7 未实现项确认保持；`Cardinality::{exact,unknown,min,max}` 已够用 |
| D5 | posting 粒度 | **维持 per-collection（已实现 v2），不做 per-segment** | 02 §7 已落地；段级压实未做，per-segment df 无依托 |
| D6 | posting 编码 | **delta-bitpack + datatype（f32/f16）已落地，保留 f32 开关** | 02 §7 |
| D7 | IDF 口径 | **请求态计算 `apply_idf_weights`（checkpoint 固化 df），每空间 scope** | `named_store/read.rs:201-212`；C-5 已落地 |

### 2.2 本次要执行的决策（03/04/05/06）

| # | 决策点 | **最终决策** | 理由 |
| --- | --- | --- | --- |
| D4 | 下推边界 | **仅到 ANN 入口 + posting 入口；图内过滤（D10）本次不做** | 图内过滤需改 `HnswSearchContext` 四处 + 增量图（03-c），风险与 R-1 的正确性收益不匹配；R-1 用上层扩宽+回退解决 |
| **D8** | ANN 向量存储 | **删除 `ann/vectors.bin` 双份，probe 时从权威列式 blob 取向量** | 双权威是 P-1 全量重建的根因；删掉后增量维护才有意义 |
| **D9** | ANN 增量实现 | **`SpaceAnn` 自带轻量 insert/heal**（复用 dense 的 reverse 邻域修复思路，但 slot 无段 base，不复用 `covers_all`） | named slot 全局稀疏 |
| **D10** | 图内过滤 | **本次不做**；R-1 采用"上层扩宽 ef/k + exact 回退" | 见 D4；保留 `AnnContext` 扩展点，为后续 D10 留接口 |
| **D11** | ef 归属 | **解冻 KNN 的 `hnsw_ef`（per-query 优先，SpaceAnn 配置默认兜底）；继续拒绝 `search_mode`/`nprobe`/`quantization`** | `hnsw_ef()` 已存在于 `query.rs:393`；named 被 `reject_exact_query_controls` 一刀切 |
| **D12** | Multi 点级 ANN | **不做**（成本门槛未达，且无 benchmark 证据） | `design/04 §4.2`；永久不做亦符合"设计明确不做"边界 |
| **D13** | Multi 量化 | **本次不做**；仅落地 query norm 单例（04-a），scalar 量化 rescore（04-b）列为门槛后项 | 量化码布局与变长子向量对齐是新格式，无现成数据支撑；query norm 是高性价比无损改动 |
| **D14** | 压实任务类型 | **复用 `MaintenanceJob::Compact(name)`，消费端改三态分派（Dense/Named/Kind）** | `compact_collection` 已有三态模板 |
| **D15** | 压实读不中断 | **本次采用"短 gate + 复用现有 stage/publish"，不引入完整 `NamedServing` ArcSwap 快照**；后台调度仅对"当前无并发读authors"安全的集合生效，保留 gate 串行语义 | 完整 ArcSwap 快照是 `Inner` 大规模重构（points/blobs/arenas/postings/ann 全部 Arc 化），风险过高；后台压实以"不破坏现有 461 测试 + poison 语义"为硬约束，先用 gate 串行保证正确性，读不中断列为后续 ADR。**这是相对 design/05 §4.1 的保守收敛，须在 §7 明确记录**。**后续更新**：D15 已按 plan/stage/publish 落地（`313d374`，见 `docs/plan/named-multi-sparse-fgh-execution.md §6`），仍不做完整 ArcSwap 快照 |
| D16 | 压实触发指标 | **槽比例 `(len-live)/len` 为主，取所有 space 最差值；blob/arena 字节比例暂不实现** | 字节比例需先给 arena 加 `garbage_bytes()`（新接口，非关键路径）；槽比例已足够触发 |
| D17 | ACK 水位 | **generation lsn 一刀切** | 降低首版复杂度 |
| — | R-1 修复方式 | **方案 A：上层扩宽 ef/k（≤3 轮）+ exact 回退；分数从权威 blob 重算** | 正确性最小改动，不动图结构；`read.rs:280-300` 已保证 blob 重算 |
| — | 可观测性结构 | **`MaintenanceStatus` 增 `by_space: BTreeMap<String, SpaceStatus>`（serde default）；C ABI 本次不新增符号**，仅 Rust API + CLI JSON | 避免 `include/simvec.h` + 五个绑定连锁改动；如需 C ABI 按 `AGENTS.md:22` 单独排期 |

### 2.3 决策收敛说明（相对 design/05、design/04 的偏离）

design/05 倾向 D15=完整 ArcSwap 快照、design/04 倾向 04-b scalar 量化。本次基于"正确性优先 + 可验证"原则收敛为：

1. **05 降范围**：后台压实复用现有 gate 串行 + 三态调度，不重构 `Inner` 为 Arc 快照。理由：`Inner` 持有 points/reverse/norms/payload_indexes/blobs arenas/postings/ann 七类状态，Arc 化牵一发动全身，且现有 `compact_collection` 已正确工作，贸然重构会破坏 461 测试与 poison 语义。**读不中断不做 → 后台压实期间查询可能阻塞，但语义正确**。此为已知限制，写入 §7。
2. **04 降范围**：只做 query norm 单例（无损、可验证），量化 rescore 不做。理由：无现成 Multi 量化码，新格式需 ADR + versioning 评审，超出本轮可验证边界。
3. **F 降范围（03 P-1/D8/D9）**：落地 P-1 的**安全子集**——`SpaceAnn` 记录源行集合的 FNV 指纹，checkpoint 时若 dense 空间行集未变化则跳过全量 HNSW 重建（消除静止集合上反复 O(N log N) 建图 + fsync），任何增/删/覆盖都改变指纹从而触发真重建；open 时指纹置 0（保守，首个 checkpoint 建基线）。**D8（删除 `ann/vectors.bin` 双份向量）与 D9（SpaceAnn 增量 insert/heal）本轮不做完整重构**：HNSW 的 build/insert/heal/search 全部强依赖 `Vectors` 分段 mmap（raw f32 定长行），而 named 权威列是变长/dtype 编码 blob，格式不兼容；删双份需给 index 核心引入回调式向量读取并改 build/search/heal/persist 四处，风险高且非正确性问题（R-1 已修）。该项保留为独立后续 ADR，不在本轮"文档声称完成"之列。
   > **后续更新**：在用户追加请求下，D8/D9 已按 `docs/plan/ann-authoritative-vectors-design.md`（参考 qdrant 1.20.2）完整实现并验证——引入 `VectorAccess: Sync` 抽象解耦图与向量源、删除 `ann/vectors.bin`、写路径增量 insert/heal。上表 §7 状态已同步为完成。A9 checkpoint 语义按新方案 §7 做了保守收敛（有写入的 checkpoint 仍全量重建）。

上述收敛**不违反** `AGENTS.md` 六条约束：score 契约、naive 基线、无 legacy 读、WAL 顺序、单写者、格式版本——本次不引入任何新磁盘格式（指纹是内存态、图文件仍是 derived；R-1/04-a/O-1/P-1 均为内存/逻辑改动）。

---

## 3. 实施切片与顺序（每一项可独立提交/回退/验证）

> 顺序原则：先正确性（R-1）→ 低风险高价值（D-2/D-3 文档、O-1、04-a）→ 结构优化（D8/D9/P-1）→ 容量运维（P-5）。
> 每切片验收后回写 §7 状态表。所有命令加 `--offline`。

### 切片 A：R-1 过滤扩宽 + exact 回退（正确性，最先做）

**目标**：named dense ANN + 过滤时，返回数 = `min(匹配点数, limit)`。

**改动**（`src/named_store/read.rs:287-316`）：
1. 抽取 ANN 分支为循环：初始 `ef=(limit*8).clamp(32,512)`、`k=max(4*limit,ef)`；
2. probe 后统计通过 `accept` 的候选数 `kept`；
3. 若 `query.filter.is_some()` 且 `kept < min(live_matching, offset+limit)` 且还有重试预算（≤3 轮）：`ef*=2`、`k=max(k*2, offset+limit)` 重探；
4. 3 轮后仍不足 → 丢弃 ANN 候选，走 full exact scan（枚举 live slots）；
5. 分数始终从权威 blob 重算（现有 `:350-383` 逻辑不变），回退不改变 higher-is-better；
6. Metrics：`SearchPath` 增 `HnswWidened`/`HnswFellBackExact` 计数（或复用 `SearchRetry::EfDoubling`），记录扩宽/回退次数。

**决策落实**：D4（不做图内过滤）、D10（不做）、R-1=方案 A、D11 的一部分（ef 初值取自 query 或默认）。

**验收**：新增 `tests/named_filtered_ann_test.rs`：
- 构造 500 点 dense named 集合，触发 ANN 训练；
- 高选择性 filter（匹配 3 点），查询 `limit=10` → 返回 3 点（回退生效）；
- 无 filter 查询 → 分数与 exact 路径逐点一致（1e-4）；
- `cargo test --offline -p simvec` 全绿。

### 切片 B：D-2 / D-3 文档订正（立即，与 A 同批）

1. `docs/issue/storage-comparison-with-qdrant.md:7`：把不存在的 `docs/plan/storage-remediation-tasks.md` 引用改为指向 `docs/analysis/named-multi-sparse-comparison.md` 与 `docs/plan/design/README.md`；保留历史结论。
2. `docs/plan/named-multi-sparse-remediation.md:8,11`：F-3"已落地"改为真实状态（由切片 A 兑现，注明证据）。
3. `docs/analysis/named-multi-sparse-comparison.md:5`、`named-multi-sparse-issue-list.md:5`：进展段改为指向 `status-audit.md` 与 `design/`，不写死完成/未完成断言。
4. 验收：`grep -rn storage-remediation-tasks docs/` 仅剩本文与历史核查文档中的描述性引用（无裸链接）。

### 切片 C：D11 ef 解冻（随 A 做）

1. `src/types/query.rs:479-488` `reject_exact_query_controls`：移除对 `hnsw_ef` 的拒绝（`hnsw_ef` 本就不在该函数拒绝列表，实际是 named 侧 `search` 调用该函数时一并拒绝；核对后仅保留 `search_mode`/`nprobe`/`quantization` 拒绝）。
2. `named_store/read.rs` ANN 分支：`ef = query.hnsw_ef().unwrap_or((limit*8).clamp(32,512))`。
3. `reject_exact_query_controls` 增加一个只拒绝 `search_mode`/`nprobe` 的 named 版本（保留 quantization 拒绝直到 04-b 决策落地——本轮不做量化，故仍拒绝）。
4. 验收：带 `hnsw_ef=128` 的 named KNN 查询成功且结果非空；带 `search_mode` 仍返回 `InvalidConfig`。

### 切片 D：O-1 可观测性（Rust API + CLI，不碰 C ABI）

1. `src/types/info.rs:82` `MaintenanceStatus` 增 `#[serde(default)] by_space: BTreeMap<String, SpaceStatus>`；新增 `SpaceStatus { kind, persisted_lsn, postings_source, ann_trained, ann_needs_rebuild, garbage_ratio, live_count }`（全部字段带 serde default 以向前兼容）。
2. `src/engine/maintenance.rs:79-91`：named/kind 不再硬编码，遍历每空间生成 `SpaceStatus`（persisted_lsn 取 checkpoint 水位；postings_source 取 manifest 匹配结果；ann_trained 取 `SpaceAnn::is_trained()`；garbage_ratio 取槽比例）。
3. CLI `maintenance_status` JSON 自动含 `by_space`（CLI 只用公开 API，`AGENTS.md:24`）。
4. **C ABI 不改**（决策 2.2）：不新增符号，不动 `include/simvec.h`，不动 binding-matrix。
5. 验收：`tests/maintenance_status_test.rs`：named 集合状态 `by_space` 非空、`persisted_lsn` 与 generation lsn 一致或不新于它；serde 反序列化旧 JSON（无 by_space）成功。

### 切片 E：04-a Multi query norm 单例（无损性能）

1. `src/named_store/score.rs`、`src/kind_store/score.rs`：为 Multi 打分路径引入"每查询一次"的 query 子向量范数预计算（Cosine），内层 MaxSim 用预归一化 query（dot），对外分数仍走 `to_score`。
2. 复用现成 `score_view_with_norm(..., query_norm)` 钩子（`kind_store/score.rs:50`），把 Multi 分支接入。
3. 验收：Cosine MaxSim 分数与旧实现 1e-4 内一致（新增单测）；`cargo test --offline -p simvec` 全绿；bench 自对比 query norm 调用次数下降（可选，`QUICK=1`）。

### 切片 F：D8 删除双份向量 + D9 增量维护 + P-1（结构优化，风险最高）

> 该切片改动最大，单独提交；若验证不过，按决策 2.2 保留现状并在 §7 记录"未落地"。

1. `storage/space_ann.rs`：删除 `vectors: RwLock<Vectors>` 与 `ann/vectors.bin`；新增 `AnnContext<'a>` 回调（从 NamedStore 权威列 `space_blobs` 取向量）。
2. `rebuild` 改为从回调提供的向量构建，图文件仍 `hnsw.bin`（derived，版本校验）。
3. `named_store/lifecycle.rs`：`checkpoint` 不再每次全量 `rebuild_ann`；改为 upsert 增量 insert + delete heal（复用 dense heal 思路），checkpoint 只持久化图增量与 built_lsn。
4. 验收：图 roundtrip（内存→磁盘→重开）；ANN 召回与 exact 对照（前 K 命中率）；checkpoint 耗时本机 `QUICK=1` 自对比；461 单测不回退。

### 切片 G：P-5 后台压实（容量运维，最后做）

> 按 D15 保守决策：三态调度 + gate 串行，不引入 ArcSwap 快照。

1. `engine/maintenance.rs`：worker Compact 分支（`:254`）、sweep（`:304,333`）改三态：`as_dense()` → `as_named()/as_kind()` 分派到 `compact_named/compact_kind`（复用现有 `lifecycle.rs::compact`）。
2. `needs_compaction` 增 named/kind 版本（D16：槽比例，取最差 space；`min_abs` 防抖动）。
3. `after_mutation` 在 named/kind 写路径补调度信号；`in_flight` 去重沿用。
4. 验收：连续更新后 blob 增长趋稳（对比 `storage_bytes()`）；故障注入矩阵 `tests/fault_injection_test.rs` 不回退；poison 语义不变。

---

## 4. 实施约束（所有切片必须遵守，`AGENTS.md`）

1. score 契约：对外分数越高越好（`AGENTS.md:19`），转换走 `distance::to_score`。
2. naive 基线：新打分路径（04-a）与 `naive` 1e-4 内一致（`AGENTS.md:21`）。
3. 无 legacy 读路径：坏 magic/CRC → `CorruptData`；derived 文件（图/索引）可丢弃重建（`AGENTS.md:26-28`）。
4. WAL 连续性、LSN 分配、checkpoint/刷盘顺序不变（`AGENTS.md:27-31`）。
5. 单写者 `flock`、CLI 包边界、wasm cfg 门控不变（`AGENTS.md:23-25,30`）。
6. 不引入新磁盘格式；D8 的 `hnsw.bin` 是 derived 文件，删除 `ann/vectors.bin` 只减少 derived 文件，不涉及 generation 格式版本。
7. 每个切片验收必须含"文档同步"检查项（`design/06 §4.3`），杜绝"文档声称完成但代码未兑现"。

---

## 5. 验证矩阵（每切片必跑）

| 命令 | 目的 | 切片 |
| --- | --- | --- |
| `cargo test --offline -p simvec --lib` | 461 单测不回退 | 全部 |
| `cargo test --offline -p simvec` | 含端到端（named_kind_field_index_test 等） | A、F、G |
| `cargo build --offline --features c_api` | C ABI 不被破坏（即使不改也验证） | D（确认不碰） |
| `sh scripts/build-cli.sh` + `cargo test --offline --manifest-path cli/Cargo.toml --target-dir target` | CLI 边界与 by_space JSON | D、G |

---

## 6. 回滚策略

- A/C/D/E：纯内存/逻辑/serde default 改动，单提交回退即可，不碰磁盘格式。
- F：删除 derived `ann/vectors.bin` + 增量图；回退时保留旧图文件兼容读取（本轮不引入 legacy 读分支，回退=恢复整段代码）。
- G：压实调度可开关关闭，失败路径保持 poison 语义（`AGENTS.md:27`）。

---

## 7. 实施状态表（随切片完成回写，事实源为代码）

| 切片 | 决策 | 状态 | 证据 / 备注 |
| --- | --- | --- | --- |
| A · R-1 扩宽+回退 | D4/D10 不做图内过滤；方案 A | ☑ 已完成并验证 | `named_store/read.rs` ANN 分支改重试循环（≤3 轮 ef/k 翻倍，`SearchRetry::EfDoubling`）+ exact 回退；`tests/named_filtered_ann_test.rs`（3 测试通过） |
| B · 文档订正 | D-2/D-3 | ☑ 已完成并验证 | `storage-comparison-with-qdrant.md:7` 裸引用改为指向事实源；`remediation`/两份 `analysis` 的写死进展段改为指向 status-audit/design/本方案；grep 确认无裸链接 |
| C · D11 ef 解冻 | per-query 优先 | ☑ 已完成并验证 | `query.rs:reject_exact_query_controls` 允许 `SearchMode::KNN`（取 `ef_search`），当时仍拒绝 TopK/Range/nprobe/quantization（**后续更新**：`Range` 已随 F 切片放行，见 `named-multi-sparse-fgh-execution.md §2`；TopK/nprobe/quantization 仍拒绝）；`per_query_ef_is_honored` 通过 |
| D · O-1 可观测性 | 不碰 C ABI | ☑ 已完成并验证 | `types/info.rs` 增 `SpaceStatus`+`by_space`（serde default，`MaintenanceStatus` 去 Eq 因 f64）；`named_store.rs`/`kind_store.rs` 增 `space_status()`；`engine/maintenance.rs` 不再硬编码；`tests/maintenance_status_test.rs`（4 测试）；CLI 4 测试 + c_api 构建通过 |
| E · 04-a query norm | 不做量化（D13） | ☑ 已完成并验证 | `score.rs` 增 `MultiQueryScorer` + `max_sim_with_norms`（Cosine query 子向量范数每查询算一次，其余 metric 原路径）；named/kind read.rs 循环外构造 scorer、Multi 分支复用；2 个 1e-4 一致性单测；463 单测全绿 |
| F · P-1（安全子集） | 指纹跳过静止重建 → **本轮升级为槽位集哈希** | ☑ 已完成并验证 | `space_ann.rs` 用顺序无关的 `slots_hash`（`slot_hash` + `wrapping_add`，插入/删除 O(1) 前进）+ `rows.bin` sidecar 取代 `rows_fingerprint`/`built_fingerprint`；`checkpoint_after_incremental_writes_persists_without_rebuilding`、`slot_set_hash_is_order_independent_and_member_sensitive` 单测；有写入的 checkpoint 不再重建整图 |
| F · D8 删双份向量 | 后续方案兑现 | ☑ 已完成并验证 | 见 `docs/plan/ann-authoritative-vectors-design.md`：引入 `VectorAccess: Sync`，`SpaceAnn` 去 `vectors`/`ann/vectors.bin`；`rebuild_probe_and_reopen_without_vectors_file` 断言无双份向量 |
| F · D9 增量 insert/heal | 后续方案兑现 | ☑ 已完成并验证 | `write.rs::commit_records_locked` 接线 `sync_ann_incremental`；`insert_point`/`delete_point` 增量维护；`named_dense_space_incremental_ann_without_checkpoint` 端到端验证。原 A9 收敛（checkpoint 仍全量重建）已由本轮槽位集哈希撤销，详见 `ann-authoritative-vectors-design.md` A9/A10 |
| G · P-5 后台压实 | D15 保守收敛 | ☑ 已完成并验证 | `named/kind read.rs` 增 `needs_compaction()`（槽比例≥0.2 且垃圾≥1000）；worker Compact 三态分派；`maintenance_sweep` 对 named/kind 调度；`schedule_compaction` + `after_named_kind_mutation`（data.rs 五个写入口）；`tests/background_compaction_test.rs`（3 测试）；fault injection 矩阵不回退 |

> **最终验证（全部切片完成后）**：
> - `cargo test --offline -p simvec` 全绿：464 lib 单测 + 全部集成目标（含 fault injection、三个新测试文件），0 failed。（本轮 A–E 完成后为 **479 lib + 118 集成**，0 failed。）
> - `cargo build --offline --features c_api` 通过；`sh scripts/build-cli.sh` + `cargo test --offline --manifest-path cli/Cargo.toml --target-dir target` 全绿（5+2+4 测试）。
> D11 落地事实修正：`reject_exact_query_controls` 原拒绝**所有** `search_mode`（含 KNN），并非方案最初的推测"未拒绝 hnsw_ef"；实际修复为放行 KNN 模式。
> AGENTS.md 已按 §37-39 更新第 34、35 行（named/kind 加入后台压实 + by_space 状态 + checkpoint 增量持久化；named dense ANN 只存拓扑、从权威列读取、写路径增量维护），替换陈旧陈述而非追加历史。
>
> **追加轮（D8/D9，见 `ann-authoritative-vectors-design.md`）最终验证**：
> - lib 单测 466 passed（新增 `named_dense_space_incremental_ann_without_checkpoint`），0 failed。
> - `cargo test --offline -p simvec` 全部集成目标 0 failed；fault injection 矩阵 11 passed。
> - `cargo build --offline --features c_api` 通过；CLI release 构建 + 5+2+4 测试全绿。
> - `VectorAccess: Sync` / `NamedVectorAccess` 两个新模块，`SpaceAnn` 去 `vectors.bin`，无编译警告。

（状态图例：☐ 未开始 / ◐ 进行中 / ☑ 已完成并验证 / ⛔ 决策不做）
