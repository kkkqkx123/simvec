# 命名向量 / 多向量 / 稀疏向量：下一阶段方案（I / J / K / L）

> 输入：A–H 全部落地后的工作区（`e54a71b`），对照 Qdrant `23065a0`（v1.20.2）。
> 上游文档：`docs/plan/named-multi-sparse-task-list.md`（A–H 任务与验收）、`docs/plan/named-multi-sparse-fgh-execution.md`（上一轮执行记录）、`docs/analysis/named-multi-sparse-issue-list.md`（问题 ID 与残余项）。
> 本文原文只写**尚未做**的事，逐项给出「Qdrant 怎么做（文件:行）」→「simvec 现状」→「改哪个符号」→「怎么验收」→「怎么回退」。
>
> **执行状态（本轮更新，2026）：** 下方方案是当时的待办规划，现为历史记录；实际落地情况如下，以各 ADR 的「已实现」版本为准。
>
> | 切片 | 状态 | 交付记录 |
> |---|---|---|
> | I 查询语义统一 | ✅ 已实现 | `SearchQuery::score_threshold()`/`effective_limit()`/`validate_thresholds()`；见 `AGENTS.md` Score contract |
> | J ABI 表达力 | ✅ 已实现 | `simvec_search_vector_ex` + `simvec_search_options_t`；旧符号保留 |
> | K-1 稀疏字典 mmap | ✅ 已实现 | `sparse-index-type-design.md`（`SparseIndexType`/`dict.bin`/v3） |
> | K-2 `Uint8` 权重 | ✅ 已实现 | `SparseDtypeParams` 仿射参数经 `spaces.json` v3；见 `sparse-index-type-design.md` |
> | K-3a `update_slot` | ✅ 已实现 | 差分倒排原语；见 `ann-authoritative-vectors-design.md §9` |
> | K-3b patch 原地稳定 | ✅ 已实现 | `ann-authoritative-vectors-design.md §9`（`apply_patch`/`replace_point`） |
> | L Multi 量化 | ⛔ 未实现（计划要求，且本轮明确排除） | 门槛 bench 未做，无成本证据达标；见 `multi-quantization-gate.md` |
>
> 本轮 I/J/K-1/K-2/K-3a/K-3b 合并为**单个提交**（用户要求不拆分）。K-1/K-3b 的少量计划子项
> `on_disk` 别名、`SparseMemoryHint`/`madvise`、字节比垃圾判据、`mark_needs_rebuild` 降级未实现，
> 均不属 §5 验收判据，已在对应 ADR 的「未做子项」小节如实列出。L 是唯一未落地的切片，且这是
> 计划本身「门槛未达不做」的状态，不是遗漏。

---

## 0. 结论摘要

| 切片 | 内容 | Qdrant 有无对应 | 建议 |
| --- | --- | --- | --- |
| **I** 查询语义统一 | ①dense 集合忽略 `SearchMode::Range`（新发现，**是 bug**）②非有限阈值只在 named/kind 挡住 ③`TopK` 在 named/kind 仍拒绝 | Qdrant 只有 `limit + score_threshold`，无 `SearchMode` 概念 | 做。三处都归到「一条 `SearchQuery` 语义」上 |
| **J** ABI 表达力 | `simvec_search`（JSON）已能传 Range；`simvec_search_vector` 用「负值=关闭」编码阈值，**Dot/Manhattan 空间的负阈值无法表达**，且缺 `offset` | Qdrant 用 `Option<ScoreType>`（REST/JSON 里"字段缺省"即关闭） | 做。加 options 结构 + `simvec_search_vector_ex`，旧符号保留 |
| **K** 稀疏存储 | ①字典全量常驻堆 ②权重只有 f32/f16 ③patch 换槽并重倒排**全部**稀疏空间 | ①`SparseIndexType::Mmap` + `IndicesTracker` ②`Weight for u8` ③`update_vector` 原地更新 + `inverted_index.upsert(id,new,old)` 差分 | K-1、K-3 做；K-2 有条件做 |
| **L** Multi 量化 | D13 上轮定"不做"，Qdrant 有 `quantized_multivector_storage` | 有（offsets 与量化码分离） | 先出 ADR + benchmark 门槛，达标再实现 |
| — | per-posting 独立量化参数（PQ 码本） | **无**（Qdrant 稀疏侧只做 `Weight` 类型 + id bitpack，不做 PQ） | 明确不做，见 §7 |

三条硬结论：

1. **`SearchMode::Range` 在 dense 集合上是静默失效的**（实测见 §1.1），而 JSON/C ABI/CLI 都走这条路，所以这不是"未暴露的能力"，是"已经暴露但语义不对"。
2. **C ABI 的阈值表达力不足**：`score_threshold < 0` 被当作"关闭"，而 Dot/Manhattan 的对外分数可以是负数——这类空间没有任何办法表达"分数 ≥ -0.5"。Qdrant 靠 `Option` + JSON 缺省字段天然区分"没有阈值"和"阈值是 0"，C 的函数签名做不到，必须显式加一个 `has_score_threshold`。
3. **稀疏 patch 的放大来自槽位模型，不是索引实现**：Qdrant 用点 offset 原地更新，所以更新是 O(旧 nnz + 新 nnz)；simvec 每次 patch 新槽 + 墓碑旧槽，索引按槽寻址，就必须把每个稀疏空间重新倒排一遍。光做"差分更新"不够，必须让 patch 保持槽位稳定（§5.3）。

---

## 1. 现状取证

### 1.1 dense 集合忽略 `SearchMode::Range`（实测）

`src/storage/search/finish.rs:113` 读的是 `query.score_threshold`（结构体字段），不是 `query.score_threshold()`（方法，`Range` 时返回 `radius`）；`k` 也直接用 `query.offset + query.limit`（`:118`），不走 `effective_limit()`。于是只要查询是**从 JSON 反序列化来的**（`search_mode` 有值、`score_threshold`/`limit` 没被镜像），dense 集合就完全忽略 `Range`。

用一条临时探针测试实测（8 维 Cosine、40 点、`radius = 0.5`、`max_results = 3`、`limit = 10`）：

```
builder len=3   模式=B| with_range(0.5, Some(3))
mode    len=10  scores=[1.0, 0.9958, 0.9930, 0.9930, 0.9916, 0.1967, 0.1914, 0.1889, 0.1834, 0.1716]
```

`with_range()` 会把 `radius` 镜像到 `score_threshold` 字段、把 `max_results` 镜像到 `limit`，所以 builder 路径正确；纯 `search_mode` 路径返回 10 条、其中 5 条分数 < 0.5。named/kind 走的是方法（`src/named_store/read.rs:273`、`src/kind_store/read.rs:228`），所以只有 dense 有这个缺口。

`tests/named_range_search_test.rs::range_matches_dense_collection_semantics` 之所以没抓到：它用 `with_range` 构造两侧查询，正好绕开了这条路径。

### 1.2 其余取证

| 事实 | 证据 |
| --- | --- |
| 非有限阈值只在 named/kind 被挡（`fgh` 轮加的） | `src/types/query.rs::reject_exact_query_controls`；dense 无任何校验 |
| C ABI 用「负数=关闭」编码阈值 | `src/c_api/read.rs:186`（`if score_threshold >= 0.0`），头文件注释 `include/simvec.h:425` |
| `simvec_search_vector` 没有 `offset`/`max_results` | `include/simvec.h:436-444` 签名 |
| `simvec_search` 收 JSON `SearchQuery`，故 Range 已可达 | `include/simvec.h:417`、`src/c_api/read.rs:20-82` |
| CLI 的 DTO 已透传 `search_mode`/`score_threshold` | `cli/src/dto.rs:64,74` |
| 稀疏字典全量常驻堆（`term -> Vec<Chain>`） | `src/storage/postings.rs:233-270`（`SegmentMeta.terms`、`Segment.state`） |
| 稀疏权重只有 F32/F16 | `src/storage/postings.rs:78-118`（`WeightEncoding`） |
| patch 新槽 + 重倒排全部稀疏空间 | `src/named_store/lifecycle.rs:1484-1523`（`let slot = inner.points.len() as u32;` … `for (index, blob) in &stored { ... inner.index_view(...) }`） |
| payload 更新已是原地改（先例） | `src/named_store/lifecycle.rs:1252-1264`（`inner.points.get_mut(slot)`） |
| 量化以 point slot 为行 | `src/storage/space_quant.rs:181`（`write_vector(slot, vector)`）、`:159`（`rebuild(slots, access)`） |
| Multi 的物理槽在 arena | `src/storage/multi_arena.rs:107`（`put(slot, dim, values)`）、`:241`（`multi_slice`） |

---

## 2. Qdrant 对照

| 主题 | Qdrant 做法 | 文件:行 | 对 simvec 的结论 |
| --- | --- | --- | --- |
| 阈值方向 | 每个 distance 声明 `Order::{LargeBetter, SmallBetter}`，`check_threshold` 用**严格** `>` / `<` | `lib/segment/src/types.rs:359,398` | simvec 的"对外分数越高越好"已经把方向压平（`AGENTS.md:19`），只需保证**所有 store 都读同一个方法** |
| 检索模式 | 没有 `SearchMode`；只有 `limit` + `Option<score_threshold>`，所以"恰好 n 条"就是"给 limit、不给阈值" | `lib/collection/src/operations/universal_query/collection_query.rs:43,83,94` | `TopK(n)` 在语义上等价于 `limit = n` 且**不带阈值**；见 §3.3 |
| 阈值缺省 | REST/gRPC 用字段缺省表达"无阈值"（`Option`） | 同上 `:43` | C ABI 没有 `Option`，必须补 `has_score_threshold`；见 §4.2 |
| 稀疏索引形态 | `SparseIndexType::{MutableRam, ImmutableRam, Mmap}` + `full_scan_threshold` + `datatype` + `memory: Cold/Cached/Pinned` | `lib/segment/src/index/sparse_index/sparse_index_config.rs:20,80`；`types.rs:1953` | simvec 需要 `index_type`（或 `on_disk`）+ 预热提示，见 §5.1 |
| 稀疏磁盘布局 | 128 个 id 一块的 delta-bitpack + 定长块头 `{initial, offset, weights[128]}` + `remainders` + `last_id` 快路径 | `lib/sparse/src/index/compressed_posting_list.rs:25,47` | simvec 的 posting v2 已是同类设计（`BLOCK_SIZE = 128`、`slot_bits`），差距在**字典**不在块编码 |
| 稀疏字典 | 维度→稠密编号 `IndicesTracker`（JSON 持久化），mmap 索引按稠密编号直接寻址，堆上不留 term→列表 | `lib/segment/src/index/sparse_index/indices_tracker.rs:13`；`inverted_index_compressed_mmap.rs:167` | 这正是 K-1 的模板 |
| 稀疏更新 | `update_vector` 原地写存储，然后 `inverted_index.upsert(id, new, old)`：只删"旧有新无"的 term、只 upsert "新有"的 term | `sparse_vector_index/vector_index_impl.rs:138,189`；`lib/sparse/src/index/inverted_index/inverted_index_ram.rs:170` | O(旧 nnz + 新 nnz)；但前提是**点 offset 不变**，见 §5.3 |
| 稀疏权重类型 | `Weight` trait 三个实现：f32 / f16 / u8（u8 是直接 `as u8` 截断，另有 `QuantizedU8Params{min, diff256}`） | `lib/sparse/src/common/types.rs:33,59,85,113` | u8 是"声明即损失精度"，与 simvec 的 `datatype` 语义一致；见 §5.2 |
| 稀疏量化（PQ） | **不做**。稀疏侧只有 `Weight` 类型与 id bitpack，没有码本 | 同目录无 PQ 实现 | 支持"per-posting PQ 不做"的结论 |
| Multi 量化 | 子向量扁平存储 + `MultivectorOffset{start,count}`；量化码按**子向量**存，offsets 单独存放；MaxSim 在量化域打分后对候选精确 rescore | `vector_storage/quantized/quantized_multivector_storage/mod.rs:84,128,302` | 见 §6 |
| 多点更新 | 追加式 id 追踪 + 段内 offset 稳定；压实才重编号 | `id_tracker`、`segment_ops.rs` | simvec 的"新槽=新版本"是另一种取舍，改动需 ADR |

---

## 3. 切片 I：一条查询语义

**目标**：`SearchMode` 的含义与「谁在读它」解耦——dense / named / kind 对同一个 `SearchQuery` 给出同一组结果。

### 3.1 I-1 dense 应用 `effective_limit()` / `score_threshold()`（bug fix）

改动点（`src/storage/search/finish.rs`）：

```rust
// 现状 :113（finish_scored）
if let Some(threshold) = query.score_threshold {
    candidates.retain(|(score, _)| *score >= threshold);
}
// 改为
if let Some(threshold) = query.score_threshold() {
    candidates.retain(|(score, _)| *score >= threshold);
}
// 现状 :118  let k = query.offset.unwrap_or(0).saturating_add(query.limit);
let k = query.offset.unwrap_or(0).saturating_add(query.effective_limit());
```

同批检查其余读字段的地方：`src/storage/search/{ann.rs,exact.rs,quantized.rs}` 里但凡用 `query.limit` 做"取多少"的地方，一律改 `effective_limit()`；`src/memory_engine/points.rs:115` 也要一起改（它读的是字段，会与 dense 行为分叉）。

注意 **`finish_scored` 的截断语义**：`k` 只影响堆大小，最终 `skip(offset).take(limit)` 里的 `limit` 必须保持 `query.limit`（Range + `max_results` 时两者可能不同：`max_results` 是硬上限，`limit` 是页大小）。这就是 `effective_limit()` 只用于 `k`、不用于 `take` 的原因，需在代码里写清。

**验收**（新 `tests/search_mode_semantics_test.rs`）：

| 测试 | 判据 |
| --- | --- |
| `dense_range_from_json_matches_with_range` | 同一 `radius`/`max_results`，`with_range(...)` 与只设 `search_mode` 两条路径的 **id 序列与分数逐位相同**；且条数 = `max_results` |
| `dense_range_without_max_results_falls_back_to_limit` | `max_results=None` → 条数 = `limit` |
| `dense_range_threshold_is_inclusive` | 恰好等于 `radius` 的点被保留（`>=`，与 named 一致） |
| `topk_and_limit_are_the_same_query` | `TopK(5)` ≡ `limit=5, score_threshold=None`（dense，逐 id 比较） |
| `named_and_dense_agree_on_range_from_json` | 同一批数据灌 dense 与 named，纯 `search_mode` 构造，结果一致 |

### 3.2 I-2 有限值校验下沉

现状：named/kind 在 `reject_exact_query_controls` 里拒非有限 `radius`，dense 什么都不查，`score_threshold` 字段也没人查。

改法：新增 `SearchQuery::validate_thresholds()`（或并入已有 `validate_nonempty`/`validate`），规则：

1. `score_threshold()`（方法）必须是有限值，否则 `InvalidConfig("score threshold must be finite")`；
2. `Range.radius` 单独再查一次，错误文案保持既有 `"range radius must be finite"`（`tests/named_range_search_test.rs::range_rejects_non_finite_radius` 已锁定这条文案）；
3. 校验放在**所有 store 的入口**（`CollectionStore::search`、`NamedStore::search*`、`KindStore::search*`），一次调用覆盖 JSON/C ABI/CLI。

**为什么这与 Qdrant 不同、且必须不同**：Qdrant 的输入是 JSON/protobuf——JSON 规范里没有 `Infinity`/`NaN` 字面量，`serde_json` 直接解析失败，所以非有限阈值在 REST 层**结构性不可达**；gRPC 虽有 `float`，但其校验层也不额外挡。simvec 的 C ABI 与 CLI 是裸 `float`，`NaN`/`INF` 可以传进来，因此"在入口拒绝"是等价于 JSON 那层保护的必要补充，不是额外发明契约。这条要写进 `AGENTS.md`（Score contract 段后）。

**验收**：`non_finite_threshold_is_rejected_everywhere`（dense/named/kind × `INFINITY`/`NEG_INFINITY`/`NAN` × `range`/`score_threshold` 六种组合全部 `InvalidConfig`）。

### 3.3 I-3 `TopK` 归一化：放行 named/kind

Qdrant 侧不存在 `TopK`：`limit` 就是"最多几条"，阈值可选。simvec 的 `TopK(n)` 唯一额外含义是"不要阈值"，而这一点用 `limit=n` + 不设阈值已经能表达。当前 named/kind 拒绝它，造成"同一个查询在不同 store 上含义不同"。

改法（三处，都是一行级）：

1. `SearchQuery::score_threshold()`：`TopK` → `None`（目前落到 `_ => self.score_threshold`，会让 `TopK` 继承调用方顺手设的阈值，与"恰好 n 条"矛盾）；
2. `reject_exact_query_controls`：删掉 `TopK` 分支，只留 `nprobe`/量化控件的拒绝；
3. 文档：`SearchMode::TopK` 的 doc comment 写明等价式 `TopK(n) ≡ limit = n ∧ score_threshold = None`，以及"named/kind 上它只是 `KNN` 的别名"（`AGENTS.md` 同步）。

**风险**：这是**放宽**，不是收紧——旧代码如果依赖"named/kind 报 `InvalidConfig`"来分支，会静默改为成功。可接受：仓库处于 0.x、无 legacy 兼容承诺（`AGENTS.md:26-28`），且这类"靠报错分支"的用法本身就是 bug。

**验收**：`topk_is_accepted_on_named_and_ignores_threshold`（带 `score_threshold=0.99` 的 `TopK(5)` 仍返回 5 条）+ 反转既有 `topk_search_mode_is_still_rejected`（改成 `topk_search_mode_matches_limit_without_threshold`）。

---

## 4. 切片 J：阈值与 Range 的表达力

### 4.1 J-1 JSON 路径已是完整实现，只缺文档与绑定测试

`simvec_search(engine, collection, query_json, out)` 反序列化 `SearchQuery`，所以：

```json
{"vectors":[{"data":{"Dense":[...]}}],
 "limit":10,
 "search_mode":{"Range":{"radius":0.5,"max_results":20}}}
```

在 named/kind 上**现在就能用**。要做的是：

1. `include/simvec.h` 里 `simvec_search` 的注释补一段 `search_mode` 的三种形态（`TopK` 仅 dense、`KNN`、`Range`），并给一个 JSON 例子；
2. `docs/binding-matrix.md` 增一行"Range 检索（经 JSON 查询）"，注明五个绑定都可传，无需新符号；
3. 每个绑定加一条 smoke：Go/JS/Python 传上面的 JSON 断言 `max_results` 生效；Java/R 至少断言"不报错且条数 ≤ max_results"（这两个绑定层历史上只做符号透传）。

这一条**不改头文件签名**，因此 `git status --short include/` 在 J-1 提交里必须为空。

### 4.2 J-2 `simvec_search_vector_ex`：把"有没有阈值"显式化

现状问题：`if score_threshold >= 0.0` 把负数当"关闭"。Dot/Manhattan 的对外分数可为负，于是 `score ≥ -0.5` 无法表达；同时 `offset`/`max_results` 也没有入口。

新增（保留旧符号，旧符号内部改为调用新函数，`has_threshold = score_threshold >= 0.0` 保持行为不变）：

```c
typedef struct simvec_search_options_t {
    uint32_t struct_size;      /* = sizeof(simvec_search_options_t)，用于前向兼容 */
    uint32_t abi_version;      /* = 1 */
    uint64_t limit;            /* 页大小 */
    uint64_t offset;           /* 跳过条数 */
    int      has_score_threshold; /* 0 = 关闭阈值；1 = 使用下一字段 */
    float    score_threshold;  /* 对外分数的下界（含等于） */
    uint64_t max_results;      /* 0 = 退化为 limit（即 Range 的 max_results=None） */
    int      with_payload;
    int      with_vector;
} simvec_search_options_t;

int simvec_search_vector_ex(struct simvec_engine_t *engine,
                            const char *collection,
                            const float *vector,
                            uintptr_t vector_len,
                            const simvec_search_options_t *options,
                            const char *filter_json,
                            char **out);
```

要点：

- `struct_size` 让后续加字段不破二进制（调用方只填自己认识的字节数；实现按 `min(struct_size, sizeof)` 读）；
- `has_score_threshold` 是**唯一**区分"无阈值"与"阈值 0/-0.5"的办法，与 Qdrant 的 `Option` 一一对应；
- `max_results > 0` 时内部构造 `SearchMode::Range { radius: threshold, max_results: Some(n) }`，否则构造 `KNN`/默认；
- 按 `AGENTS.md:22-23`：改头文件 → `cargo build --features c_api` 重新生成 → 提交 `include/simvec.h` → 同步 `docs/binding-matrix.md`（计数 +2：结构体与函数）→ 五个绑定各加包装（Go `SearchVectorEx`、Python `search_vector_ex`、JS `searchVectorEx`、Java JNI 桥、R `.Call`）。

**验收**：`c_api_search_options_test`（Rust 侧直接调 FFI：`has_threshold=0` 且 `score_threshold=-1` 时**不**过滤；`has_threshold=1, threshold=-0.5` 在 Dot 空间返回正确的子集；`struct_size` 传旧长度不崩）；`git diff --stat include/simvec.h` 非空且只含新增；绑定 smoke 各一条。

**回退**：旧符号不动，删新符号即回到现状；头文件与绑定同提交。

### 4.3 J-3 CLI 一次性参数

CLI 的 batch/JSON 模式已经能传 `search_mode`（`cli/src/dto.rs:74`），但一次性命令只有 `--limit`。补 `--offset`、`--radius`、`--max-results`、`--threshold`（`--radius` 与 `--threshold` 互斥，前者映射 `Range`，后者映射 `score_threshold` 字段），并保证 `simvec --help` 里写出「负分数空间必须用 `--threshold` 且不加 `--no-threshold`」这类陷阱说明。

**验收**：`tests/smoke.rs` 增一例：`--radius 0.5 --max-results 3` 输出条数 = 3。

---

## 5. 切片 K：稀疏存储

### 5.1 K-1 字典 on_disk（对应 Qdrant `SparseIndexType::Mmap`）

**现状**：`Postings` 每段的 `State` 里持有 `term -> Vec<Chain>`，`open` 时把 manifest 的 term 表全部读进内存（`src/storage/postings.rs:233-270`）。百万 term 的集合，仅字典就要几十 MB 常驻，且与"冷数据不占内存"的目标冲突。

**Qdrant 的路子**（可直接照搬结构）：

1. 维度→稠密编号 `IndicesTracker`（`dim -> DimOffset`，JSON 持久化）；
2. 倒排文件头 `InvertedIndexFileHeader{posting_count, vector_count, total_sparse_size}`；
3. 按稠密编号直接寻址的定长头数组（mmap），posting 列表体在其后按偏移读取；
4. `memory: Cold | Cached | Pinned` 表达预热策略（`Cold` 不预读，`Cached` 启动时 `madvise(WILLNEED)`）。

**simvec 落地步骤**：

1. `VectorSpaceConfig::Sparse` 增 `index_type: Option<SparseIndexType>`（`MutableRam` 默认 / `Mmap`）、`on_disk` 兼容别名；`spaces.json` 随之升版本（派生数据，旧版本按 `AGENTS.md:26-28` 拒绝重建，不写迁移）。
2. `postings::Manifest` 的 term 表从"每 term 的链列表"改为"`term_id -> header{offset, len, count}` 的定长项"，`term_id` 在 checkpoint 时按现有 bucket 顺序分配并持久化（无需 `IndicesTracker`——simvec 的 term 就是 u32 维度值，可直接用有序数组 + 二分，避免多一份 JSON 状态）。
3. `Postings::open` 分两条路径：`MutableRam` 保持现状（堆上 `BTreeMap<u32, …>`）；`Mmap` 只 mmap 头数组 + 体文件，读路径按 `term` 二分定址后读偏移，`cursor` 直接在 mmap 上迭代（顺带解决 issue-list 里 `Postings::cursor` 物化分配的残余）。
4. 写路径：`Mmap` 模式下 `index()` 先落到 `pending`（现有机制），checkpoint 时一次性写出新段——与现有 `merge_chains` 的提交点一致，不改 WAL/checkpoint 顺序。

**验收**：

| 测试 | 判据 |
| --- | --- |
| `mmap_postings_match_ram_results` | 同一数据、同一查询集（含多词、IDF、过滤、负权重），两种 `index_type` 的 TopK id 与分数 1e-4 内一致 |
| `mmap_postings_open_is_cold` | 冷开 10 万 term 的段，`mapped_bytes() > 0` 且**不读**体文件（用 `#[cfg(test)]` 读计数验证，参照 `TYPED_GETS` 做法） |
| `mmap_postings_survives_reopen_and_compaction` | 重开与压实后结果不变；压实重建段后仍是 `Mmap` |
| `sparse_index_type_round_trips_in_config` | `spaces.json` 往返 + 旧配置缺字段时默认 `MutableRam` |

**回退**：`index_type` 是派生数据配置，改成 `MutableRam` 即回到堆上实现；旧段文件按版本拒绝重建。

### 5.2 K-2 稀疏 `u8` 权重（有条件做）

Qdrant 的 `Weight for u8` 是 `value as u8` 直接截断（`lib/sparse/src/common/types.rs:85`），另有 `QuantizedU8Params{min, diff256}` 用于带缩放的场景。

simvec 的约束更严：`AGENTS.md` 要求"分数由权威向量精确重算"。稀疏空间里权重**就是**权威向量，所以 u8 只能是"**声明即权威**"——与 dense 的 `Uint8` dtype 同构（`dtype.rs:23` 已有 scale/zero-point 语义）。因此：

- 该空间声明 `datatype: uint8` 时，blob 里存 u8 + 每空间 `scale`/`zero_point`（写进 `spaces.json`），postings 的 `WeightEncoding::Uint8` 只做 1 字节乘子；
- 没声明 u8 的空间**一律不降精度**，不存在"悄悄量化"；
- 不做 per-term 或 per-block 的独立缩放：收益（几十字节）远小于复杂度。

优先级：低。触发条件写死为"某空间 nnz 大、权重动态范围小（如 TF-IDF 归一化后 ≤ 1）且磁盘成为瓶颈"，先跑 `QUICK=1` 对比再决定。

**验收**：`uint8_sparse_weights_round_trip`（写入-重开-搜索，与写入前的 f32 结果在 `1/255` 量级内一致，且**同一空间内**误差上界可由 `scale` 推出）；`uint8_sparse_requires_explicit_datatype`（默认仍是 f32，配置未声明时不产生 u8 段）。

### 5.3 K-3 patch 保持槽位稳定 + postings 差分（P-6 的真正解法）

**为什么只做差分没用**：现在 patch 走"新槽 + 墓碑旧槽"（`lifecycle.rs:1484`），postings 按槽寻址，所以哪怕只改 payload 里一个字段，也要把新槽在每个稀疏空间重新倒排一次（`:1506-1523`）。Qdrant 的 `upsert(id,new,old)` 之所以便宜，是因为点 offset 不变。

**方案（两步，第二步需 ADR）**：

**K-3a（可独立合）`Postings::update_slot(old_slot, new_slot, indices, values)`**

- 语义：把 `old_slot` 上"不再出现的 term"删掉，把 `new_slot` 的 term upsert 进去；同时**删除** `new_slot` 在其它 term 上的残留（防重放）。
- 前提：老槽的 term 集合可从**旧 blob** 解出（patch 时旧 blob 还在，`existing.blobs` 已在手）。
- 效果：O(旧 nnz + 新 nnz)，替代"整向量重新解析 + 逐 term 索引"，但**仍要处理全部稀疏空间**（因为新槽每个空间都换了槽号）。所以单独做 K-3a 只省常数，不省空间数。

**K-3b（ADR）patch 原地更新**

- `apply_patch` 不再分配新槽：直接 `store_space()` 追加新 blob，改 `inner.points[slot].blobs`（与 payload 更新的既成做法一致，`lifecycle.rs:1252-1264`）；Multi 空间仍走 arena 新物理槽（arena 是 append-only，`multi_arena.rs:107`），只更新 `arena_slots` 指针。
- 稀疏：对**被 patch 的空间**调 `update_slot(slot, slot, …)` 做差分；未 patch 的空间**零工作**。
- HNSW：槽位不变但向量变了，必须"摘除 + 重插"该节点（等价 `heal` 的反向操作）。这是本方案唯一的实质风险：`remap.rs`/`build.rs` 都需要一个 `replace_node(slot, access)` 入口，且要保证并发读看到的是"旧图旧向量"或"新图新向量"，不能是新图旧向量。
- 版本/快照：`meta.next_slot` 不再随 patch 增长，压实收益、`live_count` 语义、`needs_compaction` 的垃圾比判据都要重新校准（垃圾比从"槽比"变成"字节比"，`blob_garbage_bytes` 已有，正好用上）。

**ADR 要回答的三个问题**（写进 `docs/plan/ann-authoritative-vectors-design.md`）：

1. 并发读的原子性：`inner.points[slot].blobs` 原地改 + `blob` 追加，读者若持旧 `inner` 快照会读到旧 blob 引用（仍在文件里、未被回收），是否可接受？（答案应为：可接受，前提是 blob 永不原地改写——现在是 append-only，成立。）
2. WAL 重放的确定性：`PatchNamedVectors` 重放时槽位是否必然一致？（是的，槽位由 `reverse` 决定，不依赖分配顺序。）
3. 压实与 `next_slot` 的耦合：`next_slot` 只由 upsert 推进后，`slots_hash`/图迁移是否仍成立？（`remap` 与 `slots_hash` 只看活槽集合，成立。）

**验收**：

| 测试 | 判据 |
| --- | --- |
| `patch_keeps_slot_and_updates_postings` | patch 后 `reverse[id]` 不变、`live_count` 不变、旧 term 不再命中、新 term 命中、未 patch 空间 postings 未被重写（`#[cfg(test)]` 计数） |
| `patch_does_not_reinvert_untouched_spaces` | 5 个稀疏空间、只 patch 1 个：重倒排次数 = 1 |
| `patch_relinks_ann_node_in_place` | patch 后 ANN 召回不降（同 `compaction_preserves_ann_recall_and_reload` 的判据）、`node_count` 不变、无悬空边 |
| `patch_replay_is_deterministic` | 只放 WAL 重放（不走 patch 入口）与在线 patch 的最终状态逐点相同 |
| 回归 | `tests/concurrency_test.rs`、`tests/recovery_test.rs`、`named_patch_*` 语义测试、CLI 全绿 |

**回退**：K-3b 是独立提交，回退即回到"新槽 + 重倒排"；K-3a 的 `update_slot` 保留也无害（新槽路径下等价于 `index_view`）。

---

## 6. 切片 L：Multi 量化（D13）——先 ADR，后实现

**Qdrant 的证据**：多向量量化是**逐子向量**做的，offsets 与量化码分开存放（`MultivectorOffset{start, count}` 存在独立文件/存储），MaxSim 在量化域算出候选，再对候选做精确 rescore（`quantized_multivector_storage/mod.rs:84,128,302`）。这解释了为什么它可行：量化域只承担"粗筛"，不承担最终分数。

**simvec 的对应改造点**：

1. `SpaceQuant` 目前按 point slot 一行（`space_quant.rs:181`）。Multi 空间要按 **arena 物理槽**一行：`put(slot, dim, values)` 是子向量级追加（`multi_arena.rs:107`），量化码同理按 arena slot 追加，`offsets` 由 `arena_slots` + arena 内的 `{start, count}` 给出（现有 `multi_slice` 已能解出子向量区间）。
2. `spaces.json` 的 Multi 空间放开 `quantization`（现在被 `supports()` 拒，`space_quant.rs:230`），并把 quant 目录的命名从 `spaces/<space>/quant/` 改为按 arena 分段（或沿用但按 arena slot 寻址）；格式版本 +1。
3. 打分：量化域 MaxSim = 对每个 query 子向量取"与全部 doc 子向量量化内积"的最大值再求和；候选集扩 oversampling 后按精确向量重算（沿用 `QuantizationSearchParams::default_rescore` 的既有约定）。
4. 门槛（写死，不达标不做）：`benches` 里加 `multi_quant_recall`，要求 **recall@10 ≥ 0.95 × 精确 MaxSim**、内存降至 1/3 以下、端到端延迟不劣于精确路径的 1.2 倍。

**为什么值得单列 ADR**：它同时动"磁盘格式（新目录/版本）+ 打分语义（量化域 MaxSim 的 rescore 边界）+ 压实（arena 重排后量化码必须跟着重排，否则码与子向量错位）"。第三条是上轮 G-2 的同类问题：**任何按物理槽寻址的派生数据，都必须在压实里跟着重映射**——量化码重编码比重建图便宜，但不能漏。

**验收**：`multi_quant_matches_exact_top10`（量化路径的 rescore 结果与精确路径 1e-4 内一致）、`multi_quant_survives_compaction`（压实后召回不降）、`multi_quant_is_opt_in`（未配置时零行为变化）。

---

## 7. 明确不做

| 项 | Qdrant 是否有 | 理由 |
| --- | --- | --- |
| per-posting 独立量化参数（PQ 码本、per-block 缩放） | **无**。稀疏侧只有 `Weight` 类型（f32/f16/u8）+ id bitpack | 稀疏权重是权威数据，PQ 会改分数契约；Qdrant 也没做，做它等于自创一套需要 ADR 的格式 |
| 为 Range 新增 `simvec_range_*` 一族符号 | 无对应（REST 只有 `score_threshold`） | JSON `SearchMode` 已覆盖；符号面越小越好 |
| 把 `TopK` 扩展成"带 per-term 预算"之类的新语义 | 无 | `limit` + 阈值已完备，再扩只会让三端语义继续分叉 |
| dense 的阈值语义改成"内部距离下界" | 无（Qdrant 统一在 `Order` 上） | 会破坏既有对外契约；方向由 `distance_order` 一类的东西在**内部**处理即可，simvec 已把方向压平 |
| 段级压实 / 集群能力 | 有（Qdrant 有 segment 与分布式） | 本地库范围外，`PayloadStore::put_at` 原地写是硬阻塞 |

---

## 8. 提交拆分与验收

| # | 提交 | 切片 | 独立可回退 | 验收命令 |
| --- | --- | --- | --- | --- |
| 1 | `fix(search): honor SearchMode on dense collections` | I-1 | 是 | `cargo test -p simvec` + 新 `search_mode_semantics_test`（5 例） |
| 2 | `fix(query): validate finite thresholds in one place` | I-2 | 是 | 同上（6 种非有限组合） |
| 3 | `feat(query): accept TopK on named/kind as limit alias` | I-3 | 是 | 同上；反转既有的 `topk_search_mode_is_still_rejected` |
| 4 | `docs(bindings): document Range via JSON query` | J-1 | 是 | `git status --short include/` 必须为空；绑定 smoke |
| 5 | `feat(c_api): explicit threshold options for vector search` | J-2 | 是（旧符号保留） | `cargo build --features c_api`；`git diff --stat include/` 仅新增；五绑定 smoke |
| 6 | `feat(cli): offset/radius/max-results flags` | J-3 | 是 | CLI `tests/smoke.rs` |
| 7 | `perf(sparse): mmap the postings dictionary` | K-1 | 是（配置切换） | 4 例新测试 + `tests/named_quantized_ann_test.rs` 等回归 |
| 8 | `perf(sparse): diff-based posting update on patch` | K-3a | 是 | `patch_does_not_reinvert_untouched_spaces` 等 |
| 9 | `refactor(named): keep slots stable across patches`（ADR 同提交） | K-3b | 是 | `patch_relinks_ann_node_in_place`、`patch_replay_is_deterministic`、并发/恢复回归 |
| 10 | `feat(sparse): uint8 posting weights`（可选） | K-2 | 是 | 2 例新测试 + 误差上界 |
| 11 | `feat(multi): quantized sub-vector storage`（ADR 先行） | L | 是 | 3 例新测试 + bench 门槛 |

共同约束：每步 `cargo test -p simvec --offline --ignore-rust-version` 全绿；涉及 C ABI 的步骤必须重新生成 `include/simvec.h` 并同步 `docs/binding-matrix.md` 与五个绑定；磁盘格式变更只碰派生数据，且用版本号表达、不写 legacy 读路径。

**建议顺序**：I（3 个提交，一天量级）→ J（3 个）→ K-1 → K-3a → K-3b → K-2 → L。I 先行是因为它修的是**已经在对外暴露**的语义错误（C ABI 传 JSON 就能触发）；K-3b 放后面是因为它需要 ADR 与并发回归，风险最高。

---

## 9. 风险与依赖

| 风险 | 影响 | 处置 |
| --- | --- | --- |
| I-3 放宽 `TopK` 让"靠报错分支"的调用方静默改变行为 | 低 | 0.x 无兼容承诺；变更写进 `AGENTS.md` 与绑定的 changelog |
| J-2 加结构体后绑定需同步，否则 Python/Java 侧调用旧函数仍受"负数=关闭"限制 | 中 | 同提交改五绑定；旧符号保留一个版本 |
| K-1 把字典搬到 mmap 后，`cursor` 物化问题解决了，但**冷读**放大（每次查询多次缺页） | 中 | 提供 `Cached` 预热 + bench 自比；默认仍 `MutableRam` |
| K-3b 原地 patch 与既有"追加式槽位"假设冲突（压实判据、垃圾比、ANN 重链） | 高 | ADR + 独立提交 + 并发/恢复回归；必要时退回 K-3a |
| L 的量化码在压实里漏重映射 → 码与子向量错位 | 高 | 压实测试必须覆盖"Multi + 量化 + 删 30%"，参照 G-2 的 `remap_into` 模式 |
| Qdrant 参照漂移（对照 commit `23065a0`） | 低 | 所有引用都带文件:行，升级时按行号复核 |
