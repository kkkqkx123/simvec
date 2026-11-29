# 命名向量 / 多向量 / 稀疏向量：下一阶段（F / G / H）细化修改方案

本文是 `docs/plan/named-multi-sparse-task-list.md` §8 的展开：A–E 已落地（479 lib + 118 集成全绿），剩下 F / G / H 三个切片，逐项写到「改哪个符号、改成什么、为什么这样取舍、怎么验收、怎么回退」。

- 问题来源：`docs/analysis/named-multi-sparse-issue-list.md`（C-7、F1/F2、D15）
- 阶段级状态：`docs/plan/named-multi-sparse-remediation.md`
- 代码基线：本轮 A–E 完成后的工作区（`be27483` + A–E）

建议顺序：**F → G-1 → G-2 → H**。F 独立且低风险，可先合；G-2 是 H 的前置（不迁移图，压实 publish 阶段仍要 `O(N log N)` 重建，H 的收益不成立）；G-1 与 G-2 无依赖，可并行但不建议同提交。

> **执行状态**：本计划已全部落地（`0bb47d1` → `313d374`，5 个提交）。实际改了什么、与本文的偏差及原因、验收证据见 `docs/plan/named-multi-sparse-fgh-execution.md`；本文保持原样作为方案存档。

---

## 0. 现状取证（本文所有改动的锚点）

| 事实 | 证据 |
| --- | --- |
| named/kind 拒绝 `TopK`/`Range`，只放行 `KNN` | `src/types/query.rs:484-497`（`reject_exact_query_controls`）；调用点 `src/named_store/read.rs:196`、`src/kind_store/read.rs:158` |
| Range 的语义在 query 层已经就位 | `effective_limit()`（`query.rs:381-391`）、`score_threshold()`（`:400-405`）、`with_range()`（`:418-428`） |
| 读路径已按 `score_threshold()` 过滤、再按 `offset+limit` 截断 | `src/named_store/read.rs:273,466,472`、`src/kind_store/read.rs:228,321,327` |
| 融合路径已经为 Range 预留了每路预算逻辑 | `src/named_store/read.rs:540-544`（`Some(SearchMode::Range { max_results, .. }) => *max_results = Some(budget)`） |
| dense 集合的 Range 没有任何测试 | `grep -rn "with_range\|SearchMode::Range" tests/` 无命中 |
| `VectorAccess` 只有 query→slot 的 `distance_to`，没有 slot→slot | `src/index/vector_access.rs:26-52` |
| typed named 源的解码分配点 | `src/named_store/vector_access.rs:132-147`（`get` → `Cow::Owned`）、`:153-175`（`distance_to` → `SCORE_SCRATCH`） |
| 构建/修复仍按候选调用 `get()`（typed 即每次一个 `Vec`） | `src/index/hnsw/build.rs:334,345,408,418`；`src/index/hnsw/heal.rs:75,84,95` |
| `HnswIndex::distance` 就是 `distance::distance(metric, a, b)` | `src/index/hnsw.rs:517-519` |
| 压实全程持 `gate` + `inner`，publish 末尾还要 `build_ann_map_open` + `rebuild_ann` + 重建 payload 索引 | `src/named_store/lifecycle.rs:603-673`（`compact`）、`:690-790`（`stage_compaction`） |
| 读只取 `inner`，写取 `gate` 再取 `inner` | `src/named_store/read.rs:196,213`；`src/named_store/write.rs:106-107,117-118` |
| `Inner` 只有 6 个字段，可快照 | `src/named_store.rs:82-94` |

---

## 1. 总览

| 切片 | 目标 | 主要文件 | 风险 | 是否改磁盘格式 | 是否改 C ABI |
| --- | --- | --- | --- | --- | --- |
| F | named/kind 支持 `SearchMode::Range` | `types/query.rs`、2 个 read.rs、1 个新测试文件 | 低 | 否 | 否 |
| G-1 | build/heal 的 typed 解码从 O(候选) 降到 O(节点) | `index/vector_access.rs`、`index/hnsw/{build,heal}.rs`、`named_store/vector_access.rs` | 中 | 否 | 否 |
| G-2 | 压实用 `old_to_new` 迁移图拓扑，不再全量重建 | 新 `index/hnsw/remap.rs`、`storage/space_ann.rs`、`named_store/lifecycle.rs` | 中高 | 否（写同一 `hnsw.bin`） | 否 |
| H | 压实期间读不阻塞 | `named_store/lifecycle.rs`、`named_store.rs` | 高 | 否 | 否 |

共同约束沿用 `named-multi-sparse-task-list.md` §0：不引入 legacy 读路径、派生文件损坏只能降级、checkpoint/压实的刷盘顺序不变、`cargo test -p simvec` 全绿、CLI 只用公开 API。

---

## 2. F：named / kind 的 Range 搜索（C-7）

### 2.1 为什么是一行判断 + 测试

Range 在 simvec 里的实现方式是「`radius` 即 `score_threshold`，`max_results` 即 `limit`」，这两条映射已经在 `SearchQuery` 上实现（`query.rs:400-405,381-391`），且 named / kind 的读路径已经在**候选打分后**统一做 `score < threshold → 丢弃`（`named_store/read.rs:466`、`kind_store/read.rs:321`），再做 `truncate_topk(offset, limit)`。

也就是说，被拒的原因只剩一个**前置白名单**：`reject_exact_query_controls` 把 `Range` 和 `TopK` 一起当成 dense 专属。密集集合的 Range 甚至没有任何测试，所以这不是「缺实现」，是「缺放行 + 缺验收」。

### 2.2 三条语义决定（写完再改代码）

1. **Range 与 dense 逐位对齐**，不自创语义：`radius` 为**分数下界**（对外分数越高越好，`AGENTS.md:19`），`max_results: None` 时上限退化为 `query.limit`（默认 10）。这条与 dense 完全一致，验收里用同数据同参数和 dense 结果集对比。
2. **`TopK(n)` 仍然拒绝**：`TopK` 的语义是「无视阈值，恰好返回 n 条」，与 named/kind 的「阈值 + 上限」模型不同源。本轮只放开 `Range`，把 `TopK` 留着，避免把语义分歧藏进一次放行里。
3. **拒绝非有限 `radius`**：`score < +inf` 恒真，`radius = +inf` 会静默清空结果，`NaN` 同理。dense 现在有这个坑，named/kind 在放行时顺手挡住（`!radius.is_finite()` → `InvalidConfig`），并在文档里注明 dense 侧行为未变（不在本轮修，避免改既有语义）。

### 2.3 改动清单

1. `src/types/query.rs:484-497` `reject_exact_query_controls`：
   - `unsupported_mode` 只保留 `Some(SearchMode::TopK(_))`；
   - 新增 `Range` 的 `radius.is_finite()` 校验，失败返回
     `VectorSearchError::InvalidConfig("range radius must be finite")`；
   - 错误文案从 `"TopK/Range search modes, nprobe and quantization controls only apply to dense collections"` 改为 `"TopK search mode, nprobe and quantization controls only apply to dense collections"`；
   - 文档注释同步：说明 `Range` 为什么可以放行（阈值 + 上限已由读路径统一实现），以及 `TopK` 为什么还不行。
2. **不改** `named_store/read.rs` / `kind_store/read.rs` 的候选循环：阈值与截断已就位。唯一需要留意的是 sparse 分支的 `top_k = offset + limit`（`read.rs:287`）——阈值过滤发生在 top-k 之后，`offset+limit` 是最终页的超集，语义正确，不额外扩预算。
3. **不改** C ABI：`include/simvec.h` 没有 range 参数，`cli/` 与绑定也不暴露 Range，因此本轮无头文件与 `docs/binding-matrix.md` 变更（验收里用 `git status --short include/` 空来证明）。
4. 文档：`AGENTS.md` 的 ANN/查询边界段补一句「`TopK` 仍是 dense 专属；`Range` 在 named/kind 上等价于 `score_threshold + limit`，`radius` 必须是有限值」；`docs/binding-matrix.md` 不动（C ABI 未变）。

### 2.4 验收

新文件 `tests/named_range_search_test.rs`（named dense / sparse / multi 各 1 个空间，200 点，dim 8）：

| 测试名 | 判据 |
| --- | --- |
| `range_returns_exactly_the_points_above_radius` | 与「暴力枚举所有点、保留 `score >= radius`、按分数降序取 `max_results`」**集合相等**，不是只比数量 |
| `range_max_results_caps_the_result_set` | `max_results = 3` → 恰好 3 条，且是全域分数前 3 |
| `range_without_max_results_falls_back_to_limit` | `max_results: None` + `limit = 5` → 5 条，与 dense 同参数结果条数一致 |
| `range_on_sparse_space_matches_bruteforce` | sparse 空间同一判据（Dot） |
| `range_on_multi_space_matches_bruteforce` | multi 空间同一判据（MaxSim） |
| `range_respects_filter_and_offset` | `filter` 先筛、`offset` 后跳，结果 = 暴力枚举 + 同一顺序 |
| `range_matches_dense_collection_semantics` | 同一份数据灌入 dense 集合与 named 集合，同参数下分数序列在 1e-4 内一致、id 顺序一致 |
| `range_rejects_non_finite_radius` | `f32::INFINITY` / `f32::NAN` → `InvalidConfig` |
| `topk_search_mode_is_still_rejected` | `SearchMode::TopK(5)` → `InvalidConfig`（守卫没被顺带放开） |
| `range_is_allowed_on_kind_collections` | 同一批断言在 `KindStore`（sparse/multi）上成立 |

回归：`cargo test -p simvec` 全绿；`git status --short include/` 为空。

### 2.5 回退

纯逻辑改动：把 `Range` 加回 `unsupported_mode` 即恢复原行为；无格式、无 ABI、无数据迁移。

---

## 3. G：typed 构建/修复的分配，与压实图迁移

两个子切片共用一个新能力：**slot→slot 距离**。先说能力，再说两处消费。

### 3.1 G-0（前置）：`VectorAccess::distance_between`

现状 `VectorAccess` 只有 `distance_to(global_slot, query, metric)`（`index/vector_access.rs:38-52`），是「查询向量 vs 节点」；图构建/修复需要「节点 vs 节点」，于是调用方只能 `get()` 两侧再自己 `distance()`——typed 源在 `get()` 里返回 `Cow::Owned`（`named_store/vector_access.rs:141-146`），每对候选一次堆分配。

改动（`src/index/vector_access.rs`）：

```rust
/// Internal distance between two stored vectors. Default materializes both
/// through `get()` (zero-copy for mmap/F32 sources); typed sources override
/// it to decode into two reused scratches, so a pair costs no allocation.
fn distance_between(
    &self,
    a: u64,
    b: u64,
    metric: crate::types::DistanceMetric,
) -> Option<f32> {
    let va = self.get(a)?;
    let vb = self.get(b)?;
    Some(crate::distance::distance(metric, &va, &vb))
}
```

`NamedVectorAccess` 覆盖实现要点（`src/named_store/vector_access.rs`）：
- 新增第二个 thread-local `PAIR_SCRATCH`（`RefCell<Vec<f32>>`），与现有 `SCORE_SCRATCH` 并列——两次解码必须各自持有缓冲，共用一个会别名冲突；
- F32 分支仍然零拷贝借用（`decode_vector` 返回 `VectorView::Dense(&[f32])`），走 `distance(metric, a, b)`；
- typed 分支：`decode_typed_into(a → PAIR_A)`、`decode_typed_into(b → PAIR_B)`，在同一个 `with` 闭包里算完距离，切片不逃逸；
- 语义必须与 `self.distance(&va, &vb)` 逐位一致（`distance` 就是 `distance::distance`，`hnsw.rs:517-519`），验收用 1e-4 对齐（`AGENTS.md:21`）。

### 3.2 G-1：build/heal 改用 `distance_between`

替换点（每一处都是「取两个已存向量算距离」）：

| 文件:行 | 现状 | 改为 |
| --- | --- | --- |
| `index/hnsw/build.rs:334-350` | 候选 `get` 一次，逐个已选 `get` 一次 | `cand` 侧保留一次 `get`（它是本次插入的查询向量），已选侧改 `access.distance_between(s.slot + slot_base, cand.slot + slot_base, self.metric)` |
| `index/hnsw/build.rs:408-425` | 溢出重选时 `get(neighbor)` + 每个邻接 `get` | `nv` 保留（作为查询），邻接改 `distance_between` |
| `index/hnsw/heal.rs:75-101` | `get(peer)` + 每个候选 `get` | `peer` 保留，候选改 `distance_between(peer_slot + slot_base, existing + slot_base, self.metric)` |

保留 `get()` 的三处（`build.rs:73,208`、`heal.rs:75`）是「一次插入/一次修复一个节点」的查询向量，属于 O(节点) 而非 O(候选)；要继续压到零分配需要让搜索接受 slot 而非切片（改内核签名），不在本切片。

验收（`#[cfg(test)]` 计数器，参考现有 `QUANTIZED_PROBES` 的做法）：
- 在 `NamedVectorAccess::get` 的 **typed 分支**加 `static TYPED_GETS: AtomicU64`，测试读前后差值；
- `named_store` 单测 `typed_heal_decodes_once_per_peer`：建 64 点 typed 图，`delete_point` 一个高度数节点，断言 `TYPED_GETS` 增量 ≤ `2 + cap`（改动前是 `1 + cap + cap` 量级）；
- `tests/named_typed_ann_test.rs`（若已有则复用）加 `typed_build_decode_count_is_linear_in_nodes`：`rebuild_from_access` 后 `TYPED_GETS == 节点数`（+ 少量常数），证明没有按候选解码；
- 准确性守卫：`distance_between_matches_materialized_distance`（f32 与 uint8 两种 dtype，1e-4）；
- 全量 `cargo test -p simvec` 与 `tests/quantization_recall_test.rs` 不回退。

回退：单提交回退，图格式未动。

### 3.3 G-2：压实用 `old_to_new` 迁移图拓扑

**现状**：`compact()` 在 publish 后重建空 `SpaceAnn` 再 `rebuild_ann(&inner)`（`lifecycle.rs:661-666`），对每个 dense 空间从权威列全量 `HnswIndex::build_from_access`（`space_ann.rs:249-263`）。压实把活槽重排成稠密前缀（`meta.next_slot = live_count`），所有 slot 都变，所以槽位集哈希必然不等——即使图拓扑完全可复用。

**改动 1：`stage_compaction` 产出映射**（`lifecycle.rs:690-790`）
- 新增 `let mut remap: Vec<Option<u32>> = vec![None; inner.points.len()];`，在 `let slot = points.len() as u32;` 之后立即 `remap[old_slot] = Some(slot);`；
- `StagedNamedState`（`lifecycle.rs:36-44`）加字段 `remap: Vec<Option<u32>>`；
- 索引长度 = 旧 `points.len()`，`None` 表示该旧槽已死。

**改动 2：`HnswIndex::remap_topology`**（新文件 `src/index/hnsw/remap.rs`，与 `build/heal/persist` 平级）

```rust
/// Rebuild the graph with new node ids, keeping topology. Returns Ok(None)
/// when the graph cannot be migrated safely (no entry point, dim/metric
/// mismatch, or every entry-level node was tombstoned), so the caller can
/// fall back to a full rebuild.
pub(crate) fn remap_topology(&self, old_to_new: &[Option<u32>]) -> Result<Option<Self>>
```

实现要点：
1. 逐旧槽：`Some(node)` 且 `old_to_new[old] == Some(new)` → 在 `nodes[new]` 放一份**深拷贝**的 `Node`，邻接逐层 `map(old_to_new)` 过滤掉已死邻居、`dedup`、保持层数不变（长度 ≤ `layer_cap` 不变）；
2. 入口点：`EntryPoint.slot` 经映射重算；若原入口已死，取「最高层且存活」的节点作为新入口（与原 `heal` 的入口重建规则一致）；一个都不剩 → `Ok(None)`；
3. `drop` 掉所有旧 id 的邻接引用（映射不到的一律丢弃），并把「丢失过至少一条边」的节点 id 收集成 `orphaned` 返回给调用方用于二次修复；
4. 计数器、`built_at_live_count`、`rng`：新实例用与 `build` 相同的确定性种子（`collection` 名 + dim + 行数哈希），`built_at_live_count` 置为新行数；
5. 不改 `PersistedHnsw` 格式：迁移结果照样走 `save_hnsw_at`，版本号不变（拓扑仍是「节点 id = global slot」）。

**改动 3：`SpaceAnn::adopt_remapped`**（`src/storage/space_ann.rs`，新方法）

```rust
/// Adopt a topology migrated from a previous generation. `slots` are the
/// new generation's live slots in ascending order. Returns false when the
/// caller must fall back to `rebuild_from_access`.
pub(crate) fn adopt_remapped(
    &self,
    old: &SpaceAnn,
    old_to_new: &[Option<u32>],
    slots: &[u32],
    access: &dyn VectorAccess,
) -> Result<bool>
```

- 旧图未训练 → `Ok(false)`；
- `old.index.load()` + `remap_topology` → `None` → `Ok(false)`；
- 成功 → `self.index.store(remapped)`、`built_rows = slots.len()`、`inserted_since_build = 0`、
  `save_topology(slots_hash(slots), slots.len())`（写进**新 generation 目录**，`ann_dir` 已指向它），
  然后对 `orphaned` 里的旧槽做一次局部修复：对每个「新 id」调用已有的邻域修复（复用 `heal_deleted` 的入边修复逻辑，传入新 access），最后 `rebuild_quant_if_needed(slots, access)`（量化码是派生的，按新槽重编码比图重建便宜一个量级）；
- 任何一步 `Err` 都**不** poison：返回 `Ok(false)` 让调用方全量重建（派生数据损坏只能降级，`AGENTS.md:26-28`）。

**改动 4：`compact()` 接线**（`lifecycle.rs:655-670`）
- 保留 `build_ann_map_open(&data_dir, ...)`（新空 `SpaceAnn`）与 `old_ann = self.ann.load_full()` 的旧快照；
- 对每个 dense 空间先 `adopt_remapped(old, &remap, &live_slots, &access_of_new)`，返回 `false` 的再 `rebuild_from_access`；`live_slots` 直接从 `inner.points` 枚举（已是稠密前缀）；
- `rebuild_ann` 改为「只处理未 adopt 成功的空间」，函数签名增加 `skip: &HashSet<String>`，避免重复建图。

**验收**

| 测试名 | 判据 |
| --- | --- |
| `compaction_remaps_graph_instead_of_rebuilding` | 加 `#[cfg(test)] static GRAPH_BUILDS: AtomicU64`（`HnswIndex::build_from_access` 自增）；先建图 → `compact()` → `GRAPH_BUILDS` **不变**，`node_count() == live_count`，`graph_hash() == slots_hash(live slots)` |
| `remapped_graph_has_no_dangling_edges` | 迁移后用测试专用 `assert_topology_sane()`：每条邻接 < `live_count` 且目标节点存在、`dedup` 后无重复、层数与原图一致 |
| `remapped_graph_keeps_recall_after_compaction` | 2000 点 recall@10 在压实后 ≥ 压实前的 0.95（同查询集，与暴力精确结果比） |
| `remap_falls_back_to_rebuild_for_untrained_graph` | 未训练空间压实后 `is_trained() == true` 且 `GRAPH_BUILDS` +1（走了重建） |
| `remap_drops_edges_to_deleted_slots` | 删除 30% 点后压实，拓扑中不出现已删 id，且被丢边的节点已重新选邻（`healed_edges` 计数 > 0） |
| 回归 | `tests/background_compaction_test.rs`、`fault_injection_test.rs`、`tombstone_checkpoint.rs` 全绿 |

**风险与回退**：迁移后的图质量依赖二次修复；若 recall 不达标（< 0.9），把 `adopt_remapped` 直接返回 `Ok(false)`（一个常量）即回到全量重建，功能无损，只是放弃收益。

---

## 4. H：压实期间读不中断（D15）

### 4.1 现状与根因

`compact()` 一进来就 `gate.lock()` + `inner.lock()`（`lifecycle.rs:605-606`），**整个压实过程**（写新 generation 的所有 blob、arena 重排、postings 全量重建、payload 索引重建、图重建、fsync）都在这两把锁内。读路径只取 `inner`（`read.rs:196,213`），所以**读被写操作的长时间顺序阻塞**，不是读-写锁的问题，是「读必须等 `inner` 的持有者」。

关键观察：**写已经和压实互斥**（写也取 `gate`），所以只要压实期间继续持有 `gate`，就没有任何写者能插进来改 `inner.points`；那么**阶段化期间不需要持有 `inner`**——读继续用旧 `inner` 服务，完全一致（旧 generation 的 ArcSwap 依然有效）。这正是 D15 的可用解法，且不需要引入版本号/epoch 重试。

### 4.2 设计：plan / stage / publish 三段

| 阶段 | 持锁 | 内容 | 复杂度 |
| --- | --- | --- | --- |
| **plan** | `gate` + `inner` | 从 `inner` 复制出「压实计划」：活槽顺序、id、`blobs`、`arena_slots`、`payload_blob`、`norms`、`live_count`。**只复制句柄，不解析/不拷贝 payload JSON、不做 I/O** | O(N·spaces) 内存拷贝 |
| **stage** | 仅 `gate` | 写 blob 字节、Multi arena 重排、postings 重建、payload 字节拷贝、payload 索引构建、图迁移（G-2）、量化重编码、`save`、全部 `sync` | O(N·dim) I/O |
| **publish** | `gate` + `inner` | generation `publish` → poison → 换 `blobs/multi/payloads/postings/ann` 五个 ArcSwap → 用 staged 表替换 `inner.points/reverse/norms/live_count` → `wal.bind_generation` → `truncate_through(lsn)` → `retire` 旧 generation | O(1) 交换 |

读被阻塞的时间从「整个压实」降到 `plan + publish`，且两者都不做 I/O。**前提**是 publish 里不再有全量重建：`rebuild_ann` 必须在 stage 阶段完成（G-2 的 `adopt_remapped` 就是 stage 阶段的工作），`rebuild_payload_indexes_in` 也要挪到 stage。

**还有一处锁范围漏洞必须先补**：`create_payload_index` / `delete_payload_index` 只取 `inner`（`src/named_store/write.rs:448,467`），并直接 `payload_indexes.save_defs(&self.dir)`。今天它们进不来只是因为在等 `inner`（压实全程持有）；一旦 stage 阶段放开 `inner`，这两个调用就能在 stage 中途改 `inner.payload_indexes`，而 publish 会用 staged 索引整体覆盖内存状态——磁盘上有定义、内存里没有，直到重启才「复活」。提交 5 里把这两个函数改成先 `gate` 再 `inner`（与 `commit_records` 同序，不会死锁）即可消除。

### 4.3 改动清单

1. **新类型**（`named_store/lifecycle.rs`）：
   ```rust
   struct PlanPoint {
       id: PointId,
       blobs: BTreeMap<u16, BlobRef>,
       arena_slots: BTreeMap<u16, u32>,
       payload_blob: Option<BlobRef>,
   }
   struct CompactionPlan {
       points: Vec<Option<PlanPoint>>,     // len == 旧 points.len()，保持旧槽编号
       norms: HashMap<String, HashMap<u32, f32>>,
       live_count: u64,
   }
   ```
2. **拆函数**：
   - `fn plan_compaction(&self, inner: &Inner) -> CompactionPlan`（持 `inner` 调用）；
   - `fn stage_from_plan(&self, plan: &CompactionPlan, staged: &StagedGeneration, lsn: u64) -> Result<StagedNamedState>`（不接 `inner`）；
   - `fn publish_compaction(&self, inner: &mut Inner, state: StagedNamedState, old: Generation) -> Result<u64>`（现有 `compact()` 的后半段整体搬进来）。
3. **payload 处理**：`PlanPoint` 只带 `payload_blob`；stage 阶段用 `self.payloads.load_full()` 的 reader 读出旧字节、追加到 staged payloads，并在 stage 阶段解析出 `Payload` 供 `points: Vec<Option<NamedPoint>>` 使用（解析成本离开锁）。`payload: None` 的快速路径不变。
4. **payload 索引**：把 `rebuild_payload_indexes_in` 的输入改为 staged 表，在 stage 阶段建好并 `save(&data_dir, ...)`，publish 只 `payload_indexes.store(...)`（或 `inner.payload_indexes = staged_index`）。
5. **图**：stage 阶段对每个 dense 空间 `adopt_remapped`/`rebuild_from_access`，publish 只 `self.ann.store(Arc::new(new_ann))`。**没有 G-2 就不要做 H**——否则 publish 里仍有 `O(N log N)`。
6. **不变量守卫**：`plan_compaction` 末尾记录 `inner.live_count` 与 `inner.next_lsn`；`publish_compaction` 开头断言两者未变（`gate` 保证无写者，这是防御性检查，用 `CorruptData`/`Internal` 而非 `debug_assert`）。
7. **可观测**：`#[cfg(test)] static STAGE_ACTIVE: AtomicBool`，stage 进入置 true、退出置 false，供确定性测试断言。
8. **锁范围补漏**（同提交）：`create_payload_index` / `delete_payload_index`（`write.rs:448,467`）改为先 `gate` 再 `inner`；新增测试 `payload_index_definition_survives_concurrent_compaction`（stage 期间建索引 → 压实完成后 `list_payload_indexes()` 仍含该字段，且重启后一致）。

### 4.4 验收（确定性判据，不押延迟数值）

| 测试名 | 判据 |
| --- | --- |
| `reads_are_served_while_compaction_stages` | 20k 点、40% 墓碑；一个读线程循环 `search`；主线程触发 `compact()`；断言：`STAGE_ACTIVE` 为 true 期间完成的查询数 ≥ 1000、0 错误、结果非空。**这是不依赖机器速度的判据**，直接证明「stage 阶段读没被挡」 |
| `compaction_publish_is_short` | 记录 `publish` 段耗时并断言 < 200 ms（20k 点、宽阈值便于诊断；机器慢只影响这条，若 CI 抖动可改为 advisory 打印） |
| `concurrent_reads_and_writes_during_compaction_stay_consistent` | 1 个写线程持续 upsert、2 个读线程持续 search，期间 3 次 `compact()`；结束后全量校验：点数、ids、随机 20 个点的向量与 payload、ANN/精确一致 |
| `compaction_crash_during_stage_keeps_old_generation` | 在 stage 中途注入失败（复用 `fault_injection_test.rs` 的注入点），断言旧 generation 可读、`generation_poisoned == false`、重启后数据完整、`*.rebuild-*` 目录被清理 |
| 回归 | `tests/background_compaction_test.rs`、`tests/tombstone_checkpoint.rs`、CLI 全绿 |

### 4.5 分步落地与放弃判据

- **H-1（可独立合）**：先只做 plan/stage/publish 拆分 + payload 索引挪位，publish 里暂时保留 `rebuild_ann`。收益：读阻塞从「秒级」降到「图重建时长」，可先用 H 的测试跑出基线数字。
- **H-2**：接 G-2 后 publish 变 O(1)，读阻塞降到毫秒级，此时 H 的收益才完整（对应 remediation 里「H 依赖 E/G」的排序）。
- **H-3**：清理旧的一体式 `compact()` 代码路径，避免双实现漂移。
- **放弃判据**：如果 `publish_compaction` 的防御性校验在真实负载下频繁触发（说明 `gate` 与 `inner` 的获取之间存在未被覆盖的写者），先回到 H-1 的形态并把问题记录成 ADR，不要在半拦截状态发布。

---

## 5. 提交拆分

| # | 提交 | 内容 | 独立可回退 |
| --- | --- | --- | --- |
| 1 | `feat(query): allow Range searches on named/kind collections` | F：`reject_exact_query_controls` + 10 个测试 + AGENTS 一句 | 是 |
| 2 | `perf(index): slot→slot distance on VectorAccess` | G-0：trait 默认实现 + `NamedVectorAccess` 双 scratch + 1 个 1e-4 测试 | 是 |
| 3 | `perf(hnsw): use distance_between in build/heal` | G-1：三处替换 + 两个计数测试 | 是 |
| 4 | `perf(compaction): migrate ANN topology via old_to_new` | G-2：`remap.rs` + `adopt_remapped` + `compact` 接线 + 5 个测试 | 是（常量关掉即回退） |
| 5 | `refactor(named): split compaction into plan/stage/publish` | H-1：三段拆分 + payload 索引定义入口补 `gate` | 是 |
| 6 | `perf(named): keep reads unblocked during compaction` | H-2：payload 索引与图挪到 stage + 3 个测试 | 是 |

每步都要 `cargo test --offline --ignore-rust-version -p simvec` 全绿、`include/simvec.h` 无 diff（F 之后依然成立）。

---

## 6. 需要同步的文档（每提交同时改）

1. `AGENTS.md`：Range 边界一句（提交 1）；`VectorAccess` 新方法与「节点级零分配」规则（提交 2/3）；压实「拓扑迁移 + 读不阻塞」的锁契约（提交 4/6）。
2. `docs/plan/ann-authoritative-vectors-design.md`：A9/A10 之后补一行「A14：压实迁移 + 锁范围」，说明为什么不再全量重建。
3. `docs/analysis/named-multi-sparse-issue-list.md` 落地状态总表：C-7 / D15 由 ☐ → ☑（附测试名）。
4. `docs/plan/named-multi-sparse-task-list.md` §9 状态表与 §1 总览表同步。

---

## 7. 明确不做

| 项 | 理由 |
| --- | --- |
| `TopK(n)` 放行到 named/kind | 语义是「无视阈值恰好 n 条」，与阈值模型冲突；需要先定义 `TopK` 在 exact 路径上的权威语义 |
| 修 dense 集合的非有限 `radius` | 会改既有对外语义，单独提交讨论 |
| `Range` 扩展到 C ABI / 绑定 / CLI | 头文件没有 range 参数，属独立 API 设计（需新增 `simvec_range_*` 或查询结构字段） |
| build 阶段完全零分配（改成 slot 化搜索） | 要改 HNSW 内核搜索签名，收益是每节点一次 `Vec`，与 G-2/H 的收益不在一个量级 |
| 段级压实（硬链接未变段） | 被 `PayloadStore::put_at` 原地写阻塞（`AGENTS.md:34`） |
| Multi 点级 ANN / Multi 量化 | 已由 D12/D13 决策不做 |
