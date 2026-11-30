# ANN 权威向量读取与增量维护：细化设计方案（决策已定稿）

> 目标：兑现上一版 `remaining-work-plan.md §2.3` 中收敛掉的 **D8（删除 `ann/vectors.bin` 双份向量）** 与
> **D9（`SpaceAnn` 增量 insert/heal）**。参考 `qdrant@1.20.2` 的 `VectorStorageRead` / `link_new_point` /
> `GraphLayersHealer` 设计，但保持 simvec 的 score 契约、WAL 顺序、单写者与格式版本约束。
>
> 事实源为代码；本文每一项决策都落到具体函数与验证。

## 0. 参考调研结论（qdrant@1.20.2）

| 机制 | qdrant 实现 | 对 simvec 的可借鉴点 |
|---|---|---|
| 向量读取抽象 | `vector_storage/vector_storage_base.rs:75` 的 `VectorStorageRead::get_vector(key) -> CowVector`（借用/拥有二分）；图只存边，不存向量 | 用 `Cow<'_,[f32]>` 返回值的 trait 解耦图与向量来源 |
| 一份向量 | `HnswGraph` 只有 links+entry；scorer 临时借用 storage | 删除 `SpaceAnn.vectors`，probe/build 时从权威列读 |
| 增量插入 | `graph_layers_builder.rs:468 link_new_point`（入口逐层下降→search→heuristic 选邻→补反向边） | 复用现有 `HnswIndex::insert`，无需重写算法 |
| 删除修复 | `graph_layers_healer.rs:230 heal`（穿黑洞找边界捷径重连） | 复用现有 `HnswIndex::heal_deleted`（入边表修复） |
| ID 映射 | `id_tracker` 外部 id→紧凑 offset + 软删 | simvec 的 global slot 已是稳定内部 id；堆内保持 |

结论：simvec 的 HNSW 算法本身已是 pgvector 式增量结构（`insert`/`heal_deleted`/反向表齐备），
**唯一缺的是"向量来源可替换"这一层抽象**。因此本轮不改算法内核，只引入访问抽象并接线增量路径。

## 1. 决策点最终决策（ADR）

| 编号 | 决策点 | 最终决策 | 理由 |
|---|---|---|---|
| A1 | 向量访问抽象形态 | **新增 `VectorAccess: Sync` trait，仅 `fn get(&self, slot:u64)->Option<Cow<'_,[f32]>>`**；图内核全面改为 `&dyn VectorAccess` | 与 qdrant `CowVector` 一致；F32 借用零拷贝，typed 拥有解码；dist 立即消费 Cow，无生命周期外泄。原设计的 `dim()` 无调用者，已移除以消警告；`Sync` 是 multi-worker build 跨线程共享所需 |
| A2 | dense 主集合来源 | `MmapVectorAccess`（包 `&[Arc<Mmap>]`+segment_slots），**行为不变** | 权威就是 mmap，无双份；保证 464 测试零回归 |
| A3 | named dense 空间来源 | `NamedVectorAccess`（`&Inner.points` + `SegmentedBlobsReader` + space_idx + dtype/qparams），从权威列 `spaces/<space>/points.bin` 读 | 删除 `ann/vectors.bin`，消除双权威 |
| A4 | typed dtype 的 named ANN | F32 借用；typed 走 `Cow::Owned`（每访问解码一次），**不建内存缓存** | 正确性优先；typed+ANN 是小众组合，暂不优化分配；记录为已知性能边界 |
| A5 | `ann/vectors.bin` | **彻底删除**：`SpaceAnn` 去掉 `vectors` 字段与 `ANN_SEGMENT_SLOTS`；`create/open/rebuild/probe` 全部改为访问抽象 | D8 的核心交付 |
| A6 | 图文件 | `hnsw.bin` 保留（只存拓扑：level/邻接/entry/version，无向量），仍是 derived 文件 | 加载后节点 id 仍是 global slot，跨 checkpoint 有效 |
| A7 | 增量插入（D9） | named upsert 写 blob 后，若该 dense 空间有已训练图则 `index.insert(new_slot, &v, &access, 0)`；新 id 分配新 slot 天然是插入 | 复用内核；append-only slot 语义天然契合 |
| A8 | 增量删除（D9） | named delete tombstone 后 `index.heal_deleted(slot, &access, 0, deleted)` | 复用内核入边修复 |
| A9 | checkpoint 语义 | **（本轮更新，取代原收敛）** checkpoint 走 `rebuild_ann → rebuild_from_access`：若已发布图覆盖当前行集（槽位集哈希一致且未过度增长），只把 `hnsw.bin` + `rows.bin` 写盘；否则从权威列全量 build。WAL 回放、compaction slot 重排后强制重建 | 增量维护的价值不再止于"两次 checkpoint 之间"：有写入的 checkpoint 也只做 O(1) 哈希比对 + 一次拓扑落盘 |
| A10 | 行集哈希（P-1） | 用**顺序无关的槽位集哈希**替代逐向量指纹：`slot_hash(slot)` 经 splitmix 终混，`slots_hash` 为全体 `wrapping_add`，故 `insert_point`/`delete_point` 可 O(1) 前进/回退；`rows.bin` sidecar 记录 `{rows_hash, rows}`，写序为图→sidecar | 只哈希 slot id 成立的前提是"任何向量变更都分配新槽"（见 `AGENTS.md` slot 语义）；将来若出现原地改向量，必须 `mark_needs_rebuild` |
| A11 | 量化检索 | named dense 空间按 per-space `quantization` 生效：`SpaceQuant` 管理 `spaces/<space>/quant/`，标量 int8 / 二值码只用于图遍历，候选分数始终由权威 blob 精确重算；Product 报 `InvalidConfig`；缺/短/损坏文件降级为精确遍历 | 不改变"分数必须精确"的契约，也不需要新 ADR（D13 只针对 Multi 量化） |
| A12 | IVF 内核 | **不接入** `VectorAccess`（IVF 仍是 dense 专属、非剩余问题） | 缩小爆炸半径 |
| A13 | D13 Multi 量化 / D15 ArcSwap 快照 | **本轮不做**（与上一版一致）：前者需新格式+ADR 且无数据支撑；后者是 `Inner` 七状态大规模 Arc 化，风险与收益不匹配 | 在 `remaining-work-plan` 已是定稿收敛，本轮专注 D8/D9 |
| A14 | 压实栈（G-2 + H） | 槽位重排不再全量重建图——`HnswIndex::remap_topology` 沿 `old_to_new` 迁移拓扑、丢弃指向回收槽的边、对丢边节点用"存活邻居 + 经回收节点的二跳"重选地面层（旧槽空间算距离，此时旧代仍发布），并把 level/entry/seed 一并带过去；迁移被拒（未训练、无入口、覆盖行集不符）才回退 `rebuild_from_access`。压实本身按 **plan / stage / publish** 三段执行：plan 在 `gate`+`inner` 下复制槽表，stage 只持 `gate`（读继续由旧代服务），publish 重新取 `inner` 只做 O(1) 句柄切换，并在 WAL 截断/旧代删除前释放 | 取代 A13 里"压实在 slot 重排后强制重建"与"D15 不做"的结论：拓扑迁移让 rebuild 退出 publish，读阻塞从"整个压实"缩到 plan+publish；`hnsw.bin` 格式未变 |

## 2. `VectorAccess` trait（A1）

```rust
// src/index/vector_access.rs（新）
pub(crate) trait VectorAccess: Sync {
    /// global slot -> f32 向量。F32 mmap 借用；typed 解码拥有。
    fn get(&self, slot: u64) -> Option<Cow<'_, [f32]>>;
}
```

- `MmapVectorAccess<'a> { segments, segment_slots, dim }` → `Vectors::read_slot(...).map(Cow::Borrowed)`；
  `new(segments, segment_slots, dim)` 构造器。`Sync` 来自 `&[Arc<Mmap>]`，满足 multi-worker build 的 scoped thread 共享。
- `NamedVectorAccess<'a> { points, reader, space_idx, _dim, dtype, qparams }`（定义在 `named_store`，
  因 `NamedPoint`/`space_idx` 是私有）→ F32 `Cow::Borrowed(decode_vector)`；typed `Cow::Owned(decode_vector_typed)`。
  `reader` 持 blob 列的读 guard，底层段状态在 `RwLock` 后，故整个结构 `Sync`。

### 内核签名变更（全部是"换向量来源"，不改算法）

- `HnswSearchContext.vectors` → `access: &'a dyn VectorAccess`；保留 `segment_slots` 供 quant。
- `cand_dist` / `greedy_step`：`vectors: &[Arc<Mmap>]` → `access: &dyn VectorAccess`（保留 `segment_slots`、`slot_base`）。
- `insert` / `select_neighbors(_into)` / `link_neighbor` / `heal_deleted`：同上。
- `build(params)`：内部构造 `MmapVectorAccess`，signature 不变（保护 `IndexBuildParams::new` 全部调用点）；
  另加 `build_from_access(collection, dim, metric, slots, access, config)` 供 named 全量 build。

## 3. D8：`SpaceAnn` 去双份（A5/A6）

- 删除字段 `vectors: RwLock<Vectors>` 与常量 `ANN_SEGMENT_SLOTS` 的向量语义。
- `create/open`：不再创建/打开 `ann/vectors.bin`；`open` 仍加载 `hnsw.bin`（缺/坏 → 未训练 → exact 回退）。
- `rebuild(rows)` → `rebuild_from_access(access, slots)`：行集哈希与已发布图一致时只补量化/落盘拓扑，否则从 access 全量 build 并 `save_hnsw_at`。
- `probe(query, ef, k, access)`：构造 `HnswSearchContext{ access, .. }` 后探测；分数仍由调用方从权威 blob 重算。
- `named_store/read.rs` 的 ANN 分支：构造 `NamedVectorAccess` 传入 `probe`。
- `lifecycle.rs::rebuild_ann`：不再写向量文件，改为按空间构造 access 并 `rebuild_from_access`。

## 4. D9：增量维护（A7/A8/A9/A10）

- `SpaceAnn::insert_point(slot, vector, access)` / `delete_point(slot, access, deleted)`：包装内核增量 API。
- `named_store/write.rs`：在 `commit_records_locked` 中，upsert/delete 落 WAL 并应用后，
  对有 HNSW 的 dense 空间执行增量 insert/heal（在 `gate` + `inner` 锁内，access 借 `&*inner`）。
- 行集哈希：`insert_point` 对该空间 `graph_hash` 加 `slot_hash(slot)`、`delete_point` 减去同一值（见 A10），
  另记 `inserted_since_build` 供 `needs_rebuild` 判断"增量已远超原图规模"。
- checkpoint：`checkpoint_from_locked → rebuild_ann` 对每个 dense 空间调用 `rebuild_from_access`：
  ①图未训练且无行 → 清空跳过；②`graph_hash` 与当前 `slots_hash` 相等且未过度增长 → 只做
  `save_topology`（`hnsw.bin` → `rows.bin`）与量化补建；③其余（含 `graph_hash ∈ {0, u64::MAX}` 的脏图）
  → 从权威列全量 build。WAL 回放路径在末尾对所有 ann 条目 `mark_needs_rebuild()`，因为回放绕过增量维护。
- compaction（slot 重排）：同样走 checkpoint 的 `rebuild_ann`，slot 全量重排后必然重建。
- 一致性：增量 insert/heal 在写锁内完成，图发布仍是 `ArcSwap` 原子替换；查询探测到旧图最多少一个新点，
  由 R-1 的 exact 回退兜底，不改变正确性。
- **增量维护的收益边界**：insert/heal 让新点/删除在**写入后、下一个 checkpoint 之前**就对 ANN 查询可见
  （见 `named_dense_space_incremental_ann_without_checkpoint`）；有写入的 checkpoint 也不再重建整图——
  只要槽位集哈希仍等于图上覆盖的行集，就只把拓扑与 `rows.bin` 落盘
  （见 `checkpoint_after_incremental_writes_persists_without_rebuilding`）。

## 5. 实施切片与顺序

| 切片 | 内容 | 独立验证 |
|---|---|---|
| H1 | `VectorAccess` trait + `MmapVectorAccess`；HNSW 内核全面改造；更新 dense 调用点与单测 | `cargo test -p simvec --lib index` 全绿 |
| H2 | `NamedVectorAccess` + `SpaceAnn` 去 vectors.bin；named probe/build 走 access | named 相关测试全绿 |
| H3 | named 写路径增量 insert/heal + checkpoint 保存拓扑 | 集成测试：upsert/delete 后不 checkpoint 也能 ANN 命中/排除 |
| H4 | 文档/AGENTS.md 更新 + 全量验证（lib/集成/fault/CLI/c_api） | 全绿 |

## 6. 验证矩阵

- `cargo test --offline -p simvec` 全绿（含 fault injection 矩阵）。
- `cargo build --offline --features c_api` + CLI 测试。
- 新增测试：`SpaceAnn` 在无 vectors.bin 下 probe；named 增量 upsert/delete 后 ANN 结果正确；typed dtype 解码正确。

## 7. 已知边界（写入事实源）

- **A9/A10 已由槽位集哈希兑现（本轮）**：原 A9 收敛的根因是"增量即标脏 → 指纹失效"，本轮改为
  顺序无关的槽位集哈希（`slots_hash` + `rows.bin` sidecar，见 A10），增量插入/删除以 O(1) 前进/回退，
  故有写入的 checkpoint 只落拓扑、不重建图。前提仍是"向量变更必分配新槽"：将来若引入原地改向量，
  必须显式 `mark_needs_rebuild`。中断安全：先写 `hnsw.bin` 再写 `rows.bin`，中断只会多一次重建。
- typed dtype 的 named ANN 每次向量访问需解码分配（A4），未做内存缓存。
- D13（Multi 量化）/ D15（读不中断 ArcSwap 快照）保持上一版收敛决策，不在本轮实现。
- `SpaceAnn::node_count()` 为 `#[cfg(test)]` 辅助，用于断言增量 insert 增长节点；delete 只修复邻接、
  不减少节点数（节点保留到 compaction），故删除正确性用查询结果而非节点数验证。

## 8. 状态表（随切片回写）

| 切片 | 状态 | 证据 |
|---|---|---|
| H1 VectorAccess 内核改造 | ☑ 已完成并验证 | `src/index/vector_access.rs` trait + `MmapVectorAccess`；HNSW build/search/heal 全改 `&dyn VectorAccess`；13+ 测试点更新 |
| H2 SpaceAnn 去双份 | ☑ 已完成并验证 | `SpaceAnn` 无 `vectors` 字段；`rebuild_probe_and_reopen_without_vectors_file` 断言无 `ann/vectors.bin` |
| H3 增量 insert/heal | ☑ 已完成并验证 | `named_store/write.rs` 接线 `sync_ann_incremental`；`incremental_insert_and_delete_affect_probe` + `named_dense_space_incremental_ann_without_checkpoint` |
| H4 文档 + 全量验证 | ☑ 已完成并验证 | 本文件 + `AGENTS.md` + `remaining-work-plan.md` 回写；`cargo test --offline -p simvec`、`--features c_api`、CLI 测试全绿 |

---

## 9. K-3b：patch 保持槽位稳定（原地更新）—— 已实现

> 对应 `named-multi-sparse-ijk-plan.md §5.3`。本文回答计划要求的三个问题并记录实际落地。
> 状态：**已实现并验证**（与 K-3a 的 `update_slot`、ANN `replace_point`、K-1 的 mmap 同批交付）。
> 本轮未做的计划子项在 §9.6 如实列出。

### 9.1 背景与动机

当前 `apply_patch`（`src/named_store/lifecycle.rs:1470`）走"新槽 + 墓碑旧槽"：每次 patch 分配
`inner.points.len()` 新槽，把**每个**含 postings 的稀疏空间在新槽上重新倒排（`:1509-1523`）。
因为 postings 按槽寻址，即使只改一个 payload 字段也要重倒排所有稀疏空间。K-3a 的
`Postings::update_slot` 已把单次倒排降到 O(旧 nnz + 新 nnz)，但只要 patch 仍换槽，空间数
这项就消不掉。K-3b 让 patch 保持槽号不变，从而"未 patch 的空间零工作"。

### 9.2 三个问题的最终答案

**问题 1：并发读的原子性。** 结论：**可接受**。原地改 `inner.points[slot].blobs` 在写锁
（`gate`）下进行；读者持旧 `inner` 快照时仍导向旧 blob 引用，而 blob 是 append-only
（`segmented_blobs.rs` / `point_blobs.rs` 只追加不原地改写），旧字节在快照存活期间不被回收。
这与现有 payload 原地更新（`lifecycle.rs:1252-1264`）的既成事实完全同构。前提（blob 永不
原地改写）当前成立，须在代码注释中固化，任何未来对 blob 的 in-place 写入都会破坏此 ADR。

**问题 2：WAL 重放的确定性。** 结论：**确定**。patch 的槽位由 `reverse[id]` 决定，而 `reverse`
由 upsert 序列确定，与"本次是否分配新槽"无关。原地路径不改 `reverse`、不改 `next_slot`，
因此在线执行与 WAL 重放走到同一 `reverse[id]` 槽号，最终状态逐点相同。验收
`patch_replay_is_deterministic` 正是锁这条。

**问题 3：压实与 `next_slot` 的耦合。** 结论：**成立**。`slots_hash`（ANN 行集哈希）与
`remap_topology`（A14）只看活槽集合，不看 `next_slot` 的增长方式。patch 不再推进
`next_slot` 后，`next_slot` 仅由 upsert 推进；压实重排槽位仍按 `old_to_new` 迁移拓扑。
垃圾比判据从"槽比"改为"字节比"：`blob_garbage_bytes` 已存在，正好替代
`(len-live)/len`（原 D16 的槽比在原地路径下会因 `len` 不再增长而失真）。

### 9.3 实际落地的符号清单

| 文件:符号 | 改动 |
|---|---|
| `named_store/lifecycle.rs::apply_patch` | 返回 `Result<Option<u32>>`；不再分配新槽、不再 tombstone/不再 push。`store_space()` 追加新 blob 后原地改 `inner.points[slot].blobs` / `arena_slots`；`live_count`/`next_slot`/`reverse` 均不变。返回 `Some(slot)` 仅当有 dense 空间变更（供 ANN 重链） |
| 同上，稀疏分支 | patch 前先从旧 blob 解出旧 term 集（`view_space`→`VectorView::Sparse`），仅对被 patch 的稀疏空间调 `Postings::update_slot(slot, old_terms, new_terms, values)`；未 patch 空间零工作、零倒排 |
| `storage/postings.rs::update_slot` | 从原"仅改 pending"升级为完整差分：物化 mmap 字典 → 对旧 term 的已 flush 记录按 `(slot, old_terms)` 物理重写去掉陈旧 posting → 清 pending 旧值 → upsert 新值 → `refresh_doc_freq_flushed` 重算 df →（Mmap 模式）重发 dict.bin 并清空堆表。幂等、重放确定 |
| `storage/postings.rs::rewrite_bucket_excluding` | 由 `rewrite_bucket` 改造，支持 `exclude: Option<(slot, terms)>`：只从列出的 term 去掉该 slot，共享 bucket 的其它 term 不动 |
| `index/hnsw/build.rs::replace_point_with_access` + `connect_slot` | 把 insert 的连接阶段抽成 `connect_slot`；`replace_point_with_access` 先 `heal_deleted_with_access`（摘除旧邻接与入边）再用新向量按原 level 重连，`node_count` 不变、entry 不移动。写锁下完成 |
| `storage/space_ann.rs::replace_point` | 暴露替换入口：重写量化码 + 调 `replace_point_with_access`；row-set 未变，故 `graph_hash` 不动 |
| `named_store/vector_access.rs::sync_ann_incremental` | 新增 `replace: &[u32]` 参数；对 replace 槽调 `index.replace_point`（取新 blob 的权威向量） |
| `named_store/write.rs::commit_records_locked` | `PatchNamedVectors` 分支改为收集 `ann_replace`（不再 insert+heal）；调用 `sync_ann_incremental(insert, heal, replace)` |

### 9.4 验收（全部通过）

| 测试 | 判据 | 结果 |
|---|---|---|
| `patch_keeps_slot_live_count_and_updates_postings` | `reverse[id]`/`live_count`/点数不变；旧 term 不命中、新 term 命中、未 patch 空间仍在 | ✅ |
| `patch_does_not_reinvert_untouched_spaces` | 5 个稀疏空间只 patch 1 个：被 patch 空间旧 term df=0、新 term df=1；其余 4 个 df 不变 | ✅ |
| `patch_relinks_ann_node_in_place` | HNSW patch 后 `node_count` 不变、新向量位置 ANN 命中 p0 | ✅ |
| `patch_replay_is_deterministic` | 在线 patch 与 `apply_records(PatchNamedVectors)` 重放逐 term 结果相同 | ✅ |
| `named_patch_reallocates_the_point_and_its_postings`（既有） | 陈旧 posting 不再产生幽灵命中 | ✅ |
| 回归 | lib 506、`--features c_api` 516、CLI、`concurrency_test`/`recovery_test` 全绿 | ✅ |

### 9.5 回退

本轮与 I/J/K1/K2/K3a 合并为单个提交。语义回退点：把 `apply_patch` 恢复为"新槽 + 墓碑旧槽 +
全量重倒排"即可，`update_slot` / `replace_point_with_access` 在无调用者时保留无害。

### 9.6 本轮未做的计划子项（如实标注）

- `engine/maintenance.rs::needs_compaction` 的垃圾比未从"槽比"改为"字节比"（`blob_garbage_bytes`）。
  当前原地 patch 不再推进 `next_slot`，故旧槽比判据对纯 patch 负载可能偏保守（少触发压实），
  但不影响正确性；阈值行为保持不变。
- patch 时若目标 dense 空间量化/图未就绪的 `mark_needs_rebuild` 降级路径未单独实现：
  `sync_ann_incremental` 对已训练图做 `replace_point`，未训练图本就跳过并在 checkpoint 重建，
  语义等价，但没有一个显式的降级标记分支。
- 上述两项均不属 §5.3 验收判据，可在后续独立提交补齐。
