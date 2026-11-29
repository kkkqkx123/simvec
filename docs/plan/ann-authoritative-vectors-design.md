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
| A9 | checkpoint 语义 | **（实现收敛，见 §7）** checkpoint 统一走 `rebuild_ann → rebuild_from_access` 从权威列全量 build；因增量写把指纹置 0，除非行集完全无变化，否则每次 checkpoint 都重建并 `save_hnsw_at`。增量维护的价值在"两次 checkpoint 之间"的查询即时可见 | 原设计"仅保存增量拓扑"需让图上增量与源行指纹解耦（增量即标脏会使指纹失效）；为保证 checkpoint 后图与权威列严格一致、且 compaction slot 重排后必然全量 build，选择保守收敛。P-1 指纹跳过仍在静止集合上消除 O(N log N) |
| A10 | 指纹（P-1） | `built_fingerprint` 作为行集指纹：全量 build 后写入真实值；增量 `insert_point`/`delete_point` 置 0 表示脏。`rebuild_from_access` 仅在"指纹非零且等于当前行指纹且图已发布"时跳过 | 静止集合跳过重复重建；脏图强制重建保证与权威列一致 |
| A11 | 量化检索 | `cand_dist` quant 分支保留原路径（`HnswQuantCtx.snapshot`），`segment_slots` 字段保留专用；named 无 quant | 不触碰 D13 决策，避免回归 |
| A12 | IVF 内核 | **不接入** `VectorAccess`（IVF 仍是 dense 专属、非剩余问题） | 缩小爆炸半径 |
| A13 | D13 Multi 量化 / D15 ArcSwap 快照 | **本轮不做**（与上一版一致）：前者需新格式+ADR 且无数据支撑；后者是 `Inner` 七状态大规模 Arc 化，风险与收益不匹配 | 在 `remaining-work-plan` 已是定稿收敛，本轮专注 D8/D9 |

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
- `rebuild(rows)` → `rebuild_from_access(access, slots, fingerprint)`：从 access 全量 build 并 `save_hnsw_at`。
- `probe(query, ef, k, access)`：构造 `HnswSearchContext{ access, .. }` 后探测；分数仍由调用方从权威 blob 重算。
- `named_store/read.rs` 的 ANN 分支：构造 `NamedVectorAccess` 传入 `probe`。
- `lifecycle.rs::rebuild_ann`：不再写向量文件，改为按空间构造 access 并 `rebuild_from_access`。

## 4. D9：增量维护（A7/A8/A9/A10）

- `SpaceAnn::insert_point(slot, vector, access)` / `delete_point(slot, access, deleted)`：包装内核增量 API。
- `named_store/write.rs`：在 `commit_records_locked` 中，upsert/delete 落 WAL 并应用后，
  对有 HNSW 的 dense 空间执行增量 insert/heal（在 `gate` + `inner` 锁内，access 借 `&*inner`）。
- 脏标记：`insert_point`/`delete_point` 把该空间 `built_fingerprint` 置 0（见 A10）。
- checkpoint（**实现收敛，见 §7**）：`checkpoint_from_locked → rebuild_ann` 对每个 dense 空间统一调用
  `rebuild_from_access` 从权威列全量 build 并 `save_hnsw_at`；`rebuild_from_access` 内部仅在"指纹非零且
  等于当前行指纹且图已发布"时跳过（静止集合的 P-1 优化）。增量写把指纹置 0，故有写入的 checkpoint
  必然重建；没有写入的静止集合跳过。图未训练且无行时 `rebuild_from_access` 直接清空并跳过。
- compaction（slot 重排）：同样走 checkpoint 的 `rebuild_ann`，slot 全量重排后必然重建。
- 一致性：增量 insert/heal 在写锁内完成，图发布仍是 `ArcSwap` 原子替换；查询探测到旧图最多少一个新点，
  由 R-1 的 exact 回退兜底，不改变正确性。
- **增量维护的收益边界**：insert/heal 让新点/删除在**写入后、下一个 checkpoint 之前**就对 ANN 查询可见
  （见 `named_dense_space_incremental_ann_without_checkpoint`）；checkpoint 仍全量重建以保证图与权威列严格一致。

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

- **A9 实现收敛**：设计原案为"已训练图 checkpoint 仅保存增量拓扑、不再全量重建"。实际实现中，
  增量 `insert_point`/`delete_point` 把 `built_fingerprint` 置 0（脏），使 `rebuild_from_access` 的
  指纹跳过条件失效；因此有写入的 checkpoint **仍会全量重建**图。增量维护的真实收益是"两次
  checkpoint 之间"查询即时可见，而非省掉 checkpoint 的 O(N log N)。这是为"图与权威列严格一致 +
  compaction slot 重排必然重建"做的保守取舍，未引入新的图持久化格式。若要兑现原案，需把"图上增量
  拓扑"与"源行指纹"解耦（例如单独维护 `topology_dirty` 位与增量后的图一起 save），列为后续 ADR。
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
