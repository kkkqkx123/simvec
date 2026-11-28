# 01 · 字段索引与基数估计（P-7、O-1 基数部分）

> 证据基线：`simvec d02e64b` / `Qdrant 23065a0`。事实源为代码，不是上一轮方案。
> 关联决策：D1（索引容器）、D2（位图键空间）、D3（精确 vs 近似基数）、D4（下推边界）、D10（位图 vs checker）。

## 1. 现状（代码核查）

**simvec dense 已有完整能力**：
- 持久化：`src/storage/payload_index.rs:177-203` 定义 `PersistedIndexes{version(=1),generation,lsn,capacity,fields}` 与四类索引 `FieldIndex{Map,Numeric,Geo,Text}`（`:49-69`）；`field_indexes.bin` 写盘（`:577-580`），打开时校验 generation+lsn，失败回退重建（`store_open.rs:291-307`）。
- 规划：`plan_filter(&VectorFilter, capacity)->FilterPlan{pre_mask,remaining_must,indexes_used}`（`:235-244,441-507`），位图按**全局 slot 位**、长度 capacity、1=候选；must 交集 / must_not 取补 / should 并集 / min_should 计数（`:448-504`）。
- 消费：`storage/search.rs:96-106` 把位图交给 `HnswSearchContext.filter_mask`，`:136-145` 用 `mask.count_ones() <= ef` 选 exact。
- schema→算子：Integer/Float→Numeric、Geo→Geo、Keyword/Bool/Datetime→Map、Text→Text（`:58-69`）；Text 允许 false positive（`text_index.rs:8-9`）。

**named/kind 缺失**：`src/engine/data.rs:266-299` 对非 Dense 集合 create/delete 返回 `InvalidConfig`，list 静默返回空 Vec；查询侧 `named_store/read.rs:204-220`、`kind_store/read.rs:155-172` 逐候选 `filter::matches`，verdict 按 slot 缓存在 `HashMap<u32,bool>`，但无位图、无基数。

**基数**：仅有精确计数 `count_by_filter`（`named_store/read.rs:155-171`、`kind_store/read.rs:116-132`、`store_read.rs:83-85`），Qdrant 式 `CardinalityEstimation{min,exp,max}` 不存在。

**Qdrant 对照**：`field_index_base/field_index.rs:29-43` 12 类索引；`payload_field_index.rs:20-73` 的 `estimate_cardinality`；`CardinalityEstimation{primary_clauses,min,exp,max}`（`mod.rs:67-117`）为**近似区间**；`query_estimator.rs:264-375` 组合 must/should/min_should；`resolve_filter.rs:30-89` 按物化成本在 bitset/list 间选择；HNSW `filter_checks.rs:25-90` 用 min/max 对 `full_scan_threshold + ef*m0` 选 Full/Lazy。

## 2. 现有实现合理性评估（【可推翻】）

| 现有假设 | 问题 | 是否推翻 |
| --- | --- | --- |
| "plan_filter 位图是精确的候选上界" | Text 索引有 false positive，而 `invert_mask`（`payload_index.rs:368-379`）依赖精确补集；Text 参与 must_not 会**误删** live 点 | 【可推翻】把 Text 归为"近似算子"，禁止其参与 invert；或标记位图为"上界"并强制保留 full filter 复核 |
| "整组 must 全部有索引才加速"（`:382-402`） | 过保守；Qdrant 的 `primary_clauses` 可用部分索引子句作为主约束、其余复核 | 【可推翻】改为 primary + residual |
| 单一 `capacity` + `PERSISTED_VERSION=1` | 假设所有字段同容量、全局 LSN；named/kind per-space 列式、slot 重排后失效 | 【可推翻】per-space 索引并带 space/容量/版本 |
| "generation+lsn 相等才恢复"（`:583-587`） | append-only 的 named/kind 没有 segment watermark，条件过严或不充分 | 【可推翻】定义 named/kind 自己的持久化水位 |
| "基数=精确 count" | 精确计数要遍历候选，与"用它来避免遍历"自相矛盾 | 【可推翻】引入近似区间 + 精确兜底 |

## 3. 候选路线与权衡

| 决策 | 选项 A | 选项 B | 推荐与理由 |
| --- | --- | --- | --- |
| 索引容器（D1） | 复用单一 `field_indexes.bin` | per-space 独立索引 `spaces/<s>/field_indexes.bin` | **B**：与列式 `points.bin`、per-space 配置一致；空间独立失效，不互相污染 |
| 位图键（D2） | 全局 slot 位图 | per-space slot 位图 | **A 起步**：posting 与点查都按全局 slot；但必须新增 `live_mask` 相交，扣掉墓碑/重排槽 |
| 基数（D3） | 精确 `count_by_filter` | min/exp/max 近似 | **B 为主 + A 兜底**：近似用于规划，exact 用于最终校验；对齐 Qdrant |
| 下推边界（D4） | 仅 ANN 入口 | ANN 入口 + posting + 融合 | 分三阶段；先 ANN 入口（收益最大），再 posting（见 02），最后融合目标选择 |

## 4. 细化设计

### 4.1 数据结构

```text
// 新文件：src/storage/space_field_index.rs（或扩展 payload_index.rs）
PersistedSpaceIndexes {
    version: u32 = 2,           // 格式 v2（v1 只读兼容? 否——无 legacy 路径，旧档丢弃重建）
    generation: u64,
    lsn: u64,
    spaces: BTreeMap<u16, SpaceIndexBundle>,  // space_order 的 u16 键
}
SpaceIndexBundle {
    schema: BTreeMap<String, FieldSchema>,   // 字段名 -> 索引类型
    fields: BTreeMap<String, FieldPostings>, // Map/Numeric/Geo/Text
    live_mask: BitVec,                        // 该空间存活槽（全局 slot 位），扣墓碑
    capacity: u32,
}
CardinalityEstimation {
    primary_clauses: Vec<usize>,  // 命中的索引子句序号
    min: u64, exp: u64, max: u64,
    exact: bool,                  // true=精确，false=近似区间
}
```

**兼容性**：`PersistedSpaceIndexes` 用新 magic（复用 `snapshot.rs:16-27` 的 CRC32C envelope 形状，换 magic）；读到 v1/旧 magic → 按派生索引丢弃重建，不引入 legacy 读分支（遵守约束 3）。

### 4.2 算法：`plan_filter`（扩展）

```text
plan_filter_v2(filter, space_bundle) -> FilterPlan {
  1. 分解 filter 为 must / must_not / should / min_should 子句。
  2. 对每个子句，按字段 schema 选索引算子并取位图/基数：
     - 精确算子（Map/Numeric/Geo/Shape/IsEmpty/IsNull）→ 位图可信、可 invert。
     - 近似算子（Text）→ 位图仅作上界，标记 approx=true，禁止 invert。
  3. 主约束选择：取基数最紧（min 最大）的可信子句作为 primary；
     其余作为 residual（在候选上跑 full filter）。
  4. 合成 pre_mask：
     - must: 交集；必须至少有一个可信 primary 才能收窄。
     - must_not: 只对可信子句取补（近似算子跳过 invert）。
     - should/min_should: 并集/计数。
  5. pre_mask &= space_bundle.live_mask;   // 关键：扣墓碑与重排槽
  6. 返回 FilterPlan{ pre_mask, primary, residual, indexes_used,
                      cardinality: combine(各子句估计) }
}
```

**基数聚合**（对齐 Qdrant `query_estimator.rs:264-375`）：must 取 max(min)、相乘 exp、相乘 max 并 clamp 到 live_count；should 取 sum；min_should 取第 k 大；must_not = live - max。所有结果 clamp 到 `[0, live_count]`。

### 4.3 状态机与集成点

```text
[无索引] --create_payload_index--> [构建中]
   | 构建：扫描该空间 live 槽 → 填字段 postings + live_mask → 写盘(lsn)
   v
[就绪] --upsert(增量)-> [脏] --checkpoint--> [就绪]（增量维护字段 posting + live_mask）
   | --版本/space 变更 | lsn 不匹配--> [丢弃]-> [无索引]（自动重建）
   | --compaction--> [丢弃]-> [无索引]（slot 重排，索引失效；压实后重建）
```

必须修改的集成点：
1. `src/engine/data.rs:266-299`：放开 named/kind 的 create/delete/list，按 `SpaceHandle` 分派到 per-space 索引管理器；list 不再静默返回空。
2. `src/named_store/read.rs:204-220` 与 `src/kind_store/read.rs:155-172`：把 verdict 缓存改为"先查 pre_mask，未命中或 approx 才跑 `filter::matches`"，保持逐点结果一致。
3. `src/named_store/lifecycle.rs`（upsert/delete/compaction）与 `src/kind_store/lifecycle.rs`：维护 live_mask 与字段 posting；删除/覆盖时 unregister 旧槽、register 新槽。
4. `src/storage/snapshot.rs` 与 `src/engine/data.rs` 快照路径：把 `spaces/<s>/field_indexes.bin` 纳入清单（CRC 覆盖）。
5. 053 的压实流程：压实后索引标脏，重建（见 05）。

### 4.4 不变量

- 位图是**候选上界**，不是最终判定；full filter 始终在候选上执行（与 dense `payload_index.rs` 现有语义一致）。
- 近似算子（Text）永不参与 `must_not` 的位图取补。
- `pre_mask &= live_mask`：任何时刻不得把已删除/已重排槽当作候选。
- 索引是派生态：损坏、版本不符、space 变更 → 丢弃重建，绝不 `CorruptData` 持久化数据。
- 过滤结果与无索引实现逐点一致（回归：同一 filter 下位图路径 vs exact 路径结果相同）。

## 5. 实施切片（可独立提交/回退）

| 切片 | 内容 | 验收 |
| --- | --- | --- |
| 01-a | per-space 索引管理器 + 数据结构 + 落盘/校验/重建 | 创建索引后 reopen 能恢复；损坏自动重建 |
| 01-b | upsert/delete/compaction 增量维护 live_mask 与 postings | 连续更新后索引与 exact 一致 |
| 01-c | `plan_filter_v2` + 基数聚合 + named/kind 读路径接入 | 高选择性过滤下候选数下降；结果逐点一致 |
| 01-d | 向 ANN 入口（03）与 posting（02）暴露 FilterPlan/Cardinality | 为下推提供接口，不单独改变结果 |

**依赖**：01-c 为 02（规划器）与 03（图内过滤）提供基数输入。
**回滚**：索引是派生态，删除 `field_indexes.bin` 即回退到逐点过滤；读路径改动按切片回退。

## 6. 开放问题（实施前 ADR 确认）

1. per-space 索引是否共用 collection 的字段 schema 定义，还是各空间可声明不同 schema？（建议：各空间独立，与 Qdrant named vector 正交）
2. `live_mask` 与 `points: Vec<Option<NamedPoint>>` 的一致性由谁保证？（建议：在 gate 内与点槽同一临界区更新）
3. 基数近似是否暴露给用户（如 `explain` API）？若暴露需稳定语义。
4. 字段索引与 sparse posting 的 filter 缓存是否合并为统一 verdict 结构？（跨 01/02，建议统一到一个 `FilterContext`）

---

## 7. 实现状态（最终落地记录，事实源为代码）

> 经两轮实现，本节如实记录已落地与未落地切片，避免"文档声称完成但代码未实现"的漂移
> （参见 `named-multi-sparse-status-audit.md` 中 F-3 的教训）。

**已实现（本轮全部切片）**：

- `NamedStore` 与 `KindStore` 各自持有 `PayloadIndexManager`（`src/named_store.rs`、`src/kind_store.rs` 的 `Inner`）。
- engine API `create/delete/list_payload_indexes` 已分发到 Dense/Kind/Named（`src/engine/data.rs`），C ABI / WASM / CLI 经既有 engine API 自动继承，无需新增符号。
- 写路径增量维护：upsert/patch/delete/SetPayload 系列操作 register/unregister slot（`named_store/write.rs`、`kind_store/write.rs`、`{named,kind}_store/lifecycle.rs`）。
- **01-a 内容持久化**：named/kind checkpoint 与 compaction 后调用 `PayloadIndexManager::save(&gen_dir, generation, lsn)` 写入带 generation+lsn 校验的索引内容文件；open 时 `rebuild_payload_indexes_in` 先尝试 `load`+`restore`（校验 generation/lsn 与字段集合），失败再回退到 live payload 全量重建（`{named,kind}_store/lifecycle.rs`、`src/storage/payload_index.rs`）。
- **01-b 独立 `live_mask`**：`PayloadIndexManager` 新增 `live_mask: BitVec`，由 register/unregister/rebuild 维护并随 `PersistedIndexes` 持久化；`plan_filter` 结尾 `pre_mask &= live_mask`，确保墓碑槽永不进入候选上界（开放问题 2 的落点：与点槽在同一 gate 临界区维护）。
- **01-d 基数估计**：新增 `Cardinality::{exact,unknown,min,max}`，`FilterPlan` 携带 cardinality（有 mask 时 `count_ones()` 精确）；被 02 的 `prefer_posting_scan` 消费——高选择性 filter 切 full-scan（`src/storage/payload_index.rs`、`src/kind_store/score.rs`、`{named,kind}_store/read.rs`）。read 路径单次 `plan_filter` 同时取 `pre_mask` 与基数，避免重复规划。
- 读路径 `plan_filter(...).pre_mask` 作为候选上界接入 named/kind 的 `accept` 闭包，**最终仍跑 full filter**，保证语义不变。
- 修复：`PayloadIndexManager::register_slot` 与 `MapIndex::register_slot` 在 slot 超出声明 capacity 时按需扩容——named/kind 先建索引后写点会踩到此前依赖 dense 显式 resize 的越界 bug（`bitvec` `index out of range`）。端到端测试发现并覆盖。

**未实现（明确记录，避免误判为已完成）**：

- **对外 `explain` 接口**：`Cardinality`/`FilterPlan` 目前只在内部消费（规划器），未通过公开 API 暴露给用户（开放问题 3 未定）。
- **精确基数聚合到 ANN 入口**：`count_by_filter` 走 full filter 得精确值；规划阶段用的是 mask 派生的精确基数上界，未引入独立的近似基数估计跨 03 复用。

**回归覆盖**：`tests/named_kind_field_index_test.rs`（5 个端到端测试：建索引填充/匹配 oracle、写更新同步、reopen、compaction，named 与 kind 各覆盖），`src/storage/payload_index/*` 既有单测 + 新增 live_mask 基数测试，`cargo test --offline -p simvec` 全绿（461 lib 单测）。
