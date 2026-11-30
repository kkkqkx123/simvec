# K-1：稀疏字典 mmap 化（`SparseIndexType`）—— 已实现

> 对应 `named-multi-sparse-ijk-plan.md §5.1` 与 §2 的 Qdrant 对照（`SparseIndexType::Mmap`）。
> 状态：**已实现并验证**（与 K-2 的 `WeightParams`、K-3a 的 `update_slot`、K-3b 的原地 patch
> 同批交付）。下方"未做子项"如实列出本轮未落地的计划条目，不做"已设计即已完成"的表述。

## 1. 改造对象

`src/storage/postings.rs` 的 `State.dict: HashMap<u32, HashMap<u32, Vec<Chain>>>` 原先在每个
segment 把「term → 链列表」全量常驻堆；`open` 时把 manifest 的 term 表全部读入内存。百万 term
的集合仅字典就几十 MB 常驻。bucket posting 体本来就是 mmap 的（`Bucket.map`），所以真正要搬的是
**字典**这一层。

## 2. 已实现的设计决策

- **K1-A**：`types/config/vectors.rs` 新增 `SparseIndexType { MutableRam, Mmap }`（默认
  `MutableRam`）与 `SparseDtypeParams { scale, zero_point }`（默认 identity，供 K-2 用）。
  `VectorSpaceConfig::Sparse` 增 `index_type`/`dtype_params` 两个 `#[serde(default)]` 字段，
  配套 `with_sparse_index_type` / `with_sparse_dtype_params` 构造器和 `sparse_index_type()` /
  `sparse_dtype_params()` 访问器。旧配置缺字段时默认 `MutableRam`。
- **K1-B**：**不引入 `IndicesTracker`**。simvec 的 term 就是开放 u32 维度值，字典项按 term 升序
  排布成定长数组，读路径二分定址——省一份需与快照对齐的 JSON 状态。
- **K1-C**：字典不塞进 `SegmentMeta.terms`（Mmap 模式下该字段为空），而是在每个 segment 目录
  独立写 `dict.bin`：每条定长 20 字节 `{u32 term, u32 off, u32 len, u32 count, 4 reserved}`，按
  term 升序。`DictEntry::{encode,decode}` 负责编解码。
- **K1-D**：`State` 增 `dict_map: Option<DictMap>` / `dict_len` / `index_type`。`Mmap` 模式
  `open` 只 mmap `dict.bin`（`DictMap::open`），不展开成 HashMap；`visit` 对 checkpointed term
  走 `DictMap::find`（二分），pending 增量仍在堆。写锁下、写路径不变：先落 `pending`，checkpoint
  时物化字典 → `merge_chains` → 重写 `dict.bin` → 重映射 → 清空堆表，保持服务态冷。
- **K1-E**：磁盘格式 `FORMAT_VERSION` 2→3、`SPACES_FORMAT_VERSION` 2→3。`SegmentMeta` 增
  `dict_len` 与 `index_type`（`0=MutableRam`, `1=Mmap`）。重开时 tier 不一致直接判为派生数据
  不可复用、丢弃重建（无 legacy 读路径，符合 `AGENTS.md`）。
- **K1-F**：`Postings` 增 `index_type` 字段与 `open_with_index_type(...)` 全参构造器；
  `open` / `open_with_datatype` / `open_with_params` 依次委托，默认 `MutableRam`，零行为变化。
  named 经 `open_postings` 从 `SpaceMeta.sparse_index_type` 传参；kind create/open/compaction/
  reopen 各路径均传 `self.sparse_index_type`。

## 3. 实现后的一致性不变量

- `Mmap` 模式冷开后 `document_frequency` 用 manifest 的 `doc_freq`（已物化的 term→count）；
  `update_slot` 的 df 重算先 `materialize_dict` 再走堆，末尾重发 `dict.bin` 并清空堆表。
- `visit` 同时读堆 `dict`（软 flush 后新增的链）与 `dict_map`（checkpoint 的旧链），二者并集
  才是该 term 的完整 posting 集。
- `BODY_READS`（`#[cfg(test)]` 计数器）在 `decode_record` 自增，用于断言冷开不解码 posting 体。

## 4. 验收（全部通过）

| 测试 | 判据 | 结果 |
|---|---|---|
| `mmap_postings_match_ram_results` | 同数据同查询，两种 tier 的 posting 逐 slot/weight 相等；`mapped_bytes()>0` | ✅ |
| `mmap_postings_open_is_cold` | 冷开 100 term 段，`mapped_bytes()>0`、`term_count()=100`、`BODY_READS=0` | ✅ |
| `mmap_postings_survives_reopen_and_compaction` | 重开 + `update_slot` + 再 checkpoint 后结果不变、`mapped_bytes()>0` | ✅ |
| `sparse_index_type_round_trips_in_config` | `spaces.json` 往返含 `Mmap`/`scale`；旧配置默认 `MutableRam` | ✅ |
| `named_sparse_mmap_tier_search_and_reopen` | 引擎级：Mmap 空间搜索 + checkpoint + 重开结果一致 | ✅ |

全量矩阵：lib 506、`--features c_api` 516、CLI 全绿，0 失败。

## 5. 本轮未做的计划子项（如实标注）

以下条目在原 ADR 中出现，但本轮**未实现**，不宣称完成：

- `on_disk: bool` 兼容别名（`true → Mmap`）。当前只暴露 `SparseIndexType`。
- `SparseMemoryHint { Cold, Cached, Pinned }` 与 `madvise(WILLNEED)` 预热。当前只有 `Cold`
  语义（不预读），未提供预热开关。
- `cursor` 省去 `Vec<(u32,f32)>` 物化的优化（issue-list 残余项）。`PostingCursor` 仍物化。

这些不影响上述验收判据（计划 §5.1 的四项测试均不含它们），可在后续独立提交补齐。

## 6. 回退

`index_type` 是派生数据配置，改回 `MutableRam` 即回到堆实现；v3 段文件按 tier 标记拒绝混用。
`dict.bin` 是纯派生文件，随 checkpoint 重建。
