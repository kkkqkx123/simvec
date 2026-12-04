# 大文件职责分析与拆分建议

## 范围说明

仓库中不存在 `crates/` 目录：根目录本身是一个 Cargo crate，另含 `cli/`、`vec-bench/`、`bindings/` 子 crate。因此本次统计覆盖 `src/`、`cli/`、`vec-bench/`、`bindings/` 下全部 `.rs` 文件（排除 `target/`）。

## 统计命令

```sh
find src cli vec-bench bindings -name '*.rs' -type f -not -path '*/target/*' -print0 \
  | xargs -0 wc -l \
  | awk '$1>800 && $2!="total"' | sort -rn
```

共 150 个 Rust 文件，其中 18 个超过 800 行。

## 结果总表

| # | 文件 | 总行数 | 生产代码 | 内联测试 | 职责数 | 结论 |
|---|------|-------:|--------:|--------:|------:|------|
| 1 | `src/storage/postings.rs` | 2876 | ~2349 | 527 | 7 | 必须拆分 |
| 2 | `src/storage/tests.rs` | 2529 | 0 | 2529 | — | 建议按域拆分 |
| 3 | `src/named_store_tests.rs` | 2504 | 0 | 2504 | — | 建议按域拆分 |
| 4 | `src/storage/wal.rs` | 2346 | ~1640 | 706 | 6 | 必须拆分 |
| 5 | `src/named_store/lifecycle.rs` | 2039 | 2039 | 0 | 8 | 必须拆分 |
| 6 | `src/storage/space_ann.rs` | 1245 | ~649 | 596 | 2 | 拆分测试即可 |
| 7 | `src/storage.rs` | 1149 | 1149 | 0 | 3 | 建议拆分 |
| 8 | `src/storage/index_lifecycle.rs` | 1103 | 1103 | 0 | 2 条并行流水线 | 建议拆分 |
| 9 | `src/kind_store/lifecycle.rs` | 1088 | 1088 | 0 | 7 | 必须拆分 |
| 10 | `src/c_api/tests.rs` | 1007 | 0 | 1007 | — | 建议按域拆分 |
| 11 | `src/storage/compaction.rs` | 932 | 932 | 0 | 2 | 可选拆分 |
| 12 | `src/storage/segments.rs` | 928 | ~793 | 135 | 2 | 建议拆分 |
| 13 | `src/engine/maintenance.rs` | 910 | ~865 | 45 | 2 | 建议拆分 |
| 14 | `src/index/hnsw/tests.rs` | 906 | 0 | 906 | — | 建议按域拆分 |
| 15 | `src/storage/payload_store.rs` | 880 | ~504 | 376 | 1 | 仅拆分测试 |
| 16 | `src/storage/payload_index.rs` | 877 | ~705 | 172 | 4 | 可选拆分 |
| 17 | `src/index/persist.rs` | 870 | ~648 | 222 | 2 | 建议拆分 |
| 18 | `src/kind_store/score.rs` | 815 | ~522 | 293 | 3 | 低优先级 |

判定标准：生产代码同时包含 3 个以上可独立命名、可独立测试的职责，且单一 `impl` 块跨数百行，视为“职责过多”；仅因测试膨胀超线的文件只建议拆测试。

---

## 一、P0：职责明显超载，应优先拆分

### 1. `src/storage/postings.rs`（2876 行）

生产代码约 2349 行，`impl Postings` 单块约 626 行（[484-1110](file:///workspace/src/storage/postings.rs#L484-L1110)），文件内同时承担：

- 权重编解码与 dtype 映射：`WeightParams`、`WeightEncoding`（[96-222](file:///workspace/src/storage/postings.rs#L96-L222)）
- 记录格式与 CRC：`encode_record` / `decode_record`（[2220-2348](file:///workspace/src/storage/postings.rs#L2220-L2348)）
- 有序整数的 delta 位压缩：`bit_width` / `pack_deltas` / `unpack_deltas`（[2163-2219](file:///workspace/src/storage/postings.rs#L2163-L2219)）
- 块索引与块解码：`BlockMeta` / `index_record_blocks` / `decode_indexed_block`（[1161-1350](file:///workspace/src/storage/postings.rs#L1161-L1350)）
- 词典与桶管理：`DictEntry` / `DictMap` / `Bucket` / `append_bucket` / `open_bucket`（[234-462](file:///workspace/src/storage/postings.rs#L234-L462)、[1649-1776](file:///workspace/src/storage/postings.rs#L1649-L1776)、[1777-1827](file:///workspace/src/storage/postings.rs#L1777-L1827)）
- 段/manifest 生命周期与落盘：`SegmentMeta` / `Manifest` / `State` / `flush_segment` / `merge_chains` / `write_manifest` / `load_segments`（[281-580](file:///workspace/src/storage/postings.rs#L281-L580)、[1110-1160](file:///workspace/src/storage/postings.rs#L1110-L1160)、[1920-2162](file:///workspace/src/storage/postings.rs#L1920-L2162)）
- 查询游标与多路归并：`RecordStream` / `PendingStream` / `TermStream` / `PostingCursor`（[1351-1648](file:///workspace/src/storage/postings.rs#L1351-L1648)）
- 词频统计：`refresh_doc_freq*`（[1828-1919](file:///workspace/src/storage/postings.rs#L1828-L1919)）

这 7 组职责之间只有数据依赖，没有概念耦合，且各自可独立单测。建议拆为 `postings/` 目录：

```text
src/storage/postings/
  mod.rs          # Postings 公共 API、open/index/update_slot/cursor/visit
  codec.rs        # WeightParams/WeightEncoding、记录编解码、delta 位压缩、CRC
  block_index.rs  # BlockMeta、块索引构建与解码
  bucket.rs       # Bucket/DictEntry/DictMap、桶读写与重写
  manifest.rs     # SegmentMeta/Manifest/State、除段状态与 manifest
  persist.rs      # flush/merge/rewrite/write_manifest/load_segments
  cursor.rs       # RecordStream/PendingStream/TermStream/PostingCursor
  stats.rs        # doc_freq 统计
  tests.rs        # 现 527 行内联测试
```

### 2. `src/storage/wal.rs`（2346 行）

生产代码约 1640 行，`impl Wal` 单块约 730 行（[355-1088](file:///workspace/src/storage/wal.rs#L355-L1088)），同时包含：

- 事务/记录模型与序列化：`WalTxn` / `WalPoint` / `WalRecord` / `WalRecordOnDisk` / `restore_txn`（[111-330](file:///workspace/src/storage/wal.rs#L111-L330)、[1144-1242](file:///workspace/src/storage/wal.rs#L1144-L1242)）
- 追加与 group commit、批量提交：`append` / `append_batch`（[498-740](file:///workspace/src/storage/wal.rs#L498-L740)）
- 段滚动与 spare 预分配：`roll_over_locked`、`create_segment_file`、`take_spare`、`make_spare`（[741-805](file:///workspace/src/storage/wal.rs#L741-L805)、[1452-1532](file:///workspace/src/storage/wal.rs#L1452-L1532)）
- 重放与 mmap 扫描：`replay` / `replay_after` / `read_segment_bytes` / `walk_valid_prefix` / `walk_tail_prefix`（[806-888](file:///workspace/src/storage/wal.rs#L806-L888)、[1243-1451](file:///workspace/src/storage/wal.rs#L1243-L1451)）
- 截断与 ACK 文件：`truncate` / `truncate_through` / `write_ack` / `read_ack`（[889-1036](file:///workspace/src/storage/wal.rs#L889-L1036)、[1533-1580](file:///workspace/src/storage/wal.rs#L1533-L1580)）
- 段命名/枚举/删除：`segment_file_name` / `list_segments` / `remove_segment`（[1586-1640](file:///workspace/src/storage/wal.rs#L1586-L1640)）

建议拆为 `wal/` 目录：`record.rs`（记录模型与编解码）、`segment.rs`（段文件、spare、命名/枚举）、`append.rs`、`replay.rs`、`truncate.rs`、`ack.rs`、`mod.rs`（`Wal` 门面与状态机）。`wal_blobs.rs` 已经是独立文件，可保持不变。

### 3. `src/named_store/lifecycle.rs`（2039 行）

无内联测试，2039 行全部是生产代码，`impl NamedStore` 覆盖：

- 创建/打开：`create` / `create_with_quota` / `open`（[166-479](file:///workspace/src/named_store/lifecycle.rs#L166-L479)）
- Payload 索引重建与快照恢复（[425-580](file:///workspace/src/named_store/lifecycle.rs#L425-L580)）
- Checkpoint、维护状态、ANN 重建、spaces manifest（[581-800](file:///workspace/src/named_store/lifecycle.rs#L581-L800)）
- 压缩计划与三阶段（plan/stage/publish）：`plan_compaction` / `compact` / `stage_from_plan` / `stage_payload_indexes` / `stage_remapped_graphs`（[801-1289](file:///workspace/src/named_store/lifecycle.rs#L801-L1289)）
- Payload 读写、WAL 重放（[1290-1435](file:///workspace/src/named_store/lifecycle.rs#L1290-L1435)）
- Space 编码/写入/视图校验（[1436-1794](file:///workspace/src/named_store/lifecycle.rs#L1436-L1794)）
- 目录布局与 space 元数据构建（[1795-2039](file:///workspace/src/named_store/lifecycle.rs#L1795-L2039)）

同一 crate 中 `named_store/` 已有 `state.rs`、`read.rs`、`write.rs`、`score.rs`、`vector_access.rs`，唯独 `lifecycle.rs` 仍是巨型文件。建议拆为 `named_store/lifecycle/`：`open.rs`、`snapshot.rs`、`status.rs`、`compaction.rs`、`replay.rs`、`payload.rs`、`spaces.rs`、`layout.rs`、`mod.rs`。

### 4. `src/kind_store/lifecycle.rs`（1088 行）

职责与 `named_store/lifecycle.rs` 几乎一一对应（create/open、压缩、重放、payload、check_view），并且存在明显的重复实现：

- `restore_snapshot`、`rebuild_payload_indexes_in`、`load_payload`、`checkpoint_payloads`、`replay_txn`、`check_view` 在两边同名同形（[named 432/480/1290/1304/1315/1731](file:///workspace/src/named_store/lifecycle.rs#L1290-L1330) 与 [kind 313/366/848/863/874/1029](file:///workspace/src/kind_store/lifecycle.rs#L848-L885)）。
- `kind_store/` 同样已有 `state.rs`、`read.rs`、`write.rs`、`score.rs`。

因此这里不只是“拆分”，更适合先抽公共层再拆：把 payload checkpoint、快照恢复、`check_view`、replay 骨架抽到 `storage/` 下的共享模块（或 `spaces_common`），两种 store 只保留各自的 space 模型差异，再把 `lifecycle.rs` 拆为 `open.rs` / `compaction.rs` / `replay.rs` / `status.rs`。

---

## 二、P1：职责混杂，建议拆分

### 5. `src/storage/index_lifecycle.rs`（1103 行）

文件顶部文档明确说明它同时承载 IVF 与 HNSW 两条几乎平行的流水线：

- IVF：`load_ivf` / `rebuild_segment_ivf` / `build_ivf_index` / `drain_pending_ivf`（[192-291](file:///workspace/src/storage/index_lifecycle.rs#L192-L291)、[626-692](file:///workspace/src/storage/index_lifecycle.rs#L626-L692)、[855-943](file:///workspace/src/storage/index_lifecycle.rs#L855-L943)）
- HNSW：`load_hnsw` / `build_hnsw_index` / `drain_pending_hnsw`（[292-503](file:///workspace/src/storage/index_lifecycle.rs#L292-L503)、[556-625](file:///workspace/src/storage/index_lifecycle.rs#L556-L625)、[722-854](file:///workspace/src/storage/index_lifecycle.rs#L722-L854)）
- 公共门面：配置、drop、pending/漂移/自省（[42-191](file:///workspace/src/storage/index_lifecycle.rs#L42-L191)、[693-721](file:///workspace/src/storage/index_lifecycle.rs#L693-L721)、[944-1103](file:///workspace/src/storage/index_lifecycle.rs#L944-L1103)）

建议保持 `index_lifecycle/mod.rs` 作为门面，拆出 `ivf.rs` 与 `hnsw.rs`。两条流水线的锁协议相同，但内部状态与重建逻辑独立，拆分后单文件和单测边界都更清晰。

### 6. `src/storage.rs`（1149 行）

模块根同时承担三件事：

- 模块声明与 `IdMap`（[36-234](file:///workspace/src/storage.rs#L36-L234)）
- `StoreInner` / `CollectionStore` 核心与 Drop/Debug（[235-960](file:///workspace/src/storage.rs#L235-L960)）
- 快照恢复与文件复制工具：`restore_snapshot` / `copy_snapshot_file` / `copy_prefix` / `copy_snapshot_bytes` / `clone_file`（[961-1148](file:///workspace/src/storage.rs#L961-L1148)）

仓库已有 `src/storage/snapshot.rs`（快照信封），把 [961-1148](file:///workspace/src/storage.rs#L961-L1148) 的物理复制逻辑迁过去即可，模块根只保留声明与核心类型。这是低风险、纯移动的拆分。

### 7. `src/storage/segments.rs`（928 行）

两个独立关注点：

- 段清单与选择：`SegmentEntry` / `Manifest` / `derive_entries` / `select_for_compaction` / `write*` / `read_entries`（[20-244](file:///workspace/src/storage/segments.rs#L20-L244)、[496-591](file:///workspace/src/storage/segments.rs#L496-L591)）
- IdTracker 序列化与冷视图：`IdTracker` / `ColdSlot` / `ColdIdTracker` / tracker 读写（[245-495](file:///workspace/src/storage/segments.rs#L245-L495)、[592-793](file:///workspace/src/storage/segments.rs#L592-L793)）

建议拆为 `segments/manifest.rs` 与 `segments/id_tracker.rs`。二者数据格式、CRC、发布时机都不同，混在一起使 `segments.rs` 承担了两套持久化契约。

### 8. `src/index/persist.rs`（870 行）

同时包含：

- 持久化格式：`PersistedIvf`、`PersistedHnsw`、varint、tagged 读写、CRC（[26-369](file:///workspace/src/index/persist.rs#L26-L369)）
- 运行时 mmap 邻接视图：`HnswLinkOverlay`、`MmapHnswLinks`（[370-648](file:///workspace/src/index/persist.rs#L370-L648)）

前者是写盘/读盘契约，后者是查询期只读视图，生命周期完全不同。建议拆出 `index/persist/mmap_links.rs`，格式部分留在 `persist/mod.rs`（或按 `ivf.rs` / `hnsw.rs` 再分）。

### 9. `src/engine/maintenance.rs`（910 行）

- 面向引擎的公共维护 API：build/drop/compact/drain/status/metrics（[14-381](file:///workspace/src/engine/maintenance.rs#L14-L381)）
- 任务调度器：执行守卫、队列路由、worker 循环、重入队（[382-865](file:///workspace/src/engine/maintenance.rs#L382-L865)）

建议拆为 `engine/maintenance/mod.rs`（公共 API）与 `engine/maintenance/scheduler.rs`（`try_begin_collection`、`run_job`、`recv_shared`、`requeue`、worker 循环）。调度器可以脱离引擎类型单独测试，当前却与 API 混在一处。

---

## 三、P2：基本内聚，按需处理

### 10. `src/storage/compaction.rs`（932 行）

主体是压缩这一件事，但混入了通用文件重写工具：`plan_slots` / `write_dir_file` / `write_vectors_file` / `stage_hnsw_segments`（[119-366](file:///workspace/src/storage/compaction.rs#L119-L366)）。如果后续 named/kind 压缩也要复用这些工具，建议抽到 `storage/rewrite.rs`；否则可保持现状。

### 11. `src/storage/space_ann.rs`（1245 行）

生产代码约 649 行，职责单一（per-space HNSW 生命周期与探测）；超线主要因为内联测试从 [650](file:///workspace/src/storage/space_ann.rs#L650) 开始约 596 行。只需把测试移到 `space_ann/tests.rs`，生产代码不必拆。

### 12. `src/storage/payload_index.rs`（877 行）

`PayloadIndexManager` 负责注册、过滤计划、持久化，`FieldIndex` 负责单字段位图；各索引类型已在子模块。`plan_filter` / `condition_mask` / `should_mask`（[421-595](file:///workspace/src/storage/payload_index.rs#L421-L595)）可独立为 `filter_plan.rs`，但整体仍属同一语义域，优先级低。

### 13. `src/storage/payload_store.rs`（880 行）

生产代码约 504 行，职责清晰；测试占 376 行且已分为 `tests` 与 `cow_tests` 两个模块。把测试移到独立文件即可。

### 14. `src/kind_store/score.rs`（815 行）

生产约 522 行，围绕稀疏打分：IDF、候选打分、剪枝、top-k 截断、MaxSim。`prefer_posting_scan`（计划器）与 `sparse_candidate_scores_pruned`（执行器）可分层，但耦合度尚可，暂不强制拆分。

---

## 四、测试大文件

这四个文件全部是测试，不属于“生产职责过多”，但 2500 行级单文件会显著拖慢定位与并行修改：

| 文件 | 行数 | 测试数 | 建议 |
|------|-----:|------:|------|
| `src/storage/tests.rs` | 2529 | 71 | 拆为 `storage/tests/{write,read,payload,snapshot,index,quota,compaction}.rs`，由 `tests/mod.rs` 汇总 |
| `src/named_store_tests.rs` | 2504 | 54 | 按 crud / sparse / multi / patch / snapshot / compaction 拆分 |
| `src/c_api/tests.rs` | 1007 | 13 | 按 misuse / lifecycle / search / maintenance / snapshot / named 拆分 |
| `src/index/hnsw/tests.rs` | 906 | 17 | 按 build / search / delete-heal / persist 拆分，公共夹具留在 `tests/mod.rs` |

测试拆分不改变产物，只调整 `mod` 组织，风险最低，可作为后续所有拆分的先行步骤。

---

## 五、建议实施顺序

1. **纯移动、零行为变化**：`storage.rs` 快照复制逻辑 → `storage/snapshot.rs`；`segments.rs` 的 IdTracker 拆出；各文件的 `mod tests` 外移。
2. **按流水线拆分**：`index_lifecycle.rs` → `ivf.rs` / `hnsw.rs`；`index/persist.rs` → 格式与 mmap 视图。
3. **WAL 结构拆分**：先拆 `record.rs`（纯编解码，最易验证），再拆 `replay.rs`、`ack.rs`、`segment.rs`，最后收敛 `mod.rs`。
4. **postings 拆分**：先拆 `codec.rs` 与 `cursor.rs`（无状态/低状态），再拆 `bucket.rs`、`persist.rs`，`Postings` 门面最后收敛。
5. **named/kind 生命周期**：先抽公共 payload/snapshot/view 逻辑消除重复，再按 open/compaction/replay/status 拆分。
6. **测试目录化**：与上述步骤并行，避免在巨型测试文件上反复制造冲突。

每一步都应保持 `cargo test -p simvec` 通过，拆分期间不改变任何持久化格式、锁顺序和公开 API；`Score contract` 与 `generation.bin` 提交点等约束见 `AGENTS.md`，拆分不得触碰。
