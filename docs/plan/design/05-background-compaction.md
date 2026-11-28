# 05 · 后台压实（P-5）

> 证据基线：`simvec d02e64b` / `Qdrant 23065a0`。关联决策：D14（任务类型）、D15（读不中断）、D16（触发指标）、D17（ACK 水位）。
> **核心障碍**：named/kind 当前压实全程持 gate+inner 锁且立即 retire；直接后台化会阻塞查询。必须先引入版本化读 guard。

## 1. 现状（代码核查）

**dense 后台链路（范例）**：
- `engine/maintenance.rs:105-127` `maybe_schedule_compaction`（`jobs` 检查 + `store.needs_compaction()` + `in_flight` 去重 `compact:{name}`）；`:182-199` `after_mutation`；`:254-271` worker Compact 分支写死 `h.as_dense()`；`:319-350` sweep 同样 `as_dense` 过滤。
- 触发：`segments.rs:44-50,220-230` 每段 `tombstone/(live+tombstone)` ≥ threshold 且排除 appendable tail（唯一段例外）；`store_maintenance.rs:25-29`。
- 实现 `compaction.rs:372-459 compact`：`ensure_not_poisoned`→`compact_mutex`→空间预检→无锁尝试（快照建 plan→stage→`queue.quiesce()`+`inner.write` 校验 mutations/next_slot/tombstone 未变→commit，4 次重试）→争用回退。
- 发布：`generation.rs:135-155` staging、`:161-185` publish（fsync_tree→rename→sync_dir→manifest）、`:187-194` retire；`compaction.rs:694-828 commit_generation`：校验→publish→`fault_point`→poison→bind_generation→ArcSwap→内存重映射→`truncate_wal_through`（pin clamp）→**后台等 `Arc::strong_count(&old_files)==1` 才 retire**（`:815-824`）→清 poison。

**named 手动压实**：`named_store/lifecycle.rs:565-639 compact`：`gate.lock()+inner.lock()` **全程串行**（写路径 `write.rs:104-107` 同样 gate+inner）→reclaimed 计算→stage→`stage_compaction`（`:643-803`：按 space append blob、Multi arena put 重置容量 `:671-688`、norms 重映射 `:707-711`、postings 全量重建 `:716-729`、sync 顺序 `:739-748`）→publish→poison→bind→ArcSwap 四句柄→替换内层→`build_ann_map_open`+`rebuild_ann`→truncate→`old_generation.retire()` **立即删，无 Arc 等待**→清 poison。

**kind 手动压实**：`kind_store/lifecycle.rs:386-470,474-602` 同构但单 space、单 arena、无 ANN。

**接口障碍**：`MaintenanceJob::Compact(String)`（`engine.rs:41-52`）只带名字；消费/sweep 经 `as_dense()`（`maintenance.rs:255,333`），`engine.rs:101-120` 另有 as_named/as_kind；`compact_collection`（`maintenance.rs:57-66`）已按 named→kind→dense 分派，可参考。named/kind 无 `needs_compaction`/queue/pin 抽象，只有 `points.len/live_count`（`named_store/read.rs:60-62`）与 `storage_bytes()`（`:81-92`）。

**Qdrant 对照**：`optimization_worker.rs:44-218,293-308`（信号调度 + ResourceBudget 限流）；`vacuum_optimizer.rs:60-66` 点级 `deleted/total>0.2 且 total≥1000`、`:78-110` **named vector 级**取 `indexed_vector_count-available_vector_count` 比例、取最差 space；`optimize.rs:647-785` proxy(COW) 包源段 + temp 构建；版本 `version_tracker.rs:9-31`；`applied_seq.rs:157-171` 每 64 次 fsync；`optimize.rs:472-502` 源段延迟删除 + `ack_pin` 封顶 ACK（`segment_holder/mod.rs:589-610,628-684`）。

## 2. 现有实现合理性评估（【可推翻】）

| 现有假设 | 问题 | 是否推翻 |
| --- | --- | --- |
| 压实全程 gate+inner 锁 | 后台化会阻塞查询（与 dense 的 ArcSwap+延迟 retire 不一致） | 【可推翻】必须加版本化读 guard（D15） |
| 立即 retire 旧 generation | 持旧读句柄的查询会读到已删文件 | 【可推翻】延迟到 Arc 归零 |
| 触发只有 dense 段级墓碑率 | named/kind 无垃圾指标，无法自动触发 | 【可推翻】新增双指标 |
| named/kind 整代重写 | 代价高于 dense，但受 `PayloadStore::put_at` 原地写阻塞（AGENTS.md:34） | 暂不推翻；段级压实列为后续 ADR |
| ACK 无 per-space 水位 | WAL 截断粒度粗 | 【可推翻但延后】先一刀切 |

## 3. 候选路线与权衡

| 决策 | 选项 A | 选项 B | 推荐与理由 |
| --- | --- | --- | --- |
| 任务类型（D14） | 复用泛型 `Compact(name)` | 新增 named/kind 变体 | **A**：改 `as_dense` 为三态分派，`compact_collection` 已有模板 |
| 读不中断（D15） | 保持 gate 全程锁 | ArcSwap 快照 + 延迟 retire | **B**：对齐 dense，否则后台压实不可上线 |
| 触发指标（D16） | 槽比例 `(len-live)/len` | blob/arena 字节比例 + 各 space 最差值 | **两者结合**（对齐 Qdrant 取最差 space） |
| ACK（D17） | generation lsn 一刀切 | per-space 水位 | **先 A，后 B**：降低首版复杂度 |
| 段级压实 | 整代重写（现状） | 段级 | 暂不做（payload 原地写阻塞，AGENTS.md:34） |

## 4. 细化设计

### 4.1 版本化读 guard（D15，前置条件）

```text
问题：named/kind 当前读路径直接 inner.lock() 取 points/blobs/postings，压实 publish 后立即 retire。
方案（对齐 dense 的 ArcSwap）：
- 把 serving 数据打包为 NamedServing/kindServing：
    { points: Arc<Vec<Option<NamedPoint>>>, blobs: Arc<Blobs>,
      arenas: Arc<BTreeMap<u16, MultiArena>>, postings: Arc<Postings>,
      ann: Arc<AnnMap>, generation: u64 }
- 读路径：clone 出 Arc 快照后释放 inner 锁，在快照上完成搜索。
- 压实：stage 新快照 → publish → ArcSwap::swap → 后台线程等旧快照 Arc 归零 → retire 旧目录。
不变量：任何时刻 serving 指针指向完整一致的 generation；旧目录在读者退出前不删。
```

### 4.2 触发指标（D16）

```text
needs_compaction_named(c) -> bool {
  ratio_slot = (points.len() - live_count) / points.len();          // 墓碑槽
  // blob/arena 垃圾字节：
  //   - blob：每点所有空间记录字节 - 当前有效字节（覆盖写产生的旧记录）
  //   - arena：Σ(count<=capacity 的未用容量) + 已被新 offset 取代的旧区域
  ratio_bytes = garbage_bytes / (valid_bytes + garbage_bytes);
  // 取所有 space 的最差值（对齐 Qdrant vacuum 的 per-vector 最差）
  max(ratio_slot, ratio_bytes) >= threshold && absolute_garbage >= min_abs;
}
- min_abs 防止小集合抖动（Qdrant: total≥1000）。
- 指标由 01 的 live_mask 与 MultiArena 的 capacity/count 推导，06 暴露到状态。
```

### 4.3 后台任务接入（D14）

```text
- `MaintenanceJob::Compact(name)` 保持；worker/sweep 改为三态：
    match handle { Dense(s) => ..., Named(s) => compact_named(s), Kind(s) => compact_kind(s) }
- in_flight 去重沿用；send 失败回滚。
- after_mutation 的调用点（data.rs 的 named/kind 写路径）补调度信号。
- 压实主体复用现有 lifecycle.rs 的 compact（已含 staging/publish/poison/truncate），
  只把"全程 gate+inner 锁"改为 §4.1 的快照切换 + 短 gate。
```

### 4.4 提交顺序与 poison（不可变）

```text
1. stage 新 generation（fsync：blobs→arena→postings.flush(lsn)→payload→snapshot，AGENTS.md:31）
2. queue gate（若有）/ 短 inner gate 校验无并发写
3. publish manifest（generation.rs:161-185）
4. fault_point("compaction_after_publish") → poison=true
5. bind_generation + ArcSwap 到新快照
6. truncate_wal_through(lsn)（受 live pin clamp；ACK 按 D17 一刀切 generation lsn）
7. 后台等旧快照 Arc 归零 → retire 旧目录
8. poison=false
失败点：3 后 5 前 → poison 只读（既有语义）；stage 失败 → 丢弃 staging，serving 不变。
```

### 4.5 不变量与验收

- 压实期间读不中断（回归：复制/压实窗口内 count/scroll/search 可用）。
- publish 后 switch 前失败 → poison；派生文件损坏只降级该 space。
- 连续更新后 blob/arena 增长趋稳（对比压实前后 storage_bytes）。
- 故障注入矩阵 `tests/fault_injection_test.rs` 不回退；WAL ACK 不新于 manifest。

## 5. 实施切片

| 切片 | 内容 | 依赖 | 验收 |
| --- | --- | --- | --- |
| 05-a（前置） | NamedServing/KindServing 快照 + ArcSwap + 延迟 retire | 无 | 读不中断；旧目录延迟删 |
| 05-b | 垃圾指标 + needs_compaction_named/kind | 01 的 live_mask | 指标随更新上升 |
| 05-c | worker/sweep 三态 + after_mutation 信号 | 05-a/b | 后台自动压实触发 |
| 05-d | ACK per-space 水位（可选） | 05-c | WAL 截断更精细（ADR 后） |

## 6. 开放问题（ADR）

1. 快照切换是否影响 `with_vector`/scroll 的一致性？（建议：单次调用内固定一个快照）
2. named/kind 是否也做段级压实？（AGENTS.md:34 说被 payload 原地写阻塞，需先改 payload 不可变；列为独立大项）
3. arena 垃圾字节如何精确统计（capacity 未用 vs 被取代区域）？建议 arena 增加 `garbage_bytes()` 计数。
4. 后台压实与 checkpoint 是否互斥？（建议：共用 compact_mutex，避免同时 gen 发布）
