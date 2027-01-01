# 预存问题改进设计方案（QUEUE-TIMEOUT / BENCH-FRAGILITY / SNAPSHOT-WINDOW / COMPACT-REWRITE）

> 基线：提交 `f018365`（"update mem limit 3 and add new issue analysis"）。输入：`docs/analysis/preexisting-issues.md` 的四条预存问题与文末「待补充验证清单」的 V-* 项，以及 `docs/plan/benchmark-verification.md` §7/§8 的实测数据与异常归因结论。
> 本文只回答三件事：每条问题**怎么改**（机制、落点、边界）、**按什么顺序改**、**改完用什么算完成**。V-* 的测量口径与读数不在此重复。
> 文中出现的文件名/函数名是落点提示，不是实现规格的替代。

## 0. 总览

| 问题 | 方案 | 是否改落盘格式 / 对外接口 | 波次 |
| --- | --- | --- | --- |
| QUEUE-TIMEOUT | Q-A：只允许取消「未入日志」的工单（Queued），Taken 之后不再超时；Q-B：poison 按工单相位分相结算，区分「确定未生效」与「结果待定」，配两个计数与稳定文案 | 否。WAL/清单格式不动；不新增公开错误枚举变体（§1.4） | W1 |
| BENCH-FRAGILITY | 新增共享 `benches/report.rs`：单 config 失败/panic 只标 `skipped` 不中断、时间列重复中位数、确定型列跨重复一致性检查、负载守卫；新增 Criterion 归档脚本 `scripts/bench-round.sh` | 否（只动 `benches/` 与 `scripts/`） | W0（先行） |
| SNAPSHOT-WINDOW | S-A：单遍拷贝+单 open 哈希、FICLONE 探测一次、落稳屏障（`syncfs` 或并行 `fdatasync`+逐目录 fsync）、并行拷贝、增量 base 哈希索引；S-B：钉住+门外拷贝 Stable 集+第二个短门补拷 Volatile 集（V-S3 门控） | 否。清单字段、文件集合、恢复语义逐项不变 | W2 |
| COMPACT-REWRITE | C-A：前缀对齐段的文件级硬链接复用（覆盖面受 V-C2 门控，见 §4.2 的结论）；C-B：段级稀疏布局的增量压实（真正让 `bytes_written` 随垃圾下降的方案，架构设计+分期，需格式版本步进与独立详细设计评审） | C-A 否；C-B 需要格式版本步进（`meta` 能力标记）与读路径支持稀疏段集 | W3 |

**三条贯穿约束**

1. 对外语义只做「从不确定到确定」的收紧，不做放宽：快照字节/清单/恢复语义不变；WAL、清单、文件版本号不变（C-B 例外单独决策）；不新增公开 `VectorSearchError` 变体。
2. 每个行为改动都要有确定性测试定桩：队列已有 `hold_flush`/`panic_before_next_flush`/`fault_point`，快照已有 `snapshot_with_probe`；缺口按需补 `#[cfg(test)]` 钩子（§1.8、§2.5）。性能项一律用 W0 稳定后的重复中位数验收，不认单次读数。
3. 波次依赖：W0 先做（后面所有性能读数都靠它）；W1 / W2(S-A) / W3(C-A 的 V-C2 审计) 三条线互不依赖，可并行；S-B 依赖 V-S3 审计与 S-A 的拷贝/落稳原语；C-B 依赖 V-C2 结论并另立详细设计。

---

## 1. QUEUE-TIMEOUT：提交队列的完成契约

### 1.1 要修什么（代码级复核）

`CollectionStore::apply_txn` 在 `CommitQueue::enqueue` 之后调 `completion.wait(timeout_for_ops(len))`；超时只是**本地放弃等待**，工单仍在队列里。现状三条路径：

| 路径 | 调用方看到 | 实际结果 |
| --- | --- | --- |
| 工单还在 `queue`（worker 被门/慢批卡住） | `Internal("commit queue apply timed out")` | `take_batch` 之后照常入日志、被应用 —— 假失败 |
| 工单已被取走（Taken）或已入日志（Logged），`progress` 不前进超过上限 | 同上 | 一定会被应用（或已应用）—— 假失败 |
| apply 失败 → `poison` | `Internal("commit queue failed: …")` 一律同文案 | `Queued` 的工单永远不会发生；`Logged` 的工单已在 WAL，重开会回放；`Appending` 中 panic 的工单可能已写一半 —— 三类被混成同一句话 |

另外 `apply_records_locked` 中途失败可能已部分应用：失败工单本身也应归入「结果待定」，不是「确定失败」。

### 1.2 目标契约（写进 `apply_txn` 文档注释与 `docs/binding-matrix.md`）

- `Ok(())`：已入日志且已应用（不变）。
- **D 类（确定未生效）**：校验/配额拒绝、入队前失败、`Queued` 被取消、`Taken` 阶段（尚未进入 `wal().append_batch`）的失败。未入日志、未应用、以后也不会发生，**可立即重试**。
- **U 类（结果待定）**：进入 `append_batch` 之后才失败的（`Appending` 中 panic、`Logged` 后 apply 失败/poison）。事务在 WAL 中，由重开回放决定最终是否生效；**不可按未生效处理**；按 id 重试是版本覆盖、幂等，但调用方要知道可能已生效。

关键性质：**超时只可能产生 D 类错误，且被取消的工单绝不进入日志**；入日志之后不再有任何超时。

### 1.3 工单生命周期（状态机）

`Completion` 新增 `phase: AtomicU8`，转换都在持有 `queue.state` 锁时 `store(Release)` 写入：

| 转换 | 触发点 | 说明 |
| --- | --- | --- |
| → Queued | `enqueue` | 初值 |
| Queued → Taken | `take_batch` 把队首整批取走，**在同一个 `state` 锁内**给整批写 Taken | 「已离开 `queue`」就是不可取消的凭据 |
| Taken → Appending | `run_batch` 调 `store.wal().append_batch(&logged)` **之前** | `assign_batch_lsns` 只改内存，仍可判 D |
| Taken → Settled(D) | `validate_batch_payloads` 失败、`append_batch` 返回 `Err`（`abort_unlogged_batch` 后） | 走现有两条分支，只换结算接口（`settle_definite`） |
| Appending → Logged | `append_batch` 返回 `Ok` | |
| Logged → Settled(Ok / U) | apply 成功 / apply 失败（失败后 `poison`） | |
| Appending → Settled(U) | worker 在 `append_batch` 中 panic | 可能已写，保守判 U |
| Queued → Settled(D) | 取消（§1.4）或 `poison` | 不可能已写 |

`poison` 在 `state` 锁内取走 `waiters` 时，按各自的 `phase` 分类结算（矩阵见 §1.5）。

### 1.4 等待循环改造与取消的账目回滚

`Completion::wait` 改为 `wait(self: &Arc<Completion>, queue: &CommitQueue, timeout)`（`Completion::new` 的独立测试用简单版保留或改由队列驱动）：

1. 持 `outcome` 锁，已有结果直接返回；
2. `phase != Queued`：**不再看 deadline**，`settled.wait(&mut outcome)` 直到 `settle`/`poison` 写入结果；
3. `phase == Queued`：`wait_for(min(1s, timeout))`；醒来后若有结果返回；`progress` 前进则 `last_progress = max(last_progress, latest)`；`now - last_progress >= timeout` 时调 `queue.try_cancel(&completion)`：
   - `try_cancel` 锁 `state`：已 poisoned → `NotCancelled`（等 poison 结算）；在 `queue` 中用 `Arc::ptr_eq(ticket.completion, completion)` 找到 → 移出、取 ticket 的 `reserved_ids`、置 phase=Settled(D)、`waiters.retain`、`in_flight -= 1`，记 `drained = in_flight == 0`，释放锁，`drained` 则 `drained.notify_all()`，`completion.settle(Err(D))`；
   - 找不到 → 说明已被 `take_batch` 取走（同一把锁保证互斥），回第 2 步无 deadline 等待。
   - **取消不调 `note_progress`**：取消不是 worker 推进，不能延长其他等待者的 deadline（`settle` 里的 `note_progress` 保持原样，取消走独立的 `settle_cancelled` 路径）。
4. 取消后 `apply_txn` 走既有 Err 分支：`reservation.release()` + `reconcile_engine_budget()`（内存预算不是生效凭据，D/U 两类 Err 都释放，不变）。

**取消的账目回滚**（都要做，缺一不可）：

- **`inner.reserved` 引用计数化**：`IdMap<()>` → `IdMap<u32>`。`reserve_slots_locked` 对每个 `Upsert` 且 `!inner.contains_id(id)` 的 id 计数 +1（即使该 id 已被别的工单保留），返回本工单加过的 `Vec<PointId>` 存进 `Ticket.reserved_ids`；`apply_upsert_locked` 的 `remove_value(&id)` 改为「存在则 -1，为 0 才删」；`abort_unlogged_batch` 同样改成逐 id 递减。取消时对 `reserved_ids` 逐个递减。`validate_admission_locked` 的 `reserved.len()` 仍是「不同保留 id 数」，语义不变；后来者共享的保留不会因前一个取消而丢失计数（否则 `max_points` 会多放行）。
- **`in_flight` / `drained` / `waiters`**：`try_cancel` 内一次完成并唤醒 `drained`——漏掉会让 `quiesce()` 的 `wait_drained` 永远等下去，必须有测试断言（§1.8 第 1 条）。
- **LSN**：未 take 不分配 LSN，取消天然无空洞，不需要 `abort_unlogged_batch`。
- **engine 内存预算**：见上，由 `apply_txn` 的 Err 分支统一释放。

**错误文案与可注入超时**：常量集中放 `queue.rs`，并保留旧子串以便平滑替换现有断言：
- `COMMIT_CANCELLED`：`"commit queue apply timed out; transaction cancelled before logging"`；
- `COMMIT_FAILED_BEFORE_LOG`：`"commit queue failed before logging: {reason}"`；
- `COMMIT_UNCERTAIN`：`"commit outcome uncertain (durable in WAL, resolved by replay on reopen): {reason}"`。
超时仍取 `timeout_for_ops(ops.len())`；生产常量不动，`#[cfg(test)]` 给 `CommitQueue` 加 `stall_timeout_override: Option<Duration>`。

### 1.5 poison 分相结算矩阵

| poison 时的 phase | 结果 | 文案 |
| --- | --- | --- |
| Queued（`queue` 已清） | Err(D) | `COMMIT_FAILED_BEFORE_LOG` |
| Taken（未进 `append_batch`） | Err(D) | `COMMIT_FAILED_BEFORE_LOG` |
| Appending | Err(U) | `COMMIT_UNCERTAIN` |
| Logged（未应用 / 部分应用） | Err(U) | `COMMIT_UNCERTAIN`（apply 失败那一条带原始失败原因） |
| 已 Settled | 不参与（保持 Ok 或已有结果） | — |

`poison` 之外的两条 `run_batch` 失败分支（payload 校验、WAL 组提交）保持为 D，文案不变，只改为显式 `settle_definite`。

### 1.6 指标与文档

- `MetricsSnapshot` / `MetricsRecorder` 新增两个计数：`commit_cancelled`（`try_cancel` 成功 +1，同时说明「该次写未生效」）与 `commit_outcome_uncertain`（结算 U 类 +1）；按现有 `record_*` 风格补 recorder 方法与 OpenMetrics 导出（`simvec_commit_cancelled_total`、`simvec_commit_outcome_uncertain_total`）。这就是 Q-B 的可观测面，也补上原分析里「无任何计数可查」的观测缺口。
- 不新增公开错误枚举变体，理由：`VectorSearchError` 未标 `#[non_exhaustive]`，加变体是下游穷举 `match` 的破坏性变更；六个绑定都只按 C 码分派，新增码要同步头文件与绑定矩阵，而 `Internal` 已经映射 `SIMVEC_INTERNAL`。**V-Q4 的审计只确认这一点**；「带 payload 的类型化变体」记入下一 minor 的长期项，不进本轮。
- 同步 `docs/binding-matrix.md`（或对应错误语义表）加两行：D 类可重试、U 类结果待定；`apply_txn` 文档注释写同一份契约。

### 1.7 范围与残余风险

- 只影响 dense `CollectionStore` 的 `CommitQueue`；`named_store` / `kind_store` 走 `commit_records_locked` 同步写，无队列超时。
- 等门（`begin_write` 在 `quiescing > 0` 时）本来就没有超时，本轮不改。
- Taken 之后不再超时 ⇒ 若 worker 永久卡死在不可中断的 fsync 类系统调用里，调用方会无限等待（现状也只是等到超时拿一个假失败）。**可选的 worker 卡死看门狗**（默认不做，仅登记）：`progress` 超过 `10 × timeout` 未动且仍有 Appending/Logged 工单 → `poison("worker stalled")`，把等待者转成 U 类确定失败（已入日志、重开必回放）。它的阈值不按「瞬态零进展」计，因此不会重演「邻写尖峰 poison 健康库」；是否落地留给后续决策。
- 不做异步提交/取消 token API；不做 apply 幂等重试协议。

### 1.8 实施步骤与测试

| 步 | 改动 | 测试（`src/storage/queue_tests.rs` / 集成） |
| --- | --- | --- |
| 1 | phase 状态机 + `wait(queue, timeout)` + `try_cancel`（暂不含 reserved 回滚） | `queued_ticket_timeout_never_applies`：`hold_flush` 后提交，注入短超时 → 返回 D 文案；`release_flush` 后断言点不存在、WAL 无记录、`next_lsn` 未前进；`cancel_wakes_quiesce`：取消最后一个在队工单后 `quiesce()` 立即返回；`taken_ticket_ignores_deadline`：新增 `#[cfg(test)] hold_taken: bool`（worker 取走整批后、flush 前停住）→ 等待者不返回超时错误，放行后 `Ok` |
| 2 | `reserved` 计数化 + 取消回滚 | `cancel_releases_reservation_for_later_ticket`：A（新 id）取消后 B 同 id 入队并应用，`live_count` 正确、`max_points` 计数不超发；`abort_unlogged_batch` 计数不为负 |
| 3 | `poison` 分相 + 两个计数 + `settle_definite` | `poison_taken_panic_is_definite`：`panic_before_next_flush` → D 文案、`commit_outcome_uncertain == 0`；`poison_logged_is_uncertain_and_replays`：新增 `#[cfg(test)] panic_after_logged: bool`（`append_batch` 返回 Ok、phase=Logged 之后 panic）→ U 文案、`commit_outcome_uncertain == 1`，reopen 后该点存在（U 语义的直接证据）；`poison_mixed_batch_classification`：一批里同时有 Queued/Taken/Logged 三类，逐条断言文案 |
| 4 | 文档与指标导出 | `docs/binding-matrix.md`、`apply_txn` 注释、metrics 字段与 OpenMetrics 快照测试 |

回归：`cargo test -p simvec` 全量；Q-A 的 test 1/2 循环 100 次核稳定性；现有 `queue_tests.rs` 里依赖旧「同一句 timed out」文案的断言按新常量改写，`Completion::new()` 的独立测试保留。

---

## 2. SNAPSHOT-WINDOW：缩短快照持门时间

### 2.1 复核与新发现

分析已确认持门内三块成本（CRC 全读、拷贝二次读、`sync_tree` 逐文件+逐目录 fsync）。复核 `src/storage.rs::snapshot_capture_inner`、`snapshot.rs`、`generation.rs` 后还有三点，前两点应在 S-A 一并修掉：

1. **校验与拷贝两次 open（TOCTOU）**：`copy_snapshot_file_with_sink` 先 `file_checksum_prefix(src)`（第一次 open、读全文件）再 clone/`fs::copy`（第二次 open，按路径重开）。而 `drain_pending_hnsw` / `drain_pending_ivf` 只持 `build_mutex`、**不持 `compact_mutex`**，会在快照持门期间经 `save_hnsw_at`（tmp + rename）替换图形文件：清单记的是旧 inode 的 CRC，拷到的是新 inode 的字节 → 快照 `verify_snapshot` 失败（或恢复出与清单对不上的文件）。改成单 open、读与哈希同一遍之后，该竞态结构性消失。
2. **增量基查表 O(n²)**：每个文件 `info.files.iter().find(...)`；改成构建一次 `HashMap<&str, &SnapshotFile>`。
3. **fsync 串行是主要头项**：`generation::sync_tree` 对 dest 逐文件 `sync_all` 再逐目录 fsync；ext4 上每次 fsync 一个 jbd2 提交，N 个文件 ≈ N 次串行提交——这是 8s 里更可能的大头，不是拷贝带宽。

支撑 S-B 的两个事实（已核对）：`snapshot_capture_inner` 全程持 `compact_mutex`，`checkpoint_inner`、压缩、完整索引构建都以 `compact_mutex` 开头，所以只要快照持着它，会挪动「稳定集」的维护动作都进不来；门外能改目录的只剩 commit applier（尾段、`meta.bin`、payload、WAL 追加）与 `drain_pending_*`（派生图文件）。

### 2.2 S-A：不改语义的降本（必做）

**a) 每个普通文件三种拷贝模式之一**

| 模式 | 适用 | 做法 |
| --- | --- | --- |
| `Stream` | 全部文件的兜底；WAL 带 `limit` 的前缀（`limit = valid_end`，`len` = 实际拷贝字节数，与现行一致） | 源 open 一次 → `create_new` 目标 → 循环 `read`（256 KiB 块）→ `hasher.update` → `write_all` → 视落稳档位决定是否 `sync_data()` → 返回 `(len, crc32)`。**一次 open、单遍读写哈希** |
| `Clone` | 非增量、`limit = None` 且卷支持 | Linux `FICLONE`；**探测只做一次**：首个可克隆文件尝试，`EOPNOTSUPP/EXDEV/EINVAL/ENOTTY/EISDIR/EPERM` 视为「本卷不支持」置位，此后全走 `Stream`；`ENOSPC/EIO` 照常报错。克隆成功后仍需读源一遍算 CRC（清单字段不变），省的是写路径 |
| `Link` | 仅增量（有 base） | 先只读+哈希一遍 → 按 rel 查 base 索引：`version/len/crc32` 全同且 base 文件存在 → `hard_link`（失败退化为 `Stream` 再读一遍）；未命中 → `Stream`（只有变更文件二次读） |

非增量模式永远 `Clone` 或 `Stream`，**不会**先哈希再拷。`CopyCtx { clone: CloneState }` 承载探测状态，彻底去掉「每文件试克隆→失败→删目标」的固定开销（ext4 不支持 FICLONE，现状每个文件都付一次）。

**b) 并行**：`std::thread::scope`，worker 数 `min(available_parallelism, 8)`；目录先按路径建好（`create_dir_all`），文件用共享原子下标分发；每文件返回 `Result<SnapshotFile>`，首错记下并停止派发，join 后返回；最终 `files` 按 `path` 排序（清单确定性；`verify_snapshot` 不依赖顺序）。`on_copy` 探针仍在派发前、单线程上下文调用，语义不变。

**c) 落稳屏障**（替代 dest 上的 `generation::sync_tree`；`sync_tree` 本身保留给 `create`/`publish`/`restore`）：

- `Syncfs`（`cfg(target_os = "linux")` 且计划新文件数 ≥ 16）：worker 内不逐文件 sync；全部写完后对 dest 根目录 fd 调一次 `libc::syncfs`——一次刷整个文件系统的脏页与元数据，目录项随之落盘，无需再逐目录 fsync。代价：同卷其他租户的脏页也计入这一次往返，但只付一个往返。
- `PerFile`（非 Linux 或文件少）：worker 内写完即 `sync_data()`（并行），全部完成后对本次新建目录自底向上各 `sync_all` 一次。**硬链接复用文件不 fsync**（数据来自已落稳的 base），只需目录 fsync。
- 两档之后都执行 `snapshot::write(snapshot.json)`（自带 fsync + 父目录 fsync）。契约：返回 `Ok` 时 dest 下所有文件与目录项均已落稳，与现行 `sync_tree` 之后等价。档位用 cfg 常量 + `SIMVEC_SNAPSHOT_SYNC=perfile|syncfs` 环境覆盖，留给 V-S1 口径的 fsync 计数对比与 V-S5 的重复中位数共同决定默认档。

**d) 清单承诺**：`files` 的 `path/version/len/crc32` 与现行逐项相同；不新增、不遗漏文件；`snapshot.json` 字段与版本不变。验收脚本对同一 collection 比修改前后排序后的 manifest 逐项相等。

### 2.3 S-B：钉住 + 门外拷贝 + 追赶（V-S3 门控，S-A 之后）

目标：持门只做「钉住 + 拷易变集」；稳定集在门外拷，用封条校验，变了在第二个短门内补拷。全程不放开 `compact_mutex`。

**文件分类（唯一函数 `mutability_class(rel, layout)`，未知路径一律 `Volatile`，表由 V-S3 固化）**

| 类 | 预期集合 | 依据 |
| --- | --- | --- |
| `Volatile`（短门内拷） | `generation.bin`、`wal/` 有效前缀、`meta.bin`（applier 在容量变化/保存间隔写）、尾段目录（`segments/<tail_start>/` 的 `vectors.bin`/`keys.bin`/`tombstones.bin`/`id_tracker.bin`/`vector_dtype.bin`）、所有段的 `payloads_store/`（page_*.bin / tracker / tracker.journal.bin / bitmask / layout）、`hnsw_seg_*`/`ivf_seg_*`/`quant_seg_*`（`drain_pending_*` 只持 `build_mutex` 可写） | applier 或 drain 可能写的全部 |
| `Stable`（门外拷 + 封条校验） | 其余一切；主力是已封口段的 `vectors.bin`/`keys.bin`（字节大头），以及 checkpoint-only 文件（`segments.json`、`field_indexes.bin`、各段 tombstones/冻结段 `id_tracker.bin`、payload 的持久 tracker 等——checkpoint 需要 `compact_mutex`，快照持着它） | 持 `compact_mutex` 期间无写入者 |

**协议**

1. **Gate#1（短）**：`compact_mutex` + `queue.quiesce()`。读当前 `generation`、`wal.pin_ack(gen.lsn())`、`valid_end = wal.valid_range()`；遍历目录树得 `plan: Vec<Entry>`，每条记 `SealToken { rel, kind, dev, ino, len, mtime_ns, ctime_ns }` 并按上表分类；在门内拷完 `Volatile` 集（含 WAL 前缀）并写清单条目。释放 quiesce，**继续持 `compact_mutex` 与 pin**（pin 保底：其间 truncate 被钳在 L0，WAL 有效前缀不会被动）。
2. **Phase 2（门外）**：并行拷 `Stable` 条目；每条：open 一次 → 读前 `fstat` 比 `SealToken`（不等 → 标 Dirty 跳过）→ 单遍读+哈希写入 dest → 读完对同一 fd 再 `fstat` 比对（不等 → Dirty，dest 文件作废）。CRC 来自实际拷到的字节。
3. **Gate#2（短）**：`queue.quiesce()`；**重新遍历目录树**（Phase 2 期间 applier 可能新建尾段目录/新 page 文件，drain 可能重命名或删除图文件）：新出现的路径一律按 `Volatile` 在门内拷，消失的条目从清单剔除；`pin.set(gen.lsn())` 钉到当前水位并重取 `valid_end`，重拷 WAL 前缀与全部 `Volatile` 条目（它们一定新于 Gate#1）；对 `Dirty` 的 `Stable` 条目在门内重拷（预期为空；非空即 V-S3 漏项，记 `snapshot_stable_dirty_total` 并计数）。最多 `CATCHUP_ROUNDS = 2` 轮，仍不干净则退回 S-A（同一 dest 全量重拷）。释放 quiesce 与 pin。
4. 写 `snapshot.json` + 落稳屏障（同 S-A c），释放 `compact_mutex`，返回。

**一致性论证（责任所在）**：最终清单里的 `generation.bin`、`meta.bin`、所有文件与 WAL 前缀都取自 Gate#2 时刻：`Stable` 文件在 Gate#2 时与 Gate#1 封条一致（先查后查两次 `fstat`，`mtime/ctime/size/ino` 任一变化即判 Dirty 重拷），`Volatile` 文件在 Gate#2 重拷。`compact_mutex` 全程持有，所以 checkpoint/压缩/完整建索引不在门内发生；`Stable` 集合在持锁期间无写入者（V-S3 的审计产物 = 这张表 + 每类写入点清单，落成 `mutability_class` 的代码注释 + 表驱动单测：测试夹具生成的每个 rel path 都必须有明确分类，不允许落到 `Unknown`）。恢复语义与现行完全相同：清单 lsn L，文件为 L 时刻一致像，WAL 含 ≤ `valid_end` 记录。

**准入与回退**：`Volatile bytes ≤ max(8 MiB, 25% × total)` 才走 S-B（payload 重库/小库/fresh 库直接走 S-A）；门限在 V-S3 审计时记录典型库的 Volatile 占比后校准。

**预期**：Tier B（20k×64、无 payload）的 Volatile 集 = 尾段 + `meta.bin` + WAL ≈ 数百 KB，持门期望回到毫秒级；payload 重的库不进 B，收益仍由 S-A 提供。

### 2.4 被否方案

维持分析文档结论：不带 WAL 的快照（快照时刻不一致，恢复要求 WAL 有效前缀）；「同卷 syncfs 无条件单发」（非 Linux 不存在，且小文件集不值得付整卷往返，故只作 Syncfs 档）；不在快照内做 `verify_snapshot`（那是独立入口）。

### 2.5 实施步骤与验收

| 步 | 改动 | 测试 / 验收 |
| --- | --- | --- |
| 1 | S-A 拷贝原语（Stream / Clone 探测一次 / Link + base 哈希索引） | `incremental_reuses_unchanged_files` 保持通过；`snapshot_manifest_matches_baseline`（改造前后逐项 `path/len/crc32` 相等）；`clone_probe_attempted_once`（`#[cfg(test)]` 计数钩子；V-S2 的 /tmp、/data 等盘实测结果作为探测策略的验收口径）；`snapshot_single_open_under_concurrent_drain`：并发 `drain_pending_*` 替换图文件时反复快照，`verify_snapshot` 全过（TOCTOU 回归） |
| 2 | 落稳屏障 + 并行 + 计数 | `snapshot_durable_before_manifest`：注入 manifest 写失败，dest 无 `snapshot.json`；`snapshot_window_bench` Tier A/B 各 3 次重复中位数（W0 之后，即 V-S5 的口径）：窗口比不升；Tier B 持门目标 ≤ 1.5s（待实测验证的目标，不是承诺），并报出 Syncfs/PerFile 两档读数 |
| 3 | S-B：`mutability_class` + 表驱动测试 + 计数 + 新探针，再按协议实现 | `fuzzy_snapshot_equals_gated_bytes`：同一 store 连续快照、强制 S-A 与 S-B，清单排序后逐项相等；`fuzzy_snapshot_with_concurrent_writers`：写线程 + 维护线程并发下重复 50 次 `verify` + restore 成功；`fuzzy_falls_back_when_payload_large`；`snapshot_stable_dirty_total == 0`（即 V-S4） |
| 4 | 决策点 | S-A 完成后若窗口比已 ≤ 10×，S-B 暂缓（代码不启用，仅留审计表）；仍超则按 V-S4 正确性门槛与 V-S5 收益推进入 |

---

## 3. BENCH-FRAGILITY：报告式基准的隔离、重复与守卫

### 3.1 复核（现状落点）

5 个报告式 bench 逐个对照：

| bench | 现状失败点 |
| --- | --- |
| `concurrent_write_bench` | writer 线程内 `upsert_*().unwrap()`、主线程 `join().unwrap()`：一次错误即整轮退出、无表；单次 totals；无字节列；无重复 |
| `snapshot_window_bench` | 每档 `run().unwrap()`；单次 ms；无窗口比重复 |
| `compaction_io_vs_garbage` | `run_case().unwrap()`；`bytes_written` 与 `ms` 均单次 |
| `wal_replay_bench` | `run().unwrap()`；`scan_ms`/`open_ms` 单次 |
| `alloc_stats_bench` | 全链路 `.unwrap()`；单次计数无一致性校验 |

Criterion 侧：约 13 个 wall-time bench 共享函数名/组名，`target/criterion/**/new` 会被下一档、下一次覆盖（Tier A 的 `estimates.json` 被 Tier B 同函数覆盖），仓内 `scripts/` 只有 `build-cli.sh` 与 `publish.sh`，没有跑前归档的动作。

### 3.2 共享 harness：`benches/report.rs`

与 `quick.rs` 同构：`#[path = "report.rs"] mod report;`，`autobenches = false` 已保证它不是 bench target，不新增依赖（loadavg 读 `/proc/loadavg`，时间用 `std::time`）。核心 API 与语义：

- `Status { Ok, Invalid(String), Skipped(String) }`，统一表尾汇总 `cases=N ok=N skipped=N invalid=N`；只要程序跑完退出码就是 0，证据以表为准。
- `load_avg() -> Option<f32>`（`/proc/loadavg` 首列，非 Linux 为 `None`）、`load_guard(load, ncpu)`：`load > 0.75 × ncpu` → 该行 `Invalid`（**仍执行并打印数值**，只降级为不可比，不丢证据）；`SIMVEC_BENCH_IGNORE_LOAD=1` 可强制 ok 但仍打印 load 列。
- `repeat<T, F: FnMut() -> Result<T, String>>(n, f) -> Vec<Result<T, String>>`：内部 `catch_unwind(AssertUnwindSafe(f))` 把 panic 转成 `Err("panic: …")`（取 payload 文案）；`n` 默认取 `SIMVEC_BENCH_REPEATS` 或 3（QUICK 档也保持 3）。
- `median(&mut [f64]) -> Option<f64>`；行有效 iff 全部 reps 成功、负载守卫通过、确定型列各 rep 相等；时间列取中位数，并在 `runs` 列印出全部 3 个值（`t1/t2/t3`）便于复核。某 rep 失败 → 行 `skipped: <首错>`；确定型列不等 → 行 `mismatch: <列名 值…>`。
- 输出列统一：`case | 各指标列 | median | runs | load | status`。

### 3.3 各 bench 的改法与重复策略

| bench | 失败语义 | 重复策略 | 确定型列（跨 rep 必须相等） |
| --- | --- | --- | --- |
| `concurrent_write_bench` | 线程闭包返回 `Result<(), String>` 经 `mpsc` 回收（panic 也算），`run_store_phase/run_engine_phase -> Result<Row, String>`；任一 writer 失败 → 该配置行 skipped | 每次新 scratch + 新 store（破坏性），3 次；总耗时/尾延迟取中位 | 落地字节列、最终 live 点数 |
| `snapshot_window_bench` | `run -> Result<Row, String>` | 同一 store、3 个不同 dest 目录（非破坏性；首跑可能是冷缓存，3 值全列） | 拷贝字节数、文件数、manifest 条目数 |
| `compaction_io_vs_garbage` | `run_case -> Result<Row, String>` | 每次重建 fixture（压缩改状态），3 次；`bytes_written` 用中位 | `bytes_written`（3 次不等即 mismatch —— 免费的新不变量断言） |
| `wal_replay_bench` | `run -> Result<Row, String>` | 同一目录重开 3 次（非破坏性） | `wal_bytes` |
| `alloc_stats_bench` | 去掉全部 `unwrap`，阶段失败 → 该阶段及后续行 skipped 并打印已得行；保留表格形态 | 计数不做时间中位；`SIMVEC_BENCH_DETERMINISM=1` 时全流程跑两遍比 alloc 计数/字节，完全相等才算 ok（默认关，QUICK 冒烟建议开） | alloc 计数、alloc 字节、free 计数 |

各 bench 顶部的「Run」注释同步写明档位、重复次数与 load 阈值含义。

### 3.4 Criterion 归档脚本

新增 `scripts/bench-round.sh <round-label> -- <cmd…>`（POSIX sh）：

1. `archive=target/criterion-archive/<UTC时间戳>-<label>/`；写 `meta.txt`：`git rev-parse HEAD`、`git status --porcelain` 的哈希、`rustc -V`、`nproc`、`date -u`、`cat /proc/loadavg`、完整命令。
2. 跑前：`find target/criterion -path '*/new/estimates.json'` 逐个 `cp --parents` 到 `archive/pre/`（保留 bench/函数层级）。
3. 执行命令，stdout/stderr `tee` 到 `archive/log.txt`，保留退出码。
4. 跑后同样复制到 `archive/post/`。每个函数一份 `estimates.json`，标签含量级（如 `tierB`），不同档不再互相覆盖。
5. 约定（写入脚本用法注释与 AGENTS.md 命令节）：每档一次调用，如 `scripts/bench-round.sh tierA-full -- cargo bench --bench snapshot_window_bench`；比较只认同一 label 内的中位数。
6. 边界：空树（没有 `target/criterion`）时 `pre` 为空不报错（§3.5 第 3 条）。

### 3.5 验收

- V-B1：以 hog 进程把负载推高过核数后跑 `concurrent_write_bench`（QUICK 档即可）→ 退出码 0，不 panic 不中断，受影响的配置行标 `invalid`（分析表里写作 skipped，语义相同：该行不作为有效证据）并给出原因，未受影响的列照常出数；
- V-B2：双树（Tier A / Tier B）各 3 次重复中位数成表，对照 `benchmark-verification.md` §7 历史值；Tier A 的 `estimates.json` 未被 Tier B 覆盖；
- V-B3：归档脚本按 §3.4 落地并在空 `target/criterion` 树上可跑：`pre/`、`post/`、`meta.txt`、`log.txt` 齐备，任一档结果可事后解析；
- harness 自测（不占 V 编号）：`report.rs` 的 `#[cfg(test)]` 单测（`cargo test -p simvec --benches`）注入一个 panic case 与一个 Err case，断言输出 `skipped: …` 且其余行正常；确定型列跨 rep 不等 → `mismatch` 行。

### 3.6 边界

不改 Criterion 类 bench 的测量方式；报告式 bench 仍不做统计显著性（它们回答的是字节/计数/窗口，时间只是辅助列）；不引入外部依赖。

---

## 4. COMPACT-REWRITE：压缩写放大

### 4.1 复核：为什么现在必然 O(live bytes)

`plan_slots` 把存活槽稠密重编号到 `[0, live_count)`；`stage_generation` 对所有段重写 `vectors.bin`/`keys.bin`/tombstones/tracker，对全部存活 payload 重新 `compact_to` 到新 store，并重建全部派生索引（HNSW group、IVF、quant）。发布前整代写完再 rename ⇒ `bytes_written ≈ live 字节 + 全部派生`，而回收的只有死字节：垃圾率越低，每回收 1 字节要写越多。要动的是「重写面」本身，不是 IO 调优。

### 4.2 C-A：文件级复用（先审计、按 V-C2 结论投入）

**判定推导**：段宽 `c = segment_slots`，旧段 `s` 起点 `start = s·c`。新编号下 `new_start = start − dead_before(start)`，其中 `dead_before(start) = |{slot < start : tombstoned}|`。段文件内容（vectors/keys）是段内局部序，不含全局起点，所以整文件字节相同的充要条件是：

1. 段内无 tombstone（否则行被丢）；且
2. `dead_before(start) % c == 0`（新段边界仍是 `c` 的倍数，段内局部序保持 identity）。

**结论（要写死，避免过度承诺）**：条件 2 对分散垃圾几乎不成立（`dead_before` 是任意累积量，命中 `c` 倍数的概率 ~`1/c`）。能稳定成立的只有**干净前缀**（`dead_before = 0`）：首个含垃圾段之前的全部段。因此 C-A 的覆盖 = 干净前缀；**头部有垃圾的夹具（现有 `compaction_io_vs_garbage` 正是：删除 ids `0..garbage` 落在首段）覆盖为 0，步进曲线不会动**。V-C2 量出前缀覆盖率后再决定是否实现——预期结论是「只对『旧段有垃圾、尾部干净』的负载有效，对均匀覆写/头部垃圾无效」，若 V-C2 覆盖率 < 20% 则**不实现 C-A**，直接进 C-B。

若 V-C2 覆盖率 ≥ 20%，实现如下（不改任何格式）：

- 对覆盖段（整段 identity）在 `stage_generation` 里 `hard_link` 旧代 `vectors.bin`/`keys.bin`；`tombstones.bin` 直接重写（≤ 128 B，不值得链接）；`id_tracker.bin` 重写（`lsn` 字段随水位变，不链接）；
- `payloads_store/` 目录整体逐文件链接（identity 映射下 tracker 的 slot 键不变，tracker+journal+bitmask+pages 作为一整套一起链接，开库时 replay journal 即自洽）；
- `hnsw_seg_*`/`ivf_seg_*`/`quant_seg_*`：仅当整个 group 的所有段都可复用且旧文件存在、打开校验通过时链接，否则照旧重建；
- `quant.bin`、`field_indexes.bin`、`segments.json`、`meta.bin` 照旧重写。
- 并发安全：共享可变 inode（payload pages/journal）只在「提交时 raced 检查通过」才合法（即 V-C3 的「链接文件发布安全」）——lock-free 尝试在 `commit_staged_payload` 门下校验 mutation 计数，不通过重试或回退持门路径；持门路径 staging 期间无写入，链接安全。**前置检查点**：按 V-C1/V-S3 合并审计的可变清单，确认 mutation 计数覆盖 payload 变更与 tombstone 变化，未被覆盖的不得链接（宁可重写）。

### 4.3 C-B：段级稀疏布局的增量压实（架构设计，另立详细设计评审）

C-B 是让 `bytes_written` 随垃圾下降的方案：不动未受影响的段，只重写选中的受害段（victim），未选中段整文件硬链接（0 字节写）。

**槽位空间模型变更**：槽位地址仍是 `start + local`，但**段集合显式且可稀疏**——新代的段只存在于「被复用或被重定位的旧段起点」上；被清空的段目录缺席（其槽区全死）。`segments.json` 的 `SegmentEntry` 已有 `start/end/capacity` 字段，改写**仅含存在段**的条目；`meta.next_slot` 语义改为「最高占用段的 end」，允许缩小。

**选段（victim selection）**：候选 = 所有含死槽的段（**尾段必须属于 V**：它写活跃，链接它等于共享可变 inode；且尾段通常是垃圾大头）。代价 `Σ_{s∈V} live_bytes(s)` 写 + V 外 0 写 + 元数据/派生小项；收益 = V 中死槽数。贪心：按 `dead_slots(s) / live_bytes(s)` 降序装入 V，直到回收量满足触发目标（`reclaim_target` 来自配额/软水位，`vacuum_min_vectors` 的触发语义不变），并受新常量 `COMPACT_WRITE_BUDGET` 封顶（不与 build budget 混用）。

**重定位算法**：V 的段起点升序 `v0 < v1 < … < v_{k-1}`（都是 `c` 的倍数）。V 的活跃槽按 `(seg, local)` 序拉平成 `j = 0..L-1`（`L ≤ k·c` 恒成立），新槽 = `v_{⌊j/c⌋} + (j mod c)`——新段只落在 V 的起点上，不侵入非 V 槽区；尾部多余的起点无行 → 段缺席。非 V 段 identity 不变。`live_count` = Σ live；剩余 tombstone = 非 V 段原有死槽；`next_slot` = max(最后一个非空段 end, 非 V 最高段 end)，无段则 0。

**每类文件处置矩阵**

| 对象 | 处置 |
| --- | --- |
| 非 V 段：`vectors.bin`/`keys.bin`/`tombstones.bin`/`id_tracker.bin`/`vector_dtype.bin`、`payloads_store/` | hard_link（0 写；冻结段不可变，且尾段已在 V） |
| V 的活跃行 | 写到新位置：vectors/keys 按新槽写；payload 只对 V 行 `compact_to` |
| V 的新段 / 空余 | tombstones 新建、tracker 按新 offset 重写、`vector_dtype.bin` 链接；空段不建目录 |
| 全局：`meta.bin`、`segments.json`、`quant.bin`、`field_indexes.bin` | 重写 |
| 派生索引 | 不含 V 段的 HNSW group / IVF 段 / quant 段：文件可用则链接；含 V 段的：一期整体重建（增量剔除 V 节点成本高，由 V-C4 的曲线观察派生索引占 `bytes_written` 比例后再决定是否优化） |

**读路径受影响清单（C-B 的主要工作量）**

- `Vectors`：`segments: Vec` 以 `slot / c` 索引、`open_with_dtype` 按 `0..ceil(slot_capacity/c)` 逐个开文件、`write_slot` 按 `slot / c` 取段 → 改为存在段表 `BTreeMap<u32 /*segment_start*/, VectorSegment>`，按 `slot − start` 寻址；`slot_capacity/grow_to/snapshot()` 以存在段为准。
- 同型改造：`Keys`、`TombstoneBits`（缺席段 = 全死）、`segment_payloads`、`id_tracker`/`ColdIdTracker`、`checkpoint` 的段迭代（按存在段表而非 `0..count`）、`segment_applied`/`segment_persisted` 两个 `Vec<u64>` 改按 start 键索引。
- `segments::derive_entries/read_entries/segment_dirs`：以存在段为准，不再假设连续。
- 压缩侧：`plan_slots`、`stage_generation`、`build_frozen_indexes`、`remap_quant` 按新重定位映射重写；非 V 段走链接分支。
- 搜索/扫描/容量记账：`live_count` 与 `max_points` 不变；`quota_used_bytes` 若是目录字节扫描则自动正确；需审计所有「按段下标遍历」的循环。
- 旧读端兼容：旧二进制遇稀疏段集会按 `0..count` 去开缺席段文件 → **需要格式版本步进**：`meta` 增加能力/版次标记，旧端遇未知版本拒开（走现成的 `CollectionIncomplete`/`CorruptData` 路径），新端仍能开旧版本。这是「不改格式」原则的例外，单独在 C-B 的设计评审确认。
- 发布/并发：复用 staged generation + 双重 raced 检查；因「尾段必在 V、非 V 全是冻结段」，C-B 的硬链接对象**全部不可变**，不依赖 raced 兜底。

**分期**（每期可独立合并、可回退）：

- B1 存在段表基础设施：`segments.json` 读 + 各文件类型 tolerant open + 表驱动单测（合成稀疏夹具验证，不改变写入行为）；
- B2 `plan_slots` 重定位 + 创建稀疏新代（仅持门路径，先不走 lock-free）；
- B3 lock-free 预拷贝路径（非 V 段链接）；
- B4 索引迁移（HNSW group 重建/增量、IVF/quant/tracker/payload 覆盖 V）；
- B5 格式版本步进、旧端拒开测试、降级文档。

**验收（V-C3 通过、V-C4 度量）**：`compaction_io_vs_garbage` 双档里 `bytes_written` 随垃圾增加而下降（斜率 ≈ V 的 live 占比），高垃圾列 `bytes_written < live 字节`；回收后可用字节 ≈ 回收槽区；压缩前后同代数据的 top-k 结果一致；现有 publish 前后 `fault_point` 注入的崩溃恢复用例与 C-A/C-B 新增的发布瞬间注入用例全过。

---

## 5. 验证矩阵映射（只列本方案的依赖/产出）

| 编号 | 分析文档的定义 | 本方案落点 |
| --- | --- | --- |
| V-Q1 | 现行超时语义复现（停 worker→入队→超时→放行→查可见性） | §1.8 步 1 的 `queued_ticket_timeout_never_applies`：修复后该用例翻转成「取消后放行也不可见」 |
| V-Q2 | 可取消工单的预留回滚 | §1.4 引用计数化 + §1.8 步 2；取消工单无预留残留、无 LSN 空洞（未 take 不分配 LSN） |
| V-Q3 | poison 按相位 settle 矩阵 | §1.5 矩阵 + §1.8 步 3 的三条测试（Taken/Logged/混合批） |
| V-Q4 | 错误表面决策 | §1.6 定案：复用 `Internal` + 稳定文案 + 两个计数；类型化变体记下一 minor 长期项 |
| V-Q5 | 防饿死回归（park 超时窗后放行） | §1.8 步 1：被取消工单永不出现、后续工单顺序与 LSN 连续（`next_lsn` 断言） |
| V-B1 | 基准容错（hog 负载 + `concurrent_write_bench`） | §3.5 第 1 条（行 `invalid`/`skipped` 不中断） |
| V-B2 | 重复中位数生效 | §3.3 各 bench 重复策略 + §3.5 第 2 条（双树对照 §7 历史值） |
| V-B3 | Criterion 归档约定 | §3.4 `scripts/bench-round.sh` + §3.5 第 3 条 |
| V-S1 | 快照耗时由哪段主导（fsync 次数占比） | §2.2 c 落稳屏障选档依据；`syncfs` 与 `PerFile` 两档读数 |
| V-S2 | FICLONE 在部署盘的可用性 | §2.2 a `Clone` 探测一次；验收口径含 /tmp、/data 两盘实测 |
| V-S3 | 发布后哪些代文件不可变 | §2.3 `mutability_class` 分类表；不通过（存在 Stable 写入者）则不启用 S-B；与 V-C1 合并执行 |
| V-S4 | 模糊快照的追赶正确性 | §2.5 步 3：故障点注入 + 并发写 + verify/restore；`snapshot_stable_dirty_total == 0` |
| V-S5 | 选项 A 的收益 | §2.5 步 2：Tier A/B 双档重复中位数；门槛是窗口比 ≤ 10× |
| V-C1 | 段文件发布后可变性（与 V-S3 合并审计） | §4.2 C-A 链接前置检查；同一份清单供 §2.3 与 §4.2 使用 |
| V-C2 | 槽位 base 稳定面（前缀覆盖率） | §4.2 准入：< 20% 不实现 C-A，直接进 C-B |
| V-C3 | 链接文件发布安全（发布瞬间故障注入） | §4.2 的 raced 校验前提；§4.3 验收里的发布瞬间注入用例 |
| V-C4 | 复用后曲线（`compaction_io_vs_garbage` 双档） | §4.2（若做 C-A）与 §4.3（C-B）的验收数据；也是派生索引占比的观察来源 |

## 6. 文档与约束同步清单

- `src/storage/queue.rs`（工单状态机与 D/U 二类文案常量的注释）、`store_write.rs::apply_txn` 文档、`docs/binding-matrix.md` 错误语义两行 + 指标清单两项；
- `AGENTS.md`：命令节加 `scripts/bench-round.sh` 用法；不变量清单加「队列超时只能取消未入日志工单」「快照清单字段/文件集不变」「存在段集合可稀疏（C-B 后）」；
- `benches/report.rs` 头部注释约定列判定规则、load 阈值、`SIMVEC_BENCH_REPEATS`/`SIMVEC_BENCH_IGNORE_LOAD`/`SIMVEC_BENCH_DETERMINISM` 三个环境变量；
- `docs/analysis/preexisting-issues.md` 不改（分析留档）；实施后在各 plan/benchmark-verification 文档追加实测行，不改写本文的决策结论。

---

## 7. 实施记录（本轮落地范围与测试）

按本文波次落地，完成情况与门控结论如下（未落地项保留在此，不做静默跳过）：

| 波次 | 状态 | 落点 | 测试 |
| --- | --- | --- | --- |
| W1 QUEUE-TIMEOUT | 完成 | `src/storage/queue.rs`（`Completion{phase,cancelled}`、`wait_queued`、`try_cancel`、`CancelOutcome`、`poison_with` 分相结算与计数回调、`take_batch` 锁内置 Taken、`COMMIT_CANCELLED`/`before logging`/`outcome uncertain` 文案、`#[cfg(test)]` `hold_taken`/`panic_after_logged`/`stall_timeout_override` 等钩子）、`store_write.rs`（D/U 契约文档、取消回滚、`reserved` 引用计数与 `release_reserved_ids`）、`inner.rs`、`metrics/{recorder,snapshot,openmetrics}.rs`（`commit_cancelled`、`commit_outcome_uncertain` 及 `*_total`） | `src/storage/queue_tests.rs` 新增 7 条：`queued_ticket_timeout_never_applies`、`cancel_wakes_quiesce`、`taken_ticket_ignores_deadline`、`poison_taken_panic_is_definite`、`poison_logged_is_uncertain_and_replays`、`poison_mixed_batch_classification`、`cancel_releases_reservation_for_later_ticket`、`reservation_counts_are_shared_between_tickets`；`storage::queue::` 20 条连跑 30 轮无失败 |
| W0 BENCH-FRAGILITY | 完成 | `benches/report.rs`（`Status`/`load_avg`/`load_guard`/`repeat`+`catch_unwind`/`median`/`run_case`/`report_reps`/`summary`）；5 个报告式 bench 改为 `run -> Result<Row,String>` + 重复中位数 + 确定型列一致性（`concurrent_write_bench`、`snapshot_window_bench`（同 store 3 个 dest）、`compaction_io_vs_garbage`（每次重建夹具，`bytes_written` 确定型）、`wal_replay_bench`（同目录重开）、`alloc_stats_bench`（阶段失败后续 skipped，`SIMVEC_BENCH_DETERMINISM=1` 双跑比对））；`scripts/bench-round.sh`（`pre/`、`post/`、`meta.txt`、`log.txt`，空 `target/criterion` 可跑，退出码透传） | `tests/bench_report_harness.rs` 7 条（panic/Err 转 skipped、确定型列 mismatch、load 守卫、median、summary）；`QUICK=1` dev profile 实跑 `compaction_io_vs_garbage` 输出新表格与 `cases=3 ok=3 skipped=0 invalid=0`；`bench-round.sh` 空树与失败退出码实测 |
| W2 SNAPSHOT-WINDOW S-A | 完成 | `src/storage/snapshot.rs`（`CopyPlan`/`CopyTask`/`CopySession`、单 open 单遍 `stream_copy`、`Clone` 探测一次并按 errno 置位（`CopySession` 跨子计划共享）、增量 `Link` 用 `HashMap` 基索引且先哈希后链接、`std::thread::scope` 并行 + 原子下标 + 首错停止、`files` 按 `path` 排序、落稳屏障 `Syncfs`（Linux 且计划文件数 ≥ `SYNCFS_MIN_FILES`=16）/`PerFile`（并行 `fdatasync` + 目录自底向上 fsync）、`SIMVEC_SNAPSHOT_SYNC=perfile\|syncfs` 覆盖）；`src/storage.rs::snapshot_capture_inner` 改为先用 `plan_file` 拷 `generation.bin` → `on_copy` 探针 → 并行 `execute_copy_in`，去掉 `generation::sync_tree` 调用（保留给 create/publish/restore） | 现有 23 条 snapshot 测试全过；新增 3 条集成用例（`test_snapshot_manifest_is_sorted_and_matches_incremental_rows`、`test_clone_probe_is_attempted_at_most_once`、`test_snapshot_stays_consistent_when_files_are_replaced_during_probe`）与 `snapshot::sync_tests` 3 条（两种屏障清单逐项相等、多文件计划克隆探测 ≤1 次、增量复用/重写） |
| W2 S-B（模糊快照） | 完成（Auto 准入默认启用） | `src/storage/snapshot/fuzzy.rs`：V-S3/V-C1 共享的 `mutability_class` 显式分类表（未知路径一律按 Volatile）+ `Layout`/`admit_fuzzy`/`SealToken`（dev/ino/len/mtime_ns/ctime_ns）+ 门外稳定集拷贝 `copy_stable`（单 open、前后 fstat 校验、dirty 删部分目标文件）；`src/storage.rs`：Gate#1（compact_mutex + quiesce，钉 generation.lsn 与 WAL valid_end，拷 `generation.bin` → 探针 → Volatile 集）→ 门外拷 Stable 集 → Gate#2（重走目录树：新路径门内拷、消失条目删清单与目标、重取 valid_end 重拷 WAL 前缀与全部 Volatile、门口重拷 dirty Stable 并记 `snapshot_stable_dirty_total`），`CATCHUP_ROUNDS = 2` 与同 dest 退回 S-A；准入 `Volatile ≤ max(8 MiB, 25% total)`；环境变量 `SIMVEC_SNAPSHOT_MODE=full/fuzzy` 可覆盖；`MetricsSnapshot`/recorder/OpenMetrics 新增 `snapshot_stable_dirty_total` | `mutability_table_covers_every_fixture_path`、`layout_and_admission_boundaries`、`fuzzy_snapshot_equals_gated_bytes`（强制 S-A/S-B 清单逐项相等 + verify/restore）、`fuzzy_snapshot_manifest_paths_are_classified`（真实夹具每个 rel 均有显式分类）、`fuzzy_snapshot_with_concurrent_writers`（写线程并发 50 轮 verify + 定期 restore）、`fuzzy_falls_back_when_payload_large`、`fuzzy_snapshot_recopies_dirty_stable_entry_under_gate`（dirty 计数 = 1 且 Gate#2 抓到改写后字节）、`fuzzy_snapshot_equals_gated_bytes` 中 `snapshot_stable_dirty_total == 0`；现有 snapshot 测试在 Auto 走 S-B 下全部通过 |
| W3 COMPACT-REWRITE C-A | 完成（按干净前缀条件自动生效） | `src/storage/compaction.rs::stage_generation` 识别「前导完整且槽位 identity（无 tombstone、dead_before=0）」的干净前缀段，`hard_link` 旧代 `vectors.bin`/`vector_dtype.bin`/`keys.bin` 并跳过重写；`src/storage/segment_payloads.rs::compact_to` 对该前缀整体递归 `hard_link_tree` 复用 `payloads_store/` 并在新代打开校验；`tombstones.bin`/`id_tracker.bin`/派生索引/`meta.bin`/`segments.json` 照旧重写。现有 `compaction_io_vs_garbage` 夹具头部有垃圾（干净前缀为 0），曲线按 §4.2 预期不变 | `test_compaction_reuses_clean_prefix_files`（段 0/4 的 vectors/keys/payload_store inode 不变，id_tracker 重写，段 8 重写，count 与 payload 值压缩前后/重启后一致） |
| W3 COMPACT-REWRITE C-B | 完成（稀疏段布局增量压缩） | 详细设计见 `docs/plan/compaction-sparse-layout.md`（D1–D9 决策、布局不变式、逐文件落点、与 §4.3 草案的差异：稠密 `Option` 段表 + 空洞标死、行铺到最高 `m` 个受害者起点以消除冻结段 padding 死槽、`segments/` 目录清单即存在段表、`format_version` 1→2）。落点：`segments.rs`（`segment_starts`/`derive_entries(starts)`）、`vectors.rs`/`keys.rs`/`tombstones.rs`/`segment_payloads.rs`（容错打开 + 空位语义 + `compact_to` 稀疏重建）、`segments/id_tracker.rs`（free 条目挂 `retired_start`）、`store_open.rs`/`checkpoint.rs`/`storage.rs`（按现存段 flush、空洞 `persisted=u64::MAX`）、`meta.rs`（`FORMAT_VERSION=2`、读窗口 `1..=2`）、`compaction.rs`/`compaction/rewrite.rs`（稀疏 `CompactionPlan`、受害者 + 尾段重写、干净冻结段整树硬链接、HNSW/IVF staging 只取可读槽） | `test_sparse_compaction_keeps_clean_middle_segments`、`test_sparse_layout_accepts_writes_and_recompaction`、`test_meta_format_version_window_and_reopen_v1`（`src/storage/tests/directory.rs`）；`tests/sparse_compaction_test.rs`（HNSW/IVF 稀疏压缩 + 重开 + 暴力真值对比）；`segments::tests` 稀疏起点 `derive_entries`；全量 `cargo test -p simvec --no-fail-fast` 通过。V-C4 full 档实测（dev profile，repeats=1）：garbage 800/2400/4000 → bytes_written 1.19 MB / 0.76 MB / 0.45 MB（write/live 0.37 / 0.24 / 0.14），高垃圾列 < live 字节 |
| 文档同步 | 完成 | `docs/binding-matrix.md`（事务节：D/U 两类契约、稳定文案、不新增错误码；指标节：两计数与 OpenMetrics 名）、`AGENTS.md`（`scripts/bench-round.sh` 用法与环境变量、队列/快照不变量） | — |
