# C-B 稀疏段布局增量压缩详细设计

对应 `docs/plan/preexisting-issues-design.md` §4.3（W3 COMPACT-REWRITE 的 C-B 项，实施记录中登记为「未实现，另立详细设计评审」）。
本文给出评审所需的设计决策、与 §4.3 草案的差异、各子系统落点与验证口径，并记录本轮已落地的实现。

C-A（干净**前缀**段硬链接）已在前三个提交落地。C-B 把「只有前缀能复用」推广为「**任意干净冻结段**都不重写」：
段集合不再是 `0..ceil(slot_capacity / c)` 的稠密前缀，而是 `c` 对齐起点的任意子集（稀疏布局），压缩只重写含垃圾的受害者段（V）与尾段。

---

## 1. 与 §4.3 草案的差异（本轮的设计决策）

| 编号 | 草案（§4.3） | 本轮定案 | 理由 |
| --- | --- | --- | --- |
| D1 | 每类文件各自维护 `BTreeMap<u32, Segment>`，`Vectors::snapshot()` 改成段表视图 | **保持 `slot / c` 的稠密一维表，缺席段用「空位」（`Option::None`）表示**；`snapshot()` 仍是 `Vec<Arc<Mmap>>`，缺席段位置放一个共享的 1 字节只读匿名映射 | 读路径（`MmapVectorAccess`、`IndexBuildParams.vectors`、`quant`/`exact` 扫描、`snapshot::prefetch`）与「按 `slot / c` 取段」的算术全部不需要改签名与语义；1 字节短于任何行步长，`read_slot_*` 的边界检查自然返回 `None`，与「槽位越界」同一条路径 |
| D2 | 「缺席段 = 全死」由各消费者自己判断 | **缺席段与空洞槽位在 tombstone 位图里直接标死**（`TombstoneBits::from_dead`），并计入 `meta.tombstone_count` | 所有 `!tombstones.bit(slot)` 的扫描/索引/配额循环（exact、quantized、HNSW/IVF 重建的 `local` 列表、payload 声明、`scroll` 过滤、reclaim 扫描）零改动即跳过空洞；实现「现存段表驱动」的改动面收敛到打开/生长/flush/压缩五处 |
| D3 | 「旧槽按 `(seg, local)` 拉平后放在 `v_{j/c}`」（从最小受害者起点升序铺） | **铺到最高的 `m = ceil(L / c)` 个受害者起点**（`V[k-m + j/c]`） | 升序铺会让「最后一个被部分填充的受害者段」落在**非最高**起点上，从而在冻结段之间留下永久半空段：它的填充区是死槽，垃圾率永远过阈值，后台压缩会反复触发同构重写（实测会形成活锁）。改铺最高 `m` 个受害者起点后，**唯一被部分填充的段就是最高起点段 = 新尾段**，非尾段要么全满要么缺席，压缩后没有任何现存段带 padding 死槽，`needs_compaction` 归零 |
| D4 | `next_slot = max(最后一个非空段 end, 非 V 最高段 end)` | **最高起点段是存活受害者段（有行）时**：`next_slot = H + 该段行数`、`slot_capacity = H + c`（经典尾段，`[next_slot, H+c)` 未分配）；**没有任何受害者行时**：`next_slot = 最高现存段 end`、`slot_capacity` 同值；**一行不剩时**：保留一个起点 0 的空段（`next_slot = 0`、`slot_capacity = c`） | 不变式：`next_slot > 最高现存起点`（循环 `0..next_slot` 一定能覆盖全部行）、`slot_capacity = 最高现存起点 + c`（`slot / c` 表长自洽）、`live + tombstone == next_slot`（D2 保证）。空代保留起点 0 的空段，写路径的 `grow()` 永远只需在表尾追加，不会出现「表尾是空位」的生长歧义 |
| D5 | 存在段表以 `segments.json` 条目为准 | **`segments/` 目录清单就是存在段表**（`segments::segment_starts`）；`segments.json` 条目只记账「现存段」 | 目录清单在崩溃/重放/打开三条路径上都是唯一权威（`generation.bin` 切换决定哪一代可见），不需要再维护一份可能与目录树不一致的清单；`segments.json` 的条目因此不对应空洞（空洞没有目录），`derive_entries` 只对现存起点出条目，空洞的地址空间不稀释任何真实段的垃圾率 |
| D6 | 格式版本步进待评审 | **`FORMAT_VERSION: 1 → 2`，`validate` 接受 `1..=2`** | 旧二进制按 `0..ceil(slot_capacity/c)` 逐个开段目录，遇稀疏代会把缺席段读成损坏；`format_version != 1` 走既有 `CorruptData("unsupported format version 2")` 拒开路径。新二进制仍能开 v1（v1 即「无空洞的稠密特例」），打开不改写版本，下一次压缩/检查点发布 v2 |
| D7 | 尾部必须属于 V（因为尾段可变不能链接） | **V = {有死槽的现存段} ∪ {尾段}**；非 V 段都是「全活且冻结」的干净段，整体硬链接（**不含**尾段） | 链接对象全部不可变，不依赖 raced 兜底；有垃圾就必被重写，`compact()` 语义仍是「一次回收全部死行」（回收后所有现存段 `tombstone_count == 0`；`meta.tombstone_count` 此时只剩空洞地址空间） |
| D8 | 索引迁移 B4 单列 | **HNSW/IVF/quant/tracker/payload 的构建循环加「仅现存槽」过滤**；`index_lifecycle` 的加载/重建路径不改 | 存量重建/加载路径本来就以 tombstone 过滤候选（D2 让空洞自动落在过滤内）；只有 staging 侧显式构造 `local = 0..len` 的两处需要按「向量可读」过滤，否则空帧会产出 0 节点图并让 `needs_rebuild` 永久置位 |
| D9 | —— | **不新增公共 API、不新增配置项、不改 WAL/快照格式** | 压缩入口仍是 `CollectionStore::compact()`；快照/恢复按文件集拷贝，稀疏代只是少几个 `segments/<start>/` 目录，`verify_snapshot`/`restore_snapshot` 不变 |

## 2. 布局不变式

设 `c = meta.segment_slots`，现存段起点集合 `S`（升序，`c` 的倍数），`H = max S`：

1. `slot_capacity == H + c`；`0 < next_slot <= slot_capacity`（空代为 `next_slot == 0`、`slot_capacity == c`、`S == {0}`）。
2. `next_slot > H`：`[0, next_slot)` 覆盖全部行；`[next_slot, slot_capacity)` 是尾段未分配地址空间。
3. `[0, next_slot)` 内每个槽位 **要么活要么死**（死 = tombstone 位为 1）。`live_count + tombstone_count == next_slot`。
4. 缺席起点（`start < H` 且 `start ∉ S`）覆盖的槽位全部为死；它们没有目录、没有文件、不出现在 `segments.json` 条目里。
5. 非尾段（`start < H`）在压缩后要么全活（`dead == 0`），要么是干净冻结段；不存在「填充死槽」。
6. 尾段是 `[H, H + c)`，可追加区间为 `[next_slot, H + c)`。

## 3. 压缩计划（`compaction/rewrite.rs::build_plan`）

输入：`meta`、`tombstones`、`inner`（目录快照）、`starts`（存在段起点）。

1. 对每个 `start ∈ S` 统计 `[start, min(start+c, next_slot))` 内的 `live/dead`。
2. `V = { start : dead > 0 } ∪ { H }`；`non_victims = S \ V`（全活冻结段 → 链接）。
3. `L = Σ_{v∈V} live(v)`，`m = ceil(L / c)`，`used = V[k-m..k]`（最高的 `m` 个受害者起点）。
4. `new_starts = sorted(non_victims ∪ used)`；空集时退回 `{0}`（空代）。
5. `new_next_slot` / `new_capacity` 按 D4 计算（`used` 非空且 `H ∈ used` → 尾段规则）。
6. 行重定位：非 V 段 **identity**（`map[slot] = slot`）；V 段活行按 `(段, local)` 升序编号 `j`，`new_slot = used[j / c] + (j % c)`；死槽 `map = u32::MAX`。
7. 新 tombstone 表 = `from_dead(new_capacity, new_next_slot, |slot| 有行落在该槽)`：空洞与（不可能的）padding 全部为死。
8. `reused_starts = non_victims`（硬链接对象，永不含旧尾段）。

## 4. 发布（`stage_generation` / `commit_generation`）

- 暂存目录对每个 `start ∈ new_starts` 建目录；`reused_starts` 硬链接旧代的 `vectors.bin` / `vector_dtype.bin` / `keys.bin` / `payloads_store/`（链接失败则回退重写，仍正确）；其余段按重定位后的行重写。
- `quant.bin` 按 `map` 重排（空洞写零码），`payload_indexes`/`filter_bitmap` 用重定位后的 `live_slots` 重建；`id_tracker` 按新槽位重写（被删 id 的 free 条目挂到 `new_starts[0]`，不会为空洞建目录）。
- 发布仍在既有「暂存 → 校验 raced → 双锁提交」流程内，`old_files` 与旧代在读者排空后由后台线程回收；新增的每一个链接对象都是不可变冻结段，因此不存在「链接了可变文件被后续写穿」的路径。
- 提交后内存侧：`segment_applied/persisted` 按 `start / c` 重建为生成水位，**空洞下标置 `persisted = u64::MAX`**（`min_persisted` 的 ACK 前沿永远忽略空洞，避免 ACK 被空洞钉死、WAL 无法截断）；热表只装 `[immutable_end, next_slot)` 的行，其余从新 tracker 重建冷视图。

## 5. 各子系统落点

| 文件 | 改动 |
| --- | --- |
| `segments.rs` | 新增 `segment_starts`（目录清单 = 存在段表）；`derive_entries` 增 `starts` 参数，只对现存起点出条目 |
| `vectors.rs` | `segments: Vec<Option<Arc<VectorSegment>>>`；`open_with_dtype` 容错打开（缺席即 `None`，不建目录）；`grow` 只在表尾追加；`write_slot`/`sync_segment` 对空位分别报错/空操作；`snapshot` 用共享空映射填位；新增 `starts()` |
| `keys.rs` | `Vec<Option<KeySegment>>`；`open` 按 `keys.bin` 是否存在容错；`KeysView` 为 `Vec<Option<Arc<DirView>>>` |
| `tombstones.rs` | `save_segments` 只写现存起点；`load_segments` 由目录清单驱动，缺席段整段填死；新增 `from_dead` |
| `segment_payloads.rs` | `Vec<Option<Arc<PayloadStore>>>`；`open_with_repair` 容错；`compact_to` 按 `new_starts`/`reused_starts`/`live_slots` 重建（复用段整树硬链接，其余段重建） |
| `segments/id_tracker.rs` | `write_trackers_from_points` 增 `retired_start`，被删 id 的 free 条目不再把起点 0 物化成目录 |
| `store_open.rs` | 重放时按起点映射 `persisted` 水位；空洞标 `persisted = u64::MAX`；`tombstones_stale` 只重写现存段 |
| `store_maintenance/checkpoint.rs` | `flush_data_files` 的并行任务列表改为 `vectors.starts()`（不再 `0..count`）；`derive_entries` 传存在段表 |
| `storage.rs` | `segment_entries` 传存在段表；`format_version` 读取窗口 |
| `meta.rs` | `FORMAT_VERSION = 2` + `MIN_READ_FORMAT_VERSION = 1` |
| `compaction.rs` / `compaction/rewrite.rs` | `CompactionPlan` 扩为稀疏计划（`new_starts`/`reused_starts`/`map`/`live_slots`/`new_tombstones`）；`build_plan`、`stage_generation`、`commit_generation` 按上述不变式重写；`stage_hnsw_segments`/`stage_ivf_segments` 的 `local` 只取向量可读的槽 |

**明确不改的路径**（审计结论）：`store_read.rs` 的 `filter_match_ids`/`scroll`/`scroll_by_filter`、`search/exact.rs`、`search/quantized.rs`、`index_lifecycle/hnsw.rs`/`ivf.rs`、`store_payload.rs` 的声明循环、`quota.rs` 的 `first_free_in` ——
它们全部以 `tombstones.bit(slot)` 为第一道过滤，空洞已标死（D2），因此无需新增「段是否存在」分支；`first_free_in` 的扫描区间是 `[tail_base(next_slot), next_slot)`，只覆盖尾段已分配区，不可能把地址分配到空洞里。

**已知边界**：`quota_used_bytes()` 仍按 `slot_capacity × stride` 估算（地址空间上界），稀疏代的实际磁盘占用小于该估算 —— 对准入是保守方向；如需精确值可后续改为按现存段累计。偏差范围不止 `slot_capacity × stride`（按 `next_slot` 的指针表/载荷页/HNSW 图节点同样被空洞抬高）以及改进设计见 `docs/plan/sparse-quota-estimate.md`。

## 6. 测试与验收

本轮实测（`SIMVEC_BENCH_REPEATS=1 SIMVEC_BENCH_IGNORE_LOAD=1 cargo bench --bench compaction_io_vs_garbage --profile dev`，full 档 `live=8000, dim=64, segment_slots=1024`，垃圾集中在头部段）：

| garbage | live_bytes | bytes_written | write/live | compact_ms |
| --- | --- | --- | --- | --- |
| 800 | 3,217,003 | 1,189,749 | 0.37 | 16,785 |
| 2400 | 3,216,778 | 760,534 | 0.24 | 11,951 |
| 4000 | 3,216,552 | 454,532 | 0.14 | 7,166 |

`bytes_written` 随垃圾列单调下降、高垃圾列 `bytes_written`（0.45 MB）远小于 `live_bytes`（3.2 MB）；剩余写入量 ≈ 受害者段（含必重写的尾段）的整段字节。
（`QUICK=1` 档 `live=2000` 只有 2 个段，垃圾 < 尾段行数时两段都属于 V，三条曲线都在 0.44–0.88，不能与 full 档对比 —— 夹具规模效应，非回归。）

新增/调整：

- `storage::tests::directory::test_sparse_compaction_keeps_clean_middle_segments`：三段夹具（`c=4`，12 行，只删第 0 段），压缩后断言：段 0 缺席（无目录）、段 4 的 `vectors.bin/keys.bin/payloads_store` inode 不变、`segments.json` 条目只含现存起点、`live_count + tombstone_count == next_slot`、重启后 `count/get/payload` 一致、再调用 `compact()` 不再产生垃圾。
- `test_sparse_compaction_accepts_new_writes_and_reopen`：稀疏代上继续 upsert/delete/reopen 再压缩，校验行归属与 payload。
- `test_sparse_generation_rejects_v1_reader_and_opens_v1`：`Meta::validate` 对 `format_version = 3` 报 `unsupported format version 3`，`= 1` 通过。
- `tests/sparse_compaction_test.rs`：`sparse_compaction_with_hnsw_index` / `sparse_compaction_with_ivf_index` 用 `segment_slots=8` 的 48 点夹具制造 4 个空洞起点，断言压缩后只剩 2 个段目录、`live+tombstone==next_slot`、三个查询的 top-5 与暴力真值一致（压缩后、重开后各一次）、被删行永不出现、第二次压缩 + 稀疏代上新增/删除 + 再重开一致。
- 既有 `test_compaction_reuses_clean_prefix_files` 保留（C-B 是 C-A 的超集），并把「旧代 `id_tracker` inode」改为压缩前采集以消除旧代目录被后台回收的竞态。
- 既有快照测试 `test_clone_probe_is_attempted_at_most_once` 的 `FICLONE` 探测计数原为进程级全局 `AtomicUsize`，被并行运行的其他快照测试污染而在全量 `cargo test --lib` 下随机失败；改为 `CopySession` 就地计数、会话 drop 时累加到调用线程的 thread-local 槽（仅 `cfg(test)`），断言口径不变。
- `segments.rs` 单测补齐 `derive_entries` 的稀疏起点（空洞起点不出条目、条目 `live+dead == end-start`）。

验收映射（§4.3）：V-C3 由「非 V 全是冻结段 → 链接对象不可变 + 既有 raced 双检」保证；V-C4 由 `compaction_io_vs_garbage` 的 `bytes_written` 列观察（夹具的垃圾集中在头部段，C-B 后高垃圾列只重写受害者段 + 尾段，`bytes_written` 随垃圾增大而下降）；压缩前后 top-k 一致由既有 `test_compact_rebuilds_and_search_stays_correct` 与新增用例覆盖。

## 7. 实施状态

全量验证：`cargo test -p simvec --no-fail-fast` 通过（lib 619 条 + 全部集成测试二进制；含新增 `storage::tests::directory` 3 条与 `tests/sparse_compaction_test.rs` 2 条）。

| 项 | 状态 |
| --- | --- |
| B1 存在段表基础设施（容错打开 + `segment_starts` + 记账号） | 完成 |
| B2 稀疏重定位计划 + 稀疏新代 staging（含硬链接复用） | 完成 |
| B3 lock-free 预拷贝路径（非 V 段链接） | 完成：直接复用既有「暂存 → raced 校验 → 提交」路径，链接对象全为冻结段 |
| B4 索引/quant/tracker/payload 迁移 | 完成 |
| B5 格式版本步进 + 旧端拒开 | 完成（`FORMAT_VERSION = 2`，`MIN_READ_FORMAT_VERSION = 1`） |
