# 稀疏代 `quota_used_bytes()` 估算改进分析

C-B（段级稀疏布局增量压缩）落地后，`docs/plan/compaction-sparse-layout.md` 记录了一条已知边界：「`quota_used_bytes()` 仍按 `slot_capacity × stride` 估算（地址空间上界），稀疏代的实际磁盘占用小于该估算 —— 对准入是保守方向」。

本文复核该边界：确认偏差不止 `slot_capacity × stride` 一项，而是 C-B 后三个槽位基准（地址上界 / 地址水位 / 现存段）分道扬镳后，**所有按槽位计费的估算项都换错了基数**；并给出改进方案与决策点。§1–§5 为分析与设计（决策 D1–D5 已按推荐方案落地，D6 维持不做），§6 记录实施结果。

## 1. 现状口径与根因

稀疏布局不变式（`docs/plan/compaction-sparse-layout.md` D1–D4）：

- 存在段集合 `S`（`c` 对齐起点的任意子集），`|S| = vectors.starts().len()`，物理槽位数 `P = |S| × c`；
- `slot_capacity = H + c`（`H` 为最高现存起点），是**地址空间上界**，含 `[0, H)` 内缺席段（空洞）占的地址；
- `next_slot = H + rows_last`（空代为 0），是**地址水位**，含空洞与尾段已分配死槽；
- `live_count` 才是真实行数。

C-B 之前压缩把整代压成稠密：`slot_capacity = P = next_slot = live_count`（至多差尾段向上取整），三个基准等价，`estimate_locked` 用哪个都不影响数值。C-B 之后三者分离，而 `src/storage/store_maintenance/quota.rs::estimate_locked` 仍沿用了旧基数：

| 估算项 | 现行公式 | 稀疏代的真实物理基数 | 稀疏代为何偏大 |
| --- | --- | --- | --- |
| 向量区 | `slot_capacity × stride` | 每现存段一个定宽 `vectors.bin`（`c × stride`）→ `P × stride` | 空洞段没有文件，但仍按地址上界计费 |
| 键目录 `keys.bin` | `slot_capacity × 8` | 每现存段一个 `keys.bin`（`c × KEY_REC_SIZE` + 头）→ `P × 8` | 同上 |
| 墓碑位图 `tombstones.bin` | `slot_capacity / 8` | 每现存段一个 `c` 位位图（+20 B 头）→ `P / 8` | 同上 |
| 载荷指针表 | `next_slot × 12` | 每现存段一个 tracker，覆盖该段 `c` 槽 → 按现存段已分配槽位 | `next_slot` 是地址水位，含空洞 |
| 载荷页 | `ceil(next_slot / blocks_per_page) × page_size` | 每现存段一个 `payloads_store/`（每段至少一页） | `next_slot` 含空洞；且此口径对多段集合本就偏小（见 §5.3） |
| HNSW 图节点 | `next_slot × per_node` | 每个现存段一张图，节点表覆盖段内已分配槽位（`segment_hnsw.rs`：node id 段内局部，`covers_all`） | `next_slot` 含空洞 |
| 量化码 `quant.bin` | `slot_capacity × quant_stride` | **实测仍是**地址上界稠密单文件（`quant.rs` 按 `slot_capacity × bytes_per_vector` 映射） | 基数与文件一致，不算错 → 保持不变 |
| filter bitmap / payload index / WAL / 码本 | 实际分配字节 | 真实内存/日志 | 不变 |

结论：要修的不是单行 `slot_capacity × stride`，而是「按槽位计费项」的基数选择；`next_slot` 基的三项（指针表、载荷页、HNSW 图）同样被空洞抬高，文档原句只提到了 `slot_capacity`。

### 实测（稀疏 fixture，代码不变，仅探查）

沿用 `tests/sparse_compaction_test.rs` 夹具：48 行、`segment_slots=8`、HNSW `m=4`、`dim=8`（f32 → `stride=32`、`per_node=100`）。删掉 1..=32 后压缩：`live=16`、`next_slot=48`、`slot_capacity=48`、`tombstone_count=32`，实际只剩两个段目录 `{32, 40}`（`P = 2×8 = 16`），每个段 `vectors.bin` 逻辑长度 256 B（= 8×32）。

| 项 | 现行口径 | 值（B） | 现存段口径 | 值（B） |
| --- | --- | --- | --- | --- |
| 向量区 | 48×32 | 1,536 | 16×32 | 512 |
| 载荷指针表 | 48×12 | 576 | 16×12 | 192 |
| 载荷页 | `ceil(48/32768)=1` 页 | 4,194,304 | `ceil(16/32768)=1` 页 | 4,194,304 |
| 键目录 | 48×8 | 384 | 16×8 | 128 |
| 墓碑位图 | 48/8 | 6 | 16/8 | 2 |
| HNSW 图 | 48×100 | 4,800 | 16×100 | 1,600 |
| 辅助项（实测残差） | 实际 | 136 | 实际 | 136 |
| **合计** | | **4,201,742** | | **4,196,874** |

该夹具下总降幅 4,868 B（约 0.12%），因为单个 4 MiB 载荷页把总量压扁了；但地址口径的五项（不含载荷页/量化）从 7,302 B 降到 2,434 B。同时验证：加标量量化后 `quota_used_bytes` 多出 48×8=384 B，而 `quant.bin` 逻辑长度实测就是 384 B（= 48×8），说明量化项确实必须留在地址上界基数。

### 规模放大示例（非实测，用于看量级）

`c=1024, dim=128(f32, stride=512), m=16(per_node=196)`，地址上界 64 段（cap=65,536），现存 `|S|=24`（最高段起点 64,512，尾段已分配 512 行 → `next_slot=65,024`，`P=24,576`，`allocated_existing = P − (cap − next_slot) = 24,064`），标量量化 128 B/vec：

| 项 | 现行（B） | 改进后（B） |
| --- | --- | --- |
| 向量区 | 33,554,432 | 12,582,912 |
| 键目录 | 524,288 | 196,608 |
| 墓碑位图 | 8,192 | 3,072 |
| 载荷指针表 | 780,288 | 288,768 |
| HNSW 图 | 12,744,704 | 4,716,544 |
| 量化（保持地址上界） | 8,388,608 | 8,388,608 |
| 载荷页（粗口径，保持同一规则） | 8,388,608 | 4,194,304 |
| **地址口径五项小计** | **47,611,904** | **17,787,904（−62.6%）** |

## 2. 影响面：为什么是功能问题而不只是展示数字

`estimate_locked` 是 dense 路径所有配额/预算判断的共同底座（`quota.rs`）：

1. **报告口径**：`CollectionInfo.quota_used_bytes`、`MaintenanceStatus.quota_used_bytes`、`quota_soft_exceeded` 以及 `Yellow` 健康状态（`engine/core.rs`、`engine/maintenance.rs`、`engine.rs`）——稀疏压缩回收了空间但报告值不回落。
2. **软配额退化不可恢复**：`quota_soft_exceeded()` 门控自动 `Build`（`engine/maintenance/scheduler.rs:43`，计 `quota_soft_degraded`）与打开时页缓存预热。`docs/plan/memory-limits-hardening.md` H9 的设计前提是「自动 `Compact` 保留，因为回收死槽正是集合退出软超限的主要手段」；稀疏代下压缩后空洞仍在地址空间里，估算不降 → 永远留在软超限，自动构建永久跳过，`Yellow` 不恢复。
3. **硬配额误拒**：`check_byte_quota_locked` 以膨胀后的基数做投影，`max_bytes` 会提前以 `InsufficientSpace` 拒绝写入；`ensure_capacity` 增长判定同理。
4. **引擎总预算不回收**：`MemoryAccount::try_reserve_write` 把 `estimate_locked` 作为 current/projected，`reconcile_if_current` 在 checkpoint/compaction 后重算的还是同一个虚高值 → `memory_budget_bytes` 下压缩回收的预算永远释放不出来，写入/构建继续被拒。
5. **构建与采样预算**：`begin_build` 的 `used` 与 compaction `stage_generation` 的 `sample_budget_bytes(&storage, quota_used_bytes(), account)` 都吃这个值 → 剩余预算被低估，派生索引/量化构建跳过或采样变小。

方向虽是「保守」（不会超发），但保守量是**不可回收的预留**：准入契约里「压缩是让估算回落的手段」在稀疏代上失效，配额和预算会在低于阈值的真实占用下持续拒写/降级。

## 3. 设计空间

| 方案 | 做法 | 优点 | 缺点 | 结论 |
| --- | --- | --- | --- | --- |
| **A. 按现存段基数重算（推荐）** | 文件级项基数换 `P = |S|×c`，已分配槽位级项换 `allocated_existing = P − (slot_capacity − next_slot)`；`|S|` 从 `Vectors` 读 | 改动集中在 `estimate_locked` + 一个访问器；**稠密代逐位不变**（`P == slot_capacity` 且 `allocated_existing == next_slot`），既有配额测试零回归；不改格式/投影/账本 | 仍不是真实磁盘字节（keys 目录日志、载荷页按段整页等既有粗糙项保留） | 采用 |
| B. 扫描 generation 目录实际文件长度 | `quota_used_bytes` 遍历目录求和 | 最贴近逻辑文件字节 | 每个准入路径都要文件系统遍历或引入缓存+失效点；`quota_used_bytes` 定位是准入估算（还含 filter bitmap、payload index、WAL 等非文件项）；量化/载荷页的预分配长度与稀疏文件实际占盘又不同 | 不做准入口径；可选做独立只读展示指标（见 §5.4） |
| C. 在 `Meta` 里持久化 `existing_segments` / `physical_bytes` | 压缩/检查点写入 meta 字段 | 读值 O(1) | 与目录清单冗余、需一致性校验、`format_version` 刚升到 2 又要再动；崩溃窗口下多一份必须同步的事实 | 不做；内存推导即可（见 D3） |
| D. 按 `live_count` 估算 | 全部项用 `live` | 最小 | 低估：段文件按 `c` 整宽分配，段内死槽不能给别段用，稀疏代 `live` 可低至 `P` 的 1/c | 不做准入主口径 |

## 4. 推荐方案（A）细则

### 4.1 两个基数

```
P   = existing_segments × c                      // 现存段整宽：vectors.bin / keys.bin / tombstones.bin 文件口径
A   = P.saturating_sub(slot_capacity - next_slot) // 现存段内已分配槽位：指针表 / 载荷页 / HNSW 节点表口径
```

- 只要空洞都在 `next_slot` 以下、而 `[next_slot, slot_capacity)` 内每个地址都属于现存段（可能包括无配额翻倍增长时在表尾物化的空段），`A` 就精确等于「现存段内已分配槽位数」。压缩产出的稀疏代满足 `next_slot > H`，增长只在表尾追加 `Some`，因此该条件在 `create`/`compaction`/`grow` 的所有状态上都成立；注意 `slot_capacity − next_slot` 可以大于 `c`（翻倍增长后尾部可能有多个空段），不能当成「尾段余量」来理解。空代（`|S|=1, next_slot=0, cap=c`）得 `A = 0`。
- 稠密代（v1 或 v2 无空洞）：`P == slot_capacity`、`A == next_slot` → `estimate_locked` 输出逐位不变，`tests/memory_limits_test.rs` 等既有断言无需改动。

### 4.2 逐项落点（`src/storage/store_maintenance/quota.rs::estimate_locked`）

| 项 | 改为 |
| --- | --- |
| 向量区 | `P × stride` |
| 载荷指针表 | `A × 12` |
| 载荷页 | `A.div_ceil(blocks_per_page).max(1) × page_size`（保持粗口径，见 §5.3） |
| 键目录 | `P × 8` |
| 墓碑位图 | `P.div_ceil(8)` |
| HNSW 图 | `A × per_node` |
| 量化码 | `slot_capacity × quant_stride`（不变；`quant.bin` 仍按地址上界分配） |
| filter bitmap / payload index / WAL / 码本 | 不变（实际值） |

`quota_projection_locked`、`check_byte_quota_locked`、`ensure_capacity`、engine 账本、named/kind 估算都不改：named/kind 的压缩本来就是稠密重排（`named_store/lifecycle/compaction.rs`：`slot_capacity = inner.points.len()`），不产生空洞。

### 4.3 `|S|` 的来源与代价

`Vectors` 是存在段表的唯一事实源（`keys.rs`/`segment_payloads.rs`/`tombstones.rs` 的 `Option` 表都跟它同构）。两种取法：

- 现成访问器 `Vectors::starts()`：每次调用分配 `Vec`，`estimate_locked` 在每次写入准入/投影/构建检查里都会调 → 不合适；
- 新增 `Vectors::existing_segment_count()`：在 `Vectors` 内维护计数（`AtomicU32` 或读锁下扫 `Vec<Option<..>>`，表长 = `cap / c`，典型几十到几千；变更点只有 `create`/`open_with_dtype`/`grow_to`，compaction 是整代换句柄）。推荐**缓存计数**（初始化与 `grow_to` 末尾刷新，`#[cfg(test)]` 断言与 `starts().len()` 一致），`estimate_locked` 只多一次原子读，不新增锁。不写 `Meta`（不在持久格式里再加冗余事实）。

`ensure_capacity` 增长投影 `growth × stride`：`grow_to` 只在表尾追加 `Some`，新物理槽位增量 = 地址增量 = `growth`，所以改成 `P` 基数后该投影依然成立，无需调整。

### 4.4 决策点

| # | 决策 | 选择 |
| --- | --- | --- |
| D1 | 修复范围 | 只改 dense `estimate_locked` 的基数；不改投影/准入/账本公式，不改存储格式，named/kind 不动 |
| D2 | 基数规则 | 文件级项 `P = |S|×c`；已分配槽位级项 `A = P − (slot_capacity − next_slot)`；选这对基数是为了稠密代逐位不变 |
| D3 | `|S|` 来源 | `Vectors` 内存计数（随 create/open/grow_to 刷新），不进 `Meta`、不扫描目录、不升 `format_version` |
| D4 | 保留的近似 | 量化仍按 `slot_capacity`；载荷页仍按 `A` 的全局页数粗口径；`fresh × stride` 的写投影不变 |
| D5 | 验收 | 稀疏夹具估算按期望值下降（含分项）；稠密代输出逐位不变；稀疏压缩后软配额/引擎预算可回落（自动 Build 不再因软超限跳过） |
| D6 | 是否补只读磁盘指标 | 默认不做；若需要「真实占盘」另加展示字段，open/checkpoint/compaction 时扫目录，不参与准入 |

### 4.5 落点文件（实施时）

- `src/storage/vectors.rs`：`existing_segment_count()`（缓存计数 + 测试一致性断言）。
- `src/storage/store_maintenance/quota.rs`：`estimate_locked` 换基数；`quota_used_bytes` 文档注释同步口径。
- 测试：
  - `src/storage/tests/directory.rs` 或 `tests/sparse_compaction_test.rs`：稀疏压缩后 `quota_used_bytes()` 等于按新口径手算值、且严格小于压缩前（按地址上界旧口径的值）；
  - `tests/memory_limits_test.rs`：稠密口径回归（既有期望值不变）+ 可选一条「稀疏压缩后 `quota_soft_exceeded()` 归 false / 引擎账本 reconcile 后恢复写入余量」；
- 文档：`docs/configuration.md` 配额口径句、`docs/plan/compaction-sparse-layout.md` §5 已知边界改为指向本文。

## 5. 不并入本次的既有问题（记录备查）

1. **量化文件仍是地址上界单文件**：`quant.bin` 实测长度 = `slot_capacity × quant_stride`。把它也按现存段稀疏化是独立的存储改动（读写映射、压缩、格式），在未做前估算项必须留在 `slot_capacity`。
2. **keys 目录文件大于 `8 B/slot` 模型**：`keys.bin` 是追加式 blob 目录（含头尾与历史记录），实测稀疏夹具里 `0000000032/keys.bin` 65.6 KB ≫ `8×8=64 B`；估算一直只是下界模型，与稀疏无关。
3. **载荷页低估（既有、与稀疏无关）**：每段独立 `payloads_store/`，每页文件创建时 `set_len(page_size)`（4 MiB），多段集合真实载荷页 ≈ `|S| × 页数`，而现行公式只算全局 `ceil(slots / blocks_per_page)` 页。稠密多段集合同样被低估（本次夹具 6 段稠密代估算 1 页、实际 6 个 store）。修正它会把 dense 估算抬高数倍、影响既有硬配额行为，需单独评估，不与本次混做。
4. **可选展示指标**：若要给运维一个「实际占盘」参考，可另设只读字段（open/checkpoint/compaction 时扫 generation 目录累计逻辑文件长度），明确与 `quota_used_bytes`（准入估算）区分，不参与准入与预算。

## 6. 实施记录

按 D1–D5 落地，D6 维持不做（不加只读磁盘指标）：

| 文件 | 改动 |
| --- | --- |
| `src/storage/vectors.rs` | `Vectors` 新增 `existing_segments: AtomicU32` 计数：`create_with_dtype` 初始为 1，`open_with_dtype` 按实际打开的 `Some` 段计数，`grow` 在写锁内 `fetch_add(1)`；新增 `existing_segment_count()`（供配额估算 O(1) 读取，不加锁不分配） |
| `src/storage/store_maintenance/quota.rs` | `estimate_locked` 换基数：`physical_slots = |S| × segment_slots` 计向量区 / 键目录 / 墓碑位图；`allocated_existing = physical_slots − (slot_capacity − next_slot)` 计载荷指针表 / 载荷页 / HNSW 节点表；量化码、filter bitmap、payload index、WAL 不变。`quota_projection_locked` / `check_byte_quota_locked` / `ensure_capacity` / 引擎账本 / named/kind 无改动 |
| `tests/sparse_compaction_test.rs` | `run_case` 断言稀疏压缩后 `quota_used_bytes()` 严格低于压缩前（HNSW 与 IVF 两条路径都覆盖） |
| `src/storage/tests/directory.rs` | 新增 `test_sparse_quota_estimate_charges_present_segments_only`：稠密代基数对照 → 删整段并压缩后的估算降幅精确等于被回收项的字节和 → 软配额边界落在新估算上 → 重开按磁盘现存段重算一致 → 稀疏代上无配额翻倍增长后的 `P`/`A`（含物化空段）与逐项公式一致 |
| `docs/configuration.md` | 配额口径段补充稀疏段布局的计费基数说明 |

验证：`cargo test -p simvec --no-fail-fast` 全量通过（lib + 全部集成测试）；稀疏 HNSW 夹具（48 行、c=8、删 1..=32 后压缩 + checkpoint）实测 `quota_used_bytes()` 由旧口径 4,201,742 B 降为 4,196,874 B（= §1 表中新基数各项 + 辅助项 136 B），与 §1 实测表一致。

### 同轮修复的预存问题：空尾段把 generation lsn 钉到 0

在翻倍增长物化出尾部空段之后再 `checkpoint`，`checkpoint.rs::flush_segment` 的 `frontier <= persisted` 提前返回分支只 `ensure_segment_len(index + 1)` 把新槽位 `segment_persisted` 填 0 就返回；`min_persisted` 因此取到 0，`generation.set_lsn(0)`，reopen 报 `WAL ack N is newer than generation lsn 0`。该路径与配额估算无关（稠密代同样可触发：只要地址翻倍后在 `next_slot` 之上留下已物化的空段，或 reopen 时水位数组只按 `next_slot` 重建到分配前沿）。

修复（`src/storage/store_maintenance/checkpoint.rs`）：关队列闸门并持有 `inner` 写锁后、`min_persisted` 之前统一规范每段水位数组：

- 数组长度补齐到最高现存段下标 + 1（覆盖 reopen 后只按分配前沿重建的缺口，以及 bulk flush 提前返回分支补 0 的尾部空段）；
- 不存在的地址下标（稀疏空洞）固定 `applied = 0`、`persisted = u64::MAX`（不参与 ACK）；
- 现存但 `start >= next_slot` 的空段没有任何字节需要落盘，把 `applied`/`persisted` 推进到当前 `last_applied_txn`（而不是保留 0/旧值）。

有行的段维持原有的逐段持久化前沿语义（`min` 仍按各段自己的 applied 水位推进，例如只触及段 0 的事务不会把段 0 的标记抬到更晚的 LSN）。

回归测试（`src/storage/tests/directory.rs`）：

- `test_checkpoint_after_growth_does_not_pin_generation_lsn_to_zero`：稠密代增长到 16 槽、尾部段 12 为空 → checkpoint 后 `generation.lsn() > 0`， reopen 成功且行完整；reopen 后再 checkpoint + 再 reopen 仍成立；
- `test_sparse_quota_estimate_charges_present_segments_only`：稀疏代增长后额外做 checkpoint + reopen，校验现存段计数与估算仍一致。
