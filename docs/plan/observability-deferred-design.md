# 可观测性推迟项设计方案（T10 / T13 / C-API 暴露）

> 对应 `docs/plan/observability-improvements.md` 的三个推迟项。
> **状态：已全部实施**（T13 复用 `cfg(unix)` 既有 `libc::statvfs`；T10 时间分片环形直方图
> 按 §1.4 落地，仅 search/apply_txn 两序列开窗；C API 三符号 + cbindgen 重生成头文件 +
> 六绑定薄封装 + 绑定矩阵更新完成）。实施与设计的差异见文末"落地备注"。
> 全部设计遵守 AGENTS.md 约束：热路径 wait-free、serde 增量字段 `#[serde(default)]`、
> 不新增直接依赖、改 `src/c_api` 后重生成 `include/simvec.h` 并更新绑定矩阵。

## 0. 推迟项现状与触发条件（承接主方案）

| 项 | 内容 | 原推迟理由 | 触发条件（已满足则启动） |
|----|------|-----------|------------------------|
| T10 | 滑动窗口直方图（"最近 N 分钟 p99"） | 需要环形缓冲多套直方图与快照合并语义；宿主采样差分可近似替代 | 宿主明确要求进程内窗口分位，或宿主无法保证高频轮询 |
| T13 | 磁盘空间水位 gauge | `statvfs` 需引入 `libc`/`nix`，与零依赖原则冲突 | 运维需要磁盘水位告警，或依赖决策落定 |
| C-API | `reset_collection_metrics` / `process_metrics` / `search_stats` 的 C ABI + 六绑定暴露 | 指标快照新字段已随既有 JSON 自动透出，本轮延后 | 任一绑定用户需要该能力 |

**关键发现（改变 T13 成本判断）**：`Cargo.toml` 中 `[target.'cfg(unix)'.dependencies] libc = "0.2"`
已是直接依赖（供 WAL/fsync 等使用）。在 unix 上调用 `libc::statvfs` **不引入任何新依赖**，
T13 的"依赖决策"实际只剩 wasm/Windows 的降级策略，可按本文 §2 方案直接实施。

---

## 1. T10：滑动窗口直方图

### 1.1 需求与价值

- 目标语义：任意时刻可查询"最近 W 秒内"的延迟分位（默认 W=300s），典型问题：
  "过去 5 分钟 search p99 是多少"。
- 与宿主采样差分的对照：

| 维度 | 宿主采样差分 | 进程内滑动窗口 |
|------|------------|---------------|
| 轮询频率要求 | 高（漏采即失真） | 无（窗口常驻） |
| 历史留存责任 | 宿主存储两份快照做差 | 引擎内部持有 |
| 与 `reset()` 交互 | 差分会被重置打断 | 窗口与累计独立，重置语义清晰 |
| 内存 | 0 | 见 §1.4（约 6.5 KB/集合） |

结论：窗口直方图是**便利性能力**而非不可替代能力，故维持 P2；触发条件满足时按本节实施。

### 1.2 设计约束

1. 记录路径必须 wait-free（与现有 `PowerLatencyHistogram::record` 同级）。
2. 无新依赖（不用 `hdrhistogram`/`parking_lot` 新原语之外的东西）。
3. 内存有界、与集合数线性。
4. serde 增量兼容：旧快照 JSON 不受影响，新字段 `#[serde(default)]`。
5. wasm32 无 `Instant` 时优雅降级（窗口统计缺席，累计不受影响）。

### 1.3 方案比选

| 方案 | 说明 | 结论 |
|------|------|------|
| A. 引入 `hdrhistogram` | 精确分位、自带窗口支持 | **否**：新增依赖 + 内部有锁，违反 1.2.1/1.2.2 |
| B. 指数衰减（EWMA/decay） | 单直方图按时间衰减 | **否**：分位语义不精确（"衰减后的分布"难以向用户解释），且衰减本身需要周期任务 |
| C. 时间分片环形直方图 | N 个 `PowerLatencyHistogram` 按时间片轮转，快照合并 | **采纳**：复用现有直方图（2 幂桶），记录路径纯原子操作，语义直白 |

### 1.4 方案 C 详细设计

#### 数据结构（`src/metrics.rs`）

```rust
/// One time slice of the window ring. `stamp` is the slice epoch
/// (monotonic-derived), or SLOT_EMPTY when the slot has never been used
/// for the current epoch.
struct WindowSlot {
    stamp: AtomicU64,
    hist: PowerLatencyHistogram,
}

/// Time-sliced ring of histograms covering the last `window_ms`.
/// Recording is wait-free; slot rotation uses a rare CAS (lock-free).
pub struct WindowedHistogram {
    origin: AtomicU64,        // monotonic ms anchor (see clock note)
    window_ms: u64,
    slice_ms: u64,            // window_ms / N
    slots: [WindowSlot; WINDOW_SLOTS],
}

const WINDOW_SLOTS: usize = 6; // 6 × 50s = 5min default
```

#### 记录路径（wait-free，每条观测一次 CAS 仅在切片边界）

```
epoch = (mono_now_ms() - origin.load(Relaxed)) / slice_ms
slot  = &slots[epoch % N]
if slot.stamp.load(Relaxed) != epoch {
    // 轮转：赢家清零直方图并盖章；输家直接记入（误差 ≤ 一个切片）
    if slot.stamp.compare_exchange(old, epoch, AcqRel, Relaxed).is_ok() {
        slot.hist.reset();
    }
}
slot.hist.record(nanos)
```

- 常态（切片内）路径：`load + fetch_add/min/max`，与现状一致，严格 wait-free。
- 仅切片边界一次 CAS；竞争失败者退化为"记入新切片但未清零"，造成
  **至多一个切片的样本污染**，可接受（P2 语义，文档注明）。

#### 快照合并

```
now_epoch = (mono_now_ms() - origin) / slice_ms
for slot in slots:
    e = slot.stamp.load(Relaxed)
    if now_epoch - e < N:            // 仍在窗口内
        merged.merge(slot.hist.summary_as_counts())
return WindowedSummary {
    window_ms, coverage_ms: 活跃切片数 × slice_ms,
    summary: merged.summary(),       // min/max/count/total/percentiles
}
```

- 合并用"桶相加"而非"分位平均"，分位数在合并后的桶分布上重算，数学上正确。
- `coverage_ms` 告知调用方窗口是否被样本铺满（刚启动/刚 reset 时 < window_ms）。

#### 对外暴露

`MetricsSnapshot` 新增（均 `#[serde(default)]`）：

```rust
pub struct WindowedSummary {
    pub window_ms: u64,        // 0 = 窗口功能未启用（wasm32 / 未配置）
    pub coverage_ms: u64,
    pub summary: LatencySummary,   // 复用现有 min/max/p50/p95/p99
}

pub struct MetricsSnapshot {
    // ...既有字段不动...
    pub search_window: WindowedSummary,
    pub apply_txn_window: WindowedSummary,
}
```

**只对两个 SLO 关键直方图启用窗口**（`search`、`apply_txn`）：
每直方图 6 槽 ×（64 桶×8B + 元数据）≈ 3.3 KB，两份 ≈ 6.5 KB/集合；
若全量 16 个直方图都开窗口则 ≈ 52 KB/集合，收益不抵成本。

#### 配置与生命周期

- 窗口长度：环境变量 `SIMVEC_METRICS_WINDOW_SECS`（默认 300；0 = 关闭窗口，
  快照输出 `window_ms: 0`）。读取点在 `Metrics::default()` 构造时一次完成。
- `Metrics::reset()`：累计清零 **且** 窗口整体重置（`origin` 平移 + 全槽清零 +
  stamp 置空），语义为"从现在重新计"。
- 时钟：`origin` 与 epoch 一律用 `Instant` 单调毫秒（`mono_now_ms`），
  避免系统时间跳变；对外只报告时长，不报告墙钟。

#### 平台降级

- `wasm32`（无 `Instant`）：`WindowedHistogram` 退化为恒返回
  `WindowedSummary::default()`（`window_ms: 0`），记录函数为空操作——
  与 T4 的计时降级策略一致。

#### 测试与验收

1. 切片轮转：注入可控时钟（`#[cfg(test)]` 的 `clock: fn() -> u64` 可注入桩），
   验证跨切片样本分别落在不同槽、快照合并后 count 正确。
2. 窗口淘汰：推进时间 > window 后，旧样本不再进入 `search_window.summary`，
   但累计 `search` 不受影响。
3. 并发：多线程写 + 读快照（loom 不引入，用压力单测断言 count 总和）。
4. serde：新字段默认值反序列化兼容旧 JSON。
5. `reset()` 后 `coverage_ms` 归零重建。

#### 风险与缓解

| 风险 | 缓解 |
|------|------|
| CAS 输家污染一个切片 | 文档标注精度边界；P2 语义可接受 |
| 槽复用时未清零的竞态 | 赢家先 `reset()` 再盖章（先清零后发布）；输家样本计数误差有界 |
| 长 GC/挂起后恢复 | epoch 一次性跳过多槽，旧槽自然淘汰，无需特殊处理 |

---

## 2. T13：磁盘空间水位 gauge

### 2.1 依赖决策（ADR 结论）

- **unix**：使用既有 `libc::statvfs`（`libc` 已是 `cfg(unix)` 直接依赖）——
  **零新增依赖**，原推迟理由不成立。
- **wasm32**：无文件系统语义，返回 `None`。
- **Windows**：`statvfs` 不存在；`GetDiskFreeSpaceExW` 需要 `windows-sys` 新依赖。
  **本轮不做**，在类型上预留（`Option<DiskUsage>`），触发条件为
  "Windows 用户提出需求" 时再决策是否引入 `windows-sys`（届时单独 ADR）。

### 2.2 数据结构（`src/types/info.rs`）

```rust
/// Disk usage of the engine root directory's filesystem.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct DiskUsage {
    /// Filesystem total capacity, bytes.
    #[serde(default)]
    pub total_bytes: u64,
    /// Bytes available to an unprivileged writer (statvfs `f_bavail`).
    #[serde(default)]
    pub avail_bytes: u64,
    /// avail/total, 0.0–1.0 used ratio (avail-based, matches quota semantics).
    #[serde(default)]
    pub used_ratio: f64,
    /// Watermark state: "ok" | "soft" | "hard".
    #[serde(default)]
    pub watermark: DiskWatermark,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiskWatermark {
    #[default]
    Ok,
    Soft,
    Hard,
}
```

`ProcessMetrics` 新增字段（`#[serde(default)]`，非 unix/wasm 恒 `None`）：

```rust
pub disk: Option<DiskUsage>,
```

### 2.3 实现要点

- 采集函数放 `src/engine/maintenance.rs`（与 `read_process_faults` 同风格）：

```rust
#[cfg(unix)]
fn read_disk_usage(root: &Path) -> Option<DiskUsage> {
    // CString root → libc::statvfs → f_blocks*f_frsize, f_bavail*f_frsize
    // used_ratio = 1 - avail/total；total==0 时 used_ratio=0
}
#[cfg(not(unix))]
fn read_disk_usage(_: &Path) -> Option<DiskUsage> { None }
```

- **水位阈值**：复用配额语义的相对位置，取引擎级常量
  `DISK_SOFT_RATIO = 0.85`、`DISK_HARD_RATIO = 0.95`（`used_ratio ≥` 即触发）。
  不进 `CollectionConfig`（磁盘是进程级共享资源，逐集合配置无意义）；
  后续若需可调，走环境变量 `SIMVEC_DISK_SOFT_RATIO` 同 T10 模式。
- **采集时机**：仅 `process_metrics()` 被调用时读取（on-demand），
  不做后台轮询。`statvfs` 是微秒级系统调用，快照路径可承受；
  若未来慢查询内省高频调用，再加 1s 的 memoize（当前不做）。
- **语义注释**：`avail_bytes` 用 `f_bavail`（非特权可用）而非 `f_bfree`，
  与"引擎还能写多少"的运维直觉一致；文档注明。

### 2.4 测试与验收

1. unix 集成测试：`process_metrics().disk` 为 `Some`，`total_bytes > 0`，
   `used_ratio ∈ [0.0, 1.0]`，`watermark` 与阈值逻辑一致（用注入阈值单测纯函数
   `classify_watermark(ratio) -> DiskWatermark`）。
2. 非 unix 编译检查（`cargo check --target wasm32-unknown-unknown` 走 CI 现有矩阵）
   断言 `disk` 为 `None` 且无未用导入。
3. serde：缺省反序列化兼容。

---

## 3. C API 与六语言绑定暴露

### 3.1 现状与原则

- 既有模式：`extern "C"` 函数 + **JSON 字符串出参**（`emit_json` + `simvec_free_string`）
  + `c_int` 错误码（`simvec_error_code_t`）。不暴露结构体布局，绑定侧只做 JSON 解析。
- 头文件：`include/simvec.h` 提交入库，`build.rs` 在 `c_api` feature 且 cbindgen
  可用时重生成（AGENTS.md §27）。
- 绑定：`bindings/{go,java,js,python,r,wasm}` 六份，覆盖状态记录在
  `docs/binding-matrix.md`。
- **兼容原则**：只加新符号、不改既有签名；指标快照新字段（T1–T9 的
  min/max、errors_by_kind、candidates_* 等）已随 `simvec_collection_metrics`
  的 JSON 自动透出，无需逐字段绑定。

### 3.2 新增 C ABI（`src/c_api/maintenance.rs`）

```c
/* 进程级指标（时间窗、维护队列深度、缺页、磁盘水位）as JSON。
   out 用 simvec_free_string 释放。 */
int simvec_process_metrics(simvec_engine_t* engine, char** out);

/* 将集合累计指标清零并重启统计窗口。 */
int simvec_collection_reset_metrics(simvec_engine_t* engine, const char* collection);

/* 一次真实查询的执行统计（路径归属/候选数/重试），query_json 与 search 同构。
   为 explain --exec 的绑定面；输出 SearchExecStats JSON。 */
int simvec_collection_search_stats(simvec_engine_t* engine, const char* collection,
                                   const char* query_json, char** out);
```

设计取舍：

| 取舍点 | 决定 | 理由 |
|--------|------|------|
| JSON 出参 vs 结构体出参 | JSON | 零 ABI 布局风险；新字段免重编译绑定；与现有 10+ 个函数一致 |
| `search_stats` 是否必须 | 建议列入本期 | Rust 侧 `search_stats()` 已存在，C 侧是纯转发，边际成本低；若绑定无需求可裁剪 |
| 错误码 | 复用 `simvec_error_code_t` | 不扩枚举；查询非法沿用 `SIMVEC_INVALID_INPUT`（对齐 `simvec_search` 现状） |

### 3.3 落地步骤（每个新符号相同流水线）

1. `src/c_api/*.rs` 实现（`guard` + `input_str` + `emit_json` 既有宏/助手）。
2. 重生成 `include/simvec.h`（启用 `c_api` feature 跑 build/`cbindgen`）。
3. 更新 `docs/binding-matrix.md`：为三符号 × 六绑定标记支持级别
   （`native` / `json-passthrough` / `n/a`；wasm 对 `process_metrics` 部分字段为 `n/a`）。
4. 各绑定补薄封装（Python/JS/R：返回已解析 dict/list；Go：返回 `[]byte` 或
   `map[string]any`；Java：JNI 转 `String` 交上层 Gson；wasm：`memory_engine`
   路径实现 `reset`，`process_metrics` 返回 `disk: null, page_faults: null`）。
5. 各绑定冒烟测试：调用三函数各一次，断言 JSON 可解析 + 错误路径（坏集合名）码值正确。

### 3.4 测试与验收

- `src/c_api/tests.rs`：三函数的 C 侧单测（沿用现有 harness）。
- 绑定矩阵测试：`cli/tests/coverage.rs` 不涉及；矩阵更新本身即是交付物检查项。
- 兼容性：既有 `simvec_collection_metrics` 输出新增字段后，旧绑定 JSON
  解析不受影响（多余键忽略）——在 Python 绑定测试中显式断言一次。

---

## 4. 实施顺序与工作量

| 顺序 | 任务 | 预估 | 依赖 |
|------|------|------|------|
| 1 | T13 磁盘水位（§2） | 0.5 人日 | 无（libc 已就位） |
| 2 | C API 三符号 + 头文件 + 绑定矩阵（§3） | 1 人日 | 无；`search_stats` 依赖 T8（已完成） |
| 3 | T10 滑动窗口直方图（§1） | 1.5 人日 | 无 |
| 4 | 六绑定逐个封装（§3.3 步骤 4–5） | 1–2 人日 | 步骤 2 |

建议一次性提交节奏：T13 + C API 同轮（小而独立）；T10 单独一轮（改动集中在
`metrics.rs`，需可注入时钟的测试基建）。

## 5. 全局约束核对表（实施时逐项打勾）

- [ ] 记录路径 wait-free（T10 仅切片边界一次 CAS，文档注明）
- [ ] 新增 serde 字段全部 `#[serde(default)]`
- [ ] 无新增 Cargo 依赖（T10 零依赖；T13 复用 `libc`；Windows 留待 ADR）
- [ ] wasm32 优雅降级（T10 窗口禁用、T13 `disk: None`）
- [ ] 改 `src/c_api` 后重生成 `include/simvec.h`
- [ ] 更新 `docs/binding-matrix.md` 与 `AGENTS.md` 观测面描述
- [ ] 新逻辑全部带测试（单测 + 集成 + 绑定冒烟）

---

## 落地备注（实施期与设计的差异）

* **T10**：`ProcessMetrics` 保持 `PartialEq`（`DiskUsage::used_ratio: f64` 使 `Eq` 不可派生，
  已从 `ProcessMetrics` 移除）。窗口时钟为进程内单调毫秒 `mono_now_ms()`，单测经
  thread-local 覆盖注入确定性时钟；集成测试只断言启用状态与计数。`coverage_ms` 语义为
  "活跃切片数 × 切片长度"（非样本时间跨度）。
* **T13**：`f_bavail` 超过 `f_blocks` 的罕见文件系统上 `used_ratio` 被钳制到 1.0；
  阈值常量 `DISK_SOFT_RATIO = 0.85`、`DISK_HARD_RATIO = 0.95` 定义在
  `engine/maintenance.rs`，`classify_watermark` 纯函数单测覆盖。
* **C API**：`simvec_collection_search_stats` 落在 `c_api/read.rs`（复用 `QueryDto`），
  另两个在 `c_api/maintenance.rs`；头文件用 cbindgen 0.27.0 重生成（顺带修正了
  `DEFAULT_PAGE_SIZE` 等既有漂移常量）。WASM 侧 `search_stats` 恒为 exact 路径、
  探测数 `null`、`elapsed_ms` 在无单调时钟平台降级为 0；`process_metrics` OS 字段为 null。
  六绑定均为薄封装（Python `_native.py` 对旧 so 做 `AttributeError` 兜底）。
