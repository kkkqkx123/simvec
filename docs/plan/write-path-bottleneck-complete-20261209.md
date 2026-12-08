# 写路径瓶颈：完整数据、分析与修改方案（2026-12-09）

> 本文档收拢写路径三轮调查的全部数据、机理归属与已落地的修改。
> 布局改造本身见 `wal-single-file-20261209.md`；验证方法论见
> `wal-bottleneck-method-20261209.md`；通用验证方法见
> `docs/archive/bottleneck-verification-method-20261209.md`。
> 只用自然语言，不贴完整代码。原始数据在
> `vec-bench/results-devs/AB-20261208/`（insert-profile-*.json）与
> `vec-bench/results-devs/wal-probe-20261209/`（bench-wal-*.log）。

## 1. 完整数据

### 1.1 insert_profile 全量（flat，openai_small_50k，50k×1536）

单批 FFI p50/p95/mean（ms），`floor` 为同机同目录 600KB 写+fsync 校准：

| 运行 | bulk | floor p50 | b100 p50/p95 | b1000 p50/p95 | b5000 p50/p95 |
|---|---|---|---|---|---|
| AB 基线（旧工具） | — | — | 76.1/276.5 | 311.6/799.7 | 889.1/3277.4 |
| WAL 首版（锁内截断） | — | — | 104.2/529.4 | 288.1/958.6 | 909.0/3162.7 |
| WALb（截断移出锁） | — | — | 79.6/274.5 | 286.6/792.8 | 864.2/2739.9 |
| NEW（warmup+floor+bulk 开关） | on | 33.37 | 81.9/269.3 | 290.1/841.9 | 886.3/2892.6 |
| NEW-nobulk（仅 b100） | off | 33.40 | 176.0/303.4 | — | — |
| PRELOAD（preload 开） | on | 62.88 | 168.5/686.6 | 392.0/1729.4 | 891.2/2980.9 |
| A/B/A（preload 开/关/开，b100） | on | 33.39/29.26/25.10 | 76.90/67.55/75.64 | — | — |

读法：FFI/floor 比值稳定在 2.3~3.0x；地板本身在 25~63ms 间摆动
（共享盘盘况），单批 FFI 跟着地板走。`--no-bulk-load` 一档翻倍
（82→176ms），bulk 开关是真实变量。

### 1.2 Rust 侧拆分（同机背靠背，临时 probe，已删）

- WAL-only `append_batch`（100×6KB）：p50 32.96ms，p95 33.13ms。
- E2E `apply_ops`：p50 32.56ms，p95 40.79ms。
- metrics 内建拆分：`wal_flush` p50 33.55ms（n=20），`apply_records`
  p50 2.10ms，`apply_queueing` p50 0.07ms。
- Python C-ABI `simvec_upsert_batch_raw` 纯循环（预载，无 parquet）：
  p50 33.44~33.59ms（五次运行稳定），即边界成本约 1ms。

### 1.3 反事实：磁盘 vs tmpfs（`benches/wal_append_bench`，同一二进制）

| batch | 磁盘 p50 | tmpfs p50 | 差值（设备部分） |
|---|---|---|---|
| 100（600KB） | 33.3ms | 2.33ms | ~31ms |
| 1000（6MB） | 98.3ms | 26.6ms | ~72ms |
| 5000（31MB） | 376ms | 143ms | ~233ms |

### 1.4 设备地板（600KB 写+fsync×20）

- /tmp（WAL 工作盘）：33.4ms（稳定值； session 内测得 25~33ms）。
- /data（数据集盘）：45.9~54ms，p95 可达 89.9ms。
- /dev/shm（tmpfs）：0.20ms。
- 磁盘采样（/proc/diskstats）：runs 期间 util 基本 0%，await 个位数 ms——
  是单次 sync 延迟地板，不是吞吐饱和，也不是当时有邻居争用。

### 1.5 画像（`examples/wal_profile_drive` + perf + time）

- `perf stat`：1108ms 挂钟里 task-clock 106ms（0.096 CPU）——90% 睡在回写；
  on-CPU 头部是 `Wal::append_batch`（编码+memcpy+CRC）与驱动 main。
- `time -v`：随机流 maxRSS 63MB、非自愿切换 ~2k~340k（同脚本跨轮摆动，
  与 FFI 快慢无关——盒级噪声）；parquet 流式 maxRSS 557MB、minor 缺页
  128k vs 11k。major 缺页 ~0：无换页颠簸（WAL 无重读）。
- strace `-c` 在该环境计时失真（0.5ms vs 800ms 挂钟），以 task-clock 为准。

## 2. 分析

### 2.1 真实原因

写路径单批延迟 = 设备刷盘 + 约 2.5ms 软件 + 约 1ms 边界 + 约 2ms
apply/队列。600KB 脏页一次刷盘在该盘约 30ms（随盘况 25~70ms 摆动），
msync/fdatasync/双重实测同速。布局改动只能动软件侧的 2.5ms——
WAL 单文件化 p50 不动的全部解释。`--no-bulk-load` 翻倍说明维护调度是
真实变量；其余（76ms 之谜、跨时段漂移、parquet 惩罚）全是 infra。

### 2.2 之前分析错在哪一步

归因（时间花在哪：wal_flush 33ms vs apply 2ms）是对的；错的是从
"地点"跳到"杠杆"——没有做"独立改变疑似原因、看效应跟不跟"的反事实，
就给"减半 p50"立了项。如果动手前跑 tmpfs 对照（33.3→2.33ms），
"能动的只有 2.3ms"一眼可见。教训已记入验证方法文档。

### 2.3 infra vs 真实划分

- 真实代码问题（本轮）：HNSW 扇出（已修，访问 40k→6k）；锁内截断解码
  （引入后 by A/B 发现并移出锁，batch100 从 413 回到 661）。
- infra 伪影：共享盘盘况漂移（±2x）、冷启动（首档偏慢）、bulk flag 不对齐、
  测量进程自身足迹（parquet 流式 +8~12ms、152k 非自愿切换）、工具计时
  失真（strace）、criterion 过滤语义。全部已有对应防护，见 §3。

## 3. 修改方案（已落地，待你提交）

1. **WAL 单文件化**（`src/storage/wal/` 重写，`record.rs`/`ack.rs` 不动；
   段/spare/连续性检查删除；截断 walk 移出锁；快照适配）：详见
   `wal-single-file-20261209.md` §7。全量测试 682/0，fault 矩阵 6/6，
   远端 insert A/B：吞吐 +2~5%，大 batch p95 -16%，p50 不动（符合预期）。
2. **insert_profile 四重防护**：warmup（默认开）、设备地板校准
   （`device_floor_ms` 必记）、`--bulk-load/--no-bulk-load`、
   `--preload/--no-preload`（默认预载；流式旧形状保留对照）。
   已验证：开关有效、地板与 FFI 联动、报告字段齐全。
3. **常驻测量工具**：`benches/wal_append_bench.rs`（`WAL_BENCH_DIR` 即换盘
   反事实，QUICK/全档）、`examples/wal_profile_drive.rs`（perf/strace 驱动）、
   `benches/wal_replay_bench.rs` 适配单文件 API。
4. **后续（另立项，不在本轮）**：
   - preload 净效应需地板稳定期再背靠背量化（本轮 A/B/A：76.9/67.6/75.6，
     与地板 33.4/29.3/25.1 同向漂移，混杂未解耦）。
   - 逐批/checkpoint 相关性日志（慢批是否落在截断窗内），判定 checkpoint
     stall 的精确份额。
   - Python 端 40ms 缺口（bench 33 vs 早期端到端 76 的残差）在新工具口径下
     复测——现有证据指向测量期盘况，待一次干净背靠背确认。
