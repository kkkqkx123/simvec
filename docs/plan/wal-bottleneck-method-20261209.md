# 写路径瓶颈确认方法（2026-12-09）

一次错误复盘：insert_profile 显示单批 FFI 76ms、编码仅 0.13ms，指标拆分
`wal_flush` 33ms / `apply` 2ms——**归因是对的**；错的是从"时间花在 WAL"
跳到"改 WAL 布局能减半 p50"。单批耗时 = 一次设备刷盘（600KB 脏页），
布局改的是软件部分的组织方式，动不了设备。缺的那一步是**反事实实验**：
在改之前先独立改变疑似原因，看效应是否跟着动。

## 规则

瓶颈确认 = 归因（拆分）+ 反事实（单变量对照）+ 画像（代码级落点）。
三者缺一不可：只有归因没有反事实，就会为正确的地点开出错误的处方。

## 工具

- `benches/wal_append_bench.rs`：隔离 WAL group-commit，生产形状载荷
  （1536 维），报单批延迟（与 insert_profile 的 FFI 可比）。
  `WAL_BENCH_DIR` 指定目录——同一二进制跑磁盘 vs tmpfs 即反事实。
- `examples/wal_profile_drive.rs`：无测量框架的极简驱动，专供
  perf/strace：`perf record -F 99 -g` 看在 CPU 落点；
  `perf stat -e task-clock,...,page-faults` 看在 CPU/睡眠比例；
  标准是否：挂钟里 task-clock 占比——写路径健康时应远小于 1
  （本轮实测 0.096，90% 睡在回写）。
- 反事实对照（devs，同一二进制背靠背）：
  batch100 磁盘 33.3ms vs tmpfs 2.33ms；batch1000 98.3 vs 26.6ms；
  batch5000 376 vs 143ms。差值即设备刷盘部分，布局能动的只是
  tmpfs 那一栏（软件成本 2~3ms/批）。

## 结论（本次）

单批 p50 是设备界：600KB 脏页一次刷盘约 30ms，msync/fdatasync/双重
实测同速。WAL 单文件化的可达收益只有软件侧（+2~5% 吞吐、大 batch
p95 -16%），p50 不动——动手前反事实已经能算出来。

## 最终因果表（2026-12-09 背靠背闭环，同一二进制同一小时）

写路径单批延迟 = 以下各项之和（batch100 口径）：

| 分量 | 大小 | 确认方式 |
|---|---|---|
| 设备刷盘（600KB fsync） | ~33ms（随盘况 30~70ms 摆动） | fsync 地板 == WAL == FFI == E2E 到小数点；tmpfs 0.2ms |
| Rust 软件（编码+memcpy+CRC） | ~2.5ms | tmpfs 上 2.33ms |
| Python/C-ABI 边界 | ~1ms | Rust E2E 32.6 vs Python FFI 33.4 |
| apply/队列 | ~2ms | metrics 内建拆分 |
| 测量进程自身争用 | +8~12ms 持续 | parquet 流式非自愿切换 152k vs 随机流 2k（78x）；单线程 pin 只降到 41ms |
| 共享盒突发争用 | 长跑 p50 上浮、p95 到数秒 | 短跑稳定 33.5、长跑 70~82；磁盘采样期间 util~0%（延迟地板非饱和） |
| checkpoint/截断 | 本轮可忽略（flat 小文件；长跑带 checkpoint 仍 33.5） | 500 批 gap-long p50 33.5；锁内解码曾引入真实 stalls，已移出锁 |

真实代码问题只有两处：HNSW 扇出（已修，访问 40k→6k）与本轮引入又
修复的锁内截断。其余全是 infra：设备地板、测量进程足迹、共享盒突发。
新版 insert_profile 把地板校准（`device_floor_ms`）、warmup、bulk 开关
做进工具，读数时 floor vs FFI 一比即知归属，不再把慢盘读成慢代码。

## 附：infra 问题 vs 真实问题（2026-12-09 背靠背闭环）

本轮用同一二进制、同一小时、同一盒子逐项分离：

- 设备地板（`bench_fsync_floor.py`）：600KB 写+fsync，/tmp 33.41ms、
  /data 50.09ms、tmpfs 0.20ms。同一时刻 WAL 追加 33.3ms、Python FFI
  33.4ms、Rust E2E 32.6ms——小数点后一致，单批成本 100% 是设备地板
  加约 2.5ms 软件加约 1ms 边界。磁盘采样期间基本空闲（util~0%），
  是单次 sync 延迟地板，不是吞吐饱和，也不是当时有邻居争用。
- Python/C-ABI 边界：背靠背只差约 1ms（33.4 vs 32.6）。此前
  insert_profile 的 76ms 是设备状态漂移（不同时段地板本身在
  30~70ms 间摆动），不是 Python 开销；500 批长跑 p50 仍是 33.5ms，
  checkpoint/growth 也不是 76ms 的来源（长跑 p95 仅 50ms）。
- 真实代码问题只有两处：一是已修复的 HNSW 扇出（访问 40k→6k）；
  二是本轮重写曾引入的锁内截断解码（batch100 从 661 掉到 413），
  已 by 测量发现并移出锁。单文件 WAL 本身无回归。
- infra 教训（测量伪影，非代码问题）：
  1. 单轮 A/B 跨时段对比在共享盘上会漂移 ±2x——必须背靠背 +
     上报设备地板（fsync floor 作为校准前置）。
  2. insert_profile 按 100→1000→5000 顺序跑，batch100 天然是冷启动
     （页缓存/CPU 调频），batch 尺寸曲线里混入了预热成分；应加
     warmup 或随机顺序。
  3. sweep（bulk_load=False）与 profile（bulk_loading=True）的
     checkpoint 行为不同，跨工具对比是混杂的；A/B 必须同 flag。
  4. 该环境 strace -c 计时失真（0.5ms vs 800ms 挂钟），以 task-clock
     为准；criterion CLI 过滤是子串匹配，profiling 用极简 driver。

## 下一个线索（未动手）

bench 纯追加 batch100 约 33ms，Python 端到端 FFI 约 76ms：差值约 40ms
在队列线程跳转/Python 通道/引擎封装里（Rust 侧 apply 仅 2ms）。按同样
方法隔离确认后再动手，不预设结论。
