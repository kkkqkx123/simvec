# 基准实测验证方案：内存上限治理的性能与分配回归

> 前置工作：`memory-limits.md`、`memory-limits-hardening.md`、
> `memory-limits-followup.md`（T1–T12 已实施，功能测试全绿）。
> 本文回答两个问题：现有 14 个基准里哪些能证明本轮改动没有性能/分配回归、
> 哪些是盲区；以及如何用同一台机器、同一批构建完成一次可复现的对照实测。
> 口径总纲沿用 `docs/archive/benchmark-caliber-20261209.md`：同机同构建背靠背、
> 只比同档数值、≥3 重复取中位数、绝对值不跨机不跨档引用。

## 1. 要验证的改动面

`memory-limits-followup.md` 的每项改动都落在热路径或构建路径上，性能风险各不相同：

- 写路径：引擎账本常数时间总和（T8）替代每写全表扫描、稀疏投影与纯 payload
  配额检查（T5/T6）增加写前计算、版本化 reconcile 在 checkpoint/compact 后触发。
- 构建路径：`BuildPlan` 增量估算与预留（T1/T7）、Elkan 内存上限导致算法可能
  退回 Lloyd（T2）、drain 守卫持有时间拉长（T1）。
- 查询路径：IVF 候选容量与量化 heap 改为惰性/封顶（T3）、named/kind 精确扫描
  流式 TopK（T4）。

功能正确性已由 `cargo test` 覆盖；本文只补性能证据：延迟/吞吐是否回归、
分配次数与字节是否增加、构建是否因算法切换显著变慢、召回等不变量是否保持。

## 2. 现有基准盘点

`benches/` 共 14 个目标（`Cargo.toml` 显式登记，`autobenches = false`），两类形态：

- **Criterion 型**（9 个）：输出 `target/criterion/**/new/estimates.json` 与控制台
  均值/置信区间/吞吐，可跨构建做百分比对照。
- **报告型**（5 个）：自定义 `main`，一次性打印表格，无断言；分配计数类指标
  为确定性整数，计时列需多次运行取中位数。

两档语义由 `benches/quick.rs` 统一：缺省为满档语料，`QUICK=1` 缩小语料并缩短
Criterion 窗口。**两档数值互不可比**，对照必须同档进行；另有独立的环境变量
旋钮（`WAL_BENCH_DIR`）专为换介质反事实，都不改变语料档位。

| 基准 | 形态 | 主要指标 | 与本轮改动的关系 |
|---|---|---|---|
| `alloc_stats_bench` | 报告 | ingest/build/search 两组查询的分配次数与字节 | 直接覆盖 T3 查询路径与构建预留开销；唯一能测分配字节的基准 |
| `vector_scan_bench` | Criterion | 扫描延迟/吞吐、SIMD 对照、过滤选择率、WAL upsert 吞吐 | 精确扫描基线与写路径回归面 |
| `ivf_bench` | Criterion | 构建耗时、nprobe 延迟、**recall@10**、exact 对照、upsert 开销 | T2 Elkan 上限可能使构建变慢；T3 候选容量改动须保召回 |
| `hnsw_build_bench` | Criterion | 三种线程形状的建图耗时 | T7 构建计划口径与 T1 预留的开销面 |
| `hnsw_ingest_bench` | Criterion | 精确扫描集合 vs 已发布 HNSW 的批量 ingest | 写路径在索引存在时的开销面（drain 入队路径不变） |
| `search_tail_bench` | Criterion | k×payload×vector 正交矩阵的尾部成本 | T3 后查询尾部斜率是否变化 |
| `concurrent_search_bench` | Criterion | 1/2/4/8 线程 HNSW 搜索扩展性 | 查询路径无锁回归的粗查 |
| `concurrent_write_bench` | 报告 | txn/flush 分组、wait/txn、apply/txn、pts/s | T8 账本与写前检查的端到端写开销；注意其 scratch 目录用 `target/` 下真盘而非 tmpfs（文件头已注明） |
| `wal_append_bench` | Criterion | 100/1000/5000 批量 append 延迟 | WAL 路径未改，作为环境漂移的哨兵 |
| `wal_replay_bench` | 报告 | scan_ms/open_ms 与 WAL 字节 | 打开路径未改，哨兵兼口径记录 |
| `snapshot_window_bench` | 报告 | snapshot 耗时/字节、窗口内写停滞比 | checkpoint 对账（T8）与 snapshot 的交互面 |
| `compaction_io_vs_garbage` | 报告 | bytes_written（inode 计数）随垃圾量变化 | 本轮未改 compaction 策略；确认仍为整代重写基线形状 |
| `persist_crc_bench` | Criterion | CRC 占比（须 <10%）、save 总耗时 | 索引落盘路径哨兵；T1/T2 不应改变落盘内容 |
| `distance_bench` | Criterion | 四度量三维度的 kernel 延迟 | 内核未改，纯哨兵 |

已知盲区（现有基准测不到，本轮只登记不新造）：

- T4 的 named/kind 流式 TopK 没有基准覆盖：全部 Criterion 基准走稠密
  `LocalVectorEngine` 路径。流式收集的正确性由对拍单测保证，分配收益只能从
  代码结构推断（scored 向量降为窗口宽度），本轮不宣称实测收益。
- 内存上限拒绝路径（紧预算下跳过构建/drain）没有基准档位：`StorageConfig`
  预算在基准里保持缺省不设限，常态开销才是被测对象；拒绝语义由集成测试覆盖。
- 向量规模上限：满档语料最大 100k（`vector_scan`）/ 20k（snapshot、wal_replay），
  不回答百万级规模效应（口径页 §6 的正式数据集档留待 vec-bench 轮次）。

## 3. 对照设计

### 3.1 双树 A/B（不用 git stash）

- **基线树**：`git archive HEAD`（`73dda19`，即两轮 mem-limit 提交后的已熟化状态）
  解出的干净副本，放到 devs 的 `repo-base-73dda19/`。基线不含本轮 followup 改动，
  但基准文件本身本轮未改，两树基准代码一致，差异只在被测库代码。
- **对照树**：当前工作树（含 followup 全部未提交改动），同步到 devs 的 `repo/`，
  方式沿用 `docs/dev/devs-sync-and-remote-build.md`（改动文件逐个 scp；两树各用
  独立 `target/`，基线树新建暖存，对照树复用 `repo/target` 的发布构建缓存）。
- 两树在**同一台 devs、同一 session 内背靠背**跑完，中间不插入其他构建；
  每档运行前记录负载（`uptime`），负载异常高（如 >24，即 32 核的 75%）则该档
  结果作废重跑。跑前跑后指纹一致性写入结果节。

### 3.2 机器指纹（每轮记录）

主机名、内核、`lscpu` 型号与核数、rustc/cargo 版本、两棵树的来源（HEAD 短哈希 /
工作树状态清单）、基准 scratch 所在文件系统类型（`/data` 为 ext4 真盘）、运行起止
时间与负载。指纹不齐的轮次不进结论（口径页 §4）。

### 3.3 执行次序与日志

编译一律在 devs、`-j4`、输出重定向到日志文件后回读（项目编译规则）。
每个基准 × 每棵树 × 每档一个日志文件，存 `/data/kkkqkx/simvec/bench-logs/<tree>/<bench>-<tier>.log`；
Criterion 结果另存 estimates.json 原件（`target/criterion` 在两棵树各自保留并整体
拷出归档）。顺序：先基线双档跑完并保存 Criterion 基线名，再拷目录到对照树跑对照档
（从而 Criterion 控制台同时输出相对基线的变化百分比，互为校验）。

## 4. 分档方案

- **Tier A（烟测挡，`QUICK=1`）**：14 个基准全跑，只回答「挂载是否可运行、
  有无数量级回归、不变量是否破」。Criterion 用 quick.rs 的短窗口
  （warm 200ms / meas 800ms / sample 10）。
- **Tier B（满档语料 + 缩短窗口）**：语料满档，但 Criterion 窗口统一改为
  `--warm-up-time 1 --measurement-time 3 --sample-size 20`（`wal_append` 代码内
  固定 sample 10，不覆盖）。这仍与库存满档基线不可比，但两树同命令对照成立，
  语料规模效应保留。基准子集按与改动的关系取 9 个 Criterion
  （`vector_scan`、`ivf`、`hnsw_build`、`hnsw_ingest`、`search_tail`、
  `concurrent_search`、`distance`、`persist_crc`、`wal_append`）；
  5 个报告型基准跑满档，其中计时型（`concurrent_write`、`snapshot_window`、
  `wal_replay`、`compaction`）每树跑 3 次取中位数，`alloc_stats` 跑 2 次核对
  分配计数确定性（两次不一致时记为发现而非噪声）。
- **明确不跑**：vec-bench Python 端到端（需数据集同步与独立 venv，属另一量级
  的轮次）；百万级语料；`WAL_BENCH_DIR=/dev/shm` 反事实（本轮 WAL 未改，
  留作归因工具登记于 §2）。

预估耗时：基线编译约 5–10 分钟（新 `target` 的发布依赖）；此后 Tier A 约
2–3 分钟/树、Tier B 约 6–10 分钟/树、报告型满档约 1–2 分钟/树。全部在 devs
后台日志方式执行，前台只回读尾部与汇总。

## 5. 指标抽取

- **Criterion**：解析两树 `target/criterion/<group>/<fn>/new/estimates.json` 的
  `mean.point_estimate`（纳秒）与 `mean.confidence_interval`，以及
  `throughput` 均值（如有）；产出每函数的 基线/对照/Δ% 表。函数标识
  （group、参数）必须在两树一一对应，缺失即记为挂载失败而非删除行。
- **报告型**：从日志转录关键列；分配计数以整数原样记录并与上轮对比；
  计时列用 3 次中位数，附三次原值备查三极差门（相对极差 >0.35 判该行不可用）。

## 6. 判定阈值（先定后测）

- **Criterion 延迟/吞吐**：均值变化 >10% 且两树置信区间不重叠 → 回归标记；
  变化 >10% 但区间重叠 → 噪声标记（不下回归结论）；其余为通过。
  10% 沿用本仓既有约定（`Cargo.toml` 评注的 >10% 门槛）。
- **分配**（`alloc_stats`）：search 两相的每查询分配字节增加 >10% 或次数非
  确定性复现出增加 → 标记；build 相字节同理对照。ingest 相作为写路径
  增量开销的参考列。
- **构建变慢的专项解释**：`ivf` 构建若变慢而召回不变，优先核对是否 Elkan
  退回 Lloyd（T2 的预期代价），变慢幅度记入结果节、不直接判回归；
  `hnsw_build` 三形状应同比例变化，单形状异常才算回归。
- **不变量（任一破即整轮失败）**：`ivf` 的 recall@10 表与库存口径一致
  （nprobe 档位下不低于 0.98 的既有晋升规则线，烟测挡只看两树差值 <0.01）；
  `persist_crc` 无 ≥10% 的 WARNING；`compaction` 的 bytes_written 仍随
  live_bytes 而非 garbage（整代重写基线形状，不冒充已优化）；
  `snapshot` 的 window/base 比两树同量级（不新造数量级停滞）；
  `wal_replay` 的 txns 断言与 open 计数不失败。
- **哨兵逻辑**：`distance`、`wal_append`、`persist_crc` 三者若与被测基准同向
  同幅变化，优先归因于环境漂移，整轮结论降级为「inconclusive」并择时重跑。

## 7. 结果（2026-12-31，devs 实测）

### 7.1 指纹与执行时间线

| 项 | 值 |
|---|---|
| 主机 | `itc`（devs)，Linux 4.15.0-213-generic，Xeon E5-2667 v3，32 核（2×8 核×2 超线程） |
| 工具链 | rustc/cargo 1.100.1 |
| 基线树 | `repo-base-73dda19`（`git archive HEAD`，零 followup 改动，与对照树基准代码逐文件一致） |
| 对照树 | `repo`（HEAD + `memory-limits-followup` 全部未提交改动，45 文件 diff 同步） |
| 磁盘 | `/data` ext4 真盘 9.1T；基准 tempdir 在根 LVM ext4（非 tmpfs)，两树一致 |
| 时间窗 | 基线 Tier A 07:14–07:24Z、Tier B 07:24–08:00Z；对照 Tier A 08:03–08:11Z、Tier B 08:11–08:47Z；复跑与补跑 08:47–09:17Z（均 UTC） |
| 负载 | 常态 2–11；三处污染窗见 §7.5 |

原始证据：`/data/kkkqkx/simvec/bench-logs/{base,after}/` 全部日志、
`tierA-compare.tsv` / `tierB-compare.tsv` / `tierB-rep2-compare.tsv` /
`tierB-{base,after}-drift.tsv`、`criterion-base-73dda19/` 与
`criterion-after-round1/` 两份 Criterion 归档、`run-bench-tier.sh`、`run-repeats.sh`、
`parse_criterion.py`、`parse_bench_log.py`。

### 7.2 Tier A（QUICK，双树 72 个 Criterion 函数）

计数：57 ok、6 IMPROVED、2 NOISE、7 REGRESSION。标记项：

- `scan_latency` 6 项（1k/10k×三度量）+65%～+81% REGRESSION；但同二进制的
  `simd_vs_naive`（同一 `scan_best` 循环）与 `simd_dim_*` 全部 ok（±8% 内）。
- `ivf_latency_vs_nprobe/2k/16` +16.3% REGRESSION；`ivf_upsert_overhead`
  两项 −57%/−75% IMPROVED；`hnsw_ingest/exact_scan/64` −43.8% IMPROVED。

两极端方向并存、且与 Tier B 排名不一致（见 §7.4 的同二进制漂移），Tier A
只作挂载与不变量烟测：14 个基准全部 exit 0，报告型数值形状正常（§7.4）。

### 7.3 Tier B（满档语料缩短窗口，77 个函数）

首轮计数：54 ok、14 IMPROVED、9 REGRESSION。端到端类全部稳定（两轮复测一致）：

| 组 | 首轮 Δ% | 复轮 Δ% |
|---|---|---|
| `hnsw_build` 三形状×两尺寸 | −2.4%～+3.7% | −1.5%～+3.1% |
| `ivf_build_time/build/10000` | +1.0% | +2.2% |
| `ivf_latency_vs_nprobe` 五档 | −1.4%～+3.7% | −8.1%～+2.4% |
| `ivf_upsert_overhead` 两项 | −1.5%/−1.3% | −1.8%/+5.4% |
| `hnsw_ingest`（256 档） | −4.3%/−5.3% | 未复跑（首轮 ok） |
| `concurrent_search` 1/4/8 线程 | −6.0%/−2.1%/−1.2% | 未复跑（首轮 ok） |

标记项全部落在纳秒级微循环：`distance_kernel` dim128 四度量 +14%～+21%
（dim256/512 首轮 ok、复轮 ±40–57% 乱序）、`scan_latency` 10k/n 的 Cosine/Euclid
+24%～+37%（Dot ok、100k 档 ±9% 内）、`simd_dim_1536/Cosine/avx2` +62.6%
（复轮 +38.1%，同组 Dot 复轮才 +37.2%）。方向上的「improvement」同样不可信：
`search_tail` 首轮全档 −30%～−52% IMPROVED，复轮却翻为 +13%～+309% REGRESSION
（见 §7.4）。`persist_crc` 的 save_total −25%/−13% 与 `wal_append` −26%/−10%
属落盘计时，复轮全部回到 ±6.3% 内（首轮基线值本身偏慢）。

### 7.4 确定性与报告型证据（可归因层）

`alloc_stats` 五次运行（Tier B：基线×2、对照×2；Tier A：双树各 1）：

| 相位 | 基线（两次） | 对照（两次） | 判定 |
|---|---|---|---|
| ingest | 220631 allocs / 54,962,392 B（两次全同） | 220641 / 54,962,422（两次全同，+10 allocs/+30 B） | 确定性微差，量级 1e-3 alloc/点，可忽略 |
| hnsw build | 900481 / 234,765,407（两次全同） | 900481 / 234,765,407（两次全同） | **逐字节相同**：T1/T7 预留未引入额外分配 |
| search unfiltered | 23271、23250 allocs；6,652,712、6,649,200 B | 23229、23252 allocs；6,561,880、6,656,448 B | 同树两次的波动与双树差同量级（±0.1% allocs、±1.4% B）：无可检出变化，T3 惰性 heap 未增加分配 |
| search filtered-miss | 3206 / 649,450（全同） | 3206 / 649,450（全同） | 相同 |

Tier A 同口径：ingest +1 alloc/+3 B，其余三相逐项全同。

报告型 Tier B（基线 vs 对照）：

- `compaction_io_vs_garbage`：三行 `bytes_written` 逐字节相同
  （3174867 / 2270768 / 1452387，write/live 0.99/0.71/0.45 双树同形）；ms 列
  （setup 主导）不作判据。仍为整代重写基线形状，未冒充优化。
- `wal_replay`：`wal_bytes` 双树逐字节相同；scan_ms −7%/−4%、open_ms +1%/−8%，
  scan/open 比 0.12→0.11、0.06→0.06，形状不变。
- `snapshot_window` Tier A 双树一致（1198.9ms vs 1239.5ms，比值 24.2x vs 22.1x）；
  Tier B 基线单测 8122.7ms 对对照 1336.1ms（字节双树同为 18,872,928）为单次
  计时异常（基线轮恰在 compaction Tier B 的盘活动后），按 §6 哨兵逻辑不归因于
  改动；快照路径本轮未改。
- `concurrent_write`：基线三跑中位数 vs 对照首跑（对照 r2/r3 落入污染窗，见 §7.5）：
  store 四档 total_ms −4%～+12%、apply/txn ±3% 内（8 写 +18% 但基线三跑本身
  64–82kµs 宽幅）；engine 四档 total −13%～+5%、apply −7%～+7%；engine+pl 四档
  total −6%～+1%、apply −1%～+10%。首跑对首跑曾出现的 engine 1/2 写「翻倍」
  在三跑中位数下消失（基线自身 r1 的 77kµs 是离群值）。T8 常数总和未见写路径回归。

不变量核对：`ivf` recall@10 表双树逐值相同（0.28/0.425/0.66/1.0/1.0）；
`persist_crc` CRC 占比基线 0.33%/3.97%、对照 0.45%/5.38%，均远低于 10% 门且无
WARNING；`snapshot` 字节、窗口阻塞语义两树同形；`wal_replay` 计数断言双树通过。

### 7.5 同二进制漂移与污染窗（判定降级依据）

复跑设计（§3 的加严版）：对 7 个基准做基线→对照相邻交错复跑，并计算同树
「首轮 vs 复轮」漂移。同二进制、动代码零变化的漂移量级：基线树
`distance_kernel/*_256` 四项 +47%～+67%、`search_tail` 全档 −23%～−45%；
对照树 `distance_kernel/*_512` 四项 +43%～+58%、`search_tail/k100_.._vector_true`
+349.8%。即本机微基准的轮间噪声（±20–60%，偶发数倍）不小于全部跨树标记的
量级。污染源可查：08:32 负载冲 39.6、08:54 冲 59.2（对照树 `concurrent_write`
r2 apply/txn 膨胀至 360kµs、r3 提交队列超时 exit 101，两 log 已排除出中位数）；
`ps` 见同机其他租户（`linkrs-bench`、`dvw_platform_test`）在窗内运行。

按 §6 哨兵逻辑（`distance`/`wal_append`/`persist_crc` 与被测项同幅乱动、且
同二进制自漂移同量级）：**Criterion 微循环层（`distance_kernel`、`scan_latency`、
`simd_*`、`search_tail`）本轮判 inconclusive**，不作回归或改进结论；引擎级
Criterion（建图/IVF/ingest/并发搜索，±7% 内两轮一致）与确定性/报告型证据
**未检出可归因于 followup 改动的回归**。

### 7.6 协议偏差（如实登记）

- 报告型 Tier B 原定计时型三跑中位数：`compaction`/`snapshot`/`wal_replay`
  各只跑一次（单次 setup 含逐条 fsync 插入，分钟级），改以确定性字节列判据、
  ms 列只看数量级；`concurrent_write` 完成基线三跑，对照仅首跑可用（余两跑污染）。
- 对照树 Tier A 的 `estimates.json` 被 Tier B 同函数覆盖（Criterion 不保留
  previous)：改用日志中的绝对均值行解析（`parse_bench_log.py`，双边各 72/72
  函数齐），与基线 estimates 的均值同口径对照。
- 基线/对照 Criterion 基线名 `quick-base`/`full-base` 与复跑名 `rep-base2`/
  `rep-after2` 均已存于两树 `target/criterion` 及上述归档目录，可直接用作下一轮
  `--baseline` 起点。

### 7.7 结论与后续

1. 本轮 followup 改动在端到端与确定性口径上无回归证据：构建分配逐字节相同、
   查询分配不变、写路径三跑中位数对齐、召回与落盘占比不变量保持。
2. 微秒级 Criterion 在共享 devs 上不可作回归门：同二进制自漂移 ±20–60% 淹没
   10% 阈值。下轮门控须在安静窗口以「多轮交错 + 中位数」执行，或迁专机；
   判断回归时以本节的端到端组（建图、IVF、ingest、并发搜索）与确定性列为准。
3. 双树 A/B 流程（`git archive` 基线 + saves-baseline + estimates/日志双解析）
   已跑通并归档，可复用于后续轮次；T4（named/kind 流式 TopK）与紧预算拒绝路径
   仍无基准覆盖，维持 §2 盲区登记。

## 8. 异常归因分析（针对 §7 全部标记项）

判定标准：能在同二进制自漂移中找到同量级变化、或在交错复跑中消失的，判为
测量问题；源码双树逐字一致而数值变化的，排除逻辑回归；只有确定性整数指标
和两轮一致的端到端项进入「可归因」层。定点复跑证据存
`bench-logs/{base,after}/*-attrib*.log` 与 `attribution.log`（09:20–09:45Z 双轮交错）。

| # | 异常现象 | 归因证据 | 判定 |
|---|---|---|---|
| 1 | `scan_latency` Tier A +65%～+81%、Tier B 10k/n 档 +24%～+37%（Cosine/Euclid，Dot ok) | distance 内核源码与基准代码双树逐字一致（`diff -rq` 已核）；同二进制的 `simd_vs_naive` 同循环 ±8% 内；交错复跑两轮 10k/n 三度量双树差 ±2%（250µs 级逐值贴合），首轮对照值不复现 | 测量环境问题，非回归 |
| 2 | `distance_kernel` dim128 Tier B +14%～+21% | 交错复跑两轮 dim128 四度量双树差 ±4% 内；首轮后值（28.0ns）不复现；同函数在 Tier A 的 100 样本默认窗口下本就无差（−0.7%），且同二进制复轮自漂可达 +47%～+67%(dim256) | 测量问题（纳秒循环对 Criterion 窗口/批大小敏感） |
| 3 | `simd_dim_1536/Cosine/avx2` +62.6%/+38.1% 两轮同向 | 同函数四轮取值 4624–7641µs 双树交错乱序（基线复跑轮出现 7603µs 的「对照水平」）；1536×10k 为 61MB 流式内存带宽敏感项，naive 对照同轮 ±4% | 测量问题（带宽突发），非回归 |
| 4 | `search_tail` 首轮全档 −30%～−52%「改进」、复轮翻为 +13%～+309%；定点相邻对运行再现 −44%～+61% 且同路径各档符号不一 | 同二进制自漂移：基线首轮→复轮 −23%～−45%、对照同函数 +349.8%；该基准为 10k×1536 精确扫描（61MB mmap 流式），与项 3 同类 | 测量问题，非回归也非改进 |
| 5 | `ivf_upsert_overhead` Tier A −57%/−75%、`hnsw_ingest/exact_scan/64` −43.8% | Tier B 同函数双树仅 −1.3%～−1.8% 且复轮一致；Tier A 基线窗内 without_index(136ms) 慢于 with_index(95ms）属不可能排序，基线 Tier A 窗口被扰动 | 基线 Tier A 窗口污染，非回归 |
| 6 | `ivf_latency_vs_nprobe/2k/16` Tier A +16.3% | Tier B 同族 10k/16 两轮 +1.4%/+0.2% ok；Tier A 为 10 样本短窗 | 测量问题 |
| 7 | `persist_crc` save_total −13%～−25%、hnsw CRC 占比 3.97%→5.38% | checksum 与基准源码双树一致；crc 与 serialize 绝对值 +0.2%～+0.7%，差异全在落盘项；同二进制落盘项自漂 −17% | 测量问题（盘缓存状态），占比仍远低于 10% 门 |
| 8 | snapshot Tier B 基线 8122ms vs 对照 1336ms | 定点复跑：基线 8101.5ms（与首轮 8122ms 复现）、对照 7966.4ms——首轮对照值是单次离群（疑缓存/克隆快路径偶发），字节双树同为 18,872,928。双树真实成本同为 ~8s | 测量离群；8s 窗口停滞为双树共有的预存特征（见下「观察项」） |
| 9 | `concurrent_write` 对照 r2 全表膨胀、r3 提交队列超时 panic(exit 101) | 该时段负载冲 59.2（32 核），`ps` 见邻居租户 `linkrs-bench` 等在跑；队列超时是停滞语义（零进度 30s+10ms/op，`src/storage/queue.rs` 有设计注释，本轮未改该文件），邻居饿死 worker 线程逾 40s 触发；基线三跑中位数与对照首跑差 ±10% 内 | 环境事件 + 基准脆性（unwrap 放大），非引擎回归 |
| 10 | ingest 确定性 +10 allocs/+30 B（每批 +1 alloc/+3 B)，search 字节首轮 −1.3% | 前者双跑全同是真实的确定性微差，量级 1e-3 alloc/点；后者对照复跑即回到基线值（6,656,448 vs 基线 6,649,200–6,652,712)，属 rayon heap 复用波动 | 可忽略；无动作 |

**观察项（预存、非本轮引入，不在本轮修复范围）**：

- snapshot 窗口停滞：双树 Tier B 均为 ~8s、window_max/base_max 106–152x，Tier A
  22–24x。`snapshot_window_bench` 文件头的触发规则早已把此列为流式/无 WAL
  快照的立项条件——问题真实存在于产品，但早于 followup 且未被其恶化。
- 提交队列停滞超时语义：超时返回错误时 WAL 可能已落盘、写入随后由 worker
  完成（「假失败」窗口），代码注释已明示该权衡；本轮只读到其在极端邻居负载
  下的触发实例，未改变语义。如需收紧，应另行立项讨论调用方重试契约。
- 基准鲁棒性建议（未改代码）：`concurrent_write_bench` 对单 config 超时应跳过
  而非 unwrap panic 整轮；`alloc_stats` 等报告型计时列应内置重复取中位数，
  避免单次窗污染被误读为对照结论。

**结论：本轮测试结果中不存在可归因于 followup 改动的代码问题。** 全部标记项
由（a) 共享 devs 的邻居突发负载与内存带宽争抢、（b) 纳秒级微循环对 Criterion
窗口与二进制布局的敏感性、（c) 报告型单次运行的窗污染 三类测量问题解释，
且定点交错复跑已逐项证伪首轮数值。引擎级与确定性指标（建图/IVF/ingest/
并发、分配计数、落盘/重放字节）双轮一致，维持 §7.7 判定。
