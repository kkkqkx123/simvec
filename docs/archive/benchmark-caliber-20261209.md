# 统计口径差异归档（2026-12-09）

> 本文档是唯一的口径页：跑数前逐项打勾。分题目（插入/构建/查询/召回/总量）
> × 三后端（simvec/qdrant/pgvector）的差异全部在此，不再散见各轮文档。

## 1. 计时边界

插入：simvec 含 Python 编码 + FFI + 引擎（编码税见 §2，raw 通道约 0）；
qdrant server 含 tolist + HTTP + wait=True 服务端确认（约一成）；
pgvector 含 Vector 构造 + COPY（本体在服务端，COPY 约 4300/s）。
结论：insert 单项不可比，只比 `ready_seconds`（insert+optimize）总量。
构建/优化：simvec = 索引构建（含 HNSW/量化，可并行档）；qdrant server =
服务端优化 + 等 GREEN（含 exact 上无意义的等 GREEN，注明）；pgvector =
并行建图（workers 旋钮影响 4x 时间与轻微召回差）。
查询：simvec 进程内（含编码与解析）；qdrant server 另有 HTTP 往返；
pgvector 含 SQL 往返。warmup 各 50 查询；查询数 50k 用 1000、synth 用 100。

## 2. 通道与模式税（已量，对照时扣除或注明）

tolist+dumps 整查询字典 p50 约 0.91ms（31KB）；双方 HNSW 各付约 1ms
json-generic 税；simvec packed flat 免税；qdrant server 另有 HTTP。
`mode` 字段是第一检查项：历史 qdrant 数是 server 模式；local 模式在此盒
病态（插入 11/s、查询 58ms）——跨模式不可比。共享 :6333 不可动，
自建 :6335 隔离实例跑数（用完即焚）。不追本地嵌入形态的数字。

## 3. 参数与召回对齐

索引参数：m/ef_construct（qdrant）对 max_indexing_threads（simvec）
对 workers（pgvector），不同档分开展示。k 同档（50k 用 100，synth 用 10）；
GT：50k 用 neighbors 全量，synth 用本簇 10 成员（自洽，brute-force 验 1.0）；
不足 k 按缺命中计。**只在同召回档比延迟**：分组后 simvec 召回曲线右移
（同 ef 0.9997→0.987），用高 ef 档对齐后再比（ef128 0.9918 对 0.9927）。
sweep 一次插入多档背靠背；截断运行记 smoke-only 不进结论。

## 4. verdict 语义与测量纪律

`--repeat` ≥ 3 取 median；任一跟踪项相对极差超 0.15 判 unusable-spread；
混机/混日判 unusable-mixed；截断判 smoke-only。门只抓方差不抓偏置
（拥塞窗 58ms 照样 usable），小尺度必读 `abs_spread`（原生单位极差，
±0.3ms 即 0.15）。背靠背同机同构建；校准量（地板/bulk/preload/版本/mode）
必记；小集优先（5k 全轮 <10min），规模效应另用大集；长任务 `setsid`；
taskset pin 是 opt-in 隔离（p50 方差 12x），不进默认；长跑前后查
load/diskstats，拥塞窗只跑 smoke。预热只解决进程内冷，跨 repeat 看逐轮序列。

## 5. 反事实与画像工具箱（确认过的才用）

换介质（磁盘/tmpfs 一换即对照，WAL 33.3→2.33ms 定界）；开关法
（bulk/preload/pin/维护，一次一个）；归零法（tmpfs 即软件上限）；
跨层对照（Rust 核/C-ABI/Python 端到端，约 1ms 定界）；模式对照
（server/local 60x 差）；通道对照（flat packed/json 约 1ms 税）。
画像：`perf stat` 看在 CPU/睡眠比；`time -v` 看自愿/非自愿切换与
major 缺页；diskstats 看饱和；极简 example 驱动画像（harness 会污染画像）。
反模式：从归因直接开处方；跨时段单轮比；把测量进程负载读成被测负载；
用 p50 单点代替分布；忽视 mode/通道/版本；ssh 超时后以为链跑完；
共享 server 上 drop_old；拥塞盒跑数。

## 6. 数据集注册

openai_small_50k（50k×1536，cosine，镜像下载，召回梯子与规模效应专用）；
synth_clusters_5k（500 簇×10，本地确定性生成，引擎开销 A/B、重复性、
通道校准专用；召回恒 1.0，不回答规模效应）。缓存根 `--data-root` 可改，
目录名与 VectorDBBench 一致。
