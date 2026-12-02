# vec-bench 复测实测归档：批量装载 + sweep + 构建并行（openai_small_50k，2026-12-02，simvec only）

> 本轮只跑 `simvec`，`qdrant` 与 `pgvector` 沿用 `docs/archive/vec-bench-retest-results-20261201.md` 的基线，不重跑。
> 代码基线：`0158e5c` 叠加原生批量（上一轮）再叠加本轮批量装载窗口（`bulk_loading` 标志、
> 装载期跳过增量图插入与后台调度、评测 `sweep` 一次插入多档查询、`save_result` 按 `sweep_index` 分文件）。
> 服务器：`devs`，`cargo build --release --features c_api` 一次通过（约 33 秒），
> `SIMVEC_LIB` 指向新 `release` 动态库。口径：`openai_small_50k（50k×1536，cosine，k=100）`。
> 数字只用于本机相对比较，不跨机器。原始 JSON 见 `vec-bench/results-devs/` 同名文件。
> 注：`021125.json` 为文件名碰撞前的 sweep 覆盖件，已删除，以 `023003-sweep0/1/2.json` 为准。

## 1. 本轮改动

- 存储新增 `bulk_loading` 标志（`CollectionStore` 原有字段旁，`store_open` 两处初始化）与开关方法。
- 装载期跳过首段增量图插入（`pending` 照常追加，保证可见性；显式构建时收敛）。
- 写后调度在装载期直接返回（跳过排空与压缩与检查点调度；删除修复在纯插入下无开销）。
- 引擎新增 `set_bulk_loading`（仅 dense，命名走已有语义），C API 新增 `simvec_set_bulk_loading`，
  头文件手工同步，绑定矩阵函数数 60→61，Python 封装透传。
- 评测后端新增装载开关透传（缺符号时静默跳过）与查询参数热切换；运行器新增 `--bulk-load` 与
  `--sweep-search-params`（一次插入一次构建，多档查询共享插入与构建计时，`bulk_load` 与
  `insert_batch` 落盘）。

## 2. 实测对照表

| 参数 | 插入 | 构建 | recall | p50 | 结果文件 |
|---|---|---|---|---|---|
| 冒烟 hnsw + bulk（2000 行） | 1.9 s（1026 vec/s） | 1.4 s | 0.034 | 1.8 ms | `simvec-openai_small_50k-20261202-020340.json` |
| sweep 默认 hnsw + bulk（全量一次插入） | 241.7 s（207 vec/s） | 78.1 s | 1.0 | 42.5 ms | `simvec-openai_small_50k-20261202-023003-sweep0.json`（`sweep_index` 0/3） |
| sweep ef128 + bulk（共享上行插入与构建） | 同上 | 同上 | 1.0 | 48.3 ms | `simvec-openai_small_50k-20261202-023003-sweep1.json`（1/3） |
| sweep ef256 + bulk（共享上行插入与构建） | 同上 | 同上 | 1.0 | 58.3 ms | `simvec-openai_small_50k-20261202-023003-sweep2.json`（2/3） |
| hnsw threads=4 + bulk + ef128 | 305.7 s（164 vec/s） | 21.8 s | 0.9976 | 36.0 ms | `simvec-openai_small_50k-20261202-022254.json` |

对照上一轮（非 bulk，原生批量）：全量插入 229-301 s，构建 68-77 s，ef128 p50 44.5 ms，
ef256 p50 48.0 ms，冒烟 3.3 s。

## 3. 结论

- 批量装载在小负载有效（冒烟 3.3 s→1.9 s），在全量上未见明确收益（241-361 s 对 229-301 s，
  方差主导）。 fresh 全量本就接近每槽 O(1)（无已发布图时只追加权威数据与日志），后台排空本就是空操作；
  全程压住检查点反而让 WAL 一直增长，下一阶段应保留检查点、只压住排空与构建，或直接加大批次切事务数。
- sweep 形态成立：一次插入一次构建带出三档 recall-latency 点（42.5→48.3→58.3 ms，recall 全 1.0），
  曲线平坦，再次确认此规模下遍历非主导；文件名碰撞已修（按 `sweep_index` 分文件）。
- 构建并行档有效：`max_indexing_threads=4` 使构建 70-78 s→21.8 s（约 3.2-3.6 倍），
  recall 1.0→0.9976（与 `pgvector` 并行建图的轻微质量差同形），查询 p50 亦有改善。
- 剩余：查询 Rust 侧固定开销（归一化一次、暂存复用、结果组装）需服务端 profiling 后再动内核；
  插入侧下一刀是更大批次与检查点策略调优，不再加新模块。
