# 性能差距闭合设计（ref 对照版）

> 输入：12-05 三后端复测结论（`docs/issue/vs-qdrant-pgvector-bottleneck-20261205.md` §9）、
> 12-06 三分确认（`docs/archive/write-query-split-confirmation-20261206.md`），
> 本地复测原始 JSON（`vec-bench/results-devs/followup-20261206/`）。
> 基线：`src` 当前 HEAD；`ref/qdrant`（v1.20.2 附近检出）、`ref/pgvector` 当前检出、
> `ref/VectorDBBench` 只做口径对照。只读对照，不运行对照基准，不跨机器比大小。
>
> 约束：公共分数越高越好、内部距离越低越好，新路径与 `naive` 在 `1e-4` 内对齐；
> 坏魔数与校验失败走 `CorruptData`，派生文件可丢弃重建；`generation.bin` 单提交点
> 与刷盘顺序不变，单写者 `flock`，CLI 只用公开 API，`wasm` 门控不变；
> 文件版本恒为 1，不做兼容读取。只改原有模块，不新增替代型写入、搜索、建图模块；
> 正确性、可靠性、抗误用优先于兼容性。设计文档只用自然语言，不贴完整代码。

## 0. 差距到底是什么（机制级，每项带证据）

| # | 差距 | 量级 | 机理（已证实） | 证据 |
| --- | --- | --- | --- | --- |
| G1 | 写入对 pgvector COPY 差 6–9 倍 | flat bulk 500–800 vs 4000–5100 vec/s | 二进制流式 COPY 对逐批 FFI 事务的形态差；simvec 侧主导段是 record-apply（见 G2） | 三后端复测＋三分探针 |
| G2 | 写入 FFI 整块内 records 占约 94% | batch1000 p50：records 3537–4999ms / flush 157–173ms / queue 0.05ms / 编码 0.2–0.4ms | 提交 worker 串行 apply；顺序写无积压（flush/txn 比恒 1.0）；flush 斜率约 0 | split-write 两次独立运行，份额恒定 |
| G3 | records 内线性漂移约 130ms/batch | flat 129ms、hnsw 144ms 每批；首尾 11–25 倍 | 与 HNSW 增量插入无关（只发生在前 1024 槽，斜率两档基本相等）；驼峰与负载尖峰/维护构建同向；确切 O(n) 站点未隔离 | 逐批序列＋负载对照 |
| G4 | 查询 flat 地板约 14–16ms | 50k×1536×4B=307MB/查 ÷ 15ms ≈ 20GB/s，恰为单 socket DRAM 带宽 | S2 内 scan 占 98–99%，merge/sort/物化/归一化合计 <2% | split-query（search_total 互锁） |
| G5 | 回包 JSON 约 0.26/命中 | 打包约 0.08/命中，四次复现，召回恒 1.0 | 物化仅 0.19ms，差值在 Rust 序列化与 Python 解码 | 分段探针＋评测链路 |
| G6 | 该规模 HNSW 慢于 flat | ef40 即召回饱和（1.0），加 ef 只加延迟 33→54ms | 图开销在小规模下超过精确扫描节省；m32/ec200 292s 零回报 | 三档建图×ef 曲线 |
| G7 | 非 bulk 插入期维护构建抢核 | 首轮插入期 2 次串行构建共 140s，与提交 worker 并发 | `sweep_hnsw` 经 `pending_warrants_rebuild`（pending×2≥nodes）几乎每 tick 触发全量重建 | 构建计数＋耗时直方图 |

## 1. 哪些地方要改进，哪些明确不动

要改进（有靶子）：G2 的 records 漂移站点（先 M1 定位再动手）、G4 的字节数（唯一能动地板的结构手段）、
G7 的插入期构建抢核（触发条件已实测）。G5 采用已落地。

明确不动（带证据关门）：查询归一化上提（`query_norm_for_search` 恒 `None` 是有意 stub；
候选侧范数逐候选必算；带宽数学证明 ALU 改动上限约 0，范数缓存实测 +0.1%）；
写入 id JSON 化（编码总量 0.01–0.02%）；WAL 组提交（顺序写 ratio 恒 1，无并发即无组可合）；
visited 池/候选队列池化/prefetch（救的是图路径，图在该规模已出局；flat 无 visited 结构）；
HNSW 新结构；多绑定 packed（矩阵"暂不跟进"，列可选后续）。

## 2. ref 实现摘要（文件级出处）

- qdrant 批量语义与装载避让：`lib/collection/src/collection_manager/optimizers/indexing_optimizer.rs`
  的 `indexing_threshold_kb`（低于阈值的段在优化期不建索引）；vec-bench 以
  `indexing_threshold=0` 复现其装载语义，对应 simvec 已有 bulk-load 窗口。
- qdrant 查询归一化：`lib/segment/src/spaces/simple.rs::cosine_preprocess`
 （入库与查询各归一化一次，零/已归一化快路径）＋`spaces/tools.rs` 门限 helper。
  simvec 不可照搬写侧一半（会改变存储字节与向量回显保真度，违背单拷贝语义），
  只取"查询上下文只做一次"的结论——而该结论在带宽地板下效应约 0（见上 G4 关门）。
- qdrant 量化打分＋重排：`lib/segment/src/vector_storage/quantized/`
 （`quantized_scorer_builder.rs` 统一分发，`quantized_query_scorer.rs` 码距打分，
  终排用权威向量重算）。simvec 自身 `ann.rs:188–260` 已是同构：
  `encode_query` 一次/查 → 按类型 oversample（Scalar 2 / Binary 4 / Product 3，
  查询可覆写）→ probe → `merge_pending` → `rescore_exact` → finish。
- pgvector 两阶段建图：`src/hnswbuild.c` 头部注释——内存阶段按
  `maintenance_work_mem` 预算持有整图（并行时大块共享内存＋相对偏移指针＋
  每元素细粒度锁），落盘阶段逐向量插入但跳过逐条 WAL、收尾统一写 WAL。
  simvec 对应物已有：构建内存预算门（r3–r6）、`max_indexing_threads` 并发插入、
  整代压实发布；缺的是"插入期不触发全量重建"的自动退避（见 D1）。
- qdrant 图链接明文/压缩双格式、`visited_pool.rs` 代际计数：均为图路径优化，
  在 G6 结论下不引入。

## 3. 设计 D1：摄入期 HNSW 全量重建退避

目标：去掉非 bulk 插入期每 tick 一次全量串行重建（实测 70–140s 并发抢核），
插入总时间下降，最终召回与 ef 曲线不变。

位置（只改原有模块）：`src/engine/maintenance/scheduler.rs::sweep_hnsw`
的 pending-rebuild 分支；阈值语义复用
`src/storage/index_lifecycle/mod.rs::pending_warrants_rebuild`，
不改数据结构、不新增配置。

机制：在现有"装载窗口整体跳过"（`is_bulk_loading → continue`）之外，
对非 bulk 摄入加一条"攒够一段再重建"门：读既有
`store.index_info().built_at_live_count`，若
`count - built_at < segment_slots` 则跳过本次 `schedule_build`
（`drain_pending_hnsw` 的每 tick 增量排空照常，保证可见性；终态由显式
`optimize`/`build_index` 收敛，与现有 bulk 语义一致）。
语义等价于 qdrant indexing_threshold 的"攒批建图"那一半，只是不关写入。

验收：同口径非 bulk hnsw 插入总时间下降；插入期 `hnsw_builds` 计数下降；
最终三档 ef 曲线与 recall 对齐后不变；显式 optimize 后结果与逐批插入一致；
bulk 窗口行为逐字节不变（门只在非 bulk 路径生效）。

回退：删除该门即回旧行为，单函数改动，无状态残留。

## 4. 设计 D2：量化 flat 扫描（标量/二进制遍历＋权威重排）

目标：动 flat 15ms 地板的唯一结构手段——降字节（u8 4 倍，binary 32 倍），
终排仍用权威向量，召回对齐后比较。

位置（只改原有模块，不新增搜索实现）：`src/storage/search/exact.rs::search_exact`
加量化门，复用 `src/storage/quant.rs`（`encode_query`、`is_ready`、
`bytes_per_vector`）、`ann.rs` 的 oversample 默认值与 `rescore_exact`、
`finish_scored`。量化文件是按段的（`quant_seg_*`），`build_quantization`
可独立调用（C ABI 有 `simvec_build_quantization`），flat 集合达到就绪态
不需要 ANN 层级。

机制：量化就绪且查询未要求精确（复用 `quant_params.ignore/exact` 既有语义，
默认关闭路径逐字节不变）时——一次 `encode_query`；有码槽走码距循环取
top-(K×oversample)（oversample 沿用 Scalar 2 / Binary 4 / Product 3，
查询可覆写）；无码槽（尾部/pending）走精确距离回退，保证覆盖全集；
随后复用既有 `rescore_exact` 终排。过滤查询沿用现有位图＋`matches` 先行，
量化只打分不改变过滤语义。

验收：scalar 档召回不低于 0.999（binary 按位宽列档如实记录，不承诺阈值），
p50 下降以实测为准（不预设数字）；无量化配置的集合行为逐字节不变；
损坏/未就绪量化自动降级（既有 `is_ready` 门）；`naive` 1e-4 对齐门槛不变
（码距只定序）。

回退：删除该门即回精确扫描；量化损坏走既有 `CorruptData`/丢弃重建路径。

## 5. 设计 M1：漂移二次分解（测量设计，不带优化改动）

目标：把 G3 的约 130ms/batch 线性漂移定位到"向量写/键追加/载荷写/索引登记"
四段之一，或证伪为内存压力，为压降立项提供唯一赢家。

手段（只加只读计时，沿用本次 metrics 直方图＋快照＋C ABI＋Python 探针模式，
不动日志/刷盘/提交/搜索语义）：在 `apply_upsert_locked` 内对四段分别计时
并入新直方图；Python 侧沿用 `measure_splits.py` 逐批采样＋负载对照。

判定表（唯一出口）：某段斜率占漂移 50% 以上→对该段立项压降设计，其余方向关闭；
四段皆平→漂移在 records 之外（内存/页缓存），转 perf 级画像或接受，不再扩计时点。

## 6. 实施顺序与门槛

M1 与 D2 可并行（不同模块：store_write 计时 vs exact.rs 接线；D2 动字节数，
与漂移站点无关）。D1 可先行（触发条件已实测，不依赖 M1）。
D2 合入前必须先有量化召回基线（scalar/binary 各一档全量，recall 对齐）。
三者各自独立回退，任一验收失败不阻塞其他。

正确性门槛（任一违反即回退）：分数契约、`naive` 1e-4、单提交点与刷盘顺序、
`flock` 单写者、文件版本恒 1、CLI 公开 API、`wasm` 门控；毒化语义与故障矩阵保持通过。
