# 查询范数缓存对照与基线决策归档（2026-12-05）

> 输入：`src/distance.rs` 的 `query_norm_for_search` 常返空现状、
> `vec-bench/results-devs/norm-bench.log` 的单线程对照、
> `docs/archive/r2-query-segment-profile-20261203.md` 的端到端分时、
> `docs/plan/ref-based-bottleneck-improvement-design.md` 的参照结论。
> 本文件只记对照事实、基线数字与保持关闭的决策，不重写已归档数字。

## 1. 现状

查询范数缓存的基础设施完整但未接线：`cosine_query_norm`、
各内核的 `distance_cosine_with_query_norm` 分支、
`VectorAccess::distance_to_with_query_norm` 覆盖全部保留，
并由 `test_cosine_with_query_norm_agrees_with_naive` 锁定
与 `naive` 在容差内一致、零向量语义不变；但
`query_norm_for_search` 对一切度量返空，各搜索入口
（精确扫描、HNSW/IVF 候选、量化重排、收尾）实际全部走
原 dispatch。缓存分支有测试、无线上流量，不存在正确性问题。

## 2. 与 pgvector、qdrant 的对照

* pgvector 在写入与查询各归一化一次：入库经 `HnswNormValue`
  落归一化拷贝（`ref/pgvector/src/hnswutils.c` 入索引值成形段），
  查询在扫描入口归一化一次（`ref/pgvector/src/hnswscan.c`
  取值段），热循环只付点积（`vector.c` 内积核）；
  零范数直接拒绝索引。代价是索引内一份归一化拷贝。
* qdrant 在写入与查询各预处理一次：`CosineMetric::preprocess`
  按指令集分路实现，`is_length_zero_or_normalized`
 （`lib/segment/src/spaces/tools.rs`，零或近归一直接返回，
  多次预处理稳定）保证幂等；查询在 scorer 构造时预处理一次，
  入库在向量预处理段完成；热循环只做点积。
* simvec 受单份权威拷贝约束，只能缓存查询侧范数标量，
  每候选仍付候选侧范数。即便接线，省去的也只是余弦数学中
  约三分之一的查询范数累加，而端到端分时证明该部分只占小头：
  无回包时 S2 占约 99% 且 k10 到 k100 纹丝不动，宽度斜率近零。

## 3. 基线指标

* 距离内核对照（`norm-bench.log`，单线程 1536 维 10k）：
  未缓存 4586 us，缓存 4580 us，提升约 0.1%，
  缓存与非缓存最大差 1.19e-7。远低于计划 10% 合入门限。
* 端到端分时（R2，flat，200 查询 p50）：S1 约 0.03ms，
  S2 约 15.3ms，S3 约 0.06-0.18ms，S4 约 0.01ms；
  查询侧 JSON 编码固定约 1ms（原生指针路径无此开销）。
* 三后端基线（`vec-bench-retest-results-20261201.md` §2，
  k100，100 查询）：qdrant 服务端 p50 11.0ms recall 0.9932，
  pgvector 并行 p50 14.4ms recall 0.9867，
  simvec hnsw p50 36-46ms recall 1.0（flat 精确最新约 17.6ms）。

## 4. 决策

* 查询范数缓存保持关闭：`query_norm_for_search` 继续返空，
  不改距离内核分发、不动存储格式、不改零向量语义
 （当前零向量距离 1/分数 0，不断言拒绝）。
* 接线方式已预埋：各调用点经该 helper 取范数，
  达门限时逐点改一行即可切到 `Some` 分支，无需新模块。
* 重启评估的触发条件：同机可复现超 10% 端到端收益，
  且只认本机相对比较，不跨机器；`QUICK` 冒烟不进结论。
* 不在本决策内跟进：归一化双存（需架构与格式版本评审）、
  存储侧预处理（与单拷贝语义冲突）、qdrant 集群能力与
  pgvector 堆会话机制。

## 5. 复测（2026-12-05，devs）

* 同步基线：本地 `498e218` 含未提交改动（精确扫描快照透传、
  段循环访问器外提、批量入口 `chunks_exact` 化）全量同步，
  暖 `target/` 保留，`cargo build --release --features c_api`
  一次通过（25s），`cargo test -p simvec` 26 组全绿。
* 小数据集冒烟（flat，2000/10，k10）：插入 3.1s（646 vec/s），
  p50 0.38ms，recall 0.03 系子集口径 artifact，只看完成性。
* 全量 flat（50k×1536，bulk-load batch 5000，100 查询，k10）：
  插入 57.1s（876 vec/s），优化约 0s，p50 15.7ms，
  recall 均值/最小值 1.0/1.0。R1 精确召回修复在新代码下成立；
  查询范数 helper 仍返空，0.1% 结论未被推翻，关闭决策维持。
  原始 JSON 见 `vec-bench/results-devs/` 同名 `20261205` 文件。
