# vec-bench 复测实测归档（openai_small_50k，2026-12-01）

> 来源：`docs/plan/vec-bench-retest-plan.md` 原 §3 与 §6 在 devs 的实测记录。
> 计划本文只保留方案与矩阵定义，数字归档于此，不再回写计划文档。
> 口径：`openai_small_50k（50k×1536，cosine，k=100）`，`simvec` 为 release so，
> `qdrant` 为本地嵌入与自建服务端 scratch 实例，`pgvector` 为自建 PG 14.25 + vector 0.8.1。
> 数字只用于本机相对比较（曲线斜率、加速比），不跨机器。
> 原始 JSON 见 `vec-bench/results-devs/` 同名文件。

## 1. 冒烟（子集，`--max-train 2000 --max-queries 10`，k=100）

子集 recall 恒为 0.034（真值含子集外 id，三后端一致），只看完成性。状态：6/6 通过。

| 后端 | 参数 | 插入 | 构建 | recall | p50 | 结果文件 |
|---|---|---|---|---|---|---|
| simvec | flat | 5.0 s | 0.0 s | 0.034 | 0.7 ms | `simvec-openai_small_50k-20261201-093214.json`（inserted 2000，num_queries 10） |
| simvec | hnsw + ef64 | 5.3 s | 1.4 s | 0.034 | 2.3 ms | `simvec-openai_small_50k-20261201-093223.json`（inserted 2000，num_queries 10） |
| qdrant 本地 | 默认 | 289.3 s（再次确认 7 vec/s 量级） | 0.1 s | 0.034 | 20.8 ms | `qdrant-openai_small_50k-20261201-095102.json` |
| qdrant 服务端 | m8/ec32 + ef32 | 4.4 s（为本地 65 倍，mode 落盘） | 10.1 s | 0.034 | 7.0 ms | `qdrant-openai_small_50k-20261201-095140.json` |
| pgvector | 默认 | 0.7 s | 1.3 s | 0.034 | 7.9 ms | `pgvector-openai_small_50k-20261201-095204.json` |
| pgvector | workers 旋钮 | 0.7 s（SET 路径无报错） | 1.3 s | 0.034 | 8.8 ms | `pgvector-openai_small_50k-20261201-095208.json` |

## 2. 全量（openai 50k，`--max-queries 100`，已有不重跑 + 新增）

已有（代码未动路径上继续有效）：simvec flat、simvec hnsw+ef128、pgvector 默认、pgvector m32/ec200。

| 后端 | 参数 | 插入 | 构建 | recall | p50 | 结果文件 |
|---|---|---|---|---|---|---|
| simvec flat | 默认（20 查询） | 230.8 s（225 vec/s） | 4.3 s | 0.981 | 37.8 ms | `simvec-openai_small_50k-20261201-053707.json`（num_queries 20） |
| simvec flat | ef128（20 查询，逐位一致，排除查询口差异） | 371.3 s | 4.3 s | 0.981 | 35.9 ms | `simvec-openai_small_50k-20261201-054906.json`（num_queries 20） |
| simvec hnsw | 默认 + ef128（20 查询） | 245.9 s | 73.3 s | 1.0 | 45.6 ms | `simvec-openai_small_50k-20261201-054240.json`（num_queries 20） |
| simvec hnsw | ef256（100 查询，新增曲线第三点） | 374.8 s | 72.6 s | 1.0 | 55.6 ms | `simvec-openai_small_50k-20261201-100028.json`（num_queries 100） |
| pgvector | 默认（20 查询） | 13.0 s（3844 vec/s） | 282.1 s | 0.993 | 15.8 ms | `pgvector-openai_small_50k-20261201-081537.json`（num_queries 20） |
| pgvector | m32/ec200（20 查询） | 13.4 s | 1195.2 s | 0.9985 | 23.6 ms | `pgvector-openai_small_50k-20261201-083600.json`（num_queries 20） |
| pgvector | 默认 + workers（1GB/4，100 查询，新增构建加速验证） | 12.2 s | 63.7 s | 0.9867 | 14.4 ms | `pgvector-openai_small_50k-20261201-100150.json`（num_queries 100） |
| qdrant 本地 | 默认精确（20 查询，不再跑全量） | 7104.7 s（7 vec/s） | 0.2 s | 1.0 | 392.7 ms | `qdrant-openai_small_50k-20261201-074827.json`（num_queries 20） |
| qdrant 服务端 | 默认 + ef128（100 查询，新增服务端真实曲线起点） | 64.6 s（774 vec/s，为本地 110 倍） | 25.2 s | 0.9932 | 11.0 ms | `qdrant-openai_small_50k-20261201-100327.json`（num_queries 100） |

结论（归档时点判断，后续优化以此为基线对比）：

- simvec ef128→ef256：p50 46 ms→56 ms，recall 保持 1.0，曲线平坦，符合瓶颈分析“此规模下遍历非主导”的判断。
- pgvector workers 旋钮：构建 282 s→64 s（4.4 倍），recall 0.993→0.9867 略降（并行建图质量差异，100 查询下统计更稳），时间换召回的斜率成立。
- qdrant 服务端确认可用：插入为本地模式 110 倍，查询 p50 11 ms 全场最低；本地模式不再用于全量。
- 待跟进：simvec flat 0.981 对 qdrant 精确 1.0 的差值指向 simvec 侧 exact/score 路径，另立引擎问题跟踪，不属 harness 范畴。
