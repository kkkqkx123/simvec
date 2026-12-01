# vec-bench 复测计划：服务设置、框架与数据调整

> 基线：`docs/plan/vec-bench-bottleneck-and-benchmark-plan.md` 的实测表
> （openai_small_50k，k=100）。本轮只做加法调整，不改已验证结论；
> 已有全量结果（simvec flat/hnsw、pgvector 默认/m32）在代码未动路径上
> 继续有效，不重跑。

## 1. 数据复盘与调整方向

- qdrant 本地模式插入 7 vec/s（50k 约 2 小时），`wait=True` 逐批 fsync，
  属嵌入式形态固有成本，不是可调参数能解决的。全量改走服务端模式，
  本地模式只保留给子集冒烟。
- simvec 插入 135–225 vec/s，瓶颈在 Python 侧逐点转换；全量可接受，
  冒烟必须走子集，否则一次冒烟也要 4–6 分钟。
- pgvector 插入 3800 vec/s（COPY），构建 282 s/1195 s 是单线程构建；
  新增构建并发旋钮，用全量验证效果。
- 框架缺口：只有 `--max-queries`（截查询），没有训练子集入口，
  冒烟被迫全量插入。补 `--max-train`，结果中记录请求值，
  子集 recall 只看流程与量级，不与全量比较。

## 2. 调整清单

服务设置：

- qdrant 全量改服务端 scratch 实例（独立端口与数据目录，跑后按 PID
  停并删除）；本地模式仅用于子集冒烟。
- pgvector 新增 `maintenance_work_mem` / `max_parallel_maintenance_workers`
  透传（`index_params` 键，建索引前会话 SET），验证构建加速效果。
- simvec 与数据集不做设置调整。

框架：

- 新增 `--max-train N`：训练取前 N 行，结果 JSON 记 `max_train`
 （`null` 表全量）与实际 `inserted`；子集 GT 缺失 id 只影响 recall
  绝对值，冒烟只看完成性。
- 其余口径不变（insert_batch、warmup、k、QPS、参数落盘）。

数据：

- 不新增下载，冒烟与全量都用 `openai_small_50k`，
  冒烟靠 `--max-train 2000 --max-queries 10`。
- `cohere_small_100k` 仍作为备选全量集，本轮不用。

## 3. 冒烟矩阵（子集，先行，全部通过才进全量）

`--max-train 2000 --max-queries 10`，-k 保持 100。子集 recall 恒为
0.034（真值含子集外 id，三后端一致），只看完成性。状态：6/6 通过。

| 后端 | 参数 | 结果 |
|---|---|---|
| simvec | flat | 通过（插入 5 s） |
| simvec | hnsw + ef64 | 通过 |
| qdrant 本地 | 默认 | 通过（插入 289 s，再次确认 7 vec/s 量级） |
| qdrant 服务端 | m8/ec32 + ef32 | 通过（插入 4.4 s，为本地 65 倍，mode 落盘） |
| pgvector | 默认 | 通过（插入 0.7 s） |
| pgvector | workers 旋钮 | 通过（SET 路径无报错） |

## 4. 全量矩阵（openai 50k，`--max-queries 100`）

已有（不重跑）：simvec flat、simvec hnsw+ef128、pgvector 默认、
pgvector m32/ec200。

新增：

| 后端 | 参数 | 目的 |
|---|---|---|
| simvec | hnsw + ef256 | recall 曲线第三点 |
| pgvector | 默认 + workers 旋钮 | 构建加速效果 |
| qdrant 服务端 | 默认 + ef64/128/256（如插入够快则三档，否则单 ef128） | 服务端真实曲线起点 |

qdrant 本地全量不再跑（已有 2 小时参考值，形态上被服务端替代）。

## 5. 验收

- 冒烟 6 项全过才启动全量；任一失败先修后重冒烟。
- 全量结果 `max_train` 为 null，`inserted` 50000，参数落盘齐全。
- 数字只用于本机相对比较（曲线斜率、加速比），不跨机器。

## 6. 全量复测结果（openai 50k，100 查询）

| 后端 | 参数 | 插入 | 构建 | recall | p50 |
|---|---|---|---|---|---|
| simvec | hnsw + ef256 | 375 s | 73 s | 1.0 | 56 ms |
| pgvector | 默认 + workers（1GB/4） | 12 s | 64 s | 0.9867 | 14 ms |
| qdrant 服务端 | 默认 + ef128 | 65 s（774 vec/s，为本地 110 倍） | 25 s | 0.9932 | 11 ms |

结论：

- simvec ef128→ef256：p50 46 ms→56 ms，recall 保持 1.0，曲线平坦，
  符合瓶颈分析“此规模下遍历非主导”的判断。
- pgvector workers 旋钮：构建 282 s→64 s（4.4 倍），recall 0.993→0.9867
  略降（并行建图质量差异，100 查询下统计更稳），时间换召回的斜率成立。
- qdrant 服务端确认可用：插入为本地模式 110 倍，查询 p50 11 ms 全场最低；
  本地模式不再用于全量。
