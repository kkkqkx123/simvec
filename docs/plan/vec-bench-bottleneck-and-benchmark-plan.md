# vec-bench 查询性能瓶颈分析与待补基准

> 数据来源：devs 实测（openai_small_50k，50k×1536，cosine，k=100，20 查询），
> simvec 为 release so，qdrant 为本地嵌入 1.12 客户端，pgvector 为自建
> PG 14.25 + vector 0.8.1。数字只用于定位瓶颈，不跨机器比较。

## 1. 实测对照表

| 后端 | 插入 | 构建 | 查询 p50 | recall |
|---|---|---|---|---|
| simvec flat | 222 s（225 vec/s） | 4 s | 36 ms | 0.981 |
| simvec hnsw 默认 + ef128 | 246 s | 73 s | 46 ms | 1.0 |
| qdrant 本地（精确扫描） | 7105 s（7 vec/s） | 0.2 s | 393 ms | 1.0 |
| pgvector hnsw 默认 | 13 s（3844 vec/s） | 282 s | 16 ms | 0.993 |
| pgvector hnsw m32/ec200 | 13 s | 1195 s | 24 ms | 0.9985 |

查询开销分解（simvec，同一 flat 集合，release）：

| 查询形态 | p50 | 说明 |
|---|---|---|
| legacy，k=10 | 22.4 ms | 固定开销基线 |
| legacy，k=100 | 31.9 ms | 结果宽度 +90 命中 ≈ +9.5 ms（约 0.1 ms/命中） |
| 通用查询，k=100，有/无 payload | 32.9 ms | 无载荷时 payload 开关无差别 |
| 通用查询，k=100，附带向量 | 58.7 ms | 回包 2 MiB，序列化占优 |

客户端编码可忽略：单查询 JSON 编码 0.9 ms，`tolist` 0.03 ms。

## 2. 瓶颈结论（按一次完整运行的墙钟占比排序）

1. **插入路径是三后端共同的最大墙钟消耗。** qdrant 本地模式 7 vec/s
  （`wait=True` 逐批 fsync）最极端，一次 50k 写入约 2 小时；
   simvec 约 225 vec/s，瓶颈在 Python 侧逐点字典与 `tolist` 转换加
   每批 JSON 过 FFI，引擎 apply 本身不是主导；
   pgvector 的二进制 COPY（3844 vec/s）证明批量二进制路径快一个量级。
2. **simvec 查询的固定开销主导，ANN 遍历不是。** 精确扫描 50k×1536 的
   纯距离计算只需数毫秒，实测 k=10 也要 22 ms，差值落在逐查询固定工作
   （在线归一化、过滤规划、FFI 往返与结果物化）；hnsw 只比 flat 多约
   10 ms。在此规模下调 ef 对延迟影响小，调 k 与回包内容影响更大；
   规模再大一个量级后遍历占比才会反超，届时需重测。
3. **qdrant 本地模式查询慢一个量级**（393 ms 对 simvec 32 ms），精确扫描
   下嵌入式分段 machinery 开销显著；本地模式只适合功能冒烟，
   性能结论必须走服务端模式。
4. **pgvector 构建时间换召回的斜率最陡。** 默认 282 s 得 0.993，
   m32/ec200 花 1195 s 只换到 0.9985；构建并发（`max_parallel_workers`、
   `maintenance_work_mem`）尚未启用，是明确的后续旋钮。
5. 跨后端 recall 口径注意：simvec flat 0.981 对 qdrant 精确 1.0，
   差值在 simvec 侧 exact/score 路径，已另立引擎问题跟踪，
   不属 harness 范畴（见 recall 对比计划 §8）。

## 3. 需要补充的基准测试（按优先级）

1. **sweep 一次插入多查。** 当前每条曲线点都重走插入（simvec 约 4 分钟，
   qdrant 约 2 小时），recall-latency 曲线不可行。新增 sweep 形态：
   建集合插入一次，对多组查询参数逐档计时，参数组合仍全量落盘。
   这是解锁阶段一目标的前置。
2. **构建时间与资源占用随行。** 每档记录索引构建耗时、数据目录体积、
   服务端常驻内存（`/proc` 口径），否则 recall-latency 曲线缺成本轴。
3. **结果宽度与回包开关正交实验。** k 档（10/100）与 payload/vector
   回显开关进入正式矩阵，上述分解实验已证明它们是延迟主变量。
4. **插入路径分解。** Python 编码与引擎 apply 分开计时，
   评估二进制点编码与更大 batch 的收益；qdrant 侧评估 `wait` 策略。
5. **pgvector 构建并发。** `max_parallel_workers` 与 work_mem 档位，
   目标是把 282 s/1195 s 降下来。
6. **qdrant 服务端真实曲线。** server 模式已跑通，补 openai 全量
   hnsw_ef 扫 sweep，与本地模式分开展示。
7. **后续（能力就绪后）：** 过滤检索、量化档、并发查询 QPS、
   检查点期间写入、ivfflat probes sweep。

## 4. 非目标

- 跨机器数字比较；本文件数字仅用于瓶颈定位。
- 在本 harness 内修 simvec exact/score 差值；只记录、不展开。
