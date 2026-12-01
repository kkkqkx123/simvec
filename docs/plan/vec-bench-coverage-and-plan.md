# vec-bench 三后端覆盖度分析与补齐方案

> 基线：HEAD 的 `vec-bench/`（dense 单空间评测：插入吞吐、查询延迟、召回率）。
> 对照：`ref/VectorDBBench` 的 `qdrant_local` / `pgvector` 客户端与数据集注册表（只读对照，不运行对照基准）。
> 约束：公共分数越高越好，内部距离越低越好；评测口径三后端一致；devs 无外网，
> 新增数据集必须可离线同步（见 `docs/dev/devs-sync-and-remote-build.md`）。

## 1. 现状审计

### 1.1 三后端实际支持情况

| 维度 | simvec | qdrant | pgvector |
|---|---|---|---|
| 运行形态 | 经 Python 绑定直调本地引擎 | `qdrant-client` 本地嵌入模式 | 经 `psycopg` 连远端 PG，需 `vector` 扩展 |
| 集合类型 | 单空间 dense，写死 `Hnsw` 默认配置 | 单向量 dense，建集合时不传 `hnsw_config`（全默认） | 单表 `vector(dim)`，`HNSW` 写死无参 |
| 建索引参数 | 不可配（`m`、`ef_construct` 取引擎默认） | 不可配（`m`、`ef_construct`、`on_disk` 全默认） | 不可配（`m`、`ef_construction` 全默认） |
| 查索引参数 | 不可配（`ef_search` 取集合默认） | 写死 `hnsw_ef=256` | 写死 `ef_search=256` |
| 量化 | 不支持 | 不支持 | 不支持（含 `halfvec` / `bit` 及重排） |
| 过滤 / 载荷 | 不支持（绑定层虽有 `query_filter`，评测未用） | 不支持 | 不支持 |
| 具名 / 多 / 稀疏向量 | 不支持（绑定层已有 `search_named` / `search_sparse` / `update_named_vectors`，评测未用） | 不支持 | PG 原生无对应能力，不列入 |
| 插入口径 | `upsert_batch` 整批，与对照一致 | 批量 100，期间 `indexing_threshold=0`，插完恢复，与对照一致 | 写 `_new` 临时表、建索引后改名替换，与对照思路一致 |

结论：三后端当前都是“单 dense 空间、固定索引参数”的最小可用形态。
`README` 写明“同一数据集、同一 k 下，对每个后端跑 2–3 档索引参数画
recall-latency 曲线”，但 CLI 没有任何传参入口，结果 JSON 也不记录参数——
文档承诺的能力实际不可用，这是第一缺口。

### 1.2 数据集现状

已注册 5 个，均为 dense：`cohere_small_100k` / `cohere_medium_1m` /
`cohere_large_10m`（768 维 cosine）、`gist_small_100k` / `gist_medium_1m`
（960 维 L2）。下载器按远端与本地文件大小幂等续传，目录命名与对照一致，
两边可共用缓存。缺失：低维（SIFT 128 维）、高维（OpenAI 1536 维）、
小规模快速档（OpenAI 50k），以及全部过滤 / 稀疏 / 多向量形态。

### 1.3 评测口径现状

记录插入吞吐、索引构建耗时、召回均值与最小值、延迟分位数。
缺失：查询 QPS、索引参数落盘（结果不可复现参数组合）、常驻内存与磁盘占用、
多次重复取中位数。`backend_kwargs` 透传机制已预留但只有 `dsn` 在用，
`simvec` / `qdrant` 静默忽略多余参数。

## 2. 是否需要支持指定算法

需要，这是评测的核心用途，分三层：

- 建索引参数：simvec 的 `m` / `ef_construct` / `full_scan_threshold`、
  `IVF`（`lists`）与 `Flat` 基线；qdrant 的 `m` / `ef_construct` / `on_disk`；
  pgvector 的 `m` / `ef_construction`，以及 `IVFFlat`（`lists` / `probes`）。
  没有这一层，recall-latency 曲线画不出，三后端对比只能停留在默认配置。
- 查索引参数：三后端的 `ef_search` / `hnsw_ef` 必须可随查询档位变化，
  否则曲线只有一个点。pgvector 走会话级 `SET hnsw.ef_search`，
  其余两端走查询请求字段。
- 量化：simvec 的标量 / 乘积 / 二值量化、qdrant 的标量量化重排、
  pgvector 的 `halfvec` / `bit` 属于第二阶段。先把非量化曲线跑通，
  再加量化档位，避免一次引入太多变量。

服务端形态（连 devs 上已有的 Qdrant 服务）属于可选：本地嵌入模式已能回答
引擎对比问题，服务端模式回答的是部署形态问题。列为第三阶段，不阻塞前两阶段。

## 3. 是否需要支持高级向量特性

按“绑定就绪度 × 数据集可得性 × 对照可比性”排序：

- 过滤检索：simvec 与 qdrant 绑定层均已就绪，pgvector 对照支持两类标量过滤；
  数据集侧 Cohere / OpenAI / BioASQ / LAION 在镜像上有配套标量标签文件。
  但当前下载器只取三件套（train / test / neighbors），标签文件需扩展下载清单，
  且查询口需新增过滤构造。列为第四阶段。
- 稀疏向量：simvec 绑定层已有 `search_sparse`，qdrant 服务端支持稀疏；
  但镜像上没有现成同格式稀疏数据集，需自研合成发生器（词频分布可控、
  真值自算、离线可用）先行，真实数据集（如带稀疏的检索集合）后行。
  合成发生器不依赖外网，适合 devs。列为第四阶段，与过滤检索并列。
- 具名 / 多向量：simvec 存储与部分绑定已就绪，但 qdrant 具名向量与多向量
  （ColBERT 风格）的评测口径在对照中没有现成用例，且多向量点级图按既有
  架构决策未启动。当前只做精确 MaxSim 对比意义有限，列为明确不做项，
  待架构门槛满足后另立项。

## 4. 是否需要引入测试数据集

需要，但以“镜像三件套齐全”为硬门槛。实测 `sift_*` / `glove_*` 无
`neighbors.parquet`，无法计算召回，不引入；最终只新增一个：

| 候选 | 维度 / 距离 | 规模 | 结论 |
|---|---|---|---|
| `openai_small_50k` | 1536 / cosine | 5 万 | 已注册：三件套齐全，高维小规模冒烟档 |
| `sift_small_500k` | 128 / L2 | 50 万 | 未注册：镜像缺 `neighbors.parquet` |
| `glove_medium_1m` | 200 / cosine | 100 万 | 未注册：同上 |

三者与现有 5 个同属镜像同目录布局，下载器与 parquet 读取逻辑无需改动，
只需注册表加一行。`bioasq`（1024 维）与 `openai_medium_500k` 可作为备选，
`laion_large_100m` 与各 `large_10m` 档因 devs 磁盘与离线同步成本列为不做
（`cohere_large_10m` 已注册但默认不跑，保持现状）。

## 5. 修改方案

### 阶段一：索引与查询参数化（最高优）

- CLI 新增索引参数与查询参数两组选项（自然语言描述，不在此展开字段名），
  经现有 `backend_kwargs` 透传到各后端构造器；未知参数显式报错，
  不再静默忽略。
- simvec 后端建集合时按参数组装配置：HNSW 档透传 `m` / `ef_construct`，
  新增 IVF 档与 Flat 档；查询时按档设置 `ef_search`。
- qdrant 后端建集合时透传 `m` / `ef_construct` / `on_disk`，
  查询时按档设置 `hnsw_ef`，去掉写死的 256。
- pgvector 后端建索引时透传 `m` / `ef_construction`，
  新增 `IVFFlat` 档（`lists` / `probes`），会话级设置 `ef_search`。
- 结果 JSON 记录完整的建索引参数与查询参数组合，还原 `README` 的承诺。

### 阶段二：同构数据集扩充

- 注册表新增 `openai_small_50k` 一行，目录命名与下载清单逻辑不变。
- `README` 数据集表同步一行并注明 sift/glove 缺真值未注册。
- 本地下载验证后按现有流程打包同步 devs。

### 阶段三：评测口径补齐

- 结果新增查询 QPS、索引构建耗时细分、结果参数回显。
- pgvector 插入改用批量复制接口，消除逐行插入在 1m 档的瓶颈。
- 可选：qdrant 服务端后端（复用 devs 现有服务，见 `docs/dev/`），
  与本地模式共用同一参数口，输出标注运行形态。

### 阶段四：过滤与稀疏（另立小项）

- 下载器支持标量标签文件，查询口支持过滤构造，先覆盖 Cohere 系。
- 自研稀疏合成发生器（分布可控、真值自算），先跑 simvec 精确与剪枝路径对比。
- 真实稀疏数据集与多向量评测仍为不做项，见下节。

## 6. 明确不做项

- LAION 100M（多宽度真值需特判查询文件，下载器与评测循环都要分支）。
- 多向量 recall 对比（点级图门槛未满足，见具名多稀疏剩余计划）。
- `large_10m` 档的默认启用（只保注册可用）。
- 跨机器数字比较；`QUICK=1` 式冒烟数字不进结论。

## 7. 验收

- 同一数据集、同一 k，三后端各跑 2–3 档索引参数，能画出 recall-latency 曲线，
  且结果 JSON 可还原每条曲线的完整参数。
- 新增数据集在本地与 devs 均可离线复跑，目录与对照缓存共用。
- 默认一键命令行为不变：不带新选项时与当前输出口径一致。

## 8. 首轮冒烟结论（devs，openai_small_50k，k=100，20 查询）

| 后端 | 索引 | 查询 | 插入 | 构建 | recall 均值 | p50 |
|---|---|---|---|---|---|---|
| simvec（release so） | flat | 默认 | 231 s | 4 s | 0.981 | 38 ms |
| simvec（release so） | hnsw 默认 | ef_search=128 | 246 s | 73 s | 1.0 | 46 ms |
| simvec（release so） | flat | ef_search=128 | 371 s | 4 s | 0.981 | 36 ms |
| pgvector（devs PG14.25+0.8.1，openai 50k） | hnsw 默认 | ef 256 | 13 s | 282 s | 0.993 | 16 ms |
| pgvector（同左） | hnsw m32/ec200 | ef 256 | 13 s | 1195 s | 0.9985 | 24 ms |
| qdrant（本地嵌入，openai 50k） | 默认（精确扫描） | hnsw_ef 256（本地精确扫描下无效） | 7105 s（7 vec/s，wait=True 逐批 fsync） | 0.2 s | 1.0 | 393 ms |
| qdrant（server，自建 1.15.5 实例，合成 768 维 400 点） | m8/ec32 | hnsw_ef 32 | 0.7 s | 10 s | 1.0 | 7 ms |

待跟进：flat 精确扫描 recall（0.981）低于 hnsw（1.0），两档 flat
（默认查询与 `search_mode.KNN` 查询）结果逐位一致，排除查询口差异；
而 qdrant 本地精确扫描同数据集为 1.0，差值指向 simvec 侧 exact/score
路径，需另立项用小规模确定性数据二分（引擎问题，不属本 harness 范畴）。
pgvector 真实数据 e2e 待 devs 具备 pgvector 服务端后补跑（代码路径已在
本地真库验证：COPY、WITH 参数、会话 SET、改名替换均通过）。
