# 查询与写入剩余差距的总分析与下一节点任务

> 日期：2026-12-08。承接 `hnsw-remaining-validation-plan-20261207.md`、
> `hnsw-parallel-retest-verdict-20261207.md`、
> `double-sync-less-scan-hnsw-design-20261207.md`、
> `vs-qdrant-pgvector-bottleneck-20261205.md`。本轮完成了尾部入图收紧、
> ef 档重定、测试 harness 缺口修复与全量复测；只用自然语言，不贴完整代码；
> 所有改动只收紧原有模块，不新增替代型模块。

## 1. 口径（先固定，再比数字）

同一数据集 `openai_small_50k`（50k×1536，cosine），k100。计时起点三家不对等，
必须先声明再比较：simvec 为进程内调用（含 Python 侧编码与结果解析），qdrant
服务端含 `tolist` 加 HTTP 往返（含 `wait=True` 的服务端确认），pgvector 含 SQL
往返。数字只做本机相邻轮次比较，不跨机器、不跨日期排精确名次；跨轮引用只看
比值结构。召回天然不对档：simvec flat 精确 1.0、simvec hnsw 约 0.997–0.998、
qdrant 约 0.993–0.999（随 ef）、pgvector 约 0.986–0.987。对齐比较必须先对齐
召回，本轮 qdrant/pgvector 后端的 `set_search_params` 缺口已补上，
sweep 可对三家同跑，旧锚点单 ef 单点的不可比缺陷不再存在。

通道差异必须扣除：simvec hnsw 因设置 `ef_search` 被迫走 json-generic 通道，
每查询约 1ms 的 query JSON 编码税（分段探针实测），flat 走 packed 二进制通道
（编码约 0.03ms）。跨通道比较 hnsw 与 flat 时，引擎真实差距比表观再小约 1ms。

## 2. 数据总表

### 2.1 基线锚点（20261205–20261207，devs）

qdrant 服务端 ef128：p50 约 9.5ms，召回约 0.994。pgvector ef256：p50 约
14.4ms，召回约 0.987。simvec flat：p50 约 19.7ms，召回 1.0。simvec hnsw
ef128：p50 约 23.5ms，召回约 0.997。HNSW 专属开销（hnsw−flat）约 3.9ms。

### 2.2 本轮画像（临时 env 门控计数，跑完即删，未进常驻）

10k 子集（9 段）：每查询距离求值约 7300 次、邻接解码约 937 次、合并候选
1684、probe 约 2.9ms、merge 约 0.8ms、finish 约 0.06ms。全量 50k（48 段加
一条尾部）：每查询距离求值约 36k–42k 次、解码约 5000 次、合并候选 5648、
probe 约 10.7–14.5ms、merge 约 0.7–1.0ms、finish 约 0.1ms。段宽由
1536 维按 4MB 目标钳到下限 1024 槽，50k 即约 48 段：总访问量 ≈ 段数 × 整 ef
探测，是单全局图的约 25 倍。probe 占整查询约 86%，距离税与尾部之和不足两成。

### 2.3 ef 档 sweep（同一插入、五档背靠背，差值有效）

全量：ef32/48/64/96/128 召回四位全同 0.9978，p50 为 22.25/22.15/22.00/
23.06/24.14。子集：召回全同 0.2009（子集上限钳制），p50 自 6.81 涨到
8.36（+23%）。结论：ef32 即饱和，ef64→128 纯多付约 1.3–2.1ms 零召回收益。
ef64 定为默认锚点档，ef128 保留为高召回档。

### 2.4 写入客户端编码税（devs 实测，每 1000×1536）

simvec raw 通道（`ascontiguousarray`，实际后端路径）：约 0ms。`tolist`
约 57ms。JSON 字典批约 947ms（旧路径上限约 1000/s，已被 raw 清零）。
qdrant Batch 拼装约 104ms（占其实测单点耗时约一成）。pgvector `Vector`
构造约 2ms（COPY 本体在服务端）。结论：客户端编码已不是任何一家的主导项；
simvec 写入数字是最干净的引擎数字，其约 1900/s 对 pgvector COPY 约
4300/s 是约 2.3x 的真实引擎差距（WAL 双同步结构税）；qdrant 服务端数字含
约一成客户端与 HTTP 税，真实服务端差距比表观更大。

### 2.5 验证轮全量（20261208，同窗口五档背靠背，服务用后即停）

simvec flat：p50 14.42（本轮盒子偏快，跨轮绝对值不比），召回 1.0。
simvec ef64：20.38/0.9969；ef128：18.94/0.9978（ef64 反超 ef128 系轮内负载
漂移，噪声约 ±2ms 淹没 1.3ms 档差；档位优劣以 2.3 节同插入 sweep 为准）。
qdrant exact：23.86/1.0——simvec 扫描底座不慢，flat-vs-flat 为 simvec 占优。
qdrant ef 曲线：32（8.12/0.9567）、64（8.60/0.9757）、128（9.35/0.9927）、
256（约 14.3/0.9990，四重复）。pgvector 干净重跑 14.34/0.9864，与锚点
14.37/0.9871 几乎完全一致（上一轮 359s 构建与 p95 272ms 系第三方大构建
打满盒子的污染数，已作废）。对齐到召回约 0.997：qdrant 约 12ms 对
simvec 约 19ms，剩余约 7ms（约 1.6x）。

## 3. 归因判定

遍历常数桶的子项 resolve 线性扫描已关闭（hnsw−flat 自 3.9ms 收敛到 1ms
量级，单函数改动、故障矩阵全绿）。尾部桶本轮关闭：尾部 exact 残留约
0.8ms/查询，入图后清零（见 §4）。距离税桶关闭：全量 40k 次求值中距离计算
经 32 核并行后墙钟占比小，范数缓存历史增益仅约 0.1%，单拷贝否决维持。
三桶中 probe（访问总量）独占约 86%，但其根因是段数 × 整 ef 的总工作量，
收紧手段只能减常数、不能减量级：判为结构性剩余，不在收紧轮内解决，
转入 §5 队列。本轮之前"统计差异导致"的说法只能解释约 2–3ms，headline
差距是真实引擎差距，此前表述不完整，特此修正。

## 4. 本轮修改与验证

尾部入图（`index_lifecycle/hnsw.rs` 单文件）：`build_hnsw_index` 在完全段
之后补建 `[boundary, next_slot)` 尾部图（`boundary>0` 才建，小集合行为不变），
建后把已覆盖槽位清出 `pending`（并发到达与未发布尾部保留，与 drain 同姿态；
遍历读 live 向量故值新鲜，只有拓扑近似）。`load_hnsw` 重开时加载尾部图文件，
只把未覆盖尾部推入 `pending`；无尾部文件不算损坏（老世代正常态），不污染
fallback 计数。变异路径无需改动：首写冻结段经既有 materialize 通道，覆盖语义
与完全段一致。测试把编码旧设计的断言更新为新语义（建后 pending 为空、
drain 保留 post-build 尾部、全点可查）。harness 补 `set_search_params`
（qdrant 另透传 `exact`）与 pgvector 同名方法。AGENTS 存储布局句同步更新。

验证：`cargo test -p simvec --release --features c_api` 680 通过 0 失败（含
故障矩阵）；召回 ef64 0.9969、ef128 0.9978，与改前 0.9981 噪声内对齐；
建后 pending 为空由单测直接断言；所有基准 JSON 见
`vec-bench/results-devs/followup-verify-tailgraph/` 与
`followup-20261208-qsweep/`。

## 5. 下一节点任务队列

按赢家排序，前项失败不阻塞后项，每项独立回退，合并为尽量少的编译运行，
输出先落盘再读。

其一，建图分组重设计（评审队列，不进收紧轮）：段宽 1024（1536 维被钳到下限）
导致 48 段 × 整 ef，总访问约 40k/查询。候选方向为调大段宽目标或多存储段
共用一张 HNSW 图；任一方向都涉及存储布局、持久化分组、compaction 迁移与
维护水位，需先立设计评审。入口判据即 2.2 节画像数；出口为同召回下每查询
访问量降一个量级且 p50 收敛到 qdrant 同召回档的约 1.2x 内；任一正确性门
（分数契约、naive 1e-4、单提交点、毒化与故障矩阵、召回对齐、无量化集合逐
字节不变）违反即回退。

其二，写路径：单文件 WAL 评审队列维持原案（终点是落盘分位减半可测）；本轮
只交付编码税实测与口径表，不动引擎。可选的轻量复测是批量大小敏感性
（insert-batch 100/1000/5000 的 flat 档），量化每批固定成本。

其三，锚点档切换：ef64 替代 ef128 为默认锚点；此后每轮基准必带 ef 曲线
（sweep 基础设施已修好）与召回对齐声明；flat-vs-flat（qdrant exact）纳入
常态对照，扫描底座回归以此为准。

其四，画像门常态化：把"同 ef 访问数、距离调用数、probe/merge/finish 分段"
做成 env 门控的一次性画像流程（沿用本轮已验证又删除的做法），每次触及检索
路径的大改后跑一轮，不进常驻计时点。

## 6. 证据索引

- `vec-bench/results-devs/followup-20261207/`：改前基线（hnsw-parallel、
  flat-control）与 resolve 轮（hnsw-resolve-o1）。
- `vec-bench/results-devs/followup-20261208/`：ef sweep（子集五档、全量五档、
  flat 对照）。
- `vec-bench/results-devs/followup-20261208-full/`：五档背靠背（simvec 三档、
  qdrant、pgvector）。
- `vec-bench/results-devs/followup-20261208-qsweep/`：qdrant ef256 四重复。
- `vec-bench/results-devs/followup-verify-tailgraph/`：尾部入图验证轮
  （simvec 三档、qdrant exact 加 ef sweep、pgvector 干净重跑）。
- devs 侧构建与测试日志：`build-tailgraph.log`、`test-tailgraph2.log`
 （680 全绿）。
