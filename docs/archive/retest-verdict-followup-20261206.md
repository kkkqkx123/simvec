# 12-05 复测结论后续计划执行记录（2026-12-06，devs）

> 输入：`docs/plan/retest-verdict-followup-plan.md`（§0→§3→§1→§2→§4→§5）。
> 口径：`openai_small_50k（50k×1536，cosine）`，devs（itc）同机；与 12-05 的唯一口径差是查询用全量 1000（12-05 用截断 100/200，截断在新门下记 `smoke-only` 不进结论）。
> 原始 JSON：`vec-bench/results-devs/followup-20261206/`。
> 约束遵守情况：只改原有模块（评测循环/后端/提交队列/写入路径），无新模块、无版本、无第二套实现；qdrant/pgvector 不重跑（已有指标，重跑补偿不了负载差）。

## §0 先修标尺：门已补上，且正常触发

评测循环新增 `--repeat N` 背靠背（默认 1，行为不变）+ `--spread-threshold`（默认 0.15）：
同一配置连跑取中位数，任一跟踪项（`insert_vec_per_s`/`p50`/`p95`/`recall_mean`）
相对极差超限即判 `unusable-spread`（exit 2，数据照存）；混机/混日判 `unusable-mixed`；
截断运行记 `smoke:true` 判 `smoke-only`；结果固定记录 `host`/`started_at_utc`/`date_utc`。

本次门 Mechanically 正确触发三次：simvec flat 六档（0.33–0.45）、simvec hnsw 并行档（0.44）、
pgvector（插入 0.21–0.26，COPY 吞吐本身随机器 I/O 抖）；qdrant 服务端三遍 `usable`（最大 0.108）。
12-05 的 452→764→876 日内漂移放在新门下同样判不可用——此前"收窄/打平"类读数就此作废。

## §3 回包：打包通道成为评测默认，斜率结论成立

simvec 评测后端默认走 `search_vector_packed`（结果记 `"channel": "packed"`）；
载荷回显档走 JSON，`ef_search`/`nprobe` 调参档走通用查询，`{"channel": "json"}` 保留一组对照。
绑定默认行为不动，只改了 `Engine.search_vector` 文档推荐顺序。

- 分段探针（同一次插入，200 查询）：k100 回向量 JSON 40.75ms，打包 21.53ms；
  相对无回包基线的增量为 26.13ms（约 0.26/命中）对 7.08ms（约 0.07/命中），召回全 1.0。
- 评测链路三遍复现：packed 斜率 0.078–0.086/命中（绝对值随负载漂，斜率不动），召回 1.0；
  无回包档 packed 与 JSON 持平（14.0–14.6ms 量级）。
- 验收成立：斜率降到约 0.07/命中量级且召回不变。JSON 通道只作对照保留。

## §1 写入：主导段定位 + 超时根因修复

探针（公开绑定层面，`insert_profile.py`）：batch 5000 下 Python 编码总量约 1ms，
FFI 整块约 5700ms（batch 1000：约 0.7ms 对 3700ms）。编码侧已可排除；
主导段在引擎调用内部（提交队列等待 + WAL 落盘 + 应用回放合在一起的一块）。

三次 HNSW 非 bulk 插入（并行 4、默认串行、m32/ec200）在负载机上**全部以
`commit queue apply timed out` 中止**，flat 与 qdrant/pgvector 不受影响。
根因：writer 等待预算是固定墙钟（30s + 10ms/op，batch 1000 即 40s），
覆盖的是方差无界的工作（fsync 抖动、串行逐点图插入、整机争用）；
注释"超时即 applier 卡死"是误判——合法慢服务同样触发，且触发后 worker 照跑、
写变失败读照 stall，恢复不了任何东西。

修复（只改原有模块）：等待预算改度量**进展**而非墙钟。worker 在取批、WAL 落盘完成、
每 ticket 落定、每 128 个 apply op 处推进水位；waiter 切片等待，水位动就顺延，
连续一整個预算零进展才报超时（错误串不变，C ABI/绑定无感）。死 worker 照样
30s 级失败；调大超时/写侧重试一类掩盖手段按政策排除。

验证：`cargo test -p simvec --lib queue` 13/13（含新增"有进展顺延、零进展超时"用例
与原有 poison/超时用例），零警告；本地小规模 HNSW 非 bulk + flat 烟囱通过；
此前 abort 的三档在修复后的 release 库上**全部跑完**（D 三遍+汇总，G1/G2 曲线档）。

## §2 查询：HNSW 召回-延迟曲线（该规模结论：用 flat）

固定数据集与 k，全量 1000 查询，三档建图 × ef 40/128/256（p50/p95，召回均值，构建耗时，目录体积）：

| 建图档 | 构建 | ef40（p50/召回） | ef128 | ef256 | 目录 |
| --- | --- | --- | --- | --- | --- |
| 默认串行 | 72s | 33.1ms / 1.0 | 35.3ms / 1.0 | 44.7ms / 1.0 | 0.77GB |
| m32/ec200 串行 | 292s | 43.6ms / 1.0 | 44.4ms / 1.0 | 53.6ms / 1.0 | 0.77GB |
| 并行 4（D 中位数） | 约 25s | — | 约 46ms / 0.9976 | — | 0.77GB |

召回在该规模已饱和（ef 40 即 1.0，加 ef 只加延迟）；flat 同口径约 14ms。
结论记为"该规模用 flat"，m32/ec200 的 4 倍构建耗时（292s 对 72s）无延迟或召回回报，
不为 HNSW 加新结构。ANN 投入转向更大规模或量化遍历加权威重排，另立评审。

## §4 构建：维持现状，只补观测

构建耗时、召回均值、目录体积三列已固定记录（缺一视为口径不全）：
hnsw 并行约 21–27s / 0.77GB，默认串行 72s，m32/ec200 292s；
qdrant 服务端约 20s（12-05），pgvector 并行约 64–77s。
默认串行不变，并行档只作可调档位。

## §5 三后端回放（新中位数对 12-05，门 verdict 附后）

| 后端 | 插入 | 查询 p50（k100） | 召回 | 门 |
| --- | --- | --- | --- | --- |
| simvec flat（六档中位数，packed 默认） | 约 581 vec/s | k100 约 14.0ms / 回包约 21.8ms | 全 1.0 | unusable-spread（负载） |
| simvec hnsw 并行 4（中位数） | 约 197 vec/s | 约 46.0ms | 0.9976 | unusable-spread（负载） |
| qdrant 服务端（中位数，可用） | 635 vec/s | 11.1ms | 0.9945 | usable |
| pgvector 并行（中位数） | 5035 vec/s | 15.0ms | 0.9886 | unusable-spread（插入抖） |

12-05 对照：simvec flat 764vec/s/20.1ms，hnsw 262vec/s/37.8ms/0.9964，
qdrant 773vec/s/9.5ms/0.9941，pgvector 4781vec/s/14.4ms/0.9871。
结构未变（写入差约 6–8 倍于 COPY，查询 flat 约 1.3–1.5 倍于对手，hnsw 在该规模慢于 flat）；
绝对值随负载漂，门 verdict 以本次记录为准，不跨日期比大小。

## 明确不做（本轮未启动项）

第二套批量/搜索/建图实现、归一化双存、跨版本读取、引擎内队列/WAL/回放三分的
Rust 侧临时计时（探针已用公开绑定定位到边界，细分计时另立评审）、mmap 化与预分配、
HNSW 新结构、集群/代理/堆表能力。qdrant/pgvector 本轮不重跑。
