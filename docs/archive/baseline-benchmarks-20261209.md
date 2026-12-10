# 基线数据归档（2026-12-09）

> 本文档是唯一的基线数字页：所有结论引用这里的表，不引用已删除的轮次文档。
> 口径定义见《统计口径差异归档》；原始 JSON 在 `vec-bench/results-devs/` 下对应目录。
> 绝对值只在同机相邻轮次内可比，不跨机器、不跨日期排精确名次；跨轮只看比值结构。

## 1. 50k 全量（openai_small_50k，1536 维，cosine，k=100）

### 1.1 12-06 可用 band（多轮 pooled，追 band 不追单点）

| 后端 | 插入 | 构建 | 查询 p50 | 召回 |
|---|---|---|---|---|
| simvec flat bulk5000 | 500~800 vec/s（中位约 670） | ~0s | 13~19ms | 全 1.0 |
| simvec hnsw 并行 4 | 170~265 vec/s | 21~27s | 35~48ms | 0.996~0.998 |
| simvec hnsw 默认串行 | ~265 vec/s | 72s | ef128 约 35ms | 1.0 |
| simvec hnsw m32/ec200 | ~183 vec/s | 292s | ef128 约 44ms | 1.0（不推荐档） |
| qdrant server ef128 | 635~773 vec/s | ~20s | 9.5~11.1ms | 0.9941~0.9945 |
| pgvector 并行 | 4000~5100 vec/s | 64~77s | 14.4~14.9ms | 0.9885~0.9886 |

12-06 中位数（同 session）：simvec flat 约 581/s、p50 约 14.0（回向量约 21.8）；
hnsw 并行约 197/s、46.0/0.9976；qdrant 635/s、11.1/0.9945；pgvector 5035/s、15.0/0.9886。

### 1.2 12-08 同窗五档背靠背

| 后端 | 插入 | 构建 | p50 / 召回 |
|---|---|---|---|
| simvec flat packed | 1534/s | 0 | 20.35 / 1.0 |
| simvec ef64（json-generic） | 1910/s | 31s | 21.73 / 0.9979 |
| simvec ef128（json-generic） | 2005/s | 31s | 22.98 / 0.9974 |
| qdrant server ef128 | 842/s | 25s | 10.98 / 0.9934 |
| pgvector ef256 | 4852/s | 259s | 14.34 / 0.9864（干净重跑） |

qdrant 同插入 ef 曲线（exact 23.86/1.0；ef32 8.12/0.9567；ef64 8.60/0.9757；
ef128 9.35/0.9927；ef256 四重复 13.5~14.6/0.999）。pgvector 污染轮
（构建 360s、p95 272ms，系第三方大构建打满盒子）已作废，见 §4。

### 1.3 分组前后（A = 段宽 16MB，B = 分组图 K=8）

| 轮 | flat p50 | ef32~128 p50 | ef128 召回 | 构建 |
|---|---|---|---|---|
| 改前 preAB | ~17~20 | 20.80/20.64/20.66/20.72/22.26 | 0.99997 | 121s |
| A-only | 18.78 | 19.42/20.40/20.25/20.23/22.00 | 0.99985 | 153s（+26%） |
| A+B | 14.58 | 6.55/6.08/5.87/5.85/6.84 | 0.99179 | 258~269s（约 2.1x） |
| A+B 高档 | — | ef256 8.83/0.99818，ef512 12.87/0.99966，ef1024 17.80/0.99995 | — | — |

分组把召回曲线右移（同 ef 召回 0.9997→0.987，约 4x ef 换回同召回），
比较必须召回对齐：simvec ef128 6.84/0.9918 对 qdrant ef128 9.35/0.9927。
A-only 证明段宽对 flat 中性（构建 +26%，查询不变）。
50k 构建时间是 simvec 唯一已知落后项（258s 对 qdrant 20~25s），待新鲜对照，见 plan。

## 2. 小集（synth_clusters_5k，500 簇×10，1536 维，cosine，k=10，召回全 1.0）

| | simvec flat | simvec HNSW ef32→128 | qdrant exact | qdrant HNSW ef32→128 |
|---|---|---|---|---|
| p50 | 1.94（usable 轮；双峰窗 1.07/3.45/3.05；pinned 2.32/2.13/2.12） | 2.61/2.72/3.04/3.83/3.57 | 7.54（usable 0.028） | 7.73/7.88/7.68/8.18/8.08 |
| verdict | 混合（门正确拦截双峰） | 4/5 usable | usable | 5/5 usable |

写入：simvec 约 4100/s，ready flat 1.14s / HNSW 10.4s；qdrant server
约 796/s，ready flat 11.4s（含 exact 上无意义的 optimize 等 GREEN，
属对方 harness 开销）/ HNSW 11.5s。判定：查询 simvec 领先约 2.5~4x，
写入约 5x，构建 5k 打平。
qdrant local 模式病态（插入 11/s、查询 58ms、verdict 仍 usable）只证模式错配，
不可比。

insert_profile 在 synth 上：batch100 FFI 33.44 vs 地板 29.52（1.13x，
无 checkpoint 的小集几乎贴地板）；batch1000 FFI 133.0（p95 316，小样本尾）。
TRI（50k，batch100）：bulk 82ms 对 no-bulk 176ms（2.1x）；地板会话间漂移 25~63ms。

## 3. 微观税与地板

客户端编码（每 1000×1536，devs）：simvec raw 约 0；tolist 约 57ms；
JSON 字典约 947ms（旧路径，已清零）；qdrant Batch 约 104ms（约一成）；
pgvector Vector 约 2ms（COPY 本体在服务端，COPY 约 4300/s）。
查询通道：tolist+dumps 整查询字典 p50 约 0.91ms（31KB）；双方 HNSW
各付约 1ms json-generic 税；simvec packed flat 免税；qdrant server 另有 HTTP。
WAL 微观：磁盘 33.3ms 对 tmpfs 2.33ms（每 100×600KB 同步批）；
task-clock 0.096（约 90% 睡回写）。FFI 整块：records 约 94%、flush 约 4%、
queue/编码可忽略；顺序写无积压。

## 4. 作废数（不再引用）

12-05 日内漂移读数（452→764→876）；pgvector 污染轮（构建 360s、p95 272ms）；
拥塞窗内一切数字（qdrant-local 58ms/11/s、TRI simvec flat 24.5ms 通胀）；
12-01/12-02 截断冒烟（recall 0.034 系子集 artifact，记 smoke-only）；
qdrant 本地全量（7 vec/s，形态被 server 替代）；ef256 以下单点锚点比较
（sweep 修好前的旧缺陷，须用曲线）。

## 5. 原始文件索引

`followup-20261206/`（band 与门触发）、`followup-20261207/`
（并行探测）、`followup-20261208/`（sweep）、`followup-20261208-full/`
（五档背靠背）、`followup-20261208-qsweep/`（qdrant ef256×4）、
`followup-verify-tailgraph/`（尾图 + 干净 pgvector）、`AB-20261208/`
（分组前后 + insert-profile）、`synth5k-20261209/`（小集双边 + pinned +
insert-profile-synth）、`TRI-20261209/`（insert 三角验证）、
`wal-probe-20261209/`（WAL 微观）。
