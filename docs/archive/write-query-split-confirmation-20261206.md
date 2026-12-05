# 写入三分与查询 S2 内部分解确认记录（2026-12-06，定稿版）

> 本文档为测量记录定稿：数据与初版一致，机理归属与后续设计见
> `docs/plan/gap-closure-design.md`（§0 G2–G4、§5 M1）。
> 原始数据：`vec-bench/results-devs/followup-20261206/split-write.json`、
> `split-write2.json`（逐批序列）、`split-query.json`、负载对照 `load-write2.log`。

## A. FFI 整块份额（batch1000 p50，两次独立运行）

| 档 | encode | FFI 整块 | queue | flush | records | apply_txn 其余 |
| --- | --- | --- | --- | --- | --- | --- |
| flat | 0.23–0.29ms | 3751–5237ms | 0.05ms | 157–173ms | 3537–4999ms | ~50–60ms |
| hnsw 非 bulk | 0.32–0.36ms | 3824–4161ms | 0.05ms | 159–165ms | 3591–3933ms | ~50–60ms |

份额恒定：records 约 94%，flush 约 4%，queue 约 0.001%，编码约 0.01%。
顺序写无积压（`wal_flushes`/txn 比恒 1.0）；flush 斜率约 0。

## B. S2 内部分解（k100 flat，50 查询）

| 档 | 端到端 | scan | merge+sort | finish | search 总量 |
| --- | --- | --- | --- | --- | --- |
| 无回包 | 15.69ms | 15.39ms | 0.01ms | 0.04ms | 15.44ms |
| 回向量 | 23.16ms | 15.99ms | 0.01ms | 0.19ms | 16.03ms |

scan 占 98–99%；回包增量在序列化而非物化（finish 仅 0.19ms）。

## C. 慢写构成（逐批序列）

flat 斜率约 129ms/batch，hnsw 约 144ms/batch（两档基本相等→与图插入无关）；
驼峰与负载尖峰/维护构建重叠窗同向（7796→5223ms 非单调）；
同负载首尾对照（588ms@0–5k 槽 vs 7167ms@45–50k 槽）确认尺寸驱动漂移分量存在。
确切 O(n) 站点未隔离——对应设计文档 M1 判定表，不猜。

## D. 安静中位数

三次 headline 全部 gate-unusable（0.33/0.44/0.26），qdrant 一次 usable。
触发条件：1 分钟 load 持续 <3 的非高峰窗口，只跑 flat 六档＋hnsw 并行档。
