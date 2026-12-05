# 跟进验证结论（2026-12-06，定稿版）

> 本文档为运行记录定稿：数据与初版一致，结论以 `docs/plan/gap-closure-design.md`
> 为准（差距机理、改进项与 ref 对照设计见该文 §0–§6）。
> 口径：`openai_small_50k`，devs 同机；simvec 全量 1000 查询。
> 原始数据：`vec-bench/results-devs/followup-20261206/`。

## 可用 band（多轮 pooled，不追单点）

| 后端 | 插入 | 构建 | 查询 p50（k100） | 召回 |
| --- | --- | --- | --- | --- |
| simvec flat bulk5000 | 500–800 vec/s（中位约 670） | ~0s | 13–19ms | 全 1.0 |
| simvec hnsw 并行4 | 170–265 vec/s | 21–27s | 35–48ms | 0.996–0.998 |
| simvec hnsw 默认串行 | ~265 vec/s | 72s | ef128 约 35ms | 1.0 |
| simvec hnsw m32/ec200 | ~183 vec/s | 292s | ef128 约 44ms | 1.0 |
| qdrant 服务端 ef128 | 635–773 vec/s | ~20s | 9.5–11.1ms | 0.9941–0.9945 |
| pgvector 并行 | 4000–5100 vec/s | 64–77s | 14.4–14.9ms | 0.9885–0.9886 |

结构与 12-05 锚点无一反例。回包 packed 斜率四次复现 0.076–0.086/命中，
召回恒 1.0；HNSW 曲线 ef40 即召回饱和。

## 门 verdict（§0，已关闭）

`--repeat 3`＋spread 门四次触发（flat 0.33–0.45、hnsw 0.44、pgvector 插入 0.26），
qdrant 一次 `usable`（0.108）。门保留为常设口径；12-05 的打平/收窄读数作废。

## 分解 verdict（对应设计文档）

- 写入：主导段 record-apply 约 94%（flush 约 4%、queue≈0、编码约 0.01%），份额恒定。
  压降未做——对应 `gap-closure-design.md` §5 M1（漂移二次分解先行）。
- 查询：scan 占 S2 约 99%，地板成立，无靶。对应 §1 关门项。
- 回包：packed 默认已合入，斜率＋召回成立。关闭。
- 构建：并行≈qdrant≪pgvector。关闭（m32/ec200 记不推荐档）。
- 超时根因修复（进展水位）：修前三档 100% abort，修后全跑完；
  单元 13/13、全量 lib 529 全绿。行为改变仅"慢完成代替 abort"，不算性能改进。

## 后续（只认触发器，不再烧机器）

headline 可用中位数、漂移站点隔离、压降立项——全部等待安静窗口
（1 分钟 load 持续 <3）或 M1 判定表输出。触发前不做任何改动。
qdrant/pgvector 不重跑；新模块/第二套实现/阈值掩盖按政策永久排除。
