# simvec 对照 ladybug / neug 的基准与剩余瓶颈分析

> 日期：2026-12-07。只做差距归因，不贴完整代码，不跨机器排名。
> 数据集不同、引擎语义不同，数字只用于本机相对比较与斜率形状对照，
> 不直接排名：`ladybug` / `neug` 为图库 LDBC SNB SF1 导入口径，
> `simvec` 为向量库 `openai_small_50k（50k×1536，cosine）` 口径。

## 1. 对照输入

* 图库侧：devs 同机 `threads=8`，`linkrs/work/sf1-lbug.json` 与
  `sf1-neug.json`，各 `149` 个 COPY 语句，`total_s` 已含全部 DDL 与 COPY。
* 向量侧：`docs/issue/vs-qdrant-pgvector-bottleneck-20261205.md` 的三后端锚点，
  加上本次容量生长收紧后的复测
  `vec-bench/results-devs/followup-20261206/split-write-fixed.json`
  与 `split-query-fixed.json`（`flat bulk`，`batch 1000`，同机交替复测）。
* `ladybug` / `neug` 的查询数字只取 `sf0.1` 算子档的形状对照，
  不与向量 `k100` 比绝对值。

## 2. 图库侧事实

* 导入总量：`ladybug 139.7s`，`neug 246.4s`，COPY 求和分别为
  `138.5s` 与 `246.0s`，DDL 可忽略。`ladybug` 约快 `1.8` 倍。
* 大表差距最稳：`Comment c00/c01/c02` 三档 `ladybug` 为
  `1.8/2.3/2.6s`，`neug` 为 `5.8/6.8/8.7s`，约 `2.5-3.3` 倍；
  `Post` 两档、`LikesComment` 前排同样约 `2-3` 倍。
* 同表漂移两边都有：`CommentHascreator` 去掉首个 DDL 点后，
  `ladybug` 从约 `0.3s` 爬到约 `0.8-1.0s`，`neug` 从约 `1.3s` 爬到
  约 `1.6-1.8s`。文件越大、库越大，单文件 COPY 越慢，与修复前的
  `records` 漂移同形。
* `neug` 日志的直接证据：同一表被反复批量写入时，每次封存都重写整表，
  并明确提示按表攒批 COPY。也就是说增量检查点的代价不是按增量付，
  而是按存量重付一次。这与 `simvec` 收紧前的按批全段检查点同形，
  只是落在了不同的存储分层。
* 查询形状：`sf0.1` 算子档点查约 `0.03-0.3ms`，两跳约 `19.8ms`，
  可变长路径约 `96ms`。结论是单点不贵、展开与连接贵。
  该形状只用来对照 `simvec` 的固定扫描开销，不比绝对值。

## 3. 向量侧现状（容量生长收紧后）

* 写入主导项已经易位。收紧前批 `p50 records` 约 `2980ms`，
  占整批九成以上；收紧后批 `p50 records` 约 `17.8ms`，
  `flush` 约 `128.8ms`，`ffi` 约 `159.1ms`。
  总插入从约 `186 vec/s` 升到约 `1072 vec/s`，
  `hnsw` 档约 `997 vec/s`。漂移从 `450→11082ms` 变为 `555→25ms`，
  后段无生长即平坦，首段偏高是几次放大生长的一次性建段。
* 单次放大的尾部仍在：`max` 约 `16.6s`，`first5` 约 `555ms`。
  均摊后 `p50` 很好看，但按批确认的写入者会看到个别批次毛刺。
* 查询固定开销未动：`k100` 约 `14.8ms`（`scan` 约 `14.5ms`），
  基线约 `13.6ms`，二次复跑回到 `14.8ms`，属同机负载波动。
  对手锚点为 `qdrant 9.5ms`、`pgvector 14.4ms`，结构与
  `12-05` 结论一致（`flat` 约 `1.4-2.1` 倍，`hnsw` 约 `2.6-4` 倍）。
* 构建继续不列为短板：`flat` 无图可建，`hnsw` 并行档与 `qdrant`
  打平、远快于 `pgvector` 默认。回包二进制打包通道已达门槛，
  不再列为瓶颈项。

## 4. 剩余瓶颈排序

1. WAL 落盘为写入侧下一主导。`records` 只剩约 `18ms`，
   `flush` 占整批约八成。组提交已让整批共享一次落盘，
   但每批仍付一次，而批量越大均摊越薄。图库侧的对照是
   `COPY` 按文件封存：文件划分越碎，封存次数越多，
   两边都是划分粒度决定落盘次数。
2. 查询固定扫描为查询侧主导。`k10` 到 `k100` 无回包增量近零，
   说明宽度不是问题，`14ms` 量级是 `50k×1536` 并行距离与堆的
   固定开销加在线归一与键读。图库侧点查便宜、展开贵，
   向量侧则是全量扫描贵、宽度便宜，优化方向都是砍固定部分，
   不是砍宽度斜率。
3. 放大生长的个别毛刺。按批确认口径下 `max` 与 `first5` 仍高，
  原因是 doubling 在早期一次建多段。图库侧首个大表同样最慢
   （`Comment` 首档即峰值），形状一致。后续方向是让建段更平滑，
   而不是回到每批精确生长。
4. 检查点仍是按存量付费，只是频率已对数化。`simvec` 每次生长仍
   检查点全部载荷段，`neug` 每次封存仍重写已存在的同名表。
   两边都已证明攒批有效，下一步都是让存量部分少参与，
   而不是加大单次攒批。

## 5. 明确非瓶颈

* 距离数学、范数缓存、`k` 斜率、构建耗时、召回对齐、无量化行为
  逐字节一致，均维持 `12-05` 判定，不再列项。
* `ladybug` / `neug` 的导入绝对值不直接指导向量批量大小，
  只证明按表攒批与按段攒批同向有效；查询侧点查与多跳数字
  不直接指导向量 `ef` 档位，只证明固定开销与展开开销要分开看。
* 子集冒烟与全量不比较；同数据集同 `k` 比较；一次插入多档查询
  为固定口径；数字不跨机器比大小。

## 6. 证据索引

* 图库导入：`/data/kkkqkx/linkrs/work/sf1-lbug.json`、
  `/data/kkkqkx/linkrs/work/sf1-neug.json`，日志同目录
  `sf1-neug.log`（含全表重写提示），`sf0.1` 算子形状见
  `/data/kkkqkx/linkrs/parity-neug-sf0.1.log`。
* 向量复测：`vec-bench/results-devs/followup-20261206/split-write-fixed.json`
 （`flat 1072 vec/s`，`records 17.8ms`，`555→25ms`），
  `split-query-fixed.json`（`k100 14.8ms`）。
* 历史锚点：`docs/issue/vs-qdrant-pgvector-bottleneck-20261205.md`，
  容量生长收紧见 `docs/plan/records-drift-next-stage-plan.md`。
