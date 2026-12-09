# 改进与待验证归档（2026-12-09）

> 本文档是唯一的改进台账：已做（带效果）、排除（带理由）、待验证
> （带 plan 指向）。旧 plan 的"修改方案"凡已落地的不再保留过程，只留结论。

## 1. 已做改进与效果

查询：分段 HNSW 并行探测（37.8→23.5ms，-38%，串行税摘除大半）；
尾图补建（尾部 exact 残留约 0.8ms 清零）；段宽 16MB（段数 48→19，
构建 121→153s，中性）；分组图 K=8（扇出 48→3，ef64 20.66→5.87，
ef128 22.26→6.84，同召回 1.2x 内；召回曲线右移见基线 §1.3）；
resolve 线性扫描关闭（hnsw−flat 3.9ms→1ms 量级）；packed 默认通道
（回包斜率 0.26→0.07/命中，约 3.8x）；ef 曲线 + 召回对齐制度；
常驻画像门（SIMVEC_QUERY_PROFILE）。
写入：WAL 单文件（log.bin + 有效窗 + 链式 CRC；锁内截断移出锁，
413→661 vec/s；p50 不动符合预期——单批即一次设备刷盘）；
commit 进展水位超时（合法慢服务不再 abort）；per-batch 目录证明 +
冻结二分合并（目录代价多次→一次）；原生批量入口（+7~20%）；
bulk-load 开关（保留检查点、只压排空与构建）；WAL blob 按段分片回收；
named/kind checkpoint 作业化；构建预算门控；维护池分组。
存储/运维：dense typed 物理宽度；HNSW 压缩链接 mmap + 冻结段常驻视图；
cold id tracker；payload 写时复制 + LZ4 默认；字段索引持久化；
维护失败状态上报；配额软硬字节贯通。具名/多/稀疏剩余任务一~六：
过滤上层扩宽、游标块级流式、门槛守卫、段级不变式、绑定补齐、文档修复——
除图内过滤（画像无扩宽主导，保持不启动）外全部落地。
harness：synth 小集、ready_seconds、abs_spread、repeat+spread 门、
sweep 一次插入多档、insert_profile 四重防护、通道税对照、自建 qdrant
实例流程、taskset opt-in。

## 2. 排除（理由 + 重议触发）

查询范数缓存（增益 0.1%，需 bench 超 10% 才合入）；R5 批量键读
（触发条件不成立）；50k 规模 HNSW 新结构（该规模用 flat）；
归一化双存（另路线，需 ADR + 格式评审）；余弦稀疏上界（需尺度换算证明）；
按词项量化参数（精度已够，不付格式迁移成本）；近似基数（精确计数未成瓶颈）；
跨集合 IDF（永不立项）；Multi 点级图/量化（四门槛未达）；字节比触发
（整代重写下不划算，待段级解冻）；按空间水位（一刀切）；段级复用/
免 WAL 快照/多代提交点（需 ADR，不启动）；读反压/放置分级/自动转存
（画像主导前不启动）；阈值随批次放宽/默认值切换（政策排除）；
本地嵌入全量（形态被 server 替代）；用超时/重试掩盖合法慢服务；
第二套实现与版本 2 模块（架构禁令）。

## 3. 待验证（plan 目录各有一份说明文档）

P1：50k 构建时间新鲜对照（simvec 258s 对 qdrant 20~25s 是否复现，
同 ef/m、同盘况、repeat）→ `docs/plan/build-scale-verification.md`。
P2：preload 长跑残差（地板稳定期 A/B/A + 逐批/checkpoint 日志，
判定流式惩罚是否主要来自 checkpoint）→
`docs/plan/preload-residual-verification.md`。
V-R1：字节垃圾触发 workload（patch 致 arena 扩容背离，
无界增长 + 整代重写不再主导才接线）→
`docs/plan/deferred-gates-verification.md`。
V-R3：D13 门槛 bench（召回 0.95x、字节 1/3、延迟 1.2x 三项全达标才实现）→
同上。图内过滤（画像证实扩宽主导才启动）与段级复用（COW 已落地，
复用另立 ADR）为条件项，无独立 plan，触发时再立。
