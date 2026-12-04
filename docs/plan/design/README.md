# 命名 / 多 / 稀疏向量：细化设计与决策重估（总索引）

> 基线：simvec `d02e64b`、Qdrant `23065a0`（v1.20.2）。本文与子文档基于逐行代码核查，不是对上一轮 `named-multi-sparse-remediation.md` 的沿用。
>
> **设计立场（重要）**：上一轮方案、乃至当前代码里的既有实现，**都不是固化决策**。每份子文档都先评估"现有实现是否合理、可否推翻"，再给出多个候选路线、权衡与推荐。凡标注 `【可推翻】` 的条目，都必须在实施前用决策记录（ADR）确认，不得默认照旧。

## 1. 文档索引

| 文档 | 主题 | 覆盖问题 ID | 关键决策 |
| --- | --- | --- | --- |
| [01-field-index-and-cardinality.md](01-field-index-and-cardinality.md) | 字段索引与基数估计 | P-7、O-1（基数部分） | 索引容器归属、位图键空间、基数精确 vs 近似、下推边界 |
| [02-postings-and-sparse-planner.md](02-postings-and-sparse-planner.md) | posting 压缩 / IDF / datatype / 规划器 | P-4、P-3'、C-5 | 编码、datatype、IDF 口径、on_disk、规划器判据 |
| [03-ann-incremental-and-filtered.md](03-ann-incremental-and-filtered.md) | ANN 增量维护与图内过滤 | R-1、F-3'、P-1 | 是否保留双份向量、增量 vs 段级、过滤位图 vs checker、ef 归属 |
| [04-multivector-ann-and-quantization.md](04-multivector-ann-and-quantization.md) | Multi 点级 ANN / 量化 | C-3' | 是否做点级图、query norm 层、量化路线、成本门槛 |
| [05-background-compaction.md](05-background-compaction.md) | 后台压实 | P-5 | 任务类型、触发指标、读不中断、ACK 水位、段级 vs 整代 |
| [06-observability-and-consistency.md](06-observability-and-consistency.md) | 可观测性与文档一致性 | O-1、D-2、D-3、R-1（文档面） | 状态结构、C ABI 兼容、文档事实源 |

配套（历史基线而非事实源，已归档删除，当前可执行输入见上层目录）：
- `../named-multi-sparse-remaining-plan.md`（当前剩余任务与修改方案）
- `../../analysis/named-multi-sparse-comparison.md` 与 `../../analysis/named-multi-sparse-issue-list.md`（基线证据，不回填）

## 2. 全局设计原则（不可协商）

1. **score 契约**：对外分数越高越好、内部距离越低越好（`AGENTS.md:19`）；一切新打分路径走 `distance::to_score`。
2. **naive 基线**：新内核/新MaxSim/新量化 rescore 与 `naive` 在 1e-4 内一致（`AGENTS.md:21`）。
3. **无 legacy 读路径**：坏 magic/CRC → `CorruptData`；派生文件可丢弃重建（`AGENTS.md:26-28`）。
4. **提交点与刷盘顺序**：generation manifest 是唯一提交点；`blobs.sync()→arena.sync()→postings.flush(lsn)→checkpoint_payloads→snapshot→truncate_through(lsn)` 不变（`AGENTS.md:27,31`）。
5. **故障语义**：publish 后 switch 前失败 → poison 只读；派生索引失败只降级该空间，不污染 serving。
6. **边界**：单写者 `flock`、CLI 只用公开 API、wasm cfg 门控不变（`AGENTS.md:23-25,30`）。
7. **格式版本**：任何磁盘格式变更带版本 + checksum，遵循 `../long-term/versioning-and-migration.md`；当前不提供跨版本兼容。

## 3. 跨主题开放决策清单（实施前需 ADR 确认）

| # | 决策 | 选项 A | 选项 B | 本轮倾向 | 归属 |
| --- | --- | --- | --- | --- | --- |
| D1 | 字段索引容器 | 复用单一 `field_indexes.bin` | per-space 独立索引 | per-space（与列式存储一致） | 01 |
| D2 | 位图键空间 | 全局 slot 位图 | per-space slot 位图 | 沿用全局 slot，但必须与 live set 相交 | 01 |
| D3 | 基数估计 | 精确 `count_by_filter` | min/exp/max 近似（Qdrant） | 近似 + 精确兜底 | 01/02 |
| D4 | 下推边界 | 仅 ANN 入口 | ANN 入口 + posting 遍历 + 融合目标 | 分阶段推进，先 ANN 入口 | 01/03 |
| D5 | posting 粒度 | per-collection（现状） | per-segment | per-segment（配合压实回收 df） | 02 |
| D6 | posting 编码 | f32 定长（现状） | delta-bitpack + datatype | 分块 bitpack + f16，保留 f32 开关 | 02 |
| D7 | IDF 口径 | checkpoint 固化 df | 请求态实时统计（Qdrant） | 请求态 + 每空间 scope | 02 |
| D8 | ANN 向量存储 | blob + ann/vectors.bin 双份（现状） | 单份权威 blob | 删除双份，改读权威列 | 03 |
| D9 | ANN 增量实现 | 复用 dense heal | SpaceAnn 自带轻量 insert/heal | SpaceAnn 自带（slot 无段 base） | 03 |
| D10 | 图内过滤 | 位图 mask | condition checker | 位图优先、checker 兜底 | 01/03 |
| D11 | ef_search 归属 | per-query（解冻） | per-space 默认 | per-query 优先、per-space 默认兜底 | 03 |
| D12 | Multi 点级 ANN | 做（Qdrant 路线） | 不做，仅 query norm + 量化 | **先不做**，设成本门槛再评估 | 04 |
| D13 | Multi 量化 | scalar 逐子向量 + rescore | MaxSim 专用量化 | scalar 先行 | 04 |
| D14 | 压实任务 | 复用泛型 `Compact` | 新增 named/kind 变体 | 复用泛型 + 三态 handle | 05 |
| D15 | 压实读不中断 | 加版本化读 guard | 保持 gate 全程锁 | 加 ArcSwap 快照 + 延迟 retire | 05 |
| D16 | 压实触发指标 | 槽比例 | blob/arena 字节比例 / 各空间最差值 | 最差值 + 双指标 | 05 |
| D17 | ACK 水位 | generation lsn 一刀切 | per-space 水位 | 先一刀切，后细化 | 05 |

## 4. "现有实现未必合理"清单（重估结论）

| 现有机制 | 上一轮定位 | 本轮重估 | 处理 |
| --- | --- | --- | --- |
| 列式 `points.bin`（每空间一列） | 已完成能力 | **合理**，热路径只解码目标列 | 保留；删除遗留 `named_entry`（dead_code） |
| per-space `index`/`quantization`（spaces.json v2） | 已完成能力 | **合理但半成品**：配置下沉了但量化不生效 | 保留配置模型，落地量化（04） |
| MultiArena `vectors.bin`+`offsets.bin` | 已完成能力 | **合理**，原地复用有效 | 保留；补 arena 垃圾统计与回收（05） |
| `ann/vectors.bin` 与 blob 双份向量 | 全量重建的配套 | **未必合理**：双份权威 + checkpoint 全量重建是同一问题的两面 | 倾向删除双份（D8） |
| named/kind 压实全程 gate+inner 锁、立即 retire | 手动操作可接受 | **不合理**：后台化会阻塞查询 | 必须加版本化读 guard（D15） |
| posting per-collection、df 含墓碑、`MAX_CHAINS=8` 全桶重写 | 基线状态 | **未必合理**：df 漂移、空间泄漏、写放大 | per-segment + 追加合并（D5/D6） |
| `field_indexes.bin` 单一 v1、全局 capacity | dense 可用即复用 | **未必合理**：Text false positive + `invert_mask` 会误删 | per-space、区分精确/近似算子（D1） |
| `prefer_posting_scan`=`max_df<=live*2` | 基线状态 | **不合理**：近乎恒真，规划器形同虚设 | Σdf + 基数 + chain 数（02） |
| Multi 全表 MaxSim、Cosine 每 pair 重算范数 | 可接受差距 | **局部不合理**：query norm 有现成单例钩子却未用 | 先做 query norm 单例（04） |
| maintenance 硬编码 healthy/persisted_lsn=0 | 已知 O-1 | **不合理**：运维无法分辨未 checkpoint 与损坏 | 必改（06） |
| F-3 "最小修复已落地"的文档断言 | 声称完成 | **与代码不符**：无扩宽、无回退 | 按 03 重做并订正文档（06） |

## 5. 实施依赖与建议顺序

```
01 字段索引/基数  ──┬──> 02 sparse 规划器 ──┐
                   └──> 03 图内过滤 ───────┤
                                          ├──> 04 Multi ANN/量化（可选，设门槛）
05 后台压实（依赖 01 的垃圾指标、06 的状态）──┘
06 可观测性/文档  ── 贯穿全部阶段
```

- **第 0 步（正确性，先做）**：03 的 R-1 过滤补搜/回退 + 06 的文档订正。这是唯一影响"合法查询返回正确结果"的项。
- **第 1 步（能力底座）**：01 字段索引/基数 → 02 规划器 → 03 图内过滤，三者共享位图与基数抽象。
- **第 2 步（容量与运维）**：05 后台压实 + 06 可观测性。
- **第 3 步（可选增强）**：04 Multi ANN/量化，仅在成本门槛满足时启动。

## 6. 关于"完成遗留任务"的落地边界

用户要求"先完成遗留任务"。本轮交付的是**全部遗留问题的细化设计**（含五大功能缺失）。代码实现按第 5 节顺序推进，每个子文档的"实施切片"给出了可独立提交、可独立回退的最小单元。任何涉及磁盘格式的切片必须先过 ADR（第 3 节）与 `versioning-and-migration.md` 评审，不写半成品。
