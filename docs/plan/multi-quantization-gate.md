# L / D13 ADR：Multi 向量量化（门槛判定，当前不实现）

> 对应 `named-multi-sparse-ijk-plan.md §6`（切片 L）与 `remaining-work-plan.md` D13。
> 结论：**不实现量化存储**。计划与上一轮 D13 均明确"先出 ADR + benchmark 门槛，达标再实现"；
> 本轮用户明确将 **L 门槛排除在交付范围外**，因此门槛 bench（`benches/multi_quant_recall`）
> 本轮也**未创建**，没有新的成本证据改变"不做"的结论。本文是门槛定义与达标后方案，不是完成证明。
>
> 本轮同批已完成 I / J / K-1 / K-2 / K-3a / K-3b（见 `named-multi-sparse-ijk-plan.md` 与
> `sparse-index-type-design.md`、`ann-authoritative-vectors-design.md §9`）；L 是唯一未落地的切片，
> 且这是计划本身要求的"门槛未达不做"状态，而非遗漏。

## 1. 决策（定稿）

| 项 | 决策 |
|---|---|
| L 是否在本轮实现 | **否**。D13 上一轮已定"不做，成本门槛未达"；本轮无新增 benchmark 证据改变结论 |
| 是否新增符号/磁盘格式 | **否**。不碰 `spaces.json` 格式、不新增 C ABI 符号、不改五个绑定 |
| 交付物 | 本文（门槛定义 + 达标后的细化方案）+ 门槛 bench 的接线说明 |
| 复核触发 | 仅当门槛 bench 三项全部达标，才开独立提交实现（见 §4） |

## 2. Qdrant 证据（计划 §6）

多向量量化是**逐子向量**做的，offsets 与量化码分开存放
（`vector_storage/quantized/quantized_multivector_storage/mod.rs:84,128,302`）：
`MultivectorOffset{start,count}` 独立存储，量化码按子向量存，MaxSim 在量化域算候选后对候选
精确 rescore。这解释了可行性：量化域只做粗筛，不承担最终分数。

## 3. 达标后的细化方案（仅当门槛通过）

### 3.1 逐符号修改清单

| 步骤 | 文件:符号 | 改动 |
|---|---|---|
| 1 | `storage/space_quant.rs` | 量化按 **arena 物理槽**一行（现按 point slot，`:181`）；`put(slot,dim,values)` 是子向量级追加，量化码同理按 arena slot 追加；offsets 由 `arena_slots` + arena 的 `{start,count}` 解出（现成 `multi_slice`，`multi_arena.rs:241`） |
| 2 | `types/config/vectors.rs` | Multi 空间放开 `quantization`（现被 `supports()` 拒，`space_quant.rs:230`）；`spaces.json` 格式 +1 |
| 3 | `named_store/read.rs` 打分 | 量化域 MaxSim = 每个 query 子向量对全部 doc 子向量量化内积取最大再求和；候选集按 `oversampling` 扩大后精确重算（沿用 `QuantizationSearchParams::default_rescore`） |
| 4 | `storage/compaction.rs` | arena 重排后量化码必须同步重映射（G-2 同类问题：任何按物理槽寻址的派生数据都要在压实里跟着重映射）；参照 `remap_into` 模式 |
| 5 | `AGENTS.md` | "ANN tiers" 段补 Multi 量化的粗筛/精确 rescore 边界与压实重映射约束 |

### 3.2 可行性风险

三条同时动"磁盘格式（新目录/版本）+ 打分语义（量化域 MaxSim 的 rescore 边界）+ 压实
（arena 重排后量化码重映射）"。第三条是硬约束：量化码重编码比重建图便宜，但不能漏。

## 4. 门槛（写死，不达标不做）

在 `benches/` 加 `multi_quant_recall`，三项**全部**达标才允许实现：

| 指标 | 门槛 | 对照 |
|---|---|---|
| recall@10 | `≥ 0.95 × 精确 MaxSim` | 同一数据集、同一 query 集 |
| 内存 | `≤ 精确路径的 1/3` | 常驻字节（arena + 量化码） |
| 端到端延迟 | `≤ 精确路径的 1.2×` | 含 rescore 的完整查询 |

与 `QUICK=1` 的关系：门槛 bench 用完整数据集跑（QUICK 只作秒级冒烟，不用于门槛判定，遵守
`AGENTS.md:10` "never compare QUICK vs full numbers"）。

### 门槛分母基线（2026-11-30，devs，debug 构建，仅作数量级参考）

精确 MaxSim 在 named Multi 空间（dim16、每点 1–6 子向量、1200 点、top10、20 查询）测得
`7.54ms/q`、`224B/pt`（arena 常驻）。据此量化实现必须达到：recall@10 不变（rescore 后）、
常驻 `≤ 75B/pt`、端到端 `≤ 9.05ms/q`。debug 绝对值不可与 release/跨机器比较；正式门槛判定仍以
`benches/multi_quant_recall` 在完整数据集上的 release  numbers 为准，本基线只证明精确路径已经
足够精益（每点两百字节量级），量化收益需先过 bench 再认领。

## 5. 达标后验收（`named-multi-sparse-ijk-plan.md §6` 已有判据）

- `multi_quant_matches_exact_top10`：量化路径 rescore 结果与精确路径 1e-4 内一致。
- `multi_quant_survives_compaction`：压实后召回不降（验证量化码随 arena 重映射）。
- `multi_quant_is_opt_in`：未配置时零行为变化。

## 6. 回退

未实现，无需回退。若将来实现后门槛不达标，删除量化分支即回到精确 MaxSim 路径（默认关闭）。
