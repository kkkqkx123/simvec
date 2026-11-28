# 06 · 可观测性与文档一致性（O-1、D-2、D-3、R-1 文档面）

> 证据基线：`simvec d02e64b` / `Qdrant 23065a0`。关联决策：D3（基数暴露）、跨主题文档事实源。

## 1. 现状（代码核查）

- `src/engine/maintenance.rs:76-92`：named/kind 命中即返回硬编码 `healthy:true, persisted_lsn:0, wal_blob_bytes:0, gate_wait_ms:0, error:None, segments:[]`；只有 dense 走 `store.maintenance_status()`。运维无法区分"未 checkpoint"与"已损坏"。
- 文档漂移：`docs/issue/storage-comparison-with-qdrant.md:3,7` 仍引用不存在的 `docs/plan/storage-remediation-tasks.md`（D-2）。
- R-1 文档面：`docs/plan/named-multi-sparse-remediation.md:8` 声称 F-3 最小修复"已落地"，但代码（03 §1）无扩宽/无回退；两份 `docs/analysis/*` 的"实施进展"段同样不准确（D-3）。
- README 的 named dense 描述（`README.md:76`、`README_zh.md`）已更新，D-1 已修复，无需重复。

## 2. 现有实现合理性评估

| 现状 | 问题 | 结论 |
| --- | --- | --- |
| 硬编码 healthy/persisted_lsn=0 | 可观测性缺失，故障排查只能看日志 | 【推翻】按空间暴露真实状态 |
| 文档"实施状态"自述 | 与代码脱节（F-3 是实例） | 【推翻】文档以代码为事实源，进展段随代码改 |

## 3. 细化设计：可观测性

### 3.1 状态结构

```text
// 扩展 src/types/info.rs 的 MaintenanceStatus（serde 向前兼容，新增字段带 default）
MaintenanceStatus {
  healthy: bool, persisted_lsn: u64, wal_blob_bytes: u64,
  gate_wait_ms: u64, error: Option<String>, segments: Vec<SegmentStatus>,
  by_space: BTreeMap<String, SpaceStatus>,   // 新增
}
SpaceStatus {
  kind: "dense"|"sparse"|"multi",
  persisted_lsn: u64,          // 该空间 postings/ann 已持久水位
  postings_source: "disk"|"rebuilt",  // 字典来自磁盘还是重建（对应 postings.rs manifest）
  ann_trained: bool,           // SpaceAnn.is_trained
  ann_needs_rebuild: bool,
  garbage_ratio: f64,          // 来自 05 的槽比例 + blob/arena 字节比例
  live_count: u64,
}
```
- named/kind 不再硬编码；`maintenance_status` 按 `SpaceHandle` 分派，遍历每空间生成 `SpaceStatus`。
- dense 保留现有 `segments`，并可选择性填充 `by_space`（默认空间）。

### 3.2 暴露路径与兼容

- Rust 公共 API + C ABI：`include/simvec.h`（`AGENTS.md:22`：改 `src/c_api` 后重新生成并提交头文件）；`docs/binding-matrix.md` 与五个绑定（python/js/go/java/r，wasm 走 OPFS 自己的快照）同步新增字段解析。
- JSON 结构：新增字段带 `#[serde(default)]`，旧消费者忽略新字段即可（向前兼容）。
- CLI：`cli` 只用公开 API（`AGENTS.md:24`），`maintenance_status` 命令输出新增 `by_space`。

### 3.3 不变量与验收

- 状态的 persisted_lsn 不得新于 generation lsn（与 `AGENTS.md:27` 一致）。
- `postings_source=rebuilt` 必须对应 manifest 丢失/未匹配的真实状态。
- 验收：篡改 manifest lsn → 状态显示 rebuilt；压实后 garbage_ratio 下降；C ABI roundtrip 返回 `by_space`。

## 4. 细化设计：文档一致性（D-2、D-3、R-1）

### 4.1 事实源规则（`AGENTS.md:37-39`）

- **唯一事实源**：当前代码 + `AGENTS.md`。`docs/analysis/*`、`docs/plan/*` 的分析与"实施进展"段为派生描述，代码变更必须同批更新。
- 修改方式：**替换陈旧陈述，不追加变更历史**。

### 4.2 具体修改清单

| 文件 | 修改 | 触发时机 |
| --- | --- | --- |
| `docs/plan/named-multi-sparse-remediation.md:8,11` | 把 F-3 "已落地"改为真实状态（未兑现，由 03-a 重做）；阶段 3–6 状态按本设计更新 | 03-a 完成时 |
| `docs/analysis/named-multi-sparse-comparison.md:5`、`issue-list.md:5` | "实施进展"段改为指向 `status-audit.md` 与本设计目录，不写死完成/未完成断言 | 本设计评审通过时 |
| `docs/issue/storage-comparison-with-qdrant.md:3,7` | 不存在的 `storage-remediation-tasks.md` 引用改为指向 `docs/analysis/named-multi-sparse-comparison.md` 与 `docs/plan/design/README.md`；保留历史结论 | 立即（D-2） |
| `AGENTS.md:35` | ANN 分层描述按 03 的增量/图内过滤/ef 解冻结论更新 | 03 完成时 |
| `README.md`/`README_zh.md`、`docs/binding-matrix.md`、`include/simvec.h` | 按 04/05/06 的公开 API 变化同步（若有） | 对应切片完成时 |

### 4.3 R-1 的闭环

- 03-a 实现过滤扩宽/回退后，同时修正 remediation 的 F-3 断言；`status-audit.md` 的"未兑现"结论更新为"已兑现 + 证据行号"。
- 避免再次出现"文档声称完成但代码未兑现"：每个切片的验收必须包含"文档同步"检查项。

## 5. 实施切片

| 切片 | 内容 | 验收 |
| --- | --- | --- |
| 06-a（立即） | D-2 失效引用修复 + progress 段指向事实源 | 链接可解析 |
| 06-b | SpaceStatus 结构 + named/kind 真实状态 + serde default | 状态反映真实水位 |
| 06-c | C ABI/头文件/绑定/CLI 同步 | roundtrip + binding matrix 勾选 |
| 06-d（随各切片） | 文档同批更新 + R-1 闭环 | 无陈旧断言 |

## 6. 开放问题（ADR）

1. `by_space` 是否暴露给 wasm（其快照是 OPFS JSON）？建议：wasm 用自己的状态结构，不强行对齐。
2. 基数估计是否通过 `explain` API 暴露给用户？若暴露需稳定语义与版本（关联 01 D3）。
3. 文档"实施进展"是否统一迁移到 `status-audit.md` 单一文件，analysis 只保留基线？（建议：是，减少漂移面）
