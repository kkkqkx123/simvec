# CLI 完整性与集成审计报告

> 审计基线：`37ffda4 update cli`（HEAD）。审计对象：`cli/`（`simvec-cli` workspace 成员）。
> 参考仓库：`LadybugDB/ladybug` 的 `tools/shell`（Cypher shell + agent 模式）。
> 审计方式：逐文件阅读 + `cargo test -p simvec-cli` 实测 + COMMANDS/DOT_COMMANDS 与实现/测试三方脚本核对。

## 0. 结论摘要

上一个提交是一次大规模 CLI 收口（50 文件、+5471/−1424），`docs/plan/cli-completeness-plan.md`
自述 C/D/E/F 四个批次全部完成。经独立核验，**绝大部分承诺已真实落地**：71 项测试全绿、
58 条引擎命令与 20 条点命令在「帮助表 ↔ 分派分支 ↔ 测试引用」三方完全一致、无越界引用、
单 workspace、D1 墓碑修复在位。

但发现 **2 处计划承诺与实现不符的完整性缺口**，以及若干可选增强项：

| 编号 | 问题 | 性质 | 处置 |
|---|---|---|---|
| G1 | `.error-format` 会话内不支持 `auto`（计划 §8.2 承诺 auto|text|json） | 完整性缺口 | 本次修复 |
| G2 | REPL 未实现 `.read`/`.output`/`.open` 文件路径补全（计划 §8.6、README 承诺） | 完整性缺口 | 本次修复 |
| E1 | agent 环境变量仅 4 个，ladybug 为 11 个 | 可选增强 | 本次一并补齐 |
| E2 | agent 模式只影响错误通道，结果不重渲染（ladybug 会转 Markdown + 截断哈希） | 体验增强 | 不做，说明理由 |
| E3 | `--agent`/`--no_agent` 强制开关、`.show` 状态、EXPLAIN compact、查询超时 | 新功能 | 不做，说明理由 |

## 1. 上一提交分析：修改是否完整

### 1.1 提交规模与范围

`37ffda4 update cli` 触及 50 个文件：

- **CLI 主体**：`commands.rs`(+783)、`dto.rs`(+324)、`output.rs`(+410)、`shell.rs`(+330)、
  `lib.rs`(+273)、新增 `loader.rs`/`repl.rs`/`suggest.rs`；
- **测试**：新增 `coverage`/`errors`/`import_export`/`layouts`/`modes`/`session`/`common` 七组；
- **构建拓扑**：删除 `cli/Cargo.lock`，CLI 并入根 workspace（`members = ["cli"]`）；
- **核心最小改动**：`src/lib.rs` 根部 re-export `verify_snapshot`、`src/engine/core.rs` 新增
  5 个同步内省方法、`store_open.rs` 的 D1 墓碑落盘顺序修复；
- **模块规范**：9 处 `mod.rs` 平铺为同名文件，消除 `#[path]`。

### 1.2 实测核验结果

| 核验项 | 方法 | 结果 |
|---|---|---|
| 测试全绿 | `cargo test -p simvec-cli` | ✅ 71 项（7 单测 + 64 集成：coverage 14、errors 9、import_export 10、layouts 4、lexer 2、modes 7、session 13、smoke 5） |
| 命令表一致性 | 脚本比对 `COMMANDS` ↔ `execute` 分支 ↔ 测试引用 | ✅ 58/58 命令三方一致，无孤立项 |
| 点命令一致性 | 脚本比对 `DOT_COMMANDS` ↔ `execute_dot` ↔ 测试 | ✅ 20/20 |
| 公共 API 边界 | `grep -r 'simvec::storage' cli/src` | ✅ 无越界引用 |
| Rust 2018 布局 | `find . -name mod.rs` | ✅ 无残留 |
| 单 workspace | `Cargo.toml` `[workspace] members=["cli"]` | ✅ 一份 lock、一个 target |
| 引擎内省 | `core.rs` 中 `health/engine_name/engine_version/supported_kinds/supports_named_spaces` | ✅ 全部在位 |
| D1 墓碑修复 | `store_open.rs` `Arc::ptr_eq` 脏标记 + 先 `save_segment` 后 `meta.save` | ✅ 在位 |
| CSV 类型推断 | `loader.rs` / `commands.rs` 的 `infer_types` | ✅ 在位 |

### 1.3 发现的不完整点

**G1：`.error-format` 会话内不支持 `auto`。**
计划 `cli-completeness-plan.md` §8.2（E2）写明「新增 `.error-format auto|text|json` 允许会话内切换」，
但 `cli/src/shell.rs` 的 `DOT_COMMANDS` 帮助串为 `.error-format text|json`，`execute_dot` 的
`.error-format` 分支只接受 `text`/`json`；`cli/README.md` 亦记为 `text|json`。启动参数
`--error-format` 支持 `auto`，但会话内无法切回 agent 自动探测模式。实测：
`.error-format auto` 返回 `expected text or json, got "auto"`（退出码 2）。

**G2：REPL 未实现点命令路径补全。**
计划 §8.6（E6）要求「`.read`/`.output`/`.open` 补文件路径（`FilenameCompleter`）」，
`cli/README.md`「Tab 补全点命令、引擎命令、当前集合名与 `.read`/`.output`/`.open` 的路径」。
实际 `cli/src/repl.rs` 未引入 `FilenameCompleter`，`NO_COLLECTION_ARG` 也不含这些点命令，
补全逻辑对 `.read <path>` 的第二参数会错误地尝试补「集合名」，文件路径补全整体缺失。

**次要：计划文档自身数字漂移。** §4 一处写「58 条引擎命令、20 条点命令」，C13 行写
「55/55 引擎命令、18/18 点命令」。实测为 58 + 20，以实测为准（属历史快照，不影响代码）。

## 2. CLI 功能全景（整理）

### 2.1 启动参数（`cli/src/lib.rs`）

`--batch`、`--interactive`、`-f/--file`、`--storage`、`--storage-file`、`--mode`、
`--max-rows`、`--stats`、`--error-format auto|text|json`、`--read-only`、`-h`、`-V`、`--` 终止符。
`--storage` 与 `--storage-file` 互斥；`--batch` 与 `--interactive` 互斥。

### 2.2 引擎命令（58 条，`cli/src/commands.rs` `COMMANDS`）

| 域 | 命令 |
|---|---|
| 集合 | `create` `drop` `exists` `list` `info` `config` |
| 引擎内省 | `path` `health` `version [--engine]` `kinds` `spaces` |
| 写入 | `upsert` `delete` `delete_filter` `update_vectors` |
| Payload | `set_payload` `merge_payload` `set_field` `delete_keys` |
| 字段索引 | `index_create` `index_drop` `indexes` |
| 检索 | `search` `search_vector`（14 个开关）`get` `count` `count_filter` `scroll` `scroll_filter` |
| 导入导出 | `import`（含 `--infer-types`）`export`（JSON/JSONL/CSV 双向、`-` 走 stdin/stdout） |
| 事务 | `txn` |
| 索引/量化 | `build_index` `build_quant` `has_index` `has_quant` `drop_index` `drop_published` |
| 维护 | `compact` `drain_pending` `bulk_loading` `metrics` `maintenance_status` `maintenance` |
| 快照 | `snapshot` `snapshot_incremental` `verify_snapshot` `restore_snapshot` |
| 预热/回滚 | `promote` `restore` `temps` `backups` |
| 引擎默认值 | `set_default_*` / `get_default_*`（hnsw / ivf / quant 三组） |

### 2.3 点命令（20 条 + `.exit` 别名，`cli/src/shell.rs`）

`.open` `.close` `.quit/.exit` `.help` `.path` `.tables` `.schema` `.info` `.output` `.stdout`
`.read` `.echo` `.bail` `.timer` `.stats` `.mode`（6 模式）`.error-format` `.read-only`
`.max-rows` `.version`

### 2.4 输出与错误契约

- 输出 6 模式：`json` / `pretty` / `jsonl` / `csv` / `table` / `raw`；`--max-rows` 只截数据行。
- 退出码 0–9：`0` ok · `1` internal · `2` usage · `3` not found · `4` exists · `5` invalid ·
  `6` corrupt · `7` capacity · `8` io · `9` read-only；会话保留首个错误码。
- 写入反馈：成功命令输出影响量 JSON（`created`/`upserted`/`deleted`/`updated`/`applied`…）。
- agent 探测：命中 marker 环境变量则错误走单行 JSON。

## 3. 集成完整性分析

三项契约成立：

1. **API 边界**：CLI 只用 `simvec::{LocalVectorEngine, types, restore_snapshot, verify_snapshot}` 等
   根级公共 API，DTO 在 CLI 包内定义并转换。`grep simvec::storage cli/src` 为空。
2. **三方一致**：COMMANDS / DOT_COMMANDS 表是帮助文本、分派白名单、补全候选与测试引用的唯一来源，
   新增命令必须同步三处（AGENTS.md §API rules 第 29 条），脚本核对无遗漏。
3. **构建拓扑**：单 workspace 消除了 D2 的 `serde_json` 双份编译问题；发布脚本守住引擎先于 shell
   的索引顺序。

缺口集中在「交互体验的承诺兑现」（G1、G2），不影响命令正确性与数据安全；D1 墓碑跨重启一致性
修复已实测覆盖（§1.2）。

## 4. 与 ladybug shell 对比：是否需要补充功能

| 能力 | simvec CLI | ladybug `lbug` | 判断 |
|---|---|---|---|
| 行编辑/历史/补全 | rustyline，历史去重 +1000，命令/集合名补全 | 具备 | 已对齐（G2 补齐路径后） |
| agent 探测变量 | 4 个（`SIMVEC_AGENT`/`CLAUDECODE`/`CURSOR_AGENT`/`CODEX_SANDBOX`） | 11 个（含 `GEMINI_CLI`/`COPILOT_*`/`CODEX_CI`/`AGENT`…） | **本次补齐至 11** |
| agent 错误通道 | 单行 JSON `{"error":{kind,code,message}}` | JSON `exception_type/message` | 已对齐（simvec 更结构化） |
| agent 结果渲染 | 结果格式不变，仅错误切 JSON | 结果转紧凑 Markdown + 类型表头 | 可选增强，暂不做（见下） |
| agent 结果截断 | 仅 `--max-rows` | `maxrows`/`maxbytes`/`maxcellwidth` + 首尾行 + 结果哈希 footer | 可选增强，暂不做 |
| agent 强制开关 | `--error-format text/json` 覆盖 | `--agent`/`--no_agent` | 等价，不做 |
| 状态展示 | `.stats`/`health`/`maintenance_status` | `.show`/`:stats` agent 状态 | 已有对应读接口，不做 |
| EXPLAIN compact | 无（引擎无查询计划投影） | `.explain compact\|box` | 不做（无对应语义） |
| 查询超时 | 无 | Planning 中（ladybug 自称未实现） | 不做 |

**不做 E2（agent 结果重渲染）的理由**：simvec 的输出契约是「模式由 `--mode`/`.mode` 单一来源
决定」，agent 模式只切错误通道的设计使结果格式可预测、可被 `jq`/CSV 下游稳定消费；若按
ladybug 方式在 agent 下改写结果，会同时改变 6 种模式的行为，回归面大且破坏现有脚本。
若未来需要，应作为新的 `--mode agent` 模式而非隐式覆盖，单独立项。

**不做 E3 的理由**：`--agent`/`.show`/EXPLAIN compact 与 simvec 现有能力等价或无对应语义；
查询超时涉及核心执行层，超出 CLI 收口范围。

## 5. 本次修复任务与状态

| 任务 | 落点 | 状态 |
|---|---|---|
| G1 `.error-format auto` 会话内切换 | `cli/src/lib.rs`、`cli/src/shell.rs`、`cli/tests/session.rs`、`cli/README.md` | ✅ 已完成 |
| G2 REPL 路径补全 | `cli/src/repl.rs`（单测内联） | ✅ 已完成 |
| E1 agent 变量补齐至 12（11 对齐 ladybug + simvec 自有） | `cli/src/lib.rs`、`cli/tests/common.rs`、`cli/tests/session.rs`、`cli/README.md` | ✅ 已完成 |
| 全量回归 | `cargo test -p simvec-cli`、`cargo test -p simvec --lib` | ✅ 已完成 |

## 6. 修复实现说明

**G1**：将 `ErrorFormat` 由 `lib.rs` 私有枚举提升为 `pub(crate)`，并新增 `ErrorFormat::parse()`；
`Shell` 改为持有 `ErrorFormat` 枚举而非已解析的 bool，`report_error` 时才调用 `resolve()`，
使 `.error-format auto` 能在报错时重新探测环境。`--error-format` 与 `.error-format` 共用
`parse()`，杜绝两处漂移。`set_error_json(bool)` → `set_error_format(ErrorFormat)`。

**G2**：`SimvecHelper` 增加 `FilenameCompleter`，`complete()` 在 `wants_path_completion(head)`
为真（首 token 为 `.read`/`.output`/`.open`）时委托给它。`head` 可能已含部分路径，故只看首
token；当前 word 的路径解析交给 rustyline。新增 2 个单元测试：路由判断 + 真实文件补全。

**E1**：`AGENT_MARKERS` 由 4 个扩到 12 个，对齐 ladybug 的 11 个 marker 并保留 simvec 自有
`SIMVEC_AGENT`；测试 helper 的清理列表同步，避免 CI agent 环境变量导致测试不稳定；新增
`additional_agent_markers_are_detected` 覆盖 `GEMINI_CLI`/`COPILOT_AGENT`/`CODEX_CI`/
`AI_AGENT`/`AGENT`。

### 回归结果

`cargo test -p simvec-cli`：**74 项全绿**（9 单测 + 65 集成：coverage 14、errors 9、
import_export 10、layouts 4、lexer 2、modes 7、session 14、smoke 5），较修复前 71 项新增 3 项
（2 个 REPL 单测 + 1 个 agent 变量集成测试）。`cargo test -p simvec --lib` 533 项全绿
（本次未改核心代码；一次并行运行中 `compaction_publish_is_short` 出现偶发时序抖动，单独重跑
与全量重跑均通过，属已知 flaky）。`cargo check -p simvec-cli` 零告警；COMMANDS 58 条仍三方一致；
`grep simvec::storage cli/src` 为空。
