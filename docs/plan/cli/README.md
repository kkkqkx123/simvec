# CLI 对 ladybug 差异收口方案

ladybug `tools/shell` 是人机交互查询壳，`simvec-cli` 是脚本化管理壳。
本次收口只补通用 shell 能力，不抄查询语言特性，不碰存储、索引、WAL、C ABI。

## 任务一览

| 编号 | 内容 | 落点 | 验收 |
|---|---|---|---|
| G1 | `:` 别名兼容、点命令大小写不敏感、`.clear` | `shell.rs`、`repl.rs` | `:help`、`:TABLES`、`.CLEAR` 均可用；`Tab` 对 `:` 也补全 |
| G2 | 表格总宽约束 `.max-width` / `--max-width` | `output.rs`、`shell.rs`、`lib.rs` | 宽表在受限宽度下仍对齐，不把其它列挤出屏幕 |
| G3 | 启动文件与历史路径可配 | `lib.rs`、`shell.rs`、`repl.rs` | 默认读 `~/.simvecrc`，`--init` 显式覆盖，`--no-init` 跳过，`--history` 覆盖历史文件 |
| G4 | 发现能力：`.tables -v` 与 `explain` | `shell.rs`、`commands.rs` | 详情行与查询计划说明均走 `Output` 渲染，可重定向、可进 `agent` 截断 |
| G5 | 选项名补全 | `repl.rs` | `search_vector --` 按 `Tab` 列出候选；`:` 开头补点命令 |
| G6 | 中断语义说明与 `.clear` | `shell.rs`、`repl.rs` | `Ctrl-C` 丢弃当前行已有语义保留；长查询取消列为延期项并写明原因 |
| G7 | 延期项：真只读、超时 | 文档 | 不伪装实现，写明需要的核心入口 |

## 约束

* 只改 `cli/`，外加 `cli/README.md` 与 `cli/tests` 同步；不在核心加同步访问器以外的东西。
* 不新增替代模块，只改原模块；`COMMANDS`、`DOT_COMMANDS` 是唯一来源，新增命令同步三方。
* 设计文档只用自然语言，不贴完整代码。
* 编译验证合并为尽量少的一次运行，输出先落文件再读。

## 验收口径

* `cargo test -p simvec-cli` 全绿，新增用例覆盖 G1 至 G5。
* 帮助表与 `README` 表逐条一致，未知命令建议不回归。
* 默认行为不变，老脚本无感知；显式设置永远优先。
