# simvec shell

`simvec` 的命令行工具，是主仓库 workspace 的成员包 `simvec-cli`。它路径依赖核心库并直接调用公开的 `LocalVectorEngine` API；不经过 C ABI，不需要 C 编译器，也不改变核心库构建。引擎与 shell 共用一份 `Cargo.lock`、一次依赖解析、一个 `target/`，版本号也只在 `[workspace.package]` 里写一次。

## 构建

```sh
sh scripts/build-cli.sh          # 等价于 cargo build --release -p simvec-cli
# 产物：target/release/simvec
```

也可以直接执行：

```sh
cargo build --release -p simvec-cli
cargo install --path cli         # 安装为 ~/.cargo/bin/simvec
```

`cli/` 曾经是独立 workspace。那种布局下两个 workspace 共用 `target/` 会让 `serde_json`
按不同 feature 归一各编一份，随后 `cargo test -p simvec --tests` 以「multiple different
versions of serde_json」的类型不匹配失败（即使两处版本号相同）。合并为单 workspace 后该
问题从根上消失，**不要**再给 `cli/` 加回 `[workspace]` 表。

## 启动参数

```text
simvec [OPTIONS] <engine-dir> [command]

--batch              从 stdin 读取命令，无提示
--interactive        强制交互提示符（可与 command/--file 组合，脚本跑完再进 REPL）
-f, --file <script>  先执行脚本文件
--init <script>      先执行启动文件（默认 ~/.simvecrc，存在才跑）
--no-init            跳过默认启动文件
--history <path>     覆盖交互历史文件
--storage <json>     引擎级 StorageConfig（WAL/checkpoint/payload 压缩/维护线程池/内存预算/查询与载荷上限）
--storage-file <p>   从 JSON 文件读取 StorageConfig
--mode <name>        结果渲染：json|pretty|jsonl|csv|table|raw|agent
--max-rows <n>       数组结果截断到 n 条数据行（off/0/-1 = 无限）
--max-width <n>      表格总宽上限，显示列计（off/0/-1 = 无限，仅 table）
--max-bytes <n>      agent 打印字节上限（off/0/-1 = 无限）
--max-cell-width <n> agent 单元格字符上限（off/0/-1 = 无限）
--agent              强制 agent 模式开（紧凑 Markdown、截断 hash、JSON 错误）
--no-agent           强制 agent 模式关
--stats              每条命令在 stderr 追加 {"rows","bytes","ms"}
--error-format <f>   错误渲染：auto|text|json（auto：agent 环境下按 json）
--read-only          拒绝写入命令（create/upsert/delete/… 一律退出 9）
-h, --help           帮助（stdout）
-V, --version        版本
--                   终止选项解析，之后的参数按位置参数处理
```

`--storage` 与 `--storage-file` 互斥。示例：

```sh
target/release/simvec --storage '{"wal_checkpoint_bytes":1048576,"wal_segment_bytes":1048576,
  "compaction_threshold":0.3,"meta_save_interval":8,"payload_block_size":128,
  "payload_page_size":131072,"memory_budget_bytes":1073741824,
  "build_memory_budget_bytes":268435456,"max_query_limit":100,
  "max_query_ef_search":128,"max_payload_bytes":65536}' ./data "list"
```

退出码：`0` 成功 · `1` 内部错误 · `2` 用法错误 · `3` 未找到 · `4` 已存在 · `5` 值被拒绝 · `6` 数据损坏 · `7` 容量/配额 · `8` IO · `9` 只读会话拒绝写入。一次会话里保留**首个**错误的码。

`--error-format` 与会话内 `.error-format` 默认都是 `auto`（接受 `auto|text|json`）：
命中 `SIMVEC_AGENT`、`AI_AGENT`、`AGENT`、`CLAUDECODE`、`CODEX_CI`、`CODEX_SANDBOX`、
`CODEX_THREAD_ID`、`CURSOR_AGENT`、`GEMINI_CLI`、`COPILOT_AGENT`、`COPILOT_CLI`、
`COPILOT_AGENT_SESSION_ID` 任一环境变量（非空且不是 `0`/`false`）时按 `json` 输出
`{"error":{"kind","code","message"}}`，否则按 `text`（与 ladybug shell 的 agent 探测对齐）。
显式 `text`/`json` 永远优先，脚本行为可预测；`.error-format auto` 在报错时重新探测，
可在会话内切回自动模式。两者只影响错误通道，结果格式与退出码不变。

`--read-only` 是**会话护栏**，不是存储层只读打开：引擎仍以读写方式持有 `flock`，只读会话
里的写命令（`commands::WRITE_COMMANDS`）直接退出 `9`，读命令不受影响。真正的只读打开需要
核心提供不带写锁的入口，尚未提供。

## 使用

```sh
target/release/simvec ./data                       # 交互
target/release/simvec ./data "count docs"          # 执行一条命令
target/release/simvec --batch ./data < commands.txt
target/release/simvec -f setup.simvec ./data       # 先跑脚本
```

第一个位置参数是引擎根目录；集合位于该目录下。给出命令参数时执行一条命令后退出；stdin 不是终端时自动进入批处理；`--interactive` 和 `--batch` 不能同时给。批处理与单命令模式默认 `bail`（首个错误即停），交互态可用 `.bail on|off` 调整。

交互态启用行编辑（rustyline）：历史写入 `--history`，否则 `$SIMVEC_HISTORY`，否则
`$XDG_STATE_HOME/simvec/history`，否则 `~/.simvec_history`（上限 1000 条、去重）；
Tab 补全点命令、引擎命令、当前集合名、`--space` 空间名、常用长选项与 `.read`/`.output`/`.open` 的路径；Ctrl-C 丢弃
当前行并留在会话，Ctrl-D 退出。stdin 不是 TTY 时**不**启用行编辑，避免把转义序列写进
管道；rustyline 初始化失败也会回落到逐行读取，不会让进程失败。

启动文件按 `--init`、默认 `~/.simvecrc`、显式 `--no-init` 跳过的顺序处理：默认文件只在存在时执行，
不存在静默跳过；执行期间暂时关闭遇错即停，且其中的退出请求不会结束整个会话。

## Shell 命令（以 `.` 开头，由 shell 自己处理）

```text
.open <path>              .close                    .quit（别名 .exit）
.clear                    .help [command]           .path
.tables [verbose|-v]     .schema <collection>      .info <collection>
.output <path>           .stdout                   .read <path>
.echo on|off             .bail on|off              .timer on|off
.stats on|off           .read-only on|off         .error-format auto|text|json
.mode json|pretty|jsonl|csv|table|raw|agent               .max-rows <n|off>
.max-width <n|off>       .max-bytes <n|off>        .max-cell-width <n|off>
.show                     .version
```

点命令同时接受 `:` 前缀且大小写不敏感，`:help`、`:TABLES`、`.CLEAR` 均可用；`Tab` 对 `:` 开头同样补全。

`.help` 与 `.help <command>` 写 **stdout**（可管道），错误附带的 usage 写 stderr。未知命令会给出最近邻建议（编辑距离 ≤2）。

## 引擎命令

复杂参数用 JSON，**用单引号包裹**（双引号会被切词器当作引号处理）：

```text
simvec> create docs '{"vector_size":3,"distance":"Cosine","index":"Flat"}'
simvec> upsert docs '[{"id":"a","vector":[1,0,0],"payload":{"title":"hello"}}]'
simvec> search docs '{"vector":[1,0,0],"limit":5,"with_payload":true}'
```

| 域 | 命令 |
|---|---|
| 集合 | `create <c> [config_json]` · `drop <c>` · `exists <c>` · `list` · `info <c>` · `config <c>` |
| 引擎 | `path` · `spaces <c>` · `health` · `version [--engine]` · `kinds` |
| 写入 | `upsert <c> <points_json>` · `delete <c> <ids_json>` · `delete_filter <c> <filter_json>` · `update_vectors <c> <id> <vectors_json>` |
| Payload | `set_payload <c> <id> <payload_json>` · `merge_payload <c> <id> <fields_json>` · `set_field <c> <id> <key> <value_json>` · `delete_keys <c> <id> <keys_json>` |
| 索引 | `index_create <c> <field> <schema>` · `index_drop <c> <field>` · `indexes <c>` |
| 检索 | `search <c> <query_json>` · `explain <c> <query_json> [--exec]` · `search_vector <c> <query> [flags]` · `get <c> <id>` · `count <c>` · `count_filter <c> <filter_json>` · `scroll <c> <limit> [after <id>] [with_payload] [with_vector]` · `scroll_filter <c> <filter_json> <limit> [after <id>] …` |
| 导入导出 | `import <c> <path\|-> [--format auto\|json\|jsonl\|csv] …` · `export <c> <path\|-> [--format json\|jsonl\|csv] …` |
| 事务 | `txn <ops_json>` |
| 索引/量化 | `build_index` · `build_quant` · `update_index <c> <config_json>` · `has_index` · `has_quant` · `drop_index` · `drop_published` |
| 维护 | `compact` · `drain_pending` · `bulk_loading <c> on\|off` · `metrics <c> [--openmetrics]` · `reset_metrics <c>` · `maintenance_status <c> [--openmetrics]` · `process_metrics [--openmetrics]` · `maintenance` |
| 快照 | `snapshot` · `snapshot_incremental` · `verify_snapshot` · `restore_snapshot` |
| 预热/回滚 | `promote <live> <temp> <suffix>` · `restore <live>` · `temps` · `backups <live>` |
| 引擎默认值 | `set_default_hnsw` / `get_default_hnsw` · `set_default_ivf` / `get_default_ivf` · `set_default_quant` / `get_default_quant` |

`create`/`drop`/`upsert`/`delete`/payload 四命令/`index_create`/`txn` 成功时输出影响量
（`{"created":…}`、`{"upserted":N}`、`{"updated":"id"}` …）；`count`、`has_*`、`bulk_loading`
输出 `1`/`0`。

`health` 输出 `HealthStatus`；`version` 输出 `{"cli","engine","name"}`，`version --engine`
只打印引擎版本串（供 `$(simvec ./data version --engine)` 使用），注意它与启动参数 `-V`
（CLI 自身版本）不同；`kinds` 输出引擎支持的向量种类数组。

## 向量写法

`vector` 字段（单空间集合）与 `vectors` 映射里的值共用同一套解析：

| 布局 | 写法 |
|---|---|
| Dense | `[1,0,0]` 或 `{"Dense":[1,0,0]}` |
| Sparse | `{"Sparse":{"indices":[1,5],"values":[1.0,0.5]}}`，紧凑形式 `{"Sparse":[[1,1.0],[5,0.5]]}`，或裸 `{"indices":…,"values":…}` |
| Multi | `[[1,0],[0,1]]`（自动推断 `dim`）或 `{"Multi":{"flat":[1,0,0,1],"dim":2}}` |

`search_vector` 的 `<query>` 可以是 `[1,0]`，也可以是上述任意向量对象；命名空间用
`--space <name>` 指定（单空间集合的空间名是空串）。

## search_vector

```text
search_vector <collection> <query> [--space S] [--limit N] [--offset N]
              [--radius R] [--max-results N] [--threshold T] [--no-threshold]
              [--filter JSON] [--nprobe N]
              [--with-payload[=on|off]] [--with-vector[=on|off]]
              [--no-payload] [--no-vector]
```

- `--radius` 映射 `SearchMode::Range`，与 `--threshold` **互斥**；`--max-results` 只与 `--radius` 搭配。
- `--threshold` 与 `--no-threshold` **互斥**（旧版会静默丢弃阈值，已修正）。
- 负分空间（`Dot`/`Manhattan`）必须用 `--threshold` 限定分数下界。
- 兼容旧的位置写法：`search_vector <c> <query> on off`（依次为 with_payload / with_vector），新脚本建议用显式开关。

## import / export

```text
import <c> <path|-> [--format auto|json|jsonl|csv] [--batch-size N]
                   [--id-field F] [--vector-field F] [--vector-sep C] [--space S]
                   [--infer-types]
export <c> <path|-> [--format json|jsonl|csv] [--batch-size N] [--limit N]
                   [--filter JSON] [--with-payload on|off] [--with-vector on|off]
```

- `-` 表示 stdin/stdout。**批处理会话里 stdin 属于脚本**，因此 `import -` 会直接报错，
  请改用文件路径。
- 导出记录形状：`{"id":…,"vectors":{space:{"Dense"|"Sparse"|"Multi":…}},"payload":{…}}`，
  可直接回灌 `import`。
- CSV 列为 `id,vector,payload`：`vector` 单元格是 JSON 数组（或 `--vector-sep` 分隔的数字），
  `payload` 单元格是 JSON 对象；导入时其余列成为字符串 payload 字段。
- CSV 只覆盖单空间集合；命名集合请用 `jsonl`，否则报用法错误（不静默丢弃空间）。
- CSV 单元格默认**一律当字符串**，round-trip 可预测。`--infer-types` 打开后按序还原
  `true/false`→布尔、`null`→null、整数/浮点→数字，其余保留字符串；为避免静默改号，
  带前导零的数字串（如 `007`）仍保持字符串。

## 输入与输出

- 一行一条命令；JSON 中的引号和空格由引号感知切词器保护。
- 未闭合引号会进入续行输入，提示符为 `...>`。
- 以 `#` 开头的行是注释。
- 结果默认紧凑 JSON；`.mode`/`--mode` 可切 `pretty`（缩进）、`jsonl`（一行一条）、
  `csv`（表头 + 行）、`table`（对齐表格）、`raw`（只出 payload）、`agent`（紧凑 Markdown）。`--max-rows`/`.max-rows`
  只截断数据行，并在 stderr 报告 `-- truncated K of N rows`。
- `table` 每列宽度取表头与单元格显示宽度的最大值（上限 48，超出用 `~` 截断；ASCII 记 1、
  非 ASCII 记 2），数字右对齐、其余左对齐，分隔行只用 `-` 与 `+` 以便 `grep`/`awk`；非对象
  数组退化成单列 `value`，标量结果退化成紧凑 JSON。`.max-width`/`--max-width` 进一步约束整行总宽
 （含分隔符），超限时从最宽列开始收缩，下限 8 列；默认不限，保持历史布局不变。
- `.tables` 默认仍是集合名数组，`.tables -v` 输出每集合一行详情（存活数、空间数、示例空间与索引信息），
  走统一输出器渲染，可重定向与切换模式。`explain <c> <query_json>` 只解析不执行，输出检索模式、
  有效行数、分数界、过滤与探测参数，命名集合提示用 `spaces` 看分空间详情，并附带维护健康与
  ANN 摘要（`maintenance`/`ann`/`collection_status`/`published_index`，状态查询失败时缺席）；带 `--exec` 则实际执行
  一次检索并在计划上追加 `execution`（实际路径、重试次数、HNSW 探测候选数、耗时）。
- `metrics <c> --openmetrics`、`maintenance_status <c> --openmetrics` 与 `process_metrics --openmetrics` 输出纯文本 Prometheus/OpenMetrics
  格式（含 trailing 窗口摘要），不跟随 JSON 输出模式；不带该参数仍输出 JSON。
- 错误、帮助（除显式 `.help`）、计时与统计走 stderr，不跟随 `.output` 重定向。

## Agent 模式

管道驱动且命中 agent 环境变量、标准输出非终端、又未显式指定 `--mode` 时，结果自动切为
紧凑 Markdown（`--agent` 强制开，`--no-agent` 强制关，`SIMVEC_AGENT_MODE=1` 等价强制开）。
显式 `--mode`/`.mode` 永远优先，老脚本无感知。

* 行形态：对象数组取并集列，标量数组退化为单列 `value`，标量退化为紧凑行；表头只写字段名，
  单元格转义 `|` 与换行，空值渲染为 `NULL`。
* 截断：默认 `200` 行 / `65536` 字节 / `1000` 字符，`0/-1/off` 为无限；超限只印首/末 `20` 行
  加省略标记行，`40` 行以下全印但注帽；向量单元格保留前缀并注明维数，`export` 走全量不受影响。
* 校验：顺序相关的 `FNV-1a` 十六进制哈希覆盖全量结果，空与小结果同样给出；`10` 行以上注总数，
  超限注放开方法（`.max-rows 0` / `.max-bytes 0`）。
* 状态：`.show` 输出开关与来源、当前模式、三维上限与集合概要；`.tables` 保持集合名数组不变；
  `.help agent` 输出完整规则。

## 测试

```sh
cargo test -p simvec-cli
```

七组集成测试：`coverage`（每命令最小路径，含 `explain`）、`errors`（退出码矩阵，含 `9` 只读）、
`modes`（输出模式、截断与总宽）、`layouts`（dense/sparse/multi/named）、`import_export`
（三格式回环与 `--infer-types`）、`session`（点命令、冒号别名、启动文件、历史覆盖、agent 探测与退出码保留）、
`agent`（自动探测、强制开关、三维截断、hash、`.show`）。
