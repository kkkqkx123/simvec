# CLI 完整性收口（C 批次 + D 批次）

> 输入：《simvec CLI 功能盘点与完整性分析》（65 条命令逐条实测 + 与 `LocalVectorEngine`
> 公开 API、C ABI、ladybug `tools/shell` 三方对照）。
>
> - **C 批次**：只动 `cli/`，外加 `src/lib.rs` 一行 re-export；不碰存储、索引、WAL、
>   C ABI 与任何绑定。
> - **D 批次**（§7）：C 批次测试暴露出的两个跨包问题——`replay_wal` 的墓碑落盘顺序
>   （核心存储层，一处 + 回归测试）与 CLI 与根 workspace 共用 `target/` 导致的
>   `serde_json` 双份编译（构建配置与文档）。

## 范围判定

判定为「CLI 自身缺陷，可直接修」：P0 四项（帮助退出码、`--threshold` 静默丢弃、
`scroll` 游标语义、`.help` 静默成功）、P1 九项中除「核心缺同步访问器」以外的全部，
以及 P0/P1 能力缺口（引擎级存储调优、批量装载、空间清单、文件化输入、导入导出、
输出模式、退出码分类、脚本入口）。

判定为「不在本批次」的项与理由，见文末 §4。核心侧只允许一处改动：`verify_snapshot`
在 crate 根部 re-export，消除 CLI 深入 `simvec::storage` 的越界引用（AGENTS.md
§API rules 第 26 条）。

## 1. 任务清单

| ID | 任务 | 优先级 | 落点 | 验收 |
|---|---|---|---|---|
| C1 | 错误类型带分类，退出码 0/2/3/4/5/6/7/8 与 `VectorSearchError` 变体对齐 | P0 | `cli/src/error.rs` | `create` 缺参→2；集合不存在→3；已存在→4；坏 JSON→2；`CorruptData`→6；`CapacityExceeded`→7 |
| C2 | 输出层：`json`/`pretty`/`jsonl`/`csv`/`raw` 五模式 + `--max-rows` 截断 + 行数/字节统计 | P1 | `cli/src/output.rs` | 同一 `search` 结果在五模式下均可读；截断只截数据且在 stderr 报告被截行数 |
| C3 | 向量入参宽松解析：`[1,0]`、`{"Dense":[…]}`、`{"Sparse":{indices,values}}`、`{"Sparse":[[i,v],…]}`、`{"Multi":{"flat",dim}}`、`{"Multi":[[…],[…]]}` | P1 | `cli/src/dto.rs` | 六种写法等价；`Multi` 嵌套数组自动求 `dim`，无需手填 |
| C4 | 帮助通道集中：显式帮助走 stdout，错误附带的 usage 走 stderr；未知目标返回非零 | P0 | `cli/src/commands.rs`、`shell.rs`、`lib.rs` | `simvec d ".help" 2>/dev/null` 有输出；`.help bogus` 退出 2 |
| C5 | `search_vector` 重做：显式 `--with-payload/--with-vector/--no-*`、`--space`、`--filter`、`--nprobe`，稀疏/多向量可直接传；`--radius` 与 `--threshold`、`--threshold` 与 `--no-threshold` 均报互斥 | P0 | `cli/src/commands.rs` | `--threshold 0.9 --no-threshold` 退出 2；sparse 集合可用 `search_vector` 一条命令检索 |
| C6 | `scroll` 游标语义：帮助写明 id 游标并接受 `after <id>` 关键字形式 | P0 | `commands.rs` | `scroll docs 2 after b` 与 `scroll docs 2 b` 等价；帮助串不再称 `offset` |
| C7 | 写入反馈：`create`/`drop`/`upsert`/`delete`/payload 四命令/`txn` 输出影响量 JSON | P1 | `commands.rs` | `upsert` 输出 `{"upserted":N}`；空操作也输出 0 |
| C8 | 新命令：`bulk_loading`、`spaces`、`path` | P0 | `commands.rs` | `bulk_loading c on` 输出 1；`spaces c` 合并 config 与 `by_space`；`path` 输出根目录 |
| C9 | `import`/`export`：JSON/JSONL/CSV 双向，`-` 读 stdin，`--batch-size` 分批 | P1 | `cli/src/loader.rs` + `commands.rs` | 三格式 round-trip 条数与向量一致；CSV 引号/CRLF 正确 |
| C10 | Shell：`.path`、`.max-rows`、`.stats`、`.mode` 五模式、未知命令最近邻建议、`.echo` 只回显引擎命令、退出码透传 | P1 | `cli/src/shell.rs`、`cli/src/suggest.rs` | `serch` → 提示 `search`；`.stats on` 输出 rows/bytes/ms |
| C11 | 启动参数：`--storage`、`--storage-file`、`-f/--file`、`--error-format text|json`、`--max-rows`、`--stats`、`--` 终止符 | P0 | `cli/src/lib.rs` | `--storage '{"wal_segment_bytes":…}'` 生效；`--` 后目录名可带 `-`；`-f script` 执行脚本 |
| C12 | 核心边界：根部 re-export `verify_snapshot`，CLI 改从根导入 | P1 | `src/lib.rs`、`commands.rs` | `grep -r "simvec::storage" cli/src` 为空 |
| C13 | 测试：更新既有 smoke，新增覆盖/错误码/输出模式/布局/导入导出五组 | P1 | `cli/tests/` | `cargo test -p simvec-cli` 全绿，命令覆盖 ≥ 40 条 |
| C14 | 文档：`cli/README.md` 全命令表 + 陷阱、根 README 双语 §CLI、AGENTS.md 第 26 条 | P1 | `cli/README.md`、`README.md`、`README_zh.md`、`AGENTS.md` | 帮助表与 README 表逐条一致 |

## 2. 修改方案

### 2.1 错误与退出码（C1）

`CliError` 由「纯字符串」升级为「字符串 + `ErrorKind`」，`ErrorKind` 与进程退出码一一
对应，`From<VectorSearchError>` 做变体映射：

| `ErrorKind` | 退出码 | 触发 |
|---|---|---|
| `Internal` | 1 | 兜底（引擎 `Internal`、序列化失败） |
| `Usage` | 2 | 参数缺失/多余、未知选项、JSON 语法错、互斥冲突 |
| `NotFound` | 3 | `CollectionNotFound`、`point not found` |
| `Exists` | 4 | `CollectionAlreadyExists` |
| `Invalid` | 5 | `InvalidConfig`/`InvalidVectorDimension`/`InvalidPointId`/`Filter`/`UnsupportedMetric`/`NonFiniteElement` |
| `Corrupt` | 6 | `CorruptData`/`CollectionIncomplete` |
| `Capacity` | 7 | `CapacityExceeded`/`InsufficientSpace` |
| `Io` | 8 | `Io` |

`CliError::new`（旧调用点）保留为 `Internal`，新增 `usage`/`invalid`/`not_found` 构造器，
`require()` 等参数错误改走 `usage`。Shell 记录最后一个错误的退出码而不是布尔位。

### 2.2 输出层（C2）

`Output` 内部改为「先转 `serde_json::Value`，再按模式渲染」，避免五套 `Serialize` 分支：

- `json`：紧凑单行；`pretty`：缩进（两者保持现状，兼容既有脚本）。
- `jsonl`：数组逐元素一行；非数组单行。
- `csv`：数组的元素为对象时取首对象键序做表头（缺失字段留空），标量数组单列，非数组退化为 JSON；字段按 RFC4180 加引号。
- `raw`：对象取 `payload` 字段（无则整对象），数组逐元素取，适合 `jq -r` 之外的人读场景。
- `--max-rows N`：只截断数据行（`json`/`pretty` 截数组），stderr 输出 `-- truncated N of M rows`。
- 每次 `print_value` 记录 `rows`/`bytes`，供 `.stats` 与 `--stats` 使用。

### 2.3 DTO 宽松化（C3）

`PointDto`/`QueryDto` 的向量字段由强类型改为 `serde_json::Value`，由
`dto::vector_data_from_value` 归一：纯数字数组→`Dense`；二维数组→`Multi`
（自动 `MultiVector::try_new` 求 `dim`）；`{"Dense":…}`/`{"Sparse":{…}}`/`{"Multi":{…}}`
按外部标签解析；`Sparse` 额外接受 `[[index,value],…]` 紧凑表。这样同时修掉
“稀疏集合误用 `vector` 字段被当成 Dense”的间接报错，因为 `vector` 现在能直接承载
`{"Sparse":…}`。

### 2.4 帮助通道（C4）

`commands::help_text(Option<&str>) -> Result<String, CliError>` 取代直接 `eprintln!`：
显式请求（`-h`、`.help`、`.help <cmd>`）由调用方写 stdout；未知目标返回
`CliError::usage`，退出码 2；错误附带的 usage 仍写 stderr。点命令帮助同构。

### 2.5 `search_vector`（C5）

参数表改为显式开关，位置参数仅保留 `<collection> <query>`：

```
search_vector <collection> <query> [--space NAME] [--limit N] [--offset N]
              [--radius R] [--max-results N] [--threshold T] [--no-threshold]
              [--filter JSON] [--nprobe N]
              [--with-payload[=BOOL]] [--with-vector[=BOOL]] [--no-payload] [--no-vector]
              [legacy: BOOL BOOL]
```

`<query>` 走 2.3 的宽松解析，因此 `{"Sparse":…}`/`{"Multi":…}` 均可；`--space`
指定目标空间（默认空间名为空串）。互斥校验在构造查询前完成：`--radius` 与
`--threshold`、`--threshold` 与 `--no-threshold` 两两互斥，`--radius` 配
`--max-results` 合法。

### 2.6 写入反馈（C7）

| 命令 | 输出 |
|---|---|
| `create` | `{"created":"<name>"}` |
| `drop` | `{"dropped":"<name>"}` |
| `upsert` | `{"upserted":N}`（N 为输入点数，引擎侧为整批原子写） |
| `delete` | `{"deleted":N}` |
| `set_payload`/`merge_payload`/`set_field`/`delete_keys` | `{"updated":"<id>"}` |
| `txn` | `{"applied":N}` |

失败路径不变（`Err` + 非零退出码），因此“静默”只在成功时被消除。

### 2.7 新命令（C8）

- `bulk_loading <collection> on|off` → `set_bulk_loading`，回显布尔。
- `spaces <collection>`：合并 `collection_config().vectors`（每空间 `kind`/`vector_size`/
  `distance`/`index`/`quantization`）与 `maintenance_status().by_space`（`persisted_lsn`/
  `ann_trained`/`ann_needs_rebuild`/`quantization`/`garbage_ratio`/`live_count`），
  每空间一行 JSON。单空间集合输出一行，命名集合输出 N 行。
- `path`：`root_dir()`，供脚本与交互态确认上下文。

### 2.8 导入导出（C9）

`cli/src/loader.rs`：读取侧按扩展名/`--format` 选 `json`（整文件数组）、`jsonl`
（逐行，空行跳过）、`csv`（RFC4180，支持引号内逗号与 CRLF）；写入侧支持
`json`/`jsonl`/`csv`。CSV 列映射：`--id-field`（默认 `id`）、`--vector-field`
（默认 `vector`，单元格可为 `[1,0,0]` 或 `1;0;0`）、`--vector-sep`（默认 `;`），
其余列成为字符串 payload。`-` 表示 stdin。`--batch-size`（默认 1000）分批
`upsert_batch`；`export` 用 `scroll` 游标分批拉取，`--filter` 走 `scroll_by_filter`。

### 2.9 Shell 与启动参数（C10/C11）

新增点命令 `.path`、`.max-rows <N|off>`、`.stats on|off`；`.mode` 扩展为五模式；
`.echo` 只回显引擎命令；未知命令用 Damerau-Levenshtein 距离 ≤2（或长度 40% 内）给出
最近邻建议。启动参数新增 `--storage`、`--storage-file`（二者互斥，走
`open_with_storage`）、`-f/--file`（脚本）、`--error-format text|json`、`--max-rows`、
`--stats`、`--` 终止符；帮助写 stdout，usage 错误写 stderr 且退出 2。

### 2.10 测试与文档（C13/C14）

测试五组：`coverage.rs`（每命令最小成功路径）、`errors.rs`（退出码矩阵）、
`modes.rs`（六输出模式 + 截断）、`layouts.rs`（dense/sparse/multi/named 端到端）、
`import_export.rs`（三格式 round-trip）。文档：`cli/README.md` 改为全命令表 +
陷阱小节；根 README 双语 §CLI 补 `--storage`、退出码、批处理 bail 默认；AGENTS.md
§API rules 第 26 条补「新增命令需同步 COMMANDS 表、README 与 tests；缺 API 时先在
根部 re-export」。

## 3. 执行顺序与验收

1. C12（边界）→ C1（错误/退出码）→ C2（输出）→ C3（DTO）：基础设施，先行。
2. C4/C5/C6/C7 → C8 → C9：命令层。
3. C10/C11：壳与启动参数。
4. C13（测试）→ C14（文档）。

验收口径：`cargo build -p simvec-cli` 与
`cargo test -p simvec-cli` 全绿；§1 表中每条验收项有对应断言或实测
记录；`grep -r "simvec::storage" cli/src` 为空；`docs/plan` 本文件的状态列与本批次
实际落地一致。

## 4. 落地状态

`cargo build -p simvec-cli` 零告警；
`cargo test -p simvec-cli` **71 项全绿**
（7 单测 + 64 集成，含 E/F 批次新增 7 项），`COMMANDS` 表 58 条引擎命令与 20 条点命令**逐条有测试引用**
（脚本核对：missing 为空）。
`cargo test -p simvec --lib` 533 项通过、`cargo test -p simvec --tests` 25 个测试二进制
全绿；核心改动仅 §5/§7.1 一处（`replay_wal`），另新增 2 条墓碑回归。

| ID | 状态 | 落地位置 / 备注 |
|---|---|---|
| C1 | ✅ | `error.rs`：`ErrorKind` 8 类；`Usage`/`NotFound`/`Exists`/`Invalid`/`Corrupt`/`Capacity`/`Io`；Shell 保留首个错误码 |
| C2 | ✅ | `output.rs`：5 模式 + `--max-rows` + rows/bytes 统计；CSV 表头 id 前置 |
| C3 | ✅ | `dto.rs`：`vector_data` 六种写法；稀疏 `[[i,v]]` 紧凑表；`Multi` 自动求 `dim` |
| C4 | ✅ | `commands::help_text` + `shell::dot_help_text` 返回文本，调用方决定通道；未知目标 → 2 |
| C5 | ✅ | `parse_search_vector`：`--space/--filter/--nprobe/--with-*/--no-*`，两组互斥校验 |
| C6 | ✅ | `parse_cursor`：`after <id>` 或裸 `<id>`；帮助串改为 `[after <id>]` |
| C7 | ✅ | 写入类命令输出 `created/dropped/upserted/deleted/updated/applied` |
| C8 | ✅ | `bulk_loading`、`spaces`、`path` |
| C9 | ✅ | `loader.rs`：json/jsonl/csv 双向、`-` 读 stdin、`--batch-size`、RFC4180 |
| C10 | ✅ | `.path/.max-rows/.stats/.mode(5)`、`suggest.rs` 最近邻、`.echo` 只回显引擎命令 |
| C11 | ✅ | `lib.rs`：`--storage/--storage-file/-f/--error-format/--max-rows/--stats/--` |
| C12 | ✅ | `src/lib.rs` 根部 re-export；CLI 从 crate 根导入 |
| C13 | ✅ | `coverage/errors/modes/layouts/import_export/session` 六组 + 更新 smoke；55/55 引擎命令、18/18 点命令均有测试 |
| C14 | ✅ | `cli/README.md` 全表、根 README（中英）§CLI、`AGENTS.md` §API rules |

## 5. 阻塞发现：删除后重启丢集合（已修）

写删除类测试时发现一个**与 CLI 无关、纯库层即可复现**的墓碑一致性问题：
一次删除之后，**第二次**打开集合会被判为损坏并被隔离为 `<name>.suspect-<ts>`，
即用户视角是"删了一个点，重启两次后整个集合消失"。

最小复现（默认 `StorageConfig`，无 CLI 参与）：

```
create docs(vector_size=2, Cosine, Flat); upsert [a, b]; delete [a]; 关闭
open #1 -> ok, count=1                （重放 WAL）
open #2 -> open 返回 Ok，但 docs 被重命名为 docs.suspect-<ts>
           真实错误：corrupt data: tombstone segment files record 0 deletes, meta records 1
```

- 报错点：`src/storage/tombstones.rs` 的 `load_segments`（`bits.count_ones() != expected_tombstones`）。
- 根因有三层，缺一不可：
  1. 墓碑位图只在 checkpoint 的 `flush_segment` 里写盘（`store_maintenance.rs`）；
  2. `replay_wal` 结尾把重放后的 `meta.tombstone_count` 直接 `meta.save()` 落盘
     （`store_open.rs`），**先于**任何位图写入；
  3. 重放把每个 segment 的 applied 顶点设成持久化顶点，于是紧接着的 checkpoint 走
     `frontier <= persisted` 的早退分支，**永远不会**补写这些位图。
  所以进程在"重放完成、下一次真正产生新字节的 checkpoint 之前"退出，磁盘上就留下
  **meta 说 1 条删除、tombstones.bin 记录 0 条** 的分裂状态。
- 附带陷阱：`apply_records_locked` 在应用删除时**就地**递增 `meta.tombstone_count`
  （`store_write.rs`），所以"重放后再和内存里的 meta 比"永远相等，检测不到陈旧；
  判定基准必须取自**重放之前**。
- 修复（`store_open.rs::replay_wal`）：进入重放循环前 `load_full()` 快照墓碑表；
  重放后若与当前表不是同一份（`Arc::ptr_eq`，表的写入一律 copy-on-write，所以身份即
  脏标记），先逐 segment `save_segment` 落位图，再 `meta.save()` 落计数，保证"位图先于
  计数"。只写覆盖 `next_slot` 的 segment（位不可能落在未分配槽位），代价与该代**有数据**
  的 segment 数成正比，且只在崩溃窗口触发，稳态两次引用计数自增。
  选择身份比较而非 `count_ones()` 比较：后者今天也能挡住原缺陷（重放总会从 generation
  floor 重放所有删除，计数不符即触发），但它隐含依赖"每次打开都完整重放"这个不变量，
  而身份比较直接回答"这张表动过没有"。
- 回归：`tests/tombstone_checkpoint.rs::delete_without_checkpoint_survives_two_restarts`
  （两次重启）与 `replayed_delete_then_slot_reuse_keeps_the_bitmap_in_sync`
  （重放的删除 + 槽位复用后，位图必须跟着移动）；CLI 侧
  `coverage::write_commands_report_counts` 改回**逐条进程**，同一序列再以第三个进程复开。
- 未采纳的两条备选（留档，供后续收紧）：重放路径不回写高于位图的计数（把发布推迟到
  下一次 checkpoint）；打开时把"meta 与位图不一致"降级为可重建而非判损坏。二者都要
  改动不变量语义，需配 `SIMVEC_FAULT` 全矩阵评审。
- 佐证：同一序列在末尾追加一次 `compact`（重写新 generation 并
  `TombstoneBits::save_segments`）后连续三次打开都正常；只跑 `maintenance` 无效，
  因为扫描只是入队、进程随即退出——这也解释了为什么既有测试全绿：它们都在 `drop`
  前显式 `checkpoint()`，恰好绕开了"重放后没有新字节"的窗口。
- 影响：任何"删除后跨进程重启两次"的用法都会丢集合；CLI 的 `delete`/`delete_filter`
  直接暴露该风险。

## 6. 不在本批次（附理由）

| 项 | 理由 |
|---|---|
| 行编辑、历史文件、Tab 补全、Ctrl-R、Ctrl-C 中断 | 需引入 `rustyline` 一类依赖或 `unsafe` 信号处理；CLI 现状是零依赖单包，属独立评审 |
| `--read-only` | `LocalVectorEngine` 无同步只读打开入口，须先改核心；CLI 不得自行绕过 |
| `health` / `version --engine` / `supported_kinds` | 仅存在于 async `VectorEngine` trait，同步面缺访问器，属核心改动 |
| `table`/`box` 渲染与列宽截断 | CSV/raw 已覆盖机器与人读两条路径，表格渲染属体验项 |
| agent 模式自动探测（`CLAUDECODE` 等环境变量） | 本批已提供 `--error-format json` 作为机器可读错误通道，自动探测留待后续 |
| CSV 类型推断（数字/布尔列还原为 JSON 标量） | 先保证 round-trip 可预测（列一律字符串），类型推断需显式 schema 参数 |

## 7. D 批次（C 批次测试暴露的两个跨包问题）

C 批次把"每条命令单独立进程跑一遍"作为回归口径后，两个此前被测试习惯掩盖的问题浮出来。
两项都不在最初的范围判定里，但都属于"不修则 CLI 的删除语义/验证口径不可信"，故补做。

| ID | 任务 | 落点 | 验收 |
|---|---|---|---|
| D1 | 重放路径的墓碑位图必须先于 `meta.tombstone_count` 落盘 | `src/storage/store_open.rs::replay_wal`、`tests/tombstone_checkpoint.rs` | `delete` 后不 checkpoint，连续两次 `CollectionStore::open` 成功且 `count`/`get` 一致；槽位复用后位图随之移动 |
| D2 | CLI 构建产物隔离到 `target/cli`，消除与根 workspace 的 `serde_json` 双份编译 | `scripts/build-cli.sh`、`AGENTS.md`、`cli/README.md`、`README.md`、`README_zh.md` | `cargo test -p simvec --tests` 在 CLI 构建前后都全绿，不再出现 "multiple different versions of serde_json" |

### 7.1 D1 墓碑落盘顺序

详见 §5（根因、修复、回归、未采纳的备选）。要点：`replay_wal` 里"重放后的计数"会与
"位图"分裂，而 checkpoint 因 `frontier <= persisted` 早退永远不会补写；修复是在重放前
快照持久化计数，分歧时先写位图再写 meta。改动约 20 行 + 2 条跨重启回归。

### 7.2 D2 构建产物隔离

`cli/` 是独立 Cargo workspace（自带 `cli/Cargo.lock`），AGENTS.md 原先让两者共用
`--target-dir target`。两个 workspace 对 `serde_json` 的 feature 归一不同，cargo 会各编
一份并放进同一个 `target/debug/deps`；此后 `cargo test -p simvec --tests` 会把测试
crate 的 `serde_json::Value` 与 `simvec` 导出的 `Payload` 判成不同类型，报
"multiple different versions of crate `serde_json`"，且两条版本号完全相同，极易误判为
代码问题。`cargo clean -p serde_json --target-dir target` 可临时恢复，但只要再构建 CLI
就会复现。故把 CLI 产物固定到 `target/cli`，并在 AGENTS.md / cli/README.md 写明原因。

> **已被 §9 取代**：把两个 workspace 合成一个后，`serde_json` 只剩一份解析，
> `target/cli` 隔离不再需要，`scripts/build-cli.sh` 与产物路径均已回到 `target/`。


### 7.3 D 批次验证

- `cargo test -p simvec --lib`：533 项通过。
- `cargo test -p simvec --tests --target-dir target`：全部 `test result: ok`（含新增
  `delete_without_checkpoint_survives_two_restarts`）。
- `cargo test -p simvec-cli`：D 批次当时 64 项全绿；
  `coverage::write_commands_report_counts` 已改回逐条进程执行。

## 8. E 批次：§6 遗留项的收口

§6 列出了六项"不在 C/D 批次"的能力缺口。本节给出它们的修改方案并按序落地。
判定标准没变：能在 CLI 内解决的就地解决；需要核心配合的只加最小同步访问器；
凡是会改变存储语义或引入不可控风险的，继续留白并写明理由。

| ID | 任务 | 落点 | 验收 |
|---|---|---|---|
| E1 | `table` 输出模式：对象数组渲染成对齐表格 | `cli/src/output.rs` | `--mode table` 下 `search`/`list`/`info` 均可读；列宽上限 48 且用 `~` 截断；数字右对齐；空结果仍输出 `[]` |
| E2 | agent 模式自动探测 + `.error-format` | `cli/src/lib.rs`、`cli/src/shell.rs` | `CLAUDECODE=1 simvec d "count nope"` 的 stderr 是单行 JSON；`--error-format text` 可覆盖 |
| E3 | 引擎内省：`health`、`version [--engine]`、`kinds` | `src/engine/core.rs`、`cli/src/commands.rs` | 三条命令分别输出 `HealthStatus`、版本三元组/裸版本串、`["dense","sparse","multi"]`（`VectorKind::as_name()` 返回小写） |
| E4 | `import ... --infer-types`：CSV 单元格类型还原 | `cli/src/loader.rs` | 默认全字符串不变；加标志后 `42`/`3.5`/`true`/`null` 变成 JSON 数字/布尔/null，其余仍是字符串 |
| E5 | `--read-only` / `.read-only`：会话级写保护 | `cli/src/lib.rs`、`cli/src/shell.rs`、`cli/src/commands.rs` | 只读会话里任何写命令报错并退出 `9`，读命令不受影响；`.read-only off` 可解除 |
| E6 | rustyline REPL：行编辑、历史、补全、Ctrl-C | `cli/Cargo.toml`、`cli/src/repl.rs`、`cli/src/shell.rs` | 交互态有历史文件；Tab 补齐命令与集合名；Ctrl-C 丢弃当前行不退出；非 TTY 不启用 |

### 8.1 E1 表格渲染

新增 `OutputMode::Table`（`.mode table` / `--mode table`）。实现放在 `output.rs` 的
`render_table`，与 `render_csv` 共用"对象数组取并集列"的逻辑，差异是：

- 每列宽度 = 表头与各单元格显示宽度的最大值，上限 48；超宽用 `~` 截断（先算宽度再裁字符，
  避免按字节切坏 UTF-8）。
- 显示宽度：ASCII 记 1、非 ASCII 记 2（覆盖 CJK；带音标的拉丁字符会偏宽，但不会错位到串行）。
- 数字右对齐，其余左对齐；`null` 渲染为空串，对象/数组用紧凑 JSON。
- 分隔行用 `-` + `+`，不引入 box-drawing 字符，方便 `grep`/`awk`。
- 非对象数组退化成单列 `value`；标量结果退化成紧凑 JSON（与 `json` 模式一致）。

### 8.2 E2 agent 模式

`--error-format` 取值从 `text|json` 扩展为 `auto|text|json`，默认 `auto`：命中
`SIMVEC_AGENT`、`CLAUDECODE`、`CURSOR_AGENT`、`CODEX_SANDBOX` 任一环境变量（值非空且
不是 `0`/`false`）时按 `json` 输出错误，否则 `text`。显式 `text`/`json` 永远优先，
所以脚本行为可预测。新增 `.error-format auto|text|json` 允许会话内切换。

只影响**错误**通道：结果格式与退出码不变，因此既有人读脚本不受影响，agent 也能稳定
解析失败原因（`{"error":{"kind","code","message"}}`）。

### 8.3 E3 引擎内省

`VectorEngine`（async trait）已有 `name`/`version`/`supported_kinds`/`supports_named_spaces`/
`health_check`，但同步的 `LocalVectorEngine` 上没有，CLI 又不得依赖 async trait。做法是在
`src/engine/core.rs` 补同名（`health` 为避免与 `health_check` 混淆单独命名）的同步方法，
并让 trait 实现委托过去，保证两条路径只有一个事实来源：

```rust
pub fn engine_name(&self) -> &'static str
pub fn engine_version(&self) -> &'static str
pub fn supported_kinds(&self) -> Vec<VectorKind>
pub fn supports_named_spaces(&self) -> bool
pub fn health(&self) -> HealthStatus
```

CLI 三条命令：`health`（序列化 `HealthStatus`）、`version`（`{cli,engine,name}`，
`--engine` 时只打印版本串，便于 `$(simvec version --engine)`）、`kinds`（kind 名数组）。

### 8.4 E4 CSV 类型推断

`ImportOptions` 增加 `infer_types`。CSV 读取时默认仍把每格当字符串（round-trip 可预测），
`--infer-types` 打开后按序尝试：空串→跳过字段、`true/false`→布尔、`null`→null、
整数/浮点（`f64` 解析成功且非 `NaN`/`inf`）→数字，其余保留字符串。数字解析要求整串匹配，
避免 `"007"` 变 7 时静默改号——因此**前导零的数字串保持字符串**。

### 8.5 E5 只读会话

`--read-only` 与 `.read-only on|off` 维护一个 shell 级开关。写命令清单集中在
`commands::WRITE_COMMANDS`（create/drop/upsert/delete/delete_filter/payload 四命令/
update_vectors/index_create/index_drop/txn/build_index/build_quant/drop_index/drop_published/
compact/drain_pending/bulk_loading/promote/restore/import/set_default_*），只读会话里直接
`ErrorKind::ReadOnly`，退出码 `9`（新增，`9 read-only` 写进帮助与 README）。

明确边界：这是**会话护栏**，不是存储层只读打开——引擎仍以读写方式持有 `flock`。真正的
只读打开需要核心提供不带写锁的 `open`，属于存储语义改动，继续留白（§6 原条目保留）。

### 8.6 E6 交互式 REPL

引入 `rustyline`（MIT，纯 Rust，无 unsafe 暴露面），新增 `cli/src/repl.rs`：

- 历史：`$SIMVEC_HISTORY`，否则 `$XDG_STATE_HOME/simvec/history`，否则 `~/.simvec_history`；
  上限 1000 条，重复行去重，会话结束写回。
- 补全：首 token 补 `.` 命令与引擎命令（含参数原型）；首 token 是集合命令时，第二 token
  补当前集合名；`.read/.output/.open` 补文件路径（`FilenameCompleter`）。
- Ctrl-C：`ReadlineError::Interrupted` → 打印 `^C`、清空续行缓冲、不退出；Ctrl-D → 退出。
- 非 TTY（`--interactive` 但 stdin 是管道）不启用 rustyline，回落到现有的逐行读取，
  避免把转义序列写进管道。

`run_interactive` 改成"先试 REPL，失败再回落"，`rustyline` 初始化失败（无 tty、无 HOME）
不得让进程失败。

### 8.7 验证口径

`cargo test -p simvec-cli` 全绿，新增用例覆盖
E1–E6；`cargo test -p simvec --lib` 保持全绿（E3 只加访问器，不改行为）；`cli/README.md`
的命令表、退出码表、输出模式表与 `COMMANDS`/`DOT_COMMANDS` 逐条对齐。

## 9. F 批次：构建拓扑与发布（单 workspace）

### 9.1 问题

`cli/` 当时是独立 Cargo workspace（`cli/Cargo.toml` 里一张空 `[workspace]` 表），带来三个后果：

1. **两份依赖解析**：同一份源码在两个 workspace 里各解析一次，`serde_json` 分别是
   1.0.145 与 1.0.154，依赖树不可比，也没有任何机制保证两边一致。
2. **D2 的 workaround**：CLI 产物被迫固定到 `target/cli`。原因是两个 workspace 共用
   `target/` 时 `serde_json` 会按不同 feature 归一各编一份，随后 `cargo test -p simvec
   --tests` 报出「multiple different versions of crate `serde_json`」的假类型错误。这是
   隔离症状，不是消除根因。
3. **发布期版本漂移**：`cli/Cargo.toml` 的 `simvec = { version = "0.2.0", path = ".." }`
   必须与根 `Cargo.toml` 手写同步。bump 时漏改一处，`cargo publish -p simvec-cli` 就指向
   一个不存在的引擎版本，或者本地能编、发布被 crates.io 拒绝。

### 9.2 候选架构对比

| 方案 | 依赖版本 | lock / target | 迁移成本 | 结论 |
|---|---|---|---|---|
| A 两个 workspace（当时） | 两份解析，可漂移 | 两份 `Cargo.lock`、两个 target | 0 | 否：三条问题都在 |
| **B 单 workspace，根包留在仓库根（采纳）** | 一份解析；版本单点在 `[workspace.package]` | 一份 lock、一个 target | 只改清单文件 | **采纳** |
| C 单 workspace + `crates/simvec`、`crates/simvec-cli` | 同 B | 同 B | 根包整体搬家：`build.rs` 锚点、`cbindgen.toml`、`include/simvec.h`、六个绑定、`docs/binding-matrix.md`、AGENTS.md 路径同时变 | 暂不 |

选 B 而非 C 的理由：C 的组织收益只是目录美学——本仓库只有两个 Rust crate，`cli/` 与
`bindings/`、`include/`、`docs/` 并列已经表达清楚；而它要把承载 C ABI 的根包整体搬走，
`include/simvec.h` 是 python/js/go/java/r/wasm 六个绑定的硬约定路径，`build.rs` 又以 crate
根为相对锚点，属"零功能收益、高回归风险"的重排。再议条件：Rust crate 数达到 3 个以上
（例如把绑定壳或 xtask 纳入 workspace）时再迁 `crates/`，届时一次性移动并保持单独一个纯
移动提交，便于 review。

### 9.3 清单改动

- 根 `Cargo.toml`：`[workspace] members = ["cli"]`（resolver 2）；新增 `[workspace.package]`
  提供 `version`/`edition`/`rust-version`/`license`/`repository`，两个包一律用
  `*.workspace = true` 继承。`[workspace.dependencies]` 统一 `serde`、`serde_json`、
  `tempfile` 与 `simvec = { path = ".", version = "0.2.0" }`。
- 根 `Cargo.toml` 增加 `exclude = ["bindings/", "vec-bench/", "docs/", "AGENTS.md"]`：
  crates.io 上的引擎包只保留 Rust 消费者需要的文件（`cli/` 作为 workspace 成员由 cargo
  自动排除）。打包结果 256 文件 / 2.7 MiB（压缩 635 KiB）。
- `cli/Cargo.toml`：删掉 `[workspace]` 表；`version.workspace = true`；依赖改
  `simvec.workspace = true` 等。删除 `cli/Cargo.lock`。
- CLI 产物回到 `target/release/simvec`；`scripts/build-cli.sh` 改为
  `cargo build --release -p simvec-cli`。

**唯一不能单点的值**：`[workspace.dependencies].simvec.version`。cargo 打包时拒绝没有
`version` 的 path 依赖（`all dependencies must have a version requirement specified when
packaging`），而 `[workspace.dependencies]` 读不到 `[workspace.package]`。所以它被当作
"唯一允许重复的值"，由发布脚本做一致性校验，漂移即中止。

### 9.4 发布脚本

`scripts/publish.sh` 按单 workspace 重写，职责从"循环两个目录"变成"守住依赖顺序"：

1. **前置校验**：`[workspace.package].version` 与 `[workspace.dependencies].simvec.version`
   必须相等，且两个清单都必须是 `version.workspace = true`（硬编码版本会悄悄发布一个指向
   不存在引擎版本的 shell）。任一不满足即退出 1。
2. **干净树**：真实发布要求 `git status --porcelain` 为空，`--allow-dirty` 可放行；
   `--dry-run` 不检查（不上传）。
3. **去重**：先查 `https://crates.io/api/v1/crates/<name>/<version>`，200 跳过、404 继续。
   非 200/404（429、超时、502）一律视为 `error` 并中止——不能把限流当成"尚未发布"而重复
   发布。
4. **顺序与等待**：发布 `simvec` 后轮询同一接口直到版本可见（默认 300 秒，
   `--wait` / `PUBLISH_WAIT_SECS` 可调），再发布 `simvec-cli`。因为 shell 的 path 依赖在
   打包时会被改写成 registry 依赖，引擎版本没上索引时 `cargo package -p simvec-cli` 直接
   失败（实测：`failed to select a version for the requirement simvec = "^0.2.0"`）。
5. **dry-run 的现实边界**：`--dry-run` 只对引擎做 `cargo publish --dry-run`（打包 + verify
   编译）；shell 在引擎版本未上索引时被跳过并说明原因，不算失败。

### 9.5 验证口径

- `cargo build -p simvec-cli`、`cargo test -p simvec-cli`、`cargo test -p simvec --lib`
  在同一 `target/` 下交替执行，不再出现 `serde_json` 双份（`target/debug/deps` 中
  `libserde_json-*.rlib` 恒为 1 份）。
- `./scripts/publish.sh --dry-run` 打包引擎并 verify 通过；把
  `[workspace.dependencies].simvec.version` 改成别的值时脚本以 1 退出并打印两侧版本。
- `cargo package --list -p simvec` 不含 `cli/`、`bindings/`、`vec-bench/`、`docs/`。

### 9.6 模块文件规范（Rust 2018）

按仓库要求去掉全部 `mod.rs`：9 处 `src/**/mod.rs` 改为同名文件
（`src/storage/postings/mod.rs` → `src/storage/postings.rs` 等），新增的
`cli/tests/common/mod.rs` 也改为 `cli/tests/common.rs`。子模块继续放在同名目录下
（`src/storage/postings/api.rs` 等），无需改声明。

两处显式 `#[path]` 必须一并改成标准模块声明：

- `src/index/hnsw.rs`：`#[path = "hnsw/tests.rs"] mod tests;` → `mod tests;`
  （文件已在 `src/index/hnsw/tests.rs`，默认解析即命中）。
- `src/named_store.rs`：`#[path = "..." ] mod tests;` → `mod named_store_tests;`，文件与
  子目录一并移到 `src/named_store/named_store_tests.rs` 与
  `src/named_store/named_store_tests/`。

原因：`#[path]` 改变子模块的解析基准——加载 `src/named_store_tests.rs` 后，内部的
`mod compaction;` 会去 `src/compaction.rs` 找而不是 `src/named_store_tests/compaction.rs`，
报 `E0583 file not found for module`。去掉 `#[path]`、按 2018 布局放置后消失。
现在 `find . -name mod.rs`（排除 `target/`）结果为 0。

### 9.7 最终验证

| 项目 | 结果 |
|---|---|
| `cargo test -p simvec-cli` | **71 项全绿**（7 单测 + 64 集成），含 E 批次 7 条新用例 |
| `cargo test -p simvec --lib` | **533 项通过**（模块迁移后复测） |
| `cargo test -p simvec --tests` / `cargo check --features c_api` | 全绿 |
| `cargo build -p simvec-cli` 与核心测试交替执行 | `target/debug/deps` 中 `libserde_json-*.rlib` 恒为 1 份 |
| `./scripts/publish.sh --dry-run` | 引擎打包 256 文件 / 2.7 MiB（压缩 635 KiB），verify 编译通过；shell 因引擎版本未上架被正确跳过 |
| 版本漂移演练 | 把 `[workspace.dependencies].simvec.version` 改成 `0.1.9` 后脚本以 1 退出并打印两侧版本 |
| `./scripts/publish.sh --help` / `bash -n` | 输出正确，语法通过 |
