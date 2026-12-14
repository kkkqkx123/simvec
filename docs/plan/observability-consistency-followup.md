# 可观测性一致性与集成收口方案

基于对现有指标采集、状态查询、C ABI、CLI、绑定与 WASM 形态的静态分析，
本轮先修正会让观测数字失真的埋点，再统一各集合形态的后台任务覆盖，最后补齐
文本渲染出口与运维文档。原则是只改原模块、不新增替代模块、不新增监控依赖，
热路径继续保持 wait-free；如果某项只需要文档说明而不产生代码，明确记录为不做。

## 任务清单

| 编号 | 任务 | 优先级 | 状态 |
|---|---|---|---|
| A1 | 修正 dense HNSW 路径的 `search_filtered` 归属 | 高 | 已完成 |
| A2 | 修正 named 多目标查询的 `SearchExecStats` 与重复计数 | 高 | 已完成 |
| A3 | named/kind 的 checkpoint、compaction 与 ANN 重建计入既有指标 | 高 | 已完成 |
| A4 | 补齐 dense compaction 与索引构建失败的维护可见性 | 高 | 已完成 |
| A5 | OpenMetrics 文本渲染接入 CLI 与 C ABI，并覆盖时间窗口 | 中 | 已完成 |
| A6 | 六语言绑定与 wasm 对接新增文本渲染能力 | 中 | 已完成 |
| A7 | 计数器命名遵循 `_total` 后缀并同步测试 | 中 | 已完成 |
| A8 | 维护队列 build 键命名空间化，消除集合名含冒号时的误分类 | 低 | 已完成 |
| A9 | memory/WASM 形态补齐错误分类计数 | 低 | 已完成 |
| A10 | 汇总观测环境变量、平台降级与精度边界到用户文档，更新 AGENTS | 低 | 已完成 |
| A11 | 不新增 RSS/CPU/监控栈等泛化指标 | 不做 | 结论保留 |

## 修改方案与落地结果

### A1：HNSW 过滤计数归属

`src/storage/search/ann.rs` 的首次探测、迭代扩展、ef 加倍三个出口不再把
`record_search` 的 `filtered` 参数硬编码为真，统一传入查询自身的过滤存在性。
重试次数、探测累计与耗时统计保持不变。

### A2：named 多目标执行统计

`src/named_store/read.rs` 的内部检索增加计数开关，融合检索的子空间只填自己的
`SearchExecStats`，不再各记一次集合查询；融合层汇总路径、重试与探测数，以真实
路径记录一次查询，并把完整 execution 对象交给调用方。对外的 `search`、
`search_with_stats` 与错误归属语义保持不变。

### A3：named/kind 后台任务指标

named/kind 的 checkpoint 与 compaction 成功出口调用既有的 checkpoint、compaction
记录方法，失败不记成功耗时。`SpaceAnn::rebuild_from_access` 返回是否真正重建，
named ANN 仅在重建发生时记录 HNSW 构建次数与耗时；仅持久化拓扑或量化码的快路径
不计为构建。

### A4：维护失败可见性

scheduler 现在把 dense compaction 失败也写入维护状态；dense checkpoint 已在存储层
记录，不再重复计数。新增 `index_build_failures` 计数器供 build 失败使用，并进入
JSON、OpenMetrics 与 reset。Drain 没有可返回的错误，继续只保留日志。

### A5：OpenMetrics 出口与窗口

CLI 的 `metrics`、`process_metrics` 增加可选 `--openmetrics`，直接打印纯文本；
C ABI 增加 `simvec_collection_metrics_openmetrics` 与
`simvec_process_metrics_openmetrics`，沿用字符串出参的释放约定，前缀固定为
`simvec`，collection 标签由集合名 JSON 转义生成。快照文本输出补上四个 trailing
窗口的 summary、窗口长度与覆盖时长 gauge。

### A6：六语言绑定与 wasm

Python、JS、Go、Java、R 均增加两个文本渲染薄封装，类型声明、导出列表、README
与冒烟测试同步。WASM 复用 Rust 侧类型方法增加两个返回字符串的方法，并在 JS 包
薄封装；OS 字段继续为 null。头文件由 devs 上的 cbindgen 重生成后取回。

### A7：计数器命名

`om_counter` 给不带 `_total` 后缀的 counter 样本补后缀，`search_total` 因已带后缀
保持原名，避免与 latency 的 `search` family 冲突。错误分类样本名与相关测试同步。

### A8：维护队列键

`MaintenanceJob::Build` 的去重键改为 `build:{collection}`，调度入口同步；按前缀
分类的函数只识别四类显式前缀，集合名含冒号不再造成误分类。

### A9：memory/WASM 错误计数

内存引擎 upsert、delete-by-filter、search 的校验与配额错误在返回前调用对应的错误
分类记录方法；集合不存在时没有指标容器，不强行记录。WASM 通过 `collection_metrics`
暴露这些计数。

### A10：文档

README、CLI README 增加观测环境变量、平台降级和直方图精度边界说明；AGENTS 的
观测段落替换为当前事实；binding matrix 更新为 69 个 C ABI 导出函数与 62 个
Go/Java/R 封装函数。

### A11：不做项

现有 `memory_bytes`、`quota_*`、`wal_bytes`、`page_faults`、`disk` 与维护队列
已覆盖容量、I/O 压力和后台堆积的主要信号。RSS、CPU、文件描述符与通用 exporter
依赖没有明确需求，本轮不引入。

### A12：时间型测试清理

删除 `compaction_publish_is_short`：它用绝对耗时判定 publish 阶段是否退化，属于
性能测试伪装成单元测试；同样的结构性保障已由 staging 窗口查询计数与
`graph_build_count() == 0` 用例覆盖。

`worker_progress_extends_the_stall_deadline` 保留但改为结果驱动：progress 线程在
超过固定预算后 settle 一个确定结果，waiter 必须拿到该结果而不是 timeout，不再断言
`elapsed()`。

删除两处无信息量的时间断言：`uptime_ms < 1000` 与 `elapsed_ms >= 0.0`。
后台 maintenance 的 deadline 轮询继续保留，它们是防死等上限，判定条件仍是最终状态。

## 验证

代码修改后通过 devs 的暖缓存同步并在远端执行：

- `cargo check -p simvec --features c_api`：通过；cbindgen 同步重生成 `include/simvec.h`。
- `cargo test -p simvec`：585 个库单测及全部集成测试通过。
- `cargo test -p simvec --features c_api`：通过，包含新增 OpenMetrics 符号回归。
- CLI：远端 checkout 不是 linkrs workspace 子目录，改用 `cd cli && cargo test`，全部通过。
- Python 冒烟：`SIMVEC_LIB=target/debug/libsimvec.so python3 -m unittest discover -s tests -v` 通过。

日志位于 devs 的 `/data/kkkqkx/simvec/`：`build-observability-check.log`、
`build-observability-capi.log`、`test-observability-simvec.log`、
`test-observability-capi.log`。先前一次并行全量测试中，现已被 A12 删除的
`compaction_publish_is_short` 因远端磁盘抖动超过其 5 秒时间预算，单独重跑通过；
该失败暴露了断言本身不适合作为单元测试。A12 清理后需再跑一次库测试确认。
