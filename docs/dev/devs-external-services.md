# devs 外部服务现状与本项目取用说明

> 信息源：调用方提供的 devs 服务现状描述（CCE 仓视角）加本项目实测修正。
> 本文件只收录 simvec `vec-bench` 需要的部分；完整运维口径（启停脚本、
> 契约测试矩阵）归属原仓，不复制。
> 本地离线同步与远端编译主流程见 `devs-sync-and-remote-build.md`，本文是补充。
> 跨项目共享资源备案同步在 CCE 仓
> `docs/dev/devs-service-environment.md`，两边只记事实，不改对方流程。

## 1. devs 服务与工具现状摘录

| 服务 / 工具 | 版本 | 地址 / 位置 | 说明 |
|---|---|---|---|
| Qdrant（CCE 共享） | 1.15.5 | `http://127.0.0.1:16333` | 按 PID 按需启停，非 systemd；单次运行经 `RUN_ID` 生成独立数据目录 |
| Elasticsearch | 7.17.28 | `http://127.0.0.1:19200` | 与本项目无关，见 §2 |
| PostgreSQL（CCE 共享） | 10.23 | `postgres://postgres@127.0.0.1:15432/postgres` | 系统级单 cluster，与本项目无关，见 §2 |
| PostgreSQL（本项目自建） | 14.25 + pgvector 0.8.1 | socket `/tmp`，端口 `5544`，用户 `bench` | 宿主源码编译，见 §2；闲时停服，数据目录保留 |
| Python 工具链 | uv + CPython 3.11 | `/data/kkkqkx/tools/` | 本项目 venv 见下 |
| 构建工具链 | gcc 7.5 / make / flex / bison | 宿主 | PG 与 pgvector 源码编译已验证可用 |
| docker 镜像库（预置） | — | 本地 | `postgres:14`（459 MB，无 vector 扩展）、`rust:1-bookworm`、`node:22`、`python:3.14` 等；本项目未使用 |

本项目在 devs 上的位置：

| 用途 | 位置 |
|---|---|
| 代码 | `/data/kkkqkx/simvec/repo/`（warm `target` 保留） |
| 数据集缓存 | `/data/kkkqkx/simvec/vec-bench/data/`（与对照缓存同名，可复用） |
| Python venv | `/data/kkkqkx/simvec/.venv-vecbench/`（离线 wheelhouse 安装，pyarrow 取 13.0.0、numpy 取 1.26.4，适配 glibc 2.17 基线） |
| PG 安装 | `/data/kkkqkx/simvec/pg14/`，数据 `/data/kkkqkx/simvec/pgdata-bench/`，日志 `/data/kkkqkx/simvec/pg14-server.log` |
| 结果 | `repo/vec-bench/results/`，取回后放本地 `vec-bench/results-devs/`（不入库） |

运维规范（沿用 CCE 侧原则，不照搬其脚本）：启停只按 PID 文件操作，
不用全局 `pkill`；端口若被外部进程占用则直接失败，不抢占；
单次运行产生的数据目录随运行结束删除，安装目录与压缩包缓存永久保留；
外部进程资源经 `/proc` 采集 ticks、RSS、`VmHWM`，与被测进程指标分开记录。

## 2. 本项目的取用结论

- Qdrant 服务端：已实现（`--qdrant-url`），用自建 1.15.5 scratch 实例
  （独立端口与数据目录，跑后按 PID 停并删除）验证通过。
  不要直接连 CCE 共享的 `16333` 跑固定集合名，避免污染他人数据；
  必须用时集合名带运行标识、跑后删除。
- PostgreSQL：CCE 共享的 10.23 不可用（`pgvector` 要求 PG 11+）。
  本项目改用宿主源码编译的 PG 14.25 + pgvector 0.8.1（§1 表格），
  docker 环境不需要任何修改，也不使用 docker。起停命令：
  以 `pg14/bin` 进 PATH，`pg_ctl -D /data/kkkqkx/simvec/pgdata-bench`
  加 `-o '-k /tmp -p 5544'` 起停；`--dsn` 用
  `postgresql://bench@/postgres?host=/tmp&port=5544`。
- Elasticsearch：与 `vec-bench` 无关，不取用。
- 本地嵌入 qdrant 只适合功能冒烟：50k×1536 插入约 2 小时（7 vec/s），
  精确查询 p50 约 393 ms；性能结论走服务端模式或 simvec/pgvector。

## 3. 服务端形态需遵守的规范

- 运行入口采用“先停旧、再起新、退出时按 PID 停并删本轮数据”的包装形态，
  端口被外部进程占用时直接失败。
- 集合与索引名携带运行标识，单档结束即删，不跨档复用；
  自建 scratch 服务使用独立端口与数据目录，不进共享路径。
- 服务端进程资源与基准进程资源分开记录，不混入同一 RSS 口径。
- 安装目录与压缩包缓存（`/opt/cce-services/` 相关路径）只读使用，
  不写入、不清理。
