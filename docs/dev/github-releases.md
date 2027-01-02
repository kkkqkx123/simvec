# GitHub Release 发布产物清单与暂存命名

配套文档：`branching.md`（tag 只打在 `main`）、`devs-sync-and-remote-build.md`
（devs 构建来源与同步方式）。GitHub Release 只承载预编译二进制归档；
crates.io 的 `simvec` / `simvec-cli` 源码包仍由 `scripts/publish.sh` 发布，
两条渠道互不代替。

## 上传清单

正式发版时向 tag 的 Release 上传以下归档，其余文件不上传：

| 归档 | 内容 | 必要性 |
|------|------|--------|
| `simvec-cli-vX.Y.Z-x86_64-unknown-linux-gnu.tar.gz` | CLI 二进制与 CLI 的 README | 必须 |
| `simvec-c-vX.Y.Z-x86_64-unknown-linux-gnu.tar.gz` | `libsimvec.so`、`libsimvec.a`、`include/simvec.h` 与根 README | 必须 |
| `simvec-bindings-vX.Y.Z.tar.gz` | `bindings/` 下 python/js/go/java/r/wasm 的源码树 | 可选 |

归档内部各有一个与归档同名的顶层目录，布局为 CLI 归档的
`bin/simvec` 加一份 `README.md`（取自 `cli/README.md`），C 归档的
`lib/libsimvec.so`、`lib/libsimvec.a`、`include/simvec.h` 加一份 `README.md`
（取自仓库根），bindings 归档只有 `bindings/` 一棵子树（排除
`target/`、`node_modules/`、`pkg/`、`dist/`、`build/` 与各类缓存）。

GitHub 会在每个 tag 上自动生成源码压缩包（`simvec-X.Y.Z.tar.gz` 与
`.zip`），源码（含 bindings 目录）从那里取得，不再重复上传一份源码归档；
bindings 归档仅为省去整仓下载的便利存在。仓库现有
`.github/workflows/bindings-release.yml` 会按五平台（Linux x86_64/aarch64、
macOS x86_64/arm64、Windows x86_64）构建预编译原生库，并由 `tools/ci/`
打包出带平台标签的 Python wheel、通用 npm tarball、通用 jar、Go 模块包与
R 源码包；tag 触发时这些包会附加到对应 Release。源码检出仍保留
`SIMVEC_LIB` / 工作区 `target/{debug,release}` 的本地构建路径。

## 命名约定

必须改名、但只改归档外层：裸产物名（`simvec`、`libsimvec.so`、
`libsimvec.a`）不进 Release 页面，原因是链接器（`-lsimvec`）与各 binding
的动态库定位都按固定文件名查找，改内部名会直接弄坏消费方；外层归档则
必须带版本号与目标 triple，否则多次发布、跨平台都会在下载区撞名，也
无法与 GitHub 自动源码包区分。

归档名格式固定为 `simvec-cli-v<版本>-<triple>.tar.gz`（CLI）、
`simvec-c-v<版本>-<triple>.tar.gz`（C 库）、`simvec-bindings-v<版本>.tar.gz`
（bindings，无平台概念，故不带 triple）。

当前本地暂存用 `v0.2.1-dev.d4ae064` 这一标签：`main` 上的 tag `v0.2.1`
指向 `e40a6d9`，而 `dev` HEAD `d4ae064` 已在其上继续演进，
`Cargo.toml` 的版本也尚未为下一次发版 bump，因此按 HEAD 构建的产物
不是 `v0.2.1`，不得以该版本号上传。发版时把三份暂存归档的外层文件名
（及内部顶层目录）改为最终 tag 版本号，内容不变。

## 明确不上传

- `libsimvec.rlib`：Rust 内部 ABI 产物，只服务本工作区，crate 消费者
  从 crates.io 取源码自编。
- debug 构建、`target/` 其余文件、裸的 `simvec` / `libsimvec.*` 单文件。
- `vec-bench/data/` 与 `vec-bench/results/`：基准数据，非发行物。
- wasm 的 `pkg` 产物：devs 上未构建，且其分发渠道是 npm 包，不混入
  本次归档。
- 校验和文件：沿用项目政策，不使用校验和，暂存完整性以归档清单与
  解压体积抽查代替（见 `devs-sync-and-remote-build.md`）。

## 平台覆盖与构建来源

CLI 与 C 归档的本地暂存仍来自 devs（Ubuntu 18.04，glibc 2.27，x86_64，
`x86_64-unknown-linux-gnu`）。绑定预编译包由
`.github/workflows/bindings-release.yml` 的 `build-native` 矩阵产生，覆盖
`linux-x86_64`、`linux-aarch64`、`macos-x86_64`、`macos-arm64`、
`windows-x86_64`；`assemble` 作业把 `dist/native/<platform-key>/` 制品打入
`dist/packages/{python,js,java,go,r}/`。Linux wheel 的 PEP 600 标签按构建机
glibc 推导（Ubuntu 22.04 为 `manylinux_2_35_x86_64`，Ubuntu 24.04 arm64 为
`manylinux_2_39_aarch64`）；若需要 `manylinux_2_17` 基线，在对应 manylinux
容器中运行同一 `tools/ci/build_native.sh`，脚本会按容器 glibc 生成标签。
未实际产出的平台不得在 Release 中虚构资产。详见
`docs/plan/prebuilt-native-packaging.md` 与 `tools/ci/README.md`。

构建在 devs 的暖缓存上一次完成：先把与本地 HEAD 不一致的源文件同步
进 `/data/kkkqkx/simvec/repo/`，再经一条日志落盘的后台命令依次执行
`cargo build --release --features c_api`（产出 `libsimvec.so` 与
`libsimvec.a`，头文件以已提交的 `include/simvec.h` 为准）与
`cargo build --release -p simvec-cli`（产出 CLI 二进制
`target/release/simvec`）。本地不做 release 编译。

## 本地暂存（releases/）

仓库根的 `releases/` 只作发版前的本地中转，已加入 `.gitignore`，从
devs 的 `/data/kkkqkx/simvec/repo/target/release/` 及仓库内
`include/simvec.h`、`cli/README.md`、根 `README.md`、`bindings/` 同步
后立即打成上述三份归档，核对每份归档的 `tar -tzf` 清单与体积。发版时
只上传 `releases/` 中的归档文件，重命名到最终版本号后用
`gh release create vX.Y.Z <归档…> --generate-notes` 或对已有 tag 的
Release 逐个上传。

## 发版前置项

以下缺口不阻塞暂存，但阻塞正式上传，须在打 tag 前处理：

- 仓库根目录没有 LICENSE 文件，尽管各 manifest 声明 Apache-2.0，
  GitHub 识别不到许可。补入 LICENSE 后，两份二进制归档内各带一份。
- 版本号未 bump：发版时改 `[workspace.package]` 的版本，并同步
  `[workspace.dependencies].simvec` 的重复值（`scripts/publish.sh`
  会校验漂移）。五端 binding 版本为 0.2.2（python/js/wasm/java/R 各一份），
  须决定与引擎版本对齐还是保持独立版本。
- 没有 CHANGELOG 文件：Release 说明用 `--generate-notes` 依 `dev` 上
  Conventional Commits 生成即可，无需另行维护。
- 顺序沿用 `branching.md`：发版 PR 合入 `main` 后打 tag，先跑
  `scripts/publish.sh` 发 crates.io，再创建 GitHub Release 上传归档。
