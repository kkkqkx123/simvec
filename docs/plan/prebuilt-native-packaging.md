# 跨平台预编译原生库内嵌打包方案

本文分析如何把 `libsimvec`（`--features c_api`）与 JNI 桥接层预编译后内嵌到
Python、JavaScript、Go、Java、R 五端发行物中，并说明 `tools/ci/` 与
`.github/workflows/bindings-release.yml` 的实现边界。目标是让最终用户安装
`wheel`、npm tarball、jar、Go 模块包或 R 包后无需本机安装 Rust 工具链，也
不需要手工设置 `SIMVEC_LIB` / `LD_LIBRARY_PATH`。

## 1. 统一平台键与产物

所有绑定共享一套平台键，避免每个生态各写一套 `uname` / `os.arch` 映射：

| 平台键 | Rust target | 分发格式 |
|---|---|---|
| `linux-x86_64` | `x86_64-unknown-linux-gnu` | `libsimvec.so`、`libsimvec.a`、`libsimvec_jni.so` |
| `linux-aarch64` | `aarch64-unknown-linux-gnu` | 同上（aarch64） |
| `macos-x86_64` | `x86_64-apple-darwin` | `libsimvec.dylib`、`libsimvec.a`、`libsimvec_jni.dylib` |
| `macos-arm64` | `aarch64-apple-darwin` | 同上（arm64） |
| `windows-x86_64` | `x86_64-pc-windows-gnu` | `simvec.dll`、`libsimvec.a`、`simvec_jni.dll` |

Windows 统一使用 GNU target 而不是 MSVC target：Rtools、Go cgo 与 JNI 桥接
在 Windows 上都走 MinGW-w64 ABI，`x86_64-pc-windows-gnu` 产出的
`libsimvec.a` / DLL 可以被三者直接消费；MSVC 的 `.lib` 与 MinGW 链接器不兼容。

每个平台构建任务产出三类文件，放到 `dist/native/<platform-key>/`：

1. **cdylib**（`.so`/`.dylib`/`.dll`）：给 Python、JavaScript 的 `ctypes` /
   `node:ffi` 使用，保持 C ABI 的原始动态库形态。
2. **staticlib**（`libsimvec.a`）：给 Go、R 以及 Java 的静态 JNI 桥接使用。
   静态链接避免在模块缓存/安装目录上写死绝对 rpath，也避免 Windows 上
   R 包名为 `simvec.dll` 与 Rust 产物 `simvec.dll` 同名冲突。
3. **自包含 JNI bridge**：把 `libsimvec.a` 直接链入 `libsimvec_jni.*`，jar 里
   每个平台只需内嵌一个文件；没有额外 Rust 动态库、无需运行时 `rpath`，
   也绕开 Windows 的同名 DLL 问题。

`tools/ci/build_native.sh` 负责编译并落盘 cdylib + staticlib，`build_jni.sh`
复用 `bindings/java/scripts/build-native.sh` 的 `SIMVEC_JNI_STATIC=1` 分支
产出静态桥接；两者写出 `metadata.env` 供后续通用打包脚本读取平台标签。

## 2. 各绑定内嵌方式

### Python wheel

- 目录布局：`simvec/_native/<platform-key>/<lib_name>`。加载器搜索顺序：
  `SIMVEC_LIB` 显式覆盖 → 包内 `_native/<platform-key>/` → 源码树
  `target/debug|release`。这样安装 wheel 后默认走内嵌库，开发检出仍保持
  原工作流。
- 一个 wheel 只放当前平台库，并使用平台标签而不是 `py3-none-any`：
  PEP 600 Linux 标签按构建机 glibc 推导为
  `manylinux_<major>_<minor>_<arch>`（在 manylinux 容器内构建时会得到
  `manylinux_2_17_*` / `manylinux_2_28_*` 等基线；也可以显式设置
  `SIMVEC_WHEEL_TAG`），macOS 为 `macosx_10_12_x86_64` /
  `macosx_11_0_arm64`，Windows 为 `win_amd64`。避免把别的平台库错装给
  pip，或让 pip 缓存把通用 wheel 配给不兼容解释器。
- `tools/ci/package_python.py` 只用标准库生成合法 wheel（`METADATA`、
  `WHEEL`、`RECORD`、SHA-256），不依赖 setuptools/maturin；`pyproject.toml`
  同步补 `_native/**/*` package-data，保证源码构建方式也能带走已暂存库。
- 需要更老的 glibc 基线时，在 manylinux 容器里运行 `build_native.sh`，
  脚本会通过 `getconf GNU_LIBC_VERSION` 自动生成对应 PEP 600 标签；当前
  GitHub 托管 runner 上 x86_64 为 glibc 2.35（Ubuntu 22.04），aarch64 为
  Ubuntu 24.04（glibc 2.39），因此不会谎称 `manylinux2014`。

### JavaScript / npm

- 目录布局：`native/<platform-key>/<lib_name>`；`package.json` 的 `files`
  加入 `native` 与 `README.md`，加载器先查包内 `native/<platform-key>/`，
  再退回源码树 `target/{debug,release}`，`SIMVEC_LIB` 仍然最优先。
- 当前方案打一个包含全部目标平台库的通用 npm tarball，安装简单、无需
  维护 optionalDependencies 子包；缺点是体积随平台数增长。后续如果体积
  成为问题，可以在 `tools/ci` 里按平台生成 `@simvec/native-<platform>`
  可选依赖包，加载器再按平台 `require`。
- Node 侧需要支持 `node:ffi` 的版本（脚本中 `engines.node >= 22` 与
  workflow 的 Node 22 保持一致）。

### Go 模块

- Go module 的 zip 只包含模块目录内文件，因此把 `include/simvec.h` 复制到
  `bindings/go/include/simvec.h`，cgo 头文件搜索改为 `${SRCDIR}/include`，
  不再依赖模块目录外的仓库根 `include/`。
- 把原 `engine.go` 中写死源码树路径的 `#cgo LDFLAGS` 拆到按
  `GOOS/GOARCH` 构建标签的 `native_<os>_<arch>.go` 文件里：先搜
  `native/<platform-key>/`，再回退 `../../target/{debug,release}`（保持现有
  开发测试方式）。当内嵌目录同时存在 `libsimvec.a` 时，`-L` 顺序与 GNU ld
  选择规则会优先链接静态库，生成不依赖模块缓存路径的二进制；在模块包内
  则只有静态库，天然自包含。
- npm 包和 wheel 可以靠平台标签区分，但 Go module proxy 以 module path +
  version 取源码，同一版本不能按平台分文件名。因此 CI 产物是带上
  `native/<platform-key>/libsimvec.a` 的模块包
  `simvec-go-<version>.tar.gz`，消费方通过本地 `replace` 或内部 module
  proxy/制品库分发；若要走公共 proxy 发布，需要把对应平台的 `native/`
  提交到发布 tag 的独立分支或由发布流水线生成带二进制的 tag（不在本次
  改动内自动推送）。`package_go.sh` 会先校验 vendored 头文件一致，再用
  主机平台静态库跑一遍 `go test ./...`。

### Java jar

- 资源布局：`src/main/resources/io/simvec/native/<platform-key>/<jni_lib>`。
  `NativeLib` 加载顺序：显式 `-Dsimvec.jni.lib` / `SIMVEC_JNI_LIB` →
  classpath 内嵌静态桥接 → 工作区 `target/{debug,release}` →
  `java.library.path`。内嵌分支把资源原子解压到
  `java.io.tmpdir/simvec-native/<platform-key>/`（可用
  `-Dsimvec.native.cache=<dir>` 改缓存目录），再 `System.load`；静态桥接
  已含 Rust 引擎，不需要再解压第二个库，也无需 `SIMVEC_LIB` 预加载。
- `package_java.sh` 在临时目录复制 `src/main/java`、写入各平台 JNI 资源，
  执行 `mvn -q -DskipTests package` 产出单个通用 jar，不污染工作树。
- 后续如需减小 jar，可按平台拆成 maven classifier jar，并在
  `NativeLib` 中按 classifier 资源查找；当前 universal jar 足够直接。

### R 包

- R 的 `configure` 搜索顺序改为：`SIMVEC_LIB` → 包内
  `inst/libs/<platform-key>/libsimvec.a` → 工作区
  `target/{debug,release}` 动态库。内嵌静态库被直接链进 R 的
  `simvec.so` / `simvec.dll`，不依赖安装目录 rpath，也避免 Windows 上
  Rust `simvec.dll` 与 R 包自身 `simvec.dll` 同名的问题。
- `bindings/r/src/simvec.h` 随包携带，独立 R 源码包不再依赖仓库根
  `include/`。`package_r.sh` 把各平台静态库放入
  `inst/libs/<platform-key>/`，`R CMD build` 生成一个平台通用源码包
  `simvec_<version>.tar.gz`；安装时仍需 C 编译器编译很薄的 R 桥接层，
  但不需要 Rust 工具链，也无需联网取库。
- CRAN 不接受带二进制的源码包，所以该 tarball 属于项目 GitHub Release /
  私有 R 仓库制品；如果需要完全免 C 编译器，还可在各平台生成 binary
  package（Windows `.zip`、macOS `.tgz` 等），但那属于后续发布渠道问题。

## 3. CI 流程

`.github/workflows/bindings-release.yml`：

1. `build-native` 矩阵覆盖五个平台 runner：
   `ubuntu-22.04`、`ubuntu-24.04-arm`、`macos-15-intel`、`macos-15`、
   `windows-2022`。每个 job 安装 Rust 对应 target、JDK 21（Windows 额外
   通过 msys2 提供 MinGW-w64 gcc），跑 `build_native.sh` 与
   `build_jni.sh`，上传 `dist/native/<platform>`。
2. `assemble` job 下载全部平台制品，在 Ubuntu 上安装 Python/Node/JDK/
   Go/R，依次运行 `tools/ci/package_*.sh`：
   - 5 个平台 tagged wheel；
   - 1 个通用 npm tarball；
   - 1 个通用 jar；
   - 1 个通用 Go 模块包；
   - 1 个通用 R 源码包。
   随后上传 `dist/packages` 制品；若触发 ref 是 `v*` tag，则附加到
   GitHub Release。
3. 工作流同时支持 `workflow_dispatch` 与针对 `bindings/`、`tools/ci/`、
   `include/`、`src/c_api/` 的 PR 校验，便于在合并前发现某平台链接失败。

平台脚本均可用 `SIMVEC_PROFILE=debug` 在本地缩短迭代时间；正式产物默认
`release` 并默认执行 `strip`（`SIMVEC_STRIP=0` 可关闭）。

## 4. 体积与取舍

- stripped 后 Linux x86_64 上 `libsimvec.so` 约 4.5 MB，而
  `libsimvec.a` 约 34 MB（静态包含 Rust std 与依赖）。因此：
  - Python/JS 内嵌动态库，wheel/npm 压缩后约 2 MB/平台；
  - Java 每个平台内嵌一个静态 JNI bridge，只放桥接文件；
  - Go/R 需要静态库以获得模块/安装目录无关性，通用包会包含全部平台
    静态库，体积较大。若后续需要瘦身，Go 可按平台分模块包，R 也可拆成
    单平台 tarball（`package_r.sh` 已经接受平台参数）。
- 不采用“仓库提交全部二进制”的方式：`dist/`、`bindings/*/native/`、
  `bindings/r/inst/libs/`、Java resources 都是流水线生成物，不进入 git
  历史；只有 vendored C 头文件（`bindings/go/include/simvec.h`、
  `bindings/r/src/simvec.h`）随源码提交并由 `verify_headers.sh` 校验无漂移。

## 5. 验证与后续项

本地 Linux x86_64 已验证：`build_native.sh` 产出并 strip 成功、wheel 构建并
隔离安装后能从包内 `_native/linux-x86_64/libsimvec.so` 打开引擎、npm
`pack` 清单包含 `native/linux-x86_64/libsimvec.so`、Go 模块包静态链接后
`go test ./...` 通过、R `configure` 正确选中 bundled static archive、
`libsimvec.a` 可直接链入 shared object。Java/R 编译器与跨平台 runner 不在
本地环境内，相关脚本已做语法检查，实际编译与三端运行时加载由 CI 矩阵在
各平台 runner 上执行验证。

后续可选项：Linux musl、Windows arm64、macOS 公证与 Windows 代码签名、
npm 平台子包、Java classifier jar、R 二进制包，以及把 Go/R 通用包按平台
拆分以控制体积。
