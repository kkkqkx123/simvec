# 提交信息规范：Conventional Commits（配合 dev/main 分支模型）

配套文档：`branching.md`（分支使用规范）。本规范约束提交信息的格式与提交拆分方式，
与 `dev`/`main`/`feature|fix|hotfix` 分支模型对应。

## 格式

```
<type>(<scope>): <subject>

<body（可选，解释动机与影响）>

<footer（可选：BREAKING CHANGE、issue 引用等）>
```

示例：

```
fix(storage): clamp ack lsn by live wal pins after truncation

The ack watermark could briefly point past a truncated record when the
generation lsn lagged behind the segment watermarks, making replay fail
closed on restart. Clamp by the live pin set before publishing.
```

核心约定：

- **subject 用英文、祈使句、首字母小写、结尾不加句号**，50 字符以内为宜，硬上限 72。
  写"做了什么"，不写"改了哪些文件"（diff 已经说明文件）。
- **一个提交只做一件事**。功能与其测试放同一个提交；`fmt`/`clippy` 修复必须与逻辑改动分开。
- **body 可选**，但凡改动的原因不能从 diff 直接读出，就写 body：动机、与旧行为的对比、
  影响面（尤其涉及 score 契约、WAL/磁盘布局、C ABI 等不变量的提交）。
- **破坏性变更**：type 后加 `!`（如 `feat(c-api)!: ...`），并在 footer 写
  `BREAKING CHANGE:` 说明迁移方式；涉及 C ABI 的还须同步 `include/simvec.h`、
  `docs/binding-matrix.md` 与受影响 binding（见 AGENTS.md）。

## type 定义

| type | 用途 | 典型例子 |
|------|------|----------|
| `feat` | 新增用户可见能力（API、CLI 命令、binding 接口、索引类型） | `feat(cli): add explain --exec probe output` |
| `fix` | 修复缺陷，改变的是"本该如此"的行为 | `fix(index): heal hnsw edges on zero-live segment` |
| `perf` | 不改外部行为的性能优化 | `perf(distance): batch simd kernel over 4 vectors` |
| `refactor` | 不改外部行为的结构调整 | `refactor(storage): split collection store sub-stores` |
| `docs` | 仅文档（README、docs/、注释） | `docs(dev): add commit naming spec` |
| `test` | 仅测试或测试基建 | `test(storage): fault matrix for checkpoint gate` |
| `build` | 构建、依赖、发布脚本（`Cargo.toml`、`build.rs`、`scripts/publish.sh`） | `build: bump workspace version` |
| `ci` | CI workflow / 检查脚本 | `ci: run cargo test -p simvec-cli` |
| `chore` | 其余杂项（格式化、lint 修复、清理死代码） | `chore: fix clippy warnings` |
| `revert` | 回退既有提交，subject 引用被回退的提交 | `revert: "feat(index): ..."` |

纯 `rustfmt`/`clippy` 落盘用 `chore`；不要再用裸 `fmt`、`temp`、`update xxx 2` 作为 subject。

## scope 范围

scope 可选，取顶层模块名，与 AGENTS.md 的 Layout 一致：

`engine` · `storage` · `index` · `distance` · `kind-store` · `named-store` ·
`c-api` · `memory-engine` · `wasm` · `cli` · `bindings/{python,js,go,java,r,wasm}` ·
`docs` · `scripts`

跨多模块或 workspace 级的改动省略 scope（如 `chore: fix clippy warnings`）。
CLI 改动一律带 `cli` scope——它和引擎同仓但边界独立（只用公开 Rust API）。

## 与分支模型的配合

| 分支 | 提交要求 |
|------|----------|
| `feature/*`、`fix/*` | 开发中的中间提交不强制本规范（可用 `wip:` 前缀自由保存），**但 PR 合并时必须 squash 成一条符合规范的提交**，squash message 即最终 `dev` 上的提交信息。 |
| `dev` | 只接受 PR 合入；`dev` 历史中的每个提交 subject 都符合本规范。长期分支定期 merge/rebase `dev`（见 `branching.md`），rebase 时顺带整理提交信息。 |
| 发版 PR（`dev`→`main`） | 收尾提交用 `build: prepare release vX.Y.Z`（版本号 + changelog/文档）；`main` 上该合并提交之后立刻打 `vX.Y.Z` tag，tag message 与 subject 一致。 |
| `hotfix/*` | 修复提交 `fix(<scope>): ...`；回流 `dev` 的 merge 提交保留默认 `Merge branch 'hotfix/...' into dev`，不需改写。 |

## 迁移对照

| 历史写法 | 规范写法 |
|----------|----------|
| `update metrics 3` | `feat(engine): report hnsw probe sums in metrics snapshot`（拆清后每条独立） |
| `fix clippy and fmt` | `chore: fix clippy warnings`（fmt 另起 `chore: rustfmt`） |
| `temp` / `update wal single file temp` | 不合入；squash 进对应 `feat`/`fix` |
| `v0.2.1` | `build: prepare release v0.2.1` |
| `rm remote mode` | `feat(cli)!: remove remote mode` + `BREAKING CHANGE:` footer |
| `split large files` | `refactor(storage): split oversized modules per 2018 layout` |

## 约束与不变量

- 规范要求只作用于 **合并进 `dev`/`main` 的最终提交**；个人分支的 WIP 不受限，也不得 push 到 `dev`/`main`。
- 已推送的 `dev`/`main` 历史不改写（与 `branching.md` 一致）；规范追溯性地只从本文件生效日起执行，旧提交不整理。
- type 只能取上表值；不引入 `wip`、`update`、`misc` 等自定义 type。
- 涉及 score 契约、磁盘布局、WAL 语义、C ABI 的提交，body 必须写明受影响的不变量和配套更新（header、binding-matrix、测试）。
