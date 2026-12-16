# 分支使用规范：dev 开发 / main 发布

## 总览

| 分支 | 角色 | 来源 | 合入目标 | 允许直接 push |
|------|------|------|----------|---------------|
| `dev` | 主开发分支，日常集成 | `feature/*`、`fix/*`、`hotfix/*` 回流 | — | 否（走 PR + CI） |
| `main` | 发布分支，只含带 tag 的版本 | 仅接受 `dev` 的发版 PR 与 `hotfix/*` PR | — | 否 |
| `feature/*`、`fix/*` | 单项功能/修复 | 基于 `dev` | `dev` | 是（个人分支） |
| `hotfix/*` | 线上紧急修复 | 基于 `main`（目标 tag） | `main` **和** `dev` | 是（个人分支） |

核心约定：

- **`dev` 是唯一的主开发分支**。所有新工作基于 `dev`，所有日常 PR 合入 `dev`。
- **`main` 只作为带 tag 的发布分支**。`main` 上的每个提交都应当是可发布的、已打 `vX.Y.Z` tag 的版本；不接受未经发版流程的改动。
- **tag 只打在 `main` 上**。`vX.Y.Z` tag 是发布（crates.io `scripts/publish.sh`、GitHub Release）的唯一触发依据。

## 一次性迁移步骤

当前状态：仅存在 `main`（`v0.2.1`），远端 `origin/HEAD` 指向 `main`。

1. 创建并推送 `dev`：

   ```sh
   git branch dev main
   git push -u origin dev
   ```

2. 在 GitHub 仓库设置中将默认分支改为 `dev`（Settings → Branches → 默认分支）。此后 clone、新建 PR 的默认基线都是 `dev`。

3. 配置分支保护（Settings → Branches）：

   - `dev`：要求 PR + CI 通过后合并，禁止 force push 和删除。
   - `main`：禁止直接 push；只允许合并来自 `dev` 的发版 PR 或 `hotfix/*` PR；要求 tag 所在提交必须位于 `main`；禁止 force push 和删除。

4. 若本地已有旧 clone，执行 `git fetch && git remote set-head origin -a` 使本地 `origin/HEAD` 重新解析到 `dev`。

仓库内没有引用 `main` 分支名的 CI workflow 或脚本（已核对），无需代码改动。

## 日常工作流

### 功能开发

```sh
git switch dev && git pull
git switch -c feature/<name>   # 或 fix/<name>
# 开发、提交
# push 后向 dev 发起 PR，CI 通过后合并
```

合并方式：优先 squash 或普通 merge 均可，但保持与现有历史一致即可；不使用 rebase 覆写已推送的共享分支。

### 发版（dev → main）

```sh
git switch dev && git pull
git switch -c release/vX.Y.Z dev          # 可选：仅用于发版前收尾（版本号、文档）
# 确认 Cargo.toml 中 [workspace.package] 版本已更新
git switch main && git pull
git merge --no-ff release/vX.Y.Z          # 或直接让 PR: dev -> main
git tag -a vX.Y.Z -m "vX.Y.Z"
git push origin main vX.Y.Z
# 发版 PR 合并后，dev 与 main 指向内容一致（或 dev 立即合回 main 一次以对齐）
sh scripts/publish.sh                      # 由维护者执行；脚本强制先发 simvec 再发 simvec-cli
```

要点：

- 版本号只改 `[workspace.package]`（`[workspace.dependencies].simvec` 的重复值由发布脚本校验 drift）。
- 发版 PR 合并后，如 `main` 与 `dev` 出现分叉（例如 hotfix 只进了 `main`），必须尽快把 `main` 合回 `dev`，保证 `dev` 永远包含 `main` 的全部内容。

### 紧急修复（hotfix）

```sh
git switch -c hotfix/<issue> main         # 或从出问题的 tag 拉
# 修复、验证
# PR 合入 main，打 tag vX.Y.(Z+1)，发布
git switch dev
git merge --no-ff hotfix/<issue>          # 必须回流 dev，避免下个版本丢失修复
```

## 约束与不变量

- `main` 上禁止出现未打 tag 的新提交；每次 `main` 推进都以一个新 tag 收尾。
- `dev` 与 `main` 的唯一同步点是：发版 PR（dev→main）和 hotfix 回流（main→dev）。不允许其他方向的杂项 merge。
- tag 一经推送不得移动或删除；已发布的 crates.io 版本不可覆盖（`scripts/publish.sh` 的版本不可重发现状决定）。
- 长期不合并的 feature 分支应定期从 `dev` rebase 或 merge `dev`，减小发版前的集成冲突。
