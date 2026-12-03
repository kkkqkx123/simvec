# 剩余问题任务清单（2026-12-02）

> 基线：`docs/archive/query-overhead-gap-bottleneck-20261202.md` §2 未解决状态，
> `docs/plan/query-overhead-gap-closure-plan.md` §5 实施顺序。
> 本清单只收敛尚未关闭项，已关闭项不重复立项。

## R1 flat 精确召回差（已关闭 2026-12-03）

* 根因：`drain_pending_hnsw` 对 `Flat` 集合不设防，为已完成段发布默认
  `HnswConfig` 图并切走 `pending`。段 0 的槽位从不进入 `pending`
 （`register_slot` 首段直落无排队），也没有图覆盖，搜索一旦切入
  `search_segmented_hnsw`，段 0 即整体不可见（`k=N` 缺整段）。
  重开正确是因为派生图文件不被加载，内存图丢失后回落精确扫描。
* 修复：`src/storage/index_lifecycle.rs::drain_pending_hnsw` 开头守卫，
  非 `IndexConfig::Hnsw` 直接返回（保留 `Ivf(Some)` 走自有排空）；
  只改原模块，未新增模块。回归测试
  `storage::tests::test_flat_drain_keeps_exact_scan_complete`
  （无修复时 `6 != 10` 必失败，有修复通过；`storage::tests` 全 `71` 通过）。
* 验证：`openai_small_50k flat cosine` 口径重测
  `--bulk-load --insert-batch 5000 -k 10`，`recall mean/min 1.0/1.0`
 （修复前 `0.966-0.98`）；另保留搜索快照同代一致性修复
  （`src/storage/search.rs` 锁内同取 `data` 与元数据）。
* 详情见同目录 `flat-recall-gap-verification-20261202.md`。

## R2 端到端分时画像

* 目标：把查询 `p50` 按 `FFI` 调用、绑定组装、`JSON` 序列化分段计时。
* 验收：`k10/k100` 与回包开关正交，一次插入多档，指出主导段。
* 非目标：画像完成前不合入任何 `Rust` 内批量键读。

## R3 写入边界再收紧（需评审才动 API）

* 目标：评估逐行拥有权拷贝与标识 `JSON` 的剩余占比。
* 约束：只改原有写入模块；改批量 `API` 形态需另做架构评审。
* 验收：同批量插入时间下降，非法维度早拒不污染集合。

## R4 构建预算与阈值档

* 目标：在现有并发插入与批量队列上补内存预算语义，预算不足走现有落盘增量路径。
* 验收：默认串行行为不变，并行档记录耗时、召回、体积。

## R5 距离与组装门限（保持关闭）

* 查询范数缓存保持常返空，合入门限为新指令集代复现超 `10%` 收益。
* `Rust` 尾批量键读保持不合入，触发条件为端到端画像证明主导且斜率可复现下降。
* `bulk` 在 `flat` 上保持默认关闭。

## R6 长周期布局（不动单提交点）

* 段级压实复用与增量快照只做方案跟踪，不动 `generation.bin` 单提交点与刷盘顺序。
* 文件版本恒为当前版本，无兼容读取。

## 口径

* 插入侧用 `--bulk-load`、`--insert-batch`，查询侧用 `--sweep-search-params`。
* 同数据集同 `k` 比较，子集冒烟不与全量比召回，数字不跨机器。
