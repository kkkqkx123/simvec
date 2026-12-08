# 三家统计口径审计、差距判定程序与"稳定倍数差"原则回应（2026-12-09）

> 计时起点不对等是已知的（`query-write-remaining-plan-20261208.md` §1），
> 本文档把每一家计时器 inside/outside 逐项钉死，给出可比边界、
> 已落地的修正，以及"剩下的差距怎么判"的执行程序。
> 新鲜双边对照（simvec flat 双通道 + anchor，qdrant exact + anchor，
> 同机背靠背）正在跑，结果回填 §5。

## 1. 计时边界审计（逐项 inside/outside）

### 1.1 查询阶段：`backend.search(q, k)` 逐查询计时，另有 50 个 warmup 不计时

| 成本项 | simvec packed（flat 默认） | simvec json-generic（ef/nprobe 档） | qdrant local | pgvector |
|---|---|---|---|---|
| 查询向量序列化 | 无（numpy 指针直传） | `tolist()` 约 1ms + 整查询 JSON 编码 | `tolist()` 约 1ms | `Vector(query)` 转换约亚 ms |
| 引擎检索 | 计入 | 计入 | 计入（含本地段合并） | 计入（服务端执行） |
| 结果解析 | `int()`×k，约 0.05ms | 同左 | 同左 | `fetchall` + `int()`×k |
| IPC/往返 | 无（进程内） | 无（进程内） | 无（local 嵌入；server 档另有 HTTP） | 有（socket roundtrip，约 0.1~0.5ms） |
| 参数切换 | 无 | 无（search dict 随调传入） | 无（纯内存 dict） | SET 只在变化时发（`_applied_session`），稳态零往返 |

结论：三家检索本体都可比；**不可比的是序列化税**。simvec flat 走
packed 独享约 1ms 优势；simvec ef 档、qdrant、pgvector 都付约 1ms
tolist/转换税；pgvector 另付 socket 往返。修正办法不是改引擎，而是在
解读时扣除：同机跑 flat-packet vs flat-json 对照档，差值即通道税，
HNSW 真值 = 实测 − 税。`--search-params '{"channel":"json"}'` 即该对照档，
本轮新鲜对照已带上它。

### 1.2 写入阶段：`backend.insert(ids, vecs)` 按 insert_batch（默认 1000）计时

三家客户端编码成本不对等：simvec raw 指针直传（约 0）；
qdrant `tolist()` 全量转 Python float + `wait=True` 按 100 切分确认；
pgvector 二进制 COPY + 逐行 `Vector(row)`。**insert vec/s 不是引擎吞吐，
是"客户端编码 + 确认协议 + 引擎"的混合。** 更深的不对等在索引时机：
qdrant/pgvector 在 insert 期完全不建索引（全部推迟到 optimize），
simvec 即使 bulk 开也照常 checkpoint（数据落盘 + WAL 截断与追加争盘）。
因此跨后端只比 `ready_seconds = insert + optimize`（本轮已加入 runner
输出与 repeat 门禁跟踪项），不比 insert 单项。

### 1.3 optimize / recall / warmup / 数据集

- optimize：三家都是"到可查"，内容不同（simvec drain+建图、qdrant 重开
  索引并 poll 到 GREEN、pgvector 建索引+ANALYZE+换表）——比总量，不比构成。
- recall：同一 GT、同一 k=100、`truth ∩ result[:k] / k`，不足 k 按缺命中计——
  完全可比。但只许在**同召回**下比延迟，跨召回的延迟差不是差距是标尺不同。
- warmup：三家都是同参 50 查询不计时，一致。注意 sweep 是每档独立 warmup。
- 数据集/查询/GT/k：同一份，同机同日背靠背；`--repeat` 自带跨机跨日拒绝
  门（`unusable-mixed`）与 spread 门。

## 2. 已落地的口径修正

1. `ready_seconds` 进 runner 两种输出 + repeat 跟踪（只比总量）。
2. simvec 通道税对照档纳入新鲜对照（flat-json vs flat-packed）。
3. bulk flag 在 insert_profile 与 runner 两边显式化并记录（A/B 同 flag）。

## 3. 对"稳定倍数差必然是严重性能问题"的回应

前半句成立，后半句需修正。**多次重复下稳定的倍数差确实排除了随机噪声，
但"信号"有四种来源，只有第四种是代码性能问题：**

- (a) 随机噪声：重复即消除（spread 门就是干这个的）。
- (b) 系统性方法不对称：计时器、通道、召回档、flag 不对齐——**天然稳定**，
  天然成倍数。例：+1ms 通道税在 5ms 尺度上是稳定的 1.2x；召回 0.987 对
  0.999 的延迟差是稳定的标尺差；/tmp vs /data 的 fsync 地板差是稳定的
  1.6x——三者零代码差异。
- (c) 系统性环境差异：同一块盘的不同时段（本轮地板 25~63ms）、共享盒
  邻居、页缓存冷热——重复测量若跨了环境变化，会稳定地复现出"差距"。
  判据：地板/基线跟不跟被测数一起动（跟→环境，不跟→被测）。
- (d) 真实系统差距：对齐口径、固定环境后依然稳定存在，且画像能钉到
  代码行（访问 40k→6k、flush 占比 90%+ 等）——只有它值得改代码。

判定程序（严重性 = 效应量 × 终点相关性）：重复建稳定→对齐口径扣掉 (b)→
校准环境扣掉 (c)→反事实定因→画像定点→残差才是 (d)。(b)(c) 再大也不是
"性能问题"，是"测量问题"；(d) 再小，只要稳定且画像清晰，就是真问题。
本周实例：HNSW 扇出是 (d)；76ms 是 (b)+(c)；通道税是 (b)；fsync 地板是 (c)。

## 4. 剩余差距的判定程序（执行中）

1. 用 §1 对齐后的口径跑新鲜背靠背（本轮：simvec flat 双通道 + anchor，
   qdrant exact + anchor，同机顺序执行，repeat=1 先建线）。
2. 通道税扣除（flat-json − flat-packed），召回对齐（同召回档比延迟）。
3. 候选差距逐项过验证方法（归因→反事实→画像），每个差距给出来源
   字母（a/b/c/d）+ 效应量 + 是否改代码。
4. <2x 且口径对齐后的差距走 `--repeat 2` + spread 门；门不过的不下结论，
   只记"未分辨"。

## 5. 新鲜对照结果（2026-12-08/09 devs，同机背靠背，部分）

simvec 侧已完成（同 session，`ready_seconds` 字段已验证就位）：
flat packed p50 24.50 / flat json-vector p50 24.19（本 session 盒子整体偏慢，
绝对值高于 12-08 轮的 14~19，只认同 session 内比较）；anchor 五档
p50 6.30/5.98/6.27/6.13/6.95，召回 0.9873×4 + 0.99179，与 12-08 轮复现
（漂移带内）。通道税实测：`tolist()+json.dumps` 整查询字典 p50 0.91ms
（31287 字节），即所有 json-generic/tolist 路径（simvec ef 档、qdrant、
pgvector）对称承担约 1ms，只有 simvec-packed-flat 免税——比较时注明，
不做引擎修正。

qdrant 侧 full round 未完成：run 中途盒子被他人任务争用（内核源码 grep
占 27% CPU，sda 写饱和 ~143 op/s，await 个位数 ms），qdrant local 插入
进程卡在 `jbd2_log_wait_commit`（Dl 态，1 小时仅推进 420MB），按方法论
已主动 kill（只杀自己的链路，共享 :6333 server 未动）。教训实例：拥塞盒
上不跑数，跑了也是 contention 读数。qdrant smoke（2000 点 exact）验证
管道畅通（`ready_seconds`、`mode: local` 就位；smoke 的低召回 0.034 是
子集 GT 的预期行为，不可比）。full round（exact + anchor×5）待安静窗口
重跑，回填后按 §4 逐项判定；pgvector 无本地 vector.so，本机无法新鲜跑，
沿用历史数并注明跨日。
