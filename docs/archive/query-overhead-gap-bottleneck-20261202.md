# 查询与写入差距及瓶颈归档（openai_small_50k + 合成画像，2026-12-02）

> 输入：`docs/archive/query-profile-20261202.md` 的 10k 合成画像，
> `docs/archive/vec-bench-retest-results-20261201.md` 的三后端基线，
> `docs/archive/vec-bench-retest-raw-batch-20261202.md` 与
> `docs/archive/vec-bench-retest-bulk-sweep-20261202.md` 的 simvec 复测，
> `docs/plan/query-overhead-next-node.md` 的进度与后续任务，
> 本轮 devs 复测（`vec-bench/results-devs/vecbench-flat-*/`、`bench-tail-*.log`、
> `norm-bench.log`、`vb-flat-*.log`）。
> 本文件只记本轮新增数字与当时判断，不重写已归档数字。
>
> 代码基线：本地 `7378ac0` 叠加未提交改动（提交队列按记录数放宽等待、
> 整批预扩容、`search_tail_bench`、`simvec_backend` 正交开关）。
> 服务器：`devs`，`cargo build --release --features c_api` 一次通过，
> `SIMVEC_LIB` 指向新 `release` 动态库，`PYTHONPATH` 指向新绑定。
> 口径：`openai_small_50k（50k×1536，cosine）`，`flat` 为主，
> `k=10/100` 与 `with_payload/with_vector` 正交，一次插入多档查询。
> 数字只用于本机相对比较，不跨机器；`QUICK` 冒烟数字不进结论。
> 原始 JSON 见 `vec-bench/results-devs/vecbench-flat-*/` 同名文件，
> 尾部画像见 `bench-tail-quick.log` 与 `bench-tail-full.log`。

## 1. 本轮新增数字

| 形态 | 插入 | 优化 | p50 | recall | 结果文件 |
|---|---|---|---|---|---|
| flat k10 batch1000 非bulk | 266.3 s（188 vec/s） | 4.2 s | 21.4 ms | 0.974 | `vecbench-flat-k10/simvec-openai_small_50k-20261202-034554.json` |
| flat k100 batch1000 非bulk | 270.9 s（185 vec/s） | 4.2 s | 31.2 ms | 0.9802 | `vecbench-flat-k100/simvec-openai_small_50k-20261202-035054.json` |
| flat k10 batch1000 bulk | 293.6 s（170 vec/s） | 68.5 s | 21.5 ms | 0.966 | `vecbench-flat-bulk/simvec-openai_small_50k-20261202-040040.json` |
| flat k10 batch5000 非bulk | 74.3 s（673 vec/s） | 15.6 s | 28.3 ms | 0.966 | `vecbench-flat-b5k-next/simvec-openai_small_50k-20261202-050021.json` |
| sweep k10 共插入247.3 s（202 vec/s）/优化4.4 s | — | — | 基准23.4 / 载荷22.5 / 回包25.9 ms | 0.966 | `vecbench-flat-sweep-k10/*-sweep0/1/2.json` |
| sweep k100 共插入261.5 s（191 vec/s）/优化4.3 s | — | — | 基准41.7 / 载荷43.6 / 回包67.1 ms | 0.9782 | `vecbench-flat-sweep-k100/*-sweep0/1/2.json` |

尾部画像（`search_tail_bench`，合成 1536 维，`flat`，`cosine`）：

| 规模 | k10 基准 | k10 载荷 | k10 回包 | k100 基准 | k100 载荷 | k100 回包 |
|---|---|---|---|---|---|---|
| QUICK 1k（冒烟，不进结论） | 107 us | 112 us | 119 us | 250 us | 259 us | 344 us |
| 全量 10k | 5.06 ms | 5.65 ms | 1.85 ms | 7.59 ms | 7.29 ms | 8.48 ms |

距离范数（`norm-bench.log`，单线程 1536 维 10k）：未缓存 4586 us，
缓存 4580 us，提升约 0.1%，最大差 1.19e-7。

## 2. 未解决状态

* 距离范数缓存未达合入门限。0.1% 远低于计划 10% 门限，查询范数 helper 常返空，
  精确扫描与 HNSW 候选距离走原 dispatch，单拷贝换计算的权衡维持不变。
* 命中组装触发条件不成立。`k=10->100` 增加约 9.5 ms（归档）到约 18 ms（本轮），
  每命中约 0.1-0.2 ms 同量级；载荷开关无差别；回包向量另加约 26 ms（本轮 k100 为 25.4 ms）。
  `Rust` 尾每命中仅约 1.6 us（QUICK），端到端每命中约 200 us，两者差约两个量级，
  说明批量键读若只做在 `Rust` 内救不了端到端。
  全量尾部画像出现反转（k10 回包快于基准），方差主导，故全量尾部数只作不稳定记录，
  不作触发判断依据。
* 写入大批次已可用但默认值不变。`batch 5000` 原触发提交队列超时不可用，
  本轮按记录数放宽等待加整批预扩容后一次通过（74.3 s 对 266 s，约 3.5 倍）。
  但优化时间由 4.2 s 升到 15.6 s，`bulk` 在 `flat` 上插入加优化总时间仍差于非 `bulk`
 （293.6+68.5 s 对 266.3+4.2 s），故默认值保持 1000 加关闭。
* `flat` 精确分数差值仍在（本轮 0.966-0.98 对 `qdrant` 精确 1.0），另立项，不在此修。

## 3. 与 qdrant、pgvector 的差距

沿用 `vec-bench-retest-results-20261201.md` 基线作对照，本轮 simvec 行为未推翻该基线：

* 插入：simvec `1000批 170-202 vec/s`，`5000批 673 vec/s`；
  pgvector `COPY 约 3800-4091 vec/s` 约 13 s；qdrant 服务端约 774 vec/s，
  本地约 7 vec/s 不再用于全量。大批次后 simvec 接近 qdrant 服务端，
  仍与 pgvector 差约 5-6 倍。
* 构建：simvec HNSW 约 68-78 s，`max_indexing_threads=4` 约 21.8 s（recall 1.0->0.9976）；
  pgvector 默认约 282 s，`workers` 约 63.7 s；qdrant 服务端约 25.2 s。
  构建不是 simvec 短板，并行档已反超。
* 查询：simvec flat k100 约 31-42 ms，HNSW ef128 约 42-48 ms，recall 1.0；
  pgvector 约 14-15 ms，recall 约 0.9867-0.993；
  qdrant 服务端约 11 ms，recall 约 0.9932。查询差约 3-4 倍，recall 占优。
* 实现差异：两家入库与查询各归一化一次，候选只付点积，标识为整数偏移；
  simvec 为单份权威拷贝，每候选付两份范数，命中经 `keys.bin` 读键加字符串分配与序列化。
  这是已记载的存储换计算权衡，不在本轮改动。

## 4. 瓶颈定位

* 插入侧为 Python 与提交队列主导，非距离内核。
  Rust 直调约 612 vec/s 对 FFI 原生批量约 140-220 vec/s，
  大批次摊薄单事务固定开销后到 673 vec/s 反证事务与维护开销才是大头。
  同批量引擎侧事务开销方差大，`ef128` 与 `ef256` 同插入路径仍可差约 70 s。
* 查询侧为结果宽度主导，非遍历。
  距离数学只占小头（10k 下 AVX2 5.0 ms 对端到端 6.3 ms，差约 1.3 ms）；
  规模放大后 `k` 宽度与回包主导（k 斜率 0.1-0.2 ms 每命中，回包 0.25 ms 每命中，
  载荷无差，HNSW 与 flat 同量级，ef 档曲线平坦）。
* `bulk` 在 `flat` 上无收益。纯插入本就接近每槽追加，
  后台排空本是空操作，全程压检查点反让 WAL 增长；
  保留检查点、只压排空与构建后仍差于非 `bulk`，故只作开关保留。

## 5. qdrant 距离参照与问题对照

* 生效方式为预处理换算。`Cosine` 的入库与查询各归一化一次，候选只算点积单累加；`simvec` 每候选付两份范数。预处理按指令集分路实现并设长度门限，未归一化才归一化，已归一化与零向量直接返回且多次预处理稳定。
* 效果量级为中等偏小。省去的为距离数学中的范数累加部分，而距离数学本身只占端到端小头，遍历在当前规模下非主导；结果宽度与回包仍主导查询，写入仍由边界编码与提交队列主导。
* 相关问题在 qdrant 中是否同样存在：查询范数缓存问题不存在，无逐候选范数可提；零向量与已归一稳定性问题存在但已用阈值提前返回处理；指令集分化风险存在但已用分路预处理加逐档对拍覆盖；组装宽度与写入批量问题存在但形态更轻，整数偏移省去字符串键解析，批量上限与装载期避建图、按序号封顶确认加钉保护与本轮按量等待加整批预留同形。
