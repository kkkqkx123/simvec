# 当前存储实现与 ref/qdrant 对照：改进分析与修改方案

> 基线：simvec `4305997`；`ref/qdrant` `7c59b2d`（v1.20.1）。只读对照，不运行对照基准、不跨机器比较数字。
> 范围：本地引擎的原生 dense / kind / named 存储。wasm 内存引擎、shard/副本/ raft / WAL delta / 对象存储不在范围内。
>
> 与既有文档的关系：`docs/issue/storage-comparison-with-qdrant.md` 是改造前的历史问题清单，其中的若干结论已经过期；`docs/analysis/named-multi-sparse-comparison.md` 的当前对照节覆盖 named/multi/sparse 三类空间；`docs/plan/long-term/deferred-decisions.md` 记录已决定暂缓的项目。本文只基于当前代码复核整体存储，并提出**新的**修改项，不回填历史结论，也不重复已暂缓项目的论证。

> **实施状态（当前提交）：** 第 3.1、3.2、3.3、3.4、3.6、3.7 项已落地，3.5 完成写时复制（段级复用待后续），3.8 已补性能基准待跑数裁决：WAL blob 已按日志段分片并随截断回收；named/kind checkpoint 已改由维护作业调度并上报真实状态；dense dtype 已写成原生字节宽度并经统一访问边界解码；payload 压缩默认改为 LZ4；崩溃矩阵新增 ACK 后 blob 回收窗口；维护池已拆分为 checkpoint 优先队列与 bulk 队列（`maintenance_tick_secs`、`maintenance_checkpoint_workers`、`maintenance_build_workers`，默认值保持单 worker 串行），同集合同时最多一个作业。HNSW 常驻拓扑完成两阶段：`MmapHnswLinks` 按需解码压缩链接流并强制 dense-from-0 校验，`FrozenHnsw` 以与堆路径逐行镜像的贪心/beam/迭代逻辑直接 serving 冻结段（候选集与堆路径逐项对等已由回归锁定），`HnswLinkOverlay` 为检查点合并预留合并原语；任何写入插入/删除修复按需物化堆图，覆盖写只计 staleness。id tracker 完成两阶段：`ColdIdTracker` 按数字/uuid 分表排序二分，冻结段经已发布 tracker 在 open/checkpoint/压实三处建冷视图，读写/重放/压实计划全走热冷合并查找。payload 写时复制落地：覆盖写只分配新块并延迟释放旧块，检查点按“页同步→tracker 落盘→释放旧块→bitmask 落盘”顺序回收，崩溃窗口由打洞重建自愈并有单测覆盖。条件性优化已由服务端跑数裁决：`wal_replay_bench` 显示扫描占比最高四成且重放不足一秒，段稀疏索引不启动；`snapshot_window_bench` 显示窗口内写入停顿约等于快照拷贝时长，流式快照触发成立、免 WAL 快照因改变恢复语义不采纳；`compaction_io_vs_garbage` 已记录段复用前基线，并发正确性回归已覆盖快照窗口。

## 1. 结论

当前实现已经不再是历史清单描述的状态：WAL 是预分配 mmap 分段加链式 CRC，并已把大向量/JSON 改为 blob 引用；payload 页面带逐值 codec 字节并支持 LZ4；dense 数据按物理段分目录；checkpoint 的无锁批量 fsync、按段持久水位、ACK pin 和快照硬链接增量都已落地；字段索引内容已持久化；named/multi/sparse 的列式布局、MultiArena、postings v2、每空间 ANN 与量化也已完成。**这些不再作为待改进项。**

现阶段与 Qdrant 的真实差距集中在“容量与延迟的规模化”而非“功能有无”：

1. WAL 的 blob 旁文件在生产路径中从不回收，磁盘占用随累计写入单调增长。
2. named/kind 的 WAL checkpoint 在写者持有内部锁的调用栈内同步执行，尾部延迟不可控。
3. declared dtype 没有变成 dense 向量的物理字节宽度，f16/uint8/binary 集合仍按 f32 跨距占用 mmap 与磁盘。
4. HNSW 拓扑在打开时全部解包进堆内 `Arc<Node>` 与邻接 `Vec`，没有 Qdrant 的压缩链接文件与 mmap 常驻策略。
5. 压实仍重写整代；其阻塞点是 payload 页面原地改页，尚不具备安全复用未触及段的条件。
6. id 目录的只读段仍以字符串条目和全局反向哈希表常驻，缺少 Qdrant 的压缩 / 冷加载 id tracker 形态。
7. 维护只有一个串行 worker，named/kind 的维护失败只写日志，运维状态里的部分字段仍是硬编码。
8. payload 压缩默认关闭；named/kind 状态没有上报真实 WAL blob 字节与 gate 等待时间。

第 1、2 项属于可靠性和尾部延迟问题，先做；第 3、4 项决定容量上限，随后做；第 5 项需要先补 payload 写时复制并过架构决策，属于中长期；第 6—8 项按收益与观测证据推进。

## 2. 当前对照矩阵

| 组件 | simvec 当前实现 | Qdrant `7c59b2d` | 判断 |
| --- | --- | --- | --- |
| 提交单元 | `generation.bin` 是唯一提交点；服务文件在 `generations/g<id>/`，段只是代内逻辑边界 | shard 内多个自治 segment，`segment.json` 保存版本与配置，每 segment 独立 tracker / 存储 / 索引 | 单提交点适合本地单写者，保留；段自治能力见第 3.5 项 |
| WAL | `wal/<first-lsn>.bin` 预分配 mmap、随机种子链式 CRC、8 字节对齐、批量一次 `flush_range`；`acked-lsn` 绑定 generation；大字段走 `wal/blobs.bin` 引用 | `lib/wal` 预分配段、后台建段、条目偏移索引、`retain_closed`、异步 flush；本引擎用不到副本历史 | 基本形态已对齐；blob 文件生命周期与段索引/保留策略仍有差距 |
| 向量文件 | `segments/<start>/vectors.bin` 固定 `dim*4` 跨距，dtype 先量化再解码回 f32；named 按空间列式 blob，Multi 用 arena | chunked appendable mmap / immutable `matrix.dat`，元素宽度可为 f32/f16/u8/binary，索引可内联向量 | dense dtype 的物理存储需要改进；named/multi 已完成列式与 arena |
| id 目录 | 每段的 `id_tracker.bin` 持久化 `(id, offset, point_lsn, delete_lsn, free)`；打开时重建全局反向映射 | mutable / immutable / compressed / disk id tracker，能按内存放置策略选形态 | 大集合内存占用有差距，分段冷加载值得做 |
| payload | gridstore 风格页面、tracker + journal + bitmask；逐值 `[crc][codec]` 支持 LZ4；`put_at` 原地改页 | blobstore gridstore 默认 LZ4，tracker journal，页面校验与多种索引变体 | 存储形态已对齐；默认值与写时复制是剩余点 |
| flush / ACK | dense 无锁批量 fsync 后短 gate 发布，ACK 取各段水位最小值并由 pin 钳制；named/kind 在写者锁内同步 checkpoint | flush worker 与 update worker 并行，以 `applied_up_to` 封顶、ACK pin 钳制、失败写回 segment error status | 锁形状已接近；named/kind 的调用位置与 worker 并发度需改进 |
| ANN | 每完成段 HNSW/IVF/量化文件；named 每空间拓扑文件 + 权威列访问 + 写路径增量维护 | HNSW 链接 mmap、压缩链接、residency 策略、batched build / GPU 及图内过滤 | 图语义差距不大；拓扑的驻留形态是容量瓶颈 |
| 压实 | staging → publish → poison → switch → WAL 截断；重写整代；提前拒绝空间不足 | vacuum / merge / indexing optimizer 按段选择，proxy segment 吸收优化期写入 | 提交顺序安全；粒度是长期差距，阻塞点明确 |
| 快照 | 全代 + WAL 有效前缀复制，CRC 清单校验，增量快照按版本/长度/CRC 硬链接复用 | segment manifest 文件版本、流式 tar、可生成无 WAL 快照 | 自包含与增量复用已具备；流式和免 WAL 是条件性优化 |
| 可观测性 | dense 上报按段水位、blob 字节、gate 等待；named/kind 上报按空间状态但部分字段硬编码 | segment error status、flush/optimizer 遥测 | 补齐字段与失败状态即可，不需新 API |

## 3. 需要改进的项目

### 3.1 WAL blob 文件没有回收边界（高）

**现状与证据。** `src/storage/wal_blobs.rs` 的注释与实现都明确：`blobs.bin` 是单个 append-only 文件，记录中的 `BlobRefSpec` 携带绝对 offset；`Wal::truncate_through`（`src/storage/wal.rs`）只 unlink 被 watermark 覆盖的 WAL 段，不触碰 blob 文件；`Wal::truncate()` 才会 `blobs.reset()`，但注释标明它仅供测试拆栈使用。也就是说，生产中的 checkpoint 和压实都保留全部历史 blob，`wal.blob_bytes()` 单调增长，快照也整份复制这些永远不会被重放的字节。

**Qdrant 对照。** `lib/wal` 以段为单位管理日志生命周期，关闭段按 `retain_closed` 有界保留；大字段没有独立的无限增长旁文件。

**风险。** 长时间运行的纯 upsert 集合即使 WAL 段被正常截断，磁盘仍按累计写入线性增长；快照体积同步变大；`needs_checkpoint` 只看 `appended_bytes`，blob 增长不会触发任何回收动作。

**修改方案。** 把单一 `blobs.bin` 改为按 WAL 段生命周期分片：

- 新 blob 文件以所属日志下界命名，放在 `wal/` 内，记录引用改为“分片标识 + 分片内 offset + 原有长度/CRC/版本/类型”。引用形式不再依赖全局 offset。
- blob 分片随 WAL 滚动切换；一批事务的 blob 落在同一分片。分片覆盖的最大 LSN 可从后续分片名或活跃段水位推导，不需要额外持久索引。
- `truncate_through` 在 ACK 发布且对应 WAL 段成功删除后，删除最大引用 LSN 不超过 watermark 的 blob 分片；已被 pin 钳制的水位天然保护快照复制窗口。
- 打开时列举分片并建立索引；记录引用到缺失分片或 CRC 不符一律 `CorruptData`，不提供旧布局读取。`snapshot` 已经整目录复制 `wal/`，清单会自动覆盖新文件。
- 在 `src/storage/fault.rs` 增加“ACK 已发布、blob 分片尚未删除”的崩溃窗口，并加入 `tests/fault_injection_test.rs` 矩阵。

**验收。** 长时间交替写入/检查点后 blob 目录保持有界；重开重放结果与删除前一致；快照内日志与 blob 分片成对校验；故障矩阵的新窗口重开后计数不变。

### 3.2 named/kind checkpoint 在写者锁内同步执行（高）

**现状与证据。** `src/named_store/write.rs` 与 `src/kind_store/write.rs` 在应用批次时检查 `wal.appended_bytes()`，达到阈值就直接调用 `checkpoint_from_locked(inner)`；`NamedStore::checkpoint_from_locked`（`src/named_store/lifecycle.rs`）在持有 gate 与 inner 锁的情况下做所有 blob/arena sync、ANN 重建/持久化、postings flush 和 payload checkpoint。dense 的 `CollectionStore::checkpoint`（`src/storage/store_maintenance.rs`）已经把批量 fsync 移到锁外，并用短 gate 做发布。

**Qdrant 对照。** `lib/collection/src/update_workers/flush_workers.rs` 的 flush worker 与 update worker 并行，用 `applied_up_to` 封顶、最小持久版本 ACK WAL、pin 保护复制窗口。

**风险。** 一次大集合 checkpoint 的 fsync 与 ANN 工作直接计入写者等待，也阻塞搜索；失败只写 `tracing::warn`，`maintenance_status` 看不出维护失败。

**修改方案。**

- 写路径只负责“达到阈值就投递作业”，复用 `checkpoint:{name}` 去重键；`src/engine/maintenance.rs` 的作业分发扩展为 Named/Kind/Dense 三路，与压实作业共用 dispatch 形态。
- 参照 dense checkpoint 拆分 `checkpoint_from_locked`：短锁内取 frontier 与不可变快照，锁外做 blob/arena/ANN/postings/payload 的 I/O，gate 内只做 manifest、posting manifest 与 WAL ACK 的发布。发布时复核 frontier，变化则重试。
- 保留既有提交顺序：`blobs.sync() → arena.sync() → postings.flush_checkpoint(lsn, is_live) → checkpoint_payloads → snapshot::write → wal.truncate_through(lsn)`；不要为了并发改顺序。
- 维护失败写入 `maintenance_status.error` 与 `healthy`，`gate_wait_ms` 报真实值；`wal_blob_bytes` 报真实 WAL blob 字节（当前 named/kind 硬编码为 0）。

**验收。** 写密集回归中 apply 路径不再包含页面 fsync（用测试探针或计数器断言，不靠时间阈值）；checkpoint 后重放计数一致；失败注入后状态可读且集合保持可用。

### 3.3 dense dtype 没有成为物理存储宽度（中高）

**现状与证据。** `src/storage/vectors.rs::quantize_for_storage` 把声明的 dtype 编码后再解码回 `f32`，`VectorSegment::write` 与 `Vectors::read_slot` 始终按 `dim * 4` 读写；`src/types/config/storage.rs` 的 `memory_estimate` 同样按 4 字节/维估价。named/kind 的 blob 已经按 dtype 存原生字节（`src/storage/point_blobs.rs`），dense 默认空间却只获得了精度截断，没有获得空间收益。Qdrant 的 `PrimitiveVectorElement` 在 immutable/chunked dense 存储中直接使用 f32/f16/u8 宽度。

**风险。** 声明 F16/Uint8/Binary 的集合仍按 f32 占用 mmap、磁盘、快照与页面缓存；大维集合容量估算偏松。

**修改方案。**

- 在 `VectorDtypeMeta` 中给出元素宽度，`vectors.bin` 写 dtype 原生字节；F32 保持不变，F16/Uint8 用既有 `encode_typed`，Binary 用位打包布局。
- 读到 f32 的路径统一走解码：`MmapVectorAccess` 扩展为 dtype 感知，或新增 dense typed 访问器，实现 `distance_to` / `distance_between` 的线程本地 scratch，避免每候选分配。精确扫描、HNSW 构建/探测、IVF 训练、量化码构建与压实写出都要切到同一访问边界；`get()` 仍是物化路径。
- 压实写出与 `memory_estimate` 同步按真实宽度计算；快照校验只校验文件本身，dtype 头仍是权威元数据。
- 开发期文件版本仍为 1，旧 f32 跨距布局不做兼容读取；dtype 头或长度不符即 `CorruptData`。

**验收。** 同维度同槽数下 typed 文件显著小于 f32；所有打分路径与 `naive` 基线按项目的 1e-4 契约对齐，dtype 专属测试沿用既有容差约定；压实与快照往返保持 dtype。

### 3.4 HNSW 拓扑全量解包进堆（中高）

**现状与证据。** `src/index/persist.rs::PersistedHnsw` 以 postcard 保存节点与邻接，`src/index/hnsw/persist.rs::from_persisted` 为每个节点创建 `Arc<Node>`、把邻接复制到 `RwLock<Vec<u32>>`，再派生反向链接；`to_persisted` 又整体拷贝回文件。Qdrant 的 `lib/segment/src/index/hnsw_index/graph_links/` 将链接序列化为可 mmap 的 plain/compressed 格式，并提供 `Cold/Cached/Pinned` residency。

**风险。** 打开时间与常驻内存随节点数线性增长，链接的堆表示比压缩文件大得多；大集合与多空间集合无法把图当冷数据使用。

**修改方案。**

- 为完成段的已发布图新增不可变链接文件：节点级 offset 数组 + 分层邻接的 delta/bitpack 码流，读侧以 mmap 视图访问，不物化 `Node`；保留现有文件头版本纪律与 CRC。
- 可变部分仍留在内存 overlay：写入插入、删除修复只改 overlay，搜索对 base 与 overlay 共用 visited 集合；checkpoint 在 frontier 稳定时把 overlay 合并为新的不可变文件并原子换句柄。压实继续用 `src/index/hnsw/remap.rs` 迁移拓扑。
- 图只决定候选顺序，终排仍由权威向量重算，不改变 score 契约。损坏/版本不符的链接文件只让该段降级为精确扫描，不污染集合。

**验收。** 固定种子下拓扑往返与搜索结果与当前实现一致；打开后堆占用不再随链接数线性增长；坏 CRC 的段能降级；与 typed 向量组合时距离结果与 `naive` 对齐。

### 3.5 payload 写时复制是段级压实的门槛（中长期，需先决策）

**现状与证据。** `src/storage/payload_store.rs::put_at` 在共享页内释放旧块并分配新块，页面会被原地改写；因此 `docs/plan/long-term/deferred-decisions.md` 的段级压实条目明确暂缓：任何段级复用都不能复用未触及段。当前压实重写整代（见 `src/storage/compaction.rs`），clean 段也要付出全量 IO。Qdrant 的 vacuum optimizer 只重建最脏段，并用 proxy segment 承载优化期写入。

**修改方案。**

- 门槛：payload 更新改为“分配新块 + tracker/journal 指向新块 + 旧块入空闲表”，使已发布段在压实期间保持字节不变；打开时的 tracker 指针校验与 journal 恢复继续作为权威边界。
- 通过后再做段级压实：在现有 plan/stage/publish 三段拆分上，只重建垃圾比超限的段，clean 段硬链到新代；继续沿用单一 `generation.bin` 提交点与 publish 后 poison 语义，不引入段版本协商。
- 触发器可用段与空间的最差垃圾比，但需绝对数量下限防抖；ACK 仍取最小持久水位。
- 该改动涉及提交安全性，实施前按 `docs/plan/long-term/deferred-decisions.md` 的约定写架构决策记录，不在本方案中直接启动。

**验收。** 只有目标段被重写（文件 inode 或清单版本可验证）；未触及段的查询在 stage 期间不中断；回收数、目录不膨胀、存活集合完整等既有压实回归保持。

### 3.6 id tracker 的只读段内存形态（中）

**现状与证据。** `src/storage/segments.rs` 的 `IdTrackerEntry` 保存字符串 id，`read_id_trackers` 在打开时重建全局反向映射；Qdrant 的 `lib/segment/src/id_tracker/compressed/` 与 `disk_id_tracker/` 为 immutable 段提供紧凑映射与冷加载策略。

**风险。** id 数量增长时，字符串、哈希表和版本表常驻内存；对小 payload 的高基数集合，这部分可能成为主要开销。

**修改方案。** 为完成段的 tracker 增加只读紧凑视图：排序后的 id 编码、`u32` 内槽偏移、删除位图与版本数组，按内存放置策略选择 mmap 冷加载或解包；appendable 尾段仍用可变哈希表。查询侧统一通过枚举访问两类 tracker，WAL 重放只触碰尾段。坏 magic/CRC 依旧 `CorruptData`，compact 重写紧凑视图。

**验收。** 大量 id 的打开内存显著下降，查表结果与现有实现逐 id 一致；重放后的 id→slot 与 live 一致。

### 3.7 维护 worker 的并发与失败可见性（中）

**现状与证据。** `src/engine/core.rs` 只创建一个 `vector-maintenance` 线程；`src/engine/maintenance.rs` 用 `MAINTENANCE_TICK = 30s` 串行处理 build/compact/checkpoint/drain，失败多为 `tracing::warn`。Qdrant 把 flush、update、optimizer 分成独立 worker 并配置并发与节流。

**风险。** 一个大集合的压实会延迟其他集合的检查点；WAL 回收与索引维护互相排队；运维只能从日志判断失败。

**修改方案。** 在保持“每集合同一时刻只有一个维护作业、gate 不变量不变”的前提下，把作业分成检查点/刷新与压实/建图两类，分别设并发上限，检查点优先；周期扫描只负责投递，失败写入 per-collection 状态。并发上限与检查点频率放进 `StorageConfig`，默认值保持当前串行行为。第 3.2 项的作业拆分是本项的前置。

**验收。** 多集合混合负载下检查点不再被长压实阻塞；`maintenance_status` 能区分“未 checkpoint”“检查点失败”“压实失败”；既有 dedup 键不产生重复作业。

### 3.8 小项与条件性优化（低）

- **payload 压缩默认值。** `StorageConfig::payload_compression` 默认 `None`，Qdrant blobstore 默认 LZ4；逐值 codec 字节已经支持新旧值共存，因此把默认改为 `Lz4` 不需要迁移，但应先用 `QUICK=1 cargo bench` 做本地 smoke，确认小 payload 的 CPU 代价可接受，配置仍可显式关闭。
- **状态字段。** named/kind 的 `wal_blob_bytes`、`gate_wait_ms` 当前硬编码为 0，随第 3.2 项一起改为真实值；不要为此扩展 C ABI，字段已存在。
- **WAL 段索引与后台预建。** Qdrant 保留条目偏移索引与更多预建段；simvec 的 replay 是顺序 mmap 扫描，单写者场景足够。只有当重放时间成为启动瓶颈时，再在 WAL 段内加稀疏 offset 索引；`retain_closed` 与 WAL delta 属于副本能力，不引入。服务端实测（devs，同机同档）：单段扫描占比不足一成，多段（11 段）升至四成但重放总量不足一秒，未同时满足扫描主导与启动瓶颈两条，不启动。
- **流式/免 WAL 快照。** 当前全代复制加硬链接增量和 pin 已解决主要成本；只有在快照窗口实测阻塞写入时，才按 Qdrant 的 manifest 文件版本设计流式 tar 与无 WAL 快照，不改变现有自包含恢复语义。服务端实测（devs，同机同档）：快照全程持有队列门与维护锁，窗口内写入停顿约等于拷贝时长，触发成立；但免 WAL 会改变快照自包含恢复语义，不采纳，只做流式（拷贝期放行写入、收尾重 pin 补齐 WAL 尾部）。流式实现为 correctness 关键的大改动，待立项后实施。

## 4. 明确保留的差异

- 单写者 `flock` 与 `generation.bin` 单一提交点：比多 segment 版本协商更易验证；publish 后 poison 重开是保守但安全的选择。
- 无集群能力：shard、副本、Raft、clock tag、删除版本与 WAL delta 都是分布式需求。
- 开发期格式版本保持 1：不做旧布局兼容读取，坏 magic/CRC 即 `CorruptData`，派生文件可丢弃重建。
- 已暂缓的项目不做重复论证：per-space ACK 水位、Multi 点级 ANN/量化、近似基数估计、Cosine 稀疏剪枝等以 `docs/plan/long-term/deferred-decisions.md` 为准；named/multi/sparse 的逐项现状以 `docs/analysis/named-multi-sparse-comparison.md` 为准。

## 5. 实施顺序与依赖

```text
WAL blob 分片回收 ──────────────┐
named/kind 后台 checkpoint ─────┼──> 维护 worker 分组/节流 ───> 失败状态与观测补齐
                               │
dense typed 物理存储 ──> HNSW 压缩链接 mmap                 │
                                                          │
payload 写时复制 + 架构决策 ──> 段级压实 ─────────────────┘
```

1. **第一批（可靠性与延迟）**：第 3.1、3.2、3.8 的状态字段。三项互不依赖，可分别提交。
2. **第二批（容量）**：第 3.3，然后第 3.4；typed 访问边界先统一，图文件改造才不会重复改距离路径。
3. **第三批（调度）**：第 3.7，消费第一批暴露的作业形态与失败状态。
4. **第四批（长期）**：先完成第 3.5 的 payload 写时复制与架构决策，再谈段级压实；第 3.6 可在此之前独立推进。

任何涉及磁盘布局的切片必须同时更新 `AGENTS.md` 的存储章节、对应回归与故障矩阵；不创建旧布局读取分支，不新增版本 2 模块。

## 6. 统一验收纪律

- 功能：`cargo test -p simvec`；C ABI 无变化，因此不需要重新生成 `include/simvec.h`，但涉及状态字段时仍按项目约定核对绑定矩阵。
- 崩溃：扩展 `src/storage/fault.rs` 的点位表与 `tests/fault_injection_test.rs` 矩阵，覆盖新增的 ACK/删除窗口；断言重开后计数与可见点集合不变。
- 性能：只做 `QUICK=1 cargo bench` 级别的本地 smoke，不跨机器、不与 QUICK 之外的数字比较；容量类改动以文件大小、常驻内存与重放字节数等可复现指标验收。
- 格式：文件头版本位保持 1；magic/CRC/版本不符一律报错或按派生文件丢弃重建，严禁用“兼容旧格式”掩盖布局变化。
