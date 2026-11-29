# 命名向量 / 多向量 / 稀疏向量：simvec 与 Qdrant 对比分析

本文对比 simvec 原生存储与 Qdrant 在**命名向量（named vectors）、多向量（multivector / late interaction）、稀疏向量（sparse vectors）**三类空间上的存储布局与查询执行逻辑，并给出可执行的差距定性。完整问题清单见 `docs/analysis/named-multi-sparse-issue-list.md`，分阶段修改方案见 `docs/plan/named-multi-sparse-remediation.md`。

> **实施进展（本文 §1–§8 保留改动前基线，不回填历史结论；当前状态见 §10）：** 逐项落地状态以代码为唯一事实源。本版于 `be27483`（2026-11-29）逐条复核并在本机跑通全量测试，结论集中在 §10；历史基线与“必须改进”的定性判断保持原样，作为差距的原始证据。查询入口：`docs/plan/named-multi-sparse-status-audit.md`（上一轮落地核查）、`docs/plan/design/README.md`（细化设计与决策）、`docs/plan/remaining-work-plan.md`（上一轮执行方案与状态表）、`docs/plan/named-multi-sparse-remediation.md`（分阶段方案 + 当前剩余任务）。本文对比分析本身仍是基线证据，供上述方案引用。

> 基线：simvec `57fc0cf`（§1–§8 的对照基线）、复核基线 `be27483`（当前 HEAD，`update advanced vec 3`）；Qdrant `23065a0`（v1.20.2，depth=1，复核时重新克隆确认与基线为同一提交）。执行前已按仓库 `AGENTS.md` 的项目规范确认命令边界、存储布局、WAL/生成代提交契约和 score 契约；本文结论以代码为准，不采信过期文档描述。
>
> 证据路径：`src/…` 为 simvec，`lib/…` 为 Qdrant，格式 `路径:行号`。本文只覆盖本地库；wasm 内存引擎、Qdrant 集群/WAL delta/对象存储不在范围内。
>
> 术语对齐：Qdrant 把稀疏向量放在单独的 `sparse_vector_data` 表，dense/multi 放在 `vector_data` 表；simvec 用 `VectorKind::{Dense,Sparse,Multi}` 区分，multi 是“带 `multi_config` 的 Dense 空间”。两边都把无名默认空间记为空串 `""`（`src/types/config/vectors.rs:13`，`lib/segment/src/data_types/vectors.rs:259`）。

## 1. 结论摘要

| 维度 | simvec | Qdrant 1.20.2 | 定性 |
| --- | --- | --- | --- |
| 空间配置粒度 | 每空间 kind/dim/distance/dtype；**index 与 quantization 是 collection 级**，`spaces.json` 中写死 `quantization: None`（`src/named_store/lifecycle.rs:1078-1108,423-458`） | 每空间独立 size/distance/datatype/storage_type/index/quantization/multivector_config/on_disk（`lib/segment/src/types.rs:2221-2240`） | 必须改进：混合集合被迫整体 Flat |
| 物理布局 | **行式 blob**：一个点的所有空间打成一个 `pack_named` 记录，空间索引用 `u16`（`src/storage/point_blobs.rs:120-131`） | **列式 per-space**：`vector_storage-<name>/`、`vector_index-<name>/`，空名回退裸前缀（`lib/segment/src/segment_constructor/segment_constructor_base/paths.rs:6-12,39-48`） | 必须改进：读一个空间要解析整行、patch 要重写整行 |
| Multi 存储 | 同一行 blob 内的 `flat + dim` 字节，`VectorData::Multi`（`src/types/point.rs:14-53`） | 展平矩阵 `vectors/` + 每点 `MultivectorMmapOffset{offset,count,capacity}` 的 `offsets/`，原地覆写优先（`lib/segment/src/vector_storage/multi_dense/appendable_mmap_multi_dense_vector_storage.rs:37-46,136-170`） | 必须改进：无原地更新、无容量复用 |
| Sparse 索引 | bucket 文件 + 内存 `HashMap<term, Vec<Chain>>` 字典，未压缩 `(slot,f32)` 记录（`src/storage/postings.rs:1-45,137-163`） | Blobstore 存点向量（indices delta-bitpack），独立 `inverted_index.dat`，id 用 BitPacker4x 压缩、权重按 posting 量化 f32/f16/u8（`lib/sparse/src/index/compressed_posting_list.rs:17,372,407`） | 必须改进：内存与磁盘成本、无 datatype/IDF/on_disk |
| Dense named ANN | 有 per-space HNSW（`spaces/<space>/ann/hnsw.bin`），但**每次 checkpoint 全量重建**；探测时 `tombstones: None, filter_mask: None`（`src/storage/space_ann.rs:119-174`） | 每空间独立 HNSW 配置；图内过滤 `OptimizedFilter` + 基数估计选策略（`lib/segment/src/index/hnsw_index/point_scorer.rs:61,106,120-161`） | 必须改进：重建成本与过滤召回 |
| Sparse 查询规划 | `max_df <= live*2` 几乎恒真，实际永远走 postings；无 top-k 剪枝（`src/kind_store/score.rs:108-115,41-100`） | `query_cardinality.max < full_scan_threshold`（默认 5000 条）二选一；`max_next_weight` 前缀剪枝、10k 批量累加（`lib/segment/src/index/sparse_index/sparse_vector_index/read_view/search.rs:285-304`，`lib/sparse/src/index/search_context.rs:25,70-73,159`） | 必须改进：选择性过滤与高频词场景 |
| Multi 查询 | 全表 exact MaxSim，逐对调用内核（`src/kind_store/score.rs:190-215`） | 点级 HNSW + MaxSim 作边权；metric 层 SIMD + 顺序预取批读（`lib/segment/src/vector_storage/query_scorer/mod.rs:71-102`，`lib/segment/src/vector_storage/common.rs:22`） | 差距：无 ANN 与向量化；短期可接受 long-term 目标 |
| 多目标融合 | 每个空间独立全量搜索后 RRF/DBSF（`src/named_store/read.rs:345-366`） | prefetch + RRF/DBSF 在 shard/collection 层执行（`lib/collection/src/shards/local_shard/query.rs:425-436`） | 架构差异可接受，但有功能性 bug（见清单 F-1/F-2） |
| 字段索引 | named/kind 集合显式拒绝创建字段索引（`src/engine/data.rs:266-278`） | payload 索引是 segment 级、与向量类型无关（`lib/segment/src/index/field_index/mod.rs:68`） | 必须改进：过滤始终 O(N) JSON 解析 |
| 更新/删除/压实 | 覆盖写=新槽位+新 blob+旧槽位墓碑；named/kind 压实仅手动（`src/named_store/lifecycle.rs:855-898`，`src/engine/maintenance.rs:78-95`） | appendable 段原地更新；tombstone 位；optimizer 后台压缩段（`lib/segment/src/segment/segment_ops.rs:650-698`） | 必须改进：更新放大与无后台回收 |

## 2. 配置模型：空间是一等公民还是集合的附属

### 2.1 Qdrant

`VectorsConfig` 是 `Single(VectorParams) | Multi(BTreeMap<name, VectorParams>)`（`lib/collection/src/operations/types.rs:1632-1635`）。每个名字对应一个 `VectorDataConfig`，其中同时携带 `size / distance / storage_type / index / quantization_config / multivector_config / datatype`（`lib/segment/src/types.rs:2221-2240`）。SegmentConfig 用 `vector_data: HashMap<VectorNameBuf, VectorDataConfig>` 与 `sparse_vector_data` 两张表保存（`lib/segment/src/types.rs:1782-1783`）；`SegmentConfig::quantization_config(name)` 只查本空间（`lib/segment/src/types.rs:1830-1834`），collection 默认量化在 `to_base_vector_data` 中按空间合并并过滤 appendable 不支持的类型（`lib/collection/src/config.rs:707-758`）。名字经过 `check_vector_name_path` 防 `../` 逃逸（`lib/segment/src/segment_constructor/segment_constructor_base/paths.rs:18-37`）。

### 2.2 simvec

`CollectionConfig.vectors` 已经是一张 `VectorsConfig` 映射（`src/types/config.rs:29-33`），每空间可独立声明 Dense/Sparse/Multi 与 `dtype`（`src/types/config/vectors.rs:43-61`）。但三个关键参数仍是 collection 级：

- `index: IndexConfig` 是集合级字段（`src/types/config.rs:38`），`validate_kind` 规定只要有一个非 Dense 空间，整集合必须是 `Flat`（`src/types/config.rs:172-191`）。测试注释也确认混合集合不做 ANN（`src/named_store_tests.rs:681-690`）。
- `quantization_config` 同样是集合级，且非 Dense 空间直接拒绝（`src/types/config.rs:185-190`）。
- `spaces.json` 的 `SpaceMeta` 虽预留 `index/quantization/dtype/segment_slots`（`src/storage/spaces_meta.rs:51-74`），但 named 写入时 `quantization` 恒为 `None`（`src/named_store/lifecycle.rs:1100,440`），打开时 `index` 取任意第一个空间的值当作全集合配置（`src/named_store/lifecycle.rs:152-159`）。

空间在 blob 内的索引是**派生的隐式 `u16`**：`space_order()` 按 `BTreeMap` 名字顺序编号，没有写入磁盘（`src/named_store/lifecycle.rs:1180-1188`）。当前没有增删空间的 API，所以现版本稳定；但一旦支持 `add_vector_space` 或迁移时改变名字集合，所有旧 blob 的解释会整体错位，且没有版本位可以检测。Qdrant 的目录名直接用空间名（`vector_storage-<name>`），不存在这个隐患。

## 3. 物理存储：行式 blob 与列式 per-space

### 3.1 simvec 的 named/kind 布局

`NamedStore::upsert` 把该点所有空间的编码结果交给 `pack_named(entries)`：4 字节计数 + 每条 `(u16 索引, u16 保留, u32 长度, bytes)`，追加到 `spaces/<space>/segments/<start>/points.bin`（行式、append-only，`src/storage/point_blobs.rs:120-131`）。查询时 `named_entries()` 每次调用都会**分配一个 `Vec<(u16, &[u8])>`**（`src/storage/point_blobs.rs:160-181`），而热路径每个候选点都调用一次（`src/named_store/read.rs:268-271`），ANN 重建也是每个点每个空间各一次（`src/named_store/lifecycle.rs:372-417`）。

后果：

1. 读 `text` 空间时仍要遍历并解析同一行的 `image`、`keywords` 等全部条目；
2. `patch_named` 必须读出整行、替换目标条目、再写回整行（`src/named_store/lifecycle.rs:910-940`）；
3. 因为稀疏 posting 以 `(slot, term)` 寻址，patch 必须把新槽位上**所有稀疏空间**重新倒排一遍（`src/named_store/lifecycle.rs:942-960`）；
4. 每次 upsert/覆盖都新增槽位和 blob 字节（`src/named_store/lifecycle.rs:869-897`），named/kind 不在后台压实调度内（`src/engine/maintenance.rs:78-95`），高频更新会持续膨胀 `points.bin` 与 `points: Vec<Option<NamedPoint>>`。

### 3.2 Qdrant 的 per-space 布局

`vector_storage-<name>/` 和 `vector_index-<name>/` 是 segment 内的扁平前缀目录（`lib/segment/src/segment_constructor/segment_constructor_base/paths.rs:6-12,39-48`）；appendable dense 内部有 `vectors/`、`deleted/`（`lib/segment/src/vector_storage/dense/appendable_dense_vector_storage.rs:27-28`），multivector 再加 `offsets/`（`lib/segment/src/vector_storage/multi_dense/appendable_mmap_multi_dense_vector_storage.rs:37-39`），immutable dense 用 `matrix.dat + deleted.dat`（`lib/segment/src/vector_storage/dense/dense_vector_storage.rs:31-32`）。量化文件与向量目录共址（`lib/segment/src/segment_constructor/segment_constructor_base/create_segment.rs:211-218`）。

多层 chunked 存储使多向量更新不必重写整行：子向量展平写进 `vectors/`，`offsets/` 每个点保存 `{offset,count,capacity}`；`count <= capacity` 时原地覆写，否则追加到尾部并改 offset（`lib/segment/src/vector_storage/multi_dense/appendable_mmap_multi_dense_vector_storage.rs:136-170`）。`BufferedOffsets` 用同一时刻的快照保证 offsets 永不指向超过 vectors 持久长度的行（`lib/segment/src/vector_storage/multi_dense/buffered_offsets.rs:1-50`）。这与 simvec “整行重写 + 全空间重倒排”形成直接对比。

### 3.3 稀疏数据的物理形式

- simvec：点向量仍在 blob 行里；倒排在 `postings/<bucket>.bin`，记录 `[u32 term][u32 count][(u32 slot,f32 w)*]`，term 字典 `HashMap<u32, Vec<Chain>>` + `doc_freq: HashMap<u32,u32>` + `pending` 全在内存（`src/storage/postings.rs:10-20,137-163`）。写路径只追加 chain，同一 term 的多条 chain 在 checkpoint 时由 `merge_chains` 合并成一条（旧实现的 `MAX_CHAINS=8` 写路径整桶重写已删除）。删除的点保留 posting，查询期由 live slot 过滤；`df` 只统计 live 槽（`src/storage/postings.rs`）。
- Qdrant：点向量在 Blobstore/gridstore 页面，单向量用 delta-bitpacked u64 存 indices + f32 values（`lib/segment/src/vector_storage/sparse/stored_sparse_vectors.rs:11-16,40-56`）；倒排独立文件 `inverted_index.dat`（`lib/sparse/src/index/inverted_index/mod.rs:26`），id 用 `BitPacker4x` 严格升序 delta 压缩、分块尾块 remainder（`lib/sparse/src/index/compressed_posting_list.rs:17,372,407`），每 posting 有独立量化参数（`lib/sparse/src/index/compressed_posting_list.rs:350`）。全局 `DimId(u32)` 先经 `IndicesTracker` 重映射成段内稠密 `DimOffset(u32)`，倒排变成可下标数组（`lib/segment/src/index/sparse_index/indices_tracker.rs:15,39,53-73`）。

## 4. 写入、更新与删除语义

| 行为 | simvec | Qdrant |
| --- | --- | --- |
| 整点 upsert | `upsert_batch` 要求携带**全部**声明空间；`validate_vectors` 用 `vectors.len() != spaces.len()` 拒绝（`src/named_store/write.rs:21-33`，`src/named_store/lifecycle.rs:996-1003`） | `replace_all_vectors` 遍历全部 `vector_data`，缺失名字写空（`lib/segment/src/segment/segment_ops.rs:60-80`） |
| 部分空间更新 | 只有 `patch_named`，要求是已存在点，重写整行并重倒排全部稀疏空间（`src/named_store/write.rs:76-92`，`src/named_store/lifecycle.rs:910-970`） | `update_vectors` 只遍历传入项，注释明确 “unspecified vectors untouched”（`lib/segment/src/segment/segment_ops.rs:82-110`） |
| 空间名校验 | validate 阶段按声明表检查（`src/named_store/lifecycle.rs:973-1023`） | `check_named_vectors` → `vector_name_not_exists`（`lib/segment/src/common/mod.rs:153-174`） |
| 稀疏输入约束 | `normalized()` 先排序；`validate` 用 `HashSet` 查重并拒绝重复（`src/types/point.rs:91-104,118-147`）；允许负权重（`src/types/point.rs:144-145`） | `SparseVector::new` 校验长度相等与唯一，不排序不合并；入库/打分前 `double_sort`（`lib/sparse/src/common/sparse_vector.rs:46,130,305-319`） |
| Multi 上限 | `max_vectors_per_point` 是写入前的硬校验（`src/types/point.rs:164-169`） | `max_vectors` 只是 strict-mode 运行期限制，不是物理上限（`lib/segment/src/types.rs:1315,1351-1352`） |
| 删除 | 旧槽位打墓碑，posting 保留直到压实；named/kind 压实必须手动调用 | append-only 段只打 id_tracker tombstone，不向向量传播删除；optimizer 合并段时压缩（`lib/segment/src/segment/segment_ops.rs:650-698`） |
| flush 顺序 | named/kind：`blobs.sync() → postings.flush(lsn) → checkpoint_payloads → snapshot::write → wal.truncate_through(lsn)`（`AGENTS.md:31`，`src/named_store/lifecycle.rs:460-509`） | segment：id mapping → 各空间向量 → 量化 → payload → 最后写 id 版本；每空间内部 vectors→offsets→deleted（`lib/segment/src/segment/entry.rs:479-483,555-570`） |

## 5. 查询执行差异

### 5.1 Dense 命名空间

simvec 的命名 dense 空间**已经**有独立的 HNSW（`src/storage/space_ann.rs:1-12,36-44`），README “named dense still use exact scan” 已过期。查询流程是：

1. `reject_exact_query_controls` 拒绝 `search_mode / nprobe / quantization`（`src/named_store/read.rs:141`，`src/types/query.rs:478-485`）；
2. 若图已训练，用硬编码 `ef = clamp(limit*8,32,512)`、`k = max(limit*4, ef)` 探测（`src/named_store/read.rs:215-223`）；用户无法传 `ef_search`，`SearchMode::Range` 在 named 集合直接报错；
3. `SpaceAnn::probe` 的上下文 `tombstones: None, filter_mask: None`（`src/storage/space_ann.rs:159-174`）——过滤只能在候选集外做，过滤选择性高时返回数会明显少于 `limit`，也没有 dense 主集合已有的迭代扩宽；
4. 候选打分仍从行 blob 解码（`src/named_store/read.rs:240-290`）。

索引构建上，每次 checkpoint 都对**每个** dense 空间做一次全量重建（`src/named_store/lifecycle.rs:460-467` → `rebuild_ann:348-420`），并额外维护一份 `spaces/<space>/ann/vectors.bin`（`src/storage/space_ann.rs:71,119-137`），即 dense 向量在 blob 与 ANN 目录各存一份。Qdrant 则按 segment 增量建图、按空间配置 hnsw，并在图遍历时用 `OptimizedFilter` 与 `CardinalityEstimation` 决定策略（`lib/segment/src/index/hnsw_index/point_scorer.rs:61,106,120-161`，`lib/segment/src/index/query_optimization/resolve_filter.rs:34,69-84`）。

### 5.2 稀疏空间

simvec 的两条路径：`prefer_posting_scan` 比较“最大查询词文档频率”和 `live*2`（`src/kind_store/score.rs:108-115`）。因为 posting 中只有活点+历史墓碑，df 几乎不可能超过 `2*live`，所以**实际永远走 postings**。倒排遍历把每个命中点的分数累加进 `HashMap<u32,f32>`（`src/kind_store/score.rs:49-75`），结束后按 Cosine 除以缓存范数（`src/kind_store/score.rs:80-93`），再全表排序取 TopK（`src/kind_store/read.rs:235`）；没有按 query 权重降序处理、没有前缀上界剪枝、没有 top-k heap。过滤在每次 posting 命中时计算，并按 slot 缓存 verdict（`src/kind_store/score.rs:59-73`、`src/named_store/read.rs:164-180`）。

Qdrant 用 `query_cardinality.max < full_scan_threshold`（默认 5000，**条数**）决定全扫描还是倒排（`lib/segment/src/index/sparse_index/sparse_vector_index/read_view/search.rs:285-304`，`lib/segment/src/types.rs:2434`）；倒排按 id 批量累加 `ADVANCE_BATCH_SIZE=10000`（`lib/sparse/src/index/search_context.rs:25,159`），用 `max_next_weight` 前缀最大值剪枝，负权重 query 直接禁用剪枝（`lib/sparse/src/index/search_context.rs:70-73,334,349-409`）。另支持 `Modifier::Idf`（`lib/segment/src/data_types/modifier.rs:13`）和索引权重 datatype。两边差异：simvec 支持 sparse Cosine（靠每空间范数缓存，见 `src/named_store.rs:77`、`src/kind_store/score.rs:80-93`），Qdrant 稀疏只有 dot（`lib/sparse/src/common/sparse_vector.rs:67-91`）；这是 simvec 的额外能力，应保留，但要把它纳入成本模型。

### 5.3 多向量

simvec 的 MaxSim 对每个 query 子向量遍历所有 stored 子向量取最大值再求和（`src/kind_store/score.rs:190-215`），内层复用 `crate::distance::distance` 内核，score 转换遵循全库 higher-is-better 契约（`src/distance.rs:53-59`）。查询是**全表扫描**：候选 = 所有 live slot（`src/kind_store/read.rs:191-196`），没有 offsets 定位、预取批处理、量化或 ANN。

Qdrant 的 MaxSim 主体同样是双重循环（`lib/segment/src/vector_storage/query_scorer/mod.rs:71-91`），但相似度走 SIMD metric 层（`lib/segment/src/spaces/simple_avx.rs:8`），query 在构造 scorer 时 `TMetric::preprocess` 预归一化（`lib/segment/src/vector_storage/query_scorer/multi_metric_query_scorer.rs:37-73`），顺序预取批读（`lib/segment/src/vector_storage/multi_dense/appendable_mmap_multi_dense_vector_storage.rs:245-266`）。图在**点级**构建，MaxSim 作为边权（`lib/segment/src/index/hnsw_index/graph_layers_builder.rs:496,609`），图规模随点数而非子向量数增长。多向量量化在 Qdrant 已支持，且是专用 MaxSim 实现（`lib/segment/src/vector_storage/quantized/quantized_multivector_storage/mod.rs:300-360`）。

### 5.4 过滤、分页与多目标融合

两边都在候选命中时检查 payload 过滤，但 simvec 的 named/kind **不支持字段索引**（`src/engine/data.rs:266-278`），`filter::matches` 直接解析每个候选的 JSON；Qdrant 有 segment 级 payload 索引与基数估计（`lib/segment/src/index/field_index/mod.rs:68`）。

simvec 的多目标搜索把每个目标当作独立查询再融合（`src/named_store/read.rs:345-366`）：每个目标都做自己的全量扫描、过滤和 TopK，`fuse_rankings` 再按 RRF/DBSF 合并（`src/types/query.rs:90-140`）。Qdrant 用 prefetch + `using:<name>` 表达，融合在 shard/collection 层（`lib/collection/src/operations/universal_query/collection_query.rs:41,72,80`，`lib/collection/src/shards/local_shard/query.rs:425-436`）。架构差异可接受，但 simvec 的融合实现存在两处功能性 bug（F-1、F-2，见问题清单）。

## 6. 快照、压实与运维状态

> 本节为 `57fc0cf` 基线陈述，其中"压实只能手动触发""maintenance_status 硬编码 persisted_lsn=0"两条已在 `be27483` 变化（见 §10 第 10、11 行）。

- simvec 的快照按生成代整体复制，named/kind 的 posting manifest 必须与 snapshot 的 lsn 一致，否则字典丢弃重建（`AGENTS.md:26-31`，`src/storage/postings.rs:32-39`）；压实重写整个 generation（`src/named_store/lifecycle.rs:513-582`），且只能手动触发。
- Qdrant 的 segment 是独立自治单元，optimizer 按段做增量压实，快照按 manifest 文件版本增量复制，shard 层有 `applied_seq.json` 记录 WAL 进度（`lib/collection/src/update_workers/applied_seq.rs:13-16,79`）。
- simvec 的 `maintenance_status` 对 named/kind 直接返回“单段、健康、persisted_lsn=0”（`src/engine/maintenance.rs:78-95`），运维侧看不到 postings/ANN 的持久水位与落后量；这与 Qdrant 按空间版本追踪形成明显差距。

## 7. 文档与代码不一致

> 本节记录基线时点的漂移。原第 1、2 项已修复；新增第 4、5 项为 `be27483` 复核发现的**新**漂移，仍需处理（见问题清单 D-4/D-5）。

1. ~~`README.md` 的 “Vector space model” 仍写“命名 dense 空间只用 exact scan”~~ —— **已修复**：`README.md:76`、`README_zh.md:76` 改为“每空间 `index`/`quantization`，dense+HNSW 有独立图，Flat/sparse/multi 走 exact”。
2. ~~`docs/issue/storage-comparison-with-qdrant.md:7` 引用不存在的 `docs/plan/storage-remediation-tasks.md`~~ —— **已修复**：该行改为指向本文与 `docs/plan/design/README.md`、`remaining-work-plan.md`，历史结论保留。
3. `src/types/config/vectors.rs` 明确 sparse 无词表界，`CollectionConfig::with_sparse` 以 `SPARSE_DIM_BOUND = u32::MAX+1` 作为有限校验上界（`src/types/config.rs:85-98`）；`check_view` 用 `meta.vector_size` 做上界检查（`src/named_store/lifecycle.rs:1228-1241`），语义一致但读代码时容易误认为 sparse 有真实词表限制。**仍成立**（低优先，文档性澄清）。
4. **新增**：`README.md:76` 与 `README_zh.md:76` 仍写“kind/named compaction stays a manual `compact_collection` operation”，但 named/kind 已接入后台压实调度（`src/engine/maintenance.rs:254-271,410-417`，`src/named_store/read.rs:70-77`），`AGENTS.md:34` 也已描述该行为。属 P-5 落地后的反向漂移，列入 D-4。
5. **新增**：`docs/binding-matrix.md:3` 统计口径写“共 56 个导出函数”，而 `include/simvec.h` 当前为 58 个；`simvec_update_named_vectors`（`include/simvec.h:704`）已由 Python/JS/Go/Java/R 五端封装，却未出现在矩阵任何一行。列入 D-5。

## 8. 差距定性

**可保留的差异**：本地库不需要 shard/副本/raft/WAL delta；单一 generation 提交点与单写者 `flock` 比多 segment 版本协商更容易验证；发布后 poison 后重开是保守但安全的正确性选择；simvec 独有的 sparse Cosine 与低依赖、单进程部署形态不属于缺陷。

**必须改进的能力差距**（括号内为 `be27483` 复核状态，详见 §10）：

1. 空间配置粒度：index/quantization/存储类型必须下沉到每空间（**已下沉**，量化仍不生效）；
2. 存储按空间列式化，至少先让 patch 与读取只触碰目标空间（**已列式化**，patch 仍新槽 + 重倒排全部稀疏空间）；
3. Multi 的 offsets + 原地更新与后台压实（**offsets/原地更新已完成**；Multi 量化、点级 ANN 仍未做，且已决策后置）；
4. Sparse 的紧凑倒排、datatype/IDF/on_disk 与基于基数的规划、top-k 剪枝（**压缩/IDF/datatype/规划器已完成**，`on_disk` 与多词剪枝仍缺）；
5. 过滤索引与基数估计进入 named/kind 路径（**已完成**）；
6. ANN 增量维护、过滤内图搜索与用户可调 `ef_search`（**ef 与上层扩宽/回退已完成，写路径增量 insert/heal 已完成；checkpoint 全量重建与图内过滤仍缺**）；
7. 两处融合 bug 与可观测性缺失（**已修复/已补齐**，可观测性仍缺 `ann_needs_rebuild` 与字节级垃圾比）。

## 9. 证据索引

| 主题 | simvec | Qdrant |
| --- | --- | --- |
| 配置 | `src/types/config.rs:29-38,172-191`；`src/storage/spaces_meta.rs:51-74` | `lib/segment/src/types.rs:2221-2240`；`lib/collection/src/operations/types.rs:1632-1655` |
| 目录 | `src/storage/postings.rs:10-20`；`src/storage/space_ann.rs:29-69` | `lib/segment/src/segment_constructor/segment_constructor_base/paths.rs:6-48` |
| 编码 | `src/storage/point_blobs.rs:120-181`；`src/types/point.rs:14-53` | `lib/segment/src/vector_storage/multi_dense/appendable_mmap_multi_dense_vector_storage.rs:37-46,136-170`；`lib/segment/src/vector_storage/sparse/stored_sparse_vectors.rs:11-56` |
| Sparse 索引 | `src/storage/postings.rs:137-163,269-285` | `lib/sparse/src/index/compressed_posting_list.rs:17,350,372` |
| 查询 | `src/named_store/read.rs:135-341`；`src/kind_store/read.rs:134-272`；`src/kind_store/score.rs:41-215` | `lib/segment/src/index/sparse_index/sparse_vector_index/read_view/search.rs:285-304`；`lib/segment/src/vector_storage/query_scorer/mod.rs:71-102` |
| 融合 | `src/types/query.rs:90-188`；`src/named_store/read.rs:345-366` | `lib/collection/src/shards/local_shard/query.rs:425-436` |
| 运维 | `src/engine/maintenance.rs:78-95`；`src/engine/data.rs:266-278` | `lib/segment/src/segment/entry.rs:479-483,555-570`；`lib/collection/src/update_workers/applied_seq.rs:13-16` |

## 10. 当前实现对照（复核基线 `be27483`）

**复核方式**：逐条读代码取证据（不采信文档自述），并在本机跑全量测试。命令与结果：

```text
cargo test  --offline --ignore-rust-version -p simvec         # 479 lib + 118 集成，0 failed
cargo build --offline --ignore-rust-version --features c_api  # 通过，include/simvec.h 无 diff
```

> 仓库声明 `rust-version = 1.97`，本机工具链为 1.93，故加 `--ignore-rust-version`；该开关只跳过版本门禁，不改变编译语义。CI/发版仍应按 `AGENTS.md:7` 用满足版本的工具链复核。

**逐维度现状**（编号对应 §1 表格自上而下的 11 行）：

| # | 维度 | 现状 | 证据 | 与 Qdrant 的剩余差距 |
| --- | --- | --- | --- | --- |
| 1 | 空间配置粒度 | 已下沉：每空间 `index`/`quantization`/`dtype`，`spaces.json` v2 持久化并纳入 checksum；混合集合允许 dense 空间单独 HNSW；per-space 量化**已参与检索**（`spaces/<space>/quant/` 只用于图遍历，分数由权威 blob 重算） | `src/types/config/vectors.rs:100-160`；`src/storage/spaces_meta.rs:42-68`；`src/storage/space_quant.rs`；`src/engine/core.rs:186-196`（仅非 Dense kind 被强制 Flat） | 无（per-query 量化覆盖仍按设计拒绝；Product 对 named 无训练调度，明确报 `InvalidConfig`） |
| 2 | 物理布局 | 已列式：每空间独立 `points.bin` 列，点记录只持有各空间 `BlobRef`；热路径只开目标列 | `src/named_store.rs:52-60,316`；`src/named_store/lifecycle.rs:26`；`src/named_store/read.rs:373-380`（`space_blobs(target)` 单次借用） | patch 仍分配新槽并重倒排**全部**稀疏空间（slot 寻址所限，`src/named_store/lifecycle.rs:1141-1150`） |
| 3 | Multi 存储 | 已实现 per-space `MultiArena`（`vectors.bin` 扁平子向量 + `offsets.bin` `{offset,count,capacity}`），容量内原地覆写；`arena_slots` 与点槽解耦 | `src/storage/multi_arena.rs`；`src/named_store.rs:58-61` | Multi 量化（D13 后置）、点级 ANN（D12 决策不做） |
| 4 | Sparse 索引 | v2 编码：delta-bitpack 分块 + f32/f16 权重 + manifest 绑定 lsn/段号，坏 magic/CRC 即 `CorruptData`；写路径纯追加，链合并在 checkpoint（`merge_chains`），df 只统计 live 槽 | `src/storage/postings.rs`（`FORMAT_VERSION=2`、`flush_checkpoint`、`refresh_doc_freq_live`）；回归 `repeated_flushes_collapse_into_one_record_per_term` | 字典仍全量常驻（`HashMap<…>`）；`cursor()` 物化并按 slot 排序；无 `on_disk`/per-posting 量化参数（均未排期） |
| 5 | Dense named ANN | `SpaceAnn` 只存拓扑、无 `ann/vectors.bin`；写路径增量 insert/heal；checkpoint 只做增量持久化（槽位集哈希 + `rows.bin` sidecar，图与 `Arc` 指针不变）；`ef` 可由查询传入；过滤不足时抬升 ef/k（≤3 轮）再回退 exact；量化空间走 int8/binary 图遍历 + 精确 rescore | `src/storage/space_ann.rs`；`src/storage/space_quant.rs`；`tests/named_quantized_ann_test.rs`（4 测试） | 图内过滤（D10）未做；typed build/heal 零分配与压实图迁移见 R-G |
| 6 | Sparse 查询规划 | `prefer_posting_scan` 改为 Σdf + 过滤基数上界（阈值 5000）二选一；Dot + 非负权重下**单/多 term** 均走 k 路归并与全局上界剪枝 | `src/kind_store/score.rs`（`sparse_candidate_scores_pruned`）；回归 `pruned_multiterm_dot_matches_exact` | Cosine（simvec 独有）/ 负权重回退全量累加 + `truncate_topk`，无剪枝 |
| 7 | Multi 查询 | Cosine 的 query 子向量范数每查询算一次（`MultiQueryScorer`），内层退化为 dot | `src/kind_store/score.rs:436-463`；`src/named_store/score.rs:32-43` | 仍全表 MaxSim，无 offsets 定位/预取/量化/点级图 |
| 8 | 多目标融合 | F-1/F-2 已修：DBSF 贡献 = `weight * normalized_score`；每路子查询 `offset=None`，融合后只 skip 一次；每路预算 `max(4*limit, limit+offset)` | `src/types/query.rs:113-126`；`src/named_store/read.rs:531-549`；回归 `src/named_store_tests.rs:880,903` | 无 Qdrant `prefetch` 式显式深度表达（架构差异，可接受） |
| 9 | 字段索引 | named/kind 可创建/删除/列出 payload 索引，`plan_filter` 位图 + 基数上界接入候选收敛 | `src/engine/data.rs:326-358`；`tests/named_kind_field_index_test.rs`（5 测试） | 基数只做精确上界（D3 决策不做 Qdrant 式 min/exp/max 近似 + `explain`） |
| 10 | 更新/删除/压实 | named/kind 已接入后台压实（墓碑槽 ≥20% 且 ≥1000 触发，复用 `compact:{name}` 去重与 staging→publish→poison→switch→WAL-truncate） | `src/named_store/read.rs:70-77`；`src/engine/maintenance.rs:254-271,410-417`；`tests/background_compaction_test.rs`（3 测试） | 压实全程持 `gate` + `inner` 锁（`src/named_store/lifecycle.rs:593-595`），读会被阻塞（D15 后置）；段级压实仍被 `PayloadStore::put_at` 原地写阻塞（`AGENTS.md:34`） |
| 11 | 运维状态 | `MaintenanceStatus.by_space` 按空间给出 `persisted_lsn`/`postings_source`/`ann_trained`/`ann_needs_rebuild`/`ann_dirty`/`quantization`/`garbage_ratio`/`blob_garbage_bytes`/`blob_garbage_ratio`/`live_count`，新增字段全部 `serde(default)` | `src/types/info.rs`；`src/engine/maintenance.rs`；`tests/maintenance_status_test.rs`（7 测试） | per-space ACK 水位按 D17 不做 |

**结构性变化（相对 §1 基线，影响后续设计的所有改动）**：

1. `VectorAccess: Sync` 抽象（`src/index/vector_access.rs`）把 HNSW 内核与向量来源解耦：dense 走 `MmapVectorAccess` 零拷贝，named 走 `NamedVectorAccess` 从权威列读；图不再持有向量副本。
2. named 写路径在写锁内做增量 `insert_point`/`delete_point`，新点/删除在**两次 checkpoint 之间**即可被 ANN 命中；checkpoint 用**槽位集哈希**（顺序无关、插入/删除 O(1) 前进）判断图是否已经覆盖当前行集，覆盖则只把图与 `rows.bin` sidecar 落盘，不再重建；行集变化或 WAL 回放后由 `mark_needs_rebuild` 明确置脏。
3. postings v2 与 `spaces.json` v2 都带格式版本与 CRC，无 legacy 读分支（坏版本直接丢弃/`CorruptData`）。
4. typed dtype 的 ANN 打分走 `distance_to` + thread-local scratch，不再每候选 `collect()` 分配（`src/named_store/vector_access.rs:23-30,153`）。

**剩余差距总览**（细节与排期见 `docs/plan/named-multi-sparse-remediation.md` §"剩余任务"）：

1. 图内过滤（D10）：现为上层扩宽 ef/k（≤3 轮）+ exact 回退；typed build/heal 零分配与压实图迁移见 R-G；
2. posting 字典常驻 / `cursor` 物化排序 / Cosine 与负权重无剪枝（P-3、P-4 残余，均未排期）；patch 仍重倒排全部稀疏空间（P-6）；
3. Multi 点级 ANN（D12 不做）、Multi 量化（D13 后置）；
4. 压实读不中断（D15，R-H）；
5. named/kind 仍拒绝 `SearchMode::Range`（`src/types/query.rs`），Qdrant 支持 radius 搜索（C-7，R-F）；
6. per-space ACK 水位按 D17 不做。
