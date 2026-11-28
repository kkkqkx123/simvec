# 命名向量 / 多向量 / 稀疏向量：simvec 与 Qdrant 对比分析

本文对比 simvec 原生存储与 Qdrant 在**命名向量（named vectors）、多向量（multivector / late interaction）、稀疏向量（sparse vectors）**三类空间上的存储布局与查询执行逻辑，并给出可执行的差距定性。完整问题清单见 `docs/analysis/named-multi-sparse-issue-list.md`，分阶段修改方案见 `docs/plan/named-multi-sparse-remediation.md`。

> **实施进展（本文保留改动前基线，不回填历史结论）：** 阶段 0–2 已实现，其中“空间配置粒度”“物理布局”“Multi 存储”“部分 F/P/C-2 能力差距”已按方案落地——`index`/`quantization` 下沉到每空间、named 改为列式 `points.bin`、Multi kind 集合接入 `MultiArena`、DBSF 与 fused offset 修复。named collection 内的 Multi 空间也已接入 `MultiArena`（本次后续增强，含稳定的 per-space arena slot 与容量复用）。仍为基线的有：Dense named ANN 每次 checkpoint 全量重建、Sparse 查询规划器与 postings v2、过滤字段索引与后台压实、Multi ANN/量化（阶段 3–5）。逐项状态见 `docs/plan/named-multi-sparse-remediation.md` 的“实施状态”。

> 基线：simvec `57fc0cf`，Qdrant `23065a0`（v1.20.2，depth=1）。执行前已按仓库 `AGENTS.md` 的项目规范确认命令边界、存储布局、WAL/生成代提交契约和 score 契约；本文结论以代码为准，不采信过期文档描述。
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

- simvec：点向量仍在 blob 行里；倒排在 `postings/<bucket>.bin`，记录 `[u32 term][u32 count][(u32 slot,f32 w)*]`，term 字典 `HashMap<u32, Vec<Chain>>` + `doc_freq: HashMap<u32,u32>` + `pending` 全在内存（`src/storage/postings.rs:10-20,137-163`）。一个 term 积累 8 条 chain 后整桶重写（`MAX_CHAINS`，`src/storage/postings.rs:65-67`）。删除的点保留 posting，查询期由 live slot 过滤（`src/storage/postings.rs:41-45`）。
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

- simvec 的快照按生成代整体复制，named/kind 的 posting manifest 必须与 snapshot 的 lsn 一致，否则字典丢弃重建（`AGENTS.md:26-31`，`src/storage/postings.rs:32-39`）；压实重写整个 generation（`src/named_store/lifecycle.rs:513-582`），且只能手动触发。
- Qdrant 的 segment 是独立自治单元，optimizer 按段做增量压实，快照按 manifest 文件版本增量复制，shard 层有 `applied_seq.json` 记录 WAL 进度（`lib/collection/src/update_workers/applied_seq.rs:13-16,79`）。
- simvec 的 `maintenance_status` 对 named/kind 直接返回“单段、健康、persisted_lsn=0”（`src/engine/maintenance.rs:78-95`），运维侧看不到 postings/ANN 的持久水位与落后量；这与 Qdrant 按空间版本追踪形成明显差距。

## 7. 文档与代码不一致

1. `README.md` 的 “Vector space model” 仍写“命名 dense 空间只用 exact scan，ANN 和量化只覆盖单空间”，但代码已有 `SpaceAnn`（`src/storage/space_ann.rs`）。`AGENTS.md:35` 的描述是准确的：named dense 每空间一个 HNSW、无 IVF/量化。
2. `docs/issue/storage-comparison-with-qdrant.md:7` 自带过期提示，且引用了不存在的 `docs/plan/storage-remediation-tasks.md`；本次新增文档应作为该类问题的执行输入，并在旧文档补一条交叉引用（不在本次改动内，列入 D-3）。
3. `src/types/config/vectors.rs:5-9` 明确 sparse 无词表界，`CollectionConfig::with_sparse` 以 `SPARSE_DIM_BOUND = u32::MAX+1` 作为有限校验上界（`src/types/config.rs:85-98`），两者语义一致，但 `check_view` 用 `meta.vector_size` 做上界检查（`src/named_store/lifecycle.rs:1050-1063`），读代码时容易误认为 sparse 有真实词表限制。

## 8. 差距定性

**可保留的差异**：本地库不需要 shard/副本/raft/WAL delta；单一 generation 提交点与单写者 `flock` 比多 segment 版本协商更容易验证；发布后 poison 后重开是保守但安全的正确性选择；simvec 独有的 sparse Cosine 与低依赖、单进程部署形态不属于缺陷。

**必须改进的能力差距**：

1. 空间配置粒度：index/quantization/存储类型必须下沉到每空间，否则混合集合无法获得 ANN；
2. 存储按空间列式化，至少先让 patch 与读取只触碰目标空间；
3. Multi 的 offsets + 原地更新与后台压实；
4. Sparse 的紧凑倒排、datatype/IDF/on_disk 与基于基数的规划、top-k 剪枝；
5. 过滤索引与基数估计进入 named/kind 路径；
6. ANN 增量维护、过滤内图搜索与用户可调 `ef_search`；
7. 两处融合 bug 与可观测性缺失。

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
