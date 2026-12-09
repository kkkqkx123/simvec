# vec-bench — simvec 端到端性能测试

与 `benches/`（criterion，Rust 微基准）分开的**端到端基准**：真实数据集
（parquet + ground truth）上对比 simvec、Qdrant（本地模式）与 pgvector 的
插入吞吐、查询延迟与召回率。数据集下载逻辑提炼自 `ref/VectorDBBench`
（仅保留 Aliyun OSS 国内镜像与幂等校验，不引入该框架）。

## 目录

```
vec_bench/
├── datasets.py          # 数据集注册表 + OSS 镜像下载（国内源）
├── runner.py            # insert -> optimize -> search 评测循环
├── metrics.py           # recall@k 与延迟分位数
├── backends/
│   ├── simvec_backend.py    # 本项目，经 bindings/python FFI 驱动 cdylib
│   ├── qdrant_backend.py    # qdrant-client 本地模式
│   └── pgvector_backend.py  # psycopg + pgvector 扩展
└── __main__.py          # CLI: python -m vec_bench {download,run}
```

## 准备

```bash
# 1. simvec 动态库 + Python 绑定（simvec 后端必需）
cargo build --features c_api
export SIMVEC_LIB=$PWD/target/debug/libsimvec.so   # 或加入 fallback 路径
pip install -e bindings/python                     # 或将 bindings/python 加入 PYTHONPATH

# 2. 基准依赖
pip install -r vec-bench/requirements.txt
```

## 使用

```bash
cd vec-bench

# 只下载数据集（国内镜像 assets.zilliz.com.cn，匿名访问，按文件大小幂等续传）
python -m vec_bench download --dataset cohere_small_100k

# 跑单个后端；结果 JSON 落在 results/
python -m vec_bench run --backend simvec --dataset cohere_small_100k -k 100
python -m vec_bench run --backend qdrant  --dataset cohere_small_100k -k 100
python -m vec_bench run --backend pgvector --dataset cohere_small_100k -k 100 \
    --dsn postgresql://user:pass@localhost/bench

# 先截取查询数与训练子集做冒烟（子集 recall 不与全量比较）
python -m vec_bench run --backend simvec --dataset cohere_small_100k \
    --max-train 2000 --max-queries 10

# 指定索引与查询参数（画 recall-latency 曲线时逐档跑）
python -m vec_bench run --backend simvec --dataset cohere_small_100k \
    --index-params '{"type": "hnsw", "m": 32, "ef_construct": 200}' \
    --search-params '{"ef_search": 64}'
python -m vec_bench run --backend qdrant --dataset cohere_small_100k \
    --index-params '{"m": 32, "ef_construct": 200}' \
    --search-params '{"hnsw_ef": 64}'
python -m vec_bench run --backend pgvector --dataset cohere_small_100k \
    --dsn postgresql://user:pass@localhost/bench \
    --index-params '{"type": "hnsw", "m": 32, "ef_construction": 200}' \
    --search-params '{"ef_search": 64}'

# 锚点曲线快捷档：一次插入、五档背靠背（32/48/64/96/128），与上面逐档跑等价
python -m vec_bench run --backend simvec --dataset cohere_small_100k --sweep-preset anchor

# flat-vs-flat 扫描底座对照（qdrant 精确扫描 vs simvec flat，召回恒为 1.0）
python -m vec_bench run --backend simvec --dataset cohere_small_100k \
    --index-params '{"type": "flat"}'
python -m vec_bench run --backend qdrant --dataset cohere_small_100k \
    --qdrant-url http://127.0.0.1:16333 --search-params '{"exact": true}'

# qdrant 服务端模式（本地嵌入为默认；服务端需先起服务，集合按运行复用/清理）
python -m vec_bench run --backend qdrant --dataset cohere_small_100k \
    --qdrant-url http://127.0.0.1:16333
```

## 索引与查询参数

`--index-params` 与 `--search-params` 接受 JSON 对象，各后端取自己需要的键，
未知后端键由引擎侧报错。结果 JSON 原样记录 `index_params` / `search_params`
（及 qdrant 的 `mode`），同一曲线上的点靠它还原参数组合。

| 后端 | `--index-params` 键 | `--search-params` 键 |
|---|---|---|
| simvec | `type`: `hnsw`（默认）/ `flat` / `ivf`；`hnsw` 下 `m` / `ef_construct` / `ef_search` 等（以 `src/types/config/index.rs` 的 `Default` 为底覆盖）；`ivf` 下 `lists` / `default_nprobe` 等；`quantization` 直透为 `quantization_config`，如 `{"quant_type": {"Scalar": {"quantile": 0.99}}}` | `k` / `with_payload` / `with_vector`（回包开关）；`channel`: `packed`（默认，二进制通道）/ `json`（一组 JSON 对照档）；`ef_search`（走带 `search_mode.KNN` 的通用查询）、`nprobe`（ivf；两者固定走通用查询通道） |
| qdrant | `m` / `ef_construct` / `on_disk` | `hnsw_ef`（默认 256；本地嵌入模式为精确搜索，查询参数仅服务端生效） |
| pgvector | `type`: `hnsw`（默认）/ `ivfflat`；`hnsw` 下 `m` / `ef_construction`；`ivfflat` 下 `lists` / `probes`（`probes` 经会话参数生效）；构建加速 `maintenance_work_mem`（如 `"1GB"`）/ `max_parallel_maintenance_workers`（建索引前会话 SET） | `ef_search`（默认 256，经 `SET hnsw.ef_search` 生效） |

不传参数时行为与旧版一致（simvec 默认 HNSW，qdrant 默认配置 + `hnsw_ef=256`，
pgvector 无参 HNSW + `ef_search=256`）。

## 评测口径

结果 JSON 除旧字段外新增：`index_params` / `search_params`（本次运行的参数组合）、
`mode`（qdrant：`local` / `server`）、`search_seconds` 与 `search_qps`。

- **插入**：固定 batch（默认 1000）逐批写入，报告总吞吐 vec/s。
  Qdrant 期间关闭索引（`indexing_threshold=0`），插完重建——与
  VectorDBBench 的 qdrant_local 客户端一致。
- **optimize**：阻塞到索引可查（simvec `build_index`；Qdrant 轮询
  collection GREEN；pgvector `CREATE INDEX ... USING hnsw`）。
- **查询**：test.parquet 全量（可用 `--max-queries` 截断），先 50 条预热
  不计时，之后逐条计时报 p50/p95/p99。
- **召回率**：结果 id 与 ground truth（neighbors.parquet）前 k 名的
  交集占比。所有引擎统一使用各自原生 cosine/l2 语义（simvec 在线归一化，
  无需预归一化数据）。

## 数据集

| 名称 | 维度 | 距离 | 规模 | 分片 |
|---|---|---|---|---|
| cohere_small_100k | 768 | cosine | 10 万 | 1 |
| cohere_medium_1m | 768 | cosine | 100 万 | 1 |
| cohere_large_10m | 768 | cosine | 1000 万 | 10 |
| gist_small_100k | 960 | l2 | 10 万 | 1 |
| gist_medium_1m | 960 | l2 | 100 万 | 1 |
| openai_small_50k | 1536 | cosine | 5 万 | 1 |
| synth_clusters_5k | 1536 | cosine | 5 千（500 簇×10，本地生成） | 1 |

镜像上有 `sift_*` / `glove_*` 的 train/test 文件，但均无 `neighbors.parquet`，
无法计算召回，故未注册；等有真值来源再加。`synth_clusters_5k` 不经过镜像：
本地确定性生成（簇中心查询，GT 为本簇成员，brute-force 验 1.0），跑引擎开销
A/B、重复性、通道校准专用；不区分 ef 曲线、不回答规模效应（那是 50k 的事）。

缓存根目录默认 `/tmp/vec-bench/dataset`（`--data-root` 可改），目录名与
VectorDBBench 一致（如 `cohere_small_100k`），两边可共用同一份缓存。
devs 服务器上数据集同步与离线 Python 环境见
`docs/dev/devs-sync-and-remote-build.md`。

## 结果对比建议

锚点档为 ef64（`DEFAULT_ANCHOR_EF`），高召回档为 ef128：50k×1536 参考集上
simvec ef32 即饱和（召回四档全同），ef64→ef128 纯多付延迟零召回收益。
此后每轮基准必带 ef 曲线（`--sweep-preset anchor`，32/48/64/96/128 一次插入
背靠背）与召回对齐声明，不以单点 p50 排名为结论；flat-vs-flat（qdrant
`{"exact": true}` 对 simvec `{"type": "flat"}`）纳入常态对照，扫描底座
回归以此为准。

同一数据集、同一 k 下，对每个后端跑 2–3 档索引参数（如 ef_search 64/128/256）
画 recall-latency 曲线；结果 JSON 中记录了全部参数，可直接并排比较。
HNSW 曲线固定数据集与 k，建图参数取三档 × `--sweep-search-params` 扫 `ef_search`，
并排比较要求召回对齐后再看延迟，不以单点 p50 排名为结论。

## 重复性门、通道与曲线口径（12-05 后续计划）

结论先过标尺，再谈优化（`docs/plan/retest-verdict-followup-plan.md` §0）：

- 同一配置背靠背连跑三次取中位数：`--repeat 3`（默认 1，不改变单次行为）。
  汇总文件 `*-repeat3.json` 内含跟踪项中位数、相对极差 `(max-min)/median`、
  `worst_spread` 与 `verdict`；`insert_vec_per_s` / `p50_ms` / `p95_ms` /
  `recall_mean` 任一项极差超过 `--spread-threshold`（默认 0.15）即判
  `unusable-spread`，命令以 exit 2 退出，先查同机负载再重跑，不合入任何优化。
- 同一结论必须同机同日背靠背 A/B：对照与候选交替执行，不跨日期、不跨机器比较；
  结果固定记录 `host` / `started_at_utc` / `date_utc`，混机或混日的汇总直接判
  `unusable-mixed`。
- 冒烟只看完成性：`--max-train` / `--max-queries` 截断的运行记 `smoke: true`，
  汇总判 `smoke-only`，不进结论；全量结论只用无截断的档。
- 目录体积固定记录：`dir_bytes`（服务端后端记 `null`，比较时单独注明）；
  构建耗时（`optimize_seconds`）、召回均值（`recall.mean`）、目录体积三列
  缺一视为口径不全。

回包默认走打包通道（后续计划 §3）：simvec 评测后端无回包与回向量档默认走
`search_vector_packed` 二进制通道（结果记 `"channel": "packed"`）；载荷回显档
走 JSON（`"channel": "json-vector"`），`ef_search` / `nprobe` 调参档走通用查询
（`"channel": "json-generic"`）；`{"channel": "json"}` 只保留一组 JSON 对照档。
调用方默认只取标识与分数，向量另行批量取或走打包通道；绑定默认行为不变，
只改文档推荐顺序（见 `Engine.search_vector` 文档）。

写入分解探针（后续计划 §1）：`insert_profile.py` 在公开绑定层面分段计时
（Python 标识编码 / JSON 编码 / 向量编码 / FFI 整块，另单计时 `drain_pending`
与 `optimize`），引擎内提交队列等待、WAL 落盘、应用回放三分需 Rust 侧临时计时
（不动存储语义，本轮不做）。批量形态走连续缓冲（`upsert_batch_raw`，评测后端
默认），逐行字典形态只作兼容保留：

```bash
cd vec-bench
python insert_profile.py --dataset openai_small_50k \
  --data-root /tmp/vec-bench/dataset --insert-batches 100,1000,5000
```

批量大小敏感性（写路径轻量复测，不动引擎）：flat 档跑 100/1000/5000 三档背靠背，
量化每批固定成本；HNSW 形态不进该复测（建图噪声淹没批次效应）。每次运行自带
四重防护：throwaway 预热插入（首档免冷启动）、工作目录文件系统设备地板校准
（`device_floor_ms`，单批 FFI 不可能快过它，慢盘读成慢盘不读成慢代码）、
`--bulk-load/--no-bulk-load` 显式开关（与 sweep 的 bulk 档对齐，记入报告）、
`--preload/--no-preload`（默认预载全部批次再计时，测量窗内不再有 parquet
解码与文件读跟引擎线程抢 CPU；关掉则回到旧流式形状）。

默认值保持串行（`max_indexing_threads` 缺省），并行档只作可调档位，不承诺加速比。
