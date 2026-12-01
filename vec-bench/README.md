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
    --search-params '{"ef_search": 128}'
python -m vec_bench run --backend qdrant --dataset cohere_small_100k \
    --index-params '{"m": 32, "ef_construct": 200}' \
    --search-params '{"hnsw_ef": 128}'
python -m vec_bench run --backend pgvector --dataset cohere_small_100k \
    --dsn postgresql://user:pass@localhost/bench \
    --index-params '{"type": "hnsw", "m": 32, "ef_construction": 200}' \
    --search-params '{"ef_search": 128}'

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
| simvec | `type`: `hnsw`（默认）/ `flat` / `ivf`；`hnsw` 下 `m` / `ef_construct` / `ef_search` 等（以 `src/types/config/index.rs` 的 `Default` 为底覆盖）；`ivf` 下 `lists` / `default_nprobe` 等；`quantization` 直透为 `quantization_config`，如 `{"quant_type": {"Scalar": {"quantile": 0.99}}}` | `ef_search`（走带 `search_mode.KNN` 的通用查询）、`nprobe`（ivf） |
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

镜像上有 `sift_*` / `glove_*` 的 train/test 文件，但均无 `neighbors.parquet`，
无法计算召回，故未注册；等有真值来源再加。

缓存根目录默认 `/tmp/vec-bench/dataset`（`--data-root` 可改），目录名与
VectorDBBench 一致（如 `cohere_small_100k`），两边可共用同一份缓存。
devs 服务器上数据集同步与离线 Python 环境见
`docs/dev/devs-sync-and-remote-build.md`。

## 结果对比建议

同一数据集、同一 k 下，对每个后端跑 2–3 档索引参数（如 ef_search 128/256/512）
画 recall-latency 曲线；结果 JSON 中记录了全部参数，可直接并排比较。
