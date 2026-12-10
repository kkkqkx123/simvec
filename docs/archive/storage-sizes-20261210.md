# 存储占用实测（改后）

改动见 `docs/plan/storage-apparent-size.md`：WAL 初始与增长步长 64MiB→4MiB，
载荷默认页 32MiB→4MiB，向量分段与 blob 逻辑段不动。
本页只记录改后实测与复现方法，不做设计论证。

## 方法

* 探针：`examples/storage_size_probe.rs`，直调 `CollectionStore::create/apply_ops/checkpoint`。
* 每行打印两列：`apparent`（`metadata.len`，即 `ls -l` 所见）与 `real`（`blocks*512`，
  即 `du/stat` 实占）。稀疏文件的两列之差即为空洞。
* 执行机：devs（与日常基准同一台，稀疏文件系统）。
  远端一次完成正确性加尺寸复核，共用 release 产物：

```bash
cargo test -p simvec --release > ../verify-test.log 2>&1
cargo run --release --example storage_size_probe > ../size-probe2.log 2>&1
```

* 日志：`/data/kkkqkx/simvec/verify-test.log`（`TEST_EXIT=0`）、
  `/data/kkkqkx/simvec/size-probe2.log`（`PROBE_EXIT=0`）。
  改前对照为同目录 `size-probe.log`（WAL 预分配 64MiB 时代）。
* 探针矩阵：`dim=128空集合`、`dim=128/n=1000`、`dim=768空`、
  `dim=768/n=1000`、`dim=1536空`、`dim=1536/n=200`，写入后均做 checkpoint。

## 总量对照

单位字节。`apparent` 为各文件 `len` 之和，`real` 为块折算之和。

* dim=128 空集合：改前 apparent 71370004 / 改后 8455443 / 改后 real 40960
* dim=128 n=1000 写入加检查点：改前 71456531 / 改后 8541970 / 改后 real 1110016
  （理论向量净荷 512000，实占含 WAL 约 524288 与 keys、tracker 等小文件）
* dim=768 空集合：改前 83929703 / 改后 21015142 / 改后 real 40960
* dim=768 n=1000：改前 84016230 / 改后 21101669 / 改后 real 6234112
  （理论净荷 3072000；向量实占 3072000，WAL 实占约 3084288）
* dim=1536 空集合：改前 83904442 / 改后 20989881 / 改后 real 40960
* dim=1536 n=200：改前 83974045 / 改后 21059484 / 改后 real 2514944
  （理论净荷 1228800；向量实占 1228800，WAL 实占约 1232896）

改后空集合 apparent 下降约 60MiB（正是 WAL 64MiB→4MiB 的差值），
各档 real 不变且与理论净荷线性一致。

## 改后文件明细（apparent real 两列）

* dim=128 空集合：`vectors.bin 4194304 0`，`keys.bin 65568 4096`，
  `tombstones.bin 1044 4096`，`wal/log.bin 4194304 4096`，
  其余 `meta.bin/generation.bin/segments.json/bitmask/config.json/tracker.bin`
  均为百字节 apparent、4KB 实占（文件系统最小块），`TOTAL 8455443 40960`。
* dim=128 n=1000：新增 `id_tracker.bin 8776 12288`，
  `keys.bin 131105 12288`，`tracker.bin 12028 12288`，
  `vectors.bin 4194304 512000`，`wal/log.bin 4194304 524288`，
  `TOTAL 8541970 1110016`。
* dim=768 空集合：`vectors.bin 16776192 0`，`keys.bin 43720 4096`，
  `wal/log.bin 4194304 4096`，`TOTAL 21015142 40960`。
* dim=768 n=1000：`vectors.bin 16776192 3072000`，`keys.bin 109257 16384`，
  `id_tracker.bin 8776 12288`，`wal/log.bin 4194304 3084288`，
  `TOTAL 21101669 6234112`。
* dim=1536 空集合：`vectors.bin 16773120 0`，`keys.bin 21872 4096`，
  `wal/log.bin 4194304 4096`，`TOTAL 20989881 40960`。
* dim=1536 n=200：`vectors.bin 16773120 1228800`，`keys.bin 87409 8192`，
  `id_tracker.bin 1576 4096`，`wal/log.bin 4194304 1232896`，
  `TOTAL 21059484 2514944`。

## 载荷页说明

探针写入均无载荷，因此各档 `payloads_store/pages/` 为空目录
（apparent 4KB 目录项，real 4KB），无 `page_*.bin`。
有载荷时首页面按新默认值 `set_len 4MiB`（改前 32MiB），
同样稀疏，实占按写入块分配。存量目录沿用自带 `config.json` 几何打开，
不受默认值变更影响。

## 结论

* 实占始终线性：向量实占等于 `dim*4*n`，WAL 实占约等于记录编码后大小，
  小文件均为 4~12KB。
* apparent 下降来自 WAL 首文件 60MiB 的收缩；向量首段 apparent
  （4~16MiB）保留，为段式 mmap 与 HNSW 分组形状成本，实占为零或线性。
* `cargo test -p simvec --release` 全绿，默认值变更未破坏恢复与检查点语义。
