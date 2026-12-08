# WAL 单文件化实施计划（2026-12-09）

## 1. 实测结论（devs 目标机，临时 probe，已删）

- `append_batch`（100 txn×6KB）：WAL-only p50 33ms；E2E p50 38ms，其中
  `wal_flush` p50 33.6ms、`apply_records` p50 2.1ms、排队 0.07ms。
  固定成本在 WAL，不在 apply/队列——改造打点正确。
- 屏障拆分（600KB 脏页）：msync 32.28ms / fdatasync 32.23ms / 双重 32.38ms。
  单批耗时 = **一次设备刷盘**，第二重屏障免费。结论：同等耐久下
  单文件省不掉这次刷盘，**p50 不动**；此前"p50 减半"预期作废。
- 可省的是稀有路径：spare 重建（64MB 预分配+sync，与前台 flush 争用
  同一设备）、rollover 的多次 sync/dir-sync、截断的 N 次 unlink、
  open 的多段 walk。对应 p95/尾部与复杂度，不对应 p50。

## 2. 布局

- `wal/log.bin` 单文件：64B header（magic `SVWL`/version/seed/
  valid_start/header-crc）+ 记录。记录帧格式与全文件 CRC 链沿用现状，
  `record.rs` 零改。
- `wal/acked-lsn` 不动（协议、生成绑定、快照行为都不动）。
- `wal_segment_bytes` 配置与 `DEFAULT_SEGMENT_BYTES` 保留，语义更新为
  初始容量兼增长步长；不新增配置项。
- 截断 = header 内 valid_start 前移（写 + sync）+ 条件 copy-compact
  回收（垃圾过半且文件超初始容量时；tmp + 全量 sync + 原子 rename，
  open 清理 `log.compact-*` 残留）。无 punch-hole，无平台 cfg，
  全平台同一行为。
- header CRC 坏：全零按空日志容忍（create 与 header 写之间的唯一真窗口）；
  非全零一律 `CorruptData`（比现状更严：现状非空坏 magic 按空尾容忍，
  存在静默丢数窗口）。

## 3. 不变量（全部保留）

- 回放幂等（upsert 覆盖、delete 空操作、Compact 只推水位）。
- 单文件单 frontier：valid_end 之内错 = `CorruptData`（bitrot），
  frontier 处错 = 静默止（torn）。gap/overlap 概念随段删除而消失。
- floor/after、高水位、ACK 先行、生成绑定。
- fault 点 `wal_after_append` / `wal_before_truncate` /
  `wal_after_ack_before_blob_gc` 位置与语义不动；crash 矩阵全绿为准。
- `generation.bin` 仍是唯一提交点。

## 4. API 与调用面变更

- 删除：`segment_names()`、rollover/spare/sealed 表、 estimator、
  `segment.rs`。
- 改名/改形：`tail_valid_len()` → `valid_range()`（起止偏移）；
  `active_segment_path()` → `wal_file_path()`（log.bin）；
  `WalCopy{tail}` → `WalCopy{valid_end}`；快照内 log.bin 按 generation
  绑定、限拷 valid 前缀；删除快照的段名版本分支与 `.spare` 跳过。
- 旧段式快照：WAL 段文件不再被识别为 WAL，verify 按 generation 绑定
  失败（fail-closed）。按"无需向后兼容"接受，AGENTS 注明。

## 5. 测试清单

- `wal/tests.rs`：删段相关 6 个；torn/空尾/roundtrip 系列改到 log.bin；
  新增 compact 残留清理、header CRC 坏、truncate 前移 valid_start、
  小容量增长。
- `storage_test` rollover 用例 → 增长+截断语义；snapshot 用例去 `.spare`、
  验 log.bin 前缀；recovery checkpoint-marker 用例改 valid_range 形式；
  中段损坏用例改 valid 内 damage 报 `CorruptData`。
- 全量测试 + fault 矩阵 + crash 测试 + insert_profile A/B（预期 p50 持平、
  p95 改善；若 p95 未动如实报告）。

## 6. 文件分工

- `wal/file.rs`（新建，替代 `segment.rs`）：open/create/header/grow/compact。
- `wal.rs`：单文件状态机（句柄 + valid 区间 + 链 CRC + `last_lsn: Option`）。
- `wal/append.rs`：encode-first（删 estimator），增长替代 rollover。
- `wal/replay.rs`：单文件 walk，valid_end 区分 torn/bitrot。
- `wal/truncate.rs`：ack 不动 + valid_start 前移 + 条件 compact。
- `wal/ack.rs`、`record.rs`：不动。`snapshot.rs`、`storage.rs` 构造点适配。

## 7. 验证结果（2026-12-09，devs 同机 A/B）

- 全量测试 682 通过 / 0 失败，零告警；fault 矩阵 6/6（含
  `wal_before_truncate` / `wal_after_ack_before_blob_gc`）。
- insert_profile（flat 全量 50k，batch 100/1000/5000）：
  vec/s 650→661 / 2114→2220 / 2983→3113（+2~5%）；
  单批 FFI p50 76.1→79.6 / 311.6→286.6 / 889.1→864.2；
  p95 276.5→274.5 / 799.7→792.8 / 3277.4→2739.9（-16% 大 batch）；
  mean 143.3→140.2 / 411.4→386.5 / 1371.7→1226.1（-11% 大 batch）。
- 结论与计划一致：p50 未减半（单批 = 一次设备刷盘，两设计同付一次，
  实测 msync/fdatasync/双重同速 ~32ms/600KB）；改进在吞吐与尾部，
  来源是删除 spare 重建争用、unlink 风暴与锁内截断（首版锁内解码 walk
  曾使 batch100 退化到 413 vec/s，移出锁后回到 661）。无回归。
