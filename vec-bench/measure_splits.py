#!/usr/bin/env python3
"""Temporary split probes for the remaining confirmations (A/B/C).

Reads only public bindings plus the additive `collection_metrics` histograms:

- `write` mode: per-batch sampling during a full insert. Splits every batch
  into Python encode vs FFI total, and splits the FFI total via metrics
  diffs into queueing / WAL-flush / record-apply / other-apply means, with
  the per-batch apply-means forming the cost-growth curve (C) and the
  build/checkpoint counters showing maintenance overlap. Run once flat
  (no graph noise) and once HNSW non-bulk (the abort shape).
- `query` mode: N timed queries on a flat collection, then the
  search_exact_scan/merge/finish histograms split S2 (B), with a
  with_vector gear showing finish scaling.

Usage (on devs)::

    export SIMVEC_LIB=/data/kkkqkx/simvec/repo/target/release/libsimvec.so
    cd /data/kkkqkx/simvec/repo/vec-bench
    /data/kkkqkx/simvec/.venv-vecbench/bin/python measure_splits.py write \\
        --dataset openai_small_50k --data-root /data/kkkqkx/simvec/vec-bench/data \\
        --work-root /tmp/vec-bench-split --out /tmp/split-write.json
    /data/kkkqkx/simvec/.venv-vecbench/bin/python measure_splits.py query \\
        --dataset openai_small_50k --data-root /data/kkkqkx/simvec/vec-bench/data \\
        --work-root /tmp/vec-bench-split --out /tmp/split-query.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from vec_bench.backends.simvec_backend import SimvecBackend  # noqa: E402
from vec_bench.datasets import DATASETS  # noqa: E402
from vec_bench.runner import _iter_train_vectors, ensure_downloaded  # noqa: E402


def _hist_mean(hist: dict) -> float:
    c = hist.get("count", 0)
    return (hist.get("total_nanos", 0) / c / 1e6) if c else 0.0


def _diff_mean(before: dict, after: dict) -> float:
    dc = after.get("count", 0) - before.get("count", 0)
    dt = after.get("total_nanos", 0) - before.get("total_nanos", 0)
    return (dt / dc / 1e6) if dc > 0 else 0.0


def _fresh_backend(work_root: pathlib.Path, name: str, dim: int,
                   metric: str, index: dict) -> SimvecBackend:
    backend = SimvecBackend(work_root / name, collection="bench",
                            index_params=index, search_params={})
    backend.setup(dim, metric, drop_old=True)
    return backend


def mode_write(args) -> int:
    ds_dir = ensure_downloaded(args.dataset, args.data_root)
    meta = DATASETS[args.dataset]
    dim, metric = meta["dim"], meta["metric"]
    report: dict = {"dataset": args.dataset, "metric": metric, "gears": {}}
    for gear in ("flat", "hnsw"):
        index = {"type": "flat"} if gear == "flat" else {"type": "hnsw"}
        backend = _fresh_backend(args.work_root, f"split-{gear}", dim, metric, index)
        engine, coll = backend._engine, backend._collection
        base = engine.collection_metrics(coll)
        per_batch: list[dict] = []
        inserted, t0 = 0, time.perf_counter()
        n = 0
        for ids, vecs in _iter_train_vectors(ds_dir, meta["file_count"], args.insert_batch, None):
            m0 = engine.collection_metrics(coll)
            t = time.perf_counter()
            id_strs = [str(int(i)) for i in ids]
            t_encode = time.perf_counter() - t
            t = time.perf_counter()
            backend.insert(ids, vecs)
            t_ffi = time.perf_counter() - t
            m1 = engine.collection_metrics(coll)
            per_batch.append({
                "rows": len(ids),
                "encode_ms": t_encode * 1000.0,
                "ffi_ms": t_ffi * 1000.0,
                "queue_ms": _diff_mean(m0["apply_queueing"], m1["apply_queueing"]),
                "flush_ms": _diff_mean(m0["wal_flush"], m1["wal_flush"]),
                "records_ms": _diff_mean(m0["apply_records"], m1["apply_records"]),
                "apply_txn_ms": _diff_mean(m0["apply_txn"], m1["apply_txn"]),
                "keys_ms": _diff_mean(m0.get("apply_upsert_keys", {}), m1.get("apply_upsert_keys", {})),
                "vector_ms": _diff_mean(m0.get("apply_upsert_vector", {}), m1.get("apply_upsert_vector", {})),
                "payload_ms": _diff_mean(m0.get("apply_upsert_payload", {}), m1.get("apply_upsert_payload", {})),
                "index_ms": _diff_mean(m0.get("apply_upsert_index", {}), m1.get("apply_upsert_index", {})),
            })
            inserted += len(ids)
            n += 1
        insert_s = time.perf_counter() - t0
        t = time.perf_counter()
        backend.optimize()
        optimize_s = time.perf_counter() - t
        final = engine.collection_metrics(coll)
        ffi = [b["ffi_ms"] for b in per_batch]
        rec = [b["records_ms"] for b in per_batch]
        report["gears"][gear] = {
            "inserted": inserted,
            "insert_seconds": insert_s,
            "insert_vec_per_s": inserted / insert_s if insert_s else 0.0,
            "optimize_seconds": optimize_s,
            "batch_p50": {
                "encode_ms": float(np.percentile([b["encode_ms"] for b in per_batch], 50)),
                "ffi_ms": float(np.percentile(ffi, 50)),
                "queue_ms": float(np.percentile([b["queue_ms"] for b in per_batch], 50)),
                "flush_ms": float(np.percentile([b["flush_ms"] for b in per_batch], 50)),
                "records_ms": float(np.percentile(rec, 50)),
                "apply_txn_ms": float(np.percentile([b["apply_txn_ms"] for b in per_batch], 50)),
                "keys_ms": float(np.percentile([b["keys_ms"] for b in per_batch], 50)),
                "vector_ms": float(np.percentile([b["vector_ms"] for b in per_batch], 50)),
                "payload_ms": float(np.percentile([b["payload_ms"] for b in per_batch], 50)),
                "index_ms": float(np.percentile([b["index_ms"] for b in per_batch], 50)),
            },
            "apply_records_growth": {
                "first5_ms": float(np.mean(rec[:5])) if rec else 0.0,
                "last5_ms": float(np.mean(rec[-5:])) if rec else 0.0,
                "max_ms": float(np.max(rec)) if rec else 0.0,
            },
            "per_batch_records_ms": [float(v) for v in rec],
            "per_batch_flush_ms": [float(b["flush_ms"]) for b in per_batch],
            "per_batch_ffi_ms": [float(v) for v in ffi],
            "per_batch_keys_ms": [float(b["keys_ms"]) for b in per_batch],
            "per_batch_vector_ms": [float(b["vector_ms"]) for b in per_batch],
            "per_batch_payload_ms": [float(b["payload_ms"]) for b in per_batch],
            "per_batch_index_ms": [float(b["index_ms"]) for b in per_batch],
            "maintenance_overlap": {
                k: final.get(k, 0) - base.get(k, 0)
                for k in ("hnsw_builds", "checkpoints", "compactions")
            },
            "hnsw_build_ms_total": (
                final.get("hnsw_build", {}).get("total_nanos", 0)
                - base.get("hnsw_build", {}).get("total_nanos", 0)
            ) / 1e6,
            "wal_flushes": final.get("wal_flushes", 0) - base.get("wal_flushes", 0),
        }
        g = report["gears"][gear]
        print(f"{gear:>5}: {g['insert_vec_per_s']:6.0f} vec/s "
              f"batch p50 enc {g['batch_p50']['encode_ms']:6.2f}ms "
              f"ffi {g['batch_p50']['ffi_ms']:8.1f}ms "
              f"(q {g['batch_p50']['queue_ms']:6.2f} "
              f"flush {g['batch_p50']['flush_ms']:6.2f} "
              f"rec {g['batch_p50']['records_ms']:8.1f} "
              f"txn {g['batch_p50']['apply_txn_ms']:8.1f}) "
              f"rec-growth {g['apply_records_growth']['first5_ms']:.1f}->"
              f"{g['apply_records_growth']['last5_ms']:.1f}ms "
              f"builds {g['maintenance_overlap']} "
              f"opt {optimize_s:.1f}s", flush=True)
        try:
            backend.close()
        except Exception:
            pass
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"report written to {args.out}", flush=True)
    return 0


def mode_query(args) -> int:
    from vec_bench.runner import read_queries

    ds_dir = ensure_downloaded(args.dataset, args.data_root)
    meta = DATASETS[args.dataset]
    dim, metric = meta["dim"], meta["metric"]
    backend = _fresh_backend(args.work_root, "split-q", dim, metric, {"type": "flat"})
    engine, coll = backend._engine, backend._collection
    for ids, vecs in _iter_train_vectors(ds_dir, meta["file_count"], 5000, None):
        backend.insert([str(int(i)) for i in ids], vecs)
    backend.optimize()
    queries = read_queries(ds_dir)[: args.max_queries]
    report: dict = {"dataset": args.dataset, "gears": {}}
    for gear in ({"k": 100}, {"k": 100, "with_vector": True}):
        backend.set_search_params(gear)
        for q in queries[: args.warmup]:
            backend.search(q, 100)
        m0 = engine.collection_metrics(coll)
        t0 = time.perf_counter()
        for q in queries:
            backend.search(q, 100)
        e2e_ms = (time.perf_counter() - t0) / len(queries) * 1000.0
        m1 = engine.collection_metrics(coll)
        name = "k100_vector" if gear.get("with_vector") else "k100_base"
        scan = _diff_mean(m0["search_exact_scan"], m1["search_exact_scan"])
        merge = _diff_mean(m0["search_exact_merge"], m1["search_exact_merge"])
        finish = _diff_mean(m0["search_exact_finish"], m1["search_exact_finish"])
        total = _diff_mean(m0["search"], m1["search"])
        report["gears"][name] = {
            "e2e_ms": e2e_ms,
            "scan_ms": scan, "merge_ms": merge, "finish_ms": finish,
            "search_total_ms": total,
        }
        print(f"{name:>12}: e2e {e2e_ms:6.2f}ms "
              f"(scan {scan:6.2f} merge {merge:5.2f} finish {finish:6.2f} "
              f"total {total:6.2f})", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"report written to {args.out}", flush=True)
    try:
        backend.close()
    except Exception:
        pass
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("write", "query"))
    ap.add_argument("--dataset", default="openai_small_50k")
    ap.add_argument("--data-root", type=pathlib.Path, required=True)
    ap.add_argument("--work-root", type=pathlib.Path, default=pathlib.Path("/tmp/vec-bench-split"))
    ap.add_argument("--insert-batch", type=int, default=1000)
    ap.add_argument("--max-queries", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)
    if args.mode == "write":
        return mode_write(args)
    return mode_query(args)


if __name__ == "__main__":
    raise SystemExit(main())
