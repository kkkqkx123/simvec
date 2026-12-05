#!/usr/bin/env python3
"""Insert-path segment profiler (temporary probe, public bindings only).

Splits one bulk insert into binding-visible segments without touching storage
semantics, mirroring the `SimvecBackend.insert` raw path:

- S_ids   Python id encode: ``[str(int(i)) for i in ids]``
- S_json  Python id JSON encode: ``json.dumps(...).encode()``
- S_vec   Python vector encode: ``ascontiguousarray(float32).ravel`` + pointer
- S_ffi   raw FFI call (commit-queue wait + WAL fsync + apply replay as one
  block; the engine-internal three-way split needs temporary Rust-side timers
  and is out of scope here by plan)
- S_drain ``drain_pending`` (pending visibility) and S_opt ``optimize``
  (``build_index`` + ``drain_pending``), timed separately

Each `--insert-batches` size gets a fresh flat collection back-to-back, so the
batch-size effect is comparable on the same machine and day. An optional small
``--dict-sample-batches`` sample times the JSON row-dict compat path
(``tolist`` + ``upsert_batch``) for the doc-guidance comparison only; the raw
continuous-buffer path stays the documented bulk default.

Usage (on devs)::

    export SIMVEC_LIB=/data/kkkqkx/simvec/repo/target/release/libsimvec.so
    cd /data/kkkqkx/simvec/repo/vec-bench
    /data/kkkqkx/simvec/.venv-vecbench/bin/python insert_profile.py \\
        --dataset openai_small_50k --data-root /data/kkkqkx/simvec/vec-bench/data \\
        --work-root /tmp/vec-bench-ins --insert-batches 1000,5000 \\
        --out /tmp/ins-profile.json
"""

from __future__ import annotations

import argparse
import ctypes
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from vec_bench.backends.simvec_backend import SimvecBackend  # noqa: E402
from vec_bench.datasets import DATASETS  # noqa: E402
from vec_bench.runner import _dir_bytes, _iter_train_vectors, ensure_downloaded  # noqa: E402


def _p50(xs: list[float]) -> float:
    return float(np.percentile(np.asarray(xs) * 1000.0, 50)) if xs else 0.0


def _summarize(xs: list[float]) -> dict:
    arr = np.asarray(xs) * 1000.0
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(arr.mean()),
        "n": len(xs),
    }


def _check(engine, code: int) -> None:
    if code != 0:
        raise RuntimeError(f"ffi call failed with code {code}: {getattr(engine, 'last_message', '')}")


def profile_raw_batches(backend: SimvecBackend, ds_dir, meta, batch_rows: int) -> dict:
    """Fresh flat collection, full insert, per-batch encode/FFI split."""
    import simvec._native as native

    dim, metric = meta["dim"], meta["metric"]
    workdir = backend._workdir / f"ins-{batch_rows}"
    probe = SimvecBackend(workdir, collection="bench",
                          index_params={"type": "flat"}, search_params={})
    probe.setup(dim, metric, drop_old=True)
    probe.set_bulk_loading(True)
    lib = native.lib()
    handle = probe._engine._handle
    coll = probe._collection.encode("utf-8")
    seg_ids: list[float] = []
    seg_json: list[float] = []
    seg_vec: list[float] = []
    seg_ffi: list[float] = []
    sizes: list[int] = []
    inserted = 0
    t0 = time.perf_counter()
    try:
        for ids, vecs in _iter_train_vectors(ds_dir, meta["file_count"], batch_rows, None):
            t = time.perf_counter()
            id_strs = [str(int(i)) for i in ids]
            s_ids = time.perf_counter() - t
            t = time.perf_counter()
            ids_json = json.dumps(id_strs).encode("utf-8")
            s_json = time.perf_counter() - t
            t = time.perf_counter()
            flat = np.ascontiguousarray(vecs, dtype=np.float32).ravel()
            data = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            size = int(flat.size)
            s_vec = time.perf_counter() - t
            t = time.perf_counter()
            code = lib.simvec_upsert_batch_raw(handle, coll, ids_json, data, size, int(vecs.shape[1]))
            s_ffi = time.perf_counter() - t
            _check(probe._engine, code)
            seg_ids.append(s_ids)
            seg_json.append(s_json)
            seg_vec.append(s_vec)
            seg_ffi.append(s_ffi)
            sizes.append(len(ids))
            inserted += len(ids)
    finally:
        probe.set_bulk_loading(False)
    insert_s = time.perf_counter() - t0
    t = time.perf_counter()
    probe._engine.drain_pending(probe._collection)
    drain_s = time.perf_counter() - t
    t = time.perf_counter()
    probe.optimize()
    optimize_s = time.perf_counter() - t
    dir_bytes = _dir_bytes(probe.data_dir())
    try:
        probe.close()
    except Exception:
        pass
    enc = [a + b + c for a, b, c in zip(seg_ids, seg_json, seg_vec)]
    return {
        "batch_rows": batch_rows,
        "inserted": inserted,
        "insert_seconds": insert_s,
        "insert_vec_per_s": inserted / insert_s if insert_s else 0.0,
        "drain_seconds": drain_s,
        "optimize_seconds": optimize_s,
        "dir_bytes": dir_bytes,
        "per_batch": {
            "encode_ids_s": _summarize(seg_ids),
            "encode_json_s": _summarize(seg_json),
            "encode_vec_s": _summarize(seg_vec),
            "encode_total_s": _summarize(enc),
            "ffi_s": _summarize(seg_ffi),
        },
        "median_batch_rows": float(np.median(sizes)) if sizes else 0.0,
    }


def sample_dict_path(backend: SimvecBackend, ds_dir, meta, batches: int, batch_rows: int) -> dict:
    """Small sample of the JSON row-dict compat path (comparison only)."""
    dim, metric = meta["dim"], meta["metric"]
    probe = SimvecBackend(backend._workdir / "ins-dict", collection="bench",
                          index_params={"type": "flat"}, search_params={})
    probe.setup(dim, metric, drop_old=True)
    enc: list[float] = []
    ffi: list[float] = []
    inserted = 0
    t0 = time.perf_counter()
    try:
        for ids, vecs in _iter_train_vectors(ds_dir, meta["file_count"], batch_rows, None):
            if inserted >= batches * batch_rows:
                break
            t = time.perf_counter()
            points = [
                {"id": str(int(i)), "vector": row.tolist()}
                for i, row in zip(ids, vecs)
            ]
            enc.append(time.perf_counter() - t)
            t = time.perf_counter()
            probe._engine.upsert_batch(probe._collection, points)
            ffi.append(time.perf_counter() - t)
            inserted += len(ids)
    finally:
        try:
            probe.close()
        except Exception:
            pass
    total_s = time.perf_counter() - t0
    return {
        "batches": len(enc),
        "batch_rows": batch_rows,
        "inserted": inserted,
        "seconds": total_s,
        "insert_vec_per_s": inserted / total_s if total_s else 0.0,
        "encode_s": _summarize(enc),
        "ffi_s": _summarize(ffi),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="openai_small_50k")
    ap.add_argument("--data-root", type=pathlib.Path, required=True)
    ap.add_argument("--work-root", type=pathlib.Path, default=pathlib.Path("/tmp/vec-bench-ins"))
    ap.add_argument("--insert-batches", default="1000,5000",
                    help="comma-separated batch sizes, run back-to-back (default %(default)s)")
    ap.add_argument("--dict-sample-batches", type=int, default=1,
                    help="compat-path sample batches at the first batch size (0 to skip)")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("insert-profile.json"))
    args = ap.parse_args(argv)

    ds_dir = ensure_downloaded(args.dataset, args.data_root)
    meta = DATASETS[args.dataset]
    batch_sizes = [int(s) for s in args.insert_batches.split(",") if s.strip()]
    backend = SimvecBackend.__new__(SimvecBackend)
    backend._workdir = args.work_root / f"probe-{args.dataset}"

    report: dict = {
        "dataset": args.dataset,
        "metric": meta["metric"],
        "batch_sizes": {},
    }
    for size in batch_sizes:
        gear = profile_raw_batches(backend, ds_dir, meta, size)
        report["batch_sizes"][str(size)] = gear
        p = gear["per_batch"]
        print(f"batch {size:>5}: {gear['insert_vec_per_s']:7.0f} vec/s "
              f"insert {gear['insert_seconds']:7.1f}s "
              f"enc {_p50([p['encode_total_s']['p50_ms'] / 1000.0]):7.2f}ms "
              f"(ids {p['encode_ids_s']['p50_ms']:6.2f} "
              f"json {p['encode_json_s']['p50_ms']:6.2f} "
              f"vec {p['encode_vec_s']['p50_ms']:6.2f}) "
              f"ffi {p['ffi_s']['p50_ms']:7.2f}ms "
              f"drain {gear['drain_seconds']:.1f}s opt {gear['optimize_seconds']:.1f}s",
              flush=True)
    if args.dict_sample_batches > 0:
        sample = sample_dict_path(backend, ds_dir, meta,
                                  args.dict_sample_batches, batch_sizes[0])
        report["dict_sample"] = sample
        print(f"dict sample: {sample['insert_vec_per_s']:.0f} vec/s over "
              f"{sample['inserted']} rows "
              f"(enc {sample['encode_s']['p50_ms']:.1f}ms "
              f"ffi {sample['ffi_s']['p50_ms']:.1f}ms per batch)", flush=True)

    dom = max(
        ((name, report["batch_sizes"][str(batch_sizes[-1])]["per_batch"][key]["p50_ms"])
         for name, key in (("encode", "encode_total_s"), ("ffi", "ffi_s"))),
        key=lambda kv: kv[1],
    )
    report["verdict"] = (
        f"dominant binding-visible segment at batch {batch_sizes[-1]}: {dom[0]} "
        f"({dom[1]:.2f}ms p50 per batch); engine-internal queue/WAL/replay split "
        f"needs temporary Rust-side timers (out of scope for this probe)."
    )
    print(report["verdict"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"report written to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
