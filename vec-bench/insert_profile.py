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
batch-size effect is comparable on the same machine and day. Three guards keep
single-run numbers honest on shared boxes:

- a warmup insert (smallest batch size, throwaway collection, discarded)
  so the first measured size is not a cold-cache/CPU-governor outlier;
- a device-floor calibration (600KB write+fsync on the work-root
  filesystem, recorded as ``device_floor_ms``) so a slow disk is read as
  a slow disk, not as slow code — the per-batch FFI floor cannot beat it;
- an explicit ``--bulk-load/--no-bulk-load`` switch (recorded per gear),
  because sweeps run with bulk loading off while this probe defaults it on,
  and the checkpoint behavior differs.
- a ``--preload/--no-preload`` switch (default preload, recorded per gear):
  stage every batch in RAM before timing, so pyarrow decode, file reads and
  numpy allocs stop competing with the engine's own threads inside the
  measurement window. The streaming parquet loop inflated FFI p50 by ~25%
  through own-process CPU contention (152k vs 2k involuntary switches);
  ``--no-preload`` restores the old streaming shape for comparisons that
  need it.

An optional small ``--dict-sample-batches`` sample times the JSON row-dict
compat path (``tolist`` + ``upsert_batch``) for the doc-guidance comparison
only; the raw continuous-buffer path stays the documented bulk default.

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


def measure_device_floor(work_root: pathlib.Path, size_bytes: int = 600 * 1024,
                         iters: int = 20) -> dict:
    """600KB write+fsync loop on the work-root filesystem.

    Calibration, not code timing: the per-batch FFI floor cannot beat the
    device's own sync latency, so record it alongside every run. A shared
    disk drifts ±2x across hours; without this number a slow disk reads as
    slow code.
    """
    import os

    work_root.mkdir(parents=True, exist_ok=True)
    path = work_root / "device-floor-test.bin"
    buf = np.random.default_rng(7).random(size_bytes // 4, dtype=np.float32).tobytes()
    assert len(buf) == size_bytes
    ts: list[float] = []
    with open(path, "wb") as f:
        for _ in range(iters):
            t = time.perf_counter()
            f.write(buf)
            f.flush()
            os.fsync(f.fileno())
            ts.append(time.perf_counter() - t)
    try:
        os.unlink(path)
    except OSError:
        pass
    return {"bytes": size_bytes, **_summarize(ts)}


def warmup_store(backend: SimvecBackend, dim: int, batch_rows: int,
                 batches: int = 10) -> None:
    """Throwaway raw insert that warms page cache, CPU governor and mappings.

    Runs the exact FFI path being measured (raw buffers through
    ``simvec_upsert_batch_raw``) into a disposable collection whose results
    are never recorded, so the first measured size does not pay cold-start.
    """
    import simvec._native as native

    probe = SimvecBackend(backend._workdir / "ins-warmup", collection="bench",
                          index_params={"type": "flat"}, search_params={})
    probe.setup(dim, "cosine", drop_old=True)
    lib = native.lib()
    handle = probe._engine._handle
    coll = probe._collection.encode("utf-8")
    rng = np.random.default_rng(11)
    try:
        for b in range(batches):
            ids = [str(90_000_000 + b * batch_rows + i) for i in range(batch_rows)]
            flat = np.ascontiguousarray(
                rng.random((batch_rows, dim), dtype=np.float32)).ravel()
            code = lib.simvec_upsert_batch_raw(
                handle, coll, json.dumps(ids).encode("utf-8"),
                flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(flat.size), dim)
            _check(probe._engine, code)
    finally:
        try:
            probe.close()
        except Exception:
            pass


def profile_raw_batches(backend: SimvecBackend, ds_dir, meta, batch_rows: int,
                        bulk_load: bool = True, preload: bool = True) -> dict:
    """Fresh flat collection, full insert, per-batch encode/FFI split."""
    import simvec._native as native

    dim, metric = meta["dim"], meta["metric"]
    workdir = backend._workdir / f"ins-{batch_rows}"
    probe = SimvecBackend(workdir, collection="bench",
                          index_params={"type": "flat"}, search_params={})
    probe.setup(dim, metric, drop_old=True)
    probe.set_bulk_loading(bulk_load)
    lib = native.lib()
    handle = probe._engine._handle
    coll = probe._collection.encode("utf-8")
    seg_ids: list[float] = []
    seg_json: list[float] = []
    seg_vec: list[float] = []
    seg_ffi: list[float] = []
    sizes: list[int] = []
    inserted = 0

    def encode_batch(ids, vecs):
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
        seg_ids.append(s_ids)
        seg_json.append(s_json)
        seg_vec.append(s_vec)
        sizes.append(len(ids))
        return ids_json, data, flat, size, int(vecs.shape[1])

    def ffi_batch(ids_json, data, flat, size, vdim):
        t = time.perf_counter()
        code = lib.simvec_upsert_batch_raw(handle, coll, ids_json, data, size, vdim)
        s_ffi = time.perf_counter() - t
        _check(probe._engine, code)
        seg_ffi.append(s_ffi)
        return size // dim

    staged: list | None = None
    if preload:
        # Stage every batch in RAM first: the timed loop then measures the
        # engine only, not the harness's own parquet decode and alloc churn
        # competing with the engine's threads inside the window.
        staged = []
        for p_ids, p_vecs in _iter_train_vectors(ds_dir, meta["file_count"],
                                                 batch_rows, None):
            staged.append(encode_batch(p_ids, p_vecs))
    t0 = time.perf_counter()
    try:
        if staged is not None:
            for ids_json, data, flat, size, vdim in staged:
                inserted += ffi_batch(ids_json, data, flat, size, vdim)
        else:
            for ids, vecs in _iter_train_vectors(ds_dir, meta["file_count"],
                                                 batch_rows, None):
                ids_json, data, flat, size, vdim = encode_batch(ids, vecs)
                inserted += ffi_batch(ids_json, data, flat, size, vdim)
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
        "bulk_load": bulk_load,
        "preload": preload,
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
    ap.add_argument("--bulk-load", dest="bulk_load", action="store_true", default=True,
                    help="bulk-load window during the timed insert (default: on)")
    ap.add_argument("--no-bulk-load", dest="bulk_load", action="store_false",
                    help="leave maintenance scheduling fully active during the insert")
    ap.add_argument("--no-warmup", dest="warmup", action="store_false", default=True,
                    help="skip the throwaway warmup insert (first size pays cold-start)")
    ap.add_argument("--preload", dest="preload", action="store_true", default=True,
                    help="stage every batch in RAM before timing (default: on)")
    ap.add_argument("--no-preload", dest="preload", action="store_false",
                    help="stream batches from parquet inside the timed loop (old shape)")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("insert-profile.json"))
    args = ap.parse_args(argv)

    ds_dir = ensure_downloaded(args.dataset, args.data_root)
    meta = DATASETS[args.dataset]
    batch_sizes = [int(s) for s in args.insert_batches.split(",") if s.strip()]
    backend = SimvecBackend.__new__(SimvecBackend)
    backend._workdir = args.work_root / f"probe-{args.dataset}"

    floor = measure_device_floor(args.work_root)
    print(f"device floor on {args.work_root}: {floor['p50_ms']:.2f}ms p50, "
          f"{floor['p95_ms']:.2f}ms p95 per 600KB sync "
          f"(per-batch FFI cannot beat this)", flush=True)
    if args.warmup:
        t = time.perf_counter()
        warmup_store(backend, meta["dim"], batch_sizes[0])
        print(f"warmup: {batch_sizes[0]}-row x10 batches in "
              f"{time.perf_counter() - t:.1f}s (discarded)", flush=True)

    report: dict = {
        "dataset": args.dataset,
        "metric": meta["metric"],
        "bulk_load": args.bulk_load,
        "device_floor_ms": floor,
        "batch_sizes": {},
    }
    for size in batch_sizes:
        gear = profile_raw_batches(backend, ds_dir, meta, size,
                                   bulk_load=args.bulk_load,
                                   preload=args.preload)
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
