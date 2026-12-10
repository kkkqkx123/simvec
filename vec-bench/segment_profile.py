#!/usr/bin/env python3
"""R2 query segment profiler (temporary probe, delete after the run).

Splits one end-to-end query into four timed segments without touching Rust:

- S1 query encode (Python): ``numpy.ascontiguousarray + ravel`` for the
  ``search_vector`` FFI path, or ``tolist + json.dumps`` for the generic
  ``search`` JSON path;
- S2 FFI call (ctypes -> Rust ``engine.search`` + Rust ``serde_json``
  result serialization + malloc): raw ``_lib.simvec_*`` call only, buffers
  pre-encoded in, raw ``out`` pointer out, no decode;
- S3 result decode (Python): ``string_at + utf-8 decode + json.loads``
  (free afterwards);
- S4 result assembly (Python): ``[int(h["id"]) for h in hits]``.

One insert is shared by every gear (the vec-bench sweep shape): ``k10/k100``
crossed with ``base / with_payload / with_vector`` on the ``search_vector``
path, plus ``k10/k100`` on the generic JSON ``search`` path (``ef_search``
set forces that path in ``SimvecBackend``) to isolate query-side JSON
encoding. Same dataset, same ``k`` pairs isolate one switch at a time.

Usage (on devs)::

    export SIMVEC_LIB=/data/kkkqkx/simvec/repo/target/release/libsimvec.so
    cd /data/kkkqkx/simvec/repo/vec-bench
    /data/kkkqkx/simvec/.venv-vecbench/bin/python segment_profile.py \\
        --dataset openai_small_50k --data-root /data/kkkqkx/simvec/vec-bench/data \\
        --work-root /tmp/vec-bench-seg --insert-batch 5000 \\
        --max-queries 200 --warmup 20 --out /tmp/seg-r2.json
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
from vec_bench.runner import (  # noqa: E402
    _iter_train_vectors,
    ensure_downloaded,
    read_ground_truth,
    read_queries,
)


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


def _ffi_error(engine, code: int) -> str:
    return f"ffi call failed with code {code}: {getattr(engine, 'last_message', '')}"


class SegmentTimer:
    """Times S1..S4 around the raw ctypes entry points of one Engine."""

    def __init__(self, engine, collection: str):
        from vec_bench.backends import simvec_backend as _  # noqa: F401  (keep import local)
        import simvec._native as native
        import simvec.engine as engmod

        self._engine = engine
        self._coll = collection.encode("utf-8")
        self._lib = native.lib()
        self._engmod = engmod

    def _check(self, code: int):
        if code != 0:
            raise RuntimeError(_ffi_error(self._engine, code))

    def run_vector_path(
        self, query: np.ndarray, k: int, with_payload: bool, with_vector: bool
    ) -> dict:
        """One query through ``simvec_search_vector`` with per-segment timing."""
        engmod, lib = self._engmod, self._lib
        # -- S1: query encode (numpy -> contiguous float32 + pointer) --
        t0 = time.perf_counter()
        flat = np.ascontiguousarray(query, dtype=np.float32).ravel()
        data = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        size = int(flat.size)
        t_encode = time.perf_counter() - t0

        # -- S2: raw FFI call only (Rust search + Rust JSON serialize) --
        out = ctypes.c_void_p()
        t0 = time.perf_counter()
        code = lib.simvec_search_vector(
            self._engine._handle,
            self._coll,
            data,
            size,
            ctypes.c_uint64(int(k)),
            None,
            ctypes.c_float(-1.0),
            int(bool(with_payload)),
            int(bool(with_vector)),
            ctypes.byref(out),
        )
        t_ffi = time.perf_counter() - t0
        self._check(code)

        # -- S3: result decode (string_at + decode + loads; free after) --
        t0 = time.perf_counter()
        addr = ctypes.cast(out, ctypes.c_void_p).value
        raw = ctypes.string_at(addr)
        text = raw.decode("utf-8")
        hits = json.loads(text)
        t_decode = time.perf_counter() - t0
        lib.simvec_free_string(addr)
        result_bytes = len(raw)

        # -- S4: result assembly (id parse, what vec-bench keeps) --
        t0 = time.perf_counter()
        ids = [int(h["id"]) for h in hits]
        t_assemble = time.perf_counter() - t0

        return {
            "encode_s": t_encode,
            "ffi_s": t_ffi,
            "decode_s": t_decode,
            "assemble_s": t_assemble,
            "total_s": t_encode + t_ffi + t_decode + t_assemble,
            "result_bytes": result_bytes,
            "num_hits": len(ids),
            "ids": ids,
        }

    def run_packed_path(
        self, query: np.ndarray, k: int, with_vector: bool
    ) -> dict:
        """One query through ``simvec_search_packed`` with per-segment timing."""
        import simvec._native as native

        lib, engmod = self._lib, self._engmod
        # -- S1: query encode (same contiguous float32 pointer as vector path) --
        t0 = time.perf_counter()
        flat = np.ascontiguousarray(query, dtype=np.float32).ravel()
        data = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        size = int(flat.size)
        opts = native.SearchOptions(
            ctypes.sizeof(native.SearchOptions),
            1,
            int(k),
            0,
            0,
            -1.0,
            0,
            0,
            int(bool(with_vector)),
        )
        t_encode = time.perf_counter() - t0

        # -- S2: raw FFI call only (Rust search + Rust packing) --
        out = ctypes.c_void_p()
        out_len = ctypes.c_size_t()
        t0 = time.perf_counter()
        code = lib.simvec_search_packed(
            self._engine._handle,
            self._coll,
            data,
            size,
            ctypes.byref(opts),
            None,
            ctypes.byref(out),
            ctypes.byref(out_len),
        )
        t_ffi = time.perf_counter() - t0
        self._check(code)

        # -- S3: single copy + struct decode (then free) --
        t0 = time.perf_counter()
        addr, length = out.value, out_len.value
        raw = ctypes.string_at(addr, length)
        parsed = _parse_packed_probe(raw)
        t_decode = time.perf_counter() - t0
        lib.simvec_free_buffer(addr, length)

        # -- S4: result assembly (id parse, what vec-bench keeps) --
        t0 = time.perf_counter()
        ids = [int(i) for i in parsed["ids"]]
        t_assemble = time.perf_counter() - t0

        return {
            "encode_s": t_encode,
            "ffi_s": t_ffi,
            "decode_s": t_decode,
            "assemble_s": t_assemble,
            "total_s": t_encode + t_ffi + t_decode + t_assemble,
            "result_bytes": len(raw),
            "num_hits": len(ids),
            "ids": ids,
        }

    def run_json_path(
        self, query: np.ndarray, k: int, with_payload: bool, with_vector: bool
    ) -> dict:
        """One query through generic ``simvec_search`` (query JSON encode)."""
        lib = self._lib
        # -- S1: query encode (tolist + dumps) --
        t0 = time.perf_counter()
        q = {
            "vectors": [{"space": "", "data": {"Dense": query.tolist()}}],
            "limit": int(k),
            "with_payload": bool(with_payload),
            "with_vector": bool(with_vector),
            "search_mode": {"KNN": {"k": int(k), "ef_search": 40}},
        }
        query_bytes = json.dumps(q).encode("utf-8")
        t_encode = time.perf_counter() - t0
        query_len = len(query_bytes)

        # -- S2: raw FFI call only --
        out = ctypes.c_void_p()
        t0 = time.perf_counter()
        code = lib.simvec_search(
            self._engine._handle, self._coll, query_bytes, ctypes.byref(out)
        )
        t_ffi = time.perf_counter() - t0
        self._check(code)

        # -- S3: result decode --
        t0 = time.perf_counter()
        addr = ctypes.cast(out, ctypes.c_void_p).value
        raw = ctypes.string_at(addr)
        text = raw.decode("utf-8")
        hits = json.loads(text)
        t_decode = time.perf_counter() - t0
        lib.simvec_free_string(addr)
        result_bytes = len(raw)

        # -- S4: result assembly --
        t0 = time.perf_counter()
        ids = [int(h["id"]) for h in hits]
        t_assemble = time.perf_counter() - t0

        return {
            "encode_s": t_encode,
            "ffi_s": t_ffi,
            "decode_s": t_decode,
            "assemble_s": t_assemble,
            "total_s": t_encode + t_ffi + t_decode + t_assemble,
            "query_bytes": query_len,
            "result_bytes": result_bytes,
            "num_hits": len(ids),
            "ids": ids,
        }



_PACKED_MAGIC = 0x4B505653
_PACKED_VERSION = 1
_PACKED_FLAG_VECTOR = 0x0001


def _parse_packed_probe(raw: bytes) -> dict:
    """Probe-local packed decode (stdlib only; mirrors the binding)."""
    import struct

    if len(raw) < 40:
        raise ValueError("packed buffer shorter than header")
    magic, version, flags, total, count, dim, _crc, _rsv = struct.unpack(
        "<IHHQQQII", raw[:40]
    )
    if magic != _PACKED_MAGIC or version != _PACKED_VERSION:
        raise ValueError("bad packed header")
    if total != len(raw):
        raise ValueError("packed length mismatch")
    off = 40
    scores = list(struct.unpack("<%df" % count, raw[off : off + 4 * count]))
    off += 4 * count
    vectors = None
    if flags & _PACKED_FLAG_VECTOR:
        flat = struct.unpack("<%df" % (count * dim), raw[off : off + 4 * count * dim])
        off += 4 * count * dim
        vectors = [list(flat[i * dim : (i + 1) * dim]) for i in range(count)]
    ids = []
    for _ in range(count):
        (length,) = struct.unpack("<Q", raw[off : off + 8])
        off += 8
        ids.append(raw[off : off + length].decode("utf-8"))
        off += length
    if off != len(raw):
        raise ValueError("packed trailing bytes")
    return {"ids": ids, "scores": scores, "vectors": vectors, "dim": dim}

GEARS: list[dict] = [
    {"name": "k10_base", "k": 10, "with_payload": False, "with_vector": False, "json": False},
    {"name": "k10_payload", "k": 10, "with_payload": True, "with_vector": False, "json": False},
    {"name": "k10_vector", "k": 10, "with_payload": False, "with_vector": True, "json": False},
    {"name": "k100_base", "k": 100, "with_payload": False, "with_vector": False, "json": False},
    {"name": "k100_payload", "k": 100, "with_payload": True, "with_vector": False, "json": False},
    {"name": "k100_vector", "k": 100, "with_payload": False, "with_vector": True, "json": False},
    {"name": "k10_json", "k": 10, "with_payload": False, "with_vector": False, "json": True},
    {"name": "k100_json", "k": 100, "with_payload": False, "with_vector": False, "json": True},
    {"name": "k10_vector_packed", "k": 10, "with_payload": False, "with_vector": True, "packed": True},
    {"name": "k100_base_packed", "k": 100, "with_payload": False, "with_vector": False, "packed": True},
    {"name": "k100_vector_packed", "k": 100, "with_payload": False, "with_vector": True, "packed": True},
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="openai_small_50k")
    ap.add_argument("--data-root", type=pathlib.Path, required=True)
    ap.add_argument("--work-root", type=pathlib.Path, default=pathlib.Path("/tmp/vec-bench-seg"))
    ap.add_argument("--insert-batch", type=int, default=5000)
    ap.add_argument("--max-queries", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--bulk-load", action="store_true", default=True)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("segment-profile.json"))
    args = ap.parse_args(argv)

    ds_dir = ensure_downloaded(args.dataset, args.data_root)
    meta = DATASETS[args.dataset]
    dim, metric = meta["dim"], meta["metric"]

    workdir = args.work_root / f"seg-{args.dataset}"
    backend = SimvecBackend(
        workdir, collection="bench",
        index_params={"type": "flat"}, search_params={},
    )
    backend.setup(dim, metric, drop_old=True)
    if args.bulk_load:
        backend.set_bulk_loading(True)
    inserted, t0 = 0, time.perf_counter()
    try:
        for ids, vecs in _iter_train_vectors(ds_dir, meta["file_count"], args.insert_batch, None):
            inserted += backend.insert(ids, vecs)
    finally:
        if args.bulk_load:
            backend.set_bulk_loading(False)
    insert_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    backend.optimize()
    optimize_s = time.perf_counter() - t0
    print(f"inserted {inserted} in {insert_s:.1f}s, optimize {optimize_s:.1f}s", flush=True)

    queries = read_queries(ds_dir)[: args.max_queries]
    gt = read_ground_truth(ds_dir)
    timer = SegmentTimer(backend._engine, backend._collection)

    from vec_bench.metrics import recall_at_k

    report: dict = {
        "dataset": args.dataset,
        "metric": metric,
        "index": "flat",
        "inserted": inserted,
        "insert_seconds": insert_s,
        "optimize_seconds": optimize_s,
        "num_queries": len(queries),
        "gears": {},
    }
    for gear in GEARS:
        k = gear["k"]
        is_packed = bool(gear.get("packed", False))
        if is_packed:
            run = lambda q, k, _p, wv, _run=timer.run_packed_path: _run(q, k, wv)
        else:
            run = timer.run_json_path if gear["json"] else timer.run_vector_path
        for q in queries[: args.warmup]:
            run(q, k, gear["with_payload"], gear["with_vector"])
        per: list[dict] = []
        recalls: list[float] = []
        for qid, q in enumerate(queries):
            r = run(q, k, gear["with_payload"], gear["with_vector"])
            per.append(r)
            recalls.append(recall_at_k(r["ids"], gt.get(qid, []), k))
        # end-to-end cross-check through the public wrapper (encode+ffi+decode+assemble)
        e2e: list[float] = []
        for q in queries:
            tq = time.perf_counter()
            if is_packed:
                backend._engine.search_vector_packed(
                    backend._collection, q, k, with_vector=gear["with_vector"],
                )
            elif not gear["json"]:
                backend._engine.search_vector(
                    backend._collection, q, k,
                    with_payload=gear["with_payload"], with_vector=gear["with_vector"],
                )
            else:
                backend._engine.search(
                    backend._collection,
                    {"vectors": [{"space": "", "data": {"Dense": q.tolist()}}],
                     "limit": k, "with_payload": gear["with_payload"],
                     "with_vector": gear["with_vector"]},
                )
            e2e.append(time.perf_counter() - tq)
        seg = {}
        for key in ("encode_s", "ffi_s", "decode_s", "assemble_s", "total_s"):
            seg[key] = _summarize([r[key] for r in per])
        seg["e2e_wrap_s"] = _summarize(e2e)
        seg["result_bytes_median"] = float(np.median([r["result_bytes"] for r in per]))
        if per and "query_bytes" in per[0]:
            seg["query_bytes_median"] = float(np.median([r["query_bytes"] for r in per]))
        report["gears"][gear["name"]] = {
            "k": k,
            "with_payload": gear["with_payload"],
            "with_vector": gear["with_vector"],
            "json_path": bool(gear.get("json", False)),
            "packed_path": is_packed,
            "segments": seg,
            "recall": {
                "mean": float(np.mean(recalls)) if recalls else 0.0,
                "min": float(np.min(recalls)) if recalls else 0.0,
            },
        }
        s = seg
        print(
            f"{gear['name']:>12}: total {_p50([r['total_s'] for r in per]):7.2f}ms "
            f"(enc {_p50([r['encode_s'] for r in per]):6.2f} "
            f"ffi {_p50([r['ffi_s'] for r in per]):7.2f} "
            f"dec {_p50([r['decode_s'] for r in per]):6.2f} "
            f"asm {_p50([r['assemble_s'] for r in per]):6.2f}) "
            f"e2e {_p50(e2e):7.2f}ms "
            f"resB {seg['result_bytes_median']:.0f} "
            f"recall {float(np.mean(recalls)):.4f}",
            flush=True,
        )

    # Per-hit slopes (k10 -> k100 at fixed switches), ms per extra hit.
    def p50(gear: str, seg: str) -> float:
        return report["gears"][gear]["segments"][seg]["p50_ms"]

    for base, big in (("k10_base", "k100_base"), ("k10_vector", "k100_vector")):
        print(f"slope {base}->{big} per extra hit (90 hits):", flush=True)
        for seg in ("encode_s", "ffi_s", "decode_s", "assemble_s", "total_s"):
            print(f"  {seg:>11}: {(p50(big, seg) - p50(base, seg)) / 90:7.4f} ms/hit", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"report written to {args.out}", flush=True)
    try:
        backend.close()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
