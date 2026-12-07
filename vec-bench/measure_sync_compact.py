#!/usr/bin/env python3
"""Standalone cost probes for the two review-queue items (WAL unification,
segment-level vacuum).

Reads only public bindings plus the local filesystem; no simvec source imports:

- `fsync` mode: time one 6 MiB append + fdatasync (a typical dense batch blob)
  and one 64 KiB append + fdatasync (a typical WAL reference batch), plus the
  `fsync` variant of the 6 MiB case. Median and min of N reps; the min
  approximates the quiet-machine floor on a shared box. Run it in the same
  filesystem that hosts the collection being reasoned about.
- `compact` mode: build a synthetic flat collection (default 20k x 1536),
  delete a fraction to create garbage, then time one whole-generation
  `compact()` and report directory bytes before/after. This is the current
  whole-generation price that a single-segment vacuum would avoid paying
  on clean segments.

Usage (on devs)::

    export SIMVEC_LIB=/data/kkkqkx/simvec/repo/target/release/libsimvec.so
    export PYTHONPATH=/data/kkkqkx/simvec/repo/bindings/python
    /data/kkkqkx/simvec/.venv-vecbench/bin/python vec-bench/measure_sync_compact.py fsync \\
        --dir /tmp --reps 20 --out /tmp/sync-cost.json
    /data/kkkqkx/simvec/.venv-vecbench/bin/python vec-bench/measure_sync_compact.py compact \\
        --points 20000 --dim 1536 --delete-frac 0.3 --batch 1000 \\
        --work-root /tmp/vec-bench-sync --out /tmp/compact-cost.json
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import sys
import tempfile
import time

import numpy as np


def _sync_file(path: pathlib.Path, size: int, use_fsync: bool) -> float:
    data = np.random.default_rng(7).standard_normal(size // 4).astype(np.float32).tobytes()
    assert len(data) == size
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        t = time.perf_counter()
        os.write(fd, data)
        if use_fsync:
            os.fsync(fd)
        else:
            os.fdatasync(fd)
        return (time.perf_counter() - t) * 1000.0
    finally:
        os.close(fd)


def mode_fsync(args) -> int:
    out: dict = {"dir": str(args.dir), "reps": args.reps, "gears": {}}
    cases = {
        "blob_6mib_fdatasync": (6 * 1024 * 1024, False),
        "blob_6mib_fsync": (6 * 1024 * 1024, True),
        "walref_64kib_fdatasync": (64 * 1024, False),
    }
    for name, (size, use_fsync) in cases.items():
        samples = []
        for _ in range(args.reps):
            with tempfile.NamedTemporaryFile(
                dir=args.dir, prefix="synccost-", delete=True
            ) as tmp:
                samples.append(_sync_file(pathlib.Path(tmp.name), size, use_fsync))
        out["gears"][name] = {
            "p50_ms": statistics.median(samples),
            "min_ms": min(samples),
            "max_ms": max(samples),
        }
        g = out["gears"][name]
        print(f"{name:>24}: p50 {g['p50_ms']:8.2f}ms min {g['min_ms']:8.2f}ms "
              f"max {g['max_ms']:8.2f}ms (n={args.reps})", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"report written to {args.out}", flush=True)
    return 0


def _dir_bytes(path: pathlib.Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += (pathlib.Path(root) / f).stat().st_size
            except FileNotFoundError:
                pass
    return total


def mode_compact(args) -> int:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from vec_bench.backends.simvec_backend import SimvecBackend  # noqa: E402

    rng = np.random.default_rng(1234)
    workdir = args.work_root / "sync-compact"
    backend = SimvecBackend(workdir, collection="bench",
                            index_params={"type": "flat"}, search_params={})
    backend.setup(args.dim, "cosine", drop_old=True)
    engine, coll = backend._engine, backend._collection

    n, batch = args.points, args.batch
    ids = [str(i) for i in range(n)]
    t0 = time.perf_counter()
    for start in range(0, n, batch):
        chunk = ids[start:start + batch]
        vecs = rng.standard_normal((len(chunk), args.dim)).astype(np.float32)
        backend.insert(chunk, vecs)
    insert_s = time.perf_counter() - t0

    victims = ids[:: max(1, int(round(1.0 / args.delete_frac)))]
    t = time.perf_counter()
    engine.delete_batch(coll, victims)
    delete_s = time.perf_counter() - t

    before = _dir_bytes(workdir)
    live_before = engine.count(coll) if hasattr(engine, "count") else None
    t = time.perf_counter()
    backend.optimize()  # drain pending; flat has nothing to build
    compacted = engine.compact(coll)
    compact_s = time.perf_counter() - t
    after = _dir_bytes(workdir)

    try:
        status = engine.maintenance_status(coll)
    except Exception:
        status = None
    report = {
        "points": n, "dim": args.dim, "deleted": len(victims),
        "insert_seconds": insert_s,
        "delete_seconds": delete_s,
        "compact_seconds": compact_s,
        "compacted_points": compacted,
        "dir_bytes_before": before,
        "dir_bytes_after": after,
        "live_before": live_before,
        "maintenance_status": status,
    }
    print(f"insert {insert_s:.1f}s delete {delete_s:.1f}s "
          f"compact {compact_s:.1f}s dir {before/1e6:.1f}MB -> {after/1e6:.1f}MB "
          f"compacted={compacted}", flush=True)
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
    ap.add_argument("mode", choices=("fsync", "compact"))
    ap.add_argument("--dir", type=pathlib.Path, default=pathlib.Path("/tmp"))
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--points", type=int, default=20000)
    ap.add_argument("--dim", type=int, default=1536)
    ap.add_argument("--delete-frac", type=float, default=0.3)
    ap.add_argument("--batch", type=int, default=1000)
    ap.add_argument("--work-root", type=pathlib.Path, default=pathlib.Path("/tmp/vec-bench-sync"))
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)
    if args.mode == "fsync":
        return mode_fsync(args)
    return mode_compact(args)


if __name__ == "__main__":
    raise SystemExit(main())
