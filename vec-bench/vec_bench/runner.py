"""E2E benchmark runner: load dataset, bulk insert, optimize, timed search.

Metric contract: recall is computed on id sets (higher-is-better) against the
dataset's ground-truth neighbors; internal distance direction never leaks into
the comparison. COSINE datasets are searched with each engine's native cosine
handling (simvec normalizes on the fly), so no pre-normalization is applied.
"""

import datetime
import json
import logging
import os
import pathlib
import socket
import time

import numpy as np
from pyarrow.parquet import ParquetFile

from .datasets import DATASETS, GT_FILE, TEST_FILE, download, dataset_files, dataset_dir_name
from .metrics import recall_at_k, summarize_latencies

log = logging.getLogger(__name__)

# Repeatability gate (§0): back-to-back repeats of one config report the median
# and the relative spread (max-min)/median. A spread above the threshold on any
# tracked metric marks the conclusion unusable: check same-machine load and
# rerun instead of merging any optimization.
REPEAT_SPREAD_THRESHOLD = 0.15
_HOST = socket.gethostname()

# Headline anchor for HNSW recall-latency comparisons. On the 50k/1536
# reference set ef32 already saturates recall, so ef64 is the default anchor
# gear and ef128 stays as the high-recall gear. Every benchmark round sweeps
# the full curve and aligns recall before comparing p50; single-ef p50
# rankings are not conclusions.
DEFAULT_ANCHOR_EF = 64
ANCHOR_EF_SWEEP = (32, 48, 64, 96, 128)


def anchor_sweep_for(backend: str) -> list[dict]:
    """Per-backend sweep gears for the anchor curve (insert once, time each).

    simvec/pgvector express the recall knob as `ef_search`, qdrant as
    `hnsw_ef`; the gear values are shared so the same recall ladder is
    climbed on every backend.
    """
    if backend == "qdrant":
        return [{"hnsw_ef": ef} for ef in ANCHOR_EF_SWEEP]
    if backend in ("simvec", "pgvector"):
        return [{"ef_search": ef} for ef in ANCHOR_EF_SWEEP]
    raise SystemExit(f"--sweep-preset anchor has no gears for backend {backend!r}")


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _dir_bytes(path) -> int | None:
    """Recursive size of a local data dir; None when server-side or unreadable."""
    if path is None:
        return None
    total = 0
    try:
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    return None
    except OSError:
        return None
    return total


def _median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    ordered = sorted(xs)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _spread(xs: list[float]) -> float | None:
    """Relative spread (max-min)/median; None when empty or median is zero."""
    if not xs:
        return None
    med = _median(xs)
    if med == 0.0:
        return None
    return (max(xs) - min(xs)) / abs(med)


def _abs_spread(xs: list[float]) -> float:
    """Absolute spread (max-min) in native units; 0.0 when empty.

    Relative spread over-triggers at small scales (+-0.3ms on a 2ms query
    reads as 0.15): judges must read the absolute number alongside the
    relative one before declaring a sub-millisecond gap real or noise.
    """
    if not xs:
        return 0.0
    return float(max(xs) - min(xs))


def _repeat_track(r: dict) -> dict:
    return {
        "insert_vec_per_s": r.get("insert_vec_per_s", 0.0),
        "insert_seconds": r.get("insert_seconds", 0.0),
        "ready_seconds": r.get("ready_seconds", 0.0),
        "p50_ms": (r.get("latency") or {}).get("p50_ms") or 0.0,
        "p95_ms": (r.get("latency") or {}).get("p95_ms") or 0.0,
        "recall_mean": (r.get("recall") or {}).get("mean") or 0.0,
    }


def summarize_repeats(runs: list[dict], threshold: float = REPEAT_SPREAD_THRESHOLD) -> dict:
    """Median + spread gate over back-to-back repeats of one config."""
    tracked = [_repeat_track(r) for r in runs]
    keys = list(tracked[0]) if tracked else []
    median = {k: _median([t[k] for t in tracked]) for k in keys}
    spread = {k: _spread([t[k] for t in tracked]) for k in keys}
    abs_spread = {k: _abs_spread([t[k] for t in tracked]) for k in keys}
    judged = {k: v for k, v in spread.items() if v is not None}
    worst = max(judged.values()) if judged else 0.0
    hosts = sorted({r.get("host") for r in runs})
    dates = sorted({r.get("date_utc") for r in runs})
    if any(r.get("smoke") for r in runs):
        verdict = "smoke-only"
    elif len(hosts) > 1 or len(dates) > 1:
        verdict = "unusable-mixed"
    elif worst > threshold:
        verdict = "unusable-spread"
    else:
        verdict = "usable"
    return {
        "repeats": len(runs),
        "threshold": threshold,
        "median": median,
        "spread": spread,
        "abs_spread": abs_spread,
        "worst_spread": worst,
        "verdict": verdict,
        "hosts": hosts,
        "dates": dates,
    }


def ensure_downloaded(name: str, data_root: pathlib.Path) -> pathlib.Path:
    """Download on demand and return the dataset directory."""
    download(name, data_root)
    return data_root / dataset_dir_name(name)


def _vectors_2d(col) -> np.ndarray:
    """Convert a parquet list column to a (rows, dim) float32 array."""
    if hasattr(col, "combine_chunks"):
        col = col.combine_chunks()
    flat = np.asarray(col.flatten().to_numpy(zero_copy_only=False), dtype=np.float32)
    rows = len(col)
    return flat.reshape(rows, -1)


def _iter_train_vectors(ds_dir: pathlib.Path, file_count: int, batch_rows: int,
                        max_rows: int | None = None):
    """Yield (ids, vectors) batches across all train shard files.

    `max_rows` caps the total yielded rows (subset smoke); None means all.
    """
    yielded = 0
    files = [f for f in dataset_files_names(file_count) if f.startswith("train")]
    for fname in files:
        pf = ParquetFile(ds_dir / fname, memory_map=True)
        cols = pf.schema_arrow.names
        id_col = "id"
        vec_col = "emb" if "emb" in cols else cols[-1]
        for record in pf.iter_batches(batch_size=batch_rows, columns=[id_col, vec_col]):
            ids = record.column(0).to_pylist()
            vecs = _vectors_2d(record.column(1))
            if max_rows is not None:
                take = min(len(ids), max_rows - yielded)
                if take <= 0:
                    return
                ids, vecs = ids[:take], vecs[:take]
            yielded += len(ids)
            yield ids, vecs
            if max_rows is not None and yielded >= max_rows:
                return


def dataset_files_names(file_count: int) -> list[str]:
    if file_count > 1:
        return [f"train-{i:02d}-of-{file_count}.parquet" for i in range(file_count)]
    return ["train.parquet"]


def read_queries(ds_dir: pathlib.Path):
    pf = ParquetFile(ds_dir / TEST_FILE, memory_map=True)
    cols = pf.schema_arrow.names
    vec_col = "emb" if "emb" in cols else cols[-1]
    batch = next(pf.iter_batches(batch_size=pf.metadata.num_rows, columns=[vec_col]))
    return _vectors_2d(batch.column(0))


def read_ground_truth(ds_dir: pathlib.Path) -> dict[int, list[int]]:
    pf = ParquetFile(ds_dir / GT_FILE, memory_map=True)
    cols = pf.schema_arrow.names
    id_col = "id"
    gt_col = "neighbors_id" if "neighbors_id" in cols else cols[-1]
    gt: dict[int, list[int]] = {}
    for record in pf.iter_batches(batch_size=1024, columns=[id_col, gt_col]):
        for qid, neighbors in zip(
            record.column(0).to_pylist(),
            record.column(1).to_pylist(),
        ):
            gt[int(qid)] = [int(n) for n in neighbors]
    return gt


def run(
    backend,
    name: str,
    data_root: pathlib.Path,
    *,
    k: int = 100,
    max_queries: int | None = None,
    max_train: int | None = None,
    insert_batch: int = 1000,
    warmup: int = 50,
    drop_old: bool = True,
    bulk_load: bool = False,
) -> dict:
    """Run the full insert -> optimize -> search benchmark for one backend."""
    started = _utc_now()
    smoke = max_train is not None or max_queries is not None
    ds_dir = ensure_downloaded(name, data_root)
    meta = DATASETS[name]
    dim, metric = meta["dim"], meta["metric"]

    # ---- insert phase ----
    backend.setup(dim, metric, drop_old=drop_old)
    if bulk_load:
        backend.set_bulk_loading(True)
    inserted = 0
    t0 = time.perf_counter()
    try:
        for ids, vecs in _iter_train_vectors(ds_dir, meta["file_count"], insert_batch,
                                              max_train):
            inserted += backend.insert(ids, vecs)
    finally:
        if bulk_load:
            backend.set_bulk_loading(False)
    insert_s = time.perf_counter() - t0
    log.info("inserted %d vectors in %.1fs (%.0f vec/s)",
             inserted, insert_s, inserted / insert_s if insert_s else 0.0)

    t0 = time.perf_counter()
    backend.optimize()
    optimize_s = time.perf_counter() - t0
    dir_bytes = _dir_bytes(backend.data_dir())

    # ---- search phase ----
    queries = read_queries(ds_dir)
    if max_queries is not None:
        queries = queries[:max_queries]
    gt = read_ground_truth(ds_dir)

    resolve = getattr(backend, "resolve_k", None)
    eff_k = resolve(k) if callable(resolve) else k

    for q in queries[:warmup]:  # warm-up, not measured
        backend.search(q, eff_k)

    recalls: list[float] = []
    latencies: list[float] = []
    # test.parquet rows are in query-id order, matching the gt mapping
    t0 = time.perf_counter()
    for qid, q in enumerate(queries):
        tq = time.perf_counter()
        result = backend.search(q, eff_k)
        latencies.append(time.perf_counter() - tq)
        recalls.append(recall_at_k(result, gt.get(qid, []), eff_k))
    search_s = time.perf_counter() - t0

    params = backend.params() if hasattr(backend, "params") else {}
    return {
        "backend": backend.name,
        "dataset": name,
        "metric": metric,
        "host": _HOST,
        "started_at_utc": started,
        "date_utc": started[:10],
        "smoke": smoke,
        "k": eff_k,
        "max_train": max_train,
        "bulk_load": bool(bulk_load or params.get("bulk_load", False)),
        "insert_batch": insert_batch,
        "index_params": params.get("index", {}),
        "search_params": params.get("search", {}),
        **({"mode": params["mode"]} if "mode" in params else {}),
        "dir_bytes": dir_bytes,
        "num_queries": len(queries),
        "inserted": inserted,
        "insert_seconds": insert_s,
        "insert_vec_per_s": inserted / insert_s if insert_s else 0.0,
        "optimize_seconds": optimize_s,
        # Time from first insert byte to query-ready: the honest bulk-load
        # cost. Insert and optimize partition the same work differently on
        # every backend (index-during-insert vs deferred rebuild), so only
        # the total is comparable across backends.
        "ready_seconds": insert_s + optimize_s,
        "search_seconds": search_s,
        "search_qps": len(queries) / search_s if search_s else 0.0,
        "recall": {
            "mean": float(np.mean(recalls)) if recalls else 0.0,
            "min": float(np.min(recalls)) if recalls else 0.0,
        },
        "latency": summarize_latencies(latencies),
    }


def run_sweep(
    backend,
    name: str,
    data_root: pathlib.Path,
    search_configs: list[dict],
    *,
    k: int = 100,
    max_queries: int | None = None,
    max_train: int | None = None,
    insert_batch: int = 1000,
    warmup: int = 50,
    drop_old: bool = True,
    bulk_load: bool = False,
) -> list[dict]:
    """Insert once, then time each query config in `search_configs`."""
    started = _utc_now()
    smoke = max_train is not None or max_queries is not None
    ds_dir = ensure_downloaded(name, data_root)
    meta = DATASETS[name]
    dim, metric = meta["dim"], meta["metric"]

    backend.setup(dim, metric, drop_old=drop_old)
    if bulk_load:
        backend.set_bulk_loading(True)
    inserted = 0
    t0 = time.perf_counter()
    try:
        for ids, vecs in _iter_train_vectors(ds_dir, meta["file_count"], insert_batch,
                                              max_train):
            inserted += backend.insert(ids, vecs)
    finally:
        if bulk_load:
            backend.set_bulk_loading(False)
    insert_s = time.perf_counter() - t0
    log.info("sweep inserted %d vectors in %.1fs (%.0f vec/s)",
             inserted, insert_s, inserted / insert_s if insert_s else 0.0)

    t0 = time.perf_counter()
    backend.optimize()
    optimize_s = time.perf_counter() - t0
    dir_bytes = _dir_bytes(backend.data_dir())

    queries = read_queries(ds_dir)
    if max_queries is not None:
        queries = queries[:max_queries]
    gt = read_ground_truth(ds_dir)

    results: list[dict] = []
    resolve = getattr(backend, "resolve_k", None)
    for sweep_index, search_params in enumerate(search_configs):
        if hasattr(backend, "set_search_params"):
            backend.set_search_params(search_params)
        eff_k = resolve(k) if callable(resolve) else k
        for q in queries[:warmup]:
            backend.search(q, eff_k)
        recalls: list[float] = []
        latencies: list[float] = []
        t1 = time.perf_counter()
        for qid, q in enumerate(queries):
            tq = time.perf_counter()
            result = backend.search(q, eff_k)
            latencies.append(time.perf_counter() - tq)
            recalls.append(recall_at_k(result, gt.get(qid, []), eff_k))
        search_s = time.perf_counter() - t1
        params = backend.params() if hasattr(backend, "params") else {}
        results.append({
            "backend": backend.name,
            "dataset": name,
            "metric": metric,
            "host": _HOST,
            "started_at_utc": started,
            "date_utc": started[:10],
            "smoke": smoke,
            "k": eff_k,
            "max_train": max_train,
            "bulk_load": bool(bulk_load or params.get("bulk_load", False)),
            "insert_batch": insert_batch,
            "index_params": params.get("index", {}),
            "search_params": params.get("search", {}),
            **({"mode": params["mode"]} if "mode" in params else {}),
            "dir_bytes": dir_bytes,
            "sweep_index": sweep_index,
            "sweep_total": len(search_configs),
            "num_queries": len(queries),
            "inserted": inserted,
            "insert_seconds": insert_s,
            "insert_vec_per_s": inserted / insert_s if insert_s else 0.0,
            "optimize_seconds": optimize_s,
            # See `run`: only insert+optimize total is comparable across backends.
            "ready_seconds": insert_s + optimize_s,
            "search_seconds": search_s,
            "search_qps": len(queries) / search_s if search_s else 0.0,
            "recall": {
                "mean": float(np.mean(recalls)) if recalls else 0.0,
                "min": float(np.min(recalls)) if recalls else 0.0,
            },
            "latency": summarize_latencies(latencies),
        })
    return results


def save_result(result: dict, out_dir: pathlib.Path) -> pathlib.Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    sweep = f"-sweep{result['sweep_index']}" if "sweep_index" in result else ""
    path = out_dir / f"{result['backend']}-{result['dataset']}-{stamp}{sweep}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return path
