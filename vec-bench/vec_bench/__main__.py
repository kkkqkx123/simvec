"""CLI entry point: `python -m vec_bench {download,run} ...`"""

import argparse
import json
import logging
import pathlib
import sys

from .backends import BACKEND_NAMES, make_backend
from .datasets import DATASETS, dataset_dir_name, download
from .runner import (
    REPEAT_SPREAD_THRESHOLD,
    anchor_sweep_for,
    run,
    run_sweep,
    save_result,
    summarize_repeats,
)

log = logging.getLogger("vec_bench")

DEFAULT_DATA_ROOT = pathlib.Path("/tmp/vec-bench/dataset")
DEFAULT_OUT = pathlib.Path("results")


def cmd_download(args: argparse.Namespace) -> int:
    for name in args.dataset:
        if name not in DATASETS:
            log.error("unknown dataset %s (known: %s)", name, ", ".join(DATASETS))
            return 2
        download(name, args.data_root)
        log.info("ready: %s -> %s", name, args.data_root / dataset_dir_name(name))
    return 0


def _parse_json_params(raw: str | None, flag: str) -> dict:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise SystemExit(f"{flag} is not valid JSON: {e}")
    if not isinstance(parsed, dict):
        raise SystemExit(f"{flag} must be a JSON object, got {type(parsed).__name__}")
    return parsed


def _parse_json_search_list(raw: str | None, flag: str) -> list[dict] | None:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise SystemExit(f"{flag} is not valid JSON: {e}")
    if not isinstance(parsed, list) or not all(isinstance(item, dict) for item in parsed):
        raise SystemExit(f"{flag} must be a JSON array of objects")
    return parsed


def _backend_kwargs(args: argparse.Namespace) -> dict:
    return {
        "dsn": args.dsn,
        "url": args.qdrant_url,
        "index_params": _parse_json_params(args.index_params, "--index-params"),
        "search_params": _parse_json_params(args.search_params, "--search-params"),
    }


def _save_summary(doc: dict, out_dir: pathlib.Path) -> pathlib.Path:
    import time as _time

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = _time.strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"{doc['backend']}-{doc['dataset']}-{stamp}-repeat{doc['repeats']}.json"
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False))
    return path


def cmd_run(args: argparse.Namespace) -> int:
    from .runner import ensure_downloaded

    if args.repeat < 1:
        raise SystemExit("--repeat must be >= 1")
    sweep = _parse_json_search_list(args.sweep_search_params, "--sweep-search-params")
    if args.sweep_preset is not None:
        if sweep is not None:
            raise SystemExit("--sweep-preset and --sweep-search-params are mutually exclusive")
        if args.sweep_preset == "anchor":
            sweep = anchor_sweep_for(args.backend)
    ensure_downloaded(args.dataset, args.data_root)
    # Repeats are independent back-to-back runs: always start from a fresh
    # dir, even when --keep is given (keep only applies to a single run).
    drop_old = True if args.repeat > 1 else not args.keep
    if sweep is not None:
        sweeps: list[list[dict]] = []
        for rep in range(args.repeat):
            backend = make_backend(args.backend, args.work_root, _backend_kwargs(args))
            try:
                results = run_sweep(
                    backend,
                    args.dataset,
                    args.data_root,
                    sweep,
                    k=args.k,
                    max_queries=args.max_queries,
                    max_train=args.max_train,
                    insert_batch=args.insert_batch,
                    warmup=args.warmup,
                    drop_old=drop_old,
                    bulk_load=args.bulk_load,
                )
            finally:
                close = getattr(backend, "close", None)
                if close:
                    close()
            if args.repeat > 1:
                for result in results:
                    result["repeat_index"] = rep
                    result["repeat_total"] = args.repeat
                    path = save_result(result, args.out)
                    log.info("repeat %d result written to %s", rep, path)
            sweeps.append(results)
        if args.repeat == 1:
            for result in sweeps[0]:
                path = save_result(result, args.out)
                log.info("result written to %s", path)
                print(result)
            return 0
        gears = []
        for gear_index in range(len(sweeps[0])):
            gear_runs = [sweeps[rep][gear_index] for rep in range(args.repeat)]
            summary = summarize_repeats(gear_runs, args.spread_threshold)
            first = gear_runs[0]
            gears.append({
                "sweep_index": gear_index,
                "k": first.get("k"),
                "index_params": first.get("index_params", {}),
                "search_params": first.get("search_params", {}),
                **summary,
            })
            log.info("gear %d verdict=%s worst_spread=%.3f",
                     gear_index, summary["verdict"], summary["worst_spread"])
        doc = {
            "summary": "repeat-median-sweep",
            "backend": sweeps[0][0]["backend"],
            "dataset": args.dataset,
            "repeats": args.repeat,
            "threshold": args.spread_threshold,
            "smoke": any(r.get("smoke") for s in sweeps for r in s),
            "verdict": _worst_verdict(g["verdict"] for g in gears),
            "gears": gears,
            "runs": sweeps,
        }
        path = _save_summary(doc, args.out)
        log.info("repeat summary written to %s", path)
        print(json.dumps({k: doc[k] for k in (
            "summary", "backend", "dataset", "repeats", "verdict")}, indent=2))
        for gear in gears:
            print(f"gear {gear['sweep_index']}: verdict={gear['verdict']} "
                  f"worst_spread={gear['worst_spread']:.3f} "
                  f"median={gear['median']}")
        return 0 if doc["verdict"] in ("usable", "smoke-only") else 2
    results_single: list[dict] = []
    for rep in range(args.repeat):
        backend = make_backend(args.backend, args.work_root, _backend_kwargs(args))
        try:
            result = run(
                backend,
                args.dataset,
                args.data_root,
                k=args.k,
                max_queries=args.max_queries,
                max_train=args.max_train,
                insert_batch=args.insert_batch,
                warmup=args.warmup,
                drop_old=drop_old,
                bulk_load=args.bulk_load,
            )
        finally:
            close = getattr(backend, "close", None)
            if close:
                close()
        if args.repeat > 1:
            result["repeat_index"] = rep
            result["repeat_total"] = args.repeat
            path = save_result(result, args.out)
            log.info("repeat %d result written to %s", rep, path)
        results_single.append(result)
    if args.repeat == 1:
        path = save_result(results_single[0], args.out)
        log.info("result written to %s", path)
        print(results_single[0])
        return 0
    summary = summarize_repeats(results_single, args.spread_threshold)
    first = results_single[0]
    doc = {
        "summary": "repeat-median",
        "backend": first["backend"],
        "dataset": args.dataset,
        "k": first.get("k"),
        "index_params": first.get("index_params", {}),
        "search_params": first.get("search_params", {}),
        "repeats": args.repeat,
        "threshold": args.spread_threshold,
        "smoke": any(r.get("smoke") for r in results_single),
        **summary,
        "verdict": summary["verdict"],
        "runs": results_single,
    }
    path = _save_summary(doc, args.out)
    log.info("repeat summary written to %s", path)
    print(json.dumps({k: doc[k] for k in (
        "summary", "backend", "dataset", "repeats", "verdict",
        "median", "spread", "worst_spread")}, indent=2))
    return 0 if doc["verdict"] in ("usable", "smoke-only") else 2


def _worst_verdict(verdicts) -> str:
    order = {"usable": 0, "smoke-only": 1, "unusable-mixed": 2, "unusable-spread": 3}
    ranked = sorted(verdicts, key=lambda v: order.get(v, 9))
    return ranked[-1] if ranked else "usable"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vec_bench", description=__doc__)
    parser.add_argument("--data-root", type=pathlib.Path, default=DEFAULT_DATA_ROOT,
                        help="dataset cache root (default %(default)s)")
    parser.add_argument("--work-root", type=pathlib.Path,
                        default=pathlib.Path("/tmp/vec-bench/work"),
                        help="scratch root for engine data dirs (default %(default)s)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="download dataset files from the OSS mirror")
    p_dl.add_argument("--dataset", nargs="+", default=["cohere_small_100k"],
                      help="dataset names (default: cohere_small_100k)")
    p_dl.set_defaults(func=cmd_download)

    p_run = sub.add_parser("run", help="run one backend on one dataset")
    p_run.add_argument("--backend", required=True, choices=BACKEND_NAMES)
    p_run.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    p_run.add_argument("-k", type=int, default=100)
    p_run.add_argument("--max-queries", type=int, default=None,
                       help="limit number of test queries (default: all)")
    p_run.add_argument("--max-train", type=int, default=None,
                       help="limit number of train rows (subset smoke, default: all); "
                            "subset recall is not comparable to full runs")
    p_run.add_argument("--insert-batch", type=int, default=1000)
    p_run.add_argument("--warmup", type=int, default=50)
    p_run.add_argument("--keep", action="store_true",
                       help="reuse existing engine data dir instead of dropping it")
    p_run.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    p_run.add_argument("--dsn", default=None,
                       help="pgvector only: connection string, e.g. postgresql://u:p@host/db")
    p_run.add_argument("--qdrant-url", default=None,
                       help="qdrant only: server URL (default: local embedded mode), "
                            "e.g. http://127.0.0.1:16333")
    p_run.add_argument("--index-params", default=None,
                       help="backend-specific build parameters as a JSON object, "
                            "e.g. '{\"m\": 32, \"ef_construct\": 200}'")
    p_run.add_argument("--search-params", default=None,
                       help="backend-specific query parameters as a JSON object, "
                            "e.g. '{\"ef_search\": 128}'")
    p_run.add_argument("--sweep-search-params", default=None,
                       help="insert once then time each query config: a JSON array of "
                            "search-params objects, e.g. '[{}, {\"ef_search\": 128}]'")
    p_run.add_argument("--sweep-preset", default=None, choices=["anchor"],
                       help="named sweep shortcut: 'anchor' runs the ANCHOR_EF_SWEEP "
                            "recall ladder (32/48/64/96/128) with the backend's own "
                            "ef knob; mutually exclusive with --sweep-search-params")
    p_run.add_argument("--bulk-load", action="store_true",
                       help="simvec only: suppress background maintenance during inserts, "
                            "then build once (insert timing excludes the build)")
    p_run.add_argument("--repeat", type=int, default=1,
                       help="back-to-back repeats of the same config (default 1). "
                            "With N>1 the median is reported and a relative spread "
                            "above --spread-threshold marks the conclusion unusable; "
                            "repeats always start from a fresh dir")
    p_run.add_argument("--spread-threshold", type=float,
                       default=REPEAT_SPREAD_THRESHOLD,
                       help="relative spread (max-min)/median above which a repeated "
                            "conclusion is unusable (default %(default)s)")
    p_run.set_defaults(func=cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
