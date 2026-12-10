"""simvec backend: drives the local engine through the Python binding."""

import pathlib
import shutil

import numpy as np

from .base import Backend, simvec_distance


class SimvecBackend(Backend):
    name = "simvec"

    def __init__(
        self,
        workdir: pathlib.Path,
        collection: str = "bench",
        index_params: dict | None = None,
        search_params: dict | None = None,
        **kwargs,
    ):
        import simvec  # provided by bindings/python (SIMVEC_LIB / installed package)

        self._simvec = simvec
        self._workdir = workdir
        self._collection = collection
        self._index_params = dict(index_params or {})
        self._search_params = dict(search_params or {})
        self._engine = None

    def resolve_channel(self) -> str:
        """Effective result channel for the current search params.

        `packed` (binary buffer) is the default: ids/scores and optionally
        vectors arrive without JSON. `json-vector` is the `search_vector`
        JSON path (kept for payload echo and as the explicit JSON control
        gear via `{"channel": "json"}`); `json-generic` is the generic
        `search` path, the only one expressing `ef_search`/`nprobe`.
        Recorded into result JSON so the channel morphology stays comparable.
        """
        params = self._search_params or {}
        if params.get("ef_search") is not None or params.get("nprobe") is not None:
            return "json-generic"
        if params.get("with_payload", False):
            return "json-vector"
        if params.get("channel", "packed") == "json":
            return "json-vector"
        return "packed"

    def params(self) -> dict:
        index = dict(self._index_params) or {"type": "hnsw"}
        index.setdefault("type", "hnsw")
        search = dict(self._search_params)
        search["channel"] = self.resolve_channel()
        return {
            "index": index,
            "search": search,
            "bulk_load": bool(getattr(self, "_bulk_load", False)),
        }

    def set_bulk_loading(self, enabled: bool) -> None:
        self._bulk_load = bool(enabled)
        setter = getattr(self._engine, "set_bulk_loading", None)
        if setter is not None and self._engine is not None:
            setter(self._collection, bool(enabled))

    def data_dir(self):
        return self._workdir

    def set_search_params(self, params: dict) -> None:
        self._search_params = dict(params or {})

    def resolve_k(self, k: int) -> int:
        """Effective k after the sweep `k` override (defaults to the runner k)."""
        try:
            return int((self._search_params or {}).get("k", k))
        except (TypeError, ValueError):
            return k

    def setup(self, dim: int, metric: str, drop_old: bool) -> None:
        if self._workdir.exists():
            if drop_old:
                shutil.rmtree(self._workdir)
            else:
                raise RuntimeError(f"data dir {self._workdir} exists; pass drop_old")
        self._engine = self._simvec.Engine(str(self._workdir))
        self._engine.create_collection(
            self._collection,
            {
                "vector_size": dim,
                "distance": simvec_distance(metric),
                "index": self._build_index(dim),
                **self._build_quantization(),
            },
        )

    def _build_index(self, dim: int):
        """Assemble the `index` config value from full defaults + overrides.

        The HNSW/IVF structs have required fields with no serde defaults
        (mirrors `Default for HnswConfig/IvfConfig` in
        `src/types/config/index.rs`), so a partial JSON object would fail
        parsing; overlay user keys onto explicit full defaults instead.
        """
        index_params = dict(self._index_params)
        kind = index_params.pop("type", "hnsw")
        quantization = index_params.pop("quantization", None)
        self._quantization = quantization
        if kind == "flat":
            if index_params:
                raise ValueError(f"flat takes no parameters, got {sorted(index_params)}")
            return "Flat"
        if kind == "hnsw":
            cfg = {
                "m": 16,
                "ef_construct": 100,
                "full_scan_threshold": None,
                "max_indexing_threads": None,
                "on_disk": None,
                "payload_m": None,
                "ef_search": 40,
                "stale_rebuild_ratio": None,
                "iterative_max_rounds": None,
                "max_scan_tuples": None,
            }
            cfg.update(index_params)
            return {"Hnsw": cfg}
        if kind == "ivf":
            cfg = {
                "lists": None,
                "min_build_points": 100_000,
                "sample_limit": 65_536,
                "kmeans_max_iter": 64,
                "drift_threshold": 0.10,
                "drift_check_interval": 25_000,
                "default_nprobe": 8,
                "auto_promotion": False,
                "max_probes": None,
            }
            cfg.update(index_params)
            return {"Ivf": cfg}
        raise ValueError(f"unknown simvec index type {kind!r} (want hnsw/flat/ivf)")

    def _build_quantization(self) -> dict:
        if getattr(self, "_quantization", None) is None:
            return {}
        return {"quantization_config": self._quantization}

    def insert(self, ids: list[int], vectors: np.ndarray) -> int:
        raw = getattr(self._engine, "upsert_batch_raw", None)
        if raw is not None:
            raw(self._collection, [str(int(i)) for i in ids], vectors)
            return len(ids)
        points = [
            {"id": str(int(i)), "vector": row.tolist()}
            for i, row in zip(ids, vectors)
        ]
        self._engine.upsert_batch(self._collection, points)
        return len(points)

    def optimize(self) -> None:
        # build_index returns whether an index was built; drain first so the
        # WAL-pending points are all visible before asking for ANN.
        self._engine.drain_pending(self._collection)
        self._engine.build_index(self._collection)
        self._engine.drain_pending(self._collection)

    def search(self, query: np.ndarray, k: int) -> list[int]:
        # Orthogonal tail gears reuse the sweep caliber without new flags:
        # a sweep entry may override `k`/`with_payload`/`with_vector`/`channel`
        # so one insert can time k=10 vs k=100 and payload/vector on/off at the
        # same k (same dataset same k comparison). Defaults take k from the
        # runner with no payload/vector echo over the packed channel;
        # `{"channel": "json"}` keeps one JSON control gear.
        params = self._search_params or {}
        effective_k = int(params.get("k", k))
        with_payload = bool(params.get("with_payload", False))
        with_vector = bool(params.get("with_vector", False))
        ef_search = params.get("ef_search")
        nprobe = params.get("nprobe")
        if self.resolve_channel() == "packed":
            res = self._engine.search_vector_packed(
                self._collection, query, effective_k, with_vector=with_vector,
            )
            return [int(i) for i in res["ids"]]
        if ef_search is None and nprobe is None:
            hits = self._engine.search_vector(
                self._collection, query, effective_k,
                with_payload=with_payload, with_vector=with_vector,
            )
            return [int(h["id"]) for h in hits]
        q: dict = {
            "vectors": [{"space": "", "data": {"Dense": query.tolist()}}],
            "limit": effective_k,
            "with_payload": with_payload,
            "with_vector": with_vector,
            "search_mode": {"KNN": {"k": effective_k, "ef_search": ef_search}},
        }
        if nprobe is not None:
            q["nprobe"] = nprobe
        return [int(h["id"]) for h in self._engine.search(self._collection, q)]

    def close(self) -> None:
        if self._engine is not None:
            self._engine.close()
            self._engine = None
