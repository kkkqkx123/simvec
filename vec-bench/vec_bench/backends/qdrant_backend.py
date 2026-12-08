"""Qdrant backend: local embedded mode by default, server mode with `url`.

Local mode mirrors VectorDBBench's qdrant_local client: index disabled during
bulk insert, then rebuilt. Server mode reuses the same parameter surface;
point it at a scratch server (or a scratch collection) and clean up afterwards.
"""

import pathlib
import time

import numpy as np

from .base import Backend

QDRANT_BATCH = 100
_WAIT_SECONDS = 5


class QdrantBackend(Backend):
    name = "qdrant"

    def __init__(
        self,
        workdir: pathlib.Path,
        collection: str = "bench",
        url: str | None = None,
        index_params: dict | None = None,
        search_params: dict | None = None,
        **kwargs,
    ):
        self._workdir = workdir
        self._collection = collection
        self._url = url
        self._index_params = dict(index_params or {})
        self._search_params = dict(search_params or {})
        self._client = None

    def params(self) -> dict:
        return {
            "mode": "server" if self._url else "local",
            "index": dict(self._index_params),
            "search": {"hnsw_ef": 256, **self._search_params},
        }

    def data_dir(self):
        # Server mode stores data remotely; the local scratch dir says nothing.
        return None if self._url else self._workdir

    def set_search_params(self, params: dict) -> None:
        self._search_params = dict(params or {})

    def setup(self, dim: int, metric: str, drop_old: bool) -> None:
        from qdrant_client import QdrantClient, models

        self._models = models
        if self._url:
            self._client = QdrantClient(url=self._url)
        else:
            self._client = QdrantClient(path=str(self._workdir))
        if drop_old and self._client.collection_exists(self._collection):
            self._client.delete_collection(self._collection)
        if not self._client.collection_exists(self._collection):
            distance = (
                models.Distance.COSINE
                if metric == "cosine"
                else models.Distance.EUCLID
                if metric == "l2"
                else models.Distance.DOT
            )
            hnsw_kwargs = {
                k: self._index_params[k]
                for k in ("m", "ef_construct", "on_disk")
                if k in self._index_params
            }
            self._client.create_collection(
                self._collection,
                vectors_config=models.VectorParams(size=dim, distance=distance),
                hnsw_config=models.HnswConfigDiff(**hnsw_kwargs),
            )
        # speed up bulk load: no HNSW updates while inserting
        self._client.update_collection(
            self._collection,
            optimizer_config=models.OptimizersConfigDiff(indexing_threshold=0),
        )

    def insert(self, ids: list[int], vectors: np.ndarray) -> int:
        inserted = 0
        for offset in range(0, len(ids), QDRANT_BATCH):
            batch_ids = ids[offset : offset + QDRANT_BATCH]
            batch_vecs = vectors[offset : offset + QDRANT_BATCH]
            self._client.upsert(
                collection_name=self._collection,
                wait=True,
                points=self._models.Batch(
                    ids=[int(i) for i in batch_ids],
                    vectors=batch_vecs.tolist(),
                    payloads=[{} for _ in batch_ids],
                ),
            )
            inserted += len(batch_ids)
        return inserted

    def optimize(self) -> None:
        from qdrant_client.http.models import CollectionStatus

        self._client.update_collection(
            self._collection,
            optimizer_config=self._models.OptimizersConfigDiff(indexing_threshold=100),
        )
        while True:
            info = self._client.get_collection(self._collection)
            if info.status == CollectionStatus.GREEN:
                return
            time.sleep(_WAIT_SECONDS)

    def search(self, query: np.ndarray, k: int) -> list[int]:
        res = self._client.query_points(
            collection_name=self._collection,
            query=query.tolist(),
            limit=k,
            search_params=self._models.SearchParams(
                hnsw_ef=self._search_params.get("hnsw_ef", 256),
                # Exact mode (qdrant exact scan) for flat-vs-flat checks:
                # only honored when explicitly requested, default off.
                exact=bool(self._search_params.get("exact", False)),
            ),
        ).points
        return [int(p.id) for p in res]

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
