"""pgvector backend over psycopg (server must already have the vector ext)."""

import numpy as np
from pgvector import Vector

from .base import Backend

_OP = {"cosine": "<=>", "l2": "<->", "ip": "<#>"}
_OPS_CLASS = {
    "cosine": "vector_cosine_ops",
    "l2": "vector_l2_ops",
    "ip": "vector_ip_ops",
}


class PgvectorBackend(Backend):
    name = "pgvector"

    def __init__(
        self,
        dsn: str,
        table_name: str = "bench",
        index_params: dict | None = None,
        search_params: dict | None = None,
        **kwargs,
    ):
        self._dsn = dsn
        self._table = table_name
        self._index_params = dict(index_params or {})
        self._search_params = dict(search_params or {})
        self._conn = None
        self._cur = None
        self._dim = 0
        self._metric = "cosine"
        self._applied_session: dict = {}

    def params(self) -> dict:
        index = dict(self._index_params) or {"type": "hnsw"}
        index.setdefault("type", "hnsw")
        search = {"ef_search": 256, **self._search_params}
        return {"index": index, "search": search}

    def setup(self, dim: int, metric: str, drop_old: bool) -> None:
        import psycopg
        from pgvector.psycopg import register_vector

        self._dim = dim
        self._metric = metric
        self._conn = psycopg.connect(self._dsn, autocommit=True)
        with self._conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        # Register before creating the working cursor: COPY resolves column
        # types through the cursor's adapter snapshot.
        register_vector(self._conn)
        self._cur = self._conn.cursor()
        if drop_old:
            self._cur.execute(f"DROP TABLE IF EXISTS {self._table}")
        self._cur.execute(f"DROP TABLE IF EXISTS {self._table}_new")
        # load into a scratch table, swapped in optimize() after indexing
        self._cur.execute(
            f"CREATE TABLE {self._table}_new (id bigint PRIMARY KEY, vec vector({dim}))"
        )

    def insert(self, ids: list[int], vectors: np.ndarray) -> int:
        # Binary COPY with explicit column types: psycopg registers dumpers
        # for Vector/ndarray only, a bare list would go out as an ARRAY literal.
        with self._cur.copy(
            f"COPY {self._table}_new (id, vec) FROM STDIN WITH (FORMAT BINARY)"
        ) as copy:
            copy.set_types(["bigint", "vector"])
            for i, row in zip(ids, vectors):
                copy.write_row((int(i), Vector(row)))
        return len(ids)

    def optimize(self) -> None:
        index_params = dict(self._index_params)
        kind = index_params.pop("type", "hnsw")
        # Build-time session knobs (not index options): larger maintenance
        # memory and parallel workers speed up HNSW/IVFFlat creation.
        if "maintenance_work_mem" in index_params:
            self._cur.execute(
                f"SET maintenance_work_mem = '{index_params.pop('maintenance_work_mem')}'"
            )
        if "max_parallel_maintenance_workers" in index_params:
            self._cur.execute(
                "SET max_parallel_maintenance_workers = "
                f"{int(index_params.pop('max_parallel_maintenance_workers'))}"
            )
        if kind == "hnsw":
            options = ", ".join(
                f"{k} = {index_params[k]}" for k in ("m", "ef_construction")
                if k in index_params
            )
            with_clause = f" WITH ({options})" if options else ""
            self._cur.execute(
                f"CREATE INDEX ON {self._table}_new USING hnsw "
                f"(vec {_OPS_CLASS[self._metric]}){with_clause}"
            )
        elif kind == "ivfflat":
            options = ", ".join(
                f"{k} = {index_params[k]}" for k in ("lists",)
                if k in index_params
            )
            with_clause = f" WITH ({options})" if options else ""
            self._cur.execute(
                f"CREATE INDEX ON {self._table}_new USING ivfflat "
                f"(vec {_OPS_CLASS[self._metric]}){with_clause}"
            )
        else:
            raise ValueError(f"unknown pgvector index type {kind!r} (want hnsw/ivfflat)")
        self._cur.execute(f"ANALYZE {self._table}_new")
        self._cur.execute(
            f"ALTER TABLE {self._table}_new RENAME TO {self._table}"
        )
        self._applied_session = {}
        self._apply_session_params(force=True)

    def set_search_params(self, params: dict) -> None:
        self._search_params = dict(params or {})
        self._applied_session = {}

    def _apply_session_params(self, force: bool = False) -> None:
        """Push query-time knobs; SETs are reissued only when changed so the
        timed search path pays no extra round trip per query."""
        index_params = self._index_params
        wanted = {
            "hnsw.ef_search": self._search_params.get("ef_search", 256),
            "ivfflat.probes": index_params.get("probes", 1),
        }
        for setting, value in wanted.items():
            if force or self._applied_session.get(setting) != value:
                self._cur.execute(f"SET {setting} = {int(value)}")
                self._applied_session[setting] = value

    def search(self, query: np.ndarray, k: int) -> list[int]:
        self._apply_session_params()
        self._cur.execute(
            f"SELECT id FROM {self._table} ORDER BY vec {_OP[self._metric]} %s LIMIT %s",
            (Vector(query), k),
        )
        return [int(r[0]) for r in self._cur.fetchall()]

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
            self._cur = None
