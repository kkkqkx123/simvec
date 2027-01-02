"""High-level engine wrapper over the simvec C API."""

import ctypes
import json

from . import _native
from . import errors

_lib = _native.lib()


def _encode_str(text):
    if text is None:
        return None
    if isinstance(text, str):
        return text.encode("utf-8")
    return text


def _encode_json(value):
    if value is None:
        return None
    return json.dumps(value).encode("utf-8")


def _take_string(out_param):
    # Read through the raw address: `.value` of a `c_char_p` would copy the
    # bytes first and freeing that copy would corrupt the heap.
    addr = ctypes.cast(out_param, ctypes.c_void_p).value
    if not addr:
        return ""
    try:
        return ctypes.string_at(addr).decode("utf-8")
    finally:
        _lib.simvec_free_string(addr)


def _take_json(out_param):
    return json.loads(_take_string(out_param))


_PACKED_MAGIC = 0x4B505653  # b"SVPK" little-endian
_PACKED_VERSION = 1
_PACKED_FLAG_VECTOR = 0x0001
_PACKED_HEADER_LEN = 40


def _crc32c_table():
    poly = 0x82F63B78
    table = [0] * 256
    for index in range(256):
        value = index
        for _ in range(8):
            value = ((value >> 1) ^ poly) if (value & 1) else (value >> 1)
        table[index] = value
    return table


_CRC32C_TABLE = _crc32c_table()


def _crc32c(body):
    crc = 0xFFFFFFFF
    table = _CRC32C_TABLE
    for byte in body:
        crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def _require_fn(name):
    fn = getattr(_lib, name, None)
    if fn is None:
        raise errors.SimvecError(
            f"{name} not found; rebuild libsimvec with matching checkout "
            "(cargo build --features c_api) and set SIMVEC_LIB"
        )
    return fn


def _parse_packed(raw):
    """Decode a packed search buffer (no numpy required)."""
    import struct

    if len(raw) < _PACKED_HEADER_LEN:
        raise errors.SimvecError("packed buffer shorter than header")
    magic, version, flags, total, count, dim, crc, _reserved = struct.unpack(
        "<IHHQQQII", raw[:_PACKED_HEADER_LEN]
    )
    if magic != _PACKED_MAGIC:
        raise errors.SimvecError("packed buffer has bad magic")
    if version != _PACKED_VERSION:
        raise errors.SimvecError("unsupported packed buffer version")
    if total != len(raw):
        raise errors.SimvecError("packed buffer length mismatch")
    if _crc32c(raw[_PACKED_HEADER_LEN:]) != crc:
        raise errors.SimvecError("packed buffer checksum mismatch")
    off = _PACKED_HEADER_LEN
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
        raise errors.SimvecError("packed buffer has trailing bytes")
    return {"ids": ids, "scores": scores, "vectors": vectors, "dim": dim}


def _check(code, handle=None):
    if code == errors.SIMVEC_OK:
        return
    message = ""
    if handle is not None:
        out = ctypes.c_void_p()
        if _lib.simvec_last_error(handle, ctypes.byref(out)) == errors.SIMVEC_OK:
            message = _take_string(out)
    errors.raise_for_code(code, message)


def _vector_array(vector):
    try:
        import numpy as np

        flat = np.ascontiguousarray(vector, dtype=np.float32).ravel()
        return flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), flat.size
    except ImportError:
        items = [float(v) for v in vector]
        array = (ctypes.c_float * len(items))(*items)
        return array, len(items)


class Engine:
    """Owner of one native engine handle rooted at a directory."""

    def __init__(self, path, storage=None):
        """Open the engine at ``path``.

        ``storage`` optionally carries engine-level ``StorageConfig``
        overrides as a dict (partial, merged over the defaults in native
        code) or a JSON string: for example
        ``{"memory_budget_bytes": 1 << 30, "max_query_limit": 1000}``.
        """
        handle = ctypes.c_void_p()
        if storage is None:
            code = _lib.simvec_open(_encode_str(str(path)), ctypes.byref(handle))
        else:
            payload = storage if isinstance(storage, str) else json.dumps(storage)
            code = _lib.simvec_open_with_storage_json(
                _encode_str(str(path)), _encode_str(payload), ctypes.byref(handle)
            )
        if code != errors.SIMVEC_OK:
            raw = _lib.simvec_last_error_text()
            message = _take_string(raw)
            errors.raise_for_code(code, message)
        self._handle = handle

    def close(self):
        """Close the engine; safe to call more than once."""
        if self._handle is not None:
            _lib.simvec_close(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, * _exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def health(self):
        """Return the engine health snapshot as a dict."""
        out = ctypes.c_void_p()
        _check(_lib.simvec_health(self._handle, ctypes.byref(out)), self._handle)
        return _take_json(out)

    def engine_info(self):
        """Return engine identity and capability information as a dict."""
        out = ctypes.c_void_p()
        _check(_lib.simvec_engine_info(self._handle, ctypes.byref(out)), self._handle)
        return _take_json(out)

    # -- collections --

    def create_collection(self, name, config=None):
        _check(
            _lib.simvec_create_collection(
                self._handle, _encode_str(name), _encode_json(config)
            ),
            self._handle,
        )

    def delete_collection(self, name):
        _check(_lib.simvec_delete_collection(self._handle, _encode_str(name)), self._handle)

    def collection_exists(self, name):
        out = ctypes.c_int()
        _check(
            _lib.simvec_collection_exists(self._handle, _encode_str(name), ctypes.byref(out)),
            self._handle,
        )
        return bool(out.value)

    def list_collections(self):
        out = ctypes.c_void_p()
        _check(_lib.simvec_list_collections(self._handle, ctypes.byref(out)), self._handle)
        return _take_json(out)

    def collection_info(self, name):
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_collection_info(self._handle, _encode_str(name), ctypes.byref(out)),
            self._handle,
        )
        return _take_json(out)

    def collection_config(self, name):
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_collection_config(self._handle, _encode_str(name), ctypes.byref(out)),
            self._handle,
        )
        return _take_json(out)

    def update_index_and_quantization(self, collection, config):
        _check(
            _lib.simvec_update_index_and_quantization(
                self._handle, _encode_str(collection), _encode_json(config)
            ),
            self._handle,
        )

    # -- writes --

    @property
    def last_code(self):
        """Most recent status code recorded on the native handle."""
        if self._handle is None:
            return errors.SIMVEC_MISUSE
        return _lib.simvec_errcode(self._handle)

    @property
    def last_message(self):
        """Most recent error text recorded on the native handle."""
        if self._handle is None:
            return "engine is closed"
        out = ctypes.c_void_p()
        if _lib.simvec_last_error(self._handle, ctypes.byref(out)) != errors.SIMVEC_OK:
            return ""
        return _take_string(out)

    def upsert(self, collection, point_id, vector, payload=None):
        data, size = _vector_array(vector)
        _check(
            _lib.simvec_upsert(
                self._handle,
                _encode_str(collection),
                _encode_str(str(point_id)),
                data,
                size,
                _encode_json(payload),
            ),
            self._handle,
        )

    def upsert_batch(self, collection, points):
        _check(
            _lib.simvec_upsert_batch(
                self._handle, _encode_str(collection), _encode_json(points)
            ),
            self._handle,
        )

    def upsert_batch_raw(self, collection, ids, vectors):
        ids = list(ids)
        try:
            import numpy as np
        except ImportError:
            rows = list(vectors)
            if rows and hasattr(rows[0], "__iter__") and not isinstance(rows[0], (str, bytes)):
                width = len(rows[0])
                for row in rows:
                    if len(row) != width:
                        raise ValueError("vectors rows must share one non-zero dim")
                flat = [float(v) for row in rows for v in row]
                dim = width
            else:
                flat = [float(v) for v in rows]
                dim = len(flat) if len(ids) <= 1 else 0
        else:
            flat = np.ascontiguousarray(vectors, dtype=np.float32)
            if flat.ndim == 1:
                dim = int(flat.size) if len(ids) <= 1 else 0
                flat = flat.ravel()
            elif flat.ndim == 2:
                dim = int(flat.shape[1])
                flat = flat.ravel()
            else:
                raise ValueError("vectors must be a 1D or 2D float array")
        if dim == 0 and len(ids) > 0:
            raise ValueError("vectors must be a 2D float array with non-zero dim")
        data, size = _vector_array(flat)
        _check(
            _require_fn("simvec_upsert_batch_raw")(
                self._handle,
                _encode_str(collection),
                _encode_json([str(i) for i in ids]),
                data,
                size,
                dim,
            ),
            self._handle,
        )

    def update_named_vectors(self, collection, point_id, vectors):
        _check(
            _require_fn("simvec_update_named_vectors")(
                self._handle,
                _encode_str(collection),
                _encode_str(str(point_id)),
                _encode_json(vectors),
            ),
            self._handle,
        )

    def search_named(self, collection, space, data, limit, **kwargs):
        query = {"vectors": [{"space": space, "data": data}], "limit": limit}
        query.update(kwargs)
        return self.search(collection, query)

    def search_sparse(self, collection, indices, values, limit, **kwargs):
        query = {
            "vectors": [{"space": "", "data": {"Sparse": {"indices": indices, "values": values}}}],
            "limit": limit,
        }
        query.update(kwargs)
        return self.search(collection, query)

    def delete(self, collection, point_id):
        _check(
            _lib.simvec_delete(self._handle, _encode_str(collection), _encode_str(str(point_id))),
            self._handle,
        )

    def delete_batch(self, collection, point_ids):
        _check(
            _lib.simvec_delete_batch(
                self._handle, _encode_str(collection), _encode_json([str(i) for i in point_ids])
            ),
            self._handle,
        )

    def delete_by_filter(self, collection, query_filter):
        out = ctypes.c_uint64()
        _check(
            _lib.simvec_delete_by_filter(
                self._handle,
                _encode_str(collection),
                _encode_json(query_filter),
                ctypes.byref(out),
            ),
            self._handle,
        )
        return out.value

    def set_payload(self, collection, point_id, payload):
        _check(
            _lib.simvec_set_payload(
                self._handle,
                _encode_str(collection),
                _encode_str(str(point_id)),
                _encode_json(payload),
            ),
            self._handle,
        )

    def merge_payload(self, collection, point_id, fields):
        _check(
            _lib.simvec_merge_payload(
                self._handle,
                _encode_str(collection),
                _encode_str(str(point_id)),
                _encode_json(fields),
            ),
            self._handle,
        )

    def delete_payload_keys(self, collection, point_id, keys):
        _check(
            _lib.simvec_delete_payload_keys(
                self._handle,
                _encode_str(collection),
                _encode_str(str(point_id)),
                _encode_json(list(keys)),
            ),
            self._handle,
        )

    def set_payload_field(self, collection, point_id, key, value):
        _check(
            _lib.simvec_set_payload_field(
                self._handle,
                _encode_str(collection),
                _encode_str(str(point_id)),
                _encode_str(key),
                _encode_json(value),
            ),
            self._handle,
        )

    def apply_txn(self, ops):
        _check(
            _lib.simvec_apply_txn(self._handle, _encode_json(ops)),
            self._handle,
        )

    def create_payload_index(self, collection, field, schema):
        _check(
            _lib.simvec_create_payload_index(
                self._handle, _encode_str(collection), _encode_str(field), _encode_str(schema)
            ),
            self._handle,
        )

    def delete_payload_index(self, collection, field):
        out = ctypes.c_int()
        _check(
            _lib.simvec_delete_payload_index(
                self._handle, _encode_str(collection), _encode_str(field), ctypes.byref(out)
            ),
            self._handle,
        )
        return bool(out.value)

    def list_payload_indexes(self, collection):
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_list_payload_indexes(self._handle, _encode_str(collection), ctypes.byref(out)),
            self._handle,
        )
        return _take_json(out)

    # -- reads --

    def search(self, collection, query):
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_search(
                self._handle, _encode_str(collection), _encode_json(query), ctypes.byref(out)
            ),
            self._handle,
        )
        return _take_json(out)

    def search_vector(self, collection, vector, limit, query_filter=None,
                      score_threshold=-1.0, with_payload=True, with_vector=False):
        """Nearest-neighbor search over a raw float vector.

        ``with_payload`` defaults to ``True`` for compatibility and is frozen;
        pass it explicitly. The hot path is ``with_payload=False`` plus
        ``with_vector=False`` (ids and scores only, minimal result JSON).
        When vectors are needed, prefer fetching ids first and reading back
        only the hits actually consumed instead of echoing every candidate;
        when vectors for many hits are needed at once, prefer
        `search_vector_packed` (one binary buffer) over `with_vector=True`
        JSON echo.
        """
        data, size = _vector_array(vector)
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_search_vector(
                self._handle,
                _encode_str(collection),
                data,
                size,
                limit,
                _encode_json(query_filter),
                score_threshold,
                int(bool(with_payload)),
                int(bool(with_vector)),
                ctypes.byref(out),
            ),
            self._handle,
        )
        return _take_json(out)

    def search_vector_ex(self, collection, vector, limit=10, offset=0,
                         has_score_threshold=False, score_threshold=0.0,
                         max_results=0, with_payload=True, with_vector=False,
                         query_filter=None):
        """Extended vector search with explicit threshold/offset/Range knobs.

        ``has_score_threshold`` is authoritative: when false, ``score_threshold``
        is ignored entirely (so negative bounds in Dot/Manhattan are expressible).
        ``max_results > 0`` enables a Range cap.
        """
        data, size = _vector_array(vector)
        opts = _native.SearchOptions(
            ctypes.sizeof(_native.SearchOptions),  # struct_size
            1,                                     # abi_version
            int(limit), int(offset),
            int(bool(has_score_threshold)), float(score_threshold),
            int(max_results), int(bool(with_payload)), int(bool(with_vector)),
        )
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_search_vector_ex(
                self._handle,
                _encode_str(collection),
                data,
                size,
                ctypes.byref(opts),
                _encode_json(query_filter),
                ctypes.byref(out),
            ),
            self._handle,
        )
        return _take_json(out)

    def search_vector_packed(self, collection, vector, limit=10, query_filter=None,
                               score_threshold=-1.0, with_vector=False):
        """Nearest-neighbor search returning the packed binary channel.

        Legacy parameter set: a non-negative ``score_threshold`` enables the
        threshold and ``offset`` / ``max_results`` stay at zero. Use
        ``search_vector_packed_ex`` for explicit thresholds, offsets and Range
        caps. Payload echo is rejected: callers needing payloads use `search`.
        Returns a dict with `ids`, `scores`, `vectors` (or None) and `dim`.
        """
        data, size = _vector_array(vector)
        opts = _native.SearchOptions(
            ctypes.sizeof(_native.SearchOptions),  # struct_size
            1,                                     # abi_version
            int(limit), 0,
            int(score_threshold >= 0.0), float(score_threshold),
            0, 0, int(bool(with_vector)),
        )
        out = ctypes.c_void_p()
        out_len = ctypes.c_size_t()
        _check(
            _require_fn("simvec_search_packed")(
                self._handle,
                _encode_str(collection),
                data,
                size,
                ctypes.byref(opts),
                _encode_json(query_filter),
                ctypes.byref(out),
                ctypes.byref(out_len),
            ),
            self._handle,
        )
        addr, length = out.value, out_len.value
        try:
            raw = ctypes.string_at(addr, length)
        finally:
            _require_fn("simvec_free_buffer")(addr, length)
        return _parse_packed(raw)

    def search_vector_packed_ex(self, collection, vector, limit=10, offset=0,
                                has_score_threshold=False, score_threshold=0.0,
                                max_results=0, with_vector=False,
                                query_filter=None):
        """Packed binary search with the same controls as search_vector_ex.

        ``has_score_threshold`` is authoritative, so negative bounds in
        Dot/Manhattan collections are expressible. Payloads are never echoed
        by the packed channel.
        """
        data, size = _vector_array(vector)
        opts = _native.SearchOptions(
            ctypes.sizeof(_native.SearchOptions),
            1,
            int(limit), int(offset),
            int(bool(has_score_threshold)), float(score_threshold),
            int(max_results), 0, int(bool(with_vector)),
        )
        out = ctypes.c_void_p()
        out_len = ctypes.c_size_t()
        _check(
            _require_fn("simvec_search_packed")(
                self._handle,
                _encode_str(collection),
                data,
                size,
                ctypes.byref(opts),
                _encode_json(query_filter),
                ctypes.byref(out),
                ctypes.byref(out_len),
            ),
            self._handle,
        )
        addr, length = out.value, out_len.value
        try:
            raw = ctypes.string_at(addr, length)
        finally:
            _require_fn("simvec_free_buffer")(addr, length)
        return _parse_packed(raw)

    def get(self, collection, point_id):
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_get(
                self._handle, _encode_str(collection), _encode_str(str(point_id)), ctypes.byref(out)
            ),
            self._handle,
        )
        return _take_json(out)

    def count(self, collection):
        out = ctypes.c_uint64()
        _check(
            _lib.simvec_count(self._handle, _encode_str(collection), ctypes.byref(out)),
            self._handle,
        )
        return out.value

    def count_by_filter(self, collection, query_filter):
        out = ctypes.c_uint64()
        _check(
            _lib.simvec_count_by_filter(
                self._handle,
                _encode_str(collection),
                _encode_json(query_filter),
                ctypes.byref(out),
            ),
            self._handle,
        )
        return out.value

    def scroll(self, collection, limit, offset=None, with_payload=True, with_vector=False):
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_scroll(
                self._handle,
                _encode_str(collection),
                limit,
                _encode_str(offset) if offset is not None else None,
                int(bool(with_payload)),
                int(bool(with_vector)),
                ctypes.byref(out),
            ),
            self._handle,
        )
        return _take_json(out)

    def scroll_by_filter(self, collection, query_filter, limit, offset=None,
                         with_payload=True, with_vector=False):
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_scroll_by_filter(
                self._handle,
                _encode_str(collection),
                limit,
                _encode_str(offset) if offset is not None else None,
                _encode_json(query_filter),
                int(bool(with_payload)),
                int(bool(with_vector)),
                ctypes.byref(out),
            ),
            self._handle,
        )
        return _take_json(out)

    # -- maintenance --

    def build_index(self, collection):
        out = ctypes.c_int()
        _check(
            _lib.simvec_build_index(
                self._handle, _encode_str(collection), ctypes.byref(out)
            ),
            self._handle,
        )
        return bool(out.value)

    def build_quantization(self, collection):
        out = ctypes.c_int()
        _check(
            _lib.simvec_build_quantization(
                self._handle, _encode_str(collection), ctypes.byref(out)
            ),
            self._handle,
        )
        return bool(out.value)

    def has_index(self, collection):
        out = ctypes.c_int()
        _check(
            _lib.simvec_has_index(
                self._handle, _encode_str(collection), ctypes.byref(out)
            ),
            self._handle,
        )
        return bool(out.value)

    def has_quantization(self, collection):
        out = ctypes.c_int()
        _check(
            _lib.simvec_has_quantization(
                self._handle, _encode_str(collection), ctypes.byref(out)
            ),
            self._handle,
        )
        return bool(out.value)

    def drop_index(self, collection):
        _check(_lib.simvec_drop_index(self._handle, _encode_str(collection)), self._handle)

    def drop_published_index(self, collection):
        _check(
            _lib.simvec_drop_published_index(self._handle, _encode_str(collection)),
            self._handle,
        )

    def drain_pending(self, collection):
        _check(
            _lib.simvec_drain_pending(self._handle, _encode_str(collection)),
            self._handle,
        )

    def set_bulk_loading(self, collection, enabled):
        _check(
            _require_fn("simvec_set_bulk_loading")(
                self._handle, _encode_str(collection), int(bool(enabled))
            ),
            self._handle,
        )

    def compact(self, collection):
        out = ctypes.c_uint64()
        _check(
            _lib.simvec_compact(self._handle, _encode_str(collection), ctypes.byref(out)),
            self._handle,
        )
        return out.value

    def collection_metrics(self, collection):
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_collection_metrics(
                self._handle, _encode_str(collection), ctypes.byref(out)
            ),
            self._handle,
        )
        return _take_json(out)

    def maintenance_status(self, collection):
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_maintenance_status(
                self._handle, _encode_str(collection), ctypes.byref(out)
            ),
            self._handle,
        )
        return _take_json(out)

    def process_metrics(self):
        """Engine-level process gauges: window anchor, queue depth, page
        faults and root-filesystem disk usage (unix)."""
        out = ctypes.c_void_p()
        _check(_lib.simvec_process_metrics(self._handle, ctypes.byref(out)), self._handle)
        return _take_json(out)

    def collection_metrics_openmetrics(self, collection):
        """Render one collection's metrics as OpenMetrics text."""
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_collection_metrics_openmetrics(
                self._handle, _encode_str(collection), ctypes.byref(out)
            ),
            self._handle,
        )
        return _take_string(out)

    def process_metrics_openmetrics(self):
        """Render engine-level process metrics as OpenMetrics text."""
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_process_metrics_openmetrics(self._handle, ctypes.byref(out)),
            self._handle,
        )
        return _take_string(out)

    def reset_metrics(self, collection):
        """Zero a collection's operational metrics and restart its window."""
        _check(
            _lib.simvec_collection_reset_metrics(self._handle, _encode_str(collection)),
            self._handle,
        )

    def search_stats(self, collection, query):
        """Run one query and return its execution stats (path, probe
        counts, retries) without building result payloads."""
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_collection_search_stats(
                self._handle,
                _encode_str(collection),
                _encode_json(query),
                ctypes.byref(out),
            ),
            self._handle,
        )
        return _take_json(out)

    def run_maintenance_sweep(self):
        _check(_lib.simvec_run_maintenance_sweep(self._handle), self._handle)

    def promote_temp_collection(self, live, temp, backup_suffix):
        _check(
            _lib.simvec_promote_temp_collection(
                self._handle,
                _encode_str(live),
                _encode_str(temp),
                _encode_str(backup_suffix),
            ),
            self._handle,
        )

    def restore_promote_backup(self, live):
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_restore_promote_backup(
                self._handle, _encode_str(live), ctypes.byref(out)
            ),
            self._handle,
        )
        return _take_json(out)

    def list_temp_collections(self):
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_list_temp_collections(self._handle, ctypes.byref(out)),
            self._handle,
        )
        return _take_json(out)

    def list_old_backups(self, live):
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_list_old_backups(
                self._handle, _encode_str(live), ctypes.byref(out)
            ),
            self._handle,
        )
        return _take_json(out)

    def snapshot_collection(self, collection, dest):
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_snapshot_collection(
                self._handle, _encode_str(collection), _encode_str(dest), ctypes.byref(out)
            ),
            self._handle,
        )
        return _take_json(out)

    def snapshot_collection_incremental(self, collection, base, dest):
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_snapshot_collection_incremental(
                self._handle,
                _encode_str(collection),
                _encode_str(base),
                _encode_str(dest),
                ctypes.byref(out),
            ),
            self._handle,
        )
        return _take_json(out)

    def verify_snapshot(self, src):
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_verify_snapshot(self._handle, _encode_str(src), ctypes.byref(out)),
            self._handle,
        )
        return _take_json(out)

    def restore_snapshot(self, src, dest):
        _check(
            _lib.simvec_restore_snapshot(
                self._handle, _encode_str(src), _encode_str(dest)
            ),
            self._handle,
        )

    def set_default_hnsw_config(self, config):
        _check(
            _lib.simvec_set_default_hnsw_config(self._handle, _encode_json(config)),
            self._handle,
        )

    def get_default_hnsw_config(self):
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_get_default_hnsw_config(self._handle, ctypes.byref(out)),
            self._handle,
        )
        return _take_json(out)

    def set_default_ivf_config(self, config):
        _check(
            _lib.simvec_set_default_ivf_config(self._handle, _encode_json(config)),
            self._handle,
        )

    def get_default_ivf_config(self):
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_get_default_ivf_config(self._handle, ctypes.byref(out)),
            self._handle,
        )
        return _take_json(out)

    def set_default_quantization_config(self, config):
        _check(
            _lib.simvec_set_default_quantization_config(self._handle, _encode_json(config)),
            self._handle,
        )

    def get_default_quantization_config(self):
        out = ctypes.c_void_p()
        _check(
            _lib.simvec_get_default_quantization_config(self._handle, ctypes.byref(out)),
            self._handle,
        )
        return _take_json(out)
