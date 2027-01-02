"""Native library loading and raw C signature declarations."""

import ctypes
import os
import platform
import sys
from pathlib import Path

from . import errors


def _platform_key():
    """Return the native artifact key used by the wheel packaging scripts."""
    machine = platform.machine().lower()
    if sys.platform.startswith("linux"):
        arch = {
            "x86_64": "x86_64",
            "amd64": "x86_64",
            "aarch64": "aarch64",
            "arm64": "aarch64",
        }.get(machine, machine)
        return f"linux-{arch}"
    if sys.platform == "darwin":
        arch = "arm64" if machine in ("arm64", "aarch64") else "x86_64"
        return f"macos-{arch}"
    if sys.platform in ("win32", "cygwin"):
        arch = "x86_64" if machine in ("amd64", "x86_64") else machine
        return f"windows-{arch}"
    return f"{sys.platform}-{machine}"


def _library_names():
    if sys.platform == "darwin":
        return ("libsimvec.dylib",)
    if sys.platform in ("win32", "cygwin"):
        return ("simvec.dll",)
    return ("libsimvec.so",)


def _candidate_paths():
    explicit = os.environ.get("SIMVEC_LIB")
    if explicit:
        yield Path(explicit)
    here = Path(__file__).resolve()
    # Prebuilt wheels embed exactly one platform library under simvec/_native/.
    bundled = here.parent / "_native" / _platform_key()
    for name in _library_names():
        yield bundled / name
    # Source checkout fallback for `cargo build --features c_api`.
    for profile in ("debug", "release"):
        for name in _library_names():
            yield here.parents[3] / "target" / profile / name


def load_library():
    """Locate and return the compiled libsimvec shared library."""
    tried = []
    for path in _candidate_paths():
        if path is not None and path.exists():
            return ctypes.CDLL(str(path))
        tried.append(str(path))
    raise errors.SimvecError(
        "libsimvec not found; set SIMVEC_LIB or run cargo build --features c_api. "
        f"Tried: {', '.join(tried)}"
    )


_lib = load_library()

_c_str = ctypes.c_char_p
_c_out_str = ctypes.POINTER(ctypes.c_void_p)
_engine_p = ctypes.c_void_p

_lib.simvec_open.argtypes = [_c_str, ctypes.POINTER(_engine_p)]
_lib.simvec_open.restype = ctypes.c_int
_lib.simvec_open_with_storage_json.argtypes = [_c_str, _c_str, ctypes.POINTER(_engine_p)]
_lib.simvec_open_with_storage_json.restype = ctypes.c_int
_lib.simvec_close.argtypes = [_engine_p]
_lib.simvec_close.restype = ctypes.c_int
_lib.simvec_free_string.argtypes = [ctypes.c_void_p]
_lib.simvec_free_string.restype = None
_lib.simvec_errcode.argtypes = [_engine_p]
_lib.simvec_errcode.restype = ctypes.c_int
_lib.simvec_last_error.argtypes = [_engine_p, _c_out_str]
_lib.simvec_last_error.restype = ctypes.c_int
_lib.simvec_last_error_text.argtypes = []
_lib.simvec_last_error_text.restype = ctypes.c_void_p
_lib.simvec_health.argtypes = [_engine_p, _c_out_str]
_lib.simvec_health.restype = ctypes.c_int
_lib.simvec_engine_info.argtypes = [_engine_p, _c_out_str]
_lib.simvec_engine_info.restype = ctypes.c_int

_lib.simvec_create_collection.argtypes = [_engine_p, _c_str, _c_str]
_lib.simvec_create_collection.restype = ctypes.c_int
_lib.simvec_delete_collection.argtypes = [_engine_p, _c_str]
_lib.simvec_delete_collection.restype = ctypes.c_int
_lib.simvec_collection_exists.argtypes = [_engine_p, _c_str, ctypes.POINTER(ctypes.c_int)]
_lib.simvec_collection_exists.restype = ctypes.c_int
_lib.simvec_list_collections.argtypes = [_engine_p, _c_out_str]
_lib.simvec_list_collections.restype = ctypes.c_int
_lib.simvec_collection_info.argtypes = [_engine_p, _c_str, _c_out_str]
_lib.simvec_collection_info.restype = ctypes.c_int
_lib.simvec_collection_config.argtypes = [_engine_p, _c_str, _c_out_str]
_lib.simvec_collection_config.restype = ctypes.c_int
_lib.simvec_update_index_and_quantization.argtypes = [_engine_p, _c_str, _c_str]
_lib.simvec_update_index_and_quantization.restype = ctypes.c_int

_lib.simvec_upsert.argtypes = [
    _engine_p,
    _c_str,
    _c_str,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_size_t,
    _c_str,
]
_lib.simvec_upsert.restype = ctypes.c_int
_lib.simvec_upsert_batch.argtypes = [_engine_p, _c_str, _c_str]
_lib.simvec_upsert_batch.restype = ctypes.c_int
try:
    _lib.simvec_upsert_batch_raw.argtypes = [
        _engine_p,
        _c_str,
        _c_str,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    _lib.simvec_upsert_batch_raw.restype = ctypes.c_int
except AttributeError:
    pass
_lib.simvec_delete.argtypes = [_engine_p, _c_str, _c_str]
_lib.simvec_delete.restype = ctypes.c_int
_lib.simvec_delete_batch.argtypes = [_engine_p, _c_str, _c_str]
_lib.simvec_delete_batch.restype = ctypes.c_int
_lib.simvec_delete_by_filter.argtypes = [_engine_p, _c_str, _c_str, ctypes.POINTER(ctypes.c_uint64)]
_lib.simvec_delete_by_filter.restype = ctypes.c_int
_lib.simvec_set_payload.argtypes = [_engine_p, _c_str, _c_str, _c_str]
_lib.simvec_set_payload.restype = ctypes.c_int
_lib.simvec_merge_payload.argtypes = [_engine_p, _c_str, _c_str, _c_str]
_lib.simvec_merge_payload.restype = ctypes.c_int
_lib.simvec_delete_payload_keys.argtypes = [_engine_p, _c_str, _c_str, _c_str]
_lib.simvec_delete_payload_keys.restype = ctypes.c_int
_lib.simvec_create_payload_index.argtypes = [_engine_p, _c_str, _c_str, _c_str]
_lib.simvec_create_payload_index.restype = ctypes.c_int
_lib.simvec_delete_payload_index.argtypes = [
    _engine_p,
    _c_str,
    _c_str,
    ctypes.POINTER(ctypes.c_int),
]
_lib.simvec_delete_payload_index.restype = ctypes.c_int
_lib.simvec_list_payload_indexes.argtypes = [_engine_p, _c_str, _c_out_str]
_lib.simvec_list_payload_indexes.restype = ctypes.c_int
_lib.simvec_set_payload_field.argtypes = [_engine_p, _c_str, _c_str, _c_str, _c_str]
_lib.simvec_set_payload_field.restype = ctypes.c_int
_lib.simvec_apply_txn.argtypes = [_engine_p, _c_str]
_lib.simvec_apply_txn.restype = ctypes.c_int

_lib.simvec_search.argtypes = [_engine_p, _c_str, _c_str, _c_out_str]
_lib.simvec_search.restype = ctypes.c_int
_lib.simvec_search_vector.argtypes = [
    _engine_p,
    _c_str,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_size_t,
    ctypes.c_uint64,
    _c_str,
    ctypes.c_float,
    ctypes.c_int,
    ctypes.c_int,
    _c_out_str,
]
_lib.simvec_search_vector.restype = ctypes.c_int


class SearchOptions(ctypes.Structure):
    """Mirror of `simvec_search_options_t` (struct_size/abi_version first)."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("limit", ctypes.c_uint64),
        ("offset", ctypes.c_uint64),
        ("has_score_threshold", ctypes.c_int),
        ("score_threshold", ctypes.c_float),
        ("max_results", ctypes.c_uint64),
        ("with_payload", ctypes.c_int),
        ("with_vector", ctypes.c_int),
    ]


_lib.simvec_search_vector_ex.argtypes = [
    _engine_p,
    _c_str,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_size_t,
    ctypes.POINTER(SearchOptions),
    _c_str,
    _c_out_str,
]
_lib.simvec_search_vector_ex.restype = ctypes.c_int

_lib.simvec_get.argtypes = [_engine_p, _c_str, _c_str, _c_out_str]
_lib.simvec_get.restype = ctypes.c_int
_lib.simvec_count.argtypes = [_engine_p, _c_str, ctypes.POINTER(ctypes.c_uint64)]
_lib.simvec_count.restype = ctypes.c_int
_lib.simvec_count_by_filter.argtypes = [
    _engine_p,
    _c_str,
    _c_str,
    ctypes.POINTER(ctypes.c_uint64),
]
_lib.simvec_count_by_filter.restype = ctypes.c_int
_lib.simvec_scroll.argtypes = [
    _engine_p,
    _c_str,
    ctypes.c_uint64,
    _c_str,
    ctypes.c_int,
    ctypes.c_int,
    _c_out_str,
]
_lib.simvec_scroll.restype = ctypes.c_int
_lib.simvec_scroll_by_filter.argtypes = [
    _engine_p,
    _c_str,
    ctypes.c_uint64,
    _c_str,
    _c_str,
    ctypes.c_int,
    ctypes.c_int,
    _c_out_str,
]
_lib.simvec_scroll_by_filter.restype = ctypes.c_int

_lib.simvec_build_index.argtypes = [_engine_p, _c_str, ctypes.POINTER(ctypes.c_int)]
_lib.simvec_build_index.restype = ctypes.c_int
_lib.simvec_build_quantization.argtypes = [_engine_p, _c_str, ctypes.POINTER(ctypes.c_int)]
_lib.simvec_build_quantization.restype = ctypes.c_int
_lib.simvec_has_index.argtypes = [_engine_p, _c_str, ctypes.POINTER(ctypes.c_int)]
_lib.simvec_has_index.restype = ctypes.c_int
_lib.simvec_has_quantization.argtypes = [_engine_p, _c_str, ctypes.POINTER(ctypes.c_int)]
_lib.simvec_has_quantization.restype = ctypes.c_int
_lib.simvec_drop_index.argtypes = [_engine_p, _c_str]
_lib.simvec_drop_index.restype = ctypes.c_int
_lib.simvec_drop_published_index.argtypes = [_engine_p, _c_str]
_lib.simvec_drop_published_index.restype = ctypes.c_int
_lib.simvec_compact.argtypes = [_engine_p, _c_str, ctypes.POINTER(ctypes.c_uint64)]
_lib.simvec_compact.restype = ctypes.c_int
_lib.simvec_drain_pending.argtypes = [_engine_p, _c_str]
_lib.simvec_drain_pending.restype = ctypes.c_int
try:
    _lib.simvec_set_bulk_loading.argtypes = [_engine_p, _c_str, ctypes.c_int]
    _lib.simvec_set_bulk_loading.restype = ctypes.c_int
except AttributeError:
    pass
_lib.simvec_collection_metrics.argtypes = [_engine_p, _c_str, _c_out_str]
_lib.simvec_collection_metrics.restype = ctypes.c_int
_lib.simvec_maintenance_status.argtypes = [_engine_p, _c_str, _c_out_str]
_lib.simvec_maintenance_status.restype = ctypes.c_int
try:
    _lib.simvec_process_metrics.argtypes = [_engine_p, _c_out_str]
    _lib.simvec_process_metrics.restype = ctypes.c_int
    _lib.simvec_collection_reset_metrics.argtypes = [_engine_p, _c_str]
    _lib.simvec_collection_reset_metrics.restype = ctypes.c_int
    _lib.simvec_collection_search_stats.argtypes = [_engine_p, _c_str, _c_str, _c_out_str]
    _lib.simvec_collection_search_stats.restype = ctypes.c_int
    _lib.simvec_collection_metrics_openmetrics.argtypes = [_engine_p, _c_str, _c_out_str]
    _lib.simvec_collection_metrics_openmetrics.restype = ctypes.c_int
    _lib.simvec_process_metrics_openmetrics.argtypes = [_engine_p, _c_out_str]
    _lib.simvec_process_metrics_openmetrics.restype = ctypes.c_int
except AttributeError:
    # Older shared library without the observability extensions.
    pass
_lib.simvec_run_maintenance_sweep.argtypes = [_engine_p]
_lib.simvec_run_maintenance_sweep.restype = ctypes.c_int
_lib.simvec_promote_temp_collection.argtypes = [_engine_p, _c_str, _c_str, _c_str]
_lib.simvec_promote_temp_collection.restype = ctypes.c_int
_lib.simvec_restore_promote_backup.argtypes = [_engine_p, _c_str, _c_out_str]
_lib.simvec_restore_promote_backup.restype = ctypes.c_int
_lib.simvec_list_temp_collections.argtypes = [_engine_p, _c_out_str]
_lib.simvec_list_temp_collections.restype = ctypes.c_int
_lib.simvec_list_old_backups.argtypes = [_engine_p, _c_str, _c_out_str]
_lib.simvec_list_old_backups.restype = ctypes.c_int
_lib.simvec_snapshot_collection.argtypes = [_engine_p, _c_str, _c_str, _c_out_str]
_lib.simvec_snapshot_collection.restype = ctypes.c_int
_lib.simvec_snapshot_collection_incremental.argtypes = [
    _engine_p, _c_str, _c_str, _c_str, _c_out_str
]
_lib.simvec_snapshot_collection_incremental.restype = ctypes.c_int
_lib.simvec_verify_snapshot.argtypes = [_engine_p, _c_str, _c_out_str]
_lib.simvec_verify_snapshot.restype = ctypes.c_int
_lib.simvec_restore_snapshot.argtypes = [_engine_p, _c_str, _c_str]
_lib.simvec_restore_snapshot.restype = ctypes.c_int
_lib.simvec_set_default_hnsw_config.argtypes = [_engine_p, _c_str]
_lib.simvec_set_default_hnsw_config.restype = ctypes.c_int
_lib.simvec_get_default_hnsw_config.argtypes = [_engine_p, _c_out_str]
_lib.simvec_get_default_hnsw_config.restype = ctypes.c_int
_lib.simvec_set_default_ivf_config.argtypes = [_engine_p, _c_str]
_lib.simvec_set_default_ivf_config.restype = ctypes.c_int
_lib.simvec_get_default_ivf_config.argtypes = [_engine_p, _c_out_str]
_lib.simvec_get_default_ivf_config.restype = ctypes.c_int
_lib.simvec_set_default_quantization_config.argtypes = [_engine_p, _c_str]
_lib.simvec_set_default_quantization_config.restype = ctypes.c_int
_lib.simvec_get_default_quantization_config.argtypes = [_engine_p, _c_out_str]
_lib.simvec_get_default_quantization_config.restype = ctypes.c_int
try:
    _lib.simvec_update_named_vectors.argtypes = [_engine_p, _c_str, _c_str, _c_str]
    _lib.simvec_update_named_vectors.restype = ctypes.c_int
except AttributeError:
    pass
try:
    _lib.simvec_search_packed.argtypes = [
        _engine_p,
        _c_str,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(SearchOptions),
        _c_str,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    _lib.simvec_search_packed.restype = ctypes.c_int
except AttributeError:
    pass
try:
    _lib.simvec_free_buffer.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    _lib.simvec_free_buffer.restype = None
except AttributeError:
    pass


def lib():
    """Return the configured native library handle."""
    return _lib
