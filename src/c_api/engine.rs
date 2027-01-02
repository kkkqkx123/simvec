//! Engine lifecycle: open, close, memory release and error readout.

use std::ffi::{c_char, c_int};

use crate::types::{HnswConfig, IvfConfig, QuantizationConfig, StorageConfig};
use crate::LocalVectorEngine;

use super::error::{
    emit_json, error_code_from_error, guard, input_str, set_thread_error, simvec_error_code_t,
    EngineHandle,
};
use super::types::simvec_engine_t;

/// Open (or create) the engine rooted at `path`.
///
/// # Safety
/// - `path` must be a valid null-terminated UTF-8 string.
/// - `out` must be a valid out pointer; on success it receives the engine
///   handle, on failure it is set to null. Open-time diagnostics are kept in
///   thread-local storage readable with `simvec_last_error_text`.
#[no_mangle]
pub unsafe extern "C" fn simvec_open(path: *const c_char, out: *mut *mut simvec_engine_t) -> c_int {
    open_engine(path, None, out)
}

/// Open (or create) the engine rooted at `path` with a JSON `StorageConfig`.
///
/// `storage_json` is a partial JSON object merged over the default storage
/// configuration, so callers set only the knobs they care about (for
/// example `memory_budget_bytes`); unknown field names are rejected. A null
/// or empty string is equivalent to [`simvec_open`].
///
/// # Safety
/// - `path` and `storage_json` must be valid null-terminated UTF-8 strings
///   (or null for `storage_json`).
/// - `out` must be a valid out pointer; on success it receives the engine
///   handle, on failure it is set to null.
#[no_mangle]
pub unsafe extern "C" fn simvec_open_with_storage_json(
    path: *const c_char,
    storage_json: *const c_char,
    out: *mut *mut simvec_engine_t,
) -> c_int {
    if storage_json.is_null() {
        return open_engine(path, None, out);
    }
    let storage = match std::ffi::CStr::from_ptr(storage_json).to_str() {
        Ok(text) if text.trim().is_empty() => None,
        Ok(text) => match parse_storage_json(text) {
            Ok(storage) => Some(storage),
            Err(err) => {
                if !out.is_null() {
                    *out = std::ptr::null_mut();
                }
                let code = error_code_from_error(&err);
                set_thread_error(err.to_string());
                return code as c_int;
            }
        },
        Err(_) => {
            if !out.is_null() {
                *out = std::ptr::null_mut();
            }
            set_thread_error("storage_json must be a valid UTF-8 string".to_string());
            return simvec_error_code_t::SIMVEC_INVALID_CONFIG as c_int;
        }
    };
    open_engine(path, storage, out)
}

unsafe fn open_engine(
    path: *const c_char,
    storage: Option<StorageConfig>,
    out: *mut *mut simvec_engine_t,
) -> c_int {
    if out.is_null() {
        return simvec_error_code_t::SIMVEC_MISUSE as c_int;
    }
    *out = std::ptr::null_mut();
    let path = match input_str(path) {
        Ok(path) => path,
        Err(code) => {
            set_thread_error("engine path must be a non-null UTF-8 string".to_string());
            return code as c_int;
        }
    };
    let opened = match storage {
        Some(storage) => LocalVectorEngine::open_with_storage(path, storage),
        None => LocalVectorEngine::open(path),
    };
    match opened {
        Ok(engine) => {
            let handle = Box::new(EngineHandle::new(engine));
            *out = Box::into_raw(handle) as *mut simvec_engine_t;
            simvec_error_code_t::SIMVEC_OK as c_int
        }
        Err(err) => {
            let code = error_code_from_error(&err);
            set_thread_error(err.to_string());
            code as c_int
        }
    }
}

/// Merge a partial storage JSON object over [`StorageConfig::default`].
/// Unknown keys are rejected against the default's own field set so a typo
/// cannot silently drop an intended limit.
fn parse_storage_json(text: &str) -> crate::error::Result<StorageConfig> {
    use crate::error::VectorSearchError;
    let invalid = |message: String| VectorSearchError::InvalidConfig(message);
    let patch: serde_json::Value = serde_json::from_str(text)
        .map_err(|err| invalid(format!("storage_json is not valid JSON: {err}")))?;
    let patch = patch
        .as_object()
        .ok_or_else(|| invalid("storage_json must be a JSON object".to_string()))?;
    let mut merged = serde_json::to_value(StorageConfig::default())
        .map_err(|err| invalid(format!("default StorageConfig serialization failed: {err}")))?;
    for (key, value) in patch {
        if merged.get(key).is_none() {
            return Err(invalid(format!("unknown StorageConfig field '{key}'")));
        }
        merged[key] = value.clone();
    }
    let storage: StorageConfig = serde_json::from_value(merged)
        .map_err(|err| invalid(format!("storage_json does not match StorageConfig: {err}")))?;
    storage.validate()?;
    Ok(storage)
}

/// Close an engine and join its maintenance worker.
///
/// # Safety
/// - `engine` must be a handle from `simvec_open` not previously closed.
#[no_mangle]
pub unsafe extern "C" fn simvec_close(engine: *mut simvec_engine_t) -> c_int {
    if engine.is_null() {
        return simvec_error_code_t::SIMVEC_MISUSE as c_int;
    }
    drop(Box::from_raw(engine as *mut EngineHandle));
    simvec_error_code_t::SIMVEC_OK as c_int
}

/// Release a string allocated by the C API.
///
/// # Safety
/// - `s` must be null or a pointer previously returned by this API.
#[no_mangle]
pub unsafe extern "C" fn simvec_free_string(s: *mut c_char) {
    if !s.is_null() {
        drop(std::ffi::CString::from_raw(s));
    }
}

/// Release a packed buffer returned by `simvec_search_packed`.
///
/// The length must be the value written to `out_len` by that call; pairing
/// a packed buffer with `simvec_free_string` (or any other free function)
/// is undefined behaviour.
///
/// # Safety
/// - `s` must be null or a pointer previously returned by this API.
/// - `len` must be the matching buffer length.
#[no_mangle]
pub unsafe extern "C" fn simvec_free_buffer(s: *mut u8, len: usize) {
    if !s.is_null() && len > 0 {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(s, len)));
    }
}

/// Most recent status code recorded on the handle.
///
/// Returns misuse for a null handle without touching any error state.
///
/// # Safety
/// `engine` must be null or a valid handle created by this API that has not
/// been freed.
#[no_mangle]
pub unsafe extern "C" fn simvec_errcode(engine: *mut simvec_engine_t) -> c_int {
    if engine.is_null() {
        return simvec_error_code_t::SIMVEC_MISUSE as c_int;
    }
    (&*(engine as *mut EngineHandle)).last_code()
}

/// Most recent error message as a newly allocated string.
///
/// The caller releases the result with `simvec_free_string`. An empty
/// string means the last call succeeded.
///
/// # Safety
/// - `engine` must be a valid handle.
/// - `out` must be a valid out pointer.
#[no_mangle]
pub unsafe extern "C" fn simvec_last_error(
    engine: *mut simvec_engine_t,
    out: *mut *mut c_char,
) -> c_int {
    guard(engine, |handle| {
        let body = handle
            .last_message()
            .map(|owned| owned.into_string().unwrap_or_default())
            .unwrap_or_default();
        let code = handle.last_code();
        let emit = emit_json(out, &body);
        if emit != simvec_error_code_t::SIMVEC_OK as c_int {
            return emit;
        }
        let _ = code;
        simvec_error_code_t::SIMVEC_OK as c_int
    })
}

/// Engine health snapshot as JSON (`HealthStatus`).
///
/// # Safety
/// - `engine` must be a valid handle.
/// - `out` must be a valid out pointer freed with `simvec_free_string`.
#[no_mangle]
pub unsafe extern "C" fn simvec_health(
    engine: *mut simvec_engine_t,
    out: *mut *mut c_char,
) -> c_int {
    guard(engine, |handle| {
        match serde_json::to_string(&handle.engine.health()) {
            Ok(body) => {
                let emit = emit_json(out, &body);
                if emit == simvec_error_code_t::SIMVEC_OK as c_int {
                    handle.ok()
                } else {
                    emit
                }
            }
            Err(err) => handle.fail_code(
                simvec_error_code_t::SIMVEC_INTERNAL,
                format!("failed to serialize health: {err}"),
            ),
        }
    })
}

/// Engine identity and capability report as JSON.
///
/// # Safety
/// - `engine` must be a valid handle.
/// - `out` must be a valid out pointer freed with `simvec_free_string`.
#[no_mangle]
pub unsafe extern "C" fn simvec_engine_info(
    engine: *mut simvec_engine_t,
    out: *mut *mut c_char,
) -> c_int {
    guard(engine, |handle| {
        let info = serde_json::json!({
            "name": handle.engine.engine_name(),
            "version": handle.engine.engine_version(),
            "supported_kinds": handle.engine.supported_kinds(),
            "supports_named_spaces": handle.engine.supports_named_spaces(),
        });
        match serde_json::to_string(&info) {
            Ok(body) => {
                let emit = emit_json(out, &body);
                if emit == simvec_error_code_t::SIMVEC_OK as c_int {
                    handle.ok()
                } else {
                    emit
                }
            }
            Err(err) => handle.fail_code(
                simvec_error_code_t::SIMVEC_INTERNAL,
                format!("failed to serialize engine info: {err}"),
            ),
        }
    })
}

/// Set the engine-wide default HNSW config from JSON.
///
/// # Safety
/// - `engine` must be a valid handle.
/// - `config_json` must be a valid null-terminated UTF-8 string.
#[no_mangle]
pub unsafe extern "C" fn simvec_set_default_hnsw_config(
    engine: *mut simvec_engine_t,
    config_json: *const c_char,
) -> c_int {
    guard(engine, |handle| {
        let raw = match input_str(config_json) {
            Ok(raw) => raw,
            Err(code) => return handle.fail_code(code, "invalid config string".to_string()),
        };
        let config: HnswConfig = match super::error::parse_input_json(raw) {
            Ok(config) => config,
            Err(code) => return handle.fail_code(code, "invalid config JSON".to_string()),
        };
        handle.engine.set_default_hnsw_config(config);
        handle.ok()
    })
}

/// Read the engine-wide default HNSW config as JSON, or JSON null when unset.
///
/// # Safety
/// - `engine` must be a valid handle.
/// - `out` must be a valid out pointer freed with `simvec_free_string`.
#[no_mangle]
pub unsafe extern "C" fn simvec_get_default_hnsw_config(
    engine: *mut simvec_engine_t,
    out: *mut *mut c_char,
) -> c_int {
    guard(engine, |handle| {
        match serde_json::to_string(&handle.engine.default_hnsw_config()) {
            Ok(body) => {
                let emit = emit_json(out, &body);
                if emit == simvec_error_code_t::SIMVEC_OK as c_int {
                    handle.ok()
                } else {
                    handle.fail_code(
                        simvec_error_code_t::SIMVEC_ERROR,
                        "failed to hand out default config".to_string(),
                    )
                }
            }
            Err(err) => handle.fail_code(
                simvec_error_code_t::SIMVEC_INTERNAL,
                format!("failed to serialize default config: {err}"),
            ),
        }
    })
}

/// Set the engine-wide default IVF config from JSON.
///
/// # Safety
/// - `engine` must be a valid handle.
/// - `config_json` must be a valid null-terminated UTF-8 string.
#[no_mangle]
pub unsafe extern "C" fn simvec_set_default_ivf_config(
    engine: *mut simvec_engine_t,
    config_json: *const c_char,
) -> c_int {
    guard(engine, |handle| {
        let raw = match input_str(config_json) {
            Ok(raw) => raw,
            Err(code) => return handle.fail_code(code, "invalid config string".to_string()),
        };
        let config: IvfConfig = match super::error::parse_input_json(raw) {
            Ok(config) => config,
            Err(code) => return handle.fail_code(code, "invalid config JSON".to_string()),
        };
        handle.engine.set_default_ivf_config(config);
        handle.ok()
    })
}

/// Read the engine-wide default IVF config as JSON, or JSON null when unset.
///
/// # Safety
/// - `engine` must be a valid handle.
/// - `out` must be a valid out pointer freed with `simvec_free_string`.
#[no_mangle]
pub unsafe extern "C" fn simvec_get_default_ivf_config(
    engine: *mut simvec_engine_t,
    out: *mut *mut c_char,
) -> c_int {
    guard(engine, |handle| {
        match serde_json::to_string(&handle.engine.default_ivf_config()) {
            Ok(body) => {
                let emit = emit_json(out, &body);
                if emit == simvec_error_code_t::SIMVEC_OK as c_int {
                    handle.ok()
                } else {
                    handle.fail_code(
                        simvec_error_code_t::SIMVEC_ERROR,
                        "failed to hand out default config".to_string(),
                    )
                }
            }
            Err(err) => handle.fail_code(
                simvec_error_code_t::SIMVEC_INTERNAL,
                format!("failed to serialize default config: {err}"),
            ),
        }
    })
}

/// Set the engine-wide default quantization config from JSON.
///
/// # Safety
/// - `engine` must be a valid handle.
/// - `config_json` must be a valid null-terminated UTF-8 string.
#[no_mangle]
pub unsafe extern "C" fn simvec_set_default_quantization_config(
    engine: *mut simvec_engine_t,
    config_json: *const c_char,
) -> c_int {
    guard(engine, |handle| {
        let raw = match input_str(config_json) {
            Ok(raw) => raw,
            Err(code) => return handle.fail_code(code, "invalid config string".to_string()),
        };
        let config: QuantizationConfig = match super::error::parse_input_json(raw) {
            Ok(config) => config,
            Err(code) => return handle.fail_code(code, "invalid config JSON".to_string()),
        };
        handle.engine.set_default_quantization_config(config);
        handle.ok()
    })
}

/// Read the engine-wide default quantization config as JSON, or JSON null when unset.
///
/// # Safety
/// - `engine` must be a valid handle.
/// - `out` must be a valid out pointer freed with `simvec_free_string`.
#[no_mangle]
pub unsafe extern "C" fn simvec_get_default_quantization_config(
    engine: *mut simvec_engine_t,
    out: *mut *mut c_char,
) -> c_int {
    guard(engine, |handle| {
        match serde_json::to_string(&handle.engine.default_quantization_config()) {
            Ok(body) => {
                let emit = emit_json(out, &body);
                if emit == simvec_error_code_t::SIMVEC_OK as c_int {
                    handle.ok()
                } else {
                    handle.fail_code(
                        simvec_error_code_t::SIMVEC_ERROR,
                        "failed to hand out default config".to_string(),
                    )
                }
            }
            Err(err) => handle.fail_code(
                simvec_error_code_t::SIMVEC_INTERNAL,
                format!("failed to serialize default config: {err}"),
            ),
        }
    })
}
