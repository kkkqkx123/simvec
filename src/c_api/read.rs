//! Reads and similarity search over FFI.

use std::ffi::{c_char, c_int};

use crate::types::PointId;
use crate::{
    FusionConfig, NamedVectorQuery, PayloadSelector, QuantizationSearchParams, SearchMode,
    SearchQuery, VectorData, VectorFilter,
};

/// FFI query shape. The convenience fields mirror the Rust builders while
/// `vectors` exposes the unified named-space form directly.
#[derive(serde::Deserialize)]
struct QueryDto {
    #[serde(default)]
    vector: Vec<f32>,
    #[serde(default)]
    data: Option<VectorData>,
    #[serde(default)]
    target: Option<String>,
    #[serde(default)]
    named_vector: Option<VectorData>,
    #[serde(default)]
    vectors: Vec<NamedVectorQuery>,
    limit: usize,
    #[serde(default)]
    offset: Option<usize>,
    #[serde(default)]
    score_threshold: Option<f32>,
    #[serde(default)]
    filter: Option<VectorFilter>,
    #[serde(default)]
    with_payload: Option<bool>,
    #[serde(default)]
    with_vector: Option<bool>,
    #[serde(default)]
    nprobe: Option<usize>,
    #[serde(default)]
    search_mode: Option<SearchMode>,
    #[serde(default)]
    payload_selector: Option<PayloadSelector>,
    #[serde(default)]
    quantization: Option<QuantizationSearchParams>,
    #[serde(default)]
    fusion: Option<FusionConfig>,
    #[serde(default)]
    vector_spaces: Option<Vec<String>>,
}

impl QueryDto {
    fn into_query(self) -> SearchQuery {
        let vectors = if !self.vectors.is_empty() {
            self.vectors
        } else if let (Some(space), Some(data)) = (self.target, self.named_vector) {
            vec![NamedVectorQuery { space, data }]
        } else if let Some(data) = self.data {
            vec![NamedVectorQuery {
                space: crate::types::DEFAULT_VECTOR_NAME.to_string(),
                data,
            }]
        } else {
            vec![NamedVectorQuery {
                space: crate::types::DEFAULT_VECTOR_NAME.to_string(),
                data: VectorData::Dense(self.vector),
            }]
        };
        SearchQuery {
            vectors,
            limit: self.limit,
            offset: self.offset,
            score_threshold: self.score_threshold,
            filter: self.filter,
            with_payload: self.with_payload,
            with_vector: self.with_vector,
            nprobe: self.nprobe,
            search_mode: self.search_mode,
            payload_selector: self.payload_selector,
            quantization: self.quantization,
            fusion: self.fusion,
            vector_spaces: self.vector_spaces,
        }
    }
}

use super::error::{
    emit_json, guard, input_floats, input_str, opt_input_str, parse_input_json, simvec_error_code_t,
};
use super::types::{simvec_engine_t, simvec_search_options_t};

/// Run a JSON `SearchQuery`; results come back as a JSON `SearchResult` array.
///
/// `query_json` may set `search_mode` to any of three shapes:
/// - `{"KNN":{"k":10,"ef_search":null}}` — nearest neighbours (the default
///   when `search_mode` is absent);
/// - `{"Range":{"radius":0.5,"max_results":20}}` — keep `score >= radius`,
///   returning at most `max_results` (omit `max_results` to fall back to
///   `limit`); the bound is inclusive and may be negative for Dot/Manhattan;
/// - `{"TopK":5}` — exactly 5 results, ignoring every threshold (equivalent
///   to `limit = 5` with no threshold).
/// For example:
/// `{"vector":[0.1,0.2],"limit":10,"search_mode":{"Range":{"radius":0.5,"max_results":3}}}`.
/// All three are accepted on dense, named and kind collections alike.
///
/// # Safety
/// - `engine` must be a valid handle.
/// - `collection` and `query_json` must be valid null-terminated UTF-8 strings.
/// - `out` must be a valid out pointer freed with `simvec_free_string`.
#[no_mangle]
pub unsafe extern "C" fn simvec_search(
    engine: *mut simvec_engine_t,
    collection: *const c_char,
    query_json: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard(engine, |handle| {
        let collection = match input_str(collection) {
            Ok(collection) => collection,
            Err(code) => return handle.fail_code(code, "invalid collection name".to_string()),
        };
        let raw = match input_str(query_json) {
            Ok(raw) => raw,
            Err(code) => return handle.fail_code(code, "invalid query string".to_string()),
        };
        let query: SearchQuery = match parse_input_json::<QueryDto>(raw) {
            Ok(query) => query.into_query(),
            Err(code) => return handle.fail_code(code, "invalid query JSON".to_string()),
        };
        match handle.engine.search(collection, &query) {
            Ok(results) => match serde_json::to_string(&results) {
                Ok(body) => {
                    let emit = emit_json(out, &body);
                    if emit == simvec_error_code_t::SIMVEC_OK as c_int {
                        handle.ok()
                    } else {
                        handle.fail_code(
                            simvec_error_code_t::SIMVEC_ERROR,
                            "failed to hand out search results".to_string(),
                        )
                    }
                }
                Err(err) => handle.fail_code(
                    simvec_error_code_t::SIMVEC_INTERNAL,
                    format!("failed to serialize search results: {err}"),
                ),
            },
            Err(err) => handle.fail(&err),
        }
    })
}

/// Convenience search without building query JSON (legacy signature).
///
/// A null `filter_json` disables filtering; a negative `score_threshold`
/// disables the similarity cutoff. Non-zero `with_payload`/`with_vector`
/// echo the stored payload/vector back in each hit.
///
/// This entry point keeps its historical behaviour by delegating to
/// [`simvec_search_vector_ex`] with `has_score_threshold = score_threshold >=
/// 0.0` — callers that need a negative bound (Dot/Manhattan), an `offset` or a
/// `max_results` cap must use the `_ex` form.
///
/// # Safety
/// - `engine` must be a valid handle.
/// - `collection` must be a valid null-terminated UTF-8 string.
/// - `vector` must point to `vector_len` readable floats.
/// - `filter_json` must be null or a valid JSON `VectorFilter` string.
/// - `out` must be a valid out pointer freed with `simvec_free_string`.
#[no_mangle]
pub unsafe extern "C" fn simvec_search_vector(
    engine: *mut simvec_engine_t,
    collection: *const c_char,
    vector: *const f32,
    vector_len: usize,
    limit: u64,
    filter_json: *const c_char,
    score_threshold: f32,
    with_payload: c_int,
    with_vector: c_int,
    out: *mut *mut c_char,
) -> c_int {
    let options = simvec_search_options_t {
        limit,
        has_score_threshold: if score_threshold >= 0.0 { 1 } else { 0 },
        score_threshold,
        with_payload,
        with_vector,
        ..Default::default()
    };
    simvec_search_vector_ex(
        engine,
        collection,
        vector,
        vector_len,
        &options,
        filter_json,
        out,
    )
}

/// Extended vector search with explicit threshold / offset / Range controls.
///
/// `options` carries all knobs; `has_score_threshold` is the authoritative
/// "is there a bound" flag (Qdrant's `Option<ScoreType>` equivalent), so a
/// negative threshold is expressible. `max_results > 0` maps to a
/// `SearchMode::Range` with that cap; otherwise a plain KNN query is used.
/// Fields beyond `options.struct_size` take their [`Default`] values, letting
/// callers compiled against an older header stay binary-compatible.
///
/// # Safety
/// - `engine` must be a valid handle.
/// - `collection` must be a valid null-terminated UTF-8 string.
/// - `vector` must point to `vector_len` readable floats.
/// - `options` must be null or point to a readable `simvec_search_options_t`
///   whose `struct_size` does not exceed the actual allocation.
/// - `filter_json` must be null or a valid JSON `VectorFilter` string.
/// - `out` must be a valid out pointer freed with `simvec_free_string`.
#[no_mangle]
pub unsafe extern "C" fn simvec_search_vector_ex(
    engine: *mut simvec_engine_t,
    collection: *const c_char,
    vector: *const f32,
    vector_len: usize,
    options: *const simvec_search_options_t,
    filter_json: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard(engine, |handle| {
        // Merge caller options with defaults, field by field, respecting the
        // caller-declared `struct_size` (forward compatibility).
        let mut opts = simvec_search_options_t::default();
        if !options.is_null() {
            let declared = (*options).struct_size as usize;
            let full = std::mem::size_of::<simvec_search_options_t>();
            let visible = declared.min(full);
            macro_rules! take {
                ($field:ident) => {
                    if visible >= std::mem::offset_of!(simvec_search_options_t, $field)
                        + std::mem::size_of_val(&opts.$field)
                    {
                        opts.$field = (*options).$field;
                    }
                };
            }
            take!(struct_size);
            take!(abi_version);
            take!(limit);
            take!(offset);
            take!(has_score_threshold);
            take!(score_threshold);
            take!(max_results);
            take!(with_payload);
            take!(with_vector);
        }

        let collection = match input_str(collection) {
            Ok(collection) => collection,
            Err(code) => return handle.fail_code(code, "invalid collection name".to_string()),
        };
        let vector = match input_floats(vector, vector_len) {
            Ok(vector) => vector,
            Err(code) => return handle.fail_code(code, "invalid vector pointer".to_string()),
        };
        let raw_filter = match opt_input_str(filter_json) {
            Ok(raw) => raw,
            Err(code) => return handle.fail_code(code, "invalid filter string".to_string()),
        };
        let filter: Option<VectorFilter> = match raw_filter {
            None => None,
            Some(text) => match parse_input_json(text) {
                Ok(filter) => Some(filter),
                Err(code) => return handle.fail_code(code, "invalid filter JSON".to_string()),
            },
        };

        let mut query = SearchQuery::new(vector, opts.limit as usize);
        query.filter = filter;
        query.offset = Some(opts.offset as usize);
        if opts.has_score_threshold != 0 {
            query.score_threshold = Some(opts.score_threshold);
        }
        query.with_payload = Some(opts.with_payload != 0);
        query.with_vector = Some(opts.with_vector != 0);
        if opts.max_results > 0 {
            let radius = if opts.has_score_threshold != 0 {
                opts.score_threshold
            } else {
                f32::NEG_INFINITY
            };
            // A Range with no threshold still needs a finite radius (the
            // store rejects non-finite bounds). Use the smallest finite score
            // so the cap behaves like plain TopK when no bound was supplied.
            let radius = if radius.is_finite() {
                radius
            } else {
                f32::MIN
            };
            query.search_mode = Some(SearchMode::Range {
                radius,
                max_results: Some(opts.max_results as usize),
            });
        }
        match handle.engine.search(collection, &query) {
            Ok(results) => match serde_json::to_string(&results) {
                Ok(body) => {
                    let emit = emit_json(out, &body);
                    if emit == simvec_error_code_t::SIMVEC_OK as c_int {
                        handle.ok()
                    } else {
                        handle.fail_code(
                            simvec_error_code_t::SIMVEC_ERROR,
                            "failed to hand out search results".to_string(),
                        )
                    }
                }
                Err(err) => handle.fail_code(
                    simvec_error_code_t::SIMVEC_INTERNAL,
                    format!("failed to serialize search results: {err}"),
                ),
            },
            Err(err) => handle.fail(&err),
        }
    })
}

/// Fetch one point as JSON; a missing id reports not-found.
///
/// # Safety
/// - `engine` must be a valid handle.
/// - `collection` and `id` must be valid null-terminated UTF-8 strings.
/// - `out` must be a valid out pointer freed with `simvec_free_string`.
#[no_mangle]
pub unsafe extern "C" fn simvec_get(
    engine: *mut simvec_engine_t,
    collection: *const c_char,
    id: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard(engine, |handle| {
        let collection = match input_str(collection) {
            Ok(collection) => collection,
            Err(code) => return handle.fail_code(code, "invalid collection name".to_string()),
        };
        let id = match input_str(id) {
            Ok(id) => id,
            Err(code) => return handle.fail_code(code, "invalid point id".to_string()),
        };
        match handle.engine.get(collection, &PointId::from(id)) {
            Ok(Some(point)) => match serde_json::to_string(&point) {
                Ok(body) => {
                    let emit = emit_json(out, &body);
                    if emit == simvec_error_code_t::SIMVEC_OK as c_int {
                        handle.ok()
                    } else {
                        handle.fail_code(
                            simvec_error_code_t::SIMVEC_ERROR,
                            "failed to hand out point".to_string(),
                        )
                    }
                }
                Err(err) => handle.fail_code(
                    simvec_error_code_t::SIMVEC_INTERNAL,
                    format!("failed to serialize point: {err}"),
                ),
            },
            Ok(None) => handle.fail_code(
                simvec_error_code_t::SIMVEC_NOTFOUND,
                format!("point not found: {id}"),
            ),
            Err(err) => handle.fail(&err),
        }
    })
}

/// Count live points; `*out` takes the count.
///
/// # Safety
/// - `engine` must be a valid handle.
/// - `collection` must be a valid null-terminated UTF-8 string.
/// - `out` must be a valid out pointer.
#[no_mangle]
pub unsafe extern "C" fn simvec_count(
    engine: *mut simvec_engine_t,
    collection: *const c_char,
    out: *mut u64,
) -> c_int {
    guard(engine, |handle| {
        if out.is_null() {
            return handle.fail_code(
                simvec_error_code_t::SIMVEC_MISUSE,
                "null out pointer".to_string(),
            );
        }
        let collection = match input_str(collection) {
            Ok(collection) => collection,
            Err(code) => return handle.fail_code(code, "invalid collection name".to_string()),
        };
        match handle.engine.count(collection) {
            Ok(count) => {
                *out = count;
                handle.ok()
            }
            Err(err) => handle.fail(&err),
        }
    })
}

/// Count live points matching a JSON `VectorFilter`; `*out` takes the count.
///
/// Pure read: no log writes and no maintenance side effects. A null or
/// malformed `filter_json` reports misuse; an unknown collection reports
/// not-found.
///
/// # Safety
/// - `engine` must be a valid handle.
/// - `collection` and `filter_json` must be valid null-terminated UTF-8 strings.
/// - `out` must be a valid out pointer.
#[no_mangle]
pub unsafe extern "C" fn simvec_count_by_filter(
    engine: *mut simvec_engine_t,
    collection: *const c_char,
    filter_json: *const c_char,
    out: *mut u64,
) -> c_int {
    guard(engine, |handle| {
        if out.is_null() {
            return handle.fail_code(
                simvec_error_code_t::SIMVEC_MISUSE,
                "null out pointer".to_string(),
            );
        }
        let collection = match input_str(collection) {
            Ok(collection) => collection,
            Err(code) => return handle.fail_code(code, "invalid collection name".to_string()),
        };
        let raw = match input_str(filter_json) {
            Ok(raw) => raw,
            Err(code) => return handle.fail_code(code, "invalid filter string".to_string()),
        };
        let filter: VectorFilter = match parse_input_json(raw) {
            Ok(filter) => filter,
            Err(code) => return handle.fail_code(code, "invalid filter JSON".to_string()),
        };
        match handle.engine.count_by_filter(collection, &filter) {
            Ok(count) => {
                *out = count;
                handle.ok()
            }
            Err(err) => handle.fail(&err),
        }
    })
}

/// Paginated scan as a JSON object with points and the next offset.
///
/// A null `offset` starts from the beginning. `next_offset` echoes the last
/// returned point id for use as the next page's cursor; a short page
/// (fewer points than requested) signals exhaustion.
///
/// # Safety
/// - `engine` must be a valid handle.
/// - `collection` must be a valid null-terminated UTF-8 string.
/// - `offset` must be null or a valid null-terminated UTF-8 string.
/// - `out` must be a valid out pointer freed with `simvec_free_string`.
#[no_mangle]
pub unsafe extern "C" fn simvec_scroll(
    engine: *mut simvec_engine_t,
    collection: *const c_char,
    limit: u64,
    offset: *const c_char,
    with_payload: c_int,
    with_vector: c_int,
    out: *mut *mut c_char,
) -> c_int {
    guard(engine, |handle| {
        let collection = match input_str(collection) {
            Ok(collection) => collection,
            Err(code) => return handle.fail_code(code, "invalid collection name".to_string()),
        };
        let raw_offset = match opt_input_str(offset) {
            Ok(raw) => raw,
            Err(code) => return handle.fail_code(code, "invalid offset string".to_string()),
        };
        let offset = raw_offset.map(PointId::from);
        match handle.engine.scroll(
            collection,
            limit as usize,
            offset.as_ref(),
            Some(with_payload != 0),
            Some(with_vector != 0),
        ) {
            Ok((points, next)) => {
                let body = serde_json::json!({
                    "points": points,
                    "next_offset": next.map(|id| id.to_string()),
                });
                match serde_json::to_string(&body) {
                    Ok(body) => {
                        let emit = emit_json(out, &body);
                        if emit == simvec_error_code_t::SIMVEC_OK as c_int {
                            handle.ok()
                        } else {
                            handle.fail_code(
                                simvec_error_code_t::SIMVEC_ERROR,
                                "failed to hand out scroll page".to_string(),
                            )
                        }
                    }
                    Err(err) => handle.fail_code(
                        simvec_error_code_t::SIMVEC_INTERNAL,
                        format!("failed to serialize scroll page: {err}"),
                    ),
                }
            }
            Err(err) => handle.fail(&err),
        }
    })
}

/// Filtered paginated scan as a JSON object with points and the next offset.
///
/// A null `offset` starts from the beginning. `limit` counts only matching
/// points and `next_offset` echoes the last matching id. A short page does
/// not imply exhaustion when a filter is present: page until an empty page.
///
/// # Safety
/// - `engine` must be a valid handle.
/// - `collection` and `filter_json` must be valid null-terminated UTF-8 strings.
/// - `offset` must be null or a valid null-terminated UTF-8 string.
/// - `out` must be a valid out pointer freed with `simvec_free_string`.
#[no_mangle]
pub unsafe extern "C" fn simvec_scroll_by_filter(
    engine: *mut simvec_engine_t,
    collection: *const c_char,
    limit: u64,
    offset: *const c_char,
    filter_json: *const c_char,
    with_payload: c_int,
    with_vector: c_int,
    out: *mut *mut c_char,
) -> c_int {
    guard(engine, |handle| {
        let collection = match input_str(collection) {
            Ok(collection) => collection,
            Err(code) => return handle.fail_code(code, "invalid collection name".to_string()),
        };
        let raw_offset = match opt_input_str(offset) {
            Ok(raw) => raw,
            Err(code) => return handle.fail_code(code, "invalid offset string".to_string()),
        };
        let offset = raw_offset.map(PointId::from);
        let raw = match input_str(filter_json) {
            Ok(raw) => raw,
            Err(code) => return handle.fail_code(code, "invalid filter string".to_string()),
        };
        let filter: VectorFilter = match parse_input_json(raw) {
            Ok(filter) => filter,
            Err(code) => return handle.fail_code(code, "invalid filter JSON".to_string()),
        };
        match handle.engine.scroll_by_filter(
            collection,
            &filter,
            limit as usize,
            offset.as_ref(),
            Some(with_payload != 0),
            Some(with_vector != 0),
        ) {
            Ok((points, next)) => {
                let body = serde_json::json!({
                    "points": points,
                    "next_offset": next.map(|id| id.to_string()),
                });
                match serde_json::to_string(&body) {
                    Ok(body) => {
                        let emit = emit_json(out, &body);
                        if emit == simvec_error_code_t::SIMVEC_OK as c_int {
                            handle.ok()
                        } else {
                            handle.fail_code(
                                simvec_error_code_t::SIMVEC_ERROR,
                                "failed to hand out scroll page".to_string(),
                            )
                        }
                    }
                    Err(err) => handle.fail_code(
                        simvec_error_code_t::SIMVEC_INTERNAL,
                        format!("failed to serialize scroll page: {err}"),
                    ),
                }
            }
            Err(err) => handle.fail(&err),
        }
    })
}
