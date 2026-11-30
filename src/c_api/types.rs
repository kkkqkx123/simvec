//! Opaque C handle types and the extended-search options structure.

use std::ffi::c_int;

/// Engine handle as seen from C: an incomplete type with real size.
///
/// The `_dummy` member keeps the declaration valid C11 the same way the
/// linkrs handle types do; the field is never read.
#[repr(C)]
pub struct simvec_engine_t {
    _dummy: u8,
}

/// Options for [`crate::c_api::read::simvec_search_vector_ex`].
///
/// `struct_size` / `abi_version` provide forward compatibility: a caller
/// compiled against an older header fills only the bytes it knows, and the
/// implementation reads `min(struct_size, sizeof(*options))` fields. This is
/// why new fields can be appended later without breaking binary callers.
///
/// `has_score_threshold` is the only way to distinguish "no bound" from a
/// bound that happens to be `0.0` or negative — essential for Dot/Manhattan
/// collections whose public scores can be negative (the legacy
/// `simvec_search_vector` encodes "off" as a negative value and therefore
/// cannot express `score >= -0.5`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct simvec_search_options_t {
    /// Set to `sizeof(simvec_search_options_t)` by the caller.
    pub struct_size: u32,
    /// ABI version of this structure; currently `1`.
    pub abi_version: u32,
    /// Page size (number of results to return).
    pub limit: u64,
    /// Number of leading results to skip.
    pub offset: u64,
    /// `0` = no score threshold; non-zero = use `score_threshold`.
    pub has_score_threshold: c_int,
    /// Lower bound on the (higher-is-better) public score, inclusive.
    pub score_threshold: f32,
    /// `Range` cap (`0` = fall back to `limit`).
    pub max_results: u64,
    /// Non-zero = echo stored payloads.
    pub with_payload: c_int,
    /// Non-zero = echo stored vectors.
    pub with_vector: c_int,
}

impl Default for simvec_search_options_t {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            abi_version: 1,
            limit: 10,
            offset: 0,
            has_score_threshold: 0,
            score_threshold: 0.0,
            max_results: 0,
            with_payload: 1,
            with_vector: 0,
        }
    }
}
