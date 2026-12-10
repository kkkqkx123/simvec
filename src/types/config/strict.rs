use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{Result, VectorSearchError};

/// Query governance for a collection.
///
/// Every field is optional and defaults to unrestricted. Point and byte
/// quotas stay enforced through the existing admission path; the remaining
/// fields persist with the collection and surface in collection info so a
/// remote-compatible request stays lossless, with execution wiring added
/// incrementally.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct StrictModeConfig {
    #[serde(default)]
    pub enabled: Option<bool>,
    #[serde(default)]
    pub max_query_limit: Option<usize>,
    #[serde(default)]
    pub max_timeout: Option<usize>,
    #[serde(default)]
    pub unindexed_filtering_retrieve: Option<bool>,
    #[serde(default)]
    pub unindexed_filtering_update: Option<bool>,
    #[serde(default)]
    pub require_tenant_filter: Option<bool>,
    #[serde(default)]
    pub search_max_hnsw_ef: Option<usize>,
    #[serde(default)]
    pub search_allow_exact: Option<bool>,
    #[serde(default)]
    pub search_max_oversampling: Option<f64>,
    #[serde(default)]
    pub upsert_max_batchsize: Option<usize>,
    #[serde(default)]
    pub search_max_batchsize: Option<usize>,
    #[serde(default)]
    pub max_collection_vector_size_bytes: Option<usize>,
    #[serde(default)]
    pub read_rate_limit: Option<usize>,
    #[serde(default)]
    pub write_rate_limit: Option<usize>,
    #[serde(default)]
    pub max_collection_payload_size_bytes: Option<usize>,
    #[serde(default)]
    pub max_points_count: Option<usize>,
    #[serde(default)]
    pub filter_max_conditions: Option<usize>,
    #[serde(default)]
    pub condition_max_size: Option<usize>,
    #[serde(default)]
    pub max_payload_index_count: Option<usize>,
    #[serde(default)]
    pub sparse_config: Option<BTreeMap<String, StrictModeSparse>>,
    #[serde(default)]
    pub multivector_config: Option<BTreeMap<String, StrictModeMultivector>>,
}

/// Sparse cap for one named space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct StrictModeSparse {
    #[serde(default)]
    pub max_length: Option<usize>,
}

/// Multivector cap for one named space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct StrictModeMultivector {
    #[serde(default)]
    pub max_vectors: Option<usize>,
}

impl StrictModeConfig {
    pub fn validate(&self) -> Result<()> {
        let nonzero = [
            ("max_query_limit", self.max_query_limit),
            ("max_timeout", self.max_timeout),
            ("search_max_hnsw_ef", self.search_max_hnsw_ef),
            ("upsert_max_batchsize", self.upsert_max_batchsize),
            ("search_max_batchsize", self.search_max_batchsize),
            (
                "max_collection_vector_size_bytes",
                self.max_collection_vector_size_bytes,
            ),
            ("read_rate_limit", self.read_rate_limit),
            ("write_rate_limit", self.write_rate_limit),
            (
                "max_collection_payload_size_bytes",
                self.max_collection_payload_size_bytes,
            ),
            ("max_points_count", self.max_points_count),
            ("filter_max_conditions", self.filter_max_conditions),
            ("condition_max_size", self.condition_max_size),
            ("max_payload_index_count", self.max_payload_index_count),
        ];
        for (name, value) in nonzero {
            if value.is_some_and(|v| v == 0) {
                return Err(VectorSearchError::InvalidConfig(format!(
                    "strict mode {name} must be >= 1 when set"
                )));
            }
        }
        if let Some(v) = self.search_max_oversampling {
            if !v.is_finite() || v <= 0.0 {
                return Err(VectorSearchError::InvalidConfig(format!(
                    "strict mode search_max_oversampling {v} must be a positive finite number"
                )));
            }
        }
        if let Some(map) = &self.sparse_config {
            for (name, cap) in map {
                if cap.max_length.is_some_and(|v| v == 0) {
                    return Err(VectorSearchError::InvalidConfig(format!(
                        "strict mode sparse space {name:?} max_length must be >= 1 when set"
                    )));
                }
            }
        }
        if let Some(map) = &self.multivector_config {
            for (name, cap) in map {
                if cap.max_vectors.is_some_and(|v| v == 0) {
                    return Err(VectorSearchError::InvalidConfig(format!(
                        "strict mode multivector space {name:?} max_vectors must be >= 1 when set"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Point cap enforced through the existing admission path. Prefers the
    /// explicit strict-mode cap and falls back to the legacy max-points knob.
    pub fn effective_max_points(&self, legacy: Option<u64>) -> Option<u64> {
        self.max_points_count.map(|v| v as u64).or(legacy)
    }
}
