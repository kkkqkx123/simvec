//! Vector search engine error types.

use crate::types::DistanceMetric;

/// Errors produced by the local vector search engine.
#[derive(Debug, thiserror::Error)]
pub enum VectorSearchError {
    #[error("collection not found: {0}")]
    CollectionNotFound(String),
    #[error("collection already exists: {0}")]
    CollectionAlreadyExists(String),
    #[error("collection incomplete (missing {file}): {dir}", dir = dir.display(), file = file)]
    CollectionIncomplete {
        dir: std::path::PathBuf,
        file: String,
    },
    #[error("invalid collection name: {0}")]
    InvalidCollectionName(String),
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    #[error("insufficient space for {operation}: needs {needed} bytes, {available} available")]
    InsufficientSpace {
        operation: String,
        needed: u64,
        available: u64,
    },
    #[error(
        "collection {collection} capacity exceeded: limit {max_points}, requested total {requested}"
    )]
    CapacityExceeded {
        collection: String,
        max_points: u64,
        requested: u64,
    },
    #[error("invalid vector dimension: expected {expected}, got {actual}")]
    InvalidVectorDimension { expected: usize, actual: usize },
    #[error("invalid point id: {0}")]
    InvalidPointId(String),
    #[error("non-finite vector element at index {0}")]
    NonFiniteElement(usize),
    #[error("metric not supported by local engine: {0:?}")]
    UnsupportedMetric(DistanceMetric),
    #[error("filter error: {0}")]
    Filter(String),
    #[error("corrupt data: {0}")]
    CorruptData(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization error: {0}")]
    Serialization(#[from] postcard::Error),
    #[error("json serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("internal error: {0}")]
    Internal(String),
}

/// Coarse error categories for operational error counters.
///
/// [`VectorSearchError::category`] maps the rich variant set onto these
/// buckets so metrics stay low-cardinality while still separating user
/// input errors from capacity, durability and IO failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorCategory {
    /// Bad user input or configuration (rejected before touching data).
    InvalidConfig,
    /// Missing collection or collection layout.
    NotFound,
    /// Point-count capacity exceeded.
    Capacity,
    /// Byte quota refused growth.
    InsufficientSpace,
    /// Damaged on-disk data.
    CorruptData,
    /// Filesystem or serialization failures.
    Io,
    /// Everything else (conflicts, internal).
    Other,
}

impl VectorSearchError {
    /// Coarse category used by the operational error counters.
    pub fn category(&self) -> ErrorCategory {
        match self {
            VectorSearchError::InvalidConfig(_)
            | VectorSearchError::InvalidCollectionName(_)
            | VectorSearchError::InvalidVectorDimension { .. }
            | VectorSearchError::InvalidPointId(_)
            | VectorSearchError::NonFiniteElement(_)
            | VectorSearchError::UnsupportedMetric(_)
            | VectorSearchError::Filter(_) => ErrorCategory::InvalidConfig,
            VectorSearchError::CollectionNotFound(_)
            | VectorSearchError::CollectionIncomplete { .. } => ErrorCategory::NotFound,
            VectorSearchError::CapacityExceeded { .. } => ErrorCategory::Capacity,
            VectorSearchError::InsufficientSpace { .. } => ErrorCategory::InsufficientSpace,
            VectorSearchError::CorruptData(_) => ErrorCategory::CorruptData,
            VectorSearchError::Io(_) => ErrorCategory::Io,
            VectorSearchError::CollectionAlreadyExists(_)
            | VectorSearchError::Serialization(_)
            | VectorSearchError::Json(_)
            | VectorSearchError::Internal(_) => ErrorCategory::Other,
        }
    }
}

impl From<VectorSearchError> for VectorEngineError {
    fn from(err: VectorSearchError) -> Self {
        VectorEngineError::Local(err.to_string())
    }
}

/// Error type for the `VectorEngine` trait. The trait object returns a
/// single error without depending on any specific backend crate.
#[derive(Debug, thiserror::Error)]
pub enum VectorEngineError {
    #[error("local vector engine error: {0}")]
    Local(String),
    #[error("vector engine internal error: {0}")]
    Internal(String),
    #[error("operation not supported: {0}")]
    NotSupported(String),
}

/// Result type alias for the vector search engine.
pub type Result<T> = std::result::Result<T, VectorSearchError>;

/// Result type alias for the unified `VectorEngine` trait.
pub type EngineResult<T> = std::result::Result<T, VectorEngineError>;
