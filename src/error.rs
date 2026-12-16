//! Vector search engine error types.

use crate::types::DistanceMetric;

/// Errors produced by the local vector search engine.
#[derive(Debug, thiserror::Error)]
pub enum VectorSearchError {
    /// Referenced collection does not exist; payload is its name.
    #[error("collection not found: {0}")]
    CollectionNotFound(String),
    /// A collection with the given name already exists.
    #[error("collection already exists: {0}")]
    CollectionAlreadyExists(String),
    /// Collection directory exists but is missing required metadata.
    #[error("collection incomplete (missing {file}): {dir}", dir = dir.display(), file = file)]
    CollectionIncomplete {
        /// Collection directory that is incomplete.
        dir: std::path::PathBuf,
        /// Name of the missing metadata file.
        file: String,
    },
    /// Collection name fails validation (empty, reserved or malformed).
    #[error("invalid collection name: {0}")]
    InvalidCollectionName(String),
    /// Engine configuration value is invalid; payload describes why.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    /// Write refused because the byte quota is exhausted.
    #[error("insufficient space for {operation}: needs {needed} bytes, {available} available")]
    InsufficientSpace {
        /// Operation that needed the space (e.g. "insert").
        operation: String,
        /// Bytes required by the operation.
        needed: u64,
        /// Bytes currently available.
        available: u64,
    },
    /// Point-count capacity limit exceeded.
    #[error(
        "collection {collection} capacity exceeded: limit {max_points}, requested total {requested}"
    )]
    CapacityExceeded {
        /// Collection that hit the limit.
        collection: String,
        /// Configured maximum number of points.
        max_points: u64,
        /// Total points the operation would have required.
        requested: u64,
    },
    /// Vector dimension does not match the collection's dimension.
    #[error("invalid vector dimension: expected {expected}, got {actual}")]
    InvalidVectorDimension {
        /// Dimension the collection expects.
        expected: usize,
        /// Dimension of the supplied vector.
        actual: usize,
    },
    /// Point id is malformed; payload describes the id.
    #[error("invalid point id: {0}")]
    InvalidPointId(String),
    /// Vector element is NaN or infinite; payload is its index.
    #[error("non-finite vector element at index {0}")]
    NonFiniteElement(usize),
    /// Distance metric is not implemented by the local engine.
    #[error("metric not supported by local engine: {0:?}")]
    UnsupportedMetric(DistanceMetric),
    /// Payload filter could not be parsed or evaluated.
    #[error("filter error: {0}")]
    Filter(String),
    /// On-disk data is damaged or fails validation.
    #[error("corrupt data: {0}")]
    CorruptData(String),
    /// Underlying filesystem error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// Binary (postcard) serialization failure.
    #[error("serialization error: {0}")]
    Serialization(#[from] postcard::Error),
    /// JSON serialization failure.
    #[error("json serialization error: {0}")]
    Json(#[from] serde_json::Error),
    /// Internal invariant violation; payload describes it.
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
    /// Backend reported an error; payload is its message.
    #[error("local vector engine error: {0}")]
    Local(String),
    /// Backend hit an internal invariant violation.
    #[error("vector engine internal error: {0}")]
    Internal(String),
    /// Operation is not implemented by this backend.
    #[error("operation not supported: {0}")]
    NotSupported(String),
}

/// Result type alias for the vector search engine.
pub type Result<T> = std::result::Result<T, VectorSearchError>;

/// Result type alias for the unified `VectorEngine` trait.
pub type EngineResult<T> = std::result::Result<T, VectorEngineError>;
