use std::fmt;

use simvec::VectorSearchError;

/// Process exit code carried by a failure.
///
/// The shell reports the code of the last failure, so a script can tell a
/// typo (`Usage`) apart from "the collection is gone" (`NotFound`) or from a
/// partially written store (`Corrupt`) without parsing stderr.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// Unclassified engine or runtime failure.
    Internal,
    /// Bad invocation: missing/extra arguments, unknown option, malformed
    /// JSON, mutually exclusive flags.
    Usage,
    /// The collection or point does not exist.
    NotFound,
    /// The collection already exists.
    Exists,
    /// The request is well formed but the values are rejected.
    Invalid,
    /// On-disk data is damaged or incomplete.
    Corrupt,
    /// A point or byte quota is exhausted.
    Capacity,
    /// Filesystem failure.
    Io,
    /// A write command was issued against a `--read-only` session.
    ReadOnly,
}

impl ErrorKind {
    pub fn exit_code(self) -> i32 {
        match self {
            ErrorKind::Internal => 1,
            ErrorKind::Usage => 2,
            ErrorKind::NotFound => 3,
            ErrorKind::Exists => 4,
            ErrorKind::Invalid => 5,
            ErrorKind::Corrupt => 6,
            ErrorKind::Capacity => 7,
            ErrorKind::Io => 8,
            ErrorKind::ReadOnly => 9,
        }
    }

    /// Stable machine-readable name, used by `--error-format json`.
    pub fn as_str(self) -> &'static str {
        match self {
            ErrorKind::Internal => "internal",
            ErrorKind::Usage => "usage",
            ErrorKind::NotFound => "not_found",
            ErrorKind::Exists => "already_exists",
            ErrorKind::Invalid => "invalid",
            ErrorKind::Corrupt => "corrupt",
            ErrorKind::Capacity => "capacity",
            ErrorKind::Io => "io",
            ErrorKind::ReadOnly => "read_only",
        }
    }
}

/// Error surfaced by the command shell.
#[derive(Debug)]
pub struct CliError {
    message: String,
    kind: ErrorKind,
}

impl CliError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            kind: ErrorKind::Internal,
        }
    }

    pub fn with_kind(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            kind,
        }
    }

    /// Bad invocation: argument shape, unknown option, malformed JSON.
    pub fn usage(message: impl Into<String>) -> Self {
        Self::with_kind(ErrorKind::Usage, message)
    }

    /// Well-formed request whose values are rejected.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::with_kind(ErrorKind::Invalid, message)
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::with_kind(ErrorKind::NotFound, message)
    }

    /// Refused because the session is read-only.
    pub fn read_only(message: impl Into<String>) -> Self {
        Self::with_kind(ErrorKind::ReadOnly, message)
    }

    pub fn json(command: &str, err: serde_json::Error) -> Self {
        Self::usage(format!("{command}: invalid JSON: {err}"))
    }

    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    pub fn message(&self) -> &str {
        &self.message
    }

    pub fn exit_code(&self) -> i32 {
        self.kind.exit_code()
    }

    /// One-line machine-readable rendering used by `--error-format json`.
    pub fn to_json(&self) -> String {
        serde_json::json!({
            "error": {
                "kind": self.kind.as_str(),
                "code": self.exit_code(),
                "message": self.message,
            }
        })
        .to_string()
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CliError {}

impl From<VectorSearchError> for CliError {
    fn from(err: VectorSearchError) -> Self {
        let kind = match &err {
            VectorSearchError::CollectionNotFound(_) => ErrorKind::NotFound,
            VectorSearchError::CollectionAlreadyExists(_) => ErrorKind::Exists,
            VectorSearchError::CollectionIncomplete { .. } => ErrorKind::Corrupt,
            VectorSearchError::CorruptData(_) => ErrorKind::Corrupt,
            VectorSearchError::CapacityExceeded { .. } => ErrorKind::Capacity,
            VectorSearchError::InsufficientSpace { .. } => ErrorKind::Capacity,
            VectorSearchError::Io(_) => ErrorKind::Io,
            VectorSearchError::Internal(_) => ErrorKind::Internal,
            VectorSearchError::Serialization(_) | VectorSearchError::Json(_) => {
                ErrorKind::Internal
            }
            VectorSearchError::InvalidCollectionName(_)
            | VectorSearchError::InvalidConfig(_)
            | VectorSearchError::InvalidVectorDimension { .. }
            | VectorSearchError::InvalidPointId(_)
            | VectorSearchError::NonFiniteElement(_)
            | VectorSearchError::UnsupportedMetric(_)
            | VectorSearchError::Filter(_) => ErrorKind::Invalid,
        };
        Self::with_kind(kind, err.to_string())
    }
}

impl From<std::io::Error> for CliError {
    fn from(err: std::io::Error) -> Self {
        Self::with_kind(ErrorKind::Io, err.to_string())
    }
}

pub type Result<T> = std::result::Result<T, CliError>;
