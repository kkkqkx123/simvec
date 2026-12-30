use serde::{Deserialize, Serialize};

use crate::error::{Result, VectorSearchError};

/// Memory placement of a storage component.
///
/// Cold keeps data on disk and pages it in on demand. Cached keeps data on
/// disk but primes the page cache on load, so the first query is fast while
/// idle data may still be evicted. `Pinned` is retained only as a
/// deserialization-compatible alias for `Cached`: it primes the page cache
/// the same way and never locks pages in RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Memory {
    /// Default placement; pages in on demand.
    #[default]
    Cold,
    /// Primes the page cache on load; pages remain evictable.
    Cached,
    /// Compatibility alias for `Cached` from configurations written before
    /// pinned placement was removed. Does not call `mlock`; pages remain
    /// evictable. Dense vector storage rejects this placement.
    #[serde(alias = "pinned", alias = "Pinned")]
    Pinned,
}

impl Memory {
    /// Whether opening should prime the page cache with this component's
    /// files. Cold data faults on first use; cached (and legacy pinned) data
    /// is touched once at open so the first query is fast.
    pub fn populate_on_open(self) -> bool {
        match self {
            Self::Cold => false,
            Self::Cached | Self::Pinned => true,
        }
    }
}

/// Reject pinned placement for dense vector storage. Dense vectors are the
/// largest component and locking them in RAM would defeat the mmap design
/// where only hot pages stay resident. `Pinned` is still accepted for other
/// components as a `Cached` alias so older configuration files deserialize.
pub fn validate_dense_vector_memory(memory: &Memory) -> Result<()> {
    if matches!(memory, Memory::Pinned) {
        return Err(VectorSearchError::InvalidConfig(
            "pinned memory placement is not supported for dense vector storage".to_string(),
        ));
    }
    Ok(())
}
