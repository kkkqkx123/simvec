use serde::{Deserialize, Serialize};

use crate::error::{Result, VectorSearchError};

/// Memory placement of a storage component.
///
/// Cold keeps data on disk and pages it in on demand. Cached keeps data on
/// disk but primes the page cache on load, so the first query is fast while
/// idle data may still be evicted. Pinned locks data in RAM and requires the
/// component to fit in memory at all times.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Memory {
    /// Stays on disk and pages in on demand.
    Cold,
    /// Default placement; primes the page cache on load but may be evicted.
    #[default]
    Cached,
    /// Locked in RAM; the component must fit in memory at all times.
    Pinned,
}

impl Memory {
    /// Whether opening should prime the page cache with this component's
    /// files. Cold data faults on first use; cached and pinned data is
    /// touched once at open so the first query is fast.
    pub fn populate_on_open(self) -> bool {
        match self {
            Self::Cold => false,
            Self::Cached | Self::Pinned => true,
        }
    }
}

/// Reject pinned placement for dense vector storage. Pinned dense vectors
/// would lock the largest component in RAM, which defeats the mmap design
/// where only hot pages stay resident.
pub fn validate_dense_vector_memory(memory: &Memory) -> Result<()> {
    if matches!(memory, Memory::Pinned) {
        return Err(VectorSearchError::InvalidConfig(
            "pinned memory placement is not supported for dense vector storage".to_string(),
        ));
    }
    Ok(())
}
