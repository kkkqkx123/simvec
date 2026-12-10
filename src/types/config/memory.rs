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
    Cold,
    #[default]
    Cached,
    Pinned,
}

impl Memory {
    pub fn as_name(self) -> &'static str {
        match self {
            Self::Cold => "cold",
            Self::Cached => "cached",
            Self::Pinned => "pinned",
        }
    }

    /// Legacy on-disk flag mapping for page-cached components: on-disk data
    /// is lazily paged, in-memory data is primed but evictable.
    pub fn from_on_disk(on_disk: bool) -> Self {
        if on_disk { Self::Cold } else { Self::Cached }
    }

    /// Legacy on-disk flag mapping for heap components whose in-memory form
    /// is fully materialized: on-disk data is lazily loaded, in-memory data
    /// is pinned.
    pub fn from_on_disk_heap(on_disk: bool) -> Self {
        if on_disk { Self::Cold } else { Self::Pinned }
    }

    /// Resolve the new placement against a legacy on-disk flag. The new
    /// field wins when set; otherwise the legacy flag applies; otherwise
    /// no placement is requested and the caller falls back to its default.
    pub fn resolve(new: Option<Self>, legacy_on_disk: Option<bool>) -> Option<Self> {
        new.or_else(|| legacy_on_disk.map(Self::from_on_disk))
    }

    /// Heap variant of [`Self::resolve`] for components whose in-memory
    /// form lives fully on the heap.
    pub fn resolve_heap(new: Option<Self>, legacy_on_disk: Option<bool>) -> Option<Self> {
        new.or_else(|| legacy_on_disk.map(Self::from_on_disk_heap))
    }

    /// Whether cold data stays on disk and faults on first use.
    pub fn is_cold(self) -> bool {
        matches!(self, Self::Cold)
    }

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

/// Reject pinned placement for payload storage. Payload pages are the
/// second-largest component and must stay evictable.
pub fn validate_payload_memory(memory: &Memory) -> Result<()> {
    if matches!(memory, Memory::Pinned) {
        return Err(VectorSearchError::InvalidConfig(
            "pinned memory placement is not supported for payload storage".to_string(),
        ));
    }
    Ok(())
}
