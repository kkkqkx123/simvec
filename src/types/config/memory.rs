use serde::{Deserialize, Serialize};

/// Memory placement of a storage component.
///
/// Cold keeps data on disk and pages it in on demand. Cached keeps data on
/// disk but primes the page cache on load, so the first query is fast while
/// idle data may still be evicted. Neither placement locks pages in RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Memory {
    /// Default placement; pages in on demand.
    #[default]
    Cold,
    /// Primes the page cache on load; pages remain evictable.
    Cached,
}

impl Memory {
    /// Whether opening should prime the page cache with this component's
    /// files. Cold data faults on first use; cached data is touched once at
    /// open so the first query is fast.
    pub fn populate_on_open(self) -> bool {
        match self {
            Self::Cold => false,
            Self::Cached => true,
        }
    }
}
