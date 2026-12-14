use super::CollectionStore;

#[cfg(test)]
use std::sync::atomic::Ordering as AtomicOrdering;

mod checkpoint;
mod index;
mod quota;

impl CollectionStore {
    /// Whether the tombstone ratio has crossed the compaction threshold.
    ///
    /// The engine polls this after mutations and schedules a background
    /// compaction; visibility of data never depends on compaction having run.
    pub fn needs_compaction(&self) -> bool {
        !self
            .segments_needing_compaction(self.storage.compaction_threshold)
            .is_empty()
    }

    /// Whether the WAL has grown past the checkpoint threshold.
    ///
    /// Tombstone-driven compaction never fires on insert-heavy workloads, so
    /// this size-based trigger is what bounds replay time and log growth.
    pub fn needs_checkpoint(&self) -> bool {
        self.wal.appended_bytes() >= self.storage.wal_checkpoint_bytes
    }

    /// Test-only: whether the store write lock is currently free.
    #[cfg(test)]
    pub(crate) fn write_lock_free(&self) -> bool {
        match self.inner.try_write() {
            Some(guard) => {
                drop(guard);
                true
            }
            None => false,
        }
    }

    /// Test-only: whether the store read lock is currently free.
    #[cfg(test)]
    pub(crate) fn read_lock_free(&self) -> bool {
        match self.inner.try_read() {
            Some(guard) => {
                drop(guard);
                true
            }
            None => false,
        }
    }

    /// Test-only: how many segment flush passes have run, counted per segment.
    #[cfg(test)]
    pub(crate) fn segment_flushes(&self) -> u64 {
        self.segment_flushes.load(AtomicOrdering::Relaxed)
    }
}
