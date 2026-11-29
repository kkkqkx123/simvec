//! Pluggable read access to f32 vectors for ANN graph traversal.
//!
//! Mirrors qdrant's `VectorStorageRead`: the graph stores only topology, and
//! the vectors are borrowed from an authoritative source at query/build time.
//! This decouples `HnswIndex` from the dense `vectors.bin` mmap layout so a
//! named dense space can serve graph probes straight from its authoritative
//! columnar blob store — removing the duplicated `ann/vectors.bin` copy.
//!
//! [`VectorAccess::get`] returns a [`Cow`]: zero-copy borrow for raw f32 rows
//! (dense mmap, F32 named blobs) and an owned decode for typed named blobs.
//! Distances are computed immediately from the returned slice, so the borrow
//! never escapes the caller's stack frame.

use std::borrow::Cow;
use std::sync::Arc;

use memmap2::Mmap;

use crate::storage::vectors::Vectors;

/// Read-only, slot-addressed access to the f32 vectors an ANN graph traverses.
///
/// `Sync` is required because multi-worker builds share one source across
/// scoped threads. All implementations are immutable snapshots, so this is
/// sound: concurrent `get` calls only read backing storage.
pub(crate) trait VectorAccess: Sync {
    /// The f32 vector stored at `global_slot`, or `None` when the slot is
    /// absent (tombstoned, undecodable, or outside the source's range).
    /// Typed sources materialize into an owned `Vec` here (retrieve path);
    /// distance hot paths should prefer [`Self::distance_to`].
    fn get(&self, global_slot: u64) -> Option<Cow<'_, [f32]>>;

    /// Internal distance (lower = nearer) from `query` to the vector stored at
    /// `global_slot`. Default materializes via [`Self::get`] — zero-copy for
    /// mmap/F32 sources. Typed sources override this to decode into a reused
    /// scratch *inside the call* so the decoded slice never escapes, avoiding
    /// a heap allocation per visited candidate.
    fn distance_to(
        &self,
        global_slot: u64,
        query: &[f32],
        metric: crate::types::DistanceMetric,
    ) -> Option<f32> {
        let v = self.get(global_slot)?;
        Some(crate::distance::distance(metric, query, &v))
    }
}

/// Zero-copy access over an immutable snapshot of dense `vectors.bin` segments.
/// This is the dense collection's authoritative source and preserves the
/// historical behaviour exactly.
pub(crate) struct MmapVectorAccess<'a> {
    pub segments: &'a [Arc<Mmap>],
    pub segment_slots: u32,
    pub dim: usize,
}

impl<'a> MmapVectorAccess<'a> {
    pub(crate) fn new(segments: &'a [Arc<Mmap>], segment_slots: u32, dim: usize) -> Self {
        Self {
            segments,
            segment_slots,
            dim,
        }
    }
}

impl VectorAccess for MmapVectorAccess<'_> {
    fn get(&self, global_slot: u64) -> Option<Cow<'_, [f32]>> {
        Vectors::read_slot(self.segments, global_slot, self.segment_slots, self.dim)
            .map(Cow::Borrowed)
    }
}
