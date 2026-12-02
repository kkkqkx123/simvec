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

use crate::storage::vectors::{VectorDtypeMeta, Vectors};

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

    /// Whether `global_slot` carries a vector for this source.
    ///
    /// The graph-building and repair paths guard neighbor lists with "is this
    /// slot usable" checks that never look at the value. The default answers
    /// through [`Self::get`] (zero-copy for mmap/F32), and typed sources
    /// override it with a metadata-only probe so the guard costs no decode —
    /// which is what keeps build/heal decode counts proportional to the node
    /// count instead of the candidate count. A `true` here does not promise
    /// the payload decodes; [`Self::distance_to`] / [`Self::distance_between`]
    /// still return `None` for an undecodable blob.
    fn has_vector(&self, global_slot: u64) -> bool {
        self.get(global_slot).is_some()
    }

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

    /// Cosine fast path with a precomputed query norm (one norm per search
    /// instead of one per candidate). Default delegates to [`Self::distance_to`]
    /// so sources without a scratch override keep exact behavior; mmap and
    /// named blob sources override this to route the candidate side through
    /// the per-kernel cached-norm loop with zero extra allocation.
    fn distance_to_with_query_norm(
        &self,
        global_slot: u64,
        query: &[f32],
        query_norm: Option<f32>,
        metric: crate::types::DistanceMetric,
    ) -> Option<f32> {
        let v = self.get(global_slot)?;
        Some(crate::distance::distance_with_query_norm(
            metric, query, &v, query_norm,
        ))
    }

    /// Internal distance between two *stored* vectors. Returns `None` when
    /// either slot is absent.
    ///
    /// Graph construction and repair need node→node distances (neighbor
    /// selection, reverse-link overflow, deletion healing). Without this the
    /// callers must `get()` both sides and call `distance()` themselves, which
    /// for a typed source means one heap allocation per pair — quadratic in
    /// the layer cap. The default materializes both through [`Self::get`]
    /// (still zero-copy for mmap/F32 sources); typed sources override it to
    /// decode into two reused scratches, so a pair costs no allocation.
    ///
    /// Must agree with `distance(metric, &get(a)?, &get(b)?)` bit-for-bit
    /// within the 1e-4 kernel tolerance.
    fn distance_between(
        &self,
        a: u64,
        b: u64,
        metric: crate::types::DistanceMetric,
    ) -> Option<f32> {
        let va = self.get(a)?;
        let vb = self.get(b)?;
        Some(crate::distance::distance(metric, &va, &vb))
    }
}

/// Zero-copy access over an immutable snapshot of dense `vectors.bin` segments.
/// This is the dense collection's authoritative source and preserves the
/// historical behaviour exactly.
pub(crate) struct MmapVectorAccess<'a> {
    pub segments: &'a [Arc<Mmap>],
    pub segment_slots: u32,
    pub dim: usize,
    dtype: VectorDtypeMeta,
}

thread_local! {
    /// Two reusable decode buffers: one for query-to-row distances, both for
    /// node-to-node distances during graph construction and repair.
    static MMAP_SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

impl<'a> MmapVectorAccess<'a> {
    #[cfg(test)]
    pub(crate) fn new(segments: &'a [Arc<Mmap>], segment_slots: u32, dim: usize) -> Self {
        Self::new_with_dtype(segments, segment_slots, dim, VectorDtypeMeta::default())
    }

    pub(crate) fn new_with_dtype(
        segments: &'a [Arc<Mmap>],
        segment_slots: u32,
        dim: usize,
        dtype: VectorDtypeMeta,
    ) -> Self {
        Self {
            segments,
            segment_slots,
            dim,
            dtype,
        }
    }

    fn decode_into(&self, global_slot: u64, out: &mut Vec<f32>) -> Option<()> {
        let bytes = Vectors::read_slot_bytes(
            self.segments,
            global_slot,
            self.segment_slots,
            self.dim,
            self.dtype,
        )?;
        crate::distance::dtype::decode_typed_into(
            self.dtype.dtype,
            self.dim,
            bytes,
            self.dtype.params(),
            out,
        )
        .ok()
    }
}

impl VectorAccess for MmapVectorAccess<'_> {
    fn get(&self, global_slot: u64) -> Option<Cow<'_, [f32]>> {
        Vectors::read_slot_cow(
            self.segments,
            global_slot,
            self.segment_slots,
            self.dim,
            self.dtype,
        )
        .ok()
        .flatten()
    }

    fn distance_to(
        &self,
        global_slot: u64,
        query: &[f32],
        metric: crate::types::DistanceMetric,
    ) -> Option<f32> {
        if self.dtype.dtype == crate::types::VectorDataType::F32 {
            let v = Vectors::read_slot(self.segments, global_slot, self.segment_slots, self.dim)?;
            return Some(crate::distance::distance(metric, query, v));
        }
        MMAP_SCRATCH.with(|cell| {
            let mut pair = cell.borrow_mut();
            self.decode_into(global_slot, &mut pair.0)?;
            Some(crate::distance::distance(metric, query, &pair.0))
        })
    }

    fn distance_to_with_query_norm(
        &self,
        global_slot: u64,
        query: &[f32],
        query_norm: Option<f32>,
        metric: crate::types::DistanceMetric,
    ) -> Option<f32> {
        if query_norm.is_none() {
            return self.distance_to(global_slot, query, metric);
        }
        if self.dtype.dtype == crate::types::VectorDataType::F32 {
            let v = Vectors::read_slot(self.segments, global_slot, self.segment_slots, self.dim)?;
            return Some(crate::distance::distance_with_query_norm(
                metric, query, v, query_norm,
            ));
        }
        MMAP_SCRATCH.with(|cell| {
            let mut pair = cell.borrow_mut();
            self.decode_into(global_slot, &mut pair.0)?;
            Some(crate::distance::distance_with_query_norm(
                metric,
                query,
                &pair.0,
                query_norm,
            ))
        })
    }

    fn distance_between(
        &self,
        a: u64,
        b: u64,
        metric: crate::types::DistanceMetric,
    ) -> Option<f32> {
        if self.dtype.dtype == crate::types::VectorDataType::F32 {
            let va = Vectors::read_slot(self.segments, a, self.segment_slots, self.dim)?;
            let vb = Vectors::read_slot(self.segments, b, self.segment_slots, self.dim)?;
            return Some(crate::distance::distance(metric, va, vb));
        }
        MMAP_SCRATCH.with(|cell| {
            let mut pair = cell.borrow_mut();
            self.decode_into(a, &mut pair.0)?;
            self.decode_into(b, &mut pair.1)?;
            Some(crate::distance::distance(metric, &pair.0, &pair.1))
        })
    }
}
