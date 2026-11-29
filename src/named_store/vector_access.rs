//! Authoritative vector source for a named dense space's ANN graph.
//!
//! Implements [`VectorAccess`] by resolving a global slot through the live
//! slot table (`Inner.points`) to a per-space blob handle, then decoding the
//! authoritative columnar blob. F32 blobs are zero-copy borrowed; typed blobs
//! are decoded into an owned buffer. This is what lets `SpaceAnn` drop its
//! duplicate `ann/vectors.bin`.

use std::borrow::Cow;

use crate::distance::dtype::QuantParams;
use crate::index::VectorAccess;
use crate::storage::point_blobs::{decode_vector, decode_vector_typed};
use crate::storage::segmented_blobs::SegmentedBlobsReader;
use crate::types::VectorDataType;
use crate::types::VectorView;

use super::{Inner, NamedPoint, NamedStore};

thread_local! {
    /// Reused decode buffer for typed ANN scoring. Thread-local so the access
    /// source stays `Sync`; the slice borrowed from it never escapes the
    /// `with` closure (the result is a copied `f32` distance).
    static SCORE_SCRATCH: std::cell::RefCell<Vec<f32>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

impl NamedStore {
    /// Incrementally maintain every dense space's ANN graph for the slots
    /// touched by a committed write batch. `insert` slots are freshly
    /// written points; `heal` slots are newly tombstoned (overwritten or
    /// deleted) points. Only trained graphs are updated; an untrained space
    /// is rebuilt at the next checkpoint. All work happens under the caller's
    /// `inner` lock so the authoritative vectors are stable.
    pub(super) fn sync_ann_incremental(
        &self,
        inner: &Inner,
        insert: &[u32],
        heal: &[u32],
    ) {
        if self.ann.load().is_empty() {
            return;
        }
        let ann = self.ann.load();
        for (name, index) in ann.iter() {
            if !index.is_trained() {
                continue;
            }
            let Some((space_idx, dim, dtype, qparams)) = self.vector_access_params(name) else {
                continue;
            };
            let column = self.blobs.load().get(name).cloned();
            let Some(column) = column else { continue };
            let reader = column.reader();
            let access = NamedVectorAccess::new(inner, reader, space_idx, dim, dtype, qparams);
            for &slot in insert {
                if let Some(vector) = access.get(slot as u64) {
                    index.insert_point(slot, &vector, &access);
                }
            }
            for &slot in heal {
                index.delete_point(slot, &access);
            }
        }
    }

    /// Resolve the non-borrowing parameters needed to build a
    /// [`NamedVectorAccess`] for `space`. The caller binds the column Arc
    /// locally (via `space_blobs`) and creates the reader, so the reader's
    /// borrow is tied to that local binding rather than a temporary.
    pub(crate) fn vector_access_params(
        &self,
        space: &str,
    ) -> Option<(u16, usize, VectorDataType, QuantParams)> {
        let space_idx = self.order_of(space)?;
        let dim = self.spaces.get(space).map(|m| m.vector_size)?;
        let (dtype, dtype_params) = self
            .dtype_map
            .get(space)
            .copied()
            .unwrap_or((VectorDataType::F32, Default::default()));
        Some((
            space_idx,
            dim,
            dtype,
            QuantParams {
                scale: dtype_params.scale,
                zero_point: dtype_params.zero_point,
            },
        ))
    }
}

/// Borrowed view over one dense space's authoritative vectors.
///
/// Holds a read guard on the space's blob column (a consistent snapshot for
/// the duration of a probe/build) plus a reference to the live slot table.
/// The guard is `Sync` because the underlying segment state is behind a
/// `RwLock`, so multi-worker builds may share this source.
pub(crate) struct NamedVectorAccess<'a> {
    points: &'a [Option<NamedPoint>],
    reader: SegmentedBlobsReader<'a>,
    space_idx: u16,
    // Dimensionality is carried by the blob header itself on decode; kept in
    // the constructor signature to stay symmetric with build call sites.
    _dim: usize,
    dtype: VectorDataType,
    params: QuantParams,
}

impl<'a> NamedVectorAccess<'a> {
    pub(crate) fn new(
        inner: &'a Inner,
        reader: SegmentedBlobsReader<'a>,
        space_idx: u16,
        dim: usize,
        dtype: VectorDataType,
        params: QuantParams,
    ) -> Self {
        Self {
            points: &inner.points,
            reader,
            space_idx,
            _dim: dim,
            dtype,
            params,
        }
    }
}

impl VectorAccess for NamedVectorAccess<'_> {
    fn get(&self, global_slot: u64) -> Option<Cow<'_, [f32]>> {
        let point: &NamedPoint = self.points.get(global_slot as usize)?.as_ref()?;
        let blob = *point.blobs.get(&self.space_idx)?;
        let bytes = self.reader.bytes(blob)?;
        if self.dtype == VectorDataType::F32 {
            match decode_vector(bytes)? {
                VectorView::Dense(values) => Some(Cow::Borrowed(values)),
                _ => None,
            }
        } else {
            match decode_vector_typed(bytes, self.params).ok()? {
                crate::types::VectorData::Dense(values) => Some(Cow::Owned(values)),
                _ => None,
            }
        }
    }

    /// Typed zero-allocation path: decode into a reused thread-local scratch
    /// and score within the same `with` closure so the borrowed slice never
    /// escapes. F32 stays zero-copy via `decode_vector`. This is the hot path
    /// for ANN probes, replacing `get()` + `distance()` per visited node.
    fn distance_to(
        &self,
        global_slot: u64,
        query: &[f32],
        metric: crate::types::DistanceMetric,
    ) -> Option<f32> {
        let point: &NamedPoint = self.points.get(global_slot as usize)?.as_ref()?;
        let blob = *point.blobs.get(&self.space_idx)?;
        let bytes = self.reader.bytes(blob)?;
        if self.dtype == VectorDataType::F32 {
            let view = decode_vector(bytes)?;
            match view {
                VectorView::Dense(values) => Some(crate::distance::distance(metric, query, values)),
                _ => None,
            }
        } else {
            SCORE_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                let view =
                    crate::storage::point_blobs::view_for_score(bytes, self.dtype, self.params, &mut scratch)?;
                match view {
                    VectorView::Dense(values) => {
                        Some(crate::distance::distance(metric, query, values))
                    }
                    _ => None,
                }
            })
        }
    }
}
