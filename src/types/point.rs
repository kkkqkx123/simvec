use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::error::{Result, VectorSearchError};
use crate::filter_cond::PointId;
use crate::types::config::{VectorKind, DEFAULT_VECTOR_NAME};

/// JSON payload attached to a point.
pub type Payload = std::collections::HashMap<String, serde_json::Value>;

/// Flattened multi-vector payload. Keeping sub-vectors contiguous avoids one
/// allocation per token and lets scoring walk a single slice.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MultiVector {
    /// Sub-vectors concatenated back to back.
    pub flat: Vec<f32>,
    /// Dimension of each sub-vector.
    pub dim: usize,
}

impl MultiVector {
    /// Fallible constructor. Rejects ragged sub-vectors, zero dimensions and
    /// an empty set so an invalid payload cannot enter the store or a query.
    pub fn try_new(vectors: Vec<Vec<f32>>) -> Result<Self> {
        let dim = vectors.first().map_or(0, Vec::len);
        if dim == 0 {
            return Err(VectorSearchError::InvalidConfig(
                "multi vector requires at least one non-zero sub-vector".to_string(),
            ));
        }
        if vectors.iter().any(|v| v.len() != dim) {
            return Err(VectorSearchError::InvalidConfig(
                "multi vector sub-vectors must have equal length".to_string(),
            ));
        }
        Ok(Self {
            flat: vectors.into_iter().flatten().collect(),
            dim,
        })
    }

    /// Convenience constructor for trusted inputs; panics on malformed data.
    /// Use [`Self::try_new`] at any untrusted boundary.
    pub fn new(vectors: Vec<Vec<f32>>) -> Self {
        Self::try_new(vectors).expect("invalid multi vector")
    }

    /// Iterates the sub-vectors of the flattened storage.
    pub fn vectors(&self) -> impl Iterator<Item = &[f32]> {
        self.flat.chunks_exact(self.dim)
    }

    /// Number of sub-vectors.
    pub fn count(&self) -> usize {
        self.flat.len() / self.dim
    }
}

/// Payload of one vector space.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum VectorData {
    /// Dense vector of floats.
    Dense(Vec<f32>),
    /// Sparse vector with sorted non-zero indices and paired values.
    Sparse {
        /// Sorted non-zero dimension indices.
        indices: Vec<u32>,
        /// Non-zero values paired with `indices`.
        values: Vec<f32>,
    },
    /// Flattened multi-vector payload.
    Multi(MultiVector),
}

impl VectorData {
    /// The [`VectorKind`] this payload shape maps to.
    pub fn kind(&self) -> VectorKind {
        match self {
            VectorData::Dense(_) => VectorKind::Dense,
            VectorData::Sparse { .. } => VectorKind::Sparse,
            VectorData::Multi(_) => VectorKind::Multi,
        }
    }

    /// Wraps a dense vector.
    pub fn dense(vector: Vec<f32>) -> Self {
        Self::Dense(vector)
    }

    /// Wraps a sparse vector from parallel index/value lists.
    pub fn sparse(indices: Vec<u32>, values: Vec<f32>) -> Self {
        Self::Sparse { indices, values }
    }

    /// Fallible multi-vector constructor for untrusted payloads.
    pub fn try_multi(vectors: Vec<Vec<f32>>) -> Result<Self> {
        Ok(Self::Multi(MultiVector::try_new(vectors)?))
    }

    /// Convenience wrapper for [`MultiVector::new`]; panics on malformed data.
    pub fn multi(vectors: Vec<Vec<f32>>) -> Self {
        Self::Multi(MultiVector::new(vectors))
    }

    /// Sort sparse pairs by index so callers do not have to pre-sort input.
    /// Length, uniqueness and finiteness are still checked by [`Self::validate`].
    pub fn normalized(self) -> Self {
        match self {
            VectorData::Sparse {
                mut indices,
                mut values,
            } => {
                let mut pairs: Vec<(u32, f32)> = indices.drain(..).zip(values.drain(..)).collect();
                pairs.sort_unstable_by_key(|(index, _)| *index);
                let (indices, values) = pairs.into_iter().unzip();
                Self::Sparse { indices, values }
            }
            other => other,
        }
    }

    /// Validate the payload shape against the space parameters.
    pub fn validate(&self, dim: usize, max_vectors: usize) -> Result<()> {
        match self {
            VectorData::Dense(vector) => {
                if vector.len() != dim {
                    return Err(VectorSearchError::InvalidVectorDimension {
                        expected: dim,
                        actual: vector.len(),
                    });
                }
                validate_finite(vector)?;
            }
            VectorData::Sparse { indices, values } => {
                if indices.len() != values.len() {
                    return Err(VectorSearchError::InvalidConfig(format!(
                        "sparse indices length {} must equal values length {}",
                        indices.len(),
                        values.len()
                    )));
                }
                // Empty sparse vectors are valid: they contribute no postings
                // and an empty sparse query returns an empty result set.
                let mut seen = std::collections::HashSet::with_capacity(indices.len());
                for index in indices.iter() {
                    if !seen.insert(*index) {
                        return Err(VectorSearchError::InvalidConfig(
                            "sparse indices must be unique".to_string(),
                        ));
                    }
                }
                if let Some(&last) = indices.last() {
                    // `SPARSE_DIM_BOUND` is `u32::MAX + 1` on 64-bit and
                    // `u32::MAX` on 32-bit/wasm targets, so compare with `>`
                    // to admit every u32 term id on both pointer widths.
                    if last as usize > dim {
                        return Err(VectorSearchError::InvalidVectorDimension {
                            expected: dim,
                            actual: last as usize,
                        });
                    }
                }
                // Negative weights are allowed: there is no posting pruning,
                // so negative contributions cannot hide valid candidates.
                validate_finite(values)?;
            }
            VectorData::Multi(multi) => {
                if multi.dim == 0 {
                    return Err(VectorSearchError::InvalidConfig(
                        "multi vector requires a non-zero sub-vector dimension".to_string(),
                    ));
                }
                if multi.flat.is_empty() {
                    return Err(VectorSearchError::InvalidConfig(
                        "multi vector must contain at least one sub-vector".to_string(),
                    ));
                }
                if multi.flat.len() % multi.dim != 0 {
                    return Err(VectorSearchError::InvalidConfig(
                        "multi vector flat payload is ragged".to_string(),
                    ));
                }
                let count = multi.count();
                if count > max_vectors {
                    return Err(VectorSearchError::InvalidConfig(format!(
                        "multi vector count {count} exceeds configured limit {max_vectors}"
                    )));
                }
                if multi.dim != dim {
                    return Err(VectorSearchError::InvalidVectorDimension {
                        expected: dim,
                        actual: multi.dim,
                    });
                }
                validate_finite(&multi.flat)?;
            }
        }
        Ok(())
    }
}

fn validate_finite(values: &[f32]) -> Result<()> {
    for (i, value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(VectorSearchError::NonFiniteElement(i));
        }
    }
    Ok(())
}

/// Borrowed view of a [`VectorData`].
///
/// The exact-scan stores keep variable-length payloads in an mmap'd blob file
/// and score straight out of the mapping, so the read paths work on this view
/// instead of materializing an owned payload per candidate. `to_data()`
/// converts back at the API boundary, where an owned value is required.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VectorView<'a> {
    /// Borrowed dense vector.
    Dense(&'a [f32]),
    /// Borrowed sparse vector.
    Sparse {
        /// Sorted non-zero dimension indices.
        indices: &'a [u32],
        /// Non-zero values paired with `indices`.
        values: &'a [f32],
    },
    /// Borrowed flattened multi-vector.
    Multi {
        /// Contiguous sub-vectors of `dim` elements each.
        flat: &'a [f32],
        /// Dimension of each sub-vector.
        dim: usize,
    },
}

impl<'a> VectorView<'a> {
    /// The [`VectorKind`] this view shape maps to.
    pub fn kind(&self) -> VectorKind {
        match self {
            VectorView::Dense(_) => VectorKind::Dense,
            VectorView::Sparse { .. } => VectorKind::Sparse,
            VectorView::Multi { .. } => VectorKind::Multi,
        }
    }

    /// Materialize an owned payload (fetch paths, snapshot writes).
    pub fn to_data(&self) -> VectorData {
        match self {
            VectorView::Dense(values) => VectorData::Dense(values.to_vec()),
            VectorView::Sparse { indices, values } => VectorData::Sparse {
                indices: indices.to_vec(),
                values: values.to_vec(),
            },
            VectorView::Multi { flat, dim } => VectorData::Multi(MultiVector {
                flat: flat.to_vec(),
                dim: *dim,
            }),
        }
    }

    /// Sub-vector iterator for the multi variant; empty for the others.
    pub fn vectors(&self) -> impl Iterator<Item = &'a [f32]> {
        let (flat, dim) = match self {
            VectorView::Multi { flat, dim } => (*flat, *dim),
            _ => (&[] as &[f32], 1usize),
        };
        flat.chunks_exact(dim.max(1))
    }

    /// Number of sub-vectors (multi) or pairs/elements (dense/sparse).
    pub fn len(&self) -> usize {
        match self {
            VectorView::Dense(values) => values.len(),
            VectorView::Sparse { indices, .. } => indices.len(),
            VectorView::Multi { flat, dim } => flat.len() / (*dim).max(1),
        }
    }

    /// True when the view holds no vector data.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A point carries one vector per declared space. The default space is used
/// by single-space collections and by the dense storage/WAL paths; named
/// collections simply add more entries to the same map.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorPoint {
    /// Unique point identifier.
    pub id: PointId,
    /// One vector payload per declared space, keyed by space name.
    pub vectors: BTreeMap<String, VectorData>,
    /// Optional JSON payload attached to the point.
    pub payload: Option<Payload>,
}

impl VectorPoint {
    /// Build a dense single-space point.
    pub fn new(id: impl Into<PointId>, vector: Vec<f32>) -> Self {
        Self::with_data(id, VectorData::Dense(vector))
    }

    /// Build a point carrying the payload of one space.
    pub fn with_data(id: impl Into<PointId>, data: VectorData) -> Self {
        Self {
            id: id.into(),
            vectors: BTreeMap::from([(DEFAULT_VECTOR_NAME.to_string(), data)]),
            payload: None,
        }
    }

    /// Build a point carrying one named-space vector.
    pub fn with_named(id: impl Into<PointId>, space: impl Into<String>, data: VectorData) -> Self {
        Self {
            id: id.into(),
            vectors: BTreeMap::from([(space.into(), data)]),
            payload: None,
        }
    }

    /// Attach or replace one named space.
    pub fn with_named_vector(mut self, space: impl Into<String>, data: VectorData) -> Self {
        self.vectors.insert(space.into(), data);
        self
    }

    /// Replace the default space's dense vector, preserving other spaces.
    pub fn set_dense(&mut self, vector: Vec<f32>) {
        self.vectors
            .insert(DEFAULT_VECTOR_NAME.to_string(), VectorData::Dense(vector));
    }

    /// Sort every sparse space so merge-based scoring is always valid.
    /// Dense and multi spaces are identity and need no copy.
    pub fn normalize(&mut self) {
        for data in self.vectors.values_mut() {
            if let VectorData::Sparse { indices, values } = data {
                let mut pairs: Vec<(u32, f32)> = indices.drain(..).zip(values.drain(..)).collect();
                pairs.sort_unstable_by_key(|(index, _)| *index);
                indices.extend(pairs.iter().map(|(index, _)| *index));
                values.extend(pairs.iter().map(|(_, value)| *value));
            }
        }
    }

    /// Default-space vector, empty when the point has no dense default space.
    pub fn vector(&self) -> &[f32] {
        match self.vectors.get(DEFAULT_VECTOR_NAME) {
            Some(VectorData::Dense(vector)) => vector,
            _ => &[],
        }
    }

    /// Default-space payload of any kind.
    pub fn data(&self) -> Option<&VectorData> {
        self.vectors.get(DEFAULT_VECTOR_NAME)
    }

    /// Payload of one named space.
    pub fn space(&self, name: &str) -> Option<&VectorData> {
        self.vectors.get(name)
    }

    /// Kind of the default space, or the first space for named-only points.
    pub fn point_kind(&self) -> Option<VectorKind> {
        self.vectors
            .get(DEFAULT_VECTOR_NAME)
            .or_else(|| self.vectors.values().next())
            .map(VectorData::kind)
    }

    /// Replaces the whole payload map.
    pub fn with_payload(mut self, payload: Payload) -> Self {
        self.payload = Some(payload);
        self
    }

    /// Adds or overwrites one payload field.
    pub fn with_payload_kv(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        let payload = self.payload.get_or_insert_with(HashMap::new);
        payload.insert(key.into(), value);
        self
    }

    /// Dense dimension of the default space, or the multi sub-vector width; 0 otherwise.
    pub fn dimension(&self) -> usize {
        match self.vectors.get(DEFAULT_VECTOR_NAME) {
            Some(VectorData::Dense(vector)) => vector.len(),
            Some(VectorData::Multi(multi)) => multi.dim,
            _ => 0,
        }
    }
}

/// A batch of points for one apply/snapshot call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorPoints {
    /// Points included in this batch.
    pub points: Vec<VectorPoint>,
}

impl VectorPoints {
    /// Wraps a batch.
    pub fn new(points: Vec<VectorPoint>) -> Self {
        Self { points }
    }

    /// True when the batch is empty.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Number of points in the batch.
    pub fn len(&self) -> usize {
        self.points.len()
    }
}

impl From<Vec<VectorPoint>> for VectorPoints {
    fn from(points: Vec<VectorPoint>) -> Self {
        Self::new(points)
    }
}
