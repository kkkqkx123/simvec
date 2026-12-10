use serde::{Deserialize, Serialize};

use crate::error::{Result, VectorSearchError};

mod dtype;
mod index;
mod memory;
mod quantization;
mod storage;
mod vectors;

pub use self::dtype::*;
pub use self::index::*;
pub use self::memory::*;
pub use self::quantization::*;
pub use self::storage::*;
pub use self::vectors::*;

pub type CollectionName = String;

/// Largest dense dimension accepted at creation. Oversized configs fail
/// fast instead of allocating an unusable segment.
pub const MAX_VECTOR_SIZE: usize = 65536;

/// Byte quota pair for collection creation: crossing the soft limit only
/// warns and degrades background work, while growth past the hard limit
/// fails. Groups the two quota arguments creation entry points otherwise
/// thread as separate parameters; `None` on either side means no limit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct QuotaLimits {
    #[serde(default)]
    pub soft_bytes: Option<u64>,
    #[serde(default)]
    pub max_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CollectionConfig {
    pub vector_size: usize,
    pub distance: DistanceMetric,
    /// Collection vector kind; defaults to `Dense` for configs created
    /// before the field existed.
    #[serde(default)]
    pub kind: VectorKind,
    /// Collection vector layout. `Single` (default) interprets the
    /// `kind`/`vector_size`/`distance` fields above; `Named` carries its own
    /// per-space parameters and ignores those fields.
    #[serde(default)]
    pub vectors: VectorsConfig,
    /// Parameters for `VectorKind::Multi` collections; must be set when
    /// (and only when) `kind` is `Multi`.
    #[serde(default)]
    pub multi_config: Option<MultiConfig>,
    pub index: IndexConfig,
    pub quantization_config: Option<QuantizationConfig>,
    /// Optional admission cap on live points. When set, an upsert that would
    /// grow the live set past this limit fails with
    /// [`VectorSearchError::CapacityExceeded`](crate::error::VectorSearchError::CapacityExceeded)
    /// instead of silently allocating unbounded index memory. `None` = no cap.
    #[serde(default)]
    pub max_points: Option<u64>,
    /// Optional soft byte quota. Crossing it only warns and degrades
    /// background work; writes still succeed. `None` = no soft limit.
    #[serde(default)]
    pub soft_bytes: Option<u64>,
    /// Optional hard byte quota. A growth that would carry the estimate
    /// past this limit fails with `InsufficientSpace`. `None` = no cap.
    #[serde(default)]
    pub max_bytes: Option<u64>,
}

impl CollectionConfig {
    pub fn new(vector_size: usize, distance: DistanceMetric) -> Self {
        Self {
            vector_size,
            distance,
            kind: VectorKind::Dense,
            vectors: VectorsConfig::from([(
                DEFAULT_VECTOR_NAME.to_string(),
                VectorSpaceConfig::dense(vector_size, distance),
            )]),
            multi_config: None,
            index: IndexConfig::default(),
            quantization_config: None,
            max_points: None,
            soft_bytes: None,
            max_bytes: None,
        }
    }

    /// Declare a `VectorKind::Sparse` collection. Sparse ids live in an open
    /// `u32` domain, so there is no vocabulary-bound parameter; the legacy
    /// two-argument form is kept only as a JSON/binding boundary adapter and
    /// its size argument is ignored.
    pub fn with_sparse(distance: DistanceMetric) -> Self {
        let mut config = Self::new(SPARSE_DIM_BOUND, distance);
        config.kind = VectorKind::Sparse;
        config.vectors = VectorsConfig::from([(
            DEFAULT_VECTOR_NAME.to_string(),
            VectorSpaceConfig::sparse(distance),
        )]);
        config.index = IndexConfig::Flat;
        config
    }

    /// Declare a `VectorKind::Multi` collection.
    pub fn with_multi(vector_size: usize, distance: DistanceMetric, config: MultiConfig) -> Self {
        let mut result = Self::new(vector_size, distance);
        result.kind = VectorKind::Multi;
        result.multi_config = Some(config);
        result.vectors = VectorsConfig::from([(
            DEFAULT_VECTOR_NAME.to_string(),
            VectorSpaceConfig::multi(vector_size, distance, config),
        )]);
        result.index = IndexConfig::Flat;
        result
    }

    /// Validate every declared space. The single-space convenience fields
    /// are mirrors of the authoritative `vectors` map and are checked against
    /// it so a hand-written configuration cannot select two kinds at once.
    pub fn validate_kind(&self) -> Result<()> {
        if self.vectors.is_empty() {
            return Err(VectorSearchError::InvalidConfig(
                "collection must declare at least one vector space".to_string(),
            ));
        }
        for (name, space) in &self.vectors {
            // `_payloads` is the reserved directory for named collections'
            // payload stream; a space with that name would collide on disk.
            if name == "_payloads" {
                return Err(VectorSearchError::InvalidConfig(
                    "space name \"_payloads\" is reserved".to_string(),
                ));
            }
            match space {
                VectorSpaceConfig::Dense {
                    vector_size,
                    multi_config,
                    ..
                } => {
                    if *vector_size == 0 {
                        return Err(VectorSearchError::InvalidConfig(format!(
                            "space {name:?} vector_size must be >= 1"
                        )));
                    }
                    if *vector_size > MAX_VECTOR_SIZE {
                        return Err(VectorSearchError::InvalidConfig(format!(
                            "space {name:?} vector_size {} exceeds maximum {MAX_VECTOR_SIZE}",
                            *vector_size
                        )));
                    }
                    if let Some(memory) = space.memory() {
                        validate_dense_vector_memory(&memory).map_err(|e| {
                            VectorSearchError::InvalidConfig(format!("space {name:?}: {e}"))
                        })?;
                    }
                    if let Some(multi) = multi_config {
                        if multi.max_vectors_per_point == 0 {
                            return Err(VectorSearchError::InvalidConfig(format!(
                                "space {name:?} max_vectors_per_point must be >= 1"
                            )));
                        }
                    }
                }
                VectorSpaceConfig::Sparse {
                    distance,
                    modifier: _,
                    datatype,
                    ..
                } => {
                    validate_sparse_distance(*distance).map_err(|e| {
                        VectorSearchError::InvalidConfig(format!("space {name:?}: {e}"))
                    })?;
                    // Posting weights decode to f32 on read in this version,
                    // so only encodings with an f32 mapping are admitted.
                    // Binary has no sparse weight representation.
                    if matches!(datatype, VectorDataType::Binary) {
                        return Err(VectorSearchError::InvalidConfig(format!(
                            "space {name:?}: sparse datatype {} has no weight mapping",
                            datatype.as_name()
                        )));
                    }
                    if space.sparse_full_scan_threshold().is_some_and(|v| v == 0) {
                        return Err(VectorSearchError::InvalidConfig(format!(
                            "space {name:?} sparse full_scan_threshold must be >= 1 when set"
                        )));
                    }
                }
            }
        }
        // Index and quantization tiers are legal only for dense spaces:
        // sparse uses posting + exact and multi uses MaxSim, neither of which
        // has an ANN graph today. Multi quantization stays rejected in layers:
        // scalar needs no codebook but waits on the multi-quant gate, while
        // product needs a codebook training schedule first. Validate per space
        // so a named collection may mix an ANN dense space with an exact
        // sparse one.
        for (name, space) in &self.vectors {
            // Per-space settings override the collection tier. This lets a
            // mixed collection keep a sparse space on Flat while a dense
            // space still owns an ANN graph.
            let ann = !matches!(space.index().unwrap_or(&self.index), IndexConfig::Flat);
            let quantized = space
                .quantization()
                .or(self.quantization_config.as_ref())
                .is_some();
            if space.kind() != VectorKind::Dense && ann {
                return Err(VectorSearchError::InvalidConfig(format!(
                    "space {name:?} is {} and does not support ANN indexes; use IndexConfig::Flat",
                    space.kind().as_name()
                )));
            }
            if space.kind() != VectorKind::Dense && quantized {
                return Err(VectorSearchError::InvalidConfig(format!(
                    "space {name:?} is {} and does not support quantization",
                    space.kind().as_name()
                )));
            }
        }
        // Tier parameters are validated on every creation path, not just the
        // dense one: named and kind stores only run this entry point, so a
        // bad collection-level or per-space graph/quantization setting would
        // otherwise be persisted unchecked. The collection tier is inherited
        // by named spaces without an override, so it is always checked.
        // Collection-level quantization only serves single-space layouts
        // (named spaces carry their own); checking it against named spaces
        // would reject configurations that are otherwise honored exactly.
        // Dense-only callers re-validate what their store already checks,
        // which is idempotent.
        match &self.index {
            IndexConfig::Hnsw(hnsw) => hnsw.validate()?,
            IndexConfig::Ivf(Some(ivf)) => ivf.validate()?,
            IndexConfig::Ivf(None) | IndexConfig::Flat => {}
        }
        let inherited_quantization = if self.is_named_layout() {
            None
        } else {
            self.quantization_config.as_ref()
        };
        for (name, space) in &self.vectors {
            if space.kind() != VectorKind::Dense {
                continue;
            }
            if let Some(index) = space.index() {
                match index {
                    IndexConfig::Hnsw(hnsw) => hnsw.validate().map_err(|e| {
                        VectorSearchError::InvalidConfig(format!("space {name:?}: {e}"))
                    })?,
                    IndexConfig::Ivf(Some(ivf)) => ivf.validate().map_err(|e| {
                        VectorSearchError::InvalidConfig(format!("space {name:?}: {e}"))
                    })?,
                    IndexConfig::Ivf(None) | IndexConfig::Flat => {}
                }
            }
            if let Some(qc) = space.quantization().or(inherited_quantization) {
                qc.validate(space.vector_size()).map_err(|e| {
                    VectorSearchError::InvalidConfig(format!("space {name:?}: {e}"))
                })?;
            }
        }
        if !self.is_named_layout() {
            if let Some(space) = self.default_space() {
                if self.vector_size != space.vector_size()
                    || self.distance != space.distance()
                    || self.kind != space.kind()
                    || self.multi_config != space.multi_config()
                {
                    return Err(VectorSearchError::InvalidConfig(
                        "single-space fields disagree with the declared default space".to_string(),
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn with_ivf(mut self, ivf_config: IvfConfig) -> Self {
        self.index = IndexConfig::Ivf(Some(ivf_config));
        self
    }

    pub fn with_index_type(mut self, index_type: IndexType) -> Self {
        self.index = match index_type {
            IndexType::HNSW => IndexConfig::Hnsw(HnswConfig::default()),
            IndexType::IVF => IndexConfig::Ivf(None),
            IndexType::FLAT => IndexConfig::Flat,
        };
        self
    }

    pub fn with_hnsw(mut self, hnsw_config: HnswConfig) -> Self {
        self.index = IndexConfig::Hnsw(hnsw_config);
        self
    }

    pub fn index_type(&self) -> IndexType {
        self.index.index_type()
    }

    pub fn with_quantization(mut self, quantization_config: QuantizationConfig) -> Self {
        self.quantization_config = Some(quantization_config);
        self
    }

    /// Set the optional live-point admission cap.
    pub fn with_max_points(mut self, max_points: u64) -> Self {
        self.max_points = Some(max_points);
        self
    }

    /// Set the optional soft byte quota (warn only).
    pub fn with_soft_bytes(mut self, soft_bytes: u64) -> Self {
        self.soft_bytes = Some(soft_bytes);
        self
    }

    /// Set the optional hard byte quota (reject growth).
    pub fn with_max_bytes(mut self, max_bytes: u64) -> Self {
        self.max_bytes = Some(max_bytes);
        self
    }

    /// Validate the byte quota pair. Shared by every store creation path
    /// so dense, named, kind and memory engines reject the same bad pair.
    pub fn validate_quota(&self) -> Result<()> {
        if self.soft_bytes.is_some_and(|v| v == 0) {
            return Err(VectorSearchError::InvalidConfig(
                "soft_bytes must be >= 1 when set".to_string(),
            ));
        }
        if self.max_bytes.is_some_and(|v| v == 0) {
            return Err(VectorSearchError::InvalidConfig(
                "max_bytes must be >= 1 when set".to_string(),
            ));
        }
        if let (Some(soft), Some(hard)) = (self.soft_bytes, self.max_bytes) {
            if soft > hard {
                return Err(VectorSearchError::InvalidConfig(format!(
                    "soft_bytes {soft} must not exceed max_bytes {hard}"
                )));
            }
        }
        Ok(())
    }

}

/// Sparse scoring supports raw dot and normalized cosine only. Distance
/// metrics would require a different upper-bound scheme in the inverted
/// index and are rejected at configuration time.
pub fn validate_sparse_distance(distance: DistanceMetric) -> Result<()> {
    match distance {
        DistanceMetric::Dot | DistanceMetric::Cosine => Ok(()),
        DistanceMetric::Euclid | DistanceMetric::Manhattan => {
            Err(VectorSearchError::InvalidConfig(format!(
                "sparse collections do not support {distance:?} distance"
            )))
        }
    }
}

impl Default for CollectionConfig {
    fn default() -> Self {
        Self::new(1536, DistanceMetric::Cosine)
    }
}
