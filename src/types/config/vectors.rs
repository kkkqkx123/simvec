use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::{
    CollectionConfig, DistanceMetric, IndexConfig, Memory, QuantizationConfig, VectorDataType,
};

/// Name of the single vector space in a non-named collection. Named layouts
/// use their own explicit names; the default name keeps the dense storage and
/// WAL paths independent of whether a collection declares one space or many.
pub const DEFAULT_VECTOR_NAME: &str = "";

/// Sparse dimensions are open `u32` ids. Configurations do not declare a
/// vocabulary bound; this constant only gives validation a finite upper bound.
#[cfg(target_pointer_width = "64")]
pub const SPARSE_DIM_BOUND: usize = u32::MAX as usize + 1;
/// On 32-bit targets (wasm32) `u32::MAX + 1` does not fit in `usize`; the
/// sparse bound below uses `>` against this value so every `u32` term id is
/// still accepted.
#[cfg(not(target_pointer_width = "64"))]
pub const SPARSE_DIM_BOUND: usize = u32::MAX as usize;

/// Payload kind of one vector space. Dense and multi spaces share the dense
/// storage pipeline; sparse spaces use the inverted index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum VectorKind {
    /// Dense fixed-dimension vectors (default).
    #[default]
    Dense,
    /// Open-id sparse vectors served by the inverted index.
    Sparse,
    /// Multi-vector (MaxSim) spaces.
    Multi,
}

impl VectorKind {
    /// Human-readable name used in diagnostics and unsupported errors.
    pub fn as_name(self) -> &'static str {
        match self {
            VectorKind::Dense => "dense",
            VectorKind::Sparse => "sparse",
            VectorKind::Multi => "multi",
        }
    }
}

/// Weight modifier applied to sparse query terms before accumulation.
///
/// `None` keeps raw query weights (historical behaviour). `Idf` multiplies
/// each query weight by `ln((n - df + 0.5) / (df + 0.5) + 1)`, where `n` is
/// the live point count and `df` the term's document frequency. Only the query side changes;
/// stored posting weights and sparse norms stay untouched so cosine scoring
/// remains consistent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SparseModifier {
    /// Keep raw query weights (historical behaviour).
    #[default]
    None,
    /// Multiply each query weight by its IDF factor.
    Idf,
}

impl SparseModifier {
    /// Human-readable name used in diagnostics and unsupported errors.
    pub fn as_name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Idf => "idf",
        }
    }
}

/// How a sparse space's term dictionary is held at serving time.
///
/// `MutableRam` (the default) keeps the whole `term -> chains` dictionary on
/// the heap and preserves the historical behaviour. `Mmap` publishes the
/// dictionary as a fixed-width header array in a memory-mapped file, so a
/// cold open does not materialise every term. Both paths answer identical
/// queries; selecting `Mmap` is a pure resource trade-off, never a semantic
/// change. Derived data — switching back to `MutableRam` needs no migration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SparseIndexType {
    /// Heap-resident mutable dictionary (default).
    #[default]
    MutableRam,
    /// Memory-mapped dictionary file; cold opens skip materializing terms.
    Mmap,
    /// Memory-resident dictionary published in the fixed mmap file shape.
    ImmutableRam,
}

impl SparseIndexType {
    /// Human-readable name used in diagnostics and unsupported errors.
    pub fn as_name(self) -> &'static str {
        match self {
            Self::MutableRam => "mutable_ram",
            Self::Mmap => "mmap",
            Self::ImmutableRam => "immutable_ram",
        }
    }

    /// Whether the term dictionary is published via `dict.bin`.
    /// Both persisted tiers share the same file shape and query path;
    /// the name only records the intended placement.
    pub fn uses_mmap_dict(self) -> bool {
        matches!(self, Self::Mmap | Self::ImmutableRam)
    }
}

/// Affine parameters for a sparse space that declares `datatype: uint8`:
/// `value = (q - zero_point) * scale`, with `q` the stored byte.
///
/// Kept as its own serde-carrying type (rather than `distance::dtype::QuantParams`,
/// which has no serde derives) so it round-trips through both the collection
/// config JSON and `spaces.json`. Defaults to the identity map, i.e. a byte is
/// its own value.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SparseDtypeParams {
    /// Affine scale factor in `value = (q - zero_point) * scale`.
    pub scale: f32,
    /// Zero point subtracted from the stored byte before scaling.
    pub zero_point: f32,
}

impl Default for SparseDtypeParams {
    fn default() -> Self {
        Self {
            scale: 1.0,
            zero_point: 0.0,
        }
    }
}

/// Parameters of a multi-vector space. MaxSim is the only comparison rule,
/// so there is no comparator knob to configure; reserved capacity is a
/// resource guard rather than a scoring choice.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MultiConfig {
    /// Maximum number of sub-vectors stored per point.
    pub max_vectors_per_point: usize,
}

impl MultiConfig {
    /// Caps sub-vectors at `max_vectors_per_point`.
    pub fn new(max_vectors_per_point: usize) -> Self {
        Self {
            max_vectors_per_point,
        }
    }
}

/// Immutable parameters of one named vector space.
///
/// Dense and multi are the same storage kind: multi is a dense space carrying
/// a `multi_config`, not a separate payload kind. Sparse declares no dimension
/// at all — its ids are open `u32` — so there is no placeholder `vector_size`
/// to keep in sync. The internally-tagged JSON shape stays compatible with
/// the flat `{ kind, vector_size, distance, multi_config }` form accepted at
/// the FFI boundary; a legacy sparse `vector_size` is simply ignored on input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum VectorSpaceConfig {
    /// Dense vector space with HNSW/flat serving.
    Dense {
        /// Dense dimension of this space.
        vector_size: usize,
        /// Distance used to score this space.
        distance: DistanceMetric,
        /// Multi-vector parameters; must be set for multi spaces.
        #[serde(default)]
        multi_config: Option<MultiConfig>,
        /// Element encoding. Defaults to f32 for backwards compatibility.
        #[serde(default)]
        dtype: VectorDataType,
        /// Per-space ANN tier. `None` inherits the collection tier, which
        /// keeps single-space configs unchanged while allowing a mixed
        /// collection to index only its dense spaces.
        #[serde(default)]
        index: Option<IndexConfig>,
        /// Per-space quantization override. `None` inherits the collection
        /// default; sparse and multi spaces reject any quantization.
        #[serde(default)]
        quantization: Option<QuantizationConfig>,
        /// Memory placement of the vector column. `None` follows the
        /// engine default; `Pinned` is rejected for dense spaces at
        /// validation (elsewhere it is a `Cached` compatibility alias).
        #[serde(default)]
        memory: Option<Memory>,
    },
    /// Sparse space of posting lists over named fields.
    Sparse {
        /// Distance used to compare sparse postings.
        distance: DistanceMetric,
        /// Query-term weighting. Defaults to raw weights for backward
        /// compatibility with configurations written before this field.
        #[serde(default)]
        modifier: SparseModifier,
        /// Element encoding of posting weights. F32 is the historical
        /// format; F16 is accepted as a storage-size hint (postings remain
        /// decoded to f32 on read). Reserved for the compact posting format.
        #[serde(default)]
        datatype: VectorDataType,
        /// Term-dictionary storage tier. Defaults to `MutableRam`.
        #[serde(default)]
        index_type: SparseIndexType,
        /// Affine params used when `datatype` is `Uint8`. Defaults to identity
        /// so a byte is its own value when no scale is declared. Params stay
        /// per space by design: per-posting params would cost only a few bytes
        /// per term but are not worth a format migration while ranking shows
        /// no systematic quantization offset.
        #[serde(default)]
        dtype_params: SparseDtypeParams,
        /// Point count below which the planner prefers a full scan over
        /// posting traversal for this space. `None` uses the engine default.
        #[serde(default)]
        full_scan_threshold: Option<usize>,
        /// Memory placement of the sparse index. `None` follows the engine
        /// default; all placements are accepted.
        #[serde(default)]
        memory: Option<Memory>,
    },
}

impl VectorSpaceConfig {
    /// A dense f32 space with the given dimension and metric.
    pub fn dense(vector_size: usize, distance: DistanceMetric) -> Self {
        Self::Dense {
            vector_size,
            distance,
            multi_config: None,
            dtype: VectorDataType::F32,
            index: None,
            quantization: None,
            memory: None,
        }
    }

    /// Dense space with an explicit element dtype.
    pub fn dense_typed(
        vector_size: usize,
        distance: DistanceMetric,
        dtype: VectorDataType,
    ) -> Self {
        Self::Dense {
            vector_size,
            distance,
            multi_config: None,
            dtype,
            index: None,
            quantization: None,
            memory: None,
        }
    }

    /// A dense multi-vector space with the given sub-vector cap.
    pub fn multi(vector_size: usize, distance: DistanceMetric, config: MultiConfig) -> Self {
        Self::Dense {
            vector_size,
            distance,
            multi_config: Some(config),
            dtype: VectorDataType::F32,
            index: None,
            quantization: None,
            memory: None,
        }
    }

    /// A sparse (postings-based) space with the given metric.
    pub fn sparse(distance: DistanceMetric) -> Self {
        Self::Sparse {
            distance,
            modifier: SparseModifier::None,
            datatype: VectorDataType::F32,
            index_type: SparseIndexType::MutableRam,
            dtype_params: SparseDtypeParams::default(),
            full_scan_threshold: None,
            memory: None,
        }
    }

    /// Sparse space with an explicit weight modifier and datatype.
    pub fn sparse_typed(
        distance: DistanceMetric,
        modifier: SparseModifier,
        datatype: VectorDataType,
    ) -> Self {
        Self::Sparse {
            distance,
            modifier,
            datatype,
            index_type: SparseIndexType::MutableRam,
            dtype_params: SparseDtypeParams::default(),
            full_scan_threshold: None,
            memory: None,
        }
    }

    /// Select the term-dictionary storage tier for a sparse space.
    pub fn with_sparse_index_type(mut self, index_type: SparseIndexType) -> Self {
        if let Self::Sparse {
            index_type: slot, ..
        } = &mut self
        {
            *slot = index_type;
        }
        self
    }

    /// Set the affine params for a `Uint8` sparse space.
    pub fn with_sparse_dtype_params(mut self, dtype_params: SparseDtypeParams) -> Self {
        if let Self::Sparse {
            dtype_params: slot, ..
        } = &mut self
        {
            *slot = dtype_params;
        }
        self
    }

    /// Payload kind derived from the variant. A dense space with multi params
    /// reports [`VectorKind::Multi`].
    pub fn kind(&self) -> VectorKind {
        match self {
            Self::Dense {
                multi_config: Some(_),
                ..
            } => VectorKind::Multi,
            Self::Dense { .. } => VectorKind::Dense,
            Self::Sparse { .. } => VectorKind::Sparse,
        }
    }

    /// The space's scoring metric.
    pub fn distance(&self) -> DistanceMetric {
        match self {
            Self::Dense { distance, .. } | Self::Sparse { distance, .. } => *distance,
        }
    }

    /// Sparse query-weight modifier; dense spaces have none.
    pub fn modifier(&self) -> Option<SparseModifier> {
        match self {
            Self::Sparse { modifier, .. } => Some(*modifier),
            Self::Dense { .. } => None,
        }
    }

    /// Sparse posting-weight datatype; dense spaces report their own dtype.
    pub fn sparse_datatype(&self) -> Option<VectorDataType> {
        match self {
            Self::Sparse { datatype, .. } => Some(*datatype),
            Self::Dense { .. } => None,
        }
    }

    /// Sparse term-dictionary storage tier; dense spaces have none.
    pub fn sparse_index_type(&self) -> Option<SparseIndexType> {
        match self {
            Self::Sparse { index_type, .. } => Some(*index_type),
            Self::Dense { .. } => None,
        }
    }

    /// Sparse `Uint8` affine params; dense spaces have none.
    pub fn sparse_dtype_params(&self) -> Option<SparseDtypeParams> {
        match self {
            Self::Sparse { dtype_params, .. } => Some(*dtype_params),
            Self::Dense { .. } => None,
        }
    }

    /// The multi-vector cap of a dense space, when configured.
    pub fn multi_config(&self) -> Option<MultiConfig> {
        match self {
            Self::Dense { multi_config, .. } => *multi_config,
            Self::Sparse { .. } => None,
        }
    }

    /// Declared dense sub-vector dimension, or the open-domain validation
    /// bound for sparse spaces (which declare no dimension themselves).
    pub fn vector_size(&self) -> usize {
        match self {
            Self::Dense { vector_size, .. } => *vector_size,
            Self::Sparse { .. } => SPARSE_DIM_BOUND,
        }
    }

    /// Attach a per-space ANN tier to a dense space.
    pub fn with_index(mut self, index: IndexConfig) -> Self {
        if let Self::Dense { index: slot, .. } = &mut self {
            *slot = Some(index);
        }
        self
    }

    /// Attach a per-space quantization override to a dense space.
    pub fn with_quantization(mut self, quantization: QuantizationConfig) -> Self {
        if let Self::Dense {
            quantization: slot, ..
        } = &mut self
        {
            *slot = Some(quantization);
        }
        self
    }

    /// Attach a memory placement to either space kind.
    pub fn with_memory(mut self, memory: Memory) -> Self {
        match &mut self {
            Self::Dense { memory: slot, .. } | Self::Sparse { memory: slot, .. } => {
                *slot = Some(memory);
            }
        }
        self
    }

    /// Set the sparse full-scan threshold for a sparse space.
    pub fn with_sparse_full_scan_threshold(mut self, threshold: usize) -> Self {
        if let Self::Sparse {
            full_scan_threshold: slot,
            ..
        } = &mut self
        {
            *slot = Some(threshold);
        }
        self
    }

    /// Per-space ANN tier; sparse spaces have none.
    pub fn index(&self) -> Option<&IndexConfig> {
        match self {
            Self::Dense { index, .. } => index.as_ref(),
            Self::Sparse { .. } => None,
        }
    }

    /// Per-space quantization override; sparse spaces have none.
    pub fn quantization(&self) -> Option<&QuantizationConfig> {
        match self {
            Self::Dense { quantization, .. } => quantization.as_ref(),
            Self::Sparse { .. } => None,
        }
    }

    /// Requested memory placement for either space kind.
    pub fn memory(&self) -> Option<Memory> {
        match self {
            Self::Dense { memory, .. } | Self::Sparse { memory, .. } => *memory,
        }
    }

    /// Sparse full-scan threshold; dense spaces have none.
    pub fn sparse_full_scan_threshold(&self) -> Option<usize> {
        match self {
            Self::Sparse {
                full_scan_threshold,
                ..
            } => *full_scan_threshold,
            Self::Dense { .. } => None,
        }
    }

    /// Element dtype of a dense space; sparse spaces carry no dtype.
    pub fn dtype(&self) -> VectorDataType {
        match self {
            Self::Dense { dtype, .. } => *dtype,
            Self::Sparse { .. } => VectorDataType::F32,
        }
    }

    /// Dimension used by payload validation.
    pub fn effective_dim(&self) -> usize {
        self.vector_size()
    }
}

/// All vector spaces declared by a collection, keyed by name. A single-space
/// collection contains only [`DEFAULT_VECTOR_NAME`].
pub type VectorsConfig = BTreeMap<String, VectorSpaceConfig>;

impl CollectionConfig {
    /// Declare a named-vectors collection.
    pub fn with_named(spaces: VectorsConfig) -> Self {
        let mut config = Self {
            vectors: spaces,
            index: IndexConfig::Flat,
            ..Self::new(0, DistanceMetric::Cosine)
        };
        config.sync_primary_fields();
        config
    }

    /// Fill an empty map from the single-space convenience fields, then make
    /// those fields mirror the default space. The `vectors` map is the sole
    /// authority for named / multi-space layouts. The flat convenience fields
    /// exist only as a JSON/struct-literal boundary adapter: for a single
    /// default-space collection they are consumed into the map so callers that
    /// build a config from a dimension and distance pair take effect. Queries
    /// (`collection_config` / `collection_info`) always read back from the map.
    pub fn normalize(&mut self) {
        if self.vectors.is_empty() {
            let space = self.space_from_primary_fields();
            self.vectors.insert(DEFAULT_VECTOR_NAME.to_string(), space);
        } else if !self.is_named_layout() {
            // Single-space struct-literal configs override the mirror fields
            // (e.g. `CollectionConfig { vector_size: 128, ..Default::default() }`).
            // The explicit single-space fields win for the default space; a
            // named layout never gets rewritten this way. This keeps the
            // convenience boundary adapter working while the map stays the
            // authority for reads and for multi-space layouts.
            let disagree = self.vectors.get(DEFAULT_VECTOR_NAME).is_some_and(|space| {
                self.vector_size != space.vector_size()
                    || self.distance != space.distance()
                    || self.kind != space.kind()
                    || self.multi_config != space.multi_config()
            });
            if disagree {
                let space = self.space_from_primary_fields();
                self.vectors.insert(DEFAULT_VECTOR_NAME.to_string(), space);
            }
        }
        self.sync_primary_fields();
    }

    fn space_from_primary_fields(&self) -> VectorSpaceConfig {
        match self.kind {
            VectorKind::Multi => VectorSpaceConfig::multi(
                self.vector_size,
                self.distance,
                self.multi_config.unwrap_or_else(|| MultiConfig::new(1)),
            ),
            VectorKind::Sparse => VectorSpaceConfig::sparse(self.distance),
            VectorKind::Dense => VectorSpaceConfig::dense(self.vector_size, self.distance),
        }
    }

    fn sync_primary_fields(&mut self) {
        let primary = self
            .vectors
            .get(DEFAULT_VECTOR_NAME)
            .or_else(|| self.vectors.values().next());
        if let Some(space) = primary {
            self.vector_size = space.vector_size();
            self.distance = space.distance();
            self.kind = space.kind();
            self.multi_config = space.multi_config();
        }
    }

    /// Whether the collection declares more than one space or only named
    /// spaces other than the default one.
    pub fn is_named_layout(&self) -> bool {
        self.vectors.len() != 1 || !self.vectors.contains_key(DEFAULT_VECTOR_NAME)
    }

    /// The default space, when the collection has one.
    pub fn default_space(&self) -> Option<&VectorSpaceConfig> {
        self.vectors.get(DEFAULT_VECTOR_NAME)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_idf_and_f16_config_roundtrips() {
        let cfg = VectorSpaceConfig::sparse_typed(
            DistanceMetric::Dot,
            SparseModifier::Idf,
            VectorDataType::F16,
        );
        let json = serde_json::to_string(&cfg).unwrap();
        assert!(json.contains("Idf"), "modifier must be serialized: {json}");

        let back: VectorSpaceConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back, cfg);
        assert_eq!(back.modifier(), Some(SparseModifier::Idf));
        assert_eq!(back.sparse_datatype(), Some(VectorDataType::F16));
    }

    #[test]
    fn legacy_sparse_config_without_new_fields_defaults() {
        // Configurations written before modifier/datatype existed only carry
        // `kind` and `distance`. Both new fields must default to historical
        // behaviour: raw weights and f32 posting words.
        let json = r#"{"kind":"Sparse","distance":"Dot"}"#;
        let cfg: VectorSpaceConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg, VectorSpaceConfig::sparse(DistanceMetric::Dot));
        assert_eq!(cfg.modifier(), Some(SparseModifier::None));
        assert_eq!(cfg.sparse_datatype(), Some(VectorDataType::F32));
    }

    #[test]
    fn sparse_modifier_as_name() {
        assert_eq!(SparseModifier::None.as_name(), "none");
        assert_eq!(SparseModifier::Idf.as_name(), "idf");
    }

    #[test]
    fn sparse_index_type_round_trips_in_config() {
        let cfg = VectorSpaceConfig::sparse(DistanceMetric::Dot)
            .with_sparse_index_type(SparseIndexType::Mmap)
            .with_sparse_dtype_params(SparseDtypeParams {
                scale: 0.02,
                zero_point: 64.0,
            });
        let json = serde_json::to_string(&cfg).unwrap();
        assert!(json.contains("Mmap"), "index tier must serialize: {json}");
        let back: VectorSpaceConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back, cfg);
        assert_eq!(back.sparse_index_type(), Some(SparseIndexType::Mmap));
        assert_eq!(
            back.sparse_dtype_params(),
            Some(SparseDtypeParams {
                scale: 0.02,
                zero_point: 64.0
            })
        );
        // Old configs that omit the new fields default to MutableRam + identity.
        let legacy: VectorSpaceConfig =
            serde_json::from_str(r#"{"kind":"Sparse","distance":"Dot"}"#).unwrap();
        assert_eq!(
            legacy.sparse_index_type(),
            Some(SparseIndexType::MutableRam)
        );
        assert_eq!(
            legacy.sparse_dtype_params(),
            Some(SparseDtypeParams::default())
        );
        assert_eq!(legacy.sparse_full_scan_threshold(), None);
        assert_eq!(legacy.memory(), None);
    }
}
