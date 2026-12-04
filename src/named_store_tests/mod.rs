//! Tests for `NamedStore` and the engine's named-collection dispatch.

use std::collections::BTreeMap;

use super::NamedStore;
use crate::engine::LocalVectorEngine;
use crate::types::{
    CollectionConfig, DistanceMetric, IndexConfig, PointId, QuantizationConfig,
    QuantizationSearchParams, SearchQuery, VectorData, VectorPoint, VectorSpaceConfig,
};

fn data_dir(root: &std::path::Path) -> std::path::PathBuf {
    crate::storage::Generation::open(root).unwrap().path()
}

fn spaces() -> BTreeMap<String, VectorSpaceConfig> {
    BTreeMap::from([
        (
            "text".to_string(),
            VectorSpaceConfig::dense(4, DistanceMetric::Cosine),
        ),
        (
            "keywords".to_string(),
            VectorSpaceConfig::sparse(DistanceMetric::Dot),
        ),
    ])
}

fn named_config() -> CollectionConfig {
    CollectionConfig::with_named(spaces())
}

fn point(id: &str, text: Vec<f32>, pairs: Vec<(u32, f32)>) -> VectorPoint {
    let (indices, values): (Vec<u32>, Vec<f32>) = pairs.into_iter().unzip();
    VectorPoint::with_named(id, "text", VectorData::dense(text))
        .with_named_vector("keywords", VectorData::sparse(indices, values))
}

fn named_query(space: &str, data: VectorData) -> SearchQuery {
    SearchQuery::with_named(space, data, 10)
}


mod compaction;
mod engine;
mod multi;
mod patch;
mod storage;
mod validation;
