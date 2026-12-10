//! Split out of the named-store lifecycle: layout and space metadata.

use super::*;

/// Root of the shared payload column. Reserved so a user space can never
/// collide with it (validated in `CollectionConfig::validate_kind`).
pub(super) fn payload_root(gen_dir: &Path) -> PathBuf {
    spaces_meta::segment_dir(gen_dir, PAYLOAD_SPACE, 0)
        .parent()
        .expect("segment dir has a parent")
        .to_path_buf()
}

/// Root of one space's vector column.
pub(super) fn space_root(gen_dir: &Path, space: &str) -> PathBuf {
    spaces_meta::segment_dir(gen_dir, space, 0)
        .parent()
        .expect("segment dir has a parent")
        .to_path_buf()
}

/// Root of one Multi space's arena (`vectors.bin` + `offsets.bin`), a sibling
/// of that space's `segments/` directory.
pub(super) fn arena_root(gen_dir: &Path, space: &str) -> PathBuf {
    space_root(gen_dir, space).join("arena")
}

/// Create one arena per declared Multi space.
pub(super) fn create_multi_arenas(
    gen_dir: &Path,
    spaces: &BTreeMap<String, NamedSpaceMeta>,
) -> Result<BTreeMap<String, Arc<MultiArena>>> {
    spaces
        .iter()
        .filter(|(_, meta)| meta.kind == VectorKind::Multi)
        .map(|(name, _)| {
            Ok((
                name.clone(),
                Arc::new(MultiArena::create(&arena_root(gen_dir, name))?),
            ))
        })
        .collect()
}

/// Open one arena per declared Multi space at the committed lengths/slots.
pub(super) fn open_multi_arenas(
    gen_dir: &Path,
    spaces: &BTreeMap<String, NamedSpaceMeta>,
    lens: &HashMap<String, u64>,
    slots: &HashMap<String, u64>,
) -> Result<BTreeMap<String, Arc<MultiArena>>> {
    spaces
        .iter()
        .filter(|(_, meta)| meta.kind == VectorKind::Multi)
        .map(|(name, _)| {
            Ok((
                name.clone(),
                Arc::new(MultiArena::open(
                    &arena_root(gen_dir, name),
                    lens.get(name).copied().unwrap_or(0),
                    slots.get(name).copied().unwrap_or(0),
                )?),
            ))
        })
        .collect()
}

pub(super) fn create_space_blobs(
    gen_dir: &Path,
    spaces: &BTreeMap<String, NamedSpaceMeta>,
) -> Result<BTreeMap<String, Arc<SegmentedBlobs>>> {
    spaces
        .keys()
        .map(|name| {
            Ok((
                name.clone(),
                Arc::new(SegmentedBlobs::create(
                    &space_root(gen_dir, name),
                    BLOBS_FILE,
                    DEFAULT_SEGMENT_BYTES,
                )?),
            ))
        })
        .collect()
}

pub(super) fn open_space_blobs(
    gen_dir: &Path,
    spaces: &BTreeMap<String, NamedSpaceMeta>,
    lens: &HashMap<String, u64>,
) -> Result<BTreeMap<String, Arc<SegmentedBlobs>>> {
    spaces
        .keys()
        .map(|name| {
            Ok((
                name.clone(),
                Arc::new(SegmentedBlobs::open(
                    &space_root(gen_dir, name),
                    BLOBS_FILE,
                    DEFAULT_SEGMENT_BYTES,
                    lens.get(name).copied().unwrap_or(0),
                )?),
            ))
        })
        .collect()
}

pub(super) fn space_order_from_config(
    spaces: &BTreeMap<String, VectorSpaceConfig>,
) -> BTreeMap<String, u16> {
    spaces
        .keys()
        .enumerate()
        .map(|(index, name)| (name.clone(), index as u16))
        .collect()
}

/// Build the authoritative per-space metadata recorded in `spaces.json`.
/// Per-space index/quantization override the collection tier, so a mixed
/// collection can keep sparse spaces on Flat while dense spaces own a graph.
pub(super) fn build_space_meta(
    spaces: &BTreeMap<String, VectorSpaceConfig>,
    collection_index: &crate::types::IndexConfig,
) -> BTreeMap<String, SpaceMeta> {
    spaces
        .iter()
        .map(|(name, config)| {
            let dense = config.kind() == VectorKind::Dense;
            (
                name.clone(),
                SpaceMeta {
                    kind: config.kind(),
                    distance: config.distance(),
                    dim: config.vector_size(),
                    multi_config: config.multi_config(),
                    index: if dense {
                        config.index().unwrap_or(collection_index).clone()
                    } else {
                        crate::types::IndexConfig::Flat
                    },
                    quantization: if dense {
                        config.quantization().cloned()
                    } else {
                        None
                    },
                    dtype: config.dtype(),
                    dtype_params: DtypeParams::default(),
                    modifier: config.modifier().unwrap_or_default(),
                    sparse_datatype: config.sparse_datatype().unwrap_or_default(),
                    sparse_index_type: config.sparse_index_type().unwrap_or_default(),
                    sparse_dtype_params: config.sparse_dtype_params().unwrap_or_default(),
                    sparse_full_scan_threshold: config.sparse_full_scan_threshold(),
                    memory: config.memory(),
                    segment_slots: DEFAULT_SEGMENT_SLOTS,
                },
            )
        })
        .collect()
}

/// Derive the per-space element dtype and affine params from the declared
/// space configs. Sparse/multi spaces always report F32.
pub(super) fn build_dtype_map(
    spaces: &BTreeMap<String, VectorSpaceConfig>,
) -> BTreeMap<String, (crate::types::VectorDataType, DtypeParams)> {
    spaces
        .iter()
        .map(|(name, config)| (name.clone(), (config.dtype(), DtypeParams::default())))
        .collect()
}

/// Build the ANN index map for dense spaces whose own config declares HNSW.
pub(super) fn build_ann_map(
    gen_dir: &Path,
    spaces: &BTreeMap<String, NamedSpaceMeta>,
) -> Result<BTreeMap<String, Arc<crate::storage::space_ann::SpaceAnn>>> {
    let mut map = BTreeMap::new();
    for (name, meta) in spaces {
        if meta.kind != VectorKind::Dense {
            continue;
        }
        let Some(config) = crate::storage::space_ann::SpaceAnn::hnsw_config(&meta.index) else {
            continue;
        };
        map.insert(
            name.clone(),
            Arc::new(crate::storage::space_ann::SpaceAnn::create(
                gen_dir,
                name,
                meta.vector_size,
                meta.distance,
                config.clone(),
                meta.quantization.as_ref(),
            )?),
        );
    }
    Ok(map)
}

/// Build the ANN index map on open, loading persisted graphs. Any bad graph
/// degrades to exact scan (handled inside `SpaceAnn::open`).
pub(super) fn build_ann_map_open(
    gen_dir: &Path,
    spaces: &BTreeMap<String, NamedSpaceMeta>,
    slot_capacity: u64,
) -> Result<BTreeMap<String, Arc<crate::storage::space_ann::SpaceAnn>>> {
    let mut map = BTreeMap::new();
    for (name, meta) in spaces {
        if meta.kind != VectorKind::Dense {
            continue;
        }
        let Some(config) = crate::storage::space_ann::SpaceAnn::hnsw_config(&meta.index) else {
            continue;
        };
        map.insert(
            name.clone(),
            Arc::new(crate::storage::space_ann::SpaceAnn::open(
                gen_dir,
                name,
                meta.vector_size,
                meta.distance,
                config.clone(),
                meta.quantization.as_ref(),
                slot_capacity,
            )?),
        );
    }
    Ok(map)
}

/// Open one postings store per sparse space, under `spaces/<space>/postings/`.
pub(super) fn open_postings(
    dir: &Path,
    spaces: &BTreeMap<String, NamedSpaceMeta>,
    snapshot_lsn: Option<u64>,
) -> Result<HashMap<String, Arc<Postings>>> {
    let mut postings = HashMap::new();
    for (name, meta) in spaces {
        if meta.kind != VectorKind::Sparse {
            continue;
        }
        let space_dir = dir.join("spaces").join(name).join(POSTINGS_DIR);
        postings.insert(
            name.clone(),
            Arc::new(Postings::open_with_index_type(
                &space_dir,
                snapshot_lsn,
                meta.sparse_datatype,
                meta.sparse_dtype_params.into(),
                meta.sparse_index_type,
            )?),
        );
    }
    Ok(postings)
}
