use super::*;
use crate::error::{Result, VectorSearchError};
use crate::types::{CollectionConfig, DistanceMetric, VectorPoint};
use std::collections::HashMap;
use std::sync::atomic::Ordering;


mod core;
mod directory;
mod durability;
mod index;
mod payload;
mod snapshot;
mod validation;

fn config(dim: usize) -> CollectionConfig {
    CollectionConfig::new(dim, DistanceMetric::Cosine)
}


fn point(id: u64, dim: usize) -> VectorPoint {
    VectorPoint::new(
        id,
        (0..dim)
            .map(|i| ((id as usize * 31 + i) % 100) as f32 / 100.0)
            .collect(),
    )
}


fn point_with_payload(id: u64, dim: usize, payload: crate::types::Payload) -> VectorPoint {
    VectorPoint::new(id, (0..dim).map(|_| 0.5).collect()).with_payload(payload)
}


/// Upsert through the WAL-backed path, which is the only write path the
/// engine uses: the log carries the payload so derived files can stay
/// unsynced until a checkpoint.
fn upsert_logged(store: &CollectionStore, point: &VectorPoint) {
    store
        .apply_ops(&[WalRecord::Upsert {
            point: WalPoint::from_point(point).unwrap(),
        }])
        .unwrap();
}


/// Delete through the WAL-backed path. Returns whether the id was live.
fn delete_logged(store: &CollectionStore, id: &PointId) -> bool {
    let existed = store.get(id).unwrap().is_some();
    store
        .apply_ops(&[WalRecord::Delete {
            point_id: id.to_string(),
        }])
        .unwrap();
    existed
}


/// Result-returning upsert for the rejection tests.
fn upsert_logged_result(store: &CollectionStore, point: &VectorPoint) -> Result<()> {
    store.apply_ops(&[WalRecord::Upsert {
        point: WalPoint::from_point(point).unwrap(),
    }])
}


fn copy_snapshot_files(src: &std::path::Path, dst: &std::path::Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name();
        if name == "snapshot.json" {
            continue;
        }
        let target = dst.join(name);
        if entry.path().is_dir() {
            copy_snapshot_files(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}


/// Bytes of one slot as stored in its segment file.
fn slot_bytes(store: &CollectionStore, slot: u32) -> Vec<u8> {
    let meta = store.meta();
    let vectors = store.data_arc();
    let snapshot = vectors.vectors.snapshot();
    let values = crate::storage::vectors::Vectors::read_slot(
        &snapshot,
        slot as u64,
        meta.segment_slots,
        meta.vector_size,
    )
    .expect("slot readable")
    .to_vec();
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}


fn data_dir(root: &std::path::Path) -> std::path::PathBuf {
    super::Generation::open(root).unwrap().path()
}

