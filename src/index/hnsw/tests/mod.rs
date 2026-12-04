use super::*;
use crate::index::IndexBuildParams;
use crate::types::DistanceMetric;
use std::collections::HashSet;

const DIM: usize = 8;


mod build;
mod heal;
mod persist;
mod search;

pub(super) fn config() -> HnswConfig {
    // m stays 8: halving it shrinks the ground-layer cap (maxM0 = 2m)
    // enough that reverse-link pruning drops long-range edges and
    // disconnects the tiny clustered fixtures these tests rely on.
    // ef_construct carries the build-cost reduction instead.
    HnswConfig {
        m: 8,
        ef_construct: 16,
        ef_search: 16,
        ..HnswConfig::default()
    }
}


/// Two separated blobs of 8-dim vectors.
pub(super) fn blobs(n_per_blob: usize) -> Vec<(Vec<f32>, usize)> {
    let mut out: Vec<(Vec<f32>, usize)> = Vec::new();
    for (blob, center) in [[0.0f32; DIM], [50.0; DIM]].iter().enumerate() {
        for i in 0..n_per_blob {
            let mut v = *center;
            v[i % DIM] += i as f32 * 0.1;
            out.push((v.to_vec(), blob));
        }
    }
    out
}


pub(super) fn mmap_from(vectors: &[Vec<f32>]) -> (tempfile::TempDir, Vec<Arc<memmap2::Mmap>>) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vectors.bin");
    let mut bytes = Vec::with_capacity(vectors.len() * DIM * 4);
    for v in vectors {
        for x in v {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
    }
    std::fs::write(&path, &bytes).unwrap();
    let file = std::fs::File::open(&path).unwrap();
    let mmap = unsafe { memmap2::Mmap::map(&file).unwrap() };
    (dir, vec![Arc::new(mmap)])
}


pub(super) fn all_live(n: usize) -> TombstoneBits {
    TombstoneBits::from_bits(bitvec::bitvec![0; n])
}

