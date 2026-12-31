use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use memmap2::Mmap;

use crate::error::{Result, VectorSearchError};
use crate::types::{DistanceMetric, QuantizationType};

use super::{save_meta, write_at, QuantStore};

/// Max training vectors for PQ codebooks.
const PQ_TRAIN_SAMPLE: usize = 10_000;
/// Cap on scalar-quantile calibration values (~stride-sampled slots × dim).
const SCALAR_SAMPLE_VALUES: usize = 4_000_000;
/// PQ k-means iterations.
const PQ_KMEANS_MAX_ITER: u32 = 100;
const PQ_KMEANS_K: usize = 256;

fn stopped_err() -> VectorSearchError {
    VectorSearchError::Internal("quantization build cancelled".to_string())
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic hash-partitioned sample of at most `max` slots.
/// Hash decorrelation keeps clustered sequential inserts from biasing the
/// sample; `select_nth_unstable` keeps the cost linear without full sorting.
fn stride_sample(slots: &[u32], max: usize) -> Vec<u32> {
    if slots.len() <= max {
        return slots.to_vec();
    }
    let mut hashed: Vec<(u64, u32)> = slots
        .iter()
        .map(|&s| (splitmix64(s as u64 ^ 0x9E37_79B9_7F4A_7C15), s))
        .collect();
    hashed.select_nth_unstable_by(max, |(a, _), (b, _)| a.cmp(b));
    hashed.truncate(max);
    hashed.into_iter().map(|(_, s)| s).collect()
}

impl QuantStore {
    /// Rebuild quantization from live vectors.
    /// Called off the store lock under build_mutex, so slot numbers are stable.
    /// `stopped` aborts training/encoding cooperatively; the quant store then
    /// stays not-ready and the collection keeps the exact path (the data is a
    /// derived structure, safe to rebuild from scratch).
    pub fn rebuild(
        &self,
        vectors: &[Arc<Mmap>],
        segment_slots: u32,
        live_slots: &[u32],
        dim: usize,
        stopped: &AtomicBool,
        dtype: crate::storage::vectors::VectorDtypeMeta,
        sample_budget_bytes: u64,
    ) -> Result<()> {
        if sample_budget_bytes == 0
            && !matches!(self.config.quant_type, QuantizationType::Binary { .. })
        {
            return Err(VectorSearchError::InsufficientSpace {
                operation: "quantization training sample".to_string(),
                needed: 1,
                available: 0,
            });
        }
        match &self.config.quant_type {
            QuantizationType::Scalar { quantile, .. } => {
                let quantile = quantile.unwrap_or(0.99);
                // Stride-sample slots so calibration values stay bounded
                // by both the historical value cap and the byte budget.
                // Never round a zero byte budget up to one sample.
                let max_values = (sample_budget_bytes / 4)
                    .min(SCALAR_SAMPLE_VALUES as u64) as usize;
                let max_slots = max_values / dim.max(1);
                if max_slots == 0 {
                    return Err(VectorSearchError::InsufficientSpace {
                        operation: "scalar quantization training sample".to_string(),
                        needed: (dim.max(1) as u64).saturating_mul(4),
                        available: sample_budget_bytes,
                    });
                }
                let sample_slots = stride_sample(live_slots, max_slots);
                let mut values: Vec<f32> = Vec::with_capacity(sample_slots.len() * dim);
                for &slot in &sample_slots {
                    if let Some(v) = crate::storage::vectors::Vectors::read_slot_cow(
                        vectors,
                        slot as u64,
                        segment_slots,
                        dim,
                        dtype,
                    )
                    .ok()
                    .flatten()
                    {
                        values.extend_from_slice(&v);
                    }
                }
                let (min, max) = if values.is_empty() {
                    (0.0, 1.0)
                } else {
                    // Compute quantile range.
                    if (quantile - 1.0).abs() < 1e-6 || quantile >= 1.0 {
                        let min = values.iter().fold(f32::INFINITY, |a, &b| a.min(b));
                        let max = values.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                        (min, max)
                    } else {
                        let low_idx = ((1.0 - quantile) / 2.0 * values.len() as f32) as usize;
                        let high_idx = ((1.0 + quantile) / 2.0 * values.len() as f32) as usize;
                        let high_idx = high_idx.min(values.len() - 1);
                        values.select_nth_unstable_by(low_idx, |a, b| a.total_cmp(b));
                        let min = values[low_idx];
                        values.select_nth_unstable_by(high_idx, |a, b| a.total_cmp(b));
                        let max = values[high_idx];
                        (min, max)
                    }
                };
                let range = max - min;
                let scale = if range.abs() < 1e-9 {
                    1.0
                } else {
                    range / 255.0
                };
                {
                    let mut meta = self.meta.write();
                    meta.scalar_min = Some(min);
                    meta.scalar_max = Some(max);
                    meta.scalar_scale = Some(scale);
                    meta.ready = true;
                    save_meta(&self.meta_path, &meta)?;
                }
                // Encode all live slots into quant.bin
                for &slot in live_slots {
                    if stopped.load(Ordering::Relaxed) {
                        return Err(stopped_err());
                    }
                    if let Some(v) = crate::storage::vectors::Vectors::read_slot_cow(
                        vectors,
                        slot as u64,
                        segment_slots,
                        dim,
                        dtype,
                    )
                    .ok()
                    .flatten()
                    {
                        self.write_slot(slot as u64, &v)?;
                    }
                }
                // For non-live slots up to capacity, zero fill is already present.
                let file = self.file.lock();
                file.sync_all()?;
                Ok(())
            }
            QuantizationType::Binary { .. } => {
                {
                    let mut meta = self.meta.write();
                    meta.ready = true;
                    save_meta(&self.meta_path, &meta)?;
                }
                for &slot in live_slots {
                    if stopped.load(Ordering::Relaxed) {
                        return Err(stopped_err());
                    }
                    if let Some(v) = crate::storage::vectors::Vectors::read_slot_cow(
                        vectors,
                        slot as u64,
                        segment_slots,
                        dim,
                        dtype,
                    )
                    .ok()
                    .flatten()
                    {
                        self.write_slot(slot as u64, &v)?;
                    }
                }
                self.file.lock().sync_all()?;
                Ok(())
            }
            QuantizationType::Product { compression, .. } => {
                let m = compression.pq_m(dim);
                let subdim = dim / m.max(1);
                // Sample training set once and share it across subspaces
                // (one gather pass instead of one per chunk), bounded by bytes.
                let subdim_bytes = (subdim.max(1) as u64).saturating_mul(4);
                let max_train = (sample_budget_bytes / subdim_bytes)
                    .min(PQ_TRAIN_SAMPLE as u64) as usize;
                if max_train == 0 {
                    return Err(VectorSearchError::InsufficientSpace {
                        operation: "product quantization training sample".to_string(),
                        needed: subdim_bytes,
                        available: sample_budget_bytes,
                    });
                }
                let train_slots = stride_sample(live_slots, max_train);
                let mut codebook: Vec<f32> = Vec::with_capacity(m * PQ_KMEANS_K * subdim);
                for s in 0..m {
                    if stopped.load(Ordering::Relaxed) {
                        return Err(stopped_err());
                    }
                    let start = s * subdim;
                    let end = start + subdim;
                    let sample_owned: Vec<Vec<f32>> = train_slots
                        .iter()
                        .filter_map(|&slot| {
                            crate::storage::vectors::Vectors::read_slot_cow(
                                vectors,
                                slot as u64,
                                segment_slots,
                                dim,
                                dtype,
                            )
                            .ok()
                            .flatten()
                            .map(|v| v[start..end].to_vec())
                        })
                        .collect();
                    let sample: Vec<&[f32]> = sample_owned.iter().map(|v| v.as_slice()).collect();
                    if sample.is_empty() {
                        // No data: fill with zeros
                        codebook.resize(codebook.len() + PQ_KMEANS_K * subdim, 0.0);
                        continue;
                    }
                    // Cap k relative to the sample: with k close to n, most
                    // clusters end up empty and each empty-cluster reseed
                    // costs O(n*k) per iteration, which dominates in
                    // unoptimized builds. Fewer trained centroids are padded
                    // by duplication below (codes stay 1 byte / subspace).
                    let k = PQ_KMEANS_K.min((train_slots.len() / 4).max(1));
                    let max_iter = if train_slots.len() < 8 * PQ_KMEANS_K {
                        20
                    } else {
                        PQ_KMEANS_MAX_ITER
                    };
                    let opts = crate::index::kmeans::KmeansOptions {
                        k: k as u32,
                        max_iter,
                        seed: 0x9E37_79B9_7F4A_7C15u64.wrapping_add(s as u64 * 0x9E3779B9),
                        memory_limit_bytes: sample_budget_bytes
                            .min(crate::index::kmeans::ELKAN_MEMORY_LIMIT_BYTES as u64),
                    };
                    let result =
                        crate::index::kmeans::train(DistanceMetric::Euclid, &sample, &opts)?;
                    // result.centroids len may be <256 if sample small; pad by
                    // duplicating the last real centroid instead of zeros, so
                    // every code maps to a meaningful reconstruction.
                    let have = result.centroids.len();
                    for c in result.centroids {
                        codebook.extend_from_slice(&c);
                    }
                    let last = if have > 0 {
                        codebook[codebook.len() - subdim..].to_vec()
                    } else {
                        vec![0.0; subdim]
                    };
                    let remaining = PQ_KMEANS_K.saturating_sub(have);
                    for _ in 0..remaining {
                        codebook.extend_from_slice(&last);
                    }
                    debug_assert_eq!(codebook.len(), (s + 1) * PQ_KMEANS_K * subdim);
                }

                {
                    let mut meta = self.meta.write();
                    meta.codebook = Some(codebook);
                    meta.pq_m = Some(m);
                    meta.pq_subdim = Some(subdim);
                    meta.ready = true;
                    save_meta(&self.meta_path, &meta)?;
                }
                // Encode live vectors
                for &slot in live_slots {
                    if stopped.load(Ordering::Relaxed) {
                        return Err(stopped_err());
                    }
                    if let Some(v) = crate::storage::vectors::Vectors::read_slot_cow(
                        vectors,
                        slot as u64,
                        segment_slots,
                        dim,
                        dtype,
                    )
                    .ok()
                    .flatten()
                    {
                        self.write_slot(slot as u64, &v)?;
                    }
                }
                self.file.lock().sync_all()?;
                Ok(())
            }
        }
    }

    /// Write compaction temp quant file.
    pub fn write_compacted_file(
        &self,
        tmp_path: &Path,
        new_capacity: u64,
        old_vectors: &[Arc<Mmap>],
        map: &[u32],
        dtype: crate::storage::vectors::VectorDtypeMeta,
    ) -> Result<()> {
        let total = new_capacity as usize * self.bytes_per_vector;
        #[allow(unused_mut)]
        let mut file = File::create(tmp_path)?;
        if total > 0 {
            file.set_len(total as u64)?;
            file.sync_all()?;
        }

        if self.bytes_per_vector == 0 {
            file.sync_all()?;
            return Ok(());
        }

        // For each old slot that is live, copy its quantized bytes to new slot offset.
        let old_snap = self.snapshot();
        for (old_slot, &new_slot) in map.iter().enumerate() {
            if new_slot == u32::MAX {
                continue;
            }
            // If quant not ready (product before build), encode from vectors instead of copying
            // old quant bytes. But copying old bytes is fine if ready.
            if self.is_ready() {
                if let Some(code) = Self::read_slot(
                    &old_snap,
                    old_slot as u64,
                    self.segment_slots,
                    self.bytes_per_vector,
                ) {
                    let dst = new_slot as usize * self.bytes_per_vector;
                    write_at(&file, code, dst as u64)?;
                    continue;
                }
            }
            // Fallback: encode from vector if available and ready after potential rebuild of meta?
            // For product not ready, skip (remains zero).
            if let Some(v) = crate::storage::vectors::Vectors::read_slot_cow(
                old_vectors,
                old_slot as u64,
                self.segment_slots,
                self.dim,
                dtype,
            )
            .ok()
            .flatten()
            {
                // Only encode if ready or scalar/binary (always ready)
                if self.is_ready() {
                    if let Ok(code) = self.encode(&v) {
                        let dst = new_slot as usize * self.bytes_per_vector;
                        write_at(&file, &code, dst as u64)?;
                    }
                }
            }
        }
        file.sync_all()?;
        Ok(())
    }
}

impl QuantStore {
    /// Rebuild codes from an authoritative [`VectorAccess`] source.
    ///
    /// The dense path reads rows out of a `vectors.bin` segment set; a named
    /// space's authoritative vectors live in per-space blob columns and are
    /// only reachable through `VectorAccess`. Scalar calibration and the
    /// encode pass are otherwise identical to [`QuantStore::rebuild`].
    ///
    /// Product quantization is rejected: it needs a trained codebook plus the
    /// build scheduling the named path does not have, so a named space keeps
    /// traversing exact vectors instead of silently serving untrained codes.
    pub fn rebuild_from_access(
        &self,
        slots: &[u32],
        access: &dyn crate::index::VectorAccess,
        dim: usize,
        stopped: &AtomicBool,
        sample_budget_bytes: u64,
    ) -> Result<()> {
        if sample_budget_bytes == 0
            && !matches!(self.config.quant_type, QuantizationType::Binary { .. })
        {
            return Err(VectorSearchError::InsufficientSpace {
                operation: "quantization training sample".to_string(),
                needed: 1,
                available: 0,
            });
        }
        match &self.config.quant_type {
            QuantizationType::Scalar { quantile, .. } => {
                let quantile = quantile.unwrap_or(0.99);
                let max_values = (sample_budget_bytes / 4)
                    .min(SCALAR_SAMPLE_VALUES as u64) as usize;
                let max_slots = max_values / dim.max(1);
                if max_slots == 0 {
                    return Err(VectorSearchError::InsufficientSpace {
                        operation: "scalar quantization training sample".to_string(),
                        needed: (dim.max(1) as u64).saturating_mul(4),
                        available: sample_budget_bytes,
                    });
                }
                let sample_slots = stride_sample(slots, max_slots);
                let mut values: Vec<f32> = Vec::with_capacity(sample_slots.len() * dim);
                for slot in &sample_slots {
                    if let Some(vector) = access.get(u64::from(*slot)) {
                        values.extend_from_slice(&vector);
                    }
                }
                let (min, max) = if values.is_empty() {
                    (0.0, 1.0)
                } else if (quantile - 1.0).abs() < 1e-6 || quantile >= 1.0 {
                    (
                        values.iter().copied().fold(f32::INFINITY, f32::min),
                        values.iter().copied().fold(f32::NEG_INFINITY, f32::max),
                    )
                } else {
                    let low_idx = ((1.0 - quantile) / 2.0 * values.len() as f32) as usize;
                    let high_idx = (((1.0 + quantile) / 2.0 * values.len() as f32) as usize)
                        .min(values.len() - 1);
                    values.select_nth_unstable_by(low_idx, |a, b| a.total_cmp(b));
                    let min = values[low_idx];
                    values.select_nth_unstable_by(high_idx, |a, b| a.total_cmp(b));
                    (min, values[high_idx])
                };
                let range = max - min;
                let scale = if range.abs() < 1e-9 {
                    1.0
                } else {
                    range / 255.0
                };
                {
                    let mut meta = self.meta.write();
                    meta.scalar_min = Some(min);
                    meta.scalar_max = Some(max);
                    meta.scalar_scale = Some(scale);
                    meta.ready = true;
                    save_meta(&self.meta_path, &meta)?;
                }
                for slot in slots {
                    if stopped.load(Ordering::Relaxed) {
                        return Err(stopped_err());
                    }
                    if let Some(vector) = access.get(u64::from(*slot)) {
                        self.write_slot(u64::from(*slot), &vector)?;
                    }
                }
                self.file.lock().sync_all()?;
                Ok(())
            }
            QuantizationType::Binary { .. } => {
                {
                    let mut meta = self.meta.write();
                    meta.ready = true;
                    save_meta(&self.meta_path, &meta)?;
                }
                for slot in slots {
                    if stopped.load(Ordering::Relaxed) {
                        return Err(stopped_err());
                    }
                    if let Some(vector) = access.get(u64::from(*slot)) {
                        self.write_slot(u64::from(*slot), &vector)?;
                    }
                }
                self.file.lock().sync_all()?;
                Ok(())
            }
            QuantizationType::Product { .. } => Err(VectorSearchError::InvalidConfig(
                "product quantization is not supported for named vector spaces".to_string(),
            )),
        }
    }
}
