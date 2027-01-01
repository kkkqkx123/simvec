//! Per-space quantized codes for named dense spaces.
//!
//! The collection-level [`QuantStore`](crate::storage::quant::QuantStore) owns
//! one `quant.bin` per collection, sized by global segment slots. A named
//! collection has one column per space, so quantization has to be per space:
//! `spaces/<space>/quant/{quant.bin, quant_meta.bin}` holds the codes of that
//! space only, addressed by the collection's global slot (a single logical
//! segment with `slot_base = 0`).
//!
//! Codes are **derived** data: they only narrow the candidate set during graph
//! traversal of the space's ANN. Every candidate is rescored from the
//! authoritative columnar blob before it is returned, so a missing, stale or
//! corrupt code file degrades recall — never correctness — and only for that
//! space.
//!
//! ```text
//! spaces/<space>/quant/quant.bin       codes, dim or (dim+7)/8 bytes per slot
//! spaces/<space>/quant/quant_meta.bin  dim/metric/config/calibration + CRC
//! ```

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use memmap2::Mmap;

use crate::error::Result;
use crate::index::VectorAccess;
use crate::storage::quant::{QuantQuery, QuantStore};
use crate::types::{DistanceMetric, QuantizationConfig, QuantizationType};

use super::spaces_meta;

const QUANT_DIR: &str = "quant";

/// Counts quantized query contexts handed to graph traversal. Tests assert the
/// probe actually took the quantized path instead of silently falling back.
#[cfg(test)]
pub(crate) static QUANTIZED_PROBES: AtomicU64 = AtomicU64::new(0);

/// One dense space's optional quantized codes.
pub(crate) struct SpaceQuant {
    dim: usize,
    metric: DistanceMetric,
    store: QuantStore,
    /// Live rows the codes cover. `u64::MAX` means "unknown", which forces a
    /// rebuild at the next checkpoint; a plain count is enough because every
    /// vector write also writes the new slot's code.
    covered_rows: AtomicU64,
}

impl SpaceQuant {
    /// Conservative file/address-space size of this space's quantized codes
    /// and codebook, used by the named-store quota estimate.
    pub(crate) fn allocated_bytes(&self) -> u64 {
        let mut total: u64 = self
            .store
            .snapshot()
            .iter()
            .map(|segment| segment.len() as u64)
            .sum();
        if let Some(codebook) = self.store.meta_snapshot().codebook.as_ref() {
            total = total.saturating_add(codebook.len() as u64 * 4);
        }
        total
    }

    /// Heap-resident part of this space's quantization state: only the
    /// codebook. The code file itself is mmap-backed and deliberately excluded
    /// from the resident lower bound (it stays in the admission estimate).
    pub(crate) fn resident_bytes(&self) -> u64 {
        self.store
            .meta_snapshot()
            .codebook
            .as_ref()
            .map_or(0, |codebook| codebook.len() as u64 * 4)
    }

    /// Directory holding one space's codes, next to its `ann/` directory.
    pub(crate) fn quant_dir(gen_dir: &std::path::Path, space: &str) -> std::path::PathBuf {
        spaces_meta::segment_dir(gen_dir, space, 0)
            .parent()
            .expect("segment dir has a parent")
            .parent()
            .expect("segments dir has a parent")
            .join(QUANT_DIR)
    }

    /// Create fresh code storage for `space`. `capacity` is the slot upper
    /// bound (the collection's point capacity), so no growth is needed until
    /// the collection grows.
    pub(crate) fn create(
        gen_dir: &std::path::Path,
        space: &str,
        dim: usize,
        metric: DistanceMetric,
        config: &QuantizationConfig,
        capacity: u64,
    ) -> Result<Self> {
        let dir = Self::quant_dir(gen_dir, space);
        std::fs::create_dir_all(&dir)?;
        let store = QuantStore::create(&dir, dim, metric, config, u32::MAX, capacity)?;
        // `QuantStore::create` marks scalar/binary ready with a dummy scale.
        // A fresh per-space file is zero-filled, so it must stay unusable until
        // `rebuild` encodes real rows; otherwise traversal would compare every
        // node against the calibration minimum.
        store.mark_stale()?;
        Ok(Self {
            dim,
            metric,
            store,
            covered_rows: AtomicU64::new(u64::MAX),
        })
    }

    /// Open persisted codes, if they are present and usable for this space.
    ///
    /// Any mismatch (missing files, corrupt meta, wrong dim/metric) returns
    /// `Ok(None)`: the caller then traverses exact vectors instead. This is
    /// deliberately not an error — codes are an optimization.
    pub(crate) fn open(
        gen_dir: &std::path::Path,
        space: &str,
        dim: usize,
        metric: DistanceMetric,
        config: &QuantizationConfig,
        capacity: u64,
    ) -> Result<Option<Self>> {
        let dir = Self::quant_dir(gen_dir, space);
        // `QuantStore::open` tolerates a *short* code file by zero-filling the
        // tail, which is right for a collection that grew but wrong here: a
        // truncated per-space file would serve codes that decode to the
        // calibration minimum and quietly destroy recall. Require the file to
        // match the slot capacity exactly, otherwise rebuild from the rows.
        let expected = capacity.saturating_mul(config.quant_bytes_per_vector(dim) as u64);
        match std::fs::metadata(dir.join("quant.bin")) {
            Ok(meta) if meta.len() == expected => {}
            _ => return Ok(None),
        }
        let Some(store) = QuantStore::open(&dir, dim, metric, u32::MAX, capacity)? else {
            return Ok(None);
        };
        Ok(Some(Self {
            dim,
            metric,
            store,
            // The rows the codes cover are not persisted: assume the file
            // matches the snapshot it was written with and let the first
            // checkpoint verify the live count.
            covered_rows: AtomicU64::new(u64::MAX),
        }))
    }

    /// Record that `slot` now has a code. The write path calls this for every
    /// newly written slot so a checkpoint can tell whether a full re-encode is
    /// needed without walking the codes.
    pub(crate) fn note_written(&self) {
        let _ = self
            .covered_rows
            .try_update(Ordering::AcqRel, Ordering::Acquire, |rows| {
                (rows != u64::MAX).then(|| rows.saturating_add(1))
            });
    }

    /// Record that a coded slot stopped being live.
    pub(crate) fn note_deleted(&self) {
        let _ = self
            .covered_rows
            .try_update(Ordering::AcqRel, Ordering::Acquire, |rows| {
                (rows != u64::MAX && rows > 0).then(|| rows - 1)
            });
    }

    /// Whether the codes can be used for traversal right now.
    pub(crate) fn is_ready(&self) -> bool {
        self.store.is_ready()
    }

    /// Whether the codes already cover `rows` live rows.
    pub(crate) fn covers(&self, rows: u64) -> bool {
        self.covered_rows.load(Ordering::Acquire) == rows && self.is_ready()
    }

    /// Encode the current live rows from the authoritative column. Used at a
    /// checkpoint when the codes are missing or no longer cover the rows.
    pub(crate) fn rebuild(
        &self,
        slots: &[u32],
        access: &dyn VectorAccess,
        sample_budget_bytes: u64,
    ) -> Result<()> {
        let stopped = std::sync::atomic::AtomicBool::new(false);
        // Cover the highest slot before encoding: the code file is allocated
        // by capacity, and a fresh space starts at zero.
        if let Some(highest) = slots.iter().copied().max() {
            let capacity = self.store.meta_snapshot().slot_capacity;
            if u64::from(highest) >= capacity {
                self.store.grow_to(u64::from(highest) + 1)?;
            }
        }
        // Mark unusable before touching the file: a crash mid-build leaves a
        // partial file, and `is_ready` gates every read of it.
        self.covered_rows.store(u64::MAX, Ordering::Release);
        self.store.rebuild_from_access(
            slots,
            access,
            self.dim,
            &stopped,
            sample_budget_bytes,
        )?;
        self.covered_rows
            .store(slots.len() as u64, Ordering::Release);
        Ok(())
    }

    /// Quantize one authoritative vector into `slot`. Called from the write
    /// path for every newly written slot so the codes track the graph without
    /// a full rebuild at each checkpoint.
    pub(crate) fn write_vector(&self, slot: u32, vector: &[f32]) -> Result<()> {
        let capacity = self.store.meta_snapshot().slot_capacity;
        if u64::from(slot) >= capacity {
            // Grow with headroom so a write burst does not fsync per point.
            let target = u64::from(slot)
                .saturating_add(1)
                .max(capacity.saturating_mul(2));
            self.store.grow_to(target)?;
        }
        self.store.write_slot(u64::from(slot), vector)?;
        self.note_written();
        Ok(())
    }

    /// Run `f` with a quantized query context over the current code snapshot.
    /// Returns `Ok(None)` when the codes are not usable, which tells the
    /// caller to traverse exact vectors.
    pub(crate) fn with_query<R>(
        &self,
        query: &[f32],
        f: impl FnOnce(&crate::index::hnsw::HnswQuantCtx<'_>) -> R,
    ) -> Result<Option<R>> {
        if !self.is_ready() {
            return Ok(None);
        }
        #[cfg(test)]
        QUANTIZED_PROBES.fetch_add(1, Ordering::Relaxed);
        let quant_query: QuantQuery<'_> = self.store.encode_query(query, self.metric)?;
        let snapshot = self.store.snapshot();
        let segments: &[Arc<Mmap>] = &snapshot;
        let ctx = crate::index::hnsw::HnswQuantCtx {
            bytes_per_vector: self.store.bytes_per_vector(),
            slot_base: 0,
            snapshot: segments,
            query: &quant_query,
        };
        Ok(Some(f(&ctx)))
    }

    /// Operational state for `SpaceStatus.quantization`.
    pub(crate) fn state(&self) -> &'static str {
        if self.is_ready() {
            "ready"
        } else {
            "partial"
        }
    }

    /// Whether this config is something a named space can actually use.
    /// Product quantization needs a trained codebook with a scheduling model
    /// the named path does not have, so it stays unsupported there.
    pub(crate) fn supports(config: &QuantizationConfig) -> bool {
        !matches!(config.quant_type, QuantizationType::Product { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::MmapVectorAccess;
    use memmap2::MmapOptions;
    use std::io::Write;

    const DIM: usize = 4;

    fn mmap_source(dir: &std::path::Path, rows: &[(u32, Vec<f32>)]) -> (Vec<Arc<Mmap>>, Vec<f32>) {
        let max_slot = rows.iter().map(|(slot, _)| *slot).max().unwrap_or(0) as usize;
        let mut flat = vec![0.0f32; (max_slot + 1) * DIM];
        for (slot, vector) in rows {
            flat[(*slot as usize) * DIM..(*slot as usize + 1) * DIM].copy_from_slice(vector);
        }
        let path = dir.join("rows.bin");
        let mut file = std::fs::File::create(&path).unwrap();
        let bytes =
            unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4) };
        file.write_all(bytes).unwrap();
        drop(file);
        let file = std::fs::File::open(&path).unwrap();
        let mmap = unsafe { MmapOptions::new().map(&file).unwrap() };
        (vec![Arc::new(mmap)], flat)
    }

    fn rows(n: u32) -> Vec<(u32, Vec<f32>)> {
        (0..n)
            .map(|i| (i, vec![(i % 7) as f32 * 0.1, 1.0, -0.5, 0.25]))
            .collect()
    }

    #[test]
    fn scalar_codes_build_persist_and_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        let owned = rows(20);
        let (segments, _flat) = mmap_source(dir.path(), &owned);
        let access = MmapVectorAccess::new(&segments, 1 << 20, DIM);
        let slots: Vec<u32> = owned.iter().map(|(slot, _)| *slot).collect();
        let config = QuantizationConfig::scalar(0.99);

        let quant =
            SpaceQuant::create(&gen, "v", DIM, DistanceMetric::Euclid, &config, 32).unwrap();
        assert!(!quant.covers(20));
        quant
            .rebuild(
                &slots,
                &access,
                crate::storage::build_budget::BUILD_SAMPLE_BUDGET_BYTES,
            )
            .unwrap();
        assert!(quant.is_ready());
        assert!(quant.covers(20));
        assert_eq!(quant.state(), "ready");

        let reopened = SpaceQuant::open(
            &gen,
            "v",
            DIM,
            DistanceMetric::Euclid,
            &QuantizationConfig::scalar(0.99),
            32,
        )
        .unwrap()
        .expect("codes survive a reopen");
        assert!(reopened.is_ready());
    }

    #[test]
    fn binary_codes_and_missing_directory_degrade_to_none() {
        let dir = tempfile::tempdir().unwrap();
        let gen = dir.path().join("g");
        std::fs::create_dir_all(&gen).unwrap();
        // No codes yet: opening is a soft miss, never an error.
        assert!(SpaceQuant::open(
            &gen,
            "v",
            DIM,
            DistanceMetric::Cosine,
            &QuantizationConfig::binary(),
            8
        )
        .unwrap()
        .is_none());

        let owned = rows(4);
        let (segments, _flat) = mmap_source(dir.path(), &owned);
        let access = MmapVectorAccess::new(&segments, 1 << 20, DIM);
        let slots: Vec<u32> = owned.iter().map(|(slot, _)| *slot).collect();
        let config = QuantizationConfig::binary();
        let quant = SpaceQuant::create(&gen, "v", DIM, DistanceMetric::Cosine, &config, 8).unwrap();
        quant
            .rebuild(
                &slots,
                &access,
                crate::storage::build_budget::BUILD_SAMPLE_BUDGET_BYTES,
            )
            .unwrap();
        assert!(quant.is_ready());

        // A truncated code file must degrade to "no codes" instead of failing.
        let path = SpaceQuant::quant_dir(&gen, "v").join("quant.bin");
        std::fs::write(&path, vec![0u8; 3]).unwrap();
        let reopened = SpaceQuant::open(
            &gen,
            "v",
            DIM,
            DistanceMetric::Cosine,
            &QuantizationConfig::binary(),
            8,
        );
        assert!(reopened.is_ok());
        if let Ok(Some(store)) = reopened {
            assert!(!store.is_ready(), "a corrupt code file is not ready");
        }
    }

    #[test]
    fn product_quantization_is_not_supported_for_named_spaces() {
        let product = QuantizationConfig::product(crate::types::CompressionRatio::X4);
        assert!(!SpaceQuant::supports(&product));
        assert!(SpaceQuant::supports(&QuantizationConfig::scalar(0.99)));
    }
}
