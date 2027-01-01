//! Shared build-time admission budget.
//!
//! A build is admitted when the collection's current admission estimate plus
//! the estimated transient bytes of the build fit the optional per-collection
//! `build_memory_budget_bytes` and the optional engine-wide memory account.
//! Failure is a soft skip: derived indexes are not published and the
//! collection keeps serving exact scan.
//!
//! All build sites share [`BuildPlan`] so that the bytes reserved by
//! [`begin_build`] match the sampling and temporary buffers the build uses.

use std::sync::Arc;

use crate::engine::memory::{MemoryAccount, MemoryReservation};
use crate::types::{DistanceMetric, HnswConfig, IvfConfig, QuantizationType, StorageConfig};

/// Default transient sampling budget for a single build.
pub(crate) const BUILD_SAMPLE_BUDGET_BYTES: u64 = 64 * 1024 * 1024;

/// Effective transient sample budget, measured in decoded `f32` sample bytes.
///
/// Derived from the *remaining* budget of both the per-collection build budget
/// and the engine memory account (whichever is configured; the tighter wins),
/// capped at 64 MiB and at a quarter of that remaining headroom. No 1 MiB
/// floor: a tiny remaining budget cannot force a minimum sample that would
/// exceed the reservation. `0` means a training build must be skipped.
pub(crate) fn sample_budget_bytes(
    storage: &StorageConfig,
    store_used: u64,
    account: Option<&Arc<MemoryAccount>>,
) -> u64 {
    let mut remaining: Option<u64> = None;
    if let Some(budget) = storage.build_memory_budget_bytes {
        remaining = Some(budget.saturating_sub(store_used));
    }
    if let Some(account) = account {
        if let Some(headroom) = account.headroom() {
            remaining = Some(remaining.map_or(headroom, |v| v.min(headroom)));
        }
    }
    match remaining {
        Some(bytes) => (bytes / 4).min(BUILD_SAMPLE_BUDGET_BYTES),
        None => BUILD_SAMPLE_BUDGET_BYTES,
    }
}

/// Estimated transient bytes of one build plus the sample budget it carries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct BuildPlan {
    /// Extra bytes reserved beyond the collection's steady-state estimate.
    pub extra: u64,
    /// Decoded `f32` sample bytes the build may allocate; `0` disables
    /// training-sample allocation.
    pub sample_bytes: u64,
}

impl BuildPlan {
    pub(crate) fn with_sample(mut self, sample_bytes: u64) -> Self {
        self.sample_bytes = sample_bytes;
        self.extra = self.extra.saturating_add(sample_bytes);
        self
    }

    pub(crate) fn accumulate(&mut self, other: BuildPlan) {
        self.extra = self.extra.saturating_add(other.extra);
        self.sample_bytes = self.sample_bytes.saturating_add(other.sample_bytes);
    }
}

/// Heap bytes of one HNSW node including edges at `m`.
pub(crate) fn hnsw_node_bytes(m: usize) -> u64 {
    64u64.saturating_add((2u64.saturating_mul(m as u64)).saturating_add(1).saturating_mul(4))
}

/// Workers a local HNSW build actually runs on, mirroring
/// `HnswIndex::build_from_access`: unset/0 and 1 build sequentially (the
/// global rayon pool or a dedicated single-thread pool); `n >= 2` spawns a
/// dedicated pool of `min(n, live)` workers. The global rayon thread count
/// is misleading here — a build configured with more workers than the global
/// pool gets its own larger pool and more per-worker beam-search scratch.
pub(crate) fn hnsw_build_workers(config: &HnswConfig, live: u64) -> u64 {
    match config.max_indexing_threads {
        Some(threads) if threads >= 2 => (threads as u64).min(live.max(1)).max(1),
        _ => 1,
    }
}

/// HNSW build: one transient heap graph for the live set plus per-worker
/// beam-search scratch. HNSW has no training sample.
pub(crate) fn hnsw_plan(config: &HnswConfig, live: u64) -> BuildPlan {
    let per_node = hnsw_node_bytes(config.m);
    let ef = config.ef_construct.max(config.m.saturating_mul(2)).max(1) as u64;
    let parallel = hnsw_build_workers(config, live)
        .saturating_mul(ef)
        .saturating_mul(16);
    BuildPlan {
        extra: live
            .saturating_mul(per_node)
            .saturating_add(parallel),
        sample_bytes: 0,
    }
}

/// Multiplier for Cosine/Dot normalized copy of the IVF training sample.
pub(crate) fn ivf_spherical_factor(metric: DistanceMetric) -> u64 {
    match metric {
        DistanceMetric::Cosine | DistanceMetric::Dot => 2,
        _ => 1,
    }
}

/// IVF build: training sample (including the normalized copy for Cosine/Dot)
/// plus centroids and inverted-list metadata for every segment built in one
/// pass. The segments' indexes coexist in memory until publication.
pub(crate) fn ivf_plan(
    config: &IvfConfig,
    metric: DistanceMetric,
    dim: usize,
    live: u64,
    segments: usize,
    sample_bytes: u64,
) -> BuildPlan {
    let lists = config.effective_lists(live) as u64;
    let centroids = (segments as u64)
        .saturating_mul(lists)
        .saturating_mul(dim as u64)
        .saturating_mul(4);
    let slot_lists = (segments as u64)
        .saturating_mul(lists)
        .saturating_mul(32);
    // One extra sample allowance covers Elkan's bound matrix, whose caller
    // ceiling is capped at the sample budget, so matrix plus sample stay
    // inside the reservation.
    BuildPlan {
        extra: sample_bytes
            .saturating_mul(ivf_spherical_factor(metric))
            .saturating_add(sample_bytes)
            .saturating_add(centroids)
            .saturating_add(slot_lists),
        sample_bytes,
    }
}

/// Quantization build: training sample plus the PQ codebook when trained.
pub(crate) fn quant_plan(
    quant_type: &QuantizationType,
    dim: usize,
    sample_bytes: u64,
) -> BuildPlan {
    let codebook = match quant_type {
        QuantizationType::Product { .. } => 256u64
            .saturating_mul(dim as u64)
            .saturating_mul(4),
        _ => 0,
    };
    // Product training runs k-means per subspace; one extra sample allowance
    // covers Elkan's matrix, capped at the sample budget by the caller.
    let elkan_allowance = if matches!(quant_type, QuantizationType::Product { .. }) {
        sample_bytes
    } else {
        0
    };
    BuildPlan {
        extra: sample_bytes
            .saturating_add(codebook)
            .saturating_add(elkan_allowance),
        sample_bytes,
    }
}

/// Holds the engine-account build reservation until the build finishes, and
/// carries the approved sample budget down to the training routine.
#[derive(Debug)]
pub(crate) struct BuildGuard {
    _reservation: Option<MemoryReservation>,
    pub sample_bytes: u64,
}

/// Admit a build against both budgets.
///
/// Returns `None` when either budget is exceeded; the caller keeps exact scan
/// and leaves derived publication untouched.
pub(crate) fn begin_build(
    store_used: u64,
    storage: &StorageConfig,
    account: Option<Arc<MemoryAccount>>,
    collection: &str,
    plan: BuildPlan,
) -> Option<BuildGuard> {
    if let Some(budget) = storage.build_memory_budget_bytes {
        if store_used.saturating_add(plan.extra) > budget {
            tracing::info!(
                collection = %collection,
                used = store_used,
                extra = plan.extra,
                budget,
                "build budget exceeded; serving exact scan"
            );
            return None;
        }
    }
    if let Some(account) = account {
        let reservation = match account.try_reserve_build(plan.extra) {
            Some(reservation) => reservation,
            None => {
                tracing::info!(
                    collection = %collection,
                    extra = plan.extra,
                    "engine memory budget exceeded; skipping build and serving exact scan"
                );
                return None;
            }
        };
        return Some(BuildGuard {
            _reservation: Some(reservation),
            sample_bytes: plan.sample_bytes,
        });
    }
    Some(BuildGuard {
        _reservation: None,
        sample_bytes: plan.sample_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::StorageConfig;

    #[test]
    fn sample_budget_uses_remaining_headroom_without_floor() {
        let storage = StorageConfig {
            build_memory_budget_bytes: Some(40_000),
            ..StorageConfig::default()
        };
        assert_eq!(sample_budget_bytes(&storage, 0, None), 10_000);
        assert_eq!(sample_budget_bytes(&storage, 38_000, None), 500);
        assert_eq!(sample_budget_bytes(&storage, 40_000, None), 0);

        let account = Arc::new(MemoryAccount::new(Some(8_000)));
        account.register("a", 4_000);
        // Engine headroom (4_000) is tighter than per-collection 40_000/4.
        assert_eq!(sample_budget_bytes(&storage, 0, Some(&account)), 1_000);
        assert_eq!(
            sample_budget_bytes(&StorageConfig::default(), 0, Some(&account)),
            1_000
        );
        assert_eq!(
            sample_budget_bytes(&StorageConfig::default(), 0, None),
            BUILD_SAMPLE_BUDGET_BYTES
        );
    }

    #[test]
    fn build_plans_include_centroids_codebook_and_parallel_scratch() {
        let ivf = ivf_plan(
            &IvfConfig::default(),
            DistanceMetric::Cosine,
            128,
            10_000,
            2,
            1_000,
        );
        // One shared training sample (2x for Cosine) plus per-segment
        // centroids and inverted-list metadata for 2 segments x 100 lists.
        assert_eq!(ivf.sample_bytes, 1_000);
        assert_eq!(
            ivf.extra,
            1_000 * 2 + 1_000 + 2 * 100 * (128 * 4 + 32)
        );

        let hnsw = hnsw_plan(&HnswConfig::default(), 100);
        assert!(hnsw.extra > 100 * hnsw_node_bytes(16));
        assert_eq!(hnsw.sample_bytes, 0);

        let pq = quant_plan(
            &QuantizationType::Product {
                compression: crate::types::CompressionRatio::X8,
                memory: None,
            },
            128,
            1_000,
        );
        assert_eq!(pq.extra, 1_000 + 256 * 128 * 4 + 1_000);
    }
}
