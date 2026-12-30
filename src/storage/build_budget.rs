//! Shared build-time admission budget.
//!
//! A build is admitted when the collection's current admission estimate plus
//! the estimated transient bytes of the build fit the optional per-collection
//! `build_memory_budget_bytes` and the optional engine-wide memory account.
//! Failure is a soft skip: derived indexes are not published and the
//! collection keeps serving exact scan.

use std::sync::Arc;

use crate::engine::memory::{MemoryAccount, MemoryReservation};
use crate::types::StorageConfig;

/// Default transient sampling budget for a single build.
pub(crate) const BUILD_SAMPLE_BUDGET_BYTES: u64 = 64 * 1024 * 1024;

/// Effective transient sample budget: at most 64 MiB, and at most a quarter of
/// an explicitly configured per-collection build budget (floored at 1 MiB).
pub(crate) fn sample_budget_bytes(storage: &StorageConfig) -> u64 {
    let cap = match storage.build_memory_budget_bytes {
        Some(budget) => (budget / 4).max(1024 * 1024),
        None => BUILD_SAMPLE_BUDGET_BYTES,
    };
    cap.min(BUILD_SAMPLE_BUDGET_BYTES)
}

/// Holds the engine-account build reservation until the build finishes.
#[derive(Debug)]
pub(crate) struct BuildGuard {
    _reservation: Option<MemoryReservation>,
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
    extra: u64,
) -> Option<BuildGuard> {
    if let Some(budget) = storage.build_memory_budget_bytes {
        if store_used.saturating_add(extra) > budget {
            tracing::info!(
                collection = %collection,
                used = store_used,
                extra,
                budget,
                "build budget exceeded; serving exact scan"
            );
            return None;
        }
    }
    if let Some(account) = account {
        let reservation = match account.try_reserve_build(extra) {
            Some(reservation) => reservation,
            None => {
                tracing::info!(
                    collection = %collection,
                    extra,
                    "engine memory budget exceeded; skipping build and serving exact scan"
                );
                return None;
            }
        };
        return Some(BuildGuard {
            _reservation: Some(reservation),
        });
    }
    Some(BuildGuard {
        _reservation: None,
    })
}
