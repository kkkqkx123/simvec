//! Engine-wide admission accounting for the optional memory budget.
//!
//! The account tracks each collection's conservative quota estimate plus
//! temporary reservations for in-flight writes and builds. It intentionally
//! does not read process RSS: limits are enforced against the same logical
//! estimate that per-collection quotas use, with a short critical section and
//! no store locks held while accounting.

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;

use crate::error::{Result, VectorSearchError};

#[derive(Debug, Default)]
struct AccountState {
    /// Committed admission estimate per collection.
    charges: HashMap<String, u64>,
    /// Bytes reserved by in-flight writes and builds.
    reserved: u64,
}

/// Engine-level memory budget and its per-collection ledger.
#[derive(Debug)]
pub(crate) struct MemoryAccount {
    budget: Option<u64>,
    state: Mutex<AccountState>,
}

/// A temporary reservation released on drop unless committed.
#[derive(Debug)]
pub(crate) struct MemoryReservation {
    account: Arc<MemoryAccount>,
    delta: u64,
}

impl Drop for MemoryReservation {
    fn drop(&mut self) {
        if self.delta > 0 {
            let mut state = self.account.state.lock();
            state.reserved = state.reserved.saturating_sub(self.delta);
        }
    }
}

impl MemoryReservation {
    /// Release the reservation and commit the collection's new charge.
    ///
    /// Concurrent writes to the same collection can commit snapshots taken at
    /// different points in time. Keeping the maximum prevents a smaller,
    /// older snapshot from lowering the account below a newer reservation;
    /// space reclamation goes through [`MemoryAccount::reconcile`], which is
    /// called from serialized checkpoints/compactions and may lower the charge.
    pub(crate) fn commit(mut self, collection: &str, bytes: u64) {
        let mut state = self.account.state.lock();
        state.reserved = state.reserved.saturating_sub(self.delta);
        state
            .charges
            .entry(collection.to_string())
            .and_modify(|v| *v = (*v).max(bytes))
            .or_insert(bytes);
        self.delta = 0;
    }

    /// Release the reservation without changing the committed charge.
    pub(crate) fn release(self) {}
}

impl MemoryAccount {
    pub(crate) fn new(budget: Option<u64>) -> Self {
        Self {
            budget,
            state: Mutex::new(AccountState::default()),
        }
    }

    pub(crate) fn budget(&self) -> Option<u64> {
        self.budget
    }

    /// Register a newly opened/created collection's initial estimate.
    pub(crate) fn register(&self, collection: &str, bytes: u64) {
        self.state
            .lock()
            .charges
            .insert(collection.to_string(), bytes);
    }

    /// Drop a collection from the ledger.
    pub(crate) fn unregister(&self, collection: &str) {
        self.state.lock().charges.remove(collection);
    }

    /// Update a collection's committed charge after space was reclaimed.
    pub(crate) fn reconcile(&self, collection: &str, bytes: u64) {
        self.state
            .lock()
            .charges
            .insert(collection.to_string(), bytes);
    }

    fn sum_locked(state: &AccountState) -> u64 {
        state
            .charges
            .values()
            .copied()
            .fold(0u64, u64::saturating_add)
            .saturating_add(state.reserved)
    }

    /// Committed usage plus in-flight reservations, exposed for build-sample
    /// budgeting and open-time warming gates.
    pub(crate) fn total_locked(&self) -> u64 {
        Self::sum_locked(&self.state.lock())
    }

    /// Remaining budget headroom above committed usage plus reservations.
    /// `None` when no budget is configured.
    pub(crate) fn headroom(&self) -> Option<u64> {
        self.budget.map(|budget| budget.saturating_sub(self.total_locked()))
    }

    /// Total committed admission estimate.
    pub(crate) fn used(&self) -> u64 {
        self.state
            .lock()
            .charges
            .values()
            .copied()
            .fold(0u64, u64::saturating_add)
    }

    /// Bytes currently reserved by in-flight operations.
    pub(crate) fn reserved(&self) -> u64 {
        self.state.lock().reserved
    }

    /// Whether committed usage plus reservations exceeds the configured
    /// budget. Always false when no budget is configured.
    pub(crate) fn over_budget(&self) -> bool {
        match self.budget {
            Some(budget) => {
                let state = self.state.lock();
                Self::sum_locked(&state) > budget
            }
            None => false,
        }
    }

    /// Reserve the growth from `current` to `projected` for a write.
    pub(crate) fn try_reserve_write(
        self: &Arc<Self>,
        collection: &str,
        current: u64,
        projected: u64,
    ) -> Result<MemoryReservation> {
        let mut state = self.state.lock();
        let committed = state.charges.get(collection).copied().unwrap_or(0);
        let base = current.max(committed);
        let delta = projected.saturating_sub(base);
        if let Some(budget) = self.budget {
            let total = Self::sum_locked(&state);
            if total.saturating_add(delta) > budget {
                return Err(VectorSearchError::InsufficientSpace {
                    operation: format!("upsert into {collection} (engine memory budget)"),
                    needed: total.saturating_add(delta),
                    available: budget,
                });
            }
        }
        state.reserved = state.reserved.saturating_add(delta);
        Ok(MemoryReservation {
            account: Arc::clone(self),
            delta,
        })
    }

    /// Reserve transient bytes for a build. `None` when the engine budget
    /// would be exceeded; the caller skips the build and keeps exact scan.
    pub(crate) fn try_reserve_build(
        self: &Arc<Self>,
        extra: u64,
    ) -> Option<MemoryReservation> {
        let mut state = self.state.lock();
        if let Some(budget) = self.budget {
            let total = Self::sum_locked(&state);
            if total.saturating_add(extra) > budget {
                return None;
            }
        }
        state.reserved = state.reserved.saturating_add(extra);
        Some(MemoryReservation {
            account: Arc::clone(self),
            delta: extra,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_reserves_and_releases() {
        let account = Arc::new(MemoryAccount::new(Some(100)));
        account.register("a", 40);
        let res = account.try_reserve_write("a", 40, 80).unwrap();
        assert_eq!(account.used(), 40);
        assert_eq!(account.reserved(), 40);
        assert!(!account.over_budget());
        assert!(account.try_reserve_write("a", 40, 140).is_err());
        res.release();
        assert_eq!(account.reserved(), 0);
        let res = account.try_reserve_write("a", 40, 90).unwrap();
        res.commit("a", 90);
        assert_eq!(account.used(), 90);
        assert_eq!(account.reserved(), 0);
        assert!(account.over_budget() == false);
        assert!(account.try_reserve_build(20).is_none());
        assert!(account.try_reserve_build(10).is_some());
    }

    #[test]
    fn over_budget_on_open_allows_reads_but_blocks_growth() {
        let account = Arc::new(MemoryAccount::new(Some(100)));
        account.register("a", 150);
        assert!(account.over_budget());
        let err = account.try_reserve_write("a", 150, 160).unwrap_err();
        assert!(matches!(
            err,
            VectorSearchError::InsufficientSpace { .. }
        ));
        account.reconcile("a", 80);
        assert!(!account.over_budget());
        assert!(account.try_reserve_write("a", 80, 90).is_ok());
    }

    #[test]
    fn concurrent_commit_keeps_maximum_and_headroom_tracks_reservations() {
        let account = Arc::new(MemoryAccount::new(Some(200)));
        account.register("a", 40);
        assert_eq!(account.headroom(), Some(160));

        let newer = account.try_reserve_write("a", 40, 120).unwrap();
        let older = account.try_reserve_write("a", 40, 70).unwrap();
        // Both in-flight deltas (80 + 30) count against headroom.
        assert_eq!(account.headroom(), Some(50));
        // Committing the smaller snapshot first must not erase the larger one.
        older.commit("a", 70);
        assert_eq!(account.used(), 70);
        newer.commit("a", 120);
        assert_eq!(account.used(), 120);
        assert_eq!(account.headroom(), Some(80));

        let guard = account.try_reserve_build(30).unwrap();
        assert_eq!(account.headroom(), Some(50));
        assert_eq!(account.total_locked(), 150);
        drop(guard);
        assert_eq!(account.headroom(), Some(80));

        assert_eq!(MemoryAccount::new(None).headroom(), None);
    }
}
