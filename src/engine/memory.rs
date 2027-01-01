//! Engine-wide admission accounting for the optional memory budget.
//!
//! The account tracks each collection's conservative quota estimate plus
//! temporary reservations for in-flight writes and builds. It intentionally
//! does not read process RSS: limits are enforced against the same logical
//! estimate that per-collection quotas use, with a short critical section.
//! The account lock is a leaf: accounting never acquires a store lock.

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;

use crate::error::{Result, VectorSearchError};

#[derive(Debug, Default)]
struct AccountState {
    /// Committed admission estimate per collection.
    charges: HashMap<String, u64>,
    /// Saturating sum of `charges`, maintained incrementally so reserve and
    /// headroom queries stay constant-time in the collection count.
    committed_total: u64,
    /// Per-collection mutation counter. A reconcile captured before a write
    /// commit must not overwrite that commit, so `reconcile` variants compare
    /// the version observed when their snapshot was taken. Counters survive
    /// `unregister` so a stale snapshot cannot match a later registration.
    versions: HashMap<String, u64>,
    /// Bytes reserved by in-flight writes and builds.
    reserved: u64,
}

impl AccountState {
    fn total(&self) -> u64 {
        self.committed_total.saturating_add(self.reserved)
    }

    fn version(&self, collection: &str) -> u64 {
        self.versions.get(collection).copied().unwrap_or(0)
    }

    fn bump(&mut self, collection: &str) {
        let version = self.versions.entry(collection.to_string()).or_insert(0);
        *version = version.wrapping_add(1);
    }

    /// Replace one collection's committed charge, keeping the running total
    /// and the mutation counter in step. Used by registration (which may
    /// insert a new collection) and by updates of an already registered one.
    fn set_charge(&mut self, collection: &str, bytes: u64) {
        let old = self.charges.insert(collection.to_string(), bytes).unwrap_or(0);
        self.committed_total = self
            .committed_total
            .saturating_sub(old)
            .saturating_add(bytes);
        self.bump(collection);
    }

    /// Update an already-registered collection only. Returns false when the
    /// collection is not registered, so a detached handle left over after
    /// `delete_collection` or `promote_temp_collection` cannot re-create a
    /// ledger entry for a removed collection.
    fn update_registered_charge(&mut self, collection: &str, bytes: u64) -> bool {
        let Some(old) = self.charges.get(collection).copied() else {
            return false;
        };
        if old != bytes {
            self.set_charge(collection, bytes);
        }
        true
    }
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
        // A handle detached by delete/promote may finish a write after it was
        // unregistered. Its commit must not re-insert a charge for a name the
        // engine no longer serves.
        if state.charges.contains_key(collection) {
            let old = state.charges.get(collection).copied().unwrap_or(0);
            let merged = old.max(bytes);
            // Only a real charge change advances the collection version: a
            // commit that keeps the high-water mark must not invalidate a
            // concurrent reconcile snapshot.
            if merged != old {
                state.set_charge(collection, merged);
            }
        }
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
        self.state.lock().set_charge(collection, bytes);
    }

    /// Drop a collection from the ledger. The version counter is retained so
    /// a snapshot taken before the drop cannot reconcile into a later
    /// collection reusing the name.
    pub(crate) fn unregister(&self, collection: &str) {
        let mut state = self.state.lock();
        if let Some(old) = state.charges.remove(collection) {
            state.committed_total = state.committed_total.saturating_sub(old);
        }
        state.bump(collection);
    }

    /// Current mutation counter for one collection (0 when never seen).
    pub(crate) fn version(&self, collection: &str) -> u64 {
        self.state.lock().version(collection)
    }

    /// Update a collection's committed charge after space was reclaimed.
    /// Unconditional: callers that snapshot outside the store lock should use
    /// [`Self::reconcile_if_current`] instead. Production paths use the
    /// versioned variant; this remains for tests and direct callers. Only
    /// already-registered collections are updated so a detached handle cannot
    /// resurrect a deleted entry.
    #[allow(dead_code)]
    pub(crate) fn reconcile(&self, collection: &str, bytes: u64) {
        let mut state = self.state.lock();
        state.update_registered_charge(collection, bytes);
    }

    /// Reconcile only when no commit landed since `expected_version` was
    /// observed and the collection is still registered. A concurrent write
    /// commit advances the version, so a stale checkpoint-time snapshot is
    /// dropped instead of lowering the ledger below work already admitted;
    /// the next checkpoint or compaction reconciles again. The registration
    /// check stops a handle detached by delete/promote from re-inserting the
    /// collection after `unregister` bumped its version.
    pub(crate) fn reconcile_if_current(&self, collection: &str, bytes: u64, expected_version: u64) {
        let mut state = self.state.lock();
        if state.charges.contains_key(collection) && state.version(collection) == expected_version {
            state.set_charge(collection, bytes);
        }
    }

    /// Committed usage plus in-flight reservations, exposed for build-sample
    /// budgeting and open-time warming gates.
    pub(crate) fn total_locked(&self) -> u64 {
        self.state.lock().total()
    }

    /// Remaining budget headroom above committed usage plus reservations.
    /// `None` when no budget is configured.
    pub(crate) fn headroom(&self) -> Option<u64> {
        self.budget.map(|budget| budget.saturating_sub(self.total_locked()))
    }

    /// Total committed admission estimate.
    pub(crate) fn used(&self) -> u64 {
        self.state.lock().committed_total
    }

    /// Bytes currently reserved by in-flight operations.
    pub(crate) fn reserved(&self) -> u64 {
        self.state.lock().reserved
    }

    /// Whether committed usage plus reservations exceeds the configured
    /// budget. Always false when no budget is configured.
    pub(crate) fn over_budget(&self) -> bool {
        match self.budget {
            Some(budget) => self.state.lock().total() > budget,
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
        let Some(committed) = state.charges.get(collection).copied() else {
            // Unregistered handles (deleted/promoted away) are outside the
            // engine ledger; keep their reservation local rather than
            // inserting a charge for a name the engine no longer serves.
            return Ok(MemoryReservation {
                account: Arc::clone(self),
                delta: 0,
            });
        };
        let base = current.max(committed);
        let delta = projected.saturating_sub(base);
        // A non-growing operation (delete, payload clear, or a write covered by
        // existing headroom) must stay admissible even when the account is
        // already over budget; otherwise an over-budget collection could never
        // reclaim space through deletes.
        if delta > 0 {
            if let Some(budget) = self.budget {
                let total = state.total();
                if total.saturating_add(delta) > budget {
                    return Err(VectorSearchError::InsufficientSpace {
                        operation: format!("write into {collection} (engine memory budget)"),
                        needed: total.saturating_add(delta),
                        available: budget,
                    });
                }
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
            let total = state.total();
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

/// Runs the enclosed action when dropped. Used to reconcile the engine
/// ledger after a WAL append, whatever path the surrounding apply takes:
/// a reservation released by an error drop would otherwise leave charges
/// lagging work that is already durable.
pub(crate) struct ScopeGuard<F: FnMut()> {
    action: Option<F>,
}

impl<F: FnMut()> Drop for ScopeGuard<F> {
    fn drop(&mut self) {
        if let Some(mut action) = self.action.take() {
            action();
        }
    }
}

pub(crate) fn scope_guard<F: FnMut()>(action: F) -> ScopeGuard<F> {
    ScopeGuard {
        action: Some(action),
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

    #[test]
    fn reconcile_if_current_never_lowers_below_a_newer_commit() {
        let account = Arc::new(MemoryAccount::new(Some(500)));
        account.register("a", 100);
        // A checkpoint-time snapshot observes version V and quota 100.
        let stale_version = account.version("a");
        // A write then commits a larger charge before the reconcile lands.
        let reservation = account.try_reserve_write("a", 100, 300).unwrap();
        reservation.commit("a", 300);
        account.reconcile_if_current("a", 100, stale_version);
        assert_eq!(account.used(), 300);
        // A fresh snapshot reconciles after a second write has committed.
        let fresh_version = account.version("a");
        account.reconcile_if_current("a", 250, fresh_version);
        assert_eq!(account.used(), 250);
        // Re-registering under the same name must not accept the old version.
        account.unregister("a");
        account.register("a", 40);
        account.reconcile_if_current("a", 999, stale_version);
        assert_eq!(account.used(), 40);
        // The running total tracks every mutation, including removals.
        account.unregister("a");
        assert_eq!(account.used(), 0);
        assert_eq!(account.total_locked(), 0);
    }

    #[test]
    fn unregistered_commit_and_reconcile_do_not_resurrect_a_charge() {
        let account = Arc::new(MemoryAccount::new(Some(500)));
        account.register("a", 100);
        let reservation = account.try_reserve_write("a", 100, 250).unwrap();
        account.unregister("a");
        assert_eq!(account.used(), 0);
        // A write already in flight when the collection was removed must not
        // write its charge back into the ledger.
        reservation.commit("a", 250);
        assert_eq!(account.used(), 0);
        assert_eq!(account.reserved(), 0);
        // A maintenance job holding a detached handle reconciles with the
        // post-unregister version; the registration check still rejects it.
        let version = account.version("a");
        account.reconcile_if_current("a", 250, version);
        account.reconcile("a", 250);
        assert_eq!(account.used(), 0);
        // A detached handle's reservation is a local no-op, not a new charge.
        let detached = account.try_reserve_write("a", 0, 100).unwrap();
        assert_eq!(account.reserved(), 0);
        detached.commit("a", 100);
        assert_eq!(account.used(), 0);
    }
}
