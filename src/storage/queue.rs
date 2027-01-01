//! Per-collection commit queue: WAL group commit plus a single applier.
//!
//! [`CollectionStore::apply_txn`](super::CollectionStore::apply_txn) is split
//! into four steps so that the store write lock never covers an fsync:
//!
//! 1. **reserve** — one short `inner.write()` critical section records the
//!    new ids as a presence set and pushes the ticket (no LSN, no slot
//!    number — both are assigned later in log order);
//! 2. **flush** — the worker drains the whole backlog, assigns contiguous
//!    LSNs in queue order under one short `inner.write()`, then appends the
//!    batch to the WAL, so concurrent writers share a single fsync (real
//!    group commit);
//! 3. **apply** — the same worker applies the batch in lsn order under a short
//!    `inner.write()`;
//! 4. **complete** — the worker settles the ticket and wakes its caller.
//!
//! Three invariants depend on this shape:
//!
//! - **log order ≡ apply order ≡ reserve order.** Queue position is fixed at
//!   reserve time; LSNs and slots are assigned in that same order at flush
//!   and apply time. Replay walks the log in that order, so the slot numbers
//!   a reopened store rebuilds are identical to the live ones by construction.
//! - **no LSN holes.** The worker is the only bulk LSN assigner; a failed
//!   batch rolls `next_lsn` back to the batch start (no checkpoint marker can
//!   race it — markers are allocated under the queue gate or through this
//!   same queue). Segment-name continuity (`next == prev_last + 1`) stays
//!   sound because holes cannot occur.
//! - **apply after durable.** A batch is applied only once its flush returned.
//!   A failed batch is rolled back by the WAL, its LSNs are returned and its
//!   reservations are cleared, so nothing exists in memory that the log could
//!   not restore.
//!
//! One worker thread per collection, created on the first transaction. It is
//! the only applier, which is what keeps the ordering invariant trivially
//! true; the apply path therefore never enqueues (asserted, because waiting
//! for its own batch would deadlock).
//!
//! Lock order: `inner → queue state`. The worker takes `inner.write()` to
//! apply and the queue state to settle a ticket, in that order; writers take
//! `inner.write()` to reserve and the queue state to enqueue, in that order.
//! Quiescing (checkpoint / compaction) takes the queue state alone and never
//! holds `inner` while waiting, so no cycle forms.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use super::{set_applying, set_commit_worker, CollectionStore, WalRecord};
use crate::error::{Result, VectorSearchError};

/// How long a writer tolerates a stalled applier before giving up.
///
/// This bounds *stall*, not service: the deadline only expires while the
/// worker makes no progress (no batch taken, no WAL flush, no ticket
/// settled, no applied ops). A slow but alive applier — long serial graph
/// inserts, fsync stalls, a contended machine — keeps extending it; only a
/// stuck or dead applier trips it, and failing the write is the only
/// recovery that leaves the collection usable for reads.
///
/// This is the base budget for a small transaction. Large `insert-batch`
/// values legitimately need more: devs measures ~5ms per point (1000-point
/// batches average ~5s for openai_small_50k), so a 5000-point batch needs
/// ~25s plus variance. Use [`timeout_for_ops`] for the effective
/// per-transaction stall bound.
pub(crate) const APPLY_WAIT_TIMEOUT: Duration = Duration::from_secs(30);

/// Effective stall bound for a transaction of `ops_len` records.
///
/// Base budget plus 10ms per record (2x the measured ~5ms per point) so
/// larger batches tolerate proportionally longer stalls while still failing
/// fast on a stuck worker. The worker still poisons and fails waiters
/// immediately on panic or apply error, independent of this bound.
#[inline]
pub(crate) fn timeout_for_ops(ops_len: usize) -> Duration {
    APPLY_WAIT_TIMEOUT.saturating_add(Duration::from_millis(10 * ops_len as u64))
}

/// Ticket phases observed by waiters and by `poison`.
///
/// Transitions happen while holding `CommitQueue::state`, so "still in
/// `queue`" (and therefore cancellable) and "already taken by the worker"
/// are mutually exclusive facts:
///
/// ```text
/// Queued ─take_batch─▶ Taken ─before append─▶ Appending ─append Ok─▶ Logged
///   │                    │                       │                    │
///   ├ cancel/poison (D)  ├ validation/WAL err (D)├ panic (U)          ├ Ok / apply err (U)
///   ▼                    ▼                       ▼                    ▼
/// Settled(D)           Settled(D)              Settled(U)           Settled
/// ```
///
/// D = definite failure (never logged, safe to retry immediately);
/// U = uncertain (durable in the WAL, resolved by replay on reopen).
const PHASE_QUEUED: u8 = 0;
const PHASE_TAKEN: u8 = 1;
const PHASE_APPENDING: u8 = 2;
const PHASE_LOGGED: u8 = 3;
const PHASE_SETTLED: u8 = 4;

/// Message of a cancelled ticket: the wait timed out while the ticket was
/// still queued, and it was removed before it could reach the WAL. Definite:
/// never applied, safe to retry. The leading phrase stays stable for logs and
/// error matching.
pub(crate) const COMMIT_CANCELLED_MESSAGE: &str =
    "commit queue apply timed out; transaction cancelled before logging";

/// Completion slot shared between one writer and the queue worker.
///
/// `progress` is the queue's liveness water mark, shared so the waiter can
/// tell a slow applier (deadline extends) from a stuck one (deadline
/// expires). Standalone completions (`new`) have no queue to observe and
/// keep the plain fixed-deadline behavior.
pub(crate) struct Completion {
    outcome: Mutex<Option<Result<()>>>,
    settled: Condvar,
    progress: Option<Arc<Mutex<Instant>>>,
    /// One of `PHASE_*`. Written only while holding `CommitQueue::state`
    /// (or after the ticket is unreachable from the queue).
    phase: AtomicU8,
    /// Set when the ticket was cancelled while queued; the caller then hands
    /// back the reservation increments it recorded at enqueue time.
    cancelled: AtomicBool,
}

impl Completion {
    #[cfg(test)]
    fn new() -> Self {
        Self::with_phase(None)
    }

    fn with_progress(progress: Arc<Mutex<Instant>>) -> Self {
        Self::with_phase(Some(progress))
    }

    fn with_phase(progress: Option<Arc<Mutex<Instant>>>) -> Self {
        Self {
            outcome: Mutex::new(None),
            settled: Condvar::new(),
            progress,
            phase: AtomicU8::new(PHASE_QUEUED),
            cancelled: AtomicBool::new(false),
        }
    }

    fn set_phase(&self, phase: u8) {
        self.phase.store(phase, Ordering::Release);
    }

    fn phase(&self) -> u8 {
        self.phase.load(Ordering::Acquire)
    }

    pub(crate) fn was_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    fn settle(self: &Arc<Self>, outcome: Result<()>) {
        self.set_phase(PHASE_SETTLED);
        *self.outcome.lock() = Some(outcome);
        self.settled.notify_all();
    }

    /// Block until the worker settles this ticket, or until `timeout`
    /// elapses with no worker progress.
    ///
    /// Standalone form used by tests and by queue-less callers: a deadline
    /// miss is reported locally without cancelling anything.
    #[cfg(test)]
    pub(crate) fn wait(&self, timeout: Duration) -> Result<()> {
        let mut outcome = self.outcome.lock();
        if outcome.is_none() {
            // Slice the wait so worker progress can extend the deadline: a
            // stall longer than `timeout` with zero progress means the
            // applier is stuck or dead.
            let slice = Duration::from_secs(1).min(timeout);
            if slice.is_zero() {
                return Err(Self::timed_out());
            }
            let mut last_progress = Instant::now();
            loop {
                self.settled.wait_for(&mut outcome, slice);
                if outcome.is_some() {
                    break;
                }
                if let Some(latest) = self.latest_progress() {
                    last_progress = last_progress.max(latest);
                }
                if Instant::now().duration_since(last_progress) >= timeout {
                    break;
                }
            }
        }
        match outcome.take() {
            Some(outcome) => outcome,
            None => Err(Self::timed_out()),
        }
    }

    /// Wait for this ticket's settlement with the queue's cancellation rule.
    ///
    /// While the ticket is still `Queued`, the stall deadline applies: once
    /// `timeout` passes without worker progress the ticket is removed from
    /// the queue (`CommitQueue::try_cancel`) and settled as a *definite*
    /// failure — it never reaches the WAL, so the writer may retry at once.
    ///
    /// Once the worker has taken the ticket (`Taken` or later) the deadline
    /// no longer applies: the outcome is whatever the worker settles (Ok, a
    /// definite pre-log failure, or an uncertain post-log failure). The
    /// worker settles or poisons every taken ticket, so this wait always
    /// ends in a real outcome rather than a guessed timeout error.
    pub(crate) fn wait_queued(
        self: &Arc<Self>,
        queue: &CommitQueue,
        timeout: Duration,
    ) -> Result<()> {
        let mut outcome = self.outcome.lock();
        let mut last_progress = Instant::now();
        let slice = Duration::from_millis(25)
            .min(timeout)
            .max(Duration::from_millis(1));
        let mut drain_poison = false;
        loop {
            if let Some(result) = outcome.take() {
                return result;
            }
            if drain_poison || self.phase() != PHASE_QUEUED {
                // The worker owns the ticket (or a poison is settling it):
                // there is no deadline to enforce any more, only the outcome.
                self.settled.wait(&mut outcome);
                continue;
            }
            if let Some(latest) = self.latest_progress() {
                if latest > last_progress {
                    last_progress = latest;
                }
            }
            if Instant::now().duration_since(last_progress) >= timeout {
                // Drop the outcome lock before taking the queue state lock:
                // the lock order is `state -> outcome` (settle / poison take
                // `state` first and the outcome lock only after releasing it).
                drop(outcome);
                let cancel = queue.try_cancel(self);
                outcome = self.outcome.lock();
                match cancel {
                    CancelOutcome::Cancelled | CancelOutcome::AlreadyTaken => {}
                    CancelOutcome::Poisoned => drain_poison = true,
                }
                // Re-check: a cancel settled the outcome; a take moved the
                // phase past Queued; a poison is about to settle us.
                continue;
            }
            self.settled.wait_for(&mut outcome, slice);
        }
    }

    fn latest_progress(&self) -> Option<Instant> {
        self.progress.as_ref().map(|progress| *progress.lock())
    }

    #[cfg(test)]
    fn timed_out() -> VectorSearchError {
        VectorSearchError::Internal(COMMIT_CANCELLED_MESSAGE.to_string())
    }
}

/// Result of a waiter's attempt to cancel its still-queued ticket.
pub(super) enum CancelOutcome {
    /// The ticket was still queued and has been removed and settled as a
    /// definite failure.
    Cancelled,
    /// The worker already took the ticket; the waiter must wait for its
    /// real outcome without a deadline.
    AlreadyTaken,
    /// The queue is poisoned; the poison pass settles every waiter.
    Poisoned,
}

/// One queued transaction: its ops and the caller waiting on it. The LSN is
/// assigned by the worker at flush time, in queue order.
pub(super) struct Ticket {
    pub(super) ops: Vec<WalRecord>,
    completion: Arc<Completion>,
    /// When the writer enqueued this transaction: the worker bills the
    /// enqueue-to-take delay here so writers can split queueing from
    /// flush and apply in their wait.
    enqueued_at: Instant,
    /// Slots/payload bytes this transaction added to the store's in-flight
    /// projection. The worker releases them once the ticket reaches a
    /// terminal state so an applied batch is never double-counted.
    pub(super) inflight_fresh: u64,
    pub(super) inflight_payload_bytes: u64,
}

struct QueueState {
    /// Tickets waiting to be flushed and applied, in lsn order.
    queue: VecDeque<Ticket>,
    /// Every unsettled ticket, whether queued or held by the worker. Keeping
    /// the completions here lets a failure settle waiters that the worker
    /// already took out of the queue.
    waiters: Vec<Arc<Completion>>,
    /// Enqueued but not yet applied transactions.
    in_flight: usize,
    /// Set while a checkpoint / compaction critical section is draining or
    /// holding the queue: new writers wait, so no WAL append can interleave
    /// with the log truncate those sections perform.
    ///
    /// Counted, never a flag: an explicit `compact_collection` call can race
    /// the maintenance worker's checkpoint for the same collection, and the
    /// first of the two finishing must not open the gate while the other is
    /// still inside its log-truncate window.
    quiescing: usize,
    /// Writers that passed the gate but have not enqueued yet. Quiescing
    /// waits for this to reach zero as well as for the queue to drain: a
    /// writer already inside the store write lock must never block on the
    /// gate, or a maintenance pass waiting for that lock would deadlock
    /// against it.
    writers: usize,
    /// Set after the worker died or an apply failed: writes fail fast.
    poisoned: bool,
    /// Worker thread, spawned by the first transaction.
    worker: Option<JoinHandle<()>>,
    /// Set when the collection is dropped: the worker exits.
    shutdown: bool,
    /// Tickets ever enqueued (monotonic). Test-only observation hook: it lets
    /// a test wait for its writers to have queued without depending on how
    /// far the worker got.
    #[cfg(test)]
    enqueued_total: u64,
    /// Test-only: park the worker before it takes its next batch, so a test
    /// can fill the queue deterministically.
    #[cfg(test)]
    hold: bool,
    /// Test-only: true while the worker is parked on `hold`.
    #[cfg(test)]
    parked: bool,
    /// Test-only: make the worker panic before flushing its next batch.
    #[cfg(test)]
    panic_before_flush: bool,
    /// Test-only: park the worker after it took its batch, before the WAL
    /// append. Lets a test hold a ticket in the `Taken` phase deterministically.
    #[cfg(test)]
    hold_taken: bool,
    /// Test-only: true while the worker is parked on `hold_taken`.
    #[cfg(test)]
    parked_taken: bool,
    /// Test-only: make the worker panic after the batch was logged, before
    /// it is applied (the `Logged` phase).
    #[cfg(test)]
    panic_after_logged: bool,
}

/// Guard over a maintenance critical section (checkpoint / compaction).
///
/// Dropping it — including while unwinding a panic — releases one gate
/// registration, so a failed maintenance pass cannot leave writers blocked
/// forever.
pub(crate) struct QuiesceGuard<'a>(&'a CommitQueue);

impl<'a> QuiesceGuard<'a> {
    /// Take one registration on the gate: writers stop entering from here.
    fn register(queue: &'a CommitQueue) -> Self {
        {
            let mut state = queue.state.lock();
            state.quiescing += 1;
        }
        Self(queue)
    }

    /// Block until no transaction is queued and no writer is on its way in.
    fn wait_drained(&self) {
        let mut state = self.0.state.lock();
        while (state.in_flight > 0 || state.writers > 0) && !state.poisoned {
            self.0.drained.wait(&mut state);
        }
    }
}

impl Drop for QuiesceGuard<'_> {
    fn drop(&mut self) {
        {
            let mut state = self.0.state.lock();
            state.quiescing = state.quiescing.saturating_sub(1);
        }
        self.0.work.notify_all();
    }
}

/// Guard for the gap between passing the queue gate and enqueueing.
///
/// Held only for the store's reserve critical section: it lets quiescing see
/// that a writer is on its way in, without that writer ever blocking on the
/// gate while it holds the store write lock.
pub(crate) struct WritePermit<'a>(&'a CommitQueue);

impl Drop for WritePermit<'_> {
    fn drop(&mut self) {
        let mut state = self.0.state.lock();
        state.writers -= 1;
        let drained = state.writers == 0 && state.in_flight == 0;
        drop(state);
        if drained {
            self.0.drained.notify_all();
        }
    }
}

/// Commit queue of one collection: group commit in, ordered apply out.
pub(crate) struct CommitQueue {
    state: Mutex<QueueState>,
    /// Signalled when work arrives, the gate opens or shutdown starts.
    work: Condvar,
    /// Signalled when the last in-flight transaction is applied.
    drained: Condvar,
    /// Liveness water mark: the worker advances it every time it takes a
    /// batch, finishes a WAL flush, settles a ticket or applies a chunk of
    /// ops. Waiters extend their stall deadline while it moves.
    progress: Arc<Mutex<Instant>>,
    /// Test-only: replaces `timeout_for_ops` so the cancel path can be made
    /// deterministic without waiting out the production 30s budget.
    #[cfg(test)]
    stall_timeout: Mutex<Option<Duration>>,
}

impl CommitQueue {
    pub(crate) fn new() -> Self {
        Self {
            progress: Arc::new(Mutex::new(Instant::now())),
            state: Mutex::new(QueueState {
                queue: VecDeque::new(),
                waiters: Vec::new(),
                in_flight: 0,
                quiescing: 0,
                writers: 0,
                poisoned: false,
                worker: None,
                shutdown: false,
                #[cfg(test)]
                enqueued_total: 0,
                #[cfg(test)]
                hold: false,
                #[cfg(test)]
                parked: false,
                #[cfg(test)]
                panic_before_flush: false,
                #[cfg(test)]
                hold_taken: false,
                #[cfg(test)]
                parked_taken: false,
                #[cfg(test)]
                panic_after_logged: false,
            }),
            work: Condvar::new(),
            drained: Condvar::new(),
            #[cfg(test)]
            stall_timeout: Mutex::new(None),
        }
    }

    /// Queue one transaction and return its completion slot.
    ///
    /// The caller must hold the store write lock: the id reservations and the
    /// queue position are decided together, so the worker's later LSN
    /// assignment (in queue order) agrees with the reservation order.
    pub(crate) fn enqueue(
        queue: &Arc<Self>,
        store: &Weak<CollectionStore>,
        ops: Vec<WalRecord>,
        inflight_fresh: u64,
        inflight_payload_bytes: u64,
    ) -> Result<Arc<Completion>> {
        let completion = Arc::new(Completion::with_progress(Arc::clone(&queue.progress)));
        let mut state = queue.state.lock();
        if state.poisoned {
            return Err(VectorSearchError::Internal(
                "commit queue failed; the collection refuses writes".to_string(),
            ));
        }
        state.queue.push_back(Ticket {
            ops,
            completion: Arc::clone(&completion),
            enqueued_at: Instant::now(),
            inflight_fresh,
            inflight_payload_bytes,
        });
        state.waiters.push(Arc::clone(&completion));
        state.in_flight += 1;
        #[cfg(test)]
        {
            state.enqueued_total += 1;
        }
        if state.worker.is_none() {
            let worker = std::thread::Builder::new()
                .name("simvec-commit".to_string())
                .spawn({
                    let queue = Arc::clone(queue);
                    let store = Weak::clone(store);
                    move || worker_main(queue, store)
                })?;
            state.worker = Some(worker);
        }
        drop(state);
        queue.work.notify_all();
        Ok(completion)
    }

    /// Take every queued ticket as one batch. Returns `None` on shutdown.
    ///
    /// The test hold parks the worker outside the queue's own lock, so a test
    /// can fill the queue and then let the whole backlog flush as a single
    /// batch. It is checked before the queue is looked at, so nothing is
    /// flushed while a test holds it.
    fn take_batch(&self) -> Option<Vec<Ticket>> {
        loop {
            #[cfg(test)]
            self.hold_for_test();
            let mut state = self.state.lock();
            if state.shutdown || state.poisoned {
                return None;
            }
            if !state.queue.is_empty() {
                let batch: Vec<Ticket> = std::mem::take(&mut state.queue).into_iter().collect();
                // Flip to Taken while the state lock is still held: a waiter
                // that then finds its ticket missing from `queue` in
                // `try_cancel` is guaranteed to see PHASE_TAKEN afterwards.
                for ticket in &batch {
                    ticket.completion.set_phase(PHASE_TAKEN);
                }
                drop(state);
                // The worker is alive and took work: stall deadlines extend.
                self.note_progress();
                return Some(batch);
            }
            self.work.wait(&mut state);
        }
    }

    /// Assign LSNs, flush `batch` with one WAL fsync, then apply it in order.
    ///
    /// LSNs are assigned here — in queue order, under one short write lock —
    /// so reserve order and log order always agree. A failed batch rolls the
    /// assignment back and clears its reservations: no holes, no residue.
    ///
    /// Timing is billed to the phase that spent it (queueing per ticket,
    /// one flush per batch, apply per ticket) so writers can split their
    /// wait without touching the log or apply order.
    fn run_batch(&self, store: &CollectionStore, batch: Vec<Ticket>) {
        #[cfg(test)]
        self.hold_taken_for_test();
        let taken_at = Instant::now();
        for ticket in &batch {
            store
                .metrics()
                .record_apply_queueing(taken_at.duration_since(ticket.enqueued_at));
        }
        store.metrics().record_apply_queue_depth(batch.len() as u64);
        let base = store.assign_batch_lsns(batch.len() as u64);
        // Admission validation saw each op in isolation. Re-check the whole
        // batch against the state it will be applied to so a payload that only
        // fits before several fields are merged cannot enter the log and fail
        // during apply or replay. Failure rolls the batch back like a WAL
        // error: no LSN hole, no reservation residue, no unlogged record.
        if let Err(e) = store.validate_batch_payloads(&batch) {
            store.abort_unlogged_batch(base, &batch);
            // The batch never reached the log, so every ticket gets a
            // definite failure. Preserve the user-facing `InvalidConfig`
            // classification for payload cap/page-fit rejections instead of
            // wrapping them as an internal error.
            for ticket in &batch {
                store.release_inflight(ticket.inflight_fresh, ticket.inflight_payload_bytes);
                self.settle(&ticket.completion, Err(clone_validation_error(&e)));
            }
            return;
        }
        let logged: Vec<(u64, &[WalRecord])> = batch
            .iter()
            .enumerate()
            .map(|(index, ticket)| (base + index as u64, ticket.ops.as_slice()))
            .collect();
        // From here on the log may receive bytes: a panic or any other
        // failure is "uncertain" (durable, decided by replay), never a
        // definite "did not happen".
        for ticket in &batch {
            ticket.completion.set_phase(PHASE_APPENDING);
        }
        let flush_started = Instant::now();
        let flush_outcome = store.wal().append_batch(&logged);
        store
            .metrics()
            .record_wal_flush_latency(flush_started.elapsed());
        if let Err(e) = flush_outcome {
            // Nothing in a batch that is not durable may be applied: it would
            // exist in memory while the log could not restore it. Roll back
            // the LSN assignment and drop the batch's reservations so live
            // state and replay agree on every later transaction.
            store.abort_unlogged_batch(base, &batch);
            let message = format!("wal group commit failed: {e}");
            for ticket in &batch {
                store.release_inflight(ticket.inflight_fresh, ticket.inflight_payload_bytes);
                self.settle(&ticket.completion, Err(internal(&message)));
            }
            return;
        }
        // The batch is durable: every ticket is now in the `Logged` phase,
        // and a finished flush is genuine worker progress.
        for ticket in &batch {
            ticket.completion.set_phase(PHASE_LOGGED);
        }
        store.metrics().record_wal_flush(batch.len());
        self.note_progress();
        // The record is durable but not applied: replay must reconstruct it.
        super::fault::fault_point("wal_after_append");
        #[cfg(test)]
        if self.take_panic_after_logged() {
            panic!("test-injected panic after logged");
        }
        for (index, ticket) in batch.iter().enumerate() {
            let outcome = store.apply_queued_txn(base + index as u64, &ticket.ops, Some(self));
            // This ticket is applied or failed; its in-flight projection no
            // longer exists. Remaining tickets stay counted until their turn.
            store.release_inflight(ticket.inflight_fresh, ticket.inflight_payload_bytes);
            // Applied but not acknowledged: the caller must still see the
            // transaction after a crash, and replay must not double-count it.
            super::fault::fault_point("apply_before_ack");
            let failure = outcome.as_ref().err().map(|e| e.to_string());
            if let Some(message) = failure {
                // An apply error can leave the live slot numbering diverging
                // from what replay rebuilds, so the queue stops accepting
                // writes rather than risking silent corruption. Reads keep
                // working on the applied state; poisoning also settles the
                // rest of this batch, whose waiters must not hang.
                //
                // Every logged ticket is uncertain, including the failed one:
                // its record is durable and part of it may have been applied.
                // The failed ticket is removed from the waiter list first so
                // `poison` does not settle it with the generic uncertain text
                // (it carries its own failure reason), while its `+1` is still
                // recorded before any waiter of the rest is woken.
                {
                    let mut state = self.state.lock();
                    state
                        .waiters
                        .retain(|w| !Arc::ptr_eq(w, &ticket.completion));
                }
                for rest in &batch[index + 1..] {
                    store.release_inflight(rest.inflight_fresh, rest.inflight_payload_bytes);
                }
                self.poison_with(&message, &|rest| {
                    store
                        .metrics()
                        .record_commit_outcome_uncertain(rest as u64 + 1);
                });
                self.settle(&ticket.completion, outcome);
                return;
            }
            self.settle(&ticket.completion, outcome);
        }
    }

    /// Settle one ticket: drop its waiter registration, drop the in-flight
    /// count and wake a quiescing maintenance pass once the queue is empty.
    fn settle(&self, completion: &Arc<Completion>, outcome: Result<()>) {
        // Every settled ticket is worker advancement, including failures:
        // a failing worker still proves it is alive.
        self.note_progress();
        let drained = {
            let mut state = self.state.lock();
            state.waiters.retain(|w| !Arc::ptr_eq(w, completion));
            state.in_flight = state.in_flight.saturating_sub(1);
            state.in_flight == 0
        };
        if drained {
            self.drained.notify_all();
        }
        completion.settle(outcome);
    }

    /// Fail every unsettled transaction and refuse new ones.
    ///
    /// Returns how many waiters were settled as *uncertain* (their ticket was
    /// already in `Appending` or `Logged`, so the record may be in the WAL).
    /// The rest — still `Queued` (cleared from the queue here) or `Taken`
    /// before the append — are settled as definite failures: they can never
    /// reach the log.
    #[cfg(test)]
    fn poison(&self, reason: &str) -> usize {
        self.poison_with(reason, &|_| {})
    }

    /// [`Self::poison`] with a callback invoked after the waiters have been
    /// classified but **before** any of them is woken, so the uncertain count
    /// is observable in the metrics by the time a waiter returns.
    fn poison_with(&self, reason: &str, on_uncertain: &dyn Fn(usize)) -> usize {
        let (waiters, drained) = {
            let mut state = self.state.lock();
            if state.poisoned {
                return 0;
            }
            state.poisoned = true;
            state.queue.clear();
            let drained = state.in_flight == 0;
            state.in_flight = 0;
            (std::mem::take(&mut state.waiters), drained)
        };
        if drained {
            self.drained.notify_all();
        }
        let failed = format!("commit queue failed before logging: {reason}");
        let uncertain = format!(
            "commit outcome uncertain (durable in WAL, resolved by replay on reopen): {reason}"
        );
        let mut uncertain_waiters = Vec::new();
        let mut definite_waiters = Vec::new();
        for waiter in waiters {
            let phase = waiter.phase();
            if phase == PHASE_APPENDING || phase == PHASE_LOGGED {
                uncertain_waiters.push(waiter);
            } else {
                definite_waiters.push(waiter);
            }
        }
        // Record the count before waking anyone: a waiter that returns from
        // `wait_queued` must already see `commit_outcome_uncertain`.
        let uncertain_count = uncertain_waiters.len();
        on_uncertain(uncertain_count);
        for waiter in uncertain_waiters {
            waiter.settle(Err(internal(&uncertain)));
        }
        for waiter in definite_waiters {
            waiter.settle(Err(internal(&failed)));
        }
        self.work.notify_all();
        uncertain_count
    }

    /// Remove a ticket that is still queued and settle it as a definite
    /// failure (never logged, never applied).
    ///
    /// The membership test and the removal happen under the queue state
    /// lock, the same lock `take_batch` holds while it flips a whole batch to
    /// `PHASE_TAKEN`: either the waiter removes the ticket here, or the
    /// worker has it and the waiter must wait for the worker's outcome.
    /// Cancelling never advances the queue's progress water mark (it is not
    /// worker liveness) and does not touch LSNs (none were assigned yet).
    fn try_cancel(&self, completion: &Arc<Completion>) -> CancelOutcome {
        let mut state = self.state.lock();
        if state.poisoned {
            return CancelOutcome::Poisoned;
        }
        let Some(position) = state
            .queue
            .iter()
            .position(|ticket| Arc::ptr_eq(&ticket.completion, completion))
        else {
            return CancelOutcome::AlreadyTaken;
        };
        let ticket = state
            .queue
            .remove(position)
            .expect("position was just found in the queue");
        ticket.completion.set_phase(PHASE_SETTLED);
        ticket.completion.cancelled.store(true, Ordering::Release);
        state.waiters.retain(|w| !Arc::ptr_eq(w, completion));
        state.in_flight = state.in_flight.saturating_sub(1);
        let drained = state.in_flight == 0;
        drop(state);
        if drained {
            self.drained.notify_all();
        }
        completion.settle(Err(internal(COMMIT_CANCELLED_MESSAGE)));
        CancelOutcome::Cancelled
    }

    /// Record one unit of worker advancement for waiting writers.
    pub(crate) fn note_progress(&self) {
        *self.progress.lock() = Instant::now();
    }

    /// Pass the queue gate: wait while a maintenance critical section holds
    /// the queue, then register as an in-coming writer.
    ///
    /// Must be taken before the store write lock, never inside it.
    pub(crate) fn begin_write(&self) -> WritePermit<'_> {
        let mut state = self.state.lock();
        while state.quiescing > 0 && !state.poisoned {
            self.work.wait(&mut state);
        }
        state.writers += 1;
        drop(state);
        WritePermit(self)
    }

    /// Close the gate and wait until the queue is empty and no writer is on
    /// its way in.
    ///
    /// A checkpoint or compaction truncates the WAL, so no transaction may be
    /// queued — or halfway through the worker — while it runs.
    pub(crate) fn quiesce(&self) -> QuiesceGuard<'_> {
        // Register first and wait second: a caller unwinding from the wait
        // still releases its registration through the guard's `Drop`, so the
        // gate cannot stay closed forever.
        let guard = QuiesceGuard::register(self);
        guard.wait_drained();
        guard
    }

    /// Stop the worker and join it. Called from `CollectionStore::drop`.
    pub(crate) fn shutdown(&self) {
        // Joining the worker from the worker thread itself would deadlock;
        // that thread is already on its way out.
        let joinable = !super::is_commit_worker();
        let worker = {
            let mut state = self.state.lock();
            state.shutdown = true;
            state.queue.clear();
            self.work.notify_all();
            state.worker.take()
        };
        if let (Some(worker), true) = (worker, joinable) {
            let _ = worker.join();
        }
    }

    /// Number of transactions queued or being applied right now.
    #[cfg(test)]
    pub(crate) fn in_flight(&self) -> usize {
        self.state.lock().in_flight
    }

    /// Whether a checkpoint / compaction critical section is holding the
    /// queue. Test-only observation hook.
    #[cfg(test)]
    pub(crate) fn quiescing(&self) -> bool {
        self.state.lock().quiescing > 0
    }

    /// Whether the worker is parked on the test hold. Test-only observation
    /// hook.
    #[cfg(test)]
    pub(crate) fn worker_parked(&self) -> bool {
        self.state.lock().parked
    }

    /// Transactions ever enqueued. Test-only observation hook.
    #[cfg(test)]
    pub(crate) fn enqueued_total(&self) -> u64 {
        self.state.lock().enqueued_total
    }
}

/// Fresh copy of a shared failure message: one error object cannot be moved
/// into several waiters.
fn internal(message: &str) -> VectorSearchError {
    VectorSearchError::Internal(message.to_string())
}

/// Clone a pre-log validation failure for one waiter. Payload limit and page
/// fit errors are `InvalidConfig`; any other variant has no cheap clone and
/// is reported as the batch-internal form.
fn clone_validation_error(error: &VectorSearchError) -> VectorSearchError {
    match error {
        VectorSearchError::InvalidConfig(message) => {
            VectorSearchError::InvalidConfig(message.clone())
        }
        other => internal(&format!("batch payload validation failed: {other}")),
    }
}

/// Worker loop: flush each backlog with one fsync, then apply it in order.
fn worker_main(queue: Arc<CommitQueue>, store: Weak<CollectionStore>) {
    // A panicking worker must not leave its waiters blocked: unwinding drops
    // this guard, which poisons the queue and fails every unsettled ticket.
    // Tickets that had already started the WAL append are settled as
    // uncertain; the store's counter records how many.
    struct WorkerGuard {
        queue: Arc<CommitQueue>,
        store: Weak<CollectionStore>,
        stopped_cleanly: bool,
    }
    impl Drop for WorkerGuard {
        fn drop(&mut self) {
            if !self.stopped_cleanly {
                self.queue
                    .poison_with("commit queue worker panicked", &|uncertain| {
                        if uncertain > 0 {
                            if let Some(store) = self.store.upgrade() {
                                store
                                    .metrics()
                                    .record_commit_outcome_uncertain(uncertain as u64);
                            }
                        }
                    });
            }
        }
    }
    let mut guard = WorkerGuard {
        queue: Arc::clone(&queue),
        store: Weak::clone(&store),
        stopped_cleanly: false,
    };
    set_commit_worker(true);
    while let Some(batch) = queue.take_batch() {
        // Take the batch before upgrading the weak reference: an idle worker
        // must not keep its store alive, or the store's Drop could never run
        // to shut the worker down.
        let Some(store) = store.upgrade() else {
            break;
        };
        #[cfg(test)]
        if queue.request_panic_for_test() {
            panic!("test-injected commit queue panic");
        }
        set_applying(true);
        queue.run_batch(&store, batch);
        set_applying(false);
    }
    guard.stopped_cleanly = true;
}

impl CommitQueue {
    /// Test-only: ask the worker to panic before flushing its next batch.
    #[cfg(test)]
    pub(crate) fn panic_before_next_flush(&self) {
        self.state.lock().panic_before_flush = true;
    }

    /// Test-only: park the worker before it takes its next batch.
    ///
    /// Lets a test fill the queue and then let the whole backlog flush as one
    /// batch, which is the only way to assert group commit deterministically.
    /// The park is interruptible, so a dropped collection still shuts its
    /// worker down.
    #[cfg(test)]
    pub(crate) fn hold_flush(&self) {
        let mut state = self.state.lock();
        state.hold = true;
        drop(state);
        // Wake an idle worker so it reaches the park instead of waiting for
        // the next transaction.
        self.work.notify_all();
    }

    /// Test-only: release a parked worker.
    #[cfg(test)]
    pub(crate) fn release_flush(&self) {
        let mut state = self.state.lock();
        state.hold = false;
        drop(state);
        self.work.notify_all();
    }

    /// Park while the test hold is set. Runs outside the queue's own critical
    /// sections so a test can still observe the queue while the worker waits.
    #[cfg(test)]
    fn hold_for_test(&self) {
        let mut state = self.state.lock();
        state.parked = true;
        while state.hold && !state.shutdown {
            self.work.wait(&mut state);
        }
        state.parked = false;
    }

    #[cfg(test)]
    fn request_panic_for_test(&self) -> bool {
        let mut state = self.state.lock();
        let requested = state.panic_before_flush;
        state.panic_before_flush = false;
        requested
    }

    /// Test-only: ask the worker to panic after its next batch is logged
    /// (phase `Logged`, before apply).
    #[cfg(test)]
    pub(crate) fn panic_after_logged_next(&self) {
        self.state.lock().panic_after_logged = true;
    }

    #[cfg(test)]
    fn take_panic_after_logged(&self) -> bool {
        let mut state = self.state.lock();
        let requested = state.panic_after_logged;
        state.panic_after_logged = false;
        requested
    }

    /// Test-only: park the worker after it took its batch, before the WAL
    /// append. The tickets are in the `Taken` phase while parked, so a test
    /// can hold a writer past its stall deadline and observe that the wait
    /// no longer times out once the worker owns the ticket.
    #[cfg(test)]
    pub(crate) fn hold_taken_flush(&self) {
        let mut state = self.state.lock();
        state.hold_taken = true;
        drop(state);
        self.work.notify_all();
    }

    /// Test-only: release a worker parked on `hold_taken`.
    #[cfg(test)]
    pub(crate) fn release_taken_flush(&self) {
        let mut state = self.state.lock();
        state.hold_taken = false;
        drop(state);
        self.work.notify_all();
    }

    /// Whether the worker is parked on `hold_taken`. Test-only observation.
    #[cfg(test)]
    pub(crate) fn worker_parked_taken(&self) -> bool {
        self.state.lock().parked_taken
    }

    #[cfg(test)]
    fn hold_taken_for_test(&self) {
        let mut state = self.state.lock();
        state.parked_taken = true;
        while state.hold_taken && !state.shutdown {
            self.work.wait(&mut state);
        }
        state.parked_taken = false;
    }

    /// Test-only: replace the per-transaction stall timeout.
    #[cfg(test)]
    pub(crate) fn set_stall_timeout_override(&self, timeout: Option<Duration>) {
        *self.stall_timeout.lock() = timeout;
    }

    #[cfg(test)]
    pub(crate) fn stall_timeout_override(&self) -> Option<Duration> {
        *self.stall_timeout.lock()
    }
}

#[cfg(test)]
#[path = "queue_tests.rs"]
mod tests;
