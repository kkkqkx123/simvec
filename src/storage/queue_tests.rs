use super::*;
use crate::storage::WalPoint;
use crate::types::{CollectionConfig, DistanceMetric, PointId, VectorPoint};

const DIM: usize = 4;

fn config() -> CollectionConfig {
    CollectionConfig::new(DIM, DistanceMetric::Cosine)
}

fn point(id: u64) -> VectorPoint {
    VectorPoint::new(
        id,
        (0..DIM)
            .map(|i| ((id as usize * 31 + i) % 100) as f32 / 100.0)
            .collect(),
    )
}

fn upsert_op(point: &VectorPoint) -> WalRecord {
    WalRecord::Upsert {
        point: WalPoint::from_point(point).unwrap(),
    }
}

fn store(dir: &std::path::Path) -> Arc<CollectionStore> {
    CollectionStore::create(dir, "col", &config()).unwrap()
}

/// Seed one transaction so the queue worker exists. The worker is created
/// lazily by the first transaction, and the hold can only park a worker
/// that already runs.
fn spawn_worker(store: &CollectionStore) {
    store.apply_ops(&[upsert_op(&point(9_999))]).unwrap();
}

#[test]
fn waiter_times_out_instead_of_hanging() {
    let completion = Arc::new(Completion::new());
    let err = completion
        .wait(Duration::from_millis(50))
        .expect_err("an unsettled ticket must time out");
    assert!(matches!(err, VectorSearchError::Internal(_)));
    // Settling afterwards still returns the real outcome.
    completion.settle(Ok(()));
    assert!(completion.wait(Duration::from_millis(50)).is_ok());
}

#[test]
fn worker_progress_extends_the_stall_deadline() {
    let queue = Arc::new(CommitQueue::new());
    let completion = Arc::new(Completion::with_progress(Arc::clone(&queue.progress)));
    // The waiter gets a distinct settled outcome after progress has kept it
    // alive past the original 200ms budget. Seeing that outcome proves the
    // deadline follows progress; a fixed deadline would have returned a
    // timeout before the settlement.
    let waiter_completion = Arc::clone(&completion);
    let waiter = std::thread::spawn(move || waiter_completion.wait(Duration::from_millis(200)));
    let bumper = {
        let queue = Arc::clone(&queue);
        let completion = Arc::clone(&completion);
        std::thread::spawn(move || {
            for _ in 0..6 {
                std::thread::sleep(Duration::from_millis(50));
                queue.note_progress();
            }
            completion.settle(Ok(()));
        })
    };
    let outcome = waiter.join().unwrap();
    bumper.join().unwrap();
    assert!(
        outcome.is_ok(),
        "progress must extend the deadline until the ticket is settled"
    );
}

#[test]
fn wait_returns_the_settled_outcome_immediately() {
    let completion = Arc::new(Completion::new());
    completion.settle(Err(VectorSearchError::Internal("boom".to_string())));
    let err = completion
        .wait(Duration::from_secs(30))
        .expect_err("settled failure is reported");
    assert!(err.to_string().contains("boom"));
}

#[test]
fn poison_fails_waiters_before_the_timeout() {
    let queue = Arc::new(CommitQueue::new());
    let completion = Arc::new(Completion::new());
    {
        let mut state = queue.state.lock();
        state.waiters.push(Arc::clone(&completion));
        state.in_flight = 1;
    }
    queue.poison("injected");
    let err = completion
        .wait(Duration::from_secs(30))
        .expect_err("poisoned queue fails its waiters");
    assert!(err.to_string().contains("injected"));
    assert!(queue.in_flight() == 0);
}

/// Two maintenance critical sections can overlap — an explicit
/// `compact_collection` call racing the maintenance worker's checkpoint
/// for the same collection. The first one finishing must not open the
/// gate on the second: writers entering there would append into a log the
/// surviving section is about to truncate.
#[test]
fn overlapping_maintenance_sections_keep_the_gate_closed() {
    let queue = Arc::new(CommitQueue::new());
    let first = queue.quiesce();
    assert!(queue.quiescing(), "the first section closed the gate");
    let second = queue.quiesce();

    drop(first);
    assert!(
        queue.quiescing(),
        "the surviving section still owns the gate"
    );

    drop(second);
    assert!(!queue.quiescing(), "the gate reopens with the last section");
    // Writers flow again once every section is gone.
    let permit = queue.begin_write();
    drop(permit);
}

/// Real threads, no parking: the guard against a regression that moves the
/// WAL append back inside the store write lock.
///
/// The parked test above proves the flush path batches a backlog, but says
/// nothing about whether writers can pile up at all — parking the worker
/// fills the queue regardless of what the write path looks like. If
/// enqueueing were serialized again, the backlog could never exceed one
/// transaction and the observed group size would collapse to 1, which is
/// what this test detects.
#[test]
fn real_writers_group_a_flush_without_being_parked() {
    let dir = tempfile::tempdir().unwrap();
    let store = store(&dir.path().join("col"));
    let before = store.metrics().snapshot();

    const WRITERS: usize = 8;
    const PER_WRITER: u64 = 15;
    let start = Arc::new(std::sync::Barrier::new(WRITERS));
    let mut handles = Vec::new();
    for writer in 0..WRITERS as u64 {
        let store = Arc::clone(&store);
        let start = Arc::clone(&start);
        handles.push(std::thread::spawn(move || {
            start.wait();
            for i in 0..PER_WRITER {
                let id = writer * 1_000 + i;
                store.apply_ops(&[upsert_op(&point(id))]).unwrap();
            }
        }));
    }
    for handle in handles {
        handle.join().unwrap();
    }

    let metrics = store.metrics().snapshot();
    let txns = metrics.wal_txns_flushed - before.wal_txns_flushed;
    let flushes = metrics.wal_flushes - before.wal_flushes;
    assert_eq!(txns, WRITERS as u64 * PER_WRITER, "every txn was logged");
    assert_eq!(store.count(), txns);
    assert!(
        flushes < txns,
        "concurrent writers must share fsyncs, saw {flushes} flushes for {txns} txns"
    );
}

/// Group commit is the point of the queue: with the backlog filled before
/// the worker wakes, the whole backlog must share one WAL fsync.
#[test]
fn concurrent_transactions_share_one_group_commit() {
    let dir = tempfile::tempdir().unwrap();
    let store = store(&dir.path().join("col"));
    spawn_worker(&store);
    let before = store.metrics().snapshot();

    // Park the worker before it can take a batch, so the writers below
    // fill the queue first.
    store.queue.hold_flush();
    while !store.queue.worker_parked() {
        std::thread::yield_now();
    }

    const TXNS: u64 = 6;
    let mut handles = Vec::new();
    for txn in 0..TXNS {
        let store = Arc::clone(&store);
        handles.push(std::thread::spawn(move || {
            store.apply_ops(&[upsert_op(&point(txn))]).unwrap();
        }));
    }
    while store.queue.enqueued_total() < TXNS + 1 {
        std::thread::yield_now();
    }

    store.queue.release_flush();
    for handle in handles {
        handle.join().unwrap();
    }

    let metrics = store.metrics().snapshot();
    assert_eq!(
        metrics.wal_flushes - before.wal_flushes,
        1,
        "one backlog must flush as one batch"
    );
    assert_eq!(metrics.wal_txns_flushed - before.wal_txns_flushed, TXNS);
    assert!(metrics.apply_wait_nanos > before.apply_wait_nanos);
    assert_eq!(store.count(), TXNS + 1);
}

/// A checkpoint that arrives while transactions are still queued must wait
/// for them, then truncate the log without losing any of them.
#[test]
fn checkpoint_with_a_non_empty_queue_keeps_every_transaction() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col");
    let store = store(&store_dir);
    spawn_worker(&store);

    store.queue.hold_flush();
    while !store.queue.worker_parked() {
        std::thread::yield_now();
    }

    const TXNS: u64 = 4;
    let mut handles = Vec::new();
    for txn in 0..TXNS {
        let store = Arc::clone(&store);
        handles.push(std::thread::spawn(move || {
            store.apply_ops(&[upsert_op(&point(txn))]).unwrap();
        }));
    }
    while store.queue.enqueued_total() < TXNS + 1 {
        std::thread::yield_now();
    }

    // The checkpoint blocks on the queue; only the release lets it run.
    let checker = {
        let store = Arc::clone(&store);
        std::thread::spawn(move || store.checkpoint().unwrap())
    };
    while !store.queue.quiescing() {
        std::thread::yield_now();
    }
    store.queue.release_flush();
    let live = checker.join().unwrap();
    for handle in handles {
        handle.join().unwrap();
    }
    assert_eq!(live, TXNS + 1, "checkpoint must keep every live point");

    // The log was truncated after every queued transaction was applied, so
    // reopening must still see all of them.
    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), TXNS + 1);
    for txn in 0..TXNS {
        assert!(
            reopened.get(&PointId::Num(txn)).unwrap().is_some(),
            "txn {txn} must survive the checkpoint"
        );
    }
}

/// Same hazard for compaction, which also rewrites every file and
/// truncates the log.
#[test]
fn compaction_with_a_non_empty_queue_keeps_every_transaction() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col");
    let store = store(&store_dir);

    for id in 0..12u64 {
        store.apply_ops(&[upsert_op(&point(id))]).unwrap();
    }
    for id in 0..6u64 {
        store
            .apply_ops(&[WalRecord::Delete {
                point_id: id.to_string(),
            }])
            .unwrap();
    }
    assert!(store.needs_compaction());

    store.queue.hold_flush();
    while !store.queue.worker_parked() {
        std::thread::yield_now();
    }

    const TXNS: u64 = 3;
    // The counter is cumulative and already includes the seed transactions.
    let enqueued_before = store.queue.enqueued_total();
    let mut handles = Vec::new();
    for txn in 0..TXNS {
        let store = Arc::clone(&store);
        handles.push(std::thread::spawn(move || {
            store.apply_ops(&[upsert_op(&point(100 + txn))]).unwrap();
        }));
    }
    while store.queue.enqueued_total() < enqueued_before + TXNS {
        std::thread::yield_now();
    }

    let compactor = {
        let store = Arc::clone(&store);
        std::thread::spawn(move || store.compact().unwrap())
    };
    while !store.queue.quiescing() {
        std::thread::yield_now();
    }
    store.queue.release_flush();
    let live = compactor.join().expect("compaction must not fail");
    for handle in handles {
        handle.join().unwrap();
    }
    assert_eq!(live, 6 + TXNS, "compaction must keep every live point");

    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 6 + TXNS);
    for id in 0..6u64 {
        assert!(reopened.get(&PointId::Num(id)).unwrap().is_none());
    }
    for id in 6..12u64 {
        assert!(reopened.get(&PointId::Num(id)).unwrap().is_some());
    }
    for txn in 0..TXNS {
        assert!(
            reopened.get(&PointId::Num(100 + txn)).unwrap().is_some(),
            "txn {txn} must survive the compaction"
        );
    }
}

/// A batch whose WAL append fails must fail every transaction in it,
/// apply none of it, and leave the collection open and writable.
#[test]
fn failed_wal_append_applies_nothing_and_keeps_the_collection_usable() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col");
    let store = store(&store_dir);
    store
        .apply_ops(&[upsert_op(&point(1)), upsert_op(&point(2))])
        .unwrap();
    assert_eq!(store.count(), 2);

    store.wal().fail_next_append_for_test();
    let err = store
        .apply_ops(&[upsert_op(&point(3))])
        .expect_err("a failed group commit must surface to the writer");
    assert!(
        err.to_string().contains("test-injected"),
        "unexpected error: {err}"
    );
    assert_eq!(store.count(), 2, "an un-durable batch must not be applied");
    assert!(store.get(&PointId::Num(3)).unwrap().is_none());

    // A failed flush is transient: the next transaction must still work,
    // and the collection must reopen with only the durable data.
    store
        .apply_ops(&[upsert_op(&point(4))])
        .expect("the queue survives a failed flush");
    assert_eq!(store.count(), 3);

    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 3);
    assert!(reopened.get(&PointId::Num(3)).unwrap().is_none());
    assert!(reopened.get(&PointId::Num(4)).unwrap().is_some());
}

/// A worker that panics must fail its waiter immediately instead of
/// leaving it blocked, must refuse later writes, and must not disturb
/// reads.
#[test]
fn panicking_worker_fails_waiters_and_refuses_later_writes() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col");
    let store = store(&store_dir);
    store.apply_ops(&[upsert_op(&point(1))]).unwrap();

    store.queue.panic_before_next_flush();
    let err = store
        .apply_ops(&[upsert_op(&point(2))])
        .expect_err("a dead applier must fail its waiters, not hang them");
    assert!(err.to_string().contains("panicked"), "unexpected: {err}");

    // Reads keep working on whatever was applied.
    assert_eq!(store.count(), 1);
    assert!(store.get(&PointId::Num(1)).unwrap().is_some());

    // The queue is poisoned: later writes fail fast instead of queueing
    // behind an applier that no longer exists.
    let err = store
        .apply_ops(&[upsert_op(&point(3))])
        .expect_err("a poisoned queue must refuse writes");
    assert!(
        err.to_string().contains("commit queue failed"),
        "unexpected: {err}"
    );

    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 1);
    assert!(reopened.get(&PointId::Num(1)).unwrap().is_some());
}

/// Stage 2: a failed batch must leave no reservation residue, so a retry of
/// the same ids, later payload edits, a checkpoint and a reopen all agree on
/// id → slot, payload bytes and filter state.
///
/// `scroll` walks slots in order, so equal scroll sequences prove equal slot
/// numbering; per-point `get` proves equal payloads.
#[test]
fn failed_batch_retry_checkpoint_reopen_is_identical() {
    use crate::types::Payload;

    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col");
    let store = store(&store_dir);
    let payload = |tag: &str| Payload::from([("tag".to_string(), serde_json::json!(tag))]);

    for id in [1u64, 2] {
        let mut point = point(id);
        point.payload = Some(payload(&format!("p{id}")));
        store.apply_ops(&[upsert_op(&point)]).unwrap();
    }

    // Fail a batch that reserves two new ids, then retry the same ids: the
    // retry must land on the slots replay will rebuild.
    store.wal().fail_next_append_for_test();
    let mut failed: Vec<VectorPoint> = Vec::new();
    for id in [3u64, 4] {
        let mut point = point(id);
        point.payload = Some(payload(&format!("p{id}")));
        failed.push(point);
    }
    let ops: Vec<WalRecord> = failed.iter().map(upsert_op).collect();
    store
        .apply_ops(&ops)
        .expect_err("the injected failure must surface");
    assert!(store.get(&PointId::Num(3)).unwrap().is_none());
    assert!(store.get(&PointId::Num(4)).unwrap().is_none());

    for point in &failed {
        store.apply_ops(&[upsert_op(point)]).unwrap();
    }
    // Payload edits resolve by external id on both the live and replay paths.
    store.set_payload(&PointId::Num(1), payload("q1")).unwrap();
    store
        .set_payload_fields(&PointId::Num(3), payload("q3"))
        .unwrap();
    store
        .delete_payload_keys(&PointId::Num(2), vec!["tag".to_string()])
        .unwrap();
    store.checkpoint().unwrap();

    let live_ids: Vec<PointId> = store
        .scroll(64, None, Some(true), Some(true))
        .unwrap()
        .0
        .into_iter()
        .map(|point| point.id)
        .collect();
    let live_points: Vec<(PointId, VectorPoint)> = live_ids
        .iter()
        .map(|id| (id.clone(), store.get(id).unwrap().unwrap()))
        .collect();

    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    let open_ids: Vec<PointId> = reopened
        .scroll(64, None, Some(true), Some(true))
        .unwrap()
        .0
        .into_iter()
        .map(|point| point.id)
        .collect();
    assert_eq!(live_ids, open_ids, "slot order must survive reopening");
    for (id, expected) in &live_points {
        let actual = reopened.get(id).unwrap().unwrap();
        assert_eq!(
            actual.vector(),
            expected.vector(),
            "vector of {id} must match after reopen"
        );
        assert_eq!(
            actual.payload, expected.payload,
            "payload of {id} must match after reopen"
        );
    }
}

// ---------------------------------------------------------------------------
// QUEUE-TIMEOUT contract: only still-queued tickets can be cancelled; a
// ticket the worker already took is awaited to its real outcome; poison
// separates definite (never logged) from uncertain (durable in WAL).
// ---------------------------------------------------------------------------

/// A ticket that times out while still queued is removed from the queue and
/// settled as a *definite* failure: it must never reach the WAL or be
/// applied later when the worker is released.
#[test]
fn queued_ticket_timeout_never_applies() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col");
    let store = store(&store_dir);
    spawn_worker(&store);
    let valid_before = store.wal().valid_range().unwrap().0;

    store.queue.hold_flush();
    while !store.queue.worker_parked() {
        std::thread::yield_now();
    }
    store
        .queue
        .set_stall_timeout_override(Some(Duration::from_millis(60)));

    let err = store
        .apply_ops(&[upsert_op(&point(42))])
        .expect_err("a queued ticket past its stall deadline must be cancelled");
    assert!(
        err.to_string().contains(COMMIT_CANCELLED_MESSAGE),
        "unexpected error: {err}"
    );
    assert_eq!(store.count(), 1, "a cancelled ticket must not be applied");
    assert!(store.get(&PointId::Num(42)).unwrap().is_none());
    assert_eq!(
        store.wal().valid_range().unwrap().0,
        valid_before,
        "a cancelled ticket must never be appended to the WAL"
    );
    assert_eq!(store.metrics().snapshot().commit_cancelled, 1);
    assert_eq!(store.metrics().snapshot().commit_outcome_uncertain, 0);
    assert_eq!(store.queue.in_flight(), 0, "cancel must drop in_flight");

    // Releasing the worker later must not resurrect the cancelled ticket.
    store.queue.release_flush();
    store
        .queue
        .set_stall_timeout_override(None);
    store
        .apply_ops(&[upsert_op(&point(43))])
        .expect("the queue keeps serving after a cancel");
    assert_eq!(store.count(), 2);
    assert!(store.get(&PointId::Num(42)).unwrap().is_none());

    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 2);
    assert!(reopened.get(&PointId::Num(42)).unwrap().is_none());
    assert!(reopened.get(&PointId::Num(43)).unwrap().is_some());
}

/// Cancelling the last queued ticket must drop `in_flight` to zero and wake
/// a quiescing maintenance pass; otherwise every checkpoint would deadlock.
#[test]
fn cancel_wakes_quiesce() {
    let dir = tempfile::tempdir().unwrap();
    let store = store(&dir.path().join("col"));
    spawn_worker(&store);

    store.queue.hold_flush();
    while !store.queue.worker_parked() {
        std::thread::yield_now();
    }
    store
        .queue
        .set_stall_timeout_override(Some(Duration::from_millis(60)));
    store
        .apply_ops(&[upsert_op(&point(7))])
        .expect_err("must be cancelled");
    store.queue.set_stall_timeout_override(None);

    let (tx, rx) = std::sync::mpsc::channel();
    let checker = {
        let store = Arc::clone(&store);
        std::thread::spawn(move || {
            let live = store.checkpoint().unwrap();
            tx.send(live).unwrap();
        })
    };
    let live = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("quiesce must observe the cancelled ticket leaving in_flight");
    assert_eq!(live, 1, "the seed point is the only live point");
    checker.join().unwrap();
    store.queue.release_flush();
}

/// Once the worker has taken the ticket, the stall deadline no longer
/// applies: the waiter must not return a timeout error while the worker is
/// slow, and must receive the real outcome when the worker finishes.
#[test]
fn taken_ticket_ignores_deadline() {
    let dir = tempfile::tempdir().unwrap();
    let store = store(&dir.path().join("col"));
    spawn_worker(&store);

    store.queue.hold_taken_flush();
    store
        .queue
        .set_stall_timeout_override(Some(Duration::from_millis(60)));

    let (tx, rx) = std::sync::mpsc::channel();
    let writer = {
        let store = Arc::clone(&store);
        std::thread::spawn(move || {
            let outcome = store.apply_ops(&[upsert_op(&point(5))]);
            tx.send(outcome.map_err(|e| e.to_string())).unwrap();
        })
    };
    while !store.queue.worker_parked_taken() {
        std::thread::yield_now();
    }
    // Hold the ticket in `Taken` well past the injected stall deadline.
    std::thread::sleep(Duration::from_millis(180));
    assert!(
        matches!(rx.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)),
        "a taken ticket must not fail with a timeout while the worker holds it"
    );

    store.queue.release_taken_flush();
    let outcome = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the worker settles the taken ticket");
    assert!(outcome.is_ok(), "taken ticket must apply: {outcome:?}");
    writer.join().unwrap();
    store.queue.set_stall_timeout_override(None);
    assert_eq!(store.count(), 2);
    assert!(store.get(&PointId::Num(5)).unwrap().is_some());
}

/// A worker panic before the WAL append leaves the ticket `Taken`: it was
/// never logged, so its waiter gets a definite failure and no uncertain
/// settlement is counted.
#[test]
fn poison_taken_panic_is_definite() {
    let dir = tempfile::tempdir().unwrap();
    let store = store(&dir.path().join("col"));
    spawn_worker(&store);

    store.queue.panic_before_next_flush();
    let err = store
        .apply_ops(&[upsert_op(&point(2))])
        .expect_err("a panicking worker fails its waiter");
    let message = err.to_string();
    assert!(
        message.contains("commit queue failed before logging") && message.contains("panicked"),
        "unexpected message: {message}"
    );
    let metrics = store.metrics().snapshot();
    assert_eq!(metrics.commit_outcome_uncertain, 0);
    assert_eq!(metrics.commit_cancelled, 0);
    assert_eq!(store.count(), 1);
}

/// A worker panic after the batch was logged leaves the ticket `Logged`:
/// the waiter gets an *uncertain* failure, counted once, and the record is
/// replayed on reopen (the transaction takes effect even though the caller
/// saw an error).
#[test]
fn poison_logged_is_uncertain_and_replays() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col");
    let store = store(&store_dir);
    spawn_worker(&store);

    store.queue.panic_after_logged_next();
    let err = store
        .apply_ops(&[upsert_op(&point(8))])
        .expect_err("a panicking worker fails its waiter");
    let message = err.to_string();
    assert!(
        message.contains("commit outcome uncertain") && message.contains("durable in WAL"),
        "unexpected message: {message}"
    );
    let metrics = store.metrics().snapshot();
    assert_eq!(metrics.commit_outcome_uncertain, 1);
    assert_eq!(metrics.commit_cancelled, 0);
    // The apply never ran in memory, yet the record is durable in the WAL.
    assert_eq!(store.count(), 1);

    drop(store);
    let reopened = CollectionStore::open(&store_dir).unwrap();
    assert_eq!(reopened.count(), 2, "the logged record must replay on reopen");
    assert!(reopened.get(&PointId::Num(8)).unwrap().is_some());
}

/// `poison` classifies waiters by phase: queued and taken tickets are
/// definite failures, appended/logged tickets are uncertain.
#[test]
fn poison_mixed_batch_classification() {
    let queue = Arc::new(CommitQueue::new());
    let queued = Arc::new(Completion::with_progress(Arc::clone(&queue.progress)));
    let taken = Arc::new(Completion::with_progress(Arc::clone(&queue.progress)));
    let logged = Arc::new(Completion::with_progress(Arc::clone(&queue.progress)));
    {
        let mut state = queue.state.lock();
        queued.set_phase(PHASE_QUEUED);
        taken.set_phase(PHASE_TAKEN);
        logged.set_phase(PHASE_LOGGED);
        state.queue.push_back(Ticket {
            ops: Vec::new(),
            completion: Arc::clone(&queued),
            enqueued_at: Instant::now(),
            inflight_fresh: 0,
            inflight_payload_bytes: 0,
        });
        state.waiters.push(Arc::clone(&queued));
        state.waiters.push(Arc::clone(&taken));
        state.waiters.push(Arc::clone(&logged));
        state.in_flight = 3;
    }
    let uncertain = queue.poison("injected");
    assert_eq!(uncertain, 1, "only the logged waiter is uncertain");
    let queued_msg = queued.wait(Duration::from_millis(10)).unwrap_err().to_string();
    let taken_msg = taken.wait(Duration::from_millis(10)).unwrap_err().to_string();
    let logged_msg = logged.wait(Duration::from_millis(10)).unwrap_err().to_string();
    assert!(queued_msg.contains("commit queue failed before logging"), "{queued_msg}");
    assert!(taken_msg.contains("commit queue failed before logging"), "{taken_msg}");
    assert!(logged_msg.contains("commit outcome uncertain"), "{logged_msg}");
    assert!(queued_msg.contains("injected") && logged_msg.contains("injected"));
    assert_eq!(queue.in_flight(), 0);
}

/// A cancelled ticket hands its id reservation back, so `max_points`
/// admission does not stay poisoned by a write that never happened.
#[test]
fn cancel_releases_reservation_for_later_ticket() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("col");
    let store = CollectionStore::create(
        &store_dir,
        "col",
        // One slot is taken by `spawn_worker`'s seed point.
        &config().with_max_points(3),
    )
    .unwrap();
    spawn_worker(&store);

    store.queue.hold_flush();
    while !store.queue.worker_parked() {
        std::thread::yield_now();
    }
    store
        .queue
        .set_stall_timeout_override(Some(Duration::from_millis(60)));
    store
        .apply_ops(&[upsert_op(&point(1))])
        .expect_err("queued ticket must be cancelled");
    store.queue.set_stall_timeout_override(None);
    {
        let inner = store.inner.read();
        assert!(
            !inner.reserved.contains_id(&PointId::Num(1)),
            "a cancelled ticket must leave no reservation"
        );
    }
    store.queue.release_flush();

    // Both remaining slots must be usable: without the release above the
    // second insert would be rejected as CapacityExceeded (live 1 + leaked
    // reservation 1 + new 1 > 3 in the old presence-set code).
    store.apply_ops(&[upsert_op(&point(2))]).unwrap();
    store.apply_ops(&[upsert_op(&point(3))]).unwrap();
    assert_eq!(store.count(), 3, "seed point plus the two applied writes");
    let err = store
        .apply_ops(&[upsert_op(&point(4))])
        .expect_err("capacity must still be enforced");
    assert!(matches!(err, VectorSearchError::CapacityExceeded { .. }));
}

/// Reservation increments are per-upsert reference counts: two tickets
/// sharing a new id each add one, and handing one back leaves the other's
/// share in place.
#[test]
fn reservation_counts_are_shared_between_tickets() {
    let dir = tempfile::tempdir().unwrap();
    let store = store(&dir.path().join("col"));
    let ops = vec![upsert_op(&point(11))];
    let id = PointId::Num(11);

    let (first, second) = {
        let mut inner = store.inner.write();
        let first = store.reserve_slots_locked(&mut inner, &ops);
        let second = store.reserve_slots_locked(&mut inner, &ops);
        assert_eq!(first, vec![id.clone()]);
        assert_eq!(second, vec![id.clone()]);
        assert_eq!(
            inner.reserved.get_value(&id),
            Some(2),
            "two tickets share two increments"
        );
        (first, second)
    };
    {
        let mut inner = store.inner.write();
        super::super::store_write::release_reserved_ids(&mut inner, &first);
        assert_eq!(
            inner.reserved.get_value(&id),
            Some(1),
            "the other ticket's share must survive"
        );
        super::super::store_write::release_reserved_ids(&mut inner, &second);
        assert_eq!(inner.reserved.get_value(&id), None);
    }
}
