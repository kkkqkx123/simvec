//! WAL truncation: whole-log wipe and checkpoint watermark truncation.

use std::sync::atomic::Ordering as AtomicOrdering;

use crate::error::{Result, VectorSearchError};
use crate::storage::fault;

use super::ack::write_ack;
use super::segment::{remove_segment, sync_dir};
use super::Wal;

impl Wal {
    /// Remove the whole log: every segment is unlinked and the next append
    /// starts a fresh one.
    ///
    /// Test teardown only. Production paths — checkpoint and compaction —
    /// truncate through a water mark ([`Wal::truncate_through`]) so a live
    /// snapshot pin keeps the segments it still needs; blob shards are
    /// reclaimed there together with their segments.
    pub fn truncate(&self) -> Result<()> {
        let mut state = self.state.lock();
        // Every segment is being dropped because the data files already
        // contain the whole log. Publish that fact before unlinking so a
        // crash cannot leave a reused segment replayable.
        let covered = if state.active_last_lsn == u64::MAX {
            state
                .segments
                .last()
                .map_or(0, |name| name.saturating_sub(1))
        } else {
            state.active_last_lsn
        };
        let new_ack = self.acked_lsn().max(covered);
        let generation = self.generation.load(AtomicOrdering::Acquire);
        write_ack(&self.dir, generation, new_ack)?;
        self.ack_generation
            .store(generation, AtomicOrdering::Release);
        for name in state.segments.drain(..) {
            remove_segment(&self.dir, name)?;
        }
        // A full wipe discards every outstanding reference, so reset the
        // append-only blob file too. Partial truncation (checkpoint) leaves it
        // intact — those blobs still back surviving log records.
        self.blobs.reset()?;
        state.sealed_valid.clear();
        sync_dir(&self.dir)?;
        state.active = None;
        state.active_last_lsn = 0;
        state.active_valid_len = None;
        drop(state);
        self.acked_lsn.store(new_ack, AtomicOrdering::Release);
        self.appended_bytes.store(0, AtomicOrdering::Relaxed);
        Ok(())
    }

    /// Drop every segment that is entirely at or below `watermark`.
    ///
    /// A segment is covered when the next segment starts at or below
    /// `watermark + 1` — segment names are first-lsn bounds, so everything in
    /// the earlier segment is `< next name` — and the tail segment is covered
    /// when its highest appended lsn is at or below the water mark. Whole
    /// segments only: a segment straddling the water mark is kept as is,
    /// because prefix-truncating it would rewrite the file this scheme exists
    /// to avoid rewriting.
    ///
    /// This is the checkpoint's truncate: the caller has just made everything
    /// up to `watermark` durable in the data files, so the covered records
    /// exist only to be re-read.
    pub fn truncate_through(&self, watermark: u64) -> Result<()> {
        // Nothing has been removed yet: a crash here must leave a log that
        // still carries every record the data files do not.
        crate::storage::fault::fault_point("wal_before_truncate");
        let mut state = self.state.lock();
        // The caller has just made everything up to `watermark` durable in
        // the data files. Publish that watermark before unlinking anything:
        // if a covered segment survives a crash, replay skips it instead of
        // overwriting newer state with old operations.
        let new_ack = self.acked_lsn().max(watermark);
        let generation = self.generation.load(AtomicOrdering::Acquire);
        write_ack(&self.dir, generation, new_ack)?;
        self.ack_generation
            .store(generation, AtomicOrdering::Release);
        self.acked_lsn.store(new_ack, AtomicOrdering::Release);
        // The ACK is durable, so any covered log segment may now disappear.
        // A crash here leaves the old shards behind: they are unreferenced
        // garbage, never replayed again.
        fault::fault_point("wal_after_ack_before_blob_gc");
        let segments = state.segments.clone();
        let sealed = state.sealed_valid.clone();
        let tail_open = state.active.is_some();
        let mut kept: Vec<u64> = Vec::with_capacity(segments.len());
        let mut kept_valid: Vec<u64> = Vec::with_capacity(sealed.len());
        let mut removed_bytes = 0u64;
        let mut removed_tail = false;
        let mut removal_error: Option<VectorSearchError> = None;
        for (index, name) in segments.iter().enumerate() {
            // Valid bytes of segment `index`: the sealed table covers closed
            // segments, the live counter covers the open tail (which the table
            // never describes).
            let valid = if index + 1 == segments.len() {
                state
                    .active_valid_len
                    .or_else(|| sealed.get(index).copied())
                    .unwrap_or(0)
            } else {
                sealed.get(index).copied().unwrap_or(0)
            };
            let covered = match segments.get(index + 1) {
                Some(next) => next.saturating_sub(1) <= watermark,
                None => state.active.is_none() || state.active_last_lsn <= watermark,
            };
            if covered {
                match remove_segment(&self.dir, *name) {
                    Ok(()) => {
                        removed_bytes += valid;
                        removed_tail |= index + 1 == segments.len();
                        // The shard is named after the segment it serves, so
                        // their lifetimes are identical.
                        self.blobs.remove_shard(*name)?;
                    }
                    // The registry must stay a subset of what is on disk, so a
                    // segment that would not unlink stays listed and keeps
                    // serving: dropping it here would leave `active` pointing
                    // at an unlisted segment (the next append panics on
                    // `expect("active segment is listed")`) and could seal a
                    // slack-carrying file into a middle segment.
                    Err(error) => {
                        kept.push(*name);
                        kept_valid.push(valid);
                        removal_error.get_or_insert(error);
                    }
                }
            } else {
                kept.push(*name);
                kept_valid.push(valid);
            }
        }
        if removed_tail {
            // The tail segment is gone: retire the handle so the next append
            // creates a new one.
            state.active = None;
            state.active_last_lsn = 0;
            state.active_valid_len = None;
        }
        // `sealed_valid` is parallel to `segments[..len-1]`: the open tail
        // keeps its length in `active_valid_len` instead.
        if tail_open && !removed_tail {
            kept_valid.pop();
        }
        state.segments = kept;
        state.sealed_valid = kept_valid;
        sync_dir(&self.dir)?;
        drop(state);
        if removed_bytes > 0 {
            self.appended_bytes.fetch_sub(
                removed_bytes.min(self.appended_bytes()),
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        match removal_error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}
