//! Posting stream cursors: lazily decoded record blocks, pending windows and
//! slot-ordered merging.

use std::sync::Arc;

use memmap2::Mmap;

use super::codec::{
    decode_indexed_block, index_record_blocks, BlockMeta, WeightEncoding, WeightParams,
};
use super::BLOCK_SIZE;
use crate::error::Result;

/// One lazily decoded checkpointed record: blocks indexed upfront, entries
/// decoded one 128-entry block at a time. The bucket mapping is held by `Arc`
/// so the cursor needs no lock while streaming.
pub(super) struct RecordStream {
    map: Arc<Mmap>,
    start: usize,
    body_len: usize,
    encoding: WeightEncoding,
    params: WeightParams,
    blocks: Vec<BlockMeta>,
    /// Suffix maximum of block maxima from each block onward (raw weights).
    block_suffix_max: Vec<f32>,
    next_block: usize,
    buf: [(u32, f32); BLOCK_SIZE],
    /// Suffix maximum within `buf` from each position onward (raw weights).
    buf_rem_max: [f32; BLOCK_SIZE],
    buf_len: usize,
    buf_pos: usize,
}

impl RecordStream {
    pub(super) fn open(
        map: Arc<Mmap>,
        start: usize,
        len: usize,
        params: WeightParams,
    ) -> Result<Self> {
        let bytes: &[u8] = &map[start..start + len];
        let body_len = bytes.len().saturating_sub(4);
        let (encoding, blocks) = index_record_blocks(bytes, &params)?;
        let mut block_suffix_max = vec![f32::NEG_INFINITY; blocks.len()];
        let mut running = f32::NEG_INFINITY;
        for (i, meta) in blocks.iter().enumerate().rev() {
            running = running.max(meta.max_weight);
            block_suffix_max[i] = running;
        }
        let mut stream = Self {
            map,
            start,
            body_len,
            encoding,
            params,
            blocks,
            block_suffix_max,
            next_block: 0,
            buf: [(0, 0.0); BLOCK_SIZE],
            buf_rem_max: [f32::NEG_INFINITY; BLOCK_SIZE],
            buf_len: 0,
            buf_pos: 0,
        };
        stream.fill_buf()?;
        Ok(stream)
    }

    fn fill_buf(&mut self) -> Result<()> {
        self.buf_len = 0;
        self.buf_pos = 0;
        if self.next_block >= self.blocks.len() {
            return Ok(());
        }
        let meta = self.blocks[self.next_block];
        let body: &[u8] = &self.map[self.start..self.start + self.body_len];
        let n = decode_indexed_block(body, &meta, self.encoding, &self.params, &mut self.buf)?;
        self.next_block += 1;
        let mut running = f32::NEG_INFINITY;
        for i in (0..n).rev() {
            running = running.max(self.buf[i].1);
            self.buf_rem_max[i] = running;
        }
        self.buf_len = n;
        Ok(())
    }

    fn head(&self) -> Option<(u32, f32)> {
        if self.buf_pos < self.buf_len {
            Some(self.buf[self.buf_pos])
        } else {
            None
        }
    }

    fn advance(&mut self) {
        if self.buf_pos < self.buf_len {
            self.buf_pos += 1;
        }
        if self.buf_pos >= self.buf_len {
            // Blocks were validated upfront and bytes are immutable, so a
            // decode failure here is impossible; exhaust defensively.
            self.fill_buf().unwrap_or_else(|_| {
                self.next_block = self.blocks.len();
            });
        }
    }

    /// Raw maximum weight over everything not yet emitted.
    fn remaining_max(&self) -> f32 {
        let mut best = f32::NEG_INFINITY;
        if self.buf_pos < self.buf_len {
            best = best.max(self.buf_rem_max[self.buf_pos]);
        }
        if self.next_block < self.block_suffix_max.len() {
            best = best.max(self.block_suffix_max[self.next_block]);
        }
        best
    }

    fn skip_to(&mut self, id: u32) {
        // Linear block walk: blocks and in-block slots are ascending, so
        // draining entries below `id` block by block always lands on the
        // first slot >= `id`, including duplicates spanning blocks.
        loop {
            if self.buf_pos >= self.buf_len {
                if self.next_block >= self.blocks.len() {
                    return;
                }
                if self.fill_buf().is_err() {
                    self.next_block = self.blocks.len();
                    return;
                }
                if self.buf_len == 0 {
                    return;
                }
            }
            while self.buf_pos < self.buf_len && self.buf[self.buf_pos].0 < id {
                self.buf_pos += 1;
            }
            if self.buf_pos < self.buf_len {
                return;
            }
            // Buffer drained without reaching `id`: decode the next block.
        }
    }

    fn remaining_len(&self) -> usize {
        let mut n = self.buf_len.saturating_sub(self.buf_pos);
        for meta in self.blocks.iter().skip(self.next_block) {
            n += meta.len;
        }
        n
    }
}

/// The pending window of one term: small and transient, so it stays a sorted
/// vector with a suffix-maximum array instead of block streaming.
pub(super) struct PendingStream {
    entries: Vec<(u32, f32)>,
    suffix_max: Vec<f32>,
    pos: usize,
}

impl PendingStream {
    pub(super) fn new(mut entries: Vec<(u32, f32)>) -> Self {
        entries.sort_unstable_by_key(|(slot, _)| *slot);
        let mut suffix_max = vec![f32::NEG_INFINITY; entries.len()];
        let mut running = f32::NEG_INFINITY;
        for (i, entry) in entries.iter().enumerate().rev() {
            running = running.max(entry.1);
            suffix_max[i] = running;
        }
        Self {
            entries,
            suffix_max,
            pos: 0,
        }
    }

    fn head(&self) -> Option<(u32, f32)> {
        self.entries.get(self.pos).copied()
    }

    fn advance(&mut self) {
        if self.pos < self.entries.len() {
            self.pos += 1;
        }
    }

    fn remaining_max(&self) -> f32 {
        self.suffix_max
            .get(self.pos)
            .copied()
            .unwrap_or(f32::NEG_INFINITY)
    }

    fn skip_to(&mut self, id: u32) {
        while self.pos < self.entries.len() && self.entries[self.pos].0 < id {
            self.pos += 1;
        }
    }
}

/// One ascending source inside a term cursor. The record variant is boxed:
/// file-backed streams dwarf the in-memory pending list, and every dispatch
/// goes through method calls that auto-deref.
pub(super) enum TermStream {
    Pending(PendingStream),
    Record(Box<RecordStream>),
}

impl TermStream {
    pub(super) fn pending(entries: Vec<(u32, f32)>) -> Self {
        Self::Pending(PendingStream::new(entries))
    }

    fn head(&self) -> Option<(u32, f32)> {
        match self {
            Self::Pending(stream) => stream.head(),
            Self::Record(stream) => stream.head(),
        }
    }

    fn advance(&mut self) {
        match self {
            Self::Pending(stream) => stream.advance(),
            Self::Record(stream) => stream.advance(),
        }
    }

    fn remaining_max(&self) -> f32 {
        match self {
            Self::Pending(stream) => stream.remaining_max(),
            Self::Record(stream) => stream.remaining_max(),
        }
    }

    fn skip_to(&mut self, id: u32) {
        match self {
            Self::Pending(stream) => stream.skip_to(id),
            Self::Record(stream) => stream.skip_to(id),
        }
    }

    fn remaining_len(&self) -> usize {
        match self {
            Self::Pending(stream) => stream.entries.len().saturating_sub(stream.pos),
            Self::Record(stream) => stream.remaining_len(),
        }
    }

    fn exhausted(&self) -> bool {
        self.head().is_none()
    }
}

/// A streaming posting list with a cursor for top-k traversal.
///
/// Entries are yielded in ascending slot order across the pending window and
/// every checkpointed record; duplicates (same slot in several sources) are
/// emitted once per occurrence, exactly as the old materialized scan did.
pub struct PostingCursor {
    pub(super) streams: Vec<TermStream>,
}

impl PostingCursor {
    /// Skip to the first posting with slot >= `id`.
    #[allow(dead_code)]
    pub fn skip_to(&mut self, id: u32) {
        for stream in &mut self.streams {
            stream.skip_to(id);
        }
    }

    /// Next `(slot, weight)` in ascending slot order.
    pub fn next(&mut self) -> Option<(u32, f32)> {
        let mut best: Option<usize> = None;
        for (i, stream) in self.streams.iter().enumerate() {
            match (stream.head(), best) {
                (Some(_), None) => best = Some(i),
                (Some((slot, _)), Some(b))
                    if slot < self.streams[b].head().map_or(u32::MAX, |(s, _)| s) =>
                {
                    best = Some(i);
                }
                _ => {}
            }
        }
        let i = best?;
        let item = self.streams[i].head();
        self.streams[i].advance();
        item
    }

    /// Reliable upper bound on the weight of any remaining posting. Stored
    /// weights are exact after decode (F16 is rounded once at write time), so
    /// this bound is safe for pruning. Matches the old suffix-maximum bound:
    /// the global floor stays 0.0, so an all-negative remainder still
    /// reports 0.0 exactly as before.
    pub fn max_next_weight(&self) -> f32 {
        let mut best = f32::NEG_INFINITY;
        for stream in &self.streams {
            best = best.max(stream.remaining_max());
        }
        if best == f32::NEG_INFINITY {
            0.0
        } else {
            best.max(0.0)
        }
    }

    /// Remaining posting count.
    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.streams
            .iter()
            .map(|stream| stream.remaining_len())
            .sum()
    }

    /// Whether no postings remain.
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.streams.iter().all(|stream| stream.exhausted())
    }
}
