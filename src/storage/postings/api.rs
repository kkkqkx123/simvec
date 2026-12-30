//! Public posting-store operations: open, index/update, cursor/visit, flush
//! and introspection.

use super::*;

impl Postings {
    /// Open with the historical F32 weight encoding. Convenience for callers
    /// that do not declare a sparse datatype (tests, dense-only tooling).
    #[allow(dead_code)]
    pub fn open(dir: &Path, snapshot_lsn: Option<u64>) -> Result<Self> {
        Self::open_with_datatype(dir, snapshot_lsn, VectorDataType::F32)
    }

    /// Open the postings of one space with the space's declared datatype and
    /// default (identity) affine parameters.
    ///
    /// `snapshot_lsn` is the lsn of the snapshot the caller restored. Only a
    /// manifest carrying exactly that lsn describes postings the caller did
    /// not already rebuild, so anything else is discarded.
    pub fn open_with_datatype(
        dir: &Path,
        snapshot_lsn: Option<u64>,
        datatype: VectorDataType,
    ) -> Result<Self> {
        Self::open_with_params(dir, snapshot_lsn, datatype, WeightParams::default())
    }

    /// Open with the space's declared datatype and its affine `Uint8` params.
    pub fn open_with_params(
        dir: &Path,
        snapshot_lsn: Option<u64>,
        datatype: VectorDataType,
        params: WeightParams,
    ) -> Result<Self> {
        Self::open_with_index_type(
            dir,
            snapshot_lsn,
            datatype,
            params,
            SparseIndexType::MutableRam,
        )
    }

    /// Full constructor: datatype, affine params and term-dictionary tier.
    pub fn open_with_index_type(
        dir: &Path,
        snapshot_lsn: Option<u64>,
        datatype: VectorDataType,
        params: WeightParams,
        index_type: SparseIndexType,
    ) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let manifest = crate::storage::snapshot::read::<Manifest>(&dir.join(MANIFEST_FILE))?;
        let encoding = WeightEncoding::from_datatype(datatype);
        // Only a manifest that is current, version-matched and whose segments
        // all load describes postings the caller has not already rebuilt.
        let loaded = match manifest {
            Some(manifest)
                if manifest.version == FORMAT_VERSION && Some(manifest.lsn) == snapshot_lsn =>
            {
                match load_segments(dir, &manifest, &params, index_type) {
                    Ok(segments) => Some((segments, manifest)),
                    Err(error) => {
                        tracing::warn!(
                            error = %error,
                            dir = %dir.display(),
                            "discarding an unreadable postings index; it will be rebuilt"
                        );
                        None
                    }
                }
            }
            _ => None,
        };
        let (segments, restored_encoding, segment_slots) = match loaded {
            Some((segments, manifest)) => (
                segments,
                WeightEncoding::from_tag(manifest.weight_encoding).unwrap_or(encoding),
                if manifest.segment_slots == 0 {
                    SEGMENT_SLOTS
                } else {
                    manifest.segment_slots
                },
            ),
            None => (BTreeMap::new(), encoding, SEGMENT_SLOTS),
        };
        let restored = !segments.is_empty();
        let postings = Self {
            dir: dir.to_path_buf(),
            segment_slots,
            segments: Mutex::new(segments),
            encoding: restored_encoding,
            params,
            index_type,
            restored,
        };
        postings.prune_unlisted()?;
        Ok(postings)
    }

    /// Segment id owning `slot`.
    #[inline]
    fn segment_of(&self, slot: u32) -> u32 {
        slot / self.segment_slots
    }

    /// Filesystem directory of one segment.
    fn seg_dir(&self, seg_id: u32) -> PathBuf {
        self.dir.join(segment_dir_name(seg_id))
    }

    /// Ensure a segment exists, creating its directory lazily on first write.
    /// Returns nothing; callers re-lock the map to borrow the segment.
    fn ensure_segment(&self, seg_id: u32) -> Result<()> {
        let mut segments = self.segments.lock();
        if let std::collections::btree_map::Entry::Vacant(slot) = segments.entry(seg_id) {
            std::fs::create_dir_all(self.seg_dir(seg_id))?;
            slot.insert(Segment {
                state: Mutex::new(State {
                    encoding: self.encoding,
                    params: self.params,
                    index_type: self.index_type,
                    ..State::default()
                }),
            });
        }
        Ok(())
    }

    /// Whether the dictionary came from disk (rather than starting empty).
    pub fn was_restored(&self) -> bool {
        self.restored
    }

    /// Drop orphan files: legacy flat bucket files at the root (the old
    /// per-collection layout) and bucket files inside a segment directory
    /// that its loaded dictionary does not mention.
    fn prune_unlisted(&self) -> Result<()> {
        let known: std::collections::BTreeSet<u32> = self.segments.lock().keys().copied().collect();
        // The top level now holds only the manifest and `seg-*` directories.
        // Remove legacy flat buckets and any segment directory not in the
        // loaded manifest (a discard rebuilds everything from the snapshot).
        for entry in std::fs::read_dir(&self.dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if name == MANIFEST_FILE {
                continue;
            }
            if let Some(stem) = name.strip_prefix("seg-") {
                if let Ok(seg_id) = stem.parse::<u32>() {
                    if !known.contains(&seg_id) {
                        let _ = std::fs::remove_dir_all(entry.path());
                    }
                }
                continue;
            }
            if name.ends_with(".bin") || name.ends_with(".rewrite") {
                let _ = std::fs::remove_file(entry.path());
            }
        }
        // Within each known segment, drop buckets not present in its dictionary.
        for seg_id in &known {
            let listed: Vec<u64> = {
                let segments = self.segments.lock();
                let state = segments.get(seg_id).expect("id from map").state.lock();
                state.lens.keys().map(|bucket| *bucket as u64).collect()
            };
            let dir = self.seg_dir(*seg_id);
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries {
                let entry = entry?;
                let name = entry.file_name();
                let Some(name) = name.to_str() else { continue };
                let Some(stem) = name.strip_suffix(".bin") else {
                    continue;
                };
                let Ok(bucket) = stem.parse::<u64>() else {
                    continue;
                };
                if !listed.contains(&bucket) {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
        Ok(())
    }

    /// Stage one point's postings. Flushes early once the pending window
    /// reaches [`SOFT_FLUSH_BYTES`].
    pub fn index(&self, slot: u32, indices: &[u32], values: &[f32]) -> Result<()> {
        if indices.is_empty() {
            return Ok(());
        }
        let seg_id = self.segment_of(slot);
        self.ensure_segment(seg_id)?;
        let flush = {
            let segments = self.segments.lock();
            let mut state = segments
                .get(&seg_id)
                .expect("segment ensured above")
                .state
                .lock();
            for (index, value) in indices.iter().zip(values.iter()) {
                state.pending.entry(*index).or_default().push(Posting {
                    slot,
                    weight: *value,
                });
            }
            state.pending_bytes += indices.len() * PENDING_POSTING_BYTES;
            state.pending_bytes >= SOFT_FLUSH_BYTES
        };
        if flush {
            self.flush(None)?;
        }
        Ok(())
    }

    /// Differentially replace one slot's postings (K-3a + K-3b).
    ///
    /// `old_indices` are the terms the slot previously carried; `indices` /
    /// `values` are its new terms. Only the symmetric difference is touched:
    /// this slot's posting is removed from every old term and appended to every
    /// new term — O(old nnz + new nnz), never a full re-inversion of the point.
    ///
    /// Two storage tiers are handled:
    /// - **pending**: drop this slot's posting under old terms, clear stale
    ///   pending postings under new terms (replay idempotence), then append the
    ///   authoritative values.
    /// - **flushed records**: append-only, so a stale posting cannot be hidden
    ///   by a slot tombstone when the slot stays live (K-3b). The affected
    ///   buckets are rewritten without this slot at the commit boundary. This
    ///   is why K-3a alone only saves a constant factor under the old "new slot"
    ///   scheme; combined with K-3b it removes the need to re-invert untouched
    ///   spaces entirely.
    ///
    /// Passing `old_indices = &[]` is a safe upsert: it still clears any stale
    /// pending postings for `slot` under each new term before appending.
    pub fn update_slot(
        &self,
        slot: u32,
        old_indices: &[u32],
        indices: &[u32],
        values: &[f32],
    ) -> Result<()> {
        let seg_id = self.segment_of(slot);
        self.ensure_segment(seg_id)?;
        let dir = self.seg_dir(seg_id);
        let flush = {
            let segments = self.segments.lock();
            let mut state = segments
                .get(&seg_id)
                .expect("segment ensured above")
                .state
                .lock();

            // Mmap mode keeps checkpointed terms out of the heap; materialise
            // them so the rewrite/df pass sees the full dictionary.
            state.materialize_dict()?;

            // Physically drop this slot from flushed records of old terms. Only
            // buckets the slot actually appears in are rewritten; untouched
            // spaces/terms are not read at all.
            let mut dirty: Vec<u32> = old_indices
                .iter()
                .filter(|term| {
                    state
                        .dict
                        .get(&bucket_of(**term))
                        .and_then(|terms| terms.get(*term))
                        .is_some()
                })
                .map(|term| bucket_of(*term))
                .collect();
            dirty.sort_unstable();
            dirty.dedup();
            for bucket in dirty {
                state.rewrite_bucket_excluding(&dir, bucket, Some((slot, old_indices)))?;
            }

            let mut removed: usize = 0;
            let mut added: usize = 0;

            // Drop this slot's pending postings under removed terms.
            for term in old_indices {
                if let Some(list) = state.pending.get_mut(term) {
                    let before = list.len();
                    list.retain(|p| p.slot != slot);
                    removed += before - list.len();
                }
                if state.pending.get(term).is_some_and(Vec::is_empty) {
                    state.pending.remove(term);
                }
            }

            // For every new term, clear any stale pending posting for this
            // slot (replay safety) before appending the authoritative value.
            for (index, value) in indices.iter().zip(values.iter()) {
                let list = state.pending.entry(*index).or_default();
                let before = list.len();
                list.retain(|p| p.slot != slot);
                removed += before - list.len();
                list.push(Posting {
                    slot,
                    weight: *value,
                });
                added += 1;
            }
            // Recompute the flushed document-frequency baseline so a removed
            // term loses this slot's count immediately. Pending postings are
            // added separately by `document_frequency()`, so exclude them here.
            refresh_doc_freq_flushed(&mut state)?;
            state.pending_bytes = state
                .pending_bytes
                .saturating_add(added * PENDING_POSTING_BYTES)
                .saturating_sub(removed * PENDING_POSTING_BYTES);
            // Re-publish the mmap dictionary after the rewrite (offsets changed)
            // and drop the materialised heap table so serving stays cold.
            if state.index_type.uses_mmap_dict() {
                write_dict_bin(&dir, &state)?;
                state.dict_len = state.dict.values().map(|terms| terms.len()).sum::<usize>() as u32;
                state.dict_map = if state.dict_len == 0 {
                    None
                } else {
                    Some(DictMap::open(&dir.join("dict.bin"), state.dict_len)?)
                };
                state.dict.clear();
            }
            state.pending_bytes >= SOFT_FLUSH_BYTES
        };
        if flush {
            self.flush(None)?;
        }
        Ok(())
    }

    /// Distinct documents known for `term` across all segments: checkpointed
    /// frequencies plus the pending window. Slots are globally unique and
    /// partitioned by segment, so summing segment counts is exact.
    pub fn document_frequency(&self, term: u32) -> usize {
        let segments = self.segments.lock();
        segments
            .values()
            .map(|segment| {
                let state = segment.state.lock();
                let pending = state.pending.get(&term).map_or(0, Vec::len);
                state.doc_freq.get(&term).copied().unwrap_or(0) as usize + pending
            })
            .sum()
    }

    /// Largest document frequency among the query terms.
    #[allow(dead_code)]
    pub fn max_document_frequency(&self, terms: &[u32]) -> usize {
        terms
            .iter()
            .map(|term| self.document_frequency(*term))
            .max()
            .unwrap_or(0)
    }

    /// Stream one term's postings with a reliable upper bound on the next
    /// weight. Used by the top-k pruning path.
    ///
    /// Unlike `visit`, this never materializes the whole posting list: each
    /// checkpointed record is CRC-checked and block-indexed upfront (one small
    /// metadata per 128-entry block) and entries are decoded one block at a
    /// time, merged across records, segments and the pending window in slot
    /// order. Retained allocation is bounded by the block size times the
    /// number of sources instead of scaling with document frequency; the
    /// emitted sequence, skip behavior and remaining-weight bound match the
    /// old materialized cursor exactly.
    pub fn cursor(&self, term: u32) -> PostingCursor {
        struct Source {
            map: Arc<Mmap>,
            start: usize,
            len: usize,
            params: WeightParams,
        }
        // Gather exactly the sources `visit` reads: per-segment pending plus
        // the heap and mapped chains of the already-open bucket. Locks are
        // released before any decode so a hot term never blocks writers.
        let mut pending: Vec<(u32, f32)> = Vec::new();
        let mut sources: Vec<Source> = Vec::new();
        {
            let segments = self.segments.lock();
            for segment in segments.values() {
                let state = segment.state.lock();
                if let Some(list) = state.pending.get(&term) {
                    pending.extend(list.iter().map(|p| (p.slot, p.weight)));
                }
                // Checkpointed chains: heap `dict` in MutableRam mode, mmap
                // binary search in Mmap mode (cold open, no per-term heap
                // entry). In Mmap mode a soft flush appends new chains to
                // the heap `dict` while the older chain still lives in
                // `dict_map`; both must be read. Same gathering as `visit`.
                let mut chains: Vec<Chain> = Vec::new();
                if let Some(heap) = state
                    .dict
                    .get(&bucket_of(term))
                    .and_then(|terms| terms.get(&term))
                {
                    chains.extend_from_slice(heap);
                }
                if state.index_type.uses_mmap_dict() {
                    if let Some(chain) = state.dict_map.as_ref().and_then(|m| m.find(term)) {
                        chains.push(chain);
                    }
                }
                if chains.is_empty() {
                    continue;
                }
                let Some(bucket) = state.buckets.get(&bucket_of(term)) else {
                    continue;
                };
                let Some(map) = bucket.map.as_ref() else {
                    continue;
                };
                for chain in &chains {
                    let start = chain.off as usize;
                    let end = start.saturating_add(chain.len as usize);
                    if end > map.len() {
                        tracing::warn!(term, "posting record out of range; skipping");
                        continue;
                    }
                    sources.push(Source {
                        map: Arc::clone(map),
                        start,
                        len: chain.len as usize,
                        params: state.params,
                    });
                }
            }
        }
        let mut streams: Vec<TermStream> = Vec::new();
        if !pending.is_empty() {
            streams.push(TermStream::pending(pending));
        }
        for source in sources {
            match RecordStream::open(source.map, source.start, source.len, source.params) {
                Ok(stream) => streams.push(TermStream::Record(Box::new(stream))),
                Err(error) => {
                    tracing::warn!(term, error = %error, "posting record failed decode; skipping")
                }
            }
        }
        PostingCursor { streams }
    }

    /// Visit every posting of `term`, both flushed and pending. Pending values
    /// are yielded first; flushed blocks are yielded in their stored (slot
    /// ascending) order.
    pub fn visit(&self, term: u32, mut f: impl FnMut(u32, f32)) {
        let segments = self.segments.lock();
        for segment in segments.values() {
            let state = segment.state.lock();
            if let Some(pending) = state.pending.get(&term) {
                for posting in pending {
                    f(posting.slot, posting.weight);
                }
            }
            // Checkpointed chains: heap `dict` in MutableRam mode, mmap binary
            // search in Mmap mode (cold open, no per-term heap entry). In Mmap
            // mode a soft flush appends new chains to the heap `dict` while the
            // older chain still lives in `dict_map`; both must be read.
            let mut chains: Vec<Chain> = Vec::new();
            if let Some(heap) = state
                .dict
                .get(&bucket_of(term))
                .and_then(|terms| terms.get(&term))
            {
                chains.extend_from_slice(heap);
            }
            if state.index_type.uses_mmap_dict() {
                if let Some(chain) = state.dict_map.as_ref().and_then(|m| m.find(term)) {
                    chains.push(chain);
                }
            }
            if chains.is_empty() {
                continue;
            }
            let Some(bucket) = state.buckets.get(&bucket_of(term)) else {
                continue;
            };
            let Some(map) = bucket.map.as_ref() else {
                continue;
            };
            for chain in &chains {
                let start = chain.off as usize;
                let end = start.saturating_add(chain.len as usize);
                if end > map.len() {
                    tracing::warn!(term, "posting record out of range; skipping");
                    continue;
                }
                if let Err(error) = decode_record(&map[start..end], &state.params, &mut f) {
                    tracing::warn!(term, error = %error, "posting record failed decode; skipping");
                }
            }
        }
    }

    /// Append the pending window to the bucket files. `lsn` is `Some` only at
    /// a checkpoint: it is what makes the appended postings durable.
    ///
    /// Every slot is treated as live for document-frequency accounting; use
    /// [`Postings::flush_checkpoint`] from a store that knows its tombstones.
    pub fn flush(&self, lsn: Option<u64>) -> Result<()> {
        self.flush_inner(lsn, None)
    }

    /// Checkpoint flush with the caller's liveness predicate.
    ///
    /// Two things differ from a plain `flush(Some(lsn))`:
    ///
    /// - **df excludes tombstones.** Posting records keep deleted slots (a
    ///   record cannot be edited in place), so summing record counts
    ///   over-reports document frequency and skews both IDF and the
    ///   postings-vs-scan planner. At a checkpoint the store holds the live
    ///   slot table anyway, so df is recomputed over live slots only.
    /// - **chains are merged here, not in the write path.** A term that was
    ///   flushed many times accumulates one record per flush; merging them
    ///   rewrites the whole bucket, so it belongs to the commit point instead
    ///   of a soft flush that a writer is waiting on.
    pub fn flush_checkpoint(&self, lsn: u64, is_live: impl Fn(u32) -> bool) -> Result<()> {
        self.flush_inner(Some(lsn), Some(&is_live))
    }

    fn flush_inner(&self, lsn: Option<u64>, is_live: Option<&dyn Fn(u32) -> bool>) -> Result<()> {
        let seg_ids: Vec<u32> = self.segments.lock().keys().copied().collect();
        for seg_id in &seg_ids {
            let dir = self.seg_dir(*seg_id);
            let segments = self.segments.lock();
            let state = segments.get(seg_id).expect("id from map").state.lock();
            flush_segment(&dir, state)?;
        }
        let Some(lsn) = lsn else {
            return Ok(());
        };
        // A checkpoint merges multi-chain terms, recomputes df per segment and
        // publishes a single manifest aggregating all segments. Compaction
        // renumbers slots, so this recomputation also reclaims dead df.
        let mut snapshot: Vec<(u32, SegmentMeta, u8)> = Vec::new();
        for seg_id in &seg_ids {
            let dir = self.seg_dir(*seg_id);
            let segments = self.segments.lock();
            let segment = segments.get(seg_id).expect("id from map");
            let mut state = segment.state.lock();
            // Mmap mode keeps checkpointed terms out of the heap; materialise
            // them for the checkpoint's merge/df pass, publish a fresh dict.bin,
            // then drop the heap table again so serving stays cold.
            state.materialize_dict()?;
            merge_chains(&dir, &mut state)?;
            match is_live {
                Some(is_live) => refresh_doc_freq_live(&mut state, is_live)?,
                None => refresh_doc_freq(&mut state)?,
            }
            if state.index_type.uses_mmap_dict() {
                write_dict_bin(&dir, &state)?;
                state.dict_len = state.dict.values().map(|terms| terms.len()).sum::<usize>() as u32;
                // Reload the mapping so it reflects the just-written file.
                state.dict_map = if state.dict_len == 0 {
                    None
                } else {
                    Some(DictMap::open(&dir.join("dict.bin"), state.dict_len)?)
                };
                // Drop the materialised heap dictionary; pending is drained.
                state.dict.clear();
            }
            snapshot.push((*seg_id, state_to_meta(&state), state.encoding.tag()));
        }
        write_manifest(&self.dir, lsn, self.encoding, self.segment_slots, snapshot)
    }

    /// Bytes the postings occupy on disk plus the pending window.
    pub fn disk_bytes(&self) -> u64 {
        let segments = self.segments.lock();
        segments
            .values()
            .map(|segment| {
                let state = segment.state.lock();
                state.lens.values().sum::<u64>() + state.pending_bytes as u64
            })
            .sum()
    }

    /// Extra heap-resident dictionary and frequency-map bytes not counted in
    /// the on-disk bucket footprint. `Mmap` mode keeps the checkpointed term
    /// chains on disk but still holds the document-frequency map in memory.
    pub fn heap_bytes(&self) -> u64 {
        let segments = self.segments.lock();
        segments
            .values()
            .map(|segment| {
                let state = segment.state.lock();
                let dict_terms: u64 = state.dict.values().map(|terms| terms.len() as u64).sum();
                let doc_terms = state.doc_freq.len() as u64;
                let pending_terms = state.pending.len() as u64;
                dict_terms
                    .saturating_mul(48)
                    .saturating_add(doc_terms.saturating_mul(16))
                    .saturating_add(pending_terms.saturating_mul(24))
            })
            .sum()
    }

    /// Resident estimate: on-disk footprint plus heap dictionaries.
    pub fn memory_bytes(&self) -> u64 {
        self.disk_bytes().saturating_add(self.heap_bytes())
    }

    /// Number of distinct terms the dictionary knows (summed across segments).
    #[cfg(test)]
    pub fn term_count(&self) -> usize {
        let segments = self.segments.lock();
        segments
            .values()
            .map(|segment| {
                let state = segment.state.lock();
                let heap: usize = state.dict.values().map(|terms| terms.len()).sum();
                heap + state.dict_len as usize
            })
            .sum()
    }

    /// Bytes of term-dictionary header arrays currently memory-mapped (K-1).
    /// Zero in `MutableRam` mode; positive after a cold `Mmap` open.
    #[cfg(test)]
    pub fn mapped_bytes(&self) -> u64 {
        let segments = self.segments.lock();
        segments
            .values()
            .map(|segment| {
                segment
                    .state
                    .lock()
                    .dict_map
                    .as_ref()
                    .map_or(0, |m| m.mapped_bytes())
            })
            .sum()
    }
}
