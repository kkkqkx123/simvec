//! Posting persistence: segment flush, chain merge, manifest/dictionary
//! writing, loading and recovery.

use super::*;

pub(super) fn flush_segment(
    dir: &Path,
    mut state: parking_lot::MutexGuard<'_, State>,
) -> Result<()> {
    if state.pending.is_empty() {
        return Ok(());
    }

    let mut by_bucket: BTreeMap<u32, Vec<(u32, Vec<Posting>)>> = BTreeMap::new();
    for (term, postings) in std::mem::take(&mut state.pending) {
        by_bucket
            .entry(bucket_of(term))
            .or_default()
            .push((term, postings));
    }
    state.pending_bytes = 0;

    for (bucket_id, mut records) in by_bucket {
        records.sort_unstable_by_key(|(term, _)| *term);
        if let Err(error) = append_bucket(&mut state, dir, bucket_id, &records) {
            requeue(&mut state, records);
            return Err(error);
        }
    }
    Ok(())
}

/// Merge every term that accumulated more than one record into a single
/// record per term, bucket by bucket. Checkpoint-only: this rewrites whole
/// bucket files, which is affordable once per commit point but not in the
/// middle of a write burst.
///
/// The chain count between two checkpoints is therefore bounded by the number
/// of flushes in that window instead of by a hard cap, and a lookup after a
/// checkpoint reads exactly one record per term and segment.
pub(super) fn merge_chains(dir: &Path, state: &mut State) -> Result<()> {
    let mut dirty_buckets: Vec<u32> = Vec::new();
    for (bucket_id, terms) in &state.dict {
        if terms.values().any(|chains| chains.len() > 1) {
            dirty_buckets.push(*bucket_id);
        }
    }
    dirty_buckets.sort_unstable();
    for bucket_id in dirty_buckets {
        state.rewrite_bucket_excluding(dir, bucket_id, None)?;
    }
    Ok(())
}

impl State {
    /// Load the mmap'd dictionary back into the heap table. Called only at a
    /// checkpoint (merge/df/write); serving reads use `dict_map` directly.
    pub(super) fn materialize_dict(&mut self) -> Result<()> {
        if !self.index_type.uses_mmap_dict() {
            return Ok(());
        }
        if let Some(map) = self.dict_map.as_ref() {
            for (term, chain) in map.entries() {
                self.dict
                    .entry(bucket_of(term))
                    .or_default()
                    .insert(term, vec![chain]);
            }
        }
        Ok(())
    }

    fn open_bucket(&mut self, dir: &Path, bucket_id: u32) -> Result<&mut Bucket> {
        if !self.buckets.contains_key(&bucket_id) {
            let len = self.lens.get(&bucket_id).copied().unwrap_or(0);
            let bucket = Bucket::open(&bucket_path(dir, bucket_id), len)?;
            self.buckets.insert(bucket_id, bucket);
        }
        Ok(self
            .buckets
            .get_mut(&bucket_id)
            .expect("bucket opened above"))
    }

    /// Collapse one bucket into a single compressed record per term.
    ///
    /// `exclude`, when `Some((slot, terms))`, drops this slot's posting only
    /// from the listed terms (the symmetric difference of an in-place patch).
    /// This is the K-3b case: the slot stays live, so a stale posting cannot be
    /// hidden by a tombstone and must be physically removed from the record.
    /// Other terms sharing the bucket are left untouched.
    pub(super) fn rewrite_bucket_excluding(
        &mut self,
        dir: &Path,
        bucket_id: u32,
        exclude: Option<(u32, &[u32])>,
    ) -> Result<()> {
        let merged: BTreeMap<u32, Vec<Posting>> = {
            let Some(terms) = self.dict.get(&bucket_id) else {
                return Ok(());
            };
            let Some(bucket) = self.buckets.get(&bucket_id) else {
                return Ok(());
            };
            let Some(map) = bucket.map.as_ref() else {
                return Ok(());
            };
            let mut merged: BTreeMap<u32, Vec<Posting>> = BTreeMap::new();
            for (term, chains) in terms {
                let mut postings = Vec::new();
                for chain in chains {
                    let start = chain.off as usize;
                    let end = start.saturating_add(chain.len as usize);
                    if end > map.len() {
                        return Err(VectorSearchError::CorruptData(format!(
                            "posting record for term {term} out of range"
                        )));
                    }
                    decode_record(&map[start..end], &self.params, &mut |slot, weight| {
                        let drop = exclude
                            .map(|(target, terms)| slot == target && terms.contains(term))
                            .unwrap_or(false);
                        if !drop {
                            postings.push(Posting { slot, weight })
                        }
                    })?;
                }
                merged.insert(*term, postings);
            }
            merged
        };
        if merged.is_empty() {
            return Ok(());
        }

        let mut buffer = Vec::new();
        let mut placed: Vec<(u32, Chain)> = Vec::with_capacity(merged.len());
        for (term, postings) in &merged {
            let record = encode_record(*term, postings, self.encoding, &self.params)?;
            placed.push((
                *term,
                Chain {
                    off: buffer.len() as u32,
                    len: record.len() as u32,
                    count: postings.len() as u32,
                },
            ));
            buffer.extend_from_slice(&record);
        }

        // Publish through a temporary file and a rename so a crash leaves
        // either the old bucket or the new one.
        let tmp = dir.join(format!("{bucket_id:010}.rewrite"));
        {
            let mut file = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&tmp)?;
            std::io::Write::write_all(&mut file, &buffer)?;
            file.sync_all()?;
        }
        std::fs::rename(&tmp, bucket_path(dir, bucket_id))?;
        File::open(dir)?.sync_all()?;

        let bucket = self.buckets.get_mut(&bucket_id).expect("bucket present");
        bucket.file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(bucket_path(dir, bucket_id))?;
        bucket.len = buffer.len() as u64;
        bucket.remap()?;
        self.lens.insert(bucket_id, bucket.len);
        let terms = self.dict.get_mut(&bucket_id).expect("terms present");
        for (term, chain) in placed {
            terms.insert(term, vec![chain]);
        }
        Ok(())
    }
}

/// Append one bucket's records and register their chains.
pub(super) fn append_bucket(
    state: &mut State,
    dir: &Path,
    bucket_id: u32,
    records: &[(u32, Vec<Posting>)],
) -> Result<()> {
    let mut buffer = Vec::new();
    let mut placed: Vec<(u32, Chain)> = Vec::with_capacity(records.len());
    for (term, postings) in records {
        let record = encode_record(*term, postings, state.encoding, &state.params)?;
        placed.push((
            *term,
            Chain {
                off: buffer.len() as u32,
                len: record.len() as u32,
                count: postings.len() as u32,
            },
        ));
        buffer.extend_from_slice(&record);
    }

    let base = {
        let bucket = state.open_bucket(dir, bucket_id)?;
        let base = bucket.len;
        if base + buffer.len() as u64 > u32::MAX as u64 {
            return Err(VectorSearchError::Internal(format!(
                "posting bucket {bucket_id} would exceed 4 GiB"
            )));
        }
        write_all_at(&bucket.file, &buffer, base)?;
        bucket.len = base + buffer.len() as u64;
        bucket.file.sync_all()?;
        bucket.remap()?;
        base
    };
    state.lens.insert(bucket_id, base + buffer.len() as u64);

    let terms = state.dict.entry(bucket_id).or_default();
    for (term, chain) in placed {
        terms.entry(term).or_default().push(Chain {
            off: base as u32 + chain.off,
            len: chain.len,
            count: chain.count,
        });
    }
    Ok(())
}

/// Recompute per-term distinct document counts from flushed and pending
/// Build the persisted dictionary of one segment from its in-memory state.
pub(super) fn state_to_meta(state: &State) -> SegmentMeta {
    // In Mmap mode the term dictionary is published via dict.bin; the heap
    // `dict` holds only pending deltas, so the manifest's JSON term table is
    // intentionally empty and `dict_len` records the mmap entry count.
    let (terms, dict_len) = match state.index_type {
        SparseIndexType::Mmap | SparseIndexType::ImmutableRam => (Vec::new(), state.dict_len),
        SparseIndexType::MutableRam => (
            state
                .dict
                .iter()
                .map(|(bucket, terms)| {
                    (
                        *bucket,
                        terms
                            .iter()
                            .map(|(term, chains)| (*term, chains.clone()))
                            .collect::<Vec<_>>(),
                    )
                })
                .collect(),
            0,
        ),
    };
    let index_type = match state.index_type {
        SparseIndexType::MutableRam => 0,
        SparseIndexType::Mmap => 1,
        SparseIndexType::ImmutableRam => 2,
    };
    SegmentMeta {
        buckets: state
            .lens
            .iter()
            .map(|(bucket, len)| (*bucket, *len))
            .collect(),
        terms,
        doc_freq: state
            .doc_freq
            .iter()
            .map(|(term, count)| (*term, *count))
            .collect(),
        dict_len,
        index_type,
    }
}

/// Persist one segment's term dictionary as a fixed-width, term-sorted header
/// array (`dict.bin`). Written at the checkpoint commit point, after chains
/// are merged, from the authoritative heap `dict`. In Mmap mode `open` maps
/// this file and never materialises a per-term heap entry.
pub(super) fn write_dict_bin(dir: &Path, state: &State) -> Result<()> {
    let mut entries: Vec<(u32, Chain)> = Vec::new();
    for (bucket, terms) in &state.dict {
        let _ = bucket;
        for (term, chains) in terms {
            // After merge_chains each term has exactly one chain; take the
            // last if more than one (all are equivalent positions).
            if let Some(chain) = chains.last() {
                entries.push((*term, *chain));
            }
        }
    }
    entries.sort_unstable_by_key(|(term, _)| *term);
    let mut bytes = Vec::with_capacity(entries.len() * DICT_ENTRY_BYTES);
    for (term, chain) in entries {
        bytes.extend_from_slice(
            &DictEntry {
                term,
                off: chain.off,
                len: chain.len,
                count: chain.count,
            }
            .encode(),
        );
    }
    let path = dir.join("dict.bin");
    let tmp = dir.join("dict.bin.rewrite");
    {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp)?;
        std::io::Write::write_all(&mut file, &bytes)?;
        file.sync_all()?;
    }
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

pub(super) fn write_manifest(
    dir: &Path,
    lsn: u64,
    encoding: WeightEncoding,
    segment_slots: u32,
    snapshot: Vec<(u32, SegmentMeta, u8)>,
) -> Result<()> {
    // A segment with no dictionary is omitted; it will be lazily recreated on
    // the first write. Keep ordering deterministic for reproducible files.
    let mut segments = snapshot;
    segments.sort_unstable_by_key(|(seg_id, _, _)| *seg_id);
    let segments = segments
        .into_iter()
        .filter(|(_, meta, _)| !meta.buckets.is_empty() || !meta.doc_freq.is_empty())
        .map(|(seg_id, meta, _)| (seg_id, meta))
        .collect();
    let manifest = Manifest {
        version: FORMAT_VERSION,
        lsn,
        weight_encoding: encoding.tag(),
        segment_slots,
        segments,
    };
    crate::storage::snapshot::write(&dir.join(MANIFEST_FILE), &manifest)
}

/// Restore one segment's state from its persisted dictionary and directory.
pub(super) fn load_segment_state(
    dir: &Path,
    meta: SegmentMeta,
    encoding: WeightEncoding,
    params: &WeightParams,
    index_type: SparseIndexType,
) -> Result<State> {
    // A segment written by a different tier is derived data we cannot safely
    // reinterpret; fail the whole load so `open` rebuilds it from the snapshot.
    let written = match meta.index_type {
        0 => SparseIndexType::MutableRam,
        1 => SparseIndexType::Mmap,
        2 => SparseIndexType::ImmutableRam,
        _ => {
            return Err(VectorSearchError::CorruptData(
                "unknown sparse index tier in postings manifest".to_string(),
            ))
        }
    };
    if written != index_type {
        return Err(VectorSearchError::CorruptData(format!(
            "postings segment was written as {} but requested {}",
            written.as_name(),
            index_type.as_name()
        )));
    }
    let mut state = State {
        encoding,
        params: *params,
        index_type,
        ..State::default()
    };
    for (bucket_id, len) in &meta.buckets {
        if *len == 0 {
            continue;
        }
        let bucket = Bucket::open(&bucket_path(dir, *bucket_id), *len)?;
        state.buckets.insert(*bucket_id, bucket);
        state.lens.insert(*bucket_id, *len);
    }
    match index_type {
        SparseIndexType::MutableRam => {
            for (bucket_id, terms) in meta.terms {
                let len = state.lens.get(&bucket_id).copied().unwrap_or(0);
                let mut entries = HashMap::with_capacity(terms.len());
                for (term, chains) in terms {
                    for chain in &chains {
                        let end = chain.off as u64 + chain.len as u64;
                        if end > len {
                            return Err(VectorSearchError::CorruptData(format!(
                                "posting record for term {term} lies beyond its bucket"
                            )));
                        }
                    }
                    entries.insert(term, chains);
                }
                state.dict.insert(bucket_id, entries);
            }
        }
        SparseIndexType::Mmap | SparseIndexType::ImmutableRam => {
            // Cold open: map the fixed-width dictionary, keep no per-term heap
            // entry. The bucket bodies are mapped lazily by `Bucket::open` above
            // only via their length — `map_file` maps them, but the dictionary
            // itself is never expanded into a HashMap.
            state.dict_len = meta.dict_len;
            state.dict_map = if meta.dict_len == 0 {
                None
            } else {
                Some(DictMap::open(&dir.join("dict.bin"), meta.dict_len)?)
            };
        }
    }
    state.doc_freq = meta.doc_freq.into_iter().collect();
    Ok(state)
}

/// Restore every segment recorded in the top-level manifest. Any bad segment
/// fails the whole load so `open` discards all of them and rebuilds from the
/// authoritative snapshot — postings are derived data.
pub(super) fn load_segments(
    dir: &Path,
    manifest: &Manifest,
    params: &WeightParams,
    index_type: SparseIndexType,
) -> Result<BTreeMap<u32, Segment>> {
    let encoding = WeightEncoding::from_tag(manifest.weight_encoding)?;
    let mut segments = BTreeMap::new();
    for (seg_id, meta) in &manifest.segments {
        let seg_dir = dir.join(segment_dir_name(*seg_id));
        let state = load_segment_state(
            &seg_dir,
            SegmentMeta::clone(meta),
            encoding,
            params,
            index_type,
        )?;
        segments.insert(
            *seg_id,
            Segment {
                state: Mutex::new(state),
            },
        );
    }
    Ok(segments)
}

/// Put unflushed records back after a failed append.
pub(super) fn requeue(state: &mut State, records: Vec<(u32, Vec<Posting>)>) {
    for (term, postings) in records {
        state.pending_bytes += postings.len() * PENDING_POSTING_BYTES;
        state.pending.entry(term).or_default().extend(postings);
    }
}

pub(super) fn bucket_of(term: u32) -> u32 {
    term >> BUCKET_SHIFT
}

pub(super) fn bucket_path(dir: &Path, bucket_id: u32) -> PathBuf {
    dir.join(format!("{bucket_id:010}.bin"))
}

pub(super) fn map_file(file: &File, len: u64) -> Result<Option<Arc<Mmap>>> {
    if len == 0 {
        return Ok(None);
    }
    let map = unsafe { MmapOptions::new().len(len as usize).map(file)? };
    Ok(Some(Arc::new(map)))
}
