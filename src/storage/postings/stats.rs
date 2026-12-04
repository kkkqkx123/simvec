//! Document-frequency recomputation over flushed records and the pending
//! window.

use std::collections::{HashMap, HashSet};

use super::codec::decode_record;
use super::State;
use crate::error::{Result, VectorSearchError};

/// postings, counting every slot (tests, and callers without a live table).
/// Checkpoint-only.
pub(super) fn refresh_doc_freq(state: &mut State) -> Result<()> {
    refresh_doc_freq_with(state, &|_| true)
}

/// Recompute `doc_freq` from flushed records only, ignoring the pending
/// window. Used after an in-place `update_slot` rewrites records: `doc_freq`
/// is the flushed checkpoint value and `document_frequency()` adds pending on
/// top, so counting pending here would double-count it.
pub(super) fn refresh_doc_freq_flushed(state: &mut State) -> Result<()> {
    let mut docs: HashMap<u32, HashSet<u32>> = HashMap::new();
    for (bucket_id, terms) in &state.dict {
        let Some(bucket) = state.buckets.get(bucket_id) else {
            continue;
        };
        let Some(map) = bucket.map.as_ref() else {
            continue;
        };
        for (term, chains) in terms {
            let set = docs.entry(*term).or_default();
            for chain in chains {
                let start = chain.off as usize;
                let end = start.saturating_add(chain.len as usize);
                if end > map.len() {
                    return Err(VectorSearchError::CorruptData(format!(
                        "posting record for term {term} lies beyond its bucket"
                    )));
                }
                decode_record(&map[start..end], &state.params, &mut |slot, _| {
                    set.insert(slot);
                })?;
            }
        }
    }
    state.doc_freq = docs
        .into_iter()
        .filter(|(_, slots)| !slots.is_empty())
        .map(|(term, slots)| (term, slots.len() as u32))
        .collect();
    Ok(())
}

/// Same as [`refresh_doc_freq`], but only counts slots the caller still
/// serves. Deleted points keep their postings, so a df that includes them
/// understates IDF and biases the planner towards the posting path.
pub(super) fn refresh_doc_freq_live(
    state: &mut State,
    is_live: &dyn Fn(u32) -> bool,
) -> Result<()> {
    refresh_doc_freq_with(state, is_live)
}

pub(super) fn refresh_doc_freq_with(
    state: &mut State,
    is_live: &dyn Fn(u32) -> bool,
) -> Result<()> {
    let mut docs: HashMap<u32, HashSet<u32>> = HashMap::new();
    for (term, postings) in &state.pending {
        let set = docs.entry(*term).or_default();
        for posting in postings {
            if is_live(posting.slot) {
                set.insert(posting.slot);
            }
        }
    }
    for (bucket_id, terms) in &state.dict {
        let Some(bucket) = state.buckets.get(bucket_id) else {
            continue;
        };
        let Some(map) = bucket.map.as_ref() else {
            continue;
        };
        for (term, chains) in terms {
            let set = docs.entry(*term).or_default();
            for chain in chains {
                let start = chain.off as usize;
                let end = start.saturating_add(chain.len as usize);
                if end > map.len() {
                    return Err(VectorSearchError::CorruptData(format!(
                        "posting record for term {term} lies beyond its bucket"
                    )));
                }
                decode_record(&map[start..end], &state.params, &mut |slot, _| {
                    if is_live(slot) {
                        set.insert(slot);
                    }
                })?;
            }
        }
    }
    state.doc_freq = docs
        .into_iter()
        .filter(|(_, slots)| !slots.is_empty())
        .map(|(term, slots)| (term, slots.len() as u32))
        .collect();
    Ok(())
}
