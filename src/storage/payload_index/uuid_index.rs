//! Canonical-uuid range/equality payload index for one field.
//!
//! Stores `(uuid, slot)` pairs sorted by canonical string; canonical
//! lowercase hyphenated order is equivalent to numeric uuid order, so range
//! scans translate to two binary searches and equality to an exact binary
//! search. Registration and lookup share one normalization, and the full
//! filter evaluator compares the same canonical forms, so a planned mask
//! agrees with the full filter on every slot it covers.
//!
//! Only type-conformant queries accelerate: the query value or every
//! multi-match element must normalize to a uuid, and range bounds must all
//! be uuid bounds. Anything else declines so the full filter decides.

use std::collections::HashMap;

use bitvec::prelude::*;

use crate::filter_cond::canonical_uuid;
use crate::types::{ConditionType, RangeBound};

/// Range index over one uuid payload field.
#[derive(Debug, Clone)]
pub(crate) struct UuidIndex {
    /// Ascending canonical uuid strings.
    sorted: Vec<String>,
    /// Slot holding the corresponding value in `sorted`.
    slots: Vec<u32>,
    /// slot → current value (reverse view for O(log n) updates).
    reverse: HashMap<u32, String>,
    capacity: usize,
}

impl UuidIndex {
    pub(crate) fn new(_field: &str, capacity: usize) -> Self {
        Self {
            sorted: Vec::new(),
            slots: Vec::new(),
            reverse: HashMap::new(),
            capacity: capacity.max(1),
        }
    }

    pub(crate) fn resize(&mut self, capacity: usize) {
        self.capacity = capacity.max(1);
    }

    /// Register a slot's current value. Only strings normalizing to a uuid
    /// are tracked; other values can never satisfy a uuid query through
    /// this index (such queries decline to the full filter instead).
    pub(crate) fn register_slot(&mut self, slot: u32, value: Option<&serde_json::Value>) {
        if self.reverse.contains_key(&slot) {
            let old = self.reverse[&slot].clone();
            self.remove_value(slot, &old);
        }
        let Some(text) = value.and_then(|v| v.as_str()) else {
            return;
        };
        let Some(id) = canonical_uuid(text) else {
            return;
        };
        let pos = self.sorted.partition_point(|x| x < &id);
        self.sorted.insert(pos, id.clone());
        self.slots.insert(pos, slot);
        self.reverse.insert(slot, id);
    }

    fn remove_value(&mut self, slot: u32, old: &str) {
        let lo = self.sorted.partition_point(|x| x.as_str() < old);
        let len = self.sorted.len();
        let mut i = lo;
        while i < len && self.sorted[i] == old {
            if self.slots[i] == slot {
                self.sorted.remove(i);
                self.slots.remove(i);
                break;
            }
            i += 1;
        }
        self.reverse.remove(&slot);
    }

    pub(crate) fn values(&self) -> &[String] {
        &self.sorted
    }

    pub(crate) fn slots(&self) -> &[u32] {
        &self.slots
    }

    pub(crate) fn restore(&mut self, values: Vec<String>, slots: Vec<u32>, capacity: usize) {
        self.reverse = slots
            .iter()
            .zip(values.iter())
            .map(|(&slot, value)| (slot, value.clone()))
            .collect();
        self.sorted = values;
        self.slots = slots;
        self.capacity = capacity.max(1);
    }

    fn set_bit(&self, mask: &mut BitVec, slot: u32) {
        if (slot as usize) < mask.len() {
            mask.set(slot as usize, true);
        }
    }

    /// Inclusive slot range holding `id`, or `None` when absent.
    /// Binary search lands on an arbitrary equal element, so duplicates
    /// need explicit expansion; otherwise the pre-filter mask would drop
    /// matching slots and break its conservative contract.
    fn equal_range(&self, id: &str) -> Option<(usize, usize)> {
        let pos = self.sorted.binary_search_by(|probe| probe.as_str().cmp(id)).ok()?;
        let mut lo = pos;
        while lo > 0 && self.sorted[lo - 1] == id {
            lo -= 1;
        }
        let mut hi = pos;
        while hi + 1 < self.sorted.len() && self.sorted[hi + 1] == id {
            hi += 1;
        }
        Some((lo, hi))
    }

    fn eq_mask(&self, id: &str) -> BitVec {
        let mut mask = BitVec::repeat(false, self.capacity);
        if let Some((lo, hi)) = self.equal_range(id) {
            for &slot in &self.slots[lo..=hi] {
                self.set_bit(&mut mask, slot);
            }
        }
        mask
    }

    pub(crate) fn bits(&self, condition: &ConditionType) -> Option<BitVec> {
        match condition {
            ConditionType::Range(rc) => {
                if rc.gt.is_none() && rc.gte.is_none() && rc.lt.is_none() && rc.lte.is_none() {
                    // Unbounded ranges follow legacy numeric semantics in
                    // the evaluator; decline so the post-filter decides.
                    return None;
                }
                let gte = uuid_bound(&rc.gte).ok()?;
                let gt = uuid_bound(&rc.gt).ok()?;
                let lte = uuid_bound(&rc.lte).ok()?;
                let lt = uuid_bound(&rc.lt).ok()?;
                let lo = if let Some(gte) = gte.as_deref() {
                    self.sorted.partition_point(|x| x.as_str() < gte)
                } else if let Some(gt) = gt.as_deref() {
                    self.sorted.partition_point(|x| x.as_str() <= gt)
                } else {
                    0
                };
                let hi = if let Some(lte) = lte.as_deref() {
                    self.sorted.partition_point(|x| x.as_str() <= lte)
                } else if let Some(lt) = lt.as_deref() {
                    self.sorted.partition_point(|x| x.as_str() < lt)
                } else {
                    self.sorted.len()
                };
                let hi = hi.min(self.sorted.len());
                let mut mask = BitVec::repeat(false, self.capacity);
                for &slot in &self.slots[lo..hi] {
                    self.set_bit(&mut mask, slot);
                }
                Some(mask)
            }
            ConditionType::Match { value } => {
                let Some(id) = canonical_uuid(value) else {
                    // A non-uuid query string may still match a stored plain
                    // string through the full filter; decline so that path
                    // decides.
                    return None;
                };
                Some(self.eq_mask(&id))
            }
            ConditionType::MatchAny { values } => {
                if values.is_empty() {
                    return None;
                }
                let mut mask = BitVec::repeat(false, self.capacity);
                for value in values {
                    let Some(text) = value.as_str() else {
                        return None;
                    };
                    let Some(id) = canonical_uuid(text) else {
                        return None;
                    };
                    if let Some((lo, hi)) = self.equal_range(&id) {
                        for &slot in &self.slots[lo..=hi] {
                            self.set_bit(&mut mask, slot);
                        }
                    }
                }
                Some(mask)
            }
            _ => None,
        }
    }
}

/// Canonical uuid value of a range bound. A numeric or datetime bound
/// belongs to its own index: decline the whole condition so planning falls
/// back to the full filter.
fn uuid_bound(bound: &Option<RangeBound>) -> Result<Option<String>, ()> {
    match bound {
        None => Ok(None),
        Some(RangeBound::Uuid(id)) => {
            canonical_uuid(id).map(Some).ok_or(())
        }
        _ => Err(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const A: &str = "550e8400-e29b-41d4-a716-446655440000";
    const B: &str = "6ba7b810-9dad-11d1-80b4-00c04fd430c8";
    const C: &str = "6ba7b811-9dad-11d1-80b4-00c04fd430c8";

    fn new_index(capacity: usize) -> UuidIndex {
        UuidIndex::new("trace_id", capacity)
    }

    #[test]
    fn range_and_equality_follow_canonical_order() {
        let mut idx = new_index(8);
        idx.register_slot(0, Some(&json!(A)));
        idx.register_slot(1, Some(&json!(B.to_ascii_uppercase())));
        idx.register_slot(2, Some(&json!(C)));
        // Upper-case input normalizes to the same slot.
        let mask = idx
            .bits(&ConditionType::Match {
                value: B.to_ascii_uppercase(),
            })
            .expect("indexed");
        assert!(!mask[0] && mask[1] && !mask[2]);
        // Lexicographic order on canonical form: B < C, A is smallest.
        let range = crate::types::RangeCondition::new()
            .gte_bound(RangeBound::uuid(B).unwrap())
            .lt_bound(RangeBound::uuid("ffffffff-ffff-ffff-ffff-ffffffffffff").unwrap());
        let mask = idx.bits(&ConditionType::Range(range)).expect("indexed");
        assert!(!mask[0] && mask[1] && mask[2]);
    }

    #[test]
    fn foreign_queries_decline() {
        let mut idx = new_index(4);
        idx.register_slot(0, Some(&json!(A)));
        idx.register_slot(1, Some(&json!("not a uuid")));
        // A plain-string query may match the unparseable stored string
        // through the full filter; the index must not claim otherwise.
        assert!(
            idx.bits(&ConditionType::Match {
                value: "not a uuid".to_string()
            })
            .is_none()
        );
        assert!(
            idx.bits(&ConditionType::MatchAny {
                values: vec![json!(A), json!("not a uuid")]
            })
            .is_none()
        );
        // A numeric bound belongs to the numeric index.
        let range = crate::types::RangeCondition::new().gte(10.0);
        assert!(idx.bits(&ConditionType::Range(range)).is_none());
    }

    #[test]
    fn accepted_input_forms_share_one_slot() {
        let mut idx = new_index(4);
        idx.register_slot(0, Some(&json!(A.replace('-', ""))));
        let mask = idx
            .bits(&ConditionType::Match {
                value: format!("{{{A}}}"),
            })
            .expect("indexed");
        assert!(mask[0]);
    }
}
