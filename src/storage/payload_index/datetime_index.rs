//! Microsecond-timestamp range/equality payload index for one field.
//!
//! Stores `(timestamp, slot)` pairs sorted by instant; range scans translate
//! to two binary searches and a slice of slots, equality to an exact binary
//! search. Timestamps use the same microsecond truncation as the filter
//! evaluator, so a planned mask agrees with the full filter on every slot
//! it covers.
//!
//! Only type-conformant queries accelerate: the query value or every
//! multi-match element must parse as a datetime, and range bounds must all
//! be datetime bounds. Anything else declines so the full filter decides.

use std::collections::HashMap;

use bitvec::prelude::*;

use crate::filter_cond::parse_datetime_micros;
use crate::types::{ConditionType, RangeBound};

/// Range index over one datetime payload field.
#[derive(Debug, Clone)]
pub(crate) struct DatetimeIndex {
    /// Ascending microsecond timestamps.
    sorted: Vec<i64>,
    /// Slot holding the corresponding value in `sorted`.
    slots: Vec<u32>,
    /// slot → current value (reverse view for O(log n) updates).
    reverse: HashMap<u32, i64>,
    capacity: usize,
}

impl DatetimeIndex {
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

    /// Register a slot's current value. Only strings parsing as datetimes
    /// are tracked; other values can never satisfy a datetime query through
    /// this index (such queries decline to the full filter instead).
    pub(crate) fn register_slot(&mut self, slot: u32, value: Option<&serde_json::Value>) {
        if let Some(old) = self.reverse.get(&slot).copied() {
            self.remove_value(slot, old);
        }
        let Some(text) = value.and_then(|v| v.as_str()) else {
            return;
        };
        let Some(t) = parse_datetime_micros(text) else {
            return;
        };
        let pos = self.sorted.partition_point(|&x| x < t);
        self.sorted.insert(pos, t);
        self.slots.insert(pos, slot);
        self.reverse.insert(slot, t);
    }

    fn remove_value(&mut self, slot: u32, old: i64) {
        let lo = self.sorted.partition_point(|&x| x < old);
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

    pub(crate) fn values(&self) -> &[i64] {
        &self.sorted
    }

    pub(crate) fn slots(&self) -> &[u32] {
        &self.slots
    }

    pub(crate) fn restore(&mut self, values: Vec<i64>, slots: Vec<u32>, capacity: usize) {
        self.reverse = slots
            .iter()
            .zip(values.iter())
            .map(|(&slot, &value)| (slot, value))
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

    /// Inclusive slot range holding `t`, or `None` when absent.
    /// Binary search lands on an arbitrary equal element, so duplicates
    /// need explicit expansion; otherwise the pre-filter mask would drop
    /// matching slots and break its conservative contract.
    fn equal_range(&self, t: i64) -> Option<(usize, usize)> {
        let pos = self.sorted.binary_search(&t).ok()?;
        let mut lo = pos;
        while lo > 0 && self.sorted[lo - 1] == t {
            lo -= 1;
        }
        let mut hi = pos;
        while hi + 1 < self.sorted.len() && self.sorted[hi + 1] == t {
            hi += 1;
        }
        Some((lo, hi))
    }

    fn eq_mask(&self, target: i64) -> BitVec {
        let mut mask = BitVec::repeat(false, self.capacity);
        if let Some((lo, hi)) = self.equal_range(target) {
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
                let gte = datetime_bound(&rc.gte).ok()?;
                let gt = datetime_bound(&rc.gt).ok()?;
                let lte = datetime_bound(&rc.lte).ok()?;
                let lt = datetime_bound(&rc.lt).ok()?;
                let lo = if let Some(gte) = gte {
                    self.sorted.partition_point(|&x| x < gte)
                } else if let Some(gt) = gt {
                    self.sorted.partition_point(|&x| x <= gt)
                } else {
                    0
                };
                let hi = if let Some(lte) = lte {
                    self.sorted.partition_point(|&x| x <= lte)
                } else if let Some(lt) = lt {
                    self.sorted.partition_point(|&x| x < lt)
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
                let Some(t) = parse_datetime_micros(value) else {
                    // A non-datetime query string may still match a stored
                    // plain string through the full filter; decline so that
                    // path decides.
                    return None;
                };
                Some(self.eq_mask(t))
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
                    let Some(t) = parse_datetime_micros(text) else {
                        return None;
                    };
                    if let Some((lo, hi)) = self.equal_range(t) {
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

/// Datetime value of a range bound. A numeric or uuid bound belongs to its
/// own index: decline the whole condition so planning falls back.
fn datetime_bound(bound: &Option<RangeBound>) -> Result<Option<i64>, ()> {
    match bound {
        None => Ok(None),
        Some(RangeBound::Datetime(t)) => Ok(Some(*t)),
        _ => Err(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn new_index(capacity: usize) -> DatetimeIndex {
        DatetimeIndex::new("created_at", capacity)
    }

    #[test]
    fn range_and_equality_cover_registered_instants() {
        let mut idx = new_index(8);
        for (slot, day) in [(0u32, "2024-01-01"), (1, "2024-06-15"), (2, "2024-01-01")] {
            idx.register_slot(slot, Some(&json!(format!("{day}T00:00:00Z"))));
        }
        // Equality on one instant hits both slots holding it.
        let mask = idx
            .bits(&ConditionType::Match {
                value: "2024-01-01T00:00:00Z".to_string(),
            })
            .expect("indexed");
        assert!(mask[0] && !mask[1] && mask[2]);
        // Date-only query form parses to the same instant.
        let mask = idx
            .bits(&ConditionType::Match {
                value: "2024-01-01".to_string(),
            })
            .expect("indexed");
        assert!(mask[0] && mask[2]);
        // Half-open range over the first half of the year.
        let range = crate::types::RangeCondition::new()
            .gte_bound(RangeBound::datetime("2024-01-01T00:00:00Z").unwrap())
            .lt_bound(RangeBound::datetime("2024-06-01T00:00:00Z").unwrap());
        let mask = idx
            .bits(&ConditionType::Range(range))
            .expect("indexed");
        assert!(mask[0] && !mask[1] && mask[2]);
    }

    #[test]
    fn foreign_queries_decline() {
        let mut idx = new_index(4);
        idx.register_slot(0, Some(&json!("2024-01-01T00:00:00Z")));
        idx.register_slot(1, Some(&json!("not a date")));
        // A plain-string query may match the unparseable stored string
        // through the full filter; the index must not claim otherwise.
        assert!(
            idx.bits(&ConditionType::Match {
                value: "not a date".to_string()
            })
            .is_none()
        );
        assert!(
            idx.bits(&ConditionType::MatchAny {
                values: vec![json!("2024-01-01T00:00:00Z"), json!("not a date")]
            })
            .is_none()
        );
        // A numeric bound belongs to the numeric index.
        let range = crate::types::RangeCondition::new().gte(10.0);
        assert!(idx.bits(&ConditionType::Range(range)).is_none());
    }

    #[test]
    fn sub_microsecond_inputs_share_one_instant() {
        let mut idx = new_index(4);
        idx.register_slot(0, Some(&json!("2024-01-01T00:00:00.123456789Z")));
        let mask = idx
            .bits(&ConditionType::Match {
                value: "2024-01-01T00:00:00.123456Z".to_string(),
            })
            .expect("indexed");
        assert!(mask[0]);
    }
}
