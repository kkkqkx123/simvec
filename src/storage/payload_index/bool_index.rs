//! Boolean payload index for one field.
//!
//! A fixed four-bitmap posting structure over the only value domain that
//! can satisfy a boolean query under the filter evaluator: JSON booleans
//! and the strings `"true"` / `"false"`. The two representations stay in
//! separate bitmaps because `MatchAny` distinguishes them (`[true]` matches
//! a stored boolean but not a stored `"true"` string, mirroring strict JSON
//! equality). Any other stored or queried value declines acceleration so
//! the full filter decides, which keeps every returned mask exact.

use std::collections::HashMap;

use bitvec::prelude::*;

use crate::types::ConditionType;

/// Which of the four boolean-domain postings a slot belongs to.
const BOOL_TRUE: u8 = 0b0001;
const BOOL_FALSE: u8 = 0b0010;
const STR_TRUE: u8 = 0b0100;
const STR_FALSE: u8 = 0b1000;

/// Equality index over one boolean payload field.
#[derive(Debug, Clone)]
pub(crate) struct BoolIndex {
    bool_true: BitVec,
    bool_false: BitVec,
    str_true: BitVec,
    str_false: BitVec,
    slots: HashMap<u32, u8>,
    capacity: usize,
}

impl BoolIndex {
    pub(crate) fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            bool_true: BitVec::repeat(false, capacity),
            bool_false: BitVec::repeat(false, capacity),
            str_true: BitVec::repeat(false, capacity),
            str_false: BitVec::repeat(false, capacity),
            slots: HashMap::new(),
            capacity,
        }
    }

    pub(crate) fn resize(&mut self, capacity: usize) {
        let capacity = capacity.max(1);
        self.capacity = capacity;
        self.bool_true.resize(capacity, false);
        self.bool_false.resize(capacity, false);
        self.str_true.resize(capacity, false);
        self.str_false.resize(capacity, false);
    }

    fn ensure(&mut self, slot: u32) {
        let needed = (slot as usize).saturating_add(1).max(self.capacity);
        if needed > self.capacity {
            self.resize(needed);
        }
    }

    /// Register a slot's current value. Arrays register each element;
    /// values outside the boolean domain are ignored because no boolean
    /// query can match them through this index (such queries decline).
    pub(crate) fn register_slot(&mut self, slot: u32, value: Option<&serde_json::Value>) {
        self.unregister_slot(slot);
        let Some(value) = value else {
            return;
        };
        let mut flags: u8 = 0;
        let mut visit = |item: &serde_json::Value| {
            flags |= match item {
                serde_json::Value::Bool(true) => BOOL_TRUE,
                serde_json::Value::Bool(false) => BOOL_FALSE,
                serde_json::Value::String(s) if s == "true" => STR_TRUE,
                serde_json::Value::String(s) if s == "false" => STR_FALSE,
                _ => 0,
            };
        };
        match value {
            serde_json::Value::Array(items) => {
                for item in items {
                    visit(item);
                }
            }
            scalar => visit(scalar),
        }
        if flags == 0 {
            return;
        }
        self.ensure(slot);
        set_into(&mut self.bool_true, slot, flags & BOOL_TRUE != 0);
        set_into(&mut self.bool_false, slot, flags & BOOL_FALSE != 0);
        set_into(&mut self.str_true, slot, flags & STR_TRUE != 0);
        set_into(&mut self.str_false, slot, flags & STR_FALSE != 0);
        self.slots.insert(slot, flags);
    }

    fn unregister_slot(&mut self, slot: u32) {
        let Some(flags) = self.slots.remove(&slot) else {
            return;
        };
        if flags & BOOL_TRUE != 0 {
            set_into(&mut self.bool_true, slot, false);
        }
        if flags & BOOL_FALSE != 0 {
            set_into(&mut self.bool_false, slot, false);
        }
        if flags & STR_TRUE != 0 {
            set_into(&mut self.str_true, slot, false);
        }
        if flags & STR_FALSE != 0 {
            set_into(&mut self.str_false, slot, false);
        }
    }

    /// Mask of slots satisfying `condition`, or `None` when the condition
    /// mentions values outside the boolean domain. Declining is exact-safe:
    /// the full filter decides those slots.
    pub(crate) fn bits(&self, condition: &ConditionType) -> Option<BitVec> {
        match condition {
            ConditionType::Match { value } => {
                let mut mask = BitVec::repeat(false, self.capacity);
                match value.as_str() {
                    "true" => {
                        mask |= &self.bool_true;
                        mask |= &self.str_true;
                    }
                    "false" => {
                        mask |= &self.bool_false;
                        mask |= &self.str_false;
                    }
                    _ => return None,
                }
                Some(mask)
            }
            ConditionType::MatchAny { values } => {
                if values.is_empty() {
                    return None;
                }
                let mut mask = BitVec::repeat(false, self.capacity);
                for value in values {
                    match value {
                        serde_json::Value::Bool(true) => mask |= &self.bool_true,
                        serde_json::Value::Bool(false) => mask |= &self.bool_false,
                        serde_json::Value::String(s) if s == "true" => mask |= &self.str_true,
                        serde_json::Value::String(s) if s == "false" => mask |= &self.str_false,
                        _ => return None,
                    }
                }
                Some(mask)
            }
            _ => None,
        }
    }

    pub(crate) fn export(&self) -> BoolExport {
        BoolExport {
            bool_true: pack(&self.bool_true),
            bool_false: pack(&self.bool_false),
            str_true: pack(&self.str_true),
            str_false: pack(&self.str_false),
        }
    }

    pub(crate) fn restore(&mut self, export: BoolExport, capacity: usize) {
        self.bool_true = unpack(&export.bool_true, capacity);
        self.bool_false = unpack(&export.bool_false, capacity);
        self.str_true = unpack(&export.str_true, capacity);
        self.str_false = unpack(&export.str_false, capacity);
        self.capacity = capacity.max(1);
        self.slots.clear();
        let views = [
            (&self.bool_true, BOOL_TRUE),
            (&self.bool_false, BOOL_FALSE),
            (&self.str_true, STR_TRUE),
            (&self.str_false, STR_FALSE),
        ];
        for (bits, flag) in views {
            for (slot, matched) in bits.iter().enumerate() {
                if *matched {
                    *self.slots.entry(slot as u32).or_default() |= flag;
                }
            }
        }
        // Bitmaps restored from packed words may be shorter than the live
        // capacity; grow them so later registrations never index out of
        // bounds.
        self.ensure_dense();
    }

    fn ensure_dense(&mut self) {
        self.bool_true.resize(self.capacity, false);
        self.bool_false.resize(self.capacity, false);
        self.str_true.resize(self.capacity, false);
        self.str_false.resize(self.capacity, false);
    }
}

fn set_into(bits: &mut BitVec, slot: u32, value: bool) {
    if (slot as usize) < bits.len() {
        bits.set(slot as usize, value);
    }
}

fn pack(bits: &BitVec) -> Vec<u64> {
    let mut words = vec![0u64; bits.len().div_ceil(64)];
    for (i, bit) in bits.iter().by_vals().enumerate() {
        if bit {
            words[i / 64] |= 1u64 << (i % 64);
        }
    }
    words
}

fn unpack(words: &[u64], capacity: usize) -> BitVec {
    let mut bits = bitvec![0; capacity.max(1)];
    for (word, &bits64) in words.iter().enumerate() {
        for bit in 0..64 {
            let slot = word * 64 + bit;
            if slot >= bits.len() {
                return bits;
            }
            if bits64 & (1u64 << bit) != 0 {
                bits.set(slot, true);
            }
        }
    }
    bits
}

/// Checkpointed boolean postings, packed per bitmap.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct BoolExport {
    pub bool_true: Vec<u64>,
    pub bool_false: Vec<u64>,
    pub str_true: Vec<u64>,
    pub str_false: Vec<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn new_index(capacity: usize) -> BoolIndex {
        BoolIndex::new(capacity)
    }

    #[test]
    fn bool_and_string_forms_share_match_but_not_match_any() {
        let mut idx = new_index(8);
        idx.register_slot(0, Some(&json!(true)));
        idx.register_slot(1, Some(&json!("true")));
        idx.register_slot(2, Some(&json!(false)));
        // `Match` follows stringified equality: both stored forms hit.
        let mask = idx
            .bits(&ConditionType::Match {
                value: "true".to_string(),
            })
            .expect("indexed");
        assert!(mask[0] && mask[1] && !mask[2]);
        // `MatchAny` follows strict JSON equality: forms stay apart.
        let typed = idx
            .bits(&ConditionType::MatchAny {
                values: vec![json!(true)],
            })
            .expect("indexed");
        assert!(typed[0] && !typed[1] && !typed[2]);
        let stringy = idx
            .bits(&ConditionType::MatchAny {
                values: vec![json!("true")],
            })
            .expect("indexed");
        assert!(!stringy[0] && stringy[1] && !stringy[2]);
    }

    #[test]
    fn non_boolean_queries_decline() {
        let mut idx = new_index(4);
        idx.register_slot(0, Some(&json!(true)));
        assert!(
            idx.bits(&ConditionType::Match {
                value: "yes".to_string()
            })
            .is_none()
        );
        assert!(
            idx.bits(&ConditionType::MatchAny {
                values: vec![json!(true), json!("yes")]
            })
            .is_none()
        );
        assert!(idx.bits(&ConditionType::Range(Default::default())).is_none());
    }

    #[test]
    fn arrays_and_reregistration_replace_entries() {
        let mut idx = new_index(6);
        idx.register_slot(3, Some(&json!([true, "false"])));
        let mask = idx
            .bits(&ConditionType::Match {
                value: "true".to_string(),
            })
            .unwrap();
        assert!(mask[3]);
        let mask = idx
            .bits(&ConditionType::Match {
                value: "false".to_string(),
            })
            .unwrap();
        assert!(mask[3]);
        idx.register_slot(3, Some(&json!(false)));
        assert!(
            !idx
                .bits(&ConditionType::Match {
                    value: "true".to_string()
                })
                .unwrap()[3]
        );
        assert!(
            idx.bits(&ConditionType::Match {
                value: "false".to_string()
            })
            .unwrap()[3]
        );
        idx.register_slot(3, None);
        assert!(
            idx.bits(&ConditionType::Match {
                value: "false".to_string()
            })
            .unwrap()
            .not_any()
        );
    }

    #[test]
    fn export_restore_roundtrip() {
        let mut idx = new_index(8);
        idx.register_slot(0, Some(&json!(true)));
        idx.register_slot(1, Some(&json!("false")));
        idx.register_slot(7, Some(&json!([false, "true"])));
        let saved = idx.export();
        let mut opened = new_index(8);
        opened.restore(saved, 8);
        for query in ["true", "false"] {
            assert_eq!(
                idx.bits(&ConditionType::Match {
                    value: query.to_string()
                }),
                opened.bits(&ConditionType::Match {
                    value: query.to_string()
                })
            );
        }
        // Restored reverse view still clears on overwrite.
        opened.register_slot(7, Some(&json!(true)));
        assert!(
            !opened
                .bits(&ConditionType::Match {
                    value: "false".to_string()
                })
                .unwrap()[7]
        );
    }
}
