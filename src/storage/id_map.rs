//! Point id to slot map, split by id kind.

use std::collections::HashMap;

use crate::types::PointId;

/// Point id -> slot map, split by id kind.
///
/// A `HashMap<PointId, u32>` pays for the widest variant: `PointId` is 32
/// bytes (the `String` variant plus the tag), so numeric ids — the common
/// case — carry a fat key and a discriminant that is constant for the whole
/// map. Splitting the two kinds keeps numeric ids at `u64` keys (roughly 20
/// bytes per entry including hashbrown's control bytes and load factor,
/// against 48-56 for the enum) and confines the owned `String` allocation to
/// ids that really are uuids.
#[derive(Debug, Default)]
pub(crate) struct IdMap<V = u32> {
    numeric: HashMap<u64, V>,
    uuid: HashMap<String, V>,
}

impl<V: Copy> IdMap<V> {
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            numeric: HashMap::with_capacity(capacity),
            uuid: HashMap::new(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.numeric.len() + self.uuid.len()
    }

    pub(crate) fn get_value(&self, id: &PointId) -> Option<V> {
        match id {
            PointId::Num(n) => self.numeric.get(n).copied(),
            PointId::Uuid(u) => self.uuid.get(u.as_str()).copied(),
        }
    }

    pub(crate) fn insert_value(&mut self, id: &PointId, value: V) -> Option<V> {
        match id {
            PointId::Num(n) => self.numeric.insert(*n, value),
            PointId::Uuid(u) => self.uuid.insert(u.clone(), value),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.numeric.clear();
        self.uuid.clear();
    }

    /// Approximate heap bytes of the map's backing tables (keys/values and
    /// hashbrown control bytes; owned uuid string bytes are not included).
    pub(crate) fn heap_bytes(&self) -> u64 {
        let numeric = (self.numeric.capacity() as u64)
            .saturating_mul(std::mem::size_of::<(u64, V)>() as u64 + 1);
        let uuid = (self.uuid.capacity() as u64)
            .saturating_mul(std::mem::size_of::<(String, V)>() as u64 + 1);
        numeric.saturating_add(uuid)
    }

    /// Bulk-reserve `additional` entries once per batch so a growing map
    /// does not rehash once per point while ingesting sequentially.
    pub(crate) fn reserve(&mut self, additional: usize) {
        self.numeric.reserve(additional);
        self.uuid.reserve(additional.min(128));
    }

    /// Whether `id` is present, regardless of its value.
    pub(crate) fn contains_id(&self, id: &PointId) -> bool {
        match id {
            PointId::Num(n) => self.numeric.contains_key(n),
            PointId::Uuid(u) => self.uuid.contains_key(u.as_str()),
        }
    }

    /// Remove `id`, returning its value if present.
    pub(crate) fn remove_value(&mut self, id: &PointId) -> Option<V> {
        match id {
            PointId::Num(n) => self.numeric.remove(n),
            PointId::Uuid(u) => self.uuid.remove(u.as_str()),
        }
    }

    /// All entries as typed ids and values.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (PointId, V)> + '_ {
        self.numeric
            .iter()
            .map(|(&number, &value)| (PointId::Num(number), value))
            .chain(
                self.uuid
                    .iter()
                    .map(|(id, &value)| (PointId::Uuid(id.clone()), value)),
            )
    }
}

impl IdMap<u32> {
    /// Slot holding a point id that arrived as a string (WAL records and
    /// snapshots carry ids as text). Numeric ids are parsed, never allocated.
    pub(crate) fn get_str(&self, id: &str) -> Option<u32> {
        match id.parse::<u64>() {
            Ok(number) => self.numeric.get(&number).copied(),
            Err(_) => self.uuid.get(id).copied(),
        }
    }

    pub(crate) fn insert_str(&mut self, id: &str, slot: u32) -> Option<u32> {
        match id.parse::<u64>() {
            Ok(number) => self.numeric.insert(number, slot),
            Err(_) => self.uuid.insert(id.to_string(), slot),
        }
    }

    pub(crate) fn contains_str(&self, id: &str) -> bool {
        self.get_str(id).is_some()
    }

    /// Slot holding `id`.
    ///
    /// Takes the id by reference: the enum-keyed map had to hash the whole
    /// 32-byte key (padding included) on every lookup, while this hashes a
    /// `u64` for the numeric case and reuses the caller's string otherwise.
    pub(crate) fn get(&self, id: &PointId) -> Option<u32> {
        match id {
            PointId::Num(n) => self.numeric.get(n).copied(),
            PointId::Uuid(u) => self.uuid.get(u.as_str()).copied(),
        }
    }

    pub(crate) fn contains_key(&self, id: &PointId) -> bool {
        self.get(id).is_some()
    }

    /// Record `id -> slot`, returning the slot it replaced.
    pub(crate) fn insert(&mut self, id: &PointId, slot: u32) -> Option<u32> {
        match id {
            PointId::Num(n) => self.numeric.insert(*n, slot),
            PointId::Uuid(u) => self.uuid.insert(u.clone(), slot),
        }
    }

    pub(crate) fn remove(&mut self, id: &PointId) -> Option<u32> {
        match id {
            PointId::Num(n) => self.numeric.remove(n),
            PointId::Uuid(u) => self.uuid.remove(u.as_str()),
        }
    }
}
