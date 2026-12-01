//! Persisted ANN state (per-segment IVF centroids + slot membership).
//!
//! Indexes are *derived* structures: they can be rebuilt from `vectors.bin`
//! at any time, so persistence is a pure optimization for open latency. Any
//! validation failure on load discards the file and falls back to exact scan
//! rather than blocking startup. One file is written per completed dense
//! segment (`hnsw_seg_<start>.bin` / `ivf_seg_<start>.bin` layout); there is
//! no whole-collection index file.

use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{Result, VectorSearchError};
use crate::types::DistanceMetric;

pub(crate) const INDEX_MAGIC: [u8; 4] = *b"VICF";
/// Index file format version. The file is a CRC32-protected tag
/// `[magic 4][version u16 LE][crc32 u32 LE][postcard payload]`; a file whose
/// version or checksum does not match is discarded and search falls back to
/// exact scan.
pub(crate) const INDEX_VERSION: u16 = 1;
const HNSW_MAGIC: [u8; 4] = *b"VHSC";
/// HNSW graph file format version.
const HNSW_VERSION: u16 = 1;

/// The persisted subset of the IVF index.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PersistedIvf {
    pub lists: u32,
    pub dim: usize,
    pub distance: DistanceMetric,
    pub built_at_live_count: u64,
    /// Mean training-sample distance to the nearest centroid; drift baseline.
    pub baseline_mean_dist: f32,
    /// `lists x dim` centroids in list order.
    pub centroids: Vec<Vec<f32>>,
    /// slot -> list assignment; `u32::MAX` = unassigned. May be shorter than
    /// the collection's slot high-water mark (slots appended after the build
    /// are adopted through the pending path on publish/replay).
    pub slot_list: Vec<u32>,
}

impl PersistedIvf {
    /// Structural self-check independent of collection state.
    pub(crate) fn structurally_valid(&self) -> bool {
        self.lists > 0
            && self.dim > 0
            && self.baseline_mean_dist.is_finite()
            && self.baseline_mean_dist >= 0.0
            && self.centroids.len() == self.lists as usize
            && self.centroids.iter().all(|c| c.len() == self.dim)
            && self
                .slot_list
                .iter()
                .all(|&l| l == u32::MAX || (l as usize) < self.centroids.len())
    }
}

/// Write a single segment's IVF state to an explicit path.
pub(crate) fn save_at(path: &Path, data: &PersistedIvf) -> Result<()> {
    let tmp = path.with_extension("tmp.bin");
    write_tagged(&tmp, &INDEX_MAGIC, INDEX_VERSION, data)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Load one segment's IVF state. Derived-file failures become `None` so the
/// affected segment falls back to exact scan without blocking open.
pub(crate) fn load_at(path: &Path) -> Result<Option<PersistedIvf>> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    match read_tagged::<PersistedIvf>(&bytes, &INDEX_MAGIC, INDEX_VERSION) {
        Ok(data) if data.structurally_valid() => Ok(Some(data)),
        _ => {
            discard(path);
            Ok(None)
        }
    }
}

pub(crate) fn discard(path: &Path) {
    let _ = std::fs::remove_file(path);
}

/// One persisted HNSW node: slot plus its per-layer adjacency.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PersistedNodeRecord {
    pub slot: u32,
    pub level: u8,
    /// Version counter for consistency detection. Cycles 1–15 like pgvector's
    /// 4-bit version field. Readers can compare before/after snapshots to
    /// detect concurrent adjacency mutations during iterative scans.
    pub version: u8,
    /// Adjacency for layers `0..=level`; outer index = layer.
    pub neighbors: Vec<Vec<u32>>,
}

/// The persisted subset of one HNSW segment graph.
///
/// Like the IVF state this is a *derived* structure: any validation failure
/// on load discards the file and falls back to exact scan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PersistedHnsw {
    pub dim: usize,
    pub distance: DistanceMetric,
    pub m: usize,
    pub ef_construct: usize,
    pub ef_search: usize,
    /// `(slot, level)` of the graph entry point; `None` = empty graph.
    pub entry: Option<(u32, i32)>,
    pub built_at_live_count: u64,
    /// Dense from slot 0 (segment rebuilds number live slots densely and the
    /// insert path appends in ascending order).
    pub nodes: Vec<PersistedNodeRecord>,
}

impl PersistedHnsw {
    /// Structural self-check independent of collection state.
    pub(crate) fn structurally_valid(&self) -> bool {
        if self.dim == 0 || self.m < 2 || self.ef_construct == 0 || self.ef_search == 0 {
            return false;
        }
        let slots: std::collections::HashSet<u32> = self.nodes.iter().map(|n| n.slot).collect();
        self.nodes.iter().all(|n| {
            n.neighbors.len() == n.level as usize + 1
                && n.neighbors.iter().enumerate().all(|(lc, list)| {
                    let cap = if lc == 0 { self.m * 2 } else { self.m };
                    list.len() <= cap && list.iter().all(|s| slots.contains(s))
                })
        }) && match self.entry {
            None => true,
            Some((slot, level)) => self
                .nodes
                .iter()
                .any(|n| n.slot == slot && n.level as i32 == level),
        }
    }
}

/// Compact node metadata. Adjacency is stored separately as delta-varint
/// links so a persisted graph does not pay four bytes per edge.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct HnswNodeMeta {
    slot: u32,
    level: u8,
    version: u8,
}

#[derive(Debug, Serialize, Deserialize)]
struct PersistedHnswDisk {
    dim: usize,
    distance: DistanceMetric,
    m: usize,
    ef_construct: usize,
    ef_search: usize,
    entry: Option<(u32, i32)>,
    built_at_live_count: u64,
    nodes: Vec<HnswNodeMeta>,
    /// Per node and layer: a varint count followed by ascending delta-varint
    /// neighbor ids. Forward-link order is not semantically meaningful.
    links: Vec<u8>,
}

fn put_varint(out: &mut Vec<u8>, mut value: u32) {
    while value >= 0x80 {
        out.push((value as u8) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn take_varint(bytes: &[u8], cursor: &mut usize) -> Result<u32> {
    let mut value = 0u32;
    for shift in (0..35).step_by(7) {
        let byte = *bytes
            .get(*cursor)
            .ok_or_else(|| VectorSearchError::CorruptData("truncated hnsw links".to_string()))?;
        *cursor += 1;
        value |= u32::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
    Err(VectorSearchError::CorruptData(
        "overlong hnsw link varint".to_string(),
    ))
}

/// Write one segment graph to its own atomic file in compressed link form.
pub(crate) fn save_hnsw_at(path: &Path, data: &PersistedHnsw) -> Result<()> {
    let mut links = Vec::new();
    let mut nodes = Vec::with_capacity(data.nodes.len());
    for node in &data.nodes {
        nodes.push(HnswNodeMeta {
            slot: node.slot,
            level: node.level,
            version: node.version,
        });
        for list in &node.neighbors {
            let mut sorted = list.clone();
            sorted.sort_unstable();
            put_varint(&mut links, sorted.len() as u32);
            let mut previous = 0u32;
            for slot in sorted {
                put_varint(&mut links, slot.wrapping_sub(previous));
                previous = slot;
            }
        }
    }
    let disk = PersistedHnswDisk {
        dim: data.dim,
        distance: data.distance.clone(),
        m: data.m,
        ef_construct: data.ef_construct,
        ef_search: data.ef_search,
        entry: data.entry,
        built_at_live_count: data.built_at_live_count,
        nodes,
        links,
    };
    let tmp = path.with_extension("tmp");
    write_tagged(&tmp, &HNSW_MAGIC, HNSW_VERSION, &disk)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Load one segment graph through a read-only mapping. Damage is reported as
/// absent so only the affected segment falls back to exact scan.
pub(crate) fn load_hnsw_at(path: &Path) -> Result<Option<PersistedHnsw>> {
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let mapping = unsafe { memmap2::MmapOptions::new().map(&file)? };
    let restored = (|| -> Result<PersistedHnsw> {
        let disk = read_tagged::<PersistedHnswDisk>(&mapping, &HNSW_MAGIC, HNSW_VERSION)?;
        let mut cursor = 0usize;
        let mut nodes = Vec::with_capacity(disk.nodes.len());
        for meta in disk.nodes {
            let mut neighbors = Vec::with_capacity(meta.level as usize + 1);
            for _ in 0..=meta.level {
                let count = take_varint(&disk.links, &mut cursor)? as usize;
                let mut list = Vec::with_capacity(count);
                let mut previous = 0u32;
                for _ in 0..count {
                    let delta = take_varint(&disk.links, &mut cursor)?;
                    previous = previous.wrapping_add(delta);
                    list.push(previous);
                }
                neighbors.push(list);
            }
            nodes.push(PersistedNodeRecord {
                slot: meta.slot,
                level: meta.level,
                version: meta.version,
                neighbors,
            });
        }
        if cursor != disk.links.len() {
            return Err(VectorSearchError::CorruptData(
                "trailing bytes in hnsw links".to_string(),
            ));
        }
        Ok(PersistedHnsw {
            dim: disk.dim,
            distance: disk.distance,
            m: disk.m,
            ef_construct: disk.ef_construct,
            ef_search: disk.ef_search,
            entry: disk.entry,
            built_at_live_count: disk.built_at_live_count,
            nodes,
        })
    })();
    match restored {
        Ok(data) if data.structurally_valid() => Ok(Some(data)),
        _ => {
            discard(path);
            Ok(None)
        }
    }
}

fn write_tagged<T: serde::Serialize>(
    path: &Path,
    magic: &[u8; 4],
    version: u16,
    data: &T,
) -> Result<()> {
    let bytes = postcard::to_stdvec(data)?;
    let crc = crate::checksum::hash(&bytes);
    let mut file = File::create(path)?;
    file.write_all(magic)?;
    file.write_all(&version.to_le_bytes())?;
    file.write_all(&crc.to_le_bytes())?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    Ok(())
}

fn read_tagged<T: serde::de::DeserializeOwned>(
    bytes: &[u8],
    magic: &[u8; 4],
    version: u16,
) -> Result<T> {
    if bytes.len() < 10 || &bytes[..4] != magic {
        return Err(VectorSearchError::CorruptData("bad magic".to_string()));
    }
    let stored = u16::from_le_bytes([bytes[4], bytes[5]]);
    if stored != version {
        return Err(VectorSearchError::CorruptData(format!(
            "unsupported version {stored}"
        )));
    }
    let expected_crc = u32::from_le_bytes([bytes[6], bytes[7], bytes[8], bytes[9]]);
    let payload = &bytes[10..];
    if crate::checksum::hash(payload) != expected_crc {
        return Err(VectorSearchError::CorruptData("crc32 mismatch".to_string()));
    }
    Ok(postcard::from_bytes(payload)?)
}

/// Read-only view over one published graph file's compressed link stream.
///
/// First step toward the mmap-resident topology: the delta-varint `links`
/// bytes are walked once to record every layer list's byte range, and each
/// list is decoded on demand instead of unpacking every adjacency list into
/// heap `Node` objects up front. One compressed byte store plus a small
/// range table replaces the per-node `Arc` and the per-layer locked vectors
/// (forward and reverse) for frozen segments; the mutable tail stays in the
/// existing `HnswIndex` behind the overlay below. Ranges are validated
/// against the layer caps during construction, so a damaged stream fails
/// here rather than during search.
///
/// Frozen segments are dense from slot 0 by construction (the loader and
/// every rebuild number live slots densely), so node position `i` always
/// names slot `i`; the constructor enforces it.
#[derive(Debug, Clone)]
pub(crate) struct MmapHnswLinks {
    dim: usize,
    distance: DistanceMetric,
    m: usize,
    ef_construct: usize,
    ef_search: usize,
    entry: Option<(u32, i32)>,
    built_at_live_count: u64,
    nodes: Vec<HnswNodeMeta>,
    /// Byte range of each `(node, layer)` list inside `links`, in node-major
    /// order. Decoding one list touches only its own range.
    ranges: Vec<(usize, usize)>,
    links: Vec<u8>,
}

/// Mutable overlay for a frozen link view: search consults the overlay
/// first, so inserts and delete repairs land without rewriting the
/// immutable file. Checkpoint merges it into a new file and swaps handles.
#[derive(Debug, Clone, Default)]
pub(crate) struct HnswLinkOverlay {
    dirty: HashMap<(u32, u8), Vec<u32>>,
}

impl HnswLinkOverlay {
    #[cfg(test)]
    pub(crate) fn set(&mut self, slot: u32, layer: u8, neighbors: Vec<u32>) {
        self.dirty.insert((slot, layer), neighbors);
    }

    pub(crate) fn get(&self, slot: u32, layer: u8) -> Option<&[u32]> {
        self.dirty.get(&(slot, layer)).map(Vec::as_slice)
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.dirty.is_empty()
    }

    /// All dirty `(slot, layer)` replacements, for the materialize merge.
    /// Iteration order is unspecified; each entry is validated on apply.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (&(u32, u8), &Vec<u32>)> {
        self.dirty.iter()
    }
}

impl MmapHnswLinks {
    /// Node count of the frozen graph.
    pub(crate) fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub(crate) fn entry(&self) -> Option<(u32, i32)> {
        self.entry
    }

    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    pub(crate) fn distance(&self) -> DistanceMetric {
        self.distance
    }

    pub(crate) fn m(&self) -> usize {
        self.m
    }

    pub(crate) fn ef_construct(&self) -> usize {
        self.ef_construct
    }

    pub(crate) fn built_at_live_count(&self) -> u64 {
        self.built_at_live_count
    }

    /// Level of node `idx`. Dense from slot 0, so position and slot agree;
    /// a mismatch is corruption, not a silent skip.
    pub(crate) fn level(&self, node_idx: usize) -> Result<u8> {
        let meta = self.nodes.get(node_idx).ok_or_else(|| {
            VectorSearchError::CorruptData("hnsw link view node out of range".to_string())
        })?;
        if meta.slot as usize != node_idx {
            return Err(VectorSearchError::CorruptData(
                "hnsw link view nodes not dense from slot 0".to_string(),
            ));
        }
        Ok(meta.level)
    }

    /// Decode every layer list back into the persisted node form, so a
    /// frozen view can materialize a heap graph on demand (first mutation
    /// of an otherwise frozen segment) without a second file read.
    pub(crate) fn to_persisted(&self) -> Result<PersistedHnsw> {
        let mut nodes = Vec::with_capacity(self.nodes.len());
        let mut ordinal = 0usize;
        for (index, meta) in self.nodes.iter().enumerate() {
            if meta.slot as usize != index {
                return Err(VectorSearchError::CorruptData(
                    "hnsw link view nodes not dense from slot 0".to_string(),
                ));
            }
            let mut neighbors = Vec::with_capacity(meta.level as usize + 1);
            for lc in 0..=meta.level {
                let (from, to) = *self.ranges.get(ordinal).ok_or_else(|| {
                    VectorSearchError::CorruptData(
                        "hnsw link view range table mismatch".to_string(),
                    )
                })?;
                neighbors.push(Self::decode_list(
                    &self.links[from..to],
                    self.layer_cap(lc),
                )?);
                ordinal += 1;
            }
            nodes.push(PersistedNodeRecord {
                slot: meta.slot,
                level: meta.level,
                version: meta.version,
                neighbors,
            });
        }
        Ok(PersistedHnsw {
            dim: self.dim,
            distance: self.distance,
            m: self.m,
            ef_construct: self.ef_construct,
            ef_search: self.ef_search,
            entry: self.entry,
            built_at_live_count: self.built_at_live_count,
            nodes,
        })
    }

    /// Decode one layer list. The overlay wins when it carries this
    /// `(slot, layer)`; otherwise the compressed stream is decoded.
    pub(crate) fn resolve(
        &self,
        node_idx: usize,
        layer: u8,
        overlay: Option<&HnswLinkOverlay>,
    ) -> Result<Vec<u32>> {
        let meta = self.nodes.get(node_idx).ok_or_else(|| {
            VectorSearchError::CorruptData("hnsw link view node out of range".to_string())
        })?;
        if layer > meta.level {
            return Err(VectorSearchError::CorruptData(
                "hnsw link view layer above node level".to_string(),
            ));
        }
        if let Some(overlay) = overlay {
            if let Some(list) = overlay.get(meta.slot, layer) {
                return Ok(list.to_vec());
            }
        }
        let mut ordinal = 0usize;
        for (index, node) in self.nodes.iter().enumerate() {
            for lc in 0..=node.level {
                if index == node_idx && lc == layer {
                    let (from, to) = self.ranges[ordinal];
                    return Self::decode_list(&self.links[from..to], self.layer_cap(lc));
                }
                ordinal += 1;
            }
        }
        Err(VectorSearchError::CorruptData(
            "hnsw link view range table mismatch".to_string(),
        ))
    }

    fn layer_cap(&self, lc: u8) -> usize {
        if lc == 0 {
            self.m * 2
        } else {
            self.m
        }
    }

    fn decode_list(bytes: &[u8], cap: usize) -> Result<Vec<u32>> {
        let mut cursor = 0usize;
        let count = take_varint(bytes, &mut cursor)? as usize;
        if count > cap {
            return Err(VectorSearchError::CorruptData(
                "hnsw link view list over layer cap".to_string(),
            ));
        }
        let mut list = Vec::with_capacity(count);
        let mut previous = 0u32;
        for _ in 0..count {
            let delta = take_varint(bytes, &mut cursor)?;
            previous = previous.wrapping_add(delta);
            list.push(previous);
        }
        if cursor != bytes.len() {
            return Err(VectorSearchError::CorruptData(
                "trailing bytes in hnsw link list".to_string(),
            ));
        }
        Ok(list)
    }

    /// Open one segment graph as a resident view. Missing files report
    /// `None`; damage discards the file and reports `None` so only the
    /// affected segment falls back to exact scan.
    pub(crate) fn open(path: &Path) -> Result<Option<Self>> {
        let file = match std::fs::File::open(path) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let mapping = unsafe { memmap2::MmapOptions::new().map(&file)? };
        let built = (|| -> Result<Self> {
            let disk = read_tagged::<PersistedHnswDisk>(&mapping, &HNSW_MAGIC, HNSW_VERSION)?;
            Self::from_disk(disk)
        })();
        match built {
            Ok(view) => Ok(Some(view)),
            _ => {
                discard(path);
                Ok(None)
            }
        }
    }

    /// Build the view from a decoded disk image, walking the stream once to
    /// record every list's byte range and validate it against the caps.
    fn from_disk(disk: PersistedHnswDisk) -> Result<Self> {
        if disk.dim == 0 || disk.m < 2 || disk.ef_construct == 0 || disk.ef_search == 0 {
            return Err(VectorSearchError::CorruptData(
                "segment graph view invalid header".to_string(),
            ));
        }
        let mut ranges = Vec::new();
        let mut cursor = 0usize;
        let live = disk.nodes.len();
        for (index, node) in disk.nodes.iter().enumerate() {
            // Frozen views address nodes by position, so the file must be
            // dense from slot 0 exactly like the heap loader requires.
            if node.slot as usize != index {
                return Err(VectorSearchError::CorruptData(
                    "segment graph view nodes not dense from slot 0".to_string(),
                ));
            }
            for lc in 0..=node.level {
                let from = cursor;
                let count = take_varint(&disk.links, &mut cursor)? as usize;
                let cap = if lc == 0 { disk.m * 2 } else { disk.m };
                if count > cap {
                    return Err(VectorSearchError::CorruptData(format!(
                        "segment graph view list over cap at slot {}",
                        node.slot
                    )));
                }
                let mut previous = 0u32;
                for _ in 0..count {
                    let delta = take_varint(&disk.links, &mut cursor)?;
                    previous = previous.wrapping_add(delta);
                    // Targets must name nodes of this same graph, mirroring
                    // the heap loader's adjacency check.
                    if previous as usize >= live {
                        return Err(VectorSearchError::CorruptData(format!(
                            "segment graph view adjacency violation at slot {}",
                            node.slot
                        )));
                    }
                }
                let _ = previous;
                ranges.push((from, cursor));
            }
        }
        if cursor != disk.links.len() {
            return Err(VectorSearchError::CorruptData(
                "trailing bytes in hnsw links".to_string(),
            ));
        }
        let slots: std::collections::HashSet<u32> =
            disk.nodes.iter().map(|n| n.slot).collect();
        if let Some((slot, level)) = disk.entry {
            let held = disk
                .nodes
                .iter()
                .any(|n| n.slot == slot && n.level as i32 == level);
            if !held || !slots.contains(&slot) {
                return Err(VectorSearchError::CorruptData(
                    "segment graph view entry point invalid".to_string(),
                ));
            }
        }
        Ok(Self {
            dim: disk.dim,
            distance: disk.distance,
            m: disk.m,
            ef_construct: disk.ef_construct,
            ef_search: disk.ef_search,
            entry: disk.entry,
            built_at_live_count: disk.built_at_live_count,
            nodes: disk.nodes,
            ranges,
            links: disk.links,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(lists: u32, dim: usize) -> PersistedIvf {
        let centroids = (0..lists).map(|i| vec![i as f32; dim]).collect();
        let slot_list = vec![0u32, 1, u32::MAX, lists - 1];
        PersistedIvf {
            lists,
            dim,
            distance: DistanceMetric::Cosine,
            built_at_live_count: 4,
            baseline_mean_dist: 0.5,
            centroids,
            slot_list,
        }
    }

    fn segment_path(dir: &tempfile::TempDir, name: &str) -> std::path::PathBuf {
        dir.path().join(name)
    }

    #[test]
    fn test_save_load_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let data = sample(3, 4);
        let path = segment_path(&dir, "ivf_seg_0000000000.bin");
        save_at(&path, &data).unwrap();
        let loaded = load_at(&path).unwrap().unwrap();
        assert_eq!(loaded.lists, 3);
        assert_eq!(loaded.dim, 4);
        assert_eq!(loaded.slot_list.len(), 4);
        assert_eq!(loaded.built_at_live_count, 4);
        assert_eq!(loaded.baseline_mean_dist, 0.5);
    }

    #[test]
    fn test_load_absent_is_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = segment_path(&dir, "ivf_seg_0000000000.bin");
        assert!(load_at(&path).unwrap().is_none());
    }

    #[test]
    fn test_load_corrupt_discards_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = segment_path(&dir, "ivf_seg_0000000000.bin");
        std::fs::write(&path, b"XXXXgarbage").unwrap();
        assert!(load_at(&path).unwrap().is_none());
        assert!(!path.exists());
    }

    #[test]
    fn test_load_truncated_postcard_discards_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = segment_path(&dir, "ivf_seg_0000000000.bin");
        save_at(&path, &sample(2, 3)).unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.truncate(10);
        std::fs::write(&path, &bytes).unwrap();
        assert!(load_at(&path).unwrap().is_none());
        assert!(!path.exists());
    }

    #[test]
    fn test_structurally_invalid_rejected_on_save_load() {
        let mut data = sample(2, 3);
        data.centroids[0] = vec![1.0; 9];
        assert!(!data.structurally_valid());
    }

    #[test]
    fn test_payload_bitflip_detected_by_crc() {
        let dir = tempfile::tempdir().unwrap();
        let path = segment_path(&dir, "ivf_seg_0000000000.bin");
        save_at(&path, &sample(2, 3)).unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        assert!(bytes.len() > 10, "payload must exist");
        // Flip an arbitrary payload byte (header is 10 bytes: magic 4 + version 2 + crc 4).
        bytes[10] ^= 0xFF;
        std::fs::write(&path, &bytes).unwrap();
        assert!(
            load_at(&path).unwrap().is_none(),
            "CRC mismatch must be treated as corrupt"
        );
        assert!(!path.exists(), "corrupt payload file must be deleted");
    }

    #[test]
    fn test_crc_mismatch_on_hnsw_payload() {
        let dir = tempfile::tempdir().unwrap();
        let data = PersistedHnsw {
            dim: 4,
            distance: DistanceMetric::Cosine,
            m: 4,
            ef_construct: 16,
            ef_search: 16,
            entry: None,
            built_at_live_count: 0,
            nodes: vec![],
        };
        let path = segment_path(&dir, "hnsw_seg_0000000000.bin");
        save_hnsw_at(&path, &data).unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        assert!(bytes.len() > 10);
        bytes[10] ^= 0xA5;
        std::fs::write(&path, &bytes).unwrap();
        assert!(load_hnsw_at(&path).unwrap().is_none());
        assert!(!path.exists());
    }

    #[test]
    fn test_old_version_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = segment_path(&dir, "ivf_seg_0000000000.bin");
        save_at(&path, &sample(2, 3)).unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        // Flip version from 1 to 2 (bytes 4..6 LE). Keep CRC/payload otherwise valid.
        bytes[4] = 2;
        bytes[5] = 0;
        std::fs::write(&path, &bytes).unwrap();
        assert!(
            load_at(&path).unwrap().is_none(),
            "unsupported version must be treated as corrupt"
        );
        assert!(!path.exists());
    }

    #[test]
    fn test_hnsw_link_view_resolves_all_lists() {
        let dir = tempfile::tempdir().unwrap();
        let data = PersistedHnsw {
            dim: 4,
            distance: DistanceMetric::Cosine,
            m: 4,
            ef_construct: 16,
            ef_search: 16,
            entry: Some((0, 1)),
            built_at_live_count: 3,
            nodes: vec![
                PersistedNodeRecord {
                    slot: 0,
                    level: 1,
                    version: 1,
                    neighbors: vec![vec![1, 2], vec![2]],
                },
                PersistedNodeRecord {
                    slot: 1,
                    level: 0,
                    version: 1,
                    neighbors: vec![vec![0, 2]],
                },
                PersistedNodeRecord {
                    slot: 2,
                    level: 0,
                    version: 1,
                    neighbors: vec![vec![0]],
                },
            ],
        };
        let path = segment_path(&dir, "hnsw_seg_0000000000.bin");
        save_hnsw_at(&path, &data).unwrap();
        let view = MmapHnswLinks::open(&path).unwrap().unwrap();
        assert_eq!(view.node_count(), 3);
        assert_eq!(view.entry(), Some((0, 1)));
        // The file stores ascending neighbors; compare in stored order.
        assert_eq!(view.resolve(0, 0, None).unwrap(), vec![1, 2]);
        assert_eq!(view.resolve(0, 1, None).unwrap(), vec![2]);
        assert_eq!(view.resolve(1, 0, None).unwrap(), vec![0, 2]);
        assert_eq!(view.resolve(2, 0, None).unwrap(), vec![0]);
        assert!(view.resolve(1, 1, None).is_err());
        assert!(view.resolve(9, 0, None).is_err());
    }

    #[test]
    fn test_hnsw_link_overlay_wins_over_base() {
        let dir = tempfile::tempdir().unwrap();
        let data = PersistedHnsw {
            dim: 2,
            distance: DistanceMetric::Cosine,
            m: 4,
            ef_construct: 8,
            ef_search: 8,
            entry: Some((0, 0)),
            built_at_live_count: 2,
            nodes: vec![
                PersistedNodeRecord {
                    slot: 0,
                    level: 0,
                    version: 1,
                    neighbors: vec![vec![1]],
                },
                PersistedNodeRecord {
                    slot: 1,
                    level: 0,
                    version: 1,
                    neighbors: vec![vec![0]],
                },
            ],
        };
        let path = segment_path(&dir, "hnsw_seg_0000000000.bin");
        save_hnsw_at(&path, &data).unwrap();
        let view = MmapHnswLinks::open(&path).unwrap().unwrap();
        let mut overlay = HnswLinkOverlay::default();
        assert!(overlay.is_empty());
        // Deleting slot 1 rewrites slot 0's list in the overlay only.
        overlay.set(0, 0, Vec::new());
        assert!(!overlay.is_empty());
        assert!(view.resolve(0, 0, None).unwrap() == vec![1]);
        assert!(view.resolve(0, 0, Some(&overlay)).unwrap().is_empty());
        assert_eq!(view.resolve(1, 0, Some(&overlay)).unwrap(), vec![0]);
    }

    #[test]
    fn test_hnsw_link_view_rejects_damage() {
        let dir = tempfile::tempdir().unwrap();
        let path = segment_path(&dir, "hnsw_seg_0000000000.bin");
        assert!(MmapHnswLinks::open(&path).unwrap().is_none());
        std::fs::write(&path, b"XXXXgarbage").unwrap();
        assert!(MmapHnswLinks::open(&path).unwrap().is_none());
        assert!(!path.exists(), "damaged view file must be discarded");
    }
}
