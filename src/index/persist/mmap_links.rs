//! Mmap-resident HNSW adjacency view and its mutation overlay.

use std::collections::HashMap;
use std::path::Path;

use super::{
    discard, read_tagged, take_varint, HnswNodeMeta, PersistedHnsw, PersistedHnswDisk,
    PersistedNodeRecord, HNSW_MAGIC, HNSW_VERSION,
};
use crate::error::{Result, VectorSearchError};
use crate::types::DistanceMetric;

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
    /// Ordinal base of each node's layer lists inside `ranges`: node `i`
    /// with level `L` owns `ranges[base[i]..base[i]+L+1]` for layers
    /// `0..=L`. Keeps `resolve` O(1); the file stays unchanged, only the
    /// in-memory index gains one small vector.
    ordinal_base: Vec<usize>,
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
        let ordinal = *self.ordinal_base.get(node_idx).ok_or_else(|| {
            VectorSearchError::CorruptData(
                "hnsw link view range table mismatch".to_string(),
            )
        })? + layer as usize;
        let (from, to) = *self.ranges.get(ordinal).ok_or_else(|| {
            VectorSearchError::CorruptData(
                "hnsw link view range table mismatch".to_string(),
            )
        })?;
        Self::decode_list(&self.links[from..to], self.layer_cap(layer))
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
        let mut ordinal_base = Vec::with_capacity(disk.nodes.len());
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
                if lc == 0 {
                    ordinal_base.push(ranges.len());
                }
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
        let slots: std::collections::HashSet<u32> = disk.nodes.iter().map(|n| n.slot).collect();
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
            ordinal_base,
            links: disk.links,
        })
    }
}
