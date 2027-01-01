//! Slot-to-point-id directories, one file per physical segment.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use parking_lot::RwLock;

use crate::error::{Result, VectorSearchError};
use crate::storage::directory::{BlobDirectory, DirView, KEY_REC_SIZE};

use super::segments::{segment_dir, segment_path};

const MAGIC: [u8; 4] = *b"VKEY";

struct KeySegment {
    dir: BlobDirectory,
}

impl KeySegment {
    fn create(path: &Path, capacity: u64) -> Result<Self> {
        Ok(Self {
            dir: BlobDirectory::create(path, MAGIC, KEY_REC_SIZE, capacity)?,
        })
    }

    fn open(path: &Path) -> Result<Self> {
        Ok(Self {
            dir: BlobDirectory::open(path, MAGIC)?,
        })
    }
}

/// Immutable id directory of one generation, in slot order.
///
/// Indexed by `slot / segment_slots`; `None` marks a segment absent from this
/// (sparse) generation — its slot addresses only cover dead space, so a key
/// read there reports `None` like an empty slot.
pub struct KeysView {
    segment_slots: u32,
    segments: Vec<Option<Arc<DirView>>>,
}

impl KeysView {
    fn blob(&self, slot: usize) -> Option<&[u8]> {
        if self.segment_slots == 0 {
            return None;
        }
        let index = slot / self.segment_slots as usize;
        let local = slot % self.segment_slots as usize;
        self.segments.get(index)?.as_ref()?.blob(local)
    }

}

/// All per-segment key directories of one generation.
pub struct Keys {
    base: PathBuf,
    segment_slots: u32,
    segments: RwLock<Vec<Option<KeySegment>>>,
}

impl Keys {
    pub fn create(dir: &Path, initial_capacity: u64, segment_slots: u32) -> Result<Self> {
        let path = segment_dir(dir, 0).join("keys.bin");
        Ok(Self {
            base: dir.to_path_buf(),
            segment_slots,
            segments: RwLock::new(vec![Some(KeySegment::create(&path, initial_capacity)?)]),
        })
    }

    pub fn open(dir: &Path, segment_slots: u32, slot_capacity: u64) -> Result<Self> {
        if segment_slots == 0 {
            return Err(VectorSearchError::InvalidConfig(
                "segment_slots must be positive".to_string(),
            ));
        }
        let count = slot_capacity.div_ceil(segment_slots as u64).max(1) as usize;
        let mut segments: Vec<Option<KeySegment>> = Vec::with_capacity(count);
        for index in 0..count {
            // Existing-segment scan: a directory without `keys.bin` is a
            // sparse-layout hole. `segment_path` never creates directories.
            let path = segment_path(dir, index as u32 * segment_slots).join("keys.bin");
            if !path.exists() {
                segments.push(None);
                continue;
            }
            segments.push(Some(KeySegment::open(&path)?));
        }
        Ok(Self {
            base: dir.to_path_buf(),
            segment_slots,
            segments: RwLock::new(segments),
        })
    }

    pub fn snapshot(&self) -> KeysView {
        KeysView {
            segment_slots: self.segment_slots,
            segments: self
                .segments
                .read()
                .iter()
                .map(|segment| {
                    segment
                        .as_ref()
                        .map(|segment| Arc::clone(&*segment.dir.snapshot()))
                })
                .collect(),
        }
    }

    fn ensure_segments(&self, target_capacity: u64) -> Result<()> {
        let needed = target_capacity.div_ceil(self.segment_slots as u64).max(1) as usize;
        let mut segments = self.segments.write();
        while segments.len() < needed {
            let start = segments.len() as u32 * self.segment_slots;
            let path = segment_dir(self.dir_for(start), start).join("keys.bin");
            segments.push(Some(KeySegment::create(
                &path,
                self.segment_slots as u64,
            )?));
        }
        Ok(())
    }

    fn dir_for(&self, _start: u32) -> &Path {
        // `Keys` is created inside a generation directory; the first segment
        // records the base path so later segments can be created on growth.
        &self.base
    }

    pub fn grow_to(&self, target_capacity: u64) -> Result<()> {
        self.ensure_segments(target_capacity)
    }

    pub fn sync_segment(&self, index: usize) -> Result<bool> {
        let segments = self.segments.read();
        let Some(segment) = segments.get(index).and_then(|segment| segment.as_ref()) else {
            return Ok(false);
        };
        segment.dir.sync()
    }

    pub fn append_key(&self, slot: usize, key: &str) -> Result<()> {
        let index = slot / self.segment_slots as usize;
        let local = slot % self.segment_slots as usize;
        let segments = self.segments.read();
        let Some(segment) = segments.get(index).and_then(|segment| segment.as_ref()) else {
            return Err(VectorSearchError::Internal(format!(
                "key slot {slot} addresses an absent key segment"
            )));
        };
        segment.dir.append_blob(local, key.as_bytes(), 0)
    }

    pub fn read_key(view: &KeysView, slot: usize) -> Result<Option<String>> {
        match view.blob(slot) {
            Some(bytes) => {
                let key = std::str::from_utf8(bytes).map_err(|e| {
                    VectorSearchError::CorruptData(format!("invalid utf8 key at slot {slot}: {e}"))
                })?;
                Ok(Some(key.to_string()))
            }
            None => Ok(None),
        }
    }

    /// Borrowed key for the search tail: same validation as [`Self::read_key`]
    /// but no `String` allocation. The returned `&str` borrows the mmap
    /// snapshot, so numeric ids can convert via `PointId::from_key_str`
    /// without any allocation at all.
    pub fn read_key_str(view: &KeysView, slot: usize) -> Result<Option<&str>> {
        match view.blob(slot) {
            Some(bytes) => {
                let key = std::str::from_utf8(bytes).map_err(|e| {
                    VectorSearchError::CorruptData(format!("invalid utf8 key at slot {slot}: {e}"))
                })?;
                Ok(Some(key))
            }
            None => Ok(None),
        }
    }
}
