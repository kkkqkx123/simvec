//! mmap-backed data pages for the payload store.
//!
//! Each page is a fixed-size file (default 4 MiB) holding payload data
//! across contiguous 128-byte blocks. Pages are memory-mapped for fast
//! reads and written through a `File` handle.
//!
//! Pages are named `page_NNNN.bin` (zero-padded to 4 digits).

use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
#[cfg(not(unix))]
use std::io::Write;
use std::path::{Path, PathBuf};

use memmap2::{Mmap, MmapOptions};
use parking_lot::{Mutex, RwLock};

use crate::error::{Result, VectorSearchError};

use super::{StoreConfig, ValuePointer};

/// Pages storage: manages a collection of mmap-backed data page files.
pub struct Pages {
    base_path: PathBuf,
    page_files: RwLock<HashMap<u32, PageEntry>>,
    /// Page ids with bytes written since the last `sync`. A checkpoint flushes
    /// exactly these pages, keeping the per-write cost O(1).
    dirty: Mutex<HashSet<u32>>,
}

struct PageEntry {
    file: File,
    mmap: RwLock<Option<Mmap>>,
    _len: u64,
}

impl Pages {
    /// Create a fresh pages directory (no pages yet).
    pub fn create(path: &Path, _config: &StoreConfig) -> Result<Self> {
        let pages_dir = path.join("pages");
        std::fs::create_dir_all(&pages_dir)?;
        Ok(Self {
            base_path: pages_dir,
            page_files: RwLock::new(HashMap::new()),
            dirty: Mutex::new(HashSet::new()),
        })
    }

    /// Open existing pages from disk.
    pub fn open(path: &Path, config: &StoreConfig) -> Result<Self> {
        let pages_dir = path.join("pages");
        if !pages_dir.exists() {
            std::fs::create_dir_all(&pages_dir)?;
        }

        let mut page_files = HashMap::new();
        for entry in std::fs::read_dir(&pages_dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if let Some(page_id) = name_str
                .strip_prefix("page_")
                .and_then(|s| s.strip_suffix(".bin"))
                .and_then(|s| s.parse::<u32>().ok())
            {
                let page = Self::open_page(entry.path(), config)?;
                page_files.insert(page_id, page);
            }
        }

        Ok(Self {
            base_path: pages_dir,
            page_files: RwLock::new(page_files),
            dirty: Mutex::new(HashSet::new()),
        })
    }

    /// Bytes occupied by materialised payload pages. Pages are fixed-size
    /// files, so the count of open page files times the configured page size
    /// is their exact file footprint on disk.
    pub fn allocated_bytes(&self) -> u64 {
        self.page_files.read().values().map(|entry| entry._len).sum()
    }

    /// Ensure a page exists (creating it if necessary).
    pub fn ensure_page(&self, page_id: usize, config: &StoreConfig) -> Result<()> {
        let page_id = page_id as u32;
        {
            let pages = self.page_files.read();
            if pages.contains_key(&page_id) {
                return Ok(());
            }
        }
        let path = self.page_path(page_id);
        let file = File::create(&path)?;
        file.set_len(config.page_size as u64)?;
        let entry = Self::open_page(path, config)?;
        self.page_files.write().insert(page_id, entry);
        Ok(())
    }

    /// Flush every page written since the last `sync` and return how many
    /// pages were dirty. Dirty pages stay registered until their fsync
    /// succeeds, so a failed checkpoint does not publish a watermark for
    /// payload bytes that never reached the device.
    pub fn sync(&self) -> Result<usize> {
        let dirty = self.dirty.lock().clone();
        let pages = self.page_files.read();
        for page_id in &dirty {
            if let Some(entry) = pages.get(page_id) {
                entry.file.sync_all()?;
            }
        }
        self.dirty.lock().retain(|page_id| !dirty.contains(page_id));
        Ok(dirty.len())
    }

    /// Validate that a persisted pointer stays inside its page file.
    ///
    /// Called when the payload store opens: a pointer into a missing or
    /// shorter page is real corruption, not something the allocator can
    /// repair after the WAL has been checkpointed away.
    pub fn validate_pointer(&self, pointer: &ValuePointer, config: &StoreConfig) -> Result<()> {
        if pointer.is_empty() {
            return Ok(());
        }
        if (pointer.length as usize) < super::PAYLOAD_HEADER_LEN {
            return Err(VectorSearchError::CorruptData(format!(
                "payload pointer at page {} offset {} is shorter than its checksum",
                pointer.page_id, pointer.block_offset
            )));
        }
        let pages = self.page_files.read();
        let entry = pages.get(&pointer.page_id).ok_or_else(|| {
            VectorSearchError::CorruptData(format!(
                "tracker references missing payload page {}",
                pointer.page_id
            ))
        })?;
        let start = pointer.block_offset as usize * config.block_size;
        let end = start
            .checked_add(pointer.length as usize)
            .ok_or_else(|| VectorSearchError::CorruptData("payload pointer overflow".into()))?;
        if end > config.page_size {
            return Err(VectorSearchError::CorruptData(format!(
                "tracker payload pointer exceeds one page: page {} offset {} len {}",
                pointer.page_id, pointer.block_offset, pointer.length
            )));
        }
        let mapped = entry.mmap.read();
        match mapped.as_ref() {
            Some(mmap) if end <= mmap.len() => {}
            Some(mmap) => {
                return Err(VectorSearchError::CorruptData(format!(
                    "payload page {} shorter than tracker reference: {} < {}",
                    pointer.page_id,
                    mmap.len(),
                    end
                )));
            }
            None => {
                return Err(VectorSearchError::CorruptData(format!(
                    "payload page {} has no data but tracker references it",
                    pointer.page_id
                )));
            }
        }
        Ok(())
    }

    /// Read a value from the pages, following the pointer.
    pub fn read_value(&self, pointer: &ValuePointer, config: &StoreConfig) -> Result<Vec<u8>> {
        if pointer.is_empty() {
            return Ok(Vec::new());
        }

        let pages = self.page_files.read();
        let entry = pages.get(&pointer.page_id).ok_or_else(|| {
            VectorSearchError::CorruptData(format!(
                "page {} not found for payload read",
                pointer.page_id
            ))
        })?;

        let mmap_guard = entry.mmap.read();
        let mmap = mmap_guard.as_ref().ok_or_else(|| {
            VectorSearchError::CorruptData(format!("page {} has no mmap", pointer.page_id))
        })?;

        let start = pointer.block_offset as usize * config.block_size;
        let end = start + pointer.length as usize;
        if end > mmap.len() {
            return Err(VectorSearchError::CorruptData(format!(
                "payload read out of bounds: page {} offset {} len {} (page size {})",
                pointer.page_id,
                start,
                pointer.length,
                mmap.len(),
            )));
        }

        Ok(mmap[start..end].to_vec())
    }

    /// Write a value to the pages at the given pointer location.
    ///
    /// The bytes land in the page cache through the file handle and are
    /// visible to readers through the page's mmap (both map the same cache
    /// pages). The page is recorded as dirty so the next checkpoint flushes
    /// it; the WAL already carries the payload for replay-based recovery.
    ///
    /// A page is a fixed-size file: writing past `page_size` would grow it and
    /// silently break the block→offset mapping for every reader (this is the
    /// bug the allocator's page-local constraint prevents — the assertion here
    /// is the second line of defence, not the primary one).
    pub fn write_value(
        &self,
        pointer: &ValuePointer,
        data: &[u8],
        config: &StoreConfig,
    ) -> Result<()> {
        let pages = self.page_files.read();
        let entry = pages.get(&pointer.page_id).ok_or_else(|| {
            VectorSearchError::CorruptData(format!(
                "page {} not found for payload write",
                pointer.page_id
            ))
        })?;

        let start = pointer.block_offset as usize * config.block_size;
        let end = start + data.len();
        if end > config.page_size {
            return Err(VectorSearchError::CorruptData(format!(
                "payload write out of bounds: page {} offset {} len {} (page size {})",
                pointer.page_id,
                start,
                data.len(),
                config.page_size,
            )));
        }
        {
            let mmap_guard = entry.mmap.read();
            if let Some(mmap) = mmap_guard.as_ref() {
                if end > mmap.len() {
                    return Err(VectorSearchError::CorruptData(format!(
                        "page {} is shorter than its configured size: {} < {}",
                        pointer.page_id,
                        mmap.len(),
                        config.page_size
                    )));
                }
            }
        }

        write_at(&entry.file, start as u64, data)?;
        drop(pages);
        self.dirty.lock().insert(pointer.page_id);

        Ok(())
    }

    /// Get the file path for a page.
    fn page_path(&self, page_id: u32) -> PathBuf {
        self.base_path.join(format!("page_{:04}.bin", page_id))
    }

    /// Open a single page file and create its mmap.
    fn open_page(path: PathBuf, config: &StoreConfig) -> Result<PageEntry> {
        let file = OpenOptions::new().read(true).write(true).open(&path)?;
        let mut len = file.metadata()?.len();
        // A zero-length page is a crash artefact from a write whose extent
        // was never durable. Pages are fixed-size, so restoring the extent is
        // safe and keeps `ensure_page` from handing back a page with no mmap.
        if len == 0 {
            file.set_len(config.page_size as u64)?;
            file.sync_all()?;
            len = config.page_size as u64;
        }
        let mmap = Some(unsafe { MmapOptions::new().map(&file)? });
        Ok(PageEntry {
            file,
            mmap: RwLock::new(mmap),
            _len: len,
        })
    }
}

#[cfg(unix)]
fn write_at(file: &File, offset: u64, buf: &[u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.write_all_at(buf, offset)
}

#[cfg(not(unix))]
fn write_at(file: &File, offset: u64, buf: &[u8]) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom};
    let mut file = file;
    file.seek(SeekFrom::Start(offset))?;
    file.write_all(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn test_config() -> StoreConfig {
        StoreConfig {
            block_size: 128,
            page_size: 1024,
            compression: crate::types::PayloadCompression::None,
        }
    }

    #[test]
    fn test_create_and_write() {
        let dir = tempdir().unwrap();
        let config = test_config();
        let pages = Pages::create(dir.path(), &config).unwrap();
        pages.ensure_page(0, &config).unwrap();

        let data = b"hello world";
        let ptr = ValuePointer::new(0, 0, data.len() as u32);
        pages.write_value(&ptr, data, &config).unwrap();

        let got = pages.read_value(&ptr, &config).unwrap();
        assert_eq!(got, data);
    }

    #[test]
    fn test_multiple_pages() {
        let dir = tempdir().unwrap();
        let config = test_config();
        let pages = Pages::create(dir.path(), &config).unwrap();
        pages.ensure_page(0, &config).unwrap();
        pages.ensure_page(1, &config).unwrap();

        let data0 = b"page zero";
        let data1 = b"page one";
        let ptr0 = ValuePointer::new(0, 0, data0.len() as u32);
        let ptr1 = ValuePointer::new(1, 0, data1.len() as u32);

        pages.write_value(&ptr0, data0, &config).unwrap();
        pages.write_value(&ptr1, data1, &config).unwrap();

        assert_eq!(pages.read_value(&ptr0, &config).unwrap(), data0);
        assert_eq!(pages.read_value(&ptr1, &config).unwrap(), data1);
    }

    #[test]
    fn write_past_page_end_is_rejected_and_keeps_page_size() {
        let dir = tempdir().unwrap();
        let config = test_config(); // page_size = 1024
        let pages = Pages::create(dir.path(), &config).unwrap();
        pages.ensure_page(0, &config).unwrap();

        // Last block starts at 896; a 256-byte value would end at 1152 > 1024.
        let ptr = ValuePointer::new(0, 7, 256);
        let err = pages
            .write_value(&ptr, &[7u8; 256], &config)
            .expect_err("must reject");
        assert!(err.to_string().contains("out of bounds"), "{err}");

        let len = std::fs::metadata(dir.path().join("pages/page_0000.bin"))
            .unwrap()
            .len();
        assert_eq!(len, config.page_size as u64);
    }
}
