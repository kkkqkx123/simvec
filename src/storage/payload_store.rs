//! Gridstore-style payload storage engine.
//!
//! Block-based payload storage supporting in-place updates: a block allocator
//! reuses freed space instead of appending, so superseded payloads never need
//! tombstone-driven compaction.
//!
//! # On-disk layout
//!
//! ```text
//! payloads_store/
//! ├── config.json     — StoreConfig (block_size, page_size)
//! ├── tracker.bin     — slot → ValuePointer mapping
//! ├── tracker.journal.bin — changes since the last tracker.bin publication
//! ├── bitmask.bin     — block usage bitmap (1 = used, 0 = free)
//! ├── page_0000.bin   — 32 MB data page (256K × 128 B blocks)
//! ├── page_0001.bin
//! └── ...
//! ```
//!
//! Each payload is stored as `[u32 crc32][u8 codec][data]` across one or
//! more contiguous blocks within a page. The CRC covers the codec and the
//! encoded bytes, so a length-valid but overwritten page cannot be served as
//! a different payload. The tracker provides direct O(1) slot → pointer
//! lookup, and the bitmask enables fast free-space allocation without
//! scanning.
//!
//! All on-disk state is derived: the collection WAL carries every payload
//! write durably before it is applied, so replay can rebuild tracker, bitmask
//! and pages after any crash. `put` therefore updates memory and page files
//! without fsync, and [`PayloadStore::checkpoint`] batches the persistence of
//! the derived files.

mod bitmask;
mod pages;
mod tracker;

use std::path::{Path, PathBuf};

pub use bitmask::MmapBitmask;
pub use pages::Pages;
pub use tracker::{Tracker, ValuePointer};

use crate::error::{Result, VectorSearchError};
use crate::types::Payload;

/// Magic bytes for the tracker file.
const TRACKER_MAGIC: [u8; 4] = *b"VPTR";

/// Magic bytes for the bitmask file.
const BITMASK_MAGIC: [u8; 4] = *b"VBMP";

/// CRC prefix stored in front of every payload blob in a data page.
const PAYLOAD_CRC_LEN: usize = 4;
/// Codec byte stored after the CRC: 0 = raw JSON, 1 = LZ4.
const PAYLOAD_CODEC_LEN: usize = 1;
/// Full header for newly written values: `[crc32][codec]`.
const PAYLOAD_HEADER_LEN: usize = PAYLOAD_CRC_LEN + PAYLOAD_CODEC_LEN;
/// Codec markers. Every page value carries one; anything else is damage.
const CODEC_NONE: u8 = 0;
const CODEC_LZ4: u8 = 1;

/// Default block size: 128 bytes.
pub const DEFAULT_BLOCK_SIZE: usize = 128;

/// Default page size: 32 MiB (256K blocks of 128 B each).
pub const DEFAULT_PAGE_SIZE: usize = 32 * 1024 * 1024;

/// Configuration for the payload store.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StoreConfig {
    /// Size of each block in bytes. Payloads are allocated in multiples of
    /// this granularity.
    pub block_size: usize,
    /// Size of each data page in bytes. Must be a multiple of `block_size`.
    pub page_size: usize,
    /// Compression for newly written values. Stored per value as a codec
    /// byte, so changing it never invalidates existing pages.
    #[serde(default)]
    pub compression: crate::types::PayloadCompression,
}

impl Default for StoreConfig {
    fn default() -> Self {
        Self {
            block_size: DEFAULT_BLOCK_SIZE,
            page_size: DEFAULT_PAGE_SIZE,
            compression: crate::types::PayloadCompression::None,
        }
    }
}

/// Encode JSON bytes as a page value: `[crc32][codec][data]`.
/// The CRC covers codec plus data, so a torn page fails before decoding.
fn encode_payload_value(json: &[u8], codec: crate::types::PayloadCompression) -> Vec<u8> {
    use crate::types::PayloadCompression as C;
    let (marker, data) = match codec {
        C::None => (CODEC_NONE, json.to_vec()),
        C::Lz4 => (CODEC_LZ4, lz4_flex::compress_prepend_size(json)),
    };
    let mut framed = Vec::with_capacity(PAYLOAD_CODEC_LEN + data.len());
    framed.push(marker);
    framed.extend_from_slice(&data);
    let crc = crate::checksum::hash(&framed);
    let mut out = Vec::with_capacity(PAYLOAD_HEADER_LEN + data.len());
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&framed);
    out
}

/// Decode a page value to raw JSON bytes. Both the codec byte and the
/// encoded bytes are covered by the CRC checked here.
fn decode_payload_json(stored: &[u8]) -> Result<Vec<u8>> {
    if stored.len() < PAYLOAD_HEADER_LEN {
        return Err(VectorSearchError::CorruptData(
            "payload blob is shorter than its header".to_string(),
        ));
    }
    let (crc_bytes, body) = stored.split_at(PAYLOAD_CRC_LEN);
    let expected = u32::from_le_bytes(crc_bytes.try_into().expect("crc slice"));
    if crate::checksum::hash(body) != expected {
        return Err(VectorSearchError::CorruptData(
            "payload blob failed its checksum".to_string(),
        ));
    }
    let (codec, data) = body.split_first().expect("header length checked");
    match *codec {
        CODEC_NONE => Ok(data.to_vec()),
        CODEC_LZ4 => lz4_flex::decompress_size_prepended(data)
            .map_err(|e| VectorSearchError::CorruptData(format!("payload lz4 decode failed: {e}"))),
        other => Err(VectorSearchError::CorruptData(format!(
            "payload blob has unsupported codec {other}"
        ))),
    }
}

impl StoreConfig {
    /// Number of blocks per page.
    pub fn blocks_per_page(&self) -> usize {
        self.page_size / self.block_size
    }

    fn validate(&self) -> Result<()> {
        if self.block_size == 0 {
            return Err(VectorSearchError::CorruptData(
                "block_size must be > 0".into(),
            ));
        }
        if self.page_size == 0 {
            return Err(VectorSearchError::CorruptData(
                "page_size must be > 0".into(),
            ));
        }
        if !self.page_size.is_multiple_of(self.block_size) {
            return Err(VectorSearchError::CorruptData(format!(
                "page_size ({}) must be a multiple of block_size ({})",
                self.page_size, self.block_size,
            )));
        }
        Ok(())
    }
}

/// Gridstore-style payload storage.
///
/// Manages a set of mmap-backed data pages, a tracker for direct slot→pointer
/// lookup, and a bitmask for free-space management. All mutation goes through
/// `parking_lot::RwLock` on the inner components; readers use mmap snapshots.
///
/// Durability model: the WAL is the authoritative log and carries the full
/// payload of every write, so `put` touches memory and page files only.
/// [`PayloadStore::checkpoint`] persists the tracker and bitmask and flushes
/// the dirty pages; it runs at WAL checkpoints, capacity changes and
/// compaction, never per point. Reads always consult the in-memory tracker,
/// so a stale on-disk copy never affects correctness — only replay time.
pub struct PayloadStore {
    base_path: PathBuf,
    config: StoreConfig,
    tracker: parking_lot::RwLock<Tracker>,
    bitmask: parking_lot::RwLock<MmapBitmask>,
    pages: parking_lot::RwLock<Pages>,
    /// Retired `(page_id, block_offset, length)` spans waiting for the next
    /// checkpoint. Drained after the tracker is saved, so a crash always
    /// leaves the new pointers durable (or journaled) before the old blocks
    /// become reusable — and a stale on-disk bitmask still marks them used,
    /// which the open-time rebuild treats as harmless orphaned bytes.
    ///
    /// Copy-on-write: overwriting a slot allocates fresh blocks instead of
    /// freeing the old ones in place, so published page bytes stay immutable
    /// between checkpoints. That immutability is what lets a later
    /// compaction stage reuse clean segments byte-for-byte.
    pending_free: parking_lot::Mutex<Vec<(u32, u32, u32)>>,
}

impl PayloadStore {
    /// Create a new payload store at `path`.
    pub fn create(path: &Path, config: StoreConfig) -> Result<Self> {
        config.validate()?;
        std::fs::create_dir_all(path)?;

        let tracker = Tracker::create(path, &config)?;
        let bitmask = MmapBitmask::create(path, &config)?;
        let pages = Pages::create(path, &config)?;

        // Persist config.
        let config_path = path.join("config.json");
        let config_json = serde_json::to_string_pretty(&config)
            .map_err(|e| VectorSearchError::CorruptData(format!("config serialize: {e}")))?;
        std::fs::write(&config_path, config_json)?;

        Ok(Self {
            base_path: path.to_path_buf(),
            config,
            tracker: parking_lot::RwLock::new(tracker),
            bitmask: parking_lot::RwLock::new(bitmask),
            pages: parking_lot::RwLock::new(pages),
            pending_free: parking_lot::Mutex::new(Vec::new()),
        })
    }

    /// Open an existing payload store at `path`, rebuilding it from the WAL
    /// when no generation has checkpointed yet.
    ///
    /// Before the first checkpoint every payload in the store is also in the
    /// log, so a derived file that cannot be opened is disposable: replacing
    /// it with an empty store lets WAL replay reconstruct every pointer. Once
    /// a generation has published an lsn the log may no longer carry those
    /// bytes, so the same damage stays `CorruptData`.
    pub fn open_with_repair(path: &Path, replay_floor: u64, config: StoreConfig) -> Result<Self> {
        if replay_floor > 0 {
            return Self::open_at(path, config, replay_floor);
        }
        match Self::open(path) {
            Ok(store) => Ok(store),
            Err(err) if replay_floor == 0 => {
                tracing::warn!(
                    error = %err,
                    path = %path.display(),
                    "rebuilding uncheckpointed payload store from the WAL"
                );
                if path.exists() {
                    std::fs::remove_dir_all(path)?;
                }
                Self::create(path, config)
            }
            Err(err) => Err(err),
        }
    }

    /// Open an existing payload store at `path`.
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_inner(path, None)
    }

    fn open_at(path: &Path, _config: StoreConfig, replay_floor: u64) -> Result<Self> {
        Self::open_inner(path, Some(replay_floor))
    }

    fn open_inner(path: &Path, replay_floor: Option<u64>) -> Result<Self> {
        let config_path = path.join("config.json");
        let config_json = std::fs::read_to_string(&config_path)
            .map_err(|e| VectorSearchError::CorruptData(format!("cannot read config.json: {e}")))?;
        let config: StoreConfig = serde_json::from_str(&config_json).map_err(|e| {
            VectorSearchError::CorruptData(format!("cannot parse config.json: {e}"))
        })?;
        config.validate()?;

        let tracker = match replay_floor {
            Some(floor) => Tracker::open_at_floor(path, &config, floor)?,
            None => Tracker::open(path, &config)?,
        };
        let pages = Pages::open(path, &config)?;
        // Unlike the in-memory tracker, on-disk pointers have no WAL attached
        // at this point: if a checkpoint already truncated the log, a pointer
        // into a missing page can never be repaired. Fail the open instead of
        // serving a payload that silently reads as empty.
        for (slot, pointer) in tracker.entries() {
            pages
                .validate_pointer(&pointer, &config)
                .map_err(|e| VectorSearchError::CorruptData(format!("slot {slot}: {e}")))?;
            if pointer.is_empty() {
                continue;
            }
            let stored = pages.read_value(&pointer, &config)?;
            // CRC plus codec framing is validated here; JSON parsing waits
            // for reads so a damaged page fails open instead of serving.
            decode_payload_json(&stored)
                .map_err(|e| VectorSearchError::CorruptData(format!("slot {slot}: {e}")))?;
        }

        // The tracker (including its journal) is the authority for which
        // blocks are live; a damaged or stale bitmap is rebuilt from it
        // instead of failing the open or handing out an aliased block.
        let bitmask =
            MmapBitmask::open_or_rebuild(path, &config, tracker.entries().map(|(_, p)| p))?;

        Ok(Self {
            base_path: path.to_path_buf(),
            config,
            tracker: parking_lot::RwLock::new(tracker),
            bitmask: parking_lot::RwLock::new(bitmask),
            pages: parking_lot::RwLock::new(pages),
            pending_free: parking_lot::Mutex::new(Vec::new()),
        })
    }

    /// Read the payload for a slot.
    pub fn get(&self, slot: u32) -> Result<Option<Payload>> {
        let pointer = {
            let tracker = self.tracker.read();
            match tracker.get(slot) {
                Some(ptr) => ptr,
                None => return Ok(None),
            }
        };
        if pointer.is_empty() {
            return Ok(None);
        }
        let pages = self.pages.read();
        let stored = pages.read_value(&pointer, &self.config)?;
        if stored.is_empty() {
            return Ok(None);
        }
        let json = decode_payload_json(&stored).map_err(|e| {
            VectorSearchError::CorruptData(format!("payload blob at slot {slot}: {e}"))
        })?;
        let payload: Payload = serde_json::from_slice(&json).map_err(|e| {
            VectorSearchError::CorruptData(format!("bad payload blob at slot {slot}: {e}"))
        })?;
        Ok(Some(payload))
    }

    /// Write or overwrite the payload for a slot (full replace).
    ///
    /// Allocates new blocks, writes the data, and updates the tracker and
    /// bitmask in memory. Nothing is fsynced here: the owning WAL transaction
    /// already carries this payload durably, and
    /// [`PayloadStore::checkpoint`] persists the derived state in batch.
    ///
    /// The page map is only ever taken for reading here: `ensure_page` and
    /// `write_value` serialize their own mutations through the inner page map,
    /// so a payload write never blocks a reader inspecting another page.
    pub fn put(&self, slot: u32, payload: Option<&Payload>) -> Result<()> {
        self.put_at(slot, payload, 0)
    }

    /// Reject a JSON value whose encoded representation cannot fit one page.
    /// The check uses the configured codec because LZ4 framing can make an
    /// incompressible value larger than the raw JSON.
    pub(super) fn validate_json_bytes(&self, json: &[u8]) -> Result<()> {
        let encoded_len = encode_payload_value(json, self.config.compression).len();
        if encoded_len > self.config.page_size {
            return Err(VectorSearchError::InvalidConfig(format!(
                "encoded payload of {} bytes exceeds the {} byte payload page",
                encoded_len, self.config.page_size
            )));
        }
        Ok(())
    }

    pub(super) fn put_at(&self, slot: u32, payload: Option<&Payload>, lsn: u64) -> Result<()> {
        let stored = match payload {
            Some(p) => {
                let bytes = serde_json::to_vec(p)?;
                encode_payload_value(&bytes, self.config.compression)
            }
            None => Vec::new(),
        };

        // Validate the size before touching any allocation state: failing after
        // the old blocks were freed would leave the tracker pointing at blocks
        // the allocator may hand out again.
        if stored.len() > self.config.page_size {
            return Err(VectorSearchError::InvalidConfig(format!(
                "payload of {} bytes exceeds the {} byte payload page",
                stored.len().saturating_sub(PAYLOAD_HEADER_LEN),
                self.config.page_size.saturating_sub(PAYLOAD_HEADER_LEN)
            )));
        }

        let mut tracker = self.tracker.write();
        let bitmask = self.bitmask.write();

        // Retire old blocks instead of freeing them in place: the new value
        // lands in freshly allocated blocks below, so the published page
        // bytes stay immutable until the next checkpoint drains this list
        // (after the new pointers are saved). See `checkpoint`.
        if let Some(old_ptr) = tracker.get(slot) {
            if !old_ptr.is_empty() {
                self.pending_free.lock().push((
                    old_ptr.page_id,
                    old_ptr.block_offset,
                    old_ptr.length,
                ));
            }
        }

        if stored.is_empty() {
            tracker.set_and_record(&self.base_path, slot, ValuePointer::empty(), lsn)?;
            return Ok(());
        }

        // Allocate contiguous blocks.
        let blocks_needed = self.blocks_needed(stored.len());
        let (page_id, block_offset) = bitmask.allocate(blocks_needed, &self.config)?;

        let pages = self.pages.read();
        // Ensure the page exists.
        pages.ensure_page(page_id as usize, &self.config)?;

        // Write data to pages.
        let pointer = ValuePointer::new(page_id, block_offset, stored.len() as u32);
        pages.write_value(&pointer, &stored, &self.config)?;

        // The full table is still published only at checkpoint; the journal
        // records this change so a later open can recover it without waiting
        // for WAL replay to touch the slot again.
        tracker.set_and_record(&self.base_path, slot, pointer, lsn)?;

        Ok(())
    }

    /// Test-only: publish the in-memory pointer table without a checkpoint.
    /// Used to exercise the pre-checkpoint rebuild window.
    #[cfg(test)]
    pub(crate) fn persist_tracker_for_test(&self) -> Result<()> {
        self.tracker.read().save(&self.base_path, &self.config)
    }

    /// Persist all derived state: the block bitmask, the slot→pointer tracker
    /// and every page written since the last checkpoint. Runs at WAL
    /// checkpoint time, collection close and compaction commit — never inside
    /// the per-point write path.
    pub fn checkpoint(&self) -> Result<()> {
        let pages_dirty = {
            let pages = self.pages.read();
            pages.sync()?
        };
        // New pointers go durable before the blocks they replaced become
        // reusable: a crash between the tracker save and the bitmask persist
        // leaves a stale bitmask that still marks the old blocks used (open
        // rebuilds around the live pointers) instead of aliasing live data.
        let tracker = self.tracker.read();
        tracker.save(&self.base_path, &self.config)?;
        drop(tracker);
        {
            let retired: Vec<(u32, u32, u32)> = self.pending_free.lock().drain(..).collect();
            if !retired.is_empty() {
                let bitmask = self.bitmask.write();
                for (page_id, block_offset, length) in retired {
                    bitmask.free_blocks(
                        page_id as usize,
                        block_offset as usize,
                        length,
                        &self.config,
                    );
                }
            }
        }
        {
            let bitmask = self.bitmask.read();
            bitmask.persist()?;
        }
        if pages_dirty > 0 {
            tracing::debug!(pages = pages_dirty, "payload store checkpoint");
        }
        Ok(())
    }

    pub(super) fn delete_keys_at(&self, slot: u32, keys: &[&str], lsn: u64) -> Result<()> {
        let mut current = match self.get(slot)? {
            Some(p) => p,
            None => return Ok(()),
        };
        for key in keys {
            current.remove(*key);
        }
        self.put_at(slot, Some(&current), lsn)
    }

    /// Merge a partial payload into a slot's payload (merge semantics):
    /// keys present in `partial` overwrite their previous values while all
    /// other keys are preserved. Creates the payload if the slot has none.
    ///
    /// A single-field write (`set_field`) is expressed as a one-entry merge;
    /// block allocation always follows the write-to-new model, so no
    /// compaction is needed to reclaim superseded blobs.
    pub(super) fn merge_at<I>(&self, slot: u32, partial: I, lsn: u64) -> Result<()>
    where
        I: IntoIterator<Item = (String, serde_json::Value)>,
    {
        let mut merged = self.get(slot)?.unwrap_or_default();
        for (key, value) in partial {
            merged.insert(key, value);
        }
        self.put_at(slot, Some(&merged), lsn)
    }

    /// Number of blocks needed for a given byte length.
    fn blocks_needed(&self, len: usize) -> u32 {
        len.div_ceil(self.config.block_size) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn temp_store() -> (PayloadStore, tempfile::TempDir) {
        let dir = tempfile::tempdir().expect("tempdir");
        let store =
            PayloadStore::create(dir.path(), StoreConfig::default()).expect("create payload store");
        (store, dir)
    }

    fn payload(kv: &[(&str, serde_json::Value)]) -> Payload {
        kv.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
    }

    #[test]
    fn test_put_and_get() {
        let (store, _dir) = temp_store();
        let p = payload(&[("color", json!("red")), ("size", json!(42))]);
        store.put(0, Some(&p)).unwrap();
        let got = store.get(0).unwrap().unwrap();
        assert_eq!(got.get("color"), Some(&json!("red")));
        assert_eq!(got.get("size"), Some(&json!(42)));
    }

    #[test]
    fn test_overwrite() {
        let (store, _dir) = temp_store();
        store.put(0, Some(&payload(&[("a", json!(1))]))).unwrap();
        store.put(0, Some(&payload(&[("b", json!(2))]))).unwrap();
        let got = store.get(0).unwrap().unwrap();
        assert!(!got.contains_key("a"));
        assert_eq!(got.get("b"), Some(&json!(2)));
    }

    #[test]
    fn test_delete_slot() {
        let (store, _dir) = temp_store();
        store.put(0, Some(&payload(&[("x", json!(1))]))).unwrap();
        store.put(0, None).unwrap();
        assert!(store.get(0).unwrap().is_none());
    }

    #[test]
    fn test_delete_keys() {
        let (store, _dir) = temp_store();
        store
            .put(
                0,
                Some(&payload(&[
                    ("a", json!(1)),
                    ("b", json!(2)),
                    ("c", json!(3)),
                ])),
            )
            .unwrap();
        store.delete_keys_at(0, &["b", "c"], 0).unwrap();
        let got = store.get(0).unwrap().unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got.get("a"), Some(&json!(1)));
    }

    #[test]
    fn test_multiple_slots() {
        let (store, _dir) = temp_store();
        for i in 0..100u32 {
            store.put(i, Some(&payload(&[("id", json!(i))]))).unwrap();
        }
        for i in 0..100u32 {
            let got = store.get(i).unwrap().unwrap();
            assert_eq!(got.get("id"), Some(&json!(i)));
        }
    }

    #[test]
    fn test_large_payload() {
        let (store, _dir) = temp_store();
        let big_value = "x".repeat(10_000);
        store
            .put(0, Some(&payload(&[("data", json!(big_value.clone()))])))
            .unwrap();
        let got = store.get(0).unwrap().unwrap();
        assert_eq!(got.get("data").unwrap().as_str().unwrap(), &big_value);
    }

    #[test]
    fn test_merge_creates_and_updates() {
        let (store, _dir) = temp_store();
        // A merge on an empty slot creates the payload.
        store.merge_at(0, [("a".to_string(), json!(1))], 0).unwrap();
        assert_eq!(store.get(0).unwrap().unwrap().get("a"), Some(&json!(1)));
        // Merging preserves the other keys and overwrites only given ones.
        store
            .merge_at(
                0,
                [
                    ("b".to_string(), json!("x")),
                    ("a".to_string(), json!(true)),
                ],
                0,
            )
            .unwrap();
        let got = store.get(0).unwrap().unwrap();
        assert_eq!(got.get("a"), Some(&json!(true)));
        assert_eq!(got.get("b"), Some(&json!("x")));
    }

    #[test]
    fn test_put_leaves_tracker_on_disk_stale_until_checkpoint() {
        let dir = tempfile::tempdir().expect("tempdir");
        {
            let store = PayloadStore::create(dir.path(), StoreConfig::default()).expect("create");
            // A burst of writes must not rewrite the whole pointer table per
            // point (the quadratic behavior that used to stall the engine).
            for i in 0..200u32 {
                store.put(i, Some(&payload(&[("id", json!(i))]))).unwrap();
            }
            // On-disk tracker is untouched: replay from WAL is the recovery
            // path, so per-point persistence is unnecessary.
            let persisted =
                Tracker::open_base(dir.path(), &store.config).expect("open persisted tracker");
            assert!(persisted.get(199).is_none());
            // The journal carries the same changes without rewriting the
            // whole pointer table on every write.
            let recovered = Tracker::open(dir.path(), &store.config).expect("replay journal");
            assert!(recovered.get(199).is_some());

            store.checkpoint().unwrap();
            let persisted =
                Tracker::open_base(dir.path(), &store.config).expect("open persisted tracker");
            assert_eq!(
                persisted.get(199).expect("slot 199 persisted"),
                store.tracker.read().get(199).expect("slot 199 in memory"),
            );
            let journal = dir.path().join("tracker.journal.bin");
            let journal_len = std::fs::metadata(&journal).map(|m| m.len()).unwrap();
            assert_eq!(journal_len, 0, "checkpoint must clear the journal");
        }
        {
            let store = PayloadStore::open(dir.path()).expect("open");
            for i in 0..200u32 {
                let got = store.get(i).unwrap().unwrap();
                assert_eq!(got.get("id"), Some(&json!(i)));
            }
        }
    }

    #[test]
    fn test_put_then_checkpoint_survives_reopen() {
        let dir = tempfile::tempdir().expect("tempdir");
        const SLOTS: u32 = 64;
        {
            let store = PayloadStore::create(dir.path(), StoreConfig::default()).expect("create");
            for i in 0..SLOTS {
                store.put(i, Some(&payload(&[("id", json!(i))]))).unwrap();
            }
            store.checkpoint().unwrap();
        }
        {
            // The checkpoint persists the data pages and the pointer table, so
            // reopening the store on its own still yields every write.
            let store = PayloadStore::open(dir.path()).expect("open");
            for i in 0..SLOTS {
                let got = store
                    .get(i)
                    .unwrap()
                    .unwrap_or_else(|| panic!("slot {i} lost"));
                assert_eq!(got.get("id"), Some(&json!(i)));
            }
        }
    }

    #[test]
    fn test_payload_checksum_detects_bit_rot() {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = StoreConfig::default();
        let pointer;
        {
            let store = PayloadStore::create(dir.path(), config.clone()).expect("create");
            store.put(0, Some(&payload(&[("x", json!(1))]))).unwrap();
            store.checkpoint().unwrap();
            pointer = store.tracker.read().get(0).unwrap();
        }
        let page = dir
            .path()
            .join("pages")
            .join(format!("page_{:04}.bin", pointer.page_id));
        let mut bytes = std::fs::read(&page).unwrap();
        let offset = pointer.block_offset as usize * config.block_size + PAYLOAD_HEADER_LEN;
        bytes[offset] ^= 0x01;
        std::fs::write(&page, bytes).unwrap();

        let err = PayloadStore::open(dir.path())
            .err()
            .expect("corrupt payload store must fail to open");
        assert!(
            err.to_string().contains("checksum"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_checkpoint_persists_overwrite_and_delete() {
        let dir = tempfile::tempdir().expect("tempdir");
        {
            let store = PayloadStore::create(dir.path(), StoreConfig::default()).expect("create");
            for i in 0..8u32 {
                store.put(i, Some(&payload(&[("id", json!(i))]))).unwrap();
            }
            store.checkpoint().unwrap();
            // Overwrite one slot, free another, then persist the new state.
            store
                .put(0, Some(&payload(&[("id", json!("zero"))])))
                .unwrap();
            store.put(3, None).unwrap();
            store.checkpoint().unwrap();
        }
        {
            let store = PayloadStore::open(dir.path()).expect("open");
            assert_eq!(
                store.get(0).unwrap().unwrap().get("id"),
                Some(&json!("zero"))
            );
            assert!(store.get(3).unwrap().is_none(), "freed slot stays free");
            // The bitmask persisted at the checkpoint made those blocks
            // reusable after reopen.
            store
                .put(3, Some(&payload(&[("id", json!("three"))])))
                .unwrap();
            assert_eq!(
                store.get(3).unwrap().unwrap().get("id"),
                Some(&json!("three"))
            );
        }
    }

    #[test]
    fn test_reopen() {
        let dir = tempfile::tempdir().expect("tempdir");
        {
            let store = PayloadStore::create(dir.path(), StoreConfig::default()).expect("create");
            store.put(0, Some(&payload(&[("x", json!(1))]))).unwrap();
            store.put(1, Some(&payload(&[("y", json!(2))]))).unwrap();
            store.checkpoint().unwrap();
        }
        {
            let store = PayloadStore::open(dir.path()).expect("open");
            assert_eq!(store.get(0).unwrap().unwrap().get("x"), Some(&json!(1)));
            assert_eq!(store.get(1).unwrap().unwrap().get("y"), Some(&json!(2)));
        }
    }

    #[test]
    fn test_reuse_freed_blocks() {
        let (store, _dir) = temp_store();
        // Write to slot 0, delete, write to slot 1 — slot 1 should reuse freed blocks.
        store.put(0, Some(&payload(&[("a", json!(1))]))).unwrap();
        store.put(0, None).unwrap();
        store.put(1, Some(&payload(&[("b", json!(2))]))).unwrap();
        assert_eq!(store.get(1).unwrap().unwrap().get("b"), Some(&json!(2)));
    }

    #[test]
    fn test_lz4_round_trip_and_reopen() {
        use crate::types::PayloadCompression as C;
        let dir = tempfile::tempdir().expect("tempdir");
        let config = StoreConfig {
            compression: C::Lz4,
            ..StoreConfig::default()
        };
        let big = "x".repeat(4_000);
        let value = payload(&[("data", json!(big.clone())), ("n", json!(7))]);
        {
            let store = PayloadStore::create(dir.path(), config.clone()).expect("create");
            store.put(0, Some(&value)).unwrap();
            store.put(1, Some(&payload(&[("k", json!("v"))]))).unwrap();
            store.checkpoint().unwrap();
            // The codec byte is present and the CRC covers it.
            let pointer = store.tracker.read().get(0).unwrap();
            let raw = store
                .pages
                .read()
                .read_value(&pointer, &store.config)
                .unwrap();
            assert_eq!(raw[4], CODEC_LZ4, "lz4 values carry the codec byte");
        }
        {
            let store = PayloadStore::open(dir.path()).expect("open");
            let got = store.get(0).unwrap().unwrap();
            assert_eq!(got.get("data").unwrap().as_str().unwrap(), &big);
            assert_eq!(got.get("n"), Some(&json!(7)));
        }
    }

    #[test]
    fn test_missing_codec_is_rejected() {
        let json = serde_json::to_vec(&payload(&[("legacy", json!(true))])).unwrap();
        let mut blob = Vec::with_capacity(PAYLOAD_CRC_LEN + json.len());
        blob.extend_from_slice(&crate::checksum::hash(&json).to_le_bytes());
        blob.extend_from_slice(&json);
        assert!(decode_payload_json(&blob).is_err());
    }

    #[test]
    fn test_codec_bit_rot_is_rejected_before_decode() {
        let json = serde_json::to_vec(&payload(&[("x", json!(1))])).unwrap();
        let mut framed = encode_payload_value(&json, crate::types::PayloadCompression::None);
        // Flip a JSON byte; the CRC over codec+data must fail first.
        let last = framed.len() - 1;
        framed[last] ^= 0x01;
        assert!(decode_payload_json(&framed).is_err());
    }
}

#[cfg(test)]
mod cow_tests {
    use super::*;
    use serde_json::json;

    fn tiny() -> Payload {
        [("k".to_string(), json!("v"))].into_iter().collect()
    }

    #[test]
    fn test_cow_defers_reuse_until_checkpoint() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Tiny pages: 4 blocks of 64 bytes, so block reuse is observable.
        let config = StoreConfig {
            block_size: 64,
            page_size: 256,
            ..StoreConfig::default()
        };
        let store = PayloadStore::create(dir.path(), config).expect("create");
        let p = tiny();
        store.put(0, Some(&p)).unwrap();
        assert_eq!(store.bitmask.read().used_blocks(), 1);
        // Three overwrites without a checkpoint: each allocates fresh blocks
        // and none of the retired spans is reused in place.
        store.put(0, Some(&p)).unwrap();
        store.put(0, Some(&p)).unwrap();
        store.put(0, Some(&p)).unwrap();
        assert_eq!(store.pending_free.lock().len(), 3);
        assert_eq!(store.bitmask.read().used_blocks(), 4);
        // The checkpoint drains the retired spans back into the allocator.
        store.checkpoint().unwrap();
        assert!(store.pending_free.lock().is_empty());
        assert_eq!(store.bitmask.read().used_blocks(), 1);
        assert_eq!(
            store.get(0).unwrap().unwrap().get("k"),
            Some(&json!("v"))
        );
    }

    #[test]
    fn test_cow_crash_between_tracker_and_bitmask_heals() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store =
            PayloadStore::create(dir.path(), StoreConfig::default()).expect("create");
        let p = tiny();
        store.put(0, Some(&p)).unwrap();
        store.put(0, Some(&p)).unwrap();
        // Crash window: pages synced and tracker saved, but the retired
        // blocks never drained and the bitmask never persisted.
        store.pages.read().sync().unwrap();
        store
            .tracker
            .read()
            .save(&store.base_path, &store.config)
            .unwrap();
        drop(store);
        let reopened = PayloadStore::open(dir.path()).expect("open");
        // The live pointer validates; the retired span heals to free instead
        // of aliasing live data.
        assert_eq!(
            reopened.get(0).unwrap().unwrap().get("k"),
            Some(&json!("v"))
        );
        assert_eq!(reopened.bitmask.read().used_blocks(), 1);
    }
}
