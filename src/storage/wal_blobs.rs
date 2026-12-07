//! Blob shards backing the reference-form WAL.
//!
//! The WAL no longer inlines full vectors and JSON payloads. At append time
//! each data-bearing record is encoded into a blob, fsynced, and the WAL
//! stores only an 8-byte-aligned reference. Shards are named after the WAL
//! segment whose records reference them, so checkpoint truncation removes a
//! shard together with its log segment instead of retaining every blob ever
//! written. A missing or corrupt blob is `CorruptData` — replay never silently
//! falls back to an old value.
//!
//! The files live beside the WAL segments so they are copied by the same
//! snapshot window and share the log's lifetime. An append that fails after
//! its blobs were fsynced leaves unreferenced bytes in the shard, which is
//! harmless: the next checkpoint drops the shard with its segment.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};

use crate::error::{Result, VectorSearchError};

/// Prefix of a blob shard file. The suffix is the owning WAL segment's
/// zero-padded first LSN, so lexical order is log order.
const BLOBS_PREFIX: &str = "blobs-";
const BLOBS_EXT: &str = ".bin";
const NAME_DIGITS: usize = 20;
/// Record alignment in bytes.
const ALIGN: u64 = 8;
/// Per-blob header: `[crc32c u32][length u32][version u64]`, then a `kind u8`.
const HEADER_LEN: usize = 4 + 4 + 8 + 1;

/// Kind of payload carried by a blob.
pub(crate) mod kind {
    pub const DENSE_UPSERT: u8 = 1;
    pub const VECTORS_UPSERT: u8 = 2;
    pub const NAMED_PATCH: u8 = 3;
    pub const PAYLOAD_SET: u8 = 4;
}

/// Reference to one blob, stored in the WAL record in place of inline data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct BlobRefSpec {
    /// First LSN of the WAL segment whose records own this blob shard.
    pub shard: u64,
    /// Byte offset of the blob record inside its shard.
    pub offset: u64,
    /// Length of the encoded payload (excludes header and padding).
    pub length: u32,
    /// CRC32C over header + payload.
    pub crc32c: u32,
    /// Version stamped into the blob header (the assigning LSN).
    pub version: u64,
    /// Payload kind, one of the constants in [`kind`].
    pub kind: u8,
}

/// One blob to append: its kind, version and encoded payload.
pub(crate) struct BlobInput {
    pub kind: u8,
    pub version: u64,
    pub payload: Vec<u8>,
}

fn aligned(len: usize) -> usize {
    (len.div_ceil(ALIGN as usize)) * ALIGN as usize
}

fn shard_path(dir: &Path, shard: u64) -> PathBuf {
    dir.join(format!("{BLOBS_PREFIX}{shard:0NAME_DIGITS$}{BLOBS_EXT}"))
}

/// Append-only blob store. Shards are opened on demand and keep a positional
/// append cursor derived from their own length; replay reads never disturb it.
pub(crate) struct WalBlobs {
    dir: PathBuf,
    files: parking_lot::Mutex<BTreeMap<u64, File>>,
}

impl WalBlobs {
    /// Open the shard directory. Empty is valid: the first append creates the
    /// shard it needs, after the WAL segment has been published.
    pub(crate) fn open_or_create(wal_dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(wal_dir)?;
        Ok(Self {
            dir: wal_dir.to_path_buf(),
            files: parking_lot::Mutex::new(BTreeMap::new()),
        })
    }

    fn open_shard(&self, shard: u64) -> Result<File> {
        let path = shard_path(&self.dir, shard);
        let existed = path.exists();
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)?;
        if !existed {
            File::open(&self.dir)?.sync_all()?;
        }
        Ok(file)
    }

    /// Append a batch of blobs to one shard with a single fsync.
    ///
    /// The caller invokes this while holding the WAL state lock, after the
    /// owning segment has been rolled and headed, and before any record that
    /// references these blobs is made durable.
    pub(crate) fn append_many(&self, shard: u64, inputs: &[BlobInput]) -> Result<Vec<BlobRefSpec>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let file = {
            let mut files = self.files.lock();
            if let Some(file) = files.get(&shard) {
                file.try_clone()?
            } else {
                let file = self.open_shard(shard)?;
                files.insert(shard, file.try_clone()?);
                file
            }
        };
        self.append_to(&file, shard, inputs)
    }

    fn cached(&self, shard: u64) -> Result<File> {
        if let Some(file) = self.files.lock().get(&shard) {
            return file.try_clone().map_err(Into::into);
        }
        let path = shard_path(&self.dir, shard);
        if !path.exists() {
            return Err(VectorSearchError::CorruptData(format!(
                "blob shard {shard} is missing"
            )));
        }
        let file = OpenOptions::new().read(true).write(true).open(&path)?;
        self.files.lock().insert(shard, file.try_clone()?);
        Ok(file)
    }

    fn append_to(&self, file: &File, shard: u64, inputs: &[BlobInput]) -> Result<Vec<BlobRefSpec>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        use std::os::unix::fs::FileExt;
        let mut end = file.metadata()?.len();
        let mut refs = Vec::with_capacity(inputs.len());
        let mut buf = Vec::new();
        for input in inputs {
            let payload = input.payload.as_slice();
            let mut framed = Vec::with_capacity(HEADER_LEN + aligned(payload.len()));
            framed.extend_from_slice(&[0u8; 4]);
            framed.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            framed.extend_from_slice(&input.version.to_le_bytes());
            framed.push(input.kind);
            framed.extend_from_slice(payload);
            while framed.len() % ALIGN as usize != 0 {
                framed.push(0);
            }
            let crc = crate::checksum::hash(&framed[4..]);
            framed[0..4].copy_from_slice(&crc.to_le_bytes());
            let offset = end;
            end += framed.len() as u64;
            buf.extend_from_slice(&framed);
            refs.push(BlobRefSpec {
                shard,
                offset,
                length: payload.len() as u32,
                crc32c: crc,
                version: input.version,
                kind: input.kind,
            });
        }
        let start = end - buf.len() as u64;
        file.write_all_at(&buf, start)?;
        // Steady-state shard growth only appends data; a data flush makes
        // the new bytes durable without paying for metadata sync per batch.
        file.sync_data()?;
        Ok(refs)
    }

    /// Read and verify a blob, returning its decoded payload.
    pub(crate) fn read(&self, reference: &BlobRefSpec) -> Result<Vec<u8>> {
        use std::os::unix::fs::FileExt;
        let file = self.cached(reference.shard)?;
        let mut head = [0u8; HEADER_LEN];
        file.read_exact_at(&mut head, reference.offset)
            .map_err(|_| {
                VectorSearchError::CorruptData(format!(
                    "blob shard {} at offset {} is missing or truncated",
                    reference.shard, reference.offset
                ))
            })?;
        let stored_crc = u32::from_le_bytes(head[0..4].try_into().unwrap());
        let length = u32::from_le_bytes(head[4..8].try_into().unwrap());
        let version = u64::from_le_bytes(head[8..16].try_into().unwrap());
        let kind = head[16];
        if length != reference.length || version != reference.version || kind != reference.kind {
            return Err(VectorSearchError::CorruptData(format!(
                "blob shard {} at offset {} has a mismatched header",
                reference.shard, reference.offset
            )));
        }
        let total = aligned(HEADER_LEN + length as usize) as u64;
        if reference.offset + total > file.metadata()?.len() {
            return Err(VectorSearchError::CorruptData(format!(
                "blob shard {} at offset {} is truncated",
                reference.shard, reference.offset
            )));
        }
        let mut framed = vec![0u8; total as usize];
        file.read_exact_at(&mut framed, reference.offset)
            .map_err(|_| {
                VectorSearchError::CorruptData(format!(
                    "blob shard {} at offset {} is unreadable",
                    reference.shard, reference.offset
                ))
            })?;
        if crate::checksum::hash(&framed[4..]) != stored_crc || stored_crc != reference.crc32c {
            return Err(VectorSearchError::CorruptData(format!(
                "blob shard {} at offset {} failed its checksum",
                reference.shard, reference.offset
            )));
        }
        Ok(framed[HEADER_LEN..HEADER_LEN + length as usize].to_vec())
    }

    /// Remove the shard owned by a truncated WAL segment.
    pub(crate) fn remove_shard(&self, shard: u64) -> Result<()> {
        self.files.lock().remove(&shard);
        let path = shard_path(&self.dir, shard);
        match std::fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e.into()),
        }
    }

    /// Remove every shard. Used only by the full wipe helper in tests.
    pub(crate) fn reset(&self) -> Result<()> {
        self.files.lock().clear();
        for entry in std::fs::read_dir(&self.dir)? {
            let path = entry?.path();
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.starts_with(BLOBS_PREFIX) && name.ends_with(BLOBS_EXT) {
                std::fs::remove_file(path)?;
            }
        }
        Ok(())
    }

    /// Total bytes held by live shards.
    pub(crate) fn len(&self) -> u64 {
        let mut total = 0u64;
        if let Ok(entries) = std::fs::read_dir(&self.dir) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name.starts_with(BLOBS_PREFIX) && name.ends_with(BLOBS_EXT) {
                    if let Ok(meta) = entry.metadata() {
                        total += meta.len();
                    }
                }
            }
        }
        total
    }
}
