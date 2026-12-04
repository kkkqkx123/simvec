//! Durable WAL acknowledge watermark (`wal/acked-lsn`).

use std::fs::File;
use std::io::Write;
use std::path::Path;

use super::segment::sync_dir;
use crate::error::Result;

/// Durable watermark: every transaction at or below this lsn is already
/// reflected in the collection's data files. It is written before covered
/// segments are unlinked, so a segment that reappears after a crash cannot
/// replay stale operations over newer data.
const ACK_FILE: &str = "acked-lsn";
const ACK_MAGIC: [u8; 4] = *b"SVAC";
const ACK_VERSION: u32 = 1;
const ACK_HEADER_LEN: usize = 28;
/// Persist the generation and replay watermark with a checksum and a
/// directory fsync. A torn or corrupt file reads as an unbound zero, which
/// is always safe: the generation manifest remains the replay authority.
pub(super) fn write_ack(dir: &Path, generation: u64, lsn: u64) -> Result<()> {
    let target = dir.join(ACK_FILE);
    let tmp = dir.join("acked-lsn.tmp");
    let mut bytes = Vec::with_capacity(ACK_HEADER_LEN);
    bytes.extend_from_slice(&ACK_MAGIC);
    bytes.extend_from_slice(&ACK_VERSION.to_le_bytes());
    bytes.extend_from_slice(&generation.to_le_bytes());
    bytes.extend_from_slice(&lsn.to_le_bytes());
    let mut checked = Vec::with_capacity(16);
    checked.extend_from_slice(&generation.to_le_bytes());
    checked.extend_from_slice(&lsn.to_le_bytes());
    bytes.extend_from_slice(&crate::checksum::hash(&checked).to_le_bytes());

    let mut file = File::create(&tmp)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(&tmp, &target)?;
    sync_dir(dir)
}

pub(super) fn read_ack(dir: &Path) -> (u64, u64) {
    let Ok(bytes) = std::fs::read(dir.join(ACK_FILE)) else {
        return (0, 0);
    };
    if bytes.len() != ACK_HEADER_LEN || bytes[0..4] != ACK_MAGIC {
        return (0, 0);
    }
    if u32::from_le_bytes(bytes[4..8].try_into().expect("ack version slice")) != ACK_VERSION {
        return (0, 0);
    }
    let generation_bytes: [u8; 8] = bytes[8..16].try_into().expect("ack generation slice");
    let lsn_bytes: [u8; 8] = bytes[16..24].try_into().expect("ack lsn slice");
    let expected = u32::from_le_bytes(bytes[24..28].try_into().expect("ack crc slice"));
    let mut checked = Vec::with_capacity(16);
    checked.extend_from_slice(&generation_bytes);
    checked.extend_from_slice(&lsn_bytes);
    if crate::checksum::hash(&checked) != expected {
        return (0, 0);
    }
    (
        u64::from_le_bytes(generation_bytes),
        u64::from_le_bytes(lsn_bytes),
    )
}
