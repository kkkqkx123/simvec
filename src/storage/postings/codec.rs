//! Posting record codec: weight encoding, block indexing and delta bitpacking.

use std::fs::File;

use serde::{Deserialize, Serialize};

use super::BLOCK_SIZE;
use crate::error::{Result, VectorSearchError};
use crate::types::VectorDataType;

// Test-only counter of posting-record body decodes. Used by the K-1 cold-open
// test to assert that mapping an `Mmap` dictionary does not read bucket bodies.
#[cfg(test)]
thread_local! {
    /// Test-only counter of posting-record body decodes on this thread. Used
    /// by the K-1 cold-open test to assert that mapping an `Mmap` dictionary
    /// does not read bucket bodies. Thread-local (not a process-wide atomic)
    /// so concurrently running tests cannot pollute each other's counts: every
    /// open/decode in that test is synchronous on the test thread.
    pub(super) static BODY_READS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
/// Affine parameters for `Uint8` posting weights: `value = (q - zero_point) * scale`.
///
/// Mirrors [`crate::distance::dtype::QuantParams`] for dense typed vectors. A
/// sparse space that declares `datatype: uint8` persists these params in
/// `spaces.json`; every posting of that space is encoded/decoded through the
/// same affine map, so the error bound (half a quantum, `scale / 2`) is
/// derivable from the space's configuration rather than a hidden constant.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WeightParams {
    pub scale: f32,
    pub zero_point: f32,
}

impl Default for WeightParams {
    fn default() -> Self {
        Self {
            scale: 1.0,
            zero_point: 0.0,
        }
    }
}

impl From<crate::types::SparseDtypeParams> for WeightParams {
    fn from(params: crate::types::SparseDtypeParams) -> Self {
        Self {
            scale: params.scale,
            zero_point: params.zero_point,
        }
    }
}

/// Weight encoding stored in a record header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum WeightEncoding {
    #[default]
    F32,
    F16,
    /// One-byte weights for a sparse space that explicitly declares
    /// `datatype: uint8`. Mirrors Qdrant's `Weight for u8`: the value is
    /// truncated to a byte, so the space is "declared-lossy" — a space that
    /// does not declare uint8 is never quantised silently.
    Uint8,
}

impl WeightEncoding {
    pub(super) fn from_datatype(dtype: VectorDataType) -> Self {
        match dtype {
            VectorDataType::F16 => Self::F16,
            VectorDataType::Uint8 => Self::Uint8,
            _ => Self::F32,
        }
    }

    pub(super) fn from_tag(tag: u8) -> Result<Self> {
        match tag {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Uint8),
            other => Err(VectorSearchError::CorruptData(format!(
                "unknown posting weight encoding {other}"
            ))),
        }
    }

    pub(super) fn tag(self) -> u8 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Uint8 => 2,
        }
    }

    pub(super) fn size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Uint8 => 1,
        }
    }

    /// Encode one weight. Only `Uint8` uses `params`; F32/F16 are lossless
    /// (F16 to its own precision) and ignore the affine map.
    pub(super) fn encode_weight(self, value: f32, params: &WeightParams, out: &mut Vec<u8>) {
        match self {
            Self::F32 => out.extend_from_slice(&value.to_le_bytes()),
            Self::F16 => {
                out.extend_from_slice(&crate::distance::dtype::f32_to_f16(value).to_le_bytes())
            }
            Self::Uint8 => {
                // Affine quantisation: q = round(value / scale + zero_point),
                // clamped to a byte. `value = (q - zero_point) * scale` on read,
                // so the error is bounded by scale/2. A non-positive scale is
                // rejected at config time; fall back to identity here only as
                // a defensive guard for a hand-built WeightParams.
                let scale = if params.scale > 0.0 && params.scale.is_finite() {
                    params.scale
                } else {
                    1.0
                };
                let byte = (value / scale + params.zero_point)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                out.push(byte);
            }
        }
    }

    pub(super) fn decode_weight(self, bytes: &[u8], params: &WeightParams) -> Result<f32> {
        match self {
            Self::F32 => {
                let raw: [u8; 4] = bytes
                    .try_into()
                    .map_err(|_| VectorSearchError::CorruptData("short f32 weight".into()))?;
                Ok(f32::from_le_bytes(raw))
            }
            Self::F16 => {
                let raw: [u8; 2] = bytes
                    .try_into()
                    .map_err(|_| VectorSearchError::CorruptData("short f16 weight".into()))?;
                Ok(crate::distance::dtype::f16_to_f32(u16::from_le_bytes(raw)))
            }
            Self::Uint8 => {
                let raw = bytes
                    .first()
                    .copied()
                    .ok_or_else(|| VectorSearchError::CorruptData("short u8 weight".into()))?;
                Ok((raw as f32 - params.zero_point) * params.scale)
            }
        }
    }
}

/// One posting in the pending window. `#[repr(C)]` is retained for an efficient
/// in-memory layout, but records on disk are compressed — never reinterpreted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Posting {
    pub(super) slot: u32,
    pub(super) weight: f32,
}

/// Byte header of a record before its blocks.
const RECORD_HEADER: usize = 4 + 4 + 1 + 1;
/// Per-block metadata from a record pre-walk: where the block starts, how
/// many entries it holds, the slot chain state around it and its maximum
/// decoded weight. Indexing blocks upfront bounds retained memory to one
/// small metadata per 128-entry block instead of one entry per posting.
#[derive(Debug, Clone, Copy)]
pub(super) struct BlockMeta {
    /// Byte offset of the block header (`u16 len`, `u8 bits`) in the body.
    pub(super) off: usize,
    /// Entries in this block.
    pub(super) len: usize,
    /// Slot preceding this block's first delta (deltas chain across blocks).
    pub(super) prev_slot: u32,
    /// Maximum decoded weight in this block.
    pub(super) max_weight: f32,
}

/// Index one record's blocks without retaining entries: verifies the CRC and
/// walks every block with the same checks in the same order as
/// `decode_record`, keeping one small metadata per block. A corrupt record
/// errors so the caller skips it whole, mirroring `visit`.
pub(super) fn index_record_blocks(
    bytes: &[u8],
    params: &WeightParams,
) -> Result<(WeightEncoding, Vec<BlockMeta>)> {
    #[cfg(test)]
    BODY_READS.with(|cell| cell.set(cell.get() + 1));
    if bytes.len() < RECORD_HEADER + 4 {
        return Err(VectorSearchError::CorruptData(
            "short posting record".into(),
        ));
    }
    let (body, crc_bytes) = bytes.split_at(bytes.len() - 4);
    let expected = u32::from_le_bytes(
        crc_bytes
            .try_into()
            .map_err(|_| VectorSearchError::CorruptData("short posting crc".into()))?,
    );
    if crate::checksum::hash(body) != expected {
        return Err(VectorSearchError::CorruptData(
            "posting crc mismatch".into(),
        ));
    }
    let count = u32::from_le_bytes(
        body[4..8]
            .try_into()
            .map_err(|_| VectorSearchError::CorruptData("short posting count".into()))?,
    ) as usize;
    let encoding = WeightEncoding::from_tag(body[8])?;
    let mut metas = Vec::new();
    let mut pos = RECORD_HEADER;
    let mut seen = 0usize;
    let mut slot = 0u32;
    while seen < count {
        if pos + 3 > body.len() {
            return Err(VectorSearchError::CorruptData(
                "short posting block header".into(),
            ));
        }
        let block_len = u16::from_le_bytes(
            body[pos..pos + 2]
                .try_into()
                .map_err(|_| VectorSearchError::CorruptData("short block len".into()))?,
        ) as usize;
        let block_off = pos;
        pos += 2;
        if block_len == 0 {
            return Err(VectorSearchError::CorruptData("empty posting block".into()));
        }
        let bits = body[pos];
        pos += 1;
        if bits > 32 {
            return Err(VectorSearchError::CorruptData(format!(
                "invalid posting bit width {bits}"
            )));
        }
        let packed_len = (block_len * bits as usize).div_ceil(8);
        if pos + packed_len > body.len() {
            return Err(VectorSearchError::CorruptData(
                "short bitpacked block".into(),
            ));
        }
        let packed_base = pos;
        pos += packed_len;
        let weight_bytes = block_len * encoding.size();
        if pos + weight_bytes > body.len() {
            return Err(VectorSearchError::CorruptData("short weight block".into()));
        }
        let weight_base = pos;
        let weight_size = encoding.size();
        let prev_slot = slot;
        let mut max_weight = f32::NEG_INFINITY;
        // Inline LSB-first delta decode, same bit order as the writer: no
        // per-block temporary, so the walk retains only block metadata.
        for i in 0..block_len {
            let mut delta = 0u32;
            let base = i * bits as usize;
            for bit in 0..bits as usize {
                let p = base + bit;
                // `packed_len` was bounds-checked above, so this is in range.
                if body[packed_base + p / 8] & (1 << (p % 8)) != 0 {
                    delta |= 1u32 << bit;
                }
            }
            slot = slot
                .checked_add(delta)
                .ok_or_else(|| VectorSearchError::CorruptData("posting slot overflow".into()))?;
            let chunk = &body[weight_base + i * weight_size..weight_base + (i + 1) * weight_size];
            let weight = encoding.decode_weight(chunk, params)?;
            max_weight = max_weight.max(weight);
        }
        pos += weight_bytes;
        seen += block_len;
        metas.push(BlockMeta {
            off: block_off,
            len: block_len,
            prev_slot,
            max_weight,
        });
    }
    Ok((encoding, metas))
}

/// Decode one indexed block into `out`. The bytes were already validated by
/// the pre-walk and are immutable, so this repeats the same decode and only
/// fails defensively.
pub(super) fn decode_indexed_block(
    body: &[u8],
    meta: &BlockMeta,
    encoding: WeightEncoding,
    params: &WeightParams,
    out: &mut [(u32, f32)],
) -> Result<usize> {
    let mut pos = meta.off;
    let block_len = u16::from_le_bytes(
        body.get(pos..pos + 2)
            .ok_or_else(|| VectorSearchError::CorruptData("short block len".into()))?
            .try_into()
            .map_err(|_| VectorSearchError::CorruptData("short block len".into()))?,
    ) as usize;
    pos += 2;
    if block_len != meta.len {
        return Err(VectorSearchError::CorruptData(
            "posting block changed under cursor".into(),
        ));
    }
    let bits = *body
        .get(pos)
        .ok_or_else(|| VectorSearchError::CorruptData("short posting block header".into()))?;
    pos += 1;
    if bits > 32 {
        return Err(VectorSearchError::CorruptData(format!(
            "invalid posting bit width {bits}"
        )));
    }
    let packed_len = (block_len * bits as usize).div_ceil(8);
    let packed = body
        .get(pos..pos + packed_len)
        .ok_or_else(|| VectorSearchError::CorruptData("short bitpacked block".into()))?;
    pos += packed_len;
    let weight_bytes = block_len * encoding.size();
    let weights = body
        .get(pos..pos + weight_bytes)
        .ok_or_else(|| VectorSearchError::CorruptData("short weight block".into()))?;
    // The writer caps blocks at `BLOCK_SIZE` and the pre-walk validated this
    // record, so a larger block means bytes no encoder produced; staying
    // bounded matters more than streaming the impossible.
    if block_len > out.len() {
        return Err(VectorSearchError::CorruptData(
            "posting block exceeds cursor buffer".into(),
        ));
    }
    let mut slot = meta.prev_slot;
    let weight_size = encoding.size();
    // Same inline LSB-first delta decode as the pre-walk: no temporary.
    for i in 0..block_len {
        let mut delta = 0u32;
        let base = i * bits as usize;
        for bit in 0..bits as usize {
            let p = base + bit;
            if packed[p / 8] & (1 << (p % 8)) != 0 {
                delta |= 1u32 << bit;
            }
        }
        slot = slot
            .checked_add(delta)
            .ok_or_else(|| VectorSearchError::CorruptData("posting slot overflow".into()))?;
        let chunk = &weights[i * weight_size..(i + 1) * weight_size];
        out[i] = (slot, encoding.decode_weight(chunk, params)?);
    }
    Ok(block_len)
}
/// Bit width needed to represent `max` (0 when max == 0).
pub(super) fn bit_width(max: u32) -> u8 {
    if max == 0 {
        0
    } else {
        (32 - max.leading_zeros()) as u8
    }
}

/// LSB-first bitpacking of non-negative deltas.
pub(super) fn pack_deltas(values: &[u32], bits: u8) -> Vec<u8> {
    if bits == 0 || values.is_empty() {
        return Vec::new();
    }
    let total_bits = values.len() * bits as usize;
    let mut out = vec![0u8; total_bits.div_ceil(8)];
    for (i, &value) in values.iter().enumerate() {
        let base = i * bits as usize;
        for bit in 0..bits as usize {
            if (value >> bit) & 1 != 0 {
                let pos = base + bit;
                out[pos / 8] |= 1 << (pos % 8);
            }
        }
    }
    out
}

pub(super) fn unpack_deltas(bytes: &[u8], n: usize, bits: u8) -> Result<Vec<u32>> {
    if bits == 0 {
        return Ok(vec![0u32; n]);
    }
    let total_bits = n
        .checked_mul(bits as usize)
        .ok_or_else(|| VectorSearchError::CorruptData("posting block bit count overflow".into()))?;
    let needed = total_bits.div_ceil(8);
    if bytes.len() < needed {
        return Err(VectorSearchError::CorruptData(format!(
            "short bitpacked block: need {needed} bytes, have {}",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let base = i * bits as usize;
        let mut value = 0u32;
        for bit in 0..bits as usize {
            let pos = base + bit;
            if bytes[pos / 8] & (1 << (pos % 8)) != 0 {
                value |= 1u32 << bit;
            }
        }
        out.push(value);
    }
    Ok(out)
}

/// Encode one term's posting list into a self-describing CRC-protected record.
pub(super) fn encode_record(
    term: u32,
    postings: &[Posting],
    encoding: WeightEncoding,
    params: &WeightParams,
) -> Result<Vec<u8>> {
    let mut sorted = postings.to_vec();
    sorted.sort_unstable_by_key(|p| p.slot);
    let mut out = Vec::with_capacity(RECORD_HEADER + postings.len() * 4);
    out.extend_from_slice(&term.to_le_bytes());
    out.extend_from_slice(&(sorted.len() as u32).to_le_bytes());
    out.push(encoding.tag());
    out.push(0);

    let mut prev_slot = 0u32;
    for block in sorted.chunks(BLOCK_SIZE) {
        let mut deltas = Vec::with_capacity(block.len());
        for posting in block {
            deltas.push(posting.slot - prev_slot);
            prev_slot = posting.slot;
        }
        let width = bit_width(deltas.iter().copied().max().unwrap_or(0));
        out.extend_from_slice(&(block.len() as u16).to_le_bytes());
        out.push(width);
        out.extend_from_slice(&pack_deltas(&deltas, width));
        for posting in block {
            encoding.encode_weight(posting.weight, params, &mut out);
        }
    }

    let crc = crate::checksum::hash(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(out)
}

/// Decode one record, invoking `f` for every `(slot, weight)`. The CRC is
/// verified first; a mismatch rejects the whole record.
pub(super) fn decode_record(
    bytes: &[u8],
    params: &WeightParams,
    f: &mut impl FnMut(u32, f32),
) -> Result<()> {
    #[cfg(test)]
    BODY_READS.with(|cell| cell.set(cell.get() + 1));
    if bytes.len() < RECORD_HEADER + 4 {
        return Err(VectorSearchError::CorruptData(
            "short posting record".into(),
        ));
    }
    let (body, crc_bytes) = bytes.split_at(bytes.len() - 4);
    let expected = u32::from_le_bytes(
        crc_bytes
            .try_into()
            .map_err(|_| VectorSearchError::CorruptData("short posting crc".into()))?,
    );
    if crate::checksum::hash(body) != expected {
        return Err(VectorSearchError::CorruptData(
            "posting crc mismatch".into(),
        ));
    }

    let count = u32::from_le_bytes(
        body[4..8]
            .try_into()
            .map_err(|_| VectorSearchError::CorruptData("short posting count".into()))?,
    ) as usize;
    let encoding = WeightEncoding::from_tag(body[8])?;
    let mut pos = RECORD_HEADER;
    let mut seen = 0usize;
    let mut slot = 0u32;
    while seen < count {
        if pos + 3 > body.len() {
            return Err(VectorSearchError::CorruptData(
                "short posting block header".into(),
            ));
        }
        let block_len = u16::from_le_bytes(
            body[pos..pos + 2]
                .try_into()
                .map_err(|_| VectorSearchError::CorruptData("short block len".into()))?,
        ) as usize;
        pos += 2;
        if block_len == 0 {
            return Err(VectorSearchError::CorruptData("empty posting block".into()));
        }
        let bits = body[pos];
        pos += 1;
        if bits > 32 {
            return Err(VectorSearchError::CorruptData(format!(
                "invalid posting bit width {bits}"
            )));
        }
        let packed_len = (block_len * bits as usize).div_ceil(8);
        if pos + packed_len > body.len() {
            return Err(VectorSearchError::CorruptData(
                "short bitpacked block".into(),
            ));
        }
        let deltas = unpack_deltas(&body[pos..pos + packed_len], block_len, bits)?;
        pos += packed_len;
        let weight_bytes = block_len * encoding.size();
        if pos + weight_bytes > body.len() {
            return Err(VectorSearchError::CorruptData("short weight block".into()));
        }
        for (delta, chunk) in deltas
            .iter()
            .zip(body[pos..pos + weight_bytes].chunks_exact(encoding.size()))
        {
            slot = slot
                .checked_add(*delta)
                .ok_or_else(|| VectorSearchError::CorruptData("posting slot overflow".into()))?;
            f(slot, encoding.decode_weight(chunk, params)?);
        }
        pos += weight_bytes;
        seen += block_len;
    }
    Ok(())
}

#[cfg(unix)]
pub(super) fn write_all_at(file: &File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.write_all_at(buf, offset)
}

#[cfg(not(unix))]
fn write_all_at(file: &File, buf: &[u8], offset: u64) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    let mut handle = file;
    handle.seek(SeekFrom::Start(offset))?;
    handle.write_all(buf)
}
