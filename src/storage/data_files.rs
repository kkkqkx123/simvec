//! Every file-backed handle of one published generation.

use super::*;

/// Every file-backed handle of one published generation.
///
/// A reader loads the outer `ArcSwap` once and keeps that guard for the whole
/// pass, so a compaction swapping generations cannot pair a new key table with
/// an old vector mapping. Mutations hold the store write lock, which excludes
/// the swap, and therefore use `load_full()` safely.
pub(super) struct DataFiles {
    /// Published generation directory holding all of the files below.
    pub(super) dir: PathBuf,
    pub(super) vectors: Vectors,
    pub(super) keys: Keys,
    pub(super) tombstones: ArcSwap<TombstoneBits>,
    pub(super) payload_store: ArcSwap<Option<SegmentPayloadStore>>,
    pub(super) quant: RwLock<Option<QuantStore>>,
    /// One HNSW graph per completed dense segment.
    pub(super) hnsw_segments: ArcSwap<Vec<segment_hnsw::SegmentHnsw>>,
    /// One IVF index per completed dense segment.
    pub(super) ivf_segments: ArcSwap<Vec<segment_ivf::SegmentIvf>>,
    /// Frozen/appendable boundary of this generation's segment set.
    pub(super) segments: ArcSwap<segments::SegmentSet>,
}

impl DataFiles {
    /// Open every serving file of one generation.
    ///
    /// `generation` must be the manifest id the caller loaded: the segment
    /// accounting in `segments.json` is bound to it, so a manifest left behind
    /// by another generation is discarded instead of trusted.
    pub(super) fn open(
        dir: &Path,
        meta: &Meta,
        storage: &StorageConfig,
        replay_floor: u64,
        generation: u64,
    ) -> Result<Self> {
        let dir = dir.to_path_buf();
        let vectors = Vectors::open(
            &dir,
            meta.vector_size,
            meta.segment_slots,
            meta.slot_capacity,
        )?;
        let keys = Keys::open(&dir, meta.segment_slots, meta.slot_capacity)?;
        let segments =
            segments::read_or_derive(&dir, generation, meta.segment_slots, meta.next_slot)?;
        let tombstones = TombstoneBits::load_segments(
            &dir,
            meta.segment_slots,
            meta.slot_capacity as usize,
            meta.tombstone_count,
        )?
        .unwrap_or_else(|| TombstoneBits::new(meta.slot_capacity as usize));
        let payload_store = SegmentPayloadStore::open_with_repair(
            &dir,
            meta.segment_slots,
            meta.slot_capacity,
            replay_floor,
            storage.payload_store_config(),
        )?;
        let quant = if meta.quantization_config.is_some() {
            QuantStore::open(
                &dir,
                meta.vector_size,
                meta.distance,
                meta.segment_slots,
                meta.slot_capacity,
            )?
        } else {
            None
        };
        Ok(Self {
            dir,
            vectors,
            keys,
            tombstones: ArcSwap::from(Arc::new(tombstones)),
            payload_store: ArcSwap::from(Arc::new(Some(payload_store))),
            quant: RwLock::new(quant),
            hnsw_segments: ArcSwap::from(Arc::new(Vec::new())),
            ivf_segments: ArcSwap::from(Arc::new(Vec::new())),
            segments: ArcSwap::from(Arc::new(segments)),
        })
    }

    pub(super) fn dir(&self) -> &Path {
        &self.dir
    }
}

