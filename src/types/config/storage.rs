use serde::{Deserialize, Serialize};

use crate::error::{Result, VectorSearchError};

/// Payload page value compression.
///
/// Stored per value as a codec byte, so mixed generations decode by what
/// each value carries rather than by the current configuration. Changing
/// the configuration only affects newly written values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PayloadCompression {
    /// Raw JSON bytes, no compression.
    #[default]
    None,
    /// LZ4-compressed JSON bytes (block format with prepended size).
    Lz4,
}

/// Default idle-tick interval for the maintenance worker, in seconds.
fn default_maintenance_tick_secs() -> u64 {
    30
}

/// Default checkpoint-pool size. One worker keeps the default engine serial.
fn default_checkpoint_workers() -> usize {
    1
}

/// Default build/compact-pool size. Zero means bulk jobs share the
/// checkpoint pool, which is what keeps the default engine to one thread.
fn default_build_workers() -> usize {
    0
}

/// Engine-level storage tuning for the local engine.
///
/// One instance governs every collection under the engine root: these knobs
/// describe the host's IO profile (log size, checkpoint cadence, payload
/// page geometry) rather than a single collection's layout, so they are not
/// part of [`CollectionConfig`]. `Default` reproduces the historical
/// compile-time constants exactly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StorageConfig {
    /// WAL bytes after which a background checkpoint runs.
    pub wal_checkpoint_bytes: u64,
    /// Bytes after which the WAL rolls over to a new segment file. Segments
    /// bound the amount of log a watermark truncation can drop at once and
    /// keep a single file from growing without bound between checkpoints.
    pub wal_segment_bytes: u64,
    /// Tombstone ratio that triggers physical reclamation.
    pub compaction_threshold: f64,
    /// Transactions between `meta.bin` saves.
    pub meta_save_interval: u64,
    /// Payload store block size in bytes.
    pub payload_block_size: usize,
    /// Payload store page size in bytes.
    pub payload_page_size: usize,
    /// Payload page value compression for newly written values.
    #[serde(default)]
    pub payload_compression: PayloadCompression,
    /// Idle-tick interval driving drift/promotion sweeps, in seconds.
    #[serde(default = "default_maintenance_tick_secs")]
    pub maintenance_tick_secs: u64,
    /// Checkpoint/drain worker count. Every worker in this pool takes only
    /// checkpoint-priority jobs.
    #[serde(default = "default_checkpoint_workers")]
    pub maintenance_checkpoint_workers: usize,
    /// Build/compact worker count. Zero (the default) means bulk jobs share
    /// the checkpoint pool, so the default engine stays single-threaded;
    /// a positive value spawns a dedicated bulk pool.
    #[serde(default = "default_build_workers")]
    pub maintenance_build_workers: usize,
    /// Optional build memory budget in bytes. None (the default) means
    /// unbounded, which reproduces the historical behavior exactly.
    /// When set, an index or quantization build whose current estimate
    /// already exceeds the budget is skipped and the collection keeps
    /// serving exact scan; compaction stages the data files without
    /// rebuilding the derived graphs under the same gate. No new spill
    /// path is introduced.
    #[serde(default)]
    pub build_memory_budget_bytes: Option<u64>,
    /// Optional minimum vector count for a segment to become a compaction
    /// candidate. None (the default) keeps the historical behavior where
    /// only the tombstone ratio decides. When set, segments holding fewer
    /// vectors (live plus tombstoned) than this bound stay out of the
    /// advisory selection even when their garbage ratio is high.
    #[serde(default)]
    pub vacuum_min_vectors: Option<u64>,
    /// Optional tombstone batch that justifies a whole-graph HNSW repair.
    /// None (the default) keeps the historical constant. When set, the
    /// repair sweep waits for at least this many accumulated tombstones.
    #[serde(default)]
    pub hnsw_repair_tombstone_batch: Option<u64>,
    /// Optional HNSW healing threshold as a missing-point ratio within
    /// `[0.0, 1.0]`. Qdrant-compat reserved bit; the local engine keeps
    /// deletion-local healing and count-batched repair, so this field is
    /// persisted and validated but does not change the repair schedule.
    /// None (the default) preserves the historical behavior exactly.
    #[serde(default)]
    pub hnsw_healing_threshold: Option<f64>,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            wal_checkpoint_bytes: 64 * 1024 * 1024,
            wal_segment_bytes: crate::storage::DEFAULT_SEGMENT_BYTES,
            compaction_threshold: 0.20,
            meta_save_interval: 64,
            payload_block_size: 128,
            payload_page_size: 4 * 1024 * 1024,
            payload_compression: PayloadCompression::Lz4,
            maintenance_tick_secs: default_maintenance_tick_secs(),
            maintenance_checkpoint_workers: default_checkpoint_workers(),
            maintenance_build_workers: default_build_workers(),
            build_memory_budget_bytes: None,
            vacuum_min_vectors: None,
            hnsw_repair_tombstone_batch: None,
            hnsw_healing_threshold: None,
        }
    }
}

impl StorageConfig {
    /// Validate the tuning knobs. Called when the engine opens so a bad
    /// value fails startup instead of surfacing as a mid-run surprise.
    pub fn validate(&self) -> Result<()> {
        if self.wal_checkpoint_bytes == 0 {
            return Err(VectorSearchError::InvalidConfig(
                "wal_checkpoint_bytes must be >= 1".to_string(),
            ));
        }
        if !(self.compaction_threshold > 0.0 && self.compaction_threshold < 1.0) {
            return Err(VectorSearchError::InvalidConfig(
                "compaction_threshold must be within (0, 1)".to_string(),
            ));
        }
        if self.meta_save_interval == 0 {
            return Err(VectorSearchError::InvalidConfig(
                "meta_save_interval must be >= 1".to_string(),
            ));
        }
        if self.wal_segment_bytes == 0 {
            return Err(VectorSearchError::InvalidConfig(
                "wal_segment_bytes must be >= 1".to_string(),
            ));
        }
        if self.payload_block_size == 0 {
            return Err(VectorSearchError::InvalidConfig(
                "payload_block_size must be >= 1".to_string(),
            ));
        }
        if self.payload_page_size == 0
            || !self
                .payload_page_size
                .is_multiple_of(self.payload_block_size)
        {
            return Err(VectorSearchError::InvalidConfig(
                "payload_page_size must be a positive multiple of payload_block_size".to_string(),
            ));
        }
        if self.maintenance_tick_secs == 0 || self.maintenance_tick_secs > 3600 {
            return Err(VectorSearchError::InvalidConfig(
                "maintenance_tick_secs must be within [1, 3600]".to_string(),
            ));
        }
        if self.maintenance_checkpoint_workers == 0 || self.maintenance_checkpoint_workers > 8 {
            return Err(VectorSearchError::InvalidConfig(
                "maintenance_checkpoint_workers must be within [1, 8]".to_string(),
            ));
        }
        if self.maintenance_build_workers > 8 {
            return Err(VectorSearchError::InvalidConfig(
                "maintenance_build_workers must be within [0, 8]".to_string(),
            ));
        }
        if let Some(budget) = self.build_memory_budget_bytes {
            if budget == 0 {
                return Err(VectorSearchError::InvalidConfig(
                    "build_memory_budget_bytes must be >= 1 when set".to_string(),
                ));
            }
        }
        if self.vacuum_min_vectors.is_some_and(|v| v == 0) {
            return Err(VectorSearchError::InvalidConfig(
                "vacuum_min_vectors must be >= 1 when set".to_string(),
            ));
        }
        if self.hnsw_repair_tombstone_batch.is_some_and(|v| v == 0) {
            return Err(VectorSearchError::InvalidConfig(
                "hnsw_repair_tombstone_batch must be >= 1 when set".to_string(),
            ));
        }
        if let Some(ratio) = self.hnsw_healing_threshold {
            if !ratio.is_finite() || ratio < 0.0 || ratio > 1.0 {
                return Err(VectorSearchError::InvalidConfig(format!(
                    "hnsw_healing_threshold {ratio} must be within [0.0, 1.0]"
                )));
            }
        }
        Ok(())
    }

    /// Payload store geometry derived from the tuning knobs.
    pub fn payload_store_config(&self) -> crate::storage::payload_store::StoreConfig {
        crate::storage::payload_store::StoreConfig {
            block_size: self.payload_block_size,
            page_size: self.payload_page_size,
            compression: self.payload_compression,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maintenance_tuning_defaults_keep_serial_behavior() {
        let config = StorageConfig::default();
        assert_eq!(config.maintenance_tick_secs, 30);
        assert_eq!(config.maintenance_checkpoint_workers, 1);
        assert_eq!(config.maintenance_build_workers, 0);
        config.validate().unwrap();
    }

    #[test]
    fn maintenance_tuning_rejects_zero_pools_and_zero_tick() {
        let config = StorageConfig {
            maintenance_tick_secs: 0,
            ..StorageConfig::default()
        };
        assert!(config.validate().is_err());
        let config = StorageConfig {
            maintenance_checkpoint_workers: 0,
            ..StorageConfig::default()
        };
        assert!(config.validate().is_err());
        let config = StorageConfig {
            maintenance_checkpoint_workers: 2,
            maintenance_build_workers: 2,
            maintenance_tick_secs: 5,
            ..StorageConfig::default()
        };
        config.validate().unwrap();
    }
}
