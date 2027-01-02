use crate::error::Result;
use crate::metrics::MetricsSnapshot;

use super::MemoryEngine;

impl MemoryEngine {
    /// Index build is a compatible no-op in memory form.
    pub fn build_index(&self, collection: &str) -> Result<bool> {
        self.with_collection(collection, |_| Ok(false))
    }

    /// Whether an index is published. Always false in memory form.
    pub fn has_index(&self, _collection: &str) -> bool {
        false
    }

    /// Drop the published index. No-op in memory form; still rejects unknown collections.
    pub fn drop_index(&self, collection: &str) -> Result<()> {
        self.with_collection(collection, |_| Ok(()))
    }

    /// Drop the published index alias with explicit naming.
    pub fn drop_published_index(&self, collection: &str) -> Result<()> {
        self.drop_index(collection)
    }

    /// Quantization build is a compatible no-op in memory form.
    pub fn build_quantization(&self, collection: &str) -> Result<bool> {
        self.with_collection(collection, |_| Ok(false))
    }

    /// Whether quantization is ready. Always false in memory form.
    pub fn has_quantization(&self, _collection: &str) -> bool {
        false
    }

    /// Drain pending slots. No-op in memory form.
    pub fn drain_pending(&self, _collection: &str) {}

    /// Global maintenance sweep. No-op in memory form.
    pub fn run_maintenance_sweep(&self) {}

    /// Reclaim space. Points are removed eagerly, so this returns the live count.
    pub fn compact(&self, collection: &str) -> Result<u64> {
        self.count(collection)
    }

    /// Maintenance/durability status for the in-memory form: always healthy,
    /// no WAL, segment, or background worker state.
    pub fn maintenance_status(&self, collection: &str) -> Result<crate::types::MaintenanceStatus> {
        self.with_collection(collection, |c| {
            let used = c.quota_used_bytes();
            let soft = c.config.soft_bytes;
            Ok(crate::types::MaintenanceStatus {
                healthy: true,
                persisted_lsn: 0,
                quota_used_bytes: used,
                quota_soft_bytes: soft,
                quota_hard_bytes: c.config.max_bytes,
                quota_soft_exceeded: soft.is_some_and(|bound| used > bound),
                ..Default::default()
            })
        })
    }

    /// Metrics snapshot. Memory form reports the live per-collection counters.
    pub fn collection_metrics(&self, collection: &str) -> Result<MetricsSnapshot> {
        self.with_collection(collection, |c| Ok(c.metrics.snapshot()))
    }

    /// Engine-level process gauges for the memory form: real uptime anchor,
    /// no maintenance queue, no OS handles. Page-fault, RSS, thread, fd and
    /// disk gauges stay `None` here by construction.
    pub fn process_metrics(&self) -> crate::types::ProcessMetrics {
        crate::types::ProcessMetrics {
            started_unix_ms: self.started_unix_ms,
            uptime_ms: crate::metrics::unix_ms_now().saturating_sub(self.started_unix_ms),
            ..Default::default()
        }
    }

    /// Zero a collection's operational metrics and restart its stats window.
    pub fn reset_collection_metrics(&self, collection: &str) -> Result<()> {
        self.with_collection(collection, |c| {
            c.metrics.reset();
            Ok(())
        })
    }
}
