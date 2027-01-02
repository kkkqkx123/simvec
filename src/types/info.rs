use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::config::CollectionConfig;

/// Published index tier backing a collection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum IndexKind {
    /// Brute-force exact scan without an ANN index.
    ExactScan,
    /// IVF clustering index.
    Ivf,
    /// HNSW graph index.
    Hnsw,
}

/// Index state exposed through [`CollectionInfo`].
///
/// Kind-agnostic: IVF reports list/nprobe fields, HNSW reports graph
/// parameters; fields that do not apply to the active kind stay zeroed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexInfo {
    /// Published index tier backing the collection.
    pub index_kind: IndexKind,
    /// IVF only: number of clusters.
    pub lists: u32,
    /// IVF only: default nprobe.
    pub nprobe_default: usize,
    /// HNSW only: maximum connections per layer (> 0).
    pub m: usize,
    /// HNSW only: build-time candidate list size.
    pub ef_construct: usize,
    /// HNSW only: default layer-0 search width.
    pub ef_search_default: usize,
    /// Points present in the collection when the index was built.
    pub built_at_live_count: u64,
    /// HNSW only: overwrite upserts observed since the graph was built (or
    /// reloaded). Combined with `built_at_live_count` this yields the stale
    /// position ratio consumed by `HnswConfig::stale_rebuild_ratio`.
    pub stale_overwrite_count: u64,
    /// HNSW only: count-based staleness ratio
    /// `stale_overwrite_count / built_at_live_count`. When present, preferred
    /// over recomputing the ratio from the raw fields. A distance-delta leg
    /// was removed with N1a (overwrites now go to appended slots).
    pub stale_ratio: Option<f64>,
    /// IVF only: last measured cluster drift ratio.
    pub last_drift_ratio: Option<f64>,
    /// Whether an ANN index build is currently in flight.
    #[serde(default)]
    pub building: bool,
    /// In-flight build progress: slots incorporated so far.
    #[serde(default)]
    pub build_inserted: u64,
    /// In-flight build progress: total slots the running build targets.
    #[serde(default)]
    pub build_points_total: u64,
}

/// Point counts, quota state and per-space status of a collection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollectionInfo {
    /// Collection name.
    pub name: String,
    /// Number of points stored in the collection.
    pub vector_count: u64,
    /// Number of points covered by the published ANN index.
    pub indexed_vector_count: u64,
    /// Total number of points, matching the Qdrant-style alias.
    pub points_count: u64,
    /// Number of dense segments currently composing the collection.
    pub segments_count: u64,
    /// Effective collection configuration.
    pub config: CollectionConfig,
    /// Health traffic light for the collection.
    pub status: CollectionStatus,
    /// Published ANN index state, `None` while no index is published.
    pub index: Option<IndexInfo>,
    /// Lower-bound estimate of heap-resident structures in bytes, excluding
    /// mapped vector/payload files, the WAL and frozen mmap HNSW views. Dense
    /// collections report frozen id views, hot id maps, filter/payload index
    /// structures, quantization codebook, IVF heap state and materialized
    /// HNSW heap graphs; named/kind collections report point directory, norms,
    /// resident payloads, payload indexes, ANN accounted bytes and posting
    /// heap dictionaries. Display-only; never added to the quota estimate.
    pub memory_bytes: u64,
    /// Authoritative admission estimate in bytes (the same value as
    /// `maintenance_status.quota_used_bytes`): the conservative charge the
    /// byte quota and the engine memory ledger compare against. Not an RSS
    /// measurement, and not additive with `memory_bytes`.
    #[serde(default)]
    pub quota_used_bytes: u64,
    /// Soft byte quota mirrored from config. `None` = no soft limit.
    #[serde(default)]
    pub quota_soft_bytes: Option<u64>,
    /// Hard byte quota mirrored from config. `None` = no hard limit.
    #[serde(default)]
    pub quota_hard_bytes: Option<u64>,
    /// Whether the current estimate has crossed the soft quota.
    #[serde(default)]
    pub quota_soft_exceeded: bool,
}

/// Durability state of one dense segment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentDurability {
    /// First global slot of the segment.
    pub start: u32,
    /// Highest LSN applied to this segment.
    pub applied_lsn: u64,
    /// Highest LSN fsynced to this segment's files.
    pub persisted_lsn: u64,
}

/// Durability state of the per-segment flush worker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct MaintenanceStatus {
    /// Whether the flush/maintenance worker reports a healthy state.
    pub healthy: bool,
    /// Lowest LSN durable in every segment (the WAL ACK floor before pins).
    pub persisted_lsn: u64,
    /// Bytes once held by `wal/blobs.bin`. The WAL is single-file per segment
    /// with no separate blob shards, so this is always zero. Legacy gauge kept
    /// so JSON shape stays stable; ignore it and use `wal_bytes` for log growth.
    #[serde(default)]
    pub wal_blob_bytes: u64,
    /// Valid data bytes currently held by the collection's WAL log. The
    /// write amplification of a workload is derived by differencing this
    /// against the logical bytes written.
    #[serde(default)]
    pub wal_bytes: u64,
    /// Milliseconds the last checkpoint held the queue gate.
    ///
    /// The gated section is publication only (tracker renames plus small
    /// metadata fsyncs), never a data-segment re-flush, so this spans the
    /// in-flight drain and a handful of small fsyncs. It is reported so a
    /// regression that moves a data flush back inside the gate is visible
    /// without profiling. Zero for a collection that has never checkpointed.
    #[serde(default)]
    pub gate_wait_ms: u64,
    /// Last flush failure, cleared by the next successful checkpoint.
    pub error: Option<String>,
    /// Maintenance failures observed over the life of the open handle.
    /// Clearing the message keeps this count so repeated failures stay visible.
    #[serde(default)]
    pub maintenance_error_count: u64,
    /// Unix millis of the last maintenance failure, 0 when none observed.
    #[serde(default)]
    pub last_maintenance_error_unix_ms: u64,
    /// Per-segment applied/persisted water marks. Empty for non-dense stores.
    #[serde(default)]
    pub segments: Vec<SegmentDurability>,
    /// Per-space durability/health for named and kind collections. Empty for
    /// dense stores (their state remains in `segments`). Added with a serde
    /// default so older consumers that ignore the field keep working.
    #[serde(default)]
    pub by_space: BTreeMap<String, SpaceStatus>,
    /// Current byte estimate backing the quota check.
    #[serde(default)]
    pub quota_used_bytes: u64,
    /// Soft byte quota mirrored from config. `None` = no soft limit.
    #[serde(default)]
    pub quota_soft_bytes: Option<u64>,
    /// Hard byte quota mirrored from config. `None` = no hard limit.
    #[serde(default)]
    pub quota_hard_bytes: Option<u64>,
    /// Whether the current estimate has crossed the soft quota.
    #[serde(default)]
    pub quota_soft_exceeded: bool,
    /// Lower-bound estimate of heap structures held resident (id views,
    /// filter/index structures, posting dictionaries). Display-only: quota
    /// admission stays on `quota_used_bytes`, and the two must not be added.
    #[serde(default)]
    pub resident_bytes: u64,
}

/// Operational state of one space in a named/kind collection.
///
/// All fields are defaulted so new spaces / older snapshots stay decodable.
/// Water marks never exceed the generation lsn.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpaceStatus {
    /// Space kind: `"dense"`, `"sparse"` or `"multi"`.
    #[serde(default)]
    pub kind: String,
    /// Generation lsn whose effects are durable for this collection.
    #[serde(default)]
    pub persisted_lsn: u64,
    /// Mapping for the sparse posting dictionary: `"disk"` when loaded from a
    /// valid manifest, `"rebuilt"` when the manifest was missing/mismatched,
    /// `"none"` for dense/multi spaces without postings.
    #[serde(default = "default_postings_source")]
    pub postings_source: String,
    /// Whether a trained ANN graph is published for this space.
    #[serde(default)]
    pub ann_trained: bool,
    /// Whether the published graph no longer covers the space's current rows
    /// (or a space with points has no graph yet), i.e. the next checkpoint
    /// will rebuild it. `false` with `ann_trained == true` means the graph
    /// matches the authoritative rows.
    #[serde(default)]
    pub ann_needs_rebuild: bool,
    /// Whether the graph changed after its last durable write. A graph that is
    /// dirty but not `needs_rebuild` only needs to be re-persisted, not
    /// rebuilt — this is the incremental-maintenance signal.
    #[serde(default)]
    pub ann_dirty: bool,
    /// Quantization state of this space: `"off"` (not configured),
    /// `"ready"` (codes built and usable), `"partial"` (configured but the
    /// code file is missing/stale, so the ANN traverses exact vectors).
    #[serde(default = "default_quantization_state")]
    pub quantization: String,
    /// Ratio of dead slots `(len - live) / len`, `0.0` for an empty store.
    #[serde(default)]
    pub garbage_ratio: f64,
    /// Bytes abandoned inside this space's own storage. Only Multi spaces
    /// report a non-zero value: their arena overwrites in place and abandons a
    /// region when a point's sub-vector count outgrows its reserved capacity.
    /// Dense/sparse columns append one blob per point version and reclaim the
    /// old one only at compaction, so their byte garbage equals the slot
    /// garbage already reported by `garbage_ratio`.
    #[serde(default)]
    pub blob_garbage_bytes: u64,
    /// `blob_garbage_bytes` as a fraction of the space's mapped bytes.
    #[serde(default)]
    pub blob_garbage_ratio: f64,
    /// Number of live points visible to this space.
    #[serde(default)]
    pub live_count: u64,
}

fn default_postings_source() -> String {
    "none".to_string()
}

fn default_quantization_state() -> String {
    "off".to_string()
}

/// Health traffic light: `Green` normal, `Yellow` soft quota crossed, `Red`
/// poisoned store, `Grey` unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CollectionStatus {
    /// Normal operation.
    Green,
    /// Soft quota crossed; writes still succeed.
    Yellow,
    /// Hard quota or poisoned state; writes are rejected.
    Red,
    /// State unknown.
    Grey,
}

/// Metadata describing a registered vector index: name, config, creation
/// time and point counts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexMetadata {
    /// Collection name this metadata belongs to.
    pub name: String,
    /// Collection configuration at registration time.
    pub config: CollectionConfig,
    /// UTC timestamp when the collection was registered.
    pub created_at: chrono::DateTime<chrono::Utc>,
    /// Number of points stored in the collection.
    pub vector_count: u64,
    /// Named index inside the collection, when one is attached.
    pub index_name: Option<String>,
}

impl IndexMetadata {
    /// Registers metadata stamped with the current UTC time.
    pub fn new(name: String, config: CollectionConfig) -> Self {
        Self {
            name,
            config,
            created_at: chrono::Utc::now(),
            vector_count: 0,
            index_name: None,
        }
    }

    /// Like [`Self::new`] but records a named index inside the collection.
    pub fn with_index_name(name: String, config: CollectionConfig, index_name: String) -> Self {
        Self {
            name,
            config,
            created_at: chrono::Utc::now(),
            vector_count: 0,
            index_name: Some(index_name),
        }
    }
}

/// Engine-level health report: liveness, identity and a human message.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthStatus {
    /// Whether the engine considers itself live and serving requests.
    pub is_healthy: bool,
    /// Human-readable engine product name.
    pub engine_name: String,
    /// Engine build/version string.
    pub engine_version: String,
    /// Optional human message, e.g. the failure reason when unhealthy.
    pub message: Option<String>,
}

/// Disk-space watermark state derived from [`DiskUsage::used_ratio`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiskWatermark {
    /// Below the soft threshold (0.85): no action needed.
    #[default]
    Ok,
    /// Soft threshold crossed: writes still succeed, plan for cleanup.
    Soft,
    /// Hard threshold crossed (0.95): writes are at imminent risk of ENOSPC.
    Hard,
}

/// Disk usage of the filesystem holding the engine root directory.
///
/// Read on demand via `statvfs` (unix only). `avail_bytes` counts
/// unprivileged-available blocks (`f_bavail`), matching "how much more can
/// the engine still write".
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct DiskUsage {
    /// Filesystem total capacity, bytes.
    #[serde(default)]
    pub total_bytes: u64,
    /// Bytes available to an unprivileged writer.
    #[serde(default)]
    pub avail_bytes: u64,
    /// `1 - avail/total`, clamped to 0.0..=1.0.
    #[serde(default)]
    pub used_ratio: f64,
    /// Watermark state derived from `used_ratio`.
    #[serde(default)]
    pub watermark: DiskWatermark,
}

/// Engine-level process metrics, complementing the per-collection
/// [`crate::metrics::MetricsSnapshot`].
///
/// Returned by `LocalVectorEngine::process_metrics`. Page-fault counters
/// are process-wide monotonic counters (Linux only; `None` elsewhere);
/// `rss_bytes`, thread and fd counts are point-in-time gauges;
/// `disk` follows the same `Option` pattern (unix only).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProcessMetrics {
    /// Unix millis when this engine instance was created (0 on wasm32,
    /// which has no wall clock).
    #[serde(default)]
    pub started_unix_ms: u64,
    /// Milliseconds since `started_unix_ms` at collection time.
    #[serde(default)]
    pub uptime_ms: u64,
    /// Maintenance jobs queued or running, deduplicated by job key.
    #[serde(default)]
    pub maintenance_jobs_pending: u64,
    /// Queued or running index builds (`build:` queue keys).
    #[serde(default)]
    pub maintenance_pending_build: u64,
    /// Queued or running WAL checkpoints.
    #[serde(default)]
    pub maintenance_pending_checkpoint: u64,
    /// Queued or running compactions.
    #[serde(default)]
    pub maintenance_pending_compact: u64,
    /// Queued or running HNSW pending-queue drains.
    #[serde(default)]
    pub maintenance_pending_drain: u64,
    /// Minor (soft) page faults of this process over the OS lifetime.
    #[serde(default)]
    pub page_faults_minor: Option<u64>,
    /// Major (hard) page faults of this process over the OS lifetime.
    #[serde(default)]
    pub page_faults_major: Option<u64>,
    /// Resident set size in bytes (Linux only; `None` elsewhere).
    #[serde(default)]
    pub rss_bytes: Option<u64>,
    /// Live threads of this process (Linux only; `None` elsewhere).
    #[serde(default)]
    pub num_threads: Option<u64>,
    /// Open file descriptors of this process (Linux only; `None` elsewhere).
    #[serde(default)]
    pub open_fds: Option<u64>,
    /// Sum of `maintenance_error_count` over all loaded collections.
    #[serde(default)]
    pub maintenance_error_count: u64,
    /// Newest `last_maintenance_error_unix_ms` over all collections, 0 when none.
    #[serde(default)]
    pub maintenance_last_error_unix_ms: u64,
    /// Disk usage of the engine root filesystem (unix only; `None`
    /// elsewhere, incl. wasm and Windows).
    #[serde(default)]
    pub disk: Option<DiskUsage>,
    /// Configured engine-wide memory budget in bytes, `None` when unbounded.
    #[serde(default)]
    pub memory_budget_bytes: Option<u64>,
    /// Sum of per-collection admission estimates charged to the engine
    /// account.
    #[serde(default)]
    pub memory_used_bytes: u64,
    /// Bytes temporarily reserved by in-flight writes and builds.
    #[serde(default)]
    pub memory_reserved_bytes: u64,
    /// Whether committed usage plus reservations exceeds the configured
    /// budget.
    #[serde(default)]
    pub memory_over_budget: bool,
}

impl MaintenanceStatus {
    /// Render durability/health as OpenMetrics gauges/counters. Pure formatting.
    /// LSNs and byte counts are gauges (current water marks); the error count
    /// is a counter. Per-segment water marks stay in JSON only to bound cardinality.
    pub fn to_openmetrics(&self, prefix: &str, labels: &str) -> String {
        let mut out = String::with_capacity(512);
        let gauge = |out: &mut String, name: &str, value: f64| {
            let rendered = if value.fract() == 0.0 && value.abs() < 9.0e15 {
                format!("{}", value as i64)
            } else {
                format!("{value}")
            };
            out.push_str(&format!("# TYPE {prefix}_{name} gauge\n"));
            out.push_str(&format!("{prefix}_{name}{{{labels}}} {rendered}\n"));
        };
        let counter = |out: &mut String, name: &str, value: u64| {
            out.push_str(&format!("# TYPE {prefix}_{name} counter\n"));
            out.push_str(&format!("{prefix}_{name}_total{{{labels}}} {value}\n"));
        };
        gauge(
            &mut out,
            "maintenance_healthy",
            if self.healthy { 1.0 } else { 0.0 },
        );
        gauge(
            &mut out,
            "maintenance_persisted_lsn",
            self.persisted_lsn as f64,
        );
        gauge(&mut out, "maintenance_wal_bytes", self.wal_bytes as f64);
        gauge(
            &mut out,
            "maintenance_gate_wait_ms",
            self.gate_wait_ms as f64,
        );
        gauge(
            &mut out,
            "maintenance_quota_used_bytes",
            self.quota_used_bytes as f64,
        );
        gauge(
            &mut out,
            "maintenance_resident_bytes",
            self.resident_bytes as f64,
        );
        gauge(
            &mut out,
            "maintenance_quota_soft_exceeded",
            if self.quota_soft_exceeded { 1.0 } else { 0.0 },
        );
        counter(&mut out, "maintenance_errors", self.maintenance_error_count);
        out.push_str("# EOF\n");
        out
    }
}

impl ProcessMetrics {
    /// Render process gauges/counters as OpenMetrics text. Pure formatting.
    /// Queue depths, RSS, fds, threads and disk figures are gauges (current
    /// values); page faults and maintenance errors are monotonic counters.
    pub fn to_openmetrics(&self, prefix: &str, labels: &str) -> String {
        let mut out = String::with_capacity(1024);
        let gauge = |out: &mut String, name: &str, value: f64| {
            let rendered = if value.fract() == 0.0 && value.abs() < 9.0e15 {
                format!("{}", value as i64)
            } else {
                format!("{value}")
            };
            out.push_str(&format!("# TYPE {prefix}_{name} gauge\n"));
            out.push_str(&format!("{prefix}_{name}{{{labels}}} {rendered}\n"));
        };
        let counter = |out: &mut String, name: &str, value: u64| {
            out.push_str(&format!("# TYPE {prefix}_{name} counter\n"));
            let sample = if name.ends_with("_total") {
                name.to_string()
            } else {
                format!("{name}_total")
            };
            out.push_str(&format!("{prefix}_{sample}{{{labels}}} {value}\n"));
        };
        gauge(&mut out, "uptime_seconds", self.uptime_ms as f64 / 1e3);
        gauge(
            &mut out,
            "maintenance_jobs_pending",
            self.maintenance_jobs_pending as f64,
        );
        gauge(
            &mut out,
            "maintenance_pending_build",
            self.maintenance_pending_build as f64,
        );
        gauge(
            &mut out,
            "maintenance_pending_checkpoint",
            self.maintenance_pending_checkpoint as f64,
        );
        gauge(
            &mut out,
            "maintenance_pending_compact",
            self.maintenance_pending_compact as f64,
        );
        gauge(
            &mut out,
            "maintenance_pending_drain",
            self.maintenance_pending_drain as f64,
        );
        if let Some(minor) = self.page_faults_minor {
            counter(&mut out, "page_faults_minor", minor);
        }
        if let Some(major) = self.page_faults_major {
            counter(&mut out, "page_faults_major", major);
        }
        if let Some(rss) = self.rss_bytes {
            gauge(&mut out, "rss_bytes", rss as f64);
        }
        if let Some(threads) = self.num_threads {
            gauge(&mut out, "num_threads", threads as f64);
        }
        if let Some(fds) = self.open_fds {
            gauge(&mut out, "open_fds", fds as f64);
        }
        counter(&mut out, "maintenance_errors", self.maintenance_error_count);
        if let Some(disk) = &self.disk {
            gauge(&mut out, "disk_total_bytes", disk.total_bytes as f64);
            gauge(&mut out, "disk_avail_bytes", disk.avail_bytes as f64);
            gauge(&mut out, "disk_used_ratio", disk.used_ratio);
        }
        if let Some(budget) = self.memory_budget_bytes {
            gauge(&mut out, "memory_budget_bytes", budget as f64);
        }
        gauge(&mut out, "memory_used_bytes", self.memory_used_bytes as f64);
        gauge(
            &mut out,
            "memory_reserved_bytes",
            self.memory_reserved_bytes as f64,
        );
        gauge(
            &mut out,
            "memory_over_budget",
            if self.memory_over_budget { 1.0 } else { 0.0 },
        );
        out.push_str("# EOF\n");
        out
    }
}

impl HealthStatus {
    /// A healthy report with no message.
    pub fn healthy(engine_name: impl Into<String>, engine_version: impl Into<String>) -> Self {
        Self {
            is_healthy: true,
            engine_name: engine_name.into(),
            engine_version: engine_version.into(),
            message: None,
        }
    }

    /// An unhealthy report carrying the failure `message`.
    pub fn unhealthy(
        engine_name: impl Into<String>,
        engine_version: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            is_healthy: false,
            engine_name: engine_name.into(),
            engine_version: engine_version.into(),
            message: Some(message.into()),
        }
    }
}

/// Outcome of an upsert: optional operation id plus its durability status.
#[derive(Debug, Clone, Serialize, Deserialize)]

pub struct UpsertResult {
    /// Operation id when the engine assigned one, `None` otherwise.
    pub operation_id: Option<u64>,
    /// Durability status of the upsert.
    pub status: UpsertStatus,
}

/// `Completed` is durably committed; `Acknowledged` is queued in the WAL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UpsertStatus {
    /// Write is durably committed and visible in every segment.
    Completed,
    /// Write is queued in the WAL but not yet flushed to segments.
    Acknowledged,
}

/// Outcome of a delete: optional operation id plus the deleted count.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeleteResult {
    /// Operation id echoed back when the write was acknowledged durably.
    pub operation_id: Option<u64>,
    /// Best-effort estimate of the number of deleted points.
    ///
    /// The engine reports exact counts; callers must not rely on this value
    /// for accounting.
    pub deleted_count: u64,
}
