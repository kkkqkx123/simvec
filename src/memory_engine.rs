//! In-memory vector engine for the browser form.
//!
//! Session-local exact-scan engine with no filesystem, no background
//! threads, and no parallel runtime. It shares the crate-wide type,
//! distance-score, and filter semantics with the native engine so the
//! same JSON shapes work on both forms.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;

use crate::error::{Result, VectorSearchError};
use crate::types::{
    CollectionConfig, Payload, PayloadSchemaType, PointId, SearchQuery, VectorPoint,
};

mod lifecycle;
mod maintenance;
mod payload;
mod points;
mod search;
mod snapshot;
mod txn;

fn validate_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
    {
        return Err(VectorSearchError::InvalidCollectionName(name.to_string()));
    }
    Ok(())
}

fn validate_space_data(
    space: &crate::types::VectorSpaceConfig,
    name: &str,
    data: &crate::types::VectorData,
) -> Result<()> {
    use crate::types::VectorSpaceConfig;
    if data.kind() != space.kind() {
        return Err(VectorSearchError::InvalidConfig(format!(
            "space {name:?} kind is {}, payload kind is {}",
            space.kind().as_name(),
            data.kind().as_name()
        )));
    }
    let max_vectors = match space {
        VectorSpaceConfig::Dense {
            multi_config: Some(multi),
            ..
        } => multi.max_vectors_per_point,
        _ => 1,
    };
    data.validate(space.vector_size(), max_vectors)
}

fn validate_point(
    config: &CollectionConfig,
    point: &VectorPoint,
    existing: Option<&VectorPoint>,
) -> Result<()> {
    use crate::types::DEFAULT_VECTOR_NAME;
    if !config.is_named_layout() {
        if point.vectors.len() != 1 || !point.vectors.contains_key(DEFAULT_VECTOR_NAME) {
            return Err(VectorSearchError::InvalidConfig(
                "single-space points must carry one vector under the default space".to_string(),
            ));
        }
        let space = config
            .default_space()
            .or_else(|| config.vectors.values().next())
            .ok_or_else(|| {
                VectorSearchError::InvalidConfig(
                    "collection has no declared vector space".to_string(),
                )
            })?;
        let data = point.data().ok_or_else(|| {
            VectorSearchError::InvalidConfig("missing default-space vector".to_string())
        })?;
        return validate_space_data(space, DEFAULT_VECTOR_NAME, data);
    }
    if point.vectors.is_empty() {
        return Err(VectorSearchError::InvalidConfig(
            "named collection upserts must carry named-space vectors".to_string(),
        ));
    }
    if point.vectors.len() == 1 && point.vectors.contains_key(DEFAULT_VECTOR_NAME) {
        return Err(VectorSearchError::InvalidConfig(
            "named collection upserts must target declared named spaces".to_string(),
        ));
    }
    if existing.is_none() && point.vectors.len() != config.vectors.len() {
        return Err(VectorSearchError::InvalidConfig(format!(
            "named point carries {} spaces but the collection declares {}",
            point.vectors.len(),
            config.vectors.len()
        )));
    }
    for (name, data) in &point.vectors {
        let space = config.vectors.get(name).ok_or_else(|| {
            VectorSearchError::InvalidConfig(format!("unknown named-vector space {name}"))
        })?;
        validate_space_data(space, name, data)?;
    }
    Ok(())
}

fn project_payload(payload: Option<Payload>, query: &SearchQuery) -> Option<Payload> {
    let mut payload = payload?;
    if let Some(sel) = &query.payload_selector {
        if let Some(include) = &sel.include {
            payload.retain(|k, _| include.contains(k));
        }
        if let Some(exclude) = &sel.exclude {
            for k in exclude {
                payload.remove(k);
            }
        }
    }
    Some(payload)
}

#[derive(Debug)]
struct MemoryCollection {
    config: CollectionConfig,
    points: HashMap<PointId, VectorPoint>,
    payload_indexes: Vec<(String, PayloadSchemaType)>,
    /// Serialized payload bytes currently held by all points.
    payload_bytes: u64,
    /// Operational counters for this collection; mirrors the native
    /// stores' `Metrics` so `collection_metrics` is honest on wasm too.
    metrics: crate::metrics::Metrics,
}

/// Start timing one operation. On wasm32 (no `Instant::now`) this is a
/// no-op and [`op_elapsed`] reports zero.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn op_start() -> std::time::Instant {
    std::time::Instant::now()
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn op_start() {}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn op_elapsed(started: std::time::Instant) -> std::time::Duration {
    started.elapsed()
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn op_elapsed((): ()) -> std::time::Duration {
    std::time::Duration::ZERO
}

/// One coordinated transaction operation for the memory form.
#[derive(Debug, Clone)]
pub enum MemoryTxnOp {
    Upsert {
        collection: String,
        point: VectorPoint,
    },
    Delete {
        collection: String,
        point_id: PointId,
    },
}

/// Versioned whole-engine snapshot for caller-managed persistence.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MemorySnapshotCollection {
    pub name: String,
    pub config: CollectionConfig,
    pub points: Vec<VectorPoint>,
    pub payload_indexes: Vec<(String, PayloadSchemaType)>,
}

/// Exported snapshot envelope. Version stays fixed for this form.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MemorySnapshot {
    pub version: u32,
    pub collections: Vec<MemorySnapshotCollection>,
}

impl MemoryCollection {
    fn live_count(&self) -> u64 {
        self.points.len() as u64
    }

    fn per_point_bytes(&self) -> u64 {
        use crate::types::VectorSpaceConfig;
        let vector_bytes: u64 = self
            .config
            .vectors
            .values()
            .map(|space| match space {
                VectorSpaceConfig::Dense {
                    vector_size,
                    multi_config,
                    ..
                } => {
                    let count = multi_config
                        .map_or(1u64, |multi| {
                            u64::try_from(multi.max_vectors_per_point.max(1)).unwrap_or(u64::MAX)
                        });
                    (u64::try_from(*vector_size).unwrap_or(u64::MAX))
                        .saturating_mul(count)
                        .saturating_mul(4)
                }
                VectorSpaceConfig::Sparse { .. } => 64,
            })
            .sum();
        vector_bytes.saturating_add(1024)
    }

    /// Admission estimate: fixed per-point vector/overhead bytes plus the
    /// serialized payload bytes of every live point.
    fn quota_used_bytes(&self) -> u64 {
        self.live_count()
            .saturating_mul(self.per_point_bytes())
            .saturating_add(self.payload_bytes)
    }

    fn check_byte_quota(&self, collection: &str, projected: u64) -> Result<()> {
        if self.config.soft_bytes.is_some_and(|soft| projected > soft) {
            self.metrics.record_quota_soft_hit();
            tracing::warn!(collection = %collection, projected, "memory byte soft quota crossed");
        }
        if let Some(hard) = self.config.max_bytes {
            if projected > hard {
                self.metrics.record_quota_hard_reject();
                return Err(VectorSearchError::InsufficientSpace {
                    operation: format!("write into {collection}"),
                    needed: projected,
                    available: hard,
                });
            }
        }
        Ok(())
    }
}

fn serialized_payload_bytes(payload: Option<&Payload>) -> u64 {
    payload
        .and_then(|p| serde_json::to_vec(p).ok())
        .map_or(0, |bytes| bytes.len() as u64)
}

/// Session-local engine. All operations are synchronous and apply inline.
#[derive(Debug)]
pub struct MemoryEngine {
    collections: RwLock<HashMap<String, MemoryCollection>>,
    revision: AtomicU64,
    /// Unix millis when this engine was created; anchors process uptime
    /// (0 on wasm32, which has no wall clock).
    started_unix_ms: u64,
}

impl Default for MemoryEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryEngine {
    fn bump_revision(&self) {
        self.revision.fetch_add(1, Ordering::SeqCst);
    }

    /// Monotonic counter advanced by every state-changing mutation.
    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::SeqCst)
    }

    /// Create an empty engine with no collections.
    pub fn new() -> Self {
        Self {
            collections: RwLock::new(HashMap::new()),
            revision: AtomicU64::new(0),
            started_unix_ms: crate::metrics::unix_ms_now(),
        }
    }

    fn with_collection<R>(
        &self,
        name: &str,
        f: impl FnOnce(&MemoryCollection) -> Result<R>,
    ) -> Result<R> {
        let guard = self
            .collections
            .read()
            .map_err(|_| VectorSearchError::Internal("memory engine lock poisoned".to_string()))?;
        let collection = guard
            .get(name)
            .ok_or_else(|| VectorSearchError::CollectionNotFound(name.to_string()))?;
        f(collection)
    }

    fn with_collection_mut<R>(
        &self,
        name: &str,
        f: impl FnOnce(&mut MemoryCollection) -> Result<R>,
    ) -> Result<R> {
        let mut guard = self
            .collections
            .write()
            .map_err(|_| VectorSearchError::Internal("memory engine lock poisoned".to_string()))?;
        let collection = guard
            .get_mut(name)
            .ok_or_else(|| VectorSearchError::CollectionNotFound(name.to_string()))?;
        f(collection)
    }
}

#[cfg(test)]
#[path = "memory_engine_tests.rs"]
mod tests;
