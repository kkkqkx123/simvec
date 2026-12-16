//! Local vector search engine.
//!
#![warn(missing_docs)]
//! HNSW-first ANN search with exact-scan fallback. Leaf crate: does not depend on any
//! host project crate and pulls in no networking stack.
//!
//! # Score contract
//!
//! Public scores are **higher is better**; internal distances are lower is
//! better. Every search path preserves this contract, including quantized
//! HNSW traversal, whose candidates are rescored from authoritative vectors.
//!
//! # Example
//!
//! Create a collection, upsert a point, search by cosine similarity:
//!
//! ```
//! use simvec::{CollectionConfig, DistanceMetric, LocalVectorEngine, SearchQuery, TxnOp, VectorPoint};
//!
//! # fn main() -> simvec::Result<()> {
//! let dir = tempfile::tempdir()?;
//! let engine = LocalVectorEngine::open(dir.path())?;
//!
//! let config = CollectionConfig::new(4, DistanceMetric::Cosine);
//! engine.create_collection("docs", &config)?;
//! engine.apply_txn(vec![TxnOp::Upsert {
//!     collection: "docs".into(),
//!     point: VectorPoint::new(1, vec![0.1, 0.2, 0.3, 0.4]),
//! }])?;
//!
//! let hits = engine.search("docs", &SearchQuery::new(vec![0.1, 0.2, 0.3, 0.4], 10))?;
//! assert_eq!(hits[0].id, simvec::PointId::from(1u64));
//! # Ok(())
//! # }
//! ```

pub mod checksum;
/// Distance kernels: naive baseline plus SIMD dispatch.
pub mod distance;
/// Local engine: collections, transactions, maintenance and snapshots.
#[cfg(not(target_arch = "wasm32"))]
pub mod engine;
/// Error types returned by every public entry point.
pub mod error;
/// Payload filter evaluation over [`Payload`](types::Payload) values.
pub mod filter;
/// Filter and condition primitives shared by all collection kinds.
pub mod filter_cond;
/// Internal index plumbing; not part of the public surface.
#[cfg(not(target_arch = "wasm32"))]
mod index;
/// Named multi-space storage: dense, sparse, multi and text spaces.
#[cfg(not(target_arch = "wasm32"))]
pub mod kind_store;
/// In-memory multi-space engine compiled for wasm and native use.
#[cfg(feature = "wasm")]
pub mod memory_engine;
/// Per-collection metrics: counters, latency histograms and windowed summaries.
pub mod metrics;
/// Persistent storage engine for named multi-space collections.
#[cfg(not(target_arch = "wasm32"))]
pub mod named_store;
/// Dense collection storage: segments, WAL, payloads and checkpoints.
#[cfg(not(target_arch = "wasm32"))]
pub mod storage;
/// Configuration and value types for collections, queries and results.
pub mod types;
#[cfg(feature = "wasm")]
pub mod wasm_api;

#[cfg(not(target_arch = "wasm32"))]
pub use engine::{LocalVectorEngine, TxnOp, VectorEngine};
pub use error::VectorEngineError;
pub use error::{EngineResult, Result, VectorSearchError};
pub use metrics::{IndexTier, Metrics, MetricsSnapshot, SearchPath, SearchRetry};
#[cfg(not(target_arch = "wasm32"))]
pub use storage::{restore_snapshot, verify_snapshot};
pub use types::*;

#[cfg(all(feature = "c_api", not(target_arch = "wasm32")))]
pub mod c_api;
