use serde::{Deserialize, Serialize};

use crate::error::{Result, VectorSearchError};

use super::{CompressionRatio, Memory};

/// Quantization method. `memory` selects placement; `None` means following
/// the main storage placement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum QuantizationType {
    /// Per-dimension scalar (int8) quantization.
    Scalar {
        /// Quantile clip used before scaling; `None` uses the full range.
        quantile: Option<f32>,
        /// Memory placement of the quantized data; `None` follows storage.
        #[serde(default)]
        memory: Option<Memory>,
    },
    /// Product quantization with a fixed compression ratio.
    Product {
        /// Target compression ratio (e.g. x8, x16).
        compression: CompressionRatio,
        /// Memory placement of the quantized data; `None` follows storage.
        #[serde(default)]
        memory: Option<Memory>,
    },
    /// One-bit binary quantization.
    Binary {
        /// Memory placement of the quantized data; `None` follows storage.
        #[serde(default)]
        memory: Option<Memory>,
    },
}

/// HNSW quantization settings: scalar, product or binary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantizationConfig {
    /// Which quantization method to apply.
    pub quant_type: QuantizationType,
}

impl QuantizationConfig {
    /// Scalar quantization with the given quantile.
    pub fn scalar(quantile: f32) -> Self {
        Self {
            quant_type: QuantizationType::Scalar {
                quantile: Some(quantile),
                memory: None,
            },
        }
    }

    /// Product quantization with the given compression ratio.
    pub fn product(compression: CompressionRatio) -> Self {
        Self {
            quant_type: QuantizationType::Product {
                compression,
                memory: None,
            },
        }
    }

    /// One-bit-per-dimension binary quantization.
    pub fn binary() -> Self {
        Self {
            quant_type: QuantizationType::Binary { memory: None },
        }
    }

    /// Sets the quantized-data placement tier.
    pub fn with_memory(mut self, memory: Memory) -> Self {
        match &mut self.quant_type {
            QuantizationType::Scalar { memory: m, .. }
            | QuantizationType::Product { memory: m, .. }
            | QuantizationType::Binary { memory: m } => *m = Some(memory),
        }
        self
    }

    /// Requested placement; `None` means following the main storage.
    pub fn memory_placement(&self) -> Option<Memory> {
        match &self.quant_type {
            QuantizationType::Scalar { memory, .. }
            | QuantizationType::Product { memory, .. }
            | QuantizationType::Binary { memory } => *memory,
        }
    }
    /// The scalar quantile, defaulting to 0.99 when unset.
    pub fn quantile_or_default(&self) -> f32 {
        match &self.quant_type {
            QuantizationType::Scalar { quantile, .. } => quantile.unwrap_or(0.99),
            _ => 0.99,
        }
    }

    /// Checks the quantile range and PQ divisibility for `dim`.
    pub fn validate(&self, dim: usize) -> Result<()> {
        match &self.quant_type {
            QuantizationType::Scalar { quantile, .. } => {
                if let Some(q) = quantile {
                    if !q.is_finite() || *q < 0.5 || *q > 1.0 {
                        return Err(VectorSearchError::InvalidConfig(format!(
                            "scalar quantization quantile {q} must be in [0.5,1.0]"
                        )));
                    }
                }
            }
            QuantizationType::Product { compression, .. } => {
                let m = compression.pq_m(dim);
                if m == 0 || !dim.is_multiple_of(m) {
                    return Err(VectorSearchError::InvalidConfig(format!(
                        "product quantization dim {dim} not divisible by M={m} for compression {compression:?}"
                    )));
                }
            }
            QuantizationType::Binary { .. } => {}
        }
        Ok(())
    }

    /// Compressed bytes each vector occupies under this scheme.
    pub fn quant_bytes_per_vector(&self, dim: usize) -> usize {
        match &self.quant_type {
            QuantizationType::Scalar { .. } => dim,
            QuantizationType::Binary { .. } => dim.div_ceil(8),
            QuantizationType::Product { compression, .. } => compression.pq_m(dim),
        }
    }

    /// True for product quantization.
    pub fn is_product(&self) -> bool {
        matches!(self.quant_type, QuantizationType::Product { .. })
    }
}
