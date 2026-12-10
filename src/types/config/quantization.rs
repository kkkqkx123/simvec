use serde::{Deserialize, Serialize};

use crate::error::{Result, VectorSearchError};

use super::{CompressionRatio, Memory};

/// Bit width of a binary-quantized vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BinaryQuantizationEncoding {
    #[default]
    OneBit,
    TwoBits,
    OneAndHalfBits,
}

impl BinaryQuantizationEncoding {
    pub fn as_name(self) -> &'static str {
        match self {
            Self::OneBit => "one_bit",
            Self::TwoBits => "two_bits",
            Self::OneAndHalfBits => "one_and_half_bits",
        }
    }
}

/// Query-side encoding for asymmetric binary search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BinaryQuantizationQueryEncoding {
    #[default]
    Default,
    Binary,
    Scalar4Bits,
    Scalar8Bits,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
/// Quantization method. The `always_ram` flag on every variant is a
/// Qdrant-compat reserved bit; `memory` overrides it when set and `None`
/// means following the main storage placement.
pub enum QuantizationType {
    Scalar {
        quantile: Option<f32>,
        always_ram: Option<bool>,
        #[serde(default)]
        memory: Option<Memory>,
    },
    Product {
        compression: CompressionRatio,
        always_ram: Option<bool>,
        #[serde(default)]
        memory: Option<Memory>,
    },
    Binary {
        always_ram: Option<bool>,
        #[serde(default)]
        encoding: Option<BinaryQuantizationEncoding>,
        #[serde(default)]
        query_encoding: Option<BinaryQuantizationQueryEncoding>,
        #[serde(default)]
        memory: Option<Memory>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantizationConfig {
    pub quant_type: QuantizationType,
}

impl QuantizationConfig {
    pub fn scalar(quantile: f32) -> Self {
        Self {
            quant_type: QuantizationType::Scalar {
                quantile: Some(quantile),
                always_ram: Some(true),
                memory: None,
            },
        }
    }

    pub fn product(compression: CompressionRatio) -> Self {
        Self {
            quant_type: QuantizationType::Product {
                compression,
                always_ram: Some(true),
                memory: None,
            },
        }
    }

    pub fn binary() -> Self {
        Self {
            quant_type: QuantizationType::Binary {
                always_ram: Some(true),
                encoding: None,
                query_encoding: None,
                memory: None,
            },
        }
    }

    pub fn binary_with_encoding(encoding: BinaryQuantizationEncoding) -> Self {
        Self {
            quant_type: QuantizationType::Binary {
                always_ram: Some(true),
                encoding: Some(encoding),
                query_encoding: None,
                memory: None,
            },
        }
    }

    pub fn with_always_ram(mut self, always_ram: bool) -> Self {
        match &mut self.quant_type {
            QuantizationType::Scalar { always_ram: ar, .. }
            | QuantizationType::Product { always_ram: ar, .. }
            | QuantizationType::Binary { always_ram: ar, .. } => *ar = Some(always_ram),
        }
        self
    }

    pub fn with_memory(mut self, memory: Memory) -> Self {
        match &mut self.quant_type {
            QuantizationType::Scalar { memory: m, .. }
            | QuantizationType::Product { memory: m, .. }
            | QuantizationType::Binary { memory: m, .. } => *m = Some(memory),
        }
        self
    }

    pub fn with_binary_encoding(mut self, encoding: BinaryQuantizationEncoding) -> Self {
        if let QuantizationType::Binary {
            encoding: slot, ..
        } = &mut self.quant_type
        {
            *slot = Some(encoding);
        }
        self
    }

    pub fn with_binary_query_encoding(mut self, encoding: BinaryQuantizationQueryEncoding) -> Self {
        if let QuantizationType::Binary {
            query_encoding: slot,
            ..
        } = &mut self.quant_type
        {
            *slot = Some(encoding);
        }
        self
    }

    pub fn always_ram(&self) -> bool {
        match &self.quant_type {
            QuantizationType::Scalar { always_ram, .. }
            | QuantizationType::Product { always_ram, .. }
            | QuantizationType::Binary { always_ram, .. } => always_ram.unwrap_or(true),
        }
    }

    /// Requested placement; `None` means following the main storage.
    pub fn memory_placement(&self) -> Option<Memory> {
        let (memory, always_ram) = match &self.quant_type {
            QuantizationType::Scalar {
                memory, always_ram, ..
            }
            | QuantizationType::Product {
                memory, always_ram, ..
            }
            | QuantizationType::Binary {
                memory, always_ram, ..
            } => (*memory, *always_ram),
        };
        memory.or_else(|| always_ram.and_then(|v| v.then_some(Memory::Pinned)))
    }

    pub fn binary_encoding(&self) -> BinaryQuantizationEncoding {
        match &self.quant_type {
            QuantizationType::Binary { encoding, .. } => encoding.unwrap_or_default(),
            _ => BinaryQuantizationEncoding::default(),
        }
    }

    pub fn binary_query_encoding(&self) -> BinaryQuantizationQueryEncoding {
        match &self.quant_type {
            QuantizationType::Binary { query_encoding, .. } => {
                query_encoding.unwrap_or_default()
            }
            _ => BinaryQuantizationQueryEncoding::default(),
        }
    }

    pub fn quantile_or_default(&self) -> f32 {
        match &self.quant_type {
            QuantizationType::Scalar { quantile, .. } => quantile.unwrap_or(0.99),
            _ => 0.99,
        }
    }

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

    pub fn quant_bytes_per_vector(&self, dim: usize) -> usize {
        match &self.quant_type {
            QuantizationType::Scalar { .. } => dim,
            QuantizationType::Binary { .. } => dim.div_ceil(8),
            QuantizationType::Product { compression, .. } => compression.pq_m(dim),
        }
    }

    pub fn is_product(&self) -> bool {
        matches!(self.quant_type, QuantizationType::Product { .. })
    }
}
