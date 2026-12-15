use std::collections::BTreeMap;

use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::Value;
use simvec::{
    CollectionConfig, FusionConfig, NamedVectorQuery, Payload, PayloadSchemaType, PayloadSelector,
    PointId, QuantizationSearchParams, SearchMode, SearchQuery, TxnOp, VectorData, VectorFilter,
    VectorPoint, DEFAULT_VECTOR_NAME,
};

use crate::error::{CliError, Result};

/// Command-line point shape.
///
/// `vector` and `vectors` are kept as raw JSON so one field can carry a dense
/// array, a sparse posting list or a multi-vector payload (see
/// [`vector_data`]). The older `vector: [..]` shortcut still targets the
/// default space; an explicit `vectors` map always wins over it.
#[derive(Debug, Deserialize)]
struct PointDto {
    id: String,
    #[serde(default)]
    vector: Option<Value>,
    #[serde(default)]
    vectors: BTreeMap<String, Value>,
    #[serde(default)]
    payload: Option<Payload>,
}

impl PointDto {
    fn into_point(self, command: &str) -> Result<VectorPoint> {
        let mut vectors = BTreeMap::new();
        for (space, raw) in self.vectors {
            vectors.insert(space, vector_data(command, &raw)?);
        }
        if vectors.is_empty() {
            let raw = self.vector.ok_or_else(|| {
                CliError::usage(format!(
                    "{command}: point {} has no vector; provide \"vector\" or \"vectors\"",
                    self.id
                ))
            })?;
            vectors.insert(DEFAULT_VECTOR_NAME.to_string(), vector_data(command, &raw)?);
        }
        let mut point = VectorPoint {
            id: PointId::from(self.id.as_str()),
            vectors,
            payload: self.payload,
        };
        point.normalize();
        Ok(point)
    }
}

#[derive(Debug, Deserialize)]
struct NamedVectorQueryDto {
    space: String,
    data: Value,
}

/// Command-line query shape mirroring the JSON accepted by the bindings.
#[derive(Debug, Deserialize)]
struct QueryDto {
    #[serde(default)]
    vector: Option<Value>,
    #[serde(default)]
    data: Option<Value>,
    #[serde(default)]
    target: Option<String>,
    #[serde(default)]
    named_vector: Option<Value>,
    #[serde(default)]
    vectors: Vec<NamedVectorQueryDto>,
    limit: usize,
    #[serde(default)]
    offset: Option<usize>,
    #[serde(default)]
    score_threshold: Option<f32>,
    #[serde(default)]
    filter: Option<VectorFilter>,
    #[serde(default)]
    with_payload: Option<bool>,
    #[serde(default)]
    with_vector: Option<bool>,
    #[serde(default)]
    nprobe: Option<usize>,
    #[serde(default)]
    search_mode: Option<SearchMode>,
    #[serde(default)]
    payload_selector: Option<PayloadSelector>,
    #[serde(default)]
    quantization: Option<QuantizationSearchParams>,
    #[serde(default)]
    fusion: Option<FusionConfig>,
    #[serde(default)]
    vector_spaces: Option<Vec<String>>,
}

impl QueryDto {
    fn into_query(self, command: &str) -> Result<SearchQuery> {
        let vectors = if !self.vectors.is_empty() {
            self.vectors
                .into_iter()
                .map(|target| {
                    Ok(NamedVectorQuery {
                        space: target.space,
                        data: vector_data(command, &target.data)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?
        } else if let (Some(space), Some(data)) = (self.target, self.named_vector) {
            vec![NamedVectorQuery {
                space,
                data: vector_data(command, &data)?,
            }]
        } else if let Some(data) = self.data {
            vec![NamedVectorQuery {
                space: DEFAULT_VECTOR_NAME.to_string(),
                data: vector_data(command, &data)?,
            }]
        } else if let Some(vector) = self.vector {
            vec![NamedVectorQuery {
                space: DEFAULT_VECTOR_NAME.to_string(),
                data: vector_data(command, &vector)?,
            }]
        } else {
            return Err(CliError::usage(format!(
                "{command}: query needs \"vector\", \"data\" or \"vectors\""
            )));
        };
        Ok(SearchQuery {
            vectors,
            limit: self.limit,
            offset: self.offset,
            score_threshold: self.score_threshold,
            filter: self.filter,
            with_payload: self.with_payload,
            with_vector: self.with_vector,
            nprobe: self.nprobe,
            search_mode: self.search_mode,
            payload_selector: self.payload_selector,
            quantization: self.quantization,
            fusion: self.fusion,
            vector_spaces: self.vector_spaces,
        })
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum TxnOpDto {
    Upsert { collection: String, point: PointDto },
    Delete { collection: String, id: String },
}

fn decode<T: DeserializeOwned>(command: &str, text: &str) -> Result<T> {
    serde_json::from_str(text).map_err(|err| CliError::json(command, err))
}

fn as_value(command: &str, text: &str) -> Result<Value> {
    decode(command, text)
}

/// Normalize every accepted vector spelling into [`VectorData`].
///
/// Accepted forms, all equivalent to the engine's typed payloads:
///
/// - `[1, 0, 0]` — dense;
/// - `[[1, 0], [0, 1]]` — multi (the sub-vector length is inferred);
/// - `{"Dense": [1, 0, 0]}`;
/// - `{"Sparse": {"indices": [1, 5], "values": [1.0, 0.5]}}`, or the compact
///   `{"Sparse": [[1, 1.0], [5, 0.5]]}`, or a bare `{"indices": …, "values": …}`;
/// - `{"Multi": {"flat": [1, 0, 0, 1], "dim": 2}}`, or `{"Multi": [[1, 0], [0, 1]]}`.
pub fn vector_data(command: &str, value: &Value) -> Result<VectorData> {
    match value {
        Value::Array(_) => array_vector(command, value),
        Value::Object(map) => {
            if map.len() == 1 {
                if let Some(inner) = map.get("Dense") {
                    return Ok(VectorData::Dense(floats(command, inner, "Dense")?));
                }
                if let Some(inner) = map.get("Sparse") {
                    return sparse_vector(command, inner);
                }
                if let Some(inner) = map.get("Multi") {
                    return multi_vector(command, inner);
                }
            }
            if map.contains_key("indices") || map.contains_key("values") {
                return sparse_vector(command, value);
            }
            Err(CliError::usage(format!(
                "{command}: unsupported vector object; expected Dense, Sparse or Multi"
            )))
        }
        _ => Err(CliError::usage(format!(
            "{command}: vector must be an array or an object"
        ))),
    }
}

/// A bare array is dense when it holds numbers and multi when it holds arrays.
fn array_vector(command: &str, value: &Value) -> Result<VectorData> {
    let items = value.as_array().expect("array checked by caller");
    if items.iter().all(Value::is_number) {
        return Ok(VectorData::Dense(floats(command, value, "vector")?));
    }
    multi_vector(command, value)
}

fn sparse_vector(command: &str, value: &Value) -> Result<VectorData> {
    match value {
        Value::Object(map) => {
            let indices = map.get("indices").ok_or_else(|| {
                CliError::usage(format!("{command}: sparse vector needs indices"))
            })?;
            let values = map
                .get("values")
                .ok_or_else(|| CliError::usage(format!("{command}: sparse vector needs values")))?;
            let indices = u32s(command, indices)?;
            let values = floats(command, values, "sparse values")?;
            if indices.len() != values.len() {
                return Err(CliError::usage(format!(
                    "{command}: sparse indices and values differ in length"
                )));
            }
            Ok(VectorData::Sparse { indices, values })
        }
        Value::Array(pairs) => {
            let mut indices = Vec::with_capacity(pairs.len());
            let mut values = Vec::with_capacity(pairs.len());
            for pair in pairs {
                let items = pair
                    .as_array()
                    .filter(|items| items.len() == 2)
                    .ok_or_else(|| {
                        CliError::usage(format!(
                            "{command}: sparse pairs must be [index, value] arrays"
                        ))
                    })?;
                let index = items[0].as_u64().and_then(|n| u32::try_from(n).ok());
                let value = items[1].as_f64();
                let (Some(index), Some(value)) = (index, value) else {
                    return Err(CliError::usage(format!(
                        "{command}: sparse pair needs a u32 index and a numeric value"
                    )));
                };
                indices.push(index);
                values.push(value as f32);
            }
            Ok(VectorData::Sparse { indices, values })
        }
        _ => Err(CliError::usage(format!(
            "{command}: sparse vector must be an object or a pair list"
        ))),
    }
}

fn multi_vector(command: &str, value: &Value) -> Result<VectorData> {
    match value {
        Value::Object(map) => {
            let flat = map
                .get("flat")
                .ok_or_else(|| CliError::usage(format!("{command}: multi vector needs flat")))?;
            let dim = map
                .get("dim")
                .and_then(Value::as_u64)
                .ok_or_else(|| CliError::usage(format!("{command}: multi vector needs dim")))?;
            let flat = floats(command, flat, "multi flat")?;
            let data = VectorData::Multi(
                simvec::MultiVector::try_new(split_flat(&flat, dim as usize)?)
                    .map_err(|err| CliError::invalid(format!("{command}: {err}")))?,
            );
            Ok(data)
        }
        Value::Array(items) => {
            let mut rows = Vec::with_capacity(items.len());
            for item in items {
                rows.push(floats(command, item, "multi sub-vector")?);
            }
            let data = simvec::MultiVector::try_new(rows)
                .map_err(|err| CliError::invalid(format!("{command}: {err}")))?;
            Ok(VectorData::Multi(data))
        }
        _ => Err(CliError::usage(format!(
            "{command}: multi vector must be an object or an array of arrays"
        ))),
    }
}

fn split_flat(flat: &[f32], dim: usize) -> Result<Vec<Vec<f32>>> {
    if dim == 0 || !flat.len().is_multiple_of(dim) {
        return Err(CliError::invalid(format!(
            "multi flat length {} is not a multiple of dim {dim}",
            flat.len()
        )));
    }
    Ok(flat.chunks(dim).map(<[f32]>::to_vec).collect())
}

fn floats(command: &str, value: &Value, what: &str) -> Result<Vec<f32>> {
    let items = value
        .as_array()
        .ok_or_else(|| CliError::usage(format!("{command}: {what} must be an array")))?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let number = item
            .as_f64()
            .ok_or_else(|| CliError::usage(format!("{command}: {what} must hold numbers")))?;
        out.push(number as f32);
    }
    Ok(out)
}

fn u32s(command: &str, value: &Value) -> Result<Vec<u32>> {
    // A scalar index is accepted so the compact pair form can reuse this.
    if let Some(number) = value.as_u64() {
        return u32::try_from(number)
            .map(|index| vec![index])
            .map_err(|_| CliError::usage(format!("{command}: sparse index out of range")));
    }
    let items = value
        .as_array()
        .ok_or_else(|| CliError::usage(format!("{command}: sparse indices must be an array")))?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let number = item
            .as_u64()
            .ok_or_else(|| CliError::usage(format!("{command}: sparse indices must be u32")))?;
        out.push(
            u32::try_from(number)
                .map_err(|_| CliError::usage(format!("{command}: sparse index out of range")))?,
        );
    }
    Ok(out)
}

pub fn config(command: &str, text: Option<&str>) -> Result<CollectionConfig> {
    match text {
        Some(raw) => decode(command, raw),
        None => Ok(CollectionConfig::default()),
    }
}

pub fn points(command: &str, text: &str) -> Result<Vec<VectorPoint>> {
    let value = as_value(command, text)?;
    match value {
        Value::Array(items) => items
            .into_iter()
            .map(|item| point_from_value(command, item))
            .collect(),
        item @ Value::Object(_) => Ok(vec![point_from_value(command, item)?]),
        _ => Err(CliError::usage(format!(
            "{command}: expected a point object or an array of points"
        ))),
    }
}

/// One point from a JSON value; shared by `upsert` and `import`.
pub fn point_from_value(command: &str, value: Value) -> Result<VectorPoint> {
    let dto: PointDto =
        serde_json::from_value(value).map_err(|err| CliError::json(command, err))?;
    dto.into_point(command)
}

pub fn ids(command: &str, text: &str) -> Result<Vec<PointId>> {
    let value = as_value(command, text)?;
    let raw = match value {
        Value::Array(items) => items
            .into_iter()
            .map(|item| {
                item.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| CliError::usage(format!("{command}: ids must be strings")))
            })
            .collect::<Result<Vec<_>>>()?,
        Value::String(id) => vec![id],
        _ => {
            return Err(CliError::usage(format!(
                "{command}: expected an id string or an array of id strings"
            )))
        }
    };
    Ok(raw.iter().map(|id| PointId::from(id.as_str())).collect())
}

pub fn query(command: &str, text: &str) -> Result<SearchQuery> {
    decode::<QueryDto>(command, text)?.into_query(command)
}

pub fn filter(command: &str, text: &str) -> Result<VectorFilter> {
    decode(command, text)
}

pub fn payload(command: &str, text: &str) -> Result<Payload> {
    decode(command, text)
}

pub fn value(command: &str, text: &str) -> Result<Value> {
    as_value(command, text)
}

pub fn strings(command: &str, text: &str) -> Result<Vec<String>> {
    decode(command, text)
}

pub fn vectors(command: &str, text: &str) -> Result<BTreeMap<String, VectorData>> {
    let raw: BTreeMap<String, Value> = decode(command, text)?;
    raw.into_iter()
        .map(|(space, value)| Ok((space, vector_data(command, &value)?)))
        .collect()
}

pub fn txn_ops(command: &str, text: &str) -> Result<Vec<TxnOp>> {
    let items: Vec<TxnOpDto> = decode(command, text)?;
    items
        .into_iter()
        .map(|item| match item {
            TxnOpDto::Upsert { collection, point } => Ok(TxnOp::Upsert {
                collection,
                point: point.into_point(command)?,
            }),
            TxnOpDto::Delete { collection, id } => Ok(TxnOp::Delete {
                collection,
                point_id: PointId::from(id.as_str()),
            }),
        })
        .collect()
}

pub fn schema(command: &str, text: &str) -> Result<PayloadSchemaType> {
    match text.trim().to_ascii_lowercase().as_str() {
        "keyword" => Ok(PayloadSchemaType::Keyword),
        "integer" => Ok(PayloadSchemaType::Integer),
        "float" => Ok(PayloadSchemaType::Float),
        "text" => Ok(PayloadSchemaType::Text),
        "bool" => Ok(PayloadSchemaType::Bool),
        "geo" => Ok(PayloadSchemaType::Geo),
        "datetime" => Ok(PayloadSchemaType::Datetime),
        "uuid" => Ok(PayloadSchemaType::Uuid),
        _ => Err(CliError::usage(format!(
            "{command}: unknown schema: {text}; expected keyword|integer|float|text|bool|geo|datetime|uuid"
        ))),
    }
}
