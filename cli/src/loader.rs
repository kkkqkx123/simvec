//! Flat-file import/export for the shell.
//!
//! Import accepts JSON (one array), JSONL (one point per line) and CSV; export
//! writes the same three shapes. Records use the point shape the shell already
//! accepts, so an export can be fed back to `import` unchanged.

use std::collections::BTreeMap;
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{json, Map, Value};
use simvec::{PointId, VectorData, VectorPoint, DEFAULT_VECTOR_NAME};

use crate::dto;
use crate::error::{CliError, Result};

/// Set once the batch runner owns stdin; see [`read_source`].
static STDIN_CLAIMED: AtomicBool = AtomicBool::new(false);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataFormat {
    Auto,
    Json,
    Jsonl,
    Csv,
}

impl DataFormat {
    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().as_str() {
            "auto" => Some(DataFormat::Auto),
            "json" => Some(DataFormat::Json),
            "jsonl" | "ndjson" => Some(DataFormat::Jsonl),
            "csv" => Some(DataFormat::Csv),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            DataFormat::Auto => "auto",
            DataFormat::Json => "json",
            DataFormat::Jsonl => "jsonl",
            DataFormat::Csv => "csv",
        }
    }

    /// Resolve `Auto` from the file extension, defaulting to JSONL (the shape
    /// exports are written in and the one that streams line by line).
    pub fn resolve(self, path: &str) -> Self {
        if self != DataFormat::Auto {
            return self;
        }
        let lower = path.to_ascii_lowercase();
        if lower.ends_with(".json") {
            DataFormat::Json
        } else if lower.ends_with(".csv") || lower.ends_with(".tsv") {
            DataFormat::Csv
        } else {
            DataFormat::Jsonl
        }
    }
}

pub struct ImportOptions {
    pub format: DataFormat,
    pub id_field: String,
    pub vector_field: String,
    pub vector_sep: char,
    pub space: Option<String>,
    pub batch_size: usize,
    /// Restore CSV cells that look like JSON scalars to numbers/booleans/null.
    /// Off by default: an export must import back byte-identical.
    pub infer_types: bool,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            format: DataFormat::Auto,
            id_field: "id".to_string(),
            vector_field: "vector".to_string(),
            vector_sep: ';',
            space: None,
            batch_size: 1000,
            infer_types: false,
        }
    }
}

/// Parse a whole import file into points.
pub fn read_points(command: &str, text: &str, options: &ImportOptions) -> Result<Vec<VectorPoint>> {
    match options.format {
        DataFormat::Auto | DataFormat::Jsonl => read_jsonl(command, text),
        DataFormat::Json => read_json(command, text),
        DataFormat::Csv => read_csv(command, text, options),
    }
}

/// JSON: one array of points, or a single point object.
pub fn read_json(command: &str, text: &str) -> Result<Vec<VectorPoint>> {
    dto::points(command, text)
}

/// JSONL: one point object per line; blank lines and `#` comments are skipped
/// so an exported file can be annotated by hand.
pub fn read_jsonl(command: &str, text: &str) -> Result<Vec<VectorPoint>> {
    let mut points = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let value: Value = serde_json::from_str(trimmed).map_err(|err| {
            CliError::usage(format!(
                "{command}: line {}: invalid JSON: {err}",
                index + 1
            ))
        })?;
        points.push(dto::point_from_value(command, value)?);
    }
    Ok(points)
}

/// CSV: `id_field` names the point id, `vector_field` carries the vector
/// (a JSON array, or numbers joined by `--vector-sep`), a `payload` column may
/// hold a JSON object, and every other column becomes a string payload field.
fn read_csv(command: &str, text: &str, options: &ImportOptions) -> Result<Vec<VectorPoint>> {
    let records = parse_csv(text);
    let mut rows = records.into_iter();
    let header = rows.next().ok_or_else(|| {
        CliError::usage(format!(
            "{command}: CSV input is empty (a header row is required)"
        ))
    })?;
    let id_at = header.iter().position(|name| name == &options.id_field);
    let vector_at = header.iter().position(|name| name == &options.vector_field);
    let (Some(id_at), Some(vector_at)) = (id_at, vector_at) else {
        return Err(CliError::usage(format!(
            "{command}: CSV needs \"{}\" (id) and \"{}\" (vector) columns; found [{}]",
            options.id_field,
            options.vector_field,
            header.join(", ")
        )));
    };
    let mut points = Vec::new();
    for (index, record) in rows.enumerate() {
        if record.iter().all(|cell| cell.trim().is_empty()) {
            continue;
        }
        let id = record.get(id_at).map(String::as_str).unwrap_or("").trim();
        if id.is_empty() {
            return Err(CliError::usage(format!(
                "{command}: CSV row {} has an empty id",
                index + 2
            )));
        }
        let raw_vector = record
            .get(vector_at)
            .map(String::as_str)
            .unwrap_or("")
            .trim();
        let data = parse_csv_vector(command, raw_vector, options.vector_sep)?;
        let mut payload = Map::new();
        for (column, name) in header.iter().enumerate() {
            if column == id_at || column == vector_at {
                continue;
            }
            let cell = record.get(column).map(String::as_str).unwrap_or("").trim();
            if name == "payload" {
                if cell.is_empty() {
                    continue;
                }
                let value: Value = serde_json::from_str(cell).map_err(|err| {
                    CliError::usage(format!(
                        "{command}: CSV row {}: payload is not JSON: {err}",
                        index + 2
                    ))
                })?;
                let Value::Object(map) = value else {
                    return Err(CliError::usage(format!(
                        "{command}: CSV row {}: payload must be a JSON object",
                        index + 2
                    )));
                };
                for (key, value) in map {
                    payload.insert(key, value);
                }
                continue;
            }
            if !cell.is_empty() {
                let value = if options.infer_types {
                    infer_scalar(cell)
                } else {
                    Value::String(cell.to_string())
                };
                // `null` means "this field is absent", not "a null payload".
                if !value.is_null() {
                    payload.insert(name.clone(), value);
                }
            }
        }
        let space = options
            .space
            .clone()
            .unwrap_or_else(|| DEFAULT_VECTOR_NAME.to_string());
        let mut point = VectorPoint {
            id: PointId::from(id),
            vectors: BTreeMap::from([(space, data)]),
            payload: if payload.is_empty() {
                None
            } else {
                Some(payload.into_iter().collect())
            },
        };
        point.normalize();
        points.push(point);
    }
    Ok(points)
}

/// Best-effort JSON scalar for one CSV cell.
///
/// Only whole-cell matches count, and digit runs with a leading zero stay
/// strings: an identifier such as `007` must not silently become `7`.
fn infer_scalar(cell: &str) -> Value {
    match cell {
        "true" => return Value::Bool(true),
        "false" => return Value::Bool(false),
        "null" => return Value::Null,
        _ => {}
    }
    if has_leading_zero(cell) {
        return Value::String(cell.to_string());
    }
    if let Ok(int) = cell.parse::<i64>() {
        return Value::from(int);
    }
    if let Ok(float) = cell.parse::<f64>() {
        if float.is_finite() {
            return Value::from(float);
        }
    }
    Value::String(cell.to_string())
}

fn has_leading_zero(cell: &str) -> bool {
    let digits = cell.strip_prefix('-').unwrap_or(cell);
    digits.len() > 1
        && digits.starts_with('0')
        && !digits.starts_with("0.")
        && digits.chars().all(|c| c.is_ascii_digit())
}

fn parse_csv_vector(command: &str, cell: &str, separator: char) -> Result<VectorData> {
    if cell.is_empty() {
        return Err(CliError::usage(format!(
            "{command}: CSV row has an empty vector cell"
        )));
    }
    if cell.starts_with('[') || cell.starts_with('{') {
        let value: Value = serde_json::from_str(cell)
            .map_err(|err| CliError::usage(format!("{command}: CSV vector is not JSON: {err}")))?;
        return dto::vector_data(command, &value);
    }
    let mut floats = Vec::new();
    for part in cell.split(separator) {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let value: f32 = part.parse().map_err(|err| {
            CliError::usage(format!("{command}: invalid vector number {part:?}: {err}"))
        })?;
        floats.push(value);
    }
    if floats.is_empty() {
        return Err(CliError::usage(format!(
            "{command}: CSV vector cell has no numbers"
        )));
    }
    Ok(VectorData::Dense(floats))
}

/// RFC4180 reader: quoted fields, doubled quotes, embedded newlines and CRLF.
pub fn parse_csv(text: &str) -> Vec<Vec<String>> {
    let mut records = Vec::new();
    let mut record: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if quoted {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    quoted = false;
                }
            } else {
                field.push(ch);
            }
            continue;
        }
        match ch {
            '"' => quoted = true,
            ',' => record.push(std::mem::take(&mut field)),
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                record.push(std::mem::take(&mut field));
                records.push(std::mem::take(&mut record));
            }
            '\n' => {
                record.push(std::mem::take(&mut field));
                records.push(std::mem::take(&mut record));
            }
            other => field.push(other),
        }
    }
    if !field.is_empty() || !record.is_empty() {
        record.push(field);
        records.push(record);
    }
    records
}

fn escape_csv(text: &str) -> String {
    if text.contains(['"', ',', '\n', '\r']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_string()
    }
}

/// Typed payload as the JSON shape the shell accepts for a vector.
fn data_to_json(data: &VectorData) -> Value {
    match data {
        VectorData::Dense(values) => json!({ "Dense": values }),
        VectorData::Sparse { indices, values } => {
            json!({ "Sparse": { "indices": indices, "values": values } })
        }
        VectorData::Multi(multi) => json!({ "Multi": { "flat": multi.flat, "dim": multi.dim } }),
    }
}

/// Serialize one point for export. `vectors` is always used (never the dense
/// `vector` shortcut) so a round-trip keeps every declared space.
///
/// Empty dense payloads are dropped: a read that asked for no vectors comes
/// back with a `Dense([])` placeholder, which must not turn into an empty
/// vector on the way out.
pub fn point_to_json(point: &VectorPoint) -> Value {
    let vectors: Map<String, Value> = point
        .vectors
        .iter()
        .filter(|(_, data)| !matches!(data, VectorData::Dense(values) if values.is_empty()))
        .map(|(space, data)| (space.clone(), data_to_json(data)))
        .collect();
    let mut object = Map::new();
    object.insert("id".to_string(), Value::String(point.id.to_string()));
    if !vectors.is_empty() {
        object.insert("vectors".to_string(), Value::Object(vectors));
    }
    if let Some(payload) = &point.payload {
        object.insert(
            "payload".to_string(),
            serde_json::to_value(payload).unwrap_or(Value::Null),
        );
    }
    Value::Object(object)
}

/// Write points as JSON (array), JSONL, or CSV.
///
/// CSV covers single-space collections only: a named layout would need one
/// column per space, which is what JSONL is for.
pub fn write_points<W: Write>(
    writer: &mut W,
    points: &[VectorPoint],
    format: DataFormat,
    single_space: bool,
) -> Result<()> {
    match format {
        DataFormat::Json => {
            let values: Vec<Value> = points.iter().map(point_to_json).collect();
            let body = serde_json::to_string(&Value::Array(values))
                .map_err(|err| CliError::new(format!("failed to serialize export: {err}")))?;
            writeln!(writer, "{body}")?;
        }
        DataFormat::Auto | DataFormat::Jsonl => {
            for point in points {
                let body = serde_json::to_string(&point_to_json(point))
                    .map_err(|err| CliError::new(format!("failed to serialize export: {err}")))?;
                writeln!(writer, "{body}")?;
            }
        }
        DataFormat::Csv => {
            if !single_space {
                return Err(CliError::usage(
                    "export: csv covers single-space collections only; use jsonl or json",
                ));
            }
            writeln!(writer, "id,vector,payload")?;
            for point in points {
                let vector = point
                    .vectors
                    .get(DEFAULT_VECTOR_NAME)
                    .map(|data| match data {
                        VectorData::Dense(values) => {
                            serde_json::to_string(values).unwrap_or_default()
                        }
                        other => serde_json::to_string(&data_to_json(other)).unwrap_or_default(),
                    })
                    .unwrap_or_default();
                let payload = point
                    .payload
                    .as_ref()
                    .map(|payload| serde_json::to_string(payload).unwrap_or_default())
                    .unwrap_or_default();
                writeln!(
                    writer,
                    "{},{},{}",
                    escape_csv(&point.id.to_string()),
                    escape_csv(&vector),
                    escape_csv(&payload)
                )?;
            }
        }
    }
    Ok(())
}

/// Read a whole import source: a path, or `-` for stdin.
///
/// `-` is refused once the batch runner owns stdin, because the script reader
/// would otherwise race the data reader for the same lines.
pub fn read_source(command: &str, path: &str) -> Result<String> {
    if path == "-" {
        if STDIN_CLAIMED.load(Ordering::SeqCst) {
            return Err(CliError::usage(format!(
                "{command}: stdin already carries the command script; pass a file path instead"
            )));
        }
        let mut buffer = String::new();
        let stdin = std::io::stdin();
        let mut lock = stdin.lock();
        let mut line = String::new();
        while lock.read_line(&mut line)? > 0 {
            buffer.push_str(&line);
            line.clear();
        }
        return Ok(buffer);
    }
    std::fs::read_to_string(path)
        .map_err(|err| CliError::new(format!("{command}: cannot read {path}: {err}")))
}

/// Mark stdin as owned by the batch runner; `import -` then fails instead of
/// stealing script lines.
pub fn claim_stdin() {
    STDIN_CLAIMED.store(true, Ordering::SeqCst);
}
