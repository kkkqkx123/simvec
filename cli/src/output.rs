use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

use serde::Serialize;
use serde_json::Value;

use crate::agent::{self, AgentCaps};
use crate::error::{CliError, Result};

/// Rendering style for command results.
///
/// `Json`/`Pretty` keep the historical shapes (compact / indented JSON).
/// `Jsonl` emits one record per line, `Csv`/`Table` render arrays of objects
/// as a table (machine- and human-readable respectively), and `Raw` prints the
/// payload of each record so `jq -r` is not needed for the common "show me the
/// payload" case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    Json,
    Pretty,
    Jsonl,
    Csv,
    Table,
    Raw,
    Agent,
}

impl OutputMode {
    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().as_str() {
            "json" => Some(OutputMode::Json),
            "pretty" => Some(OutputMode::Pretty),
            "jsonl" => Some(OutputMode::Jsonl),
            "csv" => Some(OutputMode::Csv),
            "table" => Some(OutputMode::Table),
            "raw" => Some(OutputMode::Raw),
            "agent" => Some(OutputMode::Agent),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            OutputMode::Json => "json",
            OutputMode::Pretty => "pretty",
            OutputMode::Jsonl => "jsonl",
            OutputMode::Csv => "csv",
            OutputMode::Table => "table",
            OutputMode::Raw => "raw",
            OutputMode::Agent => "agent",
        }
    }
}

enum Destination {
    Stdout,
    File(File),
}

/// Result writer owned by the shell. Errors always stay on stderr and never
/// follow an `.output` redirection.
pub struct Output {
    mode: OutputMode,
    max_rows: Option<usize>,
    max_bytes: Option<u64>,
    max_cell_width: Option<usize>,
    max_width: Option<usize>,
    destination: Destination,
    rows: usize,
    bytes: usize,
}

impl Default for Output {
    fn default() -> Self {
        Self::new()
    }
}

impl Output {
    pub fn new() -> Self {
        Self {
            mode: OutputMode::Json,
            max_rows: None,
            max_bytes: None,
            max_cell_width: None,
            max_width: None,
            destination: Destination::Stdout,
            rows: 0,
            bytes: 0,
        }
    }

    pub fn set_mode(&mut self, mode: OutputMode) {
        self.mode = mode;
    }

    pub fn mode(&self) -> OutputMode {
        self.mode
    }

    pub fn set_max_rows(&mut self, max_rows: Option<usize>) {
        self.max_rows = max_rows;
    }

    pub fn max_rows(&self) -> Option<usize> {
        self.max_rows
    }

    pub fn set_max_bytes(&mut self, max_bytes: Option<u64>) {
        self.max_bytes = max_bytes;
    }

    pub fn max_bytes(&self) -> Option<u64> {
        self.max_bytes
    }

    pub fn set_max_cell_width(&mut self, max_cell_width: Option<usize>) {
        self.max_cell_width = max_cell_width;
    }

    pub fn max_cell_width(&self) -> Option<usize> {
        self.max_cell_width
    }

    pub fn set_max_width(&mut self, max_width: Option<usize>) {
        self.max_width = max_width;
    }

    pub fn max_width(&self) -> Option<usize> {
        self.max_width
    }

    pub fn agent_caps(&self) -> AgentCaps {
        AgentCaps {
            max_rows: self.max_rows,
            max_bytes: self.max_bytes,
            max_cell_width: self.max_cell_width,
        }
    }

    pub fn set_agent_caps(&mut self, caps: AgentCaps) {
        self.max_rows = caps.max_rows;
        self.max_bytes = caps.max_bytes;
        self.max_cell_width = caps.max_cell_width;
    }

    pub fn redirect(&mut self, path: &Path) -> Result<()> {
        self.destination = Destination::File(File::create(path)?);
        Ok(())
    }

    pub fn reset(&mut self) {
        self.destination = Destination::Stdout;
    }

    /// Rows and bytes written by the most recent print.
    pub fn stats(&self) -> (usize, usize) {
        (self.rows, self.bytes)
    }

    pub fn print_json<T: Serialize>(&mut self, value: &T) -> Result<()> {
        let value = serde_json::to_value(value)
            .map_err(|err| CliError::new(format!("failed to serialize result: {err}")))?;
        self.print_value(&value)
    }

    /// Render one result in the active mode.
    pub fn print_value(&mut self, value: &Value) -> Result<()> {
        let rendered = self.render(value)?;
        self.rows = rendered.rows;
        self.bytes = rendered.bytes;
        for line in rendered.lines {
            self.write_line(&line)?;
        }
        if let Some((kept, total)) = rendered.truncated {
            eprintln!("-- truncated {kept} of {total} rows (max-rows)");
        }
        Ok(())
    }

    pub fn print_line(&mut self, line: &str) -> Result<()> {
        self.rows = 1;
        self.bytes = line.len();
        self.write_line(line)
    }

    pub fn print_u64(&mut self, value: u64) -> Result<()> {
        self.print_line(&value.to_string())
    }

    pub fn print_bool(&mut self, value: bool) -> Result<()> {
        self.print_line(if value { "1" } else { "0" })
    }

    fn render(&self, value: &Value) -> Result<Rendered> {
        if self.mode == OutputMode::Agent {
            let rendered = agent::render_agent(value, &self.agent_caps());
            let bytes = rendered.lines.iter().map(|line| line.len() + 1).sum();
            let rows = usize::try_from(rendered.total_rows).unwrap_or(usize::MAX);
            return Ok(Rendered {
                lines: rendered.lines,
                rows,
                bytes,
                truncated: None,
            });
        }
        let (value, truncated) = self.apply_max_rows(value);
        let value = &value;
        let mut lines = Vec::new();
        match self.mode {
            OutputMode::Json => lines.push(compact(value)?),
            OutputMode::Pretty => lines.push(pretty(value)?),
            OutputMode::Jsonl => match value {
                Value::Array(items) => {
                    for item in items {
                        lines.push(compact(item)?);
                    }
                }
                other => lines.push(compact(other)?),
            },
            OutputMode::Csv => lines = render_csv(value)?,
            OutputMode::Table => lines = render_table(value, self.max_width)?,
            OutputMode::Raw => match value {
                Value::Array(items) => {
                    for item in items {
                        lines.push(raw_record(item)?);
                    }
                }
                other => lines.push(raw_record(other)?),
            },
            OutputMode::Agent => unreachable!("agent handled above"),
        }
        if lines.is_empty() {
            // An empty page must still be visible: csv has no header without
            // records, raw has no values, jsonl has no lines.
            lines.push("[]".to_string());
        }
        let bytes = lines.iter().map(|line| line.len() + 1).sum();
        let rows = match value {
            Value::Array(items) => items.len(),
            _ => 1,
        };
        Ok(Rendered {
            lines,
            rows,
            bytes,
            truncated,
        })
    }

    /// Truncate data rows only: a scalar result is never cut, so `count`,
    /// `has_index` and status objects always survive `--max-rows`.
    fn apply_max_rows(&self, value: &Value) -> (Value, Option<(usize, usize)>) {
        let Some(max) = self.max_rows else {
            return (value.clone(), None);
        };
        match value {
            Value::Array(items) if items.len() > max => {
                let kept = items.iter().take(max).cloned().collect();
                (Value::Array(kept), Some((max, items.len())))
            }
            other => (other.clone(), None),
        }
    }

    fn write_line(&mut self, line: &str) -> Result<()> {
        match &mut self.destination {
            Destination::Stdout => {
                let mut stdout = io::stdout().lock();
                writeln!(stdout, "{line}")?;
                stdout.flush()?;
            }
            Destination::File(file) => {
                writeln!(file, "{line}")?;
                file.flush()?;
            }
        }
        Ok(())
    }
}

struct Rendered {
    lines: Vec<String>,
    rows: usize,
    bytes: usize,
    truncated: Option<(usize, usize)>,
}

fn compact(value: &Value) -> Result<String> {
    serde_json::to_string(value)
        .map_err(|err| CliError::new(format!("failed to serialize result: {err}")))
}

fn pretty(value: &Value) -> Result<String> {
    serde_json::to_string_pretty(value)
        .map_err(|err| CliError::new(format!("failed to serialize result: {err}")))
}

/// Payload of one record, falling back to the record itself when it carries
/// no `payload` key (scalars, id-only rows, aggregate objects).
fn raw_record(value: &Value) -> Result<String> {
    match value {
        Value::Object(map) => match map.get("payload") {
            Some(Value::Null) | None => compact(value),
            Some(payload) => compact(payload),
        },
        other => compact(other),
    }
}

/// CSV rendering for arrays of objects (and, as a fallback, anything else).
fn render_csv(value: &Value) -> Result<Vec<String>> {
    let items: Vec<&Value> = match value {
        Value::Array(items) => items.iter().collect(),
        other => vec![other],
    };
    let all_objects = !items.is_empty() && items.iter().all(|item| item.is_object());
    if !all_objects {
        return Ok(vec![compact(value)?]);
    }
    let fields = object_fields(&items);
    let mut lines = vec![fields
        .iter()
        .map(|f| escape_csv(f))
        .collect::<Vec<_>>()
        .join(",")];
    for item in &items {
        let Value::Object(map) = item else {
            continue;
        };
        let mut cells = Vec::with_capacity(fields.len());
        for field in &fields {
            let cell = match map.get(field) {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(text)) => escape_csv(text),
                Some(Value::Number(number)) => number.to_string(),
                Some(Value::Bool(flag)) => flag.to_string(),
                Some(other) => escape_csv(&compact(other)?),
            };
            cells.push(cell);
        }
        lines.push(cells.join(","));
    }
    Ok(lines)
}

fn escape_csv(text: &str) -> String {
    if text.contains(['"', ',', '\n', '\r']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_string()
    }
}

/// Union of object keys across `items`, with `id` first when present.
///
/// Keys arrive sorted (serde_json's default map order); `id` reads best first
/// and keeps the column order stable for `cut`/`awk` users.
fn object_fields(items: &[&Value]) -> Vec<String> {
    let mut fields: Vec<String> = Vec::new();
    for item in items {
        if let Value::Object(map) = item {
            for key in map.keys() {
                if !fields.iter().any(|existing| existing == key) {
                    fields.push(key.clone());
                }
            }
        }
    }
    if let Some(index) = fields.iter().position(|field| field == "id") {
        let id = fields.remove(index);
        fields.insert(0, id);
    }
    fields
}

/// Widest cell the table renderer prints before eliding. One long payload must
/// not push every other column off the screen.
const MAX_COLUMN_WIDTH: usize = 48;

struct Cell {
    text: String,
    numeric: bool,
}

impl Cell {
    fn from_value(value: Option<&Value>) -> Self {
        match value {
            None | Some(Value::Null) => Cell {
                text: String::new(),
                numeric: false,
            },
            Some(Value::String(text)) => Cell {
                text: text.clone(),
                numeric: false,
            },
            Some(Value::Number(number)) => Cell {
                text: number.to_string(),
                numeric: true,
            },
            Some(Value::Bool(flag)) => Cell {
                text: flag.to_string(),
                numeric: false,
            },
            Some(other) => Cell {
                text: compact(other).unwrap_or_default(),
                numeric: false,
            },
        }
    }
}

/// Aligned table for humans: arrays of objects become columns, arrays of
/// scalars a single `value` column, anything else stays compact JSON.
///
/// When `max_width` is set the total line width (columns plus separators)
/// is shrunk from the widest column down until it fits. The default of no
/// limit preserves the historical layout byte for byte.
fn render_table(value: &Value, max_width: Option<usize>) -> Result<Vec<String>> {
    let items: Vec<&Value> = match value {
        Value::Array(items) => items.iter().collect(),
        other => return Ok(vec![compact(other)?]),
    };
    if items.is_empty() {
        // The caller prints `[]` for an empty rendering.
        return Ok(Vec::new());
    }
    let (headers, rows): (Vec<String>, Vec<Vec<Cell>>) =
        if items.iter().all(|item| item.is_object()) {
            let fields = object_fields(&items);
            let rows = items
                .iter()
                .map(|item| {
                    let Value::Object(map) = item else {
                        unreachable!("checked above")
                    };
                    fields
                        .iter()
                        .map(|field| Cell::from_value(map.get(field)))
                        .collect()
                })
                .collect();
            (fields, rows)
        } else {
            let rows = items
                .iter()
                .map(|item| vec![Cell::from_value(Some(item))])
                .collect();
            (vec!["value".to_string()], rows)
        };

    let mut widths: Vec<usize> = headers
        .iter()
        .map(|header| display_width(header).min(MAX_COLUMN_WIDTH))
        .collect();
    for row in &rows {
        for (index, cell) in row.iter().enumerate() {
            let width = display_width(&cell.text).min(MAX_COLUMN_WIDTH);
            if let Some(slot) = widths.get_mut(index) {
                *slot = (*slot).max(width);
            }
        }
    }
    if let Some(limit) = max_width {
        shrink_to_fit(&mut widths, limit);
    }

    let mut lines = Vec::with_capacity(rows.len() + 2);
    lines.push(format_row(
        headers.iter().map(|header| (header.as_str(), false)),
        &widths,
    ));
    // Plain ASCII rule: copies into terminals, diffs and `grep` unchanged.
    lines.push(
        widths
            .iter()
            .map(|width| "-".repeat(*width))
            .collect::<Vec<_>>()
            .join("-+-"),
    );
    for row in &rows {
        lines.push(format_row(
            row.iter().map(|cell| (cell.text.as_str(), cell.numeric)),
            &widths,
        ));
    }
    Ok(lines)
}

/// Smallest width a table column shrinks to under a total-width cap.
const MIN_COLUMN_WIDTH: usize = 8;

/// Shrink column widths in place until the full line fits `limit`.
/// Only the widest columns above the minimum give way, one display
/// column at a time, so narrow columns keep their shape.
fn shrink_to_fit(widths: &mut [usize], limit: usize) {
    if widths.is_empty() {
        return;
    }
    let separator = 3 * widths.len().saturating_sub(1);
    let Some(mut available) = limit.checked_sub(separator) else {
        return;
    };
    if available < widths.len() * MIN_COLUMN_WIDTH {
        available = widths.len() * MIN_COLUMN_WIDTH;
    }
    let mut total: usize = widths.iter().sum();
    while total > available {
        let mut widest = None;
        for (index, width) in widths.iter().enumerate() {
            if *width <= MIN_COLUMN_WIDTH {
                continue;
            }
            if widest.is_none_or(|(_, best)| *width > best) {
                widest = Some((index, *width));
            }
        }
        let Some((index, _)) = widest else {
            break;
        };
        widths[index] -= 1;
        total -= 1;
    }
}

fn format_row<'a>(cells: impl Iterator<Item = (&'a str, bool)>, widths: &[usize]) -> String {
    let mut line = String::new();
    for (index, (text, numeric)) in cells.enumerate() {
        if index > 0 {
            line.push_str(" | ");
        }
        let width = widths.get(index).copied().unwrap_or(0);
        let text = fit(text, width);
        let padding = width.saturating_sub(display_width(&text));
        if numeric {
            line.push_str(&" ".repeat(padding));
            line.push_str(&text);
        } else {
            line.push_str(&text);
            line.push_str(&" ".repeat(padding));
        }
    }
    line
}

/// Cut `text` to `width` display columns, marking the cut with `~`.
fn fit(text: &str, width: usize) -> String {
    if display_width(text) <= width {
        return text.to_string();
    }
    let budget = width.saturating_sub(1);
    let mut out = String::new();
    let mut used = 0usize;
    for ch in text.chars() {
        let w = char_width(ch);
        if used + w > budget {
            break;
        }
        out.push(ch);
        used += w;
    }
    out.push('~');
    out
}

/// Display columns occupied by `text`.
///
/// Every non-ASCII scalar is counted as two columns, which is right for CJK
/// (the common case in payloads) and merely generous for accented Latin.
fn display_width(text: &str) -> usize {
    text.chars().map(char_width).sum()
}

fn char_width(ch: char) -> usize {
    if ch.is_ascii() {
        1
    } else {
        2
    }
}
