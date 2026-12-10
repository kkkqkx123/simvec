//! Agent presentation: detection, caps, compact Markdown, sampling and hash.
//!
//! Responsibility split from `output` and `lib`: this module owns everything
//! that is agent-specific (environment detection, cell escaping, truncation,
//! first/last sampling and the order-dependent result hash). `output` only
//! delegates its agent rendering here and keeps the six historical modes
//! untouched.

use serde_json::Value;

/// Environment markers identifying an AI agent session.
///
/// Single source of truth; `cli/src/lib.rs` and `cli/tests/common.rs` must
/// stay in sync with this list.
pub const AGENT_MARKERS: &[&str] = &[
    "SIMVEC_AGENT",
    "AI_AGENT",
    "AGENT",
    "CLAUDECODE",
    "CODEX_CI",
    "CODEX_SANDBOX",
    "CODEX_THREAD_ID",
    "CURSOR_AGENT",
    "GEMINI_CLI",
    "COPILOT_AGENT",
    "COPILOT_CLI",
    "COPILOT_AGENT_SESSION_ID",
];

/// Force-on switch for the result channel, mirroring ladybug's
/// `LBUG_AGENT_MODE`. Explicit `--agent` sets the same state without env.
pub const AGENT_MODE_ENV: &str = "SIMVEC_AGENT_MODE";

/// Defaults tilt toward vector rows: one dense row is kilobytes of JSON, so
/// the byte cap binds before the row cap does.
pub const DEFAULT_AGENT_MAX_ROWS: usize = 200;
pub const DEFAULT_AGENT_MAX_BYTES: u64 = 65536;
pub const DEFAULT_AGENT_MAX_CELL_WIDTH: usize = 1000;

/// Head/tail window kept when a result is capped. Matches ladybug's 20/20 so
/// agent tooling sees a familiar shape.
pub const SAMPLE_WINDOW: usize = 20;
/// Totals at or below this size print fully even when capped; only the footer
/// notes the cap. Matches ladybug's sampling threshold.
pub const SAMPLE_THRESHOLD: u64 = 40;
/// Totals at or above this size get a count footer even when uncapped.
pub const FOOTER_THRESHOLD: u64 = 10;

/// Three-dimensional caps. `None` means unlimited (`off`/`0`/`-1` from the CLI).
#[derive(Debug, Clone, Copy)]
pub struct AgentCaps {
    pub max_rows: Option<usize>,
    pub max_bytes: Option<u64>,
    pub max_cell_width: Option<usize>,
}

impl Default for AgentCaps {
    fn default() -> Self {
        Self {
            max_rows: Some(DEFAULT_AGENT_MAX_ROWS),
            max_bytes: Some(DEFAULT_AGENT_MAX_BYTES),
            max_cell_width: Some(DEFAULT_AGENT_MAX_CELL_WIDTH),
        }
    }
}

/// Parse a cap spelling: `off`/`0`/`-1` disable, otherwise a positive integer.
pub fn parse_cap(value: &str, name: &str) -> Result<Option<usize>, String> {
    let lower = value.to_ascii_lowercase();
    if lower == "off" || lower == "0" || lower == "-1" {
        return Ok(None);
    }
    value.parse::<usize>().map(Some).map_err(|err| {
        format!("{name}: invalid number {value:?}: {err} (expected <n|off>, 0/-1 = unlimited)")
    })
}

/// First agent-identifying variable that is set, or `None`.
pub fn detect_agent_env() -> Option<String> {
    for name in AGENT_MARKERS {
        match std::env::var(name) {
            Ok(value) if !value.is_empty() && value != "0" && !value.eq_ignore_ascii_case("false") => {
                return Some((*name).to_string())
            }
            _ => {}
        }
    }
    None
}

/// Whether any agent marker is set (error-channel decision; TTY-agnostic).
pub fn agent_environment() -> bool {
    detect_agent_env().is_some()
}

/// Explicit force-on via environment.
pub fn env_forces_agent_on() -> bool {
    match std::env::var(AGENT_MODE_ENV) {
        Ok(value) => {
            let lower = value.to_ascii_lowercase();
            lower == "1" || lower == "true" || lower == "yes" || lower == "on"
        }
        Err(_) => false,
    }
}

/// Short agent id for `.show`, mirroring ladybug's mapping plus our own marker.
pub fn agent_id_for_env(env: &str) -> String {
    match env {
        "CLAUDECODE" => "claude-code".to_string(),
        "CODEX_CI" | "CODEX_SANDBOX" | "CODEX_THREAD_ID" => "codex".to_string(),
        "CURSOR_AGENT" => "cursor".to_string(),
        "GEMINI_CLI" => "gemini-cli".to_string(),
        "COPILOT_AGENT" | "COPILOT_CLI" | "COPILOT_AGENT_SESSION_ID" => "copilot".to_string(),
        "SIMVEC_AGENT" => "simvec".to_string(),
        "AI_AGENT" | "AGENT" => "agent".to_string(),
        other if !other.is_empty() => other.to_ascii_lowercase(),
        _ => "flag".to_string(),
    }
}

/// Escape a cell so one record stays on one Markdown row.
pub fn markdown_escape_cell(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '|' => out.push_str("\\|"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    out
}

fn char_count(text: &str) -> usize {
    text.chars().count()
}

/// Truncate to at most `max` characters, returning the kept prefix and the
/// number of dropped characters. Never splits a UTF-8 sequence.
pub fn truncate_chars(text: &str, max: usize) -> (String, usize) {
    let total = char_count(text);
    if total <= max {
        return (text.to_string(), 0);
    }
    let omitted = total - max;
    let kept: String = text.chars().take(max).collect();
    (kept, omitted)
}

/// 64-bit FNV-1a over bytes, chainable across rows (order-dependent).
pub fn fnv1a(data: &[u8], hash: u64) -> u64 {
    let mut hash = hash;
    for byte in data {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(1099511628211);
    }
    hash
}

pub const FNV_OFFSET: u64 = 1469598103934665603;

pub fn hash_hex(hash: u64) -> String {
    format!("{hash:016x}")
}

/// Rendered agent output: printable lines plus the hash footer inputs.
pub struct AgentRendered {
    pub lines: Vec<String>,
    pub total_rows: u64,
    pub hash: String,
    pub rows_limited: bool,
    pub bytes_limited: bool,
    pub sampled: bool,
}

/// Cell text for display: full value compacted, then truncated to the cell cap.
fn cell_text(value: Option<&Value>, max_cell_width: Option<usize>) -> String {
    let raw = match value {
        None => "NULL".to_string(),
        Some(Value::Null) => "NULL".to_string(),
        Some(Value::String(text)) => text.clone(),
        Some(Value::Number(number)) => number.to_string(),
        Some(Value::Bool(flag)) => flag.to_string(),
        Some(other) => serde_json::to_string(other).unwrap_or_default(),
    };
    let Some(max) = max_cell_width else {
        return markdown_escape_cell(&raw);
    };
    if char_count(&raw) <= max {
        return markdown_escape_cell(&raw);
    }
    let (kept, omitted) = truncate_chars(&raw, max);
    let marker = match value {
        Some(Value::Array(items)) => format!("…(+{omitted} chars, dim={})", items.len()),
        _ => format!("…(+{omitted} chars)"),
    };
    markdown_escape_cell(&format!("{kept}{marker}"))
}

/// Union of object keys across rows, `id` first when present.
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

/// Render any JSON value as compact Markdown with caps, sampling and hash.
///
/// Arrays and single objects become tables; scalars stay one compact line so
/// `count` and bare version strings stay usable.
pub fn render_agent(value: &Value, caps: &AgentCaps) -> AgentRendered {
    let items: Vec<&Value> = match value {
        Value::Array(items) => items.iter().collect(),
        Value::Object(_) => vec![value],
        other => {
            let line = serde_json::to_string(other).unwrap_or_default();
            let mut hash = FNV_OFFSET;
            hash = fnv1a(line.as_bytes(), hash);
            return AgentRendered {
                lines: vec![line],
                total_rows: 1,
                hash: hash_hex(hash),
                rows_limited: false,
                bytes_limited: false,
                sampled: false,
            };
        }
    };
    let total_rows = items.len() as u64;
    if items.is_empty() {
        let hash = hash_hex(FNV_OFFSET);
        return AgentRendered {
            lines: vec![
                "| value |".to_string(),
                "|---|".to_string(),
                format!("empty result, hash {hash}"),
            ],
            total_rows: 0,
            hash,
            rows_limited: false,
            bytes_limited: false,
            sampled: false,
        };
    }
    let all_objects = items.iter().all(|item| item.is_object());
    let headers: Vec<String> = if all_objects {
        object_fields(&items)
    } else {
        vec!["value".to_string()]
    };
    // Full (untruncated) row texts drive the byte cap and the hash; display
    // texts apply the cell cap afterwards.
    let mut display_rows: Vec<String> = Vec::with_capacity(items.len());
    let mut total_hash = FNV_OFFSET;
    for item in &items {
        let mut hash_cells: Vec<String> = Vec::new();
        let mut display_cells: Vec<String> = Vec::new();
        for field in &headers {
            let cell_value = if all_objects {
                match item {
                    Value::Object(map) => map.get(field),
                    _ => None,
                }
            } else {
                Some(*item)
            };
            // Hash over canonical JSON so null and the string "NULL" differ;
            // display uses raw text with NULL for missing.
            let hash_cell = match cell_value {
                None => "null".to_string(),
                Some(value) => serde_json::to_string(value).unwrap_or_default(),
            };
            hash_cells.push(hash_cell);
            display_cells.push(cell_text(cell_value, caps.max_cell_width));
        }
        let hash_line = format!("| {} |", hash_cells.join(" | "));
        total_hash = fnv1a(hash_line.as_bytes(), total_hash);
        total_hash = fnv1a(&[b'\n'], total_hash);
        display_rows.push(format!("| {} |", display_cells.join(" | ")));
    }
    let rendered_bytes: u64 = display_rows.iter().map(|line| line.len() as u64 + 1).sum();
    let rows_limited = caps.max_rows.is_some_and(|max| total_rows > max as u64);
    let bytes_limited = caps.max_bytes.is_some_and(|max| rendered_bytes > max);
    let capped = rows_limited || bytes_limited;
    let sampled = capped && total_rows > SAMPLE_THRESHOLD;
    let hash = hash_hex(if total_rows == 0 {
        FNV_OFFSET
    } else {
        total_hash
    });

    let mut lines = Vec::new();
    lines.push(format!("| {} |", headers.join(" | ")));
    lines.push(headers.iter().map(|_| "---").collect::<Vec<_>>().join("|"));
    // Fix the separator shape to `|---|---|` (join above misses edges).
    if let Some(sep) = lines.pop() {
        lines.push(format!("|{sep}|"));
    }
    if sampled {
        for row in display_rows.iter().take(SAMPLE_WINDOW) {
            lines.push(markdown_escape_cell(row));
        }
        let mut marker = format!("| … {} rows omitted … |", total_rows - 20 * 2);
        for _ in 1..headers.len() {
            marker.push_str(" |");
        }
        lines.push(marker);
        for row in display_rows.iter().skip(display_rows.len() - SAMPLE_WINDOW) {
            lines.push(markdown_escape_cell(row));
        }
        let hint = if rows_limited {
            ".max-rows 0"
        } else {
            ".max-bytes 0"
        };
        lines.push(format!(
            "first 20 and last 20 of {total_rows} rows ({hint} for all), hash {hash}"
        ));
    } else {
        for row in &display_rows {
            // Rows are already escaped per cell; the row joints must stay raw.
            lines.push(row.clone());
        }
        if capped {
            let hint = if rows_limited {
                ".max-rows 0"
            } else {
                ".max-bytes 0"
            };
            lines.push(format!("{total_rows} rows (capped; {hint} for all), hash {hash}"));
        } else if total_rows == 0 {
            lines.push(format!("empty result, hash {hash}"));
        } else if total_rows >= FOOTER_THRESHOLD {
            lines.push(format!("{total_rows} rows, hash {hash}"));
        }
    }
    AgentRendered {
        lines,
        total_rows,
        hash,
        rows_limited,
        bytes_limited,
        sampled,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn escape_keeps_one_row_per_record() {
        assert_eq!(markdown_escape_cell("a|b\nc"), "a\\|b\\nc");
    }

    #[test]
    fn truncate_counts_characters_not_bytes() {
        let (kept, omitted) = truncate_chars("héllo世界", 5);
        assert_eq!(kept, "héllo");
        assert_eq!(omitted, 2);
    }

    #[test]
    fn hash_is_order_dependent_and_null_aware() {
        let caps = AgentCaps {
            max_rows: None,
            max_bytes: None,
            max_cell_width: None,
        };
        let fwd = render_agent(&json!([{"n": 1}, {"n": 2}]), &caps);
        let bwd = render_agent(&json!([{"n": 2}, {"n": 1}]), &caps);
        assert_ne!(fwd.hash, bwd.hash);
        let nulls = render_agent(&json!([{"n": null}]), &caps);
        let strings = render_agent(&json!([{"n": "NULL"}]), &caps);
        assert_ne!(nulls.hash, strings.hash);
    }
}
