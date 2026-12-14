use std::io::Write;
use std::path::Path;

use serde_json::{json, Value};
use simvec::{
    restore_snapshot, verify_snapshot, LocalVectorEngine, PointId, SearchMode, SearchQuery,
};

use crate::dto;
use crate::error::{CliError, Result};
use crate::loader::{self, DataFormat, ImportOptions};
use crate::output::Output;

pub const COMMANDS: &[(&str, &str)] = &[
    ("create <collection> [config_json]", "create a collection"),
    ("drop <collection>", "delete a collection and its data"),
    ("exists <collection>", "print 1 when the collection is loaded"),
    ("list", "list loaded collections"),
    ("info <collection>", "print collection information"),
    ("config <collection>", "print collection configuration"),
    ("path", "print the engine root directory"),
    ("health", "print the engine health snapshot"),
    ("version [--engine]", "print shell and engine versions; --engine prints the bare engine version"),
    ("kinds", "print the vector kinds this engine serves"),
    (
        "spaces <collection>",
        "print every vector space with its ANN, quantization and durability state",
    ),
    ("upsert <collection> <points_json>", "upsert one point or an array of points"),
    ("delete <collection> <ids_json>", "delete one id or an array of ids"),
    ("delete_filter <collection> <filter_json>", "delete points matching a filter"),
    ("set_payload <collection> <id> <payload_json>", "replace a point payload"),
    ("merge_payload <collection> <id> <fields_json>", "merge payload fields"),
    ("set_field <collection> <id> <key> <value_json>", "set one payload field"),
    ("delete_keys <collection> <id> <keys_json>", "remove payload keys"),
    ("update_vectors <collection> <id> <vectors_json>", "patch named vector spaces"),
    ("index_create <collection> <field> <schema>", "create a payload field index"),
    ("index_drop <collection> <field>", "drop a payload field index"),
    ("indexes <collection>", "list payload field indexes"),
    ("search <collection> <query_json>", "run a vector query"),
    (
        "explain <collection> <query_json> [--exec]",
        "describe how a search would run; --exec runs it and appends execution stats",
    ),
    (
        "search_vector <collection> <query> [--space S] [--limit N] [--offset N] [--radius R] [--max-results N] [--threshold T] [--no-threshold] [--filter JSON] [--nprobe N] [--with-payload[=B]] [--with-vector[=B]] [--no-payload] [--no-vector]",
        "one-shot query: <query> is [1,0] or any vector object (Dense/Sparse/Multi); --radius maps to Range, --threshold to a score bound (mutually exclusive); negative-score spaces (Dot/Manhattan) MUST use --threshold and MUST NOT combine it with --no-threshold",
    ),
    ("get <collection> <id>", "fetch one point"),
    ("count <collection>", "count live points"),
    ("count_filter <collection> <filter_json>", "count points matching a filter"),
    (
        "scroll <collection> <limit> [after <id>] [with_payload] [with_vector]",
        "scan a page of points; the cursor is a point id, not a numeric offset",
    ),
    (
        "scroll_filter <collection> <filter_json> <limit> [after <id>] [with_payload] [with_vector]",
        "scan a filtered page of points",
    ),
    ("import <collection> <path|-> [--format auto|json|jsonl|csv] [--batch-size N] [--id-field F] [--vector-field F] [--vector-sep C] [--space S] [--infer-types]", "load points from json, jsonl or csv; --infer-types restores CSV numbers/booleans/null"),
    ("export <collection> <path|-> [--format json|jsonl|csv] [--batch-size N] [--limit N] [--filter JSON] [--with-payload B] [--with-vector B]", "write points to json, jsonl or csv"),
    ("txn <ops_json>", "commit a coordinated upsert/delete transaction"),
    ("build_index <collection>", "build and publish an index"),
    ("build_quant <collection>", "build quantized storage"),
    ("update_index <collection> <config_json>", "replace index and quantization declarations from a full config"),
    ("has_index <collection>", "print whether an index is published"),
    ("has_quant <collection>", "print whether quantization is ready"),
    ("drop_index <collection>", "discard the published index"),
    ("drop_published <collection>", "discard published index files"),
    ("compact <collection>", "reclaim tombstoned slots"),
    ("drain_pending <collection>", "drain pending HNSW slots"),
    ("bulk_loading <collection> on|off", "open or close the bulk-load window"),
    (
        "metrics <collection> [--openmetrics]",
        "print the collection metrics snapshot as JSON or OpenMetrics text",
    ),
    (
        "reset_metrics <collection>",
        "zero the collection metrics and restart its stats window",
    ),
    (
        "process_metrics [--openmetrics]",
        "print engine-level process metrics as JSON or OpenMetrics text",
    ),
    (
        "maintenance_status <collection> [--openmetrics]",
        "print per-segment durability and the last maintenance failure as JSON or OpenMetrics text",
    ),
    (
        "snapshot <collection> <dest>",
        "copy a collection's serving generation and WAL into a new directory",
    ),
    (
        "snapshot_incremental <collection> <base> <dest>",
        "snapshot that hard-links unchanged files from a verified base",
    ),
    ("verify_snapshot <src>", "validate a snapshot manifest and every file it names"),
    ("restore_snapshot <src> <dest>", "restore a verified snapshot into a new directory"),
    ("maintenance", "run one maintenance sweep"),
    ("promote <live> <temp> <suffix>", "promote a temporary collection"),
    ("restore <live>", "restore the newest promote backup"),
    ("temps", "list temporary collections"),
    ("backups <live>", "list promote backups"),
    ("set_default_hnsw <json>", "set the engine-wide HNSW defaults"),
    ("get_default_hnsw", "print the engine-wide HNSW defaults"),
    ("set_default_ivf <json>", "set the engine-wide IVF defaults"),
    ("get_default_ivf", "print the engine-wide IVF defaults"),
    ("set_default_quant <json>", "set the engine-wide quantization defaults"),
    ("get_default_quant", "print the engine-wide quantization defaults"),
];

/// Commands that change engine state.
///
/// `snapshot`/`snapshot_incremental`/`export`/`verify_snapshot` are absent on
/// purpose: they read the engine and write elsewhere, which a read-only
/// session may still do.
pub const WRITE_COMMANDS: &[&str] = &[
    "create",
    "drop",
    "upsert",
    "delete",
    "delete_filter",
    "set_payload",
    "merge_payload",
    "set_field",
    "delete_keys",
    "update_vectors",
    "index_create",
    "index_drop",
    "import",
    "txn",
    "build_index",
    "build_quant",
    "update_index",
    "drop_index",
    "drop_published",
    "compact",
    "drain_pending",
    "bulk_loading",
    "reset_metrics",
    "maintenance",
    "promote",
    "restore",
    "set_default_hnsw",
    "set_default_ivf",
    "set_default_quant",
];

/// Whether `name` mutates engine state (`create`, `upsert`, `compact`, …).
pub fn is_write(name: &str) -> bool {
    WRITE_COMMANDS.contains(&name)
}

/// Help text for one command or for the whole table.
///
/// Returning the text instead of printing it keeps the channel choice with the
/// caller: an explicit `--help`/`.help` goes to stdout, while a usage error
/// goes to stderr.
pub fn help_text(command: Option<&str>) -> Result<String> {
    match command {
        Some(name) => COMMANDS
            .iter()
            .find(|(usage, _)| usage.split_whitespace().next() == Some(name))
            .map(|(usage, summary)| format!("{usage}\n  {summary}\n"))
            .ok_or_else(|| CliError::usage(format!("unknown command: {name}"))),
        None => {
            let mut text = String::from("engine commands:\n");
            for (usage, summary) in COMMANDS {
                text.push_str(&format!("  {usage}\n      {summary}\n"));
            }
            Ok(text)
        }
    }
}

fn require<'a>(argv: &'a [String], min: usize, max: usize, usage: &str) -> Result<&'a [String]> {
    if argv.len() < min || argv.len() > max {
        Err(CliError::usage(format!("usage: {usage}")))
    } else {
        Ok(argv)
    }
}

fn number_arg(value: &str, command: &str) -> Result<u64> {
    value
        .parse::<u64>()
        .map_err(|err| CliError::usage(format!("{command}: invalid number {value:?}: {err}")))
}

fn flag_arg(value: &str, command: &str) -> Result<bool> {
    match value.to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Ok(true),
        "0" | "off" | "false" | "no" => Ok(false),
        _ => Err(CliError::usage(format!(
            "{command}: expected on/off or 1/0, got {value:?}"
        ))),
    }
}

/// Value of an optional boolean switch: a following on/off token is consumed
/// when present, otherwise the switch means "on".
fn optional_flag_arg(value: &str, command: &str) -> Result<bool> {
    match value.to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Ok(true),
        "0" | "off" | "false" | "no" => Ok(false),
        _ => Err(CliError::usage(format!(
            "{command}: expected on/off or 1/0, got {value:?}"
        ))),
    }
}

fn is_flag_token(token: &str) -> bool {
    matches!(
        token.to_ascii_lowercase().as_str(),
        "1" | "0" | "on" | "off" | "true" | "false" | "yes" | "no"
    )
}

fn point_id(id: &str) -> PointId {
    PointId::from(id)
}

fn collection_config(engine: &LocalVectorEngine, output: &mut Output, name: &str) -> Result<()> {
    let config = engine
        .collection_config(name)?
        .ok_or_else(|| CliError::not_found(format!("collection not found: {name}")))?;
    output.print_json(&config)
}

mod collection;
mod index;
mod observability;
mod points;
mod search;
mod snapshot;

pub fn execute(engine: &LocalVectorEngine, output: &mut Output, argv: &[String]) -> Result<()> {
    let command = argv[0].as_str();
    let args = &argv[1..];
    match command {
        "create" | "drop" | "exists" | "list" | "info" | "config" | "path" | "health" | "version" | "kinds" | "spaces" | "promote" | "restore" | "temps" | "backups" => {
            collection::run(engine, output, command, args)
        }
        "upsert" | "delete" | "delete_filter" | "set_payload" | "merge_payload" | "set_field" | "delete_keys" | "update_vectors" | "get" | "count" | "count_filter" | "scroll" | "scroll_filter" | "import" | "export" | "txn" => {
            points::run(engine, output, command, args)
        }
        "search" | "explain" | "search_vector" => search::run(engine, output, command, args),
        "index_create" | "index_drop" | "indexes" | "build_index" | "build_quant" | "update_index" | "has_index" | "has_quant" | "drop_index" | "drop_published" | "compact" | "drain_pending" | "bulk_loading" | "set_default_hnsw" | "get_default_hnsw" | "set_default_ivf" | "get_default_ivf" | "set_default_quant" | "get_default_quant" => {
            index::run(engine, output, command, args)
        }
        "metrics" | "reset_metrics" | "process_metrics" | "maintenance_status" | "maintenance" => {
            observability::run(engine, output, command, args)
        }
        "snapshot" | "snapshot_incremental" | "verify_snapshot" | "restore_snapshot" => {
            snapshot::run(engine, output, command, args)
        }
        _ => Err(CliError::usage(format!(
            "unknown command: {command}; run .help for a command list"
        ))),
    }
}
