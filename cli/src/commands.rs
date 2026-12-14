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

pub fn execute(engine: &LocalVectorEngine, output: &mut Output, argv: &[String]) -> Result<()> {
    let command = argv[0].as_str();
    let args = &argv[1..];
    match command {
        "create" => {
            require(args, 1, 2, "create <collection> [config_json]")?;
            let config = dto::config(command, args.get(1).map(String::as_str))?;
            engine.create_collection(&args[0], &config)?;
            output.print_json(&json!({ "created": args[0] }))
        }
        "drop" => {
            require(args, 1, 1, "drop <collection>")?;
            engine.delete_collection(&args[0])?;
            output.print_json(&json!({ "dropped": args[0] }))
        }
        "exists" => {
            require(args, 1, 1, "exists <collection>")?;
            output.print_bool(engine.collection_exists(&args[0]))
        }
        "list" => {
            require(args, 0, 0, "list")?;
            output.print_json(&engine.collection_names())
        }
        "info" => {
            require(args, 1, 1, "info <collection>")?;
            output.print_json(&engine.collection_info(&args[0])?)
        }
        "config" => {
            require(args, 1, 1, "config <collection>")?;
            collection_config(engine, output, &args[0])
        }
        "path" => {
            require(args, 0, 0, "path")?;
            output.print_json(&json!({
                "root": engine.root_dir().display().to_string(),
                "collections": engine.collection_names().len(),
            }))
        }
        "health" => {
            require(args, 0, 0, "health")?;
            output.print_json(&engine.health())
        }
        "version" => {
            require(args, 0, 1, "version [--engine]")?;
            match args.first().map(String::as_str) {
                None => output.print_json(&json!({
                    "cli": env!("CARGO_PKG_VERSION"),
                    "engine": engine.engine_version(),
                    "name": engine.engine_name(),
                })),
                // Bare string so `$(simvec d version --engine)` works.
                Some("--engine") => output.print_line(engine.engine_version()),
                Some(other) => Err(CliError::usage(format!(
                    "usage: version [--engine]; unexpected argument: {other}"
                ))),
            }
        }
        "kinds" => {
            require(args, 0, 0, "kinds")?;
            let kinds: Vec<&str> = engine
                .supported_kinds()
                .into_iter()
                .map(|kind| kind.as_name())
                .collect();
            output.print_json(&kinds)
        }
        "spaces" => {
            require(args, 1, 1, "spaces <collection>")?;
            let name = &args[0];
            let config = engine
                .collection_config(name)?
                .ok_or_else(|| CliError::not_found(format!("collection not found: {name}")))?;
            let status = engine.maintenance_status(name)?;
            let mut rows = Vec::with_capacity(config.vectors.len());
            for (space, params) in &config.vectors {
                let mut row = serde_json::Map::new();
                row.insert("space".to_string(), json!(space));
                row.insert("kind".to_string(), json!(params.kind().as_name()));
                row.insert("vector_size".to_string(), json!(params.vector_size()));
                row.insert("distance".to_string(), json!(params.distance()));
                row.insert("index".to_string(), json!(params.index()));
                row.insert("quantization".to_string(), json!(params.quantization()));
                // Dense stores report durability in `segments`, not `by_space`,
                // so keep the per-space columns absent instead of null.
                if let Some(state) = status.by_space.get(space) {
                    row.insert("live_count".to_string(), json!(state.live_count));
                    row.insert("persisted_lsn".to_string(), json!(state.persisted_lsn));
                    row.insert("ann_trained".to_string(), json!(state.ann_trained));
                    row.insert(
                        "ann_needs_rebuild".to_string(),
                        json!(state.ann_needs_rebuild),
                    );
                    row.insert("ann_dirty".to_string(), json!(state.ann_dirty));
                    row.insert("quantization_state".to_string(), json!(state.quantization));
                    row.insert("garbage_ratio".to_string(), json!(state.garbage_ratio));
                }
                rows.push(Value::Object(row));
            }
            output.print_json(&rows)
        }
        "upsert" => {
            require(args, 2, 2, "upsert <collection> <points_json>")?;
            let points = dto::points(command, &args[1])?;
            let count = points.len();
            engine.upsert_batch(&args[0], &points)?;
            output.print_json(&json!({ "upserted": count }))
        }
        "delete" => {
            require(args, 2, 2, "delete <collection> <ids_json>")?;
            let ids = dto::ids(command, &args[1])?;
            let count = ids.len();
            engine.delete_batch(&args[0], &ids)?;
            output.print_json(&json!({ "deleted": count }))
        }
        "delete_filter" => {
            require(args, 2, 2, "delete_filter <collection> <filter_json>")?;
            let filter = dto::filter(command, &args[1])?;
            let deleted = engine.delete_by_filter(&args[0], &filter)?;
            output.print_json(&json!({ "deleted": deleted }))
        }
        "set_payload" => {
            require(args, 3, 3, "set_payload <collection> <id> <payload_json>")?;
            let payload = dto::payload(command, &args[2])?;
            engine.set_payload(&args[0], &point_id(&args[1]), payload)?;
            output.print_json(&json!({ "updated": args[1] }))
        }
        "merge_payload" => {
            require(args, 3, 3, "merge_payload <collection> <id> <fields_json>")?;
            let fields = dto::payload(command, &args[2])?;
            engine.set_payload_fields(&args[0], &point_id(&args[1]), fields)?;
            output.print_json(&json!({ "updated": args[1] }))
        }
        "set_field" => {
            require(args, 4, 4, "set_field <collection> <id> <key> <value_json>")?;
            let value = dto::value(command, &args[3])?;
            engine.set_payload_field(&args[0], &point_id(&args[1]), args[2].clone(), value)?;
            output.print_json(&json!({ "updated": args[1] }))
        }
        "delete_keys" => {
            require(args, 3, 3, "delete_keys <collection> <id> <keys_json>")?;
            let keys = dto::strings(command, &args[2])?;
            engine.delete_payload(&args[0], &point_id(&args[1]), keys)?;
            output.print_json(&json!({ "updated": args[1] }))
        }
        "update_vectors" => {
            require(
                args,
                3,
                3,
                "update_vectors <collection> <id> <vectors_json>",
            )?;
            let vectors = dto::vectors(command, &args[2])?;
            engine.update_named_vectors(&args[0], &point_id(&args[1]), vectors)?;
            output.print_json(&json!({ "updated": args[1] }))
        }
        "index_create" => {
            require(args, 3, 3, "index_create <collection> <field> <schema>")?;
            let schema = dto::schema(command, &args[2])?;
            engine.create_payload_index(&args[0], &args[1], schema)?;
            output.print_json(&json!({ "indexed": args[1] }))
        }
        "index_drop" => {
            require(args, 2, 2, "index_drop <collection> <field>")?;
            let existed = engine.delete_payload_index(&args[0], &args[1])?;
            output.print_json(&json!({ "dropped": args[1], "existed": existed }))
        }
        "indexes" => {
            require(args, 1, 1, "indexes <collection>")?;
            let indexes = engine
                .list_payload_indexes(&args[0])?
                .into_iter()
                .map(|(field, schema)| json!({ "field": field, "schema": schema.as_str() }))
                .collect::<Vec<_>>();
            output.print_json(&indexes)
        }
        "search" => {
            require(args, 2, 2, "search <collection> <query_json>")?;
            let query = dto::query(command, &args[1])?;
            output.print_json(&engine.search(&args[0], &query)?)
        }
        "explain" => {
            require(args, 2, 3, "explain <collection> <query_json> [--exec]")?;
            let query = dto::query(command, &args[1])?;
            let mut plan = explain_query(engine, &args[0], &query)?;
            match args.get(2).map(String::as_str) {
                Some("--exec") => {
                    let stats = engine.search_stats(&args[0], &query)?;
                    if let Value::Object(map) = &mut plan {
                        let value =
                            serde_json::to_value(stats).map_err(|err| CliError::json(command, err))?;
                        map.insert("execution".to_string(), value);
                    }
                }
                Some(other) => {
                    return Err(CliError::usage(format!(
                        "{command}: unexpected argument {other:?}"
                    )));
                }
                None => {}
            }
            output.print_json(&plan)
        }
        "search_vector" => {
            let (query, collection) = parse_search_vector(command, args)?;
            output.print_json(&engine.search(&collection, &query)?)
        }
        "get" => {
            require(args, 2, 2, "get <collection> <id>")?;
            let point = engine
                .get(&args[0], &point_id(&args[1]))?
                .ok_or_else(|| CliError::not_found(format!("point not found: {}", args[1])))?;
            output.print_json(&point)
        }
        "count" => {
            require(args, 1, 1, "count <collection>")?;
            output.print_u64(engine.count(&args[0])?)
        }
        "count_filter" => {
            require(args, 2, 2, "count_filter <collection> <filter_json>")?;
            let filter = dto::filter(command, &args[1])?;
            output.print_u64(engine.count_by_filter(&args[0], &filter)?)
        }
        "scroll" => {
            require(
                args,
                2,
                6,
                "scroll <collection> <limit> [after <id>] [with_payload] [with_vector]",
            )?;
            let limit = number_arg(&args[1], command)? as usize;
            let (cursor, rest) = parse_cursor(&args[2..], command)?;
            let with_payload = parse_flag_at(rest, 0, command)?;
            let with_vector = parse_flag_at(rest, 1, command)?;
            let (points, next) =
                engine.scroll(&args[0], limit, cursor.as_ref(), with_payload, with_vector)?;
            output.print_json(&json!({
                "points": points,
                "next_offset": next.map(|id| id.to_string()),
            }))
        }
        "scroll_filter" => {
            require(
                args,
                3,
                7,
                "scroll_filter <collection> <filter_json> <limit> [after <id>] [with_payload] [with_vector]",
            )?;
            let filter = dto::filter(command, &args[1])?;
            let limit = number_arg(&args[2], command)? as usize;
            let (cursor, rest) = parse_cursor(&args[3..], command)?;
            let with_payload = parse_flag_at(rest, 0, command)?;
            let with_vector = parse_flag_at(rest, 1, command)?;
            let (points, next) = engine.scroll_by_filter(
                &args[0],
                &filter,
                limit,
                cursor.as_ref(),
                with_payload,
                with_vector,
            )?;
            output.print_json(&json!({
                "points": points,
                "next_offset": next.map(|id| id.to_string()),
            }))
        }
        "import" => {
            require(
                args,
                2,
                usize::MAX,
                "import <collection> <path|-> [options]",
            )?;
            let collection = &args[0];
            let source = &args[1];
            let mut options = ImportOptions {
                format: DataFormat::Auto,
                ..ImportOptions::default()
            };
            let mut iter = args[2..].iter();
            while let Some(token) = iter.next() {
                match token.as_str() {
                    "--format" => {
                        let raw = iter
                            .next()
                            .ok_or_else(|| CliError::usage("import: --format needs a value"))?;
                        options.format = DataFormat::parse(raw).ok_or_else(|| {
                            CliError::usage(format!("import: unknown format {raw:?}"))
                        })?;
                    }
                    "--batch-size" => {
                        let raw = iter
                            .next()
                            .ok_or_else(|| CliError::usage("import: --batch-size needs a value"))?;
                        options.batch_size = number_arg(raw, command)? as usize;
                    }
                    "--id-field" => {
                        options.id_field = iter
                            .next()
                            .ok_or_else(|| CliError::usage("import: --id-field needs a value"))?
                            .clone();
                    }
                    "--vector-field" => {
                        options.vector_field = iter
                            .next()
                            .ok_or_else(|| CliError::usage("import: --vector-field needs a value"))?
                            .clone();
                    }
                    "--vector-sep" => {
                        let raw = iter
                            .next()
                            .ok_or_else(|| CliError::usage("import: --vector-sep needs a value"))?;
                        options.vector_sep = raw.chars().next().ok_or_else(|| {
                            CliError::usage("import: --vector-sep needs one character")
                        })?;
                    }
                    "--space" => {
                        options.space = Some(
                            iter.next()
                                .ok_or_else(|| CliError::usage("import: --space needs a value"))?
                                .clone(),
                        );
                    }
                    "--infer-types" => options.infer_types = true,
                    other => {
                        return Err(CliError::usage(format!("import: unknown option {other:?}")))
                    }
                }
            }
            if source != "-" {
                options.format = options.format.resolve(source);
            } else if options.format == DataFormat::Auto {
                options.format = DataFormat::Jsonl;
            }
            let text = loader::read_source(command, source)?;
            let points = loader::read_points(command, &text, &options)?;
            let total = points.len();
            let batch = options.batch_size.max(1);
            for chunk in points.chunks(batch) {
                engine.upsert_batch(collection, chunk)?;
            }
            output.print_json(&json!({ "imported": total }))
        }
        "export" => {
            require(
                args,
                2,
                usize::MAX,
                "export <collection> <path|-> [options]",
            )?;
            let collection = &args[0];
            let target = &args[1];
            let mut format = DataFormat::Auto;
            let mut batch_size = 1000usize;
            let mut limit: Option<usize> = None;
            let mut filter = None;
            let mut with_payload = true;
            let mut with_vector = true;
            let mut iter = args[2..].iter();
            while let Some(token) = iter.next() {
                match token.as_str() {
                    "--format" => {
                        let raw = iter
                            .next()
                            .ok_or_else(|| CliError::usage("export: --format needs a value"))?;
                        format = DataFormat::parse(raw).ok_or_else(|| {
                            CliError::usage(format!("export: unknown format {raw:?}"))
                        })?;
                        if format == DataFormat::Auto {
                            return Err(CliError::usage(
                                "export: --format must be json, jsonl or csv",
                            ));
                        }
                    }
                    "--batch-size" => {
                        let raw = iter
                            .next()
                            .ok_or_else(|| CliError::usage("export: --batch-size needs a value"))?;
                        batch_size = number_arg(raw, command)? as usize;
                    }
                    "--limit" => {
                        let raw = iter
                            .next()
                            .ok_or_else(|| CliError::usage("export: --limit needs a value"))?;
                        limit = Some(number_arg(raw, command)? as usize);
                    }
                    "--filter" => {
                        let raw = iter
                            .next()
                            .ok_or_else(|| CliError::usage("export: --filter needs a value"))?;
                        filter = Some(dto::filter(command, raw)?);
                    }
                    "--with-payload" => {
                        with_payload = iter
                            .next()
                            .map(|value| flag_arg(value, command))
                            .transpose()?
                            .unwrap_or(true);
                    }
                    "--no-payload" => with_payload = false,
                    "--with-vector" => {
                        with_vector = iter
                            .next()
                            .map(|value| flag_arg(value, command))
                            .transpose()?
                            .unwrap_or(true);
                    }
                    "--no-vector" => with_vector = false,
                    other => {
                        return Err(CliError::usage(format!("export: unknown option {other:?}")))
                    }
                }
            }
            if target != "-" {
                format = format.resolve(target);
                if format == DataFormat::Auto {
                    format = DataFormat::Jsonl;
                }
            } else if format == DataFormat::Auto {
                format = DataFormat::Jsonl;
            }
            let config = engine.collection_config(collection)?.ok_or_else(|| {
                CliError::not_found(format!("collection not found: {collection}"))
            })?;
            let single_space = config.vectors.len() == 1;
            if format == DataFormat::Csv && !single_space {
                return Err(CliError::usage(
                    "export: csv covers single-space collections only; use jsonl or json",
                ));
            }
            let batch = batch_size.max(1);
            let mut written = 0usize;
            let mut cursor: Option<PointId> = None;
            let mut sink: Box<dyn Write> = if target == "-" {
                Box::new(std::io::stdout())
            } else {
                Box::new(std::fs::File::create(target)?)
            };
            loop {
                let want = match limit {
                    Some(limit) => {
                        if written >= limit {
                            break;
                        }
                        batch.min(limit - written)
                    }
                    None => batch,
                };
                let (points, next) = match &filter {
                    Some(filter) => engine.scroll_by_filter(
                        collection,
                        filter,
                        want,
                        cursor.as_ref(),
                        Some(with_payload),
                        Some(with_vector),
                    )?,
                    None => engine.scroll(
                        collection,
                        want,
                        cursor.as_ref(),
                        Some(with_payload),
                        Some(with_vector),
                    )?,
                };
                if points.is_empty() {
                    break;
                }
                written += points.len();
                loader::write_points(&mut sink, &points, format, single_space)?;
                match next {
                    Some(next) => cursor = Some(next),
                    None => break,
                }
            }
            sink.flush()?;
            if target == "-" {
                eprintln!("exported {written} points as {}", format.as_str());
                Ok(())
            } else {
                output.print_json(&json!({ "exported": written, "path": target }))
            }
        }
        "txn" => {
            require(args, 1, 1, "txn <ops_json>")?;
            let ops = dto::txn_ops(command, &args[0])?;
            let count = ops.len();
            engine.apply_txn(ops)?;
            output.print_json(&json!({ "applied": count }))
        }
        "build_index" => {
            require(args, 1, 1, "build_index <collection>")?;
            let published = engine.build_index(&args[0])?;
            output.print_bool(published)
        }
        "build_quant" => {
            require(args, 1, 1, "build_quant <collection>")?;
            let ready = engine.build_quantization(&args[0])?;
            output.print_bool(ready)
        }
        "update_index" => {
            require(args, 2, 2, "update_index <collection> <config_json>")?;
            let config = dto::config(command, args.get(1).map(String::as_str))?;
            engine.update_index_and_quantization(&args[0], &config)?;
            output.print_json(&json!({ "updated": args[0] }))
        }
        "has_index" => {
            require(args, 1, 1, "has_index <collection>")?;
            output.print_bool(engine.has_index(&args[0]))
        }
        "has_quant" => {
            require(args, 1, 1, "has_quant <collection>")?;
            output.print_bool(engine.has_quantization(&args[0]))
        }
        "drop_index" => {
            require(args, 1, 1, "drop_index <collection>")?;
            engine.drop_index(&args[0])?;
            output.print_json(&json!({ "dropped_index": args[0] }))
        }
        "drop_published" => {
            require(args, 1, 1, "drop_published <collection>")?;
            engine.drop_published_index(&args[0])?;
            output.print_json(&json!({ "dropped_published": args[0] }))
        }
        "compact" => {
            require(args, 1, 1, "compact <collection>")?;
            output.print_json(&json!({ "compacted": engine.compact_collection(&args[0])? }))
        }
        "drain_pending" => {
            require(args, 1, 1, "drain_pending <collection>")?;
            engine.drain_pending(&args[0])?;
            output.print_json(&json!({ "drained": args[0] }))
        }
        "bulk_loading" => {
            require(args, 2, 2, "bulk_loading <collection> on|off")?;
            let enabled = flag_arg(&args[1], command)?;
            engine.set_bulk_loading(&args[0], enabled)?;
            output.print_bool(enabled)
        }
        "metrics" => {
            require(args, 1, 2, "metrics <collection> [--openmetrics]")?;
            let metrics = engine.collection_metrics(&args[0])?;
            match args.get(1).map(String::as_str) {
                None => output.print_json(&metrics),
                Some("--openmetrics") => {
                    let label = format!(
                        "collection={}",
                        serde_json::to_string(&args[0])
                            .map_err(|err| CliError::json(command, err))?
                    );
                    output.print_line(&metrics.to_openmetrics("simvec", &label))
                }
                Some(other) => Err(CliError::usage(format!(
                    "{command}: unexpected argument {other:?}"
                ))),
            }
        }
        "reset_metrics" => {
            require(args, 1, 1, "reset_metrics <collection>")?;
            engine.reset_collection_metrics(&args[0])?;
            output.print_json(&json!({ "reset": args[0] }))
        }
        "process_metrics" => {
            require(args, 0, 1, "process_metrics [--openmetrics]")?;
            let metrics = engine.process_metrics();
            match args.get(0).map(String::as_str) {
                None => output.print_json(&metrics),
                Some("--openmetrics") => {
                    output.print_line(&metrics.to_openmetrics("simvec", ""))
                }
                Some(other) => Err(CliError::usage(format!(
                    "{command}: unexpected argument {other:?}"
                ))),
            }
        }
        "maintenance_status" => {
            require(args, 1, 2, "maintenance_status <collection> [--openmetrics]")?;
            let status = engine.maintenance_status(&args[0])?;
            match args.get(1).map(String::as_str) {
                None => output.print_json(&status),
                Some("--openmetrics") => {
                    let label = format!(
                        "collection={}",
                        serde_json::to_string(&args[0])
                            .map_err(|err| CliError::json(command, err))?
                    );
                    output.print_line(&status.to_openmetrics("simvec", &label))
                }
                Some(other) => Err(CliError::usage(format!(
                    "{command}: unexpected argument {other:?}"
                ))),
            }
        }
        "snapshot" => {
            require(args, 2, 2, "snapshot <collection> <dest>")?;
            output.print_json(&engine.snapshot_collection(&args[0], &args[1])?)
        }
        "snapshot_incremental" => {
            require(
                args,
                3,
                3,
                "snapshot_incremental <collection> <base> <dest>",
            )?;
            output
                .print_json(&engine.snapshot_collection_incremental(&args[0], &args[1], &args[2])?)
        }
        "verify_snapshot" => {
            require(args, 1, 1, "verify_snapshot <src>")?;
            output.print_json(&verify_snapshot(Path::new(&args[0]))?)
        }
        "restore_snapshot" => {
            require(args, 2, 2, "restore_snapshot <src> <dest>")?;
            restore_snapshot(&args[0], &args[1])?;
            output.print_json(&json!({ "restored": args[1] }))
        }
        "maintenance" => {
            require(args, 0, 0, "maintenance")?;
            engine.run_maintenance_sweep();
            output.print_json(&json!({ "sweep": "done" }))
        }
        "promote" => {
            require(args, 3, 3, "promote <live> <temp> <suffix>")?;
            engine.promote_temp_collection(&args[0], &args[1], &args[2])?;
            output.print_json(&json!({ "promoted": args[0], "temp": args[1] }))
        }
        "restore" => {
            require(args, 1, 1, "restore <live>")?;
            output.print_json(&engine.restore_promote_backup(&args[0])?)
        }
        "temps" => {
            require(args, 0, 0, "temps")?;
            output.print_json(&engine.list_temp_collections())
        }
        "backups" => {
            require(args, 1, 1, "backups <live>")?;
            output.print_json(&engine.list_old_backups_for(&args[0]))
        }
        "set_default_hnsw" => {
            require(args, 1, 1, "set_default_hnsw <json>")?;
            let config = dto::value(command, &args[0])?;
            let config =
                serde_json::from_value(config).map_err(|err| CliError::json(command, err))?;
            engine.set_default_hnsw_config(config);
            output.print_json(&json!({ "default_hnsw": "set" }))
        }
        "get_default_hnsw" => {
            require(args, 0, 0, "get_default_hnsw")?;
            output.print_json(&engine.default_hnsw_config())
        }
        "set_default_ivf" => {
            require(args, 1, 1, "set_default_ivf <json>")?;
            let config = dto::value(command, &args[0])?;
            let config =
                serde_json::from_value(config).map_err(|err| CliError::json(command, err))?;
            engine.set_default_ivf_config(config);
            output.print_json(&json!({ "default_ivf": "set" }))
        }
        "get_default_ivf" => {
            require(args, 0, 0, "get_default_ivf")?;
            output.print_json(&engine.default_ivf_config())
        }
        "set_default_quant" => {
            require(args, 1, 1, "set_default_quant <json>")?;
            let config = dto::value(command, &args[0])?;
            let config =
                serde_json::from_value(config).map_err(|err| CliError::json(command, err))?;
            engine.set_default_quantization_config(config);
            output.print_json(&json!({ "default_quant": "set" }))
        }
        "get_default_quant" => {
            require(args, 0, 0, "get_default_quant")?;
            output.print_json(&engine.default_quantization_config())
        }
        _ => Err(CliError::usage(format!(
            "unknown command: {command}; run .help for a command list"
        ))),
    }
}

/// Describe how a search would run without executing it.
///
/// Purely client-side: the query is parsed with the same DTO as `search`,
/// the collection config supplies the index picture, and nothing is read
/// from the hot path. Named collections report per-space detail through
/// `spaces`, so the plan keeps one summary row plus the target list.
/// The `--exec` flag instead runs the search and appends the `execution`
/// object with the real serving path and probe statistics.
fn explain_query(
    engine: &LocalVectorEngine,
    collection: &str,
    query: &SearchQuery,
) -> Result<Value> {
    let config = engine
        .collection_config(collection)?
        .ok_or_else(|| CliError::not_found(format!("collection not found: {collection}")))?;
    let mode = match &query.search_mode {
        Some(SearchMode::Range { .. }) => "range",
        Some(SearchMode::TopK(_)) => "topk",
        Some(SearchMode::KNN { .. }) => "knn",
        None if query.score_threshold.is_some() => "filtered-knn",
        None => "knn",
    };
    let mut plan = serde_json::Map::new();
    plan.insert("collection".to_string(), json!(collection));
    plan.insert("mode".to_string(), json!(mode));
    plan.insert("effective_limit".to_string(), json!(query.effective_limit()));
    plan.insert("limit".to_string(), json!(query.limit));
    plan.insert("score_threshold".to_string(), match query.score_threshold() {
        Some(bound) => json!(bound),
        None => Value::Null,
    });
    plan.insert("offset".to_string(), match query.offset {
        Some(offset) => json!(offset),
        None => Value::Null,
    });
    plan.insert("filter_present".to_string(), json!(query.filter.is_some()));
    plan.insert("nprobe".to_string(), match query.nprobe {
        Some(nprobe) => json!(nprobe),
        None => Value::Null,
    });
    plan.insert("hnsw_ef".to_string(), match query.hnsw_ef() {
        Some(ef) => json!(ef),
        None => Value::Null,
    });
    // Threshold validity: non-finite radius/threshold is rejected at every
    // entry point; surfacing the check here keeps a bad plan from looking
    // executable.
    let threshold_valid = query.score_threshold().is_none_or(|b| b.is_finite())
        && match &query.search_mode {
            Some(SearchMode::Range { radius, .. }) => radius.is_finite(),
            _ => true,
        };
    plan.insert("threshold_valid".to_string(), json!(threshold_valid));
    plan.insert("with_payload".to_string(), match query.with_payload {
        Some(flag) => json!(flag),
        None => Value::Null,
    });
    plan.insert("with_vector".to_string(), match query.with_vector {
        Some(flag) => json!(flag),
        None => Value::Null,
    });
    let targets: Vec<Value> = query
        .vectors
        .iter()
        .map(|target| {
            let label = if target.space.is_empty() {
                "default".to_string()
            } else {
                target.space.clone()
            };
            json!(label)
        })
        .collect();
    plan.insert("targets".to_string(), Value::Array(targets));
    plan.insert("spaces".to_string(), json!(config.vectors.len()));
    if config.vectors.len() == 1 {
        if let Some((_, params)) = config.vectors.iter().next() {
            plan.insert("kind".to_string(), json!(params.kind().as_name()));
            plan.insert("distance".to_string(), json!(params.distance()));
            plan.insert("vector_size".to_string(), json!(params.vector_size()));
            plan.insert("index".to_string(), match params.index() {
                Some(index) => json!(index),
                None => Value::Null,
            });
        }
    }
    if let Ok(status) = engine.maintenance_status(collection) {
        plan.insert(
            "maintenance".to_string(),
            json!({
                "healthy": status.healthy,
                "persisted_lsn": status.persisted_lsn,
                "error": status.error,
                "maintenance_error_count": status.maintenance_error_count,
                "last_maintenance_error_unix_ms": status.last_maintenance_error_unix_ms,
                "gate_wait_ms": status.gate_wait_ms,
                "wal_bytes": status.wal_bytes,
                "quota_used_bytes": status.quota_used_bytes,
                "quota_soft_exceeded": status.quota_soft_exceeded,
            }),
        );
        let trained = status.by_space.values().filter(|s| s.ann_trained).count();
        let rebuild = status
            .by_space
            .values()
            .filter(|s| s.ann_needs_rebuild)
            .count();
        let dirty = status.by_space.values().filter(|s| s.ann_dirty).count();
        plan.insert(
            "ann".to_string(),
            json!({
                "trained_spaces": trained,
                "needs_rebuild_spaces": rebuild,
                "dirty_spaces": dirty,
            }),
        );
    }
    if let Ok(info) = engine.collection_info(collection) {
        plan.insert("collection_status".to_string(), json!(info.status));
        plan.insert("quota_soft_exceeded".to_string(), json!(info.quota_soft_exceeded));
        if let Some(index) = info.index {
            plan.insert(
                "published_index".to_string(),
                json!({
                    "kind": index.index_kind,
                    "building": index.building,
                    "built_at_live_count": index.built_at_live_count,
                    "stale_overwrite_count": index.stale_overwrite_count,
                }),
            );
        }
    }
    // Process-wide pressure that a per-collection plan cannot see: disk
    // watermark and queued maintenance. A `Hard` disk or a stuck queue turns
    // a healthy plan into a slow one.
    let process = engine.process_metrics();
    if let Some(disk) = process.disk {
        plan.insert(
            "disk".to_string(),
            json!({
                "used_ratio": disk.used_ratio,
                "watermark": disk.watermark,
                "avail_bytes": disk.avail_bytes,
            }),
        );
    }
    plan.insert(
        "maintenance_pending".to_string(),
        json!({
            "jobs_pending": process.maintenance_jobs_pending,
            "build": process.maintenance_pending_build,
            "checkpoint": process.maintenance_pending_checkpoint,
            "compact": process.maintenance_pending_compact,
            "drain": process.maintenance_pending_drain,
        }),
    );
    Ok(Value::Object(plan))
}

/// Parse `<collection> <query> [flags]` into a query.
fn parse_search_vector(command: &str, args: &[String]) -> Result<(SearchQuery, String)> {
    let usage = "search_vector <collection> <query> [--space S] [--limit N] [--offset N] [--radius R] [--max-results N] [--threshold T] [--no-threshold] [--filter JSON] [--nprobe N] [--with-payload[=B]] [--with-vector[=B]] [--no-payload] [--no-vector]";
    require(args, 2, usize::MAX, usage)?;
    let collection = args[0].clone();
    let data = dto::vector_data(command, &dto::value(command, &args[1])?)?;
    let mut space = String::new();
    let mut limit: usize = 10;
    let mut offset: Option<usize> = None;
    let mut radius: Option<f32> = None;
    let mut max_results: Option<usize> = None;
    let mut threshold: Option<f32> = None;
    let mut threshold_seen = false;
    let mut no_threshold_seen = false;
    let mut with_payload = true;
    let mut with_vector = false;
    let mut filter = None;
    let mut nprobe = None;
    let mut positional = 0usize;
    let mut iter = args[2..].iter();
    while let Some(token) = iter.next() {
        match token.as_str() {
            "--space" => {
                space = iter
                    .next()
                    .ok_or_else(|| CliError::usage(format!("{command}: --space needs a value")))?
                    .clone();
            }
            "--limit" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| CliError::usage(format!("{command}: --limit needs a value")))?;
                limit = number_arg(raw, command)? as usize;
            }
            "--offset" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| CliError::usage(format!("{command}: --offset needs a value")))?;
                offset = Some(number_arg(raw, command)? as usize);
            }
            "--radius" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| CliError::usage(format!("{command}: --radius needs a value")))?;
                radius = Some(raw.parse::<f32>().map_err(|err| {
                    CliError::usage(format!("{command}: invalid --radius {raw:?}: {err}"))
                })?);
            }
            "--max-results" => {
                let raw = iter.next().ok_or_else(|| {
                    CliError::usage(format!("{command}: --max-results needs a value"))
                })?;
                max_results = Some(number_arg(raw, command)? as usize);
            }
            "--threshold" => {
                let raw = iter.next().ok_or_else(|| {
                    CliError::usage(format!("{command}: --threshold needs a value"))
                })?;
                threshold = Some(raw.parse::<f32>().map_err(|err| {
                    CliError::usage(format!("{command}: invalid --threshold {raw:?}: {err}"))
                })?);
                threshold_seen = true;
            }
            "--no-threshold" => no_threshold_seen = true,
            "--filter" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| CliError::usage(format!("{command}: --filter needs a value")))?;
                filter = Some(dto::filter(command, raw)?);
            }
            "--nprobe" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| CliError::usage(format!("{command}: --nprobe needs a value")))?;
                nprobe = Some(number_arg(raw, command)? as usize);
            }
            "--with-payload" => {
                with_payload = match iter.next() {
                    Some(value) if is_flag_token(value) => flag_arg(value, command)?,
                    Some(value) => {
                        return Err(CliError::usage(format!(
                            "{command}: --with-payload expects on/off, got {value:?}"
                        )))
                    }
                    None => true,
                };
            }
            "--no-payload" | "--without-payload" => with_payload = false,
            "--with-vector" => {
                with_vector = match iter.next() {
                    Some(value) if is_flag_token(value) => flag_arg(value, command)?,
                    Some(value) => {
                        return Err(CliError::usage(format!(
                            "{command}: --with-vector expects on/off, got {value:?}"
                        )))
                    }
                    None => true,
                };
            }
            "--no-vector" | "--without-vector" => with_vector = false,
            other if other.starts_with("--") => {
                return Err(CliError::usage(format!(
                    "{command}: unknown option {other:?}"
                )))
            }
            other => {
                // Legacy positional form: `... on off` for with_payload / with_vector.
                let flag = optional_flag_arg(other, command).map_err(|_| {
                    CliError::usage(format!(
                        "{command}: unexpected argument {other:?}; flags are --with-payload/--with-vector"
                    ))
                })?;
                match positional {
                    0 => with_payload = flag,
                    1 => with_vector = flag,
                    _ => {
                        return Err(CliError::usage(format!(
                            "{command}: too many positional flags"
                        )))
                    }
                }
                positional += 1;
            }
        }
    }
    if radius.is_some() && threshold_seen {
        return Err(CliError::usage(format!(
            "{command}: --radius and --threshold are mutually exclusive"
        )));
    }
    if threshold_seen && no_threshold_seen {
        return Err(CliError::usage(format!(
            "{command}: --threshold and --no-threshold are mutually exclusive"
        )));
    }
    let mut query = SearchQuery::with_named(space, data, limit);
    query.offset = offset;
    query.with_payload = Some(with_payload);
    query.with_vector = Some(with_vector);
    query.filter = filter;
    query.nprobe = nprobe;
    if let Some(radius) = radius {
        query.search_mode = Some(SearchMode::Range {
            radius,
            max_results,
        });
    } else if !no_threshold_seen {
        query.score_threshold = threshold;
    }
    Ok((query, collection))
}

/// Parse an optional paging cursor: `after <id>` or a bare `<id>`.
///
/// A bare cursor is only taken when the token is not a boolean flag, so the
/// legacy `scroll <c> <n> on off` form keeps working. A point id that happens
/// to spell `on`/`off` must therefore use the `after` keyword.
fn parse_cursor<'a>(args: &'a [String], command: &str) -> Result<(Option<PointId>, &'a [String])> {
    match args.first().map(String::as_str) {
        Some("after") => {
            let id = args
                .get(1)
                .ok_or_else(|| CliError::usage(format!("{command}: after needs a point id")))?;
            Ok((Some(point_id(id)), &args[2..]))
        }
        Some(token) if !is_flag_token(token) && !token.starts_with("--") => {
            Ok((Some(point_id(token)), &args[1..]))
        }
        _ => Ok((None, args)),
    }
}

fn parse_flag_at(args: &[String], index: usize, command: &str) -> Result<Option<bool>> {
    match args.get(index) {
        Some(value) => Ok(Some(flag_arg(value, command)?)),
        None => Ok(None),
    }
}
