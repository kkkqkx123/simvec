use serde_json::{json, Value};
use simvec::{LocalVectorEngine, PointId, SearchMode, SearchQuery, restore_snapshot, verify_snapshot};

use crate::dto;
use crate::error::{CliError, Result};
use crate::loader::{self, DataFormat, ImportOptions};
use crate::output::Output;

use super::{collection_config, flag_arg, is_flag_token, number_arg, optional_flag_arg, point_id, require};

pub(super) fn run(engine: &LocalVectorEngine, output: &mut Output, command: &str, args: &[String]) -> Result<()> {
    match command {
        "create" => {
            require(args, 1, 2, "create <collection> [config_json]")?;
            let config = dto::config(command, args.get(1).map(String::as_str))?;
            engine.create_collection(&args[0], &config)?;
            output.print_json(&json!({ "created": args[0] }))
        },
        "drop" => {
            require(args, 1, 1, "drop <collection>")?;
            engine.delete_collection(&args[0])?;
            output.print_json(&json!({ "dropped": args[0] }))
        },
        "exists" => {
            require(args, 1, 1, "exists <collection>")?;
            output.print_bool(engine.collection_exists(&args[0]))
        },
        "list" => {
            require(args, 0, 0, "list")?;
            output.print_json(&engine.collection_names())
        },
        "info" => {
            require(args, 1, 1, "info <collection>")?;
            output.print_json(&engine.collection_info(&args[0])?)
        },
        "config" => {
            require(args, 1, 1, "config <collection>")?;
            collection_config(engine, output, &args[0])
        },
        "path" => {
            require(args, 0, 0, "path")?;
            output.print_json(&json!({
                "root": engine.root_dir().display().to_string(),
                "collections": engine.collection_names().len(),
            }))
        },
        "health" => {
            require(args, 0, 0, "health")?;
            output.print_json(&engine.health())
        },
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
        },
        "kinds" => {
            require(args, 0, 0, "kinds")?;
            let kinds: Vec<&str> = engine
                .supported_kinds()
                .into_iter()
                .map(|kind| kind.as_name())
                .collect();
            output.print_json(&kinds)
        },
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
        },
        "promote" => {
            require(args, 3, 3, "promote <live> <temp> <suffix>")?;
            engine.promote_temp_collection(&args[0], &args[1], &args[2])?;
            output.print_json(&json!({ "promoted": args[0], "temp": args[1] }))
        },
        "restore" => {
            require(args, 1, 1, "restore <live>")?;
            output.print_json(&engine.restore_promote_backup(&args[0])?)
        },
        "temps" => {
            require(args, 0, 0, "temps")?;
            output.print_json(&engine.list_temp_collections())
        },
        "backups" => {
            require(args, 1, 1, "backups <live>")?;
            output.print_json(&engine.list_old_backups_for(&args[0]))
        },
        _ => unreachable!("unexpected command for this module"),
    }
}
