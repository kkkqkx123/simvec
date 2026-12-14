use serde_json::{json, Value};
use simvec::{LocalVectorEngine, PointId, SearchMode, SearchQuery, restore_snapshot, verify_snapshot};

use crate::dto;
use crate::error::{CliError, Result};
use crate::loader::{self, DataFormat, ImportOptions};
use crate::output::Output;

use super::{collection_config, flag_arg, is_flag_token, number_arg, optional_flag_arg, point_id, require};

pub(super) fn run(engine: &LocalVectorEngine, output: &mut Output, command: &str, args: &[String]) -> Result<()> {
    match command {
        "index_create" => {
            require(args, 3, 3, "index_create <collection> <field> <schema>")?;
            let schema = dto::schema(command, &args[2])?;
            engine.create_payload_index(&args[0], &args[1], schema)?;
            output.print_json(&json!({ "indexed": args[1] }))
        },
        "index_drop" => {
            require(args, 2, 2, "index_drop <collection> <field>")?;
            let existed = engine.delete_payload_index(&args[0], &args[1])?;
            output.print_json(&json!({ "dropped": args[1], "existed": existed }))
        },
        "indexes" => {
            require(args, 1, 1, "indexes <collection>")?;
            let indexes = engine
                .list_payload_indexes(&args[0])?
                .into_iter()
                .map(|(field, schema)| json!({ "field": field, "schema": schema.as_str() }))
                .collect::<Vec<_>>();
            output.print_json(&indexes)
        },
        "build_index" => {
            require(args, 1, 1, "build_index <collection>")?;
            let published = engine.build_index(&args[0])?;
            output.print_bool(published)
        },
        "build_quant" => {
            require(args, 1, 1, "build_quant <collection>")?;
            let ready = engine.build_quantization(&args[0])?;
            output.print_bool(ready)
        },
        "update_index" => {
            require(args, 2, 2, "update_index <collection> <config_json>")?;
            let config = dto::config(command, args.get(1).map(String::as_str))?;
            engine.update_index_and_quantization(&args[0], &config)?;
            output.print_json(&json!({ "updated": args[0] }))
        },
        "has_index" => {
            require(args, 1, 1, "has_index <collection>")?;
            output.print_bool(engine.has_index(&args[0]))
        },
        "has_quant" => {
            require(args, 1, 1, "has_quant <collection>")?;
            output.print_bool(engine.has_quantization(&args[0]))
        },
        "drop_index" => {
            require(args, 1, 1, "drop_index <collection>")?;
            engine.drop_index(&args[0])?;
            output.print_json(&json!({ "dropped_index": args[0] }))
        },
        "drop_published" => {
            require(args, 1, 1, "drop_published <collection>")?;
            engine.drop_published_index(&args[0])?;
            output.print_json(&json!({ "dropped_published": args[0] }))
        },
        "compact" => {
            require(args, 1, 1, "compact <collection>")?;
            output.print_json(&json!({ "compacted": engine.compact_collection(&args[0])? }))
        },
        "drain_pending" => {
            require(args, 1, 1, "drain_pending <collection>")?;
            engine.drain_pending(&args[0])?;
            output.print_json(&json!({ "drained": args[0] }))
        },
        "bulk_loading" => {
            require(args, 2, 2, "bulk_loading <collection> on|off")?;
            let enabled = flag_arg(&args[1], command)?;
            engine.set_bulk_loading(&args[0], enabled)?;
            output.print_bool(enabled)
        },
        "set_default_hnsw" => {
            require(args, 1, 1, "set_default_hnsw <json>")?;
            let config = dto::value(command, &args[0])?;
            let config =
                serde_json::from_value(config).map_err(|err| CliError::json(command, err))?;
            engine.set_default_hnsw_config(config);
            output.print_json(&json!({ "default_hnsw": "set" }))
        },
        "get_default_hnsw" => {
            require(args, 0, 0, "get_default_hnsw")?;
            output.print_json(&engine.default_hnsw_config())
        },
        "set_default_ivf" => {
            require(args, 1, 1, "set_default_ivf <json>")?;
            let config = dto::value(command, &args[0])?;
            let config =
                serde_json::from_value(config).map_err(|err| CliError::json(command, err))?;
            engine.set_default_ivf_config(config);
            output.print_json(&json!({ "default_ivf": "set" }))
        },
        "get_default_ivf" => {
            require(args, 0, 0, "get_default_ivf")?;
            output.print_json(&engine.default_ivf_config())
        },
        "set_default_quant" => {
            require(args, 1, 1, "set_default_quant <json>")?;
            let config = dto::value(command, &args[0])?;
            let config =
                serde_json::from_value(config).map_err(|err| CliError::json(command, err))?;
            engine.set_default_quantization_config(config);
            output.print_json(&json!({ "default_quant": "set" }))
        },
        "get_default_quant" => {
            require(args, 0, 0, "get_default_quant")?;
            output.print_json(&engine.default_quantization_config())
        },
        _ => unreachable!("unexpected command for this module"),
    }
}
