use serde_json::{json, Value};
use simvec::{LocalVectorEngine, PointId, SearchMode, SearchQuery, restore_snapshot, verify_snapshot};

use crate::dto;
use crate::error::{CliError, Result};
use crate::loader::{self, DataFormat, ImportOptions};
use crate::output::Output;

use super::{collection_config, flag_arg, is_flag_token, number_arg, optional_flag_arg, point_id, require};

pub(super) fn run(engine: &LocalVectorEngine, output: &mut Output, command: &str, args: &[String]) -> Result<()> {
    match command {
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
        },
        "reset_metrics" => {
            require(args, 1, 1, "reset_metrics <collection>")?;
            engine.reset_collection_metrics(&args[0])?;
            output.print_json(&json!({ "reset": args[0] }))
        },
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
        },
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
        },
        "maintenance" => {
            require(args, 0, 0, "maintenance")?;
            engine.run_maintenance_sweep();
            output.print_json(&json!({ "sweep": "done" }))
        },
        _ => unreachable!("unexpected command for this module"),
    }
}
