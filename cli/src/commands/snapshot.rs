use std::path::Path;

use serde_json::{json, Value};
use simvec::{LocalVectorEngine, PointId, SearchMode, SearchQuery, restore_snapshot, verify_snapshot};

use crate::dto;
use crate::error::{CliError, Result};
use crate::loader::{self, DataFormat, ImportOptions};
use crate::output::Output;

use super::{collection_config, flag_arg, is_flag_token, number_arg, optional_flag_arg, point_id, require};

pub(super) fn run(engine: &LocalVectorEngine, output: &mut Output, command: &str, args: &[String]) -> Result<()> {
    match command {
        "snapshot" => {
            require(args, 2, 2, "snapshot <collection> <dest>")?;
            output.print_json(&engine.snapshot_collection(&args[0], &args[1])?)
        },
        "snapshot_incremental" => {
            require(
                args,
                3,
                3,
                "snapshot_incremental <collection> <base> <dest>",
            )?;
            output
                .print_json(&engine.snapshot_collection_incremental(&args[0], &args[1], &args[2])?)
        },
        "verify_snapshot" => {
            require(args, 1, 1, "verify_snapshot <src>")?;
            output.print_json(&verify_snapshot(Path::new(&args[0]))?)
        },
        "restore_snapshot" => {
            require(args, 2, 2, "restore_snapshot <src> <dest>")?;
            restore_snapshot(&args[0], &args[1])?;
            output.print_json(&json!({ "restored": args[1] }))
        },
        _ => unreachable!("unexpected command for this module"),
    }
}
