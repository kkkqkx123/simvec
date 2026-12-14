use std::io::Write;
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
        "upsert" => {
            require(args, 2, 2, "upsert <collection> <points_json>")?;
            let points = dto::points(command, &args[1])?;
            let count = points.len();
            engine.upsert_batch(&args[0], &points)?;
            output.print_json(&json!({ "upserted": count }))
        },
        "delete" => {
            require(args, 2, 2, "delete <collection> <ids_json>")?;
            let ids = dto::ids(command, &args[1])?;
            let count = ids.len();
            engine.delete_batch(&args[0], &ids)?;
            output.print_json(&json!({ "deleted": count }))
        },
        "delete_filter" => {
            require(args, 2, 2, "delete_filter <collection> <filter_json>")?;
            let filter = dto::filter(command, &args[1])?;
            let deleted = engine.delete_by_filter(&args[0], &filter)?;
            output.print_json(&json!({ "deleted": deleted }))
        },
        "set_payload" => {
            require(args, 3, 3, "set_payload <collection> <id> <payload_json>")?;
            let payload = dto::payload(command, &args[2])?;
            engine.set_payload(&args[0], &point_id(&args[1]), payload)?;
            output.print_json(&json!({ "updated": args[1] }))
        },
        "merge_payload" => {
            require(args, 3, 3, "merge_payload <collection> <id> <fields_json>")?;
            let fields = dto::payload(command, &args[2])?;
            engine.set_payload_fields(&args[0], &point_id(&args[1]), fields)?;
            output.print_json(&json!({ "updated": args[1] }))
        },
        "set_field" => {
            require(args, 4, 4, "set_field <collection> <id> <key> <value_json>")?;
            let value = dto::value(command, &args[3])?;
            engine.set_payload_field(&args[0], &point_id(&args[1]), args[2].clone(), value)?;
            output.print_json(&json!({ "updated": args[1] }))
        },
        "delete_keys" => {
            require(args, 3, 3, "delete_keys <collection> <id> <keys_json>")?;
            let keys = dto::strings(command, &args[2])?;
            engine.delete_payload(&args[0], &point_id(&args[1]), keys)?;
            output.print_json(&json!({ "updated": args[1] }))
        },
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
        },
        "get" => {
            require(args, 2, 2, "get <collection> <id>")?;
            let point = engine
                .get(&args[0], &point_id(&args[1]))?
                .ok_or_else(|| CliError::not_found(format!("point not found: {}", args[1])))?;
            output.print_json(&point)
        },
        "count" => {
            require(args, 1, 1, "count <collection>")?;
            output.print_u64(engine.count(&args[0])?)
        },
        "count_filter" => {
            require(args, 2, 2, "count_filter <collection> <filter_json>")?;
            let filter = dto::filter(command, &args[1])?;
            output.print_u64(engine.count_by_filter(&args[0], &filter)?)
        },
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
        },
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
        },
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
        },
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
        },
        "txn" => {
            require(args, 1, 1, "txn <ops_json>")?;
            let ops = dto::txn_ops(command, &args[0])?;
            let count = ops.len();
            engine.apply_txn(ops)?;
            output.print_json(&json!({ "applied": count }))
        },
        _ => unreachable!("unexpected command for this module"),
    }
}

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
