use serde_json::{json, Value};
use simvec::{LocalVectorEngine, PointId, SearchMode, SearchQuery, restore_snapshot, verify_snapshot};

use crate::dto;
use crate::error::{CliError, Result};
use crate::loader::{self, DataFormat, ImportOptions};
use crate::output::Output;

use super::{collection_config, flag_arg, is_flag_token, number_arg, optional_flag_arg, point_id, require};

pub(super) fn run(engine: &LocalVectorEngine, output: &mut Output, command: &str, args: &[String]) -> Result<()> {
    match command {
        "search" => {
            require(args, 2, 2, "search <collection> <query_json>")?;
            let query = dto::query(command, &args[1])?;
            output.print_json(&engine.search(&args[0], &query)?)
        },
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
        },
        "search_vector" => {
            let (query, collection) = parse_search_vector(command, args)?;
            output.print_json(&engine.search(&collection, &query)?)
        },
        _ => unreachable!("unexpected command for this module"),
    }
}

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
