//! One minimal success path per command, so every entry in the `COMMANDS`
//! table has at least one regression test.

mod common;

use common::{create_dense, script, seed_dense, simvec, simvec_options, simvec_with};
use tempfile::tempdir;

#[test]
fn collection_commands_report_what_they_did() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    simvec(root, "list").ok().out_has("[]");
    simvec(
        root,
        "create docs '{\"vector_size\":2,\"distance\":\"Cosine\",\"index\":\"Flat\"}'",
    )
    .ok()
    .out_has("{\"created\":\"docs\"}");

    simvec(root, "exists docs").ok().out_has("1");
    simvec(root, "exists nope").ok().out_has("0");
    simvec(root, "list").ok().out_has("[\"docs\"]");
    simvec(root, "info docs").ok().out_has("\"vector_size\":2");
    simvec(root, "config docs")
        .ok()
        .out_has("\"distance\":\"Cosine\"");

    // `path` names the engine root; it must be the directory we opened.
    simvec(root, "path")
        .ok()
        .out_has(&root.display().to_string());

    // `spaces` merges the declared space with its maintenance state.
    simvec(root, "spaces docs")
        .ok()
        .out_has("\"space\":\"\"")
        .out_has("\"kind\":\"dense\"")
        .out_has("\"vector_size\":2");

    simvec(root, "drop docs")
        .ok()
        .out_has("{\"dropped\":\"docs\"}");
    simvec(root, "exists docs").ok().out_has("0");
}

#[test]
fn write_commands_report_counts() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    // Every command runs in its own process, so the sequence also covers the
    // reopen path: a delete that is not followed by a checkpoint is replayed
    // by the next process, and used to make the one after that fail.
    create_dense(root, "docs", 2);
    simvec(
        root,
        "upsert docs '[{\"id\":\"a\",\"vector\":[1,0]},{\"id\":\"b\",\"vector\":[0,1]}]'",
    )
    .ok()
    .out_has("{\"upserted\":2}");
    simvec(root, "get docs a").ok().out_has("\"id\":\"a\"");
    simvec(root, "count docs").ok().out_has("2");

    simvec(root, "delete docs '[\"a\"]'")
        .ok()
        .out_has("{\"deleted\":1}");
    simvec(root, "count docs").ok().out_has("1");

    simvec(root, "delete_filter docs '{\"must\":[]}'")
        .ok()
        .out_has("\"deleted\":");
    simvec(root, "count docs").ok().out_has("0");
    // Third open in a row: the replayed deletes must survive repeated restarts.
    simvec(root, "count docs").ok().out_has("0");
}

#[test]
fn payload_commands_report_the_target_id() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    simvec(root, "set_payload docs a '{\"title\":\"hi\"}'")
        .ok()
        .out_has("{\"updated\":\"a\"}");
    simvec(root, "get docs a").ok().out_has("\"title\":\"hi\"");

    simvec(root, "merge_payload docs a '{\"tag\":\"z\"}'")
        .ok()
        .out_has("{\"updated\":\"a\"}");
    simvec(root, "get docs a").ok().out_has("\"tag\":\"z\"");

    simvec(root, "set_field docs a rank 7")
        .ok()
        .out_has("{\"updated\":\"a\"}");
    simvec(root, "get docs a").ok().out_has("\"rank\":7");

    simvec(root, "delete_keys docs a '[\"rank\"]'")
        .ok()
        .out_has("{\"updated\":\"a\"}");
    simvec(root, "get docs a").ok().out_has("\"title\":\"hi\"");
}

#[test]
fn index_commands_manage_payload_indexes() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    simvec(root, "index_create docs tag keyword")
        .ok()
        .out_has("{\"indexed\":\"tag\"}");
    let listed = simvec(root, "indexes docs");
    listed
        .ok()
        .out_has("\"field\":\"tag\"")
        .out_has("\"schema\":\"keyword\"");
    simvec(root, "index_drop docs tag")
        .ok()
        .out_has("\"existed\":true");
    simvec(root, "indexes docs").ok().out_has("[]");

    // An unknown schema name is a usage error, not a silent no-op.
    simvec(root, "index_create docs tag nope").fails(2);
}

#[test]
fn read_commands_page_and_filter() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    simvec(root, "count_filter docs '{\"must\":[]}'")
        .ok()
        .out_has("4");

    // Dense vector search with an explicit limit.
    simvec(root, "search_vector docs '[1,0]' --limit 2")
        .ok()
        .out_has("\"id\":\"a\"")
        .out_has("\"id\":\"b\"");

    // Full query JSON: single target, payload included.
    simvec(root, "search docs '{\"vector\":[1,0],\"limit\":1}'")
        .ok()
        .out_has("\"id\":\"a\"");

    // Paging: the cursor is a point id, and `after` is optional.
    simvec(root, "scroll docs 2")
        .ok()
        .out_has("\"next_offset\":\"b\"");
    simvec(root, "scroll docs 2 after b")
        .ok()
        .out_has("\"points\":[{\"id\":\"c\"");
    simvec(root, "scroll docs 2 b").ok().out_has("\"id\":\"c\"");
    simvec(root, "scroll_filter docs '{\"must\":[]}' 2")
        .ok()
        .out_has("\"next_offset\":\"b\"");
}

#[test]
fn transaction_applies_upserts_and_deletes() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    create_dense(root, "docs", 2);

    simvec(
        root,
        "txn '[{\"op\":\"upsert\",\"collection\":\"docs\",\"point\":{\"id\":\"a\",\"vector\":[1,0]}},\
         {\"op\":\"upsert\",\"collection\":\"docs\",\"point\":{\"id\":\"b\",\"vector\":[0,1]}}]'",
    )
    .ok()
    .out_has("{\"applied\":2}");
    simvec(root, "count docs").ok().out_has("2");

    simvec(
        root,
        "txn '[{\"op\":\"delete\",\"collection\":\"docs\",\"id\":\"a\"}]'",
    )
    .ok()
    .out_has("{\"applied\":1}");
    simvec(root, "count docs").ok().out_has("1");
}

#[test]
fn maintenance_commands_report_state() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    simvec(root, "bulk_loading docs on").ok().out_has("1");
    simvec(root, "bulk_loading docs off").ok().out_has("0");

    simvec(root, "build_index docs").ok();
    simvec(root, "has_index docs").ok();
    simvec(root, "update_index docs '{\"vector_size\":2,\"distance\":\"Cosine\",\"index\":\"Flat\"}'")
        .ok()
        .out_has("\"updated\":\"docs\"");
    simvec(root, "build_quant docs").ok();
    simvec(root, "has_quant docs").ok().out_has("0");
    simvec(root, "drop_index docs")
        .ok()
        .out_has("\"dropped_index\":\"docs\"");
    simvec(root, "drop_published docs")
        .ok()
        .out_has("\"dropped_published\":\"docs\"");

    simvec(root, "drain_pending docs")
        .ok()
        .out_has("\"drained\":\"docs\"");
    simvec(root, "compact docs").ok().out_has("\"compacted\":");
    simvec(root, "metrics docs")
        .ok()
        .out_has("\"search_total\"");
    simvec(root, "metrics docs --openmetrics")
        .ok()
        .out_has("# TYPE simvec_search_total counter")
        .out_has("# TYPE simvec_search_window summary");
    simvec(root, "reset_metrics docs")
        .ok()
        .out_has("\"reset\":\"docs\"");
    simvec(root, "maintenance_status docs")
        .ok()
        .out_has("\"healthy\":true");
    simvec(root, "process_metrics")
        .ok()
        .out_has("\"maintenance_jobs_pending\"");
    simvec(root, "process_metrics --openmetrics")
        .ok()
        .out_has("# TYPE simvec_uptime_seconds gauge")
        .out_has("# EOF");
    simvec(root, "maintenance")
        .ok()
        .out_has("\"sweep\":\"done\"");
}

#[test]
fn engine_defaults_round_trip() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    // Defaults live on the engine instance, so set/get must share a session.
    let run = script(
        root,
        concat!(
            "get_default_hnsw\n",
            "set_default_hnsw '{\"m\":16,\"ef_construct\":100,\"full_scan_threshold\":null,\
             \"max_indexing_threads\":null}'\n",
            "get_default_hnsw\n",
            "get_default_ivf\n",
            "get_default_quant\n",
            "temps\n",
            "backups docs\n",
        ),
    );
    run.ok()
        .out_has("{\"default_hnsw\":\"set\"}")
        .out_has("\"ef_construct\":100")
        .out_has("[]");
}

#[test]
fn storage_options_reach_the_engine() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let storage = "{\"wal_checkpoint_bytes\":1048576,\"wal_segment_bytes\":1048576,\
                   \"compaction_threshold\":0.3,\"meta_save_interval\":8,\
                   \"payload_block_size\":128,\"payload_page_size\":131072}";

    simvec_with(root, &["--storage", storage], "list")
        .ok()
        .out_has("[]");

    // A storage file is equivalent to the inline form.
    let path = root.join("storage.json");
    std::fs::write(&path, storage).unwrap();
    simvec_with(root, &["--storage-file", path.to_str().unwrap()], "list").ok();

    // Invalid tuning is rejected at open with an invalid-config code.
    let bad = "{\"wal_checkpoint_bytes\":0,\"wal_segment_bytes\":1048576,\
               \"compaction_threshold\":0.3,\"meta_save_interval\":8,\
               \"payload_block_size\":128,\"payload_page_size\":131072}";
    simvec_with(root, &["--storage", bad], "list").fails(5);
}

#[test]
fn memory_limit_options_reach_the_engine() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let storage = "{\"wal_checkpoint_bytes\":1048576,\"wal_segment_bytes\":1048576,\
                   \"compaction_threshold\":0.3,\"meta_save_interval\":8,\
                   \"payload_block_size\":128,\"payload_page_size\":131072,\
                   \"memory_budget_bytes\":1048576,\"max_query_limit\":2,\
                   \"max_query_ef_search\":16,\"max_payload_bytes\":64}";
    let run = |cmd: &str| simvec_with(root, &["--storage", storage], cmd);

    run("create docs '{\"vector_size\":2,\"distance\":\"Cosine\",\"index\":\"Flat\"}'").ok();
    run("upsert docs '[{\"id\":\"a\",\"vector\":[1,0]},{\"id\":\"b\",\"vector\":[0,1]},{\"id\":\"c\",\"vector\":[1,1]}]'").ok();
    run("search docs '{\"vector\":[1,0],\"limit\":2}'")
        .ok()
        .out_has("\"a\"");
    run("search docs '{\"vector\":[1,0],\"limit\":3}'")
        .fails(5)
        .err_has("max_query_limit");
    run("upsert docs '[{\"id\":\"d\",\"vector\":[1,0],\"payload\":{\"big\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"}}]'")
        .fails(5)
        .err_has("payload");
}

#[test]
fn scripts_run_through_the_file_flag() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let path = root.join("setup.simvec");
    std::fs::write(
        &path,
        concat!(
            "create docs '{\"vector_size\":2,\"distance\":\"Cosine\",\"index\":\"Flat\"}'\n",
            "upsert docs '[{\"id\":\"a\",\"vector\":[1,0]}]'\n",
            "count docs\n",
        ),
    )
    .unwrap();

    simvec_options(root, &["--file", path.to_str().unwrap()])
        .ok()
        .out_has("{\"created\":\"docs\"}");
    simvec(root, "count docs").ok().out_has("1");

    // The same script through `.read` inside a batch session: `create` would
    // collide, so the session script only reads the seeded state.
    let again = root.join("read.simvec");
    std::fs::write(&again, "count docs\n").unwrap();
    script(root, &format!(".read {}\n", again.display()))
        .ok()
        .out_has("1");
}

#[test]
fn update_vectors_patches_one_named_space() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    simvec(
        root,
        r#"create multi '{"vector_size":2,"distance":"Cosine","index":"Flat",
            "vectors":{"a":{"kind":"Dense","vector_size":2,"distance":"Cosine"},
            "b":{"kind":"Dense","vector_size":2,"distance":"Dot"}}}'"#,
    )
    .ok();
    simvec(
        root,
        r#"upsert multi '[{"id":"p","vectors":{"a":{"Dense":[1,0]},"b":{"Dense":[1,0]}}}]'"#,
    )
    .ok();

    simvec(root, r#"update_vectors multi p '{"a":{"Dense":[0,1]}}'"#)
        .ok()
        .out_has("{\"updated\":\"p\"}");

    // The patched space changed, the untouched one did not.
    simvec(root, "get multi p")
        .ok()
        .out_has("\"a\":{\"Dense\":[0.0,1.0]}")
        .out_has("\"b\":{\"Dense\":[1.0,0.0]}");
}

#[test]
fn engine_defaults_for_ivf_and_quantization() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let run = script(
        root,
        concat!(
            "set_default_ivf '{\"lists\":null,\"min_build_points\":100,\"sample_limit\":1024,\
             \"kmeans_max_iter\":4,\"drift_threshold\":0.1,\"drift_check_interval\":100,\
             \"default_nprobe\":2,\"auto_promotion\":false}'\n",
            "get_default_ivf\n",
            "set_default_quant '{\"quant_type\":{\"Scalar\":{\"quantile\":0.99,\
             \"always_ram\":true}}}'\n",
            "get_default_quant\n",
        ),
    );
    run.ok()
        .out_has("{\"default_ivf\":\"set\"}")
        .out_has("\"default_nprobe\":2")
        .out_has("{\"default_quant\":\"set\"}")
        .out_has("\"Scalar\"");
}

#[test]
fn promote_and_restore_move_a_temp_collection_over_the_live_one() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    create_dense(root, "live", 2);
    simvec(root, "upsert live '[{\"id\":\"a\",\"vector\":[1,0]}]'").ok();
    create_dense(root, "temp", 2);
    simvec(
        root,
        "upsert temp '[{\"id\":\"b\",\"vector\":[1,0]},{\"id\":\"c\",\"vector\":[0,1]}]'",
    )
    .ok();

    simvec(root, "promote live temp .old-1")
        .ok()
        .out_has("{\"promoted\":\"live\"");
    simvec(root, "count live").ok().out_has("2");
    simvec(root, "backups live").ok().out_has("live.old-1");

    // Restoring the newest backup brings the single-point generation back.
    simvec(root, "restore live").ok().out_has("live.old-1");
    simvec(root, "count live").ok().out_has("1");
}

#[test]
fn engine_introspection_reports_health_version_and_kinds() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    // `health` serializes the engine snapshot, so it is a JSON object.
    let health = simvec(root, "health");
    health.ok();
    assert!(
        health.out().starts_with('{') && health.out().ends_with('}'),
        "health must be a JSON object: {}",
        health.stdout
    );

    // `version` bundles the shell version, engine version and engine name.
    let version = simvec(root, "version");
    version.ok();
    let parsed: serde_json::Value =
        serde_json::from_str(version.out()).unwrap_or_else(|_| panic!("{}", version.stdout));
    assert_eq!(parsed["cli"], env!("CARGO_PKG_VERSION"));
    assert!(
        parsed["engine"].as_str().is_some_and(|v| !v.is_empty()),
        "engine version missing: {}",
        version.stdout
    );
    assert!(
        parsed["name"].as_str().is_some_and(|v| !v.is_empty()),
        "engine name missing: {}",
        version.stdout
    );

    // `--engine` prints the bare string so it can be used in a command
    // substitution.
    let bare = simvec(root, "version --engine");
    bare.ok();
    assert_eq!(bare.out(), parsed["engine"].as_str().unwrap());
    assert!(!bare.out().starts_with('{'));

    // `kinds` lists the vector kinds this build serves.
    let kinds = simvec(root, "kinds");
    kinds.ok();
    let parsed: Vec<String> =
        serde_json::from_str(kinds.out()).unwrap_or_else(|_| panic!("{}", kinds.stdout));
    assert!(parsed.iter().any(|kind| kind == "dense"), "{parsed:?}");
    assert!(parsed.iter().any(|kind| kind == "sparse"), "{parsed:?}");
    assert!(parsed.iter().any(|kind| kind == "multi"), "{parsed:?}");
}

#[test]
fn explain_describes_the_plan_without_searching() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let run = simvec(root, "explain docs '{\"vector\":[1,0],\"limit\":2}'");
    run.ok()
        .out_has("\"collection\":\"docs\"")
        .out_has("\"mode\":\"knn\"")
        .out_has("\"effective_limit\":2")
        .out_has("\"targets\":[\"default\"]")
        .out_has("\"spaces\":1");

    // `--exec` runs the query and appends real execution statistics.
    simvec(root, "explain docs '{\"vector\":[1,0],\"limit\":2}' --exec")
        .ok()
        .out_has("\"collection\":\"docs\"")
        .out_has("\"execution\":{")
        .out_has("\"path\":\"exact\"")
        .out_has("\"results\":");

    simvec(root, "explain nope '{\"vector\":[1,0],\"limit\":1}'").fails(3);
    simvec(root, "explain docs '{bad'").fails(2);
    simvec(root, "explain docs '{\"vector\":[1,0],\"limit\":1}' --nope").fails(2);
}
