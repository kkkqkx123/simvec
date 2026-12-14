//! Exit-code taxonomy and error rendering.

mod common;

use common::{create_dense, script_with, simvec, simvec_options, simvec_with};
use tempfile::tempdir;

#[test]
fn usage_errors_exit_two() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    // Missing positional arguments.
    simvec(root, "create").fails(2);
    simvec(root, "count").fails(2);
    // Unknown option / command.
    simvec_with(root, &["--nope"], "list").fails(2);
    simvec(root, "no_such_command").fails(2);
    // Malformed JSON is a usage problem, not a runtime failure.
    simvec(root, "create docs '{not json'").fails(2);

    // Mutually exclusive search controls.
    create_dense(root, "docs", 2);
    simvec(
        root,
        "search_vector docs '[1,0]' --radius 0.5 --threshold 0.2",
    )
    .fails(2);
    simvec(
        root,
        "search_vector docs '[1,0]' --threshold 0.2 --no-threshold",
    )
    .fails(2)
    .err_has("mutually exclusive");
    // Unknown flag on the one-shot search path.
    simvec(root, "search_vector docs '[1,0]' --wat").fails(2);
}

#[test]
fn missing_collections_and_points_exit_three() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    create_dense(root, "docs", 2);

    simvec(root, "count nope").fails(3).err_has("not found");
    simvec(root, "info nope").fails(3);
    simvec(root, "config nope").fails(3);
    simvec(root, "spaces nope").fails(3);
    simvec(root, "get docs ghost")
        .fails(3)
        .err_has("point not found");
    simvec(root, "upsert nope '[{\"id\":\"a\",\"vector\":[1,0]}]'").fails(3);
}

#[test]
fn duplicate_collection_exits_four() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    create_dense(root, "docs", 2);
    simvec(
        root,
        "create docs '{\"vector_size\":2,\"distance\":\"Cosine\",\"index\":\"Flat\"}'",
    )
    .fails(4)
    .err_has("already exists");
}

#[test]
fn rejected_values_exit_five() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    // Zero dimension is invalid configuration.
    simvec(
        root,
        "create bad '{\"vector_size\":0,\"distance\":\"Cosine\",\"index\":\"Flat\"}'",
    )
    .fails(5);
    // Dimension mismatch is invalid data.
    create_dense(root, "docs", 2);
    simvec(root, "upsert docs '[{\"id\":\"a\",\"vector\":[1,0,0]}]'").fails(5);
    simvec(
        root,
        "update_index docs '{\"vector_size\":3,\"distance\":\"Cosine\",\"index\":\"Flat\"}'",
    )
    .fails(5);
}

#[test]
fn io_failures_exit_eight() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let file = root.join("not-a-dir");
    std::fs::write(&file, b"x").unwrap();

    // The engine root must be a directory.
    let run = simvec_options(&file, &[]);
    assert_eq!(run.code, 8, "stderr: {}", run.stderr);
}

#[test]
fn json_error_format_is_machine_readable() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    simvec_with(root, &["--error-format", "json"], "count nope")
        .fails(3)
        .err_has("\"kind\":\"not_found\"")
        .err_has("\"code\":3");

    simvec_with(root, &["--error-format", "json"], "nope")
        .fails(2)
        .err_has("\"kind\":\"usage\"");
}

#[test]
fn unknown_command_suggests_the_nearest_one() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    simvec(root, "serch docs")
        .fails(2)
        .err_has("did you mean search");
    simvec(root, ".tabel")
        .fails(2)
        .err_has("did you mean .tables");
}

#[test]
fn help_is_a_result_not_a_diagnostic() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    // Explicit help goes to stdout so it can be piped.
    let run = simvec(root, ".help create");
    run.ok().out_has("create <collection>");
    assert!(
        !run.stderr.contains("create <collection>"),
        "help must not be duplicated on stderr: {}",
        run.stderr
    );

    // An unknown help target is a usage error.
    simvec(root, ".help bogus")
        .fails(2)
        .err_has("unknown command");

    // The whole table is available too.
    simvec(root, ".help").ok().out_has("search_vector");

    // Top-level help goes to stdout as well.
    simvec_options(root, &["--help"])
        .ok()
        .out_has("usage: simvec");
}

#[test]
fn read_only_sessions_refuse_writes_with_code_nine() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    create_dense(root, "docs", 2);
    simvec(root, "upsert docs '[{\"id\":\"a\",\"vector\":[1,0]}]'").ok();

    // Reads stay available.
    simvec_with(root, &["--read-only"], "count docs")
        .ok()
        .out_has("1");

    // Every write command is refused with the dedicated code.
    for command in [
        "upsert docs '[{\"id\":\"b\",\"vector\":[0,1]}]'",
        "delete docs '[\"a\"]'",
        "drop docs",
        "compact docs",
        "create other '{\"vector_size\":2,\"distance\":\"Cosine\",\"index\":\"Flat\"}'",
    ] {
        let run = simvec_with(root, &["--read-only"], command);
        run.fails(9);
        run.err_has("read-only");
    }

    // The session switch lifts the guard for the rest of the script.
    script_with(
        root,
        &["--read-only"],
        concat!(
            "count docs\n",
            ".read-only off\n",
            "upsert docs '[{\"id\":\"b\",\"vector\":[0,1]}]'\n",
        ),
    )
    .ok()
    .out_has("\"upserted\":1");
}
