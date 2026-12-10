//! `import` / `export` round trips in all three formats.

mod common;

use common::{create_dense, script, seed_dense, simvec, simvec_stdin};
use tempfile::tempdir;

#[test]
fn jsonl_round_trips_points_and_payloads() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let file = root.join("docs.jsonl");
    simvec(
        root,
        &format!("export docs '{}' --format jsonl", file.display()),
    )
    .ok()
    .out_has("{\"exported\":4");

    // One record per point, each carrying the named vector map.
    let body = std::fs::read_to_string(&file).unwrap();
    assert_eq!(body.lines().count(), 4, "{body}");
    assert!(body.contains("\"id\":\"a\""), "{body}");
    assert!(body.contains("{\"Dense\":[1.0,0.0]}"), "{body}");

    create_dense(root, "copy", 2);
    simvec(
        root,
        &format!("import copy '{}' --batch-size 2", file.display()),
    )
    .ok()
    .out_has("{\"imported\":4}");

    simvec(root, "count copy").ok().out_has("4");
    simvec(root, "get copy a")
        .ok()
        .out_has("\"tag\":\"x\"")
        .out_has("\"Dense\":[1.0,0.0]");
}

#[test]
fn csv_round_trips_and_quotes_payload_json() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let file = root.join("docs.csv");
    simvec(
        root,
        &format!("export docs '{}' --format csv", file.display()),
    )
    .ok()
    .out_has("{\"exported\":4");

    let body = std::fs::read_to_string(&file).unwrap();
    let mut lines = body.lines();
    assert_eq!(lines.next().unwrap(), "id,vector,payload");
    // The payload column holds JSON, so it is quoted and its quotes doubled.
    assert!(body.contains("\"\"tag\"\":\"\"x\"\""), "{body}");

    create_dense(root, "copy", 2);
    simvec(root, &format!("import copy '{}'", file.display()))
        .ok()
        .out_has("{\"imported\":4}");
    simvec(root, "count copy").ok().out_has("4");
    simvec(root, "get copy a").ok().out_has("\"tag\":\"x\"");
}

#[test]
fn json_array_round_trips_too() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let file = root.join("docs.json");
    simvec(
        root,
        &format!("export docs '{}' --format json", file.display()),
    )
    .ok();

    create_dense(root, "copy", 2);
    simvec(root, &format!("import copy '{}'", file.display()))
        .ok()
        .out_has("{\"imported\":4}");
    simvec(root, "count copy").ok().out_has("4");
}

#[test]
fn import_reads_stdin_and_names_its_columns() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    create_dense(root, "docs", 2);

    // CSV with a custom id column, a semicolon vector and an extra field.
    let csv = "key,vec,color\nx,1;0,red\ny,0;1,blue\n";
    simvec_stdin(
        root,
        "import docs - --format csv --id-field key --vector-field vec",
        csv,
    )
    .ok()
    .out_has("{\"imported\":2}");
    simvec(root, "get docs x")
        .ok()
        .out_has("\"color\":\"red\"")
        .out_has("\"Dense\":[1.0,0.0]");

    // JSONL from stdin.
    let jsonl = "{\"id\":\"z\",\"vector\":[0.5,0.5]}\n";
    simvec_stdin(root, "import docs -", jsonl)
        .ok()
        .out_has("{\"imported\":1}");
    simvec(root, "count docs").ok().out_has("3");
}

#[test]
fn export_to_stdout_keeps_the_stream_clean() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let run = simvec(root, "export docs - --format jsonl");
    run.ok().out_has("\"id\":\"a\"");
    // The summary must not pollute the data stream.
    assert_eq!(run.out().lines().count(), 4, "stdout: {}", run.stdout);
    run.err_has("exported 4 points");
}

#[test]
fn limits_filters_and_vectors_are_honoured() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let limited = root.join("limited.jsonl");
    simvec(
        root,
        &format!("export docs '{}' --limit 2", limited.display()),
    )
    .ok()
    .out_has("{\"exported\":2");
    assert_eq!(
        std::fs::read_to_string(&limited).unwrap().lines().count(),
        2
    );

    let filtered = root.join("filtered.jsonl");
    simvec(
        root,
        &format!(
            r#"export docs '{}' --filter '{{"must":[{{"field":"tag","condition":{{"Match":{{"value":"x"}}}}}}]}}'"#,
            filtered.display()
        ),
    )
    .ok()
    .out_has("{\"exported\":1");

    let no_vector = root.join("nov.jsonl");
    simvec(
        root,
        &format!("export docs '{}' --no-vector", no_vector.display()),
    )
    .ok();
    let body = std::fs::read_to_string(&no_vector).unwrap();
    // A `--no-vector` read returns a `Dense([])` placeholder; export drops it
    // instead of writing an empty vector that could not be imported back.
    assert!(!body.contains("Dense"), "{body}");
    assert!(body.contains("\"payload\""), "{body}");
}

#[test]
fn csv_export_rejects_a_named_layout_instead_of_dropping_spaces() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    simvec(
        root,
        r#"create multi '{"vector_size":2,"distance":"Cosine","index":"Flat",
            "vectors":{"a":{"kind":"Dense","vector_size":2,"distance":"Cosine"},
            "b":{"kind":"Dense","vector_size":2,"distance":"Dot"}}}'"#,
    )
    .ok();

    let file = root.join("multi.csv");
    simvec(
        root,
        &format!("export multi '{}' --format csv", file.display()),
    )
    .fails(2)
    .err_has("single-space collections only");
}

#[test]
fn import_refuses_to_steal_the_script_stdin() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    create_dense(root, "docs", 2);

    // In a batch session stdin carries the commands, so `-` must be refused.
    script(root, "import docs - --format jsonl\n")
        .fails(2)
        .err_has("stdin already carries the command script");
}

#[test]
fn malformed_input_names_the_line() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    create_dense(root, "docs", 2);

    let file = root.join("bad.jsonl");
    std::fs::write(&file, "{\"id\":\"a\",\"vector\":[1,0]}\n{oops\n").unwrap();
    simvec(root, &format!("import docs '{}'", file.display()))
        .fails(2)
        .err_has("line 2");
}

#[test]
fn infer_types_restores_scalars_but_keeps_leading_zeros() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    create_dense(root, "plain", 2);
    create_dense(root, "typed", 2);

    let file = root.join("rows.csv");
    std::fs::write(&file, "id,vector,n,f,flag,code\np1,1;0,42,3.5,true,007\n").unwrap();

    // Default: every non-mapped cell stays a string, so a round trip cannot
    // silently change values.
    simvec(
        root,
        &format!("import plain '{}' --format csv", file.display()),
    )
    .ok();
    simvec(root, "get plain p1")
        .ok()
        .out_has("\"n\":\"42\"")
        .out_has("\"flag\":\"true\"")
        .out_has("\"code\":\"007\"");

    // Opt-in inference restores numbers and booleans, but a leading zero stays
    // a string so identifiers like 007 do not turn into 7.
    simvec(
        root,
        &format!(
            "import typed '{}' --format csv --infer-types",
            file.display()
        ),
    )
    .ok();
    simvec(root, "get typed p1")
        .ok()
        .out_has("\"n\":42")
        .out_has("\"f\":3.5")
        .out_has("\"flag\":true")
        .out_has("\"code\":\"007\"");
}
