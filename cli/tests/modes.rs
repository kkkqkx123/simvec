//! Output rendering modes and row truncation.

mod common;

use common::{script, script_with, seed_dense, simvec_with};
use tempfile::tempdir;

#[test]
fn jsonl_emits_one_record_per_line() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let run = simvec_with(
        root,
        &["--mode", "jsonl"],
        "search docs '{\"vector\":[1,0],\"limit\":2}'",
    );
    run.ok();
    let lines: Vec<&str> = run.out().lines().collect();
    assert_eq!(
        lines.len(),
        2,
        "jsonl must emit one line per hit: {}",
        run.stdout
    );
    for line in &lines {
        assert!(line.starts_with('{') && line.ends_with('}'), "{line}");
    }
    assert!(lines[0].contains("\"id\":\"a\""), "{}", lines[0]);
}

#[test]
fn csv_renders_a_header_and_rows() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let run = simvec_with(
        root,
        &["--mode", "csv"],
        "search docs '{\"vector\":[1,0],\"limit\":2}'",
    );
    run.ok();
    let lines: Vec<&str> = run.out().lines().collect();
    assert_eq!(lines.len(), 3, "header + 2 rows: {}", run.stdout);
    assert!(lines[0].starts_with("id,"), "header: {}", lines[0]);
    assert!(lines[1].starts_with("a,"), "first row: {}", lines[1]);
    // The payload cell holds JSON, so its commas and quotes must be escaped.
    assert!(
        lines[1].contains("\"{"),
        "payload must be quoted: {}",
        lines[1]
    );
}

#[test]
fn raw_prints_the_payload_only() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let run = simvec_with(root, &["--mode", "raw"], "get docs a");
    run.ok().out_has("\"tag\":\"x\"");
    let body = run.out();
    assert!(
        body.starts_with("{\"n\":"),
        "raw must drop the wrapper: {body}"
    );
    assert!(!body.contains("\"id\""), "raw must not echo the id: {body}");
}

#[test]
fn pretty_indents_the_same_payload() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let run = simvec_with(
        root,
        &["--mode", "pretty"],
        "search docs '{\"vector\":[1,0],\"limit\":1}'",
    );
    run.ok();
    assert!(
        run.out().contains("\n  "),
        "pretty must indent: {}",
        run.stdout
    );
}

#[test]
fn max_rows_truncates_data_only() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let run = simvec_with(
        root,
        &["--max-rows", "2"],
        "search_vector docs '[1,0]' --limit 4",
    );
    run.ok();
    assert_eq!(run.out().matches("\"id\"").count(), 2, "{}", run.stdout);
    run.err_has("truncated 2 of 4 rows");

    // Scalars survive truncation: `count` is not a row set.
    simvec_with(root, &["--max-rows", "1"], "count docs")
        .ok()
        .out_has("4");
}

#[test]
fn session_modes_and_stats_apply_inside_a_script() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let run = script_with(
        root,
        &[],
        concat!(
            ".mode jsonl\n",
            ".max-rows 1\n",
            ".stats on\n",
            "search docs '{\"vector\":[1,0],\"limit\":3}'\n",
        ),
    );
    run.ok();
    assert_eq!(run.out().lines().count(), 1, "stdout: {}", run.stdout);
    run.err_has("\"rows\":1");
    run.err_has("truncated 1 of 3 rows");
}

#[test]
fn table_renders_aligned_columns() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let run = simvec_with(
        root,
        &["--mode", "table"],
        "search docs '{\"vector\":[1,0],\"limit\":2}'",
    );
    run.ok();

    // Keep trailing padding: `out()` trims it, which would hide the last row.
    let lines: Vec<&str> = run.stdout.lines().filter(|line| !line.is_empty()).collect();
    assert!(
        lines.len() >= 4,
        "header + rule + 2 rows expected: {}",
        run.stdout
    );
    // Header carries the hit fields, so `id` must be a column.
    assert!(lines[0].contains("id"), "header: {}", lines[0]);
    // The rule row uses only ASCII rules and joins.
    let rule = lines[1];
    assert!(
        rule.chars().all(|c| c == '-' || c == '+' || c == ' '),
        "rule row must be ASCII: {rule:?}"
    );
    assert!(rule.contains('+'), "rule row must join columns: {rule:?}");
    // Every row is padded to the same display width.
    let width = rule.chars().count();
    for line in &lines {
        assert_eq!(
            line.chars().count(),
            width,
            "row {line:?} is not aligned with the rule"
        );
    }

    // An empty result still renders as a JSON array, not an empty table.
    let empty = simvec_with(
        root,
        &["--mode", "table"],
        "search docs '{\"vector\":[1,0],\"limit\":5,\"filter\":{\"must\":[{\"field\":\"tag\",\"condition\":{\"Match\":{\"value\":\"nope\"}}}]}}'",
    );
    empty.ok().out_has("[]");
}

#[test]
fn max_width_caps_the_total_table_line() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let wide = simvec_with(
        root,
        &["--mode", "table"],
        "search docs '{\"vector\":[1,0],\"limit\":2}'",
    );
    wide.ok();
    let wide_len = wide
        .stdout
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| line.chars().count())
        .max()
        .unwrap_or(0);

    let narrow = simvec_with(
        root,
        &["--mode", "table", "--max-width", "80"],
        "search docs '{\"vector\":[1,0],\"limit\":2}'",
    );
    narrow.ok();
    for line in narrow.stdout.lines().filter(|line| !line.is_empty()) {
        assert!(
            line.chars().count() <= 80,
            "line exceeds the cap: {line:?} in {}",
            narrow.stdout
        );
    }
    assert!(
        narrow
            .stdout
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| line.chars().count())
            .max()
            .unwrap_or(0)
            <= wide_len,
        "capped table must not be wider: {}",
        narrow.stdout
    );

    // The dot command accepts the same spelling; `off` restores no cap.
    let run = script(
        root,
        ".mode table\n.max-width 80\nsearch docs '{\"vector\":[1,0],\"limit\":2}'\n.max-width off\n",
    );
    run.ok();
    for line in run.stdout.lines().filter(|line| !line.is_empty()) {
        assert!(
            line.chars().count() <= 80,
            "dot max-width must apply: {line:?} in {}",
            run.stdout
        );
    }
}
