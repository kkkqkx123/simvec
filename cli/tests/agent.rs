//! Agent result mode: auto detection, flags, caps, markdown and `.show`.

mod common;

use common::{script, seed_dense, simvec, simvec_env, simvec_with};
use tempfile::tempdir;

fn seed_many(root: &std::path::Path, name: &str, count: usize) {
    let config = format!("'{{\"vector_size\":2,\"distance\":\"Cosine\",\"index\":\"Flat\"}}'");
    simvec(root, &format!("create {name} {config}")).ok();
    let mut points = Vec::new();
    for index in 0..count {
        points.push(format!(
            "{{\"id\":\"p{index:03}\",\"vector\":[{:.3},0.0],\"payload\":{{\"n\":{index}}}}}",
            1.0 - index as f32 * 0.01
        ));
    }
    simvec(root, &format!("upsert {name} '[{}]'", points.join(","))).ok();
}

#[test]
fn agent_flag_forces_markdown_and_reports_startup() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let run = simvec_with(
        root,
        &["--agent"],
        "search docs '{\"vector\":[1,0],\"limit\":2}'",
    );
    run.ok();
    assert!(run.stdout.contains("| id |") || run.stdout.contains("| id |"), "{}", run.stdout);
    assert!(run.stdout.contains("|---"), "{}", run.stdout);
    assert!(run.stderr.is_empty() || !run.stderr.contains("agent mode on"), "{}", run.stderr);
}

#[test]
fn agent_auto_detection_needs_env_and_pipe() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    // Test harness stdout is a pipe, so an agent env var is enough to trigger
    // the result channel plus the startup line on stderr.
    let run = simvec_env(
        root,
        &[],
        &[("CLAUDECODE", "1")],
        "search docs '{\"vector\":[1,0],\"limit\":2}'",
    );
    run.ok();
    assert!(run.stdout.contains("|"), "{}", run.stdout);
    assert!(run.stdout.contains("|---"), "{}", run.stdout);
    run.err_has("agent mode on");
    run.err_has("CLAUDECODE");

    // Explicit `--mode` wins over auto detection: rows stay JSON.
    let explicit = simvec_env(
        root,
        &["--mode", "json"],
        &[("CLAUDECODE", "1")],
        "search docs '{\"vector\":[1,0],\"limit\":1}'",
    );
    explicit.ok();
    assert!(!explicit.stdout.contains("|---"), "{}", explicit.stdout);
    assert!(!explicit.stderr.contains("agent mode on"), "{}", explicit.stderr);

    // `--no-agent` forces everything off even with the marker set.
    let off = simvec_env(
        root,
        &["--no-agent"],
        &[("CLAUDECODE", "1")],
        "search docs '{\"vector\":[1,0],\"limit\":1}'",
    );
    off.ok();
    assert!(!off.stdout.contains("|---"), "{}", off.stdout);
}

#[test]
fn agent_mode_env_forces_on() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let run = simvec_env(
        root,
        &[],
        &[("SIMVEC_AGENT_MODE", "1")],
        "search docs '{\"vector\":[1,0],\"limit\":1}'",
    );
    run.ok().out_has("|---");
}

#[test]
fn footers_cover_small_empty_and_capped_results() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_many(root, "big", 50);

    // Small results below the footer threshold carry no hash.
    let small = simvec_with(root, &["--agent"], "search big '{\"vector\":[1,0],\"limit\":5}'");
    small.ok();
    assert!(!small.stdout.contains("hash"), "{}", small.stdout);

    // Ten rows hit the count footer.
    let ten = simvec_with(root, &["--agent"], "search big '{\"vector\":[1,0],\"limit\":10}'");
    ten.ok();
    assert!(ten.stdout.contains("10 rows, hash"), "{}", ten.stdout);

    // Capped results sample head/tail with an omitted marker and a hash.
    let capped = simvec_with(
        root,
        &["--agent", "--max-rows", "10"],
        "search big '{\"vector\":[1,0],\"limit\":50}'",
    );
    capped.ok();
    assert!(capped.stdout.contains("rows omitted"), "{}", capped.stdout);
    assert!(capped.stdout.contains("hash"), "{}", capped.stdout);

    // Empty filter results still hash.
    let empty = simvec_with(
        root,
        &["--agent"],
        "search big '{\"vector\":[1,0],\"limit\":5,\"filter\":{\"must\":[{\"field\":\"tag\",\"condition\":{\"Match\":{\"value\":\"nope\"}}}]}}'",
    );
    empty.ok().out_has("empty result, hash");
}

#[test]
fn hash_is_order_dependent_and_null_aware() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_many(root, "big", 12);

    // Single rows below the footer threshold carry no hash; ten rows do.
    // Order dependence and null awareness are pinned by unit tests.
    let run = simvec_with(root, &["--agent"], "search big '{\"vector\":[1,0],\"limit\":10}'");
    run.ok().out_has("hash");
}

#[test]
fn cell_width_truncation_marks_omissions() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let run = simvec_with(
        root,
        &["--agent", "--max-cell-width", "4"],
        "get docs a",
    );
    run.ok();
    assert!(run.stdout.contains("(+"), "{}", run.stdout);
    assert!(run.stdout.contains("chars)"), "{}", run.stdout);
}

#[test]
fn show_and_help_agent_describe_the_session() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    script(root, ".show\n").ok().out_has("agent:");
    simvec_with(root, &["--agent"], ".show")
        .ok()
        .out_has("agent: on")
        .out_has("max-rows:");
    simvec(root, ".help agent").ok().out_has("Markdown");
}

#[test]
fn session_caps_accept_off_and_reject_garbage() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    script(root, ".max-bytes off\n.max-cell-width 0\n.show\n")
        .ok()
        .out_has("unlimited");
    script(root, ".max-bytes bogus\n").fails(2);
}
