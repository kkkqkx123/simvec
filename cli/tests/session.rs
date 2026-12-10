//! Shell-level behaviour: dot commands, echo, stats and exit-code retention.

mod common;

use common::{interactive_pipe, script, script_env, seed_dense, simvec, simvec_env};
use tempfile::tempdir;

#[test]
fn path_and_tables_describe_the_session() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    script(root, ".path\n.tables\n")
        .ok()
        .out_has(&root.display().to_string())
        .out_has("[\"docs\"]");
}

#[test]
fn close_removes_the_engine_and_reports_usage() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    script(root, ".close\ncount docs\n")
        .fails(2)
        .err_has("no engine is open");
}

#[test]
fn echo_covers_engine_commands_only() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);
    let run = script(root, ".echo on\ncount docs\n");
    run.ok();
    assert!(run.stderr.contains("+ count docs"), "{}", run.stderr);
    assert!(
        !run.stderr.contains("+ .echo on"),
        "dot commands must not echo themselves: {}",
        run.stderr
    );
}

#[test]
fn stats_report_rows_and_bytes() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let run = script(root, ".stats on\nsearch_vector docs '[1,0]' --limit 2\n");
    run.ok();
    assert!(
        run.stderr.contains("\"rows\":2") && run.stderr.contains("\"bytes\":"),
        "{}",
        run.stderr
    );
}

#[test]
fn max_rows_switch_and_reset() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let truncated = script(root, ".max-rows 1\nsearch_vector docs '[1,0]' --limit 3\n");
    truncated.ok();
    assert_eq!(
        truncated.out().matches("\"id\"").count(),
        1,
        "{}",
        truncated.stdout
    );

    let reset = script(
        root,
        ".max-rows 1\n.max-rows off\nsearch_vector docs '[1,0]' --limit 3\n",
    );
    reset.ok();
    assert_eq!(reset.out().matches("\"id\"").count(), 3, "{}", reset.stdout);
}

#[test]
fn the_first_failure_sets_the_exit_code() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    // `count nope` fails with 3, `.bail off` keeps going, and the later usage
    // failure must not overwrite the first code.
    let run = script(root, ".bail off\ncount nope\ncreate x '{bad'\ncount docs\n");
    run.fails(3).out_has("4");
}

#[test]
fn bail_stops_the_script_at_the_first_error() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let run = script(root, "count nope\ncount docs\n");
    run.fails(3);
    // The second command never ran, so nothing after the failure printed.
    assert_eq!(run.out(), "", "stdout: {}", run.stdout);
}

#[test]
fn mode_switch_in_a_session_affects_later_commands() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let run = script(root, ".mode csv\nsearch_vector docs '[1,0]' --limit 1\n");
    run.ok();
    assert!(run.out().starts_with("id,"), "{}", run.stdout);
}

#[test]
fn version_and_schema_are_available() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    simvec(root, ".version").ok().out_has("simvec-cli");
    simvec(root, ".schema docs")
        .ok()
        .out_has("\"vector_size\":2");
    simvec(root, ".info docs")
        .ok()
        .out_has("\"points_count\":4");
}

#[test]
fn open_switches_the_engine_and_timer_reports_duration() {
    let dir = tempdir().unwrap();
    let first = dir.path().join("first");
    let second = dir.path().join("second");
    std::fs::create_dir_all(&first).unwrap();
    std::fs::create_dir_all(&second).unwrap();
    seed_dense(&first, "alpha", 2);
    seed_dense(&second, "beta", 2);

    let run = script(
        &first,
        &format!(".timer on\n.tables\n.open {}\n.tables\n", second.display()),
    );
    run.ok().out_has("[\"alpha\"]").out_has("[\"beta\"]");
    run.err_has("run time:");
}

#[test]
fn agent_environments_get_json_errors() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    // `auto` (the default) keys off the marker variables an agent runtime
    // exports; the failure channel becomes one JSON object on stderr.
    // Auto agent mode also prints a one-line startup note, so the JSON is
    // the error line, not the whole stream.
    let run = simvec_env(root, &[], &[("CLAUDECODE", "1")], "count nope");
    run.fails(3);
    let parsed = json_error(&run.stderr);
    assert_eq!(parsed["error"]["kind"], "not_found");
    assert_eq!(parsed["error"]["code"], 3);
    assert!(
        parsed["error"]["message"]
            .as_str()
            .is_some_and(|m| !m.is_empty()),
        "{}",
        run.stderr
    );

    // An explicit format always wins, so scripts stay predictable.
    simvec_env(
        root,
        &["--error-format", "text"],
        &[("CLAUDECODE", "1")],
        "count nope",
    )
    .fails(3)
    .err_has("collection not found");
    // A marker set to a false-y value does not trigger JSON.
    simvec_env(root, &[], &[("SIMVEC_AGENT", "0")], "count nope")
        .fails(3)
        .err_has("collection not found");
}

#[test]
fn interactive_pipe_falls_back_to_plain_reading() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    // `--interactive` with a piped stdin must not turn on the line editor:
    // no ANSI escapes in stdout and no prompt noise in the output.
    let run = interactive_pipe(root, "count docs\n");
    run.ok().out_has("4");
    assert!(
        !run.stdout.contains('\u{1b}'),
        "line editor escapes leaked into stdout: {:?}",
        run.stdout
    );
    assert!(
        !run.stderr.contains('\u{1b}'),
        "line editor escapes leaked into stderr: {:?}",
        run.stderr
    );
}

#[test]
fn error_format_dot_command_switches_the_failure_channel() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    let json = script(root, ".error-format json\ncount nope\n");
    json.fails(3);
    let parsed = json_error(&json.stderr);
    assert_eq!(parsed["error"]["code"], 3);

    let text = script(root, ".error-format text\ncount nope\n");
    text.fails(3).err_has("collection not found");
    assert!(!text.stderr.trim_start().starts_with('{'));

    // The dot command accepts the same three spellings as the startup flag,
    // including `auto`: with an agent marker set it switches to JSON at the
    // moment the failure is reported, and without one it stays text.
    let auto_agent = script_env(
        root,
        &[("GEMINI_CLI", "1")],
        ".error-format auto\ncount nope\n",
    );
    auto_agent.fails(3);
    let parsed = json_error(&auto_agent.stderr);
    assert_eq!(parsed["error"]["code"], 3);

    let auto_text = script(root, ".error-format auto\ncount nope\n");
    auto_text.fails(3).err_has("collection not found");
    assert!(!auto_text.stderr.trim_start().starts_with('{'));

    // An unknown spelling is a usage error, not a silent fallback.
    script(root, ".error-format bogus\n")
        .fails(2)
        .err_has("expected auto, text or json");
}

#[test]
fn additional_agent_markers_are_detected() {
    let dir = tempdir().unwrap();
    let root = dir.path();

    // Markers aligned with ladybug's shell (beyond the original four) also
    // switch the failure channel to JSON.
    for marker in [
        "GEMINI_CLI",
        "COPILOT_AGENT",
        "CODEX_CI",
        "AI_AGENT",
        "AGENT",
    ] {
        let run = simvec_env(root, &[], &[(marker, "1")], "count nope");
        run.fails(3);
        let parsed = json_error(&run.stderr);
        assert_eq!(parsed["error"]["code"], 3, "{marker}");
    }
}

/// The JSON error line inside stderr. Auto agent mode prepends a startup
/// note and piped failures may append a `--agent` hint, so callers must not
/// parse the whole stream as one JSON document.
fn json_error(stderr: &str) -> serde_json::Value {
    stderr
        .lines()
        .find_map(|line| {
            let trimmed = line.trim_start();
            trimmed
                .starts_with("{\"error\"")
                .then(|| serde_json::from_str(trimmed).ok())
                .flatten()
        })
        .unwrap_or_else(|| panic!("stderr must contain a JSON error line: {stderr:?}"))
}

#[test]
fn colon_alias_and_case_insensitive_dot_commands() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    script(root, ":tables\n")
        .ok()
        .out_has("[\"docs\"]");
    script(root, ".TABLES\n")
        .ok()
        .out_has("[\"docs\"]");
    script(root, ":HELP :tables\n").ok().out_has(".tables");
    script(root, ".CLEAR\ncount docs\n").ok().out_has("4");
}

#[test]
fn tables_verbose_reports_live_counts() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    script(root, ".tables verbose\n")
        .ok()
        .out_has("\"collection\":\"docs\"")
        .out_has("\"live\":4");
    script(root, ".tables -v\n")
        .ok()
        .out_has("\"live\":4");
    script(root, ".tables bogus\n").fails(2);
}

#[test]
fn init_file_and_history_override_are_honored() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    seed_dense(root, "docs", 2);

    let init = dir.path().join("startup.simvec");
    std::fs::write(&init, ".mode csv\n").unwrap();
    let probed = dir.path().join("probe.simvec");
    std::fs::write(&probed, "count docs\n").unwrap();
    let run = common::script_with(
        root,
        &[
            "--init",
            init.to_str().unwrap(),
            "--history",
            dir.path().join("hist2").to_str().unwrap(),
        ],
        &format!(".read {}\n", probed.display()),
    );
    run.ok().out_has("4");

    common::simvec_options(root, &["--no-init"]).ok();
}
