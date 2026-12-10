//! Shared helpers for the CLI integration tests.
//!
//! Tests drive the real binary with a single command string, exactly like a
//! user would type it (JSON arguments wrapped in single quotes so the shell
//! lexer preserves them), plus stdin scripts and exit codes.

#![allow(dead_code)]

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

pub struct Run {
    pub code: i32,
    pub stdout: String,
    pub stderr: String,
}

/// Environment variables that make the binary switch errors to JSON. The test
/// suite may itself run under an agent (these are exported by CI runners), so
/// every child clears them and only the agent tests set one back. Kept in sync
/// with `cli/src/agent.rs::AGENT_MARKERS` plus `AGENT_MODE_ENV`.
const AGENT_MARKERS: &[&str] = &[
    "SIMVEC_AGENT",
    "AI_AGENT",
    "AGENT",
    "CLAUDECODE",
    "CODEX_CI",
    "CODEX_SANDBOX",
    "CODEX_THREAD_ID",
    "CURSOR_AGENT",
    "GEMINI_CLI",
    "COPILOT_AGENT",
    "COPILOT_CLI",
    "COPILOT_AGENT_SESSION_ID",
    "SIMVEC_AGENT_MODE",
];

fn base_command() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_simvec"));
    for marker in AGENT_MARKERS {
        command.env_remove(marker);
    }
    command
}

impl Run {
    #[track_caller]
    pub fn ok(&self) -> &Self {
        assert_eq!(
            self.code, 0,
            "expected success\nstdout: {}\nstderr: {}",
            self.stdout, self.stderr
        );
        self
    }

    #[track_caller]
    pub fn fails(&self, code: i32) -> &Self {
        assert_eq!(
            self.code, code,
            "expected exit {code}\nstdout: {}\nstderr: {}",
            self.stdout, self.stderr
        );
        self
    }

    #[track_caller]
    pub fn out_has(&self, needle: &str) -> &Self {
        assert!(
            self.stdout.contains(needle),
            "stdout must contain {needle:?}\nstdout: {}\nstderr: {}",
            self.stdout,
            self.stderr
        );
        self
    }

    #[track_caller]
    pub fn err_has(&self, needle: &str) -> &Self {
        assert!(
            self.stderr.contains(needle),
            "stderr must contain {needle:?}\nstdout: {}\nstderr: {}",
            self.stdout,
            self.stderr
        );
        self
    }

    pub fn out(&self) -> &str {
        self.stdout.trim()
    }
}

fn spawn(root: &Path, options: &[&str], command: Option<&str>) -> Run {
    let mut args: Vec<String> = options.iter().map(|option| option.to_string()).collect();
    args.push(root.display().to_string());
    if let Some(command) = command {
        args.push(command.to_string());
    }
    let output = base_command().args(&args).output().expect("run simvec");
    Run {
        code: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
    }
}

/// Run one command string against `root`.
pub fn simvec(root: &Path, command: &str) -> Run {
    spawn(root, &[], Some(command))
}

/// Run one command with leading options (`--mode`, `--error-format`, …).
pub fn simvec_with(root: &Path, options: &[&str], command: &str) -> Run {
    spawn(root, options, Some(command))
}

/// Run one command with leading options and extra environment variables.
pub fn simvec_env(root: &Path, options: &[&str], env: &[(&str, &str)], command: &str) -> Run {
    let mut args: Vec<String> = options.iter().map(|option| option.to_string()).collect();
    args.push(root.display().to_string());
    args.push(command.to_string());
    let mut child = base_command();
    for (key, value) in env {
        child.env(key, value);
    }
    let output = child.args(&args).output().expect("run simvec");
    Run {
        code: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
    }
}

/// Run with options but without a command (for `--file`, `--help`, …).
pub fn simvec_options(root: &Path, options: &[&str]) -> Run {
    spawn(root, options, None)
}

/// Run one command with data piped to stdin (`import -`).
pub fn simvec_stdin(root: &Path, command: &str, input: &str) -> Run {
    let mut child = base_command()
        .arg(root)
        .arg(command)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn simvec");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(input.as_bytes())
        .expect("write stdin");
    let output = child.wait_with_output().expect("wait simvec");
    Run {
        code: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
    }
}

/// Feed a script to a batch session.
pub fn script(root: &Path, text: &str) -> Run {
    script_with(root, &[], text)
}

pub fn script_with(root: &Path, options: &[&str], text: &str) -> Run {
    let mut child = base_command()
        .args(options)
        .arg("--batch")
        .arg(root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn simvec");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(text.as_bytes())
        .expect("write script");
    let output = child.wait_with_output().expect("wait simvec");
    Run {
        code: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
    }
}

/// Feed a script to a batch session with extra environment variables set.
/// Used to check that `.error-format auto` re-detects an agent at error time.
pub fn script_env(root: &Path, env: &[(&str, &str)], text: &str) -> Run {
    let mut child = base_command();
    for (key, value) in env {
        child.env(key, value);
    }
    let mut child = child
        .arg("--batch")
        .arg(root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn simvec");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(text.as_bytes())
        .expect("write script");
    let output = child.wait_with_output().expect("wait simvec");
    Run {
        code: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
    }
}

/// Feed a script through `--interactive` while stdin is a pipe. The shell must
/// notice the missing TTY and read lines plainly instead of turning on the
/// line editor.
pub fn interactive_pipe(root: &Path, text: &str) -> Run {
    let mut child = base_command()
        .arg("--interactive")
        .arg(root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn simvec");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(text.as_bytes())
        .expect("write script");
    let output = child.wait_with_output().expect("wait simvec");
    Run {
        code: output.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
    }
}

/// Create a flat dense collection with `dim` dimensions.
pub fn create_dense(root: &Path, name: &str, dim: usize) {
    let config = format!("'{{\"vector_size\":{dim},\"distance\":\"Cosine\",\"index\":\"Flat\"}}'");
    simvec(root, &format!("create {name} {config}")).ok();
}

/// A dense collection carrying four points with distinct scores against
/// `[1, 0]`.
pub fn seed_dense(root: &Path, name: &str, dim: usize) {
    create_dense(root, name, dim);
    simvec(
        root,
        &format!(
            "upsert {name} '[{{\"id\":\"a\",\"vector\":[1,0],\"payload\":{{\"tag\":\"x\",\"n\":1}}}},\
             {{\"id\":\"b\",\"vector\":[0.9,0.1],\"payload\":{{\"tag\":\"y\"}}}},\
             {{\"id\":\"c\",\"vector\":[0.1,0.9]}},\
             {{\"id\":\"d\",\"vector\":[0,1]}}]'"
        ),
    )
    .ok();
}
