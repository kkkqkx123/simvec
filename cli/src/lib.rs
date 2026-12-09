pub mod commands;
pub mod dto;
pub mod error;
pub mod lexer;
pub mod loader;
pub mod output;
pub mod repl;
pub mod shell;
pub mod suggest;

use std::io::IsTerminal;

use simvec::StorageConfig;

use crate::error::{CliError, ErrorKind};
use crate::output::OutputMode;
use crate::shell::Shell;

const USAGE: &str = "\
usage: simvec [OPTIONS] <engine-dir> [command]

Options:
  --batch              read commands from stdin without prompts
  --interactive        force the interactive prompt (after a command or script)
  -f, --file <script>  execute commands from a file before anything else
  --storage <json>     engine-level StorageConfig (WAL, payload, maintenance pool)
  --storage-file <p>   read the StorageConfig from a JSON file
  --mode <name>        result rendering: json|pretty|jsonl|csv|table|raw
  --max-rows <n>       truncate array results to n data rows
  --stats              print rows/bytes/milliseconds per command on stderr
  --error-format <f>   error rendering: auto|text|json (auto = json under an agent runtime)
  --read-only          refuse write commands (create/upsert/delete/…)
  -h, --help           print help
  -V, --version        print version

Exit codes: 0 ok · 1 internal · 2 usage · 3 not found · 4 already exists ·
            5 invalid · 6 corrupt · 7 capacity · 8 io · 9 read-only
";

/// Parse arguments and run the shell, returning the process exit code.
pub fn run(args: Vec<String>) -> i32 {
    match parse_args(args) {
        Ok(Invocation::Help) => {
            print!("{USAGE}");
            0
        }
        Ok(Invocation::Version) => {
            println!("simvec-cli {}", env!("CARGO_PKG_VERSION"));
            0
        }
        Ok(Invocation::Invalid(message)) => {
            eprintln!("{message}\n{USAGE}");
            ErrorKind::Usage.exit_code()
        }
        Ok(Invocation::Run(options)) => run_shell(options),
        Err(err) => {
            eprintln!("Error: {err}");
            ErrorKind::Usage.exit_code()
        }
    }
}

struct Options {
    path: String,
    command: Option<String>,
    batch: bool,
    interactive: bool,
    file: Option<String>,
    storage: Option<StorageConfig>,
    mode: Option<OutputMode>,
    max_rows: Option<usize>,
    stats: bool,
    error_format: ErrorFormat,
    read_only: bool,
}

/// How failures are rendered on stderr.
///
/// Shared by the startup flag and the interactive `.error-format` dot command
/// so both accept the same values and resolve `auto` the same way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ErrorFormat {
    /// `json` when an agent runtime is detected, `text` otherwise.
    Auto,
    Text,
    Json,
}

impl ErrorFormat {
    /// Parse the three accepted spellings. Kept next to `resolve` so the flag
    /// and the dot command cannot drift apart.
    pub(crate) fn parse(value: &str) -> Option<Self> {
        match value {
            "auto" => Some(ErrorFormat::Auto),
            "text" => Some(ErrorFormat::Text),
            "json" => Some(ErrorFormat::Json),
            _ => None,
        }
    }

    pub(crate) fn resolve(self) -> bool {
        match self {
            ErrorFormat::Auto => agent_environment(),
            ErrorFormat::Text => false,
            ErrorFormat::Json => true,
        }
    }
}

/// Environment markers set by agent runtimes.
///
/// Aligned with ladybug's `tools/shell/include/agent_mode.h`, plus simvec's own
/// `SIMVEC_AGENT`. Under any of them errors default to one JSON object per
/// line: a model can parse `{"error":{"kind","code","message"}}` without
/// guessing from prose. Explicit `--error-format`/`.error-format text|json`
/// always wins, so scripts stay predictable.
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
];

fn agent_environment() -> bool {
    AGENT_MARKERS.iter().any(|name| match std::env::var(name) {
        Ok(value) => {
            !value.is_empty() && value != "0" && !value.eq_ignore_ascii_case("false")
        }
        Err(_) => false,
    })
}

enum Invocation {
    Help,
    Version,
    Invalid(String),
    Run(Options),
}

fn run_shell(options: Options) -> i32 {
    // Pass the format, not a resolved bool: `.error-format auto` inside the
    // session must re-detect the environment at the moment an error occurs.
    let error_format = options.error_format;
    let mut shell = match Shell::open(&options.path, options.storage) {
        Ok(shell) => shell,
        Err(err) => {
            report(&err, error_format.resolve());
            return err.exit_code();
        }
    };
    shell.set_error_format(error_format);
    shell.set_read_only(options.read_only);
    shell.set_stats(options.stats);
    if let Some(mode) = options.mode {
        shell.set_mode(mode);
    }
    if let Some(max_rows) = options.max_rows {
        shell.set_max_rows(Some(max_rows));
    }

    let scripted = options.command.is_some() || options.file.is_some() || options.batch;
    let stdin_is_tty = std::io::stdin().is_terminal();
    // A scripted or piped run stops at the first error unless `.bail off`
    // turns that off again inside the session.
    shell.set_bail(scripted || !stdin_is_tty);

    if let Some(file) = options.file.as_deref() {
        if let Err(err) = shell.run_file(file) {
            report(&err, error_format.resolve());
            return err.exit_code();
        }
    }
    if let Some(command) = options.command.as_deref() {
        shell.execute_line(command);
    }

    let ran_input = options.file.is_some() || options.command.is_some();
    if options.interactive || (!ran_input && stdin_is_tty) {
        shell.run_interactive();
    } else if !ran_input {
        // The script owns stdin from here on; `import -` must not steal it.
        loader::claim_stdin();
        shell.run_batch(std::io::stdin().lock());
    }
    shell.exit_code()
}

fn report(err: &CliError, error_json: bool) {
    if error_json {
        eprintln!("{}", err.to_json());
    } else {
        eprintln!("Error: {err}");
    }
}

fn parse_args(args: Vec<String>) -> std::result::Result<Invocation, CliError> {
    let mut path = None;
    let mut command = None;
    let mut batch = false;
    let mut interactive = false;
    let mut file = None;
    let mut storage_json: Option<String> = None;
    let mut storage_file: Option<String> = None;
    let mut mode = None;
    let mut max_rows = None;
    let mut stats = false;
    let mut error_format = ErrorFormat::Auto;
    let mut read_only = false;
    let mut positional_only = false;
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        if positional_only {
            if path.is_none() {
                path = Some(arg);
            } else if command.is_none() {
                command = Some(arg);
            } else {
                return Ok(Invocation::Invalid(format!("unexpected argument: {arg}")));
            }
            continue;
        }
        match arg.as_str() {
            "-h" | "--help" => return Ok(Invocation::Help),
            "-V" | "--version" => return Ok(Invocation::Version),
            "--batch" => batch = true,
            "--interactive" => interactive = true,
            "--stats" => stats = true,
            "--read-only" => read_only = true,
            "--" => positional_only = true,
            "--file" | "-f" => {
                file = Some(require_value(&mut iter, "--file")?);
            }
            "--storage" => storage_json = Some(require_value(&mut iter, "--storage")?),
            "--storage-file" => {
                storage_file = Some(require_value(&mut iter, "--storage-file")?)
            }
            "--mode" => {
                let raw = require_value(&mut iter, "--mode")?;
                mode = Some(OutputMode::parse(&raw).ok_or_else(|| {
                    CliError::usage(format!(
                        "--mode: unknown mode {raw:?}; expected json|pretty|jsonl|csv|table|raw"
                    ))
                })?);
            }
            "--max-rows" => {
                let raw = require_value(&mut iter, "--max-rows")?;
                let rows: usize = raw
                    .parse()
                    .map_err(|err| CliError::usage(format!("--max-rows: invalid number {raw:?}: {err}")))?;
                max_rows = Some(rows);
            }
            "--error-format" => {
                let raw = require_value(&mut iter, "--error-format")?;
                error_format = ErrorFormat::parse(&raw).ok_or_else(|| {
                    CliError::usage(format!(
                        "--error-format: expected auto, text or json, got {raw:?}"
                    ))
                })?;
            }
            other if other.starts_with('-') && other.len() > 1 => {
                return Ok(Invocation::Invalid(format!("unknown option: {other}")))
            }
            other if path.is_none() => path = Some(other.to_string()),
            other if command.is_none() => command = Some(other.to_string()),
            other => return Ok(Invocation::Invalid(format!("unexpected argument: {other}"))),
        }
    }
    if batch && interactive {
        return Ok(Invocation::Invalid(
            "--batch and --interactive cannot be combined".to_string(),
        ));
    }
    if storage_json.is_some() && storage_file.is_some() {
        return Ok(Invocation::Invalid(
            "--storage and --storage-file cannot be combined".to_string(),
        ));
    }
    let storage = match (storage_json, storage_file) {
        (None, None) => None,
        (Some(raw), None) => Some(parse_storage(&raw)?),
        (None, Some(path)) => {
            let raw = std::fs::read_to_string(&path).map_err(|err| {
                CliError::with_kind(
                    ErrorKind::Io,
                    format!("--storage-file: cannot read {path}: {err}"),
                )
            })?;
            Some(parse_storage(&raw)?)
        }
        _ => unreachable!("checked above"),
    };
    let Some(path) = path else {
        return Ok(Invocation::Invalid(
            "engine directory is required".to_string(),
        ));
    };
    Ok(Invocation::Run(Options {
        path,
        command,
        batch,
        interactive,
        file,
        storage,
        mode,
        max_rows,
        stats,
        error_format,
        read_only,
    }))
}

fn require_value(
    iter: &mut impl Iterator<Item = String>,
    flag: &str,
) -> std::result::Result<String, CliError> {
    iter.next()
        .ok_or_else(|| CliError::usage(format!("{flag} needs a value")))
}

fn parse_storage(raw: &str) -> std::result::Result<StorageConfig, CliError> {
    serde_json::from_str(raw).map_err(|err| {
        CliError::usage(format!(
            "--storage: invalid StorageConfig JSON: {err}; every field is required unless it \
             has a default"
        ))
    })
}
