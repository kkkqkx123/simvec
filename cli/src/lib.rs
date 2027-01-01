pub mod agent;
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
  --init <script>      execute a startup file before --file (default ~/.simvecrc)
  --no-init            skip the default startup file
  --history <path>     override the interactive history file
  --storage <json>     engine-level StorageConfig (WAL, payload, maintenance, memory budgets and query/payload limits)
  --storage-file <p>   read the StorageConfig from a JSON file
  --mode <name>        result rendering: json|pretty|jsonl|csv|table|raw|agent
  --max-rows <n>       truncate array results to n data rows (off/0/-1 = unlimited)
  --max-width <n>      cap total table width in display columns (off/0/-1 = unlimited)
  --max-bytes <n>      agent cap on printed bytes (off/0/-1 = unlimited)
  --max-cell-width <n> agent cap on cell characters (off/0/-1 = unlimited)
  --agent              force agent mode on (compact Markdown, capped results, JSON errors)
  --no-agent           force agent mode off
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
    init: Option<String>,
    no_init: bool,
    history: Option<String>,
    storage: Option<StorageConfig>,
    mode: Option<OutputMode>,
    max_rows: Option<usize>,
    max_rows_set: bool,
    max_width: Option<usize>,
    max_width_set: bool,
    max_bytes: Option<u64>,
    max_bytes_set: bool,
    max_cell_width: Option<usize>,
    max_cell_width_set: bool,
    agent: Option<bool>,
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
            ErrorFormat::Auto => agent::agent_environment(),
            ErrorFormat::Text => false,
            ErrorFormat::Json => true,
        }
    }
}

/// Re-exported for tests and shell status; single source lives in `agent`.
// The `Run(Options)` variant dominates in steady state; boxing it would put an
// indirection on the hot path, so keep the layout as-is.
#[allow(clippy::large_enum_variant)]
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
    if let Some(path) = options.history.as_deref() {
        shell.set_history_override(Some(std::path::PathBuf::from(path)));
    }
    if options.max_width_set {
        shell.set_max_width(options.max_width);
    }
    let mode_explicit = options.mode.is_some();
    if let Some(mode) = options.mode {
        shell.set_mode(mode);
    }
    shell.set_mode_explicit(mode_explicit);
    // Caps: explicit flags win; agent defaults fill the gaps only when agent
    // result mode is on. Non-agent runs keep unlimited unless asked.
    let stdout_is_tty = std::io::stdout().is_terminal();
    let detected_env = agent::detect_agent_env();
    let agent_flag_given = options.agent.is_some();
    let agent_on = if let Some(forced) = options.agent {
        forced
    } else if agent::env_forces_agent_on() {
        true
    } else if mode_explicit {
        false
    } else {
        detected_env.is_some() && !stdout_is_tty
    };
    let agent_auto = agent_on && options.agent.is_none() && !agent::env_forces_agent_on() && !mode_explicit;
    shell.set_agent_mode(agent_on);
    shell.set_agent_env(detected_env.clone());
    shell.set_agent_auto_detected(agent_auto);
    shell.set_agent_flag_given(agent_flag_given);
    if agent_on {
        let defaults = agent::AgentCaps::default();
        shell.set_max_rows(options.max_rows.or(if options.max_rows_set {
            None
        } else {
            defaults.max_rows
        }));
        shell.set_max_bytes(options.max_bytes.or(if options.max_bytes_set {
            None
        } else {
            defaults.max_bytes
        }));
        shell.set_max_cell_width(options.max_cell_width.or(if options.max_cell_width_set {
            None
        } else {
            defaults.max_cell_width
        }));
        if !mode_explicit {
            shell.set_mode(crate::output::OutputMode::Agent);
            shell.set_mode_explicit(false);
        }
    } else {
        if let Some(max_rows) = options.max_rows {
            shell.set_max_rows(Some(max_rows));
        }
        if options.max_width_set {
            shell.set_max_width(options.max_width);
        }
        if let Some(max_bytes) = options.max_bytes {
            shell.set_max_bytes(Some(max_bytes));
        }
        if let Some(max_cell_width) = options.max_cell_width {
            shell.set_max_cell_width(Some(max_cell_width));
        }
    }
    if agent_auto {
        if let Some(env) = detected_env.as_deref() {
            eprintln!(
                "simvec agent mode on: {env} is set and stdout is not a terminal; --no-agent turns it off, .help agent explains the output"
            );
        }
    }

    let scripted = options.command.is_some() || options.file.is_some() || options.batch;
    let stdin_is_tty = std::io::stdin().is_terminal();
    // A scripted or piped run stops at the first error unless `.bail off`
    // turns that off again inside the session.
    shell.set_bail(scripted || !stdin_is_tty);

    // Startup file first, then the explicit script. The default file is
    // silent when absent; an explicit path is an error when unreadable.
    // Startup failures never end the session on their own.
    if !options.no_init {
        let default_init = default_init_path();
        match options.init.as_deref() {
            Some(path) => {
                if let Err(err) = shell.run_file(path) {
                    report(&err, error_format.resolve());
                    return err.exit_code();
                }
            }
            None => {
                if let Some(path) = default_init.as_deref() {
                    if std::path::Path::new(path).exists() {
                        let saved_bail = shell.bail();
                        shell.set_bail(false);
                        let _ = shell.run_file(path);
                        shell.set_bail(saved_bail);
                        shell.clear_quit();
                    }
                }
            }
        }
    }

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
    let code = shell.exit_code();
    if code != 0 && !shell.agent_mode() && !stdout_is_tty && !shell.agent_flag_given() {
        eprintln!(
            "hint: --agent renders errors as JSON and results compactly for AI agents (simvec --help lists all options; --no-agent disables this hint)"
        );
    }
    code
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
    let mut init = None;
    let mut no_init = false;
    let mut history = None;
    let mut storage_json: Option<String> = None;
    let mut storage_file: Option<String> = None;
    let mut mode = None;
    let mut max_rows: Option<usize> = None;
    let mut max_rows_set = false;
    let mut max_width: Option<usize> = None;
    let mut max_width_set = false;
    let mut max_bytes: Option<u64> = None;
    let mut max_bytes_set = false;
    let mut max_cell_width: Option<usize> = None;
    let mut max_cell_width_set = false;
    let mut agent: Option<bool> = None;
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
            "--init" => {
                init = Some(require_value(&mut iter, "--init")?);
            }
            "--no-init" => no_init = true,
            "--history" => {
                history = Some(require_value(&mut iter, "--history")?);
            }
            "--storage" => storage_json = Some(require_value(&mut iter, "--storage")?),
            "--storage-file" => storage_file = Some(require_value(&mut iter, "--storage-file")?),
            "--mode" => {
                let raw = require_value(&mut iter, "--mode")?;
                mode = Some(OutputMode::parse(&raw).ok_or_else(|| {
                    CliError::usage(format!(
                        "--mode: unknown mode {raw:?}; expected json|pretty|jsonl|csv|table|raw|agent"
                    ))
                })?);
            }
            "--max-rows" => {
                let raw = require_value(&mut iter, "--max-rows")?;
                max_rows = agent::parse_cap(&raw, "--max-rows").map_err(CliError::usage)?;
                max_rows_set = true;
            }
            "--max-width" => {
                let raw = require_value(&mut iter, "--max-width")?;
                max_width = agent::parse_cap(&raw, "--max-width").map_err(CliError::usage)?;
                max_width_set = true;
            }
            "--max-bytes" => {
                let raw = require_value(&mut iter, "--max-bytes")?;
                let parsed =
                    agent::parse_cap(&raw, "--max-bytes").map_err(CliError::usage)?;
                max_bytes = parsed.map(|value| value as u64);
                max_bytes_set = true;
            }
            "--max-cell-width" => {
                let raw = require_value(&mut iter, "--max-cell-width")?;
                max_cell_width =
                    agent::parse_cap(&raw, "--max-cell-width").map_err(CliError::usage)?;
                max_cell_width_set = true;
            }
            "--agent" => agent = Some(true),
            "--no-agent" => agent = Some(false),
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
        init,
        no_init,
        history,
        storage,
        mode,
        max_rows,
        max_rows_set,
        max_width,
        max_width_set,
        max_bytes,
        max_bytes_set,
        max_cell_width,
        max_cell_width_set,
        agent,
        stats,
        error_format,
        read_only,
    }))
}

/// Default startup file, or `None` when no home directory is known.
fn default_init_path() -> Option<String> {
    std::env::var_os("HOME")
        .map(std::path::PathBuf::from)
        .map(|home| home.join(".simvecrc").display().to_string())
}

fn require_value(
    iter: &mut impl Iterator<Item = String>,
    flag: &str,
) -> std::result::Result<String, CliError> {
    iter.next()
        .ok_or_else(|| CliError::usage(format!("{flag} needs a value")))
}

fn parse_storage(raw: &str) -> std::result::Result<StorageConfig, CliError> {
    let invalid = |err: String| CliError::usage(format!("--storage: invalid StorageConfig JSON: {err}"));
    let patch: serde_json::Value = serde_json::from_str(raw).map_err(|err| invalid(err.to_string()))?;
    let patch = patch
        .as_object()
        .ok_or_else(|| invalid("storage JSON must be an object".to_string()))?;
    // Partial JSON is merged over defaults, matching the C ABI
    // `simvec_open_with_storage_json` contract; unknown keys are rejected so
    // a typo cannot silently drop an intended limit.
    let mut merged =
        serde_json::to_value(StorageConfig::default()).map_err(|err| invalid(err.to_string()))?;
    {
        let object = merged
            .as_object_mut()
            .expect("StorageConfig serializes to an object");
        for (key, value) in patch {
            if !object.contains_key(key) {
                return Err(invalid(format!("unknown StorageConfig field '{key}'")));
            }
            object.insert(key.clone(), value.clone());
        }
    }
    serde_json::from_value(merged).map_err(|err| invalid(err.to_string()))
}
