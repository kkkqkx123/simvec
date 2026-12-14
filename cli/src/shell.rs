use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::time::Instant;

use simvec::{LocalVectorEngine, StorageConfig};

use crate::agent::{self, AgentCaps};
use crate::commands;
use crate::error::{CliError, ErrorKind, Result};
use crate::lexer::{self, Split};
use crate::output::{Output, OutputMode};
use crate::suggest;
use crate::ErrorFormat;

mod dot;

const DOT_COMMANDS: &[(&str, &str)] = &[
    (".open <path>", "open an engine root directory"),
    (".close", "close the current engine"),
    (".quit", "exit the shell"),
    (".clear", "clear the screen"),
    (".help [command]", "print command help"),
    (".path", "print the engine root directory"),
    (".tables [verbose|-v]", "list loaded collections; verbose adds live counts"),
    (".schema <collection>", "print collection configuration"),
    (".info <collection>", "print collection information"),
    (".output <path>", "redirect results to a file"),
    (".stdout", "restore results to stdout"),
    (".read <path>", "execute commands from a file"),
    (".echo on|off", "echo commands before execution"),
    (".bail on|off", "stop scripts on the first error"),
    (".timer on|off", "time engine commands on stderr"),
    (
        ".stats on|off",
        "print rows/bytes/milliseconds after each command",
    ),
    (
        ".mode json|pretty|jsonl|csv|table|raw|agent",
        "select result rendering",
    ),
    (
        ".error-format auto|text|json",
        "select error rendering (auto = json under an agent runtime)",
    ),
    (
        ".read-only on|off",
        "refuse write commands for the rest of the session",
    ),
    (".max-rows <n|off>", "truncate data rows in array results"),
    (".max-width <n|off>", "cap total table width in display columns"),
    (
        ".max-bytes <n|off>",
        "cap printed bytes in agent results (0/-1 = unlimited)",
    ),
    (
        ".max-cell-width <n|off>",
        "cap cell characters in agent results (0/-1 = unlimited)",
    ),
    (".show", "print agent and session status"),
    (".version", "print the shell version"),
];

/// First token with a `:` prefix treated as its `.` alias, lowercased.
/// Engine commands stay case-sensitive; only dot commands normalize.
fn normalize_argv0(raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix(':') {
        format!(".{}", rest.to_ascii_lowercase())
    } else if raw.starts_with('.') {
        raw.to_ascii_lowercase()
    } else {
        raw.to_string()
    }
}

/// Help target with the same alias applied, so `:tables` finds `.tables`.
fn normalize_help_target(raw: &str) -> String {
    normalize_argv0(raw)
}

/// Interactive and batch command processor.
pub struct Shell {
    engine: Option<LocalVectorEngine>,
    storage: Option<StorageConfig>,
    output: Output,
    pending: String,
    bail: bool,
    echo: bool,
    timer: bool,
    stats: bool,
    error_format: ErrorFormat,
    read_only: bool,
    quit: bool,
    exit_code: i32,
    agent_mode: bool,
    agent_env: Option<String>,
    agent_auto_detected: bool,
    agent_flag_given: bool,
    mode_explicit: bool,
    history_override: Option<std::path::PathBuf>,
}

impl Shell {
    pub fn open(path: &str, storage: Option<StorageConfig>) -> Result<Self> {
        let engine = match &storage {
            Some(storage) => LocalVectorEngine::open_with_storage(path, storage.clone())?,
            None => LocalVectorEngine::open(path)?,
        };
        Ok(Self {
            engine: Some(engine),
            storage,
            output: Output::new(),
            pending: String::new(),
            bail: false,
            echo: false,
            timer: false,
            stats: false,
            error_format: ErrorFormat::Auto,
            read_only: false,
            quit: false,
            exit_code: 0,
            agent_mode: false,
            agent_env: None,
            agent_auto_detected: false,
            agent_flag_given: false,
            mode_explicit: false,
            history_override: None,
        })
    }

    /// Override the history file location (`--history`). `None` keeps the
    /// default resolution in `repl.rs`.
    pub fn set_history_override(&mut self, path: Option<std::path::PathBuf>) {
        self.history_override = path;
    }

    pub fn set_bail(&mut self, bail: bool) {
        self.bail = bail;
    }

    pub(crate) fn bail(&self) -> bool {
        self.bail
    }

    /// Clear a quit request without touching the exit code. Startup files
    /// must not be able to end the session on their own.
    pub(crate) fn clear_quit(&mut self) {
        self.quit = false;
    }

    pub fn set_stats(&mut self, stats: bool) {
        self.stats = stats;
    }

    /// Error rendering, shared with the startup `--error-format` flag. Keeping
    /// the enum (not a resolved bool) lets `.error-format auto` detect an agent
    /// at the time a failure is reported.
    pub(crate) fn set_error_format(&mut self, format: ErrorFormat) {
        self.error_format = format;
    }

    /// Refuse every write command. A session guard, not a storage-level lock:
    /// the engine still holds its read-write `flock`.
    pub fn set_read_only(&mut self, read_only: bool) {
        self.read_only = read_only;
    }

    pub fn set_mode(&mut self, mode: OutputMode) {
        self.output.set_mode(mode);
    }

    pub fn set_mode_explicit(&mut self, explicit: bool) {
        self.mode_explicit = explicit;
    }

    pub fn set_agent_mode(&mut self, agent: bool) {
        self.agent_mode = agent;
    }

    pub fn agent_mode(&self) -> bool {
        self.agent_mode
    }

    pub fn set_agent_env(&mut self, env: Option<String>) {
        self.agent_env = env;
    }

    pub fn set_agent_auto_detected(&mut self, auto: bool) {
        self.agent_auto_detected = auto;
    }

    pub fn set_agent_flag_given(&mut self, given: bool) {
        self.agent_flag_given = given;
    }

    pub fn agent_flag_given(&self) -> bool {
        self.agent_flag_given
    }

    pub fn agent_caps(&self) -> AgentCaps {
        self.output.agent_caps()
    }

    pub fn set_max_rows(&mut self, max_rows: Option<usize>) {
        self.output.set_max_rows(max_rows);
    }

    pub fn set_max_bytes(&mut self, max_bytes: Option<u64>) {
        self.output.set_max_bytes(max_bytes);
    }

    pub fn set_max_cell_width(&mut self, max_cell_width: Option<usize>) {
        self.output.set_max_cell_width(max_cell_width);
    }

    pub fn set_max_width(&mut self, max_width: Option<usize>) {
        self.output.set_max_width(max_width);
    }

    pub fn exit_code(&self) -> i32 {
        self.exit_code
    }

    pub fn run_batch<R: BufRead>(&mut self, reader: R) {
        for line in reader.lines() {
            match line {
                Ok(line) => self.execute_line(&line),
                Err(err) => self.report_error(err.into()),
            }
            if self.quit {
                break;
            }
        }
    }

    /// Execute a script file, reporting the file name on open failure.
    pub fn run_file(&mut self, path: &str) -> Result<()> {
        let file = File::open(path)
            .map_err(|err| CliError::new(format!("cannot open script {path}: {err}")))?;
        self.run_batch(BufReader::new(file));
        Ok(())
    }

    /// Interactive session with line editing, history and completion.
    ///
    /// Falls back to plain line reading when no REPL can be built (no tty, no
    /// history path), so `--interactive` on a pipe still consumes stdin.
    pub fn run_interactive(&mut self) {
        let mut repl = crate::repl::Repl::new_with_history(
            command_names().collect(),
            dot_names().collect(),
            self.history_override.clone(),
        );
        let Some(repl) = repl.as_mut() else {
            self.run_plain_interactive();
            return;
        };
        loop {
            if let Some(engine) = &self.engine {
                let names = engine.collection_names();
                repl.refresh_collections(names.clone());
                let mut spaces: Vec<String> = Vec::new();
                for name in &names {
                    if let Ok(Some(config)) = engine.collection_config(name) {
                        for space in config.vectors.keys() {
                            if !spaces.iter().any(|existing| existing == space) {
                                spaces.push(space.clone());
                            }
                        }
                    }
                }
                spaces.sort();
                repl.refresh_spaces(spaces);
            }
            let prompt = if self.pending.is_empty() {
                "simvec> "
            } else {
                "...> "
            };
            match repl.read(prompt) {
                crate::repl::Event::Line(line) => self.execute_line(&line),
                crate::repl::Event::Interrupted => {
                    // Drop a half-typed statement rather than running it.
                    self.pending.clear();
                    eprintln!("^C");
                }
                crate::repl::Event::Eof => break,
            }
            if self.quit {
                break;
            }
        }
        repl.save();
    }

    /// Prompt without a line editor: one `read_line` per statement.
    fn run_plain_interactive(&mut self) {
        let mut line = String::new();
        loop {
            let prompt = if self.pending.is_empty() {
                "simvec> "
            } else {
                "...> "
            };
            print!("{prompt}");
            let _ = io::stdout().flush();
            line.clear();
            match io::stdin().read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => self.execute_line(&line),
                Err(err) => {
                    self.report_error(err.into());
                    break;
                }
            }
            if self.quit {
                break;
            }
        }
    }

    /// Execute one physical line, joining continuation lines when a quote is
    /// still open. Errors are reported once and recorded in the exit status.
    pub fn execute_line(&mut self, line: &str) {
        if self.pending.is_empty() {
            let trimmed = line.trim_start();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                return;
            }
        }

        let candidate = if self.pending.is_empty() {
            line.to_string()
        } else {
            format!("{}\n{}", self.pending, line)
        };
        match lexer::split(&candidate) {
            Ok(Split::Ready(argv)) => {
                self.pending.clear();
                if !argv.is_empty() {
                    self.execute_argv(&argv);
                }
            }
            Ok(Split::Continuation) => {
                self.pending = candidate;
            }
            Err(err) => {
                self.pending.clear();
                self.report_error(CliError::usage(err));
            }
        }
    }

    fn execute_argv(&mut self, argv: &[String]) {
        let normalized = normalize_argv0(&argv[0]);
        let dot = normalized.starts_with('.');
        if self.echo && !dot {
            eprintln!("+ {}", argv.join(" "));
        }
        // `.timer` and `.stats` both need a stopwatch, but they report
        // different things (duration vs rows/bytes/ms).
        let started = (self.timer || self.stats).then(Instant::now);
        let result = if dot {
            let mut normalized_argv = argv.to_vec();
            normalized_argv[0] = normalized.clone();
            self.execute_dot(&normalized_argv)
        } else if !is_engine_command(&argv[0]) {
            Err(unknown_command(&argv[0], command_names()))
        } else if self.read_only && commands::is_write(&argv[0]) {
            Err(CliError::read_only(format!(
                "{}: session is read-only; run .read-only off to allow writes",
                argv[0]
            )))
        } else {
            let engine = match self.engine.as_ref() {
                Some(engine) => engine,
                None => {
                    self.report_error(CliError::usage("no engine is open; use .open <path>"));
                    return;
                }
            };
            let result = commands::execute(engine, &mut self.output, argv);
            if let (Some(started), true) = (started, self.stats) {
                let (rows, bytes) = self.output.stats();
                if result.is_ok() {
                    eprintln!(
                        "{{\"rows\":{rows},\"bytes\":{bytes},\"ms\":{:.3}}}",
                        started.elapsed().as_secs_f64() * 1000.0
                    );
                }
            }
            result
        };
        if let Some(started) = started {
            if self.timer {
                eprintln!("run time: {:?}", started.elapsed());
            }
        }
        if let Err(err) = result {
            self.report_error(err);
        }
    }

    fn execute_engine(&mut self, argv: &[String]) -> Result<()> {
        let engine = self
            .engine
            .as_ref()
            .ok_or_else(|| CliError::usage("no engine is open; use .open <path>"))?;
        commands::execute(engine, &mut self.output, argv)
    }

    fn engine(&self) -> Result<&LocalVectorEngine> {
        self.engine
            .as_ref()
            .ok_or_else(|| CliError::usage("no engine is open; use .open <path>"))
    }

    fn exact(&self, argv: &[String], expected: usize, usage: &str) -> Result<()> {
        if argv.len() == expected {
            Ok(())
        } else {
            Err(CliError::usage(format!("usage: {usage}")))
        }
    }

    fn report_error(&mut self, err: CliError) {
        if self.error_format.resolve() {
            eprintln!("{}", err.to_json());
        } else {
            eprintln!("Error: {err}");
        }
        // A later success must not erase an earlier failure; keep the first
        // code of the run so scripts see the root cause.
        if self.exit_code == 0 {
            self.exit_code = err.exit_code();
        }
        if self.bail {
            self.quit = true;
        }
    }
}

fn is_engine_command(name: &str) -> bool {
    commands::COMMANDS
        .iter()
        .any(|(usage, _)| usage.split_whitespace().next() == Some(name))
}

fn command_names() -> impl Iterator<Item = &'static str> {
    commands::COMMANDS
        .iter()
        .filter_map(|(usage, _)| usage.split_whitespace().next())
}

fn is_dot_command(name: &str) -> bool {
    let normalized = normalize_argv0(name);
    DOT_COMMANDS
        .iter()
        .any(|(usage, _)| usage.split_whitespace().next() == Some(normalized.as_str()))
        || normalized == ".exit"
}

fn dot_names() -> impl Iterator<Item = &'static str> {
    DOT_COMMANDS
        .iter()
        .filter_map(|(usage, _)| usage.split_whitespace().next())
}

fn unknown_command(name: &str, candidates: impl IntoIterator<Item = &'static str>) -> CliError {
    let suggestion = suggest::closest(name, candidates);
    let message = match suggestion {
        Some(candidate) => format!(
            "unknown command: {name}; did you mean {candidate}? (run .help for a command list)"
        ),
        None => format!("unknown command: {name}; run .help for a command list"),
    };
    CliError::with_kind(ErrorKind::Usage, message)
}

fn parse_flag(value: &str, command: &str) -> Result<bool> {
    match value.to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Ok(true),
        "0" | "off" | "false" | "no" => Ok(false),
        _ => Err(CliError::usage(format!(
            "{command}: expected on/off or 1/0, got {value:?}"
        ))),
    }
}

