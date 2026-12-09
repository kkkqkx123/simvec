use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::time::Instant;

use simvec::{LocalVectorEngine, StorageConfig};

use crate::commands;
use crate::error::{CliError, ErrorKind, Result};
use crate::lexer::{self, Split};
use crate::output::{Output, OutputMode};
use crate::suggest;
use crate::ErrorFormat;

const DOT_COMMANDS: &[(&str, &str)] = &[
    (".open <path>", "open an engine root directory"),
    (".close", "close the current engine"),
    (".quit", "exit the shell"),
    (".help [command]", "print command help"),
    (".path", "print the engine root directory"),
    (".tables", "list loaded collections"),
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
        ".mode json|pretty|jsonl|csv|table|raw",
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
    (".version", "print the shell version"),
];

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
        })
    }

    pub fn set_bail(&mut self, bail: bool) {
        self.bail = bail;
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

    pub fn set_max_rows(&mut self, max_rows: Option<usize>) {
        self.output.set_max_rows(max_rows);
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
        let mut repl = crate::repl::Repl::new(command_names().collect(), dot_names().collect());
        let Some(repl) = repl.as_mut() else {
            self.run_plain_interactive();
            return;
        };
        loop {
            if let Some(engine) = &self.engine {
                repl.refresh_collections(engine.collection_names());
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
        if self.echo && !argv[0].starts_with('.') {
            eprintln!("+ {}", argv.join(" "));
        }
        // `.timer` and `.stats` both need a stopwatch, but they report
        // different things (duration vs rows/bytes/ms).
        let started = (self.timer || self.stats).then(Instant::now);
        let result = if argv[0].starts_with('.') {
            self.execute_dot(argv)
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

    fn execute_dot(&mut self, argv: &[String]) -> Result<()> {
        if !is_dot_command(&argv[0]) {
            return Err(unknown_command(&argv[0], dot_names()));
        }
        match argv[0].as_str() {
            ".open" => {
                self.exact(argv, 2, ".open <path>")?;
                let engine = match &self.storage {
                    Some(storage) => {
                        LocalVectorEngine::open_with_storage(&argv[1], storage.clone())?
                    }
                    None => LocalVectorEngine::open(&argv[1])?,
                };
                self.engine = Some(engine);
                Ok(())
            }
            ".close" => {
                self.exact(argv, 1, ".close")?;
                self.engine = None;
                Ok(())
            }
            ".quit" | ".exit" => {
                self.exact(argv, 1, ".quit")?;
                self.quit = true;
                Ok(())
            }
            ".help" => {
                if argv.len() > 2 {
                    return Err(CliError::usage("usage: .help [command]"));
                }
                let target = argv.get(1).map(String::as_str);
                let text = match target {
                    Some(name) if name.starts_with('.') => dot_help_text(Some(name))?,
                    other => commands::help_text(other)?,
                };
                // Explicit help is a result, not a diagnostic: stdout.
                print!("{text}");
                io::stdout().flush()?;
                Ok(())
            }
            ".path" => {
                self.exact(argv, 1, ".path")?;
                let root = self.engine()?.root_dir().display().to_string();
                self.output.print_json(&serde_json::json!({ "root": root }))
            }
            ".tables" => {
                self.exact(argv, 1, ".tables")?;
                let names = self.engine()?.collection_names();
                self.output.print_json(&names)
            }
            ".schema" => {
                self.exact(argv, 2, ".schema <collection>")?;
                let args = vec!["config".to_string(), argv[1].clone()];
                self.execute_engine(&args)
            }
            ".info" => {
                self.exact(argv, 2, ".info <collection>")?;
                let args = vec!["info".to_string(), argv[1].clone()];
                self.execute_engine(&args)
            }
            ".output" => {
                self.exact(argv, 2, ".output <path>")?;
                self.output.redirect(Path::new(&argv[1]))
            }
            ".stdout" => {
                self.exact(argv, 1, ".stdout")?;
                self.output.reset();
                Ok(())
            }
            ".read" => {
                self.exact(argv, 2, ".read <path>")?;
                self.run_file(&argv[1])
            }
            ".echo" => {
                self.exact(argv, 2, ".echo on|off")?;
                self.echo = parse_flag(&argv[1], ".echo")?;
                Ok(())
            }
            ".bail" => {
                self.exact(argv, 2, ".bail on|off")?;
                self.bail = parse_flag(&argv[1], ".bail")?;
                Ok(())
            }
            ".timer" => {
                self.exact(argv, 2, ".timer on|off")?;
                self.timer = parse_flag(&argv[1], ".timer")?;
                Ok(())
            }
            ".stats" => {
                self.exact(argv, 2, ".stats on|off")?;
                self.stats = parse_flag(&argv[1], ".stats")?;
                Ok(())
            }
            ".mode" => {
                self.exact(argv, 2, ".mode json|pretty|jsonl|csv|table|raw")?;
                let mode = OutputMode::parse(&argv[1]).ok_or_else(|| {
                    CliError::usage(format!(
                        ".mode: unknown mode {}; expected json|pretty|jsonl|csv|table|raw",
                        argv[1]
                    ))
                })?;
                self.output.set_mode(mode);
                Ok(())
            }
            ".error-format" => {
                self.exact(argv, 2, ".error-format auto|text|json")?;
                self.error_format = ErrorFormat::parse(&argv[1]).ok_or_else(|| {
                    CliError::usage(format!(
                        ".error-format: expected auto, text or json, got {:?}",
                        argv[1]
                    ))
                })?;
                Ok(())
            }
            ".read-only" => {
                self.exact(argv, 2, ".read-only on|off")?;
                self.read_only = parse_flag(&argv[1], ".read-only")?;
                Ok(())
            }
            ".max-rows" => {
                self.exact(argv, 2, ".max-rows <n|off>")?;
                if argv[1].eq_ignore_ascii_case("off") || argv[1] == "0" {
                    self.output.set_max_rows(None);
                } else {
                    let rows: usize = argv[1].parse().map_err(|err| {
                        CliError::usage(format!(".max-rows: invalid number {}: {err}", argv[1]))
                    })?;
                    self.output.set_max_rows(Some(rows));
                }
                Ok(())
            }
            ".version" => {
                self.exact(argv, 1, ".version")?;
                println!("simvec-cli {}", env!("CARGO_PKG_VERSION"));
                Ok(())
            }
            other => Err(CliError::usage(format!("unknown command: {other}"))),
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
    DOT_COMMANDS
        .iter()
        .any(|(usage, _)| usage.split_whitespace().next() == Some(name))
        || name == ".exit"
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

fn dot_help_text(command: Option<&str>) -> Result<String> {
    match command {
        Some(name) => DOT_COMMANDS
            .iter()
            .find(|(usage, _)| usage.split_whitespace().next() == Some(name))
            .map(|(usage, summary)| format!("{usage}\n  {summary}\n"))
            .ok_or_else(|| CliError::usage(format!("unknown command: {name}"))),
        None => {
            let mut text = String::from("shell commands:\n");
            for (usage, summary) in DOT_COMMANDS {
                text.push_str(&format!("  {usage}\n      {summary}\n"));
            }
            Ok(text)
        }
    }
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
