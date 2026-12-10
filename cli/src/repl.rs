//! Line editing, history and completion for the interactive shell.
//!
//! Kept separate from [`crate::shell::Shell`] on purpose: batch runs, `--file`
//! scripts and the test suite never construct a REPL, so they keep working
//! without a terminal, and a REPL that cannot initialise only degrades the
//! prompt (the shell falls back to plain `read_line`).

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use rustyline::completion::{Completer, FilenameCompleter, Pair};
use rustyline::error::ReadlineError;
use rustyline::highlight::Highlighter;
use rustyline::hint::Hinter;
use rustyline::history::DefaultHistory;
use rustyline::validate::Validator;
use rustyline::{Config, Context, Editor, Helper};

/// Default history size; older entries are dropped by rustyline.
const HISTORY_LIMIT: usize = 1000;

/// Commands whose first argument is not a collection name.
/// Dot commands whose first argument is a filesystem path. E6 promised Tab
/// completion for these; the generic branch below would try to complete a
/// collection name instead, so they are routed to rustyline's filename
/// completer.
const PATH_ARG_COMMANDS: &[&str] = &[".read", ".output", ".open", ":read", ":output", ":open"];

/// Long options offered after commands that take flags. Kept next to the
/// parser in `commands.rs`; a new flag needs an entry here to be completed.
fn flags_for(command: &str) -> &'static [&'static str] {
    match command {
        "search_vector" => &[
            "--space",
            "--limit",
            "--offset",
            "--radius",
            "--max-results",
            "--threshold",
            "--no-threshold",
            "--filter",
            "--nprobe",
            "--with-payload",
            "--with-vector",
            "--no-payload",
            "--no-vector",
            "--without-payload",
            "--without-vector",
        ],
        "scroll" | "scroll_filter" => &[],
        "import" => &[
            "--format",
            "--batch-size",
            "--id-field",
            "--vector-field",
            "--vector-sep",
            "--space",
            "--infer-types",
        ],
        "export" => &[
            "--format",
            "--batch-size",
            "--limit",
            "--filter",
            "--with-payload",
            "--with-vector",
            "--no-payload",
            "--no-vector",
        ],
        _ => &[],
    }
}

const NO_COLLECTION_ARG: &[&str] = &[
    "list",
    "path",
    "health",
    "version",
    "kinds",
    "maintenance",
    "temps",
    "txn",
    "get_default_hnsw",
    "get_default_ivf",
    "get_default_quant",
    "set_default_hnsw",
    "set_default_ivf",
    "set_default_quant",
    "verify_snapshot",
    "restore_snapshot",
];

/// Outcome of one prompt.
pub enum Event {
    /// A submitted line, without its newline.
    Line(String),
    /// Ctrl-C: the caller drops any pending continuation and keeps going.
    Interrupted,
    /// Ctrl-D, a closed terminal, or an unusable terminal.
    Eof,
}

/// Prompt with history, completion and Ctrl-C handling.
pub struct Repl {
    editor: Editor<SimvecHelper, DefaultHistory>,
    history_path: Option<PathBuf>,
    names: Arc<Mutex<Vec<String>>>,
    spaces: Arc<Mutex<Vec<String>>>,
}

/// Decide whether `head` (everything before the word being completed) starts
/// with a path-taking dot command. `head` may already contain part of the path
/// (e.g. `.read sub/`); rustyline's filename completer resolves the current
/// word from `line`/`pos`, so only the leading command matters here. Kept as a
/// pure function so the routing can be unit-tested without a terminal.
/// Leading command token with a `:` prefix treated as its `.` alias.
/// Used for path routing and completion so `:read` behaves like `.read`.
fn canonical_command(token: &str) -> String {
    if let Some(rest) = token.strip_prefix(':') {
        format!(".{rest}")
    } else {
        token.to_string()
    }
}

fn wants_path_completion(head: &str) -> bool {
    let command = head.split_whitespace().next().unwrap_or("");
    PATH_ARG_COMMANDS.contains(&command)
        || PATH_ARG_COMMANDS.contains(&canonical_command(command).as_str())
}

impl Repl {
    /// Build a REPL for `commands` (engine commands) and `dot` (shell
    /// commands), or `None` when the environment cannot host one.
    pub fn new(commands: Vec<&'static str>, dot: Vec<&'static str>) -> Option<Self> {
        Self::new_with_history(commands, dot, None)
    }

    /// Same as [`Repl::new`] with an explicit history file. The shell passes
    /// `--history` through here; tests keep using `new` for the default.
    pub fn new_with_history(
        commands: Vec<&'static str>,
        dot: Vec<&'static str>,
        history_override: Option<PathBuf>,
    ) -> Option<Self> {
        let config = Config::builder()
            .max_history_size(HISTORY_LIMIT)
            .ok()?
            .history_ignore_dups(true)
            .ok()?
            .auto_add_history(false)
            .build();
        let mut editor: Editor<SimvecHelper, DefaultHistory> = Editor::with_config(config).ok()?;
        let names = Arc::new(Mutex::new(Vec::new()));
        let spaces = Arc::new(Mutex::new(Vec::new()));
        editor.set_helper(Some(SimvecHelper {
            commands,
            dot,
            names: Arc::clone(&names),
            spaces: Arc::clone(&spaces),
            file_completer: FilenameCompleter::new(),
        }));
        let history_path = history_override.or_else(history_path);
        if let Some(path) = &history_path {
            // A missing or unreadable history file is not an error: a fresh
            // container simply starts with no history.
            let _ = editor.load_history(path);
        }
        Some(Self {
            editor,
            history_path,
            names,
            spaces,
        })
    }

    /// Refresh the names offered after a command that takes a collection.
    pub fn refresh_collections(&self, names: Vec<String>) {
        if let Ok(mut guard) = self.names.lock() {
            *guard = names;
        }
    }

    /// Refresh the values offered after `--space`.
    pub fn refresh_spaces(&self, spaces: Vec<String>) {
        if let Ok(mut guard) = self.spaces.lock() {
            *guard = spaces;
        }
    }

    /// Read one line, mapping terminal events to [`Event`].
    pub fn read(&mut self, prompt: &str) -> Event {
        match self.editor.readline(prompt) {
            Ok(line) => {
                if !line.trim().is_empty() {
                    let _ = self.editor.add_history_entry(line.as_str());
                }
                Event::Line(line)
            }
            Err(ReadlineError::Interrupted) => Event::Interrupted,
            Err(_) => Event::Eof,
        }
    }

    /// Write the session history back. Called once, on the way out.
    pub fn save(&mut self) {
        let Some(path) = &self.history_path else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = self.editor.save_history(path);
    }
}

struct SimvecHelper {
    commands: Vec<&'static str>,
    dot: Vec<&'static str>,
    names: Arc<Mutex<Vec<String>>>,
    spaces: Arc<Mutex<Vec<String>>>,
    file_completer: FilenameCompleter,
}

impl Completer for SimvecHelper {
    type Candidate = Pair;

    fn complete(
        &self,
        line: &str,
        pos: usize,
        ctx: &Context<'_>,
    ) -> rustyline::Result<(usize, Vec<Pair>)> {
        let before = &line[..pos];
        let start = before
            .rfind(char::is_whitespace)
            .map_or(0, |index| index + 1);
        let word = &before[start..];
        let head = before[..start].trim();

        // `.read`/`.output`/`.open` take a filesystem path, not a collection
        // name. Delegate to rustyline's filename completer (E6).
        if wants_path_completion(head) {
            return self.file_completer.complete(line, pos, ctx);
        }

        if head.is_empty() {
            // First token: shell commands and engine commands. A leading
            // `:` completes the dot alias while keeping the colon shape.
            if let Some(rest) = word.strip_prefix(':') {
                let mut out = Vec::new();
                for name in self.dot.iter() {
                    let short = name.strip_prefix('.').unwrap_or(name);
                    if short.starts_with(rest) {
                        out.push(Pair {
                            display: format!(":{short}"),
                            replacement: format!(":{short}"),
                        });
                    }
                }
                return Ok((start, out));
            }
            let mut out = Vec::new();
            for name in self.dot.iter().chain(self.commands.iter()) {
                if name.starts_with(word) {
                    out.push(Pair {
                        display: (*name).to_string(),
                        replacement: (*name).to_string(),
                    });
                }
            }
            return Ok((start, out));
        }
        // Long options for commands that take flags; prefix-filtered so a
        // stray `--` never floods the candidate list.
        if word.starts_with('-') {
            let command = head.split_whitespace().next().unwrap_or("");
            let mut out = Vec::new();
            for flag in flags_for(command) {
                if flag.starts_with(word) {
                    out.push(Pair {
                        display: (*flag).to_string(),
                        replacement: (*flag).to_string(),
                    });
                }
            }
            return Ok((start, out));
        }
        // `--space <name>` takes a vector space, not a collection. Complete
        // from the union of spaces seen across collections.
        if head.split_whitespace().last() == Some("--space") {
            let mut out = Vec::new();
            if let Ok(spaces) = self.spaces.lock() {
                for name in spaces.iter() {
                    if name.starts_with(word) {
                        out.push(Pair {
                            display: name.clone(),
                            replacement: name.clone(),
                        });
                    }
                }
            }
            return Ok((start, out));
        }
        let command = head.split_whitespace().next().unwrap_or("");
        let first_argument = head.split_whitespace().count() == 1;
        if !first_argument || NO_COLLECTION_ARG.contains(&command) {
            return Ok((start, Vec::new()));
        }
        let mut out = Vec::new();
        if let Ok(names) = self.names.lock() {
            for name in names.iter() {
                if name.starts_with(word) {
                    out.push(Pair {
                        display: name.clone(),
                        replacement: name.clone(),
                    });
                }
            }
        }
        Ok((start, out))
    }
}

impl Hinter for SimvecHelper {
    type Hint = String;
}

impl Highlighter for SimvecHelper {}

impl Validator for SimvecHelper {}

impl Helper for SimvecHelper {}

/// `$SIMVEC_HISTORY`, else `$XDG_STATE_HOME/simvec/history`, else
/// `~/.simvec_history`.
fn history_path() -> Option<PathBuf> {
    if let Some(custom) = std::env::var_os("SIMVEC_HISTORY") {
        return Some(PathBuf::from(custom));
    }
    if let Some(state) = std::env::var_os("XDG_STATE_HOME") {
        return Some(PathBuf::from(state).join("simvec").join("history"));
    }
    std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".simvec_history"))
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use rustyline::completion::Completer;
    use rustyline::history::DefaultHistory;
    use rustyline::Context;

    use super::{canonical_command, flags_for, wants_path_completion, SimvecHelper};

    #[test]
    fn routes_dot_command_path_arguments_to_the_file_completer() {
        for command in [".read", ".output", ".open"] {
            assert!(wants_path_completion(command), "{command}");
            // head may already carry part of the path being completed.
            assert!(
                wants_path_completion(&format!("{command} /tmp/")),
                "{command}"
            );
        }
        // Non-path dot commands and engine commands keep the generic branch.
        assert!(!wants_path_completion(".tables"));
        assert!(!wants_path_completion("count"));
        assert!(!wants_path_completion(""));
    }

    #[test]
    fn completes_space_names_after_space_flag() {
        let helper = SimvecHelper {
            commands: vec!["search_vector"],
            dot: vec![],
            names: Arc::new(Mutex::new(vec!["docs".to_string()])),
            spaces: Arc::new(Mutex::new(vec!["text".to_string(), "image".to_string()])),
            file_completer: rustyline::completion::FilenameCompleter::new(),
        };
        let line = "search_vector docs --space ";
        let history = DefaultHistory::new();
        let ctx = Context::new(&history);
        let (_, candidates) = helper.complete(line, line.len(), &ctx).unwrap();
        assert_eq!(candidates.len(), 2);
    }

    #[test]
    fn colon_prefix_completes_dot_commands() {
        let helper = SimvecHelper {
            commands: vec!["count"],
            dot: terminal_dot(),
            names: Arc::new(Mutex::new(Vec::new())),
            spaces: Arc::new(Mutex::new(Vec::new())),
            file_completer: rustyline::completion::FilenameCompleter::new(),
        };
        let line = ":ta";
        let history = DefaultHistory::new();
        let ctx = Context::new(&history);
        let (_, candidates) = helper.complete(line, line.len(), &ctx).unwrap();
        assert!(
            candidates.iter().any(|pair| pair.display == ":tables"),
            "colon completion missing :tables"
        );
    }

    fn terminal_dot() -> Vec<&'static str> {
        vec![".tables", ".help"]
    }

    #[test]
    fn flag_names_complete_after_known_commands() {
        assert!(flags_for("search_vector").contains(&"--space"));
        assert!(flags_for("count").is_empty());
        assert_eq!(canonical_command(":read"), ".read");
        assert_eq!(canonical_command(".TABLES"), ".TABLES");
    }

    #[test]
    fn completes_real_paths_for_dot_commands() {
        let dir = std::env::temp_dir().join("simvec-repl-completion-test");
        let _ = std::fs::create_dir_all(&dir);
        let unique = dir.join("simvec_completion_probe.simvec");
        std::fs::write(&unique, "").unwrap();

        let helper = SimvecHelper {
            commands: vec!["count"],
            dot: vec![".read", ".tables"],
            names: Arc::new(Mutex::new(Vec::new())),
            spaces: Arc::new(Mutex::new(Vec::new())),
            file_completer: rustyline::completion::FilenameCompleter::new(),
        };
        let line = format!(".read {}", unique.display());
        let history = DefaultHistory::new();
        let ctx = Context::new(&history);
        let (_, candidates) = helper.complete(&line, line.len(), &ctx).unwrap();
        let hit = candidates
            .iter()
            .any(|pair| pair.display.contains("simvec_completion_probe.simvec"));
        let shown: Vec<&str> = candidates
            .iter()
            .map(|pair| pair.display.as_str())
            .collect();
        assert!(hit, "expected a filename candidate for {line:?}: {shown:?}");

        let _ = std::fs::remove_file(&unique);
    }
}
