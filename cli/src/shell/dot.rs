use std::io::{self, Write};

use crate::agent;
use crate::commands;
use crate::error::{CliError, Result};

use super::*;

impl Shell {
    pub(super) fn execute_dot(&mut self, argv: &[String]) -> Result<()> {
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
            ".clear" => {
                self.exact(argv, 1, ".clear")?;
                print!("\x1b[H\x1b[2J");
                io::stdout().flush()?;
                Ok(())
            }
            ".help" => {
                if argv.len() > 2 {
                    return Err(CliError::usage("usage: .help [command]"));
                }
                let raw = argv.get(1).map(String::as_str);
                let normalized = raw.map(normalize_help_target);
                let target = normalized.as_deref();
                if target == Some("agent") || target == Some(".agent") {
                    print!("{}", agent_help_text());
                    io::stdout().flush()?;
                    return Ok(());
                }
                let text = match target {
                    Some(name) if name.starts_with('.') => dot_help_text(Some(name))?,
                    Some(name) => commands::help_text(Some(name))?,
                    None => commands::help_text(None)?,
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
                if argv.len() > 2 {
                    return Err(CliError::usage("usage: .tables [verbose|-v]"));
                }
                let verbose = match argv.get(1).map(String::as_str) {
                    None => false,
                    Some("verbose") | Some("-v") | Some("--verbose") => true,
                    Some(other) => {
                        return Err(CliError::usage(format!(
                            "usage: .tables [verbose|-v]; unexpected argument: {other}"
                        )))
                    }
                };
                let engine = self.engine()?;
                let names = engine.collection_names();
                if !verbose {
                    self.output.print_json(&names)
                } else {
                    let mut rows = Vec::with_capacity(names.len());
                    for name in &names {
                        let mut row = serde_json::Map::new();
                        row.insert(
                            "collection".to_string(),
                            serde_json::Value::String(name.clone()),
                        );
                        let live = engine.count(name).unwrap_or(0);
                        row.insert("live".to_string(), serde_json::json!(live));
                        match engine.collection_config(name)? {
                            Some(config) => {
                                row.insert(
                                    "spaces".to_string(),
                                    serde_json::json!(config.vectors.len()),
                                );
                                if let Some((space, params)) = config.vectors.iter().next() {
                                    let label = if space.is_empty() {
                                        "default".to_string()
                                    } else {
                                        space.clone()
                                    };
                                    row.insert(
                                        "example".to_string(),
                                        serde_json::json!(format!(
                                            "{label}:{:?}/dim={}",
                                            params.kind(),
                                            params.vector_size()
                                        )),
                                    );
                                    row.insert(
                                        "distance".to_string(),
                                        serde_json::json!(params.distance()),
                                    );
                                    row.insert(
                                        "index".to_string(),
                                        serde_json::json!(params.index()),
                                    );
                                }
                            }
                            None => {
                                row.insert("spaces".to_string(), serde_json::json!(0));
                            }
                        }
                        rows.push(serde_json::Value::Object(row));
                    }
                    self.output.print_json(&rows)
                }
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
                self.exact(argv, 2, ".mode json|pretty|jsonl|csv|table|raw|agent")?;
                let mode = OutputMode::parse(&argv[1]).ok_or_else(|| {
                    CliError::usage(format!(
                        ".mode: unknown mode {}; expected json|pretty|jsonl|csv|table|raw|agent",
                        argv[1]
                    ))
                })?;
                self.output.set_mode(mode);
                self.mode_explicit = true;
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
                let parsed =
                    agent::parse_cap(&argv[1], ".max-rows").map_err(CliError::usage)?;
                self.output.set_max_rows(parsed);
                Ok(())
            }
            ".max-bytes" => {
                self.exact(argv, 2, ".max-bytes <n|off>")?;
                let parsed =
                    agent::parse_cap(&argv[1], ".max-bytes").map_err(CliError::usage)?;
                self.output.set_max_bytes(parsed.map(|value| value as u64));
                Ok(())
            }
            ".max-cell-width" => {
                self.exact(argv, 2, ".max-cell-width <n|off>")?;
                let parsed = agent::parse_cap(&argv[1], ".max-cell-width")
                    .map_err(CliError::usage)?;
                self.output.set_max_cell_width(parsed);
                Ok(())
            }
            ".max-width" => {
                self.exact(argv, 2, ".max-width <n|off>")?;
                let parsed = agent::parse_cap(&argv[1], ".max-width")
                    .map_err(CliError::usage)?;
                self.output.set_max_width(parsed);
                Ok(())
            }
            ".show" => {
                self.exact(argv, 1, ".show")?;
                self.print_show();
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

}

impl Shell {
    fn print_show(&self) {
        if self.agent_mode {
            let id = match self.agent_env.as_deref() {
                Some(env) => agent::agent_id_for_env(env),
                None => "flag".to_string(),
            };
            if self.agent_auto_detected {
                if let Some(env) = self.agent_env.as_deref() {
                    println!("agent: on ({id}, auto-detected via {env})");
                } else {
                    println!("agent: on ({id})");
                }
            } else {
                println!("agent: on ({id})");
            }
        } else {
            println!("agent: off");
        }
        let mode_label = if self.agent_mode && !self.mode_explicit {
            format!("{} (agent auto)", self.output.mode().as_str())
        } else if self.mode_explicit {
            format!("{} (explicit)", self.output.mode().as_str())
        } else {
            self.output.mode().as_str().to_string()
        };
        println!("mode: {mode_label}");
        let caps = self.output.agent_caps();
        let rows = caps.max_rows.map_or("unlimited".to_string(), |v| v.to_string());
        let bytes = caps.max_bytes.map_or("unlimited".to_string(), |v| v.to_string());
        let cell = caps
            .max_cell_width
            .map_or("unlimited".to_string(), |v| v.to_string());
        println!("max-rows: {rows}, max-bytes: {bytes}, max-cell-width: {cell} (0/-1 = unlimited)");
        let width = self.output.max_width().map_or("unlimited".to_string(), |v| v.to_string());
        println!("max-width: {width} (0/-1 = unlimited, table only)");
        println!("stats: {}", if self.stats { "on" } else { "off" });
        match self.engine.as_ref() {
            None => println!("(no engine is open; use .open <path>)"),
            Some(engine) => {
                let names = engine.collection_names();
                if names.is_empty() {
                    println!("(no collections)");
                }
                for name in names {
                    match engine.collection_config(&name) {
                        Ok(Some(config)) => {
                            let live = engine.count(&name).unwrap_or(0);
                            let spaces = config.vectors.len();
                            let detail = config
                                .vectors
                                .iter()
                                .next()
                                .map(|(space, params)| {
                                    let label = if space.is_empty() {
                                        "default".to_string()
                                    } else {
                                        space.clone()
                                    };
                                    format!(
                                        "{label}:{:?}/dim={}",
                                        params.kind(),
                                        params.vector_size()
                                    )
                                })
                                .unwrap_or_default();
                            if spaces <= 1 {
                                println!("- {name}: live={live}, {detail}");
                            } else {
                                println!("- {name}: live={live}, spaces={spaces}, e.g. {detail}");
                            }
                        }
                        Err(_) | Ok(None) => println!("- {name}: unavailable"),
                    }
                }
            }
        }
    }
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


fn agent_help_text() -> String {
    let mut text = String::from("Agent mode renders results and errors for AI coding agents.\n");
    text.push_str("It turns on automatically when an agent env var (e.g. CLAUDECODE) is set,\n");
    text.push_str("stdout is not a terminal, and no output-format flag was passed.\n");
    text.push_str("--agent forces it on, --no-agent forces it off, SIMVEC_AGENT_MODE=1 forces it on.\n");
    text.push_str("\nOutput rules:\n");
    text.push_str("  - results are compact Markdown tables, one row per record\n");
    text.push_str("  - at most 200 rows / 65536 bytes print in full; beyond that the\n");
    text.push_str("    first and last 20 rows are shown around an omitted-rows marker,\n");
    text.push_str("    plus a footer with an order-dependent hash of the full result\n");
    text.push_str("  - long cell values are cut at 1000 chars with a marker; vectors keep dim\n");
    text.push_str("  - errors go to stderr as JSON {kind, code, message}\n");
    text.push_str("\nUseful settings (explicit settings win over agent defaults):\n");
    text.push_str("  .mode agent|json|..., .max-rows N, .max-bytes N, .max-cell-width N (0/-1 = unlimited)\n");
    text.push_str("  .max-width N caps table lines; .show (agent status), .tables [-v] (names or details)\n");
    text.push_str("  dot commands accept a `:` prefix and any case: `:tables`, `.TABLES` work\n");
    text.push_str("  search modes: KNN/Range/TopK via search_vector --radius/--threshold/--limit\n");
    text.push_str("  explain <c> <query_json> shows the plan; --exec runs it and reports execution stats\n");
    text
}
