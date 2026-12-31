#!/bin/sh
# Archive one Criterion round so results from different gears never overwrite
# each other.
#
# Usage:
#   scripts/bench-round.sh <round-label> -- <command…>
#
# Example:
#   scripts/bench-round.sh tierB-2026-12 -- cargo bench --bench snapshot_window_bench
#   scripts/bench-round.sh tierA-full     -- cargo bench --bench concurrent_search_bench
#
# What it does:
#   1. Creates target/criterion-archive/<UTC-timestamp>-<round-label>/ and
#      writes meta.txt: git HEAD, a hash of `git status --porcelain`, rustc
#      version, `nproc`, UTC date, /proc/loadavg and the full command.
#   2. Before the run copies every target/criterion/**/new/estimates.json into
#      archive/pre/ with `cp --parents`, preserving the bench/function layout.
#   3. Runs the command with stdout+stderr tee'd into archive/log.txt and
#      preserves the command's exit code.
#   4. After the run copies the same set into archive/post/.
#
# Conventions:
#   - One invocation per gear (e.g. label `tierA-full`, `tierB-full`); a label
#     must carry the gear because numbers from different gears are never
#     comparable. Compare only medians inside the same label.
#   - An empty target/criterion tree (first run, never benchmarked) is not an
#     error: pre/ (or post/) is simply empty.
#
# Exit code: the wrapped command's exit code (2 for usage errors).
set -u

if [ "$#" -lt 3 ] || [ "$2" != "--" ]; then
    echo "usage: $0 <round-label> -- <command…>" >&2
    exit 2
fi

label=$1
shift 2

repo_root=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
cd "$repo_root" || exit 2

stamp=$(date -u +%Y%m%dT%H%M%SZ)
archive="target/criterion-archive/${stamp}-${label}"
mkdir -p "$archive/pre" "$archive/post" || exit 2

# --- meta.txt -----------------------------------------------------------------
{
    echo "label: $label"
    echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "git_head: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
    if [ -d .git ] || git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        echo "git_status_sha256: $(git status --porcelain 2>/dev/null | sha256sum | cut -d' ' -f1)"
    else
        echo "git_status_sha256: unknown"
    fi
    echo "rustc: $(rustc -V 2>/dev/null || echo unknown)"
    echo "nproc: $(nproc 2>/dev/null || echo unknown)"
    if [ -r /proc/loadavg ]; then
        echo "loadavg: $(cat /proc/loadavg)"
    else
        echo "loadavg: n/a"
    fi
    echo "cmd: $*"
} >"$archive/meta.txt"

# --- snapshot helper ----------------------------------------------------------
# copy_estimates <dest-dir>: copy every Criterion estimate file published by
# the last run. No `target/criterion` (or no estimates yet) is fine.
copy_estimates() {
    dest=$1
    [ -d target/criterion ] || return 0
    find target/criterion -path '*/new/estimates.json' 2>/dev/null |
        while IFS= read -r f; do
            [ -n "$f" ] || continue
            cp --parents -p "$f" "$dest/" 2>/dev/null || true
        done
}

copy_estimates "$archive/pre"

# --- run ----------------------------------------------------------------------
# Run, keep stdout/stderr in the log, and preserve the command's exit code.
# (No pipe through tee: `$?` after a pipeline under POSIX sh is tee's status.)
"$@" >"$archive/log.stdout" 2>"$archive/log.stderr"
status=$?
cat "$archive/log.stdout" "$archive/log.stderr" | tee "$archive/log.txt" >/dev/null
cat "$archive/log.stdout"
cat "$archive/log.stderr" >&2
rm -f "$archive/log.stdout" "$archive/log.stderr"
echo "exit_status: $status" >>"$archive/meta.txt"

copy_estimates "$archive/post"

echo "archived: $archive"
exit "$status"
