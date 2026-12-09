#!/usr/bin/env bash
#
# Publish the simvec workspace to crates.io in dependency order.
#
# `simvec` (engine) and `simvec-cli` (shell) are members of one Cargo
# workspace, so both are published with `cargo publish -p <name>` from the
# repository root and share one lockfile and one version
# ([workspace.package]). The shell depends on the engine through
# [workspace.dependencies] as `path` + `version`; publishing rewrites that into
# a registry dependency, so the engine version must already be visible on the
# index before the shell can even be packaged. This script enforces that order,
# waits for the index, and refuses to ship a version the manifests disagree on.
#
# usage: scripts/publish.sh [--dry-run] [--allow-dirty] [--wait SECONDS]

set -euo pipefail
cd "$(dirname "$0")/.."

UA="simvec-publish-script"
ENGINE=simvec
SHELL=simvec-cli
DRY_RUN=false
ALLOW_DIRTY=false
WAIT_SECS=${PUBLISH_WAIT_SECS:-300}

usage() {
    cat <<'EOF'
usage: scripts/publish.sh [options]

  --dry-run       package and verify without uploading. The working tree may be
                  dirty (nothing is uploaded) and the shell step is skipped when
                  the engine version is not on crates.io yet.
  --allow-dirty   publish with uncommitted changes. A real publish refuses a
                  dirty tree otherwise.
  --wait <secs>   seconds to wait for crates.io to expose a fresh upload before
                  giving up on the next crate (default 300, or PUBLISH_WAIT_SECS).
  -h, --help      show this text.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=true ;;
        --allow-dirty) ALLOW_DIRTY=true ;;
        --wait)
            [[ $# -ge 2 ]] || { echo "error: --wait needs a value" >&2; exit 2; }
            WAIT_SECS=$2
            shift
            ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

# First `version = "x"` in a top-level section of a manifest.
section_version() {
    awk -v want="$2" '
        /^\[/ { inside = ($0 == "[" want "]"); next }
        inside && /^[[:space:]]*version[[:space:]]*=/ {
            line = $0
            sub(/^[^"]*"/, "", line)
            sub(/".*$/, "", line)
            print line
            exit
        }
    ' "$1"
}

# `version` of a named entry in [workspace.dependencies] (inline table).
dep_version() {
    awk -v want="$2" '
        /^\[workspace\.dependencies\]/ { inside = 1; next }
        /^\[/ { inside = 0 }
        inside && $0 ~ "^[[:space:]]*" want "[[:space:]]*=" {
            line = $0
            if (match(line, /version[[:space:]]*=[[:space:]]*"[^"]*"/)) {
                found = substr(line, RSTART, RLENGTH)
                sub(/^[^"]*"/, "", found)
                sub(/".*$/, "", found)
                print found
                exit
            }
        }
    ' "$1"
}

ws_version=$(section_version Cargo.toml "workspace.package")
engine_dep=$(dep_version Cargo.toml "$ENGINE")

status=0
if [[ -z "$ws_version" ]]; then
    echo "error: [workspace.package] version is missing from Cargo.toml" >&2
    status=1
fi
if [[ -z "$engine_dep" ]]; then
    echo "error: [workspace.dependencies] $ENGINE has no version" >&2
    status=1
fi
if [[ -n "$ws_version" && -n "$engine_dep" && "$ws_version" != "$engine_dep" ]]; then
    echo "error: version drift between the workspace and the shell's engine dependency" >&2
    echo "  [workspace.package] version      = $ws_version" >&2
    echo "  [workspace.dependencies] $ENGINE = $engine_dep" >&2
    echo "  fix: set the dependency version to $ws_version before publishing" >&2
    status=1
fi
# Both packages must inherit the version; a hardcoded one silently publishes a
# shell that points at an engine release that does not exist.
for manifest in Cargo.toml cli/Cargo.toml; do
    if ! grep -Eq '^version\.workspace[[:space:]]*=[[:space:]]*true' "$manifest"; then
        echo "error: $manifest must declare version.workspace = true" >&2
        status=1
    fi
done
(( status == 0 )) || exit 1

if ! $DRY_RUN && ! $ALLOW_DIRTY; then
    if [[ -n "$(git status --porcelain)" ]]; then
        echo "error: working tree is dirty; commit first or pass --allow-dirty" >&2
        git status --short >&2
        exit 1
    fi
fi

# Prints `present`, `absent`, or `error`. A 429/timeout must not be mistaken for
# "absent", which would re-publish a version that already exists.
crate_state() {
    local code
    code=$(curl -s -A "$UA" --retry 3 --retry-delay 2 --max-time 20 \
        -o /dev/null -w '%{http_code}' \
        "https://crates.io/api/v1/crates/$1/$2" || echo 000)
    case "$code" in
        200) echo present ;;
        404) echo absent ;;
        *) echo error ;;
    esac
}

wait_for_version() {
    local name=$1 version=$2 deadline=$((SECONDS + WAIT_SECS))
    while :; do
        if [[ "$(crate_state "$name" "$version")" == present ]]; then
            return 0
        fi
        (( SECONDS >= deadline )) && return 1
        sleep 5
    done
}

publish_crate() {
    local crate=$1
    shift
    # A local cargo config may replace the crates-io source with a mirror;
    # publishing still targets crates.io, so the registry is named explicitly.
    if $DRY_RUN; then
        # Nothing is uploaded, so a dirty tree is fine and expected.
        cargo publish --registry crates-io --dry-run --allow-dirty -p "$crate" "$@"
    elif $ALLOW_DIRTY; then
        cargo publish --registry crates-io -p "$crate" --allow-dirty "$@"
    else
        cargo publish --registry crates-io -p "$crate" "$@"
    fi
}

echo "simvec workspace $ws_version"
echo

for crate in "$ENGINE" "$SHELL"; do
    echo "=== $crate v$ws_version ==="

    case "$(crate_state "$crate" "$ws_version")" in
        present)
            echo "already published, skipping."
            echo
            continue
            ;;
        error)
            echo "error: cannot query crates.io for $crate v$ws_version" >&2
            exit 1
            ;;
    esac

    if $DRY_RUN && [[ "$crate" == "$SHELL" ]] \
        && [[ "$(crate_state "$ENGINE" "$ws_version")" != present ]]; then
        echo "skipped: the shell packages as a registry dependency on $ENGINE"
        echo "  v$ws_version, which is not on crates.io yet. Publish the engine"
        echo "  first; a dry run of the shell only works after that."
        echo
        continue
    fi

    publish_crate "$crate"

    if ! $DRY_RUN && [[ "$crate" == "$ENGINE" ]]; then
        echo "waiting up to ${WAIT_SECS}s for crates.io to expose $ENGINE v$ws_version ..."
        if ! wait_for_version "$ENGINE" "$ws_version"; then
            echo "error: $ENGINE v$ws_version is still not on the index." >&2
            echo "       re-run this script once it is, to publish $SHELL." >&2
            exit 1
        fi
    fi
    echo
done

echo "done."
