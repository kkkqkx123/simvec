#!/usr/bin/env bash
set -euo pipefail

# Publish the simvec crates to crates.io in dependency order: the engine
# first, then the CLI that consumes it. `cli/` is its own workspace, so it
# needs its own publish step. The crate root is resolved relative to this
# script so it can be invoked from any directory.
cd "$(dirname "$0")/.."

DRY_RUN=false
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=true
fi

CRATES=(
    "."
    "cli"
)

for crate in "${CRATES[@]}"; do
    manifest="$crate/Cargo.toml"
    # The package name comes from the manifest, not the directory name
    # (`cli/` holds package `simvec-cli`).
    name=$(awk '
        /^\[package\]/ { in_pkg = 1; next }
        /^\[/ { in_pkg = 0 }
        in_pkg && /^name[[:space:]]*=/ {
            sub(/^[^"]*"/, ""); sub(/".*/, ""); print; exit
        }
    ' "$manifest")
    version=$(sed -n 's/^version *= *"\(.*\)".*/\1/p' "$manifest" | head -1)

    echo "=== Publishing $name v$version ==="
    # Skip if this version is already on crates.io (User-Agent is required
    # by the crates.io API).
    if curl -sf -A "simvec-publish-script" -o /dev/null "https://crates.io/api/v1/crates/$name/$version"; then
        echo "Skipping $name v$version: already published."
        echo ""
        continue
    fi

    if $DRY_RUN; then
        cargo publish --dry-run --allow-dirty --registry crates-io --manifest-path "$manifest"
    else
        cargo publish --allow-dirty --registry crates-io --manifest-path "$manifest"
    fi
    echo ""
done

echo "All simvec crates published successfully."
