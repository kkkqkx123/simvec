#!/usr/bin/env bash
# Assemble an npm tarball with prebuilt libsimvec binaries embedded under
# native/<platform-key>/. Multiple platforms can be combined into one package.
#
# Usage: tools/ci/package_js.sh [platform-key ...]
set -euo pipefail
source "$(dirname "$0")/common.sh"

out_dir="$SIMVEC_REPO_ROOT/dist/packages/js"
artifacts="${SIMVEC_ARTIFACTS_DIR:-$SIMVEC_REPO_ROOT/dist/native}"
if [ "$#" -gt 0 ]; then
  platforms=("$@")
else
  mapfile -t platforms < <(list_artifact_platforms "$artifacts")
fi
[ "${#platforms[@]}" -gt 0 ] || { echo "no staged native artifacts" >&2; exit 1; }
command -v npm >/dev/null 2>&1 || { echo "npm not found" >&2; exit 1; }

staging=$(mktemp -d "${TMPDIR:-/tmp}/simvec-js.XXXXXX")
trap 'rm -rf "$staging"' EXIT
mkdir -p "$staging/src" "$staging/native" "$out_dir"
cp "$SIMVEC_REPO_ROOT/bindings/js/package.json" "$staging/"
cp "$SIMVEC_REPO_ROOT/bindings/js/README.md" "$staging/"
cp -R "$SIMVEC_REPO_ROOT/bindings/js/src/." "$staging/src/"

count=0
for key in "${platforms[@]}"; do
  dir="$artifacts/$key"
  [ -f "$dir/metadata.env" ] || continue
  load_metadata "$dir"
  [ -f "$dir/$METADATA_LIB_NAME" ] || {
    echo "missing $METADATA_LIB_NAME in $dir" >&2
    exit 1
  }
  mkdir -p "$staging/native/$key"
  cp "$dir/$METADATA_LIB_NAME" "$staging/native/$key/"
  count=$((count + 1))
done
[ "$count" -gt 0 ] || { echo "no valid platform artifacts found" >&2; exit 1; }

(cd "$staging" && npm pack --pack-destination "$out_dir" >/dev/null)
version=$(package_version)
echo "$out_dir/simvec-$version.tgz"
