#!/usr/bin/env bash
# Create a distributable Go module bundle with prebuilt static libsimvec.a
# archives embedded under native/<platform-key>/.
#
# Usage: tools/ci/package_go.sh [platform-key ...]
set -euo pipefail
source "$(dirname "$0")/common.sh"

out_dir="$SIMVEC_REPO_ROOT/dist/packages/go"
artifacts="${SIMVEC_ARTIFACTS_DIR:-$SIMVEC_REPO_ROOT/dist/native}"
if [ "$#" -gt 0 ]; then
  platforms=("$@")
else
  mapfile -t platforms < <(list_artifact_platforms "$artifacts")
fi
[ "${#platforms[@]}" -gt 0 ] || { echo "no staged native artifacts" >&2; exit 1; }

"$SIMVEC_REPO_ROOT/tools/ci/verify_headers.sh" >/dev/null

tmp_root=$(mktemp -d "${TMPDIR:-/tmp}/simvec-go.XXXXXX")
trap 'rm -rf "$tmp_root"' EXIT
staging="$tmp_root/simvec-go"
mkdir -p "$staging" "$out_dir"
cp -R "$SIMVEC_REPO_ROOT/bindings/go/." "$staging/"
rm -rf "$staging/native"

host_key=$(host_platform_key)
count=0
host_staged=0
for key in "${platforms[@]}"; do
  dir="$artifacts/$key"
  [ -f "$dir/metadata.env" ] || continue
  load_metadata "$dir"
  [ -f "$dir/$METADATA_STATIC_LIB_NAME" ] || {
    echo "missing $METADATA_STATIC_LIB_NAME in $dir" >&2
    exit 1
  }
  mkdir -p "$staging/native/$key"
  cp "$dir/$METADATA_STATIC_LIB_NAME" "$staging/native/$key/"
  count=$((count + 1))
  [ "$key" = "$host_key" ] && host_staged=1
done
[ "$count" -gt 0 ] || { echo "no valid platform artifacts found" >&2; exit 1; }

if [ "${SIMVEC_GO_TEST:-1}" != 0 ] && [ "$host_staged" -eq 1 ] && command -v go >/dev/null 2>&1; then
  (cd "$staging" && CGO_ENABLED=1 go test ./...)
fi

version=$(package_version)
bundle="$out_dir/simvec-go-$version.tar.gz"
tar -czf "$bundle" -C "$tmp_root" simvec-go
echo "$bundle"
