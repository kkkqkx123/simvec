#!/usr/bin/env bash
# Build a platform-universal R source package with prebuilt static libsimvec.a
# archives embedded under inst/libs/<platform-key>/. configure selects the
# archive matching the target platform and links it into the R bridge.
#
# Usage: tools/ci/package_r.sh [platform-key ...]
set -euo pipefail
source "$(dirname "$0")/common.sh"

out_dir="$SIMVEC_REPO_ROOT/dist/packages/r"
artifacts="${SIMVEC_ARTIFACTS_DIR:-$SIMVEC_REPO_ROOT/dist/native}"
if [ "$#" -gt 0 ]; then
  platforms=("$@")
else
  mapfile -t platforms < <(list_artifact_platforms "$artifacts")
fi
[ "${#platforms[@]}" -gt 0 ] || { echo "no staged native artifacts" >&2; exit 1; }
command -v R >/dev/null 2>&1 || { echo "R not found" >&2; exit 1; }

"$SIMVEC_REPO_ROOT/tools/ci/verify_headers.sh" >/dev/null

tmp_root=$(mktemp -d "${TMPDIR:-/tmp}/simvec-r.XXXXXX")
trap 'rm -rf "$tmp_root"' EXIT
staging="$tmp_root/simvec"
mkdir -p "$staging" "$out_dir"
cp -R "$SIMVEC_REPO_ROOT/bindings/r/." "$staging/"
rm -f "$staging/src/Makevars" "$staging/src/"*.o "$staging/src/"*.so "$staging/src/"*.dll

count=0
for key in "${platforms[@]}"; do
  dir="$artifacts/$key"
  [ -f "$dir/metadata.env" ] || continue
  load_metadata "$dir"
  [ -f "$dir/$METADATA_STATIC_LIB_NAME" ] || {
    echo "missing $METADATA_STATIC_LIB_NAME in $dir" >&2
    exit 1
  }
  mkdir -p "$staging/inst/libs/$key"
  cp "$dir/$METADATA_STATIC_LIB_NAME" "$staging/inst/libs/$key/"
  count=$((count + 1))
done
[ "$count" -gt 0 ] || { echo "no valid platform artifacts found" >&2; exit 1; }

(cd "$tmp_root" && R CMD build --no-build-vignettes --no-manual simvec >/dev/null)
version=$(package_version)
tarball="$tmp_root/simvec_$version.tar.gz"
[ -f "$tarball" ] || { echo "R CMD build did not produce $tarball" >&2; exit 1; }
cp "$tarball" "$out_dir/simvec_$version.tar.gz"
echo "$out_dir/simvec_$version.tar.gz"
