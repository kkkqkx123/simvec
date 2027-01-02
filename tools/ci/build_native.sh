#!/usr/bin/env bash
# Build release (or debug) cdylib + staticlib with the C API and stage them
# under dist/native/<platform-key>/ together with metadata.env.
#
# Usage: tools/ci/build_native.sh [platform-key]
# Environment:
#   SIMVEC_PROFILE=release|debug   (default release)
#   SIMVEC_RUST_TARGET=<triple>    override target triple
#   SIMVEC_STRIP=0|1               strip debug symbols (default 1)
#   SIMVEC_WHEEL_TAG=<tag>         override derived wheel platform tag
set -euo pipefail
source "$(dirname "$0")/common.sh"

platform=${1:-$(host_platform_key)}
rust_target=${SIMVEC_RUST_TARGET:-$(platform_to_rust_target "$platform")}
profile=${SIMVEC_PROFILE:-release}
out_dir=$(artifact_dir_for_platform "$platform")
lib_name=$(native_lib_name "$platform")
static_name=$(static_lib_name)

case "$profile" in
  debug) profile_flag=() ;;
  release) profile_flag=(--release) ;;
  *) echo "unsupported SIMVEC_PROFILE: $profile" >&2; exit 1 ;;
esac

cd "$SIMVEC_REPO_ROOT"
host_target=$(rustc -vV | awk '/^host: / {print $2}')
if [ "$rust_target" = "$host_target" ]; then
  cargo_target_args=()
  rust_out="$SIMVEC_REPO_ROOT/target/$profile"
else
  cargo_target_args=(--target "$rust_target")
  rust_out="$SIMVEC_REPO_ROOT/target/$rust_target/$profile"
fi

# shellcheck disable=SC2086
export RUSTFLAGS=${RUSTFLAGS:-}
cargo build "${profile_flag[@]}" --features c_api "${cargo_target_args[@]}"

[ -f "$rust_out/$lib_name" ] || {
  echo "expected $rust_out/$lib_name after cargo build" >&2
  exit 1
}
[ -f "$rust_out/$static_name" ] || {
  echo "expected $rust_out/$static_name after cargo build (staticlib crate type required)" >&2
  exit 1
}

rm -rf "$out_dir"
mkdir -p "$out_dir"
cp "$rust_out/$lib_name" "$out_dir/$lib_name"
cp "$rust_out/$static_name" "$out_dir/$static_name"

if [ "${SIMVEC_STRIP:-1}" != 0 ]; then
  if command -v strip >/dev/null 2>&1; then
    case "$platform" in
      macos-*) strip -x "$out_dir/$lib_name" 2>/dev/null || true ;;
      *) strip --strip-unneeded "$out_dir/$lib_name" 2>/dev/null || true ;;
    esac
    strip --strip-debug "$out_dir/$static_name" 2>/dev/null || true
  fi
fi

SIMVEC_RUST_TARGET="$rust_target" write_platform_metadata "$platform" "$out_dir"
echo "staged $platform native artifacts in $out_dir:"
ls -lh "$out_dir"
