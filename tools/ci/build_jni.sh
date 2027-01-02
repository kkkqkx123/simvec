#!/usr/bin/env bash
# Build the self-contained JNI bridge for one platform and place it under
# dist/native/<platform-key>/ alongside the C API artifacts.
#
# Usage: tools/ci/build_jni.sh [platform-key]
# Requires: a JDK (JAVA_HOME or javac on PATH), C compiler, and a prior
# `tools/ci/build_native.sh` run for the same platform/profile.
set -euo pipefail
source "$(dirname "$0")/common.sh"

platform=${1:-$(host_platform_key)}
profile=${SIMVEC_PROFILE:-release}
rust_target=${SIMVEC_RUST_TARGET:-$(platform_to_rust_target "$platform")}
out_dir=$(artifact_dir_for_platform "$platform")
mkdir -p "$out_dir"

host_target=$(rustc -vV | awk '/^host: / {print $2}')
if [ "$rust_target" = "$host_target" ]; then
  unset SIMVEC_RUST_TARGET
else
  export SIMVEC_RUST_TARGET="$rust_target"
fi
export SIMVEC_JNI_OUT="$out_dir"
export SIMVEC_JNI_STATIC="${SIMVEC_JNI_STATIC:-1}"

sh "$SIMVEC_REPO_ROOT/bindings/java/scripts/build-native.sh" "$profile"

jni_name=$(jni_lib_name "$platform")
[ -f "$out_dir/$jni_name" ] || {
  echo "JNI build did not produce $out_dir/$jni_name" >&2
  exit 1
}
echo "staged JNI bridge: $out_dir/$jni_name"
