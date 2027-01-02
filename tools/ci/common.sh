#!/usr/bin/env bash
# Shared helpers for the cross-platform native packaging scripts.
# Source this file from bash scripts under tools/ci.
# shellcheck shell=bash

set -euo pipefail

SIMVEC_CI_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SIMVEC_REPO_ROOT=$(cd "$SIMVEC_CI_DIR/../.." && pwd)
export SIMVEC_CI_DIR SIMVEC_REPO_ROOT

host_platform_key() {
  local os arch
  os=$(uname -s)
  arch=$(uname -m)
  case "$os" in
    Linux)
      case "$arch" in
        x86_64|amd64) echo "linux-x86_64" ;;
        aarch64|arm64) echo "linux-aarch64" ;;
        *) echo "linux-$arch" ;;
      esac
      ;;
    Darwin)
      case "$arch" in
        arm64|aarch64) echo "macos-arm64" ;;
        *) echo "macos-x86_64" ;;
      esac
      ;;
    MINGW*|MSYS*|CYGWIN*) echo "windows-x86_64" ;;
    *) echo "$os-$arch" ;;
  esac
}

platform_to_rust_target() {
  case "$1" in
    linux-x86_64) echo "x86_64-unknown-linux-gnu" ;;
    linux-aarch64) echo "aarch64-unknown-linux-gnu" ;;
    macos-x86_64) echo "x86_64-apple-darwin" ;;
    macos-arm64) echo "aarch64-apple-darwin" ;;
    windows-x86_64) echo "x86_64-pc-windows-gnu" ;;
    *)
      echo "unsupported platform: $1" >&2
      return 1
      ;;
  esac
}

native_lib_name() {
  case "$1" in
    macos-*) echo "libsimvec.dylib" ;;
    windows-*) echo "simvec.dll" ;;
    *) echo "libsimvec.so" ;;
  esac
}

static_lib_name() {
  # All supported desktop targets use the GNU archive name; the Windows
  # artifact is built with the x86_64-pc-windows-gnu target so Go/Rtools
  # MinGW linkers can consume it directly.
  echo "libsimvec.a"
}

jni_lib_name() {
  case "$1" in
    macos-*) echo "libsimvec_jni.dylib" ;;
    windows-*) echo "simvec_jni.dll" ;;
    *) echo "libsimvec_jni.so" ;;
  esac
}

wheel_tag_for_platform() {
  local platform=$1
  if [ -n "${SIMVEC_WHEEL_TAG:-}" ]; then
    echo "$SIMVEC_WHEEL_TAG"
    return 0
  fi
  case "$platform" in
    linux-*)
      local arch=${platform#linux-}
      if command -v ldd >/dev/null 2>&1 && ldd --version 2>&1 | grep -qi musl; then
        echo "linux_$arch"
        return 0
      fi
      local glibc major minor
      glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}' || true)
      case "$glibc" in
        [0-9]*.[0-9]*)
          major=${glibc%%.*}
          minor=${glibc#*.}
          minor=${minor%%.*}
          echo "manylinux_${major}_${minor}_${arch}"
          ;;
        *) echo "linux_$arch" ;;
      esac
      ;;
    macos-x86_64) echo "macosx_10_12_x86_64" ;;
    macos-arm64) echo "macosx_11_0_arm64" ;;
    windows-x86_64) echo "win_amd64" ;;
    *)
      echo "unsupported platform for wheel tag: $platform" >&2
      return 1
      ;;
  esac
}

artifact_dir_for_platform() {
  echo "$SIMVEC_REPO_ROOT/dist/native/$1"
}

write_platform_metadata() {
  local platform=$1
  local out_dir=${2:-$(artifact_dir_for_platform "$platform")}
  local rust_target=${SIMVEC_RUST_TARGET:-$(platform_to_rust_target "$platform")}
  local wheel_tag
  wheel_tag=$(wheel_tag_for_platform "$platform")
  mkdir -p "$out_dir"
  cat > "$out_dir/metadata.env" <<META
platform=$platform
rust_target=$rust_target
lib_name=$(native_lib_name "$platform")
static_lib_name=$(static_lib_name)
jni_lib_name=$(jni_lib_name "$platform")
wheel_tag=$wheel_tag
META
}

list_artifact_platforms() {
  local root=${1:-$SIMVEC_REPO_ROOT/dist/native}
  local dir
  for dir in "$root"/*; do
    [ -d "$dir" ] || continue
    [ -f "$dir/metadata.env" ] || continue
    basename "$dir"
  done | sort
}

read_metadata_value() {
  local file=$1
  local key=$2
  awk -F= -v key="$key" '$1 == key { sub(/^[^=]*=/, ""); print; exit }' "$file"
}

load_metadata() {
  local platform_dir=$1
  METADATA_PLATFORM=$(read_metadata_value "$platform_dir/metadata.env" platform)
  METADATA_RUST_TARGET=$(read_metadata_value "$platform_dir/metadata.env" rust_target)
  METADATA_LIB_NAME=$(read_metadata_value "$platform_dir/metadata.env" lib_name)
  METADATA_STATIC_LIB_NAME=$(read_metadata_value "$platform_dir/metadata.env" static_lib_name)
  METADATA_JNI_LIB_NAME=$(read_metadata_value "$platform_dir/metadata.env" jni_lib_name)
  METADATA_WHEEL_TAG=$(read_metadata_value "$platform_dir/metadata.env" wheel_tag)
}

package_version() {
  local pyproject="$SIMVEC_REPO_ROOT/bindings/python/pyproject.toml"
  python3 - "$pyproject" <<'PY'
import re, sys
text = open(sys.argv[1], encoding="utf-8").read()
m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', text)
if not m:
    raise SystemExit("version not found in pyproject.toml")
print(m.group(1))
PY
}
