#!/bin/sh
# Build the JNI bridge against the workspace Rust library.
# Usage: sh scripts/build-native.sh [debug|release]   (run from anywhere)
#
# Environment:
#   SIMVEC_RUST_TARGET  optional Cargo target triple (target/<triple>/<profile>)
#   SIMVEC_JNI_OUT      optional output directory (default: Rust output dir)
#   SIMVEC_JNI_STATIC   1 => link libsimvec.a into a self-contained bridge
set -eu

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
profile=${1:-debug}

if [ -n "${SIMVEC_RUST_TARGET:-}" ]; then
  target_dir="$root/target/$SIMVEC_RUST_TARGET/$profile"
  workspace_target="$root/target/$SIMVEC_RUST_TARGET/$profile"
else
  target_dir="$root/target/$profile"
  workspace_target="$root/target/$profile"
fi

os=$(uname -s)
case $os in
  Darwin)
    platform=darwin
    libname=libsimvec_jni.dylib
    rustlib=libsimvec.dylib
    static_libs="-liconv -framework Security -framework CoreFoundation"
    rpath_flags="-Wl,-rpath,@loader_path -Wl,-rpath,$workspace_target"
    pic_flag=-fPIC
    ;;
  MINGW*|MSYS*|CYGWIN*)
    platform=win32
    libname=simvec_jni.dll
    rustlib=simvec.dll
    static_libs="-lws2_32 -luserenv -lbcrypt -lntdll -ladvapi32"
    rpath_flags=
    pic_flag=
    ;;
  *)
    platform=linux
    libname=libsimvec_jni.so
    rustlib=libsimvec.so
    static_libs="-lpthread -ldl -lm"
    rpath_flags="-Wl,-rpath,\$ORIGIN -Wl,-rpath,$workspace_target"
    pic_flag=-fPIC
    ;;
esac

static_mode=${SIMVEC_JNI_STATIC:-0}
if [ "$static_mode" = 1 ]; then
  if [ ! -f "$target_dir/libsimvec.a" ]; then
    echo "libsimvec.a not found in $target_dir; run cargo build --features c_api first." >&2
    exit 1
  fi
elif [ ! -f "$target_dir/$rustlib" ]; then
  echo "$rustlib not found in $target_dir; run cargo build --features c_api first." >&2
  exit 1
fi

if [ -n "${JAVA_HOME:-}" ]; then
  java_home=$JAVA_HOME
elif [ "$(uname -s)" = Darwin ] && [ -x /usr/libexec/java_home ]; then
  java_home=$(/usr/libexec/java_home)
else
  javac_bin=$(command -v javac) || {
    echo "javac not found; set JAVA_HOME to a JDK." >&2
    exit 1
  }
  javac_real=$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$javac_bin" 2>/dev/null || echo "$javac_bin")
  java_home=$(cd "$(dirname "$javac_real")/.." && pwd)
fi
if command -v cygpath >/dev/null 2>&1; then
  java_home=$(cygpath -u "$java_home")
fi

out_dir=${SIMVEC_JNI_OUT:-$target_dir}
mkdir -p "$out_dir"
out="$out_dir/$libname"
cc=${CC:-cc}
if ! command -v "$cc" >/dev/null 2>&1; then
  for candidate in x86_64-w64-mingw32-gcc gcc clang; do
    if command -v "$candidate" >/dev/null 2>&1; then
      cc=$candidate
      break
    fi
  done
fi
if ! command -v "$cc" >/dev/null 2>&1; then
  echo "C compiler not found (set CC)." >&2
  exit 1
fi

# shellcheck disable=SC2086
if [ "$static_mode" = 1 ]; then
  $cc -shared $pic_flag -O2 \
    -I"$java_home/include" -I"$java_home/include/$platform" \
    -I"$root/include" \
    "$root/bindings/java/src/main/c/simvec_jni.c" \
    "$target_dir/libsimvec.a" $static_libs \
    -o "$out"
else
  # shellcheck disable=SC2086
  $cc -shared $pic_flag -O2 \
    -I"$java_home/include" -I"$java_home/include/$platform" \
    -I"$root/include" \
    "$root/bindings/java/src/main/c/simvec_jni.c" \
    -L"$target_dir" -lsimvec $rpath_flags \
    -o "$out"
fi

if [ "$static_mode" = 1 ]; then
  echo "wrote $out (static libsimvec.a embedded)"
else
  echo "wrote $out (linked against $target_dir/$rustlib)"
fi
