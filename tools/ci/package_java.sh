#!/usr/bin/env bash
# Build a jar with self-contained JNI bridges embedded under
# io/simvec/native/<platform-key>/. Multiple platforms are combined into one jar.
#
# Usage: tools/ci/package_java.sh [platform-key ...]
set -euo pipefail
source "$(dirname "$0")/common.sh"

out_dir="$SIMVEC_REPO_ROOT/dist/packages/java"
artifacts="${SIMVEC_ARTIFACTS_DIR:-$SIMVEC_REPO_ROOT/dist/native}"
if [ "$#" -gt 0 ]; then
  platforms=("$@")
else
  mapfile -t platforms < <(list_artifact_platforms "$artifacts")
fi
[ "${#platforms[@]}" -gt 0 ] || { echo "no staged native artifacts" >&2; exit 1; }
mvn_bin=${MVN:-mvn}
command -v "$mvn_bin" >/dev/null 2>&1 || { echo "mvn not found" >&2; exit 1; }

staging=$(mktemp -d "${TMPDIR:-/tmp}/simvec-java.XXXXXX")
trap 'rm -rf "$staging"' EXIT
mkdir -p "$staging/src/main/resources/io/simvec/native" "$out_dir"
cp "$SIMVEC_REPO_ROOT/bindings/java/pom.xml" "$staging/"
cp "$SIMVEC_REPO_ROOT/bindings/java/README.md" "$staging/"
cp -R "$SIMVEC_REPO_ROOT/bindings/java/src/main/java" "$staging/src/main/"

count=0
for key in "${platforms[@]}"; do
  dir="$artifacts/$key"
  [ -f "$dir/metadata.env" ] || continue
  load_metadata "$dir"
  [ -f "$dir/$METADATA_JNI_LIB_NAME" ] || {
    echo "missing $METADATA_JNI_LIB_NAME in $dir (run tools/ci/build_jni.sh)" >&2
    exit 1
  }
  mkdir -p "$staging/src/main/resources/io/simvec/native/$key"
  cp "$dir/$METADATA_JNI_LIB_NAME" "$staging/src/main/resources/io/simvec/native/$key/"
  count=$((count + 1))
done
[ "$count" -gt 0 ] || { echo "no valid platform artifacts found" >&2; exit 1; }

(cd "$staging" && "$mvn_bin" -q -B -DskipTests package)
version=$(package_version)
jar_src="$staging/target/simvec-$version.jar"
[ -f "$jar_src" ] || { echo "Maven did not produce $jar_src" >&2; exit 1; }
cp "$jar_src" "$out_dir/simvec-$version.jar"
echo "$out_dir/simvec-$version.jar"
