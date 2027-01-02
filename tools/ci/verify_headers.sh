#!/usr/bin/env bash
# Verify vendored C headers inside packaged bindings match include/simvec.h.
set -euo pipefail
source "$(dirname "$0")/common.sh"

canonical="$SIMVEC_REPO_ROOT/include/simvec.h"
status=0
for copy in \
  "$SIMVEC_REPO_ROOT/bindings/go/include/simvec.h" \
  "$SIMVEC_REPO_ROOT/bindings/r/src/simvec.h"; do
  if ! cmp -s "$canonical" "$copy"; then
    echo "header drift: $copy differs from $canonical" >&2
    status=1
  fi
done
if [ "$status" -ne 0 ]; then
  echo "run: cp include/simvec.h bindings/go/include/simvec.h && cp include/simvec.h bindings/r/src/simvec.h" >&2
  exit 1
fi
echo "vendored headers match include/simvec.h"
