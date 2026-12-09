#!/bin/sh
set -eu

# The shell is a workspace member (see the root Cargo.toml), so one lockfile
# and one `target/` serve both packages. The binary is `target/release/simvec`.
cd "$(dirname "$0")/.."
exec cargo build --release -p simvec-cli "$@"
