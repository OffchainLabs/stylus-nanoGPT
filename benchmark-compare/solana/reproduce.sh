#!/usr/bin/env bash
# Reproduce the Solana CU numbers. Builds the SBF program FIRST (fails fast on any build error),
# THEN measures — so you can never accidentally measure a stale, prebuilt .so. The harness also
# asserts the .so is newer than the program source and panics otherwise. See ../../AGENTS.md.
set -euo pipefail
cd "$(dirname "$0")" # benchmark-compare/solana
export PATH="$HOME/.local/share/solana/install/active_release/bin:$PATH"
echo "==> cargo build-sbf (program)"
cargo build-sbf
echo "==> cargo run --release (measure)"
cd measure
cargo run --release
