#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
cd "$(dirname "$0")/.."
for target in thumbv7em-none-eabihf riscv32imac-unknown-none-elf; do
  graph=$(cargo tree --manifest-path portable/Cargo.toml --locked --target "$target" \
    --edges normal,no-proc-macro --prefix none --format '{p} {f}')
  if grep -E '(^|[ ,])(std|alloc)(,| |$)' <<<"$graph"; then
    echo "Unexpected target feature in $target core graph" >&2
    exit 1
  fi
  RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=--entry=_start" cargo build --locked \
    --manifest-path portable/Cargo.toml --release --target "$target"
  alloc_graph=$(cargo tree --locked --target "$target" --no-default-features --features alloc \
    --edges normal,no-proc-macro --prefix none --format '{p} {f}')
  if grep -E '(^|[ ,])std(,| |$)' <<<"$alloc_graph"; then
    echo "Unexpected std feature in $target alloc graph" >&2
    exit 1
  fi
  cargo check --locked --target "$target" --no-default-features --features alloc
done
