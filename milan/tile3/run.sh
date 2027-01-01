#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
"${CC:-gcc}" -std=gnu11 -O3 -march=x86-64-v3 -mtune=znver3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror "$here/tilebench.c" "$here/kernel.S" -lm -o "$build/tilebench"
if test "$2" -le 2; then
  objdump -d -w "$build/tilebench" > "$build/listing"
  python3 -B "$here/trace.py" "$build/listing" >&2
fi
"$build/tilebench" "$@"
