#!/usr/bin/env bash
# Automated benchmark bootstrap for fresh Linux/macOS machines.
#
# Checks for a C compiler (clang preferred, gcc fallback), builds upstream
# `aardappel/goose` into `bin/goose` if missing, and builds `bin/goose-bench`.
#
# Usage:
#   ./bench/setup.sh
#   ./bin/goose-bench run --runs 3 --record --label my-machine

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p "$ROOT/bin"

# 1. Detect C compiler (clang preferred for AVX-512 codegen; gcc fallback)
if command -v clang >/dev/null 2>&1; then
    CC_BIN="clang"
elif command -v gcc >/dev/null 2>&1; then
    CC_BIN="gcc"
else
    echo "ERROR: neither clang nor gcc found on PATH." >&2
    echo "Install a C/C++ toolchain first (e.g. apt install clang cmake git  OR  pacman -S clang cmake git)." >&2
    exit 1
fi
echo "Using C compiler: $CC_BIN ($($CC_BIN --version | head -n 1))"

# 2. Ensure `goose` compiler is available at `bin/goose`
if [ -x "$ROOT/bin/goose" ]; then
    echo "Found Goose compiler: $ROOT/bin/goose"
elif [ -n "${GOOSE_BIN:-}" ] && [ -x "$GOOSE_BIN" ]; then
    ln -sf "$GOOSE_BIN" "$ROOT/bin/goose"
    echo "Linked Goose compiler from GOOSE_BIN: $GOOSE_BIN"
elif command -v goose >/dev/null 2>&1; then
    ln -sf "$(command -v goose)" "$ROOT/bin/goose"
    echo "Linked Goose compiler from PATH: $(command -v goose)"
else
    echo "Goose compiler not found; cloning and building upstream aardappel/goose..."
    for req in git cmake; do
        if ! command -v "$req" >/dev/null 2>&1; then
            echo "ERROR: '$req' is required to build Goose from source." >&2
            exit 1
        fi
    done
    BUILD_TMP="${TMPDIR:-/tmp}/goose-build-$$"
    trap 'rm -rf "$BUILD_TMP"' EXIT
    git clone --depth 1 https://github.com/aardappel/goose.git "$BUILD_TMP"
    cmake -S "$BUILD_TMP" -B "$BUILD_TMP/build" -DCMAKE_BUILD_TYPE=Release
    JOBS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
    cmake --build "$BUILD_TMP/build" -j "$JOBS"
    cp "$BUILD_TMP/build/goose" "$ROOT/bin/goose"
    chmod +x "$ROOT/bin/goose"
    echo "Installed upstream Goose compiler to $ROOT/bin/goose"
fi

# 3. Build the native Goose verifier (`upstream/goose-antt/bin/goose-antt.bin`) and benchmark runner (`bin/goose-bench`)
echo "Building upstream/goose-antt/bin/goose-antt.bin..."
GOOSE_CC="$CC_BIN" "$ROOT/bin/goose" build --simd native "$ROOT/upstream/goose-antt/src/main.goose" -o "$ROOT/upstream/goose-antt/bin/goose-antt.bin"

echo "Building bin/goose-bench..."
GOOSE_CC="$CC_BIN" "$ROOT/bin/goose" build --simd native "$ROOT/bench/main.goose" -o "$ROOT/bin/goose-bench"
echo "Done! Verify packages with './upstream/goose-antt/bin/goose-antt verify examples/<pkg> --no-cache --core' or run benchmarks with:"
echo "  ./bin/goose-bench run --runs 3 --record --label $(hostname -s 2>/dev/null || echo local)"
