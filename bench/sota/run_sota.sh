#!/usr/bin/env bash
# Reproducible upstream SOTA benchmark runner (Tier 2).
# Clones official upstream SOTA libraries into /tmp/goose-antt/sota-src, builds
# them natively with -O3 -march=native, and compares them head-to-head against
# our verified pure-Goose engines on identical inputs and checksums.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SOTA_DIR="${SOTA_DIR:-/tmp/goose-antt/sota-src}"
BIN_DIR="${BIN_DIR:-/tmp/goose-antt/sota-bin}"
mkdir -p "$SOTA_DIR" "$BIN_DIR"

echo "=== 1. Building upstream SOTA libraries in $SOTA_DIR ==="

# 1. Edlib (Myers bit-parallel edit distance)
if [ ! -d "$SOTA_DIR/edlib" ]; then
    git clone --depth 1 https://github.com/Martinsos/edlib.git "$SOTA_DIR/edlib" < /dev/null
fi
clang++ -std=c++17 -O3 -march=native -pthread \
    -I"$SOTA_DIR/edlib/edlib/include" \
    "$ROOT/bench/sota/edlib_bench.cpp" \
    "$SOTA_DIR/edlib/edlib/src/edlib.cpp" \
    -o "$BIN_DIR/sota_edlib"

# 2. WFA2-lib (Official Wavefront Alignment C library)
if [ ! -d "$SOTA_DIR/WFA2-lib" ]; then
    git clone --depth 1 https://github.com/smarco/WFA2-lib.git "$SOTA_DIR/WFA2-lib" < /dev/null
fi
if [ ! -f "$SOTA_DIR/WFA2-lib/lib/libwfa.a" ]; then
    make -C "$SOTA_DIR/WFA2-lib" clean < /dev/null
    make -C "$SOTA_DIR/WFA2-lib" setup < /dev/null
    make -C "$SOTA_DIR/WFA2-lib" lib_wfa CC=clang CC_FLAGS="-Wall -fPIE -O3 -march=native" -j4 < /dev/null
fi
clang -std=c11 -O3 -march=native -pthread \
    -I"$SOTA_DIR/WFA2-lib" \
    "$ROOT/bench/sota/wfa2_bench.c" \
    "$SOTA_DIR/WFA2-lib/lib/libwfa.a" -lm \
    -o "$BIN_DIR/sota_wfa2lib"

# 3. Parasail (AVX-512 striped Smith-Waterman)
if [ ! -d "$SOTA_DIR/parasail" ]; then
    git clone --depth 1 https://github.com/jeffdaily/parasail.git "$SOTA_DIR/parasail" < /dev/null
fi
if [ ! -f "$SOTA_DIR/parasail/build/libparasail.a" ]; then
    cmake -S "$SOTA_DIR/parasail" -B "$SOTA_DIR/parasail/build" \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DCMAKE_C_COMPILER=clang < /dev/null
    cmake --build "$SOTA_DIR/parasail/build" --target parasail -j4 < /dev/null
fi
clang -std=c11 -O3 -march=native -pthread \
    -I"$SOTA_DIR/parasail" -I"$SOTA_DIR/parasail/build" \
    "$ROOT/bench/sota/parasail_bench.c" \
    "$SOTA_DIR/parasail/build/libparasail.a" -lm \
    -o "$BIN_DIR/sota_parasail"

# 4. Libxc 7.3 (Official DFT exchange-correlation library: XC_GGA_X_PBE + XC_GGA_C_PBE)
if [ ! -d "$SOTA_DIR/libxc" ]; then
    git clone --depth 1 https://gitlab.com/libxc/libxc.git "$SOTA_DIR/libxc" < /dev/null
fi
if [ ! -f "$SOTA_DIR/libxc/build/libxc.a" ]; then
    cmake -S "$SOTA_DIR/libxc" -B "$SOTA_DIR/libxc/build" \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
        -DCMAKE_C_COMPILER=clang -DCMAKE_C_FLAGS="-O3 -march=native" \
        -DXC_ENABLE_FORTRAN=OFF -DXC_MAXORDER=1 -DBUILD_TESTING=OFF < /dev/null
    cmake --build "$SOTA_DIR/libxc/build" -j4 < /dev/null
fi
clang -std=c11 -O3 -march=native -pthread \
    -I"$SOTA_DIR/libxc/src/core" -I"$SOTA_DIR/libxc/src/generated" \
    -I"$SOTA_DIR/libxc/build/src/core" \
    "$ROOT/bench/sota/libxc_bench.c" \
    "$SOTA_DIR/libxc/build/libxc.a" -lm \
    -o "$BIN_DIR/sota_libxc"

echo "=== 2. Building verified pure-Goose engines ==="
GOOSE_CC=clang "$ROOT/bin/goose" build --simd native "$ROOT/examples/dna_align/main.goose" -o "$BIN_DIR/goose_dna_align" < /dev/null
GOOSE_CC=clang "$ROOT/bin/goose" build --simd native "$ROOT/examples/wfa_align/main.goose" -o "$BIN_DIR/goose_wfa_align" < /dev/null
GOOSE_CC=clang "$ROOT/bin/goose" build --simd native "$ROOT/examples/quantum_chem/main.goose" -o "$BIN_DIR/goose_qchem" < /dev/null

echo "=== 3. Running head-to-head benchmarks (1T and 16T) ==="
for t in 1 16; do
    echo "--- Threads: $t ---"
    GOOSE_THREADS=$t "$BIN_DIR/goose_dna_align" --bench
    GOOSE_THREADS=$t "$BIN_DIR/sota_edlib"
    GOOSE_THREADS=$t "$BIN_DIR/sota_parasail"
    GOOSE_THREADS=$t "$BIN_DIR/goose_wfa_align" --bench
    GOOSE_THREADS=$t "$BIN_DIR/sota_wfa2lib"
    GOOSE_THREADS=$t "$BIN_DIR/goose_qchem" --bench
    GOOSE_THREADS=$t "$BIN_DIR/sota_libxc"
done
