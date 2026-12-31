#!/usr/bin/env bash
# Reproducible AnTT-verified Goose-Torch GPU training runner (MNIST, Karpathy nanoGPT, Mini-DeepSeek-V3, Mini-DeepSeek-V4.1-Flash).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GOOSE="${GOOSE_BIN:-$([ -x "$ROOT/bin/goose" ] && echo "$ROOT/bin/goose" || echo goose)}"
DATA_DIR="${GOOSE_DATA_DIR:-/tmp/goose-antt}"
BIN="$DATA_DIR/goose-ml-bin"
mkdir -p "$BIN" "$DATA_DIR/mnist" "$DATA_DIR/shakespeare"
trap 'rm -rf "$BIN"' EXIT

echo "=== 1. Ensuring official MNIST & Tiny Shakespeare datasets in $DATA_DIR ==="
for f in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
    if [ ! -f "$DATA_DIR/mnist/${f%.gz}" ]; then
        curl -fsSL "https://storage.googleapis.com/cvdf-datasets/mnist/$f" | gunzip > "$DATA_DIR/mnist/${f%.gz}"
    fi
done
if [ ! -f "$DATA_DIR/shakespeare/input.txt" ]; then
    curl -fsSL "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt" -o "$DATA_DIR/shakespeare/input.txt"
fi

echo "=== 2. Compiling idiomatic Goose GPU kernels + AnTT-verified cores to SPIR-V ==="
(cd "$ROOT" && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/mnist_kernels.goose gpu/mnist_shaders.goose examples/goose_torch && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/nanogpt_kernels.goose gpu/nanogpt_shaders.goose examples/goose_torch && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/deepseek_kernels.goose gpu/deepseek_shaders.goose examples/goose_torch && \
    ./upstream/goose-antt/bin/goose-antt compile-gpu gpu/deepseek_v4_kernels.goose gpu/deepseek_v4_shaders.goose examples/deepseek_v4_core)

echo "=== 3. Building & training MNIST (60K train, 10K test) on GPU ==="
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/mnist_train_gpu.goose" -o "$BIN/mnist_gpu"
"$BIN/mnist_gpu"

echo "=== 4. Building & training Karpathy nanoGPT (Tiny Shakespeare) on GPU ==="
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/nanogpt_gpu.goose" -o "$BIN/nanogpt_gpu"
"$BIN/nanogpt_gpu"

echo "=== 5. Building & training Mini-DeepSeek-V3 (MLA + Top-2 MoE + INT4 Decode) on GPU ==="
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/deepseek_gpu.goose" -o "$BIN/deepseek_gpu"
"$BIN/deepseek_gpu"

echo "=== 6. Building & training Mini-DeepSeek-V4.1-Flash (Enc-Dec CSA2 + mHC + Engram + 4-bit KV + DSpark) on GPU ==="
GOOSE_CC=clang "$GOOSE" build "$ROOT/gpu/deepseek_v4_gpu.goose" -o "$BIN/deepseek_v4_gpu"
"$BIN/deepseek_v4_gpu"
