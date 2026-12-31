# Goose-Torch (AnTT-verified deep learning and nanoGPT primitives)

## Problem

Deep learning frameworks and Transformer trainers depend on dozens of numerically delicate building blocks: max-shifted softmax (which overflows to `Inf / Inf = NaN` if unshifted), RMSNorm/LayerNorm variance denominators (which divide by zero on constant activations), causal self-attention masks (where a single off-by-one bug leaks future tokens during autoregressive training), non-negative cross-entropy losses, and AdamW weight updates. Production libraries like PyTorch and custom CUDA kernels test these properties empirically rather than proving them.

This package formalizes the core differentiable deep learning and Transformer primitives in pure Goose (`torch_core.goose`, zero `extern` declarations) and verifies all nine contracts in zero-axiom AnTT (`antt-core --kernel proved`). Using `goose-antt compile-gpu`, idiomatic Goose GPU kernels (`gpu/mnist_kernels.goose`, `gpu/nanogpt_kernels.goose`) and the exact AnTT-verified primitives are lowered directly into GLSL 450 and compiled to Vulkan SPIR-V via Goose's `embed_shader("comp", ...)` to train both a real **MNIST handwritten digit classifier** (`97.71%` test accuracy in `325.5 ms` wall time on an RTX 5080) and **Karpathy's `nanoGPT`** (`418,688` parameters, `4,666.3 K tok/s`, loss `4.235 -> 1.653` on Tiny Shakespeare in `877.8 ms`, beating PyTorch 2.11 eager and `torch.compile` on both training and `B=1` inference with zero hand-written GLSL).

## Files

- [`torch_core.goose`](torch_core.goose) — Pure Goose differentiable activation, normalization, softmax, cross-entropy, causal mask, AdamW, and 16-lane AVX-512 ReLU kernels (zero `extern` declarations).
- [`main.goose`](main.goose) — CPU verification and sanity driver exercising all nine verified kernels.
- [`goose-antt.json`](goose-antt.json) — Manifest declaring all nine contracts.
- [`specs/Lib.antt`](specs/Lib.antt) & [`specs/antt-project.json`](specs/antt-project.json) — Domain range and 16-lane equivalence specifications reusing `GooseLogic.Proofs`.
- [`proofs/Lib.antt`](proofs/Lib.antt) — Zero-axiom IEEE 754 `binary32` AnTT proofs for all nine contracts.
- GPU trainers built on top of this package: [`gpu/mnist_train_gpu.goose`](../../gpu/mnist_train_gpu.goose), [`gpu/nanogpt_gpu.goose`](../../gpu/nanogpt_gpu.goose), and [`gpu/run_ml_gpu.sh`](../../gpu/run_ml_gpu.sh).

## Verified contracts

| Function | Precondition (`requires-antt`) | Proved property (`ensures-antt`, zero axioms) |
| --- | --- | --- |
| `gt_relu` | `x` in `[-64, 64]` | Result in `[0, 64]` and `val x <= val result`. |
| `gt_relu_bwd` | `x`, `dy` in `[-64, 64]` | Result in `[-64, 64]` and `val x <= 0 -> val result == 0`. |
| `gt_gelu_approx` | `x` in `[-64, 64]` | SFU-free smooth GELU in `[-64, 64]` and `val x == 0 -> val result == 0`. |
| `gt_softmax_shift` | `x`, `m` in `[-64, 64]` | Result in `[-128, 128]` and `val x <= val m -> val result <= 0`. |
| `gt_cross_entropy` | `lse_shifted` in `[0, 64]`, `target_shifted` in `[-64, 0]` | Non-negative finite loss in `[0, 128]`. |
| `gt_rmsnorm_denom` | `mean_sq` in `[0, 255]`, `eps` in `[1/4096, 1]` | Strictly positive denominator in `[1/4096, 256]`. |
| `gt_causal_mask` | `q_pos`, `k_pos` in `[0, 1024]` | Exact future masking: `q_pos < k_pos -> -1024`, `k_pos <= q_pos -> 0`. |
| `gt_adamw_step` | Bounded `w`, `m_hat`, `inv_denom`, `lr <= 1/64`, `wd` in `[0, 1]` | Finite bounded parameter update in `[-128, 128]`. |
| `gt_relu16` | All 16 lanes of `x` in `[-64, 64]` | All 16 lanes in `[0, 64]`, equal to `gt_relu`, and `>= x[l]`. |

## GPU training results (RTX 5080, `./gpu/run_ml_gpu.sh`)

- **MNIST (`784 -> 256 -> 10`, 10 epochs = 600,000 images, 100% idiomatic Goose kernels in `gpu/mnist_kernels.goose`):** `311.1 ms` GPU time (`325.5 ms` total wall time, `1.84 M imgs/s`), **97.71% test accuracy** (`test_loss = 0.0795`), all 10,000 test images evaluated in `0.86 ms`.
- **Karpathy `nanoGPT` (2-layer Pre-LN Transformer, `C=128`, 4 heads, `T=64`, `V=65`, 418,688 params, 1,000 steps = 4.10M tokens on Tiny Shakespeare, 100% idiomatic Goose GPU kernels in `gpu/nanogpt_kernels.goose` compiled via `goose-antt compile-gpu`):** `877.8 ms` GPU/wall time (**4,666.3 K tok/s**, `1.25x` faster than Karpathy PyTorch 2.11 eager `1,096 ms` and `1.06x` faster than `torch.compile` `934 ms`), training loss `4.235 -> 1.653`, and `18.88 ms` (`8,472 tok/s`, `2.20x` faster than `torch.compile` `41.52 ms`) for 160-token `B=1` Shakespeare generation from prompt `"ROMEO:\n"`.

## Commands

Run from the repository root:

```sh
./upstream/goose-antt/bin/goose-antt verify examples/goose_torch --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/goose_torch
./upstream/goose-antt/bin/goose-antt fuzz examples/goose_torch --max-mutants 16 --strict
./gpu/run_ml_gpu.sh
```
