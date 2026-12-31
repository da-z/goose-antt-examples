# AlphaFold2/3 Evoformer Triangle Multiplicative Update & Invariant Point Attention

## Problem

Structure prediction models such as **AlphaFold2 and AlphaFold3** (Jumper et al., *Nature* 2021; Abramson et al., *Nature* 2024; 2024 Nobel Prize in Chemistry) rely on the Evoformer's **Triangle Multiplicative Update** (`O(N^3 * C)` over the `N × N × C` residue-pair representation) to enforce 3D geometric triangle inequalities between protein residues, followed by **Invariant Point Attention (IPA)** in the Structure Module. In OpenFold, AlphaFold2, and Boltz-1, the triangle update is the single largest compute bottleneck, consuming more than half of training and inference runtime while executing multiple unfused gating, batched GEMM, normalization, and residual passes.

This package formalizes all eight core Evoformer and IPA primitives in pure Goose (`evo_core.goose`, zero `extern` declarations) — including an SFU-free rational sigmoid gate, pole-free LayerNorm variance denominator, non-negative 3D IPA squared distance, and gated residual update — and proves both their exact IEEE 754 `binary32` contracts **and** mechanical non-vacuity of every precondition (`"check-non-vacuity": true`) in zero-axiom AnTT (`antt-core --kernel proved`). On an **NVIDIA GeForce RTX 5080**, the 100% idiomatic Goose GPU engine ([`gpu/protein_evo_kernels.goose`](../../gpu/protein_evo_kernels.goose), zero hand-written GLSL) fuses the 32×64 `Vec4` batched triangle contraction directly with output gating and residual addition in registers, reaching **`4.77 T tri-mac/s` (`0.45 ms` for `N = 256, C = 128 = 2.15B` MACs)** — **`2.25×` faster than warm NVIDIA cuBLAS `cublasSgemmStridedBatched`** (`1.01 ms`, `2.12 T tri-mac/s`).

## Files

- [`evo_core.goose`](evo_core.goose) — Pure Goose SFU-free rational sigmoid, gated projection, triangle multiplicative term, pole-free LayerNorm denominator, 3D IPA squared distance & logit, gated residual update, and 16-lane AVX-512 rational sigmoid (zero `extern` declarations).
- [`main.goose`](main.goose) — CPU AVX-512 (`checkfree fn` `simd for` + `par for`) Evoformer Triangle Multiplicative Update + IPA driver (`N = 256, C = 64 = 1.07B` MACs).
- [`goose-antt.json`](goose-antt.json) — Manifest declaring all eight contracts with `"check-non-vacuity": true`.
- [`specs/Lib.antt`](specs/Lib.antt) & [`specs/antt-project.json`](specs/antt-project.json) — Domain range and 16-lane equivalence specifications reusing `GooseLogic.Proofs`.
- [`proofs/Lib.antt`](proofs/Lib.antt) — Zero-axiom IEEE 754 `binary32` AnTT proofs for all eight contracts and all eight mechanical non-vacuity witnesses (`_inhabited`).
- GPU engine: [`gpu/protein_evo_kernels.goose`](../../gpu/protein_evo_kernels.goose), [`gpu/protein_evo_gpu.goose`](../../gpu/protein_evo_gpu.goose), and [`gpu/protein_evo_cuda.cu`](../../gpu/protein_evo_cuda.cu).

## Verified contracts (all with mechanical non-vacuity witnesses)

| Function | Precondition (`requires-antt`) | Proved property (`ensures-antt`, zero axioms) |
| --- | --- | --- |
| `evo_sigmoid_pade` | `x` in `[-16, 16]` | SFU-free rational sigmoid in `[0, 1]` with exact `0.5` at `x == 0`. |
| `evo_gate_proj` | `x`, `g_logit` in `[-16, 16]` | Bounded in `[-16, 16]` and exact zero when `x == 0`. |
| `evo_tri_term` | `a`, `b` in `[-16, 16]` | Bounded in `[-256, 256]` and exact zero when `a == 0`. |
| `evo_ln_denom` | `var_sq` in `[0, 255]`, `eps` in `[1/4096, 1]` | Strictly positive pole-free denominator in `[1/4096, 256]`. |
| `evo_dist_sq` | `dx`, `dy`, `dz` in `[-16, 16]` | Non-negative 3D squared distance in `[0, 768]` with exact zero at origin. |
| `evo_ipa_logit` | `attn_dot` in `[-16, 16]`, `dist_sq` in `[0, 64]`, `gamma` in `[0, 4]` | Bounded in `[-272, 16]` and exact `attn_dot` when `dist_sq == 0`. |
| `evo_res_update` | `z`, `delta` in `[-16, 16]`, `gate` in `[0, 1]` | Bounded in `[-32, 32]` and exact `z` preservation when `gate == 0`. |
| `evo_sigmoid_pade16` | All 16 lanes of `x` in `[-16, 16]` | All 16 lanes in `[0, 1]` and lane-for-lane equal to `evo_sigmoid_pade`. |

## Benchmarks

- **RTX 5080 GPU (`N = 256, C = 128 = 2.15B` triangle MACs, exact `z_sum = -282.8`):**
  - **AnTT-verified Goose GPU (100% idiomatic Goose in `gpu/protein_evo_kernels.goose`, fused 32×64 `Vec4` batched contraction + output gate + residual, 0 hand-written GLSL):** **`0.45 ms` (`4.77 T tri-mac/s`)** — **`2.25×` faster than warm NVIDIA cuBLAS `cublasSgemmStridedBatched`** (`1.01 ms`, `2.12 T tri-mac/s`).
- **Ryzen 7 9800X3D CPU (`N = 256, C = 64 = 1.07B` triangle MACs, exact `z_sum = 215.5`, `ipa = 101.7`):**
  - **1T:** `26.08 G tri-mac/s` (`0.97×` vs Clang `-O3` C `27.01 G tri-mac/s`).
  - **16T:** `178.29 G tri-mac/s` (**`1.09×` faster** than pre-warmed barrier C `164.30 G tri-mac/s`).

## Commands

Run from the repository root:

```sh
./upstream/goose-antt/bin/goose-antt verify examples/protein_evo --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/protein_evo
./upstream/goose-antt/bin/goose-antt fuzz examples/protein_evo --max-mutants 16 --strict
GOOSE_CC=clang goose build --simd native examples/protein_evo/main.goose -o /tmp/protein_evo && /tmp/protein_evo --bench
./gpu/run_gpu_bench.sh
```
