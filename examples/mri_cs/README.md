# Compressed Sensing MRI Reconstruction (FISTA + 2D Haar Wavelet + Total Variation)

## Problem

Conventional Magnetic Resonance Imaging (MRI) scans require 30 to 60 minutes of dense k-space acquisition, causing hospital throughput bottlenecks, motion artifacts in pediatric and stroke/trauma patients, and high imaging costs worldwide. **Compressed Sensing MRI** (Lustig, Donoho & Pauly 2007, *Sparse MRI*; Beck & Teboulle 2009, *FISTA*) accelerates scans by **4×–8×** by reconstructing diagnostic-quality images from undersampled k-space measurements via iterative proximal splitting.

Because clinical reconstruction runs in a tight feedback loop of 2D Fourier transforms, k-space data-consistency projections, wavelet L1 soft-thresholding, Total Variation (TV) regularization, and Nesterov momentum extrapolation, numerical bugs in thresholding deadzones, k-space projection weights, or momentum iterates can introduce phantom lesions or erase real pathology.

This package formalizes all eight core proximal-splitting and wavelet primitives in pure Goose (`mri_core.goose`, zero `extern` declarations), proves their exact IEEE 754 `binary32` invariants in zero-axiom AnTT (`antt-core --kernel proved`), and executes full 512×512 FISTA reconstruction on both AVX-512 CPUs and an **NVIDIA GeForce RTX 5080 GPU** (100% idiomatic Goose GPU kernels in [`gpu/mri_cs_kernels.goose`](../../gpu/mri_cs_kernels.goose), zero hand-written GLSL), **beating NVIDIA cuFFT (`0.47 ms/slice` vs `0.55 ms/slice`, 1.17× faster)** via fused Radix-8 SMEM `FFT_col + AnTT mri_dc_step + IFFT_col` and fused `row_ifft_prox`.

## Files

- [`mri_core.goose`](mri_core.goose) — Pure Goose FISTA proximal-splitting, orthonormal Haar wavelet, k-space data-consistency, TV update, magnitude projection, and 16-lane AVX-512 soft-thresholding kernels (zero `extern` declarations).
- [`main.goose`](main.goose) — CPU AVX-512 + `par for` 512×512 Shepp-Logan brain phantom FISTA reconstructor.
- [`goose-antt.json`](goose-antt.json) — Manifest declaring all eight contracts.
- [`specs/Lib.antt`](specs/Lib.antt) & [`specs/antt-project.json`](specs/antt-project.json) — Domain range and 16-lane equivalence specifications reusing `GooseLogic.Proofs`.
- [`proofs/Lib.antt`](proofs/Lib.antt) — Zero-axiom IEEE 754 `binary32` AnTT proofs for all eight contracts.
- GPU engine: [`gpu/mri_cs_kernels.goose`](../../gpu/mri_cs_kernels.goose), [`gpu/mri_cs_gpu.goose`](../../gpu/mri_cs_gpu.goose), and [`gpu/mri_cs_cuda.cu`](../../gpu/mri_cs_cuda.cu).

## Verified contracts

| Function | Precondition (`requires-antt`) | Proved property (`ensures-antt`, zero axioms) |
| --- | --- | --- |
| `mri_soft_thresh` | `x` in `[-64, 64]`, `tau` in `[0, 16]` | Bounded in `[-64, 64]` and exact deadzone (`-tau <= x <= tau -> result == 0`). |
| `mri_haar_lo` | `a`, `b` in `[-64, 64]` | Finite orthonormal approximation coefficient in `[-128, 128]`. |
| `mri_haar_hi` | `a`, `b` in `[-64, 64]` | Finite detail coefficient in `[-128, 128]` and exact zero on constant signal (`a == b -> result == 0`). |
| `mri_dc_step` | `x`, `y_k` in `[-64, 64]`, `alpha` in `[0, 1]` | Bounded in `[-128, 128]`, exact identity at `alpha == 0`, exact measurement projection at `alpha == 1`. |
| `mri_nesterov_extrap` | `x_new`, `x_old` in `[-64, 64]`, `beta` in `[0, 1]` | Bounded in `[-256, 256]`, exact identity at `beta == 0` and at fixed point `x_new == x_old`. |
| `mri_tv_step` | `u`, `div_p` in `[-64, 64]`, `lam` in `[0, 1]` | Bounded in `[-128, 128]` and exact fixed point when `div_p == 0`. |
| `mri_mag_clamp` | `x` in `[-256, 256]` | Physical non-negative magnitude projection in `[0, 64]`. |
| `mri_soft_thresh16` | All 16 lanes of `x` in `[-64, 64]`, `tau` in `[0, 16]` | All 16 lanes in `[-64, 64]` and lane-for-lane equal to `mri_soft_thresh`. |

## Benchmarks

- **RTX 5080 GPU (`512×512`, 4× 2D variable-density accel, 32 FISTA iters, `PSNR: 24.74 -> 35.60 dB`, `sum = 64129.5`):**
  - **AnTT-verified Goose GPU (100% idiomatic Goose in `gpu/mri_cs_kernels.goose`, Radix-8 fused, 0 hand-written GLSL):** **`0.47 ms/slice`** (`2,118.7 slices/s`, `17.77 G pix-iters/s`) — **`1.16×` faster than NVIDIA cuFFT C2C** (`0.55 ms/slice`, `1,833.1 slices/s`), matching **NVIDIA cuFFT R2C** (`0.47 ms/slice`, `2,109.3 slices/s`), and **`3.47×` faster than Radix-2 CUDA SMEM FFT** (`1.64 ms/slice`).
- **Ryzen 7 9800X3D CPU (`512×512`, 4× 1D Cartesian accel, 32 FISTA iters, `PSNR: 25.93 -> 27.33 dB`, `sum = 64084.9`):**
  - **1T:** `35.70 M pix-iters/s` (`1.00×` vs Clang `-O3` C `35.60 M pix-iters/s`).
  - **16T:** `254.50 M pix-iters/s` (`0.90×` vs pre-warmed barrier C `283.80 M pix-iters/s`).

## Commands

Run from the repository root:

```sh
./upstream/goose-antt/bin/goose-antt verify examples/mri_cs --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/mri_cs
./upstream/goose-antt/bin/goose-antt fuzz examples/mri_cs --max-mutants 16 --strict
GOOSE_CC=clang goose build --simd native examples/mri_cs/main.goose -o /tmp/mri_cs && /tmp/mri_cs --bench
./gpu/run_gpu_bench.sh
```
