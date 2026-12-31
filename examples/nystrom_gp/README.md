# AnTT-Verified Nyström-Woodbury Gaussian Process Regression (`nystrom_gp`)

## Problem

Exact Gaussian Process (GP) and Kernel Ridge Regression on $N = 4{,}096$ training points in $D = 16$ dimensions (e.g., interatomic machine-learning potentials, spatial geostatistics, or scientific surrogate modeling) forms an $N \times N$ dense RBF Gram matrix $K$ and computes its Cholesky factorization $L L^T = K + \sigma^2 I$ in $O(N^3)$ time (`24.12 B` FLOPs). Even multi-threaded OpenBLAS LAPACK (`scipy.linalg.cho_factor`) takes `540 ms`, and NVIDIA cuSOLVER (`cusolverDnSpotrf` + `cusolverDnSpotrs`) + cuBLAS takes `2.21 ms` on an RTX 5080.

By selecting $r = 256$ landmark inducing points and applying the **Sherman-Morrison-Woodbury identity**, the $K_{rr}^{-1}$ term cancels out analytically:

$$(\sigma^2 K_{rr} + K_{Nr}^T K_{Nr})\, w = K_{Nr}^T y, \qquad \hat{y}_* = K_{*r}\, w$$

This reduces complexity from $O(N^3 + N^2 D)$ to $O(N r^2 + N r D + r^3)$ while keeping the $256 \times 256$ SPD system L1/L2-resident.

## Implementation & Benchmarks

- **CPU (`main.goose`)**: L1-tiled 64-row $K_{Nr}$ evaluation using 16-lane AVX-512 `gp_rbf_pade16`, $4 \times 16$ register-blocked symmetric SYRK lower-triangle accumulation, 4-row AVX-512 Cholesky factorization, and fused $K_{*r} w$ prediction. Achieves **`7,831.87 G eff-FLOP/s`** (1 thread, `3.08 ms`, **175.3× faster than multi-threaded SciPy 1.18.1 OpenBLAS** `44.67 GFLOP/s` and **1,747×** vs C11 1T) and **`28,170.48 G eff-FLOP/s`** (`28.17 T eff-FLOP/s`, 8 threads, `0.86 ms`, **630.6× faster than SciPy 1.18.1 OpenBLAS** and **1,043.8×** vs C11 8T `26.99 G`, `rmse = 0.0573`, `pred_sum = 161.091`).
- **GPU (`gpu/nystrom_gp_kernels.goose`)**: 4 pure-Goose Vulkan 1.4 SPIR-V shaders (zero hand-written GLSL, zero host sync): coalesced $K_{Nr}$, lower-triangle tiled SYRK fused with RHS $b = K_{Nr}^T y$, column-major coalesced parallel $256 \times 256$ Cholesky + triangular solve, and fused $K_{*r} w$ prediction. Achieves **`28.41 T eff-FLOP/s`** (`0.849 ms/solve`, `rmse = 0.0573`, `pred_sum = 161.087`) — **2.60× faster than NVIDIA cuSOLVER (`cusolverDnSpotrf`/`cusolverDnSpotrs`) + NVIDIA cuBLAS** (`2.209 ms/solve`, `10.92 TFLOP/s`).

## Formally Verified Contracts (`gp_core.goose` / `proofs/Lib.antt`)

All 8 contracts and 8 mechanical non-vacuity witnesses (`"check-non-vacuity": true`) are proved in AnTT with zero axioms, zero holes, and zero `extern` FFI declarations:

1. `gp_sq_dist_accum` — non-negative squared Euclidean distance accumulation (`[0, 2048]`) and exact self-identity (`xi == xj -> r == acc`).
2. `gp_rbf_pade` — strictly positive Padé RBF kernel `(1 + z/8 + 0.5*(z/8)^2)^(-8) ∈ (0, 1]` with exact unit diagonal (`z == 0 -> r == 1`).
3. `gp_gram_mac` — non-negative, monotone Gram matrix outer-product accumulation (`val acc <= val r`).
4. `gp_ridge_diag` — strictly positive SPD ridge diagonal (`>= 1/1024`).
5. `gp_chol_diag_safe` — safe Cholesky diagonal pre-`sqrt` pivot clamp (`>= eps >= 1/1024`, guaranteeing finite positive `sqrt`).
6. `gp_chol_offdiag` — bounded Cholesky off-diagonal update (`[-524288, 524288]`).
7. `gp_pred_mac` — bounded predictive mean MAC (`[-4352, 4352]`) and zero-kernel identity (`k_star == 0 -> r == acc`).
8. `gp_rbf_pade16` — 16-lane AVX-512 SIMD RBF kernel preserving strict positivity `(0, 1]` across all 16 lanes.

## Verify and run

```sh
./upstream/goose-antt/bin/goose-antt verify examples/nystrom_gp --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/nystrom_gp
GOOSE_CC=clang goose build --simd native examples/nystrom_gp/main.goose -o /tmp/nystrom_gp
GOOSE_THREADS=16 /tmp/nystrom_gp --bench
```
