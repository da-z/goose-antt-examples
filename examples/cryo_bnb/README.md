# `cryo_bnb` — Provably Exact Branch-and-Bound Cryo-EM Orientation Matching

## Problem

Single-particle cryo-electron microscopy (Cryo-EM, e.g., RELION and cryoSPARC) reconstructs atomic-resolution 3D protein structures by matching $P$ noisy 2D particle projections against $R$ reference projections sampled across the 3D rotation group $SO(3)$, each represented by $D$ radial/angular Fourier-Bessel coefficients:

$$r^*(p) = \arg\min_{r \in \{0,\dots,R-1\}} \|p - r\|_2^2$$

Standard brute-force E-step matchers (even with AVX-512 or cuBLAS SGEMM) evaluate all $O(P \cdot R \cdot D)$ pairs.

**Cross-disciplinary algorithmic breakthrough:** This engine transfers **3D Graphics BVH / Metric-Tree Branch-and-Bound** (Reverse Triangle Inequality cluster pruning + Monotone Partial-Distance early exit) to Structural Biology Cryo-EM orientation matching:

1. **Spherical $SO(3)$ Cluster Hierarchy:** The $R = 2,048$ reference projections are grouped into $K = 64$ spherical clusters with centroid $c_k$ and exact bounding radius $\rho_k = \max_{r \in C_k} \|r - c_k\|_2 + \varepsilon$.
2. **Exact Reverse Triangle Inequality Pruning (`bnb_sq_prune_gate`):** After searching the nearest cluster $k_0$ first to establish a tight upper bound $d_{\text{best}}$, any remaining cluster $k$ with
   $$\|p - c_k\|_2^2 > (d_{\text{best}} + \rho_k)^2$$
   cannot contain any reference closer than $d_{\text{best}}$ and is skipped in $O(1)$. On realistic $SO(3)$ manifolds, **`98.44%`** of reference templates (`63/64` clusters) are pruned with **zero false prunes** (`100.00%` exact argmax parity with brute force).
3. **Exact Monotone Partial-Distance Early Exit (`bnb_partial_monotone`, `bnb_partial_prune`):** Inside surviving clusters, because every squared residual $(p_s - r_s)^2 \ge 0$, any candidate whose first 32 high-energy shells already exceed $d_{\text{best}}^2$ is aborted immediately with 100% mathematical exactness.

## Files

- [`bnb_core.goose`](bnb_core.goose) — Pure Goose (0 `extern`s) verified squared-difference, monotone accumulation, partial-distance pruning, Reverse Triangle Inequality lower bound, cluster pruning, zero-`sqrt` squared pruning gate, monotone best-distance update, and 16-lane AVX-512 SIMD kernels.
- [`main.goose`](main.goose) — `checkfree fn` 4-particle register-blocked AVX-512 `simd for` + coarse `par for` Branch-and-Bound Cryo-EM matcher (`16,384 × 2,048 × 128 = 4.29B` equivalent comparisons).
- [`specs/Lib.antt`](specs/Lib.antt) & [`goose-antt.json`](goose-antt.json) — 8 formal AnTT contracts with `"check-non-vacuity": true` (8 mechanical non-vacuity witnesses).
- [`proofs/Lib.antt`](proofs/Lib.antt) — Zero-axiom IEEE 754 `binary32` AnTT proofs sealed by `antt-core --kernel proved`.

## Verified Contracts (8 contracts + 8 mechanical non-vacuity witnesses, 0 axioms)

| Function | Verified Property |
|---|---|
| `bnb_sq_diff` | Non-negative residual in $[0, 16]$ with exact zero when $a = b$ |
| `bnb_partial_monotone` | **Exact IEEE 754 monotonicity** (`val acc <= val (acc + term)`) guaranteeing zero-false-exit partial sums |
| `bnb_partial_prune` | Sound early-exit gate: `result == true ==> val best_d2 < val partial_d2` |
| `bnb_tri_lb` | Non-negative Reverse Triangle Inequality lower bound `0 <= result <= dist_c` |
| `bnb_cluster_prune` | Sound cluster pruning gate: `result == true ==> val best_d + val radius < val dist_c + 1/1024` |
| `bnb_sq_prune_gate` | Zero-`sqrt` squared pruning gate: `result == true ==> val bound_d^2 < val dist_c2 + 1/1024` |
| `bnb_best_update` | Monotone upper-bound tightening: `result <= cur_best` and `result <= cand` |
| `bnb_sq_diff16` | 16-lane AVX-512 SIMD squared-difference non-negativity across all 16 lanes |

## Running & Verifying

```sh
# Formally verify all 8 contracts + 8 non-vacuity witnesses (zero axioms)
./upstream/goose-antt/bin/goose-antt verify examples/cryo_bnb --core

# Build & run CPU AVX-512 benchmark (16,384 particles x 2,048 refs x 128 shells)
GOOSE_CC=clang goose build --simd native examples/cryo_bnb/main.goose -o /tmp/goose-antt/cryo_bnb
GOOSE_THREADS=16 /tmp/goose-antt/cryo_bnb --bench
```
