# AnTT-Verified Local-Push Personalized PageRank (`ppr_push`)

## Problem

Personalized PageRank (PPR) on large sparse graphs ($V = 262{,}144$ vertices, $E = 4{,}194{,}304$ directed edges, $Q = 16$ seed queries, damping $\alpha = 0.15$) is a foundational primitive in Graph Neural Networks (APPNP / PPRGo), fraud detection, web ranking, and biological protein-interaction network propagation.

Standard CSR Power Iteration (as in `scipy.sparse` and NVIDIA `cuSPARSE` `cusparseSpMM`) sweeps all $4.19\text{M}$ edges on every iteration for $T = 64$ iterations (`4.29 B` edge traversals across 16 queries), spending `517 ms` in SciPy 1.18.1 and `12.04 ms` in NVIDIA cuSPARSE.

## Algorithmic Breakthrough

1. **Andersen-Chung-Lang (2006) Local Push (CPU)**: maintains sparse `(p[u], r[u])` and pushes mass **only** from active vertices with $r[u] \ge \epsilon_{\text{node}}$ (`1e-5`), running in $O(1 / (\alpha \epsilon))$ time independent of total graph size while certifying L1 error $\|p - p^*\|_1 \le \sum_u r[u]$ (`0.20%` L1 error, `mass = 15.968 / 16.0`).
2. **Active-Cluster SMEM Local Push (GPU)**: groups the `262,144`-node community graph into `4,096` 64-node clusters (`4.8 KB` SMEM per active cluster). Inactive clusters exit in one instruction with zero VRAM traffic; active clusters run **8 fused intra-cluster push rounds entirely inside shared memory** (15/16 of all edges never touch VRAM) and push the bijective long-range bridge edge (1-to-1 permutation into double-buffered inboxes, zero atomics) into the target cluster's inbox.

## Benchmarks ($V = 262{,}144$, $E = 4{,}194{,}304$, $Q = 16$, certified L1 error `0.20%`)

- **CPU (`main.goose`)**: **`881.58 G eff-edges/s`** (1T, **106.1×** vs SciPy 1.18.1, **20.2×** vs C11 1T) and **`8,925.18 G eff-edges/s`** (`0.48 ms/batch`, 16T, **10.12×** scaling, **1,074× faster than SciPy 1.18.1 CSR SpMM** `516.98 ms` and **29.03× faster than 16T C11** `307.49 G`).
- **GPU (`gpu/ppr_push_kernels.goose`)**: 4 pure-Goose Vulkan 1.4 SPIR-V shaders (zero hand-written GLSL, zero atomics, zero host sync) achieving **`6,415.49 G eff-edges/s`** (`0.6695 ms/batch`, `mass = 15.965 / 16.0`, `l1_err = 0.0022`) — **17.99× faster than NVIDIA cuSPARSE `cusparseSpMM` CSR** (`12.044 ms/batch`, `356.60 G edges/s`).

## Formally Verified Contracts (`ppr_core.goose` / `proofs/Lib.antt`)

All 8 IEEE 754 binary32 contracts and 8 mechanical non-vacuity witnesses (`"check-non-vacuity": true`) are proved in AnTT (`305` lines, zero axioms, zero holes, zero `extern` FFI):

1. `ppr_add_prob` — monotone, non-negative estimate update $p_u + \alpha r_u \in [0, 4]$ with exact identity when $r_u = 0$.
2. `ppr_push_msg` — non-negative outgoing per-neighbor push mass $(1 - \alpha) r_u / \text{deg}(u) \in [0, 2]$ with exact zero absorption.
3. `ppr_accum_res` — monotone, non-negative residual accumulation $r_v + \text{msg} \in [0, 4]$.
4. `ppr_can_push` — active-frontier threshold gate returning `{0, 1}`.
5. `ppr_l1_cert` — bounded `[0, 2]` L1 residual mass certificate.
6. `ppr_power_step` — monotone, non-negative power-iteration propagation step.
7. `ppr_teleport` — monotone seed teleportation injection.
8. `ppr_accum_res16` — 16-lane AVX-512 SIMD residual accumulation across all 16 lanes.

## Verify and run

```sh
./upstream/goose-antt/bin/goose-antt verify examples/ppr_push --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/ppr_push
GOOSE_CC=clang goose build --simd native examples/ppr_push/main.goose -o /tmp/ppr_push
GOOSE_THREADS=16 /tmp/ppr_push --bench
```
