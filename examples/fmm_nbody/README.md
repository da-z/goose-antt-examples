# `fmm_nbody` — AnTT-Verified $O(N \log N)$ Morton-Sorted Multipole Tree Electrostatics

## Problem

Long-range $1/r$ Coulomb electrostatics and gravitational $N$-body force/potential evaluation underpin biomolecular simulation (viral capsids, chromatin, solvated proteins) and computational astrophysics:

$$\mathbf{F}_i = \sum_{j=0}^{N-1} \frac{q_j (\mathbf{r}_i - \mathbf{r}_j)}{\big(\|\mathbf{r}_i - \mathbf{r}_j\|_2^2 + \varepsilon^2\big)^{3/2}}, \qquad \Phi_i = \sum_{j=0}^{N-1} \frac{q_j}{\sqrt{\|\mathbf{r}_i - \mathbf{r}_j\|_2^2 + \varepsilon^2}}$$

Direct all-pairs evaluation scales quadratically as $O(N^2)$ (`1.074B` pairs for $N = 32,768$).

**Cross-disciplinary algorithmic breakthrough:** This engine combines **Potential Theory** (Greengard–Rokhlin FMM / Barnes–Hut multipole trees) with **3D Graphics Morton-Sorted LBVH**:

1. **$O(N)$ Morton Z-Order Sort & Flat L1-Resident Multipole Tree:** Particles are sorted along a 30-bit 3D Morton space-filling curve via 3-pass 10-bit LSD radix sort and grouped into `512` contiguous `64`-particle leaves inside a flat `1,023`-node complete binary tree (`32 KB`, L1-resident), storing exact monopole charge $M_u$, center of mass $\mathbf{c}_u$, and bounding radius $R_u$.
2. **16-Particle SIMD Packet Traversal + Zero-`sqrt` MAC:** All 16 spatially adjacent particles in a ZMM register share ONE iterative tree walk. Whenever $(R_u + R_{\text{pkt}})^2 < \theta^2 \|\mathbf{c}_{\text{pkt}} - \mathbf{c}_u\|_2^2$ ($\theta = 0.5$), the entire distant cluster collapses into a single 16-wide AVX-512 monopole interaction.
3. On $N = 32,768$ particles (`1.074B` direct pairs, end-to-end including Morton sort + tree build + parallel evaluation), the CPU solver achieves **`115.75 G eff-pairs/s` (`34.87×` faster** than 16-thread AVX-512 C11 direct $O(N^2)$ at `3.32 G`; **`38.56×`** on 1T at `18.12 G` vs `0.47 G`) with `0.14%` average relative potential error (`0.0015%` global potential sum error). On an NVIDIA GeForce RTX 5080, the workgroup-uniform 64-thread Vulkan SPIR-V GPU tree-evaluation kernel (`gpu/fmm_nbody_kernels.goose`, zero hand-written GLSL; Morton sort + tree build run once on host) reaches **`7.61 T eff-pairs/s` (`0.141 ms`) — `7.62×` faster than CUDA 13.5 GPU Gems 3 shared-memory tiled direct $O(N^2)$ (`1.075 ms`, `1.00 T eff-pairs/s`)** with `0.0004%` global potential error.

## Files

- [`fmm_core.goose`](fmm_core.goose) — Pure Goose (0 `extern`s) verified zero-`sqrt` MAC gate, pole-free softened $r^2$, $1/r^3$ force coefficient, zero-displacement force identity, monopole charge conservation, convex center-of-mass containment, non-negative potential term, and 16-lane AVX-512 SIMD softened $r^2$.
- [`main.goose`](main.goose) — End-to-end Morton radix sort + bottom-up tree builder + `checkfree` 16-wide AVX-512 packet multipole evaluator (`N = 32,768`, $\theta = 0.5$).
- [`specs/Lib.antt`](specs/Lib.antt) & [`goose-antt.json`](goose-antt.json) — 8 formal AnTT contracts with `"check-non-vacuity": true` (8 mechanical non-vacuity witnesses).
- [`proofs/Lib.antt`](proofs/Lib.antt) — Zero-axiom IEEE 754 `binary32` AnTT proofs sealed by `antt-core --kernel proved`.

## Verified Contracts (8 contracts + 8 mechanical non-vacuity witnesses, 0 axioms)

| Function | Verified Property |
|---|---|
| `fmm_mac_accept` | Certified zero-`sqrt` MAC gate: `result == true ==> val rad2 < val theta2 * val dist2 + 1/1024` |
| `fmm_soft_r2` | Pole-free softened squared distance: `eps2 <= result` (`result >= 1/64`) |
| `fmm_pair_coeff` | Finite bounded $1/r^3$ pair coefficient in $[-8192, 8192]$ |
| `fmm_pair_force_x` | Bounded force component with exact zero at zero displacement (`dx = 0 ==> result = 0`) |
| `fmm_monopole_q` | Monotone non-negative monopole charge aggregation (`q_left <= result` and `q_right <= result`) |
| `fmm_com_blend` | Convex center-of-mass bounding-box containment (`c_l, c_r in [-16, 16] ==> result in [-16, 16]`) |
| `fmm_pot_term` | Non-negative bounded potential term `q * inv_r in [0, 8192]` |
| `fmm_soft_r2_16` | 16-lane AVX-512 SIMD pole-free softened $r^2 \ge 1/64$ across all 16 lanes |

## Running & Verifying

```sh
# Formally verify all 8 contracts + 8 non-vacuity witnesses (zero axioms)
./upstream/goose-antt/bin/goose-antt verify examples/fmm_nbody --core

# Build & run CPU AVX-512 benchmark (N = 32,768 particles, theta = 0.5)
GOOSE_CC=clang goose build --simd native examples/fmm_nbody/main.goose -o /tmp/goose-antt/fmm_nbody
GOOSE_THREADS=16 /tmp/goose-antt/fmm_nbody --bench
```
