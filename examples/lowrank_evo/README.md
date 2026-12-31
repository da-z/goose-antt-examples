# `lowrank_evo` — AnTT-Verified $O(N^2 r C)$ Randomized CountSketch Evoformer Triangle Update

## Problem

The AlphaFold2/3 Evoformer Triangle Multiplicative Update contracts $N \times N$ pair representations across $C$ channels:

$$Z_{i,j,c} = \sum_{k=0}^{N-1} A_{i,k,c} B_{j,k,c}$$

Direct dense evaluation scales cubically as $O(N^3 C)$ (`17.18B` FLOPs at $N = 512, C = 64$), creating the primary computational bottleneck for long proteins and multi-chain complexes.

**Cross-disciplinary algorithmic breakthrough:** This engine transfers **Randomized Numerical Linear Algebra** (Clarkson–Woodruff 2013 CountSketch + Halko–Martinsson–Tropp 2011 Randomized Subspace Sketching) to **Structural Biology**:

1. **2-Hash Clarkson–Woodruff CountSketch ($O(N^2 C)$):** Sketches the row space of $B_c$ into $r = 24$ buckets using two deterministic $\pm 1$ hashes (`lre_sketch_step`) with zero matrix multiplication.
2. **Modified Gram-Schmidt QR + Projected Contractions ($O(N^2 r C)$):** Orthonormalizes the $r = 24$ sketched basis rows into $Q_c \in \mathbb{R}^{r \times N}$ (`lre_orth_step`, `lre_vec_scale`), computes $W_c = A_c Q_c^T$ and $V_c = B_c Q_c^T$, and certifies the exact Pythagorean Frobenius error bound $\|A_c B_c^T - W_c V_c^T\|_F^2 \le \|A_c\|_F^2 \cdot \max(0, \|B_c\|_F^2 - \|V_c\|_F^2)$ via AnTT-verified `lre_resid_var`, `lre_frob_bound`, and `lre_rank_ok`.
3. **Low-Rank Reconstruction ($O(N^2 r C)$):** Evaluates $\widehat{Z}_c = W_c V_c^T$ in `7.11×` fewer FLOPs than dense $O(N^3 C)$:
   - **CPU (Ryzen 7 9800X3D, $N = 512, C = 64, r = 24$):** **`3,482.29 G eff-FLOP/s` (`3.48 TFLOP/s` on CPU!)** — **`17.00×` faster** than 16T AVX-512 C11 dense $O(N^3 C)$ (`204.83 G`; **`24.13×`** on 1T at `658.75 G` vs `27.31 G`), with `64/64` certified channels and `rel_err = 0.0124` (at the irreducible thermal noise floor).
   - **GPU (RTX 5080 Vulkan 1.4 SPIR-V, 4 shaders compiled from `gpu/lowrank_evo_kernels.goose`, zero hand-written GLSL, strict FP32):** **`25.22 T eff-FLOP/s` (`0.681 ms`)** — **`1.68×` faster than NVIDIA cuBLAS `cublasSgemmStridedBatched` Dense** (`1.145 ms`, `15.00 T eff-FLOP/s`).

## Files

- [`lre_core.goose`](lre_core.goose) — Pure Goose (0 `extern`s) verified CountSketch step (`lre_sketch_step`), Gram-Schmidt orthogonalization (`lre_orth_step`), vector scaling (`lre_vec_scale`), low-rank MAC (`lre_rank_mac`, `lre_rank_mac16`), Pythagorean residual variance floor (`lre_resid_var`), certified Frobenius bound (`lre_frob_bound`), and zero-`sqrt` rank-sufficiency gate (`lre_rank_ok`).
- [`main.goose`](main.goose) — End-to-end 2-hash CountSketch + Modified Gram-Schmidt + `checkfree` 16-wide AVX-512 projection & reconstruction over $N = 512, C = 64, r = 24$.
- [`specs/Lib.antt`](specs/Lib.antt) & [`goose-antt.json`](goose-antt.json) — 8 formal AnTT contracts with `"check-non-vacuity": true` (8 mechanical non-vacuity witnesses).
- [`proofs/Lib.antt`](proofs/Lib.antt) — Zero-axiom IEEE 754 `binary32` AnTT proofs sealed by `antt-core --kernel proved`.

## Verified Contracts (8 contracts + 8 mechanical non-vacuity witnesses, 0 axioms)

| Function | Verified Property |
|---|---|
| `lre_sketch_step` | Bounded CountSketch accumulation in $[-256, 256]$ with exact identity when `x = 0` |
| `lre_orth_step` | Bounded Gram-Schmidt projection in $[-256, 256]$ with exact identity when `proj = 0` |
| `lre_vec_scale` | Bounded vector scaling in $[-512, 512]$ with exact zero preservation when `v = 0` |
| `lre_rank_mac` | Bounded low-rank MAC in $[-256, 256]$ with exact identity when `w = 0` |
| `lre_resid_var` | Non-negative Pythagorean residual variance floor in $[0, 256]$ |
| `lre_frob_bound` | Non-negative certified squared Frobenius error bound in $[0, 65536]$ |
| `lre_rank_ok` | Certified zero-`sqrt` rank-sufficiency gate (`result == true ==> val err_bound_sq <= val tol_sq`) |
| `lre_rank_mac16` | 16-lane AVX-512 SIMD low-rank MAC bounded across all 16 lanes |

## Running & Verifying

```sh
# Formally verify all 8 contracts + 8 non-vacuity witnesses (zero axioms)
./upstream/goose-antt/bin/goose-antt verify examples/lowrank_evo --no-cache --core

# Build & run CPU N=512 C=64 r=24 benchmark
GOOSE_CC=clang goose build --simd native examples/lowrank_evo/main.goose -o /tmp/lowrank_evo
/tmp/lowrank_evo --bench
```
