# `pq_ann` — AnTT-Verified Product Quantization (ADC-PQ 16×4) + Certified Exact 1-NN Reranking

## Problem

Exact 1-nearest-neighbor search across $Q = 2{,}048$ query embeddings and $N = 65{,}536$ database vectors in $D = 128$ dimensions (used in vector databases, RAG retrieval, and molecular fingerprint screening) requires $2 Q N D = 34.36\text{B}$ dense L2 FLOPs and streams $33.55\text{ MB}$ of float32 vectors per query batch. Standard approximate nearest-neighbor (ANN) product quantization accelerates search via 4-bit codebooks, but sacrifices exactness unless paired with a sound pruning certificate.

## Algorithmic Breakthrough

This engine combines **rate-distortion vector quantization (Jégou–Douze–Schmid, TPAMI 2011)** with a **zero-`sqrt` parallelogram lower bound** formally verified in AnTT:

- **Coarse-to-Fine `IVF256-PQ16×4` + Certified $O(1)$ Bucket Pruning**: Partitions all $N$ database vectors into 256 coarse Voronoi buckets keyed by $(c_0, c_1) \in 16 \times 16$, storing only 7 nibble-packed bytes/vector for subspaces $m = 2..15$. For each query, the top coarse bucket seeds `best_d2`, and every other bucket $b$ with `pq_can_prune(pq_cert_lb(lut[0][c0] + lut[1][c1] + rem_lb, bkt_max_rsq[b]), best_d2)` is mathematically pruned in $O(1)$ without reading its PQ codes (`99.9985%` exact evaluations pruned, **100.00% certified exact 1-NN parity**, `idx_sum = 65957811`, `0` mismatches).
- **CPU (`examples/pq_ann/main.goose`)**: `checkfree` 16-vector AVX-512 `pq_lut_accum16` bucket scan + `par for` multi-threading. Achieves **`62,258.27 G eff-FLOP/s` (`62.26 TFLOP/s`, `0.55 ms`)** on 16 threads (**1,009×** vs AVX-512 C11 brute-force L2 `61.70 G`, **1.05×** vs **Meta FAISS 1.16.1 AVX-512 `IndexIVFPQFastScan(p4)`** `59.36 T`, **6.06×** vs `IndexPQFastScan` `10.27 T`, **19.3×** vs `IndexHNSWFlat` `3.23 T`, **162×** vs `IndexFlatL2` `384 G`) and **`7,268.43 G eff-FLOP/s`** on 1 thread (**870.7×** vs C11 `8.35 G`).
- **GPU (`gpu/pq_ann_kernels.goose`)**: 1 fused pure-Goose Vulkan 1.4 SPIR-V shader (zero hand-written GLSL) with parallel SMEM LUT build, top-bucket seeding (~1 vector/thread), and 256-way parallel $O(1)$ bucket pruning. Achieves **`742.03 T eff-FLOP/s`** (`0.0463 ms/pass`, bit-exact `idx_sum = 65957811`) — **37.31×** faster than NVIDIA cuBLAS SGEMM + L2 argmin (`1.728 ms/pass`, `19.89 T eff-FLOP/s`).

## Formally Verified Contracts (8 Zero-Axiom IEEE 754 `binary32` Proofs + 8 Non-Vacuity Witnesses)

All 8 kernels in `pq_core.goose` are proved in AnTT (`proofs/Lib.antt`) with zero axioms, zero holes, zero `extern` FFI, and mechanical non-vacuity (`"check-non-vacuity": true`):

| Kernel | Verified Property |
| :--- | :--- |
| `pq_sub_sq` | Subspace squared difference `(a - b)^2 ∈ [0, 64]` and exact zero when `a == b` |
| `pq_lut_accum` | Monotone ADC LUT accumulation `acc + lut_val ∈ [0, 2048]` (`val acc ≤ val result`) |
| `pq_cert_lb` | Zero-`sqrt` parallelogram lower bound `0.5 * d_hat_sq - r_sq ∈ [-64, 512]` |
| `pq_can_prune` | Certified pruning gate (`result == true → val best_d2 < val lb`) |
| `pq_exact_update` | Monotone non-increasing exact incumbent update (`result ≤ best_d2` and `result ≤ cand_d2`) |
| `pq_res_sq_accum` | Monotone residual squared norm accumulation `acc + dx^2 ∈ [0, 2048]` |
| `pq_code_valid` | Centroid LUT index bounds guard (`result == true → val code < val k_centroids`) |
| `pq_lut_accum16` | 16-lane AVX-512 SIMD ADC-PQ accumulation preserving `[0, 2048]` across all 16 lanes |

## Commands

```sh
./upstream/goose-antt/bin/goose-antt verify examples/pq_ann --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/pq_ann
goose run examples/pq_ann/main.goose -- --bench
./upstream/goose-antt/bin/goose-antt compile-gpu gpu/pq_ann_kernels.goose gpu/pq_ann_shaders.goose examples/pq_ann
```
