# AnTT-verified Goose GPU compute (Vulkan 1.4 SPIR-V vs CUDA 13.5)

This directory benchmarks **AnTT-verified pure-Goose GPU compute kernels** compiled to Vulkan 1.4 SPIR-V against CUDA 13.5, cuFFT, cuBLAS, cuSPARSE, cuSOLVER, and PyTorch 2.11 on an **NVIDIA GeForce RTX 5080 (Blackwell)**, without hand-written GLSL, `vulkan-dev` headers, or UI windows.

## How it works

1. **Single verified source of truth (`goose-antt compile-gpu`).** [`upstream/goose-antt/src/emit_gpu.goose`](../upstream/goose-antt/src/emit_gpu.goose) compiles idiomatic, `goose check`-verified Goose GPU kernels (`gpu/*_kernels.goose`, importing the AnTT-verified `examples/*/*_core.goose` packages directly) into Vulkan SPIR-V modules (`gpu/*_shaders.goose`). Standard kernels lower to GLSL 450 via Goose's `embed_shader("comp", ...)`, while `VK_KHR_cooperative_matrix` Tensor Core kernels compile through `glslangValidator` targeting Vulkan 1.3 SPIR-V, and every shader passes the static GPU safety checker (`upstream/goose-antt/src/gpu_check.goose`).
2. **Headless Vulkan 1.4 compute runtime.** Imported via [da-z/goose-gpu](https://github.com/da-z/goose-gpu) (`import vk_compute from "da-z/goose-gpu@v0.1.0";`), which loads `libvulkan.so.1` dynamically via `dlopen`, selects the discrete GPU, loads SPIR-V from Goose's `"GSHD"` shader bundles, allocates device-local VRAM buffers, and dispatches compute pipelines headlessly.
3. **Proof-enabled GPU speedups.** AnTT invariants remove hardware bottlenecks directly inside each kernel:
   - **SFU elimination:** AnTT-verified rational and Padé approximations (`epi_prob_step`, `gate_step_rat` + Triple-Padé, `boys_f4_pade`) execute on Blackwell FP32 FMA pipelines instead of stalling on Special Function Units (`expf`, `erff`, `logf`).
   - **Proved clamp elimination:** The `epi_flow` proof (`0 <= flow <= comp`) establishes that all six per-day compartment clamps in `epi_seir` are redundant, removing 6 `FMNMX` instructions per day with matching checksums.
   - **Proved Montgomery batch inversion:** Sharing one reciprocal across `q_m`, `q_h`, and `q_n` in Hodgkin-Huxley cuts GPU division latency by `3×` while preserving exact spike counts (`spk64k = 245760`).

## Running

```sh
# Scientific and linear-algebra GPU compute benchmarks (Goose Vulkan 1.4 vs CUDA 13.5)
./gpu/run_gpu_bench.sh

# Goose-Torch GPU deep learning and LLM suite (MNIST, nanoGPT, DeepSeek-V3/V4.1, SmolLM2-135M)
./gpu/run_ml_gpu.sh
```

## RTX 5080 benchmark results

Measured on an **NVIDIA GeForce RTX 5080** with **CUDA 13.5** (`nvcc -O3 -arch=native` and `-O3 -arch=native --use_fast_math`) and **Goose** (`GOOSE_CC=clang`, Vulkan 1.4 SPIR-V).

| Engine | AnTT-verified Goose GPU | Standard CUDA 13.5 (`-O3`) | Standard CUDA 13.5 (`--use_fast_math`) | Same-algo / library CUDA 13.5 | Goose vs CUDA (`-O3` / best) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Epidemic SEIR (`7.65B` region-days) | **`1,856.0 G reg-days/s`** (`4.12 ms`) | `1,126.4 G/s` (`6.80 ms`) | `1,258.9 G/s` (`6.08 ms`) | `1,861.3 G/s` (`4.11 ms`) | **`1.65×`** / **`1.47×`** (`1.00×` same-algo) |
| Hodgkin-Huxley (`2.10B` neuron-steps) | **`239.6 B neuron-steps/s`** (`8.75 ms`) | `84.4 B/s` (`24.84 ms`) | `200.6 B/s` (`10.45 ms`) | `238.8 B/s` (`8.78 ms`) | **`2.84×`** / **`1.19×`** (**`1.00×`** same-algo) |
| Quantum Chem Boys `F_0..F_4` (`1.34B` quartets) | **`526.6 G pts/s`** (`2.55 ms`) | `275.0 G/s` (`4.88 ms`) | `478.0 G/s` (`2.81 ms`) | `516.9 G/s` (`2.60 ms`) | **`1.91×`** / **`1.10×`** (**`1.02×`** same-algo) |
| Compressed Sensing MRI FISTA (`512×512×32`, 4× accel, `PSNR: 24.74 -> 35.60 dB`) | **`2,118.7 slices/s`** (`0.47 ms/slice`) | `609.8 slices/s` (`1.64 ms`, Radix-2 SMEM) | `1,833.1 slices/s` (`0.55 ms`, cuFFT C2C) | `2,109.3 slices/s` (`0.47 ms`, cuFFT R2C) | **`3.47×`** / **`1.16×` C2C** (**`1.00×` R2C**) |
| Cryo-EM 3D orientation matching (`4.29B` CTF cmps, `acc = 100.00%`) | **`5.05 T cmp/s`** (`0.85 ms`) | — | — | `4.82 T cmp/s` (`0.89 ms`, cuBLAS SGEMM 2×) | **`1.05×` vs cuBLAS** |
| AlphaFold2/3 Evoformer triangle update (`N=256, C=128 = 2.15B` MACs) | **`4.88 T tri-mac/s`** (`0.44 ms` TC; `4.77 T` FP32) | — | — | `2.12 T tri-mac/s` (`1.01 ms`, cuBLAS StridedBatched) | **`2.30×` vs cuBLAS** |
| FlashAttention-2 strict FP32 (`B=8, H=8, D=64, T=512/1024/2048`, `O(T)` mem) | **`12.44 / 16.12 / 19.14 TFLOP/s`** (`0.173 / 0.533 / 1.795 ms`) | — | — | `12.17 / 14.39 / 15.93 TFLOP/s` (`0.177 / 0.597 / 2.156 ms`, PyTorch 2.11 SDPA FP32) | **`1.02× / 1.12× / 1.20×` vs PyTorch 2.11** |
| FlashAttention-2 Tensor Cores (`VK_KHR_cooperative_matrix`, FP32 I/O & accum) | **`33.87 / 44.02 / 50.79 TFLOP/s`** (`0.063 / 0.195 / 0.677 ms`) | — | — | `12.17 / 14.39 / 15.93 TFLOP/s` (`0.177 / 0.597 / 2.156 ms`, PyTorch 2.11 SDPA FP32) | **`2.81× / 3.06× / 3.18×` vs PyTorch 2.11** |
| RKL2 super-time-stepping 3D diffusion (`128×128×64`, `T=144.0`, `3×36` vs `960` Euler) | **`1,289.18 G eff-vox-steps/s`** (`0.781 ms`) | `237.90 G/s` (`4.231 ms`, CUDA 13.5 Explicit Euler Graph) | — | — | **`5.42×` vs CUDA 13.5** |
| Branch-and-Bound Cryo-EM matching (`16K × 2K × 128`, `98.44%` pruned) | **`14.02 T eff-cmp/s`** (`0.306 ms`) | — | — | `5.02 T eff-cmp/s` (`0.856 ms`, cuBLAS SGEMM) | **`2.79×` vs cuBLAS** |
| Certified Sparse FlashAttention (`H=16, T=2048, D=64`, `97.52%` pruned) | **`20.87 T eff-FLOP/s`** (`0.823 ms`) | — | — | `3.12 T eff-FLOP/s` (`5.505 ms`, cuBLAS Dense) | **`6.69×` vs cuBLAS** |
| FMM $O(N \log N)$ multipole N-body (`N=32,768`, `theta=0.5`, `pot_err = 0.0004%`) | **`7.61 T eff-pairs/s`** (`0.141 ms`) | `1.00 T eff-pairs/s` (`1.075 ms`, CUDA 13.5 Tiled Direct) | — | — | **`7.62×` vs CUDA 13.5** |
| Geometric multigrid V-cycle 3D Poisson (`128^3`, `5 V(1,1)`, `rel_res = 4.89e-3`) | **`856.86 G eff-vox-steps/s`** (`0.489 ms`) | `147.19 G/s` (`2.850 ms`, CUDA 13.5 Optimal RB-SOR Graph) | — | — | **`5.82×` vs CUDA 13.5** |
| Randomized CountSketch Evoformer (`N=512, C=64, r=24`, `rel_err = 0.0124`) | **`25.22 T eff-FLOP/s`** (`0.681 ms`) | — | — | `15.00 T eff-FLOP/s` (`1.145 ms`, cuBLAS StridedBatched Dense) | **`1.68×` vs cuBLAS** |
| Semi-implicit spectral atmospheric GCM (`256×256`, `128` SI steps, `mass_err = 0.0`) | **`55.82 G eff-cell-stages/s`** (`2.404 ms`) | `49.23 G/s` (`2.727 ms`, CUDA 13.5 Explicit RK2 Graph) | — | — | **`1.13×` vs CUDA 13.5** |
| Nyström-Sinkhorn $O(N r)$ optimal transport (`B=16, N=1024, r=32`, `w2_err = 0.07%`) | **`3.96 T eff-FLOP/s`** (`1.084 ms`) | `0.53 T eff-FLOP/s` (`8.101 ms`, CUDA 13.5 Dense Sinkhorn Graph) | — | — | **`7.47×` vs CUDA 13.5** |
| S4/Hyena $O(L \log L)$ fused R2C Radix-8⁴ SSM (`B=512, L=4096`, `max_err = 2.5e-9`) | **`219.29 T eff-FLOP/s`** (`0.0392 ms`) | `5.79 T eff-FLOP/s` (`1.483 ms`, CUDA Direct) | — | `110.93 T eff-FLOP/s` (`0.0775 ms`, cuFFT R2C/C2R) | **`37.9×` Direct / `1.98×` cuFFT** |
| Chebyshev quantum propagator (`512×512`, `T=32`, `K=84`, `norm_err = 2.1e-7`) | **`360.69 G eff-site-stages/s`** (`0.372 ms`) | `75.65 G/s` (`1.774 ms`, CUDA 13.5 Explicit RK4 Graph) | — | — | **`4.77×` vs CUDA 13.5** |
| IVF256-PQ16×4 + certified 1-NN rerank (`Q=2048, N=65536, D=128`) | **`742.03 T eff-FLOP/s`** (`0.0463 ms`) | — | — | `19.89 T eff-FLOP/s` (`1.728 ms`, cuBLAS SGEMM + Argmin) | **`37.31×` vs cuBLAS** |
| Matrix-free 3D elliptic PCG (`128×128×64`, `7.34M` nnz, 64 iters) | **`216.37 G eff-nnz/s`** (`2.171 ms`) | — | — | `70.74 G eff-nnz/s` (`6.640 ms`, cuSPARSE CSR + zero-sync cuBLAS) | **`3.06×` vs cuSPARSE** |
| Nyström-Woodbury GP regression (`N=4096, M=1024, r=256`, `rmse = 0.0573`) | **`28.41 T eff-FLOP/s`** (`0.849 ms`) | — | — | `10.92 TFLOP/s` (`2.209 ms`, cuSOLVER + cuBLAS) | **`2.60×` vs cuSOLVER** |
| Exact 3D Euclidean distance transform (`128³ = 2.10M` voxels) | **`8.53 G vox/s`** (`0.2460 ms`) | `3.43 G vox/s` (`0.6120 ms`, CUDA 13.5 FH) | — | — | **`2.49×` vs CUDA 13.5** |
| Active-cluster Local-Push PPR (`V=262K, E=4.19M, Q=16`, `l1_err = 0.0022`) | **`6,415.49 G eff-edges/s`** (`0.6695 ms`) | — | — | `356.60 G edges/s` (`12.044 ms`, cuSPARSE SpMM) | **`17.99×` vs cuSPARSE** |
| DeepSeek absorbed MLA decode (`B=16, H=16, L=4096, d_c=64`, exact `< 2e-6`) | **`1.63 T eff-FLOP/s`** (`0.1644 ms`) | — | — | `0.20 T` (`1.3514 ms`, cuBLAS MHA) / `0.18 T` (`1.4594 ms`, PyTorch 2.11 SDPA) | **`8.22×` cuBLAS / `8.88×` PyTorch** |
| Fused Top-2 MoE + SwiGLU FFN (`N=1024, D=256, H=512, E=8`) | **`27.02 TFLOP/s`** (`0.0598 ms` TC; `10.75 T` FP32) | — | — | `7.26 T` (`0.2224 ms`, cuBLAS MoE) / `0.68 T` (`2.3577 ms`, PyTorch 2.11 MoE) | **`3.72×` cuBLAS / `39.4×` PyTorch** |
| Register-fused INT4 decode GEMV (`M=8192, K=4096, G=32`) | **`2.62 T eff-FLOP/s`** (`0.0256 ms/tok`) | — | — | `0.45 T` (`0.1484 ms`, cuBLAS FP32) / `0.21 T` (`0.3220 ms`, PyTorch 2.11) | **`5.80×` cuBLAS / `12.59×` PyTorch** |

## Methodology and numerical verification

Goose GPU timings measure host `CLOCK_MONOTONIC` around `vkQueueSubmit` plus `vkQueueWaitIdle`, while CUDA and PyTorch timings use device-side `cudaEventElapsedTime` (which is conservative toward CUDA and PyTorch). In Boys `F_0..F_4`, standard upward `erff` recursion suffers catastrophic `f32` cancellation at small `t` (`sum16k = 421003.2`), whereas the AnTT-verified `[6/6]` Padé + downward recursion is both `1.91×` faster and numerically stable.

<details>
<summary>Per-kernel checksum and accuracy parity against CUDA and reference baselines</summary>

| Kernel | Verified checksum and accuracy diagnostic |
| --- | --- |
| `epi_seir` | `r_sum64k = 63632.8`, `pk_sum64k = 13074.9` |
| `hodgkin_huxley` | Exact spike count `spk64k = 245760` |
| `quantum_chem` | `sum16k = 287875.1` (stable Padé `[6/6]` + downward recursion) |
| `mri_cs` | `sum = 64129.5`, `PSNR: 24.74 -> 35.60 dB` |
| `cryo_em` | `ll_sum = -15731.2`, `acc = 100.00%` |
| `protein_evo` | `z_sum = -282.8` |
| `flash_attn` | Strict FP32 `max_err = 1e-7`, Tensor Core `max_err = 1.4e-4` vs 2-pass FP32 reference |
| `rkl2_sts` | `mass = 524287.98` vs exact `524288.0`, `max_err = 2.9e-3` |
| `cryo_bnb` | Exact `ref_sum = 16768999`, `d2_sum = 2832.8` |
| `sparse_flash` | Certified `max_err = 4.6e-5`, `o_sum = 2258.1` |
| `fmm_nbody` | `pot_sum = 47220.1` vs exact `47219.9` (`0.0004%` error) |
| `multigrid_3d` | `u_sum = 552672.6` vs exact `553482.9`, `rel_res = 4.89e-3` vs CUDA `2.72e-2` |
| `lowrank_evo` | `z_sum = -142.53` vs exact `-143.7`, `rel_err = 0.01242` |
| `climate_gcm` | Exact `mass_err = 0.0`, `energy = 1203.815` |
| `sinkhorn_ot` | `w2_sum = 9.6876` vs exact `9.6806` (`0.07%` error) |
| `ssm_hyena` | `y_l2 = 1.308285` vs cuFFT/CUDA `1.308286`, `max_err = 2.54e-9` |
| `cheb_quantum` | `mean_x = 187.071755` vs CUDA `187.071740`, `norm_err = 2.06e-7` |
| `pq_ann` | Bit-exact `idx_sum = 65957811`, `d2_sum = 218.673` |
| `var_poisson_cg` | `u_sum = 279837.2` vs cuSPARSE `279837.7`, `rel_res = 0.2819` |
| `nystrom_gp` | `pred_sum = 161.087`, `rmse = 0.0573` (matches CPU `161.091`) |
| `edt_3d` | Bit-exact `d2_sum = 789336940`, `max_d2 = 4320` (voxel-for-voxel match vs CUDA and SciPy) |
| `ppr_push` | `mass = 15.965 / 16.0`, `l1_err = 0.0022` vs cuSPARSE `16.000` |
| `mla_attn` | `out_sum = 0.232449`, `l2 = 0.281733` vs cuBLAS MHA `0.232447` (`< 2e-6`) |
| `moe_fused` | FP32 `y_sum = -0.633453`, `l2 = 2.624921` vs cuBLAS `-0.633451` / `2.624921`; Tensor Core `l2 = 2.624914` |
| `int4_gemv` | `y_sum = 368.329465`, `l2 = 99.987728` vs cuBLAS FP32 `368.329707` / `99.987727` |

</details>
