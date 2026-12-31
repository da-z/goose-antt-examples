# AnTT-Verified DeepSeek Multi-Head Latent Attention (`mla_attn`)

## Problem

Autoregressive LLM decoding at long context ($B = 16$, $H = 16$ heads, $L = 4{,}096$ tokens, $d_h = 64$) is strictly memory-bandwidth bound under standard Multi-Head Attention (MHA): every generated token must stream `536.9 MB` of uncompressed $K$ and $V$ cache from DRAM or VRAM (`1.459 ms` in PyTorch 2.11 SDPA and `1.351 ms` in NVIDIA cuBLAS StridedBatched on an RTX 5080).

## Algorithmic Breakthrough (Matrix Absorption + FlashDecoding Split-KV)

DeepSeek-style **Multi-Head Latent Attention (MLA)** stores only a shared compressed latent cache $C \in \mathbb{R}^{B \times L \times d_c}$ with $d_c = 64$ (`16.8 MB` total — **`32×` smaller** than MHA, fitting completely inside CPU 3D V-Cache and GPU L2 cache). Instead of decompressing $K_t = W_{UK} c_t$ and $V_t = W_{UV} c_t$ per token, **Matrix Absorption** folds $W_{UK}$ into the query once per decoding step ($q_{\text{abs}} = q W_{UK}$), attends all 16 heads simultaneously against the shared latent token $c_t$, and applies $W_{UV}$ once to the weighted latent output:

$$q (W_{UK} c_t)^T = (q W_{UK}) c_t^T, \qquad \sum_t p_t (W_{UV} c_t) = W_{UV} \Big(\sum_t p_t c_t\Big)$$

This transformation is **algebraically exact** (`< 2e-6` FP32 parity against uncompressed MHA: `out_sum = 0.232452` vs `0.232451`, `l2 = 0.281733`).

## Benchmarks ($B = 16, H = 16, L = 4{,}096, d_h = d_c = 64$, `16.8 MB` vs `536.9 MB` KV cache)

- **CPU (`main.goose`)**: **`40.91 G eff-FLOP/s`** (1T, **4.90×** vs C11 1T `8.35 G`) and **`338.40 G eff-FLOP/s`** (`0.79 ms/step`, 16T, **8.27×** scaling, **10.48× faster than 16T C11 Standard MHA** `32.28 G` and **1.84× faster than PyTorch 2.11 SDPA running on RTX 5080** `1.459 ms`).
- **GPU (`gpu/mla_attn_kernels.goose`)**: 3 pure-Goose Vulkan 1.4 SPIR-V shaders (16-token block-tiled FlashDecoding Split-KV, zero hand-written GLSL, zero host sync) achieving **`1.63 T eff-FLOP/s`** (`0.1644 ms/step`, `out_sum = 0.232449`, `l2 = 0.281733`) — **8.88× faster than PyTorch 2.11.0+cu128 SDPA MHA** (`1.4594 ms`, `0.18 TFLOP/s`) and **8.22× faster than NVIDIA cuBLAS StridedBatched MHA** (`1.3514 ms`, `0.20 TFLOP/s`).

## Formally Verified Contracts (`mla_core.goose` / `proofs/Lib.antt`)

All 8 IEEE 754 binary32 contracts and 8 mechanical non-vacuity witnesses (`"check-non-vacuity": true`) are proved in AnTT (`535` lines, zero axioms, zero holes, zero `extern` FFI):

1. `mla_absorb_mac` — bounded query-absorption MAC (`[-68, 68]`) with exact identity when $b = 0$.
2. `mla_score_scale` — bounded logit scaling (`[-16, 16]`) with exact zero preservation.
3. `mla_exp_pade` — strictly positive Padé softmax exponential `(1 + (-x)/8 + 0.5*((-x)/8)^2)^(-8) ∈ (0, 1]` on `[-16, 0]` with exact `1.0` at $x = 0$.
4. `mla_online_rescale` — bounded online-softmax latent accumulator update (`[-68, 68]`).
5. `mla_norm_denom` — strictly positive softmax denominator `max(sum_p, eps) >= eps >= 1/1024`.
6. `mla_out_proj` — bounded latent-to-head output projection MAC (`[-68, 68]`) with exact identity when $o_{\text{lat}} = 0$.
7. `mla_latent_clamp` — safe latent clamp into `[-4, 4]`.
8. `mla_online_rescale16` — 16-lane AVX-512 SIMD online-softmax accumulator across all 16 heads.

## Verify and run

```sh
./upstream/goose-antt/bin/goose-antt verify examples/mla_attn --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/mla_attn
GOOSE_CC=clang goose build --simd native examples/mla_attn/main.goose -o /tmp/mla_attn
GOOSE_THREADS=16 /tmp/mla_attn --bench
```
