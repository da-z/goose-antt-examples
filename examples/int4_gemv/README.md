# Verified Register-Fused INT4 (W4A32) Quantized LLM Decode GEMV

`examples/int4_gemv/` implements a zero-axiom AnTT-verified register-fused 4-bit quantized matrix-vector multiply (`M = 8,192` output rows × `K = 4,096` input cols, `33.55M` weights = `67.11M` FLOPs/token, group size `G = 32`) matching the Llama-3-8B / DeepSeek-V3 autoregressive decode projection bottleneck on both CPU (AVX-512) and GPU (Vulkan 1.4 SPIR-V).

## Algorithm

Autoregressive LLM decode (`B = 1`) is strictly memory-bandwidth-bound: a standard FP32 `8192 × 4096` weight matrix occupies `134.22 MB`, spilling out of both CPU L3 cache (`96 MB` 3D V-Cache) and GPU L2 cache (`64 MB`). Packing 8 symmetric 4-bit weights (`q - 8 ∈ [-8, +7]`) per `u32` with per-group FP32 scales (`G = 32`) shrinks total weight footprint by **6.40×** to **`20.97 MB`** (`16.78 MB` packed nibbles + `4.19 MB` scales) — fitting **100% inside both CPU L3 and GPU L2 cache**:

- **CPU (`main.goose`, 16-Row AVX-512 Interleaved Tiles):** Stores packed weights as `[M/16, K/32, 4, 16]` `u32` so each 64-byte AVX-512 load fetches 8 consecutive `k`-weights for 16 output rows simultaneously with zero horizontal reductions, register-fused nibble unpacking via AnTT-verified `q4_center_i32`, and group-scaled accumulation via AnTT-verified `q4_group_mac`.
- **GPU (`gpu/int4_gemv_kernels.goose`, zero hand-written GLSL, `gpu-check: ok`):** 8 warps/workgroup (`wg_x = 256`), 2 output rows per warp (`16` rows/workgroup, dispatch `512 × 1 × 1`). All 256 threads cooperatively cache `x_in[0..4096]` in `16 KB` SMEM shared across 16 rows; each warp issues 100% coalesced 128-byte `u32` loads and reuses each SMEM `x` load across 2 rows.

## Verified Contracts (`int4_core.goose`)

All 8 contracts verify in `antt-core --kernel proved` with zero axioms, zero holes, zero `extern` declarations, and 8 mechanical non-vacuity witnesses (`"check-non-vacuity": true`):

- `q4_center_i32`: centers any unsigned 4-bit nibble `q ∈ [0, 15]` into signed `[-8, 7]`.
- `q4_dequant`: dequantizes `q_c * scale` into `[-8, 8]` with exact `0.0` when `q_c == 0` or `scale == 0`.
- `q4_raw_mac`: bounded raw INT4 dot-product MAC (`[-320, 320]`) with exact identity when `q_c == 0` or `x == 0`.
- `q4_group_mac`: bounded group-scaled accumulation (`[-320, 320]`) with exact identity when `scale == 0`.
- `q4_act_clamp`: safe activation clamp into `[-8, 8]`.
- `q4_scale_clamp`: safe group-scale clamp into `[0, 0.25]`.
- `q4_abs_err`: non-negative absolute quantization error in `[0, 16]` with exact `0` on equality.
- `q4_raw_mac16`: 16-lane AVX-512 SIMD raw MAC matching `q4_raw_mac` across all 16 lanes.

## Benchmarks (`M = 8192, K = 4096, G = 32`)

| Target | Throughput | Latency | Parity / Speedup |
| --- | ---: | ---: | --- |
| **Goose CPU (Ryzen 7 9800X3D, 1T / 16T)** | **70.09 / 469.38 G eff-FLOP/s** | `0.143 ms/tok` (16T) | **7.29×** vs C11 FP32 (`64.42 G`), **2.25×** vs PyTorch 2.11 RTX 5080, **1.04×** vs cuBLAS RTX 5080 |
| **Goose GPU (RTX 5080, Vulkan 1.4 SPIR-V)** | **2.62 T eff-FLOP/s** | `0.0256 ms/tok` | **5.80×** vs NVIDIA cuBLAS FP32 (`0.1484 ms`, `0.45 T`), **12.59×** vs PyTorch 2.11 (`0.3220 ms`, `0.21 T`) |

All three engines match to 6+ significant digits on identical dequantized weights (`y_sum = 368.3295`, `l2 = 99.987728`).

## Verify & Run

```sh
./upstream/goose-antt/bin/goose-antt verify examples/int4_gemv --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/int4_gemv
GOOSE_CC=clang goose build --simd native examples/int4_gemv/main.goose -o /tmp/int4_gemv && /tmp/int4_gemv --bench
```
