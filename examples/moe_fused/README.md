# Verified Fused Top-2 Mixture-of-Experts (MoE) + SwiGLU FFN

`examples/moe_fused/` implements a zero-axiom AnTT-verified Top-2 Mixture-of-Experts SwiGLU FFN (`N = 1,024` tokens, `D = 256`, `H_ff = 512`, `E = 8` experts) matching the Mixtral / DeepSeek-V3 MoE architecture on both CPU (AVX-512) and GPU (Vulkan 1.4 SPIR-V + `VK_KHR_cooperative_matrix` Blackwell Tensor Cores).

## Algorithm

Standard MoE implementations in PyTorch and cuBLAS iterate over experts on the host, synchronizing per-expert masks (`mask.any()` or `cudaMemcpy` of bucket counts) and materializing `[N, E, H_ff]` intermediate activations in DRAM/VRAM.

- **CPU (`main.goose`, Expert-Grouped 8-Token Register-Blocked AVX-512 GEMM):** Routes all `N` tokens using AnTT-verified Padé softmax (`moe_exp_pade`, `moe_gate_weight`), counting-sorts the `2*N` active assignments into 8 contiguous expert buckets, and dispatches parallel workers processing 8 tokens × 16 lanes at once (`8×` weight reuse on `W_gate`, `W_up`, `W_down`, `16 KB` L1-resident hidden tile, zero `[N, E, H_ff]` DRAM traffic).
- **GPU (`gpu/moe_fused_kernels.goose` + `gpu/moe_fused_tc_kernels.goose`, zero hand-written GLSL, zero host sync):**
  1. `moe_route_gpu`: parallel Top-2 routing + AnTT-verified Padé softmax.
  2. `moe_bucket_gpu`: 8-warp (256-thread) on-device counting sort + prefix scan in SMEM with zero atomics and zero host readback.
  3. `moe_gate_up_swiglu_tc` / `moe_gate_up_swiglu_gpu`: `64×64` Blackwell Tensor Core (`VK_KHR_cooperative_matrix`, FP16 inputs + FP32 accumulators) or pure-FP32 tiled SMEM GEMM with fused AnTT-verified `moe_act_clamp` + `moe_swiglu`.
  4. `moe_down_tc` / `moe_down_gpu`: `64×64` Tensor Core or pure-FP32 tiled SMEM Down GEMM.
  5. `moe_combine_gpu`: weighted Top-2 combination via AnTT-verified `moe_combine2`.

## Verified Contracts (`moe_core.goose`)

All 8 contracts verify in `antt-core --kernel proved` with zero axioms, zero holes, zero `extern` declarations, and 8 mechanical non-vacuity witnesses (`"check-non-vacuity": true`):

- `moe_mac`: bounded linear projection MAC (`[-68, 68]`) + exact identity when `b == 0`.
- `moe_exp_pade`: strictly-positive Padé exponential on `[-16, 0]` in `(0, 1]` + exact `1.0` at `x == 0`.
- `moe_gate_weight`: normalized Top-2 router gating weight in `[0, 1]`.
- `moe_sigmoid_pade`: rational Padé sigmoid on `[-8, 8]` in `[0, 1]` + exact `0.5` at `x == 0`.
- `moe_swiglu`: fused SwiGLU `(g * sigmoid(g)) * u` bounded in `[-64, 64]` + exact `0` when `g == 0` or `u == 0`.
- `moe_combine2`: weighted Top-2 combination `w0 * y0 + w1 * y1` bounded in `[-136, 136]`.
- `moe_act_clamp`: safe activation clamp into `[-8, 8]`.
- `moe_swiglu16`: 16-lane AVX-512 SIMD fused SwiGLU matching `moe_swiglu` across all 16 lanes.

## Benchmarks (`N=1024, D=256, H_ff=512, E=8`)

| Target | Throughput | Latency | Parity / Speedup |
| --- | ---: | ---: | --- |
| **Goose CPU (Ryzen 7 9800X3D, 1T / 16T)** | **151.25 / 936.17 GFLOP/s** | `1.73 ms` (16T) | **3.08×** vs C11 16T (`303.75 G`), **1.37×** vs PyTorch 2.11 RTX 5080 |
| **Goose GPU Pure FP32 (RTX 5080)** | **10.75 TFLOP/s** | `0.1502 ms` | **1.48×** vs CUDA 13.5 cuBLAS, **15.7×** vs PyTorch 2.11 (`y_sum = -0.633453`, `l2 = 2.624921`) |
| **Goose GPU Tensor Core (RTX 5080, `VK_KHR_coop_mat`)** | **27.02 TFLOP/s** | `0.0598 ms` | **3.72×** vs CUDA 13.5 cuBLAS (`0.2224 ms`, `7.26 T`), **39.4×** vs PyTorch 2.11 (`2.3577 ms`, `0.68 T`) |

## Verify & Run

```sh
./upstream/goose-antt/bin/goose-antt verify examples/moe_fused --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/moe_fused
GOOSE_CC=clang goose build --simd native examples/moe_fused/main.goose -o /tmp/moe_fused && /tmp/moe_fused --bench
```
