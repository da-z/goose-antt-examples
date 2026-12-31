# Verified DeepSeek-V4.1-Flash-1214 Core Primitives & End-to-End GPU Model

`examples/deepseek_v4_core/` formally verifies the eight core mathematical primitives of the **DeepSeek-V4.1-Flash-1214** architecture in AnTT (zero axioms, zero holes, zero `extern` declarations, 8 mechanical non-vacuity witnesses) and imports them directly into the end-to-end GPU model ([`gpu/deepseek_v4_kernels.goose`](../../gpu/deepseek_v4_kernels.goose) + [`gpu/deepseek_v4_gpu.goose`](../../gpu/deepseek_v4_gpu.goose)).

## Verified Contracts (`v4_core.goose`)

All 8 contracts verify in `antt-core --kernel proved` with `spec warnings: 0`:

- `v4_mhc_mix4`: 4-stream Single-Pass **mHC** (Manifold-Constrained Hyper-Connections) convex residual mixing — for doubly-stochastic row weights in `[0, 1/4]` and stream activations in `[-16, 16]`, proved bounded in `[-16, 16]` (prevents residual stream explosion).
- `v4_engram_gate`: **Engram** $O(1)$ n-gram hash memory gated residual `x + gate * mem` — proved bounded in `[-32, 32]` with exact identity when `gate == 0` or `mem == 0`.
- `v4_swa_allowed`: **Sliding Window Attention (SWA)** causal window predicate — proved `result == True` implies both causality (`k_pos <= q_pos`) and window bound (`q_pos - k_pos < win`).
- `v4_softplus_rat`: **`noaux_tc`** rational softplus routing score — strictly positive in `[1/32, 17]` and exact `1.0` at `x == 0`.
- `v4_moe_shared_combine`: **Shared Expert + Top-2 Routed Experts** combination `y_shared + g0 * y0 + g1 * y1` — proved bounded in `[-48, 48]`.
- `v4_kv4_dequant`: **4-bit Shared Global Latent KV** symmetric dequantization `q_c * scale` — proved bounded in `[-8, 8]` with exact zero preservation.
- `v4_dspark_accept`: **DSpark** speculative decoding acceptance ratio `min(1.0, p_target / p_draft)` — proved in `[0, 1]`.
- `v4_engram_gate16`: 16-lane AVX-512 SIMD Engram gated residual matching `v4_engram_gate` across all 16 lanes.

## End-to-End Mini-DeepSeek-V4.1-Flash Benchmarks (RTX 5080, Tiny Shakespeare)

Architecture: 1 Causal Encoder layer (SWA `W=16`) + Single Shared Global Latent KV (`d_c=64`, quantized to 4-bit = `3.0 KB` total for 64 tokens across all decoder layers) + 2 Causal Decoder layers (CSA2) + 4-stream Sinkhorn mHC + `Engram[512, 128]` bigram memory + `1` Shared + `4` Routed Top-2 MoE SwiGLU + DSpark draft head (`1,026,688` params, 18 new GPU shaders, `gpu-check: ok`):

| Implementation (RTX 5080) | Training (1,000 steps = 4.10M tok) | Final Loss | `B=1` Decode (160 tok) |
| --- | ---: | ---: | ---: |
| **PyTorch 2.11.0+cu128 eager** (`gpu/bench_deepseek_v4_pt.py`) | `21,854.9 ms` (`187.4 K tok/s`) | `2.185` | `431.67 ms` (`371 tok/s`) |
| **Goose-Torch GPU Mini-DeepSeek-V4.1-Flash** (4-bit weights + 4-bit Global KV + DSpark `45.3%` top-1 draft hit) | **`4,177.7 ms` (`980.4 K tok/s`) — `5.23×` faster** | **`1.444`** | **`24.63 ms` (`6,495 tok/s`) — `17.53×` faster** |

## Verify & Run

```sh
./upstream/goose-antt/bin/goose-antt verify examples/deepseek_v4_core --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/deepseek_v4_core
./gpu/run_ml_gpu.sh
```
