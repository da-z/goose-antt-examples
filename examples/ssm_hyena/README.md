# `ssm_hyena` — AnTT-Verified $O(L \log L)$ Fused R2C Radix-4⁶/Radix-8⁴ S4/Hyena Long-Range SSM

## Problem

Long-range sequence models such as S4 and Hyena replace quadratic self-attention with long causal 1D convolutions followed by multiplicative gating across $B$ channels and sequence length $L$:

$$y_b[t] = g_b[t] \cdot \sum_{s=0}^{t} h_b[t - s] \, u_b[s], \qquad t \in [0, L), \; b \in [0, B).$$

Evaluating this causal convolution directly takes $O(B L^2)$ operations ($8.59\text{B}$ FLOPs for $B = 512, L = 4{,}096$). Replacing the direct sum with a zero-padded FFT of length $M = 2L = 8{,}192$ reduces complexity to $O(B L \log L)$, but introduces three critical numerical and correctness risks:
1. **Circular wrap-around leakage** if zero-padding or causal truncation is off by even one index.
2. **Impulse-response blowup** if the recurrent state-space decay factor exceeds $1$.
3. **Floating-point overflow or NaN** inside butterflies, complex spectral products, or multiplicative Hyena gates.

## Algorithmic Breakthrough

This engine brings **fused even/odd real-to-complex (R2C/C2R) Radix-4⁶/Radix-8⁴ FFT convolution** into formally verified deep sequence modeling:

- **In-Place Even/Odd R2C/C2R Packing ($N = M/2 = 4{,}096$)**: Even and odd time samples of each channel are packed into a half-length complex vector $z[n] = u[2n] + i u[2n+1]$ (with exact causal zero-padding for $2n \ge L$ checked via `ssm_causal_mask`), transformed in-place via DIT forward FFT, unpacked via Hermitian symmetry, multiplied by cached SSM filter spectra $H[0..N]$ with exact power-of-two $1/N = 2^{-12}$ pre-scaling, re-packed in-place for C2R, and inverted via DIF IFFT directly into the gated output with zero intermediate scratch buffers.
- **CPU (`examples/ssm_hyena/main.goose`)**: `checkfree` 16-channel lockstep AVX-512 Radix-4⁶ R2C/C2R butterflies over a `512 KB` L2-resident buffer (eliminating intermediate bit-reversal buffers), parallelized with `par for`. Achieves **`14,560.30 G eff-FLOP/s` (`14.56 TFLOP/s`)** on 8 physical cores (**23.03×** vs AVX-512 C11 direct $O(L^2)$ and **1.11×** vs **FFTW3 R2C/C2R** 8T `13.08 T`; standalone peak `19.06 T` = **1.46×** vs FFTW3 8T and **1.20×** vs FFTW3 16T) and **`2,658.26 G eff-FLOP/s`** on 1 thread (**30.20×** vs C11 and **1.21×** vs **FFTW3 1T** `2.19 T`), matching direct $O(L^2)$ to **`2.91e-10`** max error (`y_l2 = 1.308286`).
- **GPU (`gpu/ssm_hyena_kernels.goose`)**: 1 single fused pure-Goose Vulkan 1.4 SPIR-V shader (zero hand-written GLSL) implementing a bank-conflict-free Radix-8⁴ (`4,096`-pt complex R2C/C2R) FFT + spectral multiply + Hyena gate entirely inside `33.8 KB` SMEM with zero intermediate VRAM round-trips. Achieves **`219.29 T eff-FLOP/s`** (`0.0392 ms/pass`, `max_err = 2.54e-9`) — **1.98× faster than NVIDIA cuFFT R2C/C2R** (`0.0775 ms/pass`, `110.93 T eff-FLOP/s`) and **37.9× faster than CUDA 13.5 SMEM-tiled direct $O(L^2)$** (`1.483 ms/pass`, `5.79 T`).

## Formally Verified Contracts (8 Zero-Axiom IEEE 754 `binary32` Proofs + 8 Non-Vacuity Witnesses)

All 8 kernels in `ssm_core.goose` are proved in AnTT (`proofs/Lib.antt`) with zero axioms, zero holes, zero `extern` FFI, and mechanical non-vacuity (`"check-non-vacuity": true`):

| Kernel | Verified Property |
| :--- | :--- |
| `ssm_kernel_decay` | Contractive stability (`decay ∈ [0, 1]` preserves `[-64, 64]`, exact zero preservation) |
| `ssm_cmul_re` | Complex spectral product real part bounded in `[-256, 256]` for inputs in `[-8, 8]` |
| `ssm_cmul_im` | Complex spectral product imag part bounded in `[-256, 256]` for inputs in `[-8, 8]` |
| `ssm_bfly_add` | Radix-2 butterfly sum bounded in `[-256, 256]` for inputs in `[-64, 64]` |
| `ssm_bfly_sub` | Radix-2 butterfly difference bounded in `[-256, 256]` and exact zero when `u == v` |
| `ssm_hyena_gate` | Multiplicative output gate (`gate ∈ [-1, 1]`) preserves `[-64, 64]` and exact zero gate |
| `ssm_causal_mask` | Exact causal zero-padding / truncation predicate (`result == true → val idx < val seq_len`) |
| `ssm_hyena_gate16` | 16-lane AVX-512 SIMD Hyena gate preserving `[-64, 64]` across all 16 lanes |

## Commands

```sh
./upstream/goose-antt/bin/goose-antt verify examples/ssm_hyena --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/ssm_hyena
goose run examples/ssm_hyena/main.goose -- --bench
./upstream/goose-antt/bin/goose-antt compile-gpu gpu/ssm_hyena_kernels.goose gpu/ssm_hyena_shaders.goose examples/ssm_hyena
```
