# Hodgkin-Huxley Spiking Neural Network (`hodgkin_huxley`)

## Problem

Computational neuroscience and neuromorphic modeling use the Hodgkin-Huxley (1952) conductance-based neuron model to simulate action potentials and sodium, potassium, and leak ion-channel dynamics across large spiking networks.

In practice, simulating large Hodgkin-Huxley populations is both compute-heavy and numerically fragile. Naive integrators spend most of their time evaluating six transcendental `exp` rate functions and multiple divisions per neuron per timestep. At the physiological voltages `-40 mV` and `-55 mV`, the rate formula `x / (exp(x / y) - 1)` hits a `0 / 0` removable singularity. Under finite-precision `f32` arithmetic, Rush-Larsen gating updates can drift outside `[0, 1]` or membrane voltage can leave the physiological reversal envelope `[-77, +50] mV`, causing NaNs or runaway conductances.

This pure Goose implementation solves the problem with zero `extern` declarations and zero `exp` calls in the hot loop. It simulates 16 neurons per AVX-512 register in Structure-of-Arrays layout using shared-denominator Triple-Padé Rush-Larsen transfer functions at `dt = 0.025 ms`, 2-pack interleaved Montgomery batch inversion (1 `vdivps` per 16 neurons), and a degree-5 Chebyshev voltage decay approximation. Fourteen zero-axiom AnTT contracts prove singularity-free `vtrap_patch`, reciprocal accuracy within `2^-20` for Montgomery batch inversion, unclamped `[0, 1]` invariance for scalar and 16-lane gating updates, and `[-77, +50] mV` voltage bounds.

## Files

- `hh_core.goose` defines the 14 contracted scalar and 16-lane SIMD rate, Montgomery batch inversion, Rush-Larsen gating, and membrane voltage kernels.
- `main.goose` runs the 16-wide AVX-512 spiking network simulator, a `--trace <file.ppm>` voltage waveform renderer, and the `--bench` workload (exact 245,760 spikes).
- `goose-antt.json` declares the package sources, spec mounts, native extensions (`nat`), and 14 verification contracts.
- `specs/Lib.antt` defines the IEEE 754 binary32 predicates for unit gating variables, reversal-potential voltage bounds (`[-77, +50]` mV), conductances, rates, Montgomery reciprocal accuracy, and 16-lane packs.
- `proofs/Lib.antt` proves all 14 contracts in AnTT with zero axioms and zero holes.

## Verified Contracts

All 14 contracts in `hh_core.goose` are proved in AnTT under exact IEEE 754 binary32 semantics with zero axioms. `InUnitF32 x` means `x` is a finite binary32 float in `[0, 1]`, and `InHHVolt x` means `x` is a finite binary32 float in `[-77, 50]`.

| Function | Precondition | Proved Property |
| --- | --- | --- |
| `vtrap_patch` | `VtrapPre x y exp_xy` (`x` in `[-128, 128]`, `y` in `[1, 32]`, `exp_xy` in `[0, 500000]` separated from `1` by at least `2^-16` outside `\|x\| < 1/1024`) | Result is finite and at least `1 / 1000000000` (`PosFiniteRate`). |
| `hh_gate_inf` | `alpha`, `beta` in `[0, 128]` on binary32 grid with `alpha + beta >= 1/1024` (`SafeRates`) | Result lies in `[0, 1]` (`InUnitF32`) with zero clamping. |
| `hh_batch_inv3` | `a`, `b`, `c` in `[1/32, 32]` on binary32 grid (`SafePosRate`) | Each output reciprocal lies in `[1/64, 64]` and satisfies `x * r` in `[1 - 2^-20, 1 + 2^-20]` (`ApproxInv`). |
| `hh_batch_inv4` | `a`, `b`, `c`, `d` in `[1/4, 160]` on binary32 grid (`SafeConductanceTot`) | Each output reciprocal lies in `[1/512, 8]` and satisfies `x * r` in `[1 - 2^-20, 1 + 2^-20]` (`ApproxInvGt`). |
| `gate_step_fused` | `g` in `[0, 1]`, `decay >= 0`, `bias >= 0`, `decay + bias <= 1` (`ValidFusedGate`) | Result lies in `[0, 1]` (`InUnitF32`) with zero clamping. |
| `gate_step_rat` | `g` in `[0, 1]`, `p_d`, `p_b` in `[0, 64]`, `inv_q` in `[0, 8]`, `(p_d + p_b) * inv_q <= 65535/65536` (`ValidRatGate`) | Result lies in `[0, 1]` (`InUnitF32`) with zero clamping. |
| `gate_step_fused16` | All 16 lanes satisfy `InUnitF32` and `ValidFusedGate` | All 16 output lanes lie in `[0, 1]` (`InUnitF32x16`). |
| `exp_poly3_decay` | `x` in `[-1/4, 0]` on binary32 grid (`SmallDecayArg`) | Result lies in `[0, 1]` (`InUnitF32`). |
| `gate_step_scalar` | `g`, `g_inf`, `decay` in `[0, 1]` (`InUnitF32`) | Result lies in `[0, 1]` (`InUnitF32`) with zero clamping. |
| `gate_step16` | All 16 lanes of `g`, `g_inf`, `decay` in `[0, 1]` (`InUnitF32x16`) | All 16 output lanes lie in `[0, 1]` (`InUnitF32x16`). |
| `hh_v_inf` | `g_na_eff`, `g_k_eff` in `[0, 256]`, `g_l` in `[1/16, 16]` (`SafeConductances`) | Result is a finite binary32 float in `[-78, 51]`. |
| `hh_v_inf_ext` | `SafeConductances` and `i_ext` in `[-256, 256]` (`SafeCurrent`) | Result lies in `[-77, 50]` (`InHHVolt`). |
| `voltage_step_scalar` | `v`, `v_inf` in `[-77, 50]` (`InHHVolt`), `decay` in `[0, 1]` (`InUnitF32`) | Result lies in `[-77, 50]` (`InHHVolt`). |
| `voltage_step16` | All 16 lanes of `v`, `v_inf` in `[-77, 50]` (`InHHVolt16`) and `decay` in `[0, 1]` (`InUnitF32x16`) | All 16 output lanes lie in `[-77, 50]` (`InHHVolt16`). |

## Benchmark

Measured on an AMD Ryzen 7 9800X3D (8 cores, 16 threads) from `bench/results.csv` (`baseline`, `spikes = 245760`, error metric `0.000000000`).

| Kernel | Unit | Goose (1T) | Goose (16T) | C11 (1T) | C11 (16T) |
| --- | --- | ---: | ---: | ---: | ---: |
| `hodgkin_huxley` | M neuron-steps/s | 1829.100 | 13903.600 | 1710.900 | 11788.300 |

## Commands

Run these commands from the repository root:

```sh
# Verify all contracts and recheck the proof closure in antt-core
./upstream/goose-antt/bin/goose-antt verify examples/hodgkin_huxley --no-cache --core

# Audit FFI boundary (0 externs)
./upstream/goose-antt/bin/goose-antt audit examples/hodgkin_huxley

# Run the spec linter, boundary fuzzer, and mutation fuzzer
./upstream/goose-antt/bin/goose-antt fuzz examples/hodgkin_huxley --max-mutants 16

# Build and run the smoke check, 16-thread benchmark, or waveform trace
GOOSE_CC=clang goose build --simd native examples/hodgkin_huxley/main.goose -o /tmp/hodgkin_huxley
/tmp/hodgkin_huxley
GOOSE_THREADS=16 /tmp/hodgkin_huxley --bench
/tmp/hodgkin_huxley --trace /tmp/hh_trace.ppm
```
