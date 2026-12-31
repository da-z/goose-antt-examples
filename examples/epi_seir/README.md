# Metapopulation SEIR Epidemic Forecasting (`epi_seir`)

## Problem

Public health forecasters run large ensembles of Susceptible-Exposed-Infectious-Recovered (SEIR) compartmental models to project epidemic trajectories, test vaccination strategies, and quantify parameter uncertainty across thousands of policy scenarios and regions.

In practice, running tens of thousands of year-long daily scenarios is compute-heavy when each step evaluates exponential transition probabilities `1 - exp(-rate * dt)`. Explicit compartmental updates are also numerically fragile: large timesteps or rounding errors can push transition probabilities outside `[0, 1]`, drain a compartment below zero, allow a region to lose more individuals than it holds, or break disease-free equilibrium when infection prevalence is zero.

This pure Goose implementation solves the problem with zero `extern` declarations and zero `libm` calls. It simulates 65,536 scenarios over 365 days (23.92M region-days) using register-resident 16-wide AVX-512 SIMD and monotone Padé(1,1) transition probabilities `(rate * dt) / (1 + rate * dt)`, while eight zero-axiom AnTT contracts prove `[0, 1]` transition probabilities, exact disease-free equilibrium, non-negative bounded compartment flows, monotone susceptible decay and recovered accumulation, and lane-by-lane 16-wide SIMD equivalence.

## Files

- `epi_core.goose` defines the eight contracted scalar and 16-lane SIMD transition probability, force-of-infection, compartment flow, and SEIR update kernels.
- `main.goose` runs the register-resident 16-scenario AVX-512 integrator, a 4,096-scenario × 64-day smoke check, and the `--bench` workload (65,536 scenarios × 365 days).
- `goose-antt.json` declares the package sources, spec mounts, and eight verification contracts.
- `specs/Lib.antt` defines the IEEE 754 binary32 range predicates (`UnitF32`, `ValidRate`, `ValidDt`) and 16-lane equivalence predicates (`AllUnit16`, `AllFlowEq16`).
- `proofs/Lib.antt` proves all eight contracts in AnTT with zero axioms and zero holes.

## Verified Contracts

All eight contracts in `epi_core.goose` are proved in AnTT under exact IEEE 754 binary32 semantics with zero axioms. `UnitF32 x` requires `x` to be finite, lie in `[0, 1]`, and lie on the binary32 rounding grid (`F32InRange 0 1 x`).

| Function | Precondition | Proved Property |
| --- | --- | --- |
| `epi_prob_step` | `rate` in `[0, 32]`, `dt` in `[0, 2]` | Result lies in `[0, 1]` (`UnitF32`), and `val rate = 0` implies `val result = 0`. |
| `epi_foi` | `beta` in `[0, 8]`, `i_frac` in `[0, 1]`, `contact` in `[0, 4]`, `vax_eff` in `[0, 1]` | Result lies in `[0, 32]` (`ValidRate`), and `val i_frac = 0` implies `val result = 0`. |
| `epi_flow` | `comp`, `prob` in `[0, 1]` | Result lies in `[0, 1]` (`UnitF32`) and satisfies `val result <= val comp`. |
| `epi_s_next` | `s`, `new_e`, `vax_flow` in `[0, 1]` | Result lies in `[0, 1]` (`UnitF32`) and satisfies `val result <= val s`. |
| `epi_e_next` | `e`, `new_e`, `new_i` in `[0, 1]` | Result lies in `[0, 1]` (`UnitF32`). |
| `epi_i_next` | `i_cur`, `new_i`, `new_r` in `[0, 1]` | Result lies in `[0, 1]` (`UnitF32`). |
| `epi_r_next` | `r`, `new_r`, `vax_flow` in `[0, 1]` | Result lies in `[0, 1]` (`UnitF32`) and satisfies `val r <= val result`. |
| `epi_flow16` | All 16 lanes of `comp` and `prob` in `[0, 1]` (`AllUnit16`) | All 16 output lanes lie in `[0, 1]`, equal `epi_flow` lane-by-lane, and satisfy `val result[l] <= val comp[l]` (`AllFlowEq16`). |

## Benchmark

Measured on an AMD Ryzen 7 9800X3D (8 cores, 16 threads) from `bench/results.csv` (`wildfire-epi`, `r_sum = 63632.8`, error metric `0.000005100`).

| Kernel | Unit | Goose (1T) | Goose (16T) | C11 (1T) | C11 (16T) |
| --- | --- | ---: | ---: | ---: | ---: |
| `epi_seir` | G reg-days/s | 2.910 | 42.430 | 2.790 | 40.750 |

## Commands

Run these commands from the repository root:

```sh
# Verify all contracts and recheck the proof closure in antt-core
./upstream/goose-antt/bin/goose-antt verify examples/epi_seir --no-cache --core

# Audit FFI boundary (0 externs)
./upstream/goose-antt/bin/goose-antt audit examples/epi_seir

# Run the spec linter, boundary fuzzer, and mutation fuzzer
./upstream/goose-antt/bin/goose-antt fuzz examples/epi_seir --max-mutants 16

# Build and run the smoke check and 16-thread benchmark
GOOSE_CC=clang goose build --simd native examples/epi_seir/main.goose -o /tmp/epi_seir
/tmp/epi_seir
GOOSE_THREADS=16 /tmp/epi_seir --bench
```
