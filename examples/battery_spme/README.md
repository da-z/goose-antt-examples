# Lithium-Ion Battery SPMe Simulator

## Problem

Battery management systems, cell designers, and fast-charging controllers need to predict terminal voltage and internal lithium concentration inside lithium-ion cells in real time. Full porous-electrode PDE models are too slow for embedded control or large parameter sweeps, so engineers use the Single Particle Model with Electrolyte (SPMe), which tracks radial solid-phase Fickian diffusion and Butler-Volmer electrode kinetics across representative particles.

In practice, explicit radial diffusion solvers are both compute-heavy across large heterogeneous particle populations and numerically fragile. If solid-phase stoichiometry drifts to `0` or `1`, the exchange current density `j_0 = sqrt(c_s * (1 - c_s) * c_e)` hits square-root and logarithm singularities. Violating the radial diffusion CFL limit causes oscillations, and non-antisymmetric inter-shell flux arithmetic leaks lithium mass over hundreds of charge steps.

This pure Goose implementation solves the problem with zero `extern` declarations and zero `libm` calls in the hot loop. It integrates 262,144 heterogeneous particles across 16 radial shells over 256 fast-charge timesteps using register-resident 16-wide AVX-512 SIMD and a 2-step Newton-Raphson bit-cast square root, while eight zero-axiom AnTT contracts prove stoichiometry bounds, strictly positive `j_0^2`, exact IEEE 754 antisymmetric fluxes, open-circuit voltage bounds, and CFL stability.

## Files

- `batt_core.goose` defines the eight contracted scalar and 16-lane SIMD electrochemical kernels.
- `main.goose` runs the 16-shell AVX-512 particle simulator, a zero-current lithium conservation check, an `f64` reference check across 256 particles, and the `--bench` workload.
- `goose-antt.json` declares the package sources, spec mounts, native extensions (`nat`), and eight verification contracts.
- `specs/Lib.antt` defines the IEEE 754 binary32 range predicates for stoichiometry, electrolyte concentration, overpotential, conductance, flux, and 16-lane packs.
- `proofs/Lib.antt` proves all eight contracts in AnTT with zero axioms and zero holes.

## Verified Contracts

All eight contracts in `batt_core.goose` are proved in AnTT under exact IEEE 754 binary32 semantics with zero axioms. `InRange lo hi x` requires `x` to be finite, lie in `[lo, hi]`, and lie on the binary32 rounding grid.

| Function | Precondition | Proved Property |
| --- | --- | --- |
| `batt_stoich_clamp` | `x` in `[-64, 64]` | Result lies in `[1/64, 63/64]` (`ValidStoich`). |
| `batt_j0_sq` | `c_s` in `[1/64, 63/64]`, `c_e` in `[1/4, 4]` | Result lies in `[1/512, 2]`. |
| `batt_bv_sinh_poly` | `u` in `[-2, 2]` | Result lies in `[-16, 16]` and satisfies exact odd symmetry `val (batt_bv_sinh_poly (-u)) = -val result`. |
| `batt_radial_flux` | `c_i`, `c_j` in `[1/64, 63/64]`, `area_d` in `[0, 16]` | Result lies in `[-32, 32]` and satisfies exact antisymmetry `val (batt_radial_flux c_j c_i area_d) = -val result`. |
| `batt_shell_update` | `c` in `[1/64, 63/64]`, `f_in`, `f_out` in `[-32, 32]`, `dt_inv_v` in `[0, 1/2]` | Result lies in `[1/64, 63/64]` (`ValidStoich`). |
| `batt_ocv_poly` | `x` in `[1/64, 63/64]` | Result lies in `[3, 9/2]`. |
| `batt_cfl_ok` | `dt` in `[0, 1]`, `d_s` in `[0, 1]`, `inv_dr2` in `[0, 16]` | When result is `true`, `val dt * val d_s * val inv_dr2 <= 17/64`. |
| `batt_j0_sq16` | All 16 lanes of `c_s` in `[1/64, 63/64]` and `c_e` in `[1/4, 4]` | All 16 output lanes lie in `[1/512, 2]`, and lanes `l0` and `l15` equal `batt_j0_sq` on the corresponding input lanes. |

## Benchmark

Measured on an AMD Ryzen 7 9800X3D (8 cores, 16 threads) from `bench/results.csv` (`baseline`, `v_avg = 3.7595`, error metric `0.000004700`).

| Kernel | Unit | Goose (1T) | Goose (16T) | C11 (1T) | C11 (16T) |
| --- | --- | ---: | ---: | ---: | ---: |
| `battery_spme` | G shell-steps/s | 19.500 | 225.720 | 17.090 | 143.350 |

## Commands

Run these commands from the repository root:

```sh
# Verify all contracts and recheck the proof closure in antt-core
./upstream/goose-antt/bin/goose-antt verify examples/battery_spme --no-cache --core

# Audit FFI boundary (0 externs)
./upstream/goose-antt/bin/goose-antt audit examples/battery_spme

# Run the spec linter, boundary fuzzer, and mutation fuzzer
./upstream/goose-antt/bin/goose-antt fuzz examples/battery_spme --max-mutants 16

# Build and run the smoke check and 16-thread benchmark
GOOSE_CC=clang goose build --simd native examples/battery_spme/main.goose -o /tmp/battery_spme
/tmp/battery_spme
GOOSE_THREADS=16 /tmp/battery_spme --bench
```
