# 2D Wildfire Spread and PM2.5 Smoke Plume Forecasting

## Problem

Operational fire behavior forecasting, air-quality warning systems, and evacuation planning require coupling surface fire spread with atmospheric PM2.5 smoke plume transport over changing wind, slope, and fuel moisture conditions. These coupled solvers must run rapidly over large terrain grids to deliver timely forecasts, and they are numerically fragile because unguarded explicit advection-diffusion steps oscillate or blow up, non-monotone fuel updates can create fuel out of nothing, and nonzero numerical smoke flux in calm, uniform air creates phantom plumes. This pure-Goose implementation solves the problem with zero externs by coupling Rothermel (1972) surface fire spread with 2D upwind advection-diffusion smoke transport and surface heat balance across a 256×256 grid for 128 steps (8.39M cell-steps) using `checkfree` AVX-512 row kernels and `par for` multi-core execution, while proving moisture damping bounds, monotone fuel consumption, zero-flux calm-air equilibrium, finite concentration and temperature ranges, and 16-lane SIMD fuel-burn equivalence in zero-axiom AnTT.

## Files

- `goose-antt.json` declares the 8 verification contracts, specification mount, and proof directory.
- `wildfire_core.goose` implements the verified CFL guard, Rothermel moisture damping, rate of spread, monotone fuel burn, 1D upwind-diffusive smoke flux, 2D smoke and temperature updates, and 16-cell SIMD fuel burn.
- `main.goose` runs the 64×64 smoke check and the 256×256 `--bench` simulation.
- `specs/Lib.antt` defines the binary32 range and 16-lane predicates (`UnitF32`, `ValidDt`, `ValidWind`, `ValidDiff`, `ValidConc`, `ValidFlux`, `ValidTemp`, `AllUnit16`, `AllRate16`, `AllBurnEq16`).
- `proofs/` contains the zero-axiom AnTT proof scripts for all 8 contracts.

## Verified Contracts

All 8 contracts in `wildfire_core.goose` are proved with zero axioms and zero holes against `WildfireSpreadSpec`.

| Function | Precondition | Proved Property |
| --- | --- | --- |
| `wf_cfl_ok` | `dt` in `[0, 1/4]`, `u_max` and `inv_dx` in `[0, 4]`, `diff` in `[0, 1/2]` | `result` is finite and in `[0, 1]` (`UnitF32`) |
| `wf_moisture_damp` | `r` in `[0, 1]` | `result` is finite and in `[0, 1]` (`UnitF32`) |
| `wf_rothermel_ros` | `ir` in `[0, 16]`, `xi` in `[0, 1]`, `phi_w`, `phi_s`, `inv_rho_q` in `[0, 4]` | `result` in `[0, 1024]` and `val ir ≡ 0` implies `val result ≡ 0` |
| `wf_fuel_burn` | `fuel` in `[0, 1]`, `burn_rate` in `[0, 4]`, `dt` in `[0, 1/4]` | `result` in `[0, 1]` and monotone consumption `val result ≤ val fuel` |
| `wf_smoke_flux` | `c_l`, `c_r` in `[0, 16]`, `wind` in `[-4, 4]`, `diff` in `[0, 1/2]` | `result` in `[-128, 128]` and zero-flux equilibrium (`c_l = c_r` and `wind = 0` implies `result = 0`) |
| `wf_smoke_step` | `c` in `[0, 16]`, four fluxes in `[-128, 128]`, `emit` in `[0, 4]`, `dt_dx` in `[0, 1/4]` | `result` is finite and in `[0, 16]` (`ValidConc`) |
| `wf_temp_step` | `temp` in `[0, 16]`, `burned` in `[0, 1]`, `cool_rate` in `[0, 4]`, `dt` in `[0, 1/4]` | `result` is finite and in `[0, 16]` (`ValidTemp`) |
| `wf_fuel_burn16` | `AllUnit16 fuel`, `AllRate16 burn_rate` (lanes in `[0, 4]`), `dt` in `[0, 1/4]` | `AllUnit16 result` and `AllBurnEq16` (all 16 lanes equal `wf_fuel_burn` and satisfy `result ≤ fuel`) |

## Benchmark

Latest tracked results from `bench/results.csv` (`wildfire-epi`, AMD Ryzen 7 9800X3D, 16 threads for MT):

| Metric | Pure Goose | C11 Baseline (`-O3 -march=native`) |
| --- | --- | --- |
| 1-thread throughput | `1.330 G cell-steps/s` | `1.290 G cell-steps/s` |
| 16-thread throughput | `7.940 G cell-steps/s` | `6.310 G cell-steps/s` |
| Error metric | `0.000000000` | `0.000000000` |
| Diagnostic | `smoke=4884.8` | `smoke=4884.8` |

## Commands

Run all commands from the repository root:

```sh
# Verify all contracts from a fresh cache and recheck in the proved kernel
./upstream/goose-antt/bin/goose-antt verify examples/wildfire_spread --no-cache --core

# Audit the FFI boundary (0 externs)
./upstream/goose-antt/bin/goose-antt audit examples/wildfire_spread

# Run the spec linter, boundary fuzzer, and mutation fuzzer
./upstream/goose-antt/bin/goose-antt fuzz examples/wildfire_spread --max-mutants 16

# Build and run the smoke test or 16-thread benchmark
GOOSE_CC=clang goose build --simd native examples/wildfire_spread/main.goose -o wildfire_spread
./wildfire_spread
GOOSE_THREADS=16 ./wildfire_spread --bench
```
