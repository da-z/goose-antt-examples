# 3D Monodomain Cardiac Electrophysiology

## Problem

Computational cardiology models simulate electrical action-potential waves propagating through 3D heart muscle tissue to study arrhythmias, spiral wave breakup, and defibrillation protocols. Using the Aliev-Panfilov (1996) monodomain reaction-diffusion equations on a 3D ventricular slab requires updating millions of anisotropic tissue voxels across many small timesteps.

In practice, 3D explicit monodomain solvers are bandwidth- and compute-intensive and can break down numerically. Exceeding the 3D 7-point diffusion CFL bound destabilizes the wave front, floating-point asymmetry in gap-junction diffusive fluxes violates discrete transmembrane charge conservation, division by `u + 0.25` in the recovery rate can introduce poles if `u` leaves `[0, 1]`, and drift in the resting excitability term can trigger spurious depolarizations in resting tissue.

This pure Goose implementation solves the problem with zero `extern` declarations and zero `libm` calls in the hot loop. It simulates a 128 × 128 × 64 ventricular slab (1,048,576 voxels over 64 steps) using 16-wide AVX-512 SIMD, 2-strip Montgomery batch inversion for the recovery rate, and `par for` Z-slab partitioning, while eight zero-axiom AnTT contracts prove CFL stability, exact IEEE 754 flux antisymmetry, resting-state equilibrium at `u = 0`, pole-free recovery rates, and invariant bounds for both transmembrane potential and the recovery gate.

## Files

- `cardiac_core.goose` defines the eight contracted scalar and 16-lane SIMD diffusion and Aliev-Panfilov kernels.
- `main.goose` runs the 3D monodomain solver, a resting-myocardium equilibrium check, and the `--bench` workload.
- `goose-antt.json` declares the package sources, spec mounts, native extensions (`nat`), and eight verification contracts.
- `specs/Lib.antt` defines the IEEE 754 binary32 range predicates for transmembrane potential, recovery gate, model parameters, conductance, current, timestep, and 16-lane packs.
- `proofs/Lib.antt` proves all eight contracts in AnTT with zero axioms and zero holes.

## Verified Contracts

All eight contracts in `cardiac_core.goose` are proved in AnTT under exact IEEE 754 binary32 semantics with zero axioms. `InRange lo hi x` requires `x` to be finite, lie in `[lo, hi]`, and lie on the binary32 rounding grid.

| Function | Precondition | Proved Property |
| --- | --- | --- |
| `card_cfl_ok` | `dt` in `[0, 1/8]`, `d_sum` in `[0, 16]` | When result is `true`, `val dt * val d_sum <= 9/64`. |
| `card_diff_flux` | `u_i`, `u_j` in `[0, 1]`, `d_ij` in `[0, 4]` | Result lies in `[-4, 4]` and satisfies exact antisymmetry `val (card_diff_flux u_j u_i d_ij) = -val result`. |
| `card_clamp01` | `u` in `[-64, 64]` | Result lies in `[0, 1]` (`UnitU`). |
| `card_ap_react` | `u` in `[0, 1]`, `v` in `[0, 4]`, `k` in `[0, 16]`, `a` in `[0, 1/2]` | Result lies in `[-64, 64]` (`ValidCurr`), and `val u = 0` implies `val result = 0`. |
| `card_eps_rate` | `u` in `[0, 1]`, `v` in `[0, 4]` | Result lies in `[1/64, 8]`. |
| `card_u_step` | `u` in `[0, 1]`, `lap`, `react` in `[-64, 64]`, `dt` in `[0, 1/8]` | Result lies in `[0, 1]` (`UnitU`). |
| `card_v_step` | `v` in `[0, 4]`, `u` in `[0, 1]`, `eps` in `[1/64, 8]`, `k` in `[0, 16]`, `a` in `[0, 1/2]`, `dt` in `[0, 1/8]` | Result lies in `[0, 4]` (`ValidGate`). |
| `card_u_step16` | All 16 lanes of `u` in `[0, 1]` and `lap`, `react` in `[-64, 64]`, `dt` in `[0, 1/8]` | All 16 output lanes lie in `[0, 1]` (`UnitU16`), and lanes `l0` and `l15` equal `card_u_step` on the corresponding input lanes. |

## Benchmark

Measured on an AMD Ryzen 7 9800X3D (8 cores, 16 threads) from `bench/results.csv` (`row-mont2`, `u_sum = 54315.5`, error metric `0.000000000`).

| Kernel | Unit | Goose (1T) | Goose (16T) | C11 (1T) | C11 (16T) |
| --- | --- | ---: | ---: | ---: | ---: |
| `cardiac_mono` | G vox-steps/s | 1.380 | 13.130 | 3.150 | 20.810 |

## Commands

Run these commands from the repository root:

```sh
# Verify all contracts and recheck the proof closure in antt-core
./upstream/goose-antt/bin/goose-antt verify examples/cardiac_mono --no-cache --core

# Audit FFI boundary (0 externs)
./upstream/goose-antt/bin/goose-antt audit examples/cardiac_mono

# Run the spec linter, boundary fuzzer, and mutation fuzzer
./upstream/goose-antt/bin/goose-antt fuzz examples/cardiac_mono --max-mutants 16

# Build and run the smoke check and 16-thread benchmark
GOOSE_CC=clang goose build --simd native examples/cardiac_mono/main.goose -o /tmp/cardiac_mono
/tmp/cardiac_mono
GOOSE_THREADS=16 /tmp/cardiac_mono --bench
```
