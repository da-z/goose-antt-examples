# 3D Elastic Seismic Wave Propagation (Virieux FDTD)

## Problem

Earthquake ground-motion modeling, seismic hazard assessment, and subsurface imaging require simulating 3D elastic P-waves and S-waves propagating through heterogeneous rock layers. This is both computationally heavy and numerically fragile because 3D grids hold millions of coupled velocity and stress components updated at every timestep, while violating the Courant-Friedrichs-Lewy (CFL) limit, breaking staggered finite-difference antisymmetry, or allowing absorbing boundaries to amplify waves leads to rapid exponential blowup. This pure-Goose implementation solves the problem with zero externs by running the Virieux (1986) staggered-grid FDTD scheme on a 128×128×64 crustal model across 40 steps (41.94M cell-steps) using `checkfree` 16-wide AVX-512 kernels and `par for` Z-slab partitioning, while proving CFL bounds, exact finite-difference antisymmetry, shear stress symmetry, PML non-amplification, and finite range invariants in zero-axiom AnTT.

## Files

- `goose-antt.json` declares the 8 verification contracts, specification mount, and proof directory.
- `seismic_core.goose` implements the verified CFL guard, staggered finite difference, velocity update, Hooke's law normal and shear stress updates, PML damping, kinetic energy density, and 16-voxel SIMD velocity step.
- `main.goose` runs the 3D staggered-grid simulation, zero-source equilibrium check, kinetic energy diagnostic, and `--bench` workload.
- `specs/Lib.antt` defines the binary32 range predicates (`ValidVel`, `ValidStress`, `ValidDiff`, `ValidModulus`, `ValidDtDx`, `ValidRho`, `ValidDamp`, `ValidVel16`, `ValidStress16`, `VelOut16`).
- `proofs/` contains the zero-axiom AnTT proof scripts for all 8 contracts.

## Verified Contracts

All 8 contracts in `seismic_core.goose` are proved with zero axioms and zero holes against `SeismicFdtdSpec`.

| Function | Precondition | Proved Property |
| --- | --- | --- |
| `seis_cfl_ok` | `dt_dx` in `[0, 1/8]`, `vp_max` in `[0, 16]` | `result ≡ true` implies `val dt_dx * val vp_max ≤ 33/64` |
| `seis_diff_fd` | `f_hi`, `f_lo` in `[-64, 64]` | `result` in `[-128, 128]` and exact antisymmetry `val (seis_diff_fd f_lo f_hi) ≡ 0 - val result` |
| `seis_vel_step` | `v` in `[-64, 64]`, `div_s` in `[-1024, 1024]`, `dt_inv_rho_dx` in `[0, 1/8]` | `result` is finite and in `[-256, 256]` |
| `seis_normal_stress_step` | `s` in `[-1024, 1024]`, diffs in `[-128, 128]`, `lam` and `two_mu` in `[0, 64]`, `dt_dx` in `[0, 1/8]` | `result` is finite and in `[-8192, 8192]` |
| `seis_shear_stress_step` | `s` in `[-1024, 1024]`, `d1` and `d2` in `[-128, 128]`, `mu` in `[0, 64]`, `dt_dx` in `[0, 1/8]` | `result` in `[-4096, 4096]` and exact symmetry `val (seis_shear_stress_step s d2 d1 mu dt_dx) ≡ val result` |
| `seis_pml_damp` | `u` in `[-64, 64]`, `damp` in `[0, 1/2]` | `result` in `[-64, 64]` and non-amplification (`0 ≤ u` implies `0 ≤ result ≤ u`; `u ≤ 0` implies `u ≤ result ≤ 0`) |
| `seis_ke_density` | `vx`, `vy`, `vz` in `[-64, 64]`, `rho` in `[1, 8]` | `result` is finite and in `[0, 65536]` |
| `seis_vel_step16` | `ValidVel16 v`, `ValidStress16 div_s`, `coeff` in `[0, 1/8]` | All 16 output lanes in `[-256, 256]`, with exact scalar equivalence on lanes `l0` and `l15` |

## Benchmark

Latest tracked results from `bench/results.csv` (`full-interior`, AMD Ryzen 7 9800X3D, 16 threads for MT):

| Metric | Pure Goose | C11 Baseline (`-O3 -march=native`) |
| --- | --- | --- |
| 1-thread throughput | `0.260 G cell-steps/s` | `0.660 G cell-steps/s` |
| 16-thread throughput | `2.230 G cell-steps/s` | `2.730 G cell-steps/s` |
| Error metric | `0.000000000` | `0.000000000` |
| Diagnostic | `ke=1.34` | `ke=1.34` |

## Commands

Run all commands from the repository root:

```sh
# Verify all contracts from a fresh cache and recheck in the proved kernel
./upstream/goose-antt/bin/goose-antt verify examples/seismic_fdtd --no-cache --core

# Audit the FFI boundary (0 externs)
./upstream/goose-antt/bin/goose-antt audit examples/seismic_fdtd

# Run the spec linter, boundary fuzzer, and mutation fuzzer
./upstream/goose-antt/bin/goose-antt fuzz examples/seismic_fdtd --max-mutants 16

# Build and run the smoke test or 16-thread benchmark
GOOSE_CC=clang goose build --simd native examples/seismic_fdtd/main.goose -o seismic_fdtd
./seismic_fdtd
GOOSE_THREADS=16 ./seismic_fdtd --bench
```
