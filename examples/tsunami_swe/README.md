# 2D Nonlinear Shallow-Water Equations (Tsunami Early Warning)

## Problem

Tsunami early warning, coastal inundation forecasting, and flood modeling require simulating surface waves traveling over uneven seafloors and surging onto dry beaches. In practice, shallow-water solvers are numerically fragile at wet-dry shorelines where dividing momentum by near-zero depth produces `NaN` or unbounded velocities, where unguarded updates create negative water depths, and where poorly balanced bathymetry terms generate spurious waves on a flat ocean at rest. They also demand high throughput to complete forecasts faster than real time. This pure-Goose implementation solves the problem with zero externs by combining Audusse et al. (2004) hydrostatic depth reconstruction, Kurganov-Petrova (2007) velocity desingularization, and Rusanov finite-volume fluxes on a 512×512 coastal grid across 128 steps (33.55M cell-steps) using `checkfree` 16-wide AVX-512 kernels, bit-cast reciprocal square roots, and `par for` partitioning, with depth non-negativity, dry-bed safety, lake-at-rest well-balancing, and CFL stability proved in zero-axiom AnTT.

## Files

- `goose-antt.json` declares the 8 verification contracts, specification mount, and proof directory.
- `swe_core.goose` implements the verified bathymetry interface elevation, hydrostatic depth reconstruction, desingularized velocity, Rusanov mass and momentum fluxes, conservative depth update, CFL guard, and 16-cell SIMD reconstruction.
- `main.goose` runs the 2D tsunami simulation, Audusse lake-at-rest well-balancing test, volume conservation check, and `--bench` workload.
- `specs/Lib.antt` defines the binary32 range and lane predicates (`ValidDepth`, `ValidBathy`, `ValidVel`, `ValidSpeed`, `ValidMomentum`, `ValidFlux`, `ValidDepth16`, `ValidBathy16`, `Le16`).
- `proofs/` contains the zero-axiom AnTT proof scripts for all 8 contracts.

## Verified Contracts

All 8 contracts in `swe_core.goose` are proved with zero axioms and zero holes against `TsunamiSweSpec`.

| Function | Precondition | Proved Property |
| --- | --- | --- |
| `swe_z_star` | `z_l`, `z_r` in `[-64, 64]` | `result` in `[-64, 64]`, `z_l ≤ result`, `z_r ≤ result`, and symmetry `val (swe_z_star z_r z_l) ≡ val result` |
| `swe_h_recon` | `h` in `[0, 64]`, `z` and `z_star` in `[-64, 64]`, `z ≤ z_star` | `result` in `[0, 64]` and `result ≤ h` |
| `swe_desing_vel` | `hu` in `[-2048, 2048]`, `h` in `[0, 64]` | `result` in `[-262144, 262144]` and dry-bed safety (`val h ≡ 0` implies `val result ≡ 0`) |
| `swe_rusanov_h_flux` | `h_l`, `h_r` in `[0, 64]`, `u_l`, `u_r` in `[-32, 32]`, `s_max` in `[0, 64]` | `result` in `[-4096, 4096]` and lake-at-rest well-balancing (`u_l = 0`, `u_r = 0`, `h_l = h_r` implies `result = 0`) |
| `swe_rusanov_hu_flux` | `h_l`, `h_r` in `[0, 64]`, `u_l`, `u_r` in `[-32, 32]`, `s_max` in `[0, 64]` | `result` is finite and in `[-262144, 262144]` |
| `swe_depth_update` | `h` in `[0, 64]`, four fluxes in `[-4096, 4096]`, `dt_dx` in `[0, 1/16]` | `result` is finite and in `[0, 2048]` |
| `swe_cfl_ok` | `dt` in `[0, 1]`, `inv_dx` in `[0, 1]`, `s_max` in `[0, 64]` | `result ≡ true` implies `val dt * val inv_dx * val s_max ≤ 33/64` |
| `swe_h_recon16` | `ValidDepth16 h`, `ValidBathy16 z`, `ValidBathy16 z_star`, `Le16 z z_star` | `ValidDepth16 result`, `Le16 result h`, and exact scalar equivalence on lanes `l0` and `l15` |

## Benchmark

Latest tracked results from `bench/results.csv` (`mont4-nr1`, AMD Ryzen 7 9800X3D, 16 threads for MT):

| Metric | Pure Goose | C11 Baseline (`-O3 -march=native`) |
| --- | --- | --- |
| 1-thread throughput | `0.490 G cell-steps/s` | `0.620 G cell-steps/s` |
| 16-thread throughput | `2.890 G cell-steps/s` | `4.290 G cell-steps/s` |
| Error metric | `0.000000000` | `0.000000000` |
| Diagnostic | `vol=1851345.9` | `vol=1851345.9` |

## Commands

Run all commands from the repository root:

```sh
# Verify all contracts from a fresh cache and recheck in the proved kernel
./upstream/goose-antt/bin/goose-antt verify examples/tsunami_swe --no-cache --core

# Audit the FFI boundary (0 externs)
./upstream/goose-antt/bin/goose-antt audit examples/tsunami_swe

# Run the spec linter, boundary fuzzer, and mutation fuzzer
./upstream/goose-antt/bin/goose-antt fuzz examples/tsunami_swe --max-mutants 16

# Build and run the smoke test or 16-thread benchmark
GOOSE_CC=clang goose build --simd native examples/tsunami_swe/main.goose -o tsunami_swe
./tsunami_swe
GOOSE_THREADS=16 ./tsunami_swe --bench
```
