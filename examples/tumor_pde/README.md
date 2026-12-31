# 3D Tumor Microenvironment Reaction-Diffusion PDE

## Problem

Mathematical oncology uses coupled reaction-diffusion PDEs to model avascular tumor growth, oxygen depletion, hypoxia-driven necrosis, and radiotherapy response across 3D tissue volumes. These simulations are computationally demanding because explicit 3D stencils must sweep millions of voxels per timestep under tight parabolic CFL limits, and they are numerically fragile because rounding drift or an invalid diffusion ratio can violate the Discrete Maximum Principle, driving normalized cell density or oxygen concentration outside `[0, 1]` or breaking discrete mass conservation across voxel faces. This pure-Goose implementation solves the problem with zero externs by integrating a coupled 3D Fisher-KPP tumor and oxygen system on a 128×128×128 grid (2,097,152 voxels, 40 steps, 83.9M voxel-steps) with `checkfree` SIMD row kernels and `par for` Z-slice partitioning, while proving the 3D CFL guard, unit-interval invariance, exact IEEE 754 diffusive flux antisymmetry, and 16-voxel SIMD equivalence in zero-axiom AnTT.

## Files

- `goose-antt.json` declares the 8 verification contracts, specification mount, and proof directory.
- `pde_core.goose` implements the verified CFL guard, 3D 7-point diffusion update, pairwise diffusive flux, Fisher-KPP growth term, tumor and oxygen reaction updates, unit clamping, and 16-voxel SIMD diffusion step.
- `main.goose` runs the 3D solver, pure-diffusion mass conservation check, Discrete Maximum Principle check, and `--bench` workload.
- `specs/Lib.antt` defines the binary32 range predicates (`InRange`, `UnitF32`, `ValidCfl`, `ValidRate`, `UnitF32_16`).
- `proofs/` contains the zero-axiom AnTT proof scripts for all 8 contracts.

## Verified Contracts

All 8 contracts in `pde_core.goose` are proved with zero axioms and zero holes against `TumorPdeSpec`.

| Function | Precondition | Proved Property |
| --- | --- | --- |
| `pde_cfl_ok` | `IsFinite r` | `result ≡ true` implies `ValidCfl r` (`r` finite and in `[0, 1/8]`) |
| `pde_diffuse_7pt` | `u0` and 6 neighbors in `[0, 1]`, `r` in `[0, 1/8]` | `result` is finite and in `[0, 1]` (`UnitF32`) |
| `pde_flux` | `ua`, `ub` in `[0, 1]`, `r` in `[0, 1/8]` | `IsFinite result` and exact antisymmetry `val (pde_flux ub ua r) ≡ 0 - val result` |
| `pde_fisher_growth` | `u`, `c` in `[0, 1]`, `rho_dt` in `[0, 1/2]` | `result` is finite and in `[0, 1/2]` |
| `pde_tumor_react` | `u_diff`, `c` in `[0, 1]`, `rho_dt` and `delta_dt` in `[0, 1/2]` | `result` is finite and in `[0, 1]` (`UnitF32`) |
| `pde_oxygen_react` | `c_diff`, `u` in `[0, 1]`, `supply_dt` and `uptake_dt` in `[0, 1/2]` | `result` is finite and in `[0, 1]` (`UnitF32`) |
| `pde_clamp01` | `IsFinite x` | `result` is finite and in `[0, 1]` (`UnitF32`) |
| `pde_diffuse_step16` | `UnitF32_16` on `u0` and 6 neighbor vectors, `r` in `[0, 1/8]` | `UnitF32_16 result` and exact scalar equivalence with `pde_diffuse_7pt` on lanes `l0` and `l15` |

## Benchmark

Latest tracked results from `bench/results.csv` (`checkfree-row`, AMD Ryzen 7 9800X3D, 16 threads for MT):

| Metric | Pure Goose | C11 Baseline (`-O3 -march=native`) |
| --- | --- | --- |
| 1-thread throughput | `1.010 G vox-steps/s` | `1.610 G vox-steps/s` |
| 16-thread throughput | `6.960 G vox-steps/s` | `7.620 G vox-steps/s` |
| Error metric | `0.000000000` | `0.000000000` |
| Diagnostic | `mass=4144.9` | `mass=4144.9` |

## Commands

Run all commands from the repository root:

```sh
# Verify all contracts from a fresh cache and recheck in the proved kernel
./upstream/goose-antt/bin/goose-antt verify examples/tumor_pde --no-cache --core

# Audit the FFI boundary (0 externs)
./upstream/goose-antt/bin/goose-antt audit examples/tumor_pde

# Run the spec linter, boundary fuzzer, and mutation fuzzer
./upstream/goose-antt/bin/goose-antt fuzz examples/tumor_pde --max-mutants 16

# Build and run the smoke test or 16-thread benchmark
GOOSE_CC=clang goose build --simd native examples/tumor_pde/main.goose -o tumor_pde
./tumor_pde
GOOSE_THREADS=16 ./tumor_pde --bench
```
