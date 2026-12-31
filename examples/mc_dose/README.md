# Clinical Monte Carlo photon dose transport

## Problem

External-beam radiation therapy treatment planning must compute how megavoltage photons scatter and deposit energy across a patient's 3D CT volume before clinical delivery. Monte Carlo transport is accurate in heterogeneous anatomy such as lung, bone, soft tissue, and tumor boundaries, but it requires simulating tens of millions of photon histories while keeping throughput high enough for clinical planning. In practice, photon transport kernels are also numerically fragile: rounding errors in scattering cosines outside `[-1, 1]` can trigger `sqrt` NaNs during 3D direction rotation, invalid attenuation ratios break Woodcock delta-tracking probabilities, and energy-accounting drift can produce negative local doses or unphysical energy gain during Compton scattering.

This example implements a 16-wide AVX-512 lockstep photon transport engine over a heterogeneous 64x64x64 CT phantom in pure Goose with zero `extern` calls and zero `libm` calls in the hot loop. It combines Woodcock delta-tracking, Klein-Nishina Compton scattering, photoelectric absorption, and disjoint per-worker 3D dose grids with eight zero-axiom AnTT proofs that enforce probability bounds, non-negative dose deposition, scattering cosine clamping, and 3D voxel bounds in IEEE 754 `binary32`.

## Files

- `goose-antt.json`: Verification manifest declaring the source file, spec mount, and eight formal contracts.
- `mc_core.goose`: Verified scalar and 16-wide SIMD photon transport kernels.
- `main.goose`: Full 3D CT voxel Monte Carlo dose engine, benchmark driver, and energy conservation check.
- `specs/`: AnTT domain predicates (`McDoseSpecs`) for attenuation coefficients, photon energy, scattering cosines, and voxel bounds.
- `proofs/`: Zero-axiom AnTT proof files discharging every contract in `goose-antt.json`.

## Verified Contracts

Every contract in `goose-antt.json` is proved in AnTT with zero axioms under IEEE 754 `binary32` semantics and exact integer arithmetic.

| Function | File | Proved property |
| --- | --- | --- |
| `mc_woodcock_prob` | `mc_core.goose` | For finite `0 <= mu_local <= mu_max` with `mu_max` in `[1/1024, 1024]`, the result is finite and lies in `[0, 1]`. |
| `mc_compton_ratio` | `mc_core.goose` | For finite `k` in `[0, 64]` and finite `cos_t` in `[-1, 1]`, the scattered energy ratio is finite and lies in `[0, 1]`. |
| `mc_compton_energy` | `mc_core.goose` | For canonical `binary32` `e` in `[0, 32]` and finite `eps` in `[0, 1]`, the scattered energy is finite and satisfies `0 <= result <= e`. |
| `mc_deposit_energy` | `mc_core.goose` | For canonical `binary32` `e` in `[0, 32]` and finite `e_prime` with `0 <= e_prime <= e`, the deposited energy is finite and satisfies `0 <= result <= e`. |
| `mc_cos_clamp` | `mc_core.goose` | For any finite `c`, the clamped cosine is finite and lies in `[-1, 1]`. |
| `mc_sin2_from_cos` | `mc_core.goose` | For finite `c` in `[-1, 1]`, `1 - c^2` is finite and lies in `[0, 1]`. |
| `mc_voxel_in_bounds` | `mc_core.goose` | If the predicate returns `true`, then `0 <= ix < nx`, `0 <= iy < ny`, and `0 <= iz < nz`. |
| `mc_compton_step16` | `mc_core.goose` | For 16 lanes of valid `e`, `k`, and `cos_t`, all 16 lanes of `result.e_prime` and `result.e_dep` satisfy `0 <= out <= e`, and lanes `l0` and `l15` match the scalar `mc_compton_energy`, `mc_compton_ratio`, and `mc_deposit_energy` models. |

## Benchmark

Measured on an AMD Ryzen 7 9800X3D (8 cores, 16 threads) from `bench/results.csv`, comparing pure Goose (`GOOSE_CC=clang goose build --simd native`) against the AVX-512 C11 baseline (`clang -O3 -march=native -ffp-contract=fast -pthread`). Both runs match on energy conservation (`err_metric = 0.000000000`) and deposited energy fraction (`dep_frac = 0.3689`).

| Implementation | 1 thread | 16 threads | Unit |
| --- | ---: | ---: | --- |
| Goose (`mc_dose`) | 17.800 | 224.100 | M photons/s |
| C11 AVX-512 baseline | 10.500 | 98.200 | M photons/s |

## Commands

Run from the repository root:

```sh
./upstream/goose-antt/bin/goose-antt verify examples/mc_dose --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/mc_dose
./upstream/goose-antt/bin/goose-antt fuzz examples/mc_dose --max-mutants 16
GOOSE_CC=clang goose build --simd native examples/mc_dose/main.goose -o /tmp/mc_dose
/tmp/mc_dose
```
