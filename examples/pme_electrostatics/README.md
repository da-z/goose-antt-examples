# Biomolecular PME short-range electrostatics and Lennard-Jones

## Problem

Biomolecular simulations for protein folding and structure-based drug discovery spend most of their compute time evaluating short-range Particle Mesh Ewald (PME) electrostatic forces and Lennard-Jones van der Waals forces across millions of interacting atom pairs. Computing `erfc(alpha * r)`, `exp(-alpha^2 * r^2)`, and inverse-distance powers for every pair is expensive, so production engines replace standard `libm` calls with fast rational approximations and SIMD vectorization. Those approximations are numerically fragile: poorly bounded polynomials or unguarded cutoffs can overflow, break force continuity at the cutoff radius, or violate Newton's third law (`F(-dr) = -F(dr)`), injecting spurious momentum into the simulation.

This example implements a 2-pack interleaved 16-wide AVX-512 real-space PME electrostatic and GROMACS/Amber `C12`/`C6` Lennard-Jones engine with `par for` multi-core batching in pure Goose with zero `extern` calls and zero `libm` calls in the hot loop. It combines Abramowitz and Stegun 7.1.26 `erfcx` damping, bit-cast reciprocal square root, range-reduced `exp(-x^2)`, and 2-way Montgomery batch inversion with eight zero-axiom AnTT proofs guaranteeing finite bounded coefficients, exact zeroing past the cutoff, exact IEEE 754 Newton's third law antisymmetry, and 16-lane SIMD equivalence.

## Files

- `goose-antt.json`: Verification manifest declaring the source file, spec mount, and eight formal contracts.
- `pme_core.goose`: Verified scalar and 16-wide SIMD Ewald damping, electrostatic, Lennard-Jones, cutoff, and pair-force kernels.
- `main.goose`: Full 2-pack interleaved AVX-512 PME nonbonded force engine and benchmark driver.
- `specs/`: AnTT domain predicates (`PmeSpecs`) for rational ranges, damping factors, force coefficients, and 16-lane lifted bounds.
- `proofs/`: Zero-axiom AnTT proof files discharging every contract in `goose-antt.json`.

## Verified Contracts

Every contract in `goose-antt.json` is proved in AnTT with zero axioms under IEEE 754 `binary32` semantics.

| Function | File | Proved property |
| --- | --- | --- |
| `pme_as_t` | `pme_core.goose` | For finite `x` in `[0, 2^100]`, the Abramowitz and Stegun rational parameter `t` is finite and lies in `[0, 1]`. |
| `pme_erfcx_poly` | `pme_core.goose` | For finite `t` in `[0, 1]`, the `erfcx` polynomial output is finite and lies in `[-8, 8]`. |
| `pme_damping` | `pme_core.goose` | For finite `ex2` in `[0, 1]`, `erfcx` in `[0, 2]`, and `x` in `[0, 4]`, the Ewald force damping factor is finite and lies in `[0, 16]`. |
| `pme_elec_coeff` | `pme_core.goose` | For finite `qq` in `[-4, 4]`, `g` in `[0, 16]`, `inv_r` in `[0, 8]`, and `inv_r2` in `[0, 64]`, the electrostatic radial coefficient is finite and lies in `[-32768, 32768]`. |
| `pme_lj_coeff` | `pme_core.goose` | For finite `c12`, `c6`, and `inv_r2` in `[0, 16]`, the Lennard-Jones radial coefficient is finite and lies in `[-2^32, 2^32]`. |
| `pme_cutoff_mask` | `pme_core.goose` | For finite `r2`, `rc2`, and `s` in `[-32768, 32768]`, the masked coefficient stays in `[-32768, 32768]` and equals exact `0` whenever `r2 >= rc2`. |
| `pme_pair_force` | `pme_core.goose` | For finite displacements `dx, dy, dz` in `[-4, 4]` and `s` in `[-32768, 32768]`, all three force components lie in `[-131072, 131072]` and satisfy exact IEEE 754 Newton's third law `F(-dr) = -F(dr)` on every axis. |
| `pme_elec_step16` | `pme_core.goose` | For 16 lanes of valid `qq`, `g`, `inv_r`, and `inv_r2`, all 16 output lanes lie in `[-32768, 32768]`, and lanes `l0` and `l15` match the scalar `pme_elec_coeff` model. |

## Benchmark

Measured on an AMD Ryzen 7 9800X3D (8 cores, 16 threads) from `bench/results.csv`, comparing pure Goose (`GOOSE_CC=clang goose build --simd native`) against the AVX-512 C11 baseline (`clang -O3 -march=native -ffp-contract=fast -pthread`). Both runs produce the same checksum (`sum = 1006358336.0`) with `err_metric = 0.000037600` relative to the `libm` reference.

| Implementation | 1 thread | 16 threads | Unit |
| --- | ---: | ---: | --- |
| Goose (`pme_electrostatics`) | 2.230 | 12.450 | G pairs/s |
| C11 AVX-512 baseline | 2.460 | 15.780 | G pairs/s |

## Commands

Run from the repository root:

```sh
./upstream/goose-antt/bin/goose-antt verify examples/pme_electrostatics --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/pme_electrostatics
./upstream/goose-antt/bin/goose-antt fuzz examples/pme_electrostatics --max-mutants 16
GOOSE_CC=clang goose build --simd native examples/pme_electrostatics/main.goose -o /tmp/pme_electrostatics
/tmp/pme_electrostatics
```
