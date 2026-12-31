# Shifted-force Lennard-Jones molecular dynamics

## Problem

Classical molecular dynamics predicts bulk thermodynamic and transport properties of fluids and materials by integrating Newton's equations of motion for tens of thousands of interacting atoms over many time steps. Achieving high throughput on a 32,000-atom periodic box (matching the LAMMPS `in.lj` liquid-argon benchmark) requires cluster-based SIMD pair evaluation and Newton's third law half-lists to avoid redundant force calculations and thread contention. In practice, these optimizations are numerically and structurally fragile: asymmetric minimum-image wrapping or force evaluation violates Newton's third law and causes total momentum to drift, unshifted cutoffs introduce energy discontinuities that corrupt NVE conservation, and subtle index bugs in periodic half-list tournaments either double-count or drop atom pairs.

This example implements a 32,000-atom 3D liquid-argon engine (20x20x20 FCC lattice, `rho* = 0.8442`, `T* = 0.722`, `r_cut = 2.5`) in pure Goose with zero `extern` calls. It combines GROMACS-style 2D XY-column 16-atom clustering, 4x16 AVX-512 shifted-force Lennard-Jones kernels, SIMD-pruned Verlet neighbor lists, and Velocity-Verlet NVE integration with sixteen zero-axiom AnTT proofs covering exact IEEE 754 Newton's third law antisymmetry, cutoff vanishing, periodic wrapping, half-list tournament antisymmetry, and Velocity-Verlet time-reversibility over the Dedekind reals.

## Files

- `goose-antt.json`: Verification manifest declaring the source file, spec mount, and sixteen formal contracts.
- `md_core.goose`: Verified periodic boundary, minimum-image, shifted-force Lennard-Jones, Newton's third law tournament, and Velocity-Verlet kernels.
- `main.goose`: Full 32,000-atom NVE molecular dynamics engine and benchmark driver.
- `specs/`: AnTT domain predicates (`MdSpecs`) for box geometry, safe separations, Newton's third law antisymmetry, Verlet time-reversibility over Dedekind reals, and half-order cluster tournaments.
- `proofs/`: Zero-axiom AnTT proof files discharging every contract in `goose-antt.json`.

## Verified Contracts

Every contract in `goose-antt.json` is proved in AnTT with zero axioms under IEEE 754 `binary32` semantics, exact integer arithmetic, and Dedekind real analysis.

| Function | File | Proved property |
| --- | --- | --- |
| `wrap_pbc` | `md_core.goose` | For canonical `binary32` `box_l` in `[1, 1024]` and `x` in `[-box_l, 2 * box_l]`, the wrapped coordinate is canonical `binary32` and lies in `[0, box_l]`. |
| `min_image` | `md_core.goose` | For canonical `binary32` `dx` in `[-box_l, box_l]` and valid `box_l = 2 * half_l` in `[1, 1024]`, the result is canonical `binary32` in `[-half_l, half_l]` and satisfies `min_image(-dx) = -min_image(dx)`. |
| `lj_coeff_inner` | `md_core.goose` | For finite `r2` in `[1/4, 25/4]`, the result is canonical `binary32` bounded in `[-10^7, 10^7]` and equals exact `0` at `r2 = 25/4`. |
| `lj_coeff_scalar` | `md_core.goose` | For finite `r2` in `[1/4, 4096]`, the result is canonical `binary32` bounded in `[-10^7, 10^7]` and equals exact `0` whenever `r2 >= 25/4`. |
| `lj_coeff16` | `md_core.goose` | For 16 lanes of finite `r2` in `[1/4, 4096]`, all 16 lanes match `lj_coeff_scalar` lane for lane and are canonical `binary32` bounded in `[-10^7, 10^7]`. |
| `lj_pair_force` | `md_core.goose` | For safe displacements `(dx, dy, dz)` in `[-32, 32]` with `r^2 >= 1/4 + 1/1024`, `F(-dr) = -F(dr)` holds componentwise in IEEE 754 `binary32` and the force is exact `(0, 0, 0)` when `r^2 >= 25/4 + 1/1024`. |
| `verlet_drift16` | `md_core.goose` | For 16-lane bounded positions (`<= 1024`), velocities (`<= 100`), forces (`<= 100000`), and time steps (`<= 1`), the drifted positions are canonical `binary32` bounded in `[-10^6, 10^6]`; the contract also proves exact time-reversibility of the Velocity-Verlet step over the Dedekind reals `R`. |
| `verlet_kick16` | `md_core.goose` | For 16-lane bounded velocities (`<= 100`), forces (`<= 100000`), and `half_dt` (`<= 1`), the updated velocities are canonical `binary32` bounded in `[-10^6, 10^6]`. |
| `lj_coeff_fast_inner` | `md_core.goose` | For finite `r2` in `[1/4, 25/4]`, the fast radial coefficient is canonical `binary32` bounded in `[-10^7, 10^7]` and satisfies `|val| <= 10^-8` at `r2 = 25/4`. |
| `lj_coeff_fast_scalar` | `md_core.goose` | For finite `r2` in `[1/4, 4096]`, the fast radial coefficient is canonical `binary32` bounded in `[-10^7, 10^7]` and equals exact `0` whenever `r2 >= 25/4`. |
| `lj_pair_force_fast` | `md_core.goose` | For safe displacements `(dx, dy, dz)`, the fast pair force satisfies exact componentwise Newton's third law `F(-dr) = -F(dr)` and equals exact `(0, 0, 0)` when `r^2 >= 25/4 + 1/1024`. |
| `cyclic_half_keep` | `md_core.goose` | For distinct cluster indices `my_jp, rp` in `[0, n_packs)` with `1 <= n_packs <= 10^9`, `keep(a, b)` and `keep(b, a)` have opposite Boolean values. |
| `lj_coeff_div_rsqrt_inner` | `md_core.goose` | For finite `r2` in `[1/4, 25/4]`, the zero-sqrt radial coefficient is canonical `binary32` bounded in `[-10^7, 10^7]` and satisfies `|val| <= 1/4096` at `r2 = 25/4`. |
| `lj_coeff_div_rsqrt_scalar` | `md_core.goose` | For finite `r2` in `[1/4, 4096]`, the zero-sqrt radial coefficient is canonical `binary32` bounded in `[-10^7, 10^7]` and equals exact `0` whenever `r2 >= 25/4`. |
| `lj_pair_force_div_rsqrt` | `md_core.goose` | For safe displacements `(dx, dy, dz)`, the zero-sqrt pair force satisfies exact componentwise Newton's third law `F(-dr) = -F(dr)` and equals exact `(0, 0, 0)` when `r^2 >= 25/4 + 1/1024`. |
| `slab_half_keep` | `md_core.goose` | For adjacent periodic slabs `my_slab, j_slab` in `[0, n_slabs)` (`3 <= n_slabs <= 10^6`) and distinct cluster indices `my_p, rp` in `[0, n_packs)`, `slab_half_keep` and its swapped call have opposite Boolean values. |

## Benchmark

Measured on an AMD Ryzen 7 9800X3D (8 physical cores) from `bench/results.csv`, comparing pure Goose (`GOOSE_CC=clang goose build --simd native`) against the AVX-512 C11 baseline (`clang -O3 -march=native -ffp-contract=fast -pthread`). Both run fastest at 8 threads (one thread per physical core, matching 8 periodic slabs) with NVE energy drift `2.4e-5` (`err_metric = 0.000024000`) and momentum drift `|p|/N = 0.0000000`.

| Implementation | 1 thread | 8 threads | Unit |
| --- | ---: | ---: | --- |
| Goose (`molecular_dynamics`) | 17.180 | 114.510 | M atom-steps/s |
| C11 AVX-512 baseline | 18.390 | 124.310 | M atom-steps/s |

## Commands

Run from the repository root:

```sh
./upstream/goose-antt/bin/goose-antt verify examples/molecular_dynamics --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/molecular_dynamics
./upstream/goose-antt/bin/goose-antt fuzz examples/molecular_dynamics --max-mutants 16
GOOSE_CC=clang goose build --simd native examples/molecular_dynamics/main.goose -o /tmp/molecular_dynamics
GOOSE_THREADS=8 /tmp/molecular_dynamics
```
