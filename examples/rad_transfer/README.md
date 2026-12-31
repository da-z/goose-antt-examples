# Two-stream atmospheric radiative transfer

## Problem

Weather prediction and climate models such as RRTMGP must compute shortwave solar reflection, transmission, and absorption through vertically layered atmospheric columns (boundary layer, cloud decks, and stratosphere) at every grid column and spectral band. Evaluating exponential optical attenuation and multiple-scattering layer combinations across millions of column-layers is a major runtime cost. It is also numerically fragile in optically thick clouds: the two-stream denominator and the Adding-Doubling multiple-scattering denominator `1 - r1 * r2` can approach zero and create poles or blow up, while rounding error in single precision can cause combined reflectance plus transmittance (`R_tot + T_tot`) to exceed `1`, creating unphysical energy gain in a climate simulation.

This example solves Meador-Weaver diffuse two-stream radiative transfer and Adding-Doubling vertical layer combination across 64-layer atmospheric columns in pure Goose with zero `extern` calls and zero `libm` calls in the hot loop. It processes 32 columns at a time using 2-pack interleaved 16-wide AVX-512 `f32[16]`, bit-cast `rsqrt`, range-reduced `exp(-k * tau)`, 2-way Montgomery batch inversion, and `par for` multi-core partitioning, backed by eight zero-axiom AnTT proofs guaranteeing pole-free denominators, monotonic bounded reflectance and transmittance, strict IEEE 754 energy conservation (`0 <= R_tot + T_tot <= 1`), and 16-column SIMD equivalence.

## Files

- `goose-antt.json`: Verification manifest declaring the source file, spec mount, model functions, and eight formal contracts.
- `rad_core.goose`: Verified two-stream scattering, pole-free denominator, Adding-Doubling reflectance and transmittance, energy conservation, and 16-column SIMD denominator kernels.
- `main.goose`: Full 64-layer atmospheric radiative transfer engine and benchmark driver.
- `specs/`: AnTT domain predicates (`RadTransferSpec`) for single-scattering albedo, asymmetry factor, energy-conserving layers, and Adding-Doubling reciprocals.
- `proofs/`: Zero-axiom AnTT proof files discharging every contract in `goose-antt.json`.

## Verified Contracts

Every contract in `goose-antt.json` is proved in AnTT with zero axioms under IEEE 754 `binary32` semantics.

| Function | File | Proved property |
| --- | --- | --- |
| `rad_gamma1` | `rad_core.goose` | For canonical `binary32` `ssa` and `g` in `[0, 15/16]`, the extinction coefficient `gamma1` is canonical `binary32` and lies in `[1/8, 2]`. |
| `rad_gamma2` | `rad_core.goose` | For canonical `binary32` `ssa` and `g` in `[0, 15/16]`, the backscattering coefficient `gamma2` lies in `[0, 1]` and satisfies `gamma2 <= rad_gamma1(ssa, g)`. |
| `rad_two_stream_denom` | `rad_core.goose` | For `k` in `[1/16, 2]`, `g1` in `[1/8, 2]`, and `e2` in `[0, 1]`, the two-stream denominator is canonical `binary32` and lies in `[1/16, 4]`. |
| `rad_add_denom` | `rad_core.goose` | For reflectances `r1` and `r2` in `[0, 15/16]`, `1 - r1 * r2` is canonical `binary32` and lies in `[1/16, 1]`. |
| `rad_add_refl` | `rad_core.goose` | For a valid layer `(r1, t1)` with `r1 + t1 <= 15/16`, reflectance `r2` in `[0, 15/16]`, and valid reciprocal `inv_d`, the combined reflectance lies in `[0, 1]` and satisfies `r1 <= result`. |
| `rad_add_trans` | `rad_core.goose` | For valid layers `(r1, t1)` and `(r2, t2)` and valid reciprocal `inv_d`, the combined transmittance is canonical `binary32` and lies in `[0, 1]`. |
| `rad_add_energy` | `rad_core.goose` | For valid layers `(r1, t1)` and `(r2, t2)` and valid reciprocal `inv_d`, the sum `R_tot + T_tot` is canonical `binary32` and lies in `[0, 1]`. |
| `rad_add_denom16` | `rad_core.goose` | For 16 columns of reflectances `r1` and `r2` in `[0, 15/16]`, all 16 output lanes lie in `[1/16, 1]`, and lanes `l0` and `l15` match the scalar `rad_add_denom` model. |

## Benchmark

Measured on an AMD Ryzen 7 9800X3D (8 cores, 16 threads) from `bench/results.csv`, comparing pure Goose (`GOOSE_CC=clang goose build --simd native`) against the AVX-512 C11 baseline (`clang -O3 -march=native -ffp-contract=fast -pthread`). Both runs produce `sum_R = 215165.1` with `err_metric = 0.000000500` against the reference.

| Implementation | 1 thread | 16 threads | Unit |
| --- | ---: | ---: | --- |
| Goose (`rad_transfer`) | 1.810 | 15.060 | G layer-cols/s |
| C11 AVX-512 baseline | 2.180 | 15.970 | G layer-cols/s |

## Commands

Run from the repository root:

```sh
./upstream/goose-antt/bin/goose-antt verify examples/rad_transfer --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/rad_transfer
./upstream/goose-antt/bin/goose-antt fuzz examples/rad_transfer --max-mutants 16
GOOSE_CC=clang goose build --simd native examples/rad_transfer/main.goose -o /tmp/rad_transfer
/tmp/rad_transfer
```
