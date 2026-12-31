# Quantum chemistry Boys function and DFT PBE kernels

## Problem

Electronic structure calculations in quantum chemistry rely on two hot numerical kernels: the Boys function `F_m(T)` (`m = 0..4`) for Gaussian electron repulsion integrals, and the Perdew-Burke-Ernzerhof (PBE) generalized-gradient approximation exchange-correlation functional evaluated at millions of points on 3D Becke quadrature grids in density functional theory (DFT). Both kernels are expensive when evaluated through scalar `libm` calls and are numerically fragile in practice. Near `T = 0`, upward Boys recursion suffers catastrophic cancellation and `0/0` singularities, while rational approximations risk poles. In DFT PBE grids, near-zero electron density in vacuum regions causes division-by-zero NaNs, and floating-point drift can violate physical bounds such as the Lieb-Oxford exchange enhancement limit or negative exchange energy.

This example implements both kernels in 16-wide AVX-512 `f32[16]` with `par for` multi-core batching in pure Goose with zero `extern` calls and zero `libm` calls in hot loops. For `F_m(T)`, it uses a pole-free `[6/6]` Padé approximation for `F_4(T)` on `[0, 20]`, stable downward recursion, and a bit-cast `rsqrt` asymptotic branch for large `T`. For DFT PBE, it uses zero-division bit-cast `rcbrt`, `rsqrt`, `log`, and `exp` alongside ten zero-axiom AnTT proofs guaranteeing finite bounds, vacuum density flooring (`rho >= 2^-40`), the Lieb-Oxford enhancement bound, derivative monotonicity, negative exchange energy, and 16-lane SIMD equivalence.

## Files

- `goose-antt.json`: Verification manifest declaring the source file, spec mount, and ten formal contracts.
- `qchem_core.goose`: Verified Boys function and PBE exchange scalar and 16-wide SIMD kernels.
- `main.goose`: Full AVX-512 Boys and PBE exchange-correlation engine and benchmark driver.
- `specs/`: AnTT domain predicates (`QchemSpecs`) for Boys intervals, density guards, Lieb-Oxford enhancement bounds, and negative exchange energy.
- `proofs/`: Zero-axiom AnTT proof files discharging every contract in `goose-antt.json`.

## Verified Contracts

Every contract in `goose-antt.json` is proved in AnTT with zero axioms under IEEE 754 `binary32` semantics.

| Function | File | Proved property |
| --- | --- | --- |
| `boys_f4_pade` | `qchem_core.goose` | For finite `t` in `[0, 20]`, the `[6/6]` Padé approximation to `F_4(t)` is finite and lies in `[-8, 8]`. |
| `boys_downward_step` | `qchem_core.goose` | For finite `t` in `[0, 20]` and `fm`, `exp_neg_t`, and `inv_2m_minus_1` in `[0, 1]`, the downward recursion step is finite and lies in `[0, 42]`. |
| `boys_asymp_f0` | `qchem_core.goose` | For finite `inv_sqrt_t` in `[0, 1/4]`, the asymptotic `F_0(T)` approximation is finite and lies in `[0, 1]`. |
| `boys_asymp_step` | `qchem_core.goose` | For finite `f_prev` in `[0, 1]`, `inv_2t` in `[0, 1/32]`, and `odd_factor` in `[0, 8]`, the asymptotic upward recursion step is finite and lies in `[0, 1]`. |
| `boys_downward16` | `qchem_core.goose` | For 16 lanes of valid `t`, `fm`, `et`, and `inv_d`, all 16 output lanes lie in `[0, 42]`, and lanes `l0` and `l15` match the scalar `boys_downward_step` model. |
| `pbe_rho_guard` | `qchem_core.goose` | For any finite `rho`, the guarded density is finite and satisfies `result >= 2^-40`. |
| `pbe_fx` | `qchem_core.goose` | For finite reduced gradient squared `s2` in `[0, 2^100]`, the PBE exchange enhancement factor is finite and satisfies `1 <= result <= 1805/1000` (Lieb-Oxford bound). |
| `pbe_dfx_ds2` | `qchem_core.goose` | For finite `s2` in `[0, 2^50]`, the derivative `dF_x/d(s^2)` is finite and lies in `[0, 1/4]`. |
| `pbe_x_energy` | `qchem_core.goose` | For finite `rho_cbrt` in `[0, 1024]` and `fx` in `[1, 1805/1000]`, the exchange energy per electron is finite and lies in `[-2048, 0]`. |
| `pbe_x_step16` | `qchem_core.goose` | For 16 lanes of valid `rho_cbrt` and `s2`, all 16 lanes of `eps_x`, `fx`, and `dfx` satisfy their respective bounds, and lanes `l0` and `l15` match the scalar `pbe_fx`, `pbe_dfx_ds2`, and `pbe_x_energy` models. |

## Benchmark

Measured on an AMD Ryzen 7 9800X3D (8 cores, 16 threads) from `bench/results.csv`, comparing pure Goose (`GOOSE_CC=clang goose build --simd native`) against the AVX-512 C11 baseline (`clang -O3 -march=native -ffp-contract=fast -pthread`). Max errors against the reference are `0.000000500` for `boys_F0..F4` and `0.000000900` for `pbe_xc`.

| Workload | Implementation | 1 thread | 16 threads | Unit |
| --- | --- | ---: | ---: | --- |
| Boys `F_0..F_4` | Goose (`quantum_chem:boys`) | 2294.000 | 13514.200 | M pts/s |
| Boys `F_0..F_4` | C11 AVX-512 baseline | 2510.200 | 14863.400 | M pts/s |
| DFT PBE XC | Goose (`quantum_chem:pbe`) | 670.100 | 5535.300 | M pts/s |
| DFT PBE XC | C11 AVX-512 baseline | 712.300 | 5377.800 | M pts/s |

In a separate Tier 2 upstream comparison against Libxc 7.3 (`XC_GGA_X_PBE` + `XC_GGA_C_PBE` in `f64`), Libxc reaches `9.2 M pts/s` on 1 thread and `100.5 M pts/s` on 16 threads, while Goose reaches `669.8 M pts/s` on 1 thread (`72.8x`) and `7,779.0 M pts/s` on 16 threads (`77.4x`). This comparison contrasts the Goose `f32` minimax implementation against the Libxc `f64` reference implementation.

## Commands

Run from the repository root:

```sh
./upstream/goose-antt/bin/goose-antt verify examples/quantum_chem --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/quantum_chem
./upstream/goose-antt/bin/goose-antt fuzz examples/quantum_chem --max-mutants 16
GOOSE_CC=clang goose build --simd native examples/quantum_chem/main.goose -o /tmp/quantum_chem
/tmp/quantum_chem
```
