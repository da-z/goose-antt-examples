# GATK Pair-HMM forward likelihood engine

## Problem

Germline and somatic variant callers such as GATK HaplotypeCaller evaluate the likelihood that each sequencing read originated from each candidate haplotype using a 3-state (`M`, `I`, `D`) Pair Hidden Markov Model forward dynamic program. Because active genomic regions contain thousands of read-haplotype pairs, Pair-HMM is a dominant compute bottleneck in clinical genome analysis pipelines. It is also numerically fragile in single precision: multiplying hundreds of small base-quality and gap-transition probabilities along a read causes `f32` likelihoods to underflow into subnormals or zero, while scaling the initial state too high risks `f32` overflow into infinity or NaN.

This example implements a 2-row register-blocked 16-wide AVX-512 `f32[16]` Pair-HMM forward engine (one read against 16 candidate haplotypes) with `par for` multi-core batching in pure Goose with zero `extern` calls. It uses GATK `2^120` initial scaling, falls back to exact `f64` whenever the likelihood sum drops below `2^-93`, and discharges ten zero-axiom AnTT proofs guaranteeing one-step overflow freedom in `f32` and `f64`, SIMD-to-scalar equivalence, and normal-range underflow acceptance.

## Files

- `goose-antt.json`: Verification manifest declaring the source file, spec mount, empty FFI allow-list, and ten formal contracts.
- `pair_hmm_core.goose`: Verified scalar and SIMD (`f32[16]` and `f64[8]`) Pair-HMM forward recurrence and underflow-guard kernels.
- `main.goose`: Full Pair-HMM active-region forward engine, `f64` smoke verification, and benchmark driver.
- `specs/`: AnTT domain predicates (`PhmmSpecs`) for probability bounds, `f32` and `f64` DP state ranges, and normal-range underflow acceptance.
- `proofs/`: Zero-axiom AnTT proof files discharging every contract in `goose-antt.json`.

## Verified Contracts

Every contract in `goose-antt.json` is proved in AnTT with zero axioms under IEEE 754 `binary32` and `binary64` semantics.

| Function | File | Proved property |
| --- | --- | --- |
| `phmm_prior_f32` | `pair_hmm_core.goose` | For probabilities `p_match, p_mis` in `[0, 1]`, the result lies in `[0, 1]`, equals `p_match` when `r_base = h_base`, and equals `p_mis` when `r_base != h_base`. |
| `phmm_cell_m_f32` | `pair_hmm_core.goose` | For `prior` and transitions `mm, im, dm` in `[0, 1]` and diagonal states in `[0, 2^120]`, the match state output is finite and lies in `[0, 2^122]`. |
| `phmm_cell_i_f32` | `pair_hmm_core.goose` | For gap transitions `mi, ii` in `[0, 1]` and upper states in `[0, 2^120]`, the insertion state output is finite and lies in `[0, 2^122]`. |
| `phmm_cell_d_f32` | `pair_hmm_core.goose` | For gap transitions `md, dd` in `[0, 1]` and left states in `[0, 2^120]`, the deletion state output is finite and lies in `[0, 2^122]`. |
| `phmm_needs_f64` | `pair_hmm_core.goose` | For any finite `acc`, if the guard returns `false`, then `acc >= 2^-93` (strictly in normal `binary32` range). |
| `phmm_step16_f32` | `pair_hmm_core.goose` | For 16 lanes of valid `f32` priors, transitions, and states in `[0, 2^120]`, all 16 lanes of `result.m`, `result.i`, and `result.d` lie in `[0, 2^122]`, and lanes `l0` and `l15` match the scalar `f32` cell models. |
| `phmm_cell_m_f64` | `pair_hmm_core.goose` | For `prior` and transitions `mm, im, dm` in `[0, 1]` and diagonal states in `[0, 2^500]`, the `f64` match state output is finite and lies in `[0, 2^502]`. |
| `phmm_cell_i_f64` | `pair_hmm_core.goose` | For gap transitions `mi, ii` in `[0, 1]` and upper states in `[0, 2^500]`, the `f64` insertion state output is finite and lies in `[0, 2^502]`. |
| `phmm_cell_d_f64` | `pair_hmm_core.goose` | For gap transitions `md, dd` in `[0, 1]` and left states in `[0, 2^500]`, the `f64` deletion state output is finite and lies in `[0, 2^502]`. |
| `phmm_step8_f64` | `pair_hmm_core.goose` | For 8 lanes of valid `f64` priors, transitions, and states in `[0, 2^500]`, all 8 lanes of `result.m`, `result.i`, and `result.d` lie in `[0, 2^502]`, and lanes `l0` and `l7` match the scalar `f64` cell models. |

## Benchmark

Measured on an AMD Ryzen 7 9800X3D (8 cores, 16 threads) from `bench/results.csv`, comparing pure Goose (`GOOSE_CC=clang goose build --simd native`) against the AVX-512 C11 baseline (`clang -O3 -march=native -ffp-contract=fast -pthread`). Both runs produce the same log-likelihood sum (`sum = -7897196.0`) with `err_metric = 0.000000600` against the scalar `f64` reference.

| Implementation | 1 thread | 16 threads | Unit |
| --- | ---: | ---: | --- |
| Goose (`pair_hmm`) | 16.400 | 100.800 | GCUPS |
| C11 AVX-512 baseline | 18.300 | 118.200 | GCUPS |

## Commands

Run from the repository root:

```sh
./upstream/goose-antt/bin/goose-antt verify examples/pair_hmm --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/pair_hmm
./upstream/goose-antt/bin/goose-antt fuzz examples/pair_hmm --max-mutants 16
GOOSE_CC=clang goose build --simd native examples/pair_hmm/main.goose -o /tmp/pair_hmm
/tmp/pair_hmm
```
