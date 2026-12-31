# Liquid-Biopsy ctDNA Somatic Variant Calling

## Problem

Clinical liquid-biopsy oncology panels detect minimal residual disease and low-frequency tumor mutations from cell-free circulating tumor DNA (ctDNA) in blood samples. Distinguishing true somatic variants at allele frequencies as low as 0.05% from sequencing errors requires evaluating Beta-Binomial and Binomial-mixture log-likelihood ratios across millions of genomic loci and multiple candidate variant allele frequencies (VAFs).

In practice, this likelihood sweep is both compute-heavy and numerically fragile. Evaluating `lgamma`, `log`, and `exp` across tens of millions of locus-VAF pairs saturates CPU throughput, while unstabilized log-sum-exp operations overflow or underflow on deep-sequencing log-likelihoods down to `-10000`. Boundary VAF values at `0` or `1` cause `log(0)` singularities and zero Beta-Binomial shape parameters, and rounding errors can push effective read probabilities outside `[0, 1]`.

This pure Goose implementation solves the problem with zero `extern` declarations and zero `libm` calls in the hot loop. It evaluates an 8-point VAF grid across up to 4,194,304 loci using 16-wide AVX-512 SIMD, bit-cast logarithm and Stirling `lgamma` approximations, and `par for` multi-core batching, while eight zero-axiom AnTT contracts prove finite `[0, 1]` probabilities, bounded overflow-free log-sum-exp, sign-preserving LOD scores, singularity-free interior VAF clamping, and positive Beta-Binomial shape parameters.

## Files

- `ctdna_core.goose` defines the eight contracted scalar and 16-lane SIMD probability, log-sum-exp, LOD score, VAF clamping, Beta-Binomial shape, and posterior probability kernels.
- `main.goose` runs the 16-wide AVX-512 likelihood sweep, an `f64` reference check on 65,536 loci, and the `--bench` workload (4,194,304 loci × 8 VAFs).
- `goose-antt.json` declares the package sources, spec mounts, native extensions (`nat`), and eight verification contracts.
- `specs/Lib.antt` defines the IEEE 754 binary32 range predicates for probabilities, log-likelihoods, concentrations, Beta shape parameters, logits, LOD scores, and 16-lane packs.
- `proofs/Lib.antt` proves all eight contracts in AnTT with zero axioms and zero holes.

## Verified Contracts

All eight contracts in `ctdna_core.goose` are proved in AnTT under exact IEEE 754 binary32 semantics with zero axioms. `InRange lo hi x` requires `x` to be finite and lie in `[lo, hi]`.

| Function | Precondition | Proved Property |
| --- | --- | --- |
| `ctdna_eff_prob` | `vaf`, `err` in `[0, 1]` | Result is finite and lies in `[0, 1]` (`UnitF32`). |
| `ctdna_log1p_exp_neg` | `d` in `[-10000, 0]` | Result is finite and lies in `[0, 1]` (`UnitF32`). |
| `ctdna_lse2` | `a`, `b` in `[-10000, 0]` on the binary32 grid (`ValidLogLik`) | Result is finite, satisfies `max(val a, val b) <= val result`, and satisfies `val result <= max(val a, val b) + 1`. |
| `ctdna_lod_score` | `ll_alt`, `ll_null` in `[-10000, 0]` on the binary32 grid | Result lies in `[-5000, 5000]` (`ValidLod`), and `val ll_null <= val ll_alt` implies `0 <= val result`. |
| `ctdna_vaf_clamp` | `vaf` is finite | Result lies in `[1/16384, 16383/16384]` (`InteriorProb`). |
| `ctdna_bb_alpha` | `p` in `[1/16384, 16383/16384]`, `conc` in `[1, 4096]` | Result lies in `[1/16384, 4096]` (`ValidBetaShape`). |
| `ctdna_posterior_prob` | `logit` in `[-64, 64]` | Result is finite and lies in `[0, 1]` (`UnitF32`). |
| `ctdna_eff_prob16` | All 16 lanes of `vaf` and `err` in `[0, 1]` | All 16 output lanes lie in `[0, 1]` (`UnitF32_16`), and lanes `l0` and `l15` equal `ctdna_eff_prob` on the corresponding input lanes. |

## Benchmark

Measured on an AMD Ryzen 7 9800X3D (8 cores, 16 threads) from `bench/results.csv` (`baseline`, `calls = 117248`, error metric `0.002635700`).

| Kernel | Unit | Goose (1T) | Goose (16T) | C11 (1T) | C11 (16T) |
| --- | --- | ---: | ---: | ---: | ---: |
| `ctdna_call` | M evals/s | 820.700 | 5311.000 | 898.900 | 5692.100 |

## Commands

Run these commands from the repository root:

```sh
# Verify all contracts and recheck the proof closure in antt-core
./upstream/goose-antt/bin/goose-antt verify examples/ctdna_call --no-cache --core

# Audit FFI boundary (0 externs)
./upstream/goose-antt/bin/goose-antt audit examples/ctdna_call

# Run the spec linter, boundary fuzzer, and mutation fuzzer
./upstream/goose-antt/bin/goose-antt fuzz examples/ctdna_call --max-mutants 16

# Build and run the smoke check and 16-thread benchmark
GOOSE_CC=clang goose build --simd native examples/ctdna_call/main.goose -o /tmp/ctdna_call
/tmp/ctdna_call
GOOSE_THREADS=16 /tmp/ctdna_call --bench
```
