# DNA Sequence Alignment (`dna_align`)

## Problem

Read mappers, genome assemblers, and variant-calling pipelines compare millions of sequencing reads against reference genomes using Smith-Waterman local alignment and Levenshtein edit distance.

In practice, pairwise dynamic programming scales quadratically with sequence length (`O(m * n)`), so scalar loops are far too slow for modern sequencing throughput. Fast SIMD implementations pack scores into narrow 8-bit lanes (`u8[64]`) or encode 64 dynamic-programming rows into bit-parallel 64-bit delta words (Myers's algorithm). Both optimizations are fragile: 8-bit Smith-Waterman lanes silently wrap or saturate on high-scoring alignments unless guarded by an overflow fallback, and a single bit-masking error in Myers's vertical and horizontal delta recurrence corrupts the edit distance across every downstream column.

This pure Goose implementation solves the problem with zero `extern` declarations. It pairs a 64-wide saturating `u8[64]` Smith-Waterman kernel (with 8-row register blocking and a 32-wide `i16[32]` overflow fallback) with a 2-stream interleaved 8-wide AVX-512 Myers bit-parallel engine (`u64[8]`, 16 alignments per step). Thirteen zero-axiom AnTT contracts prove 2-bit complement involution, exact GC counting, checked saturating `i16` addition, exact 64-lane `u8` and 32-lane `i16` Smith-Waterman recurrences, and Myers Theorem 1 Levenshtein delta equivalence across all 64 rows and all 8 SIMD lanes.

## Files

- `dna_core.goose` defines the 13 contracted DNA encoding, Smith-Waterman, saturating arithmetic, and Myers bit-parallel kernels.
- `main.goose` runs the scalar reference checks, 64-wide Smith-Waterman driver with `i16[32]` fallback, 2-stream 8-wide Myers driver, and the `--bench` GCUPS workload.
- `goose-antt.json` declares the package sources, spec mounts, native extensions (`nat`), and 13 verification contracts.
- `specs/Lib.antt` defines the 2-bit DNA alphabet, recursive GC count, mathematical Smith-Waterman cell recurrence, and Myers Theorem 1 Levenshtein delta specifications.
- `proofs/Lib.antt` proves all 13 contracts in AnTT with zero axioms and zero holes.

## Verified Contracts

All 13 contracts in `dna_core.goose` are proved in AnTT with zero axioms against `DnaSpecs`.

| Function | Precondition | Proved Property |
| --- | --- | --- |
| `dna_comp_2bit` | `b < 4` (`IsBase`) | `result = 3 - b`, `result < 4`, and `dna_comp_2bit result = b` (involution). |
| `dna_revcomp` | Every element of `seq` is `< 4` and `length seq < 2^63` | Preserves length, maps each index `i` to `3 - seq[n - 1 - i]`, and is an involution element-by-element. |
| `gc_count` | `length seq < 1000000000` | Result equals the recursive specification `specs.gc_count seq` and satisfies `result <= length seq`. |
| `sat_add_i16_checked` | `a`, `b` in `i16` (`InI16`) | `result.0` is in `i16`, and when `result.1 = false`, `result.0 = a + b`. |
| `sw_cell_scalar` | `diag`, `up`, `left` in `[0, 30000]`, `match_s` in `[0, 1000]`, `mismatch_s` in `[-1000, 0]`, `gap` in `[1, 1000]` | Result equals `specs.sw_cell`, is non-negative, and lies in `i16` (`LaneSWOk`). |
| `sw_cell_u8_fast` | `diag + match_s < 256`, `up < 256`, `left < 256`, `match_s + mismatch_pen < 256`, `gap < 256` | Result lies in `u8` and equals `specs.sw_cell` over integers (`LaneSW8Ok`). |
| `sw_step64_u8` | All 64 lanes satisfy `diag + match_s < 256`, `up`, `left` in `u8[64]`, `match_s + mismatch_pen < 256`, `gap < 256` | Every lane `0..63` satisfies `LaneSW8Ok` (`All64SW8Ok`). |
| `sw_step32_i16` | All 32 lanes of `diag`, `up`, `left` in `[0, 30000]`, `SafeSWParams match_s mismatch_s gap` | Every lane `0..31` equals `specs.sw_cell_z`, is non-negative, and lies in `i16` (`All32SW16Ok`). |
| `myers_step64` | `pv & mv = 0` | Output vertical deltas `(pv_n, mv_n)` and horizontal deltas `(ph, mh)` are bitwise disjoint, and `MyersLevRow` holds for every row `i < 64`. |
| `myers_score_delta` | `⊤` | Result lies in `[-1, 1]`, and when `last_bit = 2^k` for `k < 64`, `result = bool_delta (test_bit ph k) (test_bit mh k)`. |
| `myers_eq_select` | `p0`, `p1`, `p2`, `p3` in `u64` | Result equals the 4-way selector `specs.eq_select_spec` driven by bit 63 of `(w0, w1)`. |
| `myers_eq_select8` | `p0`, `p1`, `p2`, `p3` in `u64[8]` | All 8 lanes equal `specs.eq_select_spec` (`All8EqSelectOk`). |
| `myers_advance8` | All 8 lanes satisfy `st.pv & st.mv = 0` (`All8Disjoint`) | Every lane `0..7` preserves vertical and horizontal delta disjointness, keeps `score` in `u64`, updates `score` by row-63 `bool_delta` when no underflow or overflow occurs, and satisfies `MyersLevRow` on all 64 rows (`All8MyersAdvanceOk`). |

## Benchmark

Measured on an AMD Ryzen 7 9800X3D (8 cores, 16 threads) from `bench/results.csv` (`baseline`, error metric `0.000000000` on both kernels; `sw_sum = 15055134`, `my_sum = 201989600`).

| Kernel | Unit | Goose (1T) | Goose (16T) | C11 (1T) | C11 (16T) |
| --- | --- | ---: | ---: | ---: | ---: |
| `dna_align:sw64` | GCUPS | 136.900 | 932.700 | 127.600 | 662.000 |
| `dna_align:myers64x8` | GCUPS | 272.600 | 2644.100 | 318.700 | 2100.300 |

Tier 2 upstream SOTA comparison from the repository `README.md` on the same machine:

- Myers edit distance (`1.05M × 64×256`): Goose achieves 272.9 GCUPS (1T) and 2,847.0 GCUPS (16T) versus Edlib (`EDLIB_MODE_NW`) at 8.8 GCUPS (1T) and 78.9 GCUPS (16T), a 36.1× speedup on 16 threads with exact `my_sum = 201989600`.
- Smith-Waterman (`131K × 256×256`): Goose achieves 137.0 GCUPS (1T) and 1,205.5 GCUPS (16T) versus Parasail (AVX2 striped `sat`) at 12.4 GCUPS (1T) and 135.9 GCUPS (16T), an 8.9× speedup on 16 threads. Goose uses linear gap scoring (`sw_sum = 15055134`), while Parasail uses Gotoh affine gap scoring (`sw_sum = 15020997`).

## Commands

Run these commands from the repository root:

```sh
# Verify all contracts and recheck the proof closure in antt-core
./upstream/goose-antt/bin/goose-antt verify examples/dna_align --no-cache --core

# Audit FFI boundary (0 externs)
./upstream/goose-antt/bin/goose-antt audit examples/dna_align

# Run the spec linter and mutation fuzzer
./upstream/goose-antt/bin/goose-antt fuzz examples/dna_align --max-mutants 16

# Build and run the smoke check and 16-thread benchmark
GOOSE_CC=clang goose build --simd native examples/dna_align/main.goose -o /tmp/dna_align
/tmp/dna_align
GOOSE_THREADS=16 /tmp/dna_align --bench
```
