# Long-Read Wavefront Alignment (WFA2) and Anchor Chaining

## Problem

PacBio HiFi and Oxford Nanopore read mapping, structural variant calling, and genome assembly must align thousands of long DNA reads with affine gap penalties and chain candidate seed anchors across large reference genomes. Classic quadratic Gotoh dynamic programming is too slow for long reads, while fast wavefront alignment and anchor chaining implementations are error-prone because signed 32-bit offset overflows, broken wavefront dominance recurrences, or asymmetric gap-difference formulas silently produce suboptimal alignment scores and wrong variant calls. This pure-Goose implementation solves the problem with zero externs by combining an 8-slot ring-buffered WFA2 engine (`x=4`, `o=6`, `e=2`) using branchless `checkfree` 16-diagonal AVX-512 updates and 64-bit `ctz` longest-common-prefix extension with a 16-predecessor AVX-512 Minimap2-style anchor chainer, while proving wavefront dominance, non-overlapping anchor gain bounds, gap-difference symmetry, and 16-lane SIMD equivalence in zero-axiom AnTT.

## Files

- `goose-antt.json` declares the 8 verification contracts, specification mount, and proof directory.
- `wfa_core.goose` implements the verified WFA2 insertion, deletion, and match/mismatch wavefront recurrences, 16-diagonal SIMD match update, and Minimap2 anchor gain, gap difference, transition score, and 16-predecessor gain kernels.
- `main.goose` runs an exact scalar Gotoh affine-gap DP parity check and the `--bench` workload for both WFA2 (`32,768 × 1,024 bp`, SNPs and indels) and anchor chaining.
- `specs/Lib.antt` defines the integer range and dominance predicates (`ValidOffset`, `ValidOffset16`, `ValidSpan`, `ValidSpan16`, `ValidScore`, `MDom`, `All16M`, `AlphaOk`, `All16Alpha`).
- `proofs/` contains the zero-axiom AnTT proof scripts for all 8 contracts.

## Verified Contracts

All 8 contracts in `wfa_core.goose` are proved with zero axioms and zero holes against `WfaSpec`.

| Function | Precondition | Proved Property |
| --- | --- | --- |
| `wfa_next_i` | `m_open`, `i_ext` in `[-1048576, 1048576]` | `m_open + 1 ≤ result` and `i_ext + 1 ≤ result` |
| `wfa_next_d` | `m_open`, `d_ext` in `[-1048576, 1048576]` | `m_open ≤ result` and `d_ext ≤ result` |
| `wfa_next_m` | `m_sub`, `ins`, `del` in `[-1048576, 1048576]` | `MDom`: `m_sub + 1 ≤ result`, `ins ≤ result`, and `del ≤ result` |
| `wfa_next_m16` | `ValidOffset16` on `m_sub`, `ins`, `del` | All 16 lanes satisfy `MDom`, with exact scalar equivalence to `wfa_next_m` on lanes `l0` and `l15` |
| `chain_alpha` | `dq`, `dr`, `w` in `[0, 65536]` | `AlphaOk`: `0 ≤ result`, `result ≤ dq`, `result ≤ dr`, and `result ≤ w` |
| `chain_gap_diff` | `dq`, `dr` in `[0, 65536]` | `0 ≤ result` and symmetry `result ≡ chain_gap_diff dr dq` |
| `chain_step_score` | `prev_f` in `[-10000000, 10000000]`, `dq`, `dr`, `w`, `pen` in `[0, 65536]` | `prev_f - pen ≤ result ≤ prev_f + w` |
| `chain_alpha16` | `ValidSpan16` on `dq`, `dr`, `w` | All 16 lanes satisfy `AlphaOk`, with exact scalar equivalence to `chain_alpha` on lanes `l0` and `l15` |

## Benchmark

Latest tracked results from `bench/results.csv` (`sota-beat-wfa2lib`, AMD Ryzen 7 9800X3D, 16 threads for MT):

| Sub-benchmark | Metric | Pure Goose | C11 Baseline (`-O3 -march=native`) |
| --- | --- | --- | --- |
| `wfa_align:wfa2` | 1-thread throughput | `652.000 K reads/s` | `576.300 K reads/s` |
| `wfa_align:wfa2` | 16-thread throughput | `5074.800 K reads/s` | `4057.700 K reads/s` |
| `wfa_align:wfa2` | Error / diagnostic | `0.000000000` (`wfa_sum=2079232`) | `0.000000000` (`wfa_sum=2079232`) |
| `wfa_align:chain` | 1-thread throughput | `108.100 M anchors/s` | `107.900 M anchors/s` |
| `wfa_align:chain` | 16-thread throughput | `1044.400 M anchors/s` | `1003.400 M anchors/s` |
| `wfa_align:chain` | Error / diagnostic | `0.000000000` (`chn_sum=131429632`) | `0.000000000` (`chn_sum=131429632`) |

Against the upstream Tier 2 C library [WFA2-lib](https://github.com/smarco/WFA2-lib) compiled with `-O3 -march=native` on the same `32,768 × 1,024 bp` workload (`wfa_sum = 2079232`), WFA2-lib achieves `327.7 K reads/s` on 1 thread and `2,817.9 K reads/s` on 16 threads. Pure Goose is `1.99x` faster on 1 thread and `1.80x` faster on 16 threads.

## Commands

Run all commands from the repository root:

```sh
# Verify all contracts from a fresh cache and recheck in the proved kernel
./upstream/goose-antt/bin/goose-antt verify examples/wfa_align --no-cache --core

# Audit the FFI boundary (0 externs)
./upstream/goose-antt/bin/goose-antt audit examples/wfa_align

# Run the spec linter, boundary fuzzer, and mutation fuzzer
./upstream/goose-antt/bin/goose-antt fuzz examples/wfa_align --max-mutants 16

# Build and run the Gotoh parity check or 16-thread benchmark
GOOSE_CC=clang goose build --simd native examples/wfa_align/main.goose -o wfa_align
./wfa_align
GOOSE_THREADS=16 ./wfa_align --bench
```
