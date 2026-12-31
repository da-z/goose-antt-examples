# Phylogenetic Felsenstein tree-pruning likelihood engine

## Problem

Maximum-likelihood phylogenetic inference and genomic epidemiology tools such as IQ-TREE and RAxML repeatedly evaluate Felsenstein's tree-pruning algorithm to compute conditional DNA likelihoods across thousands to millions of alignment sites and every internal node of a candidate evolutionary tree. This inner loop dominates runtime during tree search and branch-length optimization. It is also numerically fragile on deep trees: multiplying transition probabilities down many branches causes conditional likelihoods to underflow toward zero, while invalid transition weights or unguarded rescaling can produce negative probabilities or overflow into infinity.

This example evaluates 4-state DNA Markov conditional likelihoods across a 16-taxon phylogeny (15 internal nodes) and 2,097,152 alignment sites in pure Goose with zero `extern` calls and zero `libm` calls in the hot pruning loops. It processes 16 alignment sites per step in AVX-512 `f32[16]` with register-resident 4x4 transition matrices and `par for` site-block partitioning, backed by eight zero-axiom AnTT proofs covering Jukes-Cantor transition bounds, non-negative finite dot products and parent likelihoods, exact `2^-16` underflow detection, power-of-two rescaling, and 16-lane SIMD equivalence.

## Files

- `goose-antt.json`: Verification manifest declaring the source file, spec mount, model functions, and eight formal contracts.
- `phylo_core.goose`: Verified Jukes-Cantor transition, Markov dot-product, parent likelihood, underflow-rescaling, and 16-site SIMD pruning kernels.
- `main.goose`: Full 4-state Felsenstein pruning engine, `f64` reference check, and `--bench` driver.
- `specs/`: AnTT domain predicates (`PhyloSpec`) for bounded probabilities, small likelihoods, and 16-lane node outputs.
- `proofs/`: Zero-axiom AnTT proof files discharging every contract in `goose-antt.json`.

## Verified Contracts

Every contract in `goose-antt.json` is proved in AnTT with zero axioms under IEEE 754 `binary32` semantics.

| Function | File | Proved property |
| --- | --- | --- |
| `phylo_jc_diag` | `phylo_core.goose` | For finite `e_decay` in `[0, 1]`, the Jukes-Cantor diagonal transition probability is finite and lies in `[1/4, 1]`. |
| `phylo_jc_off` | `phylo_core.goose` | For finite `e_decay` in `[0, 1]`, the Jukes-Cantor off-diagonal transition probability is finite and lies in `[0, 1/4]`. |
| `phylo_dot4` | `phylo_core.goose` | For finite transition weights `p0..p3` and child likelihoods `l0..l3` in `[0, 1]`, the 4-state dot product is finite and lies in `[0, 4]`. |
| `phylo_node_state` | `phylo_core.goose` | For finite `sum_l` and `sum_r` in `[0, 4]`, the parent conditional likelihood product is finite and lies in `[0, 16]`. |
| `phylo_site_like` | `phylo_core.goose` | For finite base frequencies `pi0..pi3` and root likelihoods `l0..l3` in `[0, 1]`, the root site likelihood is finite and lies in `[0, 4]`. |
| `phylo_needs_rescale` | `phylo_core.goose` | For finite `l0..l3` in `[0, 1]`, if the check returns `false`, then at least one of `l0, l1, l2, l3` is at least `1/65536`. |
| `phylo_rescale_up` | `phylo_core.goose` | For finite `l` in `[0, 1/32768]`, scaling by `65536.0` produces a finite value in `[0, 2]`. |
| `phylo_prune_step16` | `phylo_core.goose` | For 16-lane child likelihoods and scalar transition probabilities in `[0, 1]`, all 16 output lanes are finite in `[0, 16]`, and lanes `l0` and `l15` match the scalar `phylo_node_state` and `phylo_dot4` models. |

## Benchmark

Measured on an AMD Ryzen 7 9800X3D (8 cores, 16 threads) from `bench/results.csv`, comparing pure Goose (`GOOSE_CC=clang goose build --simd native`) against the AVX-512 C11 baseline (`clang -O3 -march=native -ffp-contract=fast -pthread`). Both runs produce `ll = -19473202.7` with `err_metric = 0.000002800` against the `f64` reference.

| Implementation | 1 thread | 16 threads | Unit |
| --- | ---: | ---: | --- |
| Goose (`phylo_like`) | 2.280 | 18.670 | G node-sites/s |
| C11 AVX-512 baseline | 2.060 | 14.030 | G node-sites/s |

## Commands

Run from the repository root:

```sh
./upstream/goose-antt/bin/goose-antt verify examples/phylo_like --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/phylo_like
./upstream/goose-antt/bin/goose-antt fuzz examples/phylo_like --max-mutants 16
GOOSE_CC=clang goose build --simd native examples/phylo_like/main.goose -o /tmp/phylo_like
/tmp/phylo_like --bench
```
