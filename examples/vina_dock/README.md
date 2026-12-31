# AutoDock Vina Virtual Drug Screening

## Problem

Structure-based virtual drug screening and lead optimization evaluate binding affinity and analytical forces between millions of candidate ligand poses and a target protein pocket. This workload is computationally expensive because every ligand atom interacts with hundreds of receptor atoms through exponentials, reciprocal square roots, and piecewise interaction terms, and it is numerically fragile because cutoff discontinuities, non-finite repulsion gradients, or broken action-reaction symmetry (`F_ji != -F_ij`) destabilize pose minimization and corrupt binding rankings. This pure-Goose implementation solves the problem with zero externs by implementing the Trott and Olson (2010) AutoDock Vina scoring function over 65,536 ligand atoms and 512 receptor atoms (33.55M atom pairs) packed into 32 L1-resident `RecPack16` tiles, using `checkfree` 16-wide AVX-512 kernels, bit-cast reciprocal square roots, range-reduced FMA exponentials, and `par for` multi-core screening, while proving term ranges, cutoff zeroing, and exact IEEE 754 Newton's third law force antisymmetry in zero-axiom AnTT.

## Files

- `goose-antt.json` declares the 8 verification contracts, specification mount, and proof directory.
- `vina_core.goose` implements the verified steric repulsion, repulsion derivative, hydrophobic and hydrogen-bond terms, cutoff mask, weighted energy, pair force, and 16-lane SIMD term step.
- `main.goose` runs the tiled AVX-512 virtual screening engine, `f64` reference check, and `--bench` workload.
- `specs/Lib.antt` defines the binary32 range, force finiteness, and antisymmetry predicates (`UnitF32`, `ValidSurfDist`, `RepulsionRange`, `RepulsionDerivRange`, `VinaEnergyRange`, `ValidForceCoord`, `ValidForceCoeff`, `ForceFinite`, `ForceAntisym`, `ValidSurfDist16`, `TermsRange16`).
- `proofs/` contains the zero-axiom AnTT proof scripts for all 8 contracts.

## Verified Contracts

All 8 contracts in `vina_core.goose` are proved with zero axioms and zero holes against `VinaSpec`.

| Function | Precondition | Proved Property |
| --- | --- | --- |
| `vina_repulsion` | `d` in `[-8, 8]` | `result` in `[0, 64]` and `0 ≤ val d` implies `val result ≡ 0` |
| `vina_repulsion_deriv` | `d` in `[-8, 8]` | `result` in `[-16, 0]` and `0 ≤ val d` implies `val result ≡ 0` |
| `vina_hydrophobic` | `d` in `[-8, 8]` | `result` in `[0, 1]` and `3/2 ≤ val d` implies `val result ≡ 0` |
| `vina_hbond` | `d` in `[-8, 8]` | `result` in `[0, 1]` and `0 ≤ val d` implies `val result ≡ 0` |
| `vina_cutoff_mask` | `IsFinite r2`, `IsFinite rc2` | `result` in `[0, 1]` and `val rc2 ≤ val r2` implies `val result ≡ 0` |
| `vina_weighted_energy` | `g1`, `g2`, `hyd`, `hb`, `is_hyd`, `is_hb` in `[0, 1]`, `rep` in `[0, 64]` | `result` is finite and in `[-1, 64]` |
| `vina_pair_force` | `dx`, `dy`, `dz` in `[-16, 16]`, `coeff` in `[-128, 128]` | Finite `Float3` force and exact componentwise antisymmetry (`ForceAntisym`) under negated `(dx, dy, dz)` |
| `vina_terms_step16` | `ValidSurfDist16 d` | All 16 lanes in `[0, 2]`, with `result.l0 ≡ f32_add (vina_hydrophobic d.l0) (vina_hbond d.l0)` and the same identity on `l15` |

## Benchmark

Latest tracked results from `bench/results.csv` (`baseline`, AMD Ryzen 7 9800X3D, 16 threads for MT):

| Metric | Pure Goose | C11 Baseline (`-O3 -march=native`) |
| --- | --- | --- |
| 1-thread throughput | `1.520 G pairs/s` | `1.340 G pairs/s` |
| 16-thread throughput | `13.090 G pairs/s` | `9.850 G pairs/s` |
| Error metric | `0.000028800` | `0.000028800` |
| Diagnostic | `E=479014.7` | `E=479014.7` |

## Commands

Run all commands from the repository root:

```sh
# Verify all contracts from a fresh cache and recheck in the proved kernel
./upstream/goose-antt/bin/goose-antt verify examples/vina_dock --no-cache --core

# Audit the FFI boundary (0 externs)
./upstream/goose-antt/bin/goose-antt audit examples/vina_dock

# Run the spec linter, boundary fuzzer, and mutation fuzzer
./upstream/goose-antt/bin/goose-antt fuzz examples/vina_dock --max-mutants 16

# Build and run the smoke test or 16-thread benchmark
GOOSE_CC=clang goose build --simd native examples/vina_dock/main.goose -o vina_dock
./vina_dock
GOOSE_THREADS=16 ./vina_dock --bench
```
