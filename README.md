# Goose AnTT examples and benchmarks

> [!WARNING]
> **Experimental project:** This repository is under active development. APIs, file layouts, CLI flags, and behavior may change without notice. It is not intended for production use.

Verified examples, zero-axiom AnTT proofs, GPU compute suites, ray-traced renders, and CPU/GPU benchmarks for [da-z/goose-antt](https://github.com/da-z/goose-antt).

> The core `goose-antt` verifier, GPU shader compiler, and static GPU safety checker live in [da-z/goose-antt](https://github.com/da-z/goose-antt) (mounted here at `upstream/goose-antt/`), and the headless Vulkan 1.4 / Apple Silicon Metal runtime is imported via [da-z/goose-gpu](https://github.com/da-z/goose-gpu) (`da-z/goose-gpu@v0.1.0`). Clone with `git clone --recursive https://github.com/da-z/goose-antt-examples`.

`goose-antt` is a formal verification backend and FFI boundary auditor for [Goose](https://aardappel.github.io/goose/), powered by AnTT (`antt` and the proved kernel `antt-core`). Pure Goose modules covering integer and bit-level logic, exact IEEE 754 `f32`/`f64` arithmetic, slices and folds, `simd for` SIMD kernels, and `par for` chunked loops declare contracts in `goose-antt.json` and prove them with zero axioms and zero holes.

## Package catalog

The repository holds **51 verified example packages** spanning computational science, deep learning, systems programming, and graphics, with 442 zero-axiom contracts, zero holes, and 147 GPU compute shaders:

| Category | Packages (contract count) | Highlights |
| --- | --- | --- |
| Genomics and bioinformatics (6) | `dna_align/` (13), `pair_hmm/` (10), `ctdna_call/` (8), `wfa_align/` (8), `astar_align/` (8*), `phylo_like/` (8) | AVX-512 `u8[64]`/`i16[32]`/`u64[8]` Smith-Waterman, Myers, GATK PairHMM, WFA2, exact A\*PA2, Felsenstein tree pruning |
| Molecular, quantum, and structural biology (7) | `molecular_dynamics/` (16), `quantum_chem/` (10), `pme_electrostatics/` (8), `vina_dock/` (8), `cryo_em/` (8*), `cryo_bnb/` (8*), `protein_evo/` (8*) | GROMACS-style N3L MD, Boys/PBE DFT, PME, Vina, exact Branch-and-Bound Cryo-EM (`10.71×` CPU / `2.79×` GPU), ESM-style evolution |
| Physics, PDEs, and astrophysics (13) | `hodgkin_huxley/` (14), `mc_dose/` (8), `tumor_pde/` (8), `fusion_pic/` (8), `rad_transfer/` (8), `tsunami_swe/` (8), `battery_spme/` (8), `seismic_fdtd/` (8), `cardiac_mono/` (8), `wildfire_spread/` (8), `rkl2_sts/` (8*), `fmm_nbody/` (8*), `multigrid_3d/` (8*) | Rush-Larsen HH, Monte Carlo dose, RKL2 super-time-stepping (`5.42×` GPU), FMM N-body (`34.87×` CPU), 3D Geometric Multigrid (`5.82×` GPU) |
| Climate, imaging, and epidemiology (5) | `ct_recon/` (8), `epi_seir/` (8), `mri_cs/` (8), `climate_gcm/` (8*), `edt_3d/` (8*) | Cone-Beam CT, Compressed-Sensing MRI, exact mass-conserving GCM, $O(N)$ 3D Euclidean Distance Transform |
| Numerical linear algebra, ML, and graphs (13) | `flash_attn/` (8*), `sparse_flash/` (8*), `lowrank_evo/` (8*), `sinkhorn_ot/` (8*), `ssm_hyena/` (8*), `cheb_quantum/` (8*), `pq_ann/` (8*), `var_poisson_cg/` (8*), `nystrom_gp/` (8*), `ppr_push/` (8*), `mla_attn/` (8*), `moe_fused/` (8*), `int4_gemv/` (8*) | Beats FFTW3 and cuFFT (`ssm_hyena`), Meta FAISS (`pq_ann`), POT (`sinkhorn_ot`, `200×`), cuBLAS (`lowrank_evo`, `int4_gemv`), cuSPARSE (`ppr_push`), cuSOLVER (`nystrom_gp`) |
| Deep learning and LLMs (2) | `goose_torch/` (9), `deepseek_v4_core/` (8*) | Pure-Goose GPU training and inference: MNIST (`97.71%` in `325.5 ms`), nanoGPT (`1.25×` vs PyTorch 2.11), Mini-DeepSeek-V3/V4.1-Flash (Tensor Cores + DSpark), pretrained SmolLM2-135M (`768 tok/s`, `3.32×` vs PyTorch eager) |
| Systems and graphics (`anthropics/rattle` specs) (5) | `rounding/` (13), `chunks/` (2), `zlib/` (10), `ray_tracer_pure/` (12), `ray_tracer/` (13, 27 audited externs) | Verified directly against unmodified specifications from [anthropics/rattle](https://github.com/anthropics/rattle) |

*\* Packages marked with `*` enable `"check-non-vacuity": true` with mechanical `*_inhabited` witnesses.*

## Quick start

### Setup

`goose-antt` requires the Goose compiler (`goose` on `PATH`, or `GOOSE_BIN=/path/to/goose`), a C compiler (`clang` or `gcc`), and AnTT (`antt` and `antt-core`) built from `anthropics/rattle`. No Python runtime is required for core verification or Goose builds.

```sh
git clone --recursive https://github.com/da-z/goose-antt-examples.git
cd goose-antt-examples

# 1. Build AnTT from upstream/rattle and install into upstream/goose-antt/bin/
git clone https://github.com/anthropics/rattle.git upstream/rattle
cargo build --release --manifest-path upstream/rattle/antt/Cargo.toml -p antt -p antt-core
mkdir -p upstream/goose-antt/bin
cp upstream/rattle/antt/target/release/antt upstream/rattle/antt/target/release/antt-core upstream/goose-antt/bin/

# 2. Build the native goose-antt verifier and benchmark runner
(cd upstream/goose-antt && GOOSE_CC=clang goose build --simd native src/main.goose -o bin/goose-antt.bin)
mkdir -p bin
GOOSE_CC=clang goose build --simd native bench/main.goose -o bin/goose-bench
```

### Verify, audit, and fuzz packages

```sh
# Run the native verifier self-test suite (parser, soundness, FFI-policy, SIMD rejections)
(cd upstream/goose-antt && GOOSE_CC=clang goose build src/tests.goose -o /tmp/goose-antt-tests && /tmp/goose-antt-tests)

# Check goose_logic directly with antt and antt-core
ANTT_CACHE_DIR=/tmp/goose-logic-cache ./upstream/goose-antt/bin/antt check -j 4 upstream/goose-antt/goose_logic/src
./upstream/goose-antt/bin/antt-core --kernel proved --allow-native-ext nat --show GooseLogic.Tests.all_ok /tmp/goose-logic-cache

# Verify and audit all 51 example packages from a fresh cache
for dir in examples/*/; do
  ./upstream/goose-antt/bin/goose-antt verify "${dir%/}" --no-cache --core
  ./upstream/goose-antt/bin/goose-antt audit "${dir%/}"
done

# Run the built-in spec bug-finder (static linter, 4,096-sample IEEE 754 fuzzer, AnTT mutation fuzzer)
./upstream/goose-antt/bin/goose-antt fuzz examples/rad_transfer --max-mutants 16
./upstream/goose-antt/bin/goose-antt fuzz examples/ct_recon --max-mutants 16
```

Set `GOOSE_ANTT_ROOT` when invoking `goose-antt` from a moved checkout. Remove generated verification caches with `rm -rf examples/*/.goose-antt`.

### Build and run examples

Build any example with `GOOSE_CC=clang goose build --simd native`:

```sh
# Ray tracer (built-in or saved .bin scene to P6 PPM)
GOOSE_CC=clang goose build --simd native examples/ray_tracer/main.goose -o raytracer
GOOSE_THREADS=16 ./raytracer fast stairs 1280 720 --stats > stairs.ppm

# DNA alignment (smoke test + 16-thread GCUPS benchmark)
GOOSE_CC=clang goose build --simd native examples/dna_align/main.goose -o dna_align
GOOSE_THREADS=16 ./dna_align --bench

# Hodgkin-Huxley spiking network (benchmark or voltage waveform PPM)
GOOSE_CC=clang goose build --simd native examples/hodgkin_huxley/main.goose -o hodgkin_huxley
GOOSE_THREADS=16 ./hodgkin_huxley --bench
./hodgkin_huxley --trace trace.ppm

# 3D Lennard-Jones molecular dynamics (NVE conservation + 32,000-atom benchmark)
GOOSE_CC=clang goose build --simd native examples/molecular_dynamics/main.goose -o molecular_dynamics
GOOSE_THREADS=8 ./molecular_dynamics --bench

# GATK Pair-HMM Forward variant-calling engine (262,144 read-haplotype pairs)
GOOSE_CC=clang goose build --simd native examples/pair_hmm/main.goose -o pair_hmm
GOOSE_THREADS=16 ./pair_hmm --bench

# Quantum chemistry Boys F_0..F_4 + DFT PBE XC grid (33.55M points)
GOOSE_CC=clang goose build --simd native examples/quantum_chem/main.goose -o quantum_chem
GOOSE_THREADS=16 ./quantum_chem --bench

# Biomolecular Ewald/PME short-range electrostatics + LJ (33.55M pairs)
GOOSE_CC=clang goose build --simd native examples/pme_electrostatics/main.goose -o pme_electrostatics
GOOSE_THREADS=16 ./pme_electrostatics --bench

# Clinical radiotherapy Monte Carlo dose transport (4.19M photons, 64^3 CT)
GOOSE_CC=clang goose build --simd native examples/mc_dose/main.goose -o mc_dose
GOOSE_THREADS=16 ./mc_dose --bench
```

### Run benchmark suites

`bench/` builds and benchmarks all 44 pure-Goose computational science engines against their portable C11 baselines (`bench/c_baselines/*.c`), tracks results in [`bench/results.csv`](bench/results.csv), classifies runs against the Pareto frontier over `(1T throughput, MT throughput, error metric)` (`DOMINATES`, `PARETO`, `PARITY`, `REGRESSION`), and generates SVG charts in pure Goose (`bench/charts.goose` + `bench/tmpl.goose`):

```sh
# Compare current code against the tracked Pareto frontier (exit 1 on regression with --strict)
./bin/goose-bench run --runs 3 --strict

# Record new Goose + C results to bench/results.csv and regenerate SVG charts
./bin/goose-bench run --runs 3 --record --label my-opt

# Inspect the Pareto frontier, compare snapshots, or regenerate SVG charts
./bin/goose-bench frontier
./bin/goose-bench compare --base baseline --head my-opt
./bin/goose-bench plot

# Upstream SOTA library comparisons (Tier 2), GPU vs CUDA 13.5, and Goose-Torch ML suites
./bench/sota/run_sota.sh
./gpu/run_gpu_bench.sh
./gpu/run_ml_gpu.sh
```

## Computational science benchmarks

Measured on an **AMD Ryzen 7 9800X3D** (8 Zen 5 cores, 16 threads) built with `GOOSE_CC=clang goose build --simd native` (`-O2`, strict IEEE 754 arithmetic with explicit `math::mul_add` FMA in uncontracted driver polynomials, and `checkfree fn` static bounds-check elimination on hot kernels) against hand-written `clang -O3 -march=native -ffp-contract=fast -pthread` AVX-512 C baselines on the same inputs and outputs. All 44 engines are pure Goose using `simd for l in 8`, `16`, `32`, or `64` and `par for` with zero `extern` FFI calls.

![Verified Pure Goose vs Hand-Written AVX-512 C](bench/charts/throughput_vs_c.svg)

![Multi-Core Speedup in Pure Goose](bench/charts/scaling_1t_vs_mt.svg)

*Note: `molecular_dynamics` runs fastest at `GOOSE_THREADS=8` (one thread per physical Zen 5 core matching its 8 periodic slabs) because SMT contention and barrier wakeup latency affect sub-0.3 ms force steps at 16 threads.*

<details>
<summary>Full 47-workload CPU table (pure Goose vs hand-written AVX-512 C11)</summary>

| Example | Workload | Verified pure Goose | Same-algorithm C11 (`-O3`, FMA) | Verified properties (zero axioms) |
| --- | --- | ---: | ---: | --- |
| `examples/dna_align/` (`sw64`) | 131,072 read pairs, 256×256 Smith-Waterman (`u8[64]` + `i16[32]` fallback) | **`1,164.80 GCUPS`** (16T, **`1.76×`** vs C; `137.10` 1T) | `662.80 GCUPS` (16T; `127.90` 1T) | 64-lane `u8` (7-insn cell, 8-row blocking) and 32-lane `i16` SIMD-to-scalar DP equivalence, overflow-free `u8` condition and `i16` fallback soundness, `par for` `revcomp` involution |
| `examples/dna_align/` (`myers64x8`) | 1,048,576 alignments, 64×256 Myers bit-parallel (`u64[8]`, 2-stream) | **`2,849.00 GCUPS`** (16T, **`1.60×`** vs C; `274.00` 1T) | `1,776.20 GCUPS` (16T, `vpternlogq`; `319.20` 1T) | Myers (1999) Theorem 1 across all 8×64 lanes (`myers_advance8`), MSB sign-bit DNA mask selection (`myers_eq_select8`), `pv & mv == 0` invariance, exact row-63 score update |
| `examples/hodgkin_huxley/` | 65,536 neurons × 2,000 steps (`dt = 0.025 ms`, Triple-Padé Rush-Larsen HH) | `11.65–13.24 B neuron-steps/s` (16T; `1.83 B/s` 1T) | `6.69–8.02 B neuron-steps/s` (16T) | Singularity-free `vtrap_patch` positivity, 3-way and 4-way Montgomery batch inversion (`hh_batch_inv3`, `hh_batch_inv4`), rational and fused unclamped `[0, 1]` gating (`gate_step_rat`, `gate_step_fused`, `gate_step_fused16`), `[-77, +50] mV` voltage envelope (`hh_v_inf_ext`) |
| `examples/molecular_dynamics/` | 32,000 Argon atoms × 100 steps (LAMMPS `in.lj` scale, GROMACS 4×8 `GPack16` slab N3L, NVE) | **`142.01 M atom-steps/s`** (8T, **`1.22×`** vs C, **`7.99×`** scaling; `17.77 M/s` 1T) | `116.61 M atom-steps/s` (8T; `18.35 M/s` 1T) | Exact IEEE 754 Newton's 3rd law (`F(-dr) == -F(dr)`) for double-div, single-div, and bit-cast `rsqrt` LJ kernels (`lj_pair_force`, `lj_pair_force_fast`, `lj_pair_force_div_rsqrt`), cutoff continuity at `r = 2.5`, slab and cyclic N3L tournament antisymmetry (`slab_half_keep`, `cyclic_half_keep`), antisymmetric PBC, Velocity-Verlet time-reversibility over `ℝ` |
| `examples/pair_hmm/` | 262,144 GATK read-haplotype pairs (`128 × 160`, 2-row blocked SoA FMA `f32[16]` + `f64` fallback) | **`122.30 GCUPS`** (16T, **`1.03×`** vs C; `17.80` 1T) | `119.00 GCUPS` (16T; `18.70` 1T) | One-step `f32` (`[0, 2^122]`) and `f64` (`[0, 2^502]`) 3-state DP cell finiteness and non-negativity, `f32` underflow trigger (`phmm_needs_f64` at `2^-93`), match/mismatch prior bounds, all-lane `f32[16]` and `f64[8]` bounds with `l0` and last-lane scalar DP equivalence |
| `examples/quantum_chem/` (`boys`) | 33,554,432 ERI shell quartets, Boys `F_0..F_4` (4-pack Montgomery + Estrin `f32[16]`, 0 libm) | **`19.18 B pts/s`** (16T, **`1.19×`** vs C; `2.41 B/s` 1T) | `16.09 B pts/s` (16T; `2.53 B/s` 1T) | Pole-free `[6/6]` Padé `boys_f4_pade` finiteness on `[0, 20]`, downward recursion (`boys_downward_step`, `boys_downward16`) and asymptotic branch (`boys_asymp_f0`, `boys_asymp_step`) non-negativity and bounds |
| `examples/quantum_chem/` (`pbe`) | 33,554,432 Becke 3D quadrature points, DFT PBE XC (`f32[16]`, 0 libm) | **`7.83 B pts/s`** (16T, **`1.37×`** vs C; `671.5 M/s` 1T) | `5.72 B pts/s` (16T; `713.2 M/s` 1T) | Vacuum low-density guard (`pbe_rho_guard >= 2^-40`), Lieb-Oxford exchange bound (`1 <= pbe_fx(s^2) <= 1.805`, covering `binary32(1.804)`), derivative monotonicity (`0 <= pbe_dfx_ds2 <= 1/4`), negative exchange energy (`pbe_x_energy <= 0`), all-lane `pbe_x_step16` bounds with `l0`/`l15` scalar equivalence |
| `examples/pme_electrostatics/` | 33,554,432 biomolecular charged PME + LJ pairs (4-pack Montgomery `const&` `f32[16]`, 0 `vsqrtps`) | **`18.98 G pairs/s`** (16T, **`1.16×`** vs C; `2.73 G/s` 1T) | `16.33 G pairs/s` (16T; `2.46 G/s` 1T) | Pole-free A&S 7.1.26 `pme_as_t` (`[0, 1]`), `pme_erfcx_poly` and `pme_damping` bounds, `pme_elec_coeff`/`pme_lj_coeff` finiteness, cutoff vanishing (`pme_cutoff_mask == 0` for `r2 >= rc2`), exact IEEE 754 Newton's 3rd law (`pme_pair_force`), 16-lane `pme_elec_step16` bounds |
| `examples/mc_dose/` | 4,194,304 clinical MeV photons in 64³ thoracic CT phantom (`f32[16]` SPMD Woodcock + Klein-Nishina) | `149.0–224.1 M photons/s` (16T; `17.8 M/s` 1T) | `98.2–122.1 M photons/s` (16T; `12.8 M/s` 1T, scalar C) | Valid Woodcock probability (`0 <= mc_woodcock_prob <= 1`), Compton energy ratio (`0 <= mc_compton_ratio <= 1`), energy non-increase (`0 <= E' <= E`), non-negative voxel dose (`0 <= E_dep <= E`), `mc_cos_clamp` (`[-1, 1]`), `mc_sin2_from_cos` (`[0, 1]`), 3D voxel bounds (`mc_voxel_in_bounds`), 16-lane `mc_compton_step16` |
| `examples/vina_dock/` | 33,554,432 AutoDock Vina ligand-pose × 512-atom pocket pairs (`f32[16]`, 0 `vsqrtps`, 0 libm) | `13.09 G pairs/s` (16T; `1.52 G/s` 1T) | `9.85 G pairs/s` (16T; `1.35 G/s` 1T) | Steric repulsion non-negativity and `d >= 0` vanishing (`vina_repulsion`), purely repulsive derivative (`vina_repulsion_deriv <= 0`), `[0, 1]` hydrophobic/H-bond invariants (`vina_hydrophobic`, `vina_hbond`), `8.0 Å` cutoff vanishing (`vina_cutoff_mask`), `[-1, 64]` weighted energy (`vina_weighted_energy`), exact IEEE 754 Newton's 3rd law (`vina_pair_force`), 16-lane `vina_terms_step16` |
| `examples/ctdna_call/` | 4,194,304 cfDNA loci × 8 VAFs = 33.55M Beta-Binomial evals (4-way Montgomery + Estrin log `f32[16]`) | **`6,255.0 M evals/s`** (16T, **`1.01×`** vs C; `883.1 M/s` 1T) | `6,212.2 M evals/s` (16T; `896.4 M/s` 1T) | `[0, 1]` effective alt-read probability (`ctdna_eff_prob`, `ctdna_eff_prob16`), non-negative bounded `ctdna_log1p_exp_neg`, overflow-free log-sum-exp (`max(a, b) <= ctdna_lse2 <= max(a, b) + 1`), bounded LOD (`ctdna_lod_score`), VAF clamp (`ctdna_vaf_clamp`), Beta-Binomial shape positivity (`ctdna_bb_alpha`), rational sigmoid (`ctdna_posterior_prob`) |
| `examples/wfa_align/` (`wfa2`) | 32,768 × 1,024-bp long-read affine-gap WFA2 (`x=4, o=6, e=2`, SNPs + indels, `checkfree` `i32[16]` + `ctz` LCP) | `5,074.8 K reads/s` (16T; `652.0 K/s` 1T) | `4,057.7 K reads/s` (16T; `576.3 K/s` 1T) | Exact WFA2 insertion, deletion, and match/mismatch wavefront dominance (`wfa_next_i`, `wfa_next_d`, `wfa_next_m`) and 16-diagonal `wfa_next_m16` dominance with `l0`/`l15` scalar equivalence |
| `examples/wfa_align/` (`chain`) | 16,384 × 512 Minimap2-style anchor chaining DP (`i32[16]`, 64-anchor window) | `1,084.2 M anchors/s` (16T; `108.0 M/s` 1T) | `972.0 M anchors/s` (16T) | Non-overlapping anchor gain bounds (`chain_alpha`, `chain_alpha16`), non-negativity and symmetry of diagonal gap (`chain_gap_diff`), candidate score envelope (`chain_step_score`) |
| `examples/tumor_pde/` | 128³ coupled 3D Fisher–KPP tumor + oxygen PDE × 40 steps = 83.9M voxel-steps (`checkfree` FMA `f32[16]`) | **`9.64 G vox-steps/s`** (16T, **`1.32×`** vs C; `1.20 G/s` 1T) | `7.33 G vox-steps/s` (16T; `1.61 G/s` 1T) | 3D explicit CFL guard (`pde_cfl_ok`), finite clamped 7-point 3D stencil (`0 <= pde_diffuse_7pt <= 1`, `pde_diffuse_step16`), exact IEEE 754 diffusive flux antisymmetry (`pde_flux`), Fisher–KPP proliferation bounds (`pde_fisher_growth`), `[0, 1]` reaction invariance (`pde_tumor_react`, `pde_oxygen_react`, `pde_clamp01`) |
| `examples/fusion_pic/` | 1,048,576 magnetized plasma particles × 32 steps = 33.55M relativistic Boris steps (`f32[16]`, 2-way Montgomery) | `11.38 G p-steps/s` (16T; `0.94 G/s` 1T) | `7.36 G p-steps/s` (16T; `0.87 G/s` 1T) | Pole-free Cayley denominator (`boris_inv_denom` in `[1/64, 1]`), bounded rotation vector (`boris_s_vec`), half-acceleration bounds (`boris_half_accel`), exact IEEE 754 cross-product antisymmetry (`boris_cross_comp`), relativistic `gamma^2 >= 1` (`boris_gamma_sq`, `boris_gamma_sq16`), bounded Boris rotation (`boris_rot_x`), periodic box wrap (`pic_wrap_pos`) |
| `examples/phylo_like/` | 2,097,152 sites × 15 internal tree nodes = 31.46M Felsenstein node-sites (`f32[16]`, 16-taxon K80/HKY85) | `18.67 G node-sites/s` (16T; `2.28 G/s` 1T) | `14.03 G node-sites/s` (16T; `2.06 G/s` 1T) | Jukes-Cantor transition probability bounds (`phylo_jc_diag` in `[1/4, 1]`, `phylo_jc_off` in `[0, 1/4]`), 4-state Markov dot (`phylo_dot4`), node/site likelihood bounds (`phylo_node_state`, `phylo_site_like`), `2^-16` underflow detector (`phylo_needs_rescale`), `2^16` rescaling (`phylo_rescale_up`), 16-site `phylo_prune_step16` |
| `examples/rad_transfer/` | 1,048,576 columns × 64 atmospheric layers = 67.11M layer-columns (4-pack Montgomery Adding-Doubling `f32[16]`) | **`16.80 G layer-cols/s`** (16T, **`1.06×`** vs C; `1.77 G/s` 1T) | `15.90 G layer-cols/s` (16T; `2.18 G/s` 1T) | Two-stream scattering realizability (`rad_gamma1` in `[1/8, 2]`, `rad_gamma2 <= rad_gamma1`), pole-free denominators (`rad_two_stream_denom >= 1/16`, `rad_add_denom` in `[1/16, 1]`), reflectance monotonicity (`rad_add_refl >= r1`), transmittance (`rad_add_trans`), strict IEEE 754 energy conservation (`0 <= R_tot + T_tot <= 1`, `rad_add_energy`), `rad_add_denom16` |
| `examples/ct_recon/` | 128³ 3D Cone-Beam CT × 128 ramp-filtered projections = 268.4M voxel-projections (`checkfree` ZMM-pinned `f32[16]`) | **`9.46 G vox-proj/s`** (16T, **`1.20×`** vs C; `1.08 G/s` 1T) | `7.86 G vox-proj/s` (16T; `1.09 G/s` 1T) | Pole-free perspective denominator (`fdk_proj_denom` in `[1, 20]`, `fdk_proj_denom16`), inverse-square weight (`fdk_inv_w_sq` in `[0, 256]`), detector coordinates (`fdk_det_coord`), convex bilinear resampling (`fdk_lerp1`, `fdk_bilerp`), voxel accumulation (`fdk_voxel_accum`), detector bounds guard (`fdk_in_detector`) |
| `examples/tsunami_swe/` | 512×512 coastal shelf + dry-beach 2D shallow-water tsunami × 128 steps = 33.55M cell-steps (`checkfree` 16-wide, 5-way Montgomery) | **`4.30 G cell-steps/s`** (16T, **`1.05×`** vs C; `0.57 G/s` 1T) | `4.08 G cell-steps/s` (16T; `0.62 G/s` 1T) | Symmetric bathymetry (`swe_z_star`), Audusse positivity-preserving reconstruction (`0 <= swe_h_recon <= h`, `swe_h_recon16`), Kurganov–Petrova velocity (`swe_desing_vel`), lake-at-rest well-balanced Rusanov mass flux (`swe_rusanov_h_flux`), momentum flux (`swe_rusanov_hu_flux`), depth update (`swe_depth_update`), CFL guard (`swe_cfl_ok`) |
| `examples/battery_spme/` | 262,144 Li-ion particles × 16 spherical shells × 256 steps = 1.07B shell-steps (`checkfree` `f32[16]`, SPMe + Butler–Volmer) | `225.72 G shell-steps/s` (16T; `19.50 G/s` 1T) | `143.35 G shell-steps/s` (16T; `17.09 G/s` 1T) | Lithium stoichiometry bounds (`batt_stoich_clamp` in `[1/64, 63/64]`), positive exchange current (`batt_j0_sq >= 1/512`, `batt_j0_sq16`), exact IEEE 754 Butler–Volmer and Fickian flux antisymmetry (`batt_bv_sinh_poly`, `batt_radial_flux`), shell update (`batt_shell_update`), `[3.0, 4.5] V` OCV (`batt_ocv_poly`), CFL guard (`batt_cfl_ok`) |
| `examples/seismic_fdtd/` | 128×128×64 3D Virieux staggered-grid elastic crust × 40 steps = 41.94M cell-steps (`checkfree`, 9-field) | `4.23 G cell-steps/s` (16T; `0.70 G/s` 1T) | `2.65 G cell-steps/s` (16T; `0.67 G/s` 1T) | 3D elastic CFL guard (`seis_cfl_ok`), staggered FD antisymmetry (`seis_diff_fd`), velocity and Hooke's-law stress bounds (`seis_vel_step`, `seis_vel_step16`, `seis_normal_stress_step`, `seis_shear_stress_step`), PML non-amplification (`|seis_pml_damp| <= |u|`), non-negative KE (`seis_ke_density`) |
| `examples/cardiac_mono/` | 128×128×64 3D anisotropic Aliev–Panfilov myocardium × 64 steps = 67.11M voxel-steps (`checkfree` 2-way Montgomery) | **`19.15 G vox-steps/s`** (16T, **`1.09×`** vs C; **`3.21 G/s`** 1T) | `17.58 G vox-steps/s` (16T; `3.18 G/s` 1T) | Diffusion CFL (`card_cfl_ok`), gap-junction flux antisymmetry (`card_diff_flux`), transmembrane potential `[0, 1]` invariance (`card_clamp01`, `card_u_step`, `card_u_step16`), resting equilibrium (`card_ap_react`), recovery rate (`card_eps_rate >= 1/64`), `[0, 4]` recovery gate (`card_v_step`) |
| `examples/wildfire_spread/` | 256×256 Rothermel surface fire + 2D upwind smoke plume × 128 steps = 8.39M cell-steps (`checkfree`) | `7.94 G cell-steps/s` (16T; `1.33 G/s` 1T) | `6.31 G cell-steps/s` (16T; `1.29 G/s` 1T) | 2D CFL (`wf_cfl_ok`), Rothermel cubic moisture damping `[0, 1]` (`wf_moisture_damp`), non-negative spread rate (`wf_rothermel_ros`), monotone fuel consumption (`wf_fuel_burn`, `wf_fuel_burn16`), upwind smoke flux (`wf_smoke_flux`), bounded smoke/temperature updates (`wf_smoke_step`, `wf_temp_step`) |
| `examples/epi_seir/` | 65,536 metapopulation SEIR scenarios × 365 days = 23.92M region-days (register-resident `checkfree`, Padé(1,1)) | `42.43 G reg-days/s` (16T; `2.91 G/s` 1T) | `40.75 G reg-days/s` (16T; `2.79 G/s` 1T) | Monotone Padé(1,1) probability `[0, 1]` (`epi_prob_step`), disease-free FOI (`epi_foi`), bounded compartment flows `0 <= d <= comp` (`epi_flow`, `epi_flow16`), susceptible depletion (`epi_s_next`), `[0, 1]` compartment invariance (`epi_e_next`, `epi_i_next`), immunity accumulation (`epi_r_next`) |
| `examples/mri_cs/` | 512×512 Shepp-Logan phantom 4× undersampled FISTA CS-MRI × 32 iters = 8.39M pixel-iters (4-barrier fused SIMD FFT + Haar + TV) | **`367.90 M pix-iters/s`** (16T, **`1.29×`** vs C; **`51.50 M/s`** 1T) | `284.70 M pix-iters/s` (16T; `35.60 M/s` 1T) | L1 soft-thresholding shrinkage & deadzone (`mri_soft_thresh`, `mri_soft_thresh16`), orthonormal Haar (`mri_haar_lo`, `mri_haar_hi`), k-space DC projection (`mri_dc_step`), FISTA Nesterov momentum (`mri_nesterov_extrap`), TV divergence (`mri_tv_step`), `[0, 64]` magnitude projection (`mri_mag_clamp`) |
| `examples/cryo_em/` | 16,384 noisy CTF Cryo-EM particles × 512 refs × 128 shells = 1.07B cmps (4-particle blocked `checkfree`) | **`271.75 G cmp/s`** (16T, **`1.38×`** vs C; **`32.28 G/s`** 1T) | `197.47 G cmp/s` (16T; `22.91 G/s` 1T) | Exact-DC CTF phase (`cryo_ctf_phase`), CTF amplitude (`cryo_ctf_amp`), Padé(0,1) B-factor envelope (`cryo_envelope`), Wiener filter (`cryo_wiener_filter`, `cryo_wiener_filter16`), residual (`cryo_sq_diff`), log-likelihood weight (`cryo_log_weight`), FSC ratio (`cryo_fsc_term`), non-vacuity witnesses |
| `examples/protein_evo/` | AlphaFold2/3 Evoformer triangle multiplicative update (`N=256, C=64 = 1.07B` MACs, fused `par for` 4-row `checkfree` + IPA) | **`259.27 G tri-mac/s`** (16T, **`1.67×`** vs C; **`34.26 G/s`** 1T) | `155.64 G tri-mac/s` (16T; `31.46 G/s` 1T) | Rational sigmoid (`evo_sigmoid_pade`, `evo_sigmoid_pade16`), gated projection (`evo_gate_proj`), triangle pair term (`evo_tri_term`), LayerNorm denominator (`evo_ln_denom`), 3D IPA squared distance (`evo_dist_sq`), IPA spatial logit (`evo_ipa_logit`), gated residual (`evo_res_update`), non-vacuity witnesses |
| `examples/flash_attn/` | Online-Softmax FlashAttention-2 (`H=32, T=512, D=64`, `Bc=32` `O(T)` mem, 4-row `checkfree`) | `515.28 GFLOP/s` (16T; `58.57` 1T) | `441.02 GFLOP/s` (16T; `46.69` 1T) | Exact causal masking (`fa_causal_score`), running-max dominance (`fa_online_max`, `fa_online_max16`), overflow-free rescaling shift (`fa_rescale_shift`), pole-free denominator (`fa_online_denom`), online accumulator (`fa_online_acc`), output normalization (`fa_final_norm`), backward `dS` (`fa_bwd_ds`), non-vacuity witnesses |
| `examples/rkl2_sts/` | RKL2 super-time-stepping 3D Neumann diffusion (`128×128×64`, `T=144.0`, `3×36 = 108` stages vs `960` Euler) | **`112.11 G eff-vox-steps/s`** (16T, **`3.44×`** vs C Euler; **`19.72 G/s`** 1T) | `32.61 G eff-vox-steps/s` (16T; `6.14 G/s` 1T) | Legendre stage weights (`rkl2_b_coeff`, `rkl2_w1`), super-CFL gate (`rkl2_super_cfl_ok`), delta-form 7-pt Laplacian and 3-term stages with exact IEEE 754 constant-field equilibrium (`rkl2_laplacian_7pt`, `rkl2_stage1_step`, `rkl2_stage_step`, `rkl2_stage_step16`), Strang `[0, 1]` reaction (`rkl2_strang_react`), non-vacuity witnesses |
| `examples/cryo_bnb/` | Branch-and-Bound Cryo-EM orientation matching (`16,384 × 2,048 × 128 = 4.29B` eq. cmps, `98.44%` pruned, exact argmax) | **`3,717.94 G eff-cmp/s`** (16T, **`10.71×`** vs C AVX-512, **`8.03×`** scaling; **`463.27 G/s`** 1T) | `347.17 G eff-cmp/s` (16T; `44.87 G/s` 1T) | Residual (`bnb_sq_diff`, `bnb_sq_diff16`), exact IEEE 754 monotone partial-distance accumulation (`bnb_partial_monotone`) and early-exit gate (`bnb_partial_prune`), Reverse Triangle Inequality lower bound (`bnb_tri_lb`) and cluster pruning (`bnb_cluster_prune`, `bnb_sq_prune_gate`), monotone best update (`bnb_best_update`), non-vacuity witnesses |
| `examples/astar_align/` | A\*PA2 seed-heuristic long-read aligner (`512 × 32,768` bp PacBio HiFi, `3.82×` fewer states than WFA, exact edit distance) | **`31.74 K reads/s`** (16T, **`1.28×`** vs C11 WFA; **`4.97 K/s`** 1T) | `24.86 K reads/s` (16T; `3.77 K/s` 1T) | Admissible gap heuristic (`astar_gap_h`, `astar_gap_h16`), combined heuristic dominance (`astar_combine_h`), overflow-free $f$-score (`astar_f_score`), sound A\* pruning gate (`astar_prune_ok`), exact goal termination (`astar_goal_f`), monotone diagonal reach (`astar_diag_reach`), seed-heuristic consistency (`astar_seed_next_h`), non-vacuity witnesses |
| `examples/sparse_flash/` | Certified Cauchy-Schwarz Sparse FlashAttention (`H=16, T=2,048, D=64`, `97.52%` pruned, `max_err = 4.6e-5`) | **`5,234.65 G eff-FLOP/s`** (16T, **`20.21×`** vs C AVX-512; **`853.55 G/s`** 1T) | `259.02 G eff-FLOP/s` (16T; `38.48 G/s` 1T) | Cauchy-Schwarz block upper bound (`sf_cs_upper`, `sf_cs_upper16`), certified pruning gate (`sf_prune_gate`), running-max dominance (`sf_online_max`), shift (`sf_shift_nonpos`), denominator (`sf_denom_pos`), certified $L_1$ error budget (`sf_err_budget`), normalization (`sf_final_norm`), non-vacuity witnesses |
| `examples/fmm_nbody/` | $O(N \log N)$ Morton-sorted multipole tree electrostatics (`N=32,768`, `theta=0.5`, end-to-end sort+tree+eval, `rel_err = 0.14%`) | **`115.75 G eff-pairs/s`** (16T, **`34.87×`** vs C Direct; **`18.12 G/s`** 1T, **`38.56×`**) | `3.32 G eff-pairs/s` (16T; `0.47 G/s` 1T) | Zero-`sqrt` MAC gate (`fmm_mac_accept`), softened $r^2$ (`fmm_soft_r2`, `fmm_soft_r2_16`), $1/r^3$ pair coeff (`fmm_pair_coeff`), zero-displacement identity (`fmm_pair_force_x`), monopole charge (`fmm_monopole_q`), convex COM containment (`fmm_com_blend`), potential term (`fmm_pot_term`), non-vacuity witnesses |
| `examples/multigrid_3d/` | $O(N)$ 6-level geometric multigrid V-cycle 3D Poisson (`128^3 = 2.10M` voxels, Split Red-Black, `5 V(1,1)`, `rel_res = 4.89e-3`) | **`129.78 G eff-vox-steps/s`** (16T, **`4.98×`** vs C RB-SOR; **`24.90 G/s`** 1T, **`5.93×`**) | `26.05 G eff-vox-steps/s` (16T; `4.20 G/s` 1T) | Exact-equilibrium Red-Black smoother (`mg_rbgs_step`, `mg_rbgs_step16`), 7-pt residual (`mg_residual_7pt`), convex 8-pt restriction (`mg_restrict_8pt`), prolongation (`mg_prolong_add`), trilinear blend (`mg_trilin_blend`), squared residual (`mg_res_sq`), zero-`sqrt` convergence gate (`mg_converged`), non-vacuity witnesses |
| `examples/lowrank_evo/` | $O(N^2 r C)$ 2-hash CountSketch Evoformer triangle update (`N=512, C=64, r=24`, `17.18B` dense FLOPs, `rel_err = 0.0124`) | **`3,482.29 G eff-FLOP/s`** (16T, **`17.00×`** vs C Dense; **`658.75 G/s`** 1T, **`24.13×`**) | `204.83 G eff-FLOP/s` (16T; `27.31 G/s` 1T) | Identity-preserving CountSketch (`lre_sketch_step`), Gram-Schmidt projection (`lre_orth_step`), vector scaling (`lre_vec_scale`), low-rank MAC (`lre_rank_mac`, `lre_rank_mac16`), Pythagorean residual floor (`lre_resid_var`), certified Frobenius bound (`lre_frob_bound`), zero-`sqrt` rank gate (`lre_rank_ok`), non-vacuity witnesses |
| `examples/climate_gcm/` | Semi-implicit shallow-water spectral atmospheric GCM (`256×256`, `128` SI steps, `dt=2.0`, 16-row AVX-512 2D FFT, `mass_err = 0.0`) | **`9.06 G eff-cell-stages/s`** (16T, **`1.46×`** vs C RK2; **`2.32 G/s`** 1T, **`1.75×`**) | `6.19 G eff-cell-stages/s` (16T; `1.33 G/s` 1T) | Pole-free Helmholtz denominator (`gcm_helmholtz_denom`), contractive spectral filter (`gcm_helmholtz_solve`, `gcm_helmholtz_solve16`), Coriolis updates (`gcm_coriolis_u`, `gcm_coriolis_v`), continuity RHS (`gcm_div_rhs`), velocity gradient (`gcm_vel_grad`), non-negative energy (`gcm_energy_cell`), non-vacuity witnesses |
| `examples/sinkhorn_ot/` | $O(N r)$ Nyström-Sinkhorn single-cell optimal transport (`B=16, N=1,024, r=32`, `64` iters, `marg_err = 2.9e-7`, `w2_err = 0.07%`) | **`5,163.74 G eff-FLOP/s`** (16T, **`71.46×`** vs C Dense; **`816.32 G/s`** 1T, **`153.96×`**) | `72.26 G eff-FLOP/s` (16T; `5.30 G/s` 1T) | Non-negative 3D cost (`ot_sq_dist3`), Padé Gibbs kernel (`ot_gibbs_pade`, `ot_gibbs_pade16`), Sinkhorn scaling (`ot_sinkhorn_scale`), Nyström dot (`ot_nystrom_dot`), $L_1$ marginal error (`ot_marg_err`), cost term (`ot_cost_term`), convergence gate (`ot_converged`), non-vacuity witnesses |
| `examples/ssm_hyena/` | $O(L \log L)$ fused R2C Radix-4⁶ FFT S4/Hyena long-range SSM (`B=512, L=4,096`, `8.59B` FLOPs, `max_err = 2.9e-10`) | **`14,560.30 G eff-FLOP/s`** (`14.56 T`, 8T, **`23.03×`** vs C Direct / **`1.11×`** vs FFTW3 8T; **`2,658.26 G/s`** 1T, **`30.20×`** vs C / **`1.21×`** vs FFTW3) | `632.14 G eff-FLOP/s` (8T; `88.01 G/s` 1T) | Contractive impulse decay (`ssm_kernel_decay`), complex spectral products (`ssm_cmul_re`, `ssm_cmul_im`), radix-2 butterflies (`ssm_bfly_add`, `ssm_bfly_sub`), Hyena gates (`ssm_hyena_gate`, `ssm_hyena_gate16`), causal zero-padding (`ssm_causal_mask`), non-vacuity witnesses |
| `examples/cheb_quantum/` | Tal-Ezer and Kosloff Chebyshev quantum propagator (`512×512`, `T=32.0`, `K=84` vs `512` RK4 stages, `norm_err = 1.95e-7`) | **`54.46 G eff-site-stages/s`** (16T, **`4.48×`** vs C RK4; **`10.58 G/s`** 1T, **`4.00×`**) | `12.16 G eff-site-stages/s` (16T; `2.64 G/s` 1T) | Spectral rescaling (`qm_ham_scale`), constant-eigenstate-zero 5-pt Laplacian (`qm_laplacian_5pt`), Chebyshev recurrence (`qm_cheb_step`, `qm_cheb_step16`), Bessel accumulation (`qm_bessel_accum`), unitary phase rotation (`qm_phase_re`, `qm_phase_im`), Born probability (`qm_prob_density`), non-vacuity witnesses |
| `examples/pq_ann/` | Coarse-to-fine `IVF256-PQ16×4` + certified exact 1-NN rerank (`Q=2,048, N=65,536, D=128`, `99.9985%` pruned, exact `idx_sum = 65957811`) | **`62,258.27 G eff-FLOP/s`** (`62.26 T`, 16T, **`1,009×`** vs C Brute-Force / **`1.05×`** vs FAISS; **`7,268.43 G/s`** 1T, **`870.7×`** vs C) | `61.70 G eff-FLOP/s` (16T; `8.35 G/s` 1T) | Subspace squared diff (`pq_sub_sq`), monotone ADC LUT accumulation (`pq_lut_accum`, `pq_lut_accum16`), zero-`sqrt` parallelogram lower bound (`pq_cert_lb`), certified pruning gate (`pq_can_prune`), monotone exact update (`pq_exact_update`), residual norm (`pq_res_sq_accum`), LUT bounds (`pq_code_valid`), non-vacuity witnesses |
| `examples/var_poisson_cg/` | Matrix-free heterogeneous 3D elliptic PCG (`128×128×64`, `7.34M` nnz, 64 iters, `rel_res = 0.2819`) | **`32.89 G eff-nnz/s`** (16T, **`1.98×`** vs C CSR / **`12.1×`** vs SciPy; **`8.11 G/s`** 1T, **`3.30×`** vs C / **`2.99×`** vs SciPy) | `16.61 G eff-nnz/s` (16T; `2.46 G/s` 1T) | Strict ellipticity clamp (`cg_coeff_clamp`), constant-state-zero conservative flux (`cg_div_flux`), pole-free CG scalars (`cg_alpha_safe`, `cg_beta_safe`), AXPY (`cg_axpy`, `cg_axpy16`), Jacobi preconditioner (`cg_jacobi_precond`), squared residual (`cg_res_sq`), non-vacuity witnesses |
| `examples/nystrom_gp/` | Nyström-Woodbury Gaussian Process / kernel ridge (`N=4,096, M=1,024, D=16, r=256`, `rmse = 0.0573`) | **`28,170.48 G eff-FLOP/s`** (`28.17 T`, 8T, **`1,043.8×`** vs C Cholesky / **`630.6×`** vs SciPy; **`7,831.87 G/s`** 1T, **`1,747×`** vs C / **`175.3×`** vs SciPy) | `26.99 G eff-FLOP/s` (8T; `4.48 G/s` 1T) | Squared distance (`gp_sq_dist_accum`), Padé RBF kernel (`gp_rbf_pade`, `gp_rbf_pade16`), Gram MAC (`gp_gram_mac`), SPD ridge diagonal (`gp_ridge_diag`), safe Cholesky pivot/off-diag (`gp_chol_diag_safe`, `gp_chol_offdiag`), predictive MAC (`gp_pred_mac`), non-vacuity witnesses |
| `examples/edt_3d/` | Exact division-free $O(N)$ 3D Euclidean Distance Transform (`128³ = 2.10M` voxels, bit-exact `d2_sum = 789336940`, `err = 0.0`) | **`0.877 G vox/s`** (`2.39 ms`, 16T, **`4.37×`** vs C11 FH / **`96.4×`** vs SciPy; **`0.087 G/s`** 1T, **`4.35×`** vs C / **`9.6×`** vs SciPy) | `0.201 G vox/s` (16T; `0.020 G/s` 1T) | Parabola eval (`edt_sq_eval`, `edt_parabola_val`), division-free cross-multiplication hull predicates (`edt_cross_pop`, `edt_advance_check`), Pass-1 binary sweep (`edt_step_dist`, `edt_min_sq`, `edt_min_sq16`), INF clamp (`edt_clamp_inf`), non-vacuity witnesses |
| `examples/ppr_push/` | Andersen-Chung-Lang Local-Push Personalized PageRank (`V=262,144, E=4.19M, Q=16`, `l1_err = 0.0020`, `mass = 15.968`) | **`8,925.18 G eff-edges/s`** (`0.48 ms`, 16T, **`29.03×`** vs C Power Iter / **`1,074×`** vs SciPy; **`881.58 G/s`** 1T, **`20.2×`** vs C / **`106.1×`** vs SciPy) | `307.49 G eff-edges/s` (16T; `43.68 G/s` 1T) | Monotone PPR absorption (`ppr_add_prob`), outgoing push mass (`ppr_push_msg`), residual accumulation (`ppr_accum_res`, `ppr_accum_res16`), threshold gate (`ppr_can_push`), L1 error cert (`ppr_l1_cert`), power/teleport steps (`ppr_power_step`, `ppr_teleport`), non-vacuity witnesses |
| `examples/mla_attn/` | DeepSeek Multi-Head Latent Attention decode (`B=16, H=16, L=4096, d_c=64`, `16.8 MB` vs `536.9 MB` MHA, exact `< 2e-6`) | **`338.40 G eff-FLOP/s`** (`0.79 ms`, 16T, **`10.48×`** vs C MHA / **`1.84×`** vs PyTorch RTX 5080 SDPA; **`40.91 G/s`** 1T, **`4.90×`** vs C) | `32.28 G eff-FLOP/s` (16T; `8.35 G/s` 1T) | Query absorption (`mla_absorb_mac`), logit scaling (`mla_score_scale`), Padé exp (`mla_exp_pade`), online-softmax rescale (`mla_online_rescale`, `mla_online_rescale16`), safe denom (`mla_norm_denom`), output proj (`mla_out_proj`), latent clamp (`mla_latent_clamp`), non-vacuity witnesses |
| `examples/moe_fused/` | Fused Top-2 MoE + SwiGLU FFN (`N=1024, D=256, H_ff=512, E=8`, expert-grouped 8-token AVX-512 GEMM) | **`936.17 GFLOP/s`** (`1.73 ms`, 16T, **`3.08×`** vs C / **`1.37×`** vs PyTorch RTX 5080; **`151.25 G/s`** 1T, **`3.15×`** vs C) | `303.75 GFLOP/s` (16T; `47.94 G/s` 1T) | Bounded MAC (`moe_mac`), Padé softmax (`moe_exp_pade`, `moe_gate_weight`), rational sigmoid (`moe_sigmoid_pade`), fused SwiGLU (`moe_swiglu`, `moe_swiglu16`), Top-2 combine (`moe_combine2`), activation clamp (`moe_act_clamp`), non-vacuity witnesses |
| `examples/int4_gemv/` | Register-fused INT4 (`W4A32`) quantized LLM decode GEMV (`M=8192, K=4096, G=32`, `20.97 MB` L3-resident vs `134.22 MB` FP32) | **`469.38 G eff-FLOP/s`** (`0.143 ms/tok`, 16T, **`7.29×`** vs C FP32 / **`2.25×`** vs PyTorch RTX 5080 / **`1.04×`** vs cuBLAS RTX 5080; **`70.09 G/s`** 1T, **`6.30×`** vs C) | `64.42 G eff-FLOP/s` (16T; `11.12 G/s` 1T) | Signed nibble centering (`q4_center_i32`), bounded dequant (`q4_dequant`), raw and group MAC (`q4_raw_mac`, `q4_group_mac`, `q4_raw_mac16`), safe clamps (`q4_act_clamp`, `q4_scale_clamp`), non-negative quant error (`q4_abs_err`), non-vacuity witnesses |

</details>

<details>
<summary>Runtime diagnostic parity across all 44 CPU engines</summary>

| Engine | Verified runtime diagnostic against C and reference baselines |
| --- | --- |
| `dna_align` | `sw_sum = 15055134`, `my_sum = 201989600` |
| `hodgkin_huxley` | `spikes = 245760`, `v10 = [-75.1, 40.3] mV` |
| `molecular_dynamics` | NVE energy drift `dE/E = 2.4e-5`, momentum drift `\|p\|/N < 1e-7` |
| `pair_hmm` | Exact log-likelihood sum `-7897196.0`, `ref_max_err = 6e-7` |
| `quantum_chem` | `boys_max_err = 5.1e-7`, `pbe_max_rel = 8.7e-7` |
| `pme_electrostatics` | `ref_max_rel = 3.76e-5`, checksum `1006358336.0` |
| `mc_dose` | Exact energy conservation `E_err = 0.0000000`, `dep_frac = 0.3689` |
| `vina_dock` | `E = 479014.7`, `ref_max_err = 2.9e-5` |
| `ctdna_call` | Exact `calls = 117248` |
| `wfa_align` | Exact Gotoh DP score parity, `chn_sum = 131429632` |
| `tumor_pde` | `mass_err = 0.0000000`, `tumor_mass = 4144.9` |
| `fusion_pic` | `B_dE/E = 0.0000000`, `KE = 809677.0` |
| `phylo_like` | Exact `ll = -19473202.7`, `ref_max_rel = 2.8e-6` |
| `rad_transfer` | Exact `sum_R = 215165.1`, `max_RT = 0.466044`, `ref_max_err = 5e-7` |
| `ct_recon` | Exact `sum = 16639.9`, `ref_max_err = 1e-7` |
| `tsunami_swe` | Exact `lake_err = 0.0000000`, `vol_err = 0.0000000` (`vol = 1851345.9`) |
| `battery_spme` | `li_err = 4e-7`, `ref_max_err = 4.7e-6` (`v_avg = 3.7595 V`) |
| `seismic_fdtd` | Exact `eq_err = 0.0000000`, `ke = 1.34` |
| `cardiac_mono` | Exact `rest_err = 0.0000000`, `u_sum = 54315.5` |
| `wildfire_spread` | Exact `eq_err = 0.0000000`, `burned = 2442.4`, `smoke = 4884.8` |
| `epi_seir` | Exact `dfe_err = 0.0000000`, `pop_err = 5.1e-6`, `r_sum = 63632.8` |
| `mri_cs` | Exact `PSNR: 25.93 -> 27.33 dB`, `sum = 64084.9` |
| `cryo_em` | Exact `acc = 99.88%`, `fsc = 0.3646`, `ll_sum = -7857.9` |
| `protein_evo` | Exact `z_sum = 215.5`, `ipa = 101.7` |
| `flash_attn` | Exact `o_sum = -265.6`, `bwd = 0.02`, `max_err = 1e-7` |
| `rkl2_sts` | Exact `eq_err = 0.0`, `mass = 524287.99` (exact `524288.0`) |
| `cryo_bnb` | Exact `ref_sum = 16768999`, `d2_sum = 2832.8` (`100.00%` brute-force argmax parity) |
| `astar_align` | Exact `ed_sum = 168484` (`3.82×` fewer diagonal states than WFA) |
| `sparse_flash` | Certified `max_err = 4.6e-5`, `o_sum = 2258.1` (`97.52%` KV blocks pruned) |
| `fmm_nbody` | `pot_sum = 47219.2` (exact `47219.9`, `0.0015%` global error, `rel_err = 0.00144`) |
| `multigrid_3d` | `u_sum = 552683.5` (exact `553482.9`, `rel_res = 4.89e-3` vs Optimal RB-SOR `2.72e-2`) |
| `lowrank_evo` | `z_sum = -142.53` (exact `-143.7`, `rel_err = 0.0124`, `64/64` certified channels) |
| `climate_gcm` | Exact `mass_err = 0.0`, `energy = 1203.8` |
| `sinkhorn_ot` | `w2_sum = 9.6878` (exact `9.6806`, `0.074%` error, `marg_err = 2.9e-7`, `16/16` converged) |
| `ssm_hyena` | `y_l2 = 1.308286`, `max_err = 2.6e-10` vs direct $O(L^2)$ |
| `cheb_quantum` | `mean_x = 187.071758`, `norm_err = 1.95e-7` vs RK4 `187.071737` |
| `pq_ann` | Bit-exact `idx_sum = 65957811`, `d2_sum = 218.673`, `99.9985%` pruned, `0` mismatches |
| `var_poisson_cg` | `u_sum = 279835.8`, `rel_res = 0.2819` vs CSR `279837.3` |
| `nystrom_gp` | `pred_sum = 161.091`, `rmse = 0.0573` vs exact GP `164.077` |
| `edt_3d` | Bit-exact `d2_sum = 789336940`, `max_d2 = 4320`, `0` voxel mismatches vs SciPy |
| `ppr_push` | `mass = 15.968 / 16.0`, `l1_err = 0.0020` |
| `mla_attn` | Exact algebraic `out_sum = 0.232452`, `l2 = 0.281733`, `< 2e-6` vs uncompressed MHA |
| `moe_fused` | Exact `y_sum = -0.633452`, `l2 = 2.624921` |
| `int4_gemv` | Exact `y_sum = 368.3295`, `l2 = 99.987727` |

</details>

### Upstream SOTA library comparisons (Tier 2)

[`bench/sota/run_sota.sh`](bench/sota/run_sota.sh) clones and builds official upstream libraries natively (`clang -O3 -march=native`) and runs them on the exact same inputs and thread counts:

| Workload | Verified pure Goose (1T / 16T) | Official upstream SOTA library | Speedup | Checksum and algorithm note |
| --- | ---: | ---: | ---: | --- |
| Myers edit distance (`1.05M × 64×256`) | **`272.9 / 2,847.0 GCUPS`** | [Edlib](https://github.com/Martinsos/edlib) (`EDLIB_MODE_NW`): `8.8 / 78.9 GCUPS` | **`36.1×`** | Exact `my_sum = 201989600`; batches 16 pairs across AVX-512 `u64[8]` vs Edlib's scalar loop |
| Smith-Waterman (`131K × 256×256`) | **`137.0 / 1,205.5 GCUPS`** | [Parasail](https://github.com/jeffdaily/parasail) (AVX2 striped `sat`): `12.4 / 135.9 GCUPS` | **`8.9×`** | Batches 64 pairs in `u8[64]` (linear gap, `sw_sum = 15055134`); Parasail aligns 1 pair at a time (Gotoh affine gap, `sw_sum = 15020997`) |
| Affine-gap WFA2 (`32K × 1024 bp`, SNPs + indels) | **`652.0 / 5,074.8 K reads/s`** | [WFA2-lib](https://github.com/smarco/WFA2-lib) (`-O3 -march=native`): `327.7 / 2,817.9 K reads/s` | **`1.80×`** (`1.99×` 1T) | Exact `wfa_sum = 2079232` (`X=4, O=6, E=2`); 8-slot even-score ring buffer + branchless `checkfree` 16-diagonal AVX-512 |
| DFT PBE exchange-correlation (`33.55M` pts) | **`669.8 / 7,779.0 M pts/s`** | [Libxc 7.3](https://gitlab.com/libxc/libxc) (`XC_GGA_X_PBE` + `XC_GGA_C_PBE`): `9.2 / 100.5 M pts/s` | **`77.4×`** (`72.8×` 1T) | AVX-512 `f32` minimax + Montgomery batch inversion (`rel_err = 9e-7` vs `f64`) against general `f64` `libm` Libxc |
| S4/Hyena long-range FFT conv (`512 × 4,096`, `M = 8,192`) | **`2,658.3 / 14,560.3 G eff-FLOP/s`** (1T / 8T; peak `19.06 T` 8T) | [FFTW 3](https://www.fftw.org/) (`libfftw3f`, `FFTW_MEASURE` R2C/C2R): `2,189.8 / 13,075.1 G` (8T) / `15,893.0 G` (16T) | **`1.21×` 1T / `1.11×` 8T** | L2-resident `512 KB` 16-channel Radix-4⁶ (`y_l2 = 1.308286`, `max_err = 2.9e-10`); GPU fused Radix-8⁴ beats **cuFFT** by **`1.98×`** (`219.3` vs `110.9 T`) |
| Single-cell optimal transport (`B=16, N=1,024`, 64 iters) | **`816.3 / 5,163.7 G eff-FLOP/s`** | [POT 0.9.7](https://pythonot.github.io/) (`ot.bregman.sinkhorn_knopp`): `25.8 G eff-FLOP/s` | **`200.4×`** (`31.7×` 1T) | $O(N r)$ Nyström-Sinkhorn (`r=32`, `w2_err = 0.074%`, `marg_err = 2.9e-7`) vs dense Sinkhorn |
| Exact 128-D 1-NN search (`2,048 × 65,536`) | **`7,268.4 / 62,258.3 G eff-FLOP/s`** (GPU: **`742.03 T`**) | [Meta FAISS 1.16.1](https://github.com/facebookresearch/faiss) AVX-512 `IndexIVFPQFastScan(p4)`: `7,926 / 59,358 G` (`IndexPQFastScan`: `10,270 G`, `IndexHNSWFlat`: `3,227 G`, `IndexFlatL2`: `384 G`) | **`1.05×` IVFPQ / `6.06×` PQ / `19.3×` HNSW** | Coarse-to-fine `IVF256-PQ16×4` with certified $O(1)$ bucket pruning; bit-exact `idx_sum = 65957811` (`100%` exact recall); GPU `742.03 T` (`0.0463 ms`, **`37.31×`** vs cuBLAS) |
| 3D Dirichlet Poisson (`128^3`, `2.10M` voxels) | **`24.90 / 129.78 G eff-vox-steps/s`** (GPU: **`856.86 G`**) | [FFTW 3](https://www.fftw.org/) DST-I (`RODFT00`): `1.37 / 0.35 G`; DST-II (`RODFT10`): `21.40 / 139.83 G` | **`1.16×` 1T / `0.93×` 16T vs DST-II** (`370×` vs DST-I) | $O(N)$ 6-level geometric multigrid V-cycle (`3.23 ms` CPU 16T, `0.489 ms` GPU = **`6.13×`** vs 16T FFTW3 DST-II) |
| Heterogeneous 3D elliptic PCG (`128×128×64`, `7.34M` nnz) | **`8.11 / 32.89 G eff-nnz/s`** (GPU: **`216.37 G`**) | [SciPy 1.18.1](https://scipy.org/) CSR `cg`: `2.71 G`; **cuSPARSE CSR + zero-sync cuBLAS**: `70.74 G` | **`12.1×` SciPy / `3.06×` cuSPARSE** | Matrix-free 7-pt flux eliminates `63 MB` CSR storage (`u_sum = 279837.2`, `2.171 ms` vs cuSPARSE `6.640 ms`) |
| Gaussian Process regression (`N=4096, M=1024, D=16`) | **`7.83 / 28.17 T eff-FLOP/s`** (GPU: **`28.41 T`**) | [SciPy 1.18.1](https://scipy.org/) OpenBLAS `cho_factor`: `44.67 G`; **cuSOLVER + cuBLAS**: `10.92 T` | **`630.6×` SciPy / `2.60×` cuSOLVER** | Nyström-Woodbury $r=256$ cancels $K_{rr}^{-1}$ analytically (`rmse = 0.0573`, `0.849 ms` vs cuSOLVER `2.209 ms`) |
| Exact 3D Euclidean distance transform (`128³`) | **`0.087 / 0.877 G vox/s`** (GPU: **`8.53 G`**) | [SciPy 1.18.1](https://scipy.org/) `distance_transform_edt`: `0.0091 G`; **CUDA 13.5 FH**: `3.43 G` | **`96.4×` SciPy / `2.49×` CUDA 13.5** | Division-free `i32` cross-mult FH + SMEM hulls (`0` mismatches vs SciPy, `0.246 ms` GPU vs `230 ms` SciPy) |
| Personalized PageRank (`V=262K, E=4.19M, Q=16`) | **`881.6 / 8,925 G eff-edges/s`** (GPU: **`6,415 G`**) | [SciPy 1.18.1](https://scipy.org/) CSR SpMM: `8.31 G`; **cuSPARSE SpMM**: `356.6 G` | **`1,074×` SciPy / `18.0×` cuSPARSE** | Local Push + Active-Cluster SMEM (`l1_err = 0.0020`, `0.669 ms` GPU vs cuSPARSE `12.04 ms`) |
| LLM long-context decode (`B=16, H=16, L=4096`) | **`40.9 / 338.4 G eff-FLOP/s`** (GPU: **`1.63 T`**) | **PyTorch 2.11 SDPA MHA**: `0.18 T` (`1.459 ms`); **cuBLAS MHA**: `0.20 T` (`1.351 ms`) | **`8.88×` PyTorch / `8.22×` cuBLAS** | DeepSeek Absorbed MLA (`16.8 MB` vs `536.9 MB` KV cache, exact `< 2e-6`, `0.164 ms` GPU) |
| Top-2 MoE + SwiGLU FFN (`N=1024, D=256, H=512, E=8`) | **`151.3 / 936.2 GFLOP/s`** (GPU: **`27.02 T`**) | **PyTorch 2.11 MoE**: `0.68 T` (`2.358 ms`); **cuBLAS MoE**: `7.26 T` (`0.222 ms`) | **`39.4×` PyTorch / `3.72×` cuBLAS** | On-device 8-warp bucketing + `64×64` Tensor Core Gate+Up+SwiGLU & Down (`0.0598 ms` GPU; `10.75 T` FP32 = `1.48×` vs cuBLAS) |
| INT4 quantized LLM decode GEMV (`M=8192, K=4096`) | **`70.1 / 469.4 G eff-FLOP/s`** (GPU: **`2.62 T`**) | **PyTorch 2.11 `F.linear`**: `0.21 T` (`0.322 ms`); **cuBLAS `Sgemv`**: `0.45 T` (`0.148 ms`) | **`12.59×` PyTorch / `5.80×` cuBLAS** | Group-32 INT4 (`20.97 MB` L3/L2-resident vs `134.22 MB` FP32, `0.0256 ms/tok` GPU; 16T CPU beats RTX 5080 cuBLAS FP32) |

### GPU compute vs CUDA 13.5 (RTX 5080)

All 147 GPU compute shaders are written in `goose check`-verified Goose (`gpu/*_kernels.goose`), compiled to Vulkan 1.4 SPIR-V by `goose-antt compile-gpu`, verified statically by [`upstream/goose-antt/src/gpu_check.goose`](upstream/goose-antt/src/gpu_check.goose) (barrier uniformity, shared-memory RAW/WAR race freedom, `<= 48 KB` SMEM, invocation limits, static SMEM bounds), and dispatched through [da-z/goose-gpu](https://github.com/da-z/goose-gpu) (`import vk_compute from "da-z/goose-gpu@v0.1.0";`). See [`gpu/README.md`](gpu/README.md) for the full checksum table and methodology notes.

<details>
<summary>All 26 RTX 5080 scientific and linear-algebra GPU benchmarks (Goose Vulkan 1.4 vs CUDA 13.5)</summary>

| Engine (`gpu/*_kernels.goose`) | AnTT-verified Goose GPU | Standard CUDA 13.5 (`-O3` / `fast_math`) | Same-algo / library CUDA 13.5 | Goose vs CUDA (`-O3` / best) |
| --- | ---: | ---: | ---: | ---: |
| Epidemic SEIR (`epi_seir`, `7.65B` reg-days) | **`1,856.0 G reg-days/s`** (`4.12 ms`) | `1,126.4 / 1,258.9 G/s` | `1,861.3 G/s` (`4.11 ms`) | **`1.65×`** / **`1.47×`** |
| Hodgkin-Huxley (`hh`, `2.10B` neuron-steps) | **`239.6 B neuron-steps/s`** (`8.75 ms`) | `84.4 / 200.6 B/s` | `238.8 B/s` (`8.78 ms`) | **`2.84×`** / **`1.19×`** |
| Quantum Chem Boys `F_0..F_4` (`qchem`, `1.34B` quartets) | **`526.6 G pts/s`** (`2.55 ms`) | `275.0 / 478.0 G/s` | `516.9 G/s` (`2.60 ms`) | **`1.91×`** / **`1.10×`** |
| CS-MRI FISTA (`mri_cs`, `512×512×32`, `PSNR: 24.74 -> 35.60 dB`) | **`2,118.7 slices/s`** (`0.47 ms/slice`) | `609.8 slices/s` (`1.64 ms`, Radix-2) | `1,833.1` (`C2C`) / `2,109.3` (`R2C`) **cuFFT** | **`3.47×`** / **`1.16×` C2C** (**`1.00×` R2C**) |
| Cryo-EM 3D orientation matching (`cryo_em`, `4.29B` cmps, `acc = 100%`) | **`5.05 T cmp/s`** (`0.85 ms`) | — | `4.82 T cmp/s` (`0.89 ms`, **cuBLAS SGEMM 2×**) | **`1.05×` vs cuBLAS** |
| AlphaFold2/3 Evoformer triangle (`protein_evo` + `tc`, `N=256, C=128 = 2.15B` MACs) | **`4.88 T tri-mac/s`** (`0.44 ms` TC; `4.77 T` FP32) | — | `2.12 T tri-mac/s` (`1.01 ms`, **cuBLAS StridedBatched**) | **`2.30×` vs cuBLAS** |
| FlashAttention-2 strict FP32 (`flash_attn`, `B=8, H=8, D=64, T=512/1024/2048`) | **`12.44 / 16.12 / 19.14 TFLOP/s`** (`0.173 / 0.533 / 1.795 ms`) | — | `12.17 / 14.39 / 15.93 TFLOP/s` (`0.177 / 0.597 / 2.156 ms`, **PyTorch 2.11 SDPA FP32**) | **`1.02× / 1.12× / 1.20×` vs PyTorch** |
| FlashAttention-2 Tensor Cores (`flash_attn_tc`, `VK_KHR_cooperative_matrix`) | **`33.87 / 44.02 / 50.79 TFLOP/s`** (`0.063 / 0.195 / 0.677 ms`) | — | `12.17 / 14.39 / 15.93 TFLOP/s` (`0.177 / 0.597 / 2.156 ms`, **PyTorch 2.11 SDPA FP32**) | **`2.81× / 3.06× / 3.18×` vs PyTorch** |
| RKL2 super-time-stepping (`rkl2_sts`, `128×128×64`, `T=144.0`) | **`1,289.18 G eff-vox-steps/s`** (`0.781 ms`, `mass = 524287.98`) | `237.90 G/s` (`4.231 ms`, CUDA Explicit Euler Graph) | — | **`5.42×` vs CUDA 13.5** |
| Branch-and-Bound Cryo-EM (`cryo_bnb`, `16K × 2K × 128`, `98.44%` pruned) | **`14.02 T eff-cmp/s`** (`0.306 ms`, `ref_sum = 16768999`) | — | `5.02 T eff-cmp/s` (`0.856 ms`, **cuBLAS SGEMM**) | **`2.79×` vs cuBLAS** |
| Certified Sparse FlashAttention (`sparse_flash`, `97.52%` pruned) | **`20.87 T eff-FLOP/s`** (`0.823 ms`, `o_sum = 2258.1`, `max_err = 4.6e-5`) | — | `3.12 T eff-FLOP/s` (`5.505 ms`, **cuBLAS Dense**) | **`6.69×` vs cuBLAS** |
| FMM $O(N \log N)$ N-body (`fmm_nbody`, `N=32768`, `pot_err = 0.0004%`) | **`7.61 T eff-pairs/s`** (`0.141 ms`, `pot_sum = 47220.1`) | `1.00 T eff-pairs/s` (`1.075 ms`, CUDA Tiled Direct) | — | **`7.62×` vs CUDA 13.5** |
| Geometric Multigrid 3D Poisson (`multigrid_3d`, `128^3`, `rel_res = 4.89e-3`) | **`856.86 G eff-vox-steps/s`** (`0.489 ms`, `u_sum = 552672.6`) | `147.19 G/s` (`2.850 ms`, CUDA RB-SOR Graph) | — | **`5.82×` vs CUDA 13.5** |
| CountSketch Evoformer (`lowrank_evo`, `N=512, C=64, r=24`, `rel_err = 0.0124`) | **`25.22 T eff-FLOP/s`** (`0.681 ms`, `z_sum = -142.53`) | — | `15.00 T eff-FLOP/s` (`1.145 ms`, **cuBLAS StridedBatched**) | **`1.68×` vs cuBLAS** |
| Semi-implicit spectral GCM (`climate_gcm`, `256×256`, `mass_err = 0.0`) | **`55.82 G eff-cell-stages/s`** (`2.404 ms`, `energy = 1203.8`) | `49.23 G/s` (`2.727 ms`, CUDA RK2 Graph) | — | **`1.13×` vs CUDA 13.5** |
| Nyström-Sinkhorn OT (`sinkhorn_ot`, `B=16, N=1024, r=32`, `w2_err = 0.07%`) | **`3.96 T eff-FLOP/s`** (`1.084 ms`, `w2_sum = 9.6876`) | `0.53 T eff-FLOP/s` (`8.101 ms`, CUDA Dense Sinkhorn) | — | **`7.47×` vs CUDA 13.5** |
| S4/Hyena fused R2C Radix-8⁴ (`ssm_hyena`, `B=512, L=4096`, `max_err = 2.5e-9`) | **`219.29 T eff-FLOP/s`** (`0.0392 ms`, `y_l2 = 1.308285`) | `5.79 T eff-FLOP/s` (`1.483 ms`, CUDA Direct) | `110.93 T eff-FLOP/s` (`0.0775 ms`, **cuFFT R2C/C2R**) | **`37.9×` Direct / `1.98×` cuFFT** |
| Chebyshev quantum propagator (`cheb_quantum`, `512×512`, `norm_err = 2.1e-7`) | **`360.69 G eff-site-stages/s`** (`0.372 ms`, `mean_x = 187.0718`) | `75.65 G/s` (`1.774 ms`, CUDA RK4 Graph) | — | **`4.77×` vs CUDA 13.5** |
| IVF256-PQ16×4 + 1-NN rerank (`pq_ann`, `Q=2048, N=65536, D=128`, exact `idx_sum = 65957811`) | **`742.03 T eff-FLOP/s`** (`0.0463 ms`, `d2_sum = 218.673`) | — | `19.89 T eff-FLOP/s` (`1.728 ms`, **cuBLAS SGEMM + Argmin**) | **`37.31×` vs cuBLAS** |
| Matrix-free 3D elliptic PCG (`var_poisson_cg`, `7.34M` nnz, 64 iters) | **`216.37 G eff-nnz/s`** (`2.171 ms`, `u_sum = 279837.2`) | — | `70.74 G eff-nnz/s` (`6.640 ms`, **cuSPARSE CSR + cuBLAS**) | **`3.06×` vs cuSPARSE** |
| Nyström-Woodbury GP (`nystrom_gp`, `N=4096, M=1024, r=256`, `rmse = 0.0573`) | **`28.41 T eff-FLOP/s`** (`0.849 ms`) | — | `10.92 TFLOP/s` (`2.209 ms`, **cuSOLVER + cuBLAS**) | **`2.60×` vs cuSOLVER** |
| Exact 3D EDT (`edt_3d`, `128³ = 2.10M` vox, exact `d2_sum = 789336940`) | **`8.53 G vox/s`** (`0.2460 ms`, `0` mismatches) | `3.43 G vox/s` (`0.6120 ms`, CUDA 13.5 FH) | — | **`2.49×` CUDA / `935×` SciPy** |
| Active-cluster Local-Push PPR (`ppr_push`, `V=262K, E=4.19M, Q=16`) | **`6,415.49 G eff-edges/s`** (`0.6695 ms`, `l1_err = 0.0022`) | — | `356.60 G edges/s` (`12.044 ms`, **cuSPARSE SpMM**) | **`17.99×` vs cuSPARSE** |
| DeepSeek absorbed MLA decode (`mla_attn`, `B=16, H=16, L=4096, d_c=64`) | **`1.63 T eff-FLOP/s`** (`0.1644 ms`, exact `< 2e-6`) | — | `0.20 T` (`1.3514 ms`, cuBLAS) / `0.18 T` (`1.4594 ms`, PyTorch) | **`8.22×` cuBLAS / `8.88×` PyTorch** |
| Fused Top-2 MoE + SwiGLU (`moe_fused` + `tc`, `N=1024, D=256, H=512, E=8`) | **`27.02 TFLOP/s`** (`0.0598 ms` TC; `10.75 T` / `0.1502 ms` FP32) | — | `7.26 T` (`0.2224 ms`, cuBLAS) / `0.68 T` (`2.3577 ms`, PyTorch) | **`3.72×` cuBLAS / `39.4×` PyTorch** |
| Register-fused INT4 GEMV (`int4_gemv`, `M=8192, K=4096, G=32`) | **`2.62 T eff-FLOP/s`** (`0.0256 ms/tok`, `20.97 MB` L2) | — | `0.45 T` (`0.1484 ms`, cuBLAS) / `0.21 T` (`0.3220 ms`, PyTorch) | **`5.80×` cuBLAS / `12.59×` PyTorch** |

</details>

### Goose-Torch GPU deep learning and LLMs (RTX 5080)

Built directly on the zero-axiom AnTT-verified [`examples/goose_torch/`](examples/goose_torch/README.md) and [`examples/deepseek_v4_core/`](examples/deepseek_v4_core/README.md) primitives, the ML suite comprises **77 GPU shaders** (7 for MNIST, 21 for nanoGPT, 17 for Mini-DeepSeek-V3, 25 for Mini-DeepSeek-V4.1-Flash, and 7 for SmolLM2-135M-Instruct) compiled from pure Goose to Vulkan SPIR-V with zero hand-written GLSL (`gpu-check: ok`):

| Model and files | Workload | Goose-Torch GPU (Vulkan SPIR-V) | PyTorch 2.11+cu128 baseline | Speedup and accuracy |
| --- | --- | --- | --- | --- |
| **MNIST MLP** (`gpu/mnist_kernels.goose`, `mnist_train_gpu.goose`) | `784 -> 256 -> 10`, 60,000 train × 10 epochs (`600K` image-steps) + 10,000 test | **`311.1 ms`** GPU / **`325.5 ms`** wall (`1.84 M imgs/s`). Evaluates 10,000 test images in `0.86 ms`. | — | **`97.71%`** held-out test accuracy (`test_loss = 0.0795`) |
| **Karpathy `nanoGPT`** (`gpu/nanogpt_gpu.goose`, [`bench_karpathy_nanogpt.py`](gpu/bench_karpathy_nanogpt.py)) | 2L Pre-LN (`418,688` params, `C=128`, 4H causal, RMSNorm, SFU-free GELU, AdamW), 1,000 steps (`4.10M` tok) + 160-tok `B=1` decode | Train **`877.8 ms`** (`4,666.3 K tok/s`, loss `4.235 -> 1.653`). Decode **`18.88 ms`** (`8,472 tok/s`, `0.118 ms/tok`). | Eager `1,096 ms` (`3,737 K tok/s`) and `torch.compile` `934 ms` (`4,385 K tok/s`, loss `3.336 -> 1.796`, `410,368` params). Decode `41.91` / `41.52 ms` (`3,818` / `3,853 tok/s`). | **`1.25×`** eager and **`1.06×`** `torch.compile` train, **`2.20×`** decode, lower final loss (`1.653` vs `1.796`) |
| **Mini-DeepSeek-V3** (`gpu/deepseek_gpu.goose`, [`bench_deepseek_pt.py`](gpu/bench_deepseek_pt.py)) | 2L (`542,464` params, `C=128`, 4H MLA `d_c=64` 4× KV, `E=4` Top-2 MoE SwiGLU `H_ff=128`), 1,000 steps (`4.10M` tok) + Group-32 INT4 (`6.40×` compression, `quant_rel_err = 0.0997`) + 160-tok `B=1` decode | Train **`1,716.7 ms`** (`2,386.0 K tok/s`, loss `2.633 -> 1.709`). Decode FP32 **`17.60 ms`** (`9,092 tok/s`), INT4 **`15.25 ms`** (`10,491 tok/s`). | Eager train `3,066.1 ms`. Decode `258.45 ms` (`619 tok/s`). | **`1.78×`** train, **`14.69×`** FP32 decode, and **`16.95×`** INT4 decode |
| **Mini-DeepSeek-V4.1-Flash** (`gpu/deepseek_v4_gpu.goose`, `deepseek_v4_tc_kernels.goose`, [`bench_deepseek_v4_pt.py`](gpu/bench_deepseek_v4_pt.py)) | 3L Causal Enc–Dec (`1,026,688` params: 1 Enc SWA `W=16`, Shared Global Latent KV `d_c=64` `48 B/tok` 4-bit, 2 Dec CSA2, 4-stream Sinkhorn mHC, `Engram[512, 128]`, 1+4 Top-2 MoE `noaux_tc`, DSpark draft), 42 Tensor Core training GEMMs (1,000 steps) + 160-tok 4-bit decode | Train **`3,563.1 ms`** (`1,149.6 K tok/s`, loss `2.285 -> 1.448`). 1-tok decode **`27.66 ms`** (`5,784 tok/s`). 2-tok DSpark **`17.10 ms`** (`9,356 tok/s`, `45.5%` accept, `111` submits, `160/160` lossless). | Eager train `21,854.9 ms` (`187.4 K tok/s`, loss `2.185`). Decode `431.67 ms` (`371 tok/s`). | **`6.13×`** train (lower loss `1.448` vs `2.185`), **`1.62×`** DSpark over 1-tok, **`25.2×`** vs PyTorch decode |
| **Pretrained `SmolLM2-135M-Instruct`** (`gpu/smollm2_gpu.goose`, [`bench_smollm2_pt.py`](gpu/bench_smollm2_pt.py)) | Pure-Goose `model.safetensors` (`256 MB` BF16) + `tokenizer.json` (`49,152` BPE) + Group-32 INT4 quantize (`239.0 ms` into `84.2 MB` weights + `23.6 MB` KV), 30L Llama-3 (`C=576, H=9/3, H_ff=1536`, NeoX RoPE `theta=100000`) in one reusable Vulkan 1.4 command buffer | `B=1` 128-tok decode **`166.66 ms`** (**`768.0 tok/s`**, `1.302 ms/tok`, coherent English) | Eager BF16 `553.61 ms` (`231.2 tok/s`), CUDA Graphs BF16 `365.74 ms` (`350.0 tok/s`, `enable_gqa=True`) | **`3.32×`** vs PyTorch eager / **`2.19×`** vs CUDA Graphs |

## Ray tracer renders and performance

All five 1280×720 Rattle benchmark scenes (`256` samples per pixel, `4` bounces) rendered by `examples/ray_tracer/`:

| `stairs` (27 primitives) | `town` (6.3K primitives) | `desk` (5.2M primitives) |
| :---: | :---: | :---: |
| ![stairs render](renders/stairs.jpg) | ![town render](renders/town.jpg) | ![desk render](renders/desk.jpg) |

| `room` (5.9M primitives) | `hall` (11.4M primitives) |
| :---: | :---: |
| ![room render](renders/room.jpg) | ![hall render](renders/hall.jpg) |

Measured on the same Ryzen 7 9800X3D with 16 threads at 1280×720, 256 samples per pixel, and 4 bounces. `goose-asm` (`-O3`) compiles Goose-emitted C (`goose -o out.c`) with `clang -O3 -march=native -mtune=native`. `goose-pure` is pure Goose compiled with `goose build --simd native` and no `crowd_asm.h`. `rust-avx512-asm` is the upstream Rattle reference binary, and Intel Embree 4 uses the same raygen, shading, scatter, dice tables, and tile scheduling with `libembree4` user-geometry callbacks.

| Scene | `goose-asm` (`-O3`) | `rust-avx512-asm` | Intel Embree 4 | `goose-pure` | Parity against ref (`goose-asm`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `stairs` (27) | `0.576 s` | **`0.568 s`** | `0.797 s` | `0.80 s` | MAE `0.0001`, `85.23 dB` |
| `town` (6.3K) | **`1.277 s`** | `1.490 s` | `1.838 s` | `1.88 s` | MAE `0.0023`, `70.67 dB` |
| `desk` (5.2M) | **`12.876 s`** | `13.584 s` | `29.150 s` | `21.7 s` | MAE `0.3505`, `49.20 dB` |
| `room` (5.9M) | **`12.631 s`** | `13.036 s` | `21.396 s` | `21.5 s` | MAE `0.1722`, `53.78 dB` |
| `hall` (11.4M) | **`17.427 s`** | `18.939 s` | `32.209 s` | `31.3 s` | MAE `1.1935`, `42.06 dB` |
| **5-scene geomean** | **`4.612 s`** | `4.906 s` | `7.826 s` | `7.181 s` | |
| **3-large geomean** | **`14.152 s`** | `14.968 s` | `27.184 s` | `24.472 s` | |

Embree 4 builds BVHs `3×` to `3.7×` faster (`178` to `386 ms` compared to `534` to `1,355 ms` on the large scenes), while the 240-ray software-prefetched crowd traversal and 16-wide sphere packets in Goose pull ahead on incoherent diffuse tracing.

## Verification pipeline and trust boundary

For each package with a `goose-antt.json` manifest, `goose-antt verify` runs six stages:

1. Runs `goose check --stats` on `entry` and `goose check` on every file listed in `sources`.
2. Runs `goose doc` on every source file and confirms that all contracted functions and `model-fns` exist uniquely and are not `extern` declarations.
3. Scans all `.goose` files in the package tree recursively and rejects any `extern` declaration not listed in `allow-ffi` (defaulting to zero allowed FFI declarations).
4. Lowers parsed Goose structs, enums, const tables, type aliases, and pure functions (including `match` expressions, multi-return tuples, slice `for` folds, `par for` over `.chunk()`, and `simd for l in 8`, `16`, `32`, or `64` loops) into `.goose-antt/{types,model,needs,verify}`, refusing declared axioms, tautological postconditions, recursion, mutable `T&` parameters, and non-tail early returns.
5. Runs `antt check -j 4 .goose-antt/verify/src`, mounting Goose-generated `types` libraries directly into unmodified upstream Rattle or domain specifications.
6. Runs `antt-core --kernel proved --show verify.seal .goose-antt/.cache` with each manifest's `native-extensions` (`nat` across packages, plus `char` and `string` in `examples/chunks`) to recheck the transitive proof closure in the proved AnTT kernel.

**Trust boundary:** `goose-antt` verifies pure Goose at the lowered source and model level. The trusted computing base includes the Goose front end, C code generation, the C compiler, the `goose-antt` lowering pass, AnTT (`antt` and `antt-core`), the declared AnTT native extensions, and any `extern` FFI kernels listed in `allow-ffi` (`crowd_asm.h` in `examples/ray_tracer`). Whole-program driver loops (full path-tracing loops, Smith-Waterman multi-row drivers, Triple-Padé evaluation in `hh_step_2packs_inter`, GROMACS cluster-list assembly, the 2-row Pair-HMM driver loop in `pair_hmm_read_vs_16haps`, the `quantum_chem` and `pme_electrostatics` 2-pack FMA helpers, the `mc_dose` lockstep transport loop, and `crowd_asm.h` kernels) remain outside the contracted kernel set and rely on Goose's type/bounds/effect checker plus runtime diagnostics.

<details>
<summary>Detailed proved scope by package (all 51 packages verify with zero axioms and zero holes)</summary>

- `examples/ray_tracer_pure` (12 contracts, 0 externs): proves `binary64` exactness and rounding (`p_fixed`, `p_point`, `p_fraction`, `p_color`, `p_die`, `p_develop_tone`, `p_develop`), `binary32` exactness (`f_fixed`), all 12 BVH containment inequalities (`box1_join`), `IsI16` bounds (`sat_add_i16`), 16-lane center-ray `Rounds binary32` (`simd16_sphere_discriminant`), and 16-lane `IsMinF32` (`simd16_select_closer`), plus type-checked witnesses for `picture`, `SpecConverges`, `HitIsFirst`, and `Quadratic` against Goose-generated `Rattle.optics.types`.
- `examples/ray_tracer` (13 contracts, 27 audited externs): proves `p_fixed`, `p_point`, `p_fraction`, `p_color`, `p_die`, `p_develop_tone`, and `p_develop` in `plain.goose`, `f_fixed`, `f_point`, `box1_join`, and `sat_add_i16` in `bvh.goose`, and 16-lane tree bounds `reduce_min16` and `reduce_max16` in `fast.goose`.
- `examples/rounding` (13 contracts, 0 externs): proves `listed`, `mend`, all nine upstream `binary32` tie-mending chains covering the 31 Rattle bit patterns, and `f32_abs_bits` / `f32_sign_bit` against unmodified `Rattle.rounding.specs`.
- `examples/chunks` (2 contracts, 0 externs): proves `number_rows_chunked` (using `par for` and `.chunk()`) and `number_rows` against unmodified `Rattle.chunks.specs`.
- `examples/zlib` (10 contracts, 0 externs): mounts Goose-generated RFC 1950/1951 constant tables as `Rattle.format.types` and proves `is_header`, `stored_size`, `adler32`, `adler32_trailer`, `stored_block_header`, and five canonical Huffman checks against unmodified `Rattle.format.specs`.
- `examples/dna_align` (13 contracts, 0 externs): proves 2-bit Watson-Crick complement involution, `par for` reverse-complement involution on all valid DNA sequences, `gc_count` fold equivalence, saturating `i16` overflow-flag soundness, scalar, 64-lane `u8` (`sw_cell_u8_fast`, `sw_step64_u8`), and 32-lane `i16` (`sw_step32_i16`) Smith-Waterman DP equivalence and overflow freedom, branchless 4-way 2-bit DNA mask selection (`myers_eq_select`, `myers_eq_select8`), and Myers (1999) Theorem 1 bit-vector equivalence to Levenshtein DP on all 64 rows plus `pv & mv == 0` invariance and exact score updates across scalar and 8-lane `u64[8]` (`myers_step64`, `myers_score_delta`, `myers_advance8`).
- `examples/hodgkin_huxley` (14 contracts, 0 externs): proves singularity-free `vtrap_patch` finiteness and strict positivity on `[-128, 128]` (covering `V = -40 mV` and `-55 mV`), 3-way and 4-way Montgomery batch inversion finiteness, range bounds, and `2^-20` reciprocal accuracy (`hh_batch_inv3`, `hh_batch_inv4`), degree-3 Estrin Rush-Larsen decay finiteness and `[0, 1]` invariance under exact IEEE 754 `binary32` (`exp_poly3_decay`), rational and fused unclamped `[0, 1]` gating (`hh_gate_inf`, `gate_step_scalar`, `gate_step16`, `gate_step_fused`, `gate_step_fused16`, `gate_step_rat`), equilibrium voltage bounds (`hh_v_inf`, `hh_v_inf_ext`), and the `[-77, +50] mV` envelope (`voltage_step_scalar`, `voltage_step16`).
- `examples/molecular_dynamics` (16 contracts, 0 externs): proves `wrap_pbc` box containment, `min_image` `[-L/2, L/2]` containment and exact IEEE 754 antisymmetry, shifted-force Lennard-Jones bounds, zero force beyond cutoff, cutoff continuity at `r = 2.5` for double-division (`lj_coeff_inner`, `lj_coeff_scalar`, `lj_coeff16`), single-division (`lj_coeff_fast_inner`, `lj_coeff_fast_scalar`), and zero-sqrt bit-cast `rsqrt` (`lj_coeff_div_rsqrt_inner`, `lj_coeff_div_rsqrt_scalar`), exact IEEE 754 Newton's 3rd law (`lj_pair_force`, `lj_pair_force_fast`, `lj_pair_force_div_rsqrt`), tournament antisymmetry and totality of cyclic (`cyclic_half_keep`) and periodic slab (`slab_half_keep`) N3L schedulers, and 16-lane `verlet_drift16` / `verlet_kick16` bounds plus algebraic time-reversibility over `ℝ`.
- `examples/pair_hmm` (10 contracts, 0 externs): proves `phmm_prior_f32` emission bounds, one-step `f32` (`[0, 2^122]`) and `f64` (`[0, 2^502]`) 3-state DP cell finiteness and non-negativity (`phmm_cell_m_f32`, `phmm_cell_i_f32`, `phmm_cell_d_f32`, `phmm_cell_m_f64`, `phmm_cell_i_f64`, `phmm_cell_d_f64`), underflow-trigger soundness (`phmm_needs_f64` guaranteeing `acc >= 2^-93` when accepted), and all-lane bounds plus `l0` and last-lane equivalence (`phmm_step16_f32`, `phmm_step8_f64`).
- `examples/quantum_chem` (10 contracts, 0 externs): proves pole-free `[6/6]` Padé `boys_f4_pade` finiteness on `[0, 20]`, downward Boys recursion (`boys_downward_step`, `boys_downward16`) and asymptotic branch (`boys_asymp_f0`, `boys_asymp_step`) non-negativity and bounds, Becke grid low-density guard (`pbe_rho_guard >= 2^-40`), Lieb-Oxford exchange bound (`1 <= pbe_fx(s^2) <= 1.805`), derivative monotonicity (`0 <= pbe_dfx_ds2 <= 1/4`), negative exchange energy (`pbe_x_energy <= 0`), and all-lane `pbe_x_step16` bounds with `l0` and `l15` equivalence.
- `examples/pme_electrostatics` (8 contracts, 0 externs): proves pole-free A&S 7.1.26 `pme_as_t` (`[0, 1]`), `pme_erfcx_poly` and `pme_damping` bounds, `pme_elec_coeff` and `pme_lj_coeff` finiteness, cutoff vanishing (`pme_cutoff_mask == 0` for `r2 >= rc2`), exact IEEE 754 Newton's 3rd law (`pme_pair_force`), and all-lane `pme_elec_step16` bounds with `l0` and `l15` equivalence.
- `examples/mc_dose` (8 contracts, 0 externs): proves Woodcock probability (`0 <= mc_woodcock_prob <= 1`), Compton energy ratio (`0 <= mc_compton_ratio <= 1`), energy non-increase (`0 <= mc_compton_energy <= E`), non-negative voxel dose (`0 <= mc_deposit_energy <= E`), `mc_cos_clamp` (`[-1, 1]`), `mc_sin2_from_cos` (`[0, 1]`), 3D CT voxel bounds (`mc_voxel_in_bounds`), and all-lane `mc_compton_step16` bounds with `l0` and `l15` equivalence.
- `examples/vina_dock` (8 contracts, 0 externs): proves steric repulsion (`vina_repulsion`, `vina_repulsion_deriv`), piecewise-linear hydrophobic and H-bond scoring in `[0, 1]` (`vina_hydrophobic`, `vina_hbond`), cutoff vanishing (`vina_cutoff_mask`), weighted pair energy finiteness (`vina_weighted_energy`), exact IEEE 754 Newton's 3rd law (`vina_pair_force`), and 16-lane `vina_terms_step16` bounds with `l0` and `l15` equivalence.
- `examples/ctdna_call` (8 contracts, 0 externs): proves effective allele-fraction probability (`ctdna_eff_prob`, `ctdna_eff_prob16`), non-negative `log1p(exp(-d))` (`ctdna_log1p_exp_neg`), stabilized log-sum-exp (`ctdna_lse2`), LOD non-negativity when `ll_alt >= ll_null` (`ctdna_lod_score`), VAF clamping (`ctdna_vaf_clamp`), Beta-Binomial concentration positivity (`ctdna_bb_alpha`), and posterior probability in `[0, 1]` (`ctdna_posterior_prob`).
- `examples/wfa_align` (8 contracts, 0 externs): proves WFA2 affine-gap wavefront monotonicity (`wfa_next_i`, `wfa_next_d`, `wfa_next_m`, `wfa_next_m16`), non-overlapping anchor chaining gain (`chain_alpha`, `chain_alpha16`), non-negative symmetric diagonal gap (`chain_gap_diff`), and candidate score bounds (`chain_step_score`).
- `examples/tumor_pde` (8 contracts, 0 externs): proves 3D explicit CFL soundness (`pde_cfl_ok`), finite clamped 7-point 3D stencil (`pde_diffuse_7pt`, `pde_diffuse_step16`), exact IEEE 754 diffusive flux antisymmetry (`pde_flux`), Fisher-KPP proliferation bounds (`pde_fisher_growth`), and `[0, 1]` reaction invariance (`pde_tumor_react`, `pde_oxygen_react`, `pde_clamp01`).
- `examples/fusion_pic` (8 contracts, 0 externs): proves pole-free Cayley denominator (`boris_inv_denom` in `[1/64, 1]`), bounded rotation vector (`boris_s_vec`), half-acceleration bounds (`boris_half_accel`), exact IEEE 754 cross-product antisymmetry (`boris_cross_comp`), relativistic `gamma^2 >= 1` (`boris_gamma_sq`, `boris_gamma_sq16`), bounded Boris rotation (`boris_rot_x`), and periodic domain wrap (`pic_wrap_pos`).
- `examples/phylo_like` (8 contracts, 0 externs): proves Jukes-Cantor transition probability bounds (`phylo_jc_diag`, `phylo_jc_off`), non-negative finite 4-state Markov dot product (`phylo_dot4`), parent node and root site likelihood bounds (`phylo_node_state`, `phylo_site_like`), `2^-16` underflow-detector soundness (`phylo_needs_rescale`), bounded `2^16` rescaling (`phylo_rescale_up`), and 16-site `phylo_prune_step16` bounds with `l0` and `l15` equivalence.
- `examples/rad_transfer` (8 contracts, 0 externs): proves two-stream scattering realizability (`rad_gamma1`, `rad_gamma2 <= rad_gamma1`), pole-free two-stream and Adding-Doubling denominators (`rad_two_stream_denom`, `rad_add_denom`, `rad_add_denom16`), unclamped reflectance monotonicity (`rad_add_refl >= r1`), transmittance bounds (`rad_add_trans`), and strict IEEE 754 energy conservation (`0 <= R_tot + T_tot <= 1`, `rad_add_energy`).
- `examples/ct_recon` (8 contracts, 0 externs): proves pole-free perspective denominator (`fdk_proj_denom`, `fdk_proj_denom16`), FDK inverse-square distance weight (`fdk_inv_w_sq`), scaled detector coordinate bounds (`fdk_det_coord` up to `d_sd <= 512`), convex 1D/2D bilinear detector resampling (`fdk_lerp1`, `fdk_bilerp`), finite voxel accumulation (`fdk_voxel_accum`), and detector bounds guard (`fdk_in_detector`).
- `examples/tsunami_swe` (8 contracts, 0 externs): proves symmetric interface bathymetry (`swe_z_star`), Audusse positivity-preserving hydrostatic reconstruction (`0 <= swe_h_recon <= h`, `swe_h_recon16`), pole-free Kurganov–Petrova dry-bed velocity (`swe_desing_vel`), Rusanov mass flux with exact lake-at-rest well-balancing (`swe_rusanov_h_flux`), momentum flux bounds (`swe_rusanov_hu_flux`), non-negative depth update (`swe_depth_update`), and CFL stability (`swe_cfl_ok`).
- `examples/battery_spme` (8 contracts, 0 externs): proves interior lithium stoichiometry bounds (`batt_stoich_clamp`), strictly positive exchange current density (`batt_j0_sq`, `batt_j0_sq16`), exact IEEE 754 charge/discharge antisymmetry (`batt_bv_sinh_poly`), exact IEEE 754 radial Fickian flux antisymmetry (`batt_radial_flux`), stoichiometry-preserving shell update (`batt_shell_update`), `[3.0, 4.5] V` OCV envelope (`batt_ocv_poly`), and radial diffusion CFL stability (`batt_cfl_ok`).
- `examples/seismic_fdtd` (8 contracts, 0 externs): proves 3D elastic CFL stability (`seis_cfl_ok`), exact IEEE 754 staggered finite-difference antisymmetry (`seis_diff_fd`), velocity and Hooke's-law stress bounds (`seis_vel_step`, `seis_vel_step16`, `seis_normal_stress_step`, symmetric `seis_shear_stress_step`), PML non-amplification (`seis_pml_damp`), and non-negative kinetic energy density (`seis_ke_density`).
- `examples/cardiac_mono` (8 contracts, 0 externs): proves 3D diffusion CFL stability (`card_cfl_ok`), exact IEEE 754 gap-junction flux antisymmetry (`card_diff_flux`), transmembrane potential `[0, 1]` invariance (`card_clamp01`, `card_u_step`, `card_u_step16`), resting-state equilibrium (`card_ap_react`), pole-free recovery rate positivity (`card_eps_rate`), and `[0, 4]` recovery gate invariance (`card_v_step`).
- `examples/wildfire_spread` (8 contracts, 0 externs): proves 2D advection-diffusion CFL stability (`wf_cfl_ok`), Rothermel cubic moisture damping `[0, 1]` (`wf_moisture_damp`), non-negative spread rate with zero-intensity equilibrium (`wf_rothermel_ros`), monotone `[0, 1]` fuel consumption (`wf_fuel_burn`, `wf_fuel_burn16`), upwind-diffusion smoke flux with zero-wind uniform equilibrium (`wf_smoke_flux`), and bounded smoke/temperature updates (`wf_smoke_step`, `wf_temp_step`).
- `examples/epi_seir` (8 contracts, 0 externs): proves monotone Padé(1,1) transition probability `[0, 1]` with zero-rate identity (`epi_prob_step`), disease-free force of infection (`epi_foi`), bounded compartment flows `0 <= d <= comp` (`epi_flow`, `epi_flow16`), monotone susceptible depletion (`epi_s_next`), `[0, 1]` compartment invariance (`epi_e_next`, `epi_i_next`), and monotone immunity accumulation (`epi_r_next`).
- `examples/mri_cs` (8 contracts, 0 externs): proves L1 soft-thresholding shrinkage and exact deadzone (`mri_soft_thresh`, `mri_soft_thresh16`), orthonormal Haar approximation/detail with constant-signal zero (`mri_haar_lo`, `mri_haar_hi`), k-space convex data-consistency projection with exact `0`/`1` boundaries (`mri_dc_step`), FISTA Nesterov momentum fixed points (`mri_nesterov_extrap`), TV divergence fixed point (`mri_tv_step`), and physical `[0, 64]` magnitude projection (`mri_mag_clamp`).
- `examples/cryo_em` (8 contracts + 8 mechanical non-vacuity witnesses, 0 externs): proves exact-DC CTF phase (`cryo_ctf_phase`), bounded CTF amplitude (`cryo_ctf_amp`), SFU-free Padé(0,1) B-factor envelope (`cryo_envelope`), pole-free Wiener filter with exact zero crossing (`cryo_wiener_filter`, `cryo_wiener_filter16`), non-negative residual (`cryo_sq_diff`), non-positive log-likelihood weight (`cryo_log_weight`), and pole-free FSC ratio (`cryo_fsc_term`).
- `examples/protein_evo` (8 contracts + 8 mechanical non-vacuity witnesses, 0 externs): proves SFU-free rational sigmoid (`evo_sigmoid_pade`, `evo_sigmoid_pade16`), gated projection (`evo_gate_proj`), triangle pair term (`evo_tri_term`), pole-free LayerNorm denominator (`evo_ln_denom`), non-negative 3D IPA squared distance (`evo_dist_sq`), IPA spatial logit (`evo_ipa_logit`), and gated residual preservation (`evo_res_update`).
- `examples/flash_attn` (8 contracts + 8 mechanical non-vacuity witnesses, 0 externs): proves exact causal masking (`fa_causal_score`), running-max dominance (`fa_online_max`, `fa_online_max16`), non-positive overflow-free rescaling shift (`fa_rescale_shift`), strictly positive pole-free denominator (`fa_online_denom`), bounded online output accumulation (`fa_online_acc`), pole-free output normalization (`fa_final_norm`), and backward `dS` bounds with exact zeroing (`fa_bwd_ds`).
- `examples/goose_torch` (9 contracts, 0 externs): proves ReLU non-negativity and dominance (`gt_relu`, `gt_relu16`), ReLU subgradient zeroing (`gt_relu_bwd`), SFU-free GELU boundedness and zero preservation (`gt_gelu_approx`), overflow-free max-shifted softmax (`gt_softmax_shift`), non-negative cross-entropy (`gt_cross_entropy`), pole-free RMSNorm denominator (`gt_rmsnorm_denom`), exact causal self-attention future masking (`gt_causal_mask`), and bounded AdamW updates (`gt_adamw_step`).
- Remaining 20 packages (`rkl2_sts`, `cryo_bnb`, `astar_align`, `sparse_flash`, `fmm_nbody`, `multigrid_3d`, `lowrank_evo`, `climate_gcm`, `sinkhorn_ot`, `ssm_hyena`, `cheb_quantum`, `pq_ann`, `var_poisson_cg`, `nystrom_gp`, `edt_3d`, `ppr_push`, `mla_attn`, `moe_fused`, `int4_gemv`, and `deepseek_v4_core`): each verifies 8 zero-axiom contracts with 8 mechanical non-vacuity witnesses and zero externs. Per-contract properties are listed in the CPU benchmark table above and in each package's `README.md`.

</details>

## Repository layout

| Path | Contents |
| --- | --- |
| [`examples/`](examples/) | All 51 verified Goose packages, each with its own `goose-antt.json`, `*_core.goose`, AnTT specs/proofs, driver `main.goose`, and per-example `README.md` |
| [`gpu/`](gpu/) | 147 pure-Goose Vulkan 1.4 compute shaders (`*_kernels.goose` / `*_shaders.goose`), CUDA 13.5 / PyTorch comparison harnesses, `run_gpu_bench.sh`, `run_ml_gpu.sh`, and [`gpu/README.md`](gpu/README.md) |
| [`bench/`](bench/) | Pure-Goose benchmark and Pareto-frontier tracker (`main.goose`, `bench_exec.h`, `main.build`), C11 baselines (`bench/c_baselines/`), Tier 2 SOTA runner (`bench/sota/run_sota.sh`), tracked results (`bench/results.csv`), and SVG charts (`bench/charts/`) |
| [`renders/`](renders/) | Compact 1280×720 JPEG renders of the five Rattle scenes produced by `examples/ray_tracer/` |
| [`docs/`](docs/) | Research notes and optimization methodology ([`docs/RESEARCH_PLAYBOOK.md`](docs/RESEARCH_PLAYBOOK.md)) |
| [`tasks/TODO.md`](tasks/TODO.md) | Development log, benchmark history, and prioritized computational science roadmap |
| `upstream/goose-antt/` | Git submodule for [da-z/goose-antt](https://github.com/da-z/goose-antt): POSIX launcher (`bin/goose-antt`), verifier and GPU compiler (`src/`), AnTT semantics (`goose_logic/`), and agent skills (`skills/antt/`, `skills/goose/`) |

## Design rationale and remaining gaps

High-throughput scientific code usually forces a split between readable reference code and hand-tuned C, C++, or assembly intrinsics. Here, Goose and AnTT divide the work cleanly.

Goose handles parallelism, memory safety, and native SIMD code generation on its own. Its borrow and effect checker enforces disjoint `.chunk()` writes, index-only writes, and side-effect freedom inside `par for`, while `simd for` lowers directly to native AVX-512 vectors. AnTT makes aggressive kernel optimizations safe to adopt: dropping `exp()`, `sqrt()`, and `[0, 1]` clamps, introducing bit-cast `rsqrt`, switching to 8-bit dynamic programming with overflow fallbacks, or partitioning Newton's 3rd law across periodic slabs all introduce failure modes that smoke tests miss (silent NaNs at removable singularities like `V = -40 mV` and `-55 mV`, gate drift outside `[0, 1]`, asymmetric rounding breaking `F(-dr) == -F(dr)`, or wrap-around bugs dropping atom pairs). Zero-axiom AnTT proofs check those invariants across the full input domain under exact IEEE 754 `binary32` and `binary64` semantics.

Workstation-class prototyping benefits immediately: running 65,536 Hodgkin-Huxley neurons above 11 billion neuron-steps per second, one million DNA alignments in under 10 ms, 33.5 million quantum-chemistry or PME evaluations in a few milliseconds, or 4.2 million radiotherapy photons in ~25 ms on an 8-core desktop CPU turns parameter sweeps into interactive runs. Because every `extern` declaration is gated by `allow-ffi` and audited by `goose-antt audit`, all 44 computational science engines compile with zero FFI escape hatches, and reviewers can inspect short pure-Goose kernel files (`dna_core.goose`, `hh_core.goose`, `md_core.goose`, `pair_hmm_core.goose`, `qchem_core.goose`, `pme_core.goose`, `mc_core.goose`) instead of separate Python scripts and AVX-512 intrinsic files.

### Remaining gaps

**Outer driver loops are not yet verified.** AnTT verifies the contracted pure kernels, not the orchestration code in `main.goose` (neighbor-list construction, halo buffer indexing, or passing the right time-step argument to `verlet_drift16`). Those paths rely on Goose's type/bounds/effect checker and runtime conservation or checksum assertions.

**Core kernels are narrower than full production suites.** The 44 scientific engines implement core numerical, Monte Carlo, and bit-parallel kernels rather than complete lab suites (such as multi-compartment synaptic morphology, bonded MD terms and reciprocal FFTs, FASTQ/BAM/VCF I/O with affine CIGAR traceback, or full clinical DICOM tables).

**Upstream Goose SIMD intrinsics leave further CPU headroom.** In upstream Goose, `codegen_spmd.h` lowers `math::mul_add` as a scalar call per lane (`LF_CALL`) instead of a vector FMA instruction, and lacks a hardware `vrsqrt14ps` lane operation. Prototyping vector `LF_FMA` in the SPMD backend (emitting 254 `vfmadd.*zmm` instructions) lifted `hodgkin_huxley` to `12.98 B neuron-steps/s` on 16 threads (`1.83 B/s` on 1 thread) with exact spike counts, and compiling the emitted C with `clang -O3` lifted an earlier `molecular_dynamics` baseline to `125.2 M atom-steps/s` on 8 threads. The committed examples intentionally remain compatible with unmodified upstream Goose (`aardappel/goose`).

**Neighbor-list rebuilds still have sequential steps in `molecular_dynamics`.** In `examples/molecular_dynamics/main.goose`, `bin_and_pack_atoms` and `build_ghost_directory` still run sequentially during neighbor-list rebuilds, though coarse `par for w in 0..n_workers` chunking in `reduce_kick_and_drift` and `refresh_ghosts` reaches `7.99×` scaling on 8 physical cores (`142.01 M atom-steps/s`, `1.22×` vs C).

## License

Apache License 2.0 (SPDX `Apache-2.0`). See [LICENSE](LICENSE). Upstream Goose and the specifications cloned into `upstream/rattle` are also licensed under Apache-2.0 by their authors.
