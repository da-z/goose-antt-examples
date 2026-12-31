# Research and Verification Playbook

This playbook records the working goals, proof-checking standards, fuzzing workflow, and engineering lessons for agents and contributors working on `goose-antt`. Keep it updated as the toolchain and examples evolve.

## Core Goal

Identify high-impact computational problems in science, medicine, clean energy, climate, and disaster preparedness where faster, mathematically verified algorithms benefit researchers and the public. For each problem:

1. Study published whitepapers and reference solvers to select the real compute bottleneck and the numerical invariants that prevent silent failures.
2. Implement a 100% pure-Goose engine (`0` `extern` declarations, `0` `libm` calls in hot loops) using AVX-512 `simd for` and multi-core `par for`.
3. Verify the core mathematical and physical invariants in zero-axiom, zero-hole AnTT (`./upstream/goose-antt/bin/goose-antt verify examples/<pkg> --no-cache --core` and `./upstream/goose-antt/bin/goose-antt audit examples/<pkg>`).
4. Fuzz and lint the specifications (`./upstream/goose-antt/bin/goose-antt fuzz examples/<pkg> --max-mutants 16`) to catch weak postconditions, vacuous preconditions, NaN/Inf edge cases, and uncoupled hot loops.
5. Write a fair, portable C11 AVX-512 baseline (`bench/c_baselines/<pkg>.c`, compiled with `-O3 -march=native -ffp-contract=fast -pthread`) with identical workloads and checksums, then tune the Goose implementation until it reaches or dominates the Pareto frontier.
6. Run a fresh-context read-only review on every batch before committing and pushing to `origin/main`.

## High-Impact Problem Backlog (Ordered by Humanitarian Benefit)

Completed pure-Goose AVX-512 computational science engines live under `examples/` and are tracked in `tasks/TODO.md`. Next target domains:

1. **Earthquake early warning (`examples/seismic_fdtd/`)**: 3D Virieux velocity-stress staggered-grid elastic wave propagation (SPECFEM3D / SeisSol). Core invariants include 3D elastic CFL stability, symmetric stress-tensor updates, PML absorbing-boundary attenuation bounds, and discrete energy stability.
2. **Cardiac arrhythmia and defibrillation (`examples/cardiac_mono/`)**: 3D monodomain cardiac tissue electrophysiology (ten Tusscher–Panfilov / Aliev–Panfilov reaction-diffusion). Core invariants include transmembrane potential envelope bounds, recovery-gate `[0, 1]` invariance, and anisotropic diffusive flux conservation.
3. **Wildfire spread and smoke plume forecasting (`examples/wildfire_spread/`)**: 2D Rothermel surface fire spread coupled with wind-driven advection-diffusion. Core invariants include non-negative spread rates, fuel-load `[0, 1]` conservation, and CFL stability.
4. **Structural biology relaxation (`examples/protein_relax/`)**: Amber/CHARMM bonded (bond, angle, dihedral) + non-bonded force relaxation for protein folding refinement. Core invariants include pole-free angle normalization, exact IEEE 754 Newton's 3rd law, and bounded dihedral torsion forces.
5. **Epidemic metapopulation forecasting (`examples/epi_seir/`)**: Stochastic multi-region age-structured SEIR transmission ensemble for rapid policy and vaccine allocation modeling. Core invariants include population conservation (`S + E + I + R = N`), non-negative compartment counts, and valid transition probabilities.

## AnTT Proof Checking and Specification Hygiene

A passing `antt-core --kernel proved` seal guarantees that the proof follows from the specification with zero axioms, but it does not by itself guarantee that the specification says what you meant. Guard against all five specification failure modes:

1. **Vacuous preconditions (`requires-antt` is contradictory)**: Make sure concrete realistic inputs inhabit every `requires-antt` predicate. Prefer clean, reusable range predicates (`InRange lo hi x`) over ad hoc inequalities.
2. **Weak or loose postconditions**: Do not stop at `IsFinite result`. Prove physical and relational laws whenever possible: exact IEEE 754 antisymmetry (`f(b, a) = -f(a, b)`), lake-at-rest well-balancing (`flux = 0`), strict energy conservation (`R + T <= 1`), monotonicity (`R_tot >= r1`), positivity (`denom >= 1/16`), and SIMD-to-scalar lane equivalence.
3. **Hot-loop decoupling**: Call the verified functions in `*_core.goose` directly inside the hot `simd for` loops of `main.goose`. Run `./upstream/goose-antt/bin/goose-antt audit examples/<pkg>` and treat `never called outside verify_kernels()` warnings as coupling gaps to close.
4. **Precondition gaps at call sites**: Verify that the actual runtime values passed by `main.goose` stay inside `requires-antt`. A common bug is proving a contract for normalized inputs (for example `d_sd <= 32`) while the driver passes scaled inputs (`d_sd_scale = 280`).
5. **Vacuous accuracy checks**: Never sample `f64` reference checks with a power-of-two stride that divides the grid width or pack size (which only checks lane 0 or an exterior boundary face). Always use a coprime stride (such as `(k * 7919 + 137) % n`) and vary the SIMD lane (`k & 15`).

### Practical AnTT Rules for New Packages

- **`specs/antt-project.json` mounts**: Always include `"src": "."`, `"reals": "../../../upstream/rattle/antt/lib/reals"`, and `"RattleIntegers": "../../../upstream/rattle/rattle/logic/semantics/integers"`.
- **Exact `binary32` inputs**: Include `(fl binary32 (val x) ≡ val x)` in `InRange` when a proof needs `val x ≤ val (f32_add x 0)` or exact identity on a pass-through branch.
- **Exact dyadic float literals**: `emit_model.goose` lowers float literals as exact binary rationals. In contracted `*_core.goose` files, use exact dyadic constants (denominators that are powers of two, such as `0.015625`, `0.0009765625`, `4.90625`, `0.166656494140625`) rather than non-dyadic decimals.
- **Model qualification**: In `goose-antt.json`, qualify recursive or cross-function references in `ensures-antt` as `model.<fn_name>`.
- **Goose parser constraints**: `goose-antt`'s pure model lowering expects expression-style `return if ... { ... } else { ... };` (no non-tail early returns), and `root` is a lexer keyword (`root struct`), so never name a local variable `root`.

## Spec Linting and Fuzzing Workflow

Run `./upstream/goose-antt/bin/goose-antt fuzz examples/<pkg> --max-mutants 16` after every new proof or spec edit:

- **Static spec lint** (`audit` and `fuzz`): Flags unconstrained parameters in `requires-antt`, bare `IsFinite result` postconditions, and contracted functions never called outside `verify_kernels()`.
- **Boundary fuzzer** (`fuzz`): Compiles and runs 4,096 adversarial IEEE 754 boundary and random samples through each scalar `f32` contracted kernel, checking for `NaN`/`Inf` outputs and printing the empirical `[min, max]` range to spot over-loose `ensures-antt` bounds.
- **AnTT mutation fuzzer** (`fuzz`): Copies the package into `/tmp/goose-antt/`, systematically mutates operators (`+`, `-`, `*`, `/`, `<`, `<=`, `>`, `>=`, `==`) inside contracted functions one site at a time, and re-runs `antt check`. Every mutant should be **killed**; any **survived** mutant points directly to a weak postcondition or vacuous precondition.

## Goose Performance Playbook

- **Eliminate all inner-loop bounds checks with `checkfree inline fn`**: Pass exact-length sub-slices (`row[ix - 1 .. ix + 17]`) and declare `requires s.len >= 18` so Goose BCE proves every `[l]`, `[l + 1]`, `[l + 2]` access statically.
- **Checkfree AVX-512 gathers**: Pad lookup tables slightly (for example `16384 + 129 = 16513` elements) and mask the index with `& 16383` so BCE elides 100% of gather bounds checks at the cost of a single `vpandd`.
- **Amortize divisions with Montgomery batch inversion**: Interleave 2 packs (`32` lanes) or 2 projections and invert `a * b` once (`inv_ab = 1.0 / (a * b); inv_a = b * inv_ab; inv_b = a * inv_ab`) to cut `vdivps` count in half.
- **Avoid `vsqrtps` and `libm` in hot loops**: Use 2-NR IEEE 754 bit-cast `rsqrt` (`0x5f375a86 - (bits >> 1)`) and base-2 range-reduced minimax polynomials with explicit `mul_add` FMA.
- **Keep `par for` workers race-free and stack-light**: Clamp `n_workers` to the largest power of two dividing the outer block/row count so `.chunk(w, n_workers)` never drops trailing work or misaligns planes. Keep `par for` locals under 4096 bytes.
- **Pass read-only parameters as `distinct const`** when writing to another slice inside `simd for` or `par for`, or copy small fixed-size packs into locals before `simd for` so LLVM SROA promotes them to ZMM registers.

## Tooling and Workflow Improvement Backlog

Continuously improve the tools alongside the algorithms:

1. **Shared `GooseLogic.Proofs` binary32 library**: Extract the repeated `fl_nat32`, `in_range32`, `fl_in_range`, and `f32_{add,sub,mul,div}_bound` helpers into `goose_logic/src/` so each example's `proofs/Lib.antt` shrinks from 400–600 lines to ~100–150 lines of domain-specific math.
2. **Non-vacuity witness obligations (`witness-antt`)**: Add optional `"witness-antt"` fields to `goose-antt.json` and emit `nonvac_<goal>` obligations in `emit_needs.goose` proved by `antt-core --kernel proved`.
3. **Runtime precondition-monitor mode in `goose-antt fuzz`**: Instrument contracted call sites in a temporary copy of `main.goose` to assert `requires-antt` bounds on live benchmark inputs, mechanically catching call-site precondition gaps.
4. **Constant-perturbation and branch-flip mutants**: Extend `upstream/goose-antt/src/fuzz.goose` to also mutate numeric constants (`1.0` to `2.0`, `0.5` to `0.25`) and `if` branch bodies, and add a `--strict` exit code when any mutant survives.
5. **Tighten hot-loop coupling in earlier examples**: Close `audit` coupling warnings in `examples/fusion_pic/` and `examples/phylo_like/` by calling verified `*_core.goose` functions directly inside their hot loops without losing throughput.
