# Cryo-EM 3D Single-Particle Reconstruction (RELION CTF + Wiener + E-step)

## Problem

Cryo-electron microscopy (Cryo-EM, 2017 Nobel Prize in Chemistry) resolves near-atomic 3D structures of viruses, membrane proteins, ribosomes, and neurodegenerative aggregates that cannot be crystallized for X-ray crystallography. In single-particle Cryo-EM packages such as RELION and cryoSPARC, the dominant computational bottleneck is the Expectation-Maximization (E-step) orientation matching loop: aligning hundreds of thousands of noisy, Contrast Transfer Function (CTF)-modulated 2D particle micrographs against thousands of 2D reference projections and computing Wiener-filtered 3D reconstructions and Fourier Shell Correlation (FSC) resolution curves.

Numerical hazards in this loop include division by zero at CTF zero crossings during Wiener backprojection, positive log-likelihood weights causing `exp()` overflow during posterior marginalization, and invalid B-factor envelopes or FSC ratios.

This package formalizes all eight core CTF, envelope, Wiener-filter, squared-residual, log-weight, and FSC primitives in pure Goose (`cryo_core.goose`, zero `extern` declarations) and proves both their exact IEEE 754 `binary32` contracts **and** mechanical non-vacuity of every precondition (`"check-non-vacuity": true`) in zero-axiom AnTT (`antt-core --kernel proved`). On an **NVIDIA GeForce RTX 5080**, the 100% idiomatic Goose GPU engine ([`gpu/cryo_em_kernels.goose`](../../gpu/cryo_em_kernels.goose), zero hand-written GLSL) fuses both `OC @ R` and `C^2 @ R^2` into a single 32×64 `Vec4` tiled pass, reaching **`5.05 T cmp/s` (`0.85 ms` for 4.29B comparisons)** — **`1.05×` faster than warm NVIDIA cuBLAS SGEMM (2×)** (`0.89 ms`, `4.82 T cmp/s`).

## Files

- [`cryo_core.goose`](cryo_core.goose) — Pure Goose CTF phase/amplitude, SFU-free Padé(0,1) B-factor envelope, pole-free Wiener filter, squared residual, non-positive log-likelihood weight, FSC ratio, and 16-lane AVX-512 Wiener filter (zero `extern` declarations).
- [`main.goose`](main.goose) — CPU AVX-512 (`checkfree fn` `simd for` + `par for`) RELION E-step orientation matching + Wiener FSC driver (`16,384` particles × `512` refs × `128` shells = `1.07B` comparisons).
- [`goose-antt.json`](goose-antt.json) — Manifest declaring all eight contracts with `"check-non-vacuity": true`.
- [`specs/Lib.antt`](specs/Lib.antt) & [`specs/antt-project.json`](specs/antt-project.json) — Domain range and 16-lane equivalence specifications reusing `GooseLogic.Proofs`.
- [`proofs/Lib.antt`](proofs/Lib.antt) — Zero-axiom IEEE 754 `binary32` AnTT proofs for all eight contracts and all eight mechanical non-vacuity witnesses (`_inhabited`).
- GPU engine: [`gpu/cryo_em_kernels.goose`](../../gpu/cryo_em_kernels.goose), [`gpu/cryo_em_gpu.goose`](../../gpu/cryo_em_gpu.goose), and [`gpu/cryo_em_cuda.cu`](../../gpu/cryo_em_cuda.cu).

## Verified contracts (all with mechanical non-vacuity witnesses)

| Function | Precondition (`requires-antt`) | Proved property (`ensures-antt`, zero axioms) |
| --- | --- | --- |
| `cryo_ctf_phase` | `s2` in `[0, 1]`, `c_def` in `[-16, 16]`, `c_cs` in `[0, 16]` | Bounded in `[-32, 32]` and exact zero phase at DC (`s2 == 0 -> result == 0`). |
| `cryo_ctf_amp` | `sin_chi`, `cos_chi` in `[-1, 1]`, `w_amp` in `[0, 1]` | Finite bounded CTF amplitude in `[-2, 2]`. |
| `cryo_envelope` | `b_val` in `[0, 16]`, `s2` in `[0, 1]` | SFU-free Padé(0,1) envelope in `[0, 1]` with exact DC preservation (`s2 == 0 -> result == 1`). |
| `cryo_wiener_filter` | `ctf` in `[-2, 2]`, `inv_snr` in `[1/64, 16]` | Pole-free Wiener weight in `[-128, 128]` with exact zero at CTF zero crossings (`ctf == 0 -> result == 0`). |
| `cryo_sq_diff` | `obs`, `pred` in `[-4, 4]`, `ctf` in `[-2, 2]` | Non-negative residual in `[0, 256]` and exact zero at zero signal/CTF. |
| `cryo_log_weight` | `sq_diff` in `[0, 256]`, `inv_2sig2` in `[0, 4]` | Non-positive log-likelihood weight in `[-1024, 0]` (prevents `exp()` overflow) and exact zero at zero residual. |
| `cryo_fsc_term` | `num` in `[-64, 64]`, `denom` in `[1/64, 64]` | Pole-free FSC ratio in `[-4096, 4096]` and exact zero at zero cross-power. |
| `cryo_wiener_filter16` | All 16 lanes of `ctf` in `[-2, 2]`, `inv_snr` in `[1/64, 16]` | All 16 lanes in `[-128, 128]` and lane-for-lane equal to `cryo_wiener_filter`. |

## Benchmarks

- **RTX 5080 GPU (`P = 16,384`, `R = 1,024`, `D = 256` = `4.29B` comparisons, `acc = 100.00%`, `ll_sum = -15731.2`):**
  - **AnTT-verified Goose GPU (100% idiomatic Goose in `gpu/cryo_em_kernels.goose`, fused 32×64 `Vec4` dual-GEMM, 0 hand-written GLSL):** **`0.85 ms` (`5.05 T cmp/s`)** — **`1.05×` faster than warm NVIDIA cuBLAS SGEMM (2×)** (`0.89 ms`, `4.82 T cmp/s`).
- **Ryzen 7 9800X3D CPU (`P = 16,384`, `R = 512`, `D = 128` = `1.07B` comparisons, `acc = 99.88%`, `fsc = 0.3646`, `ll_sum = -7857.9`):**
  - **1T:** `26.29 G cmp/s` (**`1.11×` faster** than Clang `-O3` C `23.58 G cmp/s`).
  - **16T:** `176.22 G cmp/s` (`0.90×` vs pre-warmed barrier C `196.50 G cmp/s`).

## Commands

Run from the repository root:

```sh
./upstream/goose-antt/bin/goose-antt verify examples/cryo_em --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/cryo_em
./upstream/goose-antt/bin/goose-antt fuzz examples/cryo_em --max-mutants 16 --strict
GOOSE_CC=clang goose build --simd native examples/cryo_em/main.goose -o /tmp/cryo_em && /tmp/cryo_em --bench
./gpu/run_gpu_bench.sh
```
