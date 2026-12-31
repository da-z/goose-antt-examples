# 3D Cone-Beam CT Reconstruction (`ct_recon`)

## Problem

Medical cone-beam CT scanners, image-guided radiation therapy systems, and industrial nondestructive inspection tools reconstruct 3D attenuation volumes from hundreds of 2D X-ray detector projections using the Feldkamp-Davis-Kress (FDK) filtered back-projection algorithm.

In practice, 3D FDK back-projection is computationally expensive because every voxel must be projected onto every detector view, yielding hundreds of millions of voxel-projections per scan, each requiring perspective division and irregular 2D bilinear texture gathers. It is also numerically fragile: perspective denominators near zero cause division-by-zero blowups, out-of-bounds detector coordinates trigger invalid memory gathers, and unbounded bilinear interpolation or voxel accumulation can overflow `f32` precision.

This pure Goose implementation solves the problem with zero `extern` declarations and zero `libm` calls in the back-projection loop. It reconstructs a 128 × 128 × 128 thoracic ellipsoidal phantom from 128 cone-beam projections (268.4M voxel-projections) using 16-voxel AVX-512 X-vectorization, 4-Z-slice register blocking, 2-projection Montgomery batch inversion, and `checkfree` gathers over guard-padded detector planes. Eight zero-axiom AnTT contracts prove pole-free projection denominators, bounded inverse-square distance weights, bounded bilinear resampling and accumulation, and exact detector-bounds guards.

## Files

- `fdk_core.goose` defines the eight contracted scalar and 16-lane SIMD projection, weighting, resampling, bounds-guard, and voxel accumulation kernels.
- `main.goose` generates the analytic 3D ellipsoid phantom projections, runs ramp filtering and FDK back-projection, and executes the `--bench` workload.
- `goose-antt.json` declares the package sources, spec mounts, native extensions (`nat`), and eight verification contracts.
- `specs/Lib.antt` defines the IEEE 754 binary32 range predicates for source distance, voxel coordinates, trigonometric values, filtered projections, and 16-lane packs.
- `proofs/Lib.antt` proves all eight contracts in AnTT with zero axioms and zero holes.

## Verified Contracts

All eight contracts in `fdk_core.goose` are proved in AnTT under exact IEEE 754 binary32 semantics with zero axioms. `InRange lo hi x` requires `x` to be finite and lie in `[lo, hi]`.

| Function | Precondition | Proved Property |
| --- | --- | --- |
| `fdk_proj_denom` | `d_so` in `[4, 16]`, `x`, `y`, `cos_t`, `sin_t` in `[-1, 1]` | Result lies in `[1, 20]`. |
| `fdk_inv_w_sq` | `d_so` in `[4, 16]`, `inv_w` in `[1/32, 1]` | Result lies in `[0, 256]`. |
| `fdk_det_coord` | `num` in `[-2, 2]`, `inv_w` in `[1/32, 1]`, `d_sd` in `[4, 512]`, `center` in `[0, 512]` | Result lies in `[-1088, 1600]`. |
| `fdk_lerp1` | `a`, `b` in `[-64, 64]`, `t` in `[0, 1]` | Result lies in `[-65, 65]`. |
| `fdk_bilerp` | `p00`, `p10`, `p01`, `p11` in `[-64, 64]`, `fx`, `fy` in `[0, 1]` | Result lies in `[-66, 66]`. |
| `fdk_voxel_accum` | `acc` in `[-65536, 65536]`, `weight` in `[0, 256]`, `sample` in `[-66, 66]` | Result lies in `[-82944, 82944]`. |
| `fdk_in_detector` | `u`, `v`, `max_u`, `max_v` are finite | When result is `true`, `0 <= val u <= val max_u` and `0 <= val v <= val max_v`. |
| `fdk_proj_denom16` | `d_so` in `[4, 16]`, all 16 lanes of `x` in `[-1, 1]`, `y`, `cos_t`, `sin_t` in `[-1, 1]` | All 16 output lanes lie in `[1, 20]` (`Denom16`), and lanes `l0` and `l15` equal `fdk_proj_denom` on the corresponding input lanes. |

## Benchmark

Measured on an AMD Ryzen 7 9800X3D (8 cores, 16 threads) from `bench/results.csv` (`baseline`, `sum = 16639.9`, error metric `0.000000100`).

| Kernel | Unit | Goose (1T) | Goose (16T) | C11 (1T) | C11 (16T) |
| --- | --- | ---: | ---: | ---: | ---: |
| `ct_recon` | G vox-proj/s | 0.800 | 7.400 | 1.090 | 7.810 |

## Commands

Run these commands from the repository root:

```sh
# Verify all contracts and recheck the proof closure in antt-core
./upstream/goose-antt/bin/goose-antt verify examples/ct_recon --no-cache --core

# Audit FFI boundary (0 externs)
./upstream/goose-antt/bin/goose-antt audit examples/ct_recon

# Run the spec linter, boundary fuzzer, and mutation fuzzer
./upstream/goose-antt/bin/goose-antt fuzz examples/ct_recon --max-mutants 16

# Build and run the smoke check and 16-thread benchmark
GOOSE_CC=clang goose build --simd native examples/ct_recon/main.goose -o /tmp/ct_recon
/tmp/ct_recon
GOOSE_THREADS=16 /tmp/ct_recon --bench
```
