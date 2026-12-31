# Relativistic Boris PIC Fusion Plasma Pusher (`fusion_pic`)

## Problem

Magnetic-confinement fusion and space plasma simulations use Particle-in-Cell (PIC) codes to advance millions of charged ions and electrons through 3D electromagnetic fields. The relativistic Boris pusher is the standard integrator because it preserves phase-space volume and conserves kinetic energy in pure magnetic fields over long gyro-orbit integrations.

In practice, advancing millions of relativistic particles per timestep is compute-bound by divisions and square roots needed for the Lorentz factor `gamma = sqrt(1 + |u|^2)` and the Cayley magnetic rotation denominator `1 + |t|^2`. It is also numerically fragile: if `gamma^2` drops below `1`, reciprocal square roots fail; if cross-product arithmetic loses antisymmetry, pure magnetic rotations inject spurious energy; and if periodic domain wrapping mishandles particles near box boundaries, particles escape the simulation mesh.

This pure Goose implementation solves the problem with zero `extern` declarations. It advances 1,048,576 magnetized particles across 32 timesteps (33.55M particle-steps) in a 3D helical tokamak-like field using 2-pack interleaved 16-wide AVX-512 SIMD, 2-way Montgomery batch inversion on Cayley denominators (1 `vdivps` per 32 particles), and a 2-step Newton-Raphson bit-cast reciprocal square root. Eight zero-axiom AnTT contracts prove pole-free Cayley denominators, bounded rotation and acceleration steps, exact IEEE 754 cross-product antisymmetry, `gamma^2 >= 1`, and periodic box containment.

## Files

- `pic_core.goose` defines `Float3` and the eight contracted scalar and 16-lane SIMD Boris rotation, acceleration, Lorentz factor, and periodic domain-wrapping kernels.
- `main.goose` runs the 2-pack AVX-512 relativistic pusher, a pure-magnetic energy conservation check over 32 gyro-steps, and the `--bench` workload (1,048,576 particles × 32 steps).
- `goose-antt.json` declares the package sources, spec mounts, native extensions (`nat`), and eight verification contracts.
- `specs/Lib.antt` defines the IEEE 754 binary32 range predicates for magnetic rotation vectors, relativistic momentum, electric fields, timestep scaling, periodic boxes, Lorentz factor squared, and 16-lane packs.
- `proofs/Lib.antt` proves all eight contracts in AnTT with zero axioms and zero holes.

## Verified Contracts

All eight contracts in `pic_core.goose` are proved in AnTT under exact IEEE 754 binary32 semantics with zero axioms. `InRange lo hi x` requires `x` to be finite and lie in `[lo, hi]`.

| Function | Precondition | Proved Property |
| --- | --- | --- |
| `boris_inv_denom` | `tx`, `ty`, `tz` in `[-4, 4]` | Result lies in `[1/64, 1]`. |
| `boris_s_vec` | `tx`, `ty`, `tz` in `[-4, 4]` | All three components of the returned `Float3` lie in `[-8, 8]` (`Vec3Bounded 8`). |
| `boris_half_accel` | `u` in `[-32, 32]`, `e` in `[-16, 16]`, `qm_half_dt` in `[-1, 1]` | Result lies in `[-64, 64]`. |
| `boris_cross_comp` | `ay`, `az` in `[-32, 32]`, `by`, `bz` in `[-4, 4]` | Result is finite and satisfies exact antisymmetry `val (boris_cross_comp by bz ay az) = -val result`. |
| `boris_gamma_sq` | `ux`, `uy`, `uz` in `[-32, 32]` | Result lies in `[1, 4096]` (`GammaSqRange`). |
| `boris_rot_x` | `ux`, `uy`, `uz` in `[-32, 32]`, `tx`, `ty`, `tz` in `[-4, 4]` | Result lies in `[-8192, 8192]`. |
| `pic_wrap_pos` | `x` is finite, `box_len` in `[1, 1024]`, `-val box_len <= val x <= 2 * val box_len` | Result is finite and satisfies `0 <= val result <= val box_len`. |
| `boris_gamma_sq16` | All 16 lanes of `ux`, `uy`, `uz` in `[-32, 32]` | All 16 output lanes lie in `[1, 4096]` (`GammaSq16`), and lanes `l0` and `l15` equal `boris_gamma_sq` on the corresponding input lanes. |

## Benchmark

Measured on an AMD Ryzen 7 9800X3D (8 cores, 16 threads) from `bench/results.csv` (`baseline`, `KE = 809677.0`, error metric `0.000000000`).

| Kernel | Unit | Goose (1T) | Goose (16T) | C11 (1T) | C11 (16T) |
| --- | --- | ---: | ---: | ---: | ---: |
| `fusion_pic` | G p-steps/s | 0.940 | 11.380 | 0.870 | 7.360 |

## Commands

Run these commands from the repository root:

```sh
# Verify all contracts and recheck the proof closure in antt-core
./upstream/goose-antt/bin/goose-antt verify examples/fusion_pic --no-cache --core

# Audit FFI boundary (0 externs)
./upstream/goose-antt/bin/goose-antt audit examples/fusion_pic

# Run the spec linter, boundary fuzzer, and mutation fuzzer
./upstream/goose-antt/bin/goose-antt fuzz examples/fusion_pic --max-mutants 16

# Build and run the smoke check and 16-thread benchmark
GOOSE_CC=clang goose build --simd native examples/fusion_pic/main.goose -o /tmp/fusion_pic
/tmp/fusion_pic
GOOSE_THREADS=16 /tmp/fusion_pic --bench
```
