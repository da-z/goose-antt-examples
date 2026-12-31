# Pure-Goose verified ray-tracer kernels

## Problem

Path tracers combine `binary64` reference geometry and tone-mapping math with `binary32` BVH bounding-box operations and 16-wide SIMD ray-packet intersection kernels. In practice, porting those kernels into vectorized code without FFI escape hatches is error-prone: subtle rounding differences in fixed-point decoding, tone-mapping denominators, BVH box joins, or 16-lane closest-hit selection can silently drop hits, corrupt pixel values, or break parity with the mathematical specification.

This example isolates those optics, BVH, and 16-wide `simd for l in 16` ray-packet kernels of the Rattle path tracer in pure Goose with zero `extern` FFI declarations. It is a self-contained verification and smoke-test package that discharges twelve zero-axiom AnTT proofs against the mounted upstream Rattle specifications, covering exact `binary64` and `binary32` rounding, bounding-box enclosure, saturating `i16` addition, and 16-lane SIMD sphere discriminant and closer-hit selection invariants.

## Files

- `goose-antt.json`: Verification manifest declaring the three source files, Rattle spec bridges, and twelve formal contracts.
- `main.goose`: Smoke-test entry point exercising every contracted function and aborting if any self-check fails.
- `optics.goose`: Shared scene geometry and color types mounted into `Rattle.optics.types`.
- `plain_math.goose`: Verified `f64` fixed-point, point, color, stratified die, and tone-mapping functions.
- `fast_kernels.goose`: Verified `f32` fixed-point, BVH box join, saturating `i16` addition, and 16-wide SIMD sphere discriminant and closer-hit selection kernels.
- `spec_bridge/`: Mounted upstream Rattle AnTT specification modules (`darboux`, `optics`, `equation`, `theorems`, `lemmas`).
- `proofs/`: Zero-axiom AnTT proof files discharging every contract in `goose-antt.json`.

## Verified Contracts

Every contract in `goose-antt.json` is proved in AnTT with zero axioms against the mounted upstream Rattle specifications under IEEE 754 `binary32` and `binary64` semantics.

| Function | File | Proved property |
| --- | --- | --- |
| `p_fixed` | `plain_math.goose` | For `i16` `n`, the `f64` result is finite and equals `Space.fixed n` (`n / 32768`) exactly in `R`. |
| `p_point` | `plain_math.goose` | For `i16` coordinates `(p.x, p.y, p.z)`, all three `f64` coordinates are finite and equal `Space.point p` exactly in `R`. |
| `p_fraction` | `plain_math.goose` | For `byte < 256`, the `f64` result correctly rounds `byte / 255` in `binary64`. |
| `p_color` | `plain_math.goose` | For RGB bytes `< 256`, each `f64` channel correctly rounds the corresponding component of `Space.color c` in `binary64`. |
| `p_die` | `plain_math.goose` | For `face < 65536`, the `f64` result is finite and equals `(face + 1/2) / 65536` exactly in `R`. |
| `p_develop_tone` | `plain_math.goose` | For finite `light` in `[0, huge]`, `denom = light + 1/32` is finite, strictly positive, and correctly rounded in `binary64`, and the result correctly rounds `light / denom` in `binary64`. |
| `p_develop` | `plain_math.goose` | For any input `light`, `light = 0` maps to `0` and the output byte satisfies `result < 256`. |
| `f_fixed` | `fast_kernels.goose` | For `i16` `n`, the `f32` result correctly rounds `Space.fixed n` in `binary32` and equals `Space.fixed n` exactly in `R`. |
| `box1_join` | `fast_kernels.goose` | For two boxes with finite bounds, the joined box encloses both inputs (`result.l <= a.l, b.l` and `a.h, b.h <= result.h` on all three axes). |
| `sat_add_i16` | `fast_kernels.goose` | For any inputs, the saturating sum satisfies `IsI16 result` (in `[-32768, 32767]`). |
| `simd16_sphere_discriminant` | `fast_kernels.goose` | When `ahead_x`, `ahead_y`, and `ahead_z` are splatted `0` and `dir_x`, `dir_y`, `dir_z`, and `r2` are finite 16-lane vectors, every lane `i` in `0..15` of the discriminant correctly rounds `real r2.l_i` in `binary32`. |
| `simd16_select_closer` | `fast_kernels.goose` | For any 16-lane `best_t` and `hit_t`, every lane `i` in `0..15` satisfies `IsMinF32 best_t.l_i hit_t.l_i result.l_i`. |

## Commands

Run from the repository root:

```sh
./upstream/goose-antt/bin/goose-antt verify examples/ray_tracer_pure --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/ray_tracer_pure
./upstream/goose-antt/bin/goose-antt fuzz examples/ray_tracer_pure --max-mutants 16
GOOSE_CC=clang goose build --simd native examples/ray_tracer_pure/main.goose -o /tmp/ray_tracer_pure
/tmp/ray_tracer_pure
```
