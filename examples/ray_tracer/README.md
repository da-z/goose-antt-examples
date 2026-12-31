# Verified path tracer (`plain` and `fast`)

## Problem

Physically based Monte Carlo path tracing synthesizes photorealistic images by tracing hundreds of multi-bounce rays per pixel through scenes containing millions of geometric primitives. Secondary diffuse rays quickly lose spatial coherence, making bounding volume hierarchy (BVH) traversal memory-latency bound and difficult to vectorize effectively. The math pipeline is also numerically sensitive: rounding errors in fixed-point scene decoding, color conversion, tone mapping, or BVH bounding-box merges can cause missed intersections, out-of-range pixel bytes, or silent divergence between a `binary64` reference renderer and a fast `binary32` vectorized renderer.

This example implements both the `binary64` reference path (`plain`) and a 16-wide wavefront AVX-512 path (`fast`) matching the Rattle path tracer over an 8-wide collapsed SAH BVH. It uses pool-relative 4-byte BVH links, statically checked `checkfree` surface lookups, and an explicit FFI-audited set of 27 AVX-512 traversal and scheduler kernels in `crowd_asm.h`, paired with thirteen zero-axiom AnTT proofs against upstream Rattle specifications covering exact fixed-point and color rounding, tone mapping, BVH box enclosure, saturating `i16` arithmetic, and 16-lane min/max reductions.

## Files

- `goose-antt.json`: Verification manifest declaring the verified source files, Rattle spec bridges, 27 allow-listed FFI symbols, and thirteen formal contracts.
- `main.goose`: CLI entry point supporting `plain` and `fast` modes on the built-in `stairs` scene or `.bin` scenes.
- `main.build`: Build configuration linking `crowd_asm.h`.
- `optics.goose`: Shared scene, geometry, color, and material types mounted into `Rattle.optics.types`.
- `plain.goose`: Reference `f64` path tracer with verified fixed-point, color, die, and tone-mapping functions.
- `bvh.goose`: 8-wide collapsed SAH BVH builder, 64-byte surface table, stratified dice table, and verified BVH helpers.
- `fast.goose`: 16-wide wavefront path tracer with front-to-back BVH traversal and verified 16-lane min/max reductions.
- `crowd_asm.h`: Allow-listed C/AVX-512 traversal, shading, and work-stealing scheduler kernels.
- `scene_io.goose`: Binary scene loader and PPM image writer.
- `stairs.goose`: Built-in procedural `stairs` test scene generator.
- `spec_bridge/`: Mounted upstream Rattle AnTT specification modules (`darboux`, `optics`, `equation`, `theorems`, `lemmas`).
- `proofs/`: Zero-axiom AnTT proof files discharging every contract in `goose-antt.json`.

## Verified Contracts

Every contract in `goose-antt.json` is proved in AnTT with zero axioms against the mounted upstream Rattle specifications under IEEE 754 `binary32` and `binary64` semantics.

| Function | File | Proved property |
| --- | --- | --- |
| `p_fixed` | `plain.goose` | For `i16` `n`, the `f64` result is finite and equals `Space.fixed n` (`n / 32768`) exactly in `R`. |
| `p_point` | `plain.goose` | For `i16` coordinates `(p.x, p.y, p.z)`, all three `f64` coordinates are finite and equal `Space.point p` exactly in `R`. |
| `p_fraction` | `plain.goose` | For `byte < 256`, the `f64` result correctly rounds `byte / 255` in `binary64`. |
| `p_color` | `plain.goose` | For RGB bytes `< 256`, each `f64` channel correctly rounds the corresponding component of `Space.color c` in `binary64`. |
| `p_die` | `plain.goose` | For `face < 65536`, the `f64` result is finite and equals `(face + 1/2) / 65536` exactly in `R`. |
| `p_develop_tone` | `plain.goose` | For finite `light` in `[0, huge]`, `denom = light + 1/32` is finite, strictly positive, and correctly rounded in `binary64`, and the result correctly rounds `light / denom` in `binary64`. |
| `p_develop` | `plain.goose` | For any input `light`, `light = 0` maps to `0` and the output byte satisfies `result < 256`. |
| `f_fixed` | `bvh.goose` | For `i16` `n`, the `f32` result correctly rounds `Space.fixed n` in `binary32` and equals `Space.fixed n` exactly in `R`. |
| `f_point` | `bvh.goose` | For `i16` coordinates `(p.x, p.y, p.z)`, each `f32` coordinate correctly rounds the corresponding component of `Space.point p` in `binary32`. |
| `box1_join` | `bvh.goose` | For two boxes with finite bounds, the joined box encloses both inputs (`result.l <= a.l, b.l` and `a.h, b.h <= result.h` on all three axes). |
| `sat_add_i16` | `bvh.goose` | For any inputs, the saturating sum satisfies `IsI16 result` (in `[-32768, 32767]`). |
| `reduce_min16` | `fast.goose` | For 16 finite `f32` lanes, the result is finite and satisfies `result <= a.l_i` for every lane `i` in `0..15`. |
| `reduce_max16` | `fast.goose` | For 16 finite `f32` lanes, the result is finite and satisfies `a.l_i <= result` for every lane `i` in `0..15`. |

## Benchmark

Measured on an AMD Ryzen 7 9800X3D with 16 threads at 1280x720, 256 samples per pixel, and 4 bounces. `goose-asm` compiles Goose-emitted C with `clang -O3 -march=native -mtune=native`, `goose-pure` compiles pure Goose without `crowd_asm.h` using `goose build --simd native`, `rust-avx512-asm` is the upstream Rattle reference binary, and Intel Embree 4 uses `libembree4` user-geometry callbacks with the same shading and scheduling.

| Scene (primitives) | `goose-asm` (`-O3`) | `rust-avx512-asm` | Intel Embree 4 | `goose-pure` | Parity vs ref (`goose-asm`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `stairs` (27) | 0.576 s | 0.568 s | 0.797 s | 0.80 s | MAE 0.0001, 85.23 dB |
| `town` (6.3K) | 1.277 s | 1.490 s | 1.838 s | 1.88 s | MAE 0.0023, 70.67 dB |
| `desk` (5.2M) | 12.876 s | 13.584 s | 29.150 s | 21.7 s | MAE 0.3505, 49.20 dB |
| `room` (5.9M) | 12.631 s | 13.036 s | 21.396 s | 21.5 s | MAE 0.1722, 53.78 dB |
| `hall` (11.4M) | 17.427 s | 18.939 s | 32.209 s | 31.3 s | MAE 1.1935, 42.06 dB |
| 5-scene geomean | 4.612 s | 4.906 s | 7.826 s | 7.181 s | |
| 3-large geomean | 14.152 s | 14.968 s | 27.184 s | 24.472 s | |

## Commands

Run from the repository root:

```sh
./upstream/goose-antt/bin/goose-antt verify examples/ray_tracer --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/ray_tracer
./upstream/goose-antt/bin/goose-antt fuzz examples/ray_tracer --max-mutants 16
GOOSE_CC=clang goose build --simd native examples/ray_tracer/main.goose -o /tmp/raytracer
/tmp/raytracer fast stairs 640 360 --stats
```
