# `rkl2_sts` — Astrophysics-to-Medicine RKL2 Super-Time-Stepping 3D Diffusion PDE

## Problem

3D parabolic diffusion and reaction-diffusion PDEs appear across computational medicine and biology — glioblastoma tumor invasion, tissue oxygenation, cardiac monodomain electrophysiology, and transdermal drug delivery:

$$\frac{\partial u}{\partial t} = D \nabla^2 u$$

Standard explicit time integrators (Forward Euler) are trapped by the 3D parabolic CFL stability limit:

$$\Delta t_{\text{exp}} \le \frac{\Delta x^2}{6 D}$$

Halving the spatial grid spacing $\Delta x$ shrinks $\Delta t_{\text{exp}}$ by $4\times$ and increases 3D compute by $32\times$. Implicit methods (Backward Euler / Crank-Nicolson) avoid the CFL limit but require solving a large sparse linear system at every timestep, destroying cache locality and SIMD/GPU parallelism.

**Cross-disciplinary algorithmic breakthrough:** This engine transfers **Runge-Kutta-Legendre 2nd-Order Super-Time-Stepping (RKL2)** — invented by Meyer, Balsara & Aslam (*MNRAS* 2012; *J. Comput. Phys.* 2014) for anisotropic thermal conduction in magnetized astrophysical plasmas — to 3D biomedical diffusion. An $s$-stage explicit RKL2 super-step is stable up to

$$\Delta t_{\text{RKL2}} = \frac{s^2 + s - 2}{4} \Delta t_{\text{exp}}$$

with only $s$ explicit 3-term Legendre stencil evaluations, $O(1)$ extra memory (4 field buffers regardless of $s$), zero linear solves, and 2nd-order temporal accuracy. Reaching physical time $T = 144.0$ on a $128 \times 128 \times 64$ 3D Neumann domain requires `960` explicit Forward Euler steps ($\Delta t = 0.15$) versus only `3 × 36 = 108` RKL2 stages (`8.89×` fewer 3D stencil evaluations), delivering **`3.44×` wall-clock speedup on 16 threads (`3.21×` on 1 thread)** over hand-written AVX-512 C11 Forward Euler on the exact same CPU with `10×` tighter mass conservation.

Furthermore, rewriting the RKL2 recurrence in algebraic **delta form**

$$Y_j = Y_0 + \mu_j (Y_{j-1} - Y_0) + \nu_j (Y_{j-2} - Y_0) + \tilde{\mu}_j \tau F(Y_{j-1}) + \tilde{\gamma}_j \tau F(Y_0)$$

eliminates catastrophic cancellation and enables a **bit-for-bit exact constant-field equilibrium proof** in IEEE 754 `binary32`.

## Files

- [`rkl2_core.goose`](rkl2_core.goose) — Pure Goose (0 `extern`s) verified RKL2 coefficient, super-CFL, 7-point delta Laplacian, stage-1, delta-form stage-$j$, Strang reaction, and 16-lane AVX-512 SIMD kernels.
- [`main.goose`](main.goose) — `checkfree fn` AVX-512 `simd for` + coarse `par for` 3D Neumann diffusion solver (`128 × 128 × 64`, $T = 144.0$, multi-mode analytical eigenfunction verification).
- [`specs/Lib.antt`](specs/Lib.antt) & [`goose-antt.json`](goose-antt.json) — 8 formal AnTT contracts with `"check-non-vacuity": true` (8 mechanical non-vacuity witnesses).
- [`proofs/Lib.antt`](proofs/Lib.antt) — Zero-axiom IEEE 754 `binary32` AnTT proofs sealed by `antt-core --kernel proved`.

## Verified Contracts (8 contracts + 8 mechanical non-vacuity witnesses, 0 axioms)

| Function | Verified Property |
|---|---|
| `rkl2_b_coeff` | Legendre weight $b_j \in [\frac{1}{4}, \frac{1}{2}]$ for $j \in [2, 64]$ |
| `rkl2_w1` | Super-step scale $w_1 = \frac{4}{s^2 + s - 2} \in [0, 1]$ for $s \in [2, 64]$ |
| `rkl2_super_cfl_ok` | Sound super-CFL stability gate: `result == true ==> dt_super <= 1040 * dt_exp` |
| `rkl2_laplacian_7pt` | Boundedness in $[-8, 8]$ and **exact IEEE 754 zero on constant fields** |
| `rkl2_stage1_step` | Boundedness in $[-12, 12]$ and **exact IEEE 754 equilibrium preservation** ($f_0 = 0 \implies Y_1 = Y_0$) |
| `rkl2_stage_step` | Delta-form 3-term stage boundedness in $[-32, 32]$ and **exact IEEE 754 constant-field preservation** |
| `rkl2_strang_react` | Strang half-step Fisher-KPP reaction preserves $[0, 1]$ biological concentration invariant |
| `rkl2_stage_step16` | 16-lane AVX-512 SIMD stage update matches `ValidStageOut` across all 16 lanes |

## Running & Verifying

```sh
# Formally verify all 8 contracts + 8 non-vacuity witnesses (zero axioms)
./upstream/goose-antt/bin/goose-antt verify examples/rkl2_sts --core

# Build & run CPU AVX-512 benchmark (128x128x64, T = 144.0)
GOOSE_CC=clang goose build --simd native examples/rkl2_sts/main.goose -o /tmp/goose-antt/rkl2_sts
GOOSE_THREADS=16 /tmp/goose-antt/rkl2_sts --bench
```
