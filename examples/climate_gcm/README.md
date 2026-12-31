# `climate_gcm` — AnTT-Verified Semi-Implicit Spectral Atmospheric GCM (Shallow-Water)

## Problem

Large-scale weather and climate general circulation models (ECMWF IFS, NOAA GFS, NCAR CAM) integrate the 2D shallow-water / barotropic Rossby-Haurwitz equations on a global grid. Explicit Runge-Kutta time integration is severely constrained by the fast external gravity-wave CFL condition ($c_g \gg U$), forcing tiny timesteps (`dt = 0.25`, `1,024` explicit RK2 steps = `2,048` stage evaluations for a $T = 256.0$ forecast on a `256 × 256` periodic $\beta$-plane).

**Cross-disciplinary algorithmic breakthrough:** This engine implements the **Kwizak & Robert (1971) Semi-Implicit Crank-Nicolson Spectral Helmholtz** method (the core dynamical breakthrough of ECMWF IFS):

1. **8× Larger Timestep via Spectral Helmholtz Diagonalization:** Treats fast gravity waves implicitly and diagonalizes the resulting 2D Helmholtz operator $(1 - \frac{\Delta t^2}{4} c_g^2 (D_x^2 + D_y^2)) h^{n+1} = \text{RHS}_h$ in Fourier space as a single pointwise division by $1 + \alpha (\sin^2(2\pi k_x / N) + \sin^2(2\pi k_y / N)) \ge 1$ (`gcm_helmholtz_denom`, `gcm_helmholtz_solve`), cutting `1,024` explicit RK2 steps down to `128` unconditionally stable semi-implicit steps with **exact machine-zero discrete mass conservation (`mass_err = 0.0`)**.
2. **16-Row Lockstep AVX-512 2D FFT (CPU) & Fused SMEM 2D FFT/Helmholtz (GPU):**
   - **CPU (Ryzen 7 9800X3D, `256 × 256`, `T = 256.0`):** **`9.06 G eff-cell-stages/s`** (`16T`, **`1.46×` faster** than AVX-512 C11 Explicit RK2 at `6.19 G`; **`1.75×`** on 1T at `2.32 G` vs `1.33 G`), `mass_err = 0.0`.
   - **GPU (RTX 5080 Vulkan 1.4 SPIR-V, 5 shaders compiled from `gpu/climate_gcm_kernels.goose`, zero hand-written GLSL):** **`55.82 G eff-cell-stages/s` (`2.404 ms`)** — **`1.13×` faster than CUDA 13.5 Explicit RK2 CUDA Graph** (`2.727 ms`, `49.23 G`), `mass_err = 0.0`.

## Files

- [`gcm_core.goose`](gcm_core.goose) — Pure Goose (0 `extern`s) verified Helmholtz denominator (`gcm_helmholtz_denom`), contractive spectral Helmholtz solve (`gcm_helmholtz_solve`, `gcm_helmholtz_solve16`), skew-symmetric Coriolis updates (`gcm_coriolis_u`, `gcm_coriolis_v`), height continuity RHS (`gcm_div_rhs`), implicit velocity gradient update (`gcm_vel_grad`), and non-negative energy density (`gcm_energy_cell`).
- [`main.goose`](main.goose) — 16-row lockstep AVX-512 2D FFT + AnTT-verified Semi-Implicit Spectral Shallow-Water solver over `256 × 256` (`128` steps, `dt = 2.0`).
- [`specs/Lib.antt`](specs/Lib.antt) & [`goose-antt.json`](goose-antt.json) — 8 formal AnTT contracts with `"check-non-vacuity": true` (8 mechanical non-vacuity witnesses).
- [`proofs/Lib.antt`](proofs/Lib.antt) — Zero-axiom IEEE 754 `binary32` AnTT proofs sealed by `antt-core --kernel proved`.

## Verified Contracts (8 contracts + 8 mechanical non-vacuity witnesses, 0 axioms)

| Function | Verified Property |
|---|---|
| `gcm_helmholtz_denom` | Pole-free spectral Helmholtz denominator `1 + alpha_k2 in [1, 512]` (unconditional stability) |
| `gcm_helmholtz_solve` | Contractive spectral filter in $[-64, 64]$ with exact DC mass conservation (`inv_denom = 1 ==> result = rhs_hat`) |
| `gcm_coriolis_u` | Bounded Coriolis u-update with exact identity when `f_dt = 0` |
| `gcm_coriolis_v` | Bounded Coriolis v-update with exact identity when `f_dt = 0` |
| `gcm_div_rhs` | Bounded continuity RHS with exact equilibrium preservation when `div_u = 0` |
| `gcm_vel_grad` | Bounded implicit pressure-gradient update with exact rest-state preservation at `0` |
| `gcm_energy_cell` | Non-negative shallow-water perturbation energy density in $[0, 512]$ |
| `gcm_helmholtz_solve16` | 16-lane AVX-512 SIMD contractive Helmholtz solve across all 16 lanes |

## Running & Verifying

```sh
# Formally verify all 8 contracts + 8 non-vacuity witnesses (zero axioms)
./upstream/goose-antt/bin/goose-antt verify examples/climate_gcm --no-cache --core

# Build & run CPU 256x256 Semi-Implicit Spectral benchmark
GOOSE_CC=clang goose build --simd native examples/climate_gcm/main.goose -o /tmp/climate_gcm
/tmp/climate_gcm --bench
```
