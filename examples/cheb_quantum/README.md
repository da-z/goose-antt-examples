# `cheb_quantum` — AnTT-Verified Tal-Ezer & Kosloff Chebyshev Quantum Propagator

## Problem

Simulating the 2D time-dependent Schrödinger equation $i \partial_t \psi = H \psi$ with $H = -0.375 \nabla^2 + V(x, y)$ over a $512 \times 512 = 262{,}144$-site double-well quantum lattice requires preserving unitary probability norm $\|\psi(t)\|_2^2 = 1$ and quantum interference phase over long evolution times ($T = 32.0$).

Conventional explicit 4th-order Runge-Kutta (RK4) time-stepping is limited by both CFL stability ($\Delta t \|H\| \le 2\sqrt{2}$) and 4th-order phase drift, requiring $\Delta t = 0.25$ (`128` steps × `4` stages = **`512` Hamiltonian $H\psi$ evaluations**).

## Algorithmic Breakthrough

This engine brings **polynomial approximation theory (Tal-Ezer & Kosloff, 1984)** into formally verified quantum dynamics:

- **Single Macro-Step Chebyshev Expansion of $\exp(-i H T)$**: Rescaling the spectrum $[0, 4]$ to $[-1, 1]$ via $\tilde{H} = (H - 2I) \cdot 0.5$ expands the exact unitary propagator in Chebyshev polynomials $T_k(\tilde{H})$ weighted by Bessel functions $J_k(\Delta E \cdot T)$ computed via Miller's backward recurrence. Because $J_k(\alpha)$ decays super-exponentially for $k > \alpha = 64$, **`K = 84` $H\psi$ evaluations** achieve full IEEE 754 `f32` precision (`norm_err = 1.95e-7`, `mean_x = 187.071758` vs RK4 `187.071737`) — a **6.1× reduction** in Hamiltonian evaluations over RK4.
- **CPU (`examples/cheb_quantum/main.goose`)**: 3-buffer zero-copy rotating Chebyshev ring with `checkfree` 16-wide AVX-512 stencil helpers and `par for` multi-threading. Achieves **`54.46 G eff-site-stages/s`** on 16 threads (**4.48×** vs AVX-512 C11 Explicit RK4 `12.16 G`) and **`10.58 G eff-site-stages/s`** on 1 thread (**4.00×** vs C11 `2.64 G`).
- **GPU (`gpu/cheb_quantum_kernels.goose`)**: 3 pure-Goose Vulkan 1.4 SPIR-V shaders (zero hand-written GLSL) with planar complex buffers and a 3-slot rotating ring. Achieves **`360.69 G eff-site-stages/s`** (`0.372 ms/pass`, `norm_err = 2.06e-7`, `mean_x = 187.071755`) — **4.77×** faster than CUDA 13.5 Explicit RK4 CUDA Graph (`1.774 ms/pass`, `75.65 G eff-site-stages/s`).

## Formally Verified Contracts (8 Zero-Axiom IEEE 754 `binary32` Proofs + 8 Non-Vacuity Witnesses)

All 8 kernels in `cheb_core.goose` are proved in AnTT (`proofs/Lib.antt`) with zero axioms, zero holes, zero `extern` FFI, and mechanical non-vacuity (`"check-non-vacuity": true`):

| Kernel | Verified Property |
| :--- | :--- |
| `qm_ham_scale` | Spectral rescaling `(h_val - e_mid) * inv_de` bounded in `[-256, 256]` and exact zero at midpoint |
| `qm_laplacian_5pt` | 5-point 2D Laplacian bounded in `[-256, 256]` and exact zero on constant eigenstates |
| `qm_cheb_step` | Chebyshev 3-term recurrence `2 * h_cur - t_prev` bounded in `[-256, 256]` |
| `qm_bessel_accum` | Bessel series accumulation `acc + coeff * tk` bounded and exact identity when `coeff == 0` |
| `qm_phase_re` | Global unitary phase rotation real part bounded in `[-256, 256]` |
| `qm_phase_im` | Global unitary phase rotation imag part bounded in `[-256, 256]` |
| `qm_prob_density` | Born probability density `pr^2 + pi^2` strictly non-negative in `[0, 512]` |
| `qm_cheb_step16` | 16-lane AVX-512 SIMD Chebyshev recurrence preserving `[-256, 256]` across all 16 lanes |

## Commands

```sh
./upstream/goose-antt/bin/goose-antt verify examples/cheb_quantum --no-cache --core
./upstream/goose-antt/bin/goose-antt audit examples/cheb_quantum
goose run examples/cheb_quantum/main.goose -- --bench
./upstream/goose-antt/bin/goose-antt compile-gpu gpu/cheb_quantum_kernels.goose gpu/cheb_quantum_shaders.goose examples/cheb_quantum
```
