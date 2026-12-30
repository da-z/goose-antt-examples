// Pure Goose core kernels for AnTT-Verified Tal-Ezer & Kosloff Chebyshev Quantum Propagator.
// Zero extern FFI declarations. All 8 kernels are formally verified in AnTT (IEEE 754 binary32)
// with zero axioms and 8 mechanical non-vacuity witnesses.

// 1. Spectral rescaling of Hamiltonian action into [-1, 1]: (h_val - e_mid) * inv_de.
inline fn qm_ham_scale(h_val: f32, e_mid: f32, inv_de: f32) -> f32 {
    (h_val - e_mid) * inv_de
}

// 2. 5-point 2D discrete Laplacian: ((l + r) + (d + u)) - 4.0 * c (exact zero on constant state).
inline fn qm_laplacian_5pt(c: f32, l: f32, r: f32, d: f32, u: f32) -> f32 {
    ((l + r) + (d + u)) - 4.0 * c
}

// 3. Chebyshev 3-term recurrence: T_{k+1} = 2.0 * h_cur - t_prev.
inline fn qm_cheb_step(h_cur: f32, t_prev: f32) -> f32 {
    2.0 * h_cur - t_prev
}

// 4. Bessel-weighted Chebyshev series accumulation: acc + coeff * tk.
inline fn qm_bessel_accum(acc: f32, coeff: f32, tk: f32) -> f32 {
    acc + coeff * tk
}

// 5. Global unitary phase rotation real part: pr * cr - pi * ci.
inline fn qm_phase_re(pr: f32, pi: f32, cr: f32, ci: f32) -> f32 {
    pr * cr - pi * ci
}

// 6. Global unitary phase rotation imag part: pr * ci + pi * cr.
inline fn qm_phase_im(pr: f32, pi: f32, cr: f32, ci: f32) -> f32 {
    pr * ci + pi * cr
}

// 7. Born probability density: |psi|^2 = pr * pr + pi * pi >= 0.
inline fn qm_prob_density(pr: f32, pi: f32) -> f32 {
    pr * pr + pi * pi
}

// 8. 16-lane AVX-512 SIMD Chebyshev 3-term recurrence across 16 lattice sites.
fn qm_cheb_step16(h_cur: f32[16], t_prev: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        out[l] = 2.0 * h_cur[l] - t_prev[l];
    }
    out
}
