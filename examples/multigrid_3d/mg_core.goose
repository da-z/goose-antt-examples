// Pure Goose core kernels for AnTT-Verified 3D Geometric Multigrid V-Cycle Poisson Solver.
// Zero extern FFI declarations. All 8 kernels are formally verified in AnTT (IEEE 754 binary32)
// with zero axioms and 8 mechanical non-vacuity witnesses.

// 1. 3D 7-point Red-Black Gauss-Seidel update: (u_nb_sum + h2 * f_val) * inv6.
//    Preserves exact zero equilibrium when u_nb_sum = 0 and f_val = 0.
inline fn mg_rbgs_step(u_nb_sum: f32, f_val: f32, h2: f32, inv6: f32) -> f32 {
    (u_nb_sum + h2 * f_val) * inv6
}

// 2. 3D 7-point scaled discrete residual: h2 * f_val - (6.0 * u_c - u_nb_sum).
//    Exact zero at discrete harmonic equilibrium (u_c = 0, u_nb_sum = 0, f_val = 0).
inline fn mg_residual_7pt(u_c: f32, u_nb_sum: f32, f_val: f32, h2: f32) -> f32 {
    h2 * f_val - (6.0 * u_c - u_nb_sum)
}

// 3. 3D 8-point cell-centered full-weighting restriction: average of 2x2x2 fine-grid block.
//    Exact binary-exponent scaling (* 0.125): preserves convex range [-16, 16] with zero amplification.
inline fn mg_restrict_8pt(
    r000: f32, r001: f32, r010: f32, r011: f32,
    r100: f32, r101: f32, r110: f32, r111: f32,
) -> f32 {
    (((r000 + r001) + (r010 + r011)) + ((r100 + r101) + (r110 + r111))) * 0.125
}

// 4. Coarse-grid correction addition: u_fine + e_coarse.
//    Exact identity when e_coarse = 0.
inline fn mg_prolong_add(u_fine: f32, e_coarse: f32) -> f32 {
    u_fine + e_coarse
}

// 5. 1D 3:1 trilinear prolongation stencil: 0.75 * c0 + 0.25 * c1.
//    Exact convex hull preservation: c0, c1 in [-16, 16] ==> result in [-16, 16].
inline fn mg_trilin_blend(c0: f32, c1: f32) -> f32 {
    0.75 * c0 + 0.25 * c1
}

// 6. Non-negative squared residual for L2 convergence norm: r * r >= 0.
inline fn mg_res_sq(r: f32) -> f32 {
    r * r
}

// 7. Certified zero-sqrt convergence stopping gate: res_norm_sq <= tol_sq.
inline fn mg_converged(res_norm_sq: f32, tol_sq: f32) -> bool {
    res_norm_sq <= tol_sq
}

// 8. 16-lane AVX-512 SIMD Red-Black Gauss-Seidel update preserving finite bounds across all 16 lanes.
fn mg_rbgs_step16(u_nb_sum: f32[16], f_val: f32[16], h2: f32, inv6: f32) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        out[l] = (u_nb_sum[l] + h2 * f_val[l]) * inv6;
    }
    out
}
