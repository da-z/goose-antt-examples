// AnTT-verified core kernels for Nyström-Woodbury Gaussian Process Regression.
// Every function below has a zero-axiom IEEE 754 binary32 proof and mechanical
// non-vacuity witness in proofs/Lib.antt.

// Squared Euclidean distance accumulation step: acc + (xi - xj)^2.
// Proved non-negative, bounded in [0, 2048], and identity when xi == xj.
inline fn gp_sq_dist_accum(acc: f32, xi: f32, xj: f32) -> f32 {
    let d = xi - xj;
    acc + d * d
}

// Certified strictly-positive RBF kernel exp(-z) approx (1 + z/8 + 0.5*(z/8)^2)^(-8).
// Uses only exact power-of-2 constants (0.125, 0.5, 1.0) so every intermediate
// stays strictly normal in binary32. Proved in (0, 1] and exact 1.0 at z == 0.
inline fn gp_rbf_pade(z: f32) -> f32 {
    let t = z * 0.125;
    let q = 1.0 + t + 0.5 * t * t;
    let u = 1.0 / q;
    let u2 = u * u;
    let u4 = u2 * u2;
    u4 * u4
}

// Gram matrix outer-product accumulation: acc + ki * kj.
// Proved non-negative, bounded in [0, 8194], and monotone (val acc <= val r).
inline fn gp_gram_mac(acc: f32, ki: f32, kj: f32) -> f32 {
    acc + ki * kj
}

// Ridge-regularized SPD diagonal entry: k_ii + sigma2.
// Proved strictly positive (>= 1/1024) and bounded in [1/1024, 8208].
inline fn gp_ridge_diag(k_ii: f32, sigma2: f32) -> f32 {
    k_ii + sigma2
}

// Safe Cholesky diagonal pivot argument before sqrt: max(a_ii - sum_sq, eps).
// Proved strictly positive (>= eps >= 1/1024) so sqrt is always finite and positive.
inline fn gp_chol_diag_safe(a_ii: f32, sum_sq: f32, eps: f32) -> f32 {
    let diff = a_ii - sum_sq;
    if diff > eps { diff } else { eps }
}

// Cholesky off-diagonal factor step: (a_ij - sum_prod) * inv_diag.
// Proved finite and bounded in [-524288, 524288].
inline fn gp_chol_offdiag(a_ij: f32, sum_prod: f32, inv_diag: f32) -> f32 {
    (a_ij - sum_prod) * inv_diag
}

// Predictive mean accumulation step: acc + k_star * w.
// Proved bounded in [-4352, 4352] and identity when k_star == 0.
inline fn gp_pred_mac(acc: f32, k_star: f32, w: f32) -> f32 {
    acc + k_star * w
}

// 16-lane AVX-512 SIMD RBF kernel evaluation.
// Proved strictly positive in (0, 1] across all 16 lanes.
fn gp_rbf_pade16(z: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        let t = z[l] * 0.125;
        let q = 1.0 + t + 0.5 * t * t;
        let u = 1.0 / q;
        let u2 = u * u;
        let u4 = u2 * u2;
        out[l] = u4 * u4;
    }
    out
}
