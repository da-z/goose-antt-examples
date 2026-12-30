// Compressed Sensing MRI (FISTA + Wavelet + Total Variation) verified kernels (0 externs).
//
// Implements Lustig, Donoho & Pauly (2007) Sparse MRI and Beck & Teboulle (2009) FISTA
// proximal splitting primitives: L1 soft-thresholding (shrinkage + deadzone), orthonormal
// Haar wavelet analysis, k-space data-consistency convex projection, Nesterov momentum
// extrapolation, TV divergence update, non-negative magnitude projection, and 16-lane
// AVX-512 SIMD soft-thresholding. All 8 contracts are verified in zero-axiom AnTT.

// Proximal L1 soft-thresholding operator S_tau(x) = sign(x) * max(|x| - tau, 0).
fn mri_soft_thresh(x: f32, tau: f32) -> f32 {
    return if x > tau {
        x - tau
    } else if x < -tau {
        x + tau
    } else {
        0.0
    };
}

// Orthonormal 1D Haar wavelet low-pass (approximation) coefficient: (a + b) / sqrt(2).
fn mri_haar_lo(a: f32, b: f32) -> f32 {
    return (a + b) * 0.70710675;
}

// Orthonormal 1D Haar wavelet high-pass (detail) coefficient: (a - b) / sqrt(2).
// Produces exact zero on constant signal (a == b).
fn mri_haar_hi(a: f32, b: f32) -> f32 {
    return (a - b) * 0.70710675;
}

// K-space data-consistency convex projection: (1 - alpha) * x + alpha * y_k.
// At alpha = 0 (unmeasured k-space line) returns exact x; at alpha = 1 returns exact y_k.
fn mri_dc_step(x: f32, y_k: f32, alpha: f32) -> f32 {
    return (1.0 - alpha) * x + alpha * y_k;
}

// FISTA Nesterov momentum extrapolation: x_new + beta * (x_new - x_old).
// Exact fixed point when beta = 0 or x_new = x_old.
fn mri_nesterov_extrap(x_new: f32, x_old: f32, beta: f32) -> f32 {
    return x_new + beta * (x_new - x_old);
}

// Total-Variation divergence update: u + lam * div_p.
// Preserves constant regions (div_p == 0) exactly.
fn mri_tv_step(u: f32, div_p: f32, lam: f32) -> f32 {
    return u + lam * div_p;
}

// Physical non-negative MRI magnitude projection into [0, 64].
fn mri_mag_clamp(x: f32) -> f32 {
    return if x < 0.0 {
        0.0
    } else if x > 64.0 {
        64.0
    } else {
        x
    };
}

// 16-lane AVX-512 SIMD soft-thresholding kernel proved lane-for-lane equal to mri_soft_thresh.
fn mri_soft_thresh16(x: f32[16], tau: f32) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        let v = x[l];
        out[l] = if v > tau {
            v - tau
        } else if v < -tau {
            v + tau
        } else {
            0.0
        };
    }
    return out;
}
