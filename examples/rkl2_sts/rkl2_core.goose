// Verified Runge-Kutta-Legendre 2nd-order Super-Time-Stepping (RKL2) core kernels.
// Cross-disciplinary transfer: Meyer, Balsara & Aslam (2012/2014) astrophysical MHD
// super-time-stepping applied to 3D biomedical reaction-diffusion PDEs.
//
// Zero `extern` declarations, zero AnTT axioms, 100% pure Goose.
// Algebraic delta-form stage update `y0 + mu*(y1 - y0) + nu*(y2 - y0) + mt*f1 + gt*f0`
// eliminates catastrophic cancellation and proves bit-for-bit constant-field preservation
// in IEEE 754 binary32.

fn rkl2_b_coeff(j: f32) -> f32 {
    let num = j * j + j - 2.0;
    let den = 2.0 * j * (j + 1.0);
    num / den
}

fn rkl2_w1(s: f32) -> f32 {
    let den = s * s + s - 2.0;
    4.0 / den
}

fn rkl2_super_cfl_ok(dt_super: f32, dt_exp: f32, s: f32) -> bool {
    let lhs = 4.0 * dt_super;
    let rhs = (s * s + s - 2.0) * dt_exp;
    lhs <= rhs
}

fn rkl2_laplacian_7pt(
    uc: f32,
    xm: f32, xp: f32,
    ym: f32, yp: f32,
    zm: f32, zp: f32,
) -> f32 {
    let dx = (xm - uc) + (xp - uc);
    let dy = (ym - uc) + (yp - uc);
    let dz = (zm - uc) + (zp - uc);
    (dx + dy) + dz
}

fn rkl2_stage1_step(y0: f32, f0: f32, mu_t1_dt: f32) -> f32 {
    y0 + mu_t1_dt * f0
}

fn rkl2_stage_step(
    y_prev: f32,
    y_prev2: f32,
    y0: f32,
    f_prev: f32,
    f0: f32,
    mu: f32,
    nu: f32,
    mu_t_dt: f32,
    gamma_t_dt: f32,
) -> f32 {
    let d1 = y_prev - y0;
    let d2 = y_prev2 - y0;
    let lin = y0 + mu * d1 + nu * d2;
    let rhs = mu_t_dt * f_prev + gamma_t_dt * f0;
    lin + rhs
}

fn rkl2_strang_react(u: f32, rho_half_dt: f32) -> f32 {
    let raw = u + rho_half_dt * u * (1.0 - u);
    let lo = if raw < 0.0 { 0.0 } else { raw };
    if lo > 1.0 { 1.0 } else { lo }
}

fn rkl2_stage_step16(
    y_prev: f32[16],
    y_prev2: f32[16],
    y0: f32[16],
    f_prev: f32[16],
    f0: f32[16],
    mu: f32,
    nu: f32,
    mu_t_dt: f32,
    gamma_t_dt: f32,
) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        let d1 = y_prev[l] - y0[l];
        let d2 = y_prev2[l] - y0[l];
        let lin = y0[l] + mu * d1 + nu * d2;
        let rhs = mu_t_dt * f_prev[l] + gamma_t_dt * f0[l];
        out[l] = lin + rhs;
    }
    out
}
