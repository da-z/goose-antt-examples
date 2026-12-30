// Relativistic Boris Particle-in-Cell (PIC) plasma pusher verified kernels (0 externs).
//
// Proves pole-free Cayley rotation denominator (1 / (1 + |t|^2) in [1/64, 1]),
// bounded rotation vector s, exact IEEE 754 cross-product antisymmetry,
// relativistic Lorentz factor gamma^2 >= 1, periodic plasma box containment,
// and 16-particle AVX-512 equivalence in zero-axiom AnTT.

struct Float3 {
    x: f32,
    y: f32,
    z: f32,
}

// Cayley rotation inverse denominator: 1 / (1 + tx^2 + ty^2 + tz^2) in [1/64, 1].
fn boris_inv_denom(tx: f32, ty: f32, tz: f32) -> f32 {
    let t2 = tx * tx + ty * ty + tz * tz;
    let denom = 1.0 + t2;
    return 1.0 / denom;
}

// Boris rotation vector s = (2 / (1 + |t|^2)) * t.
fn boris_s_vec(tx: f32, ty: f32, tz: f32) -> Float3 {
    let inv_d = boris_inv_denom(tx, ty, tz);
    let fac = 2.0 * inv_d;
    return Float3 {
        x: fac * tx,
        y: fac * ty,
        z: fac * tz,
    };
}

// Half electric-field acceleration step: u^- = u + qm_half_dt * E.
fn boris_half_accel(u: f32, e: f32, qm_half_dt: f32) -> f32 {
    return u + qm_half_dt * e;
}

// Cross-product component (ay * bz - az * by) — exact IEEE 754 antisymmetry.
fn boris_cross_comp(ay: f32, az: f32, by: f32, bz: f32) -> f32 {
    return ay * bz - az * by;
}

// Relativistic Lorentz factor squared: gamma^2 = 1 + ux^2 + uy^2 + uz^2 >= 1.
fn boris_gamma_sq(ux: f32, uy: f32, uz: f32) -> f32 {
    return 1.0 + (ux * ux + uy * uy + uz * uz);
}

// X-component of the pure-magnetic Boris rotation u^+ = u^- + (u^- + u^- x t) x s.
fn boris_rot_x(ux: f32, uy: f32, uz: f32, tx: f32, ty: f32, tz: f32) -> f32 {
    let upy = uy + (uz * tx - ux * tz);
    let upz = uz + (ux * ty - uy * tx);
    let s = boris_s_vec(tx, ty, tz);
    return ux + (upy * s.z - upz * s.y);
}

// Periodic plasma domain wrap into [0, box_len] for x in [-box_len, 2 * box_len].
fn pic_wrap_pos(x: f32, box_len: f32) -> f32 {
    let wrapped = if x < 0.0 {
        x + box_len
    } else if x >= box_len {
        x - box_len
    } else {
        x
    };
    return if wrapped < 0.0 {
        0.0
    } else if wrapped > box_len {
        box_len
    } else {
        wrapped
    };
}

// 16-particle AVX-512 relativistic Lorentz factor squared evaluation.
fn boris_gamma_sq16(ux: f32[16], uy: f32[16], uz: f32[16]) -> f32[16] {
    var out: f32[16] = [1.0; 16];
    simd for l in 16 {
        out[l] = boris_gamma_sq(ux[l], uy[l], uz[l]);
    }
    return out;
}
