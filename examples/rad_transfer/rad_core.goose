// Two-stream atmospheric radiative transfer & Adding-Doubling verified kernels (0 externs).
//
// Implements the Meador-Weaver / RRTMGP diffuse two-stream scattering
// coefficients, pole-free two-stream and Adding-Doubling denominators,
// layer combination (R_tot, T_tot), strict IEEE 754 energy conservation
// (0 <= R_tot + T_tot <= 1), and 16-column AVX-512 SIMD denominator.

// Diffuse two-stream extinction coefficient gamma1 = 2 - ssa * (1 + g).
// For ssa in [0, 15/16] and g in [0, 15/16], gamma1 lies in [1/8, 2].
fn rad_gamma1(ssa: f32, g: f32) -> f32 {
    return 2.0 - ssa * (1.0 + g);
}

// Diffuse two-stream backscattering coefficient gamma2 = ssa * (1 - g).
// Always non-negative and bounded above by gamma1 (physical realizability).
fn rad_gamma2(ssa: f32, g: f32) -> f32 {
    return ssa * (1.0 - g);
}

// Two-stream layer denominator: k * (1 + e^2) + gamma1 * (1 - e^2).
// Strictly positive (>= 1/16) whenever k >= 1/16, gamma1 >= 1/8, e^2 in [0, 1].
fn rad_two_stream_denom(k: f32, g1: f32, e2: f32) -> f32 {
    return k * (1.0 + e2) + g1 * (1.0 - e2);
}

// Adding-Doubling multiple-scattering denominator: 1 - r1 * r2.
// Strictly bounded in [1/16, 1] when r1, r2 in [0, 15/16] (no cloud pole).
fn rad_add_denom(r1: f32, r2: f32) -> f32 {
    return 1.0 - r1 * r2;
}

// Adding-Doubling combined reflectance: R_tot = r1 + t1^2 * r2 * inv_d.
// Bounded in [0, 1] and monotonic (R_tot >= r1) without clamping.
fn rad_add_refl(r1: f32, t1: f32, r2: f32, inv_d: f32) -> f32 {
    return r1 + (t1 * t1) * (r2 * inv_d);
}

// Adding-Doubling combined transmittance: T_tot = t1 * t2 * inv_d.
// Bounded in [0, 1] without clamping.
fn rad_add_trans(t1: f32, t2: f32, inv_d: f32) -> f32 {
    return (t1 * t2) * inv_d;
}

// Adding-Doubling total energy check: R_tot + T_tot <= 1 in IEEE 754 binary32.
fn rad_add_energy(r1: f32, t1: f32, r2: f32, t2: f32, inv_d: f32) -> f32 {
    return rad_add_refl(r1, t1, r2, inv_d) + rad_add_trans(t1, t2, inv_d);
}

// 16-column AVX-512 Adding-Doubling denominator (exact lane-by-lane parity).
fn rad_add_denom16(r1: f32[16], r2: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        out[l] = rad_add_denom(r1[l], r2[l]);
    }
    return out;
}
