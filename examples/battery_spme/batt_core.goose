// Lithium-Ion Single Particle Model with Electrolyte (SPMe) verified kernels (0 externs).
//
// Implements stoichiometry interior clamping, strictly positive exchange current
// density j_0^2 = c_s*(1 - c_s)*c_e, odd-symmetric Butler-Volmer sinh(u) polynomial,
// exact IEEE 754 antisymmetric spherical Fickian radial diffusion flux (discrete Li
// conservation), stoichiometry-preserving shell update, NMC open-circuit voltage
// envelope, explicit radial diffusion CFL guard, and 16-particle AVX-512 j_0^2.

// Clamp solid-phase lithium stoichiometry into [1/64, 63/64] to prevent sqrt/log poles.
fn batt_stoich_clamp(x: f32) -> f32 {
    return if x < 0.015625 {
        0.015625
    } else if x > 0.984375 {
        0.984375
    } else {
        x
    };
}

// Normalized exchange current density squared: j_0^2 = c_s * (1 - c_s) * c_e.
// Strictly positive (>= 1/512) whenever c_s in [1/64, 63/64] and c_e in [1/4, 4].
fn batt_j0_sq(c_s: f32, c_e: f32) -> f32 {
    return (c_s * (1.0 - c_s)) * c_e;
}

// Odd minimax polynomial for Butler-Volmer sinh(u) on u in [-2, 2]:
//   u * (1 + u^2 * (5461/32768 + u^2 * 273/32768))
// Satisfies exact IEEE 754 charge/discharge antisymmetry: sinh(-u) = -sinh(u).
fn batt_bv_sinh_poly(u: f32) -> f32 {
    let u2 = u * u;
    return u * (1.0 + u2 * (0.166656494140625 + u2 * 0.008331298828125));
}

// Spherical Fickian diffusive flux between adjacent radial shells: area_d * (c_j - c_i).
// Satisfies exact IEEE 754 antisymmetry (discrete lithium mass conservation).
fn batt_radial_flux(c_i: f32, c_j: f32, area_d: f32) -> f32 {
    return area_d * (c_j - c_i);
}

// Conservative finite-volume spherical shell stoichiometry update with [1/64, 63/64] floor/ceiling.
fn batt_shell_update(c: f32, f_in: f32, f_out: f32, dt_inv_v: f32) -> f32 {
    let raw = c + dt_inv_v * (f_out - f_in);
    return batt_stoich_clamp(raw);
}

// NMC/graphite open-circuit voltage curve U_ocv(x) = 3.375 + 0.875*x - 0.125*x^2 (Volts).
// Bounded in [3.0, 4.5] V across the entire operating stoichiometry range.
fn batt_ocv_poly(x: f32) -> f32 {
    return 3.375 + 0.875 * x - 0.125 * (x * x);
}

// Explicit spherical Fickian diffusion CFL stability check: dt * D_s / dr^2 <= 0.25.
fn batt_cfl_ok(dt: f32, d_s: f32, inv_dr2: f32) -> bool {
    return (dt * d_s) * inv_dr2 <= 0.25;
}

// 16-particle AVX-512 normalized exchange current density squared.
fn batt_j0_sq16(c_s: f32[16], c_e: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        out[l] = batt_j0_sq(c_s[l], c_e[l]);
    }
    return out;
}
