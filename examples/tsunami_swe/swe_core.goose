// 2D Nonlinear Shallow-Water Equations (Tsunami Early Warning) verified kernels (0 externs).
//
// Implements Audusse et al. (2004) positivity-preserving hydrostatic reconstruction,
// Kurganov-Petrova (2007) dry-bed velocity desingularization, Rusanov finite-volume
// mass & momentum fluxes (with lake-at-rest well-balancing), CFL stability guard,
// non-negative depth update, and 16-cell AVX-512 hydrostatic reconstruction.

// Interface bathymetry elevation z* = max(z_l, z_r) (Audusse 2004).
fn swe_z_star(z_l: f32, z_r: f32) -> f32 {
    return if z_l >= z_r { z_l } else { z_r };
}

// Positivity-preserving hydrostatic water-depth reconstruction:
//   h* = max(0, h - (z_star - z)).
// Always non-negative and bounded above by h whenever z <= z_star
// (written as h - (z_star - z) so IEEE 754 rounding preserves h* <= h).
fn swe_h_recon(h: f32, z: f32, z_star: f32) -> f32 {
    let raw = h - (z_star - z);
    return if raw > 0.0 { raw } else { 0.0 };
}

// Kurganov-Petrova (2007) desingularized velocity u = hu * h / (h^2 + 2^-10).
// Pole-free even at dry shorelines (h = 0 -> u = 0).
fn swe_desing_vel(hu: f32, h: f32) -> f32 {
    return (hu * h) / (h * h + 0.0009765625);
}

// Rusanov finite-volume mass flux: 0.5 * ((h_l*u_l + h_r*u_r) - s_max*(h_r - h_l)).
// Satisfies exact lake-at-rest well-balancing (u_l = u_r = 0, h_l = h_r -> flux = 0).
fn swe_rusanov_h_flux(h_l: f32, u_l: f32, h_r: f32, u_r: f32, s_max: f32) -> f32 {
    return 0.5 * ((h_l * u_l + h_r * u_r) - s_max * (h_r - h_l));
}

// Rusanov finite-volume x-momentum flux with g/2 = 4.90625 (g = 9.8125 m/s^2).
fn swe_rusanov_hu_flux(h_l: f32, u_l: f32, h_r: f32, u_r: f32, s_max: f32) -> f32 {
    let fl = h_l * (u_l * u_l) + 4.90625 * (h_l * h_l);
    let fr = h_r * (u_r * u_r) + 4.90625 * (h_r * h_r);
    return 0.5 * ((fl + fr) - s_max * (h_r * u_r - h_l * u_l));
}

// Conservative 2D finite-volume water depth update with non-negativity floor.
fn swe_depth_update(
    h: f32,
    f_west: f32,
    f_east: f32,
    f_south: f32,
    f_north: f32,
    dt_dx: f32,
) -> f32 {
    let raw = h - dt_dx * ((f_east - f_west) + (f_north - f_south));
    return if raw > 0.0 { raw } else { 0.0 };
}

// Explicit 2D shallow-water CFL stability check: dt * inv_dx * s_max <= 0.5.
fn swe_cfl_ok(dt: f32, inv_dx: f32, s_max: f32) -> bool {
    return (dt * inv_dx) * s_max <= 0.5;
}

// 16-cell AVX-512 Audusse hydrostatic water-depth reconstruction.
fn swe_h_recon16(h: f32[16], z: f32[16], z_star: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        out[l] = swe_h_recon(h[l], z[l], z_star[l]);
    }
    return out;
}
