// Verified biomolecular Ewald / PME short-range electrostatics + Lennard-Jones kernels.
// 100% pure Goose, 0 externs, 0 axioms in AnTT proofs.
// All binary32 constants are exact dyadic rationals `M / 2^k` (folded to single constants by Clang).

struct Force3 {
    x: f32,
    y: f32,
    z: f32,
}

// Abramowitz & Stegun 7.1.26 rational parameter: t = 1 / (1 + p * x) in (0, 1] for all x >= 0.
inline fn pme_as_t(x: f32) -> f32 {
    let as_p: f32 = (10992133.0 / 4096.0) / 8192.0;
    1.0 / (1.0 + as_p * x)
}

// A&S 7.1.26 scaled complementary error function erfcx(x) = exp(x^2) * erfc(x) (< 1.5e-7 error).
inline fn pme_erfcx_poly(t: f32) -> f32 {
    let a5: f32 = 4451857.0 / 4194304.0;
    let a4: f32 = -12189923.0 / 8388608.0;
    let a3: f32 = 11923683.0 / 8388608.0;
    let a2: f32 = (-4773063.0 / 4096.0) / 4096.0;
    let a1: f32 = (4275331.0 / 4096.0) / 4096.0;
    t * ((((a5 * t + a4) * t + a3) * t + a2) * t + a1)
}

// PME Ewald force damping factor: g(x) = exp(-x^2) * (erfcx(x) + (2/sqrt(pi)) * x).
inline fn pme_damping(ex2: f32, erfcx: f32, x: f32) -> f32 {
    let c: f32 = 9465531.0 / 8388608.0;
    ex2 * (erfcx + c * x)
}

// Real-space PME electrostatic radial force coefficient: s_elec = (q_i * q_j * g(alpha * r)) / r^3.
inline fn pme_elec_coeff(qq: f32, g: f32, inv_r: f32, inv_r2: f32) -> f32 {
    (qq * g) * (inv_r * inv_r2)
}

// Biomolecular Lennard-Jones radial force coefficient (GROMACS/Amber C12/C6 form):
//   s_lj = (1/r^8) * (C12 / r^6 - C6).
inline fn pme_lj_coeff(c12: f32, c6: f32, inv_r2: f32) -> f32 {
    let ir6: f32 = (inv_r2 * inv_r2) * inv_r2;
    (inv_r2 * ir6) * (c12 * ir6 - c6)
}

// Cutoff mask: vanishes to exact 0.0 for r^2 >= rc^2.
inline fn pme_cutoff_mask(r2: f32, rc2: f32, s: f32) -> f32 {
    if r2 < rc2 { s } else { 0.0 }
}

// 3D pair force vector F(dr) = s * dr (exact IEEE 754 Newton's 3rd Law: F(-dr) == -F(dr)).
inline fn pme_pair_force(dx: f32, dy: f32, dz: f32, s: f32) -> Force3 {
    Force3 { x: s * dx, y: s * dy, z: s * dz }
}

// 16-lane AVX-512 real-space PME electrostatic radial force coefficient.
fn pme_elec_step16(qq: f32[16], g: f32[16], inv_r: f32[16], inv_r2: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        out[l] = pme_elec_coeff(qq[l], g[l], inv_r[l], inv_r2[l]);
    }
    out
}
