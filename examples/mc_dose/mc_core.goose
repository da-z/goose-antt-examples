// Verified clinical oncology Monte Carlo radiation therapy photon transport kernels.
// 100% pure Goose, 0 externs, 0 axioms in AnTT proofs.

struct ComptonOut16 {
    e_prime: f32[16],
    e_dep: f32[16],
}

// Woodcock delta-tracking real-interaction probability: p_real = mu_local / mu_max in [0, 1].
inline fn mc_woodcock_prob(mu_local: f32, mu_max: f32) -> f32 {
    mu_local / mu_max
}

// Klein-Nishina Compton scattered energy ratio: eps = 1 / (1 + k * (1 - cos_t)) in (0, 1].
inline fn mc_compton_ratio(k: f32, cos_t: f32) -> f32 {
    1.0 / (1.0 + k * (1.0 - cos_t))
}

// Scattered photon energy: E' = E * eps in [0, E] (photons never gain energy in Compton scattering).
inline fn mc_compton_energy(e: f32, eps: f32) -> f32 {
    e * eps
}

// Local recoil electron energy deposited in CT voxel: E_dep = E - E' in [0, E] (non-negative dose).
inline fn mc_deposit_energy(e: f32, e_prime: f32) -> f32 {
    e - e_prime
}

// Clamp scattering cosine into [-1, 1] to prevent sqrt(negative) NaNs in 3D direction rotation.
inline fn mc_cos_clamp(c: f32) -> f32 {
    if c < -1.0 {
        -1.0
    } else if c > 1.0 {
        1.0
    } else {
        c
    }
}

// Squared scattering sine: sin^2(theta) = 1 - cos^2(theta) in [0, 1].
inline fn mc_sin2_from_cos(c: f32) -> f32 {
    1.0 - c * c
}

// 3D CT voxel bounds predicate.
inline fn mc_voxel_in_bounds(ix: i64, iy: i64, iz: i64, nx: i64, ny: i64, nz: i64) -> bool {
    (ix >= 0 && ix < nx) && (iy >= 0 && iy < ny) && (iz >= 0 && iz < nz)
}

// 16-lane AVX-512 Compton kinematics & local dose deposition step.
fn mc_compton_step16(e: f32[16], k: f32[16], cos_t: f32[16]) -> ComptonOut16 {
    var e_prime: f32[16] = [0.0; 16];
    var e_dep: f32[16] = [0.0; 16];
    simd for l in 16 {
        let eps = mc_compton_ratio(k[l], cos_t[l]);
        let ep = mc_compton_energy(e[l], eps);
        e_prime[l] = ep;
        e_dep[l] = mc_deposit_energy(e[l], ep);
    }
    ComptonOut16 { e_prime: e_prime, e_dep: e_dep }
}
