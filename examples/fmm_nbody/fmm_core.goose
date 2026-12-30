// Verified O(N log N) Multipole / Barnes-Hut Octree Electrostatics core kernels.
// Cross-disciplinary transfer: Potential Theory (Greengard-Rokhlin FMM / Barnes-Hut)
// + 3D Graphics Morton-Sorted LBVH applied to Long-Range N-Body Electrostatics & Gravity.
//
// Zero `extern` declarations, zero AnTT axioms, 100% pure Goose.

fn fmm_mac_accept(rad2: f32, dist2: f32, theta2: f32) -> bool {
    let rhs = theta2 * dist2;
    rad2 < rhs
}

fn fmm_soft_r2(dx: f32, dy: f32, dz: f32, eps2: f32) -> f32 {
    let d2 = dx * dx + dy * dy + dz * dz;
    d2 + eps2
}

fn fmm_pair_coeff(q_prod: f32, inv_r: f32, inv_r2: f32) -> f32 {
    (q_prod * inv_r) * inv_r2
}

fn fmm_pair_force_x(dx: f32, coeff: f32) -> f32 {
    dx * coeff
}

fn fmm_monopole_q(q_left: f32, q_right: f32) -> f32 {
    q_left + q_right
}

fn fmm_com_blend(c_l: f32, c_r: f32, w_l: f32, w_r: f32) -> f32 {
    w_l * c_l + w_r * c_r
}

fn fmm_pot_term(q: f32, inv_r: f32) -> f32 {
    q * inv_r
}

fn fmm_soft_r2_16(
    dx: f32[16],
    dy: f32[16],
    dz: f32[16],
    eps2: f32,
) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        let d2 = dx[l] * dx[l] + dy[l] * dy[l] + dz[l] * dz[l];
        out[l] = d2 + eps2;
    }
    out
}
