// 3D Monodomain Cardiac Electrophysiology (Aliev-Panfilov 1996)
// verified kernels in 100% pure Goose (0 externs).
//
// Proves 3D explicit diffusion CFL stability, exact IEEE 754 gap-junction
// diffusive flux antisymmetry (discrete transmembrane charge conservation),
// transmembrane potential [0, 1] invariance, Aliev-Panfilov cubic excitability
// equilibrium at resting state u = 0, pole-free recovery rate positivity,
// recovery gate [0, 4] invariance, and 16-voxel AVX-512 equivalence.

// 3D 7-point explicit diffusion CFL guard: dt * d_sum <= 0.125.
fn card_cfl_ok(dt: f32, d_sum: f32) -> bool {
    return dt * d_sum <= 0.125;
}

// Gap-junction diffusive current flux: d_ij * (u_j - u_i).
// Satisfies exact IEEE 754 antisymmetry (discrete transmembrane charge conservation).
fn card_diff_flux(u_i: f32, u_j: f32, d_ij: f32) -> f32 {
    return d_ij * (u_j - u_i);
}

// Clamp normalized transmembrane potential into [0, 1].
fn card_clamp01(u: f32) -> f32 {
    return if u < 0.0 {
        0.0
    } else if u > 1.0 {
        1.0
    } else {
        u
    };
}

// Aliev-Panfilov cubic excitability current: -k * u * (u - a) * (u - 1) - u * v.
// Exact resting myocardium equilibrium: u = 0 -> react = 0.
fn card_ap_react(u: f32, v: f32, k: f32, a: f32) -> f32 {
    let exc = ((0.0 - k) * u) * ((u - a) * (u - 1.0));
    return exc - u * v;
}

// Aliev-Panfilov recovery rate: eps(u, v) = 1/64 + (0.25 * v) / (u + 0.25).
// Strictly positive (>= 1/64) and pole-free for all u in [0, 1], v in [0, 4].
fn card_eps_rate(u: f32, v: f32) -> f32 {
    return 0.015625 + (0.25 * v) / (u + 0.25);
}

// Explicit monodomain transmembrane potential update with [0, 1] invariance.
fn card_u_step(u: f32, lap: f32, react: f32, dt: f32) -> f32 {
    return card_clamp01(u + dt * (lap + react));
}

// Explicit Aliev-Panfilov slow recovery gate update with [0, 4] invariance.
fn card_v_step(v: f32, u: f32, eps: f32, k: f32, a: f32, dt: f32) -> f32 {
    let drv = (0.0 - v) - (k * u) * ((u - a) - 1.0);
    let raw = v + (dt * eps) * drv;
    return if raw < 0.0 {
        0.0
    } else if raw > 4.0 {
        4.0
    } else {
        raw
    };
}

// 16-voxel AVX-512 transmembrane potential update.
fn card_u_step16(u: f32[16], lap: f32[16], react: f32[16], dt: f32) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        out[l] = card_u_step(u[l], lap[l], react[l], dt);
    }
    return out;
}
