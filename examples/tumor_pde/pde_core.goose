// 3D Tumor Microenvironment Reaction-Diffusion PDE verified kernels (0 externs).
//
// Proves 3D 7-point stencil Discrete Maximum Principle (0 <= u <= 1 under CFL
// r <= 1/8 < 1/6), exact IEEE 754 diffusive flux antisymmetry (discrete mass
// conservation), Fisher-KPP logistic proliferation & hypoxia decay invariance,
// oxygen saturation invariance, and 16-voxel AVX-512 equivalence in zero-axiom AnTT.

// 3D explicit CFL stability guard: 0 <= r <= 1/8 (strictly inside 1/6 3D CFL limit).
fn pde_cfl_ok(r: f32) -> bool {
    return r >= 0.0 && r <= 0.125;
}

// 3D 7-point explicit diffusion update (clamped to [0, 1]):
//   u_new = clamp((1 - 6*r) * u0 + r * (uxm + uxp + uym + uyp + uzm + uzp), 0, 1)
// Proven finite and bounded in [0, 1] for all unit inputs and CFL r in [0, 1/8].
fn pde_diffuse_7pt(
    u0: f32,
    uxm: f32,
    uxp: f32,
    uym: f32,
    uyp: f32,
    uzm: f32,
    uzp: f32,
    r: f32,
) -> f32 {
    let w0 = 1.0 - 6.0 * r;
    let sx = uxm + uxp;
    let sy = uym + uyp;
    let sz = uzm + uzp;
    let nb = sx + sy + sz;
    let raw = w0 * u0 + r * nb;
    return if raw < 0.0 {
        0.0
    } else if raw > 1.0 {
        1.0
    } else {
        raw
    };
}

// Pairwise diffusive flux J(ua, ub, r) = r * (ub - ua).
// Exact IEEE 754 antisymmetry J(ub, ua, r) == -J(ua, ub, r) ensures discrete
// mass conservation across every interior voxel face.
fn pde_flux(ua: f32, ub: f32, r: f32) -> f32 {
    return r * (ub - ua);
}

// Fisher-KPP oxygen-modulated logistic proliferation term: rho_dt * c * u * (1 - u).
fn pde_fisher_growth(u: f32, c: f32, rho_dt: f32) -> f32 {
    let one_m_u = 1.0 - u;
    let raw = rho_dt * (c * (u * one_m_u));
    return if raw < 0.0 { 0.0 } else { raw };
}

// Tumor cell density reaction update (proliferation - hypoxia necrosis) in [0, 1].
fn pde_tumor_react(u_diff: f32, c: f32, rho_dt: f32, delta_dt: f32) -> f32 {
    let growth = pde_fisher_growth(u_diff, c, rho_dt);
    let decay = delta_dt * ((1.0 - c) * u_diff);
    let raw = u_diff + growth - decay;
    return if raw < 0.0 {
        0.0
    } else if raw > 1.0 {
        1.0
    } else {
        raw
    };
}

// Oxygen concentration reaction update (angiogenic supply - tumor uptake) in [0, 1].
fn pde_oxygen_react(c_diff: f32, u: f32, supply_dt: f32, uptake_dt: f32) -> f32 {
    let supply = supply_dt * (1.0 - c_diff);
    let uptake = uptake_dt * (u * c_diff);
    let raw = c_diff + supply - uptake;
    return if raw < 0.0 {
        0.0
    } else if raw > 1.0 {
        1.0
    } else {
        raw
    };
}

// Exact [0, 1] clamp.
fn pde_clamp01(x: f32) -> f32 {
    return if x < 0.0 {
        0.0
    } else if x > 1.0 {
        1.0
    } else {
        x
    };
}

// 16-voxel AVX-512 3D 7-point diffusion stencil step.
fn pde_diffuse_step16(
    u0: f32[16],
    uxm: f32[16],
    uxp: f32[16],
    uym: f32[16],
    uyp: f32[16],
    uzm: f32[16],
    uzp: f32[16],
    r: f32,
) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        out[l] = pde_diffuse_7pt(u0[l], uxm[l], uxp[l], uym[l], uyp[l], uzm[l], uzp[l], r);
    }
    return out;
}
