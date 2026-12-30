// AutoDock Vina verified intermolecular scoring & gradient kernels (0 externs).
//
// Implements the Trott & Olson (2010) AutoDock Vina steric repulsion,
// hydrophobic, hydrogen-bond, cutoff mask, weighted energy, and exact
// IEEE 754 Newton's 3rd law pair-force kernels verified in zero-axiom AnTT.

struct Float3 {
    x: f32,
    y: f32,
    z: f32,
}

// Steric clash repulsion term: d^2 for d < 0, 0 for d >= 0.
fn vina_repulsion(d: f32) -> f32 {
    return if d < 0.0 { d * d } else { 0.0 };
}

// Analytical derivative of steric repulsion: 2*d for d < 0, 0 for d >= 0.
fn vina_repulsion_deriv(d: f32) -> f32 {
    return if d < 0.0 { 2.0 * d } else { 0.0 };
}

// Hydrophobic piecewise-linear scoring term in [0, 1]:
//   1.0       if d <= 0.5
//   1.5 - d   if 0.5 < d < 1.5
//   0.0       if d >= 1.5
fn vina_hydrophobic(d: f32) -> f32 {
    return if d <= 0.5 {
        1.0
    } else if d >= 1.5 {
        0.0
    } else {
        1.5 - d
    };
}

// Hydrogen-bond piecewise-linear scoring term in [0, 1]:
//   1.0          if d <= -0.7
//   -d / 0.7     if -0.7 < d < 0.0  (using exact binary32 reciprocal 1/0.7)
//   0.0          if d >= 0.0
fn vina_hbond(d: f32) -> f32 {
    let t = (-d) * 1.4285715;
    let clamped = if t > 1.0 { 1.0 } else { t };
    return if d <= -0.7 {
        1.0
    } else if d >= 0.0 {
        0.0
    } else {
        clamped
    };
}

// Smooth-cutoff binary indicator: 1.0 if r2 < rc2, else 0.0.
fn vina_cutoff_mask(r2: f32, rc2: f32) -> f32 {
    return if r2 < rc2 { 1.0 } else { 0.0 };
}

// AutoDock Vina weighted pair energy (kcal/mol):
//   w1 = -0.035579 (gauss1), w2 = -0.005156 (gauss2), w3 = 0.840245 (repulsion),
//   w4 = -0.035069 (hydrophobic), w5 = -0.587439 (hydrogen bond).
fn vina_weighted_energy(
    g1: f32,
    g2: f32,
    rep: f32,
    hyd: f32,
    hb: f32,
    is_hyd: f32,
    is_hb: f32,
) -> f32 {
    let e_steric = (-0.035579) * g1 + (-0.005156) * g2 + 0.840245 * rep;
    let e_spec = (-0.035069) * (is_hyd * hyd) + (-0.587439) * (is_hb * hb);
    return e_steric + e_spec;
}

// Pairwise 3D force vector F = coeff * dr (satisfies exact IEEE 754 N3L).
fn vina_pair_force(dx: f32, dy: f32, dz: f32, coeff: f32) -> Float3 {
    return Float3 {
        x: coeff * dx,
        y: coeff * dy,
        z: coeff * dz,
    };
}

// 16-lane AVX-512 combined hydrophobic + hydrogen-bond term evaluation.
fn vina_terms_step16(d: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        out[l] = vina_hydrophobic(d[l]) + vina_hbond(d[l]);
    }
    return out;
}
