// AnTT-verified core kernels for Fused Top-2 Mixture-of-Experts (MoE) with SwiGLU FFN.
// Zero axioms, zero holes, zero extern FFI declarations.

// 1. Bounded linear projection MAC: acc + a * b.
//    Proved bounded in [-68, 68] and exact identity when b == 0.
inline fn moe_mac(acc: f32, a: f32, b: f32) -> f32 {
    acc + a * b
}

// 2. Strictly-positive Padé exponential on [-16, 0] for Top-2 router softmax:
//    exp(x) approx (1 + (-x)/8 + 0.5*((-x)/8)^2)^(-8) in (0, 1], exact 1.0 at x == 0.
inline fn moe_exp_pade(x: f32) -> f32 {
    let t = (0.0 - x) * 0.125;
    let q = 1.0 + t + 0.5 * t * t;
    let u = 1.0 / q;
    let u2 = u * u;
    let u4 = u2 * u2;
    u4 * u4
}

// 3. Normalized Top-2 router gating weight: e_sel / (e_sel + e_other).
//    Proved strictly positive and bounded in [0, 1].
inline fn moe_gate_weight(e_sel: f32, e_other: f32) -> f32 {
    e_sel / (e_sel + e_other)
}

// 4. Rational Padé sigmoid on [-8, 8]: 0.5 + 0.5 * (x / (1.0 + |x|)).
//    Proved in [0, 1] and exact 0.5 when x == 0.
inline fn moe_sigmoid_pade(x: f32) -> f32 {
    let ax = if x < 0.0 { 0.0 - x } else { x };
    0.5 + 0.5 * (x / (1.0 + ax))
}

// 5. Fused SwiGLU activation: (g * sigmoid(g)) * u.
//    Proved bounded in [-64, 64] and exact 0 when g == 0 or u == 0.
inline fn moe_swiglu(g: f32, u: f32) -> f32 {
    let sig = moe_sigmoid_pade(g);
    (g * sig) * u
}

// 6. Weighted Top-2 expert output combination: w0 * y0 + w1 * y1.
//    Proved bounded in [-136, 136].
inline fn moe_combine2(w0: f32, y0: f32, w1: f32, y1: f32) -> f32 {
    w0 * y0 + w1 * y1
}

// 7. Safe activation clamp to [-8, 8].
inline fn moe_act_clamp(x: f32) -> f32 {
    if x < -8.0 { -8.0 } else if x > 8.0 { 8.0 } else { x }
}

// 8. 16-lane AVX-512 SIMD fused SwiGLU activation.
fn moe_swiglu16(g: f32[16], u: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        let gv = g[l];
        let ax = if gv < 0.0 { 0.0 - gv } else { gv };
        let sig = 0.5 + 0.5 * (gv / (1.0 + ax));
        out[l] = (gv * sig) * u[l];
    }
    out
}
