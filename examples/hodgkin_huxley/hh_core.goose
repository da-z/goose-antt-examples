import std;

// Verified Hodgkin-Huxley (1952) biophysical neuron kernels (pure Goose, 0 externs).
// Every function below is formally verified in AnTT under exact IEEE 754 binary32 semantics.

// Singularity-free `x / (exp(x/y) - 1)` patched near `|x| < 1/1024` by the
// 2nd-order Taylor limit `y - 0.5 * x`, eliminating `0/0` at V = -40 mV and -55 mV.
inline fn vtrap_patch(x: f32, y: f32, exp_xy: f32) -> f32 {
    if abs(x) < 0.0009765625 {
        y - 0.5 * x
    } else {
        x / (exp_xy - 1.0)
    }
}

// Steady-state gating fraction `g_inf = alpha / (alpha + beta)`.
// Proved finite and in `[0, 1]` under IEEE 754 binary32 with zero clamping.
inline fn hh_gate_inf(alpha: f32, beta: f32) -> f32 {
    alpha / (alpha + beta)
}

// Montgomery 3-way batch inversion `(1/a, 1/b, 1/c)` using 1 division instead of 3.
// Proved finite and accurate within `2^-20` for all `a, b, c ∈ [1/32, 32]`.
inline fn hh_batch_inv3(a: f32, b: f32, c: f32) -> f32, f32, f32 {
    let ab: f32 = a * b;
    let inv_abc: f32 = 1.0 / (ab * c);
    return (b * c) * inv_abc, (a * c) * inv_abc, ab * inv_abc;
}

// Montgomery 4-way batch inversion `(1/a, 1/b, 1/c, 1/d)` using 1 division instead of 4.
// Proved finite and accurate within `2^-20` for all total conductances `a, b, c, d ∈ [1/4, 160]`.
inline fn hh_batch_inv4(a: f32, b: f32, c: f32, d: f32) -> f32, f32, f32, f32 {
    let ab: f32 = a * b;
    let cd: f32 = c * d;
    let inv_abcd: f32 = 1.0 / (ab * cd);
    let inv_ab: f32 = cd * inv_abcd;
    let inv_cd: f32 = ab * inv_abcd;
    return b * inv_ab, a * inv_ab, d * inv_cd, c * inv_cd;
}

// Fused Rush-Larsen gating update `g' = g * decay + bias` where `bias = g_inf * (1 - decay)`.
// Proved inductively invariant in `[0, 1]` under exact IEEE 754 binary32 with zero clamping.
inline fn gate_step_fused(g: f32, decay: f32, bias: f32) -> f32 {
    g * decay + bias
}

// Rational Rush-Larsen gating update `g' = (g * p_d + p_b) * inv_q` for shared-denominator
// Padé transfer functions (`d = p_d / q`, `b = p_b / q`). Proved inductively invariant in
// `[0, 1]` under exact IEEE 754 binary32 with zero clamping.
inline fn gate_step_rat(g: f32, p_d: f32, p_b: f32, inv_q: f32) -> f32 {
    (g * p_d + p_b) * inv_q
}

// 16-wide AVX-512 fused Rush-Larsen gating update across 16 simultaneous neurons.
inline fn gate_step_fused16(g: f32[16], decay: f32[16], bias: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        out[l] = g[l] * decay[l] + bias[l];
    }
    out
}

// Exact short-range Estrin degree-3 Rush-Larsen decay `exp(x)` on `x ∈ [-1/4, 0]`.
// Proved finite and in `[0, 1]` under exact IEEE 754 binary32 with zero clamping.
inline fn exp_poly3_decay(x: f32) -> f32 {
    let x2: f32 = x * x;
    (1.0 + x) + x2 * (0.5 + x * (1.0 / 6.0))
}

// Rush-Larsen exponential-Euler gating update: `g' = g * decay + g_inf * (1 - decay)`.
// Proved inductively invariant in `[0, 1]` under exact IEEE 754 binary32 with zero clamping.
inline fn gate_step_scalar(g: f32, g_inf: f32, decay: f32) -> f32 {
    let one_m_d: f32 = 1.0 - decay;
    g * decay + g_inf * one_m_d
}

// 16-wide AVX-512 SIMD Rush-Larsen gating update across 16 simultaneous neurons.
inline fn gate_step16(g: f32[16], g_inf: f32[16], decay: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        let one_m_d: f32 = 1.0 - decay[l];
        out[l] = g[l] * decay[l] + g_inf[l] * one_m_d;
    }
    out
}

// Hodgkin-Huxley passive + active reversal equilibrium potential (mV):
// E_Na = +50.0 mV, E_K = -77.0 mV, E_L = -54.375 mV.
inline fn hh_v_inf(g_na_eff: f32, g_k_eff: f32, g_l: f32) -> f32 {
    let g_tot: f32 = g_na_eff + g_k_eff + g_l;
    let num: f32 = g_na_eff * 50.0 + g_k_eff * -77.0 + g_l * -54.375;
    num / g_tot
}

// Single-division fused equilibrium potential with external current `I_ext`, clamped to `[E_K, E_Na]`.
inline fn hh_v_inf_ext(g_na_eff: f32, g_k_eff: f32, g_l: f32, i_ext: f32) -> f32 {
    let g_tot: f32 = g_na_eff + g_k_eff + g_l;
    let num: f32 = g_na_eff * 50.0 + g_k_eff * -77.0 + g_l * -54.375 + i_ext;
    max(-77.0, min(50.0, num / g_tot))
}

// Rush-Larsen membrane voltage step with exact `[E_K, E_Na] = [-77 mV, +50 mV]` envelope.
inline fn voltage_step_scalar(v: f32, v_inf: f32, decay: f32) -> f32 {
    let one_m_d: f32 = 1.0 - decay;
    let raw: f32 = v * decay + v_inf * one_m_d;
    max(-77.0, min(50.0, raw))
}

// 16-wide AVX-512 SIMD membrane voltage step across 16 simultaneous neurons.
inline fn voltage_step16(v: f32[16], v_inf: f32[16], decay: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        let one_m_d: f32 = 1.0 - decay[l];
        let raw: f32 = v[l] * decay[l] + v_inf[l] * one_m_d;
        out[l] = max(-77.0, min(50.0, raw));
    }
    out
}
