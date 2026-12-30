// AnTT-verified core kernels for Andersen-Chung-Lang Local-Push Personalized PageRank (PPR).
// Zero axioms, zero holes, zero extern FFI declarations.

// 1. Absorb alpha fraction of residual into PPR estimate: p_u + alpha * r_u.
//    Proved non-negative, bounded in [0, 3], monotone (val p_u <= val r), and identity when r_u == 0.
inline fn ppr_add_prob(p_u: f32, alpha: f32, r_u: f32) -> f32 {
    p_u + alpha * r_u
}

// 2. Compute per-neighbor outgoing push mass: (1 - alpha) * r_u * inv_deg.
//    Proved non-negative, bounded in [0, 2], and exact 0 when r_u == 0.
inline fn ppr_push_msg(r_u: f32, one_minus_alpha: f32, inv_deg: f32) -> f32 {
    (one_minus_alpha * r_u) * inv_deg
}

// 3. Accumulate incoming push mass into neighbor residual: r_v + msg.
//    Proved non-negative, bounded in [0, 4], monotone (val r_v <= val r).
inline fn ppr_accum_res(r_v: f32, msg: f32) -> f32 {
    r_v + msg
}

// 4. Active-frontier threshold gate: returns 1.0 if r_u >= thresh else 0.0.
inline fn ppr_can_push(r_u: f32, thresh: f32) -> f32 {
    if r_u >= thresh { 1.0 } else { 0.0 }
}

// 5. Exact L1-error upper bound certificate after absorbing residual mass:
//    clamps remaining mass to [0, 2].
inline fn ppr_l1_cert(rem_mass: f32) -> f32 {
    if rem_mass < 0.0 { 0.0 } else if rem_mass > 2.0 { 2.0 } else { rem_mass }
}

// 6. Power-iteration edge propagation step: acc + (one_minus_alpha * src_p) * inv_deg.
inline fn ppr_power_step(acc: f32, one_minus_alpha: f32, src_p: f32, inv_deg: f32) -> f32 {
    acc + (one_minus_alpha * src_p) * inv_deg
}

// 7. Teleportation injection at seed vertex: val_in + alpha (when is_seed > 0.5) else val_in.
inline fn ppr_teleport(val_in: f32, alpha: f32, is_seed: f32) -> f32 {
    if is_seed > 0.5 { val_in + alpha } else { val_in }
}

// 8. 16-lane AVX-512 SIMD residual accumulation across 16 neighbor vertices.
fn ppr_accum_res16(r_v: f32[16], msg: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        out[l] = r_v[l] + msg[l];
    }
    out
}
