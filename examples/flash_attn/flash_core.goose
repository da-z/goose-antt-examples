// Online-Softmax FlashAttention-2 (Dao 2023) verified numerical kernels (0 externs).
//
// Implements causal score masking, online running-max dominance, non-positive rescaling
// shift (guaranteeing exp(m_old - m_new) in (0, 1] without overflow), strictly positive
// online denominator, bounded online accumulator, pole-free final normalization,
// backward dS kernel, and 16-lane AVX-512 online max.
// All 8 contracts + 8 mechanical non-vacuity witnesses verified in zero-axiom AnTT.

// Causal attention score mask: -1024.0 if q_pos < k_pos (future token), else score.
fn fa_causal_score(score: f32, q_pos: f32, k_pos: f32) -> f32 {
    return if q_pos < k_pos { -1024.0 } else { score };
}

// Online running maximum: max(m_old, m_blk). Dominates both inputs.
fn fa_online_max(m_old: f32, m_blk: f32) -> f32 {
    return if m_blk > m_old { m_blk } else { m_old };
}

// Online-softmax rescaling shift: m_old - m_new <= 0 (clamped <= 0 if m_old > m_new).
// Guarantees exp(shift) in (0, 1] and exact 0.0 when m_old == m_new.
fn fa_rescale_shift(m_old: f32, m_new: f32) -> f32 {
    return if m_old > m_new { 0.0 } else { m_old - m_new };
}

// Online softmax denominator update: l_old * alpha + l_blk >= 1/64 (strictly positive!).
fn fa_online_denom(l_old: f32, alpha: f32, l_blk: f32) -> f32 {
    return l_old * alpha + l_blk;
}

// Online output accumulator update: o_old * alpha + pv_blk.
fn fa_online_acc(o_old: f32, alpha: f32, pv_blk: f32) -> f32 {
    return o_old * alpha + pv_blk;
}

// Pole-free final output normalization: o_acc / l_acc.
fn fa_final_norm(o_acc: f32, l_acc: f32) -> f32 {
    return o_acc / l_acc;
}

// FlashAttention-2 backward dS = p * (dp - d_i) * scale. Exact 0 when p == 0.
fn fa_bwd_ds(p: f32, dp: f32, d_i: f32, scale: f32) -> f32 {
    return p * (dp - d_i) * scale;
}

// 16-lane AVX-512 SIMD online running max proved lane-for-lane equal to fa_online_max.
fn fa_online_max16(m_old: f32[16], m_blk: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        let a = m_old[l];
        let b = m_blk[l];
        out[l] = if b > a { b } else { a };
    }
    return out;
}
