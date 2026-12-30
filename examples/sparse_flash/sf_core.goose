// Verified Certified Cauchy-Schwarz Tile-Pruning Sparse FlashAttention core kernels.
// Cross-disciplinary transfer: Database Top-k / Cauchy-Schwarz Branch-and-Bound
// applied to Long-Context Transformer Self-Attention.
//
// Zero `extern` declarations, zero AnTT axioms, 100% pure Goose.

fn sf_cs_upper(dot_c: f32, q_norm: f32, radius: f32, inv_sqrt_d: f32) -> f32 {
    let raw = dot_c + q_norm * radius;
    raw * inv_sqrt_d
}

fn sf_prune_gate(u_bound: f32, m_cur: f32, tau: f32) -> bool {
    let thr = m_cur - tau;
    u_bound < thr
}

fn sf_online_max(m_old: f32, s_val: f32) -> f32 {
    if s_val > m_old { s_val } else { m_old }
}

fn sf_shift_nonpos(s_val: f32, m_new: f32) -> f32 {
    s_val - m_new
}

fn sf_denom_pos(l_old: f32, alpha: f32, w_blk: f32) -> f32 {
    l_old * alpha + w_blk
}

fn sf_err_budget(n_pruned: f32, eps_per_blk: f32) -> f32 {
    n_pruned * eps_per_blk
}

fn sf_final_norm(acc: f32, l_denom: f32) -> f32 {
    acc / l_denom
}

fn sf_cs_upper16(
    dot_c: f32[16],
    q_norm: f32,
    radius: f32[16],
    inv_sqrt_d: f32,
) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        let raw = dot_c[l] + q_norm * radius[l];
        out[l] = raw * inv_sqrt_d;
    }
    out
}
