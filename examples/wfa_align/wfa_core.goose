// Long-read affine-gap Wavefront Alignment (WFA2) & Minimap2 anchor chaining
// verified kernels in 100% pure Goose (0 externs).

// WFA2 insertion wavefront recurrence: I_{s,k} = max(M_{s-o-e,k-1}, I_{s-e,k-1}) + 1.
fn wfa_next_i(m_open: i32, i_ext: i32) -> i32 {
    let best = if m_open >= i_ext { m_open } else { i_ext };
    return best + 1;
}

// WFA2 deletion wavefront recurrence: D_{s,k} = max(M_{s-o-e,k+1}, D_{s-e,k+1}).
fn wfa_next_d(m_open: i32, d_ext: i32) -> i32 {
    return if m_open >= d_ext { m_open } else { d_ext };
}

// WFA2 match/mismatch wavefront recurrence: M_{s,k} = max(M_{s-x,k} + 1, I_{s,k}, D_{s,k}).
fn wfa_next_m(m_sub: i32, ins: i32, del: i32) -> i32 {
    let sub1 = m_sub + 1;
    let id_max = if ins >= del { ins } else { del };
    return if sub1 >= id_max { sub1 } else { id_max };
}

// 16-diagonal AVX-512 WFA2 M-wavefront update.
fn wfa_next_m16(m_sub: i32[16], ins: i32[16], del: i32[16]) -> i32[16] {
    var out: i32[16] = [0; 16];
    simd for l in 16 {
        out[l] = wfa_next_m(m_sub[l], ins[l], del[l]);
    }
    return out;
}

// Minimap2 anchor chaining non-overlapping match gain: min(min(dq, dr), w).
fn chain_alpha(dq: i32, dr: i32, w: i32) -> i32 {
    let span = if dq <= dr { dq } else { dr };
    return if span <= w { span } else { w };
}

// Minimap2 diagonal gap difference |dq - dr| (non-negative and symmetric).
fn chain_gap_diff(dq: i32, dr: i32) -> i32 {
    return if dq >= dr { dq - dr } else { dr - dq };
}

// Minimap2 chaining candidate transition score: prev_f + alpha(dq, dr, w) - pen.
fn chain_step_score(prev_f: i32, dq: i32, dr: i32, w: i32, pen: i32) -> i32 {
    return prev_f + chain_alpha(dq, dr, w) - pen;
}

// 16-predecessor AVX-512 minimap2 anchor gain evaluation.
fn chain_alpha16(dq: i32[16], dr: i32[16], w: i32[16]) -> i32[16] {
    var out: i32[16] = [0; 16];
    simd for l in 16 {
        out[l] = chain_alpha(dq[l], dr[l], w[l]);
    }
    return out;
}
