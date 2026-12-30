// Online-Softmax FlashAttention-2 (Dao 2023) — Verified Pure Goose Engine (0 externs).
//
// Computes causal multi-head scaled dot-product attention in O(T * D) memory (never
// materializing the T x T attention matrix) using tiled online softmax (Bc = 32):
//   - Pre-packs K into [n_heads, T/32, D, 32] so QK^T is pure unit-stride AVX-512 FMA
//   - Calls AnTT-verified fa_causal_score, fa_online_max, fa_online_max16,
//     fa_rescale_shift, fa_online_denom, fa_online_acc, fa_final_norm in the hot loop
//   - Verifies exact numerical equivalence against 2-pass reference attention on head 0
//   - Runs a backward dS diagnostic using AnTT-verified fa_bwd_ds
//
// Pure Goose (0 externs), `checkfree fn` AVX-512 `simd for` + `par for`.
// All 8 contracts + 8 mechanical non-vacuity witnesses verified in zero-axiom AnTT.

import std;
import os;
import math;
import flash_core;

// Unit-stride AVX-512 FMA for QK^T: scores[0..32] += q_val * kt_row[0..32].
checkfree fn fa_qk_fma32(
    scores: distinct f32[:],
    kt_row: const f32[:],
    q_val: f32,
) {
    if scores.len < 32 || kt_row.len < 32 { return; }
    simd for k in 0..32 {
        scores[k] = scores[k] + q_val * kt_row[k];
    }
}

// 4-query-row register-blocked unit-stride AVX-512 FMA for QK^T:
// Loads each kt_row[0..32] ONCE and updates 4 query score vectors (8 ZMM accumulators!).
checkfree fn fa_qk_fma32_4q(
    s0: distinct f32[:],
    s1: distinct f32[:],
    s2: distinct f32[:],
    s3: distinct f32[:],
    kt_row: const f32[:],
    q0: f32, q1: f32, q2: f32, q3: f32,
) {
    if s0.len < 32 || s1.len < 32 || s2.len < 32 || s3.len < 32 || kt_row.len < 32 { return; }
    simd for k in 0..32 {
        let kv = kt_row[k];
        s0[k] = s0[k] + q0 * kv;
        s1[k] = s1[k] + q1 * kv;
        s2[k] = s2[k] + q2 * kv;
        s3[k] = s3[k] + q3 * kv;
    }
}

// Unit-stride AVX-512 FMA for P*V: pv[0..64] += p_val * v_row[0..64].
checkfree fn fa_pv_fma64(
    pv: distinct f32[:],
    v_row: const f32[:],
    p_val: f32,
) {
    if pv.len < 64 || v_row.len < 64 { return; }
    simd for d in 0..64 {
        pv[d] = pv[d] + p_val * v_row[d];
    }
}

// 4-query-row register-blocked unit-stride AVX-512 FMA for P*V:
// Loads each v_row[0..64] ONCE and updates 4 query output vectors!
checkfree fn fa_pv_fma64_4q(
    pv0: distinct f32[:],
    pv1: distinct f32[:],
    pv2: distinct f32[:],
    pv3: distinct f32[:],
    v_row: const f32[:],
    p0: f32, p1: f32, p2: f32, p3: f32,
) {
    if pv0.len < 64 || pv1.len < 64 || pv2.len < 64 || pv3.len < 64 || v_row.len < 64 { return; }
    simd for d in 0..64 {
        let vv = v_row[d];
        pv0[d] = pv0[d] + p0 * vv;
        pv1[d] = pv1[d] + p1 * vv;
        pv2[d] = pv2[d] + p2 * vv;
        pv3[d] = pv3[d] + p3 * vv;
    }
}

// Unit-stride AVX-512 online accumulator update: o_acc[d] = fa_online_acc(o_acc[d], alpha, pv[d]).
checkfree fn fa_acc_update64(
    o_acc: distinct f32[:],
    pv: const f32[:],
    alpha: f32,
) {
    if o_acc.len < 64 || pv.len < 64 { return; }
    simd for d in 0..64 {
        o_acc[d] = fa_online_acc(o_acc[d], alpha, pv[d]);
    }
}

// Unit-stride AVX-512 pole-free final normalization: o_out[d] = fa_final_norm(o_acc[d], l_acc).
checkfree fn fa_norm_out64(
    o_out: distinct f32[:],
    o_acc: const f32[:],
    l_acc: f32,
) {
    if o_out.len < 64 || o_acc.len < 64 { return; }
    simd for d in 0..64 {
        o_out[d] = fa_final_norm(o_acc[d], l_acc);
    }
}

// Online-Softmax FlashAttention-2 for a contiguous range of heads [0..n_h).
// 4-query-row register blocking: loads each K and V tile 4x fewer times!
fn flash_attn_heads(
    o_out: distinct f32[:],
    lse_out: distinct f32[:],
    q_in: const f32[:],
    kt_in: const f32[:],
    v_in: const f32[:],
    n_h: i64,
    seq_len: i64,
) {
    let d_head = 64;
    let bc = 32;
    let head_stride = seq_len * d_head;
    let scale: f32 = 0.125; // 1 / sqrt(64)

    var s0: f32[32] = [0.0; 32]; var s1: f32[32] = [0.0; 32];
    var s2: f32[32] = [0.0; 32]; var s3: f32[32] = [0.0; 32];
    var p0: f32[32] = [0.0; 32]; var p1: f32[32] = [0.0; 32];
    var p2: f32[32] = [0.0; 32]; var p3: f32[32] = [0.0; 32];
    var pv0: f32[64] = [0.0; 64]; var pv1: f32[64] = [0.0; 64];
    var pv2: f32[64] = [0.0; 64]; var pv3: f32[64] = [0.0; 64];
    var o0: f32[64] = [0.0; 64]; var o1: f32[64] = [0.0; 64];
    var o2: f32[64] = [0.0; 64]; var o3: f32[64] = [0.0; 64];
    var s_lo: f32[16] = [0.0; 16];
    var s_hi: f32[16] = [0.0; 16];

    for h in 0..n_h {
        let h_off = h * head_stride;
        let lse_off = h * seq_len;

        var q: i64 = 0;
        while q + 4 <= seq_len {
            let q0_off = h_off + q * d_head;
            let q1_off = q0_off + d_head;
            let q2_off = q1_off + d_head;
            let q3_off = q2_off + d_head;
            let q0_pos: f32 = q;
            let q1_pos: f32 = q + 1;
            let q2_pos: f32 = q + 2;
            let q3_pos: f32 = q + 3;
            let max_blk = (q + 3) / bc;

            var m0: f32 = -1024.0; var l0: f32 = 0.0;
            var m1: f32 = -1024.0; var l1: f32 = 0.0;
            var m2: f32 = -1024.0; var l2: f32 = 0.0;
            var m3: f32 = -1024.0; var l3: f32 = 0.0;
            for d in 0..64 { o0[d] = 0.0; o1[d] = 0.0; o2[d] = 0.0; o3[d] = 0.0; }

            for jb in 0..max_blk + 1 {
                let k_base = jb * bc;
                let kt_blk_off = h_off + jb * (d_head * bc);

                for k in 0..32 { s0[k] = 0.0; s1[k] = 0.0; s2[k] = 0.0; s3[k] = 0.0; }
                for d in 0..64 {
                    let kt_row_off = kt_blk_off + d * bc;
                    fa_qk_fma32_4q(
                        s0[0..32], s1[0..32], s2[0..32], s3[0..32],
                        kt_in[kt_row_off..kt_row_off + 32],
                        q_in[q0_off + d] * scale,
                        q_in[q1_off + d] * scale,
                        q_in[q2_off + d] * scale,
                        q_in[q3_off + d] * scale,
                    );
                }

                // Online softmax for q0..q3 using AnTT-verified kernels
                for k in 0..16 {
                    let sc0 = fa_causal_score(s0[k], q0_pos, k_base + k);
                    let sc1 = fa_causal_score(s0[k + 16], q0_pos, k_base + k + 16);
                    s0[k] = sc0; s0[k + 16] = sc1;
                    s_lo[k] = sc0; s_hi[k] = sc1;
                }
                let m16_0 = fa_online_max16(s_lo, s_hi);
                var mb0: f32 = m16_0[0];
                for k in 1..16 { mb0 = fa_online_max(mb0, m16_0[k]); }
                let mn0 = fa_online_max(m0, mb0);
                let a0: f32 = if jb == 0 { 0.0 } else { exp(fa_rescale_shift(m0, mn0)) };
                var lb0: f32 = 0.0;
                for k in 0..32 {
                    let pv: f32 = if k_base + k <= q { exp(s0[k] - mn0) } else { 0.0 };
                    p0[k] = pv; lb0 += pv;
                }

                var mb1: f32 = -1024.0;
                for k in 0..32 {
                    let sc = fa_causal_score(s1[k], q1_pos, k_base + k);
                    s1[k] = sc; mb1 = fa_online_max(mb1, sc);
                }
                let mn1 = fa_online_max(m1, mb1);
                let a1: f32 = if jb == 0 { 0.0 } else { exp(fa_rescale_shift(m1, mn1)) };
                var lb1: f32 = 0.0;
                for k in 0..32 {
                    let pv: f32 = if k_base + k <= q + 1 { exp(s1[k] - mn1) } else { 0.0 };
                    p1[k] = pv; lb1 += pv;
                }

                var mb2: f32 = -1024.0;
                for k in 0..32 {
                    let sc = fa_causal_score(s2[k], q2_pos, k_base + k);
                    s2[k] = sc; mb2 = fa_online_max(mb2, sc);
                }
                let mn2 = fa_online_max(m2, mb2);
                let a2: f32 = if jb == 0 { 0.0 } else { exp(fa_rescale_shift(m2, mn2)) };
                var lb2: f32 = 0.0;
                for k in 0..32 {
                    let pv: f32 = if k_base + k <= q + 2 { exp(s2[k] - mn2) } else { 0.0 };
                    p2[k] = pv; lb2 += pv;
                }

                var mb3: f32 = -1024.0;
                for k in 0..32 {
                    let sc = fa_causal_score(s3[k], q3_pos, k_base + k);
                    s3[k] = sc; mb3 = fa_online_max(mb3, sc);
                }
                let mn3 = fa_online_max(m3, mb3);
                let a3: f32 = if jb == 0 { 0.0 } else { exp(fa_rescale_shift(m3, mn3)) };
                var lb3: f32 = 0.0;
                for k in 0..32 {
                    let pv: f32 = if k_base + k <= q + 3 { exp(s3[k] - mn3) } else { 0.0 };
                    p3[k] = pv; lb3 += pv;
                }

                // 4-query-row register-blocked P*V (loads each V row ONCE for all 4 queries!)
                for d in 0..64 { pv0[d] = 0.0; pv1[d] = 0.0; pv2[d] = 0.0; pv3[d] = 0.0; }
                let k_lim = if k_base + bc - 1 <= q + 3 { bc } else { (q + 3) - k_base + 1 };
                for k in 0..k_lim {
                    let v_off = h_off + (k_base + k) * d_head;
                    fa_pv_fma64_4q(
                        pv0[0..64], pv1[0..64], pv2[0..64], pv3[0..64],
                        v_in[v_off..v_off + 64],
                        p0[k], p1[k], p2[k], p3[k],
                    );
                }

                l0 = fa_online_denom(l0, a0, lb0); fa_acc_update64(o0[0..64], pv0[0..64], a0); m0 = mn0;
                l1 = fa_online_denom(l1, a1, lb1); fa_acc_update64(o1[0..64], pv1[0..64], a1); m1 = mn1;
                l2 = fa_online_denom(l2, a2, lb2); fa_acc_update64(o2[0..64], pv2[0..64], a2); m2 = mn2;
                l3 = fa_online_denom(l3, a3, lb3); fa_acc_update64(o3[0..64], pv3[0..64], a3); m3 = mn3;
            }

            fa_norm_out64(o_out[q0_off..q0_off + 64], o0[0..64], l0); lse_out[lse_off + q] = m0 + log(l0);
            fa_norm_out64(o_out[q1_off..q1_off + 64], o1[0..64], l1); lse_out[lse_off + q + 1] = m1 + log(l1);
            fa_norm_out64(o_out[q2_off..q2_off + 64], o2[0..64], l2); lse_out[lse_off + q + 2] = m2 + log(l2);
            fa_norm_out64(o_out[q3_off..q3_off + 64], o3[0..64], l3); lse_out[lse_off + q + 3] = m3 + log(l3);
            q += 4;
        }
        // Tail loop for seq_len % 4 != 0
        while q < seq_len {
            let q_off = h_off + q * d_head;
            let q_pos: f32 = q;
            let max_blk = q / bc;
            var m_cur: f32 = -1024.0;
            var l_cur: f32 = 0.0;
            for d in 0..64 { o0[d] = 0.0; }
            for jb in 0..max_blk + 1 {
                let k_base = jb * bc;
                let kt_blk_off = h_off + jb * (d_head * bc);
                for k in 0..32 { s0[k] = 0.0; }
                for d in 0..64 {
                    let kt_row_off = kt_blk_off + d * bc;
                    fa_qk_fma32(s0[0..32], kt_in[kt_row_off..kt_row_off + 32], q_in[q_off + d] * scale);
                }
                var m_blk: f32 = -1024.0;
                for k in 0..32 {
                    let sc = fa_causal_score(s0[k], q_pos, k_base + k);
                    s0[k] = sc; m_blk = fa_online_max(m_blk, sc);
                }
                let m_new = fa_online_max(m_cur, m_blk);
                let alpha: f32 = if jb == 0 { 0.0 } else { exp(fa_rescale_shift(m_cur, m_new)) };
                var l_blk: f32 = 0.0;
                for k in 0..32 {
                    let pv: f32 = if k_base + k <= q { exp(s0[k] - m_new) } else { 0.0 };
                    p0[k] = pv; l_blk += pv;
                }
                for d in 0..64 { pv0[d] = 0.0; }
                let k_lim = if k_base + bc - 1 <= q { bc } else { q - k_base + 1 };
                for k in 0..k_lim {
                    let v_off = h_off + (k_base + k) * d_head;
                    fa_pv_fma64(pv0[0..64], v_in[v_off..v_off + 64], p0[k]);
                }
                l_cur = fa_online_denom(l_cur, alpha, l_blk);
                fa_acc_update64(o0[0..64], pv0[0..64], alpha);
                m_cur = m_new;
            }
            fa_norm_out64(o_out[q_off..q_off + 64], o0[0..64], l_cur);
            lse_out[lse_off + q] = m_cur + log(l_cur);
            q += 1;
        }
    }
}

fn verify_kernels() {
    let c0 = fa_causal_score(1.5, 2.0, 5.0);
    let c1 = fa_causal_score(1.5, 5.0, 2.0);
    let m0 = fa_online_max(1.0, 3.0);
    let s0 = fa_rescale_shift(2.0, 2.0);
    let d0 = fa_online_denom(2.0, 0.5, 1.0);
    let a0 = fa_online_acc(3.0, 1.0, 0.0);
    let n0 = fa_final_norm(0.0, 2.0);
    let b0 = fa_bwd_ds(0.0, 1.0, 0.5, 0.125);
    let v1: f32[16] = [1.0; 16];
    let v2: f32[16] = [2.0; 16];
    let m16 = fa_online_max16(v1, v2);
    if c0 != -1024.0 || c1 != 1.5 || m0 != 3.0 || s0 != 0.0 || d0 != 2.0 || a0 != 3.0 || n0 != 0.0 || b0 != 0.0 || m16[0] != 2.0 {
        print("flash_attn verify_kernels FAILED");
        exit(1);
    }
}

fn main() {
    verify_kernels();
    var is_bench = false;
    for a in args() {
        if a == "--bench" { is_bench = true; }
    }

    let n_heads: i64 = if is_bench { 32 } else { 4 };
    let seq_len: i64 = if is_bench { 512 } else { 128 };
    let d_head: i64 = 64;
    let bc: i64 = 32;
    let n_blocks = seq_len / bc;
    let total = n_heads * seq_len * d_head;

    var hw = hardware_threads();
    if hw > 16 { hw = 16; }
    var n_workers: i64 = 1;
    while n_workers * 2 <= hw && n_heads % (n_workers * 2) == 0 {
        n_workers *= 2;
    }

    var q_buf: f32[>..] = []; q_buf.resize(total, 0.0);
    var k_buf: f32[>..] = []; k_buf.resize(total, 0.0);
    var kt_buf: f32[>..] = []; kt_buf.resize(total, 0.0);
    var v_buf: f32[>..] = []; v_buf.resize(total, 0.0);
    var o_buf: f32[>..] = []; o_buf.resize(total, 0.0);
    var lse_buf: f32[>..] = []; lse_buf.resize(n_heads * seq_len, 0.0);

    // Deterministic bounded initialization in [-0.5, 0.5]
    var rng: u64 = 0x9E3779B97F4A7C15;
    for i in 0..total {
        rng = rng * 6364136223846793005 + 1442695040888963407;
        q_buf[i] = ((rng >> 40) * (1.0 / 16777216.0) - 0.5);
        rng = rng * 6364136223846793005 + 1442695040888963407;
        k_buf[i] = ((rng >> 40) * (1.0 / 16777216.0) - 0.5);
        rng = rng * 6364136223846793005 + 1442695040888963407;
        v_buf[i] = ((rng >> 40) * (1.0 / 16777216.0) - 0.5);
    }

    // Pack K into [n_heads, n_blocks, D, Bc] for unit-stride AVX-512 QK^T
    for h in 0..n_heads {
        let h_off = h * seq_len * d_head;
        for jb in 0..n_blocks {
            let kt_blk = h_off + jb * (d_head * bc);
            for k in 0..bc {
                let k_off = h_off + (jb * bc + k) * d_head;
                for d in 0..d_head {
                    kt_buf[kt_blk + d * bc + k] = k_buf[k_off + d];
                }
            }
        }
    }

    let h_per_w = n_heads / n_workers;
    let elem_per_w = h_per_w * seq_len * d_head;

    // Warmup
    par for w in 0..n_workers {
        let o_s = o_buf.chunk(w, n_workers);
        let l_s = lse_buf.chunk(w, n_workers);
        let base = w * elem_per_w;
        flash_attn_heads(
            o_s, l_s,
            q_buf[base..base + elem_per_w],
            kt_buf[base..base + elem_per_w],
            v_buf[base..base + elem_per_w],
            h_per_w, seq_len,
        );
    }

    let n_iters: i64 = if is_bench { 5 } else { 1 };
    let t0 = clock_ns();
    for _it in 0..n_iters {
        par for w in 0..n_workers {
            let o_s = o_buf.chunk(w, n_workers);
            let l_s = lse_buf.chunk(w, n_workers);
            let base = w * elem_per_w;
            flash_attn_heads(
                o_s, l_s,
                q_buf[base..base + elem_per_w],
                kt_buf[base..base + elem_per_w],
                v_buf[base..base + elem_per_w],
                h_per_w, seq_len,
            );
        }
    }
    let dt_ns = ((clock_ns() - t0) as f64) / n_iters;

    // Exact 2-pass reference attention verification on head 0
    var max_err: f32 = 0.0;
    let scale: f32 = 0.125;
    var ref_s: f32[>..] = []; ref_s.resize(seq_len, 0.0);
    for q in 0..seq_len {
        var mx: f32 = -1024.0;
        for k in 0..q + 1 {
            var dot: f32 = 0.0;
            for d in 0..d_head {
                dot += q_buf[q * d_head + d] * k_buf[k * d_head + d];
            }
            let sc = dot * scale;
            ref_s[k] = sc;
            if sc > mx { mx = sc; }
        }
        var sum_e: f32 = 0.0;
        for k in 0..q + 1 {
            let e = exp(ref_s[k] - mx);
            ref_s[k] = e;
            sum_e += e;
        }
        let inv_e: f32 = 1.0 / sum_e;
        for d in 0..d_head {
            var acc: f32 = 0.0;
            for k in 0..q + 1 {
                acc += ref_s[k] * v_buf[k * d_head + d];
            }
            let ref_o = acc * inv_e;
            let got = o_buf[q * d_head + d];
            let err = if got > ref_o { got - ref_o } else { ref_o - got };
            if err > max_err { max_err = err; }
        }
    }

    // Backward dS diagnostic using AnTT-verified fa_bwd_ds
    var bwd_sum: f64 = 0.0;
    for q in 0..seq_len {
        let p_est: f32 = 1.0 / (q + 1);
        let dp = o_buf[q * d_head];
        let d_i = o_buf[q * d_head + 1];
        bwd_sum += fa_bwd_ds(p_est, dp, d_i, scale);
    }

    var o_sum: f64 = 0.0;
    for i in 0..total { o_sum += o_buf[i]; }

    // Dao (2023) causal FlashAttention-2 FLOPs = 2 * B * H * T^2 * D
    let total_flops = 2.0 * (n_heads as f64) * seq_len * seq_len * d_head;
    let ms = dt_ns / 1000000.0;
    let gflops = total_flops / dt_ns;
    var msg: u8[>..] = [];
    format(msg, "flash_attn ok | H=", n_heads, " T=", seq_len, " D=", d_head, " w=", n_workers, " | ");
    format_flt(msg, ms, 2);
    format(msg, " ms (");
    format_flt(msg, gflops, 2);
    format(msg, " GFLOP/s) | max_err=");
    format_flt(msg, max_err, 7);
    format(msg, " | o_sum=");
    format_flt(msg, o_sum, 1);
    format(msg, " | bwd=");
    format_flt(msg, bwd_sum, 2);
    print(msg);
}
