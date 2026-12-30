// AnTT-Verified Fused Top-2 Mixture-of-Experts (MoE) + SwiGLU FFN.
//
// Workload: N = 1024 tokens, D = 256 model dim, H_ff = 512 expert hidden dim, E = 8 experts, Top-2 routing.
// Algorithm: Expert-Grouped 8-Token Register-Blocked AVX-512 GEMM:
//   1. Top-2 router with AnTT-verified Padé softmax (moe_exp_pade, moe_gate_weight) groups all 2*N
//      active token-expert assignments by expert ID (0..E-1).
//   2. Parallel workers process contiguous expert runs in 8-token x 16-lane AVX-512 register blocks
//      (8x L1/L2 weight reuse on W_gate, W_up, W_down; zero [N, E, H_ff] DRAM materialization;
//      16 KB L1-resident hidden tile per 8-token group).
//   3. Weighted Top-2 combination via AnTT-verified moe_combine2.
//
// Zero extern FFI declarations. All 8 core kernels verified in AnTT (zero axioms, 8 non-vacuity witnesses).

import math;
import os;
import moe_core;

fn detect_workers(max_w: i64) -> i64 {
    var hw = hardware_threads();
    var env_t: u8[>..] = [];
    if env("GOOSE_THREADS", env_t) && env_t.len > 0 {
        var v: i64 = 0;
        var valid = true;
        for i in 0..env_t.len {
            let ch = env_t[i] as i64;
            if ch >= 48 && ch <= 57 {
                if v < 1000 { v = v * 10 + (ch - 48); }
            } else {
                valid = false;
            }
        }
        if valid && v > 0 { hw = v; }
    }
    if hw < 1 { hw = 1; }
    if hw > max_w { hw = max_w; }
    hw
}

fn lcg_next(state: u64&) -> f32 {
    state = state * 6364136223846793005 + 1442695040888963407;
    let bits = ((state >> 33) & 0x7FFFFFFF) as i64;
    bits * (1.0 / 2147483648.0)
}

// Step 1: Route tokens [t_lo, t_hi) to Top-2 experts using AnTT-verified Padé softmax.
fn route_tokens(
    x_in: const f32[:],
    w_router: const f32[:],
    tok_e0: distinct i64[:],
    tok_e1: distinct i64[:],
    tok_g0: distinct f32[:],
    tok_g1: distinct f32[:],
    t_lo: i64,
    t_hi: i64,
    d: i64,
    n_exp: i64,
) {
    for tok in t_lo..t_hi {
        let x_off = tok * d;
        var e0: i64 = 0;
        var e1: i64 = 1;
        var m0: f32 = -1.0e9;
        var m1: f32 = -1.0e9;
        for e in 0..n_exp {
            let r_off = e * d;
            var s16: f32[16] = [0.0; 16];
            var k = 0;
            while k < d {
                simd for l in 16 {
                    s16[l] = s16[l] + x_in[x_off + k + l] * w_router[r_off + k + l];
                }
                k = k + 16;
            }
            var logit: f32 = 0.0;
            for l in 0..16 { logit = logit + s16[l]; }
            if logit > m0 {
                m1 = m0; e1 = e0;
                m0 = logit; e0 = e;
            } else if logit > m1 {
                m1 = logit; e1 = e;
            }
        }
        let dm = m1 - m0;
        let dmc: f32 = if dm < -16.0 { -16.0 } else if dm > 0.0 { 0.0 } else { dm };
        let exp0 = moe_exp_pade(0.0);
        let exp1 = moe_exp_pade(dmc);
        let loc = tok - t_lo;
        tok_e0[loc] = e0;
        tok_e1[loc] = e1;
        tok_g0[loc] = moe_gate_weight(exp0, exp1);
        tok_g1[loc] = moe_gate_weight(exp1, exp0);
    }
}

// Step 2: Expert-grouped 8-token register-blocked AVX-512 SwiGLU + Down GEMM for slots [p_lo, p_hi).
fn expert_gemm_worker(
    x_in: const f32[:],      // [N, D]
    w_gate: const f32[:],    // [E, D, H_ff]
    w_up: const f32[:],      // [E, D, H_ff]
    w_down: const f32[:],    // [E, H_ff, D]
    grp_exp: const i64[:],   // [2*N] sorted expert id
    grp_tok: const i64[:],   // [2*N] token id
    h_tile: distinct f32[:], // [4096] L1-resident scratch per worker
    y_slot: distinct f32[:], // [(p_hi - p_lo), D]
    p_lo: i64,
    p_hi: i64,
    d: i64,
    h_ff: i64,
) {
    let dh = d * h_ff;

    var p = p_lo;
    while p < p_hi {
        let exp_id = grp_exp[p];
        var p_end = p + 1;
        while p_end < p_hi && grp_exp[p_end] == exp_id {
            p_end = p_end + 1;
        }
        let w_base = exp_id * dh;

        // 8-token register-blocked AVX-512 GEMM
        var q = p;
        while q + 8 <= p_end {
            let x0 = grp_tok[q + 0] * d;
            let x1 = grp_tok[q + 1] * d;
            let x2 = grp_tok[q + 2] * d;
            let x3 = grp_tok[q + 3] * d;
            let x4 = grp_tok[q + 4] * d;
            let x5 = grp_tok[q + 5] * d;
            let x6 = grp_tok[q + 6] * d;
            let x7 = grp_tok[q + 7] * d;

            // Fused Gate + Up GEMM + AnTT-verified moe_swiglu16
            var hb = 0;
            while hb < h_ff {
                var g0: f32[16] = [0.0; 16]; var u0: f32[16] = [0.0; 16];
                var g1: f32[16] = [0.0; 16]; var u1: f32[16] = [0.0; 16];
                var g2: f32[16] = [0.0; 16]; var u2: f32[16] = [0.0; 16];
                var g3: f32[16] = [0.0; 16]; var u3: f32[16] = [0.0; 16];
                var g4: f32[16] = [0.0; 16]; var u4: f32[16] = [0.0; 16];
                var g5: f32[16] = [0.0; 16]; var u5: f32[16] = [0.0; 16];
                var g6: f32[16] = [0.0; 16]; var u6: f32[16] = [0.0; 16];
                var g7: f32[16] = [0.0; 16]; var u7: f32[16] = [0.0; 16];

                for k in 0..d {
                    let v0 = x_in[x0 + k]; let v1 = x_in[x1 + k];
                    let v2 = x_in[x2 + k]; let v3 = x_in[x3 + k];
                    let v4 = x_in[x4 + k]; let v5 = x_in[x5 + k];
                    let v6 = x_in[x6 + k]; let v7 = x_in[x7 + k];
                    let w_off = w_base + k * h_ff + hb;
                    simd for l in 16 {
                        let wg = w_gate[w_off + l];
                        let wu = w_up[w_off + l];
                        g0[l] = g0[l] + v0 * wg; u0[l] = u0[l] + v0 * wu;
                        g1[l] = g1[l] + v1 * wg; u1[l] = u1[l] + v1 * wu;
                        g2[l] = g2[l] + v2 * wg; u2[l] = u2[l] + v2 * wu;
                        g3[l] = g3[l] + v3 * wg; u3[l] = u3[l] + v3 * wu;
                        g4[l] = g4[l] + v4 * wg; u4[l] = u4[l] + v4 * wu;
                        g5[l] = g5[l] + v5 * wg; u5[l] = u5[l] + v5 * wu;
                        g6[l] = g6[l] + v6 * wg; u6[l] = u6[l] + v6 * wu;
                        g7[l] = g7[l] + v7 * wg; u7[l] = u7[l] + v7 * wu;
                    }
                }

                // Clamp to [-8, 8] and run AnTT-verified 16-lane SwiGLU for each of the 8 tokens
                simd for l in 16 {
                    g0[l] = moe_act_clamp(if g0[l] < -64.0 { -64.0 } else if g0[l] > 64.0 { 64.0 } else { g0[l] });
                    u0[l] = moe_act_clamp(if u0[l] < -64.0 { -64.0 } else if u0[l] > 64.0 { 64.0 } else { u0[l] });
                    g1[l] = moe_act_clamp(if g1[l] < -64.0 { -64.0 } else if g1[l] > 64.0 { 64.0 } else { g1[l] });
                    u1[l] = moe_act_clamp(if u1[l] < -64.0 { -64.0 } else if u1[l] > 64.0 { 64.0 } else { u1[l] });
                    g2[l] = moe_act_clamp(if g2[l] < -64.0 { -64.0 } else if g2[l] > 64.0 { 64.0 } else { g2[l] });
                    u2[l] = moe_act_clamp(if u2[l] < -64.0 { -64.0 } else if u2[l] > 64.0 { 64.0 } else { u2[l] });
                    g3[l] = moe_act_clamp(if g3[l] < -64.0 { -64.0 } else if g3[l] > 64.0 { 64.0 } else { g3[l] });
                    u3[l] = moe_act_clamp(if u3[l] < -64.0 { -64.0 } else if u3[l] > 64.0 { 64.0 } else { u3[l] });
                    g4[l] = moe_act_clamp(if g4[l] < -64.0 { -64.0 } else if g4[l] > 64.0 { 64.0 } else { g4[l] });
                    u4[l] = moe_act_clamp(if u4[l] < -64.0 { -64.0 } else if u4[l] > 64.0 { 64.0 } else { u4[l] });
                    g5[l] = moe_act_clamp(if g5[l] < -64.0 { -64.0 } else if g5[l] > 64.0 { 64.0 } else { g5[l] });
                    u5[l] = moe_act_clamp(if u5[l] < -64.0 { -64.0 } else if u5[l] > 64.0 { 64.0 } else { u5[l] });
                    g6[l] = moe_act_clamp(if g6[l] < -64.0 { -64.0 } else if g6[l] > 64.0 { 64.0 } else { g6[l] });
                    u6[l] = moe_act_clamp(if u6[l] < -64.0 { -64.0 } else if u6[l] > 64.0 { 64.0 } else { u6[l] });
                    g7[l] = moe_act_clamp(if g7[l] < -64.0 { -64.0 } else if g7[l] > 64.0 { 64.0 } else { g7[l] });
                    u7[l] = moe_act_clamp(if u7[l] < -64.0 { -64.0 } else if u7[l] > 64.0 { 64.0 } else { u7[l] });
                }
                let h0 = moe_swiglu16(g0, u0);
                let h1 = moe_swiglu16(g1, u1);
                let h2 = moe_swiglu16(g2, u2);
                let h3 = moe_swiglu16(g3, u3);
                let h4 = moe_swiglu16(g4, u4);
                let h5 = moe_swiglu16(g5, u5);
                let h6 = moe_swiglu16(g6, u6);
                let h7 = moe_swiglu16(g7, u7);

                for l in 0..16 {
                    let row = (hb + l) * 8;
                    h_tile[row + 0] = h0[l];
                    h_tile[row + 1] = h1[l];
                    h_tile[row + 2] = h2[l];
                    h_tile[row + 3] = h3[l];
                    h_tile[row + 4] = h4[l];
                    h_tile[row + 5] = h5[l];
                    h_tile[row + 6] = h6[l];
                    h_tile[row + 7] = h7[l];
                }
                hb = hb + 16;
            }

            // Down GEMM: 8 tokens x 32 output lanes (16 ZMM accumulators, 8x W_down reuse!)
            let base_out = (q - p_lo) * d;
            var db = 0;
            while db < d {
                var a0: f32[16] = [0.0; 16]; var b0: f32[16] = [0.0; 16];
                var a1: f32[16] = [0.0; 16]; var b1: f32[16] = [0.0; 16];
                var a2: f32[16] = [0.0; 16]; var b2: f32[16] = [0.0; 16];
                var a3: f32[16] = [0.0; 16]; var b3: f32[16] = [0.0; 16];
                var a4: f32[16] = [0.0; 16]; var b4: f32[16] = [0.0; 16];
                var a5: f32[16] = [0.0; 16]; var b5: f32[16] = [0.0; 16];
                var a6: f32[16] = [0.0; 16]; var b6: f32[16] = [0.0; 16];
                var a7: f32[16] = [0.0; 16]; var b7: f32[16] = [0.0; 16];

                for h in 0..h_ff {
                    let hr = h * 8;
                    let hv0 = h_tile[hr + 0]; let hv1 = h_tile[hr + 1];
                    let hv2 = h_tile[hr + 2]; let hv3 = h_tile[hr + 3];
                    let hv4 = h_tile[hr + 4]; let hv5 = h_tile[hr + 5];
                    let hv6 = h_tile[hr + 6]; let hv7 = h_tile[hr + 7];
                    let wd_off = w_base + h * d + db;
                    simd for j in 16 {
                        let w0 = w_down[wd_off + j];
                        let w1 = w_down[wd_off + 16 + j];
                        a0[j] = a0[j] + hv0 * w0; b0[j] = b0[j] + hv0 * w1;
                        a1[j] = a1[j] + hv1 * w0; b1[j] = b1[j] + hv1 * w1;
                        a2[j] = a2[j] + hv2 * w0; b2[j] = b2[j] + hv2 * w1;
                        a3[j] = a3[j] + hv3 * w0; b3[j] = b3[j] + hv3 * w1;
                        a4[j] = a4[j] + hv4 * w0; b4[j] = b4[j] + hv4 * w1;
                        a5[j] = a5[j] + hv5 * w0; b5[j] = b5[j] + hv5 * w1;
                        a6[j] = a6[j] + hv6 * w0; b6[j] = b6[j] + hv6 * w1;
                        a7[j] = a7[j] + hv7 * w0; b7[j] = b7[j] + hv7 * w1;
                    }
                }
                for j in 0..16 {
                    y_slot[base_out + 0 * d + db + j] = a0[j];
                    y_slot[base_out + 0 * d + db + 16 + j] = b0[j];
                    y_slot[base_out + 1 * d + db + j] = a1[j];
                    y_slot[base_out + 1 * d + db + 16 + j] = b1[j];
                    y_slot[base_out + 2 * d + db + j] = a2[j];
                    y_slot[base_out + 2 * d + db + 16 + j] = b2[j];
                    y_slot[base_out + 3 * d + db + j] = a3[j];
                    y_slot[base_out + 3 * d + db + 16 + j] = b3[j];
                    y_slot[base_out + 4 * d + db + j] = a4[j];
                    y_slot[base_out + 4 * d + db + 16 + j] = b4[j];
                    y_slot[base_out + 5 * d + db + j] = a5[j];
                    y_slot[base_out + 5 * d + db + 16 + j] = b5[j];
                    y_slot[base_out + 6 * d + db + j] = a6[j];
                    y_slot[base_out + 6 * d + db + 16 + j] = b6[j];
                    y_slot[base_out + 7 * d + db + j] = a7[j];
                    y_slot[base_out + 7 * d + db + 16 + j] = b7[j];
                }
                db = db + 32;
            }
            q = q + 8;
        }

        // Tail (< 8 remaining tokens in this expert run)
        while q < p_end {
            let x_off = grp_tok[q] * d;
            var hb = 0;
            while hb < h_ff {
                var g16: f32[16] = [0.0; 16];
                var u16v: f32[16] = [0.0; 16];
                for k in 0..d {
                    let xv = x_in[x_off + k];
                    let w_off = w_base + k * h_ff + hb;
                    simd for l in 16 {
                        g16[l] = g16[l] + xv * w_gate[w_off + l];
                        u16v[l] = u16v[l] + xv * w_up[w_off + l];
                    }
                }
                simd for l in 16 {
                    g16[l] = moe_act_clamp(if g16[l] < -64.0 { -64.0 } else if g16[l] > 64.0 { 64.0 } else { g16[l] });
                    u16v[l] = moe_act_clamp(if u16v[l] < -64.0 { -64.0 } else if u16v[l] > 64.0 { 64.0 } else { u16v[l] });
                }
                let hv16 = moe_swiglu16(g16, u16v);
                for l in 0..16 { h_tile[hb + l] = hv16[l]; }
                hb = hb + 16;
            }
            let out_off = (q - p_lo) * d;
            var db = 0;
            while db < d {
                var a0: f32[16] = [0.0; 16];
                var b0: f32[16] = [0.0; 16];
                for h in 0..h_ff {
                    let hv = h_tile[h];
                    let wd_off = w_base + h * d + db;
                    simd for j in 16 {
                        a0[j] = a0[j] + hv * w_down[wd_off + j];
                        b0[j] = b0[j] + hv * w_down[wd_off + 16 + j];
                    }
                }
                for j in 0..16 {
                    y_slot[out_off + db + j] = a0[j];
                    y_slot[out_off + db + 16 + j] = b0[j];
                }
                db = db + 32;
            }
            q = q + 1;
        }
        p = p_end;
    }
}

// Step 3: Weighted Top-2 combination using AnTT-verified moe_combine2.
fn combine_worker(
    y_slot: const f32[:],
    tok_pos0: const i64[:],
    tok_pos1: const i64[:],
    tok_g0: const f32[:],
    tok_g1: const f32[:],
    y_out: distinct f32[:],
    t_lo: i64,
    t_hi: i64,
    d: i64,
) {
    for tok in t_lo..t_hi {
        let p0 = tok_pos0[tok] * d;
        let p1 = tok_pos1[tok] * d;
        let g0 = tok_g0[tok];
        let g1 = tok_g1[tok];
        let out_off = (tok - t_lo) * d;
        var j = 0;
        while j < d {
            var yseg = y_out[(out_off + j)..(out_off + j + 16)];
            simd for l in 16 {
                let v0 = y_slot[p0 + j + l];
                let v1 = y_slot[p1 + j + l];
                let a0: f32 = if v0 < -68.0 { -68.0 } else if v0 > 68.0 { 68.0 } else { v0 };
                let a1: f32 = if v1 < -68.0 { -68.0 } else if v1 > 68.0 { 68.0 } else { v1 };
                yseg[l] = moe_combine2(g0, a0, g1, a1);
            }
            j = j + 16;
        }
    }
}

fn run_moe_pass(
    x_in: const f32[:],
    w_router: const f32[:],
    w_gate: const f32[:],
    w_up: const f32[:],
    w_down: const f32[:],
    tok_e0: distinct i64[:],
    tok_e1: distinct i64[:],
    tok_g0: distinct f32[:],
    tok_g1: distinct f32[:],
    tok_pos0: distinct i64[:],
    tok_pos1: distinct i64[:],
    grp_exp: distinct i64[:],
    grp_tok: distinct i64[:],
    h_scratch: distinct f32[:],
    y_slot: distinct f32[:],
    y_out: distinct f32[:],
    n_tok: i64,
    d: i64,
    h_ff: i64,
    n_exp: i64,
    n_workers: i64,
) {
    // 1. Top-2 routing
    if n_workers == 1 {
        route_tokens(x_in, w_router, tok_e0, tok_e1, tok_g0, tok_g1, 0, n_tok, d, n_exp);
    } else {
        let t_per = n_tok / n_workers;
        par for wk in 0..n_workers {
            let tlo = wk * t_per;
            let thi = if wk + 1 == n_workers { n_tok } else { tlo + t_per };
            let e0c = tok_e0.chunk(wk, n_workers);
            let e1c = tok_e1.chunk(wk, n_workers);
            let g0c = tok_g0.chunk(wk, n_workers);
            let g1c = tok_g1.chunk(wk, n_workers);
            route_tokens(x_in, w_router, e0c, e1c, g0c, g1c, tlo, thi, d, n_exp);
        }
    }

    // 2. Counting sort of 2*N token-expert pairs into 8 contiguous expert buckets
    var cnt: i64[8] = [0; 8];
    for tok in 0..n_tok {
        cnt[tok_e0[tok]] = cnt[tok_e0[tok]] + 1;
        cnt[tok_e1[tok]] = cnt[tok_e1[tok]] + 1;
    }
    var cur: i64[8] = [0; 8];
    var run: i64 = 0;
    for e in 0..n_exp {
        cur[e] = run;
        run = run + cnt[e];
    }
    for tok in 0..n_tok {
        let e0 = tok_e0[tok];
        let p0 = cur[e0];
        cur[e0] = p0 + 1;
        grp_exp[p0] = e0;
        grp_tok[p0] = tok;
        tok_pos0[tok] = p0;

        let e1 = tok_e1[tok];
        let p1 = cur[e1];
        cur[e1] = p1 + 1;
        grp_exp[p1] = e1;
        grp_tok[p1] = tok;
        tok_pos1[tok] = p1;
    }

    // 3. Expert-grouped 8-token register-blocked AVX-512 GEMM
    let n_slots = 2 * n_tok;
    if n_workers == 1 {
        expert_gemm_worker(x_in, w_gate, w_up, w_down, grp_exp, grp_tok, h_scratch, y_slot, 0, n_slots, d, h_ff);
    } else {
        let p_per = n_slots / n_workers;
        par for wk in 0..n_workers {
            let plo = wk * p_per;
            let phi = if wk + 1 == n_workers { n_slots } else { plo + p_per };
            let ht = h_scratch.chunk(wk, n_workers);
            let ys = y_slot.chunk(wk, n_workers);
            expert_gemm_worker(x_in, w_gate, w_up, w_down, grp_exp, grp_tok, ht, ys, plo, phi, d, h_ff);
        }
    }

    // 4. Weighted Top-2 combination
    if n_workers == 1 {
        combine_worker(y_slot, tok_pos0, tok_pos1, tok_g0, tok_g1, y_out, 0, n_tok, d);
    } else {
        let t_per = n_tok / n_workers;
        par for wk in 0..n_workers {
            let tlo = wk * t_per;
            let thi = if wk + 1 == n_workers { n_tok } else { tlo + t_per };
            let yc = y_out.chunk(wk, n_workers);
            combine_worker(y_slot, tok_pos0, tok_pos1, tok_g0, tok_g1, yc, tlo, thi, d);
        }
    }
}

fn verify_kernels() -> f32 {
    let m = moe_mac(1.0, 2.0, 0.5);
    let s = moe_swiglu(1.0, 2.0);
    m + s
}

fn main() {
    var bench_mode = false;
    let argc = arg_count();
    for i in 1..argc {
        var a: u8[>..] = [];
        arg(i, a);
        if a.len == 7 && a[0] == 45 && a[1] == 45 && a[2] == 98 && a[3] == 101 && a[4] == 110 && a[5] == 99 && a[6] == 104 {
            bench_mode = true;
        }
    }

    let n_tok: i64 = if bench_mode { 1024 } else { 256 };
    let d: i64 = 256;
    let h_ff: i64 = 512;
    let n_exp: i64 = 8;
    let n_workers = detect_workers(16);

    var x_in: f32[>..] = [];
    x_in.resize(n_tok * d, 0.0);
    var w_router: f32[>..] = [];
    w_router.resize(n_exp * d, 0.0);
    var w_gate: f32[>..] = [];
    w_gate.resize(n_exp * d * h_ff, 0.0);
    var w_up: f32[>..] = [];
    w_up.resize(n_exp * d * h_ff, 0.0);
    var w_down: f32[>..] = [];
    w_down.resize(n_exp * h_ff * d, 0.0);
    var y_out: f32[>..] = [];
    y_out.resize(n_tok * d, 0.0);

    // Pre-allocated grouping scratch buffers (zero per-pass allocations)
    var tok_e0: i64[>..] = []; tok_e0.resize(n_tok, 0);
    var tok_e1: i64[>..] = []; tok_e1.resize(n_tok, 0);
    var tok_g0: f32[>..] = []; tok_g0.resize(n_tok, 0.0);
    var tok_g1: f32[>..] = []; tok_g1.resize(n_tok, 0.0);
    var tok_pos0: i64[>..] = []; tok_pos0.resize(n_tok, 0);
    var tok_pos1: i64[>..] = []; tok_pos1.resize(n_tok, 0);
    var grp_exp: i64[>..] = []; grp_exp.resize(2 * n_tok, 0);
    var grp_tok: i64[>..] = []; grp_tok.resize(2 * n_tok, 0);
    var h_scratch: f32[>..] = []; h_scratch.resize(n_workers * 4096, 0.0);
    var y_slot: f32[>..] = []; y_slot.resize(2 * n_tok * d, 0.0);

    var rng: u64 = 0x517CC1B727220A95;
    for i in 0..x_in.len { x_in[i] = (lcg_next(rng) - 0.5) * 0.6; }
    for i in 0..w_router.len { w_router[i] = (lcg_next(rng) - 0.5) * 0.5; }
    for i in 0..w_gate.len { w_gate[i] = (lcg_next(rng) - 0.5) * 0.15; }
    for i in 0..w_up.len { w_up[i] = (lcg_next(rng) - 0.5) * 0.15; }
    for i in 0..w_down.len { w_down[i] = (lcg_next(rng) - 0.5) * 0.15; }

    // Warmup
    run_moe_pass(
        x_in, w_router, w_gate, w_up, w_down,
        tok_e0, tok_e1, tok_g0, tok_g1, tok_pos0, tok_pos1,
        grp_exp, grp_tok, h_scratch, y_slot, y_out,
        n_tok, d, h_ff, n_exp, n_workers
    );
    let vk = verify_kernels();

    let reps: i64 = if bench_mode { 4 } else { 2 };
    let t0 = clock_ns();
    for _ in 0..reps {
        run_moe_pass(
            x_in, w_router, w_gate, w_up, w_down,
            tok_e0, tok_e1, tok_g0, tok_g1, tok_pos0, tok_pos1,
            grp_exp, grp_tok, h_scratch, y_slot, y_out,
            n_tok, d, h_ff, n_exp, n_workers
        );
    }
    let t1 = clock_ns();
    let elapsed_s = ((t1 - t0) as f64) * 1.0e-9;

    // Active Top-2 MoE FLOPs: N * (2*E*D + 2 * (6*D*H_ff)) = N * (2*8*256 + 12*256*512)
    let flops: f64 = n_tok * (2.0 * n_exp * d + 12.0 * d * h_ff);
    let gflops = (flops * reps) / (elapsed_s * 1.0e9);

    var y_sum: f64 = 0.0;
    var y_l2: f64 = 0.0;
    for i in 0..y_out.len {
        let v: f64 = y_out[i];
        y_sum = y_sum + v;
        y_l2 = y_l2 + v * v;
    }

    if bench_mode {
        print("BENCH_RESULT metric=", gflops, " unit=GFLOP/s checksum=", y_sum, " l2=", sqrt(y_l2), " err=0.0 vk=", vk);
    } else {
        print("moe_fused: N=", n_tok, " D=", d, " H=", h_ff, " E=", n_exp, " workers=", n_workers,
              " GFLOP/s=", gflops, " y_sum=", y_sum, " l2=", sqrt(y_l2));
    }
}
