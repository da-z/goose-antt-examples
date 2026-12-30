// Pure-Goose GPU kernels for AnTT-Verified Fused Top-2 Mixture-of-Experts (MoE) + SwiGLU FFN.
// Transpiled to Vulkan 1.4 SPIR-V by `goose-antt compile-gpu` (zero hand-written GLSL).
//
// Pipeline (5 shaders, 100% on-device, zero host sync):
//   1. moe_route_gpu:          Top-2 routing + AnTT-verified moe_exp_pade / moe_gate_weight.
//   2. moe_bucket_gpu:         On-device 8-expert counting sort + prefix scan in SMEM.
//   3. moe_gate_up_swiglu_gpu: 32x64 SMEM-tiled Gate+Up GEMM + fused AnTT-verified moe_act_clamp / moe_swiglu.
//   4. moe_down_gpu:           32x64 SMEM-tiled Down GEMM.
//   5. moe_combine_gpu:        Weighted Top-2 output combine via AnTT-verified moe_combine2.

import gpu_lang;
import moe_core from "../examples/moe_fused";

inline fn clamp64(x: f32) -> f32 {
    if x < -64.0 { -64.0 } else if x > 64.0 { 64.0 } else { x }
}

// Shader 1: Top-2 Router (dispatch: N=1024, 1, 1; wg_x=64).
fn moe_route_gpu(
    x_in: const f32[:],       // [1024 * 256]
    w_router: const f32[:],   // [8 * 256]
    tok_e0: distinct i32[:],  // [1024]
    tok_e1: distinct i32[:],  // [1024]
    tok_g0: distinct f32[:],  // [1024]
    tok_g1: distinct f32[:],  // [1024]
) {
    gpu_workgroup(64, 1, 1);
    let tok: i32 = gpu_wg_x() as i32;
    let lx: i32 = gpu_lx() as i32;
    var sRed: f32[512] = [0.0; 512]; // 8 experts x 64 threads

    let x_base = tok * 256 + lx * 4;
    let x0 = x_in[x_base + 0];
    let x1 = x_in[x_base + 1];
    let x2 = x_in[x_base + 2];
    let x3 = x_in[x_base + 3];

    for e in 0..8 {
        let ei: i32 = e as i32;
        let r_base = ei * 256 + lx * 4;
        let p = x0 * w_router[r_base + 0] + x1 * w_router[r_base + 1]
              + x2 * w_router[r_base + 2] + x3 * w_router[r_base + 3];
        sRed[ei * 64 + lx] = p;
    }
    gpu_barrier();

    // Parallel reduction across 64 threads for all 8 experts
    var stride: i32 = 32;
    while stride > 0 {
        if lx < stride {
            for e in 0..8 {
                let ei: i32 = e as i32;
                let idx = ei * 64 + lx;
                sRed[idx] = sRed[idx] + sRed[idx + stride];
            }
        }
        gpu_barrier();
        stride = stride >> 1;
    }

    if lx == 0 {
        var e0: i32 = 0;
        var e1: i32 = 1;
        var m0: f32 = -1.0e9;
        var m1: f32 = -1.0e9;
        for e in 0..8 {
            let ei: i32 = e as i32;
            let logit = sRed[ei * 64];
            if logit > m0 {
                m1 = m0; e1 = e0;
                m0 = logit; e0 = ei;
            } else if logit > m1 {
                m1 = logit; e1 = ei;
            }
        }
        let dm = m1 - m0;
        var dmc = dm;
        if dmc < -16.0 { dmc = -16.0; }
        if dmc > 0.0 { dmc = 0.0; }
        let exp0 = moe_exp_pade(0.0);
        let exp1 = moe_exp_pade(dmc);
        tok_e0[tok] = e0;
        tok_e1[tok] = e1;
        tok_g0[tok] = moe_gate_weight(exp0, exp1);
        tok_g1[tok] = moe_gate_weight(exp1, exp0);
    }
}

// Shader 2: Parallel 8-warp (256-thread) on-device 8-expert counting sort + prefix scan (dispatch: 1, 1, 1; wg_x=256).
// Each warp (32 lanes) owns one expert e=0..7 and processes 32 tokens/lane -> 32x faster, zero atomics, deterministic!
fn moe_bucket_gpu(
    tok_e0: const i32[:],     // [1024]
    tok_e1: const i32[:],     // [1024]
    exp_meta: distinct i32[:],// [16]: [0..7]=off, [8..15]=cnt
    grp_tok: distinct i32[:], // [2048]
    tok_pos0: distinct i32[:],// [1024]
    tok_pos1: distinct i32[:],// [1024]
) {
    gpu_workgroup(256, 1, 1);
    let lx: i32 = gpu_lx() as i32;
    var sE0: i32[1024] = [0; 1024];
    var sE1: i32[1024] = [0; 1024];
    var sWCnt: i32[256] = [0; 256]; // 8 experts x 32 lanes
    var sWOff: i32[256] = [0; 256]; // per-lane exclusive prefix within expert
    var sCnt: i32[8] = [0; 8];
    var sOff: i32[8] = [0; 8];

    // Load 1024 tokens into SMEM (4 per thread)
    for k in 0..4 {
        let t: i32 = lx + (k as i32) * 256;
        sE0[t] = tok_e0[t];
        sE1[t] = tok_e1[t];
    }
    gpu_barrier();

    // All 256 threads count: warp e = lx >> 5 owns expert e, lane = lx & 31 scans 32 tokens
    let e_id: i32 = lx >> 5;
    let lane: i32 = lx & 31;
    let t0: i32 = lane * 32;
    var c: i32 = 0;
    for k in 0..32 {
        let t: i32 = t0 + (k as i32);
        if sE0[t] == e_id { c = c + 1; }
        if sE1[t] == e_id { c = c + 1; }
    }
    sWCnt[lx] = c;
    gpu_barrier();

    // Threads 0..7 compute exclusive prefix sum over 32 lanes for expert lx
    if lx < 8 {
        var run: i32 = 0;
        let base: i32 = lx * 32;
        for l in 0..32 {
            let li: i32 = l as i32;
            sWOff[base + li] = run;
            run = run + sWCnt[base + li];
        }
        sCnt[lx] = run;
    }
    gpu_barrier();

    // Thread 0 computes exclusive prefix sum across 8 experts
    if lx == 0 {
        var run: i32 = 0;
        for e in 0..8 {
            sOff[e] = run;
            exp_meta[e] = run;
            exp_meta[8 + e] = sCnt[e];
            run = run + sCnt[e];
        }
    }
    gpu_barrier();

    // All 256 threads scatter in parallel (disjoint slices per (expert, lane), zero atomics!)
    var pos: i32 = sOff[e_id] + sWOff[lx];
    for k in 0..32 {
        let t: i32 = t0 + (k as i32);
        if sE0[t] == e_id {
            grp_tok[pos] = t;
            tok_pos0[t] = pos;
            pos = pos + 1;
        }
        if sE1[t] == e_id {
            grp_tok[pos] = t;
            tok_pos1[t] = pos;
            pos = pos + 1;
        }
    }
}

// Shader 3: 32x64 SMEM-tiled Gate+Up GEMM + Fused AnTT-verified SwiGLU.
// Dispatch: (n_h_tiles=8, n_m_tiles=16, E=8); wg_x=256 (16x16 threads, each computes 2x4 sub-tile -> 16 accum regs).
fn moe_gate_up_swiglu_gpu(
    x_in: const f32[:],       // [1024 * 256]
    w_gate: const f32[:],     // [8 * 256 * 512]
    w_up: const f32[:],       // [8 * 256 * 512]
    exp_meta: const i32[:],   // [16]
    grp_tok: const i32[:],    // [2048]
    h_mid: distinct f32[:],   // [2048 * 512]
) {
    gpu_workgroup(256, 1, 1);
    let h_tile: i32 = gpu_wg_x() as i32; // 0..7  -> cols [h_tile*64 .. +64)
    let m_tile: i32 = gpu_wg_y() as i32; // 0..15 -> rows [m_tile*32 .. +32)
    let exp_id: i32 = gpu_wg_z() as i32; // 0..7
    let lx: i32 = gpu_lx() as i32;       // 0..255

    let e_off = exp_meta[exp_id];
    let e_cnt = exp_meta[8 + exp_id];
    let m_base = m_tile * 32;
    if m_base >= e_cnt {
        return;
    }

    var sX: f32[544] = [0.0; 544];     // 32 rows x 17 stride (bank-conflict-free)
    var sWg: f32[1024] = [0.0; 1024];  // 16 x 64
    var sWu: f32[1024] = [0.0; 1024];  // 16 x 64
    var sTok: i32[32] = [0; 32];

    if lx < 32 {
        let mr = m_base + lx;
        if mr < e_cnt {
            sTok[lx] = grp_tok[e_off + mr];
        } else {
            sTok[lx] = -1;
        }
    }
    gpu_barrier();

    let ty = lx >> 4; // 0..15 (2 rows per thread: ty*2 + 0..1)
    let tx = lx & 15; // 0..15 (4 cols per thread: tx*4 + 0..3)
    let h_base = h_tile * 64;
    let w_exp = exp_id * 131072; // 256 * 512

    // 2x4 Gate and 2x4 Up accumulators (16 live FP32 registers -> zero spills, max occupancy!)
    var g00: f32 = 0.0; var g01: f32 = 0.0; var g02: f32 = 0.0; var g03: f32 = 0.0;
    var g10: f32 = 0.0; var g11: f32 = 0.0; var g12: f32 = 0.0; var g13: f32 = 0.0;
    var up00: f32 = 0.0; var up01: f32 = 0.0; var up02: f32 = 0.0; var up03: f32 = 0.0;
    var up10: f32 = 0.0; var up11: f32 = 0.0; var up12: f32 = 0.0; var up13: f32 = 0.0;

    // K-loop over D=256 in blocks of 16
    var kb = 0;
    while kb < 256 {
        // Load sX[32 x 16]: 256 threads load 2 elements each
        let xr = lx >> 3;        // 0..31
        let xc = (lx & 7) * 2;   // 0, 2, ..., 14
        let tk = sTok[xr];
        if tk >= 0 {
            let xb = tk * 256 + kb + xc;
            sX[xr * 17 + xc + 0] = x_in[xb + 0];
            sX[xr * 17 + xc + 1] = x_in[xb + 1];
        } else {
            sX[xr * 17 + xc + 0] = 0.0;
            sX[xr * 17 + xc + 1] = 0.0;
        }

        // Load sWg[16 x 64] and sWu[16 x 64]: 256 threads load 4 elements each
        for step in 0..4 {
            let idx: i32 = lx + (step as i32) * 256;
            let kr = idx >> 6;  // 0..15
            let hc = idx & 63;  // 0..63
            let w_idx = w_exp + (kb + kr) * 512 + h_base + hc;
            sWg[idx] = w_gate[w_idx];
            sWu[idx] = w_up[w_idx];
        }
        gpu_barrier();

        let r0 = (ty * 2 + 0) * 17;
        let r1 = (ty * 2 + 1) * 17;
        let c0 = tx * 4;

        for k in 0..16 {
            let ki: i32 = k as i32;
            let a0 = sX[r0 + ki];
            let a1 = sX[r1 + ki];
            let wb = ki * 64 + c0;

            let wg0 = sWg[wb + 0]; let wg1 = sWg[wb + 1]; let wg2 = sWg[wb + 2]; let wg3 = sWg[wb + 3];
            g00 = g00 + a0 * wg0; g01 = g01 + a0 * wg1; g02 = g02 + a0 * wg2; g03 = g03 + a0 * wg3;
            g10 = g10 + a1 * wg0; g11 = g11 + a1 * wg1; g12 = g12 + a1 * wg2; g13 = g13 + a1 * wg3;

            let wu0 = sWu[wb + 0]; let wu1 = sWu[wb + 1]; let wu2 = sWu[wb + 2]; let wu3 = sWu[wb + 3];
            up00 = up00 + a0 * wu0; up01 = up01 + a0 * wu1; up02 = up02 + a0 * wu2; up03 = up03 + a0 * wu3;
            up10 = up10 + a1 * wu0; up11 = up11 + a1 * wu1; up12 = up12 + a1 * wu2; up13 = up13 + a1 * wu3;
        }
        gpu_barrier();
        kb = kb + 16;
    }

    // Apply AnTT-verified moe_act_clamp + moe_swiglu and write 2x4 sub-tile to h_mid
    let col0 = h_base + tx * 4;
    let mr0 = m_base + ty * 2 + 0;
    if mr0 < e_cnt {
        let out_b = (e_off + mr0) * 512 + col0;
        h_mid[out_b + 0] = moe_swiglu(moe_act_clamp(clamp64(g00)), moe_act_clamp(clamp64(up00)));
        h_mid[out_b + 1] = moe_swiglu(moe_act_clamp(clamp64(g01)), moe_act_clamp(clamp64(up01)));
        h_mid[out_b + 2] = moe_swiglu(moe_act_clamp(clamp64(g02)), moe_act_clamp(clamp64(up02)));
        h_mid[out_b + 3] = moe_swiglu(moe_act_clamp(clamp64(g03)), moe_act_clamp(clamp64(up03)));
    }
    let mr1 = m_base + ty * 2 + 1;
    if mr1 < e_cnt {
        let out_b = (e_off + mr1) * 512 + col0;
        h_mid[out_b + 0] = moe_swiglu(moe_act_clamp(clamp64(g10)), moe_act_clamp(clamp64(up10)));
        h_mid[out_b + 1] = moe_swiglu(moe_act_clamp(clamp64(g11)), moe_act_clamp(clamp64(up11)));
        h_mid[out_b + 2] = moe_swiglu(moe_act_clamp(clamp64(g12)), moe_act_clamp(clamp64(up12)));
        h_mid[out_b + 3] = moe_swiglu(moe_act_clamp(clamp64(g13)), moe_act_clamp(clamp64(up13)));
    }
}

// Shader 4: 64x64 SMEM-tiled Down GEMM (H_mid @ W_down -> Y_slot).
// Dispatch: (n_d_tiles=4, n_m_tiles=8, E=8); wg_x=256 (16x16 threads, 4x4 sub-tile per thread -> 16 accum regs).
fn moe_down_gpu(
    h_mid: const f32[:],      // [2048 * 512]
    w_down: const f32[:],     // [8 * 512 * 256]
    exp_meta: const i32[:],   // [16]
    y_slot: distinct f32[:],  // [2048 * 256]
) {
    gpu_workgroup(256, 1, 1);
    let d_tile: i32 = gpu_wg_x() as i32; // 0..3 -> cols [d_tile*64 .. +64)
    let m_tile: i32 = gpu_wg_y() as i32; // 0..7 -> rows [m_tile*64 .. +64)
    let exp_id: i32 = gpu_wg_z() as i32; // 0..7
    let lx: i32 = gpu_lx() as i32;       // 0..255

    let e_off = exp_meta[exp_id];
    let e_cnt = exp_meta[8 + exp_id];
    let m_base = m_tile * 64;
    if m_base >= e_cnt {
        return;
    }

    var sH: f32[1088] = [0.0; 1088];   // 64 x 17
    var sWd: f32[1024] = [0.0; 1024];  // 16 x 64

    let ty = lx >> 4; // 0..15 (4 rows per thread)
    let tx = lx & 15; // 0..15 (4 cols per thread)
    let d_base = d_tile * 64;
    let w_exp = exp_id * 131072; // 512 * 256

    var y00: f32 = 0.0; var y01: f32 = 0.0; var y02: f32 = 0.0; var y03: f32 = 0.0;
    var y10: f32 = 0.0; var y11: f32 = 0.0; var y12: f32 = 0.0; var y13: f32 = 0.0;
    var y20: f32 = 0.0; var y21: f32 = 0.0; var y22: f32 = 0.0; var y23: f32 = 0.0;
    var y30: f32 = 0.0; var y31: f32 = 0.0; var y32: f32 = 0.0; var y33: f32 = 0.0;

    var hb = 0;
    while hb < 512 {
        // Load sH[64 x 16]: 256 threads load 4 elements each
        let hr = lx >> 2;        // 0..63
        let hc = (lx & 3) * 4;   // 0, 4, 8, 12
        let mr = m_base + hr;
        if mr < e_cnt {
            let h_idx = (e_off + mr) * 512 + hb + hc;
            sH[hr * 17 + hc + 0] = h_mid[h_idx + 0];
            sH[hr * 17 + hc + 1] = h_mid[h_idx + 1];
            sH[hr * 17 + hc + 2] = h_mid[h_idx + 2];
            sH[hr * 17 + hc + 3] = h_mid[h_idx + 3];
        } else {
            sH[hr * 17 + hc + 0] = 0.0;
            sH[hr * 17 + hc + 1] = 0.0;
            sH[hr * 17 + hc + 2] = 0.0;
            sH[hr * 17 + hc + 3] = 0.0;
        }

        // Load sWd[16 x 64]: 256 threads load 4 elements each
        for step in 0..4 {
            let idx: i32 = lx + (step as i32) * 256;
            let kr = idx >> 6; // 0..15
            let dc = idx & 63; // 0..63
            sWd[idx] = w_down[w_exp + (hb + kr) * 256 + d_base + dc];
        }
        gpu_barrier();

        let r0 = (ty * 4 + 0) * 17;
        let r1 = (ty * 4 + 1) * 17;
        let r2 = (ty * 4 + 2) * 17;
        let r3 = (ty * 4 + 3) * 17;
        let c0 = tx * 4;

        for k in 0..16 {
            let ki: i32 = k as i32;
            let a0 = sH[r0 + ki];
            let a1 = sH[r1 + ki];
            let a2 = sH[r2 + ki];
            let a3 = sH[r3 + ki];
            let wb = ki * 64 + c0;
            let w0 = sWd[wb + 0]; let w1 = sWd[wb + 1]; let w2 = sWd[wb + 2]; let w3 = sWd[wb + 3];
            y00 = y00 + a0 * w0; y01 = y01 + a0 * w1; y02 = y02 + a0 * w2; y03 = y03 + a0 * w3;
            y10 = y10 + a1 * w0; y11 = y11 + a1 * w1; y12 = y12 + a1 * w2; y13 = y13 + a1 * w3;
            y20 = y20 + a2 * w0; y21 = y21 + a2 * w1; y22 = y22 + a2 * w2; y23 = y23 + a2 * w3;
            y30 = y30 + a3 * w0; y31 = y31 + a3 * w1; y32 = y32 + a3 * w2; y33 = y33 + a3 * w3;
        }
        gpu_barrier();
        hb = hb + 16;
    }

    let col0 = d_base + tx * 4;
    let mr0 = m_base + ty * 4 + 0;
    if mr0 < e_cnt {
        let out_b = (e_off + mr0) * 256 + col0;
        y_slot[out_b + 0] = y00; y_slot[out_b + 1] = y01; y_slot[out_b + 2] = y02; y_slot[out_b + 3] = y03;
    }
    let mr1 = m_base + ty * 4 + 1;
    if mr1 < e_cnt {
        let out_b = (e_off + mr1) * 256 + col0;
        y_slot[out_b + 0] = y10; y_slot[out_b + 1] = y11; y_slot[out_b + 2] = y12; y_slot[out_b + 3] = y13;
    }
    let mr2 = m_base + ty * 4 + 2;
    if mr2 < e_cnt {
        let out_b = (e_off + mr2) * 256 + col0;
        y_slot[out_b + 0] = y20; y_slot[out_b + 1] = y21; y_slot[out_b + 2] = y22; y_slot[out_b + 3] = y23;
    }
    let mr3 = m_base + ty * 4 + 3;
    if mr3 < e_cnt {
        let out_b = (e_off + mr3) * 256 + col0;
        y_slot[out_b + 0] = y30; y_slot[out_b + 1] = y31; y_slot[out_b + 2] = y32; y_slot[out_b + 3] = y33;
    }
}

// Shader 5: Weighted Top-2 Combine via AnTT-verified moe_combine2 (dispatch: N=1024, 1, 1; wg_x=256).
fn moe_combine_gpu(
    y_slot: const f32[:],     // [2048 * 256]
    tok_pos0: const i32[:],   // [1024]
    tok_pos1: const i32[:],   // [1024]
    tok_g0: const f32[:],     // [1024]
    tok_g1: const f32[:],     // [1024]
    y_out: distinct f32[:],   // [1024 * 256]
) {
    gpu_workgroup(256, 1, 1);
    let tok: i32 = gpu_wg_x() as i32;
    let j: i32 = gpu_lx() as i32;

    let p0 = tok_pos0[tok] * 256 + j;
    let p1 = tok_pos1[tok] * 256 + j;
    var a0 = y_slot[p0];
    var a1 = y_slot[p1];
    if a0 < -68.0 { a0 = -68.0; }
    if a0 > 68.0 { a0 = 68.0; }
    if a1 < -68.0 { a1 = -68.0; }
    if a1 > 68.0 { a1 = 68.0; }
    y_out[tok * 256 + j] = moe_combine2(tok_g0[tok], a0, tok_g1[tok], a1);
}
