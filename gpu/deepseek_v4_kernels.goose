// Idiomatic Goose GPU kernels for End-to-End Mini-DeepSeek-V4.1-Flash-1214:
//   - Engram O(1) bigram hash memory with gated residual
//   - 4-stream Single-Pass mHC (Sinkhorn-projected doubly-stochastic 4x4 residual mixing)
//   - Causal Encoder-Decoder split: SWA (W=16) in Encoder + CSA2 Shared 4-bit Global Latent KV in Decoder
//   - Shared Expert + E=4 Top-2 Routed MoE SwiGLU with noaux_tc rational softplus routing
//   - DSpark multi-token speculative draft head
//
// Transpiled to Vulkan 1.4 SPIR-V by `goose-antt compile-gpu` (zero hand-written GLSL),
// importing AnTT-verified kernels from `examples/deepseek_v4_core`.

import gpu_lang;
import v4_core from "../examples/deepseek_v4_core";

// ---------------------------------------------------------------------------
// 1. Engram O(1) Bigram Hash Memory + Embedding Forward/Backward
// ---------------------------------------------------------------------------

// X[bt, c] = wte[tok[bt], c] + wpe[bt % 64, c] + sigmoid(g_eng[c]) * Engram[hash(prev_tok, tok), c]
// Dispatch: (BT, 1, 1); wg_x = 128.
fn v4_engram_emb_fwd(
    tok: const u32[:],      // [BT]
    wte: const f32[:],      // [V * 128]
    wpe: const f32[:],      // [64 * 128]
    engram: const f32[:],   // [512 * 128]
    g_eng: const f32[:],    // [128]
    X_out: distinct f32[:], // [BT * 128]
) {
    gpu_workgroup(128, 1, 1);
    let row: u32 = gpu_wg_x();
    let c: u32 = gpu_lx();
    let t: u32 = row & 63;
    let cur: u32 = tok[row];
    let prev: u32 = if t > 0 { tok[row - 1] } else { 0 };
    let h: u32 = (prev * 65 + cur) & 511;

    let base: f32 = wte[cur * 128 + c] + wpe[t * 128 + c];
    let mem: f32 = engram[h * 128 + c];
    let gv: f32 = 1.0 / (1.0 + exp(-g_eng[c]));
    X_out[row * 128 + c] = v4_engram_gate(base, mem, gv);
}

// Backward for Engram table [512, 128] and gate [128] (128 threads, 1 workgroup per channel c or 512 WGs for table).
// Dispatch: (512, 1, 1); wg_x = 128 -> computes dEngram[h, c] cleanly without atomics!
fn v4_engram_bwd_tbl(
    tok: const u32[:],
    dX: const f32[:],
    g_eng: const f32[:],
    cfg: const u32[:],         // [BT]
    dEngram: distinct f32[:],  // [512 * 128]
) {
    gpu_workgroup(128, 1, 1);
    let h_target: u32 = gpu_wg_x();
    let c: u32 = gpu_lx();
    let bt: u32 = cfg[0];
    let gv: f32 = 1.0 / (1.0 + exp(-g_eng[c]));
    var acc: f32 = 0.0;
    for row in 0..bt {
        let t: u32 = row & 63;
        let cur: u32 = tok[row];
        let prev: u32 = if t > 0 { tok[row - 1] } else { 0 };
        if ((prev * 65 + cur) & 511) == h_target {
            acc = acc + dX[row * 128 + c] * gv;
        }
    }
    dEngram[h_target * 128 + c] = acc;
}

// Backward for Engram gate g_eng[128]. Dispatch: (1, 1, 1); wg_x = 128.
fn v4_engram_bwd_gate(
    tok: const u32[:],
    dX: const f32[:],
    engram: const f32[:],
    g_eng: const f32[:],
    cfg: const u32[:],       // [BT]
    dG_eng: distinct f32[:], // [128]
) {
    gpu_workgroup(128, 1, 1);
    let c: u32 = gpu_lx();
    let bt: u32 = cfg[0];
    let gv: f32 = 1.0 / (1.0 + exp(-g_eng[c]));
    let dsig: f32 = gv * (1.0 - gv);
    var acc: f32 = 0.0;
    for row in 0..bt {
        let t: u32 = row & 63;
        let cur: u32 = tok[row];
        let prev: u32 = if t > 0 { tok[row - 1] } else { 0 };
        let h: u32 = (prev * 65 + cur) & 511;
        acc = acc + dX[row * 128 + c] * engram[h * 128 + c] * dsig;
    }
    dG_eng[c] = acc;
}

// ---------------------------------------------------------------------------
// 2. Single-Pass 4-Stream mHC (Sinkhorn Doubly-Stochastic 4x4 Residual Mixing)
// ---------------------------------------------------------------------------

// Initialize 4 streams S[4, BT, 128] from X[BT, 128]. Dispatch: (BT, 1, 1); wg_x = 128.
fn v4_mhc_init(
    X: const f32[:],
    S_out: distinct f32[:], // [4 * BT * 128]
    cfg: const u32[:],      // [BT]
) {
    gpu_workgroup(128, 1, 1);
    let row: u32 = gpu_wg_x();
    let c: u32 = gpu_lx();
    let stride: u32 = cfg[0] * 128;
    let v: f32 = X[row * 128 + c];
    S_out[0 * stride + row * 128 + c] = v;
    S_out[1 * stride + row * 128 + c] = v;
    S_out[2 * stride + row * 128 + c] = v;
    S_out[3 * stride + row * 128 + c] = v;
}

// Collapse 4 streams into single sublayer input X = v4_mhc_mix4(0.25..0.25, S0..S3).
// Dispatch: (BT, 1, 1); wg_x = 128.
fn v4_mhc_collapse(
    S: const f32[:],
    cfg: const u32[:],      // [BT]
    X_out: distinct f32[:], // [BT * 128]
) {
    gpu_workgroup(128, 1, 1);
    let row: u32 = gpu_wg_x();
    let c: u32 = gpu_lx();
    let stride: u32 = cfg[0] * 128;
    let off: u32 = row * 128 + c;
    X_out[off] = v4_mhc_mix4(
        0.25, 0.25, 0.25, 0.25,
        S[0 * stride + off], S[1 * stride + off], S[2 * stride + off], S[3 * stride + off]
    );
}

// Single-Pass mHC Mix Forward: projects H_raw[16] onto 4x4 doubly-stochastic Sinkhorn matrix H,
// then updates S_out[s] = sum_j H[s, j] * S_in[j] + 0.25 * Y.
// Dispatch: (BT, 1, 1); wg_x = 128.
fn v4_mhc_mix_fwd(
    S_in: const f32[:],     // [4 * BT * 128]
    Y_sub: const f32[:],    // [BT * 128]
    H_raw: const f32[:],    // [16]
    cfg: const u32[:],      // [BT]
    S_out: distinct f32[:], // [4 * BT * 128]
) {
    gpu_workgroup(128, 1, 1);
    var sH: f32[16] = [0.0; 16];
    let row: u32 = gpu_wg_x();
    let c: u32 = gpu_lx();
    let stride: u32 = cfg[0] * 128;

    // 4-step Sinkhorn-Knopp projection onto doubly-stochastic 4x4 Birkhoff polytope
    if c == 0 {
        for i in 0..16 {
            var v: f32 = H_raw[i];
            if v < -4.0 { v = -4.0; }
            if v > 4.0 { v = 4.0; }
            sH[i] = exp(v);
        }
        for _ in 0..4 {
            for r in 0..4 {
                let rb: u32 = (r as u32) * 4;
                let rs: f32 = sH[rb + 0] + sH[rb + 1] + sH[rb + 2] + sH[rb + 3];
                let inv: f32 = 1.0 / (rs + 1.0e-7);
                sH[rb + 0] = sH[rb + 0] * inv;
                sH[rb + 1] = sH[rb + 1] * inv;
                sH[rb + 2] = sH[rb + 2] * inv;
                sH[rb + 3] = sH[rb + 3] * inv;
            }
            for k in 0..4 {
                let ku: u32 = k as u32;
                let cs: f32 = sH[0 + ku] + sH[4 + ku] + sH[8 + ku] + sH[12 + ku];
                let inv: f32 = 1.0 / (cs + 1.0e-7);
                sH[0 + ku] = sH[0 + ku] * inv;
                sH[4 + ku] = sH[4 + ku] * inv;
                sH[8 + ku] = sH[8 + ku] * inv;
                sH[12 + ku] = sH[12 + ku] * inv;
            }
        }
    }
    gpu_barrier();

    let off: u32 = row * 128 + c;
    let s0: f32 = S_in[0 * stride + off];
    let s1: f32 = S_in[1 * stride + off];
    let s2: f32 = S_in[2 * stride + off];
    let s3: f32 = S_in[3 * stride + off];
    let yv: f32 = Y_sub[off] * 0.25;

    S_out[0 * stride + off] = sH[0] * s0 + sH[1] * s1 + sH[2] * s2 + sH[3] * s3 + yv;
    S_out[1 * stride + off] = sH[4] * s0 + sH[5] * s1 + sH[6] * s2 + sH[7] * s3 + yv;
    S_out[2 * stride + off] = sH[8] * s0 + sH[9] * s1 + sH[10] * s2 + sH[11] * s3 + yv;
    S_out[3 * stride + off] = sH[12] * s0 + sH[13] * s1 + sH[14] * s2 + sH[15] * s3 + yv;
}

// Single-Pass mHC Mix Backward: given dS_out[4, BT, 128], computes dS_in[4, BT, 128] = H^T dS_out
// and dY_sub[BT, 128] = 0.25 * sum_s dS_out[s].
// Dispatch: (BT, 1, 1); wg_x = 128.
fn v4_mhc_mix_bwd(
    dS_out: const f32[:],   // [4 * BT * 128]
    H_raw: const f32[:],    // [16]
    cfg: const u32[:],      // [BT]
    dS_in: distinct f32[:], // [4 * BT * 128]
    dY_sub: distinct f32[:],// [BT * 128]
) {
    gpu_workgroup(128, 1, 1);
    var sH: f32[16] = [0.0; 16];
    let row: u32 = gpu_wg_x();
    let c: u32 = gpu_lx();
    let stride: u32 = cfg[0] * 128;

    if c == 0 {
        for i in 0..16 {
            var v: f32 = H_raw[i];
            if v < -4.0 { v = -4.0; }
            if v > 4.0 { v = 4.0; }
            sH[i] = exp(v);
        }
        for _ in 0..4 {
            for r in 0..4 {
                let rb: u32 = (r as u32) * 4;
                let rs: f32 = sH[rb + 0] + sH[rb + 1] + sH[rb + 2] + sH[rb + 3];
                let inv: f32 = 1.0 / (rs + 1.0e-7);
                sH[rb + 0] = sH[rb + 0] * inv; sH[rb + 1] = sH[rb + 1] * inv;
                sH[rb + 2] = sH[rb + 2] * inv; sH[rb + 3] = sH[rb + 3] * inv;
            }
            for k in 0..4 {
                let ku: u32 = k as u32;
                let cs: f32 = sH[0 + ku] + sH[4 + ku] + sH[8 + ku] + sH[12 + ku];
                let inv: f32 = 1.0 / (cs + 1.0e-7);
                sH[0 + ku] = sH[0 + ku] * inv; sH[4 + ku] = sH[4 + ku] * inv;
                sH[8 + ku] = sH[8 + ku] * inv; sH[12 + ku] = sH[12 + ku] * inv;
            }
        }
    }
    gpu_barrier();

    let off: u32 = row * 128 + c;
    let d0: f32 = dS_out[0 * stride + off];
    let d1: f32 = dS_out[1 * stride + off];
    let d2: f32 = dS_out[2 * stride + off];
    let d3: f32 = dS_out[3 * stride + off];

    dS_in[0 * stride + off] = sH[0] * d0 + sH[4] * d1 + sH[8] * d2 + sH[12] * d3;
    dS_in[1 * stride + off] = sH[1] * d0 + sH[5] * d1 + sH[9] * d2 + sH[13] * d3;
    dS_in[2 * stride + off] = sH[2] * d0 + sH[6] * d1 + sH[10] * d2 + sH[14] * d3;
    dS_in[3 * stride + off] = sH[3] * d0 + sH[7] * d1 + sH[11] * d2 + sH[15] * d3;
    dY_sub[off] = (d0 + d1 + d2 + d3) * 0.25;
}

// Add 0.25 * dX_sub into all 4 streams of dS (backward of v4_mhc_collapse).
// Dispatch: (BT, 1, 1); wg_x = 128.
fn v4_mhc_add_dx(
    dX_sub: const f32[:],
    cfg: const u32[:],
    dS: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    let row: u32 = gpu_wg_x();
    let c: u32 = gpu_lx();
    let stride: u32 = cfg[0] * 128;
    let off: u32 = row * 128 + c;
    let dv: f32 = dX_sub[off] * 0.25;
    dS[0 * stride + off] = dS[0 * stride + off] + dv;
    dS[1 * stride + off] = dS[1 * stride + off] + dv;
    dS[2 * stride + off] = dS[2 * stride + off] + dv;
    dS[3 * stride + off] = dS[3 * stride + off] + dv;
}

// Sum all 4 streams of dS into dX0 (backward of v4_mhc_init).
// Dispatch: (BT, 1, 1); wg_x = 128.
fn v4_mhc_sum4(
    dS: const f32[:],
    cfg: const u32[:],
    dX_out: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    let row: u32 = gpu_wg_x();
    let c: u32 = gpu_lx();
    let stride: u32 = cfg[0] * 128;
    let off: u32 = row * 128 + c;
    dX_out[off] = dS[0 * stride + off] + dS[1 * stride + off]
                + dS[2 * stride + off] + dS[3 * stride + off];
}

// ---------------------------------------------------------------------------
// 3. Sliding Window Attention (SWA, W=16) Forward (Encoder Layer 0)
// ---------------------------------------------------------------------------

// SWA Forward using AnTT-verified v4_swa_allowed(q_pos, k_pos, 16).
// QKV: [BT, 384] interleaved; Out: [BT, 128]; P: [B, H, T, T].
// Dispatch: (B * H, T, 1); wg_x = 64 (each thread handles 1 key position k in 0..63!).
fn v4_swa_fwd(
    QKV: const f32[:],    // [BT * 384]
    Out: distinct f32[:], // [BT * 128]
    P: distinct f32[:],   // [B * H * 64 * 64]
) {
    gpu_workgroup(64, 1, 1);
    var sQ: f32[32] = [0.0; 32];
    var sSc: f32[64] = [0.0; 64];
    var sRed: f32[64] = [0.0; 64];

    let bh: u32 = gpu_wg_x();
    let q_pos: u32 = gpu_wg_y();
    let k_pos: u32 = gpu_lx();
    let b: u32 = bh >> 2;
    let h: u32 = bh & 3;
    let h_off: u32 = h * 32;
    let bt_q: u32 = b * 64 + q_pos;
    let bt_k: u32 = b * 64 + k_pos;

    if k_pos < 32 {
        sQ[k_pos] = QKV[bt_q * 384 + h_off + k_pos];
    }
    gpu_barrier();

    var sc: f32 = -1.0e9;
    if v4_swa_allowed(q_pos as i32, k_pos as i32, 16) {
        var dot: f32 = 0.0;
        let kb: u32 = bt_k * 384 + 128 + h_off;
        for d in 0..32 {
            dot = dot + sQ[d] * QKV[kb + (d as u32)];
        }
        sc = dot * 0.176776695;
    }
    sSc[k_pos] = sc;
    sRed[k_pos] = sc;
    gpu_barrier();

    var st: u32 = 32;
    while st > 0 {
        if k_pos < st {
            let a: f32 = sRed[k_pos];
            let b_v: f32 = sRed[k_pos + st];
            sRed[k_pos] = if b_v > a { b_v } else { a };
        }
        gpu_barrier();
        st = st >> 1;
    }
    let mx: f32 = sRed[0];
    gpu_barrier();
    let ex: f32 = if v4_swa_allowed(q_pos as i32, k_pos as i32, 16) { exp(sSc[k_pos] - mx) } else { 0.0 };
    sSc[k_pos] = ex;
    sRed[k_pos] = ex;
    gpu_barrier();

    st = 32;
    while st > 0 {
        if k_pos < st {
            sRed[k_pos] = sRed[k_pos] + sRed[k_pos + st];
        }
        gpu_barrier();
        st = st >> 1;
    }
    let prob: f32 = sSc[k_pos] / sRed[0];
    sSc[k_pos] = prob;
    P[(bh * 64 + q_pos) * 64 + k_pos] = prob;
    gpu_barrier();

    // First 32 threads compute output d = 0..31
    if k_pos < 32 {
        let d: u32 = k_pos;
        var acc: f32 = 0.0;
        let k_lo: u32 = if q_pos >= 15 { q_pos - 15 } else { 0 };
        var kp: u32 = k_lo;
        while kp <= q_pos {
            acc = acc + sSc[kp] * QKV[(b * 64 + kp) * 384 + 256 + h_off + d];
            kp = kp + 1;
        }
        Out[bt_q * 128 + h_off + d] = acc;
    }
}

// ---------------------------------------------------------------------------
// 4. DeepSeek-V4.1-Flash MoE: noaux_tc rational softplus Router + Shared Expert Combine
// ---------------------------------------------------------------------------

// Router Forward using AnTT-verified v4_softplus_rat (noaux_tc positive scoring, Top-2 normalized).
// Dispatch: (BT, 1, 1); wg_x = 128.
fn v4_moe_router_fwd(
    H2: const f32[:],       // [BT * 128]
    Wr: const f32[:],       // [128 * 4]
    Gates: distinct f32[:], // [BT * 4]
) {
    gpu_workgroup(128, 1, 1);
    var sRed: f32[512] = [0.0; 512];
    let row: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let xv: f32 = H2[row * 128 + lx];
    for e in 0..4 {
        let eu: u32 = e as u32;
        sRed[eu * 128 + lx] = xv * Wr[lx * 4 + eu];
    }
    gpu_barrier();

    var st: u32 = 64;
    while st > 0 {
        if lx < st {
            for e in 0..4 {
                let idx: u32 = (e as u32) * 128 + lx;
                sRed[idx] = sRed[idx] + sRed[idx + st];
            }
        }
        gpu_barrier();
        st = st >> 1;
    }

    if lx == 0 {
        var v0: f32 = sRed[0 * 128]; if v0 < -16.0 { v0 = -16.0; } if v0 > 16.0 { v0 = 16.0; }
        var v1: f32 = sRed[1 * 128]; if v1 < -16.0 { v1 = -16.0; } if v1 > 16.0 { v1 = 16.0; }
        var v2: f32 = sRed[2 * 128]; if v2 < -16.0 { v2 = -16.0; } if v2 > 16.0 { v2 = 16.0; }
        var v3: f32 = sRed[3 * 128]; if v3 < -16.0 { v3 = -16.0; } if v3 > 16.0 { v3 = 16.0; }
        let sc0: f32 = v4_softplus_rat(v0);
        let sc1: f32 = v4_softplus_rat(v1);
        let sc2: f32 = v4_softplus_rat(v2);
        let sc3: f32 = v4_softplus_rat(v3);

        var e0: u32 = 0; var e1: u32 = 1;
        var m0: f32 = sc0; var m1: f32 = sc1;
        if m1 > m0 { m0 = sc1; e0 = 1; m1 = sc0; e1 = 0; }
        if sc2 > m0 { m1 = m0; e1 = e0; m0 = sc2; e0 = 2; }
        else if sc2 > m1 { m1 = sc2; e1 = 2; }
        if sc3 > m0 { m1 = m0; e1 = e0; m0 = sc3; e0 = 3; }
        else if sc3 > m1 { m1 = sc3; e1 = 3; }

        let inv: f32 = 1.0 / (m0 + m1);
        let gb: u32 = row * 4;
        Gates[gb + 0] = 0.0; Gates[gb + 1] = 0.0; Gates[gb + 2] = 0.0; Gates[gb + 3] = 0.0;
        Gates[gb + e0] = m0 * inv;
        Gates[gb + e1] = m1 * inv;
    }
}

// Shared Expert + Top-2 Routed Combine Forward: Y_out = Y_shared + sum_e Gates[t, e] * Y_e[t].
// Dispatch: (BT, 1, 1); wg_x = 128.
fn v4_moe_shared_fwd(
    Y_sh: const f32[:],
    Gates: const f32[:],
    Y0: const f32[:],
    Y1: const f32[:],
    Y2: const f32[:],
    Y3: const f32[:],
    Y_out: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    let row: u32 = gpu_wg_x();
    let c: u32 = gpu_lx();
    let gb: u32 = row * 4;
    let idx: u32 = row * 128 + c;
    let routed: f32 = Gates[gb + 0] * Y0[idx] + Gates[gb + 1] * Y1[idx]
                    + Gates[gb + 2] * Y2[idx] + Gates[gb + 3] * Y3[idx];
    Y_out[idx] = Y_sh[idx] + routed;
}

// ---------------------------------------------------------------------------
// 5. DSpark Multi-Token Speculative Draft Loss (predicts tok[t+2] from hidden[t])
// ---------------------------------------------------------------------------

// Cross-entropy for DSpark draft head (scaled by 0.3, ignores last 2 positions of each 64-tok seq).
// Dispatch: (BT, 1, 1); wg_x = 128.
fn v4_draft_ce(
    Logits: const f32[:],     // [BT * 128]
    Tok: const u32[:],        // [BT] (input tokens: target for t is Tok[row + 2] when t < 62!)
    dLogits: distinct f32[:], // [BT * 128]
) {
    gpu_workgroup(128, 1, 1);
    var sLog: f32[128] = [0.0; 128];
    var sRed: f32[128] = [0.0; 128];
    let row: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let t: u32 = row & 63;

    if t >= 62 {
        dLogits[row * 128 + lx] = 0.0;
        return;
    }
    let tgt: u32 = Tok[row + 2];
    let lv: f32 = if lx < 65 { Logits[row * 128 + lx] } else { -1.0e9 };
    sLog[lx] = lv;
    sRed[lx] = lv;
    gpu_barrier();

    var st: u32 = 64;
    while st > 0 {
        if lx < st {
            let a: f32 = sRed[lx];
            let b: f32 = sRed[lx + st];
            sRed[lx] = if b > a { b } else { a };
        }
        gpu_barrier();
        st = st >> 1;
    }
    let mx: f32 = sRed[0];
    gpu_barrier();
    let ex: f32 = if lx < 65 { exp(sLog[lx] - mx) } else { 0.0 };
    sLog[lx] = ex;
    sRed[lx] = ex;
    gpu_barrier();

    st = 64;
    while st > 0 {
        if lx < st { sRed[lx] = sRed[lx] + sRed[lx + st]; }
        gpu_barrier();
        st = st >> 1;
    }
    if lx < 65 {
        let p: f32 = sLog[lx] / sRed[0];
        let ind: f32 = if lx == tgt { 1.0 } else { 0.0 };
        dLogits[row * 128 + lx] = (p - ind) * (0.3 / 4096.0);
    } else {
        dLogits[row * 128 + lx] = 0.0;
    }
}

// ---------------------------------------------------------------------------
// 6. Single-Token B=1 Decode Shaders (Engram + mHC + SWA + 4-Bit Global CSA2 + Shared/Routed MoE)
// ---------------------------------------------------------------------------

// Single-token Engram + Embedding -> initializes 4 mHC streams S[4, 128].
// cfg = [cur_tok, prev_tok, pos_emb]. Dispatch: (1, 1, 1); wg_x = 128.
// Batched (B_spec = 1 or 2 via gpu_wg_y()) Engram + Token + Pos Embedding for decode/speculative verification.
// Output layout matches v4_mhc_collapse / v4_mhc_mix_fwd: [4, B_spec, 128].
// cfg = [cur0, prev0, pos0, cur1, prev1, pos1, n_tok]. Dispatch: (1, B_spec, 1); wg_x = 128.
fn v4_dec_engram_emb(
    wte: const f32[:],
    wpe: const f32[:],
    engram: const f32[:],
    g_eng: const f32[:],
    cfg: const u32[:],
    S_out: distinct f32[:], // [4 * B_spec * 128]
) {
    gpu_workgroup(128, 1, 1);
    let c: u32 = gpu_lx();
    let b: u32 = gpu_wg_y();
    let cur: u32 = cfg[b * 3 + 0];
    let prev: u32 = cfg[b * 3 + 1];
    let pos: u32 = cfg[b * 3 + 2];
    let stride: u32 = cfg[6] * 128;
    let h: u32 = (prev * 65 + cur) & 511;
    let base: f32 = wte[cur * 128 + c] + wpe[pos * 128 + c];
    let gv: f32 = 1.0 / (1.0 + exp(-g_eng[c]));
    let v: f32 = v4_engram_gate(base, engram[h * 128 + c], gv);
    let off: u32 = b * 128 + c;
    S_out[0 * stride + off] = v;
    S_out[1 * stride + off] = v;
    S_out[2 * stride + off] = v;
    S_out[3 * stride + off] = v;
}

// Batched (B_spec = 1 or 2) SWA (W=16) with 256-slot sliding-window KV cache K_cache[256, 128], V_cache[256, 128].
// Processes tokens 0..n_tok sequentially inside 1 WG so token 1 sees token 0's KV with zero race
// and rejected speculative writes at pos+1 never clobber active history slots!
// cfg = [n_tok, win0, base0, slot0, win1, base1, slot1]. Dispatch: (1, 1, 1); wg_x = 128.
fn v4_dec_swa_attn(
    QKV: const f32[:],        // [B_spec * 384]
    cfg: const u32[:],        // [n_tok, win0, base0, slot0, win1, base1, slot1]
    K_cache: distinct f32[:], // [256 * 128]
    V_cache: distinct f32[:], // [256 * 128]
    Out: distinct f32[:],     // [B_spec * 128]
) {
    gpu_workgroup(128, 1, 1);
    var sQ: f32[128] = [0.0; 128];
    var sSc: f32[64] = [0.0; 64]; // 4 heads x 16 window

    let lx: u32 = gpu_lx();
    let n_tok: u32 = cfg[0];

    for bi in 0..n_tok {
        let win_len: u32 = cfg[1 + bi * 3];
        let base_w: u32 = cfg[2 + bi * 3];
        let slot: u32 = cfg[3 + bi * 3];
        let qkv_off: u32 = bi * 384;

        sQ[lx] = QKV[qkv_off + lx];
        K_cache[slot * 128 + lx] = QKV[qkv_off + 128 + lx];
        V_cache[slot * 128 + lx] = QKV[qkv_off + 256 + lx];
        gpu_mem_barrier();

        if lx < 64 {
            let h: u32 = lx >> 4;
            let w: u32 = lx & 15;
            if w < win_len {
                let kw: u32 = base_w + w;
                let h_off: u32 = h * 32;
                var dot: f32 = 0.0;
                for d in 0..32 {
                    dot = dot + sQ[h_off + (d as u32)] * K_cache[kw * 128 + h_off + (d as u32)];
                }
                sSc[lx] = dot * 0.176776695;
            } else {
                sSc[lx] = -1.0e9;
            }
        }
        gpu_barrier();

        if lx < 4 {
            let hb: u32 = lx * 16;
            var mx: f32 = sSc[hb];
            for w in 1..win_len {
                let v: f32 = sSc[hb + w];
                if v > mx { mx = v; }
            }
            var sum: f32 = 0.0;
            for w in 0..win_len {
                let e: f32 = exp(sSc[hb + w] - mx);
                sSc[hb + w] = e;
                sum = sum + e;
            }
            let inv: f32 = 1.0 / sum;
            for w in 0..win_len { sSc[hb + w] = sSc[hb + w] * inv; }
        }
        gpu_barrier();

        let h_out: u32 = lx >> 5;
        let hb_out: u32 = h_out * 16;
        var acc: f32 = 0.0;
        for w in 0..win_len {
            let kw: u32 = base_w + w;
            acc = acc + sSc[hb_out + w] * V_cache[kw * 128 + lx];
        }
        Out[bi * 128 + lx] = acc;
        gpu_barrier();
    }
}

// Batched (B_spec = 1 or 2) 4-bit Global Latent KV write into 256-slot cache.
// cfg = [slot0, slot1]. Dispatch: (1, B_spec, 1); wg_x = 4.
fn v4_dec_kv4_write(
    C_new: const f32[:],       // [B_spec * 64]
    cfg: const u32[:],         // [slot0, slot1]
    KV_q4: distinct u32[:],    // [256 * 8]
    KV_sc: distinct f32[:],    // [256 * 4]
) {
    gpu_workgroup(4, 1, 1);
    let g: u32 = gpu_lx();
    let b: u32 = gpu_wg_y();
    let slot: u32 = cfg[b];
    let c0: u32 = b * 64 + g * 16;

    var amax: f32 = 0.0;
    for j in 0..16 {
        let v: f32 = C_new[c0 + (j as u32)];
        let av: f32 = if v < 0.0 { -v } else { v };
        if av > amax { amax = av; }
    }
    let sc: f32 = if amax > 1.0e-7 { amax / 7.0 } else { 1.0e-7 };
    let inv_sc: f32 = 1.0 / sc;
    KV_sc[slot * 4 + g] = sc;

    for widx in 0..2 {
        var pk: u32 = 0;
        for nib in 0..8 {
            let v: f32 = C_new[c0 + (widx as u32) * 8 + (nib as u32)];
            let qf: f32 = v * inv_sc;
            var qi: i32 = (if qf >= 0.0 { qf + 0.5 } else { qf - 0.5 }) as i32;
            if qi < -8 { qi = -8; }
            if qi > 7 { qi = 7; }
            let uq: u32 = (qi + 8) as u32;
            pk = pk | (uq << ((nib * 4) as u32));
        }
        KV_q4[slot * 8 + g * 2 + (widx as u32)] = pk;
    }
}

// Batched (B_spec = 1 or 2) CSA2 Absorbed Decoder Attention reading the 4-bit Shared Global Latent KV Cache!
// cfg = [cur_len0, base_t0, cur_len1, base_t1]. Dispatch: (1, B_spec, 1); wg_x = 128.
fn v4_dec_csa2_kv4_attn(
    Q: const f32[:],          // [B_spec * 128]
    KV_q4: const u32[:],      // [256 * 8]
    KV_sc: const f32[:],      // [256 * 4]
    W_uk: const f32[:],       // [64 * 128]
    W_uv: const f32[:],       // [64 * 128]
    cfg: const u32[:],        // [cur_len0, base_t0, cur_len1, base_t1]
    Out: distinct f32[:],     // [B_spec * 128]
) {
    gpu_workgroup(128, 1, 1);
    var sQ: f32[128] = [0.0; 128];
    var sQabs: f32[256] = [0.0; 256];
    var sScore: f32[256] = [0.0; 256];
    var sOc: f32[256] = [0.0; 256];

    let lx: u32 = gpu_lx();
    let b: u32 = gpu_wg_y();
    let cur_len: u32 = cfg[b * 2 + 0];
    let base_t: u32 = cfg[b * 2 + 1];
    sQ[lx] = Q[b * 128 + lx];
    gpu_barrier();

    // Absorb Q_h @ W_uk_h^T -> sQabs[4, 64]
    for p in 0..2 {
        let idx: u32 = lx + (p as u32) * 128;
        let h: u32 = idx >> 6;
        let d: u32 = idx & 63;
        let h_off: u32 = h * 32;
        var acc: f32 = 0.0;
        for j in 0..32 {
            acc = acc + sQ[h_off + (j as u32)] * W_uk[d * 128 + h_off + (j as u32)];
        }
        sQabs[idx] = acc * 0.176776695;
    }
    gpu_barrier();

    // Score against 4-bit Shared Global Latent KV Cache
    for p in 0..2 {
        let idx: u32 = lx + (p as u32) * 128;
        let h: u32 = idx >> 6;
        let t: u32 = idx & 63;
        if t < cur_len {
            let kt: u32 = base_t + t;
            let qa_off: u32 = h * 64;
            var sc_tot: f32 = 0.0;
            for g in 0..4 {
                let gu: u32 = g as u32;
                let scale: f32 = KV_sc[kt * 4 + gu];
                for widx in 0..2 {
                    let wu: u32 = widx as u32;
                    let pk: u32 = KV_q4[kt * 8 + gu * 2 + wu];
                    let d0: u32 = qa_off + gu * 16 + wu * 8;
                    for nib in 0..8 {
                        let q_c: f32 = (((pk >> ((nib * 4) as u32)) & 15) as i32) - 8;
                        sc_tot = sc_tot + sQabs[d0 + (nib as u32)] * v4_kv4_dequant(q_c, scale);
                    }
                }
            }
            sScore[idx] = sc_tot;
        } else {
            sScore[idx] = -1.0e9;
        }
    }
    gpu_barrier();

    if lx < 4 {
        let hb: u32 = lx * 64;
        var mx: f32 = sScore[hb];
        for t in 1..cur_len {
            let v: f32 = sScore[hb + t];
            if v > mx { mx = v; }
        }
        var sum: f32 = 0.0;
        for t in 0..cur_len {
            let e: f32 = exp(sScore[hb + t] - mx);
            sScore[hb + t] = e;
            sum = sum + e;
        }
        let inv: f32 = 1.0 / sum;
        for t in 0..cur_len { sScore[hb + t] = sScore[hb + t] * inv; }
    }
    gpu_barrier();

    // Weighted sum of 4-bit Shared Global Latent KV -> sOc[4, 64]
    for p in 0..2 {
        let idx: u32 = lx + (p as u32) * 128;
        let h: u32 = idx >> 6;
        let d: u32 = idx & 63;
        let hb: u32 = h * 64;
        let g: u32 = d >> 4;
        let widx: u32 = (d >> 3) & 1;
        let nib_sh: u32 = (d & 7) * 4;
        var acc: f32 = 0.0;
        for t in 0..cur_len {
            let kt: u32 = base_t + t;
            let pk: u32 = KV_q4[kt * 8 + g * 2 + widx];
            let q_c: f32 = (((pk >> nib_sh) & 15) as i32) - 8;
            let val_d: f32 = v4_kv4_dequant(q_c, KV_sc[kt * 4 + g]);
            acc = acc + sScore[hb + t] * val_d;
        }
        sOc[idx] = acc;
    }
    gpu_barrier();

    let h_out: u32 = lx >> 5;
    let oc_off: u32 = h_out * 64;
    var out_v: f32 = 0.0;
    for d in 0..64 {
        out_v = out_v + sOc[oc_off + (d as u32)] * W_uv[(d as u32) * 128 + lx];
    }
    Out[b * 128 + lx] = out_v;
}

// Batched (B_spec = 1 or 2 via gpu_wg_y()) Shared + Top-2 Routed MoE SwiGLU Forward (INT4 packed weights, 1 fused shader!).
// Always runs Shared Expert (slot 4) + Top-2 Routed Experts (indices 0..3) via v4_softplus_rat!
// Dispatch: (1, B_spec, 1); wg_x = 128.
fn v4_dec_moe_q4(
    H2: const f32[:],       // [B_spec * 128]
    Wr: const f32[:],       // [128 * 4]
    Wg_q4: const u32[:],    // [5 * 128 * 16] (0..3=routed, 4=shared)
    Wg_sc: const f32[:],    // [5 * 128 * 4]
    Wu_q4: const u32[:],    // [5 * 128 * 16]
    Wu_sc: const f32[:],    // [5 * 128 * 4]
    Wd_q4: const u32[:],    // [5 * 128 * 16]
    Wd_sc: const f32[:],    // [5 * 128 * 4]
    Y_out: distinct f32[:], // [B_spec * 128] (passed to v4_mhc_mix_fwd!)
) {
    gpu_workgroup(128, 1, 1);
    var sX: f32[128] = [0.0; 128];
    var sRed: f32[512] = [0.0; 512];
    var sH: f32[128] = [0.0; 128];
    var sRoute: u32[3] = [0; 3];
    var sGateW: f32[3] = [0.0; 3];

    let lx: u32 = gpu_lx();
    let b: u32 = gpu_wg_y();
    let xv: f32 = H2[b * 128 + lx];
    sX[lx] = xv;
    for e in 0..4 {
        let eu: u32 = e as u32;
        sRed[eu * 128 + lx] = xv * Wr[lx * 4 + eu];
    }
    gpu_barrier();

    var st: u32 = 64;
    while st > 0 {
        if lx < st {
            for e in 0..4 {
                let idx: u32 = (e as u32) * 128 + lx;
                sRed[idx] = sRed[idx] + sRed[idx + st];
            }
        }
        gpu_barrier();
        st = st >> 1;
    }

    if lx == 0 {
        var v0: f32 = sRed[0 * 128]; if v0 < -16.0 { v0 = -16.0; } if v0 > 16.0 { v0 = 16.0; }
        var v1: f32 = sRed[1 * 128]; if v1 < -16.0 { v1 = -16.0; } if v1 > 16.0 { v1 = 16.0; }
        var v2: f32 = sRed[2 * 128]; if v2 < -16.0 { v2 = -16.0; } if v2 > 16.0 { v2 = 16.0; }
        var v3: f32 = sRed[3 * 128]; if v3 < -16.0 { v3 = -16.0; } if v3 > 16.0 { v3 = 16.0; }
        let sc0: f32 = v4_softplus_rat(v0);
        let sc1: f32 = v4_softplus_rat(v1);
        let sc2: f32 = v4_softplus_rat(v2);
        let sc3: f32 = v4_softplus_rat(v3);

        var e0: u32 = 0; var e1: u32 = 1;
        var m0: f32 = sc0; var m1: f32 = sc1;
        if m1 > m0 { m0 = sc1; e0 = 1; m1 = sc0; e1 = 0; }
        if sc2 > m0 { m1 = m0; e1 = e0; m0 = sc2; e0 = 2; }
        else if sc2 > m1 { m1 = sc2; e1 = 2; }
        if sc3 > m0 { m1 = m0; e1 = e0; m0 = sc3; e0 = 3; }
        else if sc3 > m1 { m1 = sc3; e1 = 3; }

        let inv: f32 = 1.0 / (m0 + m1);
        sRoute[0] = 4; sRoute[1] = e0; sRoute[2] = e1;
        sGateW[0] = 1.0; sGateW[1] = m0 * inv; sGateW[2] = m1 * inv;
    }
    gpu_barrier();

    var y_tot: f32 = 0.0;
    for slot in 0..3 {
        let exp_id: u32 = sRoute[slot];
        let gw: f32 = sGateW[slot];
        let q_base: u32 = (exp_id * 128 + lx) * 16;
        let s_base: u32 = (exp_id * 128 + lx) * 4;

        var gv: f32 = 0.0;
        var uv: f32 = 0.0;
        for g in 0..4 {
            let gu: u32 = g as u32;
            let k0: u32 = gu * 32;
            let sc_g: f32 = Wg_sc[s_base + gu];
            let sc_u: f32 = Wu_sc[s_base + gu];
            var dg: f32 = 0.0;
            var du: f32 = 0.0;
            for widx in 0..4 {
                let wu: u32 = widx as u32;
                let kw: u32 = k0 + wu * 8;
                let x0: f32 = sX[kw + 0]; let x1: f32 = sX[kw + 1];
                let x2: f32 = sX[kw + 2]; let x3: f32 = sX[kw + 3];
                let x4: f32 = sX[kw + 4]; let x5: f32 = sX[kw + 5];
                let x6: f32 = sX[kw + 6]; let x7: f32 = sX[kw + 7];

                let pg: u32 = Wg_q4[q_base + gu * 4 + wu];
                dg = dg + (((pg & 15) as i32) - 8) * x0 + ((((pg >> 4) & 15) as i32) - 8) * x1
                        + ((((pg >> 8) & 15) as i32) - 8) * x2 + ((((pg >> 12) & 15) as i32) - 8) * x3
                        + ((((pg >> 16) & 15) as i32) - 8) * x4 + ((((pg >> 20) & 15) as i32) - 8) * x5
                        + ((((pg >> 24) & 15) as i32) - 8) * x6 + ((((pg >> 28) & 15) as i32) - 8) * x7;

                let pu: u32 = Wu_q4[q_base + gu * 4 + wu];
                du = du + (((pu & 15) as i32) - 8) * x0 + ((((pu >> 4) & 15) as i32) - 8) * x1
                        + ((((pu >> 8) & 15) as i32) - 8) * x2 + ((((pu >> 12) & 15) as i32) - 8) * x3
                        + ((((pu >> 16) & 15) as i32) - 8) * x4 + ((((pu >> 20) & 15) as i32) - 8) * x5
                        + ((((pu >> 24) & 15) as i32) - 8) * x6 + ((((pu >> 28) & 15) as i32) - 8) * x7;
            }
            gv = gv + dg * sc_g;
            uv = uv + du * sc_u;
        }
        let sig: f32 = 1.0 / (1.0 + exp(-gv));
        sH[lx] = (gv * sig) * uv;
        gpu_barrier();

        var yv: f32 = 0.0;
        for g in 0..4 {
            let gu: u32 = g as u32;
            let k0: u32 = gu * 32;
            let sc_d: f32 = Wd_sc[s_base + gu];
            var dd: f32 = 0.0;
            for widx in 0..4 {
                let wu: u32 = widx as u32;
                let kw: u32 = k0 + wu * 8;
                let pd: u32 = Wd_q4[q_base + gu * 4 + wu];
                dd = dd + (((pd & 15) as i32) - 8) * sH[kw + 0] + ((((pd >> 4) & 15) as i32) - 8) * sH[kw + 1]
                        + ((((pd >> 8) & 15) as i32) - 8) * sH[kw + 2] + ((((pd >> 12) & 15) as i32) - 8) * sH[kw + 3]
                        + ((((pd >> 16) & 15) as i32) - 8) * sH[kw + 4] + ((((pd >> 20) & 15) as i32) - 8) * sH[kw + 5]
                        + ((((pd >> 24) & 15) as i32) - 8) * sH[kw + 6] + ((((pd >> 28) & 15) as i32) - 8) * sH[kw + 7];
            }
            yv = yv + dd * sc_d;
        }
        y_tot = y_tot + gw * yv;
        gpu_barrier();
    }
    Y_out[b * 128 + lx] = y_tot;
}

// Batched (B_spec = 1 or 2 via gpu_wg_y()) RMSNorm for decode/speculative verification.
// Dispatch: (1, B_spec, 1); wg_x = 128.
fn v4_dec_rmsnorm(
    X: const f32[:],
    G: const f32[:],
    Y: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    var sRed: f32[128] = [0.0; 128];
    let lx: u32 = gpu_lx();
    let b: u32 = gpu_wg_y();
    let v: f32 = X[b * 128 + lx];
    sRed[lx] = v * v;
    gpu_barrier();
    var st: u32 = 64;
    while st > 0 {
        if lx < st { sRed[lx] = sRed[lx] + sRed[lx + st]; }
        gpu_barrier();
        st = st >> 1;
    }
    let rstd: f32 = 1.0 / sqrt(sRed[0] * (1.0 / 128.0) + 1.0e-5);
    Y[b * 128 + lx] = v * rstd * G[lx];
}

// Batched (B_spec = 1 or 2) FP32 GEMV for Encoder Q/K/V projections (K=128, N=128).
// Dispatch: (1, B_spec, 1); wg_x = 128.
fn v4_dec_gemv_fp32(
    X: const f32[:],
    W: const f32[:],
    cfg: const u32[:], // [K, N, add_res]
    Y: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    var sX: f32[128] = [0.0; 128];
    let lx: u32 = gpu_lx();
    let b: u32 = gpu_wg_y();
    let K: u32 = cfg[0];
    let N: u32 = cfg[1];
    if lx < K { sX[lx] = X[b * K + lx]; }
    gpu_barrier();
    if lx < N {
        var acc: f32 = 0.0;
        for k in 0..K {
            acc = acc + sX[k] * W[k * N + lx];
        }
        Y[b * N + lx] = acc;
    }
}

// Batched (B_spec = 1 or 2) Group-32 INT4 GEMV (K=128, N in {64, 128}).
// Dispatch: (1, B_spec, 1); wg_x = 128.
fn v4_dec_gemv_q4(
    X: const f32[:],
    W_q4: const u32[:],
    W_sc: const f32[:],
    cfg: const u32[:], // [K, N, add_res]
    Y: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    var sX: f32[128] = [0.0; 128];
    let lx: u32 = gpu_lx();
    let b: u32 = gpu_wg_y();
    let K: u32 = cfg[0];
    let N: u32 = cfg[1];
    if lx < K { sX[lx] = X[b * K + lx]; }
    gpu_barrier();
    if lx < N {
        let n_grps: u32 = K >> 5;
        let q_words: u32 = K >> 3;
        let q_row: u32 = lx * q_words;
        let s_row: u32 = lx * n_grps;
        var acc: f32 = 0.0;
        for g in 0..n_grps {
            let sc: f32 = W_sc[s_row + g];
            let k0: u32 = g * 32;
            var dot: f32 = 0.0;
            for widx in 0..4 {
                let wu: u32 = widx as u32;
                let pk: u32 = W_q4[q_row + g * 4 + wu];
                let kw: u32 = k0 + wu * 8;
                dot = dot + (((pk & 15) as i32) - 8) * sX[kw + 0]
                          + ((((pk >> 4) & 15) as i32) - 8) * sX[kw + 1]
                          + ((((pk >> 8) & 15) as i32) - 8) * sX[kw + 2]
                          + ((((pk >> 12) & 15) as i32) - 8) * sX[kw + 3]
                          + ((((pk >> 16) & 15) as i32) - 8) * sX[kw + 4]
                          + ((((pk >> 20) & 15) as i32) - 8) * sX[kw + 5]
                          + ((((pk >> 24) & 15) as i32) - 8) * sX[kw + 6]
                          + ((((pk >> 28) & 15) as i32) - 8) * sX[kw + 7];
            }
            acc = acc + dot * sc;
        }
        Y[b * N + lx] = acc;
    }
}

// Batched (B_spec = 1 or 2) Pack Q, K, V [B_spec, 128] -> QKV [B_spec, 384].
// Dispatch: (1, B_spec, 1); wg_x = 128.
fn v4_dec_pack_qkv(
    Q: const f32[:],
    K: const f32[:],
    V: const f32[:],
    QKV: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let b: u32 = gpu_wg_y();
    QKV[b * 384 + lx] = Q[b * 128 + lx];
    QKV[b * 384 + 128 + lx] = K[b * 128 + lx];
    QKV[b * 384 + 256 + lx] = V[b * 128 + lx];
}
