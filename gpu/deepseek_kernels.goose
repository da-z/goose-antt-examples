// Idiomatic Goose GPU kernels for End-to-End Mini-DeepSeek-V3 (Training + FP32/INT4 B=1 Decode).
//
// Architecture: 2-layer Pre-LN DeepSeek-V3 (C=128, H=4, d_h=32, d_c=64 Latent KV Cache,
//               E=4 Top-2 MoE SwiGLU H_ff=128, T=64, B=64, V=65 Tiny Shakespeare).
// Compiled directly to Vulkan 1.4 SPIR-V by `goose-antt compile-gpu` (zero hand-written GLSL),
// importing AnTT-verified kernels from `examples/goose_torch`.

import gpu_lang;
import torch_core from "../examples/goose_torch";

// ---------------------------------------------------------------------------
// Training helpers (MLA QKV pack/unpack, vector add, Top-2 MoE SwiGLU fwd/bwd)
// ---------------------------------------------------------------------------

// 1. Pack Q, K, V [BT, 128] into interleaved QKV [BT, 384] for SHADER_ATTN_FWD.
//    Dispatch: (BT, 1, 1); wg_x = 128.
fn ds_pack_qkv(
    Q: const f32[:],
    K: const f32[:],
    V: const f32[:],
    QKV: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    let row: u32 = gpu_wg_x();
    let c: u32 = gpu_lx();
    let src: u32 = row * 128 + c;
    let dst: u32 = row * 384 + c;
    QKV[dst] = Q[src];
    QKV[dst + 128] = K[src];
    QKV[dst + 256] = V[src];
}

// 2. Unpack dQKV [BT, 384] into dQ, dK, dV [BT, 128].
//    Dispatch: (BT, 1, 1); wg_x = 128.
fn ds_unpack_dqkv(
    dQKV: const f32[:],
    dQ: distinct f32[:],
    dK: distinct f32[:],
    dV: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    let row: u32 = gpu_wg_x();
    let c: u32 = gpu_lx();
    let src: u32 = row * 384 + c;
    let dst: u32 = row * 128 + c;
    dQ[dst] = dQKV[src];
    dK[dst] = dQKV[src + 128];
    dV[dst] = dQKV[src + 256];
}

// 3. Elementwise vector add: Out[i] = A[i] + B[i].
//    Dispatch: (N / 256, 1, 1); wg_x = 256.
fn ds_vec_add(A: const f32[:], B: const f32[:], Out: distinct f32[:]) {
    gpu_workgroup(256, 1, 1);
    let i: u32 = gpu_gid_x();
    Out[i] = A[i] + B[i];
}

// 4. Top-2 MoE Router Forward: logits[BT, 4] = H2[BT, 128] @ W_router[128, 4],
//    picks Top-2 experts per token and writes sparse normalized gates[BT, 4].
//    Dispatch: (BT, 1, 1); wg_x = 128.
fn ds_moe_router_fwd(
    H2: const f32[:],       // [BT * 128]
    Wr: const f32[:],       // [128 * 4]
    Gates: distinct f32[:], // [BT * 4]
) {
    gpu_workgroup(128, 1, 1);
    var sRed: f32[512] = [0.0; 512]; // 4 experts x 128 threads
    let row: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let xv: f32 = H2[row * 128 + lx];
    for e in 0..4 {
        let eu: u32 = e as u32;
        sRed[eu * 128 + lx] = xv * Wr[lx * 4 + eu];
    }
    gpu_barrier();

    var stride: u32 = 64;
    while stride > 0 {
        if lx < stride {
            for e in 0..4 {
                let idx: u32 = (e as u32) * 128 + lx;
                sRed[idx] = sRed[idx] + sRed[idx + stride];
            }
        }
        gpu_barrier();
        stride = stride >> 1;
    }

    if lx == 0 {
        var e0: u32 = 0;
        var e1: u32 = 1;
        var m0: f32 = -1.0e9;
        var m1: f32 = -1.0e9;
        for e in 0..4 {
            let eu: u32 = e as u32;
            let v: f32 = sRed[eu * 128];
            if v > m0 {
                m1 = m0; e1 = e0;
                m0 = v; e0 = eu;
            } else if v > m1 {
                m1 = v; e1 = eu;
            }
        }
        let ex0: f32 = 1.0;
        let ex1: f32 = exp(m1 - m0);
        let inv: f32 = 1.0 / (ex0 + ex1);
        let g0: f32 = ex0 * inv;
        let g1: f32 = ex1 * inv;
        let gb: u32 = row * 4;
        Gates[gb + 0] = 0.0;
        Gates[gb + 1] = 0.0;
        Gates[gb + 2] = 0.0;
        Gates[gb + 3] = 0.0;
        Gates[gb + e0] = g0;
        Gates[gb + e1] = g1;
    }
}

// 5. SwiGLU Forward: H[i] = (G[i] * sigmoid(G[i])) * U[i].
//    Dispatch: (BT * 128 / 256, 1, 1); wg_x = 256.
fn ds_swiglu_fwd(G: const f32[:], U: const f32[:], H: distinct f32[:]) {
    gpu_workgroup(256, 1, 1);
    let i: u32 = gpu_gid_x();
    let g: f32 = G[i];
    let sig: f32 = 1.0 / (1.0 + exp(-g));
    H[i] = (g * sig) * U[i];
}

// 6. SwiGLU Backward: given dH, G, U -> dG, dU.
//    Dispatch: (BT * 128 / 256, 1, 1); wg_x = 256.
fn ds_swiglu_bwd(
    dH: const f32[:],
    G: const f32[:],
    U: const f32[:],
    dG: distinct f32[:],
    dU: distinct f32[:],
) {
    gpu_workgroup(256, 1, 1);
    let i: u32 = gpu_gid_x();
    let dh: f32 = dH[i];
    let g: f32 = G[i];
    let u: f32 = U[i];
    let sig: f32 = 1.0 / (1.0 + exp(-g));
    let silu: f32 = g * sig;
    let dsilu: f32 = sig * (1.0 + g * (1.0 - sig));
    dU[i] = dh * silu;
    dG[i] = dh * u * dsilu;
}

// 7. MoE Combine Forward: X_out = X_mid + sum_{e=0..3} Gates[t, e] * Y_e[t].
//    Dispatch: (BT, 1, 1); wg_x = 128.
fn ds_moe_combine_fwd(
    X_mid: const f32[:],
    Gates: const f32[:],
    Y0: const f32[:],
    Y1: const f32[:],
    Y2: const f32[:],
    Y3: const f32[:],
    X_out: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    let row: u32 = gpu_wg_x();
    let c: u32 = gpu_lx();
    let gb: u32 = row * 4;
    let idx: u32 = row * 128 + c;
    let acc: f32 = Gates[gb + 0] * Y0[idx] + Gates[gb + 1] * Y1[idx]
                 + Gates[gb + 2] * Y2[idx] + Gates[gb + 3] * Y3[idx];
    X_out[idx] = X_mid[idx] + acc;
}

// 8. MoE Combine Backward: computes dY0..dY3 AND backprops through Top-2 softmax into dLogits[BT, 4].
//    Dispatch: (BT, 1, 1); wg_x = 128.
fn ds_moe_combine_bwd(
    dX: const f32[:],
    Gates: const f32[:],
    Y0: const f32[:],
    Y1: const f32[:],
    Y2: const f32[:],
    Y3: const f32[:],
    dY0: distinct f32[:],
    dY1: distinct f32[:],
    dY2: distinct f32[:],
    dY3: distinct f32[:],
    dLogits: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    var sRed: f32[512] = [0.0; 512]; // 4 experts x 128 threads
    let row: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let gb: u32 = row * 4;
    let idx: u32 = row * 128 + lx;
    let dxv: f32 = dX[idx];

    let g0: f32 = Gates[gb + 0];
    let g1: f32 = Gates[gb + 1];
    let g2: f32 = Gates[gb + 2];
    let g3: f32 = Gates[gb + 3];

    dY0[idx] = dxv * g0;
    dY1[idx] = dxv * g1;
    dY2[idx] = dxv * g2;
    dY3[idx] = dxv * g3;

    sRed[0 * 128 + lx] = dxv * Y0[idx];
    sRed[1 * 128 + lx] = dxv * Y1[idx];
    sRed[2 * 128 + lx] = dxv * Y2[idx];
    sRed[3 * 128 + lx] = dxv * Y3[idx];
    gpu_barrier();

    var stride: u32 = 64;
    while stride > 0 {
        if lx < stride {
            for e in 0..4 {
                let r_idx: u32 = (e as u32) * 128 + lx;
                sRed[r_idx] = sRed[r_idx] + sRed[r_idx + stride];
            }
        }
        gpu_barrier();
        stride = stride >> 1;
    }

    if lx == 0 {
        // Exact Top-2 softmax Jacobian: dL_i = g_i * (dg_i - sum_j g_j * dg_j)
        // (For inactive experts g_i == 0, so dL_i == 0 automatically!)
        let dg0: f32 = sRed[0 * 128];
        let dg1: f32 = sRed[1 * 128];
        let dg2: f32 = sRed[2 * 128];
        let dg3: f32 = sRed[3 * 128];
        let dot_g: f32 = g0 * dg0 + g1 * dg1 + g2 * dg2 + g3 * dg3;
        dLogits[gb + 0] = g0 * (dg0 - dot_g);
        dLogits[gb + 1] = g1 * (dg1 - dot_g);
        dLogits[gb + 2] = g2 * (dg2 - dot_g);
        dLogits[gb + 3] = g3 * (dg3 - dot_g);
    }
}

// 9a. Router dW: dWr[128, 4] = H2[BT, 128]^T @ dLogits[BT, 4].
//     Dispatch: (4, 1, 1) where wg_x = expert e (0..3), lx = c (0..127).
fn ds_moe_router_bwd_dw(
    H2: const f32[:],      // [BT * 128]
    dLogits: const f32[:], // [BT * 4]
    cfg: const u32[:],     // [BT]
    dWr: distinct f32[:],  // [128 * 4]
) {
    gpu_workgroup(128, 1, 1);
    let e: u32 = gpu_wg_x();
    let c: u32 = gpu_lx();
    let bt: u32 = cfg[0];
    var acc: f32 = 0.0;
    for t in 0..bt {
        acc = acc + H2[t * 128 + c] * dLogits[t * 4 + e];
    }
    dWr[c * 4 + e] = acc;
}

// 9b. Router dH2 accumulate: dH2[t, c] += sum_{e=0..3} dLogits[t, e] * Wr[c, e].
//     Dispatch: (BT, 1, 1); wg_x = 128.
fn ds_moe_router_bwd_dx(
    dLogits: const f32[:], // [BT * 4]
    Wr: const f32[:],      // [128 * 4]
    dH2: distinct f32[:],  // [BT * 128] (accumulated in place!)
) {
    gpu_workgroup(128, 1, 1);
    let row: u32 = gpu_wg_x();
    let c: u32 = gpu_lx();
    let gb: u32 = row * 4;
    let acc: f32 = dLogits[gb + 0] * Wr[c * 4 + 0]
                 + dLogits[gb + 1] * Wr[c * 4 + 1]
                 + dLogits[gb + 2] * Wr[c * 4 + 2]
                 + dLogits[gb + 3] * Wr[c * 4 + 3];
    dH2[row * 128 + c] = dH2[row * 128 + c] + acc;
}

// ---------------------------------------------------------------------------
// Single-Token B=1 Autoregressive Decode Shaders (FP32 & Register-Fused INT4)
// ---------------------------------------------------------------------------

// 10. Single-token embedding: X[c] = wte[tok * 128 + c] + wpe[pos * 128 + c].
//     cfg = [tok, pos]. Dispatch: (1, 1, 1); wg_x = 128.
fn ds_dec_emb(
    wte: const f32[:],
    wpe: const f32[:],
    cfg: const u32[:],
    X: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    let c: u32 = gpu_lx();
    let tok: u32 = cfg[0];
    let pos: u32 = cfg[1];
    X[c] = wte[tok * 128 + c] + wpe[pos * 128 + c];
}

// 11. Single-token RMSNorm using AnTT-verified gt_rmsnorm_denom.
//     Dispatch: (1, 1, 1); wg_x = 128.
fn ds_dec_rmsnorm(
    X: const f32[:],
    G: const f32[:],
    Y: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    var sRed: f32[128] = [0.0; 128];
    let lx: u32 = gpu_lx();
    let xv: f32 = X[lx];
    sRed[lx] = xv * xv;
    gpu_barrier();
    var stride: u32 = 64;
    while stride > 0 {
        if lx < stride {
            sRed[lx] = sRed[lx] + sRed[lx + stride];
        }
        gpu_barrier();
        stride = stride >> 1;
    }
    let ms: f32 = sRed[0] * (1.0 / 128.0);
    let rstd: f32 = 1.0 / sqrt(gt_rmsnorm_denom(ms, 1.0e-5));
    Y[lx] = xv * rstd * G[lx];
}

// 12. Single-token FP32 GEMV (+ optional residual add): Y[n] = (add ? Res[n] : 0) + sum_k X[k] * W[k * N + n].
//     cfg = [K, N, add_res]. Dispatch: (1, 1, 1); wg_x = 128 (N <= 128).
fn ds_dec_gemv_fp32(
    X: const f32[:],
    W: const f32[:],
    Res: const f32[:],
    cfg: const u32[:],
    Y: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    var sX: f32[128] = [0.0; 128];
    let lx: u32 = gpu_lx();
    let K: u32 = cfg[0];
    let N: u32 = cfg[1];
    let add_res: u32 = cfg[2];
    if lx < K { sX[lx] = X[lx]; }
    gpu_barrier();

    if lx < N {
        var acc: f32 = 0.0;
        for k in 0..K {
            acc = acc + sX[k] * W[k * N + lx];
        }
        if add_res != 0 {
            acc = acc + Res[lx];
        }
        Y[lx] = acc;
    }
}

// 13. Single-token Register-Fused INT4 (W4A32, G=32) GEMV (+ optional residual add).
//     Weight layout: W_q4[N, K/8] packed 8 nibbles per u32 (q - 8 in [-8, 7]), W_sc[N, K/32].
//     cfg = [K, N, add_res]. Dispatch: (1, 1, 1); wg_x = 128.
fn ds_dec_gemv_q4(
    X: const f32[:],
    W_q4: const u32[:],
    W_sc: const f32[:],
    Res: const f32[:],
    cfg: const u32[:],
    Y: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    var sX: f32[128] = [0.0; 128];
    let lx: u32 = gpu_lx();
    let K: u32 = cfg[0];
    let N: u32 = cfg[1];
    let add_res: u32 = cfg[2];
    let n_grps: u32 = K >> 5;
    if lx < K { sX[lx] = X[lx]; }
    gpu_barrier();

    if lx < N {
        let q_row: u32 = lx * (K >> 3);
        let s_row: u32 = lx * n_grps;
        var acc: f32 = 0.0;
        for g in 0..n_grps {
            let k0: u32 = g * 32;
            let sc: f32 = W_sc[s_row + g];
            var dot: f32 = 0.0;
            for widx in 0..4 {
                let wu: u32 = widx as u32;
                let pk: u32 = W_q4[q_row + g * 4 + wu];
                let kw: u32 = k0 + wu * 8;
                let q0: f32 = ((pk & 15) as i32) - 8;
                let q1: f32 = (((pk >> 4) & 15) as i32) - 8;
                let q2: f32 = (((pk >> 8) & 15) as i32) - 8;
                let q3: f32 = (((pk >> 12) & 15) as i32) - 8;
                let q4: f32 = (((pk >> 16) & 15) as i32) - 8;
                let q5: f32 = (((pk >> 20) & 15) as i32) - 8;
                let q6: f32 = (((pk >> 24) & 15) as i32) - 8;
                let q7: f32 = (((pk >> 28) & 15) as i32) - 8;
                dot = dot + q0 * sX[kw + 0] + q1 * sX[kw + 1] + q2 * sX[kw + 2] + q3 * sX[kw + 3]
                          + q4 * sX[kw + 4] + q5 * sX[kw + 5] + q6 * sX[kw + 6] + q7 * sX[kw + 7];
            }
            acc = acc + dot * sc;
        }
        if add_res != 0 {
            acc = acc + Res[lx];
        }
        Y[lx] = acc;
    }
}

// 14. Single-token Exact Absorbed MLA with 4x-Compressed Latent KV Cache (c_kv[64] per step).
//     Appends c_kv_new[64] at slot `pos` (sliding if pos >= 64), absorbs Q_h @ W_uk_h^T -> q_abs[4, 64],
//     attends over all cached latent vectors c_kv[0..cur_len-1], and projects o_c[4, 64] @ W_uv -> Out[128].
//     cfg = [cur_len, write_slot]. Dispatch: (1, 1, 1); wg_x = 128 (4 warps = 4 heads!).
fn ds_dec_mla_attn(
    Q: const f32[:],          // [128]
    C_new: const f32[:],      // [64]
    W_uk: const f32[:],       // [64 * 128]
    W_uv: const f32[:],       // [64 * 128]
    cfg: const u32[:],        // [cur_len, write_slot]
    KV_cache: distinct f32[:],// [64 * 64] latent KV cache!
    Out: distinct f32[:],     // [128]
) {
    gpu_workgroup(128, 1, 1);
    var sQ: f32[128] = [0.0; 128];
    var sQabs: f32[256] = [0.0; 256]; // 4 heads x 64 dc
    var sScore: f32[256] = [0.0; 256];// 4 heads x 64 seq
    var sOc: f32[256] = [0.0; 256];   // 4 heads x 64 dc

    let lx: u32 = gpu_lx();
    let cur_len: u32 = cfg[0];
    let slot: u32 = cfg[1];

    sQ[lx] = Q[lx];
    if lx < 64 {
        KV_cache[slot * 64 + lx] = C_new[lx];
    }
    gpu_mem_barrier();

    // Step 1: Absorb Q_h[32] @ W_uk_h[64, 32]^T -> sQabs[h, d] (256 elements = 2 per thread)
    for p in 0..2 {
        let idx: u32 = lx + (p as u32) * 128;
        let h: u32 = idx >> 6;   // 0..3
        let d: u32 = idx & 63;   // 0..63
        let h_off: u32 = h * 32;
        var acc: f32 = 0.0;
        for j in 0..32 {
            acc = acc + sQ[h_off + j] * W_uk[d * 128 + h_off + j];
        }
        sQabs[idx] = acc * 0.176776695; // 1 / sqrt(32)
    }
    gpu_barrier();

    // Step 2: Latent attention scores sScore[h, t] = dot(sQabs[h, :], KV_cache[t, :])
    for p in 0..2 {
        let idx: u32 = lx + (p as u32) * 128;
        let h: u32 = idx >> 6;
        let t: u32 = idx & 63;
        if t < cur_len {
            let qa_off: u32 = h * 64;
            let kv_off: u32 = t * 64;
            var sc: f32 = 0.0;
            for d in 0..64 {
                sc = sc + sQabs[qa_off + d] * KV_cache[kv_off + d];
            }
            sScore[idx] = sc;
        } else {
            sScore[idx] = -1.0e9;
        }
    }
    gpu_barrier();

    // Step 3: Per-head softmax over 0..cur_len-1 (threads 0..3 handle heads 0..3)
    if lx < 4 {
        let hb: u32 = lx * 64;
        var mx: f32 = sScore[hb];
        for t in 1..cur_len {
            let v: f32 = sScore[hb + t];
            if v > mx { mx = v; }
        }
        var sum: f32 = 0.0;
        for t in 0..cur_len {
            let e: f32 = exp(gt_softmax_shift(sScore[hb + t], mx));
            sScore[hb + t] = e;
            sum = sum + e;
        }
        let inv: f32 = 1.0 / sum;
        for t in 0..cur_len {
            sScore[hb + t] = sScore[hb + t] * inv;
        }
    }
    gpu_barrier();

    // Step 4: Latent weighted value sum sOc[h, d] = sum_{t < cur_len} p[h, t] * KV_cache[t, d]
    for p in 0..2 {
        let idx: u32 = lx + (p as u32) * 128;
        let h: u32 = idx >> 6;
        let d: u32 = idx & 63;
        let hb: u32 = h * 64;
        var acc: f32 = 0.0;
        for t in 0..cur_len {
            acc = acc + sScore[hb + t] * KV_cache[t * 64 + d];
        }
        sOc[idx] = acc;
    }
    gpu_barrier();

    // Step 5: Up-project Out[h*32 + j] = sum_{d < 64} sOc[h, d] * W_uv[d, h*32 + j]
    let h_out: u32 = lx >> 5; // 0..3
    let oc_off: u32 = h_out * 64;
    var out_v: f32 = 0.0;
    for d in 0..64 {
        out_v = out_v + sOc[oc_off + d] * W_uv[d * 128 + lx];
    }
    Out[lx] = out_v;
}

// 15. Single-token Sparse Top-2 MoE SwiGLU Forward (FP32, 1 fused shader!).
//     Routes token to Top-2 experts (e0, e1) and ONLY computes those 2 experts (50% weight skip!).
//     W_gate_all, W_up_all, W_down_all are stacked [4, 128, 128].
//     Dispatch: (1, 1, 1); wg_x = 128.
fn ds_dec_moe_fp32(
    H2: const f32[:],        // [128]
    X_mid: const f32[:],     // [128]
    Wr: const f32[:],        // [128 * 4]
    Wg_all: const f32[:],    // [4 * 128 * 128]
    Wu_all: const f32[:],    // [4 * 128 * 128]
    Wd_all: const f32[:],    // [4 * 128 * 128]
    X_out: distinct f32[:],  // [128]
) {
    gpu_workgroup(128, 1, 1);
    var sX: f32[128] = [0.0; 128];
    var sRed: f32[512] = [0.0; 512];
    var sH: f32[128] = [0.0; 128];
    var sRoute: u32[2] = [0; 2];
    var sGateW: f32[2] = [0.0; 2];

    let lx: u32 = gpu_lx();
    let xv: f32 = H2[lx];
    sX[lx] = xv;
    for e in 0..4 {
        let eu: u32 = e as u32;
        sRed[eu * 128 + lx] = xv * Wr[lx * 4 + eu];
    }
    gpu_barrier();

    var stride: u32 = 64;
    while stride > 0 {
        if lx < stride {
            for e in 0..4 {
                let idx: u32 = (e as u32) * 128 + lx;
                sRed[idx] = sRed[idx] + sRed[idx + stride];
            }
        }
        gpu_barrier();
        stride = stride >> 1;
    }

    if lx == 0 {
        var e0: u32 = 0; var e1: u32 = 1;
        var m0: f32 = -1.0e9; var m1: f32 = -1.0e9;
        for e in 0..4 {
            let eu: u32 = e as u32;
            let v: f32 = sRed[eu * 128];
            if v > m0 { m1 = m0; e1 = e0; m0 = v; e0 = eu; }
            else if v > m1 { m1 = v; e1 = eu; }
        }
        let ex1: f32 = exp(m1 - m0);
        let inv: f32 = 1.0 / (1.0 + ex1);
        sRoute[0] = e0; sRoute[1] = e1;
        sGateW[0] = inv; sGateW[1] = ex1 * inv;
    }
    gpu_barrier();

    var y_tot: f32 = X_mid[lx];
    for slot in 0..2 {
        let exp_id: u32 = sRoute[slot];
        let gw: f32 = sGateW[slot];
        let wb: u32 = exp_id * 16384; // 128 * 128
        var gv: f32 = 0.0;
        var uv: f32 = 0.0;
        for k in 0..128 {
            let ku: u32 = k as u32;
            let xk: f32 = sX[ku];
            let wi: u32 = wb + ku * 128 + lx;
            gv = gv + xk * Wg_all[wi];
            uv = uv + xk * Wu_all[wi];
        }
        let sig: f32 = 1.0 / (1.0 + exp(-gv));
        sH[lx] = (gv * sig) * uv;
        gpu_barrier();

        var yv: f32 = 0.0;
        for k in 0..128 {
            let ku: u32 = k as u32;
            yv = yv + sH[ku] * Wd_all[wb + ku * 128 + lx];
        }
        y_tot = y_tot + gw * yv;
        gpu_barrier();
    }
    X_out[lx] = y_tot;
}

// 16. Single-token Register-Fused INT4 Sparse Top-2 MoE SwiGLU Forward (1 fused shader!).
//     Packed weights: W*_q4[4, 128, 16] u32 (col-major per output col lx: 4 groups x 4 u32), W*_sc[4, 128, 4] f32.
//     Dispatch: (1, 1, 1); wg_x = 128.
fn ds_dec_moe_q4(
    H2: const f32[:],        // [128]
    X_mid: const f32[:],     // [128]
    Wr: const f32[:],        // [128 * 4]
    Wg_q4: const u32[:],     // [4 * 128 * 16]
    Wg_sc: const f32[:],     // [4 * 128 * 4]
    Wu_q4: const u32[:],     // [4 * 128 * 16]
    Wu_sc: const f32[:],     // [4 * 128 * 4]
    Wd_q4: const u32[:],     // [4 * 128 * 16]
    Wd_sc: const f32[:],     // [4 * 128 * 4]
    X_out: distinct f32[:],  // [128]
) {
    gpu_workgroup(128, 1, 1);
    var sX: f32[128] = [0.0; 128];
    var sRed: f32[512] = [0.0; 512];
    var sH: f32[128] = [0.0; 128];
    var sRoute: u32[2] = [0; 2];
    var sGateW: f32[2] = [0.0; 2];

    let lx: u32 = gpu_lx();
    let xv: f32 = H2[lx];
    sX[lx] = xv;
    for e in 0..4 {
        let eu: u32 = e as u32;
        sRed[eu * 128 + lx] = xv * Wr[lx * 4 + eu];
    }
    gpu_barrier();

    var stride: u32 = 64;
    while stride > 0 {
        if lx < stride {
            for e in 0..4 {
                let idx: u32 = (e as u32) * 128 + lx;
                sRed[idx] = sRed[idx] + sRed[idx + stride];
            }
        }
        gpu_barrier();
        stride = stride >> 1;
    }

    if lx == 0 {
        var e0: u32 = 0; var e1: u32 = 1;
        var m0: f32 = -1.0e9; var m1: f32 = -1.0e9;
        for e in 0..4 {
            let eu: u32 = e as u32;
            let v: f32 = sRed[eu * 128];
            if v > m0 { m1 = m0; e1 = e0; m0 = v; e0 = eu; }
            else if v > m1 { m1 = v; e1 = eu; }
        }
        let ex1: f32 = exp(m1 - m0);
        let inv: f32 = 1.0 / (1.0 + ex1);
        sRoute[0] = e0; sRoute[1] = e1;
        sGateW[0] = inv; sGateW[1] = ex1 * inv;
    }
    gpu_barrier();

    var y_tot: f32 = X_mid[lx];
    for slot in 0..2 {
        let exp_id: u32 = sRoute[slot];
        let gw: f32 = sGateW[slot];
        let q_base: u32 = (exp_id * 128 + lx) * 16;
        let s_base: u32 = (exp_id * 128 + lx) * 4;

        var gv: f32 = 0.0;
        var uv: f32 = 0.0;
        for g in 0..4 {
            let k0: u32 = (g as u32) * 32;
            let sc_g: f32 = Wg_sc[s_base + (g as u32)];
            let sc_u: f32 = Wu_sc[s_base + (g as u32)];
            var dg: f32 = 0.0;
            var du: f32 = 0.0;
            for widx in 0..4 {
                let wu: u32 = widx as u32;
                let kw: u32 = k0 + wu * 8;
                let x0: f32 = sX[kw + 0]; let x1: f32 = sX[kw + 1];
                let x2: f32 = sX[kw + 2]; let x3: f32 = sX[kw + 3];
                let x4: f32 = sX[kw + 4]; let x5: f32 = sX[kw + 5];
                let x6: f32 = sX[kw + 6]; let x7: f32 = sX[kw + 7];

                let pg: u32 = Wg_q4[q_base + (g as u32) * 4 + wu];
                dg = dg + (((pg & 15) as i32) - 8) * x0 + ((((pg >> 4) & 15) as i32) - 8) * x1
                        + ((((pg >> 8) & 15) as i32) - 8) * x2 + ((((pg >> 12) & 15) as i32) - 8) * x3
                        + ((((pg >> 16) & 15) as i32) - 8) * x4 + ((((pg >> 20) & 15) as i32) - 8) * x5
                        + ((((pg >> 24) & 15) as i32) - 8) * x6 + ((((pg >> 28) & 15) as i32) - 8) * x7;

                let pu: u32 = Wu_q4[q_base + (g as u32) * 4 + wu];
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
            let k0: u32 = (g as u32) * 32;
            let sc_d: f32 = Wd_sc[s_base + (g as u32)];
            var dd: f32 = 0.0;
            for widx in 0..4 {
                let wu: u32 = widx as u32;
                let kw: u32 = k0 + wu * 8;
                let pd: u32 = Wd_q4[q_base + (g as u32) * 4 + wu];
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
    X_out[lx] = y_tot;
}
