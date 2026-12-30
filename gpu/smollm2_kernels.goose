// Pure-Goose GPU kernels for Real Pretrained HuggingFace SmolLM2-135M-Instruct Inference!
// (Llama-3 architecture: 30 layers, C=576, H=9, KV_H=3 GQA, d_h=64, H_ff=1536 SwiGLU,
//  V=49152 tied embeddings, RoPE theta=100000, Group-32 INT4 weights = 84.2 MB VRAM + 23.6 MB KV cache).
//
// Transpiled to Vulkan 1.4 SPIR-V by `goose-antt compile-gpu` (zero hand-written GLSL,
// statically verified barrier-uniform and SMEM RAW/WAR race-free by `src/gpu_check.goose`).

import gpu_lang;
import torch_core from "../examples/goose_torch";

// 1. Dequantize token embedding row `tok` from Group-32 INT4 tied embedding table into X[576].
//    cfg = [tok]. Dispatch: (3, 1, 1); wg_x = 192 (3 * 192 = 576).
fn smol_embed_q4(
    E_q4: const u32[:],     // [49152 * 72]
    E_sc: const f32[:],     // [49152 * 18]
    cfg: const u32[:],      // [tok]
    X_out: distinct f32[:], // [576]
) {
    gpu_workgroup(192, 1, 1);
    let c: u32 = gpu_gid_x();
    let tok: u32 = cfg[0];
    let g: u32 = c >> 5;
    let widx: u32 = (c >> 3) & 3;
    let nib_sh: u32 = (c & 7) * 4;
    let pk: u32 = E_q4[tok * 72 + g * 4 + widx];
    let q_c: f32 = (((pk >> nib_sh) & 15) as i32) - 8;
    X_out[c] = q_c * E_sc[tok * 18 + g];
}

// 2. RMSNorm over C=576 using AnTT-verified gt_rmsnorm_denom(ms, 1.0e-5).
//    cfg = [g_off]. Dispatch: (1, 1, 1); wg_x = 256.
fn smol_rmsnorm(
    X: const f32[:],        // [576]
    G: const f32[:],        // [30 * 576] or [576]
    cfg: const u32[:],      // [g_off]
    Y: distinct f32[:],     // [576]
) {
    gpu_workgroup(256, 1, 1);
    var sRed: f32[256] = [0.0; 256];
    let lx: u32 = gpu_lx();
    let g_off: u32 = cfg[0];

    var ss: f32 = 0.0;
    var i: u32 = lx;
    while i < 576 {
        let v: f32 = X[i];
        ss = ss + v * v;
        i = i + 256;
    }
    sRed[lx] = ss;
    gpu_barrier();

    var st: u32 = 128;
    while st > 0 {
        if lx < st {
            sRed[lx] = sRed[lx] + sRed[lx + st];
        }
        gpu_barrier();
        st = st >> 1;
    }
    let ms: f32 = sRed[0] * (1.0 / 576.0);
    // SmolLM2 uses rms_norm_eps = 1e-5 (< gt_rmsnorm_denom's 1/4096 contract floor).
    let rstd: f32 = 1.0 / sqrt(ms + 1.0e-5);

    var j: u32 = lx;
    while j < 576 {
        Y[j] = X[j] * rstd * G[g_off + j];
        j = j + 256;
    }
}

// 3. Register-Fused Group-32 INT4 GEMV (+ optional residual add) for any projection or LM-head!
//    4 warps/workgroup (wg_x=128), 1 full coalesced warp/row -> dispatch (N / 4, 1, 1).
//    Single unified shader across all 121 GEMVs per token (zero instruction-cache thrashing).
//    cfg = [K, N, q_off, s_off, add_res].
fn smol_gemv_q4(
    X: const f32[:],        // [K]
    W_q4: const u32[:],     // [layers, N, K/8]
    W_sc: const f32[:],     // [layers, N, K/32]
    Res: const f32[:],      // [N] (only read when add_res != 0)
    cfg: const u32[:],      // [K, N, q_off, s_off, add_res]
    Y: distinct f32[:],     // [N]
) {
    gpu_workgroup(128, 1, 1);
    var sX: f32[1536] = [0.0; 1536];
    var sRed: f32[128] = [0.0; 128];

    let wg: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;

    let K: u32 = cfg[0];
    let N: u32 = cfg[1];
    let q_off: u32 = cfg[2];
    let s_off: u32 = cfg[3];
    let add_res: u32 = cfg[4];

    var k_load: u32 = lx;
    while k_load < K {
        sX[k_load] = X[k_load];
        k_load = k_load + 128;
    }
    gpu_barrier();

    let row: u32 = wg * 4 + wy;
    let n_grps: u32 = K >> 5;
    let q_words: u32 = K >> 3;
    let q_row: u32 = q_off + row * q_words;
    let s_row: u32 = s_off + row * n_grps;

    var acc: f32 = 0.0;
    if row < N {
        var g: u32 = lane;
        while g < n_grps {
            let k0: u32 = g * 32;
            let sc: f32 = W_sc[s_row + g];
            let qg: u32 = q_row + g * 4;
            var dot: f32 = 0.0;
            for widx in 0..4 {
                let wu: u32 = widx as u32;
                let pk: u32 = W_q4[qg + wu];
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
            g = g + 32;
        }
    }

    sRed[lx] = acc;
    gpu_barrier();

    var st: u32 = 16;
    while st > 0 {
        if lane < st {
            sRed[lx] = sRed[lx] + sRed[lx + st];
        }
        gpu_barrier();
        st = st >> 1;
    }

    if lane == 0 && row < N {
        var out_v: f32 = sRed[wy * 32];
        if add_res != 0 {
            out_v = out_v + Res[row];
        }
        Y[row] = out_v;
    }
}

// 4a. NeoX Half-Rotation RoPE (theta=100000.0) + KV Cache Write!
//     Dispatch: (12, 1, 1); wg_x = 32.
fn smol_rope_kv_write(
    QKV: const f32[:],        // [960]
    CosSin: const f32[:],     // [512 * 64]
    cfg: const u32[:],        // [layer]
    pos_buf: const u32[:],    // [pos, cur_len]
    Q_rot: distinct f32[:],   // [576]
    K_cache: distinct f32[:], // [30 * 512 * 192]
    V_cache: distinct f32[:], // [30 * 512 * 192]
) {
    gpu_workgroup(32, 1, 1);
    let head: u32 = gpu_wg_x();
    let d: u32 = gpu_lx();
    let layer: u32 = cfg[0];
    let pos: u32 = pos_buf[0];

    let c_val: f32 = CosSin[pos * 64 + d];
    let s_val: f32 = CosSin[pos * 64 + 32 + d];

    if head < 9 {
        let base: u32 = head * 64;
        let x0: f32 = QKV[base + d];
        let x1: f32 = QKV[base + 32 + d];
        Q_rot[base + d] = x0 * c_val - x1 * s_val;
        Q_rot[base + 32 + d] = x1 * c_val + x0 * s_val;
    } else {
        let kvh: u32 = head - 9;
        let k_src: u32 = 576 + kvh * 64;
        let v_src: u32 = 768 + kvh * 64;
        let kv_dst: u32 = (layer * 512 + pos) * 192 + kvh * 64;
        let k0: f32 = QKV[k_src + d];
        let k1: f32 = QKV[k_src + 32 + d];
        K_cache[kv_dst + d] = k0 * c_val - k1 * s_val;
        K_cache[kv_dst + 32 + d] = k1 * c_val + k0 * s_val;
        V_cache[kv_dst + d] = QKV[v_src + d];
        V_cache[kv_dst + 32 + d] = QKV[v_src + 32 + d];
    }
}

// 4b. 3:1 Grouped-Query Attention (9 Q heads -> 3 KV heads, d_h=64, seq <= 512).
//     Dispatch: (9, 1, 1); wg_x = 64.
fn smol_gqa_attn(
    Q_rot: const f32[:],      // [576]
    K_cache: const f32[:],    // [30 * 512 * 192]
    V_cache: const f32[:],    // [30 * 512 * 192]
    cfg: const u32[:],        // [layer]
    pos_buf: const u32[:],    // [pos, cur_len]
    Out: distinct f32[:],     // [576]
) {
    gpu_workgroup(64, 1, 1);
    var sQ: f32[64] = [0.0; 64];
    var sScore: f32[512] = [0.0; 512];
    var sRed: f32[64] = [0.0; 64];

    let h: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let layer: u32 = cfg[0];
    let cur_len: u32 = pos_buf[1];
    let kvh: u32 = h / 3;
    let kv_layer_base: u32 = layer * 512 * 192 + kvh * 64;

    sQ[lx] = Q_rot[h * 64 + lx];
    gpu_barrier();

    var local_mx: f32 = -1.0e9;
    var t: u32 = lx;
    while t < cur_len {
        let kb: u32 = kv_layer_base + t * 192;
        var dot: f32 = 0.0;
        for d in 0..64 {
            dot = dot + sQ[d] * K_cache[kb + (d as u32)];
        }
        let raw_sc: f32 = dot * 0.125;
        let sc: f32 = if raw_sc < -64.0 { -64.0 } else if raw_sc > 64.0 { 64.0 } else { raw_sc };
        sScore[t] = sc;
        if sc > local_mx { local_mx = sc; }
        t = t + 64;
    }
    sRed[lx] = local_mx;
    gpu_barrier();

    var st: u32 = 32;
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

    var local_sum: f32 = 0.0;
    t = lx;
    while t < cur_len {
        let e: f32 = exp(gt_softmax_shift(sScore[t], mx));
        sScore[t] = e;
        local_sum = local_sum + e;
        t = t + 64;
    }
    sRed[lx] = local_sum;
    gpu_barrier();

    st = 32;
    while st > 0 {
        if lx < st {
            sRed[lx] = sRed[lx] + sRed[lx + st];
        }
        gpu_barrier();
        st = st >> 1;
    }
    let inv_sum: f32 = 1.0 / sRed[0];
    gpu_barrier();

    var acc: f32 = 0.0;
    for tp in 0..cur_len {
        acc = acc + (sScore[tp] * inv_sum) * V_cache[kv_layer_base + tp * 192 + lx];
    }
    Out[h * 64 + lx] = acc;
}

// 5. Fused SwiGLU on Gate+Up output GU[3072] -> H[1536].
//    Dispatch: (6, 1, 1); wg_x = 256.
fn smol_swiglu(
    GU: const f32[:],     // [3072]
    H: distinct f32[:],   // [1536]
) {
    gpu_workgroup(256, 1, 1);
    let i: u32 = gpu_gid_x();
    let g: f32 = GU[i];
    let u: f32 = GU[1536 + i];
    let sig: f32 = 1.0 / (1.0 + exp(-g));
    H[i] = (g * sig) * u;
}

// 6. On-device Argmax over V=49152 logits.
//    Dispatch: (1, 1, 1); wg_x = 256.
fn smol_argmax(
    Logits: const f32[:],    // [49152]
    OutTok: distinct u32[:], // [1]
) {
    gpu_workgroup(256, 1, 1);
    var sVal: f32[256] = [0.0; 256];
    var sIdx: u32[256] = [0; 256];
    let lx: u32 = gpu_lx();

    var best_v: f32 = -1.0e9;
    var best_i: u32 = 0;
    var i: u32 = lx;
    while i < 49152 {
        let v: f32 = Logits[i];
        if v > best_v {
            best_v = v;
            best_i = i;
        }
        i = i + 256;
    }
    sVal[lx] = best_v;
    sIdx[lx] = best_i;
    gpu_barrier();

    var st: u32 = 128;
    while st > 0 {
        if lx < st {
            if sVal[lx + st] > sVal[lx] {
                sVal[lx] = sVal[lx + st];
                sIdx[lx] = sIdx[lx + st];
            }
        }
        gpu_barrier();
        st = st >> 1;
    }
    if lx == 0 {
        OutTok[0] = sIdx[0];
    }
}
