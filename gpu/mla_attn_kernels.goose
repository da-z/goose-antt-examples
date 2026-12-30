// Idiomatic Goose GPU kernels for AnTT-Verified DeepSeek Multi-Head Latent Attention (MLA)
// with exact Matrix Absorption and FlashDecoding Split-KV (S=16 splits x 256 tokens).
// Compiled directly to Vulkan 1.4 SPIR-V via `goose-antt compile-gpu` (zero hand-written GLSL).
//
// Workload: B=16, H=16 heads, L=4096 tokens, dh=64, dc=64 (16.8 MB latent KV cache vs 536.9 MB MHA).
// Every workgroup shares each loaded latent token c_t[0..64] across ALL 16 attention heads in SMEM!

import gpu_lang;
import mla_core from "../examples/mla_attn";

// 1. Matrix Absorption: q_abs[b, h, j] = sum_k q[b, h, k] * W_UK[h, k, j].
//    Dispatch: (16, 16, 1) x 64 threads (b = wg_x, h = wg_y, j = lx).
fn mla_absorb_q_gpu(
    q_abs: distinct f32[:],
    q_in: const f32[:],
    w_uk: const f32[:],
) {
    gpu_workgroup(64, 1, 1);
    var s_q: f32[64] = [0.0; 64];
    let b: u32 = gpu_wg_x();
    let h: u32 = gpu_wg_y();
    let j: u32 = gpu_lx();
    let q_off: u32 = (b * 16 + h) * 64;

    s_q[j] = q_in[q_off + j];
    gpu_barrier();

    let w_off: u32 = h * 4096;
    var acc: f32 = 0.0;
    for k in 0..64 {
        let ku: u32 = k as u32;
        let ac: f32 = if acc < -60.0 { -60.0 } else if acc > 60.0 { 60.0 } else { acc };
        acc = mla_absorb_mac(ac, s_q[ku], w_uk[w_off + ku * 64 + j]);
    }
    q_abs[q_off + j] = acc;
}

// 2. FlashDecoding Split-KV Shared-Latent Online Softmax:
//    Splits L=4096 into S=16 splits of 256 tokens.
//    Dispatch: (16, 16, 1) x 256 threads (s = wg_x, b = wg_y; h = lx >> 4, lane = lx & 15).
//    Each thread owns 4 latent output dimensions (4*lane .. 4*lane+3) for head h in registers!
fn mla_split_kv_gpu(
    part_o: distinct f32[:],
    part_m: distinct f32[:],
    part_l: distinct f32[:],
    q_abs: const f32[:],
    c_kv: const f32[:],
) {
    gpu_workgroup(256, 1, 1);
    var s_q: f32[1024] = [0.0; 1024];   // [H=16, dc=64]
    var s_c: f32[1024] = [0.0; 1024];   // [Bt=16, dc=64]
    var s_sc: f32[256] = [0.0; 256];    // [H=16, t=16]
    var s_m: f32[16] = [-16.0; 16];
    var s_l: f32[16] = [0.0; 16];
    var s_al: f32[16] = [0.0; 16];

    let s_id: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let tid: u32 = gpu_lx();
    let h: u32 = tid >> 4;
    let lane: u32 = tid & 15;
    let j0: u32 = lane * 4;

    // Load all 16 heads' absorbed queries for batch b into SMEM (4 KB).
    let qb_off: u32 = b * 1024;
    for r in 0..4 {
        let idx: u32 = (r as u32) * 256 + tid;
        s_q[idx] = q_abs[qb_off + idx];
    }
    if tid < 16 {
        s_m[tid] = -16.0;
        s_l[tid] = 0.0;
    }
    gpu_barrier();

    var o0: f32 = 0.0;
    var o1: f32 = 0.0;
    var o2: f32 = 0.0;
    var o3: f32 = 0.0;

    // 16-token FlashDecoding block tiling: compute all 16 scores in parallel, reducing
    // 16x fewer barriers (4 barriers per 16-token block instead of 80!).
    let c_base: u32 = (b * 4096 + s_id * 256) * 64;
    var blk: u32 = 0;
    while blk < 256 {
        // Coalesced load of 16 latent tokens x 64 dims = 1024 floats across 256 threads!
        let c_off: u32 = c_base + blk * 64;
        for r in 0..4 {
            let idx: u32 = (r as u32) * 256 + tid;
            s_c[idx] = c_kv[c_off + idx];
        }
        gpu_barrier();

        // Thread tid = (h, t=lane) computes FULL 64-dim dot product q_abs[h] . c_kv[t] with ZERO barriers!
        let qh_base: u32 = h * 64;
        let ct_base: u32 = lane * 64;
        var d_sum: f32 = 0.0;
        for k in 0..64 {
            let ku: u32 = k as u32;
            d_sum = d_sum + s_q[qh_base + ku] * s_c[ct_base + ku];
        }
        let dc_c: f32 = if d_sum < -128.0 { -128.0 } else if d_sum > 128.0 { 128.0 } else { d_sum };
        s_sc[tid] = mla_score_scale(dc_c, 0.125);
        gpu_barrier();

        // Thread lane==0 for each head h computes block max, rescale alpha, and all 16 weights p[0..15] in 1 step!
        if lane == 0 {
            let sc_base: u32 = h * 16;
            var blk_m: f32 = s_sc[sc_base];
            for t in 1..16 {
                let v: f32 = s_sc[sc_base + (t as u32)];
                if v > blk_m { blk_m = v; }
            }
            let old_m: f32 = s_m[h];
            let new_m: f32 = if blk == 0 { blk_m } else if blk_m > old_m { blk_m } else { old_m };
            let d_old: f32 = old_m - new_m;
            let d_old_c: f32 = if d_old < -16.0 { -16.0 } else if d_old > 0.0 { 0.0 } else { d_old };
            let al: f32 = if blk == 0 { 0.0 } else { mla_exp_pade(d_old_c) };
            var blk_l: f32 = 0.0;
            for t in 0..16 {
                let tu: u32 = t as u32;
                let dn: f32 = s_sc[sc_base + tu] - new_m;
                let dnc: f32 = if dn < -16.0 { -16.0 } else if dn > 0.0 { 0.0 } else { dn };
                let pv: f32 = mla_exp_pade(dnc);
                s_sc[sc_base + tu] = pv;
                blk_l = blk_l + pv;
            }
            s_m[h] = new_m;
            s_l[h] = s_l[h] * al + blk_l;
            s_al[h] = al;
        }
        gpu_barrier();

        // Rescale register accumulators ONCE per 16-token block, then accumulate 16 FMAs!
        let al: f32 = s_al[h];
        let sc_base: u32 = h * 16;
        let p0: f32 = s_sc[sc_base];
        o0 = mla_online_rescale(if o0 < -60.0 { -60.0 } else if o0 > 60.0 { 60.0 } else { o0 }, al, p0, s_c[j0]);
        o1 = mla_online_rescale(if o1 < -60.0 { -60.0 } else if o1 > 60.0 { 60.0 } else { o1 }, al, p0, s_c[j0 + 1]);
        o2 = mla_online_rescale(if o2 < -60.0 { -60.0 } else if o2 > 60.0 { 60.0 } else { o2 }, al, p0, s_c[j0 + 2]);
        o3 = mla_online_rescale(if o3 < -60.0 { -60.0 } else if o3 > 60.0 { 60.0 } else { o3 }, al, p0, s_c[j0 + 3]);
        for t in 1..16 {
            let tu: u32 = t as u32;
            let pv: f32 = s_sc[sc_base + tu];
            let tc: u32 = tu * 64 + j0;
            o0 = o0 + pv * s_c[tc];
            o1 = o1 + pv * s_c[tc + 1];
            o2 = o2 + pv * s_c[tc + 2];
            o3 = o3 + pv * s_c[tc + 3];
        }
        gpu_barrier();
        blk = blk + 16;
    }

    let po_off: u32 = ((b * 16 + s_id) * 16 + h) * 64 + j0;
    part_o[po_off]     = o0;
    part_o[po_off + 1] = o1;
    part_o[po_off + 2] = o2;
    part_o[po_off + 3] = o3;
    if lane == 0 {
        let pm_idx: u32 = (b * 16 + s_id) * 16 + h;
        part_m[pm_idx] = s_m[h];
        part_l[pm_idx] = s_l[h];
    }
}

// 3. Combine S=16 Split-KV partials and project once by W_UV: out[b, h, d] = sum_j o_lat[j] * W_UV[h, j, d].
//    Dispatch: (16, 16, 1) x 64 threads (b = wg_x, h = wg_y, d = lx).
fn mla_combine_proj_gpu(
    out_all: distinct f32[:],
    part_o: const f32[:],
    part_m: const f32[:],
    part_l: const f32[:],
    w_uv: const f32[:],
) {
    gpu_workgroup(64, 1, 1);
    var s_m: f32[16] = [-16.0; 16];
    var s_l: f32[16] = [0.0; 16];
    var s_w: f32[16] = [0.0; 16];
    var s_olat: f32[64] = [0.0; 64];

    let b: u32 = gpu_wg_x();
    let h: u32 = gpu_wg_y();
    let d: u32 = gpu_lx();

    if d < 16 {
        let idx: u32 = (b * 16 + d) * 16 + h;
        s_m[d] = part_m[idx];
        s_l[d] = part_l[idx];
    }
    gpu_barrier();

    if d == 0 {
        var g_m: f32 = s_m[0];
        for s in 1..16 {
            let ms: f32 = s_m[s as u32];
            if ms > g_m { g_m = ms; }
        }
        var g_l: f32 = 0.0;
        for s in 0..16 {
            let su: u32 = s as u32;
            let dm: f32 = s_m[su] - g_m;
            let dmc: f32 = if dm < -16.0 { -16.0 } else if dm > 0.0 { 0.0 } else { dm };
            let scale: f32 = mla_exp_pade(dmc);
            s_w[su] = scale;
            g_l = g_l + s_l[su] * scale;
        }
        let glc: f32 = if g_l < 0.0 { 0.0 } else if g_l > 8192.0 { 8192.0 } else { g_l };
        let inv_l: f32 = 1.0 / mla_norm_denom(glc, 1.0 / 1024.0);
        for s in 0..16 {
            let su: u32 = s as u32;
            s_w[su] = s_w[su] * inv_l;
        }
    }
    gpu_barrier();

    // Thread d accumulates latent dim d across all 16 splits.
    var ol: f32 = 0.0;
    for s in 0..16 {
        let su: u32 = s as u32;
        let po_idx: u32 = ((b * 16 + su) * 16 + h) * 64 + d;
        ol = ol + part_o[po_idx] * s_w[su];
    }
    let olc: f32 = if ol < -64.0 { -64.0 } else if ol > 64.0 { 64.0 } else { ol };
    s_olat[d] = mla_latent_clamp(olc);
    gpu_barrier();

    // Project latent [64] -> head [64] via W_UV[h, j, d].
    let w_off: u32 = h * 4096;
    var acc: f32 = 0.0;
    for j in 0..64 {
        let ju: u32 = j as u32;
        let ac: f32 = if acc < -60.0 { -60.0 } else if acc > 60.0 { 60.0 } else { acc };
        acc = mla_out_proj(ac, s_olat[ju], w_uv[w_off + ju * 64 + d]);
    }
    out_all[(b * 16 + h) * 64 + d] = acc;
}
