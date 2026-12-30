// Idiomatic Goose GPU kernels for AnTT-Verified O(N^2 r C) Randomized CountSketch Evoformer.
//
// Type-checked by `goose check` AND transpiled directly to Vulkan 1.4 SPIR-V
// via `goose-antt compile-gpu` using the AnTT-verified `examples/lowrank_evo` core
// (`lre_sketch_step`, `lre_orth_step`, `lre_vec_scale`, `lre_rank_mac`).
// Zero hand-written GLSL.

import gpu_lang;
import lre_core from "../examples/lowrank_evo";

// 1. 2-hash Clarkson-Woodruff CountSketch Y_c = B_c^T Omega (N=512, C=64, r=24).
//    Dispatch: (64 * 24, 1, 1) workgroups x 128 threads (Vec4 across N=512 -> 128 Vec4s).
//    Each workgroup (c, bkt) computes row `bkt` of Q_c by summing rows of B_c hashing to `bkt`.
fn lre_sketch_gpu(
    q_all: Vec4[:],          // [C * 24 * 128] Vec4
    b_all: const Vec4[:],    // [C * 512 * 128] Vec4
    bkt_cnt: const u32[:],   // [24] number of rows hashing to each bucket
    bkt_row: const u32[:],   // [24 * 64] row indices for each bucket
    bkt_sgn: const f32[:],   // [24 * 64] +/-1 signs for each bucket
) {
    gpu_workgroup(128, 1, 1);
    let wg: u32 = gpu_wg_x();
    let lid: u32 = gpu_lx();
    let c: u32 = wg / 24;
    let bkt: u32 = wg - c * 24;
    let cnt: u32 = bkt_cnt[bkt];
    let b_base: u32 = c * 512 * 128;
    let list_off: u32 = bkt * 64;

    var ax: f32 = 0.0;
    var ay: f32 = 0.0;
    var az: f32 = 0.0;
    var aw: f32 = 0.0;
    var idx: u32 = 0;
    while idx < cnt {
        let row: u32 = bkt_row[list_off + idx];
        let sgn: f32 = bkt_sgn[list_off + idx];
        let bv: Vec4 = b_all[b_base + row * 128 + lid];
        ax = lre_sketch_step(ax, sgn, bv.x);
        ay = lre_sketch_step(ay, sgn, bv.y);
        az = lre_sketch_step(az, sgn, bv.z);
        aw = lre_sketch_step(aw, sgn, bv.w);
        idx = idx + 1;
    }
    q_all[(c * 24 + bkt) * 128 + lid] = vec4(ax, ay, az, aw);
}

// 2. Modified Gram-Schmidt QR on Q_c (24 rows of 512 floats = 128 Vec4s) per channel.
//    Dispatch: (64, 1, 1) workgroups x 128 threads (1 Vec4 per thread).
fn lre_qr_gpu(
    q_all: Vec4[:],          // [C * 24 * 128] Vec4, orthonormalized in place
) {
    gpu_workgroup(128, 1, 1);
    var s_red: f32[128] = [0.0; 128];
    let c: u32 = gpu_wg_x();
    let lid: u32 = gpu_lx();
    let q_base: u32 = c * 24 * 128;

    var m: u32 = 0;
    while m < 24 {
        var cur: Vec4 = q_all[q_base + m * 128 + lid];
        var p: u32 = 0;
        while p < m {
            let qp: Vec4 = q_all[q_base + p * 128 + lid];
            let dp: f32 = cur.x * qp.x + cur.y * qp.y + cur.z * qp.z + cur.w * qp.w;
            s_red[lid] = dp;
            gpu_barrier();
            var stride: u32 = 64;
            while stride > 0 {
                if lid < stride { s_red[lid] = s_red[lid] + s_red[lid + stride]; }
                gpu_barrier();
                stride = stride >> 1;
            }
            let proj: f32 = s_red[0];
            gpu_barrier();
            cur = vec4(
                lre_orth_step(cur.x, proj, qp.x),
                lre_orth_step(cur.y, proj, qp.y),
                lre_orth_step(cur.z, proj, qp.z),
                lre_orth_step(cur.w, proj, qp.w),
            );
            p = p + 1;
        }
        let n2_loc: f32 = cur.x * cur.x + cur.y * cur.y + cur.z * cur.z + cur.w * cur.w;
        s_red[lid] = n2_loc;
        gpu_barrier();
        var stride2: u32 = 64;
        while stride2 > 0 {
            if lid < stride2 { s_red[lid] = s_red[lid] + s_red[lid + stride2]; }
            gpu_barrier();
            stride2 = stride2 >> 1;
        }
        let n2: f32 = s_red[0];
        gpu_barrier();
        if n2 > 0.00025 {
            let inv_n: f32 = 1.0 / gpu_sqrt(n2);
            cur = vec4(
                lre_vec_scale(cur.x, inv_n),
                lre_vec_scale(cur.y, inv_n),
                lre_vec_scale(cur.z, inv_n),
                lre_vec_scale(cur.w, inv_n),
            );
        }
        q_all[q_base + m * 128 + lid] = cur;
        gpu_barrier();
        m = m + 1;
    }
}

// 3. Fused Projection W_c = A_c Q_c^T and V_c = B_c Q_c^T (N=512, C=64, r=24).
//    Dispatch: (64 * 16, 1, 1) = 1,024 workgroups x 192 threads (32 rows x 24 ranks per WG, 4 rows/thread!).
//    Shared memory: s_a[256] + s_b[256] + s_q[192] Vec4 = 11 KB total (kt tile = 8 Vec4s = 32 floats).
fn lre_project_gpu(
    w_all: f32[:],           // [C * 512 * 24]
    v_all: f32[:],           // [C * 512 * 24]
    a_all: const Vec4[:],    // [C * 512 * 128] Vec4
    b_all: const Vec4[:],    // [C * 512 * 128] Vec4
    q_all: const Vec4[:],    // [C * 24 * 128] Vec4
) {
    gpu_workgroup(192, 1, 1);
    var s_a: Vec4[256] = [vec4_splat(0.0); 256];  // 32 rows x 8 Vec4s
    var s_b: Vec4[256] = [vec4_splat(0.0); 256];  // 32 rows x 8 Vec4s
    var s_q: Vec4[192] = [vec4_splat(0.0); 192];  // 24 ranks x 8 Vec4s

    let wg: u32 = gpu_wg_x();
    let lid: u32 = gpu_lx();
    let c: u32 = wg / 16;
    let rb: u32 = wg - c * 16;
    let row0: u32 = rb * 32;
    let li: u32 = lid / 24;       // 0..7 -> handles 4 rows: li*4 + 0..3
    let lm: u32 = lid - li * 24;  // 0..23

    let ab_base: u32 = c * 512 * 128;
    let q_base: u32 = c * 24 * 128;

    var w0: f32 = 0.0; var w1: f32 = 0.0; var w2: f32 = 0.0; var w3: f32 = 0.0;
    var v0: f32 = 0.0; var v1: f32 = 0.0; var v2: f32 = 0.0; var v3: f32 = 0.0;

    var kt: u32 = 0;
    while kt < 128 {
        // Load s_q (192 Vec4s = 1 per thread) and s_a, s_b (256 Vec4s)
        let qr: u32 = lid >> 3;
        let qk: u32 = lid & 7;
        s_q[lid] = q_all[q_base + qr * 128 + kt + qk];

        s_a[lid] = a_all[ab_base + (row0 + qr) * 128 + kt + qk];
        s_b[lid] = b_all[ab_base + (row0 + qr) * 128 + kt + qk];
        if lid < 64 {
            let lid2: u32 = lid + 192;
            let qr2: u32 = lid2 >> 3;
            let qk2: u32 = lid2 & 7;
            s_a[lid2] = a_all[ab_base + (row0 + qr2) * 128 + kt + qk2];
            s_b[lid2] = b_all[ab_base + (row0 + qr2) * 128 + kt + qk2];
        }
        gpu_barrier();

        let a0_off: u32 = (li * 4 + 0) * 8;
        let a1_off: u32 = (li * 4 + 1) * 8;
        let a2_off: u32 = (li * 4 + 2) * 8;
        let a3_off: u32 = (li * 4 + 3) * 8;
        let q_off: u32 = lm * 8;
        var k: u32 = 0;
        while k < 8 {
            let qv: Vec4 = s_q[q_off + k];
            let av0: Vec4 = s_a[a0_off + k]; let bv0: Vec4 = s_b[a0_off + k];
            let av1: Vec4 = s_a[a1_off + k]; let bv1: Vec4 = s_b[a1_off + k];
            let av2: Vec4 = s_a[a2_off + k]; let bv2: Vec4 = s_b[a2_off + k];
            let av3: Vec4 = s_a[a3_off + k]; let bv3: Vec4 = s_b[a3_off + k];

            w0 = lre_rank_mac(lre_rank_mac(lre_rank_mac(lre_rank_mac(w0, av0.x, qv.x), av0.y, qv.y), av0.z, qv.z), av0.w, qv.w);
            w1 = lre_rank_mac(lre_rank_mac(lre_rank_mac(lre_rank_mac(w1, av1.x, qv.x), av1.y, qv.y), av1.z, qv.z), av1.w, qv.w);
            w2 = lre_rank_mac(lre_rank_mac(lre_rank_mac(lre_rank_mac(w2, av2.x, qv.x), av2.y, qv.y), av2.z, qv.z), av2.w, qv.w);
            w3 = lre_rank_mac(lre_rank_mac(lre_rank_mac(lre_rank_mac(w3, av3.x, qv.x), av3.y, qv.y), av3.z, qv.z), av3.w, qv.w);

            v0 = lre_rank_mac(lre_rank_mac(lre_rank_mac(lre_rank_mac(v0, bv0.x, qv.x), bv0.y, qv.y), bv0.z, qv.z), bv0.w, qv.w);
            v1 = lre_rank_mac(lre_rank_mac(lre_rank_mac(lre_rank_mac(v1, bv1.x, qv.x), bv1.y, qv.y), bv1.z, qv.z), bv1.w, qv.w);
            v2 = lre_rank_mac(lre_rank_mac(lre_rank_mac(lre_rank_mac(v2, bv2.x, qv.x), bv2.y, qv.y), bv2.z, qv.z), bv2.w, qv.w);
            v3 = lre_rank_mac(lre_rank_mac(lre_rank_mac(lre_rank_mac(v3, bv3.x, qv.x), bv3.y, qv.y), bv3.z, qv.z), bv3.w, qv.w);
            k = k + 1;
        }
        gpu_barrier();
        kt = kt + 8;
    }

    let out_base: u32 = (c * 512 + row0 + li * 4) * 24 + lm;
    w_all[out_base + 0]  = w0; v_all[out_base + 0]  = v0;
    w_all[out_base + 24] = w1; v_all[out_base + 24] = v1;
    w_all[out_base + 48] = w2; v_all[out_base + 48] = v2;
    w_all[out_base + 72] = w3; v_all[out_base + 72] = v3;
}

// 4. Low-Rank Reconstruction Z_c = W_c V_c^T (N=512, C=64, r=24).
//    Dispatch: (64 * 8 * 8, 1, 1) = 4,096 workgroups x 256 threads (16x16), each thread computes 4x4 = 16 outputs!
//    Shared memory: s_w[64 * 24] + s_v[64 * 24] = 12 KB total (all r=24 loaded once, zero k-loop!).
fn lre_recon_gpu(
    z_all: Vec4[:],          // [C * 512 * 128] Vec4
    w_all: const f32[:],     // [C * 512 * 24]
    v_all: const f32[:],     // [C * 512 * 24]
) {
    gpu_workgroup(256, 1, 1);
    var s_w: f32[1536] = [0.0; 1536];  // 64 rows x 24
    var s_v: f32[1536] = [0.0; 1536];  // 64 cols x 24

    let wg: u32 = gpu_wg_x();
    let lid: u32 = gpu_lx();
    let c: u32 = wg / 64;
    let rem: u32 = wg - c * 64;
    let ti: u32 = rem / 8;    // 0..7 -> row0 = ti * 64
    let tj: u32 = rem - ti * 8; // 0..7 -> col0 = tj * 64
    let row0: u32 = ti * 64;
    let col0: u32 = tj * 64;

    let wv_base: u32 = c * 512 * 24;
    // Load 1536 floats = 6 x 256 cooperatively
    var p: u32 = 0;
    while p < 6 {
        let idx: u32 = p * 256 + lid;
        s_w[idx] = w_all[wv_base + row0 * 24 + idx];
        s_v[idx] = v_all[wv_base + col0 * 24 + idx];
        p = p + 1;
    }
    gpu_barrier();

    let ty: u32 = lid >> 4;   // 0..15 -> 4 rows: ty*4 + 0..3
    let tx: u32 = lid & 15;   // 0..15 -> 4 cols: tx*4 + 0..3 (1 Vec4!)
    let w0: u32 = (ty * 4 + 0) * 24;
    let w1: u32 = (ty * 4 + 1) * 24;
    let w2: u32 = (ty * 4 + 2) * 24;
    let w3: u32 = (ty * 4 + 3) * 24;
    let v0: u32 = (tx * 4 + 0) * 24;
    let v1: u32 = (tx * 4 + 1) * 24;
    let v2: u32 = (tx * 4 + 2) * 24;
    let v3: u32 = (tx * 4 + 3) * 24;

    var c00: f32 = 0.0; var c01: f32 = 0.0; var c02: f32 = 0.0; var c03: f32 = 0.0;
    var c10: f32 = 0.0; var c11: f32 = 0.0; var c12: f32 = 0.0; var c13: f32 = 0.0;
    var c20: f32 = 0.0; var c21: f32 = 0.0; var c22: f32 = 0.0; var c23: f32 = 0.0;
    var c30: f32 = 0.0; var c31: f32 = 0.0; var c32: f32 = 0.0; var c33: f32 = 0.0;

    var m: u32 = 0;
    while m < 24 {
        let a0: f32 = s_w[w0 + m]; let a1: f32 = s_w[w1 + m];
        let a2: f32 = s_w[w2 + m]; let a3: f32 = s_w[w3 + m];
        let b0: f32 = s_v[v0 + m]; let b1: f32 = s_v[v1 + m];
        let b2: f32 = s_v[v2 + m]; let b3: f32 = s_v[v3 + m];

        c00 = lre_rank_mac(c00, a0, b0); c01 = lre_rank_mac(c01, a0, b1);
        c02 = lre_rank_mac(c02, a0, b2); c03 = lre_rank_mac(c03, a0, b3);
        c10 = lre_rank_mac(c10, a1, b0); c11 = lre_rank_mac(c11, a1, b1);
        c12 = lre_rank_mac(c12, a1, b2); c13 = lre_rank_mac(c13, a1, b3);
        c20 = lre_rank_mac(c20, a2, b0); c21 = lre_rank_mac(c21, a2, b1);
        c22 = lre_rank_mac(c22, a2, b2); c23 = lre_rank_mac(c23, a2, b3);
        c30 = lre_rank_mac(c30, a3, b0); c31 = lre_rank_mac(c31, a3, b1);
        c32 = lre_rank_mac(c32, a3, b2); c33 = lre_rank_mac(c33, a3, b3);
        m = m + 1;
    }

    let z_base: u32 = c * 512 * 128 + (col0 >> 2) + tx;
    z_all[z_base + (row0 + ty * 4 + 0) * 128] = vec4(c00, c01, c02, c03);
    z_all[z_base + (row0 + ty * 4 + 1) * 128] = vec4(c10, c11, c12, c13);
    z_all[z_base + (row0 + ty * 4 + 2) * 128] = vec4(c20, c21, c22, c23);
    z_all[z_base + (row0 + ty * 4 + 3) * 128] = vec4(c30, c31, c32, c33);
}
