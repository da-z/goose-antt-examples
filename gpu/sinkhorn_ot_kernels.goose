// Idiomatic Goose GPU kernels for AnTT-Verified O(N r) Nystrom-Sinkhorn Optimal Transport.
//
// Type-checked by `goose check` AND transpiled directly to Vulkan 1.4 SPIR-V
// via `goose-antt compile-gpu` using the AnTT-verified `examples/sinkhorn_ot` core
// (`ot_sq_dist3`, `ot_gibbs_pade`, `ot_cost_term`).
// Zero hand-written GLSL.

import gpu_lang;
import ot_core from "../examples/sinkhorn_ot";

// 1. Build 32x32 landmark inverse kernel W^{-1} (via Cholesky) and N x 32 landmark kernels A, B.
//    Dispatch: (16, 1, 1) workgroups x 256 threads (1 WG per batch, N = 1024, r = 32).
fn ot_setup_gpu(
    a_cols: f32[:],          // [16 * 32 * 1024]
    b_cols: f32[:],          // [16 * 32 * 1024]
    l_mats: f32[:],          // [16 * 32 * 32] precomputed W^{-1} per batch
    src_xyz: const Vec4[:],  // [16 * 1024] (x, y, z, 0)
    tgt_xyz: const Vec4[:],  // [16 * 1024] (x, y, z, 0)
) {
    gpu_workgroup(256, 1, 1);
    var s_lm: Vec4[32] = [vec4_splat(0.0); 32];
    var s_l: f32[1024] = [0.0; 1024];
    var s_winv: f32[1024] = [0.0; 1024];

    let b: u32 = gpu_wg_x();
    let lid: u32 = gpu_lx();
    let pt_base: u32 = b * 1024;
    let ab_base: u32 = b * 32 * 1024;
    let l_base: u32 = b * 1024;

    // Sample 32 landmarks (half source, half target)
    if lid < 32 {
        let idx: u32 = lid * 32;
        if (lid & 1) == 0 {
            s_lm[lid] = src_xyz[pt_base + idx];
        } else {
            s_lm[lid] = tgt_xyz[pt_base + idx];
        }
    }
    gpu_barrier();

    // Build 32x32 landmark kernel W + 1e-3 I in s_l (4 entries per thread)
    var p: u32 = 0;
    while p < 4 {
        let e: u32 = lid + p * 256;
        let r_i: u32 = e >> 5;
        let r_j: u32 = e & 31;
        let la: Vec4 = s_lm[r_i];
        let lc: Vec4 = s_lm[r_j];
        let d2: f32 = ot_sq_dist3(la.x - lc.x, la.y - lc.y, la.z - lc.z);
        var kv: f32 = ot_gibbs_pade(d2);
        if r_i == r_j { kv = kv + 1.0e-3; }
        s_l[e] = kv;
        p = p + 1;
    }
    gpu_barrier();

    // Cholesky factorization W = L L^T in thread 0 (32x32 = 5K FLOPs, < 3 us!)
    if lid == 0 {
        var i: u32 = 0;
        while i < 32 {
            var j: u32 = 0;
            while j <= i {
                var sum: f32 = s_l[i * 32 + j];
                var k: u32 = 0;
                while k < j {
                    sum = sum - s_l[i * 32 + k] * s_l[j * 32 + k];
                    k = k + 1;
                }
                if i == j {
                    var d: f32 = sum;
                    if d < 1.0e-9 { d = 1.0e-9; }
                    s_l[i * 32 + j] = gpu_sqrt(d);
                } else {
                    s_l[i * 32 + j] = sum / s_l[j * 32 + j];
                }
                j = j + 1;
            }
            var j2: u32 = i + 1;
            while j2 < 32 {
                s_l[i * 32 + j2] = 0.0;
                j2 = j2 + 1;
            }
            i = i + 1;
        }
    }
    gpu_barrier();

    // Invert L L^T -> W^{-1} in parallel across 32 threads (1 column of W^{-1} per thread!),
    // eliminating 131 serial Cholesky solves inside the 64-iteration Sinkhorn loop!
    if lid < 32 {
        var i: u32 = 0;
        while i < 32 {
            var s: f32 = 0.0;
            if i == lid { s = 1.0; }
            var kk: u32 = 0;
            while kk < i { s = s - s_l[i * 32 + kk] * s_winv[kk * 32 + lid]; kk = kk + 1; }
            s_winv[i * 32 + lid] = s / s_l[i * 32 + i];
            i = i + 1;
        }
        var ii: u32 = 32;
        while ii > 0 {
            ii = ii - 1;
            var s: f32 = s_winv[ii * 32 + lid];
            var kk: u32 = ii + 1;
            while kk < 32 { s = s - s_l[kk * 32 + ii] * s_winv[kk * 32 + lid]; kk = kk + 1; }
            s_winv[ii * 32 + lid] = s / s_l[ii * 32 + ii];
        }
    }
    gpu_barrier();
    var q: u32 = 0;
    while q < 4 {
        let e: u32 = lid + q * 256;
        l_mats[l_base + e] = s_winv[e];
        q = q + 1;
    }

    // Build N x 32 source/target-to-landmark kernels A, B (4 points per thread x 32 landmarks)
    var pp: u32 = 0;
    while pp < 4 {
        let pi: u32 = lid + pp * 256;
        let sp: Vec4 = src_xyz[pt_base + pi];
        let tp: Vec4 = tgt_xyz[pt_base + pi];
        var a: u32 = 0;
        while a < 32 {
            let lm: Vec4 = s_lm[a];
            let ds2: f32 = ot_sq_dist3(sp.x - lm.x, sp.y - lm.y, sp.z - lm.z);
            let dt2: f32 = ot_sq_dist3(tp.x - lm.x, tp.y - lm.y, tp.z - lm.z);
            a_cols[ab_base + a * 1024 + pi] = ot_gibbs_pade(ds2);
            b_cols[ab_base + a * 1024 + pi] = ot_gibbs_pade(dt2);
            a = a + 1;
        }
        pp = pp + 1;
    }
}

// 2. Fused 64-iteration O(N r) Nystrom-Sinkhorn + exact O(N r) Wasserstein-2 cost in ONE dispatch!
//    Dispatch: (16, 1, 1) workgroups x 256 threads (all u, v, L, tv, cv live in 14 KB SMEM!).
fn ot_sinkhorn_gpu(
    w2_out: f32[:],          // [16] Wasserstein-2 cost per batch
    a_cols: const f32[:],    // [16 * 32 * 1024]
    b_cols: const f32[:],    // [16 * 32 * 1024]
    l_mats: const f32[:],    // [16 * 32 * 32]
    src_xyz: const Vec4[:],  // [16 * 1024]
    tgt_xyz: const Vec4[:],  // [16 * 1024]
) {
    gpu_workgroup(256, 1, 1);
    var s_l: f32[1024] = [0.0; 1024];
    var s_u: f32[1024] = [0.0; 1024];
    var s_v: f32[1024] = [0.0; 1024];
    var s_tv: f32[32] = [0.0; 32];
    var s_cv: f32[32] = [0.0; 32];
    var s_red: f32[256] = [0.0; 256];

    let b: u32 = gpu_wg_x();
    let lid: u32 = gpu_lx();
    let pt_base: u32 = b * 1024;
    let ab_base: u32 = b * 32 * 1024;
    let l_base: u32 = b * 1024;
    let marg: f32 = 1.0 / 1024.0;

    // Load L and initialize u, v = 1/1024 in SMEM
    var p: u32 = 0;
    while p < 4 {
        let idx: u32 = lid + p * 256;
        s_l[idx] = l_mats[l_base + idx];
        s_u[idx] = marg;
        s_v[idx] = marg;
        p = p + 1;
    }
    gpu_barrier();

    // 64 Nystrom-Sinkhorn iterations in SMEM + L2 (using precomputed W^{-1} in s_l!)
    var it: u32 = 0;
    while it < 64 {
        // --- Half-step 1: tv = B^T v (32 ranks, 8 threads per rank, coalesced stride-8!) ---
        let rank_id: u32 = lid >> 3;   // 0..31
        let sub_id: u32 = lid & 7;     // 0..7
        var psum: f32 = 0.0;
        let b_col_off: u32 = ab_base + rank_id * 1024;
        var k: u32 = sub_id;
        while k < 1024 {
            psum = psum + b_cols[b_col_off + k] * s_v[k];
            k = k + 8;
        }
        s_red[lid] = psum;
        gpu_barrier();
        if sub_id == 0 {
            let base8: u32 = rank_id * 8;
            s_tv[rank_id] = (s_red[base8] + s_red[base8 + 1] + s_red[base8 + 2] + s_red[base8 + 3])
                          + (s_red[base8 + 4] + s_red[base8 + 5] + s_red[base8 + 6] + s_red[base8 + 7]);
        }
        gpu_barrier();

        // Parallel 32-thread matvec: cv = W^{-1} * tv (zero serial loops, zero divisions!)
        if lid < 32 {
            var s: f32 = 0.0;
            let row_off: u32 = lid * 32;
            var kk: u32 = 0;
            while kk < 32 {
                s = s + s_l[row_off + kk] * s_tv[kk];
                kk = kk + 1;
            }
            s_cv[lid] = s;
        }
        gpu_barrier();

        // u = marg / (A * cv) (4 points per thread)
        var q: u32 = 0;
        while q < 4 {
            let pi: u32 = lid + q * 256;
            var acc: f32 = 0.0;
            var a: u32 = 0;
            while a < 32 {
                acc = acc + a_cols[ab_base + a * 1024 + pi] * s_cv[a];
                a = a + 1;
            }
            if acc < 1.0e-9 { acc = 1.0e-9; }
            s_u[pi] = marg / acc;
            q = q + 1;
        }
        gpu_barrier();

        // --- Half-step 2: tv = A^T u ---
        var psum2: f32 = 0.0;
        let a_col_off: u32 = ab_base + rank_id * 1024;
        var k2: u32 = sub_id;
        while k2 < 1024 {
            psum2 = psum2 + a_cols[a_col_off + k2] * s_u[k2];
            k2 = k2 + 8;
        }
        s_red[lid] = psum2;
        gpu_barrier();
        if sub_id == 0 {
            let base8: u32 = rank_id * 8;
            s_tv[rank_id] = (s_red[base8] + s_red[base8 + 1] + s_red[base8 + 2] + s_red[base8 + 3])
                          + (s_red[base8 + 4] + s_red[base8 + 5] + s_red[base8 + 6] + s_red[base8 + 7]);
        }
        gpu_barrier();

        if lid < 32 {
            var s: f32 = 0.0;
            let row_off: u32 = lid * 32;
            var kk: u32 = 0;
            while kk < 32 {
                s = s + s_l[row_off + kk] * s_tv[kk];
                kk = kk + 1;
            }
            s_cv[lid] = s;
        }
        gpu_barrier();

        // v = marg / (B * cv)
        var q2: u32 = 0;
        while q2 < 4 {
            let pi: u32 = lid + q2 * 256;
            var acc: f32 = 0.0;
            var a: u32 = 0;
            while a < 32 {
                acc = acc + b_cols[ab_base + a * 1024 + pi] * s_cv[a];
                a = a + 1;
            }
            if acc < 1.0e-9 { acc = 1.0e-9; }
            s_v[pi] = marg / acc;
            q2 = q2 + 1;
        }
        gpu_barrier();

        it = it + 1;
    }

    // Exact O(N r) Wasserstein-2 cost: sum_i marg*(||x_i||^2 + ||y_i||^2) - 2 sum_d (u*x_d)^T A W^{-1} B^T (v*y_d)
    var loc_csq: f32 = 0.0;
    var q3: u32 = 0;
    while q3 < 4 {
        let pi: u32 = lid + q3 * 256;
        let sp: Vec4 = src_xyz[pt_base + pi];
        let tp: Vec4 = tgt_xyz[pt_base + pi];
        loc_csq = loc_csq + ot_cost_term(marg, ot_sq_dist3(sp.x, sp.y, sp.z))
                          + ot_cost_term(marg, ot_sq_dist3(tp.x, tp.y, tp.z));
        q3 = q3 + 1;
    }

    var loc_cross: f32 = 0.0;
    var dim: u32 = 0;
    while dim < 3 {
        let rank_id: u32 = lid >> 3;
        let sub_id: u32 = lid & 7;
        let b_col_off: u32 = ab_base + rank_id * 1024;
        var psum: f32 = 0.0;
        var k: u32 = sub_id;
        while k < 1024 {
            let tp: Vec4 = tgt_xyz[pt_base + k];
            let tc: f32 = if dim == 0 { tp.x } else if dim == 1 { tp.y } else { tp.z };
            psum = psum + b_cols[b_col_off + k] * (s_v[k] * tc);
            k = k + 8;
        }
        s_red[lid] = psum;
        gpu_barrier();
        if sub_id == 0 {
            let base8: u32 = rank_id * 8;
            s_tv[rank_id] = (s_red[base8] + s_red[base8 + 1] + s_red[base8 + 2] + s_red[base8 + 3])
                          + (s_red[base8 + 4] + s_red[base8 + 5] + s_red[base8 + 6] + s_red[base8 + 7]);
        }
        gpu_barrier();
        if lid < 32 {
            var s: f32 = 0.0;
            let row_off: u32 = lid * 32;
            var kk: u32 = 0;
            while kk < 32 {
                s = s + s_l[row_off + kk] * s_tv[kk];
                kk = kk + 1;
            }
            s_cv[lid] = s;
        }
        gpu_barrier();
        var q4: u32 = 0;
        while q4 < 4 {
            let pi: u32 = lid + q4 * 256;
            let sp: Vec4 = src_xyz[pt_base + pi];
            let sc: f32 = if dim == 0 { sp.x } else if dim == 1 { sp.y } else { sp.z };
            var acc: f32 = 0.0;
            var a: u32 = 0;
            while a < 32 {
                acc = acc + a_cols[ab_base + a * 1024 + pi] * s_cv[a];
                a = a + 1;
            }
            loc_cross = loc_cross + (s_u[pi] * sc) * acc;
            q4 = q4 + 1;
        }
        gpu_barrier();
        dim = dim + 1;
    }

    s_red[lid] = loc_csq - 2.0 * loc_cross;
    gpu_barrier();
    var st: u32 = 128;
    while st > 0 {
        if lid < st { s_red[lid] = s_red[lid] + s_red[lid + st]; }
        gpu_barrier();
        st = st >> 1;
    }
    if lid == 0 { w2_out[b] = s_red[0]; }
}
