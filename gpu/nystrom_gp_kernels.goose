// Idiomatic Goose GPU kernels for AnTT-Verified Nyström-Woodbury Gaussian Process Regression.
// Compiled directly to Vulkan 1.4 SPIR-V via `goose-antt compile-gpu` (zero hand-written GLSL).
// Calls the AnTT-verified functions from examples/nystrom_gp/gp_core.goose directly.
//
// Problem: N = 4096 training points, M = 1024 test points, D = 16, r = 256 inducing landmarks,
// gamma = 0.12, sigma2 = 0.01. Zero host synchronization across all 4 compute shaders.

import gpu_lang;
import gp_core from "../examples/nystrom_gp";

// 1. Compute K_Nr [4096 x 256]: 4096 workgroups x 256 threads (1 thread per landmark j).
fn gp_knr_gpu(
    k_nr: distinct f32[:],
    x_tr: const f32[:],
    zt: const f32[:],
) {
    gpu_workgroup(256, 1, 1);
    var s_x: f32[16] = [0.0; 16];
    let i: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();

    if lx < 16 {
        s_x[lx] = x_tr[i * 16 + lx];
    }
    gpu_barrier();

    if i < 4096 {
        var dist: f32 = 0.0;
        for dim in 0..16 {
            dist = gp_sq_dist_accum(dist, s_x[dim], zt[(dim as u32) * 256 + lx]);
        }
        let z: f32 = 0.12 * dist;
        let zc: f32 = if z > 64.0 { 64.0 } else { z };
        k_nr[i * 256 + lx] = gp_rbf_pade(zc);
    }
}

// 2. Tiled lower-triangle SYRK A = sigma^2 * K_rr + K_Nr^T * K_Nr [256 x 256]
//    fused with RHS b = K_Nr^T y (computed on diagonal tiles by == bx with zero extra K_Nr reads).
//    Dispatch: (16, 16, 1) x 256 threads (each active workgroup computes a 16x16 tile).
fn gp_syrk_gpu(
    a_mat: distinct f32[:],
    b_vec: distinct f32[:],
    k_nr: const f32[:],
    k_rr: const f32[:],
    y_tr: const f32[:],
) {
    gpu_workgroup(256, 1, 1);
    var s_a: f32[272] = [0.0; 272];
    var s_b: f32[272] = [0.0; 272];
    var s_y: f32[16] = [0.0; 16];
    let bx: u32 = gpu_wg_x();
    let by: u32 = gpu_wg_y();
    if by < bx {
        return;
    }
    let tid: u32 = gpu_lx();
    let ly: u32 = tid >> 4;
    let lx: u32 = tid & 15;
    let row: u32 = by * 16 + ly;
    let col: u32 = bx * 16 + lx;

    var acc: f32 = 0.0;
    var b_acc: f32 = 0.0;
    var t0: u32 = 0;
    while t0 < 4096 {
        let a_row: u32 = t0 + ly;
        let a_col: u32 = by * 16 + lx;
        let b_col: u32 = bx * 16 + lx;
        s_a[ly * 17 + lx] = k_nr[a_row * 256 + a_col];
        s_b[ly * 17 + lx] = k_nr[a_row * 256 + b_col];
        if by == bx && ly == 0 {
            s_y[lx] = y_tr[t0 + lx];
        }
        gpu_barrier();

        for k in 0..16 {
            let ku: u32 = k as u32;
            acc = gp_gram_mac(acc, s_a[ku * 17 + ly], s_b[ku * 17 + lx]);
        }
        if by == bx && ly == 0 {
            for k in 0..16 {
                let ku: u32 = k as u32;
                b_acc = b_acc + s_b[ku * 17 + lx] * s_y[ku];
            }
        }
        gpu_barrier();
        t0 = t0 + 16;
    }

    if row == col {
        let sc: f32 = if acc < 0.0 { 0.0 } else if acc > 8192.0 { 8192.0 } else { acc };
        a_mat[row * 256 + col] = gp_ridge_diag(sc, 0.01);
    } else if row > col {
        let v: f32 = acc + 0.01 * k_rr[row * 256 + col];
        a_mat[row * 256 + col] = v;
        a_mat[col * 256 + row] = v;
    }
    if by == bx && ly == 0 {
        b_vec[col] = b_acc;
    }
}

// 3. Parallel 256x256 Column-Major Coalesced Cholesky L L^T = A + Triangular Solve L L^T w = b.
//    Dispatch: (1, 1, 1) x 256 threads (zero host sync).
//    Stores L in column-major layout l_mat[k * 256 + i] so all 256 threads read l_mat
//    with 100% coalesced unit stride across rows i = lx.
fn gp_rhs_chol_gpu(
    l_mat: distinct f32[:],
    w_vec: distinct f32[:],
    b_vec: const f32[:],
    a_mat: const f32[:],
) {
    gpu_workgroup(256, 1, 1);
    var s_b: f32[256] = [0.0; 256];
    var s_z: f32[256] = [0.0; 256];
    var s_row: f32[256] = [0.0; 256];
    var s_diag: f32[2] = [0.0; 2];
    let lx: u32 = gpu_lx();
    let eps: f32 = 1.0 / 1024.0;

    s_b[lx] = b_vec[lx];
    gpu_barrier();

    // Step 1: Parallel column-major coalesced Cholesky L L^T = A (4x unrolled inner k-loop).
    for j in 0..256 {
        let ju: u32 = j as u32;
        if lx < ju {
            s_row[lx] = l_mat[lx * 256 + ju];
        }
        gpu_barrier();

        if lx == ju {
            var sum_sq: f32 = 0.0;
            for k in 0..j {
                let v: f32 = s_row[k as u32];
                sum_sq = sum_sq + v * v;
            }
            let a_jj: f32 = a_mat[ju * 256 + ju];
            let ac: f32 = if a_jj < eps { eps } else if a_jj > 8208.0 { 8208.0 } else { a_jj };
            let sc: f32 = if sum_sq < 0.0 { 0.0 } else if sum_sq > 8192.0 { 8192.0 } else { sum_sq };
            let piv: f32 = gp_chol_diag_safe(ac, sc, eps);
            let ljj: f32 = gpu_sqrt(piv);
            l_mat[ju * 256 + ju] = ljj;
            let inv_l: f32 = 1.0 / ljj;
            s_diag[0] = if inv_l < 0.0 { 0.0 } else if inv_l > 32.0 { 32.0 } else { inv_l };
        }
        gpu_mem_barrier();

        if lx > ju {
            var s0: f32 = 0.0;
            var s1: f32 = 0.0;
            var s2: f32 = 0.0;
            var s3: f32 = 0.0;
            var ku: u32 = 0;
            while ku + 4 <= ju {
                s0 = s0 + l_mat[ku * 256 + lx] * s_row[ku];
                s1 = s1 + l_mat[(ku + 1) * 256 + lx] * s_row[ku + 1];
                s2 = s2 + l_mat[(ku + 2) * 256 + lx] * s_row[ku + 2];
                s3 = s3 + l_mat[(ku + 3) * 256 + lx] * s_row[ku + 3];
                ku = ku + 4;
            }
            var sum_p: f32 = (s0 + s1) + (s2 + s3);
            while ku < ju {
                sum_p = sum_p + l_mat[ku * 256 + lx] * s_row[ku];
                ku = ku + 1;
            }
            let a_ij: f32 = a_mat[ju * 256 + lx];
            let ac: f32 = if a_ij < -8192.0 { -8192.0 } else if a_ij > 8192.0 { 8192.0 } else { a_ij };
            let sc: f32 = if sum_p < -8192.0 { -8192.0 } else if sum_p > 8192.0 { 8192.0 } else { sum_p };
            l_mat[ju * 256 + lx] = gp_chol_offdiag(ac, sc, s_diag[0]);
        }
        gpu_mem_barrier();
    }

    // Step 2: Parallel coalesced forward substitution L z = b.
    for j in 0..256 {
        let ju: u32 = j as u32;
        if lx == ju {
            let zj: f32 = s_b[ju] / l_mat[ju * 256 + ju];
            s_z[ju] = zj;
            s_diag[0] = zj;
        }
        gpu_barrier();
        if lx > ju {
            s_b[lx] = s_b[lx] - l_mat[ju * 256 + lx] * s_diag[0];
        }
        gpu_barrier();
    }

    // Step 3: Parallel backward substitution L^T w = z.
    var j: i32 = 255;
    while j >= 0 {
        let ju: u32 = j as u32;
        if lx == ju {
            let wj: f32 = s_z[ju] / l_mat[ju * 256 + ju];
            w_vec[ju] = wj;
            s_diag[0] = wj;
        }
        gpu_barrier();
        if lx < ju {
            s_z[lx] = s_z[lx] - l_mat[lx * 256 + ju] * s_diag[0];
        }
        gpu_barrier();
        j = j - 1;
    }
}

// 4. Fused test prediction y_hat_* = K_*r * w (1024 workgroups x 256 threads).
fn gp_predict_gpu(
    y_pred: distinct f32[:],
    x_te: const f32[:],
    zt: const f32[:],
    w_vec: const f32[:],
) {
    gpu_workgroup(256, 1, 1);
    var s_x: f32[16] = [0.0; 16];
    var s_red: f32[256] = [0.0; 256];
    let i: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();

    if lx < 16 {
        s_x[lx] = x_te[i * 16 + lx];
    }
    gpu_barrier();

    var val: f32 = 0.0;
    if i < 1024 {
        var dist: f32 = 0.0;
        for dim in 0..16 {
            dist = gp_sq_dist_accum(dist, s_x[dim], zt[(dim as u32) * 256 + lx]);
        }
        let z: f32 = 0.12 * dist;
        let zc: f32 = if z > 64.0 { 64.0 } else { z };
        let kv: f32 = gp_rbf_pade(zc);
        let wj: f32 = w_vec[lx];
        let wc: f32 = if wj < -256.0 { -256.0 } else if wj > 256.0 { 256.0 } else { wj };
        val = gp_pred_mac(0.0, kv, wc);
    }
    s_red[lx] = val;
    gpu_barrier();

    var s: u32 = 128;
    while s > 0 {
        if lx < s {
            s_red[lx] = s_red[lx] + s_red[lx + s];
        }
        gpu_barrier();
        s = s >> 1;
    }

    if lx == 0 && i < 1024 {
        y_pred[i] = s_red[0];
    }
}
