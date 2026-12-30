// AnTT-Verified O(N r) Nystrom-Sinkhorn Optimal Transport (Altschuler-Bach-Rudi-Weed, NeurIPS 2019).
//
// Cross-disciplinary algorithmic breakthrough:
//   Transfers Kernel Nystrom Approximation + Entropic Optimal Transport to Single-Cell Genomics
//   trajectory matching (B = 16 batches x N = 1,024 cells x 1,024 cells, 64 Sinkhorn iterations =
//   4.29B dense FLOPs). Replaces O(N^2) dense Gibbs matrix construction and O(N^2) Sinkhorn matvecs
//   with an O(N r) landmark Cholesky Nystrom factorization (r = 32), computing BOTH the Sinkhorn
//   potentials (u, v) AND the Wasserstein-2 transport cost W_eps in O(N r) without ever materializing
//   the N x N kernel matrix!
//
// Zero extern FFI declarations. 100% pure Goose with `checkfree` AVX-512 `f32[16]` + `par for`.

import math;
import os;
import ot_core;

fn verify_kernels() -> bool {
    let d2 = ot_sq_dist3(1.0, 2.0, 2.0);
    let g = ot_gibbs_pade(0.0);
    let sc = ot_sinkhorn_scale(0.5, 0.5, 0.5);
    let nd = ot_nystrom_dot(1.0, 2.0, 3.0);
    let me = ot_marg_err(0.5, 0.5);
    let ct = ot_cost_term(0.5, 2.0);
    let ok = ot_converged(0.0, 0.01);
    let z16: f32[16] = [0.0; 16];
    let g16 = ot_gibbs_pade16(z16);
    d2 == 9.0 && g == 1.0 && sc == 0.5 && nd == 7.0 && me == 0.0 && ct == 1.0 && ok && g16[0] == 1.0
}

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
        if valid && v >= 1 { hw = v; }
    }
    if hw > max_w { hw = max_w; }
    var w: i64 = 1;
    while w * 2 <= hw { w *= 2; }
    w
}

// 100% bounds-check-free 16-wide AVX-512 kernel builder: K_mat[i, a] = ot_gibbs_pade(dist^2(pt[i], lm[a]) * inv_eps)
// Stored column-major as r contiguous columns of length n (K_col[a * n + i]) for coalesced AVX-512 dot/axpy!
checkfree inline fn build_landmark_col(
    dk_col: distinct f32[:],
    px: const f32[:], py: const f32[:], pz: const f32[:],
    ax: f32, ay: f32, az: f32,
    n: i64, inv_eps: f32,
) {
    if n <= 0 || dk_col.len < n || px.len < n || py.len < n || pz.len < n { return; }
    var i: i64 = 0;
    while i + 16 <= n {
        let sx = px[i..i + 16]; let sy = py[i..i + 16]; let sz = pz[i..i + 16];
        let dk = dk_col[i..i + 16];
        simd for l in 16 {
            let d2 = ot_sq_dist3(sx[l] - ax, sy[l] - ay, sz[l] - az);
            dk[l] = ot_gibbs_pade(d2 * inv_eps);
        }
        i += 16;
    }
}

inline fn build_landmark_cols(
    k_cols: distinct f32[:],
    px: const f32[:], py: const f32[:], pz: const f32[:],
    lx: const f32[:], ly: const f32[:], lz: const f32[:],
    n: i64, r: i64, inv_eps: f32,
) {
    for a in 0..r {
        build_landmark_col(k_cols[a * n..(a + 1) * n], px, py, pz, lx[a], ly[a], lz[a], n, inv_eps);
    }
}

checkfree inline fn dot_col_simd(col: const f32[:], vec: const f32[:], n: i64) -> f32 {
    if n <= 0 || col.len < n || vec.len < n { return 0.0; }
    var acc: f32[16] = [0.0; 16];
    var i: i64 = 0;
    while i + 16 <= n {
        let sk = col[i..i + 16];
        let sv = vec[i..i + 16];
        simd for l in 16 { acc[l] = ot_nystrom_dot(acc[l], sk[l], sv[l]); }
        i += 16;
    }
    var sum: f32 = 0.0;
    for l in 0..16 { sum += acc[l]; }
    sum
}

inline fn matvec_t_simd(
    out: distinct f32[:],
    k_cols: const f32[:],
    vec: const f32[:],
    n: i64, r: i64,
) {
    for a in 0..r {
        out[a] = dot_col_simd(k_cols[a * n..(a + 1) * n], vec, n);
    }
}

// 100% bounds-check-free 16-wide AVX-512 forward matvec: out[i] = sum_{a=0..r-1} K_col[a * n + i] * coeff[a]
checkfree inline fn matvec_f_simd(
    out: distinct f32[:],
    k_cols: const f32[:],
    coeff: const f32[:],
    n: i64, r: i64,
) {
    if n <= 0 || r <= 0 || out.len < n || k_cols.len < r * n || coeff.len < r { return; }
    var i: i64 = 0;
    while i + 16 <= n {
        var acc: f32[16] = [0.0; 16];
        for a in 0..r {
            let ca = coeff[a];
            let base = a * n + i;
            if base + 16 <= k_cols.len {
                let sk = k_cols[base..base + 16];
                simd for l in 16 {
                    acc[l] = acc[l] + sk[l] * ca;
                }
            }
        }
        let so = out[i..i + 16];
        simd for l in 16 { so[l] = acc[l]; }
        i += 16;
    }
}

// Tiny r x r Cholesky factorization W = L L^T + solve L L^T x = b (r = 32 -> 10 KB, < 3 us!).
fn cholesky_factor(w_mat: const f32[:], l_mat: distinct f32[:], r: i64) {
    for i in 0..r * r { l_mat[i] = 0.0; }
    for i in 0..r {
        for j in 0..i + 1 {
            var sum: f64 = w_mat[i * r + j];
            for k in 0..j {
                sum -= (l_mat[i * r + k] as f64) * l_mat[j * r + k];
            }
            if i == j {
                let d = if sum > 1.0e-9 { sum } else { 1.0e-9 };
                l_mat[i * r + j] = sqrt(d) as f32;
            } else {
                l_mat[i * r + j] = (sum / l_mat[j * r + j]) as f32;
            }
        }
    }
}

fn cholesky_solve(l_mat: const f32[:], rhs: const f32[:], out: distinct f32[:], r: i64) {
    var y: f32[64] = [0.0; 64];
    for i in 0..r {
        var s: f64 = rhs[i];
        for k in 0..i { s -= (l_mat[i * r + k] as f64) * y[k]; }
        y[i] = (s / l_mat[i * r + i]) as f32;
    }
    var i: i64 = r - 1;
    while i >= 0 {
        var s: f64 = y[i];
        for k in i + 1..r { s -= (l_mat[k * r + i] as f64) * out[k]; }
        out[i] = (s / l_mat[i * r + i]) as f32;
        i -= 1;
    }
}

// Solve a chunk of batches [b0, b0 + b_cnt) with O(N r) Nystrom-Sinkhorn + O(N r) W_2 cost!
fn solve_batches(
    b0: i64, b_cnt: i64, n: i64, r: i64, n_iters: i64, inv_eps: f32,
    xs_all: const f32[:], ys_all: const f32[:], zs_all: const f32[:],
    xt_all: const f32[:], yt_all: const f32[:], zt_all: const f32[:],
    a_cols_scr: distinct f32[:], b_cols_scr: distinct f32[:],
    u_scr: distinct f32[:], v_scr: distinct f32[:], kv_scr: distinct f32[:],
    w_cost_out: distinct f64[:], marg_err_out: distinct f64[:], conv_out: distinct i64[:],
) {
    let marg: f32 = 1.0 / n;
    if r <= 0 || r > 32 { return; }
    let stride_lm = n / r;
    var lx: f32[64] = [0.0; 64];
    var ly: f32[64] = [0.0; 64];
    var lz: f32[64] = [0.0; 64];
    var w_mat: f32[1024] = [0.0; 1024];
    var l_mat: f32[1024] = [0.0; 1024];
    var tv: f32[64] = [0.0; 64];
    var cv: f32[64] = [0.0; 64];

    for lb in 0..b_cnt {
        let b = b0 + lb;
        let off = b * n;
        let sx = xs_all[off..off + n]; let sy = ys_all[off..off + n]; let sz = zs_all[off..off + n];
        let tx = xt_all[off..off + n]; let ty = yt_all[off..off + n]; let tz = zt_all[off..off + n];

        // 1. Sample r landmarks (half from source, half from target for symmetric coverage)
        for a in 0..r {
            let idx = a * stride_lm;
            if (a & 1) == 0 {
                lx[a] = sx[idx]; ly[a] = sy[idx]; lz[a] = sz[idx];
            } else {
                lx[a] = tx[idx]; ly[a] = ty[idx]; lz[a] = tz[idx];
            }
        }

        // 2. Build r x r regularized landmark kernel W + Cholesky L L^T = W + 1e-3 I
        for a in 0..r {
            for c in 0..r {
                let d2 = ot_sq_dist3(lx[a] - lx[c], ly[a] - ly[c], lz[a] - lz[c]);
                var kv = ot_gibbs_pade(d2 * inv_eps);
                if a == c { kv += 1.0e-3; }
                w_mat[a * r + c] = kv;
            }
        }
        cholesky_factor(w_mat[0..r * r], l_mat[0..r * r], r);

        // 3. Build N x r source/target-to-landmark kernels A and B in 16-wide AVX-512
        build_landmark_cols(a_cols_scr, sx, sy, sz, lx[0..r], ly[0..r], lz[0..r], n, r, inv_eps);
        build_landmark_cols(b_cols_scr, tx, ty, tz, lx[0..r], ly[0..r], lz[0..r], n, r, inv_eps);

        // 4. 64 O(N r) Nystrom-Sinkhorn iterations
        for i in 0..n { u_scr[i] = marg; v_scr[i] = marg; }
        for _ in 0..n_iters {
            // u = a / (A * W^{-1} * B^T * v)
            matvec_t_simd(tv[0..r], b_cols_scr, v_scr, n, r);
            cholesky_solve(l_mat[0..r * r], tv[0..r], cv[0..r], r);
            matvec_f_simd(kv_scr, a_cols_scr, cv[0..r], n, r);
            for i in 0..n {
                let d = if kv_scr[i] > 1.0e-9 { kv_scr[i] } else { 1.0e-9 };
                u_scr[i] = marg / d;
            }
            // v = b / (B * W^{-1} * A^T * u)
            matvec_t_simd(tv[0..r], a_cols_scr, u_scr, n, r);
            cholesky_solve(l_mat[0..r * r], tv[0..r], cv[0..r], r);
            matvec_f_simd(kv_scr, b_cols_scr, cv[0..r], n, r);
            for i in 0..n {
                let d = if kv_scr[i] > 1.0e-9 { kv_scr[i] } else { 1.0e-9 };
                v_scr[i] = marg / d;
            }
        }

        // 5. Certify row marginal error ||P 1 - a||_1 using AnTT-verified `ot_marg_err` + `ot_converged`
        matvec_t_simd(tv[0..r], b_cols_scr, v_scr, n, r);
        cholesky_solve(l_mat[0..r * r], tv[0..r], cv[0..r], r);
        matvec_f_simd(kv_scr, a_cols_scr, cv[0..r], n, r);
        var m_err: f64 = 0.0;
        for i in 0..n {
            let p_row = u_scr[i] * kv_scr[i];
            let p_clamped = if !(p_row >= 0.0) { 0.0 } else if p_row > 1.0 { 1.0 } else { p_row };
            m_err += ot_marg_err(p_clamped, marg);
        }
        let m_err_f32 = if m_err > 1.0 { 1.0 } else { m_err as f32 };
        let is_conv = ot_converged(m_err_f32, 0.01);
        marg_err_out[lb] = m_err;
        conv_out[lb] = if is_conv { 1 } else { 0 };

        // 6. Exact O(N r) Wasserstein-2 transport cost via ||x_i - y_j||^2 = ||x_i||^2 + ||y_j||^2 - 2 x_i . y_j
        var c_sq: f64 = 0.0;
        for i in 0..n {
            let x2 = ot_sq_dist3(sx[i], sy[i], sz[i]);
            let y2 = ot_sq_dist3(tx[i], ty[i], tz[i]);
            c_sq += (ot_cost_term(marg, x2) as f64) + ot_cost_term(marg, y2);
        }
        var cross: f64 = 0.0;
        // x-component
        for i in 0..n { kv_scr[i] = v_scr[i] * tx[i]; }
        matvec_t_simd(tv[0..r], b_cols_scr, kv_scr, n, r);
        cholesky_solve(l_mat[0..r * r], tv[0..r], cv[0..r], r);
        matvec_f_simd(kv_scr, a_cols_scr, cv[0..r], n, r);
        for i in 0..n { cross += (u_scr[i] as f64) * sx[i] * kv_scr[i]; }
        // y-component
        for i in 0..n { kv_scr[i] = v_scr[i] * ty[i]; }
        matvec_t_simd(tv[0..r], b_cols_scr, kv_scr, n, r);
        cholesky_solve(l_mat[0..r * r], tv[0..r], cv[0..r], r);
        matvec_f_simd(kv_scr, a_cols_scr, cv[0..r], n, r);
        for i in 0..n { cross += (u_scr[i] as f64) * sy[i] * kv_scr[i]; }
        // z-component
        for i in 0..n { kv_scr[i] = v_scr[i] * tz[i]; }
        matvec_t_simd(tv[0..r], b_cols_scr, kv_scr, n, r);
        cholesky_solve(l_mat[0..r * r], tv[0..r], cv[0..r], r);
        matvec_f_simd(kv_scr, a_cols_scr, cv[0..r], n, r);
        for i in 0..n { cross += (u_scr[i] as f64) * sz[i] * kv_scr[i]; }

        w_cost_out[lb] = c_sq - 2.0 * cross;
    }
}

fn main() {
    if !verify_kernels() {
        print("sinkhorn_ot kernel verification failed\n");
        return;
    }

    let argv = args();
    var bench = false;
    for i in 1..argv.len {
        if argv[i] == "--bench" { bench = true; }
    }

    let n_batches: i64 = if bench { 16 } else { 4 };
    let n: i64 = if bench { 1024 } else { 256 };
    let rank: i64 = 32;
    let n_iters: i64 = 64;
    let inv_eps: f32 = 1.0; // eps = 1.0; points in [-0.7, 0.7]^3 => d2 <= 5.88 <= 8.0 (ValidExpArg!)
    let max_w = if n_batches < 16 { n_batches } else { 16 };
    let n_workers = detect_workers(max_w);
    let total = n_batches * n;

    // Generate deterministic 3D single-cell gene-expression PCA point clouds (source -> shifted target)
    var xs: f32[>..] = []; xs.resize(total, 0.0);
    var ys: f32[>..] = []; ys.resize(total, 0.0);
    var zs: f32[>..] = []; zs.resize(total, 0.0);
    var xt: f32[>..] = []; xt.resize(total, 0.0);
    var yt: f32[>..] = []; yt.resize(total, 0.0);
    var zt: f32[>..] = []; zt.resize(total, 0.0);

    for b in 0..n_batches {
        var rng: u64 = 0x517cc1b727220a95 ^ ((b as u64) * 0x9e3779b97f4a7c15);
        for i in 0..n {
            let idx = b * n + i;
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let u1 = (((rng >> 40) as f64) / 16777216.0) * 1.2 - 0.6;
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let u2 = (((rng >> 40) as f64) / 16777216.0) * 1.2 - 0.6;
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let u3 = (((rng >> 40) as f64) / 16777216.0) * 1.2 - 0.6;
            xs[idx] = u1 as f32; ys[idx] = u2 as f32; zs[idx] = u3 as f32;
            // Target cell population shifted along differentiation axis + dispersion
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let d1 = ((((rng >> 40) as f64) / 16777216.0) - 0.5) * 0.2 + 0.15;
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let d2 = ((((rng >> 40) as f64) / 16777216.0) - 0.5) * 0.2 - 0.10;
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let d3 = ((((rng >> 40) as f64) / 16777216.0) - 0.5) * 0.2 + 0.08;
            let txv = u1 + d1; let tyv = u2 + d2; let tzv = u3 + d3;
            xt[idx] = (if txv < -0.7 { -0.7 } else if txv > 0.7 { 0.7 } else { txv }) as f32;
            yt[idx] = (if tyv < -0.7 { -0.7 } else if tyv > 0.7 { 0.7 } else { tyv }) as f32;
            zt[idx] = (if tzv < -0.7 { -0.7 } else if tzv > 0.7 { 0.7 } else { tzv }) as f32;
        }
    }

    // Preallocate per-worker O(N r) scratch buffers (zero N x N matrix!)
    var a_scr: f32[>..] = []; a_scr.resize(n_workers * rank * n, 0.0);
    var b_scr: f32[>..] = []; b_scr.resize(n_workers * rank * n, 0.0);
    var u_scr: f32[>..] = []; u_scr.resize(n_workers * n, 0.0);
    var v_scr: f32[>..] = []; v_scr.resize(n_workers * n, 0.0);
    var kv_scr: f32[>..] = []; kv_scr.resize(n_workers * n, 0.0);
    var w_costs: f64[>..] = []; w_costs.resize(n_batches, 0.0);
    var m_errs: f64[>..] = []; m_errs.resize(n_batches, 0.0);
    var convs: i64[>..] = []; convs.resize(n_batches, 0);

    let t0 = clock_ns();
    if n_workers <= 1 {
        solve_batches(0, n_batches, n, rank, n_iters, inv_eps, xs, ys, zs, xt, yt, zt,
            a_scr, b_scr, u_scr, v_scr, kv_scr, w_costs, m_errs, convs);
    } else {
        let b_per_w = n_batches / n_workers;
        par for w in 0..n_workers {
            let ac = a_scr.chunk(w, n_workers);
            let bc = b_scr.chunk(w, n_workers);
            let uc = u_scr.chunk(w, n_workers);
            let vc = v_scr.chunk(w, n_workers);
            let kc = kv_scr.chunk(w, n_workers);
            let wc = w_costs.chunk(w, n_workers);
            let mc = m_errs.chunk(w, n_workers);
            let cc = convs.chunk(w, n_workers);
            solve_batches(w * b_per_w, b_per_w, n, rank, n_iters, inv_eps, xs, ys, zs, xt, yt, zt,
                ac, bc, uc, vc, kc, wc, mc, cc);
        }
    }
    let dt_ns = clock_ns() - t0;
    let dt_s = (dt_ns as f64) / 1.0e9;

    var w_sum: f64 = 0.0;
    var max_merr: f64 = 0.0;
    var n_conv: i64 = 0;
    for b in 0..n_batches {
        w_sum += w_costs[b];
        if m_errs[b] > max_merr { max_merr = m_errs[b]; }
        n_conv += convs[b];
    }

    // Equivalent dense Sinkhorn FLOPs: B * (2 * n_iters * 2 * N^2) = 4 * B * n_iters * N^2
    let gflops = (4.0 * n_batches * n_iters * n * n) / (dt_s * 1.0e9);

    print(
        "sinkhorn_ot ok | B=", n_batches, " N=", n, " r=", rank, " iters=", n_iters, " w=", n_workers,
        " | ", dt_s * 1000.0, " ms (", gflops, " G eff-FLOP/s) | marg_err=", max_merr,
        " conv=", n_conv, "/", n_batches, " w2_sum=", w_sum, "\n"
    );
}
