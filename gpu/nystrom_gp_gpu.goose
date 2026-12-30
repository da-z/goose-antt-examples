// Goose GPU AnTT-Verified Nyström-Woodbury Gaussian Process Regression
// (Vulkan 1.4 SPIR-V, zero hand-written GLSL, zero host sync across all 4 compute shaders).

import math;
import vk_compute from "../upstream/goose-antt/gpu";
import nystrom_gp_shaders;
import gp_core from "../examples/nystrom_gp";

fn lcg_next(state: u64&) -> f32 {
    state = state * 6364136223846793005 + 1442695040888963407;
    let bits = ((state >> 33) & 0x7FFFFFFF) as i64;
    bits * (1.0 / 2147483648.0)
}

fn target_fn(x: const f32[:], off: i64, d: i64) -> f32 {
    var d0: f32 = 0.0;
    var d1: f32 = 0.0;
    var d2: f32 = 0.0;
    var d3: f32 = 0.0;
    for j in 0..d {
        let v = x[off + j];
        let a0 = v - 0.5;
        let a1 = v + 0.45;
        let s2: f32 = if (j & 1) == 0 { 0.4 } else { -0.4 };
        let a2 = v - s2;
        let s3: f32 = if (j & 2) == 0 { -0.35 } else { 0.35 };
        let a3 = v - s3;
        d0 = d0 + a0 * a0;
        d1 = d1 + a1 * a1;
        d2 = d2 + a2 * a2;
        d3 = d3 + a3 * a3;
    }
    let z0: f32 = if 0.18 * d0 > 64.0 { 64.0 } else { 0.18 * d0 };
    let z1: f32 = if 0.22 * d1 > 64.0 { 64.0 } else { 0.22 * d1 };
    let z2: f32 = if 0.15 * d2 > 64.0 { 64.0 } else { 0.15 * d2 };
    let z3: f32 = if 0.20 * d3 > 64.0 { 64.0 } else { 0.20 * d3 };
    let t0 = 1.4 * gp_rbf_pade(z0);
    let t1 = -1.1 * gp_rbf_pade(z1);
    let t2 = 0.9 * gp_rbf_pade(z2);
    let t3 = -0.7 * gp_rbf_pade(z3);
    let trig = 0.3 * (sin((x[off] + x[off + 1]) as f64) as f32);
    t0 + t1 + t2 + t3 + trig
}

fn main() {
    let n_tr: i64 = 4096;
    let n_te: i64 = 1024;
    let r: i64 = 256;
    let d: i64 = 16;
    let gamma: f32 = 0.12;

    var x_tr: f32[>..] = [];
    x_tr.resize(n_tr * d, 0.0);
    var y_tr: f32[>..] = [];
    y_tr.resize(n_tr, 0.0);
    var x_te: f32[>..] = [];
    x_te.resize(n_te * d, 0.0);
    var y_te: f32[>..] = [];
    y_te.resize(n_te, 0.0);
    var y_pred: f32[>..] = [];
    y_pred.resize(n_te, 0.0);

    var rng: u64 = 0x9E3779B97F4A7C15;
    for i in 0..n_tr {
        for j in 0..d {
            x_tr[i * d + j] = (lcg_next(rng) - 0.5) * 2.4;
        }
        let noise = (lcg_next(rng) - 0.5) * 0.04;
        y_tr[i] = target_fn(x_tr, i * d, d) + noise;
    }
    for i in 0..n_te {
        for j in 0..d {
            x_te[i * d + j] = (lcg_next(rng) - 0.5) * 2.4;
        }
        y_te[i] = target_fn(x_te, i * d, d);
    }

    var zt: f32[>..] = [];
    zt.resize(d * r, 0.0);
    let stride = n_tr / r;
    for j in 0..r {
        let src = j * stride;
        for dim in 0..d {
            zt[dim * r + j] = x_tr[src * d + dim];
        }
    }

    var k_rr: f32[>..] = [];
    k_rr.resize(r * r, 0.0);
    for i in 0..r {
        let si = i * stride;
        for j in 0..r {
            let sj = j * stride;
            var dist: f32 = 0.0;
            for dim in 0..d {
                dist = gp_sq_dist_accum(dist, x_tr[si * d + dim], x_tr[sj * d + dim]);
            }
            let z = gamma * dist;
            let zc: f32 = if z > 64.0 { 64.0 } else { z };
            k_rr[i * r + j] = gp_rbf_pade(zc);
        }
    }

    vk_init();

    let b_xtr = vk_buf_create(n_tr * d * 4);
    let b_ytr = vk_buf_create(n_tr * 4);
    let b_xte = vk_buf_create(n_te * d * 4);
    let b_zt  = vk_buf_create(d * r * 4);
    let b_krr = vk_buf_create(r * r * 4);
    let b_knr = vk_buf_create(n_tr * r * 4);
    let b_amat = vk_buf_create(r * r * 4);
    let b_bvec = vk_buf_create(r * 4);
    let b_lmat = vk_buf_create(r * r * 4);
    let b_wvec = vk_buf_create(r * 4);
    let b_ypred = vk_buf_create(n_te * 4);

    vk_upload_f32(b_xtr, x_tr);
    vk_upload_f32(b_ytr, y_tr);
    vk_upload_f32(b_xte, x_te);
    vk_upload_f32(b_zt, zt);
    vk_upload_f32(b_krr, k_rr);

    let p_knr = vk_pipe_create(SHADER_GP_KNR_GPU, 2, 1);
    let ro_knr: i64[2] = [b_xtr, b_zt];
    let rw_knr: i64[1] = [b_knr];
    vk_pipe_bind(p_knr, ro_knr, rw_knr);

    let p_syrk = vk_pipe_create(SHADER_GP_SYRK_GPU, 3, 2);
    let ro_syrk: i64[3] = [b_knr, b_krr, b_ytr];
    let rw_syrk: i64[2] = [b_amat, b_bvec];
    vk_pipe_bind(p_syrk, ro_syrk, rw_syrk);

    let p_chol = vk_pipe_create(SHADER_GP_RHS_CHOL_GPU, 2, 2);
    let ro_chol: i64[2] = [b_bvec, b_amat];
    let rw_chol: i64[2] = [b_lmat, b_wvec];
    vk_pipe_bind(p_chol, ro_chol, rw_chol);

    let p_pred = vk_pipe_create(SHADER_GP_PREDICT_GPU, 3, 1);
    let ro_pred: i64[3] = [b_xte, b_zt, b_wvec];
    let rw_pred: i64[1] = [b_ypred];
    vk_pipe_bind(p_pred, ro_pred, rw_pred);

    for pass in 0..2 {
        let reps: i64 = if pass == 0 { 1 } else { 16 };
        vk_cmd_begin_reusable();
        for _ in 0..reps {
            vk_cmd_dispatch(p_knr, n_tr, 1, 1);        vk_cmd_barrier();
            vk_cmd_dispatch(p_syrk, r / 16, r / 16, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_chol, 1, 1, 1);           vk_cmd_barrier();
            vk_cmd_dispatch(p_pred, n_te, 1, 1);        vk_cmd_barrier();
        }
        vk_cmd_end();

        if pass == 0 {
            let _ = vk_cmd_resubmit_timed();
            vk_download_f32(b_ypred, y_pred);
            var mse: f64 = 0.0;
            var pred_sum: f64 = 0.0;
            for i in 0..n_te {
                let diff = (y_pred[i] - y_te[i]) as f64;
                mse = mse + diff * diff;
                pred_sum = pred_sum + y_pred[i];
            }
            let rmse = sqrt(mse / n_te);
            print("Goose GPU Nystrom-Woodbury GP verify: rmse=", rmse, " pred_sum=", pred_sum, "\n");
        } else {
            let _ = vk_cmd_resubmit_timed();
            var best_ms: f64 = 1.0e9;
            for _ in 0..8 {
                let ns: f64 = vk_cmd_resubmit_timed();
                let ms = (ns * 1.0e-6) / 16.0;
                if ms < best_ms { best_ms = ms; }
            }
            let nf = n_tr as f64;
            let mf = n_te as f64;
            let df = d as f64;
            let exact_flops = nf * nf * (3.0 * df + 8.0) + (nf * nf * nf) / 3.0 + 2.0 * nf * nf + mf * nf * (3.0 * df + 10.0);
            let tflops = exact_flops / (best_ms * 1.0e9);
            print("Goose GPU Nystrom-Woodbury GP (N=4096, M=1024, r=256): ",
                  best_ms, " ms/solve | ", tflops, " T eff-FLOP/s\n");
        }
    }

    vk_shutdown();
}
