// Goose GPU AnTT-Verified Tal-Ezer & Kosloff Chebyshev Quantum Propagator
// (Vulkan 1.4 SPIR-V, zero hand-written GLSL).
//
// Evolves a 512x512 = 262,144-site 2D quantum double-well wavepacket to T = 32.0
// using K = 84 Chebyshev polynomials (84 H*psi evaluations vs 512 for Explicit RK4)
// compiled from `gpu/cheb_quantum_kernels.goose`.

import math;
import vk_compute from "../upstream/goose-antt/gpu";
import cheb_quantum_shaders;

fn compute_bessel_j(alpha: f64, k_max: i64, out_j: f64[:]) {
    let m_top = k_max + 48;
    var y: f64[>..] = [];
    y.resize(m_top + 2, 0.0);
    y[m_top] = 1.0e-30;
    y[m_top + 1] = 0.0;
    var k = m_top;
    while k >= 1 {
        let kf: f64 = k;
        y[k - 1] = (2.0 * kf / alpha) * y[k] - y[k + 1];
        if y[k - 1] > 1.0e100 || y[k - 1] < -1.0e100 {
            let s = 1.0e-100;
            for j in (k - 1)..(m_top + 1) { y[j] *= s; }
        }
        k -= 1;
    }
    var norm = y[0];
    var m: i64 = 2;
    while m <= m_top {
        norm += 2.0 * y[m];
        m += 2;
    }
    let inv_norm = 1.0 / norm;
    for i in 0..(k_max + 1) {
        out_j[i] = y[i] * inv_norm;
    }
}

fn main() {
    let n: i64 = 512;
    let total = n * n;
    let t_total: f64 = 32.0;
    let k_max: i64 = 84;
    let gx: i64 = total / 256;

    if vk_init() != 0 {
        print("vk_init failed\n");
        return;
    }
    vk_print_device();

    var j_vals: f64[>..] = []; j_vals.resize(k_max + 1, 0.0);
    compute_bessel_j(2.0 * t_total, k_max, j_vals);
    var coeffs: f32[>..] = []; coeffs.resize(88, 0.0);
    coeffs[0] = j_vals[0] as f32;
    for k in 1..(k_max + 1) { coeffs[k] = (2.0 * j_vals[k]) as f32; }
    coeffs[86] = cos(2.0 * t_total) as f32;
    coeffs[87] = (-sin(2.0 * t_total)) as f32;

    var pot: f32[>..] = []; pot.resize(total, 0.0);
    var psi0: f32[>..] = []; psi0.resize(total * 2, 0.0);
    var psi_out: f32[>..] = []; psi_out.resize(total * 2, 0.0);

    let nf: f64 = n;
    let cx = 0.35 * nf;
    let cy = 0.50 * nf;
    let inv_2sig2 = 1.0 / (2.0 * (0.08 * nf) * (0.08 * nf));
    var norm0: f64 = 0.0;
    for y in 0..n {
        let yf: f64 = y;
        let dy_v = (yf - 0.5 * nf) / (0.25 * nf);
        let dy_w = yf - cy;
        for x in 0..n {
            let xf: f64 = x;
            let dx_v = (xf - 0.5 * nf) / (0.25 * nf);
            let dx_w = xf - cx;
            let idx = y * n + x;
            pot[idx] = (0.5 * (1.0 - exp(-0.5 * (dx_v * dx_v + dy_v * dy_v))) + 0.4 * exp(-8.0 * dx_v * dx_v)) as f32;
            let env = exp(-(dx_w * dx_w + dy_w * dy_w) * inv_2sig2);
            let ph = 0.35 * dx_w + 0.20 * dy_w;
            let pr = env * cos(ph);
            let pi = env * sin(ph);
            psi0[idx] = pr as f32;
            psi0[total + idx] = pi as f32;
            norm0 += pr * pr + pi * pi;
        }
    }
    let inv_n0 = (1.0 / sqrt(norm0)) as f32;
    for i in 0..(total * 2) { psi0[i] *= inv_n0; }

    let b_psi0   = vk_buf_create(total * 8);
    let b_pot    = vk_buf_create(total * 4);
    let b_coeffs = vk_buf_create(88 * 4);
    let b_t0     = vk_buf_create(total * 8);
    let b_t1     = vk_buf_create(total * 8);
    let b_t2     = vk_buf_create(total * 8);
    let b_acc    = vk_buf_create(total * 8);
    let b_st0    = vk_buf_create(16);
    let b_st1    = vk_buf_create(16);
    let b_st2    = vk_buf_create(16);

    vk_upload_f32(b_psi0, psi0);
    vk_upload_f32(b_pot, pot);
    vk_upload_f32(b_coeffs, coeffs);

    let p_init = vk_pipe_create(SHADER_QM_CHEB_INIT_GPU, 3, 4);
    let ro_init: i64[3] = [b_psi0, b_pot, b_coeffs];
    let rw_init: i64[4] = [b_t0, b_t1, b_acc, b_st2];
    vk_pipe_bind(p_init, ro_init, rw_init);

    // 3 rotating step pipelines: slot 2 (prev=t0, cur=t1, next=t2, st_in=st2, st_out=st0)
    let p_s2 = vk_pipe_create(SHADER_QM_CHEB_STEP_GPU, 5, 3);
    let ro_s2: i64[5] = [b_t1, b_t0, b_pot, b_coeffs, b_st2];
    let rw_s2: i64[3] = [b_t2, b_acc, b_st0];
    vk_pipe_bind(p_s2, ro_s2, rw_s2);

    // slot 0 (prev=t1, cur=t2, next=t0, st_in=st0, st_out=st1)
    let p_s0 = vk_pipe_create(SHADER_QM_CHEB_STEP_GPU, 5, 3);
    let ro_s0: i64[5] = [b_t2, b_t1, b_pot, b_coeffs, b_st0];
    let rw_s0: i64[3] = [b_t0, b_acc, b_st1];
    vk_pipe_bind(p_s0, ro_s0, rw_s0);

    // slot 1 (prev=t2, cur=t0, next=t1, st_in=st1, st_out=st2)
    let p_s1 = vk_pipe_create(SHADER_QM_CHEB_STEP_GPU, 5, 3);
    let ro_s1: i64[5] = [b_t0, b_t2, b_pot, b_coeffs, b_st1];
    let rw_s1: i64[3] = [b_t1, b_acc, b_st2];
    vk_pipe_bind(p_s1, ro_s1, rw_s1);

    let p_phase = vk_pipe_create(SHADER_QM_PHASE_GPU, 1, 1);
    let ro_ph: i64[1] = [b_coeffs];
    let rw_ph: i64[1] = [b_acc];
    vk_pipe_bind(p_phase, ro_ph, rw_ph);

    for pass in 0..2 {
        let reps: i64 = if pass == 0 { 1 } else { 4 };
        vk_cmd_begin_reusable();
        for _ in 0..reps {
            vk_cmd_dispatch(p_init, gx, 1, 1); vk_cmd_barrier();
            var k: i64 = 2;
            while k <= k_max {
                let slot = k % 3;
                if slot == 2 { vk_cmd_dispatch(p_s2, gx, 1, 1); }
                else if slot == 0 { vk_cmd_dispatch(p_s0, gx, 1, 1); }
                else { vk_cmd_dispatch(p_s1, gx, 1, 1); }
                vk_cmd_barrier();
                k += 1;
            }
            vk_cmd_dispatch(p_phase, gx, 1, 1); vk_cmd_barrier();
        }
        vk_cmd_end();

        if pass == 0 {
            let _ = vk_cmd_resubmit_timed();
            vk_download_f32(b_acc, psi_out);
            var norm_f: f64 = 0.0;
            var mean_x: f64 = 0.0;
            for y in 0..n {
                let row = y * n;
                for x in 0..n {
                    let pr: f64 = psi_out[row + x];
                    let pi: f64 = psi_out[total + row + x];
                    let p = pr * pr + pi * pi;
                    let xf: f64 = x;
                    norm_f += p;
                    mean_x += xf * p;
                }
            }
            let diff = norm_f - 1.0;
            let norm_err = if diff < 0.0 { -diff } else { diff };
            print("Goose GPU Chebyshev verify: norm=", norm_f, " norm_err=", norm_err, " mean_x=", mean_x, "\n");
        } else {
            let _ = vk_cmd_resubmit_timed();
            var best_ms: f64 = 1.0e9;
            for _ in 0..10 {
                let ns: f64 = vk_cmd_resubmit_timed();
                let ms = (ns * 1.0e-6) / 4.0;
                if ms < best_ms { best_ms = ms; }
            }
            let rk4_stages = 16.0 * t_total;
            let total_f: f64 = total;
            let g_stages = (rk4_stages * total_f / (best_ms * 1.0e-3)) * 1.0e-9;
            print("Goose GPU Chebyshev (512x512, T=32, K=84): ",
                  best_ms, " ms/pass | ", g_stages, " G eff-site-stages/s\n");
        }
    }

    vk_shutdown();
}
