// Goose GPU AnTT-Verified O(L log L) S4/Hyena Long-Range SSM:
// Single-Kernel Fused 8,192-pt R2C-Mul-C2R-Gate (Vulkan 1.4 SPIR-V, zero hand-written GLSL).
//
// Benchmarks B = 512 channels x L = 4,096 sequence length (8.59B direct causal FLOPs per pass)
// in 1 single fused pure-Goose Vulkan compute shader compiled from `gpu/ssm_hyena_kernels.goose`.

import math;
import vk_compute from "../upstream/goose-antt/gpu";
import ssm_hyena_shaders;

fn host_fft_1d(re: f32[:], im: f32[:], m: i64) {
    var log2_m: i64 = 0;
    var tmp = m;
    while tmp > 1 { log2_m += 1; tmp >>= 1; }
    for i in 0..m {
        var x = i;
        var r: i64 = 0;
        for _ in 0..log2_m {
            r = (r << 1) | (x & 1);
            x >>= 1;
        }
        if i < r {
            let tr = re[i]; re[i] = re[r]; re[r] = tr;
            let ti = im[i]; im[i] = im[r]; im[r] = ti;
        }
    }
    let pi: f64 = 3.14159265358979323846;
    var half: i64 = 1;
    while half < m {
        let step = half * 2;
        let hf: f64 = half;
        let ang_step = -pi / hf;
        var base: i64 = 0;
        while base < m {
            for k in 0..half {
                let kf: f64 = k;
                let ang = ang_step * kf;
                let wr = cos(ang) as f32;
                let wi = sin(ang) as f32;
                let p = base + k;
                let q = p + half;
                let ur = re[p]; let ui = im[p];
                let qr = re[q]; let qi = im[q];
                let vr = qr * wr - qi * wi;
                let vi = qr * wi + qi * wr;
                re[p] = ur + vr; im[p] = ui + vi;
                re[q] = ur - vr; im[q] = ui - vi;
            }
            base += step;
        }
        half = step;
    }
}

fn main() {
    let n_ch: i64 = 512;
    let seq_len: i64 = 4096;
    let m: i64 = 8192;
    let m_half: i64 = 4097;
    let total_u = n_ch * seq_len;
    let total_h = n_ch * m_half;

    if vk_init() != 0 {
        print("vk_init failed\n");
        return;
    }
    vk_print_device();

    var u_host: f32[>..] = []; u_host.resize(total_u, 0.0);
    var g_host: f32[>..] = []; g_host.resize(total_u, 0.0);
    var y_host: f32[>..] = []; y_host.resize(total_u, 0.0);
    var h_time: f32[>..] = []; h_time.resize(total_u, 0.0);
    var h_spec_r: f32[>..] = []; h_spec_r.resize(total_h, 0.0);
    var h_spec_i: f32[>..] = []; h_spec_i.resize(total_h, 0.0);
    var tmp_r: f32[>..] = []; tmp_r.resize(m, 0.0);
    var tmp_i: f32[>..] = []; tmp_i.resize(m, 0.0);

    let n_ch_f: f64 = n_ch;
    for ch in 0..n_ch {
        let ch_f: f64 = ch;
        let decay: f32 = (0.95 + 0.04 * (ch_f / n_ch_f)) as f32;
        var h_val: f32 = 0.05;
        let u_off = ch * seq_len;
        for t in 0..seq_len {
            let tf: f64 = t;
            let u_val = 0.001 * (sin(0.013 * (tf + 1.0) + 0.37 * ch_f) + 0.5 * cos(0.071 * tf - 0.19 * ch_f));
            let g_val = sin(0.029 * tf + 0.53 * ch_f);
            u_host[u_off + t] = u_val as f32;
            g_host[u_off + t] = g_val as f32;
            h_time[u_off + t] = h_val;
            tmp_r[t] = h_val;
            tmp_i[t] = 0.0;
            h_val = h_val * decay;
        }
        for t in seq_len..m { tmp_r[t] = 0.0; tmp_i[t] = 0.0; }
        host_fft_1d(tmp_r, tmp_i, m);
        let h_off = ch * m_half;
        for k in 0..m_half {
            h_spec_r[h_off + k] = tmp_r[k];
            h_spec_i[h_off + k] = tmp_i[k];
        }
    }

    let b_u  = vk_buf_create(total_u * 4);
    let b_g  = vk_buf_create(total_u * 4);
    let b_y  = vk_buf_create(total_u * 4);
    let b_hr = vk_buf_create(total_h * 4);
    let b_hi = vk_buf_create(total_h * 4);

    vk_upload_f32(b_u, u_host);
    vk_upload_f32(b_g, g_host);
    vk_upload_f32(b_hr, h_spec_r);
    vk_upload_f32(b_hi, h_spec_i);

    let p_fused = vk_pipe_create(SHADER_SSM_FUSED_HYENA_GPU, 4, 1);
    let ro_f: i64[4] = [b_u, b_g, b_hr, b_hi];
    let rw_f: i64[1] = [b_y];
    vk_pipe_bind(p_fused, ro_f, rw_f);

    for pass in 0..2 {
        let reps: i64 = if pass == 0 { 1 } else { 16 };
        vk_cmd_begin_reusable();
        for _ in 0..reps {
            vk_cmd_dispatch(p_fused, n_ch, 1, 1);
            vk_cmd_barrier();
        }
        vk_cmd_end();

        if pass == 0 {
            let _ = vk_cmd_resubmit_timed();
            vk_download_f32(b_y, y_host);
            var max_err: f64 = 0.0;
            for t in 0..seq_len {
                var acc0: f64 = 0.0;
                for s in 0..(t + 1) {
                    let hv0: f64 = h_time[t - s];
                    let uv0: f64 = u_host[s];
                    acc0 += hv0 * uv0;
                }
                let g0: f64 = g_host[t];
                let y0: f64 = y_host[t];
                let r0 = y0 - acc0 * g0;
                let d0 = if r0 < 0.0 { -r0 } else { r0 };
                if d0 > max_err { max_err = d0; }
            }
            var y_sq: f64 = 0.0;
            for i in 0..total_u {
                let v: f64 = y_host[i];
                y_sq += v * v;
            }
            print("Goose GPU Fused R2C S4/Hyena verify: y_l2=", sqrt(y_sq), " max_err=", max_err, "\n");
        } else {
            let _ = vk_cmd_resubmit_timed();
            var best_ms: f64 = 1.0e9;
            for _ in 0..10 {
                let ns: f64 = vk_cmd_resubmit_timed();
                let ms = (ns * 1.0e-6) / 16.0;
                if ms < best_ms { best_ms = ms; }
            }
            let seq_f64: f64 = seq_len;
            let seq1_f64: f64 = seq_len + 1;
            let eq_flops = n_ch_f * seq_f64 * seq1_f64;
            let tflops = (eq_flops / (best_ms * 1.0e-3)) * 1.0e-12;
            print("Goose GPU Fused R2C S4/Hyena (B=512, L=4096, 1-kernel SMEM Radix-8^4): ",
                  best_ms, " ms/pass | ", tflops, " T eff-FLOP/s\n");
        }
    }

    vk_shutdown();
}
