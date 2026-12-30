// AnTT-Verified Semi-Implicit Spectral Atmospheric GCM on Vulkan 1.4 GPU (256x256, 128 steps).
// Zero hand-written GLSL: all 5 compute shaders compiled from `gpu/climate_gcm_kernels.goose`
// + AnTT-verified `examples/climate_gcm` core via `goose-antt compile-gpu`.

import math;
import vk_compute from "../upstream/goose-antt/gpu";
import climate_gcm_shaders;

fn main() {
    if vk_init() != 0 {
        print("vk_init failed\n");
        return;
    }
    vk_print_device();

    let n: i64 = 256;
    let total = n * n;
    let n_steps: i64 = 128;
    let dt: f32 = 2.0;
    let pi: f64 = 3.141592653589793;

    // Bit-reversal, twiddles, and spectral Helmholtz inverse denominator
    var bitrev: u32[256] = [0; 256];
    for i in 0..n {
        var rev: u32 = 0;
        var v = i as u32;
        for _ in 0..8 { rev = (rev << 1) | (v & 1); v >>= 1; }
        bitrev[i] = rev;
    }
    var tw_fr: f32[256] = [0.0; 256];
    var tw_fi: f32[256] = [0.0; 256];
    var tw_ir: f32[256] = [0.0; 256];
    var tw_ii: f32[256] = [0.0; 256];
    var half: i64 = 1;
    while half < n {
        let ang_step = -pi / half;
        for k in 0..half {
            let ang = ang_step * k;
            let c = cos(ang) as f32;
            let s = sin(ang) as f32;
            tw_fr[half + k] = c; tw_fi[half + k] = s;
            tw_ir[half + k] = c; tw_ii[half + k] = -s;
        }
        half *= 2;
    }
    let alpha: f32 = 0.25 * dt * dt;
    var inv_denom: f32[>..] = []; inv_denom.resize(total, 1.0);
    for ky in 0..n {
        let sy = sin(2.0 * pi * ky / n);
        let ly = (sy * sy) as f32;
        for kx in 0..n {
            let sx = sin(2.0 * pi * kx / n);
            let lx = (sx * sx) as f32;
            inv_denom[ky * n + kx] = 1.0 / (1.0 + alpha * (lx + ly));
        }
    }

    var h0: f32[>..] = []; h0.resize(total, 0.0);
    var u0: f32[>..] = []; u0.resize(total, 0.0);
    var v0: f32[>..] = []; v0.resize(total, 0.0);
    var mass0: f64 = 0.0;
    for y in 0..n {
        let yy = 2.0 * pi * y / n;
        for x in 0..n {
            let xx = 2.0 * pi * x / n;
            let idx = y * n + x;
            h0[idx] = (0.25 * sin(2.0 * xx) * cos(yy) + 0.12 * cos(3.0 * xx - 2.0 * yy)) as f32;
            u0[idx] = (-0.10 * sin(2.0 * xx) * sin(yy)) as f32;
            v0[idx] = (0.10 * cos(2.0 * xx) * cos(yy)) as f32;
            mass0 += h0[idx];
        }
    }

    // Create VRAM buffers & upload
    let bh = vk_buf_create(total * 4);
    let bu = vk_buf_create(total * 4);
    let bv = vk_buf_create(total * 4);
    let bus = vk_buf_create(total * 4);
    let bvs = vk_buf_create(total * 4);
    let bre = vk_buf_create(total * 4);
    let bim = vk_buf_create(total * 4);
    let bid = vk_buf_create(total * 4);
    let btfr = vk_buf_create(n * 4);
    let btfi = vk_buf_create(n * 4);
    let btir = vk_buf_create(n * 4);
    let btii = vk_buf_create(n * 4);
    let bbr = vk_buf_create(n * 4);

    vk_upload_f32(bh, h0);
    vk_upload_f32(bu, u0);
    vk_upload_f32(bv, v0);
    vk_upload_f32(bid, inv_denom);
    vk_upload_f32(btfr, tw_fr);
    vk_upload_f32(btfi, tw_fi);
    vk_upload_f32(btir, tw_ir);
    vk_upload_f32(btii, tw_ii);
    vk_upload_u32(bbr, bitrev);

    // Create & bind 5 pipelines
    let p_pred = vk_pipe_create(SHADER_GCM_PRED_GPU, 3, 2);
    let ro_p: i64[3] = [bu, bv, bh];
    let rw_p: i64[2] = [bus, bvs];
    vk_pipe_bind(p_pred, ro_p, rw_p);

    let p_rfft = vk_pipe_create(SHADER_GCM_RHS_ROWFFT_GPU, 8, 2);
    let ro_rf: i64[8] = [bu, bv, bus, bvs, bh, btfr, btfi, bbr];
    let rw_rf: i64[2] = [bre, bim];
    vk_pipe_bind(p_rfft, ro_rf, rw_rf);

    let p_col = vk_pipe_create(SHADER_GCM_COL_HELMHOLTZ_GPU, 6, 2);
    let ro_c: i64[6] = [bid, btfr, btfi, btir, btii, bbr];
    let rw_c: i64[2] = [bre, bim];
    vk_pipe_bind(p_col, ro_c, rw_c);

    let p_rif = vk_pipe_create(SHADER_GCM_ROWIFFT_GPU, 5, 1);
    let ro_ri: i64[5] = [bre, bim, btir, btii, bbr];
    let rw_ri: i64[1] = [bh];
    vk_pipe_bind(p_rif, ro_ri, rw_ri);

    let p_corr = vk_pipe_create(SHADER_GCM_VEL_CORR_GPU, 3, 2);
    let ro_co: i64[3] = [bus, bvs, bh];
    let rw_co: i64[2] = [bu, bv];
    vk_pipe_bind(p_corr, ro_co, rw_co);

    for pass in 0..2 {
        vk_cmd_begin_reusable();
        for _ in 0..n_steps {
            vk_cmd_dispatch(p_pred, n, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_rfft, n, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_col, n, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_rif, n, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_corr, n, 1, 1); vk_cmd_barrier();
        }
        vk_cmd_end();

        if pass == 0 {
            let _ = vk_cmd_resubmit_timed();
            var h1: f32[>..] = []; h1.resize(total, 0.0);
            var u1: f32[>..] = []; u1.resize(total, 0.0);
            var v1: f32[>..] = []; v1.resize(total, 0.0);
            vk_download_f32(bh, h1);
            vk_download_f32(bu, u1);
            vk_download_f32(bv, v1);
            var mass1: f64 = 0.0;
            var energy: f64 = 0.0;
            for i in 0..total {
                mass1 += h1[i];
                energy += 0.5 * ((h1[i] as f64) * h1[i] + (u1[i] as f64) * u1[i] + (v1[i] as f64) * v1[i]);
            }
            let mass_err = if mass1 - mass0 < 0.0 { mass0 - mass1 } else { mass1 - mass0 };
            print("Goose GPU Semi-Implicit Spectral GCM verify: mass_err=", mass_err, " energy=", energy, "\n");
        } else {
            let _ = vk_cmd_resubmit_timed();
            var tot_ns: f64 = 0.0;
            for _ in 0..10 { tot_ns += vk_cmd_resubmit_timed(); }
            let ms = (tot_ns / 10.0) / 1.0e6;
            let g_eff = (n_steps * 16.0 * total) / (ms * 1.0e6);
            print("Goose GPU Semi-Implicit Spectral GCM (256x256, 128 steps): ", ms, " ms | ", g_eff, " G eff-cell-stages/s\n");
        }
    }

    vk_shutdown();
}
