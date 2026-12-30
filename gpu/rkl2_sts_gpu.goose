// AnTT-Verified Goose GPU Engine: RKL2 Super-Time-Stepping 3D Diffusion (Vulkan 1.4 SPIR-V).
//
// Uses `gpu/rkl2_sts_shaders.goose`, compiled directly from idiomatic Goose
// (`gpu/rkl2_sts_kernels.goose`) and the AnTT-verified `examples/rkl2_sts` core
// (`antt-core --kernel proved`, zero axioms) via `goose-antt compile-gpu`.
// Zero hand-written GLSL.

import math;
import vk_compute from "../upstream/goose-antt/gpu";
import rkl2_sts_shaders;
import rkl2_core from "../examples/rkl2_sts";

fn main() {
    if vk_init() != 0 { print("vk_init failed\n"); exit(1); }
    vk_print_device();

    let nx: i64 = 128;
    let ny: i64 = 128;
    let nz: i64 = 64;
    let total: i64 = nx * ny * nz;
    let plane: i64 = nx * ny;
    let t_final: f64 = 144.0;
    let n_euler_equiv: i64 = 960;
    let n_super: i64 = 3;
    let stages: i64 = 36;
    let tau: f32 = (t_final / n_super) as f32;

    // Precompute RKL2 stage coefficients via AnTT-verified rkl2_w1 / rkl2_b_coeff
    var coeffs: f32[>..] = [];
    coeffs.resize((stages + 2) * 4, 0.0);
    let w1: f32 = rkl2_w1(stages);
    let b0: f32 = 1.0 / 3.0;
    let b1: f32 = 1.0 / 3.0;
    coeffs[0] = (b1 * w1) * tau;
    var b_jm2 = b0;
    var b_jm1 = b1;
    for j in 2..stages + 1 {
        let jf = j as f32;
        let b_j = rkl2_b_coeff(jf);
        let mu = ((2.0 * jf - 1.0) / jf) * (b_j / b_jm1);
        let nu = -((jf - 1.0) / jf) * (b_j / b_jm2);
        let mt_dt = (mu * w1) * tau;
        let gt_dt = -(1.0 - b_jm1) * mt_dt;
        coeffs[j * 4] = mu;
        coeffs[j * 4 + 1] = nu;
        coeffs[j * 4 + 2] = mt_dt;
        coeffs[j * 4 + 3] = gt_dt;
        b_jm2 = b_jm1;
        b_jm1 = b_j;
    }

    // Exact multi-mode 3D Neumann initial condition
    let pi: f64 = 3.14159265358979323846;
    var cx1: f64[>..] = []; cx1.resize(nx, 0.0);
    var cy1: f64[>..] = []; cy1.resize(ny, 0.0);
    var cz1: f64[>..] = []; cz1.resize(nz, 0.0);
    var cx2: f64[>..] = []; cx2.resize(nx, 0.0);
    var cy2: f64[>..] = []; cy2.resize(ny, 0.0);
    var cz2: f64[>..] = []; cz2.resize(nz, 0.0);
    for x in 0..nx { cx1[x] = cos(pi * (x + 0.5) / nx); cx2[x] = cos(4.0 * pi * (x + 0.5) / nx); }
    for y in 0..ny { cy1[y] = cos(pi * (y + 0.5) / ny); cy2[y] = cos(4.0 * pi * (y + 0.5) / ny); }
    for z in 0..nz { cz1[z] = cos(pi * (z + 0.5) / nz); cz2[z] = cos(2.0 * pi * (z + 0.5) / nz); }

    var y_init: f32[>..] = []; y_init.resize(total, 0.0);
    for z in 0..nz {
        for y in 0..ny {
            let row = z * plane + y * nx;
            for x in 0..nx {
                y_init[row + x] = (0.5 + 0.20 * cx1[x] * cy1[y] * cz1[z] + 0.15 * cx2[x] * cy2[y] * cz2[z]) as f32;
            }
        }
    }

    let b_y0 = vk_buf_create(total * 4);
    let b_f0 = vk_buf_create(total * 4);
    let b_ya = vk_buf_create(total * 4);
    let b_yb = vk_buf_create(total * 4);
    let b_cf = vk_buf_create(coeffs.len * 4);
    let b_s0 = vk_buf_create(16);
    let b_s1 = vk_buf_create(16);

    let _ = vk_upload_f32(b_cf, coeffs);
    let _ = vk_upload_f32(b_y0, y_init);

    let p_s01 = vk_pipe_create(SHADER_RKL2_GPU_STAGE01, 2, 4);
    let p_ab  = vk_pipe_create(SHADER_RKL2_GPU_STAGE_J, 5, 2);
    let p_ba  = vk_pipe_create(SHADER_RKL2_GPU_STAGE_J, 5, 2);
    let p_cp  = vk_pipe_create(SHADER_RKL2_GPU_COPY, 1, 1);
    if p_s01 < 0 || p_ab < 0 || p_ba < 0 || p_cp < 0 { print("pipe failed\n"); exit(2); }

    let ro_s01: i64[2] = [b_y0, b_cf];
    let rw_s01: i64[4] = [b_f0, b_ya, b_yb, b_s0];
    let _ = vk_pipe_bind(p_s01, ro_s01, rw_s01);

    let ro_ab: i64[5] = [b_yb, b_y0, b_f0, b_cf, b_s0];
    let rw_ab: i64[2] = [b_ya, b_s1];
    let _ = vk_pipe_bind(p_ab, ro_ab, rw_ab);

    let ro_ba: i64[5] = [b_ya, b_y0, b_f0, b_cf, b_s1];
    let rw_ba: i64[2] = [b_yb, b_s0];
    let _ = vk_pipe_bind(p_ba, ro_ba, rw_ba);

    // Since stages = 36 (even), stage 36 writes into `ya` (prev_in_b = true on j=2,4,...,36)
    let ro_cp: i64[1] = [b_ya];
    let rw_cp: i64[1] = [b_y0];
    let _ = vk_pipe_bind(p_cp, ro_cp, rw_cp);

    let gx: i64 = total / 256;

    // Record reusable command buffer for all 3 super-steps (108 RKL2 stages total)
    let _ = vk_cmd_begin_reusable();
    for _ in 0..n_super {
        let _ = vk_cmd_dispatch(p_s01, gx, 1, 1);
        vk_cmd_barrier();
        var prev_in_b = true;
        for _ in 2..stages + 1 {
            if prev_in_b {
                let _ = vk_cmd_dispatch(p_ab, gx, 1, 1);
            } else {
                let _ = vk_cmd_dispatch(p_ba, gx, 1, 1);
            }
            vk_cmd_barrier();
            prev_in_b = !prev_in_b;
        }
        let _ = vk_cmd_dispatch(p_cp, gx, 1, 1);
        vk_cmd_barrier();
    }
    let _ = vk_cmd_end();

    // 1. Accuracy check from clean initial state
    let _ = vk_cmd_resubmit_timed();
    var y_out: f32[>..] = []; y_out.resize(total, 0.0);
    let _ = vk_download_f32(b_y0, y_out);

    let lam1 = 2.0 * (1.0 - cos(pi / nx)) + 2.0 * (1.0 - cos(pi / ny)) + 2.0 * (1.0 - cos(pi / nz));
    let lam2 = 2.0 * (1.0 - cos(4.0 * pi / nx)) + 2.0 * (1.0 - cos(4.0 * pi / ny)) + 2.0 * (1.0 - cos(2.0 * pi / nz));
    let dec1 = exp(-lam1 * t_final);
    let dec2 = exp(-lam2 * t_final);
    var max_err: f64 = 0.0;
    var mass: f64 = 0.0;
    for z in 0..nz {
        for y in 0..ny {
            let row = z * plane + y * nx;
            for x in 0..nx {
                let exact = 0.5 + 0.20 * cx1[x] * cy1[y] * cz1[z] * dec1 + 0.15 * cx2[x] * cy2[y] * cz2[z] * dec2;
                let got = y_out[row + x] as f64;
                let d = if got > exact { got - exact } else { exact - got };
                if d > max_err { max_err = d; }
                mass += got;
            }
        }
    }

    // 2. Re-record reusable command buffer (vk_download_f32 resets the shared cmd buffer), warmup + 10 timed runs
    let _ = vk_cmd_begin_reusable();
    for _ in 0..n_super {
        let _ = vk_cmd_dispatch(p_s01, gx, 1, 1);
        vk_cmd_barrier();
        var prev_in_b = true;
        for _ in 2..stages + 1 {
            if prev_in_b {
                let _ = vk_cmd_dispatch(p_ab, gx, 1, 1);
            } else {
                let _ = vk_cmd_dispatch(p_ba, gx, 1, 1);
            }
            vk_cmd_barrier();
            prev_in_b = !prev_in_b;
        }
        let _ = vk_cmd_dispatch(p_cp, gx, 1, 1);
        vk_cmd_barrier();
    }
    let _ = vk_cmd_end();

    let _ = vk_cmd_resubmit_timed();
    var best_ns: f64 = 1.0e18;
    for _ in 0..10 {
        let ns = vk_cmd_resubmit_timed();
        if ns > 0.0 && ns < best_ns { best_ns = ns; }
    }
    let best_ms = best_ns / 1.0e6;
    let eff_gvs = (total * n_euler_equiv) / best_ns;

    var msg: u8[>..] = [];
    format(msg, "Goose GPU RKL2 (AnTT-verified, s=36x3): ", best_ms, " ms | ");
    format(msg, eff_gvs, " G eff-vox-steps/s | max_err=", max_err, " | mass=", mass, "\n");
    print(msg);
    vk_shutdown();
}
