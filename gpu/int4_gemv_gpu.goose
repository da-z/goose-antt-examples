// Goose GPU AnTT-Verified Register-Fused INT4 (W4A32) Quantized LLM Decode GEMV
// (Vulkan 1.4 SPIR-V, 16 KB SMEM x-cache + warp-coalesced 128B INT4 loads, zero hand-written GLSL).

import math;
import vk_compute from "../upstream/goose-antt/gpu";
import int4_gemv_shaders;

fn lcg_next(state: u64&) -> f32 {
    state = state * 6364136223846793005 + 1442695040888963407;
    let bits = ((state >> 33) & 0x7FFFFFFF) as i64;
    bits * (1.0 / 2147483648.0)
}

fn main() {
    let m: i64 = 8192;
    let k: i64 = 4096;
    let n_grps: i64 = k / 32; // 128

    var x_in: f32[>..] = [];
    x_in.resize(k, 0.0);
    var w_q4: u32[>..] = [];
    w_q4.resize(m * 512, 0);
    var w_sc: f32[>..] = [];
    w_sc.resize(m * n_grps, 0.0);
    var y_out: f32[>..] = [];
    y_out.resize(m, 0.0);

    var rng: u64 = 0xD1B54A32D192ED03;
    for i in 0..k { x_in[i] = (lcg_next(rng) - 0.5) * 0.8; }

    // Pack weights in warp-coalesced [row, pass(0..3), widx(0..3), lane(0..31)] layout
    for row in 0..m {
        let q_row = row * 512;
        let s_row = row * n_grps;
        for pass in 0..4 {
            for lane in 0..32 {
                let g = pass * 32 + lane;
                let sh: u64 = ((row as u64) * 2654435761 + (g as u64) * 2246822519 + 17) & 0xFFFF;
                w_sc[s_row + g] = 0.005 + sh * (0.020 / 65535.0);

                for widx in 0..4 {
                    var pk: u32 = 0;
                    for nib in 0..8 {
                        let col = g * 32 + widx * 8 + nib;
                        let h: u64 = ((row as u64) * 6364136223846793005 + (col as u64) * 1442695040888963407 + 0x9E3779B97F4A7C15);
                        let q: u32 = ((h >> 28) & 15) as u32;
                        pk = pk | (q << ((nib * 4) as u32));
                    }
                    w_q4[q_row + pass * 128 + widx * 32 + lane] = pk;
                }
            }
        }
    }

    vk_init();

    let b_q4 = vk_buf_create(w_q4.len * 4);
    let b_sc = vk_buf_create(w_sc.len * 4);
    let b_x  = vk_buf_create(x_in.len * 4);
    let b_y  = vk_buf_create(y_out.len * 4);

    vk_upload_u32(b_q4, w_q4);
    vk_upload_f32(b_sc, w_sc);
    vk_upload_f32(b_x, x_in);

    let p_gemv = vk_pipe_create(SHADER_INT4_GEMV_GPU, 3, 1);
    let ro: i64[3] = [b_q4, b_sc, b_x];
    let rw: i64[1] = [b_y];
    vk_pipe_bind(p_gemv, ro, rw);

    for pass in 0..2 {
        let reps: i64 = if pass == 0 { 1 } else { 128 };
        vk_cmd_begin_reusable();
        for _ in 0..reps {
            vk_cmd_dispatch(p_gemv, m / 16, 1, 1);
            vk_cmd_barrier();
        }
        vk_cmd_end();

        if pass == 0 {
            let _ = vk_cmd_resubmit_timed();
            vk_download_f32(b_y, y_out);
            var y_sum: f64 = 0.0;
            var y_l2: f64 = 0.0;
            for i in 0..m {
                let v: f64 = y_out[i];
                y_sum = y_sum + v;
                y_l2 = y_l2 + v * v;
            }
            print("Goose GPU INT4 GEMV verify: y_sum=", y_sum, " l2=", sqrt(y_l2), "\n");
        } else {
            let _ = vk_cmd_resubmit_timed();
            var best_ms: f64 = 1.0e9;
            for _ in 0..8 {
                let ns: f64 = vk_cmd_resubmit_timed();
                let ms = (ns * 1.0e-6) / 128.0;
                if ms < best_ms { best_ms = ms; }
            }
            let flops: f64 = 2.0 * m * k;
            let tflops = flops / (best_ms * 1.0e9);
            print("Goose GPU Register-Fused INT4 GEMV (M=8192, K=4096, G=32): ",
                  best_ms, " ms/tok | ", tflops, " T eff-FLOP/s\n");
        }
    }

    vk_shutdown();
}
