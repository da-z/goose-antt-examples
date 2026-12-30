// Goose GPU AnTT-Verified Fused Top-2 Mixture-of-Experts (MoE) + SwiGLU FFN
// (Vulkan 1.4 SPIR-V, On-Device Expert-Grouped 32x64 SMEM GEMM, zero hand-written GLSL, zero host sync).

import math;
import vk_compute from "../upstream/goose-antt/gpu";
import moe_fused_shaders;
import moe_fused_tc_shaders;

fn lcg_next(state: u64&) -> f32 {
    state = state * 6364136223846793005 + 1442695040888963407;
    let bits = ((state >> 33) & 0x7FFFFFFF) as i64;
    bits * (1.0 / 2147483648.0)
}

fn main() {
    let n_tok: i64 = 1024;
    let d: i64 = 256;
    let h_ff: i64 = 512;
    let n_exp: i64 = 8;

    var x_in: f32[>..] = [];
    x_in.resize(n_tok * d, 0.0);
    var w_router: f32[>..] = [];
    w_router.resize(n_exp * d, 0.0);
    var w_gate: f32[>..] = [];
    w_gate.resize(n_exp * d * h_ff, 0.0);
    var w_up: f32[>..] = [];
    w_up.resize(n_exp * d * h_ff, 0.0);
    var w_down: f32[>..] = [];
    w_down.resize(n_exp * h_ff * d, 0.0);
    var y_out: f32[>..] = [];
    y_out.resize(n_tok * d, 0.0);

    var rng: u64 = 0x517CC1B727220A95;
    for i in 0..x_in.len { x_in[i] = (lcg_next(rng) - 0.5) * 0.6; }
    for i in 0..w_router.len { w_router[i] = (lcg_next(rng) - 0.5) * 0.5; }
    for i in 0..w_gate.len { w_gate[i] = (lcg_next(rng) - 0.5) * 0.15; }
    for i in 0..w_up.len { w_up[i] = (lcg_next(rng) - 0.5) * 0.15; }
    for i in 0..w_down.len { w_down[i] = (lcg_next(rng) - 0.5) * 0.15; }

    vk_init();

    let b_x     = vk_buf_create(x_in.len * 4);
    let b_wr    = vk_buf_create(w_router.len * 4);
    let b_wg    = vk_buf_create(w_gate.len * 4);
    let b_wu    = vk_buf_create(w_up.len * 4);
    let b_wd    = vk_buf_create(w_down.len * 4);
    let b_e0    = vk_buf_create(n_tok * 4);
    let b_e1    = vk_buf_create(n_tok * 4);
    let b_g0    = vk_buf_create(n_tok * 4);
    let b_g1    = vk_buf_create(n_tok * 4);
    let b_meta  = vk_buf_create(16 * 4);
    let b_gtok  = vk_buf_create(2 * n_tok * 4);
    let b_pos0  = vk_buf_create(n_tok * 4);
    let b_pos1  = vk_buf_create(n_tok * 4);
    let b_hmid  = vk_buf_create(2 * n_tok * h_ff * 4);
    let b_yslot = vk_buf_create(2 * n_tok * d * 4);
    let b_yout  = vk_buf_create(n_tok * d * 4);

    vk_upload_f32(b_x, x_in);
    vk_upload_f32(b_wr, w_router);
    vk_upload_f32(b_wg, w_gate);
    vk_upload_f32(b_wu, w_up);
    vk_upload_f32(b_wd, w_down);

    let p_route = vk_pipe_create(SHADER_MOE_ROUTE_GPU, 2, 4);
    let ro_route: i64[2] = [b_x, b_wr];
    let rw_route: i64[4] = [b_e0, b_e1, b_g0, b_g1];
    vk_pipe_bind(p_route, ro_route, rw_route);

    let p_bkt = vk_pipe_create(SHADER_MOE_BUCKET_GPU, 2, 4);
    let ro_bkt: i64[2] = [b_e0, b_e1];
    let rw_bkt: i64[4] = [b_meta, b_gtok, b_pos0, b_pos1];
    vk_pipe_bind(p_bkt, ro_bkt, rw_bkt);

    let p_gu = vk_pipe_create(SHADER_MOE_GATE_UP_SWIGLU_GPU, 5, 1);
    let ro_gu: i64[5] = [b_x, b_wg, b_wu, b_meta, b_gtok];
    let rw_gu: i64[1] = [b_hmid];
    vk_pipe_bind(p_gu, ro_gu, rw_gu);

    let p_dn = vk_pipe_create(SHADER_MOE_DOWN_GPU, 3, 1);
    let ro_dn: i64[3] = [b_hmid, b_wd, b_meta];
    let rw_dn: i64[1] = [b_yslot];
    vk_pipe_bind(p_dn, ro_dn, rw_dn);

    let p_cmb = vk_pipe_create(SHADER_MOE_COMBINE_GPU, 5, 1);
    let ro_cmb: i64[5] = [b_yslot, b_pos0, b_pos1, b_g0, b_g1];
    let rw_cmb: i64[1] = [b_yout];
    vk_pipe_bind(p_cmb, ro_cmb, rw_cmb);

    for pass in 0..2 {
        let reps: i64 = if pass == 0 { 1 } else { 32 };
        vk_cmd_begin_reusable();
        for _ in 0..reps {
            vk_cmd_dispatch(p_route, n_tok, 1, 1);   vk_cmd_barrier();
            vk_cmd_dispatch(p_bkt, 1, 1, 1);         vk_cmd_barrier();
            vk_cmd_dispatch(p_gu, 8, 32, n_exp);     vk_cmd_barrier();
            vk_cmd_dispatch(p_dn, 4, 16, n_exp);     vk_cmd_barrier();
            vk_cmd_dispatch(p_cmb, n_tok, 1, 1);     vk_cmd_barrier();
        }
        vk_cmd_end();

        if pass == 0 {
            let _ = vk_cmd_resubmit_timed();
            vk_download_f32(b_yout, y_out);
            var y_sum: f64 = 0.0;
            var y_l2: f64 = 0.0;
            for i in 0..y_out.len {
                let v: f64 = y_out[i];
                y_sum = y_sum + v;
                y_l2 = y_l2 + v * v;
            }
            print("Goose GPU Fused MoE verify: y_sum=", y_sum, " l2=", sqrt(y_l2), "\n");
        } else {
            let _ = vk_cmd_resubmit_timed();
            var best_ms: f64 = 1.0e9;
            for _ in 0..8 {
                let ns: f64 = vk_cmd_resubmit_timed();
                let ms = (ns * 1.0e-6) / 32.0;
                if ms < best_ms { best_ms = ms; }
            }
            let flops: f64 = n_tok * (2.0 * n_exp * d + 12.0 * d * h_ff);
            let tflops = flops / (best_ms * 1.0e9);
            print("Goose GPU Fused Top-2 MoE FP32 (N=1024, D=256, H=512, E=8): ",
                  best_ms, " ms/step | ", tflops, " TFLOP/s\n");
        }
    }

    // Blackwell Tensor Core path (VK_KHR_cooperative_matrix HMMA.161616.F32)
    let p_gu_tc = vk_pipe_create(SHADER_MOE_GATE_UP_SWIGLU_TC, 5, 1);
    let p_dn_tc = vk_pipe_create(SHADER_MOE_DOWN_TC, 3, 1);
    if p_gu_tc >= 0 && p_dn_tc >= 0 {
        vk_pipe_bind(p_gu_tc, ro_gu, rw_gu);
        vk_pipe_bind(p_dn_tc, ro_dn, rw_dn);

        for pass in 0..2 {
            let reps: i64 = if pass == 0 { 1 } else { 32 };
            vk_cmd_begin_reusable();
            for _ in 0..reps {
                vk_cmd_dispatch(p_route, n_tok, 1, 1);   vk_cmd_barrier();
                vk_cmd_dispatch(p_bkt, 1, 1, 1);         vk_cmd_barrier();
                vk_cmd_dispatch(p_gu_tc, 8, 16, n_exp);  vk_cmd_barrier();
                vk_cmd_dispatch(p_dn_tc, 4, 16, n_exp);  vk_cmd_barrier();
                vk_cmd_dispatch(p_cmb, n_tok, 1, 1);     vk_cmd_barrier();
            }
            vk_cmd_end();

            if pass == 0 {
                let _ = vk_cmd_resubmit_timed();
                vk_download_f32(b_yout, y_out);
                var y_sum: f64 = 0.0;
                var y_l2: f64 = 0.0;
                for i in 0..y_out.len {
                    let v: f64 = y_out[i];
                    y_sum = y_sum + v;
                    y_l2 = y_l2 + v * v;
                }
                print("Goose GPU Tensor Core MoE verify: y_sum=", y_sum, " l2=", sqrt(y_l2), "\n");
            } else {
                let _ = vk_cmd_resubmit_timed();
                var best_ms: f64 = 1.0e9;
                for _ in 0..8 {
                    let ns: f64 = vk_cmd_resubmit_timed();
                    let ms = (ns * 1.0e-6) / 32.0;
                    if ms < best_ms { best_ms = ms; }
                }
                let flops: f64 = n_tok * (2.0 * n_exp * d + 12.0 * d * h_ff);
                let tflops = flops / (best_ms * 1.0e9);
                print("Goose GPU Tensor Core Top-2 MoE (VK_KHR_coop_mat, N=1024, D=256, H=512, E=8): ",
                      best_ms, " ms/step | ", tflops, " TFLOP/s\n");
            }
        }
    }

    vk_shutdown();
}
