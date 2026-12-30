// AnTT-Verified Goose GPU Engine: AlphaFold2/3 Evoformer Triangle Multiplicative Update (RTX 5080).
//
// Uses `gpu/protein_evo_shaders.goose`, compiled directly from idiomatic Goose (`gpu/protein_evo_kernels.goose`)
// and the AnTT-verified `examples/protein_evo` core (`antt-core --kernel proved`, 0 axioms) via
// `goose-antt compile-gpu`. Zero hand-written GLSL.
//
// Runs N=256 residues x C=128 channels = 2.15 BILLION triangle MACs per Evoformer layer,
// fusing batched 32x64 Vec4 contraction with output gating & residual update in registers!

import std;
import vk_compute from "../upstream/goose-antt/gpu";
import protein_evo_shaders;
import protein_evo_tc_shaders;

fn main() {
    if vk_init() != 0 { print("vk_init failed"); exit(1); }
    vk_print_device();

    let n: i64 = 256;
    let ch: i64 = 128;
    let total: i64 = ch * n * n; // 8,388,608 floats (33.55 MB)
    let n_reps: i64 = 20;

    var z_in: f32[>..] = []; z_in.resize(total, 0.0);
    var x_a: f32[>..] = []; x_a.resize(total, 0.0);
    var g_a: f32[>..] = []; g_a.resize(total, 0.0);
    var x_bt: f32[>..] = []; x_bt.resize(total, 0.0);
    var g_bt: f32[>..] = []; g_bt.resize(total, 0.0);
    var g_out: f32[>..] = []; g_out.resize(total, 0.0);

    var st: u64 = 0x9e3779b97f4a7c15;
    for i in 0..total {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        z_in[i] = ((st & 0xffff) * (1.0 / 32768.0) - 1.0) * 0.5;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        x_a[i] = ((st & 0xffff) * (1.0 / 32768.0) - 1.0) * 1.0;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        g_a[i] = ((st & 0xffff) * (1.0 / 32768.0) - 1.0) * 2.0;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        x_bt[i] = ((st & 0xffff) * (1.0 / 32768.0) - 1.0) * 1.0;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        g_bt[i] = ((st & 0xffff) * (1.0 / 32768.0) - 1.0) * 2.0;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        g_out[i] = ((st & 0xffff) * (1.0 / 32768.0) - 1.0) * 2.0;
    }

    let b_zin = vk_buf_create(total * 4); let _ = vk_upload_f32(b_zin, z_in);
    let b_xa = vk_buf_create(total * 4); let _ = vk_upload_f32(b_xa, x_a);
    let b_ga = vk_buf_create(total * 4); let _ = vk_upload_f32(b_ga, g_a);
    let b_xbt = vk_buf_create(total * 4); let _ = vk_upload_f32(b_xbt, x_bt);
    let b_gbt = vk_buf_create(total * 4); let _ = vk_upload_f32(b_gbt, g_bt);
    let b_gout = vk_buf_create(total * 4); let _ = vk_upload_f32(b_gout, g_out);
    let b_cfg = vk_buf_create(8);
    let cfg: u32[2] = [n as u32, ch as u32];
    let _ = vk_upload_u32(b_cfg, cfg);

    let b_a = vk_buf_create(total * 4);
    let b_bt = vk_buf_create(total * 4);
    let b_zout = vk_buf_create(total * 4);

    let p_gate = vk_pipe_create(SHADER_EVO_GATE_AB_V4, 4, 2);
    let ro_g: i64[4] = [b_xa, b_ga, b_xbt, b_gbt];
    let rw_g: i64[2] = [b_a, b_bt];
    let _ = vk_pipe_bind(p_gate, ro_g, rw_g);

    let p_tri = vk_pipe_create(SHADER_EVO_TRI_MUL_FUSED, 5, 1);
    let ro_t: i64[5] = [b_a, b_bt, b_zin, b_gout, b_cfg];
    let rw_t: i64[1] = [b_zout];
    let _ = vk_pipe_bind(p_tri, ro_t, rw_t);

    let _ = vk_cmd_begin_reusable();
    let _ = vk_cmd_dispatch(p_gate, (total / 4) / 256, 1, 1);
    vk_cmd_barrier();
    let _ = vk_cmd_dispatch(p_tri, n / 64, n / 32, ch);
    let _ = vk_cmd_end();

    var total_ns: f64 = 0.0;
    for rep in 0..(n_reps + 5) {
        let dt = vk_cmd_resubmit_timed();
        if rep >= 5 { total_ns += dt; }
    }

    var z_out: f32[>..] = []; z_out.resize(total, 0.0);
    let _ = vk_download_f32(b_zout, z_out);
    var z_sum: f64 = 0.0;
    for i in 0..total { z_sum += z_out[i]; }

    let avg_ms = total_ns / n_reps / 1000000.0;
    let tmac_s = (ch * n * n * n) / (avg_ms * 1000000000.0);
    var msg: u8[>..] = [];
    format(msg, "Goose GPU Evoformer (Vulkan SPIR-V, AnTT-verified) | N=", n, " C=", ch, " | ");
    format_flt(msg, avg_ms, 2);
    format(msg, " ms (");
    format_flt(msg, tmac_s, 2);
    format(msg, " T tri-mac/s) | z_sum=");
    format_flt(msg, z_sum, 1);
    print(msg);

    // Blackwell Tensor Core path (VK_KHR_cooperative_matrix HMMA.161616.F32)
    let p_tc = vk_pipe_create(SHADER_EVO_TRI_MUL_TC, 5, 1);
    if p_tc >= 0 {
        let _ = vk_pipe_bind(p_tc, ro_t, rw_t);
        let _ = vk_cmd_begin_reusable();
        let _ = vk_cmd_dispatch(p_gate, (total / 4) / 256, 1, 1);
        vk_cmd_barrier();
        let _ = vk_cmd_dispatch(p_tc, n / 64, n / 64, ch);
        let _ = vk_cmd_end();

        var tc_ns: f64 = 0.0;
        for rep in 0..(n_reps + 5) {
            let dt = vk_cmd_resubmit_timed();
            if rep >= 5 { tc_ns += dt; }
        }
        let _ = vk_download_f32(b_zout, z_out);
        var tc_sum: f64 = 0.0;
        for i in 0..total { tc_sum += z_out[i]; }
        let tc_ms = tc_ns / n_reps / 1000000.0;
        let tc_tmac = (ch * n * n * n) / (tc_ms * 1000000000.0);
        var tmsg: u8[>..] = [];
        format(tmsg, "Goose GPU Evoformer Tensor Core (VK_KHR_coop_mat) | N=", n, " C=", ch, " | ");
        format_flt(tmsg, tc_ms, 2);
        format(tmsg, " ms (");
        format_flt(tmsg, tc_tmac, 2);
        format(tmsg, " T tri-mac/s) | z_sum=");
        format_flt(tmsg, tc_sum, 1);
        print(tmsg);
    }
    vk_shutdown();
}
