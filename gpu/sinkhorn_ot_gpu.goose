// AnTT-Verified O(N r) Nystrom-Sinkhorn Optimal Transport on Vulkan 1.4 GPU (B=16, N=1024, r=32, 64 iters).
// Zero hand-written GLSL: both compute shaders compiled from `gpu/sinkhorn_ot_kernels.goose`
// + AnTT-verified `examples/sinkhorn_ot` core via `goose-antt compile-gpu`.

import vk_compute from "../upstream/goose-antt/gpu";
import sinkhorn_ot_shaders;

fn main() {
    if vk_init() != 0 {
        print("vk_init failed\n");
        return;
    }
    vk_print_device();

    let n_batches: i64 = 16;
    let n: i64 = 1024;
    let rank: i64 = 32;
    let n_iters: i64 = 64;
    let total = n_batches * n;

    var h_src: f32[>..] = []; h_src.resize(total * 4, 0.0);
    var h_tgt: f32[>..] = []; h_tgt.resize(total * 4, 0.0);

    for b in 0..n_batches {
        var rng: u64 = 0x517cc1b727220a95 ^ ((b as u64) * 0x9e3779b97f4a7c15);
        for i in 0..n {
            let idx = (b * n + i) * 4;
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let u1 = (((rng >> 40) as f64) / 16777216.0) * 1.2 - 0.6;
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let u2 = (((rng >> 40) as f64) / 16777216.0) * 1.2 - 0.6;
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let u3 = (((rng >> 40) as f64) / 16777216.0) * 1.2 - 0.6;
            h_src[idx + 0] = u1 as f32; h_src[idx + 1] = u2 as f32; h_src[idx + 2] = u3 as f32;
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let d1 = ((((rng >> 40) as f64) / 16777216.0) - 0.5) * 0.2 + 0.15;
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let d2 = ((((rng >> 40) as f64) / 16777216.0) - 0.5) * 0.2 - 0.10;
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let d3 = ((((rng >> 40) as f64) / 16777216.0) - 0.5) * 0.2 + 0.08;
            let txv = u1 + d1; let tyv = u2 + d2; let tzv = u3 + d3;
            h_tgt[idx + 0] = (if txv < -0.7 { -0.7 } else if txv > 0.7 { 0.7 } else { txv }) as f32;
            h_tgt[idx + 1] = (if tyv < -0.7 { -0.7 } else if tyv > 0.7 { 0.7 } else { tyv }) as f32;
            h_tgt[idx + 2] = (if tzv < -0.7 { -0.7 } else if tzv > 0.7 { 0.7 } else { tzv }) as f32;
        }
    }

    let b_src = vk_buf_create(total * 16);
    let b_tgt = vk_buf_create(total * 16);
    let b_a   = vk_buf_create(n_batches * rank * n * 4);
    let b_b   = vk_buf_create(n_batches * rank * n * 4);
    let b_l   = vk_buf_create(n_batches * rank * rank * 4);
    let b_w2  = vk_buf_create(n_batches * 4);
    vk_upload_f32(b_src, h_src);
    vk_upload_f32(b_tgt, h_tgt);

    let p_setup = vk_pipe_create(SHADER_OT_SETUP_GPU, 2, 3);
    let ro_s: i64[2] = [b_src, b_tgt];
    let rw_s: i64[3] = [b_a, b_b, b_l];
    vk_pipe_bind(p_setup, ro_s, rw_s);

    let p_sink = vk_pipe_create(SHADER_OT_SINKHORN_GPU, 5, 1);
    let ro_k: i64[5] = [b_a, b_b, b_l, b_src, b_tgt];
    let rw_k: i64[1] = [b_w2];
    vk_pipe_bind(p_sink, ro_k, rw_k);

    for pass in 0..2 {
        vk_cmd_begin_reusable();
        vk_cmd_dispatch(p_setup, n_batches, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_sink, n_batches, 1, 1);
        vk_cmd_end();

        if pass == 0 {
            let _ = vk_cmd_resubmit_timed();
            var h_w2: f32[16] = [0.0; 16];
            vk_download_f32(b_w2, h_w2);
            var w2_sum: f64 = 0.0;
            for b in 0..n_batches { w2_sum += h_w2[b]; }
            print("Goose GPU Nystrom-Sinkhorn verify: w2_sum=", w2_sum, "\n");
        } else {
            let _ = vk_cmd_resubmit_timed();
            var tot_ns: f64 = 0.0;
            for _ in 0..20 { tot_ns += vk_cmd_resubmit_timed(); }
            let ms = (tot_ns / 20.0) / 1.0e6;
            let tflops = (4.0 * n_batches * n_iters * n * n) / (ms * 1.0e9);
            print("Goose GPU Nystrom-Sinkhorn (B=16, N=1024, r=32, 64 iters): ", ms, " ms | ", tflops, " T eff-FLOP/s\n");
        }
    }

    vk_shutdown();
}
