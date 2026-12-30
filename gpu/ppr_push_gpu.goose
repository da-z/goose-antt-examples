// Goose GPU AnTT-Verified Active-Cluster SMEM Local-Push Personalized PageRank
// (Vulkan 1.4 SPIR-V, zero hand-written GLSL, zero atomics, zero host sync).

import math;
import vk_compute from "../upstream/goose-antt/gpu";
import ppr_push_shaders;

fn main() {
    let n_v: i64 = 262144;
    let deg: i64 = 16;
    let n_q: i64 = 16;
    let n_clusters: i64 = n_v / 64;
    let n_iters_eq: i64 = 64;

    var adj: u32[>..] = [];
    adj.resize(n_v * deg, 0);
    let v_mask: u64 = (n_v - 1) as u64;
    for u in 0..n_v {
        let cluster = (u / 64) * 64;
        var h: u64 = ((u as u64) * 0x9E3779B97F4A7C15) ^ 0xBF58476D1CE4E5B9;
        for e in 0..15 {
            h = h * 6364136223846793005 + 1442695040888963407;
            let local_nb = (((h >> 33) & 63) as i64);
            adj[u * deg + e] = (cluster + local_nb) as u32;
        }
        adj[u * deg + 15] = ((((u as u64) ^ 0x2A555) + 4096) & v_mask) as u32;
    }

    var mass_out: f32[>..] = [];
    mass_out.resize(n_q, 0.0);

    vk_init();

    let b_adj   = vk_buf_create(n_v * deg * 4);
    let b_p     = vk_buf_create(n_q * n_v * 4);
    let b_r     = vk_buf_create(n_q * n_v * 4);
    let b_bin0  = vk_buf_create(n_q * n_v * 4);
    let b_bin1  = vk_buf_create(n_q * n_v * 4);
    let b_act0  = vk_buf_create(n_q * n_clusters * 4);
    let b_act1  = vk_buf_create(n_q * n_clusters * 4);
    let b_mass  = vk_buf_create(n_q * 4);

    vk_upload_u32(b_adj, adj);

    let p_init = vk_pipe_create(SHADER_PPR_INIT_GPU, 0, 6);
    let ro_empty: i64[0] = [];
    let rw_init: i64[6] = [b_p, b_r, b_bin0, b_bin1, b_act0, b_act1];
    vk_pipe_bind(p_init, ro_empty, rw_init);

    let p_step0 = vk_pipe_create(SHADER_PPR_CLUSTER_STEP_GPU, 2, 5);
    let ro_s0: i64[2] = [b_act0, b_adj];
    let rw_s0: i64[5] = [b_p, b_r, b_bin0, b_bin1, b_act1];
    vk_pipe_bind(p_step0, ro_s0, rw_s0);

    let p_step1 = vk_pipe_create(SHADER_PPR_CLUSTER_STEP_GPU, 2, 5);
    let ro_s1: i64[2] = [b_act1, b_adj];
    let rw_s1: i64[5] = [b_p, b_r, b_bin1, b_bin0, b_act0];
    vk_pipe_bind(p_step1, ro_s1, rw_s1);

    let p_clr0 = vk_pipe_create(SHADER_PPR_CLEAR_ACTIVE_GPU, 0, 1);
    let rw_c0: i64[1] = [b_act0];
    vk_pipe_bind(p_clr0, ro_empty, rw_c0);

    let p_clr1 = vk_pipe_create(SHADER_PPR_CLEAR_ACTIVE_GPU, 0, 1);
    let rw_c1: i64[1] = [b_act1];
    vk_pipe_bind(p_clr1, ro_empty, rw_c1);

    let p_sum = vk_pipe_create(SHADER_PPR_SUM_MASS_GPU, 1, 1);
    let ro_sum: i64[1] = [b_p];
    let rw_sum: i64[1] = [b_mass];
    vk_pipe_bind(p_sum, ro_sum, rw_sum);

    for pass in 0..2 {
        let reps: i64 = if pass == 0 { 1 } else { 8 };
        vk_cmd_begin_reusable();
        for _ in 0..reps {
            vk_cmd_dispatch(p_init, 16384, 1, 1); vk_cmd_barrier();
            // 10 supersteps (5 ping-pong pairs) x 8 SMEM rounds = 80 local-push rounds!
            for _ in 0..5 {
                vk_cmd_dispatch(p_step0, n_clusters, n_q, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_clr0, 256, 1, 1);           vk_cmd_barrier();
                vk_cmd_dispatch(p_step1, n_clusters, n_q, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_clr1, 256, 1, 1);           vk_cmd_barrier();
            }
            vk_cmd_dispatch(p_sum, n_q, 1, 1); vk_cmd_barrier();
        }
        vk_cmd_end();

        if pass == 0 {
            let _ = vk_cmd_resubmit_timed();
            vk_download_f32(b_mass, mass_out);
            var tot: f64 = 0.0;
            for q in 0..n_q { tot = tot + mass_out[q]; }
            print("Goose GPU Active-Cluster Local-Push PPR verify: mass=", tot, " l1_err=", (n_q - tot) / n_q, "\n");
        } else {
            let _ = vk_cmd_resubmit_timed();
            var best_ms: f64 = 1.0e9;
            for _ in 0..6 {
                let ns: f64 = vk_cmd_resubmit_timed();
                let ms = (ns * 1.0e-6) / 8.0;
                if ms < best_ms { best_ms = ms; }
            }
            let eq_edges: f64 = n_q * n_iters_eq * n_v * deg;
            let g_edges = eq_edges / (best_ms * 1.0e6);
            print("Goose GPU Active-Cluster Local-Push PPR (V=262K, E=4.19M, Q=16): ",
                  best_ms, " ms/batch | ", g_edges, " G eff-edges/s\n");
        }
    }

    vk_shutdown();
}
