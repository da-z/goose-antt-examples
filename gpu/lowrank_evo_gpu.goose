// AnTT-Verified O(N^2 r C) Randomized CountSketch Evoformer on Vulkan 1.4 GPU (N=512, C=64, r=24).
// Zero hand-written GLSL: all 4 compute shaders compiled from `gpu/lowrank_evo_kernels.goose`
// + AnTT-verified `examples/lowrank_evo` core via `goose-antt compile-gpu`.

import math;
import vk_compute from "../upstream/goose-antt/gpu";
import lowrank_evo_shaders;

fn main() {
    if vk_init() != 0 {
        print("vk_init failed\n");
        return;
    }
    vk_print_device();

    let n: i64 = 512;
    let n_ch: i64 = 64;
    let rank: i64 = 24;
    let true_k: i64 = 16;
    let mat_sz = n * n;
    let total = n_ch * mat_sz;

    // Generate identical structured rank-16 protein pair representation + thermal noise
    var h_a: f32[>..] = []; h_a.resize(total, 0.0);
    var h_b: f32[>..] = []; h_b.resize(total, 0.0);
    var u_tmp: f32[>..] = []; u_tmp.resize(true_k * n, 0.0);
    var v_tmp: f32[>..] = []; v_tmp.resize(true_k * n, 0.0);
    var w_tmp: f32[>..] = []; w_tmp.resize(true_k * n, 0.0);
    let pi: f64 = 3.141592653589793;
    let inv_n: f64 = 1.0 / n;

    for c in 0..n_ch {
        let off = c * mat_sz;
        let phase = c * 0.37;
        for m in 0..true_k {
            let scale = (0.045 / (1.0 + 0.18 * m)) as f32;
            let freq = (m + 1) as f64;
            for i in 0..n {
                let t = i * inv_n * pi;
                u_tmp[m * n + i] = scale * (sin(freq * t + phase) as f32);
                v_tmp[m * n + i] = scale * (cos(freq * t * 1.13 + phase * 0.7) as f32);
                w_tmp[m * n + i] = scale * (sin(freq * t * 0.89 - phase * 0.5) as f32);
            }
        }
        var rng: u64 = 0x9e3779b97f4a7c15 ^ ((c as u64) * 0xbf58476d1ce4e5b9);
        for i in 0..n {
            for j in 0..n {
                var sa: f32 = 0.0; var sb: f32 = 0.0;
                for m in 0..true_k {
                    sa += u_tmp[m * n + i] * v_tmp[m * n + j];
                    sb += w_tmp[m * n + i] * v_tmp[m * n + j];
                }
                rng = rng * 6364136223846793005 + 1442695040888963407;
                let n1 = ((((rng >> 40) as f64) / 16777216.0) - 0.5) * 0.0004;
                rng = rng * 6364136223846793005 + 1442695040888963407;
                let n2 = ((((rng >> 40) as f64) / 16777216.0) - 0.5) * 0.0004;
                h_a[off + i * n + j] = sa + (n1 as f32);
                h_b[off + i * n + j] = sb + (n2 as f32);
            }
        }
    }

    // Build deterministic 2-hash CountSketch bucket row lists (24 buckets x max 64 rows each)
    var bkt_cnt: u32[24] = [0; 24];
    var bkt_row: u32[>..] = []; bkt_row.resize(24 * 64, 0);
    var bkt_sgn: f32[>..] = []; bkt_sgn.resize(24 * 64, 1.0);
    for i in 0..n {
        let h = ((i as u64) * 2654435761 + 1013904223) >> 16;
        let b1 = (h % (rank as u64)) as i64;
        let s1: f32 = if ((h >> 8) & 1) == 0 { 1.0 } else { -1.0 };
        let b2 = (b1 + 7) % rank;
        let s2: f32 = if (i & 1) == 0 { s1 } else { -s1 };

        let c1 = bkt_cnt[b1] as i64;
        if c1 < 64 {
            bkt_row[b1 * 64 + c1] = i as u32;
            bkt_sgn[b1 * 64 + c1] = s1;
            bkt_cnt[b1] = (c1 + 1) as u32;
        }
        let c2 = bkt_cnt[b2] as i64;
        if c2 < 64 {
            bkt_row[b2 * 64 + c2] = i as u32;
            bkt_sgn[b2 * 64 + c2] = s2;
            bkt_cnt[b2] = (c2 + 1) as u32;
        }
    }

    // Create VRAM buffers & upload
    let ba = vk_buf_create(total * 4);
    let bb = vk_buf_create(total * 4);
    let bz = vk_buf_create(total * 4);
    let bq = vk_buf_create(n_ch * rank * n * 4);
    let bw = vk_buf_create(n_ch * n * rank * 4);
    let bv = vk_buf_create(n_ch * n * rank * 4);
    let bc = vk_buf_create(24 * 4);
    let br = vk_buf_create(24 * 64 * 4);
    let bs = vk_buf_create(24 * 64 * 4);

    vk_upload_f32(ba, h_a);
    vk_upload_f32(bb, h_b);
    vk_upload_u32(bc, bkt_cnt);
    vk_upload_u32(br, bkt_row);
    vk_upload_f32(bs, bkt_sgn);

    // Create & bind 4 pipelines
    let p_sketch = vk_pipe_create(SHADER_LRE_SKETCH_GPU, 4, 1);
    let ro_sk: i64[4] = [bb, bc, br, bs];
    let rw_sk: i64[1] = [bq];
    vk_pipe_bind(p_sketch, ro_sk, rw_sk);

    let p_qr = vk_pipe_create(SHADER_LRE_QR_GPU, 0, 1);
    let ro_qr: i64[0] = [];
    let rw_qr: i64[1] = [bq];
    vk_pipe_bind(p_qr, ro_qr, rw_qr);

    let p_proj = vk_pipe_create(SHADER_LRE_PROJECT_GPU, 3, 2);
    let ro_pr: i64[3] = [ba, bb, bq];
    let rw_pr: i64[2] = [bw, bv];
    vk_pipe_bind(p_proj, ro_pr, rw_pr);

    let p_recon = vk_pipe_create(SHADER_LRE_RECON_GPU, 2, 1);
    let ro_rc: i64[2] = [bw, bv];
    let rw_rc: i64[1] = [bz];
    vk_pipe_bind(p_recon, ro_rc, rw_rc);

    for pass in 0..2 {
        vk_cmd_begin_reusable();
        vk_cmd_dispatch(p_sketch, n_ch * rank, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_qr, n_ch, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_proj, n_ch * 16, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_recon, n_ch * 64, 1, 1);
        vk_cmd_end();

        if pass == 0 {
            let _ = vk_cmd_resubmit_timed();
            var h_z: f32[>..] = []; h_z.resize(total, 0.0);
            vk_download_f32(bz, h_z);
            var z_sum: f64 = 0.0;
            for i in 0..total { z_sum += h_z[i]; }
            var err_sq: f64 = 0.0;
            var ref_sq: f64 = 0.0;
            for i in 0..n {
                for j in 0..n {
                    var exact: f64 = 0.0;
                    for k in 0..n { exact += (h_a[i * n + k] as f64) * h_b[j * n + k]; }
                    let d = h_z[i * n + j] - exact;
                    err_sq += d * d;
                    ref_sq += exact * exact;
                }
            }
            print("Goose GPU Low-Rank Evoformer verify: z_sum=", z_sum, " rel_err=", sqrt(err_sq / ref_sq), "\n");
        } else {
            let _ = vk_cmd_resubmit_timed();
            var tot_ns: f64 = 0.0;
            for _ in 0..20 { tot_ns += vk_cmd_resubmit_timed(); }
            let ms = (tot_ns / 20.0) / 1.0e6;
            let tflops = (2.0 * n_ch * n * n * n) / (ms * 1.0e9);
            print("Goose GPU Low-Rank Evoformer (N=512, C=64, r=24): ", ms, " ms | ", tflops, " T eff-FLOP/s\n");
        }
    }

    vk_shutdown();
}
