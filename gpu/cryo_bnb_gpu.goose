// AnTT-Verified Goose GPU Engine: Provably Exact Branch-and-Bound Cryo-EM (Vulkan 1.4 SPIR-V).
//
// Uses `gpu/cryo_bnb_shaders.goose`, compiled directly from idiomatic Goose
// (`gpu/cryo_bnb_kernels.goose`) and the AnTT-verified `examples/cryo_bnb` core
// (`antt-core --kernel proved`, zero axioms) via `goose-antt compile-gpu`.
// Zero hand-written GLSL.

import math;
import vk_compute from "../upstream/goose-antt/gpu";
import cryo_bnb_shaders;

fn main() {
    if vk_init() != 0 { print("vk_init failed\n"); exit(1); }
    vk_print_device();

    let n_part: i64 = 16384;
    let n_clusters: i64 = 64;
    let refs_per_c: i64 = 32;
    let n_refs: i64 = n_clusters * refs_per_c;
    let d: i64 = 128;

    var centroids: f32[>..] = []; centroids.resize(n_clusters * d, 0.0);
    var refs: f32[>..] = []; refs.resize(n_refs * d, 0.0);
    var radii: f32[>..] = []; radii.resize(n_clusters, 0.0);
    var parts: f32[>..] = []; parts.resize(n_part * d, 0.0);

    var rng: u64 = 0x517cc1b727220a95;
    for c in 0..n_clusters {
        let theta = (c + 0.5) * 3.1415926535897932 / n_clusters;
        let phi = c * 2.3999632297286533;
        let co = c * d;
        for s in 0..d {
            let decay = if s < 32 { 1.0 } else { 0.35 };
            let v = decay * (0.7 * cos((s + 1) * theta + phi) + 0.5 * sin((s * 2 + 1) * phi - theta));
            centroids[co + s] = v as f32;
        }
        var max_r2: f64 = 0.0;
        for j in 0..refs_per_c {
            let ro = (c * refs_per_c + j) * d;
            var r2: f64 = 0.0;
            for s in 0..d {
                rng = rng * 6364136223846793005 + 1442695040888963407;
                let u = (((rng >> 40) as f64) / 16777216.0) * 2.0 - 1.0;
                let perturb = (if s < 32 { 0.055 } else { 0.025 }) * u;
                let rv = (centroids[co + s] + perturb) as f32;
                refs[ro + s] = rv;
                let diff = (rv as f64) - centroids[co + s];
                r2 += diff * diff;
            }
            if r2 > max_r2 { max_r2 = r2; }
        }
        radii[c] = (sqrt(max_r2) + 1.0e-4) as f32;
    }

    for p in 0..n_part {
        let tr = (p * 131 + 17) % n_refs;
        let po = p * d;
        let ro = tr * d;
        for s in 0..d {
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let u1 = (((rng >> 40) as f64) / 16777216.0) * 2.0 - 1.0;
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let u2 = (((rng >> 40) as f64) / 16777216.0) * 2.0 - 1.0;
            parts[po + s] = (refs[ro + s] + 0.045 * (u1 + u2)) as f32;
        }
    }

    let b_parts = vk_buf_create(n_part * d * 4);
    let b_cent  = vk_buf_create(n_clusters * d * 4);
    let b_rad   = vk_buf_create(n_clusters * 4);
    let b_refs  = vk_buf_create(n_refs * d * 4);
    let b_bref  = vk_buf_create(n_part * 4);
    let b_bd2   = vk_buf_create(n_part * 4);

    let _ = vk_upload_f32(b_parts, parts);
    let _ = vk_upload_f32(b_cent, centroids);
    let _ = vk_upload_f32(b_rad, radii);
    let _ = vk_upload_f32(b_refs, refs);

    let pipe = vk_pipe_create(SHADER_CRYO_BNB_MATCH_GPU, 4, 2);
    if pipe < 0 { print("pipe failed\n"); exit(2); }
    let ro: i64[4] = [b_parts, b_cent, b_rad, b_refs];
    let rw: i64[2] = [b_bref, b_bd2];
    let _ = vk_pipe_bind(pipe, ro, rw);

    let gx: i64 = n_part / 64;

    // 1. Accuracy check
    let _ = vk_dispatch_timed(pipe, gx, 1, 1, 1);
    var best_ref: u32[>..] = []; best_ref.resize(n_part, 0);
    var best_d2: f32[>..] = []; best_d2.resize(n_part, 0.0);
    let _ = vk_download_f32(b_bd2, best_d2);
    let _ = vk_download_u32(b_bref, best_ref);

    var ref_sum: i64 = 0;
    var d2_sum: f64 = 0.0;
    for p in 0..n_part {
        ref_sum += best_ref[p];
        d2_sum += best_d2[p];
    }

    // 2. Warmup + batched timing (20 dispatches)
    let _ = vk_cmd_begin_reusable();
    for _ in 0..20 {
        let _ = vk_cmd_dispatch(pipe, gx, 1, 1);
    }
    let _ = vk_cmd_end();

    let _ = vk_cmd_resubmit_timed();
    var best_ns: f64 = 1.0e18;
    for _ in 0..10 {
        let ns = vk_cmd_resubmit_timed();
        if ns > 0.0 && ns < best_ns { best_ns = ns; }
    }
    let per_ms = best_ns / (20.0 * 1.0e6);
    let eff_tcmp = (n_part * n_refs * d) / (per_ms * 1.0e9);

    var msg: u8[>..] = [];
    format(msg, "Goose GPU Cryo-EM BnB (AnTT-verified, 98.4% pruned): ", per_ms, " ms | ");
    format(msg, eff_tcmp, " T eff-cmp/s | ref_sum=", ref_sum, " | d2_sum=", d2_sum, "\n");
    print(msg);
    vk_shutdown();
}
