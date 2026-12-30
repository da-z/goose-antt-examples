// AnTT-Verified Goose GPU Engine: Cryo-EM 3D Orientation Matching (RTX 5080 Vulkan 1.4 SPIR-V).
//
// Uses `gpu/cryo_em_shaders.goose`, compiled directly from idiomatic Goose (`gpu/cryo_em_kernels.goose`)
// and the AnTT-verified `examples/cryo_em` core (`antt-core --kernel proved`, 0 axioms) via
// `goose-antt compile-gpu`. Zero hand-written GLSL.
//
// Runs 16,384 noisy CTF-modulated Cryo-EM particles x 1,024 reference projections x 256 Fourier
// shells = 4.29 BILLION CTF-weighted comparisons per E-step using fused 32x64 Vec4 dual-GEMM!

import std;
import math;
import vk_compute from "../upstream/goose-antt/gpu";
import cryo_em_shaders;

fn main() {
    if vk_init() != 0 { print("vk_init failed"); exit(1); }
    vk_print_device();

    let n_part: i64 = 16384;
    let n_refs: i64 = 1024;
    let d: i64 = 256;
    let n_reps: i64 = 20;

    var s2: f32[>..] = []; s2.resize(d, 0.0);
    for k in 0..d { s2[k] = (k as f32) / d; }

    var obs: f32[>..] = []; obs.resize(n_part * d, 0.0);
    var ctf: f32[>..] = []; ctf.resize(n_part * d, 0.0);
    var refs: f32[>..] = []; refs.resize(d * n_refs, 0.0);
    var refs_sq: f32[>..] = []; refs_sq.resize(d * n_refs, 0.0);
    var true_ref: u32[>..] = []; true_ref.resize(n_part, 0);

    var st: u64 = 0x9e3779b97f4a7c15;
    for r in 0..n_refs {
        for k in 0..d {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            let v: f32 = ((st & 0xffff) * (1.0 / 32768.0) - 1.0) * 0.5;
            refs[k * n_refs + r] = v;
            refs_sq[k * n_refs + r] = v * v;
        }
    }
    for p in 0..n_part {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        let c_def: f32 = 2.0 + (st & 0xffff) * (8.0 / 65536.0);
        let tr = (p * 37 + 13) % n_refs;
        true_ref[p] = tr as u32;
        let pbase = p * d;
        for k in 0..d {
            let chi: f32 = (c_def - 2.5 * s2[k]) * s2[k];
            let amp: f32 = -((1.0 - 0.07) * sin(chi) + 0.07 * cos(chi));
            let c: f32 = amp / (1.0 + 4.0 * s2[k]);
            ctf[pbase + k] = c;
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            let noise: f32 = ((st & 0xffff) * (1.0 / 32768.0) - 1.0) * 0.15;
            obs[pbase + k] = c * refs[k * n_refs + tr] + noise;
        }
    }

    let b_obs = vk_buf_create(n_part * d * 4); let _ = vk_upload_f32(b_obs, obs);
    let b_ctf = vk_buf_create(n_part * d * 4); let _ = vk_upload_f32(b_ctf, ctf);
    let b_refs = vk_buf_create(d * n_refs * 4); let _ = vk_upload_f32(b_refs, refs);
    let b_refs2 = vk_buf_create(d * n_refs * 4); let _ = vk_upload_f32(b_refs2, refs_sq);
    let b_cfg = vk_buf_create(12);
    let cfg: u32[3] = [n_part as u32, d as u32, n_refs as u32];
    let _ = vk_upload_u32(b_cfg, cfg);

    let b_oc = vk_buf_create(n_part * d * 4);
    let b_c2 = vk_buf_create(n_part * d * 4);
    let b_norm = vk_buf_create(n_part * 4);
    let b_dist = vk_buf_create(n_part * n_refs * 4);
    let b_bref = vk_buf_create(n_part * 4);
    let b_bll = vk_buf_create(n_part * 4);

    let p_prep = vk_pipe_create(SHADER_CRYO_PREP_PARTICLES, 3, 3);
    let ro_pr: i64[3] = [b_obs, b_ctf, b_cfg];
    let rw_pr: i64[3] = [b_oc, b_c2, b_norm];
    let _ = vk_pipe_bind(p_prep, ro_pr, rw_pr);

    let p_dist = vk_pipe_create(SHADER_CRYO_SQDIFF_TILED, 6, 1);
    let ro_di: i64[6] = [b_oc, b_c2, b_refs, b_refs2, b_norm, b_cfg];
    let rw_di: i64[1] = [b_dist];
    let _ = vk_pipe_bind(p_dist, ro_di, rw_di);

    let p_best = vk_pipe_create(SHADER_CRYO_BEST_ORIENT, 2, 2);
    let ro_be: i64[2] = [b_dist, b_cfg];
    let rw_be: i64[2] = [b_bref, b_bll];
    let _ = vk_pipe_bind(p_best, ro_be, rw_be);

    // Record reusable full E-step command buffer (prep -> 32x64 tiled dual-GEMM -> best orient)
    let _ = vk_cmd_begin_reusable();
    let _ = vk_cmd_dispatch(p_prep, n_part, 1, 1);
    vk_cmd_barrier();
    let _ = vk_cmd_dispatch(p_dist, n_refs / 64, n_part / 32, 1);
    vk_cmd_barrier();
    let _ = vk_cmd_dispatch(p_best, n_part, 1, 1);
    let _ = vk_cmd_end();

    // Warm up 2x, then time n_reps full E-steps
    var total_ns: f64 = 0.0;
    for rep in 0..(n_reps + 2) {
        let dt = vk_cmd_resubmit_timed();
        if rep >= 2 { total_ns += dt; }
    }

    var best_ref: u32[>..] = []; best_ref.resize(n_part, 0);
    var best_ll: f32[>..] = []; best_ll.resize(n_part, 0.0);
    let _ = vk_download_u32(b_bref, best_ref);
    let _ = vk_download_f32(b_bll, best_ll);

    var hits: i64 = 0;
    var ll_sum: f64 = 0.0;
    for p in 0..n_part {
        if best_ref[p] == true_ref[p] { hits += 1; }
        ll_sum += best_ll[p];
    }

    let avg_ms = total_ns / n_reps / 1000000.0;
    let total_cmp = (n_part * n_refs * d) as f64;
    let tcmp_s = total_cmp / (avg_ms * 1000000000.0);
    let acc_pct = (hits * 100.0) / n_part;
    var msg: u8[>..] = [];
    format(msg, "Goose GPU Cryo-EM (Vulkan SPIR-V, AnTT-verified) | P=", n_part, " R=", n_refs, " D=", d, " | ");
    format_flt(msg, avg_ms, 2);
    format(msg, " ms (");
    format_flt(msg, tcmp_s, 2);
    format(msg, " T cmp/s) | acc=");
    format_flt(msg, acc_pct, 2);
    format(msg, "% | ll_sum=");
    format_flt(msg, ll_sum, 1);
    print(msg);
    vk_shutdown();
}
