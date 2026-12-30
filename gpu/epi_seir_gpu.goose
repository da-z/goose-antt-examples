// AnTT-Verified Goose GPU Engine: Metapopulation SEIR Ensemble (RTX 5080 Vulkan 1.4 SPIR-V).
//
// Uses `gpu/epi_seir_shaders.goose`, compiled directly from idiomatic Goose
// (`gpu/epi_seir_kernels.goose`) and the AnTT-verified `examples/epi_seir` core
// (`antt-core --kernel proved`, zero axioms) via `goose-antt compile-gpu`.
// Zero hand-written GLSL.
//
// Runs 1,048,576 independent scenarios x 365 days = 382.7M region-days on GPU,
// with 2-way Montgomery batch inversion per thread (1 reciprocal per 2 scenarios/day).

import std;
import vk_compute from "../upstream/goose-antt/gpu";
import epi_seir_shaders;

fn main() {
    if vk_init() != 0 { print("vk_init failed"); exit(1); }
    vk_print_device();

    let n_sc: i64 = 1048576;
    let n_days: i64 = 365;
    let n_iters: i64 = 20;

    var beta: f32[>..] = []; beta.resize(n_sc, 0.0);
    var sigma: f32[>..] = []; sigma.resize(n_sc, 0.0);
    var gamma: f32[>..] = []; gamma.resize(n_sc, 0.0);
    var nu: f32[>..] = []; nu.resize(n_sc, 0.0);
    var contact: f32[>..] = []; contact.resize(n_sc, 0.0);
    var vax_eff: f32[>..] = []; vax_eff.resize(n_sc, 0.0);
    var r_out: f32[>..] = []; r_out.resize(n_sc, 0.0);
    var pk_out: f32[>..] = []; pk_out.resize(n_sc, 0.0);

    for k in 0..n_sc {
        beta[k] = 0.25 + (k & 31) * 0.03125;
        sigma[k] = 0.125 + ((k >> 5) & 7) * 0.03125;
        gamma[k] = 0.0625 + ((k >> 8) & 7) * 0.015625;
        nu[k] = ((k >> 11) & 15) * 0.0009765625;
        contact[k] = 0.5 + ((k >> 3) & 15) * 0.0625;
        vax_eff[k] = ((k >> 7) & 15) * 0.03125;
    }

    let b_beta = vk_buf_create(n_sc * 4);
    let b_sigma = vk_buf_create(n_sc * 4);
    let b_gamma = vk_buf_create(n_sc * 4);
    let b_nu = vk_buf_create(n_sc * 4);
    let b_contact = vk_buf_create(n_sc * 4);
    let b_vax = vk_buf_create(n_sc * 4);
    let b_r = vk_buf_create(n_sc * 4);
    let b_pk = vk_buf_create(n_sc * 4);

    let _ = vk_upload_f32(b_beta, beta);
    let _ = vk_upload_f32(b_sigma, sigma);
    let _ = vk_upload_f32(b_gamma, gamma);
    let _ = vk_upload_f32(b_nu, nu);
    let _ = vk_upload_f32(b_contact, contact);
    let _ = vk_upload_f32(b_vax, vax_eff);

    let pipe = vk_pipe_create(SHADER_EPI_SEIR_STEP, 6, 2);
    if pipe < 0 { print("vk_pipe_create failed"); exit(2); }
    let ro: i64[6] = [b_beta, b_sigma, b_gamma, b_nu, b_contact, b_vax];
    let rw: i64[2] = [b_r, b_pk];
    let _ = vk_pipe_bind(pipe, ro, rw);

    let groups = n_sc / 256;
    // Warmup
    let _ = vk_dispatch_timed(pipe, groups, 1, 1, 2);
    // Timed 20 iterations (7.65 BILLION region-days!)
    let dt_ns = vk_dispatch_timed(pipe, groups, 1, 1, n_iters);

    let _ = vk_download_f32(b_r, r_out);
    let _ = vk_download_f32(b_pk, pk_out);

    var r_sum: f64 = 0.0;
    var pk_sum: f64 = 0.0;
    for k in 0..65536 {
        r_sum += r_out[k];
        pk_sum += pk_out[k];
    }

    let ms = dt_ns / 1000000.0;
    let total_rd = (n_sc * n_days * n_iters) as f64;
    let grd = total_rd / dt_ns;
    var msg: u8[>..] = [];
    format(msg, "Goose GPU (Vulkan SPIR-V, AnTT-verified) | sc=", n_sc, "x", n_days, "x", n_iters, " | ");
    format_flt(msg, ms, 2);
    format(msg, " ms (");
    format_flt(msg, grd, 1);
    format(msg, " G reg-days/s) | r_sum64k=");
    format_flt(msg, r_sum, 1);
    format(msg, " | pk_sum64k=");
    format_flt(msg, pk_sum, 1);
    print(msg);
    vk_shutdown();
}
