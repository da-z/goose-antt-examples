// AnTT-Verified Goose GPU Engine: Quantum Chemistry Boys F_0..F_4 (RTX 5080 Vulkan 1.4 SPIR-V).
//
// Uses `gpu/qchem_shaders.goose`, compiled directly from idiomatic Goose (`gpu/qchem_kernels.goose`)
// and the AnTT-verified `examples/quantum_chem` core (`antt-core --kernel proved`, 0 axioms)
// via `goose-antt compile-gpu`. Zero hand-written GLSL.
//
// Evaluates 67.1M ERI quartets x 20 passes = 1.34 BILLION Boys F_0..F_4 evaluations
// on the RTX 5080 using AnTT-verified `[6/6]` Pade + downward recursion and asymptotic branch.

import std;
import vk_compute from "../upstream/goose-antt/gpu";
import qchem_shaders;

fn main() {
    if vk_init() != 0 { print("vk_init failed"); exit(1); }
    vk_print_device();

    let n_threads: i64 = 1048576;
    let n_reps: i64 = 64;
    let n_iters: i64 = 20;
    let pool_n: i64 = 16384;

    var t_pool: f32[>..] = []; t_pool.resize(pool_n, 0.0);
    var out_buf: f32[>..] = []; out_buf.resize(n_threads, 0.0);
    var st: u64 = 0x9e3779b97f4a7c15;
    for k in 0..pool_n {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        let u0: f32 = (st & 0xffffff) * 5.9604645e-8;
        t_pool[k] = u0 * 40.0;
    }

    let b_t = vk_buf_create(pool_n * 4);
    let b_o = vk_buf_create(n_threads * 4);
    let _ = vk_upload_f32(b_t, t_pool);

    let pipe = vk_pipe_create(SHADER_QCHEM_BOYS, 1, 1);
    if pipe < 0 { print("vk_pipe_create failed"); exit(2); }
    let ro: i64[1] = [b_t];
    let rw: i64[1] = [b_o];
    let _ = vk_pipe_bind(pipe, ro, rw);

    let groups = n_threads / 256;
    let _ = vk_dispatch_timed(pipe, groups, 1, 1, 2);
    let dt_ns = vk_dispatch_timed(pipe, groups, 1, 1, n_iters);

    let _ = vk_download_f32(b_o, out_buf);
    var sum16k: f64 = 0.0;
    for k in 0..16384 { sum16k += out_buf[k]; }

    let ms = dt_ns / 1000000.0;
    let total_pts = (n_threads * n_reps * n_iters) as f64;
    let gpts = total_pts / dt_ns;
    var msg: u8[>..] = [];
    format(msg, "Goose GPU (Vulkan SPIR-V, AnTT-verified) | pts=", n_threads * n_reps, "x", n_iters, " | ");
    format_flt(msg, ms, 2);
    format(msg, " ms (");
    format_flt(msg, gpts, 1);
    format(msg, " G pts/s) | sum16k=");
    format_flt(msg, sum16k, 1);
    print(msg);
    vk_shutdown();
}
