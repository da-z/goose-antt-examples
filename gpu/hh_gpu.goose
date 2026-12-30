// AnTT-Verified Goose GPU Engine: Hodgkin-Huxley Spiking Network (RTX 5080 Vulkan 1.4 SPIR-V).
//
// Uses `gpu/hh_shaders.goose`, compiled directly from idiomatic Goose (`gpu/hh_kernels.goose`)
// and the AnTT-verified `examples/hodgkin_huxley` core (`antt-core --kernel proved`, 0 axioms)
// via `goose-antt compile-gpu`. Zero hand-written GLSL.
//
// Runs 262,144 neurons x 2,000 steps = 524.3M neuron-steps per dispatch (x 4 iters = 2.10B)
// with ZERO expf/SFU calls, 3-way Montgomery batch inversion, and AnTT-proved unclamped
// [0, 1] gating (`gate_step_rat`).

import std;
import vk_compute from "../upstream/goose-antt/gpu";
import hh_shaders;

fn main() {
    if vk_init() != 0 { print("vk_init failed"); exit(1); }
    vk_print_device();

    let n_neurons: i64 = 262144;
    let n_steps: i64 = 2000;
    let n_iters: i64 = 4;

    var i_ext: f32[>..] = []; i_ext.resize(n_neurons, 0.0);
    var v_out: f32[>..] = []; v_out.resize(n_neurons, 0.0);
    var spk_out: f32[>..] = []; spk_out.resize(n_neurons, 0.0);
    for k in 0..n_neurons {
        i_ext[k] = 5.0 + (k & 15) * 1.0;
    }

    let b_ie = vk_buf_create(n_neurons * 4);
    let b_v = vk_buf_create(n_neurons * 4);
    let b_s = vk_buf_create(n_neurons * 4);
    let _ = vk_upload_f32(b_ie, i_ext);

    let pipe = vk_pipe_create(SHADER_HH_STEP, 1, 2);
    if pipe < 0 { print("vk_pipe_create failed"); exit(2); }
    let ro: i64[1] = [b_ie];
    let rw: i64[2] = [b_v, b_s];
    let _ = vk_pipe_bind(pipe, ro, rw);

    let groups = n_neurons / 256;
    let _ = vk_dispatch_timed(pipe, groups, 1, 1, 1);
    let dt_ns = vk_dispatch_timed(pipe, groups, 1, 1, n_iters);

    let _ = vk_download_f32(b_s, spk_out);
    var spk64k: f64 = 0.0;
    for k in 0..65536 { spk64k += spk_out[k]; }

    let ms = dt_ns / 1000000.0;
    let total_ns = (n_neurons * n_steps * n_iters) as f64;
    let bns = total_ns / dt_ns;
    var msg: u8[>..] = [];
    format(msg, "Goose GPU (Vulkan SPIR-V, AnTT-verified) | N=", n_neurons, "x", n_steps, "x", n_iters, " | ");
    format_flt(msg, ms, 2);
    format(msg, " ms (");
    format_flt(msg, bns, 1);
    format(msg, " B neuron-steps/s) | spk64k=");
    format_flt(msg, spk64k, 0);
    print(msg);
    vk_shutdown();
}
