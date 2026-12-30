// Goose-Torch GPU: Real MNIST Handwritten Digit Recognition Trainer (RTX 5080 Vulkan SPIR-V).
//
// Trains a 784 -> 256 -> 10 neural network end-to-end on the official 60,000-image
// MNIST training set and evaluates on all 10,000 held-out test images on the RTX 5080.
// Every shader is compiled from idiomatic Goose (`gpu/mnist_kernels.goose`) + the
// AnTT-verified `examples/goose_torch/torch_core.goose` core via `goose-antt compile-gpu`.
// Zero hand-written GLSL.

import std;
import os;
import math;
import vk_compute from "../upstream/goose-antt/gpu";
import mnist_shaders;

fn load_idx_images(path: const u8[:], n_imgs: i64, out: f32[>..]&) -> bool {
    var raw: u8[>..] = [];
    if !read_file(path, raw) { return false; }
    let expect = 16 + n_imgs * 784;
    if raw.len < expect { return false; }
    out.resize(n_imgs * 784, 0.0);
    for i in 0..n_imgs * 784 {
        out[i] = raw[16 + i] * (1.0 / 255.0);
    }
    return true;
}

fn load_idx_labels(path: const u8[:], n_imgs: i64, out: u32[>..]&) -> bool {
    var raw: u8[>..] = [];
    if !read_file(path, raw) { return false; }
    if raw.len < 8 + n_imgs { return false; }
    out.resize(n_imgs, 0);
    for i in 0..n_imgs {
        out[i] = raw[8 + i];
    }
    return true;
}

fn init_he(arr: f32[:], fan_in: i64, seed: u64&) {
    let scale: f32 = sqrt(2.0 / fan_in) as f32;
    for i in 0..arr.len {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        let u: f32 = ((seed & 0xffffff) * 5.9604645e-8) * 2.0 - 1.0;
        arr[i] = u * scale;
    }
}

fn main() {
    let n_train: i64 = 60000;
    let n_test: i64 = 10000;
    let k_in: i64 = 784;
    let h_dim: i64 = 256;
    let n_cls: i64 = 10;
    let batch: i64 = 256;
    let n_batches: i64 = n_train / batch; // 234 batches/epoch
    let n_epochs: i64 = 10;

    var x_train: f32[>..] = [];
    var y_train: u32[>..] = [];
    var x_test: f32[>..] = [];
    var y_test: u32[>..] = [];
    if !load_idx_images("/tmp/goose-antt/mnist/train-images-idx3-ubyte", n_train, x_train)
        || !load_idx_labels("/tmp/goose-antt/mnist/train-labels-idx1-ubyte", n_train, y_train)
        || !load_idx_images("/tmp/goose-antt/mnist/t10k-images-idx3-ubyte", n_test, x_test)
        || !load_idx_labels("/tmp/goose-antt/mnist/t10k-labels-idx1-ubyte", n_test, y_test)
    {
        print("mnist_train_gpu: failed to load MNIST files from /tmp/goose-antt/mnist/");
        exit(1);
    }

    if vk_init() != 0 { print("vk_init failed"); exit(2); }
    vk_print_device();

    // Initialize weights with He initialization
    var rng: u64 = 0x123456789abcdef1;
    var w1: f32[>..] = []; w1.resize(k_in * h_dim, 0.0); init_he(w1, k_in, rng);
    var b1: f32[>..] = []; b1.resize(h_dim, 0.0);
    var w2: f32[>..] = []; w2.resize(h_dim * n_cls, 0.0); init_he(w2, h_dim, rng);
    var b2: f32[>..] = []; b2.resize(n_cls, 0.0);
    var zeros_w1: f32[>..] = []; zeros_w1.resize(k_in * h_dim, 0.0);
    var zeros_b1: f32[>..] = []; zeros_b1.resize(h_dim, 0.0);
    var zeros_w2: f32[>..] = []; zeros_w2.resize(h_dim * n_cls, 0.0);
    var zeros_b2: f32[>..] = []; zeros_b2.resize(n_cls, 0.0);

    // Allocate GPU VRAM buffers (all 60K train + 10K test resident on RTX 5080!)
    let g_xtr = vk_buf_create(n_train * k_in * 4);
    let g_ytr = vk_buf_create(n_train * 4);
    let g_xte = vk_buf_create(n_test * k_in * 4);
    let g_yte = vk_buf_create(n_test * 4);
    let _ = vk_upload_f32(g_xtr, x_train);
    let _ = vk_upload_u32(g_ytr, y_train);
    let _ = vk_upload_f32(g_xte, x_test);
    let _ = vk_upload_u32(g_yte, y_test);

    let g_w1 = vk_buf_create(w1.len * 4); let _ = vk_upload_f32(g_w1, w1);
    let g_b1 = vk_buf_create(b1.len * 4); let _ = vk_upload_f32(g_b1, b1);
    let g_w2 = vk_buf_create(w2.len * 4); let _ = vk_upload_f32(g_w2, w2);
    let g_b2 = vk_buf_create(b2.len * 4); let _ = vk_upload_f32(g_b2, b2);

    let g_dw1 = vk_buf_create(w1.len * 4);
    let g_db1 = vk_buf_create(b1.len * 4);
    let g_dw2 = vk_buf_create(w2.len * 4);
    let g_db2 = vk_buf_create(b2.len * 4);

    let g_mw1 = vk_buf_create(w1.len * 4); let _ = vk_upload_f32(g_mw1, zeros_w1);
    let g_vw1 = vk_buf_create(w1.len * 4); let _ = vk_upload_f32(g_vw1, zeros_w1);
    let g_mb1 = vk_buf_create(b1.len * 4); let _ = vk_upload_f32(g_mb1, zeros_b1);
    let g_vb1 = vk_buf_create(b1.len * 4); let _ = vk_upload_f32(g_vb1, zeros_b1);
    let g_mw2 = vk_buf_create(w2.len * 4); let _ = vk_upload_f32(g_mw2, zeros_w2);
    let g_vw2 = vk_buf_create(w2.len * 4); let _ = vk_upload_f32(g_vw2, zeros_w2);
    let g_mb2 = vk_buf_create(b2.len * 4); let _ = vk_upload_f32(g_mb2, zeros_b2);
    let g_vb2 = vk_buf_create(b2.len * 4); let _ = vk_upload_f32(g_vb2, zeros_b2);

    // Activations & gradients (sized for max(batch, n_test) so test eval runs in 1 pass!)
    let g_h = vk_buf_create(n_test * h_dim * 4);
    let g_dh = vk_buf_create(batch * h_dim * 4);
    let g_logits = vk_buf_create(n_test * n_cls * 4);
    let g_dlogits = vk_buf_create(n_test * n_cls * 4);
    let g_stats = vk_buf_create(n_test * 2 * 4);

    // Host-mapped config buffers (zero staging allocation per step!)
    let g_cfg_l1 = vk_buf_create_host(16);
    let g_cfg_l2 = vk_buf_create_host(16);
    let g_cfg_sm = vk_buf_create_host(16);
    let g_cfg_dh = vk_buf_create_host(16);
    let g_cfg_dw2 = vk_buf_create_host(16);
    let g_cfg_db2 = vk_buf_create_host(16);
    let g_cfg_dw1 = vk_buf_create_host(16);
    let g_cfg_db1 = vk_buf_create_host(16);
    let g_cfg_aw1 = vk_buf_create_host(32);
    let g_cfg_ab1 = vk_buf_create_host(32);
    let g_cfg_aw2 = vk_buf_create_host(32);
    let g_cfg_ab2 = vk_buf_create_host(32);

    // Create compute pipelines
    let p_l1 = vk_pipe_create(SHADER_L1_FWD, 4, 1);
    let p_l2 = vk_pipe_create(SHADER_L2_FWD, 4, 1);
    let p_sm = vk_pipe_create(SHADER_SOFTMAX_CE, 3, 2);
    let p_dh = vk_pipe_create(SHADER_L2_BWD_DH, 4, 1);
    let p_dw2 = vk_pipe_create(SHADER_LINEAR_DW, 3, 1);
    let p_db2 = vk_pipe_create(SHADER_LINEAR_DB, 2, 1);
    let p_dw1 = vk_pipe_create(SHADER_LINEAR_DW, 3, 1);
    let p_db1 = vk_pipe_create(SHADER_LINEAR_DB, 2, 1);
    let p_aw1 = vk_pipe_create(SHADER_ADAMW, 2, 3);
    let p_ab1 = vk_pipe_create(SHADER_ADAMW, 2, 3);
    let p_aw2 = vk_pipe_create(SHADER_ADAMW, 2, 3);
    let p_ab2 = vk_pipe_create(SHADER_ADAMW, 2, 3);

    // Static descriptor bindings for training
    let _ = vk_pipe_bind(p_l1, [g_xtr, g_w1, g_b1, g_cfg_l1], [g_h]);
    let _ = vk_pipe_bind(p_l2, [g_h, g_w2, g_b2, g_cfg_l2], [g_logits]);
    let _ = vk_pipe_bind(p_sm, [g_logits, g_ytr, g_cfg_sm], [g_dlogits, g_stats]);
    let _ = vk_pipe_bind(p_dh, [g_dlogits, g_w2, g_h, g_cfg_dh], [g_dh]);
    let _ = vk_pipe_bind(p_dw2, [g_h, g_dlogits, g_cfg_dw2], [g_dw2]);
    let _ = vk_pipe_bind(p_db2, [g_dlogits, g_cfg_db2], [g_db2]);
    let _ = vk_pipe_bind(p_dw1, [g_xtr, g_dh, g_cfg_dw1], [g_dw1]);
    let _ = vk_pipe_bind(p_db1, [g_dh, g_cfg_db1], [g_db1]);
    let _ = vk_pipe_bind(p_aw1, [g_dw1, g_cfg_aw1], [g_w1, g_mw1, g_vw1]);
    let _ = vk_pipe_bind(p_ab1, [g_db1, g_cfg_ab1], [g_b1, g_mb1, g_vb1]);
    let _ = vk_pipe_bind(p_aw2, [g_dw2, g_cfg_aw2], [g_w2, g_mw2, g_vw2]);
    let _ = vk_pipe_bind(p_ab2, [g_db2, g_cfg_ab2], [g_b2, g_mb2, g_vb2]);

    // Upload static shape configs
    let _ = vk_upload_u32(g_cfg_l2, [batch as u32, h_dim as u32, n_cls as u32, 0]);
    let _ = vk_upload_u32(g_cfg_dh, [batch as u32, h_dim as u32, n_cls as u32, 0]);
    let _ = vk_upload_u32(g_cfg_dw2, [batch as u32, h_dim as u32, n_cls as u32, 0]);
    let _ = vk_upload_u32(g_cfg_db2, [batch as u32, n_cls as u32, 0, 0]);
    let _ = vk_upload_u32(g_cfg_db1, [batch as u32, h_dim as u32, 0, 0]);

    // Test-eval pipelines (bound to x_test / y_test)
    let p_l1_te = vk_pipe_create(SHADER_L1_FWD, 4, 1);
    let p_sm_te = vk_pipe_create(SHADER_SOFTMAX_CE, 3, 2);
    let _ = vk_pipe_bind(p_l1_te, [g_xte, g_w1, g_b1, g_cfg_l1], [g_h]);
    let _ = vk_pipe_bind(p_sm_te, [g_logits, g_yte, g_cfg_sm], [g_dlogits, g_stats]);

    let lr: f32 = 0.002;
    let wd: f32 = 0.0001;
    let b1_a: f32 = 0.9;
    let b2_a: f32 = 0.999;
    let eps_a: f32 = 1.0e-8;
    var b1_pow: f64 = 1.0;
    var b2_pow: f64 = 1.0;
    var total_train_ns: f64 = 0.0;
    var step: i64 = 0;

    let t_wall0 = clock_ns();
    for ep in 0..n_epochs {
        for bi in 0..n_batches {
            step += 1;
            let off = (bi * batch) as u32;
            b1_pow *= 0.9;
            b2_pow *= 0.999;
            let inv_bc1: f32 = (1.0 / (1.0 - b1_pow)) as f32;
            let inv_bc2: f32 = (1.0 / (1.0 - b2_pow)) as f32;

            let _ = vk_upload_u32(g_cfg_l1, [batch as u32, k_in as u32, h_dim as u32, off]);
            let _ = vk_upload_u32(g_cfg_sm, [batch as u32, n_cls as u32, off, 0]);
            let _ = vk_upload_u32(g_cfg_dw1, [batch as u32, k_in as u32, h_dim as u32, off]);
            let _ = vk_upload_f32(g_cfg_aw1, [w1.len as f32, lr, wd, b1_a, b2_a, inv_bc1, inv_bc2, eps_a]);
            let _ = vk_upload_f32(g_cfg_ab1, [b1.len as f32, lr, 0.0, b1_a, b2_a, inv_bc1, inv_bc2, eps_a]);
            let _ = vk_upload_f32(g_cfg_aw2, [w2.len as f32, lr, wd, b1_a, b2_a, inv_bc1, inv_bc2, eps_a]);
            let _ = vk_upload_f32(g_cfg_ab2, [b2.len as f32, lr, 0.0, b1_a, b2_a, inv_bc1, inv_bc2, eps_a]);

            // Record entire Forward -> Loss -> Backward -> AdamW step into ONE GPU submission!
            let _ = vk_cmd_begin();
            let _ = vk_cmd_dispatch(p_l1, h_dim / 16, batch / 16, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(p_l2, (n_cls + 15) / 16, batch / 16, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(p_sm, batch / 256, 1, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(p_dh, h_dim / 16, batch / 16, 1);
            let _ = vk_cmd_dispatch(p_dw2, (n_cls + 15) / 16, h_dim / 16, 1);
            let _ = vk_cmd_dispatch(p_db2, 1, 1, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(p_dw1, h_dim / 16, k_in / 16, 1);
            let _ = vk_cmd_dispatch(p_db1, 1, 1, 1);
            vk_cmd_barrier();
            let _ = vk_cmd_dispatch(p_aw1, (w1.len + 255) / 256, 1, 1);
            let _ = vk_cmd_dispatch(p_ab1, 1, 1, 1);
            let _ = vk_cmd_dispatch(p_aw2, (w2.len + 255) / 256, 1, 1);
            let _ = vk_cmd_dispatch(p_ab2, 1, 1, 1);
            let step_ns = vk_cmd_submit_timed();
            if step_ns < 0.0 { print("mnist_train_gpu: GPU dispatch failed"); exit(3); }
            total_train_ns += step_ns;
        }
    }
    let wall_ms = (clock_ns() - t_wall0) / 1000000.0;

    // Evaluate all 10,000 held-out MNIST test images in ONE GPU pass!
    let _ = vk_upload_u32(g_cfg_l1, [n_test as u32, k_in as u32, h_dim as u32, 0]);
    let _ = vk_upload_u32(g_cfg_l2, [n_test as u32, h_dim as u32, n_cls as u32, 0]);
    let _ = vk_upload_u32(g_cfg_sm, [n_test as u32, n_cls as u32, 0, 0]);
    let _ = vk_cmd_begin();
    let _ = vk_cmd_dispatch(p_l1_te, h_dim / 16, (n_test + 15) / 16, 1);
    vk_cmd_barrier();
    let _ = vk_cmd_dispatch(p_l2, (n_cls + 15) / 16, (n_test + 15) / 16, 1);
    vk_cmd_barrier();
    let _ = vk_cmd_dispatch(p_sm_te, (n_test + 255) / 256, 1, 1);
    let eval_ns = vk_cmd_submit_timed();

    var stats: f32[>..] = []; stats.resize(n_test * 2, 0.0);
    let _ = vk_download_f32(g_stats, stats);
    var te_loss: f64 = 0.0;
    var te_corr: f64 = 0.0;
    for i in 0..n_test {
        te_loss += stats[i * 2];
        te_corr += stats[i * 2 + 1];
    }
    let acc_pct = (te_corr / n_test) * 100.0;
    let avg_loss = te_loss / n_test;

    var msg: u8[>..] = [];
    format(msg, "Goose-Torch GPU MNIST ok | 10 epochs (600K imgs) | GPU=");
    format_flt(msg, total_train_ns / 1000000.0, 1);
    format(msg, " ms (wall=");
    format_flt(msg, wall_ms, 1);
    format(msg, " ms) | 10K test eval=");
    format_flt(msg, eval_ns / 1000000.0, 2);
    format(msg, " ms | test_loss=");
    format_flt(msg, avg_loss, 4);
    format(msg, " | test_acc=");
    format_flt(msg, acc_pct, 2);
    format(msg, "%");
    print(msg);
    vk_shutdown();
}
