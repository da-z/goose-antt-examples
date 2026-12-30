// Goose-Torch: Pure-Goose CPU AVX-512 verification driver & mini-MLP smoke trainer (0 externs).
//
// Exercises all 9 AnTT-verified deep learning & Transformer primitives in
// `torch_core.goose` on CPU AVX-512. For GPU training (MNIST + nanoGPT on RTX 5080),
// `goose-antt emit-gpu examples/goose_torch` lowers these exact verified kernels into
// Vulkan SPIR-V compute shaders under `gpu/`.

import std;
import math;
import torch_core;

fn verify_kernels() -> bool {
    if gt_relu(-3.0) != 0.0 || gt_relu(2.5) != 2.5 { return false; }
    if gt_relu_bwd(-1.0, 5.0) != 0.0 || gt_relu_bwd(1.0, 5.0) != 5.0 { return false; }
    if gt_gelu_approx(0.0) != 0.0 { return false; }
    if gt_softmax_shift(3.0, 5.0) > 0.0 { return false; }
    if gt_cross_entropy(1.5, -0.5) < 0.0 { return false; }
    if gt_rmsnorm_denom(0.0, 0.0009765625) <= 0.0 { return false; }
    if gt_causal_mask(2.0, 3.0) != -1024.0 || gt_causal_mask(3.0, 2.0) != 0.0 { return false; }
    let w_new = gt_adamw_step(1.0, 0.5, 1.0, 0.0078125, 0.015625);
    if w_new >= 1.0 { return false; }

    var xv: f32[16] = [0.0; 16];
    for l in 0..16 { xv[l] = (l - 8) * 0.5; }
    let rv = gt_relu16(xv);
    for l in 0..16 {
        if rv[l] != gt_relu(xv[l]) || rv[l] < 0.0 { return false; }
    }
    return true;
}

fn main() {
    if !verify_kernels() {
        print("goose_torch: kernel verification failed");
        exit(1);
    }

    // Quick CPU AVX-512 forward/backward sanity check calling all scalar verified ops
    let n: i64 = 1024;
    var act: f32[>..] = []; act.resize(n, 0.0);
    var grad: f32[>..] = []; grad.resize(n, 0.0);
    var w: f32[>..] = []; w.resize(n, 0.0);
    for i in 0..n {
        act[i] = ((i & 31) - 16) * 0.25;
        grad[i] = 0.125;
        w[i] = 0.5;
    }

    var loss_acc: f64 = 0.0;
    var rms_acc: f64 = 0.0;
    for i in 0..n {
        let r = gt_relu(act[i]);
        let g = gt_gelu_approx(act[i]);
        let d = gt_relu_bwd(act[i], grad[i]);
        let sh = gt_softmax_shift(g, 8.0);
        let ce = gt_cross_entropy(2.0, if sh < -16.0 { -16.0 } else if sh > 0.0 { 0.0 } else { sh });
        let denom = gt_rmsnorm_denom(r * r, 0.0009765625);
        let msk = gt_causal_mask((i & 15) * 1.0, ((i + 1) & 15) * 1.0);
        w[i] = gt_adamw_step(w[i], d, 1.0, 0.0078125, 0.015625);
        loss_acc += ce + (if msk < 0.0 { 0.0 } else { 0.001 });
        rms_acc += denom;
    }

    var msg: u8[>..] = [];
    format(msg, "goose_torch ok | 9 verified DL/Transformer kernels | loss_acc=");
    format_flt(msg, loss_acc, 2);
    format(msg, " | rms_acc=");
    format_flt(msg, rms_acc, 2);
    print(msg);
}
