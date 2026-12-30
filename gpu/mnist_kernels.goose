// Idiomatic Goose GPU kernels for MNIST Handwritten Digit Recognition (784 -> 256 -> 10).
//
// Type-checked by `goose check` AND transpiled directly to Vulkan 1.4 SPIR-V
// via `goose-antt compile-gpu` using the AnTT-verified `examples/goose_torch` core.

import gpu_lang;
import torch_core from "../examples/goose_torch";

// 1. Forward Layer 1: H[b, j] = gt_relu(sum_k X[off + b, k] * W1[k, j] + b1[j])
fn l1_fwd(X: const f32[:], W1: const f32[:], b1: const f32[:], cfg: const u32[:], H: f32[:]) {
    gpu_workgroup(16, 16, 1);
    var sA: f32[256] = [0.0; 256];
    var sB: f32[256] = [0.0; 256];
    let B: u32 = cfg[0];
    let K: u32 = cfg[1];
    let N: u32 = cfg[2];
    let off: u32 = cfg[3];
    let row: u32 = gpu_gid_y();
    let col: u32 = gpu_gid_x();
    let lr: u32 = gpu_ly();
    let lc: u32 = gpu_lx();
    var acc: f32 = 0.0;
    var t: u32 = 0;
    while t < K {
        sA[lr * 16 + lc] = if row < B && t + lc < K { X[(off + row) * K + (t + lc)] } else { 0.0 };
        sB[lr * 16 + lc] = if t + lr < K && col < N { W1[(t + lr) * N + col] } else { 0.0 };
        gpu_barrier();
        for k in 0..16 {
            acc += sA[lr * 16 + k] * sB[k * 16 + lc];
        }
        gpu_barrier();
        t += 16;
    }
    if row < B && col < N {
        H[row * N + col] = gt_relu(acc + b1[col]);
    }
}

// 2. Forward Layer 2: Logits[b, c] = sum_j H[b, j] * W2[j, c] + b2[c]
fn l2_fwd(H: const f32[:], W2: const f32[:], b2: const f32[:], cfg: const u32[:], Logits: f32[:]) {
    gpu_workgroup(16, 16, 1);
    let B: u32 = cfg[0];
    let K: u32 = cfg[1];
    let N: u32 = cfg[2];
    let row: u32 = gpu_gid_y();
    let col: u32 = gpu_gid_x();
    if row >= B || col >= N { return; }
    var acc: f32 = b2[col];
    let hbase: u32 = row * K;
    for k in 0..K {
        acc += H[hbase + k] * W2[k * N + col];
    }
    Logits[row * N + col] = acc;
}

// 3. Fused Softmax + Cross-Entropy Forward & Backward (AnTT gt_softmax_shift & gt_cross_entropy)
fn softmax_ce(
    Logits: const f32[:],
    Y: const u32[:],
    cfg: const u32[:],
    dLogits: f32[:],
    stats: f32[:],
) {
    gpu_workgroup(256, 1, 1);
    let B: u32 = cfg[0];
    let C: u32 = cfg[1];
    let off: u32 = cfg[2];
    let b: u32 = gpu_gid_x();
    if b >= B { return; }
    let base: u32 = b * C;
    var mx: f32 = Logits[base];
    var best: u32 = 0;
    for c in 1..C {
        let v: f32 = Logits[base + c];
        if v > mx {
            mx = v;
            best = c;
        }
    }
    var sum_e: f32 = 0.0;
    for c in 0..C {
        let sh: f32 = gt_softmax_shift(Logits[base + c], mx);
        let e: f32 = gpu_exp(sh);
        dLogits[base + c] = e;
        sum_e += e;
    }
    let y: u32 = Y[off + b];
    let lse: f32 = gpu_log(sum_e);
    let target_sh: f32 = gt_softmax_shift(Logits[base + y], mx);
    stats[b * 2] = gt_cross_entropy(lse, target_sh);
    stats[b * 2 + 1] = if best == y { 1.0 } else { 0.0 };

    let inv_s: f32 = 1.0 / sum_e;
    let inv_b: f32 = 1.0 / B;
    for c in 0..C {
        let p: f32 = dLogits[base + c] * inv_s;
        let one_hot: f32 = if c == y { 1.0 } else { 0.0 };
        dLogits[base + c] = (p - one_hot) * inv_b;
    }
}

// 4. Backward Layer 2: dH = gt_relu_bwd(H, dLogits @ W2^T)
fn l2_bwd_dh(dLogits: const f32[:], W2: const f32[:], H: const f32[:], cfg: const u32[:], dH: f32[:]) {
    gpu_workgroup(16, 16, 1);
    let B: u32 = cfg[0];
    let Hdim: u32 = cfg[1];
    let C: u32 = cfg[2];
    let row: u32 = gpu_gid_y();
    let col: u32 = gpu_gid_x();
    if row >= B || col >= Hdim { return; }
    var acc: f32 = 0.0;
    let dbase: u32 = row * C;
    let wbase: u32 = col * C;
    for c in 0..C {
        acc += dLogits[dbase + c] * W2[wbase + c];
    }
    dH[row * Hdim + col] = gt_relu_bwd(H[row * Hdim + col], acc);
}

// 5. Generic Linear dW = A^T @ dY (with optional batch offset into A)
fn linear_dw(A: const f32[:], dY: const f32[:], cfg: const u32[:], dW: f32[:]) {
    gpu_workgroup(16, 16, 1);
    let B: u32 = cfg[0];
    let K: u32 = cfg[1];
    let N: u32 = cfg[2];
    let a_off: u32 = cfg[3];
    let k: u32 = gpu_gid_y();
    let n: u32 = gpu_gid_x();
    if k >= K || n >= N { return; }
    var acc: f32 = 0.0;
    for b in 0..B {
        acc += A[(a_off + b) * K + k] * dY[b * N + n];
    }
    dW[k * N + n] = acc;
}

// 6. Bias gradient db[n] = sum_b dY[b, n]
fn linear_db(dY: const f32[:], cfg: const u32[:], db: distinct f32[:]) {
    gpu_workgroup(256, 1, 1);
    let B: u32 = cfg[0];
    let N: u32 = cfg[1];
    par for n in 0..N {
        var acc: f32 = 0.0;
        for b in 0..B {
            acc += dY[b * N + n];
        }
        db[n] = acc;
    }
}

// 7. AnTT-Verified AdamW Parameter Update (gt_adamw_step)
fn adamw(
    grad: const f32[:],
    cfg: const f32[:],
    W: distinct f32[:],
    M: distinct f32[:],
    V: distinct f32[:],
) {
    gpu_workgroup(256, 1, 1);
    let n: u32 = cfg[0] as u32;
    par for i in 0..n {
        let lr: f32 = cfg[1];
        let wd: f32 = cfg[2];
        let b1: f32 = cfg[3];
        let b2: f32 = cfg[4];
        let inv_bc1: f32 = cfg[5];
        let inv_bc2: f32 = cfg[6];
        let eps: f32 = cfg[7];
        let g: f32 = grad[i];
        let m: f32 = b1 * M[i] + (1.0 - b1) * g;
        let v: f32 = b2 * V[i] + (1.0 - b2) * g * g;
        M[i] = m;
        V[i] = v;
        let m_hat: f32 = m * inv_bc1;
        let v_hat: f32 = v * inv_bc2;
        let inv_denom: f32 = 1.0 / (gpu_sqrt(v_hat) + eps);
        W[i] = gt_adamw_step(W[i], m_hat, inv_denom, lr, wd);
    }
}
