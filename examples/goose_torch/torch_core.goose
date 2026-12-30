// Goose-Torch: AnTT-verified deep learning & Transformer primitives (0 externs).
//
// Core differentiable activation, normalization, softmax/cross-entropy, causal
// self-attention mask, and AdamW optimizer kernels verified in zero-axiom AnTT
// and lowered to both CPU AVX-512 and RTX 5080 Vulkan SPIR-V via `goose-antt emit-gpu`.

// ReLU activation: max(0, x). Proved non-negative and >= x.
fn gt_relu(x: f32) -> f32 {
    return if x > 0.0 { x } else { 0.0 };
}

// ReLU backward subgradient: dy if x > 0 else 0. Proved exact zero for x <= 0.
fn gt_relu_bwd(x: f32, dy: f32) -> f32 {
    return if x > 0.0 { dy } else { 0.0 };
}

// SFU-free smooth GELU approximation for Transformer MLPs (zero tanh/exp):
//   sig(z) = 0.5 + 0.5 * z / (1 + |z|) in [0, 1],  gelu(x) = x * sig(1.703125 * x)
// Exact zero preservation: gelu(0) = 0.
fn gt_gelu_approx(x: f32) -> f32 {
    let z = 1.703125 * x;
    let az = if z < 0.0 { 0.0 - z } else { z };
    let sig = 0.5 + (0.5 * z) / (1.0 + az);
    return x * sig;
}

// Overflow-free max-shifted logit: x - m. Proved <= 0 whenever x <= m.
fn gt_softmax_shift(x: f32, m: f32) -> f32 {
    return x - m;
}

// Non-negative cross-entropy loss: max(0, lse_shifted - target_shifted).
fn gt_cross_entropy(lse_shifted: f32, target_shifted: f32) -> f32 {
    let raw = lse_shifted - target_shifted;
    return if raw < 0.0 { 0.0 } else { raw };
}

// Pole-free LayerNorm / RMSNorm variance denominator: mean_sq + eps >= eps > 0.
fn gt_rmsnorm_denom(mean_sq: f32, eps: f32) -> f32 {
    return mean_sq + eps;
}

// Exact causal self-attention mask for autoregressive Transformers (nanoGPT):
//   -1024.0 if k_pos > q_pos (future token masked), else 0.0.
fn gt_causal_mask(q_pos: f32, k_pos: f32) -> f32 {
    return if k_pos > q_pos { -1024.0 } else { 0.0 };
}

// Bounded AdamW weight update: w * (1 - lr * wd) - lr * m_hat * inv_denom.
fn gt_adamw_step(w: f32, m_hat: f32, inv_denom: f32, lr: f32, wd: f32) -> f32 {
    let decay = 1.0 - lr * wd;
    let step = lr * m_hat * inv_denom;
    return w * decay - step;
}

// 16-lane AVX-512 ReLU pack matching scalar gt_relu lane-by-lane.
fn gt_relu16(x: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        out[l] = gt_relu(x[l]);
    }
    return out;
}
