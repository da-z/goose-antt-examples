// Idiomatic Goose GPU Kernels for Karpathy nanoGPT (2-layer Pre-LN Transformer).
//
// ALL 21 GPU compute kernels (vec4 32x64 K=32 GEMMs, Split-K=16 dW, fused GEMM+Add,
// fused GEMM+GELU, fused dX+GELU_bwd, 1-pass 4-way split FlashAttention, 1-warp RMSNorm,
// Cross-Entropy, vec4 AdamW) are written in pure Goose and compiled directly to
// Vulkan 1.4 SPIR-V by `goose-antt compile-gpu`, embedding the zero-axiom AnTT-verified
// kernels from `examples/goose_torch/` (`gt_rmsnorm_denom`, `gt_causal_mask`,
// `gt_softmax_shift`, `gt_gelu_approx`, `gt_cross_entropy`, `gt_adamw_step`).

import gpu_lang;
import torch_core from "../examples/goose_torch";

fn gelu4(v: Vec4) -> Vec4 {
    return vec4(gt_gelu_approx(v.x), gt_gelu_approx(v.y), gt_gelu_approx(v.z), gt_gelu_approx(v.w));
}

fn gelu_bwd4(x: Vec4, dy: Vec4) -> Vec4 {
    let z: Vec4 = vec4_scale(1.703125, x);
    let denom: Vec4 = vec4_add(vec4_splat(1.0), vec4_abs(z));
    let sig: Vec4 = vec4_add(vec4_splat(0.5), vec4_div(vec4_scale(0.5, z), denom));
    let dsig: Vec4 = vec4_div(vec4_splat(0.5), vec4_mul(denom, denom));
    return vec4_mul(dy, vec4_add(sig, vec4_mul(z, dsig)));
}

// 0. GPU-side step counter + AdamW bias-correction + Tiny Shakespeare batch sampler
fn step_tick(state: u32[:], bc: f32[:]) {
    gpu_workgroup(1, 1, 1);
    let s: u32 = state[0] + 1;
    state[0] = s;
    let fs: f32 = s;
    bc[0] = 1.0 / (1.0 - gpu_pow(0.9, fs));
    bc[1] = 1.0 / (1.0 - gpu_pow(0.999, fs));
}

fn sample_batch(data: const u32[:], state: const u32[:], tok: distinct u32[:], tgt: distinct u32[:]) {
    gpu_workgroup(256, 1, 1);
    let B: u32 = state[2];
    let T: u32 = state[3];
    par for bt in 0..(B * T) {
        let b: u32 = bt / T;
        let t: u32 = bt - b * T;
        var x: u32 = state[0] * 747796405 + b * 2891336453 + 277803737;
        x = ((x >> ((x >> 28) + 4)) ^ x) * 277803737;
        x = (x >> 22) ^ x;
        let pos: u32 = x % state[1];
        tok[bt] = data[pos + t];
        tgt[bt] = data[pos + t + 1];
    }
}

// 1. vec4 Token + Positional Embedding Forward
fn emb_fwd(tok: const u32[:], wte: const Vec4[:], wpe: const Vec4[:], cfg: const u32[:], X: distinct Vec4[:]) {
    gpu_workgroup(128, 1, 1);
    let B: u32 = cfg[0];
    let T: u32 = cfg[1];
    let C4: u32 = cfg[2] >> 2;
    par for idx in 0..(B * T * C4) {
        let c4: u32 = idx % C4;
        let bt: u32 = idx / C4;
        let t: u32 = bt % T;
        let v: u32 = tok[bt];
        X[idx] = vec4_add(wte[v * C4 + c4], wpe[t * C4 + c4]);
    }
}

// 2. Split-BT=8 Parallel vec4 Embedding Backward (65x8 = 520 WGs)
fn emb_bwd_wte(tok: const u32[:], dX: const Vec4[:], cfg: const u32[:], Part: Vec4[:]) {
    gpu_workgroup(32, 8, 1);
    var sSum: Vec4[256] = [vec4_splat(0.0); 256];
    let BT: u32 = cfg[0];
    let V: u32 = cfg[1];
    let C4: u32 = cfg[2] >> 2;
    let v: u32 = gpu_wg_x();
    let sz: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let ly: u32 = gpu_ly();
    let chunk: u32 = BT >> 3;
    let b0: u32 = sz * chunk;
    let b1: u32 = b0 + chunk;
    var acc: Vec4 = vec4_splat(0.0);
    if v < V && lx < C4 {
        var bt: u32 = b0 + ly;
        while bt < b1 {
            if tok[bt] == v {
                acc = vec4_add(acc, dX[bt * C4 + lx]);
            }
            bt += 8;
        }
    }
    sSum[ly * 32 + lx] = acc;
    gpu_barrier();
    if ly < 4 { sSum[ly * 32 + lx] = vec4_add(sSum[ly * 32 + lx], sSum[(ly + 4) * 32 + lx]); }
    gpu_barrier();
    if ly < 2 { sSum[ly * 32 + lx] = vec4_add(sSum[ly * 32 + lx], sSum[(ly + 2) * 32 + lx]); }
    gpu_barrier();
    if ly == 0 && v < V && lx < C4 {
        Part[sz * (V * C4) + v * C4 + lx] = vec4_add(sSum[lx], sSum[32 + lx]);
    }
}

fn wte_reduce(Part: const Vec4[:], cfg: const u32[:], dwte: distinct Vec4[:]) {
    gpu_workgroup(256, 1, 1);
    let VC4: u32 = cfg[1] * (cfg[2] >> 2);
    par for i in 0..VC4 {
        var s: Vec4 = vec4_splat(0.0);
        for k in 0..8 {
            s = vec4_add(s, Part[k * VC4 + i]);
        }
        dwte[i] = s;
    }
}

fn emb_bwd_wpe(dX: const f32[:], cfg: const u32[:], dwpe: f32[:]) {
    gpu_workgroup(16, 16, 1);
    var sSum: f32[256] = [0.0; 256];
    let B: u32 = cfg[0];
    let T: u32 = cfg[1];
    let C: u32 = cfg[2];
    let t: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let ly: u32 = gpu_ly();
    let c: u32 = gpu_wg_x() * 16 + lx;
    var acc: f32 = 0.0;
    if t < T && c < C {
        var b: u32 = ly;
        while b < B {
            acc += dX[(b * T + t) * C + c];
            b += 16;
        }
    }
    sSum[ly * 16 + lx] = acc;
    gpu_barrier();
    var s: u32 = 8;
    while s > 0 {
        if ly < s { sSum[ly * 16 + lx] += sSum[(ly + s) * 16 + lx]; }
        gpu_barrier();
        s >>= 1;
    }
    if ly == 0 && t < T && c < C { dwpe[t * C + c] = sSum[lx]; }
}

// 3. vec4 1-Warp-Per-Row RMSNorm Forward (AnTT gt_rmsnorm_denom)
fn rmsnorm_fwd(X: const Vec4[:], G: const Vec4[:], cfg: const u32[:], Y: Vec4[:], Rstd: f32[:]) {
    gpu_workgroup(32, 1, 1);
    var sRed: f32[32] = [0.0; 32];
    let M: u32 = cfg[0];
    let C: u32 = cfg[1];
    let C4: u32 = C >> 2;
    let row: u32 = gpu_wg_x();
    let c4: u32 = gpu_lx();
    if row >= M { return; }
    var x: Vec4 = vec4(0.0, 0.0, 0.0, 0.0);
    var dot_x: f32 = 0.0;
    if c4 < C4 {
        x = X[row * C4 + c4];
        dot_x = vec4_dot(x, x);
    }
    sRed[c4] = dot_x;
    gpu_barrier();
    var s: u32 = 16;
    while s > 0 {
        if c4 < s { sRed[c4] += sRed[c4 + s]; }
        gpu_barrier();
        s >>= 1;
    }
    let rstd: f32 = gpu_rsqrt(gt_rmsnorm_denom(sRed[0] / C, 0.000244140625));
    if c4 == 0 { Rstd[row] = rstd; }
    if c4 < C4 {
        Y[row * C4 + c4] = vec4_mul(vec4_scale(rstd, x), G[c4]);
    }
}

// 4. vec4 1-Warp-Per-Row RMSNorm Backward dX & Coalesced Split-M=16 dG
fn rmsnorm_bwd_dx(
    X: const Vec4[:],
    G: const Vec4[:],
    Rstd: const f32[:],
    dY: const Vec4[:],
    cfg: const u32[:],
    dX: Vec4[:],
) {
    gpu_workgroup(32, 1, 1);
    var sDot: f32[32] = [0.0; 32];
    let M: u32 = cfg[0];
    let C: u32 = cfg[1];
    let add_dx: u32 = cfg[2];
    let C4: u32 = C >> 2;
    let row: u32 = gpu_wg_x();
    let c4: u32 = gpu_lx();
    if row >= M { return; }
    let idx: u32 = row * C4 + c4;
    var x: Vec4 = vec4(0.0, 0.0, 0.0, 0.0);
    var dy_g: Vec4 = vec4(0.0, 0.0, 0.0, 0.0);
    var dot_v: f32 = 0.0;
    if c4 < C4 {
        x = X[idx];
        dy_g = vec4_mul(dY[idx], G[c4]);
        dot_v = vec4_dot(dy_g, x);
    }
    sDot[c4] = dot_v;
    gpu_barrier();
    var s: u32 = 16;
    while s > 0 {
        if c4 < s { sDot[c4] += sDot[c4 + s]; }
        gpu_barrier();
        s >>= 1;
    }
    if c4 < C4 {
        let rstd: f32 = Rstd[row];
        let scale: f32 = sDot[0] * (rstd * rstd / C);
        let gx: Vec4 = vec4_scale(rstd, vec4_sub(dy_g, vec4_scale(scale, x)));
        if add_dx != 0 {
            dX[idx] = vec4_add(dX[idx], gx);
        } else {
            dX[idx] = gx;
        }
    }
}

fn rmsnorm_bwd_dg(
    X: const f32[:],
    Rstd: const f32[:],
    dY: const f32[:],
    cfg: const u32[:],
    Part: f32[:],
) {
    gpu_workgroup(32, 8, 1);
    var sSum: f32[256] = [0.0; 256];
    let M: u32 = cfg[0];
    let C: u32 = cfg[1];
    let lx: u32 = gpu_lx();
    let ly: u32 = gpu_ly();
    let c: u32 = gpu_wg_x() * 32 + lx;
    let sz: u32 = gpu_wg_y();
    let chunk: u32 = M >> 4;
    let r0: u32 = sz * chunk;
    let r1: u32 = r0 + chunk;
    var acc: f32 = 0.0;
    if c < C {
        var row: u32 = r0 + ly;
        while row < r1 {
            acc += dY[row * C + c] * X[row * C + c] * Rstd[row];
            row += 8;
        }
    }
    sSum[ly * 32 + lx] = acc;
    gpu_barrier();
    if ly < 4 { sSum[ly * 32 + lx] += sSum[(ly + 4) * 32 + lx]; }
    gpu_barrier();
    if ly < 2 { sSum[ly * 32 + lx] += sSum[(ly + 2) * 32 + lx]; }
    gpu_barrier();
    if ly == 0 && c < C { Part[sz * C + c] = sSum[lx] + sSum[32 + lx]; }
}

// 5a. vec4 32x64 K_TILE=32 GEMM Forward: Y = X @ W
fn gemm_fwd_v4(X: const Vec4[:], W: const Vec4[:], cfg: const u32[:], Y: Vec4[:]) {
    gpu_workgroup(16, 8, 1);
    var sA: Vec4[256] = [vec4_splat(0.0); 256];
    var sB: Vec4[512] = [vec4_splat(0.0); 512];
    let K4: u32 = cfg[1] >> 2;
    let N4: u32 = cfg[2] >> 2;
    let bm: u32 = gpu_wg_y() * 32;
    let bn4: u32 = gpu_wg_x() * 16;
    let ly: u32 = gpu_ly();
    let lx: u32 = gpu_lx();
    let tid: u32 = ly * 16 + lx;
    let a_row: u32 = tid >> 3;
    let a_col4: u32 = tid & 7;

    var c0: Vec4 = vec4_splat(0.0);
    var c1: Vec4 = vec4_splat(0.0);
    var c2: Vec4 = vec4_splat(0.0);
    var c3: Vec4 = vec4_splat(0.0);
    var tk4: u32 = 0;
    while tk4 < K4 {
        sA[tid] = X[(bm + a_row) * K4 + tk4 + a_col4];
        sA[tid + 128] = X[(bm + a_row + 16) * K4 + tk4 + a_col4];
        let tk: u32 = tk4 << 2;
        sB[ly * 16 + lx] = W[(tk + ly) * N4 + bn4 + lx];
        sB[(ly + 8) * 16 + lx] = W[(tk + ly + 8) * N4 + bn4 + lx];
        sB[(ly + 16) * 16 + lx] = W[(tk + ly + 16) * N4 + bn4 + lx];
        sB[(ly + 24) * 16 + lx] = W[(tk + ly + 24) * N4 + bn4 + lx];
        gpu_barrier();
        for k4 in 0..8 {
            let a0: Vec4 = sA[ly * 8 + k4];
            let a1: Vec4 = sA[(ly + 8) * 8 + k4];
            let a2: Vec4 = sA[(ly + 16) * 8 + k4];
            let a3: Vec4 = sA[(ly + 24) * 8 + k4];
            let kb: u32 = ((k4 as u32) << 6) + lx;
            let b0: Vec4 = sB[kb];
            let b1: Vec4 = sB[kb + 16];
            let b2: Vec4 = sB[kb + 32];
            let b3: Vec4 = sB[kb + 48];
            c0 = vec4_fma(a0.w, b3, vec4_fma(a0.z, b2, vec4_fma(a0.y, b1, vec4_fma(a0.x, b0, c0))));
            c1 = vec4_fma(a1.w, b3, vec4_fma(a1.z, b2, vec4_fma(a1.y, b1, vec4_fma(a1.x, b0, c1))));
            c2 = vec4_fma(a2.w, b3, vec4_fma(a2.z, b2, vec4_fma(a2.y, b1, vec4_fma(a2.x, b0, c2))));
            c3 = vec4_fma(a3.w, b3, vec4_fma(a3.z, b2, vec4_fma(a3.y, b1, vec4_fma(a3.x, b0, c3))));
        }
        gpu_barrier();
        tk4 += 8;
    }
    let col4: u32 = bn4 + lx;
    Y[(bm + ly) * N4 + col4] = c0;
    Y[(bm + ly + 8) * N4 + col4] = c1;
    Y[(bm + ly + 16) * N4 + col4] = c2;
    Y[(bm + ly + 24) * N4 + col4] = c3;
}

// 5b. Fused vec4 32x64 K_TILE=32 GEMM + Residual Add: Y = Res + X @ W
fn gemm_fwd_add(X: const Vec4[:], W: const Vec4[:], Res: const Vec4[:], cfg: const u32[:], Y: Vec4[:]) {
    gpu_workgroup(16, 8, 1);
    var sA: Vec4[256] = [vec4_splat(0.0); 256];
    var sB: Vec4[512] = [vec4_splat(0.0); 512];
    let K4: u32 = cfg[1] >> 2;
    let N4: u32 = cfg[2] >> 2;
    let bm: u32 = gpu_wg_y() * 32;
    let bn4: u32 = gpu_wg_x() * 16;
    let ly: u32 = gpu_ly();
    let lx: u32 = gpu_lx();
    let tid: u32 = ly * 16 + lx;
    let a_row: u32 = tid >> 3;
    let a_col4: u32 = tid & 7;

    var c0: Vec4 = vec4_splat(0.0);
    var c1: Vec4 = vec4_splat(0.0);
    var c2: Vec4 = vec4_splat(0.0);
    var c3: Vec4 = vec4_splat(0.0);
    var tk4: u32 = 0;
    while tk4 < K4 {
        sA[tid] = X[(bm + a_row) * K4 + tk4 + a_col4];
        sA[tid + 128] = X[(bm + a_row + 16) * K4 + tk4 + a_col4];
        let tk: u32 = tk4 << 2;
        sB[ly * 16 + lx] = W[(tk + ly) * N4 + bn4 + lx];
        sB[(ly + 8) * 16 + lx] = W[(tk + ly + 8) * N4 + bn4 + lx];
        sB[(ly + 16) * 16 + lx] = W[(tk + ly + 16) * N4 + bn4 + lx];
        sB[(ly + 24) * 16 + lx] = W[(tk + ly + 24) * N4 + bn4 + lx];
        gpu_barrier();
        for k4 in 0..8 {
            let a0: Vec4 = sA[ly * 8 + k4];
            let a1: Vec4 = sA[(ly + 8) * 8 + k4];
            let a2: Vec4 = sA[(ly + 16) * 8 + k4];
            let a3: Vec4 = sA[(ly + 24) * 8 + k4];
            let kb: u32 = ((k4 as u32) << 6) + lx;
            let b0: Vec4 = sB[kb];
            let b1: Vec4 = sB[kb + 16];
            let b2: Vec4 = sB[kb + 32];
            let b3: Vec4 = sB[kb + 48];
            c0 = vec4_fma(a0.w, b3, vec4_fma(a0.z, b2, vec4_fma(a0.y, b1, vec4_fma(a0.x, b0, c0))));
            c1 = vec4_fma(a1.w, b3, vec4_fma(a1.z, b2, vec4_fma(a1.y, b1, vec4_fma(a1.x, b0, c1))));
            c2 = vec4_fma(a2.w, b3, vec4_fma(a2.z, b2, vec4_fma(a2.y, b1, vec4_fma(a2.x, b0, c2))));
            c3 = vec4_fma(a3.w, b3, vec4_fma(a3.z, b2, vec4_fma(a3.y, b1, vec4_fma(a3.x, b0, c3))));
        }
        gpu_barrier();
        tk4 += 8;
    }
    let col4: u32 = bn4 + lx;
    let i0: u32 = (bm + ly) * N4 + col4;
    let i1: u32 = (bm + ly + 8) * N4 + col4;
    let i2: u32 = (bm + ly + 16) * N4 + col4;
    let i3: u32 = (bm + ly + 24) * N4 + col4;
    Y[i0] = vec4_add(Res[i0], c0);
    Y[i1] = vec4_add(Res[i1], c1);
    Y[i2] = vec4_add(Res[i2], c2);
    Y[i3] = vec4_add(Res[i3], c3);
}

// 5c. Fused vec4 32x64 K_TILE=32 GEMM + AnTT gt_gelu_approx
fn gemm_fwd_gelu(X: const Vec4[:], W: const Vec4[:], cfg: const u32[:], Pre: Vec4[:], Y: Vec4[:]) {
    gpu_workgroup(16, 8, 1);
    var sA: Vec4[256] = [vec4_splat(0.0); 256];
    var sB: Vec4[512] = [vec4_splat(0.0); 512];
    let K4: u32 = cfg[1] >> 2;
    let N4: u32 = cfg[2] >> 2;
    let bm: u32 = gpu_wg_y() * 32;
    let bn4: u32 = gpu_wg_x() * 16;
    let ly: u32 = gpu_ly();
    let lx: u32 = gpu_lx();
    let tid: u32 = ly * 16 + lx;
    let a_row: u32 = tid >> 3;
    let a_col4: u32 = tid & 7;

    var c0: Vec4 = vec4_splat(0.0);
    var c1: Vec4 = vec4_splat(0.0);
    var c2: Vec4 = vec4_splat(0.0);
    var c3: Vec4 = vec4_splat(0.0);
    var tk4: u32 = 0;
    while tk4 < K4 {
        sA[tid] = X[(bm + a_row) * K4 + tk4 + a_col4];
        sA[tid + 128] = X[(bm + a_row + 16) * K4 + tk4 + a_col4];
        let tk: u32 = tk4 << 2;
        sB[ly * 16 + lx] = W[(tk + ly) * N4 + bn4 + lx];
        sB[(ly + 8) * 16 + lx] = W[(tk + ly + 8) * N4 + bn4 + lx];
        sB[(ly + 16) * 16 + lx] = W[(tk + ly + 16) * N4 + bn4 + lx];
        sB[(ly + 24) * 16 + lx] = W[(tk + ly + 24) * N4 + bn4 + lx];
        gpu_barrier();
        for k4 in 0..8 {
            let a0: Vec4 = sA[ly * 8 + k4];
            let a1: Vec4 = sA[(ly + 8) * 8 + k4];
            let a2: Vec4 = sA[(ly + 16) * 8 + k4];
            let a3: Vec4 = sA[(ly + 24) * 8 + k4];
            let kb: u32 = ((k4 as u32) << 6) + lx;
            let b0: Vec4 = sB[kb];
            let b1: Vec4 = sB[kb + 16];
            let b2: Vec4 = sB[kb + 32];
            let b3: Vec4 = sB[kb + 48];
            c0 = vec4_fma(a0.w, b3, vec4_fma(a0.z, b2, vec4_fma(a0.y, b1, vec4_fma(a0.x, b0, c0))));
            c1 = vec4_fma(a1.w, b3, vec4_fma(a1.z, b2, vec4_fma(a1.y, b1, vec4_fma(a1.x, b0, c1))));
            c2 = vec4_fma(a2.w, b3, vec4_fma(a2.z, b2, vec4_fma(a2.y, b1, vec4_fma(a2.x, b0, c2))));
            c3 = vec4_fma(a3.w, b3, vec4_fma(a3.z, b2, vec4_fma(a3.y, b1, vec4_fma(a3.x, b0, c3))));
        }
        gpu_barrier();
        tk4 += 8;
    }
    let col4: u32 = bn4 + lx;
    let i0: u32 = (bm + ly) * N4 + col4;
    let i1: u32 = (bm + ly + 8) * N4 + col4;
    let i2: u32 = (bm + ly + 16) * N4 + col4;
    let i3: u32 = (bm + ly + 24) * N4 + col4;
    Pre[i0] = c0; Y[i0] = gelu4(c0);
    Pre[i1] = c1; Y[i1] = gelu4(c1);
    Pre[i2] = c2; Y[i2] = gelu4(c2);
    Pre[i3] = c3; Y[i3] = gelu4(c3);
}

// 6a. vec4 32x64 K_TILE=32 GEMM Backward dX = dY @ W^T
fn gemm_bwd_dx_v4(dY: const Vec4[:], W: const Vec4[:], cfg: const u32[:], dX: Vec4[:]) {
    gpu_workgroup(16, 8, 1);
    var sA: Vec4[256] = [vec4_splat(0.0); 256];
    var sB: Vec4[512] = [vec4_splat(0.0); 512];
    let K4: u32 = cfg[1] >> 2;
    let N4: u32 = cfg[2] >> 2;
    let bm: u32 = gpu_wg_y() * 32;
    let bk: u32 = gpu_wg_x() * 64;
    let ly: u32 = gpu_ly();
    let lx: u32 = gpu_lx();
    let tid: u32 = ly * 16 + lx;
    let row16: u32 = tid >> 3;
    let col4: u32 = tid & 7;

    var c0: Vec4 = vec4_splat(0.0);
    var c1: Vec4 = vec4_splat(0.0);
    var c2: Vec4 = vec4_splat(0.0);
    var c3: Vec4 = vec4_splat(0.0);
    var tn4: u32 = 0;
    while tn4 < N4 {
        sA[tid] = dY[(bm + row16) * N4 + tn4 + col4];
        sA[tid + 128] = dY[(bm + row16 + 16) * N4 + tn4 + col4];
        let kb0: u32 = bk + (row16 << 2);
        let w0: Vec4 = W[kb0 * N4 + tn4 + col4];
        let w1: Vec4 = W[(kb0 + 1) * N4 + tn4 + col4];
        let w2: Vec4 = W[(kb0 + 2) * N4 + tn4 + col4];
        let w3: Vec4 = W[(kb0 + 3) * N4 + tn4 + col4];
        let nb: u32 = col4 << 2;
        sB[nb * 16 + row16] = vec4(w0.x, w1.x, w2.x, w3.x);
        sB[(nb + 1) * 16 + row16] = vec4(w0.y, w1.y, w2.y, w3.y);
        sB[(nb + 2) * 16 + row16] = vec4(w0.z, w1.z, w2.z, w3.z);
        sB[(nb + 3) * 16 + row16] = vec4(w0.w, w1.w, w2.w, w3.w);
        gpu_barrier();
        for n4 in 0..8 {
            let a0: Vec4 = sA[ly * 8 + n4];
            let a1: Vec4 = sA[(ly + 8) * 8 + n4];
            let a2: Vec4 = sA[(ly + 16) * 8 + n4];
            let a3: Vec4 = sA[(ly + 24) * 8 + n4];
            let nbase: u32 = ((n4 as u32) << 6) + lx;
            let b0: Vec4 = sB[nbase];
            let b1: Vec4 = sB[nbase + 16];
            let b2: Vec4 = sB[nbase + 32];
            let b3: Vec4 = sB[nbase + 48];
            c0 = vec4_fma(a0.w, b3, vec4_fma(a0.z, b2, vec4_fma(a0.y, b1, vec4_fma(a0.x, b0, c0))));
            c1 = vec4_fma(a1.w, b3, vec4_fma(a1.z, b2, vec4_fma(a1.y, b1, vec4_fma(a1.x, b0, c1))));
            c2 = vec4_fma(a2.w, b3, vec4_fma(a2.z, b2, vec4_fma(a2.y, b1, vec4_fma(a2.x, b0, c2))));
            c3 = vec4_fma(a3.w, b3, vec4_fma(a3.z, b2, vec4_fma(a3.y, b1, vec4_fma(a3.x, b0, c3))));
        }
        gpu_barrier();
        tn4 += 8;
    }
    let k4: u32 = (bk >> 2) + lx;
    dX[(bm + ly) * K4 + k4] = c0;
    dX[(bm + ly + 8) * K4 + k4] = c1;
    dX[(bm + ly + 16) * K4 + k4] = c2;
    dX[(bm + ly + 24) * K4 + k4] = c3;
}

// 6b. Fused vec4 32x64 GEMM Backward dX + GELU Backward
fn gemm_bwd_dx_gelu(dY: const Vec4[:], W: const Vec4[:], Pre: const Vec4[:], cfg: const u32[:], dX: Vec4[:]) {
    gpu_workgroup(16, 8, 1);
    var sA: Vec4[256] = [vec4_splat(0.0); 256];
    var sB: Vec4[512] = [vec4_splat(0.0); 512];
    let K4: u32 = cfg[1] >> 2;
    let N4: u32 = cfg[2] >> 2;
    let bm: u32 = gpu_wg_y() * 32;
    let bk: u32 = gpu_wg_x() * 64;
    let ly: u32 = gpu_ly();
    let lx: u32 = gpu_lx();
    let tid: u32 = ly * 16 + lx;
    let row16: u32 = tid >> 3;
    let col4: u32 = tid & 7;

    var c0: Vec4 = vec4_splat(0.0);
    var c1: Vec4 = vec4_splat(0.0);
    var c2: Vec4 = vec4_splat(0.0);
    var c3: Vec4 = vec4_splat(0.0);
    var tn4: u32 = 0;
    while tn4 < N4 {
        sA[tid] = dY[(bm + row16) * N4 + tn4 + col4];
        sA[tid + 128] = dY[(bm + row16 + 16) * N4 + tn4 + col4];
        let kb0: u32 = bk + (row16 << 2);
        let w0: Vec4 = W[kb0 * N4 + tn4 + col4];
        let w1: Vec4 = W[(kb0 + 1) * N4 + tn4 + col4];
        let w2: Vec4 = W[(kb0 + 2) * N4 + tn4 + col4];
        let w3: Vec4 = W[(kb0 + 3) * N4 + tn4 + col4];
        let nb: u32 = col4 << 2;
        sB[nb * 16 + row16] = vec4(w0.x, w1.x, w2.x, w3.x);
        sB[(nb + 1) * 16 + row16] = vec4(w0.y, w1.y, w2.y, w3.y);
        sB[(nb + 2) * 16 + row16] = vec4(w0.z, w1.z, w2.z, w3.z);
        sB[(nb + 3) * 16 + row16] = vec4(w0.w, w1.w, w2.w, w3.w);
        gpu_barrier();
        for n4 in 0..8 {
            let a0: Vec4 = sA[ly * 8 + n4];
            let a1: Vec4 = sA[(ly + 8) * 8 + n4];
            let a2: Vec4 = sA[(ly + 16) * 8 + n4];
            let a3: Vec4 = sA[(ly + 24) * 8 + n4];
            let nbase: u32 = ((n4 as u32) << 6) + lx;
            let b0: Vec4 = sB[nbase];
            let b1: Vec4 = sB[nbase + 16];
            let b2: Vec4 = sB[nbase + 32];
            let b3: Vec4 = sB[nbase + 48];
            c0 = vec4_fma(a0.w, b3, vec4_fma(a0.z, b2, vec4_fma(a0.y, b1, vec4_fma(a0.x, b0, c0))));
            c1 = vec4_fma(a1.w, b3, vec4_fma(a1.z, b2, vec4_fma(a1.y, b1, vec4_fma(a1.x, b0, c1))));
            c2 = vec4_fma(a2.w, b3, vec4_fma(a2.z, b2, vec4_fma(a2.y, b1, vec4_fma(a2.x, b0, c2))));
            c3 = vec4_fma(a3.w, b3, vec4_fma(a3.z, b2, vec4_fma(a3.y, b1, vec4_fma(a3.x, b0, c3))));
        }
        gpu_barrier();
        tn4 += 8;
    }
    let k4: u32 = (bk >> 2) + lx;
    let i0: u32 = (bm + ly) * K4 + k4;
    let i1: u32 = (bm + ly + 8) * K4 + k4;
    let i2: u32 = (bm + ly + 16) * K4 + k4;
    let i3: u32 = (bm + ly + 24) * K4 + k4;
    dX[i0] = gelu_bwd4(Pre[i0], c0);
    dX[i1] = gelu_bwd4(Pre[i1], c1);
    dX[i2] = gelu_bwd4(Pre[i2], c2);
    dX[i3] = gelu_bwd4(Pre[i3], c3);
}

// 7. Split-K=16 vec4 32x64 M_TILE=32 GEMM Backward dW = X^T @ dY
fn gemm_bwd_dw_v4(X: const Vec4[:], dY: const Vec4[:], cfg: const u32[:], Part: Vec4[:]) {
    gpu_workgroup(16, 8, 1);
    var sA: Vec4[256] = [vec4_splat(0.0); 256];
    var sB: Vec4[512] = [vec4_splat(0.0); 512];
    let M: u32 = cfg[0];
    let K: u32 = cfg[1];
    let K4: u32 = K >> 2;
    let N4: u32 = cfg[2] >> 2;
    let bk4: u32 = gpu_wg_y() * 8;
    let bn4: u32 = gpu_wg_x() * 16;
    let sz: u32 = gpu_wg_z();
    let ly: u32 = gpu_ly();
    let lx: u32 = gpu_lx();
    let tid: u32 = ly * 16 + lx;
    let a_m: u32 = tid >> 3;
    let a_k4: u32 = tid & 7;
    let chunk: u32 = M >> 4;
    let m0: u32 = sz * chunk;
    let m1: u32 = m0 + chunk;

    var c0: Vec4 = vec4_splat(0.0);
    var c1: Vec4 = vec4_splat(0.0);
    var c2: Vec4 = vec4_splat(0.0);
    var c3: Vec4 = vec4_splat(0.0);
    var tm: u32 = m0;
    while tm < m1 {
        sA[tid] = X[(tm + a_m) * K4 + bk4 + a_k4];
        sA[tid + 128] = X[(tm + a_m + 16) * K4 + bk4 + a_k4];
        sB[ly * 16 + lx] = dY[(tm + ly) * N4 + bn4 + lx];
        sB[(ly + 8) * 16 + lx] = dY[(tm + ly + 8) * N4 + bn4 + lx];
        sB[(ly + 16) * 16 + lx] = dY[(tm + ly + 16) * N4 + bn4 + lx];
        sB[(ly + 24) * 16 + lx] = dY[(tm + ly + 24) * N4 + bn4 + lx];
        gpu_barrier();
        for m in 0..32 {
            let a: Vec4 = sA[m * 8 + ly];
            let b: Vec4 = sB[m * 16 + lx];
            c0 = vec4_add(c0, vec4_scale(a.x, b));
            c1 = vec4_add(c1, vec4_scale(a.y, b));
            c2 = vec4_add(c2, vec4_scale(a.z, b));
            c3 = vec4_add(c3, vec4_scale(a.w, b));
        }
        gpu_barrier();
        tm += 32;
    }
    let pbase4: u32 = sz * (K * N4);
    let rk: u32 = (bk4 + ly) << 2;
    let col4: u32 = bn4 + lx;
    Part[pbase4 + rk * N4 + col4] = c0;
    Part[pbase4 + (rk + 1) * N4 + col4] = c1;
    Part[pbase4 + (rk + 2) * N4 + col4] = c2;
    Part[pbase4 + (rk + 3) * N4 + col4] = c3;
}

fn splitk_reduce(Part: const Vec4[:], cfg: const u32[:], dW: distinct Vec4[:]) {
    gpu_workgroup(256, 1, 1);
    let KN4: u32 = (cfg[1] * cfg[2]) >> 2;
    par for i in 0..KN4 {
        var s: Vec4 = vec4_splat(0.0);
        for k in 0..16 {
            s = vec4_add(s, Part[k * KN4 + i]);
        }
        dW[i] = s;
    }
}

// 8. 1-Pass 16x16 4-Way Split FlashAttention Forward (AnTT gt_causal_mask & gt_softmax_shift)
fn attn_fwd(QKV: const Vec4[:], cfg: const u32[:], Out: f32[:], P: f32[:]) {
    gpu_workgroup(16, 16, 1);
    var sQ: Vec4[128] = [vec4_splat(0.0); 128];
    var sK: Vec4[512] = [vec4_splat(0.0); 512];
    var sV: f32[2112] = [0.0; 2112];
    var sP: f32[1024] = [0.0; 1024];
    var sRed: f32[256] = [0.0; 256];
    var sRedSum: f32[256] = [0.0; 256];

    let B: u32 = cfg[0];
    let T: u32 = cfg[1];
    let C: u32 = cfg[2];
    let H: u32 = cfg[3];
    let C4: u32 = C >> 2;
    let bh: u32 = gpu_wg_x();
    let sub: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let ly: u32 = gpu_ly();
    if bh >= B * H { return; }
    let h: u32 = bh % H;
    let b: u32 = bh / H;
    let scale: f32 = 0.1767766953;
    let t_base: u32 = sub * 16;

    let tid: u32 = ly * 16 + lx;
    let lt0: u32 = tid >> 3;
    let ld4: u32 = tid & 7;
    if tid < 128 {
        sQ[tid] = QKV[(b * T + t_base + lt0) * (3 * C4) + h * 8 + ld4];
    }
    let rq0: u32 = (b * T + lt0) * (3 * C4) + h * 8 + ld4;
    let rq1: u32 = (b * T + lt0 + 32) * (3 * C4) + h * 8 + ld4;
    sK[lt0 * 8 + ld4] = QKV[rq0 + C4];
    sK[(lt0 + 32) * 8 + ld4] = QKV[rq1 + C4];
    let v0: Vec4 = QKV[rq0 + 2 * C4];
    let v1: Vec4 = QKV[rq1 + 2 * C4];
    let vb0: u32 = lt0 * 33 + (ld4 << 2);
    let vb1: u32 = (lt0 + 32) * 33 + (ld4 << 2);
    sV[vb0] = v0.x; sV[vb0 + 1] = v0.y; sV[vb0 + 2] = v0.z; sV[vb0 + 3] = v0.w;
    sV[vb1] = v1.x; sV[vb1 + 1] = v1.y; sV[vb1 + 2] = v1.z; sV[vb1 + 3] = v1.w;
    gpu_barrier();

    let t: u32 = t_base + ly;
    let qt: u32 = ly * 8;
    let s0: u32 = lx;
    let s1: u32 = lx + 16;
    let s2: u32 = lx + 32;
    let s3: u32 = lx + 48;
    var sc0: f32 = gt_causal_mask(t, s0);
    var sc1: f32 = gt_causal_mask(t, s1);
    var sc2: f32 = gt_causal_mask(t, s2);
    var sc3: f32 = gt_causal_mask(t, s3);
    if s0 <= t {
        let k0: u32 = s0 * 8;
        var d0: f32 = 0.0;
        for d in 0..8 { d0 += vec4_dot(sQ[qt + d], sK[k0 + d]); }
        sc0 += d0 * scale;
    }
    if s1 <= t {
        let k1: u32 = s1 * 8;
        var d1: f32 = 0.0;
        for d in 0..8 { d1 += vec4_dot(sQ[qt + d], sK[k1 + d]); }
        sc1 += d1 * scale;
    }
    if s2 <= t {
        let k2: u32 = s2 * 8;
        var d2: f32 = 0.0;
        for d in 0..8 { d2 += vec4_dot(sQ[qt + d], sK[k2 + d]); }
        sc2 += d2 * scale;
    }
    if s3 <= t {
        let k3: u32 = s3 * 8;
        var d3: f32 = 0.0;
        for d in 0..8 { d3 += vec4_dot(sQ[qt + d], sK[k3 + d]); }
        sc3 += d3 * scale;
    }
    let rb: u32 = ly * 16;
    sRed[rb + lx] = gpu_max(gpu_max(sc0, sc1), gpu_max(sc2, sc3));
    gpu_barrier();
    var st: u32 = 8;
    while st > 0 {
        if lx < st { sRed[rb + lx] = gpu_max(sRed[rb + lx], sRed[rb + lx + st]); }
        gpu_barrier();
        st >>= 1;
    }
    let mx: f32 = sRed[rb];
    let e0: f32 = if s0 <= t { gpu_exp(gt_softmax_shift(sc0, mx)) } else { 0.0 };
    let e1: f32 = if s1 <= t { gpu_exp(gt_softmax_shift(sc1, mx)) } else { 0.0 };
    let e2: f32 = if s2 <= t { gpu_exp(gt_softmax_shift(sc2, mx)) } else { 0.0 };
    let e3: f32 = if s3 <= t { gpu_exp(gt_softmax_shift(sc3, mx)) } else { 0.0 };
    sRedSum[rb + lx] = (e0 + e1) + (e2 + e3);
    gpu_barrier();
    var st2: u32 = 8;
    while st2 > 0 {
        if lx < st2 { sRedSum[rb + lx] += sRedSum[rb + lx + st2]; }
        gpu_barrier();
        st2 >>= 1;
    }
    let inv_s: f32 = 1.0 / sRedSum[rb];
    let p0: f32 = e0 * inv_s;
    let p1: f32 = e1 * inv_s;
    let p2: f32 = e2 * inv_s;
    let p3: f32 = e3 * inv_s;
    let p_base: u32 = (bh * T + t) * T;
    let pb: u32 = ly * 64;
    P[p_base + s0] = p0; P[p_base + s1] = p1; P[p_base + s2] = p2; P[p_base + s3] = p3;
    sP[pb + s0] = p0; sP[pb + s1] = p1; sP[pb + s2] = p2; sP[pb + s3] = p3;
    gpu_barrier();

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    for s in 0..(t + 1) {
        let pv: f32 = sP[pb + s];
        let vs: u32 = s * 33 + lx;
        acc0 += pv * sV[vs];
        acc1 += pv * sV[vs + 16];
    }
    let ob: u32 = (b * T + t) * C + h * 32 + lx;
    Out[ob] = acc0;
    Out[ob + 16] = acc1;
}

// 9. 1-Pass 16x16 4-Way Split FlashAttention Backward Q & Load-Balanced Backward KV
fn attn_bwd_q(
    QKV: const Vec4[:],
    P: const f32[:],
    dOut: const Vec4[:],
    cfg: const u32[:],
    dQKV: f32[:],
    dS: f32[:],
) {
    gpu_workgroup(16, 16, 1);
    var sDO: Vec4[128] = [vec4_splat(0.0); 128];
    var sV: Vec4[512] = [vec4_splat(0.0); 512];
    var sK: f32[2112] = [0.0; 2112];
    var sDS: f32[1024] = [0.0; 1024];
    var sRed: f32[256] = [0.0; 256];

    let B: u32 = cfg[0];
    let T: u32 = cfg[1];
    let C: u32 = cfg[2];
    let H: u32 = cfg[3];
    let C4: u32 = C >> 2;
    let bh: u32 = gpu_wg_x();
    let sub: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let ly: u32 = gpu_ly();
    if bh >= B * H { return; }
    let h: u32 = bh % H;
    let b: u32 = bh / H;
    let scale: f32 = 0.1767766953;
    let t_base: u32 = sub * 16;

    let tid: u32 = ly * 16 + lx;
    let lt0: u32 = tid >> 3;
    let ld4: u32 = tid & 7;
    if tid < 128 {
        sDO[tid] = dOut[(b * T + t_base + lt0) * C4 + h * 8 + ld4];
    }
    let rq0: u32 = (b * T + lt0) * (3 * C4) + h * 8 + ld4;
    let rq1: u32 = (b * T + lt0 + 32) * (3 * C4) + h * 8 + ld4;
    sV[lt0 * 8 + ld4] = QKV[rq0 + 2 * C4];
    sV[(lt0 + 32) * 8 + ld4] = QKV[rq1 + 2 * C4];
    let k0: Vec4 = QKV[rq0 + C4];
    let k1: Vec4 = QKV[rq1 + C4];
    let kb0: u32 = lt0 * 33 + (ld4 << 2);
    let kb1: u32 = (lt0 + 32) * 33 + (ld4 << 2);
    sK[kb0] = k0.x; sK[kb0 + 1] = k0.y; sK[kb0 + 2] = k0.z; sK[kb0 + 3] = k0.w;
    sK[kb1] = k1.x; sK[kb1 + 1] = k1.y; sK[kb1 + 2] = k1.z; sK[kb1 + 3] = k1.w;
    gpu_barrier();

    let t: u32 = t_base + ly;
    let p_base: u32 = (bh * T + t) * T;
    let s0: u32 = lx;
    let s1: u32 = lx + 16;
    let s2: u32 = lx + 32;
    let s3: u32 = lx + 48;
    let p0: f32 = P[p_base + s0];
    let p1: f32 = P[p_base + s1];
    let p2: f32 = P[p_base + s2];
    let p3: f32 = P[p_base + s3];
    var dp0: f32 = 0.0;
    var dp1: f32 = 0.0;
    var dp2: f32 = 0.0;
    var dp3: f32 = 0.0;
    let dt: u32 = ly * 8;
    if s0 <= t {
        let v0: u32 = s0 * 8;
        for d in 0..8 { dp0 += vec4_dot(sDO[dt + d], sV[v0 + d]); }
    }
    if s1 <= t {
        let v1: u32 = s1 * 8;
        for d in 0..8 { dp1 += vec4_dot(sDO[dt + d], sV[v1 + d]); }
    }
    if s2 <= t {
        let v2: u32 = s2 * 8;
        for d in 0..8 { dp2 += vec4_dot(sDO[dt + d], sV[v2 + d]); }
    }
    if s3 <= t {
        let v3: u32 = s3 * 8;
        for d in 0..8 { dp3 += vec4_dot(sDO[dt + d], sV[v3 + d]); }
    }
    let rb: u32 = ly * 16;
    sRed[rb + lx] = (p0 * dp0 + p1 * dp1) + (p2 * dp2 + p3 * dp3);
    gpu_barrier();
    var st: u32 = 8;
    while st > 0 {
        if lx < st { sRed[rb + lx] += sRed[rb + lx + st]; }
        gpu_barrier();
        st >>= 1;
    }
    let dot_p_dp: f32 = sRed[rb];
    let ds0: f32 = if s0 <= t { p0 * (dp0 - dot_p_dp) * scale } else { 0.0 };
    let ds1: f32 = if s1 <= t { p1 * (dp1 - dot_p_dp) * scale } else { 0.0 };
    let ds2: f32 = if s2 <= t { p2 * (dp2 - dot_p_dp) * scale } else { 0.0 };
    let ds3: f32 = if s3 <= t { p3 * (dp3 - dot_p_dp) * scale } else { 0.0 };
    let pb: u32 = ly * 64;
    dS[p_base + s0] = ds0; dS[p_base + s1] = ds1; dS[p_base + s2] = ds2; dS[p_base + s3] = ds3;
    sDS[pb + s0] = ds0; sDS[pb + s1] = ds1; sDS[pb + s2] = ds2; sDS[pb + s3] = ds3;
    gpu_barrier();

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    for s in 0..(t + 1) {
        let dsv: f32 = sDS[pb + s];
        let ks: u32 = s * 33 + lx;
        acc0 += dsv * sK[ks];
        acc1 += dsv * sK[ks + 16];
    }
    let qb: u32 = (b * T + t) * (3 * C) + h * 32 + lx;
    dQKV[qb] = acc0;
    dQKV[qb + 16] = acc1;
}

fn attn_bwd_kv(
    QKV: const Vec4[:],
    P: const f32[:],
    dOut: const Vec4[:],
    dS: const f32[:],
    cfg: const u32[:],
    dQKV: Vec4[:],
) {
    gpu_workgroup(8, 32, 1);
    var sQ: Vec4[512] = [vec4_splat(0.0); 512];
    var sDO: Vec4[512] = [vec4_splat(0.0); 512];
    let B: u32 = cfg[0];
    let T: u32 = cfg[1];
    let C4: u32 = cfg[2] >> 2;
    let H: u32 = cfg[3];
    let bh: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let ly: u32 = gpu_ly();
    if bh >= B * H { return; }
    let h: u32 = bh % H;
    let b: u32 = bh / H;

    sQ[ly * 8 + lx] = QKV[(b * T + ly) * (3 * C4) + h * 8 + lx];
    sQ[(ly + 32) * 8 + lx] = QKV[(b * T + ly + 32) * (3 * C4) + h * 8 + lx];
    sDO[ly * 8 + lx] = dOut[(b * T + ly) * C4 + h * 8 + lx];
    sDO[(ly + 32) * 8 + lx] = dOut[(b * T + ly + 32) * C4 + h * 8 + lx];
    gpu_barrier();

    let s_arr0: u32 = ly;
    let s_arr1: u32 = 63 - ly;
    for it in 0..2 {
        let s: u32 = if it == 0 { s_arr0 } else { s_arr1 };
        var ak: Vec4 = vec4_splat(0.0);
        var av: Vec4 = vec4_splat(0.0);
        for t in s..T {
            let p_idx: u32 = (bh * T + t) * T + s;
            let ds_v: f32 = dS[p_idx];
            let p_v: f32 = P[p_idx];
            let tb: u32 = t * 8 + lx;
            ak = vec4_add(ak, vec4_scale(ds_v, sQ[tb]));
            av = vec4_add(av, vec4_scale(p_v, sDO[tb]));
        }
        let rq: u32 = (b * T + s) * (3 * C4) + h * 8 + lx;
        dQKV[rq + C4] = ak;
        dQKV[rq + 2 * C4] = av;
    }
}

// 10. Fused Softmax + Cross-Entropy (AnTT gt_softmax_shift & gt_cross_entropy)
fn ce(Logits: const f32[:], Tgt: const u32[:], cfg: const u32[:], dLogits: f32[:], Losses: f32[:]) {
    gpu_workgroup(64, 1, 1);
    let BT: u32 = cfg[0];
    let V: u32 = cfg[1];
    let VP: u32 = cfg[2];
    let row: u32 = gpu_gid_x();
    if row >= BT { return; }
    let base: u32 = row * VP;
    var mx: f32 = Logits[base];
    for v in 1..V { mx = gpu_max(mx, Logits[base + v]); }
    var sum_e: f32 = 0.0;
    for v in 0..V {
        let e: f32 = gpu_exp(gt_softmax_shift(Logits[base + v], mx));
        dLogits[base + v] = e;
        sum_e += e;
    }
    let y: u32 = Tgt[row];
    Losses[row] = gt_cross_entropy(gpu_log(sum_e), gt_softmax_shift(Logits[base + y], mx));
    let inv_s: f32 = 1.0 / sum_e;
    let inv_bt: f32 = 1.0 / BT;
    for v in 0..V {
        let p: f32 = dLogits[base + v] * inv_s;
        let one_hot: f32 = if v == y { 1.0 } else { 0.0 };
        dLogits[base + v] = (p - one_hot) * inv_bt;
    }
    for v in V..VP { dLogits[base + v] = 0.0; }
}

// 11. vec4 AnTT-Verified AdamW Parameter Update (gt_adamw_step)
fn adamw(
    grad: const Vec4[:],
    cfg: const f32[:],
    bc: const f32[:],
    W: distinct Vec4[:],
    M: distinct Vec4[:],
    V: distinct Vec4[:],
) {
    gpu_workgroup(256, 1, 1);
    let n4: u32 = (cfg[0] as u32) >> 2;
    par for i in 0..n4 {
        let lr: f32 = cfg[1];
        let wd: f32 = cfg[2];
        let b1: f32 = cfg[3];
        let b2: f32 = cfg[4];
        let eps: f32 = cfg[5];
        let inv_bc1: f32 = bc[0];
        let inv_bc2: f32 = bc[1];
        let g: Vec4 = grad[i];
        let m: Vec4 = vec4_add(vec4_scale(b1, M[i]), vec4_scale(1.0 - b1, g));
        let v: Vec4 = vec4_add(vec4_scale(b2, V[i]), vec4_scale(1.0 - b2, vec4_mul(g, g)));
        M[i] = m;
        V[i] = v;
        let inv_d: Vec4 = vec4_div(vec4_splat(1.0), vec4_add(vec4_sqrt(vec4_scale(inv_bc2, v)), vec4_splat(eps)));
        let w: Vec4 = W[i];
        let mc: Vec4 = vec4_scale(inv_bc1, m);
        W[i] = vec4(
            gt_adamw_step(w.x, mc.x, inv_d.x, lr, wd),
            gt_adamw_step(w.y, mc.y, inv_d.y, lr, wd),
            gt_adamw_step(w.z, mc.z, inv_d.z, lr, wd),
            gt_adamw_step(w.w, mc.w, inv_d.w, lr, wd),
        );
    }
}
