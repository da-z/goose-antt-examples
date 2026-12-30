// Pure-Goose Blackwell Tensor Core (VK_KHR_cooperative_matrix) training GEMM kernels
// for End-to-End Mini-DeepSeek-V4.1-Flash (`gpu/deepseek_v4_gpu.goose`).
//
// Drop-in 32x64 tile replacements for `gemm_fwd_v4`, `gemm_bwd_dx_v4`, and `gemm_bwd_dw_v4`
// using FP16 cooperative-matrix MMA with FP32 accumulation (zero hand-written GLSL,
// statically verified barrier-uniform and SMEM RAW/WAR race-free by `src/gpu_check.goose`).

import gpu_lang;

// 1. Tensor Core Forward GEMM: Y[M, N] = X[M, K] @ W[K, N]
//    Grid: (N/64, M/32, 1), Workgroup: (32, 2, 1) -> 2 warps (each owns 16x64).
//    cfg = [M, K, N]. SMEM: sA(2.5 KB) + sB(4.5 KB) + sO(8.7 KB) = 15.7 KB.
fn v4_tc_gemm_fwd(
    X: const Vec4[:],
    W: const Vec4[:],
    cfg: const u32[:],
    Y: distinct Vec4[:],
) {
    gpu_workgroup(32, 2, 1);
    var sA: F16[1280] = [f16_from_f32(0.0); 1280]; // 32 x 40 F16
    var sB: F16[2304] = [f16_from_f32(0.0); 2304]; // 32 x 72 F16
    var sO: f32[2176] = [0.0; 2176];               // 32 x 68 f32

    let K4: u32 = cfg[1] >> 2;
    let N4: u32 = cfg[2] >> 2;
    let bm: u32 = gpu_wg_y() * 32;
    let bn4: u32 = gpu_wg_x() * 16;
    let lx: u32 = gpu_lx();
    let ly: u32 = gpu_ly();
    let tid: u32 = ly * 32 + lx; // 0..63
    let warp_a_off: u32 = ly * 16 * 40;

    var c0: CoopMatC = coop_zero_c();
    var c1: CoopMatC = coop_zero_c();
    var c2: CoopMatC = coop_zero_c();
    var c3: CoopMatC = coop_zero_c();

    var tk4: u32 = 0;
    while tk4 < K4 {
        let tk: u32 = tk4 << 2;
        // Load X[32 x 32] (256 Vec4s = 4 Vec4s/thread)
        for r in 0..4 {
            let idx: u32 = (r as u32) * 64 + tid;
            let ar: u32 = idx >> 3;  // 0..31
            let ac4: u32 = idx & 7;  // 0..7
            let v: Vec4 = X[(bm + ar) * K4 + tk4 + ac4];
            let dst: u32 = ar * 40 + (ac4 << 2);
            sA[dst + 0] = f16_from_f32(v.x);
            sA[dst + 1] = f16_from_f32(v.y);
            sA[dst + 2] = f16_from_f32(v.z);
            sA[dst + 3] = f16_from_f32(v.w);
        }
        // Load W[32 x 64] (512 Vec4s = 8 Vec4s/thread)
        for r in 0..8 {
            let idx: u32 = (r as u32) * 64 + tid;
            let br: u32 = idx >> 4;  // 0..31
            let bc4: u32 = idx & 15; // 0..15
            let v: Vec4 = W[(tk + br) * N4 + bn4 + bc4];
            let dst: u32 = br * 72 + (bc4 << 2);
            sB[dst + 0] = f16_from_f32(v.x);
            sB[dst + 1] = f16_from_f32(v.y);
            sB[dst + 2] = f16_from_f32(v.z);
            sB[dst + 3] = f16_from_f32(v.w);
        }
        gpu_barrier();

        var a0: CoopMatA = coop_init_a();
        var a1: CoopMatA = coop_init_a();
        coop_load_a_row(a0, sA, warp_a_off + 0, 40);
        coop_load_a_row(a1, sA, warp_a_off + 16, 40);

        var bM: CoopMatB = coop_init_b();
        coop_load_b_row(bM, sB, 0 * 72 + 0, 72);   c0 = coop_mma(a0, bM, c0);
        coop_load_b_row(bM, sB, 16 * 72 + 0, 72);  c0 = coop_mma(a1, bM, c0);
        coop_load_b_row(bM, sB, 0 * 72 + 16, 72);  c1 = coop_mma(a0, bM, c1);
        coop_load_b_row(bM, sB, 16 * 72 + 16, 72); c1 = coop_mma(a1, bM, c1);
        coop_load_b_row(bM, sB, 0 * 72 + 32, 72);  c2 = coop_mma(a0, bM, c2);
        coop_load_b_row(bM, sB, 16 * 72 + 32, 72); c2 = coop_mma(a1, bM, c2);
        coop_load_b_row(bM, sB, 0 * 72 + 48, 72);  c3 = coop_mma(a0, bM, c3);
        coop_load_b_row(bM, sB, 16 * 72 + 48, 72); c3 = coop_mma(a1, bM, c3);

        gpu_barrier();
        tk4 = tk4 + 8;
    }

    let warp_o_off: u32 = ly * 16 * 68;
    coop_store_c_row(c0, sO, warp_o_off + 0, 68);
    coop_store_c_row(c1, sO, warp_o_off + 16, 68);
    coop_store_c_row(c2, sO, warp_o_off + 32, 68);
    coop_store_c_row(c3, sO, warp_o_off + 48, 68);
    gpu_barrier();

    for r in 0..8 {
        let idx: u32 = (r as u32) * 64 + tid;
        let orow: u32 = idx >> 4;  // 0..31
        let oc4: u32 = idx & 15;   // 0..15
        let base: u32 = orow * 68 + (oc4 << 2);
        Y[(bm + orow) * N4 + bn4 + oc4] = vec4(sO[base + 0], sO[base + 1], sO[base + 2], sO[base + 3]);
    }
}

// 2. Tensor Core Backward dX GEMM: dX[M, K] = dY[M, N] @ W[K, N]^T
//    Grid: (K/64, M/32, 1), Workgroup: (32, 2, 1).
//    cfg = [M, K, N].
fn v4_tc_gemm_bwd_dx(
    dY: const Vec4[:],
    W: const Vec4[:],
    cfg: const u32[:],
    dX: distinct Vec4[:],
) {
    gpu_workgroup(32, 2, 1);
    var sA: F16[1280] = [f16_from_f32(0.0); 1280]; // 32 x 40 F16
    var sB: F16[2304] = [f16_from_f32(0.0); 2304]; // 32 x 72 F16 (transposed W[bk..bk+64, tn..tn+32])
    var sO: f32[2176] = [0.0; 2176];               // 32 x 68 f32

    let K4: u32 = cfg[1] >> 2;
    let N4: u32 = cfg[2] >> 2;
    let bm: u32 = gpu_wg_y() * 32;
    let bk: u32 = gpu_wg_x() * 64;
    let bk4: u32 = gpu_wg_x() * 16;
    let lx: u32 = gpu_lx();
    let ly: u32 = gpu_ly();
    let tid: u32 = ly * 32 + lx;
    let warp_a_off: u32 = ly * 16 * 40;

    var c0: CoopMatC = coop_zero_c();
    var c1: CoopMatC = coop_zero_c();
    var c2: CoopMatC = coop_zero_c();
    var c3: CoopMatC = coop_zero_c();

    var tn4: u32 = 0;
    while tn4 < N4 {
        // Load dY[32 x 32] into sA
        for r in 0..4 {
            let idx: u32 = (r as u32) * 64 + tid;
            let ar: u32 = idx >> 3;  // 0..31
            let ac4: u32 = idx & 7;  // 0..7
            let v: Vec4 = dY[(bm + ar) * N4 + tn4 + ac4];
            let dst: u32 = ar * 40 + (ac4 << 2);
            sA[dst + 0] = f16_from_f32(v.x);
            sA[dst + 1] = f16_from_f32(v.y);
            sA[dst + 2] = f16_from_f32(v.z);
            sA[dst + 3] = f16_from_f32(v.w);
        }
        // Load W[bk..bk+64, tn..tn+32] transposed into sB[32 x 72] (512 Vec4s = 8/thread)
        for r in 0..8 {
            let idx: u32 = (r as u32) * 64 + tid;
            let kw: u32 = idx >> 3;  // 0..63 (row of W = col of sB)
            let nc4: u32 = idx & 7;  // 0..7  (4 cols of W = 4 rows of sB)
            let v: Vec4 = W[(bk + kw) * N4 + tn4 + nc4];
            let nr: u32 = nc4 << 2;
            sB[(nr + 0) * 72 + kw] = f16_from_f32(v.x);
            sB[(nr + 1) * 72 + kw] = f16_from_f32(v.y);
            sB[(nr + 2) * 72 + kw] = f16_from_f32(v.z);
            sB[(nr + 3) * 72 + kw] = f16_from_f32(v.w);
        }
        gpu_barrier();

        var a0: CoopMatA = coop_init_a();
        var a1: CoopMatA = coop_init_a();
        coop_load_a_row(a0, sA, warp_a_off + 0, 40);
        coop_load_a_row(a1, sA, warp_a_off + 16, 40);

        var bM: CoopMatB = coop_init_b();
        coop_load_b_row(bM, sB, 0 * 72 + 0, 72);   c0 = coop_mma(a0, bM, c0);
        coop_load_b_row(bM, sB, 16 * 72 + 0, 72);  c0 = coop_mma(a1, bM, c0);
        coop_load_b_row(bM, sB, 0 * 72 + 16, 72);  c1 = coop_mma(a0, bM, c1);
        coop_load_b_row(bM, sB, 16 * 72 + 16, 72); c1 = coop_mma(a1, bM, c1);
        coop_load_b_row(bM, sB, 0 * 72 + 32, 72);  c2 = coop_mma(a0, bM, c2);
        coop_load_b_row(bM, sB, 16 * 72 + 32, 72); c2 = coop_mma(a1, bM, c2);
        coop_load_b_row(bM, sB, 0 * 72 + 48, 72);  c3 = coop_mma(a0, bM, c3);
        coop_load_b_row(bM, sB, 16 * 72 + 48, 72); c3 = coop_mma(a1, bM, c3);

        gpu_barrier();
        tn4 = tn4 + 8;
    }

    let warp_o_off: u32 = ly * 16 * 68;
    coop_store_c_row(c0, sO, warp_o_off + 0, 68);
    coop_store_c_row(c1, sO, warp_o_off + 16, 68);
    coop_store_c_row(c2, sO, warp_o_off + 32, 68);
    coop_store_c_row(c3, sO, warp_o_off + 48, 68);
    gpu_barrier();

    for r in 0..8 {
        let idx: u32 = (r as u32) * 64 + tid;
        let orow: u32 = idx >> 4;
        let oc4: u32 = idx & 15;
        let base: u32 = orow * 68 + (oc4 << 2);
        dX[(bm + orow) * K4 + bk4 + oc4] = vec4(sO[base + 0], sO[base + 1], sO[base + 2], sO[base + 3]);
    }
}

// 3. Tensor Core Backward dW Split-K GEMM: Part[sz, K, N] = X[m0..m1, K]^T @ dY[m0..m1, N]
//    Grid: (N/64, K/32, 16), Workgroup: (32, 2, 1).
//    cfg = [M, K, N].
fn v4_tc_gemm_bwd_dw(
    X: const Vec4[:],
    dY: const Vec4[:],
    cfg: const u32[:],
    Part: distinct Vec4[:],
) {
    gpu_workgroup(32, 2, 1);
    var sA: F16[1280] = [f16_from_f32(0.0); 1280]; // 32 x 40 F16 (transposed X[tm..tm+32, bk..bk+32])
    var sB: F16[2304] = [f16_from_f32(0.0); 2304]; // 32 x 72 F16 (dY[tm..tm+32, bn..bn+64])
    var sO: f32[2176] = [0.0; 2176];               // 32 x 68 f32

    let M: u32 = cfg[0];
    let K: u32 = cfg[1];
    let K4: u32 = K >> 2;
    let N4: u32 = cfg[2] >> 2;
    let bk: u32 = gpu_wg_y() * 32;
    let bk4: u32 = gpu_wg_y() * 8;
    let bn4: u32 = gpu_wg_x() * 16;
    let sz: u32 = gpu_wg_z();
    let lx: u32 = gpu_lx();
    let ly: u32 = gpu_ly();
    let tid: u32 = ly * 32 + lx;
    let warp_a_off: u32 = ly * 16 * 40;

    let chunk: u32 = M >> 4;
    let m0: u32 = sz * chunk;
    let m1: u32 = m0 + chunk;

    var c0: CoopMatC = coop_zero_c();
    var c1: CoopMatC = coop_zero_c();
    var c2: CoopMatC = coop_zero_c();
    var c3: CoopMatC = coop_zero_c();

    var tm: u32 = m0;
    while tm < m1 {
        // Load X[tm..tm+32, bk..bk+32] transposed into sA[32 x 40] (256 Vec4s = 4/thread)
        for r in 0..4 {
            let idx: u32 = (r as u32) * 64 + tid;
            let mr: u32 = idx >> 3;  // 0..31 (row of X = col of sA)
            let kc4: u32 = idx & 7;  // 0..7  (4 cols of X = 4 rows of sA)
            let v: Vec4 = X[(tm + mr) * K4 + bk4 + kc4];
            let kr: u32 = kc4 << 2;
            sA[(kr + 0) * 40 + mr] = f16_from_f32(v.x);
            sA[(kr + 1) * 40 + mr] = f16_from_f32(v.y);
            sA[(kr + 2) * 40 + mr] = f16_from_f32(v.z);
            sA[(kr + 3) * 40 + mr] = f16_from_f32(v.w);
        }
        // Load dY[tm..tm+32, bn..bn+64] into sB[32 x 72] (512 Vec4s = 8/thread)
        for r in 0..8 {
            let idx: u32 = (r as u32) * 64 + tid;
            let br: u32 = idx >> 4;  // 0..31
            let bc4: u32 = idx & 15; // 0..15
            let v: Vec4 = dY[(tm + br) * N4 + bn4 + bc4];
            let dst: u32 = br * 72 + (bc4 << 2);
            sB[dst + 0] = f16_from_f32(v.x);
            sB[dst + 1] = f16_from_f32(v.y);
            sB[dst + 2] = f16_from_f32(v.z);
            sB[dst + 3] = f16_from_f32(v.w);
        }
        gpu_barrier();

        var a0: CoopMatA = coop_init_a();
        var a1: CoopMatA = coop_init_a();
        coop_load_a_row(a0, sA, warp_a_off + 0, 40);
        coop_load_a_row(a1, sA, warp_a_off + 16, 40);

        var bM: CoopMatB = coop_init_b();
        coop_load_b_row(bM, sB, 0 * 72 + 0, 72);   c0 = coop_mma(a0, bM, c0);
        coop_load_b_row(bM, sB, 16 * 72 + 0, 72);  c0 = coop_mma(a1, bM, c0);
        coop_load_b_row(bM, sB, 0 * 72 + 16, 72);  c1 = coop_mma(a0, bM, c1);
        coop_load_b_row(bM, sB, 16 * 72 + 16, 72); c1 = coop_mma(a1, bM, c1);
        coop_load_b_row(bM, sB, 0 * 72 + 32, 72);  c2 = coop_mma(a0, bM, c2);
        coop_load_b_row(bM, sB, 16 * 72 + 32, 72); c2 = coop_mma(a1, bM, c2);
        coop_load_b_row(bM, sB, 0 * 72 + 48, 72);  c3 = coop_mma(a0, bM, c3);
        coop_load_b_row(bM, sB, 16 * 72 + 48, 72); c3 = coop_mma(a1, bM, c3);

        gpu_barrier();
        tm = tm + 32;
    }

    let warp_o_off: u32 = ly * 16 * 68;
    coop_store_c_row(c0, sO, warp_o_off + 0, 68);
    coop_store_c_row(c1, sO, warp_o_off + 16, 68);
    coop_store_c_row(c2, sO, warp_o_off + 32, 68);
    coop_store_c_row(c3, sO, warp_o_off + 48, 68);
    gpu_barrier();

    let pbase4: u32 = sz * K * N4;
    for r in 0..8 {
        let idx: u32 = (r as u32) * 64 + tid;
        let orow: u32 = idx >> 4;
        let oc4: u32 = idx & 15;
        let base: u32 = orow * 68 + (oc4 << 2);
        Part[pbase4 + (bk + orow) * N4 + bn4 + oc4] = vec4(sO[base + 0], sO[base + 1], sO[base + 2], sO[base + 3]);
    }
}
