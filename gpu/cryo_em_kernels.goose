// Idiomatic Goose GPU kernels for Cryo-EM 3D Single-Particle Orientation Matching (RELION E-step).
//
// Type-checked by `goose check` AND transpiled directly to Vulkan 1.4 SPIR-V
// via `goose-antt compile-gpu` using the AnTT-verified `examples/cryo_em` core.
//
// Implements a fused 32x64 `Vec4` shared-memory tiled RELION E-step kernel:
//   sq_diff(p, r) = sum_k obs[p,k]^2 - 2 * sum_k (obs[p,k]*ctf[p,k])*ref[r,k] + sum_k ctf[p,k]^2 * ref[r,k]^2
// followed by AnTT-verified `cryo_log_weight` orientation reduction.

import gpu_lang;
import cryo_core from "../examples/cryo_em";

// 1. Precompute per-particle weighted Fourier vectors on GPU:
//    oc[p, k] = -2 * obs[p, k] * ctf[p, k],  c2[p, k] = ctf[p, k]^2,  obs_norm[p] = sum_k obs[p, k]^2
fn cryo_prep_particles(
    obs: const f32[:],
    ctf: const f32[:],
    cfg: const u32[:],
    oc_out: f32[:],
    c2_out: f32[:],
    obs_norm: f32[:],
) {
    gpu_workgroup(256, 1, 1);
    var sRed: f32[256] = [0.0; 256];
    let p: u32 = gpu_wg_x();
    let k: u32 = gpu_lx();
    let D: u32 = cfg[1]; // 256
    let idx: u32 = p * D + k;

    let ov: f32 = obs[idx];
    let cv: f32 = ctf[idx];
    oc_out[idx] = -2.0 * ov * cv;
    c2_out[idx] = cv * cv;
    sRed[k] = ov * ov;
    gpu_barrier();
    if k < 128 { sRed[k] += sRed[k + 128]; } gpu_barrier();
    if k < 64  { sRed[k] += sRed[k + 64];  } gpu_barrier();
    if k < 32  { sRed[k] += sRed[k + 32];  } gpu_barrier();
    if k < 16  { sRed[k] += sRed[k + 16];  } gpu_barrier();
    if k < 8   { sRed[k] += sRed[k + 8];   } gpu_barrier();
    if k < 4   { sRed[k] += sRed[k + 4];   } gpu_barrier();
    if k < 2   { sRed[k] += sRed[k + 2];   } gpu_barrier();
    if k == 0  { obs_norm[p] = sRed[0] + sRed[1]; }
}

// 2. Fused 32x64 `Vec4` Dual-GEMM RELION E-step Squared-Difference Tile Kernel!
//    Computes D[p, r] = obs_norm[p] + sum_k (OC[p, k] * R[k, r] + C2[p, k] * R2[k, r])
//    in a SINGLE 32x64 tile pass (16x8 = 128 threads/WG, K_TILE = 32, Vec4 LDG.E.128/LDS.128/STG.E.128!).
//    cfg = [P, D, R]  (D = 256 -> D4 = 64, R = 1024 -> R4 = 256)
fn cryo_sqdiff_tiled(
    OC: const Vec4[:],       // [P, D/4]  (-2 * obs * ctf)
    C2: const Vec4[:],       // [P, D/4]  (ctf^2)
    Refs: const Vec4[:],     // [D, R/4]  (ref projections)
    Refs2: const Vec4[:],    // [D, R/4]  (ref^2)
    obs_norm: const f32[:],  // [P]
    cfg: const u32[:],
    Dist: Vec4[:],           // [P, R/4]
) {
    gpu_workgroup(16, 8, 1);
    var sOC: Vec4[256] = [vec4_splat(0.0); 256]; // 32 rows x 8 vec4 (K_TILE=32)
    var sC2: Vec4[256] = [vec4_splat(0.0); 256];
    var sR:  Vec4[512] = [vec4_splat(0.0); 512]; // 32 K x 16 vec4 (64 cols)
    var sR2: Vec4[512] = [vec4_splat(0.0); 512];

    let P: u32 = cfg[0];
    let D: u32 = cfg[1];
    let R4: u32 = cfg[2] >> 2;
    let D4: u32 = D >> 2;
    let lx: u32 = gpu_lx(); // 0..15 (col4 within 64-col tile)
    let ly: u32 = gpu_ly(); // 0..7  (4 rows per thread -> 32 rows/WG)
    let tid: u32 = ly * 16 + lx;
    let row0: u32 = gpu_wg_y() * 32;
    let col4: u32 = gpu_wg_x() * 16 + lx;

    let rp: u32 = row0 + ly * 4;
    var c0: Vec4 = vec4_splat(obs_norm[rp]);
    var c1: Vec4 = vec4_splat(obs_norm[rp + 1]);
    var c2: Vec4 = vec4_splat(obs_norm[rp + 2]);
    var c3: Vec4 = vec4_splat(obs_norm[rp + 3]);

    let a_r: u32 = tid >> 3;
    let a_k4: u32 = tid & 7;
    var kt: u32 = 0;
    while kt < D {
        let kt4: u32 = kt >> 2;
        sOC[a_r * 8 + a_k4] = OC[(row0 + a_r) * D4 + kt4 + a_k4];
        sC2[a_r * 8 + a_k4] = C2[(row0 + a_r) * D4 + kt4 + a_k4];
        sOC[(a_r + 16) * 8 + a_k4] = OC[(row0 + a_r + 16) * D4 + kt4 + a_k4];
        sC2[(a_r + 16) * 8 + a_k4] = C2[(row0 + a_r + 16) * D4 + kt4 + a_k4];

        let r_base0: u32 = (kt + ly) * R4 + col4;
        sR[ly * 16 + lx]        = Refs[r_base0];
        sR[(ly + 8) * 16 + lx]  = Refs[r_base0 + 8 * R4];
        sR[(ly + 16) * 16 + lx] = Refs[r_base0 + 16 * R4];
        sR[(ly + 24) * 16 + lx] = Refs[r_base0 + 24 * R4];

        sR2[ly * 16 + lx]        = Refs2[r_base0];
        sR2[(ly + 8) * 16 + lx]  = Refs2[r_base0 + 8 * R4];
        sR2[(ly + 16) * 16 + lx] = Refs2[r_base0 + 16 * R4];
        sR2[(ly + 24) * 16 + lx] = Refs2[r_base0 + 24 * R4];
        gpu_barrier();

        for k4 in 0..8 {
            let kb: u32 = ((k4 as u32) << 6) + lx;
            let r0: Vec4 = sR[kb];       let q0: Vec4 = sR2[kb];
            let r1: Vec4 = sR[kb + 16];  let q1: Vec4 = sR2[kb + 16];
            let r2: Vec4 = sR[kb + 32];  let q2: Vec4 = sR2[kb + 32];
            let r3: Vec4 = sR[kb + 48];  let q3: Vec4 = sR2[kb + 48];

            let ab0: u32 = (ly * 4) * 8 + (k4 as u32);
            let oc0: Vec4 = sOC[ab0];      let cv0: Vec4 = sC2[ab0];
            let oc1: Vec4 = sOC[ab0 + 8];  let cv1: Vec4 = sC2[ab0 + 8];
            let oc2: Vec4 = sOC[ab0 + 16]; let cv2: Vec4 = sC2[ab0 + 16];
            let oc3: Vec4 = sOC[ab0 + 24]; let cv3: Vec4 = sC2[ab0 + 24];

            c0 = vec4_fma(oc0.x, r0, vec4_fma(oc0.y, r1, vec4_fma(oc0.z, r2, vec4_fma(oc0.w, r3, c0))));
            c0 = vec4_fma(cv0.x, q0, vec4_fma(cv0.y, q1, vec4_fma(cv0.z, q2, vec4_fma(cv0.w, q3, c0))));

            c1 = vec4_fma(oc1.x, r0, vec4_fma(oc1.y, r1, vec4_fma(oc1.z, r2, vec4_fma(oc1.w, r3, c1))));
            c1 = vec4_fma(cv1.x, q0, vec4_fma(cv1.y, q1, vec4_fma(cv1.z, q2, vec4_fma(cv1.w, q3, c1))));

            c2 = vec4_fma(oc2.x, r0, vec4_fma(oc2.y, r1, vec4_fma(oc2.z, r2, vec4_fma(oc2.w, r3, c2))));
            c2 = vec4_fma(cv2.x, q0, vec4_fma(cv2.y, q1, vec4_fma(cv2.z, q2, vec4_fma(cv2.w, q3, c2))));

            c3 = vec4_fma(oc3.x, r0, vec4_fma(oc3.y, r1, vec4_fma(oc3.z, r2, vec4_fma(oc3.w, r3, c3))));
            c3 = vec4_fma(cv3.x, q0, vec4_fma(cv3.y, q1, vec4_fma(cv3.z, q2, vec4_fma(cv3.w, q3, c3))));
        }
        gpu_barrier();
        kt += 32;
    }

    if rp + 3 < P {
        Dist[rp * R4 + col4]       = c0;
        Dist[(rp + 1) * R4 + col4] = c1;
        Dist[(rp + 2) * R4 + col4] = c2;
        Dist[(rp + 3) * R4 + col4] = c3;
    }
}

// 3. Per-particle best orientation & AnTT-verified `cryo_log_weight` reduction (1 WG per particle)
fn cryo_best_orient(
    Dist: const f32[:],
    cfg: const u32[:],
    best_ref: u32[:],
    best_ll: f32[:],
) {
    gpu_workgroup(256, 1, 1);
    var sVal: f32[256] = [0.0; 256];
    var sIdx: u32[256] = [0; 256];
    let p: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let R: u32 = cfg[2];
    let base: u32 = p * R;

    var bv: f32 = 1e30;
    var bi: u32 = 0;
    var r: u32 = lx;
    while r < R {
        let v: f32 = Dist[base + r];
        if v < bv {
            bv = v;
            bi = r;
        }
        r += 256;
    }
    sVal[lx] = bv;
    sIdx[lx] = bi;
    gpu_barrier();

    if lx < 128 { if sVal[lx + 128] < sVal[lx] { sVal[lx] = sVal[lx + 128]; sIdx[lx] = sIdx[lx + 128]; } } gpu_barrier();
    if lx < 64  { if sVal[lx + 64]  < sVal[lx] { sVal[lx] = sVal[lx + 64];  sIdx[lx] = sIdx[lx + 64];  } } gpu_barrier();
    if lx < 32  { if sVal[lx + 32]  < sVal[lx] { sVal[lx] = sVal[lx + 32];  sIdx[lx] = sIdx[lx + 32];  } } gpu_barrier();
    if lx < 16  { if sVal[lx + 16]  < sVal[lx] { sVal[lx] = sVal[lx + 16];  sIdx[lx] = sIdx[lx + 16];  } } gpu_barrier();
    if lx < 8   { if sVal[lx + 8]   < sVal[lx] { sVal[lx] = sVal[lx + 8];   sIdx[lx] = sIdx[lx + 8];   } } gpu_barrier();
    if lx < 4   { if sVal[lx + 4]   < sVal[lx] { sVal[lx] = sVal[lx + 4];   sIdx[lx] = sIdx[lx + 4];   } } gpu_barrier();
    if lx < 2   { if sVal[lx + 2]   < sVal[lx] { sVal[lx] = sVal[lx + 2];   sIdx[lx] = sIdx[lx + 2];   } } gpu_barrier();
    if lx == 0 {
        var mv: f32 = sVal[0];
        var mi: u32 = sIdx[0];
        if sVal[1] < mv { mv = sVal[1]; mi = sIdx[1]; }
        let cl: f32 = gpu_min(256.0, gpu_max(0.0, mv));
        best_ref[p] = mi;
        best_ll[p] = cryo_log_weight(cl, 0.5);
    }
}
