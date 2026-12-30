// Idiomatic Goose GPU kernels for Astrophysics-to-Medicine RKL2 Super-Time-Stepping.
//
// Type-checked by `goose check` AND transpiled directly to Vulkan 1.4 SPIR-V
// via `goose-antt compile-gpu` using the AnTT-verified `examples/rkl2_sts` core
// (`rkl2_laplacian_7pt`, `rkl2_stage1_step`, `rkl2_stage_step`).
// Zero hand-written GLSL.

import gpu_lang;
import rkl2_core from "../examples/rkl2_sts";

// Fused Stage 0 + Stage 1 for 128x128x64 3D Neumann diffusion:
// computes f0 = laplacian(y0), ya = y0, yb = y0 + mt1_dt * f0, and initializes stage counter = 2.
fn rkl2_gpu_stage01(
    y0: const f32[:],
    coeffs: const f32[:],
    f0: distinct f32[:],
    ya: distinct f32[:],
    yb: distinct f32[:],
    st_out: distinct u32[:],
) {
    gpu_workgroup(256, 1, 1);
    par for i in 0..y0.len {
        let idx: u32 = i as! u32;
        let nx: u32 = 128;
        let ny: u32 = 128;
        let nz: u32 = 64;
        let plane: u32 = 16384;
        let x: u32 = idx & 127;
        let y: u32 = (idx >> 7) & 127;
        let z: u32 = idx >> 14;
        let xm: u32 = if x > 0 { idx - 1 } else { idx };
        let xp: u32 = if x + 1 < nx { idx + 1 } else { idx };
        let ym: u32 = if y > 0 { idx - nx } else { idx };
        let yp: u32 = if y + 1 < ny { idx + nx } else { idx };
        let zm: u32 = if z > 0 { idx - plane } else { idx };
        let zp: u32 = if z + 1 < nz { idx + plane } else { idx };

        let uc: f32 = y0[idx];
        let lap: f32 = rkl2_laplacian_7pt(uc, y0[xm], y0[xp], y0[ym], y0[yp], y0[zm], y0[zp]);
        f0[i] = lap;
        ya[i] = uc;
        yb[i] = rkl2_stage1_step(uc, lap, coeffs[0]);
        if idx == 0 {
            st_out[i] = 2;
        }
    }
}

// Fused Stage j (j = 2..s) for 128x128x64 3D Neumann diffusion:
// reads stage index j = st_in[0], loads (mu, nu, mt_dt, gt_dt) from coeffs[j*4..],
// computes laplacian(y_prev), updates y_io in-place via AnTT-verified delta-form `rkl2_stage_step`,
// and writes st_out[0] = st_in[0] + 1 (disjoint ping-pong state buffer).
fn rkl2_gpu_stage_j(
    y_prev: const f32[:],
    y0: const f32[:],
    f0: const f32[:],
    coeffs: const f32[:],
    st_in: const u32[:],
    y_io: distinct f32[:],
    st_out: distinct u32[:],
) {
    gpu_workgroup(256, 1, 1);
    par for i in 0..y0.len {
        let idx: u32 = i as! u32;
        let nx: u32 = 128;
        let ny: u32 = 128;
        let nz: u32 = 64;
        let plane: u32 = 16384;
        let x: u32 = idx & 127;
        let y: u32 = (idx >> 7) & 127;
        let z: u32 = idx >> 14;
        let xm: u32 = if x > 0 { idx - 1 } else { idx };
        let xp: u32 = if x + 1 < nx { idx + 1 } else { idx };
        let ym: u32 = if y > 0 { idx - nx } else { idx };
        let yp: u32 = if y + 1 < ny { idx + nx } else { idx };
        let zm: u32 = if z > 0 { idx - plane } else { idx };
        let zp: u32 = if z + 1 < nz { idx + plane } else { idx };

        let j: u32 = st_in[0];
        let cb: u32 = j * 4;
        let mu: f32 = coeffs[cb];
        let nu: f32 = coeffs[cb + 1];
        let mt_dt: f32 = coeffs[cb + 2];
        let gt_dt: f32 = coeffs[cb + 3];

        let uc: f32 = y_prev[idx];
        let lap: f32 = rkl2_laplacian_7pt(uc, y_prev[xm], y_prev[xp], y_prev[ym], y_prev[yp], y_prev[zm], y_prev[zp]);
        y_io[i] = rkl2_stage_step(uc, y_io[i], y0[idx], lap, f0[idx], mu, nu, mt_dt, gt_dt);
        if idx == 0 {
            st_out[i] = st_in[0] + 1;
        }
    }
}

// Copy final super-step output Y_s into y0 for the next super-step.
fn rkl2_gpu_copy(
    src: const f32[:],
    dst: distinct f32[:],
) {
    gpu_workgroup(256, 1, 1);
    par for i in 0..src.len {
        dst[i] = src[i];
    }
}
