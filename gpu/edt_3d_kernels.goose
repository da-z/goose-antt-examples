// Idiomatic Goose GPU kernels for AnTT-Verified Exact Division-Free 3D Euclidean Distance Transform.
// Compiled directly to Vulkan 1.4 SPIR-V via `goose-antt compile-gpu` (zero hand-written GLSL).
// Calls the AnTT-verified exact i32 functions from examples/edt_3d/edt_core.goose directly.
//
// Volume: 128 x 128 x 128 = 2,097,152 voxels.
// Pass 1 (X): SMEM-coalesced binary left-right linear sweep (zero divisions, zero parabola stack).
// Pass 2 (Y) & Pass 3 (Z): 1-warp (32-thread) bank-conflict-free SMEM parabola hulls
//   (`s_v[slot * 32 + lx]`, `s_pv[slot * 32 + lx]`, 32 KB total SMEM — zero local-memory spill!)
//   with 100% warp-coalesced global loads/stores and division-free cross-multiplication FH.

import gpu_lang;
import edt_core from "../examples/edt_3d";

// 1. Pass X: 512 workgroups (128 z-slices x 4 blocks of 32 y-rows) x 128 threads.
//    Coalesced load of 32x128 mask into SMEM (padded stride 129), exact binary left-right
//    sweep per row using AnTT-verified edt_step_dist & edt_min_sq, coalesced store to buf_a.
fn edt_pass_x_gpu(
    buf_a: distinct i32[:],
    mask_i32: const i32[:],
) {
    gpu_workgroup(128, 1, 1);
    var s_m: i32[4128] = [0; 4128];
    var s_dl: i32[4128] = [0; 4128];
    let wg: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let z: u32 = wg >> 2;
    let y0: u32 = (wg & 3) * 32;
    let base: u32 = z * 16384 + y0 * 128;

    for r in 0..32 {
        let ru: u32 = r as u32;
        s_m[ru * 129 + lx] = mask_i32[base + ru * 128 + lx];
    }
    gpu_barrier();

    if lx < 32 {
        let row_off: u32 = lx * 129;
        var cur: i32 = 256;
        for x in 0..128 {
            let xu: u32 = x as u32;
            cur = edt_step_dist(cur, s_m[row_off + xu]);
            s_dl[row_off + xu] = cur;
        }
        cur = 256;
        var x: i32 = 127;
        while x >= 0 {
            let xu: u32 = x as u32;
            cur = edt_step_dist(cur, s_m[row_off + xu]);
            s_m[row_off + xu] = edt_min_sq(s_dl[row_off + xu], cur);
            x = x - 1;
        }
    }
    gpu_barrier();

    for r in 0..32 {
        let ru: u32 = r as u32;
        buf_a[base + ru * 128 + lx] = s_m[ru * 129 + lx];
    }
}

// 2. Pass Y: 512 workgroups (128 z-slices x 4 warp-blocks of 32 x-cols) x 32 threads.
//    100% warp-coalesced across x, zero bank conflicts in SMEM hull, zero local-memory spill.
fn edt_pass_y_gpu(
    buf_b: distinct i32[:],
    buf_a: const i32[:],
) {
    gpu_workgroup(32, 1, 1);
    var s_v: i32[4096] = [0; 4096];
    var s_pv: i32[4096] = [0; 4096];
    let wg: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let z: u32 = wg >> 2;
    let x: u32 = (wg & 3) * 32 + lx;
    let base: u32 = z * 16384 + x;

    var top: i32 = -1;
    for q in 0..128 {
        let qu: u32 = q as u32;
        let fq: i32 = buf_a[base + qu * 128];
        if fq < 65536 {
            let qi: i32 = q as i32;
            let val_q: i32 = edt_parabola_val(fq, qi);
            while top >= 1 {
                let tu: u32 = top as u32;
                let pm: u32 = (top - 1) as u32;
                if edt_cross_pop(val_q, s_pv[tu * 32 + lx], s_pv[pm * 32 + lx], qi, s_v[tu * 32 + lx], s_v[pm * 32 + lx]) != 0 {
                    top = top - 1;
                } else {
                    break;
                }
            }
            top = top + 1;
            let tu: u32 = top as u32;
            s_v[tu * 32 + lx] = qi;
            s_pv[tu * 32 + lx] = val_q;
        }
    }

    if top < 0 {
        for p in 0..128 {
            buf_b[base + (p as u32) * 128] = 65536;
        }
        return;
    }

    var k: i32 = 0;
    for p in 0..128 {
        let pi: i32 = p as i32;
        while k < top {
            let ku: u32 = k as u32;
            let vk: i32 = s_v[ku * 32 + lx];
            let fk: i32 = s_pv[ku * 32 + lx] - vk * vk;
            let vn: i32 = s_v[(ku + 1) * 32 + lx];
            let fn_val: i32 = s_pv[(ku + 1) * 32 + lx] - vn * vn;
            if edt_advance_check(fk, vk, fn_val, vn, pi) != 0 {
                k = k + 1;
            } else {
                break;
            }
        }
        let ku: u32 = k as u32;
        let vk: i32 = s_v[ku * 32 + lx];
        let fk: i32 = s_pv[ku * 32 + lx] - vk * vk;
        buf_b[base + (p as u32) * 128] = edt_clamp_inf(edt_sq_eval(fk, vk, pi));
    }
}

// 3. Pass Z: 512 workgroups (128 y-rows x 4 warp-blocks of 32 x-cols) x 32 threads.
//    100% warp-coalesced across x, zero bank conflicts in SMEM hull, zero local-memory spill.
fn edt_pass_z_gpu(
    buf_a: distinct i32[:],
    buf_b: const i32[:],
) {
    gpu_workgroup(32, 1, 1);
    var s_v: i32[4096] = [0; 4096];
    var s_pv: i32[4096] = [0; 4096];
    let wg: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let y: u32 = wg >> 2;
    let x: u32 = (wg & 3) * 32 + lx;
    let xy: u32 = y * 128 + x;

    var top: i32 = -1;
    for q in 0..128 {
        let qu: u32 = q as u32;
        let fq: i32 = buf_b[qu * 16384 + xy];
        if fq < 65536 {
            let qi: i32 = q as i32;
            let val_q: i32 = edt_parabola_val(fq, qi);
            while top >= 1 {
                let tu: u32 = top as u32;
                let pm: u32 = (top - 1) as u32;
                if edt_cross_pop(val_q, s_pv[tu * 32 + lx], s_pv[pm * 32 + lx], qi, s_v[tu * 32 + lx], s_v[pm * 32 + lx]) != 0 {
                    top = top - 1;
                } else {
                    break;
                }
            }
            top = top + 1;
            let tu: u32 = top as u32;
            s_v[tu * 32 + lx] = qi;
            s_pv[tu * 32 + lx] = val_q;
        }
    }

    if top < 0 {
        for p in 0..128 {
            buf_a[(p as u32) * 16384 + xy] = 65536;
        }
        return;
    }

    var k: i32 = 0;
    for p in 0..128 {
        let pi: i32 = p as i32;
        while k < top {
            let ku: u32 = k as u32;
            let vk: i32 = s_v[ku * 32 + lx];
            let fk: i32 = s_pv[ku * 32 + lx] - vk * vk;
            let vn: i32 = s_v[(ku + 1) * 32 + lx];
            let fn_val: i32 = s_pv[(ku + 1) * 32 + lx] - vn * vn;
            if edt_advance_check(fk, vk, fn_val, vn, pi) != 0 {
                k = k + 1;
            } else {
                break;
            }
        }
        let ku: u32 = k as u32;
        let vk: i32 = s_v[ku * 32 + lx];
        let fk: i32 = s_pv[ku * 32 + lx] - vk * vk;
        buf_a[(p as u32) * 16384 + xy] = edt_clamp_inf(edt_sq_eval(fk, vk, pi));
    }
}
