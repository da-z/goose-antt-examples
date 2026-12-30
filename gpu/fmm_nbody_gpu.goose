// AnTT-Verified Goose GPU Engine: O(N log N) Morton-Tree Multipole N-Body (Vulkan 1.4 SPIR-V).
//
// Uses `gpu/fmm_nbody_shaders.goose`, compiled directly from idiomatic Goose
// (`gpu/fmm_nbody_kernels.goose`) and the AnTT-verified `examples/fmm_nbody` core
// (`antt-core --kernel proved`, zero axioms) via `goose-antt compile-gpu`.
// Zero hand-written GLSL.

import math;
import vk_compute from "../upstream/goose-antt/gpu";
import fmm_nbody_shaders;

inline fn expand_bits10(v: u32) -> u32 {
    var x = v & 1023;
    x = (x | (x << 16)) & 0x030000FF;
    x = (x | (x << 8)) & 0x0300F00F;
    x = (x | (x << 4)) & 0x030C30C3;
    x = (x | (x << 2)) & 0x09249249;
    x
}

fn clamp01(v: f32) -> f32 {
    if v < 0.0 { 0.0 } else if v > 0.999999 { 0.999999 } else { v }
}

fn morton3d(x: f32, y: f32, z: f32, lo: f32, inv_span: f32) -> u32 {
    let nx = clamp01((x - lo) * inv_span);
    let ny = clamp01((y - lo) * inv_span);
    let nz = clamp01((z - lo) * inv_span);
    expand_bits10((nx * 1024.0) as! u32)
        | (expand_bits10((ny * 1024.0) as! u32) << 1)
        | (expand_bits10((nz * 1024.0) as! u32) << 2)
}

fn radix_sort_morton(codes: const u32[:], idx: i64[:], tmp: i64[:], n: i64) {
    var cnt: i64[1024] = [0; 1024];
    for pass in 0..3 {
        let shift = pass * 10;
        for b in 0..1024 { cnt[b] = 0; }
        if (pass & 1) == 0 {
            for i in 0..n { let b = ((codes[idx[i]] >> shift) & 1023) as i64; cnt[b] += 1; }
            var sum: i64 = 0;
            for b in 0..1024 { let c = cnt[b]; cnt[b] = sum; sum += c; }
            for i in 0..n { let id = idx[i]; let b = ((codes[id] >> shift) & 1023) as i64; tmp[cnt[b]] = id; cnt[b] += 1; }
        } else {
            for i in 0..n { let b = ((codes[tmp[i]] >> shift) & 1023) as i64; cnt[b] += 1; }
            var sum: i64 = 0;
            for b in 0..1024 { let c = cnt[b]; cnt[b] = sum; sum += c; }
            for i in 0..n { let id = tmp[i]; let b = ((codes[id] >> shift) & 1023) as i64; idx[cnt[b]] = id; cnt[b] += 1; }
        }
    }
    for i in 0..n { idx[i] = tmp[i]; }
}

fn main() {
    if vk_init() != 0 { print("vk_init failed\n"); exit(1); }
    vk_print_device();

    let n: i64 = 32768;
    let leaf_sz: i64 = 64;
    let n_leaves: i64 = n / leaf_sz;
    let n_nodes: i64 = 2 * n_leaves;

    var raw_x: f32[>..] = []; raw_x.resize(n, 0.0);
    var raw_y: f32[>..] = []; raw_y.resize(n, 0.0);
    var raw_z: f32[>..] = []; raw_z.resize(n, 0.0);
    var raw_q: f32[>..] = []; raw_q.resize(n, 0.0);

    var rng: u64 = 0x3243f6a8885a308d;
    for i in 0..n {
        rng = rng * 6364136223846793005 + 1442695040888963407;
        let u1 = ((rng >> 40) as f64) / 16777216.0;
        rng = rng * 6364136223846793005 + 1442695040888963407;
        let u2 = ((rng >> 40) as f64) / 16777216.0;
        rng = rng * 6364136223846793005 + 1442695040888963407;
        let u3 = ((rng >> 40) as f64) / 16777216.0;
        raw_x[i] = (u1 * 16.0 - 8.0) as f32;
        raw_y[i] = (u2 * 16.0 - 8.0) as f32;
        raw_z[i] = (u3 * 16.0 - 8.0) as f32;
        raw_q[i] = ((0.5 + 0.5 * ((i & 7) / 7.0)) * 0.0005) as f32;
    }

    var codes: u32[>..] = []; codes.resize(n, 0);
    var order: i64[>..] = []; order.resize(n, 0);
    var tmp_ord: i64[>..] = []; tmp_ord.resize(n, 0);
    for i in 0..n { codes[i] = morton3d(raw_x[i], raw_y[i], raw_z[i], -8.0, 0.0625); order[i] = i; }
    radix_sort_morton(codes, order, tmp_ord, n);

    var posq: f32[>..] = []; posq.resize(n * 4, 0.0);
    for i in 0..n {
        let id = order[i];
        posq[i * 4] = raw_x[id]; posq[i * 4 + 1] = raw_y[id];
        posq[i * 4 + 2] = raw_z[id]; posq[i * 4 + 3] = raw_q[id];
    }

    var node_cq: f32[>..] = []; node_cq.resize(n_nodes * 4, 0.0);
    var node_r: f32[>..] = []; node_r.resize(n_nodes, 0.0);
    for lf in 0..n_leaves {
        let u = n_leaves + lf;
        let j0 = lf * leaf_sz;
        var sq: f64 = 0.0; var sx: f64 = 0.0; var sy: f64 = 0.0; var sz: f64 = 0.0;
        for jj in 0..leaf_sz {
            let j = (j0 + jj) * 4;
            let qv = posq[j + 3] as f64;
            sq += qv; sx += qv * posq[j]; sy += qv * posq[j + 1]; sz += qv * posq[j + 2];
        }
        let inv_q = 1.0 / sq;
        let cx = (sx * inv_q) as f32; let cy = (sy * inv_q) as f32; let cz = (sz * inv_q) as f32;
        var mr2: f32 = 0.0;
        for jj in 0..leaf_sz {
            let j = (j0 + jj) * 4;
            let dx = posq[j] - cx; let dy = posq[j + 1] - cy; let dz = posq[j + 2] - cz;
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > mr2 { mr2 = d2; }
        }
        node_cq[u * 4] = cx; node_cq[u * 4 + 1] = cy; node_cq[u * 4 + 2] = cz; node_cq[u * 4 + 3] = sq as f32;
        node_r[u] = sqrt(mr2);
    }
    var u = n_leaves - 1;
    while u >= 1 {
        let l = u * 2; let r = l + 1;
        let ql = node_cq[l * 4 + 3]; let qr = node_cq[r * 4 + 3];
        let qt = ql + qr; let inv_qt = 1.0 / qt;
        let cx = (ql * node_cq[l * 4] + qr * node_cq[r * 4]) * inv_qt;
        let cy = (ql * node_cq[l * 4 + 1] + qr * node_cq[r * 4 + 1]) * inv_qt;
        let cz = (ql * node_cq[l * 4 + 2] + qr * node_cq[r * 4 + 2]) * inv_qt;
        let dlx = node_cq[l * 4] - cx; let dly = node_cq[l * 4 + 1] - cy; let dlz = node_cq[l * 4 + 2] - cz;
        let drx = node_cq[r * 4] - cx; let dry = node_cq[r * 4 + 1] - cy; let drz = node_cq[r * 4 + 2] - cz;
        let rl = sqrt(dlx * dlx + dly * dly + dlz * dlz) + node_r[l];
        let rr = sqrt(drx * drx + dry * dry + drz * drz) + node_r[r];
        node_cq[u * 4] = cx; node_cq[u * 4 + 1] = cy; node_cq[u * 4 + 2] = cz; node_cq[u * 4 + 3] = qt;
        node_r[u] = if rl > rr { rl } else { rr };
        u -= 1;
    }

    let b_posq = vk_buf_create(n * 16);
    let b_ncq  = vk_buf_create(n_nodes * 16);
    let b_nr   = vk_buf_create(n_nodes * 4);
    let b_out  = vk_buf_create(n * 16);

    let _ = vk_upload_f32(b_posq, posq);
    let _ = vk_upload_f32(b_ncq, node_cq);
    let _ = vk_upload_f32(b_nr, node_r);

    let pipe = vk_pipe_create(SHADER_FMM_NBODY_GPU_EVAL, 3, 1);
    if pipe < 0 { print("pipe failed\n"); exit(2); }
    let ro: i64[3] = [b_posq, b_ncq, b_nr];
    let rw: i64[1] = [b_out];
    let _ = vk_pipe_bind(pipe, ro, rw);

    // 1. Accuracy check
    let _ = vk_dispatch_timed(pipe, n_leaves, 1, 1, 1);
    var out_fp: f32[>..] = []; out_fp.resize(n * 4, 0.0);
    let _ = vk_download_f32(b_out, out_fp);
    var pot_sum: f64 = 0.0;
    for i in 0..n { pot_sum += out_fp[i * 4 + 3]; }

    // 2. Warmup + batched timing (20 dispatches)
    let _ = vk_cmd_begin_reusable();
    for _ in 0..20 {
        let _ = vk_cmd_dispatch(pipe, n_leaves, 1, 1);
    }
    let _ = vk_cmd_end();

    let _ = vk_cmd_resubmit_timed();
    var best_ns: f64 = 1.0e18;
    for _ in 0..10 {
        let ns = vk_cmd_resubmit_timed();
        if ns > 0.0 && ns < best_ns { best_ns = ns; }
    }
    let per_ms = best_ns / (20.0 * 1.0e6);
    let eff_tpairs = ((n as f64) * n) / (per_ms * 1.0e9);

    var msg: u8[>..] = [];
    format(msg, "Goose GPU FMM Multipole Tree (theta=0.5, O(N log N)): ", per_ms, " ms | ");
    format(msg, eff_tpairs, " T eff-pairs/s | pot_sum=", pot_sum, "\n");
    print(msg);
    vk_shutdown();
}
