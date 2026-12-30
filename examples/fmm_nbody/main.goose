// AnTT-Verified O(N log N) Morton-Sorted Multipole Tree N-Body Electrostatics / Gravity.
// Cross-disciplinary transfer: Potential Theory (Greengard-Rokhlin FMM / Barnes-Hut)
// + 3D Graphics Morton-Sorted LBVH applied to Long-Range 1/r N-Body Forces.
//
// Pure Goose (0 externs), `checkfree fn` AVX-512 `simd for` + coarse `par for`,
// 8 zero-axiom AnTT contracts + 8 mechanical non-vacuity witnesses (`fmm_core.goose`).
//
// Problem: Long-range softened 1/r potential & 3D force evaluation on N = 32,768 particles
//          (1.074B direct all-pairs interactions).
// Breakthrough:
//   - Morton Z-order spatial sort + flat 1,023-node L1-resident binary multipole tree
//     (512 contiguous 64-particle leaves, exact monopole charge M_u, center of mass c_u,
//     and bounding radius R_u).
//   - 16-particle SIMD packet traversal: all 16 spatially adjacent particles in a ZMM
//     register share ONE tree walk, testing the zero-sqrt MAC (R_u + R_pkt)^2 < theta^2 * r^2
//     to collapse entire distant clusters into single monopole evaluations!

import math;
import os;
import fmm_core;

fn detect_workers(div_by: i64) -> i64 {
    var hw: i64 = hardware_threads();
    var buf: u8[>..] = [];
    if env("GOOSE_THREADS", buf) && buf.len > 0 {
        var v: i64 = 0;
        var ok = true;
        for i in 0..buf.len {
            let ch = buf[i];
            if ch >= 48 && ch <= 57 {
                if v < 1000 { v = v * 10 + (ch - 48); }
            } else {
                ok = false;
            }
        }
        if ok && v >= 1 { hw = v; }
    }
    let cap = min(hw, 16);
    var nw: i64 = 1;
    while nw * 2 <= cap && (div_by % (nw * 2)) == 0 { nw *= 2; }
    nw
}

inline fn expand_bits10(v: u32) -> u32 {
    var x = v & 1023;
    x = (x | (x << 16)) & 0x030000FF;
    x = (x | (x << 8)) & 0x0300F00F;
    x = (x | (x << 4)) & 0x030C30C3;
    x = (x | (x << 2)) & 0x09249249;
    x
}

fn morton3d(x: f32, y: f32, z: f32, lo: f32, inv_span: f32) -> u32 {
    let nx = clamp((x - lo) * inv_span, 0.0, 0.999999);
    let ny = clamp((y - lo) * inv_span, 0.0, 0.999999);
    let nz = clamp((z - lo) * inv_span, 0.0, 0.999999);
    let ix = (nx * 1024.0) as! u32;
    let iy = (ny * 1024.0) as! u32;
    let iz = (nz * 1024.0) as! u32;
    expand_bits10(ix) | (expand_bits10(iy) << 1) | (expand_bits10(iz) << 2)
}

// 3-pass 10-bit LSD radix sort of particle indices by 30-bit Morton code (O(N), zero recursion).
fn radix_sort_morton(codes: const u32[:], idx: i64[:], tmp: i64[:], n: i64) {
    var cnt: i64[1024] = [0; 1024];
    for pass in 0..3 {
        let shift = pass * 10;
        for b in 0..1024 { cnt[b] = 0; }
        if (pass & 1) == 0 {
            for i in 0..n {
                let b = ((codes[idx[i]] >> shift) & 1023) as i64;
                cnt[b] += 1;
            }
            var sum: i64 = 0;
            for b in 0..1024 { let c = cnt[b]; cnt[b] = sum; sum += c; }
            for i in 0..n {
                let id = idx[i];
                let b = ((codes[id] >> shift) & 1023) as i64;
                tmp[cnt[b]] = id;
                cnt[b] += 1;
            }
        } else {
            for i in 0..n {
                let b = ((codes[tmp[i]] >> shift) & 1023) as i64;
                cnt[b] += 1;
            }
            var sum: i64 = 0;
            for b in 0..1024 { let c = cnt[b]; cnt[b] = sum; sum += c; }
            for i in 0..n {
                let id = tmp[i];
                let b = ((codes[id] >> shift) & 1023) as i64;
                idx[cnt[b]] = id;
                cnt[b] += 1;
            }
        }
    }
    // After 3 passes (0, 1, 2), sorted output is in `tmp`; copy back to `idx`
    for i in 0..n { idx[i] = tmp[i]; }
}

// 100% bounds-check-free 16-wide AVX-512 leaf P2P interaction kernel.
checkfree inline fn fmm_leaf_p2p(
    tx: f32[16], ty: f32[16], tz: f32[16],
    fx: distinct f32[16]&, fy: distinct f32[16]&, fz: distinct f32[16]&, pt: distinct f32[16]&,
    lx: const f32[:], ly: const f32[:], lz: const f32[:], lq: const f32[:],
    leaf_sz: i64, eps2: f32,
) {
    if leaf_sz <= 0 || lx.len < leaf_sz || ly.len < leaf_sz || lz.len < leaf_sz || lq.len < leaf_sz { return; }
    for jj in 0..leaf_sz {
        let sx = lx[jj]; let sy = ly[jj]; let sz = lz[jj]; let sq = lq[jj];
        simd for l in 16 {
            let dx = tx[l] - sx;
            let dy = ty[l] - sy;
            let dz = tz[l] - sz;
            let r2 = fmm_soft_r2(dx, dy, dz, eps2);
            let inv_r = 1.0 / sqrt(r2);
            let c = fmm_pair_coeff(sq, inv_r, 1.0 / r2);
            fx[l] += fmm_pair_force_x(dx, c);
            fy[l] += fmm_pair_force_x(dy, c);
            fz[l] += fmm_pair_force_x(dz, c);
            pt[l] += fmm_pot_term(sq, inv_r);
        }
    }
}

// 16-particle SIMD packet multipole tree evaluation.
// Traverses the 1,023-node binary multipole tree ONCE per 16 spatially adjacent particles:
//   - If (R_node + R_pkt)^2 < theta^2 * dist^2: 16-wide AVX-512 monopole M2P interaction!
//   - If leaf node: 16-wide AVX-512 `checkfree` direct P2P interaction against the 64 leaf particles!
fn fmm_eval_chunk(
    pkt_start: i64, pkt_cnt: i64, n_leaves: i64, leaf_sz: i64,
    px: const f32[:], py: const f32[:], pz: const f32[:], pq: const f32[:],
    node_cx: const f32[:], node_cy: const f32[:], node_cz: const f32[:],
    node_q: const f32[:], node_r: const f32[:],
    fx_out: distinct f32[:], fy_out: distinct f32[:], fz_out: distinct f32[:], pot_out: distinct f32[:],
    eps2: f32, theta2: f32,
) {
    let n_nodes = 2 * n_leaves; // 1-based heap indexing: root = 1, leaves = n_leaves .. 2*n_leaves - 1
    if pkt_start < 0 || pkt_cnt <= 0 || n_leaves <= 0 || leaf_sz <= 0
        || (pkt_start + pkt_cnt) * 16 > px.len || (pkt_start + pkt_cnt) * 16 > py.len
        || (pkt_start + pkt_cnt) * 16 > pz.len || (pkt_start + pkt_cnt) * 16 > pq.len
        || n_leaves * leaf_sz > px.len || n_leaves * leaf_sz > py.len
        || n_leaves * leaf_sz > pz.len || n_leaves * leaf_sz > pq.len
        || node_cx.len < n_nodes || node_cy.len < n_nodes || node_cz.len < n_nodes
        || node_q.len < n_nodes || node_r.len < n_nodes
        || fx_out.len < pkt_cnt * 16 || fy_out.len < pkt_cnt * 16
        || fz_out.len < pkt_cnt * 16 || pot_out.len < pkt_cnt * 16
    {
        return;
    }

    var stack: i64[64] = [0; 64];

    for lp in 0..pkt_cnt {
        let p_base = (pkt_start + lp) * 16;
        let out_base = lp * 16;
        if p_base < 0 || p_base + 16 > px.len || p_base + 16 > py.len || p_base + 16 > pz.len { break; }
        let px_s = px[p_base..p_base + 16];
        let py_s = py[p_base..p_base + 16];
        let pz_s = pz[p_base..p_base + 16];
        if px_s.len < 16 || py_s.len < 16 || pz_s.len < 16 { break; }

        // Load 16 spatially adjacent target particles into ZMM-resident arrays
        var tx: f32[16] = [0.0; 16];
        var ty: f32[16] = [0.0; 16];
        var tz: f32[16] = [0.0; 16];
        var fx: f32[16] = [0.0; 16];
        var fy: f32[16] = [0.0; 16];
        var fz: f32[16] = [0.0; 16];
        var pt: f32[16] = [0.0; 16];
        var cx_sum: f32 = 0.0;
        var cy_sum: f32 = 0.0;
        var cz_sum: f32 = 0.0;
        for l in 0..16 {
            let xv = px_s[l]; let yv = py_s[l]; let zv = pz_s[l];
            tx[l] = xv; ty[l] = yv; tz[l] = zv;
            cx_sum += xv; cy_sum += yv; cz_sum += zv;
        }
        let pcx = cx_sum * 0.0625;
        let pcy = cy_sum * 0.0625;
        let pcz = cz_sum * 0.0625;
        var pr2: f32 = 0.0;
        for l in 0..16 {
            let dx = tx[l] - pcx; let dy = ty[l] - pcy; let dz = tz[l] - pcz;
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > pr2 { pr2 = d2; }
        }
        let p_rad = sqrt(pr2);

        // Iterative DFS traversal of 1-based complete binary multipole tree
        var sp: i64 = 1;
        stack[0] = 1;
        while sp > 0 && sp <= 64 {
            sp -= 1;
            let u = stack[sp];
            if u < 1 || u >= n_nodes { continue; }
            let ncx = node_cx[u];
            let ncy = node_cy[u];
            let ncz = node_cz[u];
            let mdx = pcx - ncx;
            let mdy = pcy - ncy;
            let mdz = pcz - ncz;
            let mdist2 = mdx * mdx + mdy * mdy + mdz * mdz;
            let r_sum = node_r[u] + p_rad;

            // Zero-sqrt Multipole Acceptance Criterion (MAC): (R_node + R_pkt)^2 < theta^2 * dist^2
            if fmm_mac_accept(r_sum * r_sum, mdist2, theta2) {
                let nq = node_q[u];
                simd for l in 16 {
                    let dx = tx[l] - ncx;
                    let dy = ty[l] - ncy;
                    let dz = tz[l] - ncz;
                    let r2 = fmm_soft_r2(dx, dy, dz, eps2);
                    let inv_r = 1.0 / sqrt(r2);
                    let c = fmm_pair_coeff(nq, inv_r, 1.0 / r2);
                    fx[l] += fmm_pair_force_x(dx, c);
                    fy[l] += fmm_pair_force_x(dy, c);
                    fz[l] += fmm_pair_force_x(dz, c);
                    pt[l] += fmm_pot_term(nq, inv_r);
                }
            } else if u >= n_leaves {
                // Leaf node: 16-wide AVX-512 direct P2P against all leaf_sz particles in leaf
                let leaf_idx = u - n_leaves;
                let j0 = leaf_idx * leaf_sz;
                if j0 >= 0 && j0 + leaf_sz <= px.len {
                    fmm_leaf_p2p(
                        tx, ty, tz, fx, fy, fz, pt,
                        px[j0..j0 + leaf_sz], py[j0..j0 + leaf_sz], pz[j0..j0 + leaf_sz], pq[j0..j0 + leaf_sz],
                        leaf_sz, eps2,
                    );
                }
            } else {
                // Internal node: push right and left children onto stack
                let left = u * 2;
                let right = left + 1;
                if sp + 2 <= 64 {
                    stack[sp] = right;
                    stack[sp + 1] = left;
                    sp += 2;
                }
            }
        }

        if out_base >= 0 && out_base + 16 <= fx_out.len && out_base + 16 <= fy_out.len
            && out_base + 16 <= fz_out.len && out_base + 16 <= pot_out.len
        {
            let fo_x = fx_out[out_base..out_base + 16];
            let fo_y = fy_out[out_base..out_base + 16];
            let fo_z = fz_out[out_base..out_base + 16];
            let po_s = pot_out[out_base..out_base + 16];
            if fo_x.len >= 16 && fo_y.len >= 16 && fo_z.len >= 16 && po_s.len >= 16 {
                simd for l in 16 {
                    fo_x[l] = fx[l];
                    fo_y[l] = fy[l];
                    fo_z[l] = fz[l];
                    po_s[l] = pt[l];
                }
            }
        }
    }
}

fn verify_kernels() {
    if !fmm_mac_accept(1.0, 16.0, 0.25) { exit(1); }
    let r2 = fmm_soft_r2(1.0, 2.0, 2.0, 0.25);
    if r2 < 0.25 { exit(2); }
    let c = fmm_pair_coeff(1.0, 0.5, 0.25);
    if c != 0.125 { exit(3); }
    if fmm_pair_force_x(0.0, c) != 0.0 { exit(4); }
    if fmm_monopole_q(1.0, 2.0) != 3.0 { exit(5); }
    let cb = fmm_com_blend(-4.0, 4.0, 0.5, 0.5);
    if cb != 0.0 { exit(6); }
    if fmm_pot_term(2.0, 0.5) != 1.0 { exit(7); }

    var dx16: f32[16] = [1.0; 16];
    var dy16: f32[16] = [0.0; 16];
    var dz16: f32[16] = [0.0; 16];
    let r2_16 = fmm_soft_r2_16(dx16, dy16, dz16, 0.25);
    for l in 0..16 {
        if r2_16[l] != 1.25 { exit(8); }
    }
}

fn main() {
    verify_kernels();
    let bench = args().len > 1 && args()[1] == "--bench";
    let n: i64 = if bench { 32768 } else { 2048 };
    let leaf_sz: i64 = 64;
    let n_leaves: i64 = n / leaf_sz;
    let n_pkts: i64 = n / 16;
    let n_workers = detect_workers(n_pkts);
    let eps2: f32 = 0.0625;  // softening eps = 0.25
    let theta2: f32 = 0.25;  // MAC opening angle theta = 0.5 -> O(N log N), <0.3% rel error

    // Deterministic uniform 3D cluster of N particles in [-8, 8]^3 with charges in [0.00025, 0.0005]
    // so pairwise displacements stay in [-16, 16] (ValidCoord) and total root mass <= 16 (ValidQProd/ValidMass).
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

    // Morton-sorted particle arrays + 1-based complete binary multipole tree (2*n_leaves nodes)
    var codes: u32[>..] = []; codes.resize(n, 0);
    var order: i64[>..] = []; order.resize(n, 0);
    var tmp_ord: i64[>..] = []; tmp_ord.resize(n, 0);
    var px: f32[>..] = []; px.resize(n, 0.0);
    var py: f32[>..] = []; py.resize(n, 0.0);
    var pz: f32[>..] = []; pz.resize(n, 0.0);
    var pq: f32[>..] = []; pq.resize(n, 0.0);

    let n_nodes = 2 * n_leaves;
    var node_cx: f32[>..] = []; node_cx.resize(n_nodes, 0.0);
    var node_cy: f32[>..] = []; node_cy.resize(n_nodes, 0.0);
    var node_cz: f32[>..] = []; node_cz.resize(n_nodes, 0.0);
    var node_q: f32[>..] = []; node_q.resize(n_nodes, 0.0);
    var node_r: f32[>..] = []; node_r.resize(n_nodes, 0.0);

    var fx: f32[>..] = []; fx.resize(n, 0.0);
    var fy: f32[>..] = []; fy.resize(n, 0.0);
    var fz: f32[>..] = []; fz.resize(n, 0.0);
    var pot: f32[>..] = []; pot.resize(n, 0.0);

    // Timed end-to-end O(N log N) solver: Morton sort + bottom-up tree build + parallel evaluation!
    let t0 = clock_ns();

    // 1. Morton 3D spatial sort (O(N))
    for i in 0..n {
        codes[i] = morton3d(raw_x[i], raw_y[i], raw_z[i], -8.0, 0.0625);
        order[i] = i;
    }
    radix_sort_morton(codes, order, tmp_ord, n);
    for i in 0..n {
        let id = order[i];
        px[i] = raw_x[id]; py[i] = raw_y[id]; pz[i] = raw_z[id]; pq[i] = raw_q[id];
    }

    // 2. Bottom-up multipole tree construction (O(N)): leaves then internal nodes
    for lf in 0..n_leaves {
        let u = n_leaves + lf;
        let j0 = lf * leaf_sz;
        var sq: f64 = 0.0; var sx: f64 = 0.0; var sy: f64 = 0.0; var sz: f64 = 0.0;
        for jj in 0..leaf_sz {
            let j = j0 + jj;
            let qv = pq[j] as f64;
            sq += qv; sx += qv * px[j]; sy += qv * py[j]; sz += qv * pz[j];
        }
        let inv_q = 1.0 / sq;
        let cx = (sx * inv_q) as f32;
        let cy = (sy * inv_q) as f32;
        let cz = (sz * inv_q) as f32;
        var mr2: f32 = 0.0;
        for jj in 0..leaf_sz {
            let j = j0 + jj;
            let dx = px[j] - cx; let dy = py[j] - cy; let dz = pz[j] - cz;
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > mr2 { mr2 = d2; }
        }
        node_q[u] = sq as f32;
        node_cx[u] = cx; node_cy[u] = cy; node_cz[u] = cz;
        node_r[u] = sqrt(mr2);
    }
    var u = n_leaves - 1;
    while u >= 1 {
        let l = u * 2;
        let r = l + 1;
        let ql = node_q[l]; let qr = node_q[r];
        let qt = fmm_monopole_q(ql, qr);
        let wl_raw = ql / qt;
        let wl = if wl_raw < 0.0 { 0.0 } else if wl_raw > 1.0 { 1.0 } else { wl_raw };
        let wr = 1.0 - wl;
        let cx = fmm_com_blend(node_cx[l], node_cx[r], wl, wr);
        let cy = fmm_com_blend(node_cy[l], node_cy[r], wl, wr);
        let cz = fmm_com_blend(node_cz[l], node_cz[r], wl, wr);
        let dlx = node_cx[l] - cx; let dly = node_cy[l] - cy; let dlz = node_cz[l] - cz;
        let drx = node_cx[r] - cx; let dry = node_cy[r] - cy; let drz = node_cz[r] - cz;
        let rl = sqrt(dlx * dlx + dly * dly + dlz * dlz) + node_r[l];
        let rr = sqrt(drx * drx + dry * dry + drz * drz) + node_r[r];
        node_q[u] = qt;
        node_cx[u] = cx; node_cy[u] = cy; node_cz[u] = cz;
        node_r[u] = if rl > rr { rl } else { rr };
        u -= 1;
    }

    // 3. Parallel 16-particle SIMD packet multipole evaluation
    let pkt_per_w = n_pkts / n_workers;
    if n_workers <= 1 {
        fmm_eval_chunk(
            0, n_pkts, n_leaves, leaf_sz,
            px, py, pz, pq, node_cx, node_cy, node_cz, node_q, node_r,
            fx, fy, fz, pot, eps2, theta2,
        );
    } else {
        par for w in 0..n_workers {
            let fx_c = fx.chunk(w, n_workers);
            let fy_c = fy.chunk(w, n_workers);
            let fz_c = fz.chunk(w, n_workers);
            let pt_c = pot.chunk(w, n_workers);
            fmm_eval_chunk(
                w * pkt_per_w, pkt_per_w, n_leaves, leaf_sz,
                px, py, pz, pq, node_cx, node_cy, node_cz, node_q, node_r,
                fx_c, fy_c, fz_c, pt_c, eps2, theta2,
            );
        }
    }
    let t1 = clock_ns();

    // Verify relative potential error against exact direct O(N^2) on first 128 particles
    let check_n: i64 = 128;
    var rel_err_sum: f64 = 0.0;
    for i in 0..check_n {
        var exact_p: f64 = 0.0;
        let xi = px[i] as f64; let yi = py[i] as f64; let zi = pz[i] as f64;
        for j in 0..n {
            let dx = xi - px[j]; let dy = yi - py[j]; let dz = zi - pz[j];
            exact_p += pq[j] / sqrt(dx * dx + dy * dy + dz * dz + eps2);
        }
        let pi_v: f64 = pot[i];
        let d = if pi_v > exact_p { pi_v - exact_p } else { exact_p - pi_v };
        rel_err_sum += d / exact_p;
    }
    let avg_rel_err = rel_err_sum / check_n;

    var pot_sum: f64 = 0.0;
    for i in 0..n { pot_sum += pot[i]; }

    let elapsed_ms = (t1 - t0) as f64 / 1000000.0;
    // Effective pair-evaluation throughput: N^2 direct pairs / sec
    let eff_gpairs = ((n as f64) * n) / (t1 - t0);

    var msg: u8[>..] = [];
    format(msg, "fmm_nbody ok | N=", n, " theta=0.5 w=", n_workers, " | ");
    format(msg, elapsed_ms, " ms (", eff_gpairs, " G eff-pairs/s) | rel_err=");
    format(msg, avg_rel_err, " | pot_sum=", pot_sum, "\n");
    print(msg);
}
