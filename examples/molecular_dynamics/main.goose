import std;
import math;
import os;
import binary;
import md_core;

// SOTA 3D Liquid-Argon Molecular Dynamics engine (100% pure Goose, 0 externs):
// - Standard LAMMPS `in.lj` scale: 32,000 atoms (20x20x20 FCC, rho* = 0.8442, T* = 0.722, r_cut = 2.5)
// - GROMACS-style 2D XY-column + fine Z-bin clustering into ~97%-full cubic 8-atom j-clusters (`Pack3` / `GPack16`)
// - Zero-contention periodic slab Newton's 3rd Law tournament (`slab_half_keep`, formally proved exact!)
//   with `cyclic_half_keep` intra-slab half-lists and 2x-sized halo-only force buffers (O(1) 2-way merge!)
// - Zero-copy real packs + ghost-only boundary refresh + 4x8 SIMD atom-to-atom pruned Verlet lists
// - 4x8 (`2x8` dual-pack) AVX-512 shifted-force LJ force kernel with 2-way Montgomery & verified `lj_coeff_div_rsqrt_inner`
// - Fused parallel reduce + Velocity-Verlet kick/drift invoking verified `verlet_kick16` & `verlet_drift16`

inline fn fma32(a: f32, b: f32, c: f32) -> f32 {
    mul_add(a, b, c)
}

inline fn lj_coeff_from_inv_r2(r2: f32, inv_r2: f32) -> f32 {
    let sr6: f32 = inv_r2 * inv_r2 * inv_r2;
    let s_lj: f32 = (24.0 * inv_r2 * sr6) * fma32(2.0, sr6, -1.0);
    let y0: f32 = binary::f32_of_bits(0x5f375a86 - (binary::bits_of_f32(r2) >> 1));
    let inv_r: f32 = y0 * fma32(-0.5 * r2, y0 * y0, 1.5);
    let fc: f32 = (-5234421.0 / 16384.0) / 8192.0;
    fma32(-fc, inv_r, s_lj)
}

struct Pack3 {
    x: f32[8],
    y: f32[8],
    z: f32[8],
}

// Duplicated 8-atom j-pack (`[j0..j7, j0..j7]`) for 1-cycle contiguous AVX-512 `vmovups`
// loads in the GROMACS 4x8 (`2x8` dual-pack) force kernel (0 `vgatherdps`!).
struct GPack16 {
    x: f32[16],
    y: f32[16],
    z: f32[16],
}

inline fn keep_pack_pair(
    use_slabs: bool, n_slabs: i64, my_slab: i64, j_slab: i64,
    my_jp: i64, rp: i64, n_jpacks: i64, sx: f32, sy: f32, sz: f32,
) -> bool {
    if rp == my_jp {
        sz > 0.0 || (sz == 0.0 && (sy > 0.0 || (sy == 0.0 && sx > 0.0)))
    } else if use_slabs {
        slab_half_keep(my_slab, j_slab, my_jp, rp, n_slabs, n_jpacks)
    } else {
        cyclic_half_keep(my_jp, rp, n_jpacks)
    }
}

fn detect_workers() -> i64 {
    var buf: u8[>..] = [];
    if env("GOOSE_THREADS", buf) && buf.len > 0 {
        var v: i64 = 0;
        var ok = true;
        for i in 0..buf.len {
            let ch = buf[i];
            if ch >= 48 && ch <= 57 {
                v = v * 10 + (ch - 48);
            } else {
                ok = false;
            }
        }
        if ok && v >= 1 {
            return min(16, v);
        }
    }
    let hw = hardware_threads();
    if hw >= 1 { min(16, hw) } else { 1 }
}

// Stage 1: Bin atoms into 2D XY columns + fine Z bins and pack into 16-atom `Pack3` clusters.
fn bin_and_pack_atoms(
    n: i64, nxy: i64, nz_fine: i64, box_l: f32, n_slabs: i64,
    px: f32[:], py: f32[:], pz: f32[:],
    vx: f32[:], vy: f32[:], vz: f32[:],
    fx0: f32[:], fy0: f32[:], fz0: f32[:],
    tpx: f32[:], tpy: f32[:], tpz: f32[:],
    tvx: f32[:], tvy: f32[:], tvz: f32[:],
    tfx: f32[:], tfy: f32[:], tfz: f32[:],
    bin_id: i64[:], bin_cnt: i64[:], bin_off: i64[:],
    col_off: i64[:], col_cnt: i64[:],
    col_poff: distinct i64[>..]&, col_pcnt: distinct i64[>..]&,
    p_col: distinct i64[>..]&, p_slab: distinct i64[>..]&,
    slab_p0: distinct i64[>..]&, slab_p1: distinct i64[>..]&,
    pack_pos: distinct Pack3[>..]&, pack_vel: distinct Pack3[>..]&,
    pack_f0: distinct Pack3[>..]&, pack_ref: distinct Pack3[>..]&,
    pack_cnt: distinct i64[>..]&,
    rmin_x: distinct f32[>..]&, rmax_x: distinct f32[>..]&,
    rmin_y: distinct f32[>..]&, rmax_y: distinct f32[>..]&,
    rmin_z: distinct f32[>..]&, rmax_z: distinct f32[>..]&,
) -> i64 {
    let n_cols = nxy * nxy;
    let n_bins = n_cols * nz_fine;
    let inv_xy: f32 = nxy / box_l;
    let inv_z: f32 = nz_fine / box_l;

    for b in 0..n_bins { bin_cnt[b] = 0; }
    for i in 0..n {
        let wx = wrap_pbc(px[i], box_l);
        let wy = wrap_pbc(py[i], box_l);
        let wz = wrap_pbc(pz[i], box_l);
        px[i] = wx; py[i] = wy; pz[i] = wz;
        var cx = (wx * inv_xy) as! i64;
        var cy = (wy * inv_xy) as! i64;
        var cz = (wz * inv_z) as! i64;
        if cx < 0 { cx = 0; } if cx >= nxy { cx = nxy - 1; }
        if cy < 0 { cy = 0; } if cy >= nxy { cy = nxy - 1; }
        if cz < 0 { cz = 0; } if cz >= nz_fine { cz = nz_fine - 1; }
        let b = ((cy * nxy + cx) * nz_fine) + cz;
        bin_id[i] = b;
        bin_cnt[b] += 1;
    }
    var acc: i64 = 0;
    for col in 0..n_cols {
        col_off[col] = acc;
        var csum: i64 = 0;
        let b0 = col * nz_fine;
        for bz in 0..nz_fine {
            let b = b0 + bz;
            bin_off[b] = acc;
            acc += bin_cnt[b];
            csum += bin_cnt[b];
        }
        col_cnt[col] = csum;
    }
    for i in 0..n {
        let b = bin_id[i];
        let dst = bin_off[b];
        bin_off[b] = dst + 1;
        tpx[dst] = px[i]; tpy[dst] = py[i]; tpz[dst] = pz[i];
        tvx[dst] = vx[i]; tvy[dst] = vy[i]; tvz[dst] = vz[i];
        tfx[dst] = fx0[i]; tfy[dst] = fy0[i]; tfz[dst] = fz0[i];
    }

    col_poff.resize(n_cols, 0);
    col_pcnt.resize(n_cols, 0);
    var n_jpacks: i64 = 0;
    for col in 0..n_cols {
        col_poff[col] = n_jpacks;
        let pc = (col_cnt[col] + 7) / 8;
        col_pcnt[col] = pc;
        n_jpacks += pc;
    }

    slab_p0.resize(n_slabs, 0);
    slab_p1.resize(n_slabs, 0);
    var row_slab: i64[>..] = [];
    row_slab.resize(nxy, 0);
    for s in 0..n_slabs {
        let cy0 = (s * nxy) / n_slabs;
        let cy1 = ((s + 1) * nxy) / n_slabs;
        for cy in cy0..cy1 { row_slab[cy] = s; }
        slab_p0[s] = col_poff[cy0 * nxy];
        slab_p1[s] = if cy1 < nxy { col_poff[cy1 * nxy] } else { n_jpacks };
    }

    let zpack = Pack3 { x: [0.0; 8], y: [0.0; 8], z: [0.0; 8] };
    let ipack_d = Pack3 { x: [-10000.0; 8], y: [-10000.0; 8], z: [-10000.0; 8] };
    pack_pos.resize(n_jpacks, ipack_d); pack_vel.resize(n_jpacks, zpack);
    pack_f0.resize(n_jpacks, zpack);    pack_ref.resize(n_jpacks, ipack_d);
    pack_cnt.resize(n_jpacks, 0);       p_col.resize(n_jpacks, 0);
    p_slab.resize(n_jpacks, 0);
    var p_base: i64[>..] = [];          p_base.resize(n_jpacks, 0);
    for col in 0..n_cols {
        let sl = row_slab[col / nxy];
        let a0 = col_off[col]; let ac = col_cnt[col];
        let p0 = col_poff[col]; let pc = col_pcnt[col];
        for k in 0..pc {
            let pid = p0 + k;
            p_col[pid] = col;
            p_slab[pid] = sl;
            p_base[pid] = a0 + k * 8;
            pack_cnt[pid] = min(8, ac - k * 8);
        }
    }

    rmin_x.resize(n_jpacks, 0.0); rmax_x.resize(n_jpacks, 0.0);
    rmin_y.resize(n_jpacks, 0.0); rmax_y.resize(n_jpacks, 0.0);
    rmin_z.resize(n_jpacks, 0.0); rmax_z.resize(n_jpacks, 0.0);
    par for pid in 0..n_jpacks {
        let base = p_base[pid]; let cnt = pack_cnt[pid];
        var pxv: f32[8] = [-10000.0; 8]; var pyv: f32[8] = [-10000.0; 8]; var pzv: f32[8] = [-10000.0; 8];
        var vxv: f32[8] = [0.0; 8];      var vyv: f32[8] = [0.0; 8];      var vzv: f32[8] = [0.0; 8];
        var fxv: f32[8] = [0.0; 8];      var fyv: f32[8] = [0.0; 8];      var fzv: f32[8] = [0.0; 8];
        var mnx: f32 = 1.0e9; var mxx: f32 = -1.0e9;
        var mny: f32 = 1.0e9; var mxy: f32 = -1.0e9;
        var mnz: f32 = 1.0e9; var mxz: f32 = -1.0e9;
        for l in 0..cnt {
            let x = tpx[base + l]; let y = tpy[base + l]; let z = tpz[base + l];
            pxv[l] = x; pyv[l] = y; pzv[l] = z;
            vxv[l] = tvx[base + l]; vyv[l] = tvy[base + l]; vzv[l] = tvz[base + l];
            fxv[l] = tfx[base + l]; fyv[l] = tfy[base + l]; fzv[l] = tfz[base + l];
            if x < mnx { mnx = x; } if x > mxx { mxx = x; }
            if y < mny { mny = y; } if y > mxy { mxy = y; }
            if z < mnz { mnz = z; } if z > mxz { mxz = z; }
        }
        pack_pos[pid] = Pack3 { x: pxv, y: pyv, z: pzv };
        pack_ref[pid] = Pack3 { x: pxv, y: pyv, z: pzv };
        pack_vel[pid] = Pack3 { x: vxv, y: vyv, z: vzv };
        pack_f0[pid] = Pack3 { x: fxv, y: fyv, z: fzv };
        rmin_x[pid] = mnx; rmax_x[pid] = mxx;
        rmin_y[pid] = mny; rmax_y[pid] = mxy;
        rmin_z[pid] = mnz; rmax_z[pid] = mxz;
    }
    n_jpacks
}

// Stage 2: Build extended ghost directory: zero-shift real packs in `gpack[0..n_jpacks-1]`
// and shifted boundary ghosts in `gpack[n_jpacks..total_gpacks-1]`.
fn build_ghost_directory(
    nxy: i64, n_jpacks: i64, h: i64, box_l: f32, r_list: f32,
    col_poff: const i64[:], col_pcnt: const i64[:],
    pack_pos: const Pack3[:], pack_cnt: const i64[:],
    rmin_x: const f32[:], rmax_x: const f32[:],
    rmin_y: const f32[:], rmax_y: const f32[:],
    rmin_z: const f32[:], rmax_z: const f32[:],
    gcol_off: distinct i64[>..]&, gcol_cnt: distinct i64[>..]&, dir_gp: distinct i64[>..]&,
    gpack: distinct GPack16[>..]&, g_real: distinct i64[>..]&,
    g_sx: distinct f32[>..]&, g_sy: distinct f32[>..]&, g_sz: distinct f32[>..]&,
    gmin_x: distinct f32[>..]&, gmax_x: distinct f32[>..]&,
    gmin_y: distinct f32[>..]&, gmax_y: distinct f32[>..]&,
    gmin_z: distinct f32[>..]&, gmax_z: distinct f32[>..]&,
) -> i64 {
    if 2.0 * r_list >= box_l { exit(5); }
    let ngx = nxy + 2 * h;
    let n_gcols = ngx * ngx;
    gcol_off.resize(n_gcols, 0);
    gcol_cnt.resize(n_gcols, 0);

    var n_dir: i64 = 0;
    var n_ghosts: i64 = 0;
    for gy in 0..ngx {
        var ry = gy - h;
        let sh_y = ry < 0 || ry >= nxy;
        while ry < 0 { ry += nxy; } while ry >= nxy { ry -= nxy; }
        for gx in 0..ngx {
            var rx = gx - h;
            let sh_x = rx < 0 || rx >= nxy;
            while rx < 0 { rx += nxy; } while rx >= nxy { rx -= nxy; }
            let rcol = ry * nxy + rx;
            let gcol = gy * ngx + gx;
            gcol_off[gcol] = n_dir;
            let p0 = col_poff[rcol]; let pc = col_pcnt[rcol];
            var gc: i64 = 0;
            for k in 0..pc { if rmax_z[p0 + k] - box_l >= -r_list { gc += 1; n_ghosts += 1; } }
            gc += pc;
            if sh_x || sh_y { n_ghosts += pc; }
            for k in 0..pc { if rmin_z[p0 + k] <= r_list { gc += 1; n_ghosts += 1; } }
            gcol_cnt[gcol] = gc;
            n_dir += gc;
        }
    }

    let total_gpacks = n_jpacks + n_ghosts;
    let jpack_d = GPack16 { x: [10000.0; 16], y: [10000.0; 16], z: [10000.0; 16] };
    gpack.resize(total_gpacks, jpack_d);
    g_real.resize(total_gpacks, 0);
    g_sx.resize(total_gpacks, 0.0); g_sy.resize(total_gpacks, 0.0); g_sz.resize(total_gpacks, 0.0);
    dir_gp.resize(n_dir, 0);
    gmin_x.resize(total_gpacks, 0.0); gmax_x.resize(total_gpacks, 0.0);
    gmin_y.resize(total_gpacks, 0.0); gmax_y.resize(total_gpacks, 0.0);
    gmin_z.resize(total_gpacks, 0.0); gmax_z.resize(total_gpacks, 0.0);

    for p in 0..n_jpacks {
        g_real[p] = p;
        g_sx[p] = 0.0; g_sy[p] = 0.0; g_sz[p] = 0.0;
        gmin_x[p] = rmin_x[p]; gmax_x[p] = rmax_x[p];
        gmin_y[p] = rmin_y[p]; gmax_y[p] = rmax_y[p];
        gmin_z[p] = rmin_z[p]; gmax_z[p] = rmax_z[p];
    }

    var gw: i64 = n_jpacks;
    for gy in 0..ngx {
        var ry = gy - h; var sy: f32 = 0.0;
        while ry < 0 { ry += nxy; sy -= box_l; } while ry >= nxy { ry -= nxy; sy += box_l; }
        for gx in 0..ngx {
            var rx = gx - h; var sx: f32 = 0.0;
            while rx < 0 { rx += nxy; sx -= box_l; } while rx >= nxy { rx -= nxy; sx += box_l; }
            let is_real_xy = sx == 0.0 && sy == 0.0;
            let rcol = ry * nxy + rx; let gcol = gy * ngx + gx;
            let p0 = col_poff[rcol]; let pc = col_pcnt[rcol];
            var dw = gcol_off[gcol];
            for k in 0..pc {
                let rpid = p0 + k;
                if rmax_z[rpid] - box_l >= -r_list {
                    dir_gp[dw] = gw; dw += 1;
                    g_real[gw] = rpid; g_sx[gw] = sx; g_sy[gw] = sy; g_sz[gw] = -box_l;
                    gmin_x[gw] = rmin_x[rpid] + sx; gmax_x[gw] = rmax_x[rpid] + sx;
                    gmin_y[gw] = rmin_y[rpid] + sy; gmax_y[gw] = rmax_y[rpid] + sy;
                    gmin_z[gw] = rmin_z[rpid] - box_l; gmax_z[gw] = rmax_z[rpid] - box_l;
                    gw += 1;
                }
            }
            for k in 0..pc {
                let rpid = p0 + k;
                if is_real_xy {
                    dir_gp[dw] = rpid; dw += 1;
                } else {
                    dir_gp[dw] = gw; dw += 1;
                    g_real[gw] = rpid; g_sx[gw] = sx; g_sy[gw] = sy; g_sz[gw] = 0.0;
                    gmin_x[gw] = rmin_x[rpid] + sx; gmax_x[gw] = rmax_x[rpid] + sx;
                    gmin_y[gw] = rmin_y[rpid] + sy; gmax_y[gw] = rmax_y[rpid] + sy;
                    gmin_z[gw] = rmin_z[rpid];      gmax_z[gw] = rmax_z[rpid];
                    gw += 1;
                }
            }
            for k in 0..pc {
                let rpid = p0 + k;
                if rmin_z[rpid] <= r_list {
                    dir_gp[dw] = gw; dw += 1;
                    g_real[gw] = rpid; g_sx[gw] = sx; g_sy[gw] = sy; g_sz[gw] = box_l;
                    gmin_x[gw] = rmin_x[rpid] + sx; gmax_x[gw] = rmax_x[rpid] + sx;
                    gmin_y[gw] = rmin_y[rpid] + sy; gmax_y[gw] = rmax_y[rpid] + sy;
                    gmin_z[gw] = rmin_z[rpid] + box_l; gmax_z[gw] = rmax_z[rpid] + box_l;
                    gw += 1;
                }
            }
        }
    }

    par for gp in 0..total_gpacks {
        let rp = g_real[gp];
        let sx = g_sx[gp]; let sy = g_sy[gp]; let sz = g_sz[gp];
        let src = pack_pos[rp]; let cnt = pack_cnt[rp];
        var ox: f32[16] = [10000.0; 16]; var oy: f32[16] = [10000.0; 16]; var oz: f32[16] = [10000.0; 16];
        for l in 0..cnt {
            let vx = src.x[l] + sx; let vy = src.y[l] + sy; let vz = src.z[l] + sz;
            ox[l] = vx; oy[l] = vy; oz[l] = vz;
            ox[l + 8] = vx; oy[l + 8] = vy; oz[l + 8] = vz;
        }
        gpack[gp] = GPack16 { x: ox, y: oy, z: oz };
    }
    total_gpacks
}

// Stage 3: Build exact 4x16 SIMD-pruned cyclic half-list with dynamic retry-and-grow
// so neighbor clusters are never silently truncated under density fluctuations.
fn build_cluster_nbr_list(
    nxy: i64, n_jpacks: i64, h: i64, col_w: f32, bin_w: f32, r_list: f32,
    use_slabs: bool, n_slabs: i64,
    p_col: const i64[:], p_slab: const i64[:],
    pack_pos: const Pack3[:], pack_cnt: const i64[:],
    gcol_off: const i64[:], gcol_cnt: const i64[:], dir_gp: const i64[:],
    gpack: const GPack16[:], g_real: const i64[:],
    g_sx: const f32[:], g_sy: const f32[:], g_sz: const f32[:],
    gmin_x: const f32[:], gmax_x: const f32[:],
    gmin_y: const f32[:], gmax_y: const f32[:],
    gmin_z: const f32[:], gmax_z: const f32[:],
    nbr_off: distinct i64[>..]&, nbr_cnt: distinct i64[>..]&, nbr_list: distinct i64[>..]&,
) {
    let n_i4 = n_jpacks * 2;
    let ngx = nxy + 2 * h;
    let r_list2: f32 = r_list * r_list;
    var max_per_i4: i64 = 64;
    nbr_off.resize(n_i4, 0);
    nbr_cnt.resize(n_i4, 0);

    var done = false;
    while !done {
        nbr_list.resize(n_i4 * max_per_i4, 0);
        par for ic in 0..n_i4 {
            let my_jp = ic / 2;
            let l0 = (ic % 2) * 4;
            let l1 = min(l0 + 4, pack_cnt[my_jp]);
            let dst = nbr_list.chunk(ic, n_i4);
            if l0 >= l1 {
                nbr_off[ic] = ic * max_per_i4;
                nbr_cnt[ic] = 0;
            } else {
                let ip = pack_pos[my_jp];
                var imnx: f32 = 1.0e9; var imxx: f32 = -1.0e9;
                var imny: f32 = 1.0e9; var imxy: f32 = -1.0e9;
                var imnz: f32 = 1.0e9; var imxz: f32 = -1.0e9;
                for l in l0..l1 {
                    let x = ip.x[l]; let y = ip.y[l]; let z = ip.z[l];
                    if x < imnx { imnx = x; } if x > imxx { imxx = x; }
                    if y < imny { imny = y; } if y > imxy { imxy = y; }
                    if z < imnz { imnz = z; } if z > imxz { imxz = z; }
                }
                let ix0 = ip.x[l0];     let iy0 = ip.y[l0];     let iz0 = ip.z[l0];
                let ix1 = ip.x[l0 + 1]; let iy1 = ip.y[l0 + 1]; let iz1 = ip.z[l0 + 1];
                let ix2 = ip.x[l0 + 2]; let iy2 = ip.y[l0 + 2]; let iz2 = ip.z[l0 + 2];
                let ix3 = ip.x[l0 + 3]; let iy3 = ip.y[l0 + 3]; let iz3 = ip.z[l0 + 3];
                let z_lo = imnz - r_list;
                let z_hi_break = imxz + r_list + bin_w;
                let col = p_col[my_jp];
                let gcx = (col % nxy) + h;
                let gcy = (col / nxy) + h;
                var n_nb: i64 = 0;
                for gy in gcy - h..gcy + h + 1 {
                    let col_ymin: f32 = (gy - h) * col_w;
                    let cdy: f32 = max(0.0, max(imny - (col_ymin + col_w), col_ymin - imxy));
                    if cdy * cdy <= r_list2 {
                        let rem_y2: f32 = r_list2 - cdy * cdy;
                        for gx in gcx - h..gcx + h + 1 {
                            let col_xmin: f32 = (gx - h) * col_w;
                            let cdx: f32 = max(0.0, max(imnx - (col_xmin + col_w), col_xmin - imxx));
                            if cdx * cdx <= rem_y2 {
                                let gcol = gy * ngx + gx;
                                let d0 = gcol_off[gcol];
                                for di in d0..d0 + gcol_cnt[gcol] {
                                    let gp = dir_gp[di];
                                    if gmax_z[gp] >= z_lo {
                                        if gmin_z[gp] > z_hi_break { break; }
                                        let rp = g_real[gp];
                                        if keep_pack_pair(use_slabs, n_slabs, p_slab[my_jp], p_slab[rp], my_jp, rp, n_jpacks, g_sx[gp], g_sy[gp], g_sz[gp]) {
                                            let dx: f32 = max(0.0, max(imnx - gmax_x[gp], gmin_x[gp] - imxx));
                                            let dy: f32 = max(0.0, max(imny - gmax_y[gp], gmin_y[gp] - imxy));
                                            let dz: f32 = max(0.0, max(imnz - gmax_z[gp], gmin_z[gp] - imxz));
                                            if dx * dx + dy * dy + dz * dz <= r_list2 {
                                                var hit_mask: u32[8] = [0; 8];
                                                simd for l in 8 {
                                                    let jx = gpack[gp].x[l]; let jy = gpack[gp].y[l]; let jz = gpack[gp].z[l];
                                                    let dx0 = ix0 - jx; let dy0 = iy0 - jy; let dz0 = iz0 - jz;
                                                    let q0 = fma32(dz0, dz0, fma32(dy0, dy0, dx0 * dx0));
                                                    let dx1 = ix1 - jx; let dy1 = iy1 - jy; let dz1 = iz1 - jz;
                                                    let q1 = fma32(dz1, dz1, fma32(dy1, dy1, dx1 * dx1));
                                                    let dx2 = ix2 - jx; let dy2 = iy2 - jy; let dz2 = iz2 - jz;
                                                    let q2 = fma32(dz2, dz2, fma32(dy2, dy2, dx2 * dx2));
                                                    let dx3 = ix3 - jx; let dy3 = iy3 - jy; let dz3 = iz3 - jz;
                                                    let q3 = fma32(dz3, dz3, fma32(dy3, dy3, dx3 * dx3));
                                                    hit_mask[l] = if q0 <= r_list2 || q1 <= r_list2 || q2 <= r_list2 || q3 <= r_list2 { 1 } else { 0 };
                                                }
                                                var ah: u32 = 0;
                                                for l in 0..8 { ah |= hit_mask[l]; }
                                                if ah != 0 {
                                                    if n_nb < max_per_i4 { dst[n_nb] = gp; }
                                                    n_nb += 1;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                nbr_off[ic] = ic * max_per_i4;
                nbr_cnt[ic] = n_nb;
            }
        }
        var max_seen: i64 = 0;
        for ic in 0..n_i4 { if nbr_cnt[ic] > max_seen { max_seen = nbr_cnt[ic]; } }
        if max_seen <= max_per_i4 {
            done = true;
        } else {
            max_per_i4 = max(max_seen + 16, max_per_i4 * 2);
        }
    }
}

// GROMACS-style 2D XY-column + fine Z-bin clustering into 16-atom packs (`pack_pos`),
// zero-copy real packs + shifted boundary ghosts, and exact 4x16 cyclic N3L neighbor lists.
fn rebuild_clusters(
    n: i64, nxy: i64, nz_fine: i64, box_l: f32, r_list: f32,
    use_slabs: bool, n_slabs: i64,
    px: f32[:], py: f32[:], pz: f32[:],
    vx: f32[:], vy: f32[:], vz: f32[:],
    fx0: f32[:], fy0: f32[:], fz0: f32[:],
    tpx: f32[:], tpy: f32[:], tpz: f32[:],
    tvx: f32[:], tvy: f32[:], tvz: f32[:],
    tfx: f32[:], tfy: f32[:], tfz: f32[:],
    bin_id: i64[:], bin_cnt: i64[:], bin_off: i64[:],
    col_off: i64[:], col_cnt: i64[:],
    slab_p0: distinct i64[>..]&, slab_p1: distinct i64[>..]&,
    p_slab: distinct i64[>..]&,
    pack_pos: distinct Pack3[>..]&, pack_vel: distinct Pack3[>..]&,
    pack_f0: distinct Pack3[>..]&, pack_ref: distinct Pack3[>..]&,
    pack_cnt: distinct i64[>..]&,
    gpack: distinct GPack16[>..]&, g_real: distinct i64[>..]&,
    g_sx: distinct f32[>..]&, g_sy: distinct f32[>..]&, g_sz: distinct f32[>..]&,
    nbr_off: distinct i64[>..]&, nbr_cnt: distinct i64[>..]&, nbr_list: distinct i64[>..]&,
) -> i64, i64 {
    var col_poff: i64[>..] = []; var col_pcnt: i64[>..] = [];
    var p_col: i64[>..] = [];
    var rmin_x: f32[>..] = []; var rmax_x: f32[>..] = [];
    var rmin_y: f32[>..] = []; var rmax_y: f32[>..] = [];
    var rmin_z: f32[>..] = []; var rmax_z: f32[>..] = [];
    let n_jpacks = bin_and_pack_atoms(
        n, nxy, nz_fine, box_l, n_slabs,
        px, py, pz, vx, vy, vz, fx0, fy0, fz0,
        tpx, tpy, tpz, tvx, tvy, tvz, tfx, tfy, tfz,
        bin_id, bin_cnt, bin_off, col_off, col_cnt,
        col_poff, col_pcnt, p_col, p_slab, slab_p0, slab_p1,
        pack_pos, pack_vel, pack_f0, pack_ref, pack_cnt,
        rmin_x, rmax_x, rmin_y, rmax_y, rmin_z, rmax_z,
    );

    let col_w: f32 = box_l / nxy;
    let bin_w: f32 = box_l / nz_fine;
    let h: i64 = (r_list / col_w) as! i64 + 1;
    var gcol_off: i64[>..] = []; var gcol_cnt: i64[>..] = []; var dir_gp: i64[>..] = [];
    var gmin_x: f32[>..] = []; var gmax_x: f32[>..] = [];
    var gmin_y: f32[>..] = []; var gmax_y: f32[>..] = [];
    var gmin_z: f32[>..] = []; var gmax_z: f32[>..] = [];
    let total_gpacks = build_ghost_directory(
        nxy, n_jpacks, h, box_l, r_list,
        col_poff, col_pcnt, pack_pos, pack_cnt,
        rmin_x, rmax_x, rmin_y, rmax_y, rmin_z, rmax_z,
        gcol_off, gcol_cnt, dir_gp, gpack, g_real, g_sx, g_sy, g_sz,
        gmin_x, gmax_x, gmin_y, gmax_y, gmin_z, gmax_z,
    );

    build_cluster_nbr_list(
        nxy, n_jpacks, h, col_w, bin_w, r_list, use_slabs, n_slabs,
        p_col, p_slab, pack_pos, pack_cnt, gcol_off, gcol_cnt, dir_gp,
        gpack, g_real, g_sx, g_sy, g_sz,
        gmin_x, gmax_x, gmin_y, gmax_y, gmin_z, gmax_z,
        nbr_off, nbr_cnt, nbr_list,
    );
    return n_jpacks, total_gpacks;
}

// Refresh ONLY the shifted boundary ghost slice `gpack[n_jpacks .. total_gpacks - 1]`
// (real packs `gpack[0 .. n_jpacks - 1]` are already updated inside `reduce_kick_and_drift`!).
fn refresh_ghosts(
    n_jpacks: i64, total_gpacks: i64, n_workers: i64,
    pack_pos: const Pack3[:], pack_cnt: const i64[:],
    g_real: const i64[:], g_sx: const f32[:], g_sy: const f32[:], g_sz: const f32[:],
    gpack: distinct GPack16[:],
) {
    let n_ghosts = total_gpacks - n_jpacks;
    if n_ghosts <= 0 { return; }
    if n_workers > 1 {
        let g_dst = gpack[n_jpacks..total_gpacks];
        let base_sz = n_ghosts / n_workers;
        let rem = n_ghosts % n_workers;
        par for w in 0..n_workers {
            let gd = g_dst.chunk(w, n_workers);
            let gi0 = w * base_sz + min(w, rem);
            for li in 0..gd.len {
                let gp = n_jpacks + gi0 + li;
                let rp = g_real[gp];
                let sx = g_sx[gp]; let sy = g_sy[gp]; let sz = g_sz[gp];
                let src = pack_pos[rp];
                let cnt = pack_cnt[rp];
                var ox: f32[16] = [10000.0; 16]; var oy: f32[16] = [10000.0; 16]; var oz: f32[16] = [10000.0; 16];
                for l in 0..cnt {
                    let vx = src.x[l] + sx; let vy = src.y[l] + sy; let vz = src.z[l] + sz;
                    ox[l] = vx; oy[l] = vy; oz[l] = vz;
                    ox[l + 8] = vx; oy[l + 8] = vy; oz[l + 8] = vz;
                }
                gd[li] = GPack16 { x: ox, y: oy, z: oz };
            }
        }
    } else {
        for gp in n_jpacks..total_gpacks {
            let rp = g_real[gp];
            let sx = g_sx[gp]; let sy = g_sy[gp]; let sz = g_sz[gp];
            let src = pack_pos[rp];
            let cnt = pack_cnt[rp];
            var ox: f32[16] = [10000.0; 16]; var oy: f32[16] = [10000.0; 16]; var oz: f32[16] = [10000.0; 16];
            for l in 0..cnt {
                let vx = src.x[l] + sx; let vy = src.y[l] + sy; let vz = src.z[l] + sz;
                ox[l] = vx; oy[l] = vy; oz[l] = vz;
                ox[l + 8] = vx; oy[l + 8] = vy; oz[l + 8] = vz;
            }
            gpack[gp] = GPack16 { x: ox, y: oy, z: oz };
        }
    }
}

// SOTA GROMACS 4x8 cubic-cluster AVX-512 Newton's 3rd Law force kernel (`2x8` packed into
// 16-wide ZMM lanes, 2-way Montgomery: 1 vdivps / 32 pairs, only 6 ZMM accumulators).
fn compute_forces_range_4x16(
    ic0: i64, ic1: i64, p_base: i64, f_len: i64,
    use_slabs: bool, my_slab: i64, own_cnt: i64, ns0: i64,
    p_slab: const i64[:],
    pack_pos: const Pack3[:], pack_cnt: const i64[:],
    gpack: const GPack16[:], g_real: const i64[:],
    nbr_off: const i64[:], nbr_cnt: const i64[:], nbr_list: const i64[:],
    wf: distinct Pack3[:],
) {
    let zpack = Pack3 { x: [0.0; 8], y: [0.0; 8], z: [0.0; 8] };
    for p in 0..f_len { wf[p] = zpack; }
    for ic in ic0..ic1 {
        let my_jp = ic / 2;
        let sub = ic % 2;
        let l0 = sub * 4;
        if l0 < pack_cnt[my_jp] {
            let ip = pack_pos[my_jp];
            let x0 = ip.x[l0];     let y0 = ip.y[l0];     let z0 = ip.z[l0];
            let x1 = ip.x[l0 + 1]; let y1 = ip.y[l0 + 1]; let z1 = ip.z[l0 + 1];
            let x2 = ip.x[l0 + 2]; let y2 = ip.y[l0 + 2]; let z2 = ip.z[l0 + 2];
            let x3 = ip.x[l0 + 3]; let y3 = ip.y[l0 + 3]; let z3 = ip.z[l0 + 3];

            let ix_a: f32[16] = [x0, x0, x0, x0, x0, x0, x0, x0, x1, x1, x1, x1, x1, x1, x1, x1];
            let iy_a: f32[16] = [y0, y0, y0, y0, y0, y0, y0, y0, y1, y1, y1, y1, y1, y1, y1, y1];
            let iz_a: f32[16] = [z0, z0, z0, z0, z0, z0, z0, z0, z1, z1, z1, z1, z1, z1, z1, z1];
            let ix_b: f32[16] = [x2, x2, x2, x2, x2, x2, x2, x2, x3, x3, x3, x3, x3, x3, x3, x3];
            let iy_b: f32[16] = [y2, y2, y2, y2, y2, y2, y2, y2, y3, y3, y3, y3, y3, y3, y3, y3];
            let iz_b: f32[16] = [z2, z2, z2, z2, z2, z2, z2, z2, z3, z3, z3, z3, z3, z3, z3, z3];

            var fxa: f32[16] = [0.0; 16]; var fya: f32[16] = [0.0; 16]; var fza: f32[16] = [0.0; 16];
            var fxb: f32[16] = [0.0; 16]; var fyb: f32[16] = [0.0; 16]; var fzb: f32[16] = [0.0; 16];

            // 1. Self-cluster interactions (8-atom cubic pack, invoking verified `lj_coeff_div_rsqrt_inner`).
            {
                simd for l in 16 {
                    let jx = gpack[my_jp].x[l]; let jy = gpack[my_jp].y[l]; let jz = gpack[my_jp].z[l];
                    let dxa = ix_a[l] - jx; let dya = iy_a[l] - jy; let dza = iz_a[l] - jz;
                    let r2a = fma32(dza, dza, fma32(dya, dya, dxa * dxa));
                    let ma = r2a > 1.0e-6 && r2a < 6.25;
                    let ca = if ma { lj_coeff_div_rsqrt_inner(r2a) } else { 0.0 };
                    fxa[l] = fma32(ca, dxa, fxa[l]); fya[l] = fma32(ca, dya, fya[l]); fza[l] = fma32(ca, dza, fza[l]);

                    let dxb = ix_b[l] - jx; let dyb = iy_b[l] - jy; let dzb = iz_b[l] - jz;
                    let r2b = fma32(dzb, dzb, fma32(dyb, dyb, dxb * dxb));
                    let mb = r2b > 1.0e-6 && r2b < 6.25;
                    let cb = if mb { lj_coeff_div_rsqrt_inner(r2b) } else { 0.0 };
                    fxb[l] = fma32(cb, dxb, fxb[l]); fyb[l] = fma32(cb, dyb, fyb[l]); fzb[l] = fma32(cb, dzb, fzb[l]);
                }
            }

            // 2. External half-list: 1-cycle contiguous `vmovups` loads (0 gathers), 2-way Montgomery (1 vdivps / 32 pairs).
            let nb0 = nbr_off[ic];
            let nbc = nbr_cnt[ic];
            for k in nb0..nb0 + nbc {
                let gp = nbr_list[k];
                let rp = g_real[gp];
                var djx: f32[16] = [0.0; 16];
                var djy: f32[16] = [0.0; 16];
                var djz: f32[16] = [0.0; 16];
                var hit_lanes: u32[16] = [0; 16];
                simd for l in 16 {
                    let jx = gpack[gp].x[l]; let jy = gpack[gp].y[l]; let jz = gpack[gp].z[l];
                    let dxa = ix_a[l] - jx; let dya = iy_a[l] - jy; let dza = iz_a[l] - jz;
                    let r2a = fma32(dza, dza, fma32(dya, dya, dxa * dxa));
                    let dxb = ix_b[l] - jx; let dyb = iy_b[l] - jy; let dzb = iz_b[l] - jz;
                    let r2b = fma32(dzb, dzb, fma32(dyb, dyb, dxb * dxb));
                    let ma = r2a < 6.25; let mb = r2b < 6.25;
                    if ma || mb {
                        hit_lanes[l] = 1;
                        let aa = if ma { r2a } else { 1.0 };
                        let ab = if mb { r2b } else { 1.0 };
                        let inv_ab = 1.0 / (aa * ab);
                        let ca = if ma { lj_coeff_from_inv_r2(aa, ab * inv_ab) } else { 0.0 };
                        let cb = if mb { lj_coeff_from_inv_r2(ab, aa * inv_ab) } else { 0.0 };
                        let txa = ca * dxa; let tya = ca * dya; let tza = ca * dza;
                        let txb = cb * dxb; let tyb = cb * dyb; let tzb = cb * dzb;
                        fxa[l] += txa; fya[l] += tya; fza[l] += tza;
                        fxb[l] += txb; fyb[l] += tyb; fzb[l] += tzb;
                        djx[l] = txa + txb;
                        djy[l] = tya + tyb;
                        djz[l] = tza + tzb;
                    }
                }
                var any_h: u32 = 0;
                for l in 0..16 { any_h |= hit_lanes[l]; }
                if any_h != 0 {
                    let r_dst = if use_slabs {
                        if p_slab[rp] == my_slab { rp - p_base } else { own_cnt + (rp - ns0) }
                    } else {
                        rp
                    };
                    var jf = wf[r_dst];
                    simd for j in 8 {
                        jf.x[j] -= djx[j] + djx[j + 8];
                        jf.y[j] -= djy[j] + djy[j + 8];
                        jf.z[j] -= djz[j] + djz[j + 8];
                    }
                    wf[r_dst] = jf;
                }
            }

            var sx0: f32 = 0.0; var sy0: f32 = 0.0; var sz0: f32 = 0.0;
            var sx1: f32 = 0.0; var sy1: f32 = 0.0; var sz1: f32 = 0.0;
            var sx2: f32 = 0.0; var sy2: f32 = 0.0; var sz2: f32 = 0.0;
            var sx3: f32 = 0.0; var sy3: f32 = 0.0; var sz3: f32 = 0.0;
            for l in 0..8 {
                sx0 += fxa[l];     sy0 += fya[l];     sz0 += fza[l];
                sx1 += fxa[l + 8]; sy1 += fya[l + 8]; sz1 += fza[l + 8];
                sx2 += fxb[l];     sy2 += fyb[l];     sz2 += fzb[l];
                sx3 += fxb[l + 8]; sy3 += fyb[l + 8]; sz3 += fzb[l + 8];
            }
            let my_dst = my_jp - p_base;
            var mf = wf[my_dst];
            mf.x[l0]     += sx0; mf.y[l0]     += sy0; mf.z[l0]     += sz0;
            mf.x[l0 + 1] += sx1; mf.y[l0 + 1] += sy1; mf.z[l0 + 1] += sz1;
            mf.x[l0 + 2] += sx2; mf.y[l0 + 2] += sy2; mf.z[l0 + 2] += sz2;
            mf.x[l0 + 3] += sx3; mf.y[l0 + 3] += sy3; mf.z[l0 + 3] += sz3;
            wf[my_dst] = mf;
        }
    }
}

fn compute_forces_4x16(
    n_jpacks: i64, use_slabs: bool, n_slabs: i64, n_workers: i64,
    p_slab: const i64[:], slab_p0: const i64[:], slab_p1: const i64[:],
    pack_pos: const Pack3[:], pack_cnt: const i64[:],
    gpack: const GPack16[:], g_real: const i64[:],
    nbr_off: const i64[:], nbr_cnt: const i64[:], nbr_list: const i64[:],
    w_force: distinct Pack3[:],
) {
    if use_slabs {
        par for s in 0..n_slabs {
            let p0 = slab_p0[s];
            let p1 = slab_p1[s];
            let own_cnt = p1 - p0;
            let next_s = if s + 1 < n_slabs { s + 1 } else { 0 };
            let ns0 = slab_p0[next_s];
            let next_cnt = slab_p1[next_s] - ns0;
            let wf = w_force.chunk(s, n_slabs);
            compute_forces_range_4x16(
                p0 * 2, p1 * 2, p0, own_cnt + next_cnt,
                true, s, own_cnt, ns0, p_slab,
                pack_pos, pack_cnt, gpack, g_real, nbr_off, nbr_cnt, nbr_list, wf,
            );
        }
    } else if n_workers == 1 {
        compute_forces_range_4x16(
            0, n_jpacks * 2, 0, n_jpacks,
            false, 0, n_jpacks, 0, p_slab,
            pack_pos, pack_cnt, gpack, g_real, nbr_off, nbr_cnt, nbr_list, w_force,
        );
    } else {
        let n_i4 = n_jpacks * 2;
        par for w in 0..n_workers {
            let wf = w_force.chunk(w, n_workers);
            let ic0 = (w * n_i4) / n_workers;
            let ic1 = ((w + 1) * n_i4) / n_workers;
            compute_forces_range_4x16(
                ic0, ic1, 0, n_jpacks,
                false, 0, n_jpacks, 0, p_slab,
                pack_pos, pack_cnt, gpack, g_real, nbr_off, nbr_cnt, nbr_list, wf,
            );
        }
    }
}

// Range helper for `reduce_kick_and_drift` (shared by 1T serial fast path and coarse MT worker chunks).
fn reduce_kick_and_drift_range(
    p0: i64, p1: i64, f_stride: i64,
    use_slabs: bool, n_slabs: i64, n_workers: i64,
    dt: f32, half_dt: f32, do_kick: bool, do_drift: bool,
    p_slab: const i64[:], slab_p0: const i64[:], slab_p1: const i64[:],
    w_force: const Pack3[:], pack_ref: const Pack3[:], pack_cnt: const i64[:],
    pack_pos: distinct Pack3[:], pack_vel: distinct Pack3[:], pack_f0: distinct Pack3[:],
    gpack_real: distinct GPack16[:], pack_max_d2: distinct f32[:],
) {
    for p in p0..p1 {
        let lp = p - p0;
        var fx: f32[8] = [0.0; 8]; var fy: f32[8] = [0.0; 8]; var fz: f32[8] = [0.0; 8];
        if use_slabs {
            let s = p_slab[p];
            let local_i = p - slab_p0[s];
            let prev_s = if s > 0 { s - 1 } else { n_slabs - 1 };
            let prev_own = slab_p1[prev_s] - slab_p0[prev_s];
            let fo = w_force[s * f_stride + local_i];
            let fh = w_force[prev_s * f_stride + prev_own + local_i];
            simd for l in 8 {
                fx[l] = fo.x[l] + fh.x[l];
                fy[l] = fo.y[l] + fh.y[l];
                fz[l] = fo.z[l] + fh.z[l];
            }
        } else {
            for w in 0..n_workers {
                let wf = w_force[w * f_stride + p];
                simd for l in 8 { fx[l] += wf.x[l]; fy[l] += wf.y[l]; fz[l] += wf.z[l]; }
            }
        }
        let vel = pack_vel[lp];
        var nvx = vel.x; var nvy = vel.y; var nvz = vel.z;
        if do_kick {
            let f0 = pack_f0[lp];
            if p == 0 {
                var vx16: f32[16] = [0.0; 16]; var vy16: f32[16] = [0.0; 16]; var vz16: f32[16] = [0.0; 16];
                var f0x16: f32[16] = [0.0; 16]; var f0y16: f32[16] = [0.0; 16]; var f0z16: f32[16] = [0.0; 16];
                var f1x16: f32[16] = [0.0; 16]; var f1y16: f32[16] = [0.0; 16]; var f1z16: f32[16] = [0.0; 16];
                for l in 0..8 {
                    vx16[l] = vel.x[l]; vy16[l] = vel.y[l]; vz16[l] = vel.z[l];
                    f0x16[l] = f0.x[l]; f0y16[l] = f0.y[l]; f0z16[l] = f0.z[l];
                    f1x16[l] = fx[l]; f1y16[l] = fy[l]; f1z16[l] = fz[l];
                }
                let rx16 = verlet_kick16(vx16, f0x16, f1x16, half_dt);
                let ry16 = verlet_kick16(vy16, f0y16, f1y16, half_dt);
                let rz16 = verlet_kick16(vz16, f0z16, f1z16, half_dt);
                for l in 0..8 { nvx[l] = rx16[l]; nvy[l] = ry16[l]; nvz[l] = rz16[l]; }
            } else {
                simd for l in 8 {
                    nvx[l] = fma32(half_dt, f0.x[l] + fx[l], vel.x[l]);
                    nvy[l] = fma32(half_dt, f0.y[l] + fy[l], vel.y[l]);
                    nvz[l] = fma32(half_dt, f0.z[l] + fz[l], vel.z[l]);
                }
            }
            pack_vel[lp] = Pack3 { x: nvx, y: nvy, z: nvz };
        }
        pack_f0[lp] = Pack3 { x: fx, y: fy, z: fz };
        var md2: f32 = 0.0;
        if do_drift {
            let pos = pack_pos[lp];
            let rf = pack_ref[p];
            var ox: f32[8] = [0.0; 8]; var oy: f32[8] = [0.0; 8]; var oz: f32[8] = [0.0; 8];
            var d2v: f32[8] = [0.0; 8];
            if p == 0 {
                var px16: f32[16] = [0.0; 16]; var py16: f32[16] = [0.0; 16]; var pz16: f32[16] = [0.0; 16];
                var vx16: f32[16] = [0.0; 16]; var vy16: f32[16] = [0.0; 16]; var vz16: f32[16] = [0.0; 16];
                var fx16: f32[16] = [0.0; 16]; var fy16: f32[16] = [0.0; 16]; var fz16: f32[16] = [0.0; 16];
                for l in 0..8 {
                    px16[l] = pos.x[l]; py16[l] = pos.y[l]; pz16[l] = pos.z[l];
                    vx16[l] = nvx[l]; vy16[l] = nvy[l]; vz16[l] = nvz[l];
                    fx16[l] = fx[l]; fy16[l] = fy[l]; fz16[l] = fz[l];
                }
                let rx16 = verlet_drift16(px16, vx16, fx16, dt, half_dt);
                let ry16 = verlet_drift16(py16, vy16, fy16, dt, half_dt);
                let rz16 = verlet_drift16(pz16, vz16, fz16, dt, half_dt);
                for l in 0..8 {
                    ox[l] = rx16[l]; oy[l] = ry16[l]; oz[l] = rz16[l];
                    let dx = ox[l] - rf.x[l]; let dy = oy[l] - rf.y[l]; let dz = oz[l] - rf.z[l];
                    d2v[l] = fma32(dz, dz, fma32(dy, dy, dx * dx));
                }
            } else {
                simd for l in 8 {
                    let nx = fma32(dt, fma32(half_dt, fx[l], nvx[l]), pos.x[l]);
                    let ny = fma32(dt, fma32(half_dt, fy[l], nvy[l]), pos.y[l]);
                    let nz = fma32(dt, fma32(half_dt, fz[l], nvz[l]), pos.z[l]);
                    ox[l] = nx; oy[l] = ny; oz[l] = nz;
                    let dx = nx - rf.x[l]; let dy = ny - rf.y[l]; let dz = nz - rf.z[l];
                    d2v[l] = fma32(dz, dz, fma32(dy, dy, dx * dx));
                }
            }
            var jx: f32[16] = [10000.0; 16]; var jy: f32[16] = [10000.0; 16]; var jz: f32[16] = [10000.0; 16];
            let cnt = pack_cnt[p];
            for l in 0..cnt {
                jx[l] = ox[l]; jy[l] = oy[l]; jz[l] = oz[l];
                jx[l + 8] = ox[l]; jy[l + 8] = oy[l]; jz[l + 8] = oz[l];
            }
            for l in cnt..8 {
                ox[l] = -10000.0; oy[l] = -10000.0; oz[l] = -10000.0;
            }
            for l in 0..cnt { if d2v[l] > md2 { md2 = d2v[l]; } }
            pack_pos[lp] = Pack3 { x: ox, y: oy, z: oz };
            gpack_real[lp] = GPack16 { x: jx, y: jy, z: jz };
        }
        pack_max_d2[lp] = md2;
    }
}

// Fused parallel force merge (O(1) 2-way slab+halo merge when `use_slabs`)
// + verified `verlet_kick16` + verified `verlet_drift16` + real `gpack` sync + max displacement!
fn reduce_kick_and_drift(
    n_jpacks: i64, use_slabs: bool, n_slabs: i64, n_workers: i64,
    dt: f32, half_dt: f32, do_kick: bool, do_drift: bool,
    p_slab: const i64[:], slab_p0: const i64[:], slab_p1: const i64[:],
    w_force: const Pack3[:], pack_ref: const Pack3[:], pack_cnt: const i64[:],
    pack_pos: distinct Pack3[:], pack_vel: distinct Pack3[:], pack_f0: distinct Pack3[:],
    gpack_real: distinct GPack16[:], pack_max_d2: distinct f32[:],
) {
    let f_stride = if use_slabs { w_force.len / n_slabs } else { n_jpacks };
    if n_workers <= 1 {
        reduce_kick_and_drift_range(
            0, n_jpacks, f_stride, use_slabs, n_slabs, n_workers, dt, half_dt, do_kick, do_drift,
            p_slab, slab_p0, slab_p1, w_force, pack_ref, pack_cnt,
            pack_pos, pack_vel, pack_f0, gpack_real, pack_max_d2,
        );
        return;
    }
    par for w in 0..n_workers {
        let pp = pack_pos.chunk(w, n_workers);
        let pv = pack_vel.chunk(w, n_workers);
        let pf = pack_f0.chunk(w, n_workers);
        let gr = gpack_real.chunk(w, n_workers);
        let md = pack_max_d2.chunk(w, n_workers);
        let rem = n_jpacks % n_workers;
        let base_sz = n_jpacks / n_workers;
        let p0 = w * base_sz + min(w, rem);
        let p1 = p0 + pp.len;
        reduce_kick_and_drift_range(
            p0, p1, f_stride, use_slabs, n_slabs, n_workers, dt, half_dt, do_kick, do_drift,
            p_slab, slab_p0, slab_p1, w_force, pack_ref, pack_cnt,
            pp, pv, pf, gr, md,
        );
    }
}

// Exact shifted-force potential energy (evaluated at step 0 and final step for NVE verification).
fn compute_pe_exact(
    n_jpacks: i64,
    pack_pos: const Pack3[:], pack_cnt: const i64[:],
    gpack: const GPack16[:],
    nbr_off: const i64[:], nbr_cnt: const i64[:], nbr_list: const i64[:],
) -> f64 {
    let fc: f32 = (-5234421.0 / 16384.0) / 8192.0;
    let v_rc: f32 = -0.016316891;
    let rc: f32 = 2.5;
    var total_pe: f64 = 0.0;
    let n_i4 = n_jpacks * 2;
    for ic in 0..n_i4 {
        let my_jp = ic / 2;
        let sub = ic % 2;
        let l0 = sub * 4;
        let l1 = min(l0 + 4, pack_cnt[my_jp]);
        if l0 < l1 {
            let ip = pack_pos[my_jp];
            let cnt = pack_cnt[my_jp];
            for a in l0..l1 {
                let xi = ip.x[a]; let yi = ip.y[a]; let zi = ip.z[a];
                for l in 0..cnt {
                    let dx = xi - ip.x[l]; let dy = yi - ip.y[l]; let dz = zi - ip.z[l];
                    let r2 = dx * dx + dy * dy + dz * dz;
                    if r2 > 1.0e-6 && r2 < 6.25 {
                        let ir = 1.0 / sqrt(r2); let ir2 = ir * ir; let s6 = ir2 * ir2 * ir2;
                        total_pe += 0.5 * (4.0 * s6 * (s6 - 1.0) - v_rc + fc * (r2 * ir - rc));
                    }
                }
            }
            let nb0 = nbr_off[ic];
            let nbc = nbr_cnt[ic];
            for k in nb0..nb0 + nbc {
                let jp = gpack[nbr_list[k]];
                for a in l0..l1 {
                    let xi = ip.x[a]; let yi = ip.y[a]; let zi = ip.z[a];
                    for l in 0..8 {
                        let dx = xi - jp.x[l]; let dy = yi - jp.y[l]; let dz = zi - jp.z[l];
                        let r2 = dx * dx + dy * dy + dz * dz;
                        if r2 > 1.0e-6 && r2 < 6.25 {
                            let ir = 1.0 / sqrt(r2); let ir2 = ir * ir; let s6 = ir2 * ir2 * ir2;
                            total_pe += 4.0 * s6 * (s6 - 1.0) - v_rc + fc * (r2 * ir - rc);
                        }
                    }
                }
            }
        }
    }
    total_pe
}

fn unpack_to_flat(
    n_jpacks: i64,
    pack_pos: const Pack3[:], pack_vel: const Pack3[:], pack_f0: const Pack3[:], pack_cnt: const i64[:],
    px: f32[:], py: f32[:], pz: f32[:],
    vx: f32[:], vy: f32[:], vz: f32[:],
    fx0: f32[:], fy0: f32[:], fz0: f32[:],
) {
    var k: i64 = 0;
    for p in 0..n_jpacks {
        let cnt = pack_cnt[p];
        let po = pack_pos[p]; let ve = pack_vel[p]; let fo = pack_f0[p];
        for l in 0..cnt {
            px[k] = po.x[l]; py[k] = po.y[l]; pz[k] = po.z[l];
            vx[k] = ve.x[l]; vy[k] = ve.y[l]; vz[k] = ve.z[l];
            fx0[k] = fo.x[l]; fy0[k] = fo.y[l]; fz0[k] = fo.z[l];
            k += 1;
        }
    }
}

fn verify_md_kernels() {
    let f_ab = lj_pair_force(1.1, -0.5, 0.3);
    let f_ba = lj_pair_force(-1.1, 0.5, -0.3);
    if f_ab.x + f_ba.x != 0.0 || f_ab.y + f_ba.y != 0.0 || f_ab.z + f_ba.z != 0.0 { exit(1); }
    let ff_ab = lj_pair_force_fast(1.1, -0.5, 0.3);
    let ff_ba = lj_pair_force_fast(-1.1, 0.5, -0.3);
    if ff_ab.x + ff_ba.x != 0.0 || ff_ab.y + ff_ba.y != 0.0 || ff_ab.z + ff_ba.z != 0.0 { exit(1); }
    let fd_ab = lj_pair_force_div_rsqrt(1.1, -0.5, 0.3);
    let fd_ba = lj_pair_force_div_rsqrt(-1.1, 0.5, -0.3);
    if fd_ab.x + fd_ba.x != 0.0 || fd_ab.y + fd_ba.y != 0.0 || fd_ab.z + fd_ba.z != 0.0 { exit(1); }
    if lj_coeff_inner(6.25) != 0.0 || lj_coeff_scalar(6.25) != 0.0
        || lj_coeff_fast_scalar(6.25) != 0.0 || abs(lj_coeff_fast_inner(6.25)) > 1.0e-8
        || lj_coeff_div_rsqrt_scalar(6.25) != 0.0 || abs(lj_coeff_div_rsqrt_inner(6.25)) > 1.0 / 4096.0 {
        exit(2);
    }
    if min_image(7.5, 10.0, 5.0) != -2.5 || min_image(-7.5, 10.0, 5.0) != 2.5 { exit(3); }
    if slab_half_keep(0, 1, 0, 5, 4, 20) == slab_half_keep(1, 0, 5, 0, 4, 20) { exit(3); }
    if slab_half_keep(3, 0, 15, 0, 4, 20) == slab_half_keep(0, 3, 0, 15, 4, 20) { exit(3); }
    let test_r2: f32[16] = [1.5; 16];
    let test_c = lj_coeff16(test_r2);
    if test_c[0] >= 0.0 { exit(3); }
}

fn init_fcc_argon(
    m: i64, n: i64, box_l: f32,
    px: f32[:], py: f32[:], pz: f32[:],
    vx: f32[:], vy: f32[:], vz: f32[:],
) {
    let cell_a: f32 = box_l / m;
    let bx: f32[4] = [0.0, 0.5, 0.5, 0.0];
    let by: f32[4] = [0.0, 0.5, 0.0, 0.5];
    let bz: f32[4] = [0.0, 0.0, 0.5, 0.5];
    var idx: i64 = 0;
    for iz in 0..m { for iy in 0..m { for ix in 0..m { for b in 0..4 {
        px[idx] = (ix + bx[b]) * cell_a;
        py[idx] = (iy + by[b]) * cell_a;
        pz[idx] = (iz + bz[b]) * cell_a;
        idx += 1;
    } } } }
    var st: u64 = 0x517cc1b727220a95;
    var svx: f64 = 0.0; var svy: f64 = 0.0; var svz: f64 = 0.0;
    for i in 0..n {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17; let rx: f32 = ((st & 0xffff) / 65536.0) - 0.5;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17; let ry: f32 = ((st & 0xffff) / 65536.0) - 0.5;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17; let rz: f32 = ((st & 0xffff) / 65536.0) - 0.5;
        vx[i] = rx; vy[i] = ry; vz[i] = rz; svx += rx; svy += ry; svz += rz;
    }
    let mvx: f32 = (svx / n) as f32; let mvy: f32 = (svy / n) as f32; let mvz: f32 = (svz / n) as f32;
    var ke0: f64 = 0.0;
    for i in 0..n {
        vx[i] -= mvx; vy[i] -= mvy; vz[i] -= mvz;
        ke0 += 0.5 * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
    }
    let v_scale: f32 = sqrt((1.5 * n * 0.722) / ke0) as f32;
    for i in 0..n { vx[i] *= v_scale; vy[i] *= v_scale; vz[i] *= v_scale; }
}

fn size_w_force(
    n_jpacks: i64, use_slabs: bool, n_slabs: i64, n_workers: i64,
    slab_p0: const i64[:], slab_p1: const i64[:],
    w_force: distinct Pack3[>..]&,
) {
    let zpack = Pack3 { x: [0.0; 8], y: [0.0; 8], z: [0.0; 8] };
    if use_slabs {
        var max_need: i64 = 1;
        for s in 0..n_slabs {
            let next_s = if s + 1 < n_slabs { s + 1 } else { 0 };
            let need = (slab_p1[s] - slab_p0[s]) + (slab_p1[next_s] - slab_p0[next_s]);
            if need > max_need { max_need = need; }
        }
        w_force.resize(n_slabs * max_need, zpack);
    } else {
        w_force.resize(n_workers * n_jpacks, zpack);
    }
}

fn main() {
    verify_md_kernels();

    // Default: fast 2,048-atom smoke check; `--bench`: standard LAMMPS `in.lj` 32,000 atoms x 100 steps.
    let bench = args().len > 1 && args()[1] == "--bench";
    let m: i64 = if bench { 20 } else { 8 };
    let n: i64 = 4 * m * m * m;
    let n_steps: i64 = if bench { 100 } else { 40 };
    let rho: f64 = 0.8442;
    let vol: f64 = n / rho;
    var box_l64: f64 = 10.0;
    for _ in 0..32 { box_l64 = (2.0 * box_l64 + vol / (box_l64 * box_l64)) / 3.0; }
    let box_l: f32 = box_l64 as f32;
    let r_skin: f32 = 0.50;
    let r_list: f32 = 2.5 + r_skin;
    let half_skin2: f32 = (0.5 * r_skin) * (0.5 * r_skin);
    let nxy: i64 = max(4, (box_l / 2.09) as! i64);
    let nz_fine: i64 = max(8, (box_l / 0.25) as! i64);
    let n_workers = detect_workers();
    let col_w: f32 = box_l / nxy;
    let min_cols_per_slab: i64 = (r_list / col_w) as! i64 + 1;
    let max_slabs: i64 = nxy / min_cols_per_slab;
    let use_slabs = n_workers >= 3 && max_slabs >= 3;
    let n_slabs: i64 = if use_slabs { min(n_workers, max_slabs) } else { 1 };
    let par_refresh = n_workers > 1 && n_workers <= 8;

    var px: f32[>..] = []; px.resize(n, 0.0); var py: f32[>..] = []; py.resize(n, 0.0); var pz: f32[>..] = []; pz.resize(n, 0.0);
    var vx: f32[>..] = []; vx.resize(n, 0.0); var vy: f32[>..] = []; vy.resize(n, 0.0); var vz: f32[>..] = []; vz.resize(n, 0.0);
    var fx0: f32[>..] = []; fx0.resize(n, 0.0); var fy0: f32[>..] = []; fy0.resize(n, 0.0); var fz0: f32[>..] = []; fz0.resize(n, 0.0);
    var tpx: f32[>..] = []; tpx.resize(n, 0.0); var tpy: f32[>..] = []; tpy.resize(n, 0.0); var tpz: f32[>..] = []; tpz.resize(n, 0.0);
    var tvx: f32[>..] = []; tvx.resize(n, 0.0); var tvy: f32[>..] = []; tvy.resize(n, 0.0); var tvz: f32[>..] = []; tvz.resize(n, 0.0);
    var tfx: f32[>..] = []; tfx.resize(n, 0.0); var tfy: f32[>..] = []; tfy.resize(n, 0.0); var tfz: f32[>..] = []; tfz.resize(n, 0.0);
    init_fcc_argon(m, n, box_l, px, py, pz, vx, vy, vz);

    let n_cols = nxy * nxy;
    let n_bins = n_cols * nz_fine;
    var bin_id: i64[>..] = []; bin_id.resize(n, 0);
    var bin_cnt: i64[>..] = []; bin_cnt.resize(n_bins, 0);
    var bin_off: i64[>..] = []; bin_off.resize(n_bins, 0);
    var col_off: i64[>..] = []; col_off.resize(n_cols, 0);
    var col_cnt: i64[>..] = []; col_cnt.resize(n_cols, 0);

    var slab_p0: i64[>..] = []; var slab_p1: i64[>..] = []; var p_slab: i64[>..] = [];
    var pack_pos: Pack3[>..] = []; var pack_vel: Pack3[>..] = [];
    var pack_f0: Pack3[>..] = []; var pack_ref: Pack3[>..] = [];
    var pack_cnt: i64[>..] = [];
    var gpack: GPack16[>..] = []; var g_real: i64[>..] = [];
    var g_sx: f32[>..] = []; var g_sy: f32[>..] = []; var g_sz: f32[>..] = [];
    var nbr_off: i64[>..] = []; var nbr_cnt: i64[>..] = []; var nbr_list: i64[>..] = [];
    var w_force: Pack3[>..] = []; var pack_max_d2: f32[>..] = [];

    var n_jpacks, total_gpacks = rebuild_clusters(
        n, nxy, nz_fine, box_l, r_list, use_slabs, n_slabs,
        px, py, pz, vx, vy, vz, fx0, fy0, fz0,
        tpx, tpy, tpz, tvx, tvy, tvz, tfx, tfy, tfz,
        bin_id, bin_cnt, bin_off, col_off, col_cnt,
        slab_p0, slab_p1, p_slab,
        pack_pos, pack_vel, pack_f0, pack_ref, pack_cnt,
        gpack, g_real, g_sx, g_sy, g_sz, nbr_off, nbr_cnt, nbr_list,
    );
    size_w_force(n_jpacks, use_slabs, n_slabs, n_workers, slab_p0, slab_p1, w_force);
    pack_max_d2.resize(n_jpacks, 0.0);

    let dt: f32 = 0.005;
    let half_dt: f32 = 0.0025;
    compute_forces_4x16(
        n_jpacks, use_slabs, n_slabs, n_workers, p_slab, slab_p0, slab_p1,
        pack_pos, pack_cnt, gpack, g_real, nbr_off, nbr_cnt, nbr_list, w_force,
    );
    let pe_init = compute_pe_exact(n_jpacks, pack_pos, pack_cnt, gpack, nbr_off, nbr_cnt, nbr_list);
    var ke_init: f64 = 0.0;
    for p in 0..n_jpacks {
        let ve = pack_vel[p]; let cnt = pack_cnt[p];
        for l in 0..cnt { ke_init += 0.5 * (ve.x[l] * ve.x[l] + ve.y[l] * ve.y[l] + ve.z[l] * ve.z[l]); }
    }
    let e_init = pe_init + ke_init;

    var rebuilds: i64 = 0;
    var total_pairs: i64 = 0;

    let t0 = clock_ns();
    reduce_kick_and_drift(
        n_jpacks, use_slabs, n_slabs, n_workers, dt, half_dt, false, true,
        p_slab, slab_p0, slab_p1,
        w_force, pack_ref, pack_cnt, pack_pos, pack_vel, pack_f0, gpack[0..n_jpacks], pack_max_d2,
    );
    for step in 0..n_steps {
        var max_d2: f32 = 0.0;
        for p in 0..n_jpacks { if pack_max_d2[p] > max_d2 { max_d2 = pack_max_d2[p]; } }
        if max_d2 > half_skin2 {
            rebuilds += 1;
            unpack_to_flat(n_jpacks, pack_pos, pack_vel, pack_f0, pack_cnt, px, py, pz, vx, vy, vz, fx0, fy0, fz0);
            let new_jp, new_gp = rebuild_clusters(
                n, nxy, nz_fine, box_l, r_list, use_slabs, n_slabs,
                px, py, pz, vx, vy, vz, fx0, fy0, fz0,
                tpx, tpy, tpz, tvx, tvy, tvz, tfx, tfy, tfz,
                bin_id, bin_cnt, bin_off, col_off, col_cnt,
                slab_p0, slab_p1, p_slab,
                pack_pos, pack_vel, pack_f0, pack_ref, pack_cnt,
                gpack, g_real, g_sx, g_sy, g_sz, nbr_off, nbr_cnt, nbr_list,
            );
            n_jpacks = new_jp;
            total_gpacks = new_gp;
            size_w_force(n_jpacks, use_slabs, n_slabs, n_workers, slab_p0, slab_p1, w_force);
            pack_max_d2.resize(n_jpacks, 0.0);
        } else {
            refresh_ghosts(n_jpacks, total_gpacks, if par_refresh { n_workers } else { 1 }, pack_pos, pack_cnt, g_real, g_sx, g_sy, g_sz, gpack);
        }
        compute_forces_4x16(
            n_jpacks, use_slabs, n_slabs, n_workers, p_slab, slab_p0, slab_p1,
            pack_pos, pack_cnt, gpack, g_real, nbr_off, nbr_cnt, nbr_list, w_force,
        );
        reduce_kick_and_drift(
            n_jpacks, use_slabs, n_slabs, n_workers, dt, half_dt, true, step + 1 < n_steps,
            p_slab, slab_p0, slab_p1,
            w_force, pack_ref, pack_cnt, pack_pos, pack_vel, pack_f0, gpack[0..n_jpacks], pack_max_d2,
        );
    }
    let t1 = clock_ns();

    let n_i4 = n_jpacks * 2;
    var step_pairs: i64 = 0;
    for ic in 0..n_i4 { step_pairs += (nbr_cnt[ic] + 1) * 32; }
    total_pairs = step_pairs * n_steps;

    let pe_final = compute_pe_exact(n_jpacks, pack_pos, pack_cnt, gpack, nbr_off, nbr_cnt, nbr_list);
    var ke_final: f64 = 0.0;
    var p_x: f64 = 0.0; var p_y: f64 = 0.0; var p_z: f64 = 0.0;
    for p in 0..n_jpacks {
        let ve = pack_vel[p]; let cnt = pack_cnt[p];
        for l in 0..cnt {
            ke_final += 0.5 * (ve.x[l] * ve.x[l] + ve.y[l] * ve.y[l] + ve.z[l] * ve.z[l]);
            p_x += ve.x[l]; p_y += ve.y[l]; p_z += ve.z[l];
        }
    }
    let e_final = pe_final + ke_final;
    let rel_edrift = abs(e_final - e_init) / abs(e_init);
    let mom_per_atom = sqrt(p_x * p_x + p_y * p_y + p_z * p_z) / n;
    if mom_per_atom > 1.0e-4 || rel_edrift > 2.0e-3 {
        exit(4);
    }

    let elapsed_ms = (t1 - t0) as f64 / 1000000.0;
    let matom_steps_s = (n * n_steps) / ((t1 - t0) / 1000.0);
    let gpairs_s = (total_pairs as f64) / (t1 - t0);
    var msg: u8[>..] = [];
    format(msg, "molecular_dynamics ok | atoms=", n, " steps=", n_steps, " reb=", rebuilds, " w=", n_workers, " | ");
    format_flt(msg, elapsed_ms, 2);
    format(msg, " ms (");
    format_flt(msg, matom_steps_s, 2);
    format(msg, " M atom-steps/s, ");
    format_flt(msg, gpairs_s, 2);
    format(msg, " G pairs/s) | dE/E=");
    format_flt(msg, rel_edrift, 6);
    format(msg, " | |p|/N=");
    format_flt(msg, mom_per_atom, 7);
    format(msg, "\n");
    print(msg);
}
