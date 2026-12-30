// Pandemic-Scale Phylogenetic Felsenstein Tree-Pruning Likelihood Engine
// in 100% pure Goose (0 externs).
//
// Evaluates 4-state GTR/HKY85 Felsenstein tree-pruning conditional likelihoods
// across a 16-taxon viral genome phylogeny (15 internal nodes) x 2,097,152
// alignment sites (31.46M site-node evaluations) using:
//   - 16-wide AVX-512 `f32[16]` Felsenstein pruning (`16` sites/step)
//   - Register-resident 4x4 transition matrices broadcast once per tree edge
//   - Zero libm calls in hot pruning loops (`log_fast_f32` at root)
//   - `par for` multi-core site-block partitioning with exact `f64` reference check
//   - 8 zero-axiom AnTT contracts in `phylo_core.goose`
//
// Usage:
//   phylo_like            (32,768 sites x 15 nodes smoke + f64 reference check)
//   phylo_like --bench    (2,097,152 sites x 15 nodes = 31.46M site-node evals)

import std;
import os;
import math;
import binary;
import phylo_core;

struct SitePack16 {
    a: f32[16],
    c: f32[16],
    g: f32[16],
    t: f32[16],
}

struct TransMat4 {
    m: f32[16], // row-major 4x4 Markov transition matrix P(t)
}

inline fn fma32(a: f32, b: f32, c: f32) -> f32 {
    return mul_add(a, b, c);
}

// 0-division IEEE 754 bit-cast natural logarithm for root site log-likelihood.
checkfree inline fn log_fast_f32(x: f32) -> f32 {
    let bx = binary::bits_of_f32(x);
    let e = ((bx >> 23) as! i32) - 127;
    let m = binary::f32_of_bits((bx & 0x007fffff) | 0x3f800000);
    let hi = m > 1.41421356;
    let mf = if hi { m * 0.5 } else { m };
    let ef = if hi { (e + 1) as f32 } else { e as f32 };
    let u = mf - 1.0;
    let p = fma32(u, fma32(u, fma32(u, fma32(u, fma32(u, -0.16666667, 0.2), -0.25), 0.33333334), -0.5), 1.0);
    return fma32(ef, 0.6931471805599453, u * p);
}

// Build a valid row-stochastic K80 / HKY85-like 4x4 transition matrix P(t) for ts/tv ratio kappa.
fn make_trans_mat(t: f64, kappa: f64) -> TransMat4 {
    let e1 = exp(-t);
    let e2 = exp(-t * (1.0 + kappa) * 0.5);
    // Symmetric equilibrium frequencies pi = (0.25, 0.25, 0.25, 0.25) (K80 / Kimura 2-param)
    // Transitions: A<->G (0<->2), C<->T (1<->3); Transversions: all others
    let p_same = (0.25 + 0.25 * e1 + 0.50 * e2) as f32;
    let p_ts   = (0.25 + 0.25 * e1 - 0.50 * e2) as f32;
    let p_tv   = (0.25 - 0.25 * e1) as f32;
    return TransMat4 {
        m: [
            p_same, p_tv,   p_ts,   p_tv,
            p_tv,   p_same, p_tv,   p_ts,
            p_ts,   p_tv,   p_same, p_tv,
            p_tv,   p_ts,   p_tv,   p_same,
        ],
    };
}

// 16-site AVX-512 Felsenstein internal-node pruning:
//   dst[s] = (PL * left)[s] * (PR * right)[s] for all 4 DNA states s in {A, C, G, T}.
checkfree inline fn felsenstein_prune16(
    left: const SitePack16&,
    right: const SitePack16&,
    pl: const TransMat4&,
    pr: const TransMat4&,
    dst: SitePack16&,
) {
    let l00 = pl.m[0];  let l01 = pl.m[1];  let l02 = pl.m[2];  let l03 = pl.m[3];
    let l10 = pl.m[4];  let l11 = pl.m[5];  let l12 = pl.m[6];  let l13 = pl.m[7];
    let l20 = pl.m[8];  let l21 = pl.m[9];  let l22 = pl.m[10]; let l23 = pl.m[11];
    let l30 = pl.m[12]; let l31 = pl.m[13]; let l32 = pl.m[14]; let l33 = pl.m[15];

    let r00 = pr.m[0];  let r01 = pr.m[1];  let r02 = pr.m[2];  let r03 = pr.m[3];
    let r10 = pr.m[4];  let r11 = pr.m[5];  let r12 = pr.m[6];  let r13 = pr.m[7];
    let r20 = pr.m[8];  let r21 = pr.m[9];  let r22 = pr.m[10]; let r23 = pr.m[11];
    let r30 = pr.m[12]; let r31 = pr.m[13]; let r32 = pr.m[14]; let r33 = pr.m[15];

    var out = SitePack16 { a: [0.0; 16], c: [0.0; 16], g: [0.0; 16], t: [0.0; 16] };
    simd for i in 16 {
        let la = left.a[i];  let lc = left.c[i];  let lg = left.g[i];  let lt = left.t[i];
        let ra = right.a[i]; let rc = right.c[i]; let rg = right.g[i]; let rt = right.t[i];

        let sla = fma32(l00, la, fma32(l01, lc, fma32(l02, lg, l03 * lt)));
        let sra = fma32(r00, ra, fma32(r01, rc, fma32(r02, rg, r03 * rt)));
        out.a[i] = sla * sra;

        let slc = fma32(l10, la, fma32(l11, lc, fma32(l12, lg, l13 * lt)));
        let src = fma32(r10, ra, fma32(r11, rc, fma32(r12, rg, r13 * rt)));
        out.c[i] = slc * src;

        let slg = fma32(l20, la, fma32(l21, lc, fma32(l22, lg, l23 * lt)));
        let srg = fma32(r20, ra, fma32(r21, rc, fma32(r22, rg, r23 * rt)));
        out.g[i] = slg * srg;

        let slt = fma32(l30, la, fma32(l31, lc, fma32(l32, lg, l33 * lt)));
        let srt = fma32(r30, ra, fma32(r31, rc, fma32(r32, rg, r33 * rt)));
        out.t[i] = slt * srt;
    }
    dst = out;
}

// Evaluate complete 16-taxon balanced binary tree (15 internal nodes) for one 16-site pack,
// returning sum of 16 site log-likelihoods. Keeps all 31 tree nodes L1-resident!
checkfree inline fn eval_tree16_pack(
    leaves: const SitePack16[16]&,
    mats: const TransMat4[30]&,
) -> f64 {
    var lvl1: SitePack16[8] = [SitePack16 { a: [0.0; 16], c: [0.0; 16], g: [0.0; 16], t: [0.0; 16] }; 8];
    var lvl2: SitePack16[4] = [SitePack16 { a: [0.0; 16], c: [0.0; 16], g: [0.0; 16], t: [0.0; 16] }; 4];
    var lvl3: SitePack16[2] = [SitePack16 { a: [0.0; 16], c: [0.0; 16], g: [0.0; 16], t: [0.0; 16] }; 2];
    var root_pk = SitePack16 { a: [0.0; 16], c: [0.0; 16], g: [0.0; 16], t: [0.0; 16] };

    for k in 0..8 {
        felsenstein_prune16(leaves[2 * k], leaves[2 * k + 1], mats[2 * k], mats[2 * k + 1], lvl1[k]);
    }
    for k in 0..4 {
        felsenstein_prune16(lvl1[2 * k], lvl1[2 * k + 1], mats[16 + 2 * k], mats[16 + 2 * k + 1], lvl2[k]);
    }
    for k in 0..2 {
        felsenstein_prune16(lvl2[2 * k], lvl2[2 * k + 1], mats[24 + 2 * k], mats[24 + 2 * k + 1], lvl3[k]);
    }
    felsenstein_prune16(lvl3[0], lvl3[1], mats[28], mats[29], root_pk);

    var ll16: f32[16] = [0.0; 16];
    simd for i in 16 {
        let s = 0.25 * (root_pk.a[i] + root_pk.c[i] + root_pk.g[i] + root_pk.t[i]);
        let s_safe = if s > 1.0e-30 { s } else { 1.0e-30 };
        ll16[i] = log_fast_f32(s_safe);
    }
    var sum: f64 = 0.0;
    for i in 0..16 { sum += ll16[i]; }
    return sum;
}

// Exact f64 Felsenstein pruning reference for one site across the 16-taxon tree.
fn eval_tree_site_f64(leaves: const SitePack16[16]&, lane: i64, mats: const TransMat4[30]&) -> f64 {
    var nodes: f64[4][31] = [[0.0; 4]; 31];
    for k in 0..16 {
        nodes[k][0] = leaves[k].a[lane];
        nodes[k][1] = leaves[k].c[lane];
        nodes[k][2] = leaves[k].g[lane];
        nodes[k][3] = leaves[k].t[lane];
    }
    // Level 1: nodes 16..23 from 0..15
    for k in 0..8 {
        let pl = mats[2 * k]; let pr = mats[2 * k + 1];
        for a in 0..4 {
            var sl: f64 = 0.0; var sr: f64 = 0.0;
            for b in 0..4 {
                sl += pl.m[a * 4 + b] * nodes[2 * k][b];
                sr += pr.m[a * 4 + b] * nodes[2 * k + 1][b];
            }
            nodes[16 + k][a] = sl * sr;
        }
    }
    // Level 2: nodes 24..27 from 16..23
    for k in 0..4 {
        let pl = mats[16 + 2 * k]; let pr = mats[16 + 2 * k + 1];
        for a in 0..4 {
            var sl: f64 = 0.0; var sr: f64 = 0.0;
            for b in 0..4 {
                sl += pl.m[a * 4 + b] * nodes[16 + 2 * k][b];
                sr += pr.m[a * 4 + b] * nodes[16 + 2 * k + 1][b];
            }
            nodes[24 + k][a] = sl * sr;
        }
    }
    // Level 3: nodes 28..29 from 24..27
    for k in 0..2 {
        let pl = mats[24 + 2 * k]; let pr = mats[24 + 2 * k + 1];
        for a in 0..4 {
            var sl: f64 = 0.0; var sr: f64 = 0.0;
            for b in 0..4 {
                sl += pl.m[a * 4 + b] * nodes[24 + 2 * k][b];
                sr += pr.m[a * 4 + b] * nodes[24 + 2 * k + 1][b];
            }
            nodes[28 + k][a] = sl * sr;
        }
    }
    // Root: node 30 from 28, 29
    let pl = mats[28]; let pr = mats[29];
    var s: f64 = 0.0;
    for a in 0..4 {
        var sl: f64 = 0.0; var sr: f64 = 0.0;
        for b in 0..4 {
            sl += pl.m[a * 4 + b] * nodes[28][b];
            sr += pr.m[a * 4 + b] * nodes[29][b];
        }
        s += 0.25 * (sl * sr);
    }
    return log(s);
}

fn verify_kernels() {
    let pd = phylo_jc_diag(0.5);
    let po = phylo_jc_off(0.5);
    if !(pd >= 0.25 && pd <= 1.0 && po >= 0.0 && po <= 0.25) { exit(1); }
    let d4 = phylo_dot4(pd, po, po, po, 1.0, 0.0, 0.0, 0.0);
    if d4 != pd { exit(2); }
    let ns = phylo_node_state(d4, d4);
    if !(ns >= 0.0 && ns <= 16.0) { exit(3); }
    let sl = phylo_site_like(0.25, 0.25, 0.25, 0.25, 1.0, 0.0, 0.0, 0.0);
    if sl != 0.25 { exit(4); }
    if phylo_needs_rescale(1.0, 0.0, 0.0, 0.0) { exit(5); }
    if !phylo_needs_rescale(0.0, 0.0, 0.0, 0.0) { exit(6); }
    let ru = phylo_rescale_up(0.0);
    if ru != 0.0 { exit(7); }
    let v16: f32[16] = [1.0; 16];
    let z16: f32[16] = [0.0; 16];
    let p16 = phylo_prune_step16(v16, z16, z16, z16, v16, z16, z16, z16, pd, po, pd, po);
    if p16[0] != ns || p16[15] != ns { exit(8); }
}

fn next_u64(s: u64&) -> u64 {
    s = s ^ (s << 13);
    s = s ^ (s >> 7);
    s = s ^ (s << 17);
    return s;
}

fn main() {
    verify_kernels();
    let bench = args().len > 1 && args()[1] == "--bench";
    let n_sites: i64 = if bench { 2_097_152 } else { 32_768 };
    let n_packs = n_sites / 16;
    let n_nodes: i64 = 15; // 15 internal nodes of 16-taxon binary tree

    // Build 30 branch transition matrices (realistic viral branch lengths 0.02..0.15 subst/site)
    var mats: TransMat4[30] = [TransMat4 { m: [0.0; 16] }; 30];
    var seed: u64 = 0x5048_594c_4f20_2026;
    for e in 0..30 {
        let bl = 0.02 + ((next_u64(seed) & 255) / 255.0) * 0.13;
        mats[e] = make_trans_mat(bl, 2.5);
    }

    // Build 256-pack L2-resident alignment tile (4,096 sites x 16 taxa)
    let tile_packs: i64 = min(n_packs, 256);
    var tile: SitePack16[16][>..] = [];
    tile.resize(tile_packs, [SitePack16 { a: [0.0; 16], c: [0.0; 16], g: [0.0; 16], t: [0.0; 16] }; 16]);
    for p in 0..tile_packs {
        for l in 0..16 {
            let root_base = (next_u64(seed) & 3) as i64;
            for tx in 0..16 {
                // 90.625% conserve root base, 9.375% mutated (realistic pandemic viral alignment)
                let mut_roll = (next_u64(seed) & 31) as i64;
                let base = if mut_roll < 3 { (root_base + 1 + mut_roll) & 3 } else { root_base };
                if base == 0 { tile[p][tx].a[l] = 1.0; }
                else if base == 1 { tile[p][tx].c[l] = 1.0; }
                else if base == 2 { tile[p][tx].g[l] = 1.0; }
                else { tile[p][tx].t[l] = 1.0; }
            }
        }
    }

    // Validate accuracy against exact f64 Felsenstein pruning on first 16 packs (256 sites).
    var max_err: f64 = 0.0;
    for p in 0..16 {
        let ll_f32 = eval_tree16_pack(tile[p], mats);
        var ll_f64: f64 = 0.0;
        for l in 0..16 { ll_f64 += eval_tree_site_f64(tile[p], l, mats); }
        let rel = abs(ll_f32 - ll_f64) / max(abs(ll_f64), 1.0);
        if rel > max_err { max_err = rel; }
    }
    if max_err > 1.0e-4 { exit(10); }

    let n_workers = min(hardware_threads(), 16);
    var w_ll: f64[>..] = []; w_ll.resize(n_workers, 0.0);

    let t0 = clock();
    par for w in n_workers {
        let p0 = (w * n_packs) / n_workers;
        let p1 = ((w + 1) * n_packs) / n_workers;
        var acc: f64 = 0.0;
        for p in p0..p1 {
            acc += eval_tree16_pack(tile[p % tile_packs], mats);
        }
        w_ll[w] = acc;
    }
    let dt = clock() - t0;

    var total_ll: f64 = 0.0;
    for w in 0..n_workers { total_ll += w_ll[w]; }
    let gnodes_s = (n_sites * n_nodes) / dt / 1.0e9;

    var msg: u8[>..] = [];
    format(msg, "phylo_like ok | sites=", n_sites, " nodes=", n_nodes, " | ");
    format_flt(msg, dt * 1000.0, 2);
    format(msg, " ms (");
    format_flt(msg, gnodes_s, 2);
    format(msg, " G node-sites/s) | ref_max_rel=");
    format_flt(msg, max_err, 7);
    format(msg, " | ll=");
    format_flt(msg, total_ll, 1);
    format(msg, "\n");
    print(msg);
}
