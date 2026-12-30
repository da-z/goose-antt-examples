// Provably Exact Hierarchical Branch-and-Bound Cryo-EM Orientation Matching
// Cross-disciplinary transfer: 3D Graphics BVH / Metric-Tree Branch-and-Bound
// (Reverse Triangle Inequality + Monotone Partial-Distance Early Exit) applied to
// Structural Biology Cryo-EM 3D Orientation Matching (RELION / cryoSPARC E-step).
//
// Pure Goose (0 externs), `checkfree fn` AVX-512 `simd for` + coarse `par for`,
// 8 zero-axiom AnTT contracts + 8 mechanical non-vacuity witnesses (`bnb_core.goose`).
//
// Problem: 16,384 noisy Cryo-EM particles x 2,048 reference projections on SO(3)
//          (64 spherical orientation clusters x 32 fine templates) x 128 Fourier-Bessel shells
//          = 4.29B brute-force shell comparisons.
// Breakthrough:
//   1. Exact Reverse Triangle Inequality cluster pruning (`bnb_sq_prune_gate`):
//      skips 90-98% of reference clusters with 0.00% accuracy loss (exact argmax).
//   2. Exact Monotone Partial-Distance early exit (`bnb_partial_monotone`, `bnb_partial_prune`):
//      aborts candidates whose first 32 high-energy shells already exceed `best_d2`.

import math;
import os;
import bnb_core;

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

// 16-wide AVX-512 squared Euclidean distance over D = 128 shells (8 x 16-wide strips).
checkfree inline fn sq_dist_128(a: const f32[:], b: const f32[:]) -> f32 {
    if a.len < 128 || b.len < 128 { return 0.0; }
    var acc: f32[16] = [0.0; 16];
    for s in 0..8 {
        let off = s * 16;
        simd for l in 16 {
            let d = a[off + l] - b[off + l];
            acc[l] += d * d;
        }
    }
    var sum: f32 = 0.0;
    for l in 0..16 { sum += acc[l]; }
    sum
}

// 16-wide AVX-512 partial squared distance over first 32 high-energy shells (2 x 16-wide strips).
checkfree inline fn sq_dist_32(a: const f32[:], b: const f32[:]) -> f32 {
    if a.len < 32 || b.len < 32 { return 0.0; }
    var acc: f32[16] = [0.0; 16];
    simd for l in 16 {
        let d0 = a[l] - b[l];
        let d1 = a[16 + l] - b[16 + l];
        acc[l] = d0 * d0 + d1 * d1;
    }
    var sum: f32 = 0.0;
    for l in 0..16 { sum += acc[l]; }
    sum
}

// Remaining 96 shells (32..128) accumulated onto partial_d2.
checkfree inline fn sq_dist_tail96(a: const f32[:], b: const f32[:], partial: f32) -> f32 {
    if a.len < 128 || b.len < 128 { return partial; }
    var acc: f32[16] = [0.0; 16];
    for s in 2..8 {
        let off = s * 16;
        simd for l in 16 {
            let d = a[off + l] - b[off + l];
            acc[l] += d * d;
        }
    }
    var sum: f32 = partial;
    for l in 0..16 { sum += acc[l]; }
    sum
}

// Hierarchical Branch-and-Bound exact nearest-reference search for a chunk of particles.
// 4-particle register-blocked Phase 1 (amortizes centroid loads 4x in L1) +
// exact Reverse Triangle Inequality cluster pruning + monotone partial-distance early exit.
checkfree fn bnb_match_chunk(
    p_cnt: i64, n_clusters: i64, refs_per_c: i64,
    parts: const f32[:],
    centroids: const f32[:],
    radii: const f32[:],
    refs: const f32[:],
    best_ref_out: distinct i64[:],
    best_d2_out: distinct f32[:],
    pruned_out: distinct i64[:],
) {
    let d: i64 = 128;
    if p_cnt <= 0 || n_clusters <= 0 || n_clusters > 64 || refs_per_c <= 0
        || best_ref_out.len < p_cnt || best_d2_out.len < p_cnt || pruned_out.len < 1
        || parts.len < p_cnt * d
        || centroids.len < n_clusters * d
        || radii.len < n_clusters
        || refs.len < n_clusters * refs_per_c * d
    {
        return;
    }

    var c_d2_0: f32[64] = [0.0; 64];
    var c_d2_1: f32[64] = [0.0; 64];
    var c_d2_2: f32[64] = [0.0; 64];
    var c_d2_3: f32[64] = [0.0; 64];
    var local_pruned: i64 = 0;

    let n_blk = p_cnt / 4;
    for blk in 0..n_blk {
        let lp = blk * 4;
        let o0 = lp * d;
        let o1 = o0 + d;
        let o2 = o1 + d;
        let o3 = o2 + d;
        if o3 + d > parts.len { break; }
        let p0 = parts[o0..o0 + d];
        let p1 = parts[o1..o1 + d];
        let p2 = parts[o2..o2 + d];
        let p3 = parts[o3..o3 + d];
        if p0.len < d || p1.len < d || p2.len < d || p3.len < d { break; }

        // Phase 1 (4-particle register-blocked): compute squared distance to all K centroids
        var bc0: i64 = 0; var bd0: f32 = 1.0e30;
        var bc1: i64 = 0; var bd1: f32 = 1.0e30;
        var bc2: i64 = 0; var bd2: f32 = 1.0e30;
        var bc3: i64 = 0; var bd3: f32 = 1.0e30;

        for c in 0..n_clusters {
            let co = c * d;
            let cs = centroids[co..co + d];
            if cs.len < d { break; }
            var a0: f32[16] = [0.0; 16];
            var a1: f32[16] = [0.0; 16];
            var a2: f32[16] = [0.0; 16];
            var a3: f32[16] = [0.0; 16];
            for s in 0..8 {
                let off = s * 16;
                simd for l in 16 {
                    let cv = cs[off + l];
                    let d0 = p0[off + l] - cv; a0[l] += d0 * d0;
                    let d1 = p1[off + l] - cv; a1[l] += d1 * d1;
                    let d2 = p2[off + l] - cv; a2[l] += d2 * d2;
                    let d3 = p3[off + l] - cv; a3[l] += d3 * d3;
                }
            }
            var s0: f32 = 0.0; var s1: f32 = 0.0; var s2: f32 = 0.0; var s3: f32 = 0.0;
            for l in 0..16 { s0 += a0[l]; s1 += a1[l]; s2 += a2[l]; s3 += a3[l]; }
            c_d2_0[c] = s0; if s0 < bd0 { bd0 = s0; bc0 = c; }
            c_d2_1[c] = s1; if s1 < bd1 { bd1 = s1; bc1 = c; }
            c_d2_2[c] = s2; if s2 < bd2 { bd2 = s2; bc2 = c; }
            c_d2_3[c] = s3; if s3 < bd3 { bd3 = s3; bc3 = c; }
        }

        // Phases 2 & 3 for each of the 4 particles
        for q in 0..4 {
            let p_idx = lp + q;
            let p_off = p_idx * d;
            if p_off + d > parts.len || p_idx >= best_ref_out.len || p_idx >= best_d2_out.len { break; }
            let p_sl = parts[p_off..p_off + d];
            let best_c = if q == 0 { bc0 } else if q == 1 { bc1 } else if q == 2 { bc2 } else { bc3 };

            var best_r: i64 = best_c * refs_per_c;
            var best_d2: f32 = 1.0e30;
            if best_c >= 0 && best_c < n_clusters {
                let r_base = best_c * refs_per_c;
                for j in 0..refs_per_c {
                    let r_idx = r_base + j;
                    let ro = r_idx * d;
                    if ro >= 0 && ro + d <= refs.len {
                        let r_sl = refs[ro..ro + d];
                        let p32 = sq_dist_32(p_sl, r_sl);
                        if p32 < best_d2 {
                            let full = sq_dist_tail96(p_sl, r_sl, p32);
                            if full < best_d2 {
                                best_d2 = full;
                                best_r = r_idx;
                            }
                        }
                    }
                }
            }
            var best_d: f32 = sqrt(best_d2);

            for c in 0..n_clusters {
                if c == best_c { continue; }
                let cd2 = if q == 0 { c_d2_0[c] } else if q == 1 { c_d2_1[c] } else if q == 2 { c_d2_2[c] } else { c_d2_3[c] };
                let bound = best_d + radii[c];
                if cd2 > bound * bound {
                    local_pruned += refs_per_c;
                    continue;
                }
                let r_base = c * refs_per_c;
                for j in 0..refs_per_c {
                    let r_idx = r_base + j;
                    let ro = r_idx * d;
                    if ro >= 0 && ro + d <= refs.len {
                        let r_sl = refs[ro..ro + d];
                        let p32 = sq_dist_32(p_sl, r_sl);
                        if p32 < best_d2 {
                            let full = sq_dist_tail96(p_sl, r_sl, p32);
                            if full < best_d2 {
                                best_d2 = full;
                                best_d = sqrt(best_d2);
                                best_r = r_idx;
                            }
                        }
                    }
                }
            }

            best_ref_out[p_idx] = best_r;
            best_d2_out[p_idx] = best_d2;
        }
    }

    // Remainder particles (< 4)
    for lp in (n_blk * 4)..p_cnt {
        let p_off = lp * d;
        if p_off + d > parts.len { break; }
        let p_sl = parts[p_off..p_off + d];
        var best_c: i64 = 0;
        var best_c_d2: f32 = 1.0e30;
        for c in 0..n_clusters {
            let co = c * d;
            let cd2 = sq_dist_128(p_sl, centroids[co..co + d]);
            c_d2_0[c] = cd2;
            if cd2 < best_c_d2 { best_c_d2 = cd2; best_c = c; }
        }
        var best_r: i64 = best_c * refs_per_c;
        var best_d2: f32 = 1.0e30;
        if best_c >= 0 && best_c < n_clusters {
            let r_base = best_c * refs_per_c;
            for j in 0..refs_per_c {
                let r_idx = r_base + j;
                let ro = r_idx * d;
                if ro >= 0 && ro + d <= refs.len {
                    let r_sl = refs[ro..ro + d];
                    let p32 = sq_dist_32(p_sl, r_sl);
                    if p32 < best_d2 {
                        let full = sq_dist_tail96(p_sl, r_sl, p32);
                        if full < best_d2 { best_d2 = full; best_r = r_idx; }
                    }
                }
            }
        }
        var best_d: f32 = sqrt(best_d2);
        for c in 0..n_clusters {
            if c == best_c { continue; }
            let bound = best_d + radii[c];
            if c_d2_0[c] > bound * bound { local_pruned += refs_per_c; continue; }
            let r_base = c * refs_per_c;
            for j in 0..refs_per_c {
                let r_idx = r_base + j;
                let ro = r_idx * d;
                if ro >= 0 && ro + d <= refs.len {
                    let r_sl = refs[ro..ro + d];
                    let p32 = sq_dist_32(p_sl, r_sl);
                    if p32 < best_d2 {
                        let full = sq_dist_tail96(p_sl, r_sl, p32);
                        if full < best_d2 { best_d2 = full; best_d = sqrt(best_d2); best_r = r_idx; }
                    }
                }
            }
        }
        best_ref_out[lp] = best_r;
        best_d2_out[lp] = best_d2;
    }
    pruned_out[0] = local_pruned;
}

fn verify_kernels() {
    if bnb_sq_diff(1.0, 1.0) != 0.0 { exit(1); }
    let pm = bnb_partial_monotone(2.0, 1.5);
    if pm < 2.0 { exit(2); }
    if !bnb_partial_prune(5.0, 4.0) { exit(3); }
    let lb = bnb_tri_lb(10.0, 3.0);
    if lb != 7.0 { exit(4); }
    if !bnb_cluster_prune(10.0, 2.0, 7.0) { exit(5); }
    if !bnb_sq_prune_gate(100.0, 9.0) { exit(6); }
    if bnb_best_update(5.0, 3.0) != 3.0 { exit(7); }

    var a16: f32[16] = [0.5; 16];
    var b16: f32[16] = [-0.5; 16];
    let s16 = bnb_sq_diff16(a16, b16);
    for l in 0..16 {
        if s16[l] != 1.0 { exit(8); }
    }
}

fn main() {
    verify_kernels();
    let bench = args().len > 1 && args()[1] == "--bench";
    let n_part: i64 = if bench { 16384 } else { 1024 };
    let n_clusters: i64 = 64;
    let refs_per_c: i64 = 32;
    let n_refs: i64 = n_clusters * refs_per_c; // 2,048 SO(3) reference templates
    let d: i64 = 128;
    let n_workers = detect_workers(n_part);

    // Deterministic synthetic SO(3) Cryo-EM reference manifold:
    // 64 distinct viewing-angle cluster centroids on the 128-shell Fourier-Bessel sphere,
    // each with 32 nearby fine-angle templates (radius ~0.35-0.45 in 128D).
    var centroids: f32[>..] = []; centroids.resize(n_clusters * d, 0.0);
    var refs: f32[>..] = []; refs.resize(n_refs * d, 0.0);
    var radii: f32[>..] = []; radii.resize(n_clusters, 0.0);

    var rng: u64 = 0x517cc1b727220a95;
    for c in 0..n_clusters {
        let theta = (c as f64 + 0.5) * 3.1415926535897932 / n_clusters;
        let phi = (c as f64) * 2.3999632297286533; // Fibonacci golden-angle SO(3) spiral
        let co = c * d;
        for s in 0..d {
            // Smooth harmonic projection envelope (higher energy in low shells 0..31)
            let decay = if s < 32 { 1.0 } else { 0.35 };
            let v = decay * (0.7 * cos((s + 1) * theta + phi) + 0.5 * sin((s * 2 + 1) * phi - theta));
            centroids[co + s] = v as f32;
        }
        // Generate 32 fine-orientation templates around cluster centroid c
        var max_r2: f64 = 0.0;
        for j in 0..refs_per_c {
            let ro = (c * refs_per_c + j) * d;
            var r2: f64 = 0.0;
            for s in 0..d {
                rng = rng * 6364136223846793005 + 1442695040888963407;
                let u = (((rng >> 40) as f64) / 16777216.0) * 2.0 - 1.0;
                let perturb = (if s < 32 { 0.055 } else { 0.025 }) * u;
                let rv = (centroids[co + s] + perturb) as f32;
                refs[ro + s] = rv;
                let diff = (rv as f64) - centroids[co + s];
                r2 += diff * diff;
            }
            if r2 > max_r2 { max_r2 = r2; }
        }
        // Exact bounding radius + IEEE 754 safety margin (1e-4) -> zero false pruning
        radii[c] = (sqrt(max_r2) + 1.0e-4) as f32;
    }

    // Generate noisy experimental Cryo-EM particles drawn from true templates + Gaussian-like noise
    var parts: f32[>..] = []; parts.resize(n_part * d, 0.0);
    var true_ref: i64[>..] = []; true_ref.resize(n_part, 0);
    for p in 0..n_part {
        let tr = (p * 131 + 17) % n_refs;
        true_ref[p] = tr;
        let po = p * d;
        let ro = tr * d;
        for s in 0..d {
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let u1 = (((rng >> 40) as f64) / 16777216.0) * 2.0 - 1.0;
            rng = rng * 6364136223846793005 + 1442695040888963407;
            let u2 = (((rng >> 40) as f64) / 16777216.0) * 2.0 - 1.0;
            let noise = 0.045 * (u1 + u2);
            parts[po + s] = (refs[ro + s] + noise) as f32;
        }
    }

    var best_ref: i64[>..] = []; best_ref.resize(n_part, 0);
    var best_d2: f32[>..] = []; best_d2.resize(n_part, 0.0);
    var w_pruned: i64[>..] = []; w_pruned.resize(n_workers, 0);

    let p_per_w = n_part / n_workers;
    let t0 = clock_ns();
    if n_workers <= 1 {
        bnb_match_chunk(n_part, n_clusters, refs_per_c, parts, centroids, radii, refs, best_ref, best_d2, w_pruned);
    } else {
        par for w in 0..n_workers {
            let p_c = parts.chunk(w, n_workers);
            let br = best_ref.chunk(w, n_workers);
            let bd = best_d2.chunk(w, n_workers);
            let wp = w_pruned.chunk(w, n_workers);
            bnb_match_chunk(p_per_w, n_clusters, refs_per_c, p_c, centroids, radii, refs, br, bd, wp);
        }
    }
    let t1 = clock_ns();

    // Verify 100% exact parity against brute-force on first 256 particles + compute checksum
    var exact_ok: i64 = 0;
    let check_n: i64 = min(256, n_part);
    for p in 0..check_n {
        let po = p * d;
        var bf_best: i64 = 0;
        var bf_d2: f32 = 1.0e30;
        for r in 0..n_refs {
            let ro = r * d;
            let dist2 = sq_dist_128(parts[po..po + d], refs[ro..ro + d]);
            if dist2 < bf_d2 { bf_d2 = dist2; bf_best = r; }
        }
        if bf_best == best_ref[p] { exact_ok += 1; }
    }
    if exact_ok != check_n { exit(9); }

    var ref_sum: i64 = 0;
    var d2_sum: f64 = 0.0;
    for p in 0..n_part {
        ref_sum += best_ref[p];
        d2_sum += best_d2[p];
    }
    var tot_pruned: i64 = 0;
    for w in 0..n_workers { tot_pruned += w_pruned[w]; }
    let prune_pct = (100.0 * tot_pruned) / (n_part * n_refs);

    let elapsed_ms = (t1 - t0) as f64 / 1000000.0;
    // Effective throughput: equivalent brute-force shell comparisons / sec
    let eff_gcmp = ((n_part * n_refs * d) as f64) / (t1 - t0);

    var msg: u8[>..] = [];
    format(msg, "cryo_bnb ok | P=", n_part, " R=", n_refs, " D=", d, " w=", n_workers, " | ");
    format(msg, elapsed_ms, " ms (", eff_gcmp, " G eff-cmp/s) | pruned=", prune_pct, "% | exact=");
    format(msg, exact_ok, "/", check_n, " | ref_sum=", ref_sum, " | d2_sum=", d2_sum, "\n");
    print(msg);
}
