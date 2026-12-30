// Long-Read Affine-Gap Wavefront Alignment (WFA2) & Minimap2 Anchor Chaining DP
// in 100% pure Goose (0 externs).
//
// Two core long-read genomics engines (PacBio HiFi / Oxford Nanopore):
//   1. WFA2 exact affine-gap alignment (x=4, o=6, e=2) with 16-diagonal AVX-512
//      wavefront next-step updates and 64-bit word-parallel `ctz` LCP extension.
//   2. Minimap2-style anchor chaining DP with 16-predecessor AVX-512 `simd for l in 16`
//      candidate scoring across a 64-anchor lookback window.
//
// Usage:
//   wfa_align            (smoke check + exact Gotoh affine-gap reference check)
//   wfa_align --bench    (multi-core long-read WFA2 + anchor chaining benchmark)

import std;
import os;
import binary;
import wfa_core;

const PEN_X: i64 = 4;   // mismatch
const PEN_O: i64 = 6;   // gap open
const PEN_E: i64 = 2;   // gap extend
const WFA_NEG: i32 = -1_000_000;

// Exact scalar Gotoh affine-gap DP reference for validating WFA2 score parity.
fn gotoh_ref(q: const u8[:], t: const u8[:]) -> i64 {
    let n = q.len;
    let m = t.len;
    let inf: i64 = 1_000_000_000;
    var M: i64[>..] = []; M.resize((n + 1) * (m + 1), inf);
    var I: i64[>..] = []; I.resize((n + 1) * (m + 1), inf);
    var D: i64[>..] = []; D.resize((n + 1) * (m + 1), inf);
    M[0] = 0;
    for j in 1..m + 1 { I[j] = PEN_O + j * PEN_E; M[j] = I[j]; }
    for i in 1..n + 1 { D[i * (m + 1)] = PEN_O + i * PEN_E; M[i * (m + 1)] = D[i * (m + 1)]; }
    for i in 1..n + 1 {
        for j in 1..m + 1 {
            let idx = i * (m + 1) + j;
            let up = (i - 1) * (m + 1) + j;
            let lf = i * (m + 1) + (j - 1);
            let dg = (i - 1) * (m + 1) + (j - 1);
            I[idx] = min(M[lf] + PEN_O + PEN_E, I[lf] + PEN_E);
            D[idx] = min(M[up] + PEN_O + PEN_E, D[up] + PEN_E);
            let sub = M[dg] + (if q[i - 1] == t[j - 1] { 0 } else { PEN_X });
            M[idx] = min(sub, min(I[idx], D[idx]));
        }
    }
    return M[n * (m + 1) + m];
}

// 64-bit word-parallel Longest Common Prefix extension (8 bases / cycle via `ctz`).
inline fn lcp_extend_u64(
    q: const u8[:],
    t: const u8[:],
    h_in: i64,
    v_in: i64,
) -> i64
    requires h_in >= 0 && v_in >= 0 && h_in <= t.len && v_in <= q.len
{
    var h = h_in;
    var v = v_in;
    while h + 8 <= t.len && v + 8 <= q.len {
        let wq, _ = binary::read_u64le(q, v);
        let wt, _ = binary::read_u64le(t, h);
        let diff = wq ^ wt;
        if diff != 0 {
            let adv = ctz(diff) >> 3;
            return h + adv;
        }
        h += 8;
        v += 8;
    }
    while h < t.len && v < q.len && t[h] == q[v] {
        h += 1;
        v += 1;
    }
    return h;
}

// Branchless 16-diagonal AVX-512 affine-gap wavefront update (`checkfree`, 0 gathers).
// Calls verified `wfa_next_i`, `wfa_next_d`, `wfa_next_m` directly inside `simd for l in 16`.
checkfree inline fn wfa_update_block16(
    m_x: const i32[:],
    m_o: const i32[:],
    i_e: const i32[:],
    d_e: const i32[:],
    i_out: i32[:],
    d_out: i32[:],
    m_out: i32[:],
)
    requires m_x.len >= 18 && m_o.len >= 18 && i_e.len >= 18 && d_e.len >= 18
        && i_out.len >= 16 && d_out.len >= 16 && m_out.len >= 16
{
    var iv16: i32[16] = [WFA_NEG; 16];
    var dv16: i32[16] = [WFA_NEG; 16];
    var mv16: i32[16] = [WFA_NEG; 16];
    simd for l in 16 {
        let iv = wfa_next_i(m_o[l], i_e[l]);
        let dv = wfa_next_d(m_o[l + 2], d_e[l + 2]);
        let mv = wfa_next_m(m_x[l + 1], iv, dv);
        iv16[l] = iv;
        dv16[l] = dv;
        mv16[l] = mv;
    }
    for l in 0..16 {
        i_out[l] = iv16[l];
        d_out[l] = dv16[l];
        m_out[l] = mv16[l];
    }
}

// Exact WFA2 affine-gap alignment returning the optimal penalty score `s`.
// Uses an 8-slot even-score ring buffer (gcd(4,6,2)=2 -> step s += 2),
// sentinel-padded [lo_k..hi_k] slices for branchless 16-diagonal AVX-512
// updates, and 64-bit word-parallel `ctz` LCP extension.
fn wfa2_align_score(
    q: const u8[:],
    t: const u8[:],
    max_s: i64,
    M: distinct i32[:],
    I: distinct i32[:],
    D: distinct i32[:],
    neg_slot: distinct const i32[:],
    dirty_lo: i64&,
    dirty_hi: i64&,
) -> i64 {
    let n = t.len;
    let m = q.len;
    let target_k = n - m;
    let half: i64 = 64;
    let stride: i64 = 128; // diagonals [-64, +63]

    // 8 ring slots for even scores s = 2*idx (slot = (s >> 1) & 7).
    var s_lo: i64[8] = [1; 8];
    var s_hi: i64[8] = [-1; 8];

    // Clear only the diagonal range touched by the previous read across the 8 slots.
    let cl_lo = dirty_lo;
    let cl_hi = dirty_hi;
    if cl_lo < cl_hi {
        for sl in 0..8 {
            let base = sl * stride;
            for z in cl_lo..cl_hi {
                M[base + z] = WFA_NEG;
                I[base + z] = WFA_NEG;
                D[base + z] = WFA_NEG;
            }
        }
    }
    var min_written: i64 = half;
    var max_written: i64 = half + 1;

    let h0 = lcp_extend_u64(q, t, 0, 0);
    M[half] = h0 as! i32;
    s_lo[0] = 0;
    s_hi[0] = 0;
    if target_k == 0 && h0 >= n {
        dirty_lo = min_written;
        dirty_hi = max_written;
        return 0;
    }

    var s: i64 = 2;
    while s <= max_s {
        let cur_slot = (s >> 1) & 7;
        let cur = cur_slot * stride;
        let sx_slot = ((s - PEN_X) >> 1) & 7;
        let so_slot = ((s - PEN_O - PEN_E) >> 1) & 7;
        let se_slot = ((s - PEN_E) >> 1) & 7;

        let has_x = s >= PEN_X && s_lo[sx_slot] <= s_hi[sx_slot];
        let has_o = s >= PEN_O + PEN_E && s_lo[so_slot] <= s_hi[so_slot];
        let has_e = s >= PEN_O + 2 * PEN_E && s_lo[se_slot] <= s_hi[se_slot];

        if !(has_x || has_o || has_e) {
            s_lo[cur_slot] = 1;
            s_hi[cur_slot] = -1;
            s += 2;
            continue;
        }

        var next_lo: i64 = 64;
        var next_hi: i64 = -64;
        if has_x {
            if s_lo[sx_slot] < next_lo { next_lo = s_lo[sx_slot]; }
            if s_hi[sx_slot] > next_hi { next_hi = s_hi[sx_slot]; }
        }
        if has_o {
            if s_lo[so_slot] - 1 < next_lo { next_lo = s_lo[so_slot] - 1; }
            if s_hi[so_slot] + 1 > next_hi { next_hi = s_hi[so_slot] + 1; }
        }
        if has_e {
            if s_lo[se_slot] - 1 < next_lo { next_lo = s_lo[se_slot] - 1; }
            if s_hi[se_slot] + 1 > next_hi { next_hi = s_hi[se_slot] + 1; }
        }
        let lo_k = max(next_lo, -half + 4);
        let hi_k = min(next_hi, half - 20);
        s_lo[cur_slot] = lo_k;
        s_hi[cur_slot] = hi_k;

        let k_start = half + lo_k;
        let k_end = half + hi_k + 1;
        if k_start < min_written { min_written = k_start; }
        if k_end > max_written { max_written = k_end; }

        // Clear 4 left sentinels for current slot (covers max widening across 8 score steps)
        for z in k_start - 4 .. k_start {
            M[cur + z] = WFA_NEG;
            I[cur + z] = WFA_NEG;
            D[cur + z] = WFA_NEG;
        }

        // Point inactive parent slots to the all-WFA_NEG read-only slice
        let m_x_base = if has_x { M[sx_slot * stride .. (sx_slot + 1) * stride] } else { neg_slot };
        let m_o_base = if has_o { M[so_slot * stride .. (so_slot + 1) * stride] } else { neg_slot };
        let i_e_base = if has_e { I[se_slot * stride .. (se_slot + 1) * stride] } else { neg_slot };
        let d_e_base = if has_e { D[se_slot * stride .. (se_slot + 1) * stride] } else { neg_slot };

        // Always vectorize in 16-diagonal AVX-512 chunks (zero scalar tail!)
        var k = k_start;
        while k < k_end {
            wfa_update_block16(
                m_x_base[k - 1 .. k + 17],
                m_o_base[k - 1 .. k + 17],
                i_e_base[k - 1 .. k + 17],
                d_e_base[k - 1 .. k + 17],
                I[cur + k .. cur + k + 16],
                D[cur + k .. cur + k + 16],
                M[cur + k .. cur + k + 16],
            );
            k += 16;
        }
        // Clear any overshoot past k_end + 4 right sentinels so future slots read clean WFA_NEG
        let clear_hi = max(k, k_end + 4);
        for z in k_end .. clear_hi {
            M[cur + z] = WFA_NEG;
            I[cur + z] = WFA_NEG;
            D[cur + z] = WFA_NEG;
        }

        // LCP extension along active diagonals
        for dk in k_start..k_end {
            let h = M[cur + dk] as i64;
            if h >= 0 {
                let diag = dk - half;
                let v = h - diag;
                if v >= 0 && v <= m && h <= n {
                    let h2 = lcp_extend_u64(q, t, h, v);
                    M[cur + dk] = h2 as! i32;
                    if diag == target_k && h2 >= n {
                        dirty_lo = min_written;
                        dirty_hi = max_written;
                        return s;
                    }
                }
            }
        }
        s += 2;
    }
    dirty_lo = min_written;
    dirty_hi = max_written;
    return max_s;
}

// 16-predecessor AVX-512 Minimap2-style anchor chaining DP over `n` sorted anchors
// with a 64-anchor lookback window (4 x 16-wide SIMD blocks per anchor).
fn chain_anchors_avx512(
    aq: const i32[:],
    ar: const i32[:],
    aw: const i32[:],
    f_out: i32[:],
) -> i64 {
    let n = aq.len;
    var best_overall: i64 = 0;
    for i in 0..n {
        let qi = aq[i];
        let ri = ar[i];
        let wi = aw[i];
        var best: i32 = wi;

        let j_start = if i > 64 { i - 64 } else { 0 };
        var j = j_start;
        while j + 16 <= i {
            var cand: i32[16] = [-1_000_000; 16];
            simd for l in 16 {
                let idx = j + l;
                let dq = qi - aq[idx];
                let dr = ri - ar[idx];
                if dq > 0 && dr > 0 && dq < 5000 && dr < 5000 {
                    let span = if dq <= dr { dq } else { dr };
                    let alpha = if span <= wi { span } else { wi };
                    let dd = if dq >= dr { dq - dr } else { dr - dq };
                    let pen = (dd >> 4) + (if dd > 0 { 2 } else { 0 });
                    cand[l] = f_out[idx] + alpha - pen;
                }
            }
            for l in 0..16 {
                if cand[l] > best { best = cand[l]; }
            }
            j += 16;
        }
        while j < i {
            let dq = qi - aq[j];
            let dr = ri - ar[j];
            if dq > 0 && dr > 0 && dq < 5000 && dr < 5000 {
                let span = if dq <= dr { dq } else { dr };
                let alpha = if span <= wi { span } else { wi };
                let dd = if dq >= dr { dq - dr } else { dr - dq };
                let pen = (dd >> 4) + (if dd > 0 { 2 } else { 0 });
                let sc = f_out[j] + alpha - pen;
                if sc > best { best = sc; }
            }
            j += 1;
        }
        f_out[i] = best;
        if best > best_overall { best_overall = best; }
    }
    return best_overall;
}

fn verify_kernels() {
    if wfa_next_i(10, 12) != 13 { exit(1); }
    if wfa_next_d(10, 12) != 12 { exit(2); }
    if wfa_next_m(10, 12, 9) != 12 { exit(3); }
    if chain_alpha(15, 20, 19) != 15 { exit(4); }
    if chain_gap_diff(25, 10) != 15 || chain_gap_diff(10, 25) != 15 { exit(5); }
    if chain_step_score(100, 15, 20, 19, 3) != 112 { exit(6); }
    let a16: i32[16] = [10; 16];
    let b16: i32[16] = [12; 16];
    let c16: i32[16] = [9; 16];
    let m16 = wfa_next_m16(a16, b16, c16);
    if m16[0] != 12 || m16[15] != 12 { exit(7); }
    let al16 = chain_alpha16(a16, b16, c16);
    if al16[0] != 9 || al16[15] != 9 { exit(8); }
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
    let read_len: i64 = 1024;
    let n_reads: i64 = if bench { 32_768 } else { 512 };
    let n_anchors_per_read: i64 = 512;
    let n_chain_reads: i64 = if bench { 16_384 } else { 256 };

    // Build deterministic 1024-bp long-read pairs (~1.5% divergence: SNPs + small indels).
    let bases: u8[4] = ['A', 'C', 'G', 'T'];
    let tile_reads: i64 = min(n_reads, 256);
    var q_buf: u8[>..] = []; q_buf.resize(tile_reads * read_len, 'A');
    var t_buf: u8[>..] = []; t_buf.resize(tile_reads * read_len, 'A');

    var seed: u64 = 0x5746_4132_2026_0001;
    for r in 0..tile_reads {
        let base = r * read_len;
        for i in 0..read_len {
            let b = bases[(next_u64(seed) & 3) as i64];
            q_buf[base + i] = b;
            t_buf[base + i] = b;
        }
        // Inject 12 SNPs and 2 1-bp indels (1 deletion at pos 80, 1 insertion at pos 160)
        // so both WFA2 and Gotoh reference exercise affine-gap indels and off-diagonal waves.
        for k in 80..read_len - 1 { t_buf[base + k] = t_buf[base + k + 1]; }
        t_buf[base + read_len - 1] = 'C';
        var k_ins = read_len - 1;
        while k_ins > 160 {
            t_buf[base + k_ins] = t_buf[base + k_ins - 1];
            k_ins -= 1;
        }
        t_buf[base + 160] = 'T';
        for _ in 0..12 {
            let pos = (next_u64(seed) % (read_len as u64)) as i64;
            let cur = t_buf[base + pos];
            t_buf[base + pos] = if cur == 'A' { 'G' } else { 'A' };
        }
    }

    // Validate exact WFA2 score against O(n^2) Gotoh affine-gap DP on first 8 reads (256-bp prefix).
    var neg_slot: i32[>..] = []; neg_slot.resize(128, WFA_NEG);
    var ref_M: i32[>..] = []; ref_M.resize(1024, WFA_NEG);
    var ref_I: i32[>..] = []; ref_I.resize(1024, WFA_NEG);
    var ref_D: i32[>..] = []; ref_D.resize(1024, WFA_NEG);
    var ref_dlo: i64 = 0;
    var ref_dhi: i64 = 0;
    for r in 0..8 {
        let base = r * read_len;
        let qsub = q_buf[base..base + 256];
        let tsub = t_buf[base..base + 256];
        let s_wfa = wfa2_align_score(qsub, tsub, 200, ref_M, ref_I, ref_D, neg_slot, ref_dlo, ref_dhi);
        let s_got = gotoh_ref(qsub, tsub);
        if s_wfa != s_got { exit(10); }
    }

    // Build deterministic anchor tiles for Minimap2 chaining DP.
    let tile_chains: i64 = min(n_chain_reads, 64);
    var aq_buf: i32[>..] = []; aq_buf.resize(tile_chains * n_anchors_per_read, 0);
    var ar_buf: i32[>..] = []; ar_buf.resize(tile_chains * n_anchors_per_read, 0);
    var aw_buf: i32[>..] = []; aw_buf.resize(tile_chains * n_anchors_per_read, 19);
    for c in 0..tile_chains {
        let base = c * n_anchors_per_read;
        var qpos: i32 = 20;
        var rpos: i32 = 20;
        for a in 0..n_anchors_per_read {
            qpos += 15 + ((next_u64(seed) & 31) as! i32);
            rpos += 15 + ((next_u64(seed) & 31) as! i32);
            aq_buf[base + a] = qpos;
            ar_buf[base + a] = rpos;
            aw_buf[base + a] = 15 + ((next_u64(seed) & 7) as! i32);
        }
    }

    let n_workers = min(hardware_threads(), 16);
    var w_wfa: i64[>..] = []; w_wfa.resize(n_workers, 0);
    var w_chn: i64[>..] = []; w_chn.resize(n_workers, 0);
    var w_M: i32[>..] = []; w_M.resize(n_workers * 1024, WFA_NEG);
    var w_I: i32[>..] = []; w_I.resize(n_workers * 1024, WFA_NEG);
    var w_D: i32[>..] = []; w_D.resize(n_workers * 1024, WFA_NEG);

    // 1. WFA2 affine-gap long-read benchmark
    let t0 = clock();
    par for w in n_workers {
        let r0 = (w * n_reads) / n_workers;
        let r1 = ((w + 1) * n_reads) / n_workers;
        let my_M = w_M.chunk(w, n_workers);
        let my_I = w_I.chunk(w, n_workers);
        let my_D = w_D.chunk(w, n_workers);
        var ssum: i64 = 0;
        var dlo: i64 = 0;
        var dhi: i64 = 0;
        for r in r0..r1 {
            let base = (r % tile_reads) * read_len;
            ssum += wfa2_align_score(q_buf[base..base + read_len], t_buf[base..base + read_len], 200, my_M, my_I, my_D, neg_slot, dlo, dhi);
        }
        w_wfa[w] = ssum;
    }
    let dt_wfa = clock() - t0;

    // 2. Minimap2 anchor chaining benchmark
    let t1 = clock();
    par for w in n_workers {
        let c0 = (w * n_chain_reads) / n_workers;
        let c1 = ((w + 1) * n_chain_reads) / n_workers;
        var f_loc: i32[512] = [0; 512];
        var csum: i64 = 0;
        for c in c0..c1 {
            let base = (c % tile_chains) * n_anchors_per_read;
            csum += chain_anchors_avx512(
                aq_buf[base..base + n_anchors_per_read],
                ar_buf[base..base + n_anchors_per_read],
                aw_buf[base..base + n_anchors_per_read],
                f_loc,
            );
        }
        w_chn[w] = csum;
    }
    let dt_chn = clock() - t1;

    var wfa_sum: i64 = 0;
    var chn_sum: i64 = 0;
    for w in 0..n_workers { wfa_sum += w_wfa[w]; chn_sum += w_chn[w]; }

    let wfa_kreads_s = n_reads / dt_wfa / 1.0e3;
    let chn_manchors_s = (n_chain_reads * n_anchors_per_read) / dt_chn / 1.0e6;

    var msg: u8[>..] = [];
    format(msg, "wfa_align ok | wfa2: ", n_reads, "x", read_len, "bp in ");
    format_flt(msg, dt_wfa * 1000.0, 2);
    format(msg, " ms (");
    format_flt(msg, wfa_kreads_s, 1);
    format(msg, " K reads/s) | chain: ", n_chain_reads, "x", n_anchors_per_read, " in ");
    format_flt(msg, dt_chn * 1000.0, 2);
    format(msg, " ms (");
    format_flt(msg, chn_manchors_s, 1);
    format(msg, " M anchors/s) | wfa_sum=", wfa_sum, " chn_sum=", chn_sum, "\n");
    print(msg);
}
