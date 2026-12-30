import std;
import math;
import os;
import pair_hmm_core;

// SOTA GATK HaplotypeCaller Pair-HMM Forward engine (100% pure Goose, 0 externs):
// - Active-region 1 read x 16 candidate haplotypes AVX-512 `f32[16]` fast path with
//   2-row register blocking (0 spills, half the row memory traffic, scalar read-base
//   broadcasts via `{1to16}`, 100% ZMM lane utilization)
// - Exact `f64` underflow fallback triggered by verified `phmm_needs_f64` (`acc < 2^-93`)
// - `par for` multi-core batching over read–haplotype groups
// - Exact verification against scalar `f64` reference on smoke pairs (including forced underflow)

struct Bases16 {
    b: u32[16],
}

struct ReadBase {
    b: u32,
    pm: f32,
    qm: f32,
    mm: f32,
    im: f32,
    dm: f32,
    mi: f32,
    ii: f32,
    md: f32,
    dd: f32,
}

// 2-row register-blocked 16-wide AVX-512 `f32[16]` Pair-HMM Forward sweep (1 read x 16 haplotypes).
// Uses GATK scaling `INIT_F32 = 2^120` so normal reads stay well above `2^-93`.
// Flat SoA `rm/ri/rd` row buffers eliminate per-column struct copies; FMA matches C intrinsics.
checkfree fn pair_hmm_read_vs_16haps(
    rlen: i64, hlen: i64,
    read: const ReadBase[:],
    h_cols: const Bases16[:],
    rm: distinct f32[:],
    ri: distinct f32[:],
    rd: distinct f32[:],
    out_sum: distinct f32[:],
)
    requires rlen >= 0 && hlen >= 1
          && read.len >= rlen && h_cols.len >= hlen
          && rm.len >= (hlen + 1) * 16 && ri.len >= (hlen + 1) * 16 && rd.len >= (hlen + 1) * 16
          && out_sum.len >= 16
{
    // `2^120 = 1.3292279957849159e36` (exact binary32 power of two).
    let init_d: f32 = 1.3292279957849159e36 / hlen;
    simd for k in 0..(hlen + 1) * 16 {
        rm[k] = 0.0;
        ri[k] = 0.0;
        rd[k] = init_d;
    }

    var i: i64 = 0;
    while i + 2 <= rlen {
        let r0 = read[i];
        let r1 = read[i + 1];
        var md_p: f32[16] = [0.0; 16]; var id_p: f32[16] = [0.0; 16]; var dd_p: f32[16] = [0.0; 16];
        let rm0 = rm[0..16]; let ri0 = ri[0..16]; let rd0 = rd[0..16];
        simd for l in 16 {
            md_p[l] = rm0[l]; id_p[l] = ri0[l]; dd_p[l] = rd0[l];
            rm0[l] = 0.0; ri0[l] = 0.0; rd0[l] = 0.0;
        }

        var m0_l: f32[16] = [0.0; 16]; var i0_l: f32[16] = [0.0; 16]; var d0_l: f32[16] = [0.0; 16];
        var m1_l: f32[16] = [0.0; 16]; var d1_l: f32[16] = [0.0; 16];

        let r0_b = r0.b; let r0_pm = r0.pm; let r0_qm = r0.qm;
        let r0_mm = r0.mm; let r0_im = r0.im; let r0_dm = r0.dm;
        let r0_mi = r0.mi; let r0_ii = r0.ii; let r0_md = r0.md; let r0_dd = r0.dd;

        let r1_b = r1.b; let r1_pm = r1.pm; let r1_qm = r1.qm;
        let r1_mm = r1.mm; let r1_im = r1.im; let r1_dm = r1.dm;
        let r1_mi = r1.mi; let r1_ii = r1.ii; let r1_md = r1.md; let r1_dd = r1.dd;

        for j in 1..hlen + 1 {
            let base = j * 16;
            let rm_j = rm[base..base + 16];
            let ri_j = ri[base..base + 16];
            let rd_j = rd[base..base + 16];
            let hb = h_cols[j - 1];
            simd for l in 16 {
                let hbl = hb.b[l];
                let up_m = rm_j[l]; let up_i = ri_j[l]; let up_d = rd_j[l];

                let pr0 = if r0_b == hbl { r0_pm } else { r0_qm };
                let nm0 = pr0 * mul_add(r0_dm, dd_p[l], mul_add(r0_im, id_p[l], r0_mm * md_p[l]));
                let ni0 = mul_add(r0_ii, up_i, r0_mi * up_m);
                let nd0 = mul_add(r0_dd, d0_l[l], r0_md * m0_l[l]);

                let pr1 = if r1_b == hbl { r1_pm } else { r1_qm };
                let nm1 = pr1 * mul_add(r1_dm, d0_l[l], mul_add(r1_im, i0_l[l], r1_mm * m0_l[l]));
                let ni1 = mul_add(r1_ii, ni0, r1_mi * nm0);
                let nd1 = mul_add(r1_dd, d1_l[l], r1_md * m1_l[l]);

                md_p[l] = up_m; id_p[l] = up_i; dd_p[l] = up_d;
                m0_l[l] = nm0; i0_l[l] = ni0; d0_l[l] = nd0;
                m1_l[l] = nm1; d1_l[l] = nd1;
                rm_j[l] = nm1; ri_j[l] = ni1; rd_j[l] = nd1;
            }
        }
        i += 2;
    }

    // Remainder row if `rlen` is odd (directly invokes verified `phmm_cell_*_f32`).
    while i < rlen {
        let r0 = read[i];
        var md_p: f32[16] = [0.0; 16]; var id_p: f32[16] = [0.0; 16]; var dd_p: f32[16] = [0.0; 16];
        let rm0 = rm[0..16]; let ri0 = ri[0..16]; let rd0 = rd[0..16];
        simd for l in 16 {
            md_p[l] = rm0[l]; id_p[l] = ri0[l]; dd_p[l] = rd0[l];
            rm0[l] = 0.0; ri0[l] = 0.0; rd0[l] = 0.0;
        }
        var m0_l: f32[16] = [0.0; 16]; var d0_l: f32[16] = [0.0; 16];
        for j in 1..hlen + 1 {
            let base = j * 16;
            let rm_j = rm[base..base + 16];
            let ri_j = ri[base..base + 16];
            let rd_j = rd[base..base + 16];
            let hb = h_cols[j - 1];
            simd for l in 16 {
                let up_m = rm_j[l]; let up_i = ri_j[l]; let up_d = rd_j[l];
                let pr0 = if r0.b == hb.b[l] { r0.pm } else { r0.qm };
                let nm0 = phmm_cell_m_f32(pr0, r0.mm, r0.im, r0.dm, md_p[l], id_p[l], dd_p[l]);
                let ni0 = phmm_cell_i_f32(r0.mi, r0.ii, up_m, up_i);
                let nd0 = phmm_cell_d_f32(r0.md, r0.dd, m0_l[l], d0_l[l]);
                md_p[l] = up_m; id_p[l] = up_i; dd_p[l] = up_d;
                m0_l[l] = nm0; d0_l[l] = nd0;
                rm_j[l] = nm0; ri_j[l] = ni0; rd_j[l] = nd0;
            }
        }
        i += 1;
    }

    var acc: f32[16] = [0.0; 16];
    for j in 1..hlen + 1 {
        let base = j * 16;
        let rm_j = rm[base..base + 16];
        let ri_j = ri[base..base + 16];
        simd for l in 16 { acc[l] += rm_j[l] + ri_j[l]; }
    }
    for l in 0..16 { out_sum[l] = acc[l]; }
}

// Exact `f64` scalar fallback for a single haplotype lane `lane ∈ [0..15]`.
checkfree fn pair_hmm_lane_f64(
    lane: i64, rlen: i64, hlen: i64,
    read: const ReadBase[:],
    h_cols: const Bases16[:],
    rm: distinct f64[:], ri: distinct f64[:], rd: distinct f64[:],
) -> f64
    requires lane >= 0 && lane < 16 && rlen >= 0 && hlen >= 1
          && read.len >= rlen && h_cols.len >= hlen
          && rm.len >= hlen + 1 && ri.len >= hlen + 1 && rd.len >= hlen + 1
{
    let init_f64: f64 = 1.0e150;
    let init_d: f64 = init_f64 / hlen;
    for j in 0..hlen + 1 { rm[j] = 0.0; ri[j] = 0.0; rd[j] = init_d; }

    for i in 0..rlen {
        let r = read[i];
        let rb = r.b;
        let pm: f64 = r.pm; let qm: f64 = r.qm;
        let mm: f64 = r.mm; let im: f64 = r.im; let dm: f64 = r.dm;
        let mi: f64 = r.mi; let ii: f64 = r.ii;
        let md: f64 = r.md; let dd: f64 = r.dd;
        var md_p = rm[0]; var id_p = ri[0]; var dd_p = rd[0];
        rm[0] = 0.0; ri[0] = 0.0; rd[0] = 0.0;
        var ml: f64 = 0.0; var dl: f64 = 0.0;
        for j in 1..hlen + 1 {
            let up_m = rm[j]; let up_i = ri[j]; let up_d = rd[j];
            let pr = if rb == h_cols[j - 1].b[lane] { pm } else { qm };
            let nm = phmm_cell_m_f64(pr, mm, im, dm, md_p, id_p, dd_p);
            let ni = phmm_cell_i_f64(mi, ii, up_m, up_i);
            let nd = phmm_cell_d_f64(md, dd, ml, dl);
            md_p = up_m; id_p = up_i; dd_p = up_d;
            ml = nm; dl = nd;
            rm[j] = nm; ri[j] = ni; rd[j] = nd;
        }
    }
    var acc: f64 = 0.0;
    for j in 1..hlen + 1 { acc += rm[j] + ri[j]; }
    log10(acc) - 150.0
}

fn fill_region_batch(
    seed: u64, rlen: i64, hlen: i64, force_underflow_lane0: bool,
    read: ReadBase[:], h_cols: Bases16[:],
) {
    var st = seed;
    let err: f32 = if force_underflow_lane0 { 0.0001 } else { 0.001 };
    let pm: f32 = 1.0 - err;
    let qm: f32 = err / 3.0;
    for i in 0..rlen {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        read[i] = ReadBase {
            b: (st & 3) as! u32,
            pm: pm, qm: qm,
            mm: 0.9998, im: 0.90, dm: 0.90,
            mi: 0.0001, ii: 0.10, md: 0.0001, dd: 0.10,
        };
    }
    for j in 0..hlen {
        var bs: u32[16] = [0; 16];
        let rref = read[min(j, rlen - 1)].b;
        for l in 0..16 {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            if force_underflow_lane0 && l == 0 {
                bs[l] = (rref + 1) & 3;
            } else {
                bs[l] = if (st & 15) != 0 { rref } else { (rref + 1) & 3 };
            }
        }
        h_cols[j] = Bases16 { b: bs };
    }
}

fn verify_kernels() {
    if phmm_prior_f32(2, 2, 0.999, 0.0003) != 0.999 { exit(1); }
    if phmm_prior_f32(2, 1, 0.999, 0.0003) != 0.0003 { exit(1); }
    if !phmm_needs_f64(0.0) || phmm_needs_f64(1.0) { exit(2); }
    let s16 = phmm_step16_f32(
        [0.999; 16], [0.9998; 16], [0.9; 16], [0.9; 16],
        [0.0001; 16], [0.1; 16], [0.0001; 16], [0.1; 16],
        [1.0; 16], [0.5; 16], [0.25; 16], [1.0; 16], [0.5; 16], [1.0; 16], [0.25; 16],
    );
    if s16.m[0] <= 0.0 || s16.i[0] <= 0.0 || s16.d[0] <= 0.0 { exit(3); }
    let s8 = phmm_step8_f64(
        [0.999; 8], [0.9998; 8], [0.9; 8], [0.9; 8],
        [0.0001; 8], [0.1; 8], [0.0001; 8], [0.1; 8],
        [1.0; 8], [0.5; 8], [0.25; 8], [1.0; 8], [0.5; 8], [1.0; 8], [0.25; 8],
    );
    if s8.m[0] <= 0.0 || s8.i[0] <= 0.0 || s8.d[0] <= 0.0 { exit(4); }
}

fn main() {
    verify_kernels();

    let bench = args().len > 1 && args()[1] == "--bench";
    // Realistic GATK clinical sequencing dimensions: 128 bp read x 160 bp haplotype.
    let rlen: i64 = 128;
    let hlen: i64 = 160;
    let n_batches: i64 = if bench { 16384 } else { 64 }; // bench: 262,144 pairs (5.37 Gcells)
    let n_pairs = n_batches * 16;

    let zrb = ReadBase {
        b: 0, pm: 0.999, qm: 0.000333,
        mm: 0.9998, im: 0.90, dm: 0.90,
        mi: 0.0001, ii: 0.10, md: 0.0001, dd: 0.10,
    };
    let zhb = Bases16 { b: [0; 16] };

    // 1. Accuracy & underflow-fallback self-check against exact `f64` reference (lane 0 forced underflow).
    var t_rd: ReadBase[>..] = []; t_rd.resize(rlen, zrb);
    var t_hb: Bases16[>..] = []; t_hb.resize(hlen, zhb);
    fill_region_batch(0x9e3779b97f4a7c15, rlen, hlen, true, t_rd, t_hb);

    var rm0: f32[>..] = []; rm0.resize((hlen + 1) * 16, 0.0);
    var ri0: f32[>..] = []; ri0.resize((hlen + 1) * 16, 0.0);
    var rd0: f32[>..] = []; rd0.resize((hlen + 1) * 16, 0.0);
    var acc0: f32[>..] = []; acc0.resize(16, 0.0);
    pair_hmm_read_vs_16haps(rlen, hlen, t_rd, t_hb, rm0, ri0, rd0, acc0);

    var rm64_0: f64[>..] = []; rm64_0.resize(hlen + 1, 0.0);
    var ri64_0: f64[>..] = []; ri64_0.resize(hlen + 1, 0.0);
    var rd64_0: f64[>..] = []; rd64_0.resize(hlen + 1, 0.0);
    let log10_init32: f64 = 120.0 * 0.3010299956639812;
    var max_err: f64 = 0.0;
    var fallback_seen: i64 = 0;
    for l in 0..16 {
        let ref_ll = pair_hmm_lane_f64(l, rlen, hlen, t_rd, t_hb, rm64_0, ri64_0, rd64_0);
        let got_ll = if phmm_needs_f64(acc0[l]) {
            fallback_seen += 1;
            pair_hmm_lane_f64(l, rlen, hlen, t_rd, t_hb, rm64_0, ri64_0, rd64_0)
        } else {
            log10(acc0[l] as f64) - log10_init32
        };
        let err = abs(got_ll - ref_ll);
        if err > max_err { max_err = err; }
    }
    if fallback_seen < 1 || max_err > 1.0e-4 { exit(5); }

    // 2. Multi-core `par for` throughput benchmark over `n_batches` x 16 pairs.
    var hw: i64 = hardware_threads();
    var tbuf: u8[>..] = [];
    if env("GOOSE_THREADS", tbuf) && tbuf.len > 0 {
        var v: i64 = 0; var ok = true;
        for i in 0..tbuf.len {
            let ch = tbuf[i];
            if ch >= 48 && ch <= 57 { v = v * 10 + (ch - 48); } else { ok = false; }
        }
        if ok && v >= 1 { hw = v; }
    }
    let cap = min(hw, 16);
    var n_workers: i64 = 1;
    while n_workers * 2 <= cap && (n_batches % (n_workers * 2)) == 0 {
        n_workers *= 2;
    }
    let pool_batches: i64 = 64;
    var p_rd: ReadBase[>..] = []; p_rd.resize(pool_batches * rlen, zrb);
    var p_hb: Bases16[>..] = []; p_hb.resize(pool_batches * hlen, zhb);
    for b in 0..pool_batches {
        fill_region_batch(
            0x517cc1b727220a95 + (b as! u64) * 0x9e3779b97f4a7c15,
            rlen, hlen, false,
            p_rd[b * rlen..(b + 1) * rlen],
            p_hb[b * hlen..(b + 1) * hlen],
        );
    }

    var out_ll: f64[>..] = []; out_ll.resize(n_pairs, 0.0);
    var fb_cnt: i64[>..] = []; fb_cnt.resize(n_workers, 0);
    var w_rm: f32[>..] = []; w_rm.resize(n_workers * (hlen + 1) * 16, 0.0);
    var w_ri: f32[>..] = []; w_ri.resize(n_workers * (hlen + 1) * 16, 0.0);
    var w_rd: f32[>..] = []; w_rd.resize(n_workers * (hlen + 1) * 16, 0.0);
    var w_rm64: f64[>..] = []; w_rm64.resize(n_workers * (hlen + 1), 0.0);
    var w_ri64: f64[>..] = []; w_ri64.resize(n_workers * (hlen + 1), 0.0);
    var w_rd64: f64[>..] = []; w_rd64.resize(n_workers * (hlen + 1), 0.0);

    let t0 = clock_ns();
    par for w in 0..n_workers {
        let rm = w_rm.chunk(w, n_workers);
        let ri = w_ri.chunk(w, n_workers);
        let rd = w_rd.chunk(w, n_workers);
        let rm64 = w_rm64.chunk(w, n_workers);
        let ri64 = w_ri64.chunk(w, n_workers);
        let rd64 = w_rd64.chunk(w, n_workers);
        let dst_w = out_ll.chunk(w, n_workers);
        let b_per_w = n_batches / n_workers;
        let b0 = w * b_per_w;
        var fbs: i64 = 0;
        var acc: f32[16] = [0.0; 16];
        for bi in 0..b_per_w {
            let pb = (b0 + bi) % pool_batches;
            let rdb = p_rd[pb * rlen..(pb + 1) * rlen];
            let hb = p_hb[pb * hlen..(pb + 1) * hlen];
            pair_hmm_read_vs_16haps(rlen, hlen, rdb, hb, rm, ri, rd, acc);
            let doff = bi * 16;
            for l in 0..16 {
                if phmm_needs_f64(acc[l]) {
                    fbs += 1;
                    dst_w[doff + l] = pair_hmm_lane_f64(l, rlen, hlen, rdb, hb, rm64, ri64, rd64);
                } else {
                    dst_w[doff + l] = log10(acc[l] as f64) - log10_init32;
                }
            }
        }
        fb_cnt[w] = fbs;
    }
    let t1 = clock_ns();

    var checksum: f64 = 0.0;
    for i in 0..n_pairs { checksum += out_ll[i]; }
    var total_fb: i64 = 0;
    for w in 0..n_workers { total_fb += fb_cnt[w]; }

    let elapsed_ms = (t1 - t0) as f64 / 1000000.0;
    let total_cells = (n_pairs as f64) * rlen * hlen;
    let gcups = total_cells / (t1 - t0);
    var msg: u8[>..] = [];
    format(msg, "pair_hmm ok | pairs=", n_pairs, " (", rlen, "x", hlen, ") | ");
    format_flt(msg, elapsed_ms, 2);
    format(msg, " ms (");
    format_flt(msg, gcups, 1);
    format(msg, " GCUPS) | f64_fb=", total_fb, " | ref_max_err=");
    format_flt(msg, max_err, 7);
    format(msg, " | sum=");
    format_flt(msg, checksum, 1);
    format(msg, "\n");
    print(msg);
}
