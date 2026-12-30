import std;
import os;
import dna_core;

// SOTA pure-Goose multi-core AVX-512 DNA aligner & GCUPS benchmark (0 externs):
// - 64-wide saturating `u8[64]` Smith-Waterman with 8-row register blocking, L1-pinned
//   per-worker row scratch, and verified `i16[32]` overflow fallback (`best >= 253`)
// - 8-wide AVX-512 Myers 64-bit bit-parallel edit distance (`u64[8]`, 2-stream interleaved =
//   16 alignments / 1,024 DP cells per step, register-resident 4-ZMM Peq masks, zero gathers)

fn sw_align_scalar(q: const u8[:], t: const u8[:], match_s: i16, mismatch_s: i16, gap: i16) -> i16 {
    let m = q.len;
    let n = t.len;
    var row: i16[>..] = [];
    row.resize(n + 1, 0);
    var best: i16 = 0;
    for i in 0..m {
        var diag: i16 = 0;
        var left: i16 = 0;
        let qb = q[i];
        for j in 0..n {
            let up = row[j + 1];
            let h = sw_cell_scalar(diag, up, left, qb, t[j], match_s, mismatch_s, gap);
            diag = up;
            left = h;
            row[j + 1] = h;
            if h > best { best = h; }
        }
    }
    best
}

// 32-wide i16 overflow-fallback Smith-Waterman using verified `sw_step32_i16` (zero-alloc).
checkfree fn sw_align_batch32_i16(
    q_soa: const i16[32][:],
    t_soa: const i16[32][:],
    row: i16[32][:],
    match_s: i16,
    mismatch_s: i16,
    gap: i16,
) -> i16[32] {
    var best: i16[32] = [0; 32];
    let n = t_soa.len;
    if q_soa.len != n || row.len <= n { return best; }
    let z32: i16[32] = [0; 32];
    for j in 0..n + 1 { row[j] = z32; }
    for i in 0..n {
        var diag: i16[32] = [0; 32];
        var left: i16[32] = [0; 32];
        let qv = q_soa[i];
        for j in 0..n {
            let up = row[j + 1];
            let h = sw_step32_i16(diag, up, left, qv, t_soa[j], match_s, mismatch_s, gap);
            diag = up;
            left = h;
            row[j + 1] = h;
            simd for l in 32 {
                best[l] = max(best[l], h[l]);
            }
        }
    }
    best
}

// 64-wide u8 8-row register-blocked Smith-Waterman using verified 7-insn `sw_step64_u8`.
// Any lane reaching `>= 255 - match_s` (= 253) flags potential u8 wrap for i16[32] fallback.
checkfree fn sw_align_batch64_u8(
    q_soa: const u8[64][:],
    t_soa: const u8[64][:],
    row: u8[64][:],
) -> u8[64] {
    var best: u8[64] = [0; 64];
    let n = t_soa.len;
    if row.len <= n || q_soa.len != n { return best; }
    let z: u8[64] = [0; 64];
    for j in 0..n + 1 { row[j] = z; }
    var i: i64 = 0;
    while i + 8 <= n {
        let q0 = q_soa[i];     let q1 = q_soa[i + 1]; let q2 = q_soa[i + 2]; let q3 = q_soa[i + 3];
        let q4 = q_soa[i + 4]; let q5 = q_soa[i + 5]; let q6 = q_soa[i + 6]; let q7 = q_soa[i + 7];
        var d0: u8[64] = [0; 64]; var d1: u8[64] = [0; 64]; var d2: u8[64] = [0; 64]; var d3: u8[64] = [0; 64];
        var d4: u8[64] = [0; 64]; var d5: u8[64] = [0; 64]; var d6: u8[64] = [0; 64]; var d7: u8[64] = [0; 64];
        var l0: u8[64] = [0; 64]; var l1: u8[64] = [0; 64]; var l2: u8[64] = [0; 64]; var l3: u8[64] = [0; 64];
        var l4: u8[64] = [0; 64]; var l5: u8[64] = [0; 64]; var l6: u8[64] = [0; 64]; var l7: u8[64] = [0; 64];
        for j in 0..n {
            let tv = t_soa[j];
            let u0 = row[j + 1];
            let h0 = sw_step64_u8(d0, u0, l0, q0, tv, 2, 1, 2); d0 = u0; l0 = h0;
            let h1 = sw_step64_u8(d1, h0, l1, q1, tv, 2, 1, 2); d1 = h0; l1 = h1;
            let h2 = sw_step64_u8(d2, h1, l2, q2, tv, 2, 1, 2); d2 = h1; l2 = h2;
            let h3 = sw_step64_u8(d3, h2, l3, q3, tv, 2, 1, 2); d3 = h2; l3 = h3;
            let h4 = sw_step64_u8(d4, h3, l4, q4, tv, 2, 1, 2); d4 = h3; l4 = h4;
            let h5 = sw_step64_u8(d5, h4, l5, q5, tv, 2, 1, 2); d5 = h4; l5 = h5;
            let h6 = sw_step64_u8(d6, h5, l6, q6, tv, 2, 1, 2); d6 = h5; l6 = h6;
            let h7 = sw_step64_u8(d7, h6, l7, q7, tv, 2, 1, 2); d7 = h6; l7 = h7;
            row[j + 1] = h7;
            simd for l in 64 {
                let m03 = max(max(h0[l], h1[l]), max(h2[l], h3[l]));
                let m47 = max(max(h4[l], h5[l]), max(h6[l], h7[l]));
                best[l] = max(best[l], max(m03, m47));
            }
        }
        i += 8;
    }
    while i < n {
        let q0 = q_soa[i];
        var d0: u8[64] = [0; 64];
        var l0: u8[64] = [0; 64];
        for j in 0..n {
            let u0 = row[j + 1];
            let h0 = sw_step64_u8(d0, u0, l0, q0, t_soa[j], 2, 1, 2);
            d0 = u0; l0 = h0;
            row[j + 1] = h0;
            simd for l in 64 { best[l] = max(best[l], h0[l]); }
        }
        i += 1;
    }
    best
}

// 2-stream interleaved 8-wide AVX-512 Myers 64-bit edit distance (16 alignments = 1,024 cells/step)
// using MSB-first sign-bit `myers_eq_select8` (`vpmovq2m` + `vpblendmq` + `vpaddq`) and fused `myers_advance8`.
checkfree fn myers_batch16(
    p0a: u64[8], p1a: u64[8], p2a: u64[8], p3a: u64[8],
    tb0a: const u64[8][:], tb1a: const u64[8][:],
    p0b: u64[8], p1b: u64[8], p2b: u64[8], p3b: u64[8],
    tb0b: const u64[8][:], tb1b: const u64[8][:],
) -> u64[8], u64[8]
    requires tb1a.len == tb0a.len && tb0b.len == tb0a.len && tb1b.len == tb0a.len
{
    var sta = MyersState8 { pv: [~0; 8], mv: [0; 8], score: [64; 8] };
    var stb = MyersState8 { pv: [~0; 8], mv: [0; 8], score: [64; 8] };
    let n_words = tb0a.len;
    for w in 0..n_words {
        var w0a = tb0a[w];
        var w1a = tb1a[w];
        var w0b = tb0b[w];
        var w1b = tb1b[w];
        for _ in 0..64 {
            let eqa = myers_eq_select8(p0a, p1a, p2a, p3a, w0a, w1a);
            let eqb = myers_eq_select8(p0b, p1b, p2b, p3b, w0b, w1b);
            simd for l in 8 {
                w0a[l] = w0a[l] + w0a[l];
                w1a[l] = w1a[l] + w1a[l];
                w0b[l] = w0b[l] + w0b[l];
                w1b[l] = w1b[l] + w1b[l];
            }
            sta = myers_advance8(sta, eqa);
            stb = myers_advance8(stb, eqb);
        }
    }
    return sta.score, stb.score;
}

// Scalar Myers 64-bit edit distance for arbitrary m <= 64 using verified `myers_step64`.
fn myers_edit_distance64(pat: const u8[:], txt: const u8[:]) -> i32 {
    let m = pat.len;
    if m == 0 { return txt.len as i32; }
    var peq: u64[4] = [0; 4];
    for i in 0..m {
        peq[pat[i] & 3] |= (1 as u64) << i;
    }
    var pv: u64 = ~0;
    var mv: u64 = 0;
    var score: i32 = m as i32;
    let last_bit: u64 = (1 as u64) << (m - 1);
    for j in 0..txt.len {
        let eq = peq[txt[j] & 3];
        let pv_n, mv_n, ph, mh = myers_step64(pv, mv, eq);
        score += myers_score_delta(ph, mh, last_bit);
        pv = pv_n;
        mv = mv_n;
    }
    score
}

// Classic scalar Levenshtein edit distance for runtime parity check.
fn levenshtein_scalar(a: const u8[:], b: const u8[:]) -> i32 {
    let n = b.len;
    var prev: i32[>..] = [];
    prev.resize(n + 1, 0);
    for j in 0..n + 1 { prev[j] = j as i32; }
    for i in 0..a.len {
        var diag: i32 = prev[0];
        prev[0] = (i + 1) as i32;
        for j in 0..n {
            let up = prev[j + 1];
            let cost: i32 = if a[i] == b[j] { 0 } else { 1 };
            let cur = min(min(up + 1, prev[j] + 1), diag + cost);
            diag = up;
            prev[j + 1] = cur;
        }
    }
    prev[n]
}

fn fill_dna_synth(n_reads: i64, read_len: i64, seed: u64) -> u8[>..] {
    var out: u8[>..] = [];
    out.resize(n_reads * read_len, 0);
    par for r in 0..n_reads {
        let slice = out.chunk(r, n_reads);
        var st: u64 = seed ^ ((r as u64 + 1) * 0x9e3779b97f4a7c15);
        for i in 0..slice.len {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            slice[i] = (st & 3) as! u8;
        }
    }
    out
}

inline fn chunk_start(w: i64, n_workers: i64, total: i64) -> i64 {
    let base = total / n_workers;
    let rem = total % n_workers;
    w * base + min(w, rem)
}

// Re-score any 32-lane half of a 64-lane u8 batch that hit `>= 253` via verified `sw_align_batch32_i16`.
fn sw_fallback_batch64_i16(
    q_soa: const u8[64][:],
    t_soa: const u8[64][:],
    res_u8: u8[64],
    q32: i16[32][:],
    t32: i16[32][:],
    row32: i16[32][:],
) -> i16[64], i64 {
    var out: i16[64] = [0; 64];
    var ovf_lo: i64 = 0;
    var ovf_hi: i64 = 0;
    for l in 0..32 {
        out[l] = res_u8[l];
        if res_u8[l] >= 253 { ovf_lo += 1; }
    }
    for l in 32..64 {
        out[l] = res_u8[l];
        if res_u8[l] >= 253 { ovf_hi += 1; }
    }
    let n = t_soa.len;
    if ovf_lo > 0 {
        for k in 0..n {
            var qv: i16[32] = [0; 32]; var tv: i16[32] = [0; 32];
            for l in 0..32 { qv[l] = q_soa[k][l]; tv[l] = t_soa[k][l]; }
            q32[k] = qv; t32[k] = tv;
        }
        let exact = sw_align_batch32_i16(q32[0..n], t32[0..n], row32[0..n + 1], 2, -1, 2);
        for l in 0..32 { out[l] = exact[l]; }
    }
    if ovf_hi > 0 {
        for k in 0..n {
            var qv: i16[32] = [0; 32]; var tv: i16[32] = [0; 32];
            for l in 0..32 { qv[l] = q_soa[k][32 + l]; tv[l] = t_soa[k][32 + l]; }
            q32[k] = qv; t32[k] = tv;
        }
        let exact = sw_align_batch32_i16(q32[0..n], t32[0..n], row32[0..n + 1], 2, -1, 2);
        for l in 0..32 { out[32 + l] = exact[l]; }
    }
    return out, ovf_lo + ovf_hi;
}

fn pack_sw_soa(
    qs: const u8[:],
    ts: const u8[:],
    n_batches: i64,
    read_len: i64,
    q_soa: distinct u8[64][>..]&,
    t_soa: distinct u8[64][>..]&,
) {
    let z64: u8[64] = [0; 64];
    q_soa.resize(n_batches * read_len, z64);
    t_soa.resize(n_batches * read_len, z64);
    par for b in 0..n_batches {
        let qc = q_soa.chunk(b, n_batches);
        let tc = t_soa.chunk(b, n_batches);
        for k in 0..read_len {
            var qv: u8[64] = [0; 64];
            var tv: u8[64] = [0; 64];
            for l in 0..64 {
                qv[l] = qs[(b * 64 + l) * read_len + k];
                tv[l] = ts[(b * 64 + l) * read_len + k];
            }
            qc[k] = qv;
            tc[k] = tv;
        }
    }
}

fn pack_myers_streams(
    qs: const u8[:],
    ts: const u8[:],
    n_mp: i64,
    read_len: i64,
    n_words: i64,
    p0: distinct u64[8][>..]&, p1: distinct u64[8][>..]&,
    p2: distinct u64[8][>..]&, p3: distinct u64[8][>..]&,
    tb0: distinct u64[8][>..]&, tb1: distinct u64[8][>..]&,
) {
    let z8: u64[8] = [0; 8];
    p0.resize(n_mp, z8); p1.resize(n_mp, z8);
    p2.resize(n_mp, z8); p3.resize(n_mp, z8);
    tb0.resize(n_mp * n_words, z8); tb1.resize(n_mp * n_words, z8);
    par for g in 0..n_mp {
        var a0: u64[8] = [0; 8]; var a1: u64[8] = [0; 8];
        var a2: u64[8] = [0; 8]; var a3: u64[8] = [0; 8];
        let b0c = tb0.chunk(g, n_mp);
        let b1c = tb1.chunk(g, n_mp);
        for l in 0..8 {
            let r = g * 8 + l;
            var m0: u64 = 0; var m1: u64 = 0; var m2: u64 = 0; var m3: u64 = 0;
            for i in 0..64 {
                let b = qs[r * read_len + i] & 3;
                let bit = (1 as u64) << i;
                if b == 0 { m0 |= bit; } else if b == 1 { m1 |= bit; } else if b == 2 { m2 |= bit; } else { m3 |= bit; }
            }
            a0[l] = m0; a1[l] = m1; a2[l] = m2; a3[l] = m3;
            for w in 0..n_words {
                var w0: u64 = 0; var w1: u64 = 0;
                for j in 0..64 {
                    let c = ts[r * read_len + w * 64 + j] & 3;
                    let bpos = (1 as u64) << (63 - j);
                    if (c & 1) != 0 { w0 |= bpos; }
                    if (c & 2) != 0 { w1 |= bpos; }
                }
                b0c[w][l] = w0;
                b1c[w][l] = w1;
            }
        }
        p0[g] = a0; p1[g] = a1; p2[g] = a2; p3[g] = a3;
    }
}

fn verify_dna_kernels(
    qs: const u8[:], ts: const u8[:], read_len: i64, n_words: i64,
    q_soa: const u8[64][:], t_soa: const u8[64][:], row_scratch: u8[64][:],
    p0: const u64[8][:], p1: const u64[8][:], p2: const u64[8][:], p3: const u64[8][:],
    tb0: const u64[8][:], tb1: const u64[8][:],
) {
    let s0 = qs[0..read_len];
    let rc1 = dna_revcomp(s0);
    let rc2 = dna_revcomp(rc1);
    for i in 0..read_len { if rc2[i] != s0[i] { exit(1); } }
    let _ = gc_count(s0);
    let _, ovf = sat_add_i16_checked(32000, 1000);
    if !ovf { exit(2); }

    let first64 = sw_align_batch64_u8(
        q_soa[0..read_len], t_soa[0..read_len], row_scratch[0..read_len + 1],
    );
    let z32: i16[32] = [0; 32];
    var q32_chk: i16[32][>..] = []; q32_chk.resize(256, z32);
    var t32_chk: i16[32][>..] = []; t32_chk.resize(256, z32);
    var r32_chk: i16[32][>..] = []; r32_chk.resize(257, z32);
    let exact64, _ = sw_fallback_batch64_i16(
        q_soa[0..read_len], t_soa[0..read_len], first64, q32_chk, t32_chk, r32_chk,
    );
    for l in 0..64 {
        let q = qs[l * read_len..(l + 1) * read_len];
        let t = ts[l * read_len..(l + 1) * read_len];
        if exact64[l] != sw_align_scalar(q, t, 2, -1, 2) { exit(3); }
    }

    // Explicitly exercise u8 -> i16[32] fallback on an identical 256-bp batch (score=512 >= 253).
    let z64: u8[64] = [0; 64];
    var id_q64: u8[64][>..] = []; id_q64.resize(256, z64);
    var id_row: u8[64][>..] = []; id_row.resize(257, z64);
    for k in 0..256 { id_q64[k] = [qs[k % read_len]; 64]; }
    let id_u8 = sw_align_batch64_u8(id_q64, id_q64, id_row);
    let fb64, fb_ovf = sw_fallback_batch64_i16(id_q64, id_q64, id_u8, q32_chk, t32_chk, r32_chk);
    if fb_ovf != 64 || fb64[0] != 512 || fb64[63] != 512 { exit(4); }

    let m_check0, m_check1 = myers_batch16(
        p0[0], p1[0], p2[0], p3[0], tb0[0..n_words], tb1[0..n_words],
        p0[1], p1[1], p2[1], p3[1], tb0[n_words..n_words * 2], tb1[n_words..n_words * 2],
    );
    for l in 0..16 {
        let q = qs[l * read_len..l * read_len + 64];
        let t = ts[l * read_len..(l + 1) * read_len];
        let ref_ed = levenshtein_scalar(q, t);
        if myers_edit_distance64(q, t) != ref_ed { exit(5); }
        let got_ed: i32 = if l < 8 { m_check0[l] as! i32 } else { m_check1[l - 8] as! i32 };
        if got_ed != ref_ed { exit(6); }
    }
}

fn detect_workers(div_by: i64) -> i64 {
    var hw: i64 = hardware_threads();
    var buf: u8[>..] = [];
    if env("GOOSE_THREADS", buf) && buf.len > 0 {
        var v: i64 = 0;
        var ok = true;
        for i in 0..buf.len {
            let ch = buf[i];
            if ch >= 48 && ch <= 57 { v = v * 10 + (ch - 48); } else { ok = false; }
        }
        if ok && v >= 1 { hw = v; }
    }
    let cap = min(hw, 16);
    var nw: i64 = 1;
    while nw * 2 <= cap && (div_by % (nw * 2)) == 0 { nw *= 2; }
    nw
}

fn main() {
    let bench = args().len > 1 && args()[1] == "--bench";
    let read_len: i64 = if bench { 256 } else { 64 };
    let n_batches: i64 = if bench { 2048 } else { 16 }; // 131,072 pairs in bench
    let n_workers: i64 = detect_workers(n_batches);
    let n_reads: i64 = n_batches * 64;
    let n_mp: i64 = min(4096, n_reads / 8);
    let n_words: i64 = read_len / 64;

    let qs = fill_dna_synth(n_reads, read_len, 0x123456789abcdef1);
    let ts = fill_dna_synth(n_reads, read_len, 0xfedcba9876543211);

    let z64: u8[64] = [0; 64];
    var row_scratch: u8[64][>..] = [];
    row_scratch.resize(n_workers * (read_len + 1), z64);
    var q_soa: u8[64][>..] = [];
    var t_soa: u8[64][>..] = [];
    pack_sw_soa(qs, ts, n_batches, read_len, q_soa, t_soa);

    var p0: u64[8][>..] = []; var p1: u64[8][>..] = [];
    var p2: u64[8][>..] = []; var p3: u64[8][>..] = [];
    var tb0: u64[8][>..] = []; var tb1: u64[8][>..] = [];
    pack_myers_streams(qs, ts, n_mp, read_len, n_words, p0, p1, p2, p3, tb0, tb1);

    verify_dna_kernels(qs, ts, read_len, n_words, q_soa, t_soa, row_scratch, p0, p1, p2, p3, tb0, tb1);

    // Parallel 64-wide AVX-512 u8 Smith-Waterman with timed zero-alloc i16[32] overflow fallback.
    let z32: i16[32] = [0; 32];
    var q32_scratch: i16[32][>..] = []; q32_scratch.resize(n_workers * read_len, z32);
    var t32_scratch: i16[32][>..] = []; t32_scratch.resize(n_workers * read_len, z32);
    var r32_scratch: i16[32][>..] = []; r32_scratch.resize(n_workers * (read_len + 1), z32);
    let z64_i16: i16[64] = [0; 64];
    var sw_out: i16[64][>..] = []; sw_out.resize(n_batches, z64_i16);
    var w_ovf: i64[>..] = []; w_ovf.resize(n_workers, 0);
    let t0 = clock_ns();
    par for w in 0..n_workers {
        let row_w = row_scratch.chunk(w, n_workers);
        let q32_w = q32_scratch.chunk(w, n_workers);
        let t32_w = t32_scratch.chunk(w, n_workers);
        let r32_w = r32_scratch.chunk(w, n_workers);
        let out_w = sw_out.chunk(w, n_workers);
        let b0 = chunk_start(w, n_workers, n_batches);
        var local_ovf: i64 = 0;
        for k in 0..out_w.len {
            let b = b0 + k;
            let q_b = q_soa[b * read_len..(b + 1) * read_len];
            let t_b = t_soa[b * read_len..(b + 1) * read_len];
            let res = sw_align_batch64_u8(q_b, t_b, row_w);
            var mx: u8 = 0;
            for l in 0..64 { if res[l] > mx { mx = res[l]; } }
            if mx >= 253 {
                let exact, n_ovf = sw_fallback_batch64_i16(q_b, t_b, res, q32_w, t32_w, r32_w);
                out_w[k] = exact;
                local_ovf += n_ovf;
            } else {
                var sc: i16[64] = [0; 64];
                for l in 0..64 { sc[l] = res[l]; }
                out_w[k] = sc;
            }
        }
        w_ovf[w] = local_ovf;
    }
    let t1 = clock_ns();

    var ovf_lanes: i64 = 0;
    for c in w_ovf { ovf_lanes += c; }

    // Parallel 8-wide AVX-512 Myers 64-bit edit-distance benchmark (2-stream interleaved).
    let n_iters: i64 = if bench { 65536 } else { 16 };
    let z8: u64[8] = [0; 8];
    var my_out0: u64[8][>..] = []; my_out0.resize(n_iters, z8);
    var my_out1: u64[8][>..] = []; my_out1.resize(n_iters, z8);
    let t2 = clock_ns();
    par for w in 0..n_workers {
        let oc0 = my_out0.chunk(w, n_workers);
        let oc1 = my_out1.chunk(w, n_workers);
        let it0 = chunk_start(w, n_workers, n_iters);
        for k in 0..oc0.len {
            let it = it0 + k;
            let g0 = (it * 2) % n_mp;
            let g1 = (it * 2 + 1) % n_mp;
            let s0, s1 = myers_batch16(
                p0[g0], p1[g0], p2[g0], p3[g0],
                tb0[g0 * n_words..(g0 + 1) * n_words], tb1[g0 * n_words..(g0 + 1) * n_words],
                p0[g1], p1[g1], p2[g1], p3[g1],
                tb0[g1 * n_words..(g1 + 1) * n_words], tb1[g1 * n_words..(g1 + 1) * n_words],
            );
            oc0[k] = s0;
            oc1[k] = s1;
        }
    }
    let t3 = clock_ns();

    let sw_ms = (t1 - t0) as f64 / 1000000.0;
    let sw_gcups = ((n_reads * read_len * read_len) as f64) / (t1 - t0);
    let n_myers = n_iters * 16;
    let my_ms = (t3 - t2) as f64 / 1000000.0;
    let my_gcups = ((n_myers * 64 * read_len) as f64) / (t3 - t2);
    var checksum: i64 = 0;
    for b in 0..n_batches { for l in 0..64 { checksum += sw_out[b][l]; } }
    var my_sum: u64 = 0;
    for k in 0..n_iters { for l in 0..8 { my_sum += my_out0[k][l] + my_out1[k][l]; } }
    var msg: u8[>..] = [];
    format(msg, "dna_align ok | sw64: ", n_reads, "x", read_len, "x", read_len, " in ");
    format_flt(msg, sw_ms, 2);
    format(msg, " ms (");
    format_flt(msg, sw_gcups, 1);
    format(msg, " GCUPS, ovf=", ovf_lanes, ") | myers64x8: ", n_myers, "x64x", read_len, " in ");
    format_flt(msg, my_ms, 2);
    format(msg, " ms (");
    format_flt(msg, my_gcups, 1);
    format(msg, " GCUPS) | sw_sum=", checksum, " my_sum=", my_sum, "\n");
    print(msg);
}
