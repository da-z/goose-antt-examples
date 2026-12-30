import std;

// Verified DNA 2-bit encoding, 64-wide AVX-512 saturating u8 Smith-Waterman DP kernel,
// 32-wide AVX-512 i16 overflow-fallback Smith-Waterman kernel, saturating i16 guard,
// and 8-wide AVX-512 Myers 64-bit bit-parallel edit-distance kernels (pure Goose, 0 externs).

fn dna_comp_2bit(b: u8) -> u8 {
    match b {
        0 => 3,
        1 => 2,
        2 => 1,
        _ => 0,
    }
}

fn dna_revcomp(seq: const u8[:]) -> u8[>..] {
    var out: u8[>..] = [];
    out.resize(seq.len, 0);
    par for i in 0..out.len {
        let src = seq[seq.len - 1 - i];
        out[i] = dna_comp_2bit(src);
    }
    out
}

fn gc_count(seq: const u8[:]) -> u32 {
    var cnt: u32 = 0;
    for b in seq {
        if b == 1 || b == 2 {
            cnt += 1;
        }
    }
    cnt
}

// Checked saturating i16 addition returning `(clamped_sum, overflowed)`.
fn sat_add_i16_checked(a: i16, b: i16) -> i16, bool {
    let s: i32 = a as i32 + b;
    if s > 32767 {
        return 32767, true;
    } else if s < -32768 {
        return -32768, true;
    } else {
        return s as! i16, false;
    }
}

// Scalar Smith-Waterman cell recurrence over i16.
fn sw_cell_scalar(
    diag: i16,
    up: i16,
    left: i16,
    q: u8,
    t: u8,
    match_s: i16,
    mismatch_s: i16,
    gap: i16,
) -> i16 {
    let sub: i16 = if q == t { match_s } else { mismatch_s };
    let d: i16 = diag + sub;
    let u: i16 = up - gap;
    let lf: i16 = left - gap;
    let m1: i16 = max(u, lf);
    let m2: i16 = max(d, m1);
    max(0, m2)
}

// Exact-until-overflow u8 Smith-Waterman cell (7 AVX-512 instructions per 64 lanes, no blend).
// Proved in AnTT to equal exact unbounded-integer Smith-Waterman whenever inputs < 256 - match_s.
inline fn sw_cell_u8_fast(
    diag: u8,
    up: u8,
    left: u8,
    q: u8,
    t: u8,
    match_s: u8,
    mismatch_pen: u8,
    gap: u8,
) -> u8 {
    let d_mm: u8 = if diag >= mismatch_pen { diag - mismatch_pen } else { 0 };
    let d: u8 = if q == t { diag + match_s } else { d_mm };
    let ul_max: u8 = max(up, left);
    let ul: u8 = if ul_max >= gap { ul_max - gap } else { 0 };
    max(d, ul)
}

// 64-wide AVX-512 u8 Smith-Waterman DP step (`u8[64]` fills one 512-bit ZMM register).
inline fn sw_step64_u8(
    diag: u8[64],
    up: u8[64],
    left: u8[64],
    q: u8[64],
    t: u8[64],
    match_s: u8,
    mismatch_pen: u8,
    gap: u8,
) -> u8[64] {
    var out: u8[64] = [0; 64];
    simd for l in 64 {
        let dl: u8 = diag[l];
        let d_mm: u8 = if dl >= mismatch_pen { dl - mismatch_pen } else { 0 };
        let d: u8 = if q[l] == t[l] { dl + match_s } else { d_mm };
        let ul_max: u8 = max(up[l], left[l]);
        let ul: u8 = if ul_max >= gap { ul_max - gap } else { 0 };
        out[l] = max(d, ul);
    }
    out
}

// 32-wide AVX-512 i16 Smith-Waterman overflow-fallback step (`i16[32]` fills one 512-bit ZMM).
inline fn sw_step32_i16(
    diag: i16[32],
    up: i16[32],
    left: i16[32],
    q: i16[32],
    t: i16[32],
    match_s: i16,
    mismatch_s: i16,
    gap: i16,
) -> i16[32] {
    var out: i16[32] = [0; 32];
    simd for l in 32 {
        let sub: i16 = if q[l] == t[l] { match_s } else { mismatch_s };
        let d: i16 = diag[l] + sub;
        let u: i16 = up[l] - gap;
        let lf: i16 = left[l] - gap;
        let m1: i16 = max(u, lf);
        let m2: i16 = max(d, m1);
        out[l] = max(0, m2);
    }
    out
}

// Myers' 1999 64-bit bit-parallel edit-distance column update.
// Returns `(pv_next, mv_next, ph, mh)` preserving `(pv & mv) == 0` and `(ph & mh) == 0`.
inline fn myers_step64(pv: u64, mv: u64, eq: u64) -> u64, u64, u64, u64 {
    let xv: u64 = eq | mv;
    let xh: u64 = (((eq & pv) + pv) ^ pv) | eq;
    let ph: u64 = mv | ~(xh | pv);
    let mh: u64 = pv & xh;
    let ph_s: u64 = (ph << 1) | 1;
    let mh_s: u64 = mh << 1;
    let pv_next: u64 = mh_s | ~(xv | ph_s);
    let mv_next: u64 = ph_s & xv;
    return pv_next, mv_next, ph, mh;
}

// Extract score delta in `{-1, 0, +1}` from horizontal delta bit-vectors `(ph, mh)`.
inline fn myers_score_delta(ph: u64, mh: u64, last_bit: u64) -> i32 {
    if (ph & last_bit) != 0 {
        1
    } else if (mh & last_bit) != 0 {
        -1
    } else {
        0
    }
}

// Branchless 4-way 64-bit mask selection from MSB-first bit-packed DNA streams
// (`(w0 as! i64) < 0` tests bit 63 -> single `vpmovq2m` + `vpblendmq` in AVX-512).
inline fn myers_eq_select(p0: u64, p1: u64, p2: u64, p3: u64, w0: u64, w1: u64) -> u64 {
    let b0 = (w0 as! i64) < 0;
    let b1 = (w1 as! i64) < 0;
    let e01: u64 = if b0 { p1 } else { p0 };
    let e23: u64 = if b0 { p3 } else { p2 };
    if b1 { e23 } else { e01 }
}

// 8-wide AVX-512 branchless 4-way Peq mask selector (zero memory gathers, 5 ZMM insns).
inline fn myers_eq_select8(
    p0: u64[8],
    p1: u64[8],
    p2: u64[8],
    p3: u64[8],
    w0: u64[8],
    w1: u64[8],
) -> u64[8] {
    var eq: u64[8] = [0; 8];
    simd for l in 8 {
        let a0 = p0[l];
        let a1 = p1[l];
        let a2 = p2[l];
        let a3 = p3[l];
        let b0 = (w0[l] as! i64) < 0;
        let b1 = (w1[l] as! i64) < 0;
        let e01: u64 = if b0 { a1 } else { a0 };
        let e23: u64 = if b0 { a3 } else { a2 };
        eq[l] = if b1 { e23 } else { e01 };
    }
    eq
}

struct MyersState8 {
    pv: u64[8],
    mv: u64[8],
    score: u64[8],
}

// Fused single-loop 8-wide AVX-512 Myers 64-bit column update (512 DP cells per ZMM step).
// Emits a single `simd for l in 8` loop so `xh`, `ph`, `mh`, and `ph << 1` are never duplicated.
inline fn myers_advance8(st: MyersState8, eq: u64[8]) -> MyersState8 {
    let pv = st.pv;
    let mv = st.mv;
    let sc = st.score;
    var pv_n: u64[8] = [0; 8];
    var mv_n: u64[8] = [0; 8];
    var sc_n: u64[8] = [0; 8];
    simd for l in 8 {
        let p = pv[l];
        let m = mv[l];
        let e = eq[l];
        let xv: u64 = e | m;
        let xh: u64 = (((e & p) + p) ^ p) | e;
        let ph: u64 = m | ~(xh | p);
        let mh: u64 = p & xh;
        let ph_s: u64 = (ph << 1) | 1;
        let mh_s: u64 = mh << 1;
        pv_n[l] = mh_s | ~(xv | ph_s);
        mv_n[l] = ph_s & xv;
        sc_n[l] = sc[l] + (ph >> 63) - (mh >> 63);
    }
    MyersState8 { pv: pv_n, mv: mv_n, score: sc_n }
}
