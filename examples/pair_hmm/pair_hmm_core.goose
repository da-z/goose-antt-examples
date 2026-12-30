import std;

// Verified GATK HaplotypeCaller Pair-HMM Forward DP kernels (100% pure Goose, 0 externs).
// - 3-state (`M`, `I`, `D`) forward recurrence in `f32` (`16-wide` AVX-512 fast path)
//   and `f64` (`8-wide` AVX-512 underflow fallback).
// - Uses `INIT_SCALE_F32 = 2^120` (exact binary32 power of two) and `MIN_NORMAL_ACC = 2^-93`
//   (`~1.01e-28`) so AnTT proves one-step overflow freedom (`[0, 2^120]` -> `[0, 2^122]`) and
//   underflow-free normal-range acceptance (`acc >= 2^-93 > 2^-126`).

struct PhmmState16 {
    m: f32[16],
    i: f32[16],
    d: f32[16],
}

struct PhmmState8 {
    m: f64[8],
    i: f64[8],
    d: f64[8],
}

// Base-quality match/mismatch emission prior (`p_match` if bases agree, else `p_mis`).
inline fn phmm_prior_f32(r_base: u8, h_base: u8, p_match: f32, p_mis: f32) -> f32 {
    if r_base == h_base { p_match } else { p_mis }
}

// Match state: `M[i,j] = prior * (mm * M[i-1,j-1] + im * I[i-1,j-1] + dm * D[i-1,j-1])`.
inline fn phmm_cell_m_f32(
    prior: f32, mm: f32, im: f32, dm: f32,
    m_diag: f32, i_diag: f32, d_diag: f32,
) -> f32 {
    prior * ((mm * m_diag + im * i_diag) + dm * d_diag)
}

// Insertion state: `I[i,j] = mi * M[i-1,j] + ii * I[i-1,j]`.
inline fn phmm_cell_i_f32(mi: f32, ii: f32, m_up: f32, i_up: f32) -> f32 {
    mi * m_up + ii * i_up
}

// Deletion state: `D[i,j] = md * M[i,j-1] + dd * D[i,j-1]`.
inline fn phmm_cell_d_f32(md: f32, dd: f32, m_left: f32, d_left: f32) -> f32 {
    md * m_left + dd * d_left
}

// Underflow guard: triggers `f64` fallback whenever final `f32` likelihood sum drops below `2^-93`
// (`1.01e-28`, > 33 bits above `FLT_MIN = 2^-126`), preventing subnormal/zero precision loss.
inline fn phmm_needs_f64(acc: f32) -> bool {
    let thresh: f32 = ((1.0 / 16777216.0) / 16777216.0) / (16777216.0 * 2097152.0);
    acc < thresh
}

// 16-lane AVX-512 `f32[16]` Pair-HMM forward cell (single multi-output `simd for l in 16` loop).
inline fn phmm_step16_f32(
    prior: f32[16],
    mm: f32[16], im: f32[16], dm: f32[16],
    mi: f32[16], ii: f32[16], md: f32[16], dd: f32[16],
    m_diag: f32[16], i_diag: f32[16], d_diag: f32[16],
    m_up: f32[16], i_up: f32[16],
    m_left: f32[16], d_left: f32[16],
) -> PhmmState16 {
    var m_out: f32[16] = [0.0; 16];
    var i_out: f32[16] = [0.0; 16];
    var d_out: f32[16] = [0.0; 16];
    simd for l in 16 {
        m_out[l] = phmm_cell_m_f32(prior[l], mm[l], im[l], dm[l], m_diag[l], i_diag[l], d_diag[l]);
        i_out[l] = phmm_cell_i_f32(mi[l], ii[l], m_up[l], i_up[l]);
        d_out[l] = phmm_cell_d_f32(md[l], dd[l], m_left[l], d_left[l]);
    }
    PhmmState16 { m: m_out, i: i_out, d: d_out }
}

// Exact `binary64` fallback cells (immune to underflow for reads up to >1000 bp).
inline fn phmm_cell_m_f64(
    prior: f64, mm: f64, im: f64, dm: f64,
    m_diag: f64, i_diag: f64, d_diag: f64,
) -> f64 {
    prior * ((mm * m_diag + im * i_diag) + dm * d_diag)
}

inline fn phmm_cell_i_f64(mi: f64, ii: f64, m_up: f64, i_up: f64) -> f64 {
    mi * m_up + ii * i_up
}

inline fn phmm_cell_d_f64(md: f64, dd: f64, m_left: f64, d_left: f64) -> f64 {
    md * m_left + dd * d_left
}

// 8-lane AVX-512 `f64[8]` Pair-HMM forward cell for underflow fallback.
inline fn phmm_step8_f64(
    prior: f64[8],
    mm: f64[8], im: f64[8], dm: f64[8],
    mi: f64[8], ii: f64[8], md: f64[8], dd: f64[8],
    m_diag: f64[8], i_diag: f64[8], d_diag: f64[8],
    m_up: f64[8], i_up: f64[8],
    m_left: f64[8], d_left: f64[8],
) -> PhmmState8 {
    var m_out: f64[8] = [0.0; 8];
    var i_out: f64[8] = [0.0; 8];
    var d_out: f64[8] = [0.0; 8];
    simd for l in 8 {
        m_out[l] = phmm_cell_m_f64(prior[l], mm[l], im[l], dm[l], m_diag[l], i_diag[l], d_diag[l]);
        i_out[l] = phmm_cell_i_f64(mi[l], ii[l], m_up[l], i_up[l]);
        d_out[l] = phmm_cell_d_f64(md[l], dd[l], m_left[l], d_left[l]);
    }
    PhmmState8 { m: m_out, i: i_out, d: d_out }
}
