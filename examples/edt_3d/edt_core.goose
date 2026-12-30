// AnTT-verified division-free exact integer kernels for 3D Euclidean Distance Transform
// (Felzenszwalb-Huttenlocher lower-envelope parabola hull in exact i32 arithmetic).
// Zero axioms, zero holes, zero extern FFI declarations.

// 1. Evaluate 1D squared-distance parabola (p - q)^2 + f_q.
//    Proved non-negative, bounded in [0, 131072], and exact f_q when p == q.
inline fn edt_sq_eval(f_q: i32, q: i32, p: i32) -> i32 {
    let d = p - q;
    f_q + d * d
}

// 2. Parabola numerator offset f_q + q^2.
//    Proved non-negative and bounded in [0, 131072].
inline fn edt_parabola_val(f_q: i32, q: i32) -> i32 {
    f_q + q * q
}

// 3. Exact division-free lower-envelope pop test via cross-multiplication:
//    Returns 1 iff s(q, vk) <= s(vk, vp), i.e.,
//    (val_q - val_vk) * (vk - vp) <= (val_vk - val_vp) * (q - vk),
//    which is exact and overflow-free in i32 for 0 <= vp < vk < q <= 255 and val in [0, 131072].
inline fn edt_cross_pop(val_q: i32, val_vk: i32, val_vp: i32, q: i32, vk: i32, vp: i32) -> i32 {
    let lhs = (val_q - val_vk) * (vk - vp);
    let rhs = (val_vk - val_vp) * (q - vk);
    if lhs <= rhs { 1 } else { 0 }
}

// 4. Exact hull-advance predicate during evaluation sweep:
//    Returns 1 iff (p - v_next)^2 + f_next <= (p - vk)^2 + f_k.
inline fn edt_advance_check(f_k: i32, vk: i32, f_next: i32, v_next: i32, p: i32) -> i32 {
    let dk = p - vk;
    let dn = p - v_next;
    let cur = f_k + dk * dk;
    let nxt = f_next + dn * dn;
    if nxt <= cur { 1 } else { 0 }
}

// 5. Pass-1 binary distance sweep step: 0 on seed voxels, else min(prev + 1, 256).
//    Proved in [0, 256] and exact 0 when is_seed != 0.
inline fn edt_step_dist(prev: i32, is_seed: i32) -> i32 {
    if is_seed != 0 {
        0
    } else {
        let next = prev + 1;
        if next > 256 { 256 } else { next }
    }
}

// 6. Exact squared minimum of left and right Pass-1 distances: min(dl, dr)^2.
//    Proved in [0, 65536] and 0 when either input is 0.
inline fn edt_min_sq(d_left: i32, d_right: i32) -> i32 {
    let m = if d_left < d_right { d_left } else { d_right };
    m * m
}

// 7. Clamp squared distance into [0, 65536] (safe INF cap for 128^3 grid where max d^2 = 48387).
inline fn edt_clamp_inf(d: i32) -> i32 {
    if d < 0 { 0 } else if d > 65536 { 65536 } else { d }
}

// 8. 16-lane AVX-512 SIMD Pass-1 squared minimum distance: min(dl[l], dr[l])^2.
fn edt_min_sq16(dl: i32[16], dr: i32[16]) -> i32[16] {
    var out: i32[16] = [0; 16];
    simd for l in 16 {
        let m = if dl[l] < dr[l] { dl[l] } else { dr[l] };
        out[l] = m * m;
    }
    out
}
