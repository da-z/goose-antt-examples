// Pure Goose binary32 BVH and 16-wide `simd for l in 16` ray-packet kernels.

import std;
import optics;

struct Box1 {
    lx: f32,
    ly: f32,
    lz: f32,
    hx: f32,
    hy: f32,
    hz: f32,
}

inline fn f_fixed(n: i16) -> f32 { n / 32768.0 }

inline fn box1_join(a: Box1, b: Box1) -> Box1 {
    Box1 {
        lx: min(a.lx, b.lx),
        ly: min(a.ly, b.ly),
        lz: min(a.lz, b.lz),
        hx: max(a.hx, b.hx),
        hy: max(a.hy, b.hy),
        hz: max(a.hz, b.hz),
    }
}

inline fn sat_add_i16(a: i16, b: i16) -> i16 {
    let s: i32 = (a as i32) + b;
    if s > 32767 {
        32767
    } else if s < -32768 {
        -32768
    } else {
        s as i16
    }
}

checkfree inline fn simd16_sphere_discriminant(
    ahead_x: f32[16],
    ahead_y: f32[16],
    ahead_z: f32[16],
    dir_x: f32[16],
    dir_y: f32[16],
    dir_z: f32[16],
    r2: f32[16],
) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        let mid = ahead_x[l] * dir_x[l] + ahead_y[l] * dir_y[l] + ahead_z[l] * dir_z[l];
        let qx = ahead_x[l] - dir_x[l] * mid;
        let qy = ahead_y[l] - dir_y[l] * mid;
        let qz = ahead_z[l] - dir_z[l] * mid;
        out[l] = r2[l] - (qx * qx + qy * qy + qz * qz);
    }
    out
}

checkfree inline fn simd16_select_closer(best_t: f32[16], hit_t: f32[16]) -> f32[16] {
    var out: f32[16] = [0.0; 16];
    simd for l in 16 {
        out[l] = if hit_t[l] < best_t[l] { hit_t[l] } else { best_t[l] };
    }
    out
}
