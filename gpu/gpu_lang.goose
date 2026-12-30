// Idiomatic Goose GPU kernel intrinsics (`gpu_lang`).
//
// Imported by `.goose` GPU kernel files so every kernel is 100% valid,
// type-checked Goose (`goose check`) AND transpiled directly to GLSL 450 /
// Vulkan 1.4 SPIR-V by `goose-antt compile-gpu`.

import math;

struct Vec4 {
    x: f32,
    y: f32,
    z: f32,
    w: f32,
}

struct UVec4 {
    x: u32,
    y: u32,
    z: u32,
    w: u32,
}

fn uvec4(x: u32, y: u32, z: u32, w: u32) -> UVec4 {
    return UVec4 { x: x, y: y, z: z, w: w };
}

fn vec4(x: f32, y: f32, z: f32, w: f32) -> Vec4 {
    return Vec4 { x: x, y: y, z: z, w: w };
}

fn vec4_splat(v: f32) -> Vec4 {
    return Vec4 { x: v, y: v, z: v, w: v };
}

fn vec4_add(a: Vec4, b: Vec4) -> Vec4 {
    return Vec4 { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z, w: a.w + b.w };
}

fn vec4_sub(a: Vec4, b: Vec4) -> Vec4 {
    return Vec4 { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z, w: a.w - b.w };
}

fn vec4_mul(a: Vec4, b: Vec4) -> Vec4 {
    return Vec4 { x: a.x * b.x, y: a.y * b.y, z: a.z * b.z, w: a.w * b.w };
}

fn vec4_div(a: Vec4, b: Vec4) -> Vec4 {
    return Vec4 { x: a.x / b.x, y: a.y / b.y, z: a.z / b.z, w: a.w / b.w };
}

fn vec4_scale(s: f32, a: Vec4) -> Vec4 {
    return Vec4 { x: s * a.x, y: s * a.y, z: s * a.z, w: s * a.w };
}

fn vec4_fma(s: f32, a: Vec4, acc: Vec4) -> Vec4 {
    return Vec4 { x: acc.x + s * a.x, y: acc.y + s * a.y, z: acc.z + s * a.z, w: acc.w + s * a.w };
}

fn vec4_abs(a: Vec4) -> Vec4 {
    return Vec4 {
        x: if a.x < 0.0 { -a.x } else { a.x },
        y: if a.y < 0.0 { -a.y } else { a.y },
        z: if a.z < 0.0 { -a.z } else { a.z },
        w: if a.w < 0.0 { -a.w } else { a.w },
    };
}

fn vec4_sqrt(a: Vec4) -> Vec4 {
    return Vec4 {
        x: sqrt(a.x),
        y: sqrt(a.y),
        z: sqrt(a.z),
        w: sqrt(a.w),
    };
}

fn vec4_dot(a: Vec4, b: Vec4) -> f32 {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// Workgroup / thread intrinsics (lowered to GLSL layout / gl_* / barrier())
fn gpu_workgroup(x: u32, y: u32, z: u32) {
    let _ = x + y + z;
}
fn gpu_wg_x() -> u32 { return 0; }
fn gpu_wg_y() -> u32 { return 0; }
fn gpu_wg_z() -> u32 { return 0; }
fn gpu_lx() -> u32 { return 0; }
fn gpu_ly() -> u32 { return 0; }
fn gpu_gid_x() -> u32 { return 0; }
fn gpu_gid_y() -> u32 { return 0; }
fn gpu_barrier() {}
fn gpu_mem_barrier() {}
fn gpu_subgroup_barrier() {}
fn gpu_subgroup_add(x: f32) -> f32 { return x; }
fn gpu_subgroup_max(x: f32) -> f32 { return x; }
fn gpu_dp4a(a: u32, b: u32) -> i32 {
    let a0 = (a & 255) as i32;
    let a1 = ((a >> 8) & 255) as i32;
    let a2 = ((a >> 16) & 255) as i32;
    let a3 = ((a >> 24) & 255) as i32;
    let b0 = (b & 255) as i32; let sb0 = if b0 >= 128 { b0 - 256 } else { b0 };
    let b1 = ((b >> 8) & 255) as i32; let sb1 = if b1 >= 128 { b1 - 256 } else { b1 };
    let b2 = ((b >> 16) & 255) as i32; let sb2 = if b2 >= 128 { b2 - 256 } else { b2 };
    let b3 = ((b >> 24) & 255) as i32; let sb3 = if b3 >= 128 { b3 - 256 } else { b3 };
    return a0 * sb0 + a1 * sb1 + a2 * sb2 + a3 * sb3;
}
fn gpu_unpack_f16_lo(v: u32) -> f32 { return 0.0; }
fn gpu_unpack_f16_hi(v: u32) -> f32 { return 0.0; }

// Scalar GPU math intrinsics (lowered to GLSL 450 built-ins)
fn gpu_rsqrt(x: f32) -> f32 { return 1.0 / sqrt(x); }
fn gpu_sqrt(x: f32) -> f32 { return sqrt(x); }
fn gpu_exp(x: f32) -> f32 { return exp(x); }
fn gpu_exp2(x: f32) -> f32 { return exp2(x); }
fn gpu_log(x: f32) -> f32 { return log(x); }
fn gpu_pow(x: f32, y: f32) -> f32 { return pow(x, y); }
fn gpu_max(a: f32, b: f32) -> f32 { return if a > b { a } else { b }; }
fn gpu_min(a: f32, b: f32) -> f32 { return if a < b { a } else { b }; }
fn gpu_abs(x: f32) -> f32 { return if x < 0.0 { -x } else { x }; }

// 16-bit half-precision element & Vulkan 1.3 VK_KHR_cooperative_matrix Tensor Core intrinsics
// (lowered by `goose-antt compile-gpu` to GL_KHR_cooperative_matrix / Blackwell HMMA.161616.F32)
struct F16 {
    bits: u16,
}

fn f16_from_f32(x: f32) -> F16 {
    let _ = x;
    return F16 { bits: 0 };
}

fn f16_to_f32(x: F16) -> f32 {
    return x.bits;
}

struct CoopMatA { v: f32 }
struct CoopMatB { v: f32 }
struct CoopMatC { v: f32 }

fn coop_init_a() -> CoopMatA { return CoopMatA { v: 0.0 }; }
fn coop_init_b() -> CoopMatB { return CoopMatB { v: 0.0 }; }
fn coop_zero_c() -> CoopMatC { return CoopMatC { v: 0.0 }; }

fn coop_load_a_row(dst: CoopMatA&, buf: const F16[:], offset: u32, stride: u32) {
    let _ = offset + stride + (buf.len as u32);
    dst.v = 0.0;
}

fn coop_load_b_row(dst: CoopMatB&, buf: const F16[:], offset: u32, stride: u32) {
    let _ = offset + stride + (buf.len as u32);
    dst.v = 0.0;
}

fn coop_load_b_col(dst: CoopMatB&, buf: const F16[:], offset: u32, stride: u32) {
    let _ = offset + stride + (buf.len as u32);
    dst.v = 0.0;
}

fn coop_load_c_row(dst: CoopMatC&, buf: const f32[:], offset: u32, stride: u32) {
    let _ = offset + stride + (buf.len as u32);
    dst.v = 0.0;
}

fn coop_store_c_row(src: CoopMatC, buf: f32[:], offset: u32, stride: u32) {
    let _ = src.v + (offset + stride + (buf.len as u32));
}

fn coop_mma(a: CoopMatA, b: CoopMatB, acc: CoopMatC) -> CoopMatC {
    return CoopMatC { v: a.v * b.v + acc.v };
}
