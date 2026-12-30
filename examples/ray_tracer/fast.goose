// Fast 16-wide wavefront path tracer in idiomatic Goose.
//
// Idiomatic Goose strengths used throughout:
// - Global `root struct World` with 4-byte pool-relative links
//   (`const BvhNode&<u32 in world.nodes>`, `const BallLeaf&<u32 in world.ball_leaves>`)
//   and bounded `ThingId = u32 in world.surfaces` for 100% `checkfree` traversal
//   and shading with zero runtime bounds checks.
// - Inline `BallLeaf { rows: BallRow[] }` borrowed via `for &row in rw.at.rows`
//   (no pointer chase, no bounds check, no padding).
// - True front-to-back `checkfree simd recursive fn` BVH traversal (`sweep_first`
//   / `sweep_any`) tightening ray `t` before testing farther sibling subtrees.
// - Precomputed `neg_scaled = -(from * inverse)` FMA slab tests across 16-wide
//   SPMD ray packets and 8-wide beam/lone tests.
// - Single-surface fast path in `paths_strike16` (1 cache line, zero stack gather).
// - Exact balanced `hardware_threads()` interleaved scanline bands with
//   thread-stack-resident `Paths16[16]` / `Rays16[16]` working sets.

import std;
import os;
import vec;
import math;
import optics;
import bvh;

const FAST_FAR: f32 = 16.0;
const FAST_BEYOND: f32 = 32.0;
const FAST_F32_EPS: f32 = 1.1920928955078125e-7;
const FAST_NUDGE: f32 = 2.0 * FAST_F32_EPS;
const FAST_LIMIT: f32 = -FAST_F32_EPS;
const FAST_MIDTONE: f32 = 8.0;
const FAST_BOUNCES: i64 = 4;

const FEW_RAYS: i64 = 8;
const MORE_AT_NODES: i64 = 4;
const MORE_AT_ROWS: i64 = 8;
const SMALL_TREE: i64 = 64;

const CROWD_ROOM: i64 = 240;
const CROWD_ROUNDS: i64 = 100_000;
const W_END: i64 = 12;
const W_LINK: i64 = 13;
const W_DEPTH: i64 = 14;
const W_CAUSE: i64 = 15;
const W_TIME: i64 = 16;
const W_PLACE: i64 = 17;
const W_NODES: i64 = 18;
const W_KEYS: i64 = 48;
const W_DEAD: u32 = 0xffff_ffff;
const FAR_BITS: u32 = 0x4180_0000;

struct Walker {
    w: u32[336],
}

struct CrowdTurns {
    order: u8[512],
    queues: u8[256][8],
    fresh: u8[256],
}

extern pure fn crowd_cast_asm(
    nodes: const BvhNode[:],
    balls: const BallGeom[:],
    ball_nums: const BallNums[:],
    surfaces: const Surface[:],
    root_link: u32,
    rays: Rays16[:],
    packets: u32,
    want_any: bool,
    walkers: Walker[:],
    turns: CrowdTurns&,
    stuck_out: u32&,
) = "goose_crowd_cast";

extern pure fn paths_strike16_asm(
    p: Paths16&,
    r: Rays16&,
    sun: distinct Rays16&,
    surfaces: const Surface[:],
    die_th: const Turns16&,
    sh_g: f32,
    sunny_out: bool&,
) = "goose_paths_strike16";

extern pure fn box_meet_mask16_asm(
    lx: f32, ly: f32, lz: f32, hx: f32, hy: f32, hz: f32,
    r: const Rays16&,
    mask_out: u32&,
) = "goose_box_meet_mask16";

extern pure fn box_strike_first16_asm(
    lx: f32, ly: f32, lz: f32, hx: f32, hy: f32, hz: f32,
    r: Rays16&,
    thing: u32,
) = "goose_box_strike_first16";

extern pure fn box_strike_any16_asm(
    lx: f32, ly: f32, lz: f32, hx: f32, hy: f32, hz: f32,
    r: Rays16&,
    alive_out: bool&,
) = "goose_box_strike_any16";

extern pure fn ball_strike_first16_asm(
    cx: f32, cy: f32, cz: f32, reach: f32,
    r: Rays16&,
    thing: u32,
) = "goose_ball_strike_first16";

extern pure fn ball_strike_any16_asm(
    cx: f32, cy: f32, cz: f32, reach: f32,
    r: Rays16&,
    alive_out: bool&,
) = "goose_ball_strike_any16";

extern pure fn beam_meet_boxes16_asm(
    beam: BeamBox,
    bx: const f32[16][6]&,
    mask_out: u32&,
) = "goose_beam_meet_boxes16";

extern pure fn beam_meet_balls16_asm(
    beam: BeamBox,
    row: const BallGeom&,
    mask_out: u32&,
) = "goose_beam_meet_balls16";

extern pure fn lone_walk_first_asm(
    nodes: const BvhNode[:],
    balls: const BallGeom[:],
    ball_nums: const BallNums[:],
    top_link: u32,
    fx: f32, fy: f32, fz: f32,
    dx: f32, dy: f32, dz: f32,
    ix: f32, iy: f32, iz: f32,
    kx: f32, ky: f32, kz: f32,
    t_io: f32&,
    thing_io: u32&,
    done_out: bool&,
) = "goose_lone_walk_first";

extern pure fn lone_walk_any_asm(
    nodes: const BvhNode[:],
    balls: const BallGeom[:],
    top_link: u32,
    fx: f32, fy: f32, fz: f32,
    dx: f32, dy: f32, dz: f32,
    ix: f32, iy: f32, iz: f32,
    kx: f32, ky: f32, kz: f32,
    stop_t: f32,
    hit_out: bool&,
    done_out: bool&,
) = "goose_lone_walk_any";

extern pure fn bask_scatter16_asm(
    p: Paths16&,
    r: Rays16&,
    sun: distinct const Rays16&,
    sun_col: float3,
    do_scatter: bool,
    depth_th: const Turns16&,
    depth_shift: f32,
    ang_th: const Turns16&,
    sc: f32,
    ss: f32,
) = "goose_bask_scatter16";

extern pure fn raygen_pixel_asm(
    paths: Paths16[:],
    rays: Rays16[:],
    dice_table: const Turns16[:],
    cam_eye: float3,
    base_dir: float3,
    dx_step: float3,
    dy_step: float3,
    sh0: f32,
    sh1: f32,
    eye_beam_out: BeamBox&,
) = "goose_raygen_pixel";

extern pure fn sun_init16_asm(
    sk: Rays16&,
    d_th: const Turns16&,
    a_th: const Turns16&,
    sun_center: float3,
    sun_radius: f32,
    sun_sh2: f32,
    sun_sc3: f32,
    sun_ss3: f32,
    hull: SunHull&,
) = "goose_sun_init16";

extern pure fn paths_escape16_asm(
    p: Paths16&,
    r: Rays16&,
    sky: float3,
    any_hit_out: bool&,
) = "goose_paths_escape16";

extern pure fn sweep_first_beam_asm(
    nodes: const BvhNode[:],
    balls: const BallGeom[:],
    ball_nums: const BallNums[:],
    root_link: u32,
    rays: Rays16[:],
    pkts: u32,
    beam: BeamBox,
    is_small_tree: bool,
) = "goose_sweep_first_beam";

extern pure fn sweep_first_auto_asm(
    nodes: const BvhNode[:],
    balls: const BallGeom[:],
    ball_nums: const BallNums[:],
    root_link: u32,
    rays: Rays16[:],
    pkts: u32,
    is_small_tree: bool,
) = "goose_sweep_first_auto";

extern pure fn sweep_any_sun_asm(
    nodes: const BvhNode[:],
    balls: const BallGeom[:],
    ball_nums: const BallNums[:],
    root_link: u32,
    rays: Rays16[:],
    pkts: u32,
    hull: SunHull,
    is_small_tree: bool,
) = "goose_sweep_any_sun";

extern pure fn sweep_any_auto_asm(
    nodes: const BvhNode[:],
    balls: const BallGeom[:],
    ball_nums: const BallNums[:],
    root_link: u32,
    rays: Rays16[:],
    pkts: u32,
    is_small_tree: bool,
) = "goose_sweep_any_auto";

extern pure fn develop_pixel_asm(
    paths: const Paths16[:],
    out: Color&,
) = "goose_develop_pixel";

extern pure fn bounce_shade_asm(
    paths: Paths16[:],
    rays: Rays16[:],
    suns: distinct Rays16[:],
    surfaces: const Surface[:],
    dice_table: const Turns16[:],
    sky: float3,
    sun_center: float3,
    sun_radius: f32,
    live: u32,
    is_last_bounce: bool,
    die_g: i64,
    sh_g: f32,
    sun_sh2: f32,
    sun_sc3: f32,
    sun_ss3: f32,
    suns_ready_io: u32&,
    sun_hull_io: SunHull&,
    landed_out: u32&,
    sunny_out: u32&,
) = "goose_bounce_shade";

extern pure fn bounce_bask_scatter_asm(
    paths: Paths16[:],
    rays: Rays16[:],
    suns: distinct const Rays16[:],
    dice_table: const Turns16[:],
    sun_col: float3,
    landed: u32,
    do_scatter: bool,
    die_s: i64,
    sh_d: f32,
    sc_a: f32,
    ss_a: f32,
) = "goose_bounce_bask_scatter";

extern pure fn sincos_turn_asm(frac: f32, c_out: f32&, s_out: f32&) = "goose_sincos_turn";

extern fn advise_huge_asm(
    nodes: const BvhNode[:],
    balls: const BallGeom[:],
    ball_nums: const BallNums[:],
    surfaces: const Surface[:],
) = "goose_advise_huge";

extern fn sched_init(dst: Color[:], w: i64, h: i64) = "goose_sched_init";
extern pure fn sched_claim(tile_out: i64&) = "goose_sched_claim";
extern pure fn sched_store(y: i64, x0: i64, count: i64, src: const Color[:]) = "goose_sched_store";

struct Vec16 {
    x: f32[16],
    y: f32[16],
    z: f32[16],
}

struct Rays16 {
    from: Vec16,
    toward: Vec16,
    inverse: Vec16,
    neg_scaled: Vec16,
    t: f32[16],
    thing: u32[16],
}

struct Paths16 {
    light: Vec16,
    weight: Vec16,
    normal: Vec16,
    matte: u32,
}

struct BeamEdge {
    inverse: float3,
    neg_scaled: float3,
    gone: float3,
}

struct BeamBox {
    low: BeamEdge,
    high: BeamEdge,
}

struct SunHull {
    lo: float3,
    hi: float3,
}

struct LoneEntry {
    link: u32,
    t: f32,
}

struct RenderParams {
    camera: Camera,
    sun: Sun,
    width: u16,
    height: u16,
}

inline fn vec16_zero() -> Vec16 {
    Vec16 { x: [0.0; 16], y: [0.0; 16], z: [0.0; 16] }
}

inline fn rays16_zero() -> Rays16 {
    Rays16 {
        from: vec16_zero(),
        toward: vec16_zero(),
        inverse: vec16_zero(),
        neg_scaled: vec16_zero(),
        t: [0.0; 16],
        thing: [0; 16],
    }
}

inline fn paths16_zero() -> Paths16 {
    Paths16 { light: vec16_zero(), weight: vec16_zero(), normal: vec16_zero(), matte: 0 }
}

inline fn walker_zero() -> Walker {
    var wk = Walker { w: [0; 336] };
    // Pre-initialize frame 0 keys to DEAD once; traversal never overwrites them.
    for i in 16 {
        wk.w[W_KEYS + i] = W_DEAD;
    }
    wk
}

inline fn crowd_turns_zero() -> CrowdTurns {
    CrowdTurns { order: [0; 512], queues: [[0; 256]; 8], fresh: [0; 256] }
}

checkfree inline fn reduce_min16(a: const f32[16]&) -> f32 {
    let m0 = min(min(a[0], a[1]), min(a[2], a[3]));
    let m1 = min(min(a[4], a[5]), min(a[6], a[7]));
    let m2 = min(min(a[8], a[9]), min(a[10], a[11]));
    let m3 = min(min(a[12], a[13]), min(a[14], a[15]));
    min(min(m0, m1), min(m2, m3))
}

checkfree inline fn reduce_max16(a: const f32[16]&) -> f32 {
    let m0 = max(max(a[0], a[1]), max(a[2], a[3]));
    let m1 = max(max(a[4], a[5]), max(a[6], a[7]));
    let m2 = max(max(a[8], a[9]), max(a[10], a[11]));
    let m3 = max(max(a[12], a[13]), max(a[14], a[15]));
    max(max(m0, m1), max(m2, m3))
}

// =========================================================================
// 16-wide SPMD FMA ray-packet intersection kernels (unit 32: 1 ZMM / 2 YMM)
// =========================================================================

checkfree inline fn box_meet_rays_mask16(
    lx: f32, ly: f32, lz: f32, hx: f32, hy: f32, hz: f32,
    r: const Rays16&,
) -> u32 {
    var mask: u32 = 0;
    box_meet_mask16_asm(lx, ly, lz, hx, hy, hz, r, mask);
    mask
}

checkfree inline fn box_strike_first16(
    lx: f32, ly: f32, lz: f32, hx: f32, hy: f32, hz: f32,
    r: Rays16&,
    thing: u32,
) {
    box_strike_first16_asm(lx, ly, lz, hx, hy, hz, r, thing);
}

checkfree inline fn box_strike_any16(
    lx: f32, ly: f32, lz: f32, hx: f32, hy: f32, hz: f32,
    r: Rays16&,
) -> bool {
    var alive = false;
    box_strike_any16_asm(lx, ly, lz, hx, hy, hz, r, alive);
    alive
}

checkfree inline fn ball_strike_first16(
    cx: f32, cy: f32, cz: f32, reach: f32,
    r: Rays16&,
    thing: u32,
) {
    ball_strike_first16_asm(cx, cy, cz, reach, r, thing);
}

checkfree inline fn ball_strike_any16(
    cx: f32, cy: f32, cz: f32, reach: f32,
    r: Rays16&,
) -> bool {
    var alive = false;
    ball_strike_any16_asm(cx, cy, cz, reach, r, alive);
    alive
}

// =========================================================================
// Vectorized FMA beam builders (eye, sun, and general bounce beams)
// =========================================================================

checkfree inline fn make_beam(fl: float3, fh: float3, tl: float3, th: float3) -> BeamBox {
    let lo_inv = float3 { 1.0 / tl.x, 1.0 / tl.y, 1.0 / tl.z };
    let hi_inv = float3 { 1.0 / th.x, 1.0 / th.y, 1.0 / th.z };
    BeamBox {
        low: BeamEdge {
            inverse: lo_inv,
            neg_scaled: float3 { -(fl.x * lo_inv.x), -(fl.y * lo_inv.y), -(fl.z * lo_inv.z) },
            gone: float3 { -FAST_BEYOND * lo_inv.x, -FAST_BEYOND * lo_inv.y, -FAST_BEYOND * lo_inv.z },
        },
        high: BeamEdge {
            inverse: hi_inv,
            neg_scaled: float3 { -(fh.x * hi_inv.x), -(fh.y * hi_inv.y), -(fh.z * hi_inv.z) },
            gone: float3 { FAST_BEYOND * hi_inv.x, FAST_BEYOND * hi_inv.y, FAST_BEYOND * hi_inv.z },
        },
    }
}

checkfree inline fn beam_around_eye(rays: const Rays16[:], eye: float3) -> BeamBox
    requires rays.len >= 16
{
    var tlx: f32[16] = [2.0; 16]; var tly: f32[16] = [2.0; 16]; var tlz: f32[16] = [2.0; 16];
    var thx: f32[16] = [-2.0; 16]; var thy: f32[16] = [-2.0; 16]; var thz: f32[16] = [-2.0; 16];
    for k in 16 {
        let r: const Rays16& = rays[k];
        simd for l in 16 {
            tlx[l] = min(tlx[l], r.toward.x[l]);
            tly[l] = min(tly[l], r.toward.y[l]);
            tlz[l] = min(tlz[l], r.toward.z[l]);
            thx[l] = max(thx[l], r.toward.x[l]);
            thy[l] = max(thy[l], r.toward.y[l]);
            thz[l] = max(thz[l], r.toward.z[l]);
        }
    }
    make_beam(
        eye, eye,
        float3 { reduce_min16(tlx), reduce_min16(tly), reduce_min16(tlz) },
        float3 { reduce_max16(thx), reduce_max16(thy), reduce_max16(thz) },
    )
}

checkfree inline fn beam_around_sun(rays: const Rays16[:], packets: u32, hull: SunHull) -> BeamBox
    requires rays.len >= 16
{
    var flx: f32[16] = [2.0; 16]; var fly: f32[16] = [2.0; 16]; var flz: f32[16] = [2.0; 16];
    var fhx: f32[16] = [-2.0; 16]; var fhy: f32[16] = [-2.0; 16]; var fhz: f32[16] = [-2.0; 16];
    var p = packets & 0xffff;
    while p != 0 {
        let k = ctz(p) & 15;
        p &= p - 1;
        let r: const Rays16& = rays[k];
        simd for l in 16 {
            let live = r.t[l] > 0.0;
            flx[l] = min(flx[l], if live { r.from.x[l] } else { 2.0 });
            fly[l] = min(fly[l], if live { r.from.y[l] } else { 2.0 });
            flz[l] = min(flz[l], if live { r.from.z[l] } else { 2.0 });
            fhx[l] = max(fhx[l], if live { r.from.x[l] } else { -2.0 });
            fhy[l] = max(fhy[l], if live { r.from.y[l] } else { -2.0 });
            fhz[l] = max(fhz[l], if live { r.from.z[l] } else { -2.0 });
        }
    }
    make_beam(
        float3 { reduce_min16(flx), reduce_min16(fly), reduce_min16(flz) },
        float3 { reduce_max16(fhx), reduce_max16(fhy), reduce_max16(fhz) },
        hull.lo, hull.hi,
    )
}

checkfree inline fn beam_around(rays: const Rays16[:], packets: u32) -> BeamBox
    requires rays.len >= 16
{
    var flx: f32[16] = [2.0; 16]; var fly: f32[16] = [2.0; 16]; var flz: f32[16] = [2.0; 16];
    var fhx: f32[16] = [-2.0; 16]; var fhy: f32[16] = [-2.0; 16]; var fhz: f32[16] = [-2.0; 16];
    var tlx: f32[16] = [2.0; 16]; var tly: f32[16] = [2.0; 16]; var tlz: f32[16] = [2.0; 16];
    var thx: f32[16] = [-2.0; 16]; var thy: f32[16] = [-2.0; 16]; var thz: f32[16] = [-2.0; 16];
    var p = packets & 0xffff;
    while p != 0 {
        let k = ctz(p) & 15;
        p &= p - 1;
        let r: const Rays16& = rays[k];
        simd for l in 16 {
            let live = r.t[l] > 0.0;
            flx[l] = min(flx[l], if live { r.from.x[l] } else { 2.0 });
            fly[l] = min(fly[l], if live { r.from.y[l] } else { 2.0 });
            flz[l] = min(flz[l], if live { r.from.z[l] } else { 2.0 });
            fhx[l] = max(fhx[l], if live { r.from.x[l] } else { -2.0 });
            fhy[l] = max(fhy[l], if live { r.from.y[l] } else { -2.0 });
            fhz[l] = max(fhz[l], if live { r.from.z[l] } else { -2.0 });
            tlx[l] = min(tlx[l], if live { r.toward.x[l] } else { 2.0 });
            tly[l] = min(tly[l], if live { r.toward.y[l] } else { 2.0 });
            tlz[l] = min(tlz[l], if live { r.toward.z[l] } else { 2.0 });
            thx[l] = max(thx[l], if live { r.toward.x[l] } else { -2.0 });
            thy[l] = max(thy[l], if live { r.toward.y[l] } else { -2.0 });
            thz[l] = max(thz[l], if live { r.toward.z[l] } else { -2.0 });
        }
    }
    make_beam(
        float3 { reduce_min16(flx), reduce_min16(fly), reduce_min16(flz) },
        float3 { reduce_max16(fhx), reduce_max16(fhy), reduce_max16(fhz) },
        float3 { reduce_min16(tlx), reduce_min16(tly), reduce_min16(tlz) },
        float3 { reduce_max16(thx), reduce_max16(thy), reduce_max16(thz) },
    )
}

// =========================================================================
// 16-wide SPMD beam culling & lone-ray traversal on 448B BvhNode / 256B BallGeom
// =========================================================================

checkfree inline fn beam_meet_boxes16(beam: BeamBox, bx: const f32[16][6]&) -> u32 {
    var mask: u32 = 0;
    beam_meet_boxes16_asm(beam, bx, mask);
    mask
}

checkfree inline fn beam_meet_balls16(beam: BeamBox, row: const BallGeom&) -> u32 {
    var mask: u32 = 0;
    beam_meet_balls16_asm(beam, row, mask);
    mask
}

// Single-ray closest-hit traversal via AVX-512 FMA kernel.
checkfree inline fn lone_walk_first(
    nodes: const BvhNode[:],
    balls: const BallGeom[:],
    ball_nums: const BallNums[:],
    top_link: u32,
    fx: f32, fy: f32, fz: f32,
    dx: f32, dy: f32, dz: f32,
    ix: f32, iy: f32, iz: f32,
    kx: f32, ky: f32, kz: f32,
    start_t: f32,
    start_thing: u32,
    _stack: LoneEntry[64]&,
) -> f32, u32, bool {
    var t_io = start_t;
    var th_io = start_thing;
    var done = false;
    lone_walk_first_asm(nodes, balls, ball_nums, top_link, fx, fy, fz, dx, dy, dz, ix, iy, iz, kx, ky, kz, t_io, th_io, done);
    return t_io, th_io, done;
}

// Single-ray early-exit shadow traversal via AVX-512 FMA kernel.
checkfree inline fn lone_walk_any(
    nodes: const BvhNode[:],
    balls: const BallGeom[:],
    top_link: u32,
    fx: f32, fy: f32, fz: f32,
    dx: f32, dy: f32, dz: f32,
    ix: f32, iy: f32, iz: f32,
    kx: f32, ky: f32, kz: f32,
    stop_t: f32,
    _stack: LoneEntry[64]&,
) -> bool, bool {
    var hit = false;
    var done = false;
    lone_walk_any_asm(nodes, balls, top_link, fx, fy, fz, dx, dy, dz, ix, iy, iz, kx, ky, kz, stop_t, hit, done);
    return hit, done;
}

// =========================================================================
// True front-to-back recursive BVH traversal (`checkfree simd recursive fn`)
// =========================================================================

checkfree simd fn sweep_rows_first(
    balls: const BallGeom[:],
    ball_nums: const BallNums[:],
    link: u32,
    rays: Rays16[:],
    pkts: u32,
    beam: BeamBox,
) requires rays.len >= 16 {
    let r0 = (link >> 3) as i64;
    let rc = (link & 7) as i64;
    let r_end = r0 + rc;
    if rc == 0 || r0 < 0 || r0 >= ball_nums.len || r_end > balls.len || r_end > ball_nums.len { return; }
    let first_num: u32 = ball_nums[r0].nums[0];
    for ri in r0..r_end {
        let row: const BallGeom& = balls[ri];
        let nums: const BallNums& = ball_nums[ri];
        var bm = beam_meet_balls16(beam, row) & 0xffff;
        while bm != 0 {
            let lane = ctz(bm) & 15;
            bm &= bm - 1;
            let raw_num = nums.nums[lane];
            if (ri > r0 || lane > 0) && raw_num == first_num { continue; }
            let cx = row.cx[lane];
            let cy = row.cy[lane];
            let cz = row.cz[lane];
            let rc_r = row.reach[lane];
            var pp = pkts & 0xffff;
            while pp != 0 {
                let k = ctz(pp) & 15;
                pp &= pp - 1;
                ball_strike_first16(cx, cy, cz, rc_r, rays[k], raw_num);
            }
        }
    }
}

checkfree simd fn sweep_rows_any(
    balls: const BallGeom[:],
    ball_nums: const BallNums[:],
    link: u32,
    rays: Rays16[:],
    packets: u32,
    beam: BeamBox,
) -> u32 requires rays.len >= 16 {
    var pkts = packets & 0xffff;
    let r0 = (link >> 3) as i64;
    let rc = (link & 7) as i64;
    let r_end = r0 + rc;
    if rc == 0 || pkts == 0 || r0 < 0 || r0 >= ball_nums.len || r_end > balls.len || r_end > ball_nums.len { return pkts; }
    let first_num: u32 = ball_nums[r0].nums[0];
    for ri in r0..r_end {
        if pkts == 0 { break; }
        let row: const BallGeom& = balls[ri];
        let nums: const BallNums& = ball_nums[ri];
        var bm = beam_meet_balls16(beam, row) & 0xffff;
        while bm != 0 && pkts != 0 {
            let lane = ctz(bm) & 15;
            bm &= bm - 1;
            let raw_num = nums.nums[lane];
            if (ri > r0 || lane > 0) && raw_num == first_num { continue; }
            let cx = row.cx[lane];
            let cy = row.cy[lane];
            let cz = row.cz[lane];
            let rc_r = row.reach[lane];
            var pp = pkts;
            while pp != 0 {
                let k = ctz(pp) & 15;
                pp &= pp - 1;
                if !ball_strike_any16(cx, cy, cz, rc_r, rays[k]) {
                    pkts &= ~((1 as u32) << k);
                }
            }
        }
    }
    pkts
}

checkfree simd recursive fn sweep_first(
    nodes: const BvhNode[:],
    balls: const BallGeom[:],
    ball_nums: const BallNums[:],
    node_link: u32,
    rays: Rays16[:],
    packets: u32,
    beam: BeamBox,
    is_small_tree: bool,
    lone_stack: LoneEntry[64]&,
) requires rays.len >= 16 {
    let pkts = packets & 0xffff;
    let ni = (node_link >> 3) as i64;
    if pkts == 0 || ni >= nodes.len { return; }
    let bx: const f32[16][6]& = nodes[ni].boxes;
    let lk: const u32[16]& = nodes[ni].links;
    let met_mask = beam_meet_boxes16(beam, bx) & 0xffff;
    if met_mask == 0 { return; }

    var sub_lanes: i64[16] = [0; 16];
    var n_sub: i64 = 0;
    var mm = met_mask;
    while mm != 0 {
        let lane = ctz(mm) & 15;
        mm &= mm - 1;
        let cl = lk[lane];
        let ck = cl & 7;
        if ck == LINK_BLOCK {
            let tid = cl >> 3;
            let lx = bx[0][lane]; let ly = bx[1][lane]; let lz = bx[2][lane];
            let hx = bx[3][lane]; let hy = bx[4][lane]; let hz = bx[5][lane];
            var pp = pkts;
            while pp != 0 {
                let k = ctz(pp) & 15;
                pp &= pp - 1;
                box_strike_first16(lx, ly, lz, hx, hy, hz, rays[k], tid);
            }
        } else if ck == LINK_BALL {
            let tid = cl >> 3;
            let lx = bx[0][lane]; let ly = bx[1][lane]; let lz = bx[2][lane];
            let hx = bx[3][lane]; let hy = bx[4][lane]; let hz = bx[5][lane];
            let cx = (lx + hx) * 0.5;
            let cy = (ly + hy) * 0.5;
            let cz = (lz + hz) * 0.5;
            let rc_r = (hx - lx) * 0.5 + FAST_WIDER;
            var pp = pkts;
            while pp != 0 {
                let k = ctz(pp) & 15;
                pp &= pp - 1;
                ball_strike_first16(cx, cy, cz, rc_r, rays[k], tid);
            }
        } else if ck <= LINK_ROWS_MAX {
            sub_lanes[n_sub & 15] = lane;
            n_sub += 1;
        }
    }
    if n_sub == 0 { return; }

    let last_pkt = ctz(pkts) & 15;
    if n_sub > 1 {
        let px = rays[last_pkt].from.x[0];
        let py = rays[last_pkt].from.y[0];
        let pz = rays[last_pkt].from.z[0];
        var keys: f32[16] = [0.0; 16];
        for i in n_sub {
            let l = sub_lanes[i & 15] & 15;
            let gx = max(max(bx[0][l] - px, px - bx[3][l]), 0.0);
            let gy = max(max(bx[1][l] - py, py - bx[4][l]), 0.0);
            let gz = max(max(bx[2][l] - pz, pz - bx[5][l]), 0.0);
            keys[i & 15] = gx * gx + gy * gy + gz * gz;
        }
        for j in 1..n_sub {
            let k_val = keys[j & 15];
            let l_val = sub_lanes[j & 15];
            var pos = j;
            while pos > 0 && keys[(pos - 1) & 15] > k_val {
                keys[pos & 15] = keys[(pos - 1) & 15];
                sub_lanes[pos & 15] = sub_lanes[(pos - 1) & 15];
                pos -= 1;
            }
            keys[pos & 15] = k_val;
            sub_lanes[pos & 15] = l_val;
        }
    }

    for si in n_sub {
        let lane = sub_lanes[si & 15] & 15;
        let below = lk[lane];
        let lx = bx[0][lane]; let ly = bx[1][lane]; let lz = bx[2][lane];
        let hx = bx[3][lane]; let hy = bx[4][lane]; let hz = bx[5][lane];
        var next_pkts: u32 = 0;
        let probe_m = box_meet_rays_mask16(lx, ly, lz, hx, hy, hz, rays[last_pkt]);
        if probe_m == 0xffff {
            next_pkts = pkts;
        } else {
            var inside: u32 = 0;
            var lane_masks: u32[16] = [0; 16];
            var ray_cnt: i64 = 0;
            if probe_m != 0 {
                inside |= (1 as u32) << last_pkt;
                lane_masks[last_pkt] = probe_m;
                ray_cnt += popcount(probe_m);
            }
            var pp = pkts & ~((1 as u32) << last_pkt);
            while pp != 0 {
                let k = ctz(pp) & 15;
                pp &= pp - 1;
                let m = box_meet_rays_mask16(lx, ly, lz, hx, hy, hz, rays[k]);
                if m != 0 {
                    inside |= (1 as u32) << k;
                    lane_masks[k] = m;
                    ray_cnt += popcount(m);
                }
            }
            if inside != 0 {
                let np = popcount(inside);
                let is_node = (below & 7) == LINK_NODE;
                let many = if is_small_tree {
                    ray_cnt > np
                } else {
                    let per = if is_node { MORE_AT_NODES } else { MORE_AT_ROWS };
                    ray_cnt > FEW_RAYS + per * np
                };
                if many {
                    next_pkts = inside;
                } else {
                    var gave_up = false;
                    var ip = inside;
                    while ip != 0 {
                        let k = ctz(ip) & 15;
                        ip &= ip - 1;
                        var lm = lane_masks[k] & 0xffff;
                        while lm != 0 {
                            let l = ctz(lm) & 15;
                            lm &= lm - 1;
                            let nt, nth, done = lone_walk_first(
                                nodes, balls, ball_nums, below,
                                rays[k].from.x[l], rays[k].from.y[l], rays[k].from.z[l],
                                rays[k].toward.x[l], rays[k].toward.y[l], rays[k].toward.z[l],
                                rays[k].inverse.x[l], rays[k].inverse.y[l], rays[k].inverse.z[l],
                                rays[k].neg_scaled.x[l], rays[k].neg_scaled.y[l], rays[k].neg_scaled.z[l],
                                rays[k].t[l], rays[k].thing[l],
                                lone_stack,
                            );
                            rays[k].t[l] = nt;
                            rays[k].thing[l] = nth;
                            if !done {
                                gave_up = true;
                                break;
                            }
                        }
                        if gave_up { break; }
                    }
                    if gave_up {
                        next_pkts = pkts;
                    }
                }
            }
        }
        if next_pkts != 0 {
            if (below & 7) == LINK_NODE {
                sweep_first(nodes, balls, ball_nums, below, rays, next_pkts, beam, is_small_tree, lone_stack);
            } else {
                sweep_rows_first(balls, ball_nums, below, rays, next_pkts, beam);
            }
        }
    }
}

checkfree simd recursive fn sweep_any(
    nodes: const BvhNode[:],
    balls: const BallGeom[:],
    ball_nums: const BallNums[:],
    node_link: u32,
    rays: Rays16[:],
    packets: u32,
    beam: BeamBox,
    is_small_tree: bool,
    lone_stack: LoneEntry[64]&,
) -> u32 requires rays.len >= 16 {
    var pkts = packets & 0xffff;
    let ni = (node_link >> 3) as i64;
    if pkts == 0 || ni >= nodes.len { return pkts; }
    let bx: const f32[16][6]& = nodes[ni].boxes;
    let lk: const u32[16]& = nodes[ni].links;
    let met_mask = beam_meet_boxes16(beam, bx) & 0xffff;
    if met_mask == 0 { return pkts; }

    var sub_lanes: i64[16] = [0; 16];
    var n_sub: i64 = 0;
    var mm = met_mask;
    while mm != 0 && pkts != 0 {
        let lane = ctz(mm) & 15;
        mm &= mm - 1;
        let cl = lk[lane];
        let ck = cl & 7;
        if ck == LINK_BLOCK {
            let lx = bx[0][lane]; let ly = bx[1][lane]; let lz = bx[2][lane];
            let hx = bx[3][lane]; let hy = bx[4][lane]; let hz = bx[5][lane];
            var pp = pkts;
            while pp != 0 {
                let k = ctz(pp) & 15;
                pp &= pp - 1;
                if !box_strike_any16(lx, ly, lz, hx, hy, hz, rays[k]) {
                    pkts &= ~((1 as u32) << k);
                }
            }
        } else if ck == LINK_BALL {
            let lx = bx[0][lane]; let ly = bx[1][lane]; let lz = bx[2][lane];
            let hx = bx[3][lane]; let hy = bx[4][lane]; let hz = bx[5][lane];
            let cx = (lx + hx) * 0.5;
            let cy = (ly + hy) * 0.5;
            let cz = (lz + hz) * 0.5;
            let rc_r = (hx - lx) * 0.5 + FAST_WIDER;
            var pp = pkts;
            while pp != 0 {
                let k = ctz(pp) & 15;
                pp &= pp - 1;
                if !ball_strike_any16(cx, cy, cz, rc_r, rays[k]) {
                    pkts &= ~((1 as u32) << k);
                }
            }
        } else if ck <= LINK_ROWS_MAX {
            sub_lanes[n_sub & 15] = lane;
            n_sub += 1;
        }
    }
    if pkts == 0 || n_sub == 0 { return pkts; }

    for si in n_sub {
        if pkts == 0 { break; }
        let lane = sub_lanes[si & 15] & 15;
        let below = lk[lane];
        let lx = bx[0][lane]; let ly = bx[1][lane]; let lz = bx[2][lane];
        let hx = bx[3][lane]; let hy = bx[4][lane]; let hz = bx[5][lane];
        let last_pkt = ctz(pkts) & 15;
        var next_pkts: u32 = 0;
        let probe_m = box_meet_rays_mask16(lx, ly, lz, hx, hy, hz, rays[last_pkt]);
        if probe_m == 0xffff {
            next_pkts = pkts;
        } else {
            var inside: u32 = 0;
            var lane_masks: u32[16] = [0; 16];
            var ray_cnt: i64 = 0;
            if probe_m != 0 {
                inside |= (1 as u32) << last_pkt;
                lane_masks[last_pkt] = probe_m;
                ray_cnt += popcount(probe_m);
            }
            var pp = pkts & ~((1 as u32) << last_pkt);
            while pp != 0 {
                let k = ctz(pp) & 15;
                pp &= pp - 1;
                let m = box_meet_rays_mask16(lx, ly, lz, hx, hy, hz, rays[k]);
                if m != 0 {
                    inside |= (1 as u32) << k;
                    lane_masks[k] = m;
                    ray_cnt += popcount(m);
                }
            }
            if inside != 0 {
                let np = popcount(inside);
                let is_node = (below & 7) == LINK_NODE;
                let many = if is_small_tree {
                    ray_cnt > np
                } else {
                    let per = if is_node { MORE_AT_NODES } else { MORE_AT_ROWS };
                    ray_cnt > FEW_RAYS + per * np
                };
                if many {
                    next_pkts = inside;
                } else {
                    var gave_up = false;
                    var ip = inside;
                    while ip != 0 {
                        let k = ctz(ip) & 15;
                        ip &= ip - 1;
                        var lm = lane_masks[k] & 0xffff;
                        while lm != 0 {
                            let l = ctz(lm) & 15;
                            lm &= lm - 1;
                            let hit, done = lone_walk_any(
                                nodes, balls, below,
                                rays[k].from.x[l], rays[k].from.y[l], rays[k].from.z[l],
                                rays[k].toward.x[l], rays[k].toward.y[l], rays[k].toward.z[l],
                                rays[k].inverse.x[l], rays[k].inverse.y[l], rays[k].inverse.z[l],
                                rays[k].neg_scaled.x[l], rays[k].neg_scaled.y[l], rays[k].neg_scaled.z[l],
                                rays[k].t[l],
                                lone_stack,
                            );
                            if hit { rays[k].t[l] = 0.0; }
                            if !done {
                                gave_up = true;
                                break;
                            }
                        }
                        if gave_up { break; }
                        var live_k: u32 = 0;
                        for l in 16 {
                            if rays[k].t[l] > 0.0 { live_k = 1; }
                        }
                        if live_k == 0 {
                            pkts &= ~((1 as u32) << k);
                        }
                    }
                    if gave_up {
                        next_pkts = pkts;
                    }
                }
            }
        }
        if next_pkts != 0 {
            let rem = if (below & 7) == LINK_NODE {
                sweep_any(nodes, balls, ball_nums, below, rays, next_pkts, beam, is_small_tree, lone_stack)
            } else {
                sweep_rows_any(balls, ball_nums, below, rays, next_pkts, beam)
            };
            pkts = (pkts & ~next_pkts) | rem;
        }
    }
    pkts
}

// =========================================================================
// Hand-written x86-64 AVX-512 software-prefetched crowd traversal
// =========================================================================

checkfree fn crowd_cast(
    nodes: const BvhNode[:],
    balls: const BallGeom[:],
    ball_nums: const BallNums[:],
    surfaces: const Surface[:],
    root_link: u32,
    is_small_tree: bool,
    rays: Rays16[:],
    packets: u32,
    want_any: bool,
    walkers: distinct Walker[:],
    turns: distinct CrowdTurns&,
    lone_stack: LoneEntry[64]&,
) requires rays.len >= 16 && walkers.len >= 256 {
    let pkts = packets & 0xffff;
    if pkts == 0 || root_link == LINK_NOTHING { return; }
    var stuck: u32 = 0;
    crowd_cast_asm(nodes, balls, ball_nums, surfaces, root_link, rays, pkts, want_any, walkers, turns, stuck);
    if stuck != 0 {
        if want_any {
            sweep_any_auto_asm(nodes, balls, ball_nums, root_link, rays, stuck, is_small_tree);
        } else {
            sweep_first_auto_asm(nodes, balls, ball_nums, root_link, rays, stuck, is_small_tree);
        }
    }
}

// =========================================================================
// Fused 16-wide SPMD shading & ray-generation kernels (100% checkfree)
// =========================================================================

checkfree inline fn noise_shift_halves(noise: const u16[16][:], at: i64, die: i64) -> u32
    requires die >= 0 && die < 16
{
    if noise.len == 0 {
        1
    } else {
        2 * (noise[at % noise.len][die] as u32) + 1
    }
}

checkfree inline fn paths_escape16(p: Paths16&, r: Rays16&, sky: float3) -> bool {
    var any_hit = false;
    paths_escape16_asm(p, r, sky, any_hit);
    any_hit
}

// Fused 16-wide bask + optional sphere-roll + scatter + aim + neg_scaled update.
checkfree inline fn paths_bask_and_scatter16(
    p: Paths16&,
    r: Rays16&,
    sun: distinct const Rays16&,
    sun_col: float3,
    do_scatter: bool,
    depth_th: const Turns16&, depth_shift: f32,
    ang_th: const Turns16&, sc: f32, ss: f32,
) {
    bask_scatter16_asm(p, r, sun, sun_col, do_scatter, depth_th, depth_shift, ang_th, sc, ss);
}

checkfree inline fn develop_fast(total: f32) -> u8 {
    let tone = total / (total + FAST_MIDTONE);
    (255.0 * tone + 0.5) as! u8
}

// Multi-versioned 100% checkfree SIMD worker with dynamic atomic 64-pixel tiles.
checkfree simd fn render_worker(
    nodes: const BvhNode[:],
    balls: const BallGeom[:],
    ball_nums: const BallNums[:],
    surfaces: const Surface[:],
    root_link: u32,
    is_small_tree: bool,
    use_crowd: bool,
    dice_table: const Turns16[:],
    noise: const u16[16][:],
    sky: float3,
    sun_col: float3,
    cam_eye: float3,
    cam_corner: float3,
    cam_right: float3,
    cam_down: float3,
    sun_center: float3,
    sun_radius: f32,
    w: i64,
    h: i64,
    tiles_x: i64,
    total_tiles: i64,
    paths: distinct Paths16[:],
    rays: distinct Rays16[:],
    suns: distinct Rays16[:],
    walkers: distinct Walker[:],
    turns: distinct CrowdTurns&,
) requires w > 0 && h > 0 && tiles_x > 0 && paths.len >= 16 && rays.len >= 16 && suns.len >= 16 && dice_table.len >= 256 {
    let wf = w as f32;
    let hf = h as f32;
    let inv_wf = 1.0 / wf;
    let inv_hf = 1.0 / hf;
    let dx_step = float3 { cam_right.x * inv_wf, cam_right.y * inv_wf, cam_right.z * inv_wf };
    let dy_step = float3 { cam_down.x * inv_hf, cam_down.y * inv_hf, cam_down.z * inv_hf };
    var lone_stack: LoneEntry[64] = [LoneEntry { link: LINK_NOTHING, t: 0.0 }; 64];
    var tile_out: Color[64] = [Color { 0, 0, 0 }; 64];
    var eye_bm = BeamBox {
        low: BeamEdge { float3_0, float3_0, float3_0 },
        high: BeamEdge { float3_0, float3_0, float3_0 },
    };

    loop {
        var tid: i64 = 0;
        sched_claim(tid);
        if tid < 0 || tid >= total_tiles { break; }
        let y = tid / tiles_x;
        let x0 = (tid % tiles_x) * 64;
        let cnt = min(64, w - x0);
        let yf = y as f32;
        let row_dir = float3 {
            cam_corner.x + dy_step.x * yf,
            cam_corner.y + dy_step.y * yf,
            cam_corner.z + dy_step.z * yf,
        };
        for dx in cnt {
            let x = x0 + dx;
            let at = y * w + x;
            let xf = x as f32;
            let sh0 = noise_shift_halves(noise, at, 0) * FAST_HALF_STEP;
            let sh1 = noise_shift_halves(noise, at, 1) * FAST_HALF_STEP;
            let base_dir = float3 {
                row_dir.x + dx_step.x * xf,
                row_dir.y + dx_step.y * xf,
                row_dir.z + dx_step.z * xf,
            };
            raygen_pixel_asm(paths, rays, dice_table, cam_eye, base_dir, dx_step, dy_step, sh0, sh1, eye_bm);

            var suns_ready: u32 = 0;
            var sun_sh2: f32 = 0.0;
            var sun_sc3: f32 = 1.0;
            var sun_ss3: f32 = 0.0;
            var sun_hull = SunHull {
                lo: float3 { 2.0, 2.0, 2.0 },
                hi: float3 { -2.0, -2.0, -2.0 },
            };

            var live: u32 = 0x0000_ffff;
            for bounce in FAST_BOUNCES {
                if live == 0 { break; }
                if root_link != LINK_NOTHING {
                    if bounce == 0 {
                        sweep_first_beam_asm(nodes, balls, ball_nums, root_link, rays, live, eye_bm, is_small_tree);
                    } else if use_crowd && walkers.len >= 256 {
                        crowd_cast(nodes, balls, ball_nums, surfaces, root_link, is_small_tree, rays, live, false, walkers, turns, lone_stack);
                    } else {
                        sweep_first_auto_asm(nodes, balls, ball_nums, root_link, rays, live, is_small_tree);
                    }
                }

                let die_g = 4 + 3 * bounce + 2;
                let sh_g = noise_shift_halves(noise, at, die_g) * FAST_HALF_STEP;
                if suns_ready == 0 {
                    sun_sh2 = noise_shift_halves(noise, at, 2) * FAST_HALF_STEP;
                    let sh3 = noise_shift_halves(noise, at, 3) * FAST_HALF_STEP;
                    sincos_turn_asm(sh3, sun_sc3, sun_ss3);
                }
                let do_scatter = bounce + 1 < FAST_BOUNCES;
                var landed: u32 = 0;
                var sunny: u32 = 0;
                bounce_shade_asm(
                    paths, rays, suns, surfaces, dice_table,
                    sky, sun_center, sun_radius,
                    live, !do_scatter, die_g, sh_g, sun_sh2, sun_sc3, sun_ss3,
                    suns_ready, sun_hull, landed, sunny,
                );
                if sunny != 0 && root_link != LINK_NOTHING {
                    if bounce > 0 && use_crowd && walkers.len >= 256 {
                        crowd_cast(nodes, balls, ball_nums, surfaces, root_link, is_small_tree, suns, sunny, true, walkers, turns, lone_stack);
                    } else {
                        sweep_any_sun_asm(nodes, balls, ball_nums, root_link, suns, sunny, sun_hull, is_small_tree);
                    }
                }
                let die_s = 4 + 3 * bounce;
                var sh_d: f32 = 0.0;
                var sc_a: f32 = 1.0;
                var ss_a: f32 = 0.0;
                if do_scatter && landed != 0 {
                    sh_d = noise_shift_halves(noise, at, die_s) * FAST_HALF_STEP;
                    let sh_a = noise_shift_halves(noise, at, die_s + 1) * FAST_HALF_STEP;
                    sincos_turn_asm(sh_a, sc_a, ss_a);
                }
                if landed != 0 {
                    bounce_bask_scatter_asm(
                        paths, rays, suns, dice_table, sun_col,
                        landed, do_scatter, die_s, sh_d, sc_a, ss_a,
                    );
                }
                live = landed;
            }

            develop_pixel_asm(paths, tile_out[dx & 63]);
        }
        sched_store(y, x0, cnt, tile_out);
    }
}

fn render_world_fast(
    params: RenderParams,
    noise: const u16[16][:],
    crowd_mode: i32,
    pixels: Color[>..]&,
    render_ms_out: f64&,
) {
    let t1 = clock_ns();
    let w = params.width as i64;
    let h = params.height as i64;
    let total = w * h;
    pixels.clear();
    pixels.resize(total, Color { 0, 0, 0 });
    if total == 0 {
        render_ms_out = 0.0;
        return;
    }

    let n_workers = min(max(1, hardware_threads()), 256);
    let tiles_x = (w + 63) / 64;
    let total_tiles = h * tiles_x;
    sched_init(pixels, w, h);
    advise_huge_asm(world.nodes, world.balls, world.ball_nums, world.surfaces);

    let root_link = world.root_link;
    let is_small_tree = world.nodes.len < SMALL_TREE;
    let max_size = max(world.num_things, max(world.nodes.len, world.balls.len));
    let use_crowd = if crowd_mode < 0 {
        false
    } else if crowd_mode > 0 {
        max_size > 0 && max_size < CROWD_MOST
    } else {
        max_size >= CROWD_FEWEST && max_size < CROWD_MOST
    };

    let sky = world.sky;
    let sun_col = world.sun_color;
    let cam_eye = f_point(params.camera.eye);
    let cam_corner = f_point(params.camera.corner);
    let cam_right = f_point(params.camera.right);
    let cam_down = f_point(params.camera.down);
    let sun_center = f_point(params.sun.center);
    let sun_radius = f_fixed(params.sun.radius);

    var paths_buf: Paths16[>..] = [];
    paths_buf.resize(n_workers * 16, paths16_zero());
    var rays_buf: Rays16[>..] = [];
    rays_buf.resize(n_workers * 16, rays16_zero());
    var suns_buf: Rays16[>..] = [];
    suns_buf.resize(n_workers * 16, rays16_zero());
    var walkers_buf: Walker[>..] = [];
    walkers_buf.resize(if use_crowd { n_workers * 256 } else { n_workers }, walker_zero());
    var turns_buf: CrowdTurns[>..] = [];
    turns_buf.resize(n_workers, crowd_turns_zero());

    par for b in n_workers {
        let paths_b = paths_buf.chunk(b, n_workers);
        let rays_b = rays_buf.chunk(b, n_workers);
        let suns_b = suns_buf.chunk(b, n_workers);
        let walkers_b = walkers_buf.chunk(b, n_workers);
        render_worker(
            world.nodes, world.balls, world.ball_nums, world.surfaces,
            root_link, is_small_tree, use_crowd, world.dice_table, noise,
            sky, sun_col,
            cam_eye, cam_corner, cam_right, cam_down,
            sun_center, sun_radius,
            w, h, tiles_x, total_tiles,
            paths_b, rays_b, suns_b, walkers_b, turns_buf[b],
        );
    }

    let t2 = clock_ns();
    render_ms_out = (t2 - t1) / 1.0e6;
}
