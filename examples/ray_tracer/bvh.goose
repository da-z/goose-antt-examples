// 8-wide collapsed SAH BVH builder, packed 64-byte surface table, and 16x16
// stratified net-pattern dice table in idiomatic Goose.
//
// Idiomatic Goose memory model highlights:
// - Global `root struct World` owning independent bump-allocated data stacks
//   (`nodes`, `ball_leaves`, `surfaces`, `dice_table`).
// - `ThingId = u32 in world.surfaces` validated once at construction so every
//   surface lookup during shading is statically proven `checkfree`.
// - `BvhNode` packs 8 child boxes and 8 five-byte `ChildLink`s (carrying 4-byte
//   pool-relative references `const BvhNode&<u32 in world.nodes>` and
//   `const BallLeaf&<u32 in world.ball_leaves>`) into one 232-byte contiguous
//   record for a single cache stream and zero bounds checks in traversal.
// - `BallLeaf` stores 1..4 `BallRow`s inline (`BallRow[]`) constructed directly
//   at its destination on `world.ball_leaves`'s data stack with no copy.
// - `Surface` packs shape and paint into one exact 64-byte cache line.
// - Scoped scratch blocks reclaim planning memory in O(1) before emitting nodes.

import std;
import vec;
import math;
import optics;

const FAST_EPSILON: f32 = 3e-5;
const FAST_HALFWAY: f32 = FAST_EPSILON / 2.0;
const FAST_WIDER: f32 = FAST_EPSILON / 6.0;
const FAST_GRAZE: f32 = 0.3 * FAST_EPSILON * FAST_EPSILON;
const FAST_HALF_STEP: f32 = 0.5 / 65536.0;

const MAX_CUTS: i32 = 96;
const GIANT_RATIO: f64 = 1024.0;

const COST_HEAP: f32 = 0.7;
const COST_ROW: f32 = 0.3;
const COST_ONE_BALL: f32 = 0.8;
const COST_ONE_BLOCK: f32 = 0.4;

// 16x16 stratified sampling matrix (Rattle `net.rt`).
let NET_ROWS: u8[16][8] = [
    [0x28, 0xab, 0x43, 0x5b, 0x3d, 0xa9, 0x08, 0x3b, 0xde, 0x86, 0xc0, 0x73, 0xcc, 0x6f, 0x55, 0xb1],
    [0xf4, 0x23, 0x9e, 0x4d, 0xd4, 0xd9, 0xa3, 0xfc, 0xa8, 0xe1, 0x2f, 0x6b, 0x9a, 0xa6, 0x0b, 0x69],
    [0x4e, 0xe6, 0x7f, 0xf3, 0xb5, 0xaa, 0x70, 0xc1, 0x56, 0x4a, 0x3f, 0xb7, 0xef, 0xd7, 0x09, 0xe8],
    [0x2b, 0xc2, 0xb1, 0x37, 0x73, 0x05, 0x69, 0x96, 0x4a, 0xe0, 0xb6, 0x9f, 0x6c, 0xc8, 0xda, 0x1f],
    [0x4b, 0x7f, 0xfd, 0x40, 0xc3, 0x81, 0xde, 0x87, 0xee, 0xcb, 0xcf, 0x8c, 0x08, 0xc0, 0x34, 0x97],
    [0x7d, 0xa0, 0xca, 0xf0, 0x10, 0x08, 0xf4, 0x23, 0x25, 0xdd, 0x19, 0x10, 0x33, 0xa9, 0xfb, 0x74],
    [0x5c, 0x71, 0x96, 0xba, 0x3b, 0x17, 0x76, 0x0c, 0x36, 0xfe, 0x42, 0x19, 0xde, 0xf4, 0xd9, 0xa0],
    [0x82, 0x47, 0xf0, 0x35, 0x0a, 0x10, 0xa9, 0x1a, 0x2d, 0x46, 0x6e, 0x2e, 0x7b, 0x6b, 0x9e, 0x49],
];

const CROWD_FEWEST: i64 = 300_000;
const CROWD_MOST: i64 = 1 << 27;

const LINK_NODE: u32 = 0;
const LINK_ROWS_MAX: u32 = 4;
const LINK_BLOCK: u32 = 5;
const LINK_BALL: u32 = 6;
const LINK_NOTHING: u32 = 7;

struct Turns16 {
    part: f32[16],
    cs: f32[16],
    sn: f32[16],
}

// One thing's packed surface: exact 64 bytes (one cache line).
struct Surface {
    shape: f32[8],
    paint: f32[8],
}

// 16 spheres' geometry only: exact 256 bytes (4 cache lines, no unused IDs in traversal).
struct BallGeom {
    cx: f32[16],
    cy: f32[16],
    cz: f32[16],
    reach: f32[16],
}

// 16 spheres' surface indices: 64 bytes, read only on hit.
struct BallNums {
    nums: u32[16],
}

// Contiguous 16-wide BVH node: 384 B of SoA boxes + 64 B of 32-bit links = 448 B (7 cache lines).
// Flat C-compatible layout so `crowd_asm.h` reads `world.nodes` directly with zero copy.
struct BvhNode {
    boxes: f32[16][6],
    links: u32[16],
}

// Global `root struct` owning the BVH, ball rows, surface table, and dice table.
root struct World {
    nodes: BvhNode[>..] = [],
    balls: BallGeom[>..] = [],
    ball_nums: BallNums[>..] = [],
    surfaces: Surface[>..] = [],
    dice_table: Turns16[>..] = [],
    root_link: u32 = LINK_NOTHING,
    num_things: i64 = 0,
    sky: float3 = float3_0,
    sun_color: float3 = float3_0,
}

var world = World { .. };

inline fn f_fixed(n: i16) -> f32 { n / 32768.0 }
inline fn f_point(p: Point) -> float3 { float3 { f_fixed(p.x), f_fixed(p.y), f_fixed(p.z) } }
inline fn f_color(c: Color) -> float3 { float3 { c.red / 255.0, c.green / 255.0, c.blue / 255.0 } }

inline fn gloss_threshold(gloss: u8) -> f32 {
    let faces = (65536 * (gloss as u32) + 127) / 255;
    faces / 65536.0
}

fn net_thrown(throw: i64, die: i64) -> u32 {
    var b: u8 = 0;
    for row in 8 {
        if ((throw >> row) & 1) == 1 {
            b ^= NET_ROWS[row][die];
        }
    }
    (b as u32) * 256
}

fn build_dice_table() {
    world.dice_table.clear();
    world.dice_table.resize(16 * 16, Turns16 { part: [0.0; 16], cs: [0.0; 16], sn: [0.0; 16] });
    for die in 16 {
        for pkt in 16 {
            var t = Turns16 { part: [0.0; 16], cs: [0.0; 16], sn: [0.0; 16] };
            for lane in 16 {
                let halves = 2 * net_thrown(16 * lane + pkt, die);
                let part = halves * FAST_HALF_STEP;
                let angle: f32 = TAU * part;
                t.part[lane] = part;
                t.cs[lane] = cos(angle);
                t.sn[lane] = sin(angle);
            }
            world.dice_table[die * 16 + pkt] = t;
        }
    }
}

// Compact 16-bit hint used during BVH planning.
struct Hint {
    faces: i16[6],
    size: u16,
    is_round: bool,
}

struct PlanItem {
    number: u32,
    hint: Hint,
}

struct PlanStep {
    lefts: u32,
    skip: u32,
    shares: u8[16],
    is_heap: bool,
}

struct PlanPrice {
    hint: Hint,
    items: u32,
    steps: u32,
    costs: f32[16],
}

struct CutSpec {
    is_size: bool,
    face: i32,
    place: i16,
    area: f32,
}

struct Box1 {
    lx: f32, ly: f32, lz: f32,
    hx: f32, hy: f32, hz: f32,
}

struct Branch {
    bounds: Box1,
    link: u32,
}

inline fn sat_add_i16(a: i16, b: i16) -> i16 {
    let s: i32 = (a as i32) + b;
    if s > 32767 { 32767 }
    else if s < -32768 { -32768 }
    else { s as i16 }
}

inline fn abs_diff_i16(a: i16, b: i16) -> u16 {
    let d: i32 = (a as i32) - b;
    (if d < 0 { -d } else { d }) as u16
}

inline fn hint_of(shape: Shape) -> Hint {
    match shape {
        Ball b => {
            let nr = sat_add_i16(0, -b.radius);
            let f0 = sat_add_i16(b.center.x, nr);
            let f1 = sat_add_i16(b.center.y, nr);
            let f2 = sat_add_i16(b.center.z, nr);
            let f3 = sat_add_i16(b.center.x, b.radius);
            let f4 = sat_add_i16(b.center.y, b.radius);
            let f5 = sat_add_i16(b.center.z, b.radius);
            let sz = max(abs_diff_i16(f0, f3), max(abs_diff_i16(f1, f4), abs_diff_i16(f2, f5)));
            Hint { faces: [f0, f1, f2, f3, f4, f5], size: sz, is_round: true }
        },
        Block blk => {
            let sz = max(
                abs_diff_i16(blk.low.x, blk.high.x),
                max(abs_diff_i16(blk.low.y, blk.high.y), abs_diff_i16(blk.low.z, blk.high.z)),
            );
            Hint {
                faces: [blk.low.x, blk.low.y, blk.low.z, blk.high.x, blk.high.y, blk.high.z],
                size: sz,
                is_round: false,
            }
        },
    }
}

inline fn hint_empty() -> Hint {
    Hint { faces: [32767, 32767, 32767, -32768, -32768, -32768], size: 0, is_round: true }
}

inline fn hint_join(a: Hint, b: Hint) -> Hint {
    Hint {
        faces: [
            min(a.faces[0], b.faces[0]),
            min(a.faces[1], b.faces[1]),
            min(a.faces[2], b.faces[2]),
            max(a.faces[3], b.faces[3]),
            max(a.faces[4], b.faces[4]),
            max(a.faces[5], b.faces[5]),
        ],
        size: max(a.size, b.size),
        is_round: a.is_round && b.is_round,
    }
}

inline fn hint_around(items: const PlanItem[:]) -> Hint {
    var all = hint_empty();
    for i in items.len {
        all = hint_join(all, items[i].hint);
    }
    all
}

inline fn hint_area(h: Hint) -> f32 {
    let sx = (h.faces[3] as f32) - h.faces[0] + 1.0;
    let sy = (h.faces[4] as f32) - h.faces[1] + 1.0;
    let sz = (h.faces[5] as f32) - h.faces[2] + 1.0;
    sx * sy + sy * sz + sz * sx
}

inline fn box1_empty() -> Box1 {
    Box1 { lx: 2.0, ly: 2.0, lz: 2.0, hx: -2.0, hy: -2.0, hz: -2.0 }
}

inline fn box1_join(a: Box1, b: Box1) -> Box1 {
    Box1 {
        lx: min(a.lx, b.lx), ly: min(a.ly, b.ly), lz: min(a.lz, b.lz),
        hx: max(a.hx, b.hx), hy: max(a.hy, b.hy), hz: max(a.hz, b.hz),
    }
}

inline fn box1_around(shape: Shape) -> Box1, bool {
    match shape {
        Ball b => {
            if b.radius < 0 {
                return box1_empty(), false;
            }
            let r = f_fixed(b.radius) + FAST_HALFWAY;
            let cx = f_fixed(b.center.x);
            let cy = f_fixed(b.center.y);
            let cz = f_fixed(b.center.z);
            return Box1 { lx: cx - r, ly: cy - r, lz: cz - r, hx: cx + r, hy: cy + r, hz: cz + r }, true;
        },
        Block blk => {
            if blk.high.x < blk.low.x || blk.high.y < blk.low.y || blk.high.z < blk.low.z {
                return box1_empty(), false;
            }
            return Box1 {
                lx: f_fixed(blk.low.x) - FAST_HALFWAY,
                ly: f_fixed(blk.low.y) - FAST_HALFWAY,
                lz: f_fixed(blk.low.z) - FAST_HALFWAY,
                hx: f_fixed(blk.high.x) + FAST_HALFWAY,
                hy: f_fixed(blk.high.y) + FAST_HALFWAY,
                hz: f_fixed(blk.high.z) + FAST_HALFWAY,
            }, true;
        },
    }
}

inline fn isqrt(n: i64) -> i64 {
    if n <= 0 { return 0; }
    var x = sqrt(n as f64) as i64;
    while (x + 1) * (x + 1) <= n { x += 1; }
    while x * x > n { x -= 1; }
    x
}

// Evaluates 8 candidate split planes simultaneously on pre-extracted face coords `vals[0..n_sample]`.
checkfree simd fn cut_eval_face(
    sample: const Box1[:],
    vals: const f32[:],
    n_sample: i64,
    lo: f32,
    hi: f32,
    in_rows: bool,
) -> f32[8], f32[8]
    requires n_sample >= 0 && n_sample <= sample.len && n_sample <= vals.len
{
    let tries: f32[8] = [0.01, 0.15, 0.29, 0.43, 0.57, 0.71, 0.85, 0.99];
    var places: f32[8] = [0.0; 8];
    var costs: f32[8] = [1.0e30; 8];
    if !(lo < hi) {
        return places, costs;
    }
    let span = hi - lo;
    for lane in 8 {
        places[lane] = lo + span * tries[lane];
    }
    simd for lane in 8 {
        let pl = places[lane];
        var llx: f32 = 32768.0; var lly: f32 = 32768.0; var llz: f32 = 32768.0;
        var lhx: f32 = -32768.0; var lhy: f32 = -32768.0; var lhz: f32 = -32768.0;
        var rlx: f32 = 32768.0; var rly: f32 = 32768.0; var rlz: f32 = 32768.0;
        var rhx: f32 = -32768.0; var rhy: f32 = -32768.0; var rhz: f32 = -32768.0;
        var lc: f32 = 0.0;
        var rc: f32 = 0.0;
        for i in n_sample {
            let s = sample[i];
            if vals[i] < pl {
                if s.lx < llx { llx = s.lx; }
                if s.ly < lly { lly = s.ly; }
                if s.lz < llz { llz = s.lz; }
                if s.hx > lhx { lhx = s.hx; }
                if s.hy > lhy { lhy = s.hy; }
                if s.hz > lhz { lhz = s.hz; }
                lc += 1.0;
            } else {
                if s.lx < rlx { rlx = s.lx; }
                if s.ly < rly { rly = s.ly; }
                if s.lz < rlz { rlz = s.lz; }
                if s.hx > rhx { rhx = s.hx; }
                if s.hy > rhy { rhy = s.hy; }
                if s.hz > rhz { rhz = s.hz; }
                rc += 1.0;
            }
        }
        let lsx = lhx - llx + 1.0; let lsy = lhy - lly + 1.0; let lsz = lhz - llz + 1.0;
        let la = lsx * lsy + lsy * lsz + lsz * lsx;
        let rsx = rhx - rlx + 1.0; let rsy = rhy - rly + 1.0; let rsz = rhz - rlz + 1.0;
        let ra = rsx * rsy + rsy * rsz + rsz * rsx;
        var lc2 = lc;
        var rc2 = rc;
        if in_rows {
            let large: f32 = 1.0e8;
            lc2 = (lc + 3.5 + large) - large;
            rc2 = (rc + 3.5 + large) - large;
        }
        costs[lane] = la * sqrt(lc2 * sqrt(lc2)) + ra * sqrt(rc2 * sqrt(rc2));
    }
    return places, costs;
}

fn cut_best_with(items: const PlanItem[:], is_first: bool, sample: Box1[:]) -> CutSpec {
    assert(sample.len >= 256);
    if is_first && items.len > 0 {
        var sum: f64 = 0.0;
        var most: f32 = 0.0;
        for i in items.len {
            let a = hint_area(items[i].hint);
            sum += a;
            if a > most { most = a; }
        }
        let thresh = (GIANT_RATIO * sum / items.len) as f32;
        if thresh < most {
            return CutSpec { is_size: true, face: 0, place: 0, area: thresh };
        }
    }
    let step = isqrt(items.len) / 16 + 1;
    var n_sample: i64 = 0;
    var pos: i64 = 0;
    while pos < items.len && n_sample < 256 {
        let end = min(pos + step, items.len);
        var largest = items[pos].hint;
        for j in (pos + 1)..end {
            if largest.size < items[j].hint.size {
                largest = items[j].hint;
            }
        }
        sample[n_sample] = Box1 {
            lx: largest.faces[0], ly: largest.faces[1], lz: largest.faces[2],
            hx: largest.faces[3], hy: largest.faces[4], hz: largest.faces[5],
        };
        n_sample += 1;
        pos = end;
    }
    let in_rows = items.len < 256 && hint_around(items).is_round;
    var best = CutSpec { is_size: false, face: 0, place: 0, area: 0.0 };
    var lowest: f32 = 1.0e38;
    var vals: f32[256] = [0.0; 256];
    for face: i32 in 0..6 {
        var lo: f32 = 1.0e30;
        var hi: f32 = -1.0e30;
        if face == 0 {
            for i in n_sample { let v = sample[i].lx; vals[i] = v; if v < lo { lo = v; } if v > hi { hi = v; } }
        } else if face == 1 {
            for i in n_sample { let v = sample[i].ly; vals[i] = v; if v < lo { lo = v; } if v > hi { hi = v; } }
        } else if face == 2 {
            for i in n_sample { let v = sample[i].lz; vals[i] = v; if v < lo { lo = v; } if v > hi { hi = v; } }
        } else if face == 3 {
            for i in n_sample { let v = sample[i].hx; vals[i] = v; if v < lo { lo = v; } if v > hi { hi = v; } }
        } else if face == 4 {
            for i in n_sample { let v = sample[i].hy; vals[i] = v; if v < lo { lo = v; } if v > hi { hi = v; } }
        } else {
            for i in n_sample { let v = sample[i].hz; vals[i] = v; if v < lo { lo = v; } if v > hi { hi = v; } }
        }
        if lo < hi {
            let places, costs = cut_eval_face(sample, vals, n_sample, lo, hi, in_rows);
            for lane in 8 {
                if costs[lane] < lowest {
                    lowest = costs[lane];
                    best = CutSpec {
                        is_size: false,
                        face: face,
                        place: ceil(places[lane]) as i16,
                        area: 0.0,
                    };
                }
            }
        }
    }
    best
}

fn cut_best(items: const PlanItem[:], is_first: bool) -> CutSpec {
    var sample: Box1[256] = [Box1 { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 }; 256];
    cut_best_with(items, is_first, sample)
}

checkfree fn split_items(items: PlanItem[:], cut: CutSpec, may_cut: bool) -> i64 {
    let count = items.len;
    var lefts: i64 = 0;
    if cut.is_size {
        for i in count {
            if cut.area < hint_area(items[i].hint) {
                if lefts < count {
                    let tmp = items[lefts];
                    items[lefts] = items[i];
                    items[i] = tmp;
                    lefts += 1;
                }
            }
        }
    } else {
        let f = cut.face;
        let pl = cut.place;
        for i in count {
            let h = items[i].hint;
            let v = if f == 0 { h.faces[0] }
                    else if f == 1 { h.faces[1] }
                    else if f == 2 { h.faces[2] }
                    else if f == 3 { h.faces[3] }
                    else if f == 4 { h.faces[4] }
                    else { h.faces[5] };
            if v < pl {
                if lefts < count {
                    let tmp = items[lefts];
                    items[lefts] = items[i];
                    items[i] = tmp;
                    lefts += 1;
                }
            }
        }
    }
    if may_cut && lefts > 0 && lefts < count { lefts } else { count / 2 }
}

inline fn price_is_small(items: const PlanItem[:]) -> bool {
    items.len <= 2 || (items.len <= 8 && hint_around(items).is_round)
}

inline fn price_or_whole_one(p: PlanPrice, step_in: PlanStep, is_narrow: bool) -> PlanPrice, PlanStep {
    let a = hint_area(p.hint);
    var costs = p.costs;
    var shares = step_in.shares;
    let last: i64 = if is_narrow { 7 } else { 15 };
    let node_cost = a + costs[last];
    let rows_needed = ((p.items + 15) / 16) as f32;
    let heap_cost = a * (COST_HEAP + COST_ROW * rows_needed);
    let is_heap = p.hint.is_round && p.items <= 32 && heap_cost < node_cost;
    let whole = if is_heap { heap_cost } else { node_cost };
    for k in 16 {
        if whole < costs[k] {
            costs[k] = whole;
            shares[k] = 0;
        }
    }
    shares[0] = step_in.shares[last];
    return PlanPrice { hint: p.hint, items: p.items, steps: p.steps, costs: costs },
           PlanStep { lefts: step_in.lefts, skip: step_in.skip, shares: shares, is_heap: is_heap };
}

inline fn price_uncut_one(items: const PlanItem[:], is_narrow: bool) -> PlanPrice, PlanStep {
    var apart: f32 = 0.0;
    for i in items.len {
        let w = if items[i].hint.is_round { COST_ONE_BALL } else { COST_ONE_BLOCK };
        apart += hint_area(items[i].hint) * w;
    }
    var costs: f32[16] = [1.0e38; 16];
    let start_k = if items.len > 0 { min(items.len - 1, 15) } else { 0 };
    for k in start_k..16 {
        costs[k] = apart;
    }
    let p = PlanPrice {
        hint: hint_around(items),
        items: items.len as u32,
        steps: 1,
        costs: costs,
    };
    return price_or_whole_one(p, PlanStep { lefts: 0, skip: 0, shares: [1; 16], is_heap: false }, is_narrow);
}

inline fn price_both_one(left: PlanPrice, right: PlanPrice, has_giants: bool, is_narrow: bool) -> PlanPrice, PlanStep {
    var costs: f32[16] = [1.0e38; 16];
    var shares: u8[16] = [0; 16];
    let lim: i64 = if is_narrow { 8 } else { 16 };
    if has_giants {
        for k in 1..lim {
            let c = left.costs[0] + right.costs[k - 1];
            if c < costs[k] {
                costs[k] = c;
                shares[k] = 1;
            }
        }
    } else {
        for k in 1..lim {
            var best_c: f32 = 1.0e38;
            var best_s: u8 = 0;
            for own in 0..k {
                let c = left.costs[own] + right.costs[k - 1 - own];
                if c < best_c {
                    best_c = c;
                    best_s = (own + 1) as u8;
                }
            }
            costs[k] = best_c;
            shares[k] = best_s;
        }
    }
    let p = PlanPrice {
        hint: hint_join(left.hint, right.hint),
        items: left.items + right.items,
        steps: left.steps + right.steps + 1,
        costs: costs,
    };
    return price_or_whole_one(
        p,
        PlanStep { lefts: left.items, skip: right.steps, shares: shares, is_heap: false },
        is_narrow,
    );
}

struct PlanFrame {
    lo: i64,
    hi: i64,
    cuts: i32,
    state: u8,
    has_giants: bool,
}

// Iterative postorder SAH planner for one contiguous slice of `items`.
fn plan_subtree(
    items: PlanItem[:],
    cuts_start: i32,
    is_root: bool,
    is_narrow: bool,
    steps: PlanStep[:],
    frames: PlanFrame[:],
    prices: PlanPrice[:],
    sample: Box1[:],
) -> PlanPrice, i64 {
    assert(frames.len >= 220 && prices.len >= 110 && sample.len >= 256);
    var fsp: i64 = 1;
    var psp: i64 = 0;
    var step_len: i64 = 0;
    frames[0] = PlanFrame { lo: 0, hi: items.len, cuts: cuts_start, state: 0, has_giants: false };
    var first_call = is_root;
    while fsp > 0 {
        fsp -= 1;
        let fr = frames[fsp];
        if fr.state == 0 {
            let sub = items[fr.lo..fr.hi];
            if sub.len < 2 || price_is_small(sub) {
                let p, st = price_uncut_one(sub, is_narrow);
                assert(step_len < steps.len);
                steps[step_len] = st;
                step_len += 1;
                prices[psp] = p;
                psp += 1;
            } else {
                let cut = cut_best_with(sub, first_call, sample);
                first_call = false;
                let mid = fr.lo + split_items(sub, cut, fr.cuts > 0);
                let nc = if fr.cuts > 0 { fr.cuts - 1 } else { 0 };
                frames[fsp] = PlanFrame { lo: fr.lo, hi: fr.hi, cuts: nc, state: 1, has_giants: cut.is_size };
                frames[fsp + 1] = PlanFrame { lo: mid, hi: fr.hi, cuts: nc, state: 0, has_giants: false };
                frames[fsp + 2] = PlanFrame { lo: fr.lo, hi: mid, cuts: nc, state: 0, has_giants: false };
                fsp += 3;
            }
        } else {
            let right_p = prices[psp - 1];
            let left_p = prices[psp - 2];
            psp -= 2;
            let p, st = price_both_one(left_p, right_p, fr.has_giants, is_narrow);
            assert(step_len < steps.len);
            steps[step_len] = st;
            step_len += 1;
            prices[psp] = p;
            psp += 1;
        }
    }
    return prices[0], step_len;
}

struct TopNode {
    lo: i64,
    hi: i64,
    cuts: i32,
    left_node: i32,
    right_node: i32,
    bucket: i32,
    has_giants: bool,
    step: PlanStep,
}

recursive fn stitch_top_prices(
    nid: i32,
    top_nodes: TopNode[256]&,
    bucket_prices: const PlanPrice[128]&,
    is_narrow: bool,
) -> PlanPrice {
    let tn = top_nodes[nid];
    if tn.bucket >= 0 {
        return bucket_prices[tn.bucket];
    }
    let lp = stitch_top_prices(tn.left_node, top_nodes, bucket_prices, is_narrow);
    let rp = stitch_top_prices(tn.right_node, top_nodes, bucket_prices, is_narrow);
    let combined, st = price_both_one(lp, rp, tn.has_giants, is_narrow);
    top_nodes[nid].step = st;
    return combined;
}

inline fn branch_nothing() -> Branch {
    Branch { bounds: Box1 { 99.0, 99.0, 99.0, 99.0, 99.0, 99.0 }, link: LINK_NOTHING }
}

inline fn branch_leaf(things: const Thing[:], number: u32) -> Branch, bool {
    let idx = number as i64;
    if idx >= things.len {
        return branch_nothing(), false;
    }
    let shape = things[idx].shape;
    let bounds, ok = box1_around(shape);
    if !ok {
        return branch_nothing(), false;
    }
    let kind: u32 = match shape {
        Ball _ => LINK_BALL,
        Block _ => LINK_BLOCK,
    };
    return Branch { bounds: bounds, link: (number << 3) | kind }, true;
}

fn adopt_node_link(branches: const Branch[:]) -> u32 {
    var bx: f32[16][6] = [[99.0; 16]; 6];
    var lk: u32[16] = [LINK_NOTHING; 16];
    for lane in 16 {
        if lane < branches.len {
            let br = branches[lane];
            bx[0][lane] = br.bounds.lx;
            bx[1][lane] = br.bounds.ly;
            bx[2][lane] = br.bounds.lz;
            bx[3][lane] = br.bounds.hx;
            bx[4][lane] = br.bounds.hy;
            bx[5][lane] = br.bounds.hz;
            lk[lane] = br.link;
        }
    }
    let node_idx = world.nodes.len as u32;
    world.nodes.push(BvhNode { boxes: bx, links: lk });
    (node_idx << 3) | LINK_NODE
}

fn adopt_node(branches: const Branch[:]) -> Branch {
    let lnk = adopt_node_link(branches);
    var hull = box1_empty();
    for lane in branches.len {
        hull = box1_join(hull, branches[lane].bounds);
    }
    Branch { bounds: hull, link: lnk }
}

fn adopt_ball_rows(balls: const Branch[:]) -> Branch {
    assert(balls.len > 0 && balls.len <= 32);
    let first_row = world.balls.len as u32;
    let count = (balls.len + 15) / 16;
    let first_b = balls[0];
    for r in count {
        var cx: f32[16] = [0.0; 16];
        var cy: f32[16] = [0.0; 16];
        var cz: f32[16] = [0.0; 16];
        var reach: f32[16] = [0.0; 16];
        var nums: u32[16] = [0; 16];
        for lane in 16 {
            let idx = r * 16 + lane;
            let br = if idx < balls.len { balls[idx] } else { first_b };
            cx[lane] = (br.bounds.lx + br.bounds.hx) * 0.5;
            cy[lane] = (br.bounds.ly + br.bounds.hy) * 0.5;
            cz[lane] = (br.bounds.lz + br.bounds.hz) * 0.5;
            reach[lane] = (br.bounds.hx - br.bounds.lx) * 0.5 + FAST_WIDER;
            nums[lane] = br.link >> 3;
        }
        world.balls.push(BallGeom { cx: cx, cy: cy, cz: cz, reach: reach });
        world.ball_nums.push(BallNums { nums: nums });
    }
    var hull = box1_empty();
    for i in balls.len {
        hull = box1_join(hull, balls[i].bounds);
    }
    Branch { bounds: hull, link: (first_row << 3) | (count as u32) }
}

inline fn within_split(wanted: i64, count: i64) -> i64 {
    if wanted > 0 && wanted < count { wanted } else { count / 2 }
}

// Collapses the binary plan into 8-wide (small scenes) or 16-wide (large scenes)
// contiguous BVH nodes and 1..2-row 16-wide sphere leaves.
recursive fn builder_fit(
    things: const Thing[:],
    steps: const PlanStep[:],
    items: const PlanItem[:],
    end_step: i64,
    room: i64,
    max_room: i64,
) -> Branch[16], i64 {
    var out: Branch[16] = [branch_nothing(); 16];
    let at = if end_step > 0 { end_step - 1 } else { 0 };
    var step = PlanStep { 0, 0, [0; 16], false };
    var share: i64 = 0;
    if at < steps.len {
        step = steps[at];
        let si = if room > 0 && room < max_room { room - 1 } else { 0 };
        share = step.shares[si];
    }
    let leaf_limit = if share > 0 && step.lefts == 0 { room } else { 1 };
    if items.len <= leaf_limit {
        var n: i64 = 0;
        for i in items.len {
            let br, ok = branch_leaf(things, items[i].number);
            if ok && n < 16 {
                out[n] = br;
                n += 1;
            }
        }
        return out, n;
    }
    let need_room = if share == 0 { max_room } else { 2 };
    if room < need_room {
        if step.is_heap && items.len <= 32 {
            var balls: Branch[32] = [branch_nothing(); 32];
            var nb: i64 = 0;
            var all_balls = true;
            for i in items.len {
                let br, ok = branch_leaf(things, items[i].number);
                if ok {
                    if (br.link & 7) == LINK_BALL {
                        balls[nb] = br;
                        nb += 1;
                    } else {
                        all_balls = false;
                        break;
                    }
                }
            }
            if all_balls && nb > 0 {
                out[0] = adopt_ball_rows(balls[..nb]);
                return out, 1;
            }
        }
        let below, nb = builder_fit(things, steps, items, end_step, max_room, max_room);
        out[0] = adopt_node(below[..nb]);
        return out, 1;
    }
    let mid = within_split(step.lefts, items.len);
    let own = within_split(share, room);
    let left_end = if at > step.skip { at - step.skip } else { 0 };
    let first, n1 = builder_fit(things, steps, items[..mid], left_end, own, max_room);
    let second, n2 = builder_fit(things, steps, items[mid..], at, room - own, max_room);
    for i in n1 { out[i] = first[i]; }
    for j in n2 { out[n1 + j] = second[j]; }
    return out, n1 + n2;
}

// Emits directly from `top_nodes` + per-bucket `sub_steps` with zero `steps` copy.
recursive fn builder_fit_top(
    nid: i32,
    things: const Thing[:],
    top_nodes: const TopNode[256]&,
    sub_steps: const PlanStep[:],
    step_bounds: const i64[129]&,
    bucket_step_counts: const i64[128]&,
    items: const PlanItem[:],
    room: i64,
    max_room: i64,
) -> Branch[16], i64 {
    let tn = top_nodes[nid];
    if tn.bucket >= 0 {
        let b = tn.bucket;
        let st = step_bounds[b];
        let cnt = bucket_step_counts[b];
        return builder_fit(things, sub_steps[st..(st + cnt)], items[tn.lo..tn.hi], cnt, room, max_room);
    }
    var out: Branch[16] = [branch_nothing(); 16];
    let step = tn.step;
    let si = if room > 0 && room < max_room { room - 1 } else { 0 };
    let share = step.shares[si] as i64;
    let need_room = if share == 0 { max_room } else { 2 };
    if room < need_room {
        let below, nb = builder_fit_top(nid, things, top_nodes, sub_steps, step_bounds, bucket_step_counts, items, max_room, max_room);
        out[0] = adopt_node(below[..nb]);
        return out, 1;
    }
    let own = within_split(share, room);
    let first, n1 = builder_fit_top(tn.left_node, things, top_nodes, sub_steps, step_bounds, bucket_step_counts, items, own, max_room);
    let second, n2 = builder_fit_top(tn.right_node, things, top_nodes, sub_steps, step_bounds, bucket_step_counts, items, room - own, max_room);
    for i in n1 { out[i] = first[i]; }
    for j in n2 { out[n1 + j] = second[j]; }
    return out, n1 + n2;
}

fn plan_workers_par(
    items: PlanItem[:],
    item_bounds: const i64[:],
    sub_steps: distinct PlanStep[:],
    step_bounds: const i64[:],
    bucket_cuts: const i32[:],
    bucket_prices: distinct PlanPrice[:],
    bucket_step_counts: distinct i64[:],
    wb: const i64[:],
    w_item_b: const i64[:],
    w_step_b: const i64[:],
    frames_buf: distinct PlanFrame[:],
    prices_buf: distinct PlanPrice[:],
    samples_buf: distinct Box1[:],
    n_workers: i64,
    is_narrow: bool,
) {
    assert(wb.len >= n_workers + 1 && w_item_b.len >= n_workers + 1 && w_step_b.len >= n_workers + 1);
    assert(frames_buf.len == n_workers * 220 && prices_buf.len == n_workers * 110 && samples_buf.len == n_workers * 256);
    par for w in n_workers {
        let my_items_all = items.chunk_at(w_item_b, w);
        let my_steps_all = sub_steps.chunk_at(w_step_b, w);
        let my_prices_out = bucket_prices.chunk_at(wb, w);
        let my_counts_out = bucket_step_counts.chunk_at(wb, w);
        let my_frames = frames_buf.chunk(w, n_workers);
        let my_prices = prices_buf.chunk(w, n_workers);
        let my_sample = samples_buf.chunk(w, n_workers);
        let b0 = wb[w];
        let b1 = wb[w + 1];
        let base_item = w_item_b[w];
        let base_step = w_step_b[w];
        for bi in 0..(b1 - b0) {
            let b = b0 + bi;
            let ilo = item_bounds[b] - base_item;
            let ihi = item_bounds[b + 1] - base_item;
            let slo = step_bounds[b] - base_step;
            let shi = step_bounds[b + 1] - base_step;
            let p, cnt = plan_subtree(
                my_items_all[ilo..ihi], bucket_cuts[b], false, is_narrow,
                my_steps_all[slo..shi], my_frames, my_prices, my_sample,
            );
            my_prices_out[bi] = p;
            my_counts_out[bi] = cnt;
        }
    }
}

fn prepare_items_par(
    things: const Thing[:],
    items: distinct PlanItem[:],
) {
    let n = things.len;
    assert(items.len == n);
    par for i in n {
        items[i] = PlanItem { number: i as u32, hint: hint_of(things[i].shape) };
    }
}

fn fill_surfaces_par(
    things: const Thing[:],
    surfaces: distinct Surface[:],
) {
    let n = things.len;
    assert(surfaces.len >= n);
    par for i in n {
        let th = things[i];
        let b, ok = box1_around(th.shape);
        let bounds = if ok { b } else { box1_empty() };
        let is_ball: f32 = match th.shape {
            Ball _ => 1.0,
            Block _ => 0.0,
        };
        let col = f_color(th.color);
        let glw = f_color(th.glow);
        surfaces[i] = Surface {
            shape: [
                bounds.lx, bounds.ly, bounds.lz,
                bounds.hx, bounds.hy, bounds.hz,
                is_ball, gloss_threshold(th.gloss),
            ],
            paint: [col.x, col.y, col.z, glw.x, glw.y, glw.z, 0.0, 0.0],
        };
    }
}

fn build_world(scene: const Scene&, force_wide: bool) {
    let n = scene.things.len;
    world.num_things = n;
    world.sky = f_color(scene.sky);
    world.sun_color = f_color(scene.sun.color);
    world.nodes.clear();
    world.balls.clear();
    world.ball_nums.clear();
    world.root_link = LINK_NOTHING;
    build_dice_table();

    if n == 0 {
        let empty_surf = Surface { shape: [0.0; 8], paint: [0.0; 8] };
        if world.surfaces.len == 0 {
            world.surfaces.push(empty_surf);
        }
        return;
    }

    let is_narrow = !force_wide && n >= 64 && n < CROWD_FEWEST;
    let max_room: i64 = if is_narrow { 8 } else { 16 };

    // Build BVH inside a nested scope so `items` and `sub_steps` (~800 MiB on
    // `hall`) rewind in O(1) BEFORE `world.surfaces` (~730 MiB) is allocated.
    {
        var items: PlanItem[>..] = [];
        items.resize(n, PlanItem { 0, hint_empty() });
        prepare_items_par(scene.things, items);

        if n < 8192 {
            var steps: PlanStep[>..] = [];
            steps.resize(max(2 * n + 4, 8), PlanStep { 0, 0, [0; 16], false });
            var step_len: i64 = 0;
            {
                var frs: PlanFrame[220] = [PlanFrame { 0, 0, 0, 0, false }; 220];
                var prs: PlanPrice[110] = [PlanPrice { hint_empty(), 0, 0, [1.0e38; 16] }; 110];
                var smp: Box1[256] = [Box1 { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 }; 256];
                let _, sl = plan_subtree(items, MAX_CUTS, true, is_narrow, steps, frs, prs, smp);
                step_len = sl;
            }
            let top, ntop = builder_fit(scene.things, steps[..step_len], items, step_len, max_room, max_room);
            if ntop > 0 {
                world.root_link = adopt_node_link(top[..ntop]);
            }
        } else {
            let blank_step = PlanStep { 0, 0, [0; 16], false };
            var top_nodes: TopNode[256] = [TopNode { 0, 0, 0, -1, -1, -1, false, blank_step }; 256];
            var num_top: i32 = 1;
            top_nodes[0] = TopNode { lo: 0, hi: n, cuts: MAX_CUTS, left_node: -1, right_node: -1, bucket: -1, has_giants: false, step: blank_step };
            let worth = max(n / 128, 1024);

            var num_leaves: i32 = 1;
            while num_leaves < 128 && num_top + 2 <= 256 {
                var best_id: i32 = -1;
                var best_len: i64 = worth * 2;
                for id: i32 in 0..num_top {
                    let tn = top_nodes[id];
                    if tn.left_node < 0 && tn.cuts > 0 {
                        let len = tn.hi - tn.lo;
                        if len > best_len && !price_is_small(items[tn.lo..tn.hi]) {
                            best_len = len;
                            best_id = id;
                        }
                    }
                }
                if best_id < 0 { break; }
                let tn = top_nodes[best_id];
                let sub = items[tn.lo..tn.hi];
                let cut = cut_best(sub, best_id == 0);
                let mid = tn.lo + split_items(sub, cut, tn.cuts > 0);
                let lid = num_top;
                let rid = num_top + 1;
                num_top += 2;
                num_leaves += 1;
                top_nodes[best_id].left_node = lid;
                top_nodes[best_id].right_node = rid;
                top_nodes[best_id].has_giants = cut.is_size;
                top_nodes[lid] = TopNode { lo: tn.lo, hi: mid, cuts: tn.cuts - 1, left_node: -1, right_node: -1, bucket: -1, has_giants: false, step: blank_step };
                top_nodes[rid] = TopNode { lo: mid, hi: tn.hi, cuts: tn.cuts - 1, left_node: -1, right_node: -1, bucket: -1, has_giants: false, step: blank_step };
            }

            var leaf_ids: i32[128] = [0; 128];
            var num_buckets: i64 = 0;
            var stack: i32[256] = [0; 256];
            var sp: i64 = 1;
            stack[0] = 0;
            while sp > 0 {
                sp -= 1;
                let id = stack[sp];
                if top_nodes[id].left_node < 0 {
                    top_nodes[id].bucket = num_buckets as i32;
                    leaf_ids[num_buckets] = id;
                    num_buckets += 1;
                } else {
                    stack[sp] = top_nodes[id].right_node;
                    sp += 1;
                    stack[sp] = top_nodes[id].left_node;
                    sp += 1;
                }
            }

            var item_bounds: i64[129] = [0; 129];
            var step_bounds: i64[129] = [0; 129];
            var bucket_cuts: i32[128] = [0; 128];
            var total_sub_steps: i64 = 0;
            for b in num_buckets {
                let tn = top_nodes[leaf_ids[b]];
                item_bounds[b] = tn.lo;
                bucket_cuts[b] = tn.cuts;
                step_bounds[b] = total_sub_steps;
                let cap = max(2 * (tn.hi - tn.lo) + 2, 4);
                total_sub_steps += cap;
            }
            item_bounds[num_buckets] = n;
            step_bounds[num_buckets] = total_sub_steps;

            // Partition contiguous buckets across workers targeting exact equal item counts.
            let n_workers = min(num_buckets, min(max(1, hardware_threads()), 64));
            var wb: i64[65] = [0; 65];
            var w_item_b: i64[65] = [0; 65];
            var w_step_b: i64[65] = [0; 65];
            wb[0] = 0;
            var cur_b: i64 = 0;
            for wi in 1..n_workers {
                let target = (n * wi) / n_workers;
                let max_b = num_buckets - (n_workers - wi);
                if cur_b < wi { cur_b = wi; }
                while cur_b < max_b && item_bounds[cur_b + 1] <= target {
                    cur_b += 1;
                }
                if cur_b < max_b && (target - item_bounds[cur_b]) > (item_bounds[cur_b + 1] - target) {
                    cur_b += 1;
                }
                wb[wi] = cur_b;
            }
            wb[n_workers] = num_buckets;
            for wi in 0..(n_workers + 1) {
                w_item_b[wi] = item_bounds[wb[wi]];
                w_step_b[wi] = step_bounds[wb[wi]];
            }

            var sub_steps: PlanStep[>..] = [];
            sub_steps.resize(total_sub_steps, blank_step);
            var bucket_prices: PlanPrice[128] = [PlanPrice { hint_empty(), 0, 0, [1.0e38; 16] }; 128];
            var bucket_step_counts: i64[128] = [0; 128];

            {
                var frames_buf: PlanFrame[>..] = [];
                frames_buf.resize(n_workers * 220, PlanFrame { 0, 0, 0, 0, false });
                var prices_buf: PlanPrice[>..] = [];
                prices_buf.resize(n_workers * 110, PlanPrice { hint_empty(), 0, 0, [1.0e38; 16] });
                var samples_buf: Box1[>..] = [];
                samples_buf.resize(n_workers * 256, Box1 { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 });
                plan_workers_par(
                    items,
                    item_bounds[..(num_buckets + 1)],
                    sub_steps,
                    step_bounds[..(num_buckets + 1)],
                    bucket_cuts[..num_buckets],
                    bucket_prices[..num_buckets],
                    bucket_step_counts[..num_buckets],
                    wb[..(n_workers + 1)],
                    w_item_b[..(n_workers + 1)],
                    w_step_b[..(n_workers + 1)],
                    frames_buf,
                    prices_buf,
                    samples_buf,
                    n_workers,
                    is_narrow,
                );
            }

            let _ = stitch_top_prices(0, top_nodes, bucket_prices, is_narrow);
            let top, ntop = builder_fit_top(0, scene.things, top_nodes, sub_steps, step_bounds, bucket_step_counts, items, max_room, max_room);
            if ntop > 0 {
                world.root_link = adopt_node_link(top[..ntop]);
            }
        }
    }

    // Now allocate and fill the 64-byte surface table after planning buffers rewound.
    let empty_surf = Surface { shape: [0.0; 8], paint: [0.0; 8] };
    while world.surfaces.len < n {
        world.surfaces.push(empty_surf);
    }
    fill_surfaces_par(scene.things, world.surfaces);
}
