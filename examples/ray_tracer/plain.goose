// Plain f64 path tracer matching Rattle's `plain` specification step for step.
// Uses `double3` elementwise arithmetic, `checkfree` inner hit loops, and
// precomputed per-shape geometry on a data stack.

import std;
import vec;
import math;
import binary;
import optics;

let PLAIN_EPSILON: f64 = 1e-9;
let PLAIN_HALFWAY: f64 = PLAIN_EPSILON / 2.0;
let PLAIN_TINY: f64 = PLAIN_EPSILON / 32.0;
let PLAIN_TINY_SQ: f64 = PLAIN_TINY * PLAIN_TINY;
let PLAIN_THROWS: i64 = 289;
let PLAIN_BOUNCES: i64 = 4;

inline fn p_fixed(n: i16) -> f64 { n / 32768.0 }
inline fn p_point(p: Point) -> double3 { double3 { p_fixed(p.x), p_fixed(p.y), p_fixed(p.z) } }
inline fn p_fraction(byte: u8) -> f64 { byte / 255.0 }
inline fn p_color(c: Color) -> double3 { double3 { p_fraction(c.red), p_fraction(c.green), p_fraction(c.blue) } }
inline fn p_die(face: u16) -> f64 { (face + 0.5) / 65536.0 }

inline fn p_on_sphere(a: u16, b: u16) -> double3 {
    let z = 1.0 - 2.0 * p_die(a);
    let r = sqrt(1.0 - z * z);
    let angle = TAU * p_die(b);
    double3 { r * cos(angle), r * sin(angle), z }
}

inline fn p_nonzero(x: f64) -> f64 {
    if abs(x) < PLAIN_TINY { PLAIN_TINY } else { x }
}

inline fn p_max_finite(a: f64, b: f64) -> f64 {
    if a > b { a }
    else if b > a { b }
    else { binary::f64_of_bits(binary::bits_of_f64(a) & binary::bits_of_f64(b)) }
}

inline fn p_min_finite(a: f64, b: f64) -> f64 {
    if a < b { a }
    else if b < a { b }
    else { binary::f64_of_bits(binary::bits_of_f64(a) | binary::bits_of_f64(b)) }
}

inline fn p_develop_tone(light: f64) -> f64 {
    light / (light + 1.0 / 32.0)
}

inline fn p_develop(light: f64) -> u8 {
    let tone = p_develop_tone(light);
    (255.0 * tone + 0.5) as! u8
}

struct PlainRay {
    from: double3,
    toward: double3,
}

struct PlainHit {
    t: f64,
    point: double3,
    normal: double3,
}

struct PlainSlab {
    enter: f64,
    exit: f64,
    face: f64,
    normal: f64,
}

struct PreparedThing {
    kind: u8,         // 1 = ball, 2 = block
    shape: Shape,
    ax: f64,
    ay: f64,
    az: f64,
    bx: f64,
    by: f64,
    bz: f64,
    tint: double3,
    emit: double3,
    gloss: f64,
}

root struct PlainPrepared {
    things: PreparedThing[>..] = [],
    throws: u16[16][289] = [[0; 16]; 289],
    cam_eye: double3 = double3_0,
    cam_corner: double3 = double3_0,
    cam_right: double3 = double3_0,
    cam_down: double3 = double3_0,
    sun_center: double3 = double3_0,
    sun_radius: f64 = 0.0,
    sun_color: double3 = double3_0,
    sky_color: double3 = double3_0,
    width_f: f64 = 0.0,
    height_f: f64 = 0.0,
}

inline fn plain_aim(from: double3, toward: double3) -> PlainRay {
    let skew = double3 { p_nonzero(toward.x), p_nonzero(toward.y), p_nonzero(toward.z) };
    PlainRay { from: from, toward: normalize(skew) }
}

inline fn plain_slab(low: i16, high: i16, from: f64, speed: f64) -> PlainSlab {
    let lf = p_fixed(low);
    let hf = p_fixed(high);
    let at_low = (lf - PLAIN_HALFWAY - from) / speed;
    let at_high = (hf + PLAIN_HALFWAY - from) / speed;
    if speed < 0.0 {
        PlainSlab { enter: at_high, exit: at_low, face: hf + PLAIN_EPSILON, normal: 1.0 }
    } else {
        PlainSlab { enter: at_low, exit: at_high, face: lf - PLAIN_EPSILON, normal: -1.0 }
    }
}

inline fn plain_slab_span(low_half: f64, high_half: f64, from: f64, speed: f64) -> f64, f64 {
    let at_low = (low_half - from) / speed;
    let at_high = (high_half - from) / speed;
    if speed < 0.0 {
        return at_high, at_low;
    }
    return at_low, at_high;
}

inline fn plain_hit_shape(ray: PlainRay, shape: Shape) -> PlainHit, bool {
    match shape {
        Ball b => {
            let center = p_point(b.center);
            let reach = p_fixed(b.radius) + PLAIN_HALFWAY;
            if reach < 0.0 {
                return PlainHit { t: 0.0, point: double3_0, normal: double3_0 }, false;
            }
            let middle = dot(center - ray.from, ray.toward);
            let closest = ray.from + ray.toward * middle - center;
            let square = reach * reach - dot(closest, closest);
            if square < PLAIN_TINY_SQ {
                return PlainHit { t: 0.0, point: double3_0, normal: double3_0 }, false;
            }
            let half = sqrt(square);
            let t = middle - half;
            let exit = middle + half;
            if exit <= 0.0 {
                return PlainHit { t: 0.0, point: double3_0, normal: double3_0 }, false;
            }
            let normal = normalize(ray.from + ray.toward * t - center);
            let pt = center + normal * (p_fixed(b.radius) + PLAIN_EPSILON);
            return PlainHit { t: t, point: pt, normal: normal }, true;
        },
        Block blk => {
            let x = plain_slab(blk.low.x, blk.high.x, ray.from.x, ray.toward.x);
            let y = plain_slab(blk.low.y, blk.high.y, ray.from.y, ray.toward.y);
            let z = plain_slab(blk.low.z, blk.high.z, ray.from.z, ray.toward.z);
            let t = p_max_finite(x.enter, p_max_finite(y.enter, z.enter));
            let exit = p_min_finite(x.exit, p_min_finite(y.exit, z.exit));
            if exit <= p_max_finite(t, 0.0) {
                return PlainHit { t: 0.0, point: double3_0, normal: double3_0 }, false;
            }
            let stop = ray.from + ray.toward * t;
            if t == x.enter {
                return PlainHit { t: t, point: double3 { x.face, stop.y, stop.z }, normal: double3 { x.normal, 0.0, 0.0 } }, true;
            }
            if t == y.enter {
                return PlainHit { t: t, point: double3 { stop.x, y.face, stop.z }, normal: double3 { 0.0, y.normal, 0.0 } }, true;
            }
            return PlainHit { t: t, point: double3 { stop.x, stop.y, z.face }, normal: double3 { 0.0, 0.0, z.normal } }, true;
        },
    }
}

checkfree fn plain_first_hit(things: const PreparedThing[:], ray: PlainRay) -> i64, f64, bool {
    var found = false;
    var best_idx: i64 = 0;
    var best_t: f64 = 0.0;
    for i in things.len {
        let th = things[i];
        if th.kind == 1 {
            let center = double3 { th.ax, th.ay, th.az };
            let middle = dot(center - ray.from, ray.toward);
            let closest = ray.from + ray.toward * middle - center;
            let square = th.bx - dot(closest, closest);
            if !(square < PLAIN_TINY_SQ) {
                let half = sqrt(square);
                let t = middle - half;
                let exit = middle + half;
                if !(exit <= 0.0) {
                    if !found || t < best_t {
                        found = true;
                        best_idx = i;
                        best_t = t;
                    }
                }
            }
        } else {
            let x0, x1 = plain_slab_span(th.ax, th.bx, ray.from.x, ray.toward.x);
            let y0, y1 = plain_slab_span(th.ay, th.by, ray.from.y, ray.toward.y);
            let z0, z1 = plain_slab_span(th.az, th.bz, ray.from.z, ray.toward.z);
            let t = p_max_finite(x0, p_max_finite(y0, z0));
            let exit = p_min_finite(x1, p_min_finite(y1, z1));
            if !(exit <= p_max_finite(t, 0.0)) {
                if !found || t < best_t {
                    found = true;
                    best_idx = i;
                    best_t = t;
                }
            }
        }
    }
    return best_idx, best_t, found;
}

checkfree fn plain_any_hit(things: const PreparedThing[:], ray: PlainRay) -> bool {
    for i in things.len {
        let th = things[i];
        if th.kind == 1 {
            let center = double3 { th.ax, th.ay, th.az };
            let middle = dot(center - ray.from, ray.toward);
            let closest = ray.from + ray.toward * middle - center;
            let square = th.bx - dot(closest, closest);
            if !(square < PLAIN_TINY_SQ) {
                if middle >= 0.0 {
                    return true;
                }
                let half = sqrt(square);
                if !(middle + half <= 0.0) {
                    return true;
                }
            }
        } else {
            let x0, x1 = plain_slab_span(th.ax, th.bx, ray.from.x, ray.toward.x);
            let y0, y1 = plain_slab_span(th.ay, th.by, ray.from.y, ray.toward.y);
            let z0, z1 = plain_slab_span(th.az, th.bz, ray.from.z, ray.toward.z);
            let t = p_max_finite(x0, p_max_finite(y0, z0));
            let exit = p_min_finite(x1, p_min_finite(y1, z1));
            if !(exit <= p_max_finite(t, 0.0)) {
                return true;
            }
        }
    }
    return false;
}

recursive fn plain_radiance(
    prep: const PlainPrepared&,
    sun: double3,
    bounces: i64,
    dice: u16[16],
    die_off: i64,
    ray: PlainRay,
) -> double3 {
    if bounces == 0 {
        return double3_0;
    }
    let idx, win_t, found = plain_first_hit(prep.things, ray);
    if !found {
        return prep.sky_color;
    }
    if win_t <= 0.0 {
        return double3_0;
    }
    let th = prep.things[idx];
    let hit, ok = plain_hit_shape(ray, th.shape);
    guard ok else { return double3_0; }
    let d0 = dice[die_off];
    let d1 = dice[die_off + 1];
    let d2 = dice[die_off + 2];
    var light = double3_0;
    if p_die(d2) < th.gloss {
        let mirrored = ray.toward - hit.normal * (2.0 * dot(ray.toward, hit.normal));
        light = plain_radiance(prep, sun, bounces - 1, dice, die_off + 3, plain_aim(hit.point, mirrored));
    } else {
        let shadow = plain_aim(hit.point, sun);
        var direct = double3_0;
        if !plain_any_hit(prep.things, shadow) {
            direct = prep.sun_color * p_max_finite(dot(shadow.toward, hit.normal), 0.0);
        }
        let next_ray = plain_aim(hit.point, hit.normal + p_on_sphere(d0, d1));
        light = direct + plain_radiance(prep, sun, bounces - 1, dice, die_off + 3, next_ray);
    }
    th.emit + th.tint * light
}

fn plain_prepare(scene: const Scene&, prep: PlainPrepared&) {
    prep.things.clear();
    for th in scene.things {
        let tint = p_color(th.color);
        let emit = p_color(th.glow);
        let gloss = th.gloss / 255.0;
        match th.shape {
            Ball b => {
                let reach = p_fixed(b.radius) + PLAIN_HALFWAY;
                if !(reach < 0.0) {
                    let c = p_point(b.center);
                    prep.things.push(PreparedThing {
                        kind: 1,
                        shape: th.shape,
                        ax: c.x, ay: c.y, az: c.z,
                        bx: reach * reach, by: 0.0, bz: 0.0,
                        tint: tint, emit: emit, gloss: gloss,
                    });
                }
            },
            Block blk => {
                prep.things.push(PreparedThing {
                    kind: 2,
                    shape: th.shape,
                    ax: p_fixed(blk.low.x) - PLAIN_HALFWAY,
                    ay: p_fixed(blk.low.y) - PLAIN_HALFWAY,
                    az: p_fixed(blk.low.z) - PLAIN_HALFWAY,
                    bx: p_fixed(blk.high.x) + PLAIN_HALFWAY,
                    by: p_fixed(blk.high.y) + PLAIN_HALFWAY,
                    bz: p_fixed(blk.high.z) + PLAIN_HALFWAY,
                    tint: tint, emit: emit, gloss: gloss,
                });
            },
        }
    }
    for throw in PLAIN_THROWS {
        let slope = throw / 17;
        let start = throw % 17;
        for i in 16 {
            let v = (((slope * i + start) % 17) * 17 + slope) * 227;
            prep.throws[throw][i] = v as! u16;
        }
    }
    prep.cam_eye = p_point(scene.camera.eye);
    prep.cam_corner = p_point(scene.camera.corner);
    prep.cam_right = p_point(scene.camera.right);
    prep.cam_down = p_point(scene.camera.down);
    prep.sun_center = p_point(scene.sun.center);
    prep.sun_radius = p_fixed(scene.sun.radius);
    prep.sun_color = p_color(scene.sun.color);
    prep.sky_color = p_color(scene.sky);
    prep.width_f = scene.width;
    prep.height_f = scene.height;
}

fn render_plain(scene: const Scene&, pixels: Color[>..]&) {
    var prep = PlainPrepared { .. };
    plain_prepare(scene, prep);
    let w = scene.width as i64;
    let h = scene.height as i64;
    let count = w * h;
    pixels.clear();
    pixels.resize(count, Color { 0, 0, 0 });
    let noise_len = scene.noise.len;
    for at in count {
        let xf = (at % w) as f64;
        let yf = (at / w) as f64;
        var shift: u16[16] = [0; 16];
        if noise_len > 0 {
            shift = scene.noise[at % noise_len];
        }
        var total = double3_0;
        var dice: u16[16] = [0; 16];
        for t in PLAIN_THROWS {
            for i in 16 {
                dice[i] = (prep.throws[t][i] as u32 + shift[i]) as! u16;
            }
            let right = prep.cam_right * ((xf + p_die(dice[0])) / prep.width_f);
            let down = prep.cam_down * ((yf + p_die(dice[1])) / prep.height_f);
            let sun = prep.sun_center + p_on_sphere(dice[2], dice[3]) * prep.sun_radius;
            let ray = plain_aim(prep.cam_eye, prep.cam_corner + right + down);
            total = plain_radiance(prep, sun, PLAIN_BOUNCES, dice, 4, ray) + total;
        }
        let mean = total / (PLAIN_THROWS as f64);
        pixels[at] = Color {
            red: p_develop(mean.x),
            green: p_develop(mean.y),
            blue: p_develop(mean.z),
        };
    }
}
