// Pure Goose binary64 optics conversions and tone mapping matching Rattle's `plain` spec.

import vec;
import optics;

inline fn p_fixed(n: i16) -> f64 { n / 32768.0 }

inline fn p_point(p: Point) -> double3 {
    double3 { p_fixed(p.x), p_fixed(p.y), p_fixed(p.z) }
}

inline fn p_fraction(byte: u8) -> f64 { byte / 255.0 }

inline fn p_color(c: Color) -> double3 {
    double3 { p_fraction(c.red), p_fraction(c.green), p_fraction(c.blue) }
}

inline fn p_die(face: u16) -> f64 { (face + 0.5) / 65536.0 }

inline fn p_develop_tone(light: f64) -> f64 {
    light / (light + 1.0 / 32.0)
}

inline fn p_develop(light: f64) -> u8 {
    let tone = p_develop_tone(light);
    (255.0 * tone + 0.5) as! u8
}
