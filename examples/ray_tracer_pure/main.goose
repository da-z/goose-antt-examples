// Smoke entry exercising every formally contracted pure Goose function.

import std;
import optics;
import plain_math;
import fast_kernels;

fn main() {
    let p = p_point(Point { x: 16384, y: -16384, z: 0 });
    let c = p_color(Color { red: 255, green: 128, blue: 0 });
    let d = p_die(0);
    let px = p_develop(0.0);
    let ff = f_fixed(16384);
    let b = box1_join(
        Box1 { lx: -1.0, ly: 0.0, lz: 0.0, hx: 1.0, hy: 1.0, hz: 1.0 },
        Box1 { lx: 0.0, ly: -2.0, lz: 0.5, hx: 2.0, hy: 0.5, hz: 3.0 },
    );
    let sat = sat_add_i16(30000, 10000);
    let disc = simd16_sphere_discriminant(
        [0.0; 16], [0.0; 16], [0.0; 16],
        [1.0; 16], [0.0; 16], [0.0; 16],
        [4.0; 16],
    );
    let sel = simd16_select_closer([5.0; 16], [2.0; 16]);
    if px != 0 || sat != 32767 || p.x != 0.5 || c.x != 1.0 || d <= 0.0 || ff != 0.5 || b.ly != -2.0 || disc[0] != 4.0 || sel[15] != 2.0 {
        abort("self-check failed");
    }
}
