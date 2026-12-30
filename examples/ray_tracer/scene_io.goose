// Binary scene loader for Rattle's `save` format (claim/src/files.rt) and
// P6 PPM image encoder.

import std;
import os;
import binary;
import optics;

let SAVE_HEADER_BYTES = 50;
let SAVE_THING_BYTES = 20;
let SAVE_THROW_BYTES = 32;

inline fn read_i16_at(data: const u8[:], at: i64) -> i16 {
    binary::u16le(data, at) as! i16
}

inline fn read_point_at(data: const u8[:], at: i64) -> Point {
    Point {
        x: read_i16_at(data, at),
        y: read_i16_at(data, at + 2),
        z: read_i16_at(data, at + 4),
    }
}

inline fn read_color_at(data: const u8[:], at: i64) -> Color {
    Color {
        red: data[at],
        green: data[at + 1],
        blue: data[at + 2],
    }
}

// Loads a Rattle `save`-format binary scene file straight into `scene`'s data stacks.
fn load_scene_file(path: const u8[:], scene: Scene&) -> bool {
    var raw: u8[>..] = [];
    if !read_file(path, raw) {
        return false;
    }
    if raw.len < SAVE_HEADER_BYTES {
        return false;
    }
    scene.width = binary::u16le(raw, 0);
    scene.height = binary::u16le(raw, 2);
    scene.camera = Camera {
        eye: read_point_at(raw, 4),
        corner: read_point_at(raw, 10),
        right: read_point_at(raw, 16),
        down: read_point_at(raw, 22),
    };
    scene.sun = Sun {
        center: read_point_at(raw, 28),
        radius: read_i16_at(raw, 34),
        color: read_color_at(raw, 36),
    };
    scene.sky = read_color_at(raw, 39);
    let n_things = binary::u32le(raw, 42) as i64;
    let n_noise = binary::u32le(raw, 46) as i64;
    let need = SAVE_HEADER_BYTES + n_things * SAVE_THING_BYTES + n_noise * SAVE_THROW_BYTES;
    if raw.len < need {
        return false;
    }

    scene.things.clear();
    scene.things.check_length(n_things, "too many things");
    var off = SAVE_HEADER_BYTES;
    for i in n_things {
        let color = read_color_at(raw, off);
        let gloss = raw[off + 3];
        let glow = read_color_at(raw, off + 4);
        let kind = raw[off + 7];
        let shape: Shape = if kind == 0 {
            Shape.Ball {
                center: read_point_at(raw, off + 8),
                radius: read_i16_at(raw, off + 14),
            }
        } else {
            Shape.Block {
                low: read_point_at(raw, off + 8),
                high: read_point_at(raw, off + 14),
            }
        };
        scene.things.push(Thing {
            shape: shape,
            color: color,
            gloss: gloss,
            glow: glow,
        });
        off += SAVE_THING_BYTES;
    }

    scene.noise.clear();
    scene.noise.check_length(n_noise, "too many noise rows");
    for j in n_noise {
        var row: u16[16] = [0; 16];
        for d in 16 {
            row[d] = binary::u16le(raw, off + 2 * d);
        }
        scene.noise.push(row);
        off += SAVE_THROW_BYTES;
    }
    return true;
}

// Writes a binary P6 PPM image straight to stdout with zero pixel copying via `bytes_of`.
fn write_p6_stdout(width: u16, height: u16, pixels: const Color[:]) {
    var hdr: u8[>..] = [];
    format(hdr, "P6 ", width, " ", height, " 255\n");
    write_stdout(hdr);
    write_stdout(bytes_of(pixels));
    flush_stdout();
}
