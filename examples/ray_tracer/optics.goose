// Core scene types matching Rattle's optics specification.
// `Scene` is a `root struct` so `things` and `noise` each own an independent
// bump-allocated data stack (2 GiB reservation each) with O(1) scope-exit free.

struct Point {
    x: i16,
    y: i16,
    z: i16,
}

struct Color {
    red: u8,
    green: u8,
    blue: u8,
}

enum Shape {
    Ball { center: Point, radius: i16 },
    Block { low: Point, high: Point },
}

struct Thing {
    shape: Shape,
    color: Color,
    gloss: u8,
    glow: Color,
}

struct Sun {
    center: Point,
    radius: i16,
    color: Color,
}

struct Camera {
    eye: Point,
    corner: Point,
    right: Point,
    down: Point,
}

root struct Scene {
    things: Thing[>..] = [],
    noise: u16[16][>..] = [],
    sun: Sun = Sun { center: Point { 0, 0, 0 }, radius: 0, color: Color { 0, 0, 0 } },
    sky: Color = Color { 0, 0, 0 },
    camera: Camera = Camera {
        eye: Point { 0, 0, 0 },
        corner: Point { 0, 0, 0 },
        right: Point { 0, 0, 0 },
        down: Point { 0, 0, 0 },
    },
    width: u16 = 0,
    height: u16 = 0,
}
