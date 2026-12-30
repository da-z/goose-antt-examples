// Built-in `stairs` procedural scene (exact match to Rattle).

import std;
import optics;

fn stairs_scramble(n: i64) -> u64 {
    let mul: u64 = 0x9e37_79b9_7f4a_7c15;
    let x = n as! u64;
    let a = (x ^ (x >> 32)) * mul;
    let b = (a ^ (a >> 32)) * mul;
    (b ^ (b >> 32)) * mul
}

fn stairs_hash(n: i64) -> f64 {
    ((stairs_scramble(n) >> 40) as i32) / 16777216.0
}

struct Paint {
    color: Color,
    gloss: u8,
    glow: Color,
}

fn make_paint(r: u8, g: u8, b: u8) -> Paint {
    Paint {
        color: Color { red: r, green: g, blue: b },
        gloss: 0,
        glow: Color { red: 0, green: 0, blue: 0 },
    }
}

fn make_block(p: Paint, lx: i16, hx: i16, ly: i16, hy: i16, lz: i16, hz: i16) -> Thing {
    Thing {
        shape: Shape.Block {
            low: Point { x: lx, y: ly, z: lz },
            high: Point { x: hx, y: hy, z: hz },
        },
        color: p.color,
        gloss: p.gloss,
        glow: p.glow,
    }
}

fn make_ball(p: Paint, cx: i16, cy: i16, cz: i16, radius: i16) -> Thing {
    Thing {
        shape: Shape.Ball {
            center: Point { x: cx, y: cy, z: cz },
            radius: radius,
        },
        color: p.color,
        gloss: p.gloss,
        glow: p.glow,
    }
}

fn build_stairs(width: u16, height: u16, scene: Scene&) {
    let plaster = make_paint(150, 80, 52);
    let clay = make_paint(220, 24, 10);
    let chalk = make_paint(120, 140, 175);
    let slate = make_paint(50, 54, 60);
    let water = Paint { color: Color { 80, 100, 115 }, gloss: 255, glow: Color { 0, 0, 0 } };
    let brass = Paint { color: Color { 250, 205, 130 }, gloss: 255, glow: Color { 0, 0, 0 } };
    let pearl = Paint { color: Color { 130, 125, 140 }, gloss: 135, glow: Color { 2, 1, 1 } };

    scene.things.clear();
    scene.things.push(make_block(water, -32000, 32000, -900, -140, -32000, 32000));
    scene.things.push(make_block(slate, -20000, 20000, -800, 0, -600, 2900));
    scene.things.push(make_ball(pearl, 5900, 1150, 1500, 1150));
    scene.things.push(make_ball(brass, 3300, 480, 2300, 480));
    scene.things.push(make_block(plaster, -20000, 3200, 0, 14000, -300, 0));
    scene.things.push(make_block(plaster, 4400, 20000, 0, 14000, -300, 0));
    scene.things.push(make_block(plaster, 3100, 4500, 0, 4790, -300, 0));
    scene.things.push(make_block(plaster, 3100, 4500, 7300, 14000, -300, 0));
    scene.things.push(make_block(chalk, 2900, 4900, 4690, 4800, -100, 1000));
    scene.things.push(make_block(clay, -9000, 9000, 0, 14000, -9000, -8000));
    scene.things.push(make_block(plaster, -20000, -19500, 15050, 30000, -300, 14000));
    scene.things.push(make_block(plaster, -20000, -19500, 0, 10400, -300, 14000));
    for step in 1..16 {
        let x = (540 * step - 5740) as i16;
        let y = (300 * step) as i16;
        scene.things.push(make_block(chalk, x, x + 440, y - 110, y, -100, 1000));
    }

    scene.sun = Sun {
        center: Point { x: -30000, y: 15000, z: 7000 },
        radius: 220,
        color: Color { red: 255, green: 150, blue: 56 },
    };
    scene.camera = Camera {
        eye: Point { x: -3500, y: 1400, z: 19000 },
        corner: Point { x: -3900, y: 7000, z: -21500 },
        right: Point { x: 17120, y: 0, z: 4100 },
        down: Point { x: 0, y: -9900, z: 0 },
    };
    scene.sky = Color { red: 1, green: 5, blue: 12 };
    scene.width = width;
    scene.height = height;

    scene.noise.clear();
    let total = (width as i64) * height;
    let rows = if total < 65521 { total } else { 65521 };
    var state: i64 = 0;
    for r in rows {
        var row: u16[16] = [0; 16];
        for i in 16 {
            state += 1;
            row[i] = (65536.0 * stairs_hash(state)) as! u16;
        }
        scene.noise.push(row);
    }
}
