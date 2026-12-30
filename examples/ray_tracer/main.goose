// Goose path tracer CLI.
//
// Usage:
//   raytracer plain stairs WIDTH HEIGHT [--stats]
//   raytracer fast  stairs WIDTH HEIGHT [--stats]
//   raytracer plain SCENE.bin [--stats]
//   raytracer fast  SCENE.bin [--stats]

import std;
import os;
import optics;
import scene_io;
import stairs;
import plain;
import bvh;
import fast;

fn parse_u16_arg(s: const u8[:]) -> u16, bool {
    let v, ok = parse_int(s);
    if !ok || v <= 0 || v > 65535 {
        return 0, false;
    }
    return v as u16, true;
}

fn usage_exit() {
    write_stderr("usage: raytracer plain|fast (stairs WIDTH HEIGHT | SCENE.bin) [--stats]\n");
    exit(2);
}

fn main() {
    let argv = args();
    var show_stats = false;
    var crowd_mode: i32 = 0;
    var pos: u8[:][>..] = [];
    for i in 1..argv.len {
        let a = argv[i];
        if a == "--stats" {
            show_stats = true;
        } else if a == "--crowd" {
            crowd_mode = 1;
        } else if a == "--no-crowd" {
            crowd_mode = -1;
        } else {
            pos.push(a);
        }
    }
    if pos.len < 2 {
        usage_exit();
    }
    let mode = pos[0];
    if mode != "plain" && mode != "fast" {
        usage_exit();
    }

    var pixels: Color[>..] = [];
    var n_things: i64 = 0;
    var load_ms: f64 = 0.0;
    var bvh_ms: f64 = 0.0;
    var render_ms: f64 = 0.0;
    var width: u16 = 0;
    var height: u16 = 0;

    if mode == "plain" {
        var scene = Scene { .. };
        let t_load0 = clock_ns();
        if pos[1] == "stairs" {
            if pos.len != 4 { usage_exit(); }
            let w, wok = parse_u16_arg(pos[2]);
            let h, hok = parse_u16_arg(pos[3]);
            if !wok || !hok { usage_exit(); }
            build_stairs(w, h, scene);
        } else {
            if pos.len != 2 { usage_exit(); }
            if !load_scene_file(pos[1], scene) {
                write_stderr("failed to load scene file\n");
                exit(1);
            }
        }
        let t_load1 = clock_ns();
        load_ms = (t_load1 - t_load0) / 1.0e6;
        n_things = scene.things.len;
        width = scene.width;
        height = scene.height;

        let t0 = clock_ns();
        render_plain(scene, pixels);
        render_ms = (clock_ns() - t0) / 1.0e6;
    } else {
        var params = RenderParams {
            camera: Camera {
                eye: Point { 0, 0, 0 }, corner: Point { 0, 0, 0 },
                right: Point { 0, 0, 0 }, down: Point { 0, 0, 0 },
            },
            sun: Sun { center: Point { 0, 0, 0 }, radius: 0, color: Color { 0, 0, 0 } },
            width: 0,
            height: 0,
        };
        var noise_copy: u16[16][>..] = [];

        // Load `scene` and build `world` in a nested scope so Goose's O(1) data-stack
        // rewind reclaims `scene.things` (~228 MiB on `hall`) before tracing starts.
        {
            var scene = Scene { .. };
            let t_load0 = clock_ns();
            if pos[1] == "stairs" {
                if pos.len != 4 { usage_exit(); }
                let w, wok = parse_u16_arg(pos[2]);
                let h, hok = parse_u16_arg(pos[3]);
                if !wok || !hok { usage_exit(); }
                build_stairs(w, h, scene);
            } else {
                if pos.len != 2 { usage_exit(); }
                if !load_scene_file(pos[1], scene) {
                    write_stderr("failed to load scene file\n");
                    exit(1);
                }
            }
            let t_load1 = clock_ns();
            load_ms = (t_load1 - t_load0) / 1.0e6;
            n_things = scene.things.len;
            params = RenderParams {
                camera: scene.camera,
                sun: scene.sun,
                width: scene.width,
                height: scene.height,
            };
            width = scene.width;
            height = scene.height;
            for row in scene.noise {
                noise_copy.push(row);
            }
            let t_bvh0 = clock_ns();
            build_world(scene, crowd_mode > 0);
            let t_bvh1 = clock_ns();
            bvh_ms = (t_bvh1 - t_bvh0) / 1.0e6;
        }

        render_world_fast(params, noise_copy, crowd_mode, pixels, render_ms);
    }

    write_p6_stdout(width, height, pixels);

    if show_stats {
        var msg: u8[>..] = [];
        format(msg, "stats: things=", n_things, " load_ms=");
        format_flt(msg, load_ms, 2);
        format(msg, " bvh_ms=");
        format_flt(msg, bvh_ms, 2);
        format(msg, " render_ms=");
        format_flt(msg, render_ms, 2);
        format(msg, "\n");
        write_stderr(msg);
    }
}
