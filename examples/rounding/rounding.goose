import std;
import binary;

// Pure IEEE 754 binary32 bit-level tie mending matching upstream
// `rattle/examples/rounding/src/lib.rt` and `specs/Lib.antt`.

fn listed(bits: u32) -> f32 {
    binary::f32_of_bits(bits)
}

fn mend(x: f32, near: f32, at: u32, nearest: u32) -> f32 {
    if binary::bits_of_f32(x) == at {
        listed(nearest)
    } else {
        near
    }
}

fn mend_exp2(x: f32, near: f32) -> f32 {
    let y = mend(x, near, 0x3b429d37, 0x3f804385);
    mend(x, y, 0xbcf3a937, 0x3f7ac6b1)
}

fn mend_ln(x: f32, near: f32) -> f32 {
    let y1 = mend(x, near, 0x3c413d3a, 0xc08e158f);
    let y2 = mend(x, y1, 0x41178feb, 0x400fe5e7);
    let y3 = mend(x, y2, 0x4c5d65a5, 0x418f034b);
    let y4 = mend(x, y3, 0x65d890d3, 0x4254d1f9);
    mend(x, y4, 0x6f31a8ec, 0x42845a89)
}

fn mend_log10(x: f32, near: f32) -> f32 {
    mend(x, near, 0x0efeee7a, 0xc1e99d23)
}

fn mend_ln_1p(x: f32, near: f32) -> f32 {
    let y1 = mend(x, near, 0x35400003, 0x353fffff);
    let y2 = mend(x, y1, 0x3710001b, 0x370ffff3);
    let y3 = mend(x, y2, 0x3efd81ad, 0x3ecdeee1);
    let y4 = mend(x, y3, 0x41078feb, 0x400fe5e7);
    let y5 = mend(x, y4, 0x65d890d3, 0x4254d1f9);
    let y6 = mend(x, y5, 0x6f31a8ec, 0x42845a89);
    let y7 = mend(x, y6, 0xb53ffffd, 0xb5400001);
    let y8 = mend(x, y7, 0xb70fffe5, 0xb710000d);
    mend(x, y8, 0xbb0ec8c4, 0xbb0ef0a5)
}

fn mend_sinh(x: f32, near: f32) -> f32 {
    let y1 = mend(x, near, 0x3a1285ff, 0x3a1285ff);
    mend(x, y1, 0xba1285ff, 0xba1285ff)
}

fn mend_asinh(x: f32, near: f32) -> f32 {
    let y1 = mend(x, near, 0x4bdd65a5, 0x418f034b);
    let y2 = mend(x, y1, 0x655890d3, 0x4254d1f9);
    let y3 = mend(x, y2, 0x6eb1a8ec, 0x42845a89);
    let y4 = mend(x, y3, 0xcbdd65a5, 0xc18f034b);
    let y5 = mend(x, y4, 0xe55890d3, 0xc254d1f9);
    mend(x, y5, 0xeeb1a8ec, 0xc2845a89)
}

fn mend_acosh(x: f32, near: f32) -> f32 {
    let y1 = mend(x, near, 0x655890d3, 0x4254d1f9);
    mend(x, y1, 0x6eb1a8ec, 0x42845a89)
}

fn mend_acos(x: f32, near: f32) -> f32 {
    let y1 = mend(x, near, 0x328885a3, 0x3fc90fdb);
    mend(x, y1, 0x39826222, 0x3fc907b5)
}

fn mend_atan(x: f32, near: f32) -> f32 {
    let y1 = mend(x, near, 0x3d8d6b23, 0x3d8d31c3);
    mend(x, y1, 0xbd8d6b23, 0xbd8d31c3)
}

fn f32_abs_bits(x: f32) -> u32 {
    binary::bits_of_f32(x) & 0x7fffffff
}

fn f32_sign_bit(x: f32) -> u32 {
    binary::bits_of_f32(x) >> 31
}
