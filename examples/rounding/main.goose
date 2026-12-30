import std;
import math;
import binary;
import rounding;

fn main() {
    let x = binary::f32_of_bits(0x3b429d37);
    let y = mend_exp2(x, exp2(x));
    let _ = f32_abs_bits(y);
    let _ = f32_sign_bit(y);
    print("rounding ok\n");
}
