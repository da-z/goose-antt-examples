// Driver / self-test for AnTT-verified DeepSeek-V4.1-Flash-1214 core primitives.
import v4_core;

fn main() {
    let m = v4_mhc_mix4(0.25, 0.25, 0.25, 0.25, 1.0, 2.0, 3.0, 4.0);
    let eg = v4_engram_gate(1.0, 2.0, 0.5);
    let ok = v4_swa_allowed(20, 10, 16);
    let sp = v4_softplus_rat(0.0);
    let mc = v4_moe_shared_combine(1.0, 0.6, 2.0, 0.4, -1.0);
    let dq = v4_kv4_dequant(-4.0, 0.25);
    let ac = v4_dspark_accept(0.3, 0.5);
    var x16: f32[16] = [1.0; 16];
    var m16: f32[16] = [2.0; 16];
    var g16: f32[16] = [0.5; 16];
    let e16 = v4_engram_gate16(x16, m16, g16);
    print("deepseek_v4_core ok: mhc=", m, " engram=", eg, " swa=", ok,
          " sp0=", sp, " moe=", mc, " kv4=", dq, " dspark=", ac, " eg16[0]=", e16[0]);
}
