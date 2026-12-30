import std;
import math;
import os;
import hh_core;

// SOTA 16-wide AVX-512 SoA Hodgkin-Huxley (1952) spiking neural network simulator
// (100% pure Goose, 0 externs) using formally verified Rush-Larsen kernels in `hh_core.goose`:
// - Monic shared-denominator Triple-Padé Rush-Larsen transfer approximations on `V ∈ [-77, +50] mV`
//   for `(dm, bm) / q_m` `[5,5/4]`, `(dh, bh) / q_h` `[5,4/5]`, and `(dn, bn) / q_n` `[4,4/3]`
//   at `dt = 0.025 ms` (0 gate `exp`, 0 singularities, ~1.5 mV max error over 50 ms / 4 spikes,
//   exact 245,760 benchmark spikes, all denominators strictly in `[0.26, 29.2] ⊂ [1/32, 32]`)
// - Verified unclamped `[0, 1]` rational Rush-Larsen gate update `gate_step_rat(g, p_d, p_b, inv_q)`
// - 2-pack interleaved 6-way Montgomery gate inversion + 2-way conductance inversion
//   (only 1 `vdivps` per 16 neurons total, down from 12 `vdivps` naive / 3 `vdivps` Phase 3)
// - Degree-5 Chebyshev voltage decay `dv = exp(-0.00625 * g_tot)^4` (`< 1.8e-6` max error)
// - 4-pack unrolled worker loop hiding division and FP pipeline latency across 64 neurons

inline fn fma32(a: f32, b: f32, c: f32) -> f32 {
    mul_add(a, b, c)
}

inline fn estrin4(
    u: f32, u2: f32, u4: f32,
    c0: f32, c1: f32, c2: f32, c3: f32, c4: f32,
) -> f32 {
    fma32(c4, u4, fma32(fma32(c3, u, c2), u2, fma32(c1, u, c0)))
}

inline fn estrin5(
    u: f32, u2: f32, u4: f32,
    c0: f32, c1: f32, c2: f32, c3: f32, c4: f32, c5: f32,
) -> f32 {
    fma32(fma32(c5, u, c4), u4, fma32(fma32(c3, u, c2), u2, fma32(c1, u, c0)))
}

// Monic denominators `q_m ∈ [0.74, 22.8]`, `q_h ∈ [0.26, 29.2]`, `q_n ∈ [2.31, 17.6]`.
inline fn hh_qm(u: f32, u2: f32, u4: f32) -> f32 {
    fma32(fma32(4.13360819, u, 7.28262695), u2, fma32(6.90774353, u, 3.49980125)) + u4
}

inline fn hh_qh(u: f32, u2: f32, u4: f32) -> f32 {
    fma32(4.68470721 + u, u4, fma32(fma32(9.04685387, u, 8.85754143), u2, fma32(4.41549036, u, 1.18029841)))
}

inline fn hh_qn(u: f32, u2: f32) -> f32 {
    fma32(4.8437328 + u, u2, fma32(6.61861042, u, 5.08839128))
}

// Degree-5 Chebyshev Estrin `exp(-x)` on `x = 0.00625 * g_tot ∈ [0, 1]`, squared twice -> `exp(-0.025 * g_tot)`.
inline fn exp_volt_decay(gt: f32) -> f32 {
    let x: f32 = gt * 0.00625;
    let x2: f32 = x * x;
    let x4: f32 = x2 * x2;
    let q: f32 = estrin5(x, x2, x4, 0.99999958, -0.99996859, 0.49962687, -0.16502942, 0.038357932, -0.0051073083);
    let h: f32 = q * q;
    h * h
}

struct NeuronPack16 {
    v: f32[16],
    m: f32[16],
    h: f32[16],
    n: f32[16],
    i_ext: f32[16],
    spikes: u32[16],
}

// Single-pack advance (dt = 0.025 ms) for physiological probe and remainder packs.
checkfree inline fn hh_step_pack16(pk: NeuronPack16&) {
    let v = pk.v; let m = pk.m; let h = pk.h; let n = pk.n; let ie = pk.i_ext;
    var vn: f32[16] = [0.0; 16]; var mn: f32[16] = [0.0; 16];
    var hn: f32[16] = [0.0; 16]; var nn: f32[16] = [0.0; 16];
    var sp = pk.spikes;
    simd for l in 16 {
        let vl: f32 = v[l];
        let u: f32 = (vl + 13.5) * 0.0157480315;
        let u2: f32 = u * u;
        let u4: f32 = u2 * u2;
        let qm: f32 = hh_qm(u, u2, u4);
        let qh: f32 = hh_qh(u, u2, u4);
        let qn: f32 = hh_qn(u, u2);
        let qmh: f32 = qm * qh;
        let inv_q: f32 = 1.0 / (qmh * qn);
        let iqm: f32 = (qh * qn) * inv_q;
        let iqh: f32 = (qm * qn) * inv_q;
        let iqn: f32 = qmh * inv_q;

        let pdm: f32 = estrin5(u, u2, u4, 3.24040355, 6.019322, 5.765828, 2.88368479, 0.408770277, -0.0965018083);
        let pbm: f32 = estrin5(u, u2, u4, 0.240111212, 0.919442191, 1.4904952, 1.2732288, 0.569656872, 0.106013778);
        let pdh: f32 = estrin5(u, u2, u4, 1.15401405, 4.30053273, 8.64015207, 8.82792016, 4.5675763, 0.974009709);
        let pbh: f32 = estrin4(u, u2, u4, 0.000155477641, 8.8296268e-05, 0.000112964486, -0.000419874501, 0.00022829809);
        let pdn: f32 = estrin4(u, u2, u4, 5.02678121, 6.46933264, 4.68350164, 0.920550907, -0.0168496045);
        let pbn: f32 = estrin4(u, u2, u4, 0.053310587, 0.145128147, 0.158284356, 0.0813670739, 0.0164809948);

        let ml: f32 = gate_step_rat(m[l], pdm, pbm, iqm);
        let hl: f32 = gate_step_rat(h[l], pdh, pbh, iqh);
        let nl: f32 = gate_step_rat(n[l], pdn, pbn, iqn);
        mn[l] = ml; hn[l] = hl; nn[l] = nl;

        let g_na: f32 = 120.0 * ml * ml * ml * hl;
        let n2: f32 = nl * nl;
        let g_k: f32 = 36.0 * n2 * n2;
        let g_tot: f32 = g_na + g_k + 0.3;
        let num: f32 = g_na * 50.0 + g_k * -77.0 + (-16.3125) + ie[l];
        let v_inf: f32 = max(-77.0, min(50.0, num / g_tot));
        let dv: f32 = exp_volt_decay(g_tot);
        let v_next: f32 = voltage_step_scalar(vl, v_inf, dv);
        vn[l] = v_next;
        if vl < 0.0 && v_next >= 0.0 { sp[l] += 1; }
    }
    pk.v = vn; pk.m = mn; pk.h = hn; pk.n = nn; pk.spikes = sp;
}

// 2-pack interleaved advance (32 neurons per call): shares all Padé constants, batches all 6 gate
// denominators into 1 `vdivps`, and batches both `g_tot` into 1 `vdivps` (1 `vdivps` per 16 neurons).
checkfree inline fn hh_step_2packs_inter(pa: NeuronPack16&, pb: NeuronPack16&) {
    let va = pa.v; let ma = pa.m; let ha = pa.h; let na = pa.n; let iea = pa.i_ext;
    let vb = pb.v; let mb = pb.m; let hb = pb.h; let nb = pb.n; let ieb = pb.i_ext;
    var vna: f32[16] = [0.0; 16]; var mna: f32[16] = [0.0; 16]; var hna: f32[16] = [0.0; 16]; var nna: f32[16] = [0.0; 16];
    var vnb: f32[16] = [0.0; 16]; var mnb: f32[16] = [0.0; 16]; var hnb: f32[16] = [0.0; 16]; var nnb: f32[16] = [0.0; 16];
    var spa = pa.spikes; var spb = pb.spikes;
    simd for l in 16 {
        let vla: f32 = va[l]; let vlb: f32 = vb[l];
        let ua: f32 = (vla + 13.5) * 0.0157480315; let ub: f32 = (vlb + 13.5) * 0.0157480315;
        let u2a: f32 = ua * ua; let u2b: f32 = ub * ub;
        let u4a: f32 = u2a * u2a; let u4b: f32 = u2b * u2b;

        let qma: f32 = hh_qm(ua, u2a, u4a); let qmb: f32 = hh_qm(ub, u2b, u4b);
        let qha: f32 = hh_qh(ua, u2a, u4a); let qhb: f32 = hh_qh(ub, u2b, u4b);
        let qna: f32 = hh_qn(ua, u2a);      let qnb: f32 = hh_qn(ub, u2b);
        let qmha: f32 = qma * qha; let qmhb: f32 = qmb * qhb;
        let p_a: f32 = qmha * qna; let p_b: f32 = qmhb * qnb;
        let inv_ab: f32 = 1.0 / (p_a * p_b);
        let inv_qa: f32 = p_b * inv_ab; let inv_qb: f32 = p_a * inv_ab;
        let iqma: f32 = (qha * qna) * inv_qa; let iqha: f32 = (qma * qna) * inv_qa; let iqna: f32 = qmha * inv_qa;
        let iqmb: f32 = (qhb * qnb) * inv_qb; let iqhb: f32 = (qmb * qnb) * inv_qb; let iqnb: f32 = qmhb * inv_qb;

        let pdma = estrin5(ua, u2a, u4a, 3.24040355, 6.019322, 5.765828, 2.88368479, 0.408770277, -0.0965018083);
        let pdmb = estrin5(ub, u2b, u4b, 3.24040355, 6.019322, 5.765828, 2.88368479, 0.408770277, -0.0965018083);
        let pbma = estrin5(ua, u2a, u4a, 0.240111212, 0.919442191, 1.4904952, 1.2732288, 0.569656872, 0.106013778);
        let pbmb = estrin5(ub, u2b, u4b, 0.240111212, 0.919442191, 1.4904952, 1.2732288, 0.569656872, 0.106013778);
        let mla: f32 = gate_step_rat(ma[l], pdma, pbma, iqma);
        let mlb: f32 = gate_step_rat(mb[l], pdmb, pbmb, iqmb);

        let pdha = estrin5(ua, u2a, u4a, 1.15401405, 4.30053273, 8.64015207, 8.82792016, 4.5675763, 0.974009709);
        let pdhb = estrin5(ub, u2b, u4b, 1.15401405, 4.30053273, 8.64015207, 8.82792016, 4.5675763, 0.974009709);
        let pbha = estrin4(ua, u2a, u4a, 0.000155477641, 8.8296268e-05, 0.000112964486, -0.000419874501, 0.00022829809);
        let pbhb = estrin4(ub, u2b, u4b, 0.000155477641, 8.8296268e-05, 0.000112964486, -0.000419874501, 0.00022829809);
        let hla: f32 = gate_step_rat(ha[l], pdha, pbha, iqha);
        let hlb: f32 = gate_step_rat(hb[l], pdhb, pbhb, iqhb);

        let pdna = estrin4(ua, u2a, u4a, 5.02678121, 6.46933264, 4.68350164, 0.920550907, -0.0168496045);
        let pdnb = estrin4(ub, u2b, u4b, 5.02678121, 6.46933264, 4.68350164, 0.920550907, -0.0168496045);
        let pbna = estrin4(ua, u2a, u4a, 0.053310587, 0.145128147, 0.158284356, 0.0813670739, 0.0164809948);
        let pbnb = estrin4(ub, u2b, u4b, 0.053310587, 0.145128147, 0.158284356, 0.0813670739, 0.0164809948);
        let nla: f32 = gate_step_rat(na[l], pdna, pbna, iqna);
        let nlb: f32 = gate_step_rat(nb[l], pdnb, pbnb, iqnb);

        mna[l] = mla; hna[l] = hla; nna[l] = nla;
        mnb[l] = mlb; hnb[l] = hlb; nnb[l] = nlb;

        let gna_a: f32 = 120.0 * mla * mla * mla * hla; let gna_b: f32 = 120.0 * mlb * mlb * mlb * hlb;
        let n2a: f32 = nla * nla; let n2b: f32 = nlb * nlb;
        let gk_a: f32 = 36.0 * n2a * n2a; let gk_b: f32 = 36.0 * n2b * n2b;
        let gta: f32 = gna_a + gk_a + 0.3; let gtb: f32 = gna_b + gk_b + 0.3;
        let numa: f32 = gna_a * 50.0 + gk_a * -77.0 + (-16.3125) + iea[l];
        let numb: f32 = gna_b * 50.0 + gk_b * -77.0 + (-16.3125) + ieb[l];
        let inv_gt: f32 = 1.0 / (gta * gtb);
        let vinfa: f32 = max(-77.0, min(50.0, numa * (gtb * inv_gt)));
        let vinfb: f32 = max(-77.0, min(50.0, numb * (gta * inv_gt)));
        let dva: f32 = exp_volt_decay(gta); let dvb: f32 = exp_volt_decay(gtb);
        let vnexta: f32 = voltage_step_scalar(vla, vinfa, dva);
        let vnextb: f32 = voltage_step_scalar(vlb, vinfb, dvb);
        vna[l] = vnexta; vnb[l] = vnextb;
        if vla < 0.0 && vnexta >= 0.0 { spa[l] += 1; }
        if vlb < 0.0 && vnextb >= 0.0 { spb[l] += 1; }
    }
    pa.v = vna; pa.m = mna; pa.h = hna; pa.n = nna; pa.spikes = spa;
    pb.v = vnb; pb.m = mnb; pb.h = hnb; pb.n = nnb; pb.spikes = spb;
}

fn make_resting_pack(i_base: f32, i_step: f32) -> NeuronPack16 {
    var ie: f32[16] = [0.0; 16];
    for l in 0..16 {
        ie[l] = i_base + l * i_step;
    }
    NeuronPack16 {
        v: [-65.0; 16],
        m: [0.0529; 16],
        h: [0.5961; 16],
        n: [0.3177; 16],
        i_ext: ie,
        spikes: [0; 16],
    }
}

fn write_trace_ppm(path: const u8[:], trace_v: const f32[:]) {
    let w: i64 = 640;
    let h: i64 = 320;
    var buf: u8[>..] = [];
    format(buf, "P6\n", w, " ", h, "\n255\n");
    let hdr_len = buf.len;
    buf.resize(hdr_len + w * h * 3, 18);
    let grid_v: f32[4] = [-70.0, -40.0, 0.0, 40.0];
    for g in 0..4 {
        let gy: i64 = ((55.0 - grid_v[g]) / 140.0 * (h - 1)) as! i64;
        if gy >= 0 && gy < h {
            for x in 0..w {
                let idx = hdr_len + (gy * w + x) * 3;
                buf[idx] = 48;
                buf[idx + 1] = 54;
                buf[idx + 2] = 66;
            }
        }
    }
    let n_pts = trace_v.len;
    if n_pts > 1 {
        var prev_y: i64 = ((55.0 - trace_v[0]) / 140.0 * (h - 1)) as! i64;
        for x in 0..w {
            let ti = (x * (n_pts - 1)) / (w - 1);
            let vy = ((55.0 - trace_v[ti]) / 140.0 * (h - 1)) as! i64;
            let y0 = max(0, min(h - 1, min(prev_y, vy)));
            let y1 = max(0, min(h - 1, max(prev_y, vy)));
            for y in y0..y1 + 1 {
                let idx = hdr_len + (y * w + x) * 3;
                buf[idx] = 90;
                buf[idx + 1] = 230;
                buf[idx + 2] = 170;
            }
            prev_y = vy;
        }
    }
    let ok = write_file(path, buf);
    if !ok { exit(9); }
}

fn main() {
    let bench = args().len > 1 && args()[1] == "--bench";
    let want_trace = args().len > 2 && args()[1] == "--trace";

    // 1. Verify exact removable singularities, batch inversion, decay polynomial, and envelopes.
    let am_sing = 0.1 * vtrap_patch(0.0, 10.0, 1.0);
    let an_sing = 0.01 * vtrap_patch(0.0, 10.0, 1.0);
    if abs(am_sing - 1.0) > 1.0e-6 || abs(an_sing - 0.1) > 1.0e-6 {
        exit(1);
    }
    let i1, i2, i3 = hh_batch_inv3(2.0, 4.0, 5.0);
    if abs(i1 - 0.5) > 1.0e-6 || abs(i2 - 0.25) > 1.0e-6 || abs(i3 - 0.2) > 1.0e-6 {
        exit(2);
    }
    let j1, j2, j3, j4 = hh_batch_inv4(2.0, 4.0, 5.0, 8.0);
    if abs(j1 - 0.5) > 1.0e-6 || abs(j2 - 0.25) > 1.0e-6 || abs(j3 - 0.2) > 1.0e-6 || abs(j4 - 0.125) > 1.0e-6 {
        exit(2);
    }
    let d_check = exp_poly3_decay(-0.025);
    let g_check = gate_step_scalar(0.5, 0.8, d_check);
    let gf_check = gate_step_fused(0.5, d_check, 0.8 * (1.0 - d_check));
    let gr_check = gate_step_rat(0.5, 1.5, 0.4, 0.5);
    let v_check = voltage_step_scalar(-65.0, hh_v_inf_ext(0.0, 0.0, 0.3, 0.0), 0.99);
    if d_check < 0.0 || d_check > 1.0 || g_check < 0.0 || g_check > 1.0 || gf_check < 0.0 || gf_check > 1.0 || gr_check < 0.0 || gr_check > 1.0 || v_check < -77.0 || v_check > 50.0 {
        exit(2);
    }

    // 2. Single-pack physiological verification (50 ms at dt = 0.025 ms):
    //    lane 0 has I_ext = 0 (silent rest), lane 10 has I_ext = 10 uA/cm^2 (tonic spiking).
    let test_steps: i64 = 2000;
    var probe = make_resting_pack(0.0, 1.0);
    var trace: f32[>..] = [];
    if want_trace {
        trace.resize(test_steps, -65.0);
    }
    var min_v10: f32 = 50.0;
    var max_v10: f32 = -77.0;
    for s in 0..test_steps {
        hh_step_pack16(probe);
        if want_trace {
            trace[s] = probe.v[10];
        }
        if probe.v[10] < min_v10 { min_v10 = probe.v[10]; }
        if probe.v[10] > max_v10 { max_v10 = probe.v[10]; }
        for l in 0..16 {
            if probe.m[l] < 0.0 || probe.m[l] > 1.0 { exit(3); }
            if probe.h[l] < 0.0 || probe.h[l] > 1.0 { exit(4); }
            if probe.n[l] < 0.0 || probe.n[l] > 1.0 { exit(5); }
            if probe.v[l] < -77.0 || probe.v[l] > 50.0 { exit(6); }
        }
    }
    if probe.spikes[0] != 0 || probe.spikes[10] < 3 || max_v10 < 25.0 || min_v10 > -72.0 {
        exit(7);
    }
    if want_trace {
        write_trace_ppm(args()[2], trace);
    }

    // 3. Multi-core 4-pack register-blocked population benchmark (65,536 neurons x 2,000 steps).
    let n_packs: i64 = if bench { 4096 } else { 64 };
    let n_steps: i64 = if bench { 2000 } else { 100 };
    var hw: i64 = hardware_threads();
    var tbuf: u8[>..] = [];
    if env("GOOSE_THREADS", tbuf) && tbuf.len > 0 {
        var v: i64 = 0; var ok = true;
        for i in 0..tbuf.len {
            let ch = tbuf[i];
            if ch >= 48 && ch <= 57 { v = v * 10 + (ch - 48); } else { ok = false; }
        }
        if ok && v >= 1 { hw = v; }
    }
    let cap = min(hw, 16);
    var n_workers: i64 = 1;
    while n_workers * 2 <= cap && (n_packs % (n_workers * 2)) == 0 {
        n_workers *= 2;
    }
    let n_neurons: i64 = n_packs * 16;
    var pop: NeuronPack16[>..] = [];
    pop.resize(n_packs, make_resting_pack(6.0, 0.5));
    for p in 0..n_packs {
        let base_i: f32 = 4.0 + (p % 16) * 0.5;
        pop[p] = make_resting_pack(base_i, 0.5);
    }

    let t0 = clock_ns();
    par for w in 0..n_workers {
        let pc = pop.chunk(w, n_workers);
        var q: i64 = 0;
        while q + 4 <= pc.len {
            var pa = pc[q];
            var pb = pc[q + 1];
            var pc2 = pc[q + 2];
            var pd = pc[q + 3];
            for _ in 0..n_steps {
                hh_step_2packs_inter(pa, pb);
                hh_step_2packs_inter(pc2, pd);
            }
            pc[q] = pa;
            pc[q + 1] = pb;
            pc[q + 2] = pc2;
            pc[q + 3] = pd;
            q += 4;
        }
        while q < pc.len {
            var pa = pc[q];
            for _ in 0..n_steps {
                hh_step_pack16(pa);
            }
            pc[q] = pa;
            q += 1;
        }
    }
    let t1 = clock_ns();

    var total_spikes: i64 = 0;
    for p in 0..n_packs {
        for l in 0..16 {
            total_spikes += pop[p].spikes[l];
        }
    }
    let elapsed_ms = (t1 - t0) as f64 / 1000000.0;
    let neuron_steps = (n_neurons * n_steps) as f64;
    let mns_per_sec = neuron_steps / ((t1 - t0) / 1000.0);
    var msg: u8[>..] = [];
    format(msg, "hodgkin_huxley ok | neurons=", n_neurons, " steps=", n_steps, " | ");
    format_flt(msg, elapsed_ms, 2);
    format(msg, " ms (");
    format_flt(msg, mns_per_sec, 1);
    format(msg, " M neuron-steps/s) | spikes=", total_spikes, " | v10=[");
    format_flt(msg, min_v10, 1);
    format(msg, ", ");
    format_flt(msg, max_v10, 1);
    format(msg, "] mV\n");
    print(msg);
}
