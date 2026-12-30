// Pure-Goose editorial SVG chart generator (Our World in Data + Tufte style).
//
// Uses `bench/tmpl.goose` (`{{key}}` templates embedded via `embed_file`) so
// SVG markup lives in clean template files under `bench/templates/`.

import std;
import os;
import math;
import tmpl;

const TMPL_HEADER = embed_file("templates/owid_header.svg.tmpl");
const TMPL_GRID = embed_file("templates/grid_line.svg.tmpl");
const TMPL_DIV_ROW = embed_file("templates/div_bar_row.svg.tmpl");
const TMPL_LOLLIPOP = embed_file("templates/lollipop_row.svg.tmpl");
const TMPL_FOOTER = embed_file("templates/footer.svg.tmpl");
const TMPL_REF_LBL = "  <text class=\"ref-lbl\" x=\"{{x}}\" y=\"{{y}}\" text-anchor=\"middle\">{{label}}</text>\n";

struct PlotRow {
    benchmark: u8[..40],
    unit: u8[..24],
    threads_mt: i64,
    t1_median: f64,
    mt_median: f64,
    c_t1_median: f64,
    c_mt_median: f64,
    err_metric: f64,
}

fn display_name(name: const u8[:]) -> const u8[:] {
    if name == "dna_align:sw64" { return "Smith-Waterman (u8[64])"; }
    if name == "dna_align:myers64x8" { return "Myers edit distance (u64[8])"; }
    if name == "hodgkin_huxley" { return "Hodgkin-Huxley (f32[16])"; }
    if name == "molecular_dynamics" { return "Molecular dynamics LJ (8T)"; }
    if name == "pair_hmm" { return "GATK Pair-HMM (f32[16])"; }
    if name == "quantum_chem:boys" { return "Boys function F0..F4"; }
    if name == "quantum_chem:pbe" { return "DFT PBE exchange-corr."; }
    if name == "pme_electrostatics" { return "PME electrostatics + LJ"; }
    if name == "mc_dose" { return "Radiotherapy MC dose"; }
    if name == "vina_dock" { return "AutoDock Vina screening"; }
    if name == "ctdna_call" { return "Liquid-biopsy ctDNA caller"; }
    if name == "wfa_align:wfa2" { return "Long-read WFA2 affine-gap"; }
    if name == "wfa_align:chain" { return "Minimap2 anchor chaining"; }
    if name == "tumor_pde" { return "3D tumor reaction-diffusion"; }
    if name == "fusion_pic" { return "Fusion Boris PIC plasma"; }
    if name == "phylo_like" { return "Pandemic Felsenstein phylo"; }
    if name == "rad_transfer" { return "Climate 2-stream radiation"; }
    if name == "ct_recon" { return "3D Cone-Beam CT FDK"; }
    if name == "tsunami_swe" { return "Tsunami shallow-water SWE"; }
    if name == "battery_spme" { return "Li-ion battery SPMe"; }
    if name == "seismic_fdtd" { return "3D seismic elastic FDTD"; }
    if name == "cardiac_mono" { return "3D cardiac monodomain"; }
    if name == "wildfire_spread" { return "2D Rothermel wildfire"; }
    if name == "epi_seir" { return "Epidemic SEIR ensemble"; }
    return name;
}

fn short_unit(u: const u8[:]) -> const u8[:] {
    if u == "M neuron-steps/s" { return "M n-steps/s"; }
    if u == "M atom-steps/s" { return "M a-steps/s"; }
    return u;
}

fn sort_desc_indices(vals: const f64[:]) -> i64[>..] {
    var order: i64[>..] = [];
    for i in 0..vals.len { order.push(i); }
    for i in 0..order.len {
        for j in i + 1..order.len {
            if vals[order[j]] > vals[order[i]] {
                let tmp = order[i];
                order[i] = order[j];
                order[j] = tmp;
            }
        }
    }
    return order;
}

fn write_throughput_vs_c_svg(path: const u8[:], rows: const PlotRow[:], cpu: const u8[:]) -> bool {
    var deltas: f64[>..] = [];
    var max_pos: f64 = 50.0;
    var min_neg: f64 = -25.0;
    for r in rows {
        let d = if r.c_mt_median > 0.0 { (r.mt_median / r.c_mt_median - 1.0) * 100.0 } else { 0.0 };
        deltas.push(d);
        if d > max_pos { max_pos = d; }
        if d < min_neg { min_neg = d; }
    }
    let order = sort_desc_indices(deltas);

    let use_log = max_pos > 400.0;
    var max_ratio: f64 = 1.5;
    for r in rows {
        let rt = if r.c_mt_median > 0.0 { r.mt_median / r.c_mt_median } else { 1.0 };
        if rt > max_ratio { max_ratio = rt; }
    }
    let lo_pct: f64 = -(((((-min_neg) / 25.0) as i64) + 1) * 25.0);
    let hi_pct: f64 = (((max_pos / 25.0) as i64) + 1) * 25.0;
    let span: f64 = hi_pct - lo_pct;

    let lo_log: f64 = if min_neg < -1.0 { -0.25 } else { -0.08 };
    let hi_log: f64 = if max_ratio > 300.0 { 3.15 } else if max_ratio > 100.0 { 2.55 } else { 2.05 };
    let log_span: f64 = hi_log - lo_log;

    let w: i64 = 960;
    let row_h: i64 = 36;
    let top_y: i64 = 96;
    let h: i64 = top_y + rows.len * row_h + 54;
    let chart_x: i64 = 224;
    let chart_w: i64 = 520;
    let zero_x: i64 = if use_log {
        chart_x + (((0.0 - lo_log) / log_span) * chart_w) as i64
    } else {
        chart_x + (((0.0 - lo_pct) / span) * chart_w) as i64
    };
    let chart_bottom = top_y + rows.len * row_h - 4;

    var out: u8[>..] = [];
    var sub: u8[>..] = [];
    if use_log {
        format(sub, "Multi-thread speedup vs hand-written C (-O3 -march=native -ffp-contract=fast, log scale) on ", cpu);
    } else {
        format(sub, "Multi-thread throughput margin vs hand-written C (-O3 -march=native -ffp-contract=fast) on ", cpu);
    }

    var hv: TmplVar[>..] = [];
    tmpl_bind_i64(hv, "w", w);
    tmpl_bind_i64(hv, "h", h);
    tmpl_bind(hv, "title", "Verified pure Goose vs hand-written native C baselines");
    tmpl_bind(hv, "subtitle", sub);
    tmpl_render(out, TMPL_HEADER, hv);

    if use_log {
        let log_ticks: f64[8] = [1.0, 2.0, 5.0, 10.0, 30.0, 100.0, 300.0, 1000.0];
        for ti in 0..8 {
            let rv = log_ticks[ti];
            let lv = log(rv) / log(10.0);
            if lv >= lo_log && lv <= hi_log + 0.01 {
                let gx = chart_x + (((lv - lo_log) / log_span) * chart_w) as i64;
                var lbl: u8[>..] = [];
                format(lbl, rv as i64, "x");
                var gv: TmplVar[>..] = [];
                tmpl_bind(gv, "cls", if ti == 0 { "ref" } else { "grid" });
                tmpl_bind_i64(gv, "x", gx);
                tmpl_bind_i64(gv, "y1", top_y - 10);
                tmpl_bind_i64(gv, "y2", chart_bottom);
                tmpl_bind_i64(gv, "label_y", chart_bottom + 18);
                tmpl_bind(gv, "label", lbl);
                tmpl_render(out, TMPL_GRID, gv);
            }
        }
    } else {
        var tk: f64 = lo_pct;
        while tk <= hi_pct + 0.1 {
            let gx = chart_x + (((tk - lo_pct) / span) * chart_w) as i64;
            var lbl: u8[>..] = [];
            if tk > 0.5 { lbl.push('+'); }
            format(lbl, tk as i64, "%");
            var gv: TmplVar[>..] = [];
            tmpl_bind(gv, "cls", if abs(tk) < 0.5 { "ref" } else { "grid" });
            tmpl_bind_i64(gv, "x", gx);
            tmpl_bind_i64(gv, "y1", top_y - 10);
            tmpl_bind_i64(gv, "y2", chart_bottom);
            tmpl_bind_i64(gv, "label_y", chart_bottom + 18);
            tmpl_bind(gv, "label", lbl);
            tmpl_render(out, TMPL_GRID, gv);
            tk += 25.0;
        }
    }

    var rl: TmplVar[>..] = [];
    tmpl_bind_i64(rl, "x", zero_x);
    tmpl_bind_i64(rl, "y", top_y - 16);
    tmpl_bind(rl, "label", if use_log { "C baseline (1x)" } else { "C baseline (0%)" });
    tmpl_render(out, TMPL_REF_LBL, rl);

    for k in 0..order.len {
        let r = rows[order[k]];
        let d = deltas[order[k]];
        let ratio = if r.c_mt_median > 0.0 { r.mt_median / r.c_mt_median } else { 1.0 };
        let y = top_y + k * row_h;
        let x_val = if use_log {
            let cl_r = if ratio < 0.5 { 0.5 } else { ratio };
            let lv = log(cl_r) / log(10.0);
            chart_x + (((lv - lo_log) / log_span) * chart_w) as i64
        } else {
            chart_x + (((d - lo_pct) / span) * chart_w) as i64
        };
        let pos = d >= 0.0;
        let bw = max(if pos { x_val - zero_x } else { zero_x - x_val }, 2);
        let bar_x = if pos { zero_x } else { zero_x - bw };
        let val_x = if pos { zero_x + bw + 8 } else { zero_x + 8 };

        var pct_s: u8[>..] = [];
        if use_log {
            if ratio >= 100.0 {
                format_flt(pct_s, ratio, 0);
            } else if ratio >= 10.0 {
                format_flt(pct_s, ratio, 1);
            } else {
                format_flt(pct_s, ratio, 2);
            }
            pct_s.push('x');
        } else {
            if pos { pct_s.push('+'); }
            format_flt(pct_s, d, 0);
            pct_s.push('%');
        }

        var raw_s: u8[>..] = [];
        format_flt(raw_s, r.mt_median, 1);
        format(raw_s, " ", short_unit(r.unit));

        var rv: TmplVar[>..] = [];
        tmpl_bind_i64(rv, "lbl_x", chart_x - 14);
        tmpl_bind_i64(rv, "text_y", y + 15);
        tmpl_bind(rv, "name", display_name(r.benchmark));
        tmpl_bind(rv, "bar_cls", if pos { "bar-pos" } else { "bar-neg" });
        tmpl_bind_i64(rv, "bar_x", bar_x);
        tmpl_bind_i64(rv, "bar_y", y + 4);
        tmpl_bind_i64(rv, "bar_w", bw);
        tmpl_bind(rv, "val_cls", if pos { "val" } else { "val-neg" });
        tmpl_bind_i64(rv, "val_x", val_x);
        tmpl_bind(rv, "pct", pct_s);
        tmpl_bind_i64(rv, "dim_x", val_x + 56);
        tmpl_bind(rv, "raw", raw_s);
        tmpl_render(out, TMPL_DIV_ROW, rv);
    }

    var fv: TmplVar[>..] = [];
    tmpl_bind_i64(fv, "y", h - 14);
    tmpl_bind(fv, "text", "Source: bench/results.csv (median of 3 timed runs after warmup; 0 externs, 0 AnTT axioms). Blue: faster than C; terracotta: slower than C.");
    tmpl_render(out, TMPL_FOOTER, fv);
    return write_file_atomic(path, out);
}

fn write_scaling_svg(path: const u8[:], rows: const PlotRow[:], cpu: const u8[:]) -> bool {
    var speedups: f64[>..] = [];
    var max_sp: f64 = 10.0;
    for r in rows {
        let sp = if r.t1_median > 0.0 { r.mt_median / r.t1_median } else { 1.0 };
        speedups.push(sp);
        if sp > max_sp { max_sp = sp; }
    }
    let order = sort_desc_indices(speedups);

    let hi_sp: f64 = (((max_sp / 2.0) as i64) + 1) * 2;
    let w: i64 = 920;
    let row_h: i64 = 36;
    let top_y: i64 = 96;
    let h: i64 = top_y + rows.len * row_h + 54;
    let chart_x: i64 = 224;
    let chart_w: i64 = 470;
    let chart_bottom = top_y + rows.len * row_h - 4;

    var out: u8[>..] = [];
    var sub: u8[>..] = [];
    format(sub, "Measured median speedup (MT / 1T) using Goose par for + AVX-512 simd for on ", cpu);

    var hv: TmplVar[>..] = [];
    tmpl_bind_i64(hv, "w", w);
    tmpl_bind_i64(hv, "h", h);
    tmpl_bind(hv, "title", "Multi-core scaling in pure Goose");
    tmpl_bind(hv, "subtitle", sub);
    tmpl_render(out, TMPL_HEADER, hv);

    var tk: i64 = 0;
    while tk <= hi_sp + 0.1 {
        let gx = chart_x + ((tk / hi_sp) * chart_w) as i64;
        var lbl: u8[>..] = [];
        format(lbl, tk, "x");
        let cls = if tk == 0 { "zero" } else if tk == 8 { "ref-dash" } else { "grid" };
        var gv: TmplVar[>..] = [];
        tmpl_bind(gv, "cls", cls);
        tmpl_bind_i64(gv, "x", gx);
        tmpl_bind_i64(gv, "y1", top_y - 10);
        tmpl_bind_i64(gv, "y2", chart_bottom);
        tmpl_bind_i64(gv, "label_y", chart_bottom + 18);
        tmpl_bind(gv, "label", lbl);
        tmpl_render(out, TMPL_GRID, gv);
        tk += 2;
    }

    var rl: TmplVar[>..] = [];
    tmpl_bind_i64(rl, "x", chart_x + ((8.0 / hi_sp) * chart_w) as i64);
    tmpl_bind_i64(rl, "y", top_y - 16);
    tmpl_bind(rl, "label", "8 physical cores");
    tmpl_render(out, TMPL_REF_LBL, rl);

    for k in 0..order.len {
        let r = rows[order[k]];
        let sp = speedups[order[k]];
        let y = top_y + k * row_h;
        let dx = chart_x + ((sp / hi_sp) * chart_w) as i64;

        var sp_s: u8[>..] = [];
        format_flt(sp_s, sp, 2);
        sp_s.push('x');

        var raw_s: u8[>..] = [];
        format_flt(raw_s, r.t1_median, 1);
        format(raw_s, " to ");
        format_flt(raw_s, r.mt_median, 1);
        format(raw_s, " (", r.threads_mt, "T)");

        var rv: TmplVar[>..] = [];
        tmpl_bind_i64(rv, "lbl_x", chart_x - 14);
        tmpl_bind_i64(rv, "text_y", y + 15);
        tmpl_bind(rv, "name", display_name(r.benchmark));
        tmpl_bind(rv, "stem_cls", if sp >= 8.0 { "stem-hi" } else { "stem" });
        tmpl_bind(rv, "dot_cls", if sp >= 8.0 { "dot-hi" } else { "dot-lo" });
        tmpl_bind_i64(rv, "x1", chart_x);
        tmpl_bind_i64(rv, "cy", y + 11);
        tmpl_bind_i64(rv, "cx", dx);
        tmpl_bind_i64(rv, "val_x", dx + 12);
        tmpl_bind(rv, "speedup", sp_s);
        tmpl_bind_i64(rv, "dim_x", dx + 64);
        tmpl_bind(rv, "raw", raw_s);
        tmpl_render(out, TMPL_LOLLIPOP, rv);
    }

    var fv: TmplVar[>..] = [];
    tmpl_bind_i64(fv, "y", h - 14);
    tmpl_bind(fv, "text", "Source: bench/results.csv. Blue dots exceed 8.0x (additional SMT throughput beyond 8 physical cores).");
    tmpl_render(out, TMPL_FOOTER, fv);
    return write_file_atomic(path, out);
}
