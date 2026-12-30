// Goose AnTT Benchmark & Pareto-Frontier Tracker
//
// Builds and runs both the pure-Goose computational science engines and their
// portable native C (-O3 -march=native -ffp-contract=fast) baselines on the
// host machine, records median 1T/MT throughput and accuracy metrics in
// `bench/results.csv`, checks Pareto-frontier status, and generates editorial
// SVG charts in `bench/charts/`.
//
// Usage:
//   goose-bench run [--only <substr>] [--runs <N>] [--record] [--label <tag>] [--strict]
//   goose-bench frontier [--only <substr>]
//   goose-bench compare --base <tag_or_sha> --head <tag_or_sha>
//   goose-bench plot

import std;
import os;
import csv;
import time;
import math;
import charts;

extern fn exec_cmd(cmd: const u8[:], buf: u8[:], out_len: i64&) -> i64 = "goose_exec_cmd";

const RESULTS_PATH = "bench/results.csv";
const BUILD_DIR = "/tmp/goose-antt/goose-bench-bin";
const PARETO_TOL: f64 = 0.02;
const ERR_EPS: f64 = 1.0e-12;

struct BenchRow {
    timestamp: u8[..32],
    commit: u8[..24],
    label: u8[..48],
    cpu: u8[..64],
    benchmark: u8[..40],
    unit: u8[..24],
    threads_mt: i64,
    t1_median: f64,
    mt_median: f64,
    c_t1_median: f64,
    c_mt_median: f64,
    err_metric: f64,
    diagnostic: u8[..64],
}

struct MetricResult {
    benchmark: u8[..40],
    unit: u8[..24],
    threads_mt: i64,
    t1_median: f64,
    mt_median: f64,
    c_t1_median: f64,
    c_mt_median: f64,
    err_metric: f64,
    diagnostic: u8[..64],
}

struct EngineSpec {
    pkg: const u8[:],
    mt_threads: i64,
    metric_a: const u8[:],
    metric_b: const u8[:],
}

// ---------------------------------------------------------------------------
// Fixed-capacity string & shell helpers
// ---------------------------------------------------------------------------

fn set_s24(dst: u8[..24]&, s: const u8[:]) {
    dst.clear();
    let n = min(s.len, 24);
    for i in 0..n { dst.push(s[i]); }
}

fn set_s32(dst: u8[..32]&, s: const u8[:]) {
    dst.clear();
    let n = min(s.len, 32);
    for i in 0..n { dst.push(s[i]); }
}

fn set_s40(dst: u8[..40]&, s: const u8[:]) {
    dst.clear();
    let n = min(s.len, 40);
    for i in 0..n { dst.push(s[i]); }
}

fn set_s48(dst: u8[..48]&, s: const u8[:]) {
    dst.clear();
    let n = min(s.len, 48);
    for i in 0..n { dst.push(s[i]); }
}

fn set_s64(dst: u8[..64]&, s: const u8[:]) {
    dst.clear();
    let n = min(s.len, 64);
    for i in 0..n { dst.push(s[i]); }
}

fn run_shell(cmd: const u8[:], out: u8[>..]&) -> i64 {
    var buf: u8[>..] = [];
    buf.resize(65536, 0);
    var n: i64 = 0;
    let rc = exec_cmd(cmd, buf, n);
    out.clear();
    for i in 0..n { out.push(buf[i]); }
    return rc;
}

fn detect_cc() -> u8[>..] {
    var out: u8[>..] = [];
    if run_shell("command -v clang 2>/dev/null", out) == 0 && trim(out).len > 0 {
        return str("clang");
    }
    if run_shell("command -v gcc 2>/dev/null", out) == 0 && trim(out).len > 0 {
        return str("gcc");
    }
    return str("cc");
}

fn detect_goose_bin() -> u8[>..] {
    var ev: u8[>..] = [];
    if env("GOOSE_BIN", ev) && trim(ev).len > 0 {
        return ev;
    }
    if file_exists("bin/goose") {
        return str("./bin/goose");
    }
    return str("goose");
}

fn detect_cpu_model() -> u8[>..] {
    var out: u8[>..] = [];
    let rc = run_shell("awk -F: '/model name/{gsub(/^[ \\t]+/, \"\", $2); print $2; exit}' /proc/cpuinfo 2>/dev/null", out);
    if rc == 0 && trim(out).len > 0 {
        var clean: u8[>..] = [];
        format(clean, trim(out));
        return clean;
    }
    if run_shell("sysctl -n machdep.cpu.brand_string 2>/dev/null", out) == 0 && trim(out).len > 0 {
        var clean: u8[>..] = [];
        format(clean, trim(out));
        return clean;
    }
    var fallback: u8[>..] = [];
    format(fallback, hardware_threads(), "-thread CPU");
    return fallback;
}

fn median_f64(vals: f64[:]) -> f64 {
    if vals.len == 0 { return 0.0; }
    var tmp: f64[>..] = [];
    for v in vals { tmp.push(v); }
    sort(tmp);
    let m = tmp.len / 2;
    if tmp.len % 2 == 1 { return tmp[m]; }
    return 0.5 * (tmp[m - 1] + tmp[m]);
}

fn parse_after(s: const u8[:], marker: const u8[:]) -> f64, bool {
    let pos = find(s, marker);
    if pos < 0 { return 0.0, false; }
    let start = pos + marker.len;
    var end = start;
    while end < s.len {
        let c = s[end];
        let ok = ascii::is_digit(c) || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E';
        if !ok { break; }
        end += 1;
    }
    if end == start { return 0.0, false; }
    return parse_flt(s[start..end]);
}

fn token_after(s: const u8[:], marker: const u8[:]) -> const u8[:] {
    let pos = find(s, marker);
    if pos < 0 { return ""; }
    let start = pos + marker.len;
    var end = start;
    while end < s.len {
        let c = s[end];
        if c == ' ' || c == '\n' || c == '\r' || c == ',' || c == ')' || c == '|' { break; }
        end += 1;
    }
    return s[start..end];
}

fn parse_after2(s: const u8[:], section: const u8[:], marker: const u8[:]) -> f64, bool {
    let p0 = find(s, section);
    if p0 < 0 { return 0.0, false; }
    return parse_after(s[p0 + section.len..], marker);
}

fn pad_right(out: u8[>..]&, s: const u8[:], width: i64) {
    format(out, s);
    var k = s.len;
    while k < width { out.push(' '); k += 1; }
}

fn pad_left(out: u8[>..]&, s: const u8[:], width: i64) {
    var k = s.len;
    while k < width { out.push(' '); k += 1; }
    format(out, s);
}

fn fmt_num(v: f64, decimals: i64) -> u8[>..] {
    var s: u8[>..] = [];
    format_flt(s, v, decimals);
    return s;
}

fn fmt_pct(delta_ratio: f64) -> u8[>..] {
    var s: u8[>..] = [];
    let pct = delta_ratio * 100.0;
    if pct >= 0.0 { s.push('+'); }
    format_flt(s, pct, 1);
    s.push('%');
    return s;
}

fn fmt_ratio(num: f64, den: f64) -> u8[>..] {
    var s: u8[>..] = [];
    if den <= 0.0 { format(s, "-"); return s; }
    format_flt(s, num / den, 2);
    s.push('x');
    return s;
}

// ---------------------------------------------------------------------------
// Pareto dominance logic (maximize t1, maximize mt, minimize err)
// ---------------------------------------------------------------------------

fn exact_dominates(a_t1: f64, a_mt: f64, a_err: f64, b_t1: f64, b_mt: f64, b_err: f64) -> bool {
    let ge_t1 = a_t1 >= b_t1;
    let ge_mt = a_mt >= b_mt;
    let le_err = a_err <= b_err + ERR_EPS;
    if !(ge_t1 && ge_mt && le_err) { return false; }
    return (a_t1 > b_t1) || (a_mt > b_mt) || (a_err + ERR_EPS < b_err);
}

fn tol_dominates(a_t1: f64, a_mt: f64, a_err: f64, b_t1: f64, b_mt: f64, b_err: f64, tol: f64) -> bool {
    let ge_t1 = a_t1 >= b_t1 * (1.0 - tol);
    let ge_mt = a_mt >= b_mt * (1.0 - tol);
    let le_err = a_err <= b_err + ERR_EPS;
    if !(ge_t1 && ge_mt && le_err) { return false; }
    let gt_t1 = a_t1 > b_t1 * (1.0 + tol);
    let gt_mt = a_mt > b_mt * (1.0 + tol);
    let lt_err = a_err + ERR_EPS < b_err;
    return gt_t1 || gt_mt || lt_err;
}

fn within_tol(a_t1: f64, a_mt: f64, a_err: f64, b_t1: f64, b_mt: f64, b_err: f64, tol: f64) -> bool {
    let ok_t1 = abs(a_t1 - b_t1) <= max(b_t1, 1.0e-9) * tol;
    let ok_mt = abs(a_mt - b_mt) <= max(b_mt, 1.0e-9) * tol;
    let ok_err = abs(a_err - b_err) <= max(b_err * 0.01, ERR_EPS);
    return ok_t1 && ok_mt && ok_err;
}

// Status codes: 0 = BASELINE, 1 = DOMINATES, 2 = PARETO, 3 = PARITY, 4 = REGRESSION
fn classify_vs_history(
    bench_name: const u8[:],
    t1: f64,
    mt: f64,
    err: f64,
    history: const BenchRow[:],
) -> i64, f64, f64, f64 {
    var idx: i64[>..] = [];
    for i in 0..history.len {
        if history[i].benchmark == bench_name { idx.push(i); }
    }
    if idx.len == 0 { return 0, 0.0, 0.0, 0.0; }

    var frontier: i64[>..] = [];
    for a in 0..idx.len {
        let ia = idx[a];
        var dom = false;
        for b in 0..idx.len {
            if a == b { continue; }
            let ib = idx[b];
            if exact_dominates(
                history[ib].t1_median, history[ib].mt_median, history[ib].err_metric,
                history[ia].t1_median, history[ia].mt_median, history[ia].err_metric,
            ) {
                dom = true;
                break;
            }
        }
        if !dom { frontier.push(ia); }
    }

    var ref_i = frontier[0];
    for k in 1..frontier.len {
        let fi = frontier[k];
        if history[fi].mt_median > history[ref_i].mt_median { ref_i = fi; }
    }
    let ref_t1 = history[ref_i].t1_median;
    let ref_mt = history[ref_i].mt_median;
    let ref_err = history[ref_i].err_metric;

    var dominated_by_frontier = false;
    var dominates_some_frontier = false;
    var near_frontier = false;

    for fi in frontier {
        let r = history[fi];
        if tol_dominates(r.t1_median, r.mt_median, r.err_metric, t1, mt, err, PARETO_TOL) {
            dominated_by_frontier = true;
        }
        if tol_dominates(t1, mt, err, r.t1_median, r.mt_median, r.err_metric, PARETO_TOL) {
            dominates_some_frontier = true;
        }
        if within_tol(t1, mt, err, r.t1_median, r.mt_median, r.err_metric, PARETO_TOL) {
            near_frontier = true;
        }
    }

    if dominated_by_frontier { return 4, ref_t1, ref_mt, ref_err; }
    if dominates_some_frontier { return 1, ref_t1, ref_mt, ref_err; }
    if near_frontier { return 3, ref_t1, ref_mt, ref_err; }
    return 2, ref_t1, ref_mt, ref_err;
}

fn status_name(code: i64) -> const u8[:] {
    match code {
        0 => "BASELINE",
        1 => "DOMINATES",
        2 => "PARETO",
        3 => "PARITY",
        4 => "REGRESSION",
        _ => "UNKNOWN",
    }
}

// ---------------------------------------------------------------------------
// CSV persistence (`bench/results.csv`)
// ---------------------------------------------------------------------------

fn load_results(path: const u8[:], rows: BenchRow[>..]&) {
    rows.clear();
    if !file_exists(path) { return; }
    var text: u8[>..] = [];
    if !read_file(path, text) { return; }

    var line_no: i64 = 0;
    csv::each_record(text) { fields =>
        line_no += 1;
        if line_no > 1 && fields.len >= 13 {
            let mt_th, ok0 = parse_int(fields[6]);
            let t1, ok1 = parse_flt(fields[7]);
            let mt, ok2 = parse_flt(fields[8]);
            let ct1, ok3 = parse_flt(fields[9]);
            let cmt, ok4 = parse_flt(fields[10]);
            let er, ok5 = parse_flt(fields[11]);
            if ok0 && ok1 && ok2 && ok3 && ok4 && ok5 {
                var row = BenchRow {
                    timestamp: [],
                    commit: [],
                    label: [],
                    cpu: [],
                    benchmark: [],
                    unit: [],
                    threads_mt: mt_th,
                    t1_median: t1,
                    mt_median: mt,
                    c_t1_median: ct1,
                    c_mt_median: cmt,
                    err_metric: er,
                    diagnostic: [],
                };
                set_s32(row.timestamp, fields[0]);
                set_s24(row.commit, fields[1]);
                set_s48(row.label, fields[2]);
                set_s64(row.cpu, fields[3]);
                set_s40(row.benchmark, fields[4]);
                set_s24(row.unit, fields[5]);
                set_s64(row.diagnostic, fields[12]);
                rows.push(row);
            }
        }
    };
}

fn save_results(path: const u8[:], rows: const BenchRow[:]) -> bool {
    var out: u8[>..] = [];
    format(out, "timestamp,commit,label,cpu,benchmark,unit,threads_mt,t1_median,mt_median,c_t1_median,c_mt_median,err_metric,diagnostic\n");
    for r in rows {
        csv::format_field(out, r.timestamp); out.push(',');
        csv::format_field(out, r.commit); out.push(',');
        csv::format_field(out, r.label); out.push(',');
        csv::format_field(out, r.cpu); out.push(',');
        csv::format_field(out, r.benchmark); out.push(',');
        csv::format_field(out, r.unit); out.push(',');
        format(out, r.threads_mt, ",");
        format_flt(out, r.t1_median, 3); out.push(',');
        format_flt(out, r.mt_median, 3); out.push(',');
        format_flt(out, r.c_t1_median, 3); out.push(',');
        format_flt(out, r.c_mt_median, 3); out.push(',');
        format_flt(out, r.err_metric, 9); out.push(',');
        csv::format_field(out, r.diagnostic);
        out.push('\n');
    }
    return write_file_atomic(path, out);
}

// ---------------------------------------------------------------------------
// Engine + C baseline building & output parsing
// ---------------------------------------------------------------------------

fn get_git_commit() -> u8[>..] {
    var out: u8[>..] = [];
    let rc = run_shell("git rev-parse --short HEAD 2>/dev/null", out);
    if rc != 0 { return str("unknown"); }
    var dirty: u8[>..] = [];
    let drc = run_shell("git status --porcelain -- examples/ goose_logic/ goose_antt/ 2>/dev/null", dirty);
    var res: u8[>..] = [];
    format(res, trim(out));
    if drc == 0 && trim(dirty).len > 0 { format(res, "-dirty"); }
    return res;
}

fn get_utc_timestamp() -> u8[>..] {
    var out: u8[>..] = [];
    time::format_time(out, time_ns() / 1_000_000_000);
    return out;
}

fn build_goose_engine(cc: const u8[:], goose_bin: const u8[:], pkg: const u8[:]) -> bool {
    var cmd: u8[>..] = [];
    format(
        cmd,
        "mkdir -p ", BUILD_DIR,
        " && GOOSE_CC=", cc, " ", goose_bin, " build --simd native examples/", pkg,
        "/main.goose -o ", BUILD_DIR, "/gs_", pkg, " 2>&1"
    );
    var out: u8[>..] = [];
    let rc = run_shell(cmd, out);
    if rc != 0 {
        var msg: u8[>..] = [];
        format(msg, "ERROR: failed to build Goose examples/", pkg, ":\n", out, "\n");
        write_stderr(msg);
        return false;
    }
    return true;
}

fn build_c_baseline(cc: const u8[:], pkg: const u8[:]) -> bool {
    var src: u8[>..] = [];
    format(src, "bench/c_baselines/", pkg, ".c");
    if !file_exists(src) { return false; }
    var cmd: u8[>..] = [];
    format(
        cmd,
        "mkdir -p ", BUILD_DIR,
        " && ", cc, " -O3 -march=native -ffp-contract=fast -pthread ",
        src, " -lm -o ", BUILD_DIR, "/c_", pkg, " 2>&1"
    );
    var out: u8[>..] = [];
    let rc = run_shell(cmd, out);
    if rc != 0 {
        var msg: u8[>..] = [];
        format(msg, "ERROR: failed to build C baseline ", src, ":\n", out, "\n");
        write_stderr(msg);
        return false;
    }
    return true;
}

fn run_bin_once(bin_path: const u8[:], threads: i64, out: u8[>..]&) -> bool {
    var cmd: u8[>..] = [];
    format(cmd, "GOOSE_THREADS=", threads, " ", bin_path, " --bench 2>&1");
    let rc = run_shell(cmd, out);
    if rc != 0 {
        var msg: u8[>..] = [];
        format(msg, "ERROR: ", bin_path, " (T=", threads, ") exited ", rc, ":\n", out, "\n");
        write_stderr(msg);
        return false;
    }
    return true;
}

fn parse_engine_output(
    pkg: const u8[:],
    line: const u8[:],
    val_a: f64&,
    err_a: f64&,
    diag_a: u8[..64]&,
    val_b: f64&,
    err_b: f64&,
    diag_b: u8[..64]&,
) -> bool {
    val_a = 0.0; err_a = 0.0; diag_a.clear();
    val_b = 0.0; err_b = 0.0; diag_b.clear();

    if pkg == "dna_align" {
        let sw, ok1 = parse_after2(line, "sw64:", "ms (");
        let my, ok2 = parse_after2(line, "myers64x8:", "ms (");
        if !(ok1 && ok2) { return false; }
        val_a = sw; val_b = my;
        var da: u8[>..] = []; format(da, "sw_sum=", token_after(line, "sw_sum=")); set_s64(diag_a, da);
        var db: u8[>..] = []; format(db, "my_sum=", token_after(line, "my_sum=")); set_s64(diag_b, db);
        return true;
    }
    if pkg == "hodgkin_huxley" {
        let mns, ok1 = parse_after(line, "ms (");
        if !ok1 { return false; }
        val_a = mns;
        var da: u8[>..] = []; format(da, "spikes=", token_after(line, "spikes=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "molecular_dynamics" {
        let mas, ok1 = parse_after(line, "ms (");
        let de, ok2 = parse_after(line, "dE/E=");
        if !(ok1 && ok2) { return false; }
        val_a = mas; err_a = de;
        var da: u8[>..] = []; format(da, "|p|/N=", token_after(line, "|p|/N=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "pair_hmm" {
        let gc, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "ref_max_err=");
        if !(ok1 && ok2) { return false; }
        val_a = gc; err_a = er;
        var da: u8[>..] = []; format(da, "sum=", token_after(line, "sum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "quantum_chem" {
        let boys, ok1 = parse_after2(line, "boys:", "ms (");
        let berr, ok2 = parse_after2(line, "boys:", "err=");
        let pbe, ok3 = parse_after2(line, "pbe:", "ms (");
        let prel, ok4 = parse_after2(line, "pbe:", "rel=");
        if !(ok1 && ok2 && ok3 && ok4) { return false; }
        val_a = boys; err_a = berr; val_b = pbe; err_b = prel;
        set_s64(diag_a, "boys_F0..F4"); set_s64(diag_b, "pbe_xc");
        return true;
    }
    if pkg == "pme_electrostatics" {
        let gp, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "ref_max_rel=");
        if !(ok1 && ok2) { return false; }
        val_a = gp; err_a = er;
        var da: u8[>..] = []; format(da, "sum=", token_after(line, "sum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "mc_dose" {
        let mp, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "E_err=");
        if !(ok1 && ok2) { return false; }
        val_a = mp; err_a = er;
        var da: u8[>..] = []; format(da, "dep_frac=", token_after(line, "dep_frac=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "vina_dock" {
        let gp, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "ref_max_err=");
        if !(ok1 && ok2) { return false; }
        val_a = gp; err_a = er;
        var da: u8[>..] = []; format(da, "E=", token_after(line, "E=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "ctdna_call" {
        let me, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "ref_max_rel=");
        if !(ok1 && ok2) { return false; }
        val_a = me; err_a = er;
        var da: u8[>..] = []; format(da, "calls=", token_after(line, "calls=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "wfa_align" {
        let wf, ok1 = parse_after2(line, "wfa2:", "ms (");
        let ch, ok2 = parse_after2(line, "chain:", "ms (");
        if !(ok1 && ok2) { return false; }
        val_a = wf; val_b = ch;
        var da: u8[>..] = []; format(da, "wfa_sum=", token_after(line, "wfa_sum=")); set_s64(diag_a, da);
        var db: u8[>..] = []; format(db, "chn_sum=", token_after(line, "chn_sum=")); set_s64(diag_b, db);
        return true;
    }
    if pkg == "tumor_pde" {
        let gv, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "mass_err=");
        if !(ok1 && ok2) { return false; }
        val_a = gv; err_a = er;
        var da: u8[>..] = []; format(da, "mass=", token_after(line, "tumor_mass=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "fusion_pic" {
        let gp, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "B_dE/E=");
        if !(ok1 && ok2) { return false; }
        val_a = gp; err_a = er;
        var da: u8[>..] = []; format(da, "KE=", token_after(line, "KE=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "phylo_like" {
        let gn, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "ref_max_rel=");
        if !(ok1 && ok2) { return false; }
        val_a = gn; err_a = er;
        var da: u8[>..] = []; format(da, "ll=", token_after(line, "ll=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "rad_transfer" {
        let gl, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "ref_max_err=");
        if !(ok1 && ok2) { return false; }
        val_a = gl; err_a = er;
        var da: u8[>..] = []; format(da, "sum_R=", token_after(line, "sum_R=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "ct_recon" {
        let gv, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "ref_max_err=");
        if !(ok1 && ok2) { return false; }
        val_a = gv; err_a = er;
        var da: u8[>..] = []; format(da, "sum=", token_after(line, "sum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "tsunami_swe" {
        let gc, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "vol_err=");
        if !(ok1 && ok2) { return false; }
        val_a = gc; err_a = er;
        var da: u8[>..] = []; format(da, "vol=", token_after(line, "vol=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "battery_spme" {
        let gs, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "ref_max_err=");
        if !(ok1 && ok2) { return false; }
        val_a = gs; err_a = er;
        var da: u8[>..] = []; format(da, "v_avg=", token_after(line, "v_avg=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "seismic_fdtd" {
        let gc, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "eq_err=");
        if !(ok1 && ok2) { return false; }
        val_a = gc; err_a = er;
        var da: u8[>..] = []; format(da, "ke=", token_after(line, "ke=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "cardiac_mono" {
        let gv, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "rest_err=");
        if !(ok1 && ok2) { return false; }
        val_a = gv; err_a = er;
        var da: u8[>..] = []; format(da, "u_sum=", token_after(line, "u_sum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "wildfire_spread" {
        let gc, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "eq_err=");
        if !(ok1 && ok2) { return false; }
        val_a = gc; err_a = er;
        var da: u8[>..] = []; format(da, "smoke=", token_after(line, "smoke=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "epi_seir" {
        let gr, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "pop_err=");
        if !(ok1 && ok2) { return false; }
        val_a = gr; err_a = er;
        var da: u8[>..] = []; format(da, "r_sum=", token_after(line, "r_sum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "mri_cs" {
        let mp, ok1 = parse_after(line, "ms (");
        if !ok1 { return false; }
        val_a = mp; err_a = 0.0;
        var da: u8[>..] = []; format(da, "sum=", token_after(line, "sum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "cryo_em" {
        let gc, ok1 = parse_after(line, "ms (");
        if !ok1 { return false; }
        val_a = gc; err_a = 0.0;
        var da: u8[>..] = []; format(da, "ll_sum=", token_after(line, "ll_sum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "protein_evo" {
        let gm, ok1 = parse_after(line, "ms (");
        if !ok1 { return false; }
        val_a = gm; err_a = 0.0;
        var da: u8[>..] = []; format(da, "z_sum=", token_after(line, "z_sum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "flash_attn" {
        let gf, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "max_err=");
        if !(ok1 && ok2) { return false; }
        val_a = gf; err_a = er;
        var da: u8[>..] = []; format(da, "o_sum=", token_after(line, "o_sum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "rkl2_sts" {
        let gv, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "max_err=");
        if !(ok1 && ok2) { return false; }
        val_a = gv; err_a = er;
        var da: u8[>..] = []; format(da, "mass=", token_after(line, "mass=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "cryo_bnb" {
        let gc, ok1 = parse_after(line, "ms (");
        if !ok1 { return false; }
        val_a = gc; err_a = 0.0;
        var da: u8[>..] = []; format(da, "ref_sum=", token_after(line, "ref_sum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "astar_align" {
        let kr, ok1 = parse_after(line, "ms (");
        if !ok1 { return false; }
        val_a = kr; err_a = 0.0;
        var da: u8[>..] = []; format(da, "ed_sum=", token_after(line, "ed_sum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "sparse_flash" {
        let gf, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "max_err=");
        if !(ok1 && ok2) { return false; }
        val_a = gf; err_a = er;
        var da: u8[>..] = []; format(da, "o_sum=", token_after(line, "o_sum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "fmm_nbody" {
        let gp, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "rel_err=");
        if !(ok1 && ok2) { return false; }
        val_a = gp; err_a = er;
        var da: u8[>..] = []; format(da, "pot_sum=", token_after(line, "pot_sum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "multigrid_3d" {
        let gv, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "rel_res=");
        if !(ok1 && ok2) { return false; }
        val_a = gv; err_a = er;
        var da: u8[>..] = []; format(da, "u_sum=", token_after(line, "u_sum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "lowrank_evo" {
        let gf, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "rel_err=");
        if !(ok1 && ok2) { return false; }
        val_a = gf; err_a = er;
        var da: u8[>..] = []; format(da, "z_sum=", token_after(line, "z_sum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "climate_gcm" {
        let gv, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "mass_err=");
        if !(ok1 && ok2) { return false; }
        val_a = gv; err_a = er;
        var da: u8[>..] = []; format(da, "energy=", token_after(line, "energy=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "sinkhorn_ot" {
        let gf, ok1 = parse_after(line, "ms (");
        let er, ok2 = parse_after(line, "marg_err=");
        if !(ok1 && ok2) { return false; }
        val_a = gf; err_a = er;
        var da: u8[>..] = []; format(da, "w2_sum=", token_after(line, "w2_sum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "ssm_hyena" {
        let gf, ok1 = parse_after(line, "throughput=");
        let er, ok2 = parse_after(line, "max_err=");
        if !(ok1 && ok2) { return false; }
        val_a = gf; err_a = er;
        var da: u8[>..] = []; format(da, "y_l2=", token_after(line, "y_l2=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "cheb_quantum" {
        let gf, ok1 = parse_after(line, "throughput=");
        let er, ok2 = parse_after(line, "norm_err=");
        if !(ok1 && ok2) { return false; }
        val_a = gf; err_a = er;
        var da: u8[>..] = []; format(da, "mean_x=", token_after(line, "mean_x=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "pq_ann" {
        let gf, ok1 = parse_after(line, "throughput=");
        let er, ok2 = parse_after(line, "err=");
        if !(ok1 && ok2) { return false; }
        val_a = gf; err_a = er;
        var da: u8[>..] = []; format(da, "idx_sum=", token_after(line, "idx_sum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "var_poisson_cg" {
        let gf, ok1 = parse_after(line, "throughput=");
        let er, ok2 = parse_after(line, "rel_res=");
        if !(ok1 && ok2) { return false; }
        val_a = gf; err_a = er;
        var da: u8[>..] = []; format(da, "u_sum=", token_after(line, "u_sum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "nystrom_gp" {
        let gf, ok1 = parse_after(line, "metric=");
        let er, ok2 = parse_after(line, "rmse=");
        if !(ok1 && ok2) { return false; }
        val_a = gf; err_a = er;
        var da: u8[>..] = []; format(da, "pred_sum=", token_after(line, "checksum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "edt_3d" {
        let gf, ok1 = parse_after(line, "metric=");
        let er, ok2 = parse_after(line, "err=");
        if !(ok1 && ok2) { return false; }
        val_a = gf; err_a = er;
        var da: u8[>..] = []; format(da, "d2_sum=", token_after(line, "checksum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "ppr_push" {
        let gf, ok1 = parse_after(line, "metric=");
        let er, ok2 = parse_after(line, "err=");
        if !(ok1 && ok2) { return false; }
        val_a = gf; err_a = er;
        var da: u8[>..] = []; format(da, "mass=", token_after(line, "checksum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "mla_attn" {
        let gf, ok1 = parse_after(line, "metric=");
        let er, ok2 = parse_after(line, "err=");
        if !(ok1 && ok2) { return false; }
        val_a = gf; err_a = er;
        var da: u8[>..] = []; format(da, "out_sum=", token_after(line, "checksum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "moe_fused" {
        let gf, ok1 = parse_after(line, "metric=");
        let er, ok2 = parse_after(line, "err=");
        if !(ok1 && ok2) { return false; }
        val_a = gf; err_a = er;
        var da: u8[>..] = []; format(da, "y_sum=", token_after(line, "checksum=")); set_s64(diag_a, da);
        return true;
    }
    if pkg == "int4_gemv" {
        let gf, ok1 = parse_after(line, "metric=");
        let er, ok2 = parse_after(line, "err=");
        if !(ok1 && ok2) { return false; }
        val_a = gf; err_a = er;
        var da: u8[>..] = []; format(da, "y_sum=", token_after(line, "checksum=")); set_s64(diag_a, da);
        return true;
    }
    return false;
}

fn measure_binary(
    pkg: const u8[:],
    bin_path: const u8[:],
    mt_th: i64,
    n_runs: i64,
    t1_a_med: f64&,
    mt_a_med: f64&,
    err_a_out: f64&,
    diag_a_out: u8[..64]&,
    t1_b_med: f64&,
    mt_b_med: f64&,
    err_b_out: f64&,
    diag_b_out: u8[..64]&,
) -> bool {
    var t1_a: f64[>..] = []; var t1_b: f64[>..] = [];
    var mt_a: f64[>..] = []; var mt_b: f64[>..] = [];
    var out: u8[>..] = [];

    for r in 0..n_runs + 1 {
        if !run_bin_once(bin_path, 1, out) { return false; }
        var va: f64 = 0.0; var ea: f64 = 0.0; var da: u8[..64] = [];
        var vb: f64 = 0.0; var eb: f64 = 0.0; var db: u8[..64] = [];
        if !parse_engine_output(pkg, out, va, ea, da, vb, eb, db) {
            var msg: u8[>..] = [];
            format(msg, "ERROR: could not parse ", bin_path, " output: ", out, "\n");
            write_stderr(msg);
            return false;
        }
        if r > 0 {
            t1_a.push(va); t1_b.push(vb);
            err_a_out = ea; err_b_out = eb;
            diag_a_out = da; diag_b_out = db;
        }
    }
    for r in 0..n_runs + 1 {
        if !run_bin_once(bin_path, mt_th, out) { return false; }
        var va: f64 = 0.0; var ea: f64 = 0.0; var da: u8[..64] = [];
        var vb: f64 = 0.0; var eb: f64 = 0.0; var db: u8[..64] = [];
        if !parse_engine_output(pkg, out, va, ea, da, vb, eb, db) { return false; }
        if r > 0 {
            mt_a.push(va); mt_b.push(vb);
            err_a_out = ea; err_b_out = eb;
            diag_a_out = da; diag_b_out = db;
        }
    }
    t1_a_med = median_f64(t1_a);
    mt_a_med = median_f64(mt_a);
    t1_b_med = median_f64(t1_b);
    mt_b_med = median_f64(mt_b);
    return true;
}

fn benchmark_engine(
    cc: const u8[:],
    goose_bin: const u8[:],
    spec: EngineSpec,
    n_runs: i64,
    results: MetricResult[>..]&,
) -> bool {
    let hw = hardware_threads();
    let mt_th = min(spec.mt_threads, hw);

    if !build_goose_engine(cc, goose_bin, spec.pkg) { return false; }
    let has_c = build_c_baseline(cc, spec.pkg);

    var gs_bin: u8[>..] = [];
    format(gs_bin, BUILD_DIR, "/gs_", spec.pkg);
    var g_t1_a: f64 = 0.0; var g_mt_a: f64 = 0.0; var g_ea: f64 = 0.0; var g_da: u8[..64] = [];
    var g_t1_b: f64 = 0.0; var g_mt_b: f64 = 0.0; var g_eb: f64 = 0.0; var g_db: u8[..64] = [];
    if !measure_binary(spec.pkg, gs_bin, mt_th, n_runs, g_t1_a, g_mt_a, g_ea, g_da, g_t1_b, g_mt_b, g_eb, g_db) {
        return false;
    }

    var c_t1_a: f64 = 0.0; var c_mt_a: f64 = 0.0; var c_ea: f64 = 0.0; var c_da: u8[..64] = [];
    var c_t1_b: f64 = 0.0; var c_mt_b: f64 = 0.0; var c_eb: f64 = 0.0; var c_db: u8[..64] = [];
    if has_c {
        var c_bin: u8[>..] = [];
        format(c_bin, BUILD_DIR, "/c_", spec.pkg);
        if !measure_binary(spec.pkg, c_bin, mt_th, n_runs, c_t1_a, c_mt_a, c_ea, c_da, c_t1_b, c_mt_b, c_eb, c_db) {
            return false;
        }
    }

    var unit_a: const u8[:] = "ops/s";
    var unit_b: const u8[:] = "ops/s";
    if spec.pkg == "dna_align" { unit_a = "GCUPS"; unit_b = "GCUPS"; }
    else if spec.pkg == "hodgkin_huxley" { unit_a = "M neuron-steps/s"; }
    else if spec.pkg == "molecular_dynamics" { unit_a = "M atom-steps/s"; }
    else if spec.pkg == "pair_hmm" { unit_a = "GCUPS"; }
    else if spec.pkg == "quantum_chem" { unit_a = "M pts/s"; unit_b = "M pts/s"; }
    else if spec.pkg == "pme_electrostatics" { unit_a = "G pairs/s"; }
    else if spec.pkg == "mc_dose" { unit_a = "M photons/s"; }
    else if spec.pkg == "vina_dock" { unit_a = "G pairs/s"; }
    else if spec.pkg == "ctdna_call" { unit_a = "M evals/s"; }
    else if spec.pkg == "wfa_align" { unit_a = "K reads/s"; unit_b = "M anchors/s"; }
    else if spec.pkg == "tumor_pde" { unit_a = "G vox-steps/s"; }
    else if spec.pkg == "fusion_pic" { unit_a = "G p-steps/s"; }
    else if spec.pkg == "phylo_like" { unit_a = "G node-sites/s"; }
    else if spec.pkg == "rad_transfer" { unit_a = "G layer-cols/s"; }
    else if spec.pkg == "ct_recon" { unit_a = "G vox-proj/s"; }
    else if spec.pkg == "tsunami_swe" { unit_a = "G cell-steps/s"; }
    else if spec.pkg == "battery_spme" { unit_a = "G shell-steps/s"; }
    else if spec.pkg == "seismic_fdtd" { unit_a = "G cell-steps/s"; }
    else if spec.pkg == "cardiac_mono" { unit_a = "G vox-steps/s"; }
    else if spec.pkg == "wildfire_spread" { unit_a = "G cell-steps/s"; }
    else if spec.pkg == "epi_seir" { unit_a = "G reg-days/s"; }
    else if spec.pkg == "mri_cs" { unit_a = "M pix-iters/s"; }
    else if spec.pkg == "cryo_em" { unit_a = "G cmp/s"; }
    else if spec.pkg == "protein_evo" { unit_a = "G tri-mac/s"; }
    else if spec.pkg == "flash_attn" { unit_a = "GFLOP/s"; }
    else if spec.pkg == "rkl2_sts" { unit_a = "G eff-vox-steps/s"; }
    else if spec.pkg == "cryo_bnb" { unit_a = "G eff-cmp/s"; }
    else if spec.pkg == "astar_align" { unit_a = "K reads/s"; }
    else if spec.pkg == "sparse_flash" { unit_a = "G eff-FLOP/s"; }
    else if spec.pkg == "fmm_nbody" { unit_a = "G eff-pairs/s"; }
    else if spec.pkg == "multigrid_3d" { unit_a = "G eff-vox-steps/s"; }
    else if spec.pkg == "lowrank_evo" { unit_a = "G eff-FLOP/s"; }
    else if spec.pkg == "climate_gcm" { unit_a = "G eff-cell-stages/s"; }
    else if spec.pkg == "sinkhorn_ot" { unit_a = "G eff-FLOP/s"; }
    else if spec.pkg == "ssm_hyena" { unit_a = "G eff-FLOP/s"; }
    else if spec.pkg == "cheb_quantum" { unit_a = "G eff-site-stages/s"; }
    else if spec.pkg == "pq_ann" { unit_a = "G eff-FLOP/s"; }
    else if spec.pkg == "var_poisson_cg" { unit_a = "G eff-nnz/s"; }
    else if spec.pkg == "nystrom_gp" { unit_a = "G eff-FLOP/s"; }
    else if spec.pkg == "edt_3d" { unit_a = "G vox/s"; }
    else if spec.pkg == "ppr_push" { unit_a = "G eff-edges/s"; }
    else if spec.pkg == "mla_attn" { unit_a = "G eff-FLOP/s"; }
    else if spec.pkg == "moe_fused" { unit_a = "GFLOP/s"; }
    else if spec.pkg == "int4_gemv" { unit_a = "G eff-FLOP/s"; }

    var m1 = MetricResult {
        benchmark: [], unit: [], threads_mt: mt_th,
        t1_median: g_t1_a, mt_median: g_mt_a,
        c_t1_median: c_t1_a, c_mt_median: c_mt_a,
        err_metric: g_ea, diagnostic: g_da,
    };
    set_s40(m1.benchmark, spec.metric_a);
    set_s24(m1.unit, unit_a);
    results.push(m1);

    if spec.metric_b.len > 0 {
        var m2 = MetricResult {
            benchmark: [], unit: [], threads_mt: mt_th,
            t1_median: g_t1_b, mt_median: g_mt_b,
            c_t1_median: c_t1_b, c_mt_median: c_mt_b,
            err_metric: g_eb, diagnostic: g_db,
        };
        set_s40(m2.benchmark, spec.metric_b);
        set_s24(m2.unit, unit_b);
        results.push(m2);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Subcommands: run, frontier, compare, plot
// ---------------------------------------------------------------------------

fn cmd_run(only: const u8[:], n_runs: i64, do_record: bool, label: const u8[:], strict: bool) -> i64 {
    let specs: EngineSpec[44] = [
        EngineSpec { pkg: "dna_align", mt_threads: 16, metric_a: "dna_align:sw64", metric_b: "dna_align:myers64x8" },
        EngineSpec { pkg: "hodgkin_huxley", mt_threads: 16, metric_a: "hodgkin_huxley", metric_b: "" },
        EngineSpec { pkg: "molecular_dynamics", mt_threads: 8, metric_a: "molecular_dynamics", metric_b: "" },
        EngineSpec { pkg: "pair_hmm", mt_threads: 16, metric_a: "pair_hmm", metric_b: "" },
        EngineSpec { pkg: "quantum_chem", mt_threads: 16, metric_a: "quantum_chem:boys", metric_b: "quantum_chem:pbe" },
        EngineSpec { pkg: "pme_electrostatics", mt_threads: 16, metric_a: "pme_electrostatics", metric_b: "" },
        EngineSpec { pkg: "mc_dose", mt_threads: 16, metric_a: "mc_dose", metric_b: "" },
        EngineSpec { pkg: "vina_dock", mt_threads: 16, metric_a: "vina_dock", metric_b: "" },
        EngineSpec { pkg: "ctdna_call", mt_threads: 16, metric_a: "ctdna_call", metric_b: "" },
        EngineSpec { pkg: "wfa_align", mt_threads: 16, metric_a: "wfa_align:wfa2", metric_b: "wfa_align:chain" },
        EngineSpec { pkg: "tumor_pde", mt_threads: 16, metric_a: "tumor_pde", metric_b: "" },
        EngineSpec { pkg: "fusion_pic", mt_threads: 16, metric_a: "fusion_pic", metric_b: "" },
        EngineSpec { pkg: "phylo_like", mt_threads: 16, metric_a: "phylo_like", metric_b: "" },
        EngineSpec { pkg: "rad_transfer", mt_threads: 16, metric_a: "rad_transfer", metric_b: "" },
        EngineSpec { pkg: "ct_recon", mt_threads: 16, metric_a: "ct_recon", metric_b: "" },
        EngineSpec { pkg: "tsunami_swe", mt_threads: 16, metric_a: "tsunami_swe", metric_b: "" },
        EngineSpec { pkg: "battery_spme", mt_threads: 16, metric_a: "battery_spme", metric_b: "" },
        EngineSpec { pkg: "seismic_fdtd", mt_threads: 16, metric_a: "seismic_fdtd", metric_b: "" },
        EngineSpec { pkg: "cardiac_mono", mt_threads: 16, metric_a: "cardiac_mono", metric_b: "" },
        EngineSpec { pkg: "wildfire_spread", mt_threads: 16, metric_a: "wildfire_spread", metric_b: "" },
        EngineSpec { pkg: "epi_seir", mt_threads: 16, metric_a: "epi_seir", metric_b: "" },
        EngineSpec { pkg: "mri_cs", mt_threads: 16, metric_a: "mri_cs", metric_b: "" },
        EngineSpec { pkg: "cryo_em", mt_threads: 16, metric_a: "cryo_em", metric_b: "" },
        EngineSpec { pkg: "protein_evo", mt_threads: 16, metric_a: "protein_evo", metric_b: "" },
        EngineSpec { pkg: "flash_attn", mt_threads: 16, metric_a: "flash_attn", metric_b: "" },
        EngineSpec { pkg: "rkl2_sts", mt_threads: 16, metric_a: "rkl2_sts", metric_b: "" },
        EngineSpec { pkg: "cryo_bnb", mt_threads: 16, metric_a: "cryo_bnb", metric_b: "" },
        EngineSpec { pkg: "astar_align", mt_threads: 16, metric_a: "astar_align", metric_b: "" },
        EngineSpec { pkg: "sparse_flash", mt_threads: 16, metric_a: "sparse_flash", metric_b: "" },
        EngineSpec { pkg: "fmm_nbody", mt_threads: 16, metric_a: "fmm_nbody", metric_b: "" },
        EngineSpec { pkg: "multigrid_3d", mt_threads: 16, metric_a: "multigrid_3d", metric_b: "" },
        EngineSpec { pkg: "lowrank_evo", mt_threads: 16, metric_a: "lowrank_evo", metric_b: "" },
        EngineSpec { pkg: "climate_gcm", mt_threads: 16, metric_a: "climate_gcm", metric_b: "" },
        EngineSpec { pkg: "sinkhorn_ot", mt_threads: 16, metric_a: "sinkhorn_ot", metric_b: "" },
        EngineSpec { pkg: "ssm_hyena", mt_threads: 8, metric_a: "ssm_hyena", metric_b: "" },
        EngineSpec { pkg: "cheb_quantum", mt_threads: 16, metric_a: "cheb_quantum", metric_b: "" },
        EngineSpec { pkg: "pq_ann", mt_threads: 16, metric_a: "pq_ann", metric_b: "" },
        EngineSpec { pkg: "var_poisson_cg", mt_threads: 16, metric_a: "var_poisson_cg", metric_b: "" },
        EngineSpec { pkg: "nystrom_gp", mt_threads: 8, metric_a: "nystrom_gp", metric_b: "" },
        EngineSpec { pkg: "edt_3d", mt_threads: 16, metric_a: "edt_3d", metric_b: "" },
        EngineSpec { pkg: "ppr_push", mt_threads: 16, metric_a: "ppr_push", metric_b: "" },
        EngineSpec { pkg: "mla_attn", mt_threads: 16, metric_a: "mla_attn", metric_b: "" },
        EngineSpec { pkg: "moe_fused", mt_threads: 16, metric_a: "moe_fused", metric_b: "" },
        EngineSpec { pkg: "int4_gemv", mt_threads: 16, metric_a: "int4_gemv", metric_b: "" },
    ];

    let cc = detect_cc();
    let goose_bin = detect_goose_bin();
    let cpu = detect_cpu_model();

    var history: BenchRow[>..] = [];
    load_results(RESULTS_PATH, history);

    var measured: MetricResult[>..] = [];
    for s in specs {
        if only.len > 0 && find(s.pkg, only) < 0 && find(s.metric_a, only) < 0 && find(s.metric_b, only) < 0 {
            continue;
        }
        var note: u8[>..] = [];
        format(note, "benchmarking ", s.pkg, " (Goose + C, 1 warmup + ", n_runs, " timed x 1T/", min(s.mt_threads, hardware_threads()), "T)...\n");
        write_stderr(note);
        if !benchmark_engine(cc, goose_bin, s, n_runs, measured) {
            return 2;
        }
    }

    if measured.len == 0 {
        print("No benchmarks matched filter.\n");
        return 1;
    }

    let ts = get_utc_timestamp();
    let sha = get_git_commit();

    var report: u8[>..] = [];
    format(report, "\nGoose AnTT Benchmark Report (commit=", sha, ", label=", label, ", cpu=", cpu, ", cc=", cc, ", runs=", n_runs, ")\n");
    format(report, "------------------------------------------------------------------------------------------------------------------------\n");
    pad_right(report, "Benchmark", 21);
    pad_left(report, "Goose 1T", 11);
    pad_left(report, "Goose MT", 11);
    pad_left(report, "C MT", 11);
    pad_left(report, "vs C", 7);
    pad_left(report, "MT vs F", 9);
    pad_left(report, "Unit", 17);
    format(report, "  Status\n");
    format(report, "------------------------------------------------------------------------------------------------------------------------\n");

    var n_dom: i64 = 0; var n_par: i64 = 0; var n_eq: i64 = 0; var n_reg: i64 = 0; var n_base: i64 = 0;

    for m in measured {
        let code, ref_t1, ref_mt, ref_err = classify_vs_history(
            m.benchmark, m.t1_median, m.mt_median, m.err_metric, history
        );
        if code == 0 { n_base += 1; }
        else if code == 1 { n_dom += 1; }
        else if code == 2 { n_par += 1; }
        else if code == 3 { n_eq += 1; }
        else if code == 4 { n_reg += 1; }

        pad_right(report, m.benchmark, 21);
        pad_left(report, fmt_num(m.t1_median, 2), 11);
        pad_left(report, fmt_num(m.mt_median, 2), 11);
        pad_left(report, fmt_num(m.c_mt_median, 2), 11);
        pad_left(report, fmt_ratio(m.mt_median, m.c_mt_median), 7);
        if code == 0 || ref_mt <= 0.0 {
            pad_left(report, "-", 9);
        } else {
            pad_left(report, fmt_pct((m.mt_median - ref_mt) / ref_mt), 9);
        }
        pad_left(report, m.unit, 17);
        format(report, "  ", status_name(code), " (", m.diagnostic, ")\n");
    }

    format(report, "------------------------------------------------------------------------------------------------------------------------\n");
    format(
        report,
        "Summary: dominates=", n_dom, " pareto=", n_par,
        " parity=", n_eq, " baseline=", n_base, " regressions=", n_reg, "\n"
    );
    print(report);

    if do_record {
        for m in measured {
            var row = BenchRow {
                timestamp: [], commit: [], label: [], cpu: [],
                benchmark: m.benchmark, unit: m.unit, threads_mt: m.threads_mt,
                t1_median: m.t1_median, mt_median: m.mt_median,
                c_t1_median: m.c_t1_median, c_mt_median: m.c_mt_median,
                err_metric: m.err_metric, diagnostic: m.diagnostic,
            };
            set_s32(row.timestamp, ts);
            set_s24(row.commit, sha);
            set_s48(row.label, label);
            set_s64(row.cpu, cpu);
            history.push(row);
        }
        if !save_results(RESULTS_PATH, history) {
            write_stderr("ERROR: failed to write bench/results.csv\n");
            return 2;
        }
        var saved: u8[>..] = [];
        format(saved, "Recorded ", measured.len, " benchmark rows to ", RESULTS_PATH, "\n");
        print(saved);
    }

    if strict && n_reg > 0 { return 1; }
    return 0;
}

fn cmd_frontier(only: const u8[:]) -> i64 {
    var history: BenchRow[>..] = [];
    load_results(RESULTS_PATH, history);
    if history.len == 0 {
        print("No recorded benchmark results in bench/results.csv yet.\n");
        return 0;
    }

    var names: u8[..40][>..] = [];
    for r in history {
        if only.len > 0 && find(r.benchmark, only) < 0 { continue; }
        var seen = false;
        for nm in names { if nm == r.benchmark { seen = true; break; } }
        if !seen { names.push(r.benchmark); }
    }

    var out: u8[>..] = [];
    format(out, "Current Pareto Frontier (", RESULTS_PATH, ")\n");
    format(out, "-------------------------------------------------------------------------------------------------------------\n");
    pad_right(out, "Benchmark", 21);
    pad_left(out, "Goose 1T", 11);
    pad_left(out, "Goose MT", 11);
    pad_left(out, "C MT", 11);
    pad_left(out, "vs C", 7);
    pad_left(out, "MT T", 5);
    pad_left(out, "Unit", 17);
    format(out, "  Commit / Label\n");
    format(out, "-------------------------------------------------------------------------------------------------------------\n");

    for nm in names {
        var idx: i64[>..] = [];
        for i in 0..history.len {
            if history[i].benchmark == nm { idx.push(i); }
        }
        for a in 0..idx.len {
            let ia = idx[a];
            var dom = false;
            for b in 0..idx.len {
                if a == b { continue; }
                let ib = idx[b];
                if exact_dominates(
                    history[ib].t1_median, history[ib].mt_median, history[ib].err_metric,
                    history[ia].t1_median, history[ia].mt_median, history[ia].err_metric,
                ) {
                    dom = true;
                    break;
                }
            }
            if !dom {
                let r = history[ia];
                pad_right(out, r.benchmark, 21);
                pad_left(out, fmt_num(r.t1_median, 2), 11);
                pad_left(out, fmt_num(r.mt_median, 2), 11);
                pad_left(out, fmt_num(r.c_mt_median, 2), 11);
                pad_left(out, fmt_ratio(r.mt_median, r.c_mt_median), 7);
                var ths: u8[>..] = []; format(ths, r.threads_mt, "T");
                pad_left(out, ths, 5);
                pad_left(out, r.unit, 17);
                format(out, "  ", r.commit, " [", r.label, "]\n");
            }
        }
    }
    print(out);
    return 0;
}

fn cmd_compare(base_tag: const u8[:], head_tag: const u8[:]) -> i64 {
    var history: BenchRow[>..] = [];
    load_results(RESULTS_PATH, history);
    if history.len == 0 {
        print("No recorded benchmark results in bench/results.csv yet.\n");
        return 1;
    }

    var names: u8[..40][>..] = [];
    for r in history {
        var seen = false;
        for nm in names { if nm == r.benchmark { seen = true; break; } }
        if !seen { names.push(r.benchmark); }
    }

    var out: u8[>..] = [];
    format(out, "Pareto Comparison: base=", base_tag, " -> head=", head_tag, "\n");
    format(out, "----------------------------------------------------------------------------------------------\n");
    pad_right(out, "Benchmark", 22);
    pad_left(out, "1T base", 11);
    pad_left(out, "1T head", 11);
    pad_left(out, "1T Δ", 8);
    pad_left(out, "MT base", 11);
    pad_left(out, "MT head", 11);
    pad_left(out, "MT Δ", 8);
    format(out, "  Status\n");
    format(out, "----------------------------------------------------------------------------------------------\n");

    for nm in names {
        var ib: i64 = -1; var ih: i64 = -1;
        for i in 0..history.len {
            let r = history[i];
            if r.benchmark != nm { continue; }
            if r.commit == base_tag || r.label == base_tag { ib = i; }
            if r.commit == head_tag || r.label == head_tag { ih = i; }
        }
        if ib < 0 || ih < 0 { continue; }
        let b = history[ib]; let h = history[ih];
        var st: const u8[:] = "PARETO";
        if tol_dominates(b.t1_median, b.mt_median, b.err_metric, h.t1_median, h.mt_median, h.err_metric, PARETO_TOL) {
            st = "REGRESSION";
        } else if tol_dominates(h.t1_median, h.mt_median, h.err_metric, b.t1_median, b.mt_median, b.err_metric, PARETO_TOL) {
            st = "DOMINATES";
        } else if within_tol(h.t1_median, h.mt_median, h.err_metric, b.t1_median, b.mt_median, b.err_metric, PARETO_TOL) {
            st = "PARITY";
        }

        pad_right(out, nm, 22);
        pad_left(out, fmt_num(b.t1_median, 2), 11);
        pad_left(out, fmt_num(h.t1_median, 2), 11);
        pad_left(out, fmt_pct((h.t1_median - b.t1_median) / max(b.t1_median, 1.0e-9)), 8);
        pad_left(out, fmt_num(b.mt_median, 2), 11);
        pad_left(out, fmt_num(h.mt_median, 2), 11);
        pad_left(out, fmt_pct((h.mt_median - b.mt_median) / max(b.mt_median, 1.0e-9)), 8);
        format(out, "  ", st, "\n");
    }
    print(out);
    return 0;
}

fn cmd_plot() -> i64 {
    var history: BenchRow[>..] = [];
    load_results(RESULTS_PATH, history);
    if history.len == 0 {
        write_stderr("No recorded benchmark results in bench/results.csv to plot.\n");
        return 1;
    }

    var names: u8[..40][>..] = [];
    for r in history {
        var seen = false;
        for nm in names { if nm == r.benchmark { seen = true; break; } }
        if !seen { names.push(r.benchmark); }
    }

    var plot_rows: PlotRow[>..] = [];
    var cpu: u8[..64] = [];
    for nm in names {
        var best_i: i64 = -1;
        for i in 0..history.len {
            if history[i].benchmark != nm { continue; }
            if best_i < 0 || history[i].mt_median > history[best_i].mt_median {
                best_i = i;
            }
        }
        if best_i >= 0 {
            let r = history[best_i];
            cpu = r.cpu;
            plot_rows.push(PlotRow {
                benchmark: r.benchmark,
                unit: r.unit,
                threads_mt: r.threads_mt,
                t1_median: r.t1_median,
                mt_median: r.mt_median,
                c_t1_median: r.c_t1_median,
                c_mt_median: r.c_mt_median,
                err_metric: r.err_metric,
            });
        }
    }

    if !is_dir("bench/charts") { let _ = make_dir("bench/charts"); }
    let ok1 = write_throughput_vs_c_svg("bench/charts/throughput_vs_c.svg", plot_rows, cpu);
    let ok2 = write_scaling_svg("bench/charts/scaling_1t_vs_mt.svg", plot_rows, cpu);
    if !(ok1 && ok2) {
        write_stderr("ERROR: failed to write SVG charts under bench/charts/\n");
        return 2;
    }
    print("Wrote bench/charts/throughput_vs_c.svg and bench/charts/scaling_1t_vs_mt.svg\n");
    return 0;
}

fn print_usage() {
    print("Usage:\n");
    print("  goose-bench run [--only <substr>] [--runs <N>] [--record] [--label <tag>] [--strict]\n");
    print("  goose-bench frontier [--only <substr>]\n");
    print("  goose-bench compare --base <commit|label> --head <commit|label>\n");
    print("  goose-bench plot\n");
}

fn main() {
    let av = args();
    if av.len < 2 || av[1] == "help" || av[1] == "--help" || av[1] == "-h" {
        print_usage();
        return;
    }

    let sub = av[1];
    var only: u8[>..] = [];
    var label: u8[>..] = [];
    format(label, "local");
    var base_tag: u8[>..] = [];
    var head_tag: u8[>..] = [];
    var n_runs: i64 = 3;
    var do_record = false;
    var strict = false;

    var i: i64 = 2;
    while i < av.len {
        let a = av[i];
        if a == "--only" && i + 1 < av.len {
            only.clear(); format(only, av[i + 1]); i += 2;
        } else if a == "--label" && i + 1 < av.len {
            label.clear(); format(label, av[i + 1]); i += 2;
        } else if a == "--base" && i + 1 < av.len {
            base_tag.clear(); format(base_tag, av[i + 1]); i += 2;
        } else if a == "--head" && i + 1 < av.len {
            head_tag.clear(); format(head_tag, av[i + 1]); i += 2;
        } else if a == "--runs" && i + 1 < av.len {
            let v, ok = parse_int(av[i + 1]);
            if ok && v >= 1 { n_runs = v; }
            i += 2;
        } else if a == "--record" {
            do_record = true; i += 1;
        } else if a == "--strict" {
            strict = true; i += 1;
        } else {
            var msg: u8[>..] = [];
            format(msg, "Unknown argument: ", a, "\n");
            write_stderr(msg);
            print_usage();
            exit(2);
        }
    }

    var rc: i64 = 0;
    if sub == "run" {
        rc = cmd_run(only, n_runs, do_record, label, strict);
        if rc == 0 && do_record {
            let _ = cmd_plot();
        }
    } else if sub == "frontier" {
        rc = cmd_frontier(only);
    } else if sub == "compare" {
        if base_tag.len == 0 || head_tag.len == 0 {
            write_stderr("compare requires --base <tag> --head <tag>\n");
            exit(2);
        }
        rc = cmd_compare(base_tag, head_tag);
    } else if sub == "plot" {
        rc = cmd_plot();
    } else {
        print_usage();
        rc = 2;
    }
    if rc != 0 { exit(rc); }
}
