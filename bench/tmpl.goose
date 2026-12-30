// Lightweight Mustache-style `{{key}}` template engine in pure Goose.
//
// Pairs cleanly with `embed_file("...")` for SVG/HTML/text generation without
// escaped-quote `format(out, ...)` boilerplate.

import std;

struct TmplVar {
    key: u8[..32],
    val: u8[..256],
}

fn tmpl_bind(vars: TmplVar[>..]&, key: const u8[:], val: const u8[:]) {
    var tv = TmplVar { key: [], val: [] };
    let kn = min(key.len, 32);
    for i in 0..kn { tv.key.push(key[i]); }
    let vn = min(val.len, 256);
    for i in 0..vn { tv.val.push(val[i]); }
    for &existing in vars {
        if existing.key == tv.key {
            existing.val = tv.val;
            return;
        }
    }
    vars.push(tv);
}

fn tmpl_bind_i64(vars: TmplVar[>..]&, key: const u8[:], v: i64) {
    var s: u8[>..] = [];
    format(s, v);
    tmpl_bind(vars, key, s);
}

fn tmpl_bind_f64(vars: TmplVar[>..]&, key: const u8[:], v: f64, decimals: i64) {
    var s: u8[>..] = [];
    format_flt(s, v, decimals);
    tmpl_bind(vars, key, s);
}

// Render `tmpl` into `out`, replacing every `{{key}}` placeholder with its bound
// value from `vars`. Unmatched placeholders are emitted verbatim.
fn tmpl_render(out: u8[>..]&, tmpl: const u8[:], vars: const TmplVar[:]) {
    var i: i64 = 0;
    while i < tmpl.len {
        if i + 3 < tmpl.len && tmpl[i] == '{' && tmpl[i + 1] == '{' {
            var j = i + 2;
            var found_close = false;
            while j + 1 < tmpl.len {
                if tmpl[j] == '}' && tmpl[j + 1] == '}' {
                    found_close = true;
                    break;
                }
                j += 1;
            }
            if found_close {
                let key = trim(tmpl[i + 2..j]);
                var matched = false;
                for v in vars {
                    if v.key == key {
                        format(out, v.val);
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    format(out, tmpl[i..j + 2]);
                }
                i = j + 2;
                continue;
            }
        }
        out.push(tmpl[i]);
        i += 1;
    }
}
