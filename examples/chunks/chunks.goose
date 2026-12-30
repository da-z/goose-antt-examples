import std;

// Parallel row-numbering using Goose's `par for` + `.chunk(y, rows)`
// (statically disjoint writes checked by the Goose compiler) and direct
// `par for` index tabulation, verified against unmodified
// `upstream/rattle/rattle/examples/chunks/specs/Lib.antt`.

fn number_rows_chunked(pixels: const u64[:], rows: i64) -> u64[>..] {
    var out: u64[>..] = [];
    out.resize(pixels.len, 0);
    par for y in 0..rows {
        let row = out.chunk(y, rows);
        for j in 0..row.len {
            row[j] = y as u64;
        }
    }
    out
}

fn number_rows(pixels: const u64[:], width: i64) -> u64[>..] {
    var out: u64[>..] = [];
    out.resize(pixels.len, 0);
    par for i in 0..out.len {
        out[i] = (i / width) as u64;
    }
    out
}
