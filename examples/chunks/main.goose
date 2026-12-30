import std;
import chunks;

fn main() {
    var buf: u64[>..] = [0, 0, 0, 0, 0, 0, 0, 0];
    let a = number_rows_chunked(buf, 2);
    let b = number_rows(buf, 4);
    var ok = a.len == b.len;
    for i in 0..a.len {
        if a[i] != b[i] { ok = false; }
    }
    if ok {
        print("chunks ok\n");
    }
}
