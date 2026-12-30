import std;
import os;
import tables;
import zlib_core;

// Emit a valid RFC 1950 zlib stream using stored RFC 1951 blocks and verified
// header / Adler-32 trailer helpers.
fn zlib_encode_stored(data: const u8[:]) -> u8[>..] {
    var out: u8[>..] = [0x78, 0x01];
    var pos: i64 = 0;
    if data.len == 0 {
        let hdr = stored_block_header(true, 0);
        for b in hdr { out.push(b); }
    } else {
        while pos < data.len {
            let rem = data.len - pos;
            let chunk_len = if rem > 65535 { 65535 } else { rem };
            let is_last = pos + chunk_len == data.len;
            let hdr = stored_block_header(is_last, chunk_len as u16);
            for b in hdr { out.push(b); }
            for i in pos..pos + chunk_len {
                out.push(data[i]);
            }
            pos += chunk_len;
        }
    }
    let tr = adler32_trailer(data);
    for b in tr { out.push(b); }
    out
}

fn main() {
    var msg: u8[>..] = [71, 111, 111, 115, 101, 45, 65, 110, 84, 84, 32, 122, 108, 105, 98, 33];
    let stream = zlib_encode_stored(msg);
    let _ = is_header(stream[0], stream[1]);
    let _ = stored_size(msg);
    var lens: u8[>..] = [1, 2, 2];
    let _ = huffman_is_complete(lens);
    let _ = huffman_is_lone(lens);
    let _ = huffman_is_empty(lens);
    write_stdout(stream);
}
