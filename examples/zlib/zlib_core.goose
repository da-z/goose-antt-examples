import std;

// Verified RFC 1950 / RFC 1951 core functions in pure Goose, checked against
// unmodified `upstream/rattle/rattle/examples/zlib/format/specs/`.

fn is_header(cmf: u8, flg: u8) -> bool {
    cmf % 16 == 8
        && cmf / 16 <= 7
        && (cmf as u16 * 256 + flg) % 31 == 0
        && flg / 32 % 2 == 0
}

fn stored_size(bytes: const u8[:]) -> u64 {
    let n = bytes.len as u64;
    6 + n + 5 * (n / 65535 + 1)
}

fn adler32(bytes: const u8[:]) -> u32 {
    var s1: u32 = 1;
    var s2: u32 = 0;
    for b in bytes {
        s1 = (s1 + b) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    s2 * 65536 + s1
}

fn adler32_trailer(bytes: const u8[:]) -> u8[>..] {
    let a = adler32(bytes);
    [
        ((a >> 24) & 255) as! u8,
        ((a >> 16) & 255) as! u8,
        ((a >> 8) & 255) as! u8,
        (a & 255) as! u8,
    ]
}

fn stored_block_header(final_block: bool, block_len: u16) -> u8[>..] {
    let b0: u8 = if final_block { 1 } else { 0 };
    let nlen: u16 = ~block_len;
    [
        b0,
        (block_len & 255) as! u8,
        (block_len >> 8) as! u8,
        (nlen & 255) as! u8,
        (nlen >> 8) as! u8,
    ]
}

fn huffman_count(lengths: const u8[:], target: u8) -> u32 {
    var total: u32 = 0;
    for l in lengths {
        if l == target {
            total += 1;
        }
    }
    total
}

fn huffman_used(lengths: const u8[:]) -> u32 {
    var acc: u32 = 0;
    for l in lengths {
        if l != 0 {
            acc += (32768 as u32) >> l;
        }
    }
    acc
}

fn huffman_is_complete(lengths: const u8[:]) -> bool {
    huffman_used(lengths) == 32768
}

fn huffman_is_lone(lengths: const u8[:]) -> bool {
    huffman_used(lengths) == 16384 && huffman_count(lengths, 1) == 1
}

fn huffman_is_empty(lengths: const u8[:]) -> bool {
    huffman_used(lengths) == 0
}
