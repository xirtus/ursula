//! Zero-dependency `opensing/v1` `.osing` voicebank archive engine (Bet M6).
//!
//! Includes:
//! - IEEE 802.3 CRC-32 (`slice-by-8`, compile-time 8×256 table).
//! - FIPS 180-4 SHA-256 (`aarch64` hardware `sha2` intrinsics with runtime feature detection
//!   plus portable scalar fallback).
//! - RFC 1951 DEFLATE inflate (`BTYPE=0` stored, `BTYPE=1` fixed Huffman, `BTYPE=2` dynamic
//!   Huffman) with strict `max_out` zip-bomb cap and bounds checks.
//! - RFC 1951 `BTYPE=0` stored-block DEFLATE encoder so JSON members use spec method `8`
//!   (`ZIP_DEFLATED`) while binary assets use zero-copy `ZIP_STORED` (method `0`).
//! - Hardened zero-copy ZIP parser rejecting path traversal, duplicate names, symlinks,
//!   encryption, mismatched local/central headers, CRC/length corruption, and truncation.
//! - Full `pack_osing`, `validate_osing`, `unpack_osing`, and `OsingArchive::read_member_bytes`.

use std::borrow::Cow;
use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::json::{self, Value};

pub const OPENSING_FORMAT: &str = "opensing/v1";
pub const MANIFEST_NAME: &str = "opensing.json";
pub const VOICE_CONFIG_NAME: &str = "voice.json";
pub const SHA256SUMS_NAME: &str = "SHA256SUMS.json";

pub const ZIP_METHOD_STORED: u16 = 0;
pub const ZIP_METHOD_DEFLATED: u16 = 8;

/// Default per-member decompression cap (256 MiB) guarding against zip bombs.
pub const DEFAULT_MAX_MEMBER_BYTES: usize = 256 * 1024 * 1024;
/// Default total uncompressed payload cap across an entire archive (1 GiB).
pub const DEFAULT_MAX_TOTAL_BYTES: usize = 1024 * 1024 * 1024;

/// Extensions that OpenSing requires to be stored uncompressed (`ZIP_STORED`, zero-copy ready).
pub const BINARY_EXTS: &[&str] = &[
    ".onnx",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".wav",
    ".flac",
    ".bin",
    ".safetensors",
];

pub const KNOWN_BACKENDS: &[&str] = &["formant-dsp", "neural-onnx", "ursula-hnm"];

// Fixed deterministic DOS timestamp (1980-01-01 00:00:00) for reproducible packs.
const DOS_TIME_ZERO: u16 = 0;
const DOS_DATE_EPOCH: u16 = (1 << 5) | 1;
const ZIP_FLAG_UTF8: u16 = 1 << 11;
const ZIP_FLAG_DATA_DESC: u16 = 1 << 3;
const ZIP_FLAG_ENCRYPTED: u16 = 1;

// ============================================================================
// 1. IEEE 802.3 CRC-32 (slice-by-8 compile-time tables)
// ============================================================================

const fn make_crc32_tables() -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            c = if (c & 1) != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            j += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut s = 1usize;
    while s < 8 {
        let mut i = 0usize;
        while i < 256 {
            let prev = t[s - 1][i];
            t[s][i] = (prev >> 8) ^ t[0][(prev & 0xff) as usize];
            i += 1;
        }
        s += 1;
    }
    t
}

const CRC32_T: [[u32; 256]; 8] = make_crc32_tables();

/// Computes IEEE 802.3 CRC-32 using slice-by-8 lookup tables.
pub fn crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    let mut chunks = data.chunks_exact(8);
    for ch in &mut chunks {
        let lo = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) ^ c;
        let hi = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]);
        c = CRC32_T[7][(lo & 0xff) as usize]
            ^ CRC32_T[6][((lo >> 8) & 0xff) as usize]
            ^ CRC32_T[5][((lo >> 16) & 0xff) as usize]
            ^ CRC32_T[4][(lo >> 24) as usize]
            ^ CRC32_T[3][(hi & 0xff) as usize]
            ^ CRC32_T[2][((hi >> 8) & 0xff) as usize]
            ^ CRC32_T[1][((hi >> 16) & 0xff) as usize]
            ^ CRC32_T[0][(hi >> 24) as usize];
    }
    for &b in chunks.remainder() {
        c = CRC32_T[0][((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

// ============================================================================
// 2. FIPS 180-4 SHA-256 (aarch64 HW sha2 + portable scalar fallback)
// ============================================================================

const SHA256_INIT: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[inline(always)]
fn compress_block_scalar(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        let j = i * 4;
        w[i] = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K256[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2")]
unsafe fn compress_block_aarch64_sha2(state: &mut [u32; 8], block: &[u8; 64]) {
    use std::arch::aarch64::{
        vaddq_u32, vld1q_u32, vld1q_u8, vreinterpretq_u32_u8, vrev32q_u8, vsha256h2q_u32,
        vsha256hq_u32, vsha256su0q_u32, vsha256su1q_u32, vst1q_u32,
    };

    // SAFETY: Caller verifies `is_aarch64_feature_detected!("sha2")`.
    // `state` has exactly 8 `u32` elements (offsets 0..4 and 4..8 are strictly in bounds).
    // `block` has exactly 64 `u8` elements (offsets 0..16, 16..32, 32..48, 48..64 are in bounds).
    // `K256` has 64 `u32` elements (k_off in {0,4,..,60} reads 4 elements strictly in bounds).
    // NEON `vld1q_*` / `vst1q_*` permit arbitrary alignment; `state`, `block`, and `K256` do not alias.
    let mut abcd = vld1q_u32(state.as_ptr());
    let mut efgh = vld1q_u32(state.as_ptr().add(4));
    let save_abcd = abcd;
    let save_efgh = efgh;

    let mut m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr())));
    let mut m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(16))));
    let mut m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(32))));
    let mut m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(48))));

    macro_rules! round {
        ($m:expr, $k_off:expr) => {{
            let tmp = vaddq_u32($m, vld1q_u32(K256.as_ptr().add($k_off)));
            let abcd_prev = abcd;
            abcd = vsha256hq_u32(abcd, efgh, tmp);
            efgh = vsha256h2q_u32(efgh, abcd_prev, tmp);
        }};
    }
    macro_rules! sched {
        ($m0:expr, $m1:expr, $m2:expr, $m3:expr) => {{
            let t = vsha256su0q_u32($m0, $m1);
            $m0 = vsha256su1q_u32(t, $m2, $m3);
        }};
    }

    round!(m0, 0);
    sched!(m0, m1, m2, m3);
    round!(m1, 4);
    sched!(m1, m2, m3, m0);
    round!(m2, 8);
    sched!(m2, m3, m0, m1);
    round!(m3, 12);
    sched!(m3, m0, m1, m2);

    round!(m0, 16);
    sched!(m0, m1, m2, m3);
    round!(m1, 20);
    sched!(m1, m2, m3, m0);
    round!(m2, 24);
    sched!(m2, m3, m0, m1);
    round!(m3, 28);
    sched!(m3, m0, m1, m2);

    round!(m0, 32);
    sched!(m0, m1, m2, m3);
    round!(m1, 36);
    sched!(m1, m2, m3, m0);
    round!(m2, 40);
    sched!(m2, m3, m0, m1);
    round!(m3, 44);
    sched!(m3, m0, m1, m2);

    round!(m0, 48);
    round!(m1, 52);
    round!(m2, 56);
    round!(m3, 60);

    abcd = vaddq_u32(abcd, save_abcd);
    efgh = vaddq_u32(efgh, save_efgh);
    vst1q_u32(state.as_mut_ptr(), abcd);
    vst1q_u32(state.as_mut_ptr().add(4), efgh);
}

fn sha256_with_compress<F>(data: &[u8], mut compress: F) -> [u8; 32]
where
    F: FnMut(&mut [u32; 8], &[u8; 64]),
{
    let mut state = SHA256_INIT;
    let mut chunks = data.chunks_exact(64);
    for ch in &mut chunks {
        if let Ok(blk) = <&[u8; 64]>::try_from(ch) {
            compress(&mut state, blk);
        }
    }
    let rem_slice = chunks.remainder();
    let rem = rem_slice.len();
    let mut tail = [0u8; 128];
    tail[..rem].copy_from_slice(rem_slice);
    tail[rem] = 0x80;
    let bit_len = (data.len() as u64).wrapping_mul(8);
    if rem + 9 <= 64 {
        tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let mut blk = [0u8; 64];
        blk.copy_from_slice(&tail[0..64]);
        compress(&mut state, &blk);
    } else {
        tail[120..128].copy_from_slice(&bit_len.to_be_bytes());
        let mut b0 = [0u8; 64];
        let mut b1 = [0u8; 64];
        b0.copy_from_slice(&tail[0..64]);
        b1.copy_from_slice(&tail[64..128]);
        compress(&mut state, &b0);
        compress(&mut state, &b1);
    }
    let mut out = [0u8; 32];
    for (k, &s) in state.iter().enumerate() {
        out[k * 4..k * 4 + 4].copy_from_slice(&s.to_be_bytes());
    }
    out
}

/// Computes SHA-256 digest using `aarch64` hardware `sha2` instructions when available,
/// falling back cleanly to the portable scalar implementation.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            return sha256_with_compress(data, |state, blk| {
                // SAFETY: `is_aarch64_feature_detected!("sha2")` returned true above, and
                // `state` / `blk` are valid, disjoint, fixed-size arrays (`[u32; 8]` / `[u8; 64]`).
                unsafe { compress_block_aarch64_sha2(state, blk) };
            });
        }
    }
    sha256_scalar(data)
}

/// Portable scalar FIPS 180-4 SHA-256 implementation.
pub fn sha256_scalar(data: &[u8]) -> [u8; 32] {
    sha256_with_compress(data, compress_block_scalar)
}

/// Computes lowercase 64-character hexadecimal SHA-256 digest.
pub fn sha256_hex(data: &[u8]) -> String {
    hex_lower(&sha256(data))
}

fn hex_lower(bytes: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &x in bytes {
        s.push(H[(x >> 4) as usize] as char);
        s.push(H[(x & 0x0f) as usize] as char);
    }
    s
}

fn is_lower_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

// ============================================================================
// 3. RFC 1951 DEFLATE Inflate (BTYPE=0/1/2) & BTYPE=0 Stored Encoder
// ============================================================================

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    fn ensure(&mut self, n: u32) -> Result<(), String> {
        while self.bits < n && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
        if self.bits < n {
            Err("unexpected EOF in deflate stream".to_string())
        } else {
            Ok(())
        }
    }

    #[inline]
    fn read(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n)?;
        let v = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(v)
    }

    fn align_byte(&mut self) {
        let drop = self.bits & 7;
        self.buf >>= drop;
        self.bits -= drop;
    }

    fn remaining_bytes(&self) -> usize {
        (self.bits / 8) as usize + self.data.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, dst: &mut [u8]) -> Result<(), String> {
        debug_assert_eq!(self.bits & 7, 0);
        let mut i = 0;
        while i < dst.len() && self.bits >= 8 {
            dst[i] = (self.buf & 0xff) as u8;
            self.buf >>= 8;
            self.bits -= 8;
            i += 1;
        }
        let rem = dst.len() - i;
        let end = self
            .pos
            .checked_add(rem)
            .ok_or_else(|| "deflate offset overflow".to_string())?;
        if end > self.data.len() {
            return Err("unexpected EOF in stored deflate block".to_string());
        }
        dst[i..].copy_from_slice(&self.data[self.pos..end]);
        self.pos = end;
        Ok(())
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l > 15 {
                return Err(format!("Huffman code length {l} > 15"));
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        // RFC 1951 oversubscription check (incomplete 0/1-symbol distance trees remain valid).
        let mut left = 1i32;
        for &cnt in &counts[1..=15] {
            left = (left << 1) - cnt as i32;
            if left < 0 {
                return Err("oversubscribed Huffman tree".to_string());
            }
        }
        let mut offsets = [0usize; 16];
        let mut total = 0usize;
        for len in 1..=15 {
            offsets[len] = total;
            total += counts[len] as usize;
        }
        let mut symbols = vec![0u16; total];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let slot = offsets[l as usize];
                if let Some(dst) = symbols.get_mut(slot) {
                    *dst = sym as u16;
                }
                offsets[l as usize] = slot + 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for &cnt_u16 in &self.counts[1..=15] {
            code |= br.read(1)? as i32;
            let count = cnt_u16 as i32;
            if code - count < first {
                let sym_idx = index
                    .checked_add((code - first) as usize)
                    .ok_or_else(|| "Huffman symbol index overflow".to_string())?;
                return self
                    .symbols
                    .get(sym_idx)
                    .copied()
                    .ok_or_else(|| "invalid Huffman symbol index".to_string());
            }
            index += count as usize;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err("invalid Huffman code".to_string())
    }
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXT: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXT: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Decompresses a raw RFC 1951 DEFLATE stream supporting `BTYPE=0/1/2` with strict `max_out` cap.
pub fn inflate_rfc1951(src: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    let mut br = BitReader::new(src);
    let mut out = Vec::new();
    loop {
        let bfinal = br.read(1)?;
        let btype = br.read(2)?;
        match btype {
            0 => {
                br.align_byte();
                let mut hdr = [0u8; 4];
                br.read_bytes(&mut hdr)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                if (len as u16) != !nlen {
                    return Err("bad stored deflate block LEN/NLEN".to_string());
                }
                let next_len = out
                    .len()
                    .checked_add(len)
                    .ok_or_else(|| "zip-bomb expansion overflow".to_string())?;
                if next_len > max_out {
                    return Err(format!(
                        "zip-bomb expansion cap ({max_out} bytes) exceeded"
                    ));
                }
                if len > br.remaining_bytes() {
                    return Err("unexpected EOF in stored deflate block".to_string());
                }
                let start = out.len();
                out.resize(next_len, 0);
                br.read_bytes(&mut out[start..])?;
            }
            1 | 2 => {
                let (litlen, dist) = if btype == 1 {
                    let mut ll = [8u8; 288];
                    for x in &mut ll[144..256] {
                        *x = 9;
                    }
                    for x in &mut ll[256..280] {
                        *x = 7;
                    }
                    let dl = [5u8; 32];
                    (HuffTable::from_lengths(&ll)?, HuffTable::from_lengths(&dl)?)
                } else {
                    let hlit = br.read(5)? as usize + 257;
                    let hdist = br.read(5)? as usize + 1;
                    let hclen = br.read(4)? as usize + 4;
                    if hlit > 286 || hdist > 30 {
                        return Err("invalid dynamic Huffman symbol counts".to_string());
                    }
                    let mut cl_len = [0u8; 19];
                    for &order_idx in &CL_ORDER[..hclen] {
                        cl_len[order_idx] = br.read(3)? as u8;
                    }
                    let cl_tab = HuffTable::from_lengths(&cl_len)?;
                    let total_lens = hlit + hdist;
                    let mut lens = vec![0u8; total_lens];
                    let mut i = 0usize;
                    while i < total_lens {
                        let sym = cl_tab.decode(&mut br)? as usize;
                        match sym {
                            0..=15 => {
                                lens[i] = sym as u8;
                                i += 1;
                            }
                            16 => {
                                if i == 0 {
                                    return Err("Huffman repeat code at index 0".to_string());
                                }
                                let rep = br.read(2)? as usize + 3;
                                let end = i
                                    .checked_add(rep)
                                    .ok_or_else(|| "Huffman repeat overflow".to_string())?;
                                if end > total_lens {
                                    return Err("Huffman repeat overflow".to_string());
                                }
                                let prev = lens[i - 1];
                                lens[i..end].fill(prev);
                                i = end;
                            }
                            17 => {
                                let rep = br.read(3)? as usize + 3;
                                let end = i
                                    .checked_add(rep)
                                    .ok_or_else(|| "Huffman zero-repeat overflow".to_string())?;
                                if end > total_lens {
                                    return Err("Huffman zero-repeat overflow".to_string());
                                }
                                i = end;
                            }
                            18 => {
                                let rep = br.read(7)? as usize + 11;
                                let end = i
                                    .checked_add(rep)
                                    .ok_or_else(|| "Huffman zero-repeat overflow".to_string())?;
                                if end > total_lens {
                                    return Err("Huffman zero-repeat overflow".to_string());
                                }
                                i = end;
                            }
                            _ => return Err("invalid Huffman code-length symbol".to_string()),
                        }
                    }
                    (
                        HuffTable::from_lengths(&lens[..hlit])?,
                        HuffTable::from_lengths(&lens[hlit..])?,
                    )
                };
                loop {
                    let sym = litlen.decode(&mut br)? as usize;
                    if sym < 256 {
                        if out.len() >= max_out {
                            return Err(format!(
                                "zip-bomb expansion cap ({max_out} bytes) exceeded"
                            ));
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let li = sym - 257;
                        if li >= LEN_BASE.len() {
                            return Err(format!("invalid deflate length symbol {sym}"));
                        }
                        let length =
                            LEN_BASE[li] as usize + br.read(LEN_EXT[li] as u32)? as usize;
                        let di = dist.decode(&mut br)? as usize;
                        if di >= DIST_BASE.len() {
                            return Err(format!("invalid deflate distance symbol {di}"));
                        }
                        let distance =
                            DIST_BASE[di] as usize + br.read(DIST_EXT[di] as u32)? as usize;
                        if distance == 0 || distance > out.len() {
                            return Err("deflate back-reference before start of output".to_string());
                        }
                        let next_len = out
                            .len()
                            .checked_add(length)
                            .ok_or_else(|| "zip-bomb expansion overflow".to_string())?;
                        if next_len > max_out {
                            return Err(format!(
                                "zip-bomb expansion cap ({max_out} bytes) exceeded"
                            ));
                        }
                        for _ in 0..length {
                            let b = out[out.len() - distance];
                            out.push(b);
                        }
                    }
                }
            }
            _ => return Err("reserved deflate block type 3".to_string()),
        }
        if bfinal == 1 {
            break;
        }
    }
    Ok(out)
}

/// Encodes `src` as a valid RFC 1951 `BTYPE=0` (stored-block) DEFLATE stream for `ZIP_DEFLATED`.
pub fn deflate_stored(src: &[u8]) -> Vec<u8> {
    const MAX_BLOCK: usize = u16::MAX as usize;
    let num_blocks = if src.is_empty() {
        1
    } else {
        src.len().div_ceil(MAX_BLOCK)
    };
    let mut out = Vec::with_capacity(src.len() + num_blocks * 5);
    if src.is_empty() {
        out.push(0x01); // BFINAL=1, BTYPE=00
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(!0u16).to_le_bytes());
        return out;
    }
    let mut offset = 0usize;
    while offset < src.len() {
        let end = (offset + MAX_BLOCK).min(src.len());
        let chunk = &src[offset..end];
        let is_final = end == src.len();
        let len = chunk.len() as u16;
        out.push(if is_final { 0x01 } else { 0x00 });
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(chunk);
        offset = end;
    }
    out
}

// ============================================================================
// 4. Path Safety & Binary Extension Policy
// ============================================================================

/// Validates an archive member path according to OpenSing §1.2 rules:
/// non-empty, no NUL bytes, no leading `/`, no `\`, no empty/`.`/`..` segments.
pub fn is_safe_relpath(name: &str) -> bool {
    if name.is_empty() || name.starts_with('/') || name.contains('\\') || name.contains('\0') {
        return false;
    }
    for seg in name.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return false;
        }
    }
    true
}

/// Returns true if `name` ends with a binary extension requiring `ZIP_STORED` (case-insensitive).
pub fn is_binary_member(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    BINARY_EXTS.iter().any(|ext| lower.ends_with(ext))
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, String> {
    let end = off
        .checked_add(2)
        .ok_or_else(|| "ZIP offset overflow".to_string())?;
    let s = buf
        .get(off..end)
        .ok_or_else(|| "truncated ZIP header".to_string())?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    let end = off
        .checked_add(4)
        .ok_or_else(|| "ZIP offset overflow".to_string())?;
    let s = buf
        .get(off..end)
        .ok_or_else(|| "truncated ZIP header".to_string())?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

// ============================================================================
// 5. Hardened Zero-Copy ZIP Parser & Writer
// ============================================================================

#[derive(Debug, Clone)]
pub struct ZipEntry<'a> {
    pub name: &'a str,
    pub method: u16,
    pub crc32: u32,
    pub uncomp_size: u64,
    pub data: &'a [u8],
}

/// Parses a ZIP archive directly over `buf` (zero-copy payload slices).
/// Enforces EOCD/CD bounds, safe relative paths, uniqueness, non-encryption, no symlinks,
/// and local-header consistency against central-directory metadata.
pub fn parse_zip(buf: &[u8]) -> Result<Vec<ZipEntry<'_>>, String> {
    if buf.len() < 22 {
        return Err("truncated ZIP archive (< 22 bytes)".to_string());
    }
    let min_off = buf.len().saturating_sub(65_557);
    let mut eocd = None;
    let mut i = buf.len() - 22;
    loop {
        if buf.get(i..i + 4) == Some(b"PK\x05\x06") {
            let comment_len = read_u16_le(buf, i + 20)? as usize;
            if i + 22 + comment_len == buf.len() {
                eocd = Some(i);
                break;
            }
        }
        if i == min_off {
            break;
        }
        i -= 1;
    }
    let eocd = eocd.ok_or_else(|| "missing or corrupt ZIP EOCD record".to_string())?;

    let disk_no = read_u16_le(buf, eocd + 4)?;
    let cd_disk = read_u16_le(buf, eocd + 6)?;
    let entries_disk = read_u16_le(buf, eocd + 8)?;
    let total = read_u16_le(buf, eocd + 10)?;
    if disk_no != 0 || cd_disk != 0 || entries_disk != total {
        return Err("multi-disk ZIP archives are not supported".to_string());
    }

    let cd_size = read_u32_le(buf, eocd + 12)? as usize;
    let cd_off = read_u32_le(buf, eocd + 16)? as usize;
    let cd_end = cd_off
        .checked_add(cd_size)
        .ok_or_else(|| "ZIP central directory size overflow".to_string())?;
    if cd_end > eocd {
        return Err("corrupt ZIP central directory bounds".to_string());
    }

    let mut cur = cd_off;
    let mut out = Vec::with_capacity(total as usize);
    let mut seen: HashSet<&str> = HashSet::with_capacity(total as usize);

    for _ in 0..total {
        let entry_hdr_end = cur
            .checked_add(46)
            .ok_or_else(|| "ZIP central directory entry overflow".to_string())?;
        if entry_hdr_end > cd_end || buf.get(cur..cur + 4) != Some(b"PK\x01\x02") {
            return Err("invalid ZIP central directory entry".to_string());
        }
        let cd_flags = read_u16_le(buf, cur + 8)?;
        if (cd_flags & ZIP_FLAG_ENCRYPTED) != 0 {
            return Err("encrypted ZIP entries are not supported".to_string());
        }
        let method = read_u16_le(buf, cur + 10)?;
        let crc = read_u32_le(buf, cur + 16)?;
        let csize = read_u32_le(buf, cur + 20)? as usize;
        let usize_u32 = read_u32_le(buf, cur + 24)?;
        let nlen = read_u16_le(buf, cur + 28)? as usize;
        let elen = read_u16_le(buf, cur + 30)? as usize;
        let clen = read_u16_le(buf, cur + 32)? as usize;
        let ext_attr = read_u32_le(buf, cur + 38)?;
        let lhoff = read_u32_le(buf, cur + 42)? as usize;

        if ((ext_attr >> 16) & 0o170000) == 0o120000 {
            return Err("symlink entry rejected in ZIP archive".to_string());
        }

        let name_end = entry_hdr_end
            .checked_add(nlen)
            .ok_or_else(|| "ZIP name length overflow".to_string())?;
        let next_cur = name_end
            .checked_add(elen)
            .and_then(|v| v.checked_add(clen))
            .ok_or_else(|| "ZIP CD entry length overflow".to_string())?;
        if next_cur > cd_end {
            return Err("truncated ZIP central directory record".to_string());
        }

        let name = std::str::from_utf8(&buf[entry_hdr_end..name_end])
            .map_err(|_| "non-UTF-8 ZIP member name".to_string())?;
        if !is_safe_relpath(name) {
            return Err(format!("unsafe ZIP member path rejected: {name:?}"));
        }
        if !seen.insert(name) {
            return Err(format!("duplicate ZIP member path rejected: {name:?}"));
        }
        cur = next_cur;

        // Validate local file header matches central directory.
        let lh_end = lhoff
            .checked_add(30)
            .ok_or_else(|| "ZIP local header offset overflow".to_string())?;
        if lh_end > cd_off || buf.get(lhoff..lhoff + 4) != Some(b"PK\x03\x04") {
            return Err(format!("invalid local file header for {name:?}"));
        }
        let lh_flags = read_u16_le(buf, lhoff + 6)?;
        let lh_method = read_u16_le(buf, lhoff + 8)?;
        let lh_crc = read_u32_le(buf, lhoff + 14)?;
        let lh_csize = read_u32_le(buf, lhoff + 18)? as usize;
        let lh_usize = read_u32_le(buf, lhoff + 22)?;
        let lh_nlen = read_u16_le(buf, lhoff + 26)? as usize;
        let lh_elen = read_u16_le(buf, lhoff + 28)? as usize;

        if lh_method != method {
            return Err(format!(
                "local/central compression method mismatch for {name:?}"
            ));
        }
        let lh_name_end = lh_end
            .checked_add(lh_nlen)
            .ok_or_else(|| "ZIP local header name overflow".to_string())?;
        if lh_name_end > cd_off {
            return Err(format!("truncated local header name for {name:?}"));
        }
        let lh_name = std::str::from_utf8(&buf[lh_end..lh_name_end])
            .map_err(|_| "non-UTF-8 local ZIP member name".to_string())?;
        if lh_name != name {
            return Err(format!(
                "local/central member name mismatch: {lh_name:?} != {name:?}"
            ));
        }
        if (lh_flags & ZIP_FLAG_DATA_DESC) == 0 && (cd_flags & ZIP_FLAG_DATA_DESC) == 0 {
            if lh_crc != crc || lh_csize != csize || lh_usize != usize_u32 {
                return Err(format!(
                    "local/central header metadata mismatch for {name:?}"
                ));
            }
        }

        let data_off = lh_name_end
            .checked_add(lh_elen)
            .ok_or_else(|| "ZIP data offset overflow".to_string())?;
        let data_end = data_off
            .checked_add(csize)
            .ok_or_else(|| "ZIP payload length overflow".to_string())?;
        if data_end > cd_off {
            return Err(format!("truncated ZIP member payload for {name:?}"));
        }
        out.push(ZipEntry {
            name,
            method,
            crc32: crc,
            uncomp_size: usize_u32 as u64,
            data: &buf[data_off..data_end],
        });
    }

    if cur != cd_end {
        return Err("unexpected trailing bytes in ZIP central directory".to_string());
    }
    Ok(out)
}

fn decode_entry_payload<'a>(
    entry: &ZipEntry<'a>,
    max_member_bytes: usize,
) -> Result<Cow<'a, [u8]>, String> {
    if entry.uncomp_size > max_member_bytes as u64 {
        return Err(format!(
            "member {:?} exceeds max uncompressed size cap ({max_member_bytes} bytes)",
            entry.name
        ));
    }
    let payload: Cow<'a, [u8]> = match entry.method {
        ZIP_METHOD_STORED => {
            if entry.data.len() as u64 != entry.uncomp_size {
                return Err(format!(
                    "stored member {:?} length mismatch (got {}, header {})",
                    entry.name,
                    entry.data.len(),
                    entry.uncomp_size
                ));
            }
            Cow::Borrowed(entry.data)
        }
        ZIP_METHOD_DEFLATED => {
            let dec = inflate_rfc1951(entry.data, max_member_bytes)
                .map_err(|e| format!("inflate failed for {:?}: {e}", entry.name))?;
            if dec.len() as u64 != entry.uncomp_size {
                return Err(format!(
                    "deflated member {:?} size mismatch (got {}, header {})",
                    entry.name,
                    dec.len(),
                    entry.uncomp_size
                ));
            }
            Cow::Owned(dec)
        }
        other => {
            return Err(format!(
                "unsupported ZIP compression method {other} for {:?}",
                entry.name
            ));
        }
    };
    let actual_crc = crc32(&payload);
    if actual_crc != entry.crc32 {
        return Err(format!(
            "CRC-32 mismatch for {:?}: got 0x{actual_crc:08x}, expected 0x{:08x}",
            entry.name, entry.crc32
        ));
    }
    Ok(payload)
}

struct CdWriteRecord {
    name: String,
    method: u16,
    crc: u32,
    csize: u32,
    usize_u32: u32,
    local_offset: u32,
}

fn write_zip_archive(out_path: &Path, members: &[(String, Vec<u8>)]) -> Result<(), String> {
    if members.len() > u16::MAX as usize {
        return Err("too many archive members for standard ZIP (> 65535)".to_string());
    }
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create parent dir {:?}: {e}", parent))?;
        }
    }
    let mut zip_bytes = Vec::new();
    let mut cd_records = Vec::with_capacity(members.len());

    for (name, raw) in members {
        if !is_safe_relpath(name) {
            return Err(format!("unsafe member path while packing: {name:?}"));
        }
        let usize_u32 = u32::try_from(raw.len())
            .map_err(|_| format!("member {name:?} exceeds 4 GiB standard ZIP limit"))?;
        let crc = crc32(raw);
        let (method, encoded): (u16, Cow<'_, [u8]>) = if is_binary_member(name) {
            (ZIP_METHOD_STORED, Cow::Borrowed(raw.as_slice()))
        } else {
            (ZIP_METHOD_DEFLATED, Cow::Owned(deflate_stored(raw)))
        };
        let csize = u32::try_from(encoded.len())
            .map_err(|_| format!("encoded member {name:?} exceeds 4 GiB standard ZIP limit"))?;
        let local_offset = u32::try_from(zip_bytes.len())
            .map_err(|_| "archive exceeds 4 GiB standard ZIP limit".to_string())?;
        let name_bytes = name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| format!("member name {name:?} exceeds 65535 bytes"))?;

        // Local file header (30 bytes + name)
        zip_bytes.extend_from_slice(b"PK\x03\x04");
        zip_bytes.extend_from_slice(&20u16.to_le_bytes()); // version needed
        zip_bytes.extend_from_slice(&ZIP_FLAG_UTF8.to_le_bytes());
        zip_bytes.extend_from_slice(&method.to_le_bytes());
        zip_bytes.extend_from_slice(&DOS_TIME_ZERO.to_le_bytes());
        zip_bytes.extend_from_slice(&DOS_DATE_EPOCH.to_le_bytes());
        zip_bytes.extend_from_slice(&crc.to_le_bytes());
        zip_bytes.extend_from_slice(&csize.to_le_bytes());
        zip_bytes.extend_from_slice(&usize_u32.to_le_bytes());
        zip_bytes.extend_from_slice(&name_len.to_le_bytes());
        zip_bytes.extend_from_slice(&0u16.to_le_bytes()); // extra len
        zip_bytes.extend_from_slice(name_bytes);
        zip_bytes.extend_from_slice(&encoded);

        cd_records.push(CdWriteRecord {
            name: name.clone(),
            method,
            crc,
            csize,
            usize_u32,
            local_offset,
        });
    }

    let cd_offset = u32::try_from(zip_bytes.len())
        .map_err(|_| "archive central directory offset exceeds 4 GiB".to_string())?;
    for rec in &cd_records {
        let name_bytes = rec.name.as_bytes();
        let name_len = name_bytes.len() as u16;
        // Central directory header (46 bytes + name)
        zip_bytes.extend_from_slice(b"PK\x01\x02");
        zip_bytes.extend_from_slice(&20u16.to_le_bytes()); // version made by
        zip_bytes.extend_from_slice(&20u16.to_le_bytes()); // version needed
        zip_bytes.extend_from_slice(&ZIP_FLAG_UTF8.to_le_bytes());
        zip_bytes.extend_from_slice(&rec.method.to_le_bytes());
        zip_bytes.extend_from_slice(&DOS_TIME_ZERO.to_le_bytes());
        zip_bytes.extend_from_slice(&DOS_DATE_EPOCH.to_le_bytes());
        zip_bytes.extend_from_slice(&rec.crc.to_le_bytes());
        zip_bytes.extend_from_slice(&rec.csize.to_le_bytes());
        zip_bytes.extend_from_slice(&rec.usize_u32.to_le_bytes());
        zip_bytes.extend_from_slice(&name_len.to_le_bytes());
        zip_bytes.extend_from_slice(&0u16.to_le_bytes()); // extra len
        zip_bytes.extend_from_slice(&0u16.to_le_bytes()); // comment len
        zip_bytes.extend_from_slice(&0u16.to_le_bytes()); // disk number start
        zip_bytes.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        zip_bytes.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        zip_bytes.extend_from_slice(&rec.local_offset.to_le_bytes());
        zip_bytes.extend_from_slice(name_bytes);
    }

    let cd_size = u32::try_from(zip_bytes.len() - cd_offset as usize)
        .map_err(|_| "archive central directory exceeds 4 GiB".to_string())?;
    let count = cd_records.len() as u16;
    // EOCD (22 bytes)
    zip_bytes.extend_from_slice(b"PK\x05\x06");
    zip_bytes.extend_from_slice(&0u16.to_le_bytes()); // disk number
    zip_bytes.extend_from_slice(&0u16.to_le_bytes()); // CD start disk
    zip_bytes.extend_from_slice(&count.to_le_bytes());
    zip_bytes.extend_from_slice(&count.to_le_bytes());
    zip_bytes.extend_from_slice(&cd_size.to_le_bytes());
    zip_bytes.extend_from_slice(&cd_offset.to_le_bytes());
    zip_bytes.extend_from_slice(&0u16.to_le_bytes()); // comment len

    let mut file = fs::File::create(out_path)
        .map_err(|e| format!("failed to create archive {:?}: {e}", out_path))?;
    file.write_all(&zip_bytes)
        .map_err(|e| format!("failed to write archive {:?}: {e}", out_path))?;
    Ok(())
}

// ============================================================================
// 6. OpenSing v1 Archive Handle (zero-copy reads for ZIP_STORED models)
// ============================================================================

#[derive(Debug, Clone)]
struct OwnedZipEntry {
    name: String,
    method: u16,
    crc32: u32,
    uncomp_size: u64,
    data_start: usize,
    data_end: usize,
}

/// Opened `.osing` archive supporting direct zero-copy reads for `ZIP_STORED` models
/// and bounded inflate for `ZIP_DEFLATED` JSON/G2P members.
pub struct OsingArchive {
    bytes: Vec<u8>,
    entries: Vec<OwnedZipEntry>,
    max_member_bytes: usize,
}

impl OsingArchive {
    pub fn open(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path)
            .map_err(|e| format!("failed to read archive {:?}: {e}", path))?;
        Self::from_bytes(bytes)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        Self::from_bytes_with_limit(bytes, DEFAULT_MAX_MEMBER_BYTES)
    }

    pub fn from_bytes_with_limit(bytes: Vec<u8>, max_member_bytes: usize) -> Result<Self, String> {
        let base = bytes.as_ptr() as usize;
        let parsed = parse_zip(&bytes)?;
        let mut entries = Vec::with_capacity(parsed.len());
        for e in parsed {
            let start = (e.data.as_ptr() as usize)
                .checked_sub(base)
                .ok_or_else(|| "internal slice offset error".to_string())?;
            let end = start
                .checked_add(e.data.len())
                .ok_or_else(|| "internal slice offset overflow".to_string())?;
            if end > bytes.len() {
                return Err("internal slice bounds error".to_string());
            }
            entries.push(OwnedZipEntry {
                name: e.name.to_string(),
                method: e.method,
                crc32: e.crc32,
                uncomp_size: e.uncomp_size,
                data_start: start,
                data_end: end,
            });
        }
        Ok(Self {
            bytes,
            entries,
            max_member_bytes,
        })
    }

    pub fn member_names(&self) -> Vec<&str> {
        self.entries.iter().map(|e| e.name.as_str()).collect()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.iter().any(|e| e.name == name)
    }

    /// Reads and CRC-verifies a member. Returns `Cow::Borrowed` (zero-copy) for `ZIP_STORED`.
    pub fn read_member_bytes(&self, name: &str) -> Result<Cow<'_, [u8]>, String> {
        let e = self
            .entries
            .iter()
            .find(|e| e.name == name)
            .ok_or_else(|| format!("missing archive member: {name:?}"))?;
        let view = ZipEntry {
            name: e.name.as_str(),
            method: e.method,
            crc32: e.crc32,
            uncomp_size: e.uncomp_size,
            data: &self.bytes[e.data_start..e.data_end],
        };
        decode_entry_payload(&view, self.max_member_bytes)
    }

    pub fn read_member_json(&self, name: &str) -> Result<Value, String> {
        let data = self.read_member_bytes(name)?;
        json::parse_bytes(&data).map_err(|e| format!("invalid JSON in {name:?}: {e}"))
    }
}

// ============================================================================
// 7. opensing/v1 Reports, Pack, Validate, Unpack
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OsingStats {
    pub files: usize,
    pub models: usize,
    pub art_assets: usize,
    pub languages: usize,
    pub modes: usize,
}

impl OsingStats {
    pub fn to_json(&self) -> Value {
        Value::Object(vec![
            ("files".to_string(), Value::Number(self.files as f64)),
            ("models".to_string(), Value::Number(self.models as f64)),
            ("artAssets".to_string(), Value::Number(self.art_assets as f64)),
            ("languages".to_string(), Value::Number(self.languages as f64)),
            ("modes".to_string(), Value::Number(self.modes as f64)),
        ])
    }

    fn matches_json(&self, v: &Value) -> bool {
        let Some(entries) = v.as_object() else {
            return false;
        };
        if entries.len() != 5 {
            return false;
        }
        v.get("files").and_then(Value::as_usize) == Some(self.files)
            && v.get("models").and_then(Value::as_usize) == Some(self.models)
            && v.get("artAssets").and_then(Value::as_usize) == Some(self.art_assets)
            && v.get("languages").and_then(Value::as_usize) == Some(self.languages)
            && v.get("modes").and_then(Value::as_usize) == Some(self.modes)
    }
}

#[derive(Debug, Clone)]
pub struct PackReport {
    pub ok: bool,
    pub path: String,
    pub files: usize,
    pub stats: OsingStats,
}

impl PackReport {
    pub fn to_json(&self) -> Value {
        Value::Object(vec![
            ("ok".to_string(), Value::Bool(self.ok)),
            ("path".to_string(), Value::String(self.path.clone())),
            ("files".to_string(), Value::Number(self.files as f64)),
            ("stats".to_string(), self.stats.to_json()),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct ValidateReport {
    pub ok: bool,
    pub id: String,
    pub name: String,
    pub backend: String,
    pub languages: Vec<String>,
    pub modes: Vec<String>,
    pub range: Option<[String; 2]>,
    pub sweet_spot: Option<[String; 2]>,
    pub stats: Option<OsingStats>,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

impl ValidateReport {
    fn empty() -> Self {
        Self {
            ok: false,
            id: String::new(),
            name: String::new(),
            backend: String::new(),
            languages: Vec::new(),
            modes: Vec::new(),
            range: None,
            sweet_spot: None,
            stats: None,
            errors: Vec::new(),
            warnings: Vec::new(),
        }
    }

    pub fn to_json(&self) -> Value {
        let range_val = match &self.range {
            Some([lo, hi]) => {
                Value::Array(vec![Value::String(lo.clone()), Value::String(hi.clone())])
            }
            None => Value::Null,
        };
        let sweet_val = match &self.sweet_spot {
            Some([lo, hi]) => {
                Value::Array(vec![Value::String(lo.clone()), Value::String(hi.clone())])
            }
            None => Value::Null,
        };
        let stats_val = match &self.stats {
            Some(s) => s.to_json(),
            None => Value::Null,
        };
        Value::Object(vec![
            ("ok".to_string(), Value::Bool(self.ok)),
            ("id".to_string(), Value::String(self.id.clone())),
            ("name".to_string(), Value::String(self.name.clone())),
            ("backend".to_string(), Value::String(self.backend.clone())),
            (
                "languages".to_string(),
                Value::Array(
                    self.languages
                        .iter()
                        .map(|s| Value::String(s.clone()))
                        .collect(),
                ),
            ),
            (
                "modes".to_string(),
                Value::Array(self.modes.iter().map(|s| Value::String(s.clone())).collect()),
            ),
            ("range".to_string(), range_val),
            ("sweetSpot".to_string(), sweet_val),
            ("stats".to_string(), stats_val),
            (
                "errors".to_string(),
                Value::Array(
                    self.errors
                        .iter()
                        .map(|s| Value::String(s.clone()))
                        .collect(),
                ),
            ),
            (
                "warnings".to_string(),
                Value::Array(
                    self.warnings
                        .iter()
                        .map(|s| Value::String(s.clone()))
                        .collect(),
                ),
            ),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct UnpackReport {
    pub ok: bool,
    pub path: String,
    pub files: usize,
}

impl UnpackReport {
    pub fn to_json(&self) -> Value {
        Value::Object(vec![
            ("ok".to_string(), Value::Bool(self.ok)),
            ("path".to_string(), Value::String(self.path.clone())),
            ("files".to_string(), Value::Number(self.files as f64)),
        ])
    }
}

fn collect_dir_files(
    root: &Path,
    cur: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), String> {
    let entries = fs::read_dir(cur).map_err(|e| format!("failed to read dir {:?}: {e}", cur))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("failed to read dir entry in {:?}: {e}", cur))?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)
            .map_err(|e| format!("failed to stat {:?}: {e}", path))?;
        if meta.file_type().is_symlink() {
            return Err(format!("symlinks are not allowed inside voicebank dir: {:?}", path));
        }
        if meta.is_dir() {
            collect_dir_files(root, &path, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| format!("failed to strip prefix {:?}: {e}", path))?;
            let mut parts = Vec::new();
            for comp in rel.components() {
                let s = comp
                    .as_os_str()
                    .to_str()
                    .ok_or_else(|| format!("non-UTF-8 path in voicebank dir: {:?}", path))?;
                parts.push(s);
            }
            let posix = parts.join("/");
            if !is_safe_relpath(&posix) {
                return Err(format!("unsafe relative path in voicebank dir: {posix:?}"));
            }
            out.push((posix, path));
        }
    }
    Ok(())
}

fn compute_stats(non_sum_names: &[&str], manifest: &Value) -> OsingStats {
    let files = non_sum_names.len();
    let models = non_sum_names
        .iter()
        .filter(|n| n.starts_with("model/"))
        .count();
    let art_assets = non_sum_names
        .iter()
        .filter(|n| n.starts_with("art/"))
        .count();
    let languages = manifest
        .get("languages")
        .and_then(Value::as_array)
        .map_or(0, |a| a.len());
    let modes = manifest
        .get("modes")
        .and_then(Value::as_array)
        .map_or(0, |a| a.len());
    OsingStats {
        files,
        models,
        art_assets,
        languages,
        modes,
    }
}

fn extract_string_array(v: &Value, key: &str) -> Vec<String> {
    v.get(key)
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn extract_pair(v: &Value, key: &str) -> Option<[String; 2]> {
    let arr = v.get(key)?.as_array()?;
    if arr.len() != 2 {
        return None;
    }
    Some([arr[0].as_str()?.to_string(), arr[1].as_str()?.to_string()])
}

/// Packs a voicebank source directory into an `opensing/v1` `.osing` archive.
pub fn pack_osing(dir: &Path, out_path: &Path) -> Result<PackReport, String> {
    if !dir.is_dir() {
        return Err(format!("voicebank source path is not a directory: {:?}", dir));
    }
    let mut raw_files = Vec::new();
    collect_dir_files(dir, dir, &mut raw_files)?;

    // Exclude any stale SHA256SUMS.json; pack always regenerates it fresh.
    raw_files.retain(|(name, _)| name != SHA256SUMS_NAME);
    raw_files.sort_by(|a, b| a.0.cmp(&b.0));

    let manifest_path = raw_files
        .iter()
        .find(|(n, _)| n == MANIFEST_NAME)
        .map(|(_, p)| p.clone())
        .ok_or_else(|| format!("missing required {MANIFEST_NAME} in {:?}", dir))?;
    let voice_path = raw_files
        .iter()
        .find(|(n, _)| n == VOICE_CONFIG_NAME)
        .map(|(_, p)| p.clone())
        .ok_or_else(|| format!("missing required {VOICE_CONFIG_NAME} in {:?}", dir))?;

    let mut manifest = json::parse_bytes(
        &fs::read(&manifest_path)
            .map_err(|e| format!("failed to read {MANIFEST_NAME}: {e}"))?,
    )
    .map_err(|e| format!("invalid {MANIFEST_NAME}: {e}"))?;
    manifest.check_no_duplicate_keys()?;
    if manifest.as_object().is_none() {
        return Err(format!("{MANIFEST_NAME} must be a JSON object"));
    }

    let voice_cfg = json::parse_bytes(
        &fs::read(&voice_path).map_err(|e| format!("failed to read {VOICE_CONFIG_NAME}: {e}"))?,
    )
    .map_err(|e| format!("invalid {VOICE_CONFIG_NAME}: {e}"))?;
    voice_cfg.check_no_duplicate_keys()?;
    if voice_cfg.as_object().is_none() {
        return Err(format!("{VOICE_CONFIG_NAME} must be a JSON object"));
    }

    // Force opensing/v1 format and default backend from voice.json (fallback "formant-dsp").
    manifest.set("format", Value::String(OPENSING_FORMAT.to_string()));
    if manifest.get("backend").is_none() || manifest.get("backend").is_some_and(Value::is_null) {
        let backend = voice_cfg
            .get("backend")
            .and_then(Value::as_str)
            .unwrap_or("formant-dsp")
            .to_string();
        manifest.set("backend", Value::String(backend));
    }

    let non_sum_names: Vec<&str> = raw_files.iter().map(|(n, _)| n.as_str()).collect();
    let stats = compute_stats(&non_sum_names, &manifest);
    manifest.set("stats", stats.to_json());

    let mut manifest_serialized = json::to_string_pretty_sorted(&manifest);
    manifest_serialized.push('\n');
    let manifest_bytes = manifest_serialized.into_bytes();

    let mut members: Vec<(String, Vec<u8>)> = Vec::with_capacity(raw_files.len() + 1);
    let mut sum_entries: Vec<(String, Value)> = Vec::with_capacity(raw_files.len());
    for (name, path) in &raw_files {
        let bytes = if name == MANIFEST_NAME {
            manifest_bytes.clone()
        } else {
            fs::read(path).map_err(|e| format!("failed to read {:?}: {e}", path))?
        };
        let digest = sha256_hex(&bytes);
        sum_entries.push((name.clone(), Value::String(digest)));
        members.push((name.clone(), bytes));
    }

    let mut sums_serialized = json::to_string_pretty_sorted(&Value::Object(sum_entries));
    sums_serialized.push('\n');
    members.push((SHA256SUMS_NAME.to_string(), sums_serialized.into_bytes()));

    write_zip_archive(out_path, &members)?;
    Ok(PackReport {
        ok: true,
        path: out_path.display().to_string(),
        files: stats.files,
        stats,
    })
}

/// Validates an `opensing/v1` `.osing` archive from disk.
/// I/O failures return `Err`; format, checksum, manifest, and safety failures return `Ok(report)`
/// with `report.ok == false` and populated `report.errors`.
pub fn validate_osing(path: &Path) -> Result<ValidateReport, String> {
    let bytes =
        fs::read(path).map_err(|e| format!("failed to read archive {:?}: {e}", path))?;
    Ok(validate_osing_bytes(&bytes))
}

/// Validates an in-memory `.osing` archive using default bomb caps.
pub fn validate_osing_bytes(bytes: &[u8]) -> ValidateReport {
    validate_osing_bytes_with_limits(bytes, DEFAULT_MAX_MEMBER_BYTES, DEFAULT_MAX_TOTAL_BYTES)
}

/// Validates an in-memory `.osing` archive with caller-configured decompression caps.
pub fn validate_osing_bytes_with_limits(
    bytes: &[u8],
    max_member_bytes: usize,
    max_total_bytes: usize,
) -> ValidateReport {
    let mut report = ValidateReport::empty();
    let entries = match parse_zip(bytes) {
        Ok(e) => e,
        Err(e) => {
            report.errors.push(e);
            return report;
        }
    };

    let names_set: HashSet<&str> = entries.iter().map(|e| e.name).collect();
    for req in [MANIFEST_NAME, VOICE_CONFIG_NAME, SHA256SUMS_NAME] {
        if !names_set.contains(req) {
            report.errors.push(format!("Missing required member: {req}"));
        }
    }

    let mut total_uncomp = 0usize;
    let mut actual_sums: Vec<(&str, String)> = Vec::new();
    let mut manifest_bytes: Option<Vec<u8>> = None;
    let mut voice_bytes: Option<Vec<u8>> = None;
    let mut sums_bytes: Option<Vec<u8>> = None;
    let mut non_sum_names: Vec<&str> = Vec::new();

    for entry in &entries {
        if is_binary_member(entry.name) && entry.method != ZIP_METHOD_STORED {
            report
                .warnings
                .push(format!("Binary member {} should use ZIP_STORED", entry.name));
        }
        let payload = match decode_entry_payload(entry, max_member_bytes) {
            Ok(p) => p,
            Err(e) => {
                report.errors.push(e);
                continue;
            }
        };
        match total_uncomp.checked_add(payload.len()) {
            Some(next) if next <= max_total_bytes => total_uncomp = next,
            _ => {
                report.errors.push(format!(
                    "total uncompressed archive size exceeds cap ({max_total_bytes} bytes)"
                ));
                return report;
            }
        }
        if entry.name == SHA256SUMS_NAME {
            sums_bytes = Some(payload.into_owned());
        } else {
            non_sum_names.push(entry.name);
            actual_sums.push((entry.name, sha256_hex(&payload)));
            if entry.name == MANIFEST_NAME {
                manifest_bytes = Some(payload.into_owned());
            } else if entry.name == VOICE_CONFIG_NAME {
                voice_bytes = Some(payload.into_owned());
            }
        }
    }

    // Strict SHA256SUMS.json verification (exact key set + lowercase hex only).
    if let Some(sb) = sums_bytes {
        match json::parse_bytes(&sb)
            .and_then(|v| {
                v.check_no_duplicate_keys()?;
                Ok(v)
            })
        {
            Ok(sums_val) => match sums_val.as_object() {
                Some(sum_entries) => {
                    let expected_keys: HashSet<&str> = non_sum_names.iter().copied().collect();
                    let listed_keys: HashSet<&str> =
                        sum_entries.iter().map(|(k, _)| k.as_str()).collect();
                    for missing in expected_keys.difference(&listed_keys) {
                        report
                            .errors
                            .push(format!("SHA256SUMS.json missing entry: {missing}"));
                    }
                    for extra in listed_keys.difference(&expected_keys) {
                        report
                            .errors
                            .push(format!("SHA256SUMS.json has extra entry: {extra}"));
                    }
                    for (name, actual_hex) in &actual_sums {
                        if let Some(v) = sums_val.get(name) {
                            match v.as_str() {
                                Some(expected_hex) => {
                                    if !is_lower_sha256_hex(expected_hex) {
                                        report.errors.push(format!(
                                            "Invalid or non-lowercase SHA-256 hex for {name}"
                                        ));
                                    } else if actual_hex != expected_hex {
                                        report.errors.push(format!(
                                            "SHA-256 mismatch for {name}: got {actual_hex}, expected {expected_hex}"
                                        ));
                                    }
                                }
                                None => report
                                    .errors
                                    .push(format!("SHA256SUMS.json value for {name} is not a string")),
                            }
                        }
                    }
                }
                None => report
                    .errors
                    .push("SHA256SUMS.json must be a JSON object".to_string()),
            },
            Err(e) => report
                .errors
                .push(format!("Invalid SHA256SUMS.json: {e}")),
        }
    }

    // Parse opensing.json manifest & validate stats parity.
    let mut manifest_backend: Option<String> = None;
    if let Some(mb) = manifest_bytes {
        match json::parse_bytes(&mb).and_then(|v| {
            v.check_no_duplicate_keys()?;
            Ok(v)
        }) {
            Ok(manifest) => {
                if manifest.as_object().is_none() {
                    report
                        .errors
                        .push("opensing.json must be a JSON object".to_string());
                } else {
                    if manifest.get("format").and_then(Value::as_str) != Some(OPENSING_FORMAT) {
                        report
                            .errors
                            .push(format!("opensing.json format must be {OPENSING_FORMAT:?}"));
                    }
                    report.id = manifest
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    report.name = manifest
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    report.languages = extract_string_array(&manifest, "languages");
                    report.modes = extract_string_array(&manifest, "modes");
                    report.range = extract_pair(&manifest, "range");
                    report.sweet_spot = extract_pair(&manifest, "sweetSpot");
                    manifest_backend = manifest
                        .get("backend")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned);

                    let expected_stats = compute_stats(&non_sum_names, &manifest);
                    match manifest.get("stats") {
                        Some(sv) if expected_stats.matches_json(sv) => {}
                        _ => report.errors.push(
                            "opensing.json stats mismatch with archive contents".to_string(),
                        ),
                    }
                    report.stats = Some(expected_stats);
                }
            }
            Err(e) => report.errors.push(format!("Invalid opensing.json: {e}")),
        }
    }

    // Parse voice.json & enforce backend layout.
    if let Some(vb) = voice_bytes {
        match json::parse_bytes(&vb).and_then(|v| {
            v.check_no_duplicate_keys()?;
            Ok(v)
        }) {
            Ok(voice_cfg) => {
                if voice_cfg.as_object().is_none() {
                    report
                        .errors
                        .push("voice.json must be a JSON object".to_string());
                } else {
                    let voice_backend = voice_cfg
                        .get("backend")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned);
                    let backend = match (&manifest_backend, &voice_backend) {
                        (Some(mb), Some(vb_s)) if mb != vb_s => {
                            report.errors.push(format!(
                                "Backend mismatch: opensing.json={mb:?}, voice.json={vb_s:?}"
                            ));
                            mb.clone()
                        }
                        (Some(mb), _) => mb.clone(),
                        (None, Some(vb_s)) => vb_s.clone(),
                        (None, None) => String::new(),
                    };
                    report.backend = backend.clone();
                    if !KNOWN_BACKENDS.contains(&backend.as_str()) {
                        report
                            .errors
                            .push(format!("Unknown backend: {backend}"));
                    } else {
                        match backend.as_str() {
                            "formant-dsp" => {
                                if !names_set.contains("model/profile.json") {
                                    report.errors.push(
                                        "formant-dsp backend requires model/profile.json"
                                            .to_string(),
                                    );
                                }
                            }
                            "neural-onnx" => {
                                for req in [
                                    "model/variance.onnx",
                                    "model/acoustic.onnx",
                                    "model/vocoder.onnx",
                                ] {
                                    if !names_set.contains(req) {
                                        report.errors.push(format!(
                                            "neural-onnx backend requires {req}"
                                        ));
                                    }
                                }
                                if voice_cfg
                                    .get("articulation")
                                    .and_then(Value::as_object)
                                    .is_none()
                                {
                                    report.errors.push(
                                        "voice.json has no articulation table: this voicebank predates OpenSing 0.2"
                                            .to_string(),
                                    );
                                }
                            }
                            "ursula-hnm" => {
                                for req in ["model/acoustic.bin", "model/vocoder.bin"] {
                                    if !names_set.contains(req) {
                                        report.errors.push(format!(
                                            "ursula-hnm backend requires {req}"
                                        ));
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            Err(e) => report.errors.push(format!("Invalid voice.json: {e}")),
        }
    }

    report.ok = report.errors.is_empty();
    report
}

/// Validates and unpacks an `opensing/v1` `.osing` archive into `out_dir` with canonical
/// path-containment verification against traversal and pre-existing symlinks.
pub fn unpack_osing(path: &Path, out_dir: &Path) -> Result<UnpackReport, String> {
    let bytes =
        fs::read(path).map_err(|e| format!("failed to read archive {:?}: {e}", path))?;
    let report = validate_osing_bytes(&bytes);
    if !report.ok {
        return Err(format!(
            "refusing to unpack invalid archive: {}",
            report.errors.join("; ")
        ));
    }
    let entries = parse_zip(&bytes)?;
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create output dir {:?}: {e}", out_dir))?;
    let canon_out = fs::canonicalize(out_dir)
        .map_err(|e| format!("failed to canonicalize output dir {:?}: {e}", out_dir))?;

    for entry in &entries {
        if !is_safe_relpath(entry.name) {
            return Err(format!("unsafe archive member path: {:?}", entry.name));
        }
        let mut target = canon_out.clone();
        let segments: Vec<&str> = entry.name.split('/').collect();
        for (idx, seg) in segments.iter().enumerate() {
            target.push(seg);
            if idx + 1 < segments.len() {
                if let Ok(meta) = fs::symlink_metadata(&target) {
                    if meta.file_type().is_symlink() {
                        return Err(format!(
                            "refusing to traverse symlink inside output dir: {:?}",
                            target
                        ));
                    }
                } else {
                    fs::create_dir(&target)
                        .map_err(|e| format!("failed to create dir {:?}: {e}", target))?;
                }
                let canon_parent = fs::canonicalize(&target)
                    .map_err(|e| format!("failed to canonicalize {:?}: {e}", target))?;
                if !canon_parent.starts_with(&canon_out) {
                    return Err(format!(
                        "path escape detected for directory {:?}",
                        entry.name
                    ));
                }
            }
        }
        if let Ok(meta) = fs::symlink_metadata(&target) {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "refusing to overwrite symlink inside output dir: {:?}",
                    target
                ));
            }
        }
        let payload = decode_entry_payload(entry, DEFAULT_MAX_MEMBER_BYTES)?;
        fs::write(&target, &payload)
            .map_err(|e| format!("failed to write {:?}: {e}", target))?;
        let canon_target = fs::canonicalize(&target)
            .map_err(|e| format!("failed to canonicalize {:?}: {e}", target))?;
        if !canon_target.starts_with(&canon_out) {
            let _ = fs::remove_file(&canon_target);
            return Err(format!("canonical path escape detected for {:?}", entry.name));
        }
    }

    Ok(UnpackReport {
        ok: true,
        path: out_dir.display().to_string(),
        files: entries.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_tmp_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "ursula-osing-test-{tag}-{}-{nanos}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create tmp dir");
        dir
    }

    fn make_demo_voicebank_dir(tag: &str) -> PathBuf {
        let dir = unique_tmp_dir(tag);
        fs::create_dir_all(dir.join("model")).expect("mkdir model");
        fs::create_dir_all(dir.join("g2p")).expect("mkdir g2p");
        fs::create_dir_all(dir.join("art")).expect("mkdir art");
        fs::write(
            dir.join("opensing.json"),
            r#"{"id":"demo","name":"Demo Voice","languages":["en","ja"],"range":["G3","A5"],"sweetSpot":["C4","F5"],"modes":["bright","soft"],"license":"MIT"}"#,
        )
        .expect("write manifest");
        fs::write(
            dir.join("voice.json"),
            r#"{"backend":"formant-dsp","sampleRate":48000}"#,
        )
        .expect("write voice.json");
        fs::write(dir.join("model/profile.json"), r#"{"formantScale":1.05}"#)
            .expect("write profile");
        fs::write(dir.join("g2p/en.json"), r#"{"hello":["HH","AH","L","OW"]}"#)
            .expect("write g2p");
        fs::write(dir.join("art/icon.png"), b"\x89PNG\r\n\x1a\nFAKEPNG")
            .expect("write png");
        dir
    }

    fn build_raw_zip(entries: &[(&str, u16, &[u8], u32, u32)]) -> Vec<u8> {
        let mut buf = Vec::new();
        let mut cd = Vec::new();
        for &(name, method, encoded, crc, uncomp_len) in entries {
            let lh_off = buf.len() as u32;
            let nb = name.as_bytes();
            let csize = encoded.len() as u32;
            buf.extend_from_slice(b"PK\x03\x04");
            buf.extend_from_slice(&20u16.to_le_bytes());
            buf.extend_from_slice(&ZIP_FLAG_UTF8.to_le_bytes());
            buf.extend_from_slice(&method.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&crc.to_le_bytes());
            buf.extend_from_slice(&csize.to_le_bytes());
            buf.extend_from_slice(&uncomp_len.to_le_bytes());
            buf.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(nb);
            buf.extend_from_slice(encoded);

            cd.extend_from_slice(b"PK\x01\x02");
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&ZIP_FLAG_UTF8.to_le_bytes());
            cd.extend_from_slice(&method.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&crc.to_le_bytes());
            cd.extend_from_slice(&csize.to_le_bytes());
            cd.extend_from_slice(&uncomp_len.to_le_bytes());
            cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&lh_off.to_le_bytes());
            cd.extend_from_slice(nb);
        }
        let cd_off = buf.len() as u32;
        let cd_size = cd.len() as u32;
        let n = entries.len() as u16;
        buf.extend_from_slice(&cd);
        buf.extend_from_slice(b"PK\x05\x06");
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&n.to_le_bytes());
        buf.extend_from_slice(&n.to_le_bytes());
        buf.extend_from_slice(&cd_size.to_le_bytes());
        buf.extend_from_slice(&cd_off.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf
    }

    #[test]
    fn test_nist_cavp_sha256_vectors_hw_and_scalar() {
        let b55 = vec![b'a'; 55];
        let b56 = vec![b'a'; 56];
        let b63 = vec![b'a'; 63];
        let b64 = vec![b'a'; 64];
        let b65 = vec![b'a'; 65];
        let b1m = vec![b'a'; 1_000_000];
        let vectors: Vec<(&str, &[u8], &str)> = vec![
            (
                "empty",
                b"",
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
            (
                "abc",
                b"abc",
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            (
                "448-bit",
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
            (
                "55B",
                &b55,
                "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318",
            ),
            (
                "56B",
                &b56,
                "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a",
            ),
            (
                "63B",
                &b63,
                "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34",
            ),
            (
                "64B",
                &b64,
                "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb",
            ),
            (
                "65B",
                &b65,
                "635361c48bb9eab14198e76ea8ab7f1a41685d6ad62aa9146d301d4f17eb0ae0",
            ),
            (
                "1M_a",
                &b1m,
                "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
            ),
        ];
        for (name, msg, expected) in vectors {
            assert_eq!(sha256_hex(msg), expected, "sha256 mismatch on {name}");
            assert_eq!(
                hex_lower(&sha256_scalar(msg)),
                expected,
                "scalar sha256 mismatch on {name}"
            );
        }
    }

    #[test]
    fn test_crc32_standard_vector_and_tail_lengths() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0x0000_0000);
        // Verify slice-by-8 path + odd remainder bytes match standard polynomial.
        let sample: Vec<u8> = (0u8..=255).cycle().take(1031).collect();
        let mut c = !0u32;
        for &b in &sample {
            c = CRC32_T[0][((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
        }
        assert_eq!(crc32(&sample), !c);
    }

    #[test]
    fn test_inflate_stored_fixed_dynamic_and_bomb_cap() {
        // BTYPE=0 round-trip (empty + multi-block > 65535 bytes).
        assert_eq!(inflate_rfc1951(&deflate_stored(b""), 1024).expect("empty"), b"");
        let big: Vec<u8> = (0u32..70_000).map(|i| (i % 251) as u8).collect();
        let enc_big = deflate_stored(&big);
        assert_eq!(inflate_rfc1951(&enc_big, 70_000).expect("big"), big);
        assert!(inflate_rfc1951(&enc_big, 69_999).is_err());

        // BTYPE=1 empty fixed block.
        assert_eq!(inflate_rfc1951(&[0x03, 0x00], 10).expect("fixed empty"), b"");

        // BTYPE=0 zip-bomb cap rejection.
        assert!(inflate_rfc1951(&[0x01, 0x04, 0x00, 0xfb, 0xff, 0, 0, 0, 0], 2).is_err());

        // BTYPE=2 dynamic Huffman stream generated via Python zlib (raw deflate, wbits=-15).
        // Use a realistic ~2 KiB repeated JSON dictionary so zlib selects dynamic Huffman codes.
        let mut payload = String::from("{");
        for i in 0..80 {
            if i > 0 {
                payload.push(',');
            }
            payload.push_str(&format!(
                "\"word_{i:02}\":[\"HH\",\"AH\",\"L\",\"OW\",\"S\",\"IY\",\"T\",\"N\"]"
            ));
        }
        payload.push('}');
        let payload = payload.as_bytes();
        let py = std::process::Command::new("python3")
            .args([
                "-c",
                "import sys,zlib; d=sys.stdin.buffer.read(); c=zlib.compressobj(9,zlib.DEFLATED,-15); sys.stdout.buffer.write(c.compress(d)+c.flush())",
            ])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn();
        if let Ok(mut child) = py {
            if let Some(mut stdin) = child.stdin.take() {
                stdin.write_all(payload).expect("write stdin");
            }
            let out = child.wait_with_output().expect("python3 output");
            assert!(out.status.success());
            assert!(!out.stdout.is_empty());
            // Verify dynamic Huffman block header (BTYPE == 2).
            assert_eq!((out.stdout[0] >> 1) & 0x3, 2, "expected dynamic Huffman block");
            let dec = inflate_rfc1951(&out.stdout, 65_536).expect("dynamic inflate");
            assert_eq!(dec, payload);
            assert!(inflate_rfc1951(&out.stdout, 64).is_err());
        }
        // Truncated dynamic block must fail cleanly.
        assert!(inflate_rfc1951(&[0x05], 1024).is_err());
    }

    #[test]
    fn test_pack_validate_unpack_and_zero_copy_read() {
        let src = make_demo_voicebank_dir("roundtrip");
        let work = unique_tmp_dir("roundtrip-out");
        let archive_path = work.join("demo.osing");
        let unpack_dir = work.join("unpacked");

        let pack_rep = pack_osing(&src, &archive_path).expect("pack_osing failed");
        assert!(pack_rep.ok);
        assert_eq!(pack_rep.stats.files, 5);
        assert_eq!(pack_rep.stats.models, 1);
        assert_eq!(pack_rep.stats.art_assets, 1);
        assert_eq!(pack_rep.stats.languages, 2);
        assert_eq!(pack_rep.stats.modes, 2);

        let val_rep = validate_osing(&archive_path).expect("validate_osing I/O");
        assert!(val_rep.ok, "errors: {:?}", val_rep.errors);
        assert!(val_rep.warnings.is_empty(), "warnings: {:?}", val_rep.warnings);
        assert_eq!(val_rep.backend, "formant-dsp");
        assert_eq!(val_rep.range, Some(["G3".to_string(), "A5".to_string()]));
        assert_eq!(val_rep.sweet_spot, Some(["C4".to_string(), "F5".to_string()]));

        // Zero-copy read for ZIP_STORED binary art member.
        let opened = OsingArchive::open(&archive_path).expect("open archive");
        let art = opened.read_member_bytes("art/icon.png").expect("read art");
        assert!(matches!(art, Cow::Borrowed(_)), "expected zero-copy Cow::Borrowed");
        assert_eq!(&*art, b"\x89PNG\r\n\x1a\nFAKEPNG");
        let g2p = opened.read_member_json("g2p/en.json").expect("read g2p json");
        assert!(g2p.get("hello").is_some());

        let unpack_rep = unpack_osing(&archive_path, &unpack_dir).expect("unpack failed");
        assert!(unpack_rep.ok);
        assert_eq!(unpack_rep.files, 6); // 5 files + SHA256SUMS.json
        assert_eq!(
            fs::read(unpack_dir.join("art/icon.png")).expect("read unpacked png"),
            b"\x89PNG\r\n\x1a\nFAKEPNG"
        );

        let _ = fs::remove_dir_all(&src);
        let _ = fs::remove_dir_all(&work);
    }

    #[test]
    fn test_reject_traversal_duplicates_crc_truncation_and_uppercase_hex() {
        // Path traversal / unsafe names.
        for bad_name in [
            "../evil.txt",
            "a/../b.txt",
            "/etc/passwd",
            "a\\b.txt",
            "a//b.txt",
            "./opensing.json",
            "bad\0name",
            "",
        ] {
            assert!(!is_safe_relpath(bad_name), "should reject {bad_name:?}");
            let z = build_raw_zip(&[(bad_name, 0, b"x", crc32(b"x"), 1)]);
            assert!(parse_zip(&z).is_err(), "parse_zip should reject {bad_name:?}");
        }

        // Duplicate entry rejection.
        let dup = build_raw_zip(&[
            ("opensing.json", 0, b"{}", crc32(b"{}"), 2),
            ("opensing.json", 0, b"{}", crc32(b"{}"), 2),
        ]);
        assert!(parse_zip(&dup).is_err());

        // Truncated ZIP rejection.
        let valid_raw = build_raw_zip(&[("a.txt", 0, b"hello", crc32(b"hello"), 5)]);
        assert!(parse_zip(&valid_raw[..valid_raw.len() - 10]).is_err());

        // Corrupt CRC rejection.
        let bad_crc = build_raw_zip(&[("a.txt", 0, b"hello", crc32(b"hello") ^ 1, 5)]);
        let rep = validate_osing_bytes(&bad_crc);
        assert!(!rep.ok);
        assert!(rep.errors.iter().any(|e| e.contains("CRC-32")));

        // Uppercase SHA-256 hex rejection in SHA256SUMS.json.
        let manifest = br#"{"backend":"formant-dsp","format":"opensing/v1","id":"u","languages":["en"],"modes":["bright"],"name":"U","stats":{"artAssets":0,"files":3,"languages":1,"modes":1,"models":1}}"#;
        let voice = br#"{"backend":"formant-dsp"}"#;
        let profile = br#"{"formantScale":1.05}"#;
        let sums_upper = format!(
            "{{\"model/profile.json\":\"{}\",\"opensing.json\":\"{}\",\"voice.json\":\"{}\"}}",
            sha256_hex(profile).to_ascii_uppercase(),
            sha256_hex(manifest),
            sha256_hex(voice),
        );
        let z_upper = build_raw_zip(&[
            ("model/profile.json", 0, profile, crc32(profile), profile.len() as u32),
            ("opensing.json", 0, manifest, crc32(manifest), manifest.len() as u32),
            ("voice.json", 0, voice, crc32(voice), voice.len() as u32),
            ("SHA256SUMS.json", 0, sums_upper.as_bytes(), crc32(sums_upper.as_bytes()), sums_upper.len() as u32),
        ]);
        let rep_upper = validate_osing_bytes(&z_upper);
        assert!(!rep_upper.ok);
        assert!(rep_upper.errors.iter().any(|e| e.contains("non-lowercase")));

        // Zip-bomb cap rejection on validate_osing_bytes_with_limits.
        let sums_ok = format!(
            "{{\"model/profile.json\":\"{}\",\"opensing.json\":\"{}\",\"voice.json\":\"{}\"}}",
            sha256_hex(profile),
            sha256_hex(manifest),
            sha256_hex(voice),
        );
        let z_ok = build_raw_zip(&[
            ("model/profile.json", 0, profile, crc32(profile), profile.len() as u32),
            ("opensing.json", 0, manifest, crc32(manifest), manifest.len() as u32),
            ("voice.json", 0, voice, crc32(voice), voice.len() as u32),
            ("SHA256SUMS.json", 0, sums_ok.as_bytes(), crc32(sums_ok.as_bytes()), sums_ok.len() as u32),
        ]);
        assert!(validate_osing_bytes(&z_ok).ok);
        let rep_cap = validate_osing_bytes_with_limits(&z_ok, 10, 1024);
        assert!(!rep_cap.ok);
        assert!(rep_cap.errors.iter().any(|e| e.contains("max uncompressed")));

        // Mismatched local vs central header CRC rejection.
        let mut z_hdr_mismatch = z_ok.clone();
        z_hdr_mismatch[14] ^= 0xff; // flip byte in local header CRC-32
        assert!(parse_zip(&z_hdr_mismatch).is_err());

        // Pre-existing symlink directory escape rejection during unpack_osing.
        #[cfg(unix)]
        {
            let src = make_demo_voicebank_dir("symlink-src");
            let work = unique_tmp_dir("symlink-work");
            let outside = unique_tmp_dir("symlink-outside");
            let archive_path = work.join("demo.osing");
            pack_osing(&src, &archive_path).expect("pack");
            let unpack_dir = work.join("out");
            fs::create_dir_all(&unpack_dir).expect("mkdir out");
            std::os::unix::fs::symlink(&outside, unpack_dir.join("model"))
                .expect("create symlink");
            let res = unpack_osing(&archive_path, &unpack_dir);
            assert!(res.is_err(), "unpack must refuse traversing symlink");
            assert!(!outside.join("profile.json").exists());
            let _ = fs::remove_dir_all(&src);
            let _ = fs::remove_dir_all(&work);
            let _ = fs::remove_dir_all(&outside);
        }
    }

    #[test]
    fn test_ursula_hnm_backend_and_binary_warning() {
        let dir = unique_tmp_dir("ursula-hnm");
        fs::create_dir_all(dir.join("model")).expect("mkdir");
        fs::write(
            dir.join("opensing.json"),
            r#"{"id":"nat","name":"Chiffon","languages":["en","sv"],"modes":["bright"]}"#,
        )
        .expect("write manifest");
        fs::write(
            dir.join("voice.json"),
            r#"{"backend":"ursula-hnm","sampleRate":48000,"hopSize":240}"#,
        )
        .expect("write voice");
        fs::write(dir.join("model/acoustic.bin"), b"VOXFLOW2FAKE").expect("write ac");
        fs::write(dir.join("model/vocoder.bin"), b"VOXVOC01FAKE").expect("write voc");
        let out = dir.join("nat.osing");
        pack_osing(&dir, &out).expect("pack");
        let rep = validate_osing(&out).expect("validate");
        assert!(rep.ok, "errors: {:?}", rep.errors);
        assert_eq!(rep.backend, "ursula-hnm");
        assert!(rep.warnings.is_empty());
        let _ = fs::remove_dir_all(&dir);

        // Binary stored with DEFLATE emits spec warning.
        let m = br#"{"backend":"ursula-hnm","format":"opensing/v1","id":"w","languages":["en"],"modes":["bright"],"name":"W","stats":{"artAssets":0,"files":4,"languages":1,"modes":1,"models":2}}"#;
        let v = br#"{"backend":"ursula-hnm"}"#;
        let ac = b"VOXFLOW2";
        let voc = b"VOXVOC01";
        let ac_def = deflate_stored(ac);
        let sums = format!(
            "{{\"model/acoustic.bin\":\"{}\",\"model/vocoder.bin\":\"{}\",\"opensing.json\":\"{}\",\"voice.json\":\"{}\"}}",
            sha256_hex(ac),
            sha256_hex(voc),
            sha256_hex(m),
            sha256_hex(v),
        );
        let z = build_raw_zip(&[
            ("model/acoustic.bin", ZIP_METHOD_DEFLATED, &ac_def, crc32(ac), ac.len() as u32),
            ("model/vocoder.bin", ZIP_METHOD_STORED, voc, crc32(voc), voc.len() as u32),
            ("opensing.json", ZIP_METHOD_STORED, m, crc32(m), m.len() as u32),
            ("voice.json", ZIP_METHOD_STORED, v, crc32(v), v.len() as u32),
            ("SHA256SUMS.json", ZIP_METHOD_STORED, sums.as_bytes(), crc32(sums.as_bytes()), sums.len() as u32),
        ]);
        let wrep = validate_osing_bytes(&z);
        assert!(wrep.ok, "errors: {:?}", wrep.errors);
        assert!(wrep.warnings.iter().any(|w| w.contains("ZIP_STORED")));
    }
}
