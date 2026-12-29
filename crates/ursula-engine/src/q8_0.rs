//! Clean-room, zero-dependency GGML `Q8_0` block quantization kernel.
//!
//! Layout matches GGML `Q8_0` exactly:
//! - 32 signed `i8` quantized weights (`qs`)
//! - 1 IEEE-754 binary16 scale factor (`scale_f16`, stored little-endian on wire)
//! - Exact size: `34` bytes per `32` weights (`1.0625 B/param`, `3.7647×` smaller
//!   than `f32`, `1.8824×` smaller than `f16`).
//!
//! Strictly `std`-only with zero external crate or `crate::` dependencies so it
//! compiles standalone with:
//! `rustc --edition 2021 -O -D warnings --test crates/ursula-engine/src/q8_0.rs`
//!
//! Runtime dispatch selects AArch64 NEON `sdot` (`vdotq_s32`) when `dotprod` is
//! detected, falls back to AArch64 NEON `vmull_s8`/`vpadalq_s16` when `dotprod`
//! is unavailable, and uses a portable scalar kernel on other architectures.

use std::ptr::addr_of;

/// Number of weights per `Q8_0` quantization block.
pub const Q8_0_BLOCK_SIZE: usize = 32;

/// Exact encoded byte size of a single `Q8_0` block (`2` scale + `32` int8).
pub const Q8_0_BLOCK_BYTES: usize = 34;

const Q8_0_MAGIC: &[u8; 4] = b"URQ8";
const Q8_0_FORMAT_VERSION: u32 = 1;
const Q8_0_FLAG_HAS_BIAS: u32 = 1 << 0;
const Q8_0_HEADER_BYTES: usize = 24;
const Q8_0_TRAILER_BYTES: usize = 4;

/// Single GGML-compatible `Q8_0` quantization block (`34` bytes total).
#[repr(C, packed)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockQ8_0 {
    /// IEEE-754 binary16 scale factor (`d`).
    pub scale_f16: u16,
    /// 32 signed 8-bit quantized weights (`qs`).
    pub qs: [i8; Q8_0_BLOCK_SIZE],
}

impl BlockQ8_0 {
    /// Zeroed block (`scale = 0.0`, all weights `0`).
    pub const ZERO: Self = Self {
        scale_f16: 0,
        qs: [0; Q8_0_BLOCK_SIZE],
    };

    /// Returns the raw IEEE-754 binary16 scale bits (copies out of packed struct).
    #[inline]
    pub fn scale_bits(&self) -> u16 {
        self.scale_f16
    }

    /// Returns the decoded `f32` scale factor.
    #[inline]
    pub fn scale_f32(&self) -> f32 {
        f16_to_f32(self.scale_f16)
    }

    /// Encodes this block into exact 34-byte little-endian wire format.
    #[inline]
    pub fn to_le_bytes(&self) -> [u8; Q8_0_BLOCK_BYTES] {
        let mut out = [0u8; Q8_0_BLOCK_BYTES];
        let s = self.scale_f16.to_le_bytes();
        out[0] = s[0];
        out[1] = s[1];
        let q = self.qs;
        for i in 0..Q8_0_BLOCK_SIZE {
            out[2 + i] = q[i] as u8;
        }
        out
    }

    /// Decodes a block from exact 34-byte little-endian wire format.
    #[inline]
    pub fn from_le_bytes(bytes: &[u8; Q8_0_BLOCK_BYTES]) -> Self {
        let scale_f16 = u16::from_le_bytes([bytes[0], bytes[1]]);
        let mut qs = [0i8; Q8_0_BLOCK_SIZE];
        for i in 0..Q8_0_BLOCK_SIZE {
            qs[i] = bytes[2 + i] as i8;
        }
        Self { scale_f16, qs }
    }
}

/// Converts an `f32` to IEEE-754 binary16 (`u16`) using round-to-nearest-even.
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        if mant != 0 {
            return sign | 0x7e00; // quiet NaN
        }
        return sign | 0x7c00; // +/- Inf
    }

    let e = exp - 127;
    if e > 15 {
        return sign | 0x7c00; // overflow -> +/- Inf
    }

    if e >= -14 {
        // Normal binary16.
        let mut h_exp = ((e + 15) as u16) << 10;
        let round_bit = 1u32 << 12;
        let sticky = mant & ((1u32 << 12) - 1);
        let mut h_mant = mant >> 13;
        if (mant & round_bit) != 0 && (sticky != 0 || (h_mant & 1) != 0) {
            h_mant += 1;
            if h_mant == 1024 {
                h_mant = 0;
                h_exp += 1 << 10; // overflows cleanly into 0x7c00 if e == 15
            }
        }
        return sign | h_exp | (h_mant as u16);
    }

    if e >= -25 {
        // Subnormal binary16 (at e == -25, only values strictly > 2^-25 round up to 1).
        let sig = mant | 0x0080_0000;
        let shift = (-14 - e) + 13; // 14..=24
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let rem = sig & mask;
        let mut h_mant = sig >> shift;
        if rem > half || (rem == half && (h_mant & 1) != 0) {
            h_mant += 1; // 1024 naturally becomes smallest normal 0x0400
        }
        return sign | (h_mant as u16);
    }

    sign // underflow -> +/- 0.0
}

/// Converts an IEEE-754 binary16 (`u16`) to exact `f32`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let mant = (h & 0x03ff) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Normalize subnormal binary16.
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }

    if exp == 31 {
        if mant == 0 {
            return f32::from_bits(sign | 0x7f80_0000); // +/- Inf
        }
        return f32::from_bits(sign | 0x7fc0_0000 | (mant << 13)); // quiet NaN
    }

    let f_exp = ((exp as u32) + 112) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

/// Returns the number of `Q8_0` blocks required to store `n` elements.
#[inline]
pub const fn q8_0_num_blocks(n: usize) -> usize {
    n.div_ceil(Q8_0_BLOCK_SIZE)
}

/// Returns the name of the runtime-selected `dot_q8_0_q8_0` backend.
pub fn active_backend_name() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return "aarch64-neon-sdot";
        }
        return "aarch64-neon-vmull";
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        "portable-scalar"
    }
}

/// Quantizes a single block of up to 32 finite `f32` values (zero-padded tail).
#[inline]
fn quantize_block(chunk: &[f32]) -> Result<BlockQ8_0, String> {
    let mut amax = 0.0f32;
    let mut buf = [0.0f32; Q8_0_BLOCK_SIZE];
    for (i, &v) in chunk.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("non-finite input value ({v}) at block offset {i}"));
        }
        buf[i] = v;
        let av = v.abs();
        if av > amax {
            amax = av;
        }
    }

    if amax == 0.0 {
        return Ok(BlockQ8_0::ZERO);
    }

    let d_raw = amax / 127.0;
    let scale_f16 = f32_to_f16(d_raw);
    let d_quant = f16_to_f32(scale_f16);
    if !d_quant.is_finite() {
        return Err(format!(
            "Q8_0 block scale overflowed binary16 (amax={amax}, d={d_raw})"
        ));
    }

    if d_quant == 0.0 {
        // Magnitude is so small that d underflows binary16 subnormal precision.
        return Ok(BlockQ8_0::ZERO);
    }

    let inv_d = 1.0f32 / d_quant;
    let mut qs = [0i8; Q8_0_BLOCK_SIZE];
    for i in 0..Q8_0_BLOCK_SIZE {
        let q = (buf[i] * inv_d).round().clamp(-127.0, 127.0) as i8;
        qs[i] = q;
    }

    Ok(BlockQ8_0 { scale_f16, qs })
}

/// Quantizes a slice of finite `f32` values into `Q8_0` blocks.
///
/// Non-multiple-of-32 tails are zero-padded cleanly. Rejects `NaN`, `Inf`,
/// and block scales that overflow IEEE-754 binary16.
pub fn quantize_f32_to_q8_0(src: &[f32]) -> Result<Vec<BlockQ8_0>, String> {
    let n_blocks = q8_0_num_blocks(src.len());
    let mut out = Vec::with_capacity(n_blocks);
    for chunk in src.chunks(Q8_0_BLOCK_SIZE) {
        out.push(quantize_block(chunk)?);
    }
    Ok(out)
}

/// Zero-allocation row quantization into a caller-provided block slice.
///
/// `dst.len()` must equal `q8_0_num_blocks(src.len())`.
pub fn quantize_row_q8_0(src: &[f32], dst: &mut [BlockQ8_0]) -> Result<(), String> {
    let expected = q8_0_num_blocks(src.len());
    if dst.len() != expected {
        return Err(format!(
            "quantize_row_q8_0 dst len mismatch: got {}, expected {expected}",
            dst.len()
        ));
    }
    for (b, chunk) in dst.iter_mut().zip(src.chunks(Q8_0_BLOCK_SIZE)) {
        *b = quantize_block(chunk)?;
    }
    Ok(())
}

/// Dequantizes `Q8_0` blocks into `out_len` `f32` values.
///
/// Panics if `blocks.len() * 32 < out_len`.
pub fn dequantize_q8_0_to_f32(blocks: &[BlockQ8_0], out_len: usize) -> Vec<f32> {
    assert!(
        blocks.len().saturating_mul(Q8_0_BLOCK_SIZE) >= out_len,
        "dequantize_q8_0_to_f32: {} blocks only hold {} values, need {out_len}",
        blocks.len(),
        blocks.len().saturating_mul(Q8_0_BLOCK_SIZE)
    );
    let mut out = Vec::with_capacity(out_len);
    let mut remaining = out_len;
    for b in blocks {
        let d = f16_to_f32(b.scale_f16);
        let q = b.qs;
        let take = remaining.min(Q8_0_BLOCK_SIZE);
        for &qi in &q[..take] {
            out.push(d * (qi as f32));
        }
        remaining -= take;
        if remaining == 0 {
            break;
        }
    }
    out
}

/// Serializes a slice of `Q8_0` blocks into exact `34 * blocks.len()` bytes.
pub fn blocks_to_bytes(blocks: &[BlockQ8_0]) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks.len() * Q8_0_BLOCK_BYTES);
    for b in blocks {
        out.extend_from_slice(&b.to_le_bytes());
    }
    out
}

/// Deserializes a slice of `Q8_0` blocks from raw bytes (`len % 34 == 0`).
pub fn blocks_from_bytes(bytes: &[u8]) -> Result<Vec<BlockQ8_0>, String> {
    if bytes.len() % Q8_0_BLOCK_BYTES != 0 {
        return Err(format!(
            "Q8_0 block byte length {} is not a multiple of {Q8_0_BLOCK_BYTES}",
            bytes.len()
        ));
    }
    let count = bytes.len() / Q8_0_BLOCK_BYTES;
    let mut out = Vec::with_capacity(count);
    for chunk in bytes.chunks_exact(Q8_0_BLOCK_BYTES) {
        let arr: &[u8; Q8_0_BLOCK_BYTES] = chunk.try_into().unwrap();
        let b = BlockQ8_0::from_le_bytes(arr);
        if !b.scale_f32().is_finite() {
            return Err("Q8_0 block contains non-finite binary16 scale".to_string());
        }
        out.push(b);
    }
    Ok(out)
}

/// Portable scalar integer dot product for a single 32-element `Q8_0` block pair.
#[inline]
pub fn dot_block_i32_scalar(a: &BlockQ8_0, b: &BlockQ8_0) -> i32 {
    let aq = a.qs;
    let bq = b.qs;
    let mut sumi = 0i32;
    for i in 0..Q8_0_BLOCK_SIZE {
        sumi += (aq[i] as i32) * (bq[i] as i32);
    }
    sumi
}

/// Portable scalar `Q8_0 · Q8_0` dot product.
#[inline]
pub fn dot_q8_0_q8_0_scalar(a: &[BlockQ8_0], b: &[BlockQ8_0]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_q8_0_q8_0_scalar: length mismatch");
    let mut sumf = 0.0f32;
    for (ba, bb) in a.iter().zip(b.iter()) {
        let sumi = dot_block_i32_scalar(ba, bb);
        let scale = f16_to_f32(ba.scale_f16) * f16_to_f32(bb.scale_f16);
        sumf += scale * (sumi as f32);
    }
    sumf
}

/// Stable-Rust wrapper around AArch64 `sdot vd.4s, vn.16b, vm.16b` (`vdotq_s32`).
///
/// Emitted via `core::arch::asm!` so `dotprod` executes natively on stable Rust
/// without waiting on unstable `stdarch_neon_dotprod` (#117224).
///
/// # Safety
/// Caller must ensure the CPU supports the `dotprod` extension.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn neon_sdot_s32(
    mut acc: std::arch::aarch64::int32x4_t,
    a: std::arch::aarch64::int8x16_t,
    b: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    std::arch::asm!(
        "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack, preserves_flags),
    );
    acc
}

/// AArch64 NEON `sdot` (`vdotq_s32`) single-block integer dot product.
///
/// # Safety
/// Caller must ensure the CPU supports the `dotprod` extension.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
pub unsafe fn dot_block_i32_dotprod(a: &BlockQ8_0, b: &BlockQ8_0) -> i32 {
    use std::arch::aarch64::{vaddvq_s32, vdupq_n_s32, vld1q_s8};
    let ap = addr_of!(a.qs) as *const i8;
    let bp = addr_of!(b.qs) as *const i8;
    let qa0 = vld1q_s8(ap);
    let qa1 = vld1q_s8(ap.add(16));
    let qb0 = vld1q_s8(bp);
    let qb1 = vld1q_s8(bp.add(16));
    let acc = neon_sdot_s32(neon_sdot_s32(vdupq_n_s32(0), qa0, qb0), qa1, qb1);
    vaddvq_s32(acc)
}

/// AArch64 NEON `sdot` (`vdotq_s32`) `Q8_0 · Q8_0` dot product.
///
/// Produces bit-for-bit identical results to [`dot_q8_0_q8_0_scalar`].
///
/// # Safety
/// Caller must ensure the CPU supports the `dotprod` extension.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub unsafe fn dot_q8_0_q8_0_dotprod(a: &[BlockQ8_0], b: &[BlockQ8_0]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_q8_0_q8_0_dotprod: length mismatch");
    use std::arch::aarch64::{vaddvq_s32, vdupq_n_s32, vld1q_s8};
    let zero = vdupq_n_s32(0);
    let mut sumf = 0.0f32;
    let n = a.len();
    let mut i = 0usize;
    while i + 4 <= n {
        let a0 = &a[i];
        let a1 = &a[i + 1];
        let a2 = &a[i + 2];
        let a3 = &a[i + 3];
        let b0 = &b[i];
        let b1 = &b[i + 1];
        let b2 = &b[i + 2];
        let b3 = &b[i + 3];

        let ap0 = addr_of!(a0.qs) as *const i8;
        let ap1 = addr_of!(a1.qs) as *const i8;
        let ap2 = addr_of!(a2.qs) as *const i8;
        let ap3 = addr_of!(a3.qs) as *const i8;
        let bp0 = addr_of!(b0.qs) as *const i8;
        let bp1 = addr_of!(b1.qs) as *const i8;
        let bp2 = addr_of!(b2.qs) as *const i8;
        let bp3 = addr_of!(b3.qs) as *const i8;

        let s0 = vaddvq_s32(neon_sdot_s32(
            neon_sdot_s32(zero, vld1q_s8(ap0), vld1q_s8(bp0)),
            vld1q_s8(ap0.add(16)),
            vld1q_s8(bp0.add(16)),
        ));
        let s1 = vaddvq_s32(neon_sdot_s32(
            neon_sdot_s32(zero, vld1q_s8(ap1), vld1q_s8(bp1)),
            vld1q_s8(ap1.add(16)),
            vld1q_s8(bp1.add(16)),
        ));
        let s2 = vaddvq_s32(neon_sdot_s32(
            neon_sdot_s32(zero, vld1q_s8(ap2), vld1q_s8(bp2)),
            vld1q_s8(ap2.add(16)),
            vld1q_s8(bp2.add(16)),
        ));
        let s3 = vaddvq_s32(neon_sdot_s32(
            neon_sdot_s32(zero, vld1q_s8(ap3), vld1q_s8(bp3)),
            vld1q_s8(ap3.add(16)),
            vld1q_s8(bp3.add(16)),
        ));

        sumf += (f16_to_f32(a0.scale_f16) * f16_to_f32(b0.scale_f16)) * (s0 as f32);
        sumf += (f16_to_f32(a1.scale_f16) * f16_to_f32(b1.scale_f16)) * (s1 as f32);
        sumf += (f16_to_f32(a2.scale_f16) * f16_to_f32(b2.scale_f16)) * (s2 as f32);
        sumf += (f16_to_f32(a3.scale_f16) * f16_to_f32(b3.scale_f16)) * (s3 as f32);
        i += 4;
    }
    while i < n {
        let ba = &a[i];
        let bb = &b[i];
        let sumi = dot_block_i32_dotprod(ba, bb);
        sumf += (f16_to_f32(ba.scale_f16) * f16_to_f32(bb.scale_f16)) * (sumi as f32);
        i += 1;
    }
    sumf
}

/// AArch64 NEON `vmull_s8`/`vpadalq_s16` single-block integer dot product fallback.
///
/// # Safety
/// Caller must run on AArch64 with baseline NEON (mandatory on AArch64).
#[cfg(target_arch = "aarch64")]
#[inline]
pub unsafe fn dot_block_i32_neon(a: &BlockQ8_0, b: &BlockQ8_0) -> i32 {
    use std::arch::aarch64::{vaddvq_s32, vdupq_n_s32, vld1_s8, vmull_s8, vpadalq_s16};
    let ap = addr_of!(a.qs) as *const i8;
    let bp = addr_of!(b.qs) as *const i8;
    let mut acc = vdupq_n_s32(0);
    acc = vpadalq_s16(acc, vmull_s8(vld1_s8(ap), vld1_s8(bp)));
    acc = vpadalq_s16(acc, vmull_s8(vld1_s8(ap.add(8)), vld1_s8(bp.add(8))));
    acc = vpadalq_s16(acc, vmull_s8(vld1_s8(ap.add(16)), vld1_s8(bp.add(16))));
    acc = vpadalq_s16(acc, vmull_s8(vld1_s8(ap.add(24)), vld1_s8(bp.add(24))));
    vaddvq_s32(acc)
}

/// AArch64 NEON `vmull_s8`/`vpadalq_s16` `Q8_0 · Q8_0` fallback dot product.
///
/// Produces bit-for-bit identical results to [`dot_q8_0_q8_0_scalar`].
///
/// # Safety
/// Caller must run on AArch64 with baseline NEON (mandatory on AArch64).
#[cfg(target_arch = "aarch64")]
pub unsafe fn dot_q8_0_q8_0_neon(a: &[BlockQ8_0], b: &[BlockQ8_0]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_q8_0_q8_0_neon: length mismatch");
    let mut sumf = 0.0f32;
    for (ba, bb) in a.iter().zip(b.iter()) {
        let sumi = dot_block_i32_neon(ba, bb);
        let scale = f16_to_f32(ba.scale_f16) * f16_to_f32(bb.scale_f16);
        sumf += scale * (sumi as f32);
    }
    sumf
}

/// Dispatched `Q8_0 · Q8_0` dot product using best runtime-detected SIMD backend.
#[inline]
pub fn dot_q8_0_q8_0(a: &[BlockQ8_0], b: &[BlockQ8_0]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_q8_0_q8_0: length mismatch");
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: runtime-checked `dotprod` feature support.
            return unsafe { dot_q8_0_q8_0_dotprod(a, b) };
        }
        // SAFETY: NEON is mandatory on AArch64.
        return unsafe { dot_q8_0_q8_0_neon(a, b) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        dot_q8_0_q8_0_scalar(a, b)
    }
}

/// Computes 4 output rows against one quantized input row using NEON `sdot`,
/// reusing each input block load across 4 weight rows.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dot4_q8_0_dotprod(
    w0: &[BlockQ8_0],
    w1: &[BlockQ8_0],
    w2: &[BlockQ8_0],
    w3: &[BlockQ8_0],
    x: &[BlockQ8_0],
    x_scales: &[f32],
) -> [f32; 4] {
    use std::arch::aarch64::{vaddvq_s32, vdupq_n_s32, vld1q_s8};
    let zero = vdupq_n_s32(0);
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;

    let n = x.len();
    for j in 0..n {
        let bx = &x[j];
        let xp = addr_of!(bx.qs) as *const i8;
        let xq0 = vld1q_s8(xp);
        let xq1 = vld1q_s8(xp.add(16));
        let xs = x_scales[j];

        let r0 = &w0[j];
        let r1 = &w1[j];
        let r2 = &w2[j];
        let r3 = &w3[j];

        let p0 = addr_of!(r0.qs) as *const i8;
        let p1 = addr_of!(r1.qs) as *const i8;
        let p2 = addr_of!(r2.qs) as *const i8;
        let p3 = addr_of!(r3.qs) as *const i8;

        let i0 = vaddvq_s32(neon_sdot_s32(
            neon_sdot_s32(zero, vld1q_s8(p0), xq0),
            vld1q_s8(p0.add(16)),
            xq1,
        ));
        let i1 = vaddvq_s32(neon_sdot_s32(
            neon_sdot_s32(zero, vld1q_s8(p1), xq0),
            vld1q_s8(p1.add(16)),
            xq1,
        ));
        let i2 = vaddvq_s32(neon_sdot_s32(
            neon_sdot_s32(zero, vld1q_s8(p2), xq0),
            vld1q_s8(p2.add(16)),
            xq1,
        ));
        let i3 = vaddvq_s32(neon_sdot_s32(
            neon_sdot_s32(zero, vld1q_s8(p3), xq0),
            vld1q_s8(p3.add(16)),
            xq1,
        ));

        s0 += (f16_to_f32(r0.scale_f16) * xs) * (i0 as f32);
        s1 += (f16_to_f32(r1.scale_f16) * xs) * (i1 as f32);
        s2 += (f16_to_f32(r2.scale_f16) * xs) * (i2 as f32);
        s3 += (f16_to_f32(r3.scale_f16) * xs) * (i3 as f32);
    }

    [s0, s1, s2, s3]
}

/// Computes `y = x W^T + b` using row-quantized `Q8_0` weights (`[m, k]`).
#[derive(Clone, Debug, PartialEq)]
pub struct Q8_0Linear {
    pub m: usize,
    pub k: usize,
    pub blocks_per_row: usize,
    pub blocks: Vec<BlockQ8_0>,
    pub bias: Option<Vec<f32>>,
}

impl Q8_0Linear {
    /// Quantizes a row-major `[m, k]` `f32` weight matrix into `Q8_0`.
    pub fn from_f32(
        weights: &[f32],
        m: usize,
        k: usize,
        bias: Option<Vec<f32>>,
    ) -> Result<Self, String> {
        let expected_w = m
            .checked_mul(k)
            .ok_or_else(|| "Q8_0Linear dimensions overflow usize".to_string())?;
        if weights.len() != expected_w {
            return Err(format!(
                "Q8_0Linear weight len mismatch: got {}, expected {expected_w} ({m}x{k})",
                weights.len()
            ));
        }
        if let Some(ref b) = bias {
            if b.len() != m {
                return Err(format!(
                    "Q8_0Linear bias len mismatch: got {}, expected {m}",
                    b.len()
                ));
            }
            for (i, &v) in b.iter().enumerate() {
                if !v.is_finite() {
                    return Err(format!("Q8_0Linear non-finite bias ({v}) at index {i}"));
                }
            }
        }

        let blocks_per_row = q8_0_num_blocks(k);
        let total_blocks = m
            .checked_mul(blocks_per_row)
            .ok_or_else(|| "Q8_0Linear block count overflow usize".to_string())?;
        let mut blocks = Vec::with_capacity(total_blocks);
        for r in 0..m {
            let row_slice = &weights[r * k..(r + 1) * k];
            for chunk in row_slice.chunks(Q8_0_BLOCK_SIZE) {
                blocks.push(quantize_block(chunk)?);
            }
        }

        Ok(Self {
            m,
            k,
            blocks_per_row,
            blocks,
            bias,
        })
    }

    /// Encoded weight payload size in bytes (`blocks.len() * 34`).
    #[inline]
    pub fn weight_bytes(&self) -> usize {
        self.blocks.len() * Q8_0_BLOCK_BYTES
    }

    /// Equivalent dense `f32` weight size in bytes (`m * k * 4`).
    #[inline]
    pub fn f32_weight_bytes(&self) -> usize {
        self.m * self.k * 4
    }

    /// Equivalent dense `f16` weight size in bytes (`m * k * 2`).
    #[inline]
    pub fn f16_weight_bytes(&self) -> usize {
        self.m * self.k * 2
    }

    /// Compression ratio of encoded `Q8_0` weights relative to `f32`.
    #[inline]
    pub fn compression_ratio_vs_f32(&self) -> f64 {
        let wb = self.weight_bytes();
        if wb == 0 {
            return 1.0;
        }
        self.f32_weight_bytes() as f64 / wb as f64
    }

    /// Compression ratio of encoded `Q8_0` weights relative to `f16`.
    #[inline]
    pub fn compression_ratio_vs_f16(&self) -> f64 {
        let wb = self.weight_bytes();
        if wb == 0 {
            return 1.0;
        }
        self.f16_weight_bytes() as f64 / wb as f64
    }

    /// Dequantizes the full `[m, k]` weight matrix back to row-major `f32`.
    pub fn dequantize_weights(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.m * self.k);
        let bpr = self.blocks_per_row;
        for r in 0..self.m {
            let row_blocks = &self.blocks[r * bpr..(r + 1) * bpr];
            let mut remaining = self.k;
            for b in row_blocks {
                let d = f16_to_f32(b.scale_f16);
                let q = b.qs;
                let take = remaining.min(Q8_0_BLOCK_SIZE);
                for &qi in &q[..take] {
                    out.push(d * (qi as f32));
                }
                remaining -= take;
                if remaining == 0 {
                    break;
                }
            }
        }
        out
    }

    /// Runs frame-major forward pass: `input [t_frames, k] -> out [t_frames, m]`.
    ///
    /// Quantizes each frame's activation row into a reused scratch buffer so
    /// steady-state frames perform zero heap allocations beyond the single scratch setup.
    pub fn forward_frame_major_into(
        &self,
        input: &[f32],
        t_frames: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        let expected_in = t_frames
            .checked_mul(self.k)
            .ok_or_else(|| "Q8_0Linear input size overflow".to_string())?;
        let expected_out = t_frames
            .checked_mul(self.m)
            .ok_or_else(|| "Q8_0Linear output size overflow".to_string())?;
        if input.len() != expected_in {
            return Err(format!(
                "Q8_0Linear input len mismatch: got {}, expected {expected_in}",
                input.len()
            ));
        }
        if out.len() != expected_out {
            return Err(format!(
                "Q8_0Linear output len mismatch: got {}, expected {expected_out}",
                out.len()
            ));
        }
        if t_frames == 0 || self.m == 0 {
            return Ok(());
        }

        let bpr = self.blocks_per_row;
        let mut x_blocks = vec![BlockQ8_0::ZERO; bpr];
        let mut x_scales = vec![0.0f32; bpr];

        #[cfg(target_arch = "aarch64")]
        let has_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");

        for t in 0..t_frames {
            let x_row = &input[t * self.k..(t + 1) * self.k];
            quantize_row_q8_0(x_row, &mut x_blocks)?;
            for (xs, bx) in x_scales.iter_mut().zip(x_blocks.iter()) {
                *xs = f16_to_f32(bx.scale_f16);
            }
            let y_row = &mut out[t * self.m..(t + 1) * self.m];

            let mut r = 0usize;
            #[cfg(target_arch = "aarch64")]
            if has_dotprod {
                while r + 4 <= self.m {
                    let w0 = &self.blocks[r * bpr..(r + 1) * bpr];
                    let w1 = &self.blocks[(r + 1) * bpr..(r + 2) * bpr];
                    let w2 = &self.blocks[(r + 2) * bpr..(r + 3) * bpr];
                    let w3 = &self.blocks[(r + 3) * bpr..(r + 4) * bpr];
                    // SAFETY: runtime-checked `dotprod` feature support.
                    let vals = unsafe { dot4_q8_0_dotprod(w0, w1, w2, w3, &x_blocks, &x_scales) };
                    if let Some(ref bias) = self.bias {
                        y_row[r] = vals[0] + bias[r];
                        y_row[r + 1] = vals[1] + bias[r + 1];
                        y_row[r + 2] = vals[2] + bias[r + 2];
                        y_row[r + 3] = vals[3] + bias[r + 3];
                    } else {
                        y_row[r] = vals[0];
                        y_row[r + 1] = vals[1];
                        y_row[r + 2] = vals[2];
                        y_row[r + 3] = vals[3];
                    }
                    r += 4;
                }
            }

            while r < self.m {
                let w_row = &self.blocks[r * bpr..(r + 1) * bpr];
                let mut acc = dot_q8_0_q8_0(w_row, &x_blocks);
                if let Some(ref bias) = self.bias {
                    acc += bias[r];
                }
                y_row[r] = acc;
                r += 1;
            }
        }

        Ok(())
    }

    /// Serializes this layer to a self-verifying byte vector with CRC32 trailer.
    pub fn to_bytes(&self) -> Vec<u8> {
        let flags = if self.bias.is_some() {
            Q8_0_FLAG_HAS_BIAS
        } else {
            0
        };
        let payload_bytes = self.blocks.len() * Q8_0_BLOCK_BYTES;
        let bias_bytes = self.bias.as_ref().map_or(0, |b| b.len() * 4);
        let mut out = Vec::with_capacity(
            Q8_0_HEADER_BYTES + payload_bytes + bias_bytes + Q8_0_TRAILER_BYTES,
        );

        out.extend_from_slice(Q8_0_MAGIC);
        out.extend_from_slice(&Q8_0_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.m as u32).to_le_bytes());
        out.extend_from_slice(&(self.k as u32).to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&(self.blocks_per_row as u32).to_le_bytes());

        for b in &self.blocks {
            out.extend_from_slice(&b.to_le_bytes());
        }
        if let Some(ref bias) = self.bias {
            for &v in bias {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }

        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Deserializes and verifies a `Q8_0Linear` blob written by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < Q8_0_HEADER_BYTES + Q8_0_TRAILER_BYTES {
            return Err(format!(
                "Q8_0Linear buffer too short: {} bytes",
                bytes.len()
            ));
        }

        let body_len = bytes.len() - Q8_0_TRAILER_BYTES;
        let body = &bytes[..body_len];
        let stored_crc = u32::from_le_bytes(bytes[body_len..].try_into().unwrap());
        let computed_crc = crc32_ieee(body);
        if stored_crc != computed_crc {
            return Err(format!(
                "Q8_0Linear CRC32 mismatch: stored=0x{stored_crc:08x}, computed=0x{computed_crc:08x}"
            ));
        }

        if &body[0..4] != Q8_0_MAGIC {
            return Err("Q8_0Linear invalid magic header".to_string());
        }
        let version = u32::from_le_bytes(body[4..8].try_into().unwrap());
        if version != Q8_0_FORMAT_VERSION {
            return Err(format!("Q8_0Linear unsupported format version: {version}"));
        }

        let m = u32::from_le_bytes(body[8..12].try_into().unwrap()) as usize;
        let k = u32::from_le_bytes(body[12..16].try_into().unwrap()) as usize;
        let flags = u32::from_le_bytes(body[16..20].try_into().unwrap());
        let blocks_per_row = u32::from_le_bytes(body[20..24].try_into().unwrap()) as usize;

        if (flags & !Q8_0_FLAG_HAS_BIAS) != 0 {
            return Err(format!("Q8_0Linear unknown flags: 0x{flags:08x}"));
        }
        let expected_bpr = q8_0_num_blocks(k);
        if blocks_per_row != expected_bpr {
            return Err(format!(
                "Q8_0Linear blocks_per_row mismatch: got {blocks_per_row}, expected {expected_bpr}"
            ));
        }

        let has_bias = (flags & Q8_0_FLAG_HAS_BIAS) != 0;
        let total_blocks = m
            .checked_mul(blocks_per_row)
            .ok_or_else(|| "Q8_0Linear block count overflow".to_string())?;
        let payload_bytes = total_blocks
            .checked_mul(Q8_0_BLOCK_BYTES)
            .ok_or_else(|| "Q8_0Linear payload size overflow".to_string())?;
        let bias_bytes = if has_bias {
            m.checked_mul(4)
                .ok_or_else(|| "Q8_0Linear bias size overflow".to_string())?
        } else {
            0
        };
        let expected_body_len = Q8_0_HEADER_BYTES
            .checked_add(payload_bytes)
            .and_then(|v| v.checked_add(bias_bytes))
            .ok_or_else(|| "Q8_0Linear total size overflow".to_string())?;
        if body_len != expected_body_len {
            return Err(format!(
                "Q8_0Linear byte length mismatch: got {}, expected {}",
                bytes.len(),
                expected_body_len + Q8_0_TRAILER_BYTES
            ));
        }

        let blocks_slice = &body[Q8_0_HEADER_BYTES..Q8_0_HEADER_BYTES + payload_bytes];
        let blocks = blocks_from_bytes(blocks_slice)?;

        let bias = if has_bias {
            let b_slice = &body[Q8_0_HEADER_BYTES + payload_bytes..];
            let mut b_vec = Vec::with_capacity(m);
            for (i, chunk) in b_slice.chunks_exact(4).enumerate() {
                let v = f32::from_le_bytes(chunk.try_into().unwrap());
                if !v.is_finite() {
                    return Err(format!("Q8_0Linear non-finite bias ({v}) at index {i}"));
                }
                b_vec.push(v);
            }
            Some(b_vec)
        } else {
            None
        };

        Ok(Self {
            m,
            k,
            blocks_per_row,
            blocks,
            bias,
        })
    }
}

/// Computes signal-to-noise ratio in decibels between `orig` and `approx`.
pub fn snr_db(orig: &[f32], approx: &[f32]) -> Result<f64, String> {
    if orig.len() != approx.len() {
        return Err(format!(
            "snr_db length mismatch: orig={}, approx={}",
            orig.len(),
            approx.len()
        ));
    }
    let mut sig_pow = 0.0f64;
    let mut err_pow = 0.0f64;
    for (&o, &a) in orig.iter().zip(approx.iter()) {
        let od = o as f64;
        let diff = od - (a as f64);
        sig_pow += od * od;
        err_pow += diff * diff;
    }
    if err_pow == 0.0 {
        return Ok(f64::INFINITY);
    }
    if sig_pow == 0.0 {
        return Ok(f64::NEG_INFINITY);
    }
    Ok(10.0 * (sig_pow / err_pow).log10())
}

/// Standard IEEE 802.3 CRC32 (polynomial `0xEDB88320` reflected).
fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320u32 & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    /// Deterministic xorshift64* PRNG (zero external deps).
    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.max(1))
        }
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn next_uniform_01(&mut self) -> f64 {
            // Strictly in (0, 1) for safe Box-Muller log.
            let v = (self.next_u64() >> 11) as f64;
            (v + 0.5) / ((1u64 << 53) as f64)
        }
        fn next_normal(&mut self, std_dev: f32) -> f32 {
            let u1 = self.next_uniform_01();
            let u2 = self.next_uniform_01();
            let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
            (z as f32) * std_dev
        }
    }

    fn f32_linear_scalar(
        weights: &[f32],
        bias: Option<&[f32]>,
        input: &[f32],
        t_frames: usize,
        m: usize,
        k: usize,
        out: &mut [f32],
    ) {
        for t in 0..t_frames {
            let x_row = &input[t * k..(t + 1) * k];
            let y_row = &mut out[t * m..(t + 1) * m];
            for r in 0..m {
                let w_row = &weights[r * k..(r + 1) * k];
                let mut acc = 0.0f32;
                for c in 0..k {
                    acc += w_row[c] * x_row[c];
                }
                if let Some(b) = bias {
                    acc += b[r];
                }
                y_row[r] = acc;
            }
        }
    }

    fn percentile_ms(samples_ns: &mut [u128]) -> (f64, f64, f64) {
        samples_ns.sort_unstable();
        let n = samples_ns.len();
        let min = samples_ns[0] as f64 / 1e6;
        let p50 = samples_ns[n / 2] as f64 / 1e6;
        let p99_idx = ((n - 1) * 99) / 100;
        let p99 = samples_ns[p99_idx] as f64 / 1e6;
        (min, p50, p99)
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let mut mx = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x - y).abs();
            if d > mx {
                mx = d;
            }
        }
        mx
    }

    #[test]
    fn test_block_layout_and_f16_roundtrip() {
        assert_eq!(std::mem::size_of::<BlockQ8_0>(), Q8_0_BLOCK_BYTES);
        assert_eq!(Q8_0_BLOCK_BYTES, 34);
        assert_eq!(Q8_0_BLOCK_SIZE, 32);

        // Zero, signed zero, exact powers of 2, subnormals, overflow, NaN.
        assert_eq!(f16_to_f32(f32_to_f16(0.0)).to_bits(), 0.0f32.to_bits());
        assert_eq!(
            f16_to_f32(f32_to_f16(-0.0)).to_bits(),
            (-0.0f32).to_bits()
        );
        assert_eq!(f16_to_f32(f32_to_f16(1.0)), 1.0);
        assert_eq!(f16_to_f32(f32_to_f16(-3.5)), -3.5);
        assert_eq!(f16_to_f32(f32_to_f16(65504.0)), 65504.0);
        assert!(f16_to_f32(f32_to_f16(100_000.0)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        // Smallest positive f16 subnormal is 2^-24.
        let sub = 2.0f32.powi(-24);
        assert_eq!(f32_to_f16(sub), 0x0001);
        assert_eq!(f16_to_f32(0x0001), sub);
        // Round-to-nearest-even halfway to smallest normal.
        assert_eq!(f32_to_f16(2.0f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16(2.0f32.powi(-25) * 1.01), 0x0001);
        // Exhaustive check of all 65,536 binary16 encodings round-tripping via f32.
        for h in 0..=u16::MAX {
            let f = f16_to_f32(h);
            let h2 = f32_to_f16(f);
            if f.is_nan() {
                assert!(f16_to_f32(h2).is_nan());
            } else {
                assert_eq!(h, h2, "f16 roundtrip mismatch for 0x{h:04x} (f={f})");
            }
        }
    }

    #[test]
    fn test_quantize_edge_cases_and_tail_padding() {
        // Non-multiple-of-32 tail (45 floats -> 2 blocks, tail padded with zeros).
        let mut src = Vec::with_capacity(45);
        for i in 0..45 {
            src.push(((i as f32) - 22.0) * 0.1);
        }
        let blocks = quantize_f32_to_q8_0(&src).unwrap();
        assert_eq!(blocks.len(), 2);
        let deq = dequantize_q8_0_to_f32(&blocks, src.len());
        assert_eq!(deq.len(), 45);
        assert!(max_abs_diff(&src, &deq) < 0.02);
        // Verify padded elements are exact 0.
        let deq_full = dequantize_q8_0_to_f32(&blocks, 64);
        for &v in &deq_full[45..] {
            assert_eq!(v, 0.0);
        }

        // All zeros.
        let z = quantize_f32_to_q8_0(&[0.0; 17]).unwrap();
        assert_eq!(z.len(), 1);
        assert_eq!(z[0], BlockQ8_0::ZERO);

        // Reject NaN / Inf / overflow.
        assert!(quantize_f32_to_q8_0(&[1.0, f32::NAN, 0.0]).is_err());
        assert!(quantize_f32_to_q8_0(&[1.0, f32::INFINITY, 0.0]).is_err());
        assert!(quantize_f32_to_q8_0(&[1.0, f32::NEG_INFINITY, 0.0]).is_err());
        assert!(quantize_f32_to_q8_0(&[1e10]).is_err());

        // Raw block byte round-trip + bad length rejection.
        let raw = blocks_to_bytes(&blocks);
        assert_eq!(raw.len(), blocks.len() * Q8_0_BLOCK_BYTES);
        assert_eq!(blocks_from_bytes(&raw).unwrap(), blocks);
        assert!(blocks_from_bytes(&raw[..raw.len() - 1]).is_err());
    }

    #[test]
    fn test_serializer_roundtrip_and_corruption_detection() {
        let mut rng = Rng::new(0x5eed_cafe_1234_5678);
        let m = 13;
        let k = 75; // intentionally non-multiple of 32
        let w: Vec<f32> = (0..m * k).map(|_| rng.next_normal(0.5)).collect();
        let b: Vec<f32> = (0..m).map(|_| rng.next_normal(0.25)).collect();
        let layer = Q8_0Linear::from_f32(&w, m, k, Some(b)).unwrap();

        let bytes = layer.to_bytes();
        let decoded = Q8_0Linear::from_bytes(&bytes).unwrap();
        assert_eq!(layer, decoded);

        // Flip one byte in payload -> CRC32 must catch it.
        let mut bad = bytes.clone();
        bad[Q8_0_HEADER_BYTES + 5] ^= 0x01;
        assert!(Q8_0Linear::from_bytes(&bad).is_err());

        // Truncate -> must fail.
        assert!(Q8_0Linear::from_bytes(&bytes[..bytes.len() - 1]).is_err());

        // Corrupt magic -> must fail (recomputing CRC not needed, header check also rejects).
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(Q8_0Linear::from_bytes(&bad_magic).is_err());

        // Bias-free variant.
        let no_bias = Q8_0Linear::from_f32(&w, m, k, None).unwrap();
        let nb_bytes = no_bias.to_bytes();
        assert_eq!(Q8_0Linear::from_bytes(&nb_bytes).unwrap(), no_bias);
    }

    #[test]
    fn test_simd_matches_scalar_exact() {
        let mut rng = Rng::new(0xc0de_babe_0001_0002);
        let n_blocks = 129; // exercises 4-block unroll AND tail loop
        let a_f: Vec<f32> = (0..n_blocks * Q8_0_BLOCK_SIZE)
            .map(|_| rng.next_normal(1.5))
            .collect();
        let b_f: Vec<f32> = (0..n_blocks * Q8_0_BLOCK_SIZE)
            .map(|_| rng.next_normal(1.5))
            .collect();
        let a = quantize_f32_to_q8_0(&a_f).unwrap();
        let b = quantize_f32_to_q8_0(&b_f).unwrap();

        let ref_dot = dot_q8_0_q8_0_scalar(&a, &b);
        let disp_dot = dot_q8_0_q8_0(&a, &b);
        assert!(
            (disp_dot - ref_dot).abs() < 1e-4,
            "dispatched={disp_dot} vs scalar={ref_dot}"
        );
        assert_eq!(disp_dot.to_bits(), ref_dot.to_bits());

        #[cfg(target_arch = "aarch64")]
        {
            for i in 0..n_blocks {
                let s_i = dot_block_i32_scalar(&a[i], &b[i]);
                let n_i = unsafe { dot_block_i32_neon(&a[i], &b[i]) };
                assert_eq!(s_i, n_i, "neon int32 mismatch at block {i}");
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    let d_i = unsafe { dot_block_i32_dotprod(&a[i], &b[i]) };
                    assert_eq!(s_i, d_i, "dotprod int32 mismatch at block {i}");
                }
            }
            let neon_dot = unsafe { dot_q8_0_q8_0_neon(&a, &b) };
            assert_eq!(neon_dot.to_bits(), ref_dot.to_bits());
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                let sdot_dot = unsafe { dot_q8_0_q8_0_dotprod(&a, &b) };
                assert_eq!(sdot_dot.to_bits(), ref_dot.to_bits());
            }
        }
    }

    #[test]
    fn test_q8_0_accuracy_and_bench() {
        let backend = active_backend_name();
        println!("=== Q8_0 Falsification Micro-Benchmark (backend={backend}) ===");
        println!(
            "Host note: single-threaded NEON integer sdot (3.76x smaller weights than f32); \
             Apple M-series AMX cblas_sgemm is not linked here (strictly zero-dep std-only) \
             and has higher raw batched f32 GEMM peak throughput, while Q8_0 sdot targets \
             bandwidth-bound decode/streaming and compact storage."
        );

        let configs: &[(&str, usize, usize, usize, f32)] = &[
            ("square_512x512", 512, 512, 64, 1.0),
            ("SPKFLOW1_ff_768x256", 768, 256, 64, 1.0),
        ];

        for &(label, m, k, t_frames, w_std) in configs {
            let mut rng = Rng::new(0x1337_5170_u64 ^ ((m as u64) << 16) ^ (k as u64));
            let weights: Vec<f32> = (0..m * k).map(|_| rng.next_normal(w_std)).collect();
            let bias: Vec<f32> = (0..m).map(|_| rng.next_normal(0.1)).collect();
            let input: Vec<f32> = (0..t_frames * k).map(|_| rng.next_normal(1.0)).collect();

            let q_layer = Q8_0Linear::from_f32(&weights, m, k, Some(bias.clone())).unwrap();
            let w_deq = q_layer.dequantize_weights();

            let w_snr = snr_db(&weights, &w_deq).unwrap();
            let w_max_err = max_abs_diff(&weights, &w_deq);
            let ratio_f32 = q_layer.compression_ratio_vs_f32();
            let ratio_f16 = q_layer.compression_ratio_vs_f16();

            assert!(
                w_snr >= 38.0,
                "{label} weight SNR {w_snr:.2} dB < 38.0 dB"
            );
            assert!(
                w_max_err < 0.05,
                "{label} weight max_abs_diff {w_max_err:.5} >= 0.05"
            );
            assert!((ratio_f32 - (4.0 / 1.0625)).abs() < 1e-4);
            assert!((ratio_f16 - (2.0 / 1.0625)).abs() < 1e-4);

            // Forward pass accuracy vs f32 scalar reference.
            let mut y_f32 = vec![0.0f32; t_frames * m];
            let mut y_q8 = vec![0.0f32; t_frames * m];
            f32_linear_scalar(&weights, Some(&bias), &input, t_frames, m, k, &mut y_f32);
            q_layer
                .forward_frame_major_into(&input, t_frames, &mut y_q8)
                .unwrap();

            let y_snr = snr_db(&y_f32, &y_q8).unwrap();
            assert!(
                y_snr >= 38.0,
                "{label} matmul output SNR {y_snr:.2} dB < 38.0 dB"
            );

            // Verify forward_frame_major_into matches scalar Q8_0 dot product exactly (< 1e-4).
            let mut max_simd_diff = 0.0f32;
            let bpr = q_layer.blocks_per_row;
            let mut xb = vec![BlockQ8_0::ZERO; bpr];
            for t in 0..t_frames {
                quantize_row_q8_0(&input[t * k..(t + 1) * k], &mut xb).unwrap();
                for r in 0..m {
                    let s = dot_q8_0_q8_0_scalar(&q_layer.blocks[r * bpr..(r + 1) * bpr], &xb)
                        + bias[r];
                    let d = (y_q8[t * m + r] - s).abs();
                    if d > max_simd_diff {
                        max_simd_diff = d;
                    }
                }
            }
            assert!(
                max_simd_diff < 1e-4,
                "{label} dotprod vs scalar max_diff {max_simd_diff:.6} >= 1e-4"
            );

            // Round-trip serialization check on real matrix size.
            let blob = q_layer.to_bytes();
            let decoded = Q8_0Linear::from_bytes(&blob).unwrap();
            assert_eq!(decoded.weight_bytes(), q_layer.weight_bytes());

            // Timed micro-benchmark (black_box, 5 warmup, 40 timed iterations).
            let warmup = 5usize;
            let iters = 40usize;
            let mut q8_ns = Vec::with_capacity(iters);
            let mut f32_ns = Vec::with_capacity(iters);

            for _ in 0..warmup {
                q_layer
                    .forward_frame_major_into(black_box(&input), t_frames, black_box(&mut y_q8))
                    .unwrap();
                f32_linear_scalar(
                    black_box(&weights),
                    Some(black_box(&bias)),
                    black_box(&input),
                    t_frames,
                    m,
                    k,
                    black_box(&mut y_f32),
                );
            }

            for _ in 0..iters {
                let t0 = Instant::now();
                q_layer
                    .forward_frame_major_into(black_box(&input), t_frames, black_box(&mut y_q8))
                    .unwrap();
                q8_ns.push(t0.elapsed().as_nanos());

                let t1 = Instant::now();
                f32_linear_scalar(
                    black_box(&weights),
                    Some(black_box(&bias)),
                    black_box(&input),
                    t_frames,
                    m,
                    k,
                    black_box(&mut y_f32),
                );
                f32_ns.push(t1.elapsed().as_nanos());
            }

            let (qmin, qp50, qp99) = percentile_ms(&mut q8_ns);
            let (fmin, fp50, fp99) = percentile_ms(&mut f32_ns);

            println!(
                "[{label}] shape=[{m}x{k}] t={t_frames} | w_bytes={}B (f32={}B, {ratio_f32:.2}x | f16={}B, {ratio_f16:.2}x) | \
                 w_SNR={w_snr:.2} dB max_diff={w_max_err:.5} | matmul_SNR={y_snr:.2} dB simd_diff={max_simd_diff:.2e}",
                q_layer.weight_bytes(),
                q_layer.f32_weight_bytes(),
                q_layer.f16_weight_bytes(),
            );
            println!(
                "  Q8_0 {backend}: min={qmin:.3} ms  p50={qp50:.3} ms  p99={qp99:.3} ms | \
                 f32 scalar: min={fmin:.3} ms  p50={fp50:.3} ms  p99={fp99:.3} ms | speedup(p50)={:.2}x",
                fp50 / qp50
            );
        }
    }
}
