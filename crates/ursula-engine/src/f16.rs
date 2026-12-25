//! Exact IEEE-754 binary16 (half-precision) <-> binary32 (f32) conversion in pure Rust,
//! plus little-endian binary reader/writer helpers for VOXFLOW1 and VOXNSF01 weights.

/// Convert an IEEE-754 binary16 bit pattern (`u16`) to `f32`.
/// Handles normal numbers, subnormals, signed zeros, infinities, and NaNs exactly.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            // Signed zero (+0.0 / -0.0)
            return f32::from_bits(sign);
        }
        // Subnormal binary16: (-1)^s * mant * 2^-24
        let mut m = mant;
        let mut e: u32 = 127 - 14; // 113
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }

    if exp == 0x1F {
        if mant == 0 {
            // Signed infinity
            return f32::from_bits(sign | (0xFF << 23));
        }
        // Quiet NaN preserving payload
        return f32::from_bits(sign | (0xFF << 23) | 0x0040_0000 | (mant << 13));
    }

    // Normal number
    let f32_exp = exp + (127 - 15);
    f32::from_bits(sign | (f32_exp << 23) | (mant << 13))
}

/// Convert an `f32` to IEEE-754 binary16 bit pattern (`u16`) using round-to-nearest-even.
/// Handles normal numbers, subnormals, signed zeros, infinities, and NaNs accurately.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00; // Inf
        }
        // Quiet NaN (ensure non-zero mantissa)
        let payload = ((mant >> 13) as u16) | 0x0200;
        return sign | 0x7C00 | payload;
    }

    if exp == 0 {
        // f32 zero or f32 subnormal (far smaller than f16 min subnormal 2^-24)
        return sign;
    }

    let unbiased = exp - 127;

    if unbiased > 15 {
        // Overflow to signed infinity
        return sign | 0x7C00;
    }

    if unbiased >= -14 {
        // Normal f16 range
        let mut h_exp = (unbiased + 15) as u32;
        let mut half_mant = mant >> 13;
        let round_bit = mant & 0x1000;
        let sticky = mant & 0x0FFF;

        if round_bit != 0 && (sticky != 0 || (half_mant & 1) != 0) {
            half_mant += 1;
            if half_mant == 0x0400 {
                half_mant = 0;
                h_exp += 1;
                if h_exp >= 31 {
                    return sign | 0x7C00;
                }
            }
        }
        return sign | ((h_exp as u16) << 10) | (half_mant as u16);
    }

    if unbiased >= -25 {
        // Subnormal f16 range (or rounds up to smallest normal / down to zero)
        let sig = mant | 0x0080_0000; // 24-bit significand with implicit leading 1
        let shift = (-1 - unbiased) as u32; // in [14, 24]
        let mut half_mant = sig >> shift;
        let rem = sig & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);

        if rem > halfway || (rem == halfway && (half_mant & 1) != 0) {
            half_mant += 1;
        }
        // Note: if half_mant == 0x0400, that bit pattern naturally encodes exp=1, mant=0 (smallest normal)
        return sign | (half_mant as u16);
    }

    // Underflow to signed zero
    sign
}

use std::sync::OnceLock;

/// Zero-copy read-only view over little-endian IEEE-754 binary16 bytes.
///
/// Works for any byte alignment and exposes `as_aligned_u16()` when the backing
/// slice is 2-byte aligned on little-endian targets.
#[derive(Clone, Copy, Debug)]
pub struct F16BytesView<'a> {
    bytes: &'a [u8],
    len: usize,
}

impl<'a> F16BytesView<'a> {
    /// Wrap a byte slice containing little-endian binary16 values.
    /// Returns an error if `bytes.len()` is odd.
    pub fn new(bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.len() % 2 != 0 {
            return Err(format!(
                "f16 byte view requires even length, got {} bytes",
                bytes.len()
            ));
        }
        Ok(Self {
            bytes,
            len: bytes.len() / 2,
        })
    }

    /// Borrow `count` little-endian `f16` values from `data` at `*cursor` without copying
    /// and advance `*cursor`.
    pub fn read_from(data: &'a [u8], cursor: &mut usize, count: usize) -> Result<Self, String> {
        let nbytes = count
            .checked_mul(2)
            .ok_or_else(|| "f16 byte count overflow".to_string())?;
        let end = cursor
            .checked_add(nbytes)
            .ok_or_else(|| "f16 cursor overflow".to_string())?;
        if end > data.len() {
            return Err(format!(
                "unexpected EOF reading {} f16 values ({} bytes) at offset {} (len {})",
                count,
                nbytes,
                *cursor,
                data.len()
            ));
        }
        let bytes = &data[*cursor..end];
        *cursor = end;
        Ok(Self { bytes, len: count })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Return a zero-copy `&[u16]` slice when on a little-endian target and properly aligned.
    #[cfg(target_endian = "little")]
    #[inline]
    pub fn as_aligned_u16(&self) -> Option<&'a [u16]> {
        let ptr = self.bytes.as_ptr();
        if (ptr as usize) % core::mem::align_of::<u16>() != 0 {
            return None;
        }
        // SAFETY: Alignment to `align_of::<u16>()` (2 bytes) was just verified,
        // `self.bytes` is valid for reads of `self.len * 2` initialized bytes for `'a`,
        // no mutable aliasing exists, `u16` has no invalid bit patterns, and target
        // endianness is little-endian.
        unsafe { Some(core::slice::from_raw_parts(ptr as *const u16, self.len)) }
    }

    #[cfg(not(target_endian = "little"))]
    #[inline]
    pub fn as_aligned_u16(&self) -> Option<&'a [u16]> {
        None
    }

    #[inline]
    pub fn get_u16(&self, idx: usize) -> u16 {
        let off = idx * 2;
        u16::from_le_bytes([self.bytes[off], self.bytes[off + 1]])
    }

    #[inline]
    pub fn get_f32(&self, idx: usize) -> f32 {
        f16_to_f32(self.get_u16(idx))
    }

    pub fn decode_into(&self, dst: &mut [f32]) -> Result<(), String> {
        decode_f16_le_bytes_into(self.bytes, dst)
    }

    pub fn decode_to_vec(&self) -> Vec<f32> {
        let mut out: Vec<f32> = Vec::with_capacity(self.len);
        // SAFETY: `decode_f16_le_bytes_uninit` writes every element in `0..self.len`
        // before returning, and `self.bytes.len() == self.len * 2`.
        unsafe {
            decode_f16_le_bytes_uninit(self.bytes, out.as_mut_ptr(), self.len);
            out.set_len(self.len);
        }
        out
    }
}

/// Lazily initialized 256 KiB exact IEEE-754 binary16 -> binary32 lookup table (heap-allocated
/// to keep stack usage tiny on worker threads).
#[inline]
fn f16_lut() -> &'static [f32; 65536] {
    static LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut v = Vec::with_capacity(65536);
        for bits in 0..=u16::MAX {
            v.push(f16_to_f32(bits));
        }
        v.into_boxed_slice()
            .try_into()
            .expect("exact 65536-entry f16 LUT")
    })
}

/// Fast portable binary16 -> `f32` conversion backed by a lazily initialized 256 KiB LUT.
/// Bit-exact with [`f16_to_f32`] for all 65,536 IEEE-754 binary16 bit patterns.
#[inline]
pub fn f16_to_f32_lut(bits: u16) -> f32 {
    f16_lut()[bits as usize]
}

/// Hardware AArch64 `fcvtl`/`fcvtl2` bulk little-endian binary16 -> `f32` decoder.
///
/// # Safety
/// - Caller must verify `std::arch::is_aarch64_feature_detected!("fp16")`.
/// - `src` must be valid for reads of `count * 2` initialized bytes.
/// - `dst` must be valid for writes of `count` `f32` elements and must not overlap `src`.
/// - `dst` must be at least 4-byte aligned (`f32` alignment); on AArch64 Normal memory,
///   `ldr q` / `stp q` support unaligned addresses natively without faulting.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "fp16")]
unsafe fn decode_f16_neon_fcvtl_raw(src: *const u8, dst: *mut f32, count: usize) {
    use std::arch::asm;
    let mut i = 0usize;
    while i + 16 <= count {
        // SAFETY: `i + 16 <= count` ensures `src.add(i * 2)` covers 32 readable bytes
        // and `dst.add(i)` covers 16 writable `f32` slots (64 bytes), non-overlapping.
        // Target is little-endian aarch64 with FEAT_FP16 verified by caller.
        unsafe {
            asm!(
                "ldr {q0:q}, [{src}]",
                "ldr {q1:q}, [{src}, #16]",
                "fcvtl  {a0:v}.4s, {q0:v}.4h",
                "fcvtl2 {a1:v}.4s, {q0:v}.8h",
                "fcvtl  {a2:v}.4s, {q1:v}.4h",
                "fcvtl2 {a3:v}.4s, {q1:v}.8h",
                "stp {a0:q}, {a1:q}, [{dst}]",
                "stp {a2:q}, {a3:q}, [{dst}, #32]",
                src = in(reg) src.add(i * 2),
                dst = in(reg) dst.add(i),
                q0 = lateout(vreg) _,
                q1 = lateout(vreg) _,
                a0 = lateout(vreg) _,
                a1 = lateout(vreg) _,
                a2 = lateout(vreg) _,
                a3 = lateout(vreg) _,
                options(nostack, preserves_flags),
            );
        }
        i += 16;
    }
    while i + 8 <= count {
        // SAFETY: `i + 8 <= count` ensures 16 readable bytes at `src.add(i * 2)`
        // and 8 writable `f32` slots (32 bytes) at `dst.add(i)`.
        unsafe {
            asm!(
                "ldr {q0:q}, [{src}]",
                "fcvtl  {a0:v}.4s, {q0:v}.4h",
                "fcvtl2 {a1:v}.4s, {q0:v}.8h",
                "stp {a0:q}, {a1:q}, [{dst}]",
                src = in(reg) src.add(i * 2),
                dst = in(reg) dst.add(i),
                q0 = lateout(vreg) _,
                a0 = lateout(vreg) _,
                a1 = lateout(vreg) _,
                options(nostack, preserves_flags),
            );
        }
        i += 8;
    }
    // Tail of 0..7 values avoids touching the 256 KiB LUT on FEAT_FP16 hosts.
    while i < count {
        // SAFETY: `i < count` ensures `2 * i + 1 < count * 2` and `i < count`.
        unsafe {
            let bits = u16::from_le_bytes([*src.add(2 * i), *src.add(2 * i + 1)]);
            dst.add(i).write(f16_to_f32(bits));
        }
        i += 1;
    }
}

/// Decode `count` little-endian binary16 values from `src` directly into uninitialized `dst`.
///
/// # Safety
/// - `src.len()` must be at least `count.checked_mul(2).unwrap()`.
/// - `dst` must be properly aligned for `f32`, non-overlapping with `src`, and valid for
///   writes of `count` `f32` elements. Upon return, all `count` slots are initialized.
unsafe fn decode_f16_le_bytes_uninit(src: &[u8], dst: *mut f32, count: usize) {
    debug_assert!(src.len() / 2 >= count);
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if count >= 8 && std::arch::is_aarch64_feature_detected!("fp16") {
        // SAFETY: Runtime check verified FEAT_FP16; caller guarantees `src` holds `count * 2`
        // readable bytes and `dst` holds `count` aligned writable non-overlapping `f32` slots.
        unsafe {
            decode_f16_neon_fcvtl_raw(src.as_ptr(), dst, count);
        }
        return;
    }

    if count >= 16 {
        let lut = f16_lut();
        let lp = lut.as_ptr();
        let sp = src.as_ptr();
        for i in 0..count {
            // SAFETY: `i < count` ensures `2 * i + 1 < src.len()`; `bits` is in `0..=65535`,
            // which is always in bounds for the 65,536-entry `lut`; `dst.add(i)` is in bounds.
            unsafe {
                let bits = u16::from_le_bytes([*sp.add(2 * i), *sp.add(2 * i + 1)]);
                dst.add(i).write(*lp.add(bits as usize));
            }
        }
    } else {
        for i in 0..count {
            let bits = u16::from_le_bytes([src[2 * i], src[2 * i + 1]]);
            // SAFETY: `i < count` ensures `dst.add(i)` is in bounds and properly aligned.
            unsafe {
                dst.add(i).write(f16_to_f32(bits));
            }
        }
    }
}

/// Bulk-decode little-endian IEEE-754 binary16 bytes in `src` into `dst`.
/// Uses AArch64 `fcvtl` when `FEAT_FP16` is available and a 256 KiB LUT fallback otherwise.
pub fn decode_f16_le_bytes_into(src: &[u8], dst: &mut [f32]) -> Result<(), String> {
    let nbytes = dst
        .len()
        .checked_mul(2)
        .ok_or_else(|| "f16 byte count overflow".to_string())?;
    if src.len() != nbytes {
        return Err(format!(
            "f16 decode length mismatch: got {} bytes for {} f32 outputs (expected {})",
            src.len(),
            dst.len(),
            nbytes
        ));
    }
    let count = dst.len();
    if count == 0 {
        return Ok(());
    }
    // SAFETY: `src.len() == count * 2` was checked, `dst` is a valid aligned `&mut [f32]`
    // of length `count`, and Rust's borrow rules guarantee `src` and `dst` do not overlap.
    unsafe {
        decode_f16_le_bytes_uninit(src, dst.as_mut_ptr(), count);
    }
    Ok(())
}

/// Bulk-decode a `u16` slice of IEEE-754 binary16 bit patterns into `dst`.
pub fn decode_f16_u16_into(src: &[u16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len(), "f16 u16 decode length mismatch");
    let count = src.len();
    if count == 0 {
        return;
    }
    #[cfg(target_endian = "little")]
    {
        let byte_len = core::mem::size_of_val(src);
        // SAFETY: Little-endian `u16` slice of length `count` has exact `[u8; 2]` layout
        // matching `byte_len == count * 2` initialized little-endian bytes for the duration of this call.
        let bytes = unsafe { core::slice::from_raw_parts(src.as_ptr() as *const u8, byte_len) };
        // SAFETY: `bytes.len() == count * 2`, `dst` is a valid non-overlapping `&mut [f32]`.
        unsafe {
            decode_f16_le_bytes_uninit(bytes, dst.as_mut_ptr(), count);
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        let lut = f16_lut();
        for (&bits, out) in src.iter().zip(dst.iter_mut()) {
            *out = lut[bits as usize];
        }
    }
}

/// Read a little-endian `u32` from `data` at `*cursor` and advance `*cursor`.
pub fn read_u32(data: &[u8], cursor: &mut usize) -> Result<u32, String> {
    let end = cursor
        .checked_add(4)
        .ok_or_else(|| "u32 cursor overflow".to_string())?;
    if end > data.len() {
        return Err(format!(
            "unexpected EOF reading u32 at offset {} (len {})",
            *cursor,
            data.len()
        ));
    }
    let b: [u8; 4] = data[*cursor..end]
        .try_into()
        .map_err(|_| "u32 slice conversion failed".to_string())?;
    *cursor = end;
    Ok(u32::from_le_bytes(b))
}

/// Read `count` little-endian `f16` bit patterns as an aligned `Vec<u16>`.
pub fn read_f16_u16_vec(data: &[u8], cursor: &mut usize, count: usize) -> Result<Vec<u16>, String> {
    let view = F16BytesView::read_from(data, cursor, count)?;
    let mut out = Vec::with_capacity(count);
    if count == 0 {
        return Ok(out);
    }
    #[cfg(target_endian = "little")]
    {
        let byte_len = view.as_bytes().len();
        // SAFETY: `byte_len == count * 2`, `out` has capacity for `count`
        // `u16` values (`byte_len` bytes), buffers are disjoint, and all bit patterns are valid `u16`.
        unsafe {
            core::ptr::copy_nonoverlapping(
                view.as_bytes().as_ptr(),
                out.as_mut_ptr() as *mut u8,
                byte_len,
            );
            out.set_len(count);
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for chunk in view.as_bytes().chunks_exact(2) {
            out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
    }
    Ok(out)
}

/// Read `count` little-endian `f16` values from `data` and decode to `Vec<f32>`.
/// Uses AArch64 `fcvtl` when `FEAT_FP16` is available and a 256 KiB LUT fallback otherwise.
pub fn read_f16_vec(data: &[u8], cursor: &mut usize, count: usize) -> Result<Vec<f32>, String> {
    let view = F16BytesView::read_from(data, cursor, count)?;
    Ok(view.decode_to_vec())
}

/// Read `count` little-endian `f32` values from `data`.
pub fn read_f32_vec(data: &[u8], cursor: &mut usize, count: usize) -> Result<Vec<f32>, String> {
    let nbytes = count
        .checked_mul(4)
        .ok_or_else(|| "f32 byte count overflow".to_string())?;
    let end = cursor
        .checked_add(nbytes)
        .ok_or_else(|| "f32 cursor overflow".to_string())?;
    if end > data.len() {
        return Err(format!(
            "unexpected EOF reading {} f32 values ({} bytes) at offset {} (len {})",
            count,
            nbytes,
            *cursor,
            data.len()
        ));
    }
    let slice = &data[*cursor..end];
    let mut out = Vec::with_capacity(count);
    if count > 0 {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `slice.len() == nbytes == count * 4`, `out` has capacity for `count`
            // `f32` values (`nbytes` bytes), buffers are disjoint, and every 32-bit pattern is a valid `f32`.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    slice.as_ptr(),
                    out.as_mut_ptr() as *mut u8,
                    nbytes,
                );
                out.set_len(count);
            }
        }
        #[cfg(not(target_endian = "little"))]
        {
            for chunk in slice.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
    }
    *cursor = end;
    Ok(out)
}

/// Append `f32` slice encoded as little-endian IEEE-754 `f16` into `out`.
pub fn write_f16_slice(out: &mut Vec<u8>, vals: &[f32]) {
    out.reserve(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
}

/// Append `f32` slice as little-endian IEEE-754 `f32` into `out`.
pub fn write_f32_slice(out: &mut Vec<u8>, vals: &[f32]) {
    out.reserve(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f16_bulk_decode_exhaustive_bit_exact() {
        let all_u16: Vec<u16> = (0..=u16::MAX).collect();
        let mut all_bytes = Vec::with_capacity(all_u16.len() * 2);
        for &bits in &all_u16 {
            all_bytes.extend_from_slice(&bits.to_le_bytes());
        }

        // Verify LUT matches scalar bit-for-bit across all 65,536 encodings (including subnormals & NaNs).
        for &bits in &all_u16 {
            assert_eq!(
                f16_to_f32_lut(bits).to_bits(),
                f16_to_f32(bits).to_bits(),
                "LUT mismatch at 0x{:04X}",
                bits
            );
        }

        // Verify bulk decoder (NEON fcvtl when FEAT_FP16 present, LUT otherwise) across all 65,536 patterns.
        // Also test unaligned byte offset (+1) and odd tail lengths.
        let mut decoded = vec![0.0f32; all_u16.len()];
        decode_f16_le_bytes_into(&all_bytes, &mut decoded).expect("bulk decode failed");
        for (idx, &bits) in all_u16.iter().enumerate() {
            let expected = f16_to_f32(bits).to_bits();
            let got = decoded[idx].to_bits();
            if f16_to_f32(bits).is_nan() {
                assert!(
                    decoded[idx].is_nan(),
                    "bulk decode NaN lost at 0x{:04X}: got 0x{:08X}",
                    bits,
                    got
                );
                assert_eq!(
                    got, expected,
                    "bulk decode NaN payload mismatch at 0x{:04X}: expected 0x{:08X}, got 0x{:08X}",
                    bits, expected, got
                );
            } else {
                assert_eq!(
                    got, expected,
                    "bulk decode mismatch at 0x{:04X}: expected 0x{:08X}, got 0x{:08X}",
                    bits, expected, got
                );
            }
        }

        // Unaligned byte view + odd tail lengths (0, 1, 7, 8, 9, 15, 16, 17, 31)
        let mut padded = vec![0xABu8];
        padded.extend_from_slice(&all_bytes);
        for &n in &[0usize, 1, 7, 8, 9, 15, 16, 17, 31] {
            let mut cur = 1usize;
            let view = F16BytesView::read_from(&padded, &mut cur, n).expect("view read failed");
            assert_eq!(cur, 1 + n * 2);
            #[cfg(target_endian = "little")]
            assert!(view.as_aligned_u16().is_none());
            let got = view.decode_to_vec();
            assert_eq!(got.len(), n);
            for i in 0..n {
                assert_eq!(got[i].to_bits(), f16_to_f32(all_u16[i]).to_bits());
            }
        }

        // Aligned u16 view + read_f16_u16_vec + overflow/EOF guards
        let mut cur = 0usize;
        let view_aligned = F16BytesView::read_from(&all_bytes, &mut cur, 33).expect("aligned view");
        #[cfg(target_endian = "little")]
        assert_eq!(view_aligned.as_aligned_u16().unwrap().len(), 33);
        let mut cur_u = 0usize;
        let u16s = read_f16_u16_vec(&all_bytes, &mut cur_u, 33).expect("u16 vec read");
        assert_eq!(&u16s[..], &all_u16[..33]);
        let mut dst_u = vec![0.0f32; 33];
        decode_f16_u16_into(&u16s, &mut dst_u);
        for i in 0..33 {
            assert_eq!(dst_u[i].to_bits(), f16_to_f32(all_u16[i]).to_bits());
        }
        let mut overflow_cur = usize::MAX - 2;
        assert!(read_f16_vec(&all_bytes, &mut overflow_cur, 2).is_err());
        assert!(read_f32_vec(&all_bytes, &mut overflow_cur, 1).is_err());
        assert!(read_u32(&all_bytes, &mut overflow_cur).is_err());
    }
}
