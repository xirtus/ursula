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

/// Read a little-endian `u32` from `data` at `*cursor` and advance `*cursor`.
pub fn read_u32(data: &[u8], cursor: &mut usize) -> Result<u32, String> {
    if *cursor + 4 > data.len() {
        return Err(format!(
            "unexpected EOF reading u32 at offset {} (len {})",
            *cursor,
            data.len()
        ));
    }
    let b: [u8; 4] = data[*cursor..*cursor + 4].try_into().unwrap();
    *cursor += 4;
    Ok(u32::from_le_bytes(b))
}

/// Read `count` little-endian `f16` values from `data` and decode to `Vec<f32>`.
pub fn read_f16_vec(data: &[u8], cursor: &mut usize, count: usize) -> Result<Vec<f32>, String> {
    let nbytes = count
        .checked_mul(2)
        .ok_or_else(|| "f16 byte count overflow".to_string())?;
    if *cursor + nbytes > data.len() {
        return Err(format!(
            "unexpected EOF reading {} f16 values ({} bytes) at offset {} (len {})",
            count,
            nbytes,
            *cursor,
            data.len()
        ));
    }
    let mut out = Vec::with_capacity(count);
    let slice = &data[*cursor..*cursor + nbytes];
    for chunk in slice.chunks_exact(2) {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        out.push(f16_to_f32(bits));
    }
    *cursor += nbytes;
    Ok(out)
}

/// Read `count` little-endian `f32` values from `data`.
pub fn read_f32_vec(data: &[u8], cursor: &mut usize, count: usize) -> Result<Vec<f32>, String> {
    let nbytes = count
        .checked_mul(4)
        .ok_or_else(|| "f32 byte count overflow".to_string())?;
    if *cursor + nbytes > data.len() {
        return Err(format!(
            "unexpected EOF reading {} f32 values ({} bytes) at offset {} (len {})",
            count,
            nbytes,
            *cursor,
            data.len()
        ));
    }
    let mut out = Vec::with_capacity(count);
    let slice = &data[*cursor..*cursor + nbytes];
    for chunk in slice.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    *cursor += nbytes;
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
