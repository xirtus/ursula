//! `SPKFLOW1` (`SpeechFlow128Conformer`) zero-dependency pure-Rust binary contract,
//! loader, and core Rectified Flow Matching building blocks.
//!
//! Strictly `0` external crates and self-contained (`std` only) so it compiles and
//! verifies standalone with `rustc --edition 2021 --test` as well as inside
//! `ursula-engine`.
//!
//! # Binary Contract (`SPKFLOW1`)
//!
//! - Exact 56-byte little-endian header (`<8s12I`):
//!   - `[0..8]`   magic = `b"SPKFLOW1"`
//!   - `[8..56]`  12 `u32` LE fields:
//!     `[vocab_size, n_stress, speaker_dim, d_model, n_heads, ff_dim,
//!       conv_k, n_layers, n_mels, sample_rate, hop_length, flags]` (`flags == 0`)
//! - Locked architecture constants (not stored in header):
//!   - `t_emb_dim = 32`, `ph_dim = 32`, `st_dim = 8`, `spk_proj_dim = 64`
//!   - `rope_theta = 10000.0`, `ln_eps = 1e-5`
//!   - `in_dim = n_mels + 32 + 32 + 8 + 64 + 3 = n_mels + 139`
//! - Ordered payload tensors (`16 + 22 * n_layers`, row-major C-contiguous):
//!   1. `mel_mean [n_mels]` (`f32`), `mel_std [n_mels]` (`f32`),
//!      `energy_mean [1]` (`f32`), `energy_std [1]` (`f32`)
//!   2. `phoneme_emb.weight [vocab_size, 32]` (`f16`)
//!   3. `stress_emb.weight [n_stress, 8]` (`f16`)
//!   4. `speaker_proj.weight [64, speaker_dim]` (`f16`),
//!      `speaker_proj.bias [64]` (`f32`)
//!   5. `in_proj.weight [d_model, n_mels + 139]` (`f16`),
//!      `in_proj.bias [d_model]` (`f32`),
//!      `in_norm.weight [d_model]` (`f32`), `in_norm.bias [d_model]` (`f32`)
//!   6. `n_layers` x `ConformerBlock` (`FlowConformerBlock`, 22 tensors each):
//!      - `attn_norm` (`w`, `b`: `f32`)
//!      - `qkv_proj` (`w`: `f16`, `b`: `f32`)
//!      - `out_proj` (`w`: `f16`, `b`: `f32`)
//!      - `conv_norm` (`w`, `b`: `f32`)
//!      - `conv_pw1` (`w`: `f16`, `b`: `f32`)
//!      - `conv_dw` (`w [d_model, 1, conv_k]`: `f16`, `b`: `f32`)
//!      - `conv_ln` (`w`, `b`: `f32`)
//!      - `conv_pw2` (`w`: `f16`, `b`: `f32`)
//!      - `ffn_norm` (`w`, `b`: `f32`)
//!      - `ffn_w1` (`w`: `f16`, `b`: `f32`)
//!      - `ffn_w2` (`w`: `f16`, `b`: `f32`)
//!   7. `enc_norm` (`w`, `b`: `f32`)
//!   8. `out_proj.weight [n_mels, d_model]` (`f16`),
//!      `out_proj.bias [n_mels]` (`f32`)
//! - Trailing 32-byte SHA-256 footer over `data[..data.len() - 32]`, verified in
//!   constant time before trusting header fields or allocating tensor buffers.

use std::f32::consts::PI;
use std::fs;
use std::path::Path;

/// Magic bytes for `SPKFLOW1` (`SpeechFlow128Conformer`) acoustic flow binaries.
pub const SPKFLOW1_MAGIC: &[u8; 8] = b"SPKFLOW1";

/// Fixed header byte size (`struct.calcsize("<8s12I")`).
pub const SPKFLOW1_HEADER_BYTES: usize = 56;

/// Trailing SHA-256 digest footer byte size.
pub const SPKFLOW1_SHA256_BYTES: usize = 32;

/// `LayerNorm` epsilon matching PyTorch `FlowConformerBlock` / `SpeechFlow128Conformer`.
pub const SPKFLOW1_LN_EPS: f32 = 1e-5;

/// Rotary Position Embedding base frequency matching `train_speech_flow_128_overfit.py`.
pub const SPKFLOW1_ROPE_THETA: f32 = 10_000.0;

/// Default F5-TTS Sway Sampling coefficient (`1 - cos(pi/2 * u)`).
pub const SPKFLOW1_DEFAULT_SWAY_COEF: f32 = -1.0;

/// Reserved flags field value (`flags == 0`).
pub const SPKFLOW1_FLAGS_NONE: u32 = 0;

/// Locked sinusoidal flow-time embedding dimension (`DEFAULT_T_EMB_DIM`).
pub const SPKFLOW1_T_EMB_DIM: usize = 32;

/// Locked phoneme embedding dimension (`DEFAULT_PH_DIM`).
pub const SPKFLOW1_PH_DIM: usize = 32;

/// Locked stress embedding dimension (`DEFAULT_ST_DIM`).
pub const SPKFLOW1_ST_DIM: usize = 8;

/// Locked speaker projection dimension (`DEFAULT_SPK_PROJ_DIM`).
pub const SPKFLOW1_SPK_PROJ_DIM: usize = 64;

/// Default stress embedding dimension (`DEFAULT_ST_DIM` in `train_speech_flow_128_overfit.py`).
pub const SPKFLOW1_DEFAULT_ST_DIM: usize = SPKFLOW1_ST_DIM;

/// Number of scalar conditioning channels appended per frame: `[log2_f0, vuv, energy_norm]`.
pub const SPKFLOW1_COND_SCALARS: usize = 3;

// Defensive bounds to prevent overflow or unbounded allocation on corrupted headers.
const MAX_VOCAB_SIZE: u32 = 4096;
const MAX_N_STRESS: u32 = 64;
const MAX_SPEAKER_DIM: u32 = 4096;
const MAX_D_MODEL: u32 = 4096;
const MAX_N_HEADS: u32 = 128;
const MAX_FF_DIM: u32 = 16_384;
const MAX_CONV_K: u32 = 127;
const MAX_N_LAYERS: u32 = 64;
const MAX_N_MELS: u32 = 1024;
const MAX_SAMPLE_RATE: u32 = 384_000;
const MAX_HOP_LENGTH: u32 = 8192;
const MAX_T_EMB_DIM: usize = 512;
const MAX_PH_DIM: usize = 1024;
const MAX_ST_DIM: usize = 256;
const MAX_SPK_PROJ_DIM: usize = 2048;

// ---------------------------------------------------------------------------
// Constant-time comparison & portable FIPS 180-4 SHA-256 (0 external crates)
// ---------------------------------------------------------------------------

const SHA256_INIT: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
    0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
    0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
    0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
    0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
    0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
    0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
    0xc671_78f2,
];

#[inline]
pub fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    std::hint::black_box(diff) == 0
}

fn sha256_compress_scalar(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (i, slot) in w.iter_mut().take(16).enumerate() {
        let j = i * 4;
        *slot = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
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
            .wrapping_add(SHA256_K[i])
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

/// Portable FIPS 180-4 SHA-256 matching `crate::osing::sha256_scalar`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut state = SHA256_INIT;
    let mut chunks = data.chunks_exact(64);
    for ch in &mut chunks {
        if let Ok(blk) = <&[u8; 64]>::try_from(ch) {
            sha256_compress_scalar(&mut state, blk);
        }
    }
    let rem = chunks.remainder();
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let bit_len = (data.len() as u64).wrapping_mul(8);
    if rem.len() + 9 <= 64 {
        tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let mut blk = [0u8; 64];
        blk.copy_from_slice(&tail[0..64]);
        sha256_compress_scalar(&mut state, &blk);
    } else {
        tail[120..128].copy_from_slice(&bit_len.to_be_bytes());
        let mut b0 = [0u8; 64];
        let mut b1 = [0u8; 64];
        b0.copy_from_slice(&tail[0..64]);
        b1.copy_from_slice(&tail[64..128]);
        sha256_compress_scalar(&mut state, &b0);
        sha256_compress_scalar(&mut state, &b1);
    }
    let mut out = [0u8; 32];
    for (k, &s) in state.iter().enumerate() {
        out[k * 4..k * 4 + 4].copy_from_slice(&s.to_be_bytes());
    }
    out
}

/// Format a 32-byte digest as lowercase 64-character hex.
#[must_use]
pub fn sha256_hex(digest: &[u8; 32]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in digest {
        s.push(H[(b >> 4) as usize] as char);
        s.push(H[(b & 0x0f) as usize] as char);
    }
    s
}

// ---------------------------------------------------------------------------
// Exact IEEE-754 binary16 <-> binary32 conversion (matching `crate::f16`)
// ---------------------------------------------------------------------------

/// Decode an IEEE-754 binary16 bit pattern (`u16`) to `f32`.
/// Handles normals, subnormals, signed zeros, infinities, and NaNs accurately.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: u32 = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 0x1F {
        if mant == 0 {
            return f32::from_bits(sign | (0xFF << 23));
        }
        return f32::from_bits(sign | (0xFF << 23) | 0x0040_0000 | (mant << 13));
    }
    let f32_exp = exp + (127 - 15);
    f32::from_bits(sign | (f32_exp << 23) | (mant << 13))
}

/// Encode an `f32` to IEEE-754 binary16 (`u16`) using round-to-nearest-even.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }
        let payload = ((mant >> 13) as u16) | 0x0200;
        return sign | 0x7C00 | payload;
    }
    if exp == 0 {
        return sign;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased >= -14 {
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
        let sig = mant | 0x0080_0000;
        let shift = (-1 - unbiased) as u32;
        let mut half_mant = sig >> shift;
        let rem = sig & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && (half_mant & 1) != 0) {
            half_mant += 1;
        }
        return sign | (half_mant as u16);
    }
    sign
}

// ---------------------------------------------------------------------------
// Checked binary cursor helpers
// ---------------------------------------------------------------------------

#[inline]
fn checked_mul(a: usize, b: usize, ctx: &str) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("SPKFLOW1 integer overflow in {ctx}"))
}

#[inline]
fn checked_add(a: usize, b: usize, ctx: &str) -> Result<usize, String> {
    a.checked_add(b)
        .ok_or_else(|| format!("SPKFLOW1 integer overflow in {ctx}"))
}

fn read_f32_finite(
    data: &[u8],
    cursor: &mut usize,
    count: usize,
    name: &str,
) -> Result<Vec<f32>, String> {
    let nbytes = checked_mul(count, 4, name)?;
    let end = checked_add(*cursor, nbytes, name)?;
    let raw = data
        .get(*cursor..end)
        .ok_or_else(|| format!("SPKFLOW1 unexpected EOF reading f32 tensor '{name}'"))?;
    let mut out = Vec::with_capacity(count);
    for (i, ch) in raw.chunks_exact(4).enumerate() {
        let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        if !v.is_finite() {
            return Err(format!("SPKFLOW1 non-finite f32 value in '{name}[{i}]'"));
        }
        out.push(v);
    }
    *cursor = end;
    Ok(out)
}

fn read_f16_finite(
    data: &[u8],
    cursor: &mut usize,
    count: usize,
    name: &str,
) -> Result<Vec<f32>, String> {
    let nbytes = checked_mul(count, 2, name)?;
    let end = checked_add(*cursor, nbytes, name)?;
    let raw = data
        .get(*cursor..end)
        .ok_or_else(|| format!("SPKFLOW1 unexpected EOF reading f16 tensor '{name}'"))?;
    let mut out = Vec::with_capacity(count);
    for (i, ch) in raw.chunks_exact(2).enumerate() {
        let v = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
        if !v.is_finite() {
            return Err(format!("SPKFLOW1 non-finite f16 value in '{name}[{i}]'"));
        }
        out.push(v);
    }
    *cursor = end;
    Ok(out)
}

fn read_weight_vec(
    data: &[u8],
    cursor: &mut usize,
    count: usize,
    is_f16: bool,
    name: &str,
) -> Result<Vec<f32>, String> {
    if is_f16 {
        read_f16_finite(data, cursor, count, name)
    } else {
        read_f32_finite(data, cursor, count, name)
    }
}

fn write_f32_slice(out: &mut Vec<u8>, vals: &[f32]) {
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn write_weight_slice(out: &mut Vec<u8>, vals: &[f32], is_f16: bool) {
    if is_f16 {
        for &v in vals {
            out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
    } else {
        write_f32_slice(out, vals);
    }
}

// ---------------------------------------------------------------------------
// Zero-Crate Acceleration Kernels (Apple Accelerate AMX + AArch64 NEON)
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    #[link_name = "cblas_sgemm$NEWLAPACK"]
    fn accelerate_cblas_sgemm(
        order: i32,   // CblasRowMajor = 101
        trans_a: i32, // CblasNoTrans = 111
        trans_b: i32, // CblasNoTrans = 111 | CblasTrans = 112
        m: i32,       // rows of op(A) & C
        n: i32,       // cols of op(B) & C
        k: i32,       // cols of op(A) & rows of op(B)
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

#[cfg(target_os = "macos")]
const CBLAS_ROW_MAJOR: i32 = 101;
#[cfg(target_os = "macos")]
const CBLAS_NO_TRANS: i32 = 111;
#[cfg(target_os = "macos")]
const CBLAS_TRANS: i32 = 112;
#[cfg(target_os = "macos")]
const AMX_MIN_MACS: usize = 65_536;

/// Fast `< 1 ULP` AArch64 NEON 4-lane `exp(x)` matching `nn::fast_exp_f32x4`.
/// Preserves `NaN` inputs (`exp(NaN) == NaN`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fast_exp_f32x4(
    x: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let min_x = vdupq_n_f32(-87.336_544_f32);
    let max_x = vdupq_n_f32(88.376_26_f32);
    let xc = vmaxq_f32(vminq_f32(x, max_x), min_x);

    let inv_ln2 = vdupq_n_f32(1.442_695_04_f32);
    let ln2_hi = vdupq_n_f32(0.693_145_75_f32);
    let ln2_lo = vdupq_n_f32(1.428_606_8e-6_f32);

    let n = vrndnq_f32(vmulq_f32(xc, inv_ln2));
    let r = vfmsq_f32(vfmsq_f32(xc, n, ln2_hi), n, ln2_lo);

    let one = vdupq_n_f32(1.0);
    let mut p = vfmaq_f32(
        vdupq_n_f32(0.008_333_334_f32),
        vdupq_n_f32(0.001_388_888_9_f32),
        r,
    );
    p = vfmaq_f32(vdupq_n_f32(0.041_666_668_f32), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.166_666_67_f32), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5_f32), p, r);
    p = vfmaq_f32(one, p, r);
    p = vfmaq_f32(one, p, r);

    let ni = vcvtq_s32_f32(n);
    let pow2n = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(ni, vdupq_n_s32(127))));
    let res = vmulq_f32(p, pow2n);
    let underflow_guarded = vbslq_f32(vcgtq_f32(x, min_x), res, vdupq_n_f32(0.0));
    let is_valid = vceqq_f32(x, x);
    vbslq_f32(is_valid, underflow_guarded, x)
}

#[inline]
fn add_bias_rows_inplace(out: &mut [f32], bias: &[f32], rows: usize, cols: usize) {
    debug_assert_eq!(bias.len(), cols);
    debug_assert_eq!(out.len(), rows * cols);
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let c_vec16 = cols & !15;
        let c_vec4 = cols & !3;
        let bp = bias.as_ptr();
        let op = out.as_mut_ptr();
        // SAFETY: `bias.len() == cols`, `out.len() == rows * cols`, disjoint borrows,
        // AdvSIMD/NEON mandatory on `aarch64`.
        unsafe {
            for r in 0..rows {
                let dst = op.add(r * cols);
                let mut c = 0usize;
                while c < c_vec16 {
                    vst1q_f32(dst.add(c), vaddq_f32(vld1q_f32(dst.add(c)), vld1q_f32(bp.add(c))));
                    vst1q_f32(
                        dst.add(c + 4),
                        vaddq_f32(vld1q_f32(dst.add(c + 4)), vld1q_f32(bp.add(c + 4))),
                    );
                    vst1q_f32(
                        dst.add(c + 8),
                        vaddq_f32(vld1q_f32(dst.add(c + 8)), vld1q_f32(bp.add(c + 8))),
                    );
                    vst1q_f32(
                        dst.add(c + 12),
                        vaddq_f32(vld1q_f32(dst.add(c + 12)), vld1q_f32(bp.add(c + 12))),
                    );
                    c += 16;
                }
                while c < c_vec4 {
                    vst1q_f32(dst.add(c), vaddq_f32(vld1q_f32(dst.add(c)), vld1q_f32(bp.add(c))));
                    c += 4;
                }
                while c < cols {
                    *dst.add(c) += *bp.add(c);
                    c += 1;
                }
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for r in 0..rows {
            let row = &mut out[r * cols..(r + 1) * cols];
            for c in 0..cols {
                row[c] += bias[c];
            }
        }
    }
}

/// Dispatch `C [m, n] = alpha * (A [m, k] @ B^T [k, n])` (row-major `B [n, k]`) to Apple AMX
/// via `Accelerate.framework` when on macOS and above `AMX_MIN_MACS`.
#[inline]
fn try_amx_gemm_nt_f32(
    a: &[f32],
    b: &[f32],
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    c: &mut [f32],
) -> bool {
    #[cfg(target_os = "macos")]
    {
        if m == 0
            || n < 16
            || k < 16
            || m.saturating_mul(n).saturating_mul(k) < AMX_MIN_MACS
        {
            return false;
        }
        let (Some(a_len), Some(b_len), Some(c_len)) =
            (m.checked_mul(k), n.checked_mul(k), m.checked_mul(n))
        else {
            return false;
        };
        if a.len() != a_len || b.len() != b_len || c.len() != c_len {
            return false;
        }
        let (Ok(m_i), Ok(n_i), Ok(k_i)) =
            (i32::try_from(m), i32::try_from(n), i32::try_from(k))
        else {
            return false;
        };
        // SAFETY: Shapes and lengths checked above; `lda = k_i`, `ldb = k_i`, `ldc = n_i`;
        // `beta = 0.0` overwrites `c`; Rust guarantees `c` does not alias `a` or `b`.
        unsafe {
            accelerate_cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                m_i,
                n_i,
                k_i,
                alpha,
                a.as_ptr(),
                k_i,
                b.as_ptr(),
                k_i,
                0.0,
                c.as_mut_ptr(),
                n_i,
            );
        }
        true
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (a, b, m, n, k, alpha, c);
        false
    }
}

/// Dispatch strided `C [m, n] = A [m, k] @ B [k, n]` to Apple AMX via `Accelerate.framework`.
#[cfg(target_os = "macos")]
#[inline]
unsafe fn amx_gemm_nn_strided_f32(
    a_ptr: *const f32,
    lda: i32,
    b_ptr: *const f32,
    ldb: i32,
    c_ptr: *mut f32,
    ldc: i32,
    m: i32,
    n: i32,
    k: i32,
    alpha: f32,
) {
    accelerate_cblas_sgemm(
        CBLAS_ROW_MAJOR,
        CBLAS_NO_TRANS,
        CBLAS_NO_TRANS,
        m,
        n,
        k,
        alpha,
        a_ptr,
        lda,
        b_ptr,
        ldb,
        0.0,
        c_ptr,
        ldc,
    );
}

/// Cache-blocked 4x4 AArch64 NEON `vfmaq_f32` micro-kernel for
/// `out [t_frames, out_f] = input [t_frames, in_f] @ weight^T [in_f, out_f] + bias [out_f]`.
/// Keeps 16 `float32x4_t` accumulators in registers (2.0 FMAs/load) with zero heap allocation
/// and zero weight packing; handles arbitrary odd `t_frames`, `out_f`, and `in_f` tails.
#[cfg(target_arch = "aarch64")]
#[inline]
fn linear_neon_4x4_f32(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    t_frames: usize,
    in_f: usize,
    out_f: usize,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    let k_vec4 = in_f & !3;
    let xp = input.as_ptr();
    let wp = weight.as_ptr();
    let bp = bias.as_ptr();
    let op = out.as_mut_ptr();
    // SAFETY: Caller verified `input.len() == t_frames * in_f`, `weight.len() == out_f * in_f`,
    // `bias.len() == out_f`, `out.len() == t_frames * out_f`. All indices remain in bounds.
    // AdvSIMD/NEON is mandatory on `aarch64`.
    unsafe {
        let mut t = 0usize;
        while t + 4 <= t_frames {
            let x0 = xp.add(t * in_f);
            let x1 = x0.add(in_f);
            let x2 = x1.add(in_f);
            let x3 = x2.add(in_f);
            let y0 = op.add(t * out_f);
            let y1 = y0.add(out_f);
            let y2 = y1.add(out_f);
            let y3 = y2.add(out_f);

            let mut o = 0usize;
            while o + 4 <= out_f {
                let w0 = wp.add(o * in_f);
                let w1 = w0.add(in_f);
                let w2 = w1.add(in_f);
                let w3 = w2.add(in_f);

                let z = vdupq_n_f32(0.0);
                let (mut a00, mut a01, mut a02, mut a03) = (z, z, z, z);
                let (mut a10, mut a11, mut a12, mut a13) = (z, z, z, z);
                let (mut a20, mut a21, mut a22, mut a23) = (z, z, z, z);
                let (mut a30, mut a31, mut a32, mut a33) = (z, z, z, z);

                let mut k = 0usize;
                while k < k_vec4 {
                    let vx0 = vld1q_f32(x0.add(k));
                    let vx1 = vld1q_f32(x1.add(k));
                    let vx2 = vld1q_f32(x2.add(k));
                    let vx3 = vld1q_f32(x3.add(k));
                    let vw0 = vld1q_f32(w0.add(k));
                    let vw1 = vld1q_f32(w1.add(k));
                    let vw2 = vld1q_f32(w2.add(k));
                    let vw3 = vld1q_f32(w3.add(k));

                    a00 = vfmaq_f32(a00, vx0, vw0);
                    a01 = vfmaq_f32(a01, vx0, vw1);
                    a02 = vfmaq_f32(a02, vx0, vw2);
                    a03 = vfmaq_f32(a03, vx0, vw3);

                    a10 = vfmaq_f32(a10, vx1, vw0);
                    a11 = vfmaq_f32(a11, vx1, vw1);
                    a12 = vfmaq_f32(a12, vx1, vw2);
                    a13 = vfmaq_f32(a13, vx1, vw3);

                    a20 = vfmaq_f32(a20, vx2, vw0);
                    a21 = vfmaq_f32(a21, vx2, vw1);
                    a22 = vfmaq_f32(a22, vx2, vw2);
                    a23 = vfmaq_f32(a23, vx2, vw3);

                    a30 = vfmaq_f32(a30, vx3, vw0);
                    a31 = vfmaq_f32(a31, vx3, vw1);
                    a32 = vfmaq_f32(a32, vx3, vw2);
                    a33 = vfmaq_f32(a33, vx3, vw3);
                    k += 4;
                }

                let mut s00 = *bp.add(o) + vaddvq_f32(a00);
                let mut s01 = *bp.add(o + 1) + vaddvq_f32(a01);
                let mut s02 = *bp.add(o + 2) + vaddvq_f32(a02);
                let mut s03 = *bp.add(o + 3) + vaddvq_f32(a03);
                let mut s10 = *bp.add(o) + vaddvq_f32(a10);
                let mut s11 = *bp.add(o + 1) + vaddvq_f32(a11);
                let mut s12 = *bp.add(o + 2) + vaddvq_f32(a12);
                let mut s13 = *bp.add(o + 3) + vaddvq_f32(a13);
                let mut s20 = *bp.add(o) + vaddvq_f32(a20);
                let mut s21 = *bp.add(o + 1) + vaddvq_f32(a21);
                let mut s22 = *bp.add(o + 2) + vaddvq_f32(a22);
                let mut s23 = *bp.add(o + 3) + vaddvq_f32(a23);
                let mut s30 = *bp.add(o) + vaddvq_f32(a30);
                let mut s31 = *bp.add(o + 1) + vaddvq_f32(a31);
                let mut s32 = *bp.add(o + 2) + vaddvq_f32(a32);
                let mut s33 = *bp.add(o + 3) + vaddvq_f32(a33);

                while k < in_f {
                    let tx0 = *x0.add(k);
                    let tx1 = *x1.add(k);
                    let tx2 = *x2.add(k);
                    let tx3 = *x3.add(k);
                    let tw0 = *w0.add(k);
                    let tw1 = *w1.add(k);
                    let tw2 = *w2.add(k);
                    let tw3 = *w3.add(k);
                    s00 += tx0 * tw0;
                    s01 += tx0 * tw1;
                    s02 += tx0 * tw2;
                    s03 += tx0 * tw3;
                    s10 += tx1 * tw0;
                    s11 += tx1 * tw1;
                    s12 += tx1 * tw2;
                    s13 += tx1 * tw3;
                    s20 += tx2 * tw0;
                    s21 += tx2 * tw1;
                    s22 += tx2 * tw2;
                    s23 += tx2 * tw3;
                    s30 += tx3 * tw0;
                    s31 += tx3 * tw1;
                    s32 += tx3 * tw2;
                    s33 += tx3 * tw3;
                    k += 1;
                }

                *y0.add(o) = s00;
                *y0.add(o + 1) = s01;
                *y0.add(o + 2) = s02;
                *y0.add(o + 3) = s03;
                *y1.add(o) = s10;
                *y1.add(o + 1) = s11;
                *y1.add(o + 2) = s12;
                *y1.add(o + 3) = s13;
                *y2.add(o) = s20;
                *y2.add(o + 1) = s21;
                *y2.add(o + 2) = s22;
                *y2.add(o + 3) = s23;
                *y3.add(o) = s30;
                *y3.add(o + 1) = s31;
                *y3.add(o + 2) = s32;
                *y3.add(o + 3) = s33;
                o += 4;
            }
            while o < out_f {
                let w = wp.add(o * in_f);
                let mut a0 = vdupq_n_f32(0.0);
                let mut a1 = vdupq_n_f32(0.0);
                let mut a2 = vdupq_n_f32(0.0);
                let mut a3 = vdupq_n_f32(0.0);
                let mut k = 0usize;
                while k < k_vec4 {
                    let vw = vld1q_f32(w.add(k));
                    a0 = vfmaq_f32(a0, vld1q_f32(x0.add(k)), vw);
                    a1 = vfmaq_f32(a1, vld1q_f32(x1.add(k)), vw);
                    a2 = vfmaq_f32(a2, vld1q_f32(x2.add(k)), vw);
                    a3 = vfmaq_f32(a3, vld1q_f32(x3.add(k)), vw);
                    k += 4;
                }
                let bo = *bp.add(o);
                let mut s0 = bo + vaddvq_f32(a0);
                let mut s1 = bo + vaddvq_f32(a1);
                let mut s2 = bo + vaddvq_f32(a2);
                let mut s3 = bo + vaddvq_f32(a3);
                while k < in_f {
                    let tw = *w.add(k);
                    s0 += *x0.add(k) * tw;
                    s1 += *x1.add(k) * tw;
                    s2 += *x2.add(k) * tw;
                    s3 += *x3.add(k) * tw;
                    k += 1;
                }
                *y0.add(o) = s0;
                *y1.add(o) = s1;
                *y2.add(o) = s2;
                *y3.add(o) = s3;
                o += 1;
            }
            t += 4;
        }
        while t < t_frames {
            let x = xp.add(t * in_f);
            let y = op.add(t * out_f);
            let mut o = 0usize;
            while o + 4 <= out_f {
                let w0 = wp.add(o * in_f);
                let w1 = w0.add(in_f);
                let w2 = w1.add(in_f);
                let w3 = w2.add(in_f);
                let mut a0 = vdupq_n_f32(0.0);
                let mut a1 = vdupq_n_f32(0.0);
                let mut a2 = vdupq_n_f32(0.0);
                let mut a3 = vdupq_n_f32(0.0);
                let mut k = 0usize;
                while k < k_vec4 {
                    let vx = vld1q_f32(x.add(k));
                    a0 = vfmaq_f32(a0, vx, vld1q_f32(w0.add(k)));
                    a1 = vfmaq_f32(a1, vx, vld1q_f32(w1.add(k)));
                    a2 = vfmaq_f32(a2, vx, vld1q_f32(w2.add(k)));
                    a3 = vfmaq_f32(a3, vx, vld1q_f32(w3.add(k)));
                    k += 4;
                }
                let mut s0 = *bp.add(o) + vaddvq_f32(a0);
                let mut s1 = *bp.add(o + 1) + vaddvq_f32(a1);
                let mut s2 = *bp.add(o + 2) + vaddvq_f32(a2);
                let mut s3 = *bp.add(o + 3) + vaddvq_f32(a3);
                while k < in_f {
                    let tx = *x.add(k);
                    s0 += tx * *w0.add(k);
                    s1 += tx * *w1.add(k);
                    s2 += tx * *w2.add(k);
                    s3 += tx * *w3.add(k);
                    k += 1;
                }
                *y.add(o) = s0;
                *y.add(o + 1) = s1;
                *y.add(o + 2) = s2;
                *y.add(o + 3) = s3;
                o += 4;
            }
            while o < out_f {
                let w = wp.add(o * in_f);
                let mut a = vdupq_n_f32(0.0);
                let mut k = 0usize;
                while k < k_vec4 {
                    a = vfmaq_f32(a, vld1q_f32(x.add(k)), vld1q_f32(w.add(k)));
                    k += 4;
                }
                let mut acc = *bp.add(o) + vaddvq_f32(a);
                while k < in_f {
                    acc += *x.add(k) * *w.add(k);
                    k += 1;
                }
                *y.add(o) = acc;
                o += 1;
            }
            t += 1;
        }
    }
}

#[cfg(any(test, not(target_arch = "aarch64")))]
#[inline]
fn linear_scalar_into(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    t_frames: usize,
    in_f: usize,
    out_f: usize,
    out: &mut [f32],
) {
    for t in 0..t_frames {
        let x = &input[t * in_f..(t + 1) * in_f];
        let y = &mut out[t * out_f..(t + 1) * out_f];
        for o in 0..out_f {
            let w = &weight[o * in_f..(o + 1) * in_f];
            let mut acc = bias[o];
            for i in 0..in_f {
                acc += x[i] * w[i];
            }
            y[o] = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// Core Math Primitives (matching PyTorch & `flow2.rs`)
// ---------------------------------------------------------------------------

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn silu_inplace(buf: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let n = buf.len();
        let n_vec4 = n & !3;
        let ptr = buf.as_mut_ptr();
        // SAFETY: `n_vec4 <= n == buf.len()`, AdvSIMD/NEON mandatory on `aarch64`.
        unsafe {
            let one = vdupq_n_f32(1.0);
            let mut i = 0usize;
            while i < n_vec4 {
                let x = vld1q_f32(ptr.add(i));
                let e = fast_exp_f32x4(vnegq_f32(x));
                vst1q_f32(ptr.add(i), vdivq_f32(x, vaddq_f32(one, e)));
                i += 4;
            }
            while i < n {
                let x = *ptr.add(i);
                *ptr.add(i) = x * sigmoid(x);
                i += 1;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for v in buf.iter_mut() {
            let x = *v;
            *v = x * sigmoid(x);
        }
    }
}

/// Vectorized in-place exact tanh-approximated GELU matching PyTorch
/// `torch.nn.functional.gelu(x, approximate="tanh")` via
/// `0.5 * x * (1 + tanh(u)) == x / (1 + exp(-2u))`.
#[inline]
fn gelu_tanh_inplace(buf: &mut [f32]) {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const NEG_2_SQRT_2_OVER_PI: f32 = -1.595_769_1;
    const COEFF: f32 = 0.044_715;
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let n = buf.len();
        let n_vec16 = n & !15;
        let n_vec4 = n & !3;
        let ptr = buf.as_mut_ptr();
        // SAFETY: `n_vec16 <= n_vec4 <= n == buf.len()`, AdvSIMD/NEON mandatory on `aarch64`.
        unsafe {
            let k_neg2 = vdupq_n_f32(NEG_2_SQRT_2_OVER_PI);
            let k_c = vdupq_n_f32(COEFF);
            let one = vdupq_n_f32(1.0);
            let mut i = 0usize;
            while i < n_vec16 {
                let x0 = vld1q_f32(ptr.add(i));
                let x1 = vld1q_f32(ptr.add(i + 4));
                let x2 = vld1q_f32(ptr.add(i + 8));
                let x3 = vld1q_f32(ptr.add(i + 12));
                let u0 = vmulq_f32(k_neg2, vfmaq_f32(x0, k_c, vmulq_f32(vmulq_f32(x0, x0), x0)));
                let u1 = vmulq_f32(k_neg2, vfmaq_f32(x1, k_c, vmulq_f32(vmulq_f32(x1, x1), x1)));
                let u2 = vmulq_f32(k_neg2, vfmaq_f32(x2, k_c, vmulq_f32(vmulq_f32(x2, x2), x2)));
                let u3 = vmulq_f32(k_neg2, vfmaq_f32(x3, k_c, vmulq_f32(vmulq_f32(x3, x3), x3)));
                vst1q_f32(ptr.add(i), vdivq_f32(x0, vaddq_f32(one, fast_exp_f32x4(u0))));
                vst1q_f32(ptr.add(i + 4), vdivq_f32(x1, vaddq_f32(one, fast_exp_f32x4(u1))));
                vst1q_f32(ptr.add(i + 8), vdivq_f32(x2, vaddq_f32(one, fast_exp_f32x4(u2))));
                vst1q_f32(ptr.add(i + 12), vdivq_f32(x3, vaddq_f32(one, fast_exp_f32x4(u3))));
                i += 16;
            }
            while i < n_vec4 {
                let x0 = vld1q_f32(ptr.add(i));
                let u0 = vmulq_f32(k_neg2, vfmaq_f32(x0, k_c, vmulq_f32(vmulq_f32(x0, x0), x0)));
                vst1q_f32(ptr.add(i), vdivq_f32(x0, vaddq_f32(one, fast_exp_f32x4(u0))));
                i += 4;
            }
            while i < n {
                let x = *ptr.add(i);
                let inner = SQRT_2_OVER_PI * (x + COEFF * x * x * x);
                *ptr.add(i) = 0.5 * x * (1.0 + inner.tanh());
                i += 1;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for v in buf.iter_mut() {
            let x = *v;
            let inner = SQRT_2_OVER_PI * (x + COEFF * x * x * x);
            *v = 0.5 * x * (1.0 + inner.tanh());
        }
    }
}

fn softmax_row_inplace(row: &mut [f32]) {
    let n = row.len();
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let n_vec16 = n & !15;
        let n_vec4 = n & !3;
        let rp = row.as_mut_ptr();
        // SAFETY: `n_vec16 <= n_vec4 <= n == row.len()`, AdvSIMD/NEON mandatory on `aarch64`.
        unsafe {
            let mut m0 = vdupq_n_f32(f32::NEG_INFINITY);
            let mut m1 = m0;
            let mut m2 = m0;
            let mut m3 = m0;
            let mut i = 0usize;
            while i < n_vec16 {
                m0 = vmaxq_f32(m0, vld1q_f32(rp.add(i)));
                m1 = vmaxq_f32(m1, vld1q_f32(rp.add(i + 4)));
                m2 = vmaxq_f32(m2, vld1q_f32(rp.add(i + 8)));
                m3 = vmaxq_f32(m3, vld1q_f32(rp.add(i + 12)));
                i += 16;
            }
            let mut mv = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
            while i < n_vec4 {
                mv = vmaxq_f32(mv, vld1q_f32(rp.add(i)));
                i += 4;
            }
            let mut max_v = vmaxvq_f32(mv);
            while i < n {
                let v = *rp.add(i);
                if v > max_v {
                    max_v = v;
                }
                i += 1;
            }
            if !max_v.is_finite() {
                let u = 1.0 / (n as f32);
                row.fill(u);
                return;
            }
            let max_vec = vdupq_n_f32(max_v);
            let mut s0 = vdupq_n_f32(0.0);
            let mut s1 = s0;
            let mut s2 = s0;
            let mut s3 = s0;
            i = 0;
            while i < n_vec16 {
                let e0 = fast_exp_f32x4(vsubq_f32(vld1q_f32(rp.add(i)), max_vec));
                let e1 = fast_exp_f32x4(vsubq_f32(vld1q_f32(rp.add(i + 4)), max_vec));
                let e2 = fast_exp_f32x4(vsubq_f32(vld1q_f32(rp.add(i + 8)), max_vec));
                let e3 = fast_exp_f32x4(vsubq_f32(vld1q_f32(rp.add(i + 12)), max_vec));
                vst1q_f32(rp.add(i), e0);
                vst1q_f32(rp.add(i + 4), e1);
                vst1q_f32(rp.add(i + 8), e2);
                vst1q_f32(rp.add(i + 12), e3);
                s0 = vaddq_f32(s0, e0);
                s1 = vaddq_f32(s1, e1);
                s2 = vaddq_f32(s2, e2);
                s3 = vaddq_f32(s3, e3);
                i += 16;
            }
            let mut sv = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
            while i < n_vec4 {
                let e = fast_exp_f32x4(vsubq_f32(vld1q_f32(rp.add(i)), max_vec));
                vst1q_f32(rp.add(i), e);
                sv = vaddq_f32(sv, e);
                i += 4;
            }
            let mut sum = vaddvq_f32(sv);
            while i < n {
                let e = (*rp.add(i) - max_v).exp();
                *rp.add(i) = e;
                sum += e;
                i += 1;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            let inv_vec = vdupq_n_f32(inv);
            i = 0;
            while i < n_vec16 {
                vst1q_f32(rp.add(i), vmulq_f32(vld1q_f32(rp.add(i)), inv_vec));
                vst1q_f32(rp.add(i + 4), vmulq_f32(vld1q_f32(rp.add(i + 4)), inv_vec));
                vst1q_f32(rp.add(i + 8), vmulq_f32(vld1q_f32(rp.add(i + 8)), inv_vec));
                vst1q_f32(rp.add(i + 12), vmulq_f32(vld1q_f32(rp.add(i + 12)), inv_vec));
                i += 16;
            }
            while i < n_vec4 {
                vst1q_f32(rp.add(i), vmulq_f32(vld1q_f32(rp.add(i)), inv_vec));
                i += 4;
            }
            while i < n {
                *rp.add(i) *= inv;
                i += 1;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut max_v = f32::NEG_INFINITY;
        for &v in row.iter() {
            if v > max_v {
                max_v = v;
            }
        }
        if !max_v.is_finite() {
            let u = 1.0 / (n as f32);
            row.fill(u);
            return;
        }
        let mut sum = 0.0f32;
        for v in row.iter_mut() {
            let e = (*v - max_v).exp();
            *v = e;
            sum += e;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
}

#[inline]
fn glu_row_masked_into(src: &[f32], dst: &mut [f32], d_model: usize, keep: bool) {
    if !keep {
        dst.fill(0.0);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let vec4 = d_model & !3;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `src.len() == 2 * d_model`, `dst.len() == d_model`, disjoint borrows.
        unsafe {
            let one = vdupq_n_f32(1.0);
            let mut c = 0usize;
            while c < vec4 {
                let a = vld1q_f32(sp.add(c));
                let b = vld1q_f32(sp.add(d_model + c));
                let sig = vdivq_f32(one, vaddq_f32(one, fast_exp_f32x4(vnegq_f32(b))));
                vst1q_f32(dp.add(c), vmulq_f32(a, sig));
                c += 4;
            }
            while c < d_model {
                dst[c] = src[c] * sigmoid(src[d_model + c]);
                c += 1;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for c in 0..d_model {
            dst[c] = src[c] * sigmoid(src[d_model + c]);
        }
    }
}

#[inline]
fn add_slice_inplace(dst: &mut [f32], src: &[f32]) {
    let n = dst.len();
    debug_assert_eq!(src.len(), n);
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let n_vec4 = n & !3;
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        // SAFETY: `dst.len() == src.len() == n`, disjoint borrows.
        unsafe {
            let mut i = 0usize;
            while i < n_vec4 {
                vst1q_f32(dp.add(i), vaddq_f32(vld1q_f32(dp.add(i)), vld1q_f32(sp.add(i))));
                i += 4;
            }
            while i < n {
                *dp.add(i) += *sp.add(i);
                i += 1;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..n {
            dst[i] += src[i];
        }
    }
}

/// Deterministic SplitMix64 PRNG emitting standard normal samples via Box-Muller.
struct NormalRng {
    state: u64,
    spare: Option<f32>,
}

impl NormalRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_uniform_open(&mut self) -> f32 {
        // Strictly in (0, 1) so ln(u1) is finite.
        let top = (self.next_u64() >> 40) as f32;
        ((top + 0.5) / ((1u32 << 24) as f32)).clamp(1e-7, 1.0 - 1e-7)
    }

    fn next_normal(&mut self) -> f32 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.next_uniform_open();
        let u2 = self.next_uniform_open();
        let mag = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        self.spare = Some(mag * theta.sin());
        mag * theta.cos()
    }
}

// ---------------------------------------------------------------------------
// Sway Sampling Schedule, Sinusoidal Time Embedding & Euler/RK2 ODE Solver
// ---------------------------------------------------------------------------

/// F5-TTS Sway Sampling time warp:
/// `t = u + s * (cos(pi/2 * u) - 1 + u)`, clamped to `[0.0, 1.0]`.
///
/// - `sway_coef == 0.0` is linear identity (`u.clamp(0.0, 1.0)`).
/// - `sway_coef == -1.0` simplifies to `1 - cos(pi/2 * u)`, clustering steps
///   near `t = 0` where global formants crystallize out of pure noise.
#[inline]
#[must_use]
pub fn sway_time(u: f32, sway_coef: f32) -> f32 {
    if !u.is_finite() {
        return 0.0;
    }
    let uc = u.clamp(0.0, 1.0);
    if !sway_coef.is_finite() || sway_coef == 0.0 {
        return uc;
    }
    let u64 = uc as f64;
    let s64 = sway_coef as f64;
    let t = u64 + s64 * ((0.5 * std::f64::consts::PI * u64).cos() - 1.0 + u64);
    t.clamp(0.0, 1.0) as f32
}

/// Generate a length `steps + 1` monotonically non-decreasing Sway time grid
/// from `0.0` to `1.0` (exact match to `build_sway_time_grid`).
pub fn sway_timesteps(steps: usize, sway_coef: f32) -> Result<Vec<f32>, String> {
    if steps == 0 {
        return Err("SPKFLOW1 sway_timesteps requires steps > 0".to_string());
    }
    let mut grid = Vec::with_capacity(steps + 1);
    let denom = steps as f64;
    let s64 = if sway_coef.is_finite() {
        sway_coef as f64
    } else {
        0.0
    };
    for i in 0..=steps {
        let u = (i as f64) / denom;
        let t = if s64 == 0.0 {
            u
        } else {
            u + s64 * ((0.5 * std::f64::consts::PI * u).cos() - 1.0 + u)
        };
        grid.push(t.clamp(0.0, 1.0) as f32);
    }
    grid[0] = 0.0;
    grid[steps] = 1.0;
    Ok(grid)
}

/// Sinusoidal flow-time embedding of even length `dim` written into `out`.
fn sinusoidal_time_embedding_into(t: f32, dim: usize, out: &mut [f32]) -> Result<(), String> {
    if dim == 0 || dim % 2 != 0 {
        return Err(format!(
            "SPKFLOW1 sinusoidal_time_embedding requires even dim > 0, got {dim}"
        ));
    }
    debug_assert_eq!(out.len(), dim);
    let half = dim / 2;
    for k in 0..half {
        let freq = 2.0f32.powi(k as i32) * PI;
        let ang = t * freq;
        out[2 * k] = ang.sin();
        out[2 * k + 1] = ang.cos();
    }
    Ok(())
}

/// Sinusoidal flow-time embedding of even length `dim`, matching
/// `train_speech_flow_128_overfit.py::sinusoidal_time_emb` (in IEEE `f32`):
/// `out[2*k] = sin(2^k * pi * t)`, `out[2*k+1] = cos(2^k * pi * t)`.
pub fn sinusoidal_time_embedding(t: f32, dim: usize) -> Result<Vec<f32>, String> {
    let mut out = vec![0.0f32; dim];
    sinusoidal_time_embedding_into(t, dim, &mut out)?;
    Ok(out)
}

/// ODE integration scheme for Rectified Flow Matching sampling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OdeSolver {
    /// Forward Euler: `x_{k+1} = x_k + dt * v(x_k, t_k)` (1 NFE/step).
    Euler,
    /// Explicit Midpoint RK2 (2 NFE/step).
    Rk2,
}

/// Integrate `dx/dt = velocity(x, t)` along `sway_timesteps(steps, sway_coef)`.
///
/// Matches `SpeechFlow128Conformer::sample_sway` step-for-step.
pub fn integrate_ode<F>(
    x_init: &[f32],
    steps: usize,
    sway_coef: f32,
    solver: OdeSolver,
    mut velocity_fn: F,
) -> Result<Vec<f32>, String>
where
    F: FnMut(&[f32], f32) -> Result<Vec<f32>, String>,
{
    let t_grid = sway_timesteps(steps, sway_coef)?;
    let n = x_init.len();
    let mut x = x_init.to_vec();
    let mut x_mid = if solver == OdeSolver::Rk2 {
        vec![0.0f32; n]
    } else {
        Vec::new()
    };

    for k in 0..steps {
        let t0 = t_grid[k];
        let t1 = t_grid[k + 1];
        let dt = t1 - t0;
        let v1 = velocity_fn(&x, t0)?;
        if v1.len() != n {
            return Err(format!(
                "SPKFLOW1 ODE velocity length mismatch: got {}, expected {n}",
                v1.len()
            ));
        }
        match solver {
            OdeSolver::Euler => {
                for i in 0..n {
                    x[i] += dt * v1[i];
                }
            }
            OdeSolver::Rk2 => {
                let half_dt = 0.5 * dt;
                for i in 0..n {
                    x_mid[i] = x[i] + half_dt * v1[i];
                }
                let t_mid = 0.5 * (t0 + t1);
                let v2 = velocity_fn(&x_mid, t_mid)?;
                if v2.len() != n {
                    return Err(format!(
                        "SPKFLOW1 ODE midpoint velocity length mismatch: got {}, expected {n}",
                        v2.len()
                    ));
                }
                for i in 0..n {
                    x[i] += dt * v2[i];
                }
            }
        }
    }
    Ok(x)
}

// ---------------------------------------------------------------------------
// Neural Building Blocks (LayerNorm, Linear, DepthwiseConv1d, RoPE, Conformer)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct LayerNorm {
    pub channels: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub eps: f32,
}

impl LayerNorm {
    pub fn identity(channels: usize, eps: f32) -> Self {
        Self {
            channels,
            weight: vec![1.0f32; channels],
            bias: vec![0.0f32; channels],
            eps,
        }
    }

    pub fn read(data: &[u8], cursor: &mut usize, channels: usize, eps: f32) -> Result<Self, String> {
        let weight = read_f32_finite(data, cursor, channels, "layernorm.weight")?;
        let bias = read_f32_finite(data, cursor, channels, "layernorm.bias")?;
        Ok(Self {
            channels,
            weight,
            bias,
            eps,
        })
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        write_f32_slice(out, &self.weight);
        write_f32_slice(out, &self.bias);
    }

    /// Normalize frame-major `[t_frames, channels]` row-by-row into `out`.
    pub fn forward_into(&self, input: &[f32], t_frames: usize, out: &mut [f32]) {
        let c = self.channels;
        debug_assert_eq!(input.len(), t_frames * c);
        debug_assert_eq!(out.len(), t_frames * c);
        if t_frames == 0 || c == 0 {
            return;
        }
        let inv_c = 1.0f32 / (c as f32);
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            let c_vec4 = c & !3;
            let wp = self.weight.as_ptr();
            let bp = self.bias.as_ptr();
            let ip = input.as_ptr();
            let op = out.as_mut_ptr();
            // SAFETY: Shapes checked above; disjoint `input`/`out`; AdvSIMD/NEON mandatory.
            unsafe {
                for t in 0..t_frames {
                    let src = ip.add(t * c);
                    let dst = op.add(t * c);
                    let mut s0 = vdupq_n_f32(0.0);
                    let mut ch = 0usize;
                    while ch < c_vec4 {
                        s0 = vaddq_f32(s0, vld1q_f32(src.add(ch)));
                        ch += 4;
                    }
                    let mut sum = vaddvq_f32(s0);
                    while ch < c {
                        sum += *src.add(ch);
                        ch += 1;
                    }
                    let mean = sum * inv_c;
                    let mean_v = vdupq_n_f32(mean);
                    let mut v0 = vdupq_n_f32(0.0);
                    ch = 0;
                    while ch < c_vec4 {
                        let d = vsubq_f32(vld1q_f32(src.add(ch)), mean_v);
                        v0 = vfmaq_f32(v0, d, d);
                        ch += 4;
                    }
                    let mut var_sum = vaddvq_f32(v0);
                    while ch < c {
                        let d = *src.add(ch) - mean;
                        var_sum += d * d;
                        ch += 1;
                    }
                    let inv_std = 1.0 / (var_sum * inv_c + self.eps).sqrt();
                    let inv_std_v = vdupq_n_f32(inv_std);
                    ch = 0;
                    while ch < c_vec4 {
                        let norm = vmulq_f32(vsubq_f32(vld1q_f32(src.add(ch)), mean_v), inv_std_v);
                        vst1q_f32(dst.add(ch), vfmaq_f32(vld1q_f32(bp.add(ch)), norm, vld1q_f32(wp.add(ch))));
                        ch += 4;
                    }
                    while ch < c {
                        *dst.add(ch) = (*src.add(ch) - mean) * inv_std * *wp.add(ch) + *bp.add(ch);
                        ch += 1;
                    }
                }
            }
            return;
        }
        #[cfg(not(target_arch = "aarch64"))]
        for t in 0..t_frames {
            let src = &input[t * c..(t + 1) * c];
            let dst = &mut out[t * c..(t + 1) * c];
            let mut sum = 0.0f32;
            for &x in src {
                sum += x;
            }
            let mean = sum * inv_c;
            let mut var_sum = 0.0f32;
            for &x in src {
                let d = x - mean;
                var_sum += d * d;
            }
            let inv_std = 1.0 / (var_sum * inv_c + self.eps).sqrt();
            for ch in 0..c {
                dst[ch] = (src[ch] - mean) * inv_std * self.weight[ch] + self.bias[ch];
            }
        }
    }

    /// Normalize frame-major `[t_frames, channels]` in place.
    pub fn forward_inplace(&self, buf: &mut [f32], t_frames: usize) {
        let c = self.channels;
        debug_assert_eq!(buf.len(), t_frames * c);
        if t_frames == 0 || c == 0 {
            return;
        }
        let inv_c = 1.0f32 / (c as f32);
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            let c_vec4 = c & !3;
            let wp = self.weight.as_ptr();
            let bp = self.bias.as_ptr();
            let mp = buf.as_mut_ptr();
            // SAFETY: Shapes checked above; AdvSIMD/NEON mandatory on `aarch64`.
            unsafe {
                for t in 0..t_frames {
                    let row = mp.add(t * c);
                    let mut s0 = vdupq_n_f32(0.0);
                    let mut ch = 0usize;
                    while ch < c_vec4 {
                        s0 = vaddq_f32(s0, vld1q_f32(row.add(ch)));
                        ch += 4;
                    }
                    let mut sum = vaddvq_f32(s0);
                    while ch < c {
                        sum += *row.add(ch);
                        ch += 1;
                    }
                    let mean = sum * inv_c;
                    let mean_v = vdupq_n_f32(mean);
                    let mut v0 = vdupq_n_f32(0.0);
                    ch = 0;
                    while ch < c_vec4 {
                        let d = vsubq_f32(vld1q_f32(row.add(ch)), mean_v);
                        v0 = vfmaq_f32(v0, d, d);
                        ch += 4;
                    }
                    let mut var_sum = vaddvq_f32(v0);
                    while ch < c {
                        let d = *row.add(ch) - mean;
                        var_sum += d * d;
                        ch += 1;
                    }
                    let inv_std = 1.0 / (var_sum * inv_c + self.eps).sqrt();
                    let inv_std_v = vdupq_n_f32(inv_std);
                    ch = 0;
                    while ch < c_vec4 {
                        let norm = vmulq_f32(vsubq_f32(vld1q_f32(row.add(ch)), mean_v), inv_std_v);
                        vst1q_f32(row.add(ch), vfmaq_f32(vld1q_f32(bp.add(ch)), norm, vld1q_f32(wp.add(ch))));
                        ch += 4;
                    }
                    while ch < c {
                        *row.add(ch) = (*row.add(ch) - mean) * inv_std * *wp.add(ch) + *bp.add(ch);
                        ch += 1;
                    }
                }
            }
            return;
        }
        #[cfg(not(target_arch = "aarch64"))]
        for t in 0..t_frames {
            let row = &mut buf[t * c..(t + 1) * c];
            let mut sum = 0.0f32;
            for &x in row.iter() {
                sum += x;
            }
            let mean = sum * inv_c;
            let mut var_sum = 0.0f32;
            for &x in row.iter() {
                let d = x - mean;
                var_sum += d * d;
            }
            let inv_std = 1.0 / (var_sum * inv_c + self.eps).sqrt();
            for ch in 0..c {
                row[ch] = (row[ch] - mean) * inv_std * self.weight[ch] + self.bias[ch];
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Linear {
    pub in_features: usize,
    pub out_features: usize,
    /// Row-major `[out_features, in_features]` matching PyTorch `nn.Linear`.
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Linear {
    pub fn read(
        data: &[u8],
        cursor: &mut usize,
        in_features: usize,
        out_features: usize,
        is_f16: bool,
        name: &str,
    ) -> Result<Self, String> {
        let n = checked_mul(out_features, in_features, name)?;
        let weight = read_weight_vec(data, cursor, n, is_f16, &format!("{name}.weight"))?;
        let bias = read_f32_finite(data, cursor, out_features, &format!("{name}.bias"))?;
        Ok(Self {
            in_features,
            out_features,
            weight,
            bias,
        })
    }

    pub fn write(&self, out: &mut Vec<u8>, is_f16: bool) {
        write_weight_slice(out, &self.weight, is_f16);
        write_f32_slice(out, &self.bias);
    }

    /// Frame-major projection `[t_frames, in_features]` -> `[t_frames, out_features]`.
    /// Dispatches to Apple Silicon AMX (`Accelerate.framework` `cblas_sgemm$NEWLAPACK`) on
    /// macOS above threshold, cache-blocked 4x4 AArch64 NEON `vfmaq_f32` micro-kernel on
    /// `aarch64`, and portable scalar fallback elsewhere.
    pub fn forward_into(&self, input: &[f32], t_frames: usize, out: &mut [f32]) {
        let in_f = self.in_features;
        let out_f = self.out_features;
        debug_assert_eq!(input.len(), t_frames * in_f);
        debug_assert_eq!(out.len(), t_frames * out_f);
        if t_frames == 0 || out_f == 0 {
            return;
        }
        if in_f == 0 {
            for t in 0..t_frames {
                out[t * out_f..(t + 1) * out_f].copy_from_slice(&self.bias);
            }
            return;
        }
        if try_amx_gemm_nt_f32(input, &self.weight, t_frames, out_f, in_f, 1.0, out) {
            add_bias_rows_inplace(out, &self.bias, t_frames, out_f);
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            linear_neon_4x4_f32(input, &self.weight, &self.bias, t_frames, in_f, out_f, out);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            linear_scalar_into(input, &self.weight, &self.bias, t_frames, in_f, out_f, out);
        }
    }

    #[cfg(test)]
    fn forward_scalar_into(&self, input: &[f32], t_frames: usize, out: &mut [f32]) {
        linear_scalar_into(
            input,
            &self.weight,
            &self.bias,
            t_frames,
            self.in_features,
            self.out_features,
            out,
        );
    }
}

/// Depthwise 1D convolution (`groups = channels`, symmetric zero padding `kernel / 2`),
/// matching `torch.nn.Conv1d(c, c, kernel_size=k, padding=k//2, groups=c)`.
#[derive(Clone, Debug, PartialEq)]
pub struct DepthwiseConv1d {
    pub channels: usize,
    pub kernel: usize,
    pub padding: usize,
    /// Layout `[channels, kernel]`.
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl DepthwiseConv1d {
    pub fn read(
        data: &[u8],
        cursor: &mut usize,
        channels: usize,
        kernel: usize,
        is_f16: bool,
        name: &str,
    ) -> Result<Self, String> {
        let n = checked_mul(channels, kernel, name)?;
        let weight = read_weight_vec(data, cursor, n, is_f16, &format!("{name}.weight"))?;
        let bias = read_f32_finite(data, cursor, channels, &format!("{name}.bias"))?;
        Ok(Self {
            channels,
            kernel,
            padding: kernel / 2,
            weight,
            bias,
        })
    }

    pub fn write(&self, out: &mut Vec<u8>, is_f16: bool) {
        write_weight_slice(out, &self.weight, is_f16);
        write_f32_slice(out, &self.bias);
    }

    /// Frame-major depthwise convolution `[t_frames, channels]` -> `[t_frames, channels]`.
    /// Transposes `[C, K]` kernel into an L1-resident `[K, C]` scratch buffer so the inner
    /// channel loop is contiguous and NEON `vfmaq_f32`-vectorized.
    pub fn forward_frame_major_into(&self, input: &[f32], t_frames: usize, out: &mut [f32]) {
        let c = self.channels;
        let k = self.kernel;
        let pad = self.padding;
        debug_assert_eq!(input.len(), t_frames * c);
        debug_assert_eq!(out.len(), t_frames * c);
        if t_frames == 0 || c == 0 {
            return;
        }
        thread_local! {
            static DW_W_KC: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        DW_W_KC.with(|cell| {
            let mut w_kc = cell.borrow_mut();
            let kc = k * c;
            if w_kc.len() < kc {
                w_kc.resize(kc, 0.0);
            }
            let wk = &mut w_kc[..kc];
            for ch in 0..c {
                let w_row = &self.weight[ch * k..(ch + 1) * k];
                for ki in 0..k {
                    wk[ki * c + ch] = w_row[ki];
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                use std::arch::aarch64::*;
                let c_vec16 = c & !15;
                let c_vec4 = c & !3;
                let ip = input.as_ptr();
                let wp = wk.as_ptr();
                let op = out.as_mut_ptr();
                // SAFETY: Shapes verified above; `wk.len() == k * c`; AdvSIMD/NEON mandatory.
                unsafe {
                    for t in 0..t_frames {
                        let y = &mut out[t * c..(t + 1) * c];
                        y.copy_from_slice(&self.bias);
                        let yp = op.add(t * c);
                        for ki in 0..k {
                            let src_t = t as isize + ki as isize - pad as isize;
                            if src_t < 0 || src_t >= t_frames as isize {
                                continue;
                            }
                            let xp = ip.add((src_t as usize) * c);
                            let w_ki = wp.add(ki * c);
                            let mut ch = 0usize;
                            while ch < c_vec16 {
                                vst1q_f32(yp.add(ch), vfmaq_f32(vld1q_f32(yp.add(ch)), vld1q_f32(xp.add(ch)), vld1q_f32(w_ki.add(ch))));
                                vst1q_f32(yp.add(ch + 4), vfmaq_f32(vld1q_f32(yp.add(ch + 4)), vld1q_f32(xp.add(ch + 4)), vld1q_f32(w_ki.add(ch + 4))));
                                vst1q_f32(yp.add(ch + 8), vfmaq_f32(vld1q_f32(yp.add(ch + 8)), vld1q_f32(xp.add(ch + 8)), vld1q_f32(w_ki.add(ch + 8))));
                                vst1q_f32(yp.add(ch + 12), vfmaq_f32(vld1q_f32(yp.add(ch + 12)), vld1q_f32(xp.add(ch + 12)), vld1q_f32(w_ki.add(ch + 12))));
                                ch += 16;
                            }
                            while ch < c_vec4 {
                                vst1q_f32(yp.add(ch), vfmaq_f32(vld1q_f32(yp.add(ch)), vld1q_f32(xp.add(ch)), vld1q_f32(w_ki.add(ch))));
                                ch += 4;
                            }
                            while ch < c {
                                *yp.add(ch) += *xp.add(ch) * *w_ki.add(ch);
                                ch += 1;
                            }
                        }
                    }
                }
                return;
            }
            #[cfg(not(target_arch = "aarch64"))]
            for t in 0..t_frames {
                let y = &mut out[t * c..(t + 1) * c];
                y.copy_from_slice(&self.bias);
                for ki in 0..k {
                    let src_t = t as isize + ki as isize - pad as isize;
                    if src_t < 0 || src_t >= t_frames as isize {
                        continue;
                    }
                    let x = &input[(src_t as usize) * c..((src_t as usize) + 1) * c];
                    let w_ki = &wk[ki * c..(ki + 1) * c];
                    for ch in 0..c {
                        y[ch] += x[ch] * w_ki[ch];
                    }
                }
            }
        });
    }
}

/// Precompute RoPE cosine and sine tables `[t_frames, head_dim / 2]` for `theta`.
pub fn precompute_rope(t_frames: usize, head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut inv_freq = Vec::with_capacity(half);
    for i in 0..half {
        inv_freq.push(theta.powf(-((2 * i) as f32) / (head_dim as f32)));
    }
    let mut cos_tab = Vec::with_capacity(t_frames * half);
    let mut sin_tab = Vec::with_capacity(t_frames * half);
    for t in 0..t_frames {
        let tf = t as f32;
        for &freq in &inv_freq {
            let ang = tf * freq;
            cos_tab.push(ang.cos());
            sin_tab.push(ang.sin());
        }
    }
    (cos_tab, sin_tab)
}

/// Rotate one consecutive pair `(x0, x1)` by `(cos, sin)`.
#[inline]
#[must_use]
pub fn apply_rope_pair(x0: f32, x1: f32, cos: f32, sin: f32) -> (f32, f32) {
    (x0 * cos - x1 * sin, x0 * sin + x1 * cos)
}

/// Pre-allocated reusable workspace shared across Conformer blocks and ODE steps.
struct FlowScratch {
    t_emb: Vec<f32>,
    x_in: Vec<f32>,
    v_fm: Vec<f32>,
    norm_buf: Vec<f32>,
    qkv: Vec<f32>,
    ctx: Vec<f32>,
    proj_out: Vec<f32>,
    pw1_out: Vec<f32>,
    glu_out: Vec<f32>,
    dw_out: Vec<f32>,
    ffn_hidden: Vec<f32>,
    q_rot: Vec<f32>,
    k_rot: Vec<f32>,
    scores: Vec<f32>,
}

impl FlowScratch {
    fn new(
        t_frames: usize,
        t_dim: usize,
        in_dim: usize,
        d_model: usize,
        ff_dim: usize,
        n_mels: usize,
        head_dim: usize,
    ) -> Self {
        let td = t_frames * d_model;
        let use_full_scores = cfg!(target_os = "macos")
            && t_frames > 0
            && head_dim >= 16
            && t_frames >= 16
            && t_frames.saturating_mul(t_frames).saturating_mul(head_dim) >= AMX_MIN_MACS;
        let scores_len = if use_full_scores {
            t_frames * t_frames
        } else {
            t_frames
        };
        Self {
            t_emb: vec![0.0f32; t_dim],
            x_in: vec![0.0f32; t_frames * in_dim],
            v_fm: vec![0.0f32; t_frames * n_mels],
            norm_buf: vec![0.0f32; td],
            qkv: vec![0.0f32; td * 3],
            ctx: vec![0.0f32; td],
            proj_out: vec![0.0f32; td],
            pw1_out: vec![0.0f32; td * 2],
            glu_out: vec![0.0f32; td],
            dw_out: vec![0.0f32; td],
            ffn_hidden: vec![0.0f32; t_frames * ff_dim],
            q_rot: vec![0.0f32; t_frames * head_dim],
            k_rot: vec![0.0f32; t_frames * head_dim],
            scores: vec![0.0f32; scores_len],
        }
    }
}

/// Multi-head scaled dot-product attention with RoPE applied to `Q` and `K`.
///
/// - `qkv`: frame-major `[t_frames, 3 * d_model]`
/// - `valid_mask`: optional per-frame key mask (`true` = valid, `false` = masked out)
/// - `out`: frame-major `[t_frames, d_model]`
#[allow(clippy::too_many_arguments)]
pub fn rope_multi_head_attention_into(
    qkv: &[f32],
    t_frames: usize,
    d_model: usize,
    n_heads: usize,
    rope_cos: &[f32],
    rope_sin: &[f32],
    valid_mask: Option<&[bool]>,
    out: &mut [f32],
) {
    if t_frames == 0 || d_model == 0 {
        return;
    }
    let head_dim = d_model / n_heads;
    let mut q_rot = vec![0.0f32; t_frames * head_dim];
    let mut k_rot = vec![0.0f32; t_frames * head_dim];
    let use_full_scores = cfg!(target_os = "macos")
        && head_dim >= 16
        && t_frames >= 16
        && t_frames.saturating_mul(t_frames).saturating_mul(head_dim) >= AMX_MIN_MACS;
    let mut scores = vec![0.0f32; if use_full_scores { t_frames * t_frames } else { t_frames }];
    rope_multi_head_attention_with_scratch(
        qkv,
        t_frames,
        d_model,
        n_heads,
        rope_cos,
        rope_sin,
        valid_mask,
        &mut q_rot,
        &mut k_rot,
        &mut scores,
        out,
    );
}

#[allow(clippy::too_many_arguments)]
fn rope_multi_head_attention_with_scratch(
    qkv: &[f32],
    t_frames: usize,
    d_model: usize,
    n_heads: usize,
    rope_cos: &[f32],
    rope_sin: &[f32],
    valid_mask: Option<&[bool]>,
    q_rot: &mut [f32],
    k_rot: &mut [f32],
    scores: &mut [f32],
    out: &mut [f32],
) {
    let head_dim = d_model / n_heads;
    let half_dim = head_dim / 2;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let stride_qkv = 3 * d_model;
    debug_assert_eq!(qkv.len(), t_frames * stride_qkv);
    debug_assert_eq!(out.len(), t_frames * d_model);
    debug_assert_eq!(q_rot.len(), t_frames * head_dim);
    debug_assert_eq!(k_rot.len(), t_frames * head_dim);
    if t_frames == 0 || d_model == 0 {
        return;
    }

    let use_amx = cfg!(target_os = "macos")
        && head_dim >= 16
        && t_frames >= 16
        && t_frames.saturating_mul(t_frames).saturating_mul(head_dim) >= AMX_MIN_MACS
        && scores.len() >= t_frames * t_frames;

    for h in 0..n_heads {
        let h_off = h * head_dim;

        // Rotate Q and K for this head.
        for t in 0..t_frames {
            let src = t * stride_qkv;
            let dst = t * head_dim;
            let c_row = &rope_cos[t * half_dim..(t + 1) * half_dim];
            let s_row = &rope_sin[t * half_dim..(t + 1) * half_dim];
            for i in 0..half_dim {
                let (qy0, qy1) = apply_rope_pair(
                    qkv[src + h_off + 2 * i],
                    qkv[src + h_off + 2 * i + 1],
                    c_row[i],
                    s_row[i],
                );
                q_rot[dst + 2 * i] = qy0;
                q_rot[dst + 2 * i + 1] = qy1;

                let (ky0, ky1) = apply_rope_pair(
                    qkv[src + d_model + h_off + 2 * i],
                    qkv[src + d_model + h_off + 2 * i + 1],
                    c_row[i],
                    s_row[i],
                );
                k_rot[dst + 2 * i] = ky0;
                k_rot[dst + 2 * i + 1] = ky1;
            }
        }

        #[cfg(target_os = "macos")]
        if use_amx {
            let t2 = t_frames * t_frames;
            let score_mat = &mut scores[..t2];
            if try_amx_gemm_nt_f32(q_rot, k_rot, t_frames, t_frames, head_dim, scale, score_mat) {
                for qt in 0..t_frames {
                    let row = &mut score_mat[qt * t_frames..(qt + 1) * t_frames];
                    if let Some(mask) = valid_mask {
                        for kt in 0..t_frames {
                            if !mask[kt] {
                                row[kt] = f32::NEG_INFINITY;
                            }
                        }
                    }
                    softmax_row_inplace(row);
                }
                if let (Ok(t_i), Ok(hd_i), Ok(lda_v_i), Ok(ldc_i)) = (
                    i32::try_from(t_frames),
                    i32::try_from(head_dim),
                    i32::try_from(stride_qkv),
                    i32::try_from(d_model),
                ) {
                    // SAFETY: `score_mat` is `[T, T]`, `V` starts at `qkv[2*d_model + h_off]`
                    // with row stride `3*d_model` and width `head_dim`, and `out` starts at
                    // `out[h_off]` with row stride `d_model` and width `head_dim`.
                    unsafe {
                        amx_gemm_nn_strided_f32(
                            score_mat.as_ptr(),
                            t_i,
                            qkv.as_ptr().add(2 * d_model + h_off),
                            lda_v_i,
                            out.as_mut_ptr().add(h_off),
                            ldc_i,
                            t_i,
                            hd_i,
                            t_i,
                            1.0,
                        );
                    }
                    continue;
                }
            }
        }
        let _ = use_amx;

        // Scalar/NEON row-by-row fallback (small T or non-macOS).
        let row_scores = &mut scores[..t_frames];
        for qt in 0..t_frames {
            let q_vec = &q_rot[qt * head_dim..(qt + 1) * head_dim];
            for kt in 0..t_frames {
                if let Some(mask) = valid_mask {
                    if !mask[kt] {
                        row_scores[kt] = f32::NEG_INFINITY;
                        continue;
                    }
                }
                let k_vec = &k_rot[kt * head_dim..(kt + 1) * head_dim];
                let mut dot = 0.0f32;
                for i in 0..head_dim {
                    dot += q_vec[i] * k_vec[i];
                }
                row_scores[kt] = dot * scale;
            }
            softmax_row_inplace(row_scores);

            let dst = &mut out[qt * d_model + h_off..qt * d_model + h_off + head_dim];
            dst.fill(0.0);
            for (kt, &p) in row_scores.iter().enumerate() {
                if p == 0.0 {
                    continue;
                }
                let v_vec = &qkv[kt * stride_qkv + 2 * d_model + h_off
                    ..kt * stride_qkv + 2 * d_model + h_off + head_dim];
                for i in 0..head_dim {
                    dst[i] += p * v_vec[i];
                }
            }
        }
    }
}

/// Pre-LN RoPE Conformer block matching `FlowConformerBlock`:
/// 1. RoPE Multi-Head Self-Attention + residual
/// 2. GLU Pointwise-1 -> masked Depthwise Conv -> LayerNorm -> SiLU -> Pointwise-2 + residual
/// 3. GELU-tanh FFN + residual (+ optional trailing `valid_mask` zeroing)
#[derive(Clone, Debug, PartialEq)]
pub struct ConformerBlock {
    pub attn_norm: LayerNorm,
    pub qkv_proj: Linear,
    pub out_proj: Linear,
    pub conv_norm: LayerNorm,
    pub conv_pw1: Linear,
    pub conv_dw: DepthwiseConv1d,
    pub conv_ln: LayerNorm,
    pub conv_pw2: Linear,
    pub ffn_norm: LayerNorm,
    pub ffn_w1: Linear,
    pub ffn_w2: Linear,
}

impl ConformerBlock {
    pub fn read(
        data: &[u8],
        cursor: &mut usize,
        d_model: usize,
        ff_dim: usize,
        conv_k: usize,
        is_f16: bool,
        prefix: &str,
    ) -> Result<Self, String> {
        let attn_norm = LayerNorm::read(data, cursor, d_model, SPKFLOW1_LN_EPS)?;
        let qkv_proj = Linear::read(
            data,
            cursor,
            d_model,
            3 * d_model,
            is_f16,
            &format!("{prefix}.qkv_proj"),
        )?;
        let out_proj = Linear::read(
            data,
            cursor,
            d_model,
            d_model,
            is_f16,
            &format!("{prefix}.out_proj"),
        )?;

        let conv_norm = LayerNorm::read(data, cursor, d_model, SPKFLOW1_LN_EPS)?;
        let conv_pw1 = Linear::read(
            data,
            cursor,
            d_model,
            2 * d_model,
            is_f16,
            &format!("{prefix}.conv_pw1"),
        )?;
        let conv_dw = DepthwiseConv1d::read(
            data,
            cursor,
            d_model,
            conv_k,
            is_f16,
            &format!("{prefix}.conv_dw"),
        )?;
        let conv_ln = LayerNorm::read(data, cursor, d_model, SPKFLOW1_LN_EPS)?;
        let conv_pw2 = Linear::read(
            data,
            cursor,
            d_model,
            d_model,
            is_f16,
            &format!("{prefix}.conv_pw2"),
        )?;

        let ffn_norm = LayerNorm::read(data, cursor, d_model, SPKFLOW1_LN_EPS)?;
        let ffn_w1 = Linear::read(
            data,
            cursor,
            d_model,
            ff_dim,
            is_f16,
            &format!("{prefix}.ffn_w1"),
        )?;
        let ffn_w2 = Linear::read(
            data,
            cursor,
            ff_dim,
            d_model,
            is_f16,
            &format!("{prefix}.ffn_w2"),
        )?;

        Ok(Self {
            attn_norm,
            qkv_proj,
            out_proj,
            conv_norm,
            conv_pw1,
            conv_dw,
            conv_ln,
            conv_pw2,
            ffn_norm,
            ffn_w1,
            ffn_w2,
        })
    }

    pub fn write(&self, out: &mut Vec<u8>, is_f16: bool) {
        self.attn_norm.write(out);
        self.qkv_proj.write(out, is_f16);
        self.out_proj.write(out, is_f16);

        self.conv_norm.write(out);
        self.conv_pw1.write(out, is_f16);
        self.conv_dw.write(out, is_f16);
        self.conv_ln.write(out);
        self.conv_pw2.write(out, is_f16);

        self.ffn_norm.write(out);
        self.ffn_w1.write(out, is_f16);
        self.ffn_w2.write(out, is_f16);
    }

    /// Forward pass in place on frame-major `h [t_frames, d_model]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_inplace(
        &self,
        h: &mut [f32],
        t_frames: usize,
        n_heads: usize,
        rope_cos: &[f32],
        rope_sin: &[f32],
        valid_mask: Option<&[bool]>,
    ) {
        let d_model = self.attn_norm.channels;
        let ff_dim = self.ffn_w1.out_features;
        if t_frames == 0 || d_model == 0 {
            return;
        }
        let head_dim = d_model / n_heads;
        let mut scratch = FlowScratch::new(t_frames, 0, 0, d_model, ff_dim, 0, head_dim);
        self.forward_inplace_with_scratch(
            h,
            t_frames,
            n_heads,
            rope_cos,
            rope_sin,
            valid_mask,
            &mut scratch,
        );
    }

    /// Allocation-free Conformer block forward pass reusing caller-owned `FlowScratch`.
    #[allow(clippy::too_many_arguments)]
    fn forward_inplace_with_scratch(
        &self,
        h: &mut [f32],
        t_frames: usize,
        n_heads: usize,
        rope_cos: &[f32],
        rope_sin: &[f32],
        valid_mask: Option<&[bool]>,
        sc: &mut FlowScratch,
    ) {
        let d_model = self.attn_norm.channels;
        let td = t_frames * d_model;
        debug_assert_eq!(h.len(), td);
        if t_frames == 0 || d_model == 0 {
            return;
        }

        // 1. Pre-LN RoPE Multi-Head Self-Attention + Residual
        self.attn_norm.forward_into(h, t_frames, &mut sc.norm_buf);
        self.qkv_proj.forward_into(&sc.norm_buf, t_frames, &mut sc.qkv);
        rope_multi_head_attention_with_scratch(
            &sc.qkv,
            t_frames,
            d_model,
            n_heads,
            rope_cos,
            rope_sin,
            valid_mask,
            &mut sc.q_rot,
            &mut sc.k_rot,
            &mut sc.scores,
            &mut sc.ctx,
        );
        self.out_proj.forward_into(&sc.ctx, t_frames, &mut sc.proj_out);
        add_slice_inplace(h, &sc.proj_out);

        // 2. Pre-LN GLU Depthwise Convolution + Residual
        self.conv_norm.forward_into(h, t_frames, &mut sc.norm_buf);
        self.conv_pw1.forward_into(&sc.norm_buf, t_frames, &mut sc.pw1_out);
        for t in 0..t_frames {
            let keep = valid_mask.map_or(true, |m| m[t]);
            let src = &sc.pw1_out[t * 2 * d_model..(t + 1) * 2 * d_model];
            let dst = &mut sc.glu_out[t * d_model..(t + 1) * d_model];
            glu_row_masked_into(src, dst, d_model, keep);
        }
        self.conv_dw
            .forward_frame_major_into(&sc.glu_out, t_frames, &mut sc.dw_out);
        self.conv_ln.forward_inplace(&mut sc.dw_out, t_frames);
        silu_inplace(&mut sc.dw_out);
        self.conv_pw2.forward_into(&sc.dw_out, t_frames, &mut sc.proj_out);
        add_slice_inplace(h, &sc.proj_out);

        // 3. Pre-LN GELU-tanh FFN + Residual
        self.ffn_norm.forward_into(h, t_frames, &mut sc.norm_buf);
        self.ffn_w1.forward_into(&sc.norm_buf, t_frames, &mut sc.ffn_hidden);
        gelu_tanh_inplace(&mut sc.ffn_hidden);
        self.ffn_w2.forward_into(&sc.ffn_hidden, t_frames, &mut sc.proj_out);
        add_slice_inplace(h, &sc.proj_out);
        if let Some(mask) = valid_mask {
            for t in 0..t_frames {
                if !mask[t] {
                    h[t * d_model..(t + 1) * d_model].fill(0.0);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// `SPKFLOW1` Header, Parameterized Layout & Verified Binary Model File
// ---------------------------------------------------------------------------

/// Locked architecture tensor layout options for [`SpeechFlow128ModelFile`].
///
/// [`TensorLayoutSpec::default`] matches the locked W3-1 `SPKFLOW1` binary
/// contract (`t_emb_dim = 32`, `ph_dim = 32`, `st_dim = 8`, `spk_proj_dim = 64`,
/// `f16_weights = true`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorLayoutSpec {
    /// Sinusoidal flow-time embedding width (locked to `32` in `SPKFLOW1`).
    pub t_emb_dim: usize,
    /// Phoneme embedding width (locked to `32` in `SPKFLOW1`).
    pub ph_dim: usize,
    /// Stress embedding width (locked to `8` in `SPKFLOW1`).
    pub st_dim: usize,
    /// Speaker projection width (locked to `64` in `SPKFLOW1`).
    pub spk_proj_dim: usize,
    /// If `true`, dense weights & embeddings are stored as IEEE-754 `f16` (biases, LN, stats `f32`).
    pub f16_weights: bool,
}

impl Default for TensorLayoutSpec {
    fn default() -> Self {
        Self {
            t_emb_dim: SPKFLOW1_T_EMB_DIM,
            ph_dim: SPKFLOW1_PH_DIM,
            st_dim: SPKFLOW1_ST_DIM,
            spk_proj_dim: SPKFLOW1_SPK_PROJ_DIM,
            f16_weights: true,
        }
    }
}

impl TensorLayoutSpec {
    pub fn validate(&self) -> Result<(), String> {
        if self.t_emb_dim == 0 || self.t_emb_dim > MAX_T_EMB_DIM || self.t_emb_dim % 2 != 0 {
            return Err(format!(
                "SPKFLOW1 invalid layout t_emb_dim={} (expected even 2..={MAX_T_EMB_DIM})",
                self.t_emb_dim
            ));
        }
        if self.ph_dim == 0 || self.ph_dim > MAX_PH_DIM {
            return Err(format!(
                "SPKFLOW1 invalid layout ph_dim={} (expected 1..={MAX_PH_DIM})",
                self.ph_dim
            ));
        }
        if self.st_dim == 0 || self.st_dim > MAX_ST_DIM {
            return Err(format!(
                "SPKFLOW1 invalid layout st_dim={} (expected 1..={MAX_ST_DIM})",
                self.st_dim
            ));
        }
        if self.spk_proj_dim == 0 || self.spk_proj_dim > MAX_SPK_PROJ_DIM {
            return Err(format!(
                "SPKFLOW1 invalid layout spk_proj_dim={} (expected 1..={MAX_SPK_PROJ_DIM})",
                self.spk_proj_dim
            ));
        }
        Ok(())
    }
}

/// Exact 56-byte `<8s12I` header of an `SPKFLOW1` binary file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeechFlow128Header {
    pub vocab_size: u32,
    pub n_stress: u32,
    pub speaker_dim: u32,
    pub d_model: u32,
    pub n_heads: u32,
    pub ff_dim: u32,
    pub conv_k: u32,
    pub n_layers: u32,
    pub n_mels: u32,
    pub sample_rate: u32,
    pub hop_length: u32,
    pub flags: u32,
}

impl Default for SpeechFlow128Header {
    fn default() -> Self {
        Self {
            vocab_size: 42,
            n_stress: 4,
            speaker_dim: 256,
            d_model: 256,
            n_heads: 4,
            ff_dim: 768,
            conv_k: 15,
            n_layers: 6,
            n_mels: 128,
            sample_rate: 48_000,
            hop_length: 240,
            flags: SPKFLOW1_FLAGS_NONE,
        }
    }
}

impl SpeechFlow128Header {
    /// Parse the 56-byte `<8s12I` header from the front of `payload`.
    pub fn from_bytes(payload: &[u8]) -> Result<Self, String> {
        if payload.len() < SPKFLOW1_HEADER_BYTES {
            return Err(format!(
                "SPKFLOW1 header too short: {} bytes (expected {SPKFLOW1_HEADER_BYTES})",
                payload.len()
            ));
        }
        if &payload[0..8] != SPKFLOW1_MAGIC {
            return Err(format!("SPKFLOW1 invalid magic: {:?}", &payload[0..8]));
        }
        let rd = |off: usize| -> u32 {
            u32::from_le_bytes([
                payload[off],
                payload[off + 1],
                payload[off + 2],
                payload[off + 3],
            ])
        };
        let hdr = Self {
            vocab_size: rd(8),
            n_stress: rd(12),
            speaker_dim: rd(16),
            d_model: rd(20),
            n_heads: rd(24),
            ff_dim: rd(28),
            conv_k: rd(32),
            n_layers: rd(36),
            n_mels: rd(40),
            sample_rate: rd(44),
            hop_length: rd(48),
            flags: rd(52),
        };
        hdr.validate()?;
        Ok(hdr)
    }

    /// Serialize this header as an exact 56-byte `<8s12I` little-endian array.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; SPKFLOW1_HEADER_BYTES] {
        let mut buf = [0u8; SPKFLOW1_HEADER_BYTES];
        buf[0..8].copy_from_slice(SPKFLOW1_MAGIC);
        let fields = [
            self.vocab_size,
            self.n_stress,
            self.speaker_dim,
            self.d_model,
            self.n_heads,
            self.ff_dim,
            self.conv_k,
            self.n_layers,
            self.n_mels,
            self.sample_rate,
            self.hop_length,
            self.flags,
        ];
        for (i, &val) in fields.iter().enumerate() {
            let off = 8 + i * 4;
            buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
        buf
    }

    /// Validate all dimensions, divisibility, parity, flags, and safety bounds.
    pub fn validate(&self) -> Result<(), String> {
        let check = |name: &str, val: u32, max: u32| -> Result<(), String> {
            if val == 0 || val > max {
                Err(format!("SPKFLOW1 invalid {name}={val} (expected 1..={max})"))
            } else {
                Ok(())
            }
        };
        check("vocab_size", self.vocab_size, MAX_VOCAB_SIZE)?;
        check("n_stress", self.n_stress, MAX_N_STRESS)?;
        check("speaker_dim", self.speaker_dim, MAX_SPEAKER_DIM)?;
        check("d_model", self.d_model, MAX_D_MODEL)?;
        check("n_heads", self.n_heads, MAX_N_HEADS)?;
        check("ff_dim", self.ff_dim, MAX_FF_DIM)?;
        check("conv_k", self.conv_k, MAX_CONV_K)?;
        check("n_layers", self.n_layers, MAX_N_LAYERS)?;
        check("n_mels", self.n_mels, MAX_N_MELS)?;
        check("sample_rate", self.sample_rate, MAX_SAMPLE_RATE)?;
        check("hop_length", self.hop_length, MAX_HOP_LENGTH)?;

        if self.flags != SPKFLOW1_FLAGS_NONE {
            return Err(format!(
                "SPKFLOW1 unsupported flags={} (expected {SPKFLOW1_FLAGS_NONE})",
                self.flags
            ));
        }
        if self.d_model % self.n_heads != 0 {
            return Err(format!(
                "SPKFLOW1 invalid: d_model ({}) % n_heads ({}) != 0",
                self.d_model, self.n_heads
            ));
        }
        let head_dim = self.d_model / self.n_heads;
        if head_dim % 2 != 0 {
            return Err(format!(
                "SPKFLOW1 invalid: head_dim ({head_dim}) must be even for RoPE"
            ));
        }
        if self.conv_k % 2 != 1 {
            return Err(format!(
                "SPKFLOW1 invalid: conv_k ({}) must be odd for symmetric padding",
                self.conv_k
            ));
        }
        Ok(())
    }

    #[inline]
    #[must_use]
    pub fn head_dim(&self) -> usize {
        (self.d_model / self.n_heads) as usize
    }

    /// Time-invariant per-frame conditioning width: `ph_dim + st_dim + spk_proj_dim + 3`.
    #[inline]
    pub fn cond_dim(&self, layout: TensorLayoutSpec) -> Result<usize, String> {
        let a = checked_add(layout.ph_dim, layout.st_dim, "cond_dim")?;
        let b = checked_add(a, layout.spk_proj_dim, "cond_dim")?;
        checked_add(b, SPKFLOW1_COND_SCALARS, "cond_dim")
    }

    /// Per-frame Conformer input width: `n_mels + t_emb_dim + cond_dim`.
    #[inline]
    pub fn in_dim(&self, layout: TensorLayoutSpec) -> Result<usize, String> {
        let cond = self.cond_dim(layout)?;
        let a = checked_add(self.n_mels as usize, layout.t_emb_dim, "in_dim")?;
        checked_add(a, cond, "in_dim")
    }

    /// Exact `(n_weight_scalars, n_f32_scalars)` encoded in the payload.
    pub fn expected_scalar_counts(&self, layout: TensorLayoutSpec) -> Result<(usize, usize), String> {
        self.validate()?;
        layout.validate()?;
        let nm = self.n_mels as usize;
        let vs = self.vocab_size as usize;
        let ns = self.n_stress as usize;
        let sp = self.speaker_dim as usize;
        let d = self.d_model as usize;
        let ff = self.ff_dim as usize;
        let k = self.conv_k as usize;
        let nl = self.n_layers as usize;
        let ph = layout.ph_dim;
        let st = layout.st_dim;
        let spp = layout.spk_proj_dim;
        let in_d = self.in_dim(layout)?;

        let mut n_w = 0usize;
        n_w = checked_add(n_w, checked_mul(vs, ph, "phoneme_emb")?, "n_w")?;
        n_w = checked_add(n_w, checked_mul(ns, st, "stress_emb")?, "n_w")?;
        n_w = checked_add(n_w, checked_mul(spp, sp, "speaker_proj.w")?, "n_w")?;
        n_w = checked_add(n_w, checked_mul(d, in_d, "in_proj.w")?, "n_w")?;
        let mut blk_w = 0usize;
        blk_w = checked_add(blk_w, checked_mul(3 * d, d, "qkv.w")?, "blk_w")?;
        blk_w = checked_add(blk_w, checked_mul(d, d, "out.w")?, "blk_w")?;
        blk_w = checked_add(blk_w, checked_mul(2 * d, d, "pw1.w")?, "blk_w")?;
        blk_w = checked_add(blk_w, checked_mul(d, k, "dw.w")?, "blk_w")?;
        blk_w = checked_add(blk_w, checked_mul(d, d, "pw2.w")?, "blk_w")?;
        blk_w = checked_add(blk_w, checked_mul(ff, d, "ff1.w")?, "blk_w")?;
        blk_w = checked_add(blk_w, checked_mul(d, ff, "ff2.w")?, "blk_w")?;
        n_w = checked_add(n_w, checked_mul(nl, blk_w, "blocks.w")?, "n_w")?;
        n_w = checked_add(n_w, checked_mul(nm, d, "out_proj.w")?, "n_w")?;

        let mut n_f = 0usize;
        // Stats: mel_mean, mel_std, energy_mean, energy_std
        n_f = checked_add(n_f, checked_add(checked_mul(2, nm, "mel_stats")?, 2, "stats")?, "n_f")?;
        // speaker_proj.b, in_proj.b, in_norm (w, b)
        n_f = checked_add(n_f, checked_add(spp, checked_mul(3, d, "in_f32")?, "n_f")?, "n_f")?;
        // Per block: attn_norm(2d) + qkv.b(3d) + out.b(d) + conv_norm(2d) + pw1.b(2d)
        //            + dw.b(d) + conv_ln(2d) + pw2.b(d) + ffn_norm(2d) + ff1.b(ff) + ff2.b(d)
        let blk_f = checked_add(checked_mul(17, d, "blk_f_d")?, ff, "blk_f")?;
        n_f = checked_add(n_f, checked_mul(nl, blk_f, "blocks.f")?, "n_f")?;
        // enc_norm (2d) + out_proj.b (nm)
        n_f = checked_add(n_f, checked_add(checked_mul(2, d, "enc_norm")?, nm, "out_b")?, "n_f")?;

        Ok((n_w, n_f))
    }

    /// Exact payload byte size (`header + tensors`, excluding 32-byte SHA-256 footer).
    pub fn expected_payload_bytes(&self, layout: TensorLayoutSpec) -> Result<usize, String> {
        let (n_w, n_f) = self.expected_scalar_counts(layout)?;
        let w_bytes = checked_mul(n_w, if layout.f16_weights { 2 } else { 4 }, "w_bytes")?;
        let f_bytes = checked_mul(n_f, 4, "f_bytes")?;
        checked_add(
            SPKFLOW1_HEADER_BYTES,
            checked_add(w_bytes, f_bytes, "tensor_bytes")?,
            "payload_bytes",
        )
    }

    /// Exact total file size including header, tensors, and 32-byte SHA-256 footer.
    pub fn expected_file_bytes(&self, layout: TensorLayoutSpec) -> Result<usize, String> {
        checked_add(
            self.expected_payload_bytes(layout)?,
            SPKFLOW1_SHA256_BYTES,
            "file_bytes",
        )
    }
}

/// Verified, decoded `SPKFLOW1` (`SpeechFlow128Conformer`) model container & runtime.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechFlow128ModelFile {
    pub header: SpeechFlow128Header,
    pub layout: TensorLayoutSpec,
    pub payload_sha256: [u8; 32],
    pub mel_mean: Vec<f32>,
    pub mel_std: Vec<f32>,
    pub energy_mean: f32,
    pub energy_std: f32,
    pub phoneme_emb: Vec<f32>,
    pub stress_emb: Vec<f32>,
    pub speaker_proj: Linear,
    pub in_proj: Linear,
    pub in_norm: LayerNorm,
    pub blocks: Vec<ConformerBlock>,
    pub enc_norm: LayerNorm,
    pub out_proj: Linear,
}

impl SpeechFlow128ModelFile {
    /// Load and strictly verify an `SPKFLOW1` binary buffer using the default layout.
    pub fn load_from_bytes(data: &[u8]) -> Result<Self, String> {
        Self::load_from_bytes_with_layout(data, TensorLayoutSpec::default())
    }

    /// Load and strictly verify an `SPKFLOW1` binary buffer with an explicit
    /// [`TensorLayoutSpec`].
    ///
    /// Verification order:
    /// 1. Check minimum length (`56 + 32 = 88` bytes).
    /// 2. Verify trailing 32-byte SHA-256 footer in constant time.
    /// 3. Parse and validate `<8s12I` header & exact payload length.
    /// 4. Decode all tensors in documented order, rejecting any NaN/Inf.
    /// 5. Confirm zero trailing unread payload bytes.
    pub fn load_from_bytes_with_layout(
        data: &[u8],
        layout: TensorLayoutSpec,
    ) -> Result<Self, String> {
        layout.validate()?;
        let min_bytes = SPKFLOW1_HEADER_BYTES + SPKFLOW1_SHA256_BYTES;
        if data.len() < min_bytes {
            return Err(format!(
                "SPKFLOW1 binary too short: {} bytes (minimum {min_bytes})",
                data.len()
            ));
        }

        let payload_end = data.len() - SPKFLOW1_SHA256_BYTES;
        let payload = &data[..payload_end];
        let mut expected_digest = [0u8; 32];
        expected_digest.copy_from_slice(&data[payload_end..]);
        let actual_digest = sha256(payload);
        if !ct_eq_32(&actual_digest, &expected_digest) {
            return Err("SPKFLOW1 SHA-256 footer mismatch".to_string());
        }

        let header = SpeechFlow128Header::from_bytes(payload)?;
        let expected_payload = header.expected_payload_bytes(layout)?;
        if payload.len() != expected_payload {
            return Err(format!(
                "SPKFLOW1 payload length mismatch: got {} bytes, expected {expected_payload}",
                payload.len()
            ));
        }

        let nm = header.n_mels as usize;
        let vs = header.vocab_size as usize;
        let ns = header.n_stress as usize;
        let sp = header.speaker_dim as usize;
        let d = header.d_model as usize;
        let ff = header.ff_dim as usize;
        let k = header.conv_k as usize;
        let nl = header.n_layers as usize;
        let ph = layout.ph_dim;
        let st = layout.st_dim;
        let spp = layout.spk_proj_dim;
        let in_d = header.in_dim(layout)?;
        let is_f16 = layout.f16_weights;

        let mut cur = SPKFLOW1_HEADER_BYTES;

        // 1. Normalization statistics (always f32)
        let mel_mean = read_f32_finite(payload, &mut cur, nm, "mel_mean")?;
        let mel_std = read_f32_finite(payload, &mut cur, nm, "mel_std")?;
        let energy_mean = read_f32_finite(payload, &mut cur, 1, "energy_mean")?[0];
        let energy_std = read_f32_finite(payload, &mut cur, 1, "energy_std")?[0];

        // 2-3. Token embeddings
        let phoneme_emb = read_weight_vec(
            payload,
            &mut cur,
            checked_mul(vs, ph, "phoneme_emb")?,
            is_f16,
            "phoneme_emb.weight",
        )?;
        let stress_emb = read_weight_vec(
            payload,
            &mut cur,
            checked_mul(ns, st, "stress_emb")?,
            is_f16,
            "stress_emb.weight",
        )?;

        // 4. Speaker projection
        let speaker_proj = Linear::read(payload, &mut cur, sp, spp, is_f16, "speaker_proj")?;

        // 5. Input projection & norm
        let in_proj = Linear::read(payload, &mut cur, in_d, d, is_f16, "in_proj")?;
        let in_norm = LayerNorm::read(payload, &mut cur, d, SPKFLOW1_LN_EPS)?;

        // 6. Conformer blocks
        let mut blocks = Vec::with_capacity(nl);
        for i in 0..nl {
            blocks.push(ConformerBlock::read(
                payload,
                &mut cur,
                d,
                ff,
                k,
                is_f16,
                &format!("blocks.{i}"),
            )?);
        }

        // 7-8. Output norm & velocity head
        let enc_norm = LayerNorm::read(payload, &mut cur, d, SPKFLOW1_LN_EPS)?;
        let out_proj = Linear::read(payload, &mut cur, d, nm, is_f16, "out_proj")?;

        if cur != payload.len() {
            return Err(format!(
                "SPKFLOW1 trailing payload bytes: read {cur} != {}",
                payload.len()
            ));
        }

        Ok(Self {
            header,
            layout,
            payload_sha256: actual_digest,
            mel_mean,
            mel_std,
            energy_mean,
            energy_std,
            phoneme_emb,
            stress_emb,
            speaker_proj,
            in_proj,
            in_norm,
            blocks,
            enc_norm,
            out_proj,
        })
    }

    /// Read and strictly verify an `SPKFLOW1` file from disk.
    pub fn from_path<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref();
        let bytes = fs::read(p)
            .map_err(|e| format!("failed to read SPKFLOW1 file '{}': {e}", p.display()))?;
        Self::load_from_bytes(&bytes)
    }

    /// Serialize this model into exact `SPKFLOW1` bytes with a trailing SHA-256 footer.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let expected_file = self.header.expected_file_bytes(self.layout)?;
        let mut out = Vec::with_capacity(expected_file);
        out.extend_from_slice(&self.header.to_bytes());

        let is_f16 = self.layout.f16_weights;
        write_f32_slice(&mut out, &self.mel_mean);
        write_f32_slice(&mut out, &self.mel_std);
        write_f32_slice(&mut out, &[self.energy_mean, self.energy_std]);
        write_weight_slice(&mut out, &self.phoneme_emb, is_f16);
        write_weight_slice(&mut out, &self.stress_emb, is_f16);
        self.speaker_proj.write(&mut out, is_f16);
        self.in_proj.write(&mut out, is_f16);
        self.in_norm.write(&mut out);
        for blk in &self.blocks {
            blk.write(&mut out, is_f16);
        }
        self.enc_norm.write(&mut out);
        self.out_proj.write(&mut out, is_f16);

        let digest = sha256(&out);
        out.extend_from_slice(&digest);
        Ok(out)
    }

    /// Lowercase 64-char hex SHA-256 digest of the payload (excluding footer).
    #[must_use]
    pub fn payload_sha256_hex(&self) -> String {
        sha256_hex(&self.payload_sha256)
    }

    /// Compact JSON metadata summary.
    #[must_use]
    pub fn metadata_json(&self) -> String {
        format!(
            "{{\"format\":\"SPKFLOW1\",\"vocab_size\":{},\"n_stress\":{},\"speaker_dim\":{},\"d_model\":{},\"n_heads\":{},\"ff_dim\":{},\"conv_k\":{},\"n_layers\":{},\"n_mels\":{},\"sample_rate\":{},\"hop_length\":{},\"flags\":{},\"t_emb_dim\":{},\"ph_dim\":{},\"st_dim\":{},\"spk_proj_dim\":{},\"f16_weights\":{},\"payload_sha256\":\"{}\"}}",
            self.header.vocab_size,
            self.header.n_stress,
            self.header.speaker_dim,
            self.header.d_model,
            self.header.n_heads,
            self.header.ff_dim,
            self.header.conv_k,
            self.header.n_layers,
            self.header.n_mels,
            self.header.sample_rate,
            self.header.hop_length,
            self.header.flags,
            self.layout.t_emb_dim,
            self.layout.ph_dim,
            self.layout.st_dim,
            self.layout.spk_proj_dim,
            self.layout.f16_weights,
            self.payload_sha256_hex(),
        )
    }

    /// Denormalize channel-major `[n_mels, t_frames]` mel spectrogram.
    pub fn denormalize_mel(&self, mel_norm: &[f32], t_frames: usize) -> Result<Vec<f32>, String> {
        let nm = self.header.n_mels as usize;
        if mel_norm.len() != nm * t_frames {
            return Err(format!(
                "SPKFLOW1 denormalize_mel shape mismatch: got {}, expected {}",
                mel_norm.len(),
                nm * t_frames
            ));
        }
        let mut out = vec![0.0f32; nm * t_frames];
        for m in 0..nm {
            let std = self.mel_std[m];
            let mean = self.mel_mean[m];
            let src = &mel_norm[m * t_frames..(m + 1) * t_frames];
            let dst = &mut out[m * t_frames..(m + 1) * t_frames];
            for t in 0..t_frames {
                dst[t] = src[t] * std + mean;
            }
        }
        Ok(out)
    }

    /// Assemble frame-major conditioning sequence `[t_frames, cond_dim]`,
    /// matching `SpeechFlow128Conformer::build_cond`.
    pub fn build_cond(
        &self,
        frame_ph: &[u32],
        frame_st: &[u32],
        speaker_emb: &[f32],
        f0_hz: &[f32],
        vuv: &[f32],
        energy: &[f32],
    ) -> Result<Vec<f32>, String> {
        let t_frames = frame_ph.len();
        if t_frames == 0 {
            return Err("SPKFLOW1 build_cond requires non-empty frame_ph".to_string());
        }
        if frame_st.len() != t_frames
            || f0_hz.len() != t_frames
            || vuv.len() != t_frames
            || energy.len() != t_frames
        {
            return Err("SPKFLOW1 build_cond frame sequence length mismatch".to_string());
        }
        let sp_dim = self.header.speaker_dim as usize;
        if speaker_emb.len() != sp_dim {
            return Err(format!(
                "SPKFLOW1 speaker_emb length mismatch: got {}, expected {sp_dim}",
                speaker_emb.len()
            ));
        }

        // L2-normalize speaker embedding matching `F.normalize(eps=1e-8)`.
        let mut sq = 0.0f32;
        for &v in speaker_emb {
            if !v.is_finite() {
                return Err("SPKFLOW1 non-finite value in speaker_emb".to_string());
            }
            sq += v * v;
        }
        let inv_norm = 1.0 / sq.sqrt().max(1e-8);
        let sp_norm: Vec<f32> = speaker_emb.iter().map(|&v| v * inv_norm).collect();
        let spp = self.layout.spk_proj_dim;
        let mut sp_h = vec![0.0f32; spp];
        self.speaker_proj.forward_into(&sp_norm, 1, &mut sp_h);

        let ph_dim = self.layout.ph_dim;
        let st_dim = self.layout.st_dim;
        let cond_dim = self.header.cond_dim(self.layout)?;
        let e_std = if self.energy_std < 1e-3 {
            1.0
        } else {
            self.energy_std
        };
        let mut cond = vec![0.0f32; t_frames * cond_dim];

        for t in 0..t_frames {
            let pid = frame_ph[t] as usize;
            let sid = frame_st[t] as usize;
            if pid >= self.header.vocab_size as usize {
                return Err(format!(
                    "SPKFLOW1 frame_ph[{t}]={pid} out of range (vocab_size={})",
                    self.header.vocab_size
                ));
            }
            if sid >= self.header.n_stress as usize {
                return Err(format!(
                    "SPKFLOW1 frame_st[{t}]={sid} out of range (n_stress={})",
                    self.header.n_stress
                ));
            }
            let row = &mut cond[t * cond_dim..(t + 1) * cond_dim];
            row[..ph_dim].copy_from_slice(&self.phoneme_emb[pid * ph_dim..(pid + 1) * ph_dim]);
            row[ph_dim..ph_dim + st_dim]
                .copy_from_slice(&self.stress_emb[sid * st_dim..(sid + 1) * st_dim]);
            row[ph_dim + st_dim..ph_dim + st_dim + spp].copy_from_slice(&sp_h);

            let is_v = vuv[t] > 0.5;
            let log2_f0 = if is_v {
                (f0_hz[t].max(40.0) / 220.0).log2().clamp(-3.0, 3.0)
            } else {
                0.0
            };
            let e_norm = (energy[t] - self.energy_mean) / e_std;
            let tail = ph_dim + st_dim + spp;
            row[tail] = log2_f0;
            row[tail + 1] = vuv[t];
            row[tail + 2] = e_norm;
        }
        Ok(cond)
    }

    /// Predict flow velocity `v(x_t, t)` for channel-major `x_t [n_mels, t_frames]`
    /// into caller-owned `v_cm` reusing precomputed RoPE tables and `FlowScratch`.
    #[allow(clippy::too_many_arguments)]
    fn predict_velocity_into_with_scratch(
        &self,
        x_t: &[f32],
        t: f32,
        cond_seq: &[f32],
        t_frames: usize,
        valid_mask: Option<&[bool]>,
        rope_cos: &[f32],
        rope_sin: &[f32],
        h: &mut [f32],
        sc: &mut FlowScratch,
        v_cm: &mut [f32],
    ) -> Result<(), String> {
        let nm = self.header.n_mels as usize;
        let t_dim = self.layout.t_emb_dim;
        let cond_dim = self.header.cond_dim(self.layout)?;
        let in_dim = self.header.in_dim(self.layout)?;

        if x_t.len() != nm * t_frames {
            return Err(format!(
                "SPKFLOW1 predict_velocity x_t mismatch: got {}, expected {}",
                x_t.len(),
                nm * t_frames
            ));
        }
        if cond_seq.len() != t_frames * cond_dim {
            return Err(format!(
                "SPKFLOW1 predict_velocity cond mismatch: got {}, expected {}",
                cond_seq.len(),
                t_frames * cond_dim
            ));
        }
        if let Some(m) = valid_mask {
            if m.len() != t_frames {
                return Err(format!(
                    "SPKFLOW1 valid_mask length mismatch: got {}, expected {t_frames}",
                    m.len()
                ));
            }
        }

        sinusoidal_time_embedding_into(t, t_dim, &mut sc.t_emb)?;
        for frame in 0..t_frames {
            let row = &mut sc.x_in[frame * in_dim..(frame + 1) * in_dim];
            for m in 0..nm {
                row[m] = x_t[m * t_frames + frame];
            }
            row[nm..nm + t_dim].copy_from_slice(&sc.t_emb);
            row[nm + t_dim..].copy_from_slice(&cond_seq[frame * cond_dim..(frame + 1) * cond_dim]);
        }

        self.in_proj.forward_into(&sc.x_in, t_frames, h);
        self.in_norm.forward_inplace(h, t_frames);
        let n_heads = self.header.n_heads as usize;
        for blk in &self.blocks {
            blk.forward_inplace_with_scratch(
                h,
                t_frames,
                n_heads,
                rope_cos,
                rope_sin,
                valid_mask,
                sc,
            );
        }
        self.enc_norm.forward_inplace(h, t_frames);
        self.out_proj.forward_into(h, t_frames, &mut sc.v_fm);

        // Transpose frame-major [T, n_mels] -> channel-major [n_mels, T]
        v_cm.fill(0.0);
        for frame in 0..t_frames {
            let keep = valid_mask.map_or(true, |m| m[frame]);
            if !keep {
                continue;
            }
            for m in 0..nm {
                v_cm[m * t_frames + frame] = sc.v_fm[frame * nm + m];
            }
        }
        Ok(())
    }

    /// Predict flow velocity `v(x_t, t)` for channel-major `x_t [n_mels, t_frames]`.
    pub fn predict_velocity(
        &self,
        x_t: &[f32],
        t: f32,
        cond_seq: &[f32],
        t_frames: usize,
        valid_mask: Option<&[bool]>,
    ) -> Result<Vec<f32>, String> {
        let nm = self.header.n_mels as usize;
        let t_dim = self.layout.t_emb_dim;
        let in_dim = self.header.in_dim(self.layout)?;
        let d = self.header.d_model as usize;
        let ff = self.header.ff_dim as usize;
        let head_dim = self.header.head_dim();
        let (rope_cos, rope_sin) = precompute_rope(t_frames, head_dim, SPKFLOW1_ROPE_THETA);
        let mut h = vec![0.0f32; t_frames * d];
        let mut sc = FlowScratch::new(t_frames, t_dim, in_dim, d, ff, nm, head_dim);
        let mut v_cm = vec![0.0f32; nm * t_frames];
        self.predict_velocity_into_with_scratch(
            x_t,
            t,
            cond_seq,
            t_frames,
            valid_mask,
            &rope_cos,
            &rope_sin,
            &mut h,
            &mut sc,
            &mut v_cm,
        )?;
        Ok(v_cm)
    }

    /// Synthesize unnormalized 128-mel `[n_mels, t_frames]` via Sway-sampled
    /// Euler or RK2 ODE with optional Classifier-Free Guidance.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_sway(
        &self,
        frame_ph: &[u32],
        frame_st: &[u32],
        speaker_emb: &[f32],
        f0_hz: &[f32],
        vuv: &[f32],
        energy: &[f32],
        steps: usize,
        solver: OdeSolver,
        sway_coef: f32,
        seed: u64,
        cfg_scale: f32,
    ) -> Result<Vec<f32>, String> {
        let t_frames = frame_ph.len();
        let nm = self.header.n_mels as usize;
        let n = nm * t_frames;
        let cond = self.build_cond(frame_ph, frame_st, speaker_emb, f0_hz, vuv, energy)?;
        let use_cfg = (cfg_scale - 1.0).abs() > 1e-6;
        let zero_cond = if use_cfg {
            vec![0.0f32; cond.len()]
        } else {
            Vec::new()
        };

        let mut rng = NormalRng::new(seed);
        let mut x = Vec::with_capacity(n);
        for _ in 0..n {
            x.push(rng.next_normal());
        }

        // Precompute RoPE tables and allocate all scratch buffers ONCE across all ODE steps.
        let t_grid = sway_timesteps(steps, sway_coef)?;
        let t_dim = self.layout.t_emb_dim;
        let in_dim = self.header.in_dim(self.layout)?;
        let d = self.header.d_model as usize;
        let ff = self.header.ff_dim as usize;
        let head_dim = self.header.head_dim();
        let (rope_cos, rope_sin) = precompute_rope(t_frames, head_dim, SPKFLOW1_ROPE_THETA);
        let mut h = vec![0.0f32; t_frames * d];
        let mut sc = FlowScratch::new(t_frames, t_dim, in_dim, d, ff, nm, head_dim);
        let mut v_c = vec![0.0f32; n];
        let mut v_u = if use_cfg { vec![0.0f32; n] } else { Vec::new() };
        let mut x_mid = if solver == OdeSolver::Rk2 {
            vec![0.0f32; n]
        } else {
            Vec::new()
        };

        for k in 0..steps {
            let t0 = t_grid[k];
            let t1 = t_grid[k + 1];
            let dt = t1 - t0;

            self.predict_velocity_into_with_scratch(
                &x, t0, &cond, t_frames, None, &rope_cos, &rope_sin, &mut h, &mut sc, &mut v_c,
            )?;
            if use_cfg {
                self.predict_velocity_into_with_scratch(
                    &x,
                    t0,
                    &zero_cond,
                    t_frames,
                    None,
                    &rope_cos,
                    &rope_sin,
                    &mut h,
                    &mut sc,
                    &mut v_u,
                )?;
                for i in 0..n {
                    v_c[i] = v_u[i] + cfg_scale * (v_c[i] - v_u[i]);
                }
            }

            match solver {
                OdeSolver::Euler => {
                    for i in 0..n {
                        x[i] += dt * v_c[i];
                    }
                }
                OdeSolver::Rk2 => {
                    let half_dt = 0.5 * dt;
                    for i in 0..n {
                        x_mid[i] = x[i] + half_dt * v_c[i];
                    }
                    let t_mid = 0.5 * (t0 + t1);
                    self.predict_velocity_into_with_scratch(
                        &x_mid,
                        t_mid,
                        &cond,
                        t_frames,
                        None,
                        &rope_cos,
                        &rope_sin,
                        &mut h,
                        &mut sc,
                        &mut v_c,
                    )?;
                    if use_cfg {
                        self.predict_velocity_into_with_scratch(
                            &x_mid,
                            t_mid,
                            &zero_cond,
                            t_frames,
                            None,
                            &rope_cos,
                            &rope_sin,
                            &mut h,
                            &mut sc,
                            &mut v_u,
                        )?;
                        for i in 0..n {
                            v_c[i] = v_u[i] + cfg_scale * (v_c[i] - v_u[i]);
                        }
                    }
                    for i in 0..n {
                        x[i] += dt * v_c[i];
                    }
                }
            }
        }

        self.denormalize_mel(&x, t_frames)
    }
}

// ---------------------------------------------------------------------------
// Standalone Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_tiny_model(f16_weights: bool) -> SpeechFlow128ModelFile {
        let header = SpeechFlow128Header {
            vocab_size: 6,
            n_stress: 3,
            speaker_dim: 4,
            d_model: 8,
            n_heads: 2,
            ff_dim: 16,
            conv_k: 3,
            n_layers: 2,
            n_mels: 8,
            sample_rate: 48_000,
            hop_length: 240,
            flags: SPKFLOW1_FLAGS_NONE,
        };
        let layout = TensorLayoutSpec {
            t_emb_dim: 4,
            ph_dim: 4,
            st_dim: 2,
            spk_proj_dim: 4,
            f16_weights,
        };
        let nm = header.n_mels as usize;
        let vs = header.vocab_size as usize;
        let ns = header.n_stress as usize;
        let sp = header.speaker_dim as usize;
        let d = header.d_model as usize;
        let ff = header.ff_dim as usize;
        let k = header.conv_k as usize;
        let nl = header.n_layers as usize;
        let ph = layout.ph_dim;
        let st = layout.st_dim;
        let spp = layout.spk_proj_dim;
        let in_d = header.in_dim(layout).unwrap();

        let mut s = 0x1234_5678u32;
        let mut next_w = |scale: f32| -> f32 {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let u = ((s >> 8) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0 * scale
        };
        let mut vec_w = |n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|_| next_w(scale)).collect()
        };

        let make_lin = |in_f: usize, out_f: usize, scale: f32, rng: &mut dyn FnMut(usize, f32) -> Vec<f32>| Linear {
            in_features: in_f,
            out_features: out_f,
            weight: rng(out_f * in_f, scale),
            bias: vec![0.0f32; out_f],
        };

        let mel_mean: Vec<f32> = (0..nm).map(|i| -3.0 + 0.2 * (i as f32)).collect();
        let mel_std = vec![1.5f32; nm];
        let phoneme_emb = vec_w(vs * ph, 0.2);
        let stress_emb = vec_w(ns * st, 0.2);
        let speaker_proj = make_lin(sp, spp, 0.2, &mut vec_w);
        let in_proj = make_lin(in_d, d, 0.15, &mut vec_w);
        let in_norm = LayerNorm::identity(d, SPKFLOW1_LN_EPS);

        let mut blocks = Vec::with_capacity(nl);
        for _ in 0..nl {
            blocks.push(ConformerBlock {
                attn_norm: LayerNorm::identity(d, SPKFLOW1_LN_EPS),
                qkv_proj: make_lin(d, 3 * d, 0.15, &mut vec_w),
                out_proj: make_lin(d, d, 0.15, &mut vec_w),
                conv_norm: LayerNorm::identity(d, SPKFLOW1_LN_EPS),
                conv_pw1: make_lin(d, 2 * d, 0.15, &mut vec_w),
                conv_dw: DepthwiseConv1d {
                    channels: d,
                    kernel: k,
                    padding: k / 2,
                    weight: vec_w(d * k, 0.2),
                    bias: vec![0.0f32; d],
                },
                conv_ln: LayerNorm::identity(d, SPKFLOW1_LN_EPS),
                conv_pw2: make_lin(d, d, 0.15, &mut vec_w),
                ffn_norm: LayerNorm::identity(d, SPKFLOW1_LN_EPS),
                ffn_w1: make_lin(d, ff, 0.15, &mut vec_w),
                ffn_w2: make_lin(ff, d, 0.15, &mut vec_w),
            });
        }
        let enc_norm = LayerNorm::identity(d, SPKFLOW1_LN_EPS);
        let out_proj = make_lin(d, nm, 0.1, &mut vec_w);

        SpeechFlow128ModelFile {
            header,
            layout,
            payload_sha256: [0u8; 32],
            mel_mean,
            mel_std,
            energy_mean: -2.0,
            energy_std: 0.8,
            phoneme_emb,
            stress_emb,
            speaker_proj,
            in_proj,
            in_norm,
            blocks,
            enc_norm,
            out_proj,
        }
    }

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(
            sha256_hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // > 55-byte two-block message
        let msg = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        assert_eq!(
            sha256_hex(&sha256(msg)),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn test_f16_roundtrip_special_and_normals() {
        for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.5, -3.25, 65504.0, 6.1035156e-5] {
            let decoded = f16_to_f32(f32_to_f16(v));
            assert_eq!(decoded.to_bits(), v.to_bits(), "mismatch for {v}");
        }
        assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00) > 0.0);
        assert!(f16_to_f32(0xFC00).is_infinite() && f16_to_f32(0xFC00) < 0.0);
        assert!(f16_to_f32(0x7E00).is_nan());
        // Subnormal 2^-24
        let sub = f16_to_f32(0x0001);
        assert!((sub - 5.960_464_5e-8).abs() < 1e-12);
    }

    #[test]
    fn test_header_roundtrip_and_validation() {
        let hdr = SpeechFlow128Header::default();
        let bytes = hdr.to_bytes();
        assert_eq!(bytes.len(), SPKFLOW1_HEADER_BYTES);
        assert_eq!(&bytes[0..8], b"SPKFLOW1");
        assert_eq!(SpeechFlow128Header::from_bytes(&bytes).unwrap(), hdr);

        let mut bad_magic = bytes;
        bad_magic[0] = b'X';
        assert!(SpeechFlow128Header::from_bytes(&bad_magic).is_err());

        let mut odd_k = hdr;
        odd_k.conv_k = 4;
        assert!(odd_k.validate().is_err());

        let mut bad_div = hdr;
        bad_div.n_heads = 3;
        assert!(bad_div.validate().is_err());

        let mut odd_head_dim = hdr;
        odd_head_dim.d_model = 12;
        odd_head_dim.n_heads = 4; // head_dim = 3 (odd)
        assert!(odd_head_dim.validate().is_err());

        let mut bad_flags = hdr;
        bad_flags.flags = 1;
        assert!(bad_flags.validate().is_err());
    }

    #[test]
    fn test_spkflow1_roundtrip_and_sha256_tamper_rejection() {
        let layout = TensorLayoutSpec {
            t_emb_dim: 4,
            ph_dim: 4,
            st_dim: 2,
            spk_proj_dim: 4,
            f16_weights: true,
        };
        let model = make_tiny_model(true);
        let bytes = model.to_bytes().expect("serialize SPKFLOW1");
        assert_eq!(bytes.len(), model.header.expected_file_bytes(layout).unwrap());

        let loaded = SpeechFlow128ModelFile::load_from_bytes_with_layout(&bytes, layout)
            .expect("load valid SPKFLOW1");
        assert_eq!(loaded.header, model.header);
        assert_eq!(loaded.blocks.len(), 2);
        assert!(loaded.metadata_json().contains("\"format\":\"SPKFLOW1\""));
        assert_eq!(loaded.payload_sha256_hex().len(), 64);

        // Single-bit flip in payload must fail constant-time SHA-256 verification.
        let mut tampered_payload = bytes.clone();
        tampered_payload[SPKFLOW1_HEADER_BYTES + 1] ^= 0x01;
        let err = SpeechFlow128ModelFile::load_from_bytes_with_layout(&tampered_payload, layout)
            .unwrap_err();
        assert!(err.contains("SHA-256"), "unexpected error: {err}");

        // Single-bit flip in footer must also fail.
        let mut tampered_footer = bytes.clone();
        let last = tampered_footer.len() - 1;
        tampered_footer[last] ^= 0x80;
        assert!(SpeechFlow128ModelFile::load_from_bytes_with_layout(&tampered_footer, layout).is_err());

        // Truncated buffer rejected.
        assert!(SpeechFlow128ModelFile::load_from_bytes_with_layout(&bytes[..40], layout).is_err());

        // Non-finite f16 value with recomputed valid SHA-256 must still be rejected.
        let mut nan_buf = bytes;
        let payload_end = nan_buf.len() - SPKFLOW1_SHA256_BYTES;
        let off = SPKFLOW1_HEADER_BYTES + model.header.n_mels as usize * 8 + 8;
        nan_buf[off] = 0x00;
        nan_buf[off + 1] = 0x7E; // quiet NaN in f16
        let h = sha256(&nan_buf[..payload_end]);
        nan_buf[payload_end..].copy_from_slice(&h);
        let err = SpeechFlow128ModelFile::load_from_bytes_with_layout(&nan_buf, layout).unwrap_err();
        assert!(err.contains("non-finite"), "unexpected error: {err}");
    }

    #[test]
    fn test_sway_schedule_math() {
        let lin = sway_timesteps(8, 0.0).unwrap();
        assert_eq!(lin.len(), 9);
        assert_eq!(lin[0], 0.0);
        assert_eq!(lin[8], 1.0);
        assert!((lin[4] - 0.5).abs() < 1e-6);

        let sway = sway_timesteps(8, SPKFLOW1_DEFAULT_SWAY_COEF).unwrap();
        assert_eq!(sway.len(), 9);
        assert_eq!(sway[0], 0.0);
        assert_eq!(sway[8], 1.0);
        // At s=-1.0, t(0.5) = 1 - cos(pi/4) = 0.29289322 (concentrated near t=0!)
        let expected_mid = 1.0 - (std::f32::consts::FRAC_PI_4).cos();
        assert!((sway[4] - expected_mid).abs() < 1e-6);
        for w in sway.windows(2) {
            assert!(w[1] >= w[0], "sway grid must be non-decreasing");
        }
        assert!(sway_timesteps(0, -1.0).is_err());
        assert!((sway_time(0.5, -1.0) - expected_mid).abs() < 1e-6);
    }

    #[test]
    fn test_sinusoidal_time_embedding() {
        let e0 = sinusoidal_time_embedding(0.0, 8).unwrap();
        assert_eq!(e0.len(), 8);
        for k in 0..4 {
            assert!(e0[2 * k].abs() < 1e-6); // sin(0) = 0
            assert!((e0[2 * k + 1] - 1.0).abs() < 1e-6); // cos(0) = 1
        }
        let e_half = sinusoidal_time_embedding(0.5, 4).unwrap();
        // k=0: ang=pi/2 -> (1, 0); k=1: ang=pi -> (0, -1)
        assert!((e_half[0] - 1.0).abs() < 1e-6);
        assert!(e_half[1].abs() < 1e-6);
        assert!(e_half[2].abs() < 1e-6);
        assert!((e_half[3] + 1.0).abs() < 1e-6);
        assert!(sinusoidal_time_embedding(0.5, 3).is_err());
    }

    #[test]
    fn test_rope_relative_position_invariance() {
        let head_dim = 8;
        let (cos, sin) = precompute_rope(16, head_dim, SPKFLOW1_ROPE_THETA);
        let half = head_dim / 2;
        let q = [0.3f32, -0.7, 1.1, 0.2, -0.5, 0.9, 0.4, -0.1];
        let k = [-0.2f32, 0.8, -0.4, 0.6, 0.7, -0.3, -0.9, 0.5];

        let dot_at = |tq: usize, tk: usize| -> f32 {
            let mut dot = 0.0f32;
            for i in 0..half {
                let (q0, q1) = apply_rope_pair(q[2 * i], q[2 * i + 1], cos[tq * half + i], sin[tq * half + i]);
                let (k0, k1) = apply_rope_pair(k[2 * i], k[2 * i + 1], cos[tk * half + i], sin[tk * half + i]);
                dot += q0 * k0 + q1 * k1;
            }
            dot
        };
        // Dot product depends solely on relative offset (tq - tk).
        assert!((dot_at(5, 2) - dot_at(11, 8)).abs() < 1e-5);
        assert!((dot_at(3, 7) - dot_at(9, 13)).abs() < 1e-5);
    }

    #[test]
    fn test_conformer_block_and_mask_zeroing() {
        let model = make_tiny_model(false);
        let t_frames = 5;
        let d = model.header.d_model as usize;
        let (cos, sin) = precompute_rope(t_frames, model.header.head_dim(), SPKFLOW1_ROPE_THETA);
        let mut h: Vec<f32> = (0..t_frames * d).map(|i| ((i as f32) * 0.13).sin()).collect();
        let h_orig = h.clone();
        let mask = [true, true, true, false, false];
        model.blocks[0].forward_inplace(
            &mut h,
            t_frames,
            model.header.n_heads as usize,
            &cos,
            &sin,
            Some(&mask),
        );
        assert!(h.iter().all(|v| v.is_finite()));
        assert_ne!(h[..3 * d], h_orig[..3 * d]);
        // Masked trailing frames must be strictly zeroed.
        assert!(h[3 * d..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_ode_euler_and_rk2_exponential_accuracy() {
        // Solve dx/dt = x, x(0) = 1 => exact x(1) = e.
        let x_e = integrate_ode(&[1.0], 32, 0.0, OdeSolver::Euler, |x, _t| Ok(vec![x[0]])).unwrap();
        let x_rk = integrate_ode(&[1.0], 32, 0.0, OdeSolver::Rk2, |x, _t| Ok(vec![x[0]])).unwrap();
        let exact = 1.0f32.exp();
        let err_e = (x_e[0] - exact).abs();
        let err_rk = (x_rk[0] - exact).abs();
        assert!(err_e < 0.05, "Euler error too large: {err_e}");
        assert!(err_rk < 0.002, "RK2 error too large: {err_rk}");
        assert!(err_rk < err_e * 0.1, "RK2 should beat Euler dramatically");
    }

    #[test]
    fn test_end_to_end_sample_sway_deterministic_and_finite() {
        let model = make_tiny_model(false);
        let ph = [1u32, 2, 3, 4];
        let st = [0u32, 1, 2, 0];
        let spk = [0.5f32, -0.5, 0.25, 0.75];
        let f0 = [180.0f32, 195.0, 0.0, 170.0];
        let vuv = [1.0f32, 1.0, 0.0, 1.0];
        let energy = [-1.5f32, -1.2, -3.5, -1.8];

        let mel_a = model
            .sample_sway(
                &ph,
                &st,
                &spk,
                &f0,
                &vuv,
                &energy,
                4,
                OdeSolver::Rk2,
                SPKFLOW1_DEFAULT_SWAY_COEF,
                42,
                1.5,
            )
            .expect("sample_sway RK2+CFG");
        let mel_b = model
            .sample_sway(
                &ph,
                &st,
                &spk,
                &f0,
                &vuv,
                &energy,
                4,
                OdeSolver::Rk2,
                SPKFLOW1_DEFAULT_SWAY_COEF,
                42,
                1.5,
            )
            .expect("sample_sway deterministic repeat");
        assert_eq!(mel_a.len(), model.header.n_mels as usize * ph.len());
        assert!(mel_a.iter().all(|v| v.is_finite()));
        assert_eq!(mel_a, mel_b);
    }

    // Minimal zero-dependency JSON field extractors for the optional parity fixture test.
    fn json_extract_after<'a>(src: &'a str, key: &str) -> &'a str {
        let pat = format!("\"{key}\"");
        let idx = src
            .find(&pat)
            .unwrap_or_else(|| panic!("missing JSON key '{key}'"));
        let rest = &src[idx + pat.len()..];
        let colon = rest.find(':').expect("missing ':' after JSON key");
        rest[colon + 1..].trim_start()
    }

    fn json_extract_f32(src: &str, key: &str) -> f32 {
        let s = json_extract_after(src, key);
        let end = s
            .find(|c: char| !(c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E')))
            .unwrap_or(s.len());
        s[..end]
            .parse::<f32>()
            .unwrap_or_else(|e| panic!("failed to parse f32 for '{key}': {e}"))
    }

    fn json_extract_str(src: &str, key: &str) -> String {
        let s = json_extract_after(src, key);
        let rest = s
            .strip_prefix('"')
            .unwrap_or_else(|| panic!("expected string for '{key}'"));
        let end = rest.find('"').expect("unterminated JSON string");
        rest[..end].to_string()
    }

    fn json_extract_array_body<'a>(src: &'a str, key: &str) -> &'a str {
        let s = json_extract_after(src, key);
        assert!(s.starts_with('['), "expected '[' for '{key}'");
        let mut depth = 0usize;
        for (i, ch) in s.char_indices() {
            match ch {
                '[' => depth += 1,
                ']' => {
                    depth -= 1;
                    if depth == 0 {
                        return &s[1..i];
                    }
                }
                _ => {}
            }
        }
        panic!("unterminated JSON array for '{key}'");
    }

    fn json_parse_f32_vec(src: &str, key: &str) -> Vec<f32> {
        json_extract_array_body(src, key)
            .split(|c: char| c == ',' || c == '[' || c == ']' || c.is_ascii_whitespace())
            .filter(|tok| !tok.is_empty())
            .map(|tok| tok.parse::<f32>().expect("invalid f32 in JSON array"))
            .collect()
    }

    fn json_parse_u32_vec(src: &str, key: &str) -> Vec<u32> {
        json_extract_array_body(src, key)
            .split(|c: char| c == ',' || c.is_ascii_whitespace())
            .filter(|tok| !tok.is_empty())
            .map(|tok| tok.parse::<u32>().expect("invalid u32 in JSON array"))
            .collect()
    }

    /// Live 2-way PyTorch -> SPKFLOW1 .bin -> Pure Rust parity lock.
    ///
    /// Runs whenever `SPKFLOW1_FIXTURE_DIR` points at a directory containing
    /// `spkflow1_fixture.bin` and `spkflow1_fixture.json` (generated by
    /// `train_speech_flow_128_overfit.py --export-parity-fixture`).
    #[test]
    fn test_pytorch_spkflow1_parity_fixture() {
        let Ok(dir) = std::env::var("SPKFLOW1_FIXTURE_DIR") else {
            eprintln!("[skip] SPKFLOW1_FIXTURE_DIR unset; skipping external fixture parity test");
            return;
        };
        let base = Path::new(&dir);
        let bin_path = base.join("spkflow1_fixture.bin");
        let json_path = base.join("spkflow1_fixture.json");
        let fixture = fs::read_to_string(&json_path).expect("read spkflow1_fixture.json");

        let model = SpeechFlow128ModelFile::from_path(&bin_path).expect("load spkflow1_fixture.bin");
        let expected_payload_sha = json_extract_str(&fixture, "payload_sha256");
        assert_eq!(
            model.payload_sha256_hex(),
            expected_payload_sha,
            "payload SHA-256 mismatch vs fixture JSON"
        );
        assert_eq!(model.header.flags, SPKFLOW1_FLAGS_NONE);
        assert_eq!(model.layout, TensorLayoutSpec::default());

        let frame_ph = json_parse_u32_vec(&fixture, "frame_ph");
        let frame_st = json_parse_u32_vec(&fixture, "frame_st");
        let speaker_emb = json_parse_f32_vec(&fixture, "speaker_emb");
        let f0_hz = json_parse_f32_vec(&fixture, "f0_hz");
        let vuv = json_parse_f32_vec(&fixture, "vuv");
        let energy = json_parse_f32_vec(&fixture, "energy");
        let x_t = json_parse_f32_vec(&fixture, "x_t");
        let t_scalar = json_extract_f32(&fixture, "t_scalar");
        let expected_v = json_parse_f32_vec(&fixture, "v_pred");

        let t_frames = frame_ph.len();
        let nm = model.header.n_mels as usize;
        assert_eq!(x_t.len(), nm * t_frames);
        assert_eq!(expected_v.len(), nm * t_frames);

        let cond = model
            .build_cond(&frame_ph, &frame_st, &speaker_emb, &f0_hz, &vuv, &energy)
            .expect("build_cond");
        let got_v = model
            .predict_velocity(&x_t, t_scalar, &cond, t_frames, None)
            .expect("predict_velocity");
        assert_eq!(got_v.len(), expected_v.len());

        let mut max_abs_diff = 0.0f64;
        let mut sq_sum = 0.0f64;
        for (&g, &e) in got_v.iter().zip(expected_v.iter()) {
            assert!(g.is_finite(), "non-finite Rust velocity output");
            let d = (g as f64 - e as f64).abs();
            if d > max_abs_diff {
                max_abs_diff = d;
            }
            sq_sum += d * d;
        }
        let rms_diff = (sq_sum / (got_v.len() as f64)).sqrt();
        eprintln!(
            "[parity] SPKFLOW1 [{nm}x{t_frames}] ({} vals): max_abs_diff={max_abs_diff:.3e}, rms_diff={rms_diff:.3e}",
            got_v.len()
        );
        assert!(
            max_abs_diff < 1e-4,
            "SPKFLOW1 parity failed: max_abs_diff={max_abs_diff:.3e} >= 1e-4 (rms_diff={rms_diff:.3e})"
        );
    }

    #[test]
    fn spkflow1_zero_variance_energy_std_uses_unit_scale() {
        let hdr = SpeechFlow128Header {
            vocab_size: 4,
            n_stress: 2,
            speaker_dim: 4,
            d_model: 8,
            n_heads: 2,
            ff_dim: 16,
            conv_k: 3,
            n_layers: 1,
            n_mels: 4,
            sample_rate: 48_000,
            hop_length: 240,
            flags: SPKFLOW1_FLAGS_NONE,
        };
        let layout = TensorLayoutSpec::default();
        let in_dim = hdr.in_dim(layout).unwrap();
        let zero_lin = |i: usize, o: usize| Linear {
            in_features: i,
            out_features: o,
            weight: vec![0.0; o * i],
            bias: vec![0.0; o],
        };
        let model = SpeechFlow128ModelFile {
            header: hdr,
            layout,
            payload_sha256: [0u8; 32],
            mel_mean: vec![0.0; 4],
            mel_std: vec![1.0; 4],
            energy_mean: 1.5,
            energy_std: 0.0,
            phoneme_emb: vec![0.0; 4 * layout.ph_dim],
            stress_emb: vec![0.0; 2 * layout.st_dim],
            speaker_proj: zero_lin(4, layout.spk_proj_dim),
            in_proj: zero_lin(in_dim, 8),
            in_norm: LayerNorm::identity(8, SPKFLOW1_LN_EPS),
            blocks: Vec::new(),
            enc_norm: LayerNorm::identity(8, SPKFLOW1_LN_EPS),
            out_proj: zero_lin(8, 4),
        };
        let cond = model
            .build_cond(&[0], &[0], &[1.0, 0.0, 0.0, 0.0], &[220.0], &[1.0], &[2.5])
            .expect("build_cond");
        // Last element is (energy - energy_mean) / 1.0 == 1.0 (not (2.5 - 1.5) / 1e-4 == 10000.0)
        assert!((*cond.last().unwrap() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_fast_linear_and_attention_match_scalar_under_1e5() {
        let mut s = 0x9E37_79B9u32;
        let mut next = |scale: f32| -> f32 {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let u = ((s >> 8) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0 * scale
        };

        // 1. Linear: covers AMX threshold, NEON 4x4, and odd tails.
        for &(t_frames, in_f, out_f) in &[
            (1usize, 13usize, 17usize),
            (7, 19, 13),
            (16, 33, 29),
            (64, 64, 96),
            (128, 256, 256),
        ] {
            let lin = Linear {
                in_features: in_f,
                out_features: out_f,
                weight: (0..out_f * in_f).map(|_| next(0.25)).collect(),
                bias: (0..out_f).map(|_| next(0.1)).collect(),
            };
            let x: Vec<f32> = (0..t_frames * in_f).map(|_| next(0.5)).collect();
            let mut y_fast = vec![0.0f32; t_frames * out_f];
            let mut y_ref = vec![0.0f32; t_frames * out_f];
            lin.forward_into(&x, t_frames, &mut y_fast);
            lin.forward_scalar_into(&x, t_frames, &mut y_ref);
            let max_diff = y_fast
                .iter()
                .zip(y_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "Linear [{t_frames}x{in_f}->{out_f}] max_diff={max_diff:.3e} >= 1e-5"
            );
            #[cfg(target_arch = "aarch64")]
            {
                let mut y_neon = vec![0.0f32; t_frames * out_f];
                linear_neon_4x4_f32(&x, &lin.weight, &lin.bias, t_frames, in_f, out_f, &mut y_neon);
                let neon_diff = y_neon
                    .iter()
                    .zip(y_ref.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    neon_diff < 1e-5,
                    "NEON 4x4 [{t_frames}x{in_f}->{out_f}] max_diff={neon_diff:.3e} >= 1e-5"
                );
            }
        }

        // 2. Attention: AMX path (T=64, head_dim=32) with and without valid_mask.
        let t_frames = 64usize;
        let d_model = 64usize;
        let n_heads = 2usize;
        let head_dim = d_model / n_heads;
        let half_dim = head_dim / 2;
        let stride_qkv = 3 * d_model;
        let qkv: Vec<f32> = (0..t_frames * stride_qkv).map(|_| next(0.4)).collect();
        let (cos, sin) = precompute_rope(t_frames, head_dim, SPKFLOW1_ROPE_THETA);
        let mut mask = vec![true; t_frames];
        for m in &mut mask[52..] {
            *m = false;
        }
        for valid_mask in [None, Some(mask.as_slice())] {
            let mut out_fast = vec![0.0f32; t_frames * d_model];
            rope_multi_head_attention_into(
                &qkv,
                t_frames,
                d_model,
                n_heads,
                &cos,
                &sin,
                valid_mask,
                &mut out_fast,
            );
            // Reference scalar attention.
            let mut out_ref = vec![0.0f32; t_frames * d_model];
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let mut q_rot = vec![0.0f32; t_frames * head_dim];
            let mut k_rot = vec![0.0f32; t_frames * head_dim];
            let mut scores = vec![0.0f32; t_frames];
            for h in 0..n_heads {
                let h_off = h * head_dim;
                for t in 0..t_frames {
                    let src = t * stride_qkv;
                    let dst = t * head_dim;
                    for i in 0..half_dim {
                        let (q0, q1) = apply_rope_pair(
                            qkv[src + h_off + 2 * i],
                            qkv[src + h_off + 2 * i + 1],
                            cos[t * half_dim + i],
                            sin[t * half_dim + i],
                        );
                        q_rot[dst + 2 * i] = q0;
                        q_rot[dst + 2 * i + 1] = q1;
                        let (k0, k1) = apply_rope_pair(
                            qkv[src + d_model + h_off + 2 * i],
                            qkv[src + d_model + h_off + 2 * i + 1],
                            cos[t * half_dim + i],
                            sin[t * half_dim + i],
                        );
                        k_rot[dst + 2 * i] = k0;
                        k_rot[dst + 2 * i + 1] = k1;
                    }
                }
                for qt in 0..t_frames {
                    for kt in 0..t_frames {
                        if let Some(m) = valid_mask {
                            if !m[kt] {
                                scores[kt] = f32::NEG_INFINITY;
                                continue;
                            }
                        }
                        let mut dot = 0.0f32;
                        for i in 0..head_dim {
                            dot += q_rot[qt * head_dim + i] * k_rot[kt * head_dim + i];
                        }
                        scores[kt] = dot * scale;
                    }
                    let max_v = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for v in &mut scores {
                        *v = (*v - max_v).exp();
                        sum += *v;
                    }
                    for v in &mut scores {
                        *v /= sum;
                    }
                    let dst = &mut out_ref[qt * d_model + h_off..qt * d_model + h_off + head_dim];
                    for (kt, &p) in scores.iter().enumerate() {
                        for i in 0..head_dim {
                            dst[i] += p * qkv[kt * stride_qkv + 2 * d_model + h_off + i];
                        }
                    }
                }
            }
            let max_diff = out_fast
                .iter()
                .zip(out_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "Attention (masked={}) max_diff={max_diff:.3e} >= 1e-5",
                valid_mask.is_some()
            );
        }
    }
}
