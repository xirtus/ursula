//! Core zero-dependency neural network primitives (Conv1d, ConvTranspose1d,
//! LayerNorm, SiLU, LeakyReLU, DilatedResBlock, and deterministic Gaussian PRNG).
//!
//! All 1D sequence tensors use channel-major `[C, T]` layout (contiguous along time `T`)
//! for cache-friendly auto-vectorized execution.

use crate::f16::{read_f16_vec, read_f32_vec, write_f16_slice, write_f32_slice};

/// Deterministic 64-bit PRNG (SplitMix64) + Box-Muller standard normal sampler.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
    spare: Option<f32>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
            spare: None,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `(0, 1)`.
    #[inline]
    pub fn next_f32_open(&mut self) -> f32 {
        // 24 bits of precision in (0, 1)
        let u = (self.next_u64() >> 40) as u32;
        ((u as f32) + 0.5) / 16_777_216.0
    }

    /// Standard normal `N(0, 1)` via Box-Muller transform.
    #[inline]
    pub fn randn(&mut self) -> f32 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.next_f32_open().max(1e-7);
        let u2 = self.next_f32_open();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f32::consts::TAU * u2;
        let z0 = r * theta.cos();
        let z1 = r * theta.sin();
        self.spare = Some(z1);
        z0
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn silu_inplace(buf: &mut [f32]) {
    for v in buf.iter_mut() {
        *v = silu(*v);
    }
}

#[inline]
pub fn leaky_relu(x: f32, slope: f32) -> f32 {
    if x >= 0.0 {
        x
    } else {
        slope * x
    }
}

#[inline]
pub fn leaky_relu_inplace(buf: &mut [f32], slope: f32) {
    for v in buf.iter_mut() {
        if *v < 0.0 {
            *v *= slope;
        }
    }
}

/// 1D Convolution matching PyTorch `nn.Conv1d(c_in, c_out, kernel_size, stride, padding, dilation)`.
/// Weight shape: `[c_out, c_in, kernel_size]` row-major.
#[derive(Clone, Debug)]
pub struct Conv1d {
    pub c_in: usize,
    pub c_out: usize,
    pub kernel_size: usize,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Conv1d {
    pub fn read(
        data: &[u8],
        cursor: &mut usize,
        c_in: usize,
        c_out: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
    ) -> Result<Self, String> {
        let w_len = c_out * c_in * kernel_size;
        let weight = read_f16_vec(data, cursor, w_len)?;
        let bias = read_f32_vec(data, cursor, c_out)?;
        Ok(Self {
            c_in,
            c_out,
            kernel_size,
            stride,
            padding,
            dilation,
            weight,
            bias,
        })
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        write_f16_slice(out, &self.weight);
        write_f32_slice(out, &self.bias);
    }

    /// Output sequence length matching PyTorch `Conv1d`.
    pub fn output_len(&self, in_len: usize) -> usize {
        if in_len == 0 {
            return 0;
        }
        let eff_k = self.dilation * (self.kernel_size - 1) + 1;
        let padded = in_len + 2 * self.padding;
        if padded < eff_k {
            0
        } else {
            (padded - eff_k) / self.stride + 1
        }
    }

    /// Forward pass on channel-major `input` of shape `[c_in, in_len]`.
    /// Returns `(output, out_len)` with shape `[c_out, out_len]`.
    pub fn forward(&self, input: &[f32], in_len: usize) -> (Vec<f32>, usize) {
        debug_assert_eq!(input.len(), self.c_in * in_len);
        let out_len = self.output_len(in_len);
        let mut out = vec![0.0f32; self.c_out * out_len];
        if out_len == 0 {
            return (out, 0);
        }

        // Fast path: pointwise Conv1d (k=1, stride=1, pad=0)
        if self.kernel_size == 1 && self.stride == 1 && self.padding == 0 {
            for oc in 0..self.c_out {
                let b = self.bias[oc];
                let o_row = &mut out[oc * out_len..(oc + 1) * out_len];
                o_row.fill(b);
                let w_base = oc * self.c_in;
                for ic in 0..self.c_in {
                    let w = self.weight[w_base + ic];
                    let i_row = &input[ic * in_len..(ic + 1) * in_len];
                    for t in 0..out_len {
                        o_row[t] += w * i_row[t];
                    }
                }
            }
            return (out, out_len);
        }

        // Fast path: stride == 1 (covers all ResBlocks, conv_pre, conv_post, dur_c1/c2)
        if self.stride == 1 {
            let pad = self.padding as isize;
            let dil = self.dilation as isize;
            let in_len_i = in_len as isize;
            for oc in 0..self.c_out {
                let b = self.bias[oc];
                let o_row = &mut out[oc * out_len..(oc + 1) * out_len];
                o_row.fill(b);
                for ic in 0..self.c_in {
                    let i_row = &input[ic * in_len..(ic + 1) * in_len];
                    let w_base = (oc * self.c_in + ic) * self.kernel_size;
                    for ki in 0..self.kernel_size {
                        let w = self.weight[w_base + ki];
                        let offset = (ki as isize) * dil - pad;
                        // Valid output t satisfies: 0 <= t + offset < in_len
                        let t_start = (-offset).max(0) as usize;
                        let t_end = (in_len_i - offset).min(out_len as isize).max(0) as usize;
                        if t_start < t_end {
                            let i_start = (t_start as isize + offset) as usize;
                            let count = t_end - t_start;
                            let dst = &mut o_row[t_start..t_end];
                            let src = &i_row[i_start..i_start + count];
                            for idx in 0..count {
                                dst[idx] += w * src[idx];
                            }
                        }
                    }
                }
            }
            return (out, out_len);
        }

        // General strided Conv1d (used by NSF noise_convs)
        let pad = self.padding as isize;
        let dil = self.dilation as isize;
        let stride = self.stride as isize;
        let in_len_i = in_len as isize;
        for oc in 0..self.c_out {
            let b = self.bias[oc];
            let o_row = &mut out[oc * out_len..(oc + 1) * out_len];
            o_row.fill(b);
            for ic in 0..self.c_in {
                let i_row = &input[ic * in_len..(ic + 1) * in_len];
                let w_base = (oc * self.c_in + ic) * self.kernel_size;
                for ki in 0..self.kernel_size {
                    let w = self.weight[w_base + ki];
                    let k_off = (ki as isize) * dil - pad;
                    for t in 0..out_len {
                        let pos = (t as isize) * stride + k_off;
                        if pos >= 0 && pos < in_len_i {
                            o_row[t] += w * i_row[pos as usize];
                        }
                    }
                }
            }
        }
        (out, out_len)
    }
}

/// 1D Transposed Convolution matching PyTorch `nn.ConvTranspose1d`.
/// Weight shape: `[c_in, c_out, kernel_size]` row-major (PyTorch convention).
#[derive(Clone, Debug)]
pub struct ConvTranspose1d {
    pub c_in: usize,
    pub c_out: usize,
    pub kernel_size: usize,
    pub stride: usize,
    pub padding: usize,
    pub output_padding: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl ConvTranspose1d {
    pub fn read(
        data: &[u8],
        cursor: &mut usize,
        c_in: usize,
        c_out: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        output_padding: usize,
    ) -> Result<Self, String> {
        let w_len = c_in * c_out * kernel_size;
        let weight = read_f16_vec(data, cursor, w_len)?;
        let bias = read_f32_vec(data, cursor, c_out)?;
        Ok(Self {
            c_in,
            c_out,
            kernel_size,
            stride,
            padding,
            output_padding,
            weight,
            bias,
        })
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        write_f16_slice(out, &self.weight);
        write_f32_slice(out, &self.bias);
    }

    /// Output sequence length matching PyTorch `ConvTranspose1d`.
    pub fn output_len(&self, in_len: usize) -> usize {
        if in_len == 0 {
            return 0;
        }
        (in_len - 1) * self.stride + self.kernel_size + self.output_padding - 2 * self.padding
    }

    /// Forward pass on channel-major `input` of shape `[c_in, in_len]`.
    pub fn forward(&self, input: &[f32], in_len: usize) -> (Vec<f32>, usize) {
        debug_assert_eq!(input.len(), self.c_in * in_len);
        let out_len = self.output_len(in_len);
        let mut out = vec![0.0f32; self.c_out * out_len];
        if out_len == 0 {
            return (out, 0);
        }

        let pad = self.padding as isize;
        let stride = self.stride as isize;
        let out_len_i = out_len as isize;

        for oc in 0..self.c_out {
            let b = self.bias[oc];
            let o_row = &mut out[oc * out_len..(oc + 1) * out_len];
            o_row.fill(b);
            for ic in 0..self.c_in {
                let i_row = &input[ic * in_len..(ic + 1) * in_len];
                let w_base = (ic * self.c_out + oc) * self.kernel_size;
                for ki in 0..self.kernel_size {
                    let w = self.weight[w_base + ki];
                    let k_off = ki as isize - pad;
                    for t in 0..in_len {
                        let pos = (t as isize) * stride + k_off;
                        if pos >= 0 && pos < out_len_i {
                            o_row[pos as usize] += w * i_row[t];
                        }
                    }
                }
            }
        }
        (out, out_len)
    }
}

/// Channel-wise LayerNorm (`eps = 1e-5`) operating at each timestep `t` across `C` channels.
#[derive(Clone, Debug)]
pub struct LayerNorm {
    pub channels: usize,
    pub eps: f32,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl LayerNorm {
    pub fn read(data: &[u8], cursor: &mut usize, channels: usize, eps: f32) -> Result<Self, String> {
        let weight = read_f32_vec(data, cursor, channels)?;
        let bias = read_f32_vec(data, cursor, channels)?;
        Ok(Self {
            channels,
            eps,
            weight,
            bias,
        })
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        write_f32_slice(out, &self.weight);
        write_f32_slice(out, &self.bias);
    }

    /// Normalize channel-major `[C, T]` buffer in place.
    pub fn forward_inplace(&self, buf: &mut [f32], len: usize) {
        let c = self.channels;
        debug_assert_eq!(buf.len(), c * len);
        let inv_c = 1.0 / (c as f32);
        for t in 0..len {
            let mut sum = 0.0f32;
            for ch in 0..c {
                sum += buf[ch * len + t];
            }
            let mean = sum * inv_c;
            let mut var_sum = 0.0f32;
            for ch in 0..c {
                let d = buf[ch * len + t] - mean;
                var_sum += d * d;
            }
            let inv_std = 1.0 / (var_sum * inv_c + self.eps).sqrt();
            for ch in 0..c {
                let idx = ch * len + t;
                buf[idx] = (buf[idx] - mean) * inv_std * self.weight[ch] + self.bias[ch];
            }
        }
    }
}

/// Residual Dilated Conv1D Block: `x + SiLU(LayerNorm(Conv1d(x)))`.
#[derive(Clone, Debug)]
pub struct DilatedResBlock {
    pub conv: Conv1d,
    pub norm: LayerNorm,
}

impl DilatedResBlock {
    pub fn read(
        data: &[u8],
        cursor: &mut usize,
        channels: usize,
        kernel_size: usize,
        dilation: usize,
    ) -> Result<Self, String> {
        let pad = (kernel_size / 2) * dilation;
        let conv = Conv1d::read(
            data,
            cursor,
            channels,
            channels,
            kernel_size,
            1,
            pad,
            dilation,
        )?;
        let norm = LayerNorm::read(data, cursor, channels, 1e-5)?;
        Ok(Self { conv, norm })
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        self.conv.write(out);
        self.norm.write(out);
    }

    pub fn forward(&self, x: &[f32], len: usize) -> Vec<f32> {
        let (mut h, out_len) = self.conv.forward(x, len);
        debug_assert_eq!(out_len, len);
        self.norm.forward_inplace(&mut h, len);
        silu_inplace(&mut h);
        for (dst, &src) in h.iter_mut().zip(x.iter()) {
            *dst += src;
        }
        h
    }
}

// ============================================================================
// Zero-Dependency Linear / Matmul Kernels (AArch64 NEON 4x4 + Scalar Fallback)
// ============================================================================

#[inline]
fn validate_linear_dims(
    w_len: usize,
    b_len: usize,
    x_len: usize,
    out_len: usize,
    t_frames: usize,
    k: usize,
    m: usize,
) {
    assert_eq!(
        w_len,
        m.checked_mul(k).expect("linear weight size overflow"),
        "linear weight length mismatch"
    );
    assert_eq!(b_len, m, "linear bias length mismatch");
    assert_eq!(
        x_len,
        t_frames.checked_mul(k).expect("linear input size overflow"),
        "linear input length mismatch"
    );
    assert_eq!(
        out_len,
        t_frames
            .checked_mul(m)
            .expect("linear output size overflow"),
        "linear output length mismatch"
    );
}

/// Portable 4-frame tiled scalar FP32 linear projection:
/// `out[t, oc] = b[oc] + sum_i x[t, i] * w[oc, i]`.
/// Handles arbitrary `t_frames`, `k`, and `m` (including odd tails).
pub fn linear_scalar_4frame_f32(
    w: &[f32],
    b: &[f32],
    x: &[f32],
    t_frames: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
) {
    validate_linear_dims(w.len(), b.len(), x.len(), out.len(), t_frames, k, m);
    if t_frames == 0 || m == 0 {
        return;
    }
    if k == 0 {
        for t in 0..t_frames {
            out[t * m..(t + 1) * m].copy_from_slice(b);
        }
        return;
    }

    let mut t = 0usize;
    while t + 4 <= t_frames {
        let x0 = &x[t * k..(t + 1) * k];
        let x1 = &x[(t + 1) * k..(t + 2) * k];
        let x2 = &x[(t + 2) * k..(t + 3) * k];
        let x3 = &x[(t + 3) * k..(t + 4) * k];
        let o0 = t * m;
        let o1 = (t + 1) * m;
        let o2 = (t + 2) * m;
        let o3 = (t + 3) * m;

        for oc in 0..m {
            let wr = &w[oc * k..(oc + 1) * k];
            let bias = b[oc];
            let (mut s0, mut s1, mut s2, mut s3) = (bias, bias, bias, bias);
            for i in 0..k {
                let wi = wr[i];
                s0 += x0[i] * wi;
                s1 += x1[i] * wi;
                s2 += x2[i] * wi;
                s3 += x3[i] * wi;
            }
            out[o0 + oc] = s0;
            out[o1 + oc] = s1;
            out[o2 + oc] = s2;
            out[o3 + oc] = s3;
        }
        t += 4;
    }

    while t < t_frames {
        let x0 = &x[t * k..(t + 1) * k];
        let o_row = &mut out[t * m..(t + 1) * m];
        for oc in 0..m {
            let wr = &w[oc * k..(oc + 1) * k];
            let mut s = b[oc];
            for i in 0..k {
                s += x0[i] * wr[i];
            }
            o_row[oc] = s;
        }
        t += 1;
    }
}

/// Portable 4-frame tiled scalar FP16-weight linear projection using the 256 KiB exact LUT.
/// Handles arbitrary `t_frames`, `k`, and `m` (including odd tails).
pub fn linear_scalar_4frame_f16(
    w_f16: &[u16],
    b: &[f32],
    x: &[f32],
    t_frames: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
) {
    validate_linear_dims(w_f16.len(), b.len(), x.len(), out.len(), t_frames, k, m);
    if t_frames == 0 || m == 0 {
        return;
    }
    if k == 0 {
        for t in 0..t_frames {
            out[t * m..(t + 1) * m].copy_from_slice(b);
        }
        return;
    }

    let mut t = 0usize;
    while t + 4 <= t_frames {
        let x0 = &x[t * k..(t + 1) * k];
        let x1 = &x[(t + 1) * k..(t + 2) * k];
        let x2 = &x[(t + 2) * k..(t + 3) * k];
        let x3 = &x[(t + 3) * k..(t + 4) * k];
        let o0 = t * m;
        let o1 = (t + 1) * m;
        let o2 = (t + 2) * m;
        let o3 = (t + 3) * m;

        for oc in 0..m {
            let wr = &w_f16[oc * k..(oc + 1) * k];
            let bias = b[oc];
            let (mut s0, mut s1, mut s2, mut s3) = (bias, bias, bias, bias);
            for i in 0..k {
                let wi = crate::f16::f16_to_f32_lut(wr[i]);
                s0 += x0[i] * wi;
                s1 += x1[i] * wi;
                s2 += x2[i] * wi;
                s3 += x3[i] * wi;
            }
            out[o0 + oc] = s0;
            out[o1 + oc] = s1;
            out[o2 + oc] = s2;
            out[o3 + oc] = s3;
        }
        t += 4;
    }

    while t < t_frames {
        let x0 = &x[t * k..(t + 1) * k];
        let o_row = &mut out[t * m..(t + 1) * m];
        for oc in 0..m {
            let wr = &w_f16[oc * k..(oc + 1) * k];
            let mut s = b[oc];
            for i in 0..k {
                s += x0[i] * crate::f16::f16_to_f32_lut(wr[i]);
            }
            o_row[oc] = s;
        }
        t += 1;
    }
}

/// Minimum MACs (`t_frames * k * m`) required before dispatching across `std::thread::scope`.
/// Below this threshold, linear projections execute synchronously on the calling thread with
/// zero thread-spawn overhead.
pub const LINEAR_PARALLEL_MIN_MACS: usize = 524_288;

#[inline]
fn linear_thread_count(t_frames: usize, k: usize, m: usize) -> usize {
    let macs = t_frames.saturating_mul(k).saturating_mul(m);
    if macs < LINEAR_PARALLEL_MIN_MACS {
        return 1;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(4)
}

/// Exact element count for a weight matrix `[m, k]` packed into contiguous 8-channel strips
/// `[m.div_ceil(8), k, 8]` (with zero-padded tail lanes when `m % 8 != 0`).
#[inline]
pub fn packed_weight_oc8_len(m: usize, k: usize) -> usize {
    m.div_ceil(8)
        .checked_mul(k)
        .and_then(|v| v.checked_mul(8))
        .expect("packed oc8 weight size overflow")
}

/// Pack a single strip of `valid_oc` (`1..=8`) rows starting at `oc_start` from row-major
/// `w [m, k]` into contiguous `[k, 8]` layout `dst` (zero-padding lanes `valid_oc..8`).
#[inline]
fn pack_strip_oc8_into_f32(
    w: &[f32],
    oc_start: usize,
    valid_oc: usize,
    k: usize,
    dst: &mut [f32],
) {
    debug_assert!(valid_oc > 0 && valid_oc <= 8);
    debug_assert_eq!(dst.len(), k * 8);
    debug_assert!((oc_start + valid_oc) * k <= w.len());

    #[cfg(target_arch = "aarch64")]
    if valid_oc == 8 {
        use std::arch::aarch64::*;
        let k_vec = k & !3;
        let wp = w.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: `valid_oc == 8` and `(oc_start + 8) * k <= w.len()`, `dst.len() == k * 8`.
        // AdvSIMD/NEON is architecturally mandatory on `aarch64`, and `vld1q_f32`/`vst1q_f32`
        // only require `f32` (4-byte) alignment. Every `i + 4 <= k_vec <= k` stays strictly
        // within each row and within `dst`. `dst` cannot alias `w` by Rust borrow rules.
        unsafe {
            let r0 = wp.add(oc_start * k);
            let r1 = wp.add((oc_start + 1) * k);
            let r2 = wp.add((oc_start + 2) * k);
            let r3 = wp.add((oc_start + 3) * k);
            let r4 = wp.add((oc_start + 4) * k);
            let r5 = wp.add((oc_start + 5) * k);
            let r6 = wp.add((oc_start + 6) * k);
            let r7 = wp.add((oc_start + 7) * k);

            let mut i = 0usize;
            while i < k_vec {
                // Transpose top 4 rows x 4 cols -> dst[(i..i+4) * 8 + 0..4]
                let a0 = vld1q_f32(r0.add(i));
                let a1 = vld1q_f32(r1.add(i));
                let a2 = vld1q_f32(r2.add(i));
                let a3 = vld1q_f32(r3.add(i));
                let t0 = vtrn1q_f32(a0, a1);
                let t1 = vtrn2q_f32(a0, a1);
                let t2 = vtrn1q_f32(a2, a3);
                let t3 = vtrn2q_f32(a2, a3);
                vst1q_f32(
                    dp.add(i * 8),
                    vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)),
                );
                vst1q_f32(
                    dp.add((i + 1) * 8),
                    vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)),
                );
                vst1q_f32(
                    dp.add((i + 2) * 8),
                    vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)),
                );
                vst1q_f32(
                    dp.add((i + 3) * 8),
                    vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)),
                );

                // Transpose bottom 4 rows x 4 cols -> dst[(i..i+4) * 8 + 4..8]
                let b0 = vld1q_f32(r4.add(i));
                let b1 = vld1q_f32(r5.add(i));
                let b2 = vld1q_f32(r6.add(i));
                let b3 = vld1q_f32(r7.add(i));
                let u0 = vtrn1q_f32(b0, b1);
                let u1 = vtrn2q_f32(b0, b1);
                let u2 = vtrn1q_f32(b2, b3);
                let u3 = vtrn2q_f32(b2, b3);
                vst1q_f32(
                    dp.add(i * 8 + 4),
                    vcombine_f32(vget_low_f32(u0), vget_low_f32(u2)),
                );
                vst1q_f32(
                    dp.add((i + 1) * 8 + 4),
                    vcombine_f32(vget_low_f32(u1), vget_low_f32(u3)),
                );
                vst1q_f32(
                    dp.add((i + 2) * 8 + 4),
                    vcombine_f32(vget_high_f32(u0), vget_high_f32(u2)),
                );
                vst1q_f32(
                    dp.add((i + 3) * 8 + 4),
                    vcombine_f32(vget_high_f32(u1), vget_high_f32(u3)),
                );
                i += 4;
            }
            while i < k {
                let d = dp.add(i * 8);
                *d = *r0.add(i);
                *d.add(1) = *r1.add(i);
                *d.add(2) = *r2.add(i);
                *d.add(3) = *r3.add(i);
                *d.add(4) = *r4.add(i);
                *d.add(5) = *r5.add(i);
                *d.add(6) = *r6.add(i);
                *d.add(7) = *r7.add(i);
                i += 1;
            }
        }
        return;
    }

    for i in 0..k {
        let base = i * 8;
        for lane in 0..valid_oc {
            dst[base + lane] = w[(oc_start + lane) * k + i];
        }
        for lane in valid_oc..8 {
            dst[base + lane] = 0.0;
        }
    }
}

/// Pack row-major weight `w [m, k]` into caller-supplied contiguous 8-channel strips
/// `[m.div_ceil(8), k, 8]` (zero-padding any trailing `m % 8 != 0` lanes).
pub fn pack_weight_oc8_into_f32(w: &[f32], m: usize, k: usize, packed: &mut [f32]) {
    assert_eq!(
        w.len(),
        m.checked_mul(k).expect("pack_weight_oc8 weight size overflow"),
        "pack_weight_oc8 weight length mismatch"
    );
    assert_eq!(
        packed.len(),
        packed_weight_oc8_len(m, k),
        "pack_weight_oc8 destination length mismatch"
    );
    if m == 0 || k == 0 {
        return;
    }
    let n_strips = m.div_ceil(8);
    let strip_stride = k * 8;
    for s in 0..n_strips {
        let oc_start = s * 8;
        let valid_oc = (m - oc_start).min(8);
        pack_strip_oc8_into_f32(
            w,
            oc_start,
            valid_oc,
            k,
            &mut packed[s * strip_stride..(s + 1) * strip_stride],
        );
    }
}

/// Pack row-major weight `w [m, k]` into contiguous 8-channel strips `[m.div_ceil(8), k, 8]`
/// for register-blocked outer-product NEON GEMM (`linear_frame_major_packed_f32`).
pub fn pack_weight_oc8_f32(w: &[f32], m: usize, k: usize) -> Vec<f32> {
    let mut packed = vec![0.0f32; packed_weight_oc8_len(m, k)];
    pack_weight_oc8_into_f32(w, m, k, &mut packed);
    packed
}

#[derive(Clone, Copy)]
struct SendMutF32Ptr(*mut f32);

// SAFETY: `SendMutF32Ptr` is only used inside `std::thread::scope` where each worker thread
// receives a mathematically disjoint column range `[oc_start..oc_end)` of every row in
// `out [t_frames, m]` and never accesses any index outside its assigned columns.
unsafe impl Send for SendMutF32Ptr {}
unsafe impl Sync for SendMutF32Ptr {}

/// Execute one packed 8-channel strip `w_strip [k, 8]` across all `t_frames` frames using
/// register-blocked outer-product NEON (`8x8` -> `4x8` -> `1x8` with `vfmaq_laneq_f32`,
/// ZERO `vpaddq_f32` horizontal reductions inside the K loop).
///
/// # Safety
/// - `w_strip.len() == k * 8`, `x.len() == t_frames * k`, `b.len() == m`.
/// - `oc_base < m`, `valid_oc == (m - oc_base).min(8)` (`1..=8`).
/// - `out_ptr` points to a valid writable buffer of at least `t_frames * m` floats, and no
///   other thread concurrently reads or writes columns `oc_base..oc_base + valid_oc` of any row.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn linear_neon_packed_strip_f32(
    w_strip: &[f32],
    b: &[f32],
    x: &[f32],
    t_frames: usize,
    k: usize,
    m: usize,
    oc_base: usize,
    valid_oc: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;

    debug_assert_eq!(w_strip.len(), k * 8);
    debug_assert_eq!(x.len(), t_frames * k);
    debug_assert_eq!(b.len(), m);
    debug_assert!(valid_oc > 0 && valid_oc <= 8 && oc_base + valid_oc <= m);

    let k_vec = k & !3;
    let wp = w_strip.as_ptr();
    let xp = x.as_ptr();

    let (b_lo, b_hi) = if valid_oc == 8 {
        let bp = b.as_ptr().add(oc_base);
        (vld1q_f32(bp), vld1q_f32(bp.add(4)))
    } else {
        let mut b_tmp = [0.0f32; 8];
        b_tmp[..valid_oc].copy_from_slice(&b[oc_base..oc_base + valid_oc]);
        (vld1q_f32(b_tmp.as_ptr()), vld1q_f32(b_tmp.as_ptr().add(4)))
    };

    #[inline(always)]
    unsafe fn store_row(
        op: *mut f32,
        row: usize,
        m: usize,
        oc_base: usize,
        valid_oc: usize,
        lo: float32x4_t,
        hi: float32x4_t,
    ) {
        let dst = op.add(row * m + oc_base);
        if valid_oc == 8 {
            vst1q_f32(dst, lo);
            vst1q_f32(dst.add(4), hi);
        } else {
            let mut tmp = [0.0f32; 8];
            vst1q_f32(tmp.as_mut_ptr(), lo);
            vst1q_f32(tmp.as_mut_ptr().add(4), hi);
            std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, valid_oc);
        }
    }

    let mut t = 0usize;

    // 8x8 outer-product micro-kernel: 16 independent float32x4_t accumulators saturate all 4
    // FP32 FMA pipelines on Apple Silicon without RAW stalls or register spills (26/32 vregs).
    while t + 8 <= t_frames {
        let x0 = xp.add(t * k);
        let x1 = xp.add((t + 1) * k);
        let x2 = xp.add((t + 2) * k);
        let x3 = xp.add((t + 3) * k);
        let x4 = xp.add((t + 4) * k);
        let x5 = xp.add((t + 5) * k);
        let x6 = xp.add((t + 6) * k);
        let x7 = xp.add((t + 7) * k);

        let (mut c0a, mut c0b) = (b_lo, b_hi);
        let (mut c1a, mut c1b) = (b_lo, b_hi);
        let (mut c2a, mut c2b) = (b_lo, b_hi);
        let (mut c3a, mut c3b) = (b_lo, b_hi);
        let (mut c4a, mut c4b) = (b_lo, b_hi);
        let (mut c5a, mut c5b) = (b_lo, b_hi);
        let (mut c6a, mut c6b) = (b_lo, b_hi);
        let (mut c7a, mut c7b) = (b_lo, b_hi);

        let mut i = 0usize;
        while i < k_vec {
            let xv0 = vld1q_f32(x0.add(i));
            let xv1 = vld1q_f32(x1.add(i));
            let xv2 = vld1q_f32(x2.add(i));
            let xv3 = vld1q_f32(x3.add(i));
            let xv4 = vld1q_f32(x4.add(i));
            let xv5 = vld1q_f32(x5.add(i));
            let xv6 = vld1q_f32(x6.add(i));
            let xv7 = vld1q_f32(x7.add(i));

            macro_rules! kstep8 {
                ($lane:literal, $off:literal) => {{
                    let w_row = wp.add((i + $off) * 8);
                    let wa = vld1q_f32(w_row);
                    let wb = vld1q_f32(w_row.add(4));
                    c0a = vfmaq_laneq_f32::<$lane>(c0a, wa, xv0);
                    c0b = vfmaq_laneq_f32::<$lane>(c0b, wb, xv0);
                    c1a = vfmaq_laneq_f32::<$lane>(c1a, wa, xv1);
                    c1b = vfmaq_laneq_f32::<$lane>(c1b, wb, xv1);
                    c2a = vfmaq_laneq_f32::<$lane>(c2a, wa, xv2);
                    c2b = vfmaq_laneq_f32::<$lane>(c2b, wb, xv2);
                    c3a = vfmaq_laneq_f32::<$lane>(c3a, wa, xv3);
                    c3b = vfmaq_laneq_f32::<$lane>(c3b, wb, xv3);
                    c4a = vfmaq_laneq_f32::<$lane>(c4a, wa, xv4);
                    c4b = vfmaq_laneq_f32::<$lane>(c4b, wb, xv4);
                    c5a = vfmaq_laneq_f32::<$lane>(c5a, wa, xv5);
                    c5b = vfmaq_laneq_f32::<$lane>(c5b, wb, xv5);
                    c6a = vfmaq_laneq_f32::<$lane>(c6a, wa, xv6);
                    c6b = vfmaq_laneq_f32::<$lane>(c6b, wb, xv6);
                    c7a = vfmaq_laneq_f32::<$lane>(c7a, wa, xv7);
                    c7b = vfmaq_laneq_f32::<$lane>(c7b, wb, xv7);
                }};
            }

            kstep8!(0, 0);
            kstep8!(1, 1);
            kstep8!(2, 2);
            kstep8!(3, 3);
            i += 4;
        }

        while i < k {
            let w_row = wp.add(i * 8);
            let wa = vld1q_f32(w_row);
            let wb = vld1q_f32(w_row.add(4));
            let s0 = *x0.add(i);
            let s1 = *x1.add(i);
            let s2 = *x2.add(i);
            let s3 = *x3.add(i);
            let s4 = *x4.add(i);
            let s5 = *x5.add(i);
            let s6 = *x6.add(i);
            let s7 = *x7.add(i);
            c0a = vfmaq_n_f32(c0a, wa, s0);
            c0b = vfmaq_n_f32(c0b, wb, s0);
            c1a = vfmaq_n_f32(c1a, wa, s1);
            c1b = vfmaq_n_f32(c1b, wb, s1);
            c2a = vfmaq_n_f32(c2a, wa, s2);
            c2b = vfmaq_n_f32(c2b, wb, s2);
            c3a = vfmaq_n_f32(c3a, wa, s3);
            c3b = vfmaq_n_f32(c3b, wb, s3);
            c4a = vfmaq_n_f32(c4a, wa, s4);
            c4b = vfmaq_n_f32(c4b, wb, s4);
            c5a = vfmaq_n_f32(c5a, wa, s5);
            c5b = vfmaq_n_f32(c5b, wb, s5);
            c6a = vfmaq_n_f32(c6a, wa, s6);
            c6b = vfmaq_n_f32(c6b, wb, s6);
            c7a = vfmaq_n_f32(c7a, wa, s7);
            c7b = vfmaq_n_f32(c7b, wb, s7);
            i += 1;
        }

        store_row(out_ptr, t, m, oc_base, valid_oc, c0a, c0b);
        store_row(out_ptr, t + 1, m, oc_base, valid_oc, c1a, c1b);
        store_row(out_ptr, t + 2, m, oc_base, valid_oc, c2a, c2b);
        store_row(out_ptr, t + 3, m, oc_base, valid_oc, c3a, c3b);
        store_row(out_ptr, t + 4, m, oc_base, valid_oc, c4a, c4b);
        store_row(out_ptr, t + 5, m, oc_base, valid_oc, c5a, c5b);
        store_row(out_ptr, t + 6, m, oc_base, valid_oc, c6a, c6b);
        store_row(out_ptr, t + 7, m, oc_base, valid_oc, c7a, c7b);
        t += 8;
    }

    // 4x8 outer-product micro-kernel for remaining 4..7 frames.
    if t + 4 <= t_frames {
        let x0 = xp.add(t * k);
        let x1 = xp.add((t + 1) * k);
        let x2 = xp.add((t + 2) * k);
        let x3 = xp.add((t + 3) * k);

        let (mut c0a, mut c0b) = (b_lo, b_hi);
        let (mut c1a, mut c1b) = (b_lo, b_hi);
        let (mut c2a, mut c2b) = (b_lo, b_hi);
        let (mut c3a, mut c3b) = (b_lo, b_hi);

        let mut i = 0usize;
        while i < k_vec {
            let xv0 = vld1q_f32(x0.add(i));
            let xv1 = vld1q_f32(x1.add(i));
            let xv2 = vld1q_f32(x2.add(i));
            let xv3 = vld1q_f32(x3.add(i));

            macro_rules! kstep4 {
                ($lane:literal, $off:literal) => {{
                    let w_row = wp.add((i + $off) * 8);
                    let wa = vld1q_f32(w_row);
                    let wb = vld1q_f32(w_row.add(4));
                    c0a = vfmaq_laneq_f32::<$lane>(c0a, wa, xv0);
                    c0b = vfmaq_laneq_f32::<$lane>(c0b, wb, xv0);
                    c1a = vfmaq_laneq_f32::<$lane>(c1a, wa, xv1);
                    c1b = vfmaq_laneq_f32::<$lane>(c1b, wb, xv1);
                    c2a = vfmaq_laneq_f32::<$lane>(c2a, wa, xv2);
                    c2b = vfmaq_laneq_f32::<$lane>(c2b, wb, xv2);
                    c3a = vfmaq_laneq_f32::<$lane>(c3a, wa, xv3);
                    c3b = vfmaq_laneq_f32::<$lane>(c3b, wb, xv3);
                }};
            }

            kstep4!(0, 0);
            kstep4!(1, 1);
            kstep4!(2, 2);
            kstep4!(3, 3);
            i += 4;
        }

        while i < k {
            let w_row = wp.add(i * 8);
            let wa = vld1q_f32(w_row);
            let wb = vld1q_f32(w_row.add(4));
            let s0 = *x0.add(i);
            let s1 = *x1.add(i);
            let s2 = *x2.add(i);
            let s3 = *x3.add(i);
            c0a = vfmaq_n_f32(c0a, wa, s0);
            c0b = vfmaq_n_f32(c0b, wb, s0);
            c1a = vfmaq_n_f32(c1a, wa, s1);
            c1b = vfmaq_n_f32(c1b, wb, s1);
            c2a = vfmaq_n_f32(c2a, wa, s2);
            c2b = vfmaq_n_f32(c2b, wb, s2);
            c3a = vfmaq_n_f32(c3a, wa, s3);
            c3b = vfmaq_n_f32(c3b, wb, s3);
            i += 1;
        }

        store_row(out_ptr, t, m, oc_base, valid_oc, c0a, c0b);
        store_row(out_ptr, t + 1, m, oc_base, valid_oc, c1a, c1b);
        store_row(out_ptr, t + 2, m, oc_base, valid_oc, c2a, c2b);
        store_row(out_ptr, t + 3, m, oc_base, valid_oc, c3a, c3b);
        t += 4;
    }

    // 1x8 outer-product micro-kernel for final 0..3 frames.
    while t < t_frames {
        let x0 = xp.add(t * k);
        let (mut c0a, mut c0b) = (b_lo, b_hi);

        let mut i = 0usize;
        while i < k_vec {
            let xv0 = vld1q_f32(x0.add(i));
            macro_rules! kstep1 {
                ($lane:literal, $off:literal) => {{
                    let w_row = wp.add((i + $off) * 8);
                    let wa = vld1q_f32(w_row);
                    let wb = vld1q_f32(w_row.add(4));
                    c0a = vfmaq_laneq_f32::<$lane>(c0a, wa, xv0);
                    c0b = vfmaq_laneq_f32::<$lane>(c0b, wb, xv0);
                }};
            }
            kstep1!(0, 0);
            kstep1!(1, 1);
            kstep1!(2, 2);
            kstep1!(3, 3);
            i += 4;
        }

        while i < k {
            let w_row = wp.add(i * 8);
            let s0 = *x0.add(i);
            c0a = vfmaq_n_f32(c0a, vld1q_f32(w_row), s0);
            c0b = vfmaq_n_f32(c0b, vld1q_f32(w_row.add(4)), s0);
            i += 1;
        }

        store_row(out_ptr, t, m, oc_base, valid_oc, c0a, c0b);
        t += 1;
    }
}

/// Portable scalar fallback for one packed 8-channel strip `w_strip [k, 8]`.
///
/// # Safety
/// Same bounds & column-disjointness contract as [`linear_neon_packed_strip_f32`].
#[cfg(not(target_arch = "aarch64"))]
#[inline]
unsafe fn linear_scalar_packed_strip_f32(
    w_strip: &[f32],
    b: &[f32],
    x: &[f32],
    t_frames: usize,
    k: usize,
    m: usize,
    oc_base: usize,
    valid_oc: usize,
    out_ptr: *mut f32,
) {
    let mut bias = [0.0f32; 8];
    bias[..valid_oc].copy_from_slice(&b[oc_base..oc_base + valid_oc]);

    let mut t = 0usize;
    while t + 4 <= t_frames {
        let mut c0 = bias;
        let mut c1 = bias;
        let mut c2 = bias;
        let mut c3 = bias;
        let x0 = &x[t * k..(t + 1) * k];
        let x1 = &x[(t + 1) * k..(t + 2) * k];
        let x2 = &x[(t + 2) * k..(t + 3) * k];
        let x3 = &x[(t + 3) * k..(t + 4) * k];
        for i in 0..k {
            let wr = &w_strip[i * 8..(i + 1) * 8];
            let s0 = x0[i];
            let s1 = x1[i];
            let s2 = x2[i];
            let s3 = x3[i];
            for l in 0..8 {
                let wl = wr[l];
                c0[l] += s0 * wl;
                c1[l] += s1 * wl;
                c2[l] += s2 * wl;
                c3[l] += s3 * wl;
            }
        }
        std::ptr::copy_nonoverlapping(c0.as_ptr(), out_ptr.add(t * m + oc_base), valid_oc);
        std::ptr::copy_nonoverlapping(c1.as_ptr(), out_ptr.add((t + 1) * m + oc_base), valid_oc);
        std::ptr::copy_nonoverlapping(c2.as_ptr(), out_ptr.add((t + 2) * m + oc_base), valid_oc);
        std::ptr::copy_nonoverlapping(c3.as_ptr(), out_ptr.add((t + 3) * m + oc_base), valid_oc);
        t += 4;
    }
    while t < t_frames {
        let mut c0 = bias;
        let x0 = &x[t * k..(t + 1) * k];
        for i in 0..k {
            let wr = &w_strip[i * 8..(i + 1) * 8];
            let s0 = x0[i];
            for l in 0..8 {
                c0[l] += s0 * wr[l];
            }
        }
        std::ptr::copy_nonoverlapping(c0.as_ptr(), out_ptr.add(t * m + oc_base), valid_oc);
        t += 1;
    }
}

#[inline]
unsafe fn execute_packed_strips_range(
    w_packed: &[f32],
    b: &[f32],
    x: &[f32],
    t_frames: usize,
    k: usize,
    m: usize,
    strip_start: usize,
    strip_end: usize,
    out_ptr: *mut f32,
) {
    let strip_stride = k * 8;
    for s in strip_start..strip_end {
        let oc_base = s * 8;
        let valid_oc = (m - oc_base).min(8);
        let w_strip = &w_packed[s * strip_stride..(s + 1) * strip_stride];
        #[cfg(target_arch = "aarch64")]
        linear_neon_packed_strip_f32(w_strip, b, x, t_frames, k, m, oc_base, valid_oc, out_ptr);
        #[cfg(not(target_arch = "aarch64"))]
        linear_scalar_packed_strip_f32(w_strip, b, x, t_frames, k, m, oc_base, valid_oc, out_ptr);
    }
}

/// Frame-major FP32 linear projection using pre-packed `[m.div_ceil(8), k, 8]` weights
/// (`pack_weight_oc8_f32`): `out[t, oc] = b[oc] + sum_i x[t, i] * w[oc, i]`.
///
/// Uses an `aarch64` register-blocked `8x8`/`4x8`/`1x8` outer-product NEON micro-kernel
/// (`vfmaq_laneq_f32`, zero `vpaddq_f32`) and dispatches across up to 4 threads via
/// `std::thread::scope` when `t_frames * k * m >= LINEAR_PARALLEL_MIN_MACS`.
pub fn linear_frame_major_packed_f32(
    w_packed: &[f32],
    b: &[f32],
    x: &[f32],
    t_frames: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
) {
    assert_eq!(
        w_packed.len(),
        packed_weight_oc8_len(m, k),
        "packed linear weight length mismatch"
    );
    assert_eq!(b.len(), m, "linear bias length mismatch");
    assert_eq!(
        x.len(),
        t_frames.checked_mul(k).expect("linear input size overflow"),
        "linear input length mismatch"
    );
    assert_eq!(
        out.len(),
        t_frames.checked_mul(m).expect("linear output size overflow"),
        "linear output length mismatch"
    );

    if t_frames == 0 || m == 0 {
        return;
    }
    if k == 0 {
        for t in 0..t_frames {
            out[t * m..(t + 1) * m].copy_from_slice(b);
        }
        return;
    }

    let n_strips = m.div_ceil(8);
    let n_threads = linear_thread_count(t_frames, k, m);

    if n_threads <= 1 {
        // SAFETY: All slice lengths were validated above; `out` does not alias `w_packed`, `b`,
        // or `x`; single-threaded execution owns all columns `0..m` of `out`.
        unsafe {
            execute_packed_strips_range(w_packed, b, x, t_frames, k, m, 0, n_strips, out.as_mut_ptr());
        }
        return;
    }

    // Prefer splitting by 4-strip (32-float = 128-byte cache-line) output-channel blocks:
    // eliminates false sharing on Apple Silicon, splits weight traffic across cores, and
    // preserves full 8-frame register blocking even for short `t_frames`.
    if n_strips >= n_threads * 4 {
        let n_blocks = n_strips.div_ceil(4);
        let out_ptr = SendMutF32Ptr(out.as_mut_ptr());
        std::thread::scope(|scope| {
            for tid in 1..n_threads {
                let s_start = ((tid * n_blocks) / n_threads) * 4;
                let s_end = ((((tid + 1) * n_blocks) / n_threads) * 4).min(n_strips);
                if s_start < s_end {
                    scope.spawn(move || {
                        let ptr = out_ptr;
                        // SAFETY: Each thread `tid` owns a strictly disjoint strip range
                        // `[s_start..s_end)` -> disjoint columns `[s_start*8..min(s_end*8, m))`
                        // of `out [t_frames, m]`. All lengths were validated before `scope`.
                        unsafe {
                            execute_packed_strips_range(
                                w_packed, b, x, t_frames, k, m, s_start, s_end, ptr.0,
                            );
                        }
                    });
                }
            }
            let s0_end = ((n_blocks / n_threads) * 4).min(n_strips);
            if s0_end > 0 {
                // SAFETY: Calling thread owns `[0..s0_end)`, disjoint from all spawned threads.
                unsafe {
                    execute_packed_strips_range(
                        w_packed, b, x, t_frames, k, m, 0, s0_end, out_ptr.0,
                    );
                }
            }
        });
        return;
    }

    // Narrow-M / tall-T fallback: split safely across 8-frame row chunks via `chunks_mut`.
    let chunk_t = (t_frames.div_ceil(n_threads) + 7) & !7;
    let chunk_t = chunk_t.max(1);
    std::thread::scope(|scope| {
        let mut iter = out.chunks_mut(chunk_t * m).enumerate();
        let first = iter.next();
        for (idx, out_chunk) in iter {
            let t_start = idx * chunk_t;
            let t_cnt = out_chunk.len() / m;
            let x_chunk = &x[t_start * k..(t_start + t_cnt) * k];
            scope.spawn(move || {
                // SAFETY: `out_chunk` is an exclusively borrowed disjoint row slice of `out`
                // matching `t_cnt * m`, and `x_chunk` matches `t_cnt * k`.
                unsafe {
                    execute_packed_strips_range(
                        w_packed,
                        b,
                        x_chunk,
                        t_cnt,
                        k,
                        m,
                        0,
                        n_strips,
                        out_chunk.as_mut_ptr(),
                    );
                }
            });
        }
        if let Some((_idx, out_chunk)) = first {
            let t_cnt = out_chunk.len() / m;
            let x_chunk = &x[0..t_cnt * k];
            // SAFETY: `out_chunk` is exclusively borrowed and disjoint from all spawned chunks.
            unsafe {
                execute_packed_strips_range(
                    w_packed,
                    b,
                    x_chunk,
                    t_cnt,
                    k,
                    m,
                    0,
                    n_strips,
                    out_chunk.as_mut_ptr(),
                );
            }
        }
    });
}

/// Alias for [`linear_frame_major_packed_f32`] (`C = A @ B^T + bias` with `B` packed in `OC8` layout).
#[inline]
pub fn gemm_nt_packed_f32(
    w_packed: &[f32],
    b: &[f32],
    x: &[f32],
    t_frames: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
) {
    linear_frame_major_packed_f32(w_packed, b, x, t_frames, k, m, out);
}

#[inline]
unsafe fn execute_unpacked_strips_range(
    w: &[f32],
    b: &[f32],
    x: &[f32],
    t_frames: usize,
    k: usize,
    m: usize,
    strip_start: usize,
    strip_end: usize,
    strip_buf: &mut [f32],
    out_ptr: *mut f32,
) {
    for s in strip_start..strip_end {
        let oc_base = s * 8;
        let valid_oc = (m - oc_base).min(8);
        pack_strip_oc8_into_f32(w, oc_base, valid_oc, k, strip_buf);
        #[cfg(target_arch = "aarch64")]
        linear_neon_packed_strip_f32(strip_buf, b, x, t_frames, k, m, oc_base, valid_oc, out_ptr);
        #[cfg(not(target_arch = "aarch64"))]
        linear_scalar_packed_strip_f32(strip_buf, b, x, t_frames, k, m, oc_base, valid_oc, out_ptr);
    }
}

/// AArch64 NEON 4x4 row-major FP16-weight GEMM reading `w_f16` directly via hardware `fcvtl`/`fcvtl2`
/// (`0.5x` weight memory, no packing required), with exact tails for odd `t_frames`, `k`, and `m`.
///
/// # Safety
/// - Caller must verify `std::arch::is_aarch64_feature_detected!("fp16")`.
/// - Slice lengths must match `w_f16.len() == m*k`, `b.len() == m`, `x.len() == t_frames*k`,
///   and `out.len() == t_frames*m` (validated inside this function before pointer use).
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "fp16")]
unsafe fn linear_neon_f16_rowmajor_4x4(
    w_f16: &[u16],
    b: &[f32],
    x: &[f32],
    t_frames: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    use std::arch::asm;

    validate_linear_dims(w_f16.len(), b.len(), x.len(), out.len(), t_frames, k, m);
    if t_frames == 0 || m == 0 {
        return;
    }
    if k == 0 {
        for t in 0..t_frames {
            out[t * m..(t + 1) * m].copy_from_slice(b);
        }
        return;
    }

    let k_vec = k & !7;
    let m_vec = m & !3;
    let wp = w_f16.as_ptr();
    let xp = x.as_ptr();
    let op = out.as_mut_ptr();
    let bp = b.as_ptr();

    // SAFETY: `validate_linear_dims` verified exact overflow-free slice bounds;
    // borrow rules guarantee `out` does not alias `w_f16`, `b`, or `x`;
    // caller verified `FEAT_FP16` on little-endian `aarch64`; `ldr q` supports `u16` (2-byte)
    // alignment on AArch64 Normal memory, and `vld1q_f32`/`vst1q_f32` require `f32` alignment.
    // All inner loops are bounded strictly below `t_frames`, `m_vec <= m`, and `k_vec <= k`.
    unsafe {
        let mut t = 0usize;
        while t + 4 <= t_frames {
            let x0 = xp.add(t * k);
            let x1 = xp.add((t + 1) * k);
            let x2 = xp.add((t + 2) * k);
            let x3 = xp.add((t + 3) * k);

            let mut oc = 0usize;
            while oc < m_vec {
                let w0 = wp.add(oc * k);
                let w1 = wp.add((oc + 1) * k);
                let w2 = wp.add((oc + 2) * k);
                let w3 = wp.add((oc + 3) * k);

                let mut c00 = vdupq_n_f32(0.0);
                let mut c01 = vdupq_n_f32(0.0);
                let mut c02 = vdupq_n_f32(0.0);
                let mut c03 = vdupq_n_f32(0.0);
                let mut c10 = vdupq_n_f32(0.0);
                let mut c11 = vdupq_n_f32(0.0);
                let mut c12 = vdupq_n_f32(0.0);
                let mut c13 = vdupq_n_f32(0.0);
                let mut c20 = vdupq_n_f32(0.0);
                let mut c21 = vdupq_n_f32(0.0);
                let mut c22 = vdupq_n_f32(0.0);
                let mut c23 = vdupq_n_f32(0.0);
                let mut c30 = vdupq_n_f32(0.0);
                let mut c31 = vdupq_n_f32(0.0);
                let mut c32 = vdupq_n_f32(0.0);
                let mut c33 = vdupq_n_f32(0.0);

                let mut i = 0usize;
                while i < k_vec {
                    let x0a = vld1q_f32(x0.add(i));
                    let x0b = vld1q_f32(x0.add(i + 4));
                    let x1a = vld1q_f32(x1.add(i));
                    let x1b = vld1q_f32(x1.add(i + 4));
                    let x2a = vld1q_f32(x2.add(i));
                    let x2b = vld1q_f32(x2.add(i + 4));
                    let x3a = vld1q_f32(x3.add(i));
                    let x3b = vld1q_f32(x3.add(i + 4));
                    macro_rules! wrow {
                        ($wptr:expr, $a:ident, $b:ident, $c:ident, $d:ident) => {{
                            let wa: float32x4_t;
                            let wb: float32x4_t;
                            asm!(
                                "ldr {q0:q}, [{p}]",
                                "fcvtl2 {w1:v}.4s, {q0:v}.8h",
                                "fcvtl  {w0:v}.4s, {q0:v}.4h",
                                p = in(reg) $wptr.add(i),
                                q0 = lateout(vreg) _,
                                w0 = lateout(vreg) wa,
                                w1 = lateout(vreg) wb,
                                options(nostack, readonly, preserves_flags),
                            );
                            $a = vfmaq_f32($a, x0a, wa);
                            $a = vfmaq_f32($a, x0b, wb);
                            $b = vfmaq_f32($b, x1a, wa);
                            $b = vfmaq_f32($b, x1b, wb);
                            $c = vfmaq_f32($c, x2a, wa);
                            $c = vfmaq_f32($c, x2b, wb);
                            $d = vfmaq_f32($d, x3a, wa);
                            $d = vfmaq_f32($d, x3b, wb);
                        }};
                    }
                    wrow!(w0, c00, c10, c20, c30);
                    wrow!(w1, c01, c11, c21, c31);
                    wrow!(w2, c02, c12, c22, c32);
                    wrow!(w3, c03, c13, c23, c33);
                    i += 8;
                }

                let bv = vld1q_f32(bp.add(oc));
                macro_rules! reduce4 {
                    ($r:expr, $a:expr, $b:expr, $c:expr, $d:expr) => {{
                        let ab = vpaddq_f32($a, $b);
                        let cd = vpaddq_f32($c, $d);
                        let sum = vaddq_f32(vpaddq_f32(ab, cd), bv);
                        vst1q_f32(op.add($r * m + oc), sum);
                    }};
                }
                reduce4!(t, c00, c01, c02, c03);
                reduce4!(t + 1, c10, c11, c12, c13);
                reduce4!(t + 2, c20, c21, c22, c23);
                reduce4!(t + 3, c30, c31, c32, c33);

                if k_vec < k {
                    for c_lane in 0..4 {
                        let wr = wp.add((oc + c_lane) * k);
                        let mut d0 = 0.0f32;
                        let mut d1 = 0.0f32;
                        let mut d2 = 0.0f32;
                        let mut d3 = 0.0f32;
                        for j in k_vec..k {
                            let wi = crate::f16::f16_to_f32(*wr.add(j));
                            d0 += *x0.add(j) * wi;
                            d1 += *x1.add(j) * wi;
                            d2 += *x2.add(j) * wi;
                            d3 += *x3.add(j) * wi;
                        }
                        *op.add(t * m + oc + c_lane) += d0;
                        *op.add((t + 1) * m + oc + c_lane) += d1;
                        *op.add((t + 2) * m + oc + c_lane) += d2;
                        *op.add((t + 3) * m + oc + c_lane) += d3;
                    }
                }
                oc += 4;
            }

            // Output-channel tail (0..3 channels) across 4 frames.
            while oc < m {
                let wr = wp.add(oc * k);
                let mut s0 = vdupq_n_f32(0.0);
                let mut s1 = vdupq_n_f32(0.0);
                let mut s2 = vdupq_n_f32(0.0);
                let mut s3 = vdupq_n_f32(0.0);
                let mut i = 0usize;
                while i < k_vec {
                    let wa: float32x4_t;
                    let wb: float32x4_t;
                    asm!(
                        "ldr {q0:q}, [{p}]",
                        "fcvtl2 {w1:v}.4s, {q0:v}.8h",
                        "fcvtl  {w0:v}.4s, {q0:v}.4h",
                        p = in(reg) wr.add(i),
                        q0 = lateout(vreg) _,
                        w0 = lateout(vreg) wa,
                        w1 = lateout(vreg) wb,
                        options(nostack, readonly, preserves_flags),
                    );
                    s0 = vfmaq_f32(s0, vld1q_f32(x0.add(i)), wa);
                    s0 = vfmaq_f32(s0, vld1q_f32(x0.add(i + 4)), wb);
                    s1 = vfmaq_f32(s1, vld1q_f32(x1.add(i)), wa);
                    s1 = vfmaq_f32(s1, vld1q_f32(x1.add(i + 4)), wb);
                    s2 = vfmaq_f32(s2, vld1q_f32(x2.add(i)), wa);
                    s2 = vfmaq_f32(s2, vld1q_f32(x2.add(i + 4)), wb);
                    s3 = vfmaq_f32(s3, vld1q_f32(x3.add(i)), wa);
                    s3 = vfmaq_f32(s3, vld1q_f32(x3.add(i + 4)), wb);
                    i += 8;
                }
                let bias = *bp.add(oc);
                let mut r0 = bias + vaddvq_f32(s0);
                let mut r1 = bias + vaddvq_f32(s1);
                let mut r2 = bias + vaddvq_f32(s2);
                let mut r3 = bias + vaddvq_f32(s3);
                for j in k_vec..k {
                    let wi = crate::f16::f16_to_f32(*wr.add(j));
                    r0 += *x0.add(j) * wi;
                    r1 += *x1.add(j) * wi;
                    r2 += *x2.add(j) * wi;
                    r3 += *x3.add(j) * wi;
                }
                *op.add(t * m + oc) = r0;
                *op.add((t + 1) * m + oc) = r1;
                *op.add((t + 2) * m + oc) = r2;
                *op.add((t + 3) * m + oc) = r3;
                oc += 1;
            }
            t += 4;
        }

        // Frame tail (0..3 frames).
        while t < t_frames {
            let x0 = xp.add(t * k);
            let o_row = op.add(t * m);
            let mut oc = 0usize;
            while oc < m_vec {
                let w0 = wp.add(oc * k);
                let w1 = wp.add((oc + 1) * k);
                let w2 = wp.add((oc + 2) * k);
                let w3 = wp.add((oc + 3) * k);
                let mut c0 = vdupq_n_f32(0.0);
                let mut c1 = vdupq_n_f32(0.0);
                let mut c2 = vdupq_n_f32(0.0);
                let mut c3 = vdupq_n_f32(0.0);
                let mut i = 0usize;
                while i < k_vec {
                    let x0a = vld1q_f32(x0.add(i));
                    let x0b = vld1q_f32(x0.add(i + 4));
                    macro_rules! wrow1 {
                        ($wptr:expr, $acc:ident) => {{
                            let wa: float32x4_t;
                            let wb: float32x4_t;
                            asm!(
                                "ldr {q0:q}, [{p}]",
                                "fcvtl2 {w1:v}.4s, {q0:v}.8h",
                                "fcvtl  {w0:v}.4s, {q0:v}.4h",
                                p = in(reg) $wptr.add(i),
                                q0 = lateout(vreg) _,
                                w0 = lateout(vreg) wa,
                                w1 = lateout(vreg) wb,
                                options(nostack, readonly, preserves_flags),
                            );
                            $acc = vfmaq_f32($acc, x0a, wa);
                            $acc = vfmaq_f32($acc, x0b, wb);
                        }};
                    }
                    wrow1!(w0, c0);
                    wrow1!(w1, c1);
                    wrow1!(w2, c2);
                    wrow1!(w3, c3);
                    i += 8;
                }
                let ab = vpaddq_f32(c0, c1);
                let cd = vpaddq_f32(c2, c3);
                let sum = vaddq_f32(vpaddq_f32(ab, cd), vld1q_f32(bp.add(oc)));
                vst1q_f32(o_row.add(oc), sum);
                if k_vec < k {
                    for c_lane in 0..4 {
                        let wr = wp.add((oc + c_lane) * k);
                        let mut tail = 0.0f32;
                        for j in k_vec..k {
                            tail += *x0.add(j) * crate::f16::f16_to_f32(*wr.add(j));
                        }
                        *o_row.add(oc + c_lane) += tail;
                    }
                }
                oc += 4;
            }
            while oc < m {
                let wr = wp.add(oc * k);
                let mut acc = vdupq_n_f32(0.0);
                let mut i = 0usize;
                while i < k_vec {
                    let wa: float32x4_t;
                    let wb: float32x4_t;
                    asm!(
                        "ldr {q0:q}, [{p}]",
                        "fcvtl2 {w1:v}.4s, {q0:v}.8h",
                        "fcvtl  {w0:v}.4s, {q0:v}.4h",
                        p = in(reg) wr.add(i),
                        q0 = lateout(vreg) _,
                        w0 = lateout(vreg) wa,
                        w1 = lateout(vreg) wb,
                        options(nostack, readonly, preserves_flags),
                    );
                    acc = vfmaq_f32(acc, vld1q_f32(x0.add(i)), wa);
                    acc = vfmaq_f32(acc, vld1q_f32(x0.add(i + 4)), wb);
                    i += 8;
                }
                let mut s = *bp.add(oc) + vaddvq_f32(acc);
                for j in k_vec..k {
                    s += *x0.add(j) * crate::f16::f16_to_f32(*wr.add(j));
                }
                *o_row.add(oc) = s;
                oc += 1;
            }
            t += 1;
        }
    }
}

/// Frame-major FP32 linear projection `x [T, K] @ w^T [K, M] + b [M] -> out [T, M]`.
///
/// Packs each 8-channel weight strip on the fly into an L1-resident `[K, 8]` buffer and runs
/// the `8x8`/`4x8`/`1x8` outer-product NEON micro-kernel (zero `vpaddq_f32`), parallelizing
/// across up to 4 threads via `std::thread::scope` when `t_frames * k * m >= 524_288`.
/// Callers invoking the same weights repeatedly should prefer [`pack_weight_oc8_f32`] +
/// [`linear_frame_major_packed_f32`] to skip even the L1 strip pack.
pub fn linear_frame_major_f32(
    w: &[f32],
    b: &[f32],
    x: &[f32],
    t_frames: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
) {
    validate_linear_dims(w.len(), b.len(), x.len(), out.len(), t_frames, k, m);
    if t_frames == 0 || m == 0 {
        return;
    }
    if k == 0 {
        for t in 0..t_frames {
            out[t * m..(t + 1) * m].copy_from_slice(b);
        }
        return;
    }

    let n_strips = m.div_ceil(8);
    let n_threads = linear_thread_count(t_frames, k, m);
    let strip_len = k.checked_mul(8).expect("linear strip size overflow");

    if n_threads <= 1 {
        thread_local! {
            static STRIP_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        STRIP_SCRATCH.with(|cell| {
            let mut buf = cell.borrow_mut();
            if buf.len() < strip_len {
                buf.resize(strip_len, 0.0);
            }
            let strip_buf = &mut buf[..strip_len];
            // SAFETY: `validate_linear_dims` validated all bounds; `out` is disjoint from inputs;
            // single-threaded execution owns all columns `0..m`.
            unsafe {
                execute_unpacked_strips_range(
                    w,
                    b,
                    x,
                    t_frames,
                    k,
                    m,
                    0,
                    n_strips,
                    strip_buf,
                    out.as_mut_ptr(),
                );
            }
        });
        return;
    }

    if n_strips >= n_threads * 4 {
        let n_blocks = n_strips.div_ceil(4);
        let out_ptr = SendMutF32Ptr(out.as_mut_ptr());
        std::thread::scope(|scope| {
            for tid in 1..n_threads {
                let s_start = ((tid * n_blocks) / n_threads) * 4;
                let s_end = ((((tid + 1) * n_blocks) / n_threads) * 4).min(n_strips);
                if s_start < s_end {
                    scope.spawn(move || {
                        let ptr = out_ptr;
                        let mut strip_buf = vec![0.0f32; strip_len];
                        // SAFETY: Each thread `tid` writes strictly disjoint columns
                        // `[s_start*8..min(s_end*8, m))` of `out [t_frames, m]`.
                        unsafe {
                            execute_unpacked_strips_range(
                                w, b, x, t_frames, k, m, s_start, s_end, &mut strip_buf, ptr.0,
                            );
                        }
                    });
                }
            }
            let s0_end = ((n_blocks / n_threads) * 4).min(n_strips);
            if s0_end > 0 {
                let mut strip_buf = vec![0.0f32; strip_len];
                // SAFETY: Calling thread owns `[0..s0_end)`, disjoint from spawned threads.
                unsafe {
                    execute_unpacked_strips_range(
                        w, b, x, t_frames, k, m, 0, s0_end, &mut strip_buf, out_ptr.0,
                    );
                }
            }
        });
        return;
    }

    // Narrow-M / tall-T fallback: pack once and split safely across row chunks.
    let w_packed = pack_weight_oc8_f32(w, m, k);
    linear_frame_major_packed_f32(&w_packed, b, x, t_frames, k, m, out);
}

/// Frame-major row-major FP16-weight linear projection `x [T, K] @ w_f16^T [K, M] + b [M] -> out [T, M]`.
/// Dispatches to AArch64 hardware `fcvtl`/`fcvtl2` NEON 4x4 GEMM when `FEAT_FP16` is present,
/// falling back to the portable 256 KiB LUT scalar kernel otherwise.
#[inline]
pub fn linear_frame_major_f16(
    w_f16: &[u16],
    b: &[f32],
    x: &[f32],
    t_frames: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
) {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if std::arch::is_aarch64_feature_detected!("fp16") {
        // SAFETY: Runtime feature check confirmed `FEAT_FP16` on little-endian `aarch64`;
        // `linear_neon_f16_rowmajor_4x4` validates all slice lengths before pointer use.
        unsafe {
            linear_neon_f16_rowmajor_4x4(w_f16, b, x, t_frames, k, m, out);
        }
        return;
    }
    linear_scalar_4frame_f16(w_f16, b, x, t_frames, k, m, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f16::{f16_to_f32, f32_to_f16};

    #[test]
    fn test_linear_neon_vs_scalar_f32_and_f16_odd_and_even_shapes() {
        let mut rng = Rng::new(2026);
        let shapes = [
            (0usize, 8usize, 8usize),
            (1, 1, 1),
            (1, 13, 7),
            (2, 17, 11),
            (3, 9, 5),
            (4, 4, 4),
            (5, 139, 16), // odd K matching FLOW2 cond_in_dim
            (7, 259, 3),  // odd K, odd M, odd T matching FLOW2 pros_head/base_mel
            (8, 32, 24),
            (11, 23, 19),
            (16, 64, 48),
            (17, 0, 5),
        ];

        for (t, k, m) in shapes {
            let w_f16: Vec<u16> = (0..m * k).map(|_| f32_to_f16(rng.randn() * 0.1)).collect();
            let w_f32: Vec<f32> = w_f16.iter().map(|&h| f16_to_f32(h)).collect();
            let b: Vec<f32> = (0..m).map(|_| rng.randn() * 0.05).collect();
            let x: Vec<f32> = (0..t * k).map(|_| rng.randn() * 0.5).collect();

            let mut ref_f32 = vec![0.0f32; t * m];
            let mut got_f32 = vec![0.0f32; t * m];
            let mut ref_f16 = vec![0.0f32; t * m];
            let mut got_f16 = vec![0.0f32; t * m];

            linear_scalar_4frame_f32(&w_f32, &b, &x, t, k, m, &mut ref_f32);
            linear_frame_major_f32(&w_f32, &b, &x, t, k, m, &mut got_f32);
            linear_scalar_4frame_f16(&w_f16, &b, &x, t, k, m, &mut ref_f16);
            linear_frame_major_f16(&w_f16, &b, &x, t, k, m, &mut got_f16);

            let max_err_f32 = ref_f32
                .iter()
                .zip(got_f32.iter())
                .map(|(a, c)| (a - c).abs())
                .fold(0.0f32, f32::max);
            let max_err_f16 = ref_f16
                .iter()
                .zip(got_f16.iter())
                .map(|(a, c)| (a - c).abs())
                .fold(0.0f32, f32::max);
            let max_err_cross = got_f32
                .iter()
                .zip(got_f16.iter())
                .map(|(a, c)| (a - c).abs())
                .fold(0.0f32, f32::max);

            assert!(
                max_err_f32 < 1e-5,
                "f32 linear mismatch for ({}, {}, {}): max_err={}",
                t,
                k,
                m,
                max_err_f32
            );
            assert!(
                max_err_f16 < 1e-5,
                "f16 linear mismatch for ({}, {}, {}): max_err={}",
                t,
                k,
                m,
                max_err_f16
            );
            assert!(
                max_err_cross < 1e-5,
                "f32 vs f16 linear mismatch for ({}, {}, {}): max_err={}",
                t,
                k,
                m,
                max_err_cross
            );
        }
    }

    #[test]
    fn test_linear_packed_oc8_single_and_multithreaded_vs_scalar() {
        let mut rng = Rng::new(7777);
        // Mix of single-threaded (< 524_288 MACs) odd/even shapes and multi-threaded
        // (>= 524_288 MACs) Vocos/Flow2 shapes including odd tails and narrow-M tall-T.
        let shapes = [
            (0usize, 8usize, 8usize),
            (1, 1, 1),
            (1, 13, 9),
            (3, 17, 15),
            (4, 9, 8),
            (5, 23, 19),
            (7, 31, 13),
            (8, 32, 24),
            (9, 13, 7),
            (15, 19, 17),
            (17, 0, 11),
            // Multi-threaded via OC8 strip partitioning (>= 524_288 MACs):
            (64, 128, 128),  // 1_048_576 MACs, even
            (69, 131, 133),  // 1_202_187 MACs, all odd (tests 8x8 + 4x8 + 1x8 + rem_k + rem_m)
            (170, 384, 256), // 16.7M MACs (Vocos-like even)
            (85, 387, 389),  // 12.8M MACs (Vocos-like odd)
            // Multi-threaded via narrow-M / tall-T row-chunk partitioning:
            (512, 128, 13),  // 851_968 MACs, n_strips=2 < n_threads*4
        ];

        for (t, k, m) in shapes {
            let w: Vec<f32> = (0..m * k).map(|_| rng.randn() * 0.08).collect();
            let b: Vec<f32> = (0..m).map(|_| rng.randn() * 0.04).collect();
            let x: Vec<f32> = (0..t * k).map(|_| rng.randn() * 0.4).collect();

            let mut ref_out = vec![0.0f32; t * m];
            let mut packed_out = vec![0.0f32; t * m];
            let mut unpacked_out = vec![0.0f32; t * m];

            linear_scalar_4frame_f32(&w, &b, &x, t, k, m, &mut ref_out);
            let w_packed = pack_weight_oc8_f32(&w, m, k);
            gemm_nt_packed_f32(&w_packed, &b, &x, t, k, m, &mut packed_out);
            linear_frame_major_f32(&w, &b, &x, t, k, m, &mut unpacked_out);

            let err_packed = ref_out
                .iter()
                .zip(packed_out.iter())
                .map(|(a, c)| (a - c).abs())
                .fold(0.0f32, f32::max);
            let err_unpacked = ref_out
                .iter()
                .zip(unpacked_out.iter())
                .map(|(a, c)| (a - c).abs())
                .fold(0.0f32, f32::max);
            let err_bit = packed_out
                .iter()
                .zip(unpacked_out.iter())
                .map(|(a, c)| (a - c).abs())
                .fold(0.0f32, f32::max);

            assert!(
                err_packed < 1e-4,
                "packed OC8 GEMM mismatch for ({t}, {k}, {m}): max_err={err_packed}"
            );
            assert!(
                err_unpacked < 1e-4,
                "unpacked OC8 GEMM mismatch for ({t}, {k}, {m}): max_err={err_unpacked}"
            );
            assert!(
                err_bit == 0.0,
                "packed vs unpacked OC8 GEMM diverged for ({t}, {k}, {m}): max_err={err_bit}"
            );
        }
    }
}
