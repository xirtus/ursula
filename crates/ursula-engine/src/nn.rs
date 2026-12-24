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

/// AArch64 NEON 4x4 tiled FP32 GEMM (`4` frames x `4` output channels per micro-kernel)
/// with exact tail handling for arbitrary odd `t_frames`, `k`, and `m`.
#[cfg(target_arch = "aarch64")]
fn linear_neon_4x4_f32(
    w: &[f32],
    b: &[f32],
    x: &[f32],
    t_frames: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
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

    let k_vec = k & !3;
    let m_vec = m & !3;
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let op = out.as_mut_ptr();
    let bp = b.as_ptr();

    // SAFETY: `validate_linear_dims` checked exact overflow-free lengths:
    // `w.len() == m*k`, `b.len() == m`, `x.len() == t_frames*k`, `out.len() == t_frames*m`.
    // Borrow rules guarantee `out` does not alias `w`, `b`, or `x`.
    // Target is `aarch64`, where AdvSIMD/NEON is mandatory, and `vld1q_f32`/`vst1q_f32`
    // only require `f32` (4-byte) alignment. Every loop index is guarded strictly below
    // `t_frames`, `m_vec <= m`, and `k_vec <= k`.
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
                    let xv0 = vld1q_f32(x0.add(i));
                    let xv1 = vld1q_f32(x1.add(i));
                    let xv2 = vld1q_f32(x2.add(i));
                    let xv3 = vld1q_f32(x3.add(i));

                    let wv0 = vld1q_f32(w0.add(i));
                    c00 = vfmaq_f32(c00, xv0, wv0);
                    c10 = vfmaq_f32(c10, xv1, wv0);
                    c20 = vfmaq_f32(c20, xv2, wv0);
                    c30 = vfmaq_f32(c30, xv3, wv0);

                    let wv1 = vld1q_f32(w1.add(i));
                    c01 = vfmaq_f32(c01, xv0, wv1);
                    c11 = vfmaq_f32(c11, xv1, wv1);
                    c21 = vfmaq_f32(c21, xv2, wv1);
                    c31 = vfmaq_f32(c31, xv3, wv1);

                    let wv2 = vld1q_f32(w2.add(i));
                    c02 = vfmaq_f32(c02, xv0, wv2);
                    c12 = vfmaq_f32(c12, xv1, wv2);
                    c22 = vfmaq_f32(c22, xv2, wv2);
                    c32 = vfmaq_f32(c32, xv3, wv2);

                    let wv3 = vld1q_f32(w3.add(i));
                    c03 = vfmaq_f32(c03, xv0, wv3);
                    c13 = vfmaq_f32(c13, xv1, wv3);
                    c23 = vfmaq_f32(c23, xv2, wv3);
                    c33 = vfmaq_f32(c33, xv3, wv3);
                    i += 4;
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
                            let wi = *wr.add(j);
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

            // Output-channel tail (0..3 remaining channels) across 4 frames.
            while oc < m {
                let wr = wp.add(oc * k);
                let mut s0 = vdupq_n_f32(0.0);
                let mut s1 = vdupq_n_f32(0.0);
                let mut s2 = vdupq_n_f32(0.0);
                let mut s3 = vdupq_n_f32(0.0);
                let mut i = 0usize;
                while i < k_vec {
                    let wv = vld1q_f32(wr.add(i));
                    s0 = vfmaq_f32(s0, vld1q_f32(x0.add(i)), wv);
                    s1 = vfmaq_f32(s1, vld1q_f32(x1.add(i)), wv);
                    s2 = vfmaq_f32(s2, vld1q_f32(x2.add(i)), wv);
                    s3 = vfmaq_f32(s3, vld1q_f32(x3.add(i)), wv);
                    i += 4;
                }
                let bias = *bp.add(oc);
                let mut r0 = bias + vaddvq_f32(s0);
                let mut r1 = bias + vaddvq_f32(s1);
                let mut r2 = bias + vaddvq_f32(s2);
                let mut r3 = bias + vaddvq_f32(s3);
                for j in k_vec..k {
                    let wi = *wr.add(j);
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

        // Frame tail (0..3 remaining frames) with 1x4 NEON micro-kernel.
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
                    let xv = vld1q_f32(x0.add(i));
                    c0 = vfmaq_f32(c0, xv, vld1q_f32(w0.add(i)));
                    c1 = vfmaq_f32(c1, xv, vld1q_f32(w1.add(i)));
                    c2 = vfmaq_f32(c2, xv, vld1q_f32(w2.add(i)));
                    c3 = vfmaq_f32(c3, xv, vld1q_f32(w3.add(i)));
                    i += 4;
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
                            tail += *x0.add(j) * *wr.add(j);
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
                    acc = vfmaq_f32(acc, vld1q_f32(x0.add(i)), vld1q_f32(wr.add(i)));
                    i += 4;
                }
                let mut s = *bp.add(oc) + vaddvq_f32(acc);
                for j in k_vec..k {
                    s += *x0.add(j) * *wr.add(j);
                }
                *o_row.add(oc) = s;
                oc += 1;
            }
            t += 1;
        }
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
/// Dispatches to AArch64 NEON 4x4 tiled GEMM on `aarch64` and portable scalar elsewhere.
#[inline]
pub fn linear_frame_major_f32(
    w: &[f32],
    b: &[f32],
    x: &[f32],
    t_frames: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    {
        linear_neon_4x4_f32(w, b, x, t_frames, k, m, out);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        linear_scalar_4frame_f32(w, b, x, t_frames, k, m, out);
    }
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
}
