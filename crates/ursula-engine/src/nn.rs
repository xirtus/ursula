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
