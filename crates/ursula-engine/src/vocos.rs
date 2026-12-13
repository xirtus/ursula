//! `VOXVOC01` 48 kHz Harmonic-Plus-Noise `Vocos` Neural Vocoder Runtime.
//!
//! Pure-Rust zero-dependency implementation matching `train_vocos_48k.py` byte-for-byte:
//! - Exact 64-byte little-endian header `<8s14I`:
//!   `magic = b"VOXVOC01"`,
//!   `[n_mels=80, dim=384, hidden_dim=1152, n_blocks=10, dw_kernel=7, embed_kernel=7,
//!     n_fft=1024, hop_length=240, sample_rate=48000, n_harmonics=16, in_channels=82,
//!     head_out_dim=2052, flags=0, reserved=0]`.
//! - Exact sequential weights (`f16` weights decoded to `f32`, `f32` biases/LN/gamma/stats):
//!   1. `mel_mean [n_mels]` (f32), `mel_std [n_mels]` (f32)
//!   2. `embed_conv`: `Conv1d(in_channels -> dim, k=embed_kernel, pad=embed_kernel/2)`
//!   3. `embed_norm`: `LayerNorm(dim, eps=1e-6)`
//!   4. For `b in 0..n_blocks`:
//!      - `dwconv`: depthwise `Conv1d(dim -> dim, k=dw_kernel, pad=dw_kernel/2, groups=dim)`
//!      - `norm`: `LayerNorm(dim, eps=1e-6)`
//!      - `pwconv1`: `Linear(dim -> hidden_dim)`
//!      - `pwconv2`: `Linear(hidden_dim -> dim)`
//!      - `gamma`: `[dim]` (f32)
//!   5. `final_norm`: `LayerNorm(dim, eps=1e-6)`
//!   6. `head`: `Linear(dim -> head_out_dim)` where `head_out_dim = 4 * (n_fft / 2 + 1)`.

use std::fs;
use std::path::Path;

use crate::f16::{read_f16_vec, read_f32_vec, read_u32, write_f16_slice, write_f32_slice};
use crate::nn::{Conv1d, LayerNorm, Rng};

pub const VOXVOC01_MAGIC: &[u8; 8] = b"VOXVOC01";
pub const VOXVOC01_HEADER_BYTES: usize = 64;
pub const VOCOS_LN_EPS: f32 = 1e-6;

/// Exact 64-byte `VOXVOC01` header (`<8s14I`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoxVocosHeader {
    pub n_mels: usize,
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_blocks: usize,
    pub dw_kernel: usize,
    pub embed_kernel: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub sample_rate: usize,
    pub n_harmonics: usize,
    pub in_channels: usize,
    pub head_out_dim: usize,
    pub flags: u32,
    pub reserved: u32,
}

impl Default for VoxVocosHeader {
    fn default() -> Self {
        Self {
            n_mels: 80,
            dim: 384,
            hidden_dim: 1152,
            n_blocks: 10,
            dw_kernel: 7,
            embed_kernel: 7,
            n_fft: 1024,
            hop_length: 240,
            sample_rate: 48_000,
            n_harmonics: 16,
            in_channels: 82,
            head_out_dim: 2052,
            flags: 0,
            reserved: 0,
        }
    }
}

impl VoxVocosHeader {
    #[inline]
    pub fn n_bins(&self) -> usize {
        self.n_fft / 2 + 1
    }

    #[inline]
    pub fn stft_pad(&self) -> usize {
        (self.n_fft - self.hop_length) / 2
    }
}

// ============================================================================
// Pure-Rust Radix-2 Cooley-Tukey Complex FFT / IFFT / RFFT / IRFFT & STFT/iSTFT
// ============================================================================

/// Precomputed bit-reversal indices and stage twiddle tables for power-of-2 radix-2 FFT.
#[derive(Clone, Debug)]
struct FftPlan {
    n: usize,
    bit_rev: Vec<usize>,
    /// Stage twiddles for forward FFT (`exp(-i * 2*pi*k / len)`), concatenated across
    /// stages `half = 1, 2, 4, ..., n/2` (total length `n - 1`).
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
}

impl FftPlan {
    fn new(n: usize) -> Self {
        assert!(n >= 2 && n.is_power_of_two(), "FFT size must be a power of 2 >= 2, got {}", n);
        let mut bit_rev = vec![0usize; n];
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            bit_rev[i] = j;
        }

        let mut tw_re = Vec::with_capacity(n - 1);
        let mut tw_im = Vec::with_capacity(n - 1);
        let mut half = 1usize;
        while half < n {
            let len = half << 1;
            let step = -std::f64::consts::TAU / (len as f64);
            for k in 0..half {
                let ang = step * (k as f64);
                tw_re.push(ang.cos() as f32);
                tw_im.push(ang.sin() as f32);
            }
            half = len;
        }

        Self {
            n,
            bit_rev,
            tw_re,
            tw_im,
        }
    }

    fn execute_inplace(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        let n = self.n;
        debug_assert_eq!(re.len(), n);
        debug_assert_eq!(im.len(), n);

        for i in 0..n {
            let j = self.bit_rev[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        let im_sign = if inverse { -1.0f32 } else { 1.0f32 };
        let mut tw_off = 0usize;
        let mut half = 1usize;
        while half < n {
            let len = half << 1;
            let tw_r = &self.tw_re[tw_off..tw_off + half];
            let tw_i = &self.tw_im[tw_off..tw_off + half];

            let mut start = 0usize;
            while start < n {
                for k in 0..half {
                    let wr = tw_r[k];
                    let wi = tw_i[k] * im_sign;
                    let idx0 = start + k;
                    let idx1 = idx0 + half;
                    let tr = wr * re[idx1] - wi * im[idx1];
                    let ti = wr * im[idx1] + wi * re[idx1];
                    let ur = re[idx0];
                    let ui = im[idx0];
                    re[idx0] = ur + tr;
                    im[idx0] = ui + ti;
                    re[idx1] = ur - tr;
                    im[idx1] = ui - ti;
                }
                start += len;
            }

            tw_off += half;
            half = len;
        }

        if inverse {
            let inv_n = 1.0f32 / (n as f32);
            for i in 0..n {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }

    fn rfft_into(&self, real: &[f32], buf_re: &mut [f32], buf_im: &mut [f32], out_re: &mut [f32], out_im: &mut [f32]) {
        let n = self.n;
        let n_bins = n / 2 + 1;
        buf_re.copy_from_slice(real);
        buf_im.fill(0.0);
        self.execute_inplace(buf_re, buf_im, false);
        out_re.copy_from_slice(&buf_re[..n_bins]);
        out_im.copy_from_slice(&buf_im[..n_bins]);
    }

    fn irfft_into(&self, spec_re: &[f32], spec_im: &[f32], buf_re: &mut [f32], buf_im: &mut [f32]) {
        let n = self.n;
        let half = n / 2;
        buf_re[0] = spec_re[0];
        buf_im[0] = 0.0;
        buf_re[half] = spec_re[half];
        buf_im[half] = 0.0;
        for k in 1..half {
            let r = spec_re[k];
            let im = spec_im[k];
            buf_re[k] = r;
            buf_im[k] = im;
            buf_re[n - k] = r;
            buf_im[n - k] = -im;
        }
        self.execute_inplace(buf_re, buf_im, true);
    }
}

/// Iterative in-place Radix-2 Cooley-Tukey complex FFT / IFFT (`n` must be a power of 2).
/// Divides by `n` when `inverse == true`.
pub fn fft_inplace(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    assert_eq!(n, im.len(), "fft_inplace: re and im lengths must match");
    assert!(n.is_power_of_two(), "fft_inplace: length {} must be a power of 2", n);
    if n <= 1 {
        return;
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let sign = if inverse { 1.0f64 } else { -1.0f64 };
    let mut half = 1usize;
    while half < n {
        let len = half << 1;
        let step = sign * std::f64::consts::TAU / (len as f64);
        let mut tw_re = Vec::with_capacity(half);
        let mut tw_im = Vec::with_capacity(half);
        for k in 0..half {
            let ang = step * (k as f64);
            tw_re.push(ang.cos() as f32);
            tw_im.push(ang.sin() as f32);
        }

        let mut start = 0usize;
        while start < n {
            for k in 0..half {
                let wr = tw_re[k];
                let wi = tw_im[k];
                let idx0 = start + k;
                let idx1 = idx0 + half;
                let tr = wr * re[idx1] - wi * im[idx1];
                let ti = wr * im[idx1] + wi * re[idx1];
                let ur = re[idx0];
                let ui = im[idx0];
                re[idx0] = ur + tr;
                im[idx0] = ui + ti;
                re[idx1] = ur - tr;
                im[idx1] = ui - ti;
            }
            start += len;
        }

        half = len;
    }

    if inverse {
        let inv_n = 1.0f32 / (n as f32);
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

/// Real-to-complex FFT returning `(re, im)` of length `real.len() / 2 + 1`.
pub fn rfft(real: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let n = real.len();
    assert!(n >= 2 && n.is_power_of_two(), "rfft length {} must be power of 2 >= 2", n);
    let mut re = real.to_vec();
    let mut im = vec![0.0f32; n];
    fft_inplace(&mut re, &mut im, false);
    let n_bins = n / 2 + 1;
    re.truncate(n_bins);
    im.truncate(n_bins);
    (re, im)
}

/// Complex-to-real inverse FFT taking `n_fft / 2 + 1` bins and returning `n_fft` real samples.
/// Enforces conjugate symmetry `X[N - k] = conj(X[k])` for `k = 1..N/2` and zeroes imaginary
/// parts at DC (`k = 0`) and Nyquist (`k = N / 2`).
pub fn irfft(re: &[f32], im: &[f32], n_fft: usize) -> Vec<f32> {
    assert!(n_fft >= 2 && n_fft.is_power_of_two(), "irfft n_fft {} must be power of 2 >= 2", n_fft);
    let n_bins = n_fft / 2 + 1;
    assert_eq!(re.len(), n_bins, "irfft re length {} != {}", re.len(), n_bins);
    assert_eq!(im.len(), n_bins, "irfft im length {} != {}", im.len(), n_bins);

    let mut full_re = vec![0.0f32; n_fft];
    let mut full_im = vec![0.0f32; n_fft];
    let half = n_fft / 2;

    full_re[0] = re[0];
    full_im[0] = 0.0;
    full_re[half] = re[half];
    full_im[half] = 0.0;
    for k in 1..half {
        full_re[k] = re[k];
        full_im[k] = im[k];
        full_re[n_fft - k] = re[k];
        full_im[n_fft - k] = -im[k];
    }

    fft_inplace(&mut full_re, &mut full_im, true);
    full_re
}

/// Periodic Hann window: `w[k] = 0.5 * (1 - cos(2*pi*k / n_fft))` for `k in 0..n_fft`.
pub fn hann_window_periodic(n_fft: usize) -> Vec<f32> {
    let mut w = Vec::with_capacity(n_fft);
    let inv_n = std::f64::consts::TAU / (n_fft as f64);
    for k in 0..n_fft {
        w.push((0.5 * (1.0 - (inv_n * (k as f64)).cos())) as f32);
    }
    w
}

/// Exact PyTorch `F.pad(..., (pad, pad), mode="reflect")` for 1D waveform `x` of length `L`.
/// Safely handles edge cases `L <= 1` and `L <= pad` by periodic reflection.
pub fn reflect_pad_1d(x: &[f32], pad: usize) -> Vec<f32> {
    let len = x.len();
    let out_len = len + 2 * pad;
    if len == 0 {
        return vec![0.0f32; out_len];
    }
    if len == 1 {
        return vec![x[0]; out_len];
    }

    let mut out = vec![0.0f32; out_len];
    out[pad..pad + len].copy_from_slice(x);

    if pad < len {
        // Exact PyTorch fast path: x_pad[pad - 1 - i] = x[i + 1], x_pad[pad + L + i] = x[L - 2 - i]
        for i in 0..pad {
            out[pad - 1 - i] = x[i + 1];
            out[pad + len + i] = x[len - 2 - i];
        }
    } else {
        let period = (2 * (len - 1)) as isize;
        let reflect = |idx: isize| -> usize {
            let mut m = idx.rem_euclid(period);
            if m >= len as isize {
                m = period - m;
            }
            m as usize
        };
        for i in 0..pad {
            out[pad - 1 - i] = x[reflect(-((i + 1) as isize))];
            out[pad + len + i] = x[reflect((len + i) as isize)];
        }
    }
    out
}

/// Exact STFT with reflect pad `STFT_PAD = (n_fft - hop_length) / 2` and periodic Hann window.
/// Input `x` has length `L = T * hop_length`.
/// Returns `(re, im)` in bin-major `[n_bins, T]` layout where `n_bins = n_fft / 2 + 1`.
pub fn stft_reflect(x: &[f32], n_fft: usize, hop_length: usize) -> (Vec<f32>, Vec<f32>) {
    assert!(n_fft >= 2 && n_fft.is_power_of_two());
    assert!(hop_length > 0 && hop_length <= n_fft);
    assert_eq!((n_fft - hop_length) % 2, 0, "n_fft - hop_length must be even");
    let n_frames = x.len() / hop_length;
    let n_bins = n_fft / 2 + 1;
    if n_frames == 0 {
        return (Vec::new(), Vec::new());
    }

    let pad = (n_fft - hop_length) / 2;
    let x_pad = reflect_pad_1d(x, pad);
    let window = hann_window_periodic(n_fft);
    let plan = FftPlan::new(n_fft);

    let mut out_re = vec![0.0f32; n_bins * n_frames];
    let mut out_im = vec![0.0f32; n_bins * n_frames];
    let mut frame = vec![0.0f32; n_fft];
    let mut buf_re = vec![0.0f32; n_fft];
    let mut buf_im = vec![0.0f32; n_fft];
    let mut spec_re = vec![0.0f32; n_bins];
    let mut spec_im = vec![0.0f32; n_bins];

    for t in 0..n_frames {
        let base = t * hop_length;
        for j in 0..n_fft {
            frame[j] = x_pad[base + j] * window[j];
        }
        plan.rfft_into(&frame, &mut buf_re, &mut buf_im, &mut spec_re, &mut spec_im);
        for k in 0..n_bins {
            out_re[k * n_frames + t] = spec_re[k];
            out_im[k * n_frames + t] = spec_im[k];
        }
    }

    (out_re, out_im)
}

/// Exact iSTFT overlap-add matching `stft_reflect` (`pad = (n_fft - hop_length) / 2`).
/// Takes bin-major `(re, im)` of shape `[n_bins, n_frames]` and returns waveform of length
/// `n_frames * hop_length` (unclamped, for exact STFT -> iSTFT identity verification).
pub fn istft_ola(
    re: &[f32],
    im: &[f32],
    n_fft: usize,
    hop_length: usize,
    n_frames: usize,
) -> Vec<f32> {
    assert!(n_fft >= 2 && n_fft.is_power_of_two());
    assert!(hop_length > 0 && hop_length <= n_fft);
    assert_eq!((n_fft - hop_length) % 2, 0, "n_fft - hop_length must be even");
    let n_bins = n_fft / 2 + 1;
    assert_eq!(re.len(), n_bins * n_frames);
    assert_eq!(im.len(), n_bins * n_frames);
    if n_frames == 0 {
        return Vec::new();
    }

    let n_samples = n_frames * hop_length;
    let pad = (n_fft - hop_length) / 2;
    let pad_len = n_samples + 2 * pad;
    let window = hann_window_periodic(n_fft);
    let plan = FftPlan::new(n_fft);

    let mut wav_pad = vec![0.0f32; pad_len];
    let mut env = vec![0.0f32; pad_len];
    let mut spec_re = vec![0.0f32; n_bins];
    let mut spec_im = vec![0.0f32; n_bins];
    let mut buf_re = vec![0.0f32; n_fft];
    let mut buf_im = vec![0.0f32; n_fft];

    for t in 0..n_frames {
        for k in 0..n_bins {
            spec_re[k] = re[k * n_frames + t];
            spec_im[k] = im[k * n_frames + t];
        }
        plan.irfft_into(&spec_re, &spec_im, &mut buf_re, &mut buf_im);
        let base = t * hop_length;
        for j in 0..n_fft {
            let wj = window[j];
            wav_pad[base + j] += buf_re[j] * wj;
            env[base + j] += wj * wj;
        }
    }

    let mut out = Vec::with_capacity(n_samples);
    for n in 0..n_samples {
        out.push(wav_pad[pad + n] / env[pad + n].max(1e-8));
    }
    out
}

/// Internal frame-major STFT returning unit-phasor `(u_re, u_im)` of shape `[T, n_bins]`:
/// `U = S / (|S| + 1e-6)`.
fn stft_unit_phasor_frame_major(
    x: &[f32],
    n_fft: usize,
    hop_length: usize,
    n_frames: usize,
    window: &[f32],
    plan: &FftPlan,
) -> (Vec<f32>, Vec<f32>) {
    let n_bins = n_fft / 2 + 1;
    let pad = (n_fft - hop_length) / 2;
    let x_pad = reflect_pad_1d(x, pad);

    let mut u_re = vec![0.0f32; n_frames * n_bins];
    let mut u_im = vec![0.0f32; n_frames * n_bins];
    let mut frame = vec![0.0f32; n_fft];
    let mut buf_re = vec![0.0f32; n_fft];
    let mut buf_im = vec![0.0f32; n_fft];
    let mut spec_re = vec![0.0f32; n_bins];
    let mut spec_im = vec![0.0f32; n_bins];

    for t in 0..n_frames {
        let base = t * hop_length;
        for j in 0..n_fft {
            frame[j] = x_pad[base + j] * window[j];
        }
        plan.rfft_into(&frame, &mut buf_re, &mut buf_im, &mut spec_re, &mut spec_im);
        let out_base = t * n_bins;
        for k in 0..n_bins {
            let r = spec_re[k];
            let im = spec_im[k];
            let inv_mag = 1.0f32 / ((r * r + im * im).sqrt() + 1e-6);
            u_re[out_base + k] = r * inv_mag;
            u_im[out_base + k] = im * inv_mag;
        }
    }

    (u_re, u_im)
}

// ============================================================================
// Vocos Neural Primitives (GELU-tanh, DepthwiseConv1d, Linear, ConvNeXtBlock)
// ============================================================================

/// Exact tanh-approximated GELU matching PyTorch `F.gelu(x, approximate="tanh")`.
#[inline]
pub fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.7978845608_f32 * (x + 0.044715 * x * x * x)).tanh())
}

/// Depthwise 1D convolution (`groups = channels`, stride = 1, dilation = 1).
/// Weight layout: `[channels, 1, kernel_size]` = `[channels, kernel_size]` row-major.
#[derive(Clone, Debug)]
pub struct DepthwiseConv1d {
    pub channels: usize,
    pub kernel_size: usize,
    pub padding: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl DepthwiseConv1d {
    pub fn read(
        data: &[u8],
        cursor: &mut usize,
        channels: usize,
        kernel_size: usize,
        padding: usize,
    ) -> Result<Self, String> {
        let weight = read_f16_vec(data, cursor, channels * kernel_size)?;
        let bias = read_f32_vec(data, cursor, channels)?;
        Ok(Self {
            channels,
            kernel_size,
            padding,
            weight,
            bias,
        })
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        write_f16_slice(out, &self.weight);
        write_f32_slice(out, &self.bias);
    }

    /// Forward pass directly on frame-major `[T, C]` tensor, writing into `out [T, C]`.
    pub fn forward_frame_major(&self, input: &[f32], t_frames: usize, out: &mut [f32]) {
        let c = self.channels;
        let k = self.kernel_size;
        let pad = self.padding as isize;
        let t_i = t_frames as isize;
        debug_assert_eq!(input.len(), t_frames * c);
        debug_assert_eq!(out.len(), t_frames * c);

        // Transpose small `[C, K]` kernel into `[K, C]` so inner channel loop is contiguous & NEON-friendly.
        let mut w_kc = vec![0.0f32; k * c];
        for ch in 0..c {
            let w_base = ch * k;
            for ki in 0..k {
                w_kc[ki * c + ch] = self.weight[w_base + ki];
            }
        }

        for t in 0..t_frames {
            let dst = &mut out[t * c..(t + 1) * c];
            dst.copy_from_slice(&self.bias);
            for ki in 0..k {
                let src_t = (t as isize) + (ki as isize) - pad;
                if src_t >= 0 && src_t < t_i {
                    let st = src_t as usize;
                    let src = &input[st * c..(st + 1) * c];
                    let w_row = &w_kc[ki * c..(ki + 1) * c];
                    for ch in 0..c {
                        dst[ch] += src[ch] * w_row[ch];
                    }
                }
            }
        }
    }
}

/// Linear layer matching PyTorch `nn.Linear(in_features, out_features)`.
/// Weight layout: `[out_features, in_features]` row-major.
#[derive(Clone, Debug)]
pub struct Linear {
    pub in_features: usize,
    pub out_features: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Linear {
    pub fn read(
        data: &[u8],
        cursor: &mut usize,
        in_features: usize,
        out_features: usize,
    ) -> Result<Self, String> {
        let weight = read_f16_vec(data, cursor, out_features * in_features)?;
        let bias = read_f32_vec(data, cursor, out_features)?;
        Ok(Self {
            in_features,
            out_features,
            weight,
            bias,
        })
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        write_f16_slice(out, &self.weight);
        write_f32_slice(out, &self.bias);
    }

    /// Forward pass on frame-major `[T, in_features]` -> `[T, out_features]`.
    /// Uses 4-frame tiling so each weight row is reused across 4 contiguous dot products.
    pub fn forward_frame_major(&self, input: &[f32], t_frames: usize, out: &mut [f32]) {
        let k = self.in_features;
        let m = self.out_features;
        debug_assert_eq!(input.len(), t_frames * k);
        debug_assert_eq!(out.len(), t_frames * m);

        let mut t = 0usize;
        while t + 4 <= t_frames {
            let x0 = &input[t * k..(t + 1) * k];
            let x1 = &input[(t + 1) * k..(t + 2) * k];
            let x2 = &input[(t + 2) * k..(t + 3) * k];
            let x3 = &input[(t + 3) * k..(t + 4) * k];
            let o0 = t * m;
            let o1 = (t + 1) * m;
            let o2 = (t + 2) * m;
            let o3 = (t + 3) * m;

            for oc in 0..m {
                let w = &self.weight[oc * k..(oc + 1) * k];
                let b = self.bias[oc];
                let mut s0 = b;
                let mut s1 = b;
                let mut s2 = b;
                let mut s3 = b;
                for i in 0..k {
                    let wi = w[i];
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
            let x0 = &input[t * k..(t + 1) * k];
            let o_row = &mut out[t * m..(t + 1) * m];
            for oc in 0..m {
                let w = &self.weight[oc * k..(oc + 1) * k];
                let mut s = self.bias[oc];
                for i in 0..k {
                    s += x0[i] * w[i];
                }
                o_row[oc] = s;
            }
            t += 1;
        }
    }
}

/// Apply `LayerNorm` in place on frame-major `[T, C]` tensor (contiguous inner loop over `C`).
#[inline]
fn layer_norm_frame_major_inplace(ln: &LayerNorm, buf: &mut [f32], t_frames: usize) {
    let c = ln.channels;
    debug_assert_eq!(buf.len(), t_frames * c);
    let inv_c = 1.0f32 / (c as f32);
    for t in 0..t_frames {
        let row = &mut buf[t * c..(t + 1) * c];
        let mut sum = 0.0f32;
        for &v in row.iter() {
            sum += v;
        }
        let mean = sum * inv_c;
        let mut var_sum = 0.0f32;
        for &v in row.iter() {
            let d = v - mean;
            var_sum += d * d;
        }
        let inv_std = 1.0f32 / (var_sum * inv_c + ln.eps).sqrt();
        for ch in 0..c {
            row[ch] = (row[ch] - mean) * inv_std * ln.weight[ch] + ln.bias[ch];
        }
    }
}

/// ConvNeXt 1D block: `x + gamma * pwconv2(gelu_tanh(pwconv1(norm(dwconv(x)))))`.
#[derive(Clone, Debug)]
pub struct ConvNeXtBlock {
    pub dwconv: DepthwiseConv1d,
    pub norm: LayerNorm,
    pub pwconv1: Linear,
    pub pwconv2: Linear,
    pub gamma: Vec<f32>,
}

impl ConvNeXtBlock {
    pub fn read(
        data: &[u8],
        cursor: &mut usize,
        dim: usize,
        hidden_dim: usize,
        dw_kernel: usize,
    ) -> Result<Self, String> {
        let dwconv = DepthwiseConv1d::read(data, cursor, dim, dw_kernel, dw_kernel / 2)?;
        let norm = LayerNorm::read(data, cursor, dim, VOCOS_LN_EPS)?;
        let pwconv1 = Linear::read(data, cursor, dim, hidden_dim)?;
        let pwconv2 = Linear::read(data, cursor, hidden_dim, dim)?;
        let gamma = read_f32_vec(data, cursor, dim)?;
        Ok(Self {
            dwconv,
            norm,
            pwconv1,
            pwconv2,
            gamma,
        })
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        self.dwconv.write(out);
        self.norm.write(out);
        self.pwconv1.write(out);
        self.pwconv2.write(out);
        write_f32_slice(out, &self.gamma);
    }

    /// Execute one ConvNeXt block in place on frame-major `x [T, dim]`, reusing scratch buffers.
    pub fn forward_frame_major_inplace(
        &self,
        x: &mut [f32],
        t_frames: usize,
        h_buf: &mut [f32],
        mid_buf: &mut [f32],
        out_buf: &mut [f32],
    ) {
        let dim = self.dwconv.channels;
        self.dwconv.forward_frame_major(x, t_frames, h_buf);
        layer_norm_frame_major_inplace(&self.norm, h_buf, t_frames);
        self.pwconv1.forward_frame_major(h_buf, t_frames, mid_buf);
        for v in mid_buf.iter_mut() {
            *v = gelu_tanh(*v);
        }
        self.pwconv2.forward_frame_major(mid_buf, t_frames, out_buf);

        for t in 0..t_frames {
            let base = t * dim;
            let dst = &mut x[base..base + dim];
            let src = &out_buf[base..base + dim];
            for ch in 0..dim {
                dst[ch] += self.gamma[ch] * src[ch];
            }
        }
    }
}

// ============================================================================
// VoxVocosModel (`VOXVOC01`) Loader, Serializer & HNM-iSTFT Vocoder
// ============================================================================

/// Pure-Rust `VOXVOC01` 48 kHz Harmonic-Plus-Noise Vocos vocoder.
#[derive(Clone, Debug)]
pub struct VoxVocosModel {
    pub header: VoxVocosHeader,
    pub mel_mean: Vec<f32>,
    pub mel_std: Vec<f32>,
    pub embed_conv: Conv1d,
    pub embed_norm: LayerNorm,
    pub blocks: Vec<ConvNeXtBlock>,
    pub final_norm: LayerNorm,
    pub head: Linear,
}

impl VoxVocosModel {
    /// Load a `VOXVOC01` binary model from disk.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let data = fs::read(path.as_ref())
            .map_err(|e| format!("failed to read VOXVOC01 file {:?}: {}", path.as_ref(), e))?;
        Self::from_bytes(&data)
    }

    /// Parse a `VOXVOC01` binary buffer in exact sequential order matching `train_vocos_48k.py`.
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < VOXVOC01_HEADER_BYTES {
            return Err(format!(
                "VOXVOC01 buffer too short: {} bytes (need >= {})",
                data.len(),
                VOXVOC01_HEADER_BYTES
            ));
        }
        if &data[0..8] != VOXVOC01_MAGIC {
            return Err(format!(
                "invalid VOXVOC01 magic: {:?} (expected {:?})",
                &data[0..8],
                VOXVOC01_MAGIC
            ));
        }

        let mut cur = 8usize;
        let n_mels = read_u32(data, &mut cur)? as usize;
        let dim = read_u32(data, &mut cur)? as usize;
        let hidden_dim = read_u32(data, &mut cur)? as usize;
        let n_blocks = read_u32(data, &mut cur)? as usize;
        let dw_kernel = read_u32(data, &mut cur)? as usize;
        let embed_kernel = read_u32(data, &mut cur)? as usize;
        let n_fft = read_u32(data, &mut cur)? as usize;
        let hop_length = read_u32(data, &mut cur)? as usize;
        let sample_rate = read_u32(data, &mut cur)? as usize;
        let n_harmonics = read_u32(data, &mut cur)? as usize;
        let in_channels = read_u32(data, &mut cur)? as usize;
        let head_out_dim = read_u32(data, &mut cur)? as usize;
        let flags = read_u32(data, &mut cur)?;
        let reserved = read_u32(data, &mut cur)?;
        debug_assert_eq!(cur, VOXVOC01_HEADER_BYTES);

        if n_fft < 2 || !n_fft.is_power_of_two() {
            return Err(format!("VOXVOC01 n_fft={} must be a power of two >= 2", n_fft));
        }
        if hop_length == 0 || hop_length > n_fft || (n_fft - hop_length) % 2 != 0 {
            return Err(format!(
                "VOXVOC01 invalid hop_length={} for n_fft={} (must satisfy 0 < hop <= n_fft and even n_fft - hop)",
                hop_length, n_fft
            ));
        }
        if in_channels != n_mels + 2 {
            return Err(format!(
                "VOXVOC01 in_channels={} != n_mels({}) + 2",
                in_channels, n_mels
            ));
        }
        let expected_head = 4 * (n_fft / 2 + 1);
        if head_out_dim != expected_head {
            return Err(format!(
                "VOXVOC01 head_out_dim={} != 4 * (n_fft/2 + 1) = {}",
                head_out_dim, expected_head
            ));
        }
        if dim == 0 || hidden_dim == 0 || dw_kernel == 0 || embed_kernel == 0 || sample_rate == 0 {
            return Err(format!(
                "VOXVOC01 invalid zero dimension: dim={} hidden_dim={} dw_kernel={} embed_kernel={} sr={}",
                dim, hidden_dim, dw_kernel, embed_kernel, sample_rate
            ));
        }

        let header = VoxVocosHeader {
            n_mels,
            dim,
            hidden_dim,
            n_blocks,
            dw_kernel,
            embed_kernel,
            n_fft,
            hop_length,
            sample_rate,
            n_harmonics,
            in_channels,
            head_out_dim,
            flags,
            reserved,
        };

        // 1. Mel stats
        let mel_mean = read_f32_vec(data, &mut cur, n_mels)?;
        let mel_std = read_f32_vec(data, &mut cur, n_mels)?;

        // 2. Embed conv + norm
        let embed_conv = Conv1d::read(
            data,
            &mut cur,
            in_channels,
            dim,
            embed_kernel,
            1,
            embed_kernel / 2,
            1,
        )?;
        let embed_norm = LayerNorm::read(data, &mut cur, dim, VOCOS_LN_EPS)?;

        // 3. ConvNeXt blocks
        let mut blocks = Vec::with_capacity(n_blocks);
        for _ in 0..n_blocks {
            blocks.push(ConvNeXtBlock::read(data, &mut cur, dim, hidden_dim, dw_kernel)?);
        }

        // 4. Final norm + head
        let final_norm = LayerNorm::read(data, &mut cur, dim, VOCOS_LN_EPS)?;
        let head = Linear::read(data, &mut cur, dim, head_out_dim)?;

        if cur != data.len() {
            return Err(format!(
                "VOXVOC01 trailing bytes: parsed {} bytes, file has {} bytes",
                cur,
                data.len()
            ));
        }

        Ok(Self {
            header,
            mel_mean,
            mel_std,
            embed_conv,
            embed_norm,
            blocks,
            final_norm,
            head,
        })
    }

    /// Serialize this model to exact `VOXVOC01` binary format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(VOXVOC01_MAGIC);
        let h = &self.header;
        for &v in &[
            h.n_mels as u32,
            h.dim as u32,
            h.hidden_dim as u32,
            h.n_blocks as u32,
            h.dw_kernel as u32,
            h.embed_kernel as u32,
            h.n_fft as u32,
            h.hop_length as u32,
            h.sample_rate as u32,
            h.n_harmonics as u32,
            h.in_channels as u32,
            h.head_out_dim as u32,
            h.flags,
            h.reserved,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        debug_assert_eq!(out.len(), VOXVOC01_HEADER_BYTES);

        write_f32_slice(&mut out, &self.mel_mean);
        write_f32_slice(&mut out, &self.mel_std);
        self.embed_conv.write(&mut out);
        self.embed_norm.write(&mut out);
        for block in &self.blocks {
            block.write(&mut out);
        }
        self.final_norm.write(&mut out);
        self.head.write(&mut out);
        out
    }

    /// Exact `CarrierGen` harmonic excitation waveform `s_harm` of length `T * hop_length`.
    pub fn generate_harmonic_carrier(&self, f0_hz: &[f32]) -> Vec<f32> {
        let t_frames = f0_hz.len();
        let hop = self.header.hop_length;
        let n_samples = t_frames * hop;
        let mut s_harm = vec![0.0f32; n_samples];
        if n_samples == 0 {
            return s_harm;
        }

        let sr = self.header.sample_rate as f64;
        let hop_f = hop as f64;
        let max_idx = (t_frames - 1) as f64;
        let n_harm = self.header.n_harmonics;
        let inv_sqrt_h: Vec<f32> = (1..=n_harm).map(|h| 1.0f32 / (h as f32).sqrt()).collect();

        let mut cycles = 0.0f64;
        for n in 0..n_samples {
            let src_x = (((n as f64) + 0.5) / hop_f - 0.5).clamp(0.0, max_idx);
            let i0 = src_x.floor() as usize;
            let i1 = (i0 + 1).min(t_frames - 1);
            let frac = (src_x - (i0 as f64)) as f32;
            let f0_up = f0_hz[i0] * (1.0 - frac) + f0_hz[i1] * frac;
            let uv_up = if f0_up > 40.0 { 1.0f32 } else { 0.0f32 };

            cycles += (f0_up as f64) / sr;
            let phi = (std::f64::consts::TAU * cycles.rem_euclid(1.0)) as f32;

            if uv_up > 0.0 {
                let mut acc = 0.0f32;
                for h in 0..n_harm {
                    let hf = (h + 1) as f32;
                    if hf * f0_up < 22000.0 {
                        acc += inv_sqrt_h[h] * (hf * phi).sin();
                    }
                }
                s_harm[n] = acc;
            }
        }
        s_harm
    }

    /// Vocode channel-major log-mel `[n_mels, T]` and `f0_hz [T]` using deterministic PRNG noise.
    pub fn vocode(&self, mel: &[f32], f0_hz: &[f32], seed: u64) -> Result<Vec<f32>, String> {
        self.vocode_with_noise(mel, f0_hz, None, seed)
    }

    /// Vocode channel-major log-mel `[n_mels, T]` and `f0_hz [T]` with optional caller-provided
    /// noise waveform `noise_override` of length `T * hop_length` (for exact PyTorch parity tests).
    pub fn vocode_with_noise(
        &self,
        mel: &[f32],
        f0_hz: &[f32],
        noise_override: Option<&[f32]>,
        seed: u64,
    ) -> Result<Vec<f32>, String> {
        let t_frames = f0_hz.len();
        let n_mels = self.header.n_mels;
        let expected_mel = n_mels * t_frames;
        if mel.len() != expected_mel {
            return Err(format!(
                "mel length {} != n_mels({}) * n_frames({}) = {}",
                mel.len(),
                n_mels,
                t_frames,
                expected_mel
            ));
        }
        if t_frames == 0 {
            return Ok(Vec::new());
        }

        let hop = self.header.hop_length;
        let n_fft = self.header.n_fft;
        let n_bins = self.header.n_bins();
        let pad = self.header.stft_pad();
        let n_samples = t_frames * hop;

        if let Some(noise) = noise_override {
            if noise.len() != n_samples {
                return Err(format!(
                    "noise_override length {} != n_frames({}) * hop_length({}) = {}",
                    noise.len(),
                    t_frames,
                    hop,
                    n_samples
                ));
            }
        }

        // 1. Build normalized input tensor `[in_channels = n_mels + 2, T]`
        let in_ch = self.header.in_channels;
        let mut x_in = vec![0.0f32; in_ch * t_frames];
        for m in 0..n_mels {
            let mean = self.mel_mean[m];
            let inv_std = 1.0f32 / self.mel_std[m].max(1e-5);
            let src = &mel[m * t_frames..(m + 1) * t_frames];
            let dst = &mut x_in[m * t_frames..(m + 1) * t_frames];
            for t in 0..t_frames {
                dst[t] = (src[t] - mean) * inv_std;
            }
        }
        let f0_row_off = n_mels * t_frames;
        let uv_row_off = (n_mels + 1) * t_frames;
        for t in 0..t_frames {
            let f0 = f0_hz[t];
            let uv = if f0 > 40.0 { 1.0f32 } else { 0.0f32 };
            let f0_feat = uv * (f0.max(40.0) / 220.0).log2().clamp(-3.0, 3.0);
            x_in[f0_row_off + t] = f0_feat;
            x_in[uv_row_off + t] = uv;
        }

        // 2. embed_conv -> transpose `[dim, T]` to frame-major `[T, dim]` -> embed_norm
        let (emb_cm, emb_len) = self.embed_conv.forward(&x_in, t_frames);
        if emb_len != t_frames {
            return Err(format!(
                "VOXVOC01 internal embed_conv length mismatch: {} != {}",
                emb_len, t_frames
            ));
        }
        let dim = self.header.dim;
        let mut x_fm = vec![0.0f32; t_frames * dim];
        for ch in 0..dim {
            let src = &emb_cm[ch * t_frames..(ch + 1) * t_frames];
            for t in 0..t_frames {
                x_fm[t * dim + ch] = src[t];
            }
        }
        layer_norm_frame_major_inplace(&self.embed_norm, &mut x_fm, t_frames);

        // 3. ConvNeXt backbone in frame-major `[T, dim]`
        let hidden_dim = self.header.hidden_dim;
        let mut h_buf = vec![0.0f32; t_frames * dim];
        let mut mid_buf = vec![0.0f32; t_frames * hidden_dim];
        let mut out_buf = vec![0.0f32; t_frames * dim];
        for block in &self.blocks {
            block.forward_frame_major_inplace(
                &mut x_fm,
                t_frames,
                &mut h_buf,
                &mut mid_buf,
                &mut out_buf,
            );
        }

        // 4. final_norm -> head `[T, head_out_dim = 4 * n_bins]`
        layer_norm_frame_major_inplace(&self.final_norm, &mut x_fm, t_frames);
        let head_out_dim = self.header.head_out_dim;
        let mut head_out = vec![0.0f32; t_frames * head_out_dim];
        self.head.forward_frame_major(&x_fm, t_frames, &mut head_out);

        // 5. CarrierGen: harmonic carrier + noise carrier -> unit phasors `U_harm`, `U_noise`
        let window = hann_window_periodic(n_fft);
        let plan = FftPlan::new(n_fft);

        let s_harm = self.generate_harmonic_carrier(f0_hz);
        let (uh_re, uh_im) =
            stft_unit_phasor_frame_major(&s_harm, n_fft, hop, t_frames, &window, &plan);

        let generated_noise;
        let s_noise: &[f32] = if let Some(n) = noise_override {
            n
        } else {
            let mut rng = Rng::new(seed);
            generated_noise = (0..n_samples).map(|_| rng.randn()).collect::<Vec<f32>>();
            &generated_noise
        };
        let (un_re, un_im) =
            stft_unit_phasor_frame_major(s_noise, n_fft, hop, t_frames, &window, &plan);

        // 6. HNM-iSTFT Head & Overlap-Add
        let pad_len = n_samples + 2 * pad;
        let mut wav_pad = vec![0.0f32; pad_len];
        let mut env = vec![0.0f32; pad_len];
        let mut z_re = vec![0.0f32; n_bins];
        let mut z_im = vec![0.0f32; n_bins];
        let mut buf_re = vec![0.0f32; n_fft];
        let mut buf_im = vec![0.0f32; n_fft];

        for t in 0..t_frames {
            let h_base = t * head_out_dim;
            let log_mag = &head_out[h_base..h_base + n_bins];
            let mix_logit = &head_out[h_base + n_bins..h_base + 2 * n_bins];
            let p_re = &head_out[h_base + 2 * n_bins..h_base + 3 * n_bins];
            let p_im = &head_out[h_base + 3 * n_bins..h_base + 4 * n_bins];

            let uv_f = if f0_hz[t] > 40.0 { 1.0f32 } else { 0.0f32 };
            let c_base = t * n_bins;

            for k in 0..n_bins {
                let mag = log_mag[k].clamp(-11.5, 5.0).exp();
                let alpha = (1.0f32 / (1.0f32 + (-mix_logit[k]).exp())) * uv_f;
                let pr_raw = p_re[k];
                let pi_raw = p_im[k];
                let inv_p = 1.0f32 / (pr_raw * pr_raw + pi_raw * pi_raw + 1e-8).sqrt();
                let pr = pr_raw * inv_p;
                let pi = pi_raw * inv_p;

                let uhr = uh_re[c_base + k];
                let uhi = uh_im[c_base + k];
                let uh_rot_re = uhr * pr - uhi * pi;
                let uh_rot_im = uhr * pi + uhi * pr;

                let w_h = (alpha + 1e-8).sqrt();
                let w_n = (1.0f32 - alpha + 1e-8).sqrt();
                z_re[k] = mag * (w_h * uh_rot_re + w_n * un_re[c_base + k]);
                z_im[k] = mag * (w_h * uh_rot_im + w_n * un_im[c_base + k]);
            }
            z_im[0] = 0.0;
            z_im[n_fft / 2] = 0.0;

            plan.irfft_into(&z_re, &z_im, &mut buf_re, &mut buf_im);
            let base = t * hop;
            for j in 0..n_fft {
                let wj = window[j];
                wav_pad[base + j] += buf_re[j] * wj;
                env[base + j] += wj * wj;
            }
        }

        let mut wav = Vec::with_capacity(n_samples);
        for n in 0..n_samples {
            let s = wav_pad[pad + n] / env[pad + n].max(1e-8);
            wav.push(s.clamp(-0.999, 0.999));
        }
        Ok(wav)
    }
}
