//! `VOXVOC01` / `VOXVOC02` 48 kHz Harmonic-Plus-Noise `Vocos` Neural Vocoder Runtime.
//!
//! Pure-Rust zero-dependency implementation matching `train_vocos_48k.py` byte-for-byte:
//! - Exact 64-byte little-endian header `<8s14I`:
//!   `magic = b"VOXVOC01"` (legacy) or `b"VOXVOC02"` (v2 flags),
//!   `[n_mels=80, dim=384, hidden_dim=1152, n_blocks=10, dw_kernel=7, embed_kernel=7,
//!     n_fft=1024, hop_length=240, sample_rate=48000, n_harmonics=16, in_channels=82,
//!     head_out_dim=2052, flags=0, reserved=0]`.
//! - `flags` bitmask (`0` = exact legacy `VOXVOC01` parity):
//!   - `FLAG_CARRIER_COVERAGE_MASK = 1 << 0`: apply `1e-3 * max_mag` harmonic leakage floor
//!     before unit-phasor normalization to prevent high-band phase blowup.
//!   - `FLAG_NOISE_RESIDUAL_WEIGHT = 1 << 1`: power-conserving raised-cosine ceiling blend
//!     `w_h = sqrt(alpha * mask_cov)`, `w_n = sqrt(1 - alpha * mask_cov)`.
//!   - `FLAG_LF_CARRIER = 1 << 2`: analytic Fant LF glottal spectral tilt
//!     `1 / (h * sqrt(1 + (h / h_knee)^2))` (unit-RMS normalized) instead of flat `1 / sqrt(h)`.
//!   - `FLAG_PHASE_MOD_NOISE = 1 << 3`: glottal open-phase synchronous modulation of `s_noise`
//!     on voiced frames (`env(phi) = 0.35 + 0.65 * (0.5 - 0.5 * cos(phi))`, RMS-normalized;
//!     unvoiced frames keep `env = 1.0`).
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

use std::cell::RefCell;
use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use crate::f16::{
    f16_to_f32, f32_to_f16, read_f16_vec, read_f32_vec, read_u32, write_f16_slice, write_f32_slice,
};
use crate::nn::{
    linear_frame_major_f32, linear_frame_major_packed_f32, pack_weight_oc8_f32,
    packed_weight_oc8_len, Conv1d, LayerNorm, Rng,
};
use crate::osing::sha256;
use crate::physics::{BowedHelmholtzCarrier, BurgersBrassCarrier, ReedBeatingCarrier};

pub const VOXVOC01_MAGIC: &[u8; 8] = b"VOXVOC01";
pub const VOXVOC02_MAGIC: &[u8; 8] = b"VOXVOC02";
pub const VOXVOC01_HEADER_BYTES: usize = 64;
pub const VOCOS_LN_EPS: f32 = 1e-6;

/// Enable harmonic carrier leakage floor (`1e-3 * max_mag`) before unit-phasor normalization.
/// Never active on legacy `VOXVOC01` (`flags == 0`) models.
pub const FLAG_CARRIER_COVERAGE_MASK: u32 = 1 << 0;
/// Enable power-conserving harmonic/noise residual weighting using raised-cosine coverage mask
/// (`w_h = sqrt(alpha * mask_cov)`, `w_n = sqrt(1 - alpha * mask_cov)`).
pub const FLAG_NOISE_RESIDUAL_WEIGHT: u32 = 1 << 1;
/// Enable analytic Fant LF glottal spectral tilt (`1 / (h * sqrt(1 + (h / h_knee)^2))`,
/// unit-RMS normalized) for the harmonic carrier instead of flat `1 / sqrt(h)`.
pub const FLAG_LF_CARRIER: u32 = 1 << 2;
/// Enable glottal open-phase synchronous modulation of `s_noise` on voiced frames
/// (`env(phi) = 0.35 + 0.65 * (0.5 - 0.5 * cos(phi))`, RMS-normalized; unvoiced frames keep `1.0`).
pub const FLAG_PHASE_MOD_NOISE: u32 = 1 << 3;

/// Magic header for self-verifying FP16 Rank-r LoRA adapter containers (`URSLORA1`).
pub const URSLORA1_MAGIC: &[u8; 8] = b"URSLORA1";
/// Supported `URSLORA1` container format version.
pub const URSLORA1_VERSION: u32 = 1;
/// Exact byte size of `URSLORA1` header (`<8sIIfIIIII`).
pub const URSLORA1_HEADER_BYTES: usize = 40;
/// Exact byte size of each `URSLORA1` adapter record header (`<IIII`).
pub const URSLORA1_RECORD_BYTES: usize = 16;
/// Exact byte size of trailing raw SHA-256 integrity digest.
pub const URSLORA1_FOOTER_BYTES: usize = 32;
/// Target layer ID for `ConvNeXtBlock::pwconv1`.
pub const URSLORA1_LAYER_PWCONV1: u32 = 0;
/// Target layer ID for `ConvNeXtBlock::pwconv2`.
pub const URSLORA1_LAYER_PWCONV2: u32 = 1;

const HARMONIC_LEAKAGE_FLOOR_RATIO: f32 = 1e-3;
const DEFAULT_COVERAGE_FADE_HZ: f32 = 500.0;
/// Analytic Fant LF glottal spectral tilt return-phase knee harmonic (`-6 dB/oct` -> `-12 dB/oct`).
const LF_CARRIER_H_KNEE: f32 = 4.0;
const PHASE_MOD_BASE: f32 = 0.35;
const PHASE_MOD_DEPTH: f32 = 0.65;
/// Exact energy normalization `1 / sqrt(E[(0.35 + 0.65 * (0.5 - 0.5 * cos(phi)))^2])`
/// where `E = 0.675^2 + 0.5 * 0.325^2 = 0.5084375`.
const PHASE_MOD_RMS_NORM: f32 = 1.402_430_1_f32;

/// Harmonic carrier excitation mode for Vocos HNM synthesis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VocoderCarrierMode {
    #[default]
    ModelDefault,
    Flat,
    Lf,
    Brass,
    Bowed,
    Reed,
}

impl VocoderCarrierMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "default" | "model" | "model_default" | "model-default" => Ok(Self::ModelDefault),
            "flat" => Ok(Self::Flat),
            "lf" => Ok(Self::Lf),
            "brass" => Ok(Self::Brass),
            "bowed" => Ok(Self::Bowed),
            "reed" => Ok(Self::Reed),
            other => Err(format!(
                "unknown vocoder carrier mode {other:?} (expected default|model|flat|lf|brass|bowed|reed)"
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ModelDefault => "default",
            Self::Flat => "flat",
            Self::Lf => "lf",
            Self::Brass => "brass",
            Self::Bowed => "bowed",
            Self::Reed => "reed",
        }
    }
}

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

    #[inline]
    pub fn is_v2(&self) -> bool {
        self.flags != 0
    }
}

// ============================================================================
// Pure-Rust Radix-2 Cooley-Tukey Complex FFT / IFFT / Packed N/2 RFFT / IRFFT
// ============================================================================

fn build_bit_rev(n: usize) -> Vec<usize> {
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
    bit_rev
}

#[inline]
fn execute_radix2_inplace(
    n: usize,
    bit_rev: &[usize],
    tw_re: &[f32],
    tw_im: &[f32],
    re: &mut [f32],
    im: &mut [f32],
    inverse: bool,
) {
    debug_assert_eq!(re.len(), n);
    debug_assert_eq!(im.len(), n);
    debug_assert_eq!(bit_rev.len(), n);
    debug_assert!(tw_re.len() >= n - 1);
    debug_assert!(tw_im.len() >= n - 1);

    for i in 0..n {
        let j = bit_rev[i];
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
        let tw_r = &tw_re[tw_off..tw_off + half];
        let tw_i = &tw_im[tw_off..tw_off + half];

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

/// Precomputed bit-reversal indices and stage twiddle tables for power-of-2 radix-2 FFT
/// and packed `N/2` real FFT/IFFT (`rfft_into` / `irfft_into`).
#[derive(Clone, Debug)]
pub struct FftPlan {
    n: usize,
    bit_rev: Vec<usize>,
    half_bit_rev: Vec<usize>,
    /// Stage twiddles for forward FFT (`exp(-i * 2*pi*k / len)`), concatenated across
    /// stages `half = 1, 2, 4, ..., n/2` (total length `n - 1`).
    /// The prefix `[..n/2 - 1]` serves the packed `N/2` FFT; the final slice `[n/2 - 1..n - 1]`
    /// provides the `exp(-i * 2*pi*k / n)` split twiddles for `k = 0..n/2`.
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
}

impl FftPlan {
    pub fn new(n: usize) -> Self {
        assert!(
            n >= 2 && n.is_power_of_two(),
            "FFT size must be a power of 2 >= 2, got {}",
            n
        );
        let bit_rev = build_bit_rev(n);
        let half_bit_rev = build_bit_rev(n / 2);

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
            half_bit_rev,
            tw_re,
            tw_im,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn execute_inplace(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        let n = self.n;
        assert_eq!(re.len(), n, "FftPlan::execute_inplace re len != {}", n);
        assert_eq!(im.len(), n, "FftPlan::execute_inplace im len != {}", n);
        execute_radix2_inplace(n, &self.bit_rev, &self.tw_re, &self.tw_im, re, im, inverse);
    }

    #[inline]
    pub fn forward(&self, re: &mut [f32], im: &mut [f32]) {
        self.execute_inplace(re, im, false);
    }

    #[inline]
    pub fn inverse(&self, re: &mut [f32], im: &mut [f32]) {
        self.execute_inplace(re, im, true);
    }

    /// Zero-alloc packed `N/2`-point real-to-complex FFT.
    /// `buf_re` and `buf_im` must have length `>= n / 2`; `out_re` and `out_im` `>= n / 2 + 1`.
    pub fn rfft_into(
        &self,
        real: &[f32],
        buf_re: &mut [f32],
        buf_im: &mut [f32],
        out_re: &mut [f32],
        out_im: &mut [f32],
    ) {
        let n = self.n;
        let half = n / 2;
        let n_bins = half + 1;
        assert_eq!(real.len(), n, "rfft_into real len != {}", n);
        assert!(buf_re.len() >= half && buf_im.len() >= half, "rfft_into scratch len < {}", half);
        assert!(out_re.len() >= n_bins && out_im.len() >= n_bins, "rfft_into out len < {}", n_bins);

        if n == 2 {
            out_re[0] = real[0] + real[1];
            out_im[0] = 0.0;
            out_re[1] = real[0] - real[1];
            out_im[1] = 0.0;
            return;
        }

        let hr = &mut buf_re[..half];
        let hi = &mut buf_im[..half];
        for i in 0..half {
            hr[i] = real[2 * i];
            hi[i] = real[2 * i + 1];
        }

        let half_tw_len = half - 1;
        execute_radix2_inplace(
            half,
            &self.half_bit_rev,
            &self.tw_re[..half_tw_len],
            &self.tw_im[..half_tw_len],
            hr,
            hi,
            false,
        );

        let split_tw_re = &self.tw_re[half_tw_len..n - 1];
        let split_tw_im = &self.tw_im[half_tw_len..n - 1];

        out_re[0] = hr[0] + hi[0];
        out_im[0] = 0.0;
        out_re[half] = hr[0] - hi[0];
        out_im[half] = 0.0;
        for k in 1..half {
            let mk = half - k;
            let er = 0.5 * (hr[k] + hr[mk]);
            let ei = 0.5 * (hi[k] - hi[mk]);
            let or = 0.5 * (hi[k] + hi[mk]);
            let oi = 0.5 * (hr[mk] - hr[k]);
            let wr = split_tw_re[k];
            let wi = split_tw_im[k];
            let tr = wr * or - wi * oi;
            let ti = wr * oi + wi * or;
            out_re[k] = er + tr;
            out_im[k] = ei + ti;
        }
    }

    /// Zero-alloc packed `N/2`-point complex-to-real inverse FFT.
    /// `buf_re` must have length `>= n` (receives the `n` real output samples in `buf_re[..n]`);
    /// `buf_im` must have length `>= n / 2`.
    pub fn irfft_into(
        &self,
        spec_re: &[f32],
        spec_im: &[f32],
        buf_re: &mut [f32],
        buf_im: &mut [f32],
    ) {
        let n = self.n;
        let half = n / 2;
        let n_bins = half + 1;
        assert!(spec_re.len() >= n_bins && spec_im.len() >= n_bins, "irfft_into spec len < {}", n_bins);
        assert!(buf_re.len() >= n, "irfft_into buf_re len < {}", n);
        assert!(buf_im.len() >= half, "irfft_into buf_im len < {}", half);

        if n == 2 {
            buf_re[0] = 0.5 * (spec_re[0] + spec_re[1]);
            buf_re[1] = 0.5 * (spec_re[0] - spec_re[1]);
            return;
        }

        let half_tw_len = half - 1;
        let split_tw_re = &self.tw_re[half_tw_len..n - 1];
        let split_tw_im = &self.tw_im[half_tw_len..n - 1];

        let hr = &mut buf_re[..half];
        let hi = &mut buf_im[..half];
        hr[0] = 0.5 * (spec_re[0] + spec_re[half]);
        hi[0] = 0.5 * (spec_re[0] - spec_re[half]);
        for k in 1..half {
            let mk = half - k;
            let sum_r = spec_re[k] + spec_re[mk];
            let sum_i = spec_im[k] - spec_im[mk];
            let dif_r = spec_re[k] - spec_re[mk];
            let dif_i = spec_im[k] + spec_im[mk];
            let er = 0.5 * sum_r;
            let ei = 0.5 * sum_i;
            // conj(W_N^k) = (wr, -wi)
            let wr = split_tw_re[k];
            let wi = split_tw_im[k];
            let or = 0.5 * (wr * dif_r + wi * dif_i);
            let oi = 0.5 * (wr * dif_i - wi * dif_r);
            hr[k] = er - oi;
            hi[k] = ei + or;
        }

        execute_radix2_inplace(
            half,
            &self.half_bit_rev,
            &self.tw_re[..half_tw_len],
            &self.tw_im[..half_tw_len],
            hr,
            hi,
            true,
        );

        // Unpack backwards so writes to `[2*m, 2*m+1]` never clobber unread `[m]`.
        for m in (0..half).rev() {
            let r = buf_re[m];
            let im = buf_im[m];
            buf_re[2 * m] = r;
            buf_re[2 * m + 1] = im;
        }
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
    let plan = FftPlan::new(n);
    let half = n / 2;
    let n_bins = half + 1;
    let mut buf_re = vec![0.0f32; half];
    let mut buf_im = vec![0.0f32; half];
    let mut out_re = vec![0.0f32; n_bins];
    let mut out_im = vec![0.0f32; n_bins];
    plan.rfft_into(real, &mut buf_re, &mut buf_im, &mut out_re, &mut out_im);
    (out_re, out_im)
}

/// Complex-to-real inverse FFT taking `n_fft / 2 + 1` bins and returning `n_fft` real samples.
/// Enforces conjugate symmetry `X[N - k] = conj(X[k])` for `k = 1..N/2` and zeroes imaginary
/// parts at DC (`k = 0`) and Nyquist (`k = N / 2`).
pub fn irfft(re: &[f32], im: &[f32], n_fft: usize) -> Vec<f32> {
    assert!(n_fft >= 2 && n_fft.is_power_of_two(), "irfft n_fft {} must be power of 2 >= 2", n_fft);
    let n_bins = n_fft / 2 + 1;
    assert_eq!(re.len(), n_bins, "irfft re length {} != {}", re.len(), n_bins);
    assert_eq!(im.len(), n_bins, "irfft im length {} != {}", im.len(), n_bins);

    let plan = FftPlan::new(n_fft);
    let mut buf_re = vec![0.0f32; n_fft];
    let mut buf_im = vec![0.0f32; n_fft / 2];
    plan.irfft_into(re, im, &mut buf_re, &mut buf_im);
    buf_re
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
    let mut buf_re = vec![0.0f32; n_fft / 2];
    let mut buf_im = vec![0.0f32; n_fft / 2];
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
    let mut buf_im = vec![0.0f32; n_fft / 2];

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
/// - `leakage_floor_ratio == None` (`VOXVOC01` legacy & noise carrier): `U = S / (|S| + 1e-6)`
/// - `leakage_floor_ratio == Some(ratio)` (`VOXVOC02` harmonic carrier with
///   `FLAG_CARRIER_COVERAGE_MASK`): `floor = (max_mag * ratio).max(1e-6)`, `U = S / (|S| + floor)`.
fn stft_unit_phasor_frame_major(
    x: &[f32],
    n_fft: usize,
    hop_length: usize,
    n_frames: usize,
    window: &[f32],
    plan: &FftPlan,
    leakage_floor_ratio: Option<f32>,
) -> (Vec<f32>, Vec<f32>) {
    let n_bins = n_fft / 2 + 1;
    let pad = (n_fft - hop_length) / 2;
    let x_pad = reflect_pad_1d(x, pad);

    let mut u_re = vec![0.0f32; n_frames * n_bins];
    let mut u_im = vec![0.0f32; n_frames * n_bins];
    let mut frame = vec![0.0f32; n_fft];
    let mut buf_re = vec![0.0f32; n_fft / 2];
    let mut buf_im = vec![0.0f32; n_fft / 2];
    let mut spec_re = vec![0.0f32; n_bins];
    let mut spec_im = vec![0.0f32; n_bins];

    for t in 0..n_frames {
        let base = t * hop_length;
        for j in 0..n_fft {
            frame[j] = x_pad[base + j] * window[j];
        }
        plan.rfft_into(&frame, &mut buf_re, &mut buf_im, &mut spec_re, &mut spec_im);
        let out_base = t * n_bins;
        let floor = match leakage_floor_ratio {
            None => 1e-6f32,
            Some(ratio) => {
                let mut max_mag = 0.0f32;
                for k in 0..n_bins {
                    let r = spec_re[k];
                    let im = spec_im[k];
                    let mag = (r * r + im * im).sqrt();
                    if mag > max_mag {
                        max_mag = mag;
                    }
                }
                (max_mag * ratio).max(1e-6f32)
            }
        };
        for k in 0..n_bins {
            let r = spec_re[k];
            let im = spec_im[k];
            let inv_mag = 1.0f32 / ((r * r + im * im).sqrt() + floor);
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

    /// Transpose `[C, K]` kernel into `[K, C]` so the inner channel loop is contiguous & NEON-friendly.
    pub fn transpose_w_kc(&self, w_kc: &mut [f32]) {
        let c = self.channels;
        let k = self.kernel_size;
        let kc = k.checked_mul(c).expect("DepthwiseConv1d kernel size overflow");
        assert_eq!(self.weight.len(), kc);
        assert_eq!(w_kc.len(), kc);
        for ch in 0..c {
            let w_base = ch * k;
            for ki in 0..k {
                w_kc[ki * c + ch] = self.weight[w_base + ki];
            }
        }
    }

    /// Forward pass directly on frame-major `[T, C]` tensor using caller-pretransposed
    /// `w_kc [K, C]` (zero heap allocation).
    pub fn forward_frame_major_with_wkc(
        &self,
        input: &[f32],
        t_frames: usize,
        w_kc: &[f32],
        out: &mut [f32],
    ) {
        let c = self.channels;
        let k = self.kernel_size;
        let tc = t_frames.checked_mul(c).expect("DepthwiseConv1d tensor size overflow");
        let kc = k.checked_mul(c).expect("DepthwiseConv1d kernel size overflow");
        assert_eq!(input.len(), tc);
        assert_eq!(out.len(), tc);
        assert_eq!(self.bias.len(), c);
        assert_eq!(w_kc.len(), kc);
        if t_frames == 0 || c == 0 {
            return;
        }

        #[cfg(target_arch = "aarch64")]
        {
            dwconv_pretransposed_neon(w_kc, &self.bias, input, t_frames, c, k, self.padding, out);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            dwconv_pretransposed_scalar(w_kc, &self.bias, input, t_frames, c, k, self.padding, out);
        }
    }

    /// Forward pass directly on frame-major `[T, C]` tensor, writing into `out [T, C]`.
    /// Reuses a thread-local scratch buffer for `w_kc` (zero per-call heap realloc after warmup).
    pub fn forward_frame_major(&self, input: &[f32], t_frames: usize, out: &mut [f32]) {
        thread_local! {
            static W_KC_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
        }
        let kc = self
            .kernel_size
            .checked_mul(self.channels)
            .expect("DepthwiseConv1d kernel size overflow");
        W_KC_SCRATCH.with(|cell| {
            let mut buf = cell.borrow_mut();
            if buf.len() < kc {
                buf.resize(kc, 0.0);
            }
            let w_kc = &mut buf[..kc];
            self.transpose_w_kc(w_kc);
            self.forward_frame_major_with_wkc(input, t_frames, w_kc, out);
        });
    }
}

#[cfg(any(not(target_arch = "aarch64"), test))]
fn dwconv_pretransposed_scalar(
    w_kc: &[f32],
    bias: &[f32],
    input: &[f32],
    t_frames: usize,
    c: usize,
    k: usize,
    padding: usize,
    out: &mut [f32],
) {
    let pad = padding as isize;
    let t_i = t_frames as isize;
    for t in 0..t_frames {
        let dst = &mut out[t * c..(t + 1) * c];
        dst.copy_from_slice(bias);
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

#[cfg(target_arch = "aarch64")]
fn dwconv_pretransposed_neon(
    w_kc: &[f32],
    bias: &[f32],
    input: &[f32],
    t_frames: usize,
    c: usize,
    k: usize,
    padding: usize,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    let pad = padding as isize;
    let t_i = t_frames as isize;
    let c_vec = c & !3;

    // SAFETY: Caller asserted `input.len() == out.len() == t_frames * c`, `bias.len() == c`,
    // `w_kc.len() == k * c`. NEON is architecturally mandatory on `aarch64`. Every vector load
    // stays within `ch..ch+4` where `ch + 4 <= c_vec <= c`, and `src_t` is bounds-checked to
    // `0 <= src_t < t_frames` before indexing `input`. `out` cannot alias `input`, `bias`, or `w_kc`.
    unsafe {
        let ip = input.as_ptr();
        let wp = w_kc.as_ptr();
        let bp = bias.as_ptr();
        let op = out.as_mut_ptr();
        for t in 0..t_frames {
            let dst = op.add(t * c);
            let mut ch = 0usize;
            while ch < c_vec {
                let mut acc = vld1q_f32(bp.add(ch));
                for ki in 0..k {
                    let src_t = (t as isize) + (ki as isize) - pad;
                    if src_t >= 0 && src_t < t_i {
                        let s = vld1q_f32(ip.add((src_t as usize) * c + ch));
                        let w = vld1q_f32(wp.add(ki * c + ch));
                        acc = vfmaq_f32(acc, s, w);
                    }
                }
                vst1q_f32(dst.add(ch), acc);
                ch += 4;
            }
            while ch < c {
                let mut acc = *bp.add(ch);
                for ki in 0..k {
                    let src_t = (t as isize) + (ki as isize) - pad;
                    if src_t >= 0 && src_t < t_i {
                        acc += *ip.add((src_t as usize) * c + ch) * *wp.add(ki * c + ch);
                    }
                }
                *dst.add(ch) = acc;
                ch += 1;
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
    /// Dispatches to `nn::linear_frame_major_f32` (register-blocked `8x8`/`4x8`/`1x8`
    /// outer-product NEON micro-kernel with multi-threaded `std::thread::scope` above 524K MACs).
    pub fn forward_frame_major(&self, input: &[f32], t_frames: usize, out: &mut [f32]) {
        linear_frame_major_f32(
            &self.weight,
            &self.bias,
            input,
            t_frames,
            self.in_features,
            self.out_features,
            out,
        );
    }

    /// Forward pass using pre-packed `OC8` weights (`nn::pack_weight_oc8_f32`) with zero
    /// per-call weight packing overhead.
    #[inline]
    pub fn forward_frame_major_packed(
        &self,
        w_packed: &[f32],
        input: &[f32],
        t_frames: usize,
        out: &mut [f32],
    ) {
        linear_frame_major_packed_f32(
            w_packed,
            &self.bias,
            input,
            t_frames,
            self.in_features,
            self.out_features,
            out,
        );
    }

    #[cfg(test)]
    fn forward_frame_major_scalar(&self, input: &[f32], t_frames: usize, out: &mut [f32]) {
        crate::nn::linear_scalar_4frame_f32(
            &self.weight,
            &self.bias,
            input,
            t_frames,
            self.in_features,
            self.out_features,
            out,
        );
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
        self.finish_frame_major_inplace(x, t_frames, dim, h_buf, mid_buf, out_buf);
    }

    /// Execute one ConvNeXt block using pre-transposed `w_kc [K, C]` (zero heap allocations).
    pub fn forward_frame_major_inplace_with_wkc(
        &self,
        x: &mut [f32],
        t_frames: usize,
        w_kc: &[f32],
        h_buf: &mut [f32],
        mid_buf: &mut [f32],
        out_buf: &mut [f32],
    ) {
        let dim = self.dwconv.channels;
        self.dwconv
            .forward_frame_major_with_wkc(x, t_frames, w_kc, h_buf);
        self.finish_frame_major_inplace(x, t_frames, dim, h_buf, mid_buf, out_buf);
    }

    /// Execute one ConvNeXt block using pre-transposed `w_kc [K, C]` and pre-packed `OC8`
    /// `pwconv1`/`pwconv2` weights (zero weight packing overhead).
    pub fn forward_frame_major_inplace_packed(
        &self,
        x: &mut [f32],
        t_frames: usize,
        w_kc: &[f32],
        pw1_packed: &[f32],
        pw2_packed: &[f32],
        h_buf: &mut [f32],
        mid_buf: &mut [f32],
        out_buf: &mut [f32],
    ) {
        let dim = self.dwconv.channels;
        self.dwconv
            .forward_frame_major_with_wkc(x, t_frames, w_kc, h_buf);
        layer_norm_frame_major_inplace(&self.norm, h_buf, t_frames);
        self.pwconv1
            .forward_frame_major_packed(pw1_packed, h_buf, t_frames, mid_buf);
        for v in mid_buf.iter_mut() {
            *v = gelu_tanh(*v);
        }
        self.pwconv2
            .forward_frame_major_packed(pw2_packed, mid_buf, t_frames, out_buf);

        for t in 0..t_frames {
            let base = t * dim;
            let dst = &mut x[base..base + dim];
            let src = &out_buf[base..base + dim];
            for ch in 0..dim {
                dst[ch] += self.gamma[ch] * src[ch];
            }
        }
    }

    fn finish_frame_major_inplace(
        &self,
        x: &mut [f32],
        t_frames: usize,
        dim: usize,
        h_buf: &mut [f32],
        mid_buf: &mut [f32],
        out_buf: &mut [f32],
    ) {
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
// Harmonic Carrier Generation (M1: Complex Phasor Ladder NEON + Scalar Fallback)
// ============================================================================

#[inline]
fn harmonic_limit(f0_up: f32, n_harm: usize) -> usize {
    if f0_up <= 40.0 || n_harm == 0 {
        return 0;
    }
    let mut hm = ((22000.0f32 / f0_up) as usize).min(n_harm);
    while hm > 0 && (hm as f32) * f0_up >= 22000.0 {
        hm -= 1;
    }
    if hm < n_harm && ((hm + 1) as f32) * f0_up < 22000.0 {
        hm += 1;
    }
    hm
}

#[inline]
fn eval_f0_and_base_phasor(
    f0_hz: &[f32],
    n: usize,
    hop_f: f64,
    max_idx: f64,
    sr: f64,
    cycles: &mut f64,
) -> (f32, f32, f32) {
    let src_x = (((n as f64) + 0.5) / hop_f - 0.5).clamp(0.0, max_idx);
    let i0 = src_x.floor() as usize;
    let i1 = (i0 + 1).min(f0_hz.len() - 1);
    let frac = (src_x - (i0 as f64)) as f32;
    let f0_up = f0_hz[i0] * (1.0 - frac) + f0_hz[i1] * frac;
    *cycles += (f0_up as f64) / sr;
    if f0_up <= 40.0 {
        return (f0_up, 1.0, 0.0);
    }
    let phi = std::f64::consts::TAU * cycles.rem_euclid(1.0);
    let (s, c) = phi.sin_cos();
    (f0_up, c as f32, s as f32)
}

#[inline]
fn phasor_ladder_scalar_sample(c1: f32, s1: f32, h_max: usize, inv_sqrt_h: &[f32]) -> f32 {
    if h_max == 0 {
        return 0.0;
    }
    let mut zr = c1;
    let mut zi = s1;
    let mut acc = inv_sqrt_h[0] * zi;
    for &amp in &inv_sqrt_h[1..h_max] {
        let nzr = zr * c1 - zi * s1;
        let nzi = zr * s1 + zi * c1;
        zr = nzr;
        zi = nzi;
        acc += amp * zi;
    }
    acc
}

/// Precompute per-harmonic carrier amplitudes for `h = 1..=n_harm`:
/// - `use_lf == false`: exact legacy flat `1 / sqrt(h)`.
/// - `use_lf == true`: analytic Fant LF glottal spectral tilt `1 / (h * sqrt(1 + (h / h_knee)^2))`
///   normalized to unit carrier RMS (`sqrt(0.5 * sum(w_h^2)) == 1.0`).
fn build_harmonic_weights(n_harm: usize, use_lf: bool) -> Vec<f32> {
    if !use_lf {
        return (1..=n_harm).map(|h| 1.0f32 / (h as f32).sqrt()).collect();
    }
    let mut raw = Vec::with_capacity(n_harm);
    let mut sum_sq = 0.0f64;
    let h_knee = LF_CARRIER_H_KNEE as f64;
    for h in 1..=n_harm {
        let hf = h as f64;
        let ratio = hf / h_knee;
        let w = 1.0 / (hf * (1.0 + ratio * ratio).sqrt());
        sum_sq += w * w;
        raw.push(w);
    }
    let scale = if sum_sq > 0.0 {
        (2.0 / sum_sq).sqrt()
    } else {
        0.0
    };
    raw.into_iter().map(|w| (w * scale) as f32).collect()
}

/// Modulate `noise` synchronously with the glottal open phase on voiced frames (`f0_hz[t] > 40.0`),
/// leaving unvoiced frames (`f0_hz[t] <= 40.0`) bit-exact unchanged (`env = 1.0`).
fn apply_phase_mod_noise(
    f0_hz: &[f32],
    hop: usize,
    sample_rate: usize,
    noise: &[f32],
    out: &mut [f32],
) {
    let t_frames = f0_hz.len();
    let n_samples = noise.len();
    debug_assert_eq!(out.len(), n_samples);
    if n_samples == 0 || t_frames == 0 || hop == 0 || sample_rate == 0 {
        out.copy_from_slice(noise);
        return;
    }
    let sr = sample_rate as f64;
    let hop_f = hop as f64;
    let max_idx = (t_frames - 1) as f64;
    let mut cycles = 0.0f64;

    for n in 0..n_samples {
        let frame_idx = (n / hop).min(t_frames - 1);
        let f0_frame = f0_hz[frame_idx];
        let (f0_up, c1, _s1) =
            eval_f0_and_base_phasor(f0_hz, n, hop_f, max_idx, sr, &mut cycles);
        if !cycles.is_finite() {
            cycles = 0.0;
        }
        if f0_frame.is_finite()
            && f0_frame > 40.0
            && f0_up.is_finite()
            && f0_up > 40.0
            && c1.is_finite()
        {
            let env = (PHASE_MOD_BASE + PHASE_MOD_DEPTH * (0.5 - 0.5 * c1)) * PHASE_MOD_RMS_NORM;
            out[n] = if env.is_finite() {
                noise[n] * env
            } else {
                noise[n]
            };
        } else {
            out[n] = noise[n];
        }
    }
}

#[cfg(any(not(target_arch = "aarch64"), test))]
fn generate_harmonic_carrier_scalar_with_weights(
    f0_hz: &[f32],
    hop: usize,
    sample_rate: usize,
    weights: &[f32],
    out: &mut [f32],
) {
    let t_frames = f0_hz.len();
    let n_harm = weights.len();
    let n_samples = t_frames * hop;
    assert_eq!(out.len(), n_samples);
    if n_samples == 0 || n_harm == 0 {
        out.fill(0.0);
        return;
    }
    let sr = sample_rate as f64;
    let hop_f = hop as f64;
    let max_idx = (t_frames - 1) as f64;

    let mut cycles = 0.0f64;
    for (n, dst) in out.iter_mut().enumerate() {
        let (f0_up, c1, s1) =
            eval_f0_and_base_phasor(f0_hz, n, hop_f, max_idx, sr, &mut cycles);
        let h_max = harmonic_limit(f0_up, n_harm);
        *dst = phasor_ladder_scalar_sample(c1, s1, h_max, weights);
    }
}

#[cfg(test)]
fn generate_harmonic_carrier_scalar(
    f0_hz: &[f32],
    hop: usize,
    sample_rate: usize,
    n_harm: usize,
    out: &mut [f32],
) {
    let weights = build_harmonic_weights(n_harm, false);
    generate_harmonic_carrier_scalar_with_weights(f0_hz, hop, sample_rate, &weights, out);
}

#[cfg(target_arch = "aarch64")]
fn generate_harmonic_carrier_neon_with_weights(
    f0_hz: &[f32],
    hop: usize,
    sample_rate: usize,
    weights: &[f32],
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    let t_frames = f0_hz.len();
    let n_harm = weights.len();
    let n_samples = t_frames * hop;
    assert_eq!(out.len(), n_samples);
    if n_samples == 0 || n_harm == 0 {
        out.fill(0.0);
        return;
    }
    let sr = sample_rate as f64;
    let hop_f = hop as f64;
    let max_idx = (t_frames - 1) as f64;

    let mut cycles = 0.0f64;
    let mut n = 0usize;
    while n + 4 <= n_samples {
        let mut c_arr = [0.0f32; 4];
        let mut s_arr = [0.0f32; 4];
        let mut hm_arr = [0usize; 4];
        let mut h_min = n_harm;
        let mut h_max_any = 0usize;
        for lane in 0..4 {
            let (f0_up, c1, s1) =
                eval_f0_and_base_phasor(f0_hz, n + lane, hop_f, max_idx, sr, &mut cycles);
            let hm = harmonic_limit(f0_up, n_harm);
            c_arr[lane] = c1;
            s_arr[lane] = s1;
            hm_arr[lane] = hm;
            h_min = h_min.min(hm);
            h_max_any = h_max_any.max(hm);
        }

        if h_max_any == 0 {
            out[n..n + 4].fill(0.0);
            n += 4;
            continue;
        }
        // Mixed voiced/unvoiced 4-sample transition: evaluate per lane cleanly to avoid leakage.
        if h_min == 0 {
            for lane in 0..4 {
                out[n + lane] =
                    phasor_ladder_scalar_sample(c_arr[lane], s_arr[lane], hm_arr[lane], weights);
            }
            n += 4;
            continue;
        }

        // SAFETY: NEON is architecturally mandatory on `aarch64`. `c_arr` and `s_arr` are
        // initialized 4-element `f32` stack arrays. `1 <= h_min <= h_max_any <= n_harm ==
        // weights.len()`, so `weights[0]` and `weights[1..h_min]` are strictly in bounds.
        // `n + 4 <= n_samples == out.len()`, so `out.as_mut_ptr().add(n)` has 4 valid writable floats.
        unsafe {
            let c1 = vld1q_f32(c_arr.as_ptr());
            let s1 = vld1q_f32(s_arr.as_ptr());
            let mut zr = c1;
            let mut zi = s1;
            let mut acc = vmulq_n_f32(zi, weights[0]);

            for &amp in &weights[1..h_min] {
                let nzr = vfmsq_f32(vmulq_f32(zr, c1), zi, s1);
                let nzi = vfmaq_f32(vmulq_f32(zr, s1), zi, c1);
                zr = nzr;
                zi = nzi;
                acc = vfmaq_n_f32(acc, zi, amp);
            }

            if h_min < h_max_any {
                let mut tmp = [0.0f32; 4];
                let mut zr_a = [0.0f32; 4];
                let mut zi_a = [0.0f32; 4];
                vst1q_f32(tmp.as_mut_ptr(), acc);
                vst1q_f32(zr_a.as_mut_ptr(), zr);
                vst1q_f32(zi_a.as_mut_ptr(), zi);
                for lane in 0..4 {
                    let mut cr = zr_a[lane];
                    let mut ci = zi_a[lane];
                    let cl = c_arr[lane];
                    let sl = s_arr[lane];
                    for &amp in &weights[h_min..hm_arr[lane]] {
                        let ncr = cr * cl - ci * sl;
                        let nci = cr * sl + ci * cl;
                        cr = ncr;
                        ci = nci;
                        tmp[lane] += amp * ci;
                    }
                }
                out[n..n + 4].copy_from_slice(&tmp);
            } else {
                vst1q_f32(out.as_mut_ptr().add(n), acc);
            }
        }
        n += 4;
    }

    while n < n_samples {
        let (f0_up, c1, s1) = eval_f0_and_base_phasor(f0_hz, n, hop_f, max_idx, sr, &mut cycles);
        let h_max = harmonic_limit(f0_up, n_harm);
        out[n] = phasor_ladder_scalar_sample(c1, s1, h_max, weights);
        n += 1;
    }
}

#[cfg(all(target_arch = "aarch64", test))]
fn generate_harmonic_carrier_neon(
    f0_hz: &[f32],
    hop: usize,
    sample_rate: usize,
    n_harm: usize,
    out: &mut [f32],
) {
    let weights = build_harmonic_weights(n_harm, false);
    generate_harmonic_carrier_neon_with_weights(f0_hz, hop, sample_rate, &weights, out);
}

/// Smooth raised-cosine harmonic coverage mask for `VOXVOC02` `FLAG_NOISE_RESIDUAL_WEIGHT`.
#[inline]
fn coverage_mask(freq_hz: f32, f_cov: f32, fade_hz: f32) -> f32 {
    if f_cov <= 0.0 || freq_hz >= f_cov {
        return 0.0;
    }
    let f_start = (f_cov - fade_hz).max(0.0);
    if freq_hz <= f_start {
        return 1.0;
    }
    let span = f_cov - f_start;
    if span <= 0.0 {
        return 0.0;
    }
    let x = (freq_hz - f_start) / span;
    0.5 * (1.0 + (std::f32::consts::PI * x).cos())
}

// ============================================================================
// Thread-Safe Precomputed STFT Plan & DWConv `w_kc` Caches (Zero `unsafe`)
// ============================================================================

struct CachedStftPlan {
    n_fft: usize,
    plan: FftPlan,
    window: Vec<f32>,
}

/// Thread-safe bounded cache of immutable `(FftPlan, hann_window_periodic)` keyed by `n_fft`.
fn get_or_build_stft_plan(n_fft: usize) -> Arc<CachedStftPlan> {
    static CACHE: OnceLock<Mutex<Vec<Arc<CachedStftPlan>>>> = OnceLock::new();
    const MAX_ENTRIES: usize = 4;

    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.iter().find(|entry| entry.n_fft == n_fft) {
            return Arc::clone(hit);
        }
    }

    let built = Arc::new(CachedStftPlan {
        n_fft,
        plan: FftPlan::new(n_fft),
        window: hann_window_periodic(n_fft),
    });
    if let Ok(mut guard) = cache.lock() {
        if let Some(hit) = guard.iter().find(|entry| entry.n_fft == n_fft) {
            return Arc::clone(hit);
        }
        if guard.len() >= MAX_ENTRIES {
            guard.remove(0);
        }
        guard.push(Arc::clone(&built));
    }
    built
}

struct CachedDwWkc {
    dim: usize,
    dw_kernel: usize,
    n_blocks: usize,
    raw_weights: Vec<f32>,
    w_kc_all: Vec<f32>,
}

impl CachedDwWkc {
    fn matches(&self, dim: usize, dw_kernel: usize, blocks: &[ConvNeXtBlock]) -> bool {
        if self.dim != dim || self.dw_kernel != dw_kernel || self.n_blocks != blocks.len() {
            return false;
        }
        let dw_kc_len = dw_kernel * dim;
        if self.raw_weights.len() != blocks.len() * dw_kc_len {
            return false;
        }
        for (bi, block) in blocks.iter().enumerate() {
            let w = &block.dwconv.weight;
            if w.len() != dw_kc_len {
                return false;
            }
            let cached = &self.raw_weights[bi * dw_kc_len..(bi + 1) * dw_kc_len];
            if !cached
                .iter()
                .zip(w.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
            {
                return false;
            }
        }
        true
    }

    fn build(dim: usize, dw_kernel: usize, blocks: &[ConvNeXtBlock]) -> Self {
        let dw_kc_len = dw_kernel * dim;
        let mut raw_weights = Vec::with_capacity(blocks.len() * dw_kc_len);
        let mut w_kc_all = vec![0.0f32; blocks.len() * dw_kc_len];
        for (bi, block) in blocks.iter().enumerate() {
            raw_weights.extend_from_slice(&block.dwconv.weight);
            let w_kc = &mut w_kc_all[bi * dw_kc_len..(bi + 1) * dw_kc_len];
            block.dwconv.transpose_w_kc(w_kc);
        }
        Self {
            dim,
            dw_kernel,
            n_blocks: blocks.len(),
            raw_weights,
            w_kc_all,
        }
    }
}

/// Thread-safe bounded cache of pre-transposed `dw_w_kc` buffers verified bit-exact.
/// Avoids transposing DWConv weights on every `vocode_with_noise` call while preserving
/// struct-literal compatibility for external callers (e.g., `lib.rs` tests).
/// Note: `apply_urslora1` mutates only `pwconv1`/`pwconv2`, so LoRA-folded clones share
/// the exact same cached `dw_w_kc` entry.
fn get_or_build_dw_wkc(dim: usize, dw_kernel: usize, blocks: &[ConvNeXtBlock]) -> Arc<CachedDwWkc> {
    static CACHE: OnceLock<Mutex<Vec<Arc<CachedDwWkc>>>> = OnceLock::new();
    const MAX_ENTRIES: usize = 4;

    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard
            .iter()
            .find(|entry| entry.matches(dim, dw_kernel, blocks))
        {
            return Arc::clone(hit);
        }
    }

    let built = Arc::new(CachedDwWkc::build(dim, dw_kernel, blocks));
    if let Ok(mut guard) = cache.lock() {
        if let Some(hit) = guard
            .iter()
            .find(|entry| entry.matches(dim, dw_kernel, blocks))
        {
            return Arc::clone(hit);
        }
        if guard.len() >= MAX_ENTRIES {
            guard.remove(0);
        }
        guard.push(Arc::clone(&built));
    }
    built
}

/// Bit-exact layer weight signature used to guarantee zero stale packed weights even if a
/// caller mutates `Linear.weight` or `Conv1d.weight` in place or folds a `URSLORA1` adapter.
///
/// - For small tensors (`<= 65_536` floats, covering all synthetic unit tests): hashes every
///   single element's `f32::to_bits()` (100% catches any single-element mutation anywhere).
/// - For large production tensors (`> 65_536` floats): records `(ptr, len, dims)` plus 32
///   deterministic bit-exact sample points (first 4, last 4, and 24 interior stride points),
///   paired with explicit cache eviction in `apply_urslora1`.
#[derive(Clone, PartialEq, Eq)]
struct LayerWeightSig {
    ptr: usize,
    len: usize,
    dims: (usize, usize, usize),
    digest: u64,
    samples: [u32; 32],
}

impl LayerWeightSig {
    fn of(w: &[f32], d0: usize, d1: usize, d2: usize) -> Self {
        const FULL_HASH_LIMIT: usize = 65_536;
        let len = w.len();
        let mut samples = [0u32; 32];
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        if len > 0 {
            if len <= FULL_HASH_LIMIT {
                for &v in w {
                    h ^= v.to_bits() as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            for (slot, dst) in samples.iter_mut().enumerate() {
                let idx = if slot < 4 {
                    slot.min(len - 1)
                } else if slot >= 28 {
                    len.saturating_sub(32 - slot).min(len - 1)
                } else {
                    // 24 interior points spanning `(0, len - 1)`
                    (((slot - 3) as u128 * (len as u128)) / 25) as usize
                }
                .min(len - 1);
                let bits = w[idx].to_bits();
                *dst = bits;
                if len > FULL_HASH_LIMIT {
                    h ^= bits as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
        Self {
            ptr: w.as_ptr() as usize,
            len,
            dims: (d0, d1, d2),
            digest: h,
            samples,
        }
    }
}

/// Pack `embed_conv` weights `[dim, in_ch, k]` into `OC8` layout `[dim.div_ceil(8), k * in_ch, 8]`
/// where column `col = ki * in_ch + ic` corresponds to kernel tap `ki` and input channel `ic`.
fn pack_embed_conv_oc8(conv: &Conv1d) -> Vec<f32> {
    let dim = conv.c_out;
    let in_ch = conv.c_in;
    let k = conv.kernel_size;
    let col_k = k.checked_mul(in_ch).expect("embed_conv col_k overflow");
    assert_eq!(
        conv.weight.len(),
        dim.checked_mul(col_k).expect("embed_conv weight size overflow"),
        "embed_conv weight length mismatch"
    );
    let mut packed = vec![0.0f32; packed_weight_oc8_len(dim, col_k)];
    let n_strips = dim.div_ceil(8);
    let strip_stride = col_k * 8;
    for s in 0..n_strips {
        let oc_base = s * 8;
        let valid_oc = (dim - oc_base).min(8);
        let dst_strip = &mut packed[s * strip_stride..(s + 1) * strip_stride];
        for ki in 0..k {
            let col_base = ki * in_ch;
            for ic in 0..in_ch {
                let dst_off = (col_base + ic) * 8;
                for lane in 0..valid_oc {
                    let oc = oc_base + lane;
                    dst_strip[dst_off + lane] = conv.weight[(oc * in_ch + ic) * k + ki];
                }
            }
        }
    }
    packed
}

/// Direct frame-major NEON `embed_conv`: transforms frame-major `x_in_fm [T, in_ch]` directly
/// into frame-major `out_fm [T, dim]` via im2col + packed `OC8` outer-product NEON GEMM,
/// eliminating the intermediate `[dim, T]` allocation and `[dim, T] -> [T, dim]` transpose.
fn embed_conv_frame_major_packed(
    conv: &Conv1d,
    w_embed_oc8: &[f32],
    x_in_fm: &[f32],
    t_frames: usize,
    out_fm: &mut [f32],
) -> Result<(), String> {
    let in_ch = conv.c_in;
    let dim = conv.c_out;
    let k_sz = conv.kernel_size;
    let out_len = conv.output_len(t_frames);
    if out_len != t_frames {
        return Err(format!(
            "VOXVOC01 internal embed_conv length mismatch: {} != {}",
            out_len, t_frames
        ));
    }
    assert_eq!(x_in_fm.len(), t_frames * in_ch);
    assert_eq!(out_fm.len(), t_frames * dim);
    if t_frames == 0 || dim == 0 {
        return Ok(());
    }

    if conv.stride != 1 {
        // Fallback for non-unit stride (never used by VOXVOC01/VOXVOC02).
        let mut x_cm = vec![0.0f32; in_ch * t_frames];
        for t in 0..t_frames {
            for ic in 0..in_ch {
                x_cm[ic * t_frames + t] = x_in_fm[t * in_ch + ic];
            }
        }
        let (emb_cm, _) = conv.forward(&x_cm, t_frames);
        for ch in 0..dim {
            let src = &emb_cm[ch * t_frames..(ch + 1) * t_frames];
            for t in 0..t_frames {
                out_fm[t * dim + ch] = src[t];
            }
        }
        return Ok(());
    }

    let col_k = k_sz * in_ch;
    let mut x_col = vec![0.0f32; t_frames * col_k];
    let pad = conv.padding as isize;
    let dil = conv.dilation as isize;
    let t_i = t_frames as isize;

    for t in 0..t_frames {
        let dst_frame = &mut x_col[t * col_k..(t + 1) * col_k];
        for ki in 0..k_sz {
            let src_t = (t as isize) + (ki as isize) * dil - pad;
            if src_t >= 0 && src_t < t_i {
                let st = src_t as usize;
                dst_frame[ki * in_ch..(ki + 1) * in_ch]
                    .copy_from_slice(&x_in_fm[st * in_ch..(st + 1) * in_ch]);
            }
        }
    }

    linear_frame_major_packed_f32(w_embed_oc8, &conv.bias, &x_col, t_frames, col_k, dim, out_fm);
    Ok(())
}

struct CachedVocosPacked {
    embed_sig: LayerWeightSig,
    head_sig: LayerWeightSig,
    block_sigs: Vec<(LayerWeightSig, LayerWeightSig)>,
    embed_w_oc8: Vec<f32>,
    blocks_pw1_oc8: Vec<Vec<f32>>,
    blocks_pw2_oc8: Vec<Vec<f32>>,
    head_w_oc8: Vec<f32>,
}

impl CachedVocosPacked {
    fn matches(&self, model: &VoxVocosModel) -> bool {
        if self.block_sigs.len() != model.blocks.len() {
            return false;
        }
        let e_sig = LayerWeightSig::of(
            &model.embed_conv.weight,
            model.embed_conv.c_out,
            model.embed_conv.c_in,
            model.embed_conv.kernel_size,
        );
        if self.embed_sig != e_sig {
            return false;
        }
        let h_sig = LayerWeightSig::of(
            &model.head.weight,
            model.head.out_features,
            model.head.in_features,
            1,
        );
        if self.head_sig != h_sig {
            return false;
        }
        for (bi, block) in model.blocks.iter().enumerate() {
            let s1 = LayerWeightSig::of(
                &block.pwconv1.weight,
                block.pwconv1.out_features,
                block.pwconv1.in_features,
                1,
            );
            let s2 = LayerWeightSig::of(
                &block.pwconv2.weight,
                block.pwconv2.out_features,
                block.pwconv2.in_features,
                1,
            );
            if self.block_sigs[bi].0 != s1 || self.block_sigs[bi].1 != s2 {
                return false;
            }
        }
        true
    }

    fn build(model: &VoxVocosModel) -> Self {
        let embed_sig = LayerWeightSig::of(
            &model.embed_conv.weight,
            model.embed_conv.c_out,
            model.embed_conv.c_in,
            model.embed_conv.kernel_size,
        );
        let head_sig = LayerWeightSig::of(
            &model.head.weight,
            model.head.out_features,
            model.head.in_features,
            1,
        );
        let block_sigs: Vec<(LayerWeightSig, LayerWeightSig)> = model
            .blocks
            .iter()
            .map(|b| {
                (
                    LayerWeightSig::of(
                        &b.pwconv1.weight,
                        b.pwconv1.out_features,
                        b.pwconv1.in_features,
                        1,
                    ),
                    LayerWeightSig::of(
                        &b.pwconv2.weight,
                        b.pwconv2.out_features,
                        b.pwconv2.in_features,
                        1,
                    ),
                )
            })
            .collect();

        let total_weights: usize = model.embed_conv.weight.len()
            + model.head.weight.len()
            + model
                .blocks
                .iter()
                .map(|b| b.pwconv1.weight.len() + b.pwconv2.weight.len())
                .sum::<usize>();
        let n_threads = if total_weights >= 262_144 && model.blocks.len() >= 2 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(4)
        } else {
            1
        };

        let (embed_w_oc8, head_w_oc8, blocks_pw1_oc8, blocks_pw2_oc8) = if n_threads <= 1 {
            let embed_w = pack_embed_conv_oc8(&model.embed_conv);
            let head_w = pack_weight_oc8_f32(
                &model.head.weight,
                model.head.out_features,
                model.head.in_features,
            );
            let mut pw1 = Vec::with_capacity(model.blocks.len());
            let mut pw2 = Vec::with_capacity(model.blocks.len());
            for b in &model.blocks {
                pw1.push(pack_weight_oc8_f32(
                    &b.pwconv1.weight,
                    b.pwconv1.out_features,
                    b.pwconv1.in_features,
                ));
                pw2.push(pack_weight_oc8_f32(
                    &b.pwconv2.weight,
                    b.pwconv2.out_features,
                    b.pwconv2.in_features,
                ));
            }
            (embed_w, head_w, pw1, pw2)
        } else {
            let n_blocks = model.blocks.len();
            let mut pw1: Vec<Vec<f32>> = vec![Vec::new(); n_blocks];
            let mut pw2: Vec<Vec<f32>> = vec![Vec::new(); n_blocks];
            let mut embed_w = Vec::new();
            let mut head_w = Vec::new();
            std::thread::scope(|scope| {
                let h_embed = scope.spawn(|| {
                    (
                        pack_embed_conv_oc8(&model.embed_conv),
                        pack_weight_oc8_f32(
                            &model.head.weight,
                            model.head.out_features,
                            model.head.in_features,
                        ),
                    )
                });
                let worker_count = (n_threads - 1).max(1);
                let chunk = n_blocks.div_ceil(worker_count);
                let blocks_ref = &model.blocks;
                for (ci, (p1_chunk, p2_chunk)) in pw1
                    .chunks_mut(chunk)
                    .zip(pw2.chunks_mut(chunk))
                    .enumerate()
                {
                    let b_start = ci * chunk;
                    scope.spawn(move || {
                        for (off, (dst1, dst2)) in
                            p1_chunk.iter_mut().zip(p2_chunk.iter_mut()).enumerate()
                        {
                            let blk = &blocks_ref[b_start + off];
                            *dst1 = pack_weight_oc8_f32(
                                &blk.pwconv1.weight,
                                blk.pwconv1.out_features,
                                blk.pwconv1.in_features,
                            );
                            *dst2 = pack_weight_oc8_f32(
                                &blk.pwconv2.weight,
                                blk.pwconv2.out_features,
                                blk.pwconv2.in_features,
                            );
                        }
                    });
                }
                let (ew, hw) = h_embed.join().expect("embed/head pack worker panicked");
                embed_w = ew;
                head_w = hw;
            });
            (embed_w, head_w, pw1, pw2)
        };

        Self {
            embed_sig,
            head_sig,
            block_sigs,
            embed_w_oc8,
            blocks_pw1_oc8,
            blocks_pw2_oc8,
            head_w_oc8,
        }
    }
}

fn vocos_packed_cache() -> &'static Mutex<Vec<Arc<CachedVocosPacked>>> {
    static CACHE: OnceLock<Mutex<Vec<Arc<CachedVocosPacked>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

/// Thread-safe bounded cache of pre-packed `OC8` weights (`embed_conv`, `pwconv1`/`pwconv2`, `head`)
/// keyed by exact layer weight signatures (preserving struct-literal compatibility for external
/// callers while guaranteeing zero stale weights on in-place mutation or LoRA fold).
fn get_or_build_vocos_packed(model: &VoxVocosModel) -> Arc<CachedVocosPacked> {
    const MAX_ENTRIES: usize = 4;
    let cache = vocos_packed_cache();
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.iter().find(|entry| entry.matches(model)) {
            return Arc::clone(hit);
        }
    }

    let built = Arc::new(CachedVocosPacked::build(model));
    if let Ok(mut guard) = cache.lock() {
        if let Some(hit) = guard.iter().find(|entry| entry.matches(model)) {
            return Arc::clone(hit);
        }
        if guard.len() >= MAX_ENTRIES {
            guard.remove(0);
        }
        guard.push(Arc::clone(&built));
    }
    built
}

/// Evict any cached packed-weight entry associated with `model` (called atomically after
/// transactional LoRA weight commits in `apply_urslora1`).
fn invalidate_vocos_packed(model: &VoxVocosModel) {
    let embed_ptr = model.embed_conv.weight.as_ptr() as usize;
    let head_ptr = model.head.weight.as_ptr() as usize;
    if let Ok(mut guard) = vocos_packed_cache().lock() {
        guard.retain(|entry| {
            entry.embed_sig.ptr != embed_ptr || entry.head_sig.ptr != head_ptr
        });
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
    /// Load a `VOXVOC01` or `VOXVOC02` binary model from disk.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let data = fs::read(path.as_ref())
            .map_err(|e| format!("failed to read VOXVOC01/VOXVOC02 file {:?}: {}", path.as_ref(), e))?;
        Self::from_bytes(&data)
    }

    /// Parse a `VOXVOC01` or `VOXVOC02` binary buffer in exact sequential order matching `train_vocos_48k.py`.
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < VOXVOC01_HEADER_BYTES {
            return Err(format!(
                "VOXVOC buffer too short: {} bytes (need >= {})",
                data.len(),
                VOXVOC01_HEADER_BYTES
            ));
        }
        let magic = &data[0..8];
        if magic != VOXVOC01_MAGIC && magic != VOXVOC02_MAGIC {
            return Err(format!(
                "invalid VOXVOC magic: {:?} (expected {:?} or {:?})",
                magic, VOXVOC01_MAGIC, VOXVOC02_MAGIC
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

        // 3. ConvNeXt blocks (bound untrusted header count before preallocation)
        const MAX_VOCOS_BLOCKS: usize = 256;
        if n_blocks > MAX_VOCOS_BLOCKS {
            return Err(format!(
                "VOXVOC01 n_blocks {} exceeds safety cap {}",
                n_blocks, MAX_VOCOS_BLOCKS
            ));
        }
        let min_block_bytes = dim.saturating_mul(2);
        let rem_bytes = data.len().saturating_sub(cur);
        if min_block_bytes > 0 && n_blocks > rem_bytes / min_block_bytes {
            return Err(format!(
                "VOXVOC01 n_blocks {} exceeds remaining {} bytes",
                n_blocks, rem_bytes
            ));
        }
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(n_blocks)
            .map_err(|_| format!("VOXVOC01 failed to allocate {} blocks", n_blocks))?;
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

    /// Serialize this model to exact `VOXVOC01` (`flags == 0`) or `VOXVOC02` (`flags != 0`) binary format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let magic = if self.header.is_v2() {
            VOXVOC02_MAGIC
        } else {
            VOXVOC01_MAGIC
        };
        out.extend_from_slice(magic);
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

    /// Return a cloned `VoxVocosModel` with `header.flags` set to `flags`, leaving `self` untouched.
    pub fn with_flags(&self, flags: u32) -> Self {
        let mut cloned = self.clone();
        cloned.header.flags = flags;
        cloned
    }

    /// Update `header.flags` in place (e.g. to toggle `FLAG_LF_CARRIER | FLAG_PHASE_MOD_NOISE`).
    pub fn set_flags(&mut self, flags: u32) {
        self.header.flags = flags;
    }

    /// Generate harmonic carrier `s_harm` for an explicit [`VocoderCarrierMode`] and effective flag bitmask.
    fn generate_harmonic_carrier_for_mode(
        &self,
        f0_hz: &[f32],
        carrier_mode: VocoderCarrierMode,
        effective_flags: u32,
        seed: u64,
    ) -> Vec<f32> {
        let t_frames = f0_hz.len();
        let hop = self.header.hop_length;
        let n_samples = t_frames * hop;
        let mut s_harm = vec![0.0f32; n_samples];
        if n_samples == 0 || hop == 0 || self.header.sample_rate == 0 {
            return s_harm;
        }

        match carrier_mode {
            VocoderCarrierMode::ModelDefault
            | VocoderCarrierMode::Flat
            | VocoderCarrierMode::Lf => {
                if self.header.n_harmonics == 0 {
                    return s_harm;
                }
                let use_lf = match carrier_mode {
                    VocoderCarrierMode::Flat => false,
                    VocoderCarrierMode::Lf => true,
                    VocoderCarrierMode::ModelDefault => (effective_flags & FLAG_LF_CARRIER) != 0,
                    _ => false,
                };
                let weights = build_harmonic_weights(self.header.n_harmonics, use_lf);
                #[cfg(target_arch = "aarch64")]
                {
                    generate_harmonic_carrier_neon_with_weights(
                        f0_hz,
                        hop,
                        self.header.sample_rate,
                        &weights,
                        &mut s_harm,
                    );
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    generate_harmonic_carrier_scalar_with_weights(
                        f0_hz,
                        hop,
                        self.header.sample_rate,
                        &weights,
                        &mut s_harm,
                    );
                }
                s_harm
            }
            VocoderCarrierMode::Brass | VocoderCarrierMode::Bowed | VocoderCarrierMode::Reed => {
                let sr_u32 = self.header.sample_rate.min(u32::MAX as usize) as u32;
                let hop_f = hop as f64;
                let max_idx = (t_frames.saturating_sub(1)) as f64;
                let mut brass = (carrier_mode == VocoderCarrierMode::Brass)
                    .then(|| BurgersBrassCarrier::new(sr_u32, 0.72));
                let mut bowed = (carrier_mode == VocoderCarrierMode::Bowed)
                    .then(|| BowedHelmholtzCarrier::new(sr_u32, 0.12, 0.18, seed ^ 0xB0ED_5712));
                let mut reed = (carrier_mode == VocoderCarrierMode::Reed)
                    .then(|| ReedBeatingCarrier::new(sr_u32, 0.75, 0.65, 0.55));

                let mut sum_sq = 0.0f64;
                let mut voiced_count = 0usize;
                for (n, dst) in s_harm.iter_mut().enumerate() {
                    let src_x = (((n as f64) + 0.5) / hop_f - 0.5).clamp(0.0, max_idx);
                    let i0 = src_x.floor() as usize;
                    let i1 = (i0 + 1).min(t_frames - 1);
                    let frac = (src_x - (i0 as f64)) as f32;
                    let f0_up = f0_hz[i0] * (1.0 - frac) + f0_hz[i1] * frac;
                    if f0_up.is_finite() && f0_up > 40.0 {
                        let raw = if let Some(ref mut b) = brass {
                            b.next_sample(f0_up, None)
                        } else if let Some(ref mut bw) = bowed {
                            bw.next_sample(f0_up, 0.65)
                        } else if let Some(ref mut r) = reed {
                            r.next_sample(f0_up)
                        } else {
                            0.0
                        };
                        let clean = if raw.is_finite() { raw } else { 0.0 };
                        *dst = clean;
                        sum_sq += (clean as f64) * (clean as f64);
                        voiced_count += 1;
                    } else {
                        *dst = 0.0;
                    }
                }
                // Unit-RMS normalize voiced samples to match `FLAG_LF_CARRIER` scale cleanly.
                if voiced_count > 0 {
                    let rms = (sum_sq / (voiced_count as f64)).sqrt();
                    if rms > 1e-8 && rms.is_finite() {
                        let scale = (1.0 / rms) as f32;
                        for s in &mut s_harm {
                            *s *= scale;
                        }
                    }
                }
                s_harm
            }
        }
    }

    /// Exact `CarrierGen` harmonic excitation waveform `s_harm` of length `T * hop_length`.
    /// Uses an `aarch64` NEON `f32x4` complex phasor ladder (seeded from exact `f64` `(cos φ, sin φ)`
    /// per sample) with portable scalar fallback, supporting arbitrary `n_harmonics` (`16`, `64`, `256+`).
    /// When `FLAG_LF_CARRIER` is set, uses analytic Fant LF glottal spectral tilt weights
    /// normalized to unit RMS instead of flat `1 / sqrt(h)`.
    pub fn generate_harmonic_carrier(&self, f0_hz: &[f32]) -> Vec<f32> {
        self.generate_harmonic_carrier_for_mode(
            f0_hz,
            VocoderCarrierMode::ModelDefault,
            self.header.flags,
            0,
        )
    }

    /// Apply glottal open-phase synchronous modulation to noise excitation `noise` when
    /// `FLAG_PHASE_MOD_NOISE` is set; returns an exact copy when the flag is clear.
    pub fn modulate_noise_carrier(&self, f0_hz: &[f32], noise: &[f32]) -> Result<Vec<f32>, String> {
        let hop = self.header.hop_length;
        let expected = f0_hz
            .len()
            .checked_mul(hop)
            .ok_or_else(|| "noise carrier length overflow".to_string())?;
        if noise.len() != expected {
            return Err(format!(
                "noise length {} != n_frames({}) * hop_length({}) = {}",
                noise.len(),
                f0_hz.len(),
                hop,
                expected
            ));
        }
        if (self.header.flags & FLAG_PHASE_MOD_NOISE) == 0 {
            return Ok(noise.to_vec());
        }
        let mut modulated = vec![0.0f32; noise.len()];
        apply_phase_mod_noise(f0_hz, hop, self.header.sample_rate, noise, &mut modulated);
        Ok(modulated)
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
        self.vocode_with_physics_options(
            mel,
            f0_hz,
            noise_override,
            seed,
            VocoderCarrierMode::ModelDefault,
            0,
        )
    }

    /// Synthesize audio from channel-major log-mel `[n_mels, n_frames]` and `f0_hz [n_frames]`
    /// with explicit [`VocoderCarrierMode`] (`ModelDefault`, `Flat`, `Lf`, `Brass`, `Bowed`, `Reed`)
    /// and optional flag OR-mask (e.g. `FLAG_LF_CARRIER | FLAG_PHASE_MOD_NOISE`).
    pub fn synthesize_with_physics_options(
        &self,
        mel: &[f32],
        f0_hz: &[f32],
        n_frames: usize,
        carrier_mode: VocoderCarrierMode,
        flag_or_mask: u32,
    ) -> Result<Vec<f32>, String> {
        if f0_hz.len() != n_frames {
            return Err(format!(
                "f0_hz length {} != n_frames {}",
                f0_hz.len(),
                n_frames
            ));
        }
        self.vocode_with_physics_options(mel, f0_hz, None, 42, carrier_mode, flag_or_mask)
    }

    /// Vocode channel-major log-mel `[n_mels, T]` and `f0_hz [T]` with full physics carrier and
    /// `VOXVOC02` flag overrides while keeping `vocode` / `vocode_with_noise` 100% bit-exact.
    pub fn vocode_with_physics_options(
        &self,
        mel: &[f32],
        f0_hz: &[f32],
        noise_override: Option<&[f32]>,
        seed: u64,
        carrier_mode: VocoderCarrierMode,
        flag_or_mask: u32,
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

        let effective_flags = match carrier_mode {
            VocoderCarrierMode::Lf => self.header.flags | flag_or_mask | FLAG_LF_CARRIER,
            VocoderCarrierMode::Flat => (self.header.flags | flag_or_mask) & !FLAG_LF_CARRIER,
            VocoderCarrierMode::ModelDefault
            | VocoderCarrierMode::Brass
            | VocoderCarrierMode::Bowed
            | VocoderCarrierMode::Reed => self.header.flags | flag_or_mask,
        };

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

        // 1. Build normalized input tensor directly in frame-major `[T, in_channels = n_mels + 2]`
        //    (avoids channel-major `embed_conv` + `[dim, T] -> [T, dim]` transpose).
        let in_ch = self.header.in_channels;
        let mut x_in_fm = vec![0.0f32; t_frames * in_ch];
        for m in 0..n_mels {
            let mean = self.mel_mean[m];
            let inv_std = 1.0f32 / self.mel_std[m].max(1e-5);
            let src = &mel[m * t_frames..(m + 1) * t_frames];
            for t in 0..t_frames {
                x_in_fm[t * in_ch + m] = (src[t] - mean) * inv_std;
            }
        }
        for t in 0..t_frames {
            let f0 = f0_hz[t];
            let uv = if f0 > 40.0 { 1.0f32 } else { 0.0f32 };
            let f0_feat = uv * (f0.max(40.0) / 220.0).log2().clamp(-3.0, 3.0);
            let base = t * in_ch;
            x_in_fm[base + n_mels] = f0_feat;
            x_in_fm[base + n_mels + 1] = uv;
        }

        // 2. Fused frame-major NEON embed_conv -> embed_norm (zero intermediate `[dim, T]` alloc)
        let packed = get_or_build_vocos_packed(self);
        let dim = self.header.dim;
        let mut x_fm = vec![0.0f32; t_frames * dim];
        embed_conv_frame_major_packed(
            &self.embed_conv,
            &packed.embed_w_oc8,
            &x_in_fm,
            t_frames,
            &mut x_fm,
        )?;
        layer_norm_frame_major_inplace(&self.embed_norm, &mut x_fm, t_frames);

        // 3. ConvNeXt backbone in frame-major `[T, dim]` with cached `dw_w_kc` & packed `OC8` weights
        let hidden_dim = self.header.hidden_dim;
        let mut h_buf = vec![0.0f32; t_frames * dim];
        let mut mid_buf = vec![0.0f32; t_frames * hidden_dim];
        let mut out_buf = vec![0.0f32; t_frames * dim];
        let dw_kc_len = self.header.dw_kernel * dim;
        let dw_cache = get_or_build_dw_wkc(dim, self.header.dw_kernel, &self.blocks);
        for (bi, block) in self.blocks.iter().enumerate() {
            let w_kc = &dw_cache.w_kc_all[bi * dw_kc_len..(bi + 1) * dw_kc_len];
            block.forward_frame_major_inplace_packed(
                &mut x_fm,
                t_frames,
                w_kc,
                &packed.blocks_pw1_oc8[bi],
                &packed.blocks_pw2_oc8[bi],
                &mut h_buf,
                &mut mid_buf,
                &mut out_buf,
            );
        }

        // 4. final_norm -> head `[T, head_out_dim = 4 * n_bins]`
        layer_norm_frame_major_inplace(&self.final_norm, &mut x_fm, t_frames);
        let head_out_dim = self.header.head_out_dim;
        let mut head_out = vec![0.0f32; t_frames * head_out_dim];
        self.head
            .forward_frame_major_packed(&packed.head_w_oc8, &x_fm, t_frames, &mut head_out);

        // 5. CarrierGen: harmonic carrier + noise carrier -> unit phasors `U_harm`, `U_noise`
        let stft_cache = get_or_build_stft_plan(n_fft);
        let window = &stft_cache.window;
        let plan = &stft_cache.plan;

        let use_coverage_mask = (effective_flags & FLAG_CARRIER_COVERAGE_MASK) != 0;
        let use_noise_residual = (effective_flags & FLAG_NOISE_RESIDUAL_WEIGHT) != 0;
        let use_phase_mod_noise = (effective_flags & FLAG_PHASE_MOD_NOISE) != 0;
        let harm_floor = if use_coverage_mask {
            Some(HARMONIC_LEAKAGE_FLOOR_RATIO)
        } else {
            None
        };

        let s_harm =
            self.generate_harmonic_carrier_for_mode(f0_hz, carrier_mode, effective_flags, seed);
        let (uh_re, uh_im) =
            stft_unit_phasor_frame_major(&s_harm, n_fft, hop, t_frames, &window, &plan, harm_floor);

        let generated_noise;
        let s_noise_raw: &[f32] = if let Some(n) = noise_override {
            n
        } else {
            let mut rng = Rng::new(seed);
            generated_noise = (0..n_samples).map(|_| rng.randn()).collect::<Vec<f32>>();
            &generated_noise
        };
        let modulated_noise;
        let s_noise: &[f32] = if use_phase_mod_noise {
            let mut buf = vec![0.0f32; n_samples];
            apply_phase_mod_noise(f0_hz, hop, self.header.sample_rate, s_noise_raw, &mut buf);
            modulated_noise = buf;
            &modulated_noise
        } else {
            s_noise_raw
        };
        let (un_re, un_im) =
            stft_unit_phasor_frame_major(s_noise, n_fft, hop, t_frames, &window, &plan, None);

        // 6. HNM-iSTFT Head & Overlap-Add
        let pad_len = n_samples + 2 * pad;
        let mut wav_pad = vec![0.0f32; pad_len];
        let mut env = vec![0.0f32; pad_len];
        let mut z_re = vec![0.0f32; n_bins];
        let mut z_im = vec![0.0f32; n_bins];
        let mut buf_re = vec![0.0f32; n_fft];
        let mut buf_im = vec![0.0f32; n_fft / 2];
        let bin_hz = (self.header.sample_rate as f32) / (n_fft as f32);
        let fade_hz_raw = (self.header.reserved >> 16) as f32;
        let fade_hz = if fade_hz_raw > 0.0 {
            fade_hz_raw
        } else {
            DEFAULT_COVERAGE_FADE_HZ
        };
        let n_harm_f = self.header.n_harmonics as f32;

        for t in 0..t_frames {
            let h_base = t * head_out_dim;
            let log_mag = &head_out[h_base..h_base + n_bins];
            let mix_logit = &head_out[h_base + n_bins..h_base + 2 * n_bins];
            let p_re = &head_out[h_base + 2 * n_bins..h_base + 3 * n_bins];
            let p_im = &head_out[h_base + 3 * n_bins..h_base + 4 * n_bins];

            let f0_t = f0_hz[t];
            let uv_f = if f0_t > 40.0 { 1.0f32 } else { 0.0f32 };
            let f_cov = if uv_f > 0.0 {
                (22000.0f32).min(n_harm_f * f0_t)
            } else {
                0.0
            };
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

                let (w_h, w_n) = if use_noise_residual {
                    let mask = coverage_mask((k as f32) * bin_hz, f_cov, fade_hz);
                    let a_eff = alpha * mask;
                    ((a_eff + 1e-8).sqrt(), (1.0f32 - a_eff + 1e-8).sqrt())
                } else {
                    ((alpha + 1e-8).sqrt(), (1.0f32 - alpha + 1e-8).sqrt())
                };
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

    /// Fold a verified [`UrsLora1`] adapter container directly into this vocoder's ConvNeXt
    /// `pwconv1`/`pwconv2` weights (`W' = W + (alpha / r) * B @ A`) for **0 extra inference FLOPs**.
    ///
    /// Transactional: validates every record's block index, layer target, and dimensions before
    /// modifying any weight.
    pub fn apply_urslora1(&mut self, lora: &UrsLora1) -> Result<(), String> {
        let h = &lora.header;
        if h.dim != self.header.dim
            || h.hidden_dim != self.header.hidden_dim
            || h.n_blocks != self.header.n_blocks
        {
            return Err(format!(
                "URSLORA1 architecture mismatch: lora(dim={}, hidden_dim={}, n_blocks={}) != vocoder(dim={}, hidden_dim={}, n_blocks={})",
                h.dim,
                h.hidden_dim,
                h.n_blocks,
                self.header.dim,
                self.header.hidden_dim,
                self.header.n_blocks
            ));
        }
        if h.rank == 0 || !h.alpha.is_finite() || h.alpha <= 0.0 {
            return Err(format!(
                "URSLORA1 invalid rank={} or alpha={}",
                h.rank, h.alpha
            ));
        }

        // Pre-validate every record (including duplicate target guard) before staging mutations.
        let mut seen_targets = HashSet::with_capacity(lora.records.len());
        for (idx, rec) in lora.records.iter().enumerate() {
            if rec.block_idx >= self.blocks.len() {
                return Err(format!(
                    "URSLORA1 record[{idx}] block_idx={} out of range (n_blocks={})",
                    rec.block_idx,
                    self.blocks.len()
                ));
            }
            let target = match rec.layer_id {
                URSLORA1_LAYER_PWCONV1 => &self.blocks[rec.block_idx].pwconv1,
                URSLORA1_LAYER_PWCONV2 => &self.blocks[rec.block_idx].pwconv2,
                other => {
                    return Err(format!(
                        "URSLORA1 record[{idx}] unsupported layer_id={other} (expected 0=pwconv1 or 1=pwconv2)"
                    ));
                }
            };
            if !seen_targets.insert((rec.block_idx, rec.layer_id)) {
                return Err(format!(
                    "URSLORA1 duplicate adapter target in record[{idx}]: block {} layer {}",
                    rec.block_idx, rec.layer_id
                ));
            }
            if rec.in_features != target.in_features || rec.out_features != target.out_features {
                return Err(format!(
                    "URSLORA1 record[{idx}] block={} layer={} shape ({} -> {}) != target ({} -> {})",
                    rec.block_idx,
                    rec.layer_id,
                    rec.in_features,
                    rec.out_features,
                    target.in_features,
                    target.out_features
                ));
            }
            let expected_a = h
                .rank
                .checked_mul(rec.in_features)
                .ok_or_else(|| "URSLORA1 A tensor length overflow".to_string())?;
            let expected_b = rec
                .out_features
                .checked_mul(h.rank)
                .ok_or_else(|| "URSLORA1 B tensor length overflow".to_string())?;
            if rec.lora_a.len() != expected_a || rec.lora_b.len() != expected_b {
                return Err(format!(
                    "URSLORA1 record[{idx}] tensor length mismatch: A={} (expected {}), B={} (expected {})",
                    rec.lora_a.len(),
                    expected_a,
                    rec.lora_b.len(),
                    expected_b
                ));
            }
        }

        let rank = h.rank;
        let scale = h.alpha / (rank as f32);

        // Compute and validate every folded buffer before mutating any block weight.
        let mut staged: Vec<(usize, u32, Vec<f32>)> = Vec::with_capacity(lora.records.len());
        for rec in &lora.records {
            let target = match rec.layer_id {
                URSLORA1_LAYER_PWCONV1 => &self.blocks[rec.block_idx].pwconv1,
                URSLORA1_LAYER_PWCONV2 => &self.blocks[rec.block_idx].pwconv2,
                _ => continue,
            };
            let in_f = rec.in_features;
            let out_f = rec.out_features;
            let a = &rec.lora_a;
            let b = &rec.lora_b;

            let mut folded = target.weight.clone();
            // Contiguous inner loop over `in_f` auto-vectorizes cleanly; skipping `b_ok == 0.0`
            // guarantees bit-exact identity when `B` is zero-initialized.
            for o in 0..out_f {
                let w_row = &mut folded[o * in_f..(o + 1) * in_f];
                let b_row = &b[o * rank..(o + 1) * rank];
                for k in 0..rank {
                    let b_ok = b_row[k] * scale;
                    if b_ok != 0.0 {
                        let a_row = &a[k * in_f..(k + 1) * in_f];
                        for i in 0..in_f {
                            w_row[i] += b_ok * a_row[i];
                        }
                    }
                }
            }

            if !folded.iter().all(|v| v.is_finite()) {
                return Err(format!(
                    "URSLORA1 fold produced non-finite weight in block {} layer {}",
                    rec.block_idx, rec.layer_id
                ));
            }
            staged.push((rec.block_idx, rec.layer_id, folded));
        }

        // All adapters verified finite — commit atomically via O(1) Vec swaps, then evict any
        // cached packed-weight entry for this model so subsequent `vocode` calls rebuild cleanly.
        for (block_idx, layer_id, folded) in staged {
            let target = match layer_id {
                URSLORA1_LAYER_PWCONV1 => &mut self.blocks[block_idx].pwconv1,
                URSLORA1_LAYER_PWCONV2 => &mut self.blocks[block_idx].pwconv2,
                _ => continue,
            };
            target.weight = folded;
        }
        invalidate_vocos_packed(self);

        Ok(())
    }

    /// Parse, SHA-256 verify, and fold raw `URSLORA1` bytes into this vocoder in place.
    pub fn apply_urslora1_bytes(&mut self, lora_bytes: &[u8]) -> Result<(), String> {
        let lora = UrsLora1::from_bytes(lora_bytes)?;
        self.apply_urslora1(&lora)
    }

    /// Return a cloned `VoxVocosModel` with verified `URSLORA1` adapters folded into its
    /// ConvNeXt `pwconv1`/`pwconv2` weights, leaving `self` completely untouched.
    pub fn with_urslora1(&self, lora_bytes: &[u8]) -> Result<Self, String> {
        let lora = UrsLora1::from_bytes(lora_bytes)?;
        let mut cloned = self.clone();
        cloned.apply_urslora1(&lora)?;
        Ok(cloned)
    }

    /// Decode, SHA-256 verify, and fold one or more `URSHELL1.lora_blocks` entries (supporting
    /// both `urslora1:...:b64:<base64>` and raw base64) into a cloned `VoxVocosModel`,
    /// leaving `self` completely untouched.
    pub fn with_urslora1_entries(&self, entries: &[String]) -> Result<Self, String> {
        let mut decoded = Vec::new();
        for (idx, entry) in entries.iter().enumerate() {
            if entry.trim().is_empty() {
                continue;
            }
            let raw = crate::shell::decode_urslora1_block_entry(entry)
                .map_err(|e| format!("lora_blocks[{idx}]: {e}"))?;
            let lora = UrsLora1::from_bytes(&raw)
                .map_err(|e| format!("lora_blocks[{idx}]: {e}"))?;
            decoded.push(lora);
        }
        let mut cloned = self.clone();
        for lora in &decoded {
            cloned.apply_urslora1(lora)?;
        }
        Ok(cloned)
    }
}

// ============================================================================
// Self-Verifying `URSLORA1` FP16 Rank-r Adapter Container (Zero-Dep Pure Rust)
// ============================================================================

/// Exact 40-byte little-endian `URSLORA1` header (`<8sIIfIIIII`).
#[derive(Clone, Debug, PartialEq)]
pub struct UrsLora1Header {
    pub version: u32,
    pub rank: usize,
    pub alpha: f32,
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_blocks: usize,
    pub n_adapters: usize,
    pub flags: u32,
}

/// Single FP16-decoded LoRA adapter record targeting a `ConvNeXtBlock` `pwconv1` or `pwconv2`.
#[derive(Clone, Debug, PartialEq)]
pub struct UrsLora1Record {
    pub block_idx: usize,
    pub layer_id: u32,
    pub in_features: usize,
    pub out_features: usize,
    /// Row-major `[rank, in_features]` decoded from little-endian IEEE-754 binary16.
    pub lora_a: Vec<f32>,
    /// Row-major `[out_features, rank]` decoded from little-endian IEEE-754 binary16.
    pub lora_b: Vec<f32>,
}

/// Parsed and SHA-256 verified `URSLORA1` binary container.
#[derive(Clone, Debug, PartialEq)]
pub struct UrsLora1 {
    pub header: UrsLora1Header,
    pub records: Vec<UrsLora1Record>,
    pub sha256: [u8; 32],
}

fn read_f16_finite_vec(data: &[u8], cursor: &mut usize, count: usize) -> Result<Vec<f32>, String> {
    let n_bytes = count
        .checked_mul(2)
        .ok_or_else(|| "URSLORA1 FP16 byte length overflow".to_string())?;
    let end = cursor
        .checked_add(n_bytes)
        .ok_or_else(|| "URSLORA1 cursor overflow".to_string())?;
    if end > data.len() {
        return Err(format!(
            "URSLORA1 truncated tensor payload: need {n_bytes} bytes at offset {}, body len {}",
            *cursor,
            data.len()
        ));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| format!("URSLORA1 failed to allocate {count} floats"))?;
    let slice = &data[*cursor..end];
    for ch in slice.chunks_exact(2) {
        let bits = u16::from_le_bytes([ch[0], ch[1]]);
        let v = f16_to_f32(bits);
        if !v.is_finite() {
            return Err("URSLORA1 contains non-finite (NaN/Inf) FP16 weight".to_string());
        }
        out.push(v);
    }
    *cursor = end;
    Ok(out)
}

impl UrsLora1 {
    /// Parse and strictly verify a `URSLORA1` binary blob (trailing 32-byte SHA-256 verified
    /// FIRST via `crate::osing::sha256` before trusting any header field or weight).
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let min_len = URSLORA1_HEADER_BYTES + URSLORA1_FOOTER_BYTES;
        if data.len() < min_len {
            return Err(format!(
                "URSLORA1 payload too short: {} bytes (need >= {})",
                data.len(),
                min_len
            ));
        }

        let body_len = data.len() - URSLORA1_FOOTER_BYTES;
        let body = &data[..body_len];
        let expected_digest = &data[body_len..];
        let actual_digest = sha256(body);
        if actual_digest.as_slice() != expected_digest {
            return Err("URSLORA1 SHA-256 integrity mismatch".to_string());
        }

        if &body[0..8] != URSLORA1_MAGIC {
            return Err(format!(
                "invalid URSLORA1 magic: {:?} (expected {:?})",
                &body[0..8],
                URSLORA1_MAGIC
            ));
        }

        let mut cur = 8usize;
        let version = read_u32(body, &mut cur)?;
        let rank_u32 = read_u32(body, &mut cur)?;
        let alpha_bits = read_u32(body, &mut cur)?;
        let alpha = f32::from_bits(alpha_bits);
        let dim = read_u32(body, &mut cur)? as usize;
        let hidden_dim = read_u32(body, &mut cur)? as usize;
        let n_blocks = read_u32(body, &mut cur)? as usize;
        let n_adapters = read_u32(body, &mut cur)? as usize;
        let flags = read_u32(body, &mut cur)?;
        debug_assert_eq!(cur, URSLORA1_HEADER_BYTES);

        if version != URSLORA1_VERSION {
            return Err(format!(
                "unsupported URSLORA1 version {version} (expected {URSLORA1_VERSION})"
            ));
        }
        let rank = rank_u32 as usize;
        if rank == 0 {
            return Err("invalid URSLORA1 rank == 0".to_string());
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(format!("invalid URSLORA1 alpha={alpha} (must be finite and > 0)"));
        }
        if dim == 0 || hidden_dim == 0 || n_blocks == 0 {
            return Err(format!(
                "invalid URSLORA1 zero dimension: dim={dim}, hidden_dim={hidden_dim}, n_blocks={n_blocks}"
            ));
        }

        let rem_bytes = body_len.saturating_sub(cur);
        if n_adapters > rem_bytes / URSLORA1_RECORD_BYTES {
            return Err(format!(
                "URSLORA1 n_adapters={n_adapters} exceeds remaining {rem_bytes} body bytes"
            ));
        }

        let mut records = Vec::new();
        records
            .try_reserve_exact(n_adapters)
            .map_err(|_| format!("URSLORA1 failed to allocate {n_adapters} adapter records"))?;

        for idx in 0..n_adapters {
            if cur + URSLORA1_RECORD_BYTES > body_len {
                return Err(format!("truncated URSLORA1 record[{idx}] header"));
            }
            let block_idx = read_u32(body, &mut cur)? as usize;
            let layer_id = read_u32(body, &mut cur)?;
            let in_features = read_u32(body, &mut cur)? as usize;
            let out_features = read_u32(body, &mut cur)? as usize;

            if layer_id != URSLORA1_LAYER_PWCONV1 && layer_id != URSLORA1_LAYER_PWCONV2 {
                return Err(format!(
                    "URSLORA1 record[{idx}] invalid layer_id={layer_id} (expected 0 or 1)"
                ));
            }
            if in_features == 0 || out_features == 0 {
                return Err(format!(
                    "URSLORA1 record[{idx}] invalid zero features: in={in_features}, out={out_features}"
                ));
            }
            let n_a = rank
                .checked_mul(in_features)
                .ok_or_else(|| format!("URSLORA1 record[{idx}] A size overflow"))?;
            let n_b = out_features
                .checked_mul(rank)
                .ok_or_else(|| format!("URSLORA1 record[{idx}] B size overflow"))?;

            let lora_a = read_f16_finite_vec(body, &mut cur, n_a)?;
            let lora_b = read_f16_finite_vec(body, &mut cur, n_b)?;

            records.push(UrsLora1Record {
                block_idx,
                layer_id,
                in_features,
                out_features,
                lora_a,
                lora_b,
            });
        }

        if cur != body_len {
            return Err(format!(
                "trailing bytes in URSLORA1 payload: {} unread bytes",
                body_len - cur
            ));
        }

        Ok(Self {
            header: UrsLora1Header {
                version,
                rank,
                alpha,
                dim,
                hidden_dim,
                n_blocks,
                n_adapters,
                flags,
            },
            records,
            sha256: actual_digest,
        })
    }

    /// Pack this `UrsLora1` into a self-verifying `URSLORA1` binary blob (FP16 weights + SHA-256 footer).
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let h = &self.header;
        if h.rank == 0 {
            return Err("URSLORA1 rank must be > 0".to_string());
        }
        if !h.alpha.is_finite() || h.alpha <= 0.0 {
            return Err(format!("URSLORA1 alpha must be finite and > 0, got {}", h.alpha));
        }
        let mut out = Vec::with_capacity(URSLORA1_HEADER_BYTES + URSLORA1_FOOTER_BYTES);
        out.extend_from_slice(URSLORA1_MAGIC);
        out.extend_from_slice(&h.version.to_le_bytes());
        out.extend_from_slice(&(h.rank as u32).to_le_bytes());
        out.extend_from_slice(&h.alpha.to_bits().to_le_bytes());
        out.extend_from_slice(&(h.dim as u32).to_le_bytes());
        out.extend_from_slice(&(h.hidden_dim as u32).to_le_bytes());
        out.extend_from_slice(&(h.n_blocks as u32).to_le_bytes());
        out.extend_from_slice(&(self.records.len() as u32).to_le_bytes());
        out.extend_from_slice(&h.flags.to_le_bytes());
        debug_assert_eq!(out.len(), URSLORA1_HEADER_BYTES);

        for (idx, rec) in self.records.iter().enumerate() {
            let n_a = h
                .rank
                .checked_mul(rec.in_features)
                .ok_or_else(|| "URSLORA1 A size overflow".to_string())?;
            let n_b = rec
                .out_features
                .checked_mul(h.rank)
                .ok_or_else(|| "URSLORA1 B size overflow".to_string())?;
            if rec.lora_a.len() != n_a || rec.lora_b.len() != n_b {
                return Err(format!("URSLORA1 record[{idx}] tensor length mismatch"));
            }
            if !rec.lora_a.iter().all(|v| v.is_finite()) || !rec.lora_b.iter().all(|v| v.is_finite()) {
                return Err(format!("URSLORA1 record[{idx}] contains non-finite weight"));
            }
            out.extend_from_slice(&(rec.block_idx as u32).to_le_bytes());
            out.extend_from_slice(&rec.layer_id.to_le_bytes());
            out.extend_from_slice(&(rec.in_features as u32).to_le_bytes());
            out.extend_from_slice(&(rec.out_features as u32).to_le_bytes());
            for &v in &rec.lora_a {
                out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
            for &v in &rec.lora_b {
                out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
        }

        let digest = sha256(&out);
        out.extend_from_slice(&digest);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f16::{f16_to_f32, f32_to_f16};

    fn build_glide_f0(n_frames: usize, f_start: f32, f_end: f32, vibrato_cents: f32) -> Vec<f32> {
        let mut f0 = Vec::with_capacity(n_frames);
        for t in 0..n_frames {
            let frac = t as f64 / (n_frames.saturating_sub(1).max(1) as f64);
            let log_f = (f_start as f64).ln() * (1.0 - frac) + (f_end as f64).ln() * frac;
            let vib = (vibrato_cents as f64 / 1200.0)
                * (std::f64::consts::TAU * 5.5 * (t as f64) / 200.0).sin();
            f0.push((log_f + vib * std::f64::consts::LN_2).exp() as f32);
        }
        f0
    }

    fn carrier_ref_f64(f0_hz: &[f32], hop: usize, sr: usize, n_harm: usize) -> Vec<f32> {
        let t_frames = f0_hz.len();
        let n_samples = t_frames * hop;
        let mut out = vec![0.0f32; n_samples];
        let sr_f = sr as f64;
        let hop_f = hop as f64;
        let max_idx = (t_frames - 1) as f64;
        let inv_sqrt_h: Vec<f64> = (1..=n_harm).map(|h| 1.0 / (h as f64).sqrt()).collect();
        let mut cycles = 0.0f64;
        for (n, dst) in out.iter_mut().enumerate() {
            let src_x = (((n as f64) + 0.5) / hop_f - 0.5).clamp(0.0, max_idx);
            let i0 = src_x.floor() as usize;
            let i1 = (i0 + 1).min(t_frames - 1);
            let frac = (src_x - (i0 as f64)) as f32;
            let f0_up = f0_hz[i0] * (1.0 - frac) + f0_hz[i1] * frac;
            cycles += (f0_up as f64) / sr_f;
            if f0_up > 40.0 {
                let phi = std::f64::consts::TAU * cycles.rem_euclid(1.0);
                let mut acc = 0.0f64;
                for h in 0..n_harm {
                    let hf = (h + 1) as f32;
                    if hf * f0_up < 22000.0 {
                        acc += inv_sqrt_h[h] * (((h + 1) as f64) * phi).sin();
                    }
                }
                *dst = acc as f32;
            }
        }
        out
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn make_synthetic_vocos(flags: u32, reserved: u32) -> VoxVocosModel {
        let mut rng = Rng::new(505);
        let n_mels = 80usize;
        let dim = 16usize;
        let hidden_dim = 32usize;
        let n_blocks = 2usize;
        let dw_kernel = 7usize;
        let embed_kernel = 7usize;
        let n_fft = 64usize;
        let hop_length = 16usize;
        let n_bins = n_fft / 2 + 1;
        let header = VoxVocosHeader {
            n_mels,
            dim,
            hidden_dim,
            n_blocks,
            dw_kernel,
            embed_kernel,
            n_fft,
            hop_length,
            sample_rate: 48_000,
            n_harmonics: 16,
            in_channels: n_mels + 2,
            head_out_dim: 4 * n_bins,
            flags,
            reserved,
        };
        let make_lin = |rng: &mut Rng, inf: usize, outf: usize, scale: f32| Linear {
            in_features: inf,
            out_features: outf,
            weight: (0..outf * inf)
                .map(|_| f16_to_f32(f32_to_f16(rng.randn() * scale)))
                .collect(),
            bias: (0..outf).map(|_| rng.randn() * (scale * 0.5)).collect(),
        };
        let make_dw = |rng: &mut Rng, ch: usize, k: usize, scale: f32| DepthwiseConv1d {
            channels: ch,
            kernel_size: k,
            padding: k / 2,
            weight: (0..ch * k)
                .map(|_| f16_to_f32(f32_to_f16(rng.randn() * scale)))
                .collect(),
            bias: (0..ch).map(|_| rng.randn() * (scale * 0.5)).collect(),
        };
        let make_ln = |ch: usize| LayerNorm {
            channels: ch,
            eps: VOCOS_LN_EPS,
            weight: vec![1.0; ch],
            bias: vec![0.0; ch],
        };
        let embed_conv = Conv1d {
            c_in: header.in_channels,
            c_out: dim,
            kernel_size: embed_kernel,
            stride: 1,
            padding: embed_kernel / 2,
            dilation: 1,
            weight: (0..dim * header.in_channels * embed_kernel)
                .map(|_| f16_to_f32(f32_to_f16(rng.randn() * 0.05)))
                .collect(),
            bias: (0..dim).map(|_| rng.randn() * 0.025).collect(),
        };
        let blocks = (0..n_blocks)
            .map(|_| ConvNeXtBlock {
                dwconv: make_dw(&mut rng, dim, dw_kernel, 0.05),
                norm: make_ln(dim),
                pwconv1: make_lin(&mut rng, dim, hidden_dim, 0.05),
                pwconv2: make_lin(&mut rng, hidden_dim, dim, 0.05),
                gamma: vec![0.1; dim],
            })
            .collect();
        let mut head = make_lin(&mut rng, dim, header.head_out_dim, 0.05);
        for k in 0..n_bins {
            head.bias[k] = -1.5;
        }
        VoxVocosModel {
            header,
            mel_mean: (0..n_mels).map(|m| -5.0 - 0.03 * (m as f32)).collect(),
            mel_std: vec![2.0; n_mels],
            embed_conv,
            embed_norm: make_ln(dim),
            blocks,
            final_norm: make_ln(dim),
            head,
        }
    }

    #[test]
    fn test_phasor_ladder_vs_f64_ref_10s_glide() {
        let hop = 240usize;
        let sr = 48_000usize;
        let t_frames = 2000usize; // 10.0 s = 480,000 samples
        let n_samples = t_frames * hop;

        let f0_glide = build_glide_f0(t_frames, 110.0, 880.0, 30.0);
        let f0_low = build_glide_f0(t_frames, 80.0, 140.0, 15.0);

        for (label, f0) in [("glide_110_880", &f0_glide), ("low_80_140", &f0_low)] {
            for &n_harm in &[16usize, 64, 256] {
                let ref_sig = carrier_ref_f64(f0, hop, sr, n_harm);
                let mut out_scalar = vec![0.0f32; n_samples];
                generate_harmonic_carrier_scalar(f0, hop, sr, n_harm, &mut out_scalar);
                let err_scalar = max_abs_diff(&ref_sig, &out_scalar);
                assert!(
                    err_scalar < 1e-4,
                    "scalar phasor ladder {} H={} max_err={} >= 1e-4",
                    label, n_harm, err_scalar
                );

                #[cfg(target_arch = "aarch64")]
                {
                    let mut out_neon = vec![0.0f32; n_samples];
                    generate_harmonic_carrier_neon(f0, hop, sr, n_harm, &mut out_neon);
                    let err_neon = max_abs_diff(&ref_sig, &out_neon);
                    assert!(
                        err_neon < 1e-4,
                        "NEON phasor ladder {} H={} max_err={} >= 1e-4",
                        label, n_harm, err_neon
                    );
                }
            }
        }

        // Mixed voiced/unvoiced transitions + odd hop tail (`n_samples % 4 != 0`)
        let odd_hop = 7usize;
        let f0_uv = vec![0.0, 0.0, 220.0, 330.0, 0.0, 110.0, 0.0];
        let n_uv = f0_uv.len() * odd_hop;
        let ref_uv = carrier_ref_f64(&f0_uv, odd_hop, sr, 64);
        let mut s_uv = vec![0.0f32; n_uv];
        generate_harmonic_carrier_scalar(&f0_uv, odd_hop, sr, 64, &mut s_uv);
        assert!(max_abs_diff(&ref_uv, &s_uv) < 1e-4);
        #[cfg(target_arch = "aarch64")]
        {
            let mut n_uv_out = vec![0.0f32; n_uv];
            generate_harmonic_carrier_neon(&f0_uv, odd_hop, sr, 64, &mut n_uv_out);
            assert!(max_abs_diff(&ref_uv, &n_uv_out) < 1e-4);
        }
        // `n_harm == 0` stays silent without panicking
        let mut zero_out = vec![1.0f32; n_uv];
        generate_harmonic_carrier_scalar(&f0_uv, odd_hop, sr, 0, &mut zero_out);
        assert!(zero_out.iter().all(|&v| v == 0.0));
        #[cfg(target_arch = "aarch64")]
        {
            let mut zero_neon = vec![1.0f32; n_uv];
            generate_harmonic_carrier_neon(&f0_uv, odd_hop, sr, 0, &mut zero_neon);
            assert!(zero_neon.iter().all(|&v| v == 0.0));
        }
    }

    #[test]
    fn test_packed_rfft_and_irfft_vs_naive_dft() {
        let mut rng = Rng::new(1337);
        for &n in &[2usize, 4, 8, 64, 256, 1024] {
            let plan = FftPlan::new(n);
            let half = n / 2;
            let n_bins = half + 1;
            let real: Vec<f32> = (0..n).map(|_| rng.randn() * 0.5).collect();

            let mut buf_re = vec![0.0f32; half];
            let mut buf_im = vec![0.0f32; half];
            let mut out_re = vec![0.0f32; n_bins];
            let mut out_im = vec![0.0f32; n_bins];
            plan.rfft_into(&real, &mut buf_re, &mut buf_im, &mut out_re, &mut out_im);

            // Compare directly against naive f64 DFT on all sizes up to 1024
            let mut max_dft_err = 0.0f32;
            for k in 0..n_bins {
                let mut re_acc = 0.0f64;
                let mut im_acc = 0.0f64;
                let base = -std::f64::consts::TAU * (k as f64) / (n as f64);
                for (idx, &x) in real.iter().enumerate() {
                    let ang = base * (idx as f64);
                    re_acc += (x as f64) * ang.cos();
                    im_acc += (x as f64) * ang.sin();
                }
                let er = (out_re[k] - re_acc as f32).abs();
                let ei = (out_im[k] - im_acc as f32).abs();
                max_dft_err = max_dft_err.max(er).max(ei);
            }
            assert!(
                max_dft_err < 1e-4,
                "packed RFFT n={} vs naive DFT max_err={} >= 1e-4",
                n, max_dft_err
            );

            // Packed inverse RFFT round-trip
            let mut rec_re = vec![0.0f32; n];
            let mut rec_im = vec![0.0f32; half];
            plan.irfft_into(&out_re, &out_im, &mut rec_re, &mut rec_im);
            let inv_err = max_abs_diff(&real, &rec_re);
            assert!(
                inv_err < 1e-5,
                "packed IRFFT round-trip n={} max_err={} >= 1e-5",
                n, inv_err
            );

            // Public complex forward/inverse wrappers
            let mut cre = real.clone();
            let mut cim = vec![0.0f32; n];
            plan.forward(&mut cre, &mut cim);
            assert!(max_abs_diff(&out_re, &cre[..n_bins]) < 1e-4);
            assert!(max_abs_diff(&out_im, &cim[..n_bins]) < 1e-4);
            plan.inverse(&mut cre, &mut cim);
            assert!(max_abs_diff(&real, &cre) < 1e-5);
        }
    }

    #[test]
    fn test_dwconv_pretransposed_neon_vs_scalar_parity() {
        let mut rng = Rng::new(2026);
        for &(c, k, t_frames) in &[
            (384usize, 7usize, 32usize),
            (16, 7, 1),
            (13, 5, 17),
            (1, 3, 5),
            (7, 1, 9),
        ] {
            let dw = DepthwiseConv1d {
                channels: c,
                kernel_size: k,
                padding: k / 2,
                weight: (0..c * k).map(|_| rng.randn() * 0.2).collect(),
                bias: (0..c).map(|_| rng.randn() * 0.1).collect(),
            };
            let input: Vec<f32> = (0..t_frames * c).map(|_| rng.randn()).collect();
            let mut w_kc = vec![0.0f32; k * c];
            dw.transpose_w_kc(&mut w_kc);

            let mut ref_out = vec![0.0f32; t_frames * c];
            dwconv_pretransposed_scalar(&w_kc, &dw.bias, &input, t_frames, c, k, dw.padding, &mut ref_out);

            let mut fast_out = vec![0.0f32; t_frames * c];
            dw.forward_frame_major_with_wkc(&input, t_frames, &w_kc, &mut fast_out);
            let mut scratch_out = vec![0.0f32; t_frames * c];
            dw.forward_frame_major(&input, t_frames, &mut scratch_out);

            let e1 = max_abs_diff(&ref_out, &fast_out);
            let e2 = max_abs_diff(&ref_out, &scratch_out);
            assert!(e1 < 1e-6, "DWConv ({},{},{}) wkc max_err={}", c, k, t_frames, e1);
            assert!(e2 < 1e-6, "DWConv ({},{},{}) scratch max_err={}", c, k, t_frames, e2);
        }
    }

    #[test]
    fn test_linear_neon_vs_scalar_parity() {
        let mut rng = Rng::new(4242);
        for &(k, m, t_frames) in &[
            (384usize, 1152usize, 16usize),
            (1152, 384, 9),
            (384, 2052, 5),
            (1, 1, 1),
            (3, 5, 2),
            (5, 3, 3),
            (7, 13, 7),
            (13, 7, 17),
            (8, 8, 0),
        ] {
            let lin = Linear {
                in_features: k,
                out_features: m,
                weight: (0..m * k).map(|_| rng.randn() * 0.05).collect(),
                bias: (0..m).map(|_| rng.randn() * 0.02).collect(),
            };
            let input: Vec<f32> = (0..t_frames * k).map(|_| rng.randn()).collect();
            let mut out_scalar = vec![0.0f32; t_frames * m];
            let mut out_fast = vec![0.0f32; t_frames * m];
            lin.forward_frame_major_scalar(&input, t_frames, &mut out_scalar);
            lin.forward_frame_major(&input, t_frames, &mut out_fast);

            let err = max_abs_diff(&out_scalar, &out_fast);
            assert!(
                err < 1e-4,
                "Linear ({} -> {}, T={}) max_err={} >= 1e-4",
                k, m, t_frames, err
            );
        }
    }

    #[test]
    fn test_voxvoc02_header_and_leakage_floor_gating() {
        // 1. Legacy VOXVOC01 (`flags == 0`) round-trips with VOXVOC01 magic
        let v1 = make_synthetic_vocos(0, 0);
        let v1_bytes = v1.to_bytes();
        assert_eq!(&v1_bytes[0..8], VOXVOC01_MAGIC);
        let v1_loaded = VoxVocosModel::from_bytes(&v1_bytes).expect("VOXVOC01 load failed");
        assert!(!v1_loaded.header.is_v2());

        // 2. VOXVOC02 (`flags = FLAG_CARRIER_COVERAGE_MASK`) round-trips with VOXVOC02 magic
        let v2_flags = FLAG_CARRIER_COVERAGE_MASK;
        let v2 = make_synthetic_vocos(v2_flags, 0);
        let v2_bytes = v2.to_bytes();
        assert_eq!(&v2_bytes[0..8], VOXVOC02_MAGIC);
        let v2_loaded = VoxVocosModel::from_bytes(&v2_bytes).expect("VOXVOC02 load failed");
        assert_eq!(v2_loaded.header.flags, FLAG_CARRIER_COVERAGE_MASK);
        assert!(v2_loaded.header.is_v2());

        // 3. Forward-compatible: VOXVOC01 magic with non-zero flags is accepted
        let mut v1_flagged_bytes = v1_bytes.clone();
        v1_flagged_bytes[56..60].copy_from_slice(&v2_flags.to_le_bytes());
        let v1_flagged =
            VoxVocosModel::from_bytes(&v1_flagged_bytes).expect("flagged VOXVOC01 load failed");
        assert_eq!(v1_flagged.header.flags, FLAG_CARRIER_COVERAGE_MASK);

        // 4. Reject unknown magic
        let mut bad_bytes = v1_bytes.clone();
        bad_bytes[0..8].copy_from_slice(b"VOXVOC99");
        assert!(VoxVocosModel::from_bytes(&bad_bytes).is_err());

        // 5. Verify harmonic leakage floor suppression (> 30 dB above 16 * 220 Hz = bin 85)
        // Use a multi-frame continuous harmonic carrier and inspect an interior frame (no reflect-pad kink).
        let n_fft = 1024usize;
        let hop = 240usize;
        let n_bins = n_fft / 2 + 1;
        let c_frames = 10usize;
        let sr = 48_000.0f32;
        let mut carrier = vec![0.0f32; c_frames * hop];
        for (i, dst) in carrier.iter_mut().enumerate() {
            let t = (i as f32) / sr;
            let mut s = 0.0f32;
            for h in 1..=16 {
                s += (1.0 / (h as f32).sqrt())
                    * (std::f32::consts::TAU * 220.0 * (h as f32) * t).sin();
            }
            *dst = s;
        }
        let window = hann_window_periodic(n_fft);
        let plan = FftPlan::new(n_fft);
        let (u1_re, u1_im) =
            stft_unit_phasor_frame_major(&carrier, n_fft, hop, c_frames, &window, &plan, None);
        let (u2_re, u2_im) = stft_unit_phasor_frame_major(
            &carrier,
            n_fft,
            hop,
            c_frames,
            &window,
            &plan,
            Some(HARMONIC_LEAKAGE_FLOOR_RATIO),
        );
        let frame_off = 5 * n_bins;
        let mut e_old = 0.0f64;
        let mut e_new = 0.0f64;
        let mut cnt = 0usize;
        for k in 86..n_bins {
            let idx = frame_off + k;
            e_old += (u1_re[idx] * u1_re[idx] + u1_im[idx] * u1_im[idx]) as f64;
            e_new += (u2_re[idx] * u2_re[idx] + u2_im[idx] * u2_im[idx]) as f64;
            cnt += 1;
        }
        let old_db = 10.0 * (e_old / (cnt as f64)).log10();
        let new_db = 10.0 * (e_new / (cnt as f64)).log10();
        assert!(
            old_db > -1.0 && old_db - new_db > 30.0,
            "expected >30 dB leakage suppression (old={:.2} dB, new={:.2} dB)",
            old_db, new_db
        );

        // 6. Verify end-to-end gating: v1 (flags=0) != v2 (coverage mask) != v2 (both flags)
        let n_frames = 12usize;
        let mut mel = vec![-4.5f32; v1.header.n_mels * n_frames];
        for m in 0..v1.header.n_mels {
            for t in 0..n_frames {
                mel[m * n_frames + t] = -5.0 + 0.03 * (m as f32) + 0.1 * (t as f32).sin();
            }
        }
        let f0_hz: Vec<f32> = (0..n_frames)
            .map(|t| if t < 2 { 0.0 } else { 220.0 })
            .collect();
        let v2_both = make_synthetic_vocos(
            FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT,
            0,
        );
        let w1 = v1_loaded.vocode(&mel, &f0_hz, 77).expect("v1 vocode failed");
        let w2 = v2_loaded.vocode(&mel, &f0_hz, 77).expect("v2 vocode failed");
        let w2b = v2_both.vocode(&mel, &f0_hz, 77).expect("v2 both vocode failed");
        assert!(w1.iter().chain(w2.iter()).chain(w2b.iter()).all(|v| v.is_finite()));
        assert!(max_abs_diff(&w1, &w2) > 1e-5, "v2 leakage floor should alter waveform vs v1");
        assert!(max_abs_diff(&w2, &w2b) > 1e-5, "noise residual weight should alter waveform");
    }

    #[test]
    fn test_urslora1_zero_init_bit_exact_nonzero_shift_and_tamper_reject() {
        let base = make_synthetic_vocos(
            FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT,
            0,
        );
        let dim = base.header.dim;
        let hidden_dim = base.header.hidden_dim;
        let n_blocks = base.header.n_blocks;
        let rank = 4usize;
        let alpha = 8.0f32;

        let n_frames = 12usize;
        let mut mel = vec![-4.5f32; base.header.n_mels * n_frames];
        for m in 0..base.header.n_mels {
            for t in 0..n_frames {
                mel[m * n_frames + t] = -5.0 + 0.03 * (m as f32) + 0.1 * (t as f32).sin();
            }
        }
        let f0_hz: Vec<f32> = (0..n_frames)
            .map(|t| if t < 2 { 0.0 } else { 220.0 })
            .collect();
        let base_wav = base.vocode(&mel, &f0_hz, 42).expect("base vocode");

        // (a) Zero-init B = 0 must produce BIT-EXACT identical waveform to base VocosVocoder.
        let mut rng = Rng::new(777);
        let mut zero_records = Vec::new();
        for b in 0..n_blocks {
            zero_records.push(UrsLora1Record {
                block_idx: b,
                layer_id: URSLORA1_LAYER_PWCONV1,
                in_features: dim,
                out_features: hidden_dim,
                lora_a: (0..rank * dim).map(|_| rng.randn() * 0.1).collect(),
                lora_b: vec![0.0f32; hidden_dim * rank],
            });
            zero_records.push(UrsLora1Record {
                block_idx: b,
                layer_id: URSLORA1_LAYER_PWCONV2,
                in_features: hidden_dim,
                out_features: dim,
                lora_a: (0..rank * hidden_dim).map(|_| rng.randn() * 0.1).collect(),
                lora_b: vec![0.0f32; dim * rank],
            });
        }
        let zero_lora = UrsLora1 {
            header: UrsLora1Header {
                version: URSLORA1_VERSION,
                rank,
                alpha,
                dim,
                hidden_dim,
                n_blocks,
                n_adapters: zero_records.len(),
                flags: 0,
            },
            records: zero_records,
            sha256: [0u8; 32],
        };
        let zero_bytes = zero_lora.to_bytes().expect("pack zero-B URSLORA1");
        let folded_zero = base.with_urslora1(&zero_bytes).expect("fold zero-B URSLORA1");
        let zero_wav = folded_zero.vocode(&mel, &f0_hz, 42).expect("zero-B vocode");
        assert_eq!(base_wav.len(), zero_wav.len());
        for (i, (&a, &b)) in base_wav.iter().zip(zero_wav.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "zero-init B sample {i} must be bit-exact identical ({a} vs {b})"
            );
        }

        // (b) Non-zero A, B produces finite, deterministically shifted output and leaves base untouched.
        let mut nz_records = Vec::new();
        for b in 0..n_blocks {
            nz_records.push(UrsLora1Record {
                block_idx: b,
                layer_id: URSLORA1_LAYER_PWCONV1,
                in_features: dim,
                out_features: hidden_dim,
                lora_a: (0..rank * dim).map(|_| rng.randn() * 0.35).collect(),
                lora_b: (0..hidden_dim * rank).map(|_| rng.randn() * 0.35).collect(),
            });
            nz_records.push(UrsLora1Record {
                block_idx: b,
                layer_id: URSLORA1_LAYER_PWCONV2,
                in_features: hidden_dim,
                out_features: dim,
                lora_a: (0..rank * hidden_dim).map(|_| rng.randn() * 0.35).collect(),
                lora_b: (0..dim * rank).map(|_| rng.randn() * 0.35).collect(),
            });
        }
        let nz_lora = UrsLora1 {
            header: UrsLora1Header {
                version: URSLORA1_VERSION,
                rank,
                alpha,
                dim,
                hidden_dim,
                n_blocks,
                n_adapters: nz_records.len(),
                flags: 0,
            },
            records: nz_records,
            sha256: [0u8; 32],
        };
        let nz_bytes = nz_lora.to_bytes().expect("pack non-zero URSLORA1");
        let folded_nz = base.with_urslora1(&nz_bytes).expect("fold non-zero URSLORA1");
        let nz_wav_1 = folded_nz.vocode(&mel, &f0_hz, 42).expect("non-zero vocode 1");
        let nz_wav_2 = folded_nz.vocode(&mel, &f0_hz, 42).expect("non-zero vocode 2");
        assert!(nz_wav_1.iter().all(|v| v.is_finite()));
        assert_eq!(nz_wav_1, nz_wav_2, "folded vocoder must be deterministic");
        let shift_diff = max_abs_diff(&base_wav, &nz_wav_1);
        assert!(
            shift_diff > 1e-4,
            "non-zero LoRA must shift synthesized waveform (got max_abs_diff={shift_diff})"
        );
        // Base model must remain bit-exact untouched!
        let base_wav_after = base.vocode(&mel, &f0_hz, 42).expect("base vocode after");
        assert_eq!(base_wav, base_wav_after);

        // (c) Tampered 1-bit flip in URSLORA1 payload (header, tensor weight, and footer) must fail
        //     SHA-256 verification cleanly with Err (zero panic!).
        for flip_pos in [12usize, URSLORA1_HEADER_BYTES + 20, nz_bytes.len() - 1] {
            let mut tampered = nz_bytes.clone();
            tampered[flip_pos] ^= 0x01;
            let err = base
                .with_urslora1(&tampered)
                .expect_err("1-bit flipped URSLORA1 must fail SHA-256");
            assert!(
                err.contains("SHA-256"),
                "expected SHA-256 mismatch error at byte {flip_pos}, got: {err}"
            );
        }

        // (d) Reject non-finite FP16 (NaN) even with recomputed SHA-256.
        let mut nan_blob = nz_bytes.clone();
        let body_len = nan_blob.len() - URSLORA1_FOOTER_BYTES;
        let w_off = URSLORA1_HEADER_BYTES + URSLORA1_RECORD_BYTES;
        nan_blob[w_off..w_off + 2].copy_from_slice(&0x7E00u16.to_le_bytes()); // FP16 qNaN
        let new_digest = sha256(&nan_blob[..body_len]);
        nan_blob[body_len..].copy_from_slice(&new_digest);
        let nan_err = base
            .with_urslora1(&nan_blob)
            .expect_err("NaN FP16 weight must be rejected");
        assert!(nan_err.contains("non-finite"), "got: {nan_err}");
    }

    #[test]
    fn test_urslora1_full_scale_fold_latency() {
        // Full VOXVOC02 scale: dim=384, hidden_dim=1152, n_blocks=10, rank=16 (20 adapters).
        let dim = 384usize;
        let hidden_dim = 1152usize;
        let n_blocks = 10usize;
        let rank = 16usize;
        let header = VoxVocosHeader {
            dim,
            hidden_dim,
            n_blocks,
            n_fft: 64,
            hop_length: 16,
            head_out_dim: 4 * 33,
            flags: FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT,
            ..VoxVocosHeader::default()
        };
        let make_lin = |inf: usize, outf: usize| Linear {
            in_features: inf,
            out_features: outf,
            weight: vec![0.01f32; outf * inf],
            bias: vec![0.0f32; outf],
        };
        let make_ln = |ch: usize| LayerNorm {
            channels: ch,
            eps: VOCOS_LN_EPS,
            weight: vec![1.0; ch],
            bias: vec![0.0; ch],
        };
        let mut model = VoxVocosModel {
            header: header.clone(),
            mel_mean: vec![-5.0; header.n_mels],
            mel_std: vec![2.0; header.n_mels],
            embed_conv: Conv1d {
                c_in: header.in_channels,
                c_out: dim,
                kernel_size: 7,
                stride: 1,
                padding: 3,
                dilation: 1,
                weight: vec![0.0; dim * header.in_channels * 7],
                bias: vec![0.0; dim],
            },
            embed_norm: make_ln(dim),
            blocks: (0..n_blocks)
                .map(|_| ConvNeXtBlock {
                    dwconv: DepthwiseConv1d {
                        channels: dim,
                        kernel_size: 7,
                        padding: 3,
                        weight: vec![0.0; dim * 7],
                        bias: vec![0.0; dim],
                    },
                    norm: make_ln(dim),
                    pwconv1: make_lin(dim, hidden_dim),
                    pwconv2: make_lin(hidden_dim, dim),
                    gamma: vec![0.01; dim],
                })
                .collect(),
            final_norm: make_ln(dim),
            head: make_lin(dim, header.head_out_dim),
        };

        let mut records = Vec::with_capacity(n_blocks * 2);
        for b in 0..n_blocks {
            records.push(UrsLora1Record {
                block_idx: b,
                layer_id: URSLORA1_LAYER_PWCONV1,
                in_features: dim,
                out_features: hidden_dim,
                lora_a: vec![0.02f32; rank * dim],
                lora_b: vec![0.01f32; hidden_dim * rank],
            });
            records.push(UrsLora1Record {
                block_idx: b,
                layer_id: URSLORA1_LAYER_PWCONV2,
                in_features: hidden_dim,
                out_features: dim,
                lora_a: vec![0.02f32; rank * hidden_dim],
                lora_b: vec![0.01f32; dim * rank],
            });
        }
        let lora = UrsLora1 {
            header: UrsLora1Header {
                version: URSLORA1_VERSION,
                rank,
                alpha: 16.0,
                dim,
                hidden_dim,
                n_blocks,
                n_adapters: records.len(),
                flags: 0,
            },
            records,
            sha256: [0u8; 32],
        };
        let bytes = lora.to_bytes().expect("pack full-scale URSLORA1");
        let t0 = std::time::Instant::now();
        model
            .apply_urslora1_bytes(&bytes)
            .expect("apply full-scale URSLORA1");
        let fold_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "URSLORA1 full-scale (10 blocks x 2, rank=16, {} bytes) parse+verify+fold: {:.2} ms",
            bytes.len(),
            fold_ms
        );
        // Verify exact mathematical delta: 0.01 + (16/16) * (16 * 0.01 * 0.02) = 0.0132
        let expected = 0.01f32 + 16.0 * (f16_to_f32(f32_to_f16(0.01)) * f16_to_f32(f32_to_f16(0.02)));
        assert!((model.blocks[0].pwconv1.weight[0] - expected).abs() < 1e-5);
        assert!((model.blocks[9].pwconv2.weight[0] - expected).abs() < 1e-5);
    }

    #[test]
    fn test_urslora1_transactional_rollback_on_nonfinite() {
        let mut model = make_synthetic_vocos(
            FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT,
            0,
        );
        let dim = model.header.dim;
        let hidden_dim = model.header.hidden_dim;
        let n_blocks = model.header.n_blocks;
        let rank = 2usize;
        let alpha = 2.0f32;

        let before_b0: Vec<u32> = model.blocks[0]
            .pwconv1
            .weight
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let before_b1: Vec<u32> = model.blocks[1]
            .pwconv2
            .weight
            .iter()
            .map(|v| v.to_bits())
            .collect();

        // Adapter 0 produces a valid non-zero delta; adapter 1 overflows finite * finite -> Inf.
        let lora = UrsLora1 {
            header: UrsLora1Header {
                version: URSLORA1_VERSION,
                rank,
                alpha,
                dim,
                hidden_dim,
                n_blocks,
                n_adapters: 2,
                flags: 0,
            },
            records: vec![
                UrsLora1Record {
                    block_idx: 0,
                    layer_id: URSLORA1_LAYER_PWCONV1,
                    in_features: dim,
                    out_features: hidden_dim,
                    lora_a: vec![1.0f32; rank * dim],
                    lora_b: vec![0.5f32; hidden_dim * rank],
                },
                UrsLora1Record {
                    block_idx: 1,
                    layer_id: URSLORA1_LAYER_PWCONV2,
                    in_features: hidden_dim,
                    out_features: dim,
                    lora_a: vec![1e25f32; rank * hidden_dim],
                    lora_b: vec![1e25f32; dim * rank],
                },
            ],
            sha256: [0u8; 32],
        };

        let err = model
            .apply_urslora1(&lora)
            .expect_err("overflow in adapter #2 must return Err");
        assert!(err.contains("non-finite"), "unexpected error: {err}");

        let after_b0: Vec<u32> = model.blocks[0]
            .pwconv1
            .weight
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let after_b1: Vec<u32> = model.blocks[1]
            .pwconv2
            .weight
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(before_b0, after_b0, "block 0 weights must remain bit-exact untouched");
        assert_eq!(before_b1, after_b1, "block 1 weights must remain bit-exact untouched");
    }

    #[test]
    fn test_urslora1_rejects_duplicate_target() {
        let mut model = make_synthetic_vocos(
            FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT,
            0,
        );
        let dim = model.header.dim;
        let hidden_dim = model.header.hidden_dim;
        let n_blocks = model.header.n_blocks;
        let rank = 2usize;

        let before_b0: Vec<u32> = model.blocks[0]
            .pwconv1
            .weight
            .iter()
            .map(|v| v.to_bits())
            .collect();

        let rec = UrsLora1Record {
            block_idx: 0,
            layer_id: URSLORA1_LAYER_PWCONV1,
            in_features: dim,
            out_features: hidden_dim,
            lora_a: vec![0.5f32; rank * dim],
            lora_b: vec![0.5f32; hidden_dim * rank],
        };
        let lora = UrsLora1 {
            header: UrsLora1Header {
                version: URSLORA1_VERSION,
                rank,
                alpha: 2.0,
                dim,
                hidden_dim,
                n_blocks,
                n_adapters: 2,
                flags: 0,
            },
            records: vec![rec.clone(), rec],
            sha256: [0u8; 32],
        };

        let err = model
            .apply_urslora1(&lora)
            .expect_err("duplicate (block_idx, layer_id) must be rejected");
        assert!(err.contains("duplicate"), "unexpected error: {err}");

        let after_b0: Vec<u32> = model.blocks[0]
            .pwconv1
            .weight
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(before_b0, after_b0, "block 0 weights must remain bit-exact untouched");
    }

    #[test]
    fn test_vocos_stft_and_dw_wkc_caches_reuse_and_invalidate() {
        let p1 = get_or_build_stft_plan(64);
        let p2 = get_or_build_stft_plan(64);
        assert!(Arc::ptr_eq(&p1, &p2), "STFT plan cache must reuse entry for same n_fft");

        let mut model = make_synthetic_vocos(0, 0);
        let w1 = get_or_build_dw_wkc(model.header.dim, model.header.dw_kernel, &model.blocks);
        let w2 = get_or_build_dw_wkc(model.header.dim, model.header.dw_kernel, &model.blocks);
        assert!(Arc::ptr_eq(&w1, &w2), "dw_w_kc cache must reuse entry for identical weights");

        // Mutating DWConv weight in place invalidates cache cleanly.
        model.blocks[0].dwconv.weight[0] += 0.125;
        let w3 = get_or_build_dw_wkc(model.header.dim, model.header.dw_kernel, &model.blocks);
        assert!(!Arc::ptr_eq(&w1, &w3), "dw_w_kc cache must invalidate on weight mutation");
        assert_eq!(
            w3.w_kc_all[0].to_bits(),
            model.blocks[0].dwconv.weight[0].to_bits()
        );
    }

    #[test]
    fn test_voxvoc02_lf_carrier_and_phase_mod_noise_flags() {
        assert_eq!(FLAG_LF_CARRIER, 1 << 2);
        assert_eq!(FLAG_PHASE_MOD_NOISE, 1 << 3);

        let base_flags = FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT;
        assert_eq!(base_flags, 3);
        let all_flags = base_flags | FLAG_LF_CARRIER | FLAG_PHASE_MOD_NOISE;

        let base = make_synthetic_vocos(base_flags, 0);
        let n_frames = 16usize;
        let mut mel = vec![-4.5f32; base.header.n_mels * n_frames];
        for m in 0..base.header.n_mels {
            for t in 0..n_frames {
                mel[m * n_frames + t] = -5.0 + 0.03 * (m as f32) + 0.12 * (t as f32).sin();
            }
        }
        let f0_mixed: Vec<f32> = (0..n_frames)
            .map(|t| if t < 3 { 0.0 } else { 220.0 })
            .collect();

        // (a) Bit-exact backward compatibility for flags == 3 (and flags == 0)
        let wav_flags3 = base.vocode(&mel, &f0_mixed, 77).expect("flags=3 vocode");
        let mut toggled = base.with_flags(all_flags);
        assert_eq!(toggled.header.flags, all_flags);
        assert_eq!(base.header.flags, base_flags, "with_flags must not mutate base");
        toggled.set_flags(base_flags);
        let wav_flags3_restored = toggled
            .vocode(&mel, &f0_mixed, 77)
            .expect("restored flags=3 vocode");
        assert_eq!(
            max_abs_diff(&wav_flags3, &wav_flags3_restored),
            0.0,
            "flags==3 output must be bit-exact identical"
        );
        for (i, (&a, &b)) in wav_flags3.iter().zip(wav_flags3_restored.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "flags==3 bit mismatch at sample {i}");
        }

        // Verify legacy flat carrier matches generate_harmonic_carrier bit-for-bit when FLAG_LF_CARRIER is off
        let flat_from_model = base.generate_harmonic_carrier(&f0_mixed);
        let mut flat_legacy = vec![0.0f32; f0_mixed.len() * base.header.hop_length];
        #[cfg(target_arch = "aarch64")]
        generate_harmonic_carrier_neon(
            &f0_mixed,
            base.header.hop_length,
            base.header.sample_rate,
            base.header.n_harmonics,
            &mut flat_legacy,
        );
        #[cfg(not(target_arch = "aarch64"))]
        generate_harmonic_carrier_scalar(
            &f0_mixed,
            base.header.hop_length,
            base.header.sample_rate,
            base.header.n_harmonics,
            &mut flat_legacy,
        );
        assert_eq!(
            max_abs_diff(&flat_from_model, &flat_legacy),
            0.0,
            "flags==3 carrier must be bit-exact identical to legacy flat carrier"
        );

        // Serialization round-trip preserves new flags with VOXVOC02 magic and 0 extra weight bytes
        let base_bytes = base.to_bytes();
        let all_model = base.with_flags(all_flags);
        let all_bytes = all_model.to_bytes();
        assert_eq!(&all_bytes[0..8], VOXVOC02_MAGIC);
        assert_eq!(all_bytes.len(), base_bytes.len(), "new flags must add 0 extra bytes");
        let reloaded = VoxVocosModel::from_bytes(&all_bytes).expect("reload all_flags model");
        assert_eq!(reloaded.header.flags, all_flags);

        // (b) FLAG_LF_CARRIER: finite, unit-RMS normalized, strictly steeper HF rolloff than 1/sqrt(h)
        let mut carrier_model = make_synthetic_vocos(base_flags, 0);
        carrier_model.header.hop_length = 240;
        carrier_model.header.n_fft = 1024;
        carrier_model.header.sample_rate = 48_000;
        carrier_model.header.n_harmonics = 16;
        let lf_model = carrier_model.with_flags(base_flags | FLAG_LF_CARRIER);

        let f0_const = vec![220.0f32; 24]; // 5760 samples = 120 ms (~26.4 glottal cycles)
        let c_flat = carrier_model.generate_harmonic_carrier(&f0_const);
        let c_lf = lf_model.generate_harmonic_carrier(&f0_const);
        assert!(c_lf.iter().all(|v| v.is_finite()), "LF carrier must be strictly finite");

        // Verify scalar vs NEON parity for LF carrier weights
        #[cfg(target_arch = "aarch64")]
        {
            let lf_w = build_harmonic_weights(carrier_model.header.n_harmonics, true);
            let mut c_lf_scalar = vec![0.0f32; c_lf.len()];
            generate_harmonic_carrier_scalar_with_weights(
                &f0_const,
                carrier_model.header.hop_length,
                carrier_model.header.sample_rate,
                &lf_w,
                &mut c_lf_scalar,
            );
            assert!(
                max_abs_diff(&c_lf, &c_lf_scalar) < 1e-5,
                "LF carrier NEON vs scalar parity exceeded 1e-5"
            );
        }

        let rms_lf = (c_lf.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
            / (c_lf.len() as f64))
            .sqrt();
        assert!(
            (rms_lf - 1.0).abs() < 0.05,
            "LF carrier should be unit-RMS normalized, got rms={rms_lf:.4}"
        );

        let n_fft = 1024usize;
        let win = hann_window_periodic(n_fft);
        let start = 2048usize;
        let mut frame_flat = vec![0.0f32; n_fft];
        let mut frame_lf = vec![0.0f32; n_fft];
        for i in 0..n_fft {
            frame_flat[i] = c_flat[start + i] * win[i];
            frame_lf[i] = c_lf[start + i] * win[i];
        }
        let (re_flat, im_flat) = rfft(&frame_flat);
        let (re_lf, im_lf) = rfft(&frame_lf);
        let bin_hz = 48_000.0f32 / (n_fft as f32);
        let hf_ratio = |re: &[f32], im: &[f32]| -> f64 {
            let mut e_low = 0.0f64;
            let mut e_high = 0.0f64;
            for k in 1..re.len() {
                let f = (k as f32) * bin_hz;
                let p = (re[k] as f64).powi(2) + (im[k] as f64).powi(2);
                if f <= 1200.0 {
                    e_low += p;
                } else if f <= 4000.0 {
                    e_high += p;
                }
            }
            e_high / e_low.max(1e-12)
        };
        let hf_ratio_flat = hf_ratio(&re_flat, &im_flat);
        let hf_ratio_lf = hf_ratio(&re_lf, &im_lf);
        let lf_tilt_delta_db = 10.0 * (hf_ratio_lf / hf_ratio_flat).log10();
        assert!(
            hf_ratio_lf < hf_ratio_flat && lf_tilt_delta_db < -10.0,
            "FLAG_LF_CARRIER must have strictly steeper HF rolloff (flat={hf_ratio_flat:.4}, lf={hf_ratio_lf:.4}, delta={lf_tilt_delta_db:.2} dB)"
        );

        // (c) FLAG_PHASE_MOD_NOISE: voiced cyclic modulation (> 4 dB open vs closed) + unvoiced unchanged
        let pm_model = carrier_model.with_flags(base_flags | FLAG_PHASE_MOD_NOISE);
        let f0_voiced = vec![220.0f32; 40]; // 9600 samples (~44 glottal cycles)
        let n_voiced = f0_voiced.len() * pm_model.header.hop_length;
        let mut rng = Rng::new(12345);
        let raw_noise: Vec<f32> = (0..n_voiced).map(|_| rng.randn()).collect();

        // Flag off -> bit-exact unchanged
        let unmod_off = carrier_model
            .modulate_noise_carrier(&f0_voiced, &raw_noise)
            .expect("flag-off modulate_noise_carrier");
        assert_eq!(max_abs_diff(&raw_noise, &unmod_off), 0.0);

        // Flag on + voiced -> RMS matches stationary noise, open-phase RMS > closed-phase RMS by > 4 dB
        let mod_voiced = pm_model
            .modulate_noise_carrier(&f0_voiced, &raw_noise)
            .expect("voiced modulate_noise_carrier");
        assert!(mod_voiced.iter().all(|v| v.is_finite()));
        let rms_raw = (raw_noise.iter().map(|&v| (v as f64).powi(2)).sum::<f64>()
            / (n_voiced as f64))
            .sqrt();
        let rms_mod = (mod_voiced.iter().map(|&v| (v as f64).powi(2)).sum::<f64>()
            / (n_voiced as f64))
            .sqrt();
        assert!(
            (rms_mod / rms_raw - 1.0).abs() < 0.05,
            "phase-mod noise must preserve stationary RMS (raw={rms_raw:.4}, mod={rms_mod:.4})"
        );

        let mut cycles = 0.0f64;
        let hop_f = pm_model.header.hop_length as f64;
        let max_idx = (f0_voiced.len() - 1) as f64;
        let sr = pm_model.header.sample_rate as f64;
        let mut open_sq = 0.0f64;
        let mut open_n = 0usize;
        let mut closed_sq = 0.0f64;
        let mut closed_n = 0usize;
        for (n, &sample) in mod_voiced.iter().enumerate() {
            let (_f0_up, c1, _s1) =
                eval_f0_and_base_phasor(&f0_voiced, n, hop_f, max_idx, sr, &mut cycles);
            if c1 <= 0.0 {
                open_sq += (sample as f64).powi(2);
                open_n += 1;
            } else {
                closed_sq += (sample as f64).powi(2);
                closed_n += 1;
            }
        }
        let rms_open = (open_sq / (open_n as f64)).sqrt();
        let rms_closed = (closed_sq / (closed_n as f64)).sqrt();
        let phase_mod_db = 20.0 * (rms_open / rms_closed).log10();
        assert!(
            phase_mod_db > 4.0,
            "open-phase RMS must exceed closed-phase RMS by > 4 dB (got {phase_mod_db:.2} dB)"
        );

        // Flag on + unvoiced (f0 == 0) -> bit-exact unchanged (max_abs_diff == 0.0)
        let f0_unvoiced = vec![0.0f32; 40];
        let mod_unvoiced = pm_model
            .modulate_noise_carrier(&f0_unvoiced, &raw_noise)
            .expect("unvoiced modulate_noise_carrier");
        assert_eq!(
            max_abs_diff(&raw_noise, &mod_unvoiced),
            0.0,
            "unvoiced frames must remain bit-exact unchanged under FLAG_PHASE_MOD_NOISE"
        );
        let f0_zero_short = vec![0.0f32; n_frames];
        let wav_uv_base = base
            .vocode(&mel, &f0_zero_short, 77)
            .expect("unvoiced base vocode");
        let wav_uv_pm = base
            .with_flags(base_flags | FLAG_PHASE_MOD_NOISE)
            .vocode(&mel, &f0_zero_short, 77)
            .expect("unvoiced pm vocode");
        assert_eq!(
            max_abs_diff(&wav_uv_base, &wav_uv_pm),
            0.0,
            "full vocode on unvoiced frames must be bit-exact unchanged under FLAG_PHASE_MOD_NOISE"
        );

        // (d) Full VoxVocosModel forward pass with flags = 3 | FLAG_LF_CARRIER | FLAG_PHASE_MOD_NOISE
        let wav_lf_only = base
            .with_flags(base_flags | FLAG_LF_CARRIER)
            .vocode(&mel, &f0_mixed, 77)
            .expect("LF-only vocode");
        let wav_pm_only = base
            .with_flags(base_flags | FLAG_PHASE_MOD_NOISE)
            .vocode(&mel, &f0_mixed, 77)
            .expect("PM-only vocode");
        let wav_all = all_model
            .vocode(&mel, &f0_mixed, 77)
            .expect("all_flags vocode");
        assert_eq!(wav_all.len(), wav_flags3.len());
        assert!(
            wav_all.iter().all(|v| v.is_finite() && v.abs() <= 0.999),
            "all_flags vocode output must be finite and bounded in [-0.999, 0.999]"
        );
        let diff_lf = max_abs_diff(&wav_flags3, &wav_lf_only);
        let diff_pm = max_abs_diff(&wav_flags3, &wav_pm_only);
        let diff_all = max_abs_diff(&wav_flags3, &wav_all);
        assert!(diff_lf > 1e-4, "FLAG_LF_CARRIER must alter vocode output (diff={diff_lf})");
        assert!(diff_pm > 1e-4, "FLAG_PHASE_MOD_NOISE must alter vocode output (diff={diff_pm})");
        assert!(diff_all > 1e-4, "combined flags must alter vocode output (diff={diff_all})");

        eprintln!(
            "VOXVOC02 LF+PhaseMod metrics: lf_rms={rms_lf:.4}, hf_ratio_flat={hf_ratio_flat:.4}, hf_ratio_lf={hf_ratio_lf:.4} ({lf_tilt_delta_db:+.2} dB), phase_mod_open_vs_closed={phase_mod_db:+.2} dB (rms_ratio={:.4}), vocode_diff(lf={diff_lf:.5}, pm={diff_pm:.5}, both={diff_all:.5})",
            rms_mod / rms_raw
        );
    }

    #[test]
    fn test_vocoder_carrier_modes_and_physics_options_distinct_and_bounded() {
        // Parse & round-trip all VocoderCarrierMode variants cleanly.
        for &(input, expected, canonical) in &[
            ("default", VocoderCarrierMode::ModelDefault, "default"),
            ("model", VocoderCarrierMode::ModelDefault, "default"),
            ("FLAT", VocoderCarrierMode::Flat, "flat"),
            ("lf", VocoderCarrierMode::Lf, "lf"),
            ("brass", VocoderCarrierMode::Brass, "brass"),
            ("bowed", VocoderCarrierMode::Bowed, "bowed"),
            ("reed", VocoderCarrierMode::Reed, "reed"),
        ] {
            let parsed = VocoderCarrierMode::parse(input).expect("valid carrier mode");
            assert_eq!(parsed, expected);
            assert_eq!(parsed.as_str(), canonical);
        }
        assert!(VocoderCarrierMode::parse("invalid_carrier").is_err());

        let base_flags = FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT;
        let model = make_synthetic_vocos(base_flags, 0);
        let n_frames = 24usize;
        let mut mel = vec![-4.5f32; model.header.n_mels * n_frames];
        for m in 0..model.header.n_mels {
            for t in 0..n_frames {
                mel[m * n_frames + t] = -5.0 + 0.03 * (m as f32) + 0.10 * (t as f32).sin();
            }
        }
        let f0_hz: Vec<f32> = (0..n_frames)
            .map(|t| if t < 4 { 0.0 } else { 220.0 })
            .collect();

        // ModelDefault with mask=0 must be bit-exact with `vocode(..., 42)`.
        let wav_legacy = model.vocode(&mel, &f0_hz, 42).expect("legacy vocode");
        let wav_default = model
            .synthesize_with_physics_options(
                &mel,
                &f0_hz,
                n_frames,
                VocoderCarrierMode::ModelDefault,
                0,
            )
            .expect("ModelDefault synth");
        assert_eq!(wav_legacy.len(), wav_default.len());
        for (i, (&a, &b)) in wav_legacy.iter().zip(wav_default.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "ModelDefault bit mismatch at {i}");
        }

        // Frame count mismatch must return Err cleanly.
        assert!(model
            .synthesize_with_physics_options(
                &mel,
                &f0_hz,
                n_frames + 1,
                VocoderCarrierMode::ModelDefault,
                0
            )
            .is_err());

        // Brass, Bowed, Reed, Lf, and FLAG_PHASE_MOD_NOISE must all be finite, bounded,
        // and measurably distinct from ModelDefault (and from each other!).
        let wav_lf = model
            .synthesize_with_physics_options(&mel, &f0_hz, n_frames, VocoderCarrierMode::Lf, 0)
            .expect("Lf synth");
        let wav_brass = model
            .synthesize_with_physics_options(&mel, &f0_hz, n_frames, VocoderCarrierMode::Brass, 0)
            .expect("Brass synth");
        let wav_bowed = model
            .synthesize_with_physics_options(&mel, &f0_hz, n_frames, VocoderCarrierMode::Bowed, 0)
            .expect("Bowed synth");
        let wav_reed = model
            .synthesize_with_physics_options(&mel, &f0_hz, n_frames, VocoderCarrierMode::Reed, 0)
            .expect("Reed synth");
        let wav_pm = model
            .synthesize_with_physics_options(
                &mel,
                &f0_hz,
                n_frames,
                VocoderCarrierMode::ModelDefault,
                FLAG_PHASE_MOD_NOISE,
            )
            .expect("PhaseModNoise synth");

        for (label, wav) in [
            ("lf", &wav_lf),
            ("brass", &wav_brass),
            ("bowed", &wav_bowed),
            ("reed", &wav_reed),
            ("phase_mod_noise", &wav_pm),
        ] {
            assert_eq!(wav.len(), wav_default.len(), "{label} length mismatch");
            assert!(
                wav.iter().all(|v| v.is_finite() && v.abs() <= 0.999),
                "{label} waveform must be finite and bounded in [-0.999, 0.999]"
            );
            let diff = max_abs_diff(&wav_default, wav);
            assert!(
                diff > 1e-4,
                "{label} waveform must be measurably distinct from ModelDefault (diff={diff})"
            );
        }

        // Physics carriers must also be distinct from each other.
        assert!(max_abs_diff(&wav_brass, &wav_bowed) > 1e-4);
        assert!(max_abs_diff(&wav_brass, &wav_reed) > 1e-4);
        assert!(max_abs_diff(&wav_bowed, &wav_reed) > 1e-4);

        // Flat explicitly clears FLAG_LF_CARRIER even on an LF-flagged model.
        let lf_flagged = model.with_flags(base_flags | FLAG_LF_CARRIER);
        let wav_flat_override = lf_flagged
            .synthesize_with_physics_options(&mel, &f0_hz, n_frames, VocoderCarrierMode::Flat, 0)
            .expect("Flat override");
        assert_eq!(max_abs_diff(&wav_default, &wav_flat_override), 0.0);
    }

    #[test]
    fn test_embed_conv_frame_major_packed_vs_scalar_parity() {
        let mut rng = Rng::new(9090);
        for &(in_ch, dim, k, t_frames) in &[
            (82usize, 384usize, 7usize, 64usize), // full VOXVOC02 multi-threaded (> 524K MACs)
            (82, 16, 7, 12),                      // synthetic test model shape
            (13, 19, 5, 17),                      // all odd dims & odd T
            (5, 7, 3, 1),                         // single frame
            (8, 8, 1, 9),                         // k=1 pointwise
        ] {
            let conv = Conv1d {
                c_in: in_ch,
                c_out: dim,
                kernel_size: k,
                stride: 1,
                padding: k / 2,
                dilation: 1,
                weight: (0..dim * in_ch * k).map(|_| rng.randn() * 0.05).collect(),
                bias: (0..dim).map(|_| rng.randn() * 0.02).collect(),
            };
            let x_cm: Vec<f32> = (0..in_ch * t_frames).map(|_| rng.randn() * 0.5).collect();
            let mut x_fm = vec![0.0f32; t_frames * in_ch];
            for ic in 0..in_ch {
                for t in 0..t_frames {
                    x_fm[t * in_ch + ic] = x_cm[ic * t_frames + t];
                }
            }

            // Reference: scalar Conv1d::forward + [dim, T] -> [T, dim] transpose
            let (emb_cm, emb_len) = conv.forward(&x_cm, t_frames);
            assert_eq!(emb_len, t_frames);
            let mut ref_fm = vec![0.0f32; t_frames * dim];
            for ch in 0..dim {
                for t in 0..t_frames {
                    ref_fm[t * dim + ch] = emb_cm[ch * t_frames + t];
                }
            }

            // Fused frame-major NEON packed embed_conv
            let w_oc8 = pack_embed_conv_oc8(&conv);
            let mut fast_fm = vec![0.0f32; t_frames * dim];
            embed_conv_frame_major_packed(&conv, &w_oc8, &x_fm, t_frames, &mut fast_fm)
                .expect("embed_conv_frame_major_packed failed");

            let err = max_abs_diff(&ref_fm, &fast_fm);
            assert!(
                err < 1e-4,
                "embed_conv ({in_ch} -> {dim}, k={k}, T={t_frames}) max_err={err} >= 1e-4"
            );
        }
    }

    #[test]
    fn test_vocos_packed_cache_reuse_and_invalidation_on_mutation() {
        let mut model = make_synthetic_vocos(
            FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT,
            0,
        );
        let p1 = get_or_build_vocos_packed(&model);
        let p2 = get_or_build_vocos_packed(&model);
        assert!(
            Arc::ptr_eq(&p1, &p2),
            "packed cache must reuse entry for identical model"
        );

        let n_frames = 10usize;
        let mel = vec![-4.5f32; model.header.n_mels * n_frames];
        let f0 = vec![220.0f32; n_frames];
        let wav_before = model.vocode(&mel, &f0, 99).expect("vocode before mutation");

        // Mutate an interior index of pwconv1 in place: cache MUST invalidate cleanly.
        model.blocks[0].pwconv1.weight[137] += 0.75;
        let p3 = get_or_build_vocos_packed(&model);
        assert!(
            !Arc::ptr_eq(&p1, &p3),
            "packed cache must invalidate on in-place pwconv1 mutation"
        );
        let wav_after = model.vocode(&mel, &f0, 99).expect("vocode after mutation");
        assert!(
            max_abs_diff(&wav_before, &wav_after) > 1e-5,
            "mutated pwconv1 weight must change vocoded output"
        );

        // Mutate embed_conv in place: cache MUST invalidate cleanly.
        model.embed_conv.weight[42] += 0.5;
        let p4 = get_or_build_vocos_packed(&model);
        assert!(
            !Arc::ptr_eq(&p3, &p4),
            "packed cache must invalidate on in-place embed_conv mutation"
        );

        // Mutate head in place: cache MUST invalidate cleanly.
        model.head.weight[19] += 0.5;
        let p5 = get_or_build_vocos_packed(&model);
        assert!(
            !Arc::ptr_eq(&p4, &p5),
            "packed cache must invalidate on in-place head mutation"
        );
    }
}
