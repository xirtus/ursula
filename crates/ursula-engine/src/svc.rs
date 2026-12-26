//! Pure-Rust Zero-Sample Hum-to-Sing / Voice-to-Voice & Hum-to-Instrument Transfer (`M-SVC`).
//!
//! Converts any raw input vocal/hum waveform directly through Ursula's `VOXVOC02` 48 kHz HNM-Vocos
//! neural vocoder with zero external crates and zero `unsafe`:
//! 1. Resamples arbitrary input sample rates cleanly to `48000 Hz`.
//! 2. Extracts the exact `VOXVOC02` / `python/mel.py` 48 kHz 80-bin HTK Slaney log-Mel spectrogram
//!    (`n_fft = 1024`, periodic Hann, `hop_length = 240`, reflect pad `392` per side, linear `|X|`,
//!    `fmin = 40 Hz`, `fmax = 18000 Hz`, `ln(max(mel, 1e-5))`, unnormalized).
//! 3. Tracks 100 Hz (`hop = 480`, 80% window overlap) F0 in parallel (up to 4 threads via
//!    `std::thread::scope`) with zero-alloc Wiener-Khinchin `MPM-FFT`
//!    (`crate::verify::PitchEstimator`), voiced-aware interpolation back to 200 Hz (`hop = 240`),
//!    and voiced-segment median smoothing to suppress octave glitches.
//! 4. Applies pitch shifting (`[55.0, 1200.0] Hz`), formant warping on Ursula's `[40, 18000] Hz`
//!    HTK mel grid, optional `URSHELL1` sliders + `URSLORA1` weight folding, optional prompt sliders,
//!    HNM-Vocos resynthesis with vocal or physical instrument carriers (`Flat`/`Lf`/`Brass`/`Bowed`/`Reed`)
//!    plus optional `FLAG_PHASE_MOD_NOISE`, and optional `apply_slider_dsp` + `apply_physics_sculpt`.

use std::borrow::Cow;
use std::f64::consts::{PI, SQRT_2};
use std::path::Path;
use std::sync::OnceLock;
use std::time::Instant;

use crate::physics::{apply_physics_sculpt, PhysicsSculptParams};
use crate::presets::{
    apply_formant_shift_to_mel, apply_slider_dsp, compile_prompt_to_sliders, SliderState,
    FORMANT_SHIFT_MAX, FORMANT_SHIFT_MIN,
};
use crate::shell::load_shell;
use crate::verify::PitchEstimator;
use crate::vocos::{
    reflect_pad_1d, stft_reflect, VocoderCarrierMode, VoxVocosModel, FLAG_PHASE_MOD_NOISE,
};

/// Canonical `VOXVOC02` sample rate (Hz).
pub const SVC_SAMPLE_RATE: usize = 48_000;
/// Canonical `VOXVOC02` STFT FFT size (`80-mel` legacy layout).
pub const SVC_N_FFT: usize = 1024;
/// Canonical `VOXVOC03-128` STFT FFT size (`128-mel` Studio-Glass layout).
pub const SVC_N_FFT_128: usize = 2048;
/// Canonical `VOXVOC02` / `VOXVOC03-128` STFT hop length (`5.0 ms` at `48 kHz`, `200 Hz` frame rate).
pub const SVC_HOP_LENGTH: usize = 240;
/// Canonical `VOXVOC02` number of HTK Slaney mel bands.
pub const SVC_N_MELS: usize = 80;
/// Canonical `VOXVOC03-128` number of HTK Slaney mel bands.
pub const SVC_N_MELS_128: usize = 128;
/// Canonical `VOXVOC02` / `VOXVOC03-128` mel minimum frequency (Hz).
pub const SVC_FMIN_HZ: f32 = 40.0;
/// Canonical `VOXVOC02` (`80-mel`) mel maximum frequency (Hz).
pub const SVC_FMAX_HZ: f32 = 18_000.0;
/// Canonical `VOXVOC03-128` (`128-mel`) mel maximum frequency (Hz).
pub const SVC_FMAX_128_HZ: f32 = 20_000.0;
/// Canonical `VOXVOC02` log-mel floor before natural log (`1e-5`).
pub const SVC_LOG_CLAMP_MIN: f32 = 1e-5;
/// Minimum shifted voiced F0 (Hz).
pub const SVC_F0_MIN_HZ: f32 = 55.0;
/// Maximum shifted voiced F0 (Hz).
pub const SVC_F0_MAX_HZ: f32 = 1200.0;

/// Options controlling pure-Rust zero-sample SVC / hum-to-instrument transfer.
#[derive(Clone, Debug, PartialEq)]
pub struct SvcOptions {
    pub pitch_shift_st: f32,
    pub formant_shift_st: f32,
    pub carrier_mode: VocoderCarrierMode,
    pub phase_mod_noise: bool,
    pub physics_preset: Option<String>,
    pub shell_path: Option<String>,
    pub prompt: Option<String>,
    pub seed: u64,
}

impl Default for SvcOptions {
    fn default() -> Self {
        Self {
            pitch_shift_st: 0.0,
            formant_shift_st: 0.0,
            carrier_mode: VocoderCarrierMode::ModelDefault,
            phase_mod_noise: false,
            physics_preset: None,
            shell_path: None,
            prompt: None,
            seed: 42,
        }
    }
}

/// Output payload and diagnostics returned by [`convert_audio_svc`].
#[derive(Clone, Debug, PartialEq)]
pub struct SvcResult {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub n_frames: usize,
    pub median_src_f0_hz: f32,
    pub median_dst_f0_hz: f32,
    pub elapsed_ms: f64,
    pub mel_ms: f64,
    pub f0_ms: f64,
    pub vocode_ms: f64,
}

#[inline]
fn hz_to_mel_htk(hz: f64) -> f64 {
    2595.0 * (1.0 + hz.max(0.0) / 700.0).log10()
}

#[inline]
fn mel_to_hz_htk(mel: f64) -> f64 {
    700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0)
}

#[inline]
fn sanitize_f32(x: f32) -> f32 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

/// Build an HTK triangular mel filterbank with Slaney area normalization (`2.0 / (f_right - f_left)`),
/// matching `python/mel.py::build_mel_filterbank` in row-major `[n_mels, n_fft / 2 + 1]` layout.
pub fn build_slaney_htk_mel_bank(
    n_mels: usize,
    n_fft: usize,
    sr: usize,
    fmin: f32,
    fmax: f32,
) -> Vec<f32> {
    let n_bins = n_fft / 2 + 1;
    let total = n_mels.saturating_mul(n_bins);
    if n_mels == 0 || n_fft < 2 || sr == 0 || total == 0 {
        return vec![0.0; total];
    }

    let nyq = (sr as f64) * 0.5;
    let fmin_d = if fmin.is_finite() {
        (fmin as f64).clamp(0.0, nyq)
    } else {
        0.0
    };
    let fmax_d = if fmax.is_finite() {
        (fmax as f64).clamp(fmin_d, nyq)
    } else {
        nyq
    };
    if fmax_d <= fmin_d {
        return vec![0.0; total];
    }

    let m_min = hz_to_mel_htk(fmin_d);
    let m_max = hz_to_mel_htk(fmax_d);
    let n_pts = n_mels + 2;
    let inv_m_steps = 1.0 / ((n_pts - 1) as f64);
    let mut f_pts = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let m = m_min + (m_max - m_min) * ((i as f64) * inv_m_steps);
        f_pts.push(mel_to_hz_htk(m));
    }

    let inv_k_steps = 1.0 / ((n_bins - 1) as f64);
    let mut fft_freqs = Vec::with_capacity(n_bins);
    for k in 0..n_bins {
        fft_freqs.push(nyq * ((k as f64) * inv_k_steps));
    }

    let mut fb = vec![0.0f32; total];
    for m in 0..n_mels {
        let f_left = f_pts[m];
        let f_center = f_pts[m + 1];
        let f_right = f_pts[m + 2];
        let d_lo = f_center - f_left;
        let d_hi = f_right - f_center;
        let d_span = f_right - f_left;
        if d_lo <= 0.0 || d_hi <= 0.0 || d_span <= 0.0 {
            continue;
        }
        let enorm = 2.0 / d_span;
        let row = &mut fb[m * n_bins..(m + 1) * n_bins];
        for (k, &f) in fft_freqs.iter().enumerate() {
            let lower = (f - f_left) / d_lo;
            let upper = (f_right - f) / d_hi;
            let tri = lower.min(upper).max(0.0);
            if tri > 0.0 {
                row[k] = (tri * enorm) as f32;
            }
        }
    }

    fb
}

struct CachedMelBank48k {
    fb: Vec<f32>,
    spans: Vec<(usize, usize)>,
}

impl CachedMelBank48k {
    fn build(n_mels: usize, n_fft: usize, sr: usize, fmin: f32, fmax: f32) -> Self {
        let n_bins = n_fft / 2 + 1;
        let fb = build_slaney_htk_mel_bank(n_mels, n_fft, sr, fmin, fmax);
        let mut spans = Vec::with_capacity(n_mels);
        for m in 0..n_mels {
            let row = &fb[m * n_bins..(m + 1) * n_bins];
            let first = row.iter().position(|&v| v > 0.0);
            let last = row.iter().rposition(|&v| v > 0.0);
            match (first, last) {
                (Some(a), Some(b)) => spans.push((a, b + 1)),
                _ => spans.push((0, 0)),
            }
        }
        Self { fb, spans }
    }
}

fn vocos_mel_bank_48k() -> &'static CachedMelBank48k {
    static CACHE: OnceLock<CachedMelBank48k> = OnceLock::new();
    CACHE.get_or_init(|| {
        CachedMelBank48k::build(
            SVC_N_MELS,
            SVC_N_FFT,
            SVC_SAMPLE_RATE,
            SVC_FMIN_HZ,
            SVC_FMAX_HZ,
        )
    })
}

fn vocos_mel_bank_48k_128() -> &'static CachedMelBank48k {
    static CACHE: OnceLock<CachedMelBank48k> = OnceLock::new();
    CACHE.get_or_init(|| {
        CachedMelBank48k::build(
            SVC_N_MELS_128,
            SVC_N_FFT_128,
            SVC_SAMPLE_RATE,
            SVC_FMIN_HZ,
            SVC_FMAX_128_HZ,
        )
    })
}

/// Generalized HTK Slaney unnormalized log-Mel extractor supporting both `VOXVOC02`
/// (`n_mels=80, n_fft=1024, hop=240, fmin=40, fmax=18000`) and `VOXVOC03-128`
/// (`n_mels=128, n_fft=2048, hop=240, pad=904, fmin=40, fmax=20000`, matching `python/mel_128.py`
/// bit-for-bit).
///
/// Returns `(mel, n_frames)` in channel-major `[n_mels, T]` layout.
pub fn extract_vocos_mel_48k_ex(
    pcm: &[f32],
    sr: usize,
    n_mels: usize,
    n_fft: usize,
    hop: usize,
    fmin: f32,
    fmax: f32,
) -> (Vec<f32>, usize) {
    if pcm.is_empty()
        || sr == 0
        || n_mels == 0
        || hop == 0
        || n_fft < 2
        || !n_fft.is_power_of_two()
        || hop > n_fft
        || (n_fft - hop) % 2 != 0
    {
        return (Vec::new(), 0);
    }

    let rem = pcm.len() % hop;
    let all_finite = pcm.iter().all(|s| s.is_finite());
    let wav: Cow<'_, [f32]> = if rem == 0 && all_finite {
        Cow::Borrowed(pcm)
    } else {
        let padded_len = if rem == 0 {
            pcm.len()
        } else {
            pcm.len() + (hop - rem)
        };
        let mut buf = vec![0.0f32; padded_len];
        for (dst, &src) in buf.iter_mut().zip(pcm.iter()) {
            *dst = sanitize_f32(src);
        }
        Cow::Owned(buf)
    };

    let n_frames = wav.len() / hop;
    if n_frames == 0 {
        return (Vec::new(), 0);
    }

    let (re, im) = stft_reflect(&wav, n_fft, hop);
    let n_bins = n_fft / 2 + 1;
    debug_assert_eq!(re.len(), n_bins * n_frames);

    let mut mag = vec![0.0f32; n_bins * n_frames];
    for i in 0..mag.len() {
        let r = re[i];
        let ii = im[i];
        mag[i] = (r * r + ii * ii).sqrt();
    }

    let owned_bank;
    let bank: &CachedMelBank48k = if sr == SVC_SAMPLE_RATE
        && n_mels == SVC_N_MELS
        && n_fft == SVC_N_FFT
        && fmin.to_bits() == SVC_FMIN_HZ.to_bits()
        && fmax.to_bits() == SVC_FMAX_HZ.to_bits()
    {
        vocos_mel_bank_48k()
    } else if sr == SVC_SAMPLE_RATE
        && n_mels == SVC_N_MELS_128
        && n_fft == SVC_N_FFT_128
        && fmin.to_bits() == SVC_FMIN_HZ.to_bits()
        && fmax.to_bits() == SVC_FMAX_128_HZ.to_bits()
    {
        vocos_mel_bank_48k_128()
    } else {
        owned_bank = CachedMelBank48k::build(n_mels, n_fft, sr, fmin, fmax);
        &owned_bank
    };

    let mut mel = vec![0.0f32; n_mels * n_frames];
    let mut row_acc = vec![0.0f64; n_frames];
    for m in 0..n_mels {
        row_acc.fill(0.0);
        let (k_start, k_end) = bank.spans[m];
        let fb_row = &bank.fb[m * n_bins..(m + 1) * n_bins];
        for k in k_start..k_end {
            let w = fb_row[k] as f64;
            let mag_row = &mag[k * n_frames..(k + 1) * n_frames];
            for t in 0..n_frames {
                row_acc[t] += w * (mag_row[t] as f64);
            }
        }
        let dst_row = &mut mel[m * n_frames..(m + 1) * n_frames];
        for t in 0..n_frames {
            dst_row[t] = (row_acc[t].max(SVC_LOG_CLAMP_MIN as f64).ln()) as f32;
        }
    }

    (mel, n_frames)
}

/// Extract exact `VOXVOC02` 48 kHz 80-bin unnormalized HTK Slaney log-Mel spectrogram.
///
/// Matches `python/mel.py::MelSpectrogram48k` (`sr=48000`, `n_fft=1024`, periodic Hann,
/// `hop_length=240`, reflect pad `392` on both sides, linear magnitude `|X|`, `fmin=40 Hz`,
/// `fmax=18000 Hz`, `ln(max(mel, 1e-5))`).
///
/// Returns `(mel, n_frames)` in channel-major `[80, T]` layout.
pub fn extract_vocos_mel_48k(audio_48k: &[f32]) -> (Vec<f32>, usize) {
    extract_vocos_mel_48k_ex(
        audio_48k,
        SVC_SAMPLE_RATE,
        SVC_N_MELS,
        SVC_N_FFT,
        SVC_HOP_LENGTH,
        SVC_FMIN_HZ,
        SVC_FMAX_HZ,
    )
}

/// Lightweight zero-phase (forward + backward) 2nd-order Butterworth low-pass anti-aliasing filter
/// applied only when downsampling from `src_sr > 48000 Hz`.
fn lowpass_zero_phase_2pole(buf: &mut [f32], src_sr: f64, cutoff_hz: f64) {
    if buf.len() < 4 || src_sr <= 0.0 || cutoff_hz <= 0.0 || cutoff_hz >= 0.49 * src_sr {
        return;
    }
    let w0 = 2.0 * PI * cutoff_hz / src_sr;
    let cos_w0 = w0.cos();
    let alpha = w0.sin() / SQRT_2; // Q = 1 / sqrt(2) (Butterworth)
    let a0 = 1.0 + alpha;
    let b0 = ((1.0 - cos_w0) * 0.5) / a0;
    let b1 = (1.0 - cos_w0) / a0;
    let b2 = b0;
    let a1 = (-2.0 * cos_w0) / a0;
    let a2 = (1.0 - alpha) / a0;

    // Forward pass (Direct Form II Transposed)
    let mut z1 = 0.0f64;
    let mut z2 = 0.0f64;
    for s in buf.iter_mut() {
        let x = *s as f64;
        let y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        *s = y as f32;
    }

    // Backward pass for zero phase distortion
    z1 = 0.0;
    z2 = 0.0;
    for s in buf.iter_mut().rev() {
        let x = *s as f64;
        let y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        *s = if y.is_finite() { y as f32 } else { 0.0 };
    }
}

/// Resample mono audio from `src_sr` to `48000 Hz` using Catmull-Rom cubic interpolation
/// (with zero-phase Butterworth anti-aliasing when `src_sr > 48000 Hz`, and exact sanitized
/// passthrough when `src_sr == 48000`).
pub fn resample_linear_to_48k(samples: &[f32], src_sr: u32) -> Vec<f32> {
    if samples.is_empty() || src_sr == 0 {
        return Vec::new();
    }
    if src_sr == SVC_SAMPLE_RATE as u32 {
        return samples.iter().map(|&s| sanitize_f32(s)).collect();
    }

    let mut clean: Vec<f32> = samples.iter().map(|&s| sanitize_f32(s)).collect();
    if src_sr > SVC_SAMPLE_RATE as u32 {
        lowpass_zero_phase_2pole(&mut clean, src_sr as f64, 21_600.0);
    }

    let in_len = clean.len();
    let out_len = (((in_len as u128) * (SVC_SAMPLE_RATE as u128) + ((src_sr as u128) / 2))
        / (src_sr as u128))
        .max(1) as usize;

    if in_len == 1 {
        return vec![clean[0]; out_len];
    }

    let step = (src_sr as f64) / (SVC_SAMPLE_RATE as f64);
    let max_idx = (in_len - 1) as f64;
    let mut out = Vec::with_capacity(out_len);

    if in_len < 4 {
        for i in 0..out_len {
            let pos = ((i as f64) * step).clamp(0.0, max_idx);
            let i0 = pos.floor() as usize;
            let i1 = (i0 + 1).min(in_len - 1);
            let t = (pos - (i0 as f64)) as f32;
            let y = clean[i0] + (clean[i1] - clean[i0]) * t;
            out.push(sanitize_f32(y));
        }
        return out;
    }

    for i in 0..out_len {
        let pos = ((i as f64) * step).clamp(0.0, max_idx);
        let idx = pos.floor() as usize;
        let t = pos - (idx as f64);
        let i0 = idx.saturating_sub(1);
        let i1 = idx.min(in_len - 1);
        let i2 = (idx + 1).min(in_len - 1);
        let i3 = (idx + 2).min(in_len - 1);

        let p0 = clean[i0] as f64;
        let p1 = clean[i1] as f64;
        let p2 = clean[i2] as f64;
        let p3 = clean[i3] as f64;

        let t2 = t * t;
        let t3 = t2 * t;
        let y = 0.5
            * ((2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
        out.push(if y.is_finite() { y as f32 } else { 0.0 });
    }

    out
}

#[inline]
fn median_of_slice(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        0.5 * (vals[mid - 1] + vals[mid])
    }
}

/// Suppress 1-frame isolated blips/dropouts and apply voiced-segment median smoothing
/// to eliminate octave glitches while keeping unvoiced frames (`0.0`) strictly untouched.
fn smooth_voiced_f0_segments(raw: &[f32]) -> Vec<f32> {
    let n = raw.len();
    if n == 0 {
        return Vec::new();
    }

    let mut clean: Vec<f32> = raw
        .iter()
        .map(|&v| {
            if v.is_finite() && (SVC_F0_MIN_HZ..=SVC_F0_MAX_HZ).contains(&v) {
                v
            } else {
                0.0
            }
        })
        .collect();

    // 1. Remove isolated 1-frame voiced blips in longer contours.
    if n >= 5 {
        let snap = clean.clone();
        for t in 1..n - 1 {
            if snap[t] > 0.0 && snap[t - 1] == 0.0 && snap[t + 1] == 0.0 {
                clean[t] = 0.0;
            }
        }
    }

    // 2. Bridge single-frame unvoiced dropouts inside steady voiced segments.
    if n >= 3 {
        let snap = clean.clone();
        for t in 1..n - 1 {
            if snap[t] == 0.0 && snap[t - 1] > 0.0 && snap[t + 1] > 0.0 {
                let leap_st = (12.0 * ((snap[t + 1] as f64) / (snap[t - 1] as f64)).log2()).abs();
                if leap_st <= 3.0 {
                    clean[t] = ((snap[t - 1] as f64) * (snap[t + 1] as f64)).sqrt() as f32;
                }
            }
        }
    }

    // 3. Per-voiced-segment 5-frame median filter + 7-frame octave-glitch snap.
    let mut out = clean.clone();
    let mut win5 = [0.0f32; 5];
    let mut win7 = [0.0f32; 7];
    let mut idx = 0usize;
    while idx < n {
        if clean[idx] <= 0.0 {
            idx += 1;
            continue;
        }
        let seg_start = idx;
        while idx < n && clean[idx] > 0.0 {
            idx += 1;
        }
        let seg_end = idx;
        let seg_len = seg_end - seg_start;
        if seg_len < 3 {
            continue;
        }

        for t in seg_start..seg_end {
            let lo5 = t.saturating_sub(2).max(seg_start);
            let hi5 = (t + 3).min(seg_end);
            let len5 = hi5 - lo5;
            win5[..len5].copy_from_slice(&clean[lo5..hi5]);
            let mut v = median_of_slice(&mut win5[..len5]);

            if seg_len >= 7 {
                let lo7 = t.saturating_sub(3).max(seg_start);
                let hi7 = (t + 4).min(seg_end);
                let len7 = hi7 - lo7;
                win7[..len7].copy_from_slice(&clean[lo7..hi7]);
                let med7 = median_of_slice(&mut win7[..len7]);
                if med7 > 0.0 && v > 0.0 {
                    let delta_st = (12.0 * ((v as f64) / (med7 as f64)).log2()).abs();
                    if delta_st >= 7.0 {
                        v = med7;
                    }
                }
            }

            out[t] = v.clamp(SVC_F0_MIN_HZ, SVC_F0_MAX_HZ);
        }
    }

    out
}

/// Extract 200 Hz (`hop = 240` at `48 kHz`) F0 contour of exact length `n_frames` using
/// parallel `100 Hz` (`hop = 480`, 80% window overlap) `crate::verify::PitchEstimator` (`MPM-FFT`),
/// voiced-aware interpolation back to `200 Hz`, and voiced-segment median smoothing.
///
/// Unvoiced frames are returned as `0.0`; voiced frames lie in `[55.0, 1200.0] Hz`.
pub fn extract_f0_200hz(audio_48k: &[f32], n_frames: usize) -> Vec<f32> {
    if n_frames == 0 || audio_48k.is_empty() {
        return vec![0.0; n_frames];
    }

    let sanitized: Vec<f32> = audio_48k.iter().map(|&s| sanitize_f32(s)).collect();
    let global_rms = (sanitized
        .iter()
        .map(|&s| (s as f64) * (s as f64))
        .sum::<f64>()
        / (sanitized.len() as f64))
        .sqrt();
    if !global_rms.is_finite() || global_rms < 1e-6 {
        return vec![0.0; n_frames];
    }

    // Window sized for PitchEstimator::new(48000, 55.0): w_max(1536) + tau_max(873) + 2 = 2411.
    const HALF_WIN: usize = 1208;
    const WIN_LEN: usize = HALF_WIN * 2;
    const LOCAL_HALF: usize = 240; // 10 ms local energy gate window
    const COARSE_STRIDE: usize = 2; // 100 Hz (480-sample hop, 80.1% overlap on 2416-sample window)
    const PARALLEL_MIN_COARSE_FRAMES: usize = 32;
    const MAX_INTERP_JUMP_ST: f64 = 6.0;

    let padded = reflect_pad_1d(&sanitized, HALF_WIN);
    let rms_gate = (global_rms * 0.025).max(5e-4);
    let local_len = (LOCAL_HALF * 2) as f64;
    let rms_gate_sum_sq = rms_gate * rms_gate * local_len;
    let max_center = sanitized.len() - 1;

    let coarse_frames = n_frames.div_ceil(COARSE_STRIDE);
    let mut coarse = vec![0.0f32; coarse_frames];

    let padded_ref = padded.as_slice();
    let eval_chunk = |start_c: usize, out_slice: &mut [f32]| {
        let mut estimator = PitchEstimator::new(SVC_SAMPLE_RATE as u32, SVC_F0_MIN_HZ as f64);
        for (offset, dst) in out_slice.iter_mut().enumerate() {
            // Align even fine frame t = 2 * c center with stft_reflect (sample t * 240 + 120).
            let t = (start_c + offset) * COARSE_STRIDE;
            let center = (t * SVC_HOP_LENGTH + SVC_HOP_LENGTH / 2).min(max_center);
            let win = &padded_ref[center..center + WIN_LEN];

            let local = &win[HALF_WIN - LOCAL_HALF..HALF_WIN + LOCAL_HALF];
            let local_sum_sq: f64 = local.iter().map(|&s| (s as f64) * (s as f64)).sum();
            if local_sum_sq < rms_gate_sum_sq {
                continue;
            }

            if let Some(f0) = estimator.estimate_mpm(
                win,
                SVC_SAMPLE_RATE as u32,
                SVC_F0_MIN_HZ as f64,
                SVC_F0_MAX_HZ as f64,
            ) {
                if f0.is_finite()
                    && (SVC_F0_MIN_HZ as f64..=SVC_F0_MAX_HZ as f64).contains(&f0)
                {
                    *dst = f0 as f32;
                }
            }
        }
    };

    let n_threads = if coarse_frames >= PARALLEL_MIN_COARSE_FRAMES {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 4)
    } else {
        1
    };

    if n_threads <= 1 {
        eval_chunk(0, &mut coarse);
    } else {
        let chunk_len = coarse_frames.div_ceil(n_threads);
        std::thread::scope(|s| {
            let mut chunks = coarse.chunks_mut(chunk_len);
            let first_chunk = chunks.next();
            let mut handles = Vec::with_capacity(n_threads - 1);
            for (idx, chunk) in chunks.enumerate() {
                let start_c = (idx + 1) * chunk_len;
                handles.push(s.spawn(move || eval_chunk(start_c, chunk)));
            }
            if let Some(first) = first_chunk {
                eval_chunk(0, first);
            }
            for h in handles {
                let _ = h.join();
            }
        });
    }

    // Voiced-aware interpolation from 100 Hz back to 200 Hz (n_frames):
    // - Both neighbors voiced within 6 semitones -> linear midpoint 0.5 * (a + b)
    // - Both neighbors voiced with >6 semitone jump -> nearest voiced neighbor (no smearing)
    // - Either neighbor unvoiced (0.0) -> unvoiced 0.0 across voiced/unvoiced boundaries
    let mut raw = vec![0.0f32; n_frames];
    for c in 0..coarse_frames {
        let t_even = c * COARSE_STRIDE;
        raw[t_even] = coarse[c];
        let t_odd = t_even + 1;
        if t_odd < n_frames {
            if c + 1 < coarse_frames {
                let a = coarse[c];
                let b = coarse[c + 1];
                raw[t_odd] = if a > 0.0 && b > 0.0 {
                    let delta_st = (12.0 * ((b as f64) / (a as f64)).log2()).abs();
                    if delta_st <= MAX_INTERP_JUMP_ST {
                        0.5 * (a + b)
                    } else {
                        a
                    }
                } else {
                    0.0
                };
            } else {
                // Final odd frame when n_frames is even: hold last 100 Hz estimate.
                raw[t_odd] = coarse[c];
            }
        }
    }

    smooth_voiced_f0_segments(&raw)
}

fn median_voiced_f0(f0_hz: &[f32]) -> f32 {
    let mut voiced: Vec<f32> = f0_hz
        .iter()
        .copied()
        .filter(|&v| v.is_finite() && v > 40.0)
        .collect();
    median_of_slice(&mut voiced)
}

/// Convert raw input audio (singing, humming, or instrument) through Ursula's `VOXVOC02`
/// HNM-Vocos vocoder with zero-sample pitch/formant/carrier/shell/prompt/physics transfer.
pub fn convert_audio_svc(
    input_samples: &[f32],
    input_sr: u32,
    vocoder: &VoxVocosModel,
    opts: &SvcOptions,
) -> Result<SvcResult, String> {
    let t0 = Instant::now();

    if input_sr == 0 {
        return Err("SVC input sample_rate must be > 0".to_string());
    }
    if input_samples.is_empty() {
        return Err("SVC input audio buffer is empty".to_string());
    }
    let n_mels = vocoder.header.n_mels;
    let n_fft = vocoder.header.n_fft;
    let hop_length = vocoder.header.hop_length;
    let voc_sr = vocoder.header.sample_rate;
    if n_mels == 0 {
        return Err("SVC vocoder n_mels must be > 0".to_string());
    }
    if voc_sr == 0
        || n_fft < 2
        || !n_fft.is_power_of_two()
        || hop_length == 0
        || hop_length > n_fft
        || (n_fft - hop_length) % 2 != 0
    {
        return Err(format!(
            "SVC vocoder has unsupported STFT geometry: sr={voc_sr}, n_fft={n_fft}, hop_length={hop_length}"
        ));
    }
    let fmax = if n_mels >= 128 {
        SVC_FMAX_128_HZ
    } else {
        SVC_FMAX_HZ
    };

    // 1. Validate optional physics preset and optional URSHELL1 shell early.
    let physics_params = match opts.physics_preset.as_deref() {
        Some(name) if !name.trim().is_empty() => {
            let mut p = PhysicsSculptParams::from_preset(name)?;
            p.seed = opts.seed;
            Some(p)
        }
        _ => None,
    };

    let shell = match opts.shell_path.as_deref() {
        Some(path) if !path.trim().is_empty() => Some(load_shell(Path::new(path))?),
        _ => None,
    };

    // Compose sliders: shell sliders (if present) -> prompt modifiers (if present).
    let mut sliders: SliderState = shell
        .as_ref()
        .map(|s| s.sliders.clamped())
        .unwrap_or_default();
    if let Some(prompt_str) = opts.prompt.as_deref() {
        if !prompt_str.trim().is_empty() {
            let (compiled, _) = compile_prompt_to_sliders(&sliders, prompt_str);
            sliders = compiled;
        }
    }

    // Optional URSLORA1 weight fold (zero extra inference FLOPs; caller's vocoder stays untouched).
    let folded_vocoder: Option<VoxVocosModel> = match shell.as_ref() {
        Some(sh) if !sh.lora_blocks.is_empty() => {
            Some(vocoder.with_urslora1_entries(&sh.lora_blocks)?)
        }
        _ => None,
    };
    let active_vocoder: &VoxVocosModel = folded_vocoder.as_ref().unwrap_or(vocoder);

    // 2. Resample to 48 kHz and extract exact [n_mels, T] log-Mel + 200 Hz F0.
    let audio_48k = resample_linear_to_48k(input_samples, input_sr);
    if audio_48k.is_empty() {
        return Err("SVC resampling produced an empty buffer".to_string());
    }
    let t_mel = Instant::now();
    let (mut mel, n_frames) = extract_vocos_mel_48k_ex(
        &audio_48k,
        voc_sr,
        n_mels,
        n_fft,
        hop_length,
        SVC_FMIN_HZ,
        fmax,
    );
    let mel_ms = t_mel.elapsed().as_secs_f64() * 1000.0;
    if n_frames == 0 {
        return Err("SVC mel extraction produced 0 frames".to_string());
    }
    let t_f0 = Instant::now();
    let src_f0 = extract_f0_200hz(&audio_48k, n_frames);
    let f0_ms = t_f0.elapsed().as_secs_f64() * 1000.0;
    let median_src_f0_hz = median_voiced_f0(&src_f0);

    // 3. Shift voiced F0 by 2^(pitch_shift_st / 12), clamped to [55.0, 1200.0] Hz.
    let pitch_st = if opts.pitch_shift_st.is_finite() {
        opts.pitch_shift_st.clamp(-36.0, 36.0)
    } else {
        0.0
    };
    let pitch_scale = 2.0_f64.powf((pitch_st as f64) / 12.0);
    let dst_f0: Vec<f32> = src_f0
        .iter()
        .map(|&f| {
            if f.is_finite() && f > 40.0 {
                ((f as f64) * pitch_scale)
                    .clamp(SVC_F0_MIN_HZ as f64, SVC_F0_MAX_HZ as f64) as f32
            } else {
                0.0
            }
        })
        .collect();
    let median_dst_f0_hz = median_voiced_f0(&dst_f0);

    // 4. Formant-shift log-Mel along Ursula's HTK grid ([40, 18000] Hz for 80-mel, [40, 20000] Hz for 128-mel).
    let opt_formant = if opts.formant_shift_st.is_finite() {
        opts.formant_shift_st
    } else {
        0.0
    };
    let total_formant_st =
        (sliders.formant_shift_st + opt_formant).clamp(FORMANT_SHIFT_MIN, FORMANT_SHIFT_MAX);
    apply_formant_shift_to_mel(&mut mel, n_mels, n_frames, total_formant_st);

    // 5. HNM-Vocos neural resynthesis with carrier mode & optional phase-modulated noise.
    let flag_mask = if opts.phase_mod_noise {
        FLAG_PHASE_MOD_NOISE
    } else {
        0
    };
    let t_vocode = Instant::now();
    let mut samples = active_vocoder.vocode_with_physics_options(
        &mel,
        &dst_f0,
        None,
        opts.seed,
        opts.carrier_mode,
        flag_mask,
    )?;
    let vocode_ms = t_vocode.elapsed().as_secs_f64() * 1000.0;

    // 6. Optional mono slider DSP post-chain + optional physical acoustics sculpting.
    let out_sr = active_vocoder.header.sample_rate as u32;
    let mut mono_sliders = sliders.clamped();
    mono_sliders.double_width = 0.0;
    if !mono_sliders.is_dsp_neutral() {
        let (proc_mono, _) = apply_slider_dsp(&samples, out_sr, &mono_sliders);
        samples = proc_mono;
    }
    if let Some(ref phys) = physics_params {
        apply_physics_sculpt(&mut samples, out_sr, phys);
    }

    for s in &mut samples {
        *s = sanitize_f32(*s);
    }

    Ok(SvcResult {
        samples,
        sample_rate: out_sr,
        n_frames,
        median_src_f0_hz,
        median_dst_f0_hz,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        mel_ms,
        f0_ms,
        vocode_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f16::{f16_to_f32, f32_to_f16};
    use crate::nn::{Conv1d, LayerNorm, Rng};
    use crate::shell::{base64_encode, clone_shell_from_mono};
    use crate::vocos::{
        hann_window_periodic, ConvNeXtBlock, DepthwiseConv1d, Linear, UrsLora1, UrsLora1Header,
        UrsLora1Record, VoxVocosHeader, FLAG_CARRIER_COVERAGE_MASK, FLAG_LF_CARRIER,
        FLAG_NOISE_RESIDUAL_WEIGHT, URSLORA1_LAYER_PWCONV1, URSLORA1_VERSION, VOCOS_LN_EPS,
    };
    use std::f64::consts::TAU;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_harmonic_tone(f0_hz: f64, sr: u32, n_samples: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n_samples];
        let sr_f = sr as f64;
        for (i, dst) in out.iter_mut().enumerate() {
            let t = (i as f64) / sr_f;
            let mut acc = 0.0f64;
            for h in 1..=8 {
                let hf = (h as f64) * f0_hz;
                if hf < 0.45 * sr_f {
                    acc += (1.0 / (h as f64).powf(1.1)) * (TAU * hf * t).sin();
                }
            }
            *dst = (0.30 * acc) as f32;
        }
        out
    }

    /// Build a fast synthetic 48 kHz `VOXVOC02` model (`n_mels`, `n_fft`, `flags`)
    /// whose HNM head is biased toward harmonic voicing so shifted F0 and instrument carriers
    /// are directly measurable in the output audio waveform.
    fn make_synthetic_svc_vocoder_ex(n_mels: usize, n_fft: usize, flags: u32) -> VoxVocosModel {
        let mut rng = Rng::new(4242);
        let dim = 16usize;
        let hidden_dim = 32usize;
        let n_blocks = 2usize;
        let dw_kernel = 7usize;
        let embed_kernel = 7usize;
        let hop_length = SVC_HOP_LENGTH;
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
            sample_rate: SVC_SAMPLE_RATE,
            n_harmonics: 16,
            in_channels: n_mels + 2,
            head_out_dim: 4 * n_bins,
            flags,
            reserved: 0,
        };
        let make_lin = |rng: &mut Rng, inf: usize, outf: usize, scale: f32| Linear {
            in_features: inf,
            out_features: outf,
            weight: (0..outf * inf)
                .map(|_| f16_to_f32(f32_to_f16(rng.randn() * scale)))
                .collect(),
            bias: (0..outf).map(|_| rng.randn() * (scale * 0.25)).collect(),
        };
        let make_dw = |rng: &mut Rng, ch: usize, k: usize, scale: f32| DepthwiseConv1d {
            channels: ch,
            kernel_size: k,
            padding: k / 2,
            weight: (0..ch * k)
                .map(|_| f16_to_f32(f32_to_f16(rng.randn() * scale)))
                .collect(),
            bias: (0..ch).map(|_| rng.randn() * (scale * 0.25)).collect(),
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
                .map(|_| f16_to_f32(f32_to_f16(rng.randn() * 0.04)))
                .collect(),
            bias: (0..dim).map(|_| rng.randn() * 0.02).collect(),
        };
        let blocks = (0..n_blocks)
            .map(|_| ConvNeXtBlock {
                dwconv: make_dw(&mut rng, dim, dw_kernel, 0.04),
                norm: make_ln(dim),
                pwconv1: make_lin(&mut rng, dim, hidden_dim, 0.04),
                pwconv2: make_lin(&mut rng, hidden_dim, dim, 0.04),
                gamma: vec![0.15; dim],
            })
            .collect();
        let mut head = make_lin(&mut rng, dim, header.head_out_dim, 0.06);
        // Set realistic log-magnitude spectral tilt and strongly voiced harmonic mix logit
        // so synthetic output has clean harmonic pitch structure while remaining mel-sensitive.
        for k in 0..n_bins {
            let frac = (k as f32) / ((n_bins - 1) as f32);
            head.bias[k] = 0.2 - 3.2 * frac; // log_mag
            head.bias[n_bins + k] = 4.2; // mix_logit -> sigmoid(4.2) ~= 0.985 harmonic
            head.bias[2 * n_bins + k] = 1.0; // p_re
            head.bias[3 * n_bins + k] = 0.0; // p_im
        }
        VoxVocosModel {
            header,
            mel_mean: (0..n_mels).map(|m| -4.5 - 0.04 * (m as f32)).collect(),
            mel_std: vec![2.5; n_mels],
            embed_conv,
            embed_norm: make_ln(dim),
            blocks,
            final_norm: make_ln(dim),
            head,
        }
    }

    fn make_synthetic_svc_vocoder() -> VoxVocosModel {
        make_synthetic_svc_vocoder_ex(
            SVC_N_MELS,
            SVC_N_FFT,
            FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT,
        )
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn test_build_slaney_htk_mel_bank_sums_and_support() {
        let n_mels = SVC_N_MELS;
        let n_fft = SVC_N_FFT;
        let sr = SVC_SAMPLE_RATE;
        let n_bins = n_fft / 2 + 1;

        let fb = build_slaney_htk_mel_bank(n_mels, n_fft, sr, SVC_FMIN_HZ, SVC_FMAX_HZ);
        assert_eq!(fb.len(), n_mels * n_bins);
        assert!(fb.iter().all(|&v| v.is_finite() && v >= 0.0));

        let df = (sr as f64) / (n_fft as f64); // 46.875 Hz

        for m in 0..n_mels {
            let row = &fb[m * n_bins..(m + 1) * n_bins];
            let sum: f64 = row.iter().map(|&v| v as f64).sum();
            assert!(sum > 0.0, "mel band {m} must have strictly positive filter sum");

            // Strict frequency support within [40.0, 18000.0] Hz:
            // DC bin (0 Hz < 40 Hz) and every bin above 18000 Hz must be identically zero.
            assert_eq!(row[0], 0.0, "DC bin must be zero for fmin=40 Hz (band {m})");
            for (k, &w) in row.iter().enumerate() {
                let f_hz = (k as f64) * df;
                if f_hz < (SVC_FMIN_HZ as f64) || f_hz > (SVC_FMAX_HZ as f64) {
                    assert_eq!(
                        w, 0.0,
                        "band {m} has non-zero weight {w} outside [40, 18000] Hz at bin {k} ({f_hz} Hz)"
                    );
                }
            }

            // Slaney area normalization: integral over frequency ~= 1.0 for well-resolved bands.
            if (20..78).contains(&m) {
                let area = sum * df;
                assert!(
                    (0.85..=1.15).contains(&area),
                    "Slaney area normalization off at band {m}: area={area:.4}"
                );
            }
        }

        // Edge cases must never panic or yield NaN.
        assert!(build_slaney_htk_mel_bank(0, n_fft, sr, 40.0, 18000.0).is_empty());
        assert!(build_slaney_htk_mel_bank(8, n_fft, sr, 18000.0, 40.0)
            .iter()
            .all(|&v| v == 0.0));
    }

    #[test]
    fn test_extract_vocos_mel_48k_parity_against_exact_dft() {
        let n_frames = 8usize;
        let n_samples = n_frames * SVC_HOP_LENGTH;
        // Realistic broadband vocal-like signal (harmonic complex + soft breath floor)
        // so all 80 mel bands carry physical energy above the f32 FFT quantization floor.
        let mut rng = Rng::new(777);
        let mut audio = make_harmonic_tone(440.0, SVC_SAMPLE_RATE as u32, n_samples);
        for s in &mut audio {
            *s += 0.02 * rng.randn();
        }

        let (mel_fast, got_frames) = extract_vocos_mel_48k(&audio);
        assert_eq!(got_frames, n_frames);
        assert_eq!(mel_fast.len(), SVC_N_MELS * n_frames);
        assert!(mel_fast.iter().all(|v| v.is_finite()));

        // Independent exact f64 direct DFT reference matching python/mel.py.
        let pad = (SVC_N_FFT - SVC_HOP_LENGTH) / 2; // 392
        let x_pad = reflect_pad_1d(&audio, pad);
        let win = hann_window_periodic(SVC_N_FFT);
        let n_bins = SVC_N_FFT / 2 + 1;
        let fb = build_slaney_htk_mel_bank(
            SVC_N_MELS,
            SVC_N_FFT,
            SVC_SAMPLE_RATE,
            SVC_FMIN_HZ,
            SVC_FMAX_HZ,
        );

        let mut max_err = 0.0f64;
        for t in 0..n_frames {
            let base = t * SVC_HOP_LENGTH;
            let mut mags = vec![0.0f64; n_bins];
            for k in 0..n_bins {
                let mut re = 0.0f64;
                let mut im = 0.0f64;
                let ang_step = -TAU * (k as f64) / (SVC_N_FFT as f64);
                for n in 0..SVC_N_FFT {
                    let xn = (x_pad[base + n] as f64) * (win[n] as f64);
                    let ang = ang_step * (n as f64);
                    re += xn * ang.cos();
                    im += xn * ang.sin();
                }
                mags[k] = (re * re + im * im).sqrt();
            }
            for m in 0..SVC_N_MELS {
                let mut acc = 0.0f64;
                for k in 0..n_bins {
                    acc += (fb[m * n_bins + k] as f64) * mags[k];
                }
                let ref_val = acc.max(SVC_LOG_CLAMP_MIN as f64).ln();
                let got_val = mel_fast[m * n_frames + t] as f64;
                let err = (ref_val - got_val).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        assert!(
            max_err < 1e-4,
            "extract_vocos_mel_48k vs exact DFT max_err={max_err:.6e} >= 1e-4"
        );

        // Pure 440 Hz sine check: peak mel bin must correspond to ~440 Hz (HTK bin 11),
        // and shifting its formant by +12.0 st on Ursula's [40..18000 Hz] HTK grid must
        // land cleanly at the 880 Hz HTK mel bin!
        let sine_440: Vec<f32> = (0..SVC_SAMPLE_RATE / 4)
            .map(|i| 0.5 * (TAU * 440.0 * (i as f64) / (SVC_SAMPLE_RATE as f64)).sin() as f32)
            .collect();
        let (mut sine_mel, s_frames) = extract_vocos_mel_48k(&sine_440);
        assert_eq!(s_frames, 50);
        let mid_t = s_frames / 2;
        let peak_440 = (0..SVC_N_MELS)
            .max_by(|&a, &b| sine_mel[a * s_frames + mid_t].total_cmp(&sine_mel[b * s_frames + mid_t]))
            .unwrap_or(0);
        assert!(
            (10..=12).contains(&peak_440),
            "440 Hz sine peak mel bin should be ~11, got {peak_440}"
        );

        let sine_880: Vec<f32> = (0..SVC_SAMPLE_RATE / 4)
            .map(|i| 0.5 * (TAU * 880.0 * (i as f64) / (SVC_SAMPLE_RATE as f64)).sin() as f32)
            .collect();
        let (mel_880, _) = extract_vocos_mel_48k(&sine_880);
        let peak_880 = (0..SVC_N_MELS)
            .max_by(|&a, &b| mel_880[a * s_frames + mid_t].total_cmp(&mel_880[b * s_frames + mid_t]))
            .unwrap_or(0);

        apply_formant_shift_to_mel(&mut sine_mel, SVC_N_MELS, s_frames, 12.0);
        let peak_shifted = (0..SVC_N_MELS)
            .max_by(|&a, &b| sine_mel[a * s_frames + mid_t].total_cmp(&sine_mel[b * s_frames + mid_t]))
            .unwrap_or(0);
        assert!(
            (peak_shifted as isize - peak_880 as isize).abs() <= 1,
            "+12 st formant shift of 440 Hz mel (bin {peak_440}) should land on 880 Hz bin ({peak_880}), got {peak_shifted}"
        );
    }

    #[test]
    fn test_resample_and_f0_extraction_with_octave_glitch_suppression() {
        // 1. Resampling preserves 440 Hz pitch across 24 kHz, 44.1 kHz, and 96 kHz -> 48 kHz.
        for &src_sr in &[24_000u32, 44_100u32, 96_000u32] {
            let n_in = (src_sr as usize) / 4; // 0.25 s
            let sig = make_harmonic_tone(440.0, src_sr, n_in);
            let resampled = resample_linear_to_48k(&sig, src_sr);
            assert!(
                (resampled.len() as isize - 12_000).abs() <= 2,
                "src_sr={src_sr} expected ~12000 samples, got {}",
                resampled.len()
            );
            assert!(resampled.iter().all(|v| v.is_finite()));

            let f0 = extract_f0_200hz(&resampled, 50);
            let med = median_voiced_f0(&f0);
            assert!(
                (med - 440.0).abs() < 3.0,
                "src_sr={src_sr} resampled median F0 expected ~440 Hz, got {med:.2} Hz"
            );
        }

        // 2. Voiced-segment median smoothing suppresses injected octave glitches cleanly.
        let mut noisy_f0 = vec![0.0f32; 4];
        noisy_f0.extend(vec![220.0f32; 20]);
        noisy_f0.extend(vec![0.0f32; 4]);
        noisy_f0[10] = 440.0; // +1 octave glitch
        noisy_f0[15] = 110.0; // -1 octave glitch
        noisy_f0[16] = 110.0; // 2-frame -1 octave glitch
        let smoothed = smooth_voiced_f0_segments(&noisy_f0);
        assert!(smoothed[..4].iter().all(|&v| v == 0.0));
        assert!(smoothed[24..].iter().all(|&v| v == 0.0));
        for &v in &smoothed[4..24] {
            assert!(
                (v - 220.0).abs() < 1e-3,
                "octave glitch should be smoothed back to 220 Hz, got {v}"
            );
        }
    }

    #[test]
    fn test_convert_audio_svc_pitch_formant_carriers_and_shell_lora() {
        let vocoder = make_synthetic_svc_vocoder();
        let n_frames = 60usize; // 0.30 s @ 48 kHz
        let input = make_harmonic_tone(220.0, SVC_SAMPLE_RATE as u32, n_frames * SVC_HOP_LENGTH);

        // 1. Neutral baseline conversion
        let base_res = convert_audio_svc(&input, SVC_SAMPLE_RATE as u32, &vocoder, &SvcOptions::default())
            .expect("baseline SVC failed");
        assert_eq!(base_res.sample_rate, 48_000);
        assert_eq!(base_res.n_frames, n_frames);
        assert_eq!(base_res.samples.len(), n_frames * SVC_HOP_LENGTH);
        assert!(base_res.samples.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        assert!(base_res.mel_ms.is_finite() && base_res.mel_ms >= 0.0);
        assert!(base_res.f0_ms.is_finite() && base_res.f0_ms >= 0.0);
        assert!(base_res.vocode_ms.is_finite() && base_res.vocode_ms >= 0.0);
        assert!(base_res.elapsed_ms >= base_res.mel_ms + base_res.f0_ms + base_res.vocode_ms - 1.0);
        assert!(
            (base_res.median_src_f0_hz - 220.0).abs() < 3.0,
            "expected src F0 ~220 Hz, got {:.2}",
            base_res.median_src_f0_hz
        );
        assert!(
            (base_res.median_dst_f0_hz - 220.0).abs() < 3.0,
            "expected base dst F0 ~220 Hz, got {:.2}",
            base_res.median_dst_f0_hz
        );

        // 2. Pitch shift +5.0 st (220 Hz -> ~293.66 Hz) + formant shift +2.0 st
        let expected_dst_hz = 220.0 * 2.0_f32.powf(5.0 / 12.0);
        let pitch_only_opts = SvcOptions {
            pitch_shift_st: 5.0,
            formant_shift_st: 0.0,
            ..SvcOptions::default()
        };
        let pitch_only = convert_audio_svc(&input, SVC_SAMPLE_RATE as u32, &vocoder, &pitch_only_opts)
            .expect("pitch-only SVC failed");

        let shifted_opts = SvcOptions {
            pitch_shift_st: 5.0,
            formant_shift_st: 2.0,
            ..SvcOptions::default()
        };
        let shifted = convert_audio_svc(&input, SVC_SAMPLE_RATE as u32, &vocoder, &shifted_opts)
            .expect("pitch+formant SVC failed");
        assert_eq!(shifted.samples.len(), n_frames * SVC_HOP_LENGTH);
        assert!(shifted.samples.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        assert!(
            (shifted.median_dst_f0_hz - expected_dst_hz).abs() < 4.0,
            "expected dst F0 ~{expected_dst_hz:.2} Hz, got {:.2}",
            shifted.median_dst_f0_hz
        );

        // Verify the synthesized audio waveform ITSELF carries the shifted ~293.66 Hz F0!
        let measured_out_f0 = extract_f0_200hz(&shifted.samples, shifted.n_frames);
        let med_out_f0 = median_voiced_f0(&measured_out_f0);
        assert!(
            (med_out_f0 - expected_dst_hz).abs() < 12.0,
            "synthesized waveform F0 should shift to ~{expected_dst_hz:.2} Hz, measured {med_out_f0:.2} Hz"
        );
        assert!(
            max_abs_diff(&pitch_only.samples, &shifted.samples) > 1e-4,
            "formant_shift_st=+2.0 must measurably alter vocoded waveform"
        );

        // 3. Instrument carriers (Brass, Bowed, Reed) + phase_mod_noise + physics_preset + prompt
        let run_carrier = |mode: VocoderCarrierMode| -> Vec<f32> {
            let opts = SvcOptions {
                pitch_shift_st: 5.0,
                formant_shift_st: 2.0,
                carrier_mode: mode,
                phase_mod_noise: true,
                physics_preset: Some("vocal_silk".to_string()),
                prompt: Some("warm bright".to_string()),
                ..SvcOptions::default()
            };
            let res = convert_audio_svc(&input, SVC_SAMPLE_RATE as u32, &vocoder, &opts)
                .expect("carrier SVC failed");
            assert_eq!(res.samples.len(), n_frames * SVC_HOP_LENGTH);
            assert!(res.samples.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
            res.samples
        };
        let wav_brass = run_carrier(VocoderCarrierMode::Brass);
        let wav_bowed = run_carrier(VocoderCarrierMode::Bowed);
        let wav_reed = run_carrier(VocoderCarrierMode::Reed);

        assert!(max_abs_diff(&wav_brass, &shifted.samples) > 1e-4);
        assert!(max_abs_diff(&wav_bowed, &shifted.samples) > 1e-4);
        assert!(max_abs_diff(&wav_reed, &shifted.samples) > 1e-4);
        assert!(max_abs_diff(&wav_brass, &wav_bowed) > 1e-4);
        assert!(max_abs_diff(&wav_brass, &wav_reed) > 1e-4);
        assert!(max_abs_diff(&wav_bowed, &wav_reed) > 1e-4);

        // 4. Shell + embedded URSLORA1 fold leaves caller's &VoxVocosModel untouched and alters output.
        let mut shell = clone_shell_from_mono(&input, SVC_SAMPLE_RATE as u32, "svc_test_shell")
            .expect("clone shell failed");
        let rank = 2usize;
        let lora = UrsLora1 {
            header: UrsLora1Header {
                version: URSLORA1_VERSION,
                rank,
                alpha: 4.0,
                dim: vocoder.header.dim,
                hidden_dim: vocoder.header.hidden_dim,
                n_blocks: vocoder.header.n_blocks,
                n_adapters: 1,
                flags: 0,
            },
            records: vec![UrsLora1Record {
                block_idx: 0,
                layer_id: URSLORA1_LAYER_PWCONV1,
                in_features: vocoder.header.dim,
                out_features: vocoder.header.hidden_dim,
                lora_a: vec![0.25f32; rank * vocoder.header.dim],
                lora_b: vec![0.25f32; vocoder.header.hidden_dim * rank],
            }],
            sha256: [0u8; 32],
        };
        let lora_bytes = lora.to_bytes().expect("serialize URSLORA1");
        shell.lora_blocks.push(base64_encode(&lora_bytes));
        shell.integrity_sha256 = shell.compute_integrity_sha256().expect("re-seal shell");

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let shell_tmp = std::env::temp_dir().join(format!("ursula_svc_test_{nanos}.shell"));
        shell.save_shell(&shell_tmp).expect("save temp shell");

        let before_w0 = vocoder.blocks[0].pwconv1.weight[0].to_bits();
        let shell_res = convert_audio_svc(
            &input,
            SVC_SAMPLE_RATE as u32,
            &vocoder,
            &SvcOptions {
                shell_path: Some(shell_tmp.to_string_lossy().into_owned()),
                ..SvcOptions::default()
            },
        )
        .expect("shell+LoRA SVC failed");
        let _ = std::fs::remove_file(&shell_tmp);

        assert_eq!(
            vocoder.blocks[0].pwconv1.weight[0].to_bits(),
            before_w0,
            "convert_audio_svc must not mutate caller's VoxVocosModel"
        );
        assert!(shell_res.samples.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        assert!(
            max_abs_diff(&base_res.samples, &shell_res.samples) > 1e-4,
            "shell sliders + URSLORA1 must measurably alter SVC output"
        );

        // 5. Error paths fail cleanly without panicking.
        assert!(convert_audio_svc(&[], 48_000, &vocoder, &SvcOptions::default()).is_err());
        assert!(convert_audio_svc(&input, 0, &vocoder, &SvcOptions::default()).is_err());
        assert!(convert_audio_svc(
            &input,
            48_000,
            &vocoder,
            &SvcOptions {
                physics_preset: Some("nonexistent_preset".to_string()),
                ..SvcOptions::default()
            }
        )
        .is_err());
    }

    #[test]
    fn test_parallel_100hz_f0_accuracy_steady_and_glide() {
        let sr = SVC_SAMPLE_RATE as u32;
        let sr_f = SVC_SAMPLE_RATE as f64;
        // 200 fine frames (1.0 s) => 100 coarse 100 Hz frames (>= 32 -> exercises 4-thread scope).
        let n_frames = 200usize;
        let n_samples = n_frames * SVC_HOP_LENGTH;

        // 1. Steady 220 Hz 8-harmonic complex -> < 15 cents on every interior frame.
        let steady = make_harmonic_tone(220.0, sr, n_samples);
        let f0_steady = extract_f0_200hz(&steady, n_frames);
        assert_eq!(f0_steady.len(), n_frames);
        let mut max_steady_cents = 0.0f64;
        for (t, &f) in f0_steady.iter().enumerate().take(n_frames - 10).skip(10) {
            assert!(f > 0.0, "steady 220 Hz frame {t} unexpectedly unvoiced");
            let cents = (1200.0 * ((f as f64) / 220.0).log2()).abs();
            if cents > max_steady_cents {
                max_steady_cents = cents;
            }
        }
        assert!(
            max_steady_cents < 15.0,
            "parallel 100 Hz F0 steady 220 Hz max error = {max_steady_cents:.2} cents >= 15 cents"
        );

        // 2. Smooth harmonic glide 220 Hz -> 330 Hz (+7.02 st over 1.0 s) -> < 15 cents across
        //    both even (100 Hz tracked) and odd (200 Hz voiced-aware interpolated) frames!
        let f_start = 220.0f64;
        let f_end = 330.0f64;
        let dur_s = (n_samples as f64) / sr_f;
        let mut glide = vec![0.0f32; n_samples];
        let mut phase = 0.0f64;
        for (i, dst) in glide.iter_mut().enumerate() {
            let t_s = (i as f64) / sr_f;
            let inst_f0 = f_start * (f_end / f_start).powf(t_s / dur_s);
            let mut acc = 0.0f64;
            for h in 1..=6 {
                let hf = (h as f64) * inst_f0;
                if hf < 0.45 * sr_f {
                    acc += (1.0 / (h as f64).powf(1.1)) * ((h as f64) * phase).sin();
                }
            }
            *dst = (0.30 * acc) as f32;
            phase += TAU * inst_f0 / sr_f;
        }

        let f0_glide = extract_f0_200hz(&glide, n_frames);
        assert_eq!(f0_glide.len(), n_frames);
        let mut max_glide_cents = 0.0f64;
        let mut max_odd_glide_cents = 0.0f64;
        for (t, &f) in f0_glide.iter().enumerate().take(n_frames - 15).skip(15) {
            assert!(f > 0.0, "glide frame {t} unexpectedly unvoiced");
            let center_s = ((t * SVC_HOP_LENGTH + SVC_HOP_LENGTH / 2) as f64) / sr_f;
            let expected_hz = f_start * (f_end / f_start).powf(center_s / dur_s);
            let cents = (1200.0 * ((f as f64) / expected_hz).log2()).abs();
            if cents > max_glide_cents {
                max_glide_cents = cents;
            }
            if t % 2 == 1 && cents > max_odd_glide_cents {
                max_odd_glide_cents = cents;
            }
        }
        assert!(
            max_glide_cents < 15.0,
            "parallel 100 Hz F0 glide max error = {max_glide_cents:.2} cents >= 15 cents (odd={max_odd_glide_cents:.2})"
        );

        // 3. Unvoiced boundaries: silence -> 220 Hz -> silence -> 440 Hz -> silence
        //    (160 fine frames => 80 coarse frames -> parallel path; no pitch smearing across silence).
        let seg_frames = 32usize;
        let seg_samples = seg_frames * SVC_HOP_LENGTH;
        let mut burst = Vec::with_capacity(5 * seg_samples);
        burst.extend(vec![0.0f32; seg_samples]);
        burst.extend(make_harmonic_tone(220.0, sr, seg_samples));
        burst.extend(vec![0.0f32; seg_samples]);
        burst.extend(make_harmonic_tone(440.0, sr, seg_samples));
        burst.extend(vec![0.0f32; seg_samples]);

        let f0_burst = extract_f0_200hz(&burst, 5 * seg_frames);
        // Middle of silent gaps must be strictly unvoiced (0.0).
        for &t in &[10usize, 15, 20, 74, 80, 86, 140, 145, 150] {
            assert_eq!(f0_burst[t], 0.0, "silent frame {t} must remain unvoiced");
        }
        // Middle of 220 Hz and 440 Hz bursts must track within 15 cents without smearing.
        for t in (seg_frames + 8)..(2 * seg_frames - 8) {
            let cents = (1200.0 * ((f0_burst[t] as f64) / 220.0).log2()).abs();
            assert!(cents < 15.0, "220 Hz burst frame {t} err={cents:.2} cents");
        }
        for t in (3 * seg_frames + 8)..(4 * seg_frames - 8) {
            let cents = (1200.0 * ((f0_burst[t] as f64) / 440.0).log2()).abs();
            assert!(cents < 15.0, "440 Hz burst frame {t} err={cents:.2} cents");
        }
    }

    #[test]
    fn test_extract_vocos_mel_128_nfft2048_and_svc_roundtrip() {
        // 1. Verify 128-mel / n_fft=2048 / hop=240 / pad=904 / fmin=40 / fmax=20000
        //    against an independent f64 direct DFT reference (matching python/mel_128.py).
        let n_frames = 6usize;
        let n_samples = n_frames * SVC_HOP_LENGTH;
        let mut rng = Rng::new(2048);
        let mut audio = make_harmonic_tone(440.0, SVC_SAMPLE_RATE as u32, n_samples);
        for s in &mut audio {
            *s += 0.02 * rng.randn();
        }

        let (mel_128, got_frames) = extract_vocos_mel_48k_ex(
            &audio,
            SVC_SAMPLE_RATE,
            SVC_N_MELS_128,
            SVC_N_FFT_128,
            SVC_HOP_LENGTH,
            SVC_FMIN_HZ,
            SVC_FMAX_128_HZ,
        );
        assert_eq!(got_frames, n_frames);
        assert_eq!(mel_128.len(), SVC_N_MELS_128 * n_frames);
        assert!(mel_128.iter().all(|v| v.is_finite()));

        let pad = (SVC_N_FFT_128 - SVC_HOP_LENGTH) / 2; // 904
        assert_eq!(pad, 904);
        let x_pad = reflect_pad_1d(&audio, pad);
        let win = hann_window_periodic(SVC_N_FFT_128);
        let n_bins = SVC_N_FFT_128 / 2 + 1; // 1025
        let fb = build_slaney_htk_mel_bank(
            SVC_N_MELS_128,
            SVC_N_FFT_128,
            SVC_SAMPLE_RATE,
            SVC_FMIN_HZ,
            SVC_FMAX_128_HZ,
        );

        let mut max_err = 0.0f64;
        for t in 0..n_frames {
            let base = t * SVC_HOP_LENGTH;
            let mut mags = vec![0.0f64; n_bins];
            for k in 0..n_bins {
                let mut re = 0.0f64;
                let mut im = 0.0f64;
                let ang_step = -TAU * (k as f64) / (SVC_N_FFT_128 as f64);
                for n in 0..SVC_N_FFT_128 {
                    let xn = (x_pad[base + n] as f64) * (win[n] as f64);
                    let ang = ang_step * (n as f64);
                    re += xn * ang.cos();
                    im += xn * ang.sin();
                }
                mags[k] = (re * re + im * im).sqrt();
            }
            for m in 0..SVC_N_MELS_128 {
                let mut acc = 0.0f64;
                for k in 0..n_bins {
                    acc += (fb[m * n_bins + k] as f64) * mags[k];
                }
                let ref_val = acc.max(SVC_LOG_CLAMP_MIN as f64).ln();
                let got_val = mel_128[m * n_frames + t] as f64;
                let err = (ref_val - got_val).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        assert!(
            max_err < 1e-4,
            "128-mel n_fft=2048 vs exact DFT max_err={max_err:.6e} >= 1e-4"
        );

        // 2. End-to-end convert_audio_svc with synthetic VOXVOC02 (n_mels=128, n_fft=2048, flags=15).
        let flags_15 = FLAG_CARRIER_COVERAGE_MASK
            | FLAG_NOISE_RESIDUAL_WEIGHT
            | FLAG_LF_CARRIER
            | FLAG_PHASE_MOD_NOISE;
        assert_eq!(flags_15, 15);
        let mut vocoder_128 = make_synthetic_svc_vocoder_ex(SVC_N_MELS_128, SVC_N_FFT_128, flags_15);
        // At n_fft=2048 (df=23.4375 Hz), Hann mainlobes are 2x narrower than n_fft=1024 while
        // there are 2x as many HF noise bins above n_harmonics * F0; give the synthetic head a
        // realistic vocal spectral rolloff (and sub-180 Hz DC rolloff) so harmonic pitch stands
        // cleanly above MPM's voicing clarity threshold.
        let bin_hz = (SVC_SAMPLE_RATE as f32) / (SVC_N_FFT_128 as f32);
        for k in 0..n_bins {
            let f_hz = (k as f32) * bin_hz;
            let frac = (k as f32) / ((n_bins - 1) as f32);
            vocoder_128.head.bias[k] = if f_hz < 180.0 {
                -5.0
            } else {
                0.4 - 9.0 * frac
            };
        }

        let svc_frames = 50usize; // 0.25 s @ 48 kHz
        let input = make_harmonic_tone(220.0, SVC_SAMPLE_RATE as u32, svc_frames * SVC_HOP_LENGTH);
        let base_res = convert_audio_svc(
            &input,
            SVC_SAMPLE_RATE as u32,
            &vocoder_128,
            &SvcOptions::default(),
        )
        .expect("128-mel baseline SVC failed");
        assert_eq!(base_res.sample_rate, 48_000);
        assert_eq!(base_res.n_frames, svc_frames);
        assert_eq!(base_res.samples.len(), svc_frames * SVC_HOP_LENGTH);
        assert!(base_res.samples.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        assert!(
            (base_res.median_src_f0_hz - 220.0).abs() < 3.0,
            "128-mel SVC expected src F0 ~220 Hz, got {:.2}",
            base_res.median_src_f0_hz
        );

        let shifted_opts = SvcOptions {
            pitch_shift_st: 5.0,
            formant_shift_st: 2.0,
            phase_mod_noise: true,
            ..SvcOptions::default()
        };
        let shifted = convert_audio_svc(
            &input,
            SVC_SAMPLE_RATE as u32,
            &vocoder_128,
            &shifted_opts,
        )
        .expect("128-mel pitch+formant SVC failed");
        let expected_dst_hz = 220.0 * 2.0_f32.powf(5.0 / 12.0);
        assert_eq!(shifted.samples.len(), svc_frames * SVC_HOP_LENGTH);
        assert!(shifted.samples.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        assert!(
            (shifted.median_dst_f0_hz - expected_dst_hz).abs() < 4.0,
            "128-mel SVC expected dst F0 ~{expected_dst_hz:.2} Hz, got {:.2}",
            shifted.median_dst_f0_hz
        );
        let measured_out_f0 = extract_f0_200hz(&shifted.samples, shifted.n_frames);
        let med_out_f0 = median_voiced_f0(&measured_out_f0);
        assert!(
            (med_out_f0 - expected_dst_hz).abs() < 12.0,
            "128-mel SVC synthesized F0 should shift to ~{expected_dst_hz:.2} Hz, measured {med_out_f0:.2} Hz"
        );
        assert!(
            max_abs_diff(&base_res.samples, &shifted.samples) > 1e-4,
            "128-mel SVC pitch+formant shift must measurably alter output"
        );
    }
}
