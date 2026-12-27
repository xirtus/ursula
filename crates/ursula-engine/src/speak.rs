//! `ursula speak` — Offline, zero-dependency, pure-Rust 48 kHz talking-voice CLI
//! chaining all 4 verified Ursula speech binaries:
//!
//! 1. **C1 (`URSSPK01`)** — `Ursspk01ModelFile` ECAPA-Tiny speaker encoder on exact
//!    48 kHz HTK Slaney 80-mel features (`n_fft=1024, hop=240, fmin=40, fmax=18000`).
//! 2. **C3 (`VOXSPK01`)** — `Voxspk01ModelFile` causal phoneme→prosody predictor
//!    yielding `dur_log`, `log_f0`, `vuv_logit`, `energy`, and 80-mel guidance.
//! 3. **Flow (`SPKFLOW1`)** — `SpeechFlow128ModelFile` RoPE-Conformer Sway-ODE
//!    flow matcher (`euler`/`rk2`, optional CFG) yielding denormalized `[n_mels, T]`.
//! 4. **Vocoder (`VOXVOC01`/`VOXVOC02`)** — `VoxVocosModel` HNM-Vocos waveform
//!    synthesizer yielding 48 kHz mono PCM from channel-major `[n_mels, T]` + `f0_hz`.
//!
//! Zero external crates; reuses `g2p`, `wav`, `vocos::stft_reflect`, and `json`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::g2p;
use crate::json::{self, Value as JsonValue};
use crate::speech_flow::{OdeSolver, SpeechFlow128ModelFile, SPKFLOW1_DEFAULT_SWAY_COEF};
use crate::speech_prosody::{VoxSpeechOutput, Voxspk01ModelFile};
use crate::vocos::{stft_reflect, VocoderCarrierMode, VoxVocosModel};
use crate::voice_dna::{Ursspk01ModelFile, VOICE_DNA_DIM};
use crate::wav::{read_wav_all, write_wav_mono_format, WavFormat};

/// Native speech pipeline sample rate in Hz.
pub const SPEAK_SAMPLE_RATE: u32 = 48_000;
/// Hop length in samples (`240 / 48000 = 0.005 s` = 5 ms per frame).
pub const SPEAK_HOP_LENGTH: usize = 240;
/// Frame step duration in seconds (`0.005 s` exact).
pub const SPEAK_FRAME_DT_S: f64 = 0.005;
/// STFT size for 80-mel HTK Slaney speaker encoder input.
pub const SPEAK_N_FFT_80: usize = 1024;
/// Number of mel bands for `URSSPK01` speaker encoder input.
pub const SPEAK_N_MELS_80: usize = 80;
/// Minimum HTK mel frequency in Hz for 80-mel extractor.
pub const SPEAK_FMIN_80: f32 = 40.0;
/// Maximum HTK mel frequency in Hz for 80-mel extractor.
pub const SPEAK_FMAX_80: f32 = 18_000.0;
/// Floor before natural log matching `train_ursula_uni_speech_cuda.py::LOG_CLAMP_MIN`.
pub const SPEAK_LOG_CLAMP_MIN: f32 = 1e-5;

/// Exact 42-entry ARPAbet table matching `train_ursula_uni_speech_cuda.py::_ARPABET_TO_ID`.
///
/// NOTE: This ordering differs intentionally from `g2p::PHONEMES` (where `sil=0, br=1, ...`).
/// All bridges go through canonical lowercase ARPAbet strings via [`arpabet_symbol_to_spk_id`].
pub const SPK_ARPABET: [&str; 42] = [
    "aa", "ae", "ah", "ao", "aw", "ay", "b", "ch", "d", "dh", "eh", "er", "ey", "f", "g", "hh",
    "ih", "iy", "jh", "k", "l", "m", "n", "ng", "ow", "oy", "p", "r", "s", "sh", "t", "th", "uh",
    "uw", "v", "w", "y", "z", "zh", "sil", "sp", "br",
];

pub const SPK_SIL_ID: u32 = 39;
pub const SPK_SP_ID: u32 = 40;
pub const SPK_BR_ID: u32 = 41;

/// Map any ARPAbet / `g2p.rs` phoneme symbol (case-insensitive, optional stress digits)
/// to its exact `VOXSPK01`/`SPKFLOW1` integer ID (`0..=41`).
pub fn arpabet_symbol_to_spk_id(sym: &str) -> u32 {
    let trimmed = sym.trim().trim_end_matches(|c: char| c.is_ascii_digit());
    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "" | "sil" | "silence" => SPK_SIL_ID,
        "sp" | "pau" | "pause" => SPK_SP_ID,
        "br" | "breath" => SPK_BR_ID,
        // `g2p.rs` emits unstressed reduced schwa `ax`; speech `_ARPABET_TO_ID` folds it to `AH` (2).
        "ax" => 2,
        "h" => 15, // hh
        other => SPK_ARPABET
            .iter()
            .position(|&p| p == other)
            .map(|i| i as u32)
            .unwrap_or(SPK_SIL_ID),
    }
}

/// Map a `g2p::PHONEMES` integer ID (`0..=41`) to its exact `VOXSPK01`/`SPKFLOW1` ID (`0..=41`)
/// via canonical lowercase ARPAbet symbol strings.
pub fn g2p_id_to_spk_id(g2p_id: usize) -> u32 {
    arpabet_symbol_to_spk_id(g2p::id_to_phoneme(g2p_id))
}

/// Return the canonical lowercase ARPAbet symbol for a `VOXSPK01`/`SPKFLOW1` ID (`0..=41`).
#[inline]
pub fn spk_id_to_arpabet(spk_id: u32) -> &'static str {
    SPK_ARPABET
        .get(spk_id as usize)
        .copied()
        .unwrap_or("sil")
}

/// Maximum leading silence duration in seconds (16 frames @ 5 ms).
pub const SPEAK_MAX_LEADING_SIL_S: f32 = 0.080;
/// Maximum trailing silence duration in seconds (24 frames @ 5 ms).
pub const SPEAK_MAX_TRAILING_SIL_S: f32 = 0.120;
/// Realistic speech F0 floor in Hz.
pub const SPEAK_F0_MIN_HZ: f32 = 75.0;
/// Realistic speech F0 ceiling in Hz.
pub const SPEAK_F0_MAX_HZ: f32 = 420.0;
/// Soft pitch-excursion ceiling around utterance median / `--ref-f0-hz` (in octaves).
const SPEAK_F0_SOFT_DEV_OCT: f32 = 0.75;

/// Returns `true` if the `SPKFLOW1`/`VOXSPK01` phoneme ID is a vowel or diphthong.
#[inline]
pub fn is_spk_vowel_id(id: u32) -> bool {
    matches!(id, 0 | 1 | 2 | 3 | 4 | 5 | 10 | 11 | 12 | 16 | 17 | 24 | 25 | 32 | 33)
}

/// Returns `true` if the `SPKFLOW1`/`VOXSPK01` phoneme ID is a plosive/stop (`b,d,g,k,p,t`).
#[inline]
pub fn is_spk_stop_id(id: u32) -> bool {
    matches!(id, 6 | 8 | 14 | 19 | 26 | 30)
}

/// Returns `true` if the `SPKFLOW1`/`VOXSPK01` phoneme ID is a fricative, affricate,
/// nasal, liquid, or glide.
#[inline]
pub fn is_spk_continuant_id(id: u32) -> bool {
    matches!(
        id,
        7 | 9 | 13 | 15 | 18 | 20 | 21 | 22 | 23 | 27 | 28 | 29 | 31 | 34 | 35 | 36 | 37 | 38
    )
}

/// Base-rate (`1.0x`) phonetic-class duration bounds `(min_s, max_s, default_s)`.
#[inline]
fn phoneme_duration_bounds(pid: u32, stress_id: u32) -> (f32, f32, f32) {
    if is_spk_vowel_id(pid) {
        if stress_id == 1 {
            (0.075, 0.550, 0.090)
        } else if stress_id == 2 {
            (0.065, 0.550, 0.075)
        } else {
            (0.055, 0.550, 0.065)
        }
    } else if is_spk_stop_id(pid) {
        (0.025, 0.065, 0.045)
    } else if is_spk_continuant_id(pid) {
        (0.045, 0.550, 0.055)
    } else {
        (0.015, 0.550, 0.060)
    }
}

/// Smooth contiguous voiced `f0_hz` runs with a 5-frame triangular kernel `[1, 2, 3, 2, 1]`
/// in log-Hz space, preserving unvoiced `0.0` gates and never bleeding across unvoiced gaps.
fn smooth_voiced_f0_hz(f0_hz: &mut [f32], vuv: &[f32]) {
    const WEIGHTS: [f32; 5] = [1.0, 2.0, 3.0, 2.0, 1.0];
    let n = f0_hz.len().min(vuv.len());
    let mut i = 0usize;
    while i < n {
        if vuv[i] <= 0.0 || f0_hz[i] <= 0.0 || !f0_hz[i].is_finite() {
            f0_hz[i] = 0.0;
            i += 1;
            continue;
        }
        let run_start = i;
        while i < n && vuv[i] > 0.0 && f0_hz[i] > 0.0 && f0_hz[i].is_finite() {
            i += 1;
        }
        let run_end = i;
        let run_len = run_end - run_start;
        if run_len <= 1 {
            f0_hz[run_start] = f0_hz[run_start].clamp(SPEAK_F0_MIN_HZ, SPEAK_F0_MAX_HZ);
            continue;
        }
        let log_run: Vec<f32> = f0_hz[run_start..run_end].iter().map(|&f| f.ln()).collect();
        for local_t in 0..run_len {
            let mut acc = 0.0_f32;
            let mut w_sum = 0.0_f32;
            for (k_idx, &w) in WEIGHTS.iter().enumerate() {
                let offset = k_idx as isize - 2;
                let neighbor = local_t as isize + offset;
                if neighbor >= 0 && (neighbor as usize) < run_len {
                    acc += w * log_run[neighbor as usize];
                    w_sum += w;
                }
            }
            f0_hz[run_start + local_t] =
                (acc / w_sum).exp().clamp(SPEAK_F0_MIN_HZ, SPEAK_F0_MAX_HZ);
        }
    }
}

/// Returns `true` if the `SPKFLOW1`/`VOXSPK01` phoneme ID is strictly unvoiced or pause.
#[inline]
pub fn is_spk_unvoiced_id(id: u32) -> bool {
    matches!(
        id,
        7  // ch
        | 13 // f
        | 15 // hh
        | 19 // k
        | 26 // p
        | 28 // s
        | 29 // sh
        | 30 // t
        | 31 // th
        | SPK_SIL_ID
        | SPK_SP_ID
        | SPK_BR_ID
    )
}

/// Convert raw English text into `(phoneme_ids, stress_ids)` in the exact
/// `VOXSPK01`/`SPKFLOW1` token space, reusing `g2p::word_to_phonemes`.
pub fn text_to_spk_tokens(text: &str) -> (Vec<u32>, Vec<u32>) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return (vec![SPK_SIL_ID], vec![0]);
    }

    let mut ph_ids: Vec<u32> = Vec::with_capacity(trimmed.len() + 4);
    let mut st_ids: Vec<u32> = Vec::with_capacity(trimmed.len() + 4);
    ph_ids.push(SPK_SIL_ID);
    st_ids.push(0);

    for raw_tok in trimmed.split_whitespace() {
        let lower_alpha: String = raw_tok
            .chars()
            .filter(|c| c.is_ascii_alphabetic() || *c == '\'')
            .map(|c| c.to_ascii_lowercase())
            .collect();
        let is_func = g2p::is_reduced_function_word(&lower_alpha);
        let word_phs = g2p::word_to_phonemes(raw_tok);

        let mut assigned_primary = false;
        for &sym in &word_phs {
            let pid = arpabet_symbol_to_spk_id(sym);
            let stress = if is_spk_vowel_id(pid) {
                if is_func {
                    0
                } else if !assigned_primary {
                    assigned_primary = true;
                    1
                } else {
                    2
                }
            } else {
                0
            };
            ph_ids.push(pid);
            st_ids.push(stress);
        }

        let last_ch = raw_tok.chars().last();
        match last_ch {
            Some('.' | '!' | '?') => {
                if ph_ids.last() != Some(&SPK_SIL_ID) {
                    ph_ids.push(SPK_SIL_ID);
                    st_ids.push(0);
                }
            }
            Some(',' | ';' | ':' | '\u{2014}' | '\u{2013}') => {
                if ph_ids.last() != Some(&SPK_SP_ID) && ph_ids.last() != Some(&SPK_SIL_ID) {
                    ph_ids.push(SPK_SP_ID);
                    st_ids.push(0);
                }
            }
            _ => {}
        }
    }

    if ph_ids.last() != Some(&SPK_SIL_ID) {
        ph_ids.push(SPK_SIL_ID);
        st_ids.push(0);
    }

    (ph_ids, st_ids)
}

/// Canonical 8-D emotion vector matching `train_ursula_uni_speech_cuda.py::_EMOTION_TO_VEC`.
pub fn emotion_to_vec(emotion: &str) -> Result<[f32; 8], String> {
    match emotion.trim().to_ascii_lowercase().as_str() {
        "neutral" => Ok([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "happy" => Ok([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "sad" => Ok([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "angry" => Ok([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "fearful" => Ok([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
        "surprised" => Ok([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        "calm" => Ok([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        "whisper" => Ok([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 1.0]),
        other => Err(format!(
            "unsupported --emotion '{}' (expected neutral|happy|sad|angry|fearful|surprised|whisper|calm)",
            other
        )),
    }
}

/// Infer `VOXSPK01` `sentence_kind_id` (`0..=5`) matching `_infer_sentence_kind_id`.
pub fn infer_sentence_kind_id(text: &str, emotion: &str) -> u32 {
    let em = emotion.trim().to_ascii_lowercase();
    let t = text.trim();
    if em == "whisper" {
        3
    } else if t.ends_with('?') {
        1
    } else if t.ends_with('!') {
        2
    } else if em == "angry" {
        4
    } else if t.len() > 120 {
        5
    } else {
        0
    }
}

#[inline]
fn hz_to_mel_htk(f_hz: f64) -> f64 {
    2595.0 * (1.0 + f_hz / 700.0).log10()
}

#[inline]
fn mel_to_hz_htk(mel: f64) -> f64 {
    700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0)
}

/// Build an exact HTK Slaney mel filterbank `[n_mels, n_fft / 2 + 1]` matching
/// `train_ursula_uni_speech_cuda.py::build_mel_filterbank_htk_slaney`.
pub fn build_mel_filterbank_htk_slaney(
    sr: u32,
    n_fft: usize,
    n_mels: usize,
    fmin: f32,
    fmax: f32,
) -> Vec<f32> {
    let n_bins = n_fft / 2 + 1;
    let m_min = hz_to_mel_htk(fmin as f64);
    let m_max = hz_to_mel_htk(fmax as f64);
    let mut f_pts = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let u = (i as f64) / ((n_mels + 1) as f64);
        f_pts.push(mel_to_hz_htk(m_min + (m_max - m_min) * u));
    }
    let nyquist = (sr as f64) * 0.5;
    let mut fb = vec![0.0_f32; n_mels * n_bins];
    for m in 0..n_mels {
        let f_left = f_pts[m];
        let f_center = f_pts[m + 1];
        let f_right = f_pts[m + 2];
        let enorm = 2.0 / (f_right - f_left).max(1e-12);
        let row = &mut fb[m * n_bins..(m + 1) * n_bins];
        for (k, slot) in row.iter_mut().enumerate() {
            let freq = nyquist * (k as f64) / ((n_bins - 1) as f64);
            let lower = (freq - f_left) / (f_center - f_left).max(1e-12);
            let upper = (f_right - freq) / (f_right - f_center).max(1e-12);
            let tri = lower.min(upper).max(0.0);
            *slot = (tri * enorm) as f32;
        }
    }
    fb
}

/// Linear mono resampler from `src_sr` to `dst_sr`.
pub fn resample_linear(samples: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if samples.is_empty() || src_sr == 0 || dst_sr == 0 {
        return Vec::new();
    }
    if src_sr == dst_sr {
        return samples.to_vec();
    }
    let ratio = (src_sr as f64) / (dst_sr as f64);
    let out_len = (((samples.len() as f64) * (dst_sr as f64) / (src_sr as f64)).round() as usize)
        .max(1);
    let last = samples.len() - 1;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        let idx = (pos.floor() as usize).min(last);
        let frac = (pos - idx as f64) as f32;
        let a = samples[idx];
        let b = samples[(idx + 1).min(last)];
        out.push(a + (b - a) * frac);
    }
    out
}

/// Extract exact 48 kHz HTK Slaney log-mel `[80, n_frames]` (channel-major) matching
/// `train_ursula_uni_speech_cuda.py::MelSpectrogramTorch` (`n_fft=1024, hop=240,
/// fmin=40, fmax=18000, periodic Hann, reflect pad, log(max(mel, 1e-5))`).
pub fn extract_mel_80_48k(samples_mono: &[f32], src_sr: u32) -> Result<(Vec<f32>, usize), String> {
    if samples_mono.is_empty() {
        return Err("reference audio is empty".to_string());
    }
    if src_sr == 0 {
        return Err("reference audio has invalid sample rate 0".to_string());
    }
    let wav_48k = resample_linear(samples_mono, src_sr, SPEAK_SAMPLE_RATE);
    let n_frames = wav_48k.len() / SPEAK_HOP_LENGTH;
    if n_frames == 0 {
        return Err(format!(
            "reference audio too short ({} samples @ 48 kHz; need >= {})",
            wav_48k.len(),
            SPEAK_HOP_LENGTH
        ));
    }
    let trimmed = &wav_48k[..n_frames * SPEAK_HOP_LENGTH];
    let (spec_re, spec_im) = stft_reflect(trimmed, SPEAK_N_FFT_80, SPEAK_HOP_LENGTH);
    let n_bins = SPEAK_N_FFT_80 / 2 + 1;
    let fb = build_mel_filterbank_htk_slaney(
        SPEAK_SAMPLE_RATE,
        SPEAK_N_FFT_80,
        SPEAK_N_MELS_80,
        SPEAK_FMIN_80,
        SPEAK_FMAX_80,
    );

    let mut mag = vec![0.0_f32; n_bins * n_frames];
    for i in 0..(n_bins * n_frames) {
        let re = spec_re[i];
        let im = spec_im[i];
        mag[i] = (re * re + im * im).sqrt();
    }

    let mut mel = vec![0.0_f32; SPEAK_N_MELS_80 * n_frames];
    for m in 0..SPEAK_N_MELS_80 {
        let fb_row = &fb[m * n_bins..(m + 1) * n_bins];
        let out_row = &mut mel[m * n_frames..(m + 1) * n_frames];
        for k in 0..n_bins {
            let w = fb_row[k];
            if w == 0.0 {
                continue;
            }
            let mag_row = &mag[k * n_frames..(k + 1) * n_frames];
            for t in 0..n_frames {
                out_row[t] += w * mag_row[t];
            }
        }
        for v in out_row.iter_mut() {
            let clamped = if v.is_finite() {
                v.max(SPEAK_LOG_CLAMP_MIN)
            } else {
                SPEAK_LOG_CLAMP_MIN
            };
            *v = clamped.ln();
        }
    }

    Ok((mel, n_frames))
}

/// Lightweight autocorrelation median-F0 estimator for reference voice inspection (`65..=450 Hz`).
pub fn estimate_median_f0_hz(samples_mono: &[f32], src_sr: u32) -> Option<f32> {
    if samples_mono.is_empty() || src_sr < 4_000 {
        return None;
    }
    let wav = if src_sr > 16_000 {
        resample_linear(samples_mono, src_sr, 16_000)
    } else {
        samples_mono.to_vec()
    };
    let sr = if src_sr > 16_000 { 16_000usize } else { src_sr as usize };
    let win = (sr * 40) / 1000; // 40 ms
    let hop = (sr * 20) / 1000; // 20 ms
    let min_lag = (sr / 450).max(2);
    let max_lag = sr / 65;
    if wav.len() < win || max_lag >= win {
        return None;
    }

    let mut pitches = Vec::new();
    let mut start = 0usize;
    while start + win <= wav.len() {
        let seg = &wav[start..start + win];
        let energy: f32 = seg.iter().map(|s| s * s).sum();
        let rms = (energy / win as f32).sqrt();
        if rms > 0.015 {
            let mut best_lag = 0usize;
            let mut best_corr = 0.0_f32;
            let mut e0 = 0.0_f32;
            for &s in seg {
                e0 += s * s;
            }
            for lag in min_lag..=max_lag {
                let n = win - lag;
                let mut acc = 0.0_f32;
                let mut e1 = 0.0_f32;
                for i in 0..n {
                    acc += seg[i] * seg[i + lag];
                    e1 += seg[i + lag] * seg[i + lag];
                }
                let denom = (e0 * e1).sqrt().max(1e-8);
                let norm = acc / denom;
                if norm > best_corr {
                    best_corr = norm;
                    best_lag = lag;
                }
            }
            if best_corr > 0.55 && best_lag >= min_lag {
                pitches.push(sr as f32 / best_lag as f32);
            }
        }
        start += hop;
    }

    if pitches.is_empty() {
        return None;
    }
    pitches.sort_by(|a, b| a.total_cmp(b));
    Some(pitches[pitches.len() / 2])
}

/// Uniform unit-norm fallback speaker embedding when `--ref` is omitted / `--default-speaker`.
pub fn default_speaker_embedding() -> [f32; VOICE_DNA_DIM] {
    let v = 1.0_f32 / (VOICE_DNA_DIM as f32).sqrt();
    [v; VOICE_DNA_DIM]
}

/// Contiguous phoneme timing segment measured in 5 ms frames (`48 kHz / hop=240`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhoneSegment {
    pub spk_id: u32,
    pub start_frame: usize,
    pub end_frame: usize,
}

/// Frame-expanded conditioning tensors ready for `SpeechFlow128ModelFile::sample_sway`.
#[derive(Clone, Debug)]
pub struct ExpandedFrames {
    pub n_frames: usize,
    pub frame_ph: Vec<u32>,
    pub frame_st: Vec<u32>,
    pub f0_hz: Vec<f32>,
    pub vuv: Vec<f32>,
    pub energy: Vec<f32>,
    pub segments: Vec<PhoneSegment>,
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp())
}

/// Expand `VOXSPK01` per-phoneme prosody predictions into frame-level tensors at `200 Hz`
/// (`0.005 s` per frame):
/// - Caps leading `sil` at `<= 0.080 s` and trailing `sil` at `<= 0.120 s`.
/// - Applies phonetic-class duration floors/bounds (vowels/diphthongs `>= 0.075 s` primary
///   stressed / `>= 0.065 s` secondary / `>= 0.055 s` unstressed, fricatives/affricates/
///   nasals/liquids/glides `>= 0.045 s`, stops `0.025–0.065 s`), scaled by `1.0 / speaking_rate`.
/// - Soft-clamps voiced pitch excursions to `75–420 Hz` around `--ref-f0-hz` (or voiced
///   median) and smooths contiguous voiced runs with a 5-frame triangular kernel while
///   preserving unvoiced `0.0` gates strictly.
pub fn expand_prosody_to_frames(
    phoneme_ids: &[u32],
    stress_ids: &[u32],
    prosody: &VoxSpeechOutput,
    speaking_rate: f32,
    ref_f0_hz: Option<f32>,
) -> ExpandedFrames {
    let rate = speaking_rate.clamp(0.5, 2.0);
    let n_phones = phoneme_ids.len();
    let first_non_sil = phoneme_ids.iter().position(|&id| id != SPK_SIL_ID);
    let last_non_sil = phoneme_ids.iter().rposition(|&id| id != SPK_SIL_ID);

    let mut frame_ph = Vec::new();
    let mut frame_st = Vec::new();
    let mut f0_hz = Vec::new();
    let mut vuv = Vec::new();
    let mut energy = Vec::new();
    let mut segments = Vec::with_capacity(n_phones);

    for i in 0..n_phones {
        let pid = phoneme_ids[i];
        let sid = stress_ids.get(i).copied().unwrap_or(0);
        let raw_dur = prosody.dur_log[i].exp();
        let is_leading_sil = pid == SPK_SIL_ID && first_non_sil.map_or(true, |idx| i < idx);
        let is_trailing_sil = pid == SPK_SIL_ID && last_non_sil.map_or(false, |idx| i > idx);
        let dur_s = if is_leading_sil {
            let base = if raw_dur.is_finite() { raw_dur } else { 0.060 };
            (base / rate).clamp(0.015, SPEAK_MAX_LEADING_SIL_S)
        } else if is_trailing_sil {
            let base = if raw_dur.is_finite() { raw_dur } else { 0.060 };
            (base / rate).clamp(0.015, SPEAK_MAX_TRAILING_SIL_S)
        } else {
            let (min_s, max_s, default_s) = phoneme_duration_bounds(pid, sid);
            let base = if raw_dur.is_finite() {
                raw_dur.clamp(min_s, max_s)
            } else {
                default_s
            };
            (base / rate).max(0.015)
        };
        let n_f = ((dur_s / SPEAK_FRAME_DT_S as f32).round() as usize).max(1);

        let vuv_prob = sigmoid_f32(prosody.vuv_logit[i]);
        let is_voiced = vuv_prob > 0.5 && !is_spk_unvoiced_id(pid);
        let raw_f0 = if is_voiced {
            prosody.log_f0[i].exp()
        } else {
            0.0
        };
        let f0 = if is_voiced && raw_f0.is_finite() {
            raw_f0.clamp(SPEAK_F0_MIN_HZ, SPEAK_F0_MAX_HZ)
        } else {
            0.0
        };
        let vuv_val = if f0 > 0.0 { 1.0_f32 } else { 0.0_f32 };
        let eng = if prosody.energy[i].is_finite() {
            prosody.energy[i]
        } else {
            0.0
        };

        let start_frame = frame_ph.len();
        let end_frame = start_frame + n_f;
        segments.push(PhoneSegment {
            spk_id: pid,
            start_frame,
            end_frame,
        });

        for _ in 0..n_f {
            frame_ph.push(pid);
            frame_st.push(sid);
            f0_hz.push(f0);
            vuv.push(vuv_val);
            energy.push(eng);
        }
    }

    // Center voiced F0 on explicit --ref-f0-hz (when provided), soft-clamp pitch spikes
    // around the utterance center in log-Hz space, then smooth contiguous voiced runs.
    let mut voiced_vals: Vec<f32> = f0_hz.iter().copied().filter(|&f| f > 0.0).collect();
    if !voiced_vals.is_empty() {
        voiced_vals.sort_by(|a, b| a.total_cmp(b));
        let med = voiced_vals[voiced_vals.len() / 2];
        let target_center = match ref_f0_hz {
            Some(target_hz) if target_hz.is_finite() && target_hz > 40.0 => {
                let clamped_target = target_hz.clamp(SPEAK_F0_MIN_HZ, SPEAK_F0_MAX_HZ);
                let scale = (clamped_target / med.max(40.0)).clamp(0.5, 2.0);
                for f in &mut f0_hz {
                    if *f > 0.0 {
                        *f = (*f * scale).clamp(SPEAK_F0_MIN_HZ, SPEAK_F0_MAX_HZ);
                    }
                }
                clamped_target
            }
            _ => med.clamp(SPEAK_F0_MIN_HZ, SPEAK_F0_MAX_HZ),
        };

        let log_center = target_center.ln();
        let max_dev = SPEAK_F0_SOFT_DEV_OCT * std::f32::consts::LN_2;
        for f in &mut f0_hz {
            if *f > 0.0 {
                let d = f.ln() - log_center;
                let soft_d = max_dev * (d / max_dev).tanh();
                *f = (log_center + soft_d).exp().clamp(SPEAK_F0_MIN_HZ, SPEAK_F0_MAX_HZ);
            }
        }

        smooth_voiced_f0_hz(&mut f0_hz, &vuv);
    }

    let n_frames = frame_ph.len();
    ExpandedFrames {
        n_frames,
        frame_ph,
        frame_st,
        f0_hz,
        vuv,
        energy,
        segments,
    }
}

/// Format exact zero-gap `xirtus/ursula#5` phoneme timing CSV:
/// header `sound,start_s,end_s\n`, rows `{lowercase_arpabet},{start:.3},{end:.3}\n`.
pub fn format_sounds_csv(segments: &[PhoneSegment]) -> String {
    let mut out = String::with_capacity(18 + segments.len() * 20);
    out.push_str("sound,start_s,end_s\n");
    for seg in segments {
        let sym = spk_id_to_arpabet(seg.spk_id);
        let start_s = (seg.start_frame as f64) * SPEAK_FRAME_DT_S;
        let end_s = (seg.end_frame as f64) * SPEAK_FRAME_DT_S;
        out.push_str(&format!("{sym},{start_s:.3},{end_s:.3}\n"));
    }
    out
}

/// Parsed CLI options for `ursula speak`.
#[derive(Clone, Debug)]
pub struct SpeakArgs {
    pub text: String,
    pub out_wav: String,
    pub ref_wav: Option<String>,
    pub sounds_csv: Option<String>,
    pub speaker_bin: Option<String>,
    pub default_speaker: bool,
    pub prosody_bin: String,
    pub flow_bin: String,
    pub vocoder_bin: String,
    pub speaking_rate: f32,
    pub ode_steps: usize,
    pub solver: OdeSolver,
    pub cfg_scale: f32,
    pub seed: u64,
    pub emotion: String,
    pub flags: u32,
    pub ref_f0_hz: Option<f32>,
    pub json_out: bool,
}

fn next_flag_value<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

/// Parse CLI arguments passed after `ursula speak`.
pub fn parse_speak_args(args: &[String]) -> Result<SpeakArgs, String> {
    let mut text: Option<String> = None;
    let mut out_wav: Option<String> = None;
    let mut ref_wav: Option<String> = None;
    let mut sounds_csv: Option<String> = None;
    let mut speaker_bin: Option<String> = None;
    let mut default_speaker = false;
    let mut prosody_bin: Option<String> = None;
    let mut flow_bin: Option<String> = None;
    let mut vocoder_bin: Option<String> = None;
    let mut speaking_rate: f32 = 1.0;
    let mut ode_steps: usize = 8;
    let mut solver = OdeSolver::Euler;
    let mut cfg_scale: f32 = 1.0;
    let mut seed: u64 = 42;
    let mut emotion = "neutral".to_string();
    let mut flags: u32 = 0;
    let mut ref_f0_hz: Option<f32> = None;
    let mut json_out = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--text" => text = Some(next_flag_value(args, &mut i, "--text")?.to_string()),
            "--out" => out_wav = Some(next_flag_value(args, &mut i, "--out")?.to_string()),
            "--ref" => ref_wav = Some(next_flag_value(args, &mut i, "--ref")?.to_string()),
            "--sounds" => sounds_csv = Some(next_flag_value(args, &mut i, "--sounds")?.to_string()),
            "--speaker-bin" => {
                speaker_bin = Some(next_flag_value(args, &mut i, "--speaker-bin")?.to_string())
            }
            "--default-speaker" => default_speaker = true,
            "--prosody-bin" => {
                prosody_bin = Some(next_flag_value(args, &mut i, "--prosody-bin")?.to_string())
            }
            "--flow-bin" => flow_bin = Some(next_flag_value(args, &mut i, "--flow-bin")?.to_string()),
            "--vocoder-bin" => {
                vocoder_bin = Some(next_flag_value(args, &mut i, "--vocoder-bin")?.to_string())
            }
            "--speaking-rate" => {
                let raw = next_flag_value(args, &mut i, "--speaking-rate")?;
                let v: f32 = raw
                    .parse()
                    .map_err(|_| format!("invalid --speaking-rate '{raw}'"))?;
                if !v.is_finite() {
                    return Err(format!("non-finite --speaking-rate '{raw}'"));
                }
                speaking_rate = v.clamp(0.5, 2.0);
            }
            "--ode-steps" => {
                let raw = next_flag_value(args, &mut i, "--ode-steps")?;
                let v: usize = raw
                    .parse()
                    .map_err(|_| format!("invalid --ode-steps '{raw}'"))?;
                if v == 0 {
                    return Err("--ode-steps must be >= 1".to_string());
                }
                ode_steps = v;
            }
            "--solver" => {
                let raw = next_flag_value(args, &mut i, "--solver")?;
                solver = match raw.to_ascii_lowercase().as_str() {
                    "euler" => OdeSolver::Euler,
                    "rk2" => OdeSolver::Rk2,
                    other => {
                        return Err(format!(
                            "invalid --solver '{other}' (expected euler|rk2)"
                        ))
                    }
                };
            }
            "--cfg-scale" => {
                let raw = next_flag_value(args, &mut i, "--cfg-scale")?;
                let v: f32 = raw
                    .parse()
                    .map_err(|_| format!("invalid --cfg-scale '{raw}'"))?;
                if !v.is_finite() || v <= 0.0 {
                    return Err(format!("invalid --cfg-scale '{raw}' (must be > 0 and finite)"));
                }
                cfg_scale = v;
            }
            "--seed" => {
                let raw = next_flag_value(args, &mut i, "--seed")?;
                seed = raw
                    .parse()
                    .map_err(|_| format!("invalid --seed '{raw}'"))?;
            }
            "--emotion" => {
                let raw = next_flag_value(args, &mut i, "--emotion")?;
                let _ = emotion_to_vec(raw)?;
                emotion = raw.to_ascii_lowercase();
            }
            "--flags" => {
                let raw = next_flag_value(args, &mut i, "--flags")?;
                flags = raw
                    .parse()
                    .map_err(|_| format!("invalid --flags '{raw}'"))?;
            }
            "--ref-f0-hz" => {
                let raw = next_flag_value(args, &mut i, "--ref-f0-hz")?;
                let v: f32 = raw
                    .parse()
                    .map_err(|_| format!("invalid --ref-f0-hz '{raw}'"))?;
                if !v.is_finite() || v <= 0.0 {
                    return Err(format!("invalid --ref-f0-hz '{raw}' (must be > 0 and finite)"));
                }
                ref_f0_hz = Some(v);
            }
            "--json" => json_out = true,
            other => return Err(format!("unknown flag '{other}' in `ursula speak`")),
        }
        i += 1;
    }

    let text = text.ok_or_else(|| "`ursula speak` requires --text <str>".to_string())?;
    let out_wav = out_wav.ok_or_else(|| "`ursula speak` requires --out <wav>".to_string())?;
    let prosody_bin =
        prosody_bin.ok_or_else(|| "`ursula speak` requires --prosody-bin <path>".to_string())?;
    let flow_bin =
        flow_bin.ok_or_else(|| "`ursula speak` requires --flow-bin <path>".to_string())?;
    let vocoder_bin =
        vocoder_bin.ok_or_else(|| "`ursula speak` requires --vocoder-bin <path>".to_string())?;

    Ok(SpeakArgs {
        text,
        out_wav,
        ref_wav,
        sounds_csv,
        speaker_bin,
        default_speaker,
        prosody_bin,
        flow_bin,
        vocoder_bin,
        speaking_rate,
        ode_steps,
        solver,
        cfg_scale,
        seed,
        emotion,
        flags,
        ref_f0_hz,
        json_out,
    })
}

fn resolve_speaker_bin_path(opts: &SpeakArgs) -> Option<PathBuf> {
    if let Some(ref explicit) = opts.speaker_bin {
        return Some(PathBuf::from(explicit));
    }
    let mut candidates = vec![
        PathBuf::from("ursula_ecapa_tiny.bin"),
        PathBuf::from("models/ursula_ecapa_tiny.bin"),
        PathBuf::from("models/speech/ursula_ecapa_tiny.bin"),
    ];
    if let Some(parent) = Path::new(&opts.prosody_bin).parent() {
        candidates.push(parent.join("ursula_ecapa_tiny.bin"));
    }
    if let Some(parent) = Path::new(&opts.flow_bin).parent() {
        candidates.push(parent.join("ursula_ecapa_tiny.bin"));
    }
    candidates.into_iter().find(|p| p.is_file())
}

fn ensure_parent_dir(path: &str) -> Result<(), String> {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory '{}': {e}", parent.display()))?;
        }
    }
    Ok(())
}

fn round3(v: f64) -> f64 {
    if v.is_finite() {
        (v * 1000.0).round() / 1000.0
    } else {
        0.0
    }
}

fn compute_peak_and_rms_db(samples: &[f32]) -> (f32, f32) {
    if samples.is_empty() {
        return (0.0, -120.0);
    }
    let mut peak = 0.0_f32;
    let mut sq_sum = 0.0_f64;
    for &s in samples {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sq_sum += (s as f64) * (s as f64);
    }
    let rms = (sq_sum / samples.len() as f64).sqrt();
    let rms_db = if rms > 1e-6 {
        (20.0 * rms.log10()) as f32
    } else {
        -120.0
    };
    (peak, rms_db)
}

/// Entry point for `ursula speak`.
pub fn cmd_speak(args: &[String]) -> Result<i32, String> {
    let opts = parse_speak_args(args)?;
    let t_total = Instant::now();

    let emotion_vec = emotion_to_vec(&opts.emotion)?;
    let sentence_kind_id = infer_sentence_kind_id(&opts.text, &opts.emotion);
    let (phoneme_ids, stress_ids) = text_to_spk_tokens(&opts.text);
    let n_phones = phoneme_ids.len();

    // Load C3, Flow, Vocoder binaries and verify shape compatibility up front.
    let prosody_model = Voxspk01ModelFile::from_path(&opts.prosody_bin)?;
    let flow_model = SpeechFlow128ModelFile::from_path(&opts.flow_bin)?;
    let vocoder_model = VoxVocosModel::from_file(&opts.vocoder_bin)?;

    if flow_model.header.sample_rate as usize != vocoder_model.header.sample_rate
        || flow_model.header.hop_length as usize != vocoder_model.header.hop_length
        || flow_model.header.n_mels as usize != vocoder_model.header.n_mels
    {
        return Err(format!(
            "flow/vocoder mismatch: SPKFLOW1(sr={}, hop={}, mels={}) vs VOXVOC(sr={}, hop={}, mels={})",
            flow_model.header.sample_rate,
            flow_model.header.hop_length,
            flow_model.header.n_mels,
            vocoder_model.header.sample_rate,
            vocoder_model.header.hop_length,
            vocoder_model.header.n_mels,
        ));
    }

    // 1. C1 (`URSSPK01`) speaker embedding extraction (or unit-norm uniform fallback).
    let t_c1 = Instant::now();
    let mut detected_ref_f0_hz: Option<f32> = None;
    let speaker_emb: [f32; VOICE_DNA_DIM] = if opts.default_speaker || opts.ref_wav.is_none() {
        default_speaker_embedding()
    } else {
        let ref_path = opts.ref_wav.as_deref().unwrap();
        let spk_path = resolve_speaker_bin_path(&opts).ok_or_else(|| {
            "missing URSSPK01 speaker encoder binary (pass --speaker-bin or place ursula_ecapa_tiny.bin in models/)".to_string()
        })?;
        let spk_model = Ursspk01ModelFile::from_path(&spk_path)?;
        let wav = read_wav_all(ref_path)?;
        let mono = wav.to_mono();
        detected_ref_f0_hz = estimate_median_f0_hz(&mono, wav.sample_rate);
        let (mel_80, n_ref_frames) = extract_mel_80_48k(&mono, wav.sample_rate)?;
        spk_model.infer_embedding(&mel_80, n_ref_frames)?
    };
    let c1_ms = t_c1.elapsed().as_secs_f64() * 1000.0;

    // 2. C3 (`VOXSPK01`) phoneme -> prosody inference.
    let t_c3 = Instant::now();
    let prosody_out = prosody_model.infer_phrase(
        &phoneme_ids,
        &stress_ids,
        sentence_kind_id,
        &emotion_vec,
        &speaker_emb,
    )?;
    let expanded = expand_prosody_to_frames(
        &phoneme_ids,
        &stress_ids,
        &prosody_out,
        opts.speaking_rate,
        opts.ref_f0_hz,
    );
    let c3_ms = t_c3.elapsed().as_secs_f64() * 1000.0;

    // 3. Flow (`SPKFLOW1`) Sway-ODE sampling -> denormalized channel-major [n_mels, T].
    let t_flow = Instant::now();
    let mel = flow_model.sample_sway(
        &expanded.frame_ph,
        &expanded.frame_st,
        &speaker_emb,
        &expanded.f0_hz,
        &expanded.vuv,
        &expanded.energy,
        opts.ode_steps,
        opts.solver,
        SPKFLOW1_DEFAULT_SWAY_COEF,
        opts.seed,
        opts.cfg_scale,
    )?;
    let flow_ms = t_flow.elapsed().as_secs_f64() * 1000.0;

    // 4. Vocoder (`VOXVOC01`/`VOXVOC02`) synthesis directly from channel-major [n_mels, T].
    let t_voc = Instant::now();
    let mut pcm = vocoder_model.synthesize_with_physics_options(
        &mel,
        &expanded.f0_hz,
        expanded.n_frames,
        VocoderCarrierMode::ModelDefault,
        opts.flags,
    )?;
    let vocoder_ms = t_voc.elapsed().as_secs_f64() * 1000.0;

    // Guard against digital clipping while preserving dynamics.
    let (raw_peak, _) = compute_peak_and_rms_db(&pcm);
    if raw_peak > 0.99 && raw_peak.is_finite() {
        let gain = 0.99 / raw_peak;
        for s in &mut pcm {
            *s *= gain;
        }
    }
    let (peak, rms_db) = compute_peak_and_rms_db(&pcm);

    ensure_parent_dir(&opts.out_wav)?;
    write_wav_mono_format(
        &opts.out_wav,
        &pcm,
        vocoder_model.header.sample_rate as u32,
        WavFormat::Pcm16,
    )?;

    if let Some(ref csv_path) = opts.sounds_csv {
        ensure_parent_dir(csv_path)?;
        let csv_text = format_sounds_csv(&expanded.segments);
        fs::write(csv_path, csv_text)
            .map_err(|e| format!("failed to write sounds CSV '{csv_path}': {e}"))?;
    }

    let synth_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    let duration_s = (expanded.n_frames as f64) * SPEAK_FRAME_DT_S;
    let rtf = (synth_ms / 1000.0) / duration_s.max(1e-6);

    if opts.json_out {
        let obj = JsonValue::Object(vec![
            ("ok".to_string(), JsonValue::Bool(true)),
            ("out_wav".to_string(), JsonValue::String(opts.out_wav)),
            (
                "sounds_csv".to_string(),
                opts.sounds_csv.map(JsonValue::String).unwrap_or(JsonValue::Null),
            ),
            ("duration_s".to_string(), JsonValue::Number(round3(duration_s))),
            ("n_frames".to_string(), JsonValue::Number(expanded.n_frames as f64)),
            ("n_phones".to_string(), JsonValue::Number(n_phones as f64)),
            ("synth_ms".to_string(), JsonValue::Number(round3(synth_ms))),
            ("rtf".to_string(), JsonValue::Number(round3(rtf))),
            ("c1_ms".to_string(), JsonValue::Number(round3(c1_ms))),
            ("c3_ms".to_string(), JsonValue::Number(round3(c3_ms))),
            ("flow_ms".to_string(), JsonValue::Number(round3(flow_ms))),
            ("vocoder_ms".to_string(), JsonValue::Number(round3(vocoder_ms))),
            ("peak".to_string(), JsonValue::Number(round3(peak as f64))),
            ("rms_db".to_string(), JsonValue::Number(round3(rms_db as f64))),
            (
                "ref_f0_hz".to_string(),
                opts.ref_f0_hz
                    .or(detected_ref_f0_hz)
                    .map(|f| JsonValue::Number(round3(f as f64)))
                    .unwrap_or(JsonValue::Null),
            ),
        ]);
        println!("{}", json::to_string_pretty_sorted(&obj));
    } else {
        println!(
            "Spoke {} phones -> {} ({:.3}s, {} frames, synth={:.1}ms, RTF={:.3}x, c1={:.1}ms c3={:.1}ms flow={:.1}ms voc={:.1}ms, peak={:.3}, rms={:.1}dB)",
            n_phones,
            opts.out_wav,
            duration_s,
            expanded.n_frames,
            synth_ms,
            rtf,
            c1_ms,
            c3_ms,
            flow_ms,
            vocoder_ms,
            peak,
            rms_db
        );
    }

    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arpabet_bridge_all_42_exact() {
        // Exact table from train_ursula_uni_speech_cuda.py::_ARPABET_TO_ID
        let expected: [(&str, u32); 42] = [
            ("AA", 0), ("AE", 1), ("AH", 2), ("AO", 3), ("AW", 4), ("AY", 5),
            ("B", 6), ("CH", 7), ("D", 8), ("DH", 9), ("EH", 10), ("ER", 11),
            ("EY", 12), ("F", 13), ("G", 14), ("HH", 15), ("IH", 16), ("IY", 17),
            ("JH", 18), ("K", 19), ("L", 20), ("M", 21), ("N", 22), ("NG", 23),
            ("OW", 24), ("OY", 25), ("P", 26), ("R", 27), ("S", 28), ("SH", 29),
            ("T", 30), ("TH", 31), ("UH", 32), ("UW", 33), ("V", 34), ("W", 35),
            ("Y", 36), ("Z", 37), ("ZH", 38), ("SIL", 39), ("SP", 40), ("BR", 41),
        ];

        assert_eq!(SPK_ARPABET.len(), 42);
        for (sym, id) in expected {
            assert_eq!(arpabet_symbol_to_spk_id(sym), id, "mismatch for {sym}");
            assert_eq!(
                arpabet_symbol_to_spk_id(&sym.to_ascii_lowercase()),
                id,
                "lowercase mismatch for {sym}"
            );
            assert_eq!(
                spk_id_to_arpabet(id),
                sym.to_ascii_lowercase(),
                "reverse mismatch for id {id}"
            );
        }

        // Verify stress-stripped and g2p.rs aliases map accurately.
        assert_eq!(arpabet_symbol_to_spk_id("AA1"), 0);
        assert_eq!(arpabet_symbol_to_spk_id("ax"), 2);
        assert_eq!(arpabet_symbol_to_spk_id("pau"), 40);
        assert_eq!(arpabet_symbol_to_spk_id("h"), 15);
        assert_eq!(arpabet_symbol_to_spk_id("breath"), 41);

        // Verify every g2p::PHONEMES entry bridges cleanly via symbol string.
        for g2p_id in 0..g2p::PHONEMES.len() {
            let sym = g2p::id_to_phoneme(g2p_id);
            let mapped = g2p_id_to_spk_id(g2p_id);
            assert!(mapped < 42, "out-of-range id for g2p symbol {sym}");
            if sym == "ax" {
                assert_eq!(mapped, 2);
            } else {
                assert_eq!(spk_id_to_arpabet(mapped), sym);
            }
        }
        // Explicitly guard against accidentally passing raw g2p.rs IDs (sil=0 in g2p vs aa=0 in spk).
        assert_eq!(g2p::PH_SIL, 0);
        assert_eq!(g2p_id_to_spk_id(g2p::PH_SIL), SPK_SIL_ID);
        assert_eq!(g2p_id_to_spk_id(g2p::PH_BR), SPK_BR_ID);
    }

    #[test]
    fn test_sounds_csv_zero_gap_format() {
        let segs = vec![
            PhoneSegment { spk_id: SPK_SIL_ID, start_frame: 0, end_frame: 12 },
            PhoneSegment { spk_id: 15, start_frame: 12, end_frame: 25 }, // hh
            PhoneSegment { spk_id: 10, start_frame: 25, end_frame: 44 }, // eh
            PhoneSegment { spk_id: 20, start_frame: 44, end_frame: 57 }, // l
            PhoneSegment { spk_id: 24, start_frame: 57, end_frame: 80 }, // ow
            PhoneSegment { spk_id: SPK_BR_ID, start_frame: 80, end_frame: 92 },
            PhoneSegment { spk_id: SPK_SIL_ID, start_frame: 92, end_frame: 100 },
        ];
        let csv = format_sounds_csv(&segs);
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines[0], "sound,start_s,end_s");
        assert_eq!(lines.len(), segs.len() + 1);

        let mut prev_end = "0.000".to_string();
        for (idx, line) in lines[1..].iter().enumerate() {
            let cols: Vec<&str> = line.split(',').collect();
            assert_eq!(cols.len(), 3);
            assert_eq!(cols[0], spk_id_to_arpabet(segs[idx].spk_id));
            assert_eq!(cols[0], cols[0].to_ascii_lowercase());
            assert_eq!(cols[1], prev_end, "gap detected before row {idx}: {line}");
            let start: f64 = cols[1].parse().unwrap();
            let end: f64 = cols[2].parse().unwrap();
            assert!(end > start);
            prev_end = cols[2].to_string();
        }
        assert_eq!(prev_end, "0.500");
    }

    #[test]
    fn test_speaking_rate_duration_scaling() {
        let ph = vec![SPK_SIL_ID, 15, 10, 20, 24, SPK_SIL_ID];
        let st = vec![0, 0, 1, 0, 1, 0];
        let dur_s = 0.12_f32;
        let pros = VoxSpeechOutput {
            n_frames: ph.len(),
            dur_log: vec![dur_s.ln(); ph.len()],
            log_f0: vec![200.0_f32.ln(); ph.len()],
            vuv_logit: vec![2.0; ph.len()],
            energy: vec![-2.5; ph.len()],
            mel: vec![-3.0; 80 * ph.len()],
        };

        let normal = expand_prosody_to_frames(&ph, &st, &pros, 1.0, None);
        let fast = expand_prosody_to_frames(&ph, &st, &pros, 2.0, None);
        let slow = expand_prosody_to_frames(&ph, &st, &pros, 0.5, None);

        assert!(fast.n_frames < normal.n_frames);
        assert!(slow.n_frames > normal.n_frames);
        // Leading sil capped at 0.080s (16 frames); trailing sil capped at 0.120s (24 frames).
        assert_eq!(normal.n_frames, 16 + 4 * 24 + 24);
        assert_eq!(fast.n_frames, 12 + 4 * 12 + 12);
        assert_eq!(slow.n_frames, 16 + 4 * 48 + 24);

        // Unvoiced / pause tokens must carry vuv=0 and f0_hz=0.
        assert_eq!(normal.vuv[0], 0.0);
        assert_eq!(normal.f0_hz[0], 0.0);
        // Voiced vowel must be voiced with finite f0.
        let eh_start = normal.segments[2].start_frame;
        assert_eq!(normal.vuv[eh_start], 1.0);
        assert!((normal.f0_hz[eh_start] - 200.0).abs() < 1.0);

        // Explicit --ref-f0-hz shifts voiced median cleanly.
        let shifted = expand_prosody_to_frames(&ph, &st, &pros, 1.0, Some(300.0));
        assert!((shifted.f0_hz[eh_start] - 300.0).abs() < 1.0);
    }

    #[test]
    fn test_leading_trailing_silence_caps_and_phone_duration_floors() {
        // Simulates rushed VOXSPK01 output: 0.430s leading sil, 0.040s speech phones,
        // 0.120s stop, 0.300s trailing sil.
        let ph = vec![
            SPK_SIL_ID, // 0: leading sil (0.430s -> <= 0.080s = 16f)
            10,         // 1: eh stressed vowel (0.040s -> >= 0.075s = 15f)
            2,          // 2: ah unstressed vowel (0.040s -> >= 0.055s = 11f)
            28,         // 3: s fricative (0.030s -> >= 0.045s = 9f)
            21,         // 4: m nasal (0.030s -> >= 0.045s = 9f)
            20,         // 5: l liquid (0.030s -> >= 0.045s = 9f)
            30,         // 6: t stop too short (0.010s -> >= 0.025s = 5f)
            19,         // 7: k stop too long (0.120s -> <= 0.065s = 13f)
            SPK_SIL_ID, // 8: trailing sil (0.300s -> <= 0.120s = 24f)
        ];
        let st = vec![0, 1, 0, 0, 0, 0, 0, 0, 0];
        let durs = [0.430_f32, 0.040, 0.040, 0.030, 0.030, 0.030, 0.010, 0.120, 0.300];
        let pros = VoxSpeechOutput {
            n_frames: ph.len(),
            dur_log: durs.iter().map(|d| d.ln()).collect(),
            log_f0: vec![200.0_f32.ln(); ph.len()],
            vuv_logit: vec![2.0; ph.len()],
            energy: vec![-2.5; ph.len()],
            mel: vec![-3.0; 80 * ph.len()],
        };

        let exp = expand_prosody_to_frames(&ph, &st, &pros, 1.0, None);
        let seg_frames: Vec<usize> = exp
            .segments
            .iter()
            .map(|s| s.end_frame - s.start_frame)
            .collect();
        assert_eq!(seg_frames, vec![16, 15, 11, 9, 9, 9, 5, 13, 24]);

        // Verify zero-gap contiguous segments matching total n_frames and sounds CSV.
        assert_eq!(exp.segments.first().unwrap().start_frame, 0);
        assert_eq!(exp.segments.last().unwrap().end_frame, exp.n_frames);
        for w in exp.segments.windows(2) {
            assert_eq!(w[0].end_frame, w[1].start_frame);
        }
        let csv = format_sounds_csv(&exp.segments);
        let last_end: f64 = csv
            .lines()
            .last()
            .unwrap()
            .split(',')
            .nth(2)
            .unwrap()
            .parse()
            .unwrap();
        assert!((last_end - exp.n_frames as f64 * SPEAK_FRAME_DT_S).abs() < 1e-6);

        // At speaking_rate=2.0, phonetic-class durations halve cleanly while sil stays capped.
        let fast = expand_prosody_to_frames(&ph, &st, &pros, 2.0, None);
        assert!(fast.n_frames < exp.n_frames);
        let fast_eh = fast.segments[1].end_frame - fast.segments[1].start_frame;
        assert_eq!(fast_eh, 8); // round(0.075 / 2.0 / 0.005) = round(7.5) = 8
        let fast_lead = fast.segments[0].end_frame - fast.segments[0].start_frame;
        assert!(fast_lead <= 16);
        let fast_trail = fast.segments[8].end_frame - fast.segments[8].start_frame;
        assert!(fast_trail <= 24);
    }

    #[test]
    fn test_voiced_f0_smoothing_soft_clamp_and_unvoiced_preservation() {
        // Voiced run with a sharp pitch spike and an unvoiced gap splitting two runs.
        let ph = vec![
            SPK_SIL_ID, // 0: unvoiced pause
            10,         // 1: eh (180 Hz)
            20,         // 2: l (520 Hz noisy spike -> clamped & smoothed)
            24,         // 3: ow (190 Hz)
            30,         // 4: t (unvoiced stop)
            0,          // 5: aa (210 Hz)
            SPK_SIL_ID, // 6: unvoiced pause
        ];
        let st = vec![0, 1, 0, 1, 0, 1, 0];
        let durs = [0.050_f32, 0.075, 0.045, 0.075, 0.040, 0.075, 0.050];
        let f0s = [0.0_f32, 180.0, 520.0, 190.0, 0.0, 210.0, 0.0];
        let vuv_logits = [-4.0_f32, 4.0, 4.0, 4.0, -4.0, 4.0, -4.0];
        let pros = VoxSpeechOutput {
            n_frames: ph.len(),
            dur_log: durs.iter().map(|d| d.ln()).collect(),
            log_f0: f0s.iter().map(|&f| if f > 0.0 { f.ln() } else { 0.0 }).collect(),
            vuv_logit: vuv_logits.to_vec(),
            energy: vec![-2.0; ph.len()],
            mel: vec![-3.0; 80 * ph.len()],
        };

        let exp = expand_prosody_to_frames(&ph, &st, &pros, 1.0, Some(200.0));

        // Unvoiced gates strictly preserved as 0.0.
        for (t, (&v, &f)) in exp.vuv.iter().zip(exp.f0_hz.iter()).enumerate() {
            if v == 0.0 {
                assert_eq!(f, 0.0, "unvoiced frame {t} leaked non-zero f0={f}");
            } else {
                assert!(
                    (SPEAK_F0_MIN_HZ..=SPEAK_F0_MAX_HZ).contains(&f),
                    "voiced frame {t} f0={f} outside speech bounds"
                );
            }
        }
        let sil_seg = exp.segments[0];
        assert!(exp.f0_hz[sil_seg.start_frame..sil_seg.end_frame]
            .iter()
            .all(|&f| f == 0.0));
        let t_seg = exp.segments[4];
        assert!(exp.f0_hz[t_seg.start_frame..t_seg.end_frame]
            .iter()
            .all(|&f| f == 0.0));

        // Spike inside voiced run must be soft-clamped well below 420 Hz.
        let peak_f0 = exp.f0_hz.iter().copied().fold(0.0_f32, f32::max);
        assert!(peak_f0 < 360.0, "expected spike soft-clamp < 360 Hz, got {peak_f0}");

        // Boundary between eh (180 Hz) and l (spiked) must glide smoothly across frames.
        let boundary = exp.segments[2].start_frame;
        assert!(
            exp.f0_hz[boundary] > exp.f0_hz[boundary - 1]
                && exp.f0_hz[boundary] < peak_f0,
            "expected smooth triangular glide at phone boundary: prev={}, cur={}, peak={}",
            exp.f0_hz[boundary - 1],
            exp.f0_hz[boundary],
            peak_f0
        );

        // Unvoiced gap must prevent the spike from bleeding into the post-stop vowel.
        let aa_seg = exp.segments[5];
        for &f in &exp.f0_hz[aa_seg.start_frame..aa_seg.end_frame] {
            assert!((f - 219.0).abs() < 5.0, "expected post-stop vowel near ~219 Hz, got {f}");
        }
    }

    #[test]
    fn test_mel_80_48k_extractor_shape_finiteness_and_resampling() {
        let sr_16k = 16_000u32;
        let wav_16k: Vec<f32> = (0..sr_16k)
            .map(|i| {
                let t = i as f32 / sr_16k as f32;
                0.35 * (std::f32::consts::TAU * 220.0 * t).sin()
                    + 0.15 * (std::f32::consts::TAU * 880.0 * t).sin()
            })
            .collect();

        let (mel, n_frames) = extract_mel_80_48k(&wav_16k, sr_16k).expect("mel extraction failed");
        assert_eq!(n_frames, 200); // 1.0 s @ 48 kHz / hop=240
        assert_eq!(mel.len(), SPEAK_N_MELS_80 * n_frames);
        let floor = SPEAK_LOG_CLAMP_MIN.ln();
        assert!(mel.iter().all(|v| v.is_finite() && *v >= floor - 1e-4));

        // Verify filterbank normalization matches HTK Slaney shape [80, 513].
        let fb = build_mel_filterbank_htk_slaney(48_000, 1024, 80, 40.0, 18_000.0);
        assert_eq!(fb.len(), 80 * 513);
        assert!(fb.iter().all(|v| v.is_finite() && *v >= 0.0));

        // Median F0 estimator recovers 220 Hz sine accurately.
        let f0 = estimate_median_f0_hz(&wav_16k, sr_16k).expect("expected F0 estimate");
        assert!((f0 - 220.0).abs() < 5.0, "got f0={f0}");
    }

    #[test]
    fn test_emotion_vec_and_default_speaker_unit_norm() {
        let cases = [
            ("neutral", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            ("happy", [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            ("sad", [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            ("angry", [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            ("fearful", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            ("surprised", [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            ("calm", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            ("whisper", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 1.0]),
        ];
        for (name, want) in cases {
            assert_eq!(emotion_to_vec(name).unwrap(), want);
        }
        assert!(emotion_to_vec("invalid_mood").is_err());

        let emb = default_speaker_embedding();
        let norm: f32 = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_text_to_spk_tokens_and_cli_parse() {
        let (ph, st) = text_to_spk_tokens("Hello, world!");
        assert_eq!(ph.len(), st.len());
        assert_eq!(ph.first(), Some(&SPK_SIL_ID));
        assert_eq!(ph.last(), Some(&SPK_SIL_ID));
        assert!(ph.contains(&SPK_SP_ID));
        assert!(ph.iter().all(|&id| id < 42));

        let argv: Vec<String> = [
            "--text", "Hello world.",
            "--out", "out.wav",
            "--sounds", "out.csv",
            "--prosody-bin", "p.bin",
            "--flow-bin", "f.bin",
            "--vocoder-bin", "v.bin",
            "--speaking-rate", "3.0",
            "--ode-steps", "12",
            "--solver", "rk2",
            "--cfg-scale", "1.5",
            "--seed", "99",
            "--emotion", "happy",
            "--flags", "31",
            "--json",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let parsed = parse_speak_args(&argv).expect("CLI parse failed");
        assert_eq!(parsed.speaking_rate, 2.0); // clamped
        assert_eq!(parsed.ode_steps, 12);
        assert_eq!(parsed.solver, OdeSolver::Rk2);
        assert_eq!(parsed.cfg_scale, 1.5);
        assert_eq!(parsed.seed, 99);
        assert_eq!(parsed.emotion, "happy");
        assert_eq!(parsed.flags, 31);
        assert!(parsed.json_out);
    }
}
