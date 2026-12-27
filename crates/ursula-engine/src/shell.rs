//! Pure-Rust Zero-Dependency `URSHELL1` Instant Voice/Instrument Shell Cloner (`ursula/shell/v1`).
//!
//! Extracts a compact, data-only acoustic voice shell (`<15 ms` on 48 kHz mono/stereo WAV) by:
//! 1. Computing Phase 0 spectral/ECHOGRAM/HNR/7-band quality metrics via `verify::compute_quality_metrics`.
//! 2. Tracking voiced F0 distribution (`median`, `min`, `max`) via zero-alloc `verify::PitchEstimator` (`MPM-FFT`).
//! 3. Projecting the voice onto Ursula's 22-singer acoustic anchor manifold (`0..=21`) as a normalized
//!    top-4 barycentric speaker simplex (`singer_blend` summing to `1.0`).
//! 4. Auto-calibrating `SliderState` (`breath`, `tension`, `chest_weight`, `air`, `brightness`, `fry`,
//!    `double_width`, `clean_studio`, `refine_steps: 0`, `refine_sigma: 0.08`).
//! 5. Sealing the canonical JSON payload with a SHA-256 integrity digest (`osing::sha256_hex`),
//!    strictly verified on every `load_shell`.
//!
//! Security & reliability invariants:
//! - Strictly 0 external runtime crates.
//! - Zero `unwrap()` / `expect()` on untrusted `.shell` or WAV input.
//! - Rejects NaN/Inf, out-of-range fields, malformed JSON, duplicate keys, unknown schema/format,
//!   and any tampered payload (SHA-256 mismatch).

use std::fs;
use std::path::Path;

use crate::flow::SINGERS;
use crate::json::{self, Value};
use crate::osing::sha256_hex;
use crate::presets::{
    PerfMode, SliderState, AIR_MAX, AIR_MIN, BREATH_MAX, BREATH_MIN, BRIGHTNESS_MAX,
    BRIGHTNESS_MIN, CHEST_WEIGHT_MAX, CHEST_WEIGHT_MIN, CLEAN_STUDIO_MAX, CLEAN_STUDIO_MIN,
    DOUBLE_WIDTH_MAX, DOUBLE_WIDTH_MIN, FLIP_MAX, FLIP_MIN, FORMANT_SHIFT_MAX, FORMANT_SHIFT_MIN,
    FRY_MAX, FRY_MIN, GAIN_DB_MAX, GAIN_DB_MIN, REFINE_SIGMA_MAX, REFINE_SIGMA_MIN,
    REFINE_STEPS_MAX, SCOOP_MAX, SCOOP_MIN, TENSION_MAX, TENSION_MIN, VIBRATO_DEPTH_MAX,
    VIBRATO_DEPTH_MIN, VIBRATO_RATE_MAX, VIBRATO_RATE_MIN,
};
use crate::verify::{
    compute_quality_metrics, BandEnergyDb, PitchEstimator, DEFAULT_FMAX_HZ, DEFAULT_FMIN_HZ,
};
use crate::wav::read_wav_mono;

/// Schema identifier for Ursula voice/instrument shell files.
pub const SHELL_SCHEMA_V1: &str = "ursula/shell/v1";
/// Data-only binary-free shell format tag.
pub const SHELL_FORMAT_URSHELL1: &str = "URSHELL1";
/// Number of core acoustic voice anchors (`0..22`).
pub const NUM_SHELL_ANCHORS: usize = 22;
/// Top-K barycentric anchors retained in `singer_blend`.
pub const TOP_K_BLEND: usize = 4;

/// Convenient alias matching Ursula preset slider state.
pub type PresetSliders = SliderState;

/// Acoustic anchor descriptor for each of Ursula's 22 core singers (`0..=21`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct VoiceAnchor {
    pub(crate) singer_id: usize,
    /// Typical center singing register in MIDI note number (`51..69`).
    pub(crate) register_midi: f64,
    /// Warmth (`-1.0`) to brightness (`+1.0`).
    pub(crate) brightness: f64,
    /// Clean modal (`0.0`) to airy/breathy (`1.0`).
    pub(crate) breathiness: f64,
    /// Light head/fluty (`-1.0`) to heavy chest (`+1.0`).
    pub(crate) weight: f64,
}

/// Ursula's 22-singer core acoustic anchor manifold (`0..7` Ref Synth, `8..19` NUS-48E, `20..21` GTSinger).
pub(crate) const VOICE_ANCHORS_22: [VoiceAnchor; NUM_SHELL_ANCHORS] = [
    // 0: laura (pop mezzo/soprano)
    VoiceAnchor { singer_id: 0, register_midi: 64.0, brightness: 0.18, breathiness: 0.22, weight: -0.05 },
    // 1: owen (warm soul baritone/tenor)
    VoiceAnchor { singer_id: 1, register_midi: 57.0, brightness: -0.16, breathiness: 0.30, weight: 0.44 },
    // 2: marcus (rap/chant baritone)
    VoiceAnchor { singer_id: 2, register_midi: 55.0, brightness: 0.15, breathiness: 0.12, weight: 0.28 },
    // 3: nina (bright anime/jpop soprano)
    VoiceAnchor { singer_id: 3, register_midi: 67.0, brightness: 0.58, breathiness: 0.14, weight: -0.40 },
    // 4: theo (delicate light mezzo/soprano)
    VoiceAnchor { singer_id: 4, register_midi: 66.0, brightness: 0.25, breathiness: 0.36, weight: -0.25 },
    // 5: henry (rock tenor)
    VoiceAnchor { singer_id: 5, register_midi: 59.0, brightness: 0.42, breathiness: 0.06, weight: 0.38 },
    // 6: ivy (vintage warm mezzo)
    VoiceAnchor { singer_id: 6, register_midi: 64.0, brightness: -0.25, breathiness: 0.16, weight: 0.15 },
    // 7: grace (glass soprano)
    VoiceAnchor { singer_id: 7, register_midi: 69.0, brightness: 0.45, breathiness: 0.28, weight: -0.35 },
    // 8: nus48e_ADIZ (lyric soprano/mezzo)
    VoiceAnchor { singer_id: 8, register_midi: 65.0, brightness: 0.10, breathiness: 0.28, weight: -0.15 },
    // 9: nus48e_JLEE (choir silk female)
    VoiceAnchor { singer_id: 9, register_midi: 62.0, brightness: -0.08, breathiness: 0.46, weight: -0.10 },
    // 10: nus48e_JTAN (smooth lyric tenor)
    VoiceAnchor { singer_id: 10, register_midi: 58.0, brightness: 0.05, breathiness: 0.24, weight: 0.20 },
    // 11: nus48e_KENN (dark chest bass)
    VoiceAnchor { singer_id: 11, register_midi: 51.0, brightness: -0.52, breathiness: 0.16, weight: 0.78 },
    // 12: nus48e_MCUR (breathy folk female)
    VoiceAnchor { singer_id: 12, register_midi: 62.0, brightness: -0.18, breathiness: 0.62, weight: 0.14 },
    // 13: nus48e_MPOL (clear pop male/tenor)
    VoiceAnchor { singer_id: 13, register_midi: 57.0, brightness: 0.12, breathiness: 0.20, weight: 0.30 },
    // 14: nus48e_MPUR (warm baritone)
    VoiceAnchor { singer_id: 14, register_midi: 54.0, brightness: -0.22, breathiness: 0.26, weight: 0.52 },
    // 15: nus48e_NJAT (expressive alto/mezzo)
    VoiceAnchor { singer_id: 15, register_midi: 61.0, brightness: -0.05, breathiness: 0.34, weight: 0.18 },
    // 16: nus48e_PMAR (deep resonant bass-baritone)
    VoiceAnchor { singer_id: 16, register_midi: 52.0, brightness: -0.38, breathiness: 0.18, weight: 0.66 },
    // 17: nus48e_SAMF (bright lyric soprano)
    VoiceAnchor { singer_id: 17, register_midi: 68.0, brightness: 0.35, breathiness: 0.22, weight: -0.30 },
    // 18: nus48e_VKOW (intimate breathy mezzo)
    VoiceAnchor { singer_id: 18, register_midi: 63.0, brightness: -0.12, breathiness: 0.54, weight: -0.05 },
    // 19: nus48e_ZHIY (crystalline high soprano)
    VoiceAnchor { singer_id: 19, register_midi: 68.0, brightness: 0.40, breathiness: 0.32, weight: -0.32 },
    // 20: gtsinger_EN-Alto-1 (velvet alto)
    VoiceAnchor { singer_id: 20, register_midi: 62.0, brightness: -0.22, breathiness: 0.34, weight: 0.32 },
    // 21: gtsinger_EN-Tenor-1 (opera ring tenor)
    VoiceAnchor { singer_id: 21, register_midi: 60.0, brightness: 0.34, breathiness: 0.08, weight: 0.42 },
];

/// Acoustic fingerprint extracted from a reference WAV.
#[derive(Debug, Clone, PartialEq)]
pub struct ShellFingerprint {
    pub f0_median_hz: f64,
    pub f0_min_hz: f64,
    pub f0_max_hz: f64,
    pub spectral_tilt_db_per_oct: f64,
    pub e_ih_flatness: Option<f64>,
    pub e_ih_tilt_db_per_oct: Option<f64>,
    pub hnr_voiced_db: Option<f64>,
    pub zcr_hz: f64,
    pub bands_db: BandEnergyDb,
}

/// Data-only `URSHELL1` voice/instrument shell (`ursula/shell/v1`).
#[derive(Debug, Clone, PartialEq)]
pub struct UrsulaShell {
    pub schema: String,
    pub format: String,
    pub name: String,
    pub source_sr: u32,
    pub source_duration_sec: f64,
    pub fingerprint: ShellFingerprint,
    pub singer_blend: Vec<(usize, f32)>,
    pub sliders: SliderState,
    pub lora_blocks: Vec<String>,
    pub integrity_sha256: String,
}

#[inline]
fn round_dp(v: f64, decimals: i32) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    let scale = 10.0f64.powi(decimals);
    let r = (v * scale).round() / scale;
    if r == 0.0 {
        0.0
    } else {
        r
    }
}

#[inline]
fn round_f32_4(v: f32) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    let r = ((v as f64) * 10_000.0).round() / 10_000.0;
    if r == 0.0 {
        0.0
    } else {
        r as f32
    }
}

#[inline]
fn hz_to_midi_f64(hz: f64) -> f64 {
    69.0 + 12.0 * (hz / 440.0).log2()
}

/// Extract `(f0_median_hz, f0_min_hz, f0_max_hz)` using `PitchEstimator` (`MPM-FFT`) over up to
/// 48 evenly spaced frames so extraction completes in ~1-3 ms on arbitrary WAV lengths.
fn extract_f0_stats(mono: &[f32], sample_rate: u32) -> (f64, f64, f64) {
    if mono.len() < 512 || sample_rate == 0 {
        return (0.0, 0.0, 0.0);
    }
    let sr = sample_rate as usize;
    let win_len = ((sr * 50) / 1000).clamp(1024, 2400).min(mono.len());
    if win_len < 256 {
        return (0.0, 0.0, 0.0);
    }

    let max_frames = 24usize;
    let max_start = mono.len().saturating_sub(win_len);
    let n_frames = if max_start == 0 {
        1
    } else {
        let natural = (max_start / (win_len / 2).max(1)) + 1;
        natural.clamp(1, max_frames)
    };

    let mut estimator = PitchEstimator::new(sample_rate, DEFAULT_FMIN_HZ);
    let mut f0s = Vec::with_capacity(n_frames);

    for i in 0..n_frames {
        let start = if n_frames == 1 {
            0
        } else {
            (i * max_start) / (n_frames - 1)
        };
        let seg = &mono[start..start + win_len];

        // Quick RMS energy gate (-45 dBFS) to skip silence.
        let mut sum_sq = 0.0f64;
        for &s in seg {
            if s.is_finite() {
                sum_sq += (s as f64) * (s as f64);
            }
        }
        let rms = (sum_sq / (seg.len() as f64)).sqrt();
        if rms < 5.6e-3 {
            continue;
        }

        if let Some(f0) = estimator.estimate_mpm(seg, sample_rate, DEFAULT_FMIN_HZ, DEFAULT_FMAX_HZ)
        {
            if f0.is_finite() && (DEFAULT_FMIN_HZ..=DEFAULT_FMAX_HZ).contains(&f0) {
                f0s.push(f0);
            }
        }
    }

    if f0s.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    f0s.sort_by(|a, b| a.total_cmp(b));
    let n = f0s.len();
    let median = if n % 2 == 1 {
        f0s[n / 2]
    } else {
        0.5 * (f0s[n / 2 - 1] + f0s[n / 2])
    };
    let (f_min, f_max) = if n >= 5 {
        let lo_idx = (n / 10).min(n - 1);
        let hi_idx = (n - 1).saturating_sub(n / 10);
        (f0s[lo_idx], f0s[hi_idx])
    } else {
        (f0s[0], f0s[n - 1])
    };

    (round_dp(median, 2), round_dp(f_min, 2), round_dp(f_max, 2))
}

/// Project an acoustic fingerprint onto Ursula's 22-singer acoustic anchor manifold,
/// returning `(singer_blend, auto_calibrated_sliders)`.
fn project_fingerprint_to_shell(fp: &ShellFingerprint) -> (Vec<(usize, f32)>, SliderState) {
    // 1. Pitch register in MIDI (fallback to spectral balance if unvoiced/percussive).
    let low_band = fp.bands_db.lt_200_hz.max(-60.0);
    let body_band = fp.bands_db.b_200_1k_hz.max(-60.0);
    let mid_band = fp.bands_db.b_1k_3k_hz.max(-60.0);
    let pres_band = fp.bands_db.b_3k_6k_hz.max(-60.0);
    let air_band = fp.bands_db.b_6k_10k_hz.max(-60.0);
    let hi_air_band = fp.bands_db.b_10k_16k_hz.max(-60.0);

    let target_midi = if fp.f0_median_hz >= 30.0 {
        hz_to_midi_f64(fp.f0_median_hz).clamp(45.0, 76.0)
    } else {
        // Estimate register from low-vs-mid balance for unvoiced/noisy inputs.
        (60.0 + ((mid_band - low_band) * 0.25)).clamp(48.0, 72.0)
    };

    // 2. Warmth/brightness in [-1.0, +1.0]:
    //    Typical singing tilt is around -6.0 dB/oct; flatter/higher tilt is brighter.
    let tilt_norm = ((fp.spectral_tilt_db_per_oct + 6.0) / 5.0).clamp(-1.0, 1.0);
    let hi_vs_body = (((pres_band + air_band) * 0.5 - body_band + 18.0) / 18.0).clamp(-1.0, 1.0);
    let target_brightness = (0.65 * tilt_norm + 0.35 * hi_vs_body).clamp(-1.0, 1.0);

    // 3. Breathiness in [0.0, 1.0]:
    //    Lower HNR + higher inter-harmonic flatness + elevated 6-16 kHz air energy => breathier.
    let hnr_breath = match fp.hnr_voiced_db {
        Some(hnr) => ((18.0 - hnr) / 20.0).clamp(0.0, 1.0),
        None => 0.55,
    };
    let eih_breath = match fp.e_ih_flatness {
        Some(flat) => ((flat - 0.04) / 0.32).clamp(0.0, 1.0),
        None => hnr_breath,
    };
    let air_energy_norm = (((air_band.max(hi_air_band) + 38.0) / 26.0)).clamp(0.0, 1.0);
    let target_breathiness =
        (0.50 * hnr_breath + 0.30 * eih_breath + 0.20 * air_energy_norm).clamp(0.0, 1.0);

    // 4. Vocal weight in [-1.0, +1.0]:
    //    Lower pitch + stronger <1 kHz body vs >1 kHz presence => heavier chest weight.
    let register_weight = ((62.0 - target_midi) / 11.0).clamp(-1.0, 1.0);
    let body_vs_mid = (((low_band.max(body_band) - mid_band) + 2.0) / 16.0).clamp(-1.0, 1.0);
    let target_weight = (0.65 * register_weight + 0.35 * body_vs_mid).clamp(-1.0, 1.0);

    // 5. Distance to each of the 22 anchors & top-4 barycentric projection.
    let mut scored: Vec<(usize, f64)> = VOICE_ANCHORS_22
        .iter()
        .map(|a| {
            let d_midi = (target_midi - a.register_midi) / 7.5;
            let d_bright = (target_brightness - a.brightness) / 0.50;
            let d_breath = (target_breathiness - a.breathiness) / 0.32;
            let d_weight = (target_weight - a.weight) / 0.50;
            let dist_sq = 2.2 * d_midi * d_midi
                + 1.0 * d_bright * d_bright
                + 1.5 * d_breath * d_breath
                + 1.1 * d_weight * d_weight;
            (a.singer_id, dist_sq)
        })
        .collect();

    scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(TOP_K_BLEND);

    // Smooth inverse-distance / Gaussian kernel weights over top-4 anchors.
    let min_d2 = scored.first().map(|x| x.1).unwrap_or(0.0);
    let tau = 0.85f64;
    let raw_weights: Vec<(usize, f64)> = scored
        .iter()
        .map(|&(id, d2)| {
            let w = (-(d2 - min_d2) / (2.0 * tau)).exp();
            (id, w.max(1e-6))
        })
        .collect();
    let sum_w: f64 = raw_weights.iter().map(|&(_, w)| w).sum::<f64>().max(1e-12);

    let mut blend: Vec<(usize, f32)> = raw_weights
        .iter()
        .map(|&(id, w)| (id, round_f32_4((w / sum_w) as f32)))
        .collect();

    // Absorb 4-decimal rounding residual on the primary anchor so weights sum exactly to 1.0.
    let rounded_sum: f32 = blend.iter().map(|&(_, w)| w).sum();
    if let Some(first) = blend.first_mut() {
        first.1 = round_f32_4((first.1 + (1.0 - rounded_sum)).clamp(0.0, 1.0));
    }

    // 6. Auto-calibrate SliderState from acoustic fingerprint.
    let hnr_tension = match fp.hnr_voiced_db {
        Some(hnr) => ((hnr - 12.0) / 14.0).clamp(-0.5, 0.5),
        None => -0.15,
    };
    let tension = (hnr_tension + 0.25 * target_brightness - 0.55 * target_breathiness)
        .clamp(-0.60, 0.70);
    let breath = (0.08 + 0.78 * target_breathiness).clamp(0.05, 0.90);
    let chest_weight = (target_weight * 0.65).clamp(-0.60, 0.80);
    let air = (0.15 + 0.45 * target_breathiness + 0.25 * air_energy_norm).clamp(0.05, 0.85);
    let brightness = (target_brightness * 0.65).clamp(-0.60, 0.70);
    let fry = if target_midi < 56.0 && fp.hnr_voiced_db.unwrap_or(20.0) < 12.0 {
        ((12.0 - fp.hnr_voiced_db.unwrap_or(12.0)) / 30.0).clamp(0.0, 0.35)
    } else {
        0.0
    };
    let mode = if target_breathiness >= 0.48 {
        PerfMode::Soft
    } else if tension >= 0.25 {
        PerfMode::Power
    } else {
        PerfMode::Bright
    };

    let sliders = SliderState {
        breath: round_f32_4(breath as f32),
        tension: round_f32_4(tension as f32),
        chest_weight: round_f32_4(chest_weight as f32),
        air: round_f32_4(air as f32),
        brightness: round_f32_4(brightness as f32),
        fry: round_f32_4(fry as f32),
        double_width: 0.0,
        clean_studio: 1.0,
        refine_steps: 0,
        refine_sigma: 0.08,
        mode,
        ..SliderState::default()
    }
    .clamped();

    (blend, sliders)
}

/// Extract an `URSHELL1` voice/instrument shell directly from a mono sample buffer.
pub fn clone_shell_from_mono(
    mono: &[f32],
    sample_rate: u32,
    name: &str,
) -> Result<UrsulaShell, String> {
    if sample_rate == 0 {
        return Err("invalid WAV sample_rate == 0".to_string());
    }
    if mono.is_empty() {
        return Err("reference audio buffer is empty".to_string());
    }
    let clean_name = name.trim();
    if clean_name.is_empty() {
        return Err("shell name must not be empty".to_string());
    }

    let duration_sec = round_dp((mono.len() as f64) / (sample_rate as f64), 4);
    // Bound spectral/HNR analysis window to at most 2.0s centered on the active audio
    // so `clone_shell_from_wav` stays <15 ms even on multi-minute recordings.
    let max_analysis_samples = (sample_rate as usize).saturating_mul(2);
    let analysis_slice = if mono.len() > max_analysis_samples && max_analysis_samples >= 2048 {
        let start = (mono.len() - max_analysis_samples) / 2;
        &mono[start..start + max_analysis_samples]
    } else {
        mono
    };
    let q = compute_quality_metrics(
        analysis_slice,
        sample_rate,
        DEFAULT_FMIN_HZ,
        DEFAULT_FMAX_HZ,
        None,
    );
    let (f0_median_hz, f0_min_hz, f0_max_hz) = extract_f0_stats(analysis_slice, sample_rate);

    let fingerprint = ShellFingerprint {
        f0_median_hz,
        f0_min_hz,
        f0_max_hz,
        spectral_tilt_db_per_oct: round_dp(q.spectral_tilt_db_per_oct, 2),
        e_ih_flatness: q.e_ih_flatness.map(|v| round_dp(v, 4)),
        e_ih_tilt_db_per_oct: q.e_ih_tilt_db_per_oct.map(|v| round_dp(v, 2)),
        hnr_voiced_db: q.hnr_voiced_db.map(|v| round_dp(v, 2)),
        zcr_hz: round_dp(q.zcr_hz, 1),
        bands_db: q.bands_db,
    };

    let (singer_blend, sliders) = project_fingerprint_to_shell(&fingerprint);

    let mut shell = UrsulaShell {
        schema: SHELL_SCHEMA_V1.to_string(),
        format: SHELL_FORMAT_URSHELL1.to_string(),
        name: clean_name.to_string(),
        source_sr: sample_rate,
        source_duration_sec: duration_sec,
        fingerprint,
        singer_blend,
        sliders,
        lora_blocks: Vec::new(),
        integrity_sha256: String::new(),
    };
    shell.integrity_sha256 = shell.compute_integrity_sha256()?;
    Ok(shell)
}

/// Extract an `URSHELL1` voice/instrument shell from a WAV file (`<15 ms` pure-Rust).
pub fn clone_shell_from_wav(wav_path: &Path, name: Option<&str>) -> Result<UrsulaShell, String> {
    let (sr, mono) = read_wav_mono(wav_path)?;
    let default_label = wav_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("cloned_shell");
    let label = name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_label);
    clone_shell_from_mono(&mono, sr, label)
}

impl UrsulaShell {
    /// Validate every field for finite values, schema/format identity, and safe bounds.
    pub fn validate_fields(&self) -> Result<(), String> {
        if self.schema != SHELL_SCHEMA_V1 {
            return Err(format!(
                "unsupported shell schema {:?} (expected {:?})",
                self.schema, SHELL_SCHEMA_V1
            ));
        }
        if self.format != SHELL_FORMAT_URSHELL1 {
            return Err(format!(
                "unsupported shell format {:?} (expected {:?})",
                self.format, SHELL_FORMAT_URSHELL1
            ));
        }
        if self.name.trim().is_empty() {
            return Err("shell 'name' must not be empty".to_string());
        }
        if self.source_sr == 0 {
            return Err("shell 'source_sr' must be > 0".to_string());
        }
        if !self.source_duration_sec.is_finite() || self.source_duration_sec <= 0.0 {
            return Err(format!(
                "invalid shell 'source_duration_sec': {}",
                self.source_duration_sec
            ));
        }

        // Fingerprint finite checks.
        let fp = &self.fingerprint;
        for (label, v) in [
            ("f0_median_hz", fp.f0_median_hz),
            ("f0_min_hz", fp.f0_min_hz),
            ("f0_max_hz", fp.f0_max_hz),
            ("spectral_tilt_db_per_oct", fp.spectral_tilt_db_per_oct),
            ("zcr_hz", fp.zcr_hz),
            ("bands_db.lt_200_hz", fp.bands_db.lt_200_hz),
            ("bands_db.b_200_1k_hz", fp.bands_db.b_200_1k_hz),
            ("bands_db.b_1k_3k_hz", fp.bands_db.b_1k_3k_hz),
            ("bands_db.b_3k_6k_hz", fp.bands_db.b_3k_6k_hz),
            ("bands_db.b_6k_10k_hz", fp.bands_db.b_6k_10k_hz),
            ("bands_db.b_10k_16k_hz", fp.bands_db.b_10k_16k_hz),
            ("bands_db.gt_16k_hz", fp.bands_db.gt_16k_hz),
        ] {
            if !v.is_finite() {
                return Err(format!("non-finite fingerprint field '{label}'"));
            }
        }
        if fp.f0_median_hz < 0.0 || fp.f0_min_hz < 0.0 || fp.f0_max_hz < 0.0 || fp.zcr_hz < 0.0 {
            return Err("negative frequency value in shell fingerprint".to_string());
        }
        if let Some(v) = fp.e_ih_flatness {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(format!("invalid e_ih_flatness: {v}"));
            }
        }
        if let Some(v) = fp.e_ih_tilt_db_per_oct {
            if !v.is_finite() {
                return Err("non-finite e_ih_tilt_db_per_oct".to_string());
            }
        }
        if let Some(v) = fp.hnr_voiced_db {
            if !v.is_finite() {
                return Err("non-finite hnr_voiced_db".to_string());
            }
        }

        // Speaker simplex validation.
        if self.singer_blend.is_empty() {
            return Err("shell 'singer_blend' must contain at least one anchor".to_string());
        }
        let mut w_sum = 0.0f64;
        for &(id, w) in &self.singer_blend {
            if id >= SINGERS.len() {
                return Err(format!(
                    "singer_blend id {id} out of range (max {})",
                    SINGERS.len() - 1
                ));
            }
            if !w.is_finite() || w < 0.0 {
                return Err(format!("invalid singer_blend weight {w} for singer {id}"));
            }
            w_sum += w as f64;
        }
        if !w_sum.is_finite() || (w_sum - 1.0).abs() > 0.02 {
            return Err(format!(
                "singer_blend weights must sum to ~1.0 (got {w_sum:.6})"
            ));
        }

        // Slider bounds validation.
        validate_sliders(&self.sliders)?;
        Ok(())
    }

    /// Build the canonical payload `json::Value` (all fields except `integrity_sha256`).
    pub fn to_payload_json(&self) -> Value {
        let fp = &self.fingerprint;
        let fp_obj = Value::Object(vec![
            ("f0_median_hz".to_string(), Value::Number(round_dp(fp.f0_median_hz, 2))),
            ("f0_min_hz".to_string(), Value::Number(round_dp(fp.f0_min_hz, 2))),
            ("f0_max_hz".to_string(), Value::Number(round_dp(fp.f0_max_hz, 2))),
            (
                "spectral_tilt_db_per_oct".to_string(),
                Value::Number(round_dp(fp.spectral_tilt_db_per_oct, 2)),
            ),
            (
                "e_ih_flatness".to_string(),
                fp.e_ih_flatness
                    .map(|v| Value::Number(round_dp(v, 4)))
                    .unwrap_or(Value::Null),
            ),
            (
                "e_ih_tilt_db_per_oct".to_string(),
                fp.e_ih_tilt_db_per_oct
                    .map(|v| Value::Number(round_dp(v, 2)))
                    .unwrap_or(Value::Null),
            ),
            (
                "hnr_voiced_db".to_string(),
                fp.hnr_voiced_db
                    .map(|v| Value::Number(round_dp(v, 2)))
                    .unwrap_or(Value::Null),
            ),
            ("zcr_hz".to_string(), Value::Number(round_dp(fp.zcr_hz, 1))),
            (
                "bands_db".to_string(),
                Value::Object(vec![
                    ("lt_200_hz".to_string(), Value::Number(round_dp(fp.bands_db.lt_200_hz, 2))),
                    ("b_200_1k_hz".to_string(), Value::Number(round_dp(fp.bands_db.b_200_1k_hz, 2))),
                    ("b_1k_3k_hz".to_string(), Value::Number(round_dp(fp.bands_db.b_1k_3k_hz, 2))),
                    ("b_3k_6k_hz".to_string(), Value::Number(round_dp(fp.bands_db.b_3k_6k_hz, 2))),
                    ("b_6k_10k_hz".to_string(), Value::Number(round_dp(fp.bands_db.b_6k_10k_hz, 2))),
                    ("b_10k_16k_hz".to_string(), Value::Number(round_dp(fp.bands_db.b_10k_16k_hz, 2))),
                    ("gt_16k_hz".to_string(), Value::Number(round_dp(fp.bands_db.gt_16k_hz, 2))),
                ]),
            ),
        ]);

        let blend_arr = Value::Array(
            self.singer_blend
                .iter()
                .map(|&(id, w)| {
                    let slug = SINGERS.get(id).copied().unwrap_or("unknown");
                    Value::Object(vec![
                        ("singer_id".to_string(), Value::Number(id as f64)),
                        ("singer_slug".to_string(), Value::String(slug.to_string())),
                        ("weight".to_string(), Value::Number(round_dp(w as f64, 4))),
                    ])
                })
                .collect(),
        );

        let s = &self.sliders;
        let sliders_obj = Value::Object(vec![
            ("breath".to_string(), Value::Number(round_dp(s.breath as f64, 4))),
            ("tension".to_string(), Value::Number(round_dp(s.tension as f64, 4))),
            ("chest".to_string(), Value::Number(round_dp(s.chest_weight as f64, 4))),
            ("air".to_string(), Value::Number(round_dp(s.air as f64, 4))),
            ("brightness".to_string(), Value::Number(round_dp(s.brightness as f64, 4))),
            ("formant_shift_st".to_string(), Value::Number(round_dp(s.formant_shift_st as f64, 4))),
            ("vibrato_rate_hz".to_string(), Value::Number(round_dp(s.vibrato_rate_hz as f64, 4))),
            ("vibrato_depth".to_string(), Value::Number(round_dp(s.vibrato_depth as f64, 4))),
            ("scoop".to_string(), Value::Number(round_dp(s.scoop as f64, 4))),
            ("flip".to_string(), Value::Number(round_dp(s.flip as f64, 4))),
            ("fry".to_string(), Value::Number(round_dp(s.fry as f64, 4))),
            ("stereo_width".to_string(), Value::Number(round_dp(s.double_width as f64, 4))),
            ("gain_db".to_string(), Value::Number(round_dp(s.gain_db as f64, 4))),
            ("clean_studio".to_string(), Value::Number(round_dp(s.clean_studio as f64, 4))),
            ("refine_steps".to_string(), Value::Number(s.refine_steps as f64)),
            ("refine_sigma".to_string(), Value::Number(round_dp(s.refine_sigma as f64, 4))),
            ("mode".to_string(), Value::String(s.mode.as_str().to_string())),
        ]);

        let lora_arr = Value::Array(
            self.lora_blocks
                .iter()
                .map(|b| Value::String(b.clone()))
                .collect(),
        );

        Value::Object(vec![
            ("schema".to_string(), Value::String(self.schema.clone())),
            ("format".to_string(), Value::String(self.format.clone())),
            ("name".to_string(), Value::String(self.name.clone())),
            ("source_sr".to_string(), Value::Number(self.source_sr as f64)),
            (
                "source_duration_sec".to_string(),
                Value::Number(round_dp(self.source_duration_sec, 4)),
            ),
            ("fingerprint".to_string(), fp_obj),
            ("singer_blend".to_string(), blend_arr),
            ("sliders".to_string(), sliders_obj),
            ("lora_blocks".to_string(), lora_arr),
        ])
    }

    /// Compute lowercase hex SHA-256 of the canonical compact sorted-key payload JSON.
    pub fn compute_integrity_sha256(&self) -> Result<String, String> {
        self.validate_fields()?;
        let payload = self.to_payload_json();
        let canonical = json::to_string_compact(&payload);
        Ok(sha256_hex(canonical.as_bytes()))
    }

    /// Build the full `json::Value` including `integrity_sha256`.
    pub fn to_json(&self) -> Result<Value, String> {
        let digest = self.compute_integrity_sha256()?;
        let mut obj = self.to_payload_json();
        obj.set("integrity_sha256", Value::String(digest));
        Ok(obj)
    }

    /// Save this shell to disk as pretty sorted JSON with verified `integrity_sha256`.
    pub fn save_shell(&self, path: &Path) -> Result<(), String> {
        let full = self.to_json()?;
        let mut text = json::to_string_pretty_sorted(&full);
        text.push('\n');
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    format!("failed to create parent dir '{}': {e}", parent.display())
                })?;
            }
        }
        fs::write(path, text)
            .map_err(|e| format!("failed to write shell file '{}': {e}", path.display()))
    }

    /// Parse and strictly verify an `URSHELL1` JSON string (schema, bounds, finite numbers, SHA-256).
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let root = json::parse(raw)?;
        root.check_no_duplicate_keys()?;
        let entries = root
            .as_object()
            .ok_or_else(|| "shell root must be a JSON object".to_string())?;

        // 1. Verify integrity_sha256 against the exact canonical payload object in the file
        //    (all root keys except integrity_sha256). Any tampering fails immediately!
        let expected_sha = req_string(&root, "integrity_sha256", "root")?;
        if !is_valid_sha256_hex(&expected_sha) {
            return Err(format!(
                "invalid 'integrity_sha256' (expected 64 lowercase hex chars, got {:?})",
                expected_sha
            ));
        }
        let payload_entries: Vec<(String, Value)> = entries
            .iter()
            .filter(|(k, _)| k != "integrity_sha256")
            .cloned()
            .collect();
        let canonical_str = json::to_string_compact(&Value::Object(payload_entries));
        let actual_sha = sha256_hex(canonical_str.as_bytes());
        if actual_sha != expected_sha {
            return Err(format!(
                "shell integrity_sha256 mismatch: expected {expected_sha}, computed {actual_sha}"
            ));
        }

        // 2. Parse and strictly validate all fields.
        let schema = req_string(&root, "schema", "root")?;
        let format = req_string(&root, "format", "root")?;
        let name = req_string(&root, "name", "root")?;
        let source_sr_u64 = req_u64(&root, "source_sr", "root")?;
        let source_sr = u32::try_from(source_sr_u64)
            .map_err(|_| format!("source_sr {source_sr_u64} out of u32 range"))?;
        let source_duration_sec = req_finite_f64(&root, "source_duration_sec", "root")?;

        let fp_val = root
            .get("fingerprint")
            .ok_or_else(|| "missing field 'fingerprint'".to_string())?;
        if fp_val.as_object().is_none() {
            return Err("'fingerprint' must be a JSON object".to_string());
        }
        let bands_val = fp_val
            .get("bands_db")
            .ok_or_else(|| "missing field 'fingerprint.bands_db'".to_string())?;
        if bands_val.as_object().is_none() {
            return Err("'fingerprint.bands_db' must be a JSON object".to_string());
        }

        let fingerprint = ShellFingerprint {
            f0_median_hz: req_finite_f64(fp_val, "f0_median_hz", "fingerprint")?,
            f0_min_hz: req_finite_f64(fp_val, "f0_min_hz", "fingerprint")?,
            f0_max_hz: req_finite_f64(fp_val, "f0_max_hz", "fingerprint")?,
            spectral_tilt_db_per_oct: req_finite_f64(
                fp_val,
                "spectral_tilt_db_per_oct",
                "fingerprint",
            )?,
            e_ih_flatness: opt_finite_f64(fp_val, "e_ih_flatness", "fingerprint")?,
            e_ih_tilt_db_per_oct: opt_finite_f64(fp_val, "e_ih_tilt_db_per_oct", "fingerprint")?,
            hnr_voiced_db: opt_finite_f64(fp_val, "hnr_voiced_db", "fingerprint")?,
            zcr_hz: req_finite_f64(fp_val, "zcr_hz", "fingerprint")?,
            bands_db: BandEnergyDb {
                lt_200_hz: req_finite_f64(bands_val, "lt_200_hz", "fingerprint.bands_db")?,
                b_200_1k_hz: req_finite_f64(bands_val, "b_200_1k_hz", "fingerprint.bands_db")?,
                b_1k_3k_hz: req_finite_f64(bands_val, "b_1k_3k_hz", "fingerprint.bands_db")?,
                b_3k_6k_hz: req_finite_f64(bands_val, "b_3k_6k_hz", "fingerprint.bands_db")?,
                b_6k_10k_hz: req_finite_f64(bands_val, "b_6k_10k_hz", "fingerprint.bands_db")?,
                b_10k_16k_hz: req_finite_f64(bands_val, "b_10k_16k_hz", "fingerprint.bands_db")?,
                gt_16k_hz: req_finite_f64(bands_val, "gt_16k_hz", "fingerprint.bands_db")?,
            },
        };

        let blend_arr = root
            .get("singer_blend")
            .and_then(Value::as_array)
            .ok_or_else(|| "missing or non-array field 'singer_blend'".to_string())?;
        let mut singer_blend = Vec::with_capacity(blend_arr.len());
        for (idx, item) in blend_arr.iter().enumerate() {
            let ctx = format!("singer_blend[{idx}]");
            if item.as_object().is_none() {
                return Err(format!("{ctx} must be a JSON object"));
            }
            let sid = req_u64(item, "singer_id", &ctx)?;
            let sid_usize = usize::try_from(sid)
                .map_err(|_| format!("{ctx}.singer_id {sid} out of range"))?;
            let weight = req_finite_f64(item, "weight", &ctx)? as f32;
            singer_blend.push((sid_usize, weight));
        }

        let sliders_val = root
            .get("sliders")
            .ok_or_else(|| "missing field 'sliders'".to_string())?;
        if sliders_val.as_object().is_none() {
            return Err("'sliders' must be a JSON object".to_string());
        }
        let def = SliderState::default();
        let chest_val = if sliders_val.get("chest").is_some() {
            req_finite_f64(sliders_val, "chest", "sliders")? as f32
        } else {
            req_finite_f64(sliders_val, "chest_weight", "sliders")? as f32
        };
        let width_val = if sliders_val.get("stereo_width").is_some() {
            req_finite_f64(sliders_val, "stereo_width", "sliders")? as f32
        } else {
            req_finite_f64(sliders_val, "double_width", "sliders")? as f32
        };
        let refine_steps_u64 = req_u64(sliders_val, "refine_steps", "sliders")?;
        let refine_steps = u32::try_from(refine_steps_u64)
            .map_err(|_| format!("sliders.refine_steps {refine_steps_u64} out of u32 range"))?;
        let mode = match sliders_val.get("mode") {
            Some(v) => {
                let s = v
                    .as_str()
                    .ok_or_else(|| "sliders.mode must be a string".to_string())?;
                PerfMode::parse(s)?
            }
            None => def.mode,
        };

        let sliders = SliderState {
            breath: req_finite_f64(sliders_val, "breath", "sliders")? as f32,
            tension: req_finite_f64(sliders_val, "tension", "sliders")? as f32,
            chest_weight: chest_val,
            air: req_finite_f64(sliders_val, "air", "sliders")? as f32,
            brightness: req_finite_f64(sliders_val, "brightness", "sliders")? as f32,
            formant_shift_st: opt_finite_f64(sliders_val, "formant_shift_st", "sliders")?
                .map(|v| v as f32)
                .unwrap_or(def.formant_shift_st),
            vibrato_rate_hz: opt_finite_f64(sliders_val, "vibrato_rate_hz", "sliders")?
                .map(|v| v as f32)
                .unwrap_or(def.vibrato_rate_hz),
            vibrato_depth: opt_finite_f64(sliders_val, "vibrato_depth", "sliders")?
                .map(|v| v as f32)
                .unwrap_or(def.vibrato_depth),
            scoop: opt_finite_f64(sliders_val, "scoop", "sliders")?
                .map(|v| v as f32)
                .unwrap_or(def.scoop),
            flip: opt_finite_f64(sliders_val, "flip", "sliders")?
                .map(|v| v as f32)
                .unwrap_or(def.flip),
            fry: req_finite_f64(sliders_val, "fry", "sliders")? as f32,
            double_width: width_val,
            gain_db: opt_finite_f64(sliders_val, "gain_db", "sliders")?
                .map(|v| v as f32)
                .unwrap_or(def.gain_db),
            refine_steps,
            refine_sigma: req_finite_f64(sliders_val, "refine_sigma", "sliders")? as f32,
            clean_studio: req_finite_f64(sliders_val, "clean_studio", "sliders")? as f32,
            mode,
        };

        let lora_arr = root
            .get("lora_blocks")
            .and_then(Value::as_array)
            .ok_or_else(|| "missing or non-array field 'lora_blocks'".to_string())?;
        let mut lora_blocks = Vec::with_capacity(lora_arr.len());
        for (idx, item) in lora_arr.iter().enumerate() {
            let s = item
                .as_str()
                .ok_or_else(|| format!("lora_blocks[{idx}] must be a string"))?;
            lora_blocks.push(s.to_string());
        }

        let shell = Self {
            schema,
            format,
            name,
            source_sr,
            source_duration_sec,
            fingerprint,
            singer_blend,
            sliders,
            lora_blocks,
            integrity_sha256: expected_sha,
        };
        shell.validate_fields()?;
        Ok(shell)
    }

    /// Primary anchor singer ID (highest weight in `singer_blend`, or `0`).
    pub fn primary_singer_id(&self) -> usize {
        self.singer_blend
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|&(id, _)| id)
            .unwrap_or(0)
    }

    /// Decode and SHA-256 verify all embedded `URSLORA1` entries in `self.lora_blocks`.
    pub fn decode_urslora1_blocks(&self) -> Result<Vec<Vec<u8>>, String> {
        let mut out = Vec::new();
        for (idx, entry) in self.lora_blocks.iter().enumerate() {
            if entry.trim().is_empty() {
                continue;
            }
            let raw = decode_urslora1_block_entry(entry)
                .map_err(|e| format!("lora_blocks[{idx}]: {e}"))?;
            out.push(raw);
        }
        Ok(out)
    }
}

/// Zero-dependency RFC 4648 standard Base64 decoder (zero `unwrap()`, ignores ASCII whitespace).
pub fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    let mut vals = Vec::with_capacity(input.len());
    let mut pad_count = 0usize;
    let mut saw_pad = false;

    for &b in input.as_bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            saw_pad = true;
            pad_count += 1;
            if pad_count > 2 {
                return Err("invalid base64: more than two '=' padding bytes".to_string());
            }
            vals.push(0u8);
            continue;
        }
        if saw_pad {
            return Err("invalid base64: data character after '=' padding".to_string());
        }
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => {
                return Err(format!("invalid base64 byte 0x{b:02x}"));
            }
        };
        vals.push(v);
    }

    if vals.is_empty() {
        return Ok(Vec::new());
    }
    if vals.len() % 4 != 0 {
        return Err(format!(
            "invalid base64 length {} (must be a multiple of 4)",
            vals.len()
        ));
    }

    let n_groups = vals.len() / 4;
    let out_len = n_groups * 3 - pad_count;
    let mut out = Vec::with_capacity(out_len);

    for g in 0..n_groups {
        let base = g * 4;
        let a = vals[base] as u32;
        let b = vals[base + 1] as u32;
        let c = vals[base + 2] as u32;
        let d = vals[base + 3] as u32;
        let is_last = g + 1 == n_groups;

        if is_last && pad_count == 2 {
            if (b & 0x0F) != 0 {
                return Err("invalid base64: non-zero trailing bits before '=='".to_string());
            }
            out.push(((a << 2) | (b >> 4)) as u8);
        } else if is_last && pad_count == 1 {
            if (c & 0x03) != 0 {
                return Err("invalid base64: non-zero trailing bits before '='".to_string());
            }
            out.push(((a << 2) | (b >> 4)) as u8);
            out.push((((b & 0x0F) << 4) | (c >> 2)) as u8);
        } else {
            out.push(((a << 2) | (b >> 4)) as u8);
            out.push((((b & 0x0F) << 4) | (c >> 2)) as u8);
            out.push((((c & 0x03) << 6) | d) as u8);
        }
    }
    Ok(out)
}

/// Zero-dependency RFC 4648 standard Base64 encoder.
pub fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    let mut i = 0usize;
    while i + 3 <= data.len() {
        let n = ((data[i] as u32) << 16) | ((data[i + 1] as u32) << 8) | (data[i + 2] as u32);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push(TABLE[(n & 0x3F) as usize] as char);
        i += 3;
    }
    let rem = data.len() - i;
    if rem == 1 {
        let n = (data[i] as u32) << 16;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = ((data[i] as u32) << 16) | ((data[i + 1] as u32) << 8);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push('=');
    }
    out
}

/// Decode and SHA-256 verify a `URSLORA1` entry from `UrsulaShell.lora_blocks`.
///
/// Accepts both the self-describing `train_urshell_lora.py` format
/// (`urslora1:r<rank>:a<alpha>:sha256:<hex16>:b64:<base64>`) and raw standard Base64.
pub fn decode_urslora1_block_entry(entry: &str) -> Result<Vec<u8>, String> {
    let trimmed = entry.trim();
    if trimmed.is_empty() {
        return Err("empty URSLORA1 block entry".to_string());
    }

    let (b64_part, expected_sha_prefix) = if let Some(rest) = trimmed.strip_prefix("urslora1:") {
        let (meta_part, b64) = rest
            .split_once(":b64:")
            .ok_or_else(|| "invalid urslora1 block entry: missing ':b64:' marker".to_string())?;
        let sha_prefix = meta_part
            .split(":sha256:")
            .nth(1)
            .map(|s| s.split(':').next().unwrap_or(""))
            .filter(|s| !s.is_empty());
        (b64, sha_prefix)
    } else {
        (trimmed, None)
    };

    let raw = base64_decode(b64_part)?;
    let parsed = crate::vocos::UrsLora1::from_bytes(&raw)?;
    if let Some(prefix) = expected_sha_prefix {
        let mut hex = String::with_capacity(64);
        for b in &parsed.sha256 {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        if !hex.starts_with(prefix) {
            return Err(format!(
                "URSLORA1 entry sha256 prefix mismatch: header says '{prefix}', actual '{hex}'"
            ));
        }
    }
    Ok(raw)
}

/// Load and strictly verify an `URSHELL1` `.shell` file from disk.
pub fn load_shell(path: &Path) -> Result<UrsulaShell, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read shell file '{}': {e}", path.display()))?;
    UrsulaShell::from_json_str(&raw)
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn req_string(obj: &Value, key: &str, ctx: &str) -> Result<String, String> {
    obj.get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| format!("missing or non-string field '{ctx}.{key}'"))
}

fn req_u64(obj: &Value, key: &str, ctx: &str) -> Result<u64, String> {
    obj.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("missing or non-integer field '{ctx}.{key}'"))
}

fn req_finite_f64(obj: &Value, key: &str, ctx: &str) -> Result<f64, String> {
    let v = obj
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("missing or non-numeric field '{ctx}.{key}'"))?;
    if !v.is_finite() {
        return Err(format!("non-finite numeric field '{ctx}.{key}'"));
    }
    Ok(v)
}

fn opt_finite_f64(obj: &Value, key: &str, ctx: &str) -> Result<Option<f64>, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(val) => {
            let v = val
                .as_f64()
                .ok_or_else(|| format!("non-numeric field '{ctx}.{key}'"))?;
            if !v.is_finite() {
                return Err(format!("non-finite numeric field '{ctx}.{key}'"));
            }
            Ok(Some(v))
        }
    }
}

fn validate_sliders(s: &SliderState) -> Result<(), String> {
    let checks: [(&str, f32, f32, f32); 15] = [
        ("breath", s.breath, BREATH_MIN, BREATH_MAX),
        ("tension", s.tension, TENSION_MIN, TENSION_MAX),
        ("chest", s.chest_weight, CHEST_WEIGHT_MIN, CHEST_WEIGHT_MAX),
        ("air", s.air, AIR_MIN, AIR_MAX),
        ("brightness", s.brightness, BRIGHTNESS_MIN, BRIGHTNESS_MAX),
        (
            "formant_shift_st",
            s.formant_shift_st,
            FORMANT_SHIFT_MIN,
            FORMANT_SHIFT_MAX,
        ),
        (
            "vibrato_rate_hz",
            s.vibrato_rate_hz,
            VIBRATO_RATE_MIN,
            VIBRATO_RATE_MAX,
        ),
        (
            "vibrato_depth",
            s.vibrato_depth,
            VIBRATO_DEPTH_MIN,
            VIBRATO_DEPTH_MAX,
        ),
        ("scoop", s.scoop, SCOOP_MIN, SCOOP_MAX),
        ("flip", s.flip, FLIP_MIN, FLIP_MAX),
        ("fry", s.fry, FRY_MIN, FRY_MAX),
        ("stereo_width", s.double_width, DOUBLE_WIDTH_MIN, DOUBLE_WIDTH_MAX),
        ("gain_db", s.gain_db, GAIN_DB_MIN, GAIN_DB_MAX),
        ("refine_sigma", s.refine_sigma, REFINE_SIGMA_MIN, REFINE_SIGMA_MAX),
        ("clean_studio", s.clean_studio, CLEAN_STUDIO_MIN, CLEAN_STUDIO_MAX),
    ];
    for (name, val, lo, hi) in checks {
        if !val.is_finite() || val < lo || val > hi {
            return Err(format!(
                "slider '{name}' value {val} out of valid range [{lo}, {hi}]"
            ));
        }
    }
    if s.refine_steps > REFINE_STEPS_MAX {
        return Err(format!(
            "slider 'refine_steps' {} exceeds max {}",
            s.refine_steps, REFINE_STEPS_MAX
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wav::write_wav_mono;
    use std::f64::consts::TAU;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_file(label: &str, ext: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "ursula_shell_test_{}_{}_{}.{}",
            label,
            std::process::id(),
            nanos,
            ext
        ))
    }

    /// Synthesize a deterministic harmonic + optional breath noise test vocal WAV.
    fn synth_test_voice(
        sr: u32,
        dur_sec: f64,
        f0_hz: f64,
        harmonic_rolloff: f64,
        noise_amp: f64,
    ) -> Vec<f32> {
        let n = (sr as f64 * dur_sec).round() as usize;
        let mut out = vec![0.0f32; n];
        let mut lcg: u64 = 0x517C_C1B7_2722_0A95;
        let nyq = sr as f64 * 0.48;
        for (i, sample) in out.iter_mut().enumerate() {
            let t = i as f64 / sr as f64;
            let mut val = 0.0f64;
            let mut k = 1usize;
            while (k as f64) * f0_hz < nyq && k <= 24 {
                let amp = (k as f64).powf(-harmonic_rolloff);
                val += amp * (TAU * (k as f64) * f0_hz * t).sin();
                k += 1;
            }
            if noise_amp > 0.0 {
                lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((lcg >> 33) as f64) / (u32::MAX as f64) * 2.0 - 1.0;
                val += noise_amp * u;
            }
            *sample = (val * 0.25).clamp(-0.95, 0.95) as f32;
        }
        out
    }

    #[test]
    fn test_clone_soprano_vs_bass_vs_breathy_and_roundtrip() {
        let sr = 48_000u32;

        // 1. Bright Soprano (C5 = 523.25 Hz, bright rolloff 0.85, clean)
        let sop_wav = tmp_file("soprano", "wav");
        let sop_buf = synth_test_voice(sr, 0.8, 523.25, 0.85, 0.01);
        write_wav_mono(&sop_wav, &sop_buf, sr).expect("write soprano wav");
        let sop_shell = clone_shell_from_wav(&sop_wav, Some("bright_soprano"))
            .expect("clone soprano shell");
        let _ = fs::remove_file(&sop_wav);

        // 2. Warm Bass (A2 = 110.0 Hz, steep dark rolloff 2.4, clean)
        let bass_wav = tmp_file("bass", "wav");
        let bass_buf = synth_test_voice(sr, 0.8, 110.0, 2.4, 0.005);
        write_wav_mono(&bass_wav, &bass_buf, sr).expect("write bass wav");
        let bass_shell =
            clone_shell_from_wav(&bass_wav, Some("warm_bass")).expect("clone bass shell");
        let _ = fs::remove_file(&bass_wav);

        // 3. Breathy Mid Voice (D4 = 293.66 Hz, soft rolloff 1.6, strong breath noise)
        let breath_wav = tmp_file("breathy", "wav");
        let breath_buf = synth_test_voice(sr, 0.8, 293.66, 1.6, 0.45);
        write_wav_mono(&breath_wav, &breath_buf, sr).expect("write breathy wav");
        let breath_shell =
            clone_shell_from_wav(&breath_wav, Some("breathy_mid")).expect("clone breathy shell");
        let _ = fs::remove_file(&breath_wav);

        // Verify accurate F0 extraction
        assert!(
            (sop_shell.fingerprint.f0_median_hz - 523.25).abs() < 12.0,
            "soprano F0 expected ~523 Hz, got {}",
            sop_shell.fingerprint.f0_median_hz
        );
        assert!(
            (bass_shell.fingerprint.f0_median_hz - 110.0).abs() < 6.0,
            "bass F0 expected ~110 Hz, got {}",
            bass_shell.fingerprint.f0_median_hz
        );
        assert!(
            (breath_shell.fingerprint.f0_median_hz - 293.66).abs() < 15.0,
            "breathy F0 expected ~294 Hz, got {}",
            breath_shell.fingerprint.f0_median_hz
        );

        // Verify spectral tilt and auto-calibrated sliders distinguish the three voices
        assert!(
            sop_shell.fingerprint.spectral_tilt_db_per_oct
                > bass_shell.fingerprint.spectral_tilt_db_per_oct,
            "soprano tilt ({}) should be brighter than bass ({})",
            sop_shell.fingerprint.spectral_tilt_db_per_oct,
            bass_shell.fingerprint.spectral_tilt_db_per_oct
        );
        assert!(
            breath_shell.sliders.breath > bass_shell.sliders.breath,
            "breathy voice breath ({}) should exceed clean bass ({})",
            breath_shell.sliders.breath,
            bass_shell.sliders.breath
        );
        assert!(
            bass_shell.sliders.chest_weight > sop_shell.sliders.chest_weight,
            "bass chest ({}) should exceed soprano ({})",
            bass_shell.sliders.chest_weight,
            sop_shell.sliders.chest_weight
        );

        // Verify top-4 simplex weights sum to 1.0 and primary anchors are distinct
        for sh in [&sop_shell, &bass_shell, &breath_shell] {
            assert_eq!(sh.schema, SHELL_SCHEMA_V1);
            assert_eq!(sh.format, SHELL_FORMAT_URSHELL1);
            assert_eq!(sh.singer_blend.len(), TOP_K_BLEND);
            let sum: f32 = sh.singer_blend.iter().map(|&(_, w)| w).sum();
            assert!(
                (sum - 1.0).abs() < 1e-3,
                "simplex weights must sum to 1.0 (got {sum})"
            );
            assert_eq!(sh.sliders.refine_steps, 0);
            assert!((sh.sliders.refine_sigma - 0.08).abs() < 1e-4);
            assert!(sh.lora_blocks.is_empty());
            assert_eq!(sh.integrity_sha256.len(), 64);
        }
        assert_ne!(
            sop_shell.primary_singer_id(),
            bass_shell.primary_singer_id(),
            "soprano and bass should project to distinct primary anchors"
        );
        assert_ne!(
            breath_shell.primary_singer_id(),
            bass_shell.primary_singer_id(),
            "breathy mid and bass should project to distinct primary anchors"
        );

        // Save -> load roundtrip
        let shell_path = tmp_file("roundtrip", "shell");
        sop_shell.save_shell(&shell_path).expect("save_shell");
        let loaded = load_shell(&shell_path).expect("load_shell");
        assert_eq!(loaded, sop_shell);

        // Tampered JSON must fail SHA-256 verification
        let raw = fs::read_to_string(&shell_path).expect("read saved shell");
        let tampered = raw.replace("\"bright_soprano\"", "\"tampered_name\"");
        assert_ne!(raw, tampered);
        let err = UrsulaShell::from_json_str(&tampered).expect_err("tampered shell must fail");
        assert!(
            err.contains("integrity_sha256 mismatch"),
            "expected SHA-256 mismatch error, got: {err}"
        );

        let _ = fs::remove_file(&shell_path);
    }

    #[test]
    fn test_malformed_and_corrupted_shell_inputs_never_panic() {
        for bad in [
            "",
            "{",
            "[]",
            "null",
            "{\"schema\": \"ursula/shell/v1\"}",
            "{\"integrity_sha256\": \"not_a_sha\"}",
            "{\"schema\":\"ursula/shell/v1\",\"format\":\"URSHELL1\",\"name\":\"x\",\"integrity_sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\"}",
            "{\"f0_median_hz\": NaN}",
            "{\"f0_median_hz\": Infinity}",
        ] {
            assert!(
                UrsulaShell::from_json_str(bad).is_err(),
                "malformed input must return Err: {bad:?}"
            );
        }
    }

    #[test]
    fn test_base64_and_urslora1_block_entry_roundtrip_and_tamper() {
        // Base64 round-trip across padding cases (0, 1, 2, 3, 17 bytes)
        for sample in [&b""[..], b"a", b"ab", b"abc", b"URSLORA1_test_123"] {
            let enc = base64_encode(sample);
            let dec = base64_decode(&enc).expect("base64_decode");
            assert_eq!(dec, sample);
        }
        // Invalid base64 inputs must cleanly return Err (zero panic)
        for bad in ["abc", "====", "a===", "ab=c", "ab$d", "AB=="] {
            assert!(base64_decode(bad).is_err(), "bad base64 must fail: {bad:?}");
        }

        // Build a valid URSLORA1 payload and test both `urslora1:...:b64:...` and raw base64.
        use crate::vocos::{
            UrsLora1, UrsLora1Header, UrsLora1Record, URSLORA1_LAYER_PWCONV1, URSLORA1_VERSION,
        };
        let lora = UrsLora1 {
            header: UrsLora1Header {
                version: URSLORA1_VERSION,
                rank: 2,
                alpha: 4.0,
                dim: 8,
                hidden_dim: 16,
                n_blocks: 1,
                n_adapters: 1,
                flags: 0,
            },
            records: vec![UrsLora1Record {
                block_idx: 0,
                layer_id: URSLORA1_LAYER_PWCONV1,
                in_features: 8,
                out_features: 16,
                lora_a: vec![0.1f32; 2 * 8],
                lora_b: vec![0.05f32; 16 * 2],
            }],
            sha256: [0u8; 32],
        };
        let raw = lora.to_bytes().expect("pack URSLORA1");
        let sha_hex = sha256_hex(&raw[..raw.len() - 32]);
        let b64 = base64_encode(&raw);
        let tagged = format!("urslora1:r2:a4:sha256:{}:b64:{b64}", &sha_hex[..16]);

        assert_eq!(
            decode_urslora1_block_entry(&tagged).expect("tagged urslora1 decode"),
            raw
        );
        assert_eq!(
            decode_urslora1_block_entry(&b64).expect("raw base64 urslora1 decode"),
            raw
        );

        // Tampered sha256 prefix must be rejected
        let bad_prefix = format!("urslora1:r2:a4:sha256:0000000000000000:b64:{b64}");
        assert!(decode_urslora1_block_entry(&bad_prefix).is_err());

        // Tampered payload byte must be rejected by SHA-256
        let mut tampered_raw = raw.clone();
        tampered_raw[44] ^= 0x01;
        let tampered_tagged = format!(
            "urslora1:r2:a4:sha256:{}:b64:{}",
            &sha_hex[..16],
            base64_encode(&tampered_raw)
        );
        assert!(decode_urslora1_block_entry(&tampered_tagged).is_err());
    }
}
