//! Clean-room pure-Rust port of OpenSing v0.2.0 `formant-dsp` (MIT) 2-pole resonator
//! singing synthesizer and expressive F0 curve generator.
//!
//! Zero external crates; safe against empty/short scores, invalid rates/BPM, and unknown symbols.

use crate::g2p::{is_vowel_symbol, lyric_to_phonemes_lang, G2pOverrides};

/// Global score defaults matching `opensing/score/v1`.
#[derive(Clone, Debug)]
pub struct DspDefaults {
    pub mode: String,
    pub vibrato: f64,
    pub breathiness: f64,
    pub tension: f64,
    pub gender: f64,
    pub auto_pitch: bool,
}

impl Default for DspDefaults {
    fn default() -> Self {
        Self {
            mode: "bright".to_string(),
            vibrato: 0.45,
            breathiness: 0.15,
            tension: 0.15,
            gender: 0.0,
            auto_pitch: true,
        }
    }
}

/// Voice profile loaded from `model/profile.json`.
#[derive(Clone, Debug)]
pub struct DspProfile {
    pub formant_scale: f64,
}

impl Default for DspProfile {
    fn default() -> Self {
        Self {
            formant_scale: 1.04,
        }
    }
}

/// Per-track synthesis offsets (used for lead and `derive_from` harmonies/doubles).
#[derive(Clone, Debug, Default)]
pub struct DspTrackParams {
    pub detune_cents: f64,
    pub gender_offset: f64,
    pub transpose: i32,
    pub seed: u64,
}

/// Single note event consumed by the formant-DSP renderer.
#[derive(Clone, Debug)]
pub struct DspNote {
    pub start_beat: f64,
    pub duration: f64,
    pub midi: i32,
    pub lyric: String,
    pub lang: String,
    pub mode: String,
    /// Optional space-separated explicit phoneme override (e.g. `"K AO F"`).
    pub phonemes: Option<String>,
    pub vibrato: Option<f64>,
    pub breathiness: Option<f64>,
    pub tension: Option<f64>,
    pub gender: Option<f64>,
    pub flip: bool,
    pub scoop: Option<bool>,
    pub gain_db: f64,
}

impl Default for DspNote {
    fn default() -> Self {
        Self {
            start_beat: 0.0,
            duration: 1.0,
            midi: 60,
            lyric: "la".to_string(),
            lang: "en".to_string(),
            mode: "bright".to_string(),
            phonemes: None,
            vibrato: None,
            breathiness: None,
            tension: None,
            gender: None,
            flip: false,
            scoop: None,
            gain_db: 0.0,
        }
    }
}

/// Convert a MIDI note number to frequency in Hz (`A4 = 69 -> 440.0 Hz`).
#[inline]
pub fn midi_to_hz(midi: f64) -> f64 {
    440.0 * 2.0_f64.powf((midi - 69.0) / 12.0)
}

/// Deterministic SplitMix64 + Box-Muller standard normal PRNG (f64).
#[derive(Clone, Debug)]
struct DspRng {
    state: u64,
    spare: Option<f64>,
}

impl DspRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
            spare: None,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64_open(&mut self) -> f64 {
        // 53-bit uniform in (0, 1)
        let u = (self.next_u64() >> 11) as f64;
        (u + 0.5) / 9_007_199_254_740_992.0
    }

    #[inline]
    fn randn(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.next_f64_open().max(1e-12);
        let u2 = self.next_f64_open();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }
}

/// Normalize a phoneme token by stripping `ja_` prefix, trailing stress digits, and uppercasing.
fn normalize_ph_upper(tok: &str) -> String {
    let trimmed = tok.trim();
    let stripped = trimmed
        .strip_prefix("ja_")
        .unwrap_or(trimmed)
        .trim_end_matches(|c: char| c.is_ascii_digit());
    stripped.to_ascii_uppercase()
}

/// Female soprano/mezzo vowel formant targets `((F1, F2, F3), (B1, B2, B3))` in Hz.
fn vowel_formants(vowel: &str) -> ([f64; 3], [f64; 3]) {
    let key = normalize_ph_upper(vowel);
    match key.as_str() {
        "A" | "AA" => ([820.0, 1280.0, 2850.0], [85.0, 110.0, 160.0]),
        "I" | "IY" => ([330.0, 2550.0, 3250.0], [65.0, 110.0, 180.0]),
        "U" | "UW" => ([375.0, 1020.0, 2650.0], [75.0, 105.0, 160.0]),
        "E" => ([520.0, 2150.0, 2950.0], [75.0, 110.0, 170.0]),
        "O" => ([510.0, 960.0, 2750.0], [80.0, 105.0, 165.0]),
        "AE" => ([740.0, 1950.0, 2900.0], [85.0, 115.0, 170.0]),
        "AH" => ([660.0, 1450.0, 2800.0], [85.0, 115.0, 170.0]),
        "AX" => ([540.0, 1480.0, 2600.0], [80.0, 110.0, 165.0]),
        "AO" => ([560.0, 960.0, 2750.0], [80.0, 105.0, 165.0]),
        "AW" => ([780.0, 1200.0, 2750.0], [85.0, 110.0, 165.0]),
        "AY" => ([760.0, 1650.0, 2950.0], [85.0, 115.0, 170.0]),
        "EH" => ([590.0, 2050.0, 2950.0], [75.0, 115.0, 170.0]),
        "ER" => ([520.0, 1520.0, 2050.0], [80.0, 110.0, 150.0]),
        "EY" => ([480.0, 2250.0, 3000.0], [70.0, 110.0, 175.0]),
        "IH" => ([430.0, 2280.0, 3050.0], [70.0, 110.0, 175.0]),
        "OW" => ([500.0, 950.0, 2750.0], [80.0, 105.0, 165.0]),
        "OY" => ([520.0, 1250.0, 2800.0], [80.0, 110.0, 165.0]),
        "UH" => ([450.0, 1180.0, 2700.0], [75.0, 105.0, 165.0]),
        _ => ([820.0, 1280.0, 2850.0], [85.0, 110.0, 160.0]),
    }
}

fn is_fricative(tok: &str) -> bool {
    matches!(
        normalize_ph_upper(tok).as_str(),
        "S" | "SH" | "F" | "TH" | "HH" | "H" | "TS" | "CH" | "Z" | "ZH" | "V" | "J" | "JH" | "DH"
    )
}

fn is_high_sibilant(tok: &str) -> bool {
    matches!(
        normalize_ph_upper(tok).as_str(),
        "S" | "SH" | "TS" | "CH"
    )
}

fn is_plosive(tok: &str) -> bool {
    matches!(
        normalize_ph_upper(tok).as_str(),
        "P" | "T" | "K" | "B" | "D" | "G" | "CL"
    )
}

fn is_nasal(tok: &str) -> bool {
    matches!(normalize_ph_upper(tok).as_str(), "M" | "N" | "NG")
}

/// 2-pole all-pole resonator matching `scipy.signal.lfilter([1 - r], [1, -2r cos w, r^2], x)`.
fn resonator(x: &[f64], freq_hz: f64, bw_hz: f64, sr: f64) -> Vec<f64> {
    let mut out = vec![0.0f64; x.len()];
    if x.is_empty() || sr <= 0.0 || !sr.is_finite() {
        return out;
    }
    let bw = if bw_hz.is_finite() {
        bw_hz.max(1.0)
    } else {
        100.0
    };
    let f = if freq_hz.is_finite() {
        freq_hz.clamp(20.0, sr * 0.45)
    } else {
        (sr * 0.1).clamp(20.0, sr * 0.45)
    };
    let r = (-std::f64::consts::PI * bw / sr).exp();
    let w = std::f64::consts::TAU * f / sr;
    let b0 = 1.0 - r;
    let a1 = -2.0 * r * w.cos();
    let a2 = r * r;

    let mut y1 = 0.0f64;
    let mut y2 = 0.0f64;
    for (i, &xi) in x.iter().enumerate() {
        let yi = b0 * xi - a1 * y1 - a2 * y2;
        out[i] = yi;
        y2 = y1;
        y1 = yi;
    }
    out
}

/// Generate a deterministic, musically expressive F0 contour in Hz for one note
/// (clean-room port of OpenSing v0.2.0 `expression.py::generate_note_f0_curve`).
pub fn generate_note_f0_curve(
    note: &DspNote,
    prev_note: Option<&DspNote>,
    next_note: Option<&DspNote>,
    n_frames: usize,
    frame_sec: f64,
    defaults: &DspDefaults,
    detune_cents: f64,
    transpose: i32,
) -> Vec<f64> {
    if n_frames == 0 {
        return Vec::new();
    }
    let safe_frame_sec = if frame_sec.is_finite() && frame_sec > 0.0 {
        frame_sec
    } else {
        0.005
    };
    let detune = if detune_cents.is_finite() {
        detune_cents
    } else {
        0.0
    };
    let target_midi = (note.midi.saturating_add(transpose)) as f64 + detune / 100.0;
    let deadpan = note.mode == "deadpan" || !defaults.auto_pitch;
    if deadpan {
        return vec![midi_to_hz(target_midi); n_frames];
    }

    let dur_sec = n_frames as f64 * safe_frame_sec;
    let vib_amt = {
        let raw = note.vibrato.unwrap_or(defaults.vibrato);
        if raw.is_finite() {
            raw.clamp(0.0, 2.0)
        } else {
            0.0
        }
    };
    let mut cents = vec![0.0f64; n_frames];

    // 1. Phrase-start or upward-leap scoop
    let is_phrase_start = match prev_note {
        None => true,
        Some(prev) => (note.start_beat - (prev.start_beat + prev.duration)) > 0.25,
    };
    let use_scoop = note.scoop.unwrap_or_else(|| {
        (is_phrase_start && dur_sec >= 0.30)
            || prev_note
                .map(|p| note.midi > p.midi.saturating_add(2))
                .unwrap_or(false)
    });
    if use_scoop && dur_sec >= 0.20 {
        let scoop_dur = (dur_sec * 0.18).min(0.065);
        let scoop_depth = if is_phrase_start { -38.0 } else { -45.0 };
        for (i, c) in cents.iter_mut().enumerate() {
            let t = i as f64 * safe_frame_sec;
            if t >= scoop_dur {
                break;
            }
            let u = t / scoop_dur;
            *c += scoop_depth * (1.0 - u) * (1.0 - u);
        }
    }

    // 2. Gentle upward-leap overshoot
    if let Some(prev) = prev_note {
        if note.midi >= prev.midi.saturating_add(4) && dur_sec >= 0.24 {
            let over_start = 0.05;
            let over_len = (dur_sec * 0.22).min(0.08);
            for (i, c) in cents.iter_mut().enumerate() {
                let t = i as f64 * safe_frame_sec;
                if t >= over_start && t < over_start + over_len {
                    let u = (t - over_start) / over_len;
                    *c += 18.0 * (std::f64::consts::PI * u).sin();
                }
            }
        }
    }

    // 3. Delayed vibrato on sustained notes
    if vib_amt > 0.0 && dur_sec >= 0.38 {
        let vib_start = (dur_sec * 0.38).min(0.22);
        let vib_rate_hz = 5.3 + if note.mode == "power" { 0.25 } else { 0.0 };
        let mode_scale = match note.mode.as_str() {
            "power" => 1.10,
            "soft" => 0.85,
            _ => 1.0,
        };
        let vib_depth_cents = 22.0 * vib_amt * mode_scale;
        for (i, c) in cents.iter_mut().enumerate() {
            let t = i as f64 * safe_frame_sec;
            if t >= vib_start {
                let ramp = ((t - vib_start) / 0.18).clamp(0.0, 1.0);
                let tail_fade = ((dur_sec - t) / 0.12).clamp(0.0, 1.0);
                *c += vib_depth_cents
                    * ramp
                    * tail_fade
                    * (std::f64::consts::TAU * vib_rate_hz * (t - vib_start)).sin();
            }
        }
    }

    // 4. Vocal flip (^) near note end
    if note.flip && dur_sec >= 0.20 {
        let flip_len = (dur_sec * 0.28).min(0.11);
        let flip_start = dur_sec - flip_len;
        for (i, c) in cents.iter_mut().enumerate() {
            let t = i as f64 * safe_frame_sec;
            if t >= flip_start {
                let u = (t - flip_start) / flip_len;
                *c += 190.0 * (0.5 * std::f64::consts::PI * u).sin();
            }
        }
    }

    // 5. Soft phrase-end release fall
    let is_phrase_end = match next_note {
        None => true,
        Some(nxt) => (nxt.start_beat - (note.start_beat + note.duration)) > 0.30,
    };
    if is_phrase_end && !note.flip && dur_sec >= 0.32 {
        let fall_len = (dur_sec * 0.25).min(0.12);
        let fall_start = dur_sec - fall_len;
        for (i, c) in cents.iter_mut().enumerate() {
            let t = i as f64 * safe_frame_sec;
            if t >= fall_start {
                let u = (t - fall_start) / fall_len;
                *c -= 30.0 * u * u;
            }
        }
    }

    cents
        .into_iter()
        .map(|c| midi_to_hz(target_midi + c / 100.0))
        .collect()
}

fn glottal_source(
    f0_samples: &[f64],
    sr: f64,
    tension: f64,
    breathiness: f64,
    rng: &mut DspRng,
) -> Vec<f64> {
    let n = f0_samples.len();
    let mut sig = vec![0.0f64; n];
    let safe_tension = if tension.is_finite() {
        tension.clamp(-1.0, 1.0)
    } else {
        0.15
    };
    let safe_breath = if breathiness.is_finite() {
        breathiness.clamp(0.0, 1.0)
    } else {
        0.15
    };
    let tilt = 1.35 - 0.45 * safe_tension;
    let max_h = 18usize;
    let inv_h_amp: Vec<f64> = (1..=max_h).map(|h| 1.0 / (h as f64).powf(tilt)).collect();

    let mut phase = 0.0f64;
    let mut raw_noise = vec![0.0f64; n];
    for i in 0..n {
        let f0 = if f0_samples[i].is_finite() {
            f0_samples[i].max(0.0)
        } else {
            0.0
        };
        phase = (phase + f0 / sr).fract();
        let mut s = 0.0f64;
        for h in 1..=max_h {
            let hf = h as f64;
            let rolloff = ((sr * 0.42 - f0 * hf) / 800.0).clamp(0.0, 1.0);
            if rolloff > 0.0 {
                s += inv_h_amp[h - 1] * rolloff * (std::f64::consts::TAU * hf * phase).sin();
            }
        }
        sig[i] = s;
        raw_noise[i] = rng.randn();
    }

    let filt_noise = resonator(&raw_noise, 2600.0, 1400.0, sr);
    let breath_gain = 0.04 + 0.22 * safe_breath;
    for (s, ns) in sig.iter_mut().zip(filt_noise.iter()) {
        *s += breath_gain * *ns;
    }
    sig
}

fn linear_interp_frames(frames: &[f64], n_samp: usize) -> Vec<f64> {
    if frames.is_empty() || n_samp == 0 {
        return Vec::new();
    }
    if frames.len() == 1 || n_samp == 1 {
        return vec![frames[0]; n_samp];
    }
    let last_f = (frames.len() - 1) as f64;
    let denom = (n_samp - 1) as f64;
    (0..n_samp)
        .map(|i| {
            let pos = (i as f64 / denom) * last_f;
            let lo = pos.floor() as usize;
            let hi = (lo + 1).min(frames.len() - 1);
            let frac = pos - lo as f64;
            frames[lo] * (1.0 - frac) + frames[hi] * frac
        })
        .collect()
}

/// Synthesize a track of notes using the clean-room `formant-dsp` 2-pole resonator engine.
/// Returns mono `Vec<f32>` at `sample_rate` Hz (48000 Hz recommended) with safe peak headroom
/// (scaled to `0.89` if peak exceeds `0.92`). Zero panics on empty/short/malformed inputs.
pub fn synth_track_dsp(
    notes: &[DspNote],
    bpm: f64,
    sample_rate: u32,
    defaults: &DspDefaults,
    profile: &DspProfile,
    g2p_overrides: Option<&G2pOverrides>,
    track: &DspTrackParams,
) -> Vec<f32> {
    if sample_rate == 0 {
        return Vec::new();
    }
    if notes.is_empty() {
        return vec![0.0f32; sample_rate as usize];
    }

    let sr = sample_rate as f64;
    let safe_bpm = if bpm.is_finite() && bpm > 0.0 {
        bpm
    } else {
        120.0
    };
    let sec_per_beat = 60.0 / safe_bpm;

    let end_sec = notes
        .iter()
        .map(|n| {
            let sb = if n.start_beat.is_finite() {
                n.start_beat.max(0.0)
            } else {
                0.0
            };
            let dur = if n.duration.is_finite() {
                n.duration.max(0.0)
            } else {
                0.0
            };
            (sb + dur) * sec_per_beat
        })
        .fold(0.0f64, f64::max)
        + 0.45;
    let raw_total = (end_sec * sr).ceil();
    if !raw_total.is_finite() || raw_total < 1.0 {
        return vec![0.0f32; sample_rate as usize];
    }
    let total_samples = raw_total.min(sr * 3600.0) as usize;
    let mut out = vec![0.0f64; total_samples];
    let mut rng = DspRng::new(track.seed);

    let base_formant_scale = if profile.formant_scale.is_finite() && profile.formant_scale > 0.0 {
        profile.formant_scale
    } else {
        1.04
    };
    let frame_sec = 0.005; // 5 ms control frame
    let mut last_vowel = "AA".to_string();

    for (idx, note) in notes.iter().enumerate() {
        let prev_n = idx.checked_sub(1).and_then(|i| notes.get(i));
        let next_n = notes.get(idx + 1);

        let sb = if note.start_beat.is_finite() {
            note.start_beat.max(0.0)
        } else {
            0.0
        };
        let dur_beats = if note.duration.is_finite() {
            note.duration.max(0.0)
        } else {
            0.0
        };
        let raw_start = (sb * sec_per_beat * sr).round();
        if !raw_start.is_finite() || raw_start >= total_samples as f64 {
            continue;
        }
        let start_s = raw_start.max(0.0) as usize;
        let dur_sec = (dur_beats * sec_per_beat).max(0.06);
        let raw_n_samp = (dur_sec * sr).round();
        if !raw_n_samp.is_finite() || raw_n_samp <= 0.0 {
            continue;
        }
        let n_samp = (raw_n_samp.min(total_samples as f64) as usize)
            .min(total_samples.saturating_sub(start_s));
        if n_samp <= 64 {
            continue;
        }

        let n_frames = ((dur_sec / frame_sec).ceil() as usize).max(2);
        let f0_frames = generate_note_f0_curve(
            note,
            prev_n,
            next_n,
            n_frames,
            frame_sec,
            defaults,
            track.detune_cents,
            track.transpose,
        );
        let f0_samples = linear_interp_frames(&f0_frames, n_samp);

        let mut tension = note.tension.unwrap_or(defaults.tension);
        let mut breath = note.breathiness.unwrap_or(defaults.breathiness);
        let gender = note.gender.unwrap_or(defaults.gender) + track.gender_offset;
        if note.mode == "power" {
            tension += 0.35;
        } else if note.mode == "soft" {
            tension -= 0.25;
            breath += 0.25;
        }

        let g2p = lyric_to_phonemes_lang(
            &note.lyric,
            &note.lang,
            g2p_overrides,
            note.phonemes.as_deref(),
        );
        let (vowel, onset_cons): (String, Option<&str>) = if g2p.is_continuation && idx > 0 {
            (last_vowel.clone(), None)
        } else {
            let v = g2p
                .phonemes
                .iter()
                .find(|p| is_vowel_symbol(p))
                .cloned()
                .unwrap_or_else(|| "AA".to_string());
            let onset = g2p
                .phonemes
                .iter()
                .take(2)
                .find(|p| !is_vowel_symbol(p))
                .map(|s| s.as_str());
            last_vowel = v.clone();
            (v, onset)
        };

        let src = glottal_source(&f0_samples, sr, tension, breath, &mut rng);

        // Formant filtering scaled by gender offset
        let gender_clamped = if gender.is_finite() {
            gender.clamp(-3.0, 3.0)
        } else {
            0.0
        };
        let formant_scale = (base_formant_scale * 2.0_f64.powf(-0.35 * gender_clamped)).clamp(0.4, 2.5);
        let ([f1, f2, f3], [b1, b2, b3]) = vowel_formants(&vowel);
        let v1 = resonator(&src, f1 * formant_scale, b1, sr);
        let v2 = resonator(&src, f2 * formant_scale, b2, sr);
        let v3 = resonator(&src, f3 * formant_scale, b3, sr);
        let mut voiced: Vec<f64> = (0..n_samp)
            .map(|i| 0.55 * v1[i] + 0.32 * v2[i] + 0.18 * v3[i])
            .collect();

        // Consonant attack burst/frication for crisp syllable articulation
        let attack_samp = ((0.055 * sr) as usize).min(n_samp / 3);
        if let Some(c0) = onset_cons {
            if attack_samp > 32 {
                if is_fricative(c0) {
                    let raw_b: Vec<f64> = (0..attack_samp).map(|_| rng.randn()).collect();
                    let fc = if is_high_sibilant(c0) { 4800.0 } else { 3100.0 };
                    let burst = resonator(&raw_b, fc, 1200.0, sr);
                    let denom = (attack_samp - 1) as f64;
                    for i in 0..attack_samp {
                        let env_b = 0.5 * (1.0 - (std::f64::consts::TAU * i as f64 / denom).cos());
                        voiced[i] = voiced[i] * 0.25 + 0.32 * burst[i] * env_b;
                    }
                } else if is_plosive(c0) {
                    let raw_b: Vec<f64> = (0..attack_samp).map(|_| rng.randn()).collect();
                    let burst = resonator(&raw_b, 2200.0, 900.0, sr);
                    let denom = (attack_samp - 1) as f64;
                    for i in 0..attack_samp {
                        let env_b = (-6.0 * i as f64 / denom).exp();
                        voiced[i] = voiced[i] * 0.15 + 0.42 * burst[i] * env_b;
                    }
                } else if is_nasal(c0) {
                    let nas = resonator(&voiced[..attack_samp], 320.0, 120.0, sr);
                    voiced[..attack_samp].copy_from_slice(&nas);
                }
            }
        }

        // Smooth musical amplitude envelope
        let atk = ((0.022 * sr) as usize).min(n_samp / 4);
        let rel = ((0.045 * sr) as usize).min(n_samp / 3);
        let gain_db = if note.gain_db.is_finite() {
            note.gain_db.clamp(-60.0, 24.0)
        } else {
            0.0
        };
        let gain = 10.0_f64.powf(gain_db / 20.0);

        let mut peak = 1e-9_f64;
        for i in 0..n_samp {
            let mut e = 1.0f64;
            if atk > 1 && i < atk {
                e *= i as f64 / (atk - 1) as f64;
            }
            if rel > 1 && i >= n_samp - rel {
                let rem = n_samp - 1 - i;
                e *= rem as f64 / (rel - 1) as f64;
            }
            let s = voiced[i] * e * gain;
            voiced[i] = s;
            let a = s.abs();
            if a.is_finite() && a > peak {
                peak = a;
            }
        }

        let target = if note.mode == "soft" { 0.45 } else { 0.65 };
        let scale = target / peak;
        for i in 0..n_samp {
            let s = voiced[i] * scale;
            if s.is_finite() {
                out[start_s + i] += s;
            }
        }
    }

    let mut max_abs = 0.0f64;
    for s in out.iter_mut() {
        if !s.is_finite() {
            *s = 0.0;
        }
        let a = s.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let norm = if max_abs > 0.92 {
        0.89 / max_abs
    } else {
        1.0
    };
    out.into_iter().map(|s| (s * norm) as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_notes() -> Vec<DspNote> {
        vec![
            DspNote {
                start_beat: 0.0,
                duration: 1.0,
                midi: 69, // A4 = 440 Hz
                lyric: "mid".to_string(),
                lang: "en".to_string(),
                mode: "bright".to_string(),
                ..DspNote::default()
            },
            DspNote {
                start_beat: 1.0,
                duration: 1.0,
                midi: 72, // C5
                lyric: "night".to_string(),
                lang: "en".to_string(),
                mode: "power".to_string(),
                flip: true,
                ..DspNote::default()
            },
            DspNote {
                start_beat: 2.0,
                duration: 1.0,
                midi: 74, // D5
                lyric: "しゃ".to_string(),
                lang: "ja".to_string(),
                mode: "soft".to_string(),
                breathiness: Some(0.35),
                tension: Some(0.05),
                gender: Some(0.1),
                ..DspNote::default()
            },
            DspNote {
                start_beat: 3.0,
                duration: 1.0,
                midi: 76, // E5
                lyric: "-".to_string(),
                lang: "ja".to_string(),
                mode: "bright".to_string(),
                ..DspNote::default()
            },
        ]
    }

    #[test]
    fn test_synth_dsp_deterministic_finite_and_headroom() {
        let notes = sample_notes();
        let defaults = DspDefaults::default();
        let profile = DspProfile { formant_scale: 1.05 };
        let p42 = DspTrackParams { seed: 42, ..DspTrackParams::default() };
        let p99 = DspTrackParams { seed: 99, ..DspTrackParams::default() };

        let a = synth_track_dsp(&notes, 120.0, 48_000, &defaults, &profile, None, &p42);
        let b = synth_track_dsp(&notes, 120.0, 48_000, &defaults, &profile, None, &p42);
        let c = synth_track_dsp(&notes, 120.0, 48_000, &defaults, &profile, None, &p99);

        // 4 beats at 120 bpm = 2.0 s + 0.45 s tail = 2.45 s (matches OpenSing `np.ceil(end_sec * sr)`)
        let expected_len = ((2.0_f64 + 0.45) * 48_000.0).ceil() as usize;
        assert_eq!(a.len(), expected_len);
        assert_eq!(a, b, "same seed must yield bit-identical PCM");
        assert_ne!(a, c, "different seeds must yield distinct noise bursts");

        assert!(a.iter().all(|s| s.is_finite()));
        let peak = a.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        let rms = (a.iter().map(|s| (*s as f64) * (*s as f64)).sum::<f64>() / a.len() as f64).sqrt();
        assert!(peak <= 0.92 + 1e-6, "peak exceeded headroom: {}", peak);
        assert!(rms > 0.05, "rendered audio unexpectedly quiet (rms={})", rms);
    }

    #[test]
    fn test_synth_dsp_edge_cases_no_panic() {
        let defaults = DspDefaults::default();
        let profile = DspProfile::default();
        let track = DspTrackParams::default();

        // Empty score -> 1 s silence
        let empty = synth_track_dsp(&[], 120.0, 48_000, &defaults, &profile, None, &track);
        assert_eq!(empty.len(), 48_000);
        assert!(empty.iter().all(|&s| s == 0.0));

        // Zero sample rate -> empty vec
        assert!(synth_track_dsp(&[], 120.0, 0, &defaults, &profile, None, &track).is_empty());

        // Tiny duration, negative bpm, NaN expression params, unknown phoneme override, extreme gender_offset
        let weird = vec![DspNote {
            start_beat: -1.0,
            duration: 0.001,
            midi: 60,
            lyric: "???".to_string(),
            lang: "en".to_string(),
            mode: "bright".to_string(),
            phonemes: Some("UNKNOWN_TOKEN".to_string()),
            vibrato: Some(f64::NAN),
            breathiness: Some(f64::NAN),
            tension: Some(f64::INFINITY),
            gender: Some(f64::NAN),
            gain_db: 12.0,
            ..DspNote::default()
        }];
        let out = synth_track_dsp(
            &weird,
            -50.0,
            44_100,
            &defaults,
            &profile,
            None,
            &DspTrackParams {
                gender_offset: 2.0,
                ..track
            },
        );
        assert!(!out.is_empty());
        assert!(out.iter().all(|s| s.is_finite() && s.abs() <= 0.92 + 1e-6));
    }

    #[test]
    fn test_expression_f0_deadpan_and_vibrato_and_flip() {
        let note = DspNote {
            midi: 69,
            duration: 2.0,
            mode: "deadpan".to_string(),
            ..DspNote::default()
        };
        let defaults = DspDefaults::default();
        let deadpan = generate_note_f0_curve(&note, None, None, 200, 0.005, &defaults, 0.0, 0);
        assert!(deadpan.iter().all(|&f| (f - 440.0).abs() < 1e-9));

        // Vibrato modulates sustained bright note
        let vib_note = DspNote {
            mode: "bright".to_string(),
            vibrato: Some(0.8),
            flip: true,
            ..note.clone()
        };
        let expr = generate_note_f0_curve(&vib_note, None, None, 200, 0.005, &defaults, 0.0, 0);
        let max_f = expr.iter().copied().fold(0.0f64, f64::max);
        let min_f = expr.iter().copied().fold(f64::MAX, f64::min);
        assert!(max_f > 470.0, "flip should push tail upward (max={})", max_f);
        assert!(min_f < 438.0, "scoop/vibrato should dip below 440 (min={})", min_f);

        // Gender offset shifts formant timbre (outputs differ)
        let prof = DspProfile::default();
        let g_lo = synth_track_dsp(
            &[DspNote { mode: "bright".to_string(), lyric: "ah".to_string(), ..DspNote::default() }],
            120.0,
            48_000,
            &defaults,
            &prof,
            None,
            &DspTrackParams { gender_offset: -0.5, seed: 7, ..DspTrackParams::default() },
        );
        let g_hi = synth_track_dsp(
            &[DspNote { mode: "bright".to_string(), lyric: "ah".to_string(), ..DspNote::default() }],
            120.0,
            48_000,
            &defaults,
            &prof,
            None,
            &DspTrackParams { gender_offset: 0.5, seed: 7, ..DspTrackParams::default() },
        );
        assert_ne!(g_lo, g_hi);

        // formantScale shifts timbre (outputs differ)
        let f_lo = synth_track_dsp(
            &[DspNote { mode: "bright".to_string(), lyric: "ah".to_string(), ..DspNote::default() }],
            120.0,
            48_000,
            &defaults,
            &DspProfile { formant_scale: 0.90 },
            None,
            &DspTrackParams { seed: 7, ..DspTrackParams::default() },
        );
        let f_hi = synth_track_dsp(
            &[DspNote { mode: "bright".to_string(), lyric: "ah".to_string(), ..DspNote::default() }],
            120.0,
            48_000,
            &defaults,
            &DspProfile { formant_scale: 1.20 },
            None,
            &DspTrackParams { seed: 7, ..DspTrackParams::default() },
        );
        assert_ne!(f_lo, f_hi);

        // breathiness & tension affect rendered waveform
        let b_lo = synth_track_dsp(
            &[DspNote { lyric: "ah".to_string(), breathiness: Some(0.0), tension: Some(-0.5), ..DspNote::default() }],
            120.0,
            48_000,
            &defaults,
            &prof,
            None,
            &DspTrackParams { seed: 7, ..DspTrackParams::default() },
        );
        let b_hi = synth_track_dsp(
            &[DspNote { lyric: "ah".to_string(), breathiness: Some(0.9), tension: Some(0.8), ..DspNote::default() }],
            120.0,
            48_000,
            &defaults,
            &prof,
            None,
            &DspTrackParams { seed: 7, ..DspTrackParams::default() },
        );
        assert_ne!(b_lo, b_hi);
    }
}
