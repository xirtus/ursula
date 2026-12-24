//! Expressive F0 contour synthesis & pitch post-processing ported from OpenSing `expression.py`.
//!
//! Zero external crates. Uses deterministic `SplitMix64` PRNG for reproducible `--seed` takes.

use std::f64::consts::PI;

use crate::oscore::{hanning_glide_kernel, midi_to_hz, Defaults, Note, NoteSpan, PitchSpan};

/// Threshold (semitones) within which a note's vowel median stays untouched by `hold_tune`.
pub const TUNE_SLACK_SEMITONES: f64 = 0.25;

// ============================================================================
// 1. Deterministic `SplitMix64` PRNG (Zero External Crates)
// ============================================================================

/// Fast deterministic 64-bit PRNG for reproducible `--seed` performance rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform floating-point value in `[0.0, 1.0)` using top 53 bits.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform floating-point value in `[-1.0, 1.0)`.
    #[inline]
    pub fn next_signed(&mut self) -> f64 {
        self.next_f64() * 2.0 - 1.0
    }
}

/// Derive a deterministic per-track seed matching OpenSing convention (`seed + idx * 101`).
#[inline]
pub fn track_seed(base_seed: u64, track_index: usize) -> u64 {
    base_seed.wrapping_add((track_index as u64).wrapping_mul(101))
}

/// Derive Ursula's deterministic double-track right-channel seed.
#[inline]
pub fn double_track_right_seed(base_seed: u64) -> u64 {
    base_seed
        .wrapping_add(1337)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

// ============================================================================
// 2. Note-Level Expressive F0 Curve (OpenSing `expression.py` Parity)
// ============================================================================

/// Generate a deterministic, musically expressive F0 (Hz) curve for one note.
///
/// Mirrors OpenSing `generate_note_f0_curve`: phrase-start / upward-leap scoop,
/// upward-leap overshoot, delayed vibrato (mode-scaled), vocal flip (`+190 cents`),
/// and soft phrase-end release fall unless `mode == "deadpan"` or `!defaults.auto_pitch`.
pub fn generate_note_f0_curve(
    note: &Note,
    prev_note: Option<&Note>,
    next_note: Option<&Note>,
    n_frames: usize,
    frame_sec: f64,
    defaults: &Defaults,
    detune_cents: f64,
    transpose: i32,
) -> Vec<f64> {
    if n_frames == 0 {
        return Vec::new();
    }
    let target_midi = (note.midi + transpose) as f64 + detune_cents / 100.0;
    let deadpan = note.mode == "deadpan" || !defaults.auto_pitch;
    if deadpan || !frame_sec.is_finite() || frame_sec <= 0.0 {
        return vec![midi_to_hz(target_midi); n_frames];
    }

    let dur_sec = (n_frames as f64) * frame_sec;
    let vib_amt = note.vibrato.unwrap_or(defaults.vibrato);
    let is_phrase_start = prev_note
        .map(|p| note.start_beat() - p.end_beat() > 0.25)
        .unwrap_or(true);
    let use_scoop = note.scoop.unwrap_or(
        (is_phrase_start && dur_sec >= 0.30)
            || prev_note.map(|p| note.midi > p.midi + 2).unwrap_or(false),
    );
    let is_phrase_end = next_note
        .map(|n| n.start_beat() - note.end_beat() > 0.30)
        .unwrap_or(true);

    let vib_start = (dur_sec * 0.38).min(0.22);
    let vib_rate_hz = 5.3 + if note.mode == "power" { 0.25 } else { 0.0 };
    let mode_scale = if note.mode == "power" {
        1.10
    } else if note.mode == "soft" {
        0.85
    } else {
        1.0
    };
    let vib_depth_cents = 22.0 * vib_amt * mode_scale;
    let scoop_dur = (dur_sec * 0.18).min(0.065);
    let scoop_depth = if is_phrase_start { -38.0 } else { -45.0 };
    let has_overshoot = prev_note
        .map(|p| note.midi >= p.midi + 4 && dur_sec >= 0.24)
        .unwrap_or(false);
    let over_start = 0.05;
    let over_len = (dur_sec * 0.22).min(0.08);
    let flip_len = (dur_sec * 0.28).min(0.11);
    let fall_len = (dur_sec * 0.25).min(0.12);

    let mut out = Vec::with_capacity(n_frames);
    for i in 0..n_frames {
        let t = (i as f64) * frame_sec;
        let mut cents = 0.0f64;

        // 1. Phrase-start or upward-leap scoop
        if use_scoop && dur_sec >= 0.20 && t < scoop_dur {
            let u = t / scoop_dur;
            cents += scoop_depth * (1.0 - u) * (1.0 - u);
        }
        // 2. Gentle upward-leap overshoot
        if has_overshoot && t >= over_start && t < over_start + over_len {
            let u = (t - over_start) / over_len;
            cents += 18.0 * (PI * u).sin();
        }
        // 3. Natural delayed vibrato on sustained notes
        if vib_amt > 0.0 && dur_sec >= 0.38 && t >= vib_start {
            let ramp = ((t - vib_start) / 0.18).clamp(0.0, 1.0);
            let tail_fade = ((dur_sec - t) / 0.12).clamp(0.0, 1.0);
            cents += vib_depth_cents * ramp * tail_fade * (2.0 * PI * vib_rate_hz * (t - vib_start)).sin();
        }
        // 4. Vocal flip (^) near note end
        if note.flip && dur_sec >= 0.20 && t >= dur_sec - flip_len {
            let u = (t - (dur_sec - flip_len)) / flip_len;
            cents += 190.0 * (0.5 * PI * u).sin();
        }
        // 5. Soft phrase-end release fall
        if is_phrase_end && !note.flip && dur_sec >= 0.32 && t >= dur_sec - fall_len {
            let u = (t - (dur_sec - fall_len)) / fall_len;
            cents -= 30.0 * u * u;
        }

        out.push(midi_to_hz(target_midi + cents / 100.0));
    }
    out
}

/// Deterministic seeded variation of `generate_note_f0_curve` using `SplitMix64`.
///
/// Identical `(note, ..., seed)` always produces bit-identical Hz curves; distinct
/// seeds introduce subtle vibrato phase/rate/drift humanization when not in `deadpan`
/// or `auto_pitch: false` mode.
#[allow(clippy::too_many_arguments)]
pub fn generate_note_f0_curve_seeded(
    note: &Note,
    prev_note: Option<&Note>,
    next_note: Option<&Note>,
    n_frames: usize,
    frame_sec: f64,
    defaults: &Defaults,
    detune_cents: f64,
    transpose: i32,
    rng: &mut SplitMix64,
    humanize_cents: f64,
) -> Vec<f64> {
    let mut curve = generate_note_f0_curve(
        note,
        prev_note,
        next_note,
        n_frames,
        frame_sec,
        defaults,
        detune_cents,
        transpose,
    );
    let deadpan = note.mode == "deadpan" || !defaults.auto_pitch;
    if deadpan || humanize_cents <= 0.0 || n_frames == 0 {
        return curve;
    }
    let drift_rate = 0.8 + 1.1 * rng.next_f64();
    let drift_phase = 2.0 * PI * rng.next_f64();
    let note_offset = rng.next_signed() * (humanize_cents * 0.35);
    for (i, hz) in curve.iter_mut().enumerate() {
        let t = (i as f64) * frame_sec;
        let drift = note_offset
            + humanize_cents * 0.65 * (2.0 * PI * drift_rate * t + drift_phase).sin()
            + rng.next_signed() * (humanize_cents * 0.15);
        *hz *= 2.0_f64.powf(drift / 1200.0);
    }
    curve
}

// ============================================================================
// 3. Score-Driven Overrides, Unvoiced Glide & `hold_tune`
// ============================================================================

/// Apply explicit score note requests (`vibrato`, `scoop`, `flip`, `deadpan` / `!auto_pitch`)
/// on top of a singer's predicted semitone contour in place.
pub fn apply_note_requests(
    pitch_semis: &mut [f64],
    base_semis: &[f64],
    notes: &[Note],
    spans: &[NoteSpan],
    frame_sec: f64,
    auto_pitch: bool,
) {
    let len_total = pitch_semis.len().min(base_semis.len());
    if len_total == 0 || !frame_sec.is_finite() || frame_sec <= 0.0 {
        return;
    }
    let mut smooth_buf: Vec<f64> = Vec::new();
    for sp in spans {
        let Some(note) = notes.get(sp.note_index) else {
            continue;
        };
        let a = sp.start.clamp(0, len_total as i32) as usize;
        let b = sp.end.clamp(a as i32, len_total as i32) as usize;
        let n = b - a;
        if n < 2 {
            continue;
        }
        if note.mode == "deadpan" || !auto_pitch {
            pitch_semis[a..b].copy_from_slice(&base_semis[a..b]);
            continue;
        }
        let length = (n as f64) * frame_sec;

        if let Some(vib) = note.vibrato {
            if length >= 0.20 {
                let cycle = ((0.18 / frame_sec).round() as usize).max(3) | 1;
                let half = cycle / 2;
                smooth_buf.clear();
                smooth_buf.reserve(n);
                for i in 0..n {
                    let mut sum = 0.0f64;
                    for k in 0..cycle {
                        let idx = (i as isize + k as isize - half as isize)
                            .clamp(0, (n - 1) as isize) as usize;
                        sum += pitch_semis[a + idx];
                    }
                    smooth_buf.push(sum / (cycle as f64));
                }
                let on = (length * 0.35).min(0.20);
                for i in 0..n {
                    let t = (i as f64) * frame_sec;
                    let edge = (t.min(length - t) / 0.08).clamp(0.0, 1.0);
                    pitch_semis[a + i] += (smooth_buf[i] - pitch_semis[a + i]) * edge;
                    if vib > 0.0 && length >= 0.30 {
                        let swell = ((t - on) / 0.18).clamp(0.0, 1.0)
                            * ((length - t) / 0.10).clamp(0.0, 1.0);
                        pitch_semis[a + i] +=
                            (0.05 + 0.48 * vib) * swell * (2.0 * PI * 5.4 * (t - on)).sin();
                    }
                }
            }
        }
        if note.scoop == Some(true) {
            let slide = (length * 0.30).min(0.12);
            for i in 0..n {
                let t = (i as f64) * frame_sec;
                let u = (1.0 - t / slide).clamp(0.0, 1.0);
                pitch_semis[a + i] -= 0.8 * u * u;
            }
        }
        if note.flip && length >= 0.20 {
            let flick = (length * 0.28).min(0.11);
            for i in 0..n {
                let t = (i as f64) * frame_sec;
                let u = ((t - length + flick) / flick).clamp(0.0, 1.0);
                pitch_semis[a + i] += 1.9 * (0.5 * PI * u).sin();
            }
        }
    }
}

/// Linearly interpolate a pitch contour (semitones) through unvoiced consonant frames,
/// clamping leading/trailing unvoiced runs to the nearest voiced frame.
pub fn glide_through_unvoiced(pitch_semis: &mut [f64], voiced: &[bool]) {
    let n = pitch_semis.len().min(voiced.len());
    if n == 0 {
        return;
    }
    let Some(first_v) = voiced[..n].iter().position(|&v| v) else {
        return;
    };
    let first_val = pitch_semis[first_v];
    for slot in &mut pitch_semis[..first_v] {
        *slot = first_val;
    }
    let mut last_v = first_v;
    for i in (first_v + 1)..n {
        if voiced[i] {
            if i > last_v + 1 {
                let a = pitch_semis[last_v];
                let b = pitch_semis[i];
                let span = (i - last_v) as f64;
                for k in 1..(i - last_v) {
                    pitch_semis[last_v + k] = a + (b - a) * ((k as f64) / span);
                }
            }
            last_v = i;
        }
    }
    let last_val = pitch_semis[last_v];
    for slot in &mut pitch_semis[(last_v + 1)..n] {
        *slot = last_val;
    }
}

/// Smooth a step pitch contour with OpenSing's 13-tap normalized Hanning glide kernel.
pub fn glide_curve_hanning(step_semis: &[f64]) -> Vec<f64> {
    let n = step_semis.len();
    if n == 0 {
        return Vec::new();
    }
    let kernel = hanning_glide_kernel();
    let pad = 6isize;
    let mut out = vec![0.0f64; n];
    for t in 0..n {
        let mut acc = 0.0f64;
        for (k_i, &w) in kernel.iter().enumerate() {
            let idx = (t as isize + k_i as isize - pad).clamp(0, (n - 1) as isize) as usize;
            acc += step_semis[idx] * w;
        }
        out[t] = acc;
    }
    out
}

/// Keep the middle of every voiced note within `±TUNE_SLACK_SEMITONES` (0.25 st)
/// of its written MIDI pitch while preserving slides and vibrato (OpenSing `hold_tune`).
pub fn hold_tune(pitch_semis: &mut [f64], pitches: &[PitchSpan], is_vowel_frame: &[bool]) {
    let len_total = pitch_semis.len().min(is_vowel_frame.len());
    if len_total == 0 {
        return;
    }
    let mut scratch = Vec::new();
    for p in pitches {
        let a = p.start.clamp(0, len_total as i32) as usize;
        let b = p.end.clamp(a as i32, len_total as i32) as usize;
        let mut first = None;
        let mut last = 0usize;
        let mut count = 0usize;
        for (idx, &is_v) in is_vowel_frame[a..b].iter().enumerate() {
            if is_v {
                if first.is_none() {
                    first = Some(a + idx);
                }
                last = a + idx;
                count += 1;
            }
        }
        if count < 6 {
            continue;
        }
        let s = first.unwrap_or(a);
        let n = last + 1 - s;
        let q = n / 4;
        let mid_end = n - q;
        if mid_end <= q {
            continue;
        }
        scratch.clear();
        scratch.extend_from_slice(&pitch_semis[s + q..s + mid_end]);
        scratch.sort_by(|x, y| x.total_cmp(y));
        let median = if scratch.len() % 2 == 1 {
            scratch[scratch.len() / 2]
        } else {
            let m = scratch.len() / 2;
            0.5 * (scratch[m - 1] + scratch[m])
        };
        let off = median - (p.midi as f64);
        if off.abs() > TUNE_SLACK_SEMITONES {
            let excess = off - TUNE_SLACK_SEMITONES.copysign(off);
            let ramp_den = (n as f64) / 4.0;
            for i in 0..n {
                let d = i.min(n - 1 - i) as f64;
                let ramp = (d / ramp_den).clamp(0.0, 1.0);
                pitch_semis[s + i] -= excess * (0.5 - 0.5 * (PI * ramp).cos());
            }
        }
    }
}

// ============================================================================
// 4. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oscore::{hz_to_midi, NoteOptions};

    fn make_note(bar: i32, beat: f64, dur: f64, midi: i32, mode: &str) -> Note {
        Note {
            bar,
            beat,
            duration: dur,
            pitch: "A4".to_string(),
            midi,
            lyric: "ah".to_string(),
            lang: "en".to_string(),
            mode: mode.to_string(),
            phonemes: Vec::new(),
            vibrato: None,
            breathiness: None,
            tension: None,
            gender: None,
            flip: false,
            scoop: None,
            gain_db: 0.0,
            beats_per_bar: 4.0,
            options: NoteOptions::default(),
        }
    }

    #[test]
    fn test_deadpan_and_auto_pitch_false_are_exact() {
        let mut n = make_note(1, 0.0, 1.0, 69, "deadpan");
        n.flip = true;
        n.vibrato = Some(1.0);
        let defs = Defaults::default();
        let curve = generate_note_f0_curve(&n, None, None, 200, 0.005, &defs, 0.0, 0);
        assert!(curve.iter().all(|&hz| (hz - 440.0).abs() < 1e-9));

        let n2 = make_note(1, 0.0, 1.0, 69, "bright");
        let defs_off = Defaults {
            auto_pitch: false,
            ..Defaults::default()
        };
        let curve2 = generate_note_f0_curve(&n2, None, None, 200, 0.005, &defs_off, 0.0, 0);
        assert!(curve2.iter().all(|&hz| (hz - 440.0).abs() < 1e-9));

        let mut pitch = vec![70.5; 100];
        let base = vec![69.0; 100];
        let spans = vec![NoteSpan {
            note_index: 0,
            start: 0,
            end: 100,
        }];
        apply_note_requests(&mut pitch, &base, &[n2], &spans, 0.005, false);
        assert!(pitch.iter().all(|&p| (p - 69.0).abs() < 1e-9));
    }

    #[test]
    fn test_vibrato_scoop_and_flip_curves() {
        let mut n = make_note(1, 0.0, 1.0, 69, "bright");
        n.scoop = Some(true);
        n.flip = true;
        n.vibrato = Some(0.8);
        let defs = Defaults::default();
        let curve = generate_note_f0_curve(&n, None, None, 200, 0.005, &defs, 0.0, 0);
        let start_cents = (hz_to_midi(curve[0]) - 69.0) * 100.0;
        let end_cents = (hz_to_midi(curve[199]) - 69.0) * 100.0;
        assert!(start_cents < -30.0, "expected scoop < -30c, got {start_cents}");
        assert!(end_cents > 150.0, "expected flip > +150c, got {end_cents}");

        // Check mid-note vibrato oscillation exists
        let mid_min = curve[90..150]
            .iter()
            .fold(f64::INFINITY, |a, &b| a.min(b));
        let mid_max = curve[90..150]
            .iter()
            .fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        assert!(mid_max - mid_min > 5.0, "expected audible vibrato swing");

        // `apply_note_requests` scoop + flip + vibrato
        let base = vec![69.0; 200];
        let mut pitch = base.clone();
        let spans = vec![NoteSpan {
            note_index: 0,
            start: 0,
            end: 200,
        }];
        apply_note_requests(&mut pitch, &base, &[n], &spans, 0.005, true);
        assert!(pitch[0] < 68.3, "expected scoop -0.8st, got {}", pitch[0]);
        assert!(pitch[199] > 70.5, "expected flip +1.9st, got {}", pitch[199]);
    }

    #[test]
    fn test_glide_through_unvoiced_and_hold_tune() {
        let mut semis = vec![0.0, 0.0, 60.0, 0.0, 0.0, 64.0, 0.0];
        let voiced = vec![false, false, true, false, false, true, false];
        glide_through_unvoiced(&mut semis, &voiced);
        assert_eq!(semis[0], 60.0);
        assert_eq!(semis[1], 60.0);
        assert!((semis[3] - (60.0 + 4.0 / 3.0)).abs() < 1e-9);
        assert!((semis[4] - (60.0 + 8.0 / 3.0)).abs() < 1e-9);
        assert_eq!(semis[6], 64.0);

        // `hold_tune` pulls a +1.0 st drifted note back to +0.25 st slack
        let mut drifted = vec![70.0; 24];
        let vowel_mask = vec![true; 24];
        let ps = vec![PitchSpan {
            start: 0,
            end: 24,
            midi: 69,
        }];
        hold_tune(&mut drifted, &ps, &vowel_mask);
        assert!((drifted[12] - 69.25).abs() < 1e-6);
    }

    #[test]
    fn test_splitmix64_seed_determinism() {
        let n = make_note(1, 0.0, 0.8, 69, "bright");
        let defs = Defaults::default();

        let mut r1 = SplitMix64::new(42);
        let mut r2 = SplitMix64::new(42);
        let mut r3 = SplitMix64::new(99);
        let c1 = generate_note_f0_curve_seeded(&n, None, None, 160, 0.005, &defs, 0.0, 0, &mut r1, 6.0);
        let c2 = generate_note_f0_curve_seeded(&n, None, None, 160, 0.005, &defs, 0.0, 0, &mut r2, 6.0);
        let c3 = generate_note_f0_curve_seeded(&n, None, None, 160, 0.005, &defs, 0.0, 0, &mut r3, 6.0);
        assert_eq!(c1, c2, "identical seeds must produce bit-identical F0 curves");
        assert_ne!(c1, c3, "distinct seeds must produce distinct F0 curves");

        assert_eq!(track_seed(42, 0), 42);
        assert_eq!(track_seed(42, 2), 244);
        assert_ne!(double_track_right_seed(42), 42);
    }
}
