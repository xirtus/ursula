//! Conversational speech prosody planner and procedural non-verbal vocalizer
//! for Ursula's `Mode::Speak`.
//!
//! Strictly separated from singing prosody so NPC dialogue sounds natural and
//! conversational (declination, lexical stress accents, micro-pauses, boundary
//! tones, Lombard shout, unvoiced whisper, fatigue droop, drunk slur) and never
//! drifts into sustained sung notes. Also synthesizes physical non-verbal vocal
//! cues (`[sigh]`, `[laugh]`, `[gasp]`, `[cough]`, `[pant]`, `[hum]`, `[breath]`)
//! directly into PCM using zero-dependency formant-filtered glottal + turbulent
//! noise DSP.

use std::collections::HashMap;
use std::f32::consts::PI;
use std::fs;
use std::path::Path;

use crate::f16::f16_to_f32;
use crate::osing::sha256 as osing_sha256;

// ---------------------------------------------------------------------------
// Public data structures
// ---------------------------------------------------------------------------

/// High-level sentence intonation class driving boundary tones and phrasing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SentenceKind {
    Declarative,
    YesNoQuestion,
    WhQuestion,
    Exclamation,
    TrailingEllipsis,
    Interruption,
}

impl SentenceKind {
    fn as_str(self) -> &'static str {
        match self {
            SentenceKind::Declarative => "declarative",
            SentenceKind::YesNoQuestion => "yes_no_question",
            SentenceKind::WhQuestion => "wh_question",
            SentenceKind::Exclamation => "exclamation",
            SentenceKind::TrailingEllipsis => "trailing_ellipsis",
            SentenceKind::Interruption => "interruption",
        }
    }
}

/// Physical and emotional telemetry controlling conversational speech prosody.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechProsodyConfig {
    /// Baseline conversational fundamental frequency in Hz (`65.0..=500.0`).
    pub base_f0_hz: f32,
    /// Natural speaking pitch excursion in semitones (`0.5..=16.0`).
    pub pitch_range_st: f32,
    /// Relative speaking tempo multiplier (`0.4..=2.2`).
    pub speaking_rate: f32,
    /// Aspiration/airiness (`0.0..=1.0`).
    pub breathiness: f32,
    /// Vocal cord tension/strain (`0.0..=1.0`).
    pub tension: f32,
    /// Whisper intensity (`0.0..=1.0`; `> 0.75` forces all events unvoiced).
    pub whisper: f32,
    /// Lombard shout intensity (`0.0..=1.0`).
    pub shout: f32,
    /// Fatigue/exhaustion droop (`0.0..=1.0`).
    pub fatigue: f32,
    /// Intoxication timing & pitch slur (`0.0..=1.0`).
    pub intoxication: f32,
    /// Sadness prosodic flattening & slowing (`0.0..=1.0`).
    pub sadness: f32,
    /// Anger accent sharpening & slight speedup (`0.0..=1.0`).
    pub anger: f32,
    /// Joy range widening (`0.0..=1.0`).
    pub joy: f32,
    /// Deterministic PRNG seed for intoxication/micro-variation.
    pub seed: u64,
}

impl Default for SpeechProsodyConfig {
    fn default() -> Self {
        Self {
            base_f0_hz: 150.0,
            pitch_range_st: 6.5,
            speaking_rate: 1.0,
            breathiness: 0.1,
            tension: 0.15,
            whisper: 0.0,
            shout: 0.0,
            fatigue: 0.0,
            intoxication: 0.0,
            sadness: 0.0,
            anger: 0.0,
            joy: 0.0,
            seed: 0x5EED_C0DE_1234_5678,
        }
    }
}

impl SpeechProsodyConfig {
    fn sanitized(&self) -> Self {
        Self {
            base_f0_hz: clamp_finite(self.base_f0_hz, 65.0, 500.0, 150.0),
            pitch_range_st: clamp_finite(self.pitch_range_st, 0.5, 16.0, 6.5),
            speaking_rate: clamp_finite(self.speaking_rate, 0.4, 2.2, 1.0),
            breathiness: clamp_unit(self.breathiness),
            tension: clamp_unit(self.tension),
            whisper: clamp_unit(self.whisper),
            shout: clamp_unit(self.shout),
            fatigue: clamp_unit(self.fatigue),
            intoxication: clamp_unit(self.intoxication),
            sadness: clamp_unit(self.sadness),
            anger: clamp_unit(self.anger),
            joy: clamp_unit(self.joy),
            seed: self.seed,
        }
    }
}

/// Planned acoustic target for a single conversational phoneme.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechPhonemeEvent {
    pub phoneme: String,
    pub word: String,
    pub duration_s: f32,
    pub f0_start_hz: f32,
    pub f0_end_hz: f32,
    pub energy: f32,
    pub voiced: bool,
    pub stressed: bool,
    pub pause_after_s: f32,
}

/// Complete planned conversational phrase ready for flow synthesis, F0 contour
/// rendering, viseme extraction, or JSON serialization.
#[derive(Clone, Debug, PartialEq)]
pub struct PlannedSpeechPhrase {
    pub sentence_kind: SentenceKind,
    pub events: Vec<SpeechPhonemeEvent>,
    pub total_duration_s: f32,
    pub f0_min_hz: f32,
    pub f0_max_hz: f32,
}

impl PlannedSpeechPhrase {
    /// Emit an Ursula `flow2.rs` `--phonemes-score` string using natural fast
    /// conversational durations and pitch targets (no singing holds/vibrato).
    ///
    /// Format matches `flow2::parse_phonemes_score`:
    /// `ph <midi> <dur_s>; sil 0.00 <pause_s>; ...`
    pub fn to_phonemes_score(&self) -> String {
        let mut parts = Vec::with_capacity(self.events.len() * 2);
        for ev in &self.events {
            let ph_clean = canonical_score_phoneme(&ev.phoneme);
            let dur = clamp_finite(ev.duration_s, 0.015, 0.50, 0.06);
            let is_pause = is_pause_phoneme(&ph_clean);
            let midi = if !ev.voiced || is_pause {
                0.0
            } else {
                let f0_mid = 0.5 * (ev.f0_start_hz + ev.f0_end_hz);
                hz_to_midi(f0_mid).clamp(30.0, 96.0)
            };
            parts.push(format!("{ph_clean} {midi:.2} {dur:.3}"));
            if ev.pause_after_s >= 0.02 && ev.pause_after_s.is_finite() {
                let p = ev.pause_after_s.clamp(0.02, 2.0);
                parts.push(format!("sil 0.00 {p:.3}"));
            }
        }
        parts.join("; ")
    }

    /// Generate a continuous frame-synced F0 contour in Hz at `frame_rate_hz`.
    /// Voiced segments interpolate smoothly from `f0_start_hz` to `f0_end_hz`;
    /// unvoiced segments and pauses emit `0.0`.
    pub fn to_f0_curve(&self, frame_rate_hz: f32) -> Vec<f32> {
        if !frame_rate_hz.is_finite() || frame_rate_hz <= 0.0 || self.total_duration_s <= 0.0 {
            return Vec::new();
        }
        let fps = frame_rate_hz.clamp(1.0, 2000.0);
        let n_frames = (self.total_duration_s * fps).ceil().max(1.0) as usize;
        let mut curve = vec![0.0f32; n_frames];

        let mut t_cursor = 0.0f32;
        for ev in &self.events {
            let dur = ev.duration_s.max(0.0);
            let t_end = t_cursor + dur;
            if ev.voiced && ev.f0_start_hz > 0.0 && ev.f0_end_hz > 0.0 && dur > 0.0 {
                let start_idx = ((t_cursor * fps).floor().max(0.0) as usize).min(n_frames);
                let end_idx = ((t_end * fps).ceil().max(0.0) as usize).min(n_frames);
                for (i, slot) in curve[start_idx..end_idx].iter_mut().enumerate() {
                    let frame_t = (start_idx + i) as f32 / fps;
                    if frame_t >= t_cursor && frame_t <= t_end {
                        let u = ((frame_t - t_cursor) / dur).clamp(0.0, 1.0);
                        // Smoothstep keeps syllable pitch transitions natural without clicks.
                        let s = u * u * (3.0 - 2.0 * u);
                        let log_f0 =
                            lerp(ev.f0_start_hz.ln(), ev.f0_end_hz.ln(), s).exp();
                        *slot = if log_f0.is_finite() { log_f0 } else { 0.0 };
                    }
                }
            }
            t_cursor = t_end + ev.pause_after_s.max(0.0);
        }
        curve
    }

    /// Return `(start_s, end_s, arpabet)` intervals suitable for Foreplay
    /// `0..=14` viseme generation.
    pub fn to_timed_phonemes(&self) -> Vec<(f32, f32, String)> {
        let mut out = Vec::with_capacity(self.events.len());
        let mut t = 0.0f32;
        for ev in &self.events {
            let dur = ev.duration_s.max(0.0);
            let end = t + dur;
            out.push((t, end, ev.phoneme.clone()));
            t = end + ev.pause_after_s.max(0.0);
        }
        out
    }

    /// Serialize this planned phrase to compact JSON without external crates.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256 + self.events.len() * 128);
        out.push_str("{\"sentence_kind\":\"");
        out.push_str(self.sentence_kind.as_str());
        out.push_str("\",\"total_duration_s\":");
        out.push_str(&format!("{:.4}", finite_or(self.total_duration_s, 0.0)));
        out.push_str(",\"f0_min_hz\":");
        out.push_str(&format!("{:.2}", finite_or(self.f0_min_hz, 0.0)));
        out.push_str(",\"f0_max_hz\":");
        out.push_str(&format!("{:.2}", finite_or(self.f0_max_hz, 0.0)));
        out.push_str(",\"events\":[");
        for (i, ev) in self.events.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"phoneme\":\"");
            push_json_escaped(&mut out, &ev.phoneme);
            out.push_str("\",\"word\":\"");
            push_json_escaped(&mut out, &ev.word);
            out.push_str("\",\"duration_s\":");
            out.push_str(&format!("{:.4}", finite_or(ev.duration_s, 0.0)));
            out.push_str(",\"f0_start_hz\":");
            out.push_str(&format!("{:.2}", finite_or(ev.f0_start_hz, 0.0)));
            out.push_str(",\"f0_end_hz\":");
            out.push_str(&format!("{:.2}", finite_or(ev.f0_end_hz, 0.0)));
            out.push_str(",\"energy\":");
            out.push_str(&format!("{:.3}", finite_or(ev.energy, 0.0)));
            out.push_str(",\"voiced\":");
            out.push_str(if ev.voiced { "true" } else { "false" });
            out.push_str(",\"stressed\":");
            out.push_str(if ev.stressed { "true" } else { "false" });
            out.push_str(",\"pause_after_s\":");
            out.push_str(&format!("{:.4}", finite_or(ev.pause_after_s, 0.0)));
            out.push('}');
        }
        out.push_str("]}");
        out
    }
}

/// Supported physical non-verbal vocal cues.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NonVerbalType {
    Sigh,
    Laugh,
    Gasp,
    Cough,
    Pant,
    Hum,
    Breath,
}

// ---------------------------------------------------------------------------
// Sentence classification
// ---------------------------------------------------------------------------

/// Classify raw dialogue text into its dominant conversational intonation type.
pub fn classify_sentence(text: &str) -> SentenceKind {
    let trimmed = text
        .trim()
        .trim_end_matches(|c: char| matches!(c, '"' | '\'' | ')' | ']' | '}' | '\u{201D}' | '\u{2019}'));
    if trimmed.is_empty() {
        return SentenceKind::Declarative;
    }

    if trimmed.ends_with("...") || trimmed.ends_with('\u{2026}') {
        return SentenceKind::TrailingEllipsis;
    }
    if trimmed.ends_with('\u{2014}') || trimmed.ends_with('\u{2013}') || trimmed.ends_with("--") {
        return SentenceKind::Interruption;
    }
    if trimmed.ends_with('!') {
        return SentenceKind::Exclamation;
    }
    if trimmed.ends_with('?') {
        if starts_with_wh_word(trimmed) {
            return SentenceKind::WhQuestion;
        }
        return SentenceKind::YesNoQuestion;
    }

    SentenceKind::Declarative
}

fn starts_with_wh_word(text: &str) -> bool {
    let first = text
        .trim_start_matches(|c: char| !c.is_alphabetic())
        .split(|c: char| c.is_whitespace() || c == ',' || c == ';' || c == ':' || c == '-')
        .next()
        .unwrap_or("");
    let lower = first.to_ascii_lowercase();
    let stem = lower.split('\'').next().unwrap_or("");
    matches!(
        stem,
        "who" | "whom" | "whose" | "what" | "which" | "when" | "where" | "why" | "how"
    )
}

// ---------------------------------------------------------------------------
// Conversational prosody planner
// ---------------------------------------------------------------------------

/// Plan a conversational prosody curve and phoneme timing schedule.
///
/// Enforces strict anti-singing guardrails (clamped vowel durations, declination,
/// lexical stress accents, reduced function words, boundary tones, micro-pauses,
/// and emotion/telemetry scaling).
pub fn plan_speech_phrase(
    text: &str,
    words_with_phonemes: &[(String, Vec<String>)],
    cfg: &SpeechProsodyConfig,
) -> PlannedSpeechPhrase {
    let c = cfg.sanitized();
    let sentence_kind = classify_sentence(text);

    if words_with_phonemes.is_empty() {
        return PlannedSpeechPhrase {
            sentence_kind,
            events: Vec::new(),
            total_duration_s: 0.0,
            f0_min_hz: 0.0,
            f0_max_hz: 0.0,
        };
    }

    let mut rng = SplitMix64::new(c.seed ^ 0x9E37_79B9_7F4A_7C15);

    // Build punctuation pause map per word aligned sequentially against `text`.
    let word_pauses = extract_word_pauses(text, words_with_phonemes);
    let n_words = words_with_phonemes.len();

    // Determine content vs function words; ensure at least one stressed word if any exist.
    let mut is_content: Vec<bool> = words_with_phonemes
        .iter()
        .map(|(w, _)| !is_function_word(w))
        .collect();
    if !is_content.iter().any(|&b| b) {
        if let Some(last) = is_content.last_mut() {
            *last = true;
        }
    }

    // Locate phrase-level focus word: wh-word for WhQuestion, else last content word.
    let focus_word_idx = if sentence_kind == SentenceKind::WhQuestion {
        words_with_phonemes
            .iter()
            .position(|(w, _)| starts_with_wh_word(w))
            .or_else(|| is_content.iter().rposition(|&b| b))
            .unwrap_or(n_words - 1)
    } else {
        is_content.iter().rposition(|&b| b).unwrap_or(n_words - 1)
    };

    // Global speech-mode scalers.
    let effective_rate = (c.speaking_rate
        * (1.0 - 0.20 * c.sadness)
        * (1.0 + 0.12 * c.anger)
        * (1.0 - 0.18 * c.fatigue)
        * (1.0 + 0.06 * c.shout)
        * (1.0 + 0.05 * c.joy)
        * (1.0 - 0.10 * c.intoxication))
        .clamp(0.35, 2.50);

    let effective_range_st = (c.pitch_range_st
        * (1.0 - 0.45 * c.sadness)
        * (1.0 + 0.35 * c.joy)
        * (1.0 + 0.20 * c.anger)
        * (1.0 + 0.15 * c.shout)
        * (1.0 - 0.25 * c.fatigue)
        * (1.0 - 0.20 * c.whisper))
        .clamp(0.5, 18.0);

    let range_scale = (effective_range_st / 6.5).clamp(0.2, 2.6);

    let base_lift_st = 4.5 * c.shout
        + 1.2 * c.anger
        + 1.0 * c.joy
        - 1.5 * c.sadness
        - 1.2 * c.fatigue
        + 0.6 * c.tension
        + match sentence_kind {
            SentenceKind::Exclamation => 3.0,
            SentenceKind::YesNoQuestion => 0.4,
            SentenceKind::WhQuestion => 0.5,
            _ => 0.0,
        };

    // Natural declination across the phrase (-2.5 to -4.0 st baseline, adjusted by mood).
    let declination_st = match sentence_kind {
        SentenceKind::YesNoQuestion => -2.2 - 0.8 * c.fatigue - 0.5 * c.sadness,
        SentenceKind::Exclamation => -2.5 - 0.7 * c.fatigue,
        SentenceKind::TrailingEllipsis => -3.8 - 1.2 * c.fatigue - 0.8 * c.sadness,
        SentenceKind::Interruption => -2.5,
        _ => -3.1 - 0.9 * c.fatigue - 0.6 * c.sadness,
    };

    // Anti-singing vowel duration cap.
    let max_vowel_dur_s = match sentence_kind {
        SentenceKind::Exclamation | SentenceKind::TrailingEllipsis => 0.30f32,
        _ => 0.24f32,
    };

    let force_unvoiced = c.whisper > 0.75;

    // Breath insertion index on long phrases (> 11 words).
    let long_phrase_breath_idx = if n_words > 11 {
        let mid = n_words / 2;
        let mut chosen = None;
        for offset in 0..=3 {
            let candidates = [mid + offset, mid.saturating_sub(offset)];
            for &idx in &candidates {
                if idx + 1 < n_words && word_pauses[idx] >= 0.14 {
                    chosen = Some(idx);
                    break;
                }
            }
            if chosen.is_some() {
                break;
            }
        }
        Some(chosen.unwrap_or(mid.saturating_sub(1)))
    } else {
        None
    };

    // First pass: generate raw phoneme specs with timing & stress flags.
    struct RawPh {
        word_idx: usize,
        word: String,
        phoneme: String,
        duration_s: f32,
        voiced: bool,
        stressed: bool,
        is_vowel: bool,
        is_content_word: bool,
        pause_after_s: f32,
    }

    let mut raw: Vec<RawPh> = Vec::new();

    for (w_idx, (word, phs)) in words_with_phonemes.iter().enumerate() {
        if phs.is_empty() {
            continue;
        }
        let content = is_content[w_idx];
        let stressed_ph_idx = find_primary_stress_phoneme(phs, content);

        // Phrase-final slight lengthening (conversational, still capped by anti-singing guard).
        let final_word_factor = if w_idx + 1 == n_words {
            match sentence_kind {
                SentenceKind::Interruption => 0.80,
                SentenceKind::TrailingEllipsis => 1.24,
                SentenceKind::Exclamation => 1.10,
                _ => 1.12,
            }
        } else {
            1.0
        };

        let word_rate_comp = if content { 1.0 } else { 0.72 };
        let last_ph_idx = phs.len() - 1;

        for (p_idx, ph_raw) in phs.iter().enumerate() {
            let ph_clean = strip_stress_digit(ph_raw).to_ascii_lowercase();
            let vowel = is_vowel_phoneme(&ph_clean);
            let pause_tok = is_pause_phoneme(&ph_clean);
            let stressed = stressed_ph_idx == Some(p_idx);

            let base_dur = intrinsic_phoneme_duration_s(&ph_clean);
            let stress_factor = if stressed {
                1.26 + 0.08 * c.anger + 0.06 * c.shout
            } else if vowel && !content {
                0.86
            } else {
                1.0
            };

            let jitter = if c.intoxication > 0.0 {
                1.0 + rng.next_signed() * 0.16 * c.intoxication
            } else {
                1.0
            };

            let mut dur = (base_dur * stress_factor * word_rate_comp * final_word_factor * jitter)
                / effective_rate;

            if vowel {
                dur = dur.clamp(0.030, max_vowel_dur_s);
            } else if pause_tok {
                dur = dur.clamp(0.025, 0.25);
            } else {
                dur = dur.clamp(0.020, 0.18);
            }

            let voiced = !force_unvoiced && !pause_tok && is_voiced_phoneme(&ph_clean);

            let mut pause_after_s = 0.0f32;
            if p_idx == last_ph_idx {
                pause_after_s = word_pauses[w_idx];
                if long_phrase_breath_idx == Some(w_idx) && pause_after_s < 0.18 {
                    pause_after_s = 0.18;
                }
                if sentence_kind == SentenceKind::Interruption && w_idx + 1 == n_words {
                    pause_after_s = pause_after_s.max(0.10);
                }
            }

            raw.push(RawPh {
                word_idx: w_idx,
                word: word.clone(),
                phoneme: ph_raw.clone(),
                duration_s: dur,
                voiced,
                stressed,
                is_vowel: vowel,
                is_content_word: content,
                pause_after_s,
            });
        }
    }

    if raw.is_empty() {
        return PlannedSpeechPhrase {
            sentence_kind,
            events: Vec::new(),
            total_duration_s: 0.0,
            f0_min_hz: 0.0,
            f0_max_hz: 0.0,
        };
    }

    // Total timeline span includes trailing pause; intonation normalization excludes
    // the trailing silence after the last phoneme so boundary tones reach full target.
    let total_duration_s: f32 = raw.iter().map(|r| r.duration_s + r.pause_after_s).sum();
    let trailing_pause_s = raw.last().map(|r| r.pause_after_s).unwrap_or(0.0);
    let safe_intonation_span = (total_duration_s - trailing_pause_s).max(1e-4);

    // Deterministic per-word intoxication slur offsets.
    let mut intox_word_st = vec![0.0f32; n_words];
    if c.intoxication > 0.0 {
        let mut s = 0.0f32;
        for slot in &mut intox_word_st {
            s = s * 0.55 + rng.next_signed() * 1.1 * c.intoxication;
            *slot = s;
        }
    }

    // Second pass: assign start/end F0 (Hz) and energy per phoneme.
    let mut events = Vec::with_capacity(raw.len());
    let mut t_cursor = 0.0f32;
    let mut f0_min = f32::INFINITY;
    let mut f0_max = 0.0f32;

    for r in raw {
        let u_start = (t_cursor / safe_intonation_span).clamp(0.0, 1.0);
        let u_end = ((t_cursor + r.duration_s) / safe_intonation_span).clamp(0.0, 1.0);

        let accent_peak_st = if r.is_content_word && r.stressed {
            let base_acc = if r.word_idx == focus_word_idx {
                3.6 + 0.9 * c.anger + 0.6 * c.joy
            } else {
                2.3 + 0.5 * c.anger + 0.3 * c.joy
            };
            base_acc * range_scale
        } else if r.is_content_word && r.is_vowel {
            0.7 * range_scale
        } else {
            -0.3 * range_scale
        };

        let word_slur_st = intox_word_st.get(r.word_idx).copied().unwrap_or(0.0);
        let micro_jit_start = if c.intoxication > 0.0 {
            rng.next_signed() * 0.45 * c.intoxication
        } else {
            0.0
        };
        let micro_jit_end = if c.intoxication > 0.0 {
            rng.next_signed() * 0.55 * c.intoxication
        } else {
            0.0
        };

        // Within stressed vowels, pitch rises gently to peak then falls (sharper with anger).
        let (acc_s, acc_e) = if r.stressed {
            if sentence_kind == SentenceKind::YesNoQuestion && u_end > 0.72 {
                (accent_peak_st * 0.65, accent_peak_st * 1.05)
            } else if c.anger > 0.45 {
                (accent_peak_st * 1.05, accent_peak_st * 0.55)
            } else {
                (accent_peak_st * 0.85, accent_peak_st * 0.70)
            }
        } else {
            (accent_peak_st * 0.55, accent_peak_st * 0.45)
        };

        let bt_s = boundary_tone_st(sentence_kind, u_start, range_scale);
        let bt_e = boundary_tone_st(sentence_kind, u_end, range_scale);

        let st_start = base_lift_st + declination_st * u_start + acc_s + bt_s + word_slur_st + micro_jit_start;
        let st_end = base_lift_st + declination_st * u_end + acc_e + bt_e + word_slur_st + micro_jit_end;

        let f0_start_hz = if r.voiced {
            (c.base_f0_hz * semitones_to_ratio(st_start)).clamp(55.0, 620.0)
        } else {
            0.0
        };
        let f0_end_hz = if r.voiced {
            (c.base_f0_hz * semitones_to_ratio(st_end)).clamp(55.0, 620.0)
        } else {
            0.0
        };

        if r.voiced {
            f0_min = f0_min.min(f0_start_hz.min(f0_end_hz));
            f0_max = f0_max.max(f0_start_hz.max(f0_end_hz));
        }

        // Conversational energy envelope.
        let mut energy = if is_pause_phoneme(&strip_stress_digit(&r.phoneme).to_ascii_lowercase()) {
            0.0
        } else if r.is_content_word && r.stressed {
            1.02
        } else if r.is_content_word {
            0.88
        } else {
            0.70
        };

        if sentence_kind == SentenceKind::Exclamation {
            energy *= 1.18;
        } else if sentence_kind == SentenceKind::TrailingEllipsis && u_start > 0.65 {
            let fade = 1.0 - ((u_start - 0.65) / 0.35).clamp(0.0, 1.0) * 0.50;
            energy *= fade;
        }

        // Emotion & vocal effort scaling.
        let shout_gain = 1.0 + 0.35 * c.shout;
        let whisper_atten = 1.0 - 0.42 * c.whisper;
        let fatigue_atten = 1.0 - 0.16 * c.fatigue;
        let sadness_atten = 1.0 - 0.12 * c.sadness;
        let anger_boost = 1.0 + 0.14 * c.anger;
        let joy_boost = 1.0 + 0.08 * c.joy;

        energy = (energy
            * shout_gain
            * whisper_atten
            * fatigue_atten
            * sadness_atten
            * anger_boost
            * joy_boost)
            .clamp(0.0, 1.5);

        t_cursor += r.duration_s + r.pause_after_s;

        events.push(SpeechPhonemeEvent {
            phoneme: r.phoneme,
            word: r.word,
            duration_s: r.duration_s,
            f0_start_hz,
            f0_end_hz,
            energy,
            voiced: r.voiced,
            stressed: r.stressed,
            pause_after_s: r.pause_after_s,
        });
    }

    if !f0_min.is_finite() {
        f0_min = 0.0;
        f0_max = 0.0;
    }

    PlannedSpeechPhrase {
        sentence_kind,
        events,
        total_duration_s,
        f0_min_hz: f0_min,
        f0_max_hz: f0_max,
    }
}

fn boundary_tone_st(kind: SentenceKind, u: f32, range_scale: f32) -> f32 {
    match kind {
        SentenceKind::Declarative => {
            if u > 0.72 {
                let x = ((u - 0.72) / 0.28).clamp(0.0, 1.0);
                -3.2 * smoothstep(x) * range_scale.clamp(0.5, 1.6)
            } else {
                0.0
            }
        }
        SentenceKind::YesNoQuestion => {
            if u > 0.62 {
                let x = ((u - 0.62) / 0.38).clamp(0.0, 1.0);
                4.2 * smoothstep(x) * range_scale.clamp(0.6, 1.7)
            } else {
                0.0
            }
        }
        SentenceKind::WhQuestion => {
            // Early wh-peak followed by natural conversational fall.
            let early = if u < 0.35 {
                2.4 * (1.0 - ((u - 0.14).abs() / 0.21).clamp(0.0, 1.0))
            } else {
                0.0
            };
            let late = if u > 0.68 {
                let x = ((u - 0.68) / 0.32).clamp(0.0, 1.0);
                -2.8 * smoothstep(x)
            } else {
                0.0
            };
            (early + late) * range_scale.clamp(0.5, 1.6)
        }
        SentenceKind::Exclamation => {
            // High punch early-to-mid with crisp emphatic drop at very end.
            let arch = (u * PI).sin() * 1.4;
            let end_punch = if u > 0.85 {
                -1.6 * ((u - 0.85) / 0.15).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (arch + end_punch) * range_scale.clamp(0.6, 1.6)
        }
        SentenceKind::TrailingEllipsis => {
            if u > 0.60 {
                let x = ((u - 0.60) / 0.40).clamp(0.0, 1.0);
                -1.8 * smoothstep(x)
            } else {
                0.0
            }
        }
        SentenceKind::Interruption => {
            if u > 0.82 {
                0.9 * ((u - 0.82) / 0.18).clamp(0.0, 1.0)
            } else {
                0.0
            }
        }
    }
}

fn extract_word_pauses(text: &str, words: &[(String, Vec<String>)]) -> Vec<f32> {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let mut pauses = vec![0.0f32; words.len()];
    let mut tok_idx = 0usize;

    for (w_idx, (word, _)) in words.iter().enumerate() {
        let target = normalize_alpha(word);
        let mut matched_tok: Option<&str> = None;

        if !target.is_empty() {
            let search_end = (tok_idx + 4).min(tokens.len());
            for (offset, &tok) in tokens[tok_idx..search_end].iter().enumerate() {
                if normalize_alpha(tok) == target {
                    matched_tok = Some(tok);
                    tok_idx = tok_idx + offset + 1;
                    break;
                }
            }
        }
        if matched_tok.is_none() && tok_idx < tokens.len() {
            matched_tok = Some(tokens[tok_idx]);
            tok_idx += 1;
        }

        if let Some(tok) = matched_tok {
            let is_last = w_idx + 1 == words.len();
            pauses[w_idx] = punctuation_pause_s(tok, is_last);
        }
    }
    pauses
}

fn punctuation_pause_s(tok: &str, is_last_word: bool) -> f32 {
    let t = tok
        .trim_end_matches(|c: char| matches!(c, '"' | '\'' | ')' | ']' | '}' | '\u{201D}' | '\u{2019}'));
    if t.ends_with("...") || t.ends_with('\u{2026}') {
        0.42
    } else if t.ends_with('\u{2014}') || t.ends_with('\u{2013}') || t.ends_with("--") {
        0.10
    } else if t.ends_with(';') || t.ends_with(':') {
        0.22
    } else if t.ends_with(',') {
        0.16
    } else if t.ends_with('.') || t.ends_with('?') || t.ends_with('!') {
        if is_last_word && (t.ends_with('?') || t.ends_with('!')) {
            0.24
        } else {
            0.32
        }
    } else {
        0.0
    }
}

fn normalize_alpha(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric() || *c == '\'')
        .flat_map(|c| c.to_lowercase())
        .collect()
}

fn find_primary_stress_phoneme(phs: &[String], is_content: bool) -> Option<usize> {
    if !is_content {
        return None;
    }
    // Prefer explicit primary stress marker '1'.
    if let Some(idx) = phs.iter().position(|p| p.ends_with('1')) {
        return Some(idx);
    }
    // Next accept secondary stress marker '2'.
    if let Some(idx) = phs.iter().position(|p| p.ends_with('2')) {
        return Some(idx);
    }
    // Otherwise stress the first vowel in the content word.
    phs.iter()
        .position(|p| is_vowel_phoneme(&strip_stress_digit(p).to_ascii_lowercase()))
}

fn is_function_word(word: &str) -> bool {
    let w = normalize_alpha(word);
    matches!(
        w.as_str(),
        "a" | "an"
            | "the"
            | "to"
            | "of"
            | "in"
            | "on"
            | "at"
            | "for"
            | "by"
            | "with"
            | "from"
            | "as"
            | "is"
            | "am"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "do"
            | "does"
            | "did"
            | "have"
            | "has"
            | "had"
            | "can"
            | "could"
            | "will"
            | "would"
            | "shall"
            | "should"
            | "may"
            | "might"
            | "must"
            | "and"
            | "or"
            | "but"
            | "nor"
            | "so"
            | "yet"
            | "if"
            | "that"
            | "this"
            | "these"
            | "those"
            | "it"
            | "its"
            | "he"
            | "him"
            | "his"
            | "she"
            | "her"
            | "they"
            | "them"
            | "their"
            | "we"
            | "us"
            | "our"
            | "you"
            | "your"
            | "my"
            | "me"
            | "i"
            | "not"
            | "no"
            | "than"
            | "then"
            | "into"
            | "onto"
            | "up"
            | "out"
            | "off"
    )
}

fn strip_stress_digit(ph: &str) -> &str {
    ph.trim().trim_end_matches(|c: char| c.is_ascii_digit())
}

fn canonical_score_phoneme(ph: &str) -> String {
    let lower = strip_stress_digit(ph).to_ascii_lowercase();
    match lower.as_str() {
        "" | "sp" | "pau" | "sil" => "sil".to_string(),
        "br" | "breath" => "br".to_string(),
        "h" => "hh".to_string(),
        other => other.to_string(),
    }
}

fn is_pause_phoneme(ph: &str) -> bool {
    matches!(ph, "" | "sil" | "sp" | "pau" | "br" | "breath")
}

fn is_vowel_phoneme(ph: &str) -> bool {
    matches!(
        ph,
        "aa" | "ae"
            | "ah"
            | "ao"
            | "aw"
            | "ax"
            | "ay"
            | "eh"
            | "er"
            | "ey"
            | "ih"
            | "iy"
            | "ow"
            | "oy"
            | "uh"
            | "uw"
    )
}

fn is_voiced_phoneme(ph: &str) -> bool {
    is_vowel_phoneme(ph)
        || matches!(
            ph,
            "b" | "d" | "dh" | "g" | "jh" | "l" | "m" | "n" | "ng" | "r" | "v" | "w" | "y" | "z" | "zh"
        )
}

fn intrinsic_phoneme_duration_s(ph: &str) -> f32 {
    match ph {
        // Diphthongs & tense vowels
        "ay" | "aw" | "oy" | "ey" | "ow" => 0.105,
        "aa" | "ae" | "ao" | "iy" | "uw" | "er" => 0.088,
        // Lax vowels
        "eh" | "ih" | "uh" | "ah" | "ax" => 0.068,
        // Affricates & voiceless fricatives
        "ch" | "jh" => 0.078,
        "s" | "sh" | "f" | "th" | "hh" => 0.072,
        // Voiced fricatives & nasals
        "z" | "zh" | "v" | "dh" | "m" | "n" | "ng" => 0.058,
        // Stops
        "p" | "t" | "k" => 0.062,
        "b" | "d" | "g" => 0.048,
        // Liquids & glides
        "l" | "r" | "w" | "y" => 0.050,
        // Silence / breath
        "sil" | "sp" | "pau" | "br" | "breath" => 0.045,
        _ => 0.062,
    }
}

// ---------------------------------------------------------------------------
// Procedural physical non-verbal vocalizer (pure-Rust formant + LF glottal DSP)
// ---------------------------------------------------------------------------

/// Synthesize a physical non-verbal vocal gesture directly into mono PCM (`[-1.0, 1.0]`).
///
/// Uses deterministic `SplitMix64` noise, a Liljencrants-Fant-inspired soft
/// glottal pulse, and 2-pole resonant biquad vocal-tract formant filters.
pub fn synthesize_nonverbal_pcm(
    kind: NonVerbalType,
    base_f0_hz: f32,
    intensity: f32,
    sample_rate: u32,
    seed: u64,
) -> Vec<f32> {
    let sr = if sample_rate == 0 {
        48_000.0f32
    } else {
        (sample_rate.clamp(8_000, 192_000)) as f32
    };
    let f0_base = clamp_finite(base_f0_hz, 65.0, 480.0, 150.0);
    let amp = clamp_finite(intensity, 0.0, 1.5, 0.8);

    let dur_s = match kind {
        NonVerbalType::Sigh => 0.72,
        NonVerbalType::Laugh => 0.85,
        NonVerbalType::Gasp => 0.30,
        NonVerbalType::Cough => 0.34,
        NonVerbalType::Pant => 0.95,
        NonVerbalType::Hum => 0.65,
        NonVerbalType::Breath => 0.26,
    };

    let n_samples = ((dur_s * sr).round() as usize).max(64);
    let mut out = vec![0.0f32; n_samples];
    let mut rng = SplitMix64::new(seed ^ (kind as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));

    if amp <= 1e-6 {
        return out;
    }

    match kind {
        NonVerbalType::Sigh => render_sigh(&mut out, sr, f0_base, amp, &mut rng),
        NonVerbalType::Laugh => render_laugh(&mut out, sr, f0_base, amp, &mut rng),
        NonVerbalType::Gasp => render_gasp(&mut out, sr, amp, &mut rng),
        NonVerbalType::Cough => render_cough(&mut out, sr, f0_base, amp, &mut rng),
        NonVerbalType::Pant => render_pant(&mut out, sr, f0_base, amp, &mut rng),
        NonVerbalType::Hum => render_hum(&mut out, sr, f0_base, amp, &mut rng),
        NonVerbalType::Breath => render_breath(&mut out, sr, amp, &mut rng),
    }

    // Soft-limit, guard non-finite values, and apply click-free cosine fades.
    let fade_len = ((0.012 * sr).round() as usize)
        .max(4)
        .min(n_samples / 4);
    for (i, s) in out.iter_mut().enumerate() {
        let mut x = if s.is_finite() { *s } else { 0.0 };
        x = (x * 1.15).tanh().clamp(-1.0, 1.0);
        let env = if i < fade_len {
            let u = i as f32 / fade_len.max(1) as f32;
            0.5 - 0.5 * (u * PI).cos()
        } else if i + fade_len >= n_samples {
            let rem = (n_samples - 1).saturating_sub(i) as f32;
            let u = (rem / fade_len.max(1) as f32).clamp(0.0, 1.0);
            0.5 - 0.5 * (u * PI).cos()
        } else {
            1.0
        };
        *s = x * env;
    }
    out
}

/// Smooth pinking filter (Paul Kellet's 3-state approximation) turns harsh white noise
/// into warm -3 dB/oct vocal-tract air turbulence with zero static hiss.
#[inline]
fn pink_noise(rng: &mut SplitMix64, state: &mut [f32; 3]) -> f32 {
    let w = rng.next_signed();
    state[0] = 0.997_65 * state[0] + w * 0.099_046;
    state[1] = 0.963_00 * state[1] + w * 0.296_516_4;
    state[2] = 0.570_00 * state[2] + w * 1.052_691_3;
    (state[0] + state[1] + state[2] + w * 0.184_8) * 0.22
}

fn render_sigh(out: &mut [f32], sr: f32, f0_base: f32, amp: f32, rng: &mut SplitMix64) {
    let n = out.len();
    let mut f1 = Biquad::bandpass(sr, 490.0, 3.8);
    let mut f2 = Biquad::bandpass(sr, 1120.0, 4.4);
    let mut breath_lp = Biquad::lowpass(sr, 1650.0, 0.707);
    let mut pink_st = [0.0f32; 3];
    let mut phase = 0.0f32;

    for (i, sample) in out.iter_mut().enumerate() {
        let u = i as f32 / n as f32;
        let env = (u / 0.18).clamp(0.0, 1.0).powf(0.85) * (1.0 - u).powf(1.55);
        let f0 = (f0_base * (1.06 - 0.36 * u)).clamp(55.0, 520.0);
        phase = (phase + f0 / sr).fract();

        let voice_env = (1.0 - u * 1.25).clamp(0.0, 1.0);
        let noise = pink_noise(rng, &mut pink_st);
        let glot = lf_glottal_pulse(phase, 0.72, 0.20) * voice_env * 0.52;
        let aspiration = breath_lp.process(noise) * (0.45 + 0.35 * u);

        if i % 64 == 0 {
            f1.set_bandpass(sr, lerp(560.0, 410.0, u), 3.6);
            f2.set_bandpass(sr, lerp(1200.0, 960.0, u), 4.2);
            breath_lp.set_lowpass(sr, lerp(1950.0, 1050.0, u), 0.707);
        }

        let excite = glot + aspiration * 0.35;
        let tract = f1.process(excite) * 0.65 + f2.process(excite) * 0.30;
        *sample = (tract * 0.68 + aspiration * 0.30) * env * amp * 0.52;
    }
}

fn render_laugh(out: &mut [f32], sr: f32, f0_base: f32, amp: f32, rng: &mut SplitMix64) {
    let n = out.len();
    let bursts: usize = if (rng.next_u64() & 1) == 0 { 3 } else { 4 };
    let mut f1 = Biquad::bandpass(sr, 680.0, 4.0);
    let mut f2 = Biquad::bandpass(sr, 1180.0, 4.5);
    let mut warm_lp = Biquad::lowpass(sr, 1900.0, 0.707);
    let mut pink_st = [0.0f32; 3];
    let mut phase = 0.0f32;
    let burst_pitch_jitter: f32 = rng.next_signed() * 0.03;

    for (i, sample) in out.iter_mut().enumerate() {
        let u = i as f32 / n as f32;
        let pos = u * bursts as f32;
        let b_idx = pos.floor() as usize;
        let local = pos.fract();

        // Continuous smooth chuckle envelope (0.12 floor avoids clicky hard-zero gaps!).
        let global_env = (u / 0.10).clamp(0.0, 1.0) * (1.0 - 0.50 * u);
        let pulse = (0.5 - 0.5 * (local * 2.0 * PI).cos()).powf(1.35);
        let active = 0.10 + 0.90 * pulse;

        let bounce_st = 2.6 - (b_idx as f32) * 0.55 + (local * PI).sin() * 1.1;
        let f0 = (f0_base * (1.0 + burst_pitch_jitter) * semitones_to_ratio(bounce_st))
            .clamp(70.0, 600.0);
        phase = (phase + f0 / sr).fract();

        let noise = pink_noise(rng, &mut pink_st);
        let glot = lf_glottal_pulse(phase, 0.62, 0.14) * (0.25 + 0.75 * pulse);
        let h_puff = noise * (0.22 + 0.35 * (1.0 - pulse));
        let excite = glot + h_puff;
        let tract = f1.process(excite) * 0.72 + f2.process(excite) * 0.34;

        *sample = warm_lp.process(tract + noise * 0.16) * active * global_env * amp * 0.45;
    }
}

fn render_gasp(out: &mut [f32], sr: f32, amp: f32, rng: &mut SplitMix64) {
    let n = out.len();
    let mut bp_lo = Biquad::bandpass(sr, 780.0, 1.8);
    let mut lp = Biquad::lowpass(sr, 2100.0, 0.707);
    let mut pink_st = [0.0f32; 3];

    for (i, sample) in out.iter_mut().enumerate() {
        let u = i as f32 / n as f32;
        let env = (u / 0.16).clamp(0.0, 1.0).powf(0.8) * (1.0 - u).powf(1.9);
        if i % 48 == 0 {
            bp_lo.set_bandpass(sr, lerp(680.0, 1180.0, u), 1.9);
        }
        let noise = pink_noise(rng, &mut pink_st);
        let inhaled = lp.process(bp_lo.process(noise) * 0.85 + noise * 0.25);
        *sample = inhaled * env * 0.48 * amp;
    }
}

fn render_cough(out: &mut [f32], sr: f32, f0_base: f32, amp: f32, rng: &mut SplitMix64) {
    let n = out.len();
    let mut chest_f = Biquad::bandpass(sr, 330.0, 2.6);
    let mut throat_f = Biquad::bandpass(sr, 920.0, 2.0);
    let mut lp = Biquad::lowpass(sr, 1850.0, 0.707);
    let mut pink_st = [0.0f32; 3];
    let mut phase = 0.0f32;

    for (i, sample) in out.iter_mut().enumerate() {
        let u = i as f32 / n as f32;
        let (env, burst_strength) = if u < 0.46 {
            let lu = u / 0.46;
            let e = (lu / 0.12).clamp(0.0, 1.0) * (-3.8 * lu).exp();
            (e, 1.0f32)
        } else if u >= 0.50 && u < 0.96 {
            let lu = (u - 0.50) / 0.46;
            let e = (lu / 0.14).clamp(0.0, 1.0) * (-4.2 * lu).exp();
            (e, 0.72f32)
        } else {
            (0.0f32, 0.0f32)
        };

        let f0 = (f0_base * (0.85 + 0.12 * burst_strength)).clamp(60.0, 380.0);
        phase = (phase + f0 / sr).fract();

        let noise = pink_noise(rng, &mut pink_st);
        let fry = lf_glottal_pulse(phase, 0.45, 0.12) * 0.42;
        let body = chest_f.process(fry + noise * 0.55) * 0.78
            + throat_f.process(fry * 0.5 + noise * 0.50) * 0.52;

        *sample = lp.process(body) * env * burst_strength * 0.52 * amp;
    }
}

fn render_pant(out: &mut [f32], sr: f32, f0_base: f32, amp: f32, rng: &mut SplitMix64) {
    let n = out.len();
    let mut bp_in = Biquad::bandpass(sr, 1250.0, 1.5);
    let mut bp_out = Biquad::bandpass(sr, 820.0, 1.9);
    let mut lp = Biquad::lowpass(sr, 1750.0, 0.707);
    let mut f1 = Biquad::bandpass(sr, 520.0, 3.2);
    let mut pink_st = [0.0f32; 3];
    let mut phase = 0.0f32;

    for (i, sample) in out.iter_mut().enumerate() {
        let u = i as f32 / n as f32;
        let cycle = (u * 2.0).fract();
        let is_inhale = cycle < 0.46;
        let phase_u = if is_inhale {
            cycle / 0.46
        } else {
            (cycle - 0.46) / 0.54
        };

        let env = (phase_u * PI).sin().powf(1.25);
        let noise = pink_noise(rng, &mut pink_st);

        let f0 = (f0_base * 0.90).clamp(60.0, 400.0);
        phase = (phase + f0 / sr).fract();

        let sig = if is_inhale {
            if i % 64 == 0 {
                bp_in.set_bandpass(sr, lerp(1120.0, 1520.0, phase_u), 1.6);
            }
            bp_in.process(noise) * 0.75
        } else {
            if i % 64 == 0 {
                bp_out.set_bandpass(sr, lerp(980.0, 680.0, phase_u), 2.0);
            }
            let edge = lf_glottal_pulse(phase, 0.74, 0.22) * 0.14;
            bp_out.process(noise) * 0.78 + f1.process(edge + noise * 0.15) * 0.36
        };

        *sample = lp.process(sig) * env * 0.42 * amp;
    }
}

fn render_hum(out: &mut [f32], sr: f32, f0_base: f32, amp: f32, rng: &mut SplitMix64) {
    let n = out.len();
    // Closed-lip nasal "mm" formants + warm lowpass roll-off.
    let mut f1 = Biquad::bandpass(sr, 265.0, 5.0);
    let mut f2 = Biquad::bandpass(sr, 1080.0, 6.2);
    let mut lp = Biquad::lowpass(sr, 1550.0, 0.75);
    let mut phase = 0.0f32;

    for (i, sample) in out.iter_mut().enumerate() {
        let u = i as f32 / n as f32;
        // Soft nasal swell rising gently then settling.
        let env = (u / 0.16).clamp(0.0, 1.0).powf(0.8) * ((1.0 - u) / 0.22).clamp(0.0, 1.0).powf(0.9);
        let pitch_swell_st = 1.6 * (u * PI).sin() - 0.5 * u;
        let f0 = (f0_base * semitones_to_ratio(pitch_swell_st)).clamp(65.0, 500.0);
        phase = (phase + f0 / sr).fract();

        let glot = lf_glottal_pulse(phase, 0.62, 0.14);
        let breath = rng.next_signed() * 0.025;
        let excite = glot + breath;
        let nasal = f1.process(excite) * 1.05 + f2.process(excite) * 0.30 + glot * 0.22;
        *sample = lp.process(nasal) * env * 1.10 * amp;
    }
}

fn render_breath(out: &mut [f32], sr: f32, amp: f32, rng: &mut SplitMix64) {
    let n = out.len();
    let mut bp_mid = Biquad::bandpass(sr, 1450.0, 1.5);
    let mut bp_air = Biquad::bandpass(sr, 2600.0, 1.8);

    for (i, sample) in out.iter_mut().enumerate() {
        let u = i as f32 / n as f32;
        // Soft natural phrase inhalation bell curve.
        let env = (u * PI).sin().powf(1.1);
        let noise = rng.next_signed();
        let air = bp_mid.process(noise) * 0.62 + bp_air.process(noise) * 0.44;
        *sample = air * env * 0.92 * amp;
    }
}

/// Soft Liljencrants-Fant-inspired glottal flow pulse (`phase` in `[0, 1)`).
/// Produces warm speech harmonics without harsh sawtooth aliasing.
#[inline]
fn lf_glottal_pulse(phase: f32, open_quotient: f32, return_sharpness: f32) -> f32 {
    let p = phase.clamp(0.0, 1.0);
    let te = open_quotient.clamp(0.30, 0.85);
    if p < te {
        let u = p / te;
        // Smooth asymmetric rising flow derivative resembling LF open phase.
        let env = (PI * u).sin();
        env * (u - 0.15 * u * u) * 2.1
    } else {
        let rem = (p - te) / (1.0 - te).max(1e-4);
        let ta = return_sharpness.clamp(0.04, 0.45);
        -(-rem / ta).exp() * (1.0 - rem)
    }
}

// ---------------------------------------------------------------------------
// 2-pole Biquad filter (RBJ Audio EQ Cookbook)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    fn bandpass(sr: f32, freq_hz: f32, q: f32) -> Self {
        let mut f = Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        };
        f.set_bandpass(sr, freq_hz, q);
        f
    }

    fn lowpass(sr: f32, freq_hz: f32, q: f32) -> Self {
        let mut f = Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        };
        f.set_lowpass(sr, freq_hz, q);
        f
    }

    fn set_bandpass(&mut self, sr: f32, freq_hz: f32, q: f32) {
        let fc = freq_hz.clamp(30.0, sr * 0.45);
        let qq = q.clamp(0.3, 24.0);
        let w0 = 2.0 * PI * fc / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * qq);
        let a0 = 1.0 + alpha;
        self.b0 = alpha / a0;
        self.b1 = 0.0;
        self.b2 = -alpha / a0;
        self.a1 = (-2.0 * cos_w0) / a0;
        self.a2 = (1.0 - alpha) / a0;
    }

    fn set_lowpass(&mut self, sr: f32, freq_hz: f32, q: f32) {
        let fc = freq_hz.clamp(30.0, sr * 0.45);
        let qq = q.clamp(0.3, 24.0);
        let w0 = 2.0 * PI * fc / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * qq);
        let a0 = 1.0 + alpha;
        self.b0 = (0.5 * (1.0 - cos_w0)) / a0;
        self.b1 = (1.0 - cos_w0) / a0;
        self.b2 = self.b0;
        self.a1 = (-2.0 * cos_w0) / a0;
        self.a2 = (1.0 - alpha) / a0;
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        if y.is_finite() {
            y
        } else {
            self.z1 = 0.0;
            self.z2 = 0.0;
            0.0
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG & math utilities
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a deterministic value uniformly distributed in `[-1.0, 1.0)`.
    #[inline]
    fn next_signed(&mut self) -> f32 {
        let mant = (self.next_u64() >> 40) as f32; // 24-bit precision
        (mant / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }
}

#[inline]
fn clamp_finite(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

#[inline]
fn clamp_unit(v: f32) -> f32 {
    clamp_finite(v, 0.0, 1.0, 0.0)
}

#[inline]
fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn smoothstep(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn semitones_to_ratio(st: f32) -> f32 {
    (st / 12.0).exp2()
}

#[inline]
fn hz_to_midi(hz: f32) -> f32 {
    if hz.is_finite() && hz > 0.0 {
        69.0 + 12.0 * (hz / 440.0).log2()
    } else {
        0.0
    }
}

fn push_json_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-Dependency `VOXSPK01` (`VoxSpeechProsodyMLX`) Binary Loader
// Exact byte-for-byte contract with `python/train_ursula_uni_speech.py`:
//   `<8s10I` header (48 B) + mixed `<f2`/`<f4` weights + 32 B SHA-256 footer.
// ---------------------------------------------------------------------------

/// Magic bytes for `VOXSPK01` (`VoxSpeechProsodyMLX`) causal speech binaries.
pub const VOXSPK01_MAGIC: &[u8; 8] = b"VOXSPK01";

/// Fixed header byte size (`struct.calcsize("<8s10I")`).
pub const VOXSPK01_HEADER_BYTES: usize = 48;

/// Trailing SHA-256 digest footer byte size.
pub const VOXSPK01_SHA256_BYTES: usize = 32;

/// Repeating causal dilation schedule matching `python/train_ursula_uni_speech.py::VOXSPK_DILATIONS`.
pub const VOXSPK01_DILATIONS: [usize; 6] = [1, 2, 4, 1, 2, 4];

const VOXSPK01_MAX_VOCAB_SIZE: u32 = 4096;
const VOXSPK01_MAX_N_STRESS: u32 = 64;
const VOXSPK01_MAX_N_SENTENCE_KINDS: u32 = 64;
const VOXSPK01_MAX_EMOTION_DIM: u32 = 256;
const VOXSPK01_MAX_SPEAKER_DIM: u32 = 4096;
const VOXSPK01_MAX_DIM: u32 = 4096;
const VOXSPK01_MAX_HIDDEN_DIM: u32 = 16384;
const VOXSPK01_MAX_N_BLOCKS: u32 = 64;
const VOXSPK01_MAX_DW_KERNEL: u32 = 63;
const VOXSPK01_MAX_N_MELS: u32 = 1024;

#[inline]
fn ct_eq_32_voxspk(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Parsed `<8s10I` header of a `VOXSPK01` causal speech prosody binary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Voxspk01Header {
    pub vocab_size: u32,
    pub n_stress: u32,
    pub n_sentence_kinds: u32,
    pub emotion_dim: u32,
    pub speaker_dim: u32,
    pub dim: u32,
    pub hidden_dim: u32,
    pub n_blocks: u32,
    pub dw_kernel: u32,
    pub n_mels: u32,
}

impl Voxspk01Header {
    /// Validates header dimensions and guards against overflow/unbounded allocation.
    pub fn validate(&self) -> Result<(), String> {
        let check = |name: &str, val: u32, max: u32| -> Result<(), String> {
            if val == 0 || val > max {
                Err(format!("invalid VOXSPK01 {name}: {val} (expected 1..={max})"))
            } else {
                Ok(())
            }
        };
        check("vocab_size", self.vocab_size, VOXSPK01_MAX_VOCAB_SIZE)?;
        check("n_stress", self.n_stress, VOXSPK01_MAX_N_STRESS)?;
        check(
            "n_sentence_kinds",
            self.n_sentence_kinds,
            VOXSPK01_MAX_N_SENTENCE_KINDS,
        )?;
        check("emotion_dim", self.emotion_dim, VOXSPK01_MAX_EMOTION_DIM)?;
        check("speaker_dim", self.speaker_dim, VOXSPK01_MAX_SPEAKER_DIM)?;
        check("dim", self.dim, VOXSPK01_MAX_DIM)?;
        check("hidden_dim", self.hidden_dim, VOXSPK01_MAX_HIDDEN_DIM)?;
        check("n_blocks", self.n_blocks, VOXSPK01_MAX_N_BLOCKS)?;
        check("dw_kernel", self.dw_kernel, VOXSPK01_MAX_DW_KERNEL)?;
        check("n_mels", self.n_mels, VOXSPK01_MAX_N_MELS)?;
        Ok(())
    }

    /// Exact causal receptive field in frames matching `VoxSpeechProsodyMLX::receptive_field_frames`.
    #[must_use]
    pub fn receptive_field_frames(&self) -> usize {
        let mut rf = 1usize;
        let k_minus_1 = (self.dw_kernel as usize).saturating_sub(1);
        for i in 0..(self.n_blocks as usize) {
            let d = VOXSPK01_DILATIONS[i % VOXSPK01_DILATIONS.len()];
            rf = rf.saturating_add(k_minus_1.saturating_mul(d));
        }
        rf
    }

    /// Exact `(n_f16_scalars, n_f32_scalars)` encoded in the payload.
    pub fn expected_scalar_counts(&self) -> Result<(usize, usize), String> {
        self.validate()?;
        let vs = self.vocab_size as usize;
        let ns = self.n_stress as usize;
        let nk = self.n_sentence_kinds as usize;
        let em = self.emotion_dim as usize;
        let sp = self.speaker_dim as usize;
        let d = self.dim as usize;
        let h = self.hidden_dim as usize;
        let nb = self.n_blocks as usize;
        let k = self.dw_kernel as usize;
        let nm = self.n_mels as usize;

        let add = |acc: usize, v: usize| -> Result<usize, String> {
            acc.checked_add(v)
                .ok_or_else(|| "VOXSPK01 scalar count overflow".to_string())
        };
        let mul = |a: usize, b: usize| -> Result<usize, String> {
            a.checked_mul(b)
                .ok_or_else(|| "VOXSPK01 scalar count overflow".to_string())
        };

        let mut n_f16 = 0usize;
        n_f16 = add(n_f16, mul(vs, d)?)?;
        n_f16 = add(n_f16, mul(ns, d)?)?;
        n_f16 = add(n_f16, mul(nk, d)?)?;
        n_f16 = add(n_f16, mul(d, em)?)?;
        n_f16 = add(n_f16, mul(d, sp)?)?;
        let blk_f16 = add(add(mul(d, k)?, mul(h, d)?)?, mul(d, h)?)?;
        n_f16 = add(n_f16, mul(nb, blk_f16)?)?;
        n_f16 = add(n_f16, mul(4, d)?)?;
        n_f16 = add(n_f16, mul(nm, d)?)?;

        let mut n_f32 = 0usize;
        n_f32 = add(n_f32, mul(d, 4)?)?; // emotion_bias, speaker_bias, in_norm (w, b)
        let blk_f32 = add(mul(d, 5)?, h)?; // dwconv_b, norm (w,b), pw1_b, pw2_b, gamma
        n_f32 = add(n_f32, mul(nb, blk_f32)?)?;
        n_f32 = add(n_f32, mul(d, 2)?)?; // final_norm (w, b)
        n_f32 = add(n_f32, 4)?; // prosody_head.bias
        n_f32 = add(n_f32, nm)?; // mel_head.bias

        Ok((n_f16, n_f32))
    }

    /// Exact byte size of `header + weights` (excluding the 32-byte SHA-256 footer).
    pub fn expected_payload_bytes(&self) -> Result<usize, String> {
        let (n_f16, n_f32) = self.expected_scalar_counts()?;
        let b16 = n_f16
            .checked_mul(2)
            .ok_or_else(|| "VOXSPK01 f16 byte length overflow".to_string())?;
        let b32 = n_f32
            .checked_mul(4)
            .ok_or_else(|| "VOXSPK01 f32 byte length overflow".to_string())?;
        VOXSPK01_HEADER_BYTES
            .checked_add(b16)
            .and_then(|v| v.checked_add(b32))
            .ok_or_else(|| "VOXSPK01 payload byte length overflow".to_string())
    }

    /// Exact total file size including header, weights, and 32-byte SHA-256 footer.
    pub fn expected_file_bytes(&self) -> Result<usize, String> {
        self.expected_payload_bytes()?
            .checked_add(VOXSPK01_SHA256_BYTES)
            .ok_or_else(|| "VOXSPK01 file size overflow".to_string())
    }
}

/// Verified, decoded `VOXSPK01` (`VoxSpeechProsodyMLX`) weight container.
#[derive(Clone, Debug)]
pub struct Voxspk01ModelFile {
    pub header: Voxspk01Header,
    pub payload_sha256: [u8; 32],
    tensors: Vec<(String, Vec<usize>, Vec<f32>)>,
    index: HashMap<String, usize>,
}

impl Voxspk01ModelFile {
    /// Parses and strictly verifies a `VOXSPK01` binary buffer byte-for-byte.
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < VOXSPK01_HEADER_BYTES + VOXSPK01_SHA256_BYTES {
            return Err(format!(
                "VOXSPK01 binary too short ({} bytes, minimum {})",
                data.len(),
                VOXSPK01_HEADER_BYTES + VOXSPK01_SHA256_BYTES
            ));
        }

        let payload_end = data.len() - VOXSPK01_SHA256_BYTES;
        let payload = &data[..payload_end];
        let mut expected_digest = [0u8; 32];
        expected_digest.copy_from_slice(&data[payload_end..]);
        let actual_digest = osing_sha256(payload);
        if !ct_eq_32_voxspk(&actual_digest, &expected_digest) {
            return Err("VOXSPK01 SHA-256 footer mismatch".to_string());
        }

        if &payload[0..8] != VOXSPK01_MAGIC {
            return Err(format!("invalid VOXSPK01 magic: {:?}", &payload[0..8]));
        }

        let read_u32 = |off: usize| -> Result<u32, String> {
            let slice = payload
                .get(off..off + 4)
                .ok_or_else(|| format!("VOXSPK01 header truncated at offset {off}"))?;
            Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
        };

        let header = Voxspk01Header {
            vocab_size: read_u32(8)?,
            n_stress: read_u32(12)?,
            n_sentence_kinds: read_u32(16)?,
            emotion_dim: read_u32(20)?,
            speaker_dim: read_u32(24)?,
            dim: read_u32(28)?,
            hidden_dim: read_u32(32)?,
            n_blocks: read_u32(36)?,
            dw_kernel: read_u32(40)?,
            n_mels: read_u32(44)?,
        };
        let expected_payload = header.expected_payload_bytes()?;
        if payload.len() != expected_payload {
            return Err(format!(
                "VOXSPK01 payload length mismatch: got {} bytes, expected {expected_payload}",
                payload.len()
            ));
        }

        let vs = header.vocab_size as usize;
        let ns = header.n_stress as usize;
        let nk = header.n_sentence_kinds as usize;
        let em = header.emotion_dim as usize;
        let sp = header.speaker_dim as usize;
        let d = header.dim as usize;
        let h = header.hidden_dim as usize;
        let nb = header.n_blocks as usize;
        let k = header.dw_kernel as usize;
        let nm = header.n_mels as usize;

        let cap = 15 + 9 * nb;
        let mut cur = VOXSPK01_HEADER_BYTES;
        let mut tensors = Vec::with_capacity(cap);
        let mut index = HashMap::with_capacity(cap);

        let shape_elems = |name: &str, shape: &[usize]| -> Result<usize, String> {
            let mut n = 1usize;
            for &dim in shape {
                n = n
                    .checked_mul(dim)
                    .ok_or_else(|| format!("VOXSPK01 tensor shape overflow: {name}"))?;
            }
            Ok(n)
        };

        let mut read_tensor =
            |name: String, shape: Vec<usize>, is_f32: bool| -> Result<(), String> {
                let n = shape_elems(&name, &shape)?;
                let elem_bytes = if is_f32 { 4usize } else { 2usize };
                let byte_len = n
                    .checked_mul(elem_bytes)
                    .ok_or_else(|| format!("VOXSPK01 byte length overflow: {name}"))?;
                let end = cur
                    .checked_add(byte_len)
                    .ok_or_else(|| format!("VOXSPK01 offset overflow: {name}"))?;
                let raw = payload
                    .get(cur..end)
                    .ok_or_else(|| format!("VOXSPK01 unexpected EOF reading tensor {name}"))?;
                let mut vals = Vec::with_capacity(n);
                if is_f32 {
                    for (i, chunk) in raw.chunks_exact(4).enumerate() {
                        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        if !v.is_finite() {
                            return Err(format!(
                                "VOXSPK01 non-finite f32 value in tensor {name}[{i}]"
                            ));
                        }
                        vals.push(v);
                    }
                } else {
                    for (i, chunk) in raw.chunks_exact(2).enumerate() {
                        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                        let v = f16_to_f32(bits);
                        if !v.is_finite() {
                            return Err(format!(
                                "VOXSPK01 non-finite f16 value in tensor {name}[{i}]"
                            ));
                        }
                        vals.push(v);
                    }
                }
                cur = end;
                let pos = tensors.len();
                index.insert(name.clone(), pos);
                tensors.push((name, shape, vals));
                Ok(())
            };

        read_tensor("phoneme_emb.weight".to_string(), vec![vs, d], false)?;
        read_tensor("stress_emb.weight".to_string(), vec![ns, d], false)?;
        read_tensor("sentence_emb.weight".to_string(), vec![nk, d], false)?;
        read_tensor("emotion_proj.weight".to_string(), vec![d, em], false)?;
        read_tensor("emotion_proj.bias".to_string(), vec![d], true)?;
        read_tensor("speaker_proj.weight".to_string(), vec![d, sp], false)?;
        read_tensor("speaker_proj.bias".to_string(), vec![d], true)?;
        read_tensor("in_norm.weight".to_string(), vec![d], true)?;
        read_tensor("in_norm.bias".to_string(), vec![d], true)?;

        for b in 0..nb {
            read_tensor(format!("blocks.{b}.dwconv.weight"), vec![d, 1, k], false)?;
            read_tensor(format!("blocks.{b}.dwconv.bias"), vec![d], true)?;
            read_tensor(format!("blocks.{b}.norm.weight"), vec![d], true)?;
            read_tensor(format!("blocks.{b}.norm.bias"), vec![d], true)?;
            read_tensor(format!("blocks.{b}.pwconv1.weight"), vec![h, d], false)?;
            read_tensor(format!("blocks.{b}.pwconv1.bias"), vec![h], true)?;
            read_tensor(format!("blocks.{b}.pwconv2.weight"), vec![d, h], false)?;
            read_tensor(format!("blocks.{b}.pwconv2.bias"), vec![d], true)?;
            read_tensor(format!("blocks.{b}.gamma"), vec![d], true)?;
        }

        read_tensor("final_norm.weight".to_string(), vec![d], true)?;
        read_tensor("final_norm.bias".to_string(), vec![d], true)?;
        read_tensor("prosody_head.weight".to_string(), vec![4, d], false)?;
        read_tensor("prosody_head.bias".to_string(), vec![4], true)?;
        read_tensor("mel_head.weight".to_string(), vec![nm, d], false)?;
        read_tensor("mel_head.bias".to_string(), vec![nm], true)?;

        if cur != payload.len() {
            return Err(format!(
                "VOXSPK01 trailing bytes: read {cur} != payload {}",
                payload.len()
            ));
        }

        Ok(Self {
            header,
            payload_sha256: actual_digest,
            tensors,
            index,
        })
    }

    /// Reads and strictly verifies a `VOXSPK01` binary file from disk.
    pub fn from_path<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref();
        let bytes = fs::read(p)
            .map_err(|e| format!("failed to read VOXSPK01 file '{}': {e}", p.display()))?;
        Self::from_bytes(&bytes)
    }

    /// Returns decoded FP32 weights for `name`, if present.
    #[must_use]
    pub fn tensor_f32(&self, name: &str) -> Option<&[f32]> {
        self.index
            .get(name)
            .and_then(|&i| self.tensors.get(i))
            .map(|t| t.2.as_slice())
    }

    /// Returns tensor shape for `name`, if present.
    #[must_use]
    pub fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
        self.index
            .get(name)
            .and_then(|&i| self.tensors.get(i))
            .map(|t| t.1.as_slice())
    }

    /// Returns tensor names in exact binary serialization order.
    #[must_use]
    pub fn tensor_names(&self) -> Vec<&str> {
        self.tensors.iter().map(|t| t.0.as_str()).collect()
    }

    /// Returns the total number of decoded tensors.
    #[must_use]
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Returns the lowercase 64-character hex SHA-256 digest of the payload.
    #[must_use]
    pub fn payload_sha256_hex(&self) -> String {
        let mut s = String::with_capacity(64);
        for &b in &self.payload_sha256 {
            s.push(b"0123456789abcdef"[(b >> 4) as usize] as char);
            s.push(b"0123456789abcdef"[(b & 0x0f) as usize] as char);
        }
        s
    }

    /// Serializes model header, receptive field, tensor count, and SHA-256 to JSON.
    #[must_use]
    pub fn metadata_json(&self) -> String {
        format!(
            "{{\"format\":\"VOXSPK01\",\"vocab_size\":{},\"n_stress\":{},\"n_sentence_kinds\":{},\"emotion_dim\":{},\"speaker_dim\":{},\"dim\":{},\"hidden_dim\":{},\"n_blocks\":{},\"dw_kernel\":{},\"n_mels\":{},\"receptive_field_frames\":{},\"tensor_count\":{},\"payload_sha256\":\"{}\"}}",
            self.header.vocab_size,
            self.header.n_stress,
            self.header.n_sentence_kinds,
            self.header.emotion_dim,
            self.header.speaker_dim,
            self.header.dim,
            self.header.hidden_dim,
            self.header.n_blocks,
            self.header.dw_kernel,
            self.header.n_mels,
            self.header.receptive_field_frames(),
            self.tensors.len(),
            self.payload_sha256_hex(),
        )
    }

    fn required_tensor(&self, name: &str) -> Result<&[f32], String> {
        self.tensor_f32(name)
            .ok_or_else(|| format!("VOXSPK01 missing required tensor '{name}'"))
    }

    /// Runs the strictly causal `VoxSpeechProsodyMLX` forward pass
    /// (`dilations = [1, 2, 4, 1, 2, 4]`, left-only depthwise padding,
    /// `LayerNorm eps=1e-5`, exact `tanh` GELU) and returns all 5 output heads.
    pub fn infer_phrase(
        &self,
        phoneme_ids: &[u32],
        stress_ids: &[u32],
        sentence_kind_id: u32,
        emotion_vec: &[f32; 8],
        speaker_emb: &[f32; 256],
    ) -> Result<VoxSpeechOutput, String> {
        self.infer_phrase_inner(
            phoneme_ids,
            stress_ids,
            sentence_kind_id,
            emotion_vec.as_slice(),
            speaker_emb.as_slice(),
        )
    }

    fn infer_phrase_inner(
        &self,
        phoneme_ids: &[u32],
        stress_ids: &[u32],
        sentence_kind_id: u32,
        emotion_vec: &[f32],
        speaker_emb: &[f32],
    ) -> Result<VoxSpeechOutput, String> {
        let n_frames = phoneme_ids.len();
        if n_frames == 0 {
            return Err("VOXSPK01 infer_phrase requires non-empty phoneme_ids".to_string());
        }
        if stress_ids.len() != n_frames {
            return Err(format!(
                "VOXSPK01 stress_ids length mismatch: got {}, expected {n_frames}",
                stress_ids.len()
            ));
        }
        if sentence_kind_id >= self.header.n_sentence_kinds {
            return Err(format!(
                "VOXSPK01 sentence_kind_id out of range: {sentence_kind_id} >= {}",
                self.header.n_sentence_kinds
            ));
        }
        if let Some((i, &id)) = phoneme_ids
            .iter()
            .enumerate()
            .find(|(_, &id)| id >= self.header.vocab_size)
        {
            return Err(format!(
                "VOXSPK01 phoneme_ids[{i}] out of range: {id} >= {}",
                self.header.vocab_size
            ));
        }
        if let Some((i, &sid)) = stress_ids
            .iter()
            .enumerate()
            .find(|(_, &sid)| sid >= self.header.n_stress)
        {
            return Err(format!(
                "VOXSPK01 stress_ids[{i}] out of range: {sid} >= {}",
                self.header.n_stress
            ));
        }

        let em_dim = self.header.emotion_dim as usize;
        let sp_dim = self.header.speaker_dim as usize;
        let d = self.header.dim as usize;
        let h_dim = self.header.hidden_dim as usize;
        let n_blocks = self.header.n_blocks as usize;
        let k = self.header.dw_kernel as usize;
        let n_mels = self.header.n_mels as usize;

        if emotion_vec.len() != em_dim {
            return Err(format!(
                "VOXSPK01 emotion_vec length mismatch: got {}, expected {em_dim}",
                emotion_vec.len()
            ));
        }
        if speaker_emb.len() != sp_dim {
            return Err(format!(
                "VOXSPK01 speaker_emb length mismatch: got {}, expected {sp_dim}",
                speaker_emb.len()
            ));
        }
        if let Some((i, &v)) = emotion_vec.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(format!("VOXSPK01 non-finite emotion_vec[{i}]: {v}"));
        }
        if let Some((i, &v)) = speaker_emb.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(format!("VOXSPK01 non-finite speaker_emb[{i}]: {v}"));
        }

        // Normalize speaker embedding identically to Python `_l2_normalize(..., eps=1e-12)`.
        let mut sp_sq = 0.0_f64;
        for &v in speaker_emb {
            let dv = v as f64;
            sp_sq += dv * dv;
        }
        let sp_inv = 1.0 / (sp_sq + 1e-12).sqrt().max(1e-12);
        let sp_norm: Vec<f32> = speaker_emb
            .iter()
            .map(|&v| ((v as f64) * sp_inv) as f32)
            .collect();

        // Global utterance conditioning (independent of any future token t > t0).
        let ph_emb = self.required_tensor("phoneme_emb.weight")?;
        let st_emb = self.required_tensor("stress_emb.weight")?;
        let sk_emb = self.required_tensor("sentence_emb.weight")?;
        let em_w = self.required_tensor("emotion_proj.weight")?;
        let em_b = self.required_tensor("emotion_proj.bias")?;
        let sp_w = self.required_tensor("speaker_proj.weight")?;
        let sp_b = self.required_tensor("speaker_proj.bias")?;
        let in_nw = self.required_tensor("in_norm.weight")?;
        let in_nb = self.required_tensor("in_norm.bias")?;

        let sk_row = &sk_emb[sentence_kind_id as usize * d..(sentence_kind_id as usize + 1) * d];
        let mut cond = vec![0.0_f32; d];
        for o in 0..d {
            let mut em_acc = em_b[o];
            let ew_row = &em_w[o * em_dim..(o + 1) * em_dim];
            for i in 0..em_dim {
                em_acc += ew_row[i] * emotion_vec[i];
            }
            let mut sp_acc = sp_b[o];
            let sw_row = &sp_w[o * sp_dim..(o + 1) * sp_dim];
            for i in 0..sp_dim {
                sp_acc += sw_row[i] * sp_norm[i];
            }
            cond[o] = sk_row[o] + em_acc + sp_acc;
        }

        // Token embeddings + global conditioning -> in_norm.
        let mut x = vec![0.0_f32; n_frames * d];
        for t in 0..n_frames {
            let p_row = &ph_emb[phoneme_ids[t] as usize * d..(phoneme_ids[t] as usize + 1) * d];
            let s_row = &st_emb[stress_ids[t] as usize * d..(stress_ids[t] as usize + 1) * d];
            let dst = &mut x[t * d..(t + 1) * d];
            for c in 0..d {
                dst[c] = p_row[c] + s_row[c] + cond[c];
            }
        }
        voxspk_layer_norm_inplace(&mut x, n_frames, d, in_nw, in_nb);

        // Strictly causal left-padded dilated depthwise ConvNeXt stack.
        let mut dw_out = vec![0.0_f32; n_frames * d];
        let mut pw_hid = vec![0.0_f32; h_dim];
        let mut pw_out = vec![0.0_f32; d];

        for b in 0..n_blocks {
            let dil = VOXSPK01_DILATIONS[b % VOXSPK01_DILATIONS.len()];
            let dw_w = self.required_tensor(&format!("blocks.{b}.dwconv.weight"))?;
            let dw_b = self.required_tensor(&format!("blocks.{b}.dwconv.bias"))?;
            let n_w = self.required_tensor(&format!("blocks.{b}.norm.weight"))?;
            let n_b = self.required_tensor(&format!("blocks.{b}.norm.bias"))?;
            let pw1_w = self.required_tensor(&format!("blocks.{b}.pwconv1.weight"))?;
            let pw1_b = self.required_tensor(&format!("blocks.{b}.pwconv1.bias"))?;
            let pw2_w = self.required_tensor(&format!("blocks.{b}.pwconv2.weight"))?;
            let pw2_b = self.required_tensor(&format!("blocks.{b}.pwconv2.bias"))?;
            let gamma = self.required_tensor(&format!("blocks.{b}.gamma"))?;

            // Depthwise causal Conv1d: output t reads ONLY original indices <= t.
            for t in 0..n_frames {
                let dst = &mut dw_out[t * d..(t + 1) * d];
                dst.copy_from_slice(dw_b);
                for tap in 0..k {
                    let offset = (k - 1 - tap) * dil;
                    if t >= offset {
                        let src = &x[(t - offset) * d..(t - offset + 1) * d];
                        for c in 0..d {
                            dst[c] += dw_w[c * k + tap] * src[c];
                        }
                    }
                }
            }

            voxspk_layer_norm_inplace(&mut dw_out, n_frames, d, n_w, n_b);

            for t in 0..n_frames {
                let h_row = &dw_out[t * d..(t + 1) * d];
                for o in 0..h_dim {
                    let w_row = &pw1_w[o * d..(o + 1) * d];
                    let mut acc = pw1_b[o];
                    for i in 0..d {
                        acc += w_row[i] * h_row[i];
                    }
                    pw_hid[o] = voxspk_gelu_approx(acc);
                }
                for o in 0..d {
                    let w_row = &pw2_w[o * h_dim..(o + 1) * h_dim];
                    let mut acc = pw2_b[o];
                    for i in 0..h_dim {
                        acc += w_row[i] * pw_hid[i];
                    }
                    pw_out[o] = acc;
                }
                let x_row = &mut x[t * d..(t + 1) * d];
                for c in 0..d {
                    x_row[c] += gamma[c] * pw_out[c];
                }
            }
        }

        let fin_nw = self.required_tensor("final_norm.weight")?;
        let fin_nb = self.required_tensor("final_norm.bias")?;
        voxspk_layer_norm_inplace(&mut x, n_frames, d, fin_nw, fin_nb);

        // Prosody & Mel output heads (mel laid out [n_mels, T] row-major).
        let pros_w = self.required_tensor("prosody_head.weight")?;
        let pros_b = self.required_tensor("prosody_head.bias")?;
        let mel_w = self.required_tensor("mel_head.weight")?;
        let mel_b = self.required_tensor("mel_head.bias")?;

        let mut dur_log = Vec::with_capacity(n_frames);
        let mut log_f0 = Vec::with_capacity(n_frames);
        let mut vuv_logit = Vec::with_capacity(n_frames);
        let mut energy = Vec::with_capacity(n_frames);
        let mut mel = vec![0.0_f32; n_mels * n_frames];

        for t in 0..n_frames {
            let h_row = &x[t * d..(t + 1) * d];
            let mut p4 = [0.0_f32; 4];
            for o in 0..4 {
                let w_row = &pros_w[o * d..(o + 1) * d];
                let mut acc = pros_b[o];
                for i in 0..d {
                    acc += w_row[i] * h_row[i];
                }
                p4[o] = acc;
            }
            let dur_s = voxspk_softplus(p4[0]) + 1e-4;
            let dl = dur_s.ln();
            if !dl.is_finite() || !p4[1].is_finite() || !p4[2].is_finite() || !p4[3].is_finite() {
                return Err(format!(
                    "VOXSPK01 produced non-finite prosody output at frame {t}"
                ));
            }
            dur_log.push(dl);
            log_f0.push(p4[1]);
            vuv_logit.push(p4[2]);
            energy.push(p4[3]);

            for m in 0..n_mels {
                let w_row = &mel_w[m * d..(m + 1) * d];
                let mut acc = mel_b[m];
                for i in 0..d {
                    acc += w_row[i] * h_row[i];
                }
                if !acc.is_finite() {
                    return Err(format!(
                        "VOXSPK01 produced non-finite mel output at bin {m}, frame {t}"
                    ));
                }
                mel[m * n_frames + t] = acc;
            }
        }

        Ok(VoxSpeechOutput {
            n_frames,
            dur_log,
            log_f0,
            vuv_logit,
            energy,
            mel,
        })
    }
}

/// Output tensors produced by `Voxspk01ModelFile::infer_phrase`.
#[derive(Clone, Debug, PartialEq)]
pub struct VoxSpeechOutput {
    pub n_frames: usize,
    pub dur_log: Vec<f32>,
    pub log_f0: Vec<f32>,
    pub vuv_logit: Vec<f32>,
    pub energy: Vec<f32>,
    /// Row-major `[n_mels, n_frames]` log-mel spectrogram.
    pub mel: Vec<f32>,
}

const VOXSPK_LN_EPS: f64 = 1e-5;

#[inline]
fn voxspk_gelu_approx(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let inner = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

#[inline]
fn voxspk_softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.max(0.0) + (-x.abs()).exp().ln_1p()
    }
}

fn voxspk_layer_norm_inplace(
    x: &mut [f32],
    n_frames: usize,
    dim: usize,
    gamma: &[f32],
    beta: &[f32],
) {
    let inv_d = 1.0 / dim as f64;
    for t in 0..n_frames {
        let row = &mut x[t * dim..(t + 1) * dim];
        let mut sum = 0.0_f64;
        for &v in row.iter() {
            sum += v as f64;
        }
        let mean = sum * inv_d;
        let mut var = 0.0_f64;
        for &v in row.iter() {
            let d = v as f64 - mean;
            var += d * d;
        }
        let inv_std = 1.0 / (var * inv_d + VOXSPK_LN_EPS).sqrt();
        for c in 0..dim {
            let norm = (row[c] as f64 - mean) * inv_std;
            row[c] = (norm * gamma[c] as f64 + beta[c] as f64) as f32;
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_words_statement() -> Vec<(String, Vec<String>)> {
        vec![
            ("we".into(), vec!["W".into(), "IY1".into()]),
            ("are".into(), vec!["AA1".into(), "R".into()]),
            ("going".into(), vec!["G".into(), "OW1".into(), "IH0".into(), "NG".into()]),
            ("home".into(), vec!["HH".into(), "OW1".into(), "M".into()]),
        ]
    }

    fn last_voiced_f0(phrase: &PlannedSpeechPhrase) -> f32 {
        phrase
            .events
            .iter()
            .rev()
            .find(|e| e.voiced && e.f0_end_hz > 0.0)
            .map(|e| e.f0_end_hz)
            .unwrap_or(0.0)
    }

    #[test]
    fn classify_sentence_all_six_kinds() {
        assert_eq!(classify_sentence("We are going home."), SentenceKind::Declarative);
        assert_eq!(classify_sentence("Are you coming tonight?"), SentenceKind::YesNoQuestion);
        assert_eq!(classify_sentence("Where did you hide the key?"), SentenceKind::WhQuestion);
        assert_eq!(classify_sentence("Watch out!"), SentenceKind::Exclamation);
        assert_eq!(classify_sentence("I thought maybe..."), SentenceKind::TrailingEllipsis);
        assert_eq!(classify_sentence("Wait, I was going to—"), SentenceKind::Interruption);
        assert_eq!(classify_sentence("No, wait--"), SentenceKind::Interruption);
        assert_eq!(classify_sentence("Perhaps\u{2026}"), SentenceKind::TrailingEllipsis);
        assert_eq!(classify_sentence("Who's there?"), SentenceKind::WhQuestion);
    }

    #[test]
    fn yes_no_question_ends_higher_than_declarative() {
        let cfg = SpeechProsodyConfig::default();
        let words = sample_words_statement();
        let decl = plan_speech_phrase("We are going home.", &words, &cfg);
        let yn = plan_speech_phrase("We are going home?", &words, &cfg);
        assert_eq!(decl.sentence_kind, SentenceKind::Declarative);
        assert_eq!(yn.sentence_kind, SentenceKind::YesNoQuestion);

        let end_decl = last_voiced_f0(&decl);
        let end_yn = last_voiced_f0(&yn);
        assert!(
            end_yn > end_decl * 1.15,
            "expected yes/no end F0 ({end_yn:.2}) > decl ({end_decl:.2}) * 1.15"
        );
    }

    #[test]
    fn whisper_unvoiced_and_shout_raises_f0_and_energy() {
        let words = sample_words_statement();
        let neutral = plan_speech_phrase("We are going home.", &words, &SpeechProsodyConfig::default());

        let whisper_cfg = SpeechProsodyConfig {
            whisper: 0.90,
            ..SpeechProsodyConfig::default()
        };
        let whispered = plan_speech_phrase("We are going home.", &words, &whisper_cfg);
        assert!(whispered.events.iter().all(|e| !e.voiced));
        assert!(whispered.events.iter().all(|e| e.f0_start_hz == 0.0 && e.f0_end_hz == 0.0));

        let shout_cfg = SpeechProsodyConfig {
            shout: 1.0,
            ..SpeechProsodyConfig::default()
        };
        let shouted = plan_speech_phrase("We are going home!", &words, &shout_cfg);
        let avg_f0_neutral: f32 = neutral
            .events
            .iter()
            .filter(|e| e.voiced)
            .map(|e| 0.5 * (e.f0_start_hz + e.f0_end_hz))
            .sum::<f32>()
            / neutral.events.iter().filter(|e| e.voiced).count().max(1) as f32;
        let avg_f0_shout: f32 = shouted
            .events
            .iter()
            .filter(|e| e.voiced)
            .map(|e| 0.5 * (e.f0_start_hz + e.f0_end_hz))
            .sum::<f32>()
            / shouted.events.iter().filter(|e| e.voiced).count().max(1) as f32;
        let avg_e_neutral: f32 =
            neutral.events.iter().map(|e| e.energy).sum::<f32>() / neutral.events.len() as f32;
        let avg_e_shout: f32 =
            shouted.events.iter().map(|e| e.energy).sum::<f32>() / shouted.events.len() as f32;

        assert!(avg_f0_shout > avg_f0_neutral * 1.25);
        assert!(avg_e_shout > avg_e_neutral * 1.25);
    }

    #[test]
    fn anti_singing_vowel_duration_guardrail() {
        // Deliberately slow, sad, fatigued config across a long 14-word phrase.
        let cfg = SpeechProsodyConfig {
            speaking_rate: 0.4,
            sadness: 1.0,
            fatigue: 1.0,
            intoxication: 0.8,
            ..SpeechProsodyConfig::default()
        };
        let text = "I really do not think we should stay inside the tavern any longer today.";
        let words: Vec<(String, Vec<String>)> = vec![
            ("I".into(), vec!["AY1".into()]),
            ("really".into(), vec!["R".into(), "IY1".into(), "L".into(), "IY0".into()]),
            ("do".into(), vec!["D".into(), "UW1".into()]),
            ("not".into(), vec!["N".into(), "AA1".into(), "T".into()]),
            ("think".into(), vec!["TH".into(), "IH1".into(), "NG".into(), "K".into()]),
            ("we".into(), vec!["W".into(), "IY1".into()]),
            ("should".into(), vec!["SH".into(), "UH1".into(), "D".into()]),
            ("stay".into(), vec!["S".into(), "T".into(), "EY1".into()]),
            ("inside".into(), vec!["IH0".into(), "N".into(), "S".into(), "AY1".into(), "D".into()]),
            ("the".into(), vec!["DH".into(), "AH0".into()]),
            ("tavern".into(), vec!["T".into(), "AE1".into(), "V".into(), "ER0".into(), "N".into()]),
            ("any".into(), vec!["EH1".into(), "N".into(), "IY0".into()]),
            ("longer".into(), vec!["L".into(), "AO1".into(), "NG".into(), "G".into(), "ER0".into()]),
            ("today".into(), vec!["T".into(), "AH0".into(), "D".into(), "EY1".into()]),
        ];

        let plan = plan_speech_phrase(text, &words, &cfg);
        for ev in &plan.events {
            let clean = strip_stress_digit(&ev.phoneme).to_ascii_lowercase();
            if is_vowel_phoneme(&clean) {
                assert!(
                    ev.duration_s <= 0.241,
                    "vowel {} exceeded declarative cap: {}",
                    ev.phoneme,
                    ev.duration_s
                );
            }
        }
        // Long phrase breath pause inserted (> 11 words).
        assert!(plan.events.iter().any(|e| e.pause_after_s >= 0.17));

        let exclam = plan_speech_phrase("No! Stay back!", &words[..3], &cfg);
        for ev in &exclam.events {
            assert!(ev.duration_s <= 0.301, "vowel/ph exceeded 0.30s: {}", ev.duration_s);
        }
    }

    #[test]
    fn score_curve_timed_and_json_outputs() {
        let words = sample_words_statement();
        let text = "We are going, home.";
        let plan = plan_speech_phrase(text, &words, &SpeechProsodyConfig::default());

        let score = plan.to_phonemes_score();
        assert!(!score.is_empty());
        assert!(score.contains("sil 0.00 0.160"), "expected comma pause in score: {score}");
        // Verify each entry matches `ph <midi> <dur_s>` parseable by flow2.rs.
        for ent in score.split(';') {
            let toks: Vec<&str> = ent.trim().split_whitespace().collect();
            assert_eq!(toks.len(), 3, "bad score entry: '{ent}'");
            assert!(toks[1].parse::<f32>().is_ok());
            assert!(toks[2].parse::<f32>().is_ok_and(|d| d > 0.0));
        }

        let curve = plan.to_f0_curve(100.0);
        assert!(!curve.is_empty());
        assert!(curve.iter().all(|f| f.is_finite() && *f >= 0.0));
        assert!(curve.iter().any(|f| *f > 60.0));

        let timed = plan.to_timed_phonemes();
        assert_eq!(timed.len(), plan.events.len());
        for pair in timed.windows(2) {
            assert!(pair[1].0 >= pair[0].1 - 1e-5);
        }

        let json = plan.to_json();
        assert!(json.starts_with('{') && json.ends_with('}'));
        assert!(json.contains("\"sentence_kind\":\"declarative\""));
        assert!(json.contains("\"events\":["));
    }

    #[test]
    fn emotion_and_nan_sanitization() {
        let words = sample_words_statement();
        let nan_cfg = SpeechProsodyConfig {
            base_f0_hz: f32::NAN,
            pitch_range_st: f32::INFINITY,
            speaking_rate: -5.0,
            whisper: f32::NAN,
            shout: 99.0,
            fatigue: f32::NEG_INFINITY,
            intoxication: 2.0,
            sadness: -1.0,
            anger: f32::NAN,
            joy: 1.5,
            ..SpeechProsodyConfig::default()
        };
        let plan = plan_speech_phrase("We are going home.", &words, &nan_cfg);
        assert!(plan.total_duration_s.is_finite() && plan.total_duration_s > 0.0);
        for ev in &plan.events {
            assert!(ev.duration_s.is_finite() && ev.duration_s > 0.0);
            assert!(ev.f0_start_hz.is_finite() && ev.f0_end_hz.is_finite());
            assert!(ev.energy.is_finite() && (0.0..=1.5).contains(&ev.energy));
        }
    }

    #[test]
    fn all_nonverbals_finite_nonsilent_bounded_clickfree() {
        let kinds = [
            NonVerbalType::Sigh,
            NonVerbalType::Laugh,
            NonVerbalType::Gasp,
            NonVerbalType::Cough,
            NonVerbalType::Pant,
            NonVerbalType::Hum,
            NonVerbalType::Breath,
        ];
        for kind in kinds {
            let pcm = synthesize_nonverbal_pcm(kind, 165.0, 0.85, 48_000, 42);
            assert!(pcm.len() > 8_000, "{kind:?} unexpectedly short: {}", pcm.len());
            assert!(pcm[0].abs() < 0.05, "{kind:?} start click: {}", pcm[0]);
            let last = pcm[pcm.len() - 1];
            assert!(last.abs() < 0.05, "{kind:?} end click: {last}");

            let mut max_abs = 0.0f32;
            let mut energy = 0.0f32;
            for &s in &pcm {
                assert!(s.is_finite(), "{kind:?} emitted non-finite sample");
                assert!(s.abs() <= 1.0, "{kind:?} exceeded [-1,1]: {s}");
                max_abs = max_abs.max(s.abs());
                energy += s * s;
            }
            let rms = (energy / pcm.len() as f32).sqrt();
            assert!(max_abs > 0.05 && rms > 0.005, "{kind:?} too quiet: max={max_abs}, rms={rms}");
        }
    }

    #[test]
    fn determinism_same_seed_bit_identical() {
        let words = sample_words_statement();
        let cfg = SpeechProsodyConfig {
            intoxication: 0.7,
            seed: 0x1234_5678_9ABC_DEF0,
            ..SpeechProsodyConfig::default()
        };
        let p1 = plan_speech_phrase("We are going home.", &words, &cfg);
        let p2 = plan_speech_phrase("We are going home.", &words, &cfg);
        assert_eq!(p1, p2);

        for kind in [
            NonVerbalType::Sigh,
            NonVerbalType::Laugh,
            NonVerbalType::Gasp,
            NonVerbalType::Cough,
            NonVerbalType::Pant,
            NonVerbalType::Hum,
            NonVerbalType::Breath,
        ] {
            let a = synthesize_nonverbal_pcm(kind, 180.0, 0.9, 48_000, 999);
            let b = synthesize_nonverbal_pcm(kind, 180.0, 0.9, 48_000, 999);
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b.iter()) {
                assert_eq!(x.to_bits(), y.to_bits(), "{kind:?} not bit-identical");
            }
        }
    }

    #[test]
    fn intoxication_varies_with_seed_and_zero_intensity_is_silent() {
        let words = sample_words_statement();
        let p1 = plan_speech_phrase(
            "We are going home.",
            &words,
            &SpeechProsodyConfig {
                intoxication: 0.85,
                seed: 1,
                ..SpeechProsodyConfig::default()
            },
        );
        let p2 = plan_speech_phrase(
            "We are going home.",
            &words,
            &SpeechProsodyConfig {
                intoxication: 0.85,
                seed: 2,
                ..SpeechProsodyConfig::default()
            },
        );
        assert_ne!(p1, p2);

        let silent = synthesize_nonverbal_pcm(NonVerbalType::Sigh, 150.0, 0.0, 48_000, 7);
        assert!(silent.iter().all(|&s| s == 0.0));
    }

    fn build_synthetic_voxspk01(hdr: Voxspk01Header) -> Vec<u8> {
        let mut payload = Vec::with_capacity(hdr.expected_payload_bytes().expect("valid hdr"));
        payload.extend_from_slice(VOXSPK01_MAGIC);
        for field in [
            hdr.vocab_size,
            hdr.n_stress,
            hdr.n_sentence_kinds,
            hdr.emotion_dim,
            hdr.speaker_dim,
            hdr.dim,
            hdr.hidden_dim,
            hdr.n_blocks,
            hdr.dw_kernel,
            hdr.n_mels,
        ] {
            payload.extend_from_slice(&field.to_le_bytes());
        }
        let mut seq = 0usize;
        let mut push_vals = |buf: &mut Vec<u8>, n: usize, is_f32: bool| {
            for _ in 0..n {
                if is_f32 {
                    let v = ((seq % 11) as f32 - 5.0) * 0.125;
                    buf.extend_from_slice(&v.to_le_bytes());
                } else {
                    let v = ((seq % 13) as f32 - 6.0) * 0.25;
                    buf.extend_from_slice(&crate::f16::f32_to_f16(v).to_le_bytes());
                }
                seq += 1;
            }
        };

        let vs = hdr.vocab_size as usize;
        let ns = hdr.n_stress as usize;
        let nk = hdr.n_sentence_kinds as usize;
        let em = hdr.emotion_dim as usize;
        let sp = hdr.speaker_dim as usize;
        let d = hdr.dim as usize;
        let h = hdr.hidden_dim as usize;
        let nb = hdr.n_blocks as usize;
        let k = hdr.dw_kernel as usize;
        let nm = hdr.n_mels as usize;

        push_vals(&mut payload, vs * d, false);
        push_vals(&mut payload, ns * d, false);
        push_vals(&mut payload, nk * d, false);
        push_vals(&mut payload, d * em, false);
        push_vals(&mut payload, d, true);
        push_vals(&mut payload, d * sp, false);
        push_vals(&mut payload, d, true);
        push_vals(&mut payload, d, true);
        push_vals(&mut payload, d, true);
        for _ in 0..nb {
            push_vals(&mut payload, d * k, false);
            push_vals(&mut payload, d, true);
            push_vals(&mut payload, d, true);
            push_vals(&mut payload, d, true);
            push_vals(&mut payload, h * d, false);
            push_vals(&mut payload, h, true);
            push_vals(&mut payload, d * h, false);
            push_vals(&mut payload, d, true);
            push_vals(&mut payload, d, true);
        }
        push_vals(&mut payload, d, true);
        push_vals(&mut payload, d, true);
        push_vals(&mut payload, 4 * d, false);
        push_vals(&mut payload, 4, true);
        push_vals(&mut payload, nm * d, false);
        push_vals(&mut payload, nm, true);

        let digest = osing_sha256(&payload);
        payload.extend_from_slice(&digest);
        payload
    }

    #[test]
    fn voxspk01_roundtrip_and_tamper_rejection() {
        let hdr = Voxspk01Header {
            vocab_size: 6,
            n_stress: 2,
            n_sentence_kinds: 3,
            emotion_dim: 2,
            speaker_dim: 4,
            dim: 4,
            hidden_dim: 8,
            n_blocks: 2,
            dw_kernel: 3,
            n_mels: 4,
        };
        let bytes = build_synthetic_voxspk01(hdr);
        assert_eq!(bytes.len(), hdr.expected_file_bytes().expect("file bytes"));

        let model = Voxspk01ModelFile::from_bytes(&bytes).expect("valid VOXSPK01 decode");
        assert_eq!(model.header, hdr);
        assert_eq!(model.tensor_count(), 15 + 9 * 2);
        assert_eq!(model.header.receptive_field_frames(), 1 + 2 * 1 + 2 * 2);
        assert_eq!(
            model.tensor_shape("phoneme_emb.weight"),
            Some(&[6, 4][..])
        );
        assert_eq!(
            model.tensor_shape("blocks.1.dwconv.weight"),
            Some(&[4, 1, 3][..])
        );
        assert_eq!(model.tensor_shape("mel_head.weight"), Some(&[4, 4][..]));
        assert_eq!(model.tensor_shape("mel_head.bias"), Some(&[4][..]));
        assert_eq!(
            model.tensor_f32("phoneme_emb.weight").expect("phoneme_emb")[0],
            -1.5
        );
        let meta = model.metadata_json();
        assert!(meta.contains("\"format\":\"VOXSPK01\""));
        assert!(meta.contains("\"tensor_count\":33"));

        // Bit-flip payload tamper rejected
        let mut tampered = bytes.clone();
        tampered[VOXSPK01_HEADER_BYTES + 6] ^= 0x08;
        assert!(Voxspk01ModelFile::from_bytes(&tampered).is_err());

        // Bit-flip SHA-256 footer rejected
        let mut bad_footer = bytes.clone();
        let last = bad_footer.len() - 1;
        bad_footer[last] ^= 0x40;
        assert!(Voxspk01ModelFile::from_bytes(&bad_footer).is_err());

        // Truncated rejected
        assert!(Voxspk01ModelFile::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        assert!(Voxspk01ModelFile::from_bytes(&bytes[..24]).is_err());

        // Bad magic rejected (even with valid recomputed SHA-256)
        let mut bad_magic = bytes.clone();
        bad_magic[0..8].copy_from_slice(b"BADMAGIC");
        let end = bad_magic.len() - VOXSPK01_SHA256_BYTES;
        let h = osing_sha256(&bad_magic[..end]);
        bad_magic[end..].copy_from_slice(&h);
        assert!(Voxspk01ModelFile::from_bytes(&bad_magic).is_err());

        // Zero dim rejected (even with valid recomputed SHA-256)
        let mut zero_dim = bytes.clone();
        zero_dim[8..12].copy_from_slice(&0u32.to_le_bytes());
        let h = osing_sha256(&zero_dim[..end]);
        zero_dim[end..].copy_from_slice(&h);
        assert!(Voxspk01ModelFile::from_bytes(&zero_dim).is_err());

        // NaN f32 bias rejected even with valid recomputed SHA-256
        let mut nan_buf = bytes.clone();
        let bias_off = end - 4;
        nan_buf[bias_off..bias_off + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        let h = osing_sha256(&nan_buf[..end]);
        nan_buf[end..].copy_from_slice(&h);
        assert!(Voxspk01ModelFile::from_bytes(&nan_buf).is_err());
    }

    #[test]
    fn voxspk01_infer_phrase_strict_causality_and_bounds() {
        let hdr = Voxspk01Header {
            vocab_size: 42,
            n_stress: 4,
            n_sentence_kinds: 6,
            emotion_dim: 8,
            speaker_dim: 256,
            dim: 8,
            hidden_dim: 16,
            n_blocks: 6,
            dw_kernel: 7,
            n_mels: 8,
        };
        let bytes = build_synthetic_voxspk01(hdr);
        let model = Voxspk01ModelFile::from_bytes(&bytes).expect("valid VOXSPK01 decode");

        let ph_a: Vec<u32> = (0..18).map(|i| (i * 5 + 3) % 42).collect();
        let st_a: Vec<u32> = (0..18).map(|i| i % 4).collect();
        let mut ph_b = ph_a.clone();
        let mut st_b = st_a.clone();
        let t0 = 9usize;
        // Perturb EVERY future token t > t0.
        for t in (t0 + 1)..ph_b.len() {
            ph_b[t] = (ph_b[t] + 17) % 42;
            st_b[t] = (st_b[t] + 2) % 4;
        }
        let emotion = [0.5_f32, -0.2, 0.1, 0.8, 0.0, -0.4, 0.3, 0.2];
        let mut speaker = [0.0_f32; 256];
        for (i, s) in speaker.iter_mut().enumerate() {
            *s = (i as f32 * 0.13).sin();
        }

        let out_a1 = model
            .infer_phrase(&ph_a, &st_a, 2, &emotion, &speaker)
            .expect("infer_phrase a1");
        let out_a2 = model
            .infer_phrase(&ph_a, &st_a, 2, &emotion, &speaker)
            .expect("infer_phrase a2");
        let out_b = model
            .infer_phrase(&ph_b, &st_b, 2, &emotion, &speaker)
            .expect("infer_phrase b");

        // Determinism and exact shapes.
        assert_eq!(out_a1, out_a2);
        assert_eq!(out_a1.n_frames, 18);
        assert_eq!(out_a1.dur_log.len(), 18);
        assert_eq!(out_a1.log_f0.len(), 18);
        assert_eq!(out_a1.vuv_logit.len(), 18);
        assert_eq!(out_a1.energy.len(), 18);
        assert_eq!(out_a1.mel.len(), 8 * 18);

        // All outputs finite.
        assert!(out_a1.dur_log.iter().all(|v| v.is_finite()));
        assert!(out_a1.log_f0.iter().all(|v| v.is_finite()));
        assert!(out_a1.vuv_logit.iter().all(|v| v.is_finite()));
        assert!(out_a1.energy.iter().all(|v| v.is_finite()));
        assert!(out_a1.mel.iter().all(|v| v.is_finite()));

        // Strict Causality: EXACT 0.0 diff across ALL 5 heads for 0..=t0!
        for t in 0..=t0 {
            assert_eq!(out_a1.dur_log[t] - out_b.dur_log[t], 0.0);
            assert_eq!(out_a1.log_f0[t] - out_b.log_f0[t], 0.0);
            assert_eq!(out_a1.vuv_logit[t] - out_b.vuv_logit[t], 0.0);
            assert_eq!(out_a1.energy[t] - out_b.energy[t], 0.0);
            for m in 0..8 {
                let idx = m * out_a1.n_frames + t;
                assert_eq!(
                    out_a1.mel[idx] - out_b.mel[idx],
                    0.0,
                    "mel causality violation at bin {m}, frame {t}"
                );
            }
        }
        // Future tokens t > t0 DO change outputs.
        let mut future_diff = 0.0_f32;
        for t in (t0 + 1)..out_a1.n_frames {
            future_diff = future_diff.max((out_a1.log_f0[t] - out_b.log_f0[t]).abs());
            future_diff = future_diff.max((out_a1.mel[t] - out_b.mel[t]).abs());
        }
        assert!(future_diff > 1e-5, "expected perturbed future frames to differ");

        // Bounds & input validation guards.
        assert!(model.infer_phrase(&[], &[], 0, &emotion, &speaker).is_err());
        assert!(model.infer_phrase(&ph_a, &st_a[..4], 0, &emotion, &speaker).is_err());
        assert!(model.infer_phrase(&ph_a, &st_a, 6, &emotion, &speaker).is_err());
        let mut bad_ph = ph_a.clone();
        bad_ph[0] = 42;
        assert!(model.infer_phrase(&bad_ph, &st_a, 0, &emotion, &speaker).is_err());
        let mut bad_st = st_a.clone();
        bad_st[0] = 4;
        assert!(model.infer_phrase(&ph_a, &bad_st, 0, &emotion, &speaker).is_err());
        let mut bad_em = emotion;
        bad_em[3] = f32::NAN;
        assert!(model.infer_phrase(&ph_a, &st_a, 0, &bad_em, &speaker).is_err());
        let mut bad_sp = speaker;
        bad_sp[100] = f32::INFINITY;
        assert!(model.infer_phrase(&ph_a, &st_a, 0, &emotion, &bad_sp).is_err());
    }
}
