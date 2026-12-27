//! Procedural Character Melody Composer for Ursula.
//!
//! Deterministic, zero-dependency, sub-millisecond melody generator that turns
//! plain sung lyric lines (`♪ ... ♪`) into singable, stress-aligned,
//! vocal-range-locked melodies plus Ursula `flow2.rs::parse_phonemes_score`
//! strings. Two NPCs sharing the same seed (e.g., via [`fnv1a_seed`]) produce
//! bit-identical tavern ballads across saves and restarts.

use std::fmt::Write as _;

/// Supported musical scales for procedural melody composition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MusicalScale {
    Major,
    Minor,
    Dorian,
    Pentatonic,
    Phrygian,
    Mixolydian,
    Blues,
}

impl MusicalScale {
    /// Semitone offsets within one octave (`0..12`).
    pub fn intervals(self) -> &'static [i32] {
        match self {
            MusicalScale::Major => &[0, 2, 4, 5, 7, 9, 11],
            MusicalScale::Minor => &[0, 2, 3, 5, 7, 8, 10],
            MusicalScale::Dorian => &[0, 2, 3, 5, 7, 9, 10],
            MusicalScale::Pentatonic => &[0, 2, 4, 7, 9],
            MusicalScale::Phrygian => &[0, 1, 3, 5, 7, 8, 10],
            MusicalScale::Mixolydian => &[0, 2, 4, 5, 7, 9, 10],
            MusicalScale::Blues => &[0, 3, 5, 6, 7, 10],
        }
    }

    /// Canonical lowercase scale name.
    pub fn as_str(self) -> &'static str {
        match self {
            MusicalScale::Major => "major",
            MusicalScale::Minor => "minor",
            MusicalScale::Dorian => "dorian",
            MusicalScale::Pentatonic => "pentatonic",
            MusicalScale::Phrygian => "phrygian",
            MusicalScale::Mixolydian => "mixolydian",
            MusicalScale::Blues => "blues",
        }
    }

    /// Parse a scale name (case-insensitive, trimmed).
    pub fn from_name(name: &str) -> Option<Self> {
        let normalized = name.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "major" | "ionian" => Some(MusicalScale::Major),
            "minor" | "aeolian" | "natural_minor" | "natural-minor" => Some(MusicalScale::Minor),
            "dorian" => Some(MusicalScale::Dorian),
            "pentatonic" | "pent" | "major_pentatonic" | "major-pentatonic" => {
                Some(MusicalScale::Pentatonic)
            }
            "phrygian" => Some(MusicalScale::Phrygian),
            "mixolydian" | "mixo" => Some(MusicalScale::Mixolydian),
            "blues" => Some(MusicalScale::Blues),
            _ => None,
        }
    }

    /// Map a lyric/scene mood to its default musical scale.
    pub fn from_mood(mood: &str) -> Self {
        let normalized = mood.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "tavern" => MusicalScale::Dorian,
            "lullaby" => MusicalScale::Pentatonic,
            "lament" => MusicalScale::Minor,
            "shanty" => MusicalScale::Major,
            "dirge" => MusicalScale::Phrygian,
            "march" => MusicalScale::Mixolydian,
            "rogue" => MusicalScale::Blues,
            _ => MusicalScale::Dorian,
        }
    }
}

/// Comfortable singing tessitura and tonal center in MIDI semitones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VocalRange {
    pub low_midi: i32,
    pub high_midi: i32,
    pub root_midi: i32,
}

impl VocalRange {
    /// Bass vocal range (E2–D4, tonic C3).
    pub const fn bass() -> Self {
        Self {
            low_midi: 40,
            high_midi: 62,
            root_midi: 48,
        }
    }

    /// Baritone vocal range (A2–G4, tonic E3).
    pub const fn baritone() -> Self {
        Self {
            low_midi: 45,
            high_midi: 67,
            root_midi: 52,
        }
    }

    /// Tenor vocal range (C3–C5, tonic A3).
    pub const fn tenor() -> Self {
        Self {
            low_midi: 48,
            high_midi: 72,
            root_midi: 57,
        }
    }

    /// Alto vocal range (F3–E5, tonic C4).
    pub const fn alto() -> Self {
        Self {
            low_midi: 53,
            high_midi: 76,
            root_midi: 60,
        }
    }

    /// Mezzo-soprano vocal range (A3–G5, tonic E4).
    pub const fn mezzo() -> Self {
        Self {
            low_midi: 57,
            high_midi: 79,
            root_midi: 64,
        }
    }

    /// Soprano vocal range (C4–C6, tonic G4).
    pub const fn soprano() -> Self {
        Self {
            low_midi: 60,
            high_midi: 84,
            root_midi: 67,
        }
    }

    /// Derive a comfortable singing range from a speaker's median pitch (Hz).
    ///
    /// Invalid (`NaN`, infinite, non-positive) inputs safely fall back to
    /// [`VocalRange::baritone`].
    pub fn from_median_f0_hz(f0_hz: f32) -> Self {
        if !f0_hz.is_finite() || f0_hz <= 0.0 {
            return Self::baritone();
        }
        let midi_f = 69.0 + 12.0 * (f0_hz / 440.0).log2();
        if !midi_f.is_finite() {
            return Self::baritone();
        }
        let center = midi_f.round() as i32;
        let center = center.clamp(36, 84);
        let low_midi = (center - 7).clamp(24, 90);
        let high_midi = (center + 11).clamp(low_midi + 1, 96);
        let root_midi = (center - 2).clamp(low_midi, high_midi);
        Self {
            low_midi,
            high_midi,
            root_midi,
        }
    }

    /// Return a sanitized copy with `24 <= low_midi <= root_midi <= high_midi <= 96`.
    fn sanitized(self) -> Self {
        let low = self.low_midi.min(self.high_midi).clamp(24, 96);
        let high = self.low_midi.max(self.high_midi).clamp(24, 96);
        let root = self.root_midi.clamp(low, high);
        Self {
            low_midi: low,
            high_midi: high,
            root_midi: root,
        }
    }
}

/// Single syllable note in a composed melody.
#[derive(Clone, Debug, PartialEq)]
pub struct ComposedNote {
    pub lyric: String,
    pub phonemes: Vec<String>,
    pub midi: i32,
    pub duration_s: f32,
    pub stress: bool,
    pub vibrato: f32,
}

/// Parameters controlling melody composition for a single sung line.
#[derive(Clone, Debug, PartialEq)]
pub struct MelodyRequest<'a> {
    pub text: &'a str,
    pub mood: &'a str,
    pub scale_override: Option<&'a str>,
    pub bpm: f32,
    pub range: VocalRange,
    pub authored_midi: &'a [i32],
    pub seed: u64,
}

/// Fully realized melody ready for synthesis or serialization.
#[derive(Clone, Debug, PartialEq)]
pub struct ComposedMelody {
    pub scale: MusicalScale,
    pub root_midi: i32,
    pub bpm: f32,
    pub seed: u64,
    pub notes: Vec<ComposedNote>,
}

impl ComposedMelody {
    /// Total duration of all notes in seconds.
    pub fn total_duration_s(&self) -> f32 {
        self.notes.iter().map(|n| n.duration_s).sum()
    }

    /// Serialize to Ursula `flow2.rs::parse_phonemes_score` format:
    /// `"ph1 ph2 midi dur_s; ..."` (e.g., `"ow 62 0.420; dh ah 64 0.240"`).
    pub fn to_phonemes_score(&self) -> String {
        let mut out = String::with_capacity(self.notes.len().saturating_mul(20));
        for (idx, note) in self.notes.iter().enumerate() {
            if idx > 0 {
                out.push_str("; ");
            }
            let mut wrote_ph = false;
            for ph in &note.phonemes {
                let clean = sanitize_phoneme_token(ph);
                if !clean.is_empty() {
                    if wrote_ph {
                        out.push(' ');
                    }
                    out.push_str(&clean);
                    wrote_ph = true;
                }
            }
            if !wrote_ph {
                out.push_str("ax");
            }
            let _ = write!(out, " {} {:.3}", note.midi, note.duration_s);
        }
        out
    }

    /// Serialize a compact JSON summary suitable for telemetry, logs, or tools.
    pub fn to_summary_json(&self) -> String {
        let mut out = String::with_capacity(128 + self.notes.len().saturating_mul(64));
        let _ = write!(
            out,
            "{{\"scale\":\"{}\",\"root_midi\":{},\"bpm\":{:.2},\"seed\":{},\"note_count\":{},\"total_duration_s\":{:.3},\"notes\":[",
            self.scale.as_str(),
            self.root_midi,
            self.bpm,
            self.seed,
            self.notes.len(),
            self.total_duration_s()
        );
        for (idx, note) in self.notes.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"lyric\":\"");
            push_json_escaped(&mut out, &note.lyric);
            out.push_str("\",\"phonemes\":[");
            for (p_idx, ph) in note.phonemes.iter().enumerate() {
                if p_idx > 0 {
                    out.push(',');
                }
                out.push('"');
                push_json_escaped(&mut out, ph);
                out.push('"');
            }
            let _ = write!(
                out,
                "],\"midi\":{},\"duration_s\":{:.3},\"stress\":{},\"vibrato\":{:.3}}}",
                note.midi, note.duration_s, note.stress, note.vibrato
            );
        }
        out.push_str("]}");
        out
    }
}

/// Compute a deterministic 64-bit FNV-1a ballad seed from an NPC ID and phrase.
///
/// ASCII case and surrounding whitespace are normalized so minor casing
/// differences produce the same remembered melody across saves and restarts.
pub fn fnv1a_seed(npc_id: &str, phrase: &str) -> u64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    let mut hash = FNV_OFFSET_BASIS;
    for b in npc_id.trim().bytes() {
        hash ^= u64::from(b.to_ascii_lowercase());
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash ^= 0xff;
    hash = hash.wrapping_mul(FNV_PRIME);
    for b in phrase.trim().bytes() {
        hash ^= u64::from(b.to_ascii_lowercase());
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// SplitMix64 deterministic PRNG (zero allocation, full 64-bit period).
#[derive(Clone, Copy, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0.0, 1.0)`.
    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32))
    }

    /// Uniform integer in `[lo, hi]` (inclusive). Returns `lo` if `hi <= lo`.
    #[inline]
    fn range_usize(&mut self, lo: usize, hi: usize) -> usize {
        if hi <= lo {
            return lo;
        }
        let span = (hi - lo + 1) as u64;
        lo + (self.next_u64() % span) as usize
    }
}

/// Fold a MIDI pitch by octaves into `[low, high]`, clamping if the span is < 12.
#[inline]
pub fn fold_into_range(mut midi: i32, low: i32, high: i32) -> i32 {
    let lo = low.min(high);
    let hi = low.max(high);
    while midi < lo {
        midi += 12;
    }
    while midi > hi {
        midi -= 12;
    }
    midi.clamp(lo, hi)
}

/// Heuristic fallback syllable splitter for English words.
///
/// Returns `(syllable_text, is_stressed)` pairs. Punctuation-only tokens yield
/// an empty `Vec`.
pub fn estimate_word_syllables(word: &str) -> Vec<(String, bool)> {
    let cleaned: String = word
        .chars()
        .filter(|c| c.is_ascii_alphabetic() || *c == '\'')
        .collect();
    let trimmed = cleaned.trim_matches('\'');
    if trimmed.is_empty() {
        return Vec::new();
    }

    let lower = trimmed.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let n = bytes.len();

    // Locate vowel-cluster nuclei.
    let mut nuclei: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < n {
        if is_vowel_byte(bytes[i], i, n) {
            let start = i;
            while i < n && is_vowel_byte(bytes[i], i, n) {
                i += 1;
            }
            nuclei.push((start, i));
        } else {
            i += 1;
        }
    }

    // Handle silent trailing 'e' (keep consonant-'le' endings like "table", "bottle").
    if nuclei.len() > 1 {
        if let Some(&(s, e)) = nuclei.last() {
            let is_single_final_e = e == n && s + 1 == n && bytes[s] == b'e';
            let is_consonant_le =
                n >= 3 && bytes[n - 2] == b'l' && bytes[n - 1] == b'e' && !is_vowel_byte(bytes[n - 3], n - 3, n);
            if is_single_final_e && !is_consonant_le {
                nuclei.pop();
            }
        }
    }

    // Guarantee at least one syllable for words with letters (e.g., "hm", "nth").
    if nuclei.is_empty() {
        let stressed = !is_unstressed_function_word(&lower);
        return vec![(trimmed.to_string(), stressed)];
    }

    if nuclei.len() == 1 {
        let stressed = !is_unstressed_function_word(&lower);
        return vec![(trimmed.to_string(), stressed)];
    }

    // Compute split boundaries between consecutive nuclei.
    let mut splits: Vec<usize> = Vec::with_capacity(nuclei.len() - 1);
    for w in nuclei.windows(2) {
        let prev_end = w[0].1;
        let next_start = w[1].0;
        let gap = next_start.saturating_sub(prev_end);
        let split = if gap <= 1 {
            // VCV -> V | CV (single onset consonant attaches to next syllable)
            prev_end
        } else if gap == 2 {
            // VCCV -> VC | CV
            prev_end + 1
        } else {
            // Keep consonant cluster split near the middle.
            prev_end + gap / 2
        };
        splits.push(split);
    }

    let mut out = Vec::with_capacity(nuclei.len());
    let mut start = 0;
    for (idx, &end) in splits.iter().enumerate() {
        let chunk = &trimmed[start..end];
        let stressed = idx % 2 == 0 && idx + 1 < nuclei.len();
        out.push((chunk.to_string(), stressed));
        start = end;
    }
    let last_chunk = &trimmed[start..];
    if !last_chunk.is_empty() {
        out.push((last_chunk.to_string(), false));
    }

    // Ensure multi-syllable words always carry at least one stressed syllable.
    if !out.iter().any(|(_, s)| *s) {
        if let Some(first) = out.first_mut() {
            first.1 = true;
        }
    }
    out
}

/// Compose a deterministic, singable, range-locked melody for a lyric line.
///
/// When `syllable_words` is non-empty, each inner slice supplies `(phonemes, is_stressed)`
/// syllables for one word (e.g., straight from `g2p::word_to_syllables`). When empty,
/// `req.text` is auto-segmented using [`estimate_word_syllables`] with valid Ursula
/// 42-phoneme fallback tokens.
pub fn compose_melody(
    req: &MelodyRequest<'_>,
    syllable_words: &[Vec<(Vec<String>, bool)>],
) -> ComposedMelody {
    let scale = req
        .scale_override
        .and_then(MusicalScale::from_name)
        .unwrap_or_else(|| MusicalScale::from_mood(req.mood));
    let range = req.range.sanitized();
    let bpm = if req.bpm.is_finite() && req.bpm > 0.0 {
        req.bpm.clamp(40.0, 220.0)
    } else {
        100.0
    };

    let raw_syllables = collect_syllables(req.text, syllable_words);
    if raw_syllables.is_empty() {
        return ComposedMelody {
            scale,
            root_midi: range.root_midi,
            bpm,
            seed: req.seed,
            notes: Vec::new(),
        };
    }

    let n = raw_syllables.len();
    let mut rng = SplitMix64::new(req.seed);

    let midi_notes: Vec<i32> = if !req.authored_midi.is_empty() {
        (0..n)
            .map(|i| req.authored_midi[i % req.authored_midi.len()].clamp(24, 96))
            .collect()
    } else {
        let ladder = build_scale_ladder(range, scale);
        compose_arch_contour(n, &raw_syllables, &ladder, range.root_midi, &mut rng)
    };

    let beat_s = 60.0 / bpm;
    let base_dur_s = beat_s * 0.5;
    let climax_idx = if n <= 2 {
        0
    } else {
        ((n as f32) * (0.55 + 0.15 * rng.next_f32())).round() as usize
    }
    .min(n - 1);

    let mut notes = Vec::with_capacity(n);
    for (idx, ((lyric, phonemes, stress), midi)) in
        raw_syllables.into_iter().zip(midi_notes.into_iter()).enumerate()
    {
        let is_final = idx + 1 == n;
        let mult = if is_final {
            // Phrase-final cadence hold (1.8x–2.4x).
            1.80 + 0.60 * rng.next_f32()
        } else if stress {
            // Strong-beat stretch (1.3x–1.6x), subtly emphasized at climax.
            let m = 1.30 + 0.30 * rng.next_f32();
            if idx == climax_idx {
                m + 0.10
            } else {
                m
            }
        } else if idx + 2 == n {
            // Gentle pre-cadence ritardando.
            1.05 + 0.20 * rng.next_f32()
        } else {
            // Light unstressed passing syllable.
            0.78 + 0.27 * rng.next_f32()
        };

        let duration_s = (base_dur_s * mult).clamp(0.10, 2.40);
        let vibrato = if duration_s >= 0.42 {
            let sustain_norm = ((duration_s - 0.42) / 1.20).clamp(0.0, 1.0);
            let final_boost = if is_final { 0.18 } else { 0.0 };
            (0.32 + 0.50 * sustain_norm + final_boost).clamp(0.0, 1.0)
        } else {
            0.0
        };

        notes.push(ComposedNote {
            lyric,
            phonemes,
            midi,
            duration_s,
            stress,
            vibrato,
        });
    }

    ComposedMelody {
        scale,
        root_midi: range.root_midi,
        bpm,
        seed: req.seed,
        notes,
    }
}

/// Build the sorted list of every valid scale MIDI pitch inside `[range.low_midi, range.high_midi]`.
fn build_scale_ladder(range: VocalRange, scale: MusicalScale) -> Vec<i32> {
    let intervals = scale.intervals();
    let mut ladder = Vec::new();
    for midi in range.low_midi..=range.high_midi {
        let rel = (midi - range.root_midi).rem_euclid(12);
        if intervals.contains(&rel) {
            ladder.push(midi);
        }
    }
    if ladder.is_empty() {
        ladder.push(range.root_midi.clamp(range.low_midi, range.high_midi));
    }
    ladder
}

/// Generate a musically arched vocal contour over `ladder`.
///
/// Shape:
/// - Opens near tonic, third, or fifth.
/// - Rises smoothly toward a climax around 55–70% of the phrase.
/// - Uses ~70% stepwise motion (`±1..2` degrees), occasional leaps (`±3..4`) on
///   stressed syllables, and rare repeated notes.
/// - Resolves to tonic (or occasionally fifth) at the final cadence.
fn compose_arch_contour(
    n: usize,
    syllables: &[(String, Vec<String>, bool)],
    ladder: &[i32],
    root_midi: i32,
    rng: &mut SplitMix64,
) -> Vec<i32> {
    let len = ladder.len();
    if len == 1 {
        return vec![ladder[0]; n];
    }
    let max_idx = len - 1;

    // Anchor closest to tonic in the scale ladder.
    let tonic_idx = ladder
        .iter()
        .enumerate()
        .min_by_key(|(_, &m)| {
            let pc_dist = (m - root_midi).rem_euclid(12);
            let is_tonic = if pc_dist == 0 { 0 } else { 1 };
            (is_tonic, (m - root_midi).abs())
        })
        .map(|(i, _)| i)
        .unwrap_or(0);

    // Fifth above tonic (approx +7 semitones) if available inside the ladder.
    let fifth_idx = ladder
        .iter()
        .enumerate()
        .min_by_key(|(_, &m)| (m - (ladder[tonic_idx] + 7)).abs())
        .map(|(i, _)| i)
        .unwrap_or(tonic_idx);

    let start_offsets = [0usize, 2, 4];
    let start_choice = start_offsets[rng.range_usize(0, start_offsets.len() - 1)];
    let start_idx = (tonic_idx + start_choice).min(max_idx);

    // Arch peak sits 3..=6 scale degrees above tonic (within the available range).
    let peak_lift = rng.range_usize(3, 6).min(max_idx);
    let peak_idx = (tonic_idx + peak_lift)
        .min(max_idx)
        .max(start_idx.saturating_add(1).min(max_idx));

    // Resolve strongly to tonic (~80%) or dominant/fifth (~20%).
    let cadence_idx = if rng.next_f32() < 0.80 {
        tonic_idx
    } else {
        fifth_idx
    };

    let climax_t = 0.55 + 0.15 * rng.next_f32();
    let mut out = Vec::with_capacity(n);
    let mut curr_idx = start_idx;
    let mut repeat_run = 0u32;

    for (i, (_, _, stressed)) in syllables.iter().enumerate() {
        if i == 0 {
            curr_idx = start_idx;
            out.push(ladder[curr_idx]);
            continue;
        }
        if i + 1 == n {
            // Final cadence resolves home (or close neighbor if the ladder is tiny).
            curr_idx = cadence_idx;
            out.push(ladder[curr_idx]);
            continue;
        }

        let t = i as f32 / (n.saturating_sub(1).max(1) as f32);
        let target_f = if t <= climax_t {
            let u = (t / climax_t).clamp(0.0, 1.0);
            let smooth = u * (2.0 - u); // gentle ease-out rise
            start_idx as f32 + (peak_idx as f32 - start_idx as f32) * smooth
        } else {
            let u = ((t - climax_t) / (1.0 - climax_t).max(0.01)).clamp(0.0, 1.0);
            let smooth = u * u * (3.0 - 2.0 * u); // smoothstep descent to cadence
            peak_idx as f32 + (cadence_idx as f32 - peak_idx as f32) * smooth
        };

        let delta_to_target = target_f - curr_idx as f32;
        let dir: i32 = if delta_to_target > 0.35 {
            1
        } else if delta_to_target < -0.35 {
            -1
        } else if rng.next_f32() < 0.5 {
            1
        } else {
            -1
        };

        let roll = rng.next_f32();
        let step: i32 = if roll < 0.70 {
            // Stepwise motion (~70%): ±1 or ±2 scale degrees, biased toward arch target.
            let mag = if rng.next_f32() < 0.72 { 1 } else { 2 };
            let sign = if rng.next_f32() < 0.78 { dir } else { -dir };
            sign * mag
        } else if roll < 0.90 {
            // Tasteful leap (~20%): ±3..4 on stressed syllables, gentle step on unstressed.
            if *stressed {
                let mag = if rng.next_f32() < 0.65 { 3 } else { 4 };
                dir * mag
            } else {
                dir
            }
        } else if repeat_run < 1 {
            // Occasional repeated note for natural folk delivery.
            0
        } else {
            dir
        };

        let next_idx = (curr_idx as i32 + step).clamp(0, max_idx as i32) as usize;
        if next_idx == curr_idx {
            repeat_run += 1;
        } else {
            repeat_run = 0;
        }
        curr_idx = next_idx;
        out.push(ladder[curr_idx]);
    }

    out
}

/// Flatten input syllables (or auto-segment `text`) into `(lyric, phonemes, stressed)`.
fn collect_syllables(
    text: &str,
    syllable_words: &[Vec<(Vec<String>, bool)>],
) -> Vec<(String, Vec<String>, bool)> {
    let words: Vec<&str> = text
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '\''))
        .filter(|w| !w.is_empty())
        .collect();

    if !syllable_words.is_empty() {
        let mut out = Vec::new();
        for (w_idx, syls) in syllable_words.iter().enumerate() {
            let word_text = words.get(w_idx).copied().unwrap_or("");
            let est_syls = if !word_text.is_empty() && syls.len() > 1 {
                estimate_word_syllables(word_text)
            } else {
                Vec::new()
            };

            for (s_idx, (phs, stress)) in syls.iter().enumerate() {
                let mut clean_phs: Vec<String> = phs
                    .iter()
                    .map(|p| sanitize_phoneme_token(p))
                    .filter(|p| !p.is_empty())
                    .collect();
                let lyric = if let Some((chunk, _)) = est_syls.get(s_idx) {
                    chunk.clone()
                } else if !word_text.is_empty() {
                    word_text.to_string()
                } else {
                    clean_phs.join("-")
                };
                if clean_phs.is_empty() {
                    clean_phs = syllable_to_fallback_phonemes(&lyric);
                }
                out.push((lyric, clean_phs, *stress));
            }
        }
        return out;
    }

    let mut out = Vec::new();
    for word in words {
        for (syl, stress) in estimate_word_syllables(word) {
            let phs = syllable_to_fallback_phonemes(&syl);
            out.push((syl, phs, stress));
        }
    }
    out
}

/// Convert an arbitrary syllable string into valid Ursula 42-phoneme tokens.
///
/// Guarantees at least one vowel phoneme from `g2p::PHONEMES` so every entry
/// emitted by [`ComposedMelody::to_phonemes_score`] parses cleanly.
fn syllable_to_fallback_phonemes(syl: &str) -> Vec<String> {
    let lower = syl.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut phs = Vec::with_capacity(4);
    let mut i = 0;

    while i < bytes.len() {
        // Common English digraphs first.
        if i + 1 < bytes.len() {
            let pair = (bytes[i], bytes[i + 1]);
            let digraph = match pair {
                (b's', b'h') => Some("sh"),
                (b'c', b'h') => Some("ch"),
                (b't', b'h') => Some("th"),
                (b'n', b'g') => Some("ng"),
                (b'p', b'h') => Some("f"),
                (b'o', b'w') | (b'o', b'u') => Some("ow"),
                (b'e', b'e') | (b'e', b'a') => Some("iy"),
                (b'o', b'o') => Some("uw"),
                (b'a', b'i') | (b'a', b'y') | (b'e', b'y') => Some("ey"),
                (b'o', b'i') | (b'o', b'y') => Some("oy"),
                (b'a', b'u') | (b'a', b'w') => Some("ao"),
                _ => None,
            };
            if let Some(tok) = digraph {
                phs.push(tok.to_string());
                i += 2;
                continue;
            }
        }

        let single = match bytes[i] {
            b'a' => Some("ah"),
            b'e' => Some("eh"),
            b'i' => Some("ih"),
            b'o' => Some("ow"),
            b'u' => Some("uh"),
            b'y' => Some(if i == 0 { "y" } else { "iy" }),
            b'b' => Some("b"),
            b'c' | b'k' | b'q' => Some("k"),
            b'd' => Some("d"),
            b'f' => Some("f"),
            b'g' => Some("g"),
            b'h' => Some("hh"),
            b'j' => Some("jh"),
            b'l' => Some("l"),
            b'm' => Some("m"),
            b'n' => Some("n"),
            b'p' => Some("p"),
            b'r' => Some("r"),
            b's' => Some("s"),
            b't' => Some("t"),
            b'v' => Some("v"),
            b'w' => Some("w"),
            b'x' => {
                phs.push("k".to_string());
                Some("s")
            }
            b'z' => Some("z"),
            _ => None,
        };
        if let Some(tok) = single {
            // Avoid adjacent duplicate consonants like "ll" or "tt".
            if phs.last().map(String::as_str) != Some(tok) {
                phs.push(tok.to_string());
            }
        }
        i += 1;
    }

    if phs.is_empty() {
        phs.push("ax".to_string());
    }
    phs
}

fn sanitize_phoneme_token(ph: &str) -> String {
    ph.trim()
        .trim_end_matches(|c: char| c.is_ascii_digit())
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphabetic() || *c == '_')
        .collect()
}

#[inline]
fn is_vowel_byte(b: u8, idx: usize, len: usize) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u') || (b == b'y' && idx > 0 && idx < len)
}

fn is_unstressed_function_word(lower: &str) -> bool {
    matches!(
        lower,
        "a" | "an"
            | "the"
            | "of"
            | "to"
            | "in"
            | "on"
            | "at"
            | "for"
            | "by"
            | "and"
            | "or"
            | "but"
            | "is"
            | "as"
            | "it"
            | "my"
            | "me"
            | "we"
            | "be"
            | "so"
            | "no"
            | "up"
            | "with"
            | "from"
            | "that"
    )
}

fn push_json_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    const VALID_URSULA_PHONEMES: &[&str] = &[
        "sil", "br", "aa", "ae", "ah", "ao", "aw", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy",
        "uh", "uw", "ax", "b", "ch", "d", "dh", "f", "g", "hh", "jh", "k", "l", "m", "n", "ng",
        "p", "r", "s", "sh", "t", "th", "v", "w", "y", "z", "zh",
    ];

    #[test]
    fn scale_mood_and_name_mapping() {
        assert_eq!(MusicalScale::from_mood("tavern"), MusicalScale::Dorian);
        assert_eq!(MusicalScale::from_mood("lullaby"), MusicalScale::Pentatonic);
        assert_eq!(MusicalScale::from_mood("lament"), MusicalScale::Minor);
        assert_eq!(MusicalScale::from_mood("shanty"), MusicalScale::Major);
        assert_eq!(MusicalScale::from_mood("dirge"), MusicalScale::Phrygian);
        assert_eq!(MusicalScale::from_mood("march"), MusicalScale::Mixolydian);
        assert_eq!(MusicalScale::from_mood("rogue"), MusicalScale::Blues);
        assert_eq!(MusicalScale::from_mood("unknown"), MusicalScale::Dorian);

        assert_eq!(MusicalScale::from_name("  DORIAN "), Some(MusicalScale::Dorian));
        assert_eq!(MusicalScale::from_name("mixolydian"), Some(MusicalScale::Mixolydian));
        assert_eq!(MusicalScale::from_name("blues"), Some(MusicalScale::Blues));
        assert_eq!(MusicalScale::from_name("klingon"), None);

        for scale in [
            MusicalScale::Major,
            MusicalScale::Minor,
            MusicalScale::Dorian,
            MusicalScale::Pentatonic,
            MusicalScale::Phrygian,
            MusicalScale::Mixolydian,
            MusicalScale::Blues,
        ] {
            let ivs = scale.intervals();
            assert!(!ivs.is_empty());
            assert_eq!(ivs[0], 0);
            assert!(ivs.windows(2).all(|w| w[0] < w[1] && w[1] < 12));
        }
    }

    #[test]
    fn determinism_same_and_different_seeds() {
        let seed_a = fnv1a_seed("bard_01", "Raise the flagon to the moon");
        let seed_b = fnv1a_seed("bard_01", "raise the flagon to the moon");
        let seed_c = fnv1a_seed("bard_02", "Raise the flagon to the moon");
        assert_eq!(seed_a, seed_b);
        assert_ne!(seed_a, seed_c);

        let req_1 = MelodyRequest {
            text: "Raise the flagon to the moon tonight",
            mood: "tavern",
            scale_override: None,
            bpm: 108.0,
            range: VocalRange::baritone(),
            authored_midi: &[],
            seed: seed_a,
        };
        let req_2 = MelodyRequest { seed: seed_b, ..req_1.clone() };
        let req_3 = MelodyRequest { seed: seed_c, ..req_1.clone() };

        let m1 = compose_melody(&req_1, &[]);
        let m2 = compose_melody(&req_2, &[]);
        let m3 = compose_melody(&req_3, &[]);

        assert_eq!(m1, m2, "same seed must produce bit-identical melody");
        assert_eq!(m1.to_phonemes_score(), m2.to_phonemes_score());
        assert_ne!(
            m1.notes.iter().map(|n| n.midi).collect::<Vec<_>>(),
            m3.notes.iter().map(|n| n.midi).collect::<Vec<_>>(),
            "different seed should produce distinct melody"
        );
    }

    #[test]
    fn range_lock_across_all_ranges_and_scales_100_seeds() {
        let ranges = [
            VocalRange::bass(),
            VocalRange::baritone(),
            VocalRange::tenor(),
            VocalRange::alto(),
            VocalRange::mezzo(),
            VocalRange::soprano(),
        ];
        let scales = [
            "major",
            "minor",
            "dorian",
            "pentatonic",
            "phrygian",
            "mixolydian",
            "blues",
        ];

        for range in ranges {
            for scale_name in scales {
                let expected_scale = MusicalScale::from_name(scale_name).unwrap();
                let ivs = expected_scale.intervals();
                for seed in 0..100u64 {
                    let req = MelodyRequest {
                        text: "Over the misty hills we wander back to the hearth",
                        mood: "tavern",
                        scale_override: Some(scale_name),
                        bpm: 96.0 + (seed % 40) as f32,
                        range,
                        authored_midi: &[],
                        seed: seed.wrapping_mul(0x9e37_79b9_7f4a_7c15),
                    };
                    let melody = compose_melody(&req, &[]);
                    assert!(!melody.notes.is_empty());
                    assert_eq!(melody.scale, expected_scale);
                    for note in &melody.notes {
                        assert!(
                            note.midi >= range.low_midi && note.midi <= range.high_midi,
                            "note {} outside [{}, {}] for {:?}/{}",
                            note.midi,
                            range.low_midi,
                            range.high_midi,
                            range,
                            scale_name
                        );
                        let rel = (note.midi - range.root_midi).rem_euclid(12);
                        assert!(
                            ivs.contains(&rel),
                            "note {} (rel {}) not in scale {:?}",
                            note.midi,
                            rel,
                            expected_scale
                        );
                        assert!((0.10..=2.40).contains(&note.duration_s));
                        assert!((0.0..=1.0).contains(&note.vibrato));
                    }
                }
            }
        }
    }

    #[test]
    fn authored_midi_override_honored_verbatim() {
        let authored = [60, 62, 64, 67, 65, 64, 62, 60];
        let req = MelodyRequest {
            text: "Oh the silver harbor shines at dawn",
            mood: "shanty",
            scale_override: None,
            bpm: 100.0,
            range: VocalRange::bass(), // intentionally different range to verify authored wins
            authored_midi: &authored,
            seed: 42,
        };
        let melody = compose_melody(&req, &[]);
        assert!(!melody.notes.is_empty());
        for (idx, note) in melody.notes.iter().enumerate() {
            assert_eq!(note.midi, authored[idx % authored.len()]);
        }
    }

    #[test]
    fn phonemes_score_format_and_syllable_input() {
        let syllables = vec![
            vec![(vec!["sh".into(), "ow".into()], true)],
            vec![(vec!["m".into(), "iy".into()], false)],
            vec![(vec!["dh".into(), "ah".into()], false)],
            vec![(vec!["s".into(), "iy".into()], true)],
        ];
        let req = MelodyRequest {
            text: "show me the sea",
            mood: "shanty",
            scale_override: None,
            bpm: 92.0,
            range: VocalRange::tenor(),
            authored_midi: &[63, 59, 61, 62],
            seed: 7,
        };
        let melody = compose_melody(&req, &syllables);
        let score = melody.to_phonemes_score();
        assert!(!score.is_empty());
        let entries: Vec<&str> = score.split(';').map(str::trim).collect();
        assert_eq!(entries.len(), 4);
        for entry in entries {
            let toks: Vec<&str> = entry.split_whitespace().collect();
            assert!(toks.len() >= 3, "invalid entry: {entry}");
            let dur: f32 = toks[toks.len() - 1].parse().expect("valid duration");
            let midi: i32 = toks[toks.len() - 2].parse().expect("valid midi");
            assert!(dur.is_finite() && dur > 0.0);
            assert!((24..=96).contains(&midi));
            for ph in &toks[..toks.len() - 2] {
                assert!(
                    VALID_URSULA_PHONEMES.contains(ph),
                    "unknown phoneme '{ph}' in '{entry}'"
                );
            }
        }

        // Fallback auto-segmented score must also use strictly valid Ursula phonemes.
        let auto = compose_melody(
            &MelodyRequest {
                authored_midi: &[],
                text: "Raise the lantern high by the harbor wall",
                ..req
            },
            &[],
        );
        for entry in auto.to_phonemes_score().split(';').map(str::trim) {
            let toks: Vec<&str> = entry.split_whitespace().collect();
            assert!(toks.len() >= 3);
            for ph in &toks[..toks.len() - 2] {
                assert!(
                    VALID_URSULA_PHONEMES.contains(ph),
                    "fallback unknown phoneme '{ph}' in '{entry}'"
                );
            }
        }

        let json = auto.to_summary_json();
        assert!(json.starts_with('{') && json.ends_with('}'));
        assert!(json.contains("\"scale\":\"major\""));
        assert!(json.contains("\"notes\":["));
    }

    #[test]
    fn edge_cases_empty_punctuation_nan_bpm_and_inverted_range() {
        let base = MelodyRequest {
            text: "",
            mood: "lullaby",
            scale_override: None,
            bpm: f32::NAN,
            range: VocalRange {
                low_midi: 70,
                high_midi: 50,
                root_midi: 120,
            },
            authored_midi: &[],
            seed: 99,
        };
        let empty = compose_melody(&base, &[]);
        assert!(empty.notes.is_empty());
        assert_eq!(empty.bpm, 100.0);
        assert_eq!(empty.total_duration_s(), 0.0);
        assert_eq!(empty.to_phonemes_score(), "");

        let punct = compose_melody(
            &MelodyRequest {
                text: "... !!! ??? — ♪♪",
                ..base.clone()
            },
            &[],
        );
        assert!(punct.notes.is_empty());

        let single = compose_melody(
            &MelodyRequest {
                text: "Aye!",
                bpm: 10.0,
                ..base.clone()
            },
            &[],
        );
        assert_eq!(single.notes.len(), 1);
        assert_eq!(single.bpm, 40.0);
        assert!((50..=70).contains(&single.notes[0].midi));
        assert!((0.10..=2.40).contains(&single.notes[0].duration_s));

        // VocalRange::from_median_f0_hz edge cases.
        let r_nan = VocalRange::from_median_f0_hz(f32::NAN);
        assert_eq!(r_nan, VocalRange::baritone());
        let r_zero = VocalRange::from_median_f0_hz(0.0);
        assert_eq!(r_zero, VocalRange::baritone());
        let r_sop = VocalRange::from_median_f0_hz(330.0);
        assert!(r_sop.low_midi <= r_sop.root_midi && r_sop.root_midi <= r_sop.high_midi);
    }

    #[test]
    fn speed_1000_melodies_under_50ms() {
        let range = VocalRange::tenor();
        let t0 = Instant::now();
        let mut checksum = 0i64;
        for i in 0..1000u64 {
            let req = MelodyRequest {
                text: "Come gather round the fire and sing of rivers deep and wide",
                mood: "tavern",
                scale_override: None,
                bpm: 104.0,
                range,
                authored_midi: &[],
                seed: i.wrapping_add(1),
            };
            let m = compose_melody(&req, &[]);
            checksum += m.notes.iter().map(|n| n.midi as i64).sum::<i64>();
        }
        let elapsed = t0.elapsed();
        assert!(checksum != 0);
        assert!(
            elapsed.as_millis() < 50,
            "1000 melodies took {:?} (must be < 50 ms)",
            elapsed
        );
    }
}
