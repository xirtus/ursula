//! OpenSing `opensing/score/v1` `.oscore` parser, articulation table, arena-reused
//! consonant-on-beat timeline planner, and 9-channel `score_features` extractor.
//!
//! Zero external crates; zero GPL dependencies. Uses `crate::json::{parse, Value}`
//! for JSON `.oscore` files and a strict quote-aware YAML-subset parser (preserving
//! `#` inside quotes such as `"F#4"` / `"C#5"`) for YAML `.oscore` files.

use std::collections::{BTreeMap, BTreeSet};

use crate::json::{parse as parse_json, Value as JsonValue};

/// Canonical `.oscore` format identifier.
pub const SCORE_FORMAT: &str = "opensing/score/v1";
/// Mandatory preroll before beat 0 on every rendered stem and mix.
pub const PREROLL_SEC: f64 = 1.0;
/// Default silence tail added after the final note end.
pub const DEFAULT_TAIL_SEC: f64 = 0.6;
/// Silence and breath phoneme tokens (OpenSing contract).
pub const SILENCE: &str = "SP";
pub const BREATH: &str = "AP";
/// Gap threshold (s) separating joined legato transitions from phrase breaks.
pub const REST_SEC: f64 = 0.16;
/// Rest threshold (s) above/at which a breath (`AP`) is inserted before phrase onset.
pub const BREATH_SEC: f64 = 0.30;
/// Reference breath length in frames at `44100 Hz / 512 hop`.
pub const BREATH_FRAMES_REF: f64 = 16.0;
/// Reference geminate hold (`っ` / `ja_cl`) in frames at `44100 Hz / 512 hop`.
pub const GEMINATE_FRAMES_REF: f64 = 8.0;
/// Reference sample rate for OpenSing v0.2.0 frame-denominated articulation tables.
pub const DEFAULT_REF_SAMPLE_RATE: f64 = 44_100.0;
/// Reference hop size for OpenSing v0.2.0 frame-denominated articulation tables.
pub const DEFAULT_REF_HOP_SIZE: f64 = 512.0;
/// Lyrics treated as pitch-continuing vowel extensions of the previous syllable.
pub const CONTINUE_LYRICS: [&str; 4] = ["-", "+", "—", "ー"];

const NOTE_NAMES_SHARP: [&str; 12] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];

// ============================================================================
// 1. Score Data Model (`opensing/score/v1`)
// ============================================================================

/// Score-level performance defaults merged over built-in OpenSing defaults.
#[derive(Debug, Clone, PartialEq)]
pub struct Defaults {
    pub mode: String,
    pub auto_pitch: bool,
    pub vibrato: f64,
    pub breathiness: f64,
    pub tension: f64,
    pub gender: f64,
}

impl Default for Defaults {
    fn default() -> Self {
        Self {
            mode: "bright".to_string(),
            auto_pitch: true,
            vibrato: 0.45,
            breathiness: 0.15,
            tension: 0.15,
            gender: 0.0,
        }
    }
}

/// Optional per-note overrides retained verbatim alongside resolved note fields.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NoteOptions {
    pub lang: Option<String>,
    pub mode: Option<String>,
    pub phonemes: Vec<String>,
    pub vibrato: Option<f64>,
    pub breathiness: Option<f64>,
    pub tension: Option<f64>,
    pub gender: Option<f64>,
    pub flip: Option<bool>,
    pub scoop: Option<bool>,
    pub gain_db: Option<f64>,
}

/// Single resolved note event inside a track.
#[derive(Debug, Clone, PartialEq)]
pub struct Note {
    pub bar: i32,
    pub beat: f64,
    pub duration: f64,
    pub pitch: String,
    pub midi: i32,
    pub lyric: String,
    pub lang: String,
    pub mode: String,
    pub phonemes: Vec<String>,
    pub vibrato: Option<f64>,
    pub breathiness: Option<f64>,
    pub tension: Option<f64>,
    pub gender: Option<f64>,
    pub flip: bool,
    pub scoop: Option<bool>,
    pub gain_db: f64,
    pub beats_per_bar: f64,
    pub options: NoteOptions,
}

impl Note {
    /// Beat position from bar 1 beat 0 in quarter-note units.
    #[inline]
    pub fn start_beat(&self) -> f64 {
        (self.bar - 1) as f64 * self.beats_per_bar + self.beat
    }

    /// End beat position in quarter-note units.
    #[inline]
    pub fn end_beat(&self) -> f64 {
        self.start_beat() + self.duration
    }
}

/// Contiguous phrase block within a track.
#[derive(Debug, Clone, PartialEq)]
pub struct Phrase {
    pub bar: i32,
    pub lang: String,
    pub mode: String,
    pub notes: Vec<Note>,
}

/// Score track, either directly authored (`phrases`/`notes`) or derived (`derive_from`).
#[derive(Debug, Clone, PartialEq)]
pub struct Track {
    pub name: String,
    pub phrases: Vec<Phrase>,
    pub notes: Vec<Note>,
    pub derive_from: Option<String>,
    pub detune_cents: f64,
    pub delay_ms: f64,
    pub gender_offset: f64,
    pub transpose: i32,
    pub pan: f64,
    pub gain_db: f64,
}

/// Top-level parsed `.oscore` song specification.
#[derive(Debug, Clone, PartialEq)]
pub struct Score {
    pub format: String,
    pub title: String,
    pub bpm: f64,
    pub time_signature: String,
    pub key: String,
    pub voice: String,
    pub defaults: Defaults,
    pub tracks: Vec<Track>,
}

impl Score {
    /// Beats per bar in quarter-note units: `num * (4.0 / den)`.
    pub fn beats_per_bar(&self) -> f64 {
        parse_time_signature(&self.time_signature).unwrap_or(4.0)
    }

    /// Look up a track by exact name.
    pub fn track(&self, name: &str) -> Option<&Track> {
        self.tracks.iter().find(|t| t.name == name)
    }

    /// Resolve a track (following `derive_from` chains safely) with accumulated
    /// `transpose`, `detune_cents`, `delay_ms`, `gender_offset`, and `gain_db`.
    pub fn resolve_track(&self, name: &str) -> Result<Track, String> {
        let mut visiting = BTreeSet::new();
        let mut chain: Vec<&Track> = Vec::new();
        let mut cur_name = name;
        loop {
            if !visiting.insert(cur_name) {
                return Err(format!("derive_from cycle involving track '{cur_name}'"));
            }
            let t = self
                .track(cur_name)
                .ok_or_else(|| format!("Unknown track '{cur_name}'"))?;
            chain.push(t);
            match t.derive_from.as_deref() {
                Some(parent) => cur_name = parent,
                None => break,
            }
        }
        let leaf = chain[0];
        let root = chain[chain.len() - 1];
        let mut transpose = 0i32;
        let mut detune_cents = 0.0f64;
        let mut delay_ms = 0.0f64;
        let mut gender_offset = 0.0f64;
        let mut gain_db = 0.0f64;
        for t in &chain {
            transpose = transpose.saturating_add(t.transpose);
            detune_cents += t.detune_cents;
            delay_ms += t.delay_ms;
            gender_offset += t.gender_offset;
            gain_db += t.gain_db;
        }
        let mut notes = root.notes.clone();
        if transpose != 0 {
            for n in &mut notes {
                let shifted = n.midi.saturating_add(transpose);
                n.midi = shifted.clamp(0, 127);
                if let Ok(name) = midi_to_note_name(n.midi) {
                    n.pitch = name;
                }
            }
        }
        Ok(Track {
            name: leaf.name.clone(),
            phrases: root.phrases.clone(),
            notes,
            derive_from: leaf.derive_from.clone(),
            detune_cents,
            delay_ms,
            gender_offset,
            transpose,
            pan: leaf.pan,
            gain_db,
        })
    }
}

// ============================================================================
// 2. Pitch & Time-Signature Helpers
// ============================================================================

/// Parse a scientific pitch name (`C-1`..`G9`, sharps `#`, flats `b`) to MIDI `0..=127`.
pub fn note_name_to_midi(name: &str) -> Result<i32, String> {
    let s = name.trim();
    let b = s.as_bytes();
    if b.len() < 2 {
        return Err(format!("Invalid pitch name: '{s}' (expected e.g. 'A4', 'F#5', 'Bb3')"));
    }
    let base = match b[0].to_ascii_uppercase() {
        b'C' => 0,
        b'D' => 2,
        b'E' => 4,
        b'F' => 5,
        b'G' => 7,
        b'A' => 9,
        b'B' => 11,
        _ => {
            return Err(format!(
                "Invalid pitch letter in '{s}' (expected A-G)"
            ));
        }
    };
    let mut i = 1usize;
    let acc = if i < b.len() && b[i] == b'#' {
        i += 1;
        1
    } else if i < b.len() && b[i] == b'b' {
        i += 1;
        -1
    } else {
        0
    };
    let oct_bytes = &b[i..];
    if oct_bytes.is_empty() {
        return Err(format!("Missing octave in pitch name: '{s}'"));
    }
    // Strict `^([A-Ga-g])([#b]?)(-?\d)$` matching OpenSing schema.py
    let oct_ok = match oct_bytes {
        [d] => d.is_ascii_digit(),
        [b'-', d] => d.is_ascii_digit(),
        _ => false,
    };
    if !oct_ok {
        return Err(format!("Invalid octave in pitch name: '{s}'"));
    }
    let oct_str = std::str::from_utf8(oct_bytes)
        .map_err(|_| format!("Non-UTF8 octave in pitch name: '{s}'"))?;
    let oct: i32 = oct_str
        .parse()
        .map_err(|_| format!("Invalid octave integer in pitch name: '{s}'"))?;
    let midi = (oct + 1) * 12 + base + acc;
    if !(0..=127).contains(&midi) {
        return Err(format!(
            "Pitch '{s}' (MIDI {midi}) out of valid range C-1..G9 (0..127)"
        ));
    }
    Ok(midi)
}

/// Convert a MIDI note number (`0..=127`) to sharp scientific pitch notation (`C-1`..`G9`).
pub fn midi_to_note_name(midi: i32) -> Result<String, String> {
    if !(0..=127).contains(&midi) {
        return Err(format!("MIDI note {midi} out of valid range 0..127"));
    }
    let octave = midi.div_euclid(12) - 1;
    let pc = midi.rem_euclid(12) as usize;
    Ok(format!("{}{}", NOTE_NAMES_SHARP[pc], octave))
}

/// Convert MIDI note number (may be fractional) to Hz (`A4 = 69 -> 440.0`).
#[inline]
pub fn midi_to_hz(midi: f64) -> f64 {
    440.0 * 2.0_f64.powf((midi - 69.0) / 12.0)
}

/// Convert frequency in Hz to fractional MIDI note number (`0.0` when `hz <= 0` or non-finite).
#[inline]
pub fn hz_to_midi(hz: f64) -> f64 {
    if !hz.is_finite() || hz <= 0.0 {
        0.0
    } else {
        69.0 + 12.0 * (hz / 440.0).log2()
    }
}

fn parse_time_signature(ts: &str) -> Result<f64, String> {
    let trimmed = ts.trim();
    let mut parts = trimmed.split('/');
    let num_s = parts
        .next()
        .ok_or_else(|| format!("Invalid time_signature: '{trimmed}'"))?;
    let den_s = parts
        .next()
        .ok_or_else(|| format!("Invalid time_signature: '{trimmed}' (expected 'num/den')"))?;
    if parts.next().is_some() {
        return Err(format!("Invalid time_signature: '{trimmed}'"));
    }
    let num: u32 = num_s
        .trim()
        .parse()
        .map_err(|_| format!("Invalid time_signature numerator: '{trimmed}'"))?;
    let den: u32 = den_s
        .trim()
        .parse()
        .map_err(|_| format!("Invalid time_signature denominator: '{trimmed}'"))?;
    if num == 0 || den == 0 {
        return Err(format!("time_signature values must be positive: '{trimmed}'"));
    }
    let bpb = (num as f64) * (4.0 / (den as f64));
    if !bpb.is_finite() || bpb <= 0.0 {
        return Err(format!("Invalid beats_per_bar from time_signature: '{trimmed}'"));
    }
    Ok(bpb)
}

// ============================================================================
// 3. Articulation Table (`articulationMs` Precedence + Frame-Rate Scaling)
// ============================================================================

/// Consonant articulation timing model scaled to the target synthesis frame rate.
///
/// When loading from `voice.json`, `articulationMs` takes strict precedence over
/// frame-denominated `articulation`. Frame-denominated tables are scaled by
/// `(refHopSize / refSampleRate) / (targetHop / targetSampleRate)`, defaulting
/// `refSampleRate`/`refHopSize` to `44100 / 512` (OpenSing v0.2.0 Vela).
#[derive(Debug, Clone, PartialEq)]
pub struct ArticulationTable {
    pub ref_frames: f64,
    pub speed_exponent: f64,
    pub pair: f64,
    pub cluster: f64,
    pub last: f64,
    pub joined: BTreeMap<String, f64>,
    pub initial: BTreeMap<String, f64>,
    pub finals: BTreeMap<String, f64>,
    pub breath_frames: i32,
    pub geminate_frames: f64,
    pub ref_sample_rate: f64,
    pub ref_hop_size: f64,
    pub target_frame_sec: f64,
    pub source_is_ms: bool,
}

impl ArticulationTable {
    /// Construct a default OpenSing-compatible articulation table for `(target_sr, target_hop)`.
    pub fn default_for_target(target_sr: f64, target_hop: f64) -> Result<Self, String> {
        let frame_sec = validate_rate_hop(target_sr, target_hop)?;
        let scale = (DEFAULT_REF_HOP_SIZE / DEFAULT_REF_SAMPLE_RATE) / frame_sec;
        Ok(Self {
            ref_frames: 38.0 * scale,
            speed_exponent: 0.57,
            pair: -0.31,
            cluster: -0.63,
            last: 0.17,
            joined: BTreeMap::new(),
            initial: BTreeMap::new(),
            finals: BTreeMap::new(),
            breath_frames: (BREATH_FRAMES_REF * scale).round().max(0.0) as i32,
            geminate_frames: GEMINATE_FRAMES_REF * scale,
            ref_sample_rate: DEFAULT_REF_SAMPLE_RATE,
            ref_hop_size: DEFAULT_REF_HOP_SIZE,
            target_frame_sec: frame_sec,
            source_is_ms: false,
        })
    }

    /// Parse `articulationMs` (preferred) or `articulation` from a JSON string (`voice.json`).
    pub fn from_voice_json_str(
        json: &str,
        target_sr: f64,
        target_hop: f64,
    ) -> Result<Self, String> {
        let val = parse_json(json).map_err(|e| format!("Invalid voice.json: {e}"))?;
        Self::from_voice_json(&val, target_sr, target_hop)
    }

    /// Parse `articulationMs` (strict precedence) or `articulation` from a `JsonValue`.
    pub fn from_voice_json(
        cfg: &JsonValue,
        target_sr: f64,
        target_hop: f64,
    ) -> Result<Self, String> {
        let frame_sec = validate_rate_hop(target_sr, target_hop)?;
        let root = json_as_object(cfg, "voice.json")?;
        if let Some(ms_val) = obj_get(root, "articulationMs") {
            return Self::from_ms_value(ms_val, frame_sec);
        }
        let art_val = obj_get(root, "articulation").ok_or_else(|| {
            "voice.json has no articulationMs or articulation table".to_string()
        })?;
        let art = json_as_object(art_val, "articulation")?;
        let ref_sr = match obj_get(art, "refSampleRate")
            .or_else(|| obj_get(root, "refSampleRate"))
        {
            Some(v) => json_as_pos_f64(v, "refSampleRate")?,
            None => DEFAULT_REF_SAMPLE_RATE,
        };
        let ref_hop = match obj_get(art, "refHopSize")
            .or_else(|| obj_get(root, "refHopSize"))
        {
            Some(v) => json_as_pos_f64(v, "refHopSize")?,
            None => DEFAULT_REF_HOP_SIZE,
        };
        let scale = (ref_hop / ref_sr) / frame_sec;
        let ref_frames = match obj_get(art, "refFrames") {
            Some(v) => json_as_pos_f64(v, "articulation.refFrames")? * scale,
            None => 38.0 * scale,
        };
        let speed_exponent = match obj_get(art, "speedExponent") {
            Some(v) => json_as_finite_f64(v, "articulation.speedExponent")?,
            None => 0.57,
        };
        let pair = match obj_get(art, "pair") {
            Some(v) => json_as_finite_f64(v, "articulation.pair")?,
            None => -0.31,
        };
        let cluster = match obj_get(art, "cluster") {
            Some(v) => json_as_finite_f64(v, "articulation.cluster")?,
            None => -0.63,
        };
        let last = match obj_get(art, "last") {
            Some(v) => json_as_finite_f64(v, "articulation.last")?,
            None => 0.17,
        };
        let joined = parse_scaled_map(art, "joined", scale)?;
        let initial = parse_scaled_map(art, "initial", scale)?;
        let finals = parse_scaled_map(art, "final", scale)?;
        let breath_frames = match obj_get(art, "breathFrames") {
            Some(v) => (json_as_finite_f64(v, "articulation.breathFrames")?.max(0.0) * scale)
                .round() as i32,
            None => (BREATH_FRAMES_REF * scale).round().max(0.0) as i32,
        };
        let geminate_frames = match obj_get(art, "geminateFrames") {
            Some(v) => json_as_finite_f64(v, "articulation.geminateFrames")?.max(0.0) * scale,
            None => GEMINATE_FRAMES_REF * scale,
        };
        Ok(Self {
            ref_frames,
            speed_exponent,
            pair,
            cluster,
            last,
            joined,
            initial,
            finals,
            breath_frames,
            geminate_frames,
            ref_sample_rate: ref_sr,
            ref_hop_size: ref_hop,
            target_frame_sec: frame_sec,
            source_is_ms: false,
        })
    }

    fn from_ms_value(ms_val: &JsonValue, frame_sec: f64) -> Result<Self, String> {
        let art = json_as_object(ms_val, "articulationMs")?;
        let ms_to_fr = 0.001 / frame_sec;
        let ref_ms_default = 38.0 * (DEFAULT_REF_HOP_SIZE / DEFAULT_REF_SAMPLE_RATE) * 1000.0;
        let ref_frames = if let Some(v) = obj_get(art, "refMs") {
            json_as_pos_f64(v, "articulationMs.refMs")? * ms_to_fr
        } else if let Some(v) = obj_get(art, "refFrames") {
            json_as_pos_f64(v, "articulationMs.refFrames")? * ms_to_fr
        } else {
            ref_ms_default * ms_to_fr
        };
        let speed_exponent = match obj_get(art, "speedExponent") {
            Some(v) => json_as_finite_f64(v, "articulationMs.speedExponent")?,
            None => 0.57,
        };
        let pair = match obj_get(art, "pair") {
            Some(v) => json_as_finite_f64(v, "articulationMs.pair")?,
            None => -0.31,
        };
        let cluster = match obj_get(art, "cluster") {
            Some(v) => json_as_finite_f64(v, "articulationMs.cluster")?,
            None => -0.63,
        };
        let last = match obj_get(art, "last") {
            Some(v) => json_as_finite_f64(v, "articulationMs.last")?,
            None => 0.17,
        };
        let joined = parse_scaled_map(art, "joined", ms_to_fr)?;
        let initial = parse_scaled_map(art, "initial", ms_to_fr)?;
        let finals = parse_scaled_map(art, "final", ms_to_fr)?;
        let breath_ms_default =
            BREATH_FRAMES_REF * (DEFAULT_REF_HOP_SIZE / DEFAULT_REF_SAMPLE_RATE) * 1000.0;
        let breath_frames = match obj_get(art, "breathMs") {
            Some(v) => (json_as_finite_f64(v, "articulationMs.breathMs")?.max(0.0) * ms_to_fr)
                .round() as i32,
            None => (breath_ms_default * ms_to_fr).round().max(0.0) as i32,
        };
        let gem_ms_default =
            GEMINATE_FRAMES_REF * (DEFAULT_REF_HOP_SIZE / DEFAULT_REF_SAMPLE_RATE) * 1000.0;
        let geminate_frames = match obj_get(art, "geminateMs") {
            Some(v) => json_as_finite_f64(v, "articulationMs.geminateMs")?.max(0.0) * ms_to_fr,
            None => gem_ms_default * ms_to_fr,
        };
        Ok(Self {
            ref_frames,
            speed_exponent,
            pair,
            cluster,
            last,
            joined,
            initial,
            finals,
            breath_frames,
            geminate_frames,
            ref_sample_rate: 1000.0,
            ref_hop_size: 1.0,
            target_frame_sec: frame_sec,
            source_is_ms: true,
        })
    }

    #[inline]
    pub fn frame_scale_from_ref(&self) -> f64 {
        if self.source_is_ms {
            0.001 / self.target_frame_sec
        } else {
            (self.ref_hop_size / self.ref_sample_rate) / self.target_frame_sec
        }
    }

    #[inline]
    pub fn speed(&self, vowel_gap: f64) -> f64 {
        let ratio = (vowel_gap.min(self.ref_frames) / self.ref_frames).max(1e-6);
        ratio.powf(self.speed_exponent)
    }

    fn default_joined_frames(&self) -> f64 {
        11.0 * (DEFAULT_REF_HOP_SIZE / DEFAULT_REF_SAMPLE_RATE) / self.target_frame_sec
    }

    fn default_edge_frames(&self) -> f64 {
        9.0 * (DEFAULT_REF_HOP_SIZE / DEFAULT_REF_SAMPLE_RATE) / self.target_frame_sec
    }

    pub fn joined_lengths_into(&self, group: &[String], vowel_gap: f64, out: &mut Vec<f64>) {
        out.clear();
        if group.is_empty() {
            return;
        }
        let shrink = if group.len() < 2 {
            0.0
        } else if group.len() == 2 {
            self.pair
        } else {
            self.cluster
        };
        let mul = self.speed(vowel_gap) * shrink.exp();
        let def_j = self.default_joined_frames();
        for p in group {
            let base = self.joined.get(p).copied().unwrap_or(def_j);
            out.push(base * mul);
        }
        if group.len() > 1 {
            if let Some(last) = out.last_mut() {
                *last *= self.last.exp();
            }
        }
    }

    pub fn joined_lengths(&self, group: &[String], vowel_gap: f64) -> Vec<f64> {
        let mut out = Vec::with_capacity(group.len());
        self.joined_lengths_into(group, vowel_gap, &mut out);
        out
    }

    pub fn edge_lengths_into(&self, group: &[String], is_initial: bool, out: &mut Vec<f64>) {
        out.clear();
        let primary = if is_initial { &self.initial } else { &self.finals };
        let def_e = self.default_edge_frames();
        for p in group {
            let base = primary
                .get(p)
                .copied()
                .or_else(|| self.joined.get(p).copied())
                .unwrap_or(def_e);
            out.push(base);
        }
    }

    pub fn edge_lengths(&self, group: &[String], is_initial: bool) -> Vec<f64> {
        let mut out = Vec::with_capacity(group.len());
        self.edge_lengths_into(group, is_initial, &mut out);
        out
    }
}

fn validate_rate_hop(sr: f64, hop: f64) -> Result<f64, String> {
    if !sr.is_finite() || sr <= 0.0 {
        return Err(format!("Invalid target sample rate: {sr}"));
    }
    if !hop.is_finite() || hop <= 0.0 {
        return Err(format!("Invalid target hop size: {hop}"));
    }
    Ok(hop / sr)
}

fn parse_scaled_map(
    obj: &[(String, JsonValue)],
    key: &str,
    scale: f64,
) -> Result<BTreeMap<String, f64>, String> {
    let mut out = BTreeMap::new();
    let Some(val) = obj_get(obj, key) else {
        return Ok(out);
    };
    let entries = json_as_object(val, key)?;
    for (k, v) in entries {
        let num = json_as_finite_f64(v, k)?;
        out.insert(k.clone(), num.max(0.0) * scale);
    }
    Ok(out)
}

// ============================================================================
// 4. Timeline Planner + ArenaScratch (Zero-Alloc Steady State)
// ============================================================================

/// Contiguous phoneme span `[start, end)` in frame coordinates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhonemeSpan {
    pub token: String,
    pub start: i32,
    pub end: i32,
}

/// Written pitch target span `[start, end)` in frame coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PitchSpan {
    pub start: i32,
    pub end: i32,
    pub midi: i32,
}

/// Sung span `[start, end)` mapped back to an index inside the input `notes` slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoteSpan {
    pub note_index: usize,
    pub start: i32,
    pub end: i32,
}

/// Gapless, non-overlapping frame timeline covering `[0, frames)`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Timeline {
    pub phonemes: Vec<PhonemeSpan>,
    pub pitches: Vec<PitchSpan>,
    pub spans: Vec<NoteSpan>,
    pub frames: i32,
}

impl Timeline {
    /// Reset logical length while preserving heap capacity across frames/tracks.
    pub fn clear_keep_capacity(&mut self) {
        self.phonemes.clear();
        self.pitches.clear();
        self.spans.clear();
        self.frames = 0;
    }
}

#[derive(Debug, Clone, Default)]
struct Syllable {
    onset: Vec<String>,
    core: Vec<String>,
    coda: Vec<String>,
    start: i32,
    end: i32,
    pitches: Vec<(i32, i32)>,
    note_indices: Vec<usize>,
    hold: f64,
}

impl Syllable {
    fn reset(&mut self) {
        self.onset.clear();
        self.core.clear();
        self.coda.clear();
        self.start = 0;
        self.end = 0;
        self.pitches.clear();
        self.note_indices.clear();
        self.hold = 0.0;
    }
}

/// Reusable scratch arena eliminating steady-state allocations in `plan_timeline_into`.
#[derive(Debug, Clone, Default)]
pub struct ArenaScratch {
    syls: Vec<Syllable>,
    syl_count: usize,
    raw_ph: Vec<String>,
    phones: Vec<String>,
    group: Vec<String>,
    inner: Vec<String>,
    len_buf: Vec<f64>,
    fit_buf: Vec<i32>,
    inner_fit: Vec<i32>,
    cons_flags: Vec<i32>,
    vowel_edges: Vec<i32>,
    span_len: usize,
    pub pitch_buf: Vec<PitchSpan>,
    pub note_span_buf: Vec<NoteSpan>,
}

impl ArenaScratch {
    pub fn new() -> Self {
        Self::with_capacity(64)
    }

    pub fn with_capacity(notes_hint: usize) -> Self {
        let mut syls = Vec::with_capacity(notes_hint);
        for _ in 0..notes_hint {
            syls.push(Syllable::default());
        }
        Self {
            syls,
            syl_count: 0,
            raw_ph: Vec::with_capacity(16),
            phones: Vec::with_capacity(16),
            group: Vec::with_capacity(16),
            inner: Vec::with_capacity(8),
            len_buf: Vec::with_capacity(16),
            fit_buf: Vec::with_capacity(16),
            inner_fit: Vec::with_capacity(8),
            cons_flags: Vec::with_capacity(16),
            vowel_edges: Vec::with_capacity(16),
            span_len: 0,
            pitch_buf: Vec::with_capacity(notes_hint),
            note_span_buf: Vec::with_capacity(notes_hint),
        }
    }

    fn alloc_syllable(&mut self) -> usize {
        let idx = self.syl_count;
        if idx == self.syls.len() {
            self.syls.push(Syllable::default());
        } else {
            self.syls[idx].reset();
        }
        self.syl_count += 1;
        idx
    }

    fn push_span_reuse(out: &mut Timeline, used: &mut usize, token: &str, start: i32, end: i32) {
        if end <= start {
            return;
        }
        let idx = *used;
        if idx < out.phonemes.len() {
            out.phonemes[idx].token.clear();
            out.phonemes[idx].token.push_str(token);
            out.phonemes[idx].start = start;
            out.phonemes[idx].end = end;
        } else {
            out.phonemes.push(PhonemeSpan {
                token: token.to_string(),
                start,
                end,
            });
        }
        *used += 1;
    }
}

/// Normalize a phoneme token into OpenSing's vocabulary form (`ja_*` or uppercase stress-stripped).
pub fn vocab_token(ph: &str, lang: &str) -> String {
    if lang.eq_ignore_ascii_case("ja") {
        if ph.starts_with("ja_") {
            ph.to_string()
        } else {
            format!("ja_{ph}")
        }
    } else {
        ph.chars()
            .filter(|c| !c.is_ascii_digit())
            .flat_map(|c| c.to_uppercase())
            .collect()
    }
}

/// Returns true for vowels, diphthongs, reduced schwa (`AX`), and Japanese moraic `ja_N`.
pub fn is_vowel(token: &str) -> bool {
    if token == "ja_N" {
        return true;
    }
    let bare = token.strip_prefix("ja_").unwrap_or(token);
    matches!(
        bare,
        "a" | "i"
            | "u"
            | "e"
            | "o"
            | "AA"
            | "AE"
            | "AH"
            | "AO"
            | "AW"
            | "AY"
            | "EH"
            | "ER"
            | "EY"
            | "IH"
            | "IY"
            | "OW"
            | "OY"
            | "UH"
            | "UW"
            | "AX"
            | "ax"
    )
}

fn is_continue_lyric(lyric: &str) -> bool {
    let t = lyric.trim();
    CONTINUE_LYRICS.contains(&t)
}

/// Fit consonant durations into `room` frames, dropping earliest consonants first if tight.
fn fit_lengths_into(lengths: &[f64], room: i32, out: &mut Vec<i32>) {
    out.clear();
    let room = room.max(0);
    let drop = lengths.len().saturating_sub(room as usize);
    out.resize(drop, 0);
    let kept = &lengths[drop..];
    let sum_kept: f64 = kept.iter().copied().sum::<f64>().max(1e-6);
    let scale = (room as f64 / sum_kept).min(1.0);
    for &x in kept {
        let r = (x * scale).round() as i32;
        out.push(r.max(1));
    }
    loop {
        let total: i32 = out.iter().copied().sum();
        if total <= room {
            break;
        }
        let mut best_idx = 0usize;
        let mut best_val = i32::MIN;
        for (idx, &v) in out.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = idx;
            }
        }
        if best_val <= 0 {
            break;
        }
        out[best_idx] -= 1;
    }
}

/// Build a consonant-on-beat `Timeline` reusing `arena` and returning a new `Timeline`.
pub fn plan_timeline<F>(
    notes: &[Note],
    bpm: f64,
    articulation: &ArticulationTable,
    lead_sec: f64,
    tail_sec: f64,
    arena: &mut ArenaScratch,
    mut g2p: F,
) -> Timeline
where
    F: FnMut(&str, &str) -> Vec<String>,
{
    let mut out = Timeline::default();
    plan_timeline_into(
        notes,
        bpm,
        articulation,
        lead_sec,
        tail_sec,
        arena,
        &mut out,
        |lyric, lang, buf| {
            buf.extend(g2p(lyric, lang));
        },
    );
    out
}

/// Zero-alloc-steady-state timeline planner reusing both `arena` and `out`.
///
/// The `g2p` callback receives `(lyric, lang, buf)` and appends raw phoneme tokens into `buf`.
/// Guarantees strictly gapless, non-overlapping spans covering `[0, out.frames)`.
pub fn plan_timeline_into<F>(
    notes: &[Note],
    bpm: f64,
    articulation: &ArticulationTable,
    lead_sec: f64,
    tail_sec: f64,
    arena: &mut ArenaScratch,
    out: &mut Timeline,
    mut g2p: F,
) where
    F: FnMut(&str, &str, &mut Vec<String>),
{
    let frame_sec = articulation.target_frame_sec;
    out.pitches.clear();
    out.spans.clear();
    out.frames = 0;
    arena.span_len = 0;
    arena.syl_count = 0;

    if notes.is_empty() || !bpm.is_finite() || bpm <= 0.0 || !frame_sec.is_finite() || frame_sec <= 0.0
    {
        out.phonemes.clear();
        return;
    }

    let beat_sec = 60.0 / bpm;
    let to_frame = |beat: f64| -> i32 { ((lead_sec + beat * beat_sec) / frame_sec).round() as i32 };

    // Stage 1: Group notes into syllables (OpenSing `to_syllables` parity).
    let mut carry_hold = 0.0f64;
    for (note_idx, note) in notes.iter().enumerate() {
        let start = to_frame(note.start_beat()).max(0);
        let end = to_frame(note.end_beat()).max(start + 3);
        if arena.syl_count > 0 {
            let prev = &mut arena.syls[arena.syl_count - 1];
            if prev.end > start {
                prev.end = start;
            }
        }
        if is_continue_lyric(&note.lyric) && note.phonemes.is_empty() && arena.syl_count > 0 {
            let prev = &mut arena.syls[arena.syl_count - 1];
            prev.pitches.push((start, note.midi));
            prev.note_indices.push(note_idx);
            prev.end = prev.end.max(end);
            continue;
        }

        arena.raw_ph.clear();
        if !note.phonemes.is_empty() {
            for p in &note.phonemes {
                arena.raw_ph.push(p.clone());
            }
        } else {
            g2p(&note.lyric, &note.lang, &mut arena.raw_ph);
        }

        arena.phones.clear();
        let mut own_hold = carry_hold;
        carry_hold = 0.0;
        for raw_p in &arena.raw_ph {
            let mut token = vocab_token(raw_p, &note.lang);
            if token == "ja_cl" {
                if arena.phones.iter().any(|p| is_vowel(p)) {
                    carry_hold = articulation.geminate_frames;
                } else {
                    own_hold = articulation.geminate_frames;
                }
                continue;
            }
            if let Some(prev) = arena.phones.last() {
                if prev == "ja_o" && token == "ja_u" {
                    token.clear();
                    token.push_str("ja_o");
                } else if prev == "ja_e" && token == "ja_i" {
                    token.clear();
                    token.push_str("ja_e");
                }
            }
            arena.phones.push(token);
        }

        let first_v = arena.phones.iter().position(|p| is_vowel(p));
        let last_v = arena.phones.iter().rposition(|p| is_vowel(p));
        if first_v.is_none() && arena.syl_count > 0 && (!arena.phones.is_empty() || own_hold > 0.0) {
            let prev = &mut arena.syls[arena.syl_count - 1];
            for p in arena.phones.drain(..) {
                prev.coda.push(p);
            }
            prev.end = prev.end.max(end);
            carry_hold = if !prev.coda.is_empty() && own_hold == 0.0 {
                0.0
            } else if own_hold > 0.0 && prev.coda.is_empty() {
                0.8 * ((end - start) as f64)
            } else {
                0.0
            };
            continue;
        }

        let (a, b) = match (first_v, last_v) {
            (Some(fv), Some(lv)) => (fv, lv + 1),
            _ => {
                let fallback = if note.lang.eq_ignore_ascii_case("ja") {
                    "ja_a"
                } else {
                    "AA"
                };
                arena.phones.push(fallback.to_string());
                let idx = arena.phones.len() - 1;
                (idx, idx + 1)
            }
        };

        let s_idx = arena.alloc_syllable();
        let syl = &mut arena.syls[s_idx];
        syl.start = start;
        syl.end = end;
        syl.hold = own_hold;
        syl.pitches.push((start, note.midi));
        syl.note_indices.push(note_idx);
        for (idx, tok) in arena.phones.drain(..).enumerate() {
            if idx < a {
                syl.onset.push(tok);
            } else if idx < b {
                syl.core.push(tok);
            } else {
                syl.coda.push(tok);
            }
        }
    }

    if arena.syl_count == 0 {
        out.phonemes.clear();
        return;
    }

    // Stage 2: Place consonants before beats, vowels on beats, breaths in rests >= 0.3 s.
    let total_frames = (arena.syls[arena.syl_count - 1].end
        + (tail_sec / frame_sec).round() as i32)
        .max(0);
    let mut sung_to = 0i32;
    let mut joined = false;
    let mut used = 0usize;

    for i in 0..arena.syl_count {
        let s_start = arena.syls[i].start;
        let s_end = arena.syls[i].end;
        let mut first = s_start.max(sung_to);

        if !joined {
            let onset_room = s_start - sung_to - 2;
            articulation.edge_lengths_into(&arena.syls[i].onset, true, &mut arena.len_buf);
            fit_lengths_into(&arena.len_buf, onset_room, &mut arena.fit_buf);
            let onset_sum: i32 = arena.fit_buf.iter().copied().sum();
            first = (s_start - onset_sum).max(sung_to);
            let room = first - sung_to;
            let breath = if (room as f64) * frame_sec >= BREATH_SEC - 1e-9 {
                articulation.breath_frames.min(room - 6).max(0)
            } else {
                0
            };
            let sil_end = (first - breath).max(sung_to);
            ArenaScratch::push_span_reuse(out, &mut used, SILENCE, sung_to, sil_end);
            ArenaScratch::push_span_reuse(out, &mut used, BREATH, sil_end, first);
            let mut cur = first;
            for (k, tok) in arena.syls[i].onset.iter().enumerate() {
                let len = arena.fit_buf.get(k).copied().unwrap_or(0);
                if len > 0 {
                    ArenaScratch::push_span_reuse(out, &mut used, tok, cur, cur + len);
                    cur += len;
                }
            }
            sung_to = cur;
        }

        let core_start = if joined { sung_to } else { s_start.max(sung_to) };
        let n_vowels = arena.syls[i]
            .core
            .iter()
            .filter(|p| is_vowel(p))
            .count()
            .max(1);
        let has_next = i + 1 < arena.syl_count;
        let nxt_start = if has_next {
            arena.syls[i + 1].start
        } else {
            s_end
        };
        let next_joined = has_next && ((nxt_start - s_end) as f64) * frame_sec < REST_SEC;

        let (vowel_end, sing_end, coda_count, grp_count) = if next_joined {
            arena.group.clear();
            for p in &arena.syls[i].coda {
                arena.group.push(p.clone());
            }
            let coda_len = arena.syls[i].coda.len();
            for p in &arena.syls[i + 1].onset {
                arena.group.push(p.clone());
            }
            let grp_len = arena.group.len();
            let gap = ((nxt_start - s_start).max(1) as f64) / (n_vowels as f64);
            articulation.joined_lengths_into(&arena.group, gap, &mut arena.len_buf);
            if !arena.syls[i + 1].onset.is_empty() && coda_len < arena.len_buf.len() {
                let hold = arena.syls[i + 1].hold;
                if hold > 0.0 {
                    let mult = if hold <= articulation.geminate_frames {
                        articulation.speed(gap)
                    } else {
                        1.0
                    };
                    arena.len_buf[coda_len] += hold * mult;
                }
            }
            let max_room = (0.66 * gap) as i32;
            let avail_room = (nxt_start - core_start - 1).max(0).min(max_room);
            fit_lengths_into(&arena.len_buf, avail_room, &mut arena.fit_buf);
            let sum_grp: i32 = arena.fit_buf.iter().copied().sum();
            let v_end = if grp_len > 0 {
                (nxt_start - sum_grp).max(core_start + 1).min(nxt_start.max(core_start + 1))
            } else {
                nxt_start.max(core_start + 1)
            };
            let s_stop = if grp_len > 0 { v_end + sum_grp } else { v_end };
            (v_end, s_stop, coda_len, grp_len)
        } else {
            arena.group.clear();
            for p in &arena.syls[i].coda {
                arena.group.push(p.clone());
            }
            let grp_len = arena.group.len();
            articulation.edge_lengths_into(&arena.group, false, &mut arena.len_buf);
            let room = ((0.5 * (s_end - s_start).max(0) as f64) / (n_vowels as f64)) as i32 + 4;
            fit_lengths_into(&arena.len_buf, room, &mut arena.fit_buf);
            let sum_coda: i32 = arena.fit_buf.iter().copied().sum();
            let spare = if has_next { nxt_start - s_end - 4 } else { 99 };
            let raw_v_end = s_end - sum_coda + spare.min(sum_coda / 2);
            let v_end = raw_v_end.max(core_start + 1);
            let v_end = if has_next && nxt_start > core_start {
                v_end.min((nxt_start - sum_coda).max(core_start + 1))
            } else {
                v_end
            };
            (v_end, v_end + sum_coda, grp_len, grp_len)
        };

        // Place syllable core (single vowel or multi-vowel melisma with inner consonants).
        let core_end = vowel_end.max(core_start);
        place_core_into(
            i,
            core_start,
            core_end,
            articulation,
            arena,
            out,
            &mut used,
        );

        let mut cur = core_end;
        for k in 0..grp_count {
            let len = arena.fit_buf.get(k).copied().unwrap_or(0);
            if len > 0 {
                let tok = arena.group[k].as_str();
                ArenaScratch::push_span_reuse(out, &mut used, tok, cur, cur + len);
                cur += len;
            }
        }
        // If joined and rounding left a gap before next syllable start, extend last span to stay gapless.
        if next_joined && cur < nxt_start {
            if used > 0 {
                out.phonemes[used - 1].end = nxt_start;
            } else {
                ArenaScratch::push_span_reuse(out, &mut used, SILENCE, cur, nxt_start);
            }
            cur = nxt_start;
        }
        let _ = coda_count;
        sung_to = cur;

        // Record pitch spans inside the held vowel; last pitch continues to stop.
        let p_cutoff = vowel_end - 2;
        let has_turn = arena.syls[i].pitches.iter().any(|&(f, _)| f < p_cutoff);
        let turn_count = if has_turn {
            arena.syls[i]
                .pitches
                .iter()
                .take_while(|&&(f, _)| f < p_cutoff)
                .count()
                .max(1)
        } else {
            1
        };
        let stop = if next_joined {
            nxt_start.max(sing_end)
        } else {
            sing_end.max(sung_to)
        };
        for j in 0..turn_count {
            let (pa, midi) = arena.syls[i].pitches[j];
            let pb = if j + 1 < turn_count {
                arena.syls[i].pitches[j + 1].0
            } else {
                stop
            };
            if pb > pa {
                out.pitches.push(PitchSpan {
                    start: pa.max(0),
                    end: pb.max(pa.max(0)),
                    midi,
                });
            }
        }

        // Record sung note spans.
        let n_notes = arena.syls[i].note_indices.len();
        for j in 0..n_notes {
            let note_index = arena.syls[i].note_indices[j];
            let na = if j == 0 {
                first
            } else {
                arena.syls[i].pitches[j].0
            };
            let nb = if j + 1 < n_notes {
                arena.syls[i].pitches[j + 1].0
            } else {
                vowel_end
            };
            out.spans.push(NoteSpan {
                note_index,
                start: na.max(0),
                end: nb.max(na.max(0)),
            });
        }

        joined = next_joined;
    }

    let final_frames = total_frames.max(sung_to);
    if sung_to < final_frames {
        ArenaScratch::push_span_reuse(out, &mut used, SILENCE, sung_to, final_frames);
    }
    out.phonemes.truncate(used);
    out.frames = final_frames;
    arena.span_len = used;
}

fn place_core_into(
    syl_idx: usize,
    start: i32,
    end: i32,
    art: &ArticulationTable,
    arena: &mut ArenaScratch,
    out: &mut Timeline,
    used: &mut usize,
) {
    if arena.syls[syl_idx].core.is_empty() || end <= start {
        return;
    }
    let n_vowels = arena.syls[syl_idx]
        .core
        .iter()
        .filter(|p| is_vowel(p))
        .count()
        .max(1);
    arena.inner.clear();
    for p in &arena.syls[syl_idx].core {
        if !is_vowel(p) {
            arena.inner.push(p.clone());
        }
    }
    let span = end - start;
    if !arena.inner.is_empty() {
        let gap = (span as f64) / (n_vowels as f64);
        art.joined_lengths_into(&arena.inner, gap, &mut arena.len_buf);
        fit_lengths_into(&arena.len_buf, (0.5 * span as f64) as i32, &mut arena.inner_fit);
    } else {
        arena.inner_fit.clear();
    }

    arena.cons_flags.clear();
    let mut c_idx = 0usize;
    let mut cons_sum = 0i32;
    for p in &arena.syls[syl_idx].core {
        if is_vowel(p) {
            arena.cons_flags.push(0);
        } else {
            let l = arena.inner_fit.get(c_idx).copied().unwrap_or(0);
            c_idx += 1;
            cons_sum += l;
            arena.cons_flags.push(l);
        }
    }

    let free = (span - cons_sum).max(n_vowels as i32);
    arena.vowel_edges.clear();
    for k in 0..=n_vowels {
        let e = ((k as f64) * (free as f64) / (n_vowels as f64)).round() as i32;
        arena.vowel_edges.push(e);
    }

    let core_len = arena.syls[syl_idx].core.len();
    let mut v_idx = 0usize;
    let mut a = start;
    for i in 0..core_len {
        let c = arena.cons_flags[i];
        let is_v = is_vowel(&arena.syls[syl_idx].core[i]);
        let step = if c > 0 {
            c
        } else if is_v {
            let d = (arena.vowel_edges[v_idx + 1] - arena.vowel_edges[v_idx]).max(0);
            v_idx += 1;
            d
        } else {
            0
        };
        let b = if i + 1 == core_len {
            end
        } else {
            (a + step).min(end)
        };
        ArenaScratch::push_span_reuse(out, used, &arena.syls[syl_idx].core[i], a, b);
        a = b;
    }
    // Guarantee full coverage [start, end) even if rounding dropped 1 frame.
    if a < end && *used > 0 {
        out.phonemes[*used - 1].end = end;
    }
}

// ============================================================================
// 5. `score_features` — Exact OpenSing 9-Channel Tensor
// ============================================================================

/// Expand a `Timeline` into per-frame `(sung, rel_pos)` vectors matching OpenSing.
pub fn timeline_sung_and_relpos(timeline: &Timeline) -> (Vec<bool>, Vec<f32>) {
    let n = timeline.frames.max(0) as usize;
    let mut sung = vec![false; n];
    let mut rel_pos = vec![0.0f32; n];
    for span in &timeline.phonemes {
        let a = span.start.clamp(0, timeline.frames.max(0)) as usize;
        let b = span.end.clamp(0, timeline.frames.max(0)) as usize;
        if b <= a {
            continue;
        }
        let is_sung = span.token != SILENCE && span.token != BREATH;
        let len = b - a;
        if len == 1 {
            sung[a] = is_sung;
            rel_pos[a] = 0.5;
        } else {
            let denom = (len - 1) as f32;
            for (k, idx) in (a..b).enumerate() {
                sung[idx] = is_sung;
                rel_pos[idx] = (k as f32) / denom;
            }
        }
    }
    (sung, rel_pos)
}

/// Compute `0..1` relative position within each contiguous run of equal phoneme IDs.
pub fn relative_position(ph_ids: &[i32]) -> Vec<f32> {
    let n = ph_ids.len();
    let mut out = vec![0.0f32; n];
    let mut a = 0usize;
    while a < n {
        let id = ph_ids[a];
        let mut b = a + 1;
        while b < n && ph_ids[b] == id {
            b += 1;
        }
        let len = b - a;
        if len == 1 {
            out[a] = 0.5;
        } else {
            let denom = (len - 1) as f32;
            for (k, slot) in out[a..b].iter_mut().enumerate() {
                *slot = (k as f32) / denom;
            }
        }
        a = b;
    }
    out
}

/// 13-tap normalized Hanning glide kernel (`hanning(15)[1..14]`), ~150 ms @ 44.1k/512.
pub fn hanning_glide_kernel() -> [f64; 13] {
    let mut k = [0.0f64; 13];
    let mut sum = 0.0f64;
    for i in 0..13 {
        let n = (i + 1) as f64;
        let v = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n / 14.0).cos();
        k[i] = v;
        sum += v;
    }
    for v in &mut k {
        *v /= sum;
    }
    k
}

/// Compute written step contour and Hanning-smoothed base melody in semitones.
pub fn base_pitch(sung: &[bool], pitches: &[PitchSpan]) -> (Vec<f64>, Vec<f64>) {
    let n = sung.len();
    let mut step = vec![0.0f64; n];
    if n == 0 {
        return (step, Vec::new());
    }
    for (i, p) in pitches.iter().enumerate() {
        let a = p.start.clamp(0, n as i32) as usize;
        let mut s = if i == 0 { 0usize } else { a };
        if i > 0 {
            let prev_end = pitches[i - 1].end.clamp(0, n as i32) as usize;
            if a > prev_end {
                while s > prev_end && sung[s - 1] {
                    s -= 1;
                }
            }
        }
        let val = p.midi as f64;
        for slot in &mut step[s..n] {
            *slot = val;
        }
    }
    let kernel = hanning_glide_kernel();
    let pad = 6isize;
    let mut base = vec![0.0f64; n];
    for t in 0..n {
        let mut acc = 0.0f64;
        for (k_i, &w) in kernel.iter().enumerate() {
            let idx = (t as isize + k_i as isize - pad).clamp(0, (n - 1) as isize) as usize;
            acc += step[idx] * w;
        }
        base[t] = acc;
    }
    (step, base)
}

/// Compute OpenSing's exact 9-channel `score_features` per frame (`Vec<[f32; 9]>`)
/// alongside the Hanning-smoothed `base` melody (`Vec<f64>`).
pub fn score_features(
    sung: &[bool],
    rel_pos: &[f32],
    pitches: &[PitchSpan],
    frame_sec: f64,
) -> (Vec<[f32; 9]>, Vec<f64>) {
    let n = sung.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let (step, base) = base_pitch(sung, pitches);
    let mut out = vec![[0.0f32; 9]; n];
    let log2_shift = (440.0_f64 / 300.0).log2();
    let default_dur = 0.15_f64.ln() as f32;

    for t in 0..n {
        out[t][0] = rel_pos.get(t).copied().unwrap_or(0.0);
        out[t][1] = (((base[t] - 69.0) / 12.0 + log2_shift) / 1.5) as f32;
        out[t][2] = ((step[t] - base[t]) / 2.0) as f32;
        out[t][4] = default_dur;
    }

    // Partition pitches into contiguous phrases.
    let mut phrases: Vec<Vec<usize>> = Vec::new();
    for (i, p) in pitches.iter().enumerate() {
        if i == 0 || p.start > pitches[i - 1].end {
            phrases.push(Vec::new());
        }
        if let Some(last) = phrases.last_mut() {
            last.push(i);
        }
    }

    for phrase in phrases {
        if phrase.is_empty() {
            continue;
        }
        let first_idx = phrase[0];
        let last_idx = phrase[phrase.len() - 1];
        let mut begin = pitches[first_idx].start.clamp(0, n as i32) as usize;
        while begin > 0 && sung[begin - 1] {
            begin -= 1;
        }
        let stop = pitches[last_idx].end.clamp(begin as i32, n as i32) as usize;
        let plen = stop - begin;
        for k in 0..plen {
            let t_fwd = (k as f64) * frame_sec;
            let t_rev = ((plen - 1 - k) as f64) * frame_sec;
            out[begin + k][7] = (-t_fwd / 0.5).exp() as f32;
            out[begin + k][8] = (-t_rev / 0.5).exp() as f32;
        }
        for (pos, &p_idx) in phrase.iter().enumerate() {
            let p = pitches[p_idx];
            let a = p.start.clamp(0, n as i32) as usize;
            let b = p.end.clamp(a as i32, n as i32) as usize;
            let s = if pos == 0 { begin.min(b) } else { a };
            let note_len = b - a;
            if note_len == 1 {
                out[a][3] = 0.5;
            } else if note_len > 1 {
                let denom = (note_len - 1) as f32;
                for (k, frame) in out[a..b].iter_mut().enumerate() {
                    frame[3] = (k as f32) / denom;
                }
            }
            let log_dur = ((note_len as f64) * frame_sec).clamp(0.04, 4.0).ln() as f32;
            let in_iv = if pos > 0 {
                let prev_midi = pitches[phrase[pos - 1]].midi;
                (((p.midi - prev_midi) as f64) / 12.0).clamp(-1.0, 1.0) as f32
            } else {
                0.0
            };
            let out_iv = if pos + 1 < phrase.len() {
                let next_midi = pitches[phrase[pos + 1]].midi;
                (((next_midi - p.midi) as f64) / 12.0).clamp(-1.0, 1.0) as f32
            } else {
                0.0
            };
            for frame in &mut out[s..b] {
                frame[4] = log_dur;
                if pos > 0 {
                    frame[5] = in_iv;
                }
                if pos + 1 < phrase.len() {
                    frame[6] = out_iv;
                }
            }
        }
    }

    (out, base)
}

/// Channel-major `[9 * T]` layout matching OpenSing ONNX `score_feats [1, 9, T]`.
pub fn score_features_flat(
    sung: &[bool],
    rel_pos: &[f32],
    pitches: &[PitchSpan],
    frame_sec: f64,
) -> (Vec<f32>, Vec<f64>) {
    let (frames, base) = score_features(sung, rel_pos, pitches, frame_sec);
    let n = frames.len();
    let mut flat = vec![0.0f32; 9 * n];
    for (t, row) in frames.iter().enumerate() {
        for c in 0..9 {
            flat[c * n + t] = row[c];
        }
    }
    (flat, base)
}

// ============================================================================
// 6. `.oscore` Public Loaders (UTF-8 Safe, JSON + Quote-Aware YAML Subset)
// ============================================================================

/// Parse an `.oscore` file from raw bytes, rejecting invalid UTF-8 cleanly.
pub fn parse_oscore_bytes(bytes: &[u8]) -> Result<Score, String> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| format!("Invalid UTF-8 in .oscore input: {e}"))?;
    parse_oscore(text)
}

/// Parse a JSON `.oscore` string via `crate::json::parse`.
pub fn parse_oscore_json(src: &str) -> Result<Score, String> {
    let clean = src.strip_prefix('\u{feff}').unwrap_or(src);
    let val = parse_json(clean).map_err(|e| format!("Invalid JSON .oscore: {e}"))?;
    parse_score_value(&val)
}

/// Parse either a JSON or quote-aware YAML-subset `.oscore` string into a validated `Score`.
pub fn parse_oscore(src: &str) -> Result<Score, String> {
    let clean = src.strip_prefix('\u{feff}').unwrap_or(src);
    if clean.contains('\0') {
        return Err("Malformed .oscore: contains NUL byte".to_string());
    }
    let trimmed = clean.trim_start();
    if trimmed.is_empty() {
        return Err("Malformed .oscore: empty document".to_string());
    }
    let val = if trimmed.starts_with('{') || trimmed.starts_with('[') {
        parse_json(clean).map_err(|e| format!("Invalid JSON .oscore: {e}"))?
    } else {
        parse_yaml_subset(clean)?
    };
    parse_score_value(&val)
}

// ============================================================================
// 7. Strict Quote-Aware YAML-Subset Parser -> `JsonValue`
// ============================================================================

struct YamlLine {
    line_no: usize,
    indent: usize,
    text: String,
}

/// Strip `#` comment outside single/double quotes.
///
/// Inside unquoted text, `#` only begins a comment at column 0 or when preceded
/// by ASCII whitespace (preserving both `"F#4"` and unquoted `F#4`).
fn strip_yaml_comment(line: &str, line_no: usize) -> Result<String, String> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Q {
        None,
        Single,
        Double,
    }
    let chars: Vec<(usize, char)> = line.char_indices().collect();
    let mut quote = Q::None;
    let mut escaped = false;
    let mut i = 0usize;
    let mut cut = line.len();

    while i < chars.len() {
        let (byte_idx, ch) = chars[i];
        match quote {
            Q::None => {
                if ch == '"' {
                    quote = Q::Double;
                } else if ch == '\'' {
                    quote = Q::Single;
                } else if ch == '#' {
                    let prev_ws = i == 0 || chars[i - 1].1.is_ascii_whitespace();
                    if prev_ws {
                        cut = byte_idx;
                        break;
                    }
                }
            }
            Q::Double => {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    quote = Q::None;
                }
            }
            Q::Single => {
                if ch == '\'' {
                    if i + 1 < chars.len() && chars[i + 1].1 == '\'' {
                        i += 1; // escaped '' in YAML single-quoted string
                    } else {
                        quote = Q::None;
                    }
                }
            }
        }
        i += 1;
    }

    if quote != Q::None {
        return Err(format!("YAML line {line_no}: unclosed quoted string"));
    }
    Ok(line[..cut].trim_end().to_string())
}

fn preprocess_yaml_lines(src: &str) -> Result<Vec<YamlLine>, String> {
    let mut lines = Vec::new();
    for (idx, raw) in src.lines().enumerate() {
        let line_no = idx + 1;
        let raw = raw.strip_suffix('\r').unwrap_or(raw);
        let stripped = strip_yaml_comment(raw, line_no)?;
        if stripped.trim().is_empty() {
            continue;
        }
        let mut indent = 0usize;
        for b in stripped.bytes() {
            match b {
                b' ' => indent += 1,
                b'\t' => {
                    return Err(format!(
                        "YAML line {line_no}: tab characters are forbidden for indentation"
                    ));
                }
                _ => break,
            }
        }
        let text = stripped[indent..].to_string();
        if text == "---" || text == "..." {
            continue;
        }
        lines.push(YamlLine {
            line_no,
            indent,
            text,
        });
    }
    Ok(lines)
}

fn parse_yaml_subset(src: &str) -> Result<JsonValue, String> {
    let lines = preprocess_yaml_lines(src)?;
    if lines.is_empty() {
        return Err("Malformed YAML: empty document".to_string());
    }
    let mut pos = 0usize;
    let first_indent = lines[0].indent;
    if first_indent != 0 {
        return Err(format!(
            "YAML line {}: unexpected leading indentation",
            lines[0].line_no
        ));
    }
    let val = parse_yaml_block(&lines, &mut pos, first_indent)?;
    if pos < lines.len() {
        return Err(format!(
            "YAML line {}: unexpected indentation or trailing content",
            lines[pos].line_no
        ));
    }
    Ok(val)
}

fn is_seq_item(text: &str) -> Option<&str> {
    if text == "-" {
        Some("")
    } else {
        text.strip_prefix("- ")
    }
}

/// Find the mapping separator `:` outside quotes/flow brackets (requiring EOL or whitespace after `:`).
fn find_mapping_colon(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut quote = 0u8;
    let mut escaped = false;
    let mut depth = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if quote == b'"' {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                quote = 0;
            }
            i += 1;
            continue;
        }
        if quote == b'\'' {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                quote = 0;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' | b'\'' => quote = b,
            b'[' | b'{' => depth += 1,
            b']' | b'}' => depth = depth.saturating_sub(1),
            b':' if depth == 0 => {
                let next_ok = i + 1 == bytes.len()
                    || bytes[i + 1] == b' '
                    || bytes[i + 1] == b'\t';
                if next_ok {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn parse_yaml_block(lines: &[YamlLine], pos: &mut usize, min_indent: usize) -> Result<JsonValue, String> {
    if *pos >= lines.len() {
        return Ok(JsonValue::Null);
    }
    let line = &lines[*pos];
    if line.indent < min_indent {
        return Ok(JsonValue::Null);
    }
    if is_seq_item(&line.text).is_some() {
        parse_yaml_sequence(lines, pos, line.indent)
    } else if find_mapping_colon(&line.text).is_some() {
        parse_yaml_mapping(lines, pos, line.indent)
    } else {
        let val = parse_yaml_scalar(&line.text, line.line_no)?;
        *pos += 1;
        if *pos < lines.len() && lines[*pos].indent > line.indent {
            return Err(format!(
                "YAML line {}: unexpected nested block under scalar",
                lines[*pos].line_no
            ));
        }
        Ok(val)
    }
}

fn parse_yaml_sequence(lines: &[YamlLine], pos: &mut usize, seq_indent: usize) -> Result<JsonValue, String> {
    let mut items = Vec::new();
    while *pos < lines.len() {
        let line = &lines[*pos];
        if line.indent < seq_indent {
            break;
        }
        if line.indent > seq_indent {
            return Err(format!(
                "YAML line {}: inconsistent sequence indentation",
                line.line_no
            ));
        }
        let Some(rest) = is_seq_item(&line.text) else {
            break;
        };
        let line_no = line.line_no;
        let rest_trimmed = rest.trim_start();
        let leading_after_dash = rest.len() - rest_trimmed.len();
        *pos += 1;

        if rest_trimmed.is_empty() {
            if *pos < lines.len() && lines[*pos].indent > seq_indent {
                let child_indent = lines[*pos].indent;
                items.push(parse_yaml_block(lines, pos, child_indent)?);
            } else {
                items.push(JsonValue::Null);
            }
            continue;
        }

        // Inline mapping item (`- name: lead` with sibling keys indented to col of `name`)
        if let Some(colon) = find_mapping_colon(rest_trimmed) {
            let map_indent = seq_indent + 2 + leading_after_dash;
            let mut entries = Vec::new();
            let mut seen = BTreeSet::new();
            let key = parse_yaml_key(rest_trimmed[..colon].trim(), line_no)?;
            if !seen.insert(key.clone()) {
                return Err(format!("YAML line {line_no}: duplicate key '{key}'"));
            }
            let val_part = rest_trimmed[colon + 1..].trim();
            let first_val = if val_part.is_empty() {
                if *pos < lines.len() {
                    let next_ind = lines[*pos].indent;
                    if next_ind > map_indent
                        || (next_ind == map_indent && is_seq_item(&lines[*pos].text).is_some())
                    {
                        parse_yaml_block(lines, pos, next_ind)?
                    } else {
                        JsonValue::Null
                    }
                } else {
                    JsonValue::Null
                }
            } else {
                parse_yaml_scalar(val_part, line_no)?
            };
            entries.push((key, first_val));
            parse_yaml_mapping_rest(lines, pos, map_indent, &mut entries, &mut seen)?;
            items.push(JsonValue::Object(entries));
        } else {
            let val = parse_yaml_scalar(rest_trimmed, line_no)?;
            if *pos < lines.len() && lines[*pos].indent > seq_indent {
                return Err(format!(
                    "YAML line {}: unexpected nested block under sequence item",
                    lines[*pos].line_no
                ));
            }
            items.push(val);
        }
    }
    Ok(JsonValue::Array(items))
}

fn parse_yaml_mapping(lines: &[YamlLine], pos: &mut usize, map_indent: usize) -> Result<JsonValue, String> {
    let mut entries = Vec::new();
    let mut seen = BTreeSet::new();
    parse_yaml_mapping_rest(lines, pos, map_indent, &mut entries, &mut seen)?;
    Ok(JsonValue::Object(entries))
}

fn parse_yaml_mapping_rest(
    lines: &[YamlLine],
    pos: &mut usize,
    map_indent: usize,
    entries: &mut Vec<(String, JsonValue)>,
    seen: &mut BTreeSet<String>,
) -> Result<(), String> {
    while *pos < lines.len() {
        let line = &lines[*pos];
        if line.indent < map_indent {
            break;
        }
        if line.indent > map_indent {
            return Err(format!(
                "YAML line {}: inconsistent mapping indentation",
                line.line_no
            ));
        }
        if is_seq_item(&line.text).is_some() {
            break;
        }
        let Some(colon) = find_mapping_colon(&line.text) else {
            return Err(format!(
                "YAML line {}: expected 'key: value' mapping entry",
                line.line_no
            ));
        };
        let line_no = line.line_no;
        let key = parse_yaml_key(line.text[..colon].trim(), line_no)?;
        if !seen.insert(key.clone()) {
            return Err(format!("YAML line {line_no}: duplicate mapping key '{key}'"));
        }
        let val_part = line.text[colon + 1..].trim();
        *pos += 1;

        let val = if val_part.is_empty() {
            if *pos < lines.len() {
                let next_ind = lines[*pos].indent;
                if next_ind > map_indent
                    || (next_ind == map_indent && is_seq_item(&lines[*pos].text).is_some())
                {
                    parse_yaml_block(lines, pos, next_ind)?
                } else {
                    JsonValue::Null
                }
            } else {
                JsonValue::Null
            }
        } else {
            if *pos < lines.len() && lines[*pos].indent > map_indent {
                return Err(format!(
                    "YAML line {}: unexpected nested block under inline value",
                    lines[*pos].line_no
                ));
            }
            parse_yaml_scalar(val_part, line_no)?
        };
        entries.push((key, val));
    }
    Ok(())
}

fn parse_yaml_key(raw: &str, line_no: usize) -> Result<String, String> {
    if raw.is_empty() {
        return Err(format!("YAML line {line_no}: empty mapping key"));
    }
    if raw.starts_with('"') || raw.starts_with('\'') {
        let mut p = FlowParser::new(raw, line_no);
        let s = p.parse_quoted_string()?;
        p.skip_ws();
        if !p.is_eof() {
            return Err(format!("YAML line {line_no}: trailing characters after key"));
        }
        Ok(s)
    } else {
        if raw.contains(['[', ']', '{', '}', ',']) {
            return Err(format!("YAML line {line_no}: invalid unquoted key '{raw}'"));
        }
        Ok(raw.to_string())
    }
}

fn parse_yaml_scalar(raw: &str, line_no: usize) -> Result<JsonValue, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Ok(JsonValue::Null);
    }
    if s.starts_with('[') || s.starts_with('{') || s.starts_with('"') || s.starts_with('\'') {
        let mut p = FlowParser::new(s, line_no);
        let val = p.parse_value()?;
        p.skip_ws();
        if !p.is_eof() {
            return Err(format!(
                "YAML line {line_no}: trailing characters after flow value"
            ));
        }
        return Ok(val);
    }
    if s.contains(['[', ']', '{', '}']) {
        return Err(format!(
            "YAML line {line_no}: unexpected flow delimiter in scalar '{s}'"
        ));
    }
    if s.contains(": ") {
        return Err(format!(
            "YAML line {line_no}: ambiguous unquoted ': ' in scalar '{s}'"
        ));
    }
    match s {
        "null" | "NULL" | "Null" | "~" => Ok(JsonValue::Null),
        "true" | "TRUE" | "True" => Ok(JsonValue::Bool(true)),
        "false" | "FALSE" | "False" => Ok(JsonValue::Bool(false)),
        _ => {
            if let Some(n) = try_parse_strict_number(s) {
                Ok(JsonValue::Number(n))
            } else {
                Ok(JsonValue::String(s.to_string()))
            }
        }
    }
}

fn try_parse_strict_number(s: &str) -> Option<f64> {
    let b = s.as_bytes();
    if b.is_empty() {
        return None;
    }
    let mut i = 0usize;
    if b[i] == b'-' || b[i] == b'+' {
        i += 1;
    }
    let mut saw_digit = false;
    while i < b.len() && b[i].is_ascii_digit() {
        saw_digit = true;
        i += 1;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            saw_digit = true;
            i += 1;
        }
    }
    if !saw_digit {
        return None;
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        i += 1;
        if i < b.len() && (b[i] == b'-' || b[i] == b'+') {
            i += 1;
        }
        let mut saw_exp = false;
        while i < b.len() && b[i].is_ascii_digit() {
            saw_exp = true;
            i += 1;
        }
        if !saw_exp {
            return None;
        }
    }
    if i != b.len() {
        return None;
    }
    let n: f64 = s.parse().ok()?;
    if n.is_finite() { Some(n) } else { None }
}

struct FlowParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line_no: usize,
    depth: usize,
}

impl<'a> FlowParser<'a> {
    fn new(src: &'a str, line_no: usize) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line_no,
            depth: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b' ' | b'\t') {
            self.pos += 1;
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        if self.is_eof() {
            return Err(format!("YAML line {}: unexpected end of flow value", self.line_no));
        }
        self.depth += 1;
        if self.depth > 64 {
            return Err(format!("YAML line {}: flow nesting too deep", self.line_no));
        }
        let res = match self.bytes[self.pos] {
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'"' | b'\'' => self.parse_quoted_string().map(JsonValue::String),
            _ => self.parse_plain_flow_scalar(),
        };
        self.depth -= 1;
        res
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b']' {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            if self.is_eof() {
                return Err(format!("YAML line {}: unclosed '['", self.line_no));
            }
            match self.bytes[self.pos] {
                b',' => {
                    self.pos += 1;
                    self.skip_ws();
                    if self.pos < self.bytes.len() && self.bytes[self.pos] == b']' {
                        return Err(format!(
                            "YAML line {}: trailing comma in flow array",
                            self.line_no
                        ));
                    }
                }
                b']' => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(format!(
                        "YAML line {}: expected ',' or ']' in flow array",
                        self.line_no
                    ));
                }
            }
        }
        Ok(JsonValue::Array(items))
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        let mut seen = BTreeSet::new();
        self.skip_ws();
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'}' {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.is_eof() {
                return Err(format!("YAML line {}: unclosed '{{'", self.line_no));
            }
            let key = if matches!(self.bytes[self.pos], b'"' | b'\'') {
                self.parse_quoted_string()?
            } else {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && !matches!(self.bytes[self.pos], b':' | b',' | b'}' | b'{' | b'[' | b']')
                {
                    self.pos += 1;
                }
                let k = self.src[start..self.pos].trim();
                if k.is_empty() {
                    return Err(format!(
                        "YAML line {}: empty key in flow mapping",
                        self.line_no
                    ));
                }
                k.to_string()
            };
            if !seen.insert(key.clone()) {
                return Err(format!(
                    "YAML line {}: duplicate key '{key}' in flow mapping",
                    self.line_no
                ));
            }
            self.skip_ws();
            if self.is_eof() || self.bytes[self.pos] != b':' {
                return Err(format!(
                    "YAML line {}: expected ':' after key '{key}' in flow mapping",
                    self.line_no
                ));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            if self.is_eof() {
                return Err(format!("YAML line {}: unclosed '{{'", self.line_no));
            }
            match self.bytes[self.pos] {
                b',' => {
                    self.pos += 1;
                    self.skip_ws();
                    if self.pos < self.bytes.len() && self.bytes[self.pos] == b'}' {
                        return Err(format!(
                            "YAML line {}: trailing comma in flow mapping",
                            self.line_no
                        ));
                    }
                }
                b'}' => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(format!(
                        "YAML line {}: expected ',' or '}}' in flow mapping",
                        self.line_no
                    ));
                }
            }
        }
        Ok(JsonValue::Object(entries))
    }

    fn parse_quoted_string(&mut self) -> Result<String, String> {
        let quote = self.bytes[self.pos];
        self.pos += 1;
        let mut out = String::new();
        if quote == b'\'' {
            while self.pos < self.bytes.len() {
                let ch = self.src[self.pos..].chars().next().ok_or_else(|| {
                    format!("YAML line {}: invalid UTF-8", self.line_no)
                })?;
                self.pos += ch.len_utf8();
                if ch == '\'' {
                    if self.pos < self.bytes.len() && self.bytes[self.pos] == b'\'' {
                        self.pos += 1;
                        out.push('\'');
                    } else {
                        return Ok(out);
                    }
                } else {
                    out.push(ch);
                }
            }
            return Err(format!(
                "YAML line {}: unclosed single-quoted string",
                self.line_no
            ));
        }

        while self.pos < self.bytes.len() {
            let ch = self.src[self.pos..].chars().next().ok_or_else(|| {
                format!("YAML line {}: invalid UTF-8", self.line_no)
            })?;
            self.pos += ch.len_utf8();
            if ch == '"' {
                return Ok(out);
            }
            if ch == '\\' {
                if self.pos >= self.bytes.len() {
                    return Err(format!(
                        "YAML line {}: incomplete escape sequence",
                        self.line_no
                    ));
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'u' => {
                        let cp = self.parse_hex4()?;
                        let u_ch = char::from_u32(cp).ok_or_else(|| {
                            format!(
                                "YAML line {}: invalid unicode escape \\u{cp:04X}",
                                self.line_no
                            )
                        })?;
                        out.push(u_ch);
                    }
                    _ => {
                        return Err(format!(
                            "YAML line {}: unsupported escape '\\{}'",
                            self.line_no, esc as char
                        ));
                    }
                }
            } else {
                out.push(ch);
            }
        }
        Err(format!(
            "YAML line {}: unclosed double-quoted string",
            self.line_no
        ))
    }

    fn parse_hex4(&mut self) -> Result<u32, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err(format!(
                "YAML line {}: truncated \\uXXXX escape",
                self.line_no
            ));
        }
        let hex = &self.src[self.pos..self.pos + 4];
        self.pos += 4;
        u32::from_str_radix(hex, 16).map_err(|_| {
            format!("YAML line {}: invalid hex in \\u{hex}", self.line_no)
        })
    }

    fn parse_plain_flow_scalar(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        while self.pos < self.bytes.len()
            && !matches!(self.bytes[self.pos], b',' | b']' | b'}' | b'[' | b'{')
        {
            self.pos += 1;
        }
        let raw = self.src[start..self.pos].trim();
        if raw.is_empty() {
            return Err(format!(
                "YAML line {}: empty value in flow collection",
                self.line_no
            ));
        }
        match raw {
            "null" | "NULL" | "Null" | "~" => Ok(JsonValue::Null),
            "true" | "TRUE" | "True" => Ok(JsonValue::Bool(true)),
            "false" | "FALSE" | "False" => Ok(JsonValue::Bool(false)),
            _ => {
                if let Some(n) = try_parse_strict_number(raw) {
                    Ok(JsonValue::Number(n))
                } else {
                    Ok(JsonValue::String(raw.to_string()))
                }
            }
        }
    }
}

// ============================================================================
// 8. `JsonValue` -> Validated `Score` Converter
// ============================================================================

fn obj_get<'a>(obj: &'a [(String, JsonValue)], key: &str) -> Option<&'a JsonValue> {
    obj.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn json_as_object<'a>(val: &'a JsonValue, ctx: &str) -> Result<&'a [(String, JsonValue)], String> {
    match val {
        JsonValue::Object(entries) => Ok(entries.as_slice()),
        _ => Err(format!("Expected object for {ctx}")),
    }
}

fn json_as_array<'a>(val: &'a JsonValue, ctx: &str) -> Result<&'a [JsonValue], String> {
    match val {
        JsonValue::Array(items) => Ok(items.as_slice()),
        _ => Err(format!("Expected array for {ctx}")),
    }
}

fn json_as_str<'a>(val: &'a JsonValue, ctx: &str) -> Result<&'a str, String> {
    match val {
        JsonValue::String(s) => Ok(s.as_str()),
        _ => Err(format!("Expected string for {ctx}")),
    }
}

fn json_as_bool(val: &JsonValue, ctx: &str) -> Result<bool, String> {
    match val {
        JsonValue::Bool(b) => Ok(*b),
        _ => Err(format!("Expected boolean for {ctx}")),
    }
}

fn json_as_finite_f64(val: &JsonValue, ctx: &str) -> Result<f64, String> {
    match val {
        JsonValue::Number(n) if n.is_finite() => Ok(*n),
        _ => Err(format!("Expected finite number for {ctx}")),
    }
}

fn json_as_pos_f64(val: &JsonValue, ctx: &str) -> Result<f64, String> {
    let n = json_as_finite_f64(val, ctx)?;
    if n <= 0.0 {
        return Err(format!("{ctx} must be positive (got {n})"));
    }
    Ok(n)
}

fn json_as_i32(val: &JsonValue, ctx: &str) -> Result<i32, String> {
    let n = json_as_finite_f64(val, ctx)?;
    if n.fract() != 0.0 || n < (i32::MIN as f64) || n > (i32::MAX as f64) {
        return Err(format!("Expected integer for {ctx} (got {n})"));
    }
    Ok(n as i32)
}

fn parse_opt_f64(obj: &[(String, JsonValue)], key: &str, ctx: &str) -> Result<Option<f64>, String> {
    match obj_get(obj, key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => Ok(Some(json_as_finite_f64(v, ctx)?)),
    }
}

fn parse_opt_bool(obj: &[(String, JsonValue)], key: &str, ctx: &str) -> Result<Option<bool>, String> {
    match obj_get(obj, key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => Ok(Some(json_as_bool(v, ctx)?)),
    }
}

fn parse_phonemes_field(val: Option<&JsonValue>, ctx: &str) -> Result<Vec<String>, String> {
    match val {
        None | Some(JsonValue::Null) => Ok(Vec::new()),
        Some(JsonValue::String(s)) => Ok(s.split_ascii_whitespace().map(str::to_string).collect()),
        Some(JsonValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(json_as_str(item, ctx)?.to_string());
            }
            Ok(out)
        }
        Some(_) => Err(format!("Expected string or array of strings for {ctx}")),
    }
}

fn parse_defaults(val: Option<&JsonValue>) -> Result<Defaults, String> {
    let mut defs = Defaults::default();
    let Some(v) = val else { return Ok(defs) };
    if matches!(v, JsonValue::Null) {
        return Ok(defs);
    }
    let obj = json_as_object(v, "defaults")?;
    if let Some(m) = obj_get(obj, "mode") {
        defs.mode = json_as_str(m, "defaults.mode")?.to_string();
    }
    if let Some(a) = obj_get(obj, "auto_pitch") {
        defs.auto_pitch = json_as_bool(a, "defaults.auto_pitch")?;
    }
    if let Some(vib) = obj_get(obj, "vibrato") {
        defs.vibrato = json_as_finite_f64(vib, "defaults.vibrato")?;
    }
    if let Some(br) = obj_get(obj, "breathiness") {
        defs.breathiness = json_as_finite_f64(br, "defaults.breathiness")?;
    }
    if let Some(tn) = obj_get(obj, "tension") {
        defs.tension = json_as_finite_f64(tn, "defaults.tension")?;
    }
    if let Some(g) = obj_get(obj, "gender") {
        defs.gender = json_as_finite_f64(g, "defaults.gender")?;
    }
    Ok(defs)
}

fn parse_note_entry(
    item: &JsonValue,
    bar: i32,
    phrase_lang: &str,
    phrase_mode: &str,
    beats_per_bar: f64,
    ctx: &str,
) -> Result<Note, String> {
    let (beat, dur, pitch_s, lyric_s, attrs): (f64, f64, &str, &str, &[(String, JsonValue)]) =
        match item {
            JsonValue::Array(arr) => {
                if arr.len() < 4 || arr.len() > 5 {
                    return Err(format!(
                        "Invalid tuple note in {ctx}: expected 4 or 5 elements, got {}",
                        arr.len()
                    ));
                }
                let beat = json_as_finite_f64(&arr[0], "note.beat")?;
                let dur = json_as_finite_f64(&arr[1], "note.dur")?;
                let pitch = json_as_str(&arr[2], "note.pitch")?;
                let lyric = json_as_str(&arr[3], "note.lyric")?;
                let attrs = if arr.len() == 5 && !matches!(arr[4], JsonValue::Null) {
                    json_as_object(&arr[4], "note.options")?
                } else {
                    &[]
                };
                (beat, dur, pitch, lyric, attrs)
            }
            JsonValue::Object(obj) => {
                let beat = json_as_finite_f64(
                    obj_get(obj, "beat").ok_or_else(|| format!("Missing 'beat' in {ctx}"))?,
                    "note.beat",
                )?;
                let dur = json_as_finite_f64(
                    obj_get(obj, "dur").ok_or_else(|| format!("Missing 'dur' in {ctx}"))?,
                    "note.dur",
                )?;
                let pitch = json_as_str(
                    obj_get(obj, "pitch").ok_or_else(|| format!("Missing 'pitch' in {ctx}"))?,
                    "note.pitch",
                )?;
                let lyric = json_as_str(
                    obj_get(obj, "lyric").ok_or_else(|| format!("Missing 'lyric' in {ctx}"))?,
                    "note.lyric",
                )?;
                (beat, dur, pitch, lyric, obj.as_slice())
            }
            _ => {
                return Err(format!(
                    "Invalid note entry in {ctx}: expected tuple array or dict object"
                ));
            }
        };

    if beat < 0.0 {
        return Err(format!("Negative note beat ({beat}) in {ctx}"));
    }
    if dur <= 0.0 {
        return Err(format!("Non-positive note duration ({dur}) in {ctx}"));
    }
    let midi = note_name_to_midi(pitch_s)?;
    let opt_lang = match obj_get(attrs, "lang") {
        None | Some(JsonValue::Null) => None,
        Some(v) => Some(json_as_str(v, "note.lang")?.to_ascii_lowercase()),
    };
    let opt_mode = match obj_get(attrs, "mode") {
        None | Some(JsonValue::Null) => None,
        Some(v) => Some(json_as_str(v, "note.mode")?.to_string()),
    };
    let phonemes = parse_phonemes_field(obj_get(attrs, "phonemes"), "note.phonemes")?;
    let vibrato = parse_opt_f64(attrs, "vibrato", "note.vibrato")?;
    let breathiness = parse_opt_f64(attrs, "breathiness", "note.breathiness")?;
    let tension = parse_opt_f64(attrs, "tension", "note.tension")?;
    let gender = parse_opt_f64(attrs, "gender", "note.gender")?;
    let flip_opt = parse_opt_bool(attrs, "flip", "note.flip")?;
    let scoop = parse_opt_bool(attrs, "scoop", "note.scoop")?;
    let gain_db_opt = parse_opt_f64(attrs, "gain_db", "note.gain_db")?;

    let lang = opt_lang.clone().unwrap_or_else(|| phrase_lang.to_string());
    let mode = opt_mode.clone().unwrap_or_else(|| phrase_mode.to_string());

    Ok(Note {
        bar,
        beat,
        duration: dur,
        pitch: pitch_s.trim().to_string(),
        midi,
        lyric: lyric_s.to_string(),
        lang,
        mode,
        phonemes: phonemes.clone(),
        vibrato,
        breathiness,
        tension,
        gender,
        flip: flip_opt.unwrap_or(false),
        scoop,
        gain_db: gain_db_opt.unwrap_or(0.0),
        beats_per_bar,
        options: NoteOptions {
            lang: opt_lang,
            mode: opt_mode,
            phonemes,
            vibrato,
            breathiness,
            tension,
            gender,
            flip: flip_opt,
            scoop,
            gain_db: gain_db_opt,
        },
    })
}

fn parse_score_value(val: &JsonValue) -> Result<Score, String> {
    let root = json_as_object(val, "score root")?;
    let fmt_val = obj_get(root, "format")
        .ok_or_else(|| format!("Missing required 'format' field (expected '{SCORE_FORMAT}')"))?;
    let fmt = json_as_str(fmt_val, "format")?;
    if fmt != SCORE_FORMAT {
        return Err(format!(
            "Unsupported score format: '{fmt}' (expected '{SCORE_FORMAT}')"
        ));
    }
    let title = match obj_get(root, "title") {
        None | Some(JsonValue::Null) => "Untitled".to_string(),
        Some(v) => json_as_str(v, "title")?.to_string(),
    };
    let bpm = match obj_get(root, "bpm") {
        None | Some(JsonValue::Null) => 120.0,
        Some(v) => json_as_pos_f64(v, "bpm")?,
    };
    let time_signature = match obj_get(root, "time_signature") {
        None | Some(JsonValue::Null) => "4/4".to_string(),
        Some(v) => json_as_str(v, "time_signature")?.to_string(),
    };
    let beats_per_bar = parse_time_signature(&time_signature)?;
    let key = match obj_get(root, "key") {
        None | Some(JsonValue::Null) => "C".to_string(),
        Some(v) => json_as_str(v, "key")?.to_string(),
    };
    let voice = match obj_get(root, "voice") {
        None | Some(JsonValue::Null) => String::new(),
        Some(v) => json_as_str(v, "voice")?.to_string(),
    };
    let defaults = parse_defaults(obj_get(root, "defaults"))?;

    let mut tracks = Vec::new();
    let mut track_names = BTreeMap::new();
    if let Some(tracks_val) = obj_get(root, "tracks") {
        if !matches!(tracks_val, JsonValue::Null) {
            let track_arr = json_as_array(tracks_val, "tracks")?;
            for (t_idx, t_val) in track_arr.iter().enumerate() {
                let t_obj = json_as_object(t_val, &format!("tracks[{t_idx}]"))?;
                let name = json_as_str(
                    obj_get(t_obj, "name")
                        .ok_or_else(|| format!("tracks[{t_idx}] missing 'name'"))?,
                    &format!("tracks[{t_idx}].name"),
                )?
                .to_string();
                if name.is_empty() {
                    return Err(format!("tracks[{t_idx}] has empty name"));
                }
                if track_names.insert(name.clone(), t_idx).is_some() {
                    return Err(format!("Duplicate track name '{name}'"));
                }
                let derive_from = match obj_get(t_obj, "derive_from") {
                    None | Some(JsonValue::Null) => None,
                    Some(v) => {
                        let parent = json_as_str(v, &format!("track '{name}'.derive_from"))?;
                        if parent.is_empty() {
                            return Err(format!("track '{name}' has empty derive_from"));
                        }
                        Some(parent.to_string())
                    }
                };
                let mut phrases = Vec::new();
                let mut notes = Vec::new();
                if let Some(ph_val) = obj_get(t_obj, "phrases") {
                    if !matches!(ph_val, JsonValue::Null) {
                        let ph_arr =
                            json_as_array(ph_val, &format!("track '{name}'.phrases"))?;
                        for (p_idx, p_val) in ph_arr.iter().enumerate() {
                            let p_ctx = format!("track '{name}'.phrases[{p_idx}]");
                            let p_obj = json_as_object(p_val, &p_ctx)?;
                            let bar = json_as_i32(
                                obj_get(p_obj, "bar")
                                    .ok_or_else(|| format!("{p_ctx} missing 'bar'"))?,
                                &format!("{p_ctx}.bar"),
                            )?;
                            if bar < 1 {
                                return Err(format!("{p_ctx}.bar must be >= 1 (got {bar})"));
                            }
                            let lang = match obj_get(p_obj, "lang") {
                                None | Some(JsonValue::Null) => "en".to_string(),
                                Some(v) => json_as_str(v, &format!("{p_ctx}.lang"))?
                                    .to_ascii_lowercase(),
                            };
                            let mode = match obj_get(p_obj, "mode") {
                                None | Some(JsonValue::Null) => defaults.mode.clone(),
                                Some(v) => json_as_str(v, &format!("{p_ctx}.mode"))?.to_string(),
                            };
                            let mut phrase_notes = Vec::new();
                            if let Some(n_val) = obj_get(p_obj, "notes") {
                                if !matches!(n_val, JsonValue::Null) {
                                    let n_arr =
                                        json_as_array(n_val, &format!("{p_ctx}.notes"))?;
                                    for (n_idx, item) in n_arr.iter().enumerate() {
                                        let note = parse_note_entry(
                                            item,
                                            bar,
                                            &lang,
                                            &mode,
                                            beats_per_bar,
                                            &format!("{p_ctx}.notes[{n_idx}]"),
                                        )?;
                                        notes.push(note.clone());
                                        phrase_notes.push(note);
                                    }
                                }
                            }
                            phrases.push(Phrase {
                                bar,
                                lang,
                                mode,
                                notes: phrase_notes,
                            });
                        }
                    }
                }
                notes.sort_by(|a, b| {
                    a.bar
                        .cmp(&b.bar)
                        .then_with(|| a.beat.total_cmp(&b.beat))
                });
                if derive_from.is_none() && notes.is_empty() {
                    return Err(format!("Track '{name}' has empty notes"));
                }
                let detune_cents = parse_opt_f64(t_obj, "detune_cents", "track.detune_cents")?
                    .unwrap_or(0.0);
                let delay_ms =
                    parse_opt_f64(t_obj, "delay_ms", "track.delay_ms")?.unwrap_or(0.0);
                let gender_offset =
                    parse_opt_f64(t_obj, "gender_offset", "track.gender_offset")?
                        .unwrap_or(0.0);
                let transpose = match obj_get(t_obj, "transpose") {
                    None | Some(JsonValue::Null) => 0,
                    Some(v) => json_as_i32(v, "track.transpose")?,
                };
                let pan = parse_opt_f64(t_obj, "pan", "track.pan")?.unwrap_or(0.0);
                let gain_db = parse_opt_f64(t_obj, "gain_db", "track.gain_db")?.unwrap_or(0.0);
                tracks.push(Track {
                    name,
                    phrases,
                    notes,
                    derive_from,
                    detune_cents,
                    delay_ms,
                    gender_offset,
                    transpose,
                    pan,
                    gain_db,
                });
            }
        }
    }

    // Validate `derive_from` references exist and contain no cycles.
    for track in &tracks {
        if let Some(parent) = track.derive_from.as_deref() {
            if !track_names.contains_key(parent) {
                return Err(format!(
                    "Track '{}' derive_from references missing track '{parent}'",
                    track.name
                ));
            }
        }
    }
    let mut state = vec![0u8; tracks.len()]; // 0=unvisited, 1=visiting, 2=done
    for start in 0..tracks.len() {
        if state[start] != 0 {
            continue;
        }
        let mut cur = start;
        let mut visited_path = Vec::new();
        loop {
            state[cur] = 1;
            visited_path.push(cur);
            let Some(parent) = tracks[cur].derive_from.as_deref() else {
                break;
            };
            let next = track_names[parent];
            if state[next] == 1 {
                return Err(format!(
                    "derive_from cycle detected involving tracks '{}' and '{parent}'",
                    tracks[cur].name
                ));
            }
            if state[next] == 2 {
                break;
            }
            cur = next;
        }
        for idx in visited_path {
            state[idx] = 2;
        }
    }

    Ok(Score {
        format: fmt.to_string(),
        title,
        bpm,
        time_signature,
        key,
        voice,
        defaults,
        tracks,
    })
}

// ============================================================================
// 9. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const DEMO_OSCORE: &str = r#"
format: opensing/score/v1
title: "Midnight Signal"
bpm: 124
time_signature: "4/4"
key: "Am"
voice: "demo"
defaults:
  mode: "bright"
  vibrato: 0.45
  breathiness: 0.15
  tension: 0.2
  auto_pitch: true
tracks:
  - name: lead
    phrases:
      - bar: 1
        lang: en
        mode: bright
        notes:
          - [0.0, 0.5, "A4", "mid"]
          - [0.5, 0.5, "C5", "night"]
          - [1.0, 0.5, "E5", "sig"]
          - [1.5, 1.0, "D5", "nal", {vibrato: 0.6}]
          - [2.5, 0.5, "C5", "wakes"]
          - [3.0, 1.0, "A4", "stage"]
      - bar: 2
        lang: ja
        mode: power
        notes:
          - [0.0, 0.5, "A4", "ひ"]
          - [0.5, 0.5, "B4", "び"]
          - [1.0, 1.0, "C5", "け"]
          - [2.0, 0.5, "E5", "こ"]
          - [2.5, 1.5, "D5", "え", {vibrato: 0.7}]
  - name: double_l
    derive_from: lead
    detune_cents: -7
    delay_ms: 13
    gender_offset: -0.04
    pan: -0.65
    gain_db: -6.0
  - name: double_r
    derive_from: lead
    detune_cents: 7
    delay_ms: 17
    gender_offset: 0.04
    pan: 0.65
    gain_db: -6.0
"#;

    fn mock_g2p(lyric: &str, lang: &str) -> Vec<String> {
        if lang == "ja" {
            match lyric {
                "ひ" => vec!["h", "i"],
                "び" => vec!["b", "i"],
                "け" => vec!["k", "e"],
                "こ" => vec!["k", "o"],
                "え" => vec!["e"],
                "っ" => vec!["cl"],
                _ => vec!["a"],
            }
            .into_iter()
            .map(str::to_string)
            .collect()
        } else {
            match lyric {
                "mid" => vec!["M", "IH", "D"],
                "night" => vec!["N", "AY", "T"],
                "sig" => vec!["S", "IH", "G"],
                "nal" => vec!["N", "AH", "L"],
                "wakes" => vec!["W", "EY", "K", "S"],
                "stage" => vec!["S", "T", "EY", "JH"],
                _ => vec!["AA"],
            }
            .into_iter()
            .map(str::to_string)
            .collect()
        }
    }

    #[test]
    fn test_demo_oscore_parity_en_ja_and_derived() {
        let score = parse_oscore(DEMO_OSCORE).expect("demo.oscore must parse");
        assert_eq!(score.format, SCORE_FORMAT);
        assert_eq!(score.title, "Midnight Signal");
        assert!((score.bpm - 124.0).abs() < 1e-9);
        assert_eq!(score.time_signature, "4/4");
        assert_eq!(score.key, "Am");
        assert_eq!(score.voice, "demo");
        assert!((score.defaults.tension - 0.2).abs() < 1e-9);
        assert!(score.defaults.auto_pitch);
        assert_eq!(score.tracks.len(), 3);

        let lead = &score.tracks[0];
        assert_eq!(lead.name, "lead");
        assert_eq!(lead.notes.len(), 11);
        assert_eq!(lead.notes[3].vibrato, Some(0.6));
        assert_eq!(lead.notes[6].lang, "ja");
        assert_eq!(lead.notes[6].mode, "power");
        assert_eq!(lead.notes[10].vibrato, Some(0.7));
        assert!((lead.notes[6].start_beat() - 4.0).abs() < 1e-9);

        let dl = &score.tracks[1];
        assert_eq!(dl.derive_from.as_deref(), Some("lead"));
        assert!((dl.detune_cents + 7.0).abs() < 1e-9);
        assert!((dl.delay_ms - 13.0).abs() < 1e-9);
        assert!((dl.pan + 0.65).abs() < 1e-9);
        assert!((dl.gain_db + 6.0).abs() < 1e-9);

        let resolved = score.resolve_track("double_l").expect("resolve double_l");
        assert_eq!(resolved.notes.len(), 11);

        let art = ArticulationTable::default_for_target(48_000.0, 240.0).unwrap();
        let mut arena = ArenaScratch::new();
        let tl = plan_timeline(&lead.notes, score.bpm, &art, PREROLL_SEC, DEFAULT_TAIL_SEC, &mut arena, mock_g2p);

        // 1.0 s preroll -> beat 0 starts at frame 200 (200 * 0.005 = 1.0 s)
        assert_eq!(tl.pitches[0].start, 200);
        // Breath inserted in 1.0 s preroll (>= 0.3 s)
        assert!(tl.phonemes.iter().any(|p| p.token == BREATH));
        // Gapless, non-overlapping spans ending at tl.frames
        assert_eq!(tl.phonemes[0].start, 0);
        assert_eq!(tl.phonemes.last().unwrap().end, tl.frames);
        for w in tl.phonemes.windows(2) {
            assert_eq!(w[0].end, w[1].start, "gap/overlap: {:?} vs {:?}", w[0], w[1]);
            assert!(w[0].end > w[0].start);
        }

        let (sung, rel_pos) = timeline_sung_and_relpos(&tl);
        let (feats, base) = score_features(&sung, &rel_pos, &tl.pitches, art.target_frame_sec);
        assert_eq!(feats.len(), tl.frames as usize);
        assert_eq!(base.len(), tl.frames as usize);
        assert!(feats.iter().flatten().all(|v| v.is_finite()));
        assert!(base.iter().all(|v| v.is_finite()));

        let (flat, _) = score_features_flat(&sung, &rel_pos, &tl.pitches, art.target_frame_sec);
        assert_eq!(flat.len(), 9 * tl.frames as usize);
        assert_eq!(flat[0], feats[0][0]);
        assert_eq!(flat[tl.frames as usize], feats[0][1]);
    }

    #[test]
    fn test_sharp_accidentals_and_dict_notes_and_json_oscore() {
        let yaml = r#"
format: opensing/score/v1 # inline comment
bpm: 120
time_signature: "3/4"
tracks:
  - name: lead
    phrases:
      - bar: 2
        lang: en
        notes:
          - [0.0, 0.5, "F#4", "sharp"] # trailing comment
          - [0.5, 0.5, "C#5", "high", {scoop: true, flip: true, gain_db: -2.5}]
          - beat: 1.0
            dur: 1.0
            pitch: "Bb3"
            lyric: "-"
            phonemes: "K AO F"
"#;
        let s = parse_oscore(yaml).unwrap();
        assert!((s.beats_per_bar() - 3.0).abs() < 1e-9);
        let notes = &s.tracks[0].notes;
        assert_eq!(notes.len(), 3);
        assert_eq!(notes[0].pitch, "F#4");
        assert_eq!(notes[0].midi, 66);
        assert_eq!(notes[1].pitch, "C#5");
        assert_eq!(notes[1].midi, 73);
        assert_eq!(notes[1].scoop, Some(true));
        assert!(notes[1].flip);
        assert_eq!(notes[2].pitch, "Bb3");
        assert_eq!(notes[2].midi, 58);
        assert_eq!(notes[2].phonemes, vec!["K", "AO", "F"]);
        assert!((notes[2].start_beat() - 4.0).abs() < 1e-9);

        let json_score = r#"{
            "format": "opensing/score/v1",
            "bpm": 100,
            "time_signature": "6/8",
            "tracks": [{
                "name": "lead",
                "phrases": [{"bar": 2, "notes": [[1.0, 0.5, "F#4", "mid"]]}]
            }]
        }"#;
        let sj = parse_oscore(json_score).unwrap();
        assert!((sj.tracks[0].notes[0].start_beat() - 4.0).abs() < 1e-9);
        assert_eq!(sj.tracks[0].notes[0].midi, 66);
    }

    #[test]
    fn test_note_name_roundtrip_and_bounds() {
        assert_eq!(note_name_to_midi("C-1").unwrap(), 0);
        assert_eq!(note_name_to_midi("G9").unwrap(), 127);
        assert_eq!(note_name_to_midi("A4").unwrap(), 69);
        assert_eq!(note_name_to_midi("f#4").unwrap(), 66);
        assert_eq!(note_name_to_midi("Bb3").unwrap(), 58);
        assert_eq!(midi_to_note_name(0).unwrap(), "C-1");
        assert_eq!(midi_to_note_name(66).unwrap(), "F#4");
        assert_eq!(midi_to_note_name(127).unwrap(), "G9");
        assert!(note_name_to_midi("G#9").is_err());
        assert!(note_name_to_midi("Cb-1").is_err());
        assert!(note_name_to_midi("H4").is_err());
        assert!(note_name_to_midi("C##4").is_err());
        assert!(midi_to_note_name(-1).is_err());
        assert!(midi_to_note_name(128).is_err());
    }

    #[test]
    fn test_error_rejections() {
        // Non-UTF8
        assert!(parse_oscore_bytes(&[0xFF, 0xFE, 0xFD]).is_err());
        // Missing format
        assert!(parse_oscore("bpm: 120\ntracks: []\n").is_err());
        // Wrong format
        assert!(parse_oscore("format: opensing/score/v9\ntracks: []\n").is_err());
        // Bad BPM
        assert!(parse_oscore("format: opensing/score/v1\nbpm: 0\ntracks: []\n").is_err());
        assert!(parse_oscore("format: opensing/score/v1\nbpm: -120\ntracks: []\n").is_err());
        // Empty track.notes
        let empty_track = "format: opensing/score/v1\ntracks:\n  - name: lead\n    phrases: []\n";
        assert!(parse_oscore(empty_track).unwrap_err().contains("empty notes"));
        // Missing derive_from parent
        let missing_parent = "format: opensing/score/v1\ntracks:\n  - name: dbl\n    derive_from: ghost\n";
        assert!(parse_oscore(missing_parent).unwrap_err().contains("missing track"));
        // derive_from cycle
        let cycle = "format: opensing/score/v1\ntracks:\n  - name: a\n    derive_from: b\n  - name: b\n    derive_from: a\n";
        assert!(parse_oscore(cycle).unwrap_err().contains("cycle"));
        // Self cycle
        let self_cycle = "format: opensing/score/v1\ntracks:\n  - name: a\n    derive_from: a\n";
        assert!(parse_oscore(self_cycle).unwrap_err().contains("cycle"));
        // Malformed YAML: unclosed quote, unclosed bracket, tab indent, trailing comma
        assert!(parse_oscore("format: \"opensing/score/v1\n").is_err());
        assert!(parse_oscore("format: opensing/score/v1\ntracks:\n\t- name: lead\n").is_err());
        assert!(parse_oscore("format: opensing/score/v1\ntracks:\n  - name: lead\n    phrases:\n      - bar: 1\n        notes:\n          - [0.0, 0.5, \"C4\", \"a\"\n").is_err());
        assert!(parse_oscore("format: opensing/score/v1\ntracks:\n  - name: lead\n    phrases:\n      - bar: 1\n        notes:\n          - [0.0, 0.5, \"C4\", \"a\",]\n").is_err());
        // Bad note name
        let bad_pitch = "format: opensing/score/v1\ntracks:\n  - name: lead\n    phrases:\n      - bar: 1\n        notes:\n          - [0.0, 0.5, \"Z9\", \"a\"]\n";
        assert!(parse_oscore(bad_pitch).is_err());
    }

    #[test]
    fn test_articulation_ms_precedence_and_frame_scaling() {
        let voice_json = r#"{
            "sampleRate": 48000,
            "hopSize": 240,
            "articulationMs": {
                "refMs": 500.0,
                "speedExponent": 0.5,
                "joined": {"S": 200.0}
            },
            "articulation": {
                "refFrames": 38.0,
                "joined": {"S": 21.0}
            }
        }"#;
        let art_ms = ArticulationTable::from_voice_json_str(voice_json, 48_000.0, 240.0).unwrap();
        assert!(art_ms.source_is_ms);
        assert!((art_ms.ref_frames - 100.0).abs() < 1e-6); // 500 ms / 5 ms = 100 frames
        assert!((art_ms.joined["S"] - 40.0).abs() < 1e-6); // 200 ms / 5 ms = 40 frames

        // Fallback frame-denominated table scales from default 44100/512 -> 48000/240 (~2.321995x)
        let fr_only = r#"{
            "articulation": {
                "refFrames": 38.0,
                "joined": {"S": 21.0}
            }
        }"#;
        let art_fr = ArticulationTable::from_voice_json_str(fr_only, 48_000.0, 240.0).unwrap();
        assert!(!art_fr.source_is_ms);
        let expect_scale = (512.0 / 44_100.0) / (240.0 / 48_000.0);
        assert!((art_fr.ref_frames - 38.0 * expect_scale).abs() < 1e-6);
        assert!((art_fr.joined["S"] - 21.0 * expect_scale).abs() < 1e-6);
        assert_eq!(art_fr.breath_frames, (16.0 * expect_scale).round() as i32);
    }

    #[test]
    fn test_breath_threshold_0_3s_and_preroll() {
        let art = ArticulationTable::default_for_target(48_000.0, 240.0).unwrap();
        let make_note = |bar: i32, beat: f64, dur: f64, lyric: &str| Note {
            bar,
            beat,
            duration: dur,
            pitch: "A4".to_string(),
            midi: 69,
            lyric: lyric.to_string(),
            lang: "en".to_string(),
            mode: "bright".to_string(),
            phonemes: vec!["AA".to_string()],
            vibrato: None,
            breathiness: None,
            tension: None,
            gender: None,
            flip: false,
            scoop: None,
            gain_db: 0.0,
            beats_per_bar: 4.0,
            options: NoteOptions::default(),
        };
        let mut arena = ArenaScratch::new();
        // BPM 60 -> 1 beat = 1.0 s.
        // Note 0: [0.0, 0.5] -> 0.25 s rest -> NO breath after note 0 (only preroll AP).
        let short_rest = vec![make_note(1, 0.0, 0.5, "ah"), make_note(1, 0.75, 0.5, "ah")];
        let tl_short = plan_timeline(&short_rest, 60.0, &art, PREROLL_SEC, 0.5, &mut arena, mock_g2p);
        let ap_short = tl_short.phonemes.iter().filter(|p| p.token == BREATH).count();
        assert_eq!(ap_short, 1, "only preroll breath expected for 0.25s rest");

        // Note 0: [0.0, 0.5] -> 0.35 s rest (>= 0.3 s) -> breath MUST be inserted before note 1!
        let long_rest = vec![make_note(1, 0.0, 0.5, "ah"), make_note(1, 0.85, 0.5, "ah")];
        let tl_long = plan_timeline(&long_rest, 60.0, &art, PREROLL_SEC, 0.5, &mut arena, mock_g2p);
        let ap_long = tl_long.phonemes.iter().filter(|p| p.token == BREATH).count();
        assert_eq!(ap_long, 2, "preroll + rest >= 0.3s breath expected");
        for w in tl_long.phonemes.windows(2) {
            assert_eq!(w[0].end, w[1].start);
        }
    }

    #[test]
    fn test_continuation_geminate_chain_and_arena_reuse() {
        let yaml = r#"
format: opensing/score/v1
bpm: 120
tracks:
  - name: lead
    phrases:
      - bar: 1
        lang: ja
        notes:
          - [0.0, 0.5, 'C#5', "ひ"]
          - [0.5, 0.5, F#4, "-"]
          - [1.0, 0.5, "A4", "っ"]
          - [1.5, 1.0, "B4", "け"]
  - name: hop1
    derive_from: lead
    transpose: 2
    delay_ms: 10
    gain_db: -3
  - name: hop2
    derive_from: hop1
    transpose: -5
    delay_ms: 5
    gain_db: -1.5
"#;
        let score = parse_oscore(yaml).expect("parse chain yaml");
        assert_eq!(score.tracks[0].notes[0].midi, 73); // single-quoted 'C#5'
        assert_eq!(score.tracks[0].notes[1].midi, 66); // unquoted F#4
        let h2 = score.resolve_track("hop2").expect("resolve 2-hop derive_from");
        assert_eq!(h2.transpose, -3);
        assert!((h2.delay_ms - 15.0).abs() < 1e-9);
        assert!((h2.gain_db + 4.5).abs() < 1e-9);
        assert_eq!(h2.notes[0].midi, 70);

        let art = ArticulationTable::default_for_target(48_000.0, 240.0).unwrap();
        let mut arena = ArenaScratch::new();
        let mut tl1 = Timeline::default();
        plan_timeline_into(&score.tracks[0].notes, score.bpm, &art, PREROLL_SEC, 0.4, &mut arena, &mut tl1, |lyric, lang, buf| {
            buf.extend(mock_g2p(lyric, lang));
        });
        // Continuation `-` merges two pitches into one vowel syllable; `っ` holds next consonant.
        assert_eq!(tl1.pitches.len(), 3, "expected 2 merged pitches + 1 post-geminate pitch");
        assert_eq!(tl1.pitches[0].midi, 73);
        assert_eq!(tl1.pitches[1].midi, 66);
        assert_eq!(tl1.pitches[2].midi, 71);
        for w in tl1.phonemes.windows(2) {
            assert_eq!(w[0].end, w[1].start);
        }

        // Reuse arena + timeline: identical output & stable capacity.
        let cap_before = tl1.phonemes.capacity();
        let snapshot = tl1.clone();
        plan_timeline_into(&score.tracks[0].notes, score.bpm, &art, PREROLL_SEC, 0.4, &mut arena, &mut tl1, |lyric, lang, buf| {
            buf.extend(mock_g2p(lyric, lang));
        });
        assert_eq!(tl1, snapshot);
        assert_eq!(tl1.phonemes.capacity(), cap_before);

        // Verify score_features incoming/outgoing interval channels (5 & 6)
        let (sung, rel_pos) = timeline_sung_and_relpos(&tl1);
        let (feats, _) = score_features(&sung, &rel_pos, &tl1.pitches, art.target_frame_sec);
        let mid1 = ((tl1.pitches[1].start + tl1.pitches[1].end) / 2) as usize;
        assert!((feats[mid1][5] - (-7.0 / 12.0)).abs() < 1e-5);
        assert!((feats[mid1][6] - (5.0 / 12.0)).abs() < 1e-5);
        let p0_start = tl1.pitches[0].start as usize;
        assert!(feats[p0_start][7] > 0.0 && feats[p0_start][7] <= 1.0);
        let p_last_end = (tl1.pitches[2].end - 1) as usize;
        assert!((feats[p_last_end][8] - 1.0).abs() < 1e-5);

        // 3-hop cycle rejected
        let cyc3 = "format: opensing/score/v1\ntracks:\n  - name: a\n    derive_from: b\n  - name: b\n    derive_from: c\n  - name: c\n    derive_from: a\n";
        assert!(parse_oscore(cyc3).unwrap_err().contains("cycle"));
    }
}
