//! Inline Skyrim-style NPC dialogue and singing markup parser + router.
//!
//! Hard-locks [`NpcMode::Speak`] as the default so NPCs cannot accidentally sing.
//! Singing is entered **only** on explicit, properly closed delimiters:
//! - UTF-8 `♪` (`U+266A`) ... `♪`
//! - UTF-8 `♫` (`U+266B`) ... `♫`
//! - ASCII `<sing>...</sing>` (case-insensitive)
//!
//! An unclosed singing delimiter emits a warning and fails safe to
//! [`NpcSegmentKind::Speak`].
//!
//! Zero external dependencies (stdlib only). Zero panics on untrusted input.

/// Explicit vocal synthesis mode. Defaults strictly to [`NpcMode::Speak`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum NpcMode {
    #[default]
    Speak,
    Sing,
}

/// Non-verbal vocal cue emitted inline in dialogue scripts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NonVerbalCue {
    Sigh,
    Laugh,
    Gasp,
    Cough,
    Pant,
    Hum,
    Breath,
}

impl NonVerbalCue {
    /// Canonical lowercase identifier.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Sigh => "sigh",
            Self::Laugh => "laugh",
            Self::Gasp => "gasp",
            Self::Cough => "cough",
            Self::Pant => "pant",
            Self::Hum => "hum",
            Self::Breath => "breath",
        }
    }
}

/// Procedural singing mood preset for ballad generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SingMood {
    #[default]
    Tavern,
    Lullaby,
    Lament,
    Shanty,
    Dirge,
    March,
    Rogue,
}

impl SingMood {
    /// Lossy, case-insensitive mood parser ignoring spaces, hyphens, and underscores.
    pub fn from_str_lossy(s: &str) -> Option<Self> {
        let mut norm = String::with_capacity(s.len());
        for ch in s.trim().chars() {
            if !matches!(ch, ' ' | '\t' | '_' | '-') {
                for lc in ch.to_lowercase() {
                    norm.push(lc);
                }
            }
        }
        match norm.as_str() {
            "tavern" => Some(Self::Tavern),
            "lullaby" => Some(Self::Lullaby),
            "lament" => Some(Self::Lament),
            "shanty" | "seashanty" => Some(Self::Shanty),
            "dirge" => Some(Self::Dirge),
            "march" => Some(Self::March),
            "rogue" => Some(Self::Rogue),
            _ => None,
        }
    }

    /// Canonical lowercase identifier.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Tavern => "tavern",
            Self::Lullaby => "lullaby",
            Self::Lament => "lament",
            Self::Shanty => "shanty",
            Self::Dirge => "dirge",
            Self::March => "march",
            Self::Rogue => "rogue",
        }
    }
}

#[inline]
fn clamp_finite(v: f32, default: f32, min: f32, max: f32) -> f32 {
    if v.is_nan() {
        default
    } else if v.is_infinite() {
        if v.is_sign_positive() {
            max
        } else {
            min
        }
    } else {
        v.clamp(min, max)
    }
}

/// Acoustic & acting telemetry carried alongside each parsed NPC segment.
#[derive(Clone, Debug, PartialEq)]
pub struct NpcTelemetry {
    /// Breathiness amount (`0.0..=1.0`, default `0.0`).
    pub breathiness: f32,
    /// Vocal cord tension (`0.0..=1.0`, default `0.5`).
    pub tension: f32,
    /// Speaking/singing pace multiplier (`0.4..=2.2`, default `1.0`).
    pub pace: f32,
    /// Pitch shift in semitones (`-12.0..=12.0`, default `0.0`).
    pub pitch_shift_st: f32,
    /// Overall vocal energy (`0.0..=1.5`, default `0.8`).
    pub energy: f32,
    /// Whisper intensity (`0.0..=1.0`, default `0.0`).
    pub whisper: f32,
    /// Shout intensity (`0.0..=1.0`, default `0.0`).
    pub shout: f32,
    /// Fatigue level (`0.0..=1.0`, default `0.0`).
    pub fatigue: f32,
    /// Intoxication level (`0.0..=1.0`, default `0.0`).
    pub intoxication: f32,
    /// Sadness level (`0.0..=1.0`, default `0.0`).
    pub sadness: f32,
    /// Anger level (`0.0..=1.0`, default `0.0`).
    pub anger: f32,
    /// Joy level (`0.0..=1.0`, default `0.0`).
    pub joy: f32,
}

impl Default for NpcTelemetry {
    fn default() -> Self {
        Self {
            breathiness: 0.0,
            tension: 0.5,
            pace: 1.0,
            pitch_shift_st: 0.0,
            energy: 0.8,
            whisper: 0.0,
            shout: 0.0,
            fatigue: 0.0,
            intoxication: 0.0,
            sadness: 0.0,
            anger: 0.0,
            joy: 0.0,
        }
    }
}

impl NpcTelemetry {
    /// Returns a sanitized copy with every field finite and clamped to its legal range.
    /// `NaN` values fall back to [`Default`] values; `±inf` clamp to range bounds.
    pub fn clamped(&self) -> Self {
        let d = Self::default();
        Self {
            breathiness: clamp_finite(self.breathiness, d.breathiness, 0.0, 1.0),
            tension: clamp_finite(self.tension, d.tension, 0.0, 1.0),
            pace: clamp_finite(self.pace, d.pace, 0.4, 2.2),
            pitch_shift_st: clamp_finite(self.pitch_shift_st, d.pitch_shift_st, -12.0, 12.0),
            energy: clamp_finite(self.energy, d.energy, 0.0, 1.5),
            whisper: clamp_finite(self.whisper, d.whisper, 0.0, 1.0),
            shout: clamp_finite(self.shout, d.shout, 0.0, 1.0),
            fatigue: clamp_finite(self.fatigue, d.fatigue, 0.0, 1.0),
            intoxication: clamp_finite(self.intoxication, d.intoxication, 0.0, 1.0),
            sadness: clamp_finite(self.sadness, d.sadness, 0.0, 1.0),
            anger: clamp_finite(self.anger, d.anger, 0.0, 1.0),
            joy: clamp_finite(self.joy, d.joy, 0.0, 1.0),
        }
    }

    /// Serializes clamped telemetry as a compact JSON object without external crates.
    pub fn to_json(&self) -> String {
        let c = self.clamped();
        format!(
            "{{\"breathiness\":{:.4},\"tension\":{:.4},\"pace\":{:.4},\"pitch_shift_st\":{:.4},\"energy\":{:.4},\"whisper\":{:.4},\"shout\":{:.4},\"fatigue\":{:.4},\"intoxication\":{:.4},\"sadness\":{:.4},\"anger\":{:.4},\"joy\":{:.4}}}",
            c.breathiness,
            c.tension,
            c.pace,
            c.pitch_shift_st,
            c.energy,
            c.whisper,
            c.shout,
            c.fatigue,
            c.intoxication,
            c.sadness,
            c.anger,
            c.joy
        )
    }
}

/// Optional melodic/mood directive parsed from `[...]` right after a singing opener.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct SingDirective {
    pub mood: Option<SingMood>,
    pub scale: Option<String>,
    pub bpm: Option<f32>,
    pub notes_midi: Vec<i32>,
    pub seed_key: Option<String>,
}

/// Payload for a single parsed dialogue/singing/cue segment.
#[derive(Clone, Debug, PartialEq)]
pub enum NpcSegmentKind {
    Speak {
        text: String,
    },
    Sing {
        text: String,
        directive: SingDirective,
    },
    NonVerbal {
        cue: NonVerbalCue,
        intensity: f32,
    },
    Pause {
        seconds: f32,
    },
}

/// Ordered segment emitted by [`parse_npc_script`].
#[derive(Clone, Debug, PartialEq)]
pub struct NpcSegment {
    pub index: usize,
    pub kind: NpcSegmentKind,
    pub telemetry: NpcTelemetry,
}

/// Full result of parsing an NPC markup script.
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedNpcScript {
    pub segments: Vec<NpcSegment>,
    pub warnings: Vec<String>,
}

impl ParsedNpcScript {
    /// Returns `true` if at least one explicit [`NpcSegmentKind::Sing`] segment was emitted.
    pub fn has_singing(&self) -> bool {
        self.segments
            .iter()
            .any(|s| matches!(s.kind, NpcSegmentKind::Sing { .. }))
    }

    /// Number of [`NpcSegmentKind::Speak`] segments.
    pub fn speak_segment_count(&self) -> usize {
        self.segments
            .iter()
            .filter(|s| matches!(s.kind, NpcSegmentKind::Speak { .. }))
            .count()
    }

    /// Number of [`NpcSegmentKind::Sing`] segments.
    pub fn sing_segment_count(&self) -> usize {
        self.segments
            .iter()
            .filter(|s| matches!(s.kind, NpcSegmentKind::Sing { .. }))
            .count()
    }
}

const KNOWN_SCALES: &[&str] = &[
    "dorian",
    "minor",
    "major",
    "pentatonic",
    "phrygian",
    "mixolydian",
    "blues",
    "aeolian",
    "ionian",
    "lydian",
    "locrian",
    "harmonic_minor",
    "melodic_minor",
];

/// Parses a note name (`C4`, `D#4`, `Eb4`, `Bb3`, `F#5`) or raw MIDI integer (`36..=96`).
///
/// Returned MIDI values are always clamped to `24..=96`. Malformed strings and wildly
/// out-of-range numbers return `None` without panicking.
pub fn parse_note_token(tok: &str) -> Option<i32> {
    let s = tok.trim();
    if s.is_empty() {
        return None;
    }

    // Raw integer MIDI path (parsed as i64 to avoid overflow panic on huge strings).
    if s.chars()
        .all(|c| c.is_ascii_digit() || c == '-' || c == '+')
    {
        let n = s.parse::<i64>().ok()?;
        if (0..=127).contains(&n) {
            return Some((n as i32).clamp(24, 96));
        }
        return None;
    }

    let mut chars = s.chars();
    let letter = chars.next()?;
    let base_semi = match letter.to_ascii_uppercase() {
        'C' => 0,
        'D' => 2,
        'E' => 4,
        'F' => 5,
        'G' => 7,
        'A' => 9,
        'B' => 11,
        _ => return None,
    };

    let rest = chars.as_str();
    let mut rest_chars = rest.chars();
    let (accidental, octave_str) = match rest_chars.next() {
        Some('#') | Some('♯') => (1, rest_chars.as_str()),
        Some('b') | Some('♭') => (-1, rest_chars.as_str()),
        Some(_) => (0, rest),
        None => return None,
    };

    if octave_str.is_empty()
        || !octave_str
            .chars()
            .all(|c| c.is_ascii_digit() || c == '-')
    {
        return None;
    }
    let octave = octave_str.parse::<i32>().ok()?;
    if !(-2..=10).contains(&octave) {
        return None;
    }

    let midi = (octave + 1)
        .checked_mul(12)?
        .checked_add(base_semi + accidental)?;
    Some(midi.clamp(24, 96))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SingDelim {
    NoteChar,
    XmlTag,
}

/// Checks if `s` starts at byte 0 with `<tag>` (ASCII case-insensitive). Returns byte length.
fn match_ascii_tag(s: &str, tag: &str) -> Option<usize> {
    if s.len() < tag.len() {
        return None;
    }
    let prefix = s.get(..tag.len())?;
    if prefix.eq_ignore_ascii_case(tag) {
        Some(tag.len())
    } else {
        None
    }
}

/// Strips optional matching single/double quotes around a token.
fn strip_quotes(s: &str) -> &str {
    let t = s.trim();
    if t.len() >= 2 {
        let bytes = t.as_bytes();
        if (bytes[0] == b'"' && bytes[t.len() - 1] == b'"')
            || (bytes[0] == b'\'' && bytes[t.len() - 1] == b'\'')
        {
            return t.get(1..t.len() - 1).unwrap_or(t).trim();
        }
    }
    t
}

/// Finds closing delimiter for a singing block starting immediately after the opener.
/// Returns `(content_end_offset, after_closer_offset)`.
fn find_sing_closer(s: &str, delim: SingDelim) -> Option<(usize, usize)> {
    match delim {
        SingDelim::NoteChar => {
            for (idx, ch) in s.char_indices() {
                if ch == '♪' || ch == '♫' {
                    return Some((idx, idx + ch.len_utf8()));
                }
            }
            None
        }
        SingDelim::XmlTag => {
            let mut idx = 0usize;
            while let Some(rel) = s.get(idx..).and_then(|tail| tail.find('<')) {
                let pos = idx + rel;
                if let Some(len) = s.get(pos..).and_then(|tail| match_ascii_tag(tail, "</sing>")) {
                    return Some((pos, pos + len));
                }
                idx = pos + 1;
            }
            None
        }
    }
}

/// Strips a leading `[...]` directive block if present right after a singing opener.
/// Returns `(optional_directive_str, remaining_text, unclosed_bracket)`.
fn split_leading_directive(s: &str) -> (Option<&str>, &str, bool) {
    let trimmed_start = s.trim_start();
    if let Some(after_open) = trimmed_start.strip_prefix('[') {
        if let Some(close_idx) = after_open.find(']') {
            let dir_str = after_open.get(..close_idx).unwrap_or("");
            let rest = after_open.get(close_idx + 1..).unwrap_or("");
            (Some(dir_str), rest, false)
        } else {
            (None, trimmed_start, true)
        }
    } else {
        (None, s, false)
    }
}

/// Fast fail-safe check returning `true` only when `input` contains a properly closed,
/// non-empty explicit singing span (`♪...♪`, `♫...♫`, or `<sing>...</sing>`).
pub fn has_unambiguous_sing_markup(input: &str) -> bool {
    let mut pos = 0usize;
    while pos < input.len() {
        let Some(tail) = input.get(pos..) else {
            break;
        };
        let Some(ch) = tail.chars().next() else {
            break;
        };
        let delim_opt = if ch == '♪' || ch == '♫' {
            Some((SingDelim::NoteChar, ch.len_utf8()))
        } else if ch == '<' {
            match_ascii_tag(tail, "<sing>").map(|len| (SingDelim::XmlTag, len))
        } else {
            None
        };

        if let Some((delim, open_len)) = delim_opt {
            let after_open = input.get(pos + open_len..).unwrap_or("");
            if let Some((end_rel, after_close_rel)) = find_sing_closer(after_open, delim) {
                let inner = after_open.get(..end_rel).unwrap_or("");
                let (_, lyric_raw, _) = split_leading_directive(inner);
                if !lyric_raw.trim().is_empty() {
                    return true;
                }
                pos += open_len + after_close_rel;
                continue;
            }
            // Unclosed singing delimiter fails safe to Speak.
            return false;
        }
        pos += ch.len_utf8();
    }
    false
}

fn parse_sing_directive(raw: &str, warnings: &mut Vec<String>) -> SingDirective {
    let mut dir = SingDirective::default();
    for part in raw.split(|c: char| c.is_ascii_whitespace() || c == ';') {
        let tok = part.trim();
        if tok.is_empty() {
            continue;
        }
        if let Some((k_raw, v_raw)) = tok.split_once('=') {
            let key = k_raw.trim().to_ascii_lowercase();
            let val = strip_quotes(v_raw);
            match key.as_str() {
                "mood" => match SingMood::from_str_lossy(val) {
                    Some(m) => dir.mood = Some(m),
                    None => warnings.push(format!("unknown sing mood '{}'; ignored", val)),
                },
                "scale" => {
                    let sc = val.trim().to_ascii_lowercase();
                    if sc.is_empty() {
                        warnings.push("empty sing scale; ignored".to_string());
                    } else {
                        if !KNOWN_SCALES.contains(&sc.as_str()) {
                            warnings.push(format!("unrecognized sing scale '{}'; kept as-is", sc));
                        }
                        dir.scale = Some(sc);
                    }
                }
                "bpm" => match val.parse::<f32>() {
                    Ok(v) if v.is_finite() => dir.bpm = Some(v.clamp(40.0, 220.0)),
                    _ => warnings.push(format!("invalid sing bpm '{}'; ignored", val)),
                },
                "notes" | "midi" => {
                    for note_tok in val.split(',') {
                        let nt = note_tok.trim();
                        if nt.is_empty() {
                            continue;
                        }
                        match parse_note_token(nt) {
                            Some(m) => dir.notes_midi.push(m),
                            None => warnings.push(format!("invalid note token '{}'; skipped", nt)),
                        }
                    }
                }
                "seed" | "seed_key" => {
                    if !val.is_empty() {
                        dir.seed_key = Some(val.to_string());
                    }
                }
                _ => warnings.push(format!("unknown sing directive key '{}'; skipped", key)),
            }
        } else if let Some(m) = SingMood::from_str_lossy(tok) {
            dir.mood = Some(m);
        } else {
            warnings.push(format!("unknown sing directive token '{}'; skipped", tok));
        }
    }
    dir
}

fn parse_finite_f32(val: &str) -> Option<f32> {
    let v = val.trim().parse::<f32>().ok()?;
    if v.is_finite() {
        Some(v)
    } else {
        None
    }
}

fn parse_optional_intensity(val: Option<&str>, default: f32, tag_name: &str, warnings: &mut Vec<String>) -> f32 {
    match val {
        None => default,
        Some(v) => match parse_finite_f32(v) {
            Some(n) => n.clamp(0.0, 1.0),
            None => {
                warnings.push(format!(
                    "invalid intensity '{}' for [{}]; using default {:.2}",
                    v, tag_name, default
                ));
                default
            }
        },
    }
}

enum TagAction {
    TelemetryUpdated,
    EmitNonVerbal { cue: NonVerbalCue, intensity: f32 },
    EmitPause { seconds: f32 },
    Skipped,
}

fn apply_inline_tag(
    raw_tag: &str,
    current: &mut NpcTelemetry,
    base: &NpcTelemetry,
    warnings: &mut Vec<String>,
) -> TagAction {
    let trimmed = raw_tag.trim();
    if trimmed.is_empty() {
        warnings.push("empty inline tag '[]'; skipped".to_string());
        return TagAction::Skipped;
    }

    let (key_raw, val_opt) = match trimmed.split_once('=') {
        Some((k, v)) => (k.trim(), Some(strip_quotes(v))),
        None => (trimmed, None),
    };
    let key = key_raw.to_ascii_lowercase();

    match key.as_str() {
        // Resets
        "normal" | "reset" => {
            *current = base.clamped();
            TagAction::TelemetryUpdated
        }

        // Delivery modes
        "whisper" => {
            let k = parse_optional_intensity(val_opt, 0.85, &key, warnings);
            current.whisper = k;
            current.shout = 0.0;
            current.breathiness = current.breathiness.max(0.45 * k);
            current.energy = current.energy.min(0.45 + 0.35 * (1.0 - k));
            *current = current.clamped();
            TagAction::TelemetryUpdated
        }
        "shout" | "yell" => {
            let k = parse_optional_intensity(val_opt, 0.9, &key, warnings);
            current.shout = k;
            current.whisper = 0.0;
            current.energy = current.energy.max(0.9 + 0.55 * k);
            current.tension = current.tension.max(0.6 + 0.35 * k);
            *current = current.clamped();
            TagAction::TelemetryUpdated
        }

        // Acting / emotional presets
        "tired" => {
            let k = parse_optional_intensity(val_opt, 0.75, &key, warnings);
            current.fatigue = current.fatigue.max(k);
            current.breathiness = current.breathiness.max(0.35 * k);
            current.pace = (current.pace - 0.18 * k).min(current.pace);
            current.energy = (current.energy - 0.25 * k).min(current.energy);
            *current = current.clamped();
            TagAction::TelemetryUpdated
        }
        "injured" => {
            let k = parse_optional_intensity(val_opt, 0.8, &key, warnings);
            current.fatigue = current.fatigue.max(k);
            current.tension = current.tension.max(0.55 + 0.3 * k);
            current.breathiness = current.breathiness.max(0.55 * k);
            current.pace -= 0.15 * k;
            current.energy -= 0.2 * k;
            *current = current.clamped();
            TagAction::TelemetryUpdated
        }
        "drunk" => {
            let k = parse_optional_intensity(val_opt, 0.75, &key, warnings);
            current.intoxication = current.intoxication.max(k);
            current.pace -= 0.15 * k;
            current.tension = (current.tension - 0.2 * k).max(0.1);
            *current = current.clamped();
            TagAction::TelemetryUpdated
        }
        "angry" => {
            let k = parse_optional_intensity(val_opt, 0.8, &key, warnings);
            current.anger = current.anger.max(k);
            current.tension = current.tension.max(0.6 + 0.35 * k);
            current.energy = current.energy.max(0.9 + 0.35 * k);
            current.sadness *= 1.0 - 0.6 * k;
            current.joy *= 1.0 - 0.8 * k;
            *current = current.clamped();
            TagAction::TelemetryUpdated
        }
        "sad" => {
            let k = parse_optional_intensity(val_opt, 0.8, &key, warnings);
            current.sadness = current.sadness.max(k);
            current.energy -= 0.25 * k;
            current.pace -= 0.15 * k;
            current.pitch_shift_st -= 1.5 * k;
            current.anger *= 1.0 - 0.6 * k;
            current.joy *= 1.0 - 0.85 * k;
            *current = current.clamped();
            TagAction::TelemetryUpdated
        }
        "happy" => {
            let k = parse_optional_intensity(val_opt, 0.8, &key, warnings);
            current.joy = current.joy.max(k);
            current.energy = current.energy.max(0.8 + 0.25 * k);
            current.pace = (current.pace + 0.08 * k).min(2.2);
            current.pitch_shift_st += 1.0 * k;
            current.sadness *= 1.0 - 0.8 * k;
            current.anger *= 1.0 - 0.7 * k;
            *current = current.clamped();
            TagAction::TelemetryUpdated
        }
        "excited" => {
            let k = parse_optional_intensity(val_opt, 0.85, &key, warnings);
            current.joy = current.joy.max(0.8 * k);
            current.energy = current.energy.max(0.9 + 0.4 * k);
            current.pace = (current.pace + 0.22 * k).min(2.2);
            current.tension = current.tension.max(0.55 + 0.25 * k);
            current.pitch_shift_st += 1.8 * k;
            current.sadness *= 1.0 - 0.8 * k;
            current.fatigue *= 1.0 - 0.5 * k;
            *current = current.clamped();
            TagAction::TelemetryUpdated
        }
        "calm" => {
            let k = parse_optional_intensity(val_opt, 0.7, &key, warnings);
            current.tension *= 1.0 - 0.55 * k;
            current.anger *= 1.0 - 0.8 * k;
            current.shout *= 1.0 - 0.9 * k;
            current.pace = current.pace + (0.95 - current.pace) * 0.5 * k;
            current.energy = current.energy + (0.65 - current.energy) * 0.5 * k;
            *current = current.clamped();
            TagAction::TelemetryUpdated
        }
        "scared" => {
            let k = parse_optional_intensity(val_opt, 0.8, &key, warnings);
            current.tension = current.tension.max(0.7 + 0.25 * k);
            current.breathiness = current.breathiness.max(0.45 * k);
            current.pace = (current.pace + 0.2 * k).min(2.2);
            current.pitch_shift_st += 2.0 * k;
            *current = current.clamped();
            TagAction::TelemetryUpdated
        }

        // Numeric telemetry tags
        "pace" => match val_opt.and_then(parse_finite_f32) {
            Some(v) => {
                current.pace = v.clamp(0.4, 2.2);
                TagAction::TelemetryUpdated
            }
            None => {
                warnings.push(format!("invalid [{}] tag; skipped", trimmed));
                TagAction::Skipped
            }
        },
        "pitch" | "pitch_shift" | "pitch_shift_st" => match val_opt.and_then(parse_finite_f32) {
            Some(v) => {
                current.pitch_shift_st = v.clamp(-12.0, 12.0);
                TagAction::TelemetryUpdated
            }
            None => {
                warnings.push(format!("invalid [{}] tag; skipped", trimmed));
                TagAction::Skipped
            }
        },
        "breathiness" => match val_opt.and_then(parse_finite_f32) {
            Some(v) => {
                current.breathiness = v.clamp(0.0, 1.0);
                TagAction::TelemetryUpdated
            }
            None => {
                warnings.push(format!("invalid [{}] tag; skipped", trimmed));
                TagAction::Skipped
            }
        },
        "breath" => {
            // Bare `[breath]` emits NonVerbalCue::Breath; `[breath=0.7]` sets breathiness telemetry.
            if let Some(v_str) = val_opt {
                match parse_finite_f32(v_str) {
                    Some(v) => {
                        current.breathiness = v.clamp(0.0, 1.0);
                        TagAction::TelemetryUpdated
                    }
                    None => {
                        warnings.push(format!("invalid [{}] tag; skipped", trimmed));
                        TagAction::Skipped
                    }
                }
            } else {
                TagAction::EmitNonVerbal {
                    cue: NonVerbalCue::Breath,
                    intensity: 0.7,
                }
            }
        }
        "tension" => match val_opt.and_then(parse_finite_f32) {
            Some(v) => {
                current.tension = v.clamp(0.0, 1.0);
                TagAction::TelemetryUpdated
            }
            None => {
                warnings.push(format!("invalid [{}] tag; skipped", trimmed));
                TagAction::Skipped
            }
        },
        "energy" => match val_opt.and_then(parse_finite_f32) {
            Some(v) => {
                current.energy = v.clamp(0.0, 1.5);
                TagAction::TelemetryUpdated
            }
            None => {
                warnings.push(format!("invalid [{}] tag; skipped", trimmed));
                TagAction::Skipped
            }
        },

        // Pause
        "pause" => {
            let secs = match val_opt {
                None => 0.4,
                Some(v) => match parse_finite_f32(v) {
                    Some(n) => n.clamp(0.02, 5.0),
                    None => {
                        warnings.push(format!("invalid pause duration '{}'; skipped", v));
                        return TagAction::Skipped;
                    }
                },
            };
            TagAction::EmitPause { seconds: secs }
        }

        // Non-verbal cues
        "sigh" => TagAction::EmitNonVerbal {
            cue: NonVerbalCue::Sigh,
            intensity: parse_optional_intensity(val_opt, 0.7, &key, warnings),
        },
        "laugh" => TagAction::EmitNonVerbal {
            cue: NonVerbalCue::Laugh,
            intensity: parse_optional_intensity(val_opt, 0.7, &key, warnings),
        },
        "chuckle" => TagAction::EmitNonVerbal {
            cue: NonVerbalCue::Laugh,
            intensity: parse_optional_intensity(val_opt, 0.45, &key, warnings),
        },
        "gasp" => TagAction::EmitNonVerbal {
            cue: NonVerbalCue::Gasp,
            intensity: parse_optional_intensity(val_opt, 0.75, &key, warnings),
        },
        "cough" => TagAction::EmitNonVerbal {
            cue: NonVerbalCue::Cough,
            intensity: parse_optional_intensity(val_opt, 0.7, &key, warnings),
        },
        "pant" => TagAction::EmitNonVerbal {
            cue: NonVerbalCue::Pant,
            intensity: parse_optional_intensity(val_opt, 0.7, &key, warnings),
        },
        "hum" => TagAction::EmitNonVerbal {
            cue: NonVerbalCue::Hum,
            intensity: parse_optional_intensity(val_opt, 0.65, &key, warnings),
        },

        _ => {
            warnings.push(format!("unknown inline tag '[{}]'; skipped", trimmed));
            TagAction::Skipped
        }
    }
}

fn push_segment(segments: &mut Vec<NpcSegment>, kind: NpcSegmentKind, telemetry: &NpcTelemetry) {
    let index = segments.len();
    segments.push(NpcSegment {
        index,
        kind,
        telemetry: telemetry.clamped(),
    });
}

fn flush_speak(buf: &mut String, segments: &mut Vec<NpcSegment>, telemetry: &NpcTelemetry) {
    let trimmed = buf.trim();
    if !trimmed.is_empty() {
        push_segment(
            segments,
            NpcSegmentKind::Speak {
                text: trimmed.to_string(),
            },
            telemetry,
        );
    }
    buf.clear();
}

/// Parses an inline Skyrim-style NPC script into ordered synthesis segments.
///
/// Defaults strictly to [`NpcMode::Speak`]. Only explicit, closed singing spans
/// (`♪...♪`, `♫...♫`, `<sing>...</sing>`) produce [`NpcSegmentKind::Sing`].
pub fn parse_npc_script(input: &str, base_telemetry: &NpcTelemetry) -> ParsedNpcScript {
    let base = base_telemetry.clamped();
    let mut current = base.clone();
    let mut segments = Vec::new();
    let mut warnings = Vec::new();
    let mut speak_buf = String::new();
    let mut pos = 0usize;

    while pos < input.len() {
        let Some(tail) = input.get(pos..) else {
            break;
        };
        let Some(ch) = tail.chars().next() else {
            break;
        };

        // 1. Singing block openers
        let sing_open = if ch == '♪' || ch == '♫' {
            Some((SingDelim::NoteChar, ch.len_utf8()))
        } else if ch == '<' {
            if let Some(len) = match_ascii_tag(tail, "<sing>") {
                Some((SingDelim::XmlTag, len))
            } else if let Some(len) = match_ascii_tag(tail, "</sing>") {
                warnings.push("unexpected closing '</sing>' tag; skipped".to_string());
                pos += len;
                continue;
            } else {
                None
            }
        } else {
            None
        };

        if let Some((delim, open_len)) = sing_open {
            flush_speak(&mut speak_buf, &mut segments, &current);
            let after_open = input.get(pos + open_len..).unwrap_or("");
            if let Some((end_rel, after_close_rel)) = find_sing_closer(after_open, delim) {
                let inner = after_open.get(..end_rel).unwrap_or("");
                let (dir_opt, lyric_raw, unclosed_bracket) = split_leading_directive(inner);
                if unclosed_bracket {
                    warnings.push("unclosed directive bracket in sing segment".to_string());
                }
                let directive = dir_opt
                    .map(|d| parse_sing_directive(d, &mut warnings))
                    .unwrap_or_default();
                let lyric = lyric_raw.trim();
                if !lyric.is_empty() {
                    push_segment(
                        &mut segments,
                        NpcSegmentKind::Sing {
                            text: lyric.to_string(),
                            directive,
                        },
                        &current,
                    );
                }
                pos += open_len + after_close_rel;
                continue;
            } else {
                // Fail-safe: unclosed singing delimiter NEVER emits Sing.
                warnings.push(
                    "unclosed singing delimiter; downgraded trailing text to Speak".to_string(),
                );
                let (_, trailing_raw, unclosed_bracket) = split_leading_directive(after_open);
                if unclosed_bracket {
                    warnings.push("unclosed directive bracket in trailing segment".to_string());
                }
                let trailing = trailing_raw.trim();
                if !trailing.is_empty() {
                    push_segment(
                        &mut segments,
                        NpcSegmentKind::Speak {
                            text: trailing.to_string(),
                        },
                        &current,
                    );
                }
                break;
            }
        }

        // 2. Inline bracket tags in Speak mode
        if ch == '[' {
            let after_open = input.get(pos + 1..).unwrap_or("");
            if let Some(close_rel) = after_open.find(']') {
                let raw_tag = after_open.get(..close_rel).unwrap_or("");
                let mut probe = current.clone();
                let action = apply_inline_tag(raw_tag, &mut probe, &base, &mut warnings);
                match action {
                    TagAction::TelemetryUpdated => {
                        flush_speak(&mut speak_buf, &mut segments, &current);
                        current = probe;
                    }
                    TagAction::EmitNonVerbal { cue, intensity } => {
                        flush_speak(&mut speak_buf, &mut segments, &current);
                        push_segment(
                            &mut segments,
                            NpcSegmentKind::NonVerbal { cue, intensity },
                            &current,
                        );
                    }
                    TagAction::EmitPause { seconds } => {
                        flush_speak(&mut speak_buf, &mut segments, &current);
                        push_segment(
                            &mut segments,
                            NpcSegmentKind::Pause { seconds },
                            &current,
                        );
                    }
                    TagAction::Skipped => {
                        // Avoid leaving doubled spaces where an unknown tag was removed.
                        if speak_buf.ends_with(' ') {
                            let next_after = input
                                .get(pos + 1 + close_rel + 1..)
                                .and_then(|s| s.chars().next());
                            if next_after == Some(' ') {
                                speak_buf.pop();
                            }
                        }
                    }
                }
                pos += 1 + close_rel + 1;
                continue;
            } else {
                warnings.push("unclosed '[' tag bracket; skipped".to_string());
                pos += 1;
                continue;
            }
        }

        speak_buf.push(ch);
        pos += ch.len_utf8();
    }

    flush_speak(&mut speak_buf, &mut segments, &current);

    ParsedNpcScript {
        segments,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_mode_is_speak() {
        assert_eq!(NpcMode::default(), NpcMode::Speak);
        assert_eq!(SingMood::default(), SingMood::Tavern);
    }

    #[test]
    fn plain_prose_never_sings() {
        let base = NpcTelemetry::default();
        let cases = [
            "Heard they're reforming the Dawnguard. Vampire hunters or something!",
            "Need something? Wait... did you hear that?!",
            "Come back anytime, traveler... safe roads ahead.",
            "Oh, the frost is biting, and the ale is warm!",
        ];
        for line in cases {
            assert!(!has_unambiguous_sing_markup(line), "line: {}", line);
            let parsed = parse_npc_script(line, &base);
            assert!(!parsed.has_singing(), "line unexpectedly sang: {}", line);
            assert_eq!(parsed.sing_segment_count(), 0);
            assert_eq!(parsed.speak_segment_count(), 1);
            assert!(parsed.warnings.is_empty(), "warnings: {:?}", parsed.warnings);
        }
    }

    #[test]
    fn mixed_skyrim_tavern_line() {
        let base = NpcTelemetry::default();
        let line =
            "Pour me another! [sigh] ♪[mood=tavern bpm=96] Oh the frost is biting ♪ Heh, good times.";
        assert!(has_unambiguous_sing_markup(line));

        let parsed = parse_npc_script(line, &base);
        assert!(parsed.warnings.is_empty(), "warnings: {:?}", parsed.warnings);
        assert!(parsed.has_singing());
        assert_eq!(parsed.speak_segment_count(), 2);
        assert_eq!(parsed.sing_segment_count(), 1);
        assert_eq!(parsed.segments.len(), 4);

        assert_eq!(
            parsed.segments[0].kind,
            NpcSegmentKind::Speak {
                text: "Pour me another!".to_string()
            }
        );
        assert_eq!(parsed.segments[0].index, 0);

        assert_eq!(
            parsed.segments[1].kind,
            NpcSegmentKind::NonVerbal {
                cue: NonVerbalCue::Sigh,
                intensity: 0.7
            }
        );
        assert_eq!(parsed.segments[1].index, 1);

        assert_eq!(
            parsed.segments[2].kind,
            NpcSegmentKind::Sing {
                text: "Oh the frost is biting".to_string(),
                directive: SingDirective {
                    mood: Some(SingMood::Tavern),
                    scale: None,
                    bpm: Some(96.0),
                    notes_midi: Vec::new(),
                    seed_key: None,
                }
            }
        );
        assert_eq!(parsed.segments[2].index, 2);

        assert_eq!(
            parsed.segments[3].kind,
            NpcSegmentKind::Speak {
                text: "Heh, good times.".to_string()
            }
        );
        assert_eq!(parsed.segments[3].index, 3);
    }

    #[test]
    fn authored_notes_and_directive_fields() {
        let base = NpcTelemetry::default();
        let line =
            "♪[mood=lament scale=Dorian notes=D4,F#4,Bb4,69 bpm=110 seed=hearth_song] Sing low ♪";
        let parsed = parse_npc_script(line, &base);
        assert!(parsed.warnings.is_empty(), "warnings: {:?}", parsed.warnings);
        assert_eq!(parsed.segments.len(), 1);
        match &parsed.segments[0].kind {
            NpcSegmentKind::Sing { text, directive } => {
                assert_eq!(text, "Sing low");
                assert_eq!(directive.mood, Some(SingMood::Lament));
                assert_eq!(directive.scale.as_deref(), Some("dorian"));
                assert_eq!(directive.bpm, Some(110.0));
                assert_eq!(directive.notes_midi, vec![62, 66, 70, 69]);
                assert_eq!(directive.seed_key.as_deref(), Some("hearth_song"));
            }
            other => panic!("expected Sing, got {:?}", other),
        }
    }

    #[test]
    fn ascii_sing_and_double_note_delimiters() {
        let base = NpcTelemetry::default();
        let line = "<SING>[mood=shanty] Leave her, Johnny </SING> and ♫[mood=lullaby] Sleep now ♫";
        assert!(has_unambiguous_sing_markup(line));
        let parsed = parse_npc_script(line, &base);
        assert!(parsed.warnings.is_empty(), "warnings: {:?}", parsed.warnings);
        assert_eq!(parsed.sing_segment_count(), 2);
        assert_eq!(parsed.speak_segment_count(), 1);
        match &parsed.segments[0].kind {
            NpcSegmentKind::Sing { directive, text } => {
                assert_eq!(directive.mood, Some(SingMood::Shanty));
                assert_eq!(text, "Leave her, Johnny");
            }
            other => panic!("expected Sing, got {:?}", other),
        }
        match &parsed.segments[2].kind {
            NpcSegmentKind::Sing { directive, text } => {
                assert_eq!(directive.mood, Some(SingMood::Lullaby));
                assert_eq!(text, "Sleep now");
            }
            other => panic!("expected Sing, got {:?}", other),
        }
    }

    #[test]
    fn unclosed_sing_delimiter_fails_safe_to_speak() {
        let base = NpcTelemetry::default();
        let line = "Listen! ♪[mood=tavern] I forgot to close this song";
        assert!(!has_unambiguous_sing_markup(line));
        let parsed = parse_npc_script(line, &base);
        assert!(!parsed.has_singing());
        assert_eq!(parsed.sing_segment_count(), 0);
        assert_eq!(parsed.speak_segment_count(), 2);
        assert!(
            parsed
                .warnings
                .iter()
                .any(|w| w == "unclosed singing delimiter; downgraded trailing text to Speak"),
            "warnings: {:?}",
            parsed.warnings
        );
        assert_eq!(
            parsed.segments[1].kind,
            NpcSegmentKind::Speak {
                text: "I forgot to close this song".to_string()
            }
        );

        let xml_unclosed = "<sing> Never closed ballad";
        assert!(!has_unambiguous_sing_markup(xml_unclosed));
        let parsed_xml = parse_npc_script(xml_unclosed, &base);
        assert!(!parsed_xml.has_singing());
        assert_eq!(parsed_xml.speak_segment_count(), 1);
    }

    #[test]
    fn acting_tags_accumulate_and_reset_restores_base() {
        let base = NpcTelemetry {
            energy: 0.75,
            tension: 0.4,
            ..NpcTelemetry::default()
        };
        let line = "[whisper] [tired] [pace=1.25] [pitch=+2.5] [breath=0.7] [tension=0.8] [energy=1.1] Hush now. [reset] Back to normal.";
        let parsed = parse_npc_script(line, &base);
        assert!(parsed.warnings.is_empty(), "warnings: {:?}", parsed.warnings);
        assert_eq!(parsed.segments.len(), 2);

        let t0 = &parsed.segments[0].telemetry;
        assert!(t0.whisper > 0.8);
        assert!(t0.fatigue > 0.7);
        assert!((t0.pace - 1.25).abs() < 1e-4);
        assert!((t0.pitch_shift_st - 2.5).abs() < 1e-4);
        assert!((t0.breathiness - 0.7).abs() < 1e-4);
        assert!((t0.tension - 0.8).abs() < 1e-4);
        assert!((t0.energy - 1.1).abs() < 1e-4);

        let t1 = &parsed.segments[1].telemetry;
        assert_eq!(*t1, base.clamped());
    }

    #[test]
    fn all_non_verbals_and_pauses() {
        let base = NpcTelemetry::default();
        let line =
            "[sigh] [laugh=0.9] [chuckle] [gasp] [cough] [pant] [hum] [breath] [pause=0.45] [pause=99.0] [pause=0.001]";
        let parsed = parse_npc_script(line, &base);
        assert!(parsed.warnings.is_empty(), "warnings: {:?}", parsed.warnings);
        assert_eq!(parsed.segments.len(), 11);

        let cues = [
            (NonVerbalCue::Sigh, 0.7),
            (NonVerbalCue::Laugh, 0.9),
            (NonVerbalCue::Laugh, 0.45),
            (NonVerbalCue::Gasp, 0.75),
            (NonVerbalCue::Cough, 0.7),
            (NonVerbalCue::Pant, 0.7),
            (NonVerbalCue::Hum, 0.65),
            (NonVerbalCue::Breath, 0.7),
        ];
        for (i, (cue, intensity)) in cues.iter().enumerate() {
            assert_eq!(
                parsed.segments[i].kind,
                NpcSegmentKind::NonVerbal {
                    cue: *cue,
                    intensity: *intensity
                }
            );
        }
        assert_eq!(parsed.segments[8].kind, NpcSegmentKind::Pause { seconds: 0.45 });
        assert_eq!(parsed.segments[9].kind, NpcSegmentKind::Pause { seconds: 5.0 });
        assert_eq!(parsed.segments[10].kind, NpcSegmentKind::Pause { seconds: 0.02 });
    }

    #[test]
    fn unknown_malformed_tags_empty_input_and_clamping() {
        let nan_base = NpcTelemetry {
            breathiness: f32::NAN,
            tension: f32::INFINITY,
            pace: f32::NEG_INFINITY,
            pitch_shift_st: 99.0,
            energy: f32::NAN,
            whisper: -2.0,
            shout: 5.0,
            fatigue: f32::NAN,
            intoxication: 3.0,
            sadness: -1.0,
            anger: f32::INFINITY,
            joy: f32::NAN,
        };
        let clamped = nan_base.clamped();
        assert_eq!(clamped.breathiness, 0.0);
        assert_eq!(clamped.tension, 1.0);
        assert_eq!(clamped.pace, 0.4);
        assert_eq!(clamped.pitch_shift_st, 12.0);
        assert_eq!(clamped.energy, 0.8);
        assert_eq!(clamped.whisper, 0.0);
        assert_eq!(clamped.shout, 1.0);
        assert_eq!(clamped.fatigue, 0.0);
        assert_eq!(clamped.intoxication, 1.0);
        assert_eq!(clamped.sadness, 0.0);
        assert_eq!(clamped.anger, 1.0);
        assert_eq!(clamped.joy, 0.0);

        let json = nan_base.to_json();
        assert!(json.contains("\"pitch_shift_st\":12.0000"));
        assert!(!json.contains("NaN"));
        assert!(!json.contains("inf"));

        // Empty and whitespace-only inputs
        assert!(parse_npc_script("", &nan_base).segments.is_empty());
        assert!(parse_npc_script("   \n\t  ", &nan_base).segments.is_empty());
        assert!(parse_npc_script("♪[mood=tavern]   ♪", &nan_base).segments.is_empty());
        assert!(!has_unambiguous_sing_markup("♪[mood=tavern]   ♪"));

        // Unknown tags never leak into spoken text and never panic
        let line = "Hello [foo] world! [pace=nan] [unclosed </sing>";
        let parsed = parse_npc_script(line, &nan_base);
        assert!(!parsed.has_singing());
        assert!(parsed.warnings.len() >= 3, "warnings: {:?}", parsed.warnings);
        match &parsed.segments[0].kind {
            NpcSegmentKind::Speak { text } => {
                assert!(!text.contains("[foo]"), "leaked tag: {}", text);
                assert!(!text.contains("</sing>"), "leaked tag: {}", text);
                assert!(text.contains("Hello world!"), "text: {}", text);
            }
            other => panic!("expected Speak, got {:?}", other),
        }

        // Note parser edge cases: huge numbers, garbage, clamping
        assert_eq!(parse_note_token("C4"), Some(60));
        assert_eq!(parse_note_token("D#4"), Some(63));
        assert_eq!(parse_note_token("Eb4"), Some(63));
        assert_eq!(parse_note_token("Bb3"), Some(58));
        assert_eq!(parse_note_token("F#5"), Some(78));
        assert_eq!(parse_note_token("69"), Some(69));
        assert_eq!(parse_note_token("C0"), Some(24));
        assert_eq!(parse_note_token("C9"), Some(96));
        assert_eq!(parse_note_token("12"), Some(24));
        assert_eq!(parse_note_token("120"), Some(96));
        assert_eq!(parse_note_token("999999999999999999999999"), None);
        assert_eq!(parse_note_token("999"), None);
        assert_eq!(parse_note_token("H4"), None);
        assert_eq!(parse_note_token("C999999"), None);
        assert_eq!(parse_note_token(""), None);
    }

    #[test]
    fn mood_lossy_and_emotion_presets() {
        assert_eq!(SingMood::from_str_lossy("Tavern"), Some(SingMood::Tavern));
        assert_eq!(SingMood::from_str_lossy(" sea_shanty "), Some(SingMood::Shanty));
        assert_eq!(SingMood::from_str_lossy("DIRGE"), Some(SingMood::Dirge));
        assert_eq!(SingMood::from_str_lossy("march"), Some(SingMood::March));
        assert_eq!(SingMood::from_str_lossy("rogue"), Some(SingMood::Rogue));
        assert_eq!(SingMood::from_str_lossy("unknown_mood"), None);

        let base = NpcTelemetry::default();
        let line = "[shout] Hey! [injured] Ouch. [drunk] Shure. [angry] Move! [sad] Gone. [happy] Cheers! [excited] Victory! [calm] Easy. [scared] Run!";
        let parsed = parse_npc_script(line, &base);
        assert!(parsed.warnings.is_empty(), "warnings: {:?}", parsed.warnings);
        assert_eq!(parsed.speak_segment_count(), 9);
        assert!(parsed.segments[0].telemetry.shout > 0.8);
        assert!(parsed.segments[1].telemetry.fatigue > 0.7);
        assert!(parsed.segments[2].telemetry.intoxication > 0.7);
        assert!(parsed.segments[3].telemetry.anger > 0.7);
        assert!(parsed.segments[4].telemetry.sadness > 0.7);
        assert!(parsed.segments[5].telemetry.joy > 0.7);
        assert!(parsed.segments[6].telemetry.energy >= 1.1);
        assert!(parsed.segments[7].telemetry.shout < parsed.segments[0].telemetry.shout * 0.5);
        assert!(parsed.segments[8].telemetry.tension >= 0.8);
    }
}
