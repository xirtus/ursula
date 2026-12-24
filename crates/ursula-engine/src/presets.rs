//! Ursula Voice Preset Vault, deterministic prompt-to-slider compiler, and zero-dependency
//! real-time RBJ biquad + Haas stereo micro-doubler DSP post-chain.
//!
//! Anchored to `models/presets/ursula_presets_v1.json` (`schema: "ursula/presets/v1"`) and
//! `docs/moonshots/ursula-worldclass-vst/PRESETS_AND_VST_SPEC.md`.
//!
//! Design invariants:
//! - Zero external crates (uses only `std` and `crate::json`).
//! - Zero `unsafe` code and zero `unwrap()` / `expect()` on untrusted input.
//! - Deterministic prompt compilation with explicit matched-rule reporting and range clamping.
//! - Exact identity bypass for `apply_slider_dsp` when EQ/saturation/gain/width sliders are neutral.

use std::f64::consts::PI;
use std::fs;
use std::path::Path;

use crate::json::{self, Value};

/// Expected schema identifier for Ursula preset vault JSON files.
pub const PRESETS_SCHEMA_V1: &str = "ursula/presets/v1";

// Authoritative slider bounds and defaults from `models/presets/ursula_presets_v1.json`.
pub const BREATH_MIN: f32 = 0.0;
pub const BREATH_MAX: f32 = 1.0;
pub const BREATH_DEFAULT: f32 = 0.2;

pub const TENSION_MIN: f32 = -1.0;
pub const TENSION_MAX: f32 = 1.0;
pub const TENSION_DEFAULT: f32 = 0.0;

pub const CHEST_WEIGHT_MIN: f32 = -1.0;
pub const CHEST_WEIGHT_MAX: f32 = 1.0;
pub const CHEST_WEIGHT_DEFAULT: f32 = 0.0;

pub const AIR_MIN: f32 = 0.0;
pub const AIR_MAX: f32 = 1.0;
pub const AIR_DEFAULT: f32 = 0.25;

pub const BRIGHTNESS_MIN: f32 = -1.0;
pub const BRIGHTNESS_MAX: f32 = 1.0;
pub const BRIGHTNESS_DEFAULT: f32 = 0.0;

pub const FORMANT_SHIFT_MIN: f32 = -12.0;
pub const FORMANT_SHIFT_MAX: f32 = 12.0;
pub const FORMANT_SHIFT_DEFAULT: f32 = 0.0;

pub const VIBRATO_RATE_MIN: f32 = 3.5;
pub const VIBRATO_RATE_MAX: f32 = 8.0;
pub const VIBRATO_RATE_DEFAULT: f32 = 5.3;

pub const VIBRATO_DEPTH_MIN: f32 = 0.0;
pub const VIBRATO_DEPTH_MAX: f32 = 2.0;
pub const VIBRATO_DEPTH_DEFAULT: f32 = 0.45;

pub const SCOOP_MIN: f32 = 0.0;
pub const SCOOP_MAX: f32 = 1.0;
pub const SCOOP_DEFAULT: f32 = 0.35;

pub const FLIP_MIN: f32 = 0.0;
pub const FLIP_MAX: f32 = 1.0;
pub const FLIP_DEFAULT: f32 = 0.0;

pub const FRY_MIN: f32 = 0.0;
pub const FRY_MAX: f32 = 1.0;
pub const FRY_DEFAULT: f32 = 0.0;

pub const DOUBLE_WIDTH_MIN: f32 = 0.0;
pub const DOUBLE_WIDTH_MAX: f32 = 1.0;
pub const DOUBLE_WIDTH_DEFAULT: f32 = 0.0;

pub const GAIN_DB_MIN: f32 = -24.0;
pub const GAIN_DB_MAX: f32 = 12.0;
pub const GAIN_DB_DEFAULT: f32 = 0.0;

pub const REFINE_STEPS_MIN: u32 = 0;
pub const REFINE_STEPS_MAX: u32 = 32;
pub const REFINE_STEPS_DEFAULT: u32 = 0;

pub const REFINE_SIGMA_MIN: f32 = 0.0;
pub const REFINE_SIGMA_MAX: f32 = 1.0;
pub const REFINE_SIGMA_DEFAULT: f32 = 0.1;

pub const CLEAN_STUDIO_MIN: f32 = 0.0;
pub const CLEAN_STUDIO_MAX: f32 = 1.0;
pub const CLEAN_STUDIO_DEFAULT: f32 = 1.0;

// DSP post-chain thresholds and constants.
pub const FRY_SAT_THRESHOLD: f32 = 0.15;
pub const DOUBLE_WIDTH_THRESHOLD: f32 = 0.05;
/// Soft limiter knee start (linear amplitude; signals within `[-0.90, +0.90]` pass untouched).
pub const LIMITER_KNEE: f32 = 0.90;
/// Soft limiter asymptotic ceiling (`-0.3 dBFS`).
pub const LIMITER_CEILING: f32 = 0.966_050_88;

/// Singing performance mode matching `oscore` `defaults.mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PerfMode {
    #[default]
    Bright,
    Soft,
    Power,
    Deadpan,
}

impl PerfMode {
    pub fn as_str(self) -> &'static str {
        match self {
            PerfMode::Bright => "bright",
            PerfMode::Soft => "soft",
            PerfMode::Power => "power",
            PerfMode::Deadpan => "deadpan",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bright" => Ok(PerfMode::Bright),
            "soft" => Ok(PerfMode::Soft),
            "power" => Ok(PerfMode::Power),
            "deadpan" => Ok(PerfMode::Deadpan),
            other => Err(format!("unknown performance mode: {other:?}")),
        }
    }

    fn priority(self) -> u8 {
        match self {
            PerfMode::Bright => 1,
            PerfMode::Soft => 2,
            PerfMode::Power => 3,
            PerfMode::Deadpan => 4,
        }
    }
}

/// Vocoder backend selected by a preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VocoderKind {
    #[default]
    Studio,
    Retro,
}

impl VocoderKind {
    pub fn as_str(self) -> &'static str {
        match self {
            VocoderKind::Studio => "studio",
            VocoderKind::Retro => "retro",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "studio" => Ok(VocoderKind::Studio),
            "retro" => Ok(VocoderKind::Retro),
            other => Err(format!("unknown vocoder kind: {other:?}")),
        }
    }
}

/// Inclusive MIDI pitch range for a preset voice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PitchRange {
    pub midi_min: u8,
    pub midi_max: u8,
    pub label: String,
}

/// Recommended singing sweet spot for a preset voice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SweetSpot {
    pub midi_min: u8,
    pub midi_max: u8,
    pub label: String,
    pub recommended_midi: u8,
}

/// Complete 17-parameter Ursula slider state (`ursula/presets/v1`).
#[derive(Debug, Clone, PartialEq)]
pub struct SliderState {
    pub breath: f32,
    pub tension: f32,
    pub chest_weight: f32,
    pub air: f32,
    pub brightness: f32,
    pub formant_shift_st: f32,
    pub vibrato_rate_hz: f32,
    pub vibrato_depth: f32,
    pub scoop: f32,
    pub flip: f32,
    pub fry: f32,
    pub double_width: f32,
    pub gain_db: f32,
    pub refine_steps: u32,
    pub refine_sigma: f32,
    pub clean_studio: f32,
    pub mode: PerfMode,
}

impl Default for SliderState {
    fn default() -> Self {
        Self {
            breath: BREATH_DEFAULT,
            tension: TENSION_DEFAULT,
            chest_weight: CHEST_WEIGHT_DEFAULT,
            air: AIR_DEFAULT,
            brightness: BRIGHTNESS_DEFAULT,
            formant_shift_st: FORMANT_SHIFT_DEFAULT,
            vibrato_rate_hz: VIBRATO_RATE_DEFAULT,
            vibrato_depth: VIBRATO_DEPTH_DEFAULT,
            scoop: SCOOP_DEFAULT,
            flip: FLIP_DEFAULT,
            fry: FRY_DEFAULT,
            double_width: DOUBLE_WIDTH_DEFAULT,
            gain_db: GAIN_DB_DEFAULT,
            refine_steps: REFINE_STEPS_DEFAULT,
            refine_sigma: REFINE_SIGMA_DEFAULT,
            clean_studio: CLEAN_STUDIO_DEFAULT,
            mode: PerfMode::Bright,
        }
    }
}

impl SliderState {
    /// Clamps every field into the authoritative `ursula/presets/v1` registry range,
    /// replacing any non-finite float with its safe default before clamping.
    pub fn clamped(&self) -> Self {
        Self {
            breath: clamp_finite(self.breath, BREATH_MIN, BREATH_MAX, BREATH_DEFAULT),
            tension: clamp_finite(self.tension, TENSION_MIN, TENSION_MAX, TENSION_DEFAULT),
            chest_weight: clamp_finite(
                self.chest_weight,
                CHEST_WEIGHT_MIN,
                CHEST_WEIGHT_MAX,
                CHEST_WEIGHT_DEFAULT,
            ),
            air: clamp_finite(self.air, AIR_MIN, AIR_MAX, AIR_DEFAULT),
            brightness: clamp_finite(
                self.brightness,
                BRIGHTNESS_MIN,
                BRIGHTNESS_MAX,
                BRIGHTNESS_DEFAULT,
            ),
            formant_shift_st: clamp_finite(
                self.formant_shift_st,
                FORMANT_SHIFT_MIN,
                FORMANT_SHIFT_MAX,
                FORMANT_SHIFT_DEFAULT,
            ),
            vibrato_rate_hz: clamp_finite(
                self.vibrato_rate_hz,
                VIBRATO_RATE_MIN,
                VIBRATO_RATE_MAX,
                VIBRATO_RATE_DEFAULT,
            ),
            vibrato_depth: clamp_finite(
                self.vibrato_depth,
                VIBRATO_DEPTH_MIN,
                VIBRATO_DEPTH_MAX,
                VIBRATO_DEPTH_DEFAULT,
            ),
            scoop: clamp_finite(self.scoop, SCOOP_MIN, SCOOP_MAX, SCOOP_DEFAULT),
            flip: clamp_finite(self.flip, FLIP_MIN, FLIP_MAX, FLIP_DEFAULT),
            fry: clamp_finite(self.fry, FRY_MIN, FRY_MAX, FRY_DEFAULT),
            double_width: clamp_finite(
                self.double_width,
                DOUBLE_WIDTH_MIN,
                DOUBLE_WIDTH_MAX,
                DOUBLE_WIDTH_DEFAULT,
            ),
            gain_db: clamp_finite(self.gain_db, GAIN_DB_MIN, GAIN_DB_MAX, GAIN_DB_DEFAULT),
            refine_steps: self.refine_steps.clamp(REFINE_STEPS_MIN, REFINE_STEPS_MAX),
            refine_sigma: clamp_finite(
                self.refine_sigma,
                REFINE_SIGMA_MIN,
                REFINE_SIGMA_MAX,
                REFINE_SIGMA_DEFAULT,
            ),
            clean_studio: clamp_finite(
                self.clean_studio,
                CLEAN_STUDIO_MIN,
                CLEAN_STUDIO_MAX,
                CLEAN_STUDIO_DEFAULT,
            ),
            mode: self.mode,
        }
    }

    /// Returns `true` when all post-chain DSP controls are at their neutral bypass state.
    pub fn is_dsp_neutral(&self) -> bool {
        (self.chest_weight - CHEST_WEIGHT_DEFAULT).abs() < 1e-5
            && (self.air - AIR_DEFAULT).abs() < 1e-5
            && (self.brightness - BRIGHTNESS_DEFAULT).abs() < 1e-5
            && self.fry <= FRY_SAT_THRESHOLD
            && self.gain_db.abs() < 1e-5
            && self.double_width <= DOUBLE_WIDTH_THRESHOLD
    }

    /// Linearly morphs continuous sliders from `a` to `b` (`t` clamped to `[0.0, 1.0]`).
    /// Stepped controls (`refine_steps`, `mode`) snap cleanly at `t >= 0.5`.
    pub fn morph(a: &Self, b: &Self, t: f32) -> Self {
        let u = clamp_finite(t, 0.0, 1.0, 0.0);
        let lerp = |x: f32, y: f32| x + (y - x) * u;
        Self {
            breath: lerp(a.breath, b.breath),
            tension: lerp(a.tension, b.tension),
            chest_weight: lerp(a.chest_weight, b.chest_weight),
            air: lerp(a.air, b.air),
            brightness: lerp(a.brightness, b.brightness),
            formant_shift_st: lerp(a.formant_shift_st, b.formant_shift_st),
            vibrato_rate_hz: lerp(a.vibrato_rate_hz, b.vibrato_rate_hz),
            vibrato_depth: lerp(a.vibrato_depth, b.vibrato_depth),
            scoop: lerp(a.scoop, b.scoop),
            flip: lerp(a.flip, b.flip),
            fry: lerp(a.fry, b.fry),
            double_width: lerp(a.double_width, b.double_width),
            gain_db: lerp(a.gain_db, b.gain_db),
            refine_steps: if u >= 0.5 {
                b.refine_steps
            } else {
                a.refine_steps
            },
            refine_sigma: lerp(a.refine_sigma, b.refine_sigma),
            clean_studio: lerp(a.clean_studio, b.clean_studio),
            mode: if u >= 0.5 { b.mode } else { a.mode },
        }
        .clamped()
    }
}

/// Strongly-typed preset entry from `models/presets/ursula_presets_v1.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct VoicePreset {
    pub id: String,
    pub name: String,
    pub category: String,
    pub voice_id: u32,
    pub voice_slug: String,
    pub display_name: String,
    pub model_file: String,
    pub vocoder: VocoderKind,
    pub vocoder_file: String,
    pub preview: bool,
    pub language: String,
    pub range: PitchRange,
    pub sweet_spot: SweetSpot,
    pub tags: Vec<String>,
    pub prompt_equivalent: String,
    pub description: String,
    pub sliders: SliderState,
}

/// Collection of Ursula voice presets loaded from `ursula/presets/v1`.
#[derive(Debug, Clone, PartialEq)]
pub struct PresetVault {
    pub schema: String,
    pub version: String,
    pub presets: Vec<VoicePreset>,
}

impl PresetVault {
    /// Loads and validates a preset vault JSON file from disk.
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref();
        let raw = fs::read_to_string(p)
            .map_err(|e| format!("failed to read preset vault {}: {e}", p.display()))?;
        Self::from_json_str(&raw)
    }

    /// Parses and validates an `ursula/presets/v1` JSON document string.
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let root = json::parse(raw)?;
        root.check_no_duplicate_keys()?;
        if root.as_object().is_none() {
            return Err("preset vault root must be a JSON object".to_string());
        }

        let schema = req_string(&root, "schema", "root")?;
        if schema != PRESETS_SCHEMA_V1 {
            return Err(format!(
                "unsupported preset vault schema {schema:?} (expected {PRESETS_SCHEMA_V1:?})"
            ));
        }
        let version = req_string(&root, "version", "root")?;
        let preset_values = root
            .get("presets")
            .and_then(Value::as_array)
            .ok_or_else(|| "missing or non-array field 'presets'".to_string())?;

        let mut presets = Vec::with_capacity(preset_values.len());
        for (idx, item) in preset_values.iter().enumerate() {
            let ctx = format!("presets[{idx}]");
            presets.push(parse_preset(item, &ctx)?);
        }

        Ok(Self {
            schema,
            version,
            presets,
        })
    }

    /// Case-insensitive lookup by exact `id`, `name`, or `voice_slug`, with separator-normalized
    /// fallback (ignoring spaces, underscores, hyphens, and slashes).
    pub fn find_by_id_or_name(&self, query: &str) -> Option<&VoicePreset> {
        let q = query.trim().to_ascii_lowercase();
        if q.is_empty() {
            return None;
        }
        if let Some(p) = self.presets.iter().find(|p| {
            p.id.to_ascii_lowercase() == q
                || p.name.to_ascii_lowercase() == q
                || p.voice_slug.to_ascii_lowercase() == q
        }) {
            return Some(p);
        }
        let q_norm = normalize_lookup_key(&q);
        if q_norm.is_empty() {
            return None;
        }
        self.presets.iter().find(|p| {
            normalize_lookup_key(&p.id) == q_norm
                || normalize_lookup_key(&p.name) == q_norm
                || normalize_lookup_key(&p.voice_slug) == q_norm
        })
    }

    /// Serializes a compact deterministic JSON summary of the vault and all preset entries.
    pub fn to_json_summary(&self) -> String {
        let mut items = Vec::with_capacity(self.presets.len());
        for p in &self.presets {
            let tags = p
                .tags
                .iter()
                .map(|t| Value::String(t.clone()))
                .collect::<Vec<_>>();
            items.push(Value::Object(vec![
                ("id".to_string(), Value::String(p.id.clone())),
                ("name".to_string(), Value::String(p.name.clone())),
                ("category".to_string(), Value::String(p.category.clone())),
                ("voice_id".to_string(), Value::Number(p.voice_id as f64)),
                (
                    "voice_slug".to_string(),
                    Value::String(p.voice_slug.clone()),
                ),
                (
                    "model_file".to_string(),
                    Value::String(p.model_file.clone()),
                ),
                (
                    "vocoder".to_string(),
                    Value::String(p.vocoder.as_str().to_string()),
                ),
                ("preview".to_string(), Value::Bool(p.preview)),
                ("language".to_string(), Value::String(p.language.clone())),
                (
                    "mode".to_string(),
                    Value::String(p.sliders.mode.as_str().to_string()),
                ),
                ("tags".to_string(), Value::Array(tags)),
            ]));
        }
        let summary = Value::Object(vec![
            ("schema".to_string(), Value::String(self.schema.clone())),
            ("version".to_string(), Value::String(self.version.clone())),
            (
                "preset_count".to_string(),
                Value::Number(self.presets.len() as f64),
            ),
            ("presets".to_string(), Value::Array(items)),
        ]);
        json::to_string_compact(&summary)
    }
}

fn parse_preset(val: &Value, ctx: &str) -> Result<VoicePreset, String> {
    if val.as_object().is_none() {
        return Err(format!("{ctx} must be a JSON object"));
    }
    let id = req_string(val, "id", ctx)?;
    let pctx = format!("{ctx} ({id})");
    let name = req_string(val, "name", &pctx)?;
    let category = opt_string(val, "category").unwrap_or_else(|| id.clone());
    let voice_id = req_u32(val, "voice_id", &pctx)?;
    let voice_slug = req_string(val, "voice_slug", &pctx)?;
    let display_name = opt_string(val, "display_name").unwrap_or_else(|| voice_slug.clone());
    let model_file = req_string(val, "model_file", &pctx)?;
    let vocoder_str = opt_string(val, "vocoder").unwrap_or_else(|| "studio".to_string());
    let vocoder = VocoderKind::parse(&vocoder_str).map_err(|e| format!("{pctx}: {e}"))?;
    let vocoder_file = opt_string(val, "vocoder_file").unwrap_or_default();
    let preview = val
        .get("preview")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let language = opt_string(val, "language").unwrap_or_else(|| "en".to_string());
    let range = parse_pitch_range(val, &pctx)?;
    let sweet_spot = parse_sweet_spot(val, &pctx)?;
    let tags = match val.get("tags") {
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(Value::as_str)
            .map(ToOwned::to_owned)
            .collect(),
        Some(_) => return Err(format!("{pctx}: 'tags' must be an array of strings")),
        None => Vec::new(),
    };
    let prompt_equivalent = opt_string(val, "prompt_equivalent").unwrap_or_default();
    let description = opt_string(val, "description").unwrap_or_default();
    let sliders_val = val
        .get("sliders")
        .ok_or_else(|| format!("{pctx}: missing required object 'sliders'"))?;
    let sliders = parse_sliders(sliders_val, &format!("{pctx}.sliders"))?;

    Ok(VoicePreset {
        id,
        name,
        category,
        voice_id,
        voice_slug,
        display_name,
        model_file,
        vocoder,
        vocoder_file,
        preview,
        language,
        range,
        sweet_spot,
        tags,
        prompt_equivalent,
        description,
        sliders,
    })
}

fn parse_pitch_range(parent: &Value, ctx: &str) -> Result<PitchRange, String> {
    let Some(obj) = parent.get("range") else {
        return Ok(PitchRange {
            midi_min: 0,
            midi_max: 127,
            label: String::new(),
        });
    };
    if obj.as_object().is_none() {
        return Err(format!("{ctx}.range must be a JSON object"));
    }
    let midi_min = req_midi(obj, "midi_min", &format!("{ctx}.range"))?;
    let midi_max = req_midi(obj, "midi_max", &format!("{ctx}.range"))?;
    if midi_min > midi_max {
        return Err(format!(
            "{ctx}.range: midi_min ({midi_min}) exceeds midi_max ({midi_max})"
        ));
    }
    let label = opt_string(obj, "label").unwrap_or_default();
    Ok(PitchRange {
        midi_min,
        midi_max,
        label,
    })
}

fn parse_sweet_spot(parent: &Value, ctx: &str) -> Result<SweetSpot, String> {
    let Some(obj) = parent.get("sweet_spot") else {
        return Ok(SweetSpot {
            midi_min: 0,
            midi_max: 127,
            label: String::new(),
            recommended_midi: 60,
        });
    };
    if obj.as_object().is_none() {
        return Err(format!("{ctx}.sweet_spot must be a JSON object"));
    }
    let sctx = format!("{ctx}.sweet_spot");
    let midi_min = req_midi(obj, "midi_min", &sctx)?;
    let midi_max = req_midi(obj, "midi_max", &sctx)?;
    if midi_min > midi_max {
        return Err(format!(
            "{sctx}: midi_min ({midi_min}) exceeds midi_max ({midi_max})"
        ));
    }
    let recommended_midi = match obj.get("recommended_midi") {
        Some(_) => req_midi(obj, "recommended_midi", &sctx)?,
        None => midi_min / 2 + midi_max / 2,
    };
    let label = opt_string(obj, "label").unwrap_or_default();
    Ok(SweetSpot {
        midi_min,
        midi_max,
        label,
        recommended_midi,
    })
}

fn parse_sliders(val: &Value, ctx: &str) -> Result<SliderState, String> {
    if val.as_object().is_none() {
        return Err(format!("{ctx} must be a JSON object"));
    }
    let mode_str = req_string(val, "mode", ctx)?;
    let mode = PerfMode::parse(&mode_str).map_err(|e| format!("{ctx}: {e}"))?;
    let sliders = SliderState {
        breath: req_f32(val, "breath", ctx)?,
        tension: req_f32(val, "tension", ctx)?,
        chest_weight: req_f32(val, "chest_weight", ctx)?,
        air: req_f32(val, "air", ctx)?,
        brightness: req_f32(val, "brightness", ctx)?,
        formant_shift_st: req_f32(val, "formant_shift_st", ctx)?,
        vibrato_rate_hz: req_f32(val, "vibrato_rate_hz", ctx)?,
        vibrato_depth: req_f32(val, "vibrato_depth", ctx)?,
        scoop: req_f32(val, "scoop", ctx)?,
        flip: req_f32(val, "flip", ctx)?,
        fry: req_f32(val, "fry", ctx)?,
        double_width: req_f32(val, "double_width", ctx)?,
        gain_db: req_f32(val, "gain_db", ctx)?,
        refine_steps: req_u32(val, "refine_steps", ctx)?,
        refine_sigma: req_f32(val, "refine_sigma", ctx)?,
        clean_studio: req_f32(val, "clean_studio", ctx)?,
        mode,
    };
    Ok(sliders.clamped())
}

fn req_string(obj: &Value, key: &str, ctx: &str) -> Result<String, String> {
    obj.get(key)
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .ok_or_else(|| format!("{ctx}: missing or non-string field '{key}'"))
}

fn opt_string(obj: &Value, key: &str) -> Option<String> {
    obj.get(key).and_then(Value::as_str).map(ToOwned::to_owned)
}

fn req_f32(obj: &Value, key: &str, ctx: &str) -> Result<f32, String> {
    let n = obj
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("{ctx}: missing or non-numeric field '{key}'"))?;
    if !n.is_finite() {
        return Err(format!("{ctx}: non-finite number in field '{key}'"));
    }
    let f = n as f32;
    if !f.is_finite() {
        return Err(format!("{ctx}: float overflow in field '{key}'"));
    }
    Ok(f)
}

fn req_u32(obj: &Value, key: &str, ctx: &str) -> Result<u32, String> {
    let v = obj
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("{ctx}: missing or non-integer field '{key}'"))?;
    u32::try_from(v).map_err(|_| format!("{ctx}: integer overflow in field '{key}': {v}"))
}

fn req_midi(obj: &Value, key: &str, ctx: &str) -> Result<u8, String> {
    let v = req_u32(obj, key, ctx)?;
    if v > 127 {
        return Err(format!("{ctx}: MIDI note out of range 0..=127 in '{key}': {v}"));
    }
    Ok(v as u8)
}

#[inline]
fn clamp_finite(x: f32, min: f32, max: f32, default: f32) -> f32 {
    if x.is_finite() {
        x.clamp(min, max)
    } else {
        default
    }
}

fn normalize_lookup_key(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

// ---------------------------------------------------------------------------
// Deterministic Prompt-to-Slider Compiler
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Qualifier {
    Scale(f32, &'static str),
    Zero(&'static str),
}

#[derive(Clone, Copy)]
struct SliderRule {
    phrase: &'static str,
    breath: f32,
    tension: f32,
    chest_weight: f32,
    air: f32,
    brightness: f32,
    formant_shift_st: f32,
    vibrato_rate_hz: f32,
    vibrato_depth: f32,
    scoop: f32,
    flip: f32,
    fry: f32,
    double_width: f32,
    gain_db: f32,
    zero_vibrato: bool,
    zero_scoop: bool,
    zero_flip: bool,
    zero_double: bool,
    mode: Option<PerfMode>,
}

const fn rule(phrase: &'static str) -> SliderRule {
    SliderRule {
        phrase,
        breath: 0.0,
        tension: 0.0,
        chest_weight: 0.0,
        air: 0.0,
        brightness: 0.0,
        formant_shift_st: 0.0,
        vibrato_rate_hz: 0.0,
        vibrato_depth: 0.0,
        scoop: 0.0,
        flip: 0.0,
        fry: 0.0,
        double_width: 0.0,
        gain_db: 0.0,
        zero_vibrato: false,
        zero_scoop: false,
        zero_flip: false,
        zero_double: false,
        mode: None,
    }
}

/// Ordered longest-match-first deterministic modifier table from `PRESETS_AND_VST_SPEC.md` §3.2.
const PROMPT_RULES: &[SliderRule] = &[
    // Multi-word phrases (checked before single-word tokens).
    SliderRule {
        zero_vibrato: true,
        ..rule("zero vibrato")
    },
    SliderRule {
        zero_vibrato: true,
        ..rule("no vibrato")
    },
    SliderRule {
        double_width: 0.75,
        ..rule("double tracked")
    },
    SliderRule {
        double_width: 0.75,
        ..rule("double-tracked")
    },
    SliderRule {
        breath: 0.45,
        tension: -0.35,
        air: 0.25,
        vibrato_depth: -0.25,
        gain_db: 1.5,
        mode: Some(PerfMode::Soft),
        ..rule("close mic")
    },
    SliderRule {
        breath: 0.45,
        tension: -0.35,
        air: 0.25,
        vibrato_depth: -0.25,
        gain_db: 1.5,
        mode: Some(PerfMode::Soft),
        ..rule("close-mic")
    },
    // Warm / rounded family.
    SliderRule {
        chest_weight: 0.25,
        brightness: -0.20,
        tension: -0.05,
        ..rule("warmer")
    },
    SliderRule {
        chest_weight: 0.25,
        brightness: -0.20,
        tension: -0.05,
        ..rule("warmth")
    },
    SliderRule {
        chest_weight: 0.25,
        brightness: -0.20,
        tension: -0.05,
        ..rule("warm")
    },
    SliderRule {
        chest_weight: 0.25,
        brightness: -0.20,
        tension: -0.05,
        ..rule("cozy")
    },
    SliderRule {
        chest_weight: 0.25,
        brightness: -0.20,
        tension: -0.05,
        ..rule("rounded")
    },
    SliderRule {
        chest_weight: 0.25,
        brightness: -0.20,
        tension: -0.05,
        ..rule("analog")
    },
    // Smoky / gritty family.
    SliderRule {
        fry: 0.15,
        brightness: -0.10,
        breath: 0.10,
        chest_weight: 0.10,
        ..rule("smoky")
    },
    SliderRule {
        fry: 0.15,
        brightness: -0.10,
        breath: 0.10,
        chest_weight: 0.10,
        ..rule("raspy")
    },
    SliderRule {
        fry: 0.15,
        brightness: -0.10,
        breath: 0.10,
        chest_weight: 0.10,
        ..rule("husky")
    },
    SliderRule {
        fry: 0.15,
        brightness: -0.10,
        breath: 0.10,
        chest_weight: 0.10,
        ..rule("gritty")
    },
    // Breathy / airy family.
    SliderRule {
        breath: 0.30,
        air: 0.20,
        tension: -0.15,
        mode: Some(PerfMode::Soft),
        ..rule("breathy")
    },
    SliderRule {
        air: 0.30,
        breath: 0.20,
        tension: -0.10,
        mode: Some(PerfMode::Soft),
        ..rule("airy")
    },
    // Whisper / intimate family.
    SliderRule {
        breath: 0.45,
        tension: -0.35,
        air: 0.25,
        vibrato_depth: -0.25,
        gain_db: 1.5,
        mode: Some(PerfMode::Soft),
        ..rule("whisper")
    },
    SliderRule {
        breath: 0.45,
        tension: -0.35,
        air: 0.25,
        vibrato_depth: -0.25,
        gain_db: 1.5,
        mode: Some(PerfMode::Soft),
        ..rule("intimate")
    },
    SliderRule {
        breath: 0.45,
        tension: -0.35,
        air: 0.25,
        vibrato_depth: -0.25,
        gain_db: 1.5,
        mode: Some(PerfMode::Soft),
        ..rule("close")
    },
    SliderRule {
        breath: 0.45,
        tension: -0.35,
        air: 0.25,
        vibrato_depth: -0.25,
        gain_db: 1.5,
        mode: Some(PerfMode::Soft),
        ..rule("asmr")
    },
    // Soft family.
    SliderRule {
        tension: -0.20,
        breath: 0.15,
        brightness: -0.08,
        mode: Some(PerfMode::Soft),
        ..rule("soft")
    },
    SliderRule {
        tension: -0.20,
        breath: 0.15,
        brightness: -0.08,
        mode: Some(PerfMode::Soft),
        ..rule("gentle")
    },
    SliderRule {
        tension: -0.20,
        breath: 0.15,
        brightness: -0.08,
        mode: Some(PerfMode::Soft),
        ..rule("tender")
    },
    // Bright / crisp family.
    SliderRule {
        brightness: 0.30,
        air: 0.25,
        chest_weight: -0.10,
        mode: Some(PerfMode::Bright),
        ..rule("brighter")
    },
    SliderRule {
        brightness: 0.30,
        air: 0.25,
        chest_weight: -0.10,
        mode: Some(PerfMode::Bright),
        ..rule("bright")
    },
    SliderRule {
        brightness: 0.30,
        air: 0.25,
        chest_weight: -0.10,
        mode: Some(PerfMode::Bright),
        ..rule("crispy")
    },
    SliderRule {
        brightness: 0.30,
        air: 0.25,
        chest_weight: -0.10,
        mode: Some(PerfMode::Bright),
        ..rule("crisp")
    },
    SliderRule {
        brightness: 0.30,
        air: 0.25,
        chest_weight: -0.10,
        mode: Some(PerfMode::Bright),
        ..rule("sparkly")
    },
    SliderRule {
        brightness: 0.30,
        air: 0.25,
        chest_weight: -0.10,
        mode: Some(PerfMode::Bright),
        ..rule("present")
    },
    // Dark / moody family.
    SliderRule {
        brightness: -0.35,
        chest_weight: 0.30,
        formant_shift_st: -0.8,
        air: -0.15,
        ..rule("darker")
    },
    SliderRule {
        brightness: -0.35,
        chest_weight: 0.30,
        formant_shift_st: -0.8,
        air: -0.15,
        ..rule("dark")
    },
    SliderRule {
        brightness: -0.35,
        chest_weight: 0.30,
        formant_shift_st: -0.8,
        air: -0.15,
        ..rule("moody")
    },
    SliderRule {
        brightness: -0.35,
        chest_weight: 0.30,
        formant_shift_st: -0.8,
        air: -0.15,
        ..rule("noir")
    },
    SliderRule {
        brightness: -0.35,
        chest_weight: 0.30,
        formant_shift_st: -0.8,
        air: -0.15,
        ..rule("deep")
    },
    // Glass / ethereal family.
    SliderRule {
        air: 0.40,
        brightness: 0.30,
        chest_weight: -0.30,
        double_width: 0.15,
        ..rule("crystalline")
    },
    SliderRule {
        air: 0.40,
        brightness: 0.30,
        chest_weight: -0.30,
        double_width: 0.15,
        ..rule("ethereal")
    },
    SliderRule {
        air: 0.40,
        brightness: 0.30,
        chest_weight: -0.30,
        double_width: 0.15,
        ..rule("shimmer")
    },
    SliderRule {
        air: 0.40,
        brightness: 0.30,
        chest_weight: -0.30,
        double_width: 0.15,
        ..rule("glassy")
    },
    SliderRule {
        air: 0.40,
        brightness: 0.30,
        chest_weight: -0.30,
        double_width: 0.15,
        ..rule("glass")
    },
    // Velvet / smooth family.
    SliderRule {
        brightness: -0.10,
        chest_weight: 0.15,
        breath: 0.12,
        tension: -0.10,
        ..rule("velvet")
    },
    SliderRule {
        brightness: -0.10,
        chest_weight: 0.15,
        breath: 0.12,
        tension: -0.10,
        ..rule("silky")
    },
    SliderRule {
        brightness: -0.10,
        chest_weight: 0.15,
        breath: 0.12,
        tension: -0.10,
        ..rule("lush")
    },
    SliderRule {
        brightness: -0.10,
        chest_weight: 0.15,
        breath: 0.12,
        tension: -0.10,
        ..rule("smooth")
    },
    // Power / belt family.
    SliderRule {
        tension: 0.50,
        chest_weight: 0.25,
        breath: -0.15,
        brightness: 0.20,
        mode: Some(PerfMode::Power),
        ..rule("powerful")
    },
    SliderRule {
        tension: 0.50,
        chest_weight: 0.25,
        breath: -0.15,
        brightness: 0.20,
        mode: Some(PerfMode::Power),
        ..rule("belting")
    },
    SliderRule {
        tension: 0.50,
        chest_weight: 0.25,
        breath: -0.15,
        brightness: 0.20,
        mode: Some(PerfMode::Power),
        ..rule("stadium")
    },
    SliderRule {
        tension: 0.50,
        chest_weight: 0.25,
        breath: -0.15,
        brightness: 0.20,
        mode: Some(PerfMode::Power),
        ..rule("power")
    },
    SliderRule {
        tension: 0.50,
        chest_weight: 0.25,
        breath: -0.15,
        brightness: 0.20,
        mode: Some(PerfMode::Power),
        ..rule("arena")
    },
    SliderRule {
        tension: 0.50,
        chest_weight: 0.25,
        breath: -0.15,
        brightness: 0.20,
        mode: Some(PerfMode::Power),
        ..rule("anthem")
    },
    SliderRule {
        tension: 0.50,
        chest_weight: 0.25,
        breath: -0.15,
        brightness: 0.20,
        mode: Some(PerfMode::Power),
        ..rule("belt")
    },
    // Opera / classical family.
    SliderRule {
        tension: 0.45,
        vibrato_depth: 0.80,
        vibrato_rate_hz: 0.5,
        chest_weight: 0.30,
        breath: -0.12,
        mode: Some(PerfMode::Power),
        ..rule("classical")
    },
    SliderRule {
        tension: 0.45,
        vibrato_depth: 0.80,
        vibrato_rate_hz: 0.5,
        chest_weight: 0.30,
        breath: -0.12,
        mode: Some(PerfMode::Power),
        ..rule("operatic")
    },
    SliderRule {
        tension: 0.45,
        vibrato_depth: 0.80,
        vibrato_rate_hz: 0.5,
        chest_weight: 0.30,
        breath: -0.12,
        mode: Some(PerfMode::Power),
        ..rule("opera")
    },
    SliderRule {
        tension: 0.45,
        vibrato_depth: 0.80,
        vibrato_rate_hz: 0.5,
        chest_weight: 0.30,
        breath: -0.12,
        mode: Some(PerfMode::Power),
        ..rule("ring")
    },
    // Soul / R&B family.
    SliderRule {
        chest_weight: 0.25,
        scoop: 0.35,
        vibrato_depth: 0.25,
        brightness: -0.12,
        ..rule("soulful")
    },
    SliderRule {
        chest_weight: 0.25,
        scoop: 0.35,
        vibrato_depth: 0.25,
        brightness: -0.12,
        ..rule("soul")
    },
    SliderRule {
        chest_weight: 0.25,
        scoop: 0.35,
        vibrato_depth: 0.25,
        brightness: -0.12,
        ..rule("r&b")
    },
    SliderRule {
        chest_weight: 0.25,
        scoop: 0.35,
        vibrato_depth: 0.25,
        brightness: -0.12,
        ..rule("rnb")
    },
    // Deadpan / straight / rhythmic family.
    SliderRule {
        zero_vibrato: true,
        zero_scoop: true,
        zero_flip: true,
        mode: Some(PerfMode::Deadpan),
        ..rule("deadpan")
    },
    SliderRule {
        zero_vibrato: true,
        zero_scoop: true,
        zero_flip: true,
        mode: Some(PerfMode::Deadpan),
        ..rule("robotic")
    },
    SliderRule {
        zero_vibrato: true,
        zero_scoop: true,
        zero_flip: true,
        mode: Some(PerfMode::Deadpan),
        ..rule("robot")
    },
    SliderRule {
        zero_vibrato: true,
        zero_scoop: true,
        zero_flip: true,
        mode: Some(PerfMode::Deadpan),
        ..rule("tuned")
    },
    SliderRule {
        zero_vibrato: true,
        zero_scoop: true,
        zero_flip: true,
        mode: Some(PerfMode::Deadpan),
        ..rule("chant")
    },
    SliderRule {
        zero_vibrato: true,
        zero_scoop: true,
        zero_flip: true,
        mode: Some(PerfMode::Deadpan),
        ..rule("rap")
    },
    SliderRule {
        zero_vibrato: true,
        zero_scoop: true,
        ..rule("straight")
    },
    SliderRule {
        zero_vibrato: true,
        ..rule("flat")
    },
    // Direct expressive slider keywords.
    SliderRule {
        vibrato_depth: 0.45,
        ..rule("vibrato")
    },
    SliderRule {
        scoop: 0.40,
        ..rule("scoop")
    },
    SliderRule {
        flip: 0.45,
        ..rule("flip")
    },
    SliderRule {
        fry: 0.35,
        ..rule("fry")
    },
    // Stereo width / doubling / choral family.
    SliderRule {
        double_width: 0.75,
        ..rule("ensemble")
    },
    SliderRule {
        double_width: 0.75,
        ..rule("doubled")
    },
    SliderRule {
        double_width: 0.75,
        ..rule("double")
    },
    SliderRule {
        double_width: 0.75,
        ..rule("chorus")
    },
    SliderRule {
        double_width: 0.75,
        ..rule("choral")
    },
    SliderRule {
        double_width: 0.75,
        ..rule("choir")
    },
    SliderRule {
        double_width: 0.75,
        ..rule("wide")
    },
    SliderRule {
        zero_double: true,
        ..rule("centered")
    },
    SliderRule {
        zero_double: true,
        ..rule("mono")
    },
    SliderRule {
        zero_double: true,
        ..rule("dry")
    },
    // Formant / weight family.
    SliderRule {
        formant_shift_st: -1.5,
        chest_weight: 0.25,
        ..rule("masculine")
    },
    SliderRule {
        formant_shift_st: -1.5,
        chest_weight: 0.25,
        ..rule("heavier")
    },
    SliderRule {
        formant_shift_st: -1.5,
        chest_weight: 0.25,
        ..rule("bigger")
    },
    SliderRule {
        formant_shift_st: -1.5,
        chest_weight: 0.25,
        ..rule("older")
    },
    SliderRule {
        formant_shift_st: -1.5,
        chest_weight: 0.25,
        ..rule("chest")
    },
    SliderRule {
        formant_shift_st: 1.8,
        brightness: 0.30,
        chest_weight: -0.25,
        flip: 0.30,
        ..rule("hyperpop")
    },
    SliderRule {
        formant_shift_st: 1.8,
        brightness: 0.30,
        chest_weight: -0.25,
        flip: 0.30,
        ..rule("smaller")
    },
    SliderRule {
        formant_shift_st: 1.8,
        brightness: 0.30,
        chest_weight: -0.25,
        flip: 0.30,
        ..rule("younger")
    },
    SliderRule {
        formant_shift_st: 1.8,
        brightness: 0.30,
        chest_weight: -0.25,
        flip: 0.30,
        ..rule("j-pop")
    },
    SliderRule {
        formant_shift_st: 1.8,
        brightness: 0.30,
        chest_weight: -0.25,
        flip: 0.30,
        ..rule("anime")
    },
    SliderRule {
        formant_shift_st: 1.8,
        brightness: 0.30,
        chest_weight: -0.25,
        flip: 0.30,
        ..rule("jpop")
    },
    SliderRule {
        formant_shift_st: 1.8,
        brightness: 0.30,
        chest_weight: -0.25,
        flip: 0.30,
        ..rule("cute")
    },
    // Retro / lo-fi family.
    SliderRule {
        brightness: -0.25,
        air: -0.20,
        ..rule("vocalizer")
    },
    SliderRule {
        brightness: -0.25,
        air: -0.20,
        ..rule("vintage")
    },
    SliderRule {
        brightness: -0.25,
        air: -0.20,
        ..rule("retro")
    },
    SliderRule {
        brightness: -0.25,
        air: -0.20,
        ..rule("lo-fi")
    },
    SliderRule {
        brightness: -0.25,
        air: -0.20,
        ..rule("lofi")
    },
    SliderRule {
        brightness: -0.25,
        air: -0.20,
        ..rule("nsf")
    },
];

/// Deterministically compiles natural-language trait keywords into clamped slider deltas.
///
/// Returns `(updated_state, matched_rules)` in exact left-to-right scan order with zero LLM or
/// network calls. Preceding qualifiers scale the following rule:
/// - `"slightly" | "subtle" | "touch of" | "hint of"` -> `0.5x`
/// - `"very" | "super" | "ultra" | "heavy" | "extra"` -> `1.5x`
/// - `"less" | "reduce"` -> `-0.6x`
/// - `"no" | "zero" | "without"` -> zeroes the following rule's primary sliders
pub fn compile_prompt_to_sliders(base: &SliderState, prompt: &str) -> (SliderState, Vec<String>) {
    let tokens = tokenize_prompt(prompt);
    let mut out = base.clamped();
    let mut matched = Vec::new();
    let mut pending_mode: Option<PerfMode> = None;

    let mut idx = 0usize;
    let mut pending_qual: Option<Qualifier> = None;
    let mut qual_ttl = 0u8;

    while idx < tokens.len() {
        // Check 2-token qualifiers first.
        if let Some(q2) = match_qualifier_2(&tokens[idx..]) {
            pending_qual = Some(q2);
            qual_ttl = 2;
            idx += 2;
            continue;
        }

        // Longest-match-first rule lookup (2-token phrases before 1-token keywords).
        if let Some((rule, consumed)) = match_rule(&tokens[idx..]) {
            let qual = if qual_ttl > 0 { pending_qual } else { None };
            match qual {
                Some(Qualifier::Zero(qlabel)) => {
                    apply_rule_zero(&mut out, rule);
                    matched.push(format!("{qlabel} {}", rule.phrase));
                }
                Some(Qualifier::Scale(scale, qlabel)) => {
                    apply_rule_scaled(&mut out, rule, scale);
                    matched.push(format!("{qlabel} {}", rule.phrase));
                }
                None => {
                    apply_rule_scaled(&mut out, rule, 1.0);
                    matched.push(rule.phrase.to_string());
                }
            }
            // Mode applies on non-negated rules with priority `deadpan > power > soft > bright`.
            if !matches!(qual, Some(Qualifier::Zero(_))) {
                if let Some(m) = rule.mode {
                    let replace = match pending_mode {
                        None => true,
                        Some(cur) => m.priority() >= cur.priority(),
                    };
                    if replace {
                        pending_mode = Some(m);
                    }
                }
            }
            pending_qual = None;
            qual_ttl = 0;
            idx += consumed;
            continue;
        }

        // Check 1-token qualifier.
        if let Some(q1) = match_qualifier_1(tokens[idx].as_str()) {
            pending_qual = Some(q1);
            qual_ttl = 2;
            idx += 1;
            continue;
        }

        if qual_ttl > 0 {
            qual_ttl -= 1;
            if qual_ttl == 0 {
                pending_qual = None;
            }
        }
        idx += 1;
    }

    if let Some(m) = pending_mode {
        out.mode = m;
        if m == PerfMode::Deadpan {
            out.vibrato_depth = 0.0;
            out.scoop = 0.0;
            out.flip = 0.0;
        }
    }
    (out.clamped(), matched)
}

fn tokenize_prompt(prompt: &str) -> Vec<String> {
    let mut cleaned = String::with_capacity(prompt.len());
    for ch in prompt.chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_alphanumeric() || matches!(lower, '+' | '-' | '&') {
            cleaned.push(lower);
        } else {
            cleaned.push(' ');
        }
    }
    cleaned
        .split_whitespace()
        .map(ToOwned::to_owned)
        .collect()
}

fn match_qualifier_2(rest: &[String]) -> Option<Qualifier> {
    if rest.len() < 2 {
        return None;
    }
    match (rest[0].as_str(), rest[1].as_str()) {
        ("touch", "of") => Some(Qualifier::Scale(0.5, "touch of")),
        ("hint", "of") => Some(Qualifier::Scale(0.5, "hint of")),
        _ => None,
    }
}

fn match_qualifier_1(tok: &str) -> Option<Qualifier> {
    match tok {
        "slightly" => Some(Qualifier::Scale(0.5, "slightly")),
        "subtle" => Some(Qualifier::Scale(0.5, "subtle")),
        "very" => Some(Qualifier::Scale(1.5, "very")),
        "super" => Some(Qualifier::Scale(1.5, "super")),
        "ultra" => Some(Qualifier::Scale(1.5, "ultra")),
        "heavy" => Some(Qualifier::Scale(1.5, "heavy")),
        "extra" => Some(Qualifier::Scale(1.5, "extra")),
        "less" => Some(Qualifier::Scale(-0.6, "less")),
        "reduce" => Some(Qualifier::Scale(-0.6, "reduce")),
        "no" => Some(Qualifier::Zero("no")),
        "zero" => Some(Qualifier::Zero("zero")),
        "without" => Some(Qualifier::Zero("without")),
        _ => None,
    }
}

fn match_rule(rest: &[String]) -> Option<(&'static SliderRule, usize)> {
    if rest.len() >= 2 {
        let two = format!("{} {}", rest[0], rest[1]);
        if let Some(r) = PROMPT_RULES.iter().find(|r| r.phrase == two) {
            return Some((r, 2));
        }
    }
    if let Some(tok) = rest.first() {
        if let Some(r) = PROMPT_RULES.iter().find(|r| r.phrase == tok.as_str()) {
            return Some((r, 1));
        }
    }
    None
}

fn apply_rule_scaled(state: &mut SliderState, r: &SliderRule, scale: f32) {
    state.breath += r.breath * scale;
    state.tension += r.tension * scale;
    state.chest_weight += r.chest_weight * scale;
    state.air += r.air * scale;
    state.brightness += r.brightness * scale;
    state.formant_shift_st += r.formant_shift_st * scale;
    state.vibrato_rate_hz += r.vibrato_rate_hz * scale;
    state.vibrato_depth += r.vibrato_depth * scale;
    state.scoop += r.scoop * scale;
    state.flip += r.flip * scale;
    state.fry += r.fry * scale;
    state.double_width += r.double_width * scale;
    state.gain_db += r.gain_db * scale;

    if scale >= 0.0 {
        if r.zero_vibrato {
            state.vibrato_depth = 0.0;
        }
        if r.zero_scoop {
            state.scoop = 0.0;
        }
        if r.zero_flip {
            state.flip = 0.0;
        }
        if r.zero_double {
            state.double_width = 0.0;
        }
    }
}

fn apply_rule_zero(state: &mut SliderState, r: &SliderRule) {
    if r.vibrato_depth != 0.0 || r.zero_vibrato {
        state.vibrato_depth = 0.0;
    }
    if r.scoop != 0.0 || r.zero_scoop {
        state.scoop = 0.0;
    }
    if r.flip != 0.0 || r.zero_flip {
        state.flip = 0.0;
    }
    if r.fry != 0.0 {
        state.fry = 0.0;
    }
    if r.double_width != 0.0 || r.zero_double {
        state.double_width = 0.0;
    }
    if r.breath > 0.0 {
        state.breath = 0.0;
    }
    if r.air > 0.0 {
        state.air = 0.0;
    }
    if r.chest_weight != 0.0 {
        state.chest_weight = CHEST_WEIGHT_DEFAULT;
    }
    if r.brightness != 0.0 {
        state.brightness = BRIGHTNESS_DEFAULT;
    }
    if r.formant_shift_st != 0.0 {
        state.formant_shift_st = FORMANT_SHIFT_DEFAULT;
    }
    if r.tension != 0.0 {
        state.tension = TENSION_DEFAULT;
    }
}

// ---------------------------------------------------------------------------
// Zero-Dependency Real-Time Rust DSP Post-Chain (RBJ Biquads + Haas Doubler)
// ---------------------------------------------------------------------------

/// Direct-Form II Transposed 2nd-order biquad filter in `f64` precision.
#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    #[inline]
    fn from_normalized(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Self {
        let inv_a0 = if a0.abs() > 1e-18 { 1.0 / a0 } else { 1.0 };
        Self {
            b0: b0 * inv_a0,
            b1: b1 * inv_a0,
            b2: b2 * inv_a0,
            a1: a1 * inv_a0,
            a2: a2 * inv_a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn low_shelf(sr: f64, freq_hz: f64, q: f64, gain_db: f64) -> Self {
        let fc = freq_hz.clamp(10.0, 0.45 * sr);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q.max(0.1));
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let b0 = a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha;
        Self::from_normalized(b0, b1, b2, a0, a1, a2)
    }

    fn high_shelf(sr: f64, freq_hz: f64, q: f64, gain_db: f64) -> Self {
        let fc = freq_hz.clamp(10.0, 0.45 * sr);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q.max(0.1));
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha;
        Self::from_normalized(b0, b1, b2, a0, a1, a2)
    }

    fn peaking_eq(sr: f64, freq_hz: f64, q: f64, gain_db: f64) -> Self {
        let fc = freq_hz.clamp(10.0, 0.45 * sr);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q.max(0.1));

        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos_w0;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha / a;
        Self::from_normalized(b0, b1, b2, a0, a1, a2)
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Short Schroeder all-pass delay line used for stereo decorrelation in the micro-doubler.
struct AllPassDelay {
    buf: Vec<f32>,
    idx: usize,
    gain: f32,
}

impl AllPassDelay {
    fn new(len: usize, gain: f32) -> Self {
        Self {
            buf: vec![0.0; len.max(1)],
            idx: 0,
            gain,
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let delayed = self.buf[self.idx];
        let y = -self.gain * x + delayed;
        self.buf[self.idx] = x + self.gain * y;
        self.idx += 1;
        if self.idx >= self.buf.len() {
            self.idx = 0;
        }
        y
    }
}

/// Applies the zero-dependency real-time DSP post-chain to a mono buffer.
///
/// Neutral bypass state (anchored to `ursula/presets/v1` defaults):
/// `chest_weight = 0.0`, `air = 0.25`, `brightness = 0.0`, `fry <= 0.15`, `gain_db = 0.0`,
/// `double_width <= 0.05`.
///
/// Stages:
/// 1. Chest low-shelf (`220 Hz`, `Q = 0.707`, `±4.5 dB` from `chest_weight`).
/// 2. Brightness tilt high-shelf (`1.2 kHz`, `Q = 0.707`, `±3.5 dB`) + presence bell
///    (`3.2 kHz`, `Q = 1.2`, `±2.0 dB`).
/// 3. Air high-shelf (`8.5 kHz`, `Q = 0.65`, `-2.0..+6.0 dB` anchored at `air = 0.25`).
/// 4. Subtle asymmetric soft-clip warmth saturation + 15 Hz DC blocker when `fry > 0.15`.
/// 5. Balanced Haas micro-doubler (`~9.4 ms` / `~13.3 ms` + slow drift + 2-stage all-pass)
///    when `double_width > 0.05`, returning `(left, Some(right))`; otherwise `(mono, None)`.
/// 6. Output `gain_db` trim + C1-smooth soft ceiling limiter (`-0.3 dBFS`, untouched below `0.90`).
pub fn apply_slider_dsp(
    samples: &[f32],
    sr: u32,
    sliders: &SliderState,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let s = sliders.clamped();
    let stereo = s.double_width > DOUBLE_WIDTH_THRESHOLD;
    if samples.is_empty() {
        return (Vec::new(), stereo.then(Vec::new));
    }

    let sr_f = sr as f64;
    let chest_db = (s.chest_weight as f64) * 4.5;
    let bright_tilt_db = (s.brightness as f64) * 3.5;
    let bright_bell_db = (s.brightness as f64) * 2.0;
    let air_db = ((s.air - AIR_DEFAULT) as f64) * 8.0;

    let mut chest_eq = (sr > 0 && chest_db.abs() >= 1e-4)
        .then(|| Biquad::low_shelf(sr_f, 220.0, 0.707_106_78, chest_db));
    let mut tilt_eq = (sr > 0 && bright_tilt_db.abs() >= 1e-4)
        .then(|| Biquad::high_shelf(sr_f, 1_200.0, 0.707_106_78, bright_tilt_db));
    let mut presence_eq = (sr > 0 && bright_bell_db.abs() >= 1e-4)
        .then(|| Biquad::peaking_eq(sr_f, 3_200.0, 1.2, bright_bell_db));
    let mut air_eq = (sr > 0 && air_db.abs() >= 1e-4)
        .then(|| Biquad::high_shelf(sr_f, 8_500.0, 0.65, air_db));

    let fry_amt = if s.fry > FRY_SAT_THRESHOLD {
        ((s.fry - FRY_SAT_THRESHOLD) / (1.0 - FRY_SAT_THRESHOLD)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dc_r = if sr > 0 {
        (1.0 - (2.0 * PI * 15.0 / sr_f)).clamp(0.9, 0.9999)
    } else {
        0.998
    };
    let mut dc_prev_x = 0.0_f64;
    let mut dc_prev_y = 0.0_f64;

    let mut mono = Vec::with_capacity(samples.len());
    for &raw in samples {
        let mut x = if raw.is_finite() { raw as f64 } else { 0.0 };
        if let Some(ref mut f) = chest_eq {
            x = f.process(x);
        }
        if let Some(ref mut f) = tilt_eq {
            x = f.process(x);
        }
        if let Some(ref mut f) = presence_eq {
            x = f.process(x);
        }
        if let Some(ref mut f) = air_eq {
            x = f.process(x);
        }
        if fry_amt > 0.0 {
            x = apply_fry_saturation(x, fry_amt as f64);
            let y_dc = x - dc_prev_x + dc_r * dc_prev_y;
            dc_prev_x = x;
            dc_prev_y = y_dc;
            x = y_dc;
        }
        mono.push(if x.is_finite() { x as f32 } else { 0.0 });
    }

    let gain_lin = if s.gain_db.abs() < 1e-5 {
        1.0_f32
    } else {
        10.0_f32.powf(s.gain_db / 20.0)
    };

    if !stereo || sr == 0 {
        for sample in &mut mono {
            *sample = soft_limit(*sample * gain_lin);
        }
        return (mono, stereo.then(|| vec![0.0; samples.len()]));
    }

    // Balanced Haas micro-doubler + 2-stage all-pass decorrelation (mono-sum cancels side cleanly).
    let w = ((s.double_width - DOUBLE_WIDTH_THRESHOLD) / (1.0 - DOUBLE_WIDTH_THRESHOLD))
        .clamp(0.0, 1.0);
    let scale_len = |at_48k: usize| -> usize {
        ((at_48k as f64 * sr_f) / 48_000.0).round().max(1.0) as usize
    };
    let delay_l_base = 0.009_4 * sr_f; // 9.4 ms
    let delay_r_base = 0.013_3 * sr_f; // 13.3 ms
    let mod_depth = 0.000_55 * sr_f; // ±0.55 ms slow pitch-drift decorrelation
    let max_delay = (delay_r_base + mod_depth).ceil() as usize + 4;
    let mut ring = vec![0.0_f32; max_delay];
    let mut write_idx = 0usize;

    let mut ap_l1 = AllPassDelay::new(scale_len(83), 0.50);
    let mut ap_l2 = AllPassDelay::new(scale_len(193), -0.42);
    let mut ap_r1 = AllPassDelay::new(scale_len(113), 0.52);
    let mut ap_r2 = AllPassDelay::new(scale_len(229), -0.45);

    let lfo_l_inc = 2.0 * PI * 0.55 / sr_f;
    let lfo_r_inc = 2.0 * PI * 0.79 / sr_f;
    let norm = 1.0 / (1.0 + 0.5 * w * w).sqrt();

    let mut left = Vec::with_capacity(mono.len());
    let mut right = Vec::with_capacity(mono.len());

    for (n, &dry) in mono.iter().enumerate() {
        ring[write_idx] = dry;

        let dl_pos = delay_l_base + mod_depth * (n as f64 * lfo_l_inc).sin();
        let dr_pos = delay_r_base + mod_depth * (n as f64 * lfo_r_inc + 1.1).sin();

        let dl = ap_l2.process(ap_l1.process(read_ring_linear(&ring, write_idx, dl_pos)));
        let dr = ap_r2.process(ap_r1.process(read_ring_linear(&ring, write_idx, dr_pos)));

        let side = 0.5 * (dl - dr);
        let out_l = (dry + w * side) * norm * gain_lin;
        let out_r = (dry - w * side) * norm * gain_lin;

        left.push(soft_limit(out_l));
        right.push(soft_limit(out_r));

        write_idx += 1;
        if write_idx >= ring.len() {
            write_idx = 0;
        }
    }

    (left, Some(right))
}

#[inline]
fn read_ring_linear(ring: &[f32], write_idx: usize, delay_samples: f64) -> f32 {
    let len = ring.len();
    let d = delay_samples.clamp(0.0, (len.saturating_sub(2)) as f64);
    let i0 = d.floor() as usize;
    let frac = (d - i0 as f64) as f32;
    let p0 = (write_idx + len - (i0 % len)) % len;
    let p1 = (write_idx + len - ((i0 + 1) % len)) % len;
    ring[p0] + (ring[p1] - ring[p0]) * frac
}

#[inline]
fn apply_fry_saturation(x: f64, amt: f64) -> f64 {
    let drive = 1.0 + 2.2 * amt;
    let bias = 0.12 * amt;
    let tb = bias.tanh();
    let shaped = (x * drive + bias).tanh() - tb;
    let slope0 = drive * (1.0 - tb * tb);
    let wet = if slope0 > 1e-6 { shaped / slope0 } else { shaped };
    x + 0.55 * amt * (wet - x)
}

#[inline]
fn soft_limit(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let ax = x.abs();
    if ax <= LIMITER_KNEE {
        return x;
    }
    let headroom = LIMITER_CEILING - LIMITER_KNEE;
    let compressed = LIMITER_KNEE + headroom * ((ax - LIMITER_KNEE) / headroom).tanh();
    compressed.min(LIMITER_CEILING).copysign(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    const VAULT_PATH: &str = "/Users/xmacbookm5/Projects/ursula/models/presets/ursula_presets_v1.json";

    fn sine_wave(freq_hz: f32, sr: u32, n_samples: usize, amp: f32) -> Vec<f32> {
        let w = 2.0 * std::f32::consts::PI * freq_hz / sr as f32;
        (0..n_samples).map(|i| amp * (w * i as f32).sin()).collect()
    }

    fn rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = samples.iter().map(|&x| (x as f64) * (x as f64)).sum();
        (sum_sq / samples.len() as f64).sqrt() as f32
    }

    fn pearson_corr(a: &[f32], b: &[f32]) -> f64 {
        let n = a.len().min(b.len());
        if n == 0 {
            return 0.0;
        }
        let ma = a[..n].iter().map(|&x| x as f64).sum::<f64>() / n as f64;
        let mb = b[..n].iter().map(|&x| x as f64).sum::<f64>() / n as f64;
        let mut cov = 0.0;
        let mut va = 0.0;
        let mut vb = 0.0;
        for i in 0..n {
            let da = a[i] as f64 - ma;
            let db = b[i] as f64 - mb;
            cov += da * db;
            va += da * da;
            vb += db * db;
        }
        let denom = (va * vb).sqrt();
        if denom < 1e-18 { 0.0 } else { cov / denom }
    }

    #[test]
    fn test_load_real_preset_vault_all_18() {
        let vault = PresetVault::load_from_file(VAULT_PATH).expect("real vault must load");
        assert_eq!(vault.schema, PRESETS_SCHEMA_V1);
        assert_eq!(vault.presets.len(), 18);

        let silk = vault
            .find_by_id_or_name("01_pop_lead_silk")
            .expect("lookup by id");
        assert_eq!(silk.voice_id, 0);
        assert_eq!(silk.voice_slug, "natalie_2");
        assert_eq!(silk.model_file, "ursula_flow2_22.bin");
        assert!(!silk.preview);

        let smoky = vault
            .find_by_id_or_name("smoky baritone")
            .expect("case-insensitive lookup by name");
        assert_eq!(smoky.voice_id, 22);
        assert_eq!(smoky.model_file, "ursula_flow2_29.bin");
        assert!(smoky.preview);

        let retro = vault
            .find_by_id_or_name("NYL_II")
            .expect("lookup by voice_slug");
        assert_eq!(retro.vocoder, VocoderKind::Retro);
        assert_eq!(retro.sliders.mode, PerfMode::Deadpan);

        let norm = vault
            .find_by_id_or_name("bright-anime-jpop")
            .expect("normalized lookup");
        assert_eq!(norm.id, "12_bright_anime_jpop");

        assert!(vault.find_by_id_or_name("does_not_exist").is_none());
        assert!(vault.find_by_id_or_name("   ").is_none());

        let summary_raw = vault.to_json_summary();
        let parsed = json::parse(&summary_raw).expect("summary must be valid JSON");
        assert_eq!(parsed.get("preset_count").and_then(Value::as_u64), Some(18));
        assert_eq!(
            parsed
                .get("presets")
                .and_then(Value::as_array)
                .map(|a| a.len()),
            Some(18)
        );
    }

    #[test]
    fn test_vault_rejects_malformed_input_without_panicking() {
        assert!(PresetVault::from_json_str("not json").is_err());
        assert!(PresetVault::from_json_str(r#"{"schema":"wrong","version":"1","presets":[]}"#).is_err());
        assert!(PresetVault::from_json_str(r#"{"schema":"ursula/presets/v1","version":"1","presets":[{}]}"#).is_err());
        assert!(PresetVault::from_json_str(r#"{"schema":"ursula/presets/v1","version":"1","presets":[]}"#).is_ok());
    }

    #[test]
    fn test_prompt_compiler_determinism_stacking_and_clamping() {
        let base = SliderState::default();
        let (a, rules_a) = compile_prompt_to_sliders(&base, "warm smoky breathy wide");
        let (b, rules_b) = compile_prompt_to_sliders(&base, "warm smoky breathy wide");
        assert_eq!(a, b);
        assert_eq!(rules_a, rules_b);
        assert_eq!(rules_a, vec!["warm", "smoky", "breathy", "wide"]);

        assert!(a.chest_weight > base.chest_weight);
        assert!(a.brightness < base.brightness);
        assert!(a.breath > base.breath);
        assert!(a.air > base.air);
        assert!(a.fry > base.fry);
        assert!(a.double_width > 0.7);
        assert_eq!(a.mode, PerfMode::Soft);

        // Qualifier scaling and negation.
        let (half, h_rules) = compile_prompt_to_sliders(&base, "slightly breathy no vibrato");
        assert_eq!(h_rules, vec!["slightly breathy", "no vibrato"]);
        assert!((half.breath - (base.breath + 0.15)).abs() < 1e-5);
        assert_eq!(half.vibrato_depth, 0.0);

        // Extreme repetition must clamp strictly inside registry bounds.
        let (clamped, _) = compile_prompt_to_sliders(
            &base,
            "ultra whisper ultra whisper ultra whisper super bright super bright super power opera choral wide wide",
        );
        assert!(clamped.breath <= BREATH_MAX);
        assert!(clamped.tension >= TENSION_MIN && clamped.tension <= TENSION_MAX);
        assert!(clamped.chest_weight >= CHEST_WEIGHT_MIN && clamped.chest_weight <= CHEST_WEIGHT_MAX);
        assert!(clamped.air >= AIR_MIN && clamped.air <= AIR_MAX);
        assert!(clamped.brightness >= BRIGHTNESS_MIN && clamped.brightness <= BRIGHTNESS_MAX);
        assert!(clamped.vibrato_rate_hz <= VIBRATO_RATE_MAX);
        assert!(clamped.vibrato_depth <= VIBRATO_DEPTH_MAX);
        assert!(clamped.double_width <= DOUBLE_WIDTH_MAX);
        assert_eq!(clamped.mode, PerfMode::Power);

        // Deadpan overrides power regardless of order.
        let (dp, _) = compile_prompt_to_sliders(&base, "deadpan opera power");
        assert_eq!(dp.mode, PerfMode::Deadpan);
        assert_eq!(dp.vibrato_depth, 0.0);
        assert_eq!(dp.scoop, 0.0);
        assert_eq!(dp.flip, 0.0);

        // Morph endpoints and midpoint check.
        assert_eq!(SliderState::morph(&base, &a, 0.0), base.clamped());
        assert_eq!(SliderState::morph(&base, &a, 1.0), a.clamped());
        let mid = SliderState::morph(&base, &a, 0.5);
        assert!((mid.breath - 0.5 * (base.breath + a.breath)).abs() < 1e-5);
        assert_eq!(mid.mode, a.mode);
    }

    #[test]
    fn test_dsp_neutral_bypass_and_finiteness() {
        let sr = 48_000;
        let sig = sine_wave(440.0, sr, 4_800, 0.45);
        let neutral = SliderState::default();
        assert!(neutral.is_dsp_neutral());

        let (out_l, out_r) = apply_slider_dsp(&sig, sr, &neutral);
        assert!(out_r.is_none());
        assert_eq!(out_l.len(), sig.len());
        let max_err = sig
            .iter()
            .zip(out_l.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1e-6, "neutral bypass max_err={max_err}");

        // Non-finite inputs must never leak NaN or Inf.
        let dirty = vec![0.2, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.3];
        let mut active = SliderState::default();
        active.chest_weight = 0.6;
        active.fry = 0.5;
        active.double_width = 0.7;
        let (dl, dr) = apply_slider_dsp(&dirty, sr, &active);
        let dr = dr.expect("stereo output expected");
        assert!(dl.iter().chain(dr.iter()).all(|x| x.is_finite()));
    }

    #[test]
    fn test_dsp_eq_direction_fry_ceiling_and_stereo_width() {
        let sr = 48_000;
        let n = 12_000; // 250 ms for steady-state filter settling.

        // Chest low-shelf boosts 120 Hz and cuts when negative.
        let low = sine_wave(120.0, sr, n, 0.25);
        let mut chest_up = SliderState::default();
        chest_up.chest_weight = 0.9;
        let mut chest_dn = SliderState::default();
        chest_dn.chest_weight = -0.9;
        let (up_l, _) = apply_slider_dsp(&low, sr, &chest_up);
        let (dn_l, _) = apply_slider_dsp(&low, sr, &chest_dn);
        let base_rms = rms(&low[2_400..]);
        let up_rms = rms(&up_l[2_400..]);
        let dn_rms = rms(&dn_l[2_400..]);
        assert!(up_rms > base_rms * 1.25, "chest boost failed: {up_rms} vs {base_rms}");
        assert!(dn_rms < base_rms * 0.80, "chest cut failed: {dn_rms} vs {base_rms}");

        // Air high-shelf boosts 10 kHz relative to default air=0.25.
        let high = sine_wave(10_000.0, sr, n, 0.25);
        let mut air_up = SliderState::default();
        air_up.air = 1.0;
        let (air_l, _) = apply_slider_dsp(&high, sr, &air_up);
        let air_base_rms = rms(&high[2_400..]);
        let air_up_rms = rms(&air_l[2_400..]);
        assert!(
            air_up_rms > air_base_rms * 1.35,
            "air shelf boost failed at 10 kHz: {air_up_rms} vs {air_base_rms}"
        );

        // Brightness boosts 3.2 kHz presence.
        let mid = sine_wave(3_200.0, sr, n, 0.25);
        let mut br_up = SliderState::default();
        br_up.brightness = 0.9;
        let (br_l, _) = apply_slider_dsp(&mid, sr, &br_up);
        assert!(rms(&br_l[2_400..]) > rms(&mid[2_400..]) * 1.30);

        // Fry saturation adds gentle harmonic grit without DC blowup or silence offset.
        let mut fry_on = SliderState::default();
        fry_on.fry = 0.75;
        let (fry_silence, _) = apply_slider_dsp(&vec![0.0; 256], sr, &fry_on);
        assert!(fry_silence.iter().all(|&x| x.abs() < 1e-6));
        let tone = sine_wave(220.0, sr, n, 0.5);
        let (fry_tone, _) = apply_slider_dsp(&tone, sr, &fry_on);
        let fry_diff = tone[2_400..]
            .iter()
            .zip(fry_tone[2_400..].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(fry_diff > 0.02 && fry_tone.iter().all(|x| x.is_finite()));

        // Stereo micro-doubler decorrelates L/R and stays mono-compatible.
        let mut wide = SliderState::default();
        wide.double_width = 0.95;
        let complex: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / sr as f32;
                0.22 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                    + 0.14 * (2.0 * std::f32::consts::PI * 587.3 * t).sin()
                    + 0.09 * (2.0 * std::f32::consts::PI * 1_975.5 * t).sin()
            })
            .collect();
        let (wl, wr) = apply_slider_dsp(&complex, sr, &wide);
        let wr = wr.expect("stereo channel required when double_width > 0.05");
        let corr = pearson_corr(&wl[2_000..], &wr[2_000..]);
        assert!(corr < 0.85, "expected stereo decorrelation, got corr={corr:.3}");

        // Output gain + soft ceiling limiter stays strictly <= -0.3 dBFS.
        let hot = sine_wave(440.0, sr, 4_800, 1.0);
        let mut loud = SliderState::default();
        loud.gain_db = 12.0;
        let (lim_l, lim_r) = apply_slider_dsp(&hot, sr, &loud);
        assert!(lim_r.is_none());
        let peak = lim_l.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
        assert!(
            peak <= LIMITER_CEILING && peak > LIMITER_KNEE,
            "soft limiter ceiling violated: peak={peak}"
        );
    }
}
