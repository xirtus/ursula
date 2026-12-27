//! Zero-Dependency Pure-Rust C-ABI FFI for AU / VST3 / SwiftUI / Moan Hosting.
//!
//! Exports an opaque, thread-safe (`Send + Sync`) [`UrsulaEngineHandle`] that loads
//! `VOXFLOW2` and `VOXVOC01`/`VOXVOC02` weights into RAM **once** so repeated synthesis calls
//! incur **0 ms model-reload latency**.
//!
//! Safety & ABI invariants:
//! - Strictly 0 external runtime crates (`std` only).
//! - Every `extern "C"` entry point wraps its entire body in
//!   `std::panic::catch_unwind(AssertUnwindSafe(...))` so a Rust panic can never unwind across FFI.
//! - Every raw pointer is checked for null and every C string is validated as UTF-8.
//! - Every caller-provided output buffer is strictly bounds-checked and always NUL-terminated
//!   on a valid UTF-8 character boundary when `buf != NULL && cap > 0`.

use std::collections::HashMap;
use std::env;
use std::ffi::{c_char, CStr};
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Arc, Mutex};

use crate::expression::double_track_right_seed;
use crate::finish::VoiceFinish;
use crate::flow::align_lyrics_and_midi_lang;
use crate::flow2::{
    build_play_note_score, parse_phonemes_score, Flow2Params, MorphControl, VoxFlow2Model,
};
use crate::json::{self, Value as JsonValue};
use crate::melody_composer::{compose_melody, fnv1a_seed, MelodyRequest, VocalRange};
use crate::npc_markup::{parse_npc_script, NpcSegmentKind, NpcTelemetry};
use crate::osing::sha256_hex;
use crate::physics::{self, PhysicsSculptParams};
use crate::presets::{self, PresetVault, SliderState};
use crate::shell::{clone_shell_from_wav, load_shell};
use crate::svc::{convert_audio_svc, SvcOptions};
use crate::verify::verify_pcm_to_json;
use crate::vocos::{
    StreamingVocosConfig, StreamingVocosOwned, VocoderCarrierMode, VoxVocosModel,
    FLAG_PHASE_MOD_NOISE,
};
use crate::voice_dna::{arpabet_to_foreplay_viseme_id, extract_voice_dna_from_pcm};
use crate::wav::{write_wav_mono_format, write_wav_stereo_format, WavFormat};

/// Success status code.
pub const URSULA_OK: i32 = 0;
/// Required pointer argument was NULL.
pub const URSULA_ERR_NULL_PTR: i32 = -1;
/// Input C string was not valid UTF-8.
pub const URSULA_ERR_INVALID_UTF8: i32 = -2;
/// Invalid parameter value (e.g. out-of-range singer_id, NaN/Inf, invalid score/tempo).
pub const URSULA_ERR_INVALID_ARG: i32 = -3;
/// Failed to load model, preset vault, or `.shell` file.
pub const URSULA_ERR_MODEL_LOAD: i32 = -4;
/// Neural inference or vocoder synthesis failed.
pub const URSULA_ERR_SYNTH: i32 = -5;
/// File or WAV I/O failed.
pub const URSULA_ERR_IO: i32 = -6;
/// Caller-provided output buffer was too small (content was safely truncated and NUL-terminated).
pub const URSULA_ERR_BUFFER_TOO_SMALL: i32 = -7;
/// Internal Rust panic caught at the FFI boundary.
pub const URSULA_ERR_PANIC: i32 = -99;

/// `UrsulaSynthOptions::mode` for lyrics + MIDI CSV synthesis.
pub const URSULA_MODE_SING_LYRICS: u32 = 0;
/// `UrsulaSynthOptions::mode` for explicit phoneme score synthesis.
pub const URSULA_MODE_SING_PHONEMES: u32 = 1;
/// `UrsulaSynthOptions::mode` for single-note live audition.
pub const URSULA_MODE_PLAY_NOTE: u32 = 2;

const DEFAULT_PRESETS_REL_PATH: &str = "models/presets/ursula_presets_v1.json";
const MAX_CACHED_LORA_VOCODERS: usize = 8;

/// Versioned, zero-implicit-padding C-ABI synthesis options struct for
/// [`ursula_engine_synthesize_pcm_v2`].
///
/// Callers MUST set `struct_size = sizeof(UrsulaSynthOptions)` and `_pad0 = 0` so ABI drift
/// is caught deterministically with [`URSULA_ERR_INVALID_ARG`].
#[repr(C)]
pub struct UrsulaSynthOptions {
    /// MUST equal `sizeof(UrsulaSynthOptions)` (`160` bytes on 64-bit platforms).
    pub struct_size: usize,
    /// `0` = sing (`lyrics` + `midi_csv`), `1` = sing (`phonemes_score`), `2` = play_note (`vowel` + `midi_note` + `dur_sec`).
    pub mode: u32,
    pub singer_id: u32,
    /// Mode 0 lyrics string.
    pub lyrics: *const c_char,
    /// Mode 0 MIDI CSV string (e.g. `"60,62,64"` or `"60:1.0,62:0.5"`).
    pub midi_csv: *const c_char,
    /// Mode 1 explicit phoneme score string (e.g. `"sh ow 63 0.24; m iy 59 0.22"`).
    pub phonemes_score: *const c_char,
    /// Mode 2 optional vowel/syllable phoneme string (`NULL`/`""` defaults to `"aa"`).
    pub vowel: *const c_char,
    /// Optional language override (`NULL`/`""`/`"auto"` = auto-detect EN/JA/SV, or `"en"`/`"ja"`/`"sv"`).
    pub lang: *const c_char,
    /// Mode 0 tempo in BPM (`<= 0.0` defaults to `100.0`).
    pub tempo: f32,
    /// Mode 2 MIDI note number (clamped to `[36.0, 96.0]`).
    pub midi_note: f32,
    /// Mode 2 duration in seconds (clamped to `[0.08, 6.0]`).
    pub dur_sec: f32,
    /// Breathiness slider `[0.0, 1.0]`.
    pub breath: f32,
    /// Vocal tension slider `[-1.0, 1.0]`.
    pub tension: f32,
    /// Clean studio blend `[0.0, 1.0]`.
    pub clean_studio: f32,
    /// Chest weight slider `[-1.0, 1.0]`.
    pub chest: f32,
    /// High-frequency air slider `[0.0, 1.0]`.
    pub air: f32,
    /// Brightness tilt slider `[-1.0, 1.0]`.
    pub brightness: f32,
    /// Vocal fry slider `[0.0, 1.0]`.
    pub fry: f32,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// `0` = mono (unless widened by DSP), `!= 0` = parallel stereo double-track.
    pub double_track: i32,
    /// `< 0` = default (`0` or preset/shell value), `>= 0` = explicit refiner step count override.
    pub refine_steps: i32,
    /// `0` = model default, `!= 0` = force `FLAG_PHASE_MOD_NOISE`.
    pub phase_mod_noise: i32,
    /// Explicit alignment padding (MUST be `0`).
    pub _pad0: i32,
    /// Optional harmonic carrier override (`NULL`/`""`/`"default"` | `"flat"` | `"lf"` | `"brass"` | `"bowed"` | `"reed"`).
    pub carrier_mode: *const c_char,
    /// Optional post-synthesis in-place physical acoustics preset (`NULL`/`""`/`"neutral"` | `"vocal_silk"` | `"operatic_ring"` | `"breathy_intimate"`).
    pub physics_preset: *const c_char,
    /// Optional `.shell` path.
    pub shell_path: *const c_char,
    /// Optional preset vault id/name.
    pub preset_id: *const c_char,
    /// Optional natural-language modifier prompt.
    pub prompt: *const c_char,
}

impl Default for UrsulaSynthOptions {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            mode: URSULA_MODE_SING_LYRICS,
            singer_id: 0,
            lyrics: ptr::null(),
            midi_csv: ptr::null(),
            phonemes_score: ptr::null(),
            vowel: ptr::null(),
            lang: ptr::null(),
            tempo: 100.0,
            midi_note: 60.0,
            dur_sec: 0.5,
            breath: 0.2,
            tension: 0.0,
            clean_studio: 1.0,
            chest: 0.0,
            air: 0.25,
            brightness: 0.0,
            fry: 0.0,
            seed: 42,
            double_track: 0,
            refine_steps: -1,
            phase_mod_noise: 0,
            _pad0: 0,
            carrier_mode: ptr::null(),
            physics_preset: ptr::null(),
            shell_path: ptr::null(),
            preset_id: ptr::null(),
            prompt: ptr::null(),
        }
    }
}

/// Owned interleaved `f32` PCM buffer returned by [`ursula_engine_sing_pcm`] and
/// [`ursula_engine_play_note_pcm`].
/// Always release with [`ursula_engine_free_pcm`].
#[repr(C)]
pub struct UrsulaPcmBuffer {
    /// Interleaved `f32` PCM samples in `[-1.0, 1.0]` (`NULL` when empty or freed).
    pub samples: *mut f32,
    /// Total number of `f32` elements (`frames * channels`).
    pub sample_count: usize,
    /// Output sample rate in Hz (typically `48000`).
    pub sample_rate: u32,
    /// Channel count (`1` = mono, `2` = stereo).
    pub channels: u32,
}

impl UrsulaPcmBuffer {
    #[inline]
    const fn empty() -> Self {
        Self {
            samples: ptr::null_mut(),
            sample_count: 0,
            sample_rate: 0,
            channels: 0,
        }
    }
}

/// Static NUL-terminated engine version string (never dangling).
static URSULA_VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
static URSULA_FALLBACK_VERSION_CSTR: &[u8] = b"0.0.0\0";

/// Opaque in-memory handle holding preloaded `VOXFLOW2` acoustic + `VOXVOC01`/`VOXVOC02` vocoder
/// weights plus bounded in-RAM caches for folded `URSLORA1` vocoders and the preset vault so
/// consecutive renders execute with 0 ms model-reload and 0 ms re-fold overhead.
pub struct UrsulaEngineHandle {
    flow: VoxFlow2Model,
    vocoder: Arc<VoxVocosModel>,
    model_dir: Option<PathBuf>,
    lora_vocoder_cache: Mutex<HashMap<String, Arc<VoxVocosModel>>>,
    preset_vault_cache: Mutex<Option<Arc<PresetVault>>>,
}

/// Opaque, thread-safe (`Send + Sync`) handle holding an owned phase-continuous chunked
/// overlap-add streaming HNM-Vocos session (`Arc<VoxVocosModel>`-backed, so it stays valid
/// independently of [`UrsulaEngineHandle`] lifetime).
pub struct UrsulaStreamHandle {
    inner: Mutex<StreamingVocosOwned>,
}

/// Compute a canonical collision-free SHA-256 cache key for a slice of `URSLORA1` entries.
/// Returns `None` when no non-empty entries exist.
fn canonical_lora_cache_key(entries: &[String]) -> Option<String> {
    let mut non_empty = entries
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .peekable();
    non_empty.peek()?;
    let mut buf = Vec::new();
    for entry in non_empty {
        buf.extend_from_slice(&(entry.len() as u64).to_le_bytes());
        buf.extend_from_slice(entry.as_bytes());
    }
    Some(sha256_hex(&buf))
}

impl UrsulaEngineHandle {
    /// Return a vocoder `Arc` with `entries` folded in, hitting the bounded in-RAM cache
    /// whenever the canonical SHA-256 of `entries` has already been folded.
    fn resolve_vocoder_for_lora(&self, entries: &[String]) -> Result<Arc<VoxVocosModel>, String> {
        let Some(key) = canonical_lora_cache_key(entries) else {
            return Ok(Arc::clone(&self.vocoder));
        };

        {
            let cache = self
                .lora_vocoder_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = cache.get(&key) {
                return Ok(Arc::clone(hit));
            }
        }

        // Decode, SHA-256 verify, clone, and fold outside the mutex so parallel calls never block.
        let folded = Arc::new(self.vocoder.with_urslora1_entries(entries)?);

        let mut cache = self
            .lora_vocoder_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = cache.get(&key) {
            return Ok(Arc::clone(existing));
        }
        if cache.len() >= MAX_CACHED_LORA_VOCODERS {
            if let Some(evict_key) = cache.keys().next().cloned() {
                cache.remove(&evict_key);
            }
        }
        cache.insert(key, Arc::clone(&folded));
        Ok(folded)
    }

    /// Lazily load and cache `ursula_presets_v1.json` once in RAM.
    fn get_preset_vault(&self) -> Result<Arc<PresetVault>, String> {
        let mut guard = self
            .preset_vault_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(vault) = guard.as_ref() {
            return Ok(Arc::clone(vault));
        }
        let vault_path = resolve_presets_vault_path(self.model_dir.as_deref())?;
        let vault = Arc::new(PresetVault::load_from_file(&vault_path)?);
        *guard = Some(Arc::clone(&vault));
        Ok(vault)
    }
}

#[inline]
fn clamp_pcm_sample(s: f32) -> f32 {
    if s.is_finite() {
        s.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

fn interleave_stereo_clamped(left: &[f32], right: &[f32]) -> Vec<f32> {
    let frames = left.len().max(right.len());
    let mut out = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        out.push(clamp_pcm_sample(left.get(i).copied().unwrap_or(0.0)));
        out.push(clamp_pcm_sample(right.get(i).copied().unwrap_or(0.0)));
    }
    out
}

fn zero_pcm_buffer(pcm: *mut UrsulaPcmBuffer) {
    if !pcm.is_null() {
        // SAFETY: Caller provides a valid writable `UrsulaPcmBuffer` pointer when non-null.
        unsafe {
            *pcm = UrsulaPcmBuffer::empty();
        }
    }
}

/// Safely write `msg` into a C buffer `buf` of capacity `cap`, always NUL-terminating when
/// `buf` is non-null and `cap > 0`, and truncating cleanly on a UTF-8 character boundary.
///
/// Returns `true` if the full message (plus NUL terminator) fit without truncation.
fn write_c_string(buf: *mut c_char, cap: usize, msg: &str) -> bool {
    if buf.is_null() || cap == 0 {
        return false;
    }
    let sanitized;
    let src: &str = if msg.as_bytes().contains(&0) {
        sanitized = msg.replace('\0', " ");
        &sanitized
    } else {
        msg
    };

    let bytes = src.as_bytes();
    let max_payload = cap - 1;
    let (copy_len, truncated) = if bytes.len() <= max_payload {
        (bytes.len(), false)
    } else {
        let mut end = max_payload;
        while end > 0 && !src.is_char_boundary(end) {
            end -= 1;
        }
        (end, true)
    };

    // SAFETY: Caller guarantees `buf` points to at least `cap` writable bytes;
    // `copy_len < cap`, so both the copy and the trailing NUL byte are strictly in bounds.
    unsafe {
        if copy_len > 0 {
            ptr::copy_nonoverlapping(bytes.as_ptr(), buf as *mut u8, copy_len);
        }
        *(buf.add(copy_len) as *mut u8) = 0;
    }
    !truncated
}

fn clear_c_string(buf: *mut c_char, cap: usize) {
    if !buf.is_null() && cap > 0 {
        // SAFETY: `buf` is non-null and `cap > 0`, so writing a single NUL byte at index 0 is valid.
        unsafe {
            *(buf as *mut u8) = 0;
        }
    }
}

fn read_required_cstr<'a>(ptr: *const c_char, name: &str) -> Result<&'a str, (i32, String)> {
    if ptr.is_null() {
        return Err((URSULA_ERR_NULL_PTR, format!("required pointer '{name}' is NULL")));
    }
    // SAFETY: Non-null C string pointer provided by caller.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    cstr.to_str()
        .map_err(|e| (URSULA_ERR_INVALID_UTF8, format!("invalid UTF-8 in '{name}': {e}")))
}

fn read_optional_cstr<'a>(ptr: *const c_char, name: &str) -> Result<Option<&'a str>, (i32, String)> {
    if ptr.is_null() {
        return Ok(None);
    }
    // SAFETY: Non-null C string pointer provided by caller.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    let s = cstr
        .to_str()
        .map_err(|e| (URSULA_ERR_INVALID_UTF8, format!("invalid UTF-8 in '{name}': {e}")))?;
    if s.is_empty() {
        Ok(None)
    } else {
        Ok(Some(s))
    }
}

fn resolve_presets_vault_path(model_dir: Option<&Path>) -> Result<PathBuf, String> {
    let cwd_cand = PathBuf::from(DEFAULT_PRESETS_REL_PATH);
    if cwd_cand.is_file() {
        return Ok(cwd_cand);
    }
    if let Some(dir) = model_dir {
        let direct = dir.join("presets/ursula_presets_v1.json");
        if direct.is_file() {
            return Ok(direct);
        }
        for anc in dir.ancestors().take(6) {
            let cand = anc.join(DEFAULT_PRESETS_REL_PATH);
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            for anc in exe_dir.ancestors().take(6) {
                let cand = anc.join(DEFAULT_PRESETS_REL_PATH);
                if cand.is_file() {
                    return Ok(cand);
                }
            }
        }
    }
    Err(format!(
        "could not locate preset vault '{}' relative to cwd, model directory, or executable",
        DEFAULT_PRESETS_REL_PATH
    ))
}

#[inline]
fn round4(v: f32) -> f64 {
    if v.is_finite() {
        ((v as f64) * 10_000.0).round() / 10_000.0
    } else {
        0.0
    }
}

fn slider_state_to_json(s: &SliderState) -> JsonValue {
    JsonValue::Object(vec![
        ("breath".to_string(), JsonValue::Number(round4(s.breath))),
        ("tension".to_string(), JsonValue::Number(round4(s.tension))),
        (
            "chest_weight".to_string(),
            JsonValue::Number(round4(s.chest_weight)),
        ),
        ("air".to_string(), JsonValue::Number(round4(s.air))),
        (
            "brightness".to_string(),
            JsonValue::Number(round4(s.brightness)),
        ),
        (
            "formant_shift_st".to_string(),
            JsonValue::Number(round4(s.formant_shift_st)),
        ),
        (
            "vibrato_rate_hz".to_string(),
            JsonValue::Number(round4(s.vibrato_rate_hz)),
        ),
        (
            "vibrato_depth".to_string(),
            JsonValue::Number(round4(s.vibrato_depth)),
        ),
        ("scoop".to_string(), JsonValue::Number(round4(s.scoop))),
        ("flip".to_string(), JsonValue::Number(round4(s.flip))),
        ("fry".to_string(), JsonValue::Number(round4(s.fry))),
        (
            "double_width".to_string(),
            JsonValue::Number(round4(s.double_width)),
        ),
        ("gain_db".to_string(), JsonValue::Number(round4(s.gain_db))),
        (
            "refine_steps".to_string(),
            JsonValue::Number(s.refine_steps as f64),
        ),
        (
            "refine_sigma".to_string(),
            JsonValue::Number(round4(s.refine_sigma)),
        ),
        (
            "clean_studio".to_string(),
            JsonValue::Number(round4(s.clean_studio)),
        ),
        (
            "mode".to_string(),
            JsonValue::String(s.mode.as_str().to_string()),
        ),
    ])
}

/// Returns a static NUL-terminated UTF-8 version string (e.g. `"0.2.0"`).
/// The returned pointer is valid for the lifetime of the process and must NOT be freed.
#[no_mangle]
pub extern "C" fn ursula_version() -> *const c_char {
    match catch_unwind(AssertUnwindSafe(|| URSULA_VERSION_CSTR.as_ptr() as *const c_char)) {
        Ok(ptr) => ptr,
        Err(_) => URSULA_FALLBACK_VERSION_CSTR.as_ptr() as *const c_char,
    }
}

/// Loads `VOXFLOW2` acoustic model and `VOXVOC01`/`VOXVOC02` HNM-Vocos vocoder into RAM once.
///
/// Returns an opaque handle on success, or `NULL` on failure (writing a NUL-terminated error
/// message into `err_buf` if `err_buf != NULL && err_cap > 0`).
/// Free the returned handle with [`ursula_engine_destroy`].
#[no_mangle]
pub extern "C" fn ursula_engine_create(
    flow_path: *const c_char,
    vocoder_path: *const c_char,
    err_buf: *mut c_char,
    err_cap: usize,
) -> *mut UrsulaEngineHandle {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<*mut UrsulaEngineHandle, String> {
        clear_c_string(err_buf, err_cap);
        let flow_str = read_required_cstr(flow_path, "flow_path").map_err(|(_, m)| m)?;
        let voc_str = read_required_cstr(vocoder_path, "vocoder_path").map_err(|(_, m)| m)?;

        let flow_bytes = fs::read(flow_str)
            .map_err(|e| format!("failed to read VOXFLOW2 model '{flow_str}': {e}"))?;
        let flow = VoxFlow2Model::from_bytes(&flow_bytes)?;

        let voc_bytes = fs::read(voc_str)
            .map_err(|e| format!("failed to read VOXVOC vocoder '{voc_str}': {e}"))?;
        let vocoder = VoxVocosModel::from_bytes(&voc_bytes)?;

        if flow.header.sample_rate != vocoder.header.sample_rate
            || flow.header.hop_length != vocoder.header.hop_length
            || flow.header.n_mels != vocoder.header.n_mels
        {
            return Err(format!(
                "model mismatch: VOXFLOW2(sr={}, hop={}, mels={}) vs VOXVOC(sr={}, hop={}, mels={})",
                flow.header.sample_rate,
                flow.header.hop_length,
                flow.header.n_mels,
                vocoder.header.sample_rate,
                vocoder.header.hop_length,
                vocoder.header.n_mels,
            ));
        }

        let model_dir = Path::new(flow_str).parent().map(Path::to_path_buf);
        let handle = Box::new(UrsulaEngineHandle {
            flow,
            vocoder: Arc::new(vocoder),
            model_dir,
            lora_vocoder_cache: Mutex::new(HashMap::new()),
            preset_vault_cache: Mutex::new(None),
        });
        Ok(Box::into_raw(handle))
    }));

    match result {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(msg)) => {
            write_c_string(err_buf, err_cap, &msg);
            ptr::null_mut()
        }
        Err(_) => {
            write_c_string(err_buf, err_cap, "internal panic in ursula_engine_create");
            ptr::null_mut()
        }
    }
}

/// Destroys a handle created by [`ursula_engine_create`]. Safe to call with `NULL`.
#[no_mangle]
pub extern "C" fn ursula_engine_destroy(handle: *mut UrsulaEngineHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            // SAFETY: `handle` was allocated via `Box::into_raw` in `ursula_engine_create`.
            unsafe {
                drop(Box::from_raw(handle));
            }
        }
    }));
}

struct SynthResult {
    left: Vec<f32>,
    right: Option<Vec<f32>>,
    sample_rate: u32,
}

enum ScoreInput {
    Lyrics {
        lyrics: *const c_char,
        midi_csv: *const c_char,
        tempo: f32,
        lang: *const c_char,
        default_tempo_on_nonpositive: bool,
    },
    PhonemesScore {
        phonemes_score: *const c_char,
    },
    PlayNote {
        vowel_ph: *const c_char,
        midi: f32,
        dur_s: f32,
    },
}

fn parse_optional_lang(lang: Option<&str>) -> Result<Option<&'static str>, (i32, String)> {
    let Some(raw) = lang.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    match raw.to_ascii_lowercase().as_str() {
        "auto" => Ok(None),
        "en" | "eng" | "english" => Ok(Some("en")),
        "ja" | "jp" | "japanese" => Ok(Some("ja")),
        "sv" | "se" | "swedish" => Ok(Some("sv")),
        other => Err((
            URSULA_ERR_INVALID_ARG,
            format!("unknown lang {other:?} (expected auto|en|ja|sv)"),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn synthesize_core(
    handle: *const UrsulaEngineHandle,
    singer_id: u32,
    score_input: ScoreInput,
    breath: f32,
    tension: f32,
    ext_sliders: Option<(f32, f32, f32, f32)>,
    clean_studio: f32,
    seed: u64,
    double_track: bool,
    default_refine_steps: u32,
    refine_steps_override: Option<u32>,
    carrier_mode: VocoderCarrierMode,
    vocoder_flag_mask: u32,
    physics_preset: Option<PhysicsSculptParams>,
    morph: Option<&MorphControl>,
    shell_path: *const c_char,
    preset_id: *const c_char,
    prompt: *const c_char,
) -> Result<SynthResult, (i32, String)> {
    if handle.is_null() {
        return Err((URSULA_ERR_NULL_PTR, "engine handle is NULL".to_string()));
    }
    // SAFETY: Checked non-null; caller guarantees handle is live for the duration of the call.
    let engine = unsafe { &*handle };

    enum ParsedScoreInput<'a> {
        Lyrics {
            lyrics: &'a str,
            midi_csv: &'a str,
            tempo: f32,
            lang: Option<&'static str>,
        },
        PhonemesScore(&'a str),
        PlayNote {
            vowel: &'a str,
            midi: f32,
            dur_s: f32,
        },
    }

    let parsed_input = match score_input {
        ScoreInput::Lyrics {
            lyrics,
            midi_csv,
            tempo,
            lang,
            default_tempo_on_nonpositive,
        } => {
            let lyrics_str = read_required_cstr(lyrics, "lyrics")?;
            let midi_str = read_required_cstr(midi_csv, "midi_csv")?;
            let lang_raw = read_optional_cstr(lang, "lang")?;
            let lang_norm = parse_optional_lang(lang_raw)?;
            if !tempo.is_finite() {
                return Err((
                    URSULA_ERR_INVALID_ARG,
                    format!("tempo must be a finite float (got {tempo})"),
                ));
            }
            let effective_tempo = if tempo <= 0.0 {
                if default_tempo_on_nonpositive {
                    100.0
                } else {
                    return Err((
                        URSULA_ERR_INVALID_ARG,
                        format!("tempo must be finite and > 0 (got {tempo})"),
                    ));
                }
            } else {
                tempo
            };
            ParsedScoreInput::Lyrics {
                lyrics: lyrics_str,
                midi_csv: midi_str,
                tempo: effective_tempo,
                lang: lang_norm,
            }
        }
        ScoreInput::PhonemesScore { phonemes_score } => {
            let ps_str = read_required_cstr(phonemes_score, "phonemes_score")?;
            ParsedScoreInput::PhonemesScore(ps_str)
        }
        ScoreInput::PlayNote {
            vowel_ph,
            midi,
            dur_s,
        } => {
            let vowel_opt = read_optional_cstr(vowel_ph, "vowel_ph")?;
            let vowel_str = vowel_opt
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("aa");
            if !midi.is_finite() {
                return Err((
                    URSULA_ERR_INVALID_ARG,
                    format!("midi must be a finite float (got {midi})"),
                ));
            }
            if !dur_s.is_finite() {
                return Err((
                    URSULA_ERR_INVALID_ARG,
                    format!("dur_s must be a finite float (got {dur_s})"),
                ));
            }
            ParsedScoreInput::PlayNote {
                vowel: vowel_str,
                midi,
                dur_s,
            }
        }
    };
    let shell_opt = read_optional_cstr(shell_path, "shell_path")?;
    let preset_opt = read_optional_cstr(preset_id, "preset_id")?;
    let prompt_opt = read_optional_cstr(prompt, "prompt")?;

    let sid = singer_id as usize;
    if sid >= engine.flow.header.n_singers {
        return Err((
            URSULA_ERR_INVALID_ARG,
            format!(
                "singer_id {} out of range (model n_singers={})",
                sid, engine.flow.header.n_singers
            ),
        ));
    }
    if !breath.is_finite() || !tension.is_finite() || !clean_studio.is_finite() {
        return Err((
            URSULA_ERR_INVALID_ARG,
            "breath, tension, and clean_studio must be finite floats".to_string(),
        ));
    }
    if let Some((chest, air, brightness, fry)) = ext_sliders {
        if !chest.is_finite() || !air.is_finite() || !brightness.is_finite() || !fry.is_finite() {
            return Err((
                URSULA_ERR_INVALID_ARG,
                "chest, air, brightness, and fry must be finite floats".to_string(),
            ));
        }
    }

    let (score, use_duration_net) = match parsed_input {
        ParsedScoreInput::Lyrics {
            lyrics: lyrics_str,
            midi_csv: midi_str,
            tempo,
            lang,
        } => {
            let sc = align_lyrics_and_midi_lang(lyrics_str, midi_str, tempo.max(20.0), lang)
                .map_err(|e| (URSULA_ERR_INVALID_ARG, e))?;
            (sc, true)
        }
        ParsedScoreInput::PhonemesScore(ps_str) => {
            let sc = parse_phonemes_score(ps_str).map_err(|e| (URSULA_ERR_INVALID_ARG, e))?;
            (sc, false)
        }
        ParsedScoreInput::PlayNote {
            vowel: vowel_str,
            midi,
            dur_s,
        } => {
            let clamped_midi = midi.clamp(36.0, 96.0);
            let clamped_dur = dur_s.clamp(0.08, 6.0);
            let sc = build_play_note_score(vowel_str, clamped_midi, clamped_dur)
                .map_err(|e| (URSULA_ERR_INVALID_ARG, e))?;
            (sc, false)
        }
    };

    let loaded_shell = if let Some(sp) = shell_opt {
        Some(load_shell(Path::new(sp)).map_err(|e| (URSULA_ERR_MODEL_LOAD, e))?)
    } else {
        None
    };
    let singer_blend = loaded_shell
        .as_ref()
        .map(|sh| sh.singer_blend.clone())
        .unwrap_or_default();

    let mut base_sliders = if let Some(pid) = preset_opt {
        let vault = engine
            .get_preset_vault()
            .map_err(|e| (URSULA_ERR_MODEL_LOAD, e))?;
        let preset = vault.find_by_id_or_name(pid).ok_or_else(|| {
            (
                URSULA_ERR_MODEL_LOAD,
                format!("unknown preset '{pid}' in preset vault '{DEFAULT_PRESETS_REL_PATH}'"),
            )
        })?;
        preset.sliders.clone()
    } else if let Some(sh) = &loaded_shell {
        sh.sliders.clone()
    } else {
        SliderState {
            breath: breath.clamp(0.0, 1.0),
            tension: tension.clamp(-1.0, 1.0),
            clean_studio: clean_studio.clamp(0.0, 1.0),
            refine_steps: default_refine_steps,
            refine_sigma: 0.08,
            ..SliderState::default()
        }
        .clamped()
    };

    if let Some((chest, air, brightness, fry)) = ext_sliders {
        base_sliders.breath = breath;
        base_sliders.tension = tension;
        base_sliders.chest_weight = chest;
        base_sliders.air = air;
        base_sliders.brightness = brightness;
        base_sliders.fry = fry;
        base_sliders.clean_studio = clean_studio;
        base_sliders = base_sliders.clamped();
    }

    let mut sliders = if let Some(p_str) = prompt_opt {
        presets::compile_prompt_to_sliders(&base_sliders, p_str).0
    } else {
        base_sliders.clamped()
    };

    if let Some(steps) = refine_steps_override {
        sliders.refine_steps = steps.min(presets::REFINE_STEPS_MAX);
    }

    let params = Flow2Params {
        singer_id: sid,
        singer_blend,
        seed,
        breath: sliders.breath,
        tension: sliders.tension,
        clean_studio: sliders.clean_studio,
        refine_steps: sliders.refine_steps as usize,
        refine_sigma: sliders.refine_sigma,
        use_duration_net,
    };

    // Retrieve cached folded URSLORA1 vocoder Arc (or base Arc with 0 clone / 0 fold).
    let active_vocoder = if let Some(sh) = &loaded_shell {
        engine
            .resolve_vocoder_for_lora(&sh.lora_blocks)
            .map_err(|e| (URSULA_ERR_MODEL_LOAD, e))?
    } else {
        Arc::clone(&engine.vocoder)
    };

    let sr = active_vocoder.header.sample_rate as u32;
    let hop = active_vocoder.header.hop_length;
    let n_mels = active_vocoder.header.n_mels;

    let (mut left, mut right) = if double_track {
        let seed_r = double_track_right_seed(seed);
        let params_r = Flow2Params {
            seed: seed_r,
            ..params.clone()
        };
        let (res_l, res_r) = std::thread::scope(|s| {
            let h_l = s.spawn(|| -> Result<Vec<f32>, (i32, String)> {
                let mut flow_l = engine
                    .flow
                    .infer_score_with_morph(&score, &params, morph)
                    .map_err(|e| (URSULA_ERR_SYNTH, e))?;
                presets::apply_slider_expression_to_f0(&mut flow_l.f0_hz, hop, sr, &sliders);
                presets::apply_formant_shift_to_mel(
                    &mut flow_l.mel,
                    n_mels,
                    flow_l.n_frames,
                    sliders.formant_shift_st,
                );
                active_vocoder
                    .vocode_finished(
                        &flow_l.mel,
                        &flow_l.f0_hz,
                        None,
                        params.seed,
                        carrier_mode,
                        vocoder_flag_mask,
                        flow_l.finish,
                    )
                    .map_err(|e| (URSULA_ERR_SYNTH, e))
            });
            let r = (|| -> Result<Vec<f32>, (i32, String)> {
                let mut flow_r = engine
                    .flow
                    .infer_score_with_morph(&score, &params_r, morph)
                    .map_err(|e| (URSULA_ERR_SYNTH, e))?;
                presets::apply_slider_expression_to_f0(&mut flow_r.f0_hz, hop, sr, &sliders);
                presets::apply_formant_shift_to_mel(
                    &mut flow_r.mel,
                    n_mels,
                    flow_r.n_frames,
                    sliders.formant_shift_st,
                );
                active_vocoder
                    .vocode_finished(
                        &flow_r.mel,
                        &flow_r.f0_hz,
                        None,
                        seed_r,
                        carrier_mode,
                        vocoder_flag_mask,
                        flow_r.finish,
                    )
                    .map_err(|e| (URSULA_ERR_SYNTH, e))
            })();
            let l = h_l
                .join()
                .unwrap_or_else(|_| Err((URSULA_ERR_PANIC, "left double_track worker panicked".to_string())));
            (l, r)
        });
        let wav_l = res_l?;
        let wav_r = res_r?;

        let mut per_ch = sliders;
        per_ch.double_width = 0.0;
        let (proc_l, _) = presets::apply_slider_dsp(&wav_l, sr, &per_ch);
        let (proc_r, _) = presets::apply_slider_dsp(&wav_r, sr, &per_ch);
        (proc_l, Some(proc_r))
    } else {
        let mut flow_l = engine
            .flow
            .infer_score_with_morph(&score, &params, morph)
            .map_err(|e| (URSULA_ERR_SYNTH, e))?;
        presets::apply_slider_expression_to_f0(&mut flow_l.f0_hz, hop, sr, &sliders);
        presets::apply_formant_shift_to_mel(
            &mut flow_l.mel,
            n_mels,
            flow_l.n_frames,
            sliders.formant_shift_st,
        );
        let wav_l = active_vocoder
            .vocode_finished(
                &flow_l.mel,
                &flow_l.f0_hz,
                None,
                params.seed,
                carrier_mode,
                vocoder_flag_mask,
                flow_l.finish,
            )
            .map_err(|e| (URSULA_ERR_SYNTH, e))?;
        presets::apply_slider_dsp(&wav_l, sr, &sliders)
    };

    if let Some(phys) = physics_preset {
        if !phys.bypass {
            let mut phys_l = phys.clone();
            phys_l.seed = seed;
            physics::apply_physics_sculpt(&mut left, sr, &phys_l);
            if let Some(ref mut proc_r) = right {
                let mut phys_r = phys;
                phys_r.seed = double_track_right_seed(seed);
                physics::apply_physics_sculpt(proc_r, sr, &phys_r);
            }
        }
    }

    Ok(SynthResult {
        left,
        right,
        sample_rate: sr,
    })
}

#[allow(clippy::too_many_arguments)]
fn sing_wav_inner(
    handle: *const UrsulaEngineHandle,
    singer_id: u32,
    lyrics: *const c_char,
    midi_csv: *const c_char,
    tempo: f32,
    breath: f32,
    tension: f32,
    ext_sliders: Option<(f32, f32, f32, f32)>,
    clean_studio: f32,
    shell_path: *const c_char,
    preset_id: *const c_char,
    prompt: *const c_char,
    out_wav_path: *const c_char,
) -> Result<(), (i32, String)> {
    if handle.is_null() {
        return Err((URSULA_ERR_NULL_PTR, "engine handle is NULL".to_string()));
    }
    let out_wav_str = read_required_cstr(out_wav_path, "out_wav_path")?;
    let res = synthesize_core(
        handle,
        singer_id,
        ScoreInput::Lyrics {
            lyrics,
            midi_csv,
            tempo,
            lang: ptr::null(),
            default_tempo_on_nonpositive: false,
        },
        breath,
        tension,
        ext_sliders,
        clean_studio,
        42,
        false,
        presets::REFINE_STEPS_DEFAULT,
        None,
        VocoderCarrierMode::ModelDefault,
        0,
        None,
        None,
        shell_path,
        preset_id,
        prompt,
    )?;
    if let Some(proc_r) = res.right {
        write_wav_stereo_format(out_wav_str, &res.left, &proc_r, res.sample_rate, WavFormat::Pcm16)
            .map_err(|e| (URSULA_ERR_IO, e))?;
    } else {
        write_wav_mono_format(out_wav_str, &res.left, res.sample_rate, WavFormat::Pcm16)
            .map_err(|e| (URSULA_ERR_IO, e))?;
    }
    Ok(())
}

fn pack_synth_result_to_pcm(res: SynthResult, out_pcm: *mut UrsulaPcmBuffer) {
    let (interleaved, channels): (Vec<f32>, u32) = if let Some(proc_r) = res.right {
        (interleave_stereo_clamped(&res.left, &proc_r), 2)
    } else {
        let mono = res.left.into_iter().map(clamp_pcm_sample).collect();
        (mono, 1)
    };

    let (samples_ptr, sample_count) = if interleaved.is_empty() {
        (ptr::null_mut(), 0usize)
    } else {
        let boxed: Box<[f32]> = interleaved.into_boxed_slice();
        let len = boxed.len();
        (Box::into_raw(boxed) as *mut f32, len)
    };

    // SAFETY: Caller has already verified `out_pcm` is non-null and writable.
    unsafe {
        *out_pcm = UrsulaPcmBuffer {
            samples: samples_ptr,
            sample_count,
            sample_rate: res.sample_rate,
            channels,
        };
    }
}

#[allow(clippy::too_many_arguments)]
fn sing_pcm_inner(
    handle: *const UrsulaEngineHandle,
    singer_id: u32,
    score_input: ScoreInput,
    breath: f32,
    tension: f32,
    clean_studio: f32,
    chest: f32,
    air: f32,
    brightness: f32,
    fry: f32,
    seed: u64,
    double_track: i32,
    refine_steps: i32,
    shell_path: *const c_char,
    preset_id: *const c_char,
    prompt: *const c_char,
    out_pcm: *mut UrsulaPcmBuffer,
) -> Result<(), (i32, String)> {
    if out_pcm.is_null() {
        return Err((
            URSULA_ERR_NULL_PTR,
            "required pointer 'out_pcm' is NULL".to_string(),
        ));
    }
    zero_pcm_buffer(out_pcm);

    let refine_override = if refine_steps < 0 {
        None
    } else {
        Some((refine_steps as u32).min(presets::REFINE_STEPS_MAX))
    };

    let res = synthesize_core(
        handle,
        singer_id,
        score_input,
        breath,
        tension,
        Some((chest, air, brightness, fry)),
        clean_studio,
        seed,
        double_track != 0,
        presets::REFINE_STEPS_DEFAULT,
        refine_override,
        VocoderCarrierMode::ModelDefault,
        0,
        None,
        None,
        shell_path,
        preset_id,
        prompt,
    )?;

    pack_synth_result_to_pcm(res, out_pcm);
    Ok(())
}

fn synthesize_pcm_v2_inner(
    handle: *const UrsulaEngineHandle,
    opts: *const UrsulaSynthOptions,
    morph: Option<&MorphControl>,
    out_pcm: *mut UrsulaPcmBuffer,
) -> Result<(), (i32, String)> {
    if out_pcm.is_null() {
        return Err((
            URSULA_ERR_NULL_PTR,
            "required pointer 'out_pcm' is NULL".to_string(),
        ));
    }
    zero_pcm_buffer(out_pcm);

    if handle.is_null() {
        return Err((URSULA_ERR_NULL_PTR, "engine handle is NULL".to_string()));
    }
    if opts.is_null() {
        return Err((
            URSULA_ERR_NULL_PTR,
            "required pointer 'opts' is NULL".to_string(),
        ));
    }
    // SAFETY: Non-null caller-supplied `UrsulaSynthOptions` struct pointer.
    let o = unsafe { &*opts };

    let expected_size = std::mem::size_of::<UrsulaSynthOptions>();
    if o.struct_size != expected_size {
        return Err((
            URSULA_ERR_INVALID_ARG,
            format!(
                "UrsulaSynthOptions.struct_size mismatch (got {}, expected {})",
                o.struct_size, expected_size
            ),
        ));
    }
    if o._pad0 != 0 {
        return Err((
            URSULA_ERR_INVALID_ARG,
            format!("UrsulaSynthOptions._pad0 must be 0 (got {})", o._pad0),
        ));
    }

    let score_input = match o.mode {
        URSULA_MODE_SING_LYRICS => ScoreInput::Lyrics {
            lyrics: o.lyrics,
            midi_csv: o.midi_csv,
            tempo: o.tempo,
            lang: o.lang,
            default_tempo_on_nonpositive: true,
        },
        URSULA_MODE_SING_PHONEMES => ScoreInput::PhonemesScore {
            phonemes_score: o.phonemes_score,
        },
        URSULA_MODE_PLAY_NOTE => ScoreInput::PlayNote {
            vowel_ph: o.vowel,
            midi: o.midi_note,
            dur_s: o.dur_sec,
        },
        other => {
            return Err((
                URSULA_ERR_INVALID_ARG,
                format!(
                    "invalid UrsulaSynthOptions.mode {} (expected 0=sing, 1=phonemes_score, 2=play_note)",
                    other
                ),
            ));
        }
    };

    let carrier_mode = if let Some(cm_str) = read_optional_cstr(o.carrier_mode, "carrier_mode")? {
        VocoderCarrierMode::parse(cm_str).map_err(|e| (URSULA_ERR_INVALID_ARG, e))?
    } else {
        VocoderCarrierMode::ModelDefault
    };

    let physics_preset = if let Some(pp_str) =
        read_optional_cstr(o.physics_preset, "physics_preset")?
    {
        Some(PhysicsSculptParams::from_preset(pp_str).map_err(|e| (URSULA_ERR_INVALID_ARG, e))?)
    } else {
        None
    };

    let vocoder_flag_mask = if o.phase_mod_noise != 0 {
        FLAG_PHASE_MOD_NOISE
    } else {
        0
    };
    let refine_override = if o.refine_steps < 0 {
        None
    } else {
        Some((o.refine_steps as u32).min(presets::REFINE_STEPS_MAX))
    };

    let res = synthesize_core(
        handle,
        o.singer_id,
        score_input,
        o.breath,
        o.tension,
        Some((o.chest, o.air, o.brightness, o.fry)),
        o.clean_studio,
        o.seed,
        o.double_track != 0,
        presets::REFINE_STEPS_DEFAULT,
        refine_override,
        carrier_mode,
        vocoder_flag_mask,
        physics_preset,
        morph,
        o.shell_path,
        o.preset_id,
        o.prompt,
    )?;

    pack_synth_result_to_pcm(res, out_pcm);
    Ok(())
}

fn physics_sculpt_pcm_inner(
    samples: *mut f32,
    sample_count: usize,
    sample_rate: u32,
    channels: u32,
    preset_name: *const c_char,
) -> Result<(), (i32, String)> {
    if samples.is_null() {
        return Err((
            URSULA_ERR_NULL_PTR,
            "required pointer 'samples' is NULL".to_string(),
        ));
    }
    if sample_rate == 0 {
        return Err((
            URSULA_ERR_INVALID_ARG,
            "sample_rate must be > 0".to_string(),
        ));
    }
    if channels != 1 && channels != 2 {
        return Err((
            URSULA_ERR_INVALID_ARG,
            format!("channels must be 1 or 2 (got {channels})"),
        ));
    }
    let Some(preset_str) = read_optional_cstr(preset_name, "preset_name")? else {
        return Ok(());
    };
    let params = PhysicsSculptParams::from_preset(preset_str)
        .map_err(|e| (URSULA_ERR_INVALID_ARG, e))?;
    if params.bypass || sample_count == 0 {
        return Ok(());
    }

    // SAFETY: `samples` is non-null, `sample_count > 0`, and caller guarantees valid writable
    // storage for `sample_count` contiguous `f32` elements.
    let slice = unsafe { std::slice::from_raw_parts_mut(samples, sample_count) };
    if channels == 1 {
        physics::apply_physics_sculpt(slice, sample_rate, &params);
    } else {
        let frames = sample_count / 2;
        if frames > 0 {
            let mut left = Vec::with_capacity(frames);
            let mut right = Vec::with_capacity(frames);
            for i in 0..frames {
                left.push(slice[2 * i]);
                right.push(slice[2 * i + 1]);
            }
            physics::apply_physics_sculpt(&mut left, sample_rate, &params);
            physics::apply_physics_sculpt(&mut right, sample_rate, &params);
            for i in 0..frames {
                slice[2 * i] = left[i];
                slice[2 * i + 1] = right[i];
            }
        }
    }
    Ok(())
}

/// Runs full in-process `VOXFLOW2` + `VOXVOC01`/`VOXVOC02` synthesis with optional `URSHELL1`
/// voice shell (including embedded `URSLORA1` weight folding), preset vault lookup, and
/// deterministic prompt-to-sliders modifiers, applies the `presets::apply_slider_dsp` post-DSP
/// chain, and writes a 48 kHz 16-bit PCM WAV file.
///
/// Returns `0` (`URSULA_OK`) on success, or a negative error code with details in `err_buf`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn ursula_engine_sing_wav(
    handle: *const UrsulaEngineHandle,
    singer_id: u32,
    lyrics: *const c_char,
    midi_csv: *const c_char,
    tempo: f32,
    breath: f32,
    tension: f32,
    clean_studio: f32,
    shell_path: *const c_char,
    preset_id: *const c_char,
    prompt: *const c_char,
    out_wav_path: *const c_char,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| {
        clear_c_string(err_buf, err_cap);
        sing_wav_inner(
            handle,
            singer_id,
            lyrics,
            midi_csv,
            tempo,
            breath,
            tension,
            None,
            clean_studio,
            shell_path,
            preset_id,
            prompt,
            out_wav_path,
        )
    }));

    match result {
        Ok(Ok(())) => URSULA_OK,
        Ok(Err((code, msg))) => {
            write_c_string(err_buf, err_cap, &msg);
            code
        }
        Err(_) => {
            write_c_string(err_buf, err_cap, "internal panic in ursula_engine_sing_wav");
            URSULA_ERR_PANIC
        }
    }
}

/// Extended 6-slider in-process synthesis entry point for native hosts (SwiftUI `UrsulaGlass`,
/// AU/VST3, Moan). Drives all 6 expression sliders (`breath`, `tension`, `chest`, `air`,
/// `brightness`, `fry`) plus `clean_studio` with **0 ms reload**, and folds any embedded
/// `URSLORA1` adapters from `shell_path` without mutating the preloaded vocoder.
///
/// Returns `0` (`URSULA_OK`) on success, or a negative error code with details in `err_buf`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn ursula_engine_sing_wav_ex(
    handle: *const UrsulaEngineHandle,
    singer_id: u32,
    lyrics: *const c_char,
    midi_csv: *const c_char,
    tempo: f32,
    breath: f32,
    tension: f32,
    chest: f32,
    air: f32,
    brightness: f32,
    fry: f32,
    clean_studio: f32,
    shell_path: *const c_char,
    preset_id: *const c_char,
    prompt: *const c_char,
    out_wav_path: *const c_char,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| {
        clear_c_string(err_buf, err_cap);
        sing_wav_inner(
            handle,
            singer_id,
            lyrics,
            midi_csv,
            tempo,
            breath,
            tension,
            Some((chest, air, brightness, fry)),
            clean_studio,
            shell_path,
            preset_id,
            prompt,
            out_wav_path,
        )
    }));

    match result {
        Ok(Ok(())) => URSULA_OK,
        Ok(Err((code, msg))) => {
            write_c_string(err_buf, err_cap, &msg);
            code
        }
        Err(_) => {
            write_c_string(err_buf, err_cap, "internal panic in ursula_engine_sing_wav_ex");
            URSULA_ERR_PANIC
        }
    }
}

/// Zero-disk in-RAM PCM streaming entry point for real-time audio hosts (`AVAudioEngine`,
/// AUv3, VST3, Moan).
///
/// Writes interleaved `f32` PCM in `[-1.0, 1.0]` into `out_pcm` (zeroed on error).
/// Supports caller `seed`, `double_track` (non-zero = 2-seed stereo double-track), and
/// explicit `refine_steps` (`< 0` = use slider value or default `0`).
/// Always release successful buffers with [`ursula_engine_free_pcm`].
///
/// Returns `0` (`URSULA_OK`) on success, or a negative error code with details in `err_buf`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn ursula_engine_sing_pcm(
    handle: *const UrsulaEngineHandle,
    singer_id: u32,
    lyrics: *const c_char,
    midi_csv: *const c_char,
    tempo: f32,
    breath: f32,
    tension: f32,
    clean_studio: f32,
    chest: f32,
    air: f32,
    brightness: f32,
    fry: f32,
    seed: u64,
    double_track: i32,
    refine_steps: i32,
    shell_path: *const c_char,
    preset_id: *const c_char,
    prompt: *const c_char,
    out_pcm: *mut UrsulaPcmBuffer,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| {
        clear_c_string(err_buf, err_cap);
        sing_pcm_inner(
            handle,
            singer_id,
            ScoreInput::Lyrics {
                lyrics,
                midi_csv,
                tempo,
                lang: ptr::null(),
                default_tempo_on_nonpositive: false,
            },
            breath,
            tension,
            clean_studio,
            chest,
            air,
            brightness,
            fry,
            seed,
            double_track,
            refine_steps,
            shell_path,
            preset_id,
            prompt,
            out_pcm,
        )
    }));

    match result {
        Ok(Ok(())) => URSULA_OK,
        Ok(Err((code, msg))) => {
            zero_pcm_buffer(out_pcm);
            write_c_string(err_buf, err_cap, &msg);
            code
        }
        Err(_) => {
            zero_pcm_buffer(out_pcm);
            write_c_string(err_buf, err_cap, "internal panic in ursula_engine_sing_pcm");
            URSULA_ERR_PANIC
        }
    }
}

/// Low-latency single-note live MIDI / piano-key audition in RAM using the preloaded
/// [`UrsulaEngineHandle`] (reusing `lora_vocoder_cache` and `preset_vault_cache`).
///
/// Builds a sustained single-note score (`midi` clamped `36.0..=96.0`, `dur_s` clamped
/// `0.08..=6.0`, `vowel_ph` defaulting to `"aa"` when `NULL` or empty) and writes interleaved
/// `f32` PCM in `[-1.0, 1.0]` into `out_pcm` (zeroed on error).
/// Always release successful buffers with [`ursula_engine_free_pcm`].
///
/// Returns `0` (`URSULA_OK`) on success, or a negative error code with details in `err_buf`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn ursula_engine_play_note_pcm(
    handle: *const UrsulaEngineHandle,
    singer_id: u32,
    vowel_ph: *const c_char,
    midi: f32,
    dur_s: f32,
    breath: f32,
    tension: f32,
    clean_studio: f32,
    chest: f32,
    air: f32,
    brightness: f32,
    fry: f32,
    seed: u64,
    double_track: i32,
    refine_steps: i32,
    shell_path: *const c_char,
    preset_id: *const c_char,
    prompt: *const c_char,
    out_pcm: *mut UrsulaPcmBuffer,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| {
        clear_c_string(err_buf, err_cap);
        sing_pcm_inner(
            handle,
            singer_id,
            ScoreInput::PlayNote {
                vowel_ph,
                midi,
                dur_s,
            },
            breath,
            tension,
            clean_studio,
            chest,
            air,
            brightness,
            fry,
            seed,
            double_track,
            refine_steps,
            shell_path,
            preset_id,
            prompt,
            out_pcm,
        )
    }));

    match result {
        Ok(Ok(())) => URSULA_OK,
        Ok(Err((code, msg))) => {
            zero_pcm_buffer(out_pcm);
            write_c_string(err_buf, err_cap, &msg);
            code
        }
        Err(_) => {
            zero_pcm_buffer(out_pcm);
            write_c_string(
                err_buf,
                err_cap,
                "internal panic in ursula_engine_play_note_pcm",
            );
            URSULA_ERR_PANIC
        }
    }
}

/// Versioned, extensible in-RAM PCM synthesis entry point driven by [`UrsulaSynthOptions`].
///
/// Validates `opts != NULL`, `opts.struct_size == sizeof(UrsulaSynthOptions)`, and `opts._pad0 == 0`
/// (returning [`URSULA_ERR_INVALID_ARG`] on mismatch), dispatches `mode 0` (lyrics + MIDI CSV with
/// EN/JA/SV auto-detect or explicit `lang`), `mode 1` (`phonemes_score`), or `mode 2` (`play_note`),
/// supports custom `carrier_mode`, `FLAG_PHASE_MOD_NOISE`, parallel stereo `double_track`, and
/// optional in-place `physics_preset` sculpting BEFORE returning `out_pcm`.
///
/// Always release successful buffers with [`ursula_engine_free_pcm`].
#[no_mangle]
pub extern "C" fn ursula_engine_synthesize_pcm_v2(
    handle: *const UrsulaEngineHandle,
    opts: *const UrsulaSynthOptions,
    out_pcm: *mut UrsulaPcmBuffer,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| {
        clear_c_string(err_buf, err_cap);
        synthesize_pcm_v2_inner(handle, opts, None, out_pcm)
    }));

    match result {
        Ok(Ok(())) => URSULA_OK,
        Ok(Err((code, msg))) => {
            zero_pcm_buffer(out_pcm);
            write_c_string(err_buf, err_cap, &msg);
            code
        }
        Err(_) => {
            zero_pcm_buffer(out_pcm);
            write_c_string(
                err_buf,
                err_cap,
                "internal panic in ursula_engine_synthesize_pcm_v2",
            );
            URSULA_ERR_PANIC
        }
    }
}

/// Additive continuous 2D XY vowel morphing + linear pitch-bend variant of
/// [`ursula_engine_synthesize_pcm_v2`] (`0.0 ms` model reload, [`UrsulaSynthOptions`] layout
/// 100% unchanged).
///
/// Builds an optional [`MorphControl`] and threads it through `VOXFLOW2::infer_score_with_morph`:
/// - `has_vowel_xy != 0`: enables 2D bilinear vowel morph coordinate `(vx0, vy0)` in `[0, 1]^2`.
/// - `has_vowel_xy_end != 0`: enables mid-note glide end coordinate `(vx1, vy1)` in `[0, 1]^2`.
/// - `vowel_xy_mix`: blend factor `[0, 1]` between score phoneme embedding and bilinear vowel.
/// - `pitch_bend_start_cents` / `pitch_bend_end_cents`: linear pitch-bend ramp in cents
///   (clamped to `[-3600, 3600]`).
///
/// Always release successful buffers with [`ursula_engine_free_pcm`].
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn ursula_engine_synthesize_pcm_v2_morph(
    handle: *const UrsulaEngineHandle,
    opts: *const UrsulaSynthOptions,
    has_vowel_xy: i32,
    vx0: f32,
    vy0: f32,
    has_vowel_xy_end: i32,
    vx1: f32,
    vy1: f32,
    vowel_xy_mix: f32,
    pitch_bend_start_cents: f32,
    pitch_bend_end_cents: f32,
    out_pcm: *mut UrsulaPcmBuffer,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<(), (i32, String)> {
        clear_c_string(err_buf, err_cap);
        if out_pcm.is_null() {
            return Err((
                URSULA_ERR_NULL_PTR,
                "required pointer 'out_pcm' is NULL".to_string(),
            ));
        }
        zero_pcm_buffer(out_pcm);

        if has_vowel_xy != 0 && (!vx0.is_finite() || !vy0.is_finite()) {
            return Err((
                URSULA_ERR_INVALID_ARG,
                "vx0 and vy0 must be finite floats when has_vowel_xy != 0".to_string(),
            ));
        }
        if has_vowel_xy_end != 0 && (!vx1.is_finite() || !vy1.is_finite()) {
            return Err((
                URSULA_ERR_INVALID_ARG,
                "vx1 and vy1 must be finite floats when has_vowel_xy_end != 0".to_string(),
            ));
        }
        if !vowel_xy_mix.is_finite() {
            return Err((
                URSULA_ERR_INVALID_ARG,
                format!("vowel_xy_mix must be a finite float (got {vowel_xy_mix})"),
            ));
        }
        if !pitch_bend_start_cents.is_finite() || !pitch_bend_end_cents.is_finite() {
            return Err((
                URSULA_ERR_INVALID_ARG,
                "pitch_bend_start_cents and pitch_bend_end_cents must be finite floats".to_string(),
            ));
        }

        let vowel_xy = if has_vowel_xy != 0 {
            Some((vx0.clamp(0.0, 1.0), vy0.clamp(0.0, 1.0)))
        } else {
            None
        };
        let vowel_xy_end = if has_vowel_xy_end != 0 {
            Some((vx1.clamp(0.0, 1.0), vy1.clamp(0.0, 1.0)))
        } else {
            None
        };
        let pb_start = pitch_bend_start_cents.clamp(-3600.0, 3600.0);
        let pb_end = pitch_bend_end_cents.clamp(-3600.0, 3600.0);

        let morph = if vowel_xy.is_none()
            && vowel_xy_end.is_none()
            && pb_start == 0.0
            && pb_end == 0.0
        {
            None
        } else {
            Some(MorphControl {
                singer_blend_end: Vec::new(),
                vowel_xy,
                vowel_xy_end,
                vowel_xy_mix: vowel_xy_mix.clamp(0.0, 1.0),
                pitch_bend_start_cents: pb_start,
                pitch_bend_end_cents: pb_end,
            })
        };

        synthesize_pcm_v2_inner(handle, opts, morph.as_ref(), out_pcm)
    }));

    match result {
        Ok(Ok(())) => URSULA_OK,
        Ok(Err((code, msg))) => {
            zero_pcm_buffer(out_pcm);
            write_c_string(err_buf, err_cap, &msg);
            code
        }
        Err(_) => {
            zero_pcm_buffer(out_pcm);
            write_c_string(
                err_buf,
                err_cap,
                "internal panic in ursula_engine_synthesize_pcm_v2_morph",
            );
            URSULA_ERR_PANIC
        }
    }
}

/// Creates a phase-continuous, chunked overlap-add streaming HNM-Vocos session backed by
/// an `Arc`-cloned reference to the preloaded vocoder weights.
///
/// Returns an opaque [`UrsulaStreamHandle`] on success, or `NULL` on failure (writing a
/// NUL-terminated error message into `err_buf` if `err_buf != NULL && err_cap > 0`).
/// Free the returned handle with [`ursula_stream_destroy`].
#[no_mangle]
pub extern "C" fn ursula_stream_create(
    handle: *const UrsulaEngineHandle,
    left_ctx: u32,
    right_ctx: u32,
    carrier_mode: *const c_char,
    phase_mod_noise: i32,
    seed: u64,
    err_buf: *mut c_char,
    err_cap: usize,
) -> *mut UrsulaStreamHandle {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<*mut UrsulaStreamHandle, String> {
        clear_c_string(err_buf, err_cap);
        if handle.is_null() {
            return Err("engine handle is NULL".to_string());
        }
        // SAFETY: Checked non-null; caller guarantees `handle` is live for the duration of this call.
        let engine = unsafe { &*handle };

        let parsed_carrier = if let Some(cm_str) =
            read_optional_cstr(carrier_mode, "carrier_mode").map_err(|(_, m)| m)?
        {
            VocoderCarrierMode::parse(cm_str)?
        } else {
            VocoderCarrierMode::ModelDefault
        };

        let cfg = StreamingVocosConfig {
            left_ctx: left_ctx as usize,
            right_ctx: right_ctx as usize,
            carrier_mode: parsed_carrier,
            flag_or_mask: if phase_mod_noise != 0 {
                FLAG_PHASE_MOD_NOISE
            } else {
                0
            },
            seed,
            finish: None,
        };

        let stream = StreamingVocosOwned::new(Arc::clone(&engine.vocoder), cfg);
        Ok(Box::into_raw(Box::new(UrsulaStreamHandle {
            inner: Mutex::new(stream),
        })))
    }));

    match result {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(msg)) => {
            write_c_string(err_buf, err_cap, &msg);
            ptr::null_mut()
        }
        Err(_) => {
            write_c_string(err_buf, err_cap, "internal panic in ursula_stream_create");
            ptr::null_mut()
        }
    }
}

fn stream_push_inner(
    stream: *mut UrsulaStreamHandle,
    mel_cm: *const f32,
    f0_hz: *const f32,
    n_frames: usize,
    out_pcm: *mut UrsulaPcmBuffer,
) -> Result<(), (i32, String)> {
    if out_pcm.is_null() {
        return Err((
            URSULA_ERR_NULL_PTR,
            "required pointer 'out_pcm' is NULL".to_string(),
        ));
    }
    zero_pcm_buffer(out_pcm);

    if stream.is_null() {
        return Err((URSULA_ERR_NULL_PTR, "stream handle is NULL".to_string()));
    }
    if n_frames > 0 {
        if mel_cm.is_null() {
            return Err((
                URSULA_ERR_NULL_PTR,
                "required pointer 'mel_cm' is NULL".to_string(),
            ));
        }
        if f0_hz.is_null() {
            return Err((
                URSULA_ERR_NULL_PTR,
                "required pointer 'f0_hz' is NULL".to_string(),
            ));
        }
    }

    // SAFETY: Checked non-null; caller guarantees `stream` is live for the duration of this call.
    let handle = unsafe { &*stream };
    let mut guard = handle.inner.lock().unwrap_or_else(|e| e.into_inner());
    let n_mels = guard.n_mels();
    let sr = guard.sample_rate() as u32;

    let max_f32_elems = (isize::MAX as usize) / std::mem::size_of::<f32>();
    let mel_len = n_mels
        .checked_mul(n_frames)
        .filter(|&len| len <= max_f32_elems && n_frames <= max_f32_elems)
        .ok_or_else(|| {
            (
                URSULA_ERR_INVALID_ARG,
                format!("mel buffer size overflow for n_mels={n_mels}, n_frames={n_frames}"),
            )
        })?;

    let (mel_slice, f0_slice) = if n_frames == 0 {
        (&[][..], &[][..])
    } else {
        // SAFETY: Both pointers were verified non-null, `n_frames > 0`, and byte lengths fit in `isize`.
        unsafe {
            (
                std::slice::from_raw_parts(mel_cm, mel_len),
                std::slice::from_raw_parts(f0_hz, n_frames),
            )
        }
    };

    let pcm = guard
        .push_frames(mel_slice, f0_slice)
        .map_err(|e| (URSULA_ERR_SYNTH, e))?;
    pack_synth_result_to_pcm(
        SynthResult {
            left: pcm,
            right: None,
            sample_rate: sr,
        },
        out_pcm,
    );
    Ok(())
}

/// Pushes `n_frames` of channel-major log-Mel features (`mel_cm` of length `n_mels * n_frames`)
/// and frame-rate `f0_hz` (length `n_frames`) into `stream`, writing any newly finalized mono
/// `f32` PCM samples into `out_pcm`.
///
/// Always release `out_pcm` with [`ursula_engine_free_pcm`].
#[no_mangle]
pub extern "C" fn ursula_stream_push(
    stream: *mut UrsulaStreamHandle,
    mel_cm: *const f32,
    f0_hz: *const f32,
    n_frames: usize,
    out_pcm: *mut UrsulaPcmBuffer,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| {
        clear_c_string(err_buf, err_cap);
        stream_push_inner(stream, mel_cm, f0_hz, n_frames, out_pcm)
    }));

    match result {
        Ok(Ok(())) => URSULA_OK,
        Ok(Err((code, msg))) => {
            zero_pcm_buffer(out_pcm);
            write_c_string(err_buf, err_cap, &msg);
            code
        }
        Err(_) => {
            zero_pcm_buffer(out_pcm);
            write_c_string(err_buf, err_cap, "internal panic in ursula_stream_push");
            URSULA_ERR_PANIC
        }
    }
}

fn stream_flush_inner(
    stream: *mut UrsulaStreamHandle,
    out_pcm: *mut UrsulaPcmBuffer,
) -> Result<(), (i32, String)> {
    if out_pcm.is_null() {
        return Err((
            URSULA_ERR_NULL_PTR,
            "required pointer 'out_pcm' is NULL".to_string(),
        ));
    }
    zero_pcm_buffer(out_pcm);

    if stream.is_null() {
        return Err((URSULA_ERR_NULL_PTR, "stream handle is NULL".to_string()));
    }

    // SAFETY: Checked non-null; caller guarantees `stream` is live for the duration of this call.
    let handle = unsafe { &*stream };
    let mut guard = handle.inner.lock().unwrap_or_else(|e| e.into_inner());
    let sr = guard.sample_rate() as u32;
    let pcm = guard.flush().map_err(|e| (URSULA_ERR_SYNTH, e))?;
    pack_synth_result_to_pcm(
        SynthResult {
            left: pcm,
            right: None,
            sample_rate: sr,
        },
        out_pcm,
    );
    Ok(())
}

/// Flushes all remaining buffered `right_ctx` lookahead frames and the iSTFT OLA tail from
/// `stream`, writing remaining mono `f32` PCM samples into `out_pcm`.
///
/// Always release `out_pcm` with [`ursula_engine_free_pcm`].
#[no_mangle]
pub extern "C" fn ursula_stream_flush(
    stream: *mut UrsulaStreamHandle,
    out_pcm: *mut UrsulaPcmBuffer,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| {
        clear_c_string(err_buf, err_cap);
        stream_flush_inner(stream, out_pcm)
    }));

    match result {
        Ok(Ok(())) => URSULA_OK,
        Ok(Err((code, msg))) => {
            zero_pcm_buffer(out_pcm);
            write_c_string(err_buf, err_cap, &msg);
            code
        }
        Err(_) => {
            zero_pcm_buffer(out_pcm);
            write_c_string(err_buf, err_cap, "internal panic in ursula_stream_flush");
            URSULA_ERR_PANIC
        }
    }
}

/// Tells `stream` which voice sings the frames it is about to receive, so it applies that voice's
/// finishing settings (see [`crate::finish`]). A voice without settings gets the plain vocoder.
#[no_mangle]
pub extern "C" fn ursula_stream_set_voice(stream: *mut UrsulaStreamHandle, singer_id: u32) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if stream.is_null() {
            return URSULA_ERR_INVALID_ARG;
        }
        // SAFETY: Checked non-null; caller guarantees `stream` is live for the duration of this call.
        let handle = unsafe { &*stream };
        let mut inner = handle.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.set_finish(VoiceFinish::for_voice(singer_id as usize, &[]));
        URSULA_OK
    }))
    .unwrap_or(URSULA_ERR_PANIC)
}

/// Destroys an [`UrsulaStreamHandle`] created by [`ursula_stream_create`]. Safe to call with `NULL`.
#[no_mangle]
pub extern "C" fn ursula_stream_destroy(stream: *mut UrsulaStreamHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !stream.is_null() {
            // SAFETY: `stream` was allocated via `Box::into_raw` in `ursula_stream_create`.
            unsafe {
                drop(Box::from_raw(stream));
            }
        }
    }));
}

#[allow(clippy::too_many_arguments)]
fn svc_pcm_inner(
    handle: *const UrsulaEngineHandle,
    input_samples: *const f32,
    input_count: usize,
    input_sr: u32,
    pitch_shift_st: f32,
    formant_shift_st: f32,
    carrier_mode: *const c_char,
    phase_mod_noise: i32,
    physics_preset: *const c_char,
    shell_path: *const c_char,
    prompt: *const c_char,
    seed: u64,
    out_pcm: *mut UrsulaPcmBuffer,
) -> Result<(), (i32, String)> {
    if out_pcm.is_null() {
        return Err((
            URSULA_ERR_NULL_PTR,
            "required pointer 'out_pcm' is NULL".to_string(),
        ));
    }
    zero_pcm_buffer(out_pcm);

    if handle.is_null() {
        return Err((URSULA_ERR_NULL_PTR, "engine handle is NULL".to_string()));
    }
    if input_samples.is_null() {
        return Err((
            URSULA_ERR_NULL_PTR,
            "required pointer 'input_samples' is NULL".to_string(),
        ));
    }
    if input_count == 0 {
        return Err((
            URSULA_ERR_INVALID_ARG,
            "input_count must be > 0".to_string(),
        ));
    }
    let max_f32_elems = (isize::MAX as usize) / std::mem::size_of::<f32>();
    if input_count > max_f32_elems {
        return Err((
            URSULA_ERR_INVALID_ARG,
            format!("input_count {input_count} exceeds addressable slice limit"),
        ));
    }
    if input_sr == 0 {
        return Err((URSULA_ERR_INVALID_ARG, "input_sr must be > 0".to_string()));
    }
    if !pitch_shift_st.is_finite() || !formant_shift_st.is_finite() {
        return Err((
            URSULA_ERR_INVALID_ARG,
            "pitch_shift_st and formant_shift_st must be finite floats".to_string(),
        ));
    }

    let parsed_carrier = if let Some(cm_str) = read_optional_cstr(carrier_mode, "carrier_mode")? {
        VocoderCarrierMode::parse(cm_str).map_err(|e| (URSULA_ERR_INVALID_ARG, e))?
    } else {
        VocoderCarrierMode::ModelDefault
    };

    let physics_opt = if let Some(pp_str) = read_optional_cstr(physics_preset, "physics_preset")? {
        // Validate eagerly at boundary so unknown presets always report URSULA_ERR_INVALID_ARG.
        let _ = PhysicsSculptParams::from_preset(pp_str)
            .map_err(|e| (URSULA_ERR_INVALID_ARG, e))?;
        Some(pp_str.to_string())
    } else {
        None
    };

    let shell_opt = read_optional_cstr(shell_path, "shell_path")?.map(str::to_string);
    let prompt_opt = read_optional_cstr(prompt, "prompt")?.map(str::to_string);

    // SAFETY: Both `handle` and `input_samples` are non-null, `input_count` is positive and
    // within `isize::MAX` bytes, and caller guarantees valid readable storage.
    let engine = unsafe { &*handle };
    let input_slice = unsafe { std::slice::from_raw_parts(input_samples, input_count) };

    let svc_opts = SvcOptions {
        pitch_shift_st,
        formant_shift_st,
        carrier_mode: parsed_carrier,
        phase_mod_noise: phase_mod_noise != 0,
        physics_preset: physics_opt,
        shell_path: shell_opt,
        prompt: prompt_opt,
        seed,
    };

    let res = convert_audio_svc(input_slice, input_sr, &engine.vocoder, &svc_opts)
        .map_err(|e| (URSULA_ERR_SYNTH, e))?;
    pack_synth_result_to_pcm(
        SynthResult {
            left: res.samples,
            right: None,
            sample_rate: res.sample_rate,
        },
        out_pcm,
    );
    Ok(())
}

/// Zero-disk in-RAM hum-to-sing / voice-to-voice / hum-to-instrument (SVC) conversion
/// through the preloaded 80-mel 48 kHz HNM-Vocos vocoder (`&engine.vocoder`).
///
/// Packs mono `f32` PCM in `[-1.0, 1.0]` into `out_pcm` (zeroed on error).
/// Always release successful buffers with [`ursula_engine_free_pcm`].
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn ursula_svc_pcm(
    handle: *const UrsulaEngineHandle,
    input_samples: *const f32,
    input_count: usize,
    input_sr: u32,
    pitch_shift_st: f32,
    formant_shift_st: f32,
    carrier_mode: *const c_char,
    phase_mod_noise: i32,
    physics_preset: *const c_char,
    shell_path: *const c_char,
    prompt: *const c_char,
    seed: u64,
    out_pcm: *mut UrsulaPcmBuffer,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| {
        clear_c_string(err_buf, err_cap);
        svc_pcm_inner(
            handle,
            input_samples,
            input_count,
            input_sr,
            pitch_shift_st,
            formant_shift_st,
            carrier_mode,
            phase_mod_noise,
            physics_preset,
            shell_path,
            prompt,
            seed,
            out_pcm,
        )
    }));

    match result {
        Ok(Ok(())) => URSULA_OK,
        Ok(Err((code, msg))) => {
            zero_pcm_buffer(out_pcm);
            write_c_string(err_buf, err_cap, &msg);
            code
        }
        Err(_) => {
            zero_pcm_buffer(out_pcm);
            write_c_string(err_buf, err_cap, "internal panic in ursula_svc_pcm");
            URSULA_ERR_PANIC
        }
    }
}

#[inline]
fn f32_to_pcm16_le(s: f32) -> [u8; 2] {
    let clamped = if s.is_finite() {
        s.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    ((clamped * 32767.0).round().clamp(-32768.0, 32767.0) as i16).to_le_bytes()
}

/// Zero-allocation, sub-millisecond in-RAM RIFF/WAVE PCM16 encoder matching `wav.rs` bit-for-bit
/// (exact 44-byte RIFF/WAVE header + clamped little-endian `i16` sample encoding).
///
/// Always writes the exact required size (`44 + sample_count * 2`) into `*out_written` when
/// arguments are valid. If `out_bytes` is `NULL` or `out_cap < needed`, sets `*out_written = needed`
/// and returns [`URSULA_ERR_BUFFER_TOO_SMALL`] (`-7`) cleanly without writing to `out_bytes`.
#[no_mangle]
pub extern "C" fn ursula_pcm_to_wav16(
    samples: *const f32,
    sample_count: usize,
    sample_rate: u32,
    channels: u32,
    out_bytes: *mut u8,
    out_cap: usize,
    out_written: *mut usize,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| -> i32 {
        if out_written.is_null() {
            return URSULA_ERR_NULL_PTR;
        }
        // SAFETY: `out_written` is non-null and caller guarantees writable storage.
        unsafe {
            *out_written = 0;
        }

        if sample_rate == 0 || channels == 0 || channels > (u16::MAX as u32) {
            return URSULA_ERR_INVALID_ARG;
        }
        let ch_u16 = channels as u16;
        if sample_count % (ch_u16 as usize) != 0 {
            return URSULA_ERR_INVALID_ARG;
        }
        if sample_count > 0 && samples.is_null() {
            return URSULA_ERR_NULL_PTR;
        }

        let Some(block_align) = ch_u16.checked_mul(2) else {
            return URSULA_ERR_INVALID_ARG;
        };
        let Some(byte_rate) = sample_rate.checked_mul(block_align as u32) else {
            return URSULA_ERR_INVALID_ARG;
        };
        let Some(data_bytes_usize) = sample_count.checked_mul(2) else {
            return URSULA_ERR_INVALID_ARG;
        };
        let Ok(data_bytes) = u32::try_from(data_bytes_usize) else {
            return URSULA_ERR_INVALID_ARG;
        };
        let Some(riff_size) = 36u32.checked_add(data_bytes) else {
            return URSULA_ERR_INVALID_ARG;
        };
        let Some(needed) = 44usize.checked_add(data_bytes_usize) else {
            return URSULA_ERR_INVALID_ARG;
        };
        let max_bytes = isize::MAX as usize;
        if needed > max_bytes || sample_count > max_bytes / std::mem::size_of::<f32>() {
            return URSULA_ERR_INVALID_ARG;
        }

        // SAFETY: `out_written` was checked non-null above.
        unsafe {
            *out_written = needed;
        }
        if out_bytes.is_null() || out_cap < needed {
            return URSULA_ERR_BUFFER_TOO_SMALL;
        }

        // SAFETY: `out_bytes` is non-null and `out_cap >= needed <= isize::MAX`.
        let dst = unsafe { std::slice::from_raw_parts_mut(out_bytes, needed) };
        dst[0..4].copy_from_slice(b"RIFF");
        dst[4..8].copy_from_slice(&riff_size.to_le_bytes());
        dst[8..12].copy_from_slice(b"WAVE");
        dst[12..16].copy_from_slice(b"fmt ");
        dst[16..20].copy_from_slice(&16u32.to_le_bytes());
        dst[20..22].copy_from_slice(&1u16.to_le_bytes());
        dst[22..24].copy_from_slice(&ch_u16.to_le_bytes());
        dst[24..28].copy_from_slice(&sample_rate.to_le_bytes());
        dst[28..32].copy_from_slice(&byte_rate.to_le_bytes());
        dst[32..34].copy_from_slice(&block_align.to_le_bytes());
        dst[34..36].copy_from_slice(&16u16.to_le_bytes());
        dst[36..40].copy_from_slice(b"data");
        dst[40..44].copy_from_slice(&data_bytes.to_le_bytes());

        if sample_count > 0 {
            // SAFETY: `samples` is non-null, `sample_count > 0`, and byte length fits in `isize`.
            let src = unsafe { std::slice::from_raw_parts(samples, sample_count) };
            for (chunk, &s) in dst[44..].chunks_exact_mut(2).zip(src.iter()) {
                let le = f32_to_pcm16_le(s);
                chunk[0] = le[0];
                chunk[1] = le[1];
            }
        }

        URSULA_OK
    }));

    result.unwrap_or(URSULA_ERR_PANIC)
}

/// Pure-Rust in-RAM PCM acoustic quality verifier (ECHOGRAM `E_ih` + MPM-FFT median F0 +
/// peak/RMS/clipping counters), writing strict RFC-8259 compact JSON into `out_json_buf`.
///
/// Always NUL-terminates `out_json_buf` on a valid UTF-8 boundary when `out_json_buf != NULL &&
/// out_json_cap > 0`. Returns `URSULA_OK` (`0`) on success, `URSULA_ERR_BUFFER_TOO_SMALL` (`-7`)
/// if safely truncated, or another negative error code on failure.
#[no_mangle]
pub extern "C" fn ursula_verify_pcm_json(
    samples: *const f32,
    sample_count: usize,
    sample_rate: u32,
    channels: u32,
    out_json_buf: *mut c_char,
    out_json_cap: usize,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<i32, (i32, String)> {
        if out_json_buf.is_null() {
            return Err((
                URSULA_ERR_NULL_PTR,
                "required pointer 'out_json_buf' is NULL".to_string(),
            ));
        }
        if out_json_cap == 0 {
            return Err((
                URSULA_ERR_BUFFER_TOO_SMALL,
                "out_json_cap must be > 0".to_string(),
            ));
        }
        clear_c_string(out_json_buf, out_json_cap);

        if samples.is_null() {
            return Err((
                URSULA_ERR_NULL_PTR,
                "required pointer 'samples' is NULL".to_string(),
            ));
        }
        if sample_rate == 0 {
            return Err((
                URSULA_ERR_INVALID_ARG,
                "sample_rate must be > 0".to_string(),
            ));
        }
        if channels != 1 && channels != 2 {
            return Err((
                URSULA_ERR_INVALID_ARG,
                format!("channels must be 1 or 2 (got {channels})"),
            ));
        }

        let slice = if sample_count == 0 {
            &[]
        } else {
            // SAFETY: `samples` is non-null, `sample_count > 0`, and caller guarantees valid
            // readable storage for `sample_count` contiguous `f32` elements.
            unsafe { std::slice::from_raw_parts(samples, sample_count) }
        };

        let json_str = verify_pcm_to_json(slice, sample_rate, channels)
            .map_err(|e| (URSULA_ERR_INVALID_ARG, e))?;
        if write_c_string(out_json_buf, out_json_cap, &json_str) {
            Ok(URSULA_OK)
        } else {
            Ok(URSULA_ERR_BUFFER_TOO_SMALL)
        }
    }));

    match result {
        Ok(Ok(code)) => code,
        Ok(Err((code, msg))) => {
            if !out_json_buf.is_null() && out_json_cap > 0 {
                let err_json = JsonValue::Object(vec![
                    ("ok".to_string(), JsonValue::Bool(false)),
                    ("error".to_string(), JsonValue::String(msg)),
                ]);
                let _ = write_c_string(
                    out_json_buf,
                    out_json_cap,
                    &json::to_string_compact(&err_json),
                );
            }
            code
        }
        Err(_) => {
            let _ = write_c_string(
                out_json_buf,
                out_json_cap,
                "{\"ok\":false,\"error\":\"internal panic in ursula_verify_pcm_json\"}",
            );
            URSULA_ERR_PANIC
        }
    }
}

/// Applies zero-disk in-place physical acoustics sculpting (Dang–Honda piriform fossa
/// antiformant, Levine–Schwinger lip radiation, envelope-following breath floor, and soft
/// limiter) directly to an interleaved `f32` PCM buffer.
///
/// - `channels == 1` (mono): sculpts `samples[..sample_count]` directly in-place.
/// - `channels == 2` (stereo): de-interleaves L/R (ignoring any trailing odd sample), applies
///   [`physics::apply_physics_sculpt`] independently to L and R (preserving stereo phase), and
///   re-interleaves in-place.
/// - `preset_name`: `NULL`, `""`, or `"neutral"` is a bit-exact safe no-op returning `URSULA_OK`.
/// - Unknown `preset_name` returns `URSULA_ERR_INVALID_ARG` with a descriptive message in `err_buf`.
#[no_mangle]
pub extern "C" fn ursula_physics_sculpt_pcm(
    samples: *mut f32,
    sample_count: usize,
    sample_rate: u32,
    channels: u32,
    preset_name: *const c_char,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| {
        clear_c_string(err_buf, err_cap);
        physics_sculpt_pcm_inner(samples, sample_count, sample_rate, channels, preset_name)
    }));

    match result {
        Ok(Ok(())) => URSULA_OK,
        Ok(Err((code, msg))) => {
            write_c_string(err_buf, err_cap, &msg);
            code
        }
        Err(_) => {
            write_c_string(err_buf, err_cap, "internal panic in ursula_physics_sculpt_pcm");
            URSULA_ERR_PANIC
        }
    }
}

/// Frees an [`UrsulaPcmBuffer`] populated by [`ursula_engine_sing_pcm`] or
/// [`ursula_engine_play_note_pcm`] and zeroes all fields so calling it with `NULL` or calling
/// it twice is always a safe no-op.
#[no_mangle]
pub extern "C" fn ursula_engine_free_pcm(pcm: *mut UrsulaPcmBuffer) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if pcm.is_null() {
            return;
        }
        // SAFETY: Caller guarantees `pcm` is valid and writable when non-null.
        let buf = unsafe { &mut *pcm };
        if !buf.samples.is_null() && buf.sample_count > 0 {
            let slice_ptr = ptr::slice_from_raw_parts_mut(buf.samples, buf.sample_count);
            // SAFETY: `samples` and `sample_count` originate from `Box::into_raw(boxed_slice)`
            // in `sing_pcm_inner`, and are zeroed immediately below to prevent double-free.
            unsafe {
                drop(Box::from_raw(slice_ptr));
            }
        }
        *buf = UrsulaPcmBuffer::empty();
    }));
}

/// Clones an `URSHELL1` voice/instrument shell from `wav_path`, optionally saves it to
/// `out_shell_path` (when non-NULL and non-empty), and writes the verified shell JSON into
/// `out_json_buf`.
///
/// Returns `0` (`URSULA_OK`) on success, `-7` (`URSULA_ERR_BUFFER_TOO_SMALL`) if the JSON was
/// safely truncated to fit `out_json_cap`, or another negative error code on failure.
#[no_mangle]
pub extern "C" fn ursula_clone_shell_json(
    wav_path: *const c_char,
    name: *const c_char,
    out_shell_path: *const c_char,
    out_json_buf: *mut c_char,
    out_json_cap: usize,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<i32, (i32, String)> {
        if out_json_buf.is_null() {
            return Err((
                URSULA_ERR_NULL_PTR,
                "required pointer 'out_json_buf' is NULL".to_string(),
            ));
        }
        if out_json_cap == 0 {
            return Err((
                URSULA_ERR_BUFFER_TOO_SMALL,
                "out_json_cap must be > 0".to_string(),
            ));
        }
        clear_c_string(out_json_buf, out_json_cap);

        let wav_str = read_required_cstr(wav_path, "wav_path")?;
        let name_opt = read_optional_cstr(name, "name")?;
        let out_shell_opt = read_optional_cstr(out_shell_path, "out_shell_path")?;

        let shell = clone_shell_from_wav(Path::new(wav_str), name_opt)
            .map_err(|e| (URSULA_ERR_IO, e))?;
        if let Some(out_path) = out_shell_opt {
            shell
                .save_shell(Path::new(out_path))
                .map_err(|e| (URSULA_ERR_IO, e))?;
        }

        let json_val = shell.to_json().map_err(|e| (URSULA_ERR_SYNTH, e))?;
        let json_str = json::to_string_compact(&json_val);
        if write_c_string(out_json_buf, out_json_cap, &json_str) {
            Ok(URSULA_OK)
        } else {
            Ok(URSULA_ERR_BUFFER_TOO_SMALL)
        }
    }));

    match result {
        Ok(Ok(code)) => code,
        Ok(Err((code, msg))) => {
            if !out_json_buf.is_null() && out_json_cap > 0 {
                let err_json = JsonValue::Object(vec![
                    ("ok".to_string(), JsonValue::Bool(false)),
                    ("error".to_string(), JsonValue::String(msg)),
                ]);
                let _ = write_c_string(
                    out_json_buf,
                    out_json_cap,
                    &json::to_string_compact(&err_json),
                );
            }
            code
        }
        Err(_) => {
            let _ = write_c_string(
                out_json_buf,
                out_json_cap,
                "{\"ok\":false,\"error\":\"internal panic in ursula_clone_shell_json\"}",
            );
            URSULA_ERR_PANIC
        }
    }
}

/// Compiles a natural-language vocal modifier prompt into clamped Ursula slider values and
/// matched rule tags, writing compact JSON into `out_json_buf`.
///
/// Returns `0` (`URSULA_OK`) on success, `-7` (`URSULA_ERR_BUFFER_TOO_SMALL`) if the JSON was
/// safely truncated to fit `out_json_cap`, or another negative error code on failure.
#[no_mangle]
pub extern "C" fn ursula_prompt_to_sliders_json(
    prompt: *const c_char,
    out_json_buf: *mut c_char,
    out_json_cap: usize,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<i32, (i32, String)> {
        if out_json_buf.is_null() {
            return Err((
                URSULA_ERR_NULL_PTR,
                "required pointer 'out_json_buf' is NULL".to_string(),
            ));
        }
        if out_json_cap == 0 {
            return Err((
                URSULA_ERR_BUFFER_TOO_SMALL,
                "out_json_cap must be > 0".to_string(),
            ));
        }
        clear_c_string(out_json_buf, out_json_cap);

        let prompt_str = read_required_cstr(prompt, "prompt")?;
        let (sliders, matched_rules) =
            presets::compile_prompt_to_sliders(&SliderState::default(), prompt_str);

        let report = JsonValue::Object(vec![
            ("ok".to_string(), JsonValue::Bool(true)),
            ("prompt".to_string(), JsonValue::String(prompt_str.to_string())),
            (
                "matched_rules".to_string(),
                JsonValue::Array(matched_rules.into_iter().map(JsonValue::String).collect()),
            ),
            ("sliders".to_string(), slider_state_to_json(&sliders)),
        ]);
        let json_str = json::to_string_compact(&report);
        if write_c_string(out_json_buf, out_json_cap, &json_str) {
            Ok(URSULA_OK)
        } else {
            Ok(URSULA_ERR_BUFFER_TOO_SMALL)
        }
    }));

    match result {
        Ok(Ok(code)) => code,
        Ok(Err((code, msg))) => {
            if !out_json_buf.is_null() && out_json_cap > 0 {
                let err_json = JsonValue::Object(vec![
                    ("ok".to_string(), JsonValue::Bool(false)),
                    ("error".to_string(), JsonValue::String(msg)),
                ]);
                let _ = write_c_string(
                    out_json_buf,
                    out_json_cap,
                    &json::to_string_compact(&err_json),
                );
            }
            code
        }
        Err(_) => {
            let _ = write_c_string(
                out_json_buf,
                out_json_cap,
                "{\"ok\":false,\"error\":\"internal panic in ursula_prompt_to_sliders_json\"}",
            );
            URSULA_ERR_PANIC
        }
    }
}

/// Parses a Skyrim-style NPC markup script (hard-locked `Mode::Speak` default) into a compact
/// UTF-8 JSON payload including composed melodies for explicit `♪...♪` / `<sing>...</sing>`
/// segments, writing into `out_buf` (capacity `out_cap`).
///
/// Returns the number of UTF-8 JSON bytes written (excluding the trailing NUL byte) on success,
/// or a negative `URSULA_ERR_*` status code on failure.
#[no_mangle]
pub extern "C" fn ursula_npc_parse_json(
    script_utf8: *const c_char,
    out_buf: *mut c_char,
    out_cap: usize,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<i32, i32> {
        if script_utf8.is_null() || out_buf.is_null() {
            clear_c_string(out_buf, out_cap);
            return Err(URSULA_ERR_NULL_PTR);
        }
        if out_cap == 0 {
            return Err(URSULA_ERR_BUFFER_TOO_SMALL);
        }
        let script = match read_required_cstr(script_utf8, "script_utf8") {
            Ok(s) => s,
            Err((code, _)) => {
                clear_c_string(out_buf, out_cap);
                return Err(code);
            }
        };

        let parsed = parse_npc_script(script, &NpcTelemetry::default());
        let range = VocalRange::from_median_f0_hz(185.0);
        let mut segs_json = Vec::with_capacity(parsed.segments.len());

        for seg in &parsed.segments {
            let tel_val = json::parse(&seg.telemetry.to_json()).unwrap_or(JsonValue::Null);
            match &seg.kind {
                NpcSegmentKind::Speak { text } => {
                    segs_json.push(JsonValue::Object(vec![
                        ("index".to_string(), JsonValue::Number(seg.index as f64)),
                        ("kind".to_string(), JsonValue::String("speak".to_string())),
                        ("text".to_string(), JsonValue::String(text.clone())),
                        ("telemetry".to_string(), tel_val),
                    ]));
                }
                NpcSegmentKind::Sing { text, directive } => {
                    let mood = directive.mood.map(|m| m.as_str()).unwrap_or("tavern");
                    let bpm = directive.bpm.unwrap_or(96.0);
                    let seed = fnv1a_seed(directive.seed_key.as_deref().unwrap_or("npc"), text);
                    let req = MelodyRequest {
                        text,
                        mood,
                        scale_override: directive.scale.as_deref(),
                        bpm,
                        range,
                        authored_midi: &directive.notes_midi,
                        seed,
                    };
                    let melody = compose_melody(&req, &[]);
                    let mel_val = json::parse(&melody.to_summary_json()).unwrap_or(JsonValue::Null);
                    segs_json.push(JsonValue::Object(vec![
                        ("index".to_string(), JsonValue::Number(seg.index as f64)),
                        ("kind".to_string(), JsonValue::String("sing".to_string())),
                        ("text".to_string(), JsonValue::String(text.clone())),
                        ("mood".to_string(), JsonValue::String(mood.to_string())),
                        ("bpm".to_string(), JsonValue::Number(bpm as f64)),
                        (
                            "phonemes_score".to_string(),
                            JsonValue::String(melody.to_phonemes_score()),
                        ),
                        ("melody".to_string(), mel_val),
                        ("telemetry".to_string(), tel_val),
                    ]));
                }
                NpcSegmentKind::NonVerbal { cue, intensity } => {
                    segs_json.push(JsonValue::Object(vec![
                        ("index".to_string(), JsonValue::Number(seg.index as f64)),
                        ("kind".to_string(), JsonValue::String("nonverbal".to_string())),
                        ("cue".to_string(), JsonValue::String(cue.as_str().to_string())),
                        ("intensity".to_string(), JsonValue::Number(*intensity as f64)),
                        ("telemetry".to_string(), tel_val),
                    ]));
                }
                NpcSegmentKind::Pause { seconds } => {
                    segs_json.push(JsonValue::Object(vec![
                        ("index".to_string(), JsonValue::Number(seg.index as f64)),
                        ("kind".to_string(), JsonValue::String("pause".to_string())),
                        ("seconds".to_string(), JsonValue::Number(*seconds as f64)),
                        ("telemetry".to_string(), tel_val),
                    ]));
                }
            }
        }

        let payload = JsonValue::Object(vec![
            ("ok".to_string(), JsonValue::Bool(true)),
            ("has_singing".to_string(), JsonValue::Bool(parsed.has_singing())),
            (
                "speak_count".to_string(),
                JsonValue::Number(parsed.speak_segment_count() as f64),
            ),
            (
                "sing_count".to_string(),
                JsonValue::Number(parsed.sing_segment_count() as f64),
            ),
            ("segments".to_string(), JsonValue::Array(segs_json)),
            (
                "warnings".to_string(),
                JsonValue::Array(
                    parsed
                        .warnings
                        .iter()
                        .map(|w| JsonValue::String(w.clone()))
                        .collect(),
                ),
            ),
        ]);
        let json_str = json::to_string_compact(&payload);
        if write_c_string(out_buf, out_cap, &json_str) {
            i32::try_from(json_str.len()).map_err(|_| URSULA_ERR_BUFFER_TOO_SMALL)
        } else {
            Err(URSULA_ERR_BUFFER_TOO_SMALL)
        }
    }));

    match result {
        Ok(Ok(n)) | Ok(Err(n)) => n,
        Err(_) => {
            clear_c_string(out_buf, out_cap);
            URSULA_ERR_PANIC
        }
    }
}

/// Extracts a SHA-256-sealed `URSDNA1` binary VoiceDNA descriptor directly from an in-memory
/// mono `f32` PCM buffer into `out_dna_buf` (zero disk I/O for games).
///
/// Returns the number of `URSDNA1` bytes written on success, or a negative `URSULA_ERR_*` code.
#[no_mangle]
pub extern "C" fn ursula_voice_dna_extract_from_pcm(
    name_utf8: *const c_char,
    pcm_ptr: *const f32,
    pcm_len: usize,
    sample_rate: u32,
    out_dna_buf: *mut u8,
    out_dna_cap: usize,
) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(|| -> Result<i32, i32> {
        if pcm_ptr.is_null() || out_dna_buf.is_null() {
            return Err(URSULA_ERR_NULL_PTR);
        }
        if pcm_len == 0 || sample_rate == 0 {
            return Err(URSULA_ERR_INVALID_ARG);
        }
        let name = if name_utf8.is_null() {
            "npc"
        } else {
            read_required_cstr(name_utf8, "name_utf8").map_err(|(code, _)| code)?
        };
        // SAFETY: `pcm_ptr` is non-null and caller guarantees `pcm_len` readable `f32` samples.
        let pcm = unsafe { std::slice::from_raw_parts(pcm_ptr, pcm_len) };
        let dna = extract_voice_dna_from_pcm(name, pcm, sample_rate)
            .map_err(|_| URSULA_ERR_INVALID_ARG)?;
        let bytes = dna.to_bytes();
        if bytes.len() > out_dna_cap {
            return Err(URSULA_ERR_BUFFER_TOO_SMALL);
        }
        // SAFETY: `out_dna_buf` is non-null and `bytes.len() <= out_dna_cap`.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), out_dna_buf, bytes.len());
        }
        i32::try_from(bytes.len()).map_err(|_| URSULA_ERR_BUFFER_TOO_SMALL)
    }));

    match result {
        Ok(Ok(n)) | Ok(Err(n)) => n,
        Err(_) => URSULA_ERR_PANIC,
    }
}

/// Maps an ARPAbet phoneme UTF-8 C string (case-insensitive, optional stress digit) to the
/// exact Foreplay `0..=14` `PhonemeToken` viseme ID. Returns `0` (`Sil`) on NULL/invalid input.
#[no_mangle]
pub extern "C" fn ursula_arpabet_to_viseme_id(ph_utf8: *const c_char) -> u8 {
    catch_unwind(AssertUnwindSafe(|| {
        if ph_utf8.is_null() {
            return 0u8;
        }
        // SAFETY: Checked non-null; caller guarantees a valid NUL-terminated C string.
        let cstr = unsafe { CStr::from_ptr(ph_utf8) };
        match cstr.to_str() {
            Ok(s) => arpabet_to_foreplay_viseme_id(s),
            Err(_) => 0u8,
        }
    }))
    .unwrap_or(0u8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    fn buf_to_string(buf: &[c_char]) -> String {
        // SAFETY: `buf` is guaranteed NUL-terminated by our FFI functions.
        unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_str()
            .expect("FFI output buffer must be valid UTF-8")
            .to_string()
    }

    #[test]
    fn test_ffi_ursula_version() {
        let ptr = ursula_version();
        assert!(!ptr.is_null());
        let ver = unsafe { CStr::from_ptr(ptr) }
            .to_str()
            .expect("version must be valid UTF-8");
        assert_eq!(ver, env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn test_ffi_null_pointer_safety() {
        let mut err = vec![0 as c_char; 256];

        // Destroy NULL must be a safe no-op.
        ursula_engine_destroy(ptr::null_mut());

        // Create with NULL paths must return NULL and populate error buffer.
        let h1 = ursula_engine_create(ptr::null(), ptr::null(), err.as_mut_ptr(), err.len());
        assert!(h1.is_null());
        assert!(buf_to_string(&err).contains("NULL"));

        // Create with NULL err_buf must also not crash.
        let h2 = ursula_engine_create(ptr::null(), ptr::null(), ptr::null_mut(), 0);
        assert!(h2.is_null());

        // Sing with NULL handle must return URSULA_ERR_NULL_PTR.
        let rc = ursula_engine_sing_wav(
            ptr::null(),
            0,
            ptr::null(),
            ptr::null(),
            120.0,
            0.2,
            0.0,
            1.0,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc, URSULA_ERR_NULL_PTR);
        assert!(buf_to_string(&err).contains("NULL"));

        // Extended 6-slider sing with NULL handle must return URSULA_ERR_NULL_PTR.
        let rc_ex = ursula_engine_sing_wav_ex(
            ptr::null(),
            0,
            ptr::null(),
            ptr::null(),
            120.0,
            0.2,
            0.0,
            0.3,
            0.4,
            0.1,
            0.05,
            1.0,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc_ex, URSULA_ERR_NULL_PTR);
        assert!(buf_to_string(&err).contains("NULL"));

        // Prompt-to-sliders with NULL prompt or NULL output buffer.
        assert_eq!(
            ursula_prompt_to_sliders_json(ptr::null(), err.as_mut_ptr(), err.len()),
            URSULA_ERR_NULL_PTR
        );
        let valid_prompt = CString::new("warm breathy").unwrap();
        assert_eq!(
            ursula_prompt_to_sliders_json(valid_prompt.as_ptr(), ptr::null_mut(), 128),
            URSULA_ERR_NULL_PTR
        );

        // Clone-shell with NULL wav_path or NULL output buffer.
        assert_eq!(
            ursula_clone_shell_json(
                ptr::null(),
                ptr::null(),
                ptr::null(),
                err.as_mut_ptr(),
                err.len()
            ),
            URSULA_ERR_NULL_PTR
        );
        let dummy_wav = CString::new("nonexistent.wav").unwrap();
        assert_eq!(
            ursula_clone_shell_json(
                dummy_wav.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null_mut(),
                128
            ),
            URSULA_ERR_NULL_PTR
        );
    }

    #[test]
    fn test_ffi_prompt_to_sliders_json_valid_and_deterministic() {
        let prompt = CString::new("warm smoky breathy wide").unwrap();
        let mut buf_a = vec![0 as c_char; 4096];
        let mut buf_b = vec![0 as c_char; 4096];

        let rc_a = ursula_prompt_to_sliders_json(prompt.as_ptr(), buf_a.as_mut_ptr(), buf_a.len());
        let rc_b = ursula_prompt_to_sliders_json(prompt.as_ptr(), buf_b.as_mut_ptr(), buf_b.len());
        assert_eq!(rc_a, URSULA_OK);
        assert_eq!(rc_b, URSULA_OK);

        let json_a = buf_to_string(&buf_a);
        let json_b = buf_to_string(&buf_b);
        assert_eq!(json_a, json_b);

        let parsed = json::parse(&json_a).expect("prompt JSON must parse cleanly");
        assert_eq!(parsed.get("ok").and_then(JsonValue::as_bool), Some(true));
        let rules = parsed
            .get("matched_rules")
            .and_then(JsonValue::as_array)
            .expect("matched_rules array expected");
        assert!(!rules.is_empty());
        let sliders = parsed.get("sliders").expect("sliders object expected");
        assert!(sliders.get("breath").and_then(JsonValue::as_f64).unwrap() > 0.2);
        assert!(sliders.get("double_width").and_then(JsonValue::as_f64).unwrap() > 0.0);
    }

    #[test]
    fn test_ffi_buffer_truncation_and_utf8_safety() {
        // 1. Zero-capacity buffer must return URSULA_ERR_BUFFER_TOO_SMALL without writing.
        let prompt = CString::new("warm breathy").unwrap();
        let mut sentinel = [0x7Fi8 as c_char; 4];
        let rc_zero = ursula_prompt_to_sliders_json(prompt.as_ptr(), sentinel.as_mut_ptr(), 0);
        assert_eq!(rc_zero, URSULA_ERR_BUFFER_TOO_SMALL);
        assert_eq!(sentinel, [0x7Fi8 as c_char; 4]);

        // 2. Tiny 16-byte buffer must truncate safely, NUL-terminate, and return -7.
        let mut tiny = vec![0x55i8 as c_char; 16];
        let rc_tiny =
            ursula_prompt_to_sliders_json(prompt.as_ptr(), tiny.as_mut_ptr(), tiny.len());
        assert_eq!(rc_tiny, URSULA_ERR_BUFFER_TOO_SMALL);
        assert_eq!(tiny[15], 0);
        let truncated = buf_to_string(&tiny);
        assert_eq!(truncated.len(), 15);

        // 3. Multi-byte UTF-8 boundary safety in write_c_string (never splits a 4-byte emoji).
        let mut utf8_buf = vec![0x55i8 as c_char; 6]; // max 5 bytes + NUL
        let fit = write_c_string(utf8_buf.as_mut_ptr(), utf8_buf.len(), "ab🎵cd");
        assert!(!fit);
        // "ab" is 2 bytes, "🎵" is 4 bytes (2+4=6 > 5), so must stop at "ab" (len 2) + NUL.
        assert_eq!(buf_to_string(&utf8_buf), "ab");
    }

    #[test]
    fn test_ffi_invalid_utf8_rejected() {
        let bad_bytes: [u8; 4] = [0xFF, 0xFE, 0xFD, 0x00];
        let mut out = vec![0 as c_char; 256];
        let rc = ursula_prompt_to_sliders_json(
            bad_bytes.as_ptr() as *const c_char,
            out.as_mut_ptr(),
            out.len(),
        );
        assert_eq!(rc, URSULA_ERR_INVALID_UTF8);
        assert!(buf_to_string(&out).contains("UTF-8"));
    }

    fn test_base64_encode(data: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity((data.len() + 2) / 3 * 4);
        for chunk in data.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
            let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
            let triple = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
            out.push(if chunk.len() > 1 {
                TABLE[((triple >> 6) & 0x3F) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                TABLE[(triple & 0x3F) as usize] as char
            } else {
                '='
            });
        }
        out
    }

    fn build_synthetic_engine_handle(model_dir: Option<PathBuf>) -> UrsulaEngineHandle {
        use crate::flow2::{
            ConformerBlock, VoxFlow2Header, FLOW2_DUR_BLOCKS, FLOW2_DUR_CH, FLOW2_LN_EPS,
            FLOW2_REF_DILATIONS,
        };
        use crate::nn::{Conv1d, DilatedResBlock, LayerNorm};
        use crate::vocos::{
            ConvNeXtBlock, DepthwiseConv1d, Linear, VoxVocosHeader, VOCOS_LN_EPS,
        };

        let make_ln = |ch: usize, eps: f32| LayerNorm {
            channels: ch,
            eps,
            weight: vec![1.0; ch],
            bias: vec![0.0; ch],
        };
        let make_conv = |c_in: usize, c_out: usize, k: usize, dil: usize| Conv1d {
            c_in,
            c_out,
            kernel_size: k,
            stride: 1,
            padding: (k / 2) * dil,
            dilation: dil,
            weight: vec![0.01; c_out * c_in * k],
            bias: vec![0.0; c_out],
        };
        let make_res = |ch: usize, k: usize, dil: usize| DilatedResBlock {
            conv: make_conv(ch, ch, k, dil),
            norm: make_ln(ch, FLOW2_LN_EPS),
        };
        let make_lin = |i: usize, o: usize| Linear {
            in_features: i,
            out_features: o,
            weight: vec![0.01; o * i],
            bias: vec![0.0; o],
        };

        let fh = VoxFlow2Header {
            n_singers: 2,
            n_phonemes: 42,
            singer_dim: 4,
            ph_dim: 4,
            d_model: 8,
            n_heads: 2,
            ff_dim: 16,
            conv_k: 3,
            n_layers: 1,
            ref_ch: 8,
            ref_blocks: 4,
            n_mels: 8,
            sample_rate: 48_000,
            hop_length: 16,
        };
        let flow = VoxFlow2Model {
            mel_mean: vec![-5.0; fh.n_mels],
            mel_std: vec![2.0; fh.n_mels],
            singer_emb: vec![0.02; fh.n_singers * fh.singer_dim],
            phoneme_emb: vec![0.02; fh.n_phonemes * fh.ph_dim],
            dur_in: make_conv(fh.dur_in_dim(), FLOW2_DUR_CH, 3, 1),
            dur_blocks: (0..FLOW2_DUR_BLOCKS).map(|_| make_res(FLOW2_DUR_CH, 3, 1)).collect(),
            dur_out: make_conv(FLOW2_DUR_CH, 1, 1, 1),
            in_proj: make_lin(fh.cond_in_dim(), fh.d_model),
            in_norm: make_ln(fh.d_model, FLOW2_LN_EPS),
            layers: vec![ConformerBlock {
                attn_norm: make_ln(fh.d_model, FLOW2_LN_EPS),
                qkv_proj: make_lin(fh.d_model, 3 * fh.d_model),
                out_proj: make_lin(fh.d_model, fh.d_model),
                conv_norm: make_ln(fh.d_model, FLOW2_LN_EPS),
                conv_pw1: make_lin(fh.d_model, 2 * fh.d_model),
                conv_dw: DepthwiseConv1d {
                    channels: fh.d_model,
                    kernel_size: fh.conv_k,
                    padding: fh.conv_k / 2,
                    weight: vec![0.01; fh.d_model * fh.conv_k],
                    bias: vec![0.0; fh.d_model],
                },
                conv_ln: make_ln(fh.d_model, FLOW2_LN_EPS),
                conv_pw2: make_lin(fh.d_model, fh.d_model),
                ffn_norm: make_ln(fh.d_model, FLOW2_LN_EPS),
                ffn_w1: make_lin(fh.d_model, fh.ff_dim),
                ffn_w2: make_lin(fh.ff_dim, fh.d_model),
            }],
            enc_norm: make_ln(fh.d_model, FLOW2_LN_EPS),
            pros_head: make_lin(fh.d_model, 3),
            base_mel_head: make_lin(fh.d_model + 3, fh.n_mels),
            ref_in: make_conv(fh.ref_in_dim(), fh.ref_ch, 1, 1),
            ref_blocks: FLOW2_REF_DILATIONS.iter().map(|&d| make_res(fh.ref_ch, 5, d)).collect(),
            ref_out: make_conv(fh.ref_ch, fh.n_mels, 1, 1),
            header: fh,
        };

        let n_fft = 64;
        let n_bins = n_fft / 2 + 1;
        let vh = VoxVocosHeader {
            n_mels: 8,
            dim: 8,
            hidden_dim: 16,
            n_blocks: 1,
            dw_kernel: 7,
            embed_kernel: 7,
            n_fft,
            hop_length: 16,
            sample_rate: 48_000,
            n_harmonics: 16,
            in_channels: 10,
            head_out_dim: 4 * n_bins,
            flags: 0,
            reserved: 0,
        };
        let vocoder = Arc::new(VoxVocosModel {
            mel_mean: vec![-5.0; vh.n_mels],
            mel_std: vec![2.0; vh.n_mels],
            embed_conv: make_conv(vh.in_channels, vh.dim, vh.embed_kernel, 1),
            embed_norm: make_ln(vh.dim, VOCOS_LN_EPS),
            blocks: vec![ConvNeXtBlock {
                dwconv: DepthwiseConv1d {
                    channels: vh.dim,
                    kernel_size: vh.dw_kernel,
                    padding: vh.dw_kernel / 2,
                    weight: vec![0.01; vh.dim * vh.dw_kernel],
                    bias: vec![0.0; vh.dim],
                },
                norm: make_ln(vh.dim, VOCOS_LN_EPS),
                pwconv1: make_lin(vh.dim, vh.hidden_dim),
                pwconv2: make_lin(vh.hidden_dim, vh.dim),
                gamma: vec![0.1; vh.dim],
            }],
            final_norm: make_ln(vh.dim, VOCOS_LN_EPS),
            head: make_lin(vh.dim, vh.head_out_dim),
            header: vh,
        });

        UrsulaEngineHandle {
            flow,
            vocoder,
            model_dir,
            lora_vocoder_cache: Mutex::new(HashMap::new()),
            preset_vault_cache: Mutex::new(None),
        }
    }

    fn make_synthetic_lora_entry(scale: f32) -> String {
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
                lora_a: vec![scale; 2 * 8],
                lora_b: vec![0.05f32; 16 * 2],
            }],
            sha256: [0u8; 32],
        };
        let raw = lora.to_bytes().expect("pack synthetic URSLORA1");
        let sha_hex = sha256_hex(&raw[..raw.len() - 32]);
        let b64 = test_base64_encode(&raw);
        format!("urslora1:r2:a4:sha256:{}:b64:{b64}", &sha_hex[..16])
    }

    #[test]
    fn test_ffi_pcm_null_and_double_free_safety() {
        let mut err = vec![0 as c_char; 256];
        let mut pcm = UrsulaPcmBuffer::empty();

        // NULL free is a safe no-op.
        ursula_engine_free_pcm(ptr::null_mut());
        // Freeing an already-empty buffer is a safe no-op.
        ursula_engine_free_pcm(&mut pcm);

        // NULL out_pcm rejected with URSULA_ERR_NULL_PTR.
        let rc_null_out = ursula_engine_sing_pcm(
            ptr::null(),
            0,
            ptr::null(),
            ptr::null(),
            120.0,
            0.2,
            0.0,
            1.0,
            0.0,
            0.25,
            0.0,
            0.0,
            42,
            0,
            -1,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            ptr::null_mut(),
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc_null_out, URSULA_ERR_NULL_PTR);

        // NULL handle zeroes stale out_pcm fields and returns URSULA_ERR_NULL_PTR.
        pcm = UrsulaPcmBuffer {
            samples: ptr::NonNull::dangling().as_ptr(),
            sample_count: 99,
            sample_rate: 44_100,
            channels: 2,
        };
        let rc_null_handle = ursula_engine_sing_pcm(
            ptr::null(),
            0,
            ptr::null(),
            ptr::null(),
            120.0,
            0.2,
            0.0,
            1.0,
            0.0,
            0.25,
            0.0,
            0.0,
            42,
            0,
            -1,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            &mut pcm,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc_null_handle, URSULA_ERR_NULL_PTR);
        assert!(pcm.samples.is_null());
        assert_eq!(pcm.sample_count, 0);
        assert_eq!(pcm.sample_rate, 0);
        assert_eq!(pcm.channels, 0);

        // Double-free safety on a real heap-allocated boxed slice buffer.
        let boxed: Box<[f32]> = vec![0.1f32, -0.2, 0.3, -0.4].into_boxed_slice();
        let mut owned = UrsulaPcmBuffer {
            sample_count: boxed.len(),
            samples: Box::into_raw(boxed) as *mut f32,
            sample_rate: 48_000,
            channels: 2,
        };
        ursula_engine_free_pcm(&mut owned);
        assert!(owned.samples.is_null());
        assert_eq!(owned.sample_count, 0);
        assert_eq!(owned.sample_rate, 0);
        assert_eq!(owned.channels, 0);
        // Second free must be a safe no-op.
        ursula_engine_free_pcm(&mut owned);
        assert!(owned.samples.is_null());
    }

    #[test]
    fn test_ffi_lora_vocoder_cache_hit_and_bound() {
        let engine = build_synthetic_engine_handle(None);

        // Empty LoRA list returns base vocoder Arc directly with zero cache insertion.
        let base = engine.resolve_vocoder_for_lora(&[]).expect("base resolve");
        assert!(Arc::ptr_eq(&base, &engine.vocoder));
        assert_eq!(engine.lora_vocoder_cache.lock().unwrap().len(), 0);

        // First call folds & caches; second call (even with surrounding whitespace) is an Arc cache hit.
        let entry1 = make_synthetic_lora_entry(0.10);
        let entry1_ws = format!("  {entry1}  ");
        let v1 = engine
            .resolve_vocoder_for_lora(&[entry1.clone()])
            .expect("first fold");
        assert!(!Arc::ptr_eq(&v1, &engine.vocoder));
        let v1_hit = engine
            .resolve_vocoder_for_lora(&[entry1_ws])
            .expect("cache hit");
        assert!(Arc::ptr_eq(&v1, &v1_hit));
        assert_eq!(engine.lora_vocoder_cache.lock().unwrap().len(), 1);

        // Inserting more than MAX_CACHED_LORA_VOCODERS keeps cache strictly bounded.
        for i in 1..=(MAX_CACHED_LORA_VOCODERS + 2) {
            let e = make_synthetic_lora_entry(0.01 * (i as f32) + 0.15);
            let _ = engine.resolve_vocoder_for_lora(&[e]).expect("fold bound");
        }
        assert!(
            engine.lora_vocoder_cache.lock().unwrap().len() <= MAX_CACHED_LORA_VOCODERS,
            "LoRA vocoder cache must stay bounded to {MAX_CACHED_LORA_VOCODERS}"
        );
    }

    #[test]
    fn test_ffi_preset_vault_cache_hit() {
        let src_vault = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/presets/ursula_presets_v1.json");
        let tmp_dir = std::env::temp_dir().join(format!(
            "ursula_ffi_vault_cache_{}",
            std::process::id()
        ));
        let presets_dir = tmp_dir.join("presets");
        fs::create_dir_all(&presets_dir).expect("create temp presets dir");
        let dst_vault = presets_dir.join("ursula_presets_v1.json");
        fs::copy(&src_vault, &dst_vault).expect("copy preset vault");

        let engine = build_synthetic_engine_handle(Some(tmp_dir.clone()));
        let v1 = engine.get_preset_vault().expect("initial vault load");
        // Delete file to prove the second call serves strictly from RAM cache.
        fs::remove_file(&dst_vault).expect("remove temp vault file");
        let _ = fs::remove_dir_all(&tmp_dir);

        let v2 = engine.get_preset_vault().expect("cached vault hit");
        assert!(Arc::ptr_eq(&v1, &v2));
        assert!(!v2.presets.is_empty());
    }

    #[test]
    fn test_ffi_sing_pcm_mono_and_double_track_streaming() {
        let engine = build_synthetic_engine_handle(None);
        let lyrics = CString::new("la la").unwrap();
        let midi = CString::new("60,62").unwrap();
        let mut err = vec![0 as c_char; 256];

        // Mono render with refine_steps = -1 (uses default 0)
        let mut pcm_mono = UrsulaPcmBuffer::empty();
        let rc_mono = ursula_engine_sing_pcm(
            &engine,
            0,
            lyrics.as_ptr(),
            midi.as_ptr(),
            120.0,
            0.2,
            0.0,
            1.0,
            0.0,
            0.25,
            0.0,
            0.0,
            42,
            0,
            -1,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            &mut pcm_mono,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc_mono, URSULA_OK, "err={}", buf_to_string(&err));
        assert_eq!(pcm_mono.channels, 1);
        assert_eq!(pcm_mono.sample_rate, 48_000);
        assert!(pcm_mono.sample_count > 0 && !pcm_mono.samples.is_null());
        unsafe {
            let s = std::slice::from_raw_parts(pcm_mono.samples, pcm_mono.sample_count);
            assert!(s.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));
        }
        ursula_engine_free_pcm(&mut pcm_mono);

        // Stereo double_track render with explicit refine_steps = 1
        let mut pcm_stereo = UrsulaPcmBuffer::empty();
        let rc_stereo = ursula_engine_sing_pcm(
            &engine,
            0,
            lyrics.as_ptr(),
            midi.as_ptr(),
            120.0,
            0.2,
            0.0,
            1.0,
            0.0,
            0.25,
            0.0,
            0.0,
            42,
            1,
            1,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            &mut pcm_stereo,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc_stereo, URSULA_OK, "err={}", buf_to_string(&err));
        assert_eq!(pcm_stereo.channels, 2);
        assert_eq!(pcm_stereo.sample_rate, 48_000);
        assert!(pcm_stereo.sample_count > 0 && pcm_stereo.sample_count % 2 == 0);
        assert!(!pcm_stereo.samples.is_null());
        ursula_engine_free_pcm(&mut pcm_stereo);
        assert!(pcm_stereo.samples.is_null());
        assert_eq!(pcm_stereo.sample_count, 0);
    }

    #[test]
    fn test_ffi_physics_sculpt_pcm_mono_stereo_and_validation() {
        let mut err = vec![0 as c_char; 256];
        let sr = 48_000u32;
        let neutral_c = CString::new("neutral").unwrap();
        let empty_c = CString::new("").unwrap();
        let operatic_c = CString::new("operatic_ring").unwrap();
        let unknown_c = CString::new("not_a_real_preset").unwrap();

        // 1. NULL safety and invalid arguments.
        assert_eq!(
            ursula_physics_sculpt_pcm(
                ptr::null_mut(),
                128,
                sr,
                1,
                operatic_c.as_ptr(),
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_NULL_PTR
        );
        assert!(buf_to_string(&err).contains("NULL"));

        let mut tiny = [0.25f32; 8];
        assert_eq!(
            ursula_physics_sculpt_pcm(
                tiny.as_mut_ptr(),
                tiny.len(),
                0,
                1,
                operatic_c.as_ptr(),
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );
        assert_eq!(
            ursula_physics_sculpt_pcm(
                tiny.as_mut_ptr(),
                tiny.len(),
                sr,
                0,
                operatic_c.as_ptr(),
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );
        assert_eq!(
            ursula_physics_sculpt_pcm(
                tiny.as_mut_ptr(),
                tiny.len(),
                sr,
                3,
                operatic_c.as_ptr(),
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );
        assert_eq!(
            ursula_physics_sculpt_pcm(
                tiny.as_mut_ptr(),
                tiny.len(),
                sr,
                1,
                unknown_c.as_ptr(),
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );
        assert!(buf_to_string(&err).contains("unknown physics preset"));

        let bad_utf8: [u8; 3] = [0xFF, 0xFE, 0x00];
        assert_eq!(
            ursula_physics_sculpt_pcm(
                tiny.as_mut_ptr(),
                tiny.len(),
                sr,
                1,
                bad_utf8.as_ptr() as *const c_char,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_UTF8
        );

        // 2. Build deterministic two-tone mono test signal (3.0 kHz + 4.6 kHz).
        let n_frames = 1024usize;
        let orig_mono: Vec<f32> = (0..n_frames)
            .map(|i| {
                let t = (i as f64) / (sr as f64);
                (0.28 * (std::f64::consts::TAU * 3000.0 * t).sin()
                    + 0.28 * (std::f64::consts::TAU * 4600.0 * t).sin()) as f32
            })
            .collect();

        // NULL, "", and "neutral" must be bit-exact no-ops.
        for preset_ptr in [ptr::null(), empty_c.as_ptr(), neutral_c.as_ptr()] {
            let mut buf = orig_mono.clone();
            let rc = ursula_physics_sculpt_pcm(
                buf.as_mut_ptr(),
                buf.len(),
                sr,
                1,
                preset_ptr,
                err.as_mut_ptr(),
                err.len(),
            );
            assert_eq!(rc, URSULA_OK, "err={}", buf_to_string(&err));
            assert_eq!(buf, orig_mono, "neutral/empty/NULL preset must be bit-exact");
        }

        // 3. Mono "operatic_ring" modifies signal cleanly and matches direct apply_physics_sculpt.
        let mut mono_ffi = orig_mono.clone();
        let rc_mono = ursula_physics_sculpt_pcm(
            mono_ffi.as_mut_ptr(),
            mono_ffi.len(),
            sr,
            1,
            operatic_c.as_ptr(),
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc_mono, URSULA_OK, "err={}", buf_to_string(&err));
        assert!(mono_ffi.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        let mut mono_ref = orig_mono.clone();
        let params = PhysicsSculptParams::from_preset("operatic_ring").unwrap();
        physics::apply_physics_sculpt(&mut mono_ref, sr, &params);
        assert_eq!(mono_ffi, mono_ref);
        let mono_delta: f32 = orig_mono
            .iter()
            .zip(mono_ffi.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(mono_delta > 0.05, "operatic_ring must visibly sculpt mono buffer");

        // 4. Stereo "operatic_ring" preserves independent L/R phase and leaves trailing odd sample intact.
        let orig_right: Vec<f32> = (0..n_frames)
            .map(|i| {
                let t = (i as f64) / (sr as f64);
                (0.24 * (std::f64::consts::TAU * 2200.0 * t).cos()
                    + 0.24 * (std::f64::consts::TAU * 4600.0 * t).sin()) as f32
            })
            .collect();
        let mut stereo_interleaved = Vec::with_capacity(n_frames * 2 + 1);
        for i in 0..n_frames {
            stereo_interleaved.push(orig_mono[i]);
            stereo_interleaved.push(orig_right[i]);
        }
        let trailing_sentinel = 0.4242f32;
        stereo_interleaved.push(trailing_sentinel);

        // Neutral stereo must be bit-exact.
        let mut stereo_neutral = stereo_interleaved.clone();
        assert_eq!(
            ursula_physics_sculpt_pcm(
                stereo_neutral.as_mut_ptr(),
                stereo_neutral.len(),
                sr,
                2,
                neutral_c.as_ptr(),
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_OK
        );
        assert_eq!(stereo_neutral, stereo_interleaved);

        // Operatic ring stereo must match independent mono L/R processing bit-exact.
        let rc_stereo = ursula_physics_sculpt_pcm(
            stereo_interleaved.as_mut_ptr(),
            stereo_interleaved.len(),
            sr,
            2,
            operatic_c.as_ptr(),
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc_stereo, URSULA_OK, "err={}", buf_to_string(&err));
        let mut right_ref = orig_right.clone();
        physics::apply_physics_sculpt(&mut right_ref, sr, &params);
        for i in 0..n_frames {
            assert_eq!(stereo_interleaved[2 * i], mono_ref[i]);
            assert_eq!(stereo_interleaved[2 * i + 1], right_ref[i]);
        }
        assert_eq!(
            *stereo_interleaved.last().unwrap(),
            trailing_sentinel,
            "trailing odd stereo sample must be ignored untouched"
        );
    }

    #[test]
    fn test_ffi_play_note_pcm_null_and_live_synthesis() {
        let engine = build_synthetic_engine_handle(None);
        let mut err = vec![0 as c_char; 256];

        // 1. NULL out_pcm -> URSULA_ERR_NULL_PTR.
        assert_eq!(
            ursula_engine_play_note_pcm(
                &engine,
                0,
                ptr::null(),
                60.0,
                0.25,
                0.2,
                0.0,
                1.0,
                0.0,
                0.25,
                0.0,
                0.0,
                42,
                0,
                -1,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null_mut(),
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_NULL_PTR
        );

        // 2. NULL handle zeroes stale out_pcm and returns URSULA_ERR_NULL_PTR.
        let mut pcm = UrsulaPcmBuffer {
            samples: ptr::NonNull::dangling().as_ptr(),
            sample_count: 77,
            sample_rate: 44_100,
            channels: 2,
        };
        assert_eq!(
            ursula_engine_play_note_pcm(
                ptr::null(),
                0,
                ptr::null(),
                60.0,
                0.25,
                0.2,
                0.0,
                1.0,
                0.0,
                0.25,
                0.0,
                0.0,
                42,
                0,
                -1,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_NULL_PTR
        );
        assert!(pcm.samples.is_null());
        assert_eq!(pcm.sample_count, 0);
        assert_eq!(pcm.sample_rate, 0);
        assert_eq!(pcm.channels, 0);

        // 3. Non-finite midi / dur_s / unknown phoneme rejected cleanly.
        assert_eq!(
            ursula_engine_play_note_pcm(
                &engine,
                0,
                ptr::null(),
                f32::NAN,
                0.25,
                0.2,
                0.0,
                1.0,
                0.0,
                0.25,
                0.0,
                0.0,
                42,
                0,
                -1,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );
        let bad_ph = CString::new("xyzzy").unwrap();
        assert_eq!(
            ursula_engine_play_note_pcm(
                &engine,
                0,
                bad_ph.as_ptr(),
                60.0,
                0.25,
                0.2,
                0.0,
                1.0,
                0.0,
                0.25,
                0.0,
                0.0,
                42,
                0,
                -1,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );

        // 4. Live mono single-note (NULL vowel_ph -> "aa", clamped midi/dur_s).
        let mut pcm_mono = UrsulaPcmBuffer::empty();
        let rc_mono = ursula_engine_play_note_pcm(
            &engine,
            0,
            ptr::null(),
            12.0,  // clamped to 36.0
            0.01,  // clamped to 0.08
            0.2,
            0.0,
            1.0,
            0.0,
            0.25,
            0.0,
            0.0,
            42,
            0,
            -1,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            &mut pcm_mono,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc_mono, URSULA_OK, "err={}", buf_to_string(&err));
        assert_eq!(pcm_mono.channels, 1);
        assert_eq!(pcm_mono.sample_rate, 48_000);
        assert!(pcm_mono.sample_count > 0 && !pcm_mono.samples.is_null());
        unsafe {
            let s = std::slice::from_raw_parts(pcm_mono.samples, pcm_mono.sample_count);
            assert!(s.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));
        }
        ursula_engine_free_pcm(&mut pcm_mono);
        assert!(pcm_mono.samples.is_null());
        assert_eq!(pcm_mono.sample_count, 0);

        // 5. Live stereo double_track single-note with explicit phoneme syllable.
        let vowel = CString::new("sh aa").unwrap();
        let mut pcm_stereo = UrsulaPcmBuffer::empty();
        let rc_stereo = ursula_engine_play_note_pcm(
            &engine,
            0,
            vowel.as_ptr(),
            64.0,
            0.22,
            0.2,
            0.1,
            1.0,
            0.1,
            0.25,
            0.05,
            0.0,
            99,
            1,
            1,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            &mut pcm_stereo,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc_stereo, URSULA_OK, "err={}", buf_to_string(&err));
        assert_eq!(pcm_stereo.channels, 2);
        assert_eq!(pcm_stereo.sample_rate, 48_000);
        assert!(pcm_stereo.sample_count > 0 && pcm_stereo.sample_count % 2 == 0);
        assert!(!pcm_stereo.samples.is_null());
        unsafe {
            let s = std::slice::from_raw_parts(pcm_stereo.samples, pcm_stereo.sample_count);
            assert!(s.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));
        }
        ursula_engine_free_pcm(&mut pcm_stereo);
        assert!(pcm_stereo.samples.is_null());
        assert_eq!(pcm_stereo.sample_count, 0);
        // Double-free safety.
        ursula_engine_free_pcm(&mut pcm_stereo);
    }

    #[test]
    fn test_ffi_synth_options_abi_layout_and_offsets() {
        use core::mem::{align_of, offset_of, size_of};

        // Exact 64-bit C-ABI layout check (0 implicit padding bytes).
        assert_eq!(align_of::<UrsulaSynthOptions>(), 8);
        assert_eq!(size_of::<UrsulaSynthOptions>(), 160);

        assert_eq!(offset_of!(UrsulaSynthOptions, struct_size), 0);
        assert_eq!(offset_of!(UrsulaSynthOptions, mode), 8);
        assert_eq!(offset_of!(UrsulaSynthOptions, singer_id), 12);
        assert_eq!(offset_of!(UrsulaSynthOptions, lyrics), 16);
        assert_eq!(offset_of!(UrsulaSynthOptions, midi_csv), 24);
        assert_eq!(offset_of!(UrsulaSynthOptions, phonemes_score), 32);
        assert_eq!(offset_of!(UrsulaSynthOptions, vowel), 40);
        assert_eq!(offset_of!(UrsulaSynthOptions, lang), 48);
        assert_eq!(offset_of!(UrsulaSynthOptions, tempo), 56);
        assert_eq!(offset_of!(UrsulaSynthOptions, midi_note), 60);
        assert_eq!(offset_of!(UrsulaSynthOptions, dur_sec), 64);
        assert_eq!(offset_of!(UrsulaSynthOptions, breath), 68);
        assert_eq!(offset_of!(UrsulaSynthOptions, tension), 72);
        assert_eq!(offset_of!(UrsulaSynthOptions, clean_studio), 76);
        assert_eq!(offset_of!(UrsulaSynthOptions, chest), 80);
        assert_eq!(offset_of!(UrsulaSynthOptions, air), 84);
        assert_eq!(offset_of!(UrsulaSynthOptions, brightness), 88);
        assert_eq!(offset_of!(UrsulaSynthOptions, fry), 92);
        assert_eq!(offset_of!(UrsulaSynthOptions, seed), 96);
        assert_eq!(offset_of!(UrsulaSynthOptions, double_track), 104);
        assert_eq!(offset_of!(UrsulaSynthOptions, refine_steps), 108);
        assert_eq!(offset_of!(UrsulaSynthOptions, phase_mod_noise), 112);
        assert_eq!(offset_of!(UrsulaSynthOptions, _pad0), 116);
        assert_eq!(offset_of!(UrsulaSynthOptions, carrier_mode), 120);
        assert_eq!(offset_of!(UrsulaSynthOptions, physics_preset), 128);
        assert_eq!(offset_of!(UrsulaSynthOptions, shell_path), 136);
        assert_eq!(offset_of!(UrsulaSynthOptions, preset_id), 144);
        assert_eq!(offset_of!(UrsulaSynthOptions, prompt), 152);
    }

    #[test]
    fn test_ffi_synthesize_pcm_v2_guards_modes_carrier_physics_and_lang() {
        let engine = build_synthetic_engine_handle(None);
        let mut err = vec![0 as c_char; 256];
        let mut pcm = UrsulaPcmBuffer::empty();

        // 1. NULL guards
        assert_eq!(
            ursula_engine_synthesize_pcm_v2(
                &engine,
                ptr::null(),
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_NULL_PTR
        );
        let base_opts = UrsulaSynthOptions::default();
        assert_eq!(
            ursula_engine_synthesize_pcm_v2(
                &engine,
                &base_opts,
                ptr::null_mut(),
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_NULL_PTR
        );
        assert_eq!(
            ursula_engine_synthesize_pcm_v2(
                ptr::null(),
                &base_opts,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_NULL_PTR
        );

        // 2. Reject bad struct_size, non-zero _pad0, unknown mode, unknown carrier, unknown physics_preset, unknown lang.
        let bad_size = UrsulaSynthOptions {
            struct_size: std::mem::size_of::<UrsulaSynthOptions>() - 8,
            ..UrsulaSynthOptions::default()
        };
        assert_eq!(
            ursula_engine_synthesize_pcm_v2(
                &engine,
                &bad_size,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );
        assert!(buf_to_string(&err).contains("struct_size"));

        let bad_pad = UrsulaSynthOptions {
            _pad0: 1,
            ..UrsulaSynthOptions::default()
        };
        assert_eq!(
            ursula_engine_synthesize_pcm_v2(
                &engine,
                &bad_pad,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );
        assert!(buf_to_string(&err).contains("_pad0"));

        let bad_mode = UrsulaSynthOptions {
            mode: 99,
            ..UrsulaSynthOptions::default()
        };
        assert_eq!(
            ursula_engine_synthesize_pcm_v2(
                &engine,
                &bad_mode,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );

        let lyrics_en = CString::new("la la").unwrap();
        let midi_csv = CString::new("60,62").unwrap();
        let bad_carrier = CString::new("kazoo").unwrap();
        let opts_bad_carrier = UrsulaSynthOptions {
            lyrics: lyrics_en.as_ptr(),
            midi_csv: midi_csv.as_ptr(),
            carrier_mode: bad_carrier.as_ptr(),
            ..UrsulaSynthOptions::default()
        };
        assert_eq!(
            ursula_engine_synthesize_pcm_v2(
                &engine,
                &opts_bad_carrier,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );

        let bad_phys = CString::new("invalid_preset").unwrap();
        let opts_bad_phys = UrsulaSynthOptions {
            lyrics: lyrics_en.as_ptr(),
            midi_csv: midi_csv.as_ptr(),
            physics_preset: bad_phys.as_ptr(),
            ..UrsulaSynthOptions::default()
        };
        assert_eq!(
            ursula_engine_synthesize_pcm_v2(
                &engine,
                &opts_bad_phys,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );

        let bad_lang = CString::new("zz").unwrap();
        let opts_bad_lang = UrsulaSynthOptions {
            lyrics: lyrics_en.as_ptr(),
            midi_csv: midi_csv.as_ptr(),
            lang: bad_lang.as_ptr(),
            ..UrsulaSynthOptions::default()
        };
        assert_eq!(
            ursula_engine_synthesize_pcm_v2(
                &engine,
                &opts_bad_lang,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );

        // 3. Mode 0: Japanese lyrics + explicit lang="ja" + tempo<=0 (defaults to 100 BPM)
        //    + carrier_mode="brass" + phase_mod_noise=1 + physics_preset="operatic_ring".
        let lyrics_ja = CString::new("さくら さくら").unwrap();
        let lang_ja = CString::new("ja").unwrap();
        let carrier_brass = CString::new("brass").unwrap();
        let phys_ring = CString::new("operatic_ring").unwrap();
        let opts_m0 = UrsulaSynthOptions {
            mode: URSULA_MODE_SING_LYRICS,
            lyrics: lyrics_ja.as_ptr(),
            midi_csv: midi_csv.as_ptr(),
            lang: lang_ja.as_ptr(),
            tempo: 0.0, // <=0 -> defaults to 100.0 BPM
            phase_mod_noise: 1,
            carrier_mode: carrier_brass.as_ptr(),
            physics_preset: phys_ring.as_ptr(),
            ..UrsulaSynthOptions::default()
        };
        let mut pcm_m0 = UrsulaPcmBuffer::empty();
        let rc_m0 = ursula_engine_synthesize_pcm_v2(
            &engine,
            &opts_m0,
            &mut pcm_m0,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc_m0, URSULA_OK, "mode 0 err={}", buf_to_string(&err));
        assert_eq!(pcm_m0.channels, 1);
        assert_eq!(pcm_m0.sample_rate, 48_000);
        assert!(pcm_m0.sample_count > 0 && !pcm_m0.samples.is_null());

        // Compare against neutral physics preset to confirm physics_preset was applied in-place!
        let opts_m0_neutral = UrsulaSynthOptions {
            physics_preset: ptr::null(),
            ..opts_m0
        };
        let mut pcm_m0_neutral = UrsulaPcmBuffer::empty();
        assert_eq!(
            ursula_engine_synthesize_pcm_v2(
                &engine,
                &opts_m0_neutral,
                &mut pcm_m0_neutral,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_OK
        );
        assert_eq!(pcm_m0.sample_count, pcm_m0_neutral.sample_count);
        let s_ring = unsafe { std::slice::from_raw_parts(pcm_m0.samples, pcm_m0.sample_count) };
        let s_neu = unsafe {
            std::slice::from_raw_parts(pcm_m0_neutral.samples, pcm_m0_neutral.sample_count)
        };
        assert!(s_ring.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));
        let max_diff = s_ring
            .iter()
            .zip(s_neu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 1e-6,
            "operatic_ring physics_preset must alter v2 PCM output (max_diff={max_diff})"
        );

        // Pipe synthesized PCM directly into ursula_verify_pcm_json!
        let mut verify_buf = vec![0 as c_char; 2048];
        let rc_ver = ursula_verify_pcm_json(
            pcm_m0.samples,
            pcm_m0.sample_count,
            pcm_m0.sample_rate,
            pcm_m0.channels,
            verify_buf.as_mut_ptr(),
            verify_buf.len(),
        );
        assert_eq!(rc_ver, URSULA_OK);
        let ver_parsed = json::parse(&buf_to_string(&verify_buf)).expect("valid verify JSON");
        assert_eq!(ver_parsed.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(
            ver_parsed.get("sample_rate").and_then(JsonValue::as_u64),
            Some(48_000)
        );
        assert!(ver_parsed.get("echogram_status").and_then(JsonValue::as_str).is_some());

        ursula_engine_free_pcm(&mut pcm_m0);
        ursula_engine_free_pcm(&mut pcm_m0_neutral);

        // 4. Mode 1: explicit phonemes_score + double_track stereo + phase_mod_noise.
        let pscore = CString::new("sh ow 63 0.24; m iy 59 0.22").unwrap();
        let opts_m1 = UrsulaSynthOptions {
            mode: URSULA_MODE_SING_PHONEMES,
            phonemes_score: pscore.as_ptr(),
            double_track: 1,
            phase_mod_noise: 1,
            physics_preset: phys_ring.as_ptr(),
            ..UrsulaSynthOptions::default()
        };
        let mut pcm_m1 = UrsulaPcmBuffer::empty();
        let rc_m1 = ursula_engine_synthesize_pcm_v2(
            &engine,
            &opts_m1,
            &mut pcm_m1,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc_m1, URSULA_OK, "mode 1 err={}", buf_to_string(&err));
        assert_eq!(pcm_m1.channels, 2);
        assert!(pcm_m1.sample_count > 0 && pcm_m1.sample_count % 2 == 0);
        ursula_engine_free_pcm(&mut pcm_m1);

        // 5. Mode 2: play_note with vowel + carrier_mode="brass" + refine_steps=1.
        let vowel_aa = CString::new("aa").unwrap();
        let opts_m2 = UrsulaSynthOptions {
            mode: URSULA_MODE_PLAY_NOTE,
            vowel: vowel_aa.as_ptr(),
            midi_note: 64.0,
            dur_sec: 0.20,
            refine_steps: 1,
            carrier_mode: carrier_brass.as_ptr(),
            ..UrsulaSynthOptions::default()
        };
        let mut pcm_m2 = UrsulaPcmBuffer::empty();
        let rc_m2 = ursula_engine_synthesize_pcm_v2(
            &engine,
            &opts_m2,
            &mut pcm_m2,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc_m2, URSULA_OK, "mode 2 err={}", buf_to_string(&err));
        assert_eq!(pcm_m2.channels, 1);
        assert!(pcm_m2.sample_count > 0 && !pcm_m2.samples.is_null());
        ursula_engine_free_pcm(&mut pcm_m2);
    }

    #[test]
    fn test_ffi_verify_pcm_json_guards_truncation_and_metrics() {
        let sr = 48_000u32;
        let mut out = vec![0 as c_char; 2048];
        let dummy = [0.0f32; 16];

        // 1. NULL guards & zero-cap truncation safety
        assert_eq!(
            ursula_verify_pcm_json(dummy.as_ptr(), dummy.len(), sr, 1, ptr::null_mut(), 256),
            URSULA_ERR_NULL_PTR
        );
        let mut sentinel = [0x7Fi8 as c_char; 4];
        assert_eq!(
            ursula_verify_pcm_json(dummy.as_ptr(), dummy.len(), sr, 1, sentinel.as_mut_ptr(), 0),
            URSULA_ERR_BUFFER_TOO_SMALL
        );
        assert_eq!(sentinel, [0x7Fi8 as c_char; 4]);

        assert_eq!(
            ursula_verify_pcm_json(ptr::null(), 16, sr, 1, out.as_mut_ptr(), out.len()),
            URSULA_ERR_NULL_PTR
        );
        assert!(buf_to_string(&out).contains("NULL"));

        assert_eq!(
            ursula_verify_pcm_json(dummy.as_ptr(), dummy.len(), 0, 1, out.as_mut_ptr(), out.len()),
            URSULA_ERR_INVALID_ARG
        );
        assert_eq!(
            ursula_verify_pcm_json(dummy.as_ptr(), dummy.len(), sr, 3, out.as_mut_ptr(), out.len()),
            URSULA_ERR_INVALID_ARG
        );

        // 2. Truncation returns URSULA_ERR_BUFFER_TOO_SMALL and NUL-terminates cleanly
        let mut tiny = vec![0x55i8 as c_char; 24];
        let rc_trunc = ursula_verify_pcm_json(
            dummy.as_ptr(),
            dummy.len(),
            sr,
            1,
            tiny.as_mut_ptr(),
            tiny.len(),
        );
        assert_eq!(rc_trunc, URSULA_ERR_BUFFER_TOO_SMALL);
        assert_eq!(tiny[23], 0);
        assert_eq!(buf_to_string(&tiny).len(), 23);

        // 3. Full voiced stereo signal check
        let n = (sr / 2) as usize;
        let f0 = 220.0f64;
        let mut stereo = Vec::with_capacity(n * 2);
        let mut rng = crate::nn::Rng::new(0xB4EA_7401);
        let mut lp = 0.0f32;
        for i in 0..n {
            let t = i as f64 / sr as f64;
            let mut s = 0.0;
            for h in 1..=12 {
                s += (std::f64::consts::TAU * f0 * h as f64 * t).sin() / (h as f64);
            }
            let w = rng.randn();
            lp = 0.88 * lp + 0.12 * w;
            let sample = (0.3 * s) as f32 + 0.03 * lp;
            stereo.push(sample);
            stereo.push(sample);
        }
        stereo[0] = 0.99995;

        let rc_ok = ursula_verify_pcm_json(
            stereo.as_ptr(),
            stereo.len(),
            sr,
            2,
            out.as_mut_ptr(),
            out.len(),
        );
        assert_eq!(rc_ok, URSULA_OK);
        let parsed = json::parse(&buf_to_string(&out)).expect("strict RFC-8259 JSON");
        assert_eq!(parsed.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(parsed.get("channels").and_then(JsonValue::as_u64), Some(2));
        assert_eq!(parsed.get("clipped_samples").and_then(JsonValue::as_u64), Some(1));
        let med_f0 = parsed.get("median_f0_hz").and_then(JsonValue::as_f64).unwrap();
        assert!((med_f0 - f0).abs() < 2.0, "expected ~220 Hz, got {med_f0}");
        assert_eq!(
            parsed.get("echogram_status").and_then(JsonValue::as_str),
            Some("CLEAN")
        );
        let void_score = parsed
            .get("echogram_void_score")
            .and_then(JsonValue::as_f64)
            .unwrap();
        assert!((0.0..=100.0).contains(&void_score) && void_score > 70.0);
    }

    #[test]
    fn test_ffi_stream_create_push_flush_destroy() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<UrsulaEngineHandle>();
        assert_send_sync::<UrsulaStreamHandle>();

        let mut err = vec![0 as c_char; 256];
        let mut pcm = UrsulaPcmBuffer::empty();

        // 1. NULL & invalid argument safety.
        ursula_stream_destroy(ptr::null_mut());
        let bad_null = ursula_stream_create(
            ptr::null(),
            8,
            2,
            ptr::null(),
            0,
            42,
            err.as_mut_ptr(),
            err.len(),
        );
        assert!(bad_null.is_null());
        assert!(buf_to_string(&err).contains("NULL"));

        let engine_for_err = build_synthetic_engine_handle(None);
        let bad_carrier = CString::new("kazoo").unwrap();
        let bad_c_stream = ursula_stream_create(
            &engine_for_err,
            8,
            2,
            bad_carrier.as_ptr(),
            0,
            42,
            err.as_mut_ptr(),
            err.len(),
        );
        assert!(bad_c_stream.is_null());
        assert!(!buf_to_string(&err).is_empty());

        assert_eq!(
            ursula_stream_push(
                ptr::null_mut(),
                ptr::null(),
                ptr::null(),
                0,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_NULL_PTR
        );
        assert_eq!(
            ursula_stream_flush(ptr::null_mut(), &mut pcm, err.as_mut_ptr(), err.len()),
            URSULA_ERR_NULL_PTR
        );

        // 2. Create stream from boxed engine, then destroy engine immediately to prove
        //    Arc<VoxVocosModel> ownership keeps stream valid independently.
        let engine_box = Box::new(build_synthetic_engine_handle(None));
        let vocoder_clone = Arc::clone(&engine_box.vocoder);
        let n_mels = vocoder_clone.header.n_mels;
        let hop = vocoder_clone.header.hop_length;
        let sr = vocoder_clone.header.sample_rate as u32;
        let carrier_brass = CString::new("brass").unwrap();

        let stream = ursula_stream_create(
            &*engine_box,
            8,
            2,
            carrier_brass.as_ptr(),
            1,
            777,
            err.as_mut_ptr(),
            err.len(),
        );
        assert!(!stream.is_null(), "err={}", buf_to_string(&err));
        drop(engine_box);

        // NULL out_pcm and NULL mel/f0 with n_frames > 0 rejected cleanly.
        let dummy_mel = vec![-5.0f32; n_mels * 2];
        let dummy_f0 = vec![220.0f32; 2];
        assert_eq!(
            ursula_stream_push(
                stream,
                dummy_mel.as_ptr(),
                dummy_f0.as_ptr(),
                2,
                ptr::null_mut(),
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_NULL_PTR
        );
        assert_eq!(
            ursula_stream_push(
                stream,
                ptr::null(),
                dummy_f0.as_ptr(),
                2,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_NULL_PTR
        );
        assert_eq!(
            ursula_stream_push(
                stream,
                dummy_mel.as_ptr(),
                ptr::null(),
                2,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_NULL_PTR
        );
        assert_eq!(
            ursula_stream_flush(stream, ptr::null_mut(), err.as_mut_ptr(), err.len()),
            URSULA_ERR_NULL_PTR
        );

        // Zero-frame push is a safe no-op returning empty PCM.
        assert_eq!(
            ursula_stream_push(
                stream,
                ptr::null(),
                ptr::null(),
                0,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_OK
        );
        assert!(pcm.samples.is_null());
        assert_eq!(pcm.sample_count, 0);
        assert_eq!(pcm.sample_rate, sr);
        assert_eq!(pcm.channels, 1);

        // 3. Push 20 frames across variable chunk sizes and verify bit-exact parity
        //    with Rust StreamingVocosOwned.
        let total_frames = 20usize;
        let full_f0: Vec<f32> = (0..total_frames)
            .map(|t| 210.0 + 3.5 * (t as f32))
            .collect();
        let mut full_mel = vec![0.0f32; n_mels * total_frames];
        for m in 0..n_mels {
            for t in 0..total_frames {
                full_mel[m * total_frames + t] = -5.0 + 0.1 * (m as f32) + 0.02 * (t as f32);
            }
        }

        let mut ref_stream = StreamingVocosOwned::new(
            vocoder_clone,
            StreamingVocosConfig {
                left_ctx: 8,
                right_ctx: 2,
                carrier_mode: VocoderCarrierMode::Brass,
                flag_or_mask: FLAG_PHASE_MOD_NOISE,
                seed: 777,
                finish: None,
            },
        );
        let mut ffi_pcm_all = Vec::new();
        let mut ref_pcm_all = Vec::new();

        let chunks = [1usize, 3, 5, 4, 7];
        let mut offset = 0usize;
        for &c in &chunks {
            let mut mel_chunk = vec![0.0f32; n_mels * c];
            for m in 0..n_mels {
                for t in 0..c {
                    mel_chunk[m * c + t] = full_mel[m * total_frames + offset + t];
                }
            }
            let f0_chunk = &full_f0[offset..offset + c];
            offset += c;

            let mut out = UrsulaPcmBuffer::empty();
            let rc = ursula_stream_push(
                stream,
                mel_chunk.as_ptr(),
                f0_chunk.as_ptr(),
                c,
                &mut out,
                err.as_mut_ptr(),
                err.len(),
            );
            assert_eq!(rc, URSULA_OK, "push err={}", buf_to_string(&err));
            assert_eq!(out.sample_rate, sr);
            assert_eq!(out.channels, 1);
            if out.sample_count > 0 {
                assert!(!out.samples.is_null());
                let s = unsafe { std::slice::from_raw_parts(out.samples, out.sample_count) };
                ffi_pcm_all.extend_from_slice(s);
            }
            ursula_engine_free_pcm(&mut out);

            let ref_chunk = ref_stream
                .push_frames(&mel_chunk, f0_chunk)
                .expect("ref push");
            ref_pcm_all.extend(ref_chunk.into_iter().map(clamp_pcm_sample));
        }

        let mut flush_out = UrsulaPcmBuffer::empty();
        let rc_flush =
            ursula_stream_flush(stream, &mut flush_out, err.as_mut_ptr(), err.len());
        assert_eq!(rc_flush, URSULA_OK, "flush err={}", buf_to_string(&err));
        if flush_out.sample_count > 0 {
            let s =
                unsafe { std::slice::from_raw_parts(flush_out.samples, flush_out.sample_count) };
            ffi_pcm_all.extend_from_slice(s);
        }
        ursula_engine_free_pcm(&mut flush_out);

        let ref_tail = ref_stream.flush().expect("ref flush");
        ref_pcm_all.extend(ref_tail.into_iter().map(clamp_pcm_sample));

        assert_eq!(ffi_pcm_all.len(), total_frames * hop);
        assert_eq!(ffi_pcm_all, ref_pcm_all);
        assert!(ffi_pcm_all
            .iter()
            .all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));

        // Second flush is an empty no-op; pushing after flush returns URSULA_ERR_SYNTH.
        let mut flush_again = UrsulaPcmBuffer::empty();
        assert_eq!(
            ursula_stream_flush(stream, &mut flush_again, err.as_mut_ptr(), err.len()),
            URSULA_OK
        );
        assert_eq!(flush_again.sample_count, 0);
        assert!(flush_again.samples.is_null());

        let rc_post_flush = ursula_stream_push(
            stream,
            dummy_mel.as_ptr(),
            dummy_f0.as_ptr(),
            2,
            &mut pcm,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc_post_flush, URSULA_ERR_SYNTH);

        ursula_stream_destroy(stream);
    }

    fn build_synthetic_svc_engine_handle() -> UrsulaEngineHandle {
        use crate::nn::{Conv1d, LayerNorm};
        use crate::svc::{SVC_HOP_LENGTH, SVC_N_FFT, SVC_N_MELS, SVC_SAMPLE_RATE};
        use crate::vocos::{
            ConvNeXtBlock, DepthwiseConv1d, Linear, VoxVocosHeader, FLAG_CARRIER_COVERAGE_MASK,
            FLAG_NOISE_RESIDUAL_WEIGHT, VOCOS_LN_EPS,
        };

        let mut base = build_synthetic_engine_handle(None);
        let n_mels = SVC_N_MELS;
        let dim = 16usize;
        let hidden_dim = 32usize;
        let n_fft = SVC_N_FFT;
        let n_bins = n_fft / 2 + 1;
        let vh = VoxVocosHeader {
            n_mels,
            dim,
            hidden_dim,
            n_blocks: 1,
            dw_kernel: 7,
            embed_kernel: 7,
            n_fft,
            hop_length: SVC_HOP_LENGTH,
            sample_rate: SVC_SAMPLE_RATE,
            n_harmonics: 16,
            in_channels: n_mels + 2,
            head_out_dim: 4 * n_bins,
            flags: FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT,
            reserved: 0,
        };
        let make_ln = |ch: usize| LayerNorm {
            channels: ch,
            eps: VOCOS_LN_EPS,
            weight: vec![1.0; ch],
            bias: vec![0.0; ch],
        };
        let make_lin = |i: usize, o: usize| Linear {
            in_features: i,
            out_features: o,
            weight: vec![0.01; o * i],
            bias: vec![0.0; o],
        };
        let mut head = make_lin(dim, vh.head_out_dim);
        for b in 0..n_bins {
            head.bias[b] = -1.5;
            head.bias[2 * n_bins + b] = -4.5;
        }
        base.vocoder = Arc::new(VoxVocosModel {
            mel_mean: vec![-5.0; n_mels],
            mel_std: vec![2.0; n_mels],
            embed_conv: Conv1d {
                c_in: vh.in_channels,
                c_out: dim,
                kernel_size: vh.embed_kernel,
                stride: 1,
                padding: vh.embed_kernel / 2,
                dilation: 1,
                weight: vec![0.01; dim * vh.in_channels * vh.embed_kernel],
                bias: vec![0.0; dim],
            },
            embed_norm: make_ln(dim),
            blocks: vec![ConvNeXtBlock {
                dwconv: DepthwiseConv1d {
                    channels: dim,
                    kernel_size: vh.dw_kernel,
                    padding: vh.dw_kernel / 2,
                    weight: vec![0.01; dim * vh.dw_kernel],
                    bias: vec![0.0; dim],
                },
                norm: make_ln(dim),
                pwconv1: make_lin(dim, hidden_dim),
                pwconv2: make_lin(hidden_dim, dim),
                gamma: vec![0.1; dim],
            }],
            final_norm: make_ln(dim),
            head,
            header: vh,
        });
        base
    }

    #[test]
    fn test_ffi_svc_pcm_guards_and_conversion() {
        let engine = build_synthetic_svc_engine_handle();
        let mut err = vec![0 as c_char; 256];

        let sr = 48_000u32;
        let n_frames = 30usize; // 0.15 s
        let n_samples = n_frames * crate::svc::SVC_HOP_LENGTH;
        let input: Vec<f32> = (0..n_samples)
            .map(|i| {
                let t = (i as f64) / (sr as f64);
                let mut acc = 0.0;
                for h in 1..=6 {
                    acc += (std::f64::consts::TAU * 220.0 * (h as f64) * t).sin() / (h as f64);
                }
                (0.28 * acc) as f32
            })
            .collect();

        // 1. NULL & argument validation guards.
        assert_eq!(
            ursula_svc_pcm(
                &engine,
                input.as_ptr(),
                input.len(),
                sr,
                0.0,
                0.0,
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                42,
                ptr::null_mut(),
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_NULL_PTR
        );

        let mut pcm = UrsulaPcmBuffer {
            samples: ptr::NonNull::dangling().as_ptr(),
            sample_count: 12,
            sample_rate: 44_100,
            channels: 2,
        };
        assert_eq!(
            ursula_svc_pcm(
                ptr::null(),
                input.as_ptr(),
                input.len(),
                sr,
                0.0,
                0.0,
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                42,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_NULL_PTR
        );
        assert!(pcm.samples.is_null() && pcm.sample_count == 0);

        assert_eq!(
            ursula_svc_pcm(
                &engine,
                ptr::null(),
                input.len(),
                sr,
                0.0,
                0.0,
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                42,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_NULL_PTR
        );
        assert_eq!(
            ursula_svc_pcm(
                &engine,
                input.as_ptr(),
                0,
                sr,
                0.0,
                0.0,
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                42,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );
        assert_eq!(
            ursula_svc_pcm(
                &engine,
                input.as_ptr(),
                input.len(),
                0,
                0.0,
                0.0,
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                42,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );
        assert_eq!(
            ursula_svc_pcm(
                &engine,
                input.as_ptr(),
                input.len(),
                sr,
                f32::NAN,
                0.0,
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                42,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );

        let bad_carrier = CString::new("kazoo").unwrap();
        assert_eq!(
            ursula_svc_pcm(
                &engine,
                input.as_ptr(),
                input.len(),
                sr,
                0.0,
                0.0,
                bad_carrier.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                42,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );
        let bad_phys = CString::new("not_a_preset").unwrap();
        assert_eq!(
            ursula_svc_pcm(
                &engine,
                input.as_ptr(),
                input.len(),
                sr,
                0.0,
                0.0,
                ptr::null(),
                0,
                bad_phys.as_ptr(),
                ptr::null(),
                ptr::null(),
                42,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );

        // 2. Neutral hum-to-sing conversion.
        let mut pcm_base = UrsulaPcmBuffer::empty();
        let rc_base = ursula_svc_pcm(
            &engine,
            input.as_ptr(),
            input.len(),
            sr,
            0.0,
            0.0,
            ptr::null(),
            0,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            42,
            &mut pcm_base,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc_base, URSULA_OK, "svc base err={}", buf_to_string(&err));
        assert_eq!(pcm_base.channels, 1);
        assert_eq!(pcm_base.sample_rate, 48_000);
        assert_eq!(pcm_base.sample_count, n_samples);
        assert!(!pcm_base.samples.is_null());

        // 3. Hum-to-instrument conversion with pitch/formant shift + brass carrier + phase_mod_noise + physics + prompt.
        let carrier_brass = CString::new("brass").unwrap();
        let phys_silk = CString::new("vocal_silk").unwrap();
        let prompt_bright = CString::new("bright").unwrap();
        let mut pcm_brass = UrsulaPcmBuffer::empty();
        let rc_brass = ursula_svc_pcm(
            &engine,
            input.as_ptr(),
            input.len(),
            sr,
            5.0,
            2.0,
            carrier_brass.as_ptr(),
            1,
            phys_silk.as_ptr(),
            ptr::null(),
            prompt_bright.as_ptr(),
            123,
            &mut pcm_brass,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc_brass, URSULA_OK, "svc brass err={}", buf_to_string(&err));
        assert_eq!(pcm_brass.channels, 1);
        assert_eq!(pcm_brass.sample_rate, 48_000);
        assert_eq!(pcm_brass.sample_count, n_samples);

        let base_s = unsafe { std::slice::from_raw_parts(pcm_base.samples, pcm_base.sample_count) };
        let brass_s =
            unsafe { std::slice::from_raw_parts(pcm_brass.samples, pcm_brass.sample_count) };
        assert!(base_s.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));
        assert!(brass_s.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));
        let max_diff = base_s
            .iter()
            .zip(brass_s.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff > 1e-4,
            "pitched brass SVC output must differ from neutral baseline (max_diff={max_diff})"
        );

        ursula_engine_free_pcm(&mut pcm_base);
        ursula_engine_free_pcm(&mut pcm_brass);
    }

    #[test]
    fn test_ffi_synthesize_pcm_v2_morph_guards_parity_and_xy_glide() {
        use crate::g2p::phoneme_to_id;

        // Frozen ABI size invariant.
        assert_eq!(std::mem::size_of::<UrsulaSynthOptions>(), 160);

        // Give anchor vowels distinct embeddings so 2D bilinear XY morphing produces measurable deltas.
        let mut engine = build_synthetic_engine_handle(None);
        let ph_dim = engine.flow.header.ph_dim;
        for (ph, vec_vals) in [
            ("aa", [1.0f32, -0.5, 0.25, -0.75]),
            ("iy", [-1.0f32, 0.8, -0.4, 0.9]),
            ("eh", [0.4f32, 1.0, -0.9, 0.2]),
            ("uw", [-0.6f32, -0.9, 1.0, 0.6]),
        ] {
            if let Some(id) = phoneme_to_id(ph) {
                let start = id * ph_dim;
                engine.flow.phoneme_emb[start..start + ph_dim].copy_from_slice(&vec_vals);
            }
        }
        for (i, w) in engine.flow.in_proj.weight.iter_mut().enumerate() {
            *w = if i % 2 == 0 { 0.25 } else { -0.2 };
        }
        for (i, w) in engine.flow.base_mel_head.weight.iter_mut().enumerate() {
            *w = if i % 3 == 0 { 0.3 } else { -0.15 };
        }
        // With uniform weights the fixture is unvoiced and its vocoder phase is all zeros
        // (silence, up to rounding): voice every frame and give it a constant phase.
        engine.flow.pros_head.bias[2] = 1.0;
        let vocoder = Arc::get_mut(&mut engine.vocoder).expect("fresh engine owns its vocoder");
        let n_bins = vocoder.header.n_bins();
        vocoder.head.bias[2 * n_bins..3 * n_bins].fill(1.0);

        let mut err = vec![0 as c_char; 256];
        let mut pcm = UrsulaPcmBuffer::empty();
        let vowel_aa = CString::new("aa").unwrap();
        let opts = UrsulaSynthOptions {
            mode: URSULA_MODE_PLAY_NOTE,
            vowel: vowel_aa.as_ptr(),
            midi_note: 60.0,
            dur_sec: 0.20,
            seed: 42,
            ..UrsulaSynthOptions::default()
        };

        // 1. NULL & non-finite guards.
        assert_eq!(
            ursula_engine_synthesize_pcm_v2_morph(
                &engine,
                &opts,
                0,
                0.0,
                0.0,
                0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                ptr::null_mut(),
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_NULL_PTR
        );
        assert_eq!(
            ursula_engine_synthesize_pcm_v2_morph(
                ptr::null(),
                &opts,
                0,
                0.0,
                0.0,
                0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_NULL_PTR
        );
        assert_eq!(
            ursula_engine_synthesize_pcm_v2_morph(
                &engine,
                &opts,
                1,
                f32::NAN,
                0.0,
                0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );
        assert_eq!(
            ursula_engine_synthesize_pcm_v2_morph(
                &engine,
                &opts,
                1,
                0.0,
                0.0,
                1,
                0.5,
                f32::INFINITY,
                1.0,
                0.0,
                0.0,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );
        assert_eq!(
            ursula_engine_synthesize_pcm_v2_morph(
                &engine,
                &opts,
                0,
                0.0,
                0.0,
                0,
                0.0,
                0.0,
                f32::NAN,
                0.0,
                0.0,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );
        assert_eq!(
            ursula_engine_synthesize_pcm_v2_morph(
                &engine,
                &opts,
                0,
                0.0,
                0.0,
                0,
                0.0,
                0.0,
                1.0,
                0.0,
                f32::NEG_INFINITY,
                &mut pcm,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_ERR_INVALID_ARG
        );

        // 2. Zero-morph matches ursula_engine_synthesize_pcm_v2 bit-for-bit.
        let mut pcm_v2 = UrsulaPcmBuffer::empty();
        assert_eq!(
            ursula_engine_synthesize_pcm_v2(
                &engine,
                &opts,
                &mut pcm_v2,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_OK
        );
        let mut pcm_nomorph = UrsulaPcmBuffer::empty();
        assert_eq!(
            ursula_engine_synthesize_pcm_v2_morph(
                &engine,
                &opts,
                0,
                0.0,
                0.0,
                0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                &mut pcm_nomorph,
                err.as_mut_ptr(),
                err.len(),
            ),
            URSULA_OK
        );
        assert_eq!(pcm_v2.sample_count, pcm_nomorph.sample_count);
        let s_v2 = unsafe { std::slice::from_raw_parts(pcm_v2.samples, pcm_v2.sample_count) };
        let s_nm =
            unsafe { std::slice::from_raw_parts(pcm_nomorph.samples, pcm_nomorph.sample_count) };
        assert_eq!(s_v2, s_nm, "zero-morph must match v2 bit-for-bit");

        // 3. 2D XY vowel glide (0,0)->(1,1) + pitch-bend 0->+200 cents alters output cleanly.
        let mut pcm_morph = UrsulaPcmBuffer::empty();
        let rc_morph = ursula_engine_synthesize_pcm_v2_morph(
            &engine,
            &opts,
            1,
            0.0,
            0.0,
            1,
            1.0,
            1.0,
            1.0,
            0.0,
            200.0,
            &mut pcm_morph,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc_morph, URSULA_OK, "morph err={}", buf_to_string(&err));
        assert_eq!(pcm_morph.channels, 1);
        assert_eq!(pcm_morph.sample_count, pcm_v2.sample_count);
        let s_m =
            unsafe { std::slice::from_raw_parts(pcm_morph.samples, pcm_morph.sample_count) };
        assert!(s_m.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));
        let morph_diff = s_v2
            .iter()
            .zip(s_m.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            morph_diff > 1e-5,
            "XY vowel glide + pitch-bend must alter synthesized PCM (diff={morph_diff})"
        );

        // 4. Stereo double_track with continuous morph also succeeds cleanly.
        let opts_stereo = UrsulaSynthOptions {
            double_track: 1,
            ..opts
        };
        let mut pcm_morph_st = UrsulaPcmBuffer::empty();
        let rc_st = ursula_engine_synthesize_pcm_v2_morph(
            &engine,
            &opts_stereo,
            1,
            0.2,
            0.8,
            1,
            0.9,
            0.1,
            0.75,
            -100.0,
            100.0,
            &mut pcm_morph_st,
            err.as_mut_ptr(),
            err.len(),
        );
        assert_eq!(rc_st, URSULA_OK, "stereo morph err={}", buf_to_string(&err));
        assert_eq!(pcm_morph_st.channels, 2);
        assert!(pcm_morph_st.sample_count > 0 && pcm_morph_st.sample_count % 2 == 0);

        ursula_engine_free_pcm(&mut pcm_v2);
        ursula_engine_free_pcm(&mut pcm_nomorph);
        ursula_engine_free_pcm(&mut pcm_morph);
        ursula_engine_free_pcm(&mut pcm_morph_st);
    }

    #[test]
    fn test_ffi_pcm_to_wav16_guards_probe_and_exact_riff_parity() {
        let samples = [
            -1.5f32,
            -1.0,
            -0.5,
            0.0,
            0.5,
            1.0,
            1.5,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let sr = 48_000u32;
        let channels = 2u32;
        let expected_size = 44 + samples.len() * 2;
        let mut written = 999usize;

        // 1. Null & invalid argument guards.
        assert_eq!(
            ursula_pcm_to_wav16(
                samples.as_ptr(),
                samples.len(),
                sr,
                channels,
                ptr::null_mut(),
                0,
                ptr::null_mut(),
            ),
            URSULA_ERR_NULL_PTR
        );
        assert_eq!(
            ursula_pcm_to_wav16(
                samples.as_ptr(),
                samples.len(),
                0,
                channels,
                ptr::null_mut(),
                0,
                &mut written,
            ),
            URSULA_ERR_INVALID_ARG
        );
        assert_eq!(written, 0);
        assert_eq!(
            ursula_pcm_to_wav16(
                samples.as_ptr(),
                samples.len(),
                sr,
                0,
                ptr::null_mut(),
                0,
                &mut written,
            ),
            URSULA_ERR_INVALID_ARG
        );
        assert_eq!(
            ursula_pcm_to_wav16(
                samples.as_ptr(),
                samples.len() - 1, // odd sample count for stereo
                sr,
                2,
                ptr::null_mut(),
                0,
                &mut written,
            ),
            URSULA_ERR_INVALID_ARG
        );
        assert_eq!(
            ursula_pcm_to_wav16(
                ptr::null(),
                samples.len(),
                sr,
                channels,
                ptr::null_mut(),
                0,
                &mut written,
            ),
            URSULA_ERR_NULL_PTR
        );

        // 2. Size probe with NULL out_bytes -> URSULA_ERR_BUFFER_TOO_SMALL + *out_written == needed.
        assert_eq!(
            ursula_pcm_to_wav16(
                samples.as_ptr(),
                samples.len(),
                sr,
                channels,
                ptr::null_mut(),
                0,
                &mut written,
            ),
            URSULA_ERR_BUFFER_TOO_SMALL
        );
        assert_eq!(written, expected_size);

        // Undersized non-null buffer -> URSULA_ERR_BUFFER_TOO_SMALL without touching bytes.
        let mut small = vec![0xAAu8; expected_size - 1];
        written = 0;
        assert_eq!(
            ursula_pcm_to_wav16(
                samples.as_ptr(),
                samples.len(),
                sr,
                channels,
                small.as_mut_ptr(),
                small.len(),
                &mut written,
            ),
            URSULA_ERR_BUFFER_TOO_SMALL
        );
        assert_eq!(written, expected_size);
        assert!(small.iter().all(|&b| b == 0xAA));

        // 3. Empty 0-sample WAV (samples == NULL, sample_count == 0) writes valid 44-byte header.
        let mut empty_wav = vec![0u8; 44];
        written = 0;
        assert_eq!(
            ursula_pcm_to_wav16(
                ptr::null(),
                0,
                sr,
                1,
                empty_wav.as_mut_ptr(),
                empty_wav.len(),
                &mut written,
            ),
            URSULA_OK
        );
        assert_eq!(written, 44);
        assert_eq!(&empty_wav[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(empty_wav[4..8].try_into().unwrap()), 36);
        assert_eq!(&empty_wav[8..12], b"WAVE");
        assert_eq!(&empty_wav[36..40], b"data");
        assert_eq!(u32::from_le_bytes(empty_wav[40..44].try_into().unwrap()), 0);

        // 4. Full encode matches wav.rs::write_wav_format(..., WavFormat::Pcm16) byte-for-byte!
        let mut wav_buf = vec![0u8; expected_size];
        written = 0;
        assert_eq!(
            ursula_pcm_to_wav16(
                samples.as_ptr(),
                samples.len(),
                sr,
                channels,
                wav_buf.as_mut_ptr(),
                wav_buf.len(),
                &mut written,
            ),
            URSULA_OK
        );
        assert_eq!(written, expected_size);

        // Explicit RIFF/WAVE header verification.
        assert_eq!(&wav_buf[0..4], b"RIFF");
        assert_eq!(
            u32::from_le_bytes(wav_buf[4..8].try_into().unwrap()),
            (36 + samples.len() * 2) as u32
        );
        assert_eq!(&wav_buf[8..12], b"WAVE");
        assert_eq!(&wav_buf[12..16], b"fmt ");
        assert_eq!(u32::from_le_bytes(wav_buf[16..20].try_into().unwrap()), 16);
        assert_eq!(u16::from_le_bytes(wav_buf[20..22].try_into().unwrap()), 1); // PCM
        assert_eq!(u16::from_le_bytes(wav_buf[22..24].try_into().unwrap()), 2); // stereo
        assert_eq!(u32::from_le_bytes(wav_buf[24..28].try_into().unwrap()), sr);
        assert_eq!(
            u32::from_le_bytes(wav_buf[28..32].try_into().unwrap()),
            sr * 4
        ); // byte_rate
        assert_eq!(u16::from_le_bytes(wav_buf[32..34].try_into().unwrap()), 4); // block_align
        assert_eq!(u16::from_le_bytes(wav_buf[34..36].try_into().unwrap()), 16); // bits_per_sample
        assert_eq!(&wav_buf[36..40], b"data");
        assert_eq!(
            u32::from_le_bytes(wav_buf[40..44].try_into().unwrap()),
            (samples.len() * 2) as u32
        );

        let tmp_wav = std::env::temp_dir().join(format!(
            "ursula_ffi_wav16_parity_{}.wav",
            std::process::id()
        ));
        crate::wav::write_wav_format(&tmp_wav, &samples, channels as u16, sr, WavFormat::Pcm16)
            .expect("write reference wav");
        let ref_bytes = fs::read(&tmp_wav).expect("read reference wav");
        let _ = fs::remove_file(&tmp_wav);
        assert_eq!(
            wav_buf, ref_bytes,
            "ursula_pcm_to_wav16 must match wav.rs PCM16 output byte-for-byte"
        );
    }

    #[test]
    fn test_ffi_npc_parse_voice_dna_and_viseme_exports() {
        // 1. ursula_npc_parse_json null guards + buffer-too-small + valid roundtrip
        let mut out_buf = vec![0 as c_char; 4096];
        assert_eq!(
            ursula_npc_parse_json(ptr::null(), out_buf.as_mut_ptr(), out_buf.len()),
            URSULA_ERR_NULL_PTR
        );
        let script = CString::new(
            "Greetings! [sigh] ♪[mood=tavern bpm=96] Pour the ale ♪",
        )
        .unwrap();
        assert_eq!(
            ursula_npc_parse_json(script.as_ptr(), ptr::null_mut(), 0),
            URSULA_ERR_NULL_PTR
        );
        let mut tiny_buf = vec![0 as c_char; 16];
        assert_eq!(
            ursula_npc_parse_json(script.as_ptr(), tiny_buf.as_mut_ptr(), tiny_buf.len()),
            URSULA_ERR_BUFFER_TOO_SMALL
        );
        let n_written = ursula_npc_parse_json(script.as_ptr(), out_buf.as_mut_ptr(), out_buf.len());
        assert!(n_written > 0, "expected positive JSON length, got {n_written}");
        let json_str = buf_to_string(&out_buf);
        assert_eq!(json_str.len(), n_written as usize);
        let parsed = json::parse(&json_str).expect("valid JSON from ursula_npc_parse_json");
        assert_eq!(parsed.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(parsed.get("has_singing").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(parsed.get("speak_count").and_then(JsonValue::as_u64), Some(1));
        assert_eq!(parsed.get("sing_count").and_then(JsonValue::as_u64), Some(1));

        // 2. ursula_voice_dna_extract_from_pcm null guards + undersized + valid URSDNA1 roundtrip
        let sr = 48_000u32;
        let pcm: Vec<f32> = (0..sr as usize)
            .map(|i| {
                let t = i as f32 / sr as f32;
                0.4 * (std::f32::consts::TAU * 196.0 * t).sin()
                    + 0.15 * (std::f32::consts::TAU * 392.0 * t).sin()
            })
            .collect();
        let name = CString::new("ffi_npc").unwrap();
        let mut dna_buf = vec![0u8; 4096];
        assert_eq!(
            ursula_voice_dna_extract_from_pcm(
                name.as_ptr(),
                ptr::null(),
                pcm.len(),
                sr,
                dna_buf.as_mut_ptr(),
                dna_buf.len(),
            ),
            URSULA_ERR_NULL_PTR
        );
        assert_eq!(
            ursula_voice_dna_extract_from_pcm(
                name.as_ptr(),
                pcm.as_ptr(),
                pcm.len(),
                sr,
                ptr::null_mut(),
                dna_buf.len(),
            ),
            URSULA_ERR_NULL_PTR
        );
        let mut too_small_dna = vec![0u8; 16];
        assert_eq!(
            ursula_voice_dna_extract_from_pcm(
                name.as_ptr(),
                pcm.as_ptr(),
                pcm.len(),
                sr,
                too_small_dna.as_mut_ptr(),
                too_small_dna.len(),
            ),
            URSULA_ERR_BUFFER_TOO_SMALL
        );
        let dna_len = ursula_voice_dna_extract_from_pcm(
            name.as_ptr(),
            pcm.as_ptr(),
            pcm.len(),
            sr,
            dna_buf.as_mut_ptr(),
            dna_buf.len(),
        );
        assert!(dna_len > 0, "expected positive URSDNA1 len, got {dna_len}");
        let dna = crate::voice_dna::VoiceDNA::from_bytes(&dna_buf[..dna_len as usize])
            .expect("URSDNA1 buffer must verify cleanly");
        assert_eq!(dna.name, "ffi_npc");

        // 3. ursula_arpabet_to_viseme_id null safety + exact 0..=14 IDs
        assert_eq!(ursula_arpabet_to_viseme_id(ptr::null()), 0);
        for (ph, expected) in [
            ("sil", 0u8),
            ("p", 1u8),
            ("f", 2u8),
            ("th", 3u8),
            ("t", 4u8),
            ("k", 5u8),
            ("sh", 6u8),
            ("s", 7u8),
            ("n", 8u8),
            ("r", 9u8),
            ("AA1", 10u8),
            ("iy", 11u8),
            ("eh", 12u8),
            ("ow", 13u8),
            ("uw", 14u8),
        ] {
            let c_ph = CString::new(ph).unwrap();
            let got = ursula_arpabet_to_viseme_id(c_ph.as_ptr());
            assert_eq!(got, expected, "viseme mismatch for {ph}");
            assert!(got <= 14);
        }
    }
}
