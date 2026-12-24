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

use std::env;
use std::ffi::{c_char, CStr};
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::ptr;

use crate::flow::align_lyrics_and_midi;
use crate::flow2::{Flow2Params, VoxFlow2Model};
use crate::json::{self, Value as JsonValue};
use crate::presets::{self, PresetVault, SliderState};
use crate::shell::{clone_shell_from_wav, load_shell};
use crate::vocos::VoxVocosModel;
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

const DEFAULT_PRESETS_REL_PATH: &str = "models/presets/ursula_presets_v1.json";

/// Static NUL-terminated engine version string (never dangling).
static URSULA_VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
static URSULA_FALLBACK_VERSION_CSTR: &[u8] = b"0.0.0\0";

/// Opaque in-memory handle holding preloaded `VOXFLOW2` acoustic + `VOXVOC01`/`VOXVOC02` vocoder
/// weights so consecutive renders execute with 0 ms model-reload overhead.
pub struct UrsulaEngineHandle {
    flow: VoxFlow2Model,
    vocoder: VoxVocosModel,
    model_dir: Option<PathBuf>,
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
            vocoder,
            model_dir,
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
    // SAFETY: Checked non-null; caller guarantees handle is live for the duration of the call.
    let engine = unsafe { &*handle };

    let lyrics_str = read_required_cstr(lyrics, "lyrics")?;
    let midi_str = read_required_cstr(midi_csv, "midi_csv")?;
    let out_wav_str = read_required_cstr(out_wav_path, "out_wav_path")?;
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
    if !tempo.is_finite() || tempo <= 0.0 {
        return Err((
            URSULA_ERR_INVALID_ARG,
            format!("tempo must be finite and > 0 (got {tempo})"),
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

    let score = align_lyrics_and_midi(lyrics_str, midi_str, tempo.max(20.0))
        .map_err(|e| (URSULA_ERR_INVALID_ARG, e))?;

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
        let vault_path = resolve_presets_vault_path(engine.model_dir.as_deref())
            .map_err(|e| (URSULA_ERR_MODEL_LOAD, e))?;
        let vault = PresetVault::load_from_file(&vault_path)
            .map_err(|e| (URSULA_ERR_MODEL_LOAD, e))?;
        let preset = vault.find_by_id_or_name(pid).ok_or_else(|| {
            (
                URSULA_ERR_MODEL_LOAD,
                format!("unknown preset '{pid}' in '{}'", vault_path.display()),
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
            refine_steps: 8,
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

    let sliders = if let Some(p_str) = prompt_opt {
        presets::compile_prompt_to_sliders(&base_sliders, p_str).0
    } else {
        base_sliders.clamped()
    };

    let params = Flow2Params {
        singer_id: sid,
        singer_blend,
        seed: 42,
        breath: sliders.breath,
        tension: sliders.tension,
        clean_studio: sliders.clean_studio,
        refine_steps: sliders.refine_steps as usize,
        refine_sigma: sliders.refine_sigma,
        use_duration_net: true,
    };

    // Fold any embedded URSLORA1 adapters into a per-render clone (leaving engine.vocoder untouched).
    let folded_vocoder;
    let active_vocoder = if let Some(sh) = &loaded_shell {
        if !sh.lora_blocks.is_empty() {
            folded_vocoder = engine
                .vocoder
                .with_urslora1_entries(&sh.lora_blocks)
                .map_err(|e| (URSULA_ERR_MODEL_LOAD, e))?;
            &folded_vocoder
        } else {
            &engine.vocoder
        }
    } else {
        &engine.vocoder
    };

    let flow_out = engine
        .flow
        .infer_score(&score, &params)
        .map_err(|e| (URSULA_ERR_SYNTH, e))?;
    let wav_raw = active_vocoder
        .vocode(&flow_out.mel, &flow_out.f0_hz, params.seed)
        .map_err(|e| (URSULA_ERR_SYNTH, e))?;

    let sr = active_vocoder.header.sample_rate as u32;
    let (proc_l, opt_r) = presets::apply_slider_dsp(&wav_raw, sr, &sliders);
    if let Some(proc_r) = opt_r {
        write_wav_stereo_format(out_wav_str, &proc_l, &proc_r, sr, WavFormat::Pcm16)
            .map_err(|e| (URSULA_ERR_IO, e))?;
    } else {
        write_wav_mono_format(out_wav_str, &proc_l, sr, WavFormat::Pcm16)
            .map_err(|e| (URSULA_ERR_IO, e))?;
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
}
