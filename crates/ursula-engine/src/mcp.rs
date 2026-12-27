//! Zero-dependency Pure-Rust Native MCP (Model Context Protocol) JSON-RPC 2.0 stdio server.
//!
//! Exposes Ursula's real neural singing, preset vault, prompt-to-sliders compiler, `URSHELL1`
//! instant voice-shell cloner, ECHOGRAM `E_ih` / `MPM-FFT` WAV verifier, zero-sample `M-SVC`
//! hum-to-sing / voice-to-voice & hum-to-instrument transfer, and per-stage benchmark harness
//! directly to AI agents over newline-delimited JSON-RPC 2.0 (`stdin`/`stdout`).
//!
//! Design invariants:
//! - Strictly 0 external crates (uses only `std` and `crate::*` modules).
//! - Strictly 0 `unsafe` code and 0 panics on malformed UTF-8, malformed JSON, or bad tool args.
//! - Zero mocks or stubs: all 11 MCP tools invoke live `ursula_engine` modules end-to-end.
//! - Deterministic sorted-key compact JSON serialization (`crate::json::to_string_compact`) with
//!   immediate `stdout.flush()` after every response line.

use std::env;
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::bench::{run_bench_from_paths, BenchConfig};
use crate::expression::double_track_right_seed;
use crate::flow::{
    align_lyrics_and_midi_lang, resolve_singer_id, FlowOutput, FlowParams, ScorePhoneme,
    VoxFlowModel, SINGERS, VOXFLOW1_MAGIC,
};
use crate::flow2::{build_play_note_score, Flow2Params, VoxFlow2Model, VOXFLOW2_MAGIC};
use crate::g2p::word_to_syllables;
use crate::json::{self, Value as JsonValue};
use crate::melody_composer::{compose_melody, fnv1a_seed, MelodyRequest, VocalRange};
use crate::npc_markup::{parse_npc_script, NpcSegmentKind, NpcTelemetry};
use crate::nsf::{VoxNsfModel, VOXNSF01_MAGIC};
use crate::osing::sha256_hex;
use crate::physics::{apply_physics_sculpt_with_stats, PhysicsSculptParams};
use crate::presets::{
    self, apply_formant_shift_to_mel, apply_slider_dsp, apply_slider_expression_to_f0,
    compile_prompt_to_sliders, PresetVault, SliderState, VoicePreset,
};
use crate::shell::{clone_shell_from_wav, load_shell};
use crate::speak::{
    default_speaker_embedding, emotion_to_vec, estimate_median_f0_hz, expand_prosody_to_frames,
    extract_mel_80_48k, format_sounds_csv, infer_sentence_kind_id, text_to_spk_tokens,
    SPEAK_FRAME_DT_S,
};
use crate::speech_flow::{OdeSolver, SpeechFlow128ModelFile, SPKFLOW1_DEFAULT_SWAY_COEF};
use crate::speech_prosody::Voxspk01ModelFile;
use crate::svc::{convert_audio_svc, SvcOptions};
use crate::verify::verify_pcm_to_json;
use crate::vocos::{
    VocoderCarrierMode, VoxVocosModel, FLAG_PHASE_MOD_NOISE, VOXVOC01_MAGIC, VOXVOC02_MAGIC,
};
use crate::voice_dna::{extract_voice_dna_from_pcm, Ursspk01ModelFile, VOICE_DNA_DIM};
use crate::wav::{
    read_wav_all, write_wav_mono_format, write_wav_stereo_format, WavFormat,
};

/// Supported MCP protocol version.
pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
/// MCP server name advertised in `initialize`.
pub const MCP_SERVER_NAME: &str = "ursula-engine";
/// MCP server version advertised in `initialize`.
pub const MCP_SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");

const DEFAULT_PRESETS_REL_PATH: &str = "models/presets/ursula_presets_v1.json";
const DEFAULT_FLOW_REFLOW_GOLD_REL_PATH: &str = "models/ursula_flow2_reflow_gold.bin";
const DEFAULT_FLOW_SYNTHV_99_REL_PATH: &str = "models/ursula_flow2_synthv_99.bin";
const DEFAULT_FLOW_SYNTHV_MF_REL_PATH: &str = "models/ursula_flow2_synthv_mf.bin";
const DEFAULT_FLOW_22_REL_PATH: &str = "models/ursula_flow2_22.bin";
const DEFAULT_FLOW_29_REL_PATH: &str = "models/ursula_flow2_29.bin";
const DEFAULT_VOCODER_CLEAN_GAN_REL_PATH: &str = "models/ursula_voxvoc03_80_clean_gan_48k.bin";
const DEFAULT_VOCODER_SYNTHV_99_REL_PATH: &str = "models/ursula_vocos_synthv_99_48k.bin";
const DEFAULT_VOCODER_V2_REL_PATH: &str = "models/ursula_vocos_v2_48k.bin";
const DEFAULT_VOCODER_V1_REL_PATH: &str = "models/ursula_vocos_48k.bin";

// Standard JSON-RPC 2.0 error codes.
const ERR_PARSE: i64 = -32700;
const ERR_INVALID_REQUEST: i64 = -32600;
const ERR_METHOD_NOT_FOUND: i64 = -32601;
const ERR_INVALID_PARAMS: i64 = -32602;

#[derive(Debug)]
enum ToolError {
    InvalidParams(String),
    Execution(String),
}

// ============================================================================
// Public MCP Entry Points
// ============================================================================

/// Process a single newline-delimited JSON-RPC 2.0 MCP message.
///
/// - Returns `None` for notifications (e.g. `notifications/initialized`) per JSON-RPC 2.0 spec.
/// - Returns `Some(compact_json_line)` for every request or protocol error.
/// - Never panics on malformed JSON, deep nesting, or invalid parameter types.
pub fn handle_mcp_line(line: &str) -> Option<String> {
    let trimmed = line.trim();
    let root = match json::parse(trimmed) {
        Ok(v) => v,
        Err(e) => {
            return Some(json_rpc_error(
                JsonValue::Null,
                ERR_PARSE,
                &format!("Parse error: {e}"),
            ));
        }
    };

    if root.as_object().is_none() {
        return Some(json_rpc_error(
            JsonValue::Null,
            ERR_INVALID_REQUEST,
            "Invalid Request: top-level JSON value must be an object",
        ));
    }

    let has_id = root.get("id").is_some();
    let id = root.get("id").cloned().unwrap_or(JsonValue::Null);

    // Validate optional/required jsonrpc version field if present.
    if let Some(ver) = root.get("jsonrpc") {
        if ver.as_str() != Some("2.0") {
            return Some(json_rpc_error(
                id,
                ERR_INVALID_REQUEST,
                "Invalid Request: 'jsonrpc' must be \"2.0\"",
            ));
        }
    }

    // Validate `id` type when present (JSON-RPC 2.0 permits String, Number, or Null).
    if has_id
        && !matches!(
            id,
            JsonValue::Null | JsonValue::Number(_) | JsonValue::String(_)
        )
    {
        return Some(json_rpc_error(
            JsonValue::Null,
            ERR_INVALID_REQUEST,
            "Invalid Request: 'id' must be a string, number, or null",
        ));
    }

    let method = match root.get("method").and_then(JsonValue::as_str) {
        Some(m) if !m.is_empty() => m,
        _ => {
            return Some(json_rpc_error(
                id,
                ERR_INVALID_REQUEST,
                "Invalid Request: missing or non-string 'method'",
            ));
        }
    };

    // Notifications receive no response per JSON-RPC 2.0 and MCP specs.
    if method == "notifications/initialized"
        || (!has_id && method.starts_with("notifications/"))
        || !has_id
    {
        return None;
    }

    let params = root.get("params");

    match method {
        "initialize" => Some(json_rpc_ok(id, build_initialize_result())),
        "ping" => Some(json_rpc_ok(id, JsonValue::Object(Vec::new()))),
        "tools/list" => Some(json_rpc_ok(id, build_tools_list_result())),
        "tools/call" => Some(handle_tools_call(id, params)),
        other => Some(json_rpc_error(
            id,
            ERR_METHOD_NOT_FOUND,
            &format!("Method not found: {other}"),
        )),
    }
}

/// Run the newline-delimited JSON-RPC 2.0 MCP server over process `stdin`/`stdout`.
///
/// - Handles arbitrary raw bytes cleanly (malformed UTF-8 emits JSON-RPC `-32700` parse error
///   instead of panicking or terminating the session).
/// - Flushes `stdout` immediately after every single-line JSON response.
/// - Returns `Ok(0)` on clean EOF.
pub fn run_mcp_stdio() -> Result<i32, String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let reader = BufReader::new(stdin.lock());
    let writer = stdout.lock();
    run_mcp_io(reader, writer)
}

/// Generic `BufRead` / `Write` loop backing [`run_mcp_stdio`] (directly unit-testable).
pub fn run_mcp_io<R: BufRead, W: Write>(mut reader: R, mut writer: W) -> Result<i32, String> {
    let mut raw_buf: Vec<u8> = Vec::with_capacity(4096);
    loop {
        raw_buf.clear();
        let n = reader
            .read_until(b'\n', &mut raw_buf)
            .map_err(|e| format!("MCP stdin read error: {e}"))?;
        if n == 0 {
            return Ok(0);
        }

        // Trim trailing CR/LF bytes.
        while matches!(raw_buf.last(), Some(b'\n' | b'\r')) {
            raw_buf.pop();
        }
        if raw_buf.iter().all(|b| b.is_ascii_whitespace()) {
            continue;
        }

        let response_opt = match std::str::from_utf8(&raw_buf) {
            Ok(line) => handle_mcp_line(line),
            Err(e) => Some(json_rpc_error(
                JsonValue::Null,
                ERR_PARSE,
                &format!("Parse error: invalid UTF-8 ({e})"),
            )),
        };

        if let Some(resp) = response_opt {
            writer
                .write_all(resp.as_bytes())
                .map_err(|e| format!("MCP stdout write error: {e}"))?;
            writer
                .write_all(b"\n")
                .map_err(|e| format!("MCP stdout write newline error: {e}"))?;
            writer
                .flush()
                .map_err(|e| format!("MCP stdout flush error: {e}"))?;
        }
    }
}

// ============================================================================
// JSON-RPC 2.0 Framing & MCP Protocol Builders
// ============================================================================

fn json_rpc_ok(id: JsonValue, result: JsonValue) -> String {
    let msg = JsonValue::Object(vec![
        ("jsonrpc".to_string(), JsonValue::String("2.0".to_string())),
        ("id".to_string(), id),
        ("result".to_string(), result),
    ]);
    json::to_string_compact(&msg)
}

fn json_rpc_error(id: JsonValue, code: i64, message: &str) -> String {
    let err_obj = JsonValue::Object(vec![
        ("code".to_string(), JsonValue::Number(code as f64)),
        ("message".to_string(), JsonValue::String(message.to_string())),
    ]);
    let msg = JsonValue::Object(vec![
        ("jsonrpc".to_string(), JsonValue::String("2.0".to_string())),
        ("id".to_string(), id),
        ("error".to_string(), err_obj),
    ]);
    json::to_string_compact(&msg)
}

fn mcp_tool_text_result(text: String, is_error: bool) -> JsonValue {
    let item = JsonValue::Object(vec![
        ("type".to_string(), JsonValue::String("text".to_string())),
        ("text".to_string(), JsonValue::String(text)),
    ]);
    JsonValue::Object(vec![
        ("content".to_string(), JsonValue::Array(vec![item])),
        ("isError".to_string(), JsonValue::Bool(is_error)),
    ])
}

fn build_initialize_result() -> JsonValue {
    JsonValue::Object(vec![
        (
            "protocolVersion".to_string(),
            JsonValue::String(MCP_PROTOCOL_VERSION.to_string()),
        ),
        (
            "capabilities".to_string(),
            JsonValue::Object(vec![(
                "tools".to_string(),
                JsonValue::Object(Vec::new()),
            )]),
        ),
        (
            "serverInfo".to_string(),
            JsonValue::Object(vec![
                (
                    "name".to_string(),
                    JsonValue::String(MCP_SERVER_NAME.to_string()),
                ),
                (
                    "version".to_string(),
                    JsonValue::String(MCP_SERVER_VERSION.to_string()),
                ),
            ]),
        ),
    ])
}

fn schema_prop(ty: &str, description: &str) -> JsonValue {
    JsonValue::Object(vec![
        ("type".to_string(), JsonValue::String(ty.to_string())),
        (
            "description".to_string(),
            JsonValue::String(description.to_string()),
        ),
    ])
}

fn schema_enum_prop(ty: &str, values: &[&str], description: &str) -> JsonValue {
    JsonValue::Object(vec![
        ("type".to_string(), JsonValue::String(ty.to_string())),
        (
            "enum".to_string(),
            JsonValue::Array(
                values
                    .iter()
                    .map(|s| JsonValue::String((*s).to_string()))
                    .collect(),
            ),
        ),
        (
            "description".to_string(),
            JsonValue::String(description.to_string()),
        ),
    ])
}

fn build_tool_def(
    name: &str,
    description: &str,
    properties: Vec<(String, JsonValue)>,
    required: &[&str],
) -> JsonValue {
    let mut schema_entries = vec![
        ("type".to_string(), JsonValue::String("object".to_string())),
        ("properties".to_string(), JsonValue::Object(properties)),
        ("additionalProperties".to_string(), JsonValue::Bool(false)),
    ];
    if !required.is_empty() {
        schema_entries.push((
            "required".to_string(),
            JsonValue::Array(
                required
                    .iter()
                    .map(|s| JsonValue::String((*s).to_string()))
                    .collect(),
            ),
        ));
    }
    JsonValue::Object(vec![
        ("name".to_string(), JsonValue::String(name.to_string())),
        (
            "description".to_string(),
            JsonValue::String(description.to_string()),
        ),
        ("inputSchema".to_string(), JsonValue::Object(schema_entries)),
    ])
}

fn build_tools_list_result() -> JsonValue {
    let tools = vec![
        // 1. ursula_presets
        build_tool_def(
            "ursula_presets",
            "List all 18 curated Ursula vocal presets from the preset vault (ursula/presets/v1), including voice IDs, ranges, sweet spots, tags, and default 17-slider states.",
            vec![(
                "presets_file".to_string(),
                schema_prop(
                    "string",
                    "Optional path to a custom ursula_presets_v1.json file (defaults to models/presets/ursula_presets_v1.json).",
                ),
            )],
            &[],
        ),
        // 2. ursula_prompt_to_sliders
        build_tool_def(
            "ursula_prompt_to_sliders",
            "Deterministically compile a natural-language vocal style prompt into clamped 17-parameter Ursula sliders and matched modifier tags.",
            vec![
                (
                    "prompt".to_string(),
                    schema_prop(
                        "string",
                        "Natural-language vocal style modifiers (e.g. 'warm breathy intimate soul, subtle vibrato').",
                    ),
                ),
                (
                    "preset_id".to_string(),
                    schema_prop(
                        "string",
                        "Optional base preset id, name, or voice_slug to stack prompt modifiers onto.",
                    ),
                ),
                (
                    "presets_file".to_string(),
                    schema_prop(
                        "string",
                        "Optional custom preset vault JSON path when resolving preset_id.",
                    ),
                ),
            ],
            &["prompt"],
        ),
        // 3. ursula_clone_shell
        build_tool_def(
            "ursula_clone_shell",
            "Extract a SHA-256 verified URSHELL1 voice/instrument shell (fingerprint, 22-anchor speaker simplex blend, and auto-calibrated sliders) from a reference WAV file in <15 ms pure Rust.",
            vec![
                (
                    "wav_path".to_string(),
                    schema_prop("string", "Path to the input mono or stereo reference WAV file."),
                ),
                (
                    "out_shell_path".to_string(),
                    schema_prop(
                        "string",
                        "Optional output path to save the verified .shell JSON file on disk.",
                    ),
                ),
                (
                    "name".to_string(),
                    schema_prop(
                        "string",
                        "Optional human-readable label for the cloned voice shell.",
                    ),
                ),
            ],
            &["wav_path"],
        ),
        // 4. ursula_verify_wav
        build_tool_def(
            "ursula_verify_wav",
            "Read any mono/stereo WAV file (pcm16, pcm24, or f32) and run Ursula's native ECHOGRAM E_ih inter-harmonic void & MPM-FFT acoustic quality verifier.",
            vec![(
                "wav_path".to_string(),
                schema_prop("string", "Path to the WAV file to inspect and verify."),
            )],
            &["wav_path"],
        ),
        // 5. ursula_sing
        build_tool_def(
            "ursula_sing",
            "Synthesize singing vocals from lyrics + MIDI CSV (auto EN/JA/SV G2P or explicit lang) using Ursula VOXFLOW2 + VOXVOC01/VOXVOC02, write the output WAV, and return a live ECHOGRAM acoustic quality receipt.",
            vec![
                (
                    "lyrics".to_string(),
                    schema_prop(
                        "string",
                        "Lyric phrase to sing (supports English, Japanese Hiragana/Katakana/Romaji, and Swedish).",
                    ),
                ),
                (
                    "midi_csv".to_string(),
                    schema_prop(
                        "string",
                        "Comma-separated MIDI note numbers with optional ':beats' durations (e.g. '60,62,64,65,67' or '60:1.0,64:1.5').",
                    ),
                ),
                (
                    "out_wav".to_string(),
                    schema_prop("string", "Destination path for the rendered 48 kHz WAV file."),
                ),
                (
                    "lang".to_string(),
                    schema_enum_prop(
                        "string",
                        &["en", "ja", "sv"],
                        "Optional lyric G2P language override (defaults to automatic EN/JA/SV detection).",
                    ),
                ),
                (
                    "singer".to_string(),
                    schema_prop(
                        "string",
                        "Optional singer name/slug or numeric ID 0..28 (defaults to preset voice, shell primary anchor, or natalie_2).",
                    ),
                ),
                (
                    "tempo_bpm".to_string(),
                    schema_prop("number", "Score tempo in BPM (default 100.0)."),
                ),
                (
                    "preset_id".to_string(),
                    schema_prop("string", "Optional curated voice preset ID, name, or voice_slug."),
                ),
                (
                    "presets_file".to_string(),
                    schema_prop("string", "Optional custom preset vault JSON path."),
                ),
                (
                    "prompt".to_string(),
                    schema_prop(
                        "string",
                        "Optional natural-language style prompt stacked onto active sliders.",
                    ),
                ),
                (
                    "shell_path".to_string(),
                    schema_prop(
                        "string",
                        "Optional verified URSHELL1 .shell file path (applies speaker blend, sliders, and URSLORA1 adapters).",
                    ),
                ),
                (
                    "carrier".to_string(),
                    schema_enum_prop(
                        "string",
                        &["default", "flat", "lf", "brass", "bowed", "reed"],
                        "Optional VOXVOC02 harmonic carrier excitation mode.",
                    ),
                ),
                (
                    "phase_mod_noise".to_string(),
                    schema_prop(
                        "boolean",
                        "Enable VOXVOC02 glottal open-phase synchronous noise modulation (default false).",
                    ),
                ),
                (
                    "physics_preset".to_string(),
                    schema_enum_prop(
                        "string",
                        &["vocal_silk", "operatic_ring", "breathy_intimate", "neutral"],
                        "Optional post-vocoder physical acoustics sculpt preset.",
                    ),
                ),
                (
                    "double_track".to_string(),
                    schema_prop(
                        "boolean",
                        "Render true stereo dual-take synthesis using paired deterministic seeds (default false).",
                    ),
                ),
                (
                    "seed".to_string(),
                    schema_prop("integer", "Deterministic synthesis PRNG seed (default 42)."),
                ),
                (
                    "flow_path".to_string(),
                    schema_prop(
                        "string",
                        "Optional explicit path to VOXFLOW2/VOXFLOW1 binary model.",
                    ),
                ),
                (
                    "vocoder_path".to_string(),
                    schema_prop(
                        "string",
                        "Optional explicit path to VOXVOC02/VOXVOC01/VOXNSF01 binary model.",
                    ),
                ),
                (
                    "wav_format".to_string(),
                    schema_enum_prop(
                        "string",
                        &["pcm16", "pcm24", "f32"],
                        "Output WAV encoding format (default pcm16).",
                    ),
                ),
                (
                    "breath".to_string(),
                    schema_prop("number", "Optional breathiness override in [0.0, 1.0]."),
                ),
                (
                    "tension".to_string(),
                    schema_prop("number", "Optional vocal tension override in [-1.0, 1.0]."),
                ),
                (
                    "clean_studio".to_string(),
                    schema_prop("number", "Optional studio cleanliness override in [0.0, 1.0]."),
                ),
                (
                    "refine_steps".to_string(),
                    schema_prop(
                        "integer",
                        "Optional VOXFLOW2 RK2 shallow-flow refinement steps (default 0).",
                    ),
                ),
                (
                    "refine_sigma".to_string(),
                    schema_prop("number", "Optional shallow-flow init noise sigma (default 0.08)."),
                ),
            ],
            &["lyrics", "midi_csv", "out_wav"],
        ),
        // 6. ursula_play_note
        build_tool_def(
            "ursula_play_note",
            "Synthesize a sustained playable vocal note (single phoneme or syllable, MIDI pitch, duration) to WAV and return a live ECHOGRAM acoustic quality receipt.",
            vec![
                (
                    "vowel".to_string(),
                    schema_prop(
                        "string",
                        "Phoneme or space-separated syllable (e.g. 'aa', 'iy', 'uw', 'sh aa').",
                    ),
                ),
                (
                    "midi".to_string(),
                    schema_prop("number", "MIDI note number (e.g. 60 for C4, 64 for E4)."),
                ),
                (
                    "dur_sec".to_string(),
                    schema_prop("number", "Sustained note duration in seconds (0.05..60.0)."),
                ),
                (
                    "out_wav".to_string(),
                    schema_prop("string", "Destination path for the rendered 48 kHz WAV file."),
                ),
                (
                    "singer".to_string(),
                    schema_prop("string", "Optional singer name/slug or numeric ID 0..28."),
                ),
                (
                    "carrier".to_string(),
                    schema_enum_prop(
                        "string",
                        &["default", "flat", "lf", "brass", "bowed", "reed"],
                        "Optional VOXVOC02 harmonic carrier excitation mode.",
                    ),
                ),
                (
                    "phase_mod_noise".to_string(),
                    schema_prop(
                        "boolean",
                        "Enable VOXVOC02 glottal open-phase synchronous noise modulation (default false).",
                    ),
                ),
                (
                    "physics_preset".to_string(),
                    schema_enum_prop(
                        "string",
                        &["vocal_silk", "operatic_ring", "breathy_intimate", "neutral"],
                        "Optional post-vocoder physical acoustics sculpt preset.",
                    ),
                ),
                (
                    "prompt".to_string(),
                    schema_prop(
                        "string",
                        "Optional natural-language style prompt stacked onto active sliders.",
                    ),
                ),
                (
                    "preset_id".to_string(),
                    schema_prop("string", "Optional curated voice preset ID, name, or voice_slug."),
                ),
                (
                    "presets_file".to_string(),
                    schema_prop("string", "Optional custom preset vault JSON path."),
                ),
                (
                    "shell_path".to_string(),
                    schema_prop("string", "Optional verified URSHELL1 .shell file path."),
                ),
                (
                    "double_track".to_string(),
                    schema_prop(
                        "boolean",
                        "Render true stereo dual-take synthesis (default false).",
                    ),
                ),
                (
                    "seed".to_string(),
                    schema_prop("integer", "Deterministic synthesis PRNG seed (default 42)."),
                ),
                (
                    "flow_path".to_string(),
                    schema_prop(
                        "string",
                        "Optional explicit path to VOXFLOW2/VOXFLOW1 binary model.",
                    ),
                ),
                (
                    "vocoder_path".to_string(),
                    schema_prop(
                        "string",
                        "Optional explicit path to VOXVOC02/VOXVOC01/VOXNSF01 binary model.",
                    ),
                ),
                (
                    "wav_format".to_string(),
                    schema_enum_prop(
                        "string",
                        &["pcm16", "pcm24", "f32"],
                        "Output WAV encoding format (default pcm16).",
                    ),
                ),
                (
                    "breath".to_string(),
                    schema_prop("number", "Optional breathiness override in [0.0, 1.0]."),
                ),
                (
                    "tension".to_string(),
                    schema_prop("number", "Optional vocal tension override in [-1.0, 1.0]."),
                ),
                (
                    "clean_studio".to_string(),
                    schema_prop("number", "Optional studio cleanliness override in [0.0, 1.0]."),
                ),
                (
                    "refine_steps".to_string(),
                    schema_prop(
                        "integer",
                        "Optional VOXFLOW2 RK2 shallow-flow refinement steps (default 0).",
                    ),
                ),
                (
                    "refine_sigma".to_string(),
                    schema_prop("number", "Optional shallow-flow init noise sigma (default 0.08)."),
                ),
            ],
            &["vowel", "midi", "dur_sec", "out_wav"],
        ),
        // 7. ursula_bench
        build_tool_def(
            "ursula_bench",
            "Run Ursula's reproducible per-stage neural & physics benchmark (VOXFLOW2, VOXVOC01/02, physics sculpt, E2E min/p50/p99, RTF, and GFLOP/s).",
            vec![
                (
                    "flow_path".to_string(),
                    schema_prop(
                        "string",
                        "Path to VOXFLOW2 binary model (defaults to models/ursula_flow2_reflow_gold.bin with fallback to synthv_99/22/29).",
                    ),
                ),
                (
                    "vocoder_path".to_string(),
                    schema_prop(
                        "string",
                        "Path to VOXVOC01/VOXVOC02 binary model (defaults to models/ursula_voxvoc03_80_clean_gan_48k.bin with fallback to synthv_99/v2/v1).",
                    ),
                ),
                (
                    "iters".to_string(),
                    schema_prop("integer", "Number of timed measurement iterations (>= 1, default 7)."),
                ),
                (
                    "warmup".to_string(),
                    schema_prop("integer", "Number of unmeasured warmup iterations (default 2)."),
                ),
                (
                    "phrase_mode".to_string(),
                    schema_prop(
                        "boolean",
                        "Benchmark a realistic 7-word ~3.5s singing phrase instead of a single sustained note (default false).",
                    ),
                ),
                (
                    "double_track".to_string(),
                    schema_prop(
                        "boolean",
                        "Benchmark parallel stereo dual-take synthesis per iteration (default false).",
                    ),
                ),
                (
                    "note_dur_sec".to_string(),
                    schema_prop("number", "Sustained note duration in seconds when phrase_mode=false (default 0.65)."),
                ),
                (
                    "refine_steps".to_string(),
                    schema_prop("integer", "Number of VOXFLOW2 RK2 shallow-flow refinement steps (default 0)."),
                ),
                (
                    "physics_preset".to_string(),
                    schema_enum_prop(
                        "string",
                        &["vocal_silk", "operatic_ring", "breathy_intimate", "neutral"],
                        "Post-vocoder physical acoustics preset (default operatic_ring).",
                    ),
                ),
            ],
            &[],
        ),
        // 8. ursula_svc
        build_tool_def(
            "ursula_svc",
            "Convert any input singing, humming, or instrument WAV through Ursula's zero-sample 48 kHz M-SVC HNM-Vocos vocoder (pitch/formant transfer, vocal or physical instrument carriers, URSHELL1/URSLORA1, prompt sliders, and physics sculpt) and return a live ECHOGRAM acoustic quality receipt.",
            vec![
                (
                    "in_wav".to_string(),
                    schema_prop(
                        "string",
                        "Path to the input mono or stereo WAV file (auto-mixed to mono and resampled to 48 kHz).",
                    ),
                ),
                (
                    "out_wav".to_string(),
                    schema_prop(
                        "string",
                        "Destination path for the converted 48 kHz mono WAV file.",
                    ),
                ),
                (
                    "vocoder_path".to_string(),
                    schema_prop(
                        "string",
                        "Optional explicit path to VOXVOC02/VOXVOC01 binary model (defaults to models/ursula_voxvoc03_80_clean_gan_48k.bin).",
                    ),
                ),
                (
                    "pitch_shift_st".to_string(),
                    schema_prop(
                        "number",
                        "Optional F0 pitch shift in semitones in [-36.0, 36.0] (default 0.0).",
                    ),
                ),
                (
                    "formant_shift_st".to_string(),
                    schema_prop(
                        "number",
                        "Optional vocal-tract formant warp in semitones (default 0.0).",
                    ),
                ),
                (
                    "carrier".to_string(),
                    schema_enum_prop(
                        "string",
                        &["default", "flat", "lf", "brass", "bowed", "reed"],
                        "Optional VOXVOC02 harmonic excitation carrier mode (vocal or hum-to-instrument transfer).",
                    ),
                ),
                (
                    "phase_mod_noise".to_string(),
                    schema_prop(
                        "boolean",
                        "Enable VOXVOC02 glottal open-phase synchronous noise modulation (default false).",
                    ),
                ),
                (
                    "physics_preset".to_string(),
                    schema_enum_prop(
                        "string",
                        &["vocal_silk", "operatic_ring", "breathy_intimate", "neutral"],
                        "Optional post-vocoder physical acoustics sculpt preset.",
                    ),
                ),
                (
                    "shell_path".to_string(),
                    schema_prop(
                        "string",
                        "Optional verified URSHELL1 .shell file path (applies sliders and zero-cost URSLORA1 weight fold).",
                    ),
                ),
                (
                    "prompt".to_string(),
                    schema_prop(
                        "string",
                        "Optional natural-language style prompt stacked onto active sliders.",
                    ),
                ),
                (
                    "seed".to_string(),
                    schema_prop(
                        "integer",
                        "Deterministic synthesis PRNG seed (default 42).",
                    ),
                ),
                (
                    "wav_format".to_string(),
                    schema_enum_prop(
                        "string",
                        &["pcm16", "pcm24", "f32"],
                        "Output WAV encoding format (default pcm16).",
                    ),
                ),
            ],
            &["in_wav", "out_wav"],
        ),
        // 9. ursula_npc_parse
        build_tool_def(
            "ursula_npc_parse",
            "Parse a Skyrim-style NPC dialogue/singing markup script (hard-locked Mode::Speak default) and compose deterministic melodies for any explicit ♪...♪ / <sing>...</sing> segments.",
            vec![
                (
                    "script".to_string(),
                    schema_prop(
                        "string",
                        "NPC dialogue script with optional inline cues ([sigh], [laugh], [whisper], [shout]) and explicit singing delimiters (♪...♪ or <sing>...</sing>).",
                    ),
                ),
                (
                    "voice".to_string(),
                    schema_prop(
                        "string",
                        "Optional NPC voice identifier used for deterministic melody seeding (default 'npc').",
                    ),
                ),
                (
                    "base_f0_hz".to_string(),
                    schema_prop(
                        "number",
                        "Optional median speaking F0 in Hz used to lock singing tessitura (default 185.0).",
                    ),
                ),
                (
                    "mood".to_string(),
                    schema_prop(
                        "string",
                        "Optional default singing mood (tavern|lullaby|lament|shanty|dirge|march|rogue).",
                    ),
                ),
                (
                    "bpm".to_string(),
                    schema_prop(
                        "number",
                        "Optional default singing tempo in BPM (default 96.0).",
                    ),
                ),
            ],
            &["script"],
        ),
        // 10. ursula_voice_dna_extract
        build_tool_def(
            "ursula_voice_dna_extract",
            "Extract a SHA-256 verified URSDNA1 VoiceDNA identity descriptor (F0 stats, timbre embedding, 22-anchor blend, physiology) from a mono or stereo WAV file.",
            vec![
                (
                    "wav_path".to_string(),
                    schema_prop("string", "Path to the input mono or stereo reference WAV file."),
                ),
                (
                    "out_dna_path".to_string(),
                    schema_prop(
                        "string",
                        "Optional output path to write the SHA-256-sealed URSDNA1 binary .dna file.",
                    ),
                ),
                (
                    "name".to_string(),
                    schema_prop(
                        "string",
                        "Optional human-readable voice identity name (max 64 UTF-8 bytes).",
                    ),
                ),
            ],
            &["wav_path"],
        ),
        // 11. ursula_speak
        build_tool_def(
            "ursula_speak",
            "Synthesize offline 48 kHz talking speech chaining URSSPK01 speaker encoder (or precomputed speaker_emb), VOXSPK01 causal prosody, SPKFLOW1 RoPE-Conformer Sway-ODE flow matcher, and VOXVOC01/VOXVOC02 HNM-Vocos vocoder, with optional zero-gap sounds CSV output.",
            vec![
                (
                    "text".to_string(),
                    schema_prop("string", "English text to synthesize as speech."),
                ),
                (
                    "out_wav".to_string(),
                    schema_prop("string", "Destination path for the rendered 48 kHz mono WAV file."),
                ),
                (
                    "sounds_csv".to_string(),
                    schema_prop(
                        "string",
                        "Optional output path for exact zero-gap xirtus/ursula#5 phoneme timing CSV (sound,start_s,end_s).",
                    ),
                ),
                (
                    "ref_wav".to_string(),
                    schema_prop(
                        "string",
                        "Optional reference voice WAV path for URSSPK01 speaker embedding extraction.",
                    ),
                ),
                (
                    "speaker_emb".to_string(),
                    schema_prop(
                        "string",
                        "Optional path to a precomputed 256-D speaker embedding (.emb raw little-endian f32 or .json array/object).",
                    ),
                ),
                (
                    "save_speaker_emb".to_string(),
                    schema_prop(
                        "string",
                        "Optional output path to save the resolved 256-D speaker embedding (.json or raw little-endian f32 .emb).",
                    ),
                ),
                (
                    "speaker_bin".to_string(),
                    schema_prop(
                        "string",
                        "Optional path to URSSPK01 speaker encoder binary (ursula_ecapa_tiny.bin).",
                    ),
                ),
                (
                    "prosody_bin".to_string(),
                    schema_prop(
                        "string",
                        "Optional path to VOXSPK01 causal prosody binary (required unless placed in models/ursula_voxspk01.bin or models/speech/ursula_voxspk01.bin).",
                    ),
                ),
                (
                    "flow_bin".to_string(),
                    schema_prop(
                        "string",
                        "Optional path to SPKFLOW1 speech flow binary (required unless placed in models/ursula_spkflow1.bin or models/speech/ursula_spkflow1.bin).",
                    ),
                ),
                (
                    "vocoder_bin".to_string(),
                    schema_prop(
                        "string",
                        "Optional path to VOXVOC01/VOXVOC02 HNM-Vocos vocoder binary (defaults to repo model resolution).",
                    ),
                ),
                (
                    "speaking_rate".to_string(),
                    schema_prop(
                        "number",
                        "Speaking rate multiplier in [0.5, 2.0] (default 1.0).",
                    ),
                ),
                (
                    "ode_steps".to_string(),
                    schema_prop(
                        "integer",
                        "Number of SPKFLOW1 Sway-ODE integration steps >= 1 (default 8).",
                    ),
                ),
                (
                    "solver".to_string(),
                    schema_enum_prop(
                        "string",
                        &["euler", "rk2"],
                        "SPKFLOW1 ODE solver (default euler).",
                    ),
                ),
                (
                    "emotion".to_string(),
                    schema_enum_prop(
                        "string",
                        &[
                            "neutral",
                            "happy",
                            "sad",
                            "angry",
                            "fearful",
                            "surprised",
                            "calm",
                            "whisper",
                        ],
                        "Prosody emotion conditioning vector (default neutral).",
                    ),
                ),
                (
                    "cfg_scale".to_string(),
                    schema_prop(
                        "number",
                        "Classifier-free guidance scale > 0.0 (default 1.0).",
                    ),
                ),
                (
                    "seed".to_string(),
                    schema_prop(
                        "integer",
                        "Deterministic synthesis PRNG seed (default 42).",
                    ),
                ),
                (
                    "flags".to_string(),
                    schema_prop(
                        "integer",
                        "Optional VOXVOC02 physics bitmask flags (default 0).",
                    ),
                ),
            ],
            &["text", "out_wav"],
        ),
    ];

    JsonValue::Object(vec![("tools".to_string(), JsonValue::Array(tools))])
}

// ============================================================================
// Tool Dispatch & Parameter Validation
// ============================================================================

fn handle_tools_call(id: JsonValue, params: Option<&JsonValue>) -> String {
    let Some(params_val) = params else {
        return json_rpc_error(id, ERR_INVALID_PARAMS, "Invalid params: missing 'params' object");
    };
    if params_val.as_object().is_none() {
        return json_rpc_error(id, ERR_INVALID_PARAMS, "Invalid params: 'params' must be an object");
    }

    let tool_name = match params_val.get("name").and_then(JsonValue::as_str) {
        Some(n) if !n.trim().is_empty() => n,
        _ => {
            return json_rpc_error(
                id,
                ERR_INVALID_PARAMS,
                "Invalid params: missing or non-string tool 'name'",
            );
        }
    };

    let empty_args = JsonValue::Object(Vec::new());
    let args = match params_val.get("arguments") {
        None | Some(JsonValue::Null) => &empty_args,
        Some(v) if v.as_object().is_some() => v,
        Some(_) => {
            return json_rpc_error(
                id,
                ERR_INVALID_PARAMS,
                "Invalid params: 'arguments' must be a JSON object",
            );
        }
    };

    let outcome = match tool_name {
        "ursula_presets" => tool_presets(args),
        "ursula_prompt_to_sliders" => tool_prompt_to_sliders(args),
        "ursula_clone_shell" => tool_clone_shell(args),
        "ursula_verify_wav" => tool_verify_wav(args),
        "ursula_sing" => tool_sing(args),
        "ursula_play_note" => tool_play_note(args),
        "ursula_bench" => tool_bench(args),
        "ursula_svc" => call_ursula_svc(args),
        "ursula_npc_parse" => call_ursula_npc_parse(args),
        "ursula_voice_dna_extract" => call_ursula_voice_dna_extract(args),
        "ursula_speak" => call_ursula_speak(args),
        unknown => Err(ToolError::InvalidParams(format!(
            "Unknown tool '{unknown}'"
        ))),
    };

    match outcome {
        Ok(json_text) => json_rpc_ok(id, mcp_tool_text_result(json_text, false)),
        Err(ToolError::InvalidParams(msg)) => json_rpc_error(id, ERR_INVALID_PARAMS, &msg),
        Err(ToolError::Execution(msg)) => {
            let err_payload = JsonValue::Object(vec![
                ("ok".to_string(), JsonValue::Bool(false)),
                ("tool".to_string(), JsonValue::String(tool_name.to_string())),
                ("error".to_string(), JsonValue::String(msg)),
            ]);
            json_rpc_ok(
                id,
                mcp_tool_text_result(json::to_string_compact(&err_payload), true),
            )
        }
    }
}

fn req_str_arg<'a>(args: &'a JsonValue, key: &str) -> Result<&'a str, ToolError> {
    match args.get(key) {
        Some(v) => match v.as_str() {
            Some(s) if !s.trim().is_empty() => Ok(s),
            Some(_) => Err(ToolError::InvalidParams(format!(
                "Invalid params: '{key}' must be a non-empty string"
            ))),
            None => Err(ToolError::InvalidParams(format!(
                "Invalid params: '{key}' must be a string"
            ))),
        },
        None => Err(ToolError::InvalidParams(format!(
            "Invalid params: missing required parameter '{key}'"
        ))),
    }
}

fn opt_str_arg<'a>(args: &'a JsonValue, key: &str) -> Result<Option<&'a str>, ToolError> {
    match args.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => match v.as_str() {
            Some(s) if !s.trim().is_empty() => Ok(Some(s)),
            Some(_) => Err(ToolError::InvalidParams(format!(
                "Invalid params: '{key}' must be a non-empty string when provided"
            ))),
            None => Err(ToolError::InvalidParams(format!(
                "Invalid params: '{key}' must be a string"
            ))),
        },
    }
}

fn req_f32_arg(args: &JsonValue, key: &str) -> Result<f32, ToolError> {
    match args.get(key) {
        Some(v) => match v.as_f64() {
            Some(n) if n.is_finite() => Ok(n as f32),
            _ => Err(ToolError::InvalidParams(format!(
                "Invalid params: '{key}' must be a finite number"
            ))),
        },
        None => Err(ToolError::InvalidParams(format!(
            "Invalid params: missing required parameter '{key}'"
        ))),
    }
}

fn opt_f32_arg(args: &JsonValue, key: &str) -> Result<Option<f32>, ToolError> {
    match args.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => match v.as_f64() {
            Some(n) if n.is_finite() => Ok(Some(n as f32)),
            _ => Err(ToolError::InvalidParams(format!(
                "Invalid params: '{key}' must be a finite number"
            ))),
        },
    }
}

fn opt_bool_arg(args: &JsonValue, key: &str, default: bool) -> Result<bool, ToolError> {
    match args.get(key) {
        None | Some(JsonValue::Null) => Ok(default),
        Some(v) => v.as_bool().ok_or_else(|| {
            ToolError::InvalidParams(format!("Invalid params: '{key}' must be a boolean"))
        }),
    }
}

fn opt_u64_arg(args: &JsonValue, key: &str) -> Result<Option<u64>, ToolError> {
    match args.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => v.as_u64().map(Some).ok_or_else(|| {
            ToolError::InvalidParams(format!(
                "Invalid params: '{key}' must be a non-negative integer"
            ))
        }),
    }
}

fn opt_usize_arg(args: &JsonValue, key: &str) -> Result<Option<usize>, ToolError> {
    match args.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => v.as_usize().map(Some).ok_or_else(|| {
            ToolError::InvalidParams(format!(
                "Invalid params: '{key}' must be a non-negative integer"
            ))
        }),
    }
}

// ============================================================================
// Repo-Relative Asset Discovery Helpers
// ============================================================================

fn find_repo_relative(rel_path: &str) -> Option<PathBuf> {
    let direct = PathBuf::from(rel_path);
    if direct.is_file() {
        return Some(direct);
    }
    if let Ok(cwd) = env::current_dir() {
        for anc in cwd.ancestors().take(6) {
            let cand = anc.join(rel_path);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            for anc in exe_dir.ancestors().take(6) {
                let cand = anc.join(rel_path);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    if let Some(manifest_dir) = option_env!("CARGO_MANIFEST_DIR") {
        let base = Path::new(manifest_dir);
        for anc in base.ancestors().take(4) {
            let cand = anc.join(rel_path);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn resolve_presets_path(explicit: Option<&str>) -> Result<PathBuf, ToolError> {
    if let Some(p) = explicit {
        return Ok(PathBuf::from(p));
    }
    find_repo_relative(DEFAULT_PRESETS_REL_PATH).ok_or_else(|| {
        ToolError::Execution(format!(
            "could not locate default preset vault '{DEFAULT_PRESETS_REL_PATH}' (pass 'presets_file')"
        ))
    })
}

fn resolve_flow_path(
    explicit: Option<&str>,
    preset: Option<&VoicePreset>,
    singer_id: usize,
) -> Result<PathBuf, ToolError> {
    if let Some(p) = explicit {
        return Ok(PathBuf::from(p));
    }
    if let Some(pr) = preset {
        if !pr.model_file.is_empty() {
            let rel = format!("models/{}", pr.model_file);
            if let Some(found) = find_repo_relative(&rel).or_else(|| find_repo_relative(&pr.model_file)) {
                return Ok(found);
            }
        }
    }
    let candidates: &[&str] = if singer_id <= 7 {
        &[
            DEFAULT_FLOW_REFLOW_GOLD_REL_PATH,
            DEFAULT_FLOW_SYNTHV_99_REL_PATH,
            DEFAULT_FLOW_SYNTHV_MF_REL_PATH,
            DEFAULT_FLOW_22_REL_PATH,
            DEFAULT_FLOW_29_REL_PATH,
        ]
    } else if singer_id <= 21 {
        &[DEFAULT_FLOW_22_REL_PATH, DEFAULT_FLOW_29_REL_PATH]
    } else {
        &[DEFAULT_FLOW_29_REL_PATH, DEFAULT_FLOW_22_REL_PATH]
    };
    for cand in candidates {
        if let Some(found) = find_repo_relative(cand) {
            return Ok(found);
        }
    }
    Err(ToolError::Execution(format!(
        "could not locate default VOXFLOW2 model ({candidates:?}); pass 'flow_path'"
    )))
}

fn resolve_vocoder_path(
    explicit: Option<&str>,
    preset: Option<&VoicePreset>,
) -> Result<PathBuf, ToolError> {
    if let Some(p) = explicit {
        return Ok(PathBuf::from(p));
    }
    if let Some(pr) = preset {
        if !pr.vocoder_file.is_empty() {
            let rel = format!("models/{}", pr.vocoder_file);
            if let Some(found) = find_repo_relative(&rel).or_else(|| find_repo_relative(&pr.vocoder_file)) {
                return Ok(found);
            }
        }
    }
    find_repo_relative(DEFAULT_VOCODER_CLEAN_GAN_REL_PATH)
        .or_else(|| find_repo_relative(DEFAULT_VOCODER_SYNTHV_99_REL_PATH))
        .or_else(|| find_repo_relative(DEFAULT_VOCODER_V2_REL_PATH))
        .or_else(|| find_repo_relative(DEFAULT_VOCODER_V1_REL_PATH))
        .ok_or_else(|| {
            ToolError::Execution(format!(
                "could not locate default vocoder ('{DEFAULT_VOCODER_CLEAN_GAN_REL_PATH}', '{DEFAULT_VOCODER_SYNTHV_99_REL_PATH}', '{DEFAULT_VOCODER_V2_REL_PATH}', or '{DEFAULT_VOCODER_V1_REL_PATH}'); pass 'vocoder_path'"
            ))
        })
}

#[inline]
fn round3(v: f64) -> f64 {
    if v.is_finite() {
        (v * 1000.0).round() / 1000.0
    } else {
        0.0
    }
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

fn preset_to_json(p: &VoicePreset) -> JsonValue {
    JsonValue::Object(vec![
        ("id".to_string(), JsonValue::String(p.id.clone())),
        ("name".to_string(), JsonValue::String(p.name.clone())),
        (
            "category".to_string(),
            JsonValue::String(p.category.clone()),
        ),
        ("voice_id".to_string(), JsonValue::Number(p.voice_id as f64)),
        (
            "voice_slug".to_string(),
            JsonValue::String(p.voice_slug.clone()),
        ),
        (
            "display_name".to_string(),
            JsonValue::String(p.display_name.clone()),
        ),
        (
            "model_file".to_string(),
            JsonValue::String(p.model_file.clone()),
        ),
        (
            "vocoder".to_string(),
            JsonValue::String(p.vocoder.as_str().to_string()),
        ),
        (
            "vocoder_file".to_string(),
            JsonValue::String(p.vocoder_file.clone()),
        ),
        ("preview".to_string(), JsonValue::Bool(p.preview)),
        (
            "language".to_string(),
            JsonValue::String(p.language.clone()),
        ),
        (
            "mode".to_string(),
            JsonValue::String(p.sliders.mode.as_str().to_string()),
        ),
        (
            "tags".to_string(),
            JsonValue::Array(p.tags.iter().map(|t| JsonValue::String(t.clone())).collect()),
        ),
        (
            "range".to_string(),
            JsonValue::Object(vec![
                (
                    "midi_min".to_string(),
                    JsonValue::Number(p.range.midi_min as f64),
                ),
                (
                    "midi_max".to_string(),
                    JsonValue::Number(p.range.midi_max as f64),
                ),
                (
                    "label".to_string(),
                    JsonValue::String(p.range.label.clone()),
                ),
            ]),
        ),
        (
            "sweet_spot".to_string(),
            JsonValue::Object(vec![
                (
                    "midi_min".to_string(),
                    JsonValue::Number(p.sweet_spot.midi_min as f64),
                ),
                (
                    "midi_max".to_string(),
                    JsonValue::Number(p.sweet_spot.midi_max as f64),
                ),
                (
                    "label".to_string(),
                    JsonValue::String(p.sweet_spot.label.clone()),
                ),
                (
                    "recommended_midi".to_string(),
                    JsonValue::Number(p.sweet_spot.recommended_midi as f64),
                ),
            ]),
        ),
        (
            "prompt_equivalent".to_string(),
            JsonValue::String(p.prompt_equivalent.clone()),
        ),
        (
            "description".to_string(),
            JsonValue::String(p.description.clone()),
        ),
        ("sliders".to_string(), slider_state_to_json(&p.sliders)),
    ])
}

// ============================================================================
// Tool 1: ursula_presets
// ============================================================================

fn tool_presets(args: &JsonValue) -> Result<String, ToolError> {
    let presets_file = opt_str_arg(args, "presets_file")?;
    let path = resolve_presets_path(presets_file)?;
    let vault = PresetVault::load_from_file(&path).map_err(ToolError::Execution)?;

    let items: Vec<JsonValue> = vault.presets.iter().map(preset_to_json).collect();
    let report = JsonValue::Object(vec![
        ("ok".to_string(), JsonValue::Bool(true)),
        ("schema".to_string(), JsonValue::String(vault.schema)),
        ("version".to_string(), JsonValue::String(vault.version)),
        (
            "file".to_string(),
            JsonValue::String(path.display().to_string()),
        ),
        (
            "preset_count".to_string(),
            JsonValue::Number(vault.presets.len() as f64),
        ),
        ("presets".to_string(), JsonValue::Array(items)),
    ]);
    Ok(json::to_string_compact(&report))
}

// ============================================================================
// Tool 2: ursula_prompt_to_sliders
// ============================================================================

fn tool_prompt_to_sliders(args: &JsonValue) -> Result<String, ToolError> {
    let prompt_text = req_str_arg(args, "prompt")?;
    let preset_id_opt = opt_str_arg(args, "preset_id")?;
    let presets_file_opt = opt_str_arg(args, "presets_file")?;

    let (base_sliders, preset_id_val, preset_name_val) = if let Some(pid) = preset_id_opt {
        let path = resolve_presets_path(presets_file_opt)?;
        let vault = PresetVault::load_from_file(&path).map_err(ToolError::Execution)?;
        let preset = vault.find_by_id_or_name(pid).ok_or_else(|| {
            ToolError::Execution(format!("unknown preset '{pid}' in '{}'", path.display()))
        })?;
        (
            preset.sliders.clone(),
            JsonValue::String(preset.id.clone()),
            JsonValue::String(preset.name.clone()),
        )
    } else {
        (SliderState::default(), JsonValue::Null, JsonValue::Null)
    };

    let (sliders, matched_tags) = compile_prompt_to_sliders(&base_sliders, prompt_text);
    let report = JsonValue::Object(vec![
        ("ok".to_string(), JsonValue::Bool(true)),
        (
            "prompt".to_string(),
            JsonValue::String(prompt_text.to_string()),
        ),
        ("preset_id".to_string(), preset_id_val),
        ("preset_name".to_string(), preset_name_val),
        (
            "matched_tags".to_string(),
            JsonValue::Array(
                matched_tags
                    .iter()
                    .map(|t| JsonValue::String(t.clone()))
                    .collect(),
            ),
        ),
        (
            "matched_rules".to_string(),
            JsonValue::Array(matched_tags.into_iter().map(JsonValue::String).collect()),
        ),
        ("sliders".to_string(), slider_state_to_json(&sliders)),
    ]);
    Ok(json::to_string_compact(&report))
}

// ============================================================================
// Tool 3: ursula_clone_shell
// ============================================================================

fn tool_clone_shell(args: &JsonValue) -> Result<String, ToolError> {
    let wav_path_str = req_str_arg(args, "wav_path")?;
    let out_shell_opt = opt_str_arg(args, "out_shell_path")?;
    let name_opt = opt_str_arg(args, "name")?;

    let wav_path = Path::new(wav_path_str);
    let t0 = Instant::now();
    let shell = clone_shell_from_wav(wav_path, name_opt).map_err(ToolError::Execution)?;

    let saved = if let Some(out_path_str) = out_shell_opt {
        shell
            .save_shell(Path::new(out_path_str))
            .map_err(ToolError::Execution)?;
        true
    } else {
        false
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let shell_json = shell.to_json().map_err(ToolError::Execution)?;

    let report = JsonValue::Object(vec![
        ("ok".to_string(), JsonValue::Bool(true)),
        (
            "wav_path".to_string(),
            JsonValue::String(wav_path_str.to_string()),
        ),
        (
            "out_shell_path".to_string(),
            out_shell_opt
                .map(|s| JsonValue::String(s.to_string()))
                .unwrap_or(JsonValue::Null),
        ),
        ("saved".to_string(), JsonValue::Bool(saved)),
        (
            "integrity_sha256".to_string(),
            JsonValue::String(shell.integrity_sha256),
        ),
        ("elapsed_ms".to_string(), JsonValue::Number(round3(elapsed_ms))),
        ("shell".to_string(), shell_json),
    ]);
    Ok(json::to_string_compact(&report))
}

// ============================================================================
// Tool 4: ursula_verify_wav
// ============================================================================

fn tool_verify_wav(args: &JsonValue) -> Result<String, ToolError> {
    let wav_path_str = req_str_arg(args, "wav_path")?;
    let wav = read_wav_all(wav_path_str).map_err(ToolError::Execution)?;
    let num_frames = wav.num_frames();

    let raw_json = if wav.channels == 1 || wav.channels == 2 {
        verify_pcm_to_json(&wav.samples, wav.sample_rate, wav.channels as u32)
            .map_err(ToolError::Execution)?
    } else {
        let mono = wav.to_mono();
        verify_pcm_to_json(&mono, wav.sample_rate, 1).map_err(ToolError::Execution)?
    };

    let mut report = json::parse(&raw_json).map_err(ToolError::Execution)?;
    report.set("wav_path", JsonValue::String(wav_path_str.to_string()));
    report.set(
        "wav_format",
        JsonValue::String(wav.format.as_str().to_string()),
    );
    report.set("num_frames", JsonValue::Number(num_frames as f64));
    Ok(json::to_string_compact(&report))
}

// ============================================================================
// Shared Synthesis Engine for Tools 5 & 6 (ursula_sing & ursula_play_note)
// ============================================================================

enum McpAcousticModel {
    Flow1(VoxFlowModel),
    Flow2(VoxFlow2Model),
}

#[derive(Clone)]
struct McpSynthOpts {
    singer_id: usize,
    singer_blend: Vec<(usize, f32)>,
    seed: u64,
    breath: f32,
    tension: f32,
    clean_studio: f32,
    refine_steps: usize,
    refine_sigma: f32,
    use_duration_net: bool,
}

impl McpAcousticModel {
    fn from_file(path: &Path) -> Result<Self, String> {
        let data = fs::read(path)
            .map_err(|e| format!("failed to read acoustic model '{}': {e}", path.display()))?;
        if data.len() < 8 {
            return Err(format!(
                "acoustic model '{}' too short ({} bytes)",
                path.display(),
                data.len()
            ));
        }
        match &data[0..8] {
            m if m == VOXFLOW2_MAGIC => Ok(Self::Flow2(VoxFlow2Model::from_bytes(&data)?)),
            m if m == VOXFLOW1_MAGIC => Ok(Self::Flow1(VoxFlowModel::from_bytes(&data)?)),
            other => Err(format!(
                "unknown acoustic model magic {:?} in '{}' (expected VOXFLOW2 or VOXFLOW1)",
                other,
                path.display()
            )),
        }
    }

    fn tag(&self) -> &'static str {
        match self {
            Self::Flow1(_) => "VOXFLOW1",
            Self::Flow2(_) => "VOXFLOW2",
        }
    }

    fn n_singers(&self) -> usize {
        match self {
            Self::Flow1(m) => m.header.n_singers,
            Self::Flow2(m) => m.header.n_singers,
        }
    }

    fn sample_rate(&self) -> usize {
        match self {
            Self::Flow1(m) => m.header.sample_rate,
            Self::Flow2(m) => m.header.sample_rate,
        }
    }

    fn hop_length(&self) -> usize {
        match self {
            Self::Flow1(m) => m.header.hop_length,
            Self::Flow2(m) => m.header.hop_length,
        }
    }

    fn n_mels(&self) -> usize {
        match self {
            Self::Flow1(m) => m.header.n_mels,
            Self::Flow2(m) => m.header.n_mels,
        }
    }

    fn infer_score(
        &self,
        score: &[ScorePhoneme],
        opts: &McpSynthOpts,
    ) -> Result<FlowOutput, String> {
        match self {
            Self::Flow1(m) => {
                let p = FlowParams {
                    singer_id: opts.singer_id,
                    seed: opts.seed,
                    breath: opts.breath,
                    tension: opts.tension,
                    ..FlowParams::default()
                };
                m.infer_score(score, &p)
            }
            Self::Flow2(m) => {
                let p = Flow2Params {
                    singer_id: opts.singer_id,
                    singer_blend: opts.singer_blend.clone(),
                    seed: opts.seed,
                    breath: opts.breath,
                    tension: opts.tension,
                    clean_studio: opts.clean_studio,
                    refine_steps: opts.refine_steps,
                    refine_sigma: opts.refine_sigma,
                    use_duration_net: opts.use_duration_net,
                };
                m.infer_score(score, &p)
            }
        }
    }
}

enum McpVocoder {
    Nsf(VoxNsfModel),
    Vocos(VoxVocosModel),
}

impl McpVocoder {
    fn from_file(path: &Path) -> Result<Self, String> {
        let data = fs::read(path)
            .map_err(|e| format!("failed to read vocoder '{}': {e}", path.display()))?;
        if data.len() < 8 {
            return Err(format!(
                "vocoder '{}' too short ({} bytes)",
                path.display(),
                data.len()
            ));
        }
        match &data[0..8] {
            m if m == VOXVOC01_MAGIC || m == VOXVOC02_MAGIC => {
                Ok(Self::Vocos(VoxVocosModel::from_bytes(&data)?))
            }
            m if m == VOXNSF01_MAGIC => Ok(Self::Nsf(VoxNsfModel::from_bytes(&data)?)),
            other => Err(format!(
                "unknown vocoder magic {:?} in '{}' (expected VOXVOC01, VOXVOC02, or VOXNSF01)",
                other,
                path.display()
            )),
        }
    }

    fn tag(&self) -> &'static str {
        match self {
            Self::Nsf(_) => "VOXNSF01",
            Self::Vocos(m) => {
                if m.header.is_v2() {
                    "VOXVOC02"
                } else {
                    "VOXVOC01"
                }
            }
        }
    }

    fn sample_rate(&self) -> usize {
        match self {
            Self::Nsf(m) => m.header.sample_rate,
            Self::Vocos(m) => m.header.sample_rate,
        }
    }

    fn hop_length(&self) -> usize {
        match self {
            Self::Nsf(m) => m.header.hop_length,
            Self::Vocos(m) => m.header.hop_length,
        }
    }

    fn n_mels(&self) -> usize {
        match self {
            Self::Nsf(m) => m.header.n_mels,
            Self::Vocos(m) => m.header.n_mels,
        }
    }

    fn vocode_with_options(
        &self,
        mel: &[f32],
        f0_hz: &[f32],
        seed: u64,
        carrier_mode: VocoderCarrierMode,
        flag_or_mask: u32,
    ) -> Result<Vec<f32>, String> {
        match self {
            Self::Nsf(m) => {
                if carrier_mode != VocoderCarrierMode::ModelDefault || flag_or_mask != 0 {
                    return Err(
                        "carrier and phase_mod_noise require a VOXVOC01/VOXVOC02 vocoder (not VOXNSF01)"
                            .to_string(),
                    );
                }
                m.vocode(mel, f0_hz, seed)
            }
            Self::Vocos(m) => {
                if carrier_mode == VocoderCarrierMode::ModelDefault && flag_or_mask == 0 {
                    m.vocode(mel, f0_hz, seed)
                } else {
                    m.vocode_with_physics_options(
                        mel,
                        f0_hz,
                        None,
                        seed,
                        carrier_mode,
                        flag_or_mask,
                    )
                }
            }
        }
    }

    fn with_urslora1_blocks(&self, lora_blocks: &[String]) -> Result<Self, String> {
        match self {
            Self::Vocos(m) => Ok(Self::Vocos(m.with_urslora1_entries(lora_blocks)?)),
            Self::Nsf(_) => Err(
                "URSLORA1 voice-shell adapters require a VOXVOC01/VOXVOC02 vocoder (not VOXNSF01)"
                    .to_string(),
            ),
        }
    }
}

fn interleave_stereo(left: &[f32], right: &[f32]) -> Vec<f32> {
    let n = left.len().max(right.len());
    let mut out = Vec::with_capacity(n.saturating_mul(2));
    for i in 0..n {
        out.push(left.get(i).copied().unwrap_or(0.0));
        out.push(right.get(i).copied().unwrap_or(0.0));
    }
    out
}

fn synthesize_score_with_receipt(
    args: &JsonValue,
    score: &[ScorePhoneme],
    out_wav: &str,
    default_breath: f32,
    use_duration_net: bool,
) -> Result<JsonValue, ToolError> {
    let t0 = Instant::now();

    let singer_opt = opt_str_arg(args, "singer")?;
    let preset_id_opt = opt_str_arg(args, "preset_id")?;
    let presets_file_opt = opt_str_arg(args, "presets_file")?;
    let prompt_opt = opt_str_arg(args, "prompt")?;
    let shell_path_opt = opt_str_arg(args, "shell_path")?;
    let carrier_str_opt = opt_str_arg(args, "carrier")?;
    let phase_mod_noise = opt_bool_arg(args, "phase_mod_noise", false)?;
    let physics_preset_opt = opt_str_arg(args, "physics_preset")?;
    let double_track = opt_bool_arg(args, "double_track", false)?;
    let seed = opt_u64_arg(args, "seed")?.unwrap_or(42);
    let flow_path_opt = opt_str_arg(args, "flow_path")?;
    let vocoder_path_opt = opt_str_arg(args, "vocoder_path")?;
    let wav_format_opt = opt_str_arg(args, "wav_format")?;
    let breath_arg = opt_f32_arg(args, "breath")?;
    let tension_arg = opt_f32_arg(args, "tension")?;
    let clean_arg = opt_f32_arg(args, "clean_studio")?;
    let refine_steps_arg = opt_usize_arg(args, "refine_steps")?;
    let refine_sigma_arg = opt_f32_arg(args, "refine_sigma")?;

    let carrier_mode = match carrier_str_opt {
        Some(c) => VocoderCarrierMode::parse(c).map_err(ToolError::InvalidParams)?,
        None => VocoderCarrierMode::ModelDefault,
    };
    let vocoder_flag_mask: u32 = if phase_mod_noise {
        FLAG_PHASE_MOD_NOISE
    } else {
        0
    };
    let physics_sculpt = match physics_preset_opt {
        Some(name) => Some(PhysicsSculptParams::from_preset(name).map_err(ToolError::InvalidParams)?),
        None => None,
    };
    let wav_format = match wav_format_opt {
        Some(fmt) => WavFormat::from_str_name(fmt).map_err(ToolError::InvalidParams)?,
        None => WavFormat::Pcm16,
    };

    // Resolve optional preset & shell.
    let loaded_preset = if let Some(pid) = preset_id_opt {
        let ppath = resolve_presets_path(presets_file_opt)?;
        let vault = PresetVault::load_from_file(&ppath).map_err(ToolError::Execution)?;
        let pr = vault.find_by_id_or_name(pid).ok_or_else(|| {
            ToolError::Execution(format!("unknown preset '{pid}' in '{}'", ppath.display()))
        })?;
        Some(pr.clone())
    } else {
        None
    };

    let loaded_shell = if let Some(sp) = shell_path_opt {
        Some(load_shell(Path::new(sp)).map_err(ToolError::Execution)?)
    } else {
        None
    };

    let singer_id = if let Some(s) = singer_opt {
        resolve_singer_id(s).map_err(ToolError::InvalidParams)?
    } else if let Some(ref pr) = loaded_preset {
        pr.voice_id as usize
    } else if let Some(ref sh) = loaded_shell {
        sh.singer_blend.first().map(|&(id, _)| id).unwrap_or(0)
    } else {
        0
    };

    let singer_blend = loaded_shell
        .as_ref()
        .map(|sh| sh.singer_blend.clone())
        .unwrap_or_default();
    let lora_blocks = loaded_shell
        .as_ref()
        .map(|sh| sh.lora_blocks.clone())
        .unwrap_or_default();

    let has_slider_pipeline =
        loaded_preset.is_some() || loaded_shell.is_some() || prompt_opt.is_some();

    let (opts, slider_dsp, matched_tags) = if !has_slider_pipeline {
        (
            McpSynthOpts {
                singer_id,
                singer_blend,
                seed,
                breath: breath_arg.unwrap_or(default_breath).clamp(0.0, 1.0),
                tension: tension_arg.unwrap_or(0.0).clamp(-1.0, 1.0),
                clean_studio: clean_arg.unwrap_or(1.0).clamp(0.0, 1.0),
                refine_steps: refine_steps_arg.unwrap_or(presets::REFINE_STEPS_DEFAULT as usize),
                refine_sigma: refine_sigma_arg.unwrap_or(presets::REFINE_SIGMA_DEFAULT).max(0.0),
                use_duration_net,
            },
            None,
            Vec::new(),
        )
    } else {
        let base_sliders = if let Some(ref pr) = loaded_preset {
            pr.sliders.clone()
        } else if let Some(ref sh) = loaded_shell {
            sh.sliders.clone()
        } else {
            SliderState {
                breath: default_breath,
                tension: 0.0,
                clean_studio: 1.0,
                refine_steps: presets::REFINE_STEPS_DEFAULT,
                refine_sigma: presets::REFINE_SIGMA_DEFAULT,
                ..SliderState::default()
            }
        };

        let (mut sliders, tags) = if let Some(prompt_str) = prompt_opt {
            compile_prompt_to_sliders(&base_sliders, prompt_str)
        } else {
            (base_sliders.clamped(), Vec::new())
        };

        let breath = breath_arg.unwrap_or(sliders.breath).clamp(0.0, 1.0);
        let tension = tension_arg.unwrap_or(sliders.tension).clamp(-1.0, 1.0);
        let clean_studio = clean_arg.unwrap_or(sliders.clean_studio).clamp(0.0, 1.0);
        let refine_steps = refine_steps_arg.unwrap_or(sliders.refine_steps as usize);
        let refine_sigma = refine_sigma_arg.unwrap_or(sliders.refine_sigma).max(0.0);

        sliders.breath = breath;
        sliders.tension = tension;
        sliders.clean_studio = clean_studio;
        sliders.refine_steps = refine_steps.min(u32::MAX as usize) as u32;
        sliders.refine_sigma = refine_sigma;
        let sliders = sliders.clamped();

        (
            McpSynthOpts {
                singer_id,
                singer_blend,
                seed,
                breath,
                tension,
                clean_studio,
                refine_steps,
                refine_sigma,
                use_duration_net,
            },
            Some(sliders),
            tags,
        )
    };

    let flow_path = resolve_flow_path(flow_path_opt, loaded_preset.as_ref(), singer_id)?;
    let vocoder_path = resolve_vocoder_path(vocoder_path_opt, loaded_preset.as_ref())?;

    let acoustic = McpAcousticModel::from_file(&flow_path).map_err(ToolError::Execution)?;
    let mut vocoder = McpVocoder::from_file(&vocoder_path).map_err(ToolError::Execution)?;

    if singer_id >= acoustic.n_singers() {
        return Err(ToolError::Execution(format!(
            "singer_id {singer_id} out of range for model '{}' (n_singers={})",
            flow_path.display(),
            acoustic.n_singers()
        )));
    }
    if acoustic.sample_rate() != vocoder.sample_rate()
        || acoustic.hop_length() != vocoder.hop_length()
        || acoustic.n_mels() != vocoder.n_mels()
    {
        return Err(ToolError::Execution(format!(
            "model mismatch: {}(sr={}, hop={}, mels={}) vs {}(sr={}, hop={}, mels={})",
            acoustic.tag(),
            acoustic.sample_rate(),
            acoustic.hop_length(),
            acoustic.n_mels(),
            vocoder.tag(),
            vocoder.sample_rate(),
            vocoder.hop_length(),
            vocoder.n_mels()
        )));
    }
    if !lora_blocks.is_empty() {
        vocoder = vocoder
            .with_urslora1_blocks(&lora_blocks)
            .map_err(ToolError::Execution)?;
    }

    let sr = vocoder.sample_rate() as u32;
    let hop = vocoder.hop_length();
    let n_mels = vocoder.n_mels();

    let (n_frames, channels, pcm_for_verify) = if double_track {
        let seed_r = double_track_right_seed(opts.seed);
        let opts_r = McpSynthOpts {
            seed: seed_r,
            ..opts.clone()
        };
        let slider_ref = slider_dsp.as_ref();
        let (res_l, res_r) = std::thread::scope(|s| {
            let h_l = s.spawn(|| -> Result<(usize, Vec<f32>), String> {
                let mut flow_l = acoustic.infer_score(score, &opts)?;
                if let Some(sl) = slider_ref {
                    apply_slider_expression_to_f0(&mut flow_l.f0_hz, hop, sr, sl);
                    apply_formant_shift_to_mel(
                        &mut flow_l.mel,
                        n_mels,
                        flow_l.n_frames,
                        sl.formant_shift_st,
                    );
                }
                let w = vocoder.vocode_with_options(
                    &flow_l.mel,
                    &flow_l.f0_hz,
                    opts.seed,
                    carrier_mode,
                    vocoder_flag_mask,
                )?;
                Ok((flow_l.n_frames, w))
            });
            let r = (|| -> Result<Vec<f32>, String> {
                let mut flow_r = acoustic.infer_score(score, &opts_r)?;
                if let Some(sl) = slider_ref {
                    apply_slider_expression_to_f0(&mut flow_r.f0_hz, hop, sr, sl);
                    apply_formant_shift_to_mel(
                        &mut flow_r.mel,
                        n_mels,
                        flow_r.n_frames,
                        sl.formant_shift_st,
                    );
                }
                vocoder.vocode_with_options(
                    &flow_r.mel,
                    &flow_r.f0_hz,
                    seed_r,
                    carrier_mode,
                    vocoder_flag_mask,
                )
            })();
            let l = h_l
                .join()
                .unwrap_or_else(|_| Err("left double-track worker panicked".to_string()));
            (l, r)
        });
        let (n_frames_l, wav_l) = res_l.map_err(ToolError::Execution)?;
        let wav_r = res_r.map_err(ToolError::Execution)?;

        let (mut out_l, mut out_r) = if let Some(ref sl) = slider_dsp {
            let mut per_ch = sl.clone();
            per_ch.double_width = 0.0;
            let (pl, _) = apply_slider_dsp(&wav_l, sr, &per_ch);
            let (pr, _) = apply_slider_dsp(&wav_r, sr, &per_ch);
            (pl, pr)
        } else {
            (wav_l, wav_r)
        };

        if let Some(ref phys) = physics_sculpt {
            let mut phys_l = phys.clone();
            phys_l.seed = opts.seed;
            let mut phys_r = phys.clone();
            phys_r.seed = seed_r;
            let _ = apply_physics_sculpt_with_stats(&mut out_l, sr, &phys_l);
            let _ = apply_physics_sculpt_with_stats(&mut out_r, sr, &phys_r);
        }

        write_wav_stereo_format(out_wav, &out_l, &out_r, sr, wav_format)
            .map_err(ToolError::Execution)?;
        (n_frames_l, 2u32, interleave_stereo(&out_l, &out_r))
    } else {
        let mut flow_l = acoustic
            .infer_score(score, &opts)
            .map_err(ToolError::Execution)?;
        if let Some(ref sl) = slider_dsp {
            apply_slider_expression_to_f0(&mut flow_l.f0_hz, hop, sr, sl);
            apply_formant_shift_to_mel(
                &mut flow_l.mel,
                n_mels,
                flow_l.n_frames,
                sl.formant_shift_st,
            );
        }
        let wav_l = vocoder
            .vocode_with_options(
                &flow_l.mel,
                &flow_l.f0_hz,
                opts.seed,
                carrier_mode,
                vocoder_flag_mask,
            )
            .map_err(ToolError::Execution)?;

        if let Some(ref sl) = slider_dsp {
            let (mut proc_l, opt_r) = apply_slider_dsp(&wav_l, sr, sl);
            if let Some(mut proc_r) = opt_r {
                if let Some(ref phys) = physics_sculpt {
                    let mut phys_l = phys.clone();
                    phys_l.seed = opts.seed;
                    let mut phys_r = phys.clone();
                    phys_r.seed = opts
                        .seed
                        .wrapping_add(1337)
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let _ = apply_physics_sculpt_with_stats(&mut proc_l, sr, &phys_l);
                    let _ = apply_physics_sculpt_with_stats(&mut proc_r, sr, &phys_r);
                }
                write_wav_stereo_format(out_wav, &proc_l, &proc_r, sr, wav_format)
                    .map_err(ToolError::Execution)?;
                (flow_l.n_frames, 2u32, interleave_stereo(&proc_l, &proc_r))
            } else {
                if let Some(ref phys) = physics_sculpt {
                    let mut phys_l = phys.clone();
                    phys_l.seed = opts.seed;
                    let _ = apply_physics_sculpt_with_stats(&mut proc_l, sr, &phys_l);
                }
                write_wav_mono_format(out_wav, &proc_l, sr, wav_format)
                    .map_err(ToolError::Execution)?;
                (flow_l.n_frames, 1u32, proc_l)
            }
        } else {
            let mut proc_l = wav_l;
            if let Some(ref phys) = physics_sculpt {
                let mut phys_l = phys.clone();
                phys_l.seed = opts.seed;
                let _ = apply_physics_sculpt_with_stats(&mut proc_l, sr, &phys_l);
            }
            write_wav_mono_format(out_wav, &proc_l, sr, wav_format)
                .map_err(ToolError::Execution)?;
            (flow_l.n_frames, 1u32, proc_l)
        }
    };

    let receipt_raw =
        verify_pcm_to_json(&pcm_for_verify, sr, channels).map_err(ToolError::Execution)?;
    let quality_receipt = json::parse(&receipt_raw).map_err(ToolError::Execution)?;

    let frames_out = pcm_for_verify.len() / (channels as usize).max(1);
    let dur_sec = (frames_out as f64) / (sr as f64);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let rtf = (elapsed_ms * 1e-3) / dur_sec.max(1e-6);
    let singer_slug = SINGERS.get(singer_id).copied().unwrap_or("unknown");

    Ok(JsonValue::Object(vec![
        ("ok".to_string(), JsonValue::Bool(true)),
        ("out_wav".to_string(), JsonValue::String(out_wav.to_string())),
        (
            "acoustic_model".to_string(),
            JsonValue::String(acoustic.tag().to_string()),
        ),
        (
            "vocoder_model".to_string(),
            JsonValue::String(vocoder.tag().to_string()),
        ),
        (
            "flow_path".to_string(),
            JsonValue::String(flow_path.display().to_string()),
        ),
        (
            "vocoder_path".to_string(),
            JsonValue::String(vocoder_path.display().to_string()),
        ),
        ("singer_id".to_string(), JsonValue::Number(singer_id as f64)),
        (
            "singer_slug".to_string(),
            JsonValue::String(singer_slug.to_string()),
        ),
        ("n_frames".to_string(), JsonValue::Number(n_frames as f64)),
        ("sample_rate".to_string(), JsonValue::Number(sr as f64)),
        ("channels".to_string(), JsonValue::Number(channels as f64)),
        (
            "wav_format".to_string(),
            JsonValue::String(wav_format.as_str().to_string()),
        ),
        ("double_track".to_string(), JsonValue::Bool(double_track)),
        (
            "carrier".to_string(),
            JsonValue::String(carrier_mode.as_str().to_string()),
        ),
        (
            "phase_mod_noise".to_string(),
            JsonValue::Bool(phase_mod_noise),
        ),
        (
            "physics_preset".to_string(),
            physics_sculpt
                .as_ref()
                .map(|p| JsonValue::String(p.preset_name.clone()))
                .unwrap_or(JsonValue::Null),
        ),
        ("seed".to_string(), JsonValue::Number(seed as f64)),
        (
            "matched_tags".to_string(),
            JsonValue::Array(matched_tags.into_iter().map(JsonValue::String).collect()),
        ),
        ("elapsed_ms".to_string(), JsonValue::Number(round3(elapsed_ms))),
        ("rtf".to_string(), JsonValue::Number(round3(rtf))),
        ("quality_receipt".to_string(), quality_receipt),
    ]))
}

// ============================================================================
// Tool 5: ursula_sing
// ============================================================================

fn tool_sing(args: &JsonValue) -> Result<String, ToolError> {
    let lyrics = req_str_arg(args, "lyrics")?;
    let midi_csv = req_str_arg(args, "midi_csv")?;
    let out_wav = req_str_arg(args, "out_wav")?;
    let lang_opt = opt_str_arg(args, "lang")?;
    if let Some(l) = lang_opt {
        match l.trim().to_ascii_lowercase().as_str() {
            "en" | "english" | "ja" | "jp" | "japanese" | "sv" | "se" | "swedish" => {}
            other => {
                return Err(ToolError::InvalidParams(format!(
                    "Invalid params: unsupported lang '{other}' (expected en, ja, or sv)"
                )));
            }
        }
    }
    let tempo_bpm = opt_f32_arg(args, "tempo_bpm")?.unwrap_or(100.0);
    if tempo_bpm <= 0.0 || !tempo_bpm.is_finite() {
        return Err(ToolError::InvalidParams(format!(
            "Invalid params: tempo_bpm must be > 0, got {tempo_bpm}"
        )));
    }

    let score = align_lyrics_and_midi_lang(lyrics, midi_csv, tempo_bpm, lang_opt)
        .map_err(ToolError::InvalidParams)?;

    let mut report = synthesize_score_with_receipt(args, &score, out_wav, 0.2, true)?;
    report.set("lyrics", JsonValue::String(lyrics.to_string()));
    report.set("midi_csv", JsonValue::String(midi_csv.to_string()));
    report.set("tempo_bpm", JsonValue::Number(round4(tempo_bpm)));
    if let Some(l) = lang_opt {
        report.set("lang", JsonValue::String(l.to_string()));
    }
    Ok(json::to_string_compact(&report))
}

// ============================================================================
// Tool 6: ursula_play_note
// ============================================================================

fn tool_play_note(args: &JsonValue) -> Result<String, ToolError> {
    let vowel = req_str_arg(args, "vowel")?;
    let midi = req_f32_arg(args, "midi")?;
    let dur_sec = req_f32_arg(args, "dur_sec")?;
    let out_wav = req_str_arg(args, "out_wav")?;

    if !midi.is_finite() || !(1.0..=127.0).contains(&midi) {
        return Err(ToolError::InvalidParams(format!(
            "Invalid params: midi must be in 1..=127, got {midi}"
        )));
    }
    if !dur_sec.is_finite() || dur_sec <= 0.0 || dur_sec > 60.0 {
        return Err(ToolError::InvalidParams(format!(
            "Invalid params: dur_sec must be in (0.0, 60.0], got {dur_sec}"
        )));
    }

    let score = build_play_note_score(vowel, midi, dur_sec).map_err(ToolError::InvalidParams)?;

    let mut report = synthesize_score_with_receipt(args, &score, out_wav, 0.15, false)?;
    report.set("vowel", JsonValue::String(vowel.to_string()));
    report.set("midi", JsonValue::Number(round4(midi)));
    report.set("dur_sec", JsonValue::Number(round4(dur_sec)));
    Ok(json::to_string_compact(&report))
}

// ============================================================================
// Tool 7: ursula_bench
// ============================================================================

fn tool_bench(args: &JsonValue) -> Result<String, ToolError> {
    let flow_path_opt = opt_str_arg(args, "flow_path")?;
    let vocoder_path_opt = opt_str_arg(args, "vocoder_path")?;

    let mut cfg = BenchConfig::default();
    if let Some(iters) = opt_usize_arg(args, "iters")? {
        cfg.iters = iters;
    }
    if let Some(warmup) = opt_usize_arg(args, "warmup")? {
        cfg.warmup = warmup;
    }
    cfg.phrase_mode = opt_bool_arg(args, "phrase_mode", cfg.phrase_mode)?;
    cfg.double_track = opt_bool_arg(args, "double_track", cfg.double_track)?;
    if let Some(dur) = opt_f32_arg(args, "note_dur_sec")? {
        cfg.note_dur_sec = dur;
    }
    if let Some(steps) = opt_usize_arg(args, "refine_steps")? {
        cfg.refine_steps = u32::try_from(steps).map_err(|_| {
            ToolError::InvalidParams(format!("Invalid params: refine_steps {steps} overflow"))
        })?;
    }
    if let Some(preset) = opt_str_arg(args, "physics_preset")? {
        cfg.physics_preset = preset.to_string();
    }

    cfg.validate().map_err(ToolError::InvalidParams)?;

    let flow_path = resolve_flow_path(flow_path_opt, None, 0)?;
    let vocoder_path = resolve_vocoder_path(vocoder_path_opt, None)?;

    let flow_str = flow_path.to_string_lossy().into_owned();
    let voc_str = vocoder_path.to_string_lossy().into_owned();
    let report =
        run_bench_from_paths(&flow_str, &voc_str, &cfg).map_err(ToolError::Execution)?;

    let mut val = json::parse(&report.to_json()).map_err(ToolError::Execution)?;
    val.set("ok", JsonValue::Bool(true));
    val.set("flow_path", JsonValue::String(flow_str));
    val.set("vocoder_path", JsonValue::String(voc_str));
    val.set("iters", JsonValue::Number(cfg.iters as f64));
    val.set("warmup", JsonValue::Number(cfg.warmup as f64));
    val.set("phrase_mode", JsonValue::Bool(cfg.phrase_mode));
    val.set("double_track", JsonValue::Bool(cfg.double_track));
    val.set("physics_preset", JsonValue::String(cfg.physics_preset));
    Ok(json::to_string_compact(&val))
}

// ============================================================================
// Tool 8: ursula_svc
// ============================================================================

fn call_ursula_svc(args: &JsonValue) -> Result<String, ToolError> {
    let in_wav = req_str_arg(args, "in_wav")?;
    let out_wav = req_str_arg(args, "out_wav")?;
    let vocoder_path_opt = opt_str_arg(args, "vocoder_path")?;
    let pitch_shift_st = opt_f32_arg(args, "pitch_shift_st")?.unwrap_or(0.0);
    let formant_shift_st = opt_f32_arg(args, "formant_shift_st")?.unwrap_or(0.0);
    let carrier_str_opt = opt_str_arg(args, "carrier")?;
    let phase_mod_noise = opt_bool_arg(args, "phase_mod_noise", false)?;
    let physics_preset_opt = opt_str_arg(args, "physics_preset")?;
    let shell_path_opt = opt_str_arg(args, "shell_path")?;
    let prompt_opt = opt_str_arg(args, "prompt")?;
    let seed = opt_u64_arg(args, "seed")?.unwrap_or(42);
    let wav_format_opt = opt_str_arg(args, "wav_format")?;

    let carrier_mode = match carrier_str_opt {
        Some(c) => VocoderCarrierMode::parse(c).map_err(ToolError::InvalidParams)?,
        None => VocoderCarrierMode::ModelDefault,
    };
    if let Some(preset) = physics_preset_opt {
        let _ = PhysicsSculptParams::from_preset(preset).map_err(ToolError::InvalidParams)?;
    }
    let wav_format = match wav_format_opt {
        Some(fmt) => WavFormat::from_str_name(fmt).map_err(ToolError::InvalidParams)?,
        None => WavFormat::Pcm16,
    };

    let wav_in = read_wav_all(in_wav).map_err(ToolError::Execution)?;
    let mono_in = if wav_in.channels <= 1 {
        wav_in.samples
    } else {
        wav_in.to_mono()
    };

    let vocoder_path = resolve_vocoder_path(vocoder_path_opt, None)?;
    let voc_bytes = fs::read(&vocoder_path).map_err(|e| {
        ToolError::Execution(format!(
            "failed to read vocoder '{}': {e}",
            vocoder_path.display()
        ))
    })?;
    let vocoder = VoxVocosModel::from_bytes(&voc_bytes).map_err(ToolError::Execution)?;

    let opts = SvcOptions {
        pitch_shift_st,
        formant_shift_st,
        carrier_mode,
        phase_mod_noise,
        physics_preset: physics_preset_opt.map(ToString::to_string),
        shell_path: shell_path_opt.map(ToString::to_string),
        prompt: prompt_opt.map(ToString::to_string),
        seed,
    };

    let res =
        convert_audio_svc(&mono_in, wav_in.sample_rate, &vocoder, &opts).map_err(ToolError::Execution)?;
    write_wav_mono_format(out_wav, &res.samples, res.sample_rate, wav_format)
        .map_err(ToolError::Execution)?;

    let quality_raw =
        verify_pcm_to_json(&res.samples, res.sample_rate, 1).map_err(ToolError::Execution)?;
    let quality = json::parse(&quality_raw).map_err(ToolError::Execution)?;

    let dur_sec = (res.samples.len() as f64) / (res.sample_rate.max(1) as f64);
    let rtf = (res.elapsed_ms * 1e-3) / dur_sec.max(1e-6);

    let report = JsonValue::Object(vec![
        ("ok".to_string(), JsonValue::Bool(true)),
        ("in_wav".to_string(), JsonValue::String(in_wav.to_string())),
        ("out_wav".to_string(), JsonValue::String(out_wav.to_string())),
        (
            "vocoder_path".to_string(),
            JsonValue::String(vocoder_path.display().to_string()),
        ),
        (
            "sample_rate".to_string(),
            JsonValue::Number(res.sample_rate as f64),
        ),
        ("n_frames".to_string(), JsonValue::Number(res.n_frames as f64)),
        ("duration_sec".to_string(), JsonValue::Number(round3(dur_sec))),
        (
            "wav_format".to_string(),
            JsonValue::String(wav_format.as_str().to_string()),
        ),
        ("elapsed_ms".to_string(), JsonValue::Number(round3(res.elapsed_ms))),
        ("mel_ms".to_string(), JsonValue::Number(round3(res.mel_ms))),
        ("f0_ms".to_string(), JsonValue::Number(round3(res.f0_ms))),
        ("vocode_ms".to_string(), JsonValue::Number(round3(res.vocode_ms))),
        ("rtf".to_string(), JsonValue::Number(round3(rtf))),
        (
            "median_src_f0_hz".to_string(),
            JsonValue::Number(round3(res.median_src_f0_hz as f64)),
        ),
        (
            "median_dst_f0_hz".to_string(),
            JsonValue::Number(round3(res.median_dst_f0_hz as f64)),
        ),
        (
            "pitch_shift_st".to_string(),
            JsonValue::Number(round4(pitch_shift_st)),
        ),
        (
            "formant_shift_st".to_string(),
            JsonValue::Number(round4(formant_shift_st)),
        ),
        (
            "carrier".to_string(),
            JsonValue::String(carrier_mode.as_str().to_string()),
        ),
        (
            "phase_mod_noise".to_string(),
            JsonValue::Bool(phase_mod_noise),
        ),
        (
            "physics_preset".to_string(),
            physics_preset_opt
                .map(|p| JsonValue::String(p.to_string()))
                .unwrap_or(JsonValue::Null),
        ),
        ("seed".to_string(), JsonValue::Number(seed as f64)),
        ("quality".to_string(), quality),
    ]);
    Ok(json::to_string_compact(&report))
}

// ============================================================================
// Tool 9: ursula_npc_parse
// ============================================================================

fn build_syllable_words_for_melody(text: &str) -> Vec<Vec<(Vec<String>, bool)>> {
    let mut out = Vec::new();
    for raw_word in text.split_whitespace() {
        let clean: String = raw_word
            .chars()
            .filter(|c| c.is_ascii_alphabetic() || *c == '\'')
            .collect();
        if clean.is_empty() {
            continue;
        }
        let lower = clean.to_ascii_lowercase();
        let is_func = matches!(
            lower.as_str(),
            "a" | "an" | "the" | "and" | "or" | "of" | "to" | "in" | "on" | "at" | "for" | "is"
                | "are" | "was" | "were" | "be" | "my" | "your" | "his" | "her" | "our" | "their"
                | "it" | "oh" | "but" | "by" | "with" | "from" | "as"
        );
        let syls = word_to_syllables(&clean);
        if syls.is_empty() {
            continue;
        }
        let word_syls: Vec<(Vec<String>, bool)> = syls
            .into_iter()
            .enumerate()
            .map(|(i, phs)| {
                let ph_vec = phs.into_iter().map(ToString::to_string).collect();
                (ph_vec, !is_func && i == 0)
            })
            .collect();
        out.push(word_syls);
    }
    out
}

fn call_ursula_npc_parse(args: &JsonValue) -> Result<String, ToolError> {
    let script = req_str_arg(args, "script")?;
    let voice = opt_str_arg(args, "voice")?.unwrap_or("npc");
    let base_f0_hz = opt_f32_arg(args, "base_f0_hz")?.unwrap_or(185.0);
    let default_mood = opt_str_arg(args, "mood")?.unwrap_or("tavern");
    let default_bpm = opt_f32_arg(args, "bpm")?.unwrap_or(96.0);

    let parsed = parse_npc_script(script, &NpcTelemetry::default());
    let range = VocalRange::from_median_f0_hz(base_f0_hz);

    let mut segments_json = Vec::with_capacity(parsed.segments.len());
    let mut melodies_json = Vec::new();
    let mut nonverbal_count = 0usize;
    let mut pause_count = 0usize;

    for seg in &parsed.segments {
        let tel_val = json::parse(&seg.telemetry.to_json()).unwrap_or(JsonValue::Null);
        match &seg.kind {
            NpcSegmentKind::Speak { text } => {
                segments_json.push(JsonValue::Object(vec![
                    ("index".to_string(), JsonValue::Number(seg.index as f64)),
                    ("kind".to_string(), JsonValue::String("speak".to_string())),
                    ("text".to_string(), JsonValue::String(text.clone())),
                    ("telemetry".to_string(), tel_val),
                ]));
            }
            NpcSegmentKind::Sing { text, directive } => {
                let mood_str = directive
                    .mood
                    .map(|m| m.as_str())
                    .unwrap_or(default_mood);
                let bpm = directive.bpm.unwrap_or(default_bpm);
                let seed_key = directive.seed_key.as_deref().unwrap_or(voice);
                let seed = fnv1a_seed(seed_key, text);
                let syl_words = build_syllable_words_for_melody(text);
                let req = MelodyRequest {
                    text,
                    mood: mood_str,
                    scale_override: directive.scale.as_deref(),
                    bpm,
                    range,
                    authored_midi: &directive.notes_midi,
                    seed,
                };
                let melody = compose_melody(&req, &syl_words);
                let mel_val = json::parse(&melody.to_summary_json()).unwrap_or(JsonValue::Null);
                melodies_json.push(JsonValue::Object(vec![
                    ("segment_index".to_string(), JsonValue::Number(seg.index as f64)),
                    ("text".to_string(), JsonValue::String(text.clone())),
                    ("phonemes_score".to_string(), JsonValue::String(melody.to_phonemes_score())),
                    ("melody".to_string(), mel_val.clone()),
                ]));
                segments_json.push(JsonValue::Object(vec![
                    ("index".to_string(), JsonValue::Number(seg.index as f64)),
                    ("kind".to_string(), JsonValue::String("sing".to_string())),
                    ("text".to_string(), JsonValue::String(text.clone())),
                    ("mood".to_string(), JsonValue::String(mood_str.to_string())),
                    ("bpm".to_string(), JsonValue::Number(round3(bpm as f64))),
                    ("melody".to_string(), mel_val),
                    ("telemetry".to_string(), tel_val),
                ]));
            }
            NpcSegmentKind::NonVerbal { cue, intensity } => {
                nonverbal_count += 1;
                segments_json.push(JsonValue::Object(vec![
                    ("index".to_string(), JsonValue::Number(seg.index as f64)),
                    ("kind".to_string(), JsonValue::String("nonverbal".to_string())),
                    ("cue".to_string(), JsonValue::String(cue.as_str().to_string())),
                    ("intensity".to_string(), JsonValue::Number(round3(*intensity as f64))),
                    ("telemetry".to_string(), tel_val),
                ]));
            }
            NpcSegmentKind::Pause { seconds } => {
                pause_count += 1;
                segments_json.push(JsonValue::Object(vec![
                    ("index".to_string(), JsonValue::Number(seg.index as f64)),
                    ("kind".to_string(), JsonValue::String("pause".to_string())),
                    ("seconds".to_string(), JsonValue::Number(round3(*seconds as f64))),
                    ("telemetry".to_string(), tel_val),
                ]));
            }
        }
    }

    let report = JsonValue::Object(vec![
        ("ok".to_string(), JsonValue::Bool(true)),
        ("default_mode".to_string(), JsonValue::String("speak".to_string())),
        ("has_singing".to_string(), JsonValue::Bool(parsed.has_singing())),
        ("speak_count".to_string(), JsonValue::Number(parsed.speak_segment_count() as f64)),
        ("sing_count".to_string(), JsonValue::Number(parsed.sing_segment_count() as f64)),
        ("nonverbal_count".to_string(), JsonValue::Number(nonverbal_count as f64)),
        ("pause_count".to_string(), JsonValue::Number(pause_count as f64)),
        ("segments".to_string(), JsonValue::Array(segments_json)),
        ("melodies".to_string(), JsonValue::Array(melodies_json)),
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
    Ok(json::to_string_compact(&report))
}

// ============================================================================
// Tool 10: ursula_voice_dna_extract
// ============================================================================

fn call_ursula_voice_dna_extract(args: &JsonValue) -> Result<String, ToolError> {
    let wav_path = req_str_arg(args, "wav_path")?;
    let out_dna_opt = opt_str_arg(args, "out_dna_path")?;
    let name_opt = opt_str_arg(args, "name")?;

    let wav_data = read_wav_all(wav_path).map_err(ToolError::Execution)?;
    let mono = if wav_data.channels <= 1 {
        wav_data.samples
    } else {
        wav_data.to_mono()
    };
    let label = name_opt
        .filter(|s| !s.trim().is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| {
            Path::new(wav_path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("voice")
                .to_string()
        });

    let t0 = Instant::now();
    let dna =
        extract_voice_dna_from_pcm(&label, &mono, wav_data.sample_rate).map_err(ToolError::Execution)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let dna_bytes = dna.to_bytes();
    let sha256 = sha256_hex(&dna_bytes);

    let saved = if let Some(out_path) = out_dna_opt {
        if let Some(parent) = Path::new(out_path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    ToolError::Execution(format!(
                        "failed to create output directory '{}': {e}",
                        parent.display()
                    ))
                })?;
            }
        }
        fs::write(out_path, &dna_bytes).map_err(|e| {
            ToolError::Execution(format!("failed to write .dna file '{out_path}': {e}"))
        })?;
        true
    } else {
        false
    };

    let mut val = json::parse(&dna.to_json()).map_err(ToolError::Execution)?;
    val.set("ok", JsonValue::Bool(true));
    val.set("wav_path", JsonValue::String(wav_path.to_string()));
    val.set("elapsed_ms", JsonValue::Number(round3(elapsed_ms)));
    val.set("dna_bytes", JsonValue::Number(dna_bytes.len() as f64));
    val.set("sha256", JsonValue::String(sha256));
    val.set("saved", JsonValue::Bool(saved));
    if let Some(out_path) = out_dna_opt {
        val.set("out_dna_path", JsonValue::String(out_path.to_string()));
    }
    Ok(json::to_string_compact(&val))
}

// ============================================================================
// Tool 11: ursula_speak
// ============================================================================

fn ensure_parent_dir(path: &str) -> Result<(), ToolError> {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                ToolError::Execution(format!(
                    "failed to create directory '{}': {e}",
                    parent.display()
                ))
            })?;
        }
    }
    Ok(())
}

fn resolve_speak_speaker_bin(
    explicit: Option<&str>,
    prosody_bin: &Path,
    flow_bin: &Path,
) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(PathBuf::from(p));
    }
    for rel in [
        "ursula_ecapa_tiny.bin",
        "models/ursula_ecapa_tiny.bin",
        "models/speech/ursula_ecapa_tiny.bin",
    ] {
        if let Some(found) = find_repo_relative(rel) {
            return Some(found);
        }
    }
    if let Some(parent) = prosody_bin.parent() {
        let cand = parent.join("ursula_ecapa_tiny.bin");
        if cand.is_file() {
            return Some(cand);
        }
    }
    if let Some(parent) = flow_bin.parent() {
        let cand = parent.join("ursula_ecapa_tiny.bin");
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn resolve_speak_model_path(
    explicit: Option<&str>,
    fallbacks: &[&str],
    arg_name: &str,
    label: &str,
) -> Result<PathBuf, ToolError> {
    if let Some(p) = explicit {
        return Ok(PathBuf::from(p));
    }
    for rel in fallbacks {
        if let Some(found) = find_repo_relative(rel) {
            return Ok(found);
        }
    }
    Err(ToolError::Execution(format!(
        "missing {label} binary (pass '{arg_name}' or place it in models/)"
    )))
}

fn normalize_speaker_emb(mut emb: [f32; VOICE_DNA_DIM]) -> Result<[f32; VOICE_DNA_DIM], String> {
    let mut sq_sum = 0.0_f64;
    for (i, &v) in emb.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("non-finite speaker_emb[{i}]: {v}"));
        }
        sq_sum += (v as f64) * (v as f64);
    }
    let norm = sq_sum.sqrt();
    if norm <= 1e-8 || !norm.is_finite() {
        return Err("speaker_emb has zero or invalid L2 norm".to_string());
    }
    let inv = (1.0 / norm) as f32;
    for v in &mut emb {
        *v *= inv;
    }
    Ok(emb)
}

fn load_speaker_emb_file(path: &str) -> Result<[f32; VOICE_DNA_DIM], String> {
    let raw = fs::read(path)
        .map_err(|e| format!("failed to read speaker_emb '{path}': {e}"))?;
    let is_json_ext = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    let first_non_ws = raw.iter().copied().find(|b| !b.is_ascii_whitespace());
    if is_json_ext || matches!(first_non_ws, Some(b'{' | b'[')) {
        let text = std::str::from_utf8(&raw)
            .map_err(|e| format!("speaker_emb JSON '{path}' is invalid UTF-8: {e}"))?;
        let val = json::parse(text)
            .map_err(|e| format!("failed to parse speaker_emb JSON '{path}': {e}"))?;
        let arr = if let Some(a) = val.as_array() {
            a
        } else if let Some(a) = val.get("embedding").and_then(JsonValue::as_array) {
            a
        } else if let Some(a) = val.get("speaker_emb").and_then(JsonValue::as_array) {
            a
        } else {
            return Err(format!(
                "speaker_emb JSON '{path}' must be a {VOICE_DNA_DIM}-element array or object with 'embedding'/'speaker_emb'"
            ));
        };
        if arr.len() != VOICE_DNA_DIM {
            return Err(format!(
                "speaker_emb JSON '{path}' length mismatch: got {}, expected {VOICE_DNA_DIM}",
                arr.len()
            ));
        }
        let mut emb = [0.0_f32; VOICE_DNA_DIM];
        for (i, item) in arr.iter().enumerate() {
            let n = item.as_f64().ok_or_else(|| {
                format!("speaker_emb JSON '{path}' element [{i}] is not a number")
            })?;
            if !n.is_finite() {
                return Err(format!("speaker_emb JSON '{path}' element [{i}] is non-finite"));
            }
            emb[i] = n as f32;
        }
        return normalize_speaker_emb(emb);
    }

    let expected_bytes = VOICE_DNA_DIM * 4;
    if raw.len() != expected_bytes {
        return Err(format!(
            "speaker_emb binary '{path}' size mismatch: got {} bytes, expected {expected_bytes} (256 x f32 LE)",
            raw.len()
        ));
    }
    let mut emb = [0.0_f32; VOICE_DNA_DIM];
    for (i, chunk) in raw.chunks_exact(4).enumerate() {
        emb[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    normalize_speaker_emb(emb)
}

fn save_speaker_emb_file(path: &str, emb: &[f32; VOICE_DNA_DIM]) -> Result<(), ToolError> {
    ensure_parent_dir(path)?;
    let is_json_ext = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    if is_json_ext {
        let obj = JsonValue::Object(vec![
            ("dim".to_string(), JsonValue::Number(VOICE_DNA_DIM as f64)),
            (
                "embedding".to_string(),
                JsonValue::Array(emb.iter().map(|&v| JsonValue::Number(v as f64)).collect()),
            ),
        ]);
        fs::write(path, json::to_string_compact(&obj)).map_err(|e| {
            ToolError::Execution(format!("failed to write speaker_emb JSON '{path}': {e}"))
        })?;
    } else {
        let mut bytes = Vec::with_capacity(VOICE_DNA_DIM * 4);
        for &v in emb {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(path, &bytes).map_err(|e| {
            ToolError::Execution(format!("failed to write speaker_emb binary '{path}': {e}"))
        })?;
    }
    Ok(())
}

fn compute_peak_and_rms_db(samples: &[f32]) -> (f32, f32) {
    if samples.is_empty() {
        return (0.0, -120.0);
    }
    let mut peak = 0.0_f32;
    let mut sq_sum = 0.0_f64;
    for &s in samples {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sq_sum += (s as f64) * (s as f64);
    }
    let rms = (sq_sum / samples.len() as f64).sqrt();
    let rms_db = if rms > 1e-6 {
        (20.0 * rms.log10()) as f32
    } else {
        -120.0
    };
    (peak, rms_db)
}

/// Pure in-process implementation of `ursula_speak` that never writes to `stdout`
/// (avoiding any JSON-RPC stdio framing corruption inside MCP mode).
fn call_ursula_speak(args: &JsonValue) -> Result<String, ToolError> {
    let text = req_str_arg(args, "text")?;
    let out_wav = req_str_arg(args, "out_wav")?;
    let sounds_csv_opt = opt_str_arg(args, "sounds_csv")?;
    let ref_wav_opt = opt_str_arg(args, "ref_wav")?;
    let speaker_emb_opt = opt_str_arg(args, "speaker_emb")?;
    let save_speaker_emb_opt = opt_str_arg(args, "save_speaker_emb")?;
    let speaker_bin_opt = opt_str_arg(args, "speaker_bin")?;
    let prosody_bin_opt = opt_str_arg(args, "prosody_bin")?;
    let flow_bin_opt = opt_str_arg(args, "flow_bin")?;
    let vocoder_bin_opt = opt_str_arg(args, "vocoder_bin")?;

    let raw_rate = opt_f32_arg(args, "speaking_rate")?.unwrap_or(1.0);
    if !raw_rate.is_finite() || raw_rate <= 0.0 {
        return Err(ToolError::InvalidParams(format!(
            "Invalid params: 'speaking_rate' must be a finite number > 0.0, got {raw_rate}"
        )));
    }
    let speaking_rate = raw_rate.clamp(0.5, 2.0);

    let ode_steps = opt_usize_arg(args, "ode_steps")?.unwrap_or(8);
    if ode_steps == 0 {
        return Err(ToolError::InvalidParams(
            "Invalid params: 'ode_steps' must be >= 1".to_string(),
        ));
    }

    let solver_raw = opt_str_arg(args, "solver")?.unwrap_or("euler");
    let (solver, solver_name) = match solver_raw.to_ascii_lowercase().as_str() {
        "euler" => (OdeSolver::Euler, "euler"),
        "rk2" => (OdeSolver::Rk2, "rk2"),
        other => {
            return Err(ToolError::InvalidParams(format!(
                "Invalid params: 'solver' must be 'euler' or 'rk2', got '{other}'"
            )));
        }
    };

    let emotion_raw = opt_str_arg(args, "emotion")?.unwrap_or("neutral");
    let emotion_vec = emotion_to_vec(emotion_raw).map_err(ToolError::InvalidParams)?;
    let emotion = emotion_raw.trim().to_ascii_lowercase();

    let cfg_scale = opt_f32_arg(args, "cfg_scale")?.unwrap_or(1.0);
    if !cfg_scale.is_finite() || cfg_scale <= 0.0 {
        return Err(ToolError::InvalidParams(format!(
            "Invalid params: 'cfg_scale' must be a finite number > 0.0, got {cfg_scale}"
        )));
    }

    let seed = opt_u64_arg(args, "seed")?.unwrap_or(42);
    let flags_u64 = opt_u64_arg(args, "flags")?.unwrap_or(0);
    let flags = u32::try_from(flags_u64).map_err(|_| {
        ToolError::InvalidParams(format!(
            "Invalid params: 'flags' ({flags_u64}) exceeds u32::MAX"
        ))
    })?;

    let t_total = Instant::now();
    let prosody_path = resolve_speak_model_path(
        prosody_bin_opt,
        &[
            "models/ursula_voxspk01.bin",
            "models/speech/ursula_voxspk01.bin",
        ],
        "prosody_bin",
        "VOXSPK01 prosody",
    )?;
    let flow_path = resolve_speak_model_path(
        flow_bin_opt,
        &[
            "models/ursula_spkflow1.bin",
            "models/speech/ursula_spkflow1.bin",
        ],
        "flow_bin",
        "SPKFLOW1 flow",
    )?;
    let vocoder_path = resolve_vocoder_path(vocoder_bin_opt, None)?;

    let prosody_model =
        Voxspk01ModelFile::from_path(&prosody_path).map_err(ToolError::Execution)?;
    let flow_model = SpeechFlow128ModelFile::from_path(&flow_path).map_err(ToolError::Execution)?;
    let vocoder_model = VoxVocosModel::from_file(&vocoder_path).map_err(ToolError::Execution)?;

    if flow_model.header.sample_rate as usize != vocoder_model.header.sample_rate
        || flow_model.header.hop_length as usize != vocoder_model.header.hop_length
        || flow_model.header.n_mels as usize != vocoder_model.header.n_mels
    {
        return Err(ToolError::Execution(format!(
            "flow/vocoder mismatch: SPKFLOW1(sr={}, hop={}, mels={}) vs VOXVOC(sr={}, hop={}, mels={})",
            flow_model.header.sample_rate,
            flow_model.header.hop_length,
            flow_model.header.n_mels,
            vocoder_model.header.sample_rate,
            vocoder_model.header.hop_length,
            vocoder_model.header.n_mels,
        )));
    }

    // 1. Speaker embedding resolution (precomputed file > ref_wav via URSSPK01 > default).
    let t_c1 = Instant::now();
    let mut detected_ref_f0_hz: Option<f32> = None;
    let speaker_emb: [f32; VOICE_DNA_DIM] = if let Some(emb_path) = speaker_emb_opt {
        load_speaker_emb_file(emb_path).map_err(ToolError::Execution)?
    } else if let Some(ref_path) = ref_wav_opt {
        let spk_path = resolve_speak_speaker_bin(speaker_bin_opt, &prosody_path, &flow_path)
            .ok_or_else(|| {
                ToolError::Execution(
                    "missing URSSPK01 speaker encoder binary (pass 'speaker_bin' or place ursula_ecapa_tiny.bin in models/)".to_string(),
                )
            })?;
        let spk_model = Ursspk01ModelFile::from_path(&spk_path).map_err(ToolError::Execution)?;
        let wav = read_wav_all(ref_path).map_err(ToolError::Execution)?;
        let mono = wav.to_mono();
        detected_ref_f0_hz = estimate_median_f0_hz(&mono, wav.sample_rate);
        let (mel_80, n_ref_frames) =
            extract_mel_80_48k(&mono, wav.sample_rate).map_err(ToolError::Execution)?;
        spk_model
            .infer_embedding(&mel_80, n_ref_frames)
            .map_err(ToolError::Execution)?
    } else {
        default_speaker_embedding()
    };
    if let Some(save_path) = save_speaker_emb_opt {
        save_speaker_emb_file(save_path, &speaker_emb)?;
    }
    let c1_ms = t_c1.elapsed().as_secs_f64() * 1000.0;

    // 2. Prosody inference (VOXSPK01).
    let t_c3 = Instant::now();
    let sentence_kind_id = infer_sentence_kind_id(text, &emotion);
    let (phoneme_ids, stress_ids) = text_to_spk_tokens(text);
    let n_phones = phoneme_ids.len();
    let prosody_out = prosody_model
        .infer_phrase(
            &phoneme_ids,
            &stress_ids,
            sentence_kind_id,
            &emotion_vec,
            &speaker_emb,
        )
        .map_err(ToolError::Execution)?;
    let expanded = expand_prosody_to_frames(
        &phoneme_ids,
        &stress_ids,
        &prosody_out,
        speaking_rate,
        None,
    );
    let c3_ms = t_c3.elapsed().as_secs_f64() * 1000.0;

    // 3. Flow sampling (SPKFLOW1).
    let t_flow = Instant::now();
    let mel = flow_model
        .sample_sway(
            &expanded.frame_ph,
            &expanded.frame_st,
            &speaker_emb,
            &expanded.f0_hz,
            &expanded.vuv,
            &expanded.energy,
            ode_steps,
            solver,
            SPKFLOW1_DEFAULT_SWAY_COEF,
            seed,
            cfg_scale,
        )
        .map_err(ToolError::Execution)?;
    let flow_ms = t_flow.elapsed().as_secs_f64() * 1000.0;

    // 4. Vocoder synthesis (VOXVOC01/VOXVOC02).
    let t_voc = Instant::now();
    let mut pcm = vocoder_model
        .synthesize_with_physics_options(
            &mel,
            &expanded.f0_hz,
            expanded.n_frames,
            VocoderCarrierMode::ModelDefault,
            flags,
        )
        .map_err(ToolError::Execution)?;
    let vocoder_ms = t_voc.elapsed().as_secs_f64() * 1000.0;

    let (raw_peak, _) = compute_peak_and_rms_db(&pcm);
    if raw_peak > 0.99 && raw_peak.is_finite() {
        let gain = 0.99 / raw_peak;
        for s in &mut pcm {
            *s *= gain;
        }
    }
    let (peak, rms_db) = compute_peak_and_rms_db(&pcm);

    ensure_parent_dir(out_wav)?;
    write_wav_mono_format(
        out_wav,
        &pcm,
        vocoder_model.header.sample_rate as u32,
        WavFormat::Pcm16,
    )
    .map_err(ToolError::Execution)?;

    if let Some(csv_path) = sounds_csv_opt {
        ensure_parent_dir(csv_path)?;
        let csv_text = format_sounds_csv(&expanded.segments);
        fs::write(csv_path, csv_text).map_err(|e| {
            ToolError::Execution(format!("failed to write sounds CSV '{csv_path}': {e}"))
        })?;
    }

    let synth_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    let duration_s = (expanded.n_frames as f64) * SPEAK_FRAME_DT_S;
    let rtf = (synth_ms / 1000.0) / duration_s.max(1e-6);

    let report = JsonValue::Object(vec![
        ("ok".to_string(), JsonValue::Bool(true)),
        ("out_wav".to_string(), JsonValue::String(out_wav.to_string())),
        (
            "sounds_csv".to_string(),
            sounds_csv_opt
                .map(|s| JsonValue::String(s.to_string()))
                .unwrap_or(JsonValue::Null),
        ),
        ("text".to_string(), JsonValue::String(text.to_string())),
        (
            "speaking_rate".to_string(),
            JsonValue::Number(round4(speaking_rate)),
        ),
        ("ode_steps".to_string(), JsonValue::Number(ode_steps as f64)),
        (
            "solver".to_string(),
            JsonValue::String(solver_name.to_string()),
        ),
        ("emotion".to_string(), JsonValue::String(emotion)),
        ("cfg_scale".to_string(), JsonValue::Number(round4(cfg_scale))),
        ("seed".to_string(), JsonValue::Number(seed as f64)),
        ("flags".to_string(), JsonValue::Number(flags as f64)),
        (
            "duration_s".to_string(),
            JsonValue::Number(round3(duration_s)),
        ),
        (
            "n_frames".to_string(),
            JsonValue::Number(expanded.n_frames as f64),
        ),
        ("n_phones".to_string(), JsonValue::Number(n_phones as f64)),
        ("synth_ms".to_string(), JsonValue::Number(round3(synth_ms))),
        ("rtf".to_string(), JsonValue::Number(round3(rtf))),
        ("c1_ms".to_string(), JsonValue::Number(round3(c1_ms))),
        ("c3_ms".to_string(), JsonValue::Number(round3(c3_ms))),
        ("flow_ms".to_string(), JsonValue::Number(round3(flow_ms))),
        (
            "vocoder_ms".to_string(),
            JsonValue::Number(round3(vocoder_ms)),
        ),
        ("peak".to_string(), JsonValue::Number(round3(peak as f64))),
        (
            "rms_db".to_string(),
            JsonValue::Number(round3(rms_db as f64)),
        ),
        (
            "ref_f0_hz".to_string(),
            detected_ref_f0_hz
                .map(|f| JsonValue::Number(round3(f as f64)))
                .unwrap_or(JsonValue::Null),
        ),
        (
            "save_speaker_emb".to_string(),
            save_speaker_emb_opt
                .map(|s| JsonValue::String(s.to_string()))
                .unwrap_or(JsonValue::Null),
        ),
    ]);
    Ok(json::to_string_compact(&report))
}

// ============================================================================
// Self-Probe Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wav::write_wav_mono;
    use std::f32::consts::TAU;
    use std::io::Cursor;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_file(label: &str, ext: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        env::temp_dir().join(format!(
            "ursula_mcp_test_{label}_{}_{nanos}.{ext}",
            std::process::id()
        ))
    }

    fn call_and_parse(req: &str) -> JsonValue {
        let resp = handle_mcp_line(req).expect("expected JSON-RPC response");
        assert!(
            !resp.contains('\n'),
            "MCP response must be single-line compact JSON"
        );
        json::parse(&resp).expect("response must be valid JSON")
    }

    fn extract_tool_payload(resp: &JsonValue) -> (JsonValue, bool) {
        let result = resp.get("result").expect("expected JSON-RPC result");
        let is_err = result
            .get("isError")
            .and_then(JsonValue::as_bool)
            .expect("expected isError bool");
        let content = result
            .get("content")
            .and_then(JsonValue::as_array)
            .expect("expected content array");
        assert_eq!(content.len(), 1);
        assert_eq!(
            content[0].get("type").and_then(JsonValue::as_str),
            Some("text")
        );
        let text = content[0]
            .get("text")
            .and_then(JsonValue::as_str)
            .expect("expected content[0].text");
        let parsed = json::parse(text).expect("tool text must be valid JSON");
        (parsed, is_err)
    }

    #[test]
    fn test_initialize_notification_ping_and_tools_list() {
        // 1. initialize
        let init_resp = call_and_parse(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"0.1"}}}"#,
        );
        assert_eq!(init_resp.get("jsonrpc").and_then(JsonValue::as_str), Some("2.0"));
        assert_eq!(init_resp.get("id").and_then(JsonValue::as_i64), Some(1));
        let res = init_resp.get("result").expect("initialize result");
        assert_eq!(
            res.get("protocolVersion").and_then(JsonValue::as_str),
            Some("2024-11-05")
        );
        let info = res.get("serverInfo").expect("serverInfo");
        assert_eq!(
            info.get("name").and_then(JsonValue::as_str),
            Some("ursula-engine")
        );
        assert_eq!(
            info.get("version").and_then(JsonValue::as_str),
            Some(env!("CARGO_PKG_VERSION"))
        );
        assert!(res
            .get("capabilities")
            .and_then(|c| c.get("tools"))
            .and_then(JsonValue::as_object)
            .is_some());

        // 2. notifications/initialized -> None
        assert_eq!(
            handle_mcp_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#),
            None
        );

        // 3. ping -> {}
        let ping_resp = call_and_parse(r#"{"jsonrpc":"2.0","id":"p-1","method":"ping"}"#);
        assert_eq!(ping_resp.get("id").and_then(JsonValue::as_str), Some("p-1"));
        assert_eq!(
            ping_resp
                .get("result")
                .and_then(JsonValue::as_object)
                .map(|o| o.len()),
            Some(0)
        );

        // 4. tools/list -> all 11 tools with complete inputSchema
        let list_resp = call_and_parse(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#);
        let tools = list_resp
            .get("result")
            .and_then(|r| r.get("tools"))
            .and_then(JsonValue::as_array)
            .expect("tools array");
        assert_eq!(tools.len(), 11);

        let expected = [
            "ursula_presets",
            "ursula_prompt_to_sliders",
            "ursula_clone_shell",
            "ursula_verify_wav",
            "ursula_sing",
            "ursula_play_note",
            "ursula_bench",
            "ursula_svc",
            "ursula_npc_parse",
            "ursula_voice_dna_extract",
            "ursula_speak",
        ];
        for name in expected {
            let tool = tools
                .iter()
                .find(|t| t.get("name").and_then(JsonValue::as_str) == Some(name))
                .unwrap_or_else(|| panic!("missing expected tool '{name}'"));
            let desc = tool
                .get("description")
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            assert!(!desc.is_empty(), "tool '{name}' must have description");
            let schema = tool
                .get("inputSchema")
                .expect("tool must have inputSchema");
            assert_eq!(
                schema.get("type").and_then(JsonValue::as_str),
                Some("object")
            );
            assert!(
                schema
                    .get("properties")
                    .and_then(JsonValue::as_object)
                    .is_some(),
                "tool '{name}' inputSchema must have properties object"
            );
            if name == "ursula_svc" {
                let req = schema
                    .get("required")
                    .and_then(JsonValue::as_array)
                    .expect("ursula_svc required array");
                let req_names: Vec<&str> = req.iter().filter_map(JsonValue::as_str).collect();
                assert_eq!(req_names, vec!["in_wav", "out_wav"]);
                let props = schema
                    .get("properties")
                    .and_then(JsonValue::as_object)
                    .expect("ursula_svc properties");
                for key in [
                    "in_wav",
                    "out_wav",
                    "vocoder_path",
                    "pitch_shift_st",
                    "formant_shift_st",
                    "carrier",
                    "phase_mod_noise",
                    "physics_preset",
                    "shell_path",
                    "prompt",
                    "seed",
                    "wav_format",
                ] {
                    assert!(
                        props.iter().any(|(k, _)| k == key),
                        "ursula_svc schema missing property '{key}'"
                    );
                }
            }
        }
    }

    #[test]
    fn test_live_tools_presets_prompt_verify_and_clone_shell() {
        // 1. Live ursula_presets (loads real 18-preset vault)
        let presets_resp = call_and_parse(
            r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"ursula_presets","arguments":{}}}"#,
        );
        let (presets_json, is_err) = extract_tool_payload(&presets_resp);
        assert!(!is_err, "ursula_presets failed: {presets_json:?}");
        assert_eq!(presets_json.get("ok").and_then(JsonValue::as_bool), Some(true));
        let count = presets_json
            .get("preset_count")
            .and_then(JsonValue::as_usize)
            .expect("preset_count");
        assert_eq!(count, 18, "expected 18 curated presets");

        // 2. Live ursula_prompt_to_sliders (without and with preset_id)
        let prompt_resp = call_and_parse(
            r#"{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"ursula_prompt_to_sliders","arguments":{"prompt":"very warm breathy intimate soul, subtle vibrato","preset_id":"01_pop_lead_silk"}}}"#,
        );
        let (prompt_json, is_err) = extract_tool_payload(&prompt_resp);
        assert!(!is_err, "ursula_prompt_to_sliders failed: {prompt_json:?}");
        assert_eq!(prompt_json.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(
            prompt_json.get("preset_id").and_then(JsonValue::as_str),
            Some("01_pop_lead_silk")
        );
        let tags = prompt_json
            .get("matched_tags")
            .and_then(JsonValue::as_array)
            .expect("matched_tags array");
        assert!(tags.len() >= 4, "expected matched_tags, got {tags:?}");
        let breath = prompt_json
            .get("sliders")
            .and_then(|s| s.get("breath"))
            .and_then(JsonValue::as_f64)
            .expect("sliders.breath");
        assert!((0.0..=1.0).contains(&breath));

        // 3. Live ursula_verify_wav & ursula_clone_shell on a temp synthetic 48 kHz WAV (A4 = 440 Hz)
        let wav_path = tmp_file("verify_a4", "wav");
        let shell_path = tmp_file("cloned_a4", "shell");
        let sr = 48_000u32;
        let n_samples = 24_000usize; // 0.50 s
        let pcm: Vec<f32> = (0..n_samples)
            .map(|n| {
                let t = n as f32 / sr as f32;
                0.45 * (TAU * 440.0 * t).sin() + 0.15 * (TAU * 880.0 * t).sin()
            })
            .collect();
        write_wav_mono(&wav_path, &pcm, sr).expect("write temp WAV");

        let verify_req = JsonValue::Object(vec![
            ("jsonrpc".to_string(), JsonValue::String("2.0".to_string())),
            ("id".to_string(), JsonValue::Number(12.0)),
            ("method".to_string(), JsonValue::String("tools/call".to_string())),
            (
                "params".to_string(),
                JsonValue::Object(vec![
                    (
                        "name".to_string(),
                        JsonValue::String("ursula_verify_wav".to_string()),
                    ),
                    (
                        "arguments".to_string(),
                        JsonValue::Object(vec![(
                            "wav_path".to_string(),
                            JsonValue::String(wav_path.display().to_string()),
                        )]),
                    ),
                ]),
            ),
        ]);
        let verify_resp = call_and_parse(&json::to_string_compact(&verify_req));
        let (verify_json, is_err) = extract_tool_payload(&verify_resp);
        assert!(!is_err, "ursula_verify_wav failed: {verify_json:?}");
        assert_eq!(verify_json.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(
            verify_json.get("sample_rate").and_then(JsonValue::as_u64),
            Some(48_000)
        );
        assert_eq!(
            verify_json.get("clipped_samples").and_then(JsonValue::as_u64),
            Some(0)
        );
        let f0 = verify_json
            .get("median_f0_hz")
            .and_then(JsonValue::as_f64)
            .expect("median_f0_hz");
        assert!(
            (f0 - 440.0).abs() < 5.0,
            "expected median_f0_hz near 440 Hz, got {f0}"
        );
        assert!(verify_json.get("echogram_e_ih_db").is_some());

        // Live ursula_clone_shell + save to temp .shell
        let clone_req = JsonValue::Object(vec![
            ("jsonrpc".to_string(), JsonValue::String("2.0".to_string())),
            ("id".to_string(), JsonValue::Number(13.0)),
            ("method".to_string(), JsonValue::String("tools/call".to_string())),
            (
                "params".to_string(),
                JsonValue::Object(vec![
                    (
                        "name".to_string(),
                        JsonValue::String("ursula_clone_shell".to_string()),
                    ),
                    (
                        "arguments".to_string(),
                        JsonValue::Object(vec![
                            (
                                "wav_path".to_string(),
                                JsonValue::String(wav_path.display().to_string()),
                            ),
                            (
                                "out_shell_path".to_string(),
                                JsonValue::String(shell_path.display().to_string()),
                            ),
                            (
                                "name".to_string(),
                                JsonValue::String("probe_a4".to_string()),
                            ),
                        ]),
                    ),
                ]),
            ),
        ]);
        let clone_resp = call_and_parse(&json::to_string_compact(&clone_req));
        let (clone_json, is_err) = extract_tool_payload(&clone_resp);
        assert!(!is_err, "ursula_clone_shell failed: {clone_json:?}");
        assert_eq!(clone_json.get("saved").and_then(JsonValue::as_bool), Some(true));
        let verified_shell = load_shell(&shell_path).expect("saved .shell must pass SHA-256 verification");
        assert_eq!(verified_shell.name, "probe_a4");

        let _ = fs::remove_file(&wav_path);
        let _ = fs::remove_file(&shell_path);
    }

    #[test]
    fn test_npc_parse_and_voice_dna_extract_tools() {
        // 1. Live ursula_npc_parse (default speak + explicit ♪ sing + [sigh])
        let npc_req = JsonValue::Object(vec![
            ("jsonrpc".to_string(), JsonValue::String("2.0".to_string())),
            ("id".to_string(), JsonValue::Number(41.0)),
            ("method".to_string(), JsonValue::String("tools/call".to_string())),
            (
                "params".to_string(),
                JsonValue::Object(vec![
                    ("name".to_string(), JsonValue::String("ursula_npc_parse".to_string())),
                    (
                        "arguments".to_string(),
                        JsonValue::Object(vec![
                            (
                                "script".to_string(),
                                JsonValue::String(
                                    "Pour me another! [sigh] ♪[mood=tavern bpm=96] Oh the ale is warm ♪"
                                        .to_string(),
                                ),
                            ),
                            ("voice".to_string(), JsonValue::String("kevin".to_string())),
                        ]),
                    ),
                ]),
            ),
        ]);
        let npc_resp = call_and_parse(&json::to_string_compact(&npc_req));
        let (npc_json, is_err) = extract_tool_payload(&npc_resp);
        assert!(!is_err, "ursula_npc_parse failed: {npc_json:?}");
        assert_eq!(npc_json.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(npc_json.get("has_singing").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(npc_json.get("speak_count").and_then(JsonValue::as_u64), Some(1));
        assert_eq!(npc_json.get("sing_count").and_then(JsonValue::as_u64), Some(1));
        assert_eq!(npc_json.get("nonverbal_count").and_then(JsonValue::as_u64), Some(1));
        let melodies = npc_json
            .get("melodies")
            .and_then(JsonValue::as_array)
            .expect("melodies array");
        assert_eq!(melodies.len(), 1);
        assert!(melodies[0]
            .get("phonemes_score")
            .and_then(JsonValue::as_str)
            .is_some_and(|s| !s.is_empty()));

        // 2. Live ursula_voice_dna_extract + save .dna + verify roundtrip
        let wav_path = tmp_file("dna_probe", "wav");
        let dna_path = tmp_file("dna_probe", "dna");
        let sr = 48_000u32;
        let samples: Vec<f32> = (0..sr as usize)
            .map(|i| {
                let t = (i as f32) / (sr as f32);
                0.35 * (TAU * 220.0 * t).sin() + 0.15 * (TAU * 440.0 * t).sin()
            })
            .collect();
        write_wav_mono(&wav_path, &samples, sr).expect("write dna test wav");

        let dna_req = JsonValue::Object(vec![
            ("jsonrpc".to_string(), JsonValue::String("2.0".to_string())),
            ("id".to_string(), JsonValue::Number(42.0)),
            ("method".to_string(), JsonValue::String("tools/call".to_string())),
            (
                "params".to_string(),
                JsonValue::Object(vec![
                    (
                        "name".to_string(),
                        JsonValue::String("ursula_voice_dna_extract".to_string()),
                    ),
                    (
                        "arguments".to_string(),
                        JsonValue::Object(vec![
                            (
                                "wav_path".to_string(),
                                JsonValue::String(wav_path.display().to_string()),
                            ),
                            (
                                "out_dna_path".to_string(),
                                JsonValue::String(dna_path.display().to_string()),
                            ),
                            ("name".to_string(), JsonValue::String("mcp_a3".to_string())),
                        ]),
                    ),
                ]),
            ),
        ]);
        let dna_resp = call_and_parse(&json::to_string_compact(&dna_req));
        let (dna_json, is_err) = extract_tool_payload(&dna_resp);
        assert!(!is_err, "ursula_voice_dna_extract failed: {dna_json:?}");
        assert_eq!(dna_json.get("ok").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(dna_json.get("saved").and_then(JsonValue::as_bool), Some(true));
        let raw_dna = fs::read(&dna_path).expect("read saved .dna");
        let parsed_dna =
            crate::voice_dna::VoiceDNA::from_bytes(&raw_dna).expect("verify URSDNA1");
        assert_eq!(parsed_dna.name, "mcp_a3");

        let _ = fs::remove_file(&wav_path);
        let _ = fs::remove_file(&dna_path);
    }

    #[test]
    fn test_error_codes_and_stdio_loop_robustness() {
        // 1. Malformed JSON -> -32700
        let bad_json = call_and_parse("{not valid json");
        assert_eq!(
            bad_json
                .get("error")
                .and_then(|e| e.get("code"))
                .and_then(JsonValue::as_i64),
            Some(-32700)
        );

        // 2. Unknown method -> -32601
        let unknown_method =
            call_and_parse(r#"{"jsonrpc":"2.0","id":20,"method":"nonexistent/method"}"#);
        assert_eq!(
            unknown_method
                .get("error")
                .and_then(|e| e.get("code"))
                .and_then(JsonValue::as_i64),
            Some(-32601)
        );
        assert_eq!(unknown_method.get("id").and_then(JsonValue::as_i64), Some(20));

        // 3. Unknown tool -> -32602
        let unknown_tool = call_and_parse(
            r#"{"jsonrpc":"2.0","id":21,"method":"tools/call","params":{"name":"ursula_bogus_tool","arguments":{}}}"#,
        );
        assert_eq!(
            unknown_tool
                .get("error")
                .and_then(|e| e.get("code"))
                .and_then(JsonValue::as_i64),
            Some(-32602)
        );

        // 4. Missing required params across tools -> -32602
        for req in [
            r#"{"jsonrpc":"2.0","id":22,"method":"tools/call","params":{"name":"ursula_prompt_to_sliders","arguments":{}}}"#,
            r#"{"jsonrpc":"2.0","id":23,"method":"tools/call","params":{"name":"ursula_verify_wav","arguments":{}}}"#,
            r#"{"jsonrpc":"2.0","id":24,"method":"tools/call","params":{"name":"ursula_clone_shell","arguments":{}}}"#,
            r#"{"jsonrpc":"2.0","id":25,"method":"tools/call","params":{"name":"ursula_sing","arguments":{"lyrics":"hello"}}}"#,
            r#"{"jsonrpc":"2.0","id":26,"method":"tools/call","params":{"name":"ursula_play_note","arguments":{"vowel":"aa","midi":60}}}"#,
            r#"{"jsonrpc":"2.0","id":27,"method":"tools/call","params":{"name":"ursula_bench","arguments":{"iters":0}}}"#,
            r#"{"jsonrpc":"2.0","id":28,"method":"tools/call","params":"not_an_object"}"#,
            r#"{"jsonrpc":"2.0","id":30,"method":"tools/call","params":{"name":"ursula_svc","arguments":{}}}"#,
            r#"{"jsonrpc":"2.0","id":31,"method":"tools/call","params":{"name":"ursula_svc","arguments":{"in_wav":"a.wav"}}}"#,
            r#"{"jsonrpc":"2.0","id":32,"method":"tools/call","params":{"name":"ursula_svc","arguments":{"out_wav":"b.wav"}}}"#,
            r#"{"jsonrpc":"2.0","id":33,"method":"tools/call","params":{"name":"ursula_svc","arguments":{"in_wav":"a.wav","out_wav":"b.wav","carrier":"kazoo"}}}"#,
            r#"{"jsonrpc":"2.0","id":34,"method":"tools/call","params":{"name":"ursula_svc","arguments":{"in_wav":"a.wav","out_wav":"b.wav","physics_preset":"bogus_preset"}}}"#,
            r#"{"jsonrpc":"2.0","id":35,"method":"tools/call","params":{"name":"ursula_svc","arguments":{"in_wav":"a.wav","out_wav":"b.wav","wav_format":"mp3"}}}"#,
            r#"{"jsonrpc":"2.0","id":36,"method":"tools/call","params":{"name":"ursula_svc","arguments":{"in_wav":"a.wav","out_wav":"b.wav","pitch_shift_st":"high"}}}"#,
        ] {
            let r = call_and_parse(req);
            assert_eq!(
                r.get("error")
                    .and_then(|e| e.get("code"))
                    .and_then(JsonValue::as_i64),
                Some(-32602),
                "expected -32602 for {req}, got {r:?}"
            );
        }

        // 5. Execution error on missing WAV file -> isError: true (no panic)
        let missing_wav = call_and_parse(
            r#"{"jsonrpc":"2.0","id":29,"method":"tools/call","params":{"name":"ursula_verify_wav","arguments":{"wav_path":"/nonexistent/ursula_does_not_exist.wav"}}}"#,
        );
        let (err_json, is_err) = extract_tool_payload(&missing_wav);
        assert!(is_err, "missing file should return isError=true");
        assert_eq!(err_json.get("ok").and_then(JsonValue::as_bool), Some(false));

        // 5b. ursula_svc execution error on missing input WAV -> isError: true (no panic)
        let missing_svc = call_and_parse(
            r#"{"jsonrpc":"2.0","id":37,"method":"tools/call","params":{"name":"ursula_svc","arguments":{"in_wav":"/nonexistent/ursula_svc_missing.wav","out_wav":"/tmp/ursula_svc_never_written.wav","carrier":"brass","pitch_shift_st":5.0}}}"#,
        );
        let (svc_err_json, svc_is_err) = extract_tool_payload(&missing_svc);
        assert!(svc_is_err, "ursula_svc missing input WAV should return isError=true");
        assert_eq!(svc_err_json.get("ok").and_then(JsonValue::as_bool), Some(false));
        assert_eq!(
            svc_err_json.get("tool").and_then(JsonValue::as_str),
            Some("ursula_svc")
        );

        // 6. Full stdio framing test: invalid UTF-8 line + notification + ping + clean EOF
        let mut input = Vec::new();
        input.extend_from_slice(&[0xFF, 0xFE, b'\n']); // malformed UTF-8 -> -32700
        input.extend_from_slice(b"\n"); // blank line ignored
        input.extend_from_slice(
            br#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        );
        input.push(b'\n'); // notification -> no output
        input.extend_from_slice(br#"{"jsonrpc":"2.0","id":99,"method":"ping"}"#);
        input.push(b'\n');

        let mut output = Vec::new();
        let exit_code =
            run_mcp_io(Cursor::new(input), &mut output).expect("run_mcp_io clean EOF");
        assert_eq!(exit_code, 0);

        let out_str = String::from_utf8(output).expect("valid UTF-8 output");
        let lines: Vec<&str> = out_str.lines().collect();
        assert_eq!(lines.len(), 2, "expected 2 responses, got {lines:?}");
        let r0 = json::parse(lines[0]).expect("line 0 valid JSON");
        assert_eq!(
            r0.get("error")
                .and_then(|e| e.get("code"))
                .and_then(JsonValue::as_i64),
            Some(-32700)
        );
        let r1 = json::parse(lines[1]).expect("line 1 valid JSON");
        assert_eq!(r1.get("id").and_then(JsonValue::as_i64), Some(99));
        assert!(r1.get("result").is_some());
    }

    #[test]
    fn test_studio_glass_gold_default_model_resolution() {
        let flow_synthv = resolve_flow_path(None, None, 0).expect("SynthV default flow must resolve");
        let flow_name = flow_synthv
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if find_repo_relative(DEFAULT_FLOW_REFLOW_GOLD_REL_PATH).is_some() {
            assert_eq!(flow_name, "ursula_flow2_reflow_gold.bin");
        }

        let flow_human = resolve_flow_path(None, None, 10).expect("Human default flow must resolve");
        let human_name = flow_human
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if find_repo_relative(DEFAULT_FLOW_22_REL_PATH).is_some() {
            assert_eq!(human_name, "ursula_flow2_22.bin");
        }

        let flow_suno = resolve_flow_path(None, None, 22).expect("Suno default flow must resolve");
        let suno_name = flow_suno
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if find_repo_relative(DEFAULT_FLOW_29_REL_PATH).is_some() {
            assert_eq!(suno_name, "ursula_flow2_29.bin");
        }

        let voc = resolve_vocoder_path(None, None).expect("Default vocoder must resolve");
        let voc_name = voc.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if find_repo_relative(DEFAULT_VOCODER_CLEAN_GAN_REL_PATH).is_some() {
            assert_eq!(voc_name, "ursula_voxvoc03_80_clean_gan_48k.bin");
        }
    }

    #[test]
    fn test_ursula_speak_schema_validation_and_speaker_emb_io() {
        // 1. Verify tools/list advertises ursula_speak with full schema.
        let list_resp = call_and_parse(r#"{"jsonrpc":"2.0","id":50,"method":"tools/list"}"#);
        let tools = list_resp
            .get("result")
            .and_then(|r| r.get("tools"))
            .and_then(JsonValue::as_array)
            .expect("tools array");
        let speak = tools
            .iter()
            .find(|t| t.get("name").and_then(JsonValue::as_str) == Some("ursula_speak"))
            .expect("missing ursula_speak tool");
        let schema = speak.get("inputSchema").expect("ursula_speak inputSchema");
        assert_eq!(
            schema.get("additionalProperties").and_then(JsonValue::as_bool),
            Some(false)
        );
        let req: Vec<&str> = schema
            .get("required")
            .and_then(JsonValue::as_array)
            .expect("ursula_speak required array")
            .iter()
            .filter_map(JsonValue::as_str)
            .collect();
        assert_eq!(req, vec!["text", "out_wav"]);
        let props = schema
            .get("properties")
            .and_then(JsonValue::as_object)
            .expect("ursula_speak properties");
        for key in [
            "text",
            "out_wav",
            "sounds_csv",
            "ref_wav",
            "speaker_emb",
            "save_speaker_emb",
            "speaker_bin",
            "prosody_bin",
            "flow_bin",
            "vocoder_bin",
            "speaking_rate",
            "ode_steps",
            "solver",
            "emotion",
            "cfg_scale",
            "seed",
            "flags",
        ] {
            assert!(
                props.iter().any(|(k, _)| k == key),
                "ursula_speak schema missing property '{key}'"
            );
        }

        // 2. Missing required args & invalid numeric/enum params return structured -32602.
        for req_line in [
            r#"{"jsonrpc":"2.0","id":51,"method":"tools/call","params":{"name":"ursula_speak","arguments":{}}}"#,
            r#"{"jsonrpc":"2.0","id":52,"method":"tools/call","params":{"name":"ursula_speak","arguments":{"text":"Hello"}}}"#,
            r#"{"jsonrpc":"2.0","id":53,"method":"tools/call","params":{"name":"ursula_speak","arguments":{"out_wav":"out.wav"}}}"#,
            r#"{"jsonrpc":"2.0","id":54,"method":"tools/call","params":{"name":"ursula_speak","arguments":{"text":"Hello","out_wav":"out.wav","ode_steps":0}}}"#,
            r#"{"jsonrpc":"2.0","id":55,"method":"tools/call","params":{"name":"ursula_speak","arguments":{"text":"Hello","out_wav":"out.wav","solver":"adams"}}}"#,
            r#"{"jsonrpc":"2.0","id":56,"method":"tools/call","params":{"name":"ursula_speak","arguments":{"text":"Hello","out_wav":"out.wav","emotion":"ecstatic"}}}"#,
            r#"{"jsonrpc":"2.0","id":57,"method":"tools/call","params":{"name":"ursula_speak","arguments":{"text":"Hello","out_wav":"out.wav","cfg_scale":0.0}}}"#,
            r#"{"jsonrpc":"2.0","id":58,"method":"tools/call","params":{"name":"ursula_speak","arguments":{"text":"Hello","out_wav":"out.wav","speaking_rate":-1.0}}}"#,
        ] {
            let r = call_and_parse(req_line);
            assert_eq!(
                r.get("error")
                    .and_then(|e| e.get("code"))
                    .and_then(JsonValue::as_i64),
                Some(-32602),
                "expected -32602 for {req_line}, got {r:?}"
            );
        }

        // 3. Missing model files return structured MCP tool error (isError: true, zero panic).
        let missing = call_and_parse(
            r#"{"jsonrpc":"2.0","id":59,"method":"tools/call","params":{"name":"ursula_speak","arguments":{"text":"Hello world.","out_wav":"/tmp/ursula_speak_never.wav","prosody_bin":"/nonexistent/p.bin","flow_bin":"/nonexistent/f.bin","vocoder_bin":"/nonexistent/v.bin"}}}"#,
        );
        let (err_json, is_err) = extract_tool_payload(&missing);
        assert!(is_err, "missing model files must return isError=true");
        assert_eq!(err_json.get("ok").and_then(JsonValue::as_bool), Some(false));
        assert_eq!(
            err_json.get("tool").and_then(JsonValue::as_str),
            Some("ursula_speak")
        );

        // 4. Precomputed speaker_emb roundtrip for both .emb (f32 LE) and .json formats.
        let emb_bin_path = tmp_file("spk_emb", "emb");
        let emb_json_path = tmp_file("spk_emb", "json");
        let orig = default_speaker_embedding();
        save_speaker_emb_file(emb_bin_path.to_str().unwrap(), &orig).expect("save .emb");
        save_speaker_emb_file(emb_json_path.to_str().unwrap(), &orig).expect("save .json");
        let loaded_bin =
            load_speaker_emb_file(emb_bin_path.to_str().unwrap()).expect("load .emb");
        let loaded_json =
            load_speaker_emb_file(emb_json_path.to_str().unwrap()).expect("load .json");
        for i in 0..VOICE_DNA_DIM {
            assert!((loaded_bin[i] - orig[i]).abs() < 1e-6);
            assert!((loaded_json[i] - orig[i]).abs() < 1e-6);
        }
        let _ = fs::remove_file(&emb_bin_path);
        let _ = fs::remove_file(&emb_json_path);
    }
}
