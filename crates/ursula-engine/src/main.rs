//! `ursula` (`vox-neural`) CLI Binary — Pure-Rust Zero-Dependency 48 kHz Neural & OpenSing v1 Synthesizer.
//!
//! OpenSing v1 subcommands (each supports `--json`, exit `0` on success / `1` on error or verify failure):
//!   ursula pack <voice-dir> <out.osing> [--json]
//!   ursula validate <voice.osing> [--json]
//!   ursula unpack <voice.osing> <out-dir> [--json]
//!   ursula render <song.oscore> --voice <voice.osing> --out <out-dir> [--seed N] [--wav-format pcm16|pcm24|f32] [--json]
//!   ursula verify <song.oscore> <track.wav> [--voice <voice.osing>] [--track <name>] [--preroll-sec F] [--quality] [--json]
//!   ursula sing-take <take.npz|take.npy|take.json> --voice <voice.osing> --out <out.wav> [--wav-format pcm16|pcm24|f32] [--json]
//!   ursula sing <take.npz|take.npy|take.json> --voice <voice.osing> --out <out.wav> [--wav-format pcm16|pcm24|f32] [--json]
//!
//! Preset Vault & prompt-to-sliders subcommands:
//!   ursula presets [--file <path>] [--json]
//!   ursula prompt-to-sliders "<prompt>" [--preset <id>] [--file <path>] [--json]
//!
//! Legacy Ursula subcommands (preserved verbatim + optional --preset / --prompt):
//!   ursula sing <vox_flow.bin> <vox_vocoder.bin> <singer_name_or_id> ["<lyrics>" <midi_csv>] <out.wav> [--preset <id>] [--presets-file <path>] [--prompt "<modifiers>"] [--wav-format pcm16|pcm24|f32]
//!   ursula play-note <vox_flow.bin> <vox_vocoder.bin> <singer> <vowel_ph> <midi> <dur_s> <out.wav> [--preset <id>] [--presets-file <path>] [--prompt "<modifiers>"] [--wav-format pcm16|pcm24|f32]
//!   ursula verify-flow2 <vox_flow2.bin> <frame_feats_f32.bin> <score_f0_f32.bin> <x0_f32.bin> <n_frames> <out_mel_f32.bin> <out_pros_f32.bin>
//!   ursula vocode-npy <vox_nsf.bin> <mel_f32.bin> <f0_f32.bin> <n_frames> <out.wav>
//!   ursula vocode-vocos <vox_vocos.bin> <mel_f32.bin> <f0_f32.bin> <n_frames> <out.wav>

use std::env;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use ursula_engine::bench::{run_bench_from_paths, BenchConfig};
use ursula_engine::causal_wavehax::{
    load_default_v15_paths, LiveMidiVoiceV15, HOP as CAUSAL_HOP,
};
use ursula_engine::expression::{generate_note_f0_curve_seeded, track_seed, SplitMix64};
use ursula_engine::f16::{read_f32_vec, write_f32_slice};
use ursula_engine::flow::{
    align_lyrics_and_midi_lang, resolve_singer_id, FlowOutput, FlowParams, ScorePhoneme,
    VoxFlowModel, SINGERS, VOXFLOW1_MAGIC,
};
use ursula_engine::flow2::{
    build_play_note_score, parse_phonemes_score, transpose_frame_to_channel, Flow2Params,
    MorphControl, VoxFlow2Model, VOXFLOW2_MAGIC,
};
use ursula_engine::g2p::{
    is_pause_id, lyric_to_phonemes_lang, phonemes_to_ursula_ids, word_to_phonemes,
    word_to_syllables, G2pOverrides, PH_BR, PH_SIL,
};
use ursula_engine::json::{self, Value as JsonValue};
use ursula_engine::mcp::run_mcp_stdio;
use ursula_engine::melody_composer::{compose_melody, fnv1a_seed, MelodyRequest, VocalRange};
use ursula_engine::midi::{
    parse_midi_file, score_from_midi_and_lyrics, summary_to_json, write_midi_bytes, MidiNote,
};
use ursula_engine::npc_markup::{parse_npc_script, NonVerbalCue, NpcSegmentKind, NpcTelemetry};
use ursula_engine::nsf::{VoxNsfModel, VOXNSF01_MAGIC};
use ursula_engine::oscore::{
    is_vowel, midi_to_hz as midi_to_hz_f64, note_name_to_midi, parse_oscore_bytes, plan_timeline,
    ArenaScratch, ArticulationTable, Score, Track, DEFAULT_TAIL_SEC, PREROLL_SEC,
};
use ursula_engine::osing::{
    self, crc32, inflate_rfc1951, parse_zip, sha256_hex, OsingArchive, DEFAULT_MAX_MEMBER_BYTES,
    MANIFEST_NAME, VOICE_CONFIG_NAME, ZIP_METHOD_DEFLATED, ZIP_METHOD_STORED,
};
use ursula_engine::physics::{apply_physics_sculpt_with_stats, PhysicsSculptParams};
use ursula_engine::presets::{
    self, apply_formant_shift_to_mel, apply_slider_dsp, apply_slider_expression_to_f0,
    compile_prompt_to_sliders, PresetVault, SliderState,
};
use ursula_engine::shell::{clone_shell_from_wav, load_shell};
use ursula_engine::speak;
use ursula_engine::speech_prosody::{
    plan_speech_phrase, synthesize_nonverbal_pcm, NonVerbalType, SpeechProsodyConfig,
};
use ursula_engine::svc::{convert_audio_svc, SvcOptions};
use ursula_engine::synth_dsp::{synth_track_dsp, DspDefaults, DspNote, DspProfile, DspTrackParams};
use ursula_engine::verify::{verify_wav_file, VerifyConfig, VerifyNote};
use ursula_engine::vocos::{
    VocoderCarrierMode, VoxVocosModel, FLAG_PHASE_MOD_NOISE, VOXVOC01_MAGIC, VOXVOC02_MAGIC,
};
use ursula_engine::voice_dna::{
    extract_viseme_timeline_from_pcm, extract_voice_dna_from_pcm, visemes_to_json, VisemeFrame,
    VoiceDNA,
};
use ursula_engine::wav::{
    normalize_peak_safe, read_wav_all, read_wav_mono, write_wav_format, write_wav_mono,
    write_wav_mono_format, write_wav_stereo_format, WavFormat,
};

enum AcousticModel {
    Flow1(VoxFlowModel),
    Flow2(VoxFlow2Model),
}

#[derive(Clone)]
struct AcousticSynthOpts {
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

impl AcousticModel {
    fn from_bytes(data: &[u8], label: &str) -> Result<Self, String> {
        if data.len() < 8 {
            return Err(format!(
                "acoustic model '{}' too short ({} bytes)",
                label,
                data.len()
            ));
        }
        match &data[0..8] {
            m if m == VOXFLOW2_MAGIC => Ok(Self::Flow2(VoxFlow2Model::from_bytes(data)?)),
            m if m == VOXFLOW1_MAGIC => Ok(Self::Flow1(VoxFlowModel::from_bytes(data)?)),
            other => Err(format!(
                "unknown acoustic model magic {:?} in '{}' (expected VOXFLOW2 or VOXFLOW1)",
                other, label
            )),
        }
    }

    fn from_file(path: &str) -> Result<Self, String> {
        let data = fs::read(path)
            .map_err(|e| format!("failed to read acoustic model file '{}': {}", path, e))?;
        Self::from_bytes(&data, path)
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

    fn infer_score_with_morph(
        &self,
        score: &[ScorePhoneme],
        opts: &AcousticSynthOpts,
        morph: Option<&MorphControl>,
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
                m.infer_score_with_morph(score, &p, morph)
            }
        }
    }

    fn infer_score(
        &self,
        score: &[ScorePhoneme],
        opts: &AcousticSynthOpts,
    ) -> Result<FlowOutput, String> {
        self.infer_score_with_morph(score, opts, None)
    }
}

enum Vocoder {
    Nsf(VoxNsfModel),
    Vocos(VoxVocosModel),
}

impl Vocoder {
    fn from_bytes(data: &[u8], label: &str) -> Result<Self, String> {
        if data.len() < 8 {
            return Err(format!(
                "vocoder '{}' too short ({} bytes)",
                label,
                data.len()
            ));
        }
        match &data[0..8] {
            m if m == VOXVOC01_MAGIC || m == VOXVOC02_MAGIC => {
                Ok(Self::Vocos(VoxVocosModel::from_bytes(data)?))
            }
            m if m == VOXNSF01_MAGIC => Ok(Self::Nsf(VoxNsfModel::from_bytes(data)?)),
            other => Err(format!(
                "unknown vocoder magic {:?} in '{}' (expected VOXVOC01, VOXVOC02, or VOXNSF01)",
                other, label
            )),
        }
    }

    fn from_file(path: &str) -> Result<Self, String> {
        let data = fs::read(path)
            .map_err(|e| format!("failed to read vocoder file '{}': {}", path, e))?;
        Self::from_bytes(&data, path)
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

    fn vocode(&self, mel: &[f32], f0_hz: &[f32], seed: u64) -> Result<Vec<f32>, String> {
        match self {
            Self::Nsf(m) => m.vocode(mel, f0_hz, seed),
            Self::Vocos(m) => m.vocode(mel, f0_hz, seed),
        }
    }

    fn vocode_with_physics_options(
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
                        "--carrier and --phase-mod-noise require a VOXVOC01/VOXVOC02 vocoder (not VOXNSF01)"
                            .to_string(),
                    );
                }
                m.vocode(mel, f0_hz, seed)
            }
            Self::Vocos(m) => {
                if carrier_mode == VocoderCarrierMode::ModelDefault && flag_or_mask == 0 {
                    m.vocode(mel, f0_hz, seed)
                } else {
                    m.vocode_with_physics_options(mel, f0_hz, None, seed, carrier_mode, flag_or_mask)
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

fn validate_model_pair(
    acoustic: &AcousticModel,
    vocoder: &Vocoder,
    singer_id: usize,
    flow_label: &str,
) -> Result<(), String> {
    if singer_id >= acoustic.n_singers() {
        return Err(format!(
            "singer_id {} out of range for model '{}' (n_singers={})",
            singer_id,
            flow_label,
            acoustic.n_singers()
        ));
    }
    if acoustic.sample_rate() != vocoder.sample_rate()
        || acoustic.hop_length() != vocoder.hop_length()
        || acoustic.n_mels() != vocoder.n_mels()
    {
        return Err(format!(
            "model mismatch: {}(sr={}, hop={}, mels={}) vs {}(sr={}, hop={}, mels={})",
            acoustic.tag(),
            acoustic.sample_rate(),
            acoustic.hop_length(),
            acoustic.n_mels(),
            vocoder.tag(),
            vocoder.sample_rate(),
            vocoder.hop_length(),
            vocoder.n_mels()
        ));
    }
    Ok(())
}

fn render_and_write_wav(
    acoustic: &AcousticModel,
    vocoder: &Vocoder,
    score: &[ScorePhoneme],
    opts: &AcousticSynthOpts,
    double_track: bool,
    slider_dsp: Option<&SliderState>,
    physics_sculpt: Option<&PhysicsSculptParams>,
    morph: Option<&MorphControl>,
    carrier_mode: VocoderCarrierMode,
    vocoder_flag_mask: u32,
    wav_format: WavFormat,
    out_wav: &str,
    t0: Instant,
) -> Result<(), String> {
    let sr = vocoder.sample_rate() as u32;
    let hop = vocoder.hop_length();
    let n_mels = vocoder.n_mels();

    if double_track {
        // Independent parallel stereo retakes using distinct deterministic seeds.
        let seed_r = ursula_engine::expression::double_track_right_seed(opts.seed);
        let opts_r = AcousticSynthOpts {
            seed: seed_r,
            ..opts.clone()
        };
        let (res_l, res_r) = std::thread::scope(|s| {
            let h_l = s.spawn(|| -> Result<(usize, Vec<f32>), String> {
                let mut flow_l = acoustic.infer_score_with_morph(score, opts, morph)?;
                if let Some(sliders) = slider_dsp {
                    apply_slider_expression_to_f0(&mut flow_l.f0_hz, hop, sr, sliders);
                    apply_formant_shift_to_mel(
                        &mut flow_l.mel,
                        n_mels,
                        flow_l.n_frames,
                        sliders.formant_shift_st,
                    );
                }
                let w = vocoder.vocode_with_physics_options(
                    &flow_l.mel,
                    &flow_l.f0_hz,
                    opts.seed,
                    carrier_mode,
                    vocoder_flag_mask,
                )?;
                Ok((flow_l.n_frames, w))
            });
            let r = (|| -> Result<Vec<f32>, String> {
                let mut flow_r = acoustic.infer_score_with_morph(score, &opts_r, morph)?;
                if let Some(sliders) = slider_dsp {
                    apply_slider_expression_to_f0(&mut flow_r.f0_hz, hop, sr, sliders);
                    apply_formant_shift_to_mel(
                        &mut flow_r.mel,
                        n_mels,
                        flow_r.n_frames,
                        sliders.formant_shift_st,
                    );
                }
                vocoder.vocode_with_physics_options(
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
        let (n_frames_l, wav_l) = res_l?;
        let wav_r = res_r?;
        let (mut out_l, mut out_r, len_max) = if let Some(sliders) = slider_dsp {
            // Neural dual-retake already provides true stereo width; apply tonal/dynamics DSP cleanly.
            let mut per_ch = sliders.clone();
            per_ch.double_width = 0.0;
            let (pl, _) = apply_slider_dsp(&wav_l, sr, &per_ch);
            let (pr, _) = apply_slider_dsp(&wav_r, sr, &per_ch);
            let n = pl.len().max(pr.len());
            (pl, pr, n)
        } else {
            let n = wav_l.len().max(wav_r.len());
            (wav_l, wav_r, n)
        };
        if let Some(phys) = physics_sculpt {
            let mut phys_l = phys.clone();
            phys_l.seed = opts.seed;
            let mut phys_r = phys.clone();
            phys_r.seed = seed_r;
            let _ = apply_physics_sculpt_with_stats(&mut out_l, sr, &phys_l);
            let _ = apply_physics_sculpt_with_stats(&mut out_r, sr, &phys_r);
        }
        write_wav_stereo_format(out_wav, &out_l, &out_r, sr, wav_format)?;
        let dur_s = (len_max as f64) / (sr as f64);
        let elapsed = t0.elapsed().as_secs_f64();
        println!(
            "Synthesized stereo double-track [{}+{}] ({}) -> {} ({:.2}s @ {} Hz, {} frames, RTF={:.3}x)",
            acoustic.tag(),
            vocoder.tag(),
            wav_format.as_str(),
            out_wav,
            dur_s,
            sr,
            n_frames_l,
            elapsed / dur_s.max(1e-6)
        );
        return Ok(());
    }

    let mut flow_l = acoustic.infer_score_with_morph(score, opts, morph)?;
    if let Some(sliders) = slider_dsp {
        apply_slider_expression_to_f0(&mut flow_l.f0_hz, hop, sr, sliders);
        apply_formant_shift_to_mel(
            &mut flow_l.mel,
            n_mels,
            flow_l.n_frames,
            sliders.formant_shift_st,
        );
    }
    let wav_l = vocoder.vocode_with_physics_options(
        &flow_l.mel,
        &flow_l.f0_hz,
        opts.seed,
        carrier_mode,
        vocoder_flag_mask,
    )?;

    if let Some(sliders) = slider_dsp {
        let (mut proc_l, opt_r) = apply_slider_dsp(&wav_l, sr, sliders);
        if let Some(mut proc_r) = opt_r {
            if let Some(phys) = physics_sculpt {
                let mut phys_l = phys.clone();
                phys_l.seed = opts.seed;
                let mut phys_r = phys.clone();
                phys_r.seed = opts.seed.wrapping_add(1337).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let _ = apply_physics_sculpt_with_stats(&mut proc_l, sr, &phys_l);
                let _ = apply_physics_sculpt_with_stats(&mut proc_r, sr, &phys_r);
            }
            write_wav_stereo_format(out_wav, &proc_l, &proc_r, sr, wav_format)?;
            let dur_s = (proc_l.len().max(proc_r.len()) as f64) / (sr as f64);
            let elapsed = t0.elapsed().as_secs_f64();
            println!(
                "Synthesized stereo [{}+{}] ({}) -> {} ({:.2}s @ {} Hz, {} frames, RTF={:.3}x)",
                acoustic.tag(),
                vocoder.tag(),
                wav_format.as_str(),
                out_wav,
                dur_s,
                sr,
                flow_l.n_frames,
                elapsed / dur_s.max(1e-6)
            );
        } else {
            if let Some(phys) = physics_sculpt {
                let mut phys_l = phys.clone();
                phys_l.seed = opts.seed;
                let _ = apply_physics_sculpt_with_stats(&mut proc_l, sr, &phys_l);
            }
            write_wav_mono_format(out_wav, &proc_l, sr, wav_format)?;
            let dur_s = (proc_l.len() as f64) / (sr as f64);
            let elapsed = t0.elapsed().as_secs_f64();
            println!(
                "Synthesized mono [{}+{}] ({}) -> {} ({:.2}s @ {} Hz, {} frames, RTF={:.3}x)",
                acoustic.tag(),
                vocoder.tag(),
                wav_format.as_str(),
                out_wav,
                dur_s,
                sr,
                flow_l.n_frames,
                elapsed / dur_s.max(1e-6)
            );
        }
    } else if let Some(phys) = physics_sculpt {
        let mut proc_l = wav_l;
        let mut phys_l = phys.clone();
        phys_l.seed = opts.seed;
        let _ = apply_physics_sculpt_with_stats(&mut proc_l, sr, &phys_l);
        write_wav_mono_format(out_wav, &proc_l, sr, wav_format)?;
        let dur_s = (proc_l.len() as f64) / (sr as f64);
        let elapsed = t0.elapsed().as_secs_f64();
        println!(
            "Synthesized mono [{}+{}] ({}) -> {} ({:.2}s @ {} Hz, {} frames, RTF={:.3}x)",
            acoustic.tag(),
            vocoder.tag(),
            wav_format.as_str(),
            out_wav,
            dur_s,
            sr,
            flow_l.n_frames,
            elapsed / dur_s.max(1e-6)
        );
    } else {
        write_wav_mono_format(out_wav, &wav_l, sr, wav_format)?;
        let dur_s = (wav_l.len() as f64) / (sr as f64);
        let elapsed = t0.elapsed().as_secs_f64();
        println!(
            "Synthesized mono [{}+{}] ({}) -> {} ({:.2}s @ {} Hz, {} frames, RTF={:.3}x)",
            acoustic.tag(),
            vocoder.tag(),
            wav_format.as_str(),
            out_wav,
            dur_s,
            sr,
            flow_l.n_frames,
            elapsed / dur_s.max(1e-6)
        );
    }
    Ok(())
}

fn print_usage() {
    eprintln!(
        "ursula — Pure-Rust Zero-Dependency OpenSing v1 & VOXFLOW2/VOXFLOW1 + VOXVOC01/VOXVOC02/VOXNSF01 48 kHz Singing Engine\n\
         \n\
         OPENSING v1 USAGE (all accept --json, exit 0 on ok / 1 on error or verify failure):\n\
           ursula pack <voice-dir> <out.osing> [--json]\n\
               Pack a voicebank directory into a verified opensing/v1 .osing archive (ZIP_STORED binaries).\n\
           ursula validate <voice.osing> [--json]\n\
               Validate manifest, stats, path safety, SHA256SUMS.json, and backend layout.\n\
           ursula unpack <voice.osing> <out-dir> [--json]\n\
               Safely extract a .osing archive with zip-slip protection.\n\
           ursula render <song.oscore> --voice <voice.osing> --out <out-dir> [OPTIONS]\n\
               Render .oscore (YAML or JSON) stems + stereo mix.wav with 1.0s preroll.\n\
               --seed N                  Deterministic PRNG seed (default: 42)\n\
               --wav-format FMT          Output WAV format: pcm16|pcm24|f32 (default: pcm16)\n\
               --clean-studio 0..1       Override ursula-hnm studio cleanliness\n\
               --refine-steps N          Override ursula-hnm RK2 shallow-flow steps\n\
               --refine-sigma F          Override ursula-hnm shallow-flow init noise sigma\n\
               --json                    Emit structured JSON report on stdout\n\
           ursula verify <song.oscore> <track.wav> [OPTIONS]\n\
               Verify pitch/range/silence/clipping via MPM-FFT (60..1200 Hz).\n\
               --voice <voice.osing>     Voicebank for range and articulation vowel spans\n\
               --track <name>            Track name (default: lead; resolves derive_from chains)\n\
               --preroll-sec F           Leading preroll offset in seconds (default: 1.0)\n\
               --pitch-tol F             Pitch error tolerance in cents (default: 45.0)\n\
               --fmin F --fmax F         Pitch tracker bounds in Hz (default: 60..1200)\n\
               --ref <ref.wav>           Reference WAV for ZCR ratio comparison\n\
               --quality                 Include Phase 0 quality metrics (ZCR, HNR, tilt, 7 bands)\n\
               --refine-steps N --refine-sigma F  Echo render settings into JSON report\n\
               --json                    Emit structured JSON report on stdout\n\
           ursula sing-take <take.npz|take.npy|take.json> --voice <voice.osing> --out <out.wav> [OPTIONS]\n\
               Render a frame-level take (no preroll) using an ursula-hnm .osing archive.\n\
               --seed N --wav-format pcm16|pcm24|f32 --clean-studio F --refine-steps N --refine-sigma F --json\n\
         \n\
         PRESET VAULT, VOICE SHELLS & PROMPT-TO-SLIDERS:\n\
           ursula presets [--file <path>] [--json]\n\
               List all voice presets from ursula_presets_v1.json (defaults to models/presets/ursula_presets_v1.json).\n\
           ursula prompt-to-sliders \"<prompt>\" [--preset <id>] [--file <path>] [--json]\n\
               Deterministically compile natural-language trait modifiers into clamped slider values + matched rules.\n\
           ursula clone-shell <ref.wav> --out <out.shell> [--name <label>] [--json]\n\
               Extract a verified URSHELL1 voice/instrument shell (<15 ms pure-Rust) from a reference WAV.\n\
           ursula inspect-shell <file.shell> [--json]\n\
               Validate SHA-256 integrity and inspect an URSHELL1 .shell file.\n\
           ursula physics-sculpt <in.wav> <out.wav> [--preset vocal_silk|operatic_ring|breathy_intimate|neutral] [--piriform-db -6.0] [--piriform-hz 4650] [--lip-air 0.0] [--wav-format pcm16|pcm24|f32] [--json]\n\
               Apply pure-Rust Dang-Honda piriform notch, Levine-Schwinger lip presence, catch-breath air floor & soft limiter.\n\
           ursula bench --flow <vox_flow2.bin> --vocoder <vox_vocoder.bin> [--iters 7] [--warmup 2] [--dur 0.65] [--refine-steps 0] [--double-track] [--physics operatic_ring] [--phrase] [--json]\n\
               Run reproducible --release per-stage benchmark (flow2, vocos, physics_sculpt, E2E min/p50/p99, RTF, GFLOP/s).\n\
           ursula midi-inspect <song.mid> [--json]\n\
               Parse a Standard MIDI File (SMF 0/1) and emit tempo, track count, duration, and melody notes.\n\
           ursula svc <in.wav> <vox_vocoder.bin> <out.wav> [--pitch-shift ST] [--formant-shift ST] [--carrier default|flat|lf|brass|bowed|reed] [--phase-mod-noise] [--physics PRESET] [--shell FILE] [--prompt TEXT] [--seed N] [--wav-format pcm16|pcm24|f32] [--json]\n\
               Zero-sample Hum-to-Sing / Voice-to-Voice / Hum-to-Instrument transfer via VOXVOC02.\n\
           ursula npc <flow2.bin> <vocos.bin> <voice> \"<script>\" <out.wav> [--seed N] [--visemes-out path.json] [--dna path.dna] [--mood tavern] [--bpm 96] [--json]\n\
               Render Skyrim-style NPC script (Mode::Speak default, explicit ♪ sing ♪, [sigh]/[laugh]/[whisper]/[shout]) + Foreplay 0..=14 visemes.\n\
           ursula speak --text \"<text>\" --out <out.wav> --prosody-bin <c3.bin> --flow-bin <flow.bin> --vocoder-bin <voc.bin> [--ref <wav>] [--sounds <csv>] [--speaker-bin <c1.bin>] [--default-speaker] [--speaking-rate 1.0] [--ode-steps 8] [--solver euler|rk2] [--cfg-scale 1.0] [--seed 42] [--emotion neutral] [--flags 0] [--ref-f0-hz HZ] [--json]\n\
               Offline 48 kHz talking-voice CLI chaining URSSPK01 (C1) + VOXSPK01 (C3) + SPKFLOW1 (Flow) + VOXVOC (Vocoder).\n\
           ursula voice-dna <in.wav> <out.dna> [--name label] [--json]\n\
               Extract a SHA-256-sealed URSDNA1 VoiceDNA identity binary from a reference WAV.\n\
           ursula causal-npc [--wavehax path.mvx1] [--mapper path.mvx1] [--voices 16] [--frames 120] [--out-wav path.wav] [--json]\n\
               Benchmark N concurrent real-time Causal Wavehax v1.5 NPC voices (5.0 ms frames) with optional voice-0 WAV output.\n\
           ursula --mcp | ursula mcp\n\
               Start the built-in zero-dependency JSON-RPC 2.0 MCP stdio server (10 live Ursula tools).\n\
         \n\
         LEGACY USAGE:\n\
           ursula sing <vox_flow.bin> <vox_vocoder.bin> <singer_name_or_id> \"<lyrics>\" <midi_csv> <out.wav> [OPTIONS]\n\
           ursula sing <vox_flow.bin> <vox_vocoder.bin> <singer_name_or_id> <out.wav> --phonemes-score \"<lines>\" [OPTIONS]\n\
           ursula sing <take.npz|take.npy|take.json> --voice <voice.osing> --out <out.wav> [OPTIONS]\n\
               Auto-detects VOXFLOW2 vs VOXFLOW1 and VOXVOC01/VOXVOC02 vs VOXNSF01.\n\
               When --voice is present, routes directly to sing-take.\n\
               --seed N                  Deterministic PRNG seed (default: 42)\n\
               --double-track            Render stereo double-tracked takes using 2 distinct retake seeds\n\
               --breath 0..1             Breathiness control in [0, 1] (default: 0.2)\n\
               --tension -1..1           Vocal tension control in [-1, 1] (default: 0.0)\n\
               --chest -1..1             Chest-weight low-shelf warmth in [-1, 1]\n\
               --air 0..1                High-frequency airiness control in [0, 1]\n\
               --brightness -1..1        Presence/brightness control in [-1, 1]\n\
               --fry 0..1                Sub-harmonic vocal fry texture in [0, 1]\n\
               --tempo BPM               Score tempo in BPM (default: 100.0)\n\
               --lang en|ja|sv           Lyric G2P language override (default: auto-detect EN/JA/SV)\n\
               --clean-studio 0..1       VOXFLOW2 studio cleanliness control (default: 1.0)\n\
               --refine-steps N          VOXFLOW2 RK2 shallow-flow steps (default: 0 = base_mel only)\n\
               --refine-sigma F          VOXFLOW2 shallow-flow init noise sigma (default: 0.08)\n\
               --preset <id>             Load preset defaults & DSP post-chain (id, name, or voice_slug)\n\
               --presets-file <path>     Custom preset vault JSON path (default: models/presets/ursula_presets_v1.json)\n\
               --prompt \"<modifiers>\"    Stack deterministic prompt-to-slider modifiers on active state\n\
               --shell <file.shell>      Load verified URSHELL1 voice shell (speaker blend + auto-calibrated sliders)\n\
               --physics <preset>        Optional physical acoustics sculpt (vocal_silk|operatic_ring|breathy_intimate|neutral)\n\
               --carrier <mode>          VOXVOC02 harmonic carrier (default|flat|lf|brass|bowed|reed)\n\
               --phase-mod-noise         Enable VOXVOC02 glottal open-phase synchronous noise modulation\n\
               --vowel-xy X,Y            Continuous 2D bilinear vowel morph coordinate in [0,1]x[0,1] (aa/iy/eh/uw)\n\
               --vowel-xy-end X,Y        Optional end 2D vowel morph coordinate for smooth mid-phrase glide\n\
               --pitch-bend S,E          Smooth linear pitch-bend ramp in cents (start,end)\n\
               --wav-format FMT          Output WAV format: pcm16|pcm24|f32 (default: pcm16)\n\
               --phonemes-score \"<...>\"  Explicit phoneme score ('ph1 ph2 ... <midi> <dur_s>; ...')\n\
               --midi <song.mid>         Drive melody pitches & note durations directly from a Standard MIDI File (SMF 0/1)\n\
               --export-mid <out.mid>    Export the synthesized vocal melody as a Standard MIDI File (SMF 0)\n\
         \n\
           ursula play-note <vox_flow.bin> <vox_vocoder.bin> <singer> <vowel_ph> <midi> <dur_s> <out.wav> [OPTIONS]\n\
               Playable sustained vocal note ('aa', 'iy', 'uw', 'm', 'sh aa', 's iy', etc.).\n\
               --breath F --tension F --chest F --air F --brightness F --fry F --seed N --double-track --clean-studio F --refine-steps N --refine-sigma F --preset <id> --presets-file <path> --prompt \"<modifiers>\" --shell <file.shell> --physics <preset> --carrier <mode> --phase-mod-noise --vowel-xy X,Y --vowel-xy-end X,Y --pitch-bend S,E --wav-format pcm16|pcm24|f32\n\
         \n\
           ursula verify-flow2 <vox_flow2.bin> <frame_feats_f32.bin> <score_f0_f32.bin> <x0_f32.bin> <n_frames> <out_mel_f32.bin> <out_pros_f32.bin> [OPTIONS]\n\
               Deterministic PyTorch-vs-Rust VOXFLOW2 parity harness (frame_feats is [cond_in_dim, n_frames] channel-major).\n\
               --refine-steps N (default: 8) --refine-sigma F (default: 0.08) --seed N (default: 42) --frame-major\n\
         \n\
           ursula vocode-npy <vox_nsf.bin> <mel_f32.bin> <f0_f32.bin> <n_frames> <out.wav> [--seed N]\n\
               Vocode raw little-endian f32 mel [80, n_frames] + f0 [n_frames] via VOXNSF01 into 48 kHz WAV.\n\
         \n\
           ursula vocode-vocos <vox_vocos.bin> <mel_f32.bin> <f0_f32.bin> <n_frames> <out.wav> [--seed N] [--noise-f32 <noise_f32.bin>]\n\
               Vocode raw little-endian f32 mel [n_mels, n_frames] + f0 [n_frames] via VOXVOC01/VOXVOC02 into 48 kHz WAV."
    );
}

fn emit_json_ok(val: &JsonValue) {
    println!("{}", json::to_string_pretty_sorted(val));
}

fn emit_json_err(err: &str) {
    let v = JsonValue::Object(vec![
        ("ok".to_string(), JsonValue::Bool(false)),
        ("error".to_string(), JsonValue::String(err.to_string())),
    ]);
    println!("{}", json::to_string_compact(&v));
}

fn round3(v: f64) -> f64 {
    if v.is_finite() {
        (v * 1000.0).round() / 1000.0
    } else {
        0.0
    }
}

fn safe_track_filename(name: &str) -> Result<String, String> {
    if name.is_empty() {
        return Err("track name cannot be empty".to_string());
    }
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else {
            return Err(format!(
                "unsafe track name {:?} (only ASCII letters, digits, '_', '-' allowed)",
                name
            ));
        }
    }
    Ok(out)
}

fn load_g2p_overrides_from_archive(
    archive: &OsingArchive,
    warnings: &mut Vec<String>,
) -> Result<G2pOverrides, String> {
    let mut overrides = G2pOverrides::new();
    for (lang, member) in [
        ("en", "g2p/en.json"),
        ("ja", "g2p/ja.json"),
        ("sv", "g2p/sv.json"),
    ] {
        if archive.contains(member) {
            let bytes = archive.read_member_bytes(member)?;
            let text = std::str::from_utf8(&bytes)
                .map_err(|e| format!("invalid UTF-8 in archive member '{member}': {e}"))?;
            match overrides.load_lang_json(lang, text) {
                Ok(_) => {}
                Err(e) => warnings.push(format!("failed to load {member}: {e}")),
            }
        }
    }
    Ok(overrides)
}

fn load_archive_or_disk_model(
    archive: &OsingArchive,
    member_or_path: &str,
) -> Result<Option<(Vec<u8>, String)>, String> {
    if archive.contains(member_or_path) {
        let bytes = archive.read_member_bytes(member_or_path)?;
        return Ok(Some((bytes.into_owned(), member_or_path.to_string())));
    }
    let p = Path::new(member_or_path);
    if p.is_file() {
        let bytes = fs::read(p)
            .map_err(|e| format!("failed to read external model '{}': {}", member_or_path, e))?;
        return Ok(Some((bytes, member_or_path.to_string())));
    }
    Ok(None)
}

fn load_ursula_hnm_models(
    archive: &OsingArchive,
    voice_cfg: &JsonValue,
    singer_id: usize,
) -> Result<(AcousticModel, Vocoder, String), String> {
    let routing = voice_cfg.get("routing");
    let mut acoustic_candidates: Vec<String> = Vec::new();
    if let Some(r) = routing {
        if singer_id <= 21 {
            if let Some(p) = r.get("model22").and_then(JsonValue::as_str) {
                acoustic_candidates.push(p.to_string());
            }
        } else if let Some(p) = r.get("model29").and_then(JsonValue::as_str) {
            acoustic_candidates.push(p.to_string());
        }
    }
    if let Some(p) = voice_cfg
        .get("acousticModel")
        .or_else(|| voice_cfg.get("acousticPath"))
        .and_then(JsonValue::as_str)
    {
        acoustic_candidates.push(p.to_string());
    }
    if singer_id <= 21 {
        acoustic_candidates.push("model/acoustic_22.bin".to_string());
    } else {
        acoustic_candidates.push("model/acoustic_29.bin".to_string());
    }
    acoustic_candidates.push("model/acoustic.bin".to_string());
    acoustic_candidates.push("model/acoustic_29.bin".to_string());
    acoustic_candidates.push("model/acoustic_22.bin".to_string());

    let mut loaded_acoustic: Option<(AcousticModel, String)> = None;
    for cand in &acoustic_candidates {
        if let Some((bytes, label)) = load_archive_or_disk_model(archive, cand)? {
            let model = AcousticModel::from_bytes(&bytes, &label)?;
            if singer_id < model.n_singers() {
                loaded_acoustic = Some((model, label));
                break;
            }
        }
    }
    let (acoustic, acoustic_label) = loaded_acoustic.ok_or_else(|| {
        format!(
            "no compatible ursula-hnm acoustic model found for singer_id={singer_id} (tried {:?})",
            acoustic_candidates
        )
    })?;

    let mut vocoder_candidates: Vec<String> = Vec::new();
    if let Some(p) = voice_cfg
        .get("vocoderModel")
        .or_else(|| voice_cfg.get("vocoderPath"))
        .and_then(JsonValue::as_str)
    {
        vocoder_candidates.push(p.to_string());
    }
    vocoder_candidates.push("model/vocoder.bin".to_string());

    let mut loaded_vocoder: Option<Vocoder> = None;
    for cand in &vocoder_candidates {
        if let Some((bytes, label)) = load_archive_or_disk_model(archive, cand)? {
            loaded_vocoder = Some(Vocoder::from_bytes(&bytes, &label)?);
            break;
        }
    }
    let vocoder = loaded_vocoder.ok_or_else(|| {
        format!(
            "no ursula-hnm vocoder model found (tried {:?})",
            vocoder_candidates
        )
    })?;

    validate_model_pair(&acoustic, &vocoder, singer_id, &acoustic_label)?;
    Ok((acoustic, vocoder, acoustic_label))
}

fn resolve_voice_singer_id(voice_cfg: &JsonValue, singer_override: Option<&str>) -> Result<usize, String> {
    if let Some(ov) = singer_override {
        return resolve_singer_id(ov);
    }
    if let Some(id) = voice_cfg.get("singerId").and_then(JsonValue::as_usize) {
        return Ok(id);
    }
    if let Some(slug) = voice_cfg.get("singerSlug").and_then(JsonValue::as_str) {
        return resolve_singer_id(slug);
    }
    Ok(0)
}

fn parse_voice_range(manifest: &JsonValue) -> Result<Option<(i32, i32)>, String> {
    let Some(range_val) = manifest.get("range") else {
        return Ok(None);
    };
    if range_val.is_null() {
        return Ok(None);
    }
    let arr = range_val
        .as_array()
        .ok_or_else(|| "opensing.json 'range' must be a 2-element array".to_string())?;
    if arr.len() != 2 {
        return Err("opensing.json 'range' must contain exactly 2 pitch names".to_string());
    }
    let lo_name = arr[0]
        .as_str()
        .ok_or_else(|| "opensing.json 'range[0]' must be a string".to_string())?;
    let hi_name = arr[1]
        .as_str()
        .ok_or_else(|| "opensing.json 'range[1]' must be a string".to_string())?;
    Ok(Some((
        note_name_to_midi(lo_name)?,
        note_name_to_midi(hi_name)?,
    )))
}

fn apply_peak_safety_mono(samples: &mut [f32]) {
    let mut peak = 0.0f32;
    for s in samples.iter_mut() {
        if !s.is_finite() {
            *s = 0.0;
        } else {
            let a = s.abs();
            if a > peak {
                peak = a;
            }
        }
    }
    if peak > 0.92 {
        let g = 0.89 / peak;
        for s in samples.iter_mut() {
            *s *= g;
        }
    }
}

fn apply_peak_safety_stereo(left: &mut [f32], right: &mut [f32]) {
    let mut peak = 0.0f32;
    for s in left.iter_mut().chain(right.iter_mut()) {
        if !s.is_finite() {
            *s = 0.0;
        } else {
            let a = s.abs();
            if a > peak {
                peak = a;
            }
        }
    }
    if peak > 0.92 {
        let g = 0.89 / peak;
        for s in left.iter_mut().chain(right.iter_mut()) {
            *s *= g;
        }
    }
}

fn prepend_zeros(samples: Vec<f32>, count: usize) -> Vec<f32> {
    if count == 0 {
        return samples;
    }
    let mut out = Vec::with_capacity(count.saturating_add(samples.len()));
    out.resize(count, 0.0);
    out.extend_from_slice(&samples);
    out
}

// ============================================================================
// OpenSing v1 Subcommands
// ============================================================================

fn cmd_pack(args: &[String]) -> Result<i32, String> {
    let mut positional: Vec<&str> = Vec::new();
    let mut want_json = false;
    for a in args {
        match a.as_str() {
            "--json" => want_json = true,
            other if other.starts_with("--") => return Err(format!("unknown option '{other}'")),
            pos => positional.push(pos),
        }
    }
    if positional.len() != 2 {
        return Err("usage: ursula pack <voice-dir> <out.osing> [--json]".to_string());
    }
    let report = osing::pack_osing(Path::new(positional[0]), Path::new(positional[1]))?;
    if want_json {
        emit_json_ok(&report.to_json());
    } else {
        println!(
            "Packed {} files (models={}, art={}) -> {}",
            report.files, report.stats.models, report.stats.art_assets, report.path
        );
    }
    Ok(0)
}

fn cmd_validate(args: &[String]) -> Result<i32, String> {
    let mut positional: Vec<&str> = Vec::new();
    let mut want_json = false;
    for a in args {
        match a.as_str() {
            "--json" => want_json = true,
            other if other.starts_with("--") => return Err(format!("unknown option '{other}'")),
            pos => positional.push(pos),
        }
    }
    if positional.len() != 1 {
        return Err("usage: ursula validate <voice.osing> [--json]".to_string());
    }
    let report = osing::validate_osing(Path::new(positional[0]))?;
    if want_json {
        emit_json_ok(&report.to_json());
    } else if report.ok {
        println!(
            "VALID {} (id={}, backend={}, warnings={})",
            positional[0],
            report.id,
            report.backend,
            report.warnings.len()
        );
        for w in &report.warnings {
            eprintln!("warning: {w}");
        }
    } else {
        eprintln!(
            "INVALID {} ({} error(s))",
            positional[0],
            report.errors.len()
        );
        for e in &report.errors {
            eprintln!("error: {e}");
        }
    }
    Ok(if report.ok { 0 } else { 1 })
}

fn cmd_unpack(args: &[String]) -> Result<i32, String> {
    let mut positional: Vec<&str> = Vec::new();
    let mut want_json = false;
    for a in args {
        match a.as_str() {
            "--json" => want_json = true,
            other if other.starts_with("--") => return Err(format!("unknown option '{other}'")),
            pos => positional.push(pos),
        }
    }
    if positional.len() != 2 {
        return Err("usage: ursula unpack <voice.osing> <out-dir> [--json]".to_string());
    }
    let report = osing::unpack_osing(Path::new(positional[0]), Path::new(positional[1]))?;
    if want_json {
        emit_json_ok(&report.to_json());
    } else {
        println!("Unpacked {} files -> {}", report.files, report.path);
    }
    Ok(0)
}

fn render_track_formant_dsp(
    score: &Score,
    resolved: &Track,
    sr: u32,
    profile: &DspProfile,
    g2p_overrides: &G2pOverrides,
    track_seed_val: u64,
) -> Vec<f32> {
    let preroll_samples = (PREROLL_SEC * sr as f64).round().max(0.0) as usize;
    let delay_samples = if resolved.delay_ms.is_finite() && resolved.delay_ms > 0.0 {
        (resolved.delay_ms * 0.001 * sr as f64).round().max(0.0) as usize
    } else {
        0
    };
    if resolved.notes.is_empty() {
        return vec![0.0f32; preroll_samples.saturating_add(delay_samples)];
    }

    let defaults = DspDefaults {
        mode: score.defaults.mode.clone(),
        vibrato: score.defaults.vibrato,
        breathiness: score.defaults.breathiness,
        tension: score.defaults.tension,
        gender: score.defaults.gender,
        auto_pitch: score.defaults.auto_pitch,
    };
    let dsp_notes: Vec<DspNote> = resolved
        .notes
        .iter()
        .map(|n| {
            let ph_override = if n.phonemes.is_empty() {
                None
            } else {
                Some(n.phonemes.join(" "))
            };
            DspNote {
                start_beat: n.start_beat(),
                duration: n.duration,
                midi: n.midi,
                lyric: n.lyric.clone(),
                lang: n.lang.clone(),
                mode: n.mode.clone(),
                phonemes: ph_override,
                vibrato: n.vibrato,
                breathiness: n.breathiness,
                tension: n.tension,
                gender: n.gender,
                flip: n.flip,
                scoop: n.scoop,
                gain_db: n.gain_db,
            }
        })
        .collect();
    // `resolved.notes` are already transposed by `Score::resolve_track`; pass transpose = 0.
    let tp = DspTrackParams {
        detune_cents: resolved.detune_cents,
        gender_offset: resolved.gender_offset,
        transpose: 0,
        seed: track_seed_val,
    };
    let body = synth_track_dsp(
        &dsp_notes,
        score.bpm,
        sr,
        &defaults,
        profile,
        Some(g2p_overrides),
        &tp,
    );
    prepend_zeros(body, preroll_samples.saturating_add(delay_samples))
}

#[allow(clippy::too_many_arguments)]
fn render_track_ursula_hnm(
    score: &Score,
    resolved: &Track,
    acoustic: &AcousticModel,
    vocoder: &Vocoder,
    art: &ArticulationTable,
    g2p_overrides: &G2pOverrides,
    opts: &AcousticSynthOpts,
    warnings: &mut Vec<String>,
) -> Result<Vec<f32>, String> {
    let sr = vocoder.sample_rate() as u32;
    let hop = vocoder.hop_length();
    let frame_sec = art.target_frame_sec;
    let preroll_samples = (PREROLL_SEC * sr as f64).round().max(0.0) as usize;
    let delay_samples = if resolved.delay_ms.is_finite() && resolved.delay_ms > 0.0 {
        (resolved.delay_ms * 0.001 * sr as f64).round().max(0.0) as usize
    } else {
        0
    };
    if resolved.notes.is_empty() {
        warnings.push(format!("track '{}' has no notes; emitted silence", resolved.name));
        return Ok(vec![0.0f32; preroll_samples.saturating_add(delay_samples)]);
    }

    let mut arena = ArenaScratch::with_capacity(resolved.notes.len());
    let mut g2p_warn_seen: Vec<String> = Vec::new();
    let timeline = plan_timeline(
        &resolved.notes,
        score.bpm,
        art,
        0.0,
        DEFAULT_TAIL_SEC,
        &mut arena,
        |lyric, lang| {
            let res = lyric_to_phonemes_lang(lyric, lang, Some(g2p_overrides), None);
            for w in res.warnings {
                if !g2p_warn_seen.contains(&w) {
                    g2p_warn_seen.push(w);
                }
            }
            res.phonemes
        },
    );
    warnings.extend(g2p_warn_seen);

    if timeline.phonemes.is_empty() {
        return Ok(vec![0.0f32; preroll_samples.saturating_add(delay_samples)]);
    }

    // Build exact ScorePhoneme sequence from planned timeline spans (duration net disabled).
    let mut score_ph: Vec<ScorePhoneme> = Vec::with_capacity(timeline.phonemes.len());
    let mut ph_warn_seen: Vec<String> = Vec::new();
    for (idx, span) in timeline.phonemes.iter().enumerate() {
        let len_frames = (span.end - span.start).max(1) as f64;
        let mid_frame = span.start + (span.end - span.start) / 2;
        let (ids, w_list) = phonemes_to_ursula_ids(std::slice::from_ref(&span.token));
        for w in w_list {
            if !ph_warn_seen.contains(&w) {
                ph_warn_seen.push(w);
            }
        }
        let mapped_ids: Vec<usize> = if ids.is_empty() {
            // Skip unmapped / geminate-only markers while retaining timing via silence if needed
            vec![PH_SIL]
        } else {
            ids
        };
        let pitch_midi = timeline
            .pitches
            .iter()
            .find(|p| mid_frame >= p.start && mid_frame < p.end)
            .map(|p| p.midi as f32)
            .unwrap_or(0.0);
        let note_idx = timeline
            .spans
            .iter()
            .find(|ns| mid_frame >= ns.start && mid_frame < ns.end)
            .map(|ns| ns.note_index)
            .unwrap_or(0);
        let is_last = idx + 1 == timeline.phonemes.len();
        let dur_each_s = ((len_frames * frame_sec) / mapped_ids.len() as f64) as f32;
        for ph_id in mapped_ids {
            let midi_val = if is_pause_id(ph_id) { 0.0 } else { pitch_midi };
            score_ph.push(ScorePhoneme {
                ph_id,
                midi: midi_val,
                base_dur_s: dur_each_s.max(0.01),
                note_dur_s: (len_frames * frame_sec) as f32,
                stress: if is_pause_id(ph_id) { 0.0 } else { 1.0 },
                is_phrase_end: is_last,
                note_index: note_idx,
            });
        }
    }
    warnings.extend(ph_warn_seen);

    if score_ph.is_empty() {
        return Ok(vec![0.0f32; preroll_samples.saturating_add(delay_samples)]);
    }

    let mut flow = acoustic.infer_score(&score_ph, opts)?;

    // Apply expressive OpenSing F0 curves (deadpan/vibrato/scoop/flip/detune) on voiced frames
    // inside each planned note span, preserving exact frame count.
    let mut rng = SplitMix64::new(opts.seed);
    let mut gain_per_frame = vec![1.0f32; flow.n_frames];
    let mut frame_cursor = 0usize;
    let mut ph_start_frames: Vec<usize> = Vec::with_capacity(score_ph.len());
    for sp in &score_ph {
        ph_start_frames.push(frame_cursor);
        let nf = ((sp.base_dur_s / frame_sec as f32).round() as usize).max(2);
        frame_cursor = frame_cursor.saturating_add(nf);
    }
    for sp_idx in 0..score_ph.len() {
        let sp = &score_ph[sp_idx];
        let f_start = ph_start_frames[sp_idx];
        let f_end = ph_start_frames
            .get(sp_idx + 1)
            .copied()
            .unwrap_or(flow.n_frames)
            .min(flow.n_frames);
        let nf = f_end.saturating_sub(f_start);
        if nf == 0 || is_pause_id(sp.ph_id) {
            continue;
        }
        if let Some(note) = resolved.notes.get(sp.note_index) {
            let prev_n = sp.note_index.checked_sub(1).and_then(|i| resolved.notes.get(i));
            let next_n = resolved.notes.get(sp.note_index + 1);
            let curve = generate_note_f0_curve_seeded(
                note,
                prev_n,
                next_n,
                nf,
                frame_sec,
                &score.defaults,
                resolved.detune_cents,
                0, // already transposed by resolve_track
                &mut rng,
                0.0,
            );
            let g_lin = 10.0_f64.powf(note.gain_db / 20.0) as f32;
            for (k, hz) in curve.into_iter().enumerate() {
                let idx = f_start + k;
                if idx < flow.f0_hz.len() && flow.f0_hz[idx] > 0.0 && hz.is_finite() && hz > 0.0 {
                    flow.f0_hz[idx] = hz as f32;
                }
                if idx < gain_per_frame.len() {
                    gain_per_frame[idx] = g_lin;
                }
            }
        }
    }

    let mut wav = vocoder.vocode(&flow.mel, &flow.f0_hz, opts.seed)?;
    for (frame_idx, &g) in gain_per_frame.iter().enumerate() {
        if (g - 1.0).abs() > 1e-4 {
            let s0 = frame_idx * hop;
            let s1 = (s0 + hop).min(wav.len());
            for s in &mut wav[s0..s1] {
                *s *= g;
            }
        }
    }
    apply_peak_safety_mono(&mut wav);
    Ok(prepend_zeros(wav, preroll_samples.saturating_add(delay_samples)))
}

fn cmd_render(args: &[String]) -> Result<i32, String> {
    let mut positional: Vec<&str> = Vec::new();
    let mut voice_path: Option<&str> = None;
    let mut out_dir_str: Option<&str> = None;
    let mut seed: u64 = 42;
    let mut wav_format = WavFormat::Pcm16;
    let mut clean_override: Option<f32> = None;
    let mut refine_steps_override: Option<usize> = None;
    let mut refine_sigma_override: Option<f32> = None;
    let mut want_json = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--voice" => {
                i += 1;
                voice_path = Some(args.get(i).ok_or("--voice requires a path")?.as_str());
            }
            "--out" => {
                i += 1;
                out_dir_str = Some(args.get(i).ok_or("--out requires a directory path")?.as_str());
            }
            "--seed" => {
                i += 1;
                let v = args.get(i).ok_or("--seed requires an integer")?;
                seed = v.parse::<u64>().map_err(|_| format!("invalid --seed '{v}'"))?;
            }
            "--wav-format" | "--format" => {
                i += 1;
                let v = args.get(i).ok_or("--wav-format requires pcm16|pcm24|f32")?;
                wav_format = WavFormat::from_str_name(v)?;
            }
            "--clean-studio" => {
                i += 1;
                let v = args.get(i).ok_or("--clean-studio requires a float")?;
                clean_override = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --clean-studio '{v}'"))?
                        .clamp(0.0, 1.0),
                );
            }
            "--refine-steps" => {
                i += 1;
                let v = args.get(i).ok_or("--refine-steps requires an integer")?;
                refine_steps_override = Some(
                    v.parse::<usize>()
                        .map_err(|_| format!("invalid --refine-steps '{v}'"))?,
                );
            }
            "--refine-sigma" => {
                i += 1;
                let v = args.get(i).ok_or("--refine-sigma requires a float")?;
                refine_sigma_override = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --refine-sigma '{v}'"))?
                        .max(0.0),
                );
            }
            "--json" => want_json = true,
            other if other.starts_with("--") => return Err(format!("unknown option '{other}'")),
            pos => positional.push(pos),
        }
        i += 1;
    }

    if positional.len() != 1 {
        return Err(
            "usage: ursula render <song.oscore> --voice <voice.osing> --out <out-dir> [--seed N] [--wav-format pcm16|pcm24|f32] [--json]"
                .to_string(),
        );
    }
    let score_path = positional[0];
    let voice_path = voice_path.ok_or("render requires --voice <voice.osing>")?;
    let out_dir_str = out_dir_str.ok_or("render requires --out <out-dir>")?;
    let out_dir = Path::new(out_dir_str);
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create output directory {:?}: {}", out_dir, e))?;

    let score_bytes =
        fs::read(score_path).map_err(|e| format!("failed to read score '{score_path}': {e}"))?;
    let score = parse_oscore_bytes(&score_bytes)?;

    let archive = OsingArchive::open(Path::new(voice_path))?;
    let manifest = archive.read_member_json(MANIFEST_NAME)?;
    let voice_cfg = archive.read_member_json(VOICE_CONFIG_NAME)?;
    let voice_id = manifest
        .get("id")
        .and_then(JsonValue::as_str)
        .unwrap_or("unknown")
        .to_string();
    let backend = voice_cfg
        .get("backend")
        .or_else(|| manifest.get("backend"))
        .and_then(JsonValue::as_str)
        .unwrap_or("formant-dsp")
        .to_string();

    if backend == "neural-onnx" {
        return Err(
            "backend 'neural-onnx' is not supported in zero-dependency pure-Rust ursula (no onnxruntime)"
                .to_string(),
        );
    }

    let mut warnings: Vec<String> = Vec::new();
    let g2p_overrides = load_g2p_overrides_from_archive(&archive, &mut warnings)?;

    let mut resolved_tracks: Vec<Track> = Vec::with_capacity(score.tracks.len());
    for t in &score.tracks {
        resolved_tracks.push(score.resolve_track(&t.name)?);
    }

    let mut stem_wavs: Vec<Vec<f32>> = Vec::with_capacity(resolved_tracks.len());
    let mut stem_reports: Vec<JsonValue> = Vec::with_capacity(resolved_tracks.len());
    let mut track_names: Vec<JsonValue> = Vec::with_capacity(resolved_tracks.len());
    let sample_rate: u32;

    match backend.as_str() {
        "formant-dsp" => {
            sample_rate = voice_cfg
                .get("sampleRate")
                .and_then(JsonValue::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v > 0)
                .unwrap_or(48_000);
            let mut profile = DspProfile::default();
            if archive.contains("model/profile.json") {
                let prof_json = archive.read_member_json("model/profile.json")?;
                if let Some(sc) = prof_json.get("formantScale").and_then(JsonValue::as_f64) {
                    if sc.is_finite() && sc > 0.0 {
                        profile.formant_scale = sc;
                    }
                }
            }
            for (idx, resolved) in resolved_tracks.iter().enumerate() {
                let safe_name = safe_track_filename(&resolved.name)?;
                let wav = render_track_formant_dsp(
                    &score,
                    resolved,
                    sample_rate,
                    &profile,
                    &g2p_overrides,
                    track_seed(seed, idx),
                );
                let out_path = out_dir.join(format!("{safe_name}.wav"));
                write_wav_mono_format(&out_path, &wav, sample_rate, wav_format)?;
                let dur_sec = round3(wav.len() as f64 / sample_rate as f64);
                track_names.push(JsonValue::String(resolved.name.clone()));
                stem_reports.push(JsonValue::Object(vec![
                    ("track".to_string(), JsonValue::String(resolved.name.clone())),
                    (
                        "file".to_string(),
                        JsonValue::String(out_path.display().to_string()),
                    ),
                    (
                        "notes".to_string(),
                        JsonValue::Number(resolved.notes.len() as f64),
                    ),
                    ("duration_sec".to_string(), JsonValue::Number(dur_sec)),
                ]));
                stem_wavs.push(wav);
            }
        }
        "ursula-hnm" => {
            let singer_id = resolve_voice_singer_id(&voice_cfg, None)?;
            let (acoustic, vocoder, _label) =
                load_ursula_hnm_models(&archive, &voice_cfg, singer_id)?;
            sample_rate = vocoder.sample_rate() as u32;
            let hop = vocoder.hop_length();
            let voice_json_raw =
                String::from_utf8(archive.read_member_bytes(VOICE_CONFIG_NAME)?.into_owned())
                    .map_err(|e| format!("invalid UTF-8 in {VOICE_CONFIG_NAME}: {e}"))?;
            let art = match ArticulationTable::from_voice_json_str(
                &voice_json_raw,
                sample_rate as f64,
                hop as f64,
            ) {
                Ok(t) => t,
                Err(e) => {
                    warnings.push(format!("using default articulation table ({e})"));
                    ArticulationTable::default_for_target(sample_rate as f64, hop as f64)?
                }
            };
            let clean_studio = clean_override.unwrap_or_else(|| {
                voice_cfg
                    .get("recommendedCleanStudio")
                    .and_then(JsonValue::as_f64)
                    .map(|v| (v as f32).clamp(0.0, 1.0))
                    .unwrap_or(1.0)
            });
            let refine_steps = refine_steps_override.unwrap_or_else(|| {
                voice_cfg
                    .get("recommendedRefineSteps")
                    .and_then(JsonValue::as_usize)
                    .unwrap_or(0)
            });
            let refine_sigma = refine_sigma_override.unwrap_or_else(|| {
                voice_cfg
                    .get("recommendedRefineSigma")
                    .and_then(JsonValue::as_f64)
                    .map(|v| (v as f32).max(0.0))
                    .unwrap_or(0.08)
            });

            for (idx, resolved) in resolved_tracks.iter().enumerate() {
                let safe_name = safe_track_filename(&resolved.name)?;
                let opts = AcousticSynthOpts {
                    singer_id,
                    singer_blend: Vec::new(),
                    seed: track_seed(seed, idx),
                    breath: (score.defaults.breathiness as f32).clamp(0.0, 1.0),
                    tension: (score.defaults.tension as f32).clamp(-1.0, 1.0),
                    clean_studio,
                    refine_steps,
                    refine_sigma,
                    use_duration_net: false,
                };
                let wav = render_track_ursula_hnm(
                    &score,
                    resolved,
                    &acoustic,
                    &vocoder,
                    &art,
                    &g2p_overrides,
                    &opts,
                    &mut warnings,
                )?;
                let out_path = out_dir.join(format!("{safe_name}.wav"));
                write_wav_mono_format(&out_path, &wav, sample_rate, wav_format)?;
                let dur_sec = round3(wav.len() as f64 / sample_rate as f64);
                track_names.push(JsonValue::String(resolved.name.clone()));
                stem_reports.push(JsonValue::Object(vec![
                    ("track".to_string(), JsonValue::String(resolved.name.clone())),
                    (
                        "file".to_string(),
                        JsonValue::String(out_path.display().to_string()),
                    ),
                    (
                        "notes".to_string(),
                        JsonValue::Number(resolved.notes.len() as f64),
                    ),
                    ("duration_sec".to_string(), JsonValue::Number(dur_sec)),
                ]));
                stem_wavs.push(wav);
            }
        }
        other => {
            return Err(format!("unknown backend '{other}'"));
        }
    }

    // Equal-power stereo mix across all tracks
    let mix_path = if !stem_wavs.is_empty() {
        let max_len = stem_wavs.iter().map(|w| w.len()).max().unwrap_or(0);
        let mut mix_l = vec![0.0f32; max_len];
        let mut mix_r = vec![0.0f32; max_len];
        for (resolved, wav) in resolved_tracks.iter().zip(stem_wavs.iter()) {
            let gain = 10.0_f64.powf(resolved.gain_db / 20.0);
            let pan = resolved.pan.clamp(-1.0, 1.0);
            let angle = (pan + 1.0) * PI * 0.25;
            let lg = (angle.cos() * gain) as f32;
            let rg = (angle.sin() * gain) as f32;
            for (k, &s) in wav.iter().enumerate() {
                mix_l[k] += s * lg;
                mix_r[k] += s * rg;
            }
        }
        apply_peak_safety_stereo(&mut mix_l, &mut mix_r);
        let mp = out_dir.join("mix.wav");
        write_wav_stereo_format(&mp, &mix_l, &mix_r, sample_rate, wav_format)?;
        Some(mp.display().to_string())
    } else {
        None
    };

    let report = JsonValue::Object(vec![
        ("ok".to_string(), JsonValue::Bool(true)),
        ("voice".to_string(), JsonValue::String(voice_id.clone())),
        ("backend".to_string(), JsonValue::String(backend.clone())),
        (
            "sample_rate".to_string(),
            JsonValue::Number(sample_rate as f64),
        ),
        ("preroll_sec".to_string(), JsonValue::Number(PREROLL_SEC)),
        (
            "wav_format".to_string(),
            JsonValue::String(wav_format.as_str().to_string()),
        ),
        ("seed".to_string(), JsonValue::Number(seed as f64)),
        ("stems".to_string(), JsonValue::Array(stem_reports)),
        ("tracks".to_string(), JsonValue::Array(track_names)),
        (
            "mix".to_string(),
            mix_path.clone().map(JsonValue::String).unwrap_or(JsonValue::Null),
        ),
        (
            "warnings".to_string(),
            JsonValue::Array(warnings.into_iter().map(JsonValue::String).collect()),
        ),
    ]);

    if want_json {
        emit_json_ok(&report);
    } else {
        println!(
            "Rendered {} track(s) [{} / {} / {}] -> {} (preroll={:.1}s, seed={})",
            resolved_tracks.len(),
            voice_id,
            backend,
            wav_format.as_str(),
            out_dir.display(),
            PREROLL_SEC,
            seed
        );
    }
    Ok(0)
}

fn cmd_verify(args: &[String]) -> Result<i32, String> {
    let mut positional: Vec<&str> = Vec::new();
    let mut voice_path: Option<&str> = None;
    let mut track_name = "lead".to_string();
    let mut ref_path: Option<&str> = None;
    let mut cfg = VerifyConfig::default();
    let mut want_json = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--voice" => {
                i += 1;
                voice_path = Some(args.get(i).ok_or("--voice requires a path")?.as_str());
            }
            "--track" => {
                i += 1;
                track_name = args.get(i).ok_or("--track requires a track name")?.clone();
            }
            "--preroll-sec" => {
                i += 1;
                let v = args.get(i).ok_or("--preroll-sec requires a float")?;
                cfg.preroll_sec = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --preroll-sec '{v}'"))?;
            }
            "--pitch-tol" => {
                i += 1;
                let v = args.get(i).ok_or("--pitch-tol requires a float")?;
                cfg.pitch_tol_cents = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --pitch-tol '{v}'"))?;
            }
            "--fmin" => {
                i += 1;
                let v = args.get(i).ok_or("--fmin requires a float")?;
                cfg.fmin_hz = v.parse::<f64>().map_err(|_| format!("invalid --fmin '{v}'"))?;
            }
            "--fmax" => {
                i += 1;
                let v = args.get(i).ok_or("--fmax requires a float")?;
                cfg.fmax_hz = v.parse::<f64>().map_err(|_| format!("invalid --fmax '{v}'"))?;
            }
            "--ref" => {
                i += 1;
                ref_path = Some(args.get(i).ok_or("--ref requires a WAV path")?.as_str());
            }
            "--quality" => {
                cfg.quality = true;
            }
            "--refine-steps" => {
                i += 1;
                let v = args.get(i).ok_or("--refine-steps requires an integer")?;
                cfg.refine_steps = Some(
                    v.parse::<u32>()
                        .map_err(|_| format!("invalid --refine-steps '{v}'"))?,
                );
            }
            "--refine-sigma" => {
                i += 1;
                let v = args.get(i).ok_or("--refine-sigma requires a float")?;
                cfg.refine_sigma = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("invalid --refine-sigma '{v}'"))?,
                );
            }
            "--json" => want_json = true,
            other if other.starts_with("--") => return Err(format!("unknown option '{other}'")),
            pos => positional.push(pos),
        }
        i += 1;
    }

    if positional.len() != 2 {
        return Err(
            "usage: ursula verify <song.oscore> <track.wav> [--voice <voice.osing>] [--track <name>] [--preroll-sec F] [--quality] [--json]"
                .to_string(),
        );
    }
    let score_path = positional[0];
    let wav_path = positional[1];

    let score_bytes =
        fs::read(score_path).map_err(|e| format!("failed to read score '{score_path}': {e}"))?;
    let score = parse_oscore_bytes(&score_bytes)?;
    let resolved = score.resolve_track(&track_name)?;

    cfg.track_name = resolved.name.clone();
    cfg.bpm = score.bpm;
    // `resolved.notes` already carries accumulated `transpose`, so keep `cfg.transpose = 0`.
    cfg.transpose = 0;
    cfg.detune_cents = resolved.detune_cents;
    cfg.delay_ms = resolved.delay_ms;

    if let Some(rp) = ref_path {
        let (_rsr, ref_mono) = ursula_engine::wav::read_wav_mono(rp)?;
        cfg.ref_mono = Some(ref_mono);
    }

    // Optional voicebank range & articulation vowel spans.
    let mut vowel_spans: Vec<Option<(f64, f64)>> = vec![None; resolved.notes.len()];
    if let Some(vp) = voice_path {
        let archive = OsingArchive::open(Path::new(vp))?;
        let manifest = archive.read_member_json(MANIFEST_NAME)?;
        cfg.voice_range_midi = parse_voice_range(&manifest)?;

        let voice_json_raw =
            String::from_utf8(archive.read_member_bytes(VOICE_CONFIG_NAME)?.into_owned())
                .map_err(|e| format!("invalid UTF-8 in {VOICE_CONFIG_NAME}: {e}"))?;
        let voice_cfg = json::parse(&voice_json_raw)?;
        if voice_cfg.get("articulationMs").is_some() || voice_cfg.get("articulation").is_some() {
            let sr = voice_cfg
                .get("sampleRate")
                .and_then(JsonValue::as_f64)
                .filter(|&v| v > 0.0)
                .unwrap_or(48_000.0);
            let hop = voice_cfg
                .get("hopSize")
                .and_then(JsonValue::as_f64)
                .filter(|&v| v > 0.0)
                .unwrap_or(if (sr - 44_100.0).abs() < 1.0 {
                    512.0
                } else {
                    240.0
                });
            if let Ok(art) = ArticulationTable::from_voice_json_str(&voice_json_raw, sr, hop) {
                let mut warn_tmp = Vec::new();
                let g2p_overrides = load_g2p_overrides_from_archive(&archive, &mut warn_tmp)?;
                let mut arena = ArenaScratch::with_capacity(resolved.notes.len());
                let timeline = plan_timeline(
                    &resolved.notes,
                    score.bpm,
                    &art,
                    cfg.preroll_sec,
                    DEFAULT_TAIL_SEC,
                    &mut arena,
                    |lyric, lang| lyric_to_phonemes_lang(lyric, lang, Some(&g2p_overrides), None).phonemes,
                );
                let frame_sec = art.target_frame_sec;
                for ns in &timeline.spans {
                    let mut best: Option<(i32, i32, i32)> = None;
                    for ph in &timeline.phonemes {
                        if !is_vowel(&ph.token) {
                            continue;
                        }
                        let s = ph.start.max(ns.start);
                        let e = ph.end.min(ns.end);
                        let ov = e - s;
                        if ov > 0 && best.map(|b| ov > b.0).unwrap_or(true) {
                            best = Some((ov, s, e));
                        }
                    }
                    if let (Some((_, s, e)), Some(slot)) = (best, vowel_spans.get_mut(ns.note_index)) {
                        *slot = Some((s as f64 * frame_sec, e as f64 * frame_sec));
                    }
                }
            }
        }
    }

    let verify_notes: Vec<VerifyNote> = resolved
        .notes
        .iter()
        .enumerate()
        .map(|(idx, n)| VerifyNote {
            bar: n.bar as i64,
            beat: n.beat,
            start_beat: n.start_beat(),
            duration_beats: n.duration,
            midi: n.midi,
            pitch_name: n.pitch.clone(),
            lyric: n.lyric.clone(),
            vowel_span_sec: vowel_spans[idx],
        })
        .collect();

    let report = verify_wav_file(wav_path, &verify_notes, &cfg)?;
    if want_json {
        println!("{}", report.to_json());
    } else if report.ok {
        println!(
            "VERIFY OK track={} notes={} mean_abs_cents={:?} peak={:.2} dBFS rms={:.2} dBFS",
            report.track,
            report.notes_checked,
            report.mean_abs_pitch_error_cents,
            report.peak_dbfs,
            report.rms_dbfs
        );
    } else {
        eprintln!(
            "VERIFY FAIL track={} issues={} peak={:.2} dBFS",
            report.track, report.issue_count, report.peak_dbfs
        );
        for iss in &report.issues {
            eprintln!("  note={:?} code={}", iss.note_index, iss.code);
        }
    }
    Ok(if report.ok { 0 } else { 1 })
}

// ============================================================================
// Pure-Rust Minimal `.npy` / `.npz` Take Loader (reuses `crate::osing` ZIP/Inflate)
// ============================================================================

struct NpyArray {
    descr: String,
    shape: Vec<usize>,
    raw: Vec<u8>,
}

fn find_header_value<'a>(hdr: &'a str, key: &str) -> Option<&'a str> {
    let patterns = [format!("'{key}'"), format!("\"{key}\"")];
    for pat in patterns {
        if let Some(pos) = hdr.find(&pat) {
            let rest = &hdr[pos + pat.len()..];
            let after_colon = rest.split_once(':')?.1.trim_start();
            return Some(after_colon);
        }
    }
    None
}

fn parse_quoted_str(s: &str) -> Result<String, String> {
    let bytes = s.as_bytes();
    let quote = *bytes
        .first()
        .ok_or_else(|| "empty value in .npy header".to_string())?;
    if quote != b'\'' && quote != b'"' {
        return Err(format!("expected quoted string in .npy header, got {s:?}"));
    }
    let rest = &s[1..];
    let end = rest
        .find(quote as char)
        .ok_or_else(|| "unterminated string in .npy header".to_string())?;
    Ok(rest[..end].to_string())
}

fn parse_npy_shape(s: &str) -> Result<Vec<usize>, String> {
    let after_open = s
        .strip_prefix('(')
        .ok_or_else(|| format!("expected '(' for .npy shape, got {s:?}"))?;
    let inside = after_open
        .split_once(')')
        .ok_or_else(|| "unterminated tuple in .npy shape".to_string())?
        .0
        .trim();
    if inside.is_empty() {
        return Ok(Vec::new());
    }
    let mut dims = Vec::new();
    for part in inside.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let d = trimmed
            .parse::<usize>()
            .map_err(|_| format!("invalid .npy shape dimension {trimmed:?}"))?;
        dims.push(d);
    }
    Ok(dims)
}

fn parse_npy(bytes: &[u8]) -> Result<NpyArray, String> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err("invalid .npy magic header".to_string());
    }
    let major = bytes[6];
    let (hdr_len, hdr_start) = match major {
        1 => {
            let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            (len, 10usize)
        }
        2 | 3 => {
            if bytes.len() < 12 {
                return Err("truncated .npy v2/v3 header".to_string());
            }
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (len, 12usize)
        }
        other => return Err(format!("unsupported .npy format version {other}")),
    };
    let data_start = hdr_start
        .checked_add(hdr_len)
        .ok_or_else(|| ".npy header length overflow".to_string())?;
    if data_start > bytes.len() {
        return Err("truncated .npy header payload".to_string());
    }
    let hdr_bytes = &bytes[hdr_start..data_start];
    let hdr_str = std::str::from_utf8(hdr_bytes)
        .map_err(|e| format!("invalid UTF-8 in .npy header: {e}"))?;

    let descr_raw =
        find_header_value(hdr_str, "descr").ok_or_else(|| "missing 'descr' in .npy header".to_string())?;
    let descr = parse_quoted_str(descr_raw)?;
    let fortran_raw = find_header_value(hdr_str, "fortran_order")
        .ok_or_else(|| "missing 'fortran_order' in .npy header".to_string())?;
    let fortran_order = fortran_raw.starts_with("True");
    let shape_raw =
        find_header_value(hdr_str, "shape").ok_or_else(|| "missing 'shape' in .npy header".to_string())?;
    let shape = parse_npy_shape(shape_raw)?;
    if fortran_order && shape.len() > 1 {
        return Err("fortran_order=True multi-dimensional .npy arrays are unsupported".to_string());
    }
    let elem_count = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| ".npy element count overflow".to_string())?;
    let elem_size = match descr.as_str() {
        "<f4" | "f4" | "=f4" | "<i4" | "i4" | "=i4" | "<u4" | "u4" | "=u4" => 4usize,
        "<f8" | "f8" | "=f8" | "<i8" | "i8" | "=i8" | "<u8" | "u8" | "=u8" => 8usize,
        "<i2" | "i2" | "=i2" | "<u2" | "u2" | "=u2" => 2usize,
        "<i1" | "i1" | "|i1" | "<u1" | "u1" | "|u1" => 1usize,
        other => return Err(format!("unsupported .npy dtype {other:?}")),
    };
    let need_bytes = elem_count
        .checked_mul(elem_size)
        .ok_or_else(|| ".npy data byte count overflow".to_string())?;
    let payload = &bytes[data_start..];
    if payload.len() < need_bytes {
        return Err(format!(
            "truncated .npy data: need {need_bytes} bytes, got {}",
            payload.len()
        ));
    }
    Ok(NpyArray {
        descr,
        shape,
        raw: payload[..need_bytes].to_vec(),
    })
}

fn npy_to_f64_vec(arr: &NpyArray) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    match arr.descr.as_str() {
        "<f4" | "f4" | "=f4" => {
            for c in arr.raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64);
            }
        }
        "<f8" | "f8" | "=f8" => {
            for c in arr.raw.chunks_exact(8) {
                out.push(f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
            }
        }
        "<i2" | "i2" | "=i2" => {
            for c in arr.raw.chunks_exact(2) {
                out.push(i16::from_le_bytes([c[0], c[1]]) as f64);
            }
        }
        "<i4" | "i4" | "=i4" => {
            for c in arr.raw.chunks_exact(4) {
                out.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64);
            }
        }
        "<i8" | "i8" | "=i8" => {
            for c in arr.raw.chunks_exact(8) {
                out.push(i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f64);
            }
        }
        "<u1" | "u1" | "|u1" => {
            for &b in &arr.raw {
                out.push(b as f64);
            }
        }
        "<u2" | "u2" | "=u2" => {
            for c in arr.raw.chunks_exact(2) {
                out.push(u16::from_le_bytes([c[0], c[1]]) as f64);
            }
        }
        "<u4" | "u4" | "=u4" => {
            for c in arr.raw.chunks_exact(4) {
                out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64);
            }
        }
        "<u8" | "u8" | "=u8" => {
            for c in arr.raw.chunks_exact(8) {
                out.push(u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f64);
            }
        }
        other => return Err(format!("unsupported .npy numeric dtype {other:?}")),
    }
    Ok(out)
}

fn npy_to_i64_vec(arr: &NpyArray) -> Result<Vec<i64>, String> {
    let vals = npy_to_f64_vec(arr)?;
    vals.into_iter()
        .map(|v| {
            if v.is_finite() {
                Ok(v.round() as i64)
            } else {
                Err("non-finite integer value in .npy array".to_string())
            }
        })
        .collect()
}

struct TakeData {
    ph_ids: Vec<usize>,
    f0_hz: Vec<f32>,
    loud: Option<Vec<f32>>,
}

fn load_take(path: &Path) -> Result<TakeData, String> {
    let bytes =
        fs::read(path).map_err(|e| format!("failed to read take file {:?}: {}", path, e))?;
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ext == "json" {
        let val = json::parse_bytes(&bytes)?;
        let ph_arr = val
            .get("ph_ids")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "take.json missing 'ph_ids' array".to_string())?;
        let mut ph_ids = Vec::with_capacity(ph_arr.len());
        for v in ph_arr {
            let id = v
                .as_usize()
                .ok_or_else(|| "take.json 'ph_ids' elements must be non-negative integers".to_string())?;
            if id >= 42 {
                return Err(format!("ph_id {id} out of range 0..41"));
            }
            ph_ids.push(id);
        }
        let f0_hz: Vec<f32> = if let Some(f0_arr) = val.get("f0_hz").and_then(JsonValue::as_array) {
            f0_arr
                .iter()
                .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                .collect()
        } else if let Some(s_arr) = val.get("semis").and_then(JsonValue::as_array) {
            s_arr
                .iter()
                .map(|v| {
                    let s = v.as_f64().unwrap_or(0.0);
                    if s > 0.0 {
                        midi_to_hz_f64(s) as f32
                    } else {
                        0.0
                    }
                })
                .collect()
        } else {
            return Err("take.json requires either 'semis' or 'f0_hz'".to_string());
        };
        if f0_hz.len() != ph_ids.len() {
            return Err(format!(
                "take.json length mismatch: ph_ids={} vs f0/semis={}",
                ph_ids.len(),
                f0_hz.len()
            ));
        }
        let loud = val.get("loud").and_then(JsonValue::as_array).map(|arr| {
            arr.iter()
                .map(|v| v.as_f64().unwrap_or(1.0) as f32)
                .collect()
        });
        return Ok(TakeData {
            ph_ids,
            f0_hz,
            loud,
        });
    }

    if ext == "npy" {
        let _ = parse_npy(&bytes)?;
        return Err(
            "single .npy file lacks paired ph_ids + semis/f0_hz arrays; supply a .npz or .json take"
                .to_string(),
        );
    }

    // Default: `.npz` (ZIP archive of `.npy` arrays) reusing `osing::parse_zip` & `osing::inflate_rfc1951`
    let entries = parse_zip(&bytes).map_err(|e| format!("invalid .npz archive: {e}"))?;
    let read_npy_entry = |key: &str| -> Result<Option<NpyArray>, String> {
        let target = format!("{key}.npy");
        let Some(entry) = entries.iter().find(|e| e.name == target) else {
            return Ok(None);
        };
        let raw = match entry.method {
            ZIP_METHOD_STORED => entry.data.to_vec(),
            ZIP_METHOD_DEFLATED => inflate_rfc1951(entry.data, DEFAULT_MAX_MEMBER_BYTES)?,
            other => {
                return Err(format!(
                    "unsupported ZIP compression method {other} for '{target}' in .npz"
                ));
            }
        };
        if crc32(&raw) != entry.crc32 {
            return Err(format!("CRC-32 mismatch for '{target}' in .npz"));
        }
        if raw.len() as u64 != entry.uncomp_size {
            return Err(format!("size mismatch for '{target}' in .npz"));
        }
        Ok(Some(parse_npy(&raw)?))
    };

    let ph_arr = read_npy_entry("ph_ids")?
        .ok_or_else(|| ".npz take missing required 'ph_ids.npy'".to_string())?;
    if ph_arr.shape.len() > 2 || (ph_arr.shape.len() == 2 && ph_arr.shape[0] != 1) {
        return Err(format!("unsupported ph_ids shape {:?}", ph_arr.shape));
    }
    let ph_raw = npy_to_i64_vec(&ph_arr)?;
    let mut ph_ids = Vec::with_capacity(ph_raw.len());
    for id in ph_raw {
        if !(0..42).contains(&id) {
            return Err(format!("ph_id {id} out of range 0..41 in .npz"));
        }
        ph_ids.push(id as usize);
    }

    let f0_hz: Vec<f32> = if let Some(f0_arr) = read_npy_entry("f0_hz")? {
        npy_to_f64_vec(&f0_arr)?
            .into_iter()
            .map(|v| if v.is_finite() && v > 0.0 { v as f32 } else { 0.0 })
            .collect()
    } else if let Some(s_arr) = read_npy_entry("semis")? {
        npy_to_f64_vec(&s_arr)?
            .into_iter()
            .map(|s| {
                if s.is_finite() && s > 0.0 {
                    midi_to_hz_f64(s) as f32
                } else {
                    0.0
                }
            })
            .collect()
    } else {
        return Err(".npz take requires either 'semis.npy' or 'f0_hz.npy'".to_string());
    };
    if f0_hz.len() != ph_ids.len() {
        return Err(format!(
            ".npz length mismatch: ph_ids={} vs f0/semis={}",
            ph_ids.len(),
            f0_hz.len()
        ));
    }

    let loud = if let Some(l_arr) = read_npy_entry("loud")? {
        let vals = npy_to_f64_vec(&l_arr)?;
        if vals.len() != ph_ids.len() {
            return Err(format!(
                ".npz length mismatch: ph_ids={} vs loud={}",
                ph_ids.len(),
                vals.len()
            ));
        }
        Some(vals.into_iter().map(|v| v as f32).collect())
    } else {
        None
    };

    Ok(TakeData {
        ph_ids,
        f0_hz,
        loud,
    })
}

fn cmd_sing_take(args: &[String]) -> Result<i32, String> {
    let mut positional: Vec<&str> = Vec::new();
    let mut voice_path: Option<&str> = None;
    let mut out_wav: Option<&str> = None;
    let mut seed: u64 = 42;
    let mut wav_format = WavFormat::Pcm16;
    let mut clean_override: Option<f32> = None;
    let mut refine_steps_override: Option<usize> = None;
    let mut refine_sigma_override: Option<f32> = None;
    let mut want_json = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--voice" => {
                i += 1;
                voice_path = Some(args.get(i).ok_or("--voice requires a path")?.as_str());
            }
            "--out" => {
                i += 1;
                out_wav = Some(args.get(i).ok_or("--out requires a WAV path")?.as_str());
            }
            "--seed" => {
                i += 1;
                let v = args.get(i).ok_or("--seed requires an integer")?;
                seed = v.parse::<u64>().map_err(|_| format!("invalid --seed '{v}'"))?;
            }
            "--wav-format" | "--format" => {
                i += 1;
                let v = args.get(i).ok_or("--wav-format requires pcm16|pcm24|f32")?;
                wav_format = WavFormat::from_str_name(v)?;
            }
            "--clean-studio" => {
                i += 1;
                let v = args.get(i).ok_or("--clean-studio requires a float")?;
                clean_override = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --clean-studio '{v}'"))?
                        .clamp(0.0, 1.0),
                );
            }
            "--refine-steps" => {
                i += 1;
                let v = args.get(i).ok_or("--refine-steps requires an integer")?;
                refine_steps_override = Some(
                    v.parse::<usize>()
                        .map_err(|_| format!("invalid --refine-steps '{v}'"))?,
                );
            }
            "--refine-sigma" => {
                i += 1;
                let v = args.get(i).ok_or("--refine-sigma requires a float")?;
                refine_sigma_override = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --refine-sigma '{v}'"))?
                        .max(0.0),
                );
            }
            "--json" => want_json = true,
            other if other.starts_with("--") => return Err(format!("unknown option '{other}'")),
            pos => positional.push(pos),
        }
        i += 1;
    }

    if positional.len() != 1 {
        return Err(
            "usage: ursula sing-take <take.npz|take.npy|take.json> --voice <voice.osing> --out <out.wav> [--seed N] [--wav-format pcm16|pcm24|f32] [--json]"
                .to_string(),
        );
    }
    let take_path = Path::new(positional[0]);
    let voice_path = voice_path.ok_or("sing-take requires --voice <voice.osing>")?;
    let out_wav = out_wav.ok_or("sing-take requires --out <out.wav>")?;

    let archive = OsingArchive::open(Path::new(voice_path))?;
    let manifest = archive.read_member_json(MANIFEST_NAME)?;
    let voice_cfg = archive.read_member_json(VOICE_CONFIG_NAME)?;
    let voice_id = manifest
        .get("id")
        .and_then(JsonValue::as_str)
        .unwrap_or("unknown")
        .to_string();
    let backend = voice_cfg
        .get("backend")
        .or_else(|| manifest.get("backend"))
        .and_then(JsonValue::as_str)
        .unwrap_or("formant-dsp");

    if backend == "neural-onnx" {
        return Err(
            "backend 'neural-onnx' is not supported in zero-dependency pure-Rust ursula (no onnxruntime)"
                .to_string(),
        );
    }
    if backend != "ursula-hnm" {
        return Err(format!(
            "sing-take requires an 'ursula-hnm' voicebank (got '{backend}')"
        ));
    }

    let take = load_take(take_path)?;
    let n_frames = take.ph_ids.len();
    if n_frames == 0 {
        return Err("take contains 0 frames".to_string());
    }

    let singer_id = resolve_voice_singer_id(&voice_cfg, None)?;
    let (acoustic, vocoder, _label) = load_ursula_hnm_models(&archive, &voice_cfg, singer_id)?;
    let sr = vocoder.sample_rate() as u32;
    let hop = vocoder.hop_length();
    let frame_s = hop as f32 / sr as f32;
    let clean_studio = clean_override.unwrap_or_else(|| {
        voice_cfg
            .get("recommendedCleanStudio")
            .and_then(JsonValue::as_f64)
            .map(|v| (v as f32).clamp(0.0, 1.0))
            .unwrap_or(1.0)
    });
    let refine_steps = refine_steps_override.unwrap_or_else(|| {
        voice_cfg
            .get("recommendedRefineSteps")
            .and_then(JsonValue::as_usize)
            .unwrap_or(0)
    });
    let refine_sigma = refine_sigma_override.unwrap_or_else(|| {
        voice_cfg
            .get("recommendedRefineSigma")
            .and_then(JsonValue::as_f64)
            .map(|v| (v as f32).max(0.0))
            .unwrap_or(0.08)
    });

    let flow = match &acoustic {
        AcousticModel::Flow2(m) => {
            let ph_dim = m.header.ph_dim;
            let singer_dim = m.header.singer_dim;
            let cond_in_dim = m.header.cond_in_dim();
            let s_off = 3 * ph_dim;
            let sc_off = 3 * ph_dim + singer_dim;
            let singer_vec = &m.singer_emb[singer_id * singer_dim..(singer_id + 1) * singer_dim];
            let mut frame_feats = vec![0.0f32; n_frames * cond_in_dim];

            let n_phonemes = m.header.n_phonemes;
            if PH_SIL >= n_phonemes {
                return Err(format!(
                    "VOXFLOW2 model has n_phonemes={} (missing PH_SIL={})",
                    n_phonemes, PH_SIL
                ));
            }
            for t in 0..n_frames {
                let prev_id = if t > 0 { take.ph_ids[t - 1] } else { PH_SIL };
                let cur_id = take.ph_ids[t];
                let next_id = if t + 1 < n_frames {
                    take.ph_ids[t + 1]
                } else {
                    PH_SIL
                };
                if prev_id >= n_phonemes || cur_id >= n_phonemes || next_id >= n_phonemes {
                    return Err(format!(
                        "take frame {} phoneme id out of range (prev={}, cur={}, next={}, n_phonemes={})",
                        t, prev_id, cur_id, next_id, n_phonemes
                    ));
                }
                let pv = &m.phoneme_emb[prev_id * ph_dim..(prev_id + 1) * ph_dim];
                let cv = &m.phoneme_emb[cur_id * ph_dim..(cur_id + 1) * ph_dim];
                let nv = &m.phoneme_emb[next_id * ph_dim..(next_id + 1) * ph_dim];
                let row = &mut frame_feats[t * cond_in_dim..(t + 1) * cond_in_dim];
                row[0..ph_dim].copy_from_slice(pv);
                row[ph_dim..2 * ph_dim].copy_from_slice(cv);
                row[2 * ph_dim..3 * ph_dim].copy_from_slice(nv);
                row[s_off..s_off + singer_dim].copy_from_slice(singer_vec);
                let f0 = take.f0_hz[t];
                let is_active = cur_id != PH_SIL && (f0 > 0.0 || cur_id == PH_BR);
                if is_active {
                    row[sc_off] = if f0 > 0.0 {
                        (f0.max(20.0) / 220.0).log2().clamp(-3.0, 3.0)
                    } else {
                        0.0
                    };
                    row[sc_off + 1] = 1.0;
                    row[sc_off + 2] = 0.5;
                    row[sc_off + 3] = (frame_s + 0.01).ln().clamp(-4.0, 2.0) / 4.0;
                    row[sc_off + 4] = 1.0;
                    row[sc_off + 9] = if n_frames > 1 {
                        t as f32 / (n_frames - 1) as f32
                    } else {
                        0.0
                    };
                }
                row[sc_off + 7] = 0.2;
                row[sc_off + 8] = 0.0;
                row[sc_off + 10] = clean_studio;
            }
            m.infer_frame_feats_frame_major(
                &frame_feats,
                &take.f0_hz,
                n_frames,
                seed,
                refine_steps,
                refine_sigma,
                None,
            )?
        }
        AcousticModel::Flow1(_) => {
            let mut score_ph: Vec<ScorePhoneme> = Vec::new();
            let mut t = 0usize;
            while t < n_frames {
                let ph_id = take.ph_ids[t];
                let f0 = take.f0_hz[t];
                let mut end = t + 1;
                while end < n_frames
                    && take.ph_ids[end] == ph_id
                    && (take.f0_hz[end] - f0).abs() < 1.0
                {
                    end += 1;
                }
                let midi = if f0 > 0.0 && !is_pause_id(ph_id) {
                    (69.0 + 12.0 * (f0 as f64 / 440.0).log2()) as f32
                } else {
                    0.0
                };
                let dur_s = (end - t) as f32 * frame_s;
                score_ph.push(ScorePhoneme {
                    ph_id,
                    midi,
                    base_dur_s: dur_s,
                    note_dur_s: dur_s,
                    stress: if is_pause_id(ph_id) { 0.0 } else { 1.0 },
                    is_phrase_end: end == n_frames,
                    note_index: 0,
                });
                t = end;
            }
            let opts = AcousticSynthOpts {
                singer_id,
                singer_blend: Vec::new(),
                seed,
                breath: 0.2,
                tension: 0.0,
                clean_studio,
                refine_steps,
                refine_sigma,
                use_duration_net: false,
            };
            acoustic.infer_score(&score_ph, &opts)?
        }
    };

    let mut wav = vocoder.vocode(&flow.mel, &flow.f0_hz, seed)?;
    if let Some(loud) = &take.loud {
        for (frame_idx, &lv) in loud.iter().enumerate() {
            let g = if lv.is_finite() { lv.clamp(0.0, 2.0) } else { 1.0 };
            let s0 = frame_idx * hop;
            let s1 = (s0 + hop).min(wav.len());
            if s0 < wav.len() {
                for s in &mut wav[s0..s1] {
                    *s *= g;
                }
            }
        }
    }
    apply_peak_safety_mono(&mut wav);
    write_wav_mono_format(out_wav, &wav, sr, wav_format)?;
    let dur_sec = round3(wav.len() as f64 / sr as f64);

    if want_json {
        let report = JsonValue::Object(vec![
            ("ok".to_string(), JsonValue::Bool(true)),
            ("voice".to_string(), JsonValue::String(voice_id)),
            ("file".to_string(), JsonValue::String(out_wav.to_string())),
            ("sample_rate".to_string(), JsonValue::Number(sr as f64)),
            (
                "wav_format".to_string(),
                JsonValue::String(wav_format.as_str().to_string()),
            ),
            ("duration_sec".to_string(), JsonValue::Number(dur_sec)),
            ("frames".to_string(), JsonValue::Number(n_frames as f64)),
        ]);
        emit_json_ok(&report);
    } else {
        println!(
            "Synthesized take ({} frames, {}) -> {} ({:.2}s @ {} Hz)",
            n_frames,
            wav_format.as_str(),
            out_wav,
            dur_sec,
            sr
        );
    }
    Ok(0)
}

// ============================================================================
// Preset Vault & Prompt-to-Sliders Helpers / Subcommands
// ============================================================================

const DEFAULT_PRESETS_REL_PATH: &str = "models/presets/ursula_presets_v1.json";

fn round4(v: f32) -> f64 {
    if v.is_finite() {
        ((v as f64) * 10_000.0).round() / 10_000.0
    } else {
        0.0
    }
}

fn resolve_presets_file(explicit: Option<&str>, flag_name: &str) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        return Ok(PathBuf::from(p));
    }
    let cwd_cand = PathBuf::from(DEFAULT_PRESETS_REL_PATH);
    if cwd_cand.is_file() {
        return Ok(cwd_cand);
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
        "could not locate default preset vault '{}' relative to cwd or executable (pass {} <path>)",
        DEFAULT_PRESETS_REL_PATH, flag_name
    ))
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

fn format_sliders_human(s: &SliderState) -> String {
    format!(
        "breath={:.3} tension={:.3} chest_weight={:.3} air={:.3} brightness={:.3} \
         formant_shift_st={:.2} vibrato_rate_hz={:.2} vibrato_depth={:.3} scoop={:.3} \
         flip={:.3} fry={:.3} double_width={:.3} gain_db={:.2} refine_steps={} \
         refine_sigma={:.3} clean_studio={:.3} mode={}",
        s.breath,
        s.tension,
        s.chest_weight,
        s.air,
        s.brightness,
        s.formant_shift_st,
        s.vibrato_rate_hz,
        s.vibrato_depth,
        s.scoop,
        s.flip,
        s.fry,
        s.double_width,
        s.gain_db,
        s.refine_steps,
        s.refine_sigma,
        s.clean_studio,
        s.mode.as_str(),
    )
}

fn preset_to_json(p: &presets::VoicePreset) -> JsonValue {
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

fn cmd_presets(args: &[String]) -> Result<i32, String> {
    let mut file_opt: Option<&str> = None;
    let mut want_json = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--file" => {
                i += 1;
                file_opt = Some(args.get(i).ok_or("--file requires a path")?.as_str());
            }
            "--json" => want_json = true,
            other => {
                return Err(format!(
                    "unknown option or argument '{other}' (usage: ursula presets [--file <path>] [--json])"
                ));
            }
        }
        i += 1;
    }

    let path = resolve_presets_file(file_opt, "--file")?;
    let vault = PresetVault::load_from_file(&path)?;

    if want_json {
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
        emit_json_ok(&report);
    } else {
        println!(
            "Ursula Preset Vault ({} v{}, {} presets) [{}]",
            vault.schema,
            vault.version,
            vault.presets.len(),
            path.display()
        );
        for p in &vault.presets {
            let preview_tag = if p.preview { " [preview]" } else { "" };
            println!(
                "  {:<28} id={:>2} ({:<18}) {:<6} {:<7} {}{}",
                p.id,
                p.voice_id,
                p.voice_slug,
                p.vocoder.as_str(),
                p.sliders.mode.as_str(),
                p.name,
                preview_tag,
            );
        }
    }
    Ok(0)
}

fn cmd_prompt_to_sliders(args: &[String]) -> Result<i32, String> {
    let mut positional: Vec<&str> = Vec::new();
    let mut preset_opt: Option<&str> = None;
    let mut file_opt: Option<&str> = None;
    let mut want_json = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" => {
                i += 1;
                preset_opt = Some(args.get(i).ok_or("--preset requires a preset id or name")?.as_str());
            }
            "--file" => {
                i += 1;
                file_opt = Some(args.get(i).ok_or("--file requires a path")?.as_str());
            }
            "--json" => want_json = true,
            other if other.starts_with("--") => return Err(format!("unknown option '{other}'")),
            pos => positional.push(pos),
        }
        i += 1;
    }

    if positional.len() != 1 {
        return Err(
            "usage: ursula prompt-to-sliders \"<prompt>\" [--preset <id>] [--file <path>] [--json]"
                .to_string(),
        );
    }
    let prompt_text = positional[0];

    let (base_sliders, preset_id_val, preset_name_val, vault_file_val) =
        if let Some(pid) = preset_opt {
            let path = resolve_presets_file(file_opt, "--file")?;
            let vault = PresetVault::load_from_file(&path)?;
            let preset = vault
                .find_by_id_or_name(pid)
                .ok_or_else(|| format!("unknown preset '{pid}' in '{}'", path.display()))?;
            (
                preset.sliders.clone(),
                JsonValue::String(preset.id.clone()),
                JsonValue::String(preset.name.clone()),
                JsonValue::String(path.display().to_string()),
            )
        } else if let Some(fp) = file_opt {
            let path = PathBuf::from(fp);
            let _vault = PresetVault::load_from_file(&path)?;
            (
                SliderState::default(),
                JsonValue::Null,
                JsonValue::Null,
                JsonValue::String(path.display().to_string()),
            )
        } else {
            (
                SliderState::default(),
                JsonValue::Null,
                JsonValue::Null,
                JsonValue::Null,
            )
        };

    let (sliders, matched_rules) = compile_prompt_to_sliders(&base_sliders, prompt_text);

    if want_json {
        let report = JsonValue::Object(vec![
            ("ok".to_string(), JsonValue::Bool(true)),
            ("prompt".to_string(), JsonValue::String(prompt_text.to_string())),
            ("preset_id".to_string(), preset_id_val),
            ("preset_name".to_string(), preset_name_val),
            ("file".to_string(), vault_file_val),
            (
                "matched_rules".to_string(),
                JsonValue::Array(matched_rules.into_iter().map(JsonValue::String).collect()),
            ),
            ("sliders".to_string(), slider_state_to_json(&sliders)),
        ]);
        emit_json_ok(&report);
    } else {
        let rules_str = if matched_rules.is_empty() {
            "(none)".to_string()
        } else {
            matched_rules.join(", ")
        };
        if let Some(pid) = preset_id_val.as_str() {
            println!("Preset: {}", pid);
        }
        println!("Prompt: {:?}", prompt_text);
        println!("Matched rules: {}", rules_str);
        println!("Sliders: {}", format_sliders_human(&sliders));
    }
    Ok(0)
}

fn cmd_clone_shell(args: &[String]) -> Result<i32, String> {
    let mut positional: Vec<&str> = Vec::new();
    let mut out_opt: Option<&str> = None;
    let mut name_opt: Option<&str> = None;
    let mut want_json = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out" | "-o" => {
                i += 1;
                out_opt = Some(args.get(i).ok_or("--out requires a file path")?.as_str());
            }
            "--name" => {
                i += 1;
                name_opt = Some(args.get(i).ok_or("--name requires a label")?.as_str());
            }
            "--json" => want_json = true,
            other if other.starts_with("--") => return Err(format!("unknown option '{other}'")),
            pos => positional.push(pos),
        }
        i += 1;
    }

    if positional.len() != 1 || out_opt.is_none() {
        return Err(
            "usage: ursula clone-shell <ref.wav> --out <out.shell> [--name <label>] [--json]"
                .to_string(),
        );
    }
    let wav_path = Path::new(positional[0]);
    let out_path = Path::new(out_opt.unwrap_or(""));

    let t0 = Instant::now();
    let shell = clone_shell_from_wav(wav_path, name_opt)?;
    shell.save_shell(out_path)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if want_json {
        let report = JsonValue::Object(vec![
            ("ok".to_string(), JsonValue::Bool(true)),
            (
                "source_wav".to_string(),
                JsonValue::String(wav_path.display().to_string()),
            ),
            (
                "out".to_string(),
                JsonValue::String(out_path.display().to_string()),
            ),
            ("elapsed_ms".to_string(), JsonValue::Number(round3(elapsed_ms))),
            ("shell".to_string(), shell.to_json()?),
        ]);
        emit_json_ok(&report);
    } else {
        let blend_desc: Vec<String> = shell
            .singer_blend
            .iter()
            .map(|&(id, w)| {
                let slug = SINGERS.get(id).copied().unwrap_or("unknown");
                format!("{slug}({id})={:.1}%", w * 100.0)
            })
            .collect();
        println!(
            "Cloned URSHELL1 '{}' -> {} ({:.2} ms)",
            shell.name,
            out_path.display(),
            elapsed_ms
        );
        println!(
            "  Source: {} Hz, {:.2}s | F0 median={:.1} Hz ({:.1}..{:.1} Hz) | tilt={:.2} dB/oct",
            shell.source_sr,
            shell.source_duration_sec,
            shell.fingerprint.f0_median_hz,
            shell.fingerprint.f0_min_hz,
            shell.fingerprint.f0_max_hz,
            shell.fingerprint.spectral_tilt_db_per_oct,
        );
        println!("  Blend:  {}", blend_desc.join(", "));
        println!("  Sliders: {}", format_sliders_human(&shell.sliders));
        println!("  SHA256: {}", shell.integrity_sha256);
    }
    Ok(0)
}

fn cmd_inspect_shell(args: &[String]) -> Result<i32, String> {
    let mut positional: Vec<&str> = Vec::new();
    let mut want_json = false;

    for a in args {
        match a.as_str() {
            "--json" => want_json = true,
            other if other.starts_with("--") => return Err(format!("unknown option '{other}'")),
            pos => positional.push(pos),
        }
    }
    if positional.len() != 1 {
        return Err("usage: ursula inspect-shell <file.shell> [--json]".to_string());
    }
    let shell_path = Path::new(positional[0]);
    let shell = load_shell(shell_path)?;

    if want_json {
        let report = JsonValue::Object(vec![
            ("ok".to_string(), JsonValue::Bool(true)),
            ("valid".to_string(), JsonValue::Bool(true)),
            (
                "file".to_string(),
                JsonValue::String(shell_path.display().to_string()),
            ),
            ("shell".to_string(), shell.to_json()?),
        ]);
        emit_json_ok(&report);
    } else {
        let blend_desc: Vec<String> = shell
            .singer_blend
            .iter()
            .map(|&(id, w)| {
                let slug = SINGERS.get(id).copied().unwrap_or("unknown");
                format!("{slug}({id})={:.1}%", w * 100.0)
            })
            .collect();
        println!(
            "VALID {} ({} / {}) — '{}'",
            shell_path.display(),
            shell.format,
            shell.schema,
            shell.name
        );
        println!(
            "  Source: {} Hz, {:.2}s | F0 median={:.1} Hz ({:.1}..{:.1} Hz) | tilt={:.2} dB/oct | ZCR={:.1} Hz",
            shell.source_sr,
            shell.source_duration_sec,
            shell.fingerprint.f0_median_hz,
            shell.fingerprint.f0_min_hz,
            shell.fingerprint.f0_max_hz,
            shell.fingerprint.spectral_tilt_db_per_oct,
            shell.fingerprint.zcr_hz,
        );
        println!("  Blend:  {}", blend_desc.join(", "));
        println!("  Sliders: {}", format_sliders_human(&shell.sliders));
        println!("  LoRA blocks: {}", shell.lora_blocks.len());
        println!("  SHA256: {} (verified)", shell.integrity_sha256);
    }
    Ok(0)
}

fn cmd_physics_sculpt(args: &[String]) -> Result<i32, String> {
    let mut positional: Vec<&str> = Vec::new();
    let mut preset_opt: Option<&str> = None;
    let mut piriform_db_opt: Option<f32> = None;
    let mut piriform_hz_opt: Option<f32> = None;
    let mut lip_air_opt: Option<f32> = None;
    let mut wav_format_opt: Option<WavFormat> = None;
    let mut want_json = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" => {
                i += 1;
                preset_opt = Some(
                    args.get(i)
                        .ok_or("--preset requires vocal_silk|operatic_ring|breathy_intimate|neutral")?
                        .as_str(),
                );
            }
            "--piriform-db" => {
                i += 1;
                let v = args.get(i).ok_or("--piriform-db requires a float value")?;
                piriform_db_opt = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --piriform-db '{v}'"))?,
                );
            }
            "--piriform-hz" => {
                i += 1;
                let v = args.get(i).ok_or("--piriform-hz requires a float value")?;
                piriform_hz_opt = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --piriform-hz '{v}'"))?,
                );
            }
            "--lip-air" => {
                i += 1;
                let v = args.get(i).ok_or("--lip-air requires a float value")?;
                lip_air_opt = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --lip-air '{v}'"))?,
                );
            }
            "--wav-format" | "--format" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--wav-format requires pcm16|pcm24|f32")?;
                wav_format_opt = Some(WavFormat::from_str_name(v)?);
            }
            "--json" => want_json = true,
            other if other.starts_with("--") => return Err(format!("unknown option '{other}'")),
            pos => positional.push(pos),
        }
        i += 1;
    }

    if positional.len() != 2 {
        return Err(
            "usage: ursula physics-sculpt <in.wav> <out.wav> [--preset vocal_silk|operatic_ring|breathy_intimate|neutral] [--piriform-db -6.0] [--piriform-hz 4650] [--lip-air 0.0] [--wav-format pcm16|pcm24|f32] [--json]"
                .to_string(),
        );
    }

    let in_path = positional[0];
    let out_path = positional[1];

    let mut params = if let Some(preset_name) = preset_opt {
        PhysicsSculptParams::from_preset(preset_name)?
    } else {
        PhysicsSculptParams::vocal_silk()
    };
    if let Some(db) = piriform_db_opt {
        params.piriform_db = db;
        params.bypass = false;
    }
    if let Some(hz) = piriform_hz_opt {
        params.piriform_hz = hz;
    }
    if let Some(air) = lip_air_opt {
        params.lip_air = air;
        params.bypass = false;
    }
    let params = params.clamped();

    let t0 = Instant::now();
    let wav = read_wav_all(in_path)?;
    let ch = wav.channels.max(1) as usize;
    let frames = wav.samples.len() / ch;
    let mut out_interleaved = wav.samples.clone();
    let mut peak_before = 0.0_f32;
    let mut peak_after = 0.0_f32;
    let mut sanitized_total = 0usize;
    let mut rms_before_acc = 0.0_f64;
    let mut rms_after_acc = 0.0_f64;

    for c in 0..ch {
        let mut ch_buf = Vec::with_capacity(frames);
        for f in 0..frames {
            ch_buf.push(out_interleaved[f * ch + c]);
        }
        let mut ch_params = params.clone();
        ch_params.seed = params
            .seed
            .wrapping_add((c as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let st = apply_physics_sculpt_with_stats(&mut ch_buf, wav.sample_rate, &ch_params);
        peak_before = peak_before.max(st.peak_before);
        peak_after = peak_after.max(st.peak_after);
        sanitized_total += st.sanitized_samples;
        rms_before_acc += (st.rms_before as f64) * (st.rms_before as f64);
        rms_after_acc += (st.rms_after as f64) * (st.rms_after as f64);
        for f in 0..frames {
            out_interleaved[f * ch + c] = ch_buf[f];
        }
    }
    let rms_before = (rms_before_acc / ch as f64).sqrt() as f32;
    let rms_after = (rms_after_acc / ch as f64).sqrt() as f32;
    let out_fmt = wav_format_opt.unwrap_or(wav.format);
    write_wav_format(out_path, &out_interleaved, wav.channels, wav.sample_rate, out_fmt)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if want_json {
        let report = JsonValue::Object(vec![
            ("ok".to_string(), JsonValue::Bool(true)),
            ("in".to_string(), JsonValue::String(in_path.to_string())),
            ("out".to_string(), JsonValue::String(out_path.to_string())),
            ("preset".to_string(), JsonValue::String(params.preset_name)),
            ("bypassed".to_string(), JsonValue::Bool(params.bypass)),
            ("sample_rate".to_string(), JsonValue::Number(wav.sample_rate as f64)),
            ("channels".to_string(), JsonValue::Number(wav.channels as f64)),
            ("frames".to_string(), JsonValue::Number(frames as f64)),
            ("wav_format".to_string(), JsonValue::String(out_fmt.as_str().to_string())),
            ("piriform_hz".to_string(), JsonValue::Number(round4(params.piriform_hz))),
            ("piriform_q".to_string(), JsonValue::Number(round4(params.piriform_q))),
            ("piriform_db".to_string(), JsonValue::Number(round4(params.piriform_db))),
            ("lip_air".to_string(), JsonValue::Number(round4(params.lip_air))),
            ("breath_floor".to_string(), JsonValue::Number(round4(params.breath_floor))),
            ("peak_before".to_string(), JsonValue::Number(round4(peak_before))),
            ("peak_after".to_string(), JsonValue::Number(round4(peak_after))),
            ("rms_before".to_string(), JsonValue::Number(round4(rms_before))),
            ("rms_after".to_string(), JsonValue::Number(round4(rms_after))),
            ("sanitized_samples".to_string(), JsonValue::Number(sanitized_total as f64)),
            ("elapsed_ms".to_string(), JsonValue::Number(round3(elapsed_ms))),
        ]);
        emit_json_ok(&report);
    } else {
        println!(
            "Physics-sculpted [{}] -> {} ({} ch, {} Hz, piriform={:.0} Hz {:.1} dB, lip_air={:.2}, peak={:.3}->{:.3}, {:.2} ms)",
            params.preset_name,
            out_path,
            wav.channels,
            wav.sample_rate,
            params.piriform_hz,
            params.piriform_db,
            params.lip_air,
            peak_before,
            peak_after,
            elapsed_ms
        );
    }
    Ok(0)
}

#[allow(clippy::too_many_arguments)]
fn resolve_cli_synth_controls(
    singer_id: usize,
    seed: u64,
    default_breath: f32,
    breath_arg: Option<f32>,
    tension_arg: Option<f32>,
    clean_arg: Option<f32>,
    refine_steps_arg: Option<usize>,
    refine_sigma_arg: Option<f32>,
    preset_opt: Option<&str>,
    presets_file_opt: Option<&str>,
    prompt_opt: Option<&str>,
    shell_opt: Option<&str>,
) -> Result<(AcousticSynthOpts, Option<SliderState>, Vec<String>), String> {
    if preset_opt.is_none() && prompt_opt.is_none() && shell_opt.is_none() {
        return Ok((
            AcousticSynthOpts {
                singer_id,
                singer_blend: Vec::new(),
                seed,
                breath: breath_arg.unwrap_or(default_breath),
                tension: tension_arg.unwrap_or(0.0),
                clean_studio: clean_arg.unwrap_or(1.0),
                refine_steps: refine_steps_arg.unwrap_or(presets::REFINE_STEPS_DEFAULT as usize),
                refine_sigma: refine_sigma_arg.unwrap_or(presets::REFINE_SIGMA_DEFAULT),
                use_duration_net: false,
            },
            None,
            Vec::new(),
        ));
    }

    let loaded_shell = if let Some(sp) = shell_opt {
        Some(load_shell(Path::new(sp))?)
    } else {
        None
    };

    let singer_blend = loaded_shell
        .as_ref()
        .map(|sh| sh.singer_blend.clone())
        .unwrap_or_default();
    let lora_blocks = loaded_shell
        .as_ref()
        .map(|sh| sh.lora_blocks.clone())
        .unwrap_or_default();

    let base_sliders = if let Some(pid) = preset_opt {
        let path = resolve_presets_file(presets_file_opt, "--presets-file")?;
        let vault = PresetVault::load_from_file(&path)?;
        let preset = vault
            .find_by_id_or_name(pid)
            .ok_or_else(|| format!("unknown preset '{pid}' in '{}'", path.display()))?;
        preset.sliders.clone()
    } else if let Some(sh) = &loaded_shell {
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

    let mut sliders = if let Some(prompt_str) = prompt_opt {
        compile_prompt_to_sliders(&base_sliders, prompt_str).0
    } else {
        base_sliders.clamped()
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

    Ok((
        AcousticSynthOpts {
            singer_id,
            singer_blend,
            seed,
            breath,
            tension,
            clean_studio,
            refine_steps,
            refine_sigma,
            use_duration_net: false,
        },
        Some(sliders),
        lora_blocks,
    ))
}

// ============================================================================
// Legacy Ursula Subcommands (Preserved Verbatim + Optional --wav-format/--preset/--prompt)
// ============================================================================

fn cmd_sing(args: &[String]) -> Result<i32, String> {
    let mut positional: Vec<&str> = Vec::new();
    let mut seed: u64 = 42;
    let mut double_track = false;
    let mut breath_arg: Option<f32> = None;
    let mut tension_arg: Option<f32> = None;
    let mut tempo_bpm: f32 = 100.0;
    let mut clean_arg: Option<f32> = None;
    let mut refine_steps_arg: Option<usize> = None;
    let mut refine_sigma_arg: Option<f32> = None;
    let mut preset_opt: Option<&str> = None;
    let mut presets_file_opt: Option<&str> = None;
    let mut prompt_opt: Option<&str> = None;
    let mut shell_opt: Option<&str> = None;
    let mut physics_opt: Option<&str> = None;
    let mut carrier_mode = VocoderCarrierMode::ModelDefault;
    let mut vocoder_flag_mask: u32 = 0;
    let mut lang_opt: Option<&str> = None;
    let mut chest_arg: Option<f32> = None;
    let mut air_arg: Option<f32> = None;
    let mut brightness_arg: Option<f32> = None;
    let mut fry_arg: Option<f32> = None;
    let mut wav_format = WavFormat::Pcm16;
    let mut phonemes_score: Option<&str> = None;
    let mut midi_file_opt: Option<&str> = None;
    let mut export_mid_opt: Option<&str> = None;
    let mut vowel_xy_opt: Option<(f32, f32)> = None;
    let mut vowel_xy_end_opt: Option<(f32, f32)> = None;
    let mut pitch_bend_opt: Option<(f32, f32)> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--seed" => {
                i += 1;
                let v = args.get(i).ok_or("--seed requires an integer value")?;
                seed = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --seed '{}'", v))?;
            }
            "--double-track" => {
                double_track = true;
            }
            "--breath" => {
                i += 1;
                let v = args.get(i).ok_or("--breath requires a float value")?;
                breath_arg = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --breath '{}'", v))?
                        .clamp(0.0, 1.0),
                );
            }
            "--tension" => {
                i += 1;
                let v = args.get(i).ok_or("--tension requires a float value")?;
                tension_arg = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --tension '{}'", v))?
                        .clamp(-1.0, 1.0),
                );
            }
            "--tempo" => {
                i += 1;
                let v = args.get(i).ok_or("--tempo requires a float value")?;
                tempo_bpm = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --tempo '{}'", v))?
                    .max(20.0);
            }
            "--clean-studio" => {
                i += 1;
                let v = args.get(i).ok_or("--clean-studio requires a float value")?;
                clean_arg = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --clean-studio '{}'", v))?
                        .clamp(0.0, 1.0),
                );
            }
            "--refine-steps" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--refine-steps requires an integer value")?;
                refine_steps_arg = Some(
                    v.parse::<usize>()
                        .map_err(|_| format!("invalid --refine-steps '{}'", v))?,
                );
            }
            "--refine-sigma" => {
                i += 1;
                let v = args.get(i).ok_or("--refine-sigma requires a float value")?;
                refine_sigma_arg = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --refine-sigma '{}'", v))?
                        .max(0.0),
                );
            }
            "--preset" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--preset requires a preset id or name")?;
                preset_opt = Some(v.as_str());
            }
            "--presets-file" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--presets-file requires a JSON path")?;
                presets_file_opt = Some(v.as_str());
            }
            "--prompt" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--prompt requires a modifier string")?;
                prompt_opt = Some(v.as_str());
            }
            "--shell" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--shell requires a .shell file path")?;
                shell_opt = Some(v.as_str());
            }
            "--physics" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--physics requires a preset name (vocal_silk|operatic_ring|breathy_intimate|neutral)")?;
                physics_opt = Some(v.as_str());
            }
            "--chest" => {
                i += 1;
                let v = args.get(i).ok_or("--chest requires a float value")?;
                chest_arg = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --chest '{}'", v))?
                        .clamp(-1.0, 1.0),
                );
            }
            "--air" => {
                i += 1;
                let v = args.get(i).ok_or("--air requires a float value")?;
                air_arg = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --air '{}'", v))?
                        .clamp(0.0, 1.0),
                );
            }
            "--brightness" => {
                i += 1;
                let v = args.get(i).ok_or("--brightness requires a float value")?;
                brightness_arg = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --brightness '{}'", v))?
                        .clamp(-1.0, 1.0),
                );
            }
            "--fry" => {
                i += 1;
                let v = args.get(i).ok_or("--fry requires a float value")?;
                fry_arg = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --fry '{}'", v))?
                        .clamp(0.0, 1.0),
                );
            }
            "--wav-format" | "--format" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--wav-format requires pcm16|pcm24|f32")?;
                wav_format = WavFormat::from_str_name(v)?;
            }
            "--phonemes-score" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--phonemes-score requires a score string")?;
                phonemes_score = Some(v.as_str());
            }
            "--carrier" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--carrier requires default|flat|lf|brass|bowed|reed")?;
                carrier_mode = VocoderCarrierMode::parse(v)?;
            }
            "--phase-mod-noise" => {
                vocoder_flag_mask |= FLAG_PHASE_MOD_NOISE;
            }
            "--lang" => {
                i += 1;
                let v = args.get(i).ok_or("--lang requires en|ja|sv")?;
                lang_opt = Some(v.as_str());
            }
            "--midi" => {
                i += 1;
                let v = args.get(i).ok_or("--midi requires a .mid file path")?;
                midi_file_opt = Some(v.as_str());
            }
            "--export-mid" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--export-mid requires an output .mid file path")?;
                export_mid_opt = Some(v.as_str());
            }
            "--vowel-xy" => {
                i += 1;
                let v = args.get(i).ok_or("--vowel-xy requires X,Y")?;
                vowel_xy_opt = Some(parse_f32_pair(v, "--vowel-xy")?);
            }
            "--vowel-xy-end" => {
                i += 1;
                let v = args.get(i).ok_or("--vowel-xy-end requires X,Y")?;
                vowel_xy_end_opt = Some(parse_f32_pair(v, "--vowel-xy-end")?);
            }
            "--pitch-bend" => {
                i += 1;
                let v = args.get(i).ok_or("--pitch-bend requires START,END cents")?;
                pitch_bend_opt = Some(parse_f32_pair(v, "--pitch-bend")?);
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown option '{}'", other));
            }
            pos => {
                positional.push(pos);
            }
        }
        i += 1;
    }

    let (flow_path, voc_path, singer_arg, out_wav, score, use_duration_net) =
        if let Some(ps_str) = phonemes_score {
            let (fp, vp, sg, ow) = match positional.len() {
                4 => (positional[0], positional[1], positional[2], positional[3]),
                6 => (positional[0], positional[1], positional[2], positional[5]),
                _ => {
                    return Err(
                        "sing with --phonemes-score expects 4 positional args (<flow> <vocoder> <singer> <out.wav>) or 6 (<flow> <vocoder> <singer> <lyrics> <midi_csv> <out.wav>)"
                            .to_string(),
                    );
                }
            };
            let sc = parse_phonemes_score(ps_str)?;
            (fp, vp, sg, ow, sc, false)
        } else if let Some(mid_path) = midi_file_opt {
            let (fp, vp, sg, lyrics_arg, ow) = match positional.len() {
                5 => (
                    positional[0],
                    positional[1],
                    positional[2],
                    positional[3],
                    positional[4],
                ),
                6 => (
                    positional[0],
                    positional[1],
                    positional[2],
                    positional[3],
                    positional[5],
                ),
                _ => {
                    return Err(
                        "sing with --midi expects 5 positional args (<flow> <vocoder> <singer> \"<lyrics>\" <out.wav>) or 6"
                            .to_string(),
                    );
                }
            };
            let summary = parse_midi_file(Path::new(mid_path))?;
            let sc = score_from_midi_and_lyrics(&summary, lyrics_arg, lang_opt)?;
            (fp, vp, sg, ow, sc, false)
        } else {
            if positional.len() != 6 {
                return Err(
                    "sing requires 6 positional arguments: <vox_flow.bin> <vox_vocoder.bin> <singer> <lyrics> <midi_csv> <out.wav>"
                        .to_string(),
                );
            }
            let sc = align_lyrics_and_midi_lang(positional[3], positional[4], tempo_bpm, lang_opt)?;
            (
                positional[0],
                positional[1],
                positional[2],
                positional[5],
                sc,
                true,
            )
        };

    if let Some(export_path) = export_mid_opt {
        let mut t_sec = 0.0f64;
        let mut mid_notes: Vec<MidiNote> = Vec::new();
        let mut last_note_index: Option<usize> = None;
        for sp in &score {
            let d = (sp.base_dur_s as f64).max(0.0);
            if sp.midi > 0.0 && !is_pause_id(sp.ph_id) {
                let m = sp.midi.round().clamp(0.0, 127.0) as u8;
                let same_note = last_note_index == Some(sp.note_index);
                if same_note {
                    if let Some(last) = mid_notes.last_mut() {
                        if last.midi == m && (t_sec - (last.start_sec + last.dur_sec)).abs() < 1e-4 {
                            last.dur_sec += d;
                        } else {
                            mid_notes.push(MidiNote {
                                start_sec: t_sec,
                                dur_sec: d,
                                midi: m,
                                velocity: 96,
                                channel: 0,
                                track: 0,
                            });
                        }
                    }
                } else {
                    mid_notes.push(MidiNote {
                        start_sec: t_sec,
                        dur_sec: d,
                        midi: m,
                        velocity: 96,
                        channel: 0,
                        track: 0,
                    });
                }
                last_note_index = Some(sp.note_index);
            } else {
                last_note_index = None;
            }
            t_sec += d;
        }
        let bytes = write_midi_bytes(&mid_notes, tempo_bpm as f64)?;
        fs::write(export_path, &bytes)
            .map_err(|e| format!("failed to write MIDI file '{}': {}", export_path, e))?;
    }

    let t0 = Instant::now();
    let singer_id = resolve_singer_id(singer_arg)?;
    let (mut opts, mut slider_dsp, lora_blocks) = resolve_cli_synth_controls(
        singer_id,
        seed,
        0.2,
        breath_arg,
        tension_arg,
        clean_arg,
        refine_steps_arg,
        refine_sigma_arg,
        preset_opt,
        presets_file_opt,
        prompt_opt,
        shell_opt,
    )?;
    if chest_arg.is_some() || air_arg.is_some() || brightness_arg.is_some() || fry_arg.is_some() {
        let mut s = slider_dsp.unwrap_or_default();
        if let Some(v) = chest_arg {
            s.chest_weight = v;
        }
        if let Some(v) = air_arg {
            s.air = v;
        }
        if let Some(v) = brightness_arg {
            s.brightness = v;
        }
        if let Some(v) = fry_arg {
            s.fry = v;
        }
        slider_dsp = Some(s.clamped());
    }
    opts.use_duration_net = use_duration_net;

    let acoustic = AcousticModel::from_file(flow_path)?;
    let mut vocoder = Vocoder::from_file(voc_path)?;
    validate_model_pair(&acoustic, &vocoder, singer_id, flow_path)?;
    if !lora_blocks.is_empty() {
        vocoder = vocoder.with_urslora1_blocks(&lora_blocks)?;
    }

    let physics_sculpt = if let Some(preset_name) = physics_opt {
        Some(PhysicsSculptParams::from_preset(preset_name)?)
    } else {
        None
    };

    let morph_opt = build_cli_morph_control(vowel_xy_opt, vowel_xy_end_opt, pitch_bend_opt);

    render_and_write_wav(
        &acoustic,
        &vocoder,
        &score,
        &opts,
        double_track,
        slider_dsp.as_ref(),
        physics_sculpt.as_ref(),
        morph_opt.as_ref(),
        carrier_mode,
        vocoder_flag_mask,
        wav_format,
        out_wav,
        t0,
    )?;
    Ok(0)
}

fn parse_f32_pair(raw: &str, flag: &str) -> Result<(f32, f32), String> {
    let mut parts = raw.split(',');
    let a = parts
        .next()
        .ok_or_else(|| format!("{flag} requires 'A,B' (got '{raw}')"))?
        .trim()
        .parse::<f32>()
        .map_err(|_| format!("invalid first float in {flag} '{raw}'"))?;
    let b = parts
        .next()
        .ok_or_else(|| format!("{flag} requires 'A,B' (got '{raw}')"))?
        .trim()
        .parse::<f32>()
        .map_err(|_| format!("invalid second float in {flag} '{raw}'"))?;
    if parts.next().is_some() || !a.is_finite() || !b.is_finite() {
        return Err(format!("invalid {flag} pair '{raw}'"));
    }
    Ok((a, b))
}

fn build_cli_morph_control(
    vowel_xy: Option<(f32, f32)>,
    vowel_xy_end: Option<(f32, f32)>,
    pitch_bend: Option<(f32, f32)>,
) -> Option<MorphControl> {
    if vowel_xy.is_none() && vowel_xy_end.is_none() && pitch_bend.is_none() {
        return None;
    }
    let (pb_s, pb_e) = pitch_bend.unwrap_or((0.0, 0.0));
    Some(MorphControl {
        singer_blend_end: Vec::new(),
        vowel_xy: vowel_xy.map(|(x, y)| (x.clamp(0.0, 1.0), y.clamp(0.0, 1.0))),
        vowel_xy_end: vowel_xy_end.map(|(x, y)| (x.clamp(0.0, 1.0), y.clamp(0.0, 1.0))),
        vowel_xy_mix: 1.0,
        pitch_bend_start_cents: pb_s.clamp(-1200.0, 1200.0),
        pitch_bend_end_cents: pb_e.clamp(-1200.0, 1200.0),
    })
}

fn cmd_play_note(args: &[String]) -> Result<i32, String> {
    let mut positional: Vec<&str> = Vec::new();
    let mut seed: u64 = 42;
    let mut double_track = false;
    let mut breath_arg: Option<f32> = None;
    let mut tension_arg: Option<f32> = None;
    let mut clean_arg: Option<f32> = None;
    let mut refine_steps_arg: Option<usize> = None;
    let mut refine_sigma_arg: Option<f32> = None;
    let mut preset_opt: Option<&str> = None;
    let mut presets_file_opt: Option<&str> = None;
    let mut prompt_opt: Option<&str> = None;
    let mut shell_opt: Option<&str> = None;
    let mut physics_opt: Option<&str> = None;
    let mut carrier_mode = VocoderCarrierMode::ModelDefault;
    let mut vocoder_flag_mask: u32 = 0;
    let mut vowel_xy_opt: Option<(f32, f32)> = None;
    let mut vowel_xy_end_opt: Option<(f32, f32)> = None;
    let mut pitch_bend_opt: Option<(f32, f32)> = None;
    let mut chest_arg: Option<f32> = None;
    let mut air_arg: Option<f32> = None;
    let mut brightness_arg: Option<f32> = None;
    let mut fry_arg: Option<f32> = None;
    let mut wav_format = WavFormat::Pcm16;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--seed" => {
                i += 1;
                let v = args.get(i).ok_or("--seed requires an integer value")?;
                seed = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --seed '{}'", v))?;
            }
            "--double-track" => {
                double_track = true;
            }
            "--breath" => {
                i += 1;
                let v = args.get(i).ok_or("--breath requires a float value")?;
                breath_arg = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --breath '{}'", v))?
                        .clamp(0.0, 1.0),
                );
            }
            "--tension" => {
                i += 1;
                let v = args.get(i).ok_or("--tension requires a float value")?;
                tension_arg = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --tension '{}'", v))?
                        .clamp(-1.0, 1.0),
                );
            }
            "--clean-studio" => {
                i += 1;
                let v = args.get(i).ok_or("--clean-studio requires a float value")?;
                clean_arg = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --clean-studio '{}'", v))?
                        .clamp(0.0, 1.0),
                );
            }
            "--refine-steps" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--refine-steps requires an integer value")?;
                refine_steps_arg = Some(
                    v.parse::<usize>()
                        .map_err(|_| format!("invalid --refine-steps '{}'", v))?,
                );
            }
            "--refine-sigma" => {
                i += 1;
                let v = args.get(i).ok_or("--refine-sigma requires a float value")?;
                refine_sigma_arg = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --refine-sigma '{}'", v))?
                        .max(0.0),
                );
            }
            "--preset" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--preset requires a preset id or name")?;
                preset_opt = Some(v.as_str());
            }
            "--presets-file" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--presets-file requires a JSON path")?;
                presets_file_opt = Some(v.as_str());
            }
            "--prompt" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--prompt requires a modifier string")?;
                prompt_opt = Some(v.as_str());
            }
            "--shell" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--shell requires a .shell file path")?;
                shell_opt = Some(v.as_str());
            }
            "--physics" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--physics requires a preset name (vocal_silk|operatic_ring|breathy_intimate|neutral)")?;
                physics_opt = Some(v.as_str());
            }
            "--chest" => {
                i += 1;
                let v = args.get(i).ok_or("--chest requires a float value")?;
                chest_arg = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --chest '{}'", v))?
                        .clamp(-1.0, 1.0),
                );
            }
            "--air" => {
                i += 1;
                let v = args.get(i).ok_or("--air requires a float value")?;
                air_arg = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --air '{}'", v))?
                        .clamp(0.0, 1.0),
                );
            }
            "--brightness" => {
                i += 1;
                let v = args.get(i).ok_or("--brightness requires a float value")?;
                brightness_arg = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --brightness '{}'", v))?
                        .clamp(-1.0, 1.0),
                );
            }
            "--fry" => {
                i += 1;
                let v = args.get(i).ok_or("--fry requires a float value")?;
                fry_arg = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --fry '{}'", v))?
                        .clamp(0.0, 1.0),
                );
            }
            "--wav-format" | "--format" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--wav-format requires pcm16|pcm24|f32")?;
                wav_format = WavFormat::from_str_name(v)?;
            }
            "--carrier" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--carrier requires default|flat|lf|brass|bowed|reed")?;
                carrier_mode = VocoderCarrierMode::parse(v)?;
            }
            "--phase-mod-noise" => {
                vocoder_flag_mask |= FLAG_PHASE_MOD_NOISE;
            }
            "--vowel-xy" => {
                i += 1;
                let v = args.get(i).ok_or("--vowel-xy requires X,Y")?;
                vowel_xy_opt = Some(parse_f32_pair(v, "--vowel-xy")?);
            }
            "--vowel-xy-end" => {
                i += 1;
                let v = args.get(i).ok_or("--vowel-xy-end requires X,Y")?;
                vowel_xy_end_opt = Some(parse_f32_pair(v, "--vowel-xy-end")?);
            }
            "--pitch-bend" => {
                i += 1;
                let v = args.get(i).ok_or("--pitch-bend requires START,END cents")?;
                pitch_bend_opt = Some(parse_f32_pair(v, "--pitch-bend")?);
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown option '{}'", other));
            }
            pos => {
                positional.push(pos);
            }
        }
        i += 1;
    }

    if positional.len() != 7 {
        return Err(
            "play-note requires 7 positional arguments: <flow_model> <vocoder_model> <singer> <vowel_ph> <midi> <dur_s> <out.wav>"
                .to_string(),
        );
    }

    let flow_path = positional[0];
    let voc_path = positional[1];
    let singer_arg = positional[2];
    let vowel_ph = positional[3];
    let midi: f32 = positional[4]
        .parse()
        .map_err(|_| format!("invalid MIDI pitch '{}'", positional[4]))?;
    let dur_s: f32 = positional[5]
        .parse()
        .map_err(|_| format!("invalid duration '{}'", positional[5]))?;
    let out_wav = positional[6];

    let t0 = Instant::now();
    let singer_id = resolve_singer_id(singer_arg)?;
    let (opts, mut slider_dsp, lora_blocks) = resolve_cli_synth_controls(
        singer_id,
        seed,
        0.15,
        breath_arg,
        tension_arg,
        clean_arg,
        refine_steps_arg,
        refine_sigma_arg,
        preset_opt,
        presets_file_opt,
        prompt_opt,
        shell_opt,
    )?;
    if chest_arg.is_some() || air_arg.is_some() || brightness_arg.is_some() || fry_arg.is_some() {
        let mut s = slider_dsp.unwrap_or_default();
        if let Some(v) = chest_arg {
            s.chest_weight = v;
        }
        if let Some(v) = air_arg {
            s.air = v;
        }
        if let Some(v) = brightness_arg {
            s.brightness = v;
        }
        if let Some(v) = fry_arg {
            s.fry = v;
        }
        slider_dsp = Some(s.clamped());
    }

    let acoustic = AcousticModel::from_file(flow_path)?;
    let mut vocoder = Vocoder::from_file(voc_path)?;
    validate_model_pair(&acoustic, &vocoder, singer_id, flow_path)?;
    if !lora_blocks.is_empty() {
        vocoder = vocoder.with_urslora1_blocks(&lora_blocks)?;
    }

    let score = build_play_note_score(vowel_ph, midi, dur_s)?;

    let physics_sculpt = if let Some(preset_name) = physics_opt {
        Some(PhysicsSculptParams::from_preset(preset_name)?)
    } else {
        None
    };

    let morph_opt = build_cli_morph_control(vowel_xy_opt, vowel_xy_end_opt, pitch_bend_opt);

    render_and_write_wav(
        &acoustic,
        &vocoder,
        &score,
        &opts,
        double_track,
        slider_dsp.as_ref(),
        physics_sculpt.as_ref(),
        morph_opt.as_ref(),
        carrier_mode,
        vocoder_flag_mask,
        wav_format,
        out_wav,
        t0,
    )?;
    Ok(0)
}

fn cmd_svc(args: &[String]) -> Result<i32, String> {
    let mut positional: Vec<&str> = Vec::new();
    let mut opts = SvcOptions::default();
    let mut wav_format = WavFormat::Pcm16;
    let mut json_out = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--pitch-shift" => {
                i += 1;
                let v = args.get(i).ok_or("--pitch-shift requires semitones")?;
                opts.pitch_shift_st = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --pitch-shift '{v}'"))?;
            }
            "--formant-shift" => {
                i += 1;
                let v = args.get(i).ok_or("--formant-shift requires semitones")?;
                opts.formant_shift_st = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --formant-shift '{v}'"))?;
            }
            "--carrier" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--carrier requires default|flat|lf|brass|bowed|reed")?;
                opts.carrier_mode = VocoderCarrierMode::parse(v)?;
            }
            "--phase-mod-noise" => {
                opts.phase_mod_noise = true;
            }
            "--physics" => {
                i += 1;
                opts.physics_preset = Some(
                    args.get(i)
                        .ok_or("--physics requires a preset name")?
                        .clone(),
                );
            }
            "--shell" => {
                i += 1;
                opts.shell_path = Some(
                    args.get(i)
                        .ok_or("--shell requires a .shell path")?
                        .clone(),
                );
            }
            "--prompt" => {
                i += 1;
                opts.prompt = Some(
                    args.get(i)
                        .ok_or("--prompt requires a modifier string")?
                        .clone(),
                );
            }
            "--seed" => {
                i += 1;
                let v = args.get(i).ok_or("--seed requires an integer")?;
                opts.seed = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --seed '{v}'"))?;
            }
            "--wav-format" | "--format" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--wav-format requires pcm16|pcm24|f32")?;
                wav_format = WavFormat::from_str_name(v)?;
            }
            "--json" => {
                json_out = true;
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown option '{other}' for svc"));
            }
            pos => positional.push(pos),
        }
        i += 1;
    }

    if positional.len() != 3 {
        return Err(
            "svc requires 3 positional arguments: <in.wav> <vox_vocoder.bin> <out.wav>".to_string(),
        );
    }
    let in_wav = positional[0];
    let voc_path = positional[1];
    let out_wav = positional[2];

    let wav_in = read_wav_all(in_wav)?;
    let mono_in: Vec<f32> = if wav_in.channels <= 1 {
        wav_in.samples
    } else {
        let ch = wav_in.channels as usize;
        let frames = wav_in.samples.len() / ch;
        let mut m = Vec::with_capacity(frames);
        for f in 0..frames {
            let mut acc = 0.0f32;
            for c in 0..ch {
                acc += wav_in.samples[f * ch + c];
            }
            m.push(acc / ch as f32);
        }
        m
    };

    let voc_bytes = fs::read(voc_path)
        .map_err(|e| format!("failed to read vocoder '{}': {}", voc_path, e))?;
    let vocoder = VoxVocosModel::from_bytes(&voc_bytes)?;
    let res = convert_audio_svc(&mono_in, wav_in.sample_rate, &vocoder, &opts)?;
    write_wav_mono_format(out_wav, &res.samples, res.sample_rate, wav_format)?;
    let dur_s = res.samples.len() as f64 / res.sample_rate.max(1) as f64;
    if json_out {
        let q_json = ursula_engine::verify::verify_pcm_to_json(&res.samples, res.sample_rate, 1)?;
        let q_val = json::parse(&q_json)?;
        emit_json_ok(&JsonValue::Object(vec![
            ("ok".to_string(), JsonValue::Bool(true)),
            ("out_wav".to_string(), JsonValue::String(out_wav.to_string())),
            ("sample_rate".to_string(), JsonValue::Number(res.sample_rate as f64)),
            ("n_frames".to_string(), JsonValue::Number(res.n_frames as f64)),
            ("duration_sec".to_string(), JsonValue::Number(round3(dur_s))),
            ("median_src_f0_hz".to_string(), JsonValue::Number(round3(res.median_src_f0_hz as f64))),
            ("median_dst_f0_hz".to_string(), JsonValue::Number(round3(res.median_dst_f0_hz as f64))),
            ("elapsed_ms".to_string(), JsonValue::Number(round3(res.elapsed_ms))),
            ("carrier".to_string(), JsonValue::String(opts.carrier_mode.as_str().to_string())),
            ("quality".to_string(), q_val),
        ]));
    } else {
        println!(
            "SVC converted {} -> {} ({:.2}s @ {} Hz, {} frames, F0 {:.1} -> {:.1} Hz, carrier={}, {:.1} ms, RTF={:.3}x)",
            in_wav,
            out_wav,
            dur_s,
            res.sample_rate,
            res.n_frames,
            res.median_src_f0_hz,
            res.median_dst_f0_hz,
            opts.carrier_mode.as_str(),
            res.elapsed_ms,
            (res.elapsed_ms / 1000.0) / dur_s.max(1e-6),
        );
    }
    Ok(0)
}

fn cmd_midi_inspect(args: &[String]) -> Result<i32, String> {
    let mut mid_path: Option<&str> = None;
    let mut json_out = false;
    for a in args {
        if a == "--json" {
            json_out = true;
        } else if a.starts_with("--") {
            return Err(format!("unknown option '{a}' for midi-inspect"));
        } else if mid_path.is_none() {
            mid_path = Some(a.as_str());
        } else {
            return Err(format!("unexpected argument '{a}' for midi-inspect"));
        }
    }
    let path = mid_path.ok_or("midi-inspect requires <song.mid>")?;
    let summary = parse_midi_file(Path::new(path))?;
    if json_out {
        println!("{}", summary_to_json(&summary));
    } else {
        println!(
            "MIDI SMF format={} tracks={} tpq={} tempo={:.2} BPM notes={} duration={:.3}s",
            summary.format,
            summary.track_count,
            summary.ticks_per_quarter,
            summary.tempo_bpm,
            summary.notes.len(),
            summary.duration_sec
        );
    }
    Ok(0)
}

fn cmd_bench(args: &[String]) -> Result<i32, String> {
    let mut flow_path: Option<String> = None;
    let mut vocoder_path: Option<String> = None;
    let mut cfg = BenchConfig::default();
    let mut json_out = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--flow" => {
                i += 1;
                flow_path = Some(args.get(i).ok_or("--flow requires a path")?.clone());
            }
            "--vocoder" => {
                i += 1;
                vocoder_path = Some(args.get(i).ok_or("--vocoder requires a path")?.clone());
            }
            "--iters" => {
                i += 1;
                let v = args.get(i).ok_or("--iters requires an integer")?;
                cfg.iters = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --iters '{v}'"))?;
            }
            "--warmup" => {
                i += 1;
                let v = args.get(i).ok_or("--warmup requires an integer")?;
                cfg.warmup = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --warmup '{v}'"))?;
            }
            "--dur" => {
                i += 1;
                let v = args.get(i).ok_or("--dur requires a float seconds value")?;
                cfg.note_dur_sec = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --dur '{v}'"))?;
            }
            "--refine-steps" => {
                i += 1;
                let v = args.get(i).ok_or("--refine-steps requires an integer")?;
                cfg.refine_steps = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --refine-steps '{v}'"))?;
            }
            "--double-track" => {
                cfg.double_track = true;
            }
            "--phrase" | "--sing" => {
                cfg.phrase_mode = true;
            }
            "--physics" => {
                i += 1;
                cfg.physics_preset = args
                    .get(i)
                    .ok_or("--physics requires a preset name")?
                    .clone();
            }
            "--json" => {
                json_out = true;
            }
            other => return Err(format!("unknown option '{other}' for bench")),
        }
        i += 1;
    }

    let fp = flow_path.unwrap_or_else(|| {
        for cand in [
            "models/ursula_flow2_reflow_gold.bin",
            "models/ursula_flow2_synthv_99.bin",
            "models/ursula_flow2_synthv_mf.bin",
            "models/ursula_flow2_29.bin",
        ] {
            if std::path::Path::new(cand).is_file() {
                return cand.to_string();
            }
        }
        "models/ursula_flow2_29.bin".to_string()
    });
    let vp = vocoder_path.unwrap_or_else(|| {
        for cand in [
            "models/ursula_voxvoc03_80_clean_gan_48k.bin",
            "models/ursula_vocos_synthv_99_48k.bin",
            "models/ursula_vocos_v2_48k.bin",
            "models/ursula_vocos_48k.bin",
        ] {
            if std::path::Path::new(cand).is_file() {
                return cand.to_string();
            }
        }
        "models/ursula_vocos_v2_48k.bin".to_string()
    });
    let report = run_bench_from_paths(&fp, &vp, &cfg)?;
    if json_out {
        println!("{}", report.to_json());
    } else {
        println!("{}", report.to_human_table());
    }
    Ok(0)
}

fn cmd_verify_flow2(args: &[String]) -> Result<i32, String> {
    if args.len() < 7 {
        return Err(
            "verify-flow2 requires 7 positional arguments: <vox_flow2.bin> <frame_feats_f32.bin> <score_f0_f32.bin> <x0_f32.bin> <n_frames> <out_mel_f32.bin> <out_pros_f32.bin>"
                .to_string(),
        );
    }

    let flow2_path = &args[0];
    let feats_path = &args[1];
    let f0_path = &args[2];
    let x0_path = &args[3];
    let n_frames: usize = args[4]
        .parse()
        .map_err(|_| format!("invalid n_frames '{}'", args[4]))?;
    let out_mel_path = &args[5];
    let out_pros_path = &args[6];

    let mut refine_steps: usize = 8;
    let mut refine_sigma: f32 = 0.08;
    let mut seed: u64 = 42;
    let mut frame_major = false;

    let mut i = 7usize;
    while i < args.len() {
        match args[i].as_str() {
            "--refine-steps" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--refine-steps requires an integer value")?;
                refine_steps = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --refine-steps '{}'", v))?;
            }
            "--refine-sigma" => {
                i += 1;
                let v = args.get(i).ok_or("--refine-sigma requires a float value")?;
                refine_sigma = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --refine-sigma '{}'", v))?
                    .max(0.0);
            }
            "--seed" => {
                i += 1;
                let v = args.get(i).ok_or("--seed requires an integer value")?;
                seed = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --seed '{}'", v))?;
            }
            "--frame-major" => {
                frame_major = true;
            }
            other => return Err(format!("unknown option '{}'", other)),
        }
        i += 1;
    }

    let t0 = Instant::now();
    let model = VoxFlow2Model::from_file(flow2_path)?;
    let cond_in_dim = model.header.cond_in_dim();
    let n_mels = model.header.n_mels;

    let feats_bytes = fs::read(feats_path)
        .map_err(|e| format!("failed to read frame_feats file '{}': {}", feats_path, e))?;
    let mut fc = 0usize;
    let raw_feats = read_f32_vec(&feats_bytes, &mut fc, cond_in_dim * n_frames)?;
    let frame_feats = if frame_major {
        transpose_frame_to_channel(&raw_feats, n_frames, cond_in_dim)
    } else {
        raw_feats
    };

    let f0_bytes = fs::read(f0_path)
        .map_err(|e| format!("failed to read score_f0 file '{}': {}", f0_path, e))?;
    let mut f0c = 0usize;
    let score_f0 = read_f32_vec(&f0_bytes, &mut f0c, n_frames)?;

    let x0_vec = if x0_path == "none" || x0_path == "-" {
        None
    } else {
        let x0_bytes = fs::read(x0_path)
            .map_err(|e| format!("failed to read x0 file '{}': {}", x0_path, e))?;
        let mut xc = 0usize;
        Some(read_f32_vec(&x0_bytes, &mut xc, n_mels * n_frames)?)
    };

    let out = model.infer_frame_feats(
        &frame_feats,
        &score_f0,
        n_frames,
        seed,
        refine_steps,
        refine_sigma,
        x0_vec.as_deref(),
    )?;

    let mut mel_bytes = Vec::with_capacity(out.mel.len() * 4);
    write_f32_slice(&mut mel_bytes, &out.mel);
    fs::write(out_mel_path, &mel_bytes)
        .map_err(|e| format!("failed to write '{}': {}", out_mel_path, e))?;

    let mut pros_bytes = Vec::with_capacity(out.prosody.len() * 4);
    write_f32_slice(&mut pros_bytes, &out.prosody);
    fs::write(out_pros_path, &pros_bytes)
        .map_err(|e| format!("failed to write '{}': {}", out_pros_path, e))?;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Verified VOXFLOW2 ({} frames, refine_steps={}, {:.1} ms) -> mel: {} ({} f32), pros: {} ({} f32)",
        n_frames,
        refine_steps,
        elapsed_ms,
        out_mel_path,
        out.mel.len(),
        out_pros_path,
        out.prosody.len()
    );
    Ok(0)
}

fn cmd_vocode_npy(args: &[String]) -> Result<i32, String> {
    if args.len() < 5 {
        return Err(
            "vocode-npy requires 5 positional arguments: <vox_nsf.bin> <mel_f32.bin> <f0_f32.bin> <n_frames> <out.wav>"
                .to_string(),
        );
    }

    let nsf_path = &args[0];
    let mel_path = &args[1];
    let f0_path = &args[2];
    let n_frames: usize = args[3]
        .parse()
        .map_err(|_| format!("invalid n_frames '{}'", args[3]))?;
    let out_wav = &args[4];

    let mut seed: u64 = 12345;
    let mut i = 5usize;
    while i < args.len() {
        match args[i].as_str() {
            "--seed" => {
                i += 1;
                let v = args.get(i).ok_or("--seed requires an integer value")?;
                seed = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --seed '{}'", v))?;
            }
            other => return Err(format!("unknown option '{}'", other)),
        }
        i += 1;
    }

    let t0 = Instant::now();
    let nsf = VoxNsfModel::from_file(nsf_path)?;

    let mel_bytes = fs::read(mel_path)
        .map_err(|e| format!("failed to read mel file '{}': {}", mel_path, e))?;
    let f0_bytes = fs::read(f0_path)
        .map_err(|e| format!("failed to read f0 file '{}': {}", f0_path, e))?;

    let mut m_cur = 0usize;
    let mel = read_f32_vec(&mel_bytes, &mut m_cur, nsf.header.n_mels * n_frames)?;
    let mut f_cur = 0usize;
    let f0 = read_f32_vec(&f0_bytes, &mut f_cur, n_frames)?;

    let wav = nsf.vocode(&mel, &f0, seed)?;
    let sr = nsf.header.sample_rate as u32;
    write_wav_mono(out_wav, &wav, sr)?;

    let dur_s = (wav.len() as f64) / (sr as f64);
    let elapsed = t0.elapsed().as_secs_f64();
    println!(
        "Vocoded {} frames -> {} ({:.2}s @ {} Hz, {} samples, RTF={:.3}x)",
        n_frames,
        out_wav,
        dur_s,
        sr,
        wav.len(),
        elapsed / dur_s.max(1e-6)
    );
    Ok(0)
}

fn cmd_vocode_vocos(args: &[String]) -> Result<i32, String> {
    if args.len() < 5 {
        return Err(
            "vocode-vocos requires 5 positional arguments: <vox_vocos.bin> <mel_f32.bin> <f0_f32.bin> <n_frames> <out.wav>"
                .to_string(),
        );
    }

    let vocos_path = &args[0];
    let mel_path = &args[1];
    let f0_path = &args[2];
    let n_frames: usize = args[3]
        .parse()
        .map_err(|_| format!("invalid n_frames '{}'", args[3]))?;
    let out_wav = &args[4];

    let mut seed: u64 = 12345;
    let mut noise_path: Option<&str> = None;
    let mut i = 5usize;
    while i < args.len() {
        match args[i].as_str() {
            "--seed" => {
                i += 1;
                let v = args.get(i).ok_or("--seed requires an integer value")?;
                seed = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --seed '{}'", v))?;
            }
            "--noise-f32" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--noise-f32 requires a file path argument")?;
                noise_path = Some(v.as_str());
            }
            other => return Err(format!("unknown option '{}'", other)),
        }
        i += 1;
    }

    let t0 = Instant::now();
    let vocos = VoxVocosModel::from_file(vocos_path)?;

    let mel_bytes = fs::read(mel_path)
        .map_err(|e| format!("failed to read mel file '{}': {}", mel_path, e))?;
    let f0_bytes = fs::read(f0_path)
        .map_err(|e| format!("failed to read f0 file '{}': {}", f0_path, e))?;

    let mut m_cur = 0usize;
    let mel = read_f32_vec(&mel_bytes, &mut m_cur, vocos.header.n_mels * n_frames)?;
    let mut f_cur = 0usize;
    let f0 = read_f32_vec(&f0_bytes, &mut f_cur, n_frames)?;

    let noise_vec = if let Some(np) = noise_path {
        let noise_bytes =
            fs::read(np).map_err(|e| format!("failed to read noise file '{}': {}", np, e))?;
        let mut n_cur = 0usize;
        Some(read_f32_vec(
            &noise_bytes,
            &mut n_cur,
            n_frames * vocos.header.hop_length,
        )?)
    } else {
        None
    };

    let wav = vocos.vocode_with_noise(&mel, &f0, noise_vec.as_deref(), seed)?;
    let sr = vocos.header.sample_rate as u32;
    write_wav_mono(out_wav, &wav, sr)?;

    let dur_s = (wav.len() as f64) / (sr as f64);
    let elapsed = t0.elapsed().as_secs_f64();
    let voc_tag = if vocos.header.is_v2() {
        "VOXVOC02"
    } else {
        "VOXVOC01"
    };
    println!(
        "Vocoded {} frames [{}] -> {} ({:.2}s @ {} Hz, {} samples, RTF={:.3}x)",
        n_frames,
        voc_tag,
        out_wav,
        dur_s,
        sr,
        wav.len(),
        elapsed / dur_s.max(1e-6)
    );
    Ok(0)
}

fn append_with_cosine_crossfade(acc: &mut Vec<f32>, seg: &[f32], max_xfade: usize) {
    if seg.is_empty() {
        return;
    }
    if acc.is_empty() {
        acc.extend_from_slice(seg);
        return;
    }
    let xf = max_xfade.min(acc.len()).min(seg.len());
    if xf > 1 {
        let base = acc.len() - xf;
        let denom = (xf - 1) as f32;
        for i in 0..xf {
            let phase = (i as f32 / denom) * std::f32::consts::FRAC_PI_2;
            let fade_out = phase.cos();
            let fade_in = phase.sin();
            acc[base + i] = acc[base + i] * fade_out + seg[i] * fade_in;
        }
        acc.extend_from_slice(&seg[xf..]);
    } else {
        acc.extend_from_slice(seg);
    }
}

fn npc_nonverbal_type(cue: NonVerbalCue) -> NonVerbalType {
    match cue {
        NonVerbalCue::Sigh => NonVerbalType::Sigh,
        NonVerbalCue::Laugh => NonVerbalType::Laugh,
        NonVerbalCue::Gasp => NonVerbalType::Gasp,
        NonVerbalCue::Cough => NonVerbalType::Cough,
        NonVerbalCue::Pant => NonVerbalType::Pant,
        NonVerbalCue::Hum => NonVerbalType::Hum,
        NonVerbalCue::Breath => NonVerbalType::Breath,
    }
}

fn npc_nonverbal_viseme_ph(cue: NonVerbalCue) -> &'static str {
    match cue {
        NonVerbalCue::Sigh | NonVerbalCue::Breath | NonVerbalCue::Pant | NonVerbalCue::Gasp => "hh",
        NonVerbalCue::Laugh => "aa",
        NonVerbalCue::Cough => "k",
        NonVerbalCue::Hum => "m",
    }
}

fn npc_is_function_word(word: &str) -> bool {
    matches!(
        word.to_ascii_lowercase().as_str(),
        "a" | "an" | "the" | "and" | "or" | "of" | "to" | "in" | "on" | "at" | "for" | "is"
            | "are" | "was" | "were" | "be" | "my" | "your" | "his" | "her" | "our" | "their"
            | "it" | "oh" | "but" | "by" | "with" | "from" | "as"
    )
}

fn npc_words_with_phonemes(text: &str) -> Vec<(String, Vec<String>)> {
    let mut out = Vec::new();
    for raw in text.split_whitespace() {
        let clean: String = raw
            .chars()
            .filter(|c| c.is_ascii_alphabetic() || *c == '\'')
            .collect();
        if clean.is_empty() {
            continue;
        }
        let phs: Vec<String> = word_to_phonemes(&clean)
            .into_iter()
            .map(ToString::to_string)
            .collect();
        if !phs.is_empty() {
            out.push((clean, phs));
        }
    }
    out
}

fn npc_words_with_syllables(text: &str) -> Vec<Vec<(Vec<String>, bool)>> {
    let mut out = Vec::new();
    for raw in text.split_whitespace() {
        let clean: String = raw
            .chars()
            .filter(|c| c.is_ascii_alphabetic() || *c == '\'')
            .collect();
        if clean.is_empty() {
            continue;
        }
        let is_func = npc_is_function_word(&clean);
        let syls = word_to_syllables(&clean);
        if syls.is_empty() {
            continue;
        }
        let word_syls: Vec<(Vec<String>, bool)> = syls
            .into_iter()
            .enumerate()
            .map(|(i, phs)| {
                (
                    phs.into_iter().map(ToString::to_string).collect(),
                    !is_func && i == 0,
                )
            })
            .collect();
        out.push(word_syls);
    }
    out
}

fn default_base_f0_for_singer(singer_id: usize) -> f32 {
    if let Some(s) = SINGERS.get(singer_id) {
        let lo = s.to_ascii_lowercase();
        if lo.contains("natalie") || lo.contains("solaria") || lo.contains("eleanor")
            || lo.contains("mai") || lo.contains("sheena") || lo.contains("rosa")
            || lo.contains("felicia") || lo.contains("saros") || lo.contains("saki")
            || lo.contains("anri") || lo.contains("yuma")
        {
            return 225.0;
        }
    }
    145.0
}

fn cmd_npc(args: &[String]) -> Result<i32, String> {
    let mut positional = Vec::new();
    let mut seed = 42u64;
    let mut visemes_out: Option<String> = None;
    let mut dna_path: Option<String> = None;
    let mut default_mood = "tavern".to_string();
    let mut default_bpm = 96.0f32;
    let mut json_out = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--seed" => {
                i += 1;
                let v = args.get(i).ok_or("--seed requires an integer")?;
                seed = v.parse::<u64>().map_err(|_| format!("invalid --seed '{v}'"))?;
            }
            "--visemes-out" => {
                i += 1;
                visemes_out = Some(args.get(i).ok_or("--visemes-out requires a path")?.clone());
            }
            "--dna" => {
                i += 1;
                dna_path = Some(args.get(i).ok_or("--dna requires a path")?.clone());
            }
            "--mood" => {
                i += 1;
                default_mood = args.get(i).ok_or("--mood requires a name")?.clone();
            }
            "--bpm" => {
                i += 1;
                let v = args.get(i).ok_or("--bpm requires a number")?;
                default_bpm = v.parse::<f32>().map_err(|_| format!("invalid --bpm '{v}'"))?;
            }
            "--json" => json_out = true,
            other if other.starts_with("--") => {
                return Err(format!("unknown option '{other}' for npc"));
            }
            other => positional.push(other),
        }
        i += 1;
    }

    if positional.len() != 5 {
        return Err(
            "npc requires: <flow2.bin> <vocos.bin> <voice> \"<script>\" <out.wav>".to_string(),
        );
    }

    let flow_path = positional[0];
    let vocos_path = positional[1];
    let voice_arg = positional[2];
    let script = positional[3];
    let out_wav = positional[4];

    let t0 = Instant::now();

    let flow_bytes =
        fs::read(flow_path).map_err(|e| format!("failed to read flow2 model '{flow_path}': {e}"))?;
    let flow = VoxFlow2Model::from_bytes(&flow_bytes)?;
    let voc_bytes =
        fs::read(vocos_path).map_err(|e| format!("failed to read vocoder '{vocos_path}': {e}"))?;
    let vocos = VoxVocosModel::from_bytes(&voc_bytes)?;

    if flow.header.sample_rate != vocos.header.sample_rate
        || flow.header.hop_length != vocos.header.hop_length
        || flow.header.n_mels != vocos.header.n_mels
    {
        return Err(format!(
            "model mismatch: VOXFLOW2(sr={}, hop={}, mels={}) vs VOXVOC(sr={}, hop={}, mels={})",
            flow.header.sample_rate,
            flow.header.hop_length,
            flow.header.n_mels,
            vocos.header.sample_rate,
            vocos.header.hop_length,
            vocos.header.n_mels
        ));
    }

    let loaded_dna = if let Some(ref dp) = dna_path {
        let bytes =
            fs::read(dp).map_err(|e| format!("failed to read VoiceDNA file '{dp}': {e}"))?;
        Some(VoiceDNA::from_bytes(&bytes)?)
    } else {
        None
    };

    let (singer_id, base_f0_hz, phys_deltas, dna_fatigue, dna_intox) =
        if let Some(ref dna) = loaded_dna {
            // Prefer a singer inside the loaded model's SynthV core (0..8) when using a SynthV-focused model,
            // falling back to closest valid singer_id in `0..flow.header.n_singers`.
            let max_s = flow.header.n_singers.max(1);
            let preferred_synthv = dna
                .blend_ids
                .iter()
                .map(|&id| id as usize)
                .find(|&id| id < 8 && id < max_s);
            let sid = if let Some(s_id) = preferred_synthv {
                s_id
            } else if max_s >= 8 {
                let mut best = 0usize;
                let mut best_d = f32::INFINITY;
                // Canonical SynthV F0 center estimates: natalie_2, hayden_2, ritchy_2, sheena_2, mo_xu, kevin, nyl_ii, solaria
                const SYNTHV_F0: [f32; 8] = [295.0, 195.0, 175.0, 345.0, 325.0, 220.0, 275.0, 370.0];
                let lf0 = dna.f0_median_hz.max(65.0).ln();
                for (i, &af0) in SYNTHV_F0.iter().enumerate() {
                    let d = (lf0 - af0.ln()).abs();
                    if d < best_d {
                        best_d = d;
                        best = i;
                    }
                }
                best
            } else {
                (dna.closest_singer_id as usize).min(max_s - 1)
            };
            (
                sid,
                dna.f0_median_hz.clamp(75.0, 460.0),
                dna.physiology.to_slider_deltas(),
                dna.physiology.fatigue,
                dna.physiology.intoxication,
            )
        } else {
            let sid = resolve_singer_id(voice_arg)?;
            if sid >= flow.header.n_singers {
                return Err(format!(
                    "singer_id {} out of range for model (n_singers={})",
                    sid, flow.header.n_singers
                ));
            }
            (sid, default_base_f0_for_singer(sid), (0.0, 0.0, 0.0, 1.0, 0.0), 0.0, 0.0)
        };

    let (phys_breath_d, phys_tension_d, phys_fry_d, phys_pace_mul, phys_pitch_drift_st) =
        phys_deltas;
    let sr = vocos.header.sample_rate as u32;
    let xfade_samples = 120usize;

    let parsed = parse_npc_script(script, &NpcTelemetry::default());
    let mut full_pcm: Vec<f32> = Vec::new();
    let mut all_visemes: Vec<VisemeFrame> = Vec::new();

    let mut speak_segs = 0usize;
    let mut sing_segs = 0usize;
    let mut nonverbal_segs = 0usize;
    let mut pause_segs = 0usize;

    for seg in &parsed.segments {
        let seg_seed = seed.wrapping_add((seg.index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let seg_start_s = if full_pcm.is_empty() {
            0.0
        } else {
            let overlap = xfade_samples.min(full_pcm.len()) as f32;
            (full_pcm.len() as f32 - overlap).max(0.0) / sr as f32
        };

        let mut seg_pcm: Vec<f32>;
        let mut timed_spans: Vec<(f32, f32, String)> = Vec::new();

        match &seg.kind {
            NpcSegmentKind::Speak { text } => {
                speak_segs += 1;
                let words_ph = npc_words_with_phonemes(text);
                if words_ph.is_empty() {
                    continue;
                }
                let tel = seg.telemetry.clamped();
                let shifted_f0 = (base_f0_hz
                    * 2.0f32.powf((tel.pitch_shift_st + phys_pitch_drift_st) / 12.0))
                .clamp(65.0, 480.0);
                let pros_cfg = SpeechProsodyConfig {
                    base_f0_hz: shifted_f0,
                    speaking_rate: (tel.pace * phys_pace_mul).clamp(0.4, 2.2),
                    breathiness: (tel.breathiness + phys_breath_d).clamp(0.0, 1.0),
                    tension: (tel.tension + phys_tension_d).clamp(0.0, 1.0),
                    whisper: tel.whisper,
                    shout: tel.shout,
                    fatigue: tel.fatigue.max(dna_fatigue),
                    intoxication: tel.intoxication.max(dna_intox),
                    sadness: tel.sadness,
                    anger: tel.anger,
                    joy: tel.joy,
                    seed: seg_seed,
                    ..SpeechProsodyConfig::default()
                };
                let planned = plan_speech_phrase(text, &words_ph, &pros_cfg);
                let score_str = planned.to_phonemes_score();
                let score = parse_phonemes_score(&score_str)?;

                let is_whisper = tel.whisper > 0.35;
                let is_shout = tel.shout > 0.35;
                let breath = if is_whisper {
                    0.95
                } else {
                    (0.18 + tel.breathiness * 0.65 + phys_breath_d * 0.5).clamp(0.0, 1.0)
                };
                let tension = if is_shout {
                    0.85
                } else {
                    ((tel.tension - 0.5) * 1.4 + phys_tension_d).clamp(-1.0, 1.0)
                };
                let clean_studio = if is_whisper { 0.42 } else { 1.0 };

                let flow_params = Flow2Params {
                    singer_id,
                    singer_blend: Vec::new(),
                    seed: seg_seed,
                    breath,
                    tension,
                    clean_studio,
                    refine_steps: 0,
                    refine_sigma: 0.08,
                    use_duration_net: false,
                };
                let flow_out = flow.infer_score(&score, &flow_params)?;
                seg_pcm = vocos.vocode(&flow_out.mel, &flow_out.f0_hz, seg_seed)?;

                // Apply subtle acting dynamics / vocal texture shifts for whisper, shout, or DNA fry.
                if is_whisper {
                    let mut sliders = SliderState::default();
                    sliders.breath = 0.95;
                    sliders.brightness = -0.25;
                    sliders.air = 0.55;
                    let (proc_pcm, _) = apply_slider_dsp(&seg_pcm, sr, &sliders);
                    seg_pcm = proc_pcm;
                    for s in &mut seg_pcm {
                        *s *= 0.65;
                    }
                } else if is_shout {
                    let mut sliders = SliderState::default();
                    sliders.brightness = 0.35;
                    sliders.tension = 0.85;
                    let (proc_pcm, _) = apply_slider_dsp(&seg_pcm, sr, &sliders);
                    seg_pcm = proc_pcm;
                    for s in &mut seg_pcm {
                        *s = (*s * 1.25).clamp(-1.0, 1.0);
                    }
                } else if phys_fry_d.abs() > 0.05 {
                    let mut sliders = SliderState::default();
                    sliders.fry = phys_fry_d.clamp(0.0, 1.0);
                    let (proc_pcm, _) = apply_slider_dsp(&seg_pcm, sr, &sliders);
                    seg_pcm = proc_pcm;
                }

                let actual_dur = seg_pcm.len() as f32 / sr as f32;
                let planned_dur = planned.total_duration_s.max(1e-4);
                let scale = actual_dur / planned_dur;
                for (a, b, ph) in planned.to_timed_phonemes() {
                    timed_spans.push((a * scale, b * scale, ph));
                }
            }
            NpcSegmentKind::Sing { text, directive } => {
                sing_segs += 1;
                let syl_words = npc_words_with_syllables(text);
                if syl_words.is_empty() {
                    continue;
                }
                let tel = seg.telemetry.clamped();
                let shifted_f0 = (base_f0_hz
                    * 2.0f32.powf((tel.pitch_shift_st + phys_pitch_drift_st) / 12.0))
                .clamp(65.0, 480.0);
                let range = VocalRange::from_median_f0_hz(shifted_f0);
                let mood_str = directive
                    .mood
                    .map(|m| m.as_str())
                    .unwrap_or(default_mood.as_str());
                let bpm = directive.bpm.unwrap_or(default_bpm);
                let seed_key = directive.seed_key.as_deref().unwrap_or(voice_arg);
                let mel_seed = fnv1a_seed(seed_key, text) ^ seed;
                let req = MelodyRequest {
                    text,
                    mood: mood_str,
                    scale_override: directive.scale.as_deref(),
                    bpm,
                    range,
                    authored_midi: &directive.notes_midi,
                    seed: mel_seed,
                };
                let melody = compose_melody(&req, &syl_words);
                let score_str = melody.to_phonemes_score();
                let score = parse_phonemes_score(&score_str)?;

                let flow_params = Flow2Params {
                    singer_id,
                    singer_blend: Vec::new(),
                    seed: mel_seed,
                    breath: (0.20 + phys_breath_d * 0.4).clamp(0.0, 1.0),
                    tension: (0.05 + phys_tension_d * 0.5).clamp(-1.0, 1.0),
                    clean_studio: 1.0,
                    refine_steps: 0,
                    refine_sigma: 0.08,
                    use_duration_net: false,
                };
                let flow_out = flow.infer_score(&score, &flow_params)?;
                seg_pcm = vocos.vocode(&flow_out.mel, &flow_out.f0_hz, mel_seed)?;

                let actual_dur = seg_pcm.len() as f32 / sr as f32;
                let mel_dur = melody.total_duration_s().max(1e-4);
                let scale = actual_dur / mel_dur;
                let mut t_cur = 0.0f32;
                for note in &melody.notes {
                    let note_dur = note.duration_s * scale;
                    let n_ph = note.phonemes.len().max(1);
                    let ph_dur = note_dur / n_ph as f32;
                    for (pi, ph) in note.phonemes.iter().enumerate() {
                        let a = t_cur + pi as f32 * ph_dur;
                        timed_spans.push((a, a + ph_dur, ph.clone()));
                    }
                    t_cur += note_dur;
                }
            }
            NpcSegmentKind::NonVerbal { cue, intensity } => {
                nonverbal_segs += 1;
                let nv_kind = npc_nonverbal_type(*cue);
                seg_pcm = synthesize_nonverbal_pcm(nv_kind, base_f0_hz, *intensity, sr, seg_seed);
                let dur = seg_pcm.len() as f32 / sr as f32;
                timed_spans.push((0.0, dur, npc_nonverbal_viseme_ph(*cue).to_string()));
            }
            NpcSegmentKind::Pause { seconds } => {
                pause_segs += 1;
                let n = ((seconds.clamp(0.0, 10.0) * sr as f32).round() as usize).max(1);
                seg_pcm = vec![0.0f32; n];
                timed_spans.push((0.0, n as f32 / sr as f32, "sil".to_string()));
            }
        }

        let span_refs: Vec<(f32, f32, &str)> = timed_spans
            .iter()
            .map(|(a, b, p)| (*a, *b, p.as_str()))
            .collect();
        let mut frames = extract_viseme_timeline_from_pcm(&seg_pcm, sr, 0.02, &span_refs);
        for f in &mut frames {
            f.time_s += seg_start_s;
        }
        all_visemes.extend(frames);
        append_with_cosine_crossfade(&mut full_pcm, &seg_pcm, xfade_samples);
    }

    if full_pcm.is_empty() {
        return Err("NPC script produced zero audio samples".to_string());
    }
    normalize_peak_safe(&mut full_pcm, -1.0);

    if let Some(parent) = Path::new(out_wav).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir '{}': {e}", parent.display()))?;
        }
    }
    write_wav_mono_format(out_wav, &full_pcm, sr, WavFormat::Pcm16)?;

    if let Some(ref vp) = visemes_out {
        if let Some(parent) = Path::new(vp).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create dir '{}': {e}", parent.display()))?;
            }
        }
        fs::write(vp, visemes_to_json(&all_visemes))
            .map_err(|e| format!("failed to write visemes JSON '{vp}': {e}"))?;
    }

    let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let duration_s = full_pcm.len() as f64 / sr as f64;
    let rtf = (render_ms / 1000.0) / duration_s.max(1e-6);

    if json_out {
        let obj = JsonValue::Object(vec![
            ("ok".to_string(), JsonValue::Bool(true)),
            ("out_wav".to_string(), JsonValue::String(out_wav.to_string())),
            (
                "visemes_out".to_string(),
                visemes_out
                    .map(JsonValue::String)
                    .unwrap_or(JsonValue::Null),
            ),
            ("singer_id".to_string(), JsonValue::Number(singer_id as f64)),
            ("dna_used".to_string(), JsonValue::Bool(loaded_dna.is_some())),
            ("base_f0_hz".to_string(), JsonValue::Number(round3(base_f0_hz as f64))),
            ("segments".to_string(), JsonValue::Number(parsed.segments.len() as f64)),
            ("speak_segs".to_string(), JsonValue::Number(speak_segs as f64)),
            ("sing_segs".to_string(), JsonValue::Number(sing_segs as f64)),
            ("nonverbal_segs".to_string(), JsonValue::Number(nonverbal_segs as f64)),
            ("pause_segs".to_string(), JsonValue::Number(pause_segs as f64)),
            ("duration_s".to_string(), JsonValue::Number(round3(duration_s))),
            ("viseme_frames".to_string(), JsonValue::Number(all_visemes.len() as f64)),
            ("render_ms".to_string(), JsonValue::Number(round3(render_ms))),
            ("rtf".to_string(), JsonValue::Number(round3(rtf))),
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
        emit_json_ok(&obj);
    } else {
        println!(
            "NPC rendered {} (segments={} speak={} sing={} nonverbal={} dur={:.2}s visemes={} render={:.1}ms RTF={:.3}x warnings={})",
            out_wav,
            parsed.segments.len(),
            speak_segs,
            sing_segs,
            nonverbal_segs,
            duration_s,
            all_visemes.len(),
            render_ms,
            rtf,
            parsed.warnings.len(),
        );
    }
    Ok(0)
}

fn cmd_voice_dna(args: &[String]) -> Result<i32, String> {
    let mut positional = Vec::new();
    let mut name_opt: Option<String> = None;
    let mut json_out = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--name" => {
                i += 1;
                name_opt = Some(args.get(i).ok_or("--name requires a label")?.clone());
            }
            "--json" => json_out = true,
            other if other.starts_with("--") => {
                return Err(format!("unknown option '{other}' for voice-dna"));
            }
            other => positional.push(other),
        }
        i += 1;
    }

    if positional.len() != 2 {
        return Err("voice-dna requires: <in.wav> <out.dna> [--name label] [--json]".to_string());
    }
    let in_wav = positional[0];
    let out_dna = positional[1];

    let label = name_opt.unwrap_or_else(|| {
        Path::new(in_wav)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("voice")
            .to_string()
    });

    let (sr, pcm) = read_wav_mono(in_wav)?;
    let t0 = Instant::now();
    let dna = extract_voice_dna_from_pcm(&label, &pcm, sr)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let bytes = dna.to_bytes();
    let sha256 = sha256_hex(&bytes);

    if let Some(parent) = Path::new(out_dna).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir '{}': {e}", parent.display()))?;
        }
    }
    fs::write(out_dna, &bytes).map_err(|e| format!("failed to write '{out_dna}': {e}"))?;

    if json_out {
        let mut val = json::parse(&dna.to_json())?;
        val.set("ok", JsonValue::Bool(true));
        val.set("in_wav", JsonValue::String(in_wav.to_string()));
        val.set("out_dna", JsonValue::String(out_dna.to_string()));
        val.set("bytes", JsonValue::Number(bytes.len() as f64));
        val.set("ms", JsonValue::Number(round3(elapsed_ms)));
        val.set("sha256", JsonValue::String(sha256));
        emit_json_ok(&val);
    } else {
        println!(
            "VoiceDNA saved {} ({} bytes, {:.2} ms, f0_median={:.1} Hz, closest_singer_id={}, blend_ids={:?}, sha256={})",
            out_dna,
            bytes.len(),
            elapsed_ms,
            dna.f0_median_hz,
            dna.closest_singer_id,
            dna.blend_ids,
            sha256
        );
    }
    Ok(0)
}

fn cmd_causal_npc(args: &[String]) -> Result<i32, String> {
    const DEFAULT_WAVEHAX: &str = "/Users/xmacbookm5/Projects/pms-education/docs/amok/moan-vox-v15-echogram-gold/models/causal_wavehax_v15_gold.mvx1";
    const DEFAULT_MAPPER: &str = "/Users/xmacbookm5/Projects/pms-education/docs/amok/moan-vox-v15-echogram-gold/models/live_mapper_v15.mvx1";

    let mut wavehax_path = DEFAULT_WAVEHAX.to_string();
    let mut mapper_path = DEFAULT_MAPPER.to_string();
    let mut n_voices = 16usize;
    let mut n_frames = 120usize;
    let mut out_wav: Option<String> = None;
    let mut json_out = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--wavehax" => {
                i += 1;
                wavehax_path = args.get(i).ok_or("--wavehax requires a path")?.clone();
            }
            "--mapper" => {
                i += 1;
                mapper_path = args.get(i).ok_or("--mapper requires a path")?.clone();
            }
            "--voices" => {
                i += 1;
                let v = args.get(i).ok_or("--voices requires an integer")?;
                n_voices = v.parse::<usize>().map_err(|_| format!("invalid --voices '{v}'"))?;
            }
            "--frames" => {
                i += 1;
                let v = args.get(i).ok_or("--frames requires an integer")?;
                n_frames = v.parse::<usize>().map_err(|_| format!("invalid --frames '{v}'"))?;
            }
            "--out-wav" => {
                i += 1;
                out_wav = Some(args.get(i).ok_or("--out-wav requires a path")?.clone());
            }
            "--json" => json_out = true,
            other if other.starts_with("--") => {
                return Err(format!("unknown option '{other}' for causal-npc"));
            }
            other => return Err(format!("unexpected argument '{other}' for causal-npc")),
        }
        i += 1;
    }

    if n_voices == 0 || n_frames == 0 {
        return Err("--voices and --frames must be >= 1".to_string());
    }

    let (base_vocoder, base_mapper) =
        load_default_v15_paths(Path::new(&wavehax_path), Path::new(&mapper_path))?;
    let n_singers = base_mapper.config().num_singers.max(1);

    // Clone shares Arc<Weights> across all concurrent NPC voices (zero weight duplication).
    let mut voices: Vec<LiveMidiVoiceV15> = (0..n_voices)
        .map(|v| {
            let mut voice = LiveMidiVoiceV15::new(base_mapper.clone(), base_vocoder.clone());
            voice.set_singer(v % n_singers);
            let vx = -0.3 + 0.6 * ((v % 4) as f32 / 3.0);
            let vy = 0.2 + 0.6 * (((v / 4) % 4) as f32 / 3.0);
            voice.set_vowel(vx, vy);
            voice.set_expression(0.75 + 0.01 * (v as f32), 0.12, 0.10);
            let midi = (52 + (v % 16) * 2) as u8;
            voice.note_on(midi, 0.85);
            voice
        })
        .collect();

    let mut scratch = [0.0f32; CAUSAL_HOP];
    // Warmup ticks (16 x 5.0 ms).
    for _ in 0..16 {
        for v in &mut voices {
            v.process_block(std::hint::black_box(&mut scratch));
        }
    }

    // Measure single-voice CPU latency cleanly (1 core).
    let mut single_ms = Vec::with_capacity(n_frames);
    for _ in 0..n_frames {
        let t0 = Instant::now();
        voices[0].process_block(std::hint::black_box(&mut scratch));
        single_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    single_ms.sort_by(|a, b| a.total_cmp(b));
    let single_p50_ms = single_ms[n_frames / 2];
    let x_rt_single_voice = 5.0 / single_p50_ms.max(1e-9);

    // Measure N concurrent voices per 5.0 ms audio tick.
    let mut voice0_pcm: Vec<f32> = if out_wav.is_some() {
        Vec::with_capacity(n_frames * CAUSAL_HOP)
    } else {
        Vec::new()
    };
    let mut tick_ms = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        // Gentle melodic movement on voice 0 so demo WAV sounds alive.
        if out_wav.is_some() {
            if f == n_frames / 3 {
                voices[0].note_on(64, 0.88);
                voices[0].set_vowel(0.1, 0.8);
            } else if f == (2 * n_frames) / 3 {
                voices[0].note_on(67, 0.90);
                voices[0].set_vowel(-0.2, 0.5);
            }
        }
        let t0 = Instant::now();
        for (vi, v) in voices.iter_mut().enumerate() {
            v.process_block(std::hint::black_box(&mut scratch));
            if vi == 0 && out_wav.is_some() {
                voice0_pcm.extend_from_slice(&scratch);
            } else {
                std::hint::black_box(scratch[0]);
            }
        }
        tick_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    tick_ms.sort_by(|a, b| a.total_cmp(b));

    let cpu_min_ms = tick_ms[0];
    let cpu_p50_ms = tick_ms[n_frames / 2];
    let cpu_p99_ms = tick_ms[((n_frames - 1) * 99) / 100];
    let rtf_p50 = cpu_p50_ms / 5.0;
    let pct_one_core = rtf_p50 * 100.0;

    if let Some(ref ow) = out_wav {
        if let Some(parent) = Path::new(ow).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create dir '{}': {e}", parent.display()))?;
            }
        }
        normalize_peak_safe(&mut voice0_pcm, -1.0);
        write_wav_mono_format(ow, &voice0_pcm, 48_000, WavFormat::Pcm16)?;
    }

    if json_out {
        let pct_key = format!("pct_of_one_core_for_{n_voices}_voices");
        let obj = JsonValue::Object(vec![
            ("ok".to_string(), JsonValue::Bool(true)),
            ("wavehax_path".to_string(), JsonValue::String(wavehax_path)),
            ("mapper_path".to_string(), JsonValue::String(mapper_path)),
            ("voices".to_string(), JsonValue::Number(n_voices as f64)),
            ("frames".to_string(), JsonValue::Number(n_frames as f64)),
            ("frame_ms".to_string(), JsonValue::Number(5.0)),
            ("cpu_min_ms".to_string(), JsonValue::Number(round3(cpu_min_ms))),
            ("cpu_p50_ms".to_string(), JsonValue::Number(round3(cpu_p50_ms))),
            ("cpu_p99_ms".to_string(), JsonValue::Number(round3(cpu_p99_ms))),
            ("single_voice_p50_ms".to_string(), JsonValue::Number(round3(single_p50_ms))),
            ("rtf_p50".to_string(), JsonValue::Number(round3(rtf_p50))),
            ("x_rt_single_voice".to_string(), JsonValue::Number(round3(x_rt_single_voice))),
            (pct_key, JsonValue::Number(round3(pct_one_core))),
            (
                "out_wav".to_string(),
                out_wav.map(JsonValue::String).unwrap_or(JsonValue::Null),
            ),
        ]);
        emit_json_ok(&obj);
    } else {
        println!(
            "Causal-NPC ({} voices x {} frames @ 5.0ms): min={:.3}ms p50={:.3}ms p99={:.3}ms RTF_p50={:.3}x 1-voice={:.1}xRT 1-core={:.1}%{}",
            n_voices,
            n_frames,
            cpu_min_ms,
            cpu_p50_ms,
            cpu_p99_ms,
            rtf_p50,
            x_rt_single_voice,
            pct_one_core,
            out_wav
                .as_deref()
                .map(|p| format!(" wav={p}"))
                .unwrap_or_default()
        );
    }
    Ok(0)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }

    let wants_json = args.iter().any(|a| a == "--json");
    let result = match args[1].as_str() {
        "pack" => cmd_pack(&args[2..]),
        "validate" => cmd_validate(&args[2..]),
        "unpack" => cmd_unpack(&args[2..]),
        "render" => cmd_render(&args[2..]),
        "verify" => cmd_verify(&args[2..]),
        "sing-take" => cmd_sing_take(&args[2..]),
        "presets" => cmd_presets(&args[2..]),
        "prompt-to-sliders" => cmd_prompt_to_sliders(&args[2..]),
        "clone-shell" => cmd_clone_shell(&args[2..]),
        "inspect-shell" => cmd_inspect_shell(&args[2..]),
        "physics-sculpt" => cmd_physics_sculpt(&args[2..]),
        "bench" => cmd_bench(&args[2..]),
        "midi-inspect" => cmd_midi_inspect(&args[2..]),
        "svc" => cmd_svc(&args[2..]),
        "npc" => cmd_npc(&args[2..]),
        "speak" => speak::cmd_speak(&args[2..]),
        "voice-dna" => cmd_voice_dna(&args[2..]),
        "causal-npc" => cmd_causal_npc(&args[2..]),
        "mcp" | "--mcp" => run_mcp_stdio(),
        "sing" => {
            if args[2..].iter().any(|a| a == "--voice") {
                cmd_sing_take(&args[2..])
            } else {
                cmd_sing(&args[2..])
            }
        }
        "play-note" => cmd_play_note(&args[2..]),
        "verify-flow2" => cmd_verify_flow2(&args[2..]),
        "vocode-npy" => cmd_vocode_npy(&args[2..]),
        "vocode-vocos" => cmd_vocode_vocos(&args[2..]),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(0)
        }
        other => Err(format!("unknown subcommand '{}'", other)),
    };

    match result {
        Ok(code) => process::exit(code),
        Err(err) => {
            if wants_json {
                emit_json_err(&err);
            } else {
                eprintln!("error: {}", err);
            }
            process::exit(1);
        }
    }
}
