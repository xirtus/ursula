//! `vox-neural` CLI Binary — Pure-Rust Zero-Dependency 48 kHz Neural Singing Synthesizer.
//!
//! Subcommands:
//!   vox-neural sing <vox_flow.bin> <vox_vocoder.bin> <singer_name_or_id> ["<lyrics>" <midi_csv>] <out.wav>
//!       [--seed N] [--double-track] [--breath 0..1] [--tension -1..1] [--tempo BPM]
//!       [--clean-studio 0..1] [--refine-steps N] [--refine-sigma F] [--phonemes-score "<lines>"]
//!       (auto-detects `VOXFLOW2` vs `VOXFLOW1` and `VOXVOC01` vs `VOXNSF01`)
//!   vox-neural play-note <vox_flow.bin> <vox_vocoder.bin> <singer> <vowel_ph> <midi> <dur_s> <out.wav>
//!       [--breath F] [--tension F] [--seed N] [--double-track]
//!       [--clean-studio F] [--refine-steps N] [--refine-sigma F]
//!   vox-neural verify-flow2 <vox_flow2.bin> <frame_feats_f32.bin> <score_f0_f32.bin> <x0_f32.bin> <n_frames> <out_mel_f32.bin> <out_pros_f32.bin>
//!       [--refine-steps N] [--refine-sigma F] [--seed N] [--frame-major]
//!   vox-neural vocode-npy <vox_nsf.bin> <mel_f32.bin> <f0_f32.bin> <n_frames> <out.wav>
//!       [--seed N]
//!   vox-neural vocode-vocos <vox_vocos.bin> <mel_f32.bin> <f0_f32.bin> <n_frames> <out.wav>
//!       [--seed N] [--noise-f32 <noise_f32.bin>]

use std::env;
use std::fs;
use std::process;
use std::time::Instant;

use ursula_engine::f16::{read_f32_vec, write_f32_slice};
use ursula_engine::flow::{
    align_lyrics_and_midi, resolve_singer_id, FlowOutput, FlowParams, ScorePhoneme, VoxFlowModel,
    VOXFLOW1_MAGIC,
};
use ursula_engine::flow2::{
    build_play_note_score, parse_phonemes_score, transpose_frame_to_channel, Flow2Params,
    VoxFlow2Model, VOXFLOW2_MAGIC,
};
use ursula_engine::nsf::{VoxNsfModel, VOXNSF01_MAGIC};
use ursula_engine::vocos::{VoxVocosModel, VOXVOC01_MAGIC};
use ursula_engine::wav::{write_wav_mono, write_wav_stereo};

enum AcousticModel {
    Flow1(VoxFlowModel),
    Flow2(VoxFlow2Model),
}

struct AcousticSynthOpts {
    singer_id: usize,
    seed: u64,
    breath: f32,
    tension: f32,
    clean_studio: f32,
    refine_steps: usize,
    refine_sigma: f32,
    use_duration_net: bool,
}

impl AcousticModel {
    fn from_file(path: &str) -> Result<Self, String> {
        let data = fs::read(path)
            .map_err(|e| format!("failed to read acoustic model file '{}': {}", path, e))?;
        if data.len() < 8 {
            return Err(format!(
                "acoustic model file '{}' too short ({} bytes)",
                path,
                data.len()
            ));
        }
        match &data[0..8] {
            m if m == VOXFLOW2_MAGIC => Ok(Self::Flow2(VoxFlow2Model::from_bytes(&data)?)),
            m if m == VOXFLOW1_MAGIC => Ok(Self::Flow1(VoxFlowModel::from_bytes(&data)?)),
            other => Err(format!(
                "unknown acoustic model magic {:?} in '{}' (expected VOXFLOW2 or VOXFLOW1)",
                other, path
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
        opts: &AcousticSynthOpts,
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

enum Vocoder {
    Nsf(VoxNsfModel),
    Vocos(VoxVocosModel),
}

impl Vocoder {
    fn from_file(path: &str) -> Result<Self, String> {
        let data = fs::read(path)
            .map_err(|e| format!("failed to read vocoder file '{}': {}", path, e))?;
        if data.len() < 8 {
            return Err(format!(
                "vocoder file '{}' too short ({} bytes)",
                path,
                data.len()
            ));
        }
        match &data[0..8] {
            m if m == VOXVOC01_MAGIC => Ok(Self::Vocos(VoxVocosModel::from_bytes(&data)?)),
            m if m == VOXNSF01_MAGIC => Ok(Self::Nsf(VoxNsfModel::from_bytes(&data)?)),
            other => Err(format!(
                "unknown vocoder magic {:?} in '{}' (expected VOXVOC01 or VOXNSF01)",
                other, path
            )),
        }
    }

    fn tag(&self) -> &'static str {
        match self {
            Self::Nsf(_) => "VOXNSF01",
            Self::Vocos(_) => "VOXVOC01",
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
}

fn validate_model_pair(
    acoustic: &AcousticModel,
    vocoder: &Vocoder,
    singer_id: usize,
    flow_path: &str,
) -> Result<(), String> {
    if singer_id >= acoustic.n_singers() {
        return Err(format!(
            "singer_id {} out of range for model '{}' (n_singers={})",
            singer_id,
            flow_path,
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
    out_wav: &str,
    t0: Instant,
) -> Result<(), String> {
    let sr = vocoder.sample_rate() as u32;
    let flow_l = acoustic.infer_score(score, opts)?;
    let wav_l = vocoder.vocode(&flow_l.mel, &flow_l.f0_hz, opts.seed)?;

    if double_track {
        // Independent second retake with distinct seed for organic zero-chorus stereo width
        let seed_r = opts
            .seed
            .wrapping_add(1337)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let opts_r = AcousticSynthOpts {
            seed: seed_r,
            ..*opts
        };
        let flow_r = acoustic.infer_score(score, &opts_r)?;
        let wav_r = vocoder.vocode(&flow_r.mel, &flow_r.f0_hz, seed_r)?;
        write_wav_stereo(out_wav, &wav_l, &wav_r, sr)?;
        let dur_s = (wav_l.len().max(wav_r.len()) as f64) / (sr as f64);
        let elapsed = t0.elapsed().as_secs_f64();
        println!(
            "Synthesized stereo double-track [{}+{}] -> {} ({:.2}s @ {} Hz, {} frames, RTF={:.3}x)",
            acoustic.tag(),
            vocoder.tag(),
            out_wav,
            dur_s,
            sr,
            flow_l.n_frames,
            elapsed / dur_s.max(1e-6)
        );
    } else {
        write_wav_mono(out_wav, &wav_l, sr)?;
        let dur_s = (wav_l.len() as f64) / (sr as f64);
        let elapsed = t0.elapsed().as_secs_f64();
        println!(
            "Synthesized mono [{}+{}] -> {} ({:.2}s @ {} Hz, {} frames, RTF={:.3}x)",
            acoustic.tag(),
            vocoder.tag(),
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
        "vox-neural — Pure-Rust Zero-Dependency VOXFLOW2 / VOXFLOW1 + VOXVOC01 / VOXNSF01 48 kHz Singing Engine\n\
         \n\
         USAGE:\n\
           vox-neural sing <vox_flow.bin> <vox_vocoder.bin> <singer_name_or_id> \"<lyrics>\" <midi_csv> <out.wav> [OPTIONS]\n\
           vox-neural sing <vox_flow.bin> <vox_vocoder.bin> <singer_name_or_id> <out.wav> --phonemes-score \"<lines>\" [OPTIONS]\n\
               Auto-detects VOXFLOW2 vs VOXFLOW1 and VOXVOC01 vs VOXNSF01.\n\
               --seed N                  Deterministic PRNG seed (default: 42)\n\
               --double-track            Render stereo double-tracked takes using 2 distinct retake seeds\n\
               --breath 0..1             Breathiness control in [0, 1] (default: 0.2)\n\
               --tension -1..1           Vocal tension control in [-1, 1] (default: 0.0)\n\
               --tempo BPM               Score tempo in BPM (default: 100.0)\n\
               --clean-studio 0..1       VOXFLOW2 studio cleanliness control (default: 1.0)\n\
               --refine-steps N          VOXFLOW2 RK2 shallow-flow steps (default: 8; 0 = base_mel only)\n\
               --refine-sigma F          VOXFLOW2 shallow-flow init noise sigma (default: 0.20)\n\
               --phonemes-score \"<...>\"  Explicit phoneme score ('ph1 ph2 ... <midi> <dur_s>; ...')\n\
         \n\
           vox-neural play-note <vox_flow.bin> <vox_vocoder.bin> <singer> <vowel_ph> <midi> <dur_s> <out.wav> [OPTIONS]\n\
               Playable sustained vocal note ('aa', 'iy', 'uw', 'm', 'sh aa', 's iy', etc.).\n\
               --breath F --tension F --seed N --double-track --clean-studio F --refine-steps N --refine-sigma F\n\
         \n\
           vox-neural verify-flow2 <vox_flow2.bin> <frame_feats_f32.bin> <score_f0_f32.bin> <x0_f32.bin> <n_frames> <out_mel_f32.bin> <out_pros_f32.bin> [OPTIONS]\n\
               Deterministic PyTorch-vs-Rust VOXFLOW2 parity harness (frame_feats is [cond_in_dim, n_frames] channel-major).\n\
               --refine-steps N (default: 8) --refine-sigma F (default: 0.20) --seed N (default: 42) --frame-major\n\
         \n\
           vox-neural vocode-npy <vox_nsf.bin> <mel_f32.bin> <f0_f32.bin> <n_frames> <out.wav> [--seed N]\n\
               Vocode raw little-endian f32 mel [80, n_frames] + f0 [n_frames] via VOXNSF01 into 48 kHz WAV.\n\
         \n\
           vox-neural vocode-vocos <vox_vocos.bin> <mel_f32.bin> <f0_f32.bin> <n_frames> <out.wav> [--seed N] [--noise-f32 <noise_f32.bin>]\n\
               Vocode raw little-endian f32 mel [n_mels, n_frames] + f0 [n_frames] via VOXVOC01 into 48 kHz WAV."
    );
}

fn cmd_sing(args: &[String]) -> Result<(), String> {
    let mut positional: Vec<&str> = Vec::new();
    let mut seed: u64 = 42;
    let mut double_track = false;
    let mut breath: f32 = 0.2;
    let mut tension: f32 = 0.0;
    let mut tempo_bpm: f32 = 100.0;
    let mut clean_studio: f32 = 1.0;
    let mut refine_steps: usize = 8;
    let mut refine_sigma: f32 = 0.08;
    let mut phonemes_score: Option<&str> = None;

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
                breath = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --breath '{}'", v))?
                    .clamp(0.0, 1.0);
            }
            "--tension" => {
                i += 1;
                let v = args.get(i).ok_or("--tension requires a float value")?;
                tension = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --tension '{}'", v))?
                    .clamp(-1.0, 1.0);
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
                clean_studio = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --clean-studio '{}'", v))?
                    .clamp(0.0, 1.0);
            }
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
            "--phonemes-score" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--phonemes-score requires a score string")?;
                phonemes_score = Some(v.as_str());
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
        } else {
            if positional.len() != 6 {
                return Err(
                    "sing requires 6 positional arguments: <vox_flow.bin> <vox_vocoder.bin> <singer> <lyrics> <midi_csv> <out.wav>"
                        .to_string(),
                );
            }
            let sc = align_lyrics_and_midi(positional[3], positional[4], tempo_bpm)?;
            (
                positional[0],
                positional[1],
                positional[2],
                positional[5],
                sc,
                true,
            )
        };

    let t0 = Instant::now();
    let singer_id = resolve_singer_id(singer_arg)?;
    let acoustic = AcousticModel::from_file(flow_path)?;
    let vocoder = Vocoder::from_file(voc_path)?;
    validate_model_pair(&acoustic, &vocoder, singer_id, flow_path)?;

    let opts = AcousticSynthOpts {
        singer_id,
        seed,
        breath,
        tension,
        clean_studio,
        refine_steps,
        refine_sigma,
        use_duration_net,
    };

    render_and_write_wav(&acoustic, &vocoder, &score, &opts, double_track, out_wav, t0)
}

fn cmd_play_note(args: &[String]) -> Result<(), String> {
    let mut positional: Vec<&str> = Vec::new();
    let mut seed: u64 = 42;
    let mut double_track = false;
    let mut breath: f32 = 0.15;
    let mut tension: f32 = 0.0;
    let mut clean_studio: f32 = 1.0;
    let mut refine_steps: usize = 8;
    let mut refine_sigma: f32 = 0.08;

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
                breath = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --breath '{}'", v))?
                    .clamp(0.0, 1.0);
            }
            "--tension" => {
                i += 1;
                let v = args.get(i).ok_or("--tension requires a float value")?;
                tension = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --tension '{}'", v))?
                    .clamp(-1.0, 1.0);
            }
            "--clean-studio" => {
                i += 1;
                let v = args.get(i).ok_or("--clean-studio requires a float value")?;
                clean_studio = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --clean-studio '{}'", v))?
                    .clamp(0.0, 1.0);
            }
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
    let acoustic = AcousticModel::from_file(flow_path)?;
    let vocoder = Vocoder::from_file(voc_path)?;
    validate_model_pair(&acoustic, &vocoder, singer_id, flow_path)?;

    let score = build_play_note_score(vowel_ph, midi, dur_s)?;
    let opts = AcousticSynthOpts {
        singer_id,
        seed,
        breath,
        tension,
        clean_studio,
        refine_steps,
        refine_sigma,
        use_duration_net: false,
    };

    render_and_write_wav(&acoustic, &vocoder, &score, &opts, double_track, out_wav, t0)
}

fn cmd_verify_flow2(args: &[String]) -> Result<(), String> {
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
    Ok(())
}

fn cmd_vocode_npy(args: &[String]) -> Result<(), String> {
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
    Ok(())
}

fn cmd_vocode_vocos(args: &[String]) -> Result<(), String> {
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
    println!(
        "Vocoded {} frames [VOXVOC01] -> {} ({:.2}s @ {} Hz, {} samples, RTF={:.3}x)",
        n_frames,
        out_wav,
        dur_s,
        sr,
        wav.len(),
        elapsed / dur_s.max(1e-6)
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }

    let result = match args[1].as_str() {
        "sing" => cmd_sing(&args[2..]),
        "play-note" => cmd_play_note(&args[2..]),
        "verify-flow2" => cmd_verify_flow2(&args[2..]),
        "vocode-npy" => cmd_vocode_npy(&args[2..]),
        "vocode-vocos" => cmd_vocode_vocos(&args[2..]),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("unknown subcommand '{}'", other)),
    };

    if let Err(err) = result {
        eprintln!("error: {}", err);
        process::exit(1);
    }
}
