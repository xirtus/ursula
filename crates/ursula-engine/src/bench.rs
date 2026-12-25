//! Reproducible zero-dependency per-stage benchmark harness for Ursula (`VOXFLOW2` + `VOXVOC01`/`VOXVOC02` + physics sculpt).
//!
//! Guarantees:
//! - Zero external crates, zero `unsafe`, zero panics on untrusted inputs.
//! - Uses `std::hint::black_box` across all stage inputs and outputs to prevent dead-code elimination.
//! - Computes exact sorted-order statistics (`min`, `p50`, `p99`, `mean`) with linear quantile interpolation.
//! - Derives FLOPs directly from live model headers (`VoxFlow2Header` + `VoxVocosHeader`, 2 FLOPs per MAC).
//! - Emits strict RFC 8259 JSON via `crate::json` and crisp human-readable tables with host-vs-target caveats.

use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use crate::expression::double_track_right_seed;
use crate::flow::{align_lyrics_and_midi, PROS_DIM};
use crate::flow2::{build_play_note_score, Flow2Params, VoxFlow2Header, VoxFlow2Model};
use crate::json::{self, Value as JsonValue};
use crate::physics::{apply_physics_sculpt, PhysicsSculptParams};
use crate::vocos::{VoxVocosHeader, VoxVocosModel};

/// Configuration for [`run_bench_models`] and [`run_bench_from_paths`].
#[derive(Clone, Debug, PartialEq)]
pub struct BenchConfig {
    /// Number of timed measurement iterations (must be >= 1; default `7`).
    pub iters: usize,
    /// Number of unmeasured warmup iterations (default `2`).
    pub warmup: usize,
    /// Sustained note duration in seconds passed to [`build_play_note_score`] (default `0.65`).
    pub note_dur_sec: f32,
    /// Number of RK2 shallow-flow refinement steps (`0` = deterministic base mel; default `0`).
    pub refine_steps: u32,
    /// When `true`, synthesizes two independent stereo takes (L + R) in parallel per iteration (default `false`).
    pub double_track: bool,
    /// When `true`, benchmarks a realistic 7-word ~3.5s (~700-frame) singing phrase via
    /// [`align_lyrics_and_midi`] instead of a single sustained note, exposing `O(T²)` attention scaling (default `false`).
    pub phrase_mode: bool,
    /// Post-vocoder physical acoustics preset name (default `"operatic_ring"`).
    pub physics_preset: String,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            iters: 7,
            warmup: 2,
            note_dur_sec: 0.65,
            refine_steps: 0,
            double_track: false,
            phrase_mode: false,
            physics_preset: "operatic_ring".to_string(),
        }
    }
}

impl BenchConfig {
    /// Validate benchmark configuration invariants at the boundary before doing any work.
    pub fn validate(&self) -> Result<(), String> {
        if self.iters == 0 {
            return Err("BenchConfig::iters must be >= 1".to_string());
        }
        if !self.note_dur_sec.is_finite() || self.note_dur_sec <= 0.0 || self.note_dur_sec > 60.0 {
            return Err(format!(
                "BenchConfig::note_dur_sec must be finite and in (0.0, 60.0], got {}",
                self.note_dur_sec
            ));
        }
        let _ = PhysicsSculptParams::from_preset(&self.physics_preset)?;
        Ok(())
    }
}

/// Summary timing statistics (milliseconds) for a single benchmark stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StageStats {
    pub min_ms: f64,
    pub p50_ms: f64,
    pub p99_ms: f64,
    pub mean_ms: f64,
}

impl StageStats {
    fn to_json_value(&self) -> JsonValue {
        JsonValue::Object(vec![
            ("min_ms".to_string(), JsonValue::Number(self.min_ms)),
            ("p50_ms".to_string(), JsonValue::Number(self.p50_ms)),
            ("p99_ms".to_string(), JsonValue::Number(self.p99_ms)),
            ("mean_ms".to_string(), JsonValue::Number(self.mean_ms)),
        ])
    }
}

/// Compute exact `min`, `p50`, `p99`, and `mean` (ms) from an arbitrary unsorted slice of non-negative finite samples.
///
/// Uses linear interpolation (Hyndman–Fan Type 7, matching NumPy/SciPy `percentile`) on the sorted samples.
pub fn compute_stage_stats(samples_ms: &[f64]) -> Result<StageStats, String> {
    if samples_ms.is_empty() {
        return Err("compute_stage_stats requires at least 1 sample".to_string());
    }
    let mut sorted = Vec::with_capacity(samples_ms.len());
    let mut sum = 0.0f64;
    for (idx, &v) in samples_ms.iter().enumerate() {
        if !v.is_finite() || v < 0.0 {
            return Err(format!(
                "compute_stage_stats sample[{idx}] must be finite and >= 0.0, got {v}"
            ));
        }
        sorted.push(v);
        sum += v;
    }
    sorted.sort_by(f64::total_cmp);

    let min_ms = sorted[0];
    let p50_ms = percentile_sorted(&sorted, 0.50);
    let p99_ms = percentile_sorted(&sorted, 0.99);
    let mean_ms = sum / (sorted.len() as f64);

    Ok(StageStats {
        min_ms,
        p50_ms,
        p99_ms,
        mean_ms,
    })
}

#[inline]
fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let rank = p.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let frac = rank - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Exact multiply-accumulate (MAC) count for one `VOXFLOW2` forward pass over `n_frames`:
/// - `in_proj`: `Linear(cond_in_dim -> d_model)`
/// - `n_layers` RoPE Conformer blocks: `qkv_proj (d -> 3d)`, `Q@K^T` + `P@V` (`2 * T^2 * d`),
///   `out_proj (d -> d)`, `conv_pw1 (d -> 2d)`, `conv_dw (d, k=conv_k)`, `conv_pw2 (d -> d)`,
///   `ffn_w1 (d -> ff_dim)`, `ffn_w2 (ff_dim -> d)`
/// - `pros_head (d -> 3)` + `base_mel_head (d + 3 -> n_mels)`
/// - `2 * refine_steps` RK2 Midpoint refiner evaluations:
///   `ref_in (ref_in_dim -> ref_ch, k=1)`, `ref_blocks` × `DilatedResBlock(ref_ch, k=5)`,
///   `ref_out (ref_ch -> n_mels, k=1)`.
pub fn estimate_flow2_macs(
    flow_header: &VoxFlow2Header,
    n_frames: usize,
    refine_steps: u32,
) -> f64 {
    if n_frames == 0 {
        return 0.0;
    }
    let t = n_frames as f64;
    let d = flow_header.d_model as f64;
    let ff = flow_header.ff_dim as f64;
    let ck = flow_header.conv_k as f64;
    let nl = flow_header.n_layers as f64;
    let nm = flow_header.n_mels as f64;
    let cond_in = flow_header.cond_in_dim() as f64;
    let pros_dim = PROS_DIM as f64;

    let in_proj_macs = t * cond_in * d;
    let per_block_lin_conv_macs = t * (7.0 * d * d + d * ck + 2.0 * d * ff);
    let per_block_attn_macs = 2.0 * t * t * d;
    let conformer_macs = nl * (per_block_lin_conv_macs + per_block_attn_macs);
    let heads_macs = t * (d * pros_dim + (d + pros_dim) * nm);

    let refiner_macs = if refine_steps == 0 {
        0.0
    } else {
        let ref_in = flow_header.ref_in_dim() as f64;
        let ref_ch = flow_header.ref_ch as f64;
        let ref_blocks = flow_header.ref_blocks as f64;
        const REF_KERNEL: f64 = 5.0;
        let per_eval_macs =
            t * (ref_in * ref_ch + ref_blocks * ref_ch * ref_ch * REF_KERNEL + ref_ch * nm);
        (2.0 * (refine_steps as f64)) * per_eval_macs
    };

    in_proj_macs + conformer_macs + heads_macs + refiner_macs
}

/// Exact multiply-accumulate (MAC) count for one `VOXVOC01`/`VOXVOC02` forward pass over `n_frames`:
/// - `embed_conv`: `Conv1d(in_channels -> dim, k=embed_kernel)`
/// - `n_blocks` ConvNeXt blocks: `dwconv (dim, k=dw_kernel)` + `pwconv1 (dim -> hidden_dim)` + `pwconv2 (hidden_dim -> dim)`
/// - `head`: `Linear(dim -> head_out_dim)`.
pub fn estimate_vocos_macs(vocoder_header: &VoxVocosHeader, n_frames: usize) -> f64 {
    if n_frames == 0 {
        return 0.0;
    }
    let t = n_frames as f64;
    let in_ch = vocoder_header.in_channels as f64;
    let dim = vocoder_header.dim as f64;
    let hid = vocoder_header.hidden_dim as f64;
    let nb = vocoder_header.n_blocks as f64;
    let dw_k = vocoder_header.dw_kernel as f64;
    let emb_k = vocoder_header.embed_kernel as f64;
    let head_out = vocoder_header.head_out_dim as f64;

    let embed_macs = t * in_ch * dim * emb_k;
    let backbone_macs = nb * t * (dim * dw_k + 2.0 * dim * hid);
    let head_macs = t * dim * head_out;

    embed_macs + backbone_macs + head_macs
}

/// Estimate total neural compute work in GFLOP (`10^9` FLOPs, counting `2` FLOPs per MAC)
/// for `VOXFLOW2` + `VOXVOC01`/`VOXVOC02` over `n_frames`.
///
/// Multiplies by `2.0` when `double_track == true` (two independent neural takes).
pub fn estimate_total_gflops(
    flow_header: &VoxFlow2Header,
    vocoder_header: &VoxVocosHeader,
    n_frames: usize,
    refine_steps: u32,
    double_track: bool,
) -> f64 {
    let single_take_macs =
        estimate_flow2_macs(flow_header, n_frames, refine_steps)
            + estimate_vocos_macs(vocoder_header, n_frames);
    let takes = if double_track { 2.0 } else { 1.0 };
    (single_take_macs * 2.0 * takes) * 1e-9
}

/// Complete reproducible benchmark report emitted by [`run_bench_models`] and [`run_bench_from_paths`].
#[derive(Clone, Debug, PartialEq)]
pub struct BenchReport {
    pub host_arch: String,
    pub host_os: String,
    pub build_profile: String,
    pub n_frames: usize,
    pub audio_dur_sec: f64,
    pub refine_steps: u32,
    pub vocoder_magic: String,
    pub vocoder_flags: u32,
    pub n_harmonics: usize,
    pub load_flow_ms: f64,
    pub load_vocoder_ms: f64,
    pub flow2_ms: StageStats,
    pub vocos_ms: StageStats,
    pub physics_sculpt_ms: StageStats,
    pub total_e2e_ms: StageStats,
    pub rtf_p50: f64,
    pub rtf_min: f64,
    pub est_gflops_p50: f64,
}

impl BenchReport {
    /// Serialize this report to deterministic RFC 8259 JSON via `crate::json`.
    pub fn to_json(&self) -> String {
        let root = JsonValue::Object(vec![
            (
                "host_arch".to_string(),
                JsonValue::String(self.host_arch.clone()),
            ),
            (
                "host_os".to_string(),
                JsonValue::String(self.host_os.clone()),
            ),
            (
                "build_profile".to_string(),
                JsonValue::String(self.build_profile.clone()),
            ),
            (
                "n_frames".to_string(),
                JsonValue::Number(self.n_frames as f64),
            ),
            (
                "audio_dur_sec".to_string(),
                JsonValue::Number(sanitize_finite_nonneg(self.audio_dur_sec)),
            ),
            (
                "refine_steps".to_string(),
                JsonValue::Number(self.refine_steps as f64),
            ),
            (
                "vocoder_magic".to_string(),
                JsonValue::String(self.vocoder_magic.clone()),
            ),
            (
                "vocoder_flags".to_string(),
                JsonValue::Number(self.vocoder_flags as f64),
            ),
            (
                "n_harmonics".to_string(),
                JsonValue::Number(self.n_harmonics as f64),
            ),
            (
                "load_flow_ms".to_string(),
                JsonValue::Number(sanitize_finite_nonneg(self.load_flow_ms)),
            ),
            (
                "load_vocoder_ms".to_string(),
                JsonValue::Number(sanitize_finite_nonneg(self.load_vocoder_ms)),
            ),
            ("flow2_ms".to_string(), self.flow2_ms.to_json_value()),
            ("vocos_ms".to_string(), self.vocos_ms.to_json_value()),
            (
                "physics_sculpt_ms".to_string(),
                self.physics_sculpt_ms.to_json_value(),
            ),
            (
                "total_e2e_ms".to_string(),
                self.total_e2e_ms.to_json_value(),
            ),
            (
                "rtf_p50".to_string(),
                JsonValue::Number(sanitize_finite_nonneg(self.rtf_p50)),
            ),
            (
                "rtf_min".to_string(),
                JsonValue::Number(sanitize_finite_nonneg(self.rtf_min)),
            ),
            (
                "est_gflops_p50".to_string(),
                JsonValue::Number(sanitize_finite_nonneg(self.est_gflops_p50)),
            ),
        ]);
        json::to_string_pretty_sorted(&root)
    }

    /// Format a crisp human-readable benchmark table including an explicit host-vs-target caveat.
    pub fn to_human_table(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Ursula Per-Stage Benchmark ({}, {}/{})",
            self.build_profile, self.host_os, self.host_arch
        );
        if self.build_profile != "release" {
            let _ = writeln!(
                out,
                "WARNING: Built in `{}` profile — re-run with `--release` for valid latency/GFLOP/s numbers.",
                self.build_profile
            );
        }
        let _ = writeln!(
            out,
            "Workload : {} frames ({:.3}s @ audio), refine_steps={}, vocoder={} (flags=0x{:02x}, H={})",
            self.n_frames,
            self.audio_dur_sec,
            self.refine_steps,
            self.vocoder_magic,
            self.vocoder_flags,
            self.n_harmonics
        );
        let _ = writeln!(
            out,
            "Load     : flow2={:.2} ms | vocoder={:.2} ms",
            self.load_flow_ms, self.load_vocoder_ms
        );
        let _ = writeln!(
            out,
            "+----------------+-----------+-----------+-----------+-----------+"
        );
        let _ = writeln!(
            out,
            "| Stage          |  min (ms) |  p50 (ms) |  p99 (ms) | mean (ms) |"
        );
        let _ = writeln!(
            out,
            "+----------------+-----------+-----------+-----------+-----------+"
        );
        for (name, st) in [
            ("flow2", self.flow2_ms),
            ("vocos", self.vocos_ms),
            ("physics_sculpt", self.physics_sculpt_ms),
            ("total_e2e", self.total_e2e_ms),
        ] {
            let _ = writeln!(
                out,
                "| {:<14} | {:>9.3} | {:>9.3} | {:>9.3} | {:>9.3} |",
                name, st.min_ms, st.p50_ms, st.p99_ms, st.mean_ms
            );
        }
        let _ = writeln!(
            out,
            "+----------------+-----------+-----------+-----------+-----------+"
        );
        let _ = writeln!(
            out,
            "Summary  : RTF p50={:.4}x | RTF min={:.4}x (<1.0x = faster than real-time) | est={:.2} GFLOP/s (p50)",
            self.rtf_p50, self.rtf_min, self.est_gflops_p50
        );
        let _ = writeln!(
            out,
            "Caveat   : Measured on host ({}/{}, {}); results do not transfer directly to other CPU architectures/SIMD backends without native on-target re-measurement.",
            self.host_os, self.host_arch, self.build_profile
        );
        out
    }
}

#[inline]
fn sanitize_finite_nonneg(v: f64) -> f64 {
    if v.is_finite() && v >= 0.0 {
        v
    } else {
        0.0
    }
}

struct IterTiming {
    n_frames: usize,
    flow2_ms: f64,
    vocos_ms: f64,
    physics_ms: f64,
    e2e_ms: f64,
}

/// Run the full reproducible per-stage benchmark against pre-loaded `VoxFlow2Model` and `VoxVocosModel`.
pub fn run_bench_models(
    flow: &VoxFlow2Model,
    vocoder: &VoxVocosModel,
    load_flow_ms: f64,
    load_vocoder_ms: f64,
    cfg: &BenchConfig,
) -> Result<BenchReport, String> {
    cfg.validate()?;
    flow.header.validate()?;

    if !load_flow_ms.is_finite() || load_flow_ms < 0.0 {
        return Err(format!(
            "load_flow_ms must be finite and >= 0.0, got {}",
            load_flow_ms
        ));
    }
    if !load_vocoder_ms.is_finite() || load_vocoder_ms < 0.0 {
        return Err(format!(
            "load_vocoder_ms must be finite and >= 0.0, got {}",
            load_vocoder_ms
        ));
    }

    if flow.header.sample_rate != vocoder.header.sample_rate
        || flow.header.hop_length != vocoder.header.hop_length
        || flow.header.n_mels != vocoder.header.n_mels
    {
        return Err(format!(
            "model header mismatch: VOXFLOW2(sr={}, hop={}, mels={}) vs {}(sr={}, hop={}, mels={})",
            flow.header.sample_rate,
            flow.header.hop_length,
            flow.header.n_mels,
            if vocoder.header.is_v2() {
                "VOXVOC02"
            } else {
                "VOXVOC01"
            },
            vocoder.header.sample_rate,
            vocoder.header.hop_length,
            vocoder.header.n_mels
        ));
    }

    // Deterministic score: either single E4 sustained vowel (`ursula play-note`) or a realistic
    // 7-word ~3.5s (~700-frame) singing phrase exposing O(T^2) Conformer self-attention scaling.
    let score = if cfg.phrase_mode {
        align_lyrics_and_midi(
            "she shines bright through the night sky",
            "60:0.9,62:0.8,64:0.9,65:0.8,67:1.0,65:0.9,64:1.3",
            120.0,
        )?
    } else {
        build_play_note_score("aa", 64.0, cfg.note_dur_sec)?
    };
    let physics_base = PhysicsSculptParams::from_preset(&cfg.physics_preset)?;

    let sr = u32::try_from(vocoder.header.sample_rate).map_err(|_| {
        format!(
            "vocoder sample_rate {} exceeds u32::MAX",
            vocoder.header.sample_rate
        )
    })?;
    let base_seed: u64 = 42;
    let seed_r: u64 = double_track_right_seed(base_seed);

    let params_l = Flow2Params {
        singer_id: 0,
        singer_blend: Vec::new(),
        seed: base_seed,
        breath: 0.15,
        tension: 0.0,
        clean_studio: 1.0,
        refine_steps: cfg.refine_steps as usize,
        refine_sigma: 0.08,
        use_duration_net: false,
    };
    let params_r = Flow2Params {
        seed: seed_r,
        ..params_l.clone()
    };

    let mut phys_l = physics_base.clone();
    phys_l.seed = base_seed;
    let mut phys_r = physics_base;
    phys_r.seed = seed_r;

    let run_once = || -> Result<IterTiming, String> {
        let t_e2e = Instant::now();

        let t_flow = Instant::now();
        let (flow_l, flow_r) = if cfg.double_track {
            let (fl, fr) = std::thread::scope(|scope| {
                let handle_r =
                    scope.spawn(|| flow.infer_score(black_box(&score), black_box(&params_r)));
                let res_l = flow.infer_score(black_box(&score), black_box(&params_l));
                let res_r = handle_r
                    .join()
                    .map_err(|_| "double-track right VOXFLOW2 worker panicked".to_string())?;
                Ok::<_, String>((res_l?, res_r?))
            })?;
            (fl, Some(fr))
        } else {
            (
                flow.infer_score(black_box(&score), black_box(&params_l))?,
                None,
            )
        };
        let flow2_ms = t_flow.elapsed().as_secs_f64() * 1000.0;
        let flow_l = black_box(flow_l);
        let flow_r = black_box(flow_r);

        let t_vocos = Instant::now();
        let (mut wav_l, mut wav_r) = if let Some(ref fr) = flow_r {
            let (wl, wr) = std::thread::scope(|scope| {
                let handle_r = scope.spawn(|| {
                    vocoder.vocode(black_box(&fr.mel), black_box(&fr.f0_hz), black_box(seed_r))
                });
                let res_l = vocoder.vocode(
                    black_box(&flow_l.mel),
                    black_box(&flow_l.f0_hz),
                    black_box(base_seed),
                );
                let res_r = handle_r
                    .join()
                    .map_err(|_| "double-track right vocoder worker panicked".to_string())?;
                Ok::<_, String>((res_l?, res_r?))
            })?;
            (wl, Some(wr))
        } else {
            (
                vocoder.vocode(
                    black_box(&flow_l.mel),
                    black_box(&flow_l.f0_hz),
                    black_box(base_seed),
                )?,
                None,
            )
        };
        let vocos_ms = t_vocos.elapsed().as_secs_f64() * 1000.0;

        let t_phys = Instant::now();
        if let Some(ref mut wr) = wav_r {
            let phys_l_ref = &phys_l;
            let phys_r_ref = &phys_r;
            let wl_ref = &mut wav_l;
            std::thread::scope(|scope| {
                scope.spawn(move || apply_physics_sculpt(black_box(wr), sr, black_box(phys_r_ref)));
                apply_physics_sculpt(black_box(wl_ref), sr, black_box(phys_l_ref));
            });
        } else {
            apply_physics_sculpt(black_box(&mut wav_l), sr, black_box(&phys_l));
        }
        let physics_ms = t_phys.elapsed().as_secs_f64() * 1000.0;
        let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;

        let _ = black_box((&wav_l, &wav_r));
        Ok(IterTiming {
            n_frames: flow_l.n_frames,
            flow2_ms,
            vocos_ms,
            physics_ms,
            e2e_ms,
        })
    };

    // Unmeasured warmup passes (primes caches and CPU frequency governors).
    for _ in 0..cfg.warmup {
        let warm = run_once()?;
        let _ = black_box((
            warm.n_frames,
            warm.flow2_ms,
            warm.vocos_ms,
            warm.physics_ms,
            warm.e2e_ms,
        ));
    }

    let mut flow2_samples = Vec::with_capacity(cfg.iters);
    let mut vocos_samples = Vec::with_capacity(cfg.iters);
    let mut phys_samples = Vec::with_capacity(cfg.iters);
    let mut e2e_samples = Vec::with_capacity(cfg.iters);
    let mut n_frames = 0usize;

    for _ in 0..cfg.iters {
        let sample = run_once()?;
        n_frames = sample.n_frames;
        flow2_samples.push(sample.flow2_ms);
        vocos_samples.push(sample.vocos_ms);
        phys_samples.push(sample.physics_ms);
        e2e_samples.push(sample.e2e_ms);
    }

    if n_frames == 0 {
        return Err("benchmark produced 0 acoustic frames".to_string());
    }

    let flow2_ms = compute_stage_stats(&flow2_samples)?;
    let vocos_ms = compute_stage_stats(&vocos_samples)?;
    let physics_sculpt_ms = compute_stage_stats(&phys_samples)?;
    let total_e2e_ms = compute_stage_stats(&e2e_samples)?;

    let audio_dur_sec =
        ((n_frames * vocoder.header.hop_length) as f64) / (vocoder.header.sample_rate as f64);
    if !audio_dur_sec.is_finite() || audio_dur_sec <= 0.0 {
        return Err(format!("invalid audio duration computed: {audio_dur_sec}"));
    }

    let rtf_p50 = (total_e2e_ms.p50_ms * 1e-3) / audio_dur_sec;
    let rtf_min = (total_e2e_ms.min_ms * 1e-3) / audio_dur_sec;
    let total_gflops = estimate_total_gflops(
        &flow.header,
        &vocoder.header,
        n_frames,
        cfg.refine_steps,
        cfg.double_track,
    );
    let est_gflops_p50 = if total_e2e_ms.p50_ms > 0.0 {
        total_gflops / (total_e2e_ms.p50_ms * 1e-3)
    } else {
        0.0
    };

    let build_profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    }
    .to_string();
    let vocoder_magic = if vocoder.header.is_v2() {
        "VOXVOC02"
    } else {
        "VOXVOC01"
    }
    .to_string();

    Ok(BenchReport {
        host_arch: std::env::consts::ARCH.to_string(),
        host_os: std::env::consts::OS.to_string(),
        build_profile,
        n_frames,
        audio_dur_sec,
        refine_steps: cfg.refine_steps,
        vocoder_magic,
        vocoder_flags: vocoder.header.flags,
        n_harmonics: vocoder.header.n_harmonics,
        load_flow_ms,
        load_vocoder_ms,
        flow2_ms,
        vocos_ms,
        physics_sculpt_ms,
        total_e2e_ms,
        rtf_p50,
        rtf_min,
        est_gflops_p50,
    })
}

/// Load `VOXFLOW2` and `VOXVOC01`/`VOXVOC02` models from disk, time both loads, and run [`run_bench_models`].
pub fn run_bench_from_paths(
    flow_path: &str,
    vocoder_path: &str,
    cfg: &BenchConfig,
) -> Result<BenchReport, String> {
    cfg.validate()?;

    let t_flow = Instant::now();
    let flow = VoxFlow2Model::from_file(flow_path)?;
    let load_flow_ms = t_flow.elapsed().as_secs_f64() * 1000.0;

    let t_voc = Instant::now();
    let vocoder = VoxVocosModel::from_file(vocoder_path)?;
    let load_vocoder_ms = t_voc.elapsed().as_secs_f64() * 1000.0;

    run_bench_models(&flow, &vocoder, load_flow_ms, load_vocoder_ms, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow2::{
        ConformerBlock, FLOW2_DUR_BLOCKS, FLOW2_DUR_CH, FLOW2_LN_EPS, FLOW2_REF_DILATIONS,
    };
    use crate::nn::{Conv1d, DilatedResBlock, LayerNorm, Rng};
    use crate::vocos::{
        ConvNeXtBlock, DepthwiseConv1d, Linear, FLAG_CARRIER_COVERAGE_MASK,
        FLAG_NOISE_RESIDUAL_WEIGHT, VOCOS_LN_EPS,
    };

    fn build_tiny_flow2_and_vocos(seed: u64) -> (VoxFlow2Model, VoxVocosModel) {
        let mut rng = Rng::new(seed);
        let n_mels = 8usize;
        let sample_rate = 48_000usize;
        let hop_length = 240usize;

        let fh = VoxFlow2Header {
            n_singers: 4,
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
            n_mels,
            sample_rate,
            hop_length,
        };
        fh.validate().expect("tiny VOXFLOW2 header valid");

        let mk_conv = |rng: &mut Rng, ci: usize, co: usize, k: usize, dil: usize| Conv1d {
            c_in: ci,
            c_out: co,
            kernel_size: k,
            stride: 1,
            padding: (k / 2) * dil,
            dilation: dil,
            weight: (0..co * ci * k).map(|_| rng.randn() * 0.04).collect(),
            bias: (0..co).map(|_| rng.randn() * 0.01).collect(),
        };
        let mk_ln = |ch: usize, eps: f32| LayerNorm {
            channels: ch,
            eps,
            weight: vec![1.0; ch],
            bias: vec![0.0; ch],
        };
        let mk_lin = |rng: &mut Rng, ci: usize, co: usize| Linear {
            in_features: ci,
            out_features: co,
            weight: (0..co * ci).map(|_| rng.randn() * 0.04).collect(),
            bias: (0..co).map(|_| rng.randn() * 0.01).collect(),
        };
        let mk_dw = |rng: &mut Rng, ch: usize, k: usize| DepthwiseConv1d {
            channels: ch,
            kernel_size: k,
            padding: k / 2,
            weight: (0..ch * k).map(|_| rng.randn() * 0.04).collect(),
            bias: vec![0.0; ch],
        };
        let mk_res = |rng: &mut Rng, ch: usize, k: usize, dil: usize| DilatedResBlock {
            conv: mk_conv(rng, ch, ch, k, dil),
            norm: mk_ln(ch, FLOW2_LN_EPS),
        };

        let mut pros_head = mk_lin(&mut rng, fh.d_model, PROS_DIM);
        pros_head.bias[2] = 0.8;

        let flow = VoxFlow2Model {
            mel_mean: vec![-4.5; n_mels],
            mel_std: vec![2.0; n_mels],
            singer_emb: (0..fh.n_singers * fh.singer_dim)
                .map(|_| rng.randn() * 0.05)
                .collect(),
            phoneme_emb: (0..fh.n_phonemes * fh.ph_dim)
                .map(|_| rng.randn() * 0.05)
                .collect(),
            dur_in: mk_conv(&mut rng, fh.dur_in_dim(), FLOW2_DUR_CH, 3, 1),
            dur_blocks: (0..FLOW2_DUR_BLOCKS)
                .map(|_| mk_res(&mut rng, FLOW2_DUR_CH, 3, 1))
                .collect(),
            dur_out: mk_conv(&mut rng, FLOW2_DUR_CH, 1, 1, 1),
            in_proj: mk_lin(&mut rng, fh.cond_in_dim(), fh.d_model),
            in_norm: mk_ln(fh.d_model, FLOW2_LN_EPS),
            layers: vec![ConformerBlock {
                attn_norm: mk_ln(fh.d_model, FLOW2_LN_EPS),
                qkv_proj: mk_lin(&mut rng, fh.d_model, 3 * fh.d_model),
                out_proj: mk_lin(&mut rng, fh.d_model, fh.d_model),
                conv_norm: mk_ln(fh.d_model, FLOW2_LN_EPS),
                conv_pw1: mk_lin(&mut rng, fh.d_model, 2 * fh.d_model),
                conv_dw: mk_dw(&mut rng, fh.d_model, fh.conv_k),
                conv_ln: mk_ln(fh.d_model, FLOW2_LN_EPS),
                conv_pw2: mk_lin(&mut rng, fh.d_model, fh.d_model),
                ffn_norm: mk_ln(fh.d_model, FLOW2_LN_EPS),
                ffn_w1: mk_lin(&mut rng, fh.d_model, fh.ff_dim),
                ffn_w2: mk_lin(&mut rng, fh.ff_dim, fh.d_model),
            }],
            enc_norm: mk_ln(fh.d_model, FLOW2_LN_EPS),
            pros_head,
            base_mel_head: mk_lin(&mut rng, fh.d_model + PROS_DIM, n_mels),
            ref_in: mk_conv(&mut rng, fh.ref_in_dim(), fh.ref_ch, 1, 1),
            ref_blocks: FLOW2_REF_DILATIONS
                .iter()
                .map(|&d| mk_res(&mut rng, fh.ref_ch, 5, d))
                .collect(),
            ref_out: mk_conv(&mut rng, fh.ref_ch, n_mels, 1, 1),
            performer: None,
            header: fh,
        };

        let dim = 8usize;
        let hidden_dim = 16usize;
        let n_fft = 256usize;
        let n_bins = n_fft / 2 + 1;
        let vh = VoxVocosHeader {
            n_mels,
            dim,
            hidden_dim,
            n_blocks: 1,
            dw_kernel: 7,
            embed_kernel: 7,
            n_fft,
            hop_length,
            sample_rate,
            n_harmonics: 16,
            in_channels: n_mels + 2,
            head_out_dim: 4 * n_bins,
            flags: FLAG_CARRIER_COVERAGE_MASK | FLAG_NOISE_RESIDUAL_WEIGHT,
            reserved: 0,
        };

        let mut head = mk_lin(&mut rng, dim, vh.head_out_dim);
        for k in 0..n_bins {
            head.bias[k] = -1.5;
        }
        let vocoder = VoxVocosModel {
            mel_mean: vec![-4.5; n_mels],
            mel_std: vec![2.0; n_mels],
            embed_conv: mk_conv(&mut rng, vh.in_channels, dim, vh.embed_kernel, 1),
            embed_norm: mk_ln(dim, VOCOS_LN_EPS),
            blocks: vec![ConvNeXtBlock {
                dwconv: mk_dw(&mut rng, dim, vh.dw_kernel),
                norm: mk_ln(dim, VOCOS_LN_EPS),
                pwconv1: mk_lin(&mut rng, dim, hidden_dim),
                pwconv2: mk_lin(&mut rng, hidden_dim, dim),
                gamma: vec![0.1; dim],
            }],
            final_norm: mk_ln(dim, VOCOS_LN_EPS),
            head,
            header: vh,
        };

        (flow, vocoder)
    }

    #[test]
    fn test_compute_stage_stats_unsorted_accuracy_and_guards() {
        // Unsorted odd-length vector: sorted = [10.0, 20.0, 30.0, 40.0, 50.0]
        let s = compute_stage_stats(&[40.0, 10.0, 50.0, 20.0, 30.0]).expect("valid stats");
        assert!((s.min_ms - 10.0).abs() < 1e-12);
        assert!((s.p50_ms - 30.0).abs() < 1e-12);
        assert!((s.p99_ms - 49.6).abs() < 1e-12);
        assert!((s.mean_ms - 30.0).abs() < 1e-12);

        // Unsorted even-length vector: sorted = [2.0, 4.0, 8.0, 16.0]
        let s_even = compute_stage_stats(&[16.0, 2.0, 8.0, 4.0]).expect("valid even stats");
        assert!((s_even.min_ms - 2.0).abs() < 1e-12);
        assert!((s_even.p50_ms - 6.0).abs() < 1e-12);
        assert!((s_even.p99_ms - (8.0 + 0.97 * 8.0)).abs() < 1e-12);
        assert!((s_even.mean_ms - 7.5).abs() < 1e-12);

        // Exact 0..=100 shuffled -> min=0, p50=50, p99=99, mean=50
        let mut ramp: Vec<f64> = (0..=100).map(|i| i as f64).collect();
        ramp.reverse();
        let s_ramp = compute_stage_stats(&ramp).expect("valid ramp stats");
        assert!((s_ramp.min_ms - 0.0).abs() < 1e-12);
        assert!((s_ramp.p50_ms - 50.0).abs() < 1e-12);
        assert!((s_ramp.p99_ms - 99.0).abs() < 1e-12);
        assert!((s_ramp.mean_ms - 50.0).abs() < 1e-12);

        // Single-element edge case
        let s_one = compute_stage_stats(&[12.345]).expect("single sample");
        assert_eq!(s_one.min_ms, 12.345);
        assert_eq!(s_one.p50_ms, 12.345);
        assert_eq!(s_one.p99_ms, 12.345);
        assert_eq!(s_one.mean_ms, 12.345);

        // Fail-closed boundary guards (no silent NaN/negative corruption)
        assert!(compute_stage_stats(&[]).is_err());
        assert!(compute_stage_stats(&[1.0, f64::NAN, 2.0]).is_err());
        assert!(compute_stage_stats(&[1.0, f64::INFINITY]).is_err());
        assert!(compute_stage_stats(&[1.0, -0.01]).is_err());
    }

    #[test]
    fn test_estimate_total_gflops_known_voxflow2_and_voxvoc02_dims() {
        let fh = VoxFlow2Header::default();
        let vh = VoxVocosHeader::default();
        let n_frames = 170usize; // 0.85 s at 48 kHz / 240 hop

        // Hand-derived closed-form reference for VOXFLOW2 default + VOXVOC02 default @ T=170:
        // Flow2 (refine_steps=0):
        //   in_proj  = 170 * 139 * 256                                  =   6,049,280
        //   conformer= 6 * (170 * (7*256^2 + 256*15 + 2*256*768)
        //                  + 2 * 170^2 * 256)                           = 961,704,960
        //   heads    = 170 * (256*3 + 259*80)                           =   3,652,960
        //   total flow2 MACs = 971,407,200 -> 1.942814400 GFLOP
        // Vocos:
        //   embed    = 170 * 82 * 384 * 7                               =  37,470,720
        //   backbone = 10 * 170 * (384*7 + 2*384*1152)                  = 1,508,620,800
        //   head     = 170 * 384 * 2052                                 = 133,954,560
        //   total vocos MACs = 1,680,046,080 -> 3.360092160 GFLOP
        // Combined = 5.302906560 GFLOP
        let g0 = estimate_total_gflops(&fh, &vh, n_frames, 0, false);
        let expected_g0 = 5.302_906_560_f64;
        assert!(
            (g0 - expected_g0).abs() < 1e-9,
            "VOXFLOW2(steps=0)+VOXVOC02 @ T=170 expected {expected_g0:.9} GFLOP, got {g0:.9}"
        );

        // With 8 RK2 steps (16 refiner evaluations):
        //   per_eval = 170 * (435*192 + 4*192*192*5 + 192*80) = 142,147,200 MACs
        //   16 evals * 2 FLOPs = 4.5487104 GFLOP extra
        let g8 = estimate_total_gflops(&fh, &vh, n_frames, 8, false);
        let expected_delta = 4.548_710_4_f64;
        assert!(
            ((g8 - g0) - expected_delta).abs() < 1e-9,
            "8-step RK2 refiner delta expected {expected_delta:.9} GFLOP, got {:.9}",
            g8 - g0
        );

        // Double-track runs two independent neural takes -> exact 2x FLOPs
        let g0_dt = estimate_total_gflops(&fh, &vh, n_frames, 0, true);
        assert!((g0_dt - 2.0 * g0).abs() < 1e-9);

        // Zero frames -> exact 0.0
        assert_eq!(estimate_total_gflops(&fh, &vh, 0, 8, true), 0.0);
    }

    #[test]
    fn test_bench_report_to_json_roundtrip_and_human_table() {
        let report = BenchReport {
            host_arch: std::env::consts::ARCH.to_string(),
            host_os: std::env::consts::OS.to_string(),
            build_profile: "release".to_string(),
            n_frames: 170,
            audio_dur_sec: 0.85,
            refine_steps: 0,
            vocoder_magic: "VOXVOC02".to_string(),
            vocoder_flags: 0x0F,
            n_harmonics: 64,
            load_flow_ms: 14.25,
            load_vocoder_ms: 18.75,
            flow2_ms: StageStats {
                min_ms: 41.2,
                p50_ms: 43.5,
                p99_ms: 47.8,
                mean_ms: 44.1,
            },
            vocos_ms: StageStats {
                min_ms: 82.1,
                p50_ms: 85.4,
                p99_ms: 91.0,
                mean_ms: 85.9,
            },
            physics_sculpt_ms: StageStats {
                min_ms: 0.42,
                p50_ms: 0.48,
                p99_ms: 0.61,
                mean_ms: 0.49,
            },
            total_e2e_ms: StageStats {
                min_ms: 124.0,
                p50_ms: 129.6,
                p99_ms: 138.9,
                mean_ms: 130.5,
            },
            rtf_p50: 0.15247,
            rtf_min: 0.14588,
            est_gflops_p50: 40.9175,
        };

        let encoded = report.to_json();
        let parsed = json::parse(&encoded).expect("BenchReport JSON must parse cleanly");
        parsed
            .check_no_duplicate_keys()
            .expect("BenchReport JSON must have no duplicate keys");

        for key in ["host_arch", "host_os", "build_profile", "vocoder_magic"] {
            assert!(
                parsed.get(key).and_then(|v| v.as_str()).is_some(),
                "missing or non-string key `{key}`"
            );
        }

        for num_key in [
            "n_frames",
            "audio_dur_sec",
            "refine_steps",
            "vocoder_flags",
            "n_harmonics",
            "load_flow_ms",
            "load_vocoder_ms",
            "rtf_p50",
            "rtf_min",
            "est_gflops_p50",
        ] {
            let v = parsed
                .get(num_key)
                .and_then(|val| val.as_f64())
                .unwrap_or_else(|| panic!("missing or non-numeric key `{num_key}`"));
            assert!(v.is_finite(), "key `{num_key}` must be finite, got {v}");
        }

        for stage_key in [
            "flow2_ms",
            "vocos_ms",
            "physics_sculpt_ms",
            "total_e2e_ms",
        ] {
            let st = parsed
                .get(stage_key)
                .unwrap_or_else(|| panic!("missing stage object `{stage_key}`"));
            for stat_key in ["min_ms", "p50_ms", "p99_ms", "mean_ms"] {
                let v = st
                    .get(stat_key)
                    .and_then(|val| val.as_f64())
                    .unwrap_or_else(|| panic!("missing `{stage_key}.{stat_key}`"));
                assert!(
                    v.is_finite() && v >= 0.0,
                    "`{stage_key}.{stat_key}` must be finite and >= 0, got {v}"
                );
            }
        }

        assert_eq!(parsed.get("n_frames").and_then(|v| v.as_usize()), Some(170));
        assert_eq!(
            parsed.get("vocoder_magic").and_then(|v| v.as_str()),
            Some("VOXVOC02")
        );
        assert_eq!(
            parsed.get("vocoder_flags").and_then(|v| v.as_u64()),
            Some(0x0F)
        );
        assert_eq!(
            parsed.get("n_harmonics").and_then(|v| v.as_usize()),
            Some(64)
        );

        let table = report.to_human_table();
        assert!(table.contains("flow2"));
        assert!(table.contains("vocos"));
        assert!(table.contains("physics_sculpt"));
        assert!(table.contains("total_e2e"));
        assert!(table.contains("GFLOP/s"));
        assert!(table.contains("Caveat"));
    }

    #[test]
    fn test_run_bench_models_end_to_end_and_boundary_validation() {
        let def = BenchConfig::default();
        assert_eq!(def.iters, 7);
        assert_eq!(def.warmup, 2);
        assert!((def.note_dur_sec - 0.65).abs() < 1e-6);
        assert_eq!(def.refine_steps, 0);
        assert!(!def.double_track);
        assert!(!def.phrase_mode);
        assert_eq!(def.physics_preset, "operatic_ring");
        assert!(def.validate().is_ok());

        // Boundary validation rejects invalid configs
        assert!(BenchConfig { iters: 0, ..def.clone() }.validate().is_err());
        assert!(BenchConfig {
            note_dur_sec: 0.0,
            ..def.clone()
        }
        .validate()
        .is_err());
        assert!(BenchConfig {
            note_dur_sec: f32::NAN,
            ..def.clone()
        }
        .validate()
        .is_err());
        assert!(BenchConfig {
            physics_preset: "nonexistent_preset".to_string(),
            ..def.clone()
        }
        .validate()
        .is_err());

        let (flow, vocoder) = build_tiny_flow2_and_vocos(2026);
        let cfg = BenchConfig {
            iters: 3,
            warmup: 1,
            note_dur_sec: 0.10,
            refine_steps: 1,
            double_track: false,
            phrase_mode: false,
            physics_preset: "operatic_ring".to_string(),
        };

        let rep = run_bench_models(&flow, &vocoder, 1.5, 2.5, &cfg).expect("mono bench passes");
        assert!(rep.n_frames > 10);
        assert!(rep.audio_dur_sec > 0.0);
        assert_eq!(rep.vocoder_magic, "VOXVOC02");
        assert_eq!(rep.vocoder_flags, vocoder.header.flags);
        assert_eq!(rep.n_harmonics, 16);
        assert!(rep.total_e2e_ms.min_ms <= rep.total_e2e_ms.p50_ms);
        assert!(rep.total_e2e_ms.p50_ms <= rep.total_e2e_ms.p99_ms);
        assert!(rep.rtf_min <= rep.rtf_p50);
        assert!(rep.est_gflops_p50.is_finite() && rep.est_gflops_p50 > 0.0);

        let parsed = json::parse(&rep.to_json()).expect("live report JSON roundtrip");
        assert_eq!(
            parsed.get("n_frames").and_then(|v| v.as_usize()),
            Some(rep.n_frames)
        );

        // Stereo double-track mode runs cleanly
        let cfg_dt = BenchConfig {
            iters: 2,
            warmup: 1,
            double_track: true,
            refine_steps: 0,
            ..cfg.clone()
        };
        let rep_dt =
            run_bench_models(&flow, &vocoder, 1.5, 2.5, &cfg_dt).expect("double-track bench");
        assert_eq!(rep_dt.n_frames, rep.n_frames);
        assert!(rep_dt.est_gflops_p50.is_finite() && rep_dt.est_gflops_p50 > 0.0);

        // Mismatched model headers are rejected cleanly at ingress
        let mut bad_voc = vocoder.clone();
        bad_voc.header.n_mels += 1;
        assert!(run_bench_models(&flow, &bad_voc, 1.0, 1.0, &cfg).is_err());

        // Non-finite load time rejected cleanly
        assert!(run_bench_models(&flow, &vocoder, f64::NAN, 1.0, &cfg).is_err());
    }

    #[test]
    fn test_bench_phrase_mode_700_frame_scaling_and_double_track_determinism() {
        let (flow, vocoder) = build_tiny_flow2_and_vocos(4096);
        let cfg_phrase = BenchConfig {
            iters: 2,
            warmup: 1,
            refine_steps: 0,
            double_track: false,
            phrase_mode: true,
            ..BenchConfig::default()
        };
        let rep = run_bench_models(&flow, &vocoder, 1.0, 1.0, &cfg_phrase)
            .expect("phrase_mode bench passes");

        // 7-word ~3.5s singing phrase at 48 kHz / 240 hop (200 fps) -> ~700 frames
        assert!(
            (650..=750).contains(&rep.n_frames),
            "phrase_mode expected ~700 frames (~3.5s), got {} frames ({:.3}s)",
            rep.n_frames,
            rep.audio_dur_sec
        );
        assert!(
            (3.25..=3.75).contains(&rep.audio_dur_sec),
            "phrase_mode expected ~3.5s audio, got {:.3}s",
            rep.audio_dur_sec
        );
        assert!(rep.est_gflops_p50.is_finite() && rep.est_gflops_p50 > 0.0);

        // Verify O(T^2) attention scaling shows up in FLOP estimate vs single-note 170 frames
        let fh_prod = VoxFlow2Header::default();
        let macs_170 = estimate_flow2_macs(&fh_prod, 170, 0);
        let macs_phrase = estimate_flow2_macs(&fh_prod, rep.n_frames, 0);
        let linear_ratio = (rep.n_frames as f64) / 170.0;
        assert!(
            macs_phrase / macs_170 > linear_ratio * 1.15,
            "phrase_mode must expose super-linear O(T^2) attention scaling"
        );

        // Verify double-track right seed stays anchored to expression::double_track_right_seed
        assert_eq!(
            double_track_right_seed(42),
            42u64
                .wrapping_add(1337)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        );

        // Verify parallel double-track runs cleanly on phrase_mode too
        let cfg_phrase_dt = BenchConfig {
            iters: 1,
            warmup: 0,
            double_track: true,
            ..cfg_phrase
        };
        let rep_dt = run_bench_models(&flow, &vocoder, 1.0, 1.0, &cfg_phrase_dt)
            .expect("phrase_mode double_track bench passes");
        assert_eq!(rep_dt.n_frames, rep.n_frames);
    }
}
