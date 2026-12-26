//! `VOXFLOW2` Shallow-Diffusion RoPE Conformer Acoustic & Pitch/Vibrato Runtime.
//!
//! Pure-Rust zero-dependency implementation matching `train_flow2_conformer.py` byte-for-byte:
//! - Exact 64-byte little-endian header `<8s14I`:
//!   `magic = b"VOXFLOW2"`,
//!   `[n_singers=22, n_phonemes=42, singer_dim=32, ph_dim=32, d_model=256, n_heads=4,
//!     ff_dim=768, conv_k=15, n_layers=6, ref_ch=192, ref_blocks=4, n_mels=80,
//!     sample_rate=48000, hop_length=240]`.
//! - Exact sequential weights (`f16` weights/embeddings decoded to `f32`, `f32` biases/LN/stats):
//!   1. `mel_mean [n_mels]` (f32), `mel_std [n_mels]` (f32)
//!   2. `singer_emb [n_singers * singer_dim]` (f16)
//!   3. `phoneme_emb [n_phonemes * ph_dim]` (f16)
//!   4. Duration Net (`dur_in_dim = 3*ph_dim + singer_dim + 4`, `dur_ch = 128`):
//!      `dur_in (k=3, pad=1)`, `2 x DilatedResBlock(128, k=3, d=1)`, `dur_out (k=1)`
//!   5. Conformer Input (`cond_in_dim = 3*ph_dim + singer_dim + 11`):
//!      `in_proj: Linear(cond_in_dim -> d_model)`, `in_norm: LayerNorm(d_model, eps=1e-5)`
//!   6. `n_layers` `ConformerBlock`s:
//!      `attn_norm`, `qkv_proj`, `out_proj`,
//!      `conv_norm`, `conv_pw1`, `conv_dw`, `conv_ln`, `conv_pw2`,
//!      `ffn_norm`, `ffn_w1`, `ffn_w2`
//!   7. `enc_norm: LayerNorm(d_model, eps=1e-5)`
//!   8. `pros_head: Linear(d_model -> 3)`
//!   9. `base_mel_head: Linear(d_model + 3 -> n_mels)`
//!  10. Shallow Flow Refiner (`ref_in_dim = n_mels + 16 + n_mels + d_model + 3`, `dilations = [1, 2, 4, 1]`):
//!      `ref_in (k=1)`, `4 x DilatedResBlock(ref_ch, k=5, d=[1,2,4,1])`, `ref_out (k=1)`.

use std::cell::RefCell;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use crate::f16::{read_f16_vec, read_f32_vec, read_u32, write_f16_slice, write_f32_slice};
use crate::finish::VoiceFinish;
use crate::flow::{
    sing_vowels_on_the_beat,
    midi_to_hz, prosody_to_f0, sinusoidal_time_embedding, FlowOutput, ScorePhoneme, PROS_DIM,
    TIME_EMB_DIM,
};
use crate::g2p::{is_pause_id, is_vowel_id, phoneme_to_id, PH_BR, PH_SIL};
use crate::nn::{
    gelu_tanh_inplace, linear_frame_major_f32, silu_inplace, softmax_rows_inplace_f32, Conv1d,
    DilatedResBlock, LayerNorm, Rng,
};
use crate::vocos::{DepthwiseConv1d, Linear};

pub const VOXFLOW2_MAGIC: &[u8; 8] = b"VOXFLOW2";
pub const VOXFLOW2_HEADER_BYTES: usize = 64;

pub const FLOW2_DUR_CH: usize = 128;
pub const FLOW2_DUR_BLOCKS: usize = 2;
pub const FLOW2_DUR_SCALARS: usize = 4;
pub const FLOW2_FRAME_SCALARS: usize = 11;
pub const FLOW2_REF_DILATIONS: [usize; 4] = [1, 2, 4, 1];
/// Dilated residual schedule for 6-block `VOXFLOW3-128` full-noise refiners
/// (matching `python/train_voxflow3_128_reflow.py::REF_DILATIONS_V3`).
pub const FLOW3_REF_DILATIONS: [usize; 6] = [1, 2, 4, 8, 2, 1];
/// Default F5-TTS Sway Sampling coefficient for `VOXFLOW3-128` (`n_mels >= 128`).
pub const FLOW3_DEFAULT_SWAY_COEF: f32 = -1.0;
pub const FLOW2_LN_EPS: f32 = 1e-5;
pub const FLOW2_ROPE_THETA: f32 = 10_000.0;

/// Deterministic dilation schedule for any valid `ref_blocks` count,
/// matching `python/train_voxflow3_128_reflow.py::ref_dilations_for` exactly.
pub fn ref_dilations_for(ref_blocks: usize) -> Vec<usize> {
    if ref_blocks == 0 {
        return Vec::new();
    }
    if ref_blocks == FLOW2_REF_DILATIONS.len() {
        return FLOW2_REF_DILATIONS.to_vec();
    }
    if ref_blocks == FLOW3_REF_DILATIONS.len() {
        return FLOW3_REF_DILATIONS.to_vec();
    }
    const CYCLE: [usize; 4] = [1, 2, 4, 8];
    let mut dils: Vec<usize> = (0..ref_blocks).map(|i| CYCLE[i % CYCLE.len()]).collect();
    if ref_blocks >= 2 {
        if let Some(last) = dils.last_mut() {
            *last = 1;
        }
    }
    dils
}

/// F5-TTS Sway Sampling time warping matching `python/train_voxflow3_128_reflow.py::sway_schedule`:
/// `t = u + s * (cos(pi/2 * u) - 1 + u)`, clamped to `[0.0, 1.0]`.
///
/// - `s == 0.0` is exact linear identity (`u.clamp(0.0, 1.0)`).
/// - `s == -1.0` (`VOXFLOW3-128` default) simplifies to `1 - cos(pi/2 * u)`, concentrating
///   ODE integration density near `t = 0` where global formants crystallize from full noise.
#[inline]
pub fn sway_time(u: f32, s: f32) -> f32 {
    if !u.is_finite() {
        return 0.0;
    }
    let uc = u.clamp(0.0, 1.0);
    if !s.is_finite() || s == 0.0 {
        return uc;
    }
    let u64 = uc as f64;
    let s64 = s as f64;
    let t = u64 + s64 * ((0.5 * std::f64::consts::PI * u64).cos() - 1.0 + u64);
    t.clamp(0.0, 1.0) as f32
}

/// Exact 64-byte `VOXFLOW2` header (`<8s14I`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoxFlow2Header {
    pub n_singers: usize,
    pub n_phonemes: usize,
    pub singer_dim: usize,
    pub ph_dim: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub ff_dim: usize,
    pub conv_k: usize,
    pub n_layers: usize,
    pub ref_ch: usize,
    pub ref_blocks: usize,
    pub n_mels: usize,
    pub sample_rate: usize,
    pub hop_length: usize,
}

impl Default for VoxFlow2Header {
    fn default() -> Self {
        Self {
            n_singers: 22,
            n_phonemes: 42,
            singer_dim: 32,
            ph_dim: 32,
            d_model: 256,
            n_heads: 4,
            ff_dim: 768,
            conv_k: 15,
            n_layers: 6,
            ref_ch: 192,
            ref_blocks: 4,
            n_mels: 80,
            sample_rate: 48_000,
            hop_length: 240,
        }
    }
}

impl VoxFlow2Header {
    pub fn validate(&self) -> Result<(), String> {
        if self.n_singers == 0 || self.n_phonemes == 0 || self.singer_dim == 0 || self.ph_dim == 0
        {
            return Err("VOXFLOW2 header has zero embedding dimension".to_string());
        }
        if self.d_model == 0 || self.n_heads == 0 {
            return Err("VOXFLOW2 header requires d_model > 0 and n_heads > 0".to_string());
        }
        if self.d_model % self.n_heads != 0 {
            return Err(format!(
                "VOXFLOW2 header invalid: d_model ({}) % n_heads ({}) != 0",
                self.d_model, self.n_heads
            ));
        }
        let head_dim = self.d_model / self.n_heads;
        if head_dim % 2 != 0 {
            return Err(format!(
                "VOXFLOW2 header invalid: head_dim ({}) must be even for RoPE",
                head_dim
            ));
        }
        if self.ff_dim == 0 || self.ref_ch == 0 || self.n_mels == 0 {
            return Err("VOXFLOW2 header requires ff_dim, ref_ch, and n_mels > 0".to_string());
        }
        if self.conv_k == 0 || self.conv_k % 2 != 1 {
            return Err(format!(
                "VOXFLOW2 header invalid: conv_k ({}) must be odd and > 0",
                self.conv_k
            ));
        }
        if self.ref_blocks == 0 || self.ref_blocks > 32 {
            return Err(format!(
                "VOXFLOW2 header invalid: ref_blocks={} (expected 1..=32)",
                self.ref_blocks
            ));
        }
        if self.sample_rate == 0 || self.hop_length == 0 {
            return Err("VOXFLOW2 header requires sample_rate > 0 and hop_length > 0".to_string());
        }
        Ok(())
    }

    /// Default Sway Sampling coefficient for this model architecture:
    /// `-1.0` for `VOXFLOW3-128` (`n_mels >= 128`), `0.0` (exact linear schedule) for legacy `80-mel`.
    #[inline]
    pub fn default_sway_coef(&self) -> f32 {
        if self.n_mels >= 128 {
            FLOW3_DEFAULT_SWAY_COEF
        } else {
            0.0
        }
    }

    /// Default Sway Sampling coefficient accounting for refinement noise scale `refine_sigma`:
    /// `-1.0` whenever `self.n_mels >= 128` (`VOXFLOW3-128`) OR `refine_sigma >= 0.5`
    /// (full-noise reflow checkpoints such as `VOXFLOW2-REFLOW-GOLD` trained at `sigma = 1.0`),
    /// and `0.0` (exact legacy linear schedule) for `n_mels < 128 && refine_sigma < 0.5`.
    #[inline]
    pub fn default_sway_coef_for_sigma(&self, refine_sigma: f32) -> f32 {
        if self.n_mels >= 128 || (refine_sigma.is_finite() && refine_sigma >= 0.5) {
            FLOW3_DEFAULT_SWAY_COEF
        } else {
            0.0
        }
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    #[inline]
    pub fn dur_in_dim(&self) -> usize {
        3 * self.ph_dim + self.singer_dim + FLOW2_DUR_SCALARS
    }

    #[inline]
    pub fn cond_in_dim(&self) -> usize {
        3 * self.ph_dim + self.singer_dim + FLOW2_FRAME_SCALARS
    }

    #[inline]
    pub fn ref_in_dim(&self) -> usize {
        self.n_mels + TIME_EMB_DIM + self.n_mels + self.d_model + PROS_DIM
    }
}

/// Expression and synthesis controls for `VoxFlow2Model::infer_score`.
#[derive(Clone, Debug)]
pub struct Flow2Params {
    pub singer_id: usize,
    /// Optional continuous speaker-simplex blend `(singer_id, weight)` pairs.
    /// When empty, uses the exact zero-overhead `singer_slice(singer_id)` fast path.
    pub singer_blend: Vec<(usize, f32)>,
    pub seed: u64,
    pub breath: f32,
    pub tension: f32,
    /// Studio cleanliness control in `[0, 1]` (default `1.0` for dead-clean dry studio floor).
    pub clean_studio: f32,
    /// Number of RK2 Midpoint shallow-flow refinement steps (`0` = deterministic `base_mel` only).
    ///
    /// Default `0`: empirical `models/ursula_flow2_29_report.json` shows 8 RK2 steps regress
    /// Mel-L1 by `+0.118` all29 (`0.776 -> 0.894`, `+15.2%`) and `+0.134` refsynth
    /// (`0.509 -> 0.643`, `+26.3%`) while spending 16 refiner evaluations; callers can still
    /// explicitly pass `--refine-steps 8` (and future `VOXFLOW3` MeanFlow checkpoints will beat base).
    pub refine_steps: usize,
    /// Initial Gaussian noise scale for the shallow flow refiner (default `0.08`).
    pub refine_sigma: f32,
    /// Whether to apply the Duration Net scaling in `infer_score` (default `true`; set `false` for exact-duration notes).
    pub use_duration_net: bool,
}

impl Default for Flow2Params {
    fn default() -> Self {
        Self {
            singer_id: 0,
            singer_blend: Vec::new(),
            seed: 42,
            breath: 0.2,
            tension: 0.0,
            clean_studio: 1.0,
            refine_steps: 0,
            refine_sigma: 0.08,
            use_duration_net: true,
        }
    }
}

/// Continuous frame-rate timbre, 2D bilinear vowel, and pitch-curve morphing controls
/// for [`VoxFlow2Model::infer_score_with_morph`].
#[derive(Clone, Debug, PartialEq)]
pub struct MorphControl {
    /// Optional target singer blend ramped linearly from start `singer_blend` -> `singer_blend_end` across frames.
    pub singer_blend_end: Vec<(usize, f32)>,
    /// Optional continuous 2D bilinear vowel morph coordinate `(x, y)` in `[0, 1] x [0, 1]`
    /// interpolating the 4 anchor vowel phoneme embeddings:
    /// TL(0,0)="aa", TR(1,0)="iy", BL(0,1)="eh", BR(1,1)="uw".
    pub vowel_xy: Option<(f32, f32)>,
    /// Optional end coordinate for mid-note vowel glide `(x0,y0) -> (x1,y1)` across frames.
    pub vowel_xy_end: Option<(f32, f32)>,
    /// Blend factor `[0, 1]` between score phoneme embedding and bilinear vowel embedding
    /// (default `1.0` when `vowel_xy` is `Some`).
    pub vowel_xy_mix: f32,
    /// Smooth linear pitch-bend ramp in cents from start to end across voiced frames.
    pub pitch_bend_start_cents: f32,
    pub pitch_bend_end_cents: f32,
}

impl Default for MorphControl {
    fn default() -> Self {
        Self {
            singer_blend_end: Vec::new(),
            vowel_xy: None,
            vowel_xy_end: None,
            vowel_xy_mix: 1.0,
            pitch_bend_start_cents: 0.0,
            pitch_bend_end_cents: 0.0,
        }
    }
}

/// Compute normalized 2D bilinear vowel weights `[w_aa, w_iy, w_eh, w_uw]` for `(x, y)` clamped to `[0, 1]^2`:
/// TL(0,0)="aa", TR(1,0)="iy", BL(0,1)="eh", BR(1,1)="uw".
#[inline]
pub fn bilinear_vowel_weights(x: f32, y: f32) -> [f32; 4] {
    let cx = if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 };
    let cy = if y.is_finite() { y.clamp(0.0, 1.0) } else { 0.0 };
    let ix = 1.0 - cx;
    let iy = 1.0 - cy;
    [ix * iy, cx * iy, ix * cy, cx * cy]
}

/// Single RoPE Conformer block (Pre-LN Attention -> Pre-LN GLU Depthwise Conv -> Pre-LN GELU FFN).
#[derive(Clone, Debug)]
pub struct ConformerBlock {
    pub attn_norm: LayerNorm,
    pub qkv_proj: Linear,
    pub out_proj: Linear,
    pub conv_norm: LayerNorm,
    pub conv_pw1: Linear,
    pub conv_dw: DepthwiseConv1d,
    pub conv_ln: LayerNorm,
    pub conv_pw2: Linear,
    pub ffn_norm: LayerNorm,
    pub ffn_w1: Linear,
    pub ffn_w2: Linear,
}

impl ConformerBlock {
    pub fn read(
        data: &[u8],
        cursor: &mut usize,
        d_model: usize,
        ff_dim: usize,
        conv_k: usize,
    ) -> Result<Self, String> {
        let attn_norm = LayerNorm::read(data, cursor, d_model, FLOW2_LN_EPS)?;
        let qkv_proj = Linear::read(data, cursor, d_model, 3 * d_model)?;
        let out_proj = Linear::read(data, cursor, d_model, d_model)?;

        let conv_norm = LayerNorm::read(data, cursor, d_model, FLOW2_LN_EPS)?;
        let conv_pw1 = Linear::read(data, cursor, d_model, 2 * d_model)?;
        let conv_dw = DepthwiseConv1d::read(data, cursor, d_model, conv_k, conv_k / 2)?;
        let conv_ln = LayerNorm::read(data, cursor, d_model, FLOW2_LN_EPS)?;
        let conv_pw2 = Linear::read(data, cursor, d_model, d_model)?;

        let ffn_norm = LayerNorm::read(data, cursor, d_model, FLOW2_LN_EPS)?;
        let ffn_w1 = Linear::read(data, cursor, d_model, ff_dim)?;
        let ffn_w2 = Linear::read(data, cursor, ff_dim, d_model)?;

        Ok(Self {
            attn_norm,
            qkv_proj,
            out_proj,
            conv_norm,
            conv_pw1,
            conv_dw,
            conv_ln,
            conv_pw2,
            ffn_norm,
            ffn_w1,
            ffn_w2,
        })
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        self.attn_norm.write(out);
        self.qkv_proj.write(out);
        self.out_proj.write(out);

        self.conv_norm.write(out);
        self.conv_pw1.write(out);
        self.conv_dw.write(out);
        self.conv_ln.write(out);
        self.conv_pw2.write(out);

        self.ffn_norm.write(out);
        self.ffn_w1.write(out);
        self.ffn_w2.write(out);
    }

    /// Forward pass in-place on frame-major `h [T, d_model]`.
    #[allow(clippy::too_many_arguments)]
    fn forward_inplace(
        &self,
        #[cfg(any(not(target_os = "macos"), test))] packed: Option<&PackedConformerBlock>,
        #[cfg(all(target_os = "macos", not(test)))] packed: Option<&()>,
        dw_w_kc: &[f32],
        h: &mut [f32],
        t_frames: usize,
        n_heads: usize,
        rope_cos: &[f32],
        rope_sin: &[f32],
        scratch: &mut ConformerScratch,
    ) {
        let d_model = self.attn_norm.channels;
        let head_dim = d_model / n_heads;
        let half_dim = head_dim / 2;
        let ff_dim = self.ffn_w1.out_features;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let td = t_frames * d_model;
        let t3d = t_frames * 3 * d_model;
        let t2d = t_frames * 2 * d_model;
        let tff = t_frames * ff_dim;
        let ht = n_heads * t_frames;

        // --------------------------------------------------------------------
        // 1. Pre-LN RoPE Multi-Head Self-Attention + Residual
        // --------------------------------------------------------------------
        let norm_buf = &mut scratch.norm_buf[..td];
        let qkv = &mut scratch.qkv[..t3d];
        layer_norm_frame_major_into(&self.attn_norm, h, t_frames, norm_buf);
        #[cfg(any(not(target_os = "macos"), test))]
        linear_conformer_forward(
            &self.qkv_proj,
            packed.map(|p| &p.qkv_proj),
            norm_buf,
            t_frames,
            qkv,
        );
        #[cfg(all(target_os = "macos", not(test)))]
        {
            let _ = packed;
            linear_conformer_forward(&self.qkv_proj, norm_buf, t_frames, qkv);
        }

        // Unpack [T, 3*d_model] into head-major Q, K, V [n_heads, T, head_dim] and apply RoPE to Q & K.
        let q_heads = &mut scratch.q_heads[..td];
        let k_heads = &mut scratch.k_heads[..td];
        let v_heads = &mut scratch.v_heads[..td];
        let stride_qkv = 3 * d_model;
        for head in 0..n_heads {
            let h_off_in = head * head_dim;
            let h_off_out = head * t_frames * head_dim;
            for t in 0..t_frames {
                let src_base = t * stride_qkv;
                let dst_base = h_off_out + t * head_dim;
                let c_row = &rope_cos[t * half_dim..(t + 1) * half_dim];
                let s_row = &rope_sin[t * half_dim..(t + 1) * half_dim];

                let q_src = &qkv[src_base + h_off_in..src_base + h_off_in + head_dim];
                let k_src =
                    &qkv[src_base + d_model + h_off_in..src_base + d_model + h_off_in + head_dim];
                let v_src = &qkv
                    [src_base + 2 * d_model + h_off_in..src_base + 2 * d_model + h_off_in + head_dim];

                let q_dst = &mut q_heads[dst_base..dst_base + head_dim];
                let k_dst = &mut k_heads[dst_base..dst_base + head_dim];
                let v_dst = &mut v_heads[dst_base..dst_base + head_dim];

                for i in 0..half_dim {
                    let c = c_row[i];
                    let s = s_row[i];

                    let q0 = q_src[2 * i];
                    let q1 = q_src[2 * i + 1];
                    q_dst[2 * i] = q0 * c - q1 * s;
                    q_dst[2 * i + 1] = q0 * s + q1 * c;

                    let k0 = k_src[2 * i];
                    let k1 = k_src[2 * i + 1];
                    k_dst[2 * i] = k0 * c - k1 * s;
                    k_dst[2 * i + 1] = k0 * s + k1 * c;
                }
                v_dst.copy_from_slice(v_src);
            }
        }

        // AMX / NEON scaled dot-product attention -> frame-major ctx [T, d_model]
        let scores = &mut scratch.scores[..ht];
        let ctx_heads = &mut scratch.ctx_heads[..td];
        let ctx = &mut scratch.ctx[..td];
        multi_head_attention_into(
            q_heads,
            k_heads,
            v_heads,
            n_heads,
            t_frames,
            head_dim,
            scale,
            scores,
            ctx_heads,
            ctx,
        );

        let proj_out = &mut scratch.proj_out[..td];
        #[cfg(any(not(target_os = "macos"), test))]
        linear_conformer_forward(
            &self.out_proj,
            packed.map(|p| &p.out_proj),
            ctx,
            t_frames,
            proj_out,
        );
        #[cfg(all(target_os = "macos", not(test)))]
        linear_conformer_forward(&self.out_proj, ctx, t_frames, proj_out);
        for i in 0..td {
            h[i] += proj_out[i];
        }

        // --------------------------------------------------------------------
        // 2. Pre-LN GLU Depthwise Convolution + Residual
        // --------------------------------------------------------------------
        let pw1_out = &mut scratch.pw1_out[..t2d];
        let glu_out = &mut scratch.glu_out[..td];
        let dw_out = &mut scratch.dw_out[..td];
        layer_norm_frame_major_into(&self.conv_norm, h, t_frames, norm_buf);
        #[cfg(any(not(target_os = "macos"), test))]
        linear_conformer_forward(
            &self.conv_pw1,
            packed.map(|p| &p.conv_pw1),
            norm_buf,
            t_frames,
            pw1_out,
        );
        #[cfg(all(target_os = "macos", not(test)))]
        linear_conformer_forward(&self.conv_pw1, norm_buf, t_frames, pw1_out);

        // GLU: a = pw1[..d_model], b = pw1[d_model..2*d_model], u = a * sigmoid(b)
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            let c_vec16 = d_model & !15;
            let c_vec4 = d_model & !3;
            let src_p = pw1_out.as_ptr();
            let dst_p = glu_out.as_mut_ptr();
            // SAFETY: `pw1_out.len() == t_frames * 2 * d_model`, `glu_out.len() == t_frames * d_model`,
            // disjoint borrows, `c_vec16 <= c_vec4 <= d_model`, AdvSIMD/NEON mandatory on `aarch64`.
            unsafe {
                let one = vdupq_n_f32(1.0);
                for t in 0..t_frames {
                    let a_row = src_p.add(t * 2 * d_model);
                    let b_row = a_row.add(d_model);
                    let d_row = dst_p.add(t * d_model);
                    let mut c = 0usize;
                    while c < c_vec16 {
                        let a0 = vld1q_f32(a_row.add(c));
                        let a1 = vld1q_f32(a_row.add(c + 4));
                        let a2 = vld1q_f32(a_row.add(c + 8));
                        let a3 = vld1q_f32(a_row.add(c + 12));
                        let e0 = crate::nn::fast_exp_f32x4(vnegq_f32(vld1q_f32(b_row.add(c))));
                        let e1 = crate::nn::fast_exp_f32x4(vnegq_f32(vld1q_f32(b_row.add(c + 4))));
                        let e2 = crate::nn::fast_exp_f32x4(vnegq_f32(vld1q_f32(b_row.add(c + 8))));
                        let e3 = crate::nn::fast_exp_f32x4(vnegq_f32(vld1q_f32(b_row.add(c + 12))));
                        vst1q_f32(d_row.add(c), vdivq_f32(a0, vaddq_f32(one, e0)));
                        vst1q_f32(d_row.add(c + 4), vdivq_f32(a1, vaddq_f32(one, e1)));
                        vst1q_f32(d_row.add(c + 8), vdivq_f32(a2, vaddq_f32(one, e2)));
                        vst1q_f32(d_row.add(c + 12), vdivq_f32(a3, vaddq_f32(one, e3)));
                        c += 16;
                    }
                    while c < c_vec4 {
                        let a0 = vld1q_f32(a_row.add(c));
                        let e0 = crate::nn::fast_exp_f32x4(vnegq_f32(vld1q_f32(b_row.add(c))));
                        vst1q_f32(d_row.add(c), vdivq_f32(a0, vaddq_f32(one, e0)));
                        c += 4;
                    }
                    while c < d_model {
                        *d_row.add(c) = *a_row.add(c) * sigmoid(*b_row.add(c));
                        c += 1;
                    }
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        for t in 0..t_frames {
            let src = &pw1_out[t * 2 * d_model..(t + 1) * 2 * d_model];
            let dst = &mut glu_out[t * d_model..(t + 1) * d_model];
            for c in 0..d_model {
                dst[c] = src[c] * sigmoid(src[d_model + c]);
            }
        }

        self.conv_dw
            .forward_frame_major_with_wkc(glu_out, t_frames, dw_w_kc, dw_out);
        layer_norm_frame_major_inplace(&self.conv_ln, dw_out, t_frames);
        silu_inplace(dw_out);
        #[cfg(any(not(target_os = "macos"), test))]
        linear_conformer_forward(
            &self.conv_pw2,
            packed.map(|p| &p.conv_pw2),
            dw_out,
            t_frames,
            proj_out,
        );
        #[cfg(all(target_os = "macos", not(test)))]
        linear_conformer_forward(&self.conv_pw2, dw_out, t_frames, proj_out);
        for i in 0..td {
            h[i] += proj_out[i];
        }

        // --------------------------------------------------------------------
        // 3. Pre-LN GELU-tanh FFN + Residual
        // --------------------------------------------------------------------
        let ffn_hidden = &mut scratch.ffn_hidden[..tff];
        layer_norm_frame_major_into(&self.ffn_norm, h, t_frames, norm_buf);
        #[cfg(any(not(target_os = "macos"), test))]
        linear_conformer_forward(
            &self.ffn_w1,
            packed.map(|p| &p.ffn_w1),
            norm_buf,
            t_frames,
            ffn_hidden,
        );
        #[cfg(all(target_os = "macos", not(test)))]
        linear_conformer_forward(&self.ffn_w1, norm_buf, t_frames, ffn_hidden);
        gelu_tanh_inplace(ffn_hidden);
        #[cfg(any(not(target_os = "macos"), test))]
        linear_conformer_forward(
            &self.ffn_w2,
            packed.map(|p| &p.ffn_w2),
            ffn_hidden,
            t_frames,
            proj_out,
        );
        #[cfg(all(target_os = "macos", not(test)))]
        linear_conformer_forward(&self.ffn_w2, ffn_hidden, t_frames, proj_out);
        for i in 0..td {
            h[i] += proj_out[i];
        }
    }
}

#[inline]
fn ensure_vec_len(v: &mut Vec<f32>, need: usize) {
    if v.len() < need {
        v.resize(need, 0.0);
    }
}

#[derive(Default)]
struct ConformerScratch {
    h: Vec<f32>,
    pros_tm: Vec<f32>,
    base_in: Vec<f32>,
    base_mel_tm: Vec<f32>,
    norm_buf: Vec<f32>,
    qkv: Vec<f32>,
    q_heads: Vec<f32>,
    k_heads: Vec<f32>,
    v_heads: Vec<f32>,
    scores: Vec<f32>,
    ctx_heads: Vec<f32>,
    ctx: Vec<f32>,
    proj_out: Vec<f32>,
    pw1_out: Vec<f32>,
    glu_out: Vec<f32>,
    dw_out: Vec<f32>,
    ffn_hidden: Vec<f32>,
}

impl ConformerScratch {
    fn ensure_capacity(
        &mut self,
        t_frames: usize,
        d_model: usize,
        n_heads: usize,
        ff_dim: usize,
        n_mels: usize,
    ) {
        let td = t_frames * d_model;
        ensure_vec_len(&mut self.h, td);
        ensure_vec_len(&mut self.pros_tm, t_frames * PROS_DIM);
        ensure_vec_len(&mut self.base_in, t_frames * (d_model + PROS_DIM));
        ensure_vec_len(&mut self.base_mel_tm, t_frames * n_mels);
        ensure_vec_len(&mut self.norm_buf, td);
        ensure_vec_len(&mut self.qkv, t_frames * 3 * d_model);
        ensure_vec_len(&mut self.q_heads, td);
        ensure_vec_len(&mut self.k_heads, td);
        ensure_vec_len(&mut self.v_heads, td);
        ensure_vec_len(&mut self.scores, n_heads * t_frames);
        ensure_vec_len(&mut self.ctx_heads, td);
        ensure_vec_len(&mut self.ctx, td);
        ensure_vec_len(&mut self.proj_out, td);
        ensure_vec_len(&mut self.pw1_out, t_frames * 2 * d_model);
        ensure_vec_len(&mut self.glu_out, td);
        ensure_vec_len(&mut self.dw_out, td);
        ensure_vec_len(&mut self.ffn_hidden, t_frames * ff_dim);
    }
}

thread_local! {
    static FLOW2_ARENA: RefCell<ConformerScratch> = RefCell::new(ConformerScratch::default());
}

struct CachedConformerDwWkc {
    d_model: usize,
    conv_k: usize,
    n_layers: usize,
    raw_weights: Vec<f32>,
    w_kc_all: Vec<f32>,
}

impl CachedConformerDwWkc {
    fn matches(&self, d_model: usize, conv_k: usize, layers: &[ConformerBlock]) -> bool {
        if self.d_model != d_model || self.conv_k != conv_k || self.n_layers != layers.len() {
            return false;
        }
        let kc_len = conv_k * d_model;
        if self.raw_weights.len() != layers.len() * kc_len {
            return false;
        }
        for (li, layer) in layers.iter().enumerate() {
            let w = &layer.conv_dw.weight;
            if w.len() != kc_len {
                return false;
            }
            let cached = &self.raw_weights[li * kc_len..(li + 1) * kc_len];
            if !cached
                .iter()
                .zip(w.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
            {
                return false;
            }
        }
        true
    }

    fn build(d_model: usize, conv_k: usize, layers: &[ConformerBlock]) -> Self {
        let kc_len = conv_k * d_model;
        let mut raw_weights = Vec::with_capacity(layers.len() * kc_len);
        let mut w_kc_all = vec![0.0f32; layers.len() * kc_len];
        for (li, layer) in layers.iter().enumerate() {
            raw_weights.extend_from_slice(&layer.conv_dw.weight);
            let dst = &mut w_kc_all[li * kc_len..(li + 1) * kc_len];
            layer.conv_dw.transpose_w_kc(dst);
        }
        Self {
            d_model,
            conv_k,
            n_layers: layers.len(),
            raw_weights,
            w_kc_all,
        }
    }
}

/// Thread-safe bounded cache of pre-transposed Conformer `conv_dw` `w_kc [K, C]` weights
/// verified bit-exact (eliminates 6× per-call depthwise kernel transposes).
fn get_or_build_conformer_dw_wkc(
    d_model: usize,
    conv_k: usize,
    layers: &[ConformerBlock],
) -> Arc<CachedConformerDwWkc> {
    static CACHE: OnceLock<Mutex<Vec<Arc<CachedConformerDwWkc>>>> = OnceLock::new();
    const MAX_ENTRIES: usize = 4;

    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard
            .iter()
            .find(|entry| entry.matches(d_model, conv_k, layers))
        {
            return Arc::clone(hit);
        }
    }

    let built = Arc::new(CachedConformerDwWkc::build(d_model, conv_k, layers));
    if let Ok(mut guard) = cache.lock() {
        if let Some(hit) = guard
            .iter()
            .find(|entry| entry.matches(d_model, conv_k, layers))
        {
            return Arc::clone(hit);
        }
        if guard.len() >= MAX_ENTRIES {
            guard.remove(0);
        }
        guard.push(Arc::clone(&built));
    }
    built
}

struct CachedRopeTable {
    head_dim: usize,
    theta_bits: u32,
    max_frames: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

/// Thread-safe bounded cache of precomputed RoPE `(cos, sin)` tables (`max_len <= 4096`),
/// eliminating per-call `T * head_dim / 2` `sin`/`cos` evaluations.
fn get_or_build_rope_table(t_frames: usize, head_dim: usize, theta: f32) -> Arc<CachedRopeTable> {
    static CACHE: OnceLock<Mutex<Vec<Arc<CachedRopeTable>>>> = OnceLock::new();
    const MAX_ENTRIES: usize = 4;
    const MAX_CACHED_ROPE_FRAMES: usize = 4096;

    let theta_bits = theta.to_bits();
    if t_frames > MAX_CACHED_ROPE_FRAMES {
        let (cos, sin) = precompute_rope(t_frames, head_dim, theta);
        return Arc::new(CachedRopeTable {
            head_dim,
            theta_bits,
            max_frames: t_frames,
            cos,
            sin,
        });
    }

    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.iter().find(|e| {
            e.head_dim == head_dim && e.theta_bits == theta_bits && e.max_frames >= t_frames
        }) {
            return Arc::clone(hit);
        }
    }

    let cap_frames = t_frames
        .next_power_of_two()
        .clamp(256, MAX_CACHED_ROPE_FRAMES);
    let (cos, sin) = precompute_rope(cap_frames, head_dim, theta);
    let built = Arc::new(CachedRopeTable {
        head_dim,
        theta_bits,
        max_frames: cap_frames,
        cos,
        sin,
    });
    if let Ok(mut guard) = cache.lock() {
        if let Some(slot) = guard
            .iter_mut()
            .find(|e| e.head_dim == head_dim && e.theta_bits == theta_bits)
        {
            if slot.max_frames >= t_frames {
                return Arc::clone(slot);
            }
            *slot = Arc::clone(&built);
            return built;
        }
        if guard.len() >= MAX_ENTRIES {
            guard.remove(0);
        }
        guard.push(Arc::clone(&built));
    }
    built
}

/// Pure-Rust `VOXFLOW2` Shallow-Diffusion RoPE Conformer acoustic & prosody model.
#[derive(Clone, Debug)]
pub struct VoxFlow2Model {
    pub header: VoxFlow2Header,
    pub mel_mean: Vec<f32>,    // [n_mels]
    pub mel_std: Vec<f32>,     // [n_mels]
    pub singer_emb: Vec<f32>,  // [n_singers * singer_dim]
    pub phoneme_emb: Vec<f32>, // [n_phonemes * ph_dim]
    // Duration Net
    pub dur_in: Conv1d,                   // dur_in_dim -> 128, k=3, pad=1
    pub dur_blocks: Vec<DilatedResBlock>, // 2 x DilatedResBlock(128, k=3, d=1)
    pub dur_out: Conv1d,                  // 128 -> 1, k=1
    // RoPE Conformer Backbone
    pub in_proj: Linear,             // cond_in_dim -> d_model
    pub in_norm: LayerNorm,          // LN(d_model, eps=1e-5)
    pub layers: Vec<ConformerBlock>, // n_layers blocks
    pub enc_norm: LayerNorm,         // LN(d_model, eps=1e-5)
    // Prosody & Base-Mel Heads
    pub pros_head: Linear,     // d_model -> 3
    pub base_mel_head: Linear, // d_model + 3 -> n_mels
    // Shallow Flow Refiner
    pub ref_in: Conv1d,                   // ref_in_dim -> ref_ch, k=1
    pub ref_blocks: Vec<DilatedResBlock>, // 4 x DilatedResBlock(ref_ch, k=5, d=[1,2,4,1])
    pub ref_out: Conv1d,                  // ref_ch -> n_mels, k=1
}

impl VoxFlow2Model {
    /// Load a `VOXFLOW2` binary model from disk.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let data = fs::read(path.as_ref())
            .map_err(|e| format!("failed to read VOXFLOW2 file {:?}: {}", path.as_ref(), e))?;
        Self::from_bytes(&data)
    }

    /// Parse a `VOXFLOW2` binary buffer in exact sequential order.
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < VOXFLOW2_HEADER_BYTES {
            return Err(format!(
                "VOXFLOW2 buffer too short: {} bytes (need >= {})",
                data.len(),
                VOXFLOW2_HEADER_BYTES
            ));
        }
        if &data[0..8] != VOXFLOW2_MAGIC {
            return Err(format!(
                "invalid VOXFLOW2 magic: {:?} (expected {:?})",
                &data[0..8],
                VOXFLOW2_MAGIC
            ));
        }

        let mut cur = 8usize;
        let header = VoxFlow2Header {
            n_singers: read_u32(data, &mut cur)? as usize,
            n_phonemes: read_u32(data, &mut cur)? as usize,
            singer_dim: read_u32(data, &mut cur)? as usize,
            ph_dim: read_u32(data, &mut cur)? as usize,
            d_model: read_u32(data, &mut cur)? as usize,
            n_heads: read_u32(data, &mut cur)? as usize,
            ff_dim: read_u32(data, &mut cur)? as usize,
            conv_k: read_u32(data, &mut cur)? as usize,
            n_layers: read_u32(data, &mut cur)? as usize,
            ref_ch: read_u32(data, &mut cur)? as usize,
            ref_blocks: read_u32(data, &mut cur)? as usize,
            n_mels: read_u32(data, &mut cur)? as usize,
            sample_rate: read_u32(data, &mut cur)? as usize,
            hop_length: read_u32(data, &mut cur)? as usize,
        };
        debug_assert_eq!(cur, VOXFLOW2_HEADER_BYTES);
        header.validate()?;

        let mel_mean = read_f32_vec(data, &mut cur, header.n_mels)?;
        let mel_std = read_f32_vec(data, &mut cur, header.n_mels)?;
        let singer_emb = read_f16_vec(data, &mut cur, header.n_singers * header.singer_dim)?;
        let phoneme_emb = read_f16_vec(data, &mut cur, header.n_phonemes * header.ph_dim)?;

        // Duration Net: dur_in_dim -> 128 (k=3, p=1) -> 2x DurResBlock(128, k=3, d=1) -> 1 (k=1)
        let dur_in_dim = header.dur_in_dim();
        let dur_in = Conv1d::read(data, &mut cur, dur_in_dim, FLOW2_DUR_CH, 3, 1, 1, 1)?;
        let mut dur_blocks = Vec::with_capacity(FLOW2_DUR_BLOCKS);
        for _ in 0..FLOW2_DUR_BLOCKS {
            dur_blocks.push(DilatedResBlock::read(data, &mut cur, FLOW2_DUR_CH, 3, 1)?);
        }
        let dur_out = Conv1d::read(data, &mut cur, FLOW2_DUR_CH, 1, 1, 1, 0, 1)?;

        // Conformer Input
        let cond_in_dim = header.cond_in_dim();
        let in_proj = Linear::read(data, &mut cur, cond_in_dim, header.d_model)?;
        let in_norm = LayerNorm::read(data, &mut cur, header.d_model, FLOW2_LN_EPS)?;

        // Conformer Backbone (bound untrusted header count before preallocation)
        const MAX_FLOW2_LAYERS: usize = 128;
        if header.n_layers > MAX_FLOW2_LAYERS {
            return Err(format!(
                "VOXFLOW2 n_layers {} exceeds safety cap {}",
                header.n_layers, MAX_FLOW2_LAYERS
            ));
        }
        let min_layer_bytes = header.d_model.saturating_mul(2);
        let rem_bytes = data.len().saturating_sub(cur);
        if min_layer_bytes > 0 && header.n_layers > rem_bytes / min_layer_bytes {
            return Err(format!(
                "VOXFLOW2 n_layers {} exceeds remaining {} bytes",
                header.n_layers, rem_bytes
            ));
        }
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(header.n_layers)
            .map_err(|_| format!("VOXFLOW2 failed to allocate {} layers", header.n_layers))?;
        for _ in 0..header.n_layers {
            layers.push(ConformerBlock::read(
                data,
                &mut cur,
                header.d_model,
                header.ff_dim,
                header.conv_k,
            )?);
        }
        let enc_norm = LayerNorm::read(data, &mut cur, header.d_model, FLOW2_LN_EPS)?;

        // Prosody & Base-Mel Heads
        let pros_head = Linear::read(data, &mut cur, header.d_model, PROS_DIM)?;
        let base_mel_head = Linear::read(data, &mut cur, header.d_model + PROS_DIM, header.n_mels)?;

        // Shallow / Full-Noise Flow Refiner
        let ref_in_dim = header.ref_in_dim();
        let ref_in = Conv1d::read(data, &mut cur, ref_in_dim, header.ref_ch, 1, 1, 0, 1)?;
        let ref_dils = ref_dilations_for(header.ref_blocks);
        let mut ref_blocks = Vec::with_capacity(header.ref_blocks);
        for d in ref_dils {
            ref_blocks.push(DilatedResBlock::read(data, &mut cur, header.ref_ch, 5, d)?);
        }
        let ref_out = Conv1d::read(data, &mut cur, header.ref_ch, header.n_mels, 1, 1, 0, 1)?;

        if cur != data.len() {
            return Err(format!(
                "VOXFLOW2 trailing bytes: parsed {} bytes, file has {} bytes",
                cur,
                data.len()
            ));
        }

        Ok(Self {
            header,
            mel_mean,
            mel_std,
            singer_emb,
            phoneme_emb,
            dur_in,
            dur_blocks,
            dur_out,
            in_proj,
            in_norm,
            layers,
            enc_norm,
            pros_head,
            base_mel_head,
            ref_in,
            ref_blocks,
            ref_out,
        })
    }

    /// Serialize this model to exact `VOXFLOW2` binary format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(VOXFLOW2_MAGIC);
        let h = &self.header;
        for &v in &[
            h.n_singers as u32,
            h.n_phonemes as u32,
            h.singer_dim as u32,
            h.ph_dim as u32,
            h.d_model as u32,
            h.n_heads as u32,
            h.ff_dim as u32,
            h.conv_k as u32,
            h.n_layers as u32,
            h.ref_ch as u32,
            h.ref_blocks as u32,
            h.n_mels as u32,
            h.sample_rate as u32,
            h.hop_length as u32,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        debug_assert_eq!(out.len(), VOXFLOW2_HEADER_BYTES);

        write_f32_slice(&mut out, &self.mel_mean);
        write_f32_slice(&mut out, &self.mel_std);
        write_f16_slice(&mut out, &self.singer_emb);
        write_f16_slice(&mut out, &self.phoneme_emb);

        self.dur_in.write(&mut out);
        for blk in &self.dur_blocks {
            blk.write(&mut out);
        }
        self.dur_out.write(&mut out);

        self.in_proj.write(&mut out);
        self.in_norm.write(&mut out);
        for layer in &self.layers {
            layer.write(&mut out);
        }
        self.enc_norm.write(&mut out);

        self.pros_head.write(&mut out);
        self.base_mel_head.write(&mut out);

        self.ref_in.write(&mut out);
        for blk in &self.ref_blocks {
            blk.write(&mut out);
        }
        self.ref_out.write(&mut out);

        out
    }

    #[inline]
    fn singer_slice(&self, singer_id: usize) -> &[f32] {
        let id = singer_id.min(self.header.n_singers.saturating_sub(1));
        let d = self.header.singer_dim;
        &self.singer_emb[id * d..(id + 1) * d]
    }

    /// Resolve the active singer embedding vector from `fallback_id` and optional `blend`.
    /// - When `blend` is empty, borrows `self.singer_slice(fallback_id)` directly (zero allocation, bit-exact).
    /// - Clamps weights `>= 0.0` and skips non-finite weights; falls back to `fallback_id` if total weight `<= 1e-9`.
    /// - When exactly one finite positive weight is active, borrows that singer's slice directly for bit-exact parity.
    pub fn resolve_singer_embedding<'a>(
        &'a self,
        fallback_id: usize,
        blend: &[(usize, f32)],
    ) -> std::borrow::Cow<'a, [f32]> {
        if blend.is_empty() {
            return std::borrow::Cow::Borrowed(self.singer_slice(fallback_id));
        }

        let mut total_w = 0.0f64;
        let mut active_count = 0usize;
        let mut last_active_id = fallback_id;
        for &(id, w) in blend {
            if w.is_finite() && w > 0.0 {
                total_w += w as f64;
                active_count += 1;
                last_active_id = id;
            }
        }
        if !total_w.is_finite() || total_w <= 1e-9 {
            return std::borrow::Cow::Borrowed(self.singer_slice(fallback_id));
        }
        if active_count == 1 {
            return std::borrow::Cow::Borrowed(self.singer_slice(last_active_id));
        }

        let d = self.header.singer_dim;
        let mut out = vec![0.0f32; d];
        for &(id, w) in blend {
            if w.is_finite() && w > 0.0 {
                let scale = ((w as f64) / total_w) as f32;
                let s = self.singer_slice(id);
                for c in 0..d {
                    out[c] += scale * s[c];
                }
            }
        }
        std::borrow::Cow::Owned(out)
    }

    #[inline]
    fn phoneme_slice(&self, ph_id: usize) -> &[f32] {
        let id = ph_id.min(self.header.n_phonemes.saturating_sub(1));
        let d = self.header.ph_dim;
        &self.phoneme_emb[id * d..(id + 1) * d]
    }

    /// Run `VOXFLOW2` Duration Net on channel-major `[dur_in_dim, N_ph]`, returning `exp(clamp(out, -0.8, 0.8))`.
    pub fn predict_duration_scales(&self, dur_feats: &[f32], n_ph: usize) -> Vec<f32> {
        if n_ph == 0 {
            return Vec::new();
        }
        let (mut h, _) = self.dur_in.forward(dur_feats, n_ph);
        silu_inplace(&mut h);
        for blk in &self.dur_blocks {
            h = blk.forward(&h, n_ph);
        }
        let (raw, _) = self.dur_out.forward(&h, n_ph);
        raw.into_iter().map(|v| v.clamp(-0.8, 0.8).exp()).collect()
    }

    /// Direct inference from pre-built frame conditioning features `frame_feats` in channel-major
    /// layout `[cond_in_dim, n_frames]` (`cond_in_dim = 3*ph_dim + singer_dim + 11`, matching
    /// `VOXFLOW1` and `parity_frame_feats.bin`) and `score_f0_hz [n_frames]`.
    ///
    /// Runs:
    /// 1. Transpose `[cond_in_dim, T]` -> `[T, cond_in_dim]`, then `in_proj` + `in_norm`
    /// 2. `n_layers` RoPE Conformer blocks (`theta = 10000.0`)
    /// 3. `enc_norm` -> `pros_head` (`[3, T]`) -> `base_mel_head` (`[n_mels, T]`)
    /// 4. `refine_steps`-step Midpoint (RK2) Shallow Flow Refiner (skipped with `r = 0` when `refine_steps == 0`)
    /// 5. Denormalization `(base_mel_norm + r) * mel_std.max(1e-5) + mel_mean` + F0/UV decode.
    pub fn infer_frame_feats(
        &self,
        frame_feats: &[f32],
        score_f0_hz: &[f32],
        n_frames: usize,
        seed: u64,
        refine_steps: usize,
        refine_sigma: f32,
        x0_override: Option<&[f32]>,
    ) -> Result<FlowOutput, String> {
        self.infer_frame_feats_with_sway(
            frame_feats,
            score_f0_hz,
            n_frames,
            seed,
            refine_steps,
            refine_sigma,
            x0_override,
            self.header.default_sway_coef_for_sigma(refine_sigma),
        )
    }

    /// Direct inference from channel-major `[cond_in_dim, n_frames]` conditioning with an
    /// explicit F5-TTS Sway Sampling coefficient (`0.0` = exact legacy linear schedule,
    /// `-1.0` = `VOXFLOW3-128` Sway schedule).
    #[allow(clippy::too_many_arguments)]
    pub fn infer_frame_feats_with_sway(
        &self,
        frame_feats: &[f32],
        score_f0_hz: &[f32],
        n_frames: usize,
        seed: u64,
        refine_steps: usize,
        refine_sigma: f32,
        x0_override: Option<&[f32]>,
        sway_coef: f32,
    ) -> Result<FlowOutput, String> {
        if n_frames == 0 {
            return Err("infer_frame_feats requires n_frames > 0".to_string());
        }
        let cond_in_dim = self.header.cond_in_dim();
        let expected_ff = cond_in_dim * n_frames;
        if frame_feats.len() != expected_ff {
            return Err(format!(
                "frame_feats length mismatch: got {}, expected {} ({} dims x {} frames)",
                frame_feats.len(),
                expected_ff,
                cond_in_dim,
                n_frames
            ));
        }
        let frame_feats_tm = transpose_channel_to_frame(frame_feats, cond_in_dim, n_frames);
        self.infer_frame_feats_frame_major_with_sway(
            &frame_feats_tm,
            score_f0_hz,
            n_frames,
            seed,
            refine_steps,
            refine_sigma,
            x0_override,
            sway_coef,
        )
    }

    /// Direct inference from pre-built frame conditioning features in frame-major layout
    /// `[n_frames, cond_in_dim]`.
    pub fn infer_frame_feats_frame_major(
        &self,
        frame_feats: &[f32],
        score_f0_hz: &[f32],
        n_frames: usize,
        seed: u64,
        refine_steps: usize,
        refine_sigma: f32,
        x0_override: Option<&[f32]>,
    ) -> Result<FlowOutput, String> {
        self.infer_frame_feats_frame_major_with_sway(
            frame_feats,
            score_f0_hz,
            n_frames,
            seed,
            refine_steps,
            refine_sigma,
            x0_override,
            self.header.default_sway_coef_for_sigma(refine_sigma),
        )
    }

    /// Direct inference from frame-major `[n_frames, cond_in_dim]` conditioning with explicit
    /// Sway Sampling coefficient `sway_coef` (`0.0` = bit-identical legacy linear schedule).
    #[allow(clippy::too_many_arguments)]
    pub fn infer_frame_feats_frame_major_with_sway(
        &self,
        frame_feats: &[f32],
        score_f0_hz: &[f32],
        n_frames: usize,
        seed: u64,
        refine_steps: usize,
        refine_sigma: f32,
        x0_override: Option<&[f32]>,
        sway_coef: f32,
    ) -> Result<FlowOutput, String> {
        if n_frames == 0 {
            return Err("infer_frame_feats requires n_frames > 0".to_string());
        }
        let cond_in_dim = self.header.cond_in_dim();
        let expected_ff = cond_in_dim * n_frames;
        if frame_feats.len() != expected_ff {
            return Err(format!(
                "frame_feats length mismatch: got {}, expected {} ({} frames x {} dims)",
                frame_feats.len(),
                expected_ff,
                n_frames,
                cond_in_dim
            ));
        }
        if score_f0_hz.len() != n_frames {
            return Err(format!(
                "score_f0_hz length mismatch: got {}, expected {}",
                score_f0_hz.len(),
                n_frames
            ));
        }

        let d_model = self.header.d_model;
        let n_heads = self.header.n_heads;
        let head_dim = self.header.head_dim();
        let n_mels = self.header.n_mels;

        if let Some(x0) = x0_override {
            if x0.len() != n_mels * n_frames {
                return Err(format!(
                    "x0_override length mismatch: got {}, expected {} ({} mels x {} frames)",
                    x0.len(),
                    n_mels * n_frames,
                    n_mels,
                    n_frames
                ));
            }
        }

        // On macOS, Apple Silicon AMX consumes raw row-major Linear weights directly with ZERO
        // weight fingerprinting, ZERO Mutex lookup, and ZERO OC8 packing; non-macOS keeps the
        // cached OC8 packed NEON path 100% intact.
        #[cfg(not(target_os = "macos"))]
        let conformer_pack = get_or_build_conformer_pack(self);

        // Cached RoPE tables and pre-transposed Conformer `dwconv` `w_kc` weights
        // (eliminates per-call trig recomputation and 6× depthwise weight transposes).
        let rope_tab = get_or_build_rope_table(n_frames, head_dim, FLOW2_ROPE_THETA);
        let half_dim = head_dim / 2;
        let rope_cos = &rope_tab.cos[..n_frames * half_dim];
        let rope_sin = &rope_tab.sin[..n_frames * half_dim];
        let dw_cache = get_or_build_conformer_dw_wkc(d_model, self.header.conv_k, &self.layers);
        let dw_kc_len = self.header.conv_k * d_model;

        // Run Conformer + Heads inside thread-local `FLOW2_ARENA` (zero per-call 17-Vec allocs).
        let (prosody, mel) = FLOW2_ARENA.with(|cell| {
            let mut scratch = cell.borrow_mut();
            scratch.ensure_capacity(n_frames, d_model, n_heads, self.header.ff_dim, n_mels);

            let td = n_frames * d_model;
            let mut h_owned = std::mem::take(&mut scratch.h);
            let h = &mut h_owned[..td];

            // 1. Conformer Input projection + LayerNorm: [T, cond_in_dim] -> [T, d_model]
            #[cfg(not(target_os = "macos"))]
            linear_conformer_forward(
                &self.in_proj,
                Some(&conformer_pack.in_proj),
                frame_feats,
                n_frames,
                h,
            );
            #[cfg(all(target_os = "macos", test))]
            linear_conformer_forward(&self.in_proj, None, frame_feats, n_frames, h);
            #[cfg(all(target_os = "macos", not(test)))]
            linear_conformer_forward(&self.in_proj, frame_feats, n_frames, h);
            layer_norm_frame_major_inplace(&self.in_norm, h, n_frames);

            // 2. Run n_layers ConformerBlocks using cached RoPE & dwconv `w_kc`
            for (idx, layer) in self.layers.iter().enumerate() {
                #[cfg(not(target_os = "macos"))]
                let blk_pack = Some(&conformer_pack.layers[idx]);
                #[cfg(target_os = "macos")]
                let blk_pack = None;
                let dw_w_kc = &dw_cache.w_kc_all[idx * dw_kc_len..(idx + 1) * dw_kc_len];
                layer.forward_inplace(
                    blk_pack,
                    dw_w_kc,
                    h,
                    n_frames,
                    n_heads,
                    rope_cos,
                    rope_sin,
                    &mut scratch,
                );
            }

            // 3. Final encoder LayerNorm -> Prosody Head -> Base-Mel Head
            layer_norm_frame_major_inplace(&self.enc_norm, h, n_frames);
            let enc_h: &[f32] = h; // [T, d_model]

            let scratch_ref = &mut *scratch;
            let pros_len = n_frames * PROS_DIM;
            let pros_tm = &mut scratch_ref.pros_tm[..pros_len];
            #[cfg(not(target_os = "macos"))]
            linear_conformer_forward(
                &self.pros_head,
                Some(&conformer_pack.pros_head),
                enc_h,
                n_frames,
                pros_tm,
            );
            #[cfg(all(target_os = "macos", test))]
            linear_conformer_forward(&self.pros_head, None, enc_h, n_frames, pros_tm);
            #[cfg(all(target_os = "macos", not(test)))]
            linear_conformer_forward(&self.pros_head, enc_h, n_frames, pros_tm);

            // Concatenate [enc_h, pros_tm] per frame -> [T, d_model + 3]
            let base_in_dim = d_model + PROS_DIM;
            let base_in = &mut scratch_ref.base_in[..n_frames * base_in_dim];
            for t in 0..n_frames {
                let dst = &mut base_in[t * base_in_dim..(t + 1) * base_in_dim];
                dst[0..d_model].copy_from_slice(&enc_h[t * d_model..(t + 1) * d_model]);
                dst[d_model..base_in_dim]
                    .copy_from_slice(&pros_tm[t * PROS_DIM..(t + 1) * PROS_DIM]);
            }
            let base_mel_tm = &mut scratch_ref.base_mel_tm[..n_frames * n_mels];
            #[cfg(not(target_os = "macos"))]
            linear_conformer_forward(
                &self.base_mel_head,
                Some(&conformer_pack.base_mel_head),
                base_in,
                n_frames,
                base_mel_tm,
            );
            #[cfg(all(target_os = "macos", test))]
            linear_conformer_forward(&self.base_mel_head, None, base_in, n_frames, base_mel_tm);
            #[cfg(all(target_os = "macos", not(test)))]
            linear_conformer_forward(&self.base_mel_head, base_in, n_frames, base_mel_tm);

            // Transpose prosody [3, T] for FlowOutput and prosody_to_f0
            let prosody = transpose_frame_to_channel(pros_tm, n_frames, PROS_DIM);

            // 4. Midpoint (RK2) Shallow Flow Refiner (zero-alloc frame-major [T, C] scratch arena
            //    + fused k=5 register-accumulated NEON Conv1d + contiguous LayerNorm).
            let mut mel = vec![0.0f32; n_mels * n_frames];
            if refine_steps == 0 {
                for m in 0..n_mels {
                    let std = self.mel_std[m].max(1e-5);
                    let mean = self.mel_mean[m];
                    let base = m * n_frames;
                    for t in 0..n_frames {
                        mel[base + t] = base_mel_tm[t * n_mels + m] * std + mean;
                    }
                }
            } else {
                // Preserve exact channel-major RNG draw order for deterministic parity with prior runs.
                let mut r_fm = if let Some(x0) = x0_override {
                    transpose_channel_to_frame(x0, n_mels, n_frames)
                } else {
                    let mut rng = Rng::new(seed ^ 0xA5A5_5A5A_1357_9BDF);
                    let mut buf = vec![0.0f32; n_mels * n_frames];
                    for v in buf.iter_mut() {
                        *v = rng.randn() * refine_sigma;
                    }
                    transpose_channel_to_frame(&buf, n_mels, n_frames)
                };

                let ref_in_dim = self.header.ref_in_dim();
                let ref_ch = self.header.ref_ch;
                let mut arena =
                    RefinerArena::new(n_frames, ref_in_dim, ref_ch, n_mels, &self.ref_blocks);

                // Populate static frame-major conditioning slice:
                // [r_t (n_mels), t_emb (16), base_mel_norm (n_mels), enc_h (d_model), prosody (3)]
                let t_emb_off = n_mels;
                let base_off = n_mels + TIME_EMB_DIM;
                let enc_off = base_off + n_mels;
                let pros_off = enc_off + d_model;
                for t in 0..n_frames {
                    let row = &mut arena.ref_inp_fm[t * ref_in_dim..(t + 1) * ref_in_dim];
                    row[base_off..base_off + n_mels]
                        .copy_from_slice(&base_mel_tm[t * n_mels..(t + 1) * n_mels]);
                    row[enc_off..enc_off + d_model]
                        .copy_from_slice(&enc_h[t * d_model..(t + 1) * d_model]);
                    row[pros_off..pros_off + PROS_DIM]
                        .copy_from_slice(&pros_tm[t * PROS_DIM..(t + 1) * PROS_DIM]);
                }

                let sway = if sway_coef.is_finite() {
                    sway_coef
                } else {
                    0.0
                };
                let n_f = refine_steps as f32;
                let lin_dt = 1.0f32 / n_f;
                let lin_half_dt = 0.5 * lin_dt;

                for step in 0..refine_steps {
                    let (t0, dt, half_dt, t_mid) = if sway == 0.0 {
                        let t0 = (step as f32) * lin_dt;
                        (t0, lin_dt, lin_half_dt, t0 + lin_half_dt)
                    } else {
                        let t0 = if step == 0 {
                            0.0
                        } else {
                            sway_time((step as f32) / n_f, sway)
                        };
                        let t1 = if step + 1 == refine_steps {
                            1.0
                        } else {
                            sway_time(((step + 1) as f32) / n_f, sway)
                        };
                        let dt = t1 - t0;
                        let half_dt = 0.5 * dt;
                        let t_mid = 0.5 * (t0 + t1);
                        (t0, dt, half_dt, t_mid)
                    };

                    self.eval_refiner_fm(&mut arena, &r_fm, t0, t_emb_off, n_frames, n_mels);
                    for i in 0..r_fm.len() {
                        arena.r_mid_fm[i] = r_fm[i] + half_dt * arena.vel_fm[i];
                    }

                    // Copy r_mid_fm out of arena? No, swap via separate ref: split borrow via dedicated fields.
                    self.eval_refiner_fm_mid(&mut arena, t_mid, t_emb_off, n_frames, n_mels);
                    for i in 0..r_fm.len() {
                        r_fm[i] += dt * arena.vel_fm[i];
                    }
                }

                // 5. Denormalize directly from frame-major (base_mel_tm + r_fm) into channel-major mel.
                for m in 0..n_mels {
                    let std = self.mel_std[m].max(1e-5);
                    let mean = self.mel_mean[m];
                    let base = m * n_frames;
                    for t in 0..n_frames {
                        let fm_idx = t * n_mels + m;
                        mel[base + t] = (base_mel_tm[fm_idx] + r_fm[fm_idx]) * std + mean;
                    }
                }
            }

            scratch.h = h_owned;
            (prosody, mel)
        });

        // 6. Decode continuous F0 contour [T] and voicing flags [T]
        let (f0_hz, uv) = prosody_to_f0(&prosody, score_f0_hz, n_frames);

        Ok(FlowOutput {
            n_frames,
            mel,
            f0_hz,
            uv,
            prosody,
            dur_scales: Vec::new(),
            ph_frames: Vec::new(),
            finish: None,
        })
    }

    #[inline]
    fn eval_refiner_fm(
        &self,
        arena: &mut RefinerArena,
        r_cur_fm: &[f32],
        t_val: f32,
        t_emb_off: usize,
        n_frames: usize,
        n_mels: usize,
    ) {
        let ref_in_dim = self.header.ref_in_dim();
        let t_emb = sinusoidal_time_embedding(t_val);
        for t in 0..n_frames {
            let row = &mut arena.ref_inp_fm[t * ref_in_dim..(t + 1) * ref_in_dim];
            row[0..n_mels].copy_from_slice(&r_cur_fm[t * n_mels..(t + 1) * n_mels]);
            row[t_emb_off..t_emb_off + TIME_EMB_DIM].copy_from_slice(&t_emb);
        }
        self.run_refiner_body_fm(arena, n_frames);
    }

    #[inline]
    fn eval_refiner_fm_mid(
        &self,
        arena: &mut RefinerArena,
        t_val: f32,
        t_emb_off: usize,
        n_frames: usize,
        n_mels: usize,
    ) {
        let ref_in_dim = self.header.ref_in_dim();
        let t_emb = sinusoidal_time_embedding(t_val);
        for t in 0..n_frames {
            let row = &mut arena.ref_inp_fm[t * ref_in_dim..(t + 1) * ref_in_dim];
            row[0..n_mels].copy_from_slice(&arena.r_mid_fm[t * n_mels..(t + 1) * n_mels]);
            row[t_emb_off..t_emb_off + TIME_EMB_DIM].copy_from_slice(&t_emb);
        }
        self.run_refiner_body_fm(arena, n_frames);
    }

    #[inline]
    fn run_refiner_body_fm(&self, arena: &mut RefinerArena, n_frames: usize) {
        // Pointwise ref_in (k=1, stride=1, pad=0): [T, ref_in_dim] -> [T, ref_ch]
        linear_frame_major_f32(
            &self.ref_in.weight,
            &self.ref_in.bias,
            &arena.ref_inp_fm,
            n_frames,
            self.ref_in.c_in,
            self.ref_in.c_out,
            &mut arena.h_a,
        );
        silu_inplace(&mut arena.h_a);

        // Ping-pong across all dilated residual blocks with zero heap allocations.
        let mut a_is_src = true;
        for (idx, blk) in self.ref_blocks.iter().enumerate() {
            let (src, dst) = if a_is_src {
                (&arena.h_a, &mut arena.h_b)
            } else {
                (&arena.h_b, &mut arena.h_a)
            };
            if let Some((start, len)) = arena.pack.packed_offsets.get(idx).copied().flatten() {
                dilated_resblock_fm_fused(
                    &arena.pack.packed_weights[start..start + len],
                    blk,
                    src,
                    n_frames,
                    dst,
                );
            } else {
                dilated_resblock_fm_generic(blk, src, n_frames, dst);
            }
            a_is_src = !a_is_src;
        }

        let final_h = if a_is_src { &arena.h_a } else { &arena.h_b };
        // Pointwise ref_out (k=1, stride=1, pad=0): [T, ref_ch] -> [T, n_mels]
        linear_frame_major_f32(
            &self.ref_out.weight,
            &self.ref_out.bias,
            final_h,
            n_frames,
            self.ref_out.c_in,
            self.ref_out.c_out,
            &mut arena.vel_fm,
        );
    }

    /// Full end-to-end `VOXFLOW2` inference from a phoneme score:
    /// 1. Duration Net predicts phoneme duration scales (unless `params.use_duration_net == false`).
    /// 2. Expand phonemes to 5 ms (`hop_length=240`) frame-major conditioning `[T, cond_in_dim]` with `scalars[10] = clean_studio`.
    /// 3. RoPE Conformer backbone + Prosody/Base-Mel heads + RK2 Shallow Flow Refiner.
    pub fn infer_score(
        &self,
        score: &[ScorePhoneme],
        params: &Flow2Params,
    ) -> Result<FlowOutput, String> {
        self.infer_score_with_morph_and_sway(
            score,
            params,
            None,
            self.header.default_sway_coef_for_sigma(params.refine_sigma),
        )
    }

    /// End-to-end `VOXFLOW2` / `VOXFLOW3-128` inference from a phoneme score with an explicit
    /// Sway Sampling coefficient (`0.0` = linear schedule, `-1.0` = F5-TTS Sway schedule).
    pub fn infer_score_with_sway(
        &self,
        score: &[ScorePhoneme],
        params: &Flow2Params,
        sway_coef: f32,
    ) -> Result<FlowOutput, String> {
        self.infer_score_with_morph_and_sway(score, params, None, sway_coef)
    }

    /// End-to-end `VOXFLOW2` inference with optional continuous frame-rate morphing (`MorphControl`):
    /// - When `morph` is `None`: 100% bit-exact (`0.0` diff) identical to `infer_score`.
    /// - When `morph` is `Some(m)`:
    ///   - Linearly interpolates speaker embedding from `singer_blend` -> `m.singer_blend_end` across frames.
    ///   - Computes continuous 2D bilinear vowel embedding `(x0,y0) -> (x1,y1)` over `("aa","iy","eh","uw")`
    ///     and blends with the frame's phoneme embedding by `m.vowel_xy_mix.clamp(0.0, 1.0)` on vowel frames.
    ///   - Smoothly warps voiced `f0_hz[t]` by `2^(((1-u)*s + u*e) / 1200.0)` before both conditioning
    ///     and final prosody-decoded `f0_hz`.
    pub fn infer_score_with_morph(
        &self,
        score: &[ScorePhoneme],
        params: &Flow2Params,
        morph: Option<&MorphControl>,
    ) -> Result<FlowOutput, String> {
        self.infer_score_with_morph_and_sway(
            score,
            params,
            morph,
            self.header.default_sway_coef_for_sigma(params.refine_sigma),
        )
    }

    /// End-to-end `VOXFLOW2` / `VOXFLOW3-128` inference with both optional `MorphControl`
    /// and explicit Sway Sampling coefficient `sway_coef`.
    pub fn infer_score_with_morph_and_sway(
        &self,
        score: &[ScorePhoneme],
        params: &Flow2Params,
        morph: Option<&MorphControl>,
        sway_coef: f32,
    ) -> Result<FlowOutput, String> {
        if score.is_empty() {
            return Err("score must contain at least one phoneme".to_string());
        }
        let n_ph = score.len();
        let ph_dim = self.header.ph_dim;
        let singer_dim = self.header.singer_dim;
        let singer_cow = self.resolve_singer_embedding(params.singer_id, &params.singer_blend);
        let singer_vec: &[f32] = &singer_cow;

        // 1. Assemble Duration Net features [dur_in_dim, N_ph]
        let dur_in_dim = self.header.dur_in_dim();
        let mut dur_feats = vec![0.0f32; dur_in_dim * n_ph];
        let s_off_dur = 3 * ph_dim;
        let sc_off_dur = 3 * ph_dim + singer_dim;

        for (i, sp) in score.iter().enumerate() {
            let prev_id = if i > 0 { score[i - 1].ph_id } else { PH_SIL };
            let next_id = if i + 1 < n_ph {
                score[i + 1].ph_id
            } else {
                PH_SIL
            };
            let prev_vec = self.phoneme_slice(prev_id);
            let curr_vec = self.phoneme_slice(sp.ph_id);
            let next_vec = self.phoneme_slice(next_id);

            for c in 0..ph_dim {
                dur_feats[c * n_ph + i] = prev_vec[c];
                dur_feats[(ph_dim + c) * n_ph + i] = curr_vec[c];
                dur_feats[(2 * ph_dim + c) * n_ph + i] = next_vec[c];
            }
            for c in 0..singer_dim {
                dur_feats[(s_off_dur + c) * n_ph + i] = singer_vec[c];
            }
            let is_cons = if !is_vowel_id(sp.ph_id) && !is_pause_id(sp.ph_id) {
                1.0
            } else {
                0.0
            };
            dur_feats[sc_off_dur * n_ph + i] = sp.note_dur_s.max(0.02).ln().clamp(-4.0, 2.5);
            dur_feats[(sc_off_dur + 1) * n_ph + i] = sp.stress;
            dur_feats[(sc_off_dur + 2) * n_ph + i] = is_cons;
            dur_feats[(sc_off_dur + 3) * n_ph + i] = if sp.is_phrase_end { 1.0 } else { 0.0 };
        }

        let dur_scales = if params.use_duration_net {
            self.predict_duration_scales(&dur_feats, n_ph)
        } else {
            vec![1.0f32; n_ph]
        };

        // 2. Convert phoneme durations into frame counts
        let frame_s = (self.header.hop_length as f32) / (self.header.sample_rate as f32);
        let mut ph_frames = Vec::with_capacity(n_ph);
        let mut total_frames = 0usize;
        for (i, sp) in score.iter().enumerate() {
            let scaled_s = if is_pause_id(sp.ph_id) {
                sp.base_dur_s
            } else {
                sp.base_dur_s * dur_scales[i]
            };
            let nf = ((scaled_s / frame_s).round() as usize).max(2);
            ph_frames.push(nf);
            total_frames += nf;
        }

        // Precompute neighbor pitched MIDI values for dp / dn
        let mut prev_midi = vec![0.0f32; n_ph];
        let mut next_midi = vec![0.0f32; n_ph];
        let mut last_m = 0.0f32;
        for i in 0..n_ph {
            prev_midi[i] = if last_m > 0.0 { last_m } else { score[i].midi };
            if score[i].midi > 0.0 {
                last_m = score[i].midi;
            }
        }
        let mut nxt_m = 0.0f32;
        for i in (0..n_ph).rev() {
            next_midi[i] = if nxt_m > 0.0 { nxt_m } else { score[i].midi };
            if score[i].midi > 0.0 {
                nxt_m = score[i].midi;
            }
        }

        // Pre-resolve optional frame-rate morph targets (zero overhead when morph is None).
        let singer_end_cow = morph.and_then(|m| {
            if m.singer_blend_end.is_empty() {
                None
            } else {
                Some(self.resolve_singer_embedding(params.singer_id, &m.singer_blend_end))
            }
        });
        let singer_end_vec: Option<&[f32]> = singer_end_cow.as_deref();

        let vowel_morph = morph.and_then(|m| {
            m.vowel_xy.map(|(x0_raw, y0_raw)| {
                let x0 = if x0_raw.is_finite() {
                    x0_raw.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let y0 = if y0_raw.is_finite() {
                    y0_raw.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let (x1, y1) = match m.vowel_xy_end {
                    Some((ex, ey)) => (
                        if ex.is_finite() {
                            ex.clamp(0.0, 1.0)
                        } else {
                            x0
                        },
                        if ey.is_finite() {
                            ey.clamp(0.0, 1.0)
                        } else {
                            y0
                        },
                    ),
                    None => (x0, y0),
                };
                let mix = if m.vowel_xy_mix.is_finite() {
                    m.vowel_xy_mix.clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let aa_vec = self.phoneme_slice(phoneme_to_id("aa").unwrap_or(PH_SIL));
                let iy_vec = self.phoneme_slice(phoneme_to_id("iy").unwrap_or(PH_SIL));
                let eh_vec = self.phoneme_slice(phoneme_to_id("eh").unwrap_or(PH_SIL));
                let uw_vec = self.phoneme_slice(phoneme_to_id("uw").unwrap_or(PH_SIL));
                (x0, y0, x1, y1, mix, aa_vec, iy_vec, eh_vec, uw_vec)
            })
        });

        let pitch_bend_ramp = morph.and_then(|m| {
            let s = if m.pitch_bend_start_cents.is_finite() {
                m.pitch_bend_start_cents.clamp(-3600.0, 3600.0)
            } else {
                0.0
            };
            let e = if m.pitch_bend_end_cents.is_finite() {
                m.pitch_bend_end_cents.clamp(-3600.0, 3600.0)
            } else {
                0.0
            };
            if s != 0.0 || e != 0.0 {
                Some((s, e))
            } else {
                None
            }
        });

        // 3. Assemble frame-major conditioning features [T, cond_in_dim]:
        //    [prev_ph(ph_dim), cur_ph(ph_dim), next_ph(ph_dim), singer(singer_dim), scalars(11)]
        //    scalars[0..10] match VOXFLOW1; scalars[10] = clean_studio (default 1.0).
        let cond_in_dim = self.header.cond_in_dim();
        let mut frame_feats = vec![0.0f32; total_frames * cond_in_dim];
        let mut score_f0_hz = vec![0.0f32; total_frames];

        let breath_clamped = params.breath.clamp(0.0, 1.0);
        let tension_clamped = params.tension.clamp(-1.0, 1.0);
        let clean_clamped = params.clean_studio.clamp(0.0, 1.0);
        let s_off = 3 * ph_dim;
        let sc_off = 3 * ph_dim + singer_dim;

        let mut t_cur = 0usize;
        for (i, sp) in score.iter().enumerate() {
            let nf = ph_frames[i];
            let prev_id = if i > 0 { score[i - 1].ph_id } else { PH_SIL };
            let next_id = if i + 1 < n_ph {
                score[i + 1].ph_id
            } else {
                PH_SIL
            };
            let prev_vec = self.phoneme_slice(prev_id);
            let curr_vec = self.phoneme_slice(sp.ph_id);
            let next_vec = self.phoneme_slice(next_id);
            let is_vowel = is_vowel_id(sp.ph_id);

            let is_active = sp.ph_id != PH_SIL && (sp.midi > 0.0 || sp.ph_id == PH_BR);
            let dur_s = (nf as f32) * frame_s;
            let log_dur_norm = (dur_s + 0.01).ln().clamp(-4.0, 2.0) / 4.0;
            let f0_score = if sp.midi > 0.0 && !is_pause_id(sp.ph_id) {
                midi_to_hz(sp.midi)
            } else {
                0.0
            };
            let log2_f0 = if f0_score > 0.0 {
                (f0_score.max(20.0) / 220.0).log2().clamp(-3.0, 3.0)
            } else {
                0.0
            };
            let dp = if sp.midi > 0.0 {
                ((sp.midi - prev_midi[i]) / 12.0).clamp(-2.0, 2.0)
            } else {
                0.0
            };
            let dn = if sp.midi > 0.0 {
                ((next_midi[i] - sp.midi) / 12.0).clamp(-2.0, 2.0)
            } else {
                0.0
            };

            for local in 0..nf {
                let t = t_cur + local;
                let rel_pos = if nf > 1 {
                    (local as f32) / ((nf - 1) as f32)
                } else {
                    0.0
                };
                let phrase_pos = if total_frames > 1 {
                    (t as f32) / ((total_frames - 1) as f32)
                } else {
                    0.0
                };
                let u = phrase_pos;

                let row = &mut frame_feats[t * cond_in_dim..(t + 1) * cond_in_dim];
                row[0..ph_dim].copy_from_slice(prev_vec);

                if let Some((x0, y0, x1, y1, mix, aa_v, iy_v, eh_v, uw_v)) = vowel_morph {
                    if is_vowel && mix > 0.0 {
                        let x = (1.0 - u) * x0 + u * x1;
                        let y = (1.0 - u) * y0 + u * y1;
                        let [w_aa, w_iy, w_eh, w_uw] = bilinear_vowel_weights(x, y);
                        let inv_mix = 1.0 - mix;
                        for c in 0..ph_dim {
                            let bl = w_aa * aa_v[c] + w_iy * iy_v[c] + w_eh * eh_v[c] + w_uw * uw_v[c];
                            row[ph_dim + c] = inv_mix * curr_vec[c] + mix * bl;
                        }
                    } else {
                        row[ph_dim..2 * ph_dim].copy_from_slice(curr_vec);
                    }
                } else {
                    row[ph_dim..2 * ph_dim].copy_from_slice(curr_vec);
                }

                row[2 * ph_dim..3 * ph_dim].copy_from_slice(next_vec);

                if let Some(end_vec) = singer_end_vec {
                    let inv_u = 1.0 - u;
                    for c in 0..singer_dim {
                        row[s_off + c] = inv_u * singer_vec[c] + u * end_vec[c];
                    }
                } else {
                    row[s_off..s_off + singer_dim].copy_from_slice(singer_vec);
                }

                let (f0_frame, log2_f0_frame) = match pitch_bend_ramp {
                    Some((s_cents, e_cents)) if f0_score > 0.0 => {
                        let bend_cents = (1.0 - u) * s_cents + u * e_cents;
                        let warped_hz = f0_score * 2.0f32.powf(bend_cents / 1200.0);
                        let warped_log2 = (warped_hz.max(20.0) / 220.0).log2().clamp(-3.0, 3.0);
                        (warped_hz, warped_log2)
                    }
                    _ => (f0_score, log2_f0),
                };

                if is_active {
                    row[sc_off] = log2_f0_frame;
                    row[sc_off + 1] = 1.0;
                    row[sc_off + 2] = rel_pos;
                    row[sc_off + 3] = log_dur_norm;
                    row[sc_off + 4] = sp.stress;
                    row[sc_off + 5] = dp;
                    row[sc_off + 6] = dn;
                    row[sc_off + 9] = phrase_pos;
                }
                row[sc_off + 7] = breath_clamped;
                row[sc_off + 8] = tension_clamped;
                row[sc_off + 10] = clean_clamped;

                score_f0_hz[t] = f0_frame;
            }
            t_cur += nf;
        }

        let mut out = self.infer_frame_feats_frame_major_with_sway(
            &frame_feats,
            &score_f0_hz,
            total_frames,
            params.seed,
            params.refine_steps,
            params.refine_sigma,
            None,
            sway_coef,
        )?;
        out.dur_scales = dur_scales;
        out.ph_frames = ph_frames;
        out.finish = VoiceFinish::for_voice(params.singer_id, &params.singer_blend);
        if let Some(finish) = &out.finish {
            let ph_ids = score.iter().map(|sp| sp.ph_id);
            finish.sway(&mut out.f0_hz, ph_ids, &out.ph_frames, frame_s, params.seed);
        }
        Ok(out)
    }
}

/// Parse an explicit phoneme-score string into `Vec<ScorePhoneme>`.
///
/// Format: newline- or `;`-separated entries, each `"ph1 [ph2 ...] <midi> <dur_s>"`, e.g.:
/// `"sh ow 63 0.46; m iy 59 0.32; dh ah 61 0.53; s iy 62 0.86"`.
///
/// The vowel of each pitched syllable starts on the beat; the consonants before it are sung at the
/// end of the previous entry (see [`sing_vowels_on_the_beat`]). Closing consonants receive ~80 ms.
pub fn parse_phonemes_score(spec: &str) -> Result<Vec<ScorePhoneme>, String> {
    struct Entry {
        ph_ids: Vec<usize>,
        midi: f32,
        dur_s: f32,
    }

    let mut entries: Vec<Entry> = Vec::new();
    for raw_entry in spec.split(|c| c == ';' || c == '\n') {
        let trimmed = raw_entry.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        if tokens.len() < 3 {
            return Err(format!(
                "invalid phonemes-score entry '{}': expected 'ph1 [ph2 ...] <midi> <dur_s>'",
                trimmed
            ));
        }
        let dur_tok = tokens[tokens.len() - 1];
        let midi_tok = tokens[tokens.len() - 2];
        let dur_s: f32 = dur_tok.parse().map_err(|_| {
            format!(
                "invalid duration '{}' in phonemes-score entry '{}'",
                dur_tok, trimmed
            )
        })?;
        if !dur_s.is_finite() || dur_s <= 0.0 {
            return Err(format!(
                "duration must be finite and > 0 in phonemes-score entry '{}'",
                trimmed
            ));
        }
        let midi: f32 = midi_tok.parse().map_err(|_| {
            format!(
                "invalid MIDI pitch '{}' in phonemes-score entry '{}'",
                midi_tok, trimmed
            )
        })?;
        if !midi.is_finite() || midi < 0.0 {
            return Err(format!(
                "MIDI pitch must be finite and >= 0 in phonemes-score entry '{}'",
                trimmed
            ));
        }

        let mut ph_ids = Vec::with_capacity(tokens.len() - 2);
        for &ph_tok in &tokens[..tokens.len() - 2] {
            let id = phoneme_to_id(ph_tok).ok_or_else(|| {
                format!(
                    "unknown phoneme '{}' in phonemes-score entry '{}'",
                    ph_tok, trimmed
                )
            })?;
            ph_ids.push(id);
        }
        entries.push(Entry {
            ph_ids,
            midi,
            dur_s,
        });
    }

    if entries.is_empty() {
        return Err("phonemes-score must contain at least one entry".to_string());
    }

    let mut out = Vec::new();
    let n_entries = entries.len();
    for (idx, ent) in entries.iter().enumerate() {
        let note_slot = idx + 1;
        let next_is_pause_or_end = idx + 1 == n_entries
            || entries[idx + 1].midi <= 0.0
            || entries[idx + 1].ph_ids.iter().all(|&id| is_pause_id(id));

        append_syllable_phonemes(
            &mut out,
            &ent.ph_ids,
            ent.midi,
            ent.dur_s,
            next_is_pause_or_end,
            note_slot,
        );
    }
    sing_vowels_on_the_beat(&mut out);

    Ok(out)
}

/// Build a playable sustained vocal note score (soft `sil` lead-in + sustained phoneme/syllable +
/// soft `sil` tail) for `vox-neural play-note`.
pub fn build_play_note_score(
    phonemes_str: &str,
    midi: f32,
    dur_s: f32,
) -> Result<Vec<ScorePhoneme>, String> {
    if !midi.is_finite() || midi <= 0.0 {
        return Err(format!("play-note MIDI pitch must be > 0, got {}", midi));
    }
    if !dur_s.is_finite() || dur_s <= 0.0 {
        return Err(format!("play-note duration must be > 0, got {}", dur_s));
    }

    let mut ph_ids = Vec::new();
    for tok in phonemes_str.split_whitespace() {
        let id = phoneme_to_id(tok)
            .ok_or_else(|| format!("unknown phoneme '{}' in play-note", tok))?;
        ph_ids.push(id);
    }
    if ph_ids.is_empty() {
        return Err("play-note requires at least one phoneme (e.g. 'aa', 'iy', 'sh aa')".to_string());
    }

    let mut out = Vec::with_capacity(ph_ids.len() + 2);
    // Soft studio silence lead-in
    out.push(ScorePhoneme {
        ph_id: PH_SIL,
        midi: 0.0,
        base_dur_s: 0.08,
        note_dur_s: 0.08,
        stress: 0.0,
        is_phrase_end: false,
        note_index: 0,
    });

    append_syllable_phonemes(&mut out, &ph_ids, midi, dur_s, true, 1);

    // Soft studio silence tail for natural decay
    out.push(ScorePhoneme {
        ph_id: PH_SIL,
        midi: 0.0,
        base_dur_s: 0.12,
        note_dur_s: 0.12,
        stress: 0.0,
        is_phrase_end: false,
        note_index: 2,
    });

    Ok(out)
}

/// Allocate durations across phonemes in one note entry (~80 ms per consonant, vowel fills rest).
fn append_syllable_phonemes(
    out: &mut Vec<ScorePhoneme>,
    ph_ids: &[usize],
    midi: f32,
    dur_s: f32,
    is_entry_phrase_end: bool,
    note_index: usize,
) {
    let n_phs = ph_ids.len();
    if midi <= 0.0 || ph_ids.iter().all(|&id| is_pause_id(id)) {
        let each = dur_s / (n_phs as f32);
        for &pid in ph_ids {
            out.push(ScorePhoneme {
                ph_id: pid,
                midi: 0.0,
                base_dur_s: each,
                note_dur_s: dur_s,
                stress: 0.0,
                is_phrase_end: false,
                note_index,
            });
        }
        return;
    }

    let n_vowels = ph_ids.iter().filter(|&&id| is_vowel_id(id)).count();
    let n_cons = ph_ids
        .iter()
        .filter(|&&id| !is_vowel_id(id) && !is_pause_id(id))
        .count();
    let n_pauses = n_phs - n_vowels - n_cons;

    const CONS_TARGET_S: f32 = 0.08;
    const PAUSE_TARGET_S: f32 = 0.06;

    let (cons_dur, pause_dur, vowel_dur) = if n_vowels > 0 {
        let raw_non_vowel = (n_cons as f32) * CONS_TARGET_S + (n_pauses as f32) * PAUSE_TARGET_S;
        let max_non_vowel = dur_s * 0.45;
        let scale = if raw_non_vowel > max_non_vowel && raw_non_vowel > 0.0 {
            max_non_vowel / raw_non_vowel
        } else {
            1.0
        };
        let c_d = CONS_TARGET_S * scale;
        let p_d = PAUSE_TARGET_S * scale;
        let used = (n_cons as f32) * c_d + (n_pauses as f32) * p_d;
        let v_d = ((dur_s - used) / (n_vowels as f32)).max(0.04);
        (c_d, p_d, v_d)
    } else {
        let each = dur_s / (n_phs as f32);
        (each, each, 0.0)
    };

    for (p_idx, &pid) in ph_ids.iter().enumerate() {
        let d = if is_vowel_id(pid) {
            vowel_dur
        } else if is_pause_id(pid) {
            pause_dur
        } else {
            cons_dur
        };
        let stress = if is_vowel_id(pid) && pid != 17 {
            1.0
        } else {
            0.0
        };
        let eff_midi = if is_pause_id(pid) { 0.0 } else { midi };
        out.push(ScorePhoneme {
            ph_id: pid,
            midi: eff_midi,
            base_dur_s: d,
            note_dur_s: dur_s,
            stress,
            is_phrase_end: is_entry_phrase_end && p_idx + 1 == n_phs,
            note_index,
        });
    }
}

// ============================================================================
// Stage 5 Gold: Parallel Packed 4x8/8x8 Outer-Product NEON Linear & Attention
// ============================================================================

/// Dispatch Conformer linear projection: tries Apple Silicon AMX first (zero packing, zero
/// threads), falling back to `linear_frame_major_packed_parallel` (when packed weights exist)
/// or `nn::linear_frame_major_f32`.
#[cfg(any(not(target_os = "macos"), test))]
#[inline]
fn linear_conformer_forward(
    lin: &Linear,
    packed: Option<&PackedLinearOc8>,
    x: &[f32],
    t_frames: usize,
    out: &mut [f32],
) {
    if crate::nn::try_amx_linear_frame_major_f32(
        x,
        &lin.weight,
        &lin.bias,
        t_frames,
        lin.in_features,
        lin.out_features,
        out,
    ) {
        return;
    }
    if let Some(p) = packed {
        linear_frame_major_packed_parallel(p, &lin.bias, x, t_frames, out);
    } else {
        linear_frame_major_f32(
            &lin.weight,
            &lin.bias,
            x,
            t_frames,
            lin.in_features,
            lin.out_features,
            out,
        );
    }
}

#[cfg(all(target_os = "macos", not(test)))]
#[inline]
fn linear_conformer_forward(lin: &Linear, x: &[f32], t_frames: usize, out: &mut [f32]) {
    if crate::nn::try_amx_linear_frame_major_f32(
        x,
        &lin.weight,
        &lin.bias,
        t_frames,
        lin.in_features,
        lin.out_features,
        out,
    ) {
        return;
    }
    linear_frame_major_f32(
        &lin.weight,
        &lin.bias,
        x,
        t_frames,
        lin.in_features,
        lin.out_features,
        out,
    );
}

/// Minimum MACs (`t_frames * in_f * out_f`) required to fan out `linear_frame_major_packed_parallel`.
#[cfg(any(not(target_os = "macos"), test))]
const FLOW2_LINEAR_PAR_MAC_THRESHOLD: usize = 524_288;
/// Maximum worker threads used for intra-op `VOXFLOW2` linear & attention parallelism.
const FLOW2_MAX_THREADS: usize = 4;

/// Row-major `[out_f, in_f]` Linear weights packed into `[out_f.div_ceil(8), in_f, 8]`
/// for zero-horizontal-reduction outer-product NEON GEMM (`vfmaq_laneq_f32`).
#[cfg(any(not(target_os = "macos"), test))]
struct PackedLinearOc8 {
    in_f: usize,
    out_f: usize,
    m_blocks: usize,
    data: Vec<f32>,
}

#[cfg(any(not(target_os = "macos"), test))]
fn pack_linear_oc8(w: &[f32], in_f: usize, out_f: usize) -> PackedLinearOc8 {
    let expected = out_f
        .checked_mul(in_f)
        .expect("pack_linear_oc8 weight dimensions overflow");
    assert_eq!(
        w.len(),
        expected,
        "pack_linear_oc8 weight length mismatch: got {}, expected {} ({} x {})",
        w.len(),
        expected,
        out_f,
        in_f
    );
    let m_blocks = out_f.div_ceil(8);
    let total = m_blocks
        .checked_mul(in_f)
        .and_then(|v| v.checked_mul(8))
        .expect("pack_linear_oc8 packed buffer overflow");
    let mut data = vec![0.0f32; total];
    for mb in 0..m_blocks {
        let oc_base = mb * 8;
        let mb_off = mb * in_f * 8;
        let valid_lanes = (out_f - oc_base).min(8);
        for lane in 0..valid_lanes {
            let src_row = &w[(oc_base + lane) * in_f..(oc_base + lane + 1) * in_f];
            for k in 0..in_f {
                data[mb_off + k * 8 + lane] = src_row[k];
            }
        }
    }
    PackedLinearOc8 {
        in_f,
        out_f,
        m_blocks,
        data,
    }
}

#[cfg(any(not(target_os = "macos"), test))]
struct PackedConformerBlock {
    qkv_proj: PackedLinearOc8,
    out_proj: PackedLinearOc8,
    conv_pw1: PackedLinearOc8,
    conv_pw2: PackedLinearOc8,
    ffn_w1: PackedLinearOc8,
    ffn_w2: PackedLinearOc8,
}

#[cfg(any(not(target_os = "macos"), test))]
#[cfg_attr(all(target_os = "macos", test), allow(dead_code))]
struct CachedConformerLinearPack {
    fingerprint: [u64; 4],
    dims: Vec<(usize, usize)>,
    in_proj: PackedLinearOc8,
    layers: Vec<PackedConformerBlock>,
    pros_head: PackedLinearOc8,
    base_mel_head: PackedLinearOc8,
}

#[cfg(any(not(target_os = "macos"), test))]
#[inline]
fn mix_fp_u64(acc: u64, x: u64) -> u64 {
    acc.wrapping_add(x)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(27)
}

#[cfg(any(not(target_os = "macos"), test))]
fn fingerprint_linear(state: &mut [u64; 4], dims: &mut Vec<(usize, usize)>, lin: &Linear) {
    dims.push((lin.in_features, lin.out_features));
    state[0] = mix_fp_u64(state[0], lin.in_features as u64);
    state[1] = mix_fp_u64(state[1], lin.out_features as u64);
    state[2] = mix_fp_u64(state[2], lin.weight.len() as u64);

    let mut s0 = state[0];
    let mut s1 = state[1];
    let mut s2 = state[2];
    let mut s3 = state[3];

    let mut chunks = lin.weight.chunks_exact(8);
    for c in &mut chunks {
        let v0 = (c[0].to_bits() as u64) | ((c[1].to_bits() as u64) << 32);
        let v1 = (c[2].to_bits() as u64) | ((c[3].to_bits() as u64) << 32);
        let v2 = (c[4].to_bits() as u64) | ((c[5].to_bits() as u64) << 32);
        let v3 = (c[6].to_bits() as u64) | ((c[7].to_bits() as u64) << 32);
        s0 = (s0 ^ v0).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        s1 = (s1 ^ v1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        s2 = (s2 ^ v2).wrapping_mul(0x94D0_49BB_1331_11EB);
        s3 = (s3 ^ v3).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    }
    for (idx, &v) in chunks.remainder().iter().enumerate() {
        let bits = (v.to_bits() as u64).wrapping_add(((idx as u64) + 1) << 32);
        match idx & 3 {
            0 => s0 = (s0 ^ bits).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            1 => s1 = (s1 ^ bits).wrapping_mul(0xBF58_476D_1CE4_E5B9),
            2 => s2 = (s2 ^ bits).wrapping_mul(0x94D0_49BB_1331_11EB),
            _ => s3 = (s3 ^ bits).wrapping_mul(0xD6E8_FEB8_6659_FD93),
        }
    }
    state[0] = s0 ^ (s0 >> 31);
    state[1] = s1 ^ (s1 >> 31);
    state[2] = s2 ^ (s2 >> 31);
    state[3] = s3 ^ (s3 >> 31);
}

#[cfg(any(not(target_os = "macos"), test))]
impl CachedConformerLinearPack {
    fn compute_key(model: &VoxFlow2Model) -> ([u64; 4], Vec<(usize, usize)>) {
        let mut state = [
            0x243F_6A88_85A3_08D3u64,
            0x1319_8A2E_0370_7344u64,
            0xA409_3822_299F_31D0u64,
            0x082E_FA98_EC4E_6C89u64,
        ];
        let mut dims = Vec::with_capacity(3 + model.layers.len() * 6);
        fingerprint_linear(&mut state, &mut dims, &model.in_proj);
        for blk in &model.layers {
            fingerprint_linear(&mut state, &mut dims, &blk.qkv_proj);
            fingerprint_linear(&mut state, &mut dims, &blk.out_proj);
            fingerprint_linear(&mut state, &mut dims, &blk.conv_pw1);
            fingerprint_linear(&mut state, &mut dims, &blk.conv_pw2);
            fingerprint_linear(&mut state, &mut dims, &blk.ffn_w1);
            fingerprint_linear(&mut state, &mut dims, &blk.ffn_w2);
        }
        fingerprint_linear(&mut state, &mut dims, &model.pros_head);
        fingerprint_linear(&mut state, &mut dims, &model.base_mel_head);
        (state, dims)
    }

    fn build(model: &VoxFlow2Model, fingerprint: [u64; 4], dims: Vec<(usize, usize)>) -> Self {
        let in_proj = pack_linear_oc8(
            &model.in_proj.weight,
            model.in_proj.in_features,
            model.in_proj.out_features,
        );
        let mut layers = Vec::with_capacity(model.layers.len());
        for blk in &model.layers {
            layers.push(PackedConformerBlock {
                qkv_proj: pack_linear_oc8(
                    &blk.qkv_proj.weight,
                    blk.qkv_proj.in_features,
                    blk.qkv_proj.out_features,
                ),
                out_proj: pack_linear_oc8(
                    &blk.out_proj.weight,
                    blk.out_proj.in_features,
                    blk.out_proj.out_features,
                ),
                conv_pw1: pack_linear_oc8(
                    &blk.conv_pw1.weight,
                    blk.conv_pw1.in_features,
                    blk.conv_pw1.out_features,
                ),
                conv_pw2: pack_linear_oc8(
                    &blk.conv_pw2.weight,
                    blk.conv_pw2.in_features,
                    blk.conv_pw2.out_features,
                ),
                ffn_w1: pack_linear_oc8(
                    &blk.ffn_w1.weight,
                    blk.ffn_w1.in_features,
                    blk.ffn_w1.out_features,
                ),
                ffn_w2: pack_linear_oc8(
                    &blk.ffn_w2.weight,
                    blk.ffn_w2.in_features,
                    blk.ffn_w2.out_features,
                ),
            });
        }
        let pros_head = pack_linear_oc8(
            &model.pros_head.weight,
            model.pros_head.in_features,
            model.pros_head.out_features,
        );
        let base_mel_head = pack_linear_oc8(
            &model.base_mel_head.weight,
            model.base_mel_head.in_features,
            model.base_mel_head.out_features,
        );
        Self {
            fingerprint,
            dims,
            in_proj,
            layers,
            pros_head,
            base_mel_head,
        }
    }
}

/// Thread-safe bounded cache of `oc8`-packed Conformer linear weights keyed by exact 256-bit
/// weight-bit fingerprint + exact layer dimensions. Automatically invalidates if any test or
/// caller mutates any linear weight in place, without changing `VoxFlow2Model`'s public fields.
#[cfg(any(not(target_os = "macos"), test))]
fn get_or_build_conformer_pack(model: &VoxFlow2Model) -> Arc<CachedConformerLinearPack> {
    static CACHE: OnceLock<Mutex<Vec<Arc<CachedConformerLinearPack>>>> = OnceLock::new();
    const MAX_ENTRIES: usize = 4;

    let (fp, dims) = CachedConformerLinearPack::compute_key(model);
    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard
            .iter()
            .find(|entry| entry.fingerprint == fp && entry.dims == dims)
        {
            return Arc::clone(hit);
        }
    }

    let built = Arc::new(CachedConformerLinearPack::build(model, fp, dims));
    if let Ok(mut guard) = cache.lock() {
        if let Some(hit) = guard
            .iter()
            .find(|entry| entry.fingerprint == built.fingerprint && entry.dims == built.dims)
        {
            return Arc::clone(hit);
        }
        if guard.len() >= MAX_ENTRIES {
            guard.remove(0);
        }
        guard.push(Arc::clone(&built));
    }
    built
}

#[inline]
fn flow2_worker_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, FLOW2_MAX_THREADS)
    })
}

/// Parallel frame-major packed `oc8` linear projection `x [T, in_f] @ W^T + bias -> out [T, out_f]`.
/// Fans out across up to 4 threads via `std::thread::scope` when `t_frames * in_f * out_f >= 524_288`.
#[cfg(any(not(target_os = "macos"), test))]
fn linear_frame_major_packed_parallel(
    packed: &PackedLinearOc8,
    bias: &[f32],
    x: &[f32],
    t_frames: usize,
    out: &mut [f32],
) {
    let in_f = packed.in_f;
    let out_f = packed.out_f;
    assert_eq!(bias.len(), out_f, "linear bias length mismatch");
    let expected_x = t_frames
        .checked_mul(in_f)
        .expect("linear input length overflow");
    let expected_out = t_frames
        .checked_mul(out_f)
        .expect("linear output length overflow");
    assert_eq!(x.len(), expected_x, "linear input length mismatch");
    assert_eq!(out.len(), expected_out, "linear output length mismatch");
    let expected_packed = packed
        .m_blocks
        .checked_mul(in_f)
        .and_then(|v| v.checked_mul(8))
        .expect("packed linear buffer overflow");
    assert_eq!(
        packed.data.len(),
        expected_packed,
        "packed linear buffer length mismatch"
    );

    if t_frames == 0 || out_f == 0 {
        return;
    }
    if in_f == 0 {
        for t in 0..t_frames {
            out[t * out_f..(t + 1) * out_f].copy_from_slice(bias);
        }
        return;
    }

    let macs = t_frames.saturating_mul(in_f).saturating_mul(out_f);
    let max_threads = flow2_worker_threads();
    if max_threads > 1 && t_frames >= 8 && macs >= FLOW2_LINEAR_PAR_MAC_THRESHOLD {
        let n_threads = max_threads.min(t_frames / 2);
        let raw_chunk = t_frames.div_ceil(n_threads);
        // Round chunk size up to a multiple of 4 when possible so each worker runs aligned 4x8/8x8 tiles.
        let chunk_frames = if t_frames >= n_threads * 8 {
            ((raw_chunk + 3) & !3).min(t_frames)
        } else {
            raw_chunk
        };
        let chunk_out_elems = chunk_frames * out_f;
        let chunk_x_elems = chunk_frames * in_f;

        std::thread::scope(|scope| {
            let mut out_chunks = out.chunks_mut(chunk_out_elems);
            let mut x_chunks = x.chunks(chunk_x_elems);
            let first_out = out_chunks.next();
            let first_x = x_chunks.next();

            for (o_slice, x_slice) in out_chunks.zip(x_chunks) {
                let sub_t = o_slice.len() / out_f;
                scope.spawn(move || {
                    linear_packed_chunk(packed, bias, x_slice, sub_t, o_slice);
                });
            }
            if let (Some(o_slice), Some(x_slice)) = (first_out, first_x) {
                let sub_t = o_slice.len() / out_f;
                linear_packed_chunk(packed, bias, x_slice, sub_t, o_slice);
            }
        });
    } else {
        linear_packed_chunk(packed, bias, x, t_frames, out);
    }
}

/// AArch64 NEON outer-product `8x8` + `4x8` + `1x8` packed linear micro-kernel.
/// Zero horizontal reductions (`vpaddq_f32`) inside the inner K loop: each accumulator holds
/// 4 output channels directly and accumulates via `vfmaq_laneq_f32`.
#[cfg(all(target_arch = "aarch64", any(not(target_os = "macos"), test)))]
fn linear_packed_chunk(
    packed: &PackedLinearOc8,
    bias: &[f32],
    x: &[f32],
    t_len: usize,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;

    let in_f = packed.in_f;
    let out_f = packed.out_f;
    let m_blocks = packed.m_blocks;
    debug_assert_eq!(bias.len(), out_f);
    debug_assert_eq!(x.len(), t_len * in_f);
    debug_assert_eq!(out.len(), t_len * out_f);
    debug_assert_eq!(packed.data.len(), m_blocks * in_f * 8);
    if t_len == 0 || out_f == 0 {
        return;
    }

    let k_vec = in_f & !3;
    let wp_base = packed.data.as_ptr();
    let xp = x.as_ptr();
    let op = out.as_mut_ptr();
    let bp = bias.as_ptr();
    const T_TILE: usize = 64;

    // SAFETY: Caller (`linear_frame_major_packed_parallel`) validated exact overflow-free
    // lengths for `packed.data` (`m_blocks * in_f * 8`), `bias` (`out_f`), `x` (`t_len * in_f`),
    // and `out` (`t_len * out_f`). Rust borrow rules guarantee `out` does not alias `packed`,
    // `bias`, or `x`. Target is `aarch64` with mandatory AdvSIMD/NEON, and `vld1q_f32`/`vst1q_f32`
    // only require `f32` (4-byte) alignment. Every pointer offset stays strictly in-bounds:
    // `mb < m_blocks`, `k < k_vec <= in_f`, `t + 8 <= t_end <= t_len` (8x8), `t + 4 <= t_end`
    // (4x8), `t < t_end` (1x8), and partial last `out_f` block writes only `0..(out_f - oc)`.
    unsafe {
        let mut tb = 0usize;
        while tb < t_len {
            let t_end = (tb + T_TILE).min(t_len);
            for mb in 0..m_blocks {
                let oc = mb * 8;
                let rem = out_f - oc;
                let full_block = rem >= 8;
                let (bv0, bv1) = if full_block {
                    (vld1q_f32(bp.add(oc)), vld1q_f32(bp.add(oc + 4)))
                } else {
                    let mut btmp = [0.0f32; 8];
                    for lane in 0..rem {
                        btmp[lane] = *bp.add(oc + lane);
                    }
                    (vld1q_f32(btmp.as_ptr()), vld1q_f32(btmp.as_ptr().add(4)))
                };
                let w_mb = wp_base.add(mb * in_f * 8);

                let mut t = tb;
                // 8x8 outer-product NEON micro-kernel: 16 accumulators + 8 input + 2 weight = 26 NEON regs.
                while t + 8 <= t_end {
                    let x0 = xp.add(t * in_f);
                    let x1 = xp.add((t + 1) * in_f);
                    let x2 = xp.add((t + 2) * in_f);
                    let x3 = xp.add((t + 3) * in_f);
                    let x4 = xp.add((t + 4) * in_f);
                    let x5 = xp.add((t + 5) * in_f);
                    let x6 = xp.add((t + 6) * in_f);
                    let x7 = xp.add((t + 7) * in_f);

                    let mut c00 = bv0;
                    let mut c01 = bv1;
                    let mut c10 = bv0;
                    let mut c11 = bv1;
                    let mut c20 = bv0;
                    let mut c21 = bv1;
                    let mut c30 = bv0;
                    let mut c31 = bv1;
                    let mut c40 = bv0;
                    let mut c41 = bv1;
                    let mut c50 = bv0;
                    let mut c51 = bv1;
                    let mut c60 = bv0;
                    let mut c61 = bv1;
                    let mut c70 = bv0;
                    let mut c71 = bv1;

                    let mut k = 0usize;
                    while k < k_vec {
                        let xv0 = vld1q_f32(x0.add(k));
                        let xv1 = vld1q_f32(x1.add(k));
                        let xv2 = vld1q_f32(x2.add(k));
                        let xv3 = vld1q_f32(x3.add(k));
                        let xv4 = vld1q_f32(x4.add(k));
                        let xv5 = vld1q_f32(x5.add(k));
                        let xv6 = vld1q_f32(x6.add(k));
                        let xv7 = vld1q_f32(x7.add(k));

                        macro_rules! kstep8 {
                            ($o:expr, $l:expr) => {{
                                let wp = w_mb.add((k + $o) * 8);
                                let w0 = vld1q_f32(wp);
                                let w1 = vld1q_f32(wp.add(4));
                                c00 = vfmaq_laneq_f32(c00, w0, xv0, $l);
                                c01 = vfmaq_laneq_f32(c01, w1, xv0, $l);
                                c10 = vfmaq_laneq_f32(c10, w0, xv1, $l);
                                c11 = vfmaq_laneq_f32(c11, w1, xv1, $l);
                                c20 = vfmaq_laneq_f32(c20, w0, xv2, $l);
                                c21 = vfmaq_laneq_f32(c21, w1, xv2, $l);
                                c30 = vfmaq_laneq_f32(c30, w0, xv3, $l);
                                c31 = vfmaq_laneq_f32(c31, w1, xv3, $l);
                                c40 = vfmaq_laneq_f32(c40, w0, xv4, $l);
                                c41 = vfmaq_laneq_f32(c41, w1, xv4, $l);
                                c50 = vfmaq_laneq_f32(c50, w0, xv5, $l);
                                c51 = vfmaq_laneq_f32(c51, w1, xv5, $l);
                                c60 = vfmaq_laneq_f32(c60, w0, xv6, $l);
                                c61 = vfmaq_laneq_f32(c61, w1, xv6, $l);
                                c70 = vfmaq_laneq_f32(c70, w0, xv7, $l);
                                c71 = vfmaq_laneq_f32(c71, w1, xv7, $l);
                            }};
                        }
                        kstep8!(0, 0);
                        kstep8!(1, 1);
                        kstep8!(2, 2);
                        kstep8!(3, 3);
                        k += 4;
                    }
                    while k < in_f {
                        let wp = w_mb.add(k * 8);
                        let w0 = vld1q_f32(wp);
                        let w1 = vld1q_f32(wp.add(4));
                        c00 = vfmaq_n_f32(c00, w0, *x0.add(k));
                        c01 = vfmaq_n_f32(c01, w1, *x0.add(k));
                        c10 = vfmaq_n_f32(c10, w0, *x1.add(k));
                        c11 = vfmaq_n_f32(c11, w1, *x1.add(k));
                        c20 = vfmaq_n_f32(c20, w0, *x2.add(k));
                        c21 = vfmaq_n_f32(c21, w1, *x2.add(k));
                        c30 = vfmaq_n_f32(c30, w0, *x3.add(k));
                        c31 = vfmaq_n_f32(c31, w1, *x3.add(k));
                        c40 = vfmaq_n_f32(c40, w0, *x4.add(k));
                        c41 = vfmaq_n_f32(c41, w1, *x4.add(k));
                        c50 = vfmaq_n_f32(c50, w0, *x5.add(k));
                        c51 = vfmaq_n_f32(c51, w1, *x5.add(k));
                        c60 = vfmaq_n_f32(c60, w0, *x6.add(k));
                        c61 = vfmaq_n_f32(c61, w1, *x6.add(k));
                        c70 = vfmaq_n_f32(c70, w0, *x7.add(k));
                        c71 = vfmaq_n_f32(c71, w1, *x7.add(k));
                        k += 1;
                    }

                    if full_block {
                        vst1q_f32(op.add(t * out_f + oc), c00);
                        vst1q_f32(op.add(t * out_f + oc + 4), c01);
                        vst1q_f32(op.add((t + 1) * out_f + oc), c10);
                        vst1q_f32(op.add((t + 1) * out_f + oc + 4), c11);
                        vst1q_f32(op.add((t + 2) * out_f + oc), c20);
                        vst1q_f32(op.add((t + 2) * out_f + oc + 4), c21);
                        vst1q_f32(op.add((t + 3) * out_f + oc), c30);
                        vst1q_f32(op.add((t + 3) * out_f + oc + 4), c31);
                        vst1q_f32(op.add((t + 4) * out_f + oc), c40);
                        vst1q_f32(op.add((t + 4) * out_f + oc + 4), c41);
                        vst1q_f32(op.add((t + 5) * out_f + oc), c50);
                        vst1q_f32(op.add((t + 5) * out_f + oc + 4), c51);
                        vst1q_f32(op.add((t + 6) * out_f + oc), c60);
                        vst1q_f32(op.add((t + 6) * out_f + oc + 4), c61);
                        vst1q_f32(op.add((t + 7) * out_f + oc), c70);
                        vst1q_f32(op.add((t + 7) * out_f + oc + 4), c71);
                    } else {
                        let pairs = [
                            (c00, c01),
                            (c10, c11),
                            (c20, c21),
                            (c30, c31),
                            (c40, c41),
                            (c50, c51),
                            (c60, c61),
                            (c70, c71),
                        ];
                        let mut tmp = [0.0f32; 8];
                        for (r, &(a, b)) in pairs.iter().enumerate() {
                            vst1q_f32(tmp.as_mut_ptr(), a);
                            vst1q_f32(tmp.as_mut_ptr().add(4), b);
                            let dst = op.add((t + r) * out_f + oc);
                            for lane in 0..rem {
                                *dst.add(lane) = tmp[lane];
                            }
                        }
                    }
                    t += 8;
                }

                // 4x8 outer-product NEON micro-kernel
                while t + 4 <= t_end {
                    let x0 = xp.add(t * in_f);
                    let x1 = xp.add((t + 1) * in_f);
                    let x2 = xp.add((t + 2) * in_f);
                    let x3 = xp.add((t + 3) * in_f);

                    let mut c00 = bv0;
                    let mut c01 = bv1;
                    let mut c10 = bv0;
                    let mut c11 = bv1;
                    let mut c20 = bv0;
                    let mut c21 = bv1;
                    let mut c30 = bv0;
                    let mut c31 = bv1;

                    let mut k = 0usize;
                    while k < k_vec {
                        let xv0 = vld1q_f32(x0.add(k));
                        let xv1 = vld1q_f32(x1.add(k));
                        let xv2 = vld1q_f32(x2.add(k));
                        let xv3 = vld1q_f32(x3.add(k));

                        macro_rules! kstep4 {
                            ($o:expr, $l:expr) => {{
                                let wp = w_mb.add((k + $o) * 8);
                                let w0 = vld1q_f32(wp);
                                let w1 = vld1q_f32(wp.add(4));
                                c00 = vfmaq_laneq_f32(c00, w0, xv0, $l);
                                c01 = vfmaq_laneq_f32(c01, w1, xv0, $l);
                                c10 = vfmaq_laneq_f32(c10, w0, xv1, $l);
                                c11 = vfmaq_laneq_f32(c11, w1, xv1, $l);
                                c20 = vfmaq_laneq_f32(c20, w0, xv2, $l);
                                c21 = vfmaq_laneq_f32(c21, w1, xv2, $l);
                                c30 = vfmaq_laneq_f32(c30, w0, xv3, $l);
                                c31 = vfmaq_laneq_f32(c31, w1, xv3, $l);
                            }};
                        }
                        kstep4!(0, 0);
                        kstep4!(1, 1);
                        kstep4!(2, 2);
                        kstep4!(3, 3);
                        k += 4;
                    }
                    while k < in_f {
                        let wp = w_mb.add(k * 8);
                        let w0 = vld1q_f32(wp);
                        let w1 = vld1q_f32(wp.add(4));
                        c00 = vfmaq_n_f32(c00, w0, *x0.add(k));
                        c01 = vfmaq_n_f32(c01, w1, *x0.add(k));
                        c10 = vfmaq_n_f32(c10, w0, *x1.add(k));
                        c11 = vfmaq_n_f32(c11, w1, *x1.add(k));
                        c20 = vfmaq_n_f32(c20, w0, *x2.add(k));
                        c21 = vfmaq_n_f32(c21, w1, *x2.add(k));
                        c30 = vfmaq_n_f32(c30, w0, *x3.add(k));
                        c31 = vfmaq_n_f32(c31, w1, *x3.add(k));
                        k += 1;
                    }

                    if full_block {
                        vst1q_f32(op.add(t * out_f + oc), c00);
                        vst1q_f32(op.add(t * out_f + oc + 4), c01);
                        vst1q_f32(op.add((t + 1) * out_f + oc), c10);
                        vst1q_f32(op.add((t + 1) * out_f + oc + 4), c11);
                        vst1q_f32(op.add((t + 2) * out_f + oc), c20);
                        vst1q_f32(op.add((t + 2) * out_f + oc + 4), c21);
                        vst1q_f32(op.add((t + 3) * out_f + oc), c30);
                        vst1q_f32(op.add((t + 3) * out_f + oc + 4), c31);
                    } else {
                        let pairs = [(c00, c01), (c10, c11), (c20, c21), (c30, c31)];
                        let mut tmp = [0.0f32; 8];
                        for (r, &(a, b)) in pairs.iter().enumerate() {
                            vst1q_f32(tmp.as_mut_ptr(), a);
                            vst1q_f32(tmp.as_mut_ptr().add(4), b);
                            let dst = op.add((t + r) * out_f + oc);
                            for lane in 0..rem {
                                *dst.add(lane) = tmp[lane];
                            }
                        }
                    }
                    t += 4;
                }

                // 1x8 frame tail (0..3 frames)
                while t < t_end {
                    let x0 = xp.add(t * in_f);
                    let mut c0 = bv0;
                    let mut c1 = bv1;
                    let mut k = 0usize;
                    while k < k_vec {
                        let xv = vld1q_f32(x0.add(k));
                        macro_rules! kstep1 {
                            ($o:expr, $l:expr) => {{
                                let wp = w_mb.add((k + $o) * 8);
                                c0 = vfmaq_laneq_f32(c0, vld1q_f32(wp), xv, $l);
                                c1 = vfmaq_laneq_f32(c1, vld1q_f32(wp.add(4)), xv, $l);
                            }};
                        }
                        kstep1!(0, 0);
                        kstep1!(1, 1);
                        kstep1!(2, 2);
                        kstep1!(3, 3);
                        k += 4;
                    }
                    while k < in_f {
                        let wp = w_mb.add(k * 8);
                        let xv = *x0.add(k);
                        c0 = vfmaq_n_f32(c0, vld1q_f32(wp), xv);
                        c1 = vfmaq_n_f32(c1, vld1q_f32(wp.add(4)), xv);
                        k += 1;
                    }
                    if full_block {
                        vst1q_f32(op.add(t * out_f + oc), c0);
                        vst1q_f32(op.add(t * out_f + oc + 4), c1);
                    } else {
                        let mut tmp = [0.0f32; 8];
                        vst1q_f32(tmp.as_mut_ptr(), c0);
                        vst1q_f32(tmp.as_mut_ptr().add(4), c1);
                        let dst = op.add(t * out_f + oc);
                        for lane in 0..rem {
                            *dst.add(lane) = tmp[lane];
                        }
                    }
                    t += 1;
                }
            }
            tb = t_end;
        }
    }
}

#[cfg(all(not(target_arch = "aarch64"), any(not(target_os = "macos"), test)))]
fn linear_packed_chunk(
    packed: &PackedLinearOc8,
    bias: &[f32],
    x: &[f32],
    t_len: usize,
    out: &mut [f32],
) {
    let in_f = packed.in_f;
    let out_f = packed.out_f;
    for t in 0..t_len {
        let x_row = &x[t * in_f..(t + 1) * in_f];
        let o_row = &mut out[t * out_f..(t + 1) * out_f];
        for mb in 0..packed.m_blocks {
            let oc = mb * 8;
            let rem = (out_f - oc).min(8);
            let mut acc = [0.0f32; 8];
            for lane in 0..rem {
                acc[lane] = bias[oc + lane];
            }
            let mb_off = mb * in_f * 8;
            for k in 0..in_f {
                let xv = x_row[k];
                let w_off = mb_off + k * 8;
                for lane in 0..8 {
                    acc[lane] += xv * packed.data[w_off + lane];
                }
            }
            o_row[oc..oc + rem].copy_from_slice(&acc[..rem]);
        }
    }
}

/// Multi-head scaled dot-product attention writing into frame-major `ctx [T, n_heads * head_dim]`.
/// Runs heads in parallel via `std::thread::scope` when `t_frames >= 96 && n_heads >= 2`,
/// with each head writing to a disjoint slice of `ctx_heads` and using its own `scores` buffer.
#[allow(clippy::too_many_arguments)]
fn multi_head_attention_into(
    q_heads: &[f32],
    k_heads: &[f32],
    v_heads: &[f32],
    n_heads: usize,
    t_frames: usize,
    head_dim: usize,
    scale: f32,
    scores_all: &mut [f32],
    ctx_heads: &mut [f32],
    ctx_out: &mut [f32],
) {
    let d_model = n_heads * head_dim;
    let head_elems = t_frames * head_dim;
    assert_eq!(q_heads.len(), n_heads * head_elems);
    assert_eq!(k_heads.len(), n_heads * head_elems);
    assert_eq!(v_heads.len(), n_heads * head_elems);
    assert_eq!(scores_all.len(), n_heads * t_frames);
    assert_eq!(ctx_heads.len(), n_heads * head_elems);
    assert_eq!(ctx_out.len(), t_frames * d_model);
    if n_heads == 0 || t_frames == 0 || head_dim == 0 {
        return;
    }

    // On macOS, split AMX multi-head attention into 3 phases:
    //   (1) Sequential AMX `Q @ K^T` per head (saturates Apple Silicon AMX with 0 lock contention)
    //   (2) Parallel in-place NEON softmax across heads (eliminates the single-thread softmax wall)
    //   (3) Sequential AMX `P @ V` per head
    #[cfg(target_os = "macos")]
    if t_frames >= 64 && head_dim >= 16 {
        if let Some(tt) = t_frames.checked_mul(t_frames) {
            if let Some(total_tt) = n_heads.checked_mul(tt) {
                thread_local! {
                    static AMX_ATTN_ALL: std::cell::RefCell<Vec<f32>> =
                        const { std::cell::RefCell::new(Vec::new()) };
                }
                let handled = AMX_ATTN_ALL.with(|cell| {
                    let mut buf = cell.borrow_mut();
                    if buf.len() < total_tt {
                        buf.resize(total_tt, 0.0);
                    }
                    let attn_all = &mut buf[..total_tt];

                    // Phase 1: AMX Q @ K^T across all heads
                    for head in 0..n_heads {
                        let qk_base = head * head_elems;
                        let a_base = head * tt;
                        if !crate::nn::try_amx_gemm_nt_f32(
                            &q_heads[qk_base..qk_base + head_elems],
                            &k_heads[qk_base..qk_base + head_elems],
                            t_frames,
                            t_frames,
                            head_dim,
                            scale,
                            &mut attn_all[a_base..a_base + tt],
                        ) {
                            return false;
                        }
                    }

                    // Phase 2: In-place NEON softmax (parallel across heads only when T >= 384,
                    // eliminating 18 redundant pthread spawns per short T=170 call).
                    let max_threads = flow2_worker_threads();
                    if t_frames >= 384 && n_heads >= 2 && max_threads > 1 {
                        let n_threads = max_threads.min(n_heads);
                        let heads_per_worker = n_heads.div_ceil(n_threads);
                        let chunk_elems = heads_per_worker * tt;
                        std::thread::scope(|scope| {
                            let mut iter = attn_all.chunks_mut(chunk_elems);
                            let first = iter.next();
                            for chunk in iter {
                                let sub_rows = chunk.len() / t_frames;
                                scope.spawn(move || {
                                    softmax_rows_inplace_f32(chunk, sub_rows, t_frames);
                                });
                            }
                            if let Some(chunk) = first {
                                let sub_rows = chunk.len() / t_frames;
                                softmax_rows_inplace_f32(chunk, sub_rows, t_frames);
                            }
                        });
                    } else {
                        softmax_rows_inplace_f32(attn_all, n_heads * t_frames, t_frames);
                    }

                    // Phase 3: AMX P @ V across all heads
                    for head in 0..n_heads {
                        let qk_base = head * head_elems;
                        let a_base = head * tt;
                        if !crate::nn::try_amx_gemm_nn_f32(
                            &attn_all[a_base..a_base + tt],
                            &v_heads[qk_base..qk_base + head_elems],
                            t_frames,
                            head_dim,
                            t_frames,
                            1.0,
                            &mut ctx_heads[qk_base..qk_base + head_elems],
                        ) {
                            return false;
                        }
                    }
                    true
                });

                if handled {
                    for t in 0..t_frames {
                        let dst_row = &mut ctx_out[t * d_model..(t + 1) * d_model];
                        for head in 0..n_heads {
                            let src_off = head * head_elems + t * head_dim;
                            let dst_off = head * head_dim;
                            dst_row[dst_off..dst_off + head_dim]
                                .copy_from_slice(&ctx_heads[src_off..src_off + head_dim]);
                        }
                    }
                    return;
                }
            }
        }
    }

    let max_threads = flow2_worker_threads();
    if t_frames >= 96 && n_heads >= 2 && max_threads > 1 {
        let n_threads = max_threads.min(n_heads);
        let heads_per_worker = n_heads.div_ceil(n_threads);
        let qkv_chunk = heads_per_worker * head_elems;
        let sc_chunk = heads_per_worker * t_frames;

        std::thread::scope(|scope| {
            let mut q_it = q_heads.chunks(qkv_chunk);
            let mut k_it = k_heads.chunks(qkv_chunk);
            let mut v_it = v_heads.chunks(qkv_chunk);
            let mut sc_it = scores_all.chunks_mut(sc_chunk);
            let mut dst_it = ctx_heads.chunks_mut(qkv_chunk);

            let first = (
                q_it.next(),
                k_it.next(),
                v_it.next(),
                sc_it.next(),
                dst_it.next(),
            );

            for ((((q_c, k_c), v_c), sc_c), dst_c) in
                q_it.zip(k_it).zip(v_it).zip(sc_it).zip(dst_it)
            {
                let sub_heads = q_c.len() / head_elems;
                scope.spawn(move || {
                    for h in 0..sub_heads {
                        let base = h * head_elems;
                        let s_base = h * t_frames;
                        attention_single_head(
                            &q_c[base..base + head_elems],
                            &k_c[base..base + head_elems],
                            &v_c[base..base + head_elems],
                            t_frames,
                            head_dim,
                            scale,
                            &mut sc_c[s_base..s_base + t_frames],
                            &mut dst_c[base..base + head_elems],
                        );
                    }
                });
            }

            if let (Some(q_c), Some(k_c), Some(v_c), Some(sc_c), Some(dst_c)) = first {
                let sub_heads = q_c.len() / head_elems;
                for h in 0..sub_heads {
                    let base = h * head_elems;
                    let s_base = h * t_frames;
                    attention_single_head(
                        &q_c[base..base + head_elems],
                        &k_c[base..base + head_elems],
                        &v_c[base..base + head_elems],
                        t_frames,
                        head_dim,
                        scale,
                        &mut sc_c[s_base..s_base + t_frames],
                        &mut dst_c[base..base + head_elems],
                    );
                }
            }
        });
    } else {
        for head in 0..n_heads {
            let base = head * head_elems;
            let s_base = head * t_frames;
            attention_single_head(
                &q_heads[base..base + head_elems],
                &k_heads[base..base + head_elems],
                &v_heads[base..base + head_elems],
                t_frames,
                head_dim,
                scale,
                &mut scores_all[s_base..s_base + t_frames],
                &mut ctx_heads[base..base + head_elems],
            );
        }
    }

    // Interleave head-major ctx_heads [n_heads, T, head_dim] -> frame-major ctx_out [T, d_model]
    for t in 0..t_frames {
        let dst_row = &mut ctx_out[t * d_model..(t + 1) * d_model];
        for head in 0..n_heads {
            let src_off = head * head_elems + t * head_dim;
            let dst_off = head * head_dim;
            dst_row[dst_off..dst_off + head_dim]
                .copy_from_slice(&ctx_heads[src_off..src_off + head_dim]);
        }
    }
}

/// Apple Silicon AMX single-head scaled dot-product attention (`Q @ K^T` via `gemm_nt`,
/// numerically stable in-place NEON row-wise softmax, `P @ V` via `gemm_nn`).
/// Returns `true` if handled on AMX, `false` to fall back to the NEON/scalar path.
#[cfg(target_os = "macos")]
fn try_attention_single_head_amx(
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    t_frames: usize,
    head_dim: usize,
    scale: f32,
    out_h: &mut [f32],
) -> bool {
    if t_frames < 64 || head_dim < 16 {
        return false;
    }
    let Some(tt) = t_frames.checked_mul(t_frames) else {
        return false;
    };
    thread_local! {
        static AMX_ATTN_MAT: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    AMX_ATTN_MAT.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < tt {
            buf.resize(tt, 0.0);
        }
        let attn = &mut buf[..tt];

        // 1. attn [T, T] = scale * (Q [T, d] @ K^T [d, T])
        if !crate::nn::try_amx_gemm_nt_f32(q_h, k_h, t_frames, t_frames, head_dim, scale, attn) {
            return false;
        }

        // 2. Numerically stable in-place row-wise NEON softmax on attn [T, T]
        softmax_rows_inplace_f32(attn, t_frames, t_frames);

        // 3. out_h [T, d] = P [T, T] @ V [T, d]
        crate::nn::try_amx_gemm_nn_f32(attn, v_h, t_frames, head_dim, t_frames, 1.0, out_h)
    })
}

/// AArch64 NEON-vectorized single-head scaled dot-product attention (`Q @ K^T` + softmax + `P @ V`).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn attention_single_head(
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    t_frames: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    out_h: &mut [f32],
) {
    use std::arch::aarch64::*;

    let expected = t_frames.checked_mul(head_dim).expect("attention size overflow");
    assert_eq!(q_h.len(), expected);
    assert_eq!(k_h.len(), expected);
    assert_eq!(v_h.len(), expected);
    assert_eq!(scores.len(), t_frames);
    assert_eq!(out_h.len(), expected);
    if t_frames == 0 || head_dim == 0 {
        return;
    }

    #[cfg(target_os = "macos")]
    if try_attention_single_head_amx(q_h, k_h, v_h, t_frames, head_dim, scale, out_h) {
        return;
    }

    let qp = q_h.as_ptr();
    let kp = k_h.as_ptr();
    let vp = v_h.as_ptr();
    let sp = scores.as_mut_ptr();
    let op = out_h.as_mut_ptr();
    let d_vec16 = head_dim & !15;
    let d_vec8 = head_dim & !7;
    let d_vec4 = head_dim & !3;

    // SAFETY: All slice lengths were verified exact and overflow-free above; `scores` and `out_h`
    // are disjoint mutable slices that do not alias `q_h`, `k_h`, or `v_h`; target is `aarch64`
    // with mandatory AdvSIMD/NEON (`vld1q_f32`/`vst1q_f32` require only `f32` alignment).
    // Every inner loop enforces strict upper bounds (`s + 4 <= t_frames`, `d < d_vec* <= head_dim`,
    // and `head_dim == 64` exact check for the 16-register streaming `P @ V` path).
    unsafe {
        let scale_v = vdupq_n_f32(scale);
        for t in 0..t_frames {
            let q_row = qp.add(t * head_dim);
            let mut max_score = f32::NEG_INFINITY;

            // 1. Q @ K^T: process 4 keys simultaneously for 4x Q reuse + 4 independent FMA chains.
            let mut s = 0usize;
            while s + 4 <= t_frames {
                let k0 = kp.add(s * head_dim);
                let k1 = kp.add((s + 1) * head_dim);
                let k2 = kp.add((s + 2) * head_dim);
                let k3 = kp.add((s + 3) * head_dim);

                let mut a0 = vdupq_n_f32(0.0);
                let mut a1 = vdupq_n_f32(0.0);
                let mut a2 = vdupq_n_f32(0.0);
                let mut a3 = vdupq_n_f32(0.0);
                let mut b0 = vdupq_n_f32(0.0);
                let mut b1 = vdupq_n_f32(0.0);
                let mut b2 = vdupq_n_f32(0.0);
                let mut b3 = vdupq_n_f32(0.0);

                let mut d = 0usize;
                while d < d_vec8 {
                    let qv0 = vld1q_f32(q_row.add(d));
                    let qv1 = vld1q_f32(q_row.add(d + 4));
                    a0 = vfmaq_f32(a0, qv0, vld1q_f32(k0.add(d)));
                    b0 = vfmaq_f32(b0, qv1, vld1q_f32(k0.add(d + 4)));
                    a1 = vfmaq_f32(a1, qv0, vld1q_f32(k1.add(d)));
                    b1 = vfmaq_f32(b1, qv1, vld1q_f32(k1.add(d + 4)));
                    a2 = vfmaq_f32(a2, qv0, vld1q_f32(k2.add(d)));
                    b2 = vfmaq_f32(b2, qv1, vld1q_f32(k2.add(d + 4)));
                    a3 = vfmaq_f32(a3, qv0, vld1q_f32(k3.add(d)));
                    b3 = vfmaq_f32(b3, qv1, vld1q_f32(k3.add(d + 4)));
                    d += 8;
                }
                a0 = vaddq_f32(a0, b0);
                a1 = vaddq_f32(a1, b1);
                a2 = vaddq_f32(a2, b2);
                a3 = vaddq_f32(a3, b3);
                while d < d_vec4 {
                    let qv = vld1q_f32(q_row.add(d));
                    a0 = vfmaq_f32(a0, qv, vld1q_f32(k0.add(d)));
                    a1 = vfmaq_f32(a1, qv, vld1q_f32(k1.add(d)));
                    a2 = vfmaq_f32(a2, qv, vld1q_f32(k2.add(d)));
                    a3 = vfmaq_f32(a3, qv, vld1q_f32(k3.add(d)));
                    d += 4;
                }

                let ab = vpaddq_f32(a0, a1);
                let cd = vpaddq_f32(a2, a3);
                let mut dots = [0.0f32; 4];
                vst1q_f32(dots.as_mut_ptr(), vpaddq_f32(ab, cd));

                if d_vec4 < head_dim {
                    let mut t0 = 0.0f32;
                    let mut t1 = 0.0f32;
                    let mut t2 = 0.0f32;
                    let mut t3 = 0.0f32;
                    for j in d_vec4..head_dim {
                        let qj = *q_row.add(j);
                        t0 += qj * *k0.add(j);
                        t1 += qj * *k1.add(j);
                        t2 += qj * *k2.add(j);
                        t3 += qj * *k3.add(j);
                    }
                    dots[0] += t0;
                    dots[1] += t1;
                    dots[2] += t2;
                    dots[3] += t3;
                }

                let sc_v = vmulq_f32(vld1q_f32(dots.as_ptr()), scale_v);
                vst1q_f32(sp.add(s), sc_v);
                let local_max = vmaxvq_f32(sc_v);
                if local_max > max_score {
                    max_score = local_max;
                }
                s += 4;
            }

            // Remaining 0..3 keys with 4-way unrolled NEON dot product.
            while s < t_frames {
                let k_row = kp.add(s * head_dim);
                let mut s0 = vdupq_n_f32(0.0);
                let mut s1 = vdupq_n_f32(0.0);
                let mut s2 = vdupq_n_f32(0.0);
                let mut s3 = vdupq_n_f32(0.0);
                let mut d = 0usize;
                while d < d_vec16 {
                    s0 = vfmaq_f32(s0, vld1q_f32(q_row.add(d)), vld1q_f32(k_row.add(d)));
                    s1 = vfmaq_f32(s1, vld1q_f32(q_row.add(d + 4)), vld1q_f32(k_row.add(d + 4)));
                    s2 = vfmaq_f32(s2, vld1q_f32(q_row.add(d + 8)), vld1q_f32(k_row.add(d + 8)));
                    s3 = vfmaq_f32(
                        s3,
                        vld1q_f32(q_row.add(d + 12)),
                        vld1q_f32(k_row.add(d + 12)),
                    );
                    d += 16;
                }
                let mut acc = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
                while d < d_vec4 {
                    acc = vfmaq_f32(acc, vld1q_f32(q_row.add(d)), vld1q_f32(k_row.add(d)));
                    d += 4;
                }
                let mut dot = vaddvq_f32(acc);
                while d < head_dim {
                    dot += *q_row.add(d) * *k_row.add(d);
                    d += 1;
                }
                let sc = dot * scale;
                *sp.add(s) = sc;
                if sc > max_score {
                    max_score = sc;
                }
                s += 1;
            }

            // 2. Numerically stable softmax + NEON normalization
            let mut sum_exp = 0.0f32;
            for idx in 0..t_frames {
                let w = (*sp.add(idx) - max_score).exp();
                *sp.add(idx) = w;
                sum_exp += w;
            }
            let inv_sum = 1.0f32 / sum_exp.max(1e-20);
            let s_vec4 = t_frames & !3;
            let mut idx = 0usize;
            while idx < s_vec4 {
                let wv = vmulq_n_f32(vld1q_f32(sp.add(idx)), inv_sum);
                vst1q_f32(sp.add(idx), wv);
                idx += 4;
            }
            while idx < t_frames {
                *sp.add(idx) *= inv_sum;
                idx += 1;
            }

            // 3. P @ V: accumulate contiguous head_dim output in NEON registers via vfmaq_n_f32.
            let dst = op.add(t * head_dim);
            if head_dim == 64 {
                // Production VOXFLOW2 shape (d_model=256, n_heads=4 -> head_dim=64):
                // hold all 64 outputs in 16 NEON registers and stream V once sequentially.
                let mut o0 = vdupq_n_f32(0.0);
                let mut o1 = vdupq_n_f32(0.0);
                let mut o2 = vdupq_n_f32(0.0);
                let mut o3 = vdupq_n_f32(0.0);
                let mut o4 = vdupq_n_f32(0.0);
                let mut o5 = vdupq_n_f32(0.0);
                let mut o6 = vdupq_n_f32(0.0);
                let mut o7 = vdupq_n_f32(0.0);
                let mut o8 = vdupq_n_f32(0.0);
                let mut o9 = vdupq_n_f32(0.0);
                let mut o10 = vdupq_n_f32(0.0);
                let mut o11 = vdupq_n_f32(0.0);
                let mut o12 = vdupq_n_f32(0.0);
                let mut o13 = vdupq_n_f32(0.0);
                let mut o14 = vdupq_n_f32(0.0);
                let mut o15 = vdupq_n_f32(0.0);

                for s_idx in 0..t_frames {
                    let w = *sp.add(s_idx);
                    let vr = vp.add(s_idx * 64);
                    o0 = vfmaq_n_f32(o0, vld1q_f32(vr), w);
                    o1 = vfmaq_n_f32(o1, vld1q_f32(vr.add(4)), w);
                    o2 = vfmaq_n_f32(o2, vld1q_f32(vr.add(8)), w);
                    o3 = vfmaq_n_f32(o3, vld1q_f32(vr.add(12)), w);
                    o4 = vfmaq_n_f32(o4, vld1q_f32(vr.add(16)), w);
                    o5 = vfmaq_n_f32(o5, vld1q_f32(vr.add(20)), w);
                    o6 = vfmaq_n_f32(o6, vld1q_f32(vr.add(24)), w);
                    o7 = vfmaq_n_f32(o7, vld1q_f32(vr.add(28)), w);
                    o8 = vfmaq_n_f32(o8, vld1q_f32(vr.add(32)), w);
                    o9 = vfmaq_n_f32(o9, vld1q_f32(vr.add(36)), w);
                    o10 = vfmaq_n_f32(o10, vld1q_f32(vr.add(40)), w);
                    o11 = vfmaq_n_f32(o11, vld1q_f32(vr.add(44)), w);
                    o12 = vfmaq_n_f32(o12, vld1q_f32(vr.add(48)), w);
                    o13 = vfmaq_n_f32(o13, vld1q_f32(vr.add(52)), w);
                    o14 = vfmaq_n_f32(o14, vld1q_f32(vr.add(56)), w);
                    o15 = vfmaq_n_f32(o15, vld1q_f32(vr.add(60)), w);
                }

                vst1q_f32(dst, o0);
                vst1q_f32(dst.add(4), o1);
                vst1q_f32(dst.add(8), o2);
                vst1q_f32(dst.add(12), o3);
                vst1q_f32(dst.add(16), o4);
                vst1q_f32(dst.add(20), o5);
                vst1q_f32(dst.add(24), o6);
                vst1q_f32(dst.add(28), o7);
                vst1q_f32(dst.add(32), o8);
                vst1q_f32(dst.add(36), o9);
                vst1q_f32(dst.add(40), o10);
                vst1q_f32(dst.add(44), o11);
                vst1q_f32(dst.add(48), o12);
                vst1q_f32(dst.add(52), o13);
                vst1q_f32(dst.add(56), o14);
                vst1q_f32(dst.add(60), o15);
            } else {
                let mut d = 0usize;
                while d < d_vec16 {
                    let mut o0 = vdupq_n_f32(0.0);
                    let mut o1 = vdupq_n_f32(0.0);
                    let mut o2 = vdupq_n_f32(0.0);
                    let mut o3 = vdupq_n_f32(0.0);
                    for s_idx in 0..t_frames {
                        let w = *sp.add(s_idx);
                        let vr = vp.add(s_idx * head_dim + d);
                        o0 = vfmaq_n_f32(o0, vld1q_f32(vr), w);
                        o1 = vfmaq_n_f32(o1, vld1q_f32(vr.add(4)), w);
                        o2 = vfmaq_n_f32(o2, vld1q_f32(vr.add(8)), w);
                        o3 = vfmaq_n_f32(o3, vld1q_f32(vr.add(12)), w);
                    }
                    vst1q_f32(dst.add(d), o0);
                    vst1q_f32(dst.add(d + 4), o1);
                    vst1q_f32(dst.add(d + 8), o2);
                    vst1q_f32(dst.add(d + 12), o3);
                    d += 16;
                }
                while d < d_vec4 {
                    let mut o0 = vdupq_n_f32(0.0);
                    for s_idx in 0..t_frames {
                        let w = *sp.add(s_idx);
                        let vr = vp.add(s_idx * head_dim + d);
                        o0 = vfmaq_n_f32(o0, vld1q_f32(vr), w);
                    }
                    vst1q_f32(dst.add(d), o0);
                    d += 4;
                }
                while d < head_dim {
                    let mut acc = 0.0f32;
                    for s_idx in 0..t_frames {
                        acc += *sp.add(s_idx) * *vp.add(s_idx * head_dim + d);
                    }
                    *dst.add(d) = acc;
                    d += 1;
                }
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
fn attention_single_head(
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    t_frames: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    out_h: &mut [f32],
) {
    for t in 0..t_frames {
        let q_row = &q_h[t * head_dim..(t + 1) * head_dim];
        let mut max_score = f32::NEG_INFINITY;
        for s in 0..t_frames {
            let k_row = &k_h[s * head_dim..(s + 1) * head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q_row[d] * k_row[d];
            }
            let sc = dot * scale;
            scores[s] = sc;
            if sc > max_score {
                max_score = sc;
            }
        }
        let mut sum_exp = 0.0f32;
        for s in 0..t_frames {
            let w = (scores[s] - max_score).exp();
            scores[s] = w;
            sum_exp += w;
        }
        let inv_sum = 1.0f32 / sum_exp.max(1e-20);
        let dst = &mut out_h[t * head_dim..(t + 1) * head_dim];
        dst.fill(0.0);
        for s in 0..t_frames {
            let w = scores[s] * inv_sum;
            let v_row = &v_h[s * head_dim..(s + 1) * head_dim];
            for d in 0..head_dim {
                dst[d] += w * v_row[d];
            }
        }
    }
}

// ============================================================================
// M5: Zero-Alloc Frame-Major RK2 Refiner Arena & Fused Register-Accumulated Conv1d
// ============================================================================

struct CachedRefinerPack {
    ref_ch: usize,
    dims: Vec<(usize, usize, usize, usize, usize)>,
    raw_weights: Vec<f32>,
    packed_weights: Vec<f32>,
    packed_offsets: Vec<Option<(usize, usize)>>,
}

impl CachedRefinerPack {
    fn matches(&self, ref_ch: usize, ref_blocks: &[DilatedResBlock]) -> bool {
        if self.ref_ch != ref_ch || self.dims.len() != ref_blocks.len() {
            return false;
        }
        let mut off = 0usize;
        for (blk, &dim_t) in ref_blocks.iter().zip(self.dims.iter()) {
            let c = &blk.conv;
            if (c.c_in, c.c_out, c.kernel_size, c.stride, c.dilation) != dim_t {
                return false;
            }
            let n = c.weight.len();
            if off + n > self.raw_weights.len() {
                return false;
            }
            let cached = &self.raw_weights[off..off + n];
            if !cached
                .iter()
                .zip(c.weight.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
            {
                return false;
            }
            off += n;
        }
        off == self.raw_weights.len()
    }

    fn build(ref_ch: usize, ref_blocks: &[DilatedResBlock]) -> Self {
        let mut total_packed = 0usize;
        let mut total_raw = 0usize;
        let mut dims = Vec::with_capacity(ref_blocks.len());
        let mut packed_offsets = Vec::with_capacity(ref_blocks.len());
        for blk in ref_blocks {
            let conv = &blk.conv;
            dims.push((
                conv.c_in,
                conv.c_out,
                conv.kernel_size,
                conv.stride,
                conv.dilation,
            ));
            total_raw += conv.weight.len();
            if conv.c_in == ref_ch
                && conv.c_out == ref_ch
                && conv.stride == 1
                && ref_ch % 8 == 0
                && ref_ch > 0
                && conv.kernel_size > 0
            {
                let len = conv.c_out * conv.c_in * conv.kernel_size;
                packed_offsets.push(Some((total_packed, len)));
                total_packed += len;
            } else {
                packed_offsets.push(None);
            }
        }

        let mut raw_weights = Vec::with_capacity(total_raw);
        let mut packed_weights = vec![0.0f32; total_packed];
        for (blk, slot) in ref_blocks.iter().zip(packed_offsets.iter()) {
            raw_weights.extend_from_slice(&blk.conv.weight);
            if let Some((start, len)) = *slot {
                pack_conv1d_mb8(&blk.conv, &mut packed_weights[start..start + len]);
            }
        }

        Self {
            ref_ch,
            dims,
            raw_weights,
            packed_weights,
            packed_offsets,
        }
    }
}

/// Thread-safe bounded cache of packed refiner weights keyed by exact bit-level weight equality.
/// Avoids repacking `pack_conv1d_mb8` on repeated `refine_steps > 0` calls while remaining
/// non-breaking for external struct literals of `VoxFlow2Model` (e.g., `lib.rs` tests).
fn get_or_build_refiner_pack(
    ref_ch: usize,
    ref_blocks: &[DilatedResBlock],
) -> Arc<CachedRefinerPack> {
    static CACHE: OnceLock<Mutex<Vec<Arc<CachedRefinerPack>>>> = OnceLock::new();
    const MAX_ENTRIES: usize = 4;

    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.iter().find(|entry| entry.matches(ref_ch, ref_blocks)) {
            return Arc::clone(hit);
        }
    }

    let built = Arc::new(CachedRefinerPack::build(ref_ch, ref_blocks));
    if let Ok(mut guard) = cache.lock() {
        if let Some(hit) = guard.iter().find(|entry| entry.matches(ref_ch, ref_blocks)) {
            return Arc::clone(hit);
        }
        if guard.len() >= MAX_ENTRIES {
            guard.remove(0);
        }
        guard.push(Arc::clone(&built));
    }
    built
}

struct RefinerArena {
    ref_inp_fm: Vec<f32>,
    r_mid_fm: Vec<f32>,
    vel_fm: Vec<f32>,
    h_a: Vec<f32>,
    h_b: Vec<f32>,
    pack: Arc<CachedRefinerPack>,
}

impl RefinerArena {
    fn new(
        n_frames: usize,
        ref_in_dim: usize,
        ref_ch: usize,
        n_mels: usize,
        ref_blocks: &[DilatedResBlock],
    ) -> Self {
        let pack = get_or_build_refiner_pack(ref_ch, ref_blocks);

        Self {
            ref_inp_fm: vec![0.0f32; n_frames * ref_in_dim],
            r_mid_fm: vec![0.0f32; n_frames * n_mels],
            vel_fm: vec![0.0f32; n_frames * n_mels],
            h_a: vec![0.0f32; n_frames * ref_ch],
            h_b: vec![0.0f32; n_frames * ref_ch],
            pack,
        }
    }
}

/// Pack `[c_out, c_in, k]` Conv1d weights into `[c_out/8, k, c_in, 8]` for sequential
/// register-accumulated NEON streaming across all kernel taps.
fn pack_conv1d_mb8(conv: &Conv1d, dst: &mut [f32]) {
    let c_out = conv.c_out;
    let c_in = conv.c_in;
    let k = conv.kernel_size;
    assert_eq!(c_out % 8, 0);
    assert_eq!(conv.weight.len(), c_out * c_in * k);
    assert_eq!(dst.len(), c_out * c_in * k);
    let m_blocks = c_out / 8;
    for mb in 0..m_blocks {
        for ki in 0..k {
            for ic in 0..c_in {
                let d_base = ((mb * k + ki) * c_in + ic) * 8;
                for lane in 0..8 {
                    let oc = mb * 8 + lane;
                    dst[d_base + lane] = conv.weight[(oc * c_in + ic) * k + ki];
                }
            }
        }
    }
}

/// Fused frame-major `DilatedResBlock`: `out = x + SiLU(LayerNorm(Conv1d(x)))`.
/// Keeps all output accumulators in registers across all `k` taps (`k=5` zero intermediate writes).
#[cfg(target_arch = "aarch64")]
fn dilated_resblock_fm_fused(
    w_packed: &[f32],
    blk: &DilatedResBlock,
    x: &[f32],
    t_len: usize,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    let conv = &blk.conv;
    let ln = &blk.norm;
    let c = conv.c_in;
    let k = conv.kernel_size;
    assert_eq!(conv.c_out, c);
    assert_eq!(conv.stride, 1);
    assert_eq!(c % 8, 0);
    assert_eq!(ln.channels, c);
    assert_eq!(ln.weight.len(), c);
    assert_eq!(ln.bias.len(), c);
    assert_eq!(conv.bias.len(), c);
    let expected_w = c
        .checked_mul(c)
        .and_then(|v| v.checked_mul(k))
        .expect("conv weight overflow");
    assert_eq!(w_packed.len(), expected_w);
    let expected_x = t_len.checked_mul(c).expect("tensor size overflow");
    assert_eq!(x.len(), expected_x);
    assert_eq!(out.len(), expected_x);
    if t_len == 0 || c == 0 {
        return;
    }

    let pad = conv.padding as isize;
    let dil = conv.dilation as isize;
    let t_i = t_len as isize;
    let m_blocks = c / 8;

    // SAFETY: All dimensions and slice lengths were checked above with overflow guards;
    // `x` and `out` are non-overlapping via Rust borrow rules; target is `aarch64` with
    // mandatory NEON; `c % 8 == 0` guarantees `c` is a multiple of 4 for `ic += 4` stepping;
    // every pointer load/store stays strictly within `0..t_len` and `0..c`.
    // Loop order `t` outer (4 frames) keeps each 3 KiB output tile hot in L1D so
    // LayerNorm + SiLU + Residual execute immediately on resident data with sequential writes.
    let inv_c = 1.0f32 / (c as f32);
    unsafe {
        let wp_base = w_packed.as_ptr();
        let xp = x.as_ptr();
        let op = out.as_mut_ptr();
        let bp = conv.bias.as_ptr();

        let mut t = 0usize;
        while t + 4 <= t_len {
            for mb in 0..m_blocks {
                let oc = mb * 8;
                let bv0 = vld1q_f32(bp.add(oc));
                let bv1 = vld1q_f32(bp.add(oc + 4));
                let w_mb = wp_base.add(mb * k * c * 8);

                let mut c00 = bv0;
                let mut c01 = bv1;
                let mut c10 = bv0;
                let mut c11 = bv1;
                let mut c20 = bv0;
                let mut c21 = bv1;
                let mut c30 = bv0;
                let mut c31 = bv1;

                let mut ki = 0usize;
                while ki < k {
                    let off = (ki as isize) * dil - pad;
                    let w_ki = w_mb.add(ki * c * 8);
                    let st0 = t as isize + off;
                    let st3 = st0 + 3;
                    if st0 >= 0 && st3 < t_i {
                        let s0 = st0 as usize;
                        let x0 = xp.add(s0 * c);
                        let x1 = xp.add((s0 + 1) * c);
                        let x2 = xp.add((s0 + 2) * c);
                        let x3 = xp.add((s0 + 3) * c);
                        let mut ic = 0usize;
                        while ic < c {
                            let xv0 = vld1q_f32(x0.add(ic));
                            let xv1 = vld1q_f32(x1.add(ic));
                            let xv2 = vld1q_f32(x2.add(ic));
                            let xv3 = vld1q_f32(x3.add(ic));
                            macro_rules! kstep {
                                ($o:expr, $l:expr) => {{
                                    let wp = w_ki.add((ic + $o) * 8);
                                    let w0 = vld1q_f32(wp);
                                    let w1 = vld1q_f32(wp.add(4));
                                    c00 = vfmaq_laneq_f32(c00, w0, xv0, $l);
                                    c01 = vfmaq_laneq_f32(c01, w1, xv0, $l);
                                    c10 = vfmaq_laneq_f32(c10, w0, xv1, $l);
                                    c11 = vfmaq_laneq_f32(c11, w1, xv1, $l);
                                    c20 = vfmaq_laneq_f32(c20, w0, xv2, $l);
                                    c21 = vfmaq_laneq_f32(c21, w1, xv2, $l);
                                    c30 = vfmaq_laneq_f32(c30, w0, xv3, $l);
                                    c31 = vfmaq_laneq_f32(c31, w1, xv3, $l);
                                }};
                            }
                            kstep!(0, 0);
                            kstep!(1, 1);
                            kstep!(2, 2);
                            kstep!(3, 3);
                            ic += 4;
                        }
                    } else {
                        for lane in 0..4 {
                            let st = st0 + lane as isize;
                            if st >= 0 && st < t_i {
                                let x_ptr = xp.add((st as usize) * c);
                                let (ca, cb) = match lane {
                                    0 => (&mut c00, &mut c01),
                                    1 => (&mut c10, &mut c11),
                                    2 => (&mut c20, &mut c21),
                                    _ => (&mut c30, &mut c31),
                                };
                                for ic in 0..c {
                                    let wp = w_ki.add(ic * 8);
                                    let xv = *x_ptr.add(ic);
                                    *ca = vfmaq_n_f32(*ca, vld1q_f32(wp), xv);
                                    *cb = vfmaq_n_f32(*cb, vld1q_f32(wp.add(4)), xv);
                                }
                            }
                        }
                    }
                    ki += 1;
                }

                vst1q_f32(op.add(t * c + oc), c00);
                vst1q_f32(op.add(t * c + oc + 4), c01);
                vst1q_f32(op.add((t + 1) * c + oc), c10);
                vst1q_f32(op.add((t + 1) * c + oc + 4), c11);
                vst1q_f32(op.add((t + 2) * c + oc), c20);
                vst1q_f32(op.add((t + 2) * c + oc + 4), c21);
                vst1q_f32(op.add((t + 3) * c + oc), c30);
                vst1q_f32(op.add((t + 3) * c + oc + 4), c31);
            }

            // Immediately fuse LayerNorm + SiLU + Residual on the 4 L1-hot output frames.
            for lane in 0..4 {
                let row = &mut out[(t + lane) * c..(t + lane + 1) * c];
                let xrow = &x[(t + lane) * c..(t + lane + 1) * c];
                let (mean, inv_std) = row_mean_inv_std(row, inv_c, ln.eps);
                for ch in 0..c {
                    let v = (row[ch] - mean) * inv_std * ln.weight[ch] + ln.bias[ch];
                    row[ch] = xrow[ch] + v / (1.0 + (-v).exp());
                }
            }
            t += 4;
        }

        while t < t_len {
            for mb in 0..m_blocks {
                let oc = mb * 8;
                let w_mb = wp_base.add(mb * k * c * 8);
                let mut c0 = vld1q_f32(bp.add(oc));
                let mut c1 = vld1q_f32(bp.add(oc + 4));
                for ki in 0..k {
                    let st = t as isize + (ki as isize) * dil - pad;
                    if st >= 0 && st < t_i {
                        let w_ki = w_mb.add(ki * c * 8);
                        let x_ptr = xp.add((st as usize) * c);
                        for ic in 0..c {
                            let wp = w_ki.add(ic * 8);
                            let xv = *x_ptr.add(ic);
                            c0 = vfmaq_n_f32(c0, vld1q_f32(wp), xv);
                            c1 = vfmaq_n_f32(c1, vld1q_f32(wp.add(4)), xv);
                        }
                    }
                }
                vst1q_f32(op.add(t * c + oc), c0);
                vst1q_f32(op.add(t * c + oc + 4), c1);
            }
            let row = &mut out[t * c..(t + 1) * c];
            let xrow = &x[t * c..(t + 1) * c];
            let (mean, inv_std) = row_mean_inv_std(row, inv_c, ln.eps);
            for ch in 0..c {
                let v = (row[ch] - mean) * inv_std * ln.weight[ch] + ln.bias[ch];
                row[ch] = xrow[ch] + v / (1.0 + (-v).exp());
            }
            t += 1;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn dilated_resblock_fm_fused(
    _w_packed: &[f32],
    blk: &DilatedResBlock,
    x: &[f32],
    t_len: usize,
    out: &mut [f32],
) {
    dilated_resblock_fm_generic(blk, x, t_len, out);
}

/// Zero-alloc portable frame-major `DilatedResBlock` fallback for arbitrary channel/kernel sizes.
fn dilated_resblock_fm_generic(
    blk: &DilatedResBlock,
    x: &[f32],
    t_len: usize,
    out: &mut [f32],
) {
    let conv = &blk.conv;
    let ln = &blk.norm;
    let c = conv.c_in;
    let k = conv.kernel_size;
    let pad = conv.padding as isize;
    let dil = conv.dilation as isize;
    let t_i = t_len as isize;
    debug_assert_eq!(conv.c_out, c);
    debug_assert_eq!(conv.stride, 1);
    debug_assert_eq!(x.len(), t_len * c);
    debug_assert_eq!(out.len(), t_len * c);
    if t_len == 0 || c == 0 {
        return;
    }

    let inv_c = 1.0f32 / (c as f32);
    for t in 0..t_len {
        let dst = &mut out[t * c..(t + 1) * c];
        dst.copy_from_slice(&conv.bias);
        for ki in 0..k {
            let st = t as isize + (ki as isize) * dil - pad;
            if st >= 0 && st < t_i {
                let src = &x[(st as usize) * c..((st as usize) + 1) * c];
                for oc in 0..c {
                    let mut acc = 0.0f32;
                    let w_oc = oc * c * k + ki;
                    for ic in 0..c {
                        acc += src[ic] * conv.weight[w_oc + ic * k];
                    }
                    dst[oc] += acc;
                }
            }
        }
        let (mean, inv_std) = row_mean_inv_std(dst, inv_c, ln.eps);
        let xrow = &x[t * c..(t + 1) * c];
        for ch in 0..c {
            let v = (dst[ch] - mean) * inv_std * ln.weight[ch] + ln.bias[ch];
            dst[ch] = xrow[ch] + v / (1.0 + (-v).exp());
        }
    }
}

#[inline]
fn row_mean_inv_std(row: &[f32], inv_c: f32, eps: f32) -> (f32, f32) {
    let c = row.len();
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let c_vec = c & !3;
        let ptr = row.as_ptr();
        // SAFETY: `c_vec <= c` and target is `aarch64` with mandatory NEON; `vld1q_f32`
        // requires only `f32` alignment.
        let (mean, var_sum) = unsafe {
            let mut s_v = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i < c_vec {
                s_v = vaddq_f32(s_v, vld1q_f32(ptr.add(i)));
                i += 4;
            }
            let mut s = vaddvq_f32(s_v);
            for j in c_vec..c {
                s += *ptr.add(j);
            }
            let mean = s * inv_c;
            let mean_v = vdupq_n_f32(mean);
            let mut vs_v = vdupq_n_f32(0.0);
            i = 0;
            while i < c_vec {
                let d = vsubq_f32(vld1q_f32(ptr.add(i)), mean_v);
                vs_v = vfmaq_f32(vs_v, d, d);
                i += 4;
            }
            let mut vs = vaddvq_f32(vs_v);
            for j in c_vec..c {
                let d = *ptr.add(j) - mean;
                vs += d * d;
            }
            (mean, vs)
        };
        return (mean, 1.0f32 / (var_sum * inv_c + eps).sqrt());
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut sum = 0.0f32;
        for &v in row {
            sum += v;
        }
        let mean = sum * inv_c;
        let mut var_sum = 0.0f32;
        for &v in row {
            let d = v - mean;
            var_sum += d * d;
        }
        (mean, 1.0f32 / (var_sum * inv_c + eps).sqrt())
    }
}

// ============================================================================
// Pure-Rust Math Helpers (RoPE, LayerNorm, Sigmoid, Layout Transposes)
// ============================================================================

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Precompute RoPE cosine and sine tables `[T, head_dim / 2]` for `theta = 10000.0`.
pub fn precompute_rope(t_frames: usize, head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut inv_freq = Vec::with_capacity(half);
    for i in 0..half {
        inv_freq.push(theta.powf(-((2 * i) as f32) / (head_dim as f32)));
    }
    let mut cos_tab = Vec::with_capacity(t_frames * half);
    let mut sin_tab = Vec::with_capacity(t_frames * half);
    for t in 0..t_frames {
        let tf = t as f32;
        for &freq in &inv_freq {
            let ang = tf * freq;
            cos_tab.push(ang.cos());
            sin_tab.push(ang.sin());
        }
    }
    (cos_tab, sin_tab)
}

#[inline]
fn layer_norm_frame_major_into(ln: &LayerNorm, input: &[f32], t_frames: usize, out: &mut [f32]) {
    let c = ln.channels;
    assert_eq!(input.len(), t_frames * c);
    assert_eq!(out.len(), t_frames * c);
    assert_eq!(ln.weight.len(), c);
    assert_eq!(ln.bias.len(), c);
    if t_frames == 0 || c == 0 {
        return;
    }
    let inv_c = 1.0f32 / (c as f32);
    for t in 0..t_frames {
        let src = &input[t * c..(t + 1) * c];
        let dst = &mut out[t * c..(t + 1) * c];
        let (mean, inv_std) = row_mean_inv_std(src, inv_c, ln.eps);
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            let c_vec = c & !3;
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            let wp = ln.weight.as_ptr();
            let bp = ln.bias.as_ptr();
            // SAFETY: `src.len() == dst.len() == ln.weight.len() == ln.bias.len() == c`, `c_vec <= c`.
            unsafe {
                let mv = vdupq_n_f32(mean);
                let isv = vdupq_n_f32(inv_std);
                let mut ch = 0usize;
                while ch < c_vec {
                    let norm = vmulq_f32(vsubq_f32(vld1q_f32(sp.add(ch)), mv), isv);
                    vst1q_f32(
                        dp.add(ch),
                        vfmaq_f32(vld1q_f32(bp.add(ch)), norm, vld1q_f32(wp.add(ch))),
                    );
                    ch += 4;
                }
                while ch < c {
                    *dp.add(ch) = (*sp.add(ch) - mean) * inv_std * *wp.add(ch) + *bp.add(ch);
                    ch += 1;
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        for ch in 0..c {
            dst[ch] = (src[ch] - mean) * inv_std * ln.weight[ch] + ln.bias[ch];
        }
    }
}

#[inline]
fn layer_norm_frame_major_inplace(ln: &LayerNorm, buf: &mut [f32], t_frames: usize) {
    let c = ln.channels;
    assert_eq!(buf.len(), t_frames * c);
    assert_eq!(ln.weight.len(), c);
    assert_eq!(ln.bias.len(), c);
    if t_frames == 0 || c == 0 {
        return;
    }
    let inv_c = 1.0f32 / (c as f32);
    for t in 0..t_frames {
        let row = &mut buf[t * c..(t + 1) * c];
        let (mean, inv_std) = row_mean_inv_std(row, inv_c, ln.eps);
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            let c_vec = c & !3;
            let rp = row.as_mut_ptr();
            let wp = ln.weight.as_ptr();
            let bp = ln.bias.as_ptr();
            // SAFETY: `row.len() == ln.weight.len() == ln.bias.len() == c`, `c_vec <= c`.
            unsafe {
                let mv = vdupq_n_f32(mean);
                let isv = vdupq_n_f32(inv_std);
                let mut ch = 0usize;
                while ch < c_vec {
                    let norm = vmulq_f32(vsubq_f32(vld1q_f32(rp.add(ch)), mv), isv);
                    vst1q_f32(
                        rp.add(ch),
                        vfmaq_f32(vld1q_f32(bp.add(ch)), norm, vld1q_f32(wp.add(ch))),
                    );
                    ch += 4;
                }
                while ch < c {
                    *rp.add(ch) = (*rp.add(ch) - mean) * inv_std * *wp.add(ch) + *bp.add(ch);
                    ch += 1;
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        for ch in 0..c {
            row[ch] = (row[ch] - mean) * inv_std * ln.weight[ch] + ln.bias[ch];
        }
    }
}

/// Transpose frame-major `[T, C]` into channel-major `[C, T]`.
pub fn transpose_frame_to_channel(src: &[f32], t_frames: usize, channels: usize) -> Vec<f32> {
    debug_assert_eq!(src.len(), t_frames * channels);
    let mut dst = vec![0.0f32; channels * t_frames];
    for t in 0..t_frames {
        let row = &src[t * channels..(t + 1) * channels];
        for c in 0..channels {
            dst[c * t_frames + t] = row[c];
        }
    }
    dst
}

/// Transpose channel-major `[C, T]` into frame-major `[T, C]`.
pub fn transpose_channel_to_frame(src: &[f32], channels: usize, t_frames: usize) -> Vec<f32> {
    debug_assert_eq!(src.len(), channels * t_frames);
    let mut dst = vec![0.0f32; t_frames * channels];
    for c in 0..channels {
        let row = &src[c * t_frames..(c + 1) * t_frames];
        for t in 0..t_frames {
            dst[t * channels + c] = row[t];
        }
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fused_dilated_resblock_parity_vs_channel_major() {
        let mut rng = Rng::new(909);
        for &(c, k, dil, t_len) in &[
            (16usize, 5usize, 1usize, 1usize),
            (16, 5, 2, 3),
            (16, 5, 4, 7),
            (192, 5, 1, 13),
            (192, 5, 2, 37),
            (24, 5, 4, 19),
            (12, 5, 2, 11), // triggers generic non-%8 fallback
        ] {
            let pad = (k / 2) * dil;
            let conv = Conv1d {
                c_in: c,
                c_out: c,
                kernel_size: k,
                stride: 1,
                padding: pad,
                dilation: dil,
                weight: (0..c * c * k).map(|_| rng.randn() * 0.05).collect(),
                bias: (0..c).map(|_| rng.randn() * 0.02).collect(),
            };
            let norm = LayerNorm {
                channels: c,
                eps: FLOW2_LN_EPS,
                weight: (0..c).map(|_| 1.0 + rng.randn() * 0.1).collect(),
                bias: (0..c).map(|_| rng.randn() * 0.02).collect(),
            };
            let blk = DilatedResBlock { conv, norm };
            let x_cm: Vec<f32> = (0..c * t_len).map(|_| rng.randn() * 0.5).collect();
            let ref_cm = blk.forward(&x_cm, t_len);
            let ref_fm = transpose_channel_to_frame(&ref_cm, c, t_len);

            let x_fm = transpose_channel_to_frame(&x_cm, c, t_len);
            let mut got_fm = vec![0.0f32; t_len * c];
            if c % 8 == 0 {
                let mut packed = vec![0.0f32; c * c * k];
                pack_conv1d_mb8(&blk.conv, &mut packed);
                dilated_resblock_fm_fused(&packed, &blk, &x_fm, t_len, &mut got_fm);
            } else {
                dilated_resblock_fm_generic(&blk, &x_fm, t_len, &mut got_fm);
            }

            let max_err = ref_fm
                .iter()
                .zip(got_fm.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-5,
                "fused DilatedResBlock mismatch for (c={}, k={}, d={}, t={}): max_err={}",
                c,
                k,
                dil,
                t_len,
                max_err
            );
        }
    }

    #[test]
    fn test_flow2_params_default_refine_sigma() {
        let d = Flow2Params::default();
        // Empirical regression fix (models/ursula_flow2_29_report.json):
        // 8 RK2 steps regress Mel-L1 by +0.118 all29 (+15.2%) and +0.134 refsynth (+26.3%).
        assert_eq!(d.refine_steps, 0);
        assert!((d.refine_sigma - 0.08).abs() < 1e-6);
        assert!(d.singer_blend.is_empty());
    }

    #[test]
    fn test_refiner_pack_cache_reuses_and_invalidates_on_mutation() {
        let mut rng = Rng::new(313);
        let c = 16usize;
        let k = 5usize;
        let mut blocks = vec![DilatedResBlock {
            conv: Conv1d {
                c_in: c,
                c_out: c,
                kernel_size: k,
                stride: 1,
                padding: 2,
                dilation: 1,
                weight: (0..c * c * k).map(|_| rng.randn() * 0.05).collect(),
                bias: vec![0.0; c],
            },
            norm: LayerNorm {
                channels: c,
                eps: FLOW2_LN_EPS,
                weight: vec![1.0; c],
                bias: vec![0.0; c],
            },
        }];

        let p1 = get_or_build_refiner_pack(c, &blocks);
        let p2 = get_or_build_refiner_pack(c, &blocks);
        assert!(Arc::ptr_eq(&p1, &p2), "identical refiner weights must hit cache");

        // Mutating a single weight in place must invalidate and rebuild safely.
        blocks[0].conv.weight[0] += 0.25;
        let p3 = get_or_build_refiner_pack(c, &blocks);
        assert!(!Arc::ptr_eq(&p1, &p3), "mutated refiner weights must miss cache");
        assert_eq!(p3.packed_weights[0].to_bits(), blocks[0].conv.weight[0].to_bits());
    }

    #[test]
    fn test_singer_blend_parity_and_interpolation() {
        // Construct a tiny deterministic VoxFlow2Model to verify singer_blend behavior.
        let mut rng = Rng::new(777);
        let header = VoxFlow2Header {
            n_singers: 4,
            n_phonemes: 44,
            ph_dim: 4,
            singer_dim: 4,
            d_model: 8,
            n_layers: 1,
            n_heads: 2,
            ff_dim: 16,
            conv_k: 3,
            n_mels: 8,
            ref_ch: 8,
            ref_blocks: 1,
            sample_rate: 48_000,
            hop_length: 240,
        };
        let mut singer_emb = vec![0.0f32; header.n_singers * header.singer_dim];
        // Give each singer a distinct orthogonal-ish embedding so blends are unmistakably different.
        for s in 0..header.n_singers {
            for c in 0..header.singer_dim {
                singer_emb[s * header.singer_dim + c] = if c == s { 2.0 } else { -0.25 * (s as f32) };
            }
        }
        let phoneme_emb: Vec<f32> = (0..header.n_phonemes * header.ph_dim)
            .map(|_| rng.randn() * 0.1)
            .collect();

        let mk_conv = |rng: &mut Rng, ci: usize, co: usize, k: usize, dil: usize| -> Conv1d {
            let pad = (k / 2) * dil;
            Conv1d {
                c_in: ci,
                c_out: co,
                kernel_size: k,
                stride: 1,
                padding: pad,
                dilation: dil,
                weight: (0..co * ci * k).map(|_| rng.randn() * 0.05).collect(),
                bias: (0..co).map(|_| rng.randn() * 0.01).collect(),
            }
        };
        let mk_ln = |ch: usize| -> LayerNorm {
            LayerNorm {
                channels: ch,
                eps: FLOW2_LN_EPS,
                weight: vec![1.0; ch],
                bias: vec![0.0; ch],
            }
        };
        let mk_lin = |rng: &mut Rng, ci: usize, co: usize| -> Linear {
            Linear {
                in_features: ci,
                out_features: co,
                weight: (0..co * ci).map(|_| rng.randn() * 0.05).collect(),
                bias: (0..co).map(|_| rng.randn() * 0.01).collect(),
            }
        };
        let mk_dw = |rng: &mut Rng, ch: usize, k: usize| -> DepthwiseConv1d {
            DepthwiseConv1d {
                channels: ch,
                kernel_size: k,
                padding: k / 2,
                weight: (0..ch * k).map(|_| rng.randn() * 0.05).collect(),
                bias: vec![0.0; ch],
            }
        };
        let mk_res = |rng: &mut Rng, ch: usize, k: usize, dil: usize| -> DilatedResBlock {
            DilatedResBlock {
                conv: mk_conv(rng, ch, ch, k, dil),
                norm: mk_ln(ch),
            }
        };

        let dur_in = mk_conv(&mut rng, header.dur_in_dim(), FLOW2_DUR_CH, 3, 1);
        let dur_blocks = (0..FLOW2_DUR_BLOCKS)
            .map(|_| mk_res(&mut rng, FLOW2_DUR_CH, 3, 1))
            .collect();
        let dur_out = mk_conv(&mut rng, FLOW2_DUR_CH, 1, 1, 1);

        let in_proj = mk_lin(&mut rng, header.cond_in_dim(), header.d_model);
        let in_norm = mk_ln(header.d_model);
        let layers = vec![ConformerBlock {
            attn_norm: mk_ln(header.d_model),
            qkv_proj: mk_lin(&mut rng, header.d_model, 3 * header.d_model),
            out_proj: mk_lin(&mut rng, header.d_model, header.d_model),
            conv_norm: mk_ln(header.d_model),
            conv_pw1: mk_lin(&mut rng, header.d_model, 2 * header.d_model),
            conv_dw: mk_dw(&mut rng, header.d_model, header.conv_k),
            conv_ln: mk_ln(header.d_model),
            conv_pw2: mk_lin(&mut rng, header.d_model, header.d_model),
            ffn_norm: mk_ln(header.d_model),
            ffn_w1: mk_lin(&mut rng, header.d_model, header.ff_dim),
            ffn_w2: mk_lin(&mut rng, header.ff_dim, header.d_model),
        }];
        let enc_norm = mk_ln(header.d_model);

        let pros_head = mk_lin(&mut rng, header.d_model, PROS_DIM);
        let base_mel_head = mk_lin(&mut rng, header.d_model + PROS_DIM, header.n_mels);

        let ref_in = mk_conv(&mut rng, header.ref_in_dim(), header.ref_ch, 1, 1);
        let ref_blocks = vec![mk_res(&mut rng, header.ref_ch, 5, 1)];
        let ref_out = mk_conv(&mut rng, header.ref_ch, header.n_mels, 1, 1);

        let model = VoxFlow2Model {
            header,
            mel_mean: vec![-4.0; 8],
            mel_std: vec![2.0; 8],
            singer_emb,
            phoneme_emb,
            dur_in,
            dur_blocks,
            dur_out,
            in_proj,
            in_norm,
            layers,
            enc_norm,
            pros_head,
            base_mel_head,
            ref_in,
            ref_blocks,
            ref_out,
        };

        let score = build_play_note_score("aa", 64.0, 0.15).expect("play_note score");

        // 1. Empty singer_blend vs single-anchor [(2, 1.0)] -> bit-exact parity.
        let p_empty = Flow2Params {
            singer_id: 2,
            singer_blend: Vec::new(),
            seed: 42,
            refine_steps: 0,
            use_duration_net: false,
            ..Flow2Params::default()
        };
        let p_single = Flow2Params {
            singer_id: 0, // ignored when single active blend is present
            singer_blend: vec![(2, 1.0)],
            ..p_empty.clone()
        };
        let out_empty = model.infer_score(&score, &p_empty).expect("empty blend");
        let out_single = model.infer_score(&score, &p_single).expect("single blend");
        assert_eq!(out_empty.mel, out_single.mel);
        assert_eq!(out_empty.prosody, out_single.prosody);
        assert_eq!(out_empty.f0_hz, out_single.f0_hz);

        // 2. Non-finite / negative / zero weights fall back cleanly to singer_id.
        let p_bad_weights = Flow2Params {
            singer_id: 2,
            singer_blend: vec![(0, f32::NAN), (1, -5.0), (3, f32::INFINITY), (0, 0.0)],
            ..p_empty.clone()
        };
        let out_bad = model.infer_score(&score, &p_bad_weights).expect("fallback blend");
        assert_eq!(out_empty.mel, out_bad.mel);

        // 3. 50/50 blend between singer 0 and singer 2 differs cleanly from both and stays finite.
        let p_s0 = Flow2Params {
            singer_id: 0,
            singer_blend: Vec::new(),
            ..p_empty.clone()
        };
        let out_s0 = model.infer_score(&score, &p_s0).expect("singer 0");
        let p_half = Flow2Params {
            singer_id: 0,
            singer_blend: vec![(0, 0.5), (2, 0.5)],
            ..p_empty.clone()
        };
        let out_half = model.infer_score(&score, &p_half).expect("50/50 blend");
        assert!(out_half.mel.iter().all(|v| v.is_finite()));
        assert!(out_half.prosody.iter().all(|v| v.is_finite()));
        let diff_vs_s0: f32 = out_half
            .mel
            .iter()
            .zip(out_s0.mel.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        let diff_vs_s2: f32 = out_half
            .mel
            .iter()
            .zip(out_empty.mel.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(diff_vs_s0 > 1e-4, "50/50 blend must differ from singer 0");
        assert!(diff_vs_s2 > 1e-4, "50/50 blend must differ from singer 2");
    }

    fn attention_scalar_reference(
        q_heads: &[f32],
        k_heads: &[f32],
        v_heads: &[f32],
        n_heads: usize,
        t_frames: usize,
        head_dim: usize,
        scale: f32,
    ) -> Vec<f32> {
        let d_model = n_heads * head_dim;
        let mut ctx = vec![0.0f32; t_frames * d_model];
        let mut scores = vec![0.0f32; t_frames];
        for head in 0..n_heads {
            let h_base = head * t_frames * head_dim;
            let q_h = &q_heads[h_base..h_base + t_frames * head_dim];
            let k_h = &k_heads[h_base..h_base + t_frames * head_dim];
            let v_h = &v_heads[h_base..h_base + t_frames * head_dim];
            let dst_h_off = head * head_dim;

            for t in 0..t_frames {
                let q_row = &q_h[t * head_dim..(t + 1) * head_dim];
                let mut max_score = f32::NEG_INFINITY;
                for s in 0..t_frames {
                    let k_row = &k_h[s * head_dim..(s + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_row[d] * k_row[d];
                    }
                    let sc = dot * scale;
                    scores[s] = sc;
                    if sc > max_score {
                        max_score = sc;
                    }
                }
                let mut sum_exp = 0.0f32;
                for s in 0..t_frames {
                    let w = (scores[s] - max_score).exp();
                    scores[s] = w;
                    sum_exp += w;
                }
                let inv_sum = 1.0f32 / sum_exp.max(1e-20);
                let ctx_dst =
                    &mut ctx[t * d_model + dst_h_off..t * d_model + dst_h_off + head_dim];
                ctx_dst.fill(0.0);
                for s in 0..t_frames {
                    let w = scores[s] * inv_sum;
                    let v_row = &v_h[s * head_dim..(s + 1) * head_dim];
                    for d in 0..head_dim {
                        ctx_dst[d] += w * v_row[d];
                    }
                }
            }
        }
        ctx
    }

    #[test]
    fn test_multi_head_attention_neon_parallel_vs_scalar_parity() {
        let mut rng = Rng::new(4242);
        for &(t_frames, head_dim, n_heads) in &[
            (1usize, 64usize, 4usize),
            (37, 12, 2),   // odd T, non-pow2 head_dim, sequential
            (37, 12, 4),   // odd T, non-pow2 head_dim, 4 heads
            (101, 14, 3),  // odd T >= 96 (parallel!), non-multiple-of-4 head_dim
            (170, 64, 4),  // production VOXFLOW2 shape (parallel + 16-reg head_dim=64)
        ] {
            let total = n_heads * t_frames * head_dim;
            let q: Vec<f32> = (0..total).map(|_| rng.randn() * 0.4).collect();
            let k: Vec<f32> = (0..total).map(|_| rng.randn() * 0.4).collect();
            let v: Vec<f32> = (0..total).map(|_| rng.randn() * 0.4).collect();
            let scale = 1.0f32 / (head_dim as f32).sqrt();

            let expected =
                attention_scalar_reference(&q, &k, &v, n_heads, t_frames, head_dim, scale);

            let mut scores = vec![0.0f32; n_heads * t_frames];
            let mut ctx_heads = vec![0.0f32; total];
            let mut got = vec![0.0f32; total];
            multi_head_attention_into(
                &q,
                &k,
                &v,
                n_heads,
                t_frames,
                head_dim,
                scale,
                &mut scores,
                &mut ctx_heads,
                &mut got,
            );

            let max_abs_diff = expected
                .iter()
                .zip(got.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs_diff < 1e-4,
                "NEON+parallel attention mismatch for (T={t_frames}, head_dim={head_dim}, n_heads={n_heads}): max_abs_diff={max_abs_diff}"
            );
        }
    }

    #[test]
    fn test_packed_linear_oc8_parallel_parity_and_cache_invalidation() {
        let mut rng = Rng::new(7171);
        for &(t_frames, in_f, out_f) in &[
            (0usize, 8usize, 8usize),
            (1, 1, 1),
            (3, 13, 7),
            (5, 139, 11),
            (7, 259, 3),
            (11, 259, 80),
            (37, 139, 256),  // > 524,288 MACs -> triggers parallel scope with odd T & K
            (170, 256, 768), // production qkv_proj / ffn_w1
            (170, 768, 256), // production ffn_w2
        ] {
            let w: Vec<f32> = (0..out_f * in_f).map(|_| rng.randn() * 0.08).collect();
            let b: Vec<f32> = (0..out_f).map(|_| rng.randn() * 0.05).collect();
            let x: Vec<f32> = (0..t_frames * in_f).map(|_| rng.randn() * 0.5).collect();

            let mut expected = vec![0.0f32; t_frames * out_f];
            linear_frame_major_f32(&w, &b, &x, t_frames, in_f, out_f, &mut expected);

            let packed = pack_linear_oc8(&w, in_f, out_f);
            let mut got = vec![0.0f32; t_frames * out_f];
            linear_frame_major_packed_parallel(&packed, &b, &x, t_frames, &mut got);

            let max_abs_diff = expected
                .iter()
                .zip(got.iter())
                .map(|(a, c)| (a - c).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs_diff < 1e-4,
                "packed linear mismatch for (T={t_frames}, K={in_f}, M={out_f}): max_abs_diff={max_abs_diff}"
            );
        }

        // Verify Conformer linear pack cache hits on unchanged model and invalidates on single-weight mutation.
        let header = VoxFlow2Header {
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
            hop_length: 240,
        };
        let mk_conv = |rng: &mut Rng, ci: usize, co: usize, k: usize, dil: usize| Conv1d {
            c_in: ci,
            c_out: co,
            kernel_size: k,
            stride: 1,
            padding: (k / 2) * dil,
            dilation: dil,
            weight: (0..co * ci * k).map(|_| rng.randn() * 0.05).collect(),
            bias: vec![0.0; co],
        };
        let mk_ln = |ch: usize| LayerNorm {
            channels: ch,
            eps: FLOW2_LN_EPS,
            weight: vec![1.0; ch],
            bias: vec![0.0; ch],
        };
        let mk_lin = |rng: &mut Rng, ci: usize, co: usize| Linear {
            in_features: ci,
            out_features: co,
            weight: (0..co * ci).map(|_| rng.randn() * 0.05).collect(),
            bias: vec![0.0; co],
        };
        let mut model = VoxFlow2Model {
            mel_mean: vec![-4.0; 8],
            mel_std: vec![2.0; 8],
            singer_emb: vec![0.1; header.n_singers * header.singer_dim],
            phoneme_emb: vec![0.1; header.n_phonemes * header.ph_dim],
            dur_in: mk_conv(&mut rng, header.dur_in_dim(), FLOW2_DUR_CH, 3, 1),
            dur_blocks: (0..FLOW2_DUR_BLOCKS)
                .map(|_| DilatedResBlock {
                    conv: mk_conv(&mut rng, FLOW2_DUR_CH, FLOW2_DUR_CH, 3, 1),
                    norm: mk_ln(FLOW2_DUR_CH),
                })
                .collect(),
            dur_out: mk_conv(&mut rng, FLOW2_DUR_CH, 1, 1, 1),
            in_proj: mk_lin(&mut rng, header.cond_in_dim(), header.d_model),
            in_norm: mk_ln(header.d_model),
            layers: vec![ConformerBlock {
                attn_norm: mk_ln(header.d_model),
                qkv_proj: mk_lin(&mut rng, header.d_model, 3 * header.d_model),
                out_proj: mk_lin(&mut rng, header.d_model, header.d_model),
                conv_norm: mk_ln(header.d_model),
                conv_pw1: mk_lin(&mut rng, header.d_model, 2 * header.d_model),
                conv_dw: DepthwiseConv1d {
                    channels: header.d_model,
                    kernel_size: header.conv_k,
                    padding: header.conv_k / 2,
                    weight: (0..header.d_model * header.conv_k)
                        .map(|_| rng.randn() * 0.05)
                        .collect(),
                    bias: vec![0.0; header.d_model],
                },
                conv_ln: mk_ln(header.d_model),
                conv_pw2: mk_lin(&mut rng, header.d_model, header.d_model),
                ffn_norm: mk_ln(header.d_model),
                ffn_w1: mk_lin(&mut rng, header.d_model, header.ff_dim),
                ffn_w2: mk_lin(&mut rng, header.ff_dim, header.d_model),
            }],
            enc_norm: mk_ln(header.d_model),
            pros_head: mk_lin(&mut rng, header.d_model, PROS_DIM),
            base_mel_head: mk_lin(&mut rng, header.d_model + PROS_DIM, header.n_mels),
            ref_in: mk_conv(&mut rng, header.ref_in_dim(), header.ref_ch, 1, 1),
            ref_blocks: FLOW2_REF_DILATIONS
                .iter()
                .map(|&d| DilatedResBlock {
                    conv: mk_conv(&mut rng, header.ref_ch, header.ref_ch, 5, d),
                    norm: mk_ln(header.ref_ch),
                })
                .collect(),
            ref_out: mk_conv(&mut rng, header.ref_ch, header.n_mels, 1, 1),
            header,
        };

        let p1 = get_or_build_conformer_pack(&model);
        let p2 = get_or_build_conformer_pack(&model);
        assert!(Arc::ptr_eq(&p1, &p2), "identical conformer weights must hit pack cache");

        model.layers[0].ffn_w2.weight[7] += 0.375;
        let p3 = get_or_build_conformer_pack(&model);
        assert!(
            !Arc::ptr_eq(&p1, &p3),
            "mutated conformer linear weight must invalidate pack cache"
        );
    }

    fn build_tiny_morph_test_model(seed: u64) -> VoxFlow2Model {
        let mut rng = Rng::new(seed);
        let header = VoxFlow2Header {
            n_singers: 4,
            n_phonemes: 44,
            ph_dim: 4,
            singer_dim: 4,
            d_model: 8,
            n_layers: 1,
            n_heads: 2,
            ff_dim: 16,
            conv_k: 3,
            n_mels: 8,
            ref_ch: 8,
            ref_blocks: 1,
            sample_rate: 48_000,
            hop_length: 240,
        };
        let mut singer_emb = vec![0.0f32; header.n_singers * header.singer_dim];
        for s in 0..header.n_singers {
            for c in 0..header.singer_dim {
                singer_emb[s * header.singer_dim + c] = if c == s { 2.5 } else { -0.3 * (s as f32) };
            }
        }
        let mut phoneme_emb: Vec<f32> = (0..header.n_phonemes * header.ph_dim)
            .map(|_| rng.randn() * 0.1)
            .collect();
        // Give the 4 bilinear vowel anchors orthogonal high-contrast embeddings.
        for (axis, ph_name) in ["aa", "iy", "eh", "uw"].iter().enumerate() {
            if let Some(id) = phoneme_to_id(ph_name) {
                for c in 0..header.ph_dim {
                    phoneme_emb[id * header.ph_dim + c] = if c == axis { 3.0 } else { -0.2 };
                }
            }
        }

        let mk_conv = |rng: &mut Rng, ci: usize, co: usize, k: usize, dil: usize| -> Conv1d {
            Conv1d {
                c_in: ci,
                c_out: co,
                kernel_size: k,
                stride: 1,
                padding: (k / 2) * dil,
                dilation: dil,
                weight: (0..co * ci * k).map(|_| rng.randn() * 0.08).collect(),
                bias: (0..co).map(|_| rng.randn() * 0.01).collect(),
            }
        };
        let mk_ln = |ch: usize| -> LayerNorm {
            LayerNorm {
                channels: ch,
                eps: FLOW2_LN_EPS,
                weight: vec![1.0; ch],
                bias: vec![0.0; ch],
            }
        };
        let mk_lin = |rng: &mut Rng, ci: usize, co: usize| -> Linear {
            Linear {
                in_features: ci,
                out_features: co,
                weight: (0..co * ci).map(|_| rng.randn() * 0.08).collect(),
                bias: (0..co).map(|_| rng.randn() * 0.01).collect(),
            }
        };
        let mk_dw = |rng: &mut Rng, ch: usize, k: usize| -> DepthwiseConv1d {
            DepthwiseConv1d {
                channels: ch,
                kernel_size: k,
                padding: k / 2,
                weight: (0..ch * k).map(|_| rng.randn() * 0.08).collect(),
                bias: vec![0.0; ch],
            }
        };
        let mk_res = |rng: &mut Rng, ch: usize, k: usize, dil: usize| -> DilatedResBlock {
            DilatedResBlock {
                conv: mk_conv(rng, ch, ch, k, dil),
                norm: mk_ln(ch),
            }
        };

        let mut pros_head = mk_lin(&mut rng, header.d_model, PROS_DIM);
        // Bias UV logit (channel 2) positive so voiced frames stay voiced under prosody_to_f0.
        pros_head.bias[2] = 2.0;

        VoxFlow2Model {
            mel_mean: vec![-4.0; 8],
            mel_std: vec![2.0; 8],
            singer_emb,
            phoneme_emb,
            dur_in: mk_conv(&mut rng, header.dur_in_dim(), FLOW2_DUR_CH, 3, 1),
            dur_blocks: (0..FLOW2_DUR_BLOCKS)
                .map(|_| mk_res(&mut rng, FLOW2_DUR_CH, 3, 1))
                .collect(),
            dur_out: mk_conv(&mut rng, FLOW2_DUR_CH, 1, 1, 1),
            in_proj: mk_lin(&mut rng, header.cond_in_dim(), header.d_model),
            in_norm: mk_ln(header.d_model),
            layers: vec![ConformerBlock {
                attn_norm: mk_ln(header.d_model),
                qkv_proj: mk_lin(&mut rng, header.d_model, 3 * header.d_model),
                out_proj: mk_lin(&mut rng, header.d_model, header.d_model),
                conv_norm: mk_ln(header.d_model),
                conv_pw1: mk_lin(&mut rng, header.d_model, 2 * header.d_model),
                conv_dw: mk_dw(&mut rng, header.d_model, header.conv_k),
                conv_ln: mk_ln(header.d_model),
                conv_pw2: mk_lin(&mut rng, header.d_model, header.d_model),
                ffn_norm: mk_ln(header.d_model),
                ffn_w1: mk_lin(&mut rng, header.d_model, header.ff_dim),
                ffn_w2: mk_lin(&mut rng, header.ff_dim, header.d_model),
            }],
            enc_norm: mk_ln(header.d_model),
            pros_head,
            base_mel_head: mk_lin(&mut rng, header.d_model + PROS_DIM, header.n_mels),
            ref_in: mk_conv(&mut rng, header.ref_in_dim(), header.ref_ch, 1, 1),
            ref_blocks: vec![mk_res(&mut rng, header.ref_ch, 5, 1)],
            ref_out: mk_conv(&mut rng, header.ref_ch, header.n_mels, 1, 1),
            header,
        }
    }

    #[test]
    fn test_morph_none_is_bit_exact_to_infer_score() {
        let model = build_tiny_morph_test_model(12345);
        let score = build_play_note_score("aa", 64.0, 0.20).expect("play_note score");
        let params = Flow2Params {
            singer_id: 1,
            seed: 42,
            refine_steps: 0,
            use_duration_net: false,
            ..Flow2Params::default()
        };

        let out_base = model.infer_score(&score, &params).expect("infer_score");
        let out_none = model
            .infer_score_with_morph(&score, &params, None)
            .expect("infer_score_with_morph(None)");
        let out_noop = model
            .infer_score_with_morph(&score, &params, Some(&MorphControl::default()))
            .expect("infer_score_with_morph(default)");

        assert_eq!(out_base.mel, out_none.mel);
        assert_eq!(out_base.prosody, out_none.prosody);
        assert_eq!(out_base.f0_hz, out_none.f0_hz);
        assert_eq!(out_base.uv, out_none.uv);

        assert_eq!(out_base.mel, out_noop.mel);
        assert_eq!(out_base.f0_hz, out_noop.f0_hz);
    }

    #[test]
    fn test_morph_bilinear_vowel_glide_and_weights() {
        assert_eq!(bilinear_vowel_weights(0.0, 0.0), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(bilinear_vowel_weights(1.0, 0.0), [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(bilinear_vowel_weights(0.0, 1.0), [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(bilinear_vowel_weights(1.0, 1.0), [0.0, 0.0, 0.0, 1.0]);
        let mid = bilinear_vowel_weights(0.5, 0.5);
        for w in mid {
            assert!((w - 0.25).abs() < 1e-6);
        }

        let model = build_tiny_morph_test_model(54321);
        let score = build_play_note_score("aa", 64.0, 0.25).expect("play_note score");
        let params = Flow2Params {
            singer_id: 0,
            seed: 7,
            refine_steps: 0,
            use_duration_net: false,
            ..Flow2Params::default()
        };

        let static_aa = MorphControl {
            vowel_xy: Some((0.0, 0.0)),
            vowel_xy_end: None,
            vowel_xy_mix: 1.0,
            ..MorphControl::default()
        };
        let glide_aa_to_uw = MorphControl {
            vowel_xy: Some((0.0, 0.0)),
            vowel_xy_end: Some((1.0, 1.0)),
            vowel_xy_mix: 1.0,
            ..MorphControl::default()
        };

        let out_static = model
            .infer_score_with_morph(&score, &params, Some(&static_aa))
            .expect("static (0,0)");
        let out_glide = model
            .infer_score_with_morph(&score, &params, Some(&glide_aa_to_uw))
            .expect("glide (0,0)->(1,1)");

        assert!(out_glide.mel.iter().all(|v| v.is_finite()));
        assert_eq!(out_static.n_frames, out_glide.n_frames);

        // Compare per-frame L1 mel distance in early vs late voiced vowel region
        // (build_play_note_score wraps the vowel with 0.08s sil lead-in and 0.12s sil tail).
        let n_mels = model.header.n_mels;
        let t_frames = out_glide.n_frames;
        let voiced: Vec<usize> = out_static
            .f0_hz
            .iter()
            .enumerate()
            .filter_map(|(t, &hz)| if hz > 0.0 { Some(t) } else { None })
            .collect();
        assert!(voiced.len() >= 10, "expected >= 10 voiced vowel frames");
        let frame_l1 = |t: usize| -> f32 {
            (0..n_mels)
                .map(|m| (out_glide.mel[m * t_frames + t] - out_static.mel[m * t_frames + t]).abs())
                .sum::<f32>()
                / (n_mels as f32)
        };
        let early_t = voiced[2];
        let late_t = voiced[voiced.len() - 3];
        let early_diff = frame_l1(early_t);
        let late_diff = frame_l1(late_t);
        let total_diff: f32 = voiced.iter().copied().map(frame_l1).sum();
        assert!(
            total_diff > 1e-2,
            "vowel glide must differ distinctly from static (0,0): {total_diff}"
        );
        assert!(
            late_diff > early_diff,
            "vowel glide (0,0)->(1,1) should diverge more in late vowel frame t={late_t} ({late_diff}) than early vowel frame t={early_t} ({early_diff})"
        );
    }

    #[test]
    fn test_morph_continuous_singer_ramp_and_pitch_bend_curve() {
        let model = build_tiny_morph_test_model(98765);
        let score = build_play_note_score("aa", 64.0, 0.25).expect("play_note score");
        let params = Flow2Params {
            singer_id: 0,
            singer_blend: vec![(0, 1.0)],
            seed: 11,
            refine_steps: 0,
            use_duration_net: false,
            ..Flow2Params::default()
        };

        let out_base = model.infer_score(&score, &params).expect("base");

        // 1. Continuous singer ramp 0 -> 3
        let singer_morph = MorphControl {
            singer_blend_end: vec![(3, 1.0)],
            ..MorphControl::default()
        };
        let out_singer = model
            .infer_score_with_morph(&score, &params, Some(&singer_morph))
            .expect("singer morph");
        assert!(out_singer.mel.iter().all(|v| v.is_finite()));
        assert!(out_singer.f0_hz.iter().all(|v| v.is_finite()));
        let singer_mel_diff: f32 = out_singer
            .mel
            .iter()
            .zip(out_base.mel.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(
            singer_mel_diff > 1e-2,
            "continuous singer_blend_end ramp must alter mel output (diff={singer_mel_diff})"
        );

        // 2. Smooth pitch-bend ramp: -200 cents -> +400 cents across voiced frames
        let pitch_morph = MorphControl {
            pitch_bend_start_cents: -200.0,
            pitch_bend_end_cents: 400.0,
            ..MorphControl::default()
        };
        let out_pitch = model
            .infer_score_with_morph(&score, &params, Some(&pitch_morph))
            .expect("pitch bend morph");
        assert!(out_pitch.mel.iter().all(|v| v.is_finite()));
        assert!(out_pitch.f0_hz.iter().all(|v| v.is_finite()));

        let voiced_indices: Vec<usize> = out_pitch
            .f0_hz
            .iter()
            .enumerate()
            .filter_map(|(t, &hz)| if hz > 0.0 && out_base.f0_hz[t] > 0.0 { Some(t) } else { None })
            .collect();
        assert!(
            voiced_indices.len() >= 10,
            "expected >= 10 voiced frames, got {}",
            voiced_indices.len()
        );
        let first_v = voiced_indices[0];
        let last_v = *voiced_indices.last().unwrap();
        let ratio_first = out_pitch.f0_hz[first_v] / out_base.f0_hz[first_v];
        let ratio_last = out_pitch.f0_hz[last_v] / out_base.f0_hz[last_v];
        assert!(
            ratio_first < 0.98 && ratio_last > 1.10 && ratio_last > ratio_first * 1.15,
            "pitch bend -200c -> +400c should bend down early ({ratio_first}) and up late ({ratio_last})"
        );
        // Verify monotonic upward trend of f0 ratio from start to end of voiced span
        let mid_v = voiced_indices[voiced_indices.len() / 2];
        let ratio_mid = out_pitch.f0_hz[mid_v] / out_base.f0_hz[mid_v];
        assert!(
            ratio_first < ratio_mid && ratio_mid < ratio_last,
            "pitch bend ratio should increase smoothly across voiced span: {ratio_first} < {ratio_mid} < {ratio_last}"
        );
        let mel_diff_pitch: f32 = out_pitch
            .mel
            .iter()
            .zip(out_base.mel.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(mel_diff_pitch > 1e-3, "pitch bend conditioning must alter mel output");
    }

    #[test]
    fn test_flow2_rope_cache_and_arena_dwconv_invalidation() {
        // 1. Cached RoPE table must match `precompute_rope` bit-for-bit across grow/shrink queries.
        for &t_len in &[170usize, 704, 64, 170, 31] {
            let tab = get_or_build_rope_table(t_len, 64, FLOW2_ROPE_THETA);
            let (ref_cos, ref_sin) = precompute_rope(t_len, 64, FLOW2_ROPE_THETA);
            let half = 32usize;
            assert_eq!(&tab.cos[..t_len * half], &ref_cos[..]);
            assert_eq!(&tab.sin[..t_len * half], &ref_sin[..]);
        }

        // 2. Thread-local FLOW2_ARENA reuse across shrinking/growing `n_frames` and dwconv cache
        //    invalidation when `conv_dw.weight` is mutated in place.
        let mut model = build_tiny_morph_test_model(0xF102_57A7);
        let cond_dim = model.header.cond_in_dim();
        let mut rng = Rng::new(0x57A7_CAFE);
        let feats_long: Vec<f32> = (0..64 * cond_dim).map(|_| rng.randn() * 0.2).collect();
        let f0_long = vec![220.0f32; 64];
        let feats_short: Vec<f32> = feats_long[..19 * cond_dim].to_vec();
        let f0_short = vec![220.0f32; 19];

        let out_long_1 = model
            .infer_frame_feats_frame_major(&feats_long, &f0_long, 64, 42, 0, 0.0, None)
            .expect("long pass 1");
        let out_short = model
            .infer_frame_feats_frame_major(&feats_short, &f0_short, 19, 42, 0, 0.0, None)
            .expect("short pass after long");
        let out_long_2 = model
            .infer_frame_feats_frame_major(&feats_long, &f0_long, 64, 42, 0, 0.0, None)
            .expect("long pass 2");
        assert_eq!(out_long_1.mel, out_long_2.mel, "FLOW2_ARENA reuse drifted across frame counts");
        assert!(out_short.mel.iter().all(|v| v.is_finite()));

        // Mutating a Conformer `conv_dw.weight` element must immediately invalidate `CachedConformerDwWkc`.
        model.layers[0].conv_dw.weight[0] += 0.5;
        let out_mut = model
            .infer_frame_feats_frame_major(&feats_long, &f0_long, 64, 42, 0, 0.0, None)
            .expect("post-mutation pass");
        let diff: f32 = out_mut
            .mel
            .iter()
            .zip(out_long_1.mel.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff > 1e-4,
            "CachedConformerDwWkc failed to invalidate on in-place conv_dw weight mutation (diff={diff})"
        );
    }

    #[test]
    fn test_voxflow3_128_sway_sampling_and_roundtrip() {
        // 1. Verify sway_time exact math matching python/train_voxflow3_128_reflow.py::sway_schedule.
        for &u in &[0.0f32, 0.125, 0.25, 0.5, 0.75, 0.875, 1.0] {
            assert_eq!(sway_time(u, 0.0), u, "s=0.0 must be exact linear identity");
        }
        assert_eq!(sway_time(0.0, -1.0), 0.0);
        assert_eq!(sway_time(1.0, -1.0), 1.0);
        assert_eq!(sway_time(f32::NAN, -1.0), 0.0);
        let mid_sway = sway_time(0.5, -1.0);
        let expected_mid = (1.0 - (0.25 * std::f64::consts::PI).cos()) as f32; // 0.29289322
        assert!(
            (mid_sway - expected_mid).abs() < 1e-6,
            "sway_time(0.5, -1.0) expected {expected_mid}, got {mid_sway}"
        );
        // Strictly monotonic on [0, 1] for s = -1.0
        let mut prev = -1.0f32;
        for i in 0..=16 {
            let u = (i as f32) / 16.0;
            let t = sway_time(u, -1.0);
            assert!(t > prev, "sway_time must be strictly increasing: {prev} -> {t}");
            prev = t;
        }
        assert_eq!(ref_dilations_for(4), vec![1, 2, 4, 1]);
        assert_eq!(ref_dilations_for(6), vec![1, 2, 4, 8, 2, 1]);

        // 2. Construct exact VOXFLOW3-128 architecture:
        //    n_mels=128, d_model=384, n_heads=6, ff_dim=1536, conv_k=15, n_layers=8,
        //    ref_ch=256, ref_blocks=6 (dilations=[1,2,4,8,2,1]).
        let header = VoxFlow2Header {
            n_singers: 8,
            n_phonemes: 42,
            singer_dim: 32,
            ph_dim: 32,
            d_model: 384,
            n_heads: 6,
            ff_dim: 1536,
            conv_k: 15,
            n_layers: 8,
            ref_ch: 256,
            ref_blocks: 6,
            n_mels: 128,
            sample_rate: 48_000,
            hop_length: 240,
        };
        header.validate().expect("VOXFLOW3-128 header must validate");
        assert_eq!(header.default_sway_coef(), -1.0);
        assert_eq!(VoxFlow2Header::default().default_sway_coef(), 0.0);

        let mut rng = Rng::new(0xF312_850A);
        let mk_conv = |rng: &mut Rng, ci: usize, co: usize, k: usize, dil: usize| Conv1d {
            c_in: ci,
            c_out: co,
            kernel_size: k,
            stride: 1,
            padding: (k / 2) * dil,
            dilation: dil,
            weight: (0..co * ci * k).map(|_| rng.randn() * 0.015).collect(),
            bias: vec![0.0; co],
        };
        let mk_ln = |ch: usize| LayerNorm {
            channels: ch,
            eps: FLOW2_LN_EPS,
            weight: vec![1.0; ch],
            bias: vec![0.0; ch],
        };
        let mk_lin = |rng: &mut Rng, ci: usize, co: usize| Linear {
            in_features: ci,
            out_features: co,
            weight: (0..co * ci).map(|_| rng.randn() * 0.015).collect(),
            bias: vec![0.0; co],
        };
        let mk_dw = |rng: &mut Rng, ch: usize, k: usize| DepthwiseConv1d {
            channels: ch,
            kernel_size: k,
            padding: k / 2,
            weight: (0..ch * k).map(|_| rng.randn() * 0.015).collect(),
            bias: vec![0.0; ch],
        };

        let layers: Vec<ConformerBlock> = (0..header.n_layers)
            .map(|_| ConformerBlock {
                attn_norm: mk_ln(header.d_model),
                qkv_proj: mk_lin(&mut rng, header.d_model, 3 * header.d_model),
                out_proj: mk_lin(&mut rng, header.d_model, header.d_model),
                conv_norm: mk_ln(header.d_model),
                conv_pw1: mk_lin(&mut rng, header.d_model, 2 * header.d_model),
                conv_dw: mk_dw(&mut rng, header.d_model, header.conv_k),
                conv_ln: mk_ln(header.d_model),
                conv_pw2: mk_lin(&mut rng, header.d_model, header.d_model),
                ffn_norm: mk_ln(header.d_model),
                ffn_w1: mk_lin(&mut rng, header.d_model, header.ff_dim),
                ffn_w2: mk_lin(&mut rng, header.ff_dim, header.d_model),
            })
            .collect();
        let ref_blocks: Vec<DilatedResBlock> = FLOW3_REF_DILATIONS
            .iter()
            .map(|&d| DilatedResBlock {
                conv: mk_conv(&mut rng, header.ref_ch, header.ref_ch, 5, d),
                norm: mk_ln(header.ref_ch),
            })
            .collect();

        let model = VoxFlow2Model {
            mel_mean: vec![-5.0; header.n_mels],
            mel_std: vec![2.2; header.n_mels],
            singer_emb: (0..header.n_singers * header.singer_dim)
                .map(|_| rng.randn() * 0.05)
                .collect(),
            phoneme_emb: (0..header.n_phonemes * header.ph_dim)
                .map(|_| rng.randn() * 0.05)
                .collect(),
            dur_in: mk_conv(&mut rng, header.dur_in_dim(), FLOW2_DUR_CH, 3, 1),
            dur_blocks: (0..FLOW2_DUR_BLOCKS)
                .map(|_| DilatedResBlock {
                    conv: mk_conv(&mut rng, FLOW2_DUR_CH, FLOW2_DUR_CH, 3, 1),
                    norm: mk_ln(FLOW2_DUR_CH),
                })
                .collect(),
            dur_out: mk_conv(&mut rng, FLOW2_DUR_CH, 1, 1, 1),
            in_proj: mk_lin(&mut rng, header.cond_in_dim(), header.d_model),
            in_norm: mk_ln(header.d_model),
            layers,
            enc_norm: mk_ln(header.d_model),
            pros_head: mk_lin(&mut rng, header.d_model, PROS_DIM),
            base_mel_head: mk_lin(&mut rng, header.d_model + PROS_DIM, header.n_mels),
            ref_in: mk_conv(&mut rng, header.ref_in_dim(), header.ref_ch, 1, 1),
            ref_blocks,
            ref_out: mk_conv(&mut rng, header.ref_ch, header.n_mels, 1, 1),
            header: header.clone(),
        };

        // 3. Round-trip through exact VOXFLOW2 binary format (64-byte header + FP16 weights).
        let bytes = model.to_bytes();
        let loaded = VoxFlow2Model::from_bytes(&bytes)
            .expect("VoxFlow2Model::from_bytes must load VOXFLOW3-128 cleanly");
        assert_eq!(loaded.header, header);
        assert_eq!(loaded.layers.len(), 8);
        assert_eq!(loaded.ref_blocks.len(), 6);
        let got_dils: Vec<usize> = loaded.ref_blocks.iter().map(|b| b.conv.dilation).collect();
        assert_eq!(got_dils, vec![1, 2, 4, 8, 2, 1]);

        // 4. Full-noise sigma=1.0 Sway RK2 inference via infer_score (auto sway=-1.0)
        //    vs explicit sway=-1.0 (bit-exact) vs linear sway=0.0 (measurably distinct).
        let score = build_play_note_score("aa", 64.0, 0.12).expect("play_note score");
        let params = Flow2Params {
            singer_id: 0,
            seed: 42,
            refine_steps: 4,
            refine_sigma: 1.0,
            use_duration_net: false,
            ..Flow2Params::default()
        };
        let out_auto = loaded
            .infer_score(&score, &params)
            .expect("VOXFLOW3-128 infer_score failed");
        let out_sway = loaded
            .infer_score_with_sway(&score, &params, -1.0)
            .expect("VOXFLOW3-128 infer_score_with_sway(-1.0) failed");
        let out_linear = loaded
            .infer_score_with_sway(&score, &params, 0.0)
            .expect("VOXFLOW3-128 infer_score_with_sway(0.0) failed");

        assert!(out_auto.n_frames > 10);
        assert_eq!(out_auto.mel.len(), 128 * out_auto.n_frames);
        assert!(out_auto.mel.iter().all(|v| v.is_finite()));
        assert!(out_auto.f0_hz.iter().all(|v| v.is_finite()));
        assert!(out_linear.mel.iter().all(|v| v.is_finite()));
        assert_eq!(
            out_auto.mel, out_sway.mel,
            "VOXFLOW3-128 infer_score must auto-select sway_coef = -1.0 bit-identically"
        );
        let sway_vs_lin_diff: f32 = out_auto
            .mel
            .iter()
            .zip(out_linear.mel.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            sway_vs_lin_diff > 1e-5,
            "Sway s=-1.0 schedule must differ from linear s=0.0 under full-noise RK2 (diff={sway_vs_lin_diff})"
        );
    }

    #[test]
    fn test_flow2_80mel_full_noise_sway_auto_enable_and_legacy_parity() {
        // 1. Header helper edge cases: 80-mel auto-enables Sway=-1.0 for sigma >= 0.5,
        //    stays exact 0.0 for legacy sigma < 0.5 (and non-finite sigma).
        let h80 = VoxFlow2Header::default();
        assert_eq!(h80.n_mels, 80);
        assert_eq!(h80.default_sway_coef(), 0.0);
        assert_eq!(h80.default_sway_coef_for_sigma(0.0), 0.0);
        assert_eq!(h80.default_sway_coef_for_sigma(0.08), 0.0);
        assert_eq!(h80.default_sway_coef_for_sigma(0.499), 0.0);
        assert_eq!(h80.default_sway_coef_for_sigma(0.5), FLOW3_DEFAULT_SWAY_COEF);
        assert_eq!(h80.default_sway_coef_for_sigma(1.0), FLOW3_DEFAULT_SWAY_COEF);
        assert_eq!(h80.default_sway_coef_for_sigma(f32::NAN), 0.0);
        assert_eq!(h80.default_sway_coef_for_sigma(f32::INFINITY), 0.0);

        let h128 = VoxFlow2Header {
            n_mels: 128,
            ..VoxFlow2Header::default()
        };
        assert_eq!(h128.default_sway_coef_for_sigma(0.08), FLOW3_DEFAULT_SWAY_COEF);
        assert_eq!(h128.default_sway_coef_for_sigma(1.0), FLOW3_DEFAULT_SWAY_COEF);

        // 2. Build a compact 80-mel VOXFLOW2 model and verify infer_score + infer_frame_feats
        //    auto-select sway=-1.0 for sigma=1.0 while keeping sigma=0.08 bit-exact at sway=0.0.
        let header = VoxFlow2Header {
            n_singers: 4,
            n_phonemes: 44,
            singer_dim: 4,
            ph_dim: 4,
            d_model: 16,
            n_heads: 2,
            ff_dim: 32,
            conv_k: 3,
            n_layers: 1,
            ref_ch: 16,
            ref_blocks: 4,
            n_mels: 80,
            sample_rate: 48_000,
            hop_length: 240,
        };
        header.validate().expect("80-mel test header must validate");
        let mut rng = Rng::new(0xF102_8050);
        let mk_conv = |rng: &mut Rng, ci: usize, co: usize, k: usize, dil: usize| Conv1d {
            c_in: ci,
            c_out: co,
            kernel_size: k,
            stride: 1,
            padding: (k / 2) * dil,
            dilation: dil,
            weight: (0..co * ci * k).map(|_| rng.randn() * 0.04).collect(),
            bias: vec![0.0; co],
        };
        let mk_ln = |ch: usize| LayerNorm {
            channels: ch,
            eps: FLOW2_LN_EPS,
            weight: vec![1.0; ch],
            bias: vec![0.0; ch],
        };
        let mk_lin = |rng: &mut Rng, ci: usize, co: usize| Linear {
            in_features: ci,
            out_features: co,
            weight: (0..co * ci).map(|_| rng.randn() * 0.04).collect(),
            bias: vec![0.0; co],
        };
        let mk_dw = |rng: &mut Rng, ch: usize, k: usize| DepthwiseConv1d {
            channels: ch,
            kernel_size: k,
            padding: k / 2,
            weight: (0..ch * k).map(|_| rng.randn() * 0.04).collect(),
            bias: vec![0.0; ch],
        };

        let model = VoxFlow2Model {
            mel_mean: vec![-5.0; header.n_mels],
            mel_std: vec![2.0; header.n_mels],
            singer_emb: (0..header.n_singers * header.singer_dim)
                .map(|_| rng.randn() * 0.1)
                .collect(),
            phoneme_emb: (0..header.n_phonemes * header.ph_dim)
                .map(|_| rng.randn() * 0.1)
                .collect(),
            dur_in: mk_conv(&mut rng, header.dur_in_dim(), FLOW2_DUR_CH, 3, 1),
            dur_blocks: (0..FLOW2_DUR_BLOCKS)
                .map(|_| DilatedResBlock {
                    conv: mk_conv(&mut rng, FLOW2_DUR_CH, FLOW2_DUR_CH, 3, 1),
                    norm: mk_ln(FLOW2_DUR_CH),
                })
                .collect(),
            dur_out: mk_conv(&mut rng, FLOW2_DUR_CH, 1, 1, 1),
            in_proj: mk_lin(&mut rng, header.cond_in_dim(), header.d_model),
            in_norm: mk_ln(header.d_model),
            layers: vec![ConformerBlock {
                attn_norm: mk_ln(header.d_model),
                qkv_proj: mk_lin(&mut rng, header.d_model, 3 * header.d_model),
                out_proj: mk_lin(&mut rng, header.d_model, header.d_model),
                conv_norm: mk_ln(header.d_model),
                conv_pw1: mk_lin(&mut rng, header.d_model, 2 * header.d_model),
                conv_dw: mk_dw(&mut rng, header.d_model, header.conv_k),
                conv_ln: mk_ln(header.d_model),
                conv_pw2: mk_lin(&mut rng, header.d_model, header.d_model),
                ffn_norm: mk_ln(header.d_model),
                ffn_w1: mk_lin(&mut rng, header.d_model, header.ff_dim),
                ffn_w2: mk_lin(&mut rng, header.ff_dim, header.d_model),
            }],
            enc_norm: mk_ln(header.d_model),
            pros_head: mk_lin(&mut rng, header.d_model, PROS_DIM),
            base_mel_head: mk_lin(&mut rng, header.d_model + PROS_DIM, header.n_mels),
            ref_in: mk_conv(&mut rng, header.ref_in_dim(), header.ref_ch, 1, 1),
            ref_blocks: FLOW2_REF_DILATIONS
                .iter()
                .map(|&d| DilatedResBlock {
                    conv: mk_conv(&mut rng, header.ref_ch, header.ref_ch, 5, d),
                    norm: mk_ln(header.ref_ch),
                })
                .collect(),
            ref_out: mk_conv(&mut rng, header.ref_ch, header.n_mels, 1, 1),
            header,
        };

        let score = build_play_note_score("aa", 64.0, 0.12).expect("play_note score");

        // (a) Full-noise sigma=1.0 -> auto-applies sway = -1.0 (bit-exact) and differs from sway = 0.0
        let params_full = Flow2Params {
            singer_id: 0,
            seed: 42,
            refine_steps: 4,
            refine_sigma: 1.0,
            use_duration_net: false,
            ..Flow2Params::default()
        };
        let out_full_auto = model.infer_score(&score, &params_full).expect("sigma=1.0 auto");
        let out_full_sway = model
            .infer_score_with_sway(&score, &params_full, -1.0)
            .expect("sigma=1.0 explicit -1.0");
        let out_full_lin = model
            .infer_score_with_sway(&score, &params_full, 0.0)
            .expect("sigma=1.0 explicit 0.0");
        assert_eq!(
            out_full_auto.mel, out_full_sway.mel,
            "80-mel infer_score(sigma=1.0) must auto-apply sway=-1.0 bit-identically"
        );
        let diff_full: f32 = out_full_auto
            .mel
            .iter()
            .zip(out_full_lin.mel.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_full > 1e-5,
            "80-mel sigma=1.0 auto Sway must differ from linear s=0.0 (diff={diff_full})"
        );

        // (b) Legacy shallow sigma=0.08 -> stays exact sway = 0.0 (bit-exact) and differs from sway = -1.0
        let params_shallow = Flow2Params {
            refine_sigma: 0.08,
            ..params_full
        };
        let out_sh_auto = model
            .infer_score(&score, &params_shallow)
            .expect("sigma=0.08 auto");
        let out_sh_lin = model
            .infer_score_with_sway(&score, &params_shallow, 0.0)
            .expect("sigma=0.08 explicit 0.0");
        let out_sh_sway = model
            .infer_score_with_sway(&score, &params_shallow, -1.0)
            .expect("sigma=0.08 explicit -1.0");
        assert_eq!(
            out_sh_auto.mel, out_sh_lin.mel,
            "80-mel infer_score(sigma=0.08) must stay bit-exact at sway=0.0"
        );
        let diff_sh: f32 = out_sh_auto
            .mel
            .iter()
            .zip(out_sh_sway.mel.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_sh > 1e-6,
            "80-mel sigma=0.08 linear s=0.0 must differ from s=-1.0 (diff={diff_sh})"
        );

        // (c) Verify infer_frame_feats & infer_frame_feats_frame_major propagate the same rule
        let n_frames = 16usize;
        let cond_dim = model.header.cond_in_dim();
        let feats_cm: Vec<f32> = (0..cond_dim * n_frames).map(|_| rng.randn() * 0.2).collect();
        let f0 = vec![220.0f32; n_frames];

        let ff_full_auto = model
            .infer_frame_feats(&feats_cm, &f0, n_frames, 7, 4, 1.0, None)
            .expect("ff sigma=1.0 auto");
        let ff_full_sway = model
            .infer_frame_feats_with_sway(&feats_cm, &f0, n_frames, 7, 4, 1.0, None, -1.0)
            .expect("ff sigma=1.0 -1.0");
        assert_eq!(
            ff_full_auto.mel, ff_full_sway.mel,
            "80-mel infer_frame_feats(sigma=1.0) must auto-apply sway=-1.0 bit-identically"
        );

        let ff_sh_auto = model
            .infer_frame_feats(&feats_cm, &f0, n_frames, 7, 4, 0.08, None)
            .expect("ff sigma=0.08 auto");
        let ff_sh_lin = model
            .infer_frame_feats_with_sway(&feats_cm, &f0, n_frames, 7, 4, 0.08, None, 0.0)
            .expect("ff sigma=0.08 0.0");
        assert_eq!(
            ff_sh_auto.mel, ff_sh_lin.mel,
            "80-mel infer_frame_feats(sigma=0.08) must stay bit-exact at sway=0.0"
        );
    }

    #[test]
    fn vowels_land_on_the_beat_with_consonants_before() {
        let score = parse_phonemes_score(
            "sil 0 0.20; sh ow 63 0.46; m iy 59 0.32; dh ah 61 0.53; s iy 62 0.86; sil 0 0.25",
        )
        .unwrap();
        let mut t = 0.0f32;
        let mut vowels = Vec::new();
        for sp in &score {
            if is_vowel_id(sp.ph_id) {
                vowels.push(t);
            }
            t += sp.base_dur_s;
        }
        for (got, beat) in vowels.iter().zip([0.20, 0.66, 0.98, 1.51]) {
            assert!((got - beat).abs() < 1e-4, "vowel at {got}, beat at {beat}");
        }
        assert_eq!(vowels.len(), 4);
        assert!((t - 2.62).abs() < 1e-4, "total length is unchanged, got {t}");
        assert!((score[1].base_dur_s - 0.155).abs() < 1e-4, "full-length opening sh");
        assert!(score.iter().all(|sp| sp.base_dur_s > 0.02));

        // Nothing to borrow from: the consonant stays inside the note and the note keeps its length.
        let score = parse_phonemes_score("s iy 62 0.40").unwrap();
        let total: f32 = score.iter().map(|sp| sp.base_dur_s).sum();
        assert!((total - 0.40).abs() < 1e-4);
        assert!(score[0].base_dur_s > 0.08 && score[0].base_dur_s < 0.18);
    }

}
