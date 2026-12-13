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

use std::fs;
use std::path::Path;

use crate::f16::{read_f16_vec, read_f32_vec, read_u32, write_f16_slice, write_f32_slice};
use crate::flow::{
    midi_to_hz, prosody_to_f0, sinusoidal_time_embedding, FlowOutput, ScorePhoneme, PROS_DIM,
    TIME_EMB_DIM,
};
use crate::g2p::{is_pause_id, is_vowel_id, phoneme_to_id, PH_BR, PH_SIL};
use crate::nn::{silu_inplace, Conv1d, DilatedResBlock, LayerNorm, Rng};
use crate::vocos::{gelu_tanh, DepthwiseConv1d, Linear};

pub const VOXFLOW2_MAGIC: &[u8; 8] = b"VOXFLOW2";
pub const VOXFLOW2_HEADER_BYTES: usize = 64;

pub const FLOW2_DUR_CH: usize = 128;
pub const FLOW2_DUR_BLOCKS: usize = 2;
pub const FLOW2_DUR_SCALARS: usize = 4;
pub const FLOW2_FRAME_SCALARS: usize = 11;
pub const FLOW2_REF_DILATIONS: [usize; 4] = [1, 2, 4, 1];
pub const FLOW2_LN_EPS: f32 = 1e-5;
pub const FLOW2_ROPE_THETA: f32 = 10_000.0;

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
        if self.ref_blocks != FLOW2_REF_DILATIONS.len() {
            return Err(format!(
                "VOXFLOW2 header invalid: ref_blocks={} (expected {})",
                self.ref_blocks,
                FLOW2_REF_DILATIONS.len()
            ));
        }
        if self.sample_rate == 0 || self.hop_length == 0 {
            return Err("VOXFLOW2 header requires sample_rate > 0 and hop_length > 0".to_string());
        }
        Ok(())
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
    pub seed: u64,
    pub breath: f32,
    pub tension: f32,
    /// Studio cleanliness control in `[0, 1]` (default `1.0` for dead-clean dry studio floor).
    pub clean_studio: f32,
    /// Number of RK2 Midpoint shallow-flow refinement steps (`0` = deterministic `base_mel` only).
    pub refine_steps: usize,
    /// Initial Gaussian noise scale for the shallow flow refiner (default `0.20`).
    pub refine_sigma: f32,
    /// Whether to apply the Duration Net scaling in `infer_score` (default `true`; set `false` for exact-duration notes).
    pub use_duration_net: bool,
}

impl Default for Flow2Params {
    fn default() -> Self {
        Self {
            singer_id: 0,
            seed: 42,
            breath: 0.2,
            tension: 0.0,
            clean_studio: 1.0,
            refine_steps: 8,
            refine_sigma: 0.08,
            use_duration_net: true,
        }
    }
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
    fn forward_inplace(
        &self,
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

        // --------------------------------------------------------------------
        // 1. Pre-LN RoPE Multi-Head Self-Attention + Residual
        // --------------------------------------------------------------------
        layer_norm_frame_major_into(&self.attn_norm, h, t_frames, &mut scratch.norm_buf);
        self.qkv_proj
            .forward_frame_major(&scratch.norm_buf, t_frames, &mut scratch.qkv);

        // Unpack [T, 3*d_model] into head-major Q, K, V [n_heads, T, head_dim] and apply RoPE to Q & K.
        let stride_qkv = 3 * d_model;
        for head in 0..n_heads {
            let h_off_in = head * head_dim;
            let h_off_out = head * t_frames * head_dim;
            for t in 0..t_frames {
                let src_base = t * stride_qkv;
                let dst_base = h_off_out + t * head_dim;
                let c_row = &rope_cos[t * half_dim..(t + 1) * half_dim];
                let s_row = &rope_sin[t * half_dim..(t + 1) * half_dim];

                let q_src = &scratch.qkv[src_base + h_off_in..src_base + h_off_in + head_dim];
                let k_src = &scratch.qkv
                    [src_base + d_model + h_off_in..src_base + d_model + h_off_in + head_dim];
                let v_src = &scratch.qkv[src_base + 2 * d_model + h_off_in
                    ..src_base + 2 * d_model + h_off_in + head_dim];

                let q_dst = &mut scratch.q_heads[dst_base..dst_base + head_dim];
                let k_dst = &mut scratch.k_heads[dst_base..dst_base + head_dim];
                let v_dst = &mut scratch.v_heads[dst_base..dst_base + head_dim];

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

        // Scaled dot-product attention per head, writing directly into frame-major ctx [T, d_model]
        for head in 0..n_heads {
            let h_base = head * t_frames * head_dim;
            let q_h = &scratch.q_heads[h_base..h_base + t_frames * head_dim];
            let k_h = &scratch.k_heads[h_base..h_base + t_frames * head_dim];
            let v_h = &scratch.v_heads[h_base..h_base + t_frames * head_dim];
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
                    scratch.scores[s] = sc;
                    if sc > max_score {
                        max_score = sc;
                    }
                }

                let mut sum_exp = 0.0f32;
                for s in 0..t_frames {
                    let w = (scratch.scores[s] - max_score).exp();
                    scratch.scores[s] = w;
                    sum_exp += w;
                }
                let inv_sum = 1.0f32 / sum_exp.max(1e-20);

                let ctx_dst = &mut scratch.ctx[t * d_model + dst_h_off
                    ..t * d_model + dst_h_off + head_dim];
                ctx_dst.fill(0.0);
                for s in 0..t_frames {
                    let w = scratch.scores[s] * inv_sum;
                    let v_row = &v_h[s * head_dim..(s + 1) * head_dim];
                    for d in 0..head_dim {
                        ctx_dst[d] += w * v_row[d];
                    }
                }
            }
        }

        self.out_proj
            .forward_frame_major(&scratch.ctx, t_frames, &mut scratch.proj_out);
        for i in 0..h.len() {
            h[i] += scratch.proj_out[i];
        }

        // --------------------------------------------------------------------
        // 2. Pre-LN GLU Depthwise Convolution + Residual
        // --------------------------------------------------------------------
        layer_norm_frame_major_into(&self.conv_norm, h, t_frames, &mut scratch.norm_buf);
        self.conv_pw1
            .forward_frame_major(&scratch.norm_buf, t_frames, &mut scratch.pw1_out);

        // GLU: a = pw1[..d_model], b = pw1[d_model..2*d_model], u = a * sigmoid(b)
        for t in 0..t_frames {
            let src = &scratch.pw1_out[t * 2 * d_model..(t + 1) * 2 * d_model];
            let dst = &mut scratch.glu_out[t * d_model..(t + 1) * d_model];
            for c in 0..d_model {
                dst[c] = src[c] * sigmoid(src[d_model + c]);
            }
        }

        self.conv_dw
            .forward_frame_major(&scratch.glu_out, t_frames, &mut scratch.dw_out);
        layer_norm_frame_major_inplace(&self.conv_ln, &mut scratch.dw_out, t_frames);
        silu_inplace(&mut scratch.dw_out);
        self.conv_pw2
            .forward_frame_major(&scratch.dw_out, t_frames, &mut scratch.proj_out);
        for i in 0..h.len() {
            h[i] += scratch.proj_out[i];
        }

        // --------------------------------------------------------------------
        // 3. Pre-LN GELU-tanh FFN + Residual
        // --------------------------------------------------------------------
        layer_norm_frame_major_into(&self.ffn_norm, h, t_frames, &mut scratch.norm_buf);
        self.ffn_w1
            .forward_frame_major(&scratch.norm_buf, t_frames, &mut scratch.ffn_hidden);
        for v in scratch.ffn_hidden[..t_frames * ff_dim].iter_mut() {
            *v = gelu_tanh(*v);
        }
        self.ffn_w2
            .forward_frame_major(&scratch.ffn_hidden, t_frames, &mut scratch.proj_out);
        for i in 0..h.len() {
            h[i] += scratch.proj_out[i];
        }
    }
}

struct ConformerScratch {
    norm_buf: Vec<f32>,
    qkv: Vec<f32>,
    q_heads: Vec<f32>,
    k_heads: Vec<f32>,
    v_heads: Vec<f32>,
    scores: Vec<f32>,
    ctx: Vec<f32>,
    proj_out: Vec<f32>,
    pw1_out: Vec<f32>,
    glu_out: Vec<f32>,
    dw_out: Vec<f32>,
    ffn_hidden: Vec<f32>,
}

impl ConformerScratch {
    fn new(t_frames: usize, d_model: usize, ff_dim: usize) -> Self {
        Self {
            norm_buf: vec![0.0; t_frames * d_model],
            qkv: vec![0.0; t_frames * 3 * d_model],
            q_heads: vec![0.0; t_frames * d_model],
            k_heads: vec![0.0; t_frames * d_model],
            v_heads: vec![0.0; t_frames * d_model],
            scores: vec![0.0; t_frames],
            ctx: vec![0.0; t_frames * d_model],
            proj_out: vec![0.0; t_frames * d_model],
            pw1_out: vec![0.0; t_frames * 2 * d_model],
            glu_out: vec![0.0; t_frames * d_model],
            dw_out: vec![0.0; t_frames * d_model],
            ffn_hidden: vec![0.0; t_frames * ff_dim],
        }
    }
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

        // Conformer Backbone
        let mut layers = Vec::with_capacity(header.n_layers);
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

        // Shallow Flow Refiner
        let ref_in_dim = header.ref_in_dim();
        let ref_in = Conv1d::read(data, &mut cur, ref_in_dim, header.ref_ch, 1, 1, 0, 1)?;
        let mut ref_blocks = Vec::with_capacity(header.ref_blocks);
        for &d in &FLOW2_REF_DILATIONS {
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
        self.infer_frame_feats_frame_major(
            &frame_feats_tm,
            score_f0_hz,
            n_frames,
            seed,
            refine_steps,
            refine_sigma,
            x0_override,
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

        // 1. Conformer Input projection + LayerNorm: [T, cond_in_dim] -> [T, d_model]
        let mut h = vec![0.0f32; n_frames * d_model];
        self.in_proj.forward_frame_major(frame_feats, n_frames, &mut h);
        layer_norm_frame_major_inplace(&self.in_norm, &mut h, n_frames);

        // 2. Precompute RoPE sin/cos tables (theta = 10000.0) and run n_layers ConformerBlocks
        let (rope_cos, rope_sin) = precompute_rope(n_frames, head_dim, FLOW2_ROPE_THETA);
        let mut scratch = ConformerScratch::new(n_frames, d_model, self.header.ff_dim);
        for layer in &self.layers {
            layer.forward_inplace(
                &mut h,
                n_frames,
                n_heads,
                &rope_cos,
                &rope_sin,
                &mut scratch,
            );
        }

        // 3. Final encoder LayerNorm -> Prosody Head -> Base-Mel Head
        layer_norm_frame_major_inplace(&self.enc_norm, &mut h, n_frames);
        let enc_h = h; // [T, d_model]

        let mut pros_tm = vec![0.0f32; n_frames * PROS_DIM];
        self.pros_head
            .forward_frame_major(&enc_h, n_frames, &mut pros_tm);

        // Concatenate [enc_h, pros_tm] per frame -> [T, d_model + 3]
        let base_in_dim = d_model + PROS_DIM;
        let mut base_in = vec![0.0f32; n_frames * base_in_dim];
        for t in 0..n_frames {
            let dst = &mut base_in[t * base_in_dim..(t + 1) * base_in_dim];
            dst[0..d_model].copy_from_slice(&enc_h[t * d_model..(t + 1) * d_model]);
            dst[d_model..base_in_dim].copy_from_slice(&pros_tm[t * PROS_DIM..(t + 1) * PROS_DIM]);
        }
        let mut base_mel_tm = vec![0.0f32; n_frames * n_mels];
        self.base_mel_head
            .forward_frame_major(&base_in, n_frames, &mut base_mel_tm);

        // Transpose prosody [3, T] and base_mel_norm [n_mels, T] to channel-major
        let prosody = transpose_frame_to_channel(&pros_tm, n_frames, PROS_DIM);
        let base_mel_norm = transpose_frame_to_channel(&base_mel_tm, n_frames, n_mels);

        // 4. Midpoint (RK2) Shallow Flow Refiner
        let r = if refine_steps == 0 {
            vec![0.0f32; n_mels * n_frames]
        } else {
            let mut r = if let Some(x0) = x0_override {
                x0.to_vec()
            } else {
                let mut rng = Rng::new(seed ^ 0xA5A5_5A5A_1357_9BDF);
                let mut buf = vec![0.0f32; n_mels * n_frames];
                for v in buf.iter_mut() {
                    *v = rng.randn() * refine_sigma;
                }
                buf
            };

            let enc_h_ch = transpose_frame_to_channel(&enc_h, n_frames, d_model);
            let ref_in_dim = self.header.ref_in_dim();
            let mut ref_inp = vec![0.0f32; ref_in_dim * n_frames];

            // Static concat: [r_t (n_mels), t_emb (16), base_mel_norm (n_mels), enc_h_ch (d_model), prosody (3)]
            let t_off = n_mels * n_frames;
            let base_off = (n_mels + TIME_EMB_DIM) * n_frames;
            let enc_off = (n_mels + TIME_EMB_DIM + n_mels) * n_frames;
            let pros_off = (n_mels + TIME_EMB_DIM + n_mels + d_model) * n_frames;

            ref_inp[base_off..base_off + n_mels * n_frames].copy_from_slice(&base_mel_norm);
            ref_inp[enc_off..enc_off + d_model * n_frames].copy_from_slice(&enc_h_ch);
            ref_inp[pros_off..pros_off + PROS_DIM * n_frames].copy_from_slice(&prosody);

            let dt = 1.0f32 / (refine_steps as f32);
            let mut r_mid = vec![0.0f32; n_mels * n_frames];

            for step in 0..refine_steps {
                let t0 = (step as f32) * dt;
                let t_mid = t0 + 0.5 * dt;

                let v1 = self.eval_refiner(&mut ref_inp, &r, t0, t_off, n_frames);
                let half_dt = 0.5 * dt;
                for i in 0..r.len() {
                    r_mid[i] = r[i] + half_dt * v1[i];
                }

                let v2 = self.eval_refiner(&mut ref_inp, &r_mid, t_mid, t_off, n_frames);
                for i in 0..r.len() {
                    r[i] += dt * v2[i];
                }
            }
            r
        };

        // 5. Denormalize: mel[m, t] = (base_mel_norm[m, t] + r[m, t]) * mel_std[m].max(1e-5) + mel_mean[m]
        let mut mel = vec![0.0f32; n_mels * n_frames];
        for m in 0..n_mels {
            let std = self.mel_std[m].max(1e-5);
            let mean = self.mel_mean[m];
            let base = m * n_frames;
            for t in 0..n_frames {
                let idx = base + t;
                mel[idx] = (base_mel_norm[idx] + r[idx]) * std + mean;
            }
        }

        // 6. Decode continuous F0 contour [T] and voicing flags [T]
        let (f0_hz, uv) = prosody_to_f0(&prosody, score_f0_hz, n_frames);

        Ok(FlowOutput {
            n_frames,
            mel,
            f0_hz,
            uv,
            prosody,
            dur_scales: Vec::new(),
        })
    }

    #[inline]
    fn eval_refiner(
        &self,
        ref_inp: &mut [f32],
        r_cur: &[f32],
        t_val: f32,
        t_off: usize,
        n_frames: usize,
    ) -> Vec<f32> {
        ref_inp[0..r_cur.len()].copy_from_slice(r_cur);
        let t_emb = sinusoidal_time_embedding(t_val);
        for (k, &tv) in t_emb.iter().enumerate() {
            ref_inp[t_off + k * n_frames..t_off + (k + 1) * n_frames].fill(tv);
        }
        let (mut h, _) = self.ref_in.forward(ref_inp, n_frames);
        silu_inplace(&mut h);
        for blk in &self.ref_blocks {
            h = blk.forward(&h, n_frames);
        }
        let (vel, _) = self.ref_out.forward(&h, n_frames);
        vel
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
        if score.is_empty() {
            return Err("score must contain at least one phoneme".to_string());
        }
        let n_ph = score.len();
        let ph_dim = self.header.ph_dim;
        let singer_dim = self.header.singer_dim;
        let singer_vec = self.singer_slice(params.singer_id);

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

                let row = &mut frame_feats[t * cond_in_dim..(t + 1) * cond_in_dim];
                row[0..ph_dim].copy_from_slice(prev_vec);
                row[ph_dim..2 * ph_dim].copy_from_slice(curr_vec);
                row[2 * ph_dim..3 * ph_dim].copy_from_slice(next_vec);
                row[s_off..s_off + singer_dim].copy_from_slice(singer_vec);

                if is_active {
                    row[sc_off] = log2_f0;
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

                score_f0_hz[t] = f0_score;
            }
            t_cur += nf;
        }

        let mut out = self.infer_frame_feats_frame_major(
            &frame_feats,
            &score_f0_hz,
            total_frames,
            params.seed,
            params.refine_steps,
            params.refine_sigma,
            None,
        )?;
        out.dur_scales = dur_scales;
        Ok(out)
    }
}

/// Parse an explicit phoneme-score string into `Vec<ScorePhoneme>`.
///
/// Format: newline- or `;`-separated entries, each `"ph1 [ph2 ...] <midi> <dur_s>"`, e.g.:
/// `"sh ow 63 0.46; m iy 59 0.32; dh ah 61 0.53; s iy 62 0.86"`.
///
/// Consonants in a pitched syllable receive ~80 ms (capped at 45% of `dur_s` when a vowel is
/// present), and the vowel(s) fill the remaining duration of `dur_s`.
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
    debug_assert_eq!(input.len(), t_frames * c);
    debug_assert_eq!(out.len(), t_frames * c);
    let inv_c = 1.0f32 / (c as f32);
    for t in 0..t_frames {
        let src = &input[t * c..(t + 1) * c];
        let dst = &mut out[t * c..(t + 1) * c];
        let mut sum = 0.0f32;
        for &v in src {
            sum += v;
        }
        let mean = sum * inv_c;
        let mut var_sum = 0.0f32;
        for &v in src {
            let d = v - mean;
            var_sum += d * d;
        }
        let inv_std = 1.0f32 / (var_sum * inv_c + ln.eps).sqrt();
        for ch in 0..c {
            dst[ch] = (src[ch] - mean) * inv_std * ln.weight[ch] + ln.bias[ch];
        }
    }
}

#[inline]
fn layer_norm_frame_major_inplace(ln: &LayerNorm, buf: &mut [f32], t_frames: usize) {
    let c = ln.channels;
    debug_assert_eq!(buf.len(), t_frames * c);
    let inv_c = 1.0f32 / (c as f32);
    for t in 0..t_frames {
        let row = &mut buf[t * c..(t + 1) * c];
        let mut sum = 0.0f32;
        for &v in row.iter() {
            sum += v;
        }
        let mean = sum * inv_c;
        let mut var_sum = 0.0f32;
        for &v in row.iter() {
            let d = v - mean;
            var_sum += d * d;
        }
        let inv_std = 1.0f32 / (var_sum * inv_c + ln.eps).sqrt();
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
