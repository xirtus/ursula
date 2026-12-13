//! `VOXNSF01` NSF-HiFiGAN 48 kHz Universal Singing Vocoder Loader & Waveform Generator.
//!
//! Matches `neural/nsf_flow/train_nsf_hifigan.py` byte-for-byte:
//! - Exact 80-byte little-endian header `<8s5I4I4I2I3I`:
//!   `magic = b"VOXNSF01"`,
//!   `[n_mels=80, ch_init=128, n_harmonics=8, sample_rate=48000, hop_length=240]`,
//!   `upsample_rates = [5, 4, 4, 3]`,
//!   `upsample_kernels = [10, 8, 8, 6]`,
//!   `mrf_kernels = [3, 7]`,
//!   `mrf_dilations = [1, 3, 5]`.
//! - Exact sequential weights (`f16` weights decoded to `f32`, `f32` biases):
//!   1. `sine_merge` (`Linear(9 -> 1)`: `weight [1, 9]` f16, `bias [1]` f32)
//!   2. `conv_pre` (`Conv1d(80 -> 128, k=7, pad=3)`)
//!   3. For stage `i in 0..4`:
//!      - `up_i` (`ConvTranspose1d`, `pad=(u_k - u_r + 1)/2`, `out_pad=(u_k - u_r) % 2`)
//!      - `noise_conv_i` (`Conv1d(1 -> c_out, k=src_k, s=src_s, pad=(src_k - src_s + 1)/2)`)
//!      - For `j in 0..2` (MRF ResBlock `k=[3, 7]`):
//!        - For `d in [1, 3, 5]`:
//!          - `c1` (`Conv1d(c_out -> c_out, k, dil=d, pad=(k-1)*d/2)`)
//!          - `c2` (`Conv1d(c_out -> c_out, k, dil=1, pad=(k-1)/2)`)
//!   4. `conv_post` (`Conv1d(8 -> 1, k=7, pad=3)`) -> `tanh`!

use std::fs;
use std::path::Path;

use crate::f16::{read_f16_vec, read_f32_vec, read_u32, write_f16_slice, write_f32_slice};
use crate::nn::{leaky_relu_inplace, Conv1d, ConvTranspose1d, Rng};

pub const VOXNSF01_MAGIC: &[u8; 8] = b"VOXNSF01";
pub const VOXNSF01_HEADER_BYTES: usize = 80;
pub const LEAKY_RELU_SLOPE: f32 = 0.1;

/// Exact 80-byte `VOXNSF01` header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoxNsfHeader {
    pub n_mels: usize,
    pub ch_init: usize,
    pub n_harmonics: usize,
    pub sample_rate: usize,
    pub hop_length: usize,
    pub upsample_rates: [usize; 4],
    pub upsample_kernels: [usize; 4],
    pub mrf_kernels: [usize; 2],
    pub mrf_dilations: [usize; 3],
}

impl Default for VoxNsfHeader {
    fn default() -> Self {
        Self {
            n_mels: 80,
            ch_init: 128,
            n_harmonics: 8,
            sample_rate: 48_000,
            hop_length: 240,
            upsample_rates: [5, 4, 4, 3],
            upsample_kernels: [10, 8, 8, 6],
            mrf_kernels: [3, 7],
            mrf_dilations: [1, 3, 5],
        }
    }
}

/// MRF Residual Block with 3 dilated sub-blocks (`convs1[d]` + `convs2[1]`).
#[derive(Clone, Debug)]
pub struct MrfResBlock {
    pub convs1: Vec<Conv1d>,
    pub convs2: Vec<Conv1d>,
}

impl MrfResBlock {
    pub fn read(
        data: &[u8],
        cursor: &mut usize,
        channels: usize,
        kernel_size: usize,
        dilations: &[usize],
    ) -> Result<Self, String> {
        let mut convs1 = Vec::with_capacity(dilations.len());
        let mut convs2 = Vec::with_capacity(dilations.len());
        let pad2 = (kernel_size - 1) / 2;
        for &d in dilations {
            let pad1 = (kernel_size - 1) * d / 2;
            let c1 = Conv1d::read(data, cursor, channels, channels, kernel_size, 1, pad1, d)?;
            let c2 = Conv1d::read(data, cursor, channels, channels, kernel_size, 1, pad2, 1)?;
            convs1.push(c1);
            convs2.push(c2);
        }
        Ok(Self { convs1, convs2 })
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        for (c1, c2) in self.convs1.iter().zip(self.convs2.iter()) {
            c1.write(out);
            c2.write(out);
        }
    }

    /// Forward pass matching PyTorch `ResBlock::forward`:
    /// `for (c1, c2): x = x + c2(LeakyReLU(c1(LeakyReLU(x))))`.
    pub fn forward(&self, input: &[f32], len: usize) -> Vec<f32> {
        let mut x = input.to_vec();
        for (c1, c2) in self.convs1.iter().zip(self.convs2.iter()) {
            let mut h = x.clone();
            leaky_relu_inplace(&mut h, LEAKY_RELU_SLOPE);
            let (mut h, _) = c1.forward(&h, len);
            leaky_relu_inplace(&mut h, LEAKY_RELU_SLOPE);
            let (h, _) = c2.forward(&h, len);
            for (xi, &hi) in x.iter_mut().zip(h.iter()) {
                *xi += hi;
            }
        }
        x
    }
}

/// One upsampling stage of NSF-HiFiGAN.
#[derive(Clone, Debug)]
pub struct UpsampleStage {
    pub up: ConvTranspose1d,
    pub noise_conv: Conv1d,
    pub mrfs: [MrfResBlock; 2],
}

/// Pure-Rust `VOXNSF01` NSF-HiFiGAN 48 kHz vocoder.
#[derive(Clone, Debug)]
pub struct VoxNsfModel {
    pub header: VoxNsfHeader,
    pub sine_merge_weight: Vec<f32>, // [n_harmonics + 1]
    pub sine_merge_bias: f32,        // [1]
    pub conv_pre: Conv1d,
    pub stages: Vec<UpsampleStage>,  // 4 stages
    pub conv_post: Conv1d,
}

impl VoxNsfModel {
    /// Load a `VOXNSF01` binary model from disk.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let data = fs::read(path.as_ref())
            .map_err(|e| format!("failed to read VOXNSF01 file {:?}: {}", path.as_ref(), e))?;
        Self::from_bytes(&data)
    }

    /// Parse a `VOXNSF01` binary buffer in exact sequential order matching `export_vox_nsf_bin`.
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < VOXNSF01_HEADER_BYTES {
            return Err(format!(
                "VOXNSF01 buffer too short: {} bytes (need >= {})",
                data.len(),
                VOXNSF01_HEADER_BYTES
            ));
        }
        if &data[0..8] != VOXNSF01_MAGIC {
            return Err(format!(
                "invalid VOXNSF01 magic: {:?} (expected {:?})",
                &data[0..8],
                VOXNSF01_MAGIC
            ));
        }
        let mut cur = 8usize;
        let n_mels = read_u32(data, &mut cur)? as usize;
        let ch_init = read_u32(data, &mut cur)? as usize;
        let n_harmonics = read_u32(data, &mut cur)? as usize;
        let sample_rate = read_u32(data, &mut cur)? as usize;
        let hop_length = read_u32(data, &mut cur)? as usize;

        let mut upsample_rates = [0usize; 4];
        for r in upsample_rates.iter_mut() {
            *r = read_u32(data, &mut cur)? as usize;
        }
        let mut upsample_kernels = [0usize; 4];
        for k in upsample_kernels.iter_mut() {
            *k = read_u32(data, &mut cur)? as usize;
        }
        let mut mrf_kernels = [0usize; 2];
        for k in mrf_kernels.iter_mut() {
            *k = read_u32(data, &mut cur)? as usize;
        }
        let mut mrf_dilations = [0usize; 3];
        for d in mrf_dilations.iter_mut() {
            *d = read_u32(data, &mut cur)? as usize;
        }
        debug_assert_eq!(cur, VOXNSF01_HEADER_BYTES);

        let prod: usize = upsample_rates.iter().product();
        if prod != hop_length {
            return Err(format!(
                "VOXNSF01 upsample product {} != hop_length {}",
                prod, hop_length
            ));
        }
        if ch_init < 16 || (ch_init & 15) != 0 {
            return Err(format!("invalid VOXNSF01 ch_init={}", ch_init));
        }

        let header = VoxNsfHeader {
            n_mels,
            ch_init,
            n_harmonics,
            sample_rate,
            hop_length,
            upsample_rates,
            upsample_kernels,
            mrf_kernels,
            mrf_dilations,
        };

        // 1. sine_merge: Linear(n_harmonics + 1 -> 1)
        let sine_merge_weight = read_f16_vec(data, &mut cur, n_harmonics + 1)?;
        let sine_merge_bias_vec = read_f32_vec(data, &mut cur, 1)?;
        let sine_merge_bias = sine_merge_bias_vec[0];

        // 2. conv_pre: Conv1d(n_mels -> ch_init, k=7, pad=3)
        let conv_pre = Conv1d::read(data, &mut cur, n_mels, ch_init, 7, 1, 3, 1)?;

        // 3. 4 upsampling stages
        let mut stages = Vec::with_capacity(4);
        for i in 0..4 {
            let c_in = ch_init >> i;
            let c_out = (ch_init >> 1) >> i;
            let u_r = upsample_rates[i];
            let u_k = upsample_kernels[i];
            let u_pad = (u_k - u_r + 1) / 2;
            let u_opad = (u_k - u_r) % 2;

            let up = ConvTranspose1d::read(data, &mut cur, c_in, c_out, u_k, u_r, u_pad, u_opad)?;

            // src_strides = [48, 12, 3, 1] = product of remaining upsample rates after stage i
            let s_stride: usize = upsample_rates[i + 1..].iter().product();
            let s_k = if s_stride == 1 { 1 } else { 2 * s_stride };
            let s_pad = (s_k - s_stride + 1) / 2;
            let noise_conv = Conv1d::read(data, &mut cur, 1, c_out, s_k, s_stride, s_pad, 1)?;

            let mrf0 = MrfResBlock::read(data, &mut cur, c_out, mrf_kernels[0], &mrf_dilations)?;
            let mrf1 = MrfResBlock::read(data, &mut cur, c_out, mrf_kernels[1], &mrf_dilations)?;

            stages.push(UpsampleStage {
                up,
                noise_conv,
                mrfs: [mrf0, mrf1],
            });
        }

        // 4. conv_post: Conv1d(ch_init >> 4 -> 1, k=7, pad=3)
        let conv_post = Conv1d::read(data, &mut cur, ch_init >> 4, 1, 7, 1, 3, 1)?;

        if cur != data.len() {
            return Err(format!(
                "VOXNSF01 trailing bytes: parsed {} bytes, file has {} bytes",
                cur,
                data.len()
            ));
        }

        Ok(Self {
            header,
            sine_merge_weight,
            sine_merge_bias,
            conv_pre,
            stages,
            conv_post,
        })
    }

    /// Serialize this model to exact `VOXNSF01` binary format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(VOXNSF01_MAGIC);
        let h = &self.header;
        for &v in &[
            h.n_mels as u32,
            h.ch_init as u32,
            h.n_harmonics as u32,
            h.sample_rate as u32,
            h.hop_length as u32,
            h.upsample_rates[0] as u32,
            h.upsample_rates[1] as u32,
            h.upsample_rates[2] as u32,
            h.upsample_rates[3] as u32,
            h.upsample_kernels[0] as u32,
            h.upsample_kernels[1] as u32,
            h.upsample_kernels[2] as u32,
            h.upsample_kernels[3] as u32,
            h.mrf_kernels[0] as u32,
            h.mrf_kernels[1] as u32,
            h.mrf_dilations[0] as u32,
            h.mrf_dilations[1] as u32,
            h.mrf_dilations[2] as u32,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        debug_assert_eq!(out.len(), VOXNSF01_HEADER_BYTES);

        write_f16_slice(&mut out, &self.sine_merge_weight);
        write_f32_slice(&mut out, &[self.sine_merge_bias]);
        self.conv_pre.write(&mut out);

        for stage in &self.stages {
            stage.up.write(&mut out);
            stage.noise_conv.write(&mut out);
            stage.mrfs[0].write(&mut out);
            stage.mrfs[1].write(&mut out);
        }

        self.conv_post.write(&mut out);
        out
    }

    /// Exact `SineGen` harmonic + explicit unvoiced noise source generator:
    /// - Linearly upsamples `f0_hz[T]` to `f0_up[T * hop_length]` (`align_corners=False`)
    /// - `uv = (f0_up > 40.0)`
    /// - Cumulative phase `phi = 2*pi * (cumsum(f0_up / sr) mod 1)`
    /// - `8` harmonics: `0.1 * sin(h * phi) * uv + 0.003 * N(0, 1)`
    /// - 9th noise channel: `N(0, 1) * (0.003 * uv + 0.30 * (1 - uv))`
    /// - Output: `tanh(sine_merge(src_9))` of length `T * hop_length`.
    pub fn generate_source(&self, f0_hz: &[f32], seed: u64) -> Vec<f32> {
        let t_frames = f0_hz.len();
        let hop = self.header.hop_length;
        let sr = self.header.sample_rate as f64;
        let n_harm = self.header.n_harmonics;
        let n_samples = t_frames * hop;

        let mut source = vec![0.0f32; n_samples];
        if n_samples == 0 {
            return source;
        }

        let mut rng = Rng::new(seed);
        let mut cycles: f64 = 0.0;
        let max_idx = (t_frames - 1) as f64;
        let hop_f = hop as f64;

        for n in 0..n_samples {
            // Exact PyTorch F.interpolate(..., scale_factor=hop, mode="linear", align_corners=False)
            let src_x = (((n as f64) + 0.5) / hop_f - 0.5).clamp(0.0, max_idx);
            let i0 = src_x.floor() as usize;
            let i1 = (i0 + 1).min(t_frames - 1);
            let frac = (src_x - (i0 as f64)) as f32;
            let f0 = f0_hz[i0] * (1.0 - frac) + f0_hz[i1] * frac;

            let uv = if f0 > 40.0 { 1.0f32 } else { 0.0f32 };
            cycles += (f0 as f64) / sr;
            let phi = (std::f64::consts::TAU * cycles.rem_euclid(1.0)) as f32;

            let mut acc = self.sine_merge_bias;
            for h in 0..n_harm {
                let harm_idx = (h + 1) as f32;
                let h_val = 0.1 * (harm_idx * phi).sin() * uv + 0.003 * rng.randn();
                acc += self.sine_merge_weight[h] * h_val;
            }
            let noise_ch = rng.randn() * (0.003 * uv + 0.30 * (1.0 - uv));
            acc += self.sine_merge_weight[n_harm] * noise_ch;

            source[n] = acc.tanh();
        }
        source
    }

    /// Vocode a channel-major log-mel spectrogram `mel [n_mels, T]` and `f0_hz [T]`
    /// into a 48 kHz mono waveform of exact length `T * hop_length` bounded in `[-1, 1]`.
    pub fn vocode(&self, mel: &[f32], f0_hz: &[f32], seed: u64) -> Result<Vec<f32>, String> {
        let t_frames = f0_hz.len();
        let expected_mel = self.header.n_mels * t_frames;
        if mel.len() != expected_mel {
            return Err(format!(
                "mel length {} != n_mels({}) * n_frames({}) = {}",
                mel.len(),
                self.header.n_mels,
                t_frames,
                expected_mel
            ));
        }
        if t_frames == 0 {
            return Ok(Vec::new());
        }

        let source = self.generate_source(f0_hz, seed);
        let src_len = source.len();

        let (mut x, mut len) = self.conv_pre.forward(mel, t_frames);

        for stage in &self.stages {
            leaky_relu_inplace(&mut x, LEAKY_RELU_SLOPE);
            let (mut up_x, up_len) = stage.up.forward(&x, len);
            let (nc, nc_len) = stage.noise_conv.forward(&source, src_len);
            if nc_len != up_len {
                return Err(format!(
                    "internal NSF length mismatch: up_len={} != nc_len={}",
                    up_len, nc_len
                ));
            }
            for (dst, &src) in up_x.iter_mut().zip(nc.iter()) {
                *dst += src;
            }

            let m0 = stage.mrfs[0].forward(&up_x, up_len);
            let m1 = stage.mrfs[1].forward(&up_x, up_len);
            let mut merged = m0;
            for (a, &b) in merged.iter_mut().zip(m1.iter()) {
                *a = 0.5 * (*a + b);
            }
            x = merged;
            len = up_len;
        }

        leaky_relu_inplace(&mut x, LEAKY_RELU_SLOPE);
        let (mut wav, wav_len) = self.conv_post.forward(&x, len);
        debug_assert_eq!(wav_len, t_frames * self.header.hop_length);
        for s in wav.iter_mut() {
            *s = s.tanh();
        }
        Ok(wav)
    }
}
