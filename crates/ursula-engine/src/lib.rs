//! Pure-Rust Zero-Dependency `vox-neural` (`VOXFLOW1` + `VOXFLOW2` + `VOXNSF01` NSF-HiFiGAN + `VOXVOC01` HNM-Vocos)
//! 48 kHz Neural Singing Voice Inference Engine.

pub mod bench;
pub mod causal_wavehax;
pub mod cmudict;
pub mod expression;
pub mod f16;
pub mod ffi;
pub mod finish;
pub mod flow;
pub mod flow2;
pub mod g2p;
pub mod json;
pub mod mcp;
pub mod melody_composer;
pub mod midi;
pub mod nn;
pub mod npc_markup;
pub mod nsf;
pub mod oscore;
pub mod osing;
pub mod physics;
pub mod presets;
pub mod q8_0;
pub mod shell;
pub mod speak;
pub mod speech_flow;
pub mod speech_prosody;
pub mod stream_speak;
pub mod svc;
pub mod synth_dsp;
pub mod text_norm;
pub mod verify;
pub mod vocos;
pub mod voice_dna;
pub mod wav;

#[cfg(test)]
mod tests {
    use crate::f16::{f16_to_f32, f32_to_f16};
    use crate::flow::{
        align_lyrics_and_midi, sinusoidal_time_embedding, FlowParams, VoxFlowHeader, VoxFlowModel,
        COND_IN_DIM, DUR_HIDDEN_DIM, DUR_IN_DIM, MEL_DILATIONS, PHONEME_EMB_DIM, PROS_DILATIONS,
        PROS_DIM, SINGER_EMB_DIM, TIME_EMB_DIM, VOXFLOW1_HEADER_BYTES,
    };
    use crate::flow2::{
        build_play_note_score, parse_phonemes_score, ConformerBlock, Flow2Params, VoxFlow2Header,
        VoxFlow2Model, FLOW2_DUR_BLOCKS, FLOW2_DUR_CH, FLOW2_LN_EPS, FLOW2_REF_DILATIONS,
        VOXFLOW2_HEADER_BYTES,
    };
    use crate::g2p::{lyrics_to_phonemes, phoneme_to_id, word_to_phonemes, PHONEMES};
    use crate::nn::{Conv1d, ConvTranspose1d, DilatedResBlock, LayerNorm, Rng};
    use crate::nsf::{MrfResBlock, UpsampleStage, VoxNsfHeader, VoxNsfModel, VOXNSF01_HEADER_BYTES};
    use crate::vocos::{
        irfft, istft_ola, rfft, stft_reflect, ConvNeXtBlock, DepthwiseConv1d, Linear,
        VoxVocosHeader, VoxVocosModel, VOCOS_LN_EPS, VOXVOC01_HEADER_BYTES,
    };

    fn make_conv1d(
        rng: &mut Rng,
        c_in: usize,
        c_out: usize,
        k: usize,
        s: usize,
        pad: usize,
        dil: usize,
        scale: f32,
    ) -> Conv1d {
        let weight = (0..c_out * c_in * k)
            .map(|_| f16_to_f32(f32_to_f16(rng.randn() * scale)))
            .collect();
        let bias = (0..c_out).map(|_| rng.randn() * (scale * 0.5)).collect();
        Conv1d {
            c_in,
            c_out,
            kernel_size: k,
            stride: s,
            padding: pad,
            dilation: dil,
            weight,
            bias,
        }
    }

    fn make_conv_t1d(
        rng: &mut Rng,
        c_in: usize,
        c_out: usize,
        k: usize,
        s: usize,
        pad: usize,
        opad: usize,
        scale: f32,
    ) -> ConvTranspose1d {
        let weight = (0..c_in * c_out * k)
            .map(|_| f16_to_f32(f32_to_f16(rng.randn() * scale)))
            .collect();
        let bias = (0..c_out).map(|_| rng.randn() * (scale * 0.5)).collect();
        ConvTranspose1d {
            c_in,
            c_out,
            kernel_size: k,
            stride: s,
            padding: pad,
            output_padding: opad,
            weight,
            bias,
        }
    }

    fn make_dilated_res_block(rng: &mut Rng, ch: usize, k: usize, dil: usize) -> DilatedResBlock {
        let pad = (k / 2) * dil;
        let conv = make_conv1d(rng, ch, ch, k, 1, pad, dil, 0.02);
        let norm = LayerNorm {
            channels: ch,
            eps: 1e-5,
            weight: vec![1.0; ch],
            bias: vec![0.0; ch],
        };
        DilatedResBlock { conv, norm }
    }

    fn build_synthetic_voxflow1(seed: u64) -> VoxFlowModel {
        let mut rng = Rng::new(seed);
        let header = VoxFlowHeader::default();

        let singer_emb: Vec<f32> = (0..header.n_singers * SINGER_EMB_DIM)
            .map(|_| f16_to_f32(f32_to_f16(rng.randn() * 0.05)))
            .collect();
        let phoneme_emb: Vec<f32> = (0..header.n_phonemes * PHONEME_EMB_DIM)
            .map(|_| f16_to_f32(f32_to_f16(rng.randn() * 0.05)))
            .collect();

        let dur_c1 = make_conv1d(&mut rng, DUR_IN_DIM, DUR_HIDDEN_DIM, 3, 1, 1, 1, 0.02);
        let dur_c2 = make_conv1d(&mut rng, DUR_HIDDEN_DIM, DUR_HIDDEN_DIM, 3, 1, 1, 1, 0.02);
        let dur_out = make_conv1d(&mut rng, DUR_HIDDEN_DIM, 1, 1, 1, 0, 1, 0.01);

        let cond_proj = make_conv1d(&mut rng, COND_IN_DIM, header.cond_dim, 1, 1, 0, 1, 0.02);

        let pros_in_dim = PROS_DIM + TIME_EMB_DIM + header.cond_dim;
        let pros_in = make_conv1d(&mut rng, pros_in_dim, header.pros_ch, 1, 1, 0, 1, 0.02);
        let pros_blocks = PROS_DILATIONS
            .iter()
            .map(|&d| make_dilated_res_block(&mut rng, header.pros_ch, 5, d))
            .collect();
        let mut pros_out = make_conv1d(&mut rng, header.pros_ch, PROS_DIM, 1, 1, 0, 1, 0.02);
        // Bias UV channel positively so voiced frames are active in synthetic test
        pros_out.bias[2] = 0.8;

        let mel_in_dim = header.n_mels + TIME_EMB_DIM + header.cond_dim + PROS_DIM;
        let mel_in = make_conv1d(&mut rng, mel_in_dim, header.mel_ch, 1, 1, 0, 1, 0.02);
        let mel_blocks = MEL_DILATIONS
            .iter()
            .map(|&d| make_dilated_res_block(&mut rng, header.mel_ch, 5, d))
            .collect();
        let mel_out = make_conv1d(&mut rng, header.mel_ch, header.n_mels, 1, 1, 0, 1, 0.02);

        let mel_mean = (0..header.n_mels)
            .map(|m| -5.0 - 0.05 * (m as f32))
            .collect();
        let mel_std = vec![2.5f32; header.n_mels];

        VoxFlowModel {
            header,
            singer_emb,
            phoneme_emb,
            dur_c1,
            dur_c2,
            dur_out,
            cond_proj,
            pros_in,
            pros_blocks,
            pros_out,
            mel_in,
            mel_blocks,
            mel_out,
            mel_mean,
            mel_std,
        }
    }

    fn build_synthetic_voxnsf01(seed: u64) -> VoxNsfModel {
        let mut rng = Rng::new(seed);
        let header = VoxNsfHeader::default();

        let mut sine_merge_weight = vec![0.25f32; header.n_harmonics + 1];
        sine_merge_weight[header.n_harmonics] = 0.50;
        let sine_merge_bias = 0.0f32;

        let conv_pre = make_conv1d(&mut rng, header.n_mels, header.ch_init, 7, 1, 3, 1, 0.01);

        let mut stages = Vec::with_capacity(4);
        for i in 0..4 {
            let c_in = header.ch_init >> i;
            let c_out = (header.ch_init >> 1) >> i;
            let u_r = header.upsample_rates[i];
            let u_k = header.upsample_kernels[i];
            let u_pad = (u_k - u_r + 1) / 2;
            let u_opad = (u_k - u_r) % 2;
            let up = make_conv_t1d(&mut rng, c_in, c_out, u_k, u_r, u_pad, u_opad, 0.01);

            let s_stride: usize = header.upsample_rates[i + 1..].iter().product();
            let s_k = if s_stride == 1 { 1 } else { 2 * s_stride };
            let s_pad = (s_k - s_stride + 1) / 2;
            let noise_conv = make_conv1d(&mut rng, 1, c_out, s_k, s_stride, s_pad, 1, 0.01);

            let make_mrf = |rng: &mut Rng, k: usize| -> MrfResBlock {
                let mut convs1 = Vec::new();
                let mut convs2 = Vec::new();
                let pad2 = (k - 1) / 2;
                for &d in &header.mrf_dilations {
                    let pad1 = (k - 1) * d / 2;
                    convs1.push(make_conv1d(rng, c_out, c_out, k, 1, pad1, d, 0.01));
                    convs2.push(make_conv1d(rng, c_out, c_out, k, 1, pad2, 1, 0.01));
                }
                MrfResBlock { convs1, convs2 }
            };

            let mrf0 = make_mrf(&mut rng, header.mrf_kernels[0]);
            let mrf1 = make_mrf(&mut rng, header.mrf_kernels[1]);
            stages.push(UpsampleStage {
                up,
                noise_conv,
                mrfs: [mrf0, mrf1],
            });
        }

        let conv_post = make_conv1d(&mut rng, header.ch_init >> 4, 1, 7, 1, 3, 1, 0.01);

        VoxNsfModel {
            header,
            sine_merge_weight,
            sine_merge_bias,
            conv_pre,
            stages,
            conv_post,
        }
    }

    #[test]
    fn test_f16_roundtrip_normal_subnormal_zero() {
        // Signed zeros
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f32_to_f16(0.0f32), 0x0000);
        assert_eq!(f32_to_f16(-0.0f32), 0x8000);

        // Exact IEEE-754 half constants
        assert_eq!(f16_to_f32(0x3C00), 1.0f32);
        assert_eq!(f16_to_f32(0xBC00), -1.0f32);
        assert_eq!(f16_to_f32(0x3E00), 1.5f32);
        assert_eq!(f16_to_f32(0x7BFF), 65504.0f32); // max normal
        assert_eq!(f16_to_f32(0x0400), 2.0f32.powi(-14)); // min positive normal
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24)); // min positive subnormal
        assert_eq!(f16_to_f32(0x03FF), 1023.0 * 2.0f32.powi(-24)); // max subnormal
        assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00).is_sign_positive());
        assert!(f16_to_f32(0xFC00).is_infinite() && f16_to_f32(0xFC00).is_sign_negative());
        assert!(f16_to_f32(0x7E00).is_nan());

        // Exhaustive bit-exact roundtrip across all 65,536 possible f16 bit patterns!
        for bits in 0u16..=u16::MAX {
            let f = f16_to_f32(bits);
            let back = f32_to_f16(f);
            if f.is_nan() {
                assert!(
                    f16_to_f32(back).is_nan(),
                    "NaN roundtrip failed for 0x{:04X}",
                    bits
                );
            } else {
                assert_eq!(
                    back, bits,
                    "f16 -> f32 -> f16 mismatch at 0x{:04X}: f={}, back=0x{:04X}",
                    bits, f, back
                );
            }
        }

        // Round-to-nearest-even sanity check on f32 -> f16
        assert_eq!(f32_to_f16(1.0 + 2.0f32.powi(-11)), 0x3C00); // tie -> even (0x3C00)
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2.0f32.powi(-11)), 0x3C02); // tie -> even (0x3C02)
        assert_eq!(f32_to_f16(100_000.0), 0x7C00); // overflow -> +Inf
        assert_eq!(f32_to_f16(-100_000.0), 0xFC00); // overflow -> -Inf
        assert_eq!(f32_to_f16(1e-20), 0x0000); // underflow -> +0
    }

    #[test]
    fn test_voxflow1_binary_roundtrip_and_euler_ode_math() {
        let model = build_synthetic_voxflow1(101);
        let bytes = model.to_bytes();
        assert_eq!(&bytes[0..8], b"VOXFLOW1");
        assert!(bytes.len() > VOXFLOW1_HEADER_BYTES);

        // Exact header + sequential weight binary roundtrip
        let loaded = VoxFlowModel::from_bytes(&bytes).expect("VOXFLOW1 roundtrip parse failed");
        assert_eq!(loaded.header, model.header);
        assert_eq!(loaded.singer_emb, model.singer_emb);
        assert_eq!(loaded.phoneme_emb, model.phoneme_emb);
        assert_eq!(loaded.mel_mean, model.mel_mean);
        assert_eq!(loaded.mel_std, model.mel_std);
        assert_eq!(loaded.to_bytes(), bytes);

        // Verify sinusoidal time embedding at t = 0 and t = 0.25
        let te0 = sinusoidal_time_embedding(0.0);
        assert!((te0[0] - 0.0).abs() < 1e-6 && (te0[1] - 1.0).abs() < 1e-6);
        let te25 = sinusoidal_time_embedding(0.25);
        assert!((te25[0] - (std::f32::consts::FRAC_PI_4).sin()).abs() < 1e-6);
        assert!((te25[1] - (std::f32::consts::FRAC_PI_4).cos()).abs() < 1e-6);
        assert!((te25[2] - 1.0).abs() < 1e-6); // sin(2 * pi * 0.25) = sin(pi/2) = 1.0

        // Run deterministic inference twice with same seed -> bit-identical output
        let score = align_lyrics_and_midi("she shines in the night", "60,62,64,65,67", 120.0)
            .expect("score alignment failed");
        let p1 = FlowParams {
            singer_id: 0,
            seed: 42,
            breath: 0.25,
            tension: 0.1,
            ..FlowParams::default()
        };
        let out_a = loaded.infer_score(&score, &p1).expect("infer A failed");
        let out_b = loaded.infer_score(&score, &p1).expect("infer B failed");

        assert!(out_a.n_frames > 20);
        assert_eq!(out_a.mel.len(), 80 * out_a.n_frames);
        assert_eq!(out_a.f0_hz.len(), out_a.n_frames);
        assert_eq!(out_a.prosody.len(), 3 * out_a.n_frames);
        assert!(out_a.mel.iter().all(|v| v.is_finite()));
        assert!(out_a.f0_hz.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(out_a.dur_scales.iter().all(|&s| (0.44..=2.25).contains(&s)));
        assert_eq!(out_a.mel, out_b.mel);
        assert_eq!(out_a.f0_hz, out_b.f0_hz);
        assert_eq!(out_a.prosody, out_b.prosody);

        // Two distinct seeds must produce distinct double-track prosody & mel contours!
        let p2 = FlowParams {
            seed: 9999,
            ..p1
        };
        let out_c = loaded.infer_score(&score, &p2).expect("infer C failed");
        assert_eq!(out_c.n_frames, out_a.n_frames);
        let pros_diff: f32 = out_a
            .prosody
            .iter()
            .zip(out_c.prosody.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / (out_a.prosody.len() as f32);
        let mel_diff: f32 = out_a
            .mel
            .iter()
            .zip(out_c.mel.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / (out_a.mel.len() as f32);
        assert!(
            pros_diff > 1e-3,
            "distinct seeds must produce distinct prosody contours (diff={})",
            pros_diff
        );
        assert!(
            mel_diff > 1e-3,
            "distinct seeds must produce distinct mel contours (diff={})",
            mel_diff
        );
    }

    #[test]
    fn test_voxnsf01_binary_roundtrip_and_conv_transpose_mrf_math() {
        let model = build_synthetic_voxnsf01(202);
        let bytes = model.to_bytes();
        assert_eq!(&bytes[0..8], b"VOXNSF01");
        assert!(bytes.len() > VOXNSF01_HEADER_BYTES);

        // Exact 80-byte header + sequential layer roundtrip
        let loaded = VoxNsfModel::from_bytes(&bytes).expect("VOXNSF01 roundtrip parse failed");
        assert_eq!(loaded.header, model.header);
        assert_eq!(loaded.sine_merge_weight, model.sine_merge_weight);
        assert_eq!(loaded.sine_merge_bias, model.sine_merge_bias);
        assert_eq!(loaded.to_bytes(), bytes);

        // Test SineGen + ConvTranspose1d + MRF full vocode on T = 12 frames -> exact 12 * 240 = 2880 samples
        let n_frames = 12usize;
        let mut mel = vec![-4.0f32; 80 * n_frames];
        for m in 0..80 {
            for t in 0..n_frames {
                mel[m * n_frames + t] = -5.0 + 0.05 * (m as f32) + 0.1 * (t as f32).sin();
            }
        }
        // Mix of unvoiced (0.0) and voiced (261.63 Hz C4) frames
        let f0_hz: Vec<f32> = (0..n_frames)
            .map(|t| if t < 3 || t >= 10 { 0.0 } else { 261.63 })
            .collect();

        let src = loaded.generate_source(&f0_hz, 77);
        assert_eq!(src.len(), n_frames * 240);
        assert!(src.iter().all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s)));
        // Unvoiced region must have non-zero noise energy from the 9th channel
        let unv_rms: f32 =
            (src[0..480].iter().map(|s| s * s).sum::<f32>() / 480.0).sqrt();
        assert!(unv_rms > 1e-3, "unvoiced source must carry noise energy");

        let wav = loaded.vocode(&mel, &f0_hz, 77).expect("vocode failed");
        assert_eq!(wav.len(), n_frames * 240);
        assert!(wav.iter().all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s)));

        // Deterministic with identical seed
        let wav2 = loaded.vocode(&mel, &f0_hz, 77).expect("vocode 2 failed");
        assert_eq!(wav, wav2);
    }

    #[test]
    fn test_g2p_42_phonemes_sibilants_affricates_and_schwa() {
        // Verify exact 42-phoneme inventory
        assert_eq!(PHONEMES.len(), 42);
        assert_eq!(PHONEMES[0], "sil");
        assert_eq!(PHONEMES[1], "br");
        assert_eq!(PHONEMES[41], "zh");
        for (i, &p) in PHONEMES.iter().enumerate() {
            assert_eq!(phoneme_to_id(p), Some(i));
        }

        // Verify sibilants (s, sh, z, zh), affricates (ch, jh), dentals (th, dh)
        assert!(word_to_phonemes("she").contains(&"sh"));
        assert!(word_to_phonemes("sea").contains(&"s"));
        assert!(word_to_phonemes("sells").contains(&"s") && word_to_phonemes("sells").contains(&"z"));
        assert!(word_to_phonemes("measure").contains(&"zh"));
        assert!(word_to_phonemes("church").contains(&"ch"));
        assert!(word_to_phonemes("judge").contains(&"jh"));
        assert!(word_to_phonemes("think").contains(&"th"));
        assert!(word_to_phonemes("breathe").contains(&"dh"));

        // Verify rule fallback for OOV words with sibilants/affricates/dentals
        let oov_ch = word_to_phonemes("scratching");
        assert!(oov_ch.contains(&"ch") && oov_ch.contains(&"ng"));
        let oov_sh = word_to_phonemes("shimmering");
        assert!(oov_sh.contains(&"sh"));
        let oov_th = word_to_phonemes("thimble");
        assert!(oov_th.contains(&"th"));

        // Verify automatic unstressed function-word schwa (`ax`) reduction
        for func_word in &["to", "the", "and", "for", "of", "in", "a"] {
            let phs = word_to_phonemes(func_word);
            assert!(
                phs.contains(&"ax"),
                "function word '{}' should reduce to schwa `ax`, got {:?}",
                func_word,
                phs
            );
        }

        // Verify phrase-initial breath (`br`) and valid 42-phoneme output on full phrase
        let phrase = lyrics_to_phonemes("She sells sea shells to the church and thinks of joy");
        assert_eq!(phrase.first(), Some(&"br"));
        assert!(phrase.contains(&"sh"));
        assert!(phrase.contains(&"s"));
        assert!(phrase.contains(&"ch"));
        assert!(phrase.contains(&"th"));
        assert!(phrase.contains(&"ax"));
        for &p in &phrase {
            assert!(
                phoneme_to_id(p).is_some(),
                "phoneme '{}' not in 42-phoneme table",
                p
            );
        }
    }

    #[test]
    fn test_fft_and_stft_istft_exact_identity() {
        // 1. 1024-pt rfft -> irfft identity (< 1e-6) on multi-sine + noise
        let n_fft = 1024usize;
        let mut rng = Rng::new(777);
        let x_frame: Vec<f32> = (0..n_fft)
            .map(|n| {
                let t = (n as f32) / 48_000.0;
                0.4 * (std::f32::consts::TAU * 261.63 * t).sin()
                    + 0.25 * (std::f32::consts::TAU * 1320.0 * t).cos()
                    + 0.1 * (std::f32::consts::TAU * 7500.0 * t).sin()
                    + 0.05 * rng.randn()
            })
            .collect();

        let (spec_re, spec_im) = rfft(&x_frame);
        assert_eq!(spec_re.len(), n_fft / 2 + 1);
        assert_eq!(spec_im.len(), n_fft / 2 + 1);
        let x_rec = irfft(&spec_re, &spec_im, n_fft);
        assert_eq!(x_rec.len(), n_fft);
        let max_fft_err = x_frame
            .iter()
            .zip(x_rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_fft_err < 1e-6,
            "1024-pt rfft/irfft max_abs_err = {} (expected < 1e-6)",
            max_fft_err
        );

        // 2. Full STFT -> iSTFT OLA identity on 48 kHz multi-sine + noise (T=16, hop=240, L=3840)
        let t_frames = 16usize;
        let hop = 240usize;
        let n_samples = t_frames * hop;
        assert_eq!(n_samples, 3840);
        let wav_in: Vec<f32> = (0..n_samples)
            .map(|n| {
                let t = (n as f32) / 48_000.0;
                0.35 * (std::f32::consts::TAU * 220.0 * t).sin()
                    + 0.20 * (std::f32::consts::TAU * 660.0 * t).sin()
                    + 0.15 * (std::f32::consts::TAU * 3520.0 * t).cos()
                    + 0.08 * rng.randn()
            })
            .collect();

        let (stft_re, stft_im) = stft_reflect(&wav_in, n_fft, hop);
        assert_eq!(stft_re.len(), (n_fft / 2 + 1) * t_frames);
        let wav_out = istft_ola(&stft_re, &stft_im, n_fft, hop, t_frames);
        assert_eq!(wav_out.len(), n_samples);
        let max_stft_err = wav_in
            .iter()
            .zip(wav_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_stft_err < 1e-5,
            "STFT->iSTFT OLA max_abs_diff = {} (expected < 1e-5)",
            max_stft_err
        );
    }

    fn make_linear(rng: &mut Rng, in_f: usize, out_f: usize, scale: f32) -> Linear {
        let weight = (0..out_f * in_f)
            .map(|_| f16_to_f32(f32_to_f16(rng.randn() * scale)))
            .collect();
        let bias = (0..out_f).map(|_| rng.randn() * (scale * 0.5)).collect();
        Linear {
            in_features: in_f,
            out_features: out_f,
            weight,
            bias,
        }
    }

    fn make_dwconv1d(rng: &mut Rng, ch: usize, k: usize, scale: f32) -> DepthwiseConv1d {
        let weight = (0..ch * k)
            .map(|_| f16_to_f32(f32_to_f16(rng.randn() * scale)))
            .collect();
        let bias = (0..ch).map(|_| rng.randn() * (scale * 0.5)).collect();
        DepthwiseConv1d {
            channels: ch,
            kernel_size: k,
            padding: k / 2,
            weight,
            bias,
        }
    }

    fn build_synthetic_voxvoc01(seed: u64) -> VoxVocosModel {
        let mut rng = Rng::new(seed);
        let n_mels = 80usize;
        let dim = 16usize;
        let hidden_dim = 32usize;
        let n_blocks = 2usize;
        let dw_kernel = 7usize;
        let embed_kernel = 7usize;
        let n_fft = 64usize;
        let hop_length = 16usize;
        let n_bins = n_fft / 2 + 1;
        let header = VoxVocosHeader {
            n_mels,
            dim,
            hidden_dim,
            n_blocks,
            dw_kernel,
            embed_kernel,
            n_fft,
            hop_length,
            sample_rate: 48_000,
            n_harmonics: 16,
            in_channels: n_mels + 2,
            head_out_dim: 4 * n_bins,
            flags: 0,
            reserved: 0,
        };

        let mel_mean: Vec<f32> = (0..n_mels).map(|m| -5.0 - 0.03 * (m as f32)).collect();
        let mel_std = vec![2.0f32; n_mels];

        let embed_conv = make_conv1d(
            &mut rng,
            header.in_channels,
            dim,
            embed_kernel,
            1,
            embed_kernel / 2,
            1,
            0.05,
        );
        let embed_norm = LayerNorm {
            channels: dim,
            eps: VOCOS_LN_EPS,
            weight: vec![1.0; dim],
            bias: vec![0.0; dim],
        };

        let mut blocks = Vec::with_capacity(n_blocks);
        for _ in 0..n_blocks {
            blocks.push(ConvNeXtBlock {
                dwconv: make_dwconv1d(&mut rng, dim, dw_kernel, 0.05),
                norm: LayerNorm {
                    channels: dim,
                    eps: VOCOS_LN_EPS,
                    weight: vec![1.0; dim],
                    bias: vec![0.0; dim],
                },
                pwconv1: make_linear(&mut rng, dim, hidden_dim, 0.05),
                pwconv2: make_linear(&mut rng, hidden_dim, dim, 0.05),
                gamma: vec![0.1; dim],
            });
        }

        let final_norm = LayerNorm {
            channels: dim,
            eps: VOCOS_LN_EPS,
            weight: vec![1.0; dim],
            bias: vec![0.0; dim],
        };
        let mut head = make_linear(&mut rng, dim, header.head_out_dim, 0.05);
        // Set realistic log_mag bias so reconstructed waveform has clear non-zero amplitude
        for k in 0..n_bins {
            head.bias[k] = -1.5;
        }

        VoxVocosModel {
            header,
            mel_mean,
            mel_std,
            embed_conv,
            embed_norm,
            blocks,
            final_norm,
            head,
        }
    }

    #[test]
    fn test_voxvoc01_binary_roundtrip_and_forward_pass() {
        let model = build_synthetic_voxvoc01(303);
        let bytes = model.to_bytes();
        assert_eq!(&bytes[0..8], b"VOXVOC01");
        assert!(bytes.len() > VOXVOC01_HEADER_BYTES);

        // Exact 64-byte header + sequential weight binary roundtrip
        let loaded = VoxVocosModel::from_bytes(&bytes).expect("VOXVOC01 roundtrip parse failed");
        assert_eq!(loaded.header, model.header);
        assert_eq!(loaded.mel_mean, model.mel_mean);
        assert_eq!(loaded.mel_std, model.mel_std);
        assert_eq!(loaded.blocks.len(), model.blocks.len());
        assert_eq!(loaded.to_bytes(), bytes);

        // Vocode voiced + unvoiced frames
        let n_frames = 14usize;
        let hop = loaded.header.hop_length;
        let mut mel = vec![0.0f32; loaded.header.n_mels * n_frames];
        for m in 0..loaded.header.n_mels {
            for t in 0..n_frames {
                mel[m * n_frames + t] = -5.0 + 0.04 * (m as f32) + 0.2 * (t as f32).cos();
            }
        }
        let f0_hz: Vec<f32> = (0..n_frames)
            .map(|t| {
                if t < 4 || t >= 11 {
                    0.0
                } else {
                    261.63 + 10.0 * (t as f32)
                }
            })
            .collect();

        let wav_a = loaded.vocode(&mel, &f0_hz, 42).expect("vocode A failed");
        let wav_b = loaded.vocode(&mel, &f0_hz, 42).expect("vocode B failed");
        assert_eq!(wav_a.len(), n_frames * hop);
        assert!(wav_a
            .iter()
            .all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s)));
        let rms: f32 =
            (wav_a.iter().map(|s| s * s).sum::<f32>() / (wav_a.len() as f32)).sqrt();
        assert!(rms > 1e-4, "VOXVOC01 output must be non-zero (rms={})", rms);

        // Exact byte-for-byte determinism with fixed seed
        assert_eq!(wav_a, wav_b);

        // Explicit noise override parity check
        let mut rng = Rng::new(42);
        let noise_exact: Vec<f32> = (0..n_frames * hop).map(|_| rng.randn()).collect();
        let wav_override = loaded
            .vocode_with_noise(&mel, &f0_hz, Some(&noise_exact), 9999)
            .expect("vocode_with_noise failed");
        assert_eq!(wav_a, wav_override);
    }

    fn make_ln(ch: usize, eps: f32) -> LayerNorm {
        LayerNorm {
            channels: ch,
            eps,
            weight: vec![1.0; ch],
            bias: vec![0.0; ch],
        }
    }

    fn build_synthetic_voxflow2(seed: u64) -> VoxFlow2Model {
        let mut rng = Rng::new(seed);
        let header = VoxFlow2Header {
            n_singers: 22,
            n_phonemes: 42,
            singer_dim: 8,
            ph_dim: 8,
            d_model: 16,
            n_heads: 2,
            ff_dim: 32,
            conv_k: 5,
            n_layers: 2,
            ref_ch: 16,
            ref_blocks: 4,
            n_mels: 8,
            sample_rate: 48_000,
            hop_length: 240,
        };
        header.validate().expect("synthetic VOXFLOW2 header invalid");

        let mel_mean: Vec<f32> = (0..header.n_mels)
            .map(|m| -5.0 - 0.1 * (m as f32))
            .collect();
        let mel_std = vec![2.0f32; header.n_mels];

        let singer_emb: Vec<f32> = (0..header.n_singers * header.singer_dim)
            .map(|_| f16_to_f32(f32_to_f16(rng.randn() * 0.05)))
            .collect();
        let phoneme_emb: Vec<f32> = (0..header.n_phonemes * header.ph_dim)
            .map(|_| f16_to_f32(f32_to_f16(rng.randn() * 0.05)))
            .collect();

        let dur_in = make_conv1d(&mut rng, header.dur_in_dim(), FLOW2_DUR_CH, 3, 1, 1, 1, 0.02);
        let dur_blocks: Vec<DilatedResBlock> = (0..FLOW2_DUR_BLOCKS)
            .map(|_| make_dilated_res_block(&mut rng, FLOW2_DUR_CH, 3, 1))
            .collect();
        let dur_out = make_conv1d(&mut rng, FLOW2_DUR_CH, 1, 1, 1, 0, 1, 0.01);

        let in_proj = make_linear(&mut rng, header.cond_in_dim(), header.d_model, 0.05);
        let in_norm = make_ln(header.d_model, FLOW2_LN_EPS);

        let mut layers = Vec::with_capacity(header.n_layers);
        for _ in 0..header.n_layers {
            layers.push(ConformerBlock {
                attn_norm: make_ln(header.d_model, FLOW2_LN_EPS),
                qkv_proj: make_linear(&mut rng, header.d_model, 3 * header.d_model, 0.05),
                out_proj: make_linear(&mut rng, header.d_model, header.d_model, 0.05),
                conv_norm: make_ln(header.d_model, FLOW2_LN_EPS),
                conv_pw1: make_linear(&mut rng, header.d_model, 2 * header.d_model, 0.05),
                conv_dw: make_dwconv1d(&mut rng, header.d_model, header.conv_k, 0.05),
                conv_ln: make_ln(header.d_model, FLOW2_LN_EPS),
                conv_pw2: make_linear(&mut rng, header.d_model, header.d_model, 0.05),
                ffn_norm: make_ln(header.d_model, FLOW2_LN_EPS),
                ffn_w1: make_linear(&mut rng, header.d_model, header.ff_dim, 0.05),
                ffn_w2: make_linear(&mut rng, header.ff_dim, header.d_model, 0.05),
            });
        }
        let enc_norm = make_ln(header.d_model, FLOW2_LN_EPS);

        let mut pros_head = make_linear(&mut rng, header.d_model, PROS_DIM, 0.05);
        pros_head.bias[2] = 0.8; // keep voiced frames active
        let base_mel_head = make_linear(&mut rng, header.d_model + PROS_DIM, header.n_mels, 0.05);

        let ref_in = make_conv1d(&mut rng, header.ref_in_dim(), header.ref_ch, 1, 1, 0, 1, 0.03);
        let ref_blocks: Vec<DilatedResBlock> = FLOW2_REF_DILATIONS
            .iter()
            .map(|&d| make_dilated_res_block(&mut rng, header.ref_ch, 5, d))
            .collect();
        let ref_out = make_conv1d(&mut rng, header.ref_ch, header.n_mels, 1, 1, 0, 1, 0.03);

        VoxFlow2Model {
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
        }
    }

    #[test]
    fn test_voxflow2_binary_roundtrip_rope_conformer_and_rk2() {
        let model = build_synthetic_voxflow2(404);
        let bytes = model.to_bytes();
        assert_eq!(&bytes[0..8], b"VOXFLOW2");
        assert!(bytes.len() > VOXFLOW2_HEADER_BYTES);

        // Exact 64-byte header + sequential weights roundtrip
        let loaded = VoxFlow2Model::from_bytes(&bytes).expect("VOXFLOW2 roundtrip parse failed");
        assert_eq!(loaded.header, model.header);
        assert_eq!(loaded.mel_mean, model.mel_mean);
        assert_eq!(loaded.mel_std, model.mel_std);
        assert_eq!(loaded.singer_emb, model.singer_emb);
        assert_eq!(loaded.phoneme_emb, model.phoneme_emb);
        assert_eq!(loaded.layers.len(), model.header.n_layers);
        assert_eq!(loaded.ref_blocks.len(), 4);
        assert_eq!(loaded.to_bytes(), bytes);

        // Score inference with refine_steps = 4 (RK2) and refine_steps = 0 (deterministic base_mel)
        let score = parse_phonemes_score("sh ow 63 0.24; m iy 59 0.22")
            .expect("parse_phonemes_score failed");
        let p4 = Flow2Params {
            singer_id: 20,
            singer_blend: Vec::new(),
            seed: 42,
            breath: 0.15,
            tension: 0.1,
            clean_studio: 1.0,
            refine_steps: 4,
            refine_sigma: 0.20,
            use_duration_net: true,
        };
        let out_a = loaded.infer_score(&score, &p4).expect("infer_score A failed");
        let out_b = loaded.infer_score(&score, &p4).expect("infer_score B failed");

        assert!(out_a.n_frames > 10);
        assert_eq!(out_a.mel.len(), loaded.header.n_mels * out_a.n_frames);
        assert_eq!(out_a.f0_hz.len(), out_a.n_frames);
        assert_eq!(out_a.prosody.len(), 3 * out_a.n_frames);
        assert!(out_a.mel.iter().all(|v| v.is_finite()));
        assert!(out_a.prosody.iter().all(|v| v.is_finite()));
        assert!(out_a.f0_hz.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(out_a.dur_scales.iter().all(|&s| (0.44..=2.25).contains(&s)));
        assert_eq!(out_a.mel, out_b.mel);
        assert_eq!(out_a.prosody, out_b.prosody);
        assert_eq!(out_a.f0_hz, out_b.f0_hz);

        // Distinct seed produces distinct RK2 refined mel while prosody stays identical (encoder deterministic)
        let p4_seed2 = Flow2Params { seed: 9999, ..p4.clone() };
        let out_c = loaded
            .infer_score(&score, &p4_seed2)
            .expect("infer_score C failed");
        assert_eq!(out_a.prosody, out_c.prosody);
        let mel_diff: f32 = out_a
            .mel
            .iter()
            .zip(out_c.mel.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / (out_a.mel.len() as f32);
        assert!(
            mel_diff > 1e-4,
            "distinct seeds should produce distinct RK2 mel refinement (diff={})",
            mel_diff
        );

        // refine_steps = 0 skips refiner and is seed-invariant
        let p0_a = Flow2Params { refine_steps: 0, seed: 1, ..p4.clone() };
        let p0_b = Flow2Params { refine_steps: 0, seed: 777, ..p4 };
        let out_0a = loaded.infer_score(&score, &p0_a).expect("infer_score 0a failed");
        let out_0b = loaded.infer_score(&score, &p0_b).expect("infer_score 0b failed");
        assert!(out_0a.mel.iter().all(|v| v.is_finite()));
        assert_eq!(out_0a.mel, out_0b.mel);
        assert_eq!(out_0a.prosody, out_0b.prosody);

        // Direct infer_frame_feats test (both refine_steps=4 with explicit x0 and refine_steps=0)
        let t_frames = 12usize;
        let cond_dim = loaded.header.cond_in_dim();
        let mut rng = Rng::new(505);
        let frame_feats: Vec<f32> = (0..t_frames * cond_dim).map(|_| rng.randn() * 0.25).collect();
        let score_f0_hz = vec![261.63f32; t_frames];
        let x0: Vec<f32> = (0..loaded.header.n_mels * t_frames)
            .map(|_| rng.randn() * 0.20)
            .collect();

        let ff_rk2_a = loaded
            .infer_frame_feats(&frame_feats, &score_f0_hz, t_frames, 42, 4, 0.20, Some(&x0))
            .expect("infer_frame_feats rk2 A failed");
        let ff_rk2_b = loaded
            .infer_frame_feats(&frame_feats, &score_f0_hz, t_frames, 999, 4, 0.20, Some(&x0))
            .expect("infer_frame_feats rk2 B failed");
        assert_eq!(ff_rk2_a.mel, ff_rk2_b.mel);
        assert_eq!(ff_rk2_a.prosody, ff_rk2_b.prosody);
        assert!(ff_rk2_a.mel.iter().all(|v| v.is_finite()));

        let ff_base = loaded
            .infer_frame_feats(&frame_feats, &score_f0_hz, t_frames, 42, 0, 0.20, Some(&x0))
            .expect("infer_frame_feats base failed");
        assert!(ff_base.mel.iter().all(|v| v.is_finite()));
        assert_eq!(ff_base.prosody, ff_rk2_a.prosody);
        let rk2_delta: f32 = ff_rk2_a
            .mel
            .iter()
            .zip(ff_base.mel.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / (ff_base.mel.len() as f32);
        assert!(rk2_delta > 1e-4, "RK2 refiner must refine base_mel (delta={})", rk2_delta);
    }

    #[test]
    fn test_phonemes_score_parser() {
        let spec = "sh ow 63 0.46; m iy 59 0.32; dh ah 61 0.53; s iy 62 0.86";
        let score = parse_phonemes_score(spec).expect("parse_phonemes_score failed");
        assert_eq!(score.len(), 8);

        let expected_phs = ["sh", "ow", "m", "iy", "dh", "ah", "s", "iy"];
        let expected_midis = [63.0f32, 63.0, 59.0, 59.0, 61.0, 61.0, 62.0, 62.0];
        // Vowels start on the beat: later consonants borrow from the vowel before them. The first
        // one has nothing before it and stays inside its note.
        let expected_durs = [0.093f32, 0.287, 0.08, 0.26, 0.06, 0.375, 0.155, 0.86];

        for i in 0..8 {
            assert_eq!(
                score[i].ph_id,
                phoneme_to_id(expected_phs[i]).unwrap(),
                "phoneme mismatch at index {}",
                i
            );
            assert!((score[i].midi - expected_midis[i]).abs() < 1e-6);
            assert!(
                (score[i].base_dur_s - expected_durs[i]).abs() < 1e-5,
                "dur mismatch at {}: got {}, expected {}",
                i,
                score[i].base_dur_s,
                expected_durs[i]
            );
        }
        assert!(score[7].is_phrase_end);
        assert!(!score[0].is_phrase_end);

        let total_dur: f32 = score.iter().map(|s| s.base_dur_s).sum();
        assert!((total_dur - (0.46 + 0.32 + 0.53 + 0.86)).abs() < 1e-5);

        // Also test newline-separated with rest + play-note builder
        let multiline = "sh ow 63 0.46\nsil 0 0.20\ns iy 62 0.86";
        let score2 = parse_phonemes_score(multiline).expect("multiline parse failed");
        assert_eq!(score2.len(), 5);
        assert_eq!(score2[2].ph_id, 0);
        assert_eq!(score2[2].midi, 0.0);
        assert!(score2[1].is_phrase_end);

        let note = build_play_note_score("sh aa", 60.0, 1.2).expect("build_play_note_score failed");
        assert_eq!(note.len(), 4); // sil, sh, aa, sil
        assert_eq!(note[0].ph_id, 0);
        assert_eq!(note[1].ph_id, phoneme_to_id("sh").unwrap());
        assert!((note[1].base_dur_s - 0.08).abs() < 1e-5);
        assert_eq!(note[2].ph_id, phoneme_to_id("aa").unwrap());
        assert!((note[2].base_dur_s - 1.12).abs() < 1e-5);
        assert_eq!(note[3].ph_id, 0);
    }
}
