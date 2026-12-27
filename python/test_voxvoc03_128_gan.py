#!/usr/bin/env python3
"""Comprehensive verification suite for Studio-Glass VOXVOC03-128-GAN + Rust parity.

Run:
  uv run --with numpy --with torch --with scipy --with soundfile \
    python3 /Users/xmacbookm5/Projects/ursula/python/test_voxvoc03_128_gan.py
"""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
URSULA_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mel_128 import (  # noqa: E402
    FMAX,
    FMIN,
    HF_MEL_START_BIN,
    HOP_LENGTH,
    LOG_CLAMP_MIN,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    STFT_PAD,
    MelSpectrogram48k128,
    extract_mel_128,
)
from train_voxvoc03_128_gan import (  # noqa: E402
    DEFAULT_FLAGS,
    EXPECTED_VOXVOC03_BYTES,
    FLAG_CARRIER_COVERAGE_MASK,
    FLAG_LF_CARRIER,
    FLAG_MICRO_JITTER,
    FLAG_NOISE_RESIDUAL_WEIGHT,
    FLAG_PHASE_MOD_NOISE,
    FLAGS_V3_STUDIO_GLASS,
    NOISE_SOFT_CLIP_SIGMA,
    VOCOS3_DIM,
    VOCOS3_HIDDEN_DIM,
    VOCOS3_IN_CH,
    VOCOS3_N_BLOCKS,
    VOCOS3_N_FFT,
    VOCOS3_N_HARMONICS,
    VOCOS3_N_MELS,
    VOCOS3_OUT_CH,
    VOXVOC02_MAGIC,
    AntiWrappingPhaseLoss,
    CombinedDiscriminatorV3,
    InterHarmonicVoidLoss,
    PhaseAwareMRSTFTLoss,
    SoftPiriformBalanceLoss,
    Vocos48kV3,
    WavClipRecord,
    _apply_nyquist_mask_wav,
    _find_oof_mel_npy,
    adversarial_d_loss,
    adversarial_g_loss,
    anti_wrapping_fn,
    apply_micro_jitter_f0_torch,
    build_arg_parser,
    build_harmonic_weights,
    compute_expected_voxvoc_bytes,
    compute_masked_mel_losses,
    compute_valid_max_hz,
    discover_pure_synthv_wav_dirs,
    export_voxvoc02_bin,
    feature_matching_loss,
    gci_burst_envelope_from_phase01_torch,
    load_voxvoc02_bin,
    load_voxvoc03_items,
    micro_jitter_cents_f32,
    parse_low_band_dir_tokens_arg,
    parse_wav_dirs_arg,
    run_voxvoc03_train_step,
    sample_voxvoc03_batch,
    soft_clip_noise_torch,
    train_voxvoc03_128_gan,
    verify_voxvoc02_roundtrip,
)

RUST_URSULA_BIN = URSULA_ROOT / "crates" / "ursula-engine" / "target" / "release" / "ursula"


def _preferred_test_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _make_synthetic_singing_wav(duration_s: float = 0.85, f0_hz: float = 261.63, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * SAMPLE_RATE))
    n = (n // HOP_LENGTH) * HOP_LENGTH
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    # Vibrato + 12 harmonics + gentle studio breath air
    f0_inst = f0_hz * (1.0 + 0.012 * np.sin(2.0 * np.pi * 5.2 * t))
    phi = 2.0 * np.pi * np.cumsum(f0_inst / float(SAMPLE_RATE))
    wav = np.zeros(n, dtype=np.float64)
    for h in range(1, 16):
        wav += (0.45 / (h ** 1.15)) * np.sin(h * phi)
    wav += 0.015 * rng.standard_normal(n)
    # Add short unvoiced breath tail so both voiced & unvoiced paths are exercised
    tail = n // 6
    if tail > 0:
        wav[-tail:] = 0.03 * rng.standard_normal(tail)
    peak = np.max(np.abs(wav))
    if peak > 0.85:
        wav *= 0.85 / peak
    return wav.astype(np.float32)


class TestVoxVoc03128GAN(unittest.TestCase):
    def test_01_mel_128_contract(self) -> None:
        self.assertEqual(SAMPLE_RATE, 48000)
        self.assertEqual(N_FFT, 2048)
        self.assertEqual(HOP_LENGTH, 240)
        self.assertEqual(N_MELS, 128)
        self.assertEqual(STFT_PAD, 904)
        self.assertEqual(FMIN, 40.0)
        self.assertEqual(FMAX, 20000.0)
        self.assertTrue(60 <= HF_MEL_START_BIN <= 80)

        T = 200  # 1.0 s = 48,000 samples
        t = np.arange(T * HOP_LENGTH, dtype=np.float32) / float(SAMPLE_RATE)
        sine_440 = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        sine_12k = (0.5 * np.sin(2.0 * np.pi * 12000.0 * t)).astype(np.float32)

        mel_440 = extract_mel_128(sine_440)
        mel_12k = extract_mel_128(sine_12k)
        self.assertEqual(mel_440.shape, (128, T))
        self.assertEqual(mel_12k.shape, (128, T))
        self.assertTrue(np.all(np.isfinite(mel_440)))
        self.assertTrue(np.all(np.isfinite(mel_12k)))
        self.assertGreaterEqual(float(mel_440.min()), math.log(LOG_CLAMP_MIN) - 1e-5)

        peak_440 = int(np.argmax(mel_440[:, T // 2]))
        peak_12k = int(np.argmax(mel_12k[:, T // 2]))
        self.assertGreater(peak_12k, peak_440 + 70)
        self.assertGreater(peak_12k, 100)  # 12 kHz sits high in the 40..20000 Hz 128-mel bank

        # Verify differentiable gradient + ultra-short edge clip (L < STFT_PAD)
        mel_fn = MelSpectrogram48k128()
        x = torch.randn(2, 16 * HOP_LENGTH, requires_grad=True)
        m = mel_fn(x, safe_grad=True)
        self.assertEqual(tuple(m.shape), (2, 128, 16))
        m.mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

        short_x = torch.randn(1, 2 * HOP_LENGTH)  # 480 < 904
        short_m = mel_fn(short_x, safe_grad=False)
        self.assertEqual(tuple(short_m.shape), (1, 128, 2))
        self.assertTrue(torch.isfinite(short_m).all())

    def test_02_vocos48kv3_forward_and_voxvoc02_roundtrip(self) -> None:
        torch.manual_seed(7)
        gen = Vocos48kV3()  # Full Studio-Glass spec: 128-mel, 512, 1536, 12 blocks, n_fft=2048, flags=15
        self.assertEqual(gen.n_mels, 128)
        self.assertEqual(gen.dim, 512)
        self.assertEqual(gen.hidden_dim, 1536)
        self.assertEqual(gen.n_blocks, 12)
        self.assertEqual(gen.n_fft, 2048)
        self.assertEqual(gen.hop_length, 240)
        self.assertEqual(gen.num_harmonics, 256)
        self.assertEqual(gen.in_channels, 130)
        self.assertEqual(gen.head_out_dim, 4100)
        self.assertEqual(gen.flags, 15)

        # Verify LF carrier weights have unit carrier RMS: sqrt(0.5 * sum(w^2)) == 1.0
        lf_w = build_harmonic_weights(256, use_lf=True).double()
        lf_rms = float(torch.sqrt(0.5 * (lf_w * lf_w).sum()).item())
        self.assertAlmostEqual(lf_rms, 1.0, places=5)

        T = 24
        mel = torch.randn(1, 128, T) * 2.0 - 4.0
        f0 = torch.cat([torch.full((1, 16), 330.0), torch.zeros((1, 8))], dim=1)
        wav, aux = gen(mel, f0, seed=42, return_aux=True)
        self.assertEqual(tuple(wav.shape), (1, T * HOP_LENGTH))
        self.assertTrue(torch.isfinite(wav).all())
        self.assertLessEqual(float(wav.abs().max().item()), 0.999 + 1e-6)
        self.assertEqual(tuple(aux["mix_logit"].shape), (1, 1025, T))

        with tempfile.TemporaryDirectory() as td:
            bin1 = Path(td) / "voxvoc03_128.bin"
            bin2 = Path(td) / "voxvoc03_128_rt.bin"
            meta = export_voxvoc02_bin(gen, bin1, magic=VOXVOC02_MAGIC, write_sha256=True)
            self.assertEqual(meta["file_size_bytes"], EXPECTED_VOXVOC03_BYTES)
            self.assertTrue(Path(meta["sha256_path"]).is_file())

            # Inspect exact 64-byte header
            hdr = struct.unpack_from("<8s14I", bin1.read_bytes(), 0)
            self.assertEqual(hdr[0], VOXVOC02_MAGIC)
            self.assertEqual(
                hdr[1:],
                (128, 512, 1536, 12, 7, 7, 2048, 240, 48000, 256, 130, 4100, 15, 0),
            )

            rt = verify_voxvoc02_roundtrip(bin1, bin2)
            self.assertTrue(rt["passed"], f"Roundtrip failed: {rt}")
            self.assertTrue(rt["exact_byte_match"])
            self.assertEqual(rt["max_param_abs_diff"], 0.0)

    def test_03_discriminators_and_anti_wrapping_phase_loss(self) -> None:
        device = _preferred_test_device()
        torch.manual_seed(123)

        # 1. Anti-Wrapping Phase Loss math & wrap invariance
        dphi = torch.tensor([0.0, 2.0 * math.pi, -2.0 * math.pi, 4.0 * math.pi, math.pi / 2.0])
        aw = anti_wrapping_fn(dphi)
        self.assertAlmostEqual(float(aw[0].item()), 0.0, places=5)
        self.assertAlmostEqual(float(aw[1].item()), 0.0, places=5)
        self.assertAlmostEqual(float(aw[2].item()), 0.0, places=5)
        self.assertAlmostEqual(float(aw[3].item()), 0.0, places=5)
        self.assertAlmostEqual(float(aw[4].item()), math.pi / 2.0, places=5)

        aw_fn = AntiWrappingPhaseLoss(n_fft=2048, hop_length=240).to(device)
        eih_fn = InterHarmonicVoidLoss(sample_rate=48000, n_fft=2048, hop_length=240).to(device)
        piri_fn = SoftPiriformBalanceLoss(sample_rate=48000, n_fft=2048, hop_length=240).to(device)

        wav_ref_np = _make_synthetic_singing_wav(duration_s=0.40, f0_hz=261.63, seed=1)
        wav_ref = torch.from_numpy(wav_ref_np)[None, :].to(device)
        # Identical signal -> near-zero AW phase loss
        l_same, comps_same = aw_fn(wav_ref, wav_ref, return_components=True)
        self.assertLess(float(l_same.item()), 1e-5)

        # Shifted/perturbed signal + silence bins -> finite non-zero gradients
        wav_fake = (wav_ref.roll(shifts=5, dims=-1) + 0.02 * torch.randn_like(wav_ref)).detach().requires_grad_(True)
        f0 = torch.full((1, wav_ref.shape[-1] // HOP_LENGTH), 261.63, device=device)

        l_aw = aw_fn(wav_fake, wav_ref)
        l_eih = eih_fn(wav_fake, wav_ref, f0)
        l_piri = piri_fn(wav_fake, wav_ref, f0)
        self.assertGreater(float(l_aw.item()), 0.05)
        self.assertTrue(torch.isfinite(l_aw).item())
        self.assertTrue(torch.isfinite(l_eih).item())
        self.assertTrue(torch.isfinite(l_piri).item())

        # Also test all-zero silence stability for atan2 backward
        wav_zero = torch.zeros_like(wav_ref, requires_grad=True)
        l_zero = aw_fn(wav_zero, wav_ref)
        l_zero.backward()
        self.assertTrue(torch.isfinite(wav_zero.grad).all())

        # 2. Full MPD + MRD + MS-SB-HF Discriminator forward + backward (hinge & lsgan)
        disc = CombinedDiscriminatorV3(sample_rate=SAMPLE_RATE).to(device)
        self.assertEqual(len(disc.mpds), 5)  # periods [2, 3, 5, 7, 11]
        self.assertEqual(len(disc.mrds), 3)  # FFT [512, 1024, 2048]
        self.assertEqual(len(disc.ms_sb_hf.band_slices), 2)
        self.assertEqual(len(disc.ms_sb_hf.band_slices[0]), 3)  # 0-4k, 4-10k, 10-20k

        real_outs, real_fmaps = disc(wav_ref.unsqueeze(1))
        fake_outs, fake_fmaps = disc(wav_fake.unsqueeze(1))
        self.assertEqual(len(real_outs), 14)  # 5 MPD + 3 MRD + 6 MS-SB-HF

        l_d_hinge = adversarial_d_loss(real_outs, fake_outs, mode="hinge")
        l_g_hinge = adversarial_g_loss(fake_outs, mode="hinge")
        l_d_lsgan = adversarial_d_loss(real_outs, fake_outs, mode="lsgan")
        l_g_lsgan = adversarial_g_loss(fake_outs, mode="lsgan")
        l_fm = feature_matching_loss(real_fmaps, fake_fmaps)

        for val in (l_d_hinge, l_g_hinge, l_d_lsgan, l_g_lsgan, l_fm):
            self.assertTrue(torch.isfinite(val).item())

        total = l_aw + l_eih + l_piri + l_g_hinge + 2.0 * l_fm
        total.backward()
        self.assertIsNotNone(wav_fake.grad)
        self.assertTrue(torch.isfinite(wav_fake.grad).all())
        self.assertGreater(float(wav_fake.grad.abs().sum().item()), 0.0)

        # Verify discriminator parameter gradients are finite & non-zero
        disc.zero_grad(set_to_none=True)
        r_outs, _ = disc(wav_ref.unsqueeze(1))
        f_outs, _ = disc(wav_fake.detach().unsqueeze(1))
        l_d = adversarial_d_loss(r_outs, f_outs, mode="hinge")
        l_d.backward()
        nonzero_d_grads = sum(
            1
            for p in disc.parameters()
            if p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum().item()) > 0.0
        )
        self.assertGreater(nonzero_d_grads, 0)

    def test_04_dataset_discovery_sha256_dedup_and_fresh_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d1 = Path(td) / "dir1"
            d2 = Path(td) / "dir2"
            d1.mkdir()
            d2.mkdir()
            w1 = _make_synthetic_singing_wav(0.8, 220.0, seed=10)
            w2 = _make_synthetic_singing_wav(0.8, 330.0, seed=20)
            w3 = _make_synthetic_singing_wav(0.8, 440.0, seed=30)

            sf.write(str(d1 / "natalie_2-mid.wav"), w1, SAMPLE_RATE, subtype="PCM_16")
            # Exact duplicate under codename alias in second directory -> must collapse by SHA-256!
            shutil.copyfile(d1 / "natalie_2-mid.wav", d2 / "avela-mid.wav")
            # Held-out `-fresh-` clip -> must be strictly excluded!
            sf.write(str(d1 / "natalie_2-fresh-high.wav"), w2, SAMPLE_RATE, subtype="PCM_16")
            # Probe clip -> kept & preferred for validation
            sf.write(str(d2 / "solaria-probe-low.wav"), w3, SAMPLE_RATE, subtype="PCM_16")

            dirs = parse_wav_dirs_arg([f"{d1},{d2}"])
            train_recs, val_recs, summary = discover_pure_synthv_wav_dirs(
                dirs, val_frac=0.5, seed=42, verbose=False
            )
            self.assertEqual(summary["excluded_fresh_count"], 1)
            self.assertEqual(summary["sha256_dedup_count"], 1)
            self.assertEqual(summary["unique_count"], 2)
            all_names = {r.name for r in train_recs + val_recs}
            self.assertIn("natalie_2-mid", all_names)
            self.assertIn("solaria-probe-low", all_names)
            self.assertNotIn("avela-mid", all_names)
            self.assertNotIn("natalie_2-fresh-high", all_names)

    def test_05_2step_smoke_train_and_rust_parity(self) -> None:
        """Real 2-step smoke train exporting `test_voxvoc03_128.bin` + compiled Rust parity check."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out_bin = td_p / "test_voxvoc03_128.bin"
            wav_dir = td_p / "wavs"
            oof_dir = td_p / "oof_mels"
            out_dir = td_p / "out"
            cache_dir = td_p / "cache"
            wav_dir.mkdir()
            oof_dir.mkdir()

            w1 = _make_synthetic_singing_wav(duration_s=0.90, f0_hz=261.63, seed=101)
            w2 = _make_synthetic_singing_wav(duration_s=0.90, f0_hz=329.63, seed=202)
            wp1 = wav_dir / "natalie_2-mid.wav"
            wp2 = wav_dir / "solaria-probe-high.wav"
            sf.write(str(wp1), w1, SAMPLE_RATE, subtype="PCM_16")
            sf.write(str(wp2), w2, SAMPLE_RATE, subtype="PCM_16")
            # Provide VOXFLOW3-128 exact manifest + `svp_<stem>_<sha8>.npy` OOF layout to verify cross-trainer wiring
            import hashlib, json
            sha1 = hashlib.sha256(wp1.read_bytes()).hexdigest()
            oof_npy = oof_dir / f"svp_{wp1.stem}_{sha1[:8]}.npy"
            mel_oof = extract_mel_128(w1) + 0.05
            np.save(oof_npy, mel_oof.astype(np.float32))
            (oof_dir / "manifest.json").write_text(json.dumps({
                "contract": "VOXFLOW3_128_OOF_V1",
                "entries": [{"uid": oof_npy.stem, "wav_path": str(wp1), "sha256": sha1, "mel_path": str(oof_npy)}],
            }), encoding="utf-8")

            device = _preferred_test_device()
            # Run real 2-step smoke train with FULL Studio-Glass VOXVOC03-128 dimensions!
            # step 1: pre-GAN warmup, step 2: full MPD+MRD+MS-SB-HF GAN active!
            argv = [
                "--wav-dirs", str(wav_dir),
                "--oof-mel-dir", str(oof_dir),
                "--out-dir", str(out_dir),
                "--out-name", "test_voxvoc03_128",
                "--out-bin-override", str(out_bin),
                "--cache-dir", str(cache_dir),
                "--steps", "2",
                "--warmup-steps", "1",
                "--gan-start-step", "2",
                "--batch-size", "1",
                "--crop-frames", "48",
                "--eval-every", "2",
                "--log-every", "1",
                "--oof-prob", "0.50",
                "--device", str(device),
                "--seed", "42",
            ]
            args = build_arg_parser().parse_args(argv)
            report = train_voxvoc03_128_gan(args)

            self.assertTrue(out_bin.is_file())
            self.assertEqual(out_bin.stat().st_size, EXPECTED_VOXVOC03_BYTES)
            self.assertTrue(Path(f"{out_bin}.sha256").is_file())
            self.assertEqual(report["oof_coverage"]["train_real_oof_clips"] + report["oof_coverage"]["val_real_oof_clips"], 1)
            self.assertEqual(report["last_train_stats"]["gan_active"], 1.0)
            self.assertTrue(report["roundtrip_verification"]["passed"])

            # Verify compiled Rust binary loads & vocodes `/tmp/test_voxvoc03_128.bin` natively!
            self.assertTrue(
                RUST_URSULA_BIN.is_file(),
                f"Compiled Rust binary missing at {RUST_URSULA_BIN}",
            )
            T = 40
            mel_np = extract_mel_128(w1[: T * HOP_LENGTH])  # [128, T]
            f0_np = np.concatenate(
                [np.full(30, 261.63, dtype=np.float32), np.zeros(10, dtype=np.float32)]
            )
            rng = np.random.default_rng(777)
            noise_np = rng.standard_normal(T * HOP_LENGTH).astype(np.float32)

            mel_bin = td_p / "mel_128.f32"
            f0_bin = td_p / "f0.f32"
            noise_bin = td_p / "noise.f32"
            rust_wav_path = td_p / "rust_out.wav"

            mel_np.astype("<f4").tofile(mel_bin)
            f0_np.astype("<f4").tofile(f0_bin)
            noise_np.astype("<f4").tofile(noise_bin)

            cmd = [
                str(RUST_URSULA_BIN),
                "vocode-vocos",
                str(out_bin),
                str(mel_bin),
                str(f0_bin),
                str(T),
                str(rust_wav_path),
                "--noise-f32",
                str(noise_bin),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            self.assertEqual(
                proc.returncode,
                0,
                f"Rust ursula vocode-vocos failed (rc={proc.returncode}):\n"
                f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}",
            )
            rust_wav, rust_sr = sf.read(str(rust_wav_path), dtype="float32")
            self.assertEqual(rust_sr, SAMPLE_RATE)
            self.assertEqual(len(rust_wav), T * HOP_LENGTH)
            self.assertTrue(np.all(np.isfinite(rust_wav)))

            # Exact Python vs Rust waveform parity on the reloaded FP16 binary!
            py_model = load_voxvoc02_bin(out_bin).cpu().eval()
            with torch.no_grad():
                py_wav = (
                    py_model(
                        torch.from_numpy(mel_np)[None, :, :],
                        torch.from_numpy(f0_np)[None, :],
                        noise_override=torch.from_numpy(noise_np)[None, :],
                    )[0]
                    .cpu()
                    .numpy()
                )

            diff = np.abs(py_wav - rust_wav)
            max_diff = float(diff.max())
            rms_diff = float(np.sqrt(np.mean(diff * diff)))
            print(
                f"[RUST PARITY] ursula vocode-vocos loaded VOXVOC03-128 "
                f"({EXPECTED_VOXVOC03_BYTES} B, n_mels=128, n_fft=2048, flags=15) -> "
                f"max_abs_diff={max_diff:.2e}, rms_diff={rms_diff:.2e}",
                flush=True,
            )
            self.assertLess(max_diff, 5e-3, f"Python vs Rust max_abs_diff too high: {max_diff}")
            self.assertLess(rms_diff, 1e-3, f"Python vs Rust rms_diff too high: {rms_diff}")

    def test_06_native_sr_discovery_and_high_band_masking(self) -> None:
        """Verify native_sr tracking, zero 14-20 kHz grad for 24 kHz, strong grad for 48 kHz."""
        import json

        # 1. Exact cutoff helper
        self.assertAlmostEqual(compute_valid_max_hz(24000), 11520.0, places=4)
        self.assertAlmostEqual(compute_valid_max_hz(48000), 23040.0, places=4)
        self.assertAlmostEqual(compute_valid_max_hz(16000), 7680.0, places=4)
        self.assertAlmostEqual(compute_valid_max_hz(96000), 24000.0, places=4)

        # 2. Discovery: WAV header, sidecar JSON, manifest.json, opt-in --low-band-dir-tokens
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d_full = root / "vctk_48k"
            d_lib = root / "libritts_r"
            d_man = root / "story_manifest"
            d_sc = root / "sidecar_24k"
            d_24 = root / "raw_24k"
            for d in (d_full, d_lib, d_man, d_sc, d_24):
                d.mkdir()

            w48 = _make_synthetic_singing_wav(0.6, 261.63, seed=1)
            w24 = _make_synthetic_singing_wav(0.6, 329.63, seed=2)[::2]  # 24 kHz

            sf.write(str(d_full / "clip_full.wav"), w48, SAMPLE_RATE, subtype="PCM_16")
            sf.write(str(d_lib / "clip_lib.wav"), _make_synthetic_singing_wav(0.6, 220.0, seed=3), SAMPLE_RATE, subtype="PCM_16")
            sf.write(str(d_lib / "clip_lib_override.wav"), _make_synthetic_singing_wav(0.6, 246.94, seed=4), SAMPLE_RATE, subtype="PCM_16")
            (d_lib / "clip_lib_override.json").write_text(json.dumps({"native_sr": 48000}), encoding="utf-8")

            p_man = d_man / "clip_man.wav"
            sf.write(str(p_man), _make_synthetic_singing_wav(0.6, 293.66, seed=5), SAMPLE_RATE, subtype="PCM_16")
            (d_man / "manifest.json").write_text(
                json.dumps({"entries": [{"wav_path": str(p_man), "native_sr": 24000}]}),
                encoding="utf-8",
            )

            p_sc = d_sc / "clip_sc.wav"
            sf.write(str(p_sc), _make_synthetic_singing_wav(0.6, 349.23, seed=6), SAMPLE_RATE, subtype="PCM_16")
            p_sc.with_suffix(".json").write_text(json.dumps({"native_sr": 24000}), encoding="utf-8")

            sf.write(str(d_24 / "clip_raw24.wav"), w24, 24000, subtype="PCM_16")

            # Without --low-band-dir-tokens, libritts_r 48k WAV stays 48000 (no silent guessing!)
            tr0, va0, _ = discover_pure_synthv_wav_dirs(
                [d_full, d_lib, d_man, d_sc, d_24],
                allow_all_voices=True,
                allow_resample=True,
                verbose=False,
            )
            by_name0 = {r.name: r for r in tr0 + va0}
            self.assertEqual(by_name0["clip_full"].native_sr, 48000)
            self.assertAlmostEqual(by_name0["clip_full"].valid_max_hz, 23040.0)
            self.assertEqual(by_name0["clip_lib"].native_sr, 48000)
            self.assertEqual(by_name0["clip_man"].native_sr, 24000)
            self.assertAlmostEqual(by_name0["clip_man"].valid_max_hz, 11520.0)
            self.assertEqual(by_name0["clip_man"].native_sr_source, "manifest")
            self.assertEqual(by_name0["clip_sc"].native_sr, 24000)
            self.assertEqual(by_name0["clip_sc"].native_sr_source, "sidecar")
            self.assertEqual(by_name0["clip_raw24"].native_sr, 24000)
            self.assertEqual(by_name0["clip_raw24"].native_sr_source, "wav_header")

            # With --low-band-dir-tokens, libritts_r auto-detects 24k unless overridden explicitly
            tokens = parse_low_band_dir_tokens_arg("libritts_r,libritts,story_tts")
            tr1, va1, sum1 = discover_pure_synthv_wav_dirs(
                [d_full, d_lib, d_man, d_sc, d_24],
                allow_all_voices=True,
                allow_resample=True,
                low_band_dir_tokens=tokens,
                verbose=False,
            )
            by_name1 = {r.name: r for r in tr1 + va1}
            self.assertEqual(by_name1["clip_lib"].native_sr, 24000)
            self.assertEqual(by_name1["clip_lib"].native_sr_source, "dir_token")
            self.assertAlmostEqual(by_name1["clip_lib"].valid_max_hz, 11520.0)
            self.assertEqual(by_name1["clip_lib_override"].native_sr, 48000)
            self.assertEqual(by_name1["clip_lib_override"].native_sr_source, "sidecar")
            self.assertEqual(sum1["low_band_clip_count"], 4)

        # 3. sample_voxvoc03_batch returns per-sample valid_max_hz tensor
        crop_frames = 32
        L = crop_frames * HOP_LENGTH
        w_np = _make_synthetic_singing_wav(duration_s=0.40, f0_hz=261.63, seed=7)
        w_i16 = np.clip(np.round(w_np * 32767.0), -32768, 32767).astype(np.int16)
        f0_np = np.full(len(w_np) // HOP_LENGTH, 261.63, dtype=np.float32)
        mel_np = extract_mel_128(w_np[: (len(w_np) // HOP_LENGTH) * HOP_LENGTH])
        fake_items = [
            {
                "name": "lib24",
                "native_sr": 24000,
                "valid_max_hz": 11520.0,
                "wav_i16": w_i16,
                "f0": f0_np,
                "gt_mel": mel_np,
                "oof_mel": None,
                "valid_starts": np.array([0], dtype=np.int32),
            },
            {
                "name": "vctk48",
                "native_sr": 48000,
                "valid_max_hz": 23040.0,
                "wav_i16": w_i16,
                "f0": f0_np,
                "gt_mel": mel_np,
                "oof_mel": None,
                "valid_starts": np.array([0], dtype=np.int32),
            },
        ]
        wav_b, f0_b, _oof_b, _u, _h, vmh_b = sample_voxvoc03_batch(
            fake_items, batch_size=6, crop_frames=crop_frames, oof_prob=0.0, varispeed_prob=0.0
        )
        self.assertEqual(tuple(wav_b.shape), (6, L))
        self.assertEqual(tuple(vmh_b.shape), (6,))
        self.assertEqual(vmh_b.dtype, torch.float32)
        for v in vmh_b.tolist():
            self.assertIn(v, (11520.0, 23040.0))

        # 4. Pure 14-20 kHz error: ZERO gradient on 24 kHz (11520 Hz), STRONG nonzero gradient on 48 kHz (23040 Hz)
        torch.manual_seed(0)
        T = 64
        L_g = T * HOP_LENGTH
        t = torch.arange(L_g, dtype=torch.float32) / float(SAMPLE_RATE)
        wav_ref = (0.3 * torch.sin(2.0 * math.pi * 261.63 * t)).unsqueeze(0)
        freqs = torch.fft.rfftfreq(L_g, d=1.0 / float(SAMPLE_RATE))
        # Bandlimit reference strictly below 10.5 kHz so 24 kHz target matches real resampled LibriTTS-R
        br = torch.fft.irfft(
            torch.fft.rfft(torch.randn(1, L_g), dim=-1) * (freqs <= 10500.0).float().unsqueeze(0),
            n=L_g,
            dim=-1,
        )
        wav_ref = wav_ref + 0.02 * br
        f0_t = torch.full((1, T), 261.63, dtype=torch.float32)

        hf_band = ((freqs >= 14000.0) & (freqs <= 20000.0)).float().unsqueeze(0)
        err_hf = torch.fft.irfft(torch.fft.rfft(torch.randn(1, L_g), dim=-1) * hf_band, n=L_g, dim=-1)
        err_hf = err_hf / err_hf.abs().max() * 0.25

        mel_fn = MelSpectrogram48k128()
        mrstft_fn = PhaseAwareMRSTFTLoss()
        aw_fn = AntiWrappingPhaseLoss()
        eih_fn = InterHarmonicVoidLoss()
        piri_fn = SoftPiriformBalanceLoss()
        disc = CombinedDiscriminatorV3(
            sample_rate=SAMPLE_RATE, base_ch=8, mpd_chs=(8, 16, 32, 32, 32)
        )
        with torch.no_grad():
            mel_ref = mel_fn(wav_ref, safe_grad=False)

        def _measure_hf_gain_grad(vmh_val: float) -> dict[str, float]:
            vmh = torch.tensor([vmh_val], dtype=torch.float32)
            sample_masks = disc.sample_valid_masks(vmh, 1, wav_ref.device)
            wav_l = _apply_nyquist_mask_wav(wav_ref, vmh, SAMPLE_RATE)
            mel_l = mel_fn(wav_l, safe_grad=False)
            with torch.no_grad():
                _, r_fmaps = disc(wav_l.unsqueeze(1), valid_max_hz=vmh)

            out: dict[str, float] = {}
            checks = {
                "mel_l1": lambda y: compute_masked_mel_losses(mel_fn(y, safe_grad=True), mel_l, valid_max_hz=vmh)[0],
                "hf_mel_l1": lambda y: compute_masked_mel_losses(mel_fn(y, safe_grad=True), mel_l, valid_max_hz=vmh)[1],
                "mr_stft_mag": lambda y: mrstft_fn(y, wav_l, valid_max_hz=vmh)[0],
                "mr_stft_cplx": lambda y: mrstft_fn(y, wav_l, valid_max_hz=vmh)[1],
                "mr_stft_phase": lambda y: mrstft_fn(y, wav_l, valid_max_hz=vmh)[2],
                "aw_phase": lambda y: aw_fn(y, wav_l, valid_max_hz=vmh),
                "e_ih": lambda y: eih_fn(y, wav_l, f0_t, valid_max_hz=vmh),
                "disc_g_adv": lambda y: adversarial_g_loss(
                    disc(y.unsqueeze(1), valid_max_hz=vmh)[0], sample_masks=sample_masks
                ),
                "disc_g_fm": lambda y: feature_matching_loss(
                    r_fmaps, disc(y.unsqueeze(1), valid_max_hz=vmh)[1], sample_masks=sample_masks
                ),
            }
            for k, fn in checks.items():
                gain = torch.tensor(1.0, requires_grad=True)
                y_raw = wav_ref + gain * err_hf
                y_m = _apply_nyquist_mask_wav(y_raw, vmh, SAMPLE_RATE)
                loss = fn(y_m)
                if loss.requires_grad:
                    loss.backward()
                    g_val = float(gain.grad.abs().item())
                else:
                    g_val = 0.0
                out[k] = g_val
            return out

        grads_24 = _measure_hf_gain_grad(11520.0)
        grads_48 = _measure_hf_gain_grad(23040.0)
        self.assertEqual(grads_24["hf_mel_l1"], 0.0)
        self.assertEqual(grads_24["disc_g_adv"], 0.0)
        for k in grads_24:
            self.assertGreater(
                grads_48[k],
                1e-5,
                f"Expected strong nonzero 14-20 kHz grad for 48 kHz clip on {k}, got {grads_48[k]:.3e}",
            )
            self.assertLess(
                grads_24[k],
                1e-3 * grads_48[k] + 1e-7,
                f"Expected >=1000x suppressed (float32-zero) 14-20 kHz grad for 24 kHz clip on {k}: "
                f"24k={grads_24[k]:.3e} vs 48k={grads_48[k]:.3e}",
            )

        # Also check exact zero grad in double-precision rfft projection (verifies zero algebraic leakage)
        freqs64 = torch.fft.rfftfreq(L_g, d=1.0 / float(SAMPLE_RATE)).double()
        hf64 = ((freqs64 >= 14000.0) & (freqs64 <= 20000.0)).double().unsqueeze(0)
        err_hf64 = torch.fft.irfft(
            torch.fft.rfft(torch.randn(1, L_g, dtype=torch.float64), dim=-1) * hf64,
            n=L_g,
            dim=-1,
        )
        g64 = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        y64 = wav_ref.double() + g64 * err_hf64
        spec64 = torch.fft.rfft(y64, dim=-1) * (freqs64 <= 11520.0).double().unsqueeze(0)
        y64_m = torch.fft.irfft(spec64, n=L_g, dim=-1)
        y64_m.pow(2).sum().backward()
        self.assertLess(float(g64.grad.abs().item()), 1e-12)

        # 5. Full-band (48 kHz, valid_max_hz=23040) must match unmasked (valid_max_hz=None) BIT-FOR-BIT
        y_probe = wav_ref + err_hf
        vmh_48 = torch.tensor([23040.0], dtype=torch.float32)
        m_none, hf_none = compute_masked_mel_losses(mel_fn(y_probe, safe_grad=False), mel_ref, valid_max_hz=None)
        m_48, hf_48 = compute_masked_mel_losses(mel_fn(y_probe, safe_grad=False), mel_ref, valid_max_hz=vmh_48)
        self.assertEqual(float(m_none.item()), float(m_48.item()))
        self.assertEqual(float(hf_none.item()), float(hf_48.item()))
        for a, b in zip(mrstft_fn(y_probe, wav_ref, None), mrstft_fn(y_probe, wav_ref, vmh_48)):
            self.assertEqual(float(a.item()), float(b.item()))
        self.assertEqual(
            float(aw_fn(y_probe, wav_ref, valid_max_hz=None).item()),
            float(aw_fn(y_probe, wav_ref, valid_max_hz=vmh_48).item()),
        )

        # 6. End-to-end mixed batch (24 kHz + 48 kHz) train step with GAN active
        gen_tiny = Vocos48kV3(dim=32, hidden_dim=64, n_blocks=2, num_harmonics=32)
        opt_g = torch.optim.AdamW(gen_tiny.parameters(), lr=1e-4)
        opt_d = torch.optim.AdamW(disc.parameters(), lr=1e-4)
        wav_mix = torch.cat([wav_ref, wav_ref], dim=0)
        f0_mix = torch.cat([f0_t, f0_t], dim=0)
        vmh_mix = torch.tensor([11520.0, 23040.0], dtype=torch.float32)
        stats = run_voxvoc03_train_step(
            gen=gen_tiny,
            disc=disc,
            opt_g=opt_g,
            opt_d=opt_d,
            mel_fn=mel_fn,
            spec_loss_fn=mrstft_fn,
            aw_phase_fn=aw_fn,
            eih_loss_fn=eih_fn,
            piri_loss_fn=piri_fn,
            wav=wav_mix,
            f0=f0_mix,
            oof_mel_batch=None,
            use_oof_flags=[False, False],
            has_real_oof=[False, False],
            step=100,
            gan_start_step=1,
            valid_max_hz=vmh_mix,
        )
        self.assertAlmostEqual(stats["low_band_frac"], 0.5, places=5)
        self.assertAlmostEqual(stats["valid_max_hz_min"], 11520.0, places=3)
        self.assertEqual(stats["gan_active"], 1.0)
        for k, v in stats.items():
            self.assertTrue(math.isfinite(v), f"Non-finite stat {k}={v}")

        # 7. Exact end-to-end mix_logit.grad check through ALL losses (incl. alpha_bce & GAN):
        #    sample 0 (24 kHz, valid_max_hz=11520) -> ZERO grad in 14-20 kHz
        #    sample 1 (48 kHz, valid_max_hz=23040) -> STRONG nonzero grad in 14-20 kHz
        captured_mix_logits = {}
        orig_forward = gen_tiny.forward

        def _capture_aux(*args, **kwargs):
            wav_o, aux_o = orig_forward(*args, **kwargs)
            aux_o["mix_logit"].retain_grad()
            captured_mix_logits["t"] = aux_o["mix_logit"]
            return wav_o, aux_o

        gen_tiny.forward = _capture_aux
        try:
            run_voxvoc03_train_step(
                gen=gen_tiny,
                disc=disc,
                opt_g=opt_g,
                opt_d=opt_d,
                mel_fn=mel_fn,
                spec_loss_fn=mrstft_fn,
                aw_phase_fn=aw_fn,
                eih_loss_fn=eih_fn,
                piri_loss_fn=piri_fn,
                wav=wav_mix,
                f0=f0_mix,
                oof_mel_batch=None,
                use_oof_flags=[False, False],
                has_real_oof=[False, False],
                step=101,
                gan_start_step=1,
                valid_max_hz=vmh_mix,
            )
            ml_grad = captured_mix_logits["t"].grad
            self.assertIsNotNone(ml_grad)
            bin_freqs = gen_tiny.carrier.bin_freqs
            hf_bins = (bin_freqs >= 14000.0) & (bin_freqs <= 20000.0)
            g24_hf = float(ml_grad[0, hf_bins, :].abs().max().item())
            g48_hf = float(ml_grad[1, hf_bins, :].abs().max().item())
            self.assertLessEqual(
                g24_hf,
                1e-6,
                f"Expected ~zero 14-20 kHz mix_logit grad for 24 kHz clip, got {g24_hf:.3e}",
            )
            self.assertGreater(
                g48_hf,
                1e-5,
                f"Expected nonzero 14-20 kHz mix_logit grad for 48 kHz clip, got {g48_hf:.3e}",
            )
        finally:
            gen_tiny.forward = orig_forward

    def test_07_flag_micro_jitter_flags31_rust_parity_and_oof_safety(self) -> None:
        """Verify FLAG_MICRO_JITTER (flags=31), Rust parity, --export-fp16, and OOF glob/stem safety."""
        # 1. Exact bitmask & curve invariants matching crates/ursula-engine/src/vocos.rs
        self.assertEqual(FLAG_MICRO_JITTER, 1 << 4)
        self.assertEqual(DEFAULT_FLAGS, 15)
        self.assertEqual(FLAGS_V3_STUDIO_GLASS, 31)

        jit_300 = micro_jitter_cents_f32(300, hop_length=HOP_LENGTH, sample_rate=SAMPLE_RATE)
        self.assertTrue(np.all(np.isfinite(jit_300)))
        self.assertLess(abs(float(np.mean(jit_300))), 1e-2)
        self.assertLess(abs(float(np.sqrt(np.mean(jit_300 * jit_300))) - 4.5), 0.05)

        f0_edge = torch.tensor([[0.0, 35.0, 40.0, 40.1, 220.0, float("nan")]], dtype=torch.float32)
        f0_jit = apply_micro_jitter_f0_torch(f0_edge, hop_length=HOP_LENGTH, sample_rate=SAMPLE_RATE)
        self.assertEqual(float(f0_jit[0, 0].item()), 0.0)
        self.assertEqual(float(f0_jit[0, 1].item()), 35.0)
        self.assertEqual(float(f0_jit[0, 2].item()), 40.0)
        self.assertGreaterEqual(float(f0_jit[0, 3].item()), 40.001)
        self.assertTrue(math.isnan(float(f0_jit[0, 5].item())))

        raw_n = torch.tensor([-20.0, -3.0, 0.0, 3.0, 20.0, float("nan"), float("inf")])
        clipped = soft_clip_noise_torch(raw_n)
        self.assertTrue(torch.isfinite(clipped).all())
        self.assertLessEqual(float(clipped.abs().max().item()), NOISE_SOFT_CLIP_SIGMA + 1e-6)
        self.assertEqual(float(clipped[5].item()), 0.0)
        self.assertEqual(float(clipped[6].item()), 0.0)

        grid = torch.linspace(0.0, 1.0, 4097)[:-1]
        env = gci_burst_envelope_from_phase01_torch(grid)
        self.assertTrue(torch.isfinite(env).all())
        env_rms = float(torch.sqrt((env * env).mean()).item())
        self.assertAlmostEqual(env_rms, 1.0, places=4)
        # Verify continuity across wrap boundary (0.9999 vs 0.0001)
        e_lo = float(gci_burst_envelope_from_phase01_torch(torch.tensor(0.9999)).item())
        e_hi = float(gci_burst_envelope_from_phase01_torch(torch.tensor(0.0001)).item())
        self.assertLess(abs(e_lo - e_hi), 1e-3)

        # 2. flags=31 forward/backward with 0 NaNs + measurable pitch-flutter phase variation vs flags=15
        torch.manual_seed(31)
        gen15 = Vocos48kV3(dim=32, hidden_dim=64, n_blocks=2, num_harmonics=32, flags=15)
        gen31 = Vocos48kV3(dim=32, hidden_dim=64, n_blocks=2, num_harmonics=32, flags=31)
        gen31.load_state_dict(gen15.state_dict(), strict=True)

        T = 40
        mel = (torch.randn(1, 128, T) * 1.5 - 3.5).detach().requires_grad_(True)
        f0 = torch.cat([torch.full((1, 30), 261.63), torch.zeros((1, 10))], dim=1)
        noise = torch.randn(1, T * HOP_LENGTH)

        # Exact bit-exactness of flags=15 repeated call
        with torch.no_grad():
            y15_a = gen15(mel.detach(), f0, noise_override=noise)
            y15_b = gen15(mel.detach(), f0, noise_override=noise)
            self.assertTrue(torch.equal(y15_a, y15_b))

            # Pitch flutter produces measurable phase difference in carrier harmonic phasor
            uh15, un15 = gen15.carrier(f0, noise_override=noise)
            uh31, un31 = gen31.carrier(f0, noise_override=noise)
            harm_phase_diff = float((uh31 - uh15).abs().mean().item())
            noise_diff = float((un31 - un15).abs().mean().item())
            self.assertGreater(harm_phase_diff, 1e-2)
            self.assertGreater(noise_diff, 1e-2)

            # Verify flags=23 (FLAG_MICRO_JITTER without FLAG_PHASE_MOD_NOISE) matches vocos.rs:
            # soft-clip only, distinct from flags=31 post-GCI burst modulation!
            gen23 = Vocos48kV3(dim=32, hidden_dim=64, n_blocks=2, num_harmonics=32, flags=15 & ~FLAG_PHASE_MOD_NOISE | FLAG_MICRO_JITTER)
            uh23, un23 = gen23.carrier(f0, noise_override=noise)
            self.assertTrue(torch.allclose(uh23, uh31, atol=1e-6))
            self.assertGreater(float((un23 - un31).abs().mean().item()), 1e-2)

        y31 = gen31(mel, f0, noise_override=noise)
        self.assertEqual(tuple(y31.shape), (1, T * HOP_LENGTH))
        self.assertTrue(torch.isfinite(y31).all())
        y31.pow(2).mean().backward()
        self.assertIsNotNone(mel.grad)
        self.assertTrue(torch.isfinite(mel.grad).all())
        self.assertGreater(float(mel.grad.abs().sum().item()), 0.0)
        for name, p in gen31.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad for {name}")

        # 3. VOXVOC02 roundtrip + --export-fp16 CLI flag + exact Rust parity for flags=31!
        cli_args = build_arg_parser().parse_args(
            ["--wav-dirs", "/tmp", "--flags", "31", "--export-fp16"]
        )
        self.assertEqual(cli_args.flags, 31)
        self.assertTrue(cli_args.export_fp16)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            bin_path = td_p / "voxvoc03_flags31.bin"
            rt_path = td_p / "voxvoc03_flags31_rt.bin"
            meta = export_voxvoc02_bin(gen31, bin_path, magic=VOXVOC02_MAGIC, write_sha256=True)
            expected_sz = compute_expected_voxvoc_bytes(
                n_mels=128, dim=32, hidden_dim=64, n_blocks=2, dw_kernel=7, embed_kernel=7, n_fft=2048
            )
            self.assertEqual(meta["file_size_bytes"], expected_sz)
            self.assertEqual(meta["flags"], 31)
            self.assertEqual(meta["weight_dtype"], "f16")
            self.assertEqual(meta["norm_bias_dtype"], "f32")
            rt = verify_voxvoc02_roundtrip(bin_path, rt_path)
            self.assertTrue(rt["passed"], f"flags=31 VOXVOC02 roundtrip failed: {rt}")

            # Verify compiled Rust binary loads & matches flags=31 bit-accurately!
            self.assertTrue(RUST_URSULA_BIN.is_file(), f"Missing Rust binary at {RUST_URSULA_BIN}")
            mel_np = mel.detach().cpu().numpy()[0].astype(np.float32)
            f0_np = f0.detach().cpu().numpy()[0].astype(np.float32)
            noise_np = noise.detach().cpu().numpy()[0].astype(np.float32)
            mel_bin = td_p / "mel31.f32"
            f0_bin = td_p / "f0_31.f32"
            noise_bin = td_p / "noise31.f32"
            rust_wav_path = td_p / "rust31.wav"
            mel_np.astype("<f4").tofile(mel_bin)
            f0_np.astype("<f4").tofile(f0_bin)
            noise_np.astype("<f4").tofile(noise_bin)

            proc = subprocess.run(
                [
                    str(RUST_URSULA_BIN),
                    "vocode-vocos",
                    str(bin_path),
                    str(mel_bin),
                    str(f0_bin),
                    str(T),
                    str(rust_wav_path),
                    "--noise-f32",
                    str(noise_bin),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Rust vocode-vocos flags=31 failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}",
            )
            rust_wav, rust_sr = sf.read(str(rust_wav_path), dtype="float32")
            self.assertEqual(rust_sr, SAMPLE_RATE)
            self.assertEqual(len(rust_wav), T * HOP_LENGTH)
            self.assertTrue(np.all(np.isfinite(rust_wav)))

            py_model = load_voxvoc02_bin(bin_path).cpu().eval()
            with torch.no_grad():
                py_wav = (
                    py_model(
                        torch.from_numpy(mel_np)[None, :, :],
                        torch.from_numpy(f0_np)[None, :],
                        noise_override=torch.from_numpy(noise_np)[None, :],
                    )[0]
                    .cpu()
                    .numpy()
                )
            diff = np.abs(py_wav - rust_wav)
            max_diff = float(diff.max())
            rms_diff = float(np.sqrt(np.mean(diff * diff)))
            print(
                f"[RUST PARITY flags=31] max_abs_diff={max_diff:.2e}, rms_diff={rms_diff:.2e}",
                flush=True,
            )
            self.assertLess(max_diff, 5e-3, f"flags=31 Python vs Rust max_abs_diff too high: {max_diff}")
            self.assertLess(rms_diff, 1e-3, f"flags=31 Python vs Rust rms_diff too high: {rms_diff}")

        # 4. --oof-mel-dir glob/stem safety & real_oof_128 > 0 verification
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wav_dir = td_p / "wavs"
            oof_dir = td_p / "oof_mels"
            cache_dir = td_p / "cache"
            wav_dir.mkdir()
            oof_dir.mkdir()

            w_ok = _make_synthetic_singing_wav(0.85, 261.63, seed=301)
            w_nan = _make_synthetic_singing_wav(0.85, 293.66, seed=302)
            p_ok = wav_dir / "natalie_2-[take1].wav"
            p_nan = wav_dir / "solaria-corrupt.wav"
            sf.write(str(p_ok), w_ok, SAMPLE_RATE, subtype="PCM_16")
            sf.write(str(p_nan), w_nan, SAMPLE_RATE, subtype="PCM_16")

            import hashlib

            sha_ok = hashlib.sha256(p_ok.read_bytes()).hexdigest()
            sha_nan = hashlib.sha256(p_nan.read_bytes()).hexdigest()

            # Valid [128, T] OOF mel with glob metacharacters `[take1]` in stem
            mel_ok = extract_mel_128(w_ok).astype(np.float32) + 0.03
            np.save(oof_dir / f"flow_{p_ok.stem}_{sha_ok[:8]}.npy", mel_ok)

            # Corrupt NaN OOF mel -> must be rejected cleanly
            mel_nan = extract_mel_128(w_nan).astype(np.float32)
            mel_nan[10, 5] = np.nan
            np.save(oof_dir / f"{p_nan.stem}.npy", mel_nan)

            # Ambiguous duplicate short-hash fallback -> must be rejected cleanly
            w_amb = _make_synthetic_singing_wav(0.85, 329.63, seed=303)
            p_amb = wav_dir / "hayden_2-amb.wav"
            sf.write(str(p_amb), w_amb, SAMPLE_RATE, subtype="PCM_16")
            sha_amb = hashlib.sha256(p_amb.read_bytes()).hexdigest()
            mel_amb = extract_mel_128(w_amb).astype(np.float32)
            np.save(oof_dir / f"a_{sha_amb[:8]}.npy", mel_amb)
            np.save(oof_dir / f"b_{sha_amb[:8]}.npy", mel_amb)

            recs = [
                WavClipRecord(path=p_ok, name=p_ok.stem, sha256=sha_ok, duration_s=0.85, sample_rate=SAMPLE_RATE),
                WavClipRecord(path=p_nan, name=p_nan.stem, sha256=sha_nan, duration_s=0.85, sample_rate=SAMPLE_RATE),
                WavClipRecord(path=p_amb, name=p_amb.stem, sha256=sha_amb, duration_s=0.85, sample_rate=SAMPLE_RATE),
            ]
            mel_fn = MelSpectrogram48k128()
            items, real_oof_128 = load_voxvoc03_items(
                recs, cache_dir=cache_dir, mel_fn=mel_fn, device=torch.device("cpu"),
                oof_mel_dir=oof_dir, crop_frames=48,
            )
            self.assertEqual(len(items), 3)
            self.assertEqual(real_oof_128, 1)
            self.assertGreater(real_oof_128, 0)
            by_name = {it["name"]: it for it in items}
            self.assertIsNotNone(by_name[p_ok.stem]["oof_mel"])
            self.assertTrue(np.all(np.isfinite(by_name[p_ok.stem]["oof_mel"])))
            self.assertIsNone(by_name[p_nan.stem]["oof_mel"])
            self.assertIsNone(by_name[p_amb.stem]["oof_mel"])
            # Also confirm direct helper returns None on nonexistent directory
            self.assertIsNone(_find_oof_mel_npy(td_p / "does_not_exist", recs[0], 100))


if __name__ == "__main__":
    unittest.main(verbosity=2)
