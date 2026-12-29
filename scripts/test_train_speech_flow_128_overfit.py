#!/usr/bin/env python3
"""Unit tests for the upgraded SpeechFlow128Conformer multi-speaker trainer."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PYTHON_DIR = REPO_ROOT / "python"
for p in (str(SCRIPT_DIR), str(PYTHON_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import train_speech_flow_128_overfit as sf  # noqa: E402
from train_ursula_uni_speech_cuda import (  # noqa: E402
    DEFAULT_SPEAKER_DIM,
    HOP_LENGTH,
    SAMPLE_RATE,
    write_wav_pcm16,
)


def _make_tiny_model(seed: int = 0) -> sf.SpeechFlow128Conformer:
    torch.manual_seed(seed)
    return sf.SpeechFlow128Conformer(
        n_mels=128,
        d_model=32,
        n_heads=4,
        ff_dim=64,
        conv_k=5,
        n_layers=1,
    )


def _make_synthetic_utt(
    uid: str,
    n_frames: int = 60,
    seed: int = 0,
    speaker_id: str = "spk_a",
    wav_path: str = "",
) -> dict:
    rng = np.random.default_rng(seed)
    mel = rng.normal(-4.0, 1.0, size=(128, n_frames)).astype(np.float32)
    f0 = np.zeros(n_frames, dtype=np.float32)
    # Create a voiced interior region with clear pitch contour 150 -> 260 Hz
    v_start, v_end = max(1, n_frames // 6), max(2, n_frames - n_frames // 6)
    f0[v_start:v_end] = np.linspace(150.0, 260.0, v_end - v_start, dtype=np.float32)
    vuv = (f0 > 40.0).astype(np.float32)
    energy = mel.mean(axis=0).astype(np.float32)
    frame_ph = rng.integers(1, 20, size=(n_frames,), dtype=np.int64)
    frame_st = rng.integers(0, 3, size=(n_frames,), dtype=np.int64)
    spk = rng.normal(0.0, 1.0, size=(DEFAULT_SPEAKER_DIM,)).astype(np.float32)
    spk /= max(float(np.linalg.norm(spk)), 1e-8)
    return {
        "uid": uid,
        "stem": Path(wav_path).stem if wav_path else uid,
        "wav_path": wav_path,
        "sha256": "",
        "speaker_id": speaker_id,
        "split": "train",
        "mel": mel,
        "f0_hz": f0,
        "vuv": vuv,
        "energy": energy,
        "frame_ph": frame_ph,
        "frame_st": frame_st,
        "speaker_emb": spk,
        "n_frames": n_frames,
    }


def _write_synthetic_manifest(
    root: Path,
    specs: list[tuple[str, str, str, float]],
    manifest_name: str = "manifest.jsonl",
) -> Path:
    """Create tiny valid 48 kHz WAVs + aligned JSONL manifest entries."""
    lines = []
    for i, (uid, spk_id, split, dur_s) in enumerate(specs):
        n_samples = int(round(dur_s * SAMPLE_RATE))
        t = np.arange(n_samples, dtype=np.float32) / float(SAMPLE_RATE)
        freq = 160.0 + 30.0 * i
        wav = (0.2 * np.sin(2.0 * math.pi * freq * t)).astype(np.float32)
        wp = root / f"{uid}.wav"
        write_wav_pcm16(wp, wav, sr=SAMPLE_RATE)

        n_frames = max(1, n_samples // HOP_LENGTH)
        ph_ids = [1 + ((k // 5 + i) % 15) for k in range(n_frames)]
        st_ids = [k % 3 for k in range(n_frames)]
        rng = np.random.default_rng(100 + i)
        spk_emb = rng.normal(0.0, 1.0, size=(DEFAULT_SPEAKER_DIM,)).astype(np.float32)
        spk_emb /= max(float(np.linalg.norm(spk_emb)), 1e-8)
        entry = {
            "uid": uid,
            "path": str(wp),
            "speaker_id": spk_id,
            "split": split,
            "frame_phoneme_ids": ph_ids,
            "frame_stress": st_ids,
            "speaker_emb": spk_emb.tolist(),
        }
        lines.append(json.dumps(entry))
    mp = root / manifest_name
    mp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mp


class TestSpeechFlow128Trainer(unittest.TestCase):
    def test_ema_update_and_eval_selection(self) -> None:
        model = _make_tiny_model(seed=1)
        ema = sf.ModelEMA(model, decay=0.9)
        orig_w = model.out_proj.weight.detach().clone()

        with torch.no_grad():
            model.out_proj.weight.add_(1.0)
            model.mel_mean.fill_(2.5)
        ema.update(model)

        expected = 0.9 * orig_w + 0.1 * model.out_proj.weight.detach()
        torch.testing.assert_close(ema.module.out_proj.weight, expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(ema.module.mel_mean, model.mel_mean)
        self.assertFalse(any(p.requires_grad for p in ema.module.parameters()))

        # Confirm decay=0.0 mirrors model directly
        ema_zero = sf.ModelEMA(model, decay=0.0)
        with torch.no_grad():
            model.out_proj.weight.sub_(0.5)
        ema_zero.update(model)
        torch.testing.assert_close(ema_zero.module.out_proj.weight, model.out_proj.weight)

        # Confirm --eval-only picks ema_model rather than raw model
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            man = _write_synthetic_manifest(root, [("u_ema", "spk_a", "train", 0.25)])
            raw_m = _make_tiny_model(seed=2)
            ema_m = sf.ModelEMA(raw_m, decay=0.995)
            with torch.no_grad():
                # Push raw model far away from ema_model
                raw_m.out_proj.bias.fill_(50.0)
                ema_m.module.out_proj.bias.fill_(0.0)
            ckpt = root / "test.pt"
            sf.save_checkpoint(ckpt, raw_m, ema_m, step=10, ema_decay=0.995)

            out_dir = root / "eval_out"
            rc = sf.main([
                "--aligned-manifest", str(man),
                "--resume-ckpt", str(ckpt),
                "--eval-only",
                "--ode-steps", "4",
                "--device", "cpu",
                "--out-dir", str(out_dir),
            ])
            self.assertEqual(rc, 0)
            rep = json.loads((out_dir / "overfit_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["eval_source"], "ema_model")

            # Verify saved pred_mel matches ema_model directly (not raw_m!)
            utt = sf.load_aligned_utterances(man, max_utts=1, require_speaker_emb=True)[0]
            with torch.no_grad():
                direct_ema = ema_m.module.sample_sway(
                    torch.from_numpy(utt["frame_ph"])[None],
                    torch.from_numpy(utt["frame_st"])[None],
                    torch.from_numpy(utt["speaker_emb"])[None],
                    torch.from_numpy(utt["f0_hz"])[None],
                    torch.from_numpy(utt["vuv"])[None],
                    torch.from_numpy(utt["energy"])[None],
                    steps=4, solver="euler", seed=42 + 1000,
                )[0].numpy()
            saved = np.load(rep["eval"]["utterances"][0]["pred_mel_npy"])
            np.testing.assert_allclose(saved, direct_ema, atol=1e-5, rtol=1e-5)

    def test_cosine_lr_decay_endpoint_min_lr(self) -> None:
        base_lr = 3e-4
        min_lr = 1e-5
        warmup = 200
        total = 2000

        self.assertAlmostEqual(sf.compute_lr(0, total, base_lr, min_lr, warmup), min_lr, places=10)
        self.assertAlmostEqual(
            sf.compute_lr(warmup // 2, total, base_lr, min_lr, warmup),
            0.5 * (base_lr + min_lr),
            places=10,
        )
        self.assertAlmostEqual(sf.compute_lr(warmup, total, base_lr, min_lr, warmup), base_lr, places=10)
        mid = (warmup + total) // 2
        self.assertAlmostEqual(
            sf.compute_lr(mid, total, base_lr, min_lr, warmup),
            0.5 * (base_lr + min_lr),
            places=10,
        )
        self.assertAlmostEqual(sf.compute_lr(total, total, base_lr, min_lr, warmup), min_lr, places=12)
        self.assertAlmostEqual(sf.compute_lr(total + 500, total, base_lr, min_lr, warmup), min_lr, places=12)
        # Edge cases
        self.assertAlmostEqual(sf.compute_lr(1, 1, base_lr, min_lr, warmup), base_lr, places=12)
        self.assertAlmostEqual(sf.compute_lr(0, 100, base_lr, min_lr, 0), base_lr, places=12)
        self.assertAlmostEqual(sf.compute_lr(100, 100, base_lr, min_lr, 0), min_lr, places=12)

    def test_speaking_rate_shortens_frames_and_preserves_f0(self) -> None:
        u = _make_synthetic_utt("rate_utt", n_frames=120, seed=7)
        rate = 1.2
        ph_w, st_w, f0_w, vv_w, en_w = sf.warp_conditioning_rate(
            u["frame_ph"], u["frame_st"], u["f0_hz"], u["vuv"], u["energy"], speaking_rate=rate
        )
        expected_len = int(round(120 / rate))
        self.assertEqual(len(ph_w), expected_len)
        self.assertEqual(len(st_w), expected_len)
        self.assertEqual(len(f0_w), expected_len)
        self.assertEqual(len(vv_w), expected_len)
        self.assertEqual(len(en_w), expected_len)
        self.assertEqual(ph_w.dtype, np.int64)
        self.assertTrue(set(ph_w.tolist()).issubset(set(u["frame_ph"].tolist())))

        orig_voiced = u["f0_hz"][u["vuv"] > 0.5]
        new_voiced = f0_w[vv_w > 0.5]
        self.assertGreater(new_voiced.size, 0)
        # Zero pitch shift: voiced F0 range preserved in Hz, unvoiced remains exact 0
        self.assertGreaterEqual(float(new_voiced.min()), float(orig_voiced.min()) - 1e-4)
        self.assertLessEqual(float(new_voiced.max()), float(orig_voiced.max()) + 1e-4)
        self.assertAlmostEqual(float(new_voiced.mean()), float(orig_voiced.mean()), delta=2.0)
        self.assertTrue(np.all(f0_w[vv_w <= 0.5] == 0.0))

        # Verify evaluate_and_render respects speaking_rate and computes finite metrics
        with tempfile.TemporaryDirectory() as td:
            model = _make_tiny_model(seed=3)
            ev = sf.evaluate_and_render(
                model=model,
                utts=[u],
                out_dir=Path(td),
                device=torch.device("cpu"),
                ode_steps=4,
                speaking_rate=rate,
            )
            row = ev["utterances"][0]
            self.assertEqual(row["pred_frames"], expected_len)
            arr = np.load(row["pred_mel_npy"])
            self.assertEqual(arr.shape, (128, expected_len))
            self.assertTrue(np.isfinite(row["mel_l1"]))
            self.assertGreater(row["rtf"], 0.0)

    def test_export_oof_mels_valid_npy_and_vocoder_index(self) -> None:
        model = _make_tiny_model(seed=4)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wp1 = root / "clip_alpha.wav"
            wp2 = root / "clip_beta.wav"
            write_wav_pcm16(wp1, np.zeros(SAMPLE_RATE // 4, dtype=np.float32), sr=SAMPLE_RATE)
            write_wav_pcm16(wp2, np.zeros(SAMPLE_RATE // 4, dtype=np.float32), sr=SAMPLE_RATE)
            u1 = _make_synthetic_utt("uid_1", n_frames=40, seed=11, wav_path=str(wp1))
            u2 = _make_synthetic_utt("uid_2", n_frames=55, seed=12, wav_path=str(wp2))
            # Duplicate stem test: u3 shares wav stem with u1
            u3 = _make_synthetic_utt("uid_3", n_frames=30, seed=13, wav_path=str(wp1))

            oof_dir = root / "oof"
            summary = sf.export_oof_mels(
                model=model,
                utts=[u1, u2, u3],
                oof_dir=oof_dir,
                device=torch.device("cpu"),
                ode_steps=4,
                solver="euler",
            )
            self.assertEqual(summary["n_exported"], 3)
            self.assertGreater(summary["mean_rtf"], 0.0)
            man_path = oof_dir / "manifest.json"
            self.assertTrue(man_path.is_file())
            man = json.loads(man_path.read_text(encoding="utf-8"))
            self.assertEqual(len(man["entries"]), 3)
            seen_paths = set()
            for ent, expected_t in zip(man["entries"], [40, 55, 30]):
                for field in ("mel_path", "sha256", "wav_path", "stem", "n_mels", "n_frames"):
                    self.assertIn(field, ent)
                p = Path(ent["mel_path"])
                self.assertTrue(p.is_file())
                self.assertNotIn(p, seen_paths)
                seen_paths.add(p)
                arr = np.load(p)
                self.assertEqual(arr.dtype, np.float32)
                self.assertEqual(arr.shape, (128, expected_t))
                self.assertTrue(np.isfinite(arr).all())

            # Direct <stem>.npy naming for train_voxvoc03_128_gan.py --oof-mel-dir
            self.assertTrue((oof_dir / "clip_alpha.npy").is_file())
            self.assertTrue((oof_dir / "clip_beta.npy").is_file())
            self.assertTrue((oof_dir / "clip_alpha_uid_3.npy").is_file())
            # Also confirm manifest.json sha256 matches real WAV bytes
            self.assertEqual(man["entries"][0]["sha256"], sf._file_sha256(wp1))
            self.assertEqual(man["entries"][1]["sha256"], sf._file_sha256(wp2))
            # If soundfile is installed, verify live compatibility with train_voxvoc03_128_gan
            try:
                from train_voxvoc03_128_gan import _load_oof_manifest_index

                by_sha, by_stem = _load_oof_manifest_index(oof_dir)
                self.assertIn("clip_alpha", by_stem)
                self.assertIn("clip_beta", by_stem)
                self.assertGreaterEqual(len(by_sha), 2)
            except ModuleNotFoundError:
                pass

    def test_resume_ckpt_roundtrip_fp32_fp16_and_legacy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            man_train = _write_synthetic_manifest(
                root,
                [
                    ("t1", "spk_a", "train", 0.20),
                    ("t2", "spk_b", "train", 0.22),
                    ("t3", "spk_c", "train", 0.18),
                ],
                manifest_name="train.jsonl",
            )
            man_eval = _write_synthetic_manifest(
                root,
                [("e1", "spk_z", "test_heldout", 0.21)],
                manifest_name="eval.jsonl",
            )
            out1 = root / "run1"
            oof_dir = root / "oof_e2e"
            rc1 = sf.main([
                "--aligned-manifest", str(man_train),
                "--eval-manifest", str(man_eval),
                "--max-utts", "0",
                "--eval-utts", "2",
                "--steps", "3",
                "--batch-size", "2",
                "--warmup-steps", "1",
                "--min-lr", "1e-5",
                "--ema-decay", "0.95",
                "--d-model", "32",
                "--n-heads", "4",
                "--ff-dim", "64",
                "--conv-k", "5",
                "--n-layers", "1",
                "--ode-steps", "4",
                "--solver", "rk2",
                "--cfg-dropout", "0.1",
                "--cfg-scale", "1.2",
                "--log-every", "1",
                "--export-oof-mels", str(oof_dir),
                "--device", "cpu",
                "--out-dir", str(out1),
            ])
            self.assertEqual(rc1, 0)
            rep1 = json.loads((out1 / "overfit_report.json").read_text(encoding="utf-8"))
            for key in (
                "ema_decay", "speaking_rate", "ode_steps", "mean_rtf",
                "mean_mel_l1", "mean_cos_norm", "mean_cos_raw", "loss_history",
                "heldout_eval", "oof_export",
            ):
                self.assertIn(key, rep1)
            self.assertEqual(rep1["n_utts_total"], 3)
            self.assertEqual(rep1["n_speakers"], 3)
            self.assertEqual(rep1["heldout_eval"]["n_utts"], 1)
            self.assertEqual(rep1["oof_export"]["n_exported"], 4)  # 3 train + 1 heldout
            self.assertEqual(len(rep1["loss_history"]), 3)
            self.assertAlmostEqual(rep1["loss_history"][-1]["lr"], 1e-5, places=10)
            self.assertGreater(rep1["mean_rtf"], 0.0)
            self.assertTrue(math.isfinite(rep1["mean_mel_l1"]))

            # Resume from fp32 ckpt to step 5 and save fp16 ckpt
            ckpt1 = out1 / "speech_flow_128.pt"
            out2 = root / "run2_fp16"
            rc2 = sf.main([
                "--aligned-manifest", str(man_train),
                "--resume-ckpt", str(ckpt1),
                "--steps", "5",
                "--batch-size", "2",
                "--ckpt-fp16",
                "--ode-steps", "4",
                "--device", "cpu",
                "--out-dir", str(out2),
            ])
            self.assertEqual(rc2, 0)
            rep2 = json.loads((out2 / "overfit_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep2["start_step"], 3)
            self.assertEqual(rep2["steps"], 5)
            ckpt2 = out2 / "speech_flow_128.pt"
            self.assertLess(ckpt2.stat().st_size, ckpt1.stat().st_size)

            # Verify fp16 checkpoint keeps norm buffers in float32 and evaluates cleanly
            raw2 = sf.load_checkpoint(ckpt2, torch.device("cpu"))
            self.assertEqual(raw2["model"]["mel_mean"].dtype, torch.float32)
            self.assertEqual(raw2["model"]["out_proj.weight"].dtype, torch.float16)
            self.assertEqual(raw2["ema_model"]["out_proj.weight"].dtype, torch.float16)

            out3 = root / "run3_eval_fp16"
            rc3 = sf.main([
                "--aligned-manifest", str(man_train),
                "--resume-ckpt", str(ckpt2),
                "--eval-only",
                "--ode-steps", "4",
                "--device", "cpu",
                "--out-dir", str(out3),
            ])
            self.assertEqual(rc3, 0)
            rep3 = json.loads((out3 / "overfit_report.json").read_text(encoding="utf-8"))
            self.assertGreater(rep3["mean_rtf"], 0.0)
            self.assertTrue(math.isfinite(rep3["mean_mel_l1"]))

            # Legacy checkpoint (no ema_model key) loads cleanly
            legacy_ckpt = root / "legacy.pt"
            legacy_payload = {k: v for k, v in raw2.items() if k != "ema_model"}
            torch.save(legacy_payload, legacy_ckpt)
            out4 = root / "run4_legacy"
            rc4 = sf.main([
                "--aligned-manifest", str(man_train),
                "--resume-ckpt", str(legacy_ckpt),
                "--eval-only",
                "--ode-steps", "4",
                "--device", "cpu",
                "--out-dir", str(out4),
            ])
            self.assertEqual(rc4, 0)

    def test_streaming_norm_stats_matches_exact_concat(self) -> None:
        utts = [
            _make_synthetic_utt("a", n_frames=37, seed=21),
            _make_synthetic_utt("b", n_frames=83, seed=22),
            _make_synthetic_utt("c", n_frames=19, seed=23),
        ]
        m_mean, m_std, e_mean, e_std = sf.compute_norm_stats(utts)
        cat_m = np.concatenate([u["mel"] for u in utts], axis=1)
        cat_e = np.concatenate([u["energy"] for u in utts], axis=0)
        np.testing.assert_allclose(m_mean, cat_m.mean(axis=1), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(m_std, np.maximum(cat_m.std(axis=1), 0.1), atol=1e-5, rtol=1e-5)
        self.assertAlmostEqual(e_mean, float(cat_e.mean()), places=5)
        self.assertAlmostEqual(e_std, max(float(cat_e.std()), 0.1), places=5)

    def test_zero_variance_norm_guard_uses_unit_scale(self) -> None:
        model = _make_tiny_model(seed=31)
        with torch.no_grad():
            model.mel_mean.fill_(0.5)
            model.mel_std.fill_(1.0)
            model.mel_std[0] = 0.0
            model.mel_std[1] = 1e-5
            model.energy_mean.fill_(1.5)
            model.energy_std.fill_(0.0)

        mel = torch.full((1, 128, 4), 2.5, dtype=torch.float32)
        norm = model.normalize_mel(mel)
        self.assertTrue(torch.all(torch.isfinite(norm)))
        torch.testing.assert_close(norm[0, 0], torch.full((4,), 2.0))
        torch.testing.assert_close(norm[0, 1], torch.full((4,), 2.0))

        cond = model.build_cond(
            frame_ph=torch.zeros((1, 4), dtype=torch.long),
            frame_st=torch.zeros((1, 4), dtype=torch.long),
            speaker_emb=torch.ones((1, DEFAULT_SPEAKER_DIM), dtype=torch.float32),
            f0_hz=torch.full((1, 4), 220.0, dtype=torch.float32),
            vuv=torch.ones((1, 4), dtype=torch.float32),
            energy=torch.full((1, 4), 2.5, dtype=torch.float32),
        )
        # Last scalar is (2.5 - 1.5) / 1.0 == 1.0 (not 10000.0 from clamping to 1e-4)
        torch.testing.assert_close(cond[0, :, -1], torch.full((4,), 1.0))

    def test_periodic_checkpoint_save_every(self) -> None:
        from unittest.mock import patch

        saved_steps: list[int] = []
        orig_save = sf.save_checkpoint

        def _spy_save(*args, **kwargs):
            step = kwargs["step"] if "step" in kwargs else args[3]
            saved_steps.append(int(step))
            return orig_save(*args, **kwargs)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            man = _write_synthetic_manifest(root, [("u_ckpt", "spk_a", "train", 0.25)])
            out_dir = root / "out_periodic"
            with patch.object(sf, "save_checkpoint", side_effect=_spy_save):
                rc = sf.main([
                    "--aligned-manifest", str(man),
                    "--steps", "4",
                    "--save-every", "2",
                    "--batch-size", "1",
                    "--eval-utts", "1",
                    "--ode-steps", "2",
                    "--device", "cpu",
                    "--out-dir", str(out_dir),
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(saved_steps, [2, 4])

    def test_amp_t4_fp16_fallback_and_scaler(self) -> None:
        from unittest.mock import patch
        import train_ursula_uni_speech_cuda as uni

        cuda_dev = torch.device("cuda")
        with patch.object(torch.cuda, "is_bf16_supported", return_value=False):
            # Legacy caller without scaler remains safe fp32 nullcontext
            legacy_ctx = uni.make_autocast_ctx(cuda_dev, True)
            self.assertEqual(type(legacy_ctx).__name__, "nullcontext")
            # Opt-in fp16 caller gets float16 autocast + enabled GradScaler
            fp16_ctx = uni.make_autocast_ctx(cuda_dev, True, allow_fp16=True)
            self.assertEqual(fp16_ctx.fast_dtype, torch.float16)
            if torch.cuda.is_available():
                scaler = uni.make_grad_scaler(cuda_dev, True)
                self.assertIsNotNone(scaler)
                self.assertTrue(scaler.is_enabled())
            else:
                with patch.object(torch.amp, "GradScaler", return_value="fake-scaler") as mock_gs:
                    scaler = uni.make_grad_scaler(cuda_dev, True)
                    self.assertEqual(scaler, "fake-scaler")
                    mock_gs.assert_called_once_with("cuda", enabled=True)

        with patch.object(torch.cuda, "is_bf16_supported", return_value=True):
            bf16_ctx = uni.make_autocast_ctx(cuda_dev, True, allow_fp16=True)
            self.assertEqual(bf16_ctx.fast_dtype, torch.bfloat16)
            self.assertIsNone(uni.make_grad_scaler(cuda_dev, True))

        # Emulated-only bf16 (Tesla T4 sm_75 on PyTorch >=2.3) must take fp16 + GradScaler path.
        def _fake_t4_bf16(*, including_emulation: bool = True) -> bool:
            return bool(including_emulation)

        with patch.object(torch.cuda, "is_bf16_supported", side_effect=_fake_t4_bf16):
            fp16_t4_ctx = uni.make_autocast_ctx(cuda_dev, True, allow_fp16=True)
            self.assertEqual(fp16_t4_ctx.fast_dtype, torch.float16)
            if torch.cuda.is_available():
                self.assertIsNotNone(uni.make_grad_scaler(cuda_dev, True))
            else:
                with patch.object(torch.amp, "GradScaler", return_value="fake-t4-scaler") as mock_gs:
                    self.assertEqual(uni.make_grad_scaler(cuda_dev, True), "fake-t4-scaler")
                    mock_gs.assert_called_once_with("cuda", enabled=True)

        # Older PyTorch without including_emulation kwarg falls back cleanly on TypeError.
        def _legacy_bf16() -> bool:
            return False

        with patch.object(torch.cuda, "is_bf16_supported", side_effect=_legacy_bf16):
            self.assertEqual(uni.make_autocast_ctx(cuda_dev, True, allow_fp16=True).fast_dtype, torch.float16)

    def test_cfg_dropout_default_and_meanflow_2step_and_midpoint(self) -> None:
        args = sf.build_arg_parser().parse_args(["--aligned-manifest", "dummy.jsonl"])
        self.assertAlmostEqual(args.cfg_dropout, 0.1, places=6)
        self.assertEqual(args.vocoder_backend, "auto")

        model = _make_tiny_model(seed=41).eval()
        u = _make_synthetic_utt("mf_utt", n_frames=32, seed=42)
        ph = torch.from_numpy(u["frame_ph"])[None]
        st = torch.from_numpy(u["frame_st"])[None]
        sp = torch.from_numpy(u["speaker_emb"])[None]
        f0 = torch.from_numpy(u["f0_hz"])[None]
        vv = torch.from_numpy(u["vuv"])[None]
        en = torch.from_numpy(u["energy"])[None]

        # Batched CFG matches sequential cond/uncond formula identically
        cond = model.build_cond(ph, st, sp, f0, vv, en)
        x_t = torch.randn((1, 128, 32))
        t_t = torch.full((1,), 0.3, dtype=torch.float32)
        v_batched = model._predict_velocity_cfg(x_t, t_t, cond, cfg_scale=1.7)
        v_c = model.predict_velocity(x_t, t_t, cond).float()
        v_u = model.predict_velocity(x_t, t_t, torch.zeros_like(cond)).float()
        torch.testing.assert_close(v_batched, v_u + 1.7 * (v_c - v_u), atol=1e-5, rtol=1e-5)

        # midpoint alias matches rk2 bit-for-bit; meanflow_2step runs exact 2-step uniform grid
        out_rk2 = model.sample_sway(ph, st, sp, f0, vv, en, steps=2, solver="rk2", seed=77, cfg_scale=1.5)
        out_mid = model.sample_sway(ph, st, sp, f0, vv, en, steps=2, solver="midpoint", seed=77, cfg_scale=1.5)
        out_mf = model.sample_sway(ph, st, sp, f0, vv, en, steps=2, solver="meanflow_2step", seed=77, cfg_scale=1.0)
        torch.testing.assert_close(out_rk2, out_mid, atol=1e-6, rtol=1e-6)
        self.assertEqual(out_mf.shape, (1, 128, 32))
        self.assertTrue(torch.isfinite(out_mf).all())

        # MeanFlow straightening loss returns finite positive mf_mse and trains cleanly
        mel = torch.from_numpy(u["mel"])[None]
        mask = torch.ones((1, 32), dtype=torch.bool)
        loss, comps = model.flow_loss(
            mel, ph, st, sp, f0, vv, en, mask, cfg_dropout=0.1, meanflow_weight=0.5, meanflow_dt=0.5
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(comps["mf_mse"], 0.0)
        self.assertAlmostEqual(
            comps["total"],
            comps["v_mse"] + 0.25 * comps["v_l1"] + 0.25 * comps["x1_l1"] + 0.5 * comps["mf_mse"],
            places=5,
        )

    def test_griffin_lim_128_and_causal_wavehax_128_vocoding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            man = _write_synthetic_manifest(root, [("v1", "spk_a", "train", 0.16)])
            utts = sf.load_aligned_utterances(man, max_utts=1, require_speaker_emb=True)
            model = _make_tiny_model(seed=51).eval()

            # 1. Default auto -> griffin_lim_128_fgl writes real WAV with voc_ms > 0
            ev_gl = sf.evaluate_and_render(
                model=model,
                utts=utts,
                out_dir=root / "gl_out",
                device=torch.device("cpu"),
                ode_steps=2,
                solver="meanflow_2step",
                vocoder_backend="auto",
                gl_iters=4,
            )
            self.assertEqual(ev_gl["vocoder_backend"], "griffin_lim_128_fgl")
            self.assertEqual(ev_gl["nfe"], 2)
            row_gl = ev_gl["utterances"][0]
            self.assertGreater(row_gl["voc_ms"], 0.0)
            self.assertTrue(Path(row_gl["pred_wav"]).is_file())
            self.assertGreater(Path(row_gl["pred_wav"]).stat().st_size, 1000)

            # 2. CausalWavehax128Vocoder strict causality (future perturbation has zero effect on past)
            voc = sf.CausalWavehax128Vocoder(dim=32, n_blocks=2, dilations=(1, 2)).eval()
            m_a = torch.from_numpy(utts[0]["mel"])[None]
            f_a = torch.from_numpy(utts[0]["f0_hz"])[None]
            m_b = m_a.clone()
            f_b = f_a.clone()
            cut = m_a.shape[2] // 2
            m_b[:, :, cut:] += 5.0
            f_b[:, cut:] += 100.0
            with torch.no_grad():
                s_a = voc.forward_spec(m_a, f_a)
                s_b = voc.forward_spec(m_b, f_b)
            torch.testing.assert_close(s_a[:, :, :cut], s_b[:, :, :cut], atol=1e-6, rtol=1e-6)

            # 3. Fit CausalWavehax128 briefly and verify real WAV export with voc_ms > 0
            wh_ckpt = root / "wh128.pt"
            sf.fit_causal_wavehax128(
                utts=utts, out_ckpt=wh_ckpt, device=torch.device("cpu"),
                steps=2, batch_size=1, crop_frames=16, dim=32, n_blocks=2,
            )
            self.assertTrue(wh_ckpt.is_file())
            ev_wh = sf.evaluate_and_render(
                model=model,
                utts=utts,
                out_dir=root / "wh_out",
                device=torch.device("cpu"),
                ode_steps=2,
                solver="meanflow_2step",
                vocoder_backend="wavehax128",
                wavehax128_ckpt=str(wh_ckpt),
            )
            self.assertEqual(ev_wh["vocoder_backend"], "causal_wavehax_128_istft")
            row_wh = ev_wh["utterances"][0]
            self.assertGreater(row_wh["voc_ms"], 0.0)
            self.assertTrue(Path(row_wh["pred_wav"]).is_file())
            self.assertGreater(Path(row_wh["pred_wav"]).stat().st_size, 1000)

            # 4. Short-frame Griffin-Lim edge case (T=2 <= stft_pad)
            gl_tiny = sf.Mel128GriffinLimVocoder(nmf_iters=2, gl_iters=2).eval()
            w_tiny = gl_tiny(torch.zeros((1, 128, 2)))
            self.assertEqual(w_tiny.shape, (1, 2 * HOP_LENGTH))
            self.assertTrue(torch.isfinite(w_tiny).all())

    def test_ct13b_channel_dropout_flags_and_invariance(self) -> None:
        parser = sf.build_arg_parser()
        dflt = parser.parse_args(["--aligned-manifest", "a.jsonl"])
        self.assertEqual(dflt.p_drop_energy, 0.0)
        self.assertEqual(dflt.p_drop_f0vuv, 0.0)
        ct13b = parser.parse_args([
            "--aligned-manifest", "a.jsonl", "--p-drop-energy", "1.0", "--p-drop-f0vuv", "0.25",
        ])
        self.assertEqual(ct13b.p_drop_energy, 1.0)
        self.assertEqual(ct13b.p_drop_f0vuv, 0.25)

        torch.manual_seed(0)
        model = sf.SpeechFlow128Conformer(
            n_mels=128, d_model=32, n_heads=2, ff_dim=64, conv_k=5, n_layers=1
        ).eval()
        B, T = 2, 12
        mel = torch.randn(B, 128, T)
        ph = torch.randint(0, 40, (B, T))
        st = torch.zeros(B, T, dtype=torch.long)
        spk = torch.randn(B, 256)
        mask = torch.ones(B, T, dtype=torch.bool)
        torch.manual_seed(123)
        loss_a, _ = model.flow_loss(
            mel, ph, st, spk, torch.full((B, T), 120.0), torch.ones(B, T),
            torch.full((B, T), -4.0), mask, cfg_dropout=0.0,
            p_drop_energy=1.0, p_drop_f0vuv=1.0,
        )
        torch.manual_seed(123)
        loss_b, _ = model.flow_loss(
            mel, ph, st, spk, torch.full((B, T), 350.0), torch.zeros(B, T),
            torch.full((B, T), -11.0), mask, cfg_dropout=0.0,
            p_drop_energy=1.0, p_drop_f0vuv=1.0,
        )
        torch.testing.assert_close(loss_a, loss_b, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
