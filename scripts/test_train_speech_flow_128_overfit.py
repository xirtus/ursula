#!/usr/bin/env python3
"""Unit tests for the upgraded SpeechFlow128Conformer multi-speaker trainer."""

from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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

    def test_speaker_balanced_sampling_uniform_across_speakers(self) -> None:
        utts = [_make_synthetic_utt(f"pro_{i:02d}", n_frames=24, seed=100 + i, speaker_id="spk_prolific") for i in range(20)]
        utts.append(_make_synthetic_utt("rare_a", n_frames=24, seed=200, speaker_id="spk_rare_a"))
        utts.append(_make_synthetic_utt("rare_b", n_frames=24, seed=201, speaker_id="spk_rare_b"))
        emb_to_spk = {tuple(np.round(u["speaker_emb"][:4], 5)): u["speaker_id"] for u in utts}
        buckets = sf.build_speaker_buckets(utts)
        self.assertEqual(len(buckets), 3)

        rng = np.random.default_rng(123)
        batch_bal = sf.sample_matched_batch(
            utts, batch_size=600, max_crop_frames=24, rng=rng,
            speaker_balanced=True, speaker_buckets=buckets,
        )
        counts_bal = {"spk_prolific": 0, "spk_rare_a": 0, "spk_rare_b": 0}
        for row in batch_bal["speaker_emb"].numpy():
            counts_bal[emb_to_spk[tuple(np.round(row[:4], 5))]] += 1
        # Expected ~200 per speaker (1/3 of 600)
        for spk, cnt in counts_bal.items():
            self.assertGreater(cnt, 150, f"Balanced count too low for {spk}: {counts_bal}")
            self.assertLess(cnt, 250, f"Balanced count too high for {spk}: {counts_bal}")

        # Unbalanced baseline should be dominated by spk_prolific (20/22 ~= 91%)
        batch_raw = sf.sample_matched_batch(
            utts, batch_size=600, max_crop_frames=24, rng=np.random.default_rng(123),
            speaker_balanced=False,
        )
        pro_raw = sum(
            1 for row in batch_raw["speaker_emb"].numpy()
            if emb_to_spk[tuple(np.round(row[:4], 5))] == "spk_prolific"
        )
        self.assertGreater(pro_raw, 480)

    def test_mel_norm_clip_clamps_targets_and_ode_outputs(self) -> None:
        model = _make_tiny_model(seed=9)
        with torch.no_grad():
            model.mel_mean.fill_(-4.0)
            model.mel_std.fill_(1.5)
            # Force explosive velocity prediction so ODE tries to blow up
            model.out_proj.bias.fill_(100.0)

        extreme = torch.zeros((2, 128, 12), dtype=torch.float32)
        extreme[0, 0, :] = 100.0
        extreme[1, 5, :] = -120.0
        z_default = model.normalize_mel(extreme)
        self.assertLessEqual(float(z_default.max()), 5.0)
        self.assertGreaterEqual(float(z_default.min()), -5.0)
        z_tight = model.normalize_mel(extreme, clip=2.5)
        self.assertLessEqual(float(z_tight.max()), 2.5)
        self.assertGreaterEqual(float(z_tight.min()), -2.5)
        z_unclamped = model.normalize_mel(extreme, clip=0.0)
        self.assertGreater(float(z_unclamped.max()), 50.0)
        self.assertLess(float(z_unclamped.min()), -50.0)

        u = _make_synthetic_utt("clip_u", n_frames=16, seed=31)
        for solver in ("euler", "rk2"):
            pred = model.sample_sway(
                torch.from_numpy(u["frame_ph"])[None],
                torch.from_numpy(u["frame_st"])[None],
                torch.from_numpy(u["speaker_emb"])[None],
                torch.from_numpy(u["f0_hz"])[None],
                torch.from_numpy(u["vuv"])[None],
                torch.from_numpy(u["energy"])[None],
                steps=4, solver=solver, seed=55, mel_norm_clip=3.5,
            )
            pred_norm = (pred - model.mel_mean[None, :, None]) / model.mel_std[None, :, None]
            self.assertLessEqual(float(pred_norm.max()), 3.5 + 1e-5)
            self.assertGreaterEqual(float(pred_norm.min()), -3.5 - 1e-5)

        with self.assertRaises(ValueError):
            sf.SpeechFlow128Conformer(n_mels=128, d_model=32, n_heads=4, ff_dim=64, conv_k=5, n_layers=1, mel_norm_clip=-1.0)

    def test_amp_mode_resolution_and_autocast_ctx(self) -> None:
        cpu = torch.device("cpu")
        self.assertEqual(sf.resolve_amp_mode(cpu, amp="auto", bf16=False), "none")
        self.assertEqual(sf.resolve_amp_mode(cpu, amp="none", bf16=True), "none")
        self.assertEqual(sf.resolve_amp_mode(cpu, amp="fp16", bf16=False), "none")
        self.assertEqual(sf.resolve_amp_mode(cpu, amp="bf16", bf16=False), "bf16")
        self.assertEqual(sf.resolve_amp_mode(cpu, amp="auto", bf16=True), "bf16")
        self.assertIsNone(sf.make_grad_scaler(cpu, "fp16"))
        with self.assertRaises(ValueError):
            sf.resolve_amp_mode(cpu, amp="bogus")

        # Autocast contexts enter/exit safely on CPU without crashing
        m = _make_tiny_model(seed=10)
        u = _make_synthetic_utt("amp_u", n_frames=12, seed=41)
        for mode in ("none", "fp16", "bf16"):
            with sf.make_amp_autocast_ctx(cpu, mode):
                loss, _ = m.flow_loss(
                    torch.from_numpy(u["mel"])[None],
                    torch.from_numpy(u["frame_ph"])[None],
                    torch.from_numpy(u["frame_st"])[None],
                    torch.from_numpy(u["speaker_emb"])[None],
                    torch.from_numpy(u["f0_hz"])[None],
                    torch.from_numpy(u["vuv"])[None],
                    torch.from_numpy(u["energy"])[None],
                    torch.ones((1, 12), dtype=torch.bool),
                )
            self.assertTrue(torch.isfinite(loss))

        # Mock CUDA Ampere+ (bf16 supported) vs T4 (bf16 not supported -> fp16)
        cuda = torch.device("cuda", 0)
        with mock.patch("torch.cuda.is_available", return_value=True), \
             mock.patch("torch.cuda.is_bf16_supported", return_value=True):
            self.assertEqual(sf.resolve_amp_mode(cuda, amp="auto"), "bf16")
            self.assertEqual(sf.resolve_amp_mode(cuda, amp="fp16"), "fp16")
            self.assertEqual(sf.resolve_amp_mode(cuda, amp="bf16"), "bf16")
            self.assertEqual(sf.resolve_amp_mode(cuda, amp="none"), "none")
        with mock.patch("torch.cuda.is_available", return_value=True), \
             mock.patch("torch.cuda.is_bf16_supported", return_value=False):
            self.assertEqual(sf.resolve_amp_mode(cuda, amp="auto"), "fp16")
            self.assertEqual(sf.resolve_amp_mode(cuda, amp="bf16"), "none")
            self.assertEqual(sf.resolve_amp_mode(cuda, amp="fp16"), "fp16")

    def test_spkflow1_export_reload_roundtrip_and_tamper_detection(self) -> None:
        torch.manual_seed(77)
        model = sf.SpeechFlow128Conformer(
            n_mels=128,
            vocab_size=42,
            n_stress=4,
            speaker_dim=256,
            d_model=32,
            n_heads=4,
            ff_dim=64,
            conv_k=5,
            n_layers=2,
        ).eval()
        with torch.no_grad():
            model.mel_mean.copy_(torch.randn(128) * 0.5 - 4.0)
            model.mel_std.copy_(torch.rand(128) * 0.7 + 0.5)
            model.energy_mean.fill_(-3.2)
            model.energy_std.fill_(1.1)
            model.out_proj.weight.copy_(torch.randn_like(model.out_proj.weight) * 0.05)
            model.out_proj.bias.copy_(torch.randn_like(model.out_proj.bias) * 0.05)

        with tempfile.TemporaryDirectory() as td:
            bin_path = Path(td) / "model.spkflow1.bin"
            meta = sf.export_spkflow1_bin(model, bin_path, write_sha256=True)
            expected_bytes = sf.compute_expected_spkflow1_bytes(
                vocab_size=42, n_stress=4, speaker_dim=256,
                d_model=32, ff_dim=64, conv_k=5, n_layers=2, n_mels=128,
            )
            self.assertEqual(meta["file_size_bytes"], expected_bytes)
            self.assertEqual(bin_path.stat().st_size, expected_bytes)
            self.assertTrue((Path(td) / "model.spkflow1.bin.sha256").is_file())
            self.assertEqual(meta["tensor_count"], 16 + 22 * 2)

            raw = bin_path.read_bytes()
            self.assertEqual(sf.SPKFLOW1_HEADER_BYTES, 56)
            hdr = struct.unpack_from(sf.SPKFLOW1_HEADER_FMT, raw, 0)
            self.assertEqual(hdr[0], b"SPKFLOW1")
            self.assertEqual(hdr[1:], (42, 4, 256, 32, 4, 64, 5, 2, 128, SAMPLE_RATE, HOP_LENGTH, 0))

            reloaded = sf.load_spkflow1_bin(bin_path, verify_sidecar=True, device="cpu")
            # Confirm norm buffers & biases are exact fp32, weights match fp16 quantization bit-for-bit
            torch.testing.assert_close(reloaded.mel_mean, model.mel_mean, atol=0.0, rtol=0.0)
            torch.testing.assert_close(reloaded.mel_std, model.mel_std, atol=0.0, rtol=0.0)
            torch.testing.assert_close(reloaded.energy_mean, model.energy_mean, atol=0.0, rtol=0.0)
            torch.testing.assert_close(reloaded.energy_std, model.energy_std, atol=0.0, rtol=0.0)
            torch.testing.assert_close(reloaded.out_proj.bias, model.out_proj.bias, atol=0.0, rtol=0.0)
            torch.testing.assert_close(
                reloaded.out_proj.weight,
                model.out_proj.weight.to(torch.float16).to(torch.float32),
                atol=0.0,
                rtol=0.0,
            )

            u = _make_synthetic_utt("rt_u", n_frames=9, seed=99)
            with torch.no_grad():
                def _run_v(m: sf.SpeechFlow128Conformer) -> torch.Tensor:
                    cond = m.build_cond(
                        torch.from_numpy(u["frame_ph"])[None],
                        torch.from_numpy(u["frame_st"])[None],
                        torch.from_numpy(u["speaker_emb"])[None],
                        torch.from_numpy(u["f0_hz"])[None],
                        torch.from_numpy(u["vuv"])[None],
                        torch.from_numpy(u["energy"])[None],
                    )
                    return m.predict_velocity(torch.zeros((1, 128, 9)), torch.tensor([0.4]), cond)
                v_orig = _run_v(model)
                v_rel = _run_v(reloaded)
            max_diff = float((v_orig - v_rel).abs().max().item())
            self.assertLess(max_diff, 1e-3)

            # Tamper checks: payload byte, header byte, footer byte, and sidecar file
            for pos in (12, 100, len(raw) - 1):
                tampered = bytearray(raw)
                tampered[pos] ^= 0x01
                bad = Path(td) / f"bad_{pos}.bin"
                bad.write_bytes(bytes(tampered))
                with self.assertRaises(ValueError):
                    sf.load_spkflow1_bin(bad, verify_sidecar=False)

            sidecar = Path(td) / "model.spkflow1.bin.sha256"
            sidecar.write_text("0" * 64 + "  model.spkflow1.bin\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                sf.load_spkflow1_bin(bin_path, verify_sidecar=True)

    def test_export_parity_fixture_standalone_cli_and_schema(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fix_dir = root / "fixture"
            rc = sf.main(["--export-parity-fixture", str(fix_dir), "--seed", "2026"])
            self.assertEqual(rc, 0)

            bin_p = fix_dir / "spkflow1_fixture.bin"
            sha_p = fix_dir / "spkflow1_fixture.bin.sha256"
            json_p = fix_dir / "spkflow1_fixture.json"
            self.assertTrue(bin_p.is_file())
            self.assertTrue(sha_p.is_file())
            self.assertTrue(json_p.is_file())

            doc = json.loads(json_p.read_text(encoding="utf-8"))
            self.assertEqual(doc["schema"], "spkflow1_parity_fixture_v1")
            self.assertEqual(doc["magic"], "SPKFLOW1")
            self.assertEqual(doc["bin_file"], "spkflow1_fixture.bin")
            self.assertEqual(doc["file_size_bytes"], bin_p.stat().st_size)
            self.assertEqual(doc["sha256"], sf._file_sha256(bin_p))

            inp = doc["inputs"]
            T = len(inp["frame_ph"])
            self.assertEqual(T, 7)
            self.assertEqual(len(inp["frame_st"]), T)
            self.assertEqual(len(inp["speaker_emb"]), doc["header"]["speaker_dim"])
            self.assertEqual(len(inp["f0_hz"]), T)
            self.assertEqual(len(inp["vuv"]), T)
            self.assertEqual(len(inp["energy"]), T)
            self.assertIn(0.0, inp["vuv"])
            self.assertIn(1.0, inp["vuv"])
            x_t = np.asarray(inp["x_t"], dtype=np.float32)
            v_exp = np.asarray(doc["expected"]["v_pred"], dtype=np.float32)
            self.assertEqual(x_t.shape, (128, T))
            self.assertEqual(v_exp.shape, (128, T))
            self.assertGreater(float(np.abs(v_exp).max()), 1e-3)

            reloaded = sf.load_spkflow1_bin(bin_p, verify_sidecar=True, device="cpu")
            with torch.no_grad():
                cond = reloaded.build_cond(
                    torch.tensor([inp["frame_ph"]], dtype=torch.long),
                    torch.tensor([inp["frame_st"]], dtype=torch.long),
                    torch.tensor([inp["speaker_emb"]], dtype=torch.float32),
                    torch.tensor([inp["f0_hz"]], dtype=torch.float32),
                    torch.tensor([inp["vuv"]], dtype=torch.float32),
                    torch.tensor([inp["energy"]], dtype=torch.float32),
                )
                v_got = reloaded.predict_velocity(
                    torch.from_numpy(x_t)[None],
                    torch.tensor([inp["t_scalar"]], dtype=torch.float32),
                    cond,
                )[0].numpy()
            np.testing.assert_allclose(v_got, v_exp, atol=1e-6, rtol=1e-6)

            # Also test CLI --speaker-balanced --mel-norm-clip --amp auto --export-bin end-to-end
            man = _write_synthetic_manifest(
                root,
                [
                    ("b1", "spk_a", "train", 0.20),
                    ("b2", "spk_a", "train", 0.20),
                    ("b3", "spk_b", "train", 0.20),
                ],
                manifest_name="bal.jsonl",
            )
            out_dir = root / "cli_out"
            out_bin = root / "cli_out" / "exported.spkflow1.bin"
            rc2 = sf.main([
                "--aligned-manifest", str(man),
                "--steps", "2",
                "--batch-size", "2",
                "--d-model", "32",
                "--n-heads", "4",
                "--ff-dim", "64",
                "--conv-k", "5",
                "--n-layers", "1",
                "--mel-norm-clip", "4.5",
                "--speaker-balanced",
                "--amp", "auto",
                "--ode-steps", "4",
                "--export-bin", str(out_bin),
                "--device", "cpu",
                "--out-dir", str(out_dir),
            ])
            self.assertEqual(rc2, 0)
            self.assertTrue(out_bin.is_file())
            rep = json.loads((out_dir / "overfit_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["amp_mode"], "none")
            self.assertEqual(rep["mel_norm_clip"], 4.5)
            self.assertTrue(rep["speaker_balanced"])
            self.assertEqual(rep["bin_export"]["magic"], "SPKFLOW1")
            sf.load_spkflow1_bin(out_bin, verify_sidecar=True)


if __name__ == "__main__":
    unittest.main()
