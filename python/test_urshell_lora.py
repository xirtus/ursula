#!/usr/bin/env python3
"""Unit tests for `python/train_urshell_lora.py` (URSLORA1 + URSHELL1 + VOXVOC02 LoRA).

Runs cleanly under BOTH:
  - `uv run --with numpy python3 python/test_urshell_lora.py` (pure NumPy + stdlib)
  - `uv run --with torch --with numpy python3 python/test_urshell_lora.py` (+ full PyTorch MPS/CUDA/CPU tests)
"""

from __future__ import annotations

import copy
import json
import py_compile
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_urshell_lora as lora  # noqa: E402

try:
    import torch
except ImportError:
    torch = None  # type: ignore


def _make_synthetic_urshell() -> dict:
    obj = {
        "schema": "ursula/shell/v1",
        "format": "URSHELL1",
        "name": "Test LoRA Voice",
        "source_sr": 48000,
        "source_duration_sec": 2.5,
        "fingerprint": {
            "f0_median_hz": 261.63,
            "f0_min_hz": 220.0,
            "f0_max_hz": 329.63,
            "spectral_tilt_db_per_oct": -5.25,
            "e_ih_flatness": 0.215,
            "e_ih_tilt_db_per_oct": -6.1,
            "hnr_voiced_db": 18.4,
            "zcr_hz": 1240.5,
            "bands_db": {
                "lt_200_hz": -32.1,
                "b_200_1k_hz": -4.2,
                "b_1k_3k_hz": -11.5,
                "b_3k_6k_hz": -16.8,
                "b_6k_10k_hz": -22.3,
                "b_10k_16k_hz": -29.4,
                "gt_16k_hz": -41.0,
            },
        },
        "singer_blend": [
            {"singer_id": 0, "singer_slug": "natalie_2", "weight": 0.5},
            {"singer_id": 4, "singer_slug": "mo_xu", "weight": 0.5},
        ],
        "sliders": {
            "air": 0.35,
            "breath": 0.25,
            "brightness": 0.15,
            "chest": 0.0,
            "clean_studio": 1.0,
            "flip": 0.0,
            "formant_shift_st": 0.0,
            "fry": 0.0,
            "gain_db": 0.0,
            "mode": "bright",
            "refine_sigma": 0.08,
            "refine_steps": 0,
            "scoop": 0.25,
            "stereo_width": 0.0,
            "tension": 0.2,
            "vibrato_depth": 0.3,
            "vibrato_rate_hz": 5.2,
        },
        "lora_blocks": [],
    }
    obj["integrity_sha256"] = lora.compute_urshell_integrity_sha256(obj)
    return obj


def _write_test_wav(path: Path, sr: int = 48000, dur_sec: float = 0.75, f0_hz: float = 220.0) -> None:
    n = int(sr * dur_sec)
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = np.zeros(n, dtype=np.float64)
    for k in range(1, 12):
        sig += (1.0 / (k ** 1.2)) * np.sin(2.0 * np.pi * k * f0_hz * t)
    rng = np.random.default_rng(7)
    sig += 0.02 * rng.standard_normal(n)
    sig = np.clip(sig * 0.25, -0.95, 0.95)
    pcm = np.round(sig * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class TestURShellLoRA(unittest.TestCase):
    def test_01_py_compile(self) -> None:
        py_compile.compile(str(SCRIPT_DIR / "train_urshell_lora.py"), doraise=True)
        py_compile.compile(str(SCRIPT_DIR / "test_urshell_lora.py"), doraise=True)

    def test_02_param_count_and_fp16_payload_budget(self) -> None:
        # Full 10-block VOXVOC02 ConvNeXt pw1+pw2 @ r=16:
        # 10 blocks * 2 layers * (384 + 1152) * 16 = 491,520 params = 983,040 B FP16 (960.00 KiB)
        params_10_r16 = lora.compute_lora_param_count(n_blocks=10, dim=384, hidden_dim=1152, rank=16)
        self.assertEqual(params_10_r16, 491_520)
        size_10_r16 = lora.compute_urslora1_size_bytes(n_blocks=10, dim=384, hidden_dim=1152, rank=16)
        self.assertEqual(size_10_r16, 40 + 20 * 16 + 491_520 * 2 + 32)
        self.assertLessEqual(size_10_r16, 1024 * 1024)  # < 1 MiB for all 10 blocks @ r=16

        # Ultra-compact <200 KiB modes:
        # (a) 2-block r=16 (192.13 KiB <= 220 KiB)
        size_2_r16 = lora.compute_urslora1_size_bytes(n_blocks=2, dim=384, hidden_dim=1152, rank=16)
        self.assertLessEqual(size_2_r16, 220 * 1024)
        # (b) 10-block r=3 (180.38 KiB <= 220 KiB)
        size_10_r3 = lora.compute_urslora1_size_bytes(n_blocks=10, dim=384, hidden_dim=1152, rank=3)
        self.assertLessEqual(size_10_r3, 220 * 1024)

    def test_03_urslora1_pack_unpack_roundtrip_and_tamper_detection(self) -> None:
        rng = np.random.default_rng(123)
        rank = 16
        alpha = 16.0
        records = []
        for b in range(10):
            records.append(
                lora.LoRAAdapterRecord(
                    block_idx=b,
                    layer_id=lora.LAYER_PWCONV1,
                    in_features=384,
                    out_features=1152,
                    lora_a=rng.standard_normal((rank, 384)).astype(np.float16),
                    lora_b=np.zeros((1152, rank), dtype=np.float16),
                )
            )
            records.append(
                lora.LoRAAdapterRecord(
                    block_idx=b,
                    layer_id=lora.LAYER_PWCONV2,
                    in_features=1152,
                    out_features=384,
                    lora_a=rng.standard_normal((rank, 1152)).astype(np.float16),
                    lora_b=rng.standard_normal((384, rank)).astype(np.float16),
                )
            )

        blob = lora.pack_urslora1_bytes(records, rank=rank, alpha=alpha)
        expected_size = lora.compute_urslora1_size_bytes(n_blocks=10, dim=384, hidden_dim=1152, rank=16)
        self.assertEqual(len(blob), expected_size)

        meta, decoded = lora.unpack_urslora1_bytes(blob)
        self.assertEqual(meta["magic"], "URSLORA1")
        self.assertEqual(meta["rank"], 16)
        self.assertAlmostEqual(meta["alpha"], 16.0, places=5)
        self.assertEqual(meta["n_adapters"], 20)
        self.assertEqual(len(decoded), 20)
        for orig, dec in zip(records, decoded):
            self.assertEqual((orig.block_idx, orig.layer_id), (dec.block_idx, dec.layer_id))
            np.testing.assert_array_equal(orig.lora_a, dec.lora_a)
            np.testing.assert_array_equal(orig.lora_b, dec.lora_b)

        # Flip 1 bit in payload -> must fail SHA-256 verification.
        corrupted = bytearray(blob)
        corrupted[100] ^= 0x01
        with self.assertRaises(ValueError):
            lora.unpack_urslora1_bytes(bytes(corrupted))

    def test_04_urshell1_canonical_sha256_and_rust_inspect_shell(self) -> None:
        # 1. Cross-check against real Rust-generated URSHELL1 fixture if present.
        real_fixture = REPO_ROOT / "docs" / "showcase" / "audio" / "cloned_voice.shell"
        if real_fixture.is_file():
            real_obj = json.loads(real_fixture.read_text(encoding="utf-8"))
            self.assertEqual(
                lora.compute_urshell_integrity_sha256(real_obj),
                real_obj["integrity_sha256"],
                "Python canonical SHA-256 must match Rust shell.rs byte-for-byte!",
            )

        # 2. Build compact URSLORA1 blob and attach into a temp URSHELL1 file.
        rng = np.random.default_rng(99)
        recs = [
            lora.LoRAAdapterRecord(
                block_idx=8,
                layer_id=lora.LAYER_PWCONV1,
                in_features=384,
                out_features=1152,
                lora_a=rng.standard_normal((16, 384)).astype(np.float16),
                lora_b=rng.standard_normal((1152, 16)).astype(np.float16),
            ),
            lora.LoRAAdapterRecord(
                block_idx=8,
                layer_id=lora.LAYER_PWCONV2,
                in_features=1152,
                out_features=384,
                lora_a=rng.standard_normal((16, 1152)).astype(np.float16),
                lora_b=rng.standard_normal((384, 16)).astype(np.float16),
            ),
        ]
        blob = lora.pack_urslora1_bytes(recs, rank=16, alpha=16.0)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src_shell = td_path / "base.shell"
            out_shell = td_path / "with_lora.shell"
            if real_fixture.is_file():
                src_shell.write_text(real_fixture.read_text(encoding="utf-8"), encoding="utf-8")
            else:
                src_shell.write_text(
                    lora.rust_json_dumps(_make_synthetic_urshell(), indent=2) + "\n", encoding="utf-8"
                )

            res = lora.attach_lora_to_urshell(src_shell, blob, out_shell_path=out_shell)
            updated = json.loads(out_shell.read_text(encoding="utf-8"))
            self.assertEqual(len(updated["lora_blocks"]), 1)
            self.assertEqual(updated["integrity_sha256"], res["integrity_sha256"])
            self.assertEqual(
                lora.compute_urshell_integrity_sha256(updated),
                updated["integrity_sha256"],
            )

            # Decode embedded base64 URSLORA1 block back and verify exact byte parity.
            recovered = lora.decode_urslora1_block_entry(updated["lora_blocks"][0])
            self.assertEqual(recovered, blob)

            # If compiled Rust `ursula` CLI exists, verify `ursula inspect-shell --json` -> valid: true!
            ursula_bin = REPO_ROOT / "crates" / "ursula-engine" / "target" / "release" / "ursula"
            if ursula_bin.is_file():
                proc = subprocess.run(
                    [str(ursula_bin), "inspect-shell", str(out_shell), "--json"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"ursula inspect-shell failed: {proc.stderr}")
                parsed = json.loads(proc.stdout)
                self.assertTrue(parsed.get("valid"), f"ursula inspect-shell invalid: {parsed}")
                self.assertEqual(len(parsed["shell"]["lora_blocks"]), 1)

    @unittest.skipIf(torch is None, "PyTorch not installed in this environment")
    def test_05_torch_zero_init_identity_parity_and_freeze(self) -> None:
        torch.manual_seed(7)
        base_model = lora.VocosHNMV2(num_harmonics=64).eval()
        lora_model = copy.deepcopy(base_model).eval()

        adapters = lora.attach_lora_to_voxvoc02(lora_model, rank=16, alpha=16.0)
        self.assertEqual(len(adapters), 20)

        # Verify 100% of base weights are frozen and ONLY lora_a/lora_b are trainable.
        trainable_names = [n for n, p in lora_model.named_parameters() if p.requires_grad]
        self.assertEqual(len(trainable_names), 40)
        self.assertTrue(all(n.endswith(".lora_a") or n.endswith(".lora_b") for n in trainable_names))
        trainable_params = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
        self.assertEqual(trainable_params, lora.compute_lora_param_count(n_blocks=10, dim=384, hidden_dim=1152, rank=16))

        # Step-0 bit-exact identity parity: base vs LoRA max_abs_diff == 0.0!
        mel = torch.randn(1, lora.N_MELS, 16)
        f0 = torch.full((1, 16), 220.0)
        with torch.no_grad():
            y_base = base_model(mel, f0, seed=42)
            y_lora = lora_model(mel, f0, seed=42)
        max_diff = float((y_base - y_lora).abs().max().item())
        self.assertEqual(max_diff, 0.0, f"Step-0 zero-init LoRA diff must be 0.0, got {max_diff}")

    @unittest.skipIf(torch is None, "PyTorch not installed in this environment")
    def test_06_torch_end_to_end_train_and_roundtrip_on_auto_device(self) -> None:
        device = lora.select_device("auto")
        self.assertIn(device.type, ("mps", "cuda", "cpu"))

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            wav_path = td_path / "voice.wav"
            lora_path = td_path / "voice.lora.bin"
            shell_path = td_path / "voice.shell"
            _write_test_wav(wav_path, sr=48000, dur_sec=0.8, f0_hz=261.63)
            shell_path.write_text(
                lora.rust_json_dumps(_make_synthetic_urshell(), indent=2) + "\n", encoding="utf-8"
            )

            res = lora.train_urshell_lora(
                audio_paths=[wav_path],
                out_lora_path=lora_path,
                shell_path=shell_path,
                rank=16,
                alpha=16.0,
                block_indices=[8, 9],  # <200 KiB ultra-compact 2-block Rank-16 test
                steps=2,
                batch_size=1,
                crop_frames=32,
                lr=1e-3,
                device_str="auto",
                log_every=2,
            )
            self.assertTrue(lora_path.is_file())
            self.assertLessEqual(res["lora_size_bytes"], 220 * 1024)
            self.assertEqual(res["n_adapters"], 4)

            # Reload into a fresh VocosHNMV2 and verify non-zero learned adapter loads cleanly.
            fresh = lora.VocosHNMV2(num_harmonics=64)
            meta = lora.load_urslora1_into_model(fresh, lora_path.read_bytes())
            self.assertEqual(meta["rank"], 16)
            self.assertEqual(meta["n_adapters"], 4)

            # Verify updated shell SHA-256 is valid.
            updated = json.loads(shell_path.read_text(encoding="utf-8"))
            self.assertEqual(lora.compute_urshell_integrity_sha256(updated), updated["integrity_sha256"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
