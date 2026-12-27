#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for scripts/export_spkflow1.py and optional Python->Rust SPKFLOW1 parity."""

from __future__ import annotations

import hashlib
import shutil
import struct
import subprocess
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

import export_spkflow1 as ex  # noqa: E402
import train_speech_flow_128_overfit as sf  # noqa: E402


def _make_tiny_model(seed: int = 7) -> sf.SpeechFlow128Conformer:
    torch.manual_seed(seed)
    model = sf.SpeechFlow128Conformer(
        n_mels=128,
        vocab_size=42,
        n_stress=4,
        speaker_dim=256,
        d_model=32,
        n_heads=4,
        ff_dim=64,
        conv_k=5,
        n_layers=1,
    )
    with torch.no_grad():
        model.mel_mean.fill_(-4.25)
        model.mel_std.fill_(1.5)
        model.energy_mean.fill_(-3.5)
        model.energy_std.fill_(0.8)
    return model


class TestExportSpkflow1(unittest.TestCase):
    def test_header_size_sha256_and_cli_export(self) -> None:
        model = _make_tiny_model()
        ema = sf.ModelEMA(model, decay=0.995)
        with torch.no_grad():
            model.out_proj.bias.fill_(3.25)
            ema.module.out_proj.bias.fill_(-1.5)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = root / "speech_flow_128.pt"
            sf.save_checkpoint(ckpt, model, ema, step=42, ema_decay=0.995)

            out_ema = root / "ema.bin"
            rc = ex.main(["--ckpt", str(ckpt), "--out", str(out_ema)])
            self.assertEqual(rc, 0)
            blob = out_ema.read_bytes()
            expected_len = ex.expected_spkflow1_file_bytes(
                vocab_size=42,
                n_stress=4,
                speaker_dim=256,
                d_model=32,
                ff_dim=64,
                conv_k=5,
                n_layers=1,
                n_mels=128,
                f16_weights=True,
            )
            self.assertEqual(len(blob), expected_len)
            magic, *fields = struct.unpack(ex.SPKFLOW1_HEADER_FMT, blob[:56])
            self.assertEqual(magic, b"SPKFLOW1")
            self.assertEqual(fields, [42, 4, 256, 32, 4, 64, 5, 1, 128, 48000, 240, 0])
            self.assertEqual(hashlib.sha256(blob[:-32]).digest(), blob[-32:])
            sidecar = Path(f"{out_ema}.sha256").read_text(encoding="utf-8")
            self.assertTrue(sidecar.startswith(hashlib.sha256(blob).hexdigest() + "  ema.bin"))

            # Verify EMA bias (-1.5) vs --use-raw bias (3.25) at end of payload
            last_bias = np.frombuffer(blob[-32 - 128 * 4 : -32], dtype="<f4")
            np.testing.assert_allclose(last_bias, -1.5)

            out_raw = root / "raw.bin"
            ex.export_checkpoint_to_spkflow1(ckpt, out_raw, use_raw=True)
            raw_blob = out_raw.read_bytes()
            raw_bias = np.frombuffer(raw_blob[-32 - 128 * 4 : -32], dtype="<f4")
            np.testing.assert_allclose(raw_bias, 3.25)

    def test_rejects_nonfinite_and_f16_overflow(self) -> None:
        model = _make_tiny_model()
        sd = {k: v.clone() for k, v in model.state_dict().items()}
        sd["out_proj.bias"][0] = float("nan")
        with self.assertRaises(ValueError):
            ex.export_spkflow1_bytes(sd, n_heads=4)

        sd2 = {k: v.clone() for k, v in model.state_dict().items()}
        sd2["out_proj.weight"][0, 0] = 1e5  # overflows float16 (> 65504)
        with self.assertRaises(ValueError):
            ex.export_spkflow1_bytes(sd2, n_heads=4, f16_weights=True)

    def test_rejects_invalid_header_geometry(self) -> None:
        model = _make_tiny_model()
        sd = model.state_dict()
        with self.assertRaises(ValueError):
            ex.export_spkflow1_bytes(sd, n_heads=3)  # 32 % 3 != 0
        with self.assertRaises(ValueError):
            ex.export_spkflow1_bytes(sd, n_heads=4, flags=1)

    @unittest.skipUnless(shutil.which("rustc"), "rustc not installed in this environment")
    def test_python_to_rust_spkflow1_roundtrip_parity(self) -> None:
        model = _make_tiny_model(seed=11)
        model.eval()
        blob, payload_sha, _ = ex.export_spkflow1_bytes(
            model.state_dict(), n_heads=4, sample_rate=48_000, hop_length=240, f16_weights=True
        )
        # Round-trip f16 weights through PyTorch so comparison isolates math/layout parity
        torch.manual_seed(99)
        t_frames = 5
        x_t = torch.randn(1, 128, t_frames, dtype=torch.float32)
        t_val = 0.37
        t_tensor = torch.tensor([t_val], dtype=torch.float32)
        frame_ph = torch.tensor([[1, 5, 12, 3, 7]], dtype=torch.long)
        frame_st = torch.tensor([[0, 1, 2, 0, 1]], dtype=torch.long)
        spk = torch.randn(1, 256, dtype=torch.float32)
        f0 = torch.tensor([[0.0, 180.0, 220.0, 200.0, 0.0]], dtype=torch.float32)
        vuv = torch.tensor([[0.0, 1.0, 1.0, 1.0, 0.0]], dtype=torch.float32)
        energy = torch.tensor([[-5.0, -3.2, -2.9, -3.4, -4.8]], dtype=torch.float32)
        with torch.no_grad():
            cond = model.build_cond(frame_ph, frame_st, spk, f0, vuv, energy)
            v_py = model.predict_velocity(x_t, t_tensor, cond).squeeze(0).numpy()

        speech_flow_rs = REPO_ROOT / "crates/ursula-engine/src/speech_flow.rs"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_path = root / "tiny.bin"
            bin_path.write_bytes(blob)
            driver = root / "driver.rs"
            driver.write_text(
                f'''
#[path = "{speech_flow_rs}"]
mod speech_flow;
fn main() {{
    let m = speech_flow::SpeechFlow128ModelFile::from_path("{bin_path}").expect("load failed");
    assert_eq!(m.payload_sha256_hex(), "{payload_sha}");
    let x_t: Vec<f32> = vec![{", ".join(f"{v:.9e}" for v in x_t.squeeze(0).numpy().reshape(-1))}];
    let ph: Vec<u32> = vec![1, 5, 12, 3, 7];
    let st: Vec<u32> = vec![0, 1, 2, 0, 1];
    let spk: Vec<f32> = vec![{", ".join(f"{v:.9e}" for v in spk.squeeze(0).numpy().reshape(-1))}];
    let f0: Vec<f32> = vec![0.0, 180.0, 220.0, 200.0, 0.0];
    let vuv: Vec<f32> = vec![0.0, 1.0, 1.0, 1.0, 0.0];
    let energy: Vec<f32> = vec![-5.0, -3.2, -2.9, -3.4, -4.8];
    let cond = m.build_cond(&ph, &st, &spk, &f0, &vuv, &energy).expect("build_cond");
    let v = m.predict_velocity(&x_t, {t_val:.9e}, &cond, {t_frames}, None).expect("predict");
    println!("{{}}", v.iter().map(|x| format!("{{x:.9e}}")).collect::<Vec<_>>().join(","));
}}
''',
                encoding="utf-8",
            )
            exe = root / "driver"
            subprocess.run(["rustc", "--edition", "2021", str(driver), "-o", str(exe)], check=True)
            out = subprocess.check_output([str(exe)], text=True).strip()
            v_rs = np.array([float(x) for x in out.split(",")], dtype=np.float32).reshape(128, t_frames)
            max_err = float(np.max(np.abs(v_py - v_rs)))
            self.assertLess(max_err, 5e-4, f"Python->Rust SPKFLOW1 max_err={max_err}")


if __name__ == "__main__":
    unittest.main()
