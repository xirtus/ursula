#!/usr/bin/env python3
"""Unit and integration tests for scripts/ursula_colab_forge.py (ECHOGRAM + SomaAudioJepa)."""

from __future__ import annotations

import ast
import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
import zipfile
from pathlib import Path
from unittest import mock

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ursula_colab_forge as forge  # noqa: E402

PMS_ROOT = Path("/Users/xmacbookm5/Projects/pms-education")


def _make_fake_vocoder_bin(magic: bytes = b"VOXVOC02") -> bytes:
    n_mels = 128
    dim = 512
    hidden_dim = 1536
    n_blocks = 8
    dw_kernel = 7
    embed_kernel = 7
    n_fft = 2048
    hop_length = 480
    sample_rate = 48000
    n_harmonics = 8
    in_channels = n_mels + 2
    head_out_dim = 4 * (n_fft // 2 + 1)
    flags = 0b11
    reserved = 0
    return forge.VOXVOC_HEADER_STRUCT.pack(
        magic,
        n_mels,
        dim,
        hidden_dim,
        n_blocks,
        dw_kernel,
        embed_kernel,
        n_fft,
        hop_length,
        sample_rate,
        n_harmonics,
        in_channels,
        head_out_dim,
        flags,
        reserved,
    ) + b"\x00" * 64


def _make_sine_wav(path: Path, *, freq_hz: float = 220.0, sr: int = 48000, dur_s: float = 0.6) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(sr * dur_s)
    # Add mild harmonic overtones + subtle breath noise so YIN & ECHOGRAM see realistic voiced frames.
    samples = bytearray()
    for i in range(n_frames):
        t = i / float(sr)
        val = (
            0.35 * math.sin(2.0 * math.pi * freq_hz * t)
            + 0.15 * math.sin(2.0 * math.pi * 2.0 * freq_hz * t)
            + 0.06 * math.sin(2.0 * math.pi * 3.0 * freq_hz * t)
            + 0.004 * math.sin(2.0 * math.pi * 3137.0 * t + (i % 17) * 0.37)
        )
        s16 = max(-32767, min(32767, int(val * 32767.0)))
        samples.extend(struct.pack("<h", s16))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(bytes(samples))


def _build_synthetic_bundle(
    zip_path: Path,
    *,
    steps: dict[str, list[str]],
    corrupt_cand: set[tuple[str, str]] | None = None,
    magic: bytes = b"VOXVOC02",
) -> None:
    corrupt_cand = corrupt_cand or set()
    with tempfile.TemporaryDirectory(prefix="ursula_test_src_") as tmp:
        tmp_p = Path(tmp)
        bin_p = tmp_p / "ursula_vocos_v2_48k.bin"
        bin_p.write_bytes(_make_fake_vocoder_bin(magic=magic))
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(bin_p, arcname=bin_p.name)
            for step_dir, stems in steps.items():
                for idx, stem in enumerate(stems):
                    ref_wav = tmp_p / step_dir / f"{stem}_ref.wav"
                    cand_wav = tmp_p / step_dir / f"{stem}_voxvoc02.wav"
                    _make_sine_wav(ref_wav, freq_hz=220.0 + idx * 20.0)
                    if (step_dir, stem) in corrupt_cand:
                        cand_wav.parent.mkdir(parents=True, exist_ok=True)
                        cand_wav.write_bytes(b"NOT_A_VALID_WAV_HEADER_CORRUPTED")
                    else:
                        _make_sine_wav(cand_wav, freq_hz=220.0 + idx * 20.0)
                    zf.write(ref_wav, arcname=f"{step_dir}/{ref_wav.name}")
                    zf.write(cand_wav, arcname=f"{step_dir}/{cand_wav.name}")


class TestUrsulaColabForgeEchogram(unittest.TestCase):
    def test_forge_script_is_pure_stdlib(self) -> None:
        src = (SCRIPT_DIR / "ursula_colab_forge.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        stdlib = sys.stdlib_module_names
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        non_stdlib = imported - stdlib
        self.assertEqual(non_stdlib, set(), f"Non-stdlib imports found: {non_stdlib}")

    def test_select_echogram_pairs_prioritizes_latest_step_and_caps(self) -> None:
        raw_pairs = [
            {"step_label": "ab_step_02000", "stem": "00_a"},
            {"step_label": "ab_step_02000", "stem": "01_b"},
            {"step_label": "ab_step_10000", "stem": "01_b"},
            {"step_label": "ab_step_10000", "stem": "00_a"},
            {"step_label": "ab_step_08000", "stem": "00_a"},
        ]
        selected = forge.select_echogram_pairs(raw_pairs, max_pairs=3)
        self.assertEqual(
            [(p["step_label"], p["stem"]) for p in selected],
            [
                ("ab_step_10000", "00_a"),
                ("ab_step_10000", "01_b"),
                ("ab_step_08000", "00_a"),
            ],
        )
        self.assertEqual(forge.select_echogram_pairs(raw_pairs, max_pairs=0), [])
        self.assertEqual(forge.select_echogram_pairs([], max_pairs=8), [])

    def test_graceful_skip_when_disabled_or_missing_pms_root_or_zero_pairs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ursula_test_skip_") as tmp:
            extract_dir = Path(tmp)
            # Disabled
            res_off = forge.run_echogram_jepa_audit([], extract_dir, pms_root=PMS_ROOT, enabled=False)
            self.assertFalse(res_off["available"])
            self.assertIn("--no-echogram", res_off["reason"])

            # Missing pms_root
            missing = extract_dir / "does_not_exist"
            res_missing = forge.run_echogram_jepa_audit([], extract_dir, pms_root=missing, enabled=True)
            self.assertFalse(res_missing["available"])
            self.assertIn("not found", res_missing["reason"])

            # Zero pairs with valid pms_root layout
            fake_pms = extract_dir / "fake_pms"
            (fake_pms / "tools" / "jepa_opt").mkdir(parents=True)
            (fake_pms / "tools" / "jepa_opt" / "echogram.py").write_text("# stub\n", encoding="utf-8")
            with mock.patch.object(forge.subprocess, "run") as mock_run:
                res_zero = forge.run_echogram_jepa_audit([], extract_dir, pms_root=fake_pms, enabled=True)
                mock_run.assert_not_called()
            self.assertTrue(res_zero["available"])
            self.assertEqual(res_zero["pairs_evaluated"], 0)
            self.assertIsNone(res_zero["mean_void_score"])

    def test_build_pms_python_cmd_fallback_without_uv(self) -> None:
        with mock.patch.object(forge.shutil, "which", return_value="/opt/homebrew/bin/uv"):
            cmd = forge._build_pms_python_cmd("print(1)")
            self.assertEqual(cmd[:6], ["/opt/homebrew/bin/uv", "run", "--with", "numpy", "--with", "scipy"])
        with mock.patch.object(forge.shutil, "which", return_value=None):
            cmd = forge._build_pms_python_cmd("print(1)")
            self.assertEqual(cmd[1:], ["-c", "print(1)"])

    def test_timeout_and_subprocess_failure_handling(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ursula_test_err_") as tmp:
            root = Path(tmp)
            fake_pms = root / "pms"
            (fake_pms / "tools" / "jepa_opt").mkdir(parents=True)
            (fake_pms / "tools" / "jepa_opt" / "echogram.py").write_text("# stub\n", encoding="utf-8")

            step_dir = root / "extracted" / "ab_step_01000"
            ref_wav = step_dir / "00_test_ref.wav"
            cand_wav = step_dir / "00_test_voxvoc02.wav"
            _make_sine_wav(ref_wav, dur_s=0.1)
            _make_sine_wav(cand_wav, dur_s=0.1)

            with mock.patch.object(
                forge.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired(cmd=["uv"], timeout=5),
            ):
                res_to = forge.run_echogram_jepa_audit(
                    [ref_wav, cand_wav], root / "extracted", pms_root=fake_pms, timeout_s=5
                )
            self.assertFalse(res_to["available"])
            self.assertIn("timed out", res_to["reason"])

            fake_fail = subprocess.CompletedProcess(args=["uv"], returncode=2, stdout="", stderr="boom")
            with mock.patch.object(forge.subprocess, "run", return_value=fake_fail):
                res_fail = forge.run_echogram_jepa_audit(
                    [ref_wav, cand_wav], root / "extracted", pms_root=fake_pms
                )
            self.assertFalse(res_fail["available"])
            self.assertIn("boom", res_fail["reason"])

    def test_mocked_batch_aggregation_and_min_void_score_gate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ursula_test_gate_") as tmp:
            root = Path(tmp)
            bundle = root / "bundle.zip"
            _build_synthetic_bundle(bundle, steps={"ab_step_08000": ["00_a", "01_b", "02_c"]})
            fake_pms = root / "pms"
            (fake_pms / "tools" / "jepa_opt").mkdir(parents=True)
            (fake_pms / "tools" / "jepa_opt" / "echogram.py").write_text("# stub\n", encoding="utf-8")

            mock_batch = {
                "jepa_available": True,
                "jepa_error": None,
                "compute_ms": 123.4,
                "pairs": [
                    {
                        "step_dir": "ab_step_08000",
                        "step_label": "ab_step_08000",
                        "stem": "00_a",
                        "ref_file": "00_a_ref.wav",
                        "cand_file": "00_a_voxvoc02.wav",
                        "void_score": 90.0,
                        "status": "CLEAN",
                        "issues": [],
                        "e_ih_tilt_diff": -0.5,
                        "e_cp_score": 95.0,
                        "e_gap_clicks": 0,
                        "e_res_score": 88.0,
                        "jepa_distance": 0.4,
                        "jepa_similarity": 0.6703,
                    },
                    {
                        "step_dir": "ab_step_08000",
                        "step_label": "ab_step_08000",
                        "stem": "01_b",
                        "ref_file": "01_b_ref.wav",
                        "cand_file": "01_b_voxvoc02.wav",
                        "void_score": 50.0,
                        "status": "FAIL",
                        "issues": ["VACUUM_VOID"],
                        "e_ih_tilt_diff": -3.2,
                        "e_cp_score": 70.0,
                        "e_gap_clicks": 2,
                        "e_res_score": 60.0,
                        "jepa_distance": 1.2,
                        "jepa_similarity": 0.3012,
                    },
                    {
                        "step_dir": "ab_step_08000",
                        "step_label": "ab_step_08000",
                        "stem": "02_c",
                        "ref_file": "02_c_ref.wav",
                        "cand_file": "02_c_voxvoc02.wav",
                        "void_score": 70.0,
                        "status": "FAIL",
                        "issues": ["WHITE_HISS_OVERSHOOT"],
                        "e_ih_tilt_diff": 2.4,
                        "e_cp_score": 80.0,
                        "e_gap_clicks": 0,
                        "e_res_score": 75.0,
                        "jepa_distance": 0.8,
                        "jepa_similarity": 0.4493,
                    },
                ],
            }
            completed = subprocess.CompletedProcess(
                args=["uv"], returncode=0, stdout=json.dumps(mock_batch) + "\n", stderr=""
            )

            parser = forge.build_parser()
            args_pass = parser.parse_args(
                [
                    "--bundle",
                    str(bundle),
                    "--out-dir",
                    str(root / "out_pass"),
                    "--pms-root",
                    str(fake_pms),
                    "--skip-rust",
                    "--no-release",
                    "--min-void-score",
                    "65.0",
                ]
            )
            with mock.patch.object(forge.subprocess, "run", return_value=completed):
                report = forge.run_forge(args_pass)

            ej = report["echogram_jepa"]
            self.assertTrue(ej["available"])
            self.assertEqual(ej["pairs_evaluated"], 3)
            self.assertEqual(ej["mean_void_score"], 70.0)
            self.assertEqual(ej["min_void_score"], 50.0)
            self.assertEqual(ej["clean_count"], 1)
            self.assertEqual(ej["vacuum_void_count"], 1)
            self.assertEqual(ej["white_hiss_count"], 1)
            self.assertAlmostEqual(ej["mean_jepa_score"], 0.8, places=4)

            table = forge.format_human_table(report)
            self.assertIn("--- ECHOGRAM + SomaAudioJepa Audit ---", table)
            self.assertIn("VACUUM_VOID", table)
            self.assertIn("WHITE_HISS_OVERSHOOT", table)

            # Gate should fail when threshold exceeds mean_void_score (70.0 < 85.0)
            args_fail = parser.parse_args(
                [
                    "--bundle",
                    str(bundle),
                    "--out-dir",
                    str(root / "out_fail"),
                    "--pms-root",
                    str(fake_pms),
                    "--skip-rust",
                    "--no-release",
                    "--min-void-score",
                    "85.0",
                ]
            )
            with mock.patch.object(forge.subprocess, "run", return_value=completed):
                with self.assertRaises(forge.ForgeError) as ctx:
                    forge.run_forge(args_fail)
            self.assertIn("min-void-score", str(ctx.exception))

            # Gate should also fail when --no-echogram is set
            args_unavail = parser.parse_args(
                [
                    "--bundle",
                    str(bundle),
                    "--out-dir",
                    str(root / "out_unavail"),
                    "--no-echogram",
                    "--skip-rust",
                    "--no-release",
                    "--min-void-score",
                    "50.0",
                ]
            )
            with self.assertRaises(forge.ForgeError):
                forge.run_forge(args_unavail)

    @unittest.skipUnless(
        (PMS_ROOT / "tools" / "jepa_opt" / "echogram.py").is_file(),
        "local pms-education checkout not available",
    )
    def test_live_pms_echogram_and_corrupted_wav_isolation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ursula_test_live_") as tmp:
            root = Path(tmp)
            extract_dir = root / "extracted"
            step_dir = extract_dir / "ab_step_08000"
            good_ref = step_dir / "00_good_ref.wav"
            good_cand = step_dir / "00_good_voxvoc02.wav"
            bad_ref = step_dir / "01_bad_ref.wav"
            bad_cand = step_dir / "01_bad_voxvoc02.wav"
            _make_sine_wav(good_ref, freq_hz=220.0, dur_s=0.5)
            _make_sine_wav(good_cand, freq_hz=220.0, dur_s=0.5)
            _make_sine_wav(bad_ref, freq_hz=220.0, dur_s=0.5)
            bad_cand.write_bytes(b"CORRUPT_NOT_A_WAV")

            res = forge.run_echogram_jepa_audit(
                [good_ref, good_cand, bad_ref, bad_cand],
                extract_dir,
                pms_root=PMS_ROOT,
                enabled=True,
                max_pairs=8,
            )
            self.assertTrue(res["available"], f"Expected available=True, got: {res}")
            self.assertTrue(res["jepa_available"])
            self.assertEqual(res["pairs_evaluated"], 2)
            self.assertEqual(res["pairs_errored"], 1)
            self.assertIsNotNone(res["mean_void_score"])
            self.assertIsNotNone(res["mean_jepa_score"])

            by_stem = {p["stem"]: p for p in res["pairs"]}
            self.assertIsNotNone(by_stem["00_good"]["void_score"])
            self.assertIsNotNone(by_stem["00_good"]["jepa_distance"])
            self.assertIsNotNone(by_stem["00_good"]["jepa_similarity"])
            self.assertEqual(by_stem["01_bad"]["status"], "FAIL")
            self.assertIn("WAV_ERROR", by_stem["01_bad"]["issues"])
            self.assertIn("error", by_stem["01_bad"])


if __name__ == "__main__":
    unittest.main()
