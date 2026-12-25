#!/usr/bin/env python3
"""Unit tests for Ursula Wave 2 dataset factory, dryness gate, and headless MeanFlow runner."""

from __future__ import annotations

import io
import json
import math
import os
import py_compile
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
FETCH_SCRIPT = SCRIPTS_DIR / "fetch_wave2_datasets.py"
RUNNER_SCRIPT = SCRIPTS_DIR / "run_ursula_headless_meanflow.sh"
TEST_SCRIPT = SCRIPTS_DIR / "test_wave2_pipeline.py"

sys.path.insert(0, str(SCRIPTS_DIR))
import fetch_wave2_datasets as fwd  # noqa: E402


def _write_pcm16_wav(path: Path, samples: list[float], sample_rate: int = 48000, channels: int = 1) -> None:
    clamped = [max(-1.0, min(1.0, s)) for s in samples]
    pcm = struct.pack(f"<{len(clamped)}h", *(int(round(s * 32767.0)) for s in clamped))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)


def _write_float32_wav(path: Path, samples: list[float], sample_rate: int = 96000) -> None:
    data = struct.pack(f"<{len(samples)}f", *samples)
    byte_rate = sample_rate * 4
    fmt_chunk = struct.pack("<HHIIHH", 3, 1, sample_rate, byte_rate, 4, 32)
    riff_size = 4 + (8 + len(fmt_chunk)) + (8 + len(data))
    with path.open("wb") as f:
        f.write(b"RIFF" + struct.pack("<I", riff_size) + b"WAVE")
        f.write(b"fmt " + struct.pack("<I", len(fmt_chunk)) + fmt_chunk)
        f.write(b"data" + struct.pack("<I", len(data)) + data)


def _make_dry_phrase(sample_rate: int = 48000, duration_s: float = 1.0, amp: float = 0.35) -> list[float]:
    """20% leading/trailing digital silence + clean 440 Hz voiced tone burst."""
    n = int(sample_rate * duration_s)
    lead = int(0.10 * n)
    tail = int(0.90 * n)
    out = [0.0] * n
    for i in range(lead, tail):
        out[i] = amp * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)
    return out


class Wave2PipelineTests(unittest.TestCase):
    def test_dry_run_manifest_v2_schema_and_licenses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "manifest.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(FETCH_SCRIPT),
                    "--dry-run",
                    "--manifest-out",
                    str(manifest_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

            self.assertEqual(manifest["schema"], "ursula/dataset_manifest/v2")
            self.assertTrue(manifest["dry_run"])
            gate = manifest["dryness_gate"]
            self.assertEqual(gate["min_sr"], 44100)
            self.assertLessEqual(gate["floor_p10_db_max"], -45.0)
            self.assertEqual(gate["clip_count_max"], 0)

            by_name = {s["name"]: s for s in manifest["sources"]}
            self.assertEqual(
                set(by_name.keys()),
                {"gtsinger", "vctk", "ptdb_tug", "tinysol", "guitarset"},
            )
            for name in ("vctk", "ptdb_tug", "tinysol", "guitarset"):
                self.assertEqual(by_name[name]["license_tier"], "commercial")
                self.assertTrue(by_name[name]["commercial_safe"])
                self.assertTrue(by_name[name]["license"])
            # GTSinger is upstream CC BY-NC-SA 4.0 and must be honestly tagged research-only.
            self.assertEqual(by_name["gtsinger"]["license_tier"], "research")
            self.assertFalse(by_name["gtsinger"]["commercial_safe"])
            self.assertIn("NC", by_name["gtsinger"]["license"])

            self.assertGreaterEqual(by_name["ptdb_tug"]["native_sr"], 48000)
            self.assertEqual(by_name["ptdb_tug"]["modality"], "speech+egg")
            self.assertEqual(manifest["summary"]["total_sources"], 5)
            self.assertGreater(manifest["summary"]["total_file_count"], 0)
            self.assertGreater(manifest["summary"]["total_estimated_duration_s"], 0.0)

    def test_commercial_filter_and_zenodo_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "commercial_manifest.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(FETCH_SCRIPT),
                    "--dry-run",
                    "--license-tier",
                    "commercial",
                    "--include-zenodo",
                    "--manifest-out",
                    str(manifest_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            names = {s["name"] for s in manifest["sources"]}
            self.assertNotIn("gtsinger", names)
            self.assertIn("eg_ipt", names)
            self.assertTrue(manifest["summary"]["all_commercial_safe"])
            eg = next(s for s in manifest["sources"] if s["name"] == "eg_ipt")
            self.assertEqual(eg["native_sr"], 96000)
            self.assertEqual(eg["license"], "CC BY 4.0")

    def test_zenodo_timeout_is_non_fatal_skip(self) -> None:
        def _timeout_opener(*_args: object, **_kwargs: object) -> io.BytesIO:
            raise TimeoutError("timed out waiting for zenodo (rc=28)")

        with tempfile.TemporaryDirectory() as tmp:
            res = fwd.fetch_zenodo_record(
                fwd.DATASET_REGISTRY["eg_ipt"],
                Path(tmp) / "eg_ipt",
                max_files=5,
                timeout_s=1,
                opener=_timeout_opener,
            )
            self.assertEqual(res["status"], "skipped_timeout")
            self.assertEqual(res["rc"], 28)
            self.assertEqual(res["file_count"], 0)

    def test_inspect_wav_dryness_accepts_and_rejects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Clean dry 48 kHz PCM16 WAV -> ACCEPT
            clean_48k = root / "clean_48k.wav"
            _write_pcm16_wav(clean_48k, _make_dry_phrase(48000, 1.0, 0.35), sample_rate=48000)
            r_clean = fwd.inspect_wav_dryness(clean_48k)
            self.assertTrue(r_clean["accepted"], msg=r_clean)
            self.assertEqual(r_clean["sample_rate"], 48000)
            self.assertEqual(r_clean["clip_count"], 0)
            self.assertLessEqual(r_clean["floor_p10_db"], -45.0)

            # 2. Clean dry 96 kHz float32 WAV (EG-IPT class) -> ACCEPT
            clean_96k = root / "clean_96k.wav"
            _write_float32_wav(clean_96k, _make_dry_phrase(96000, 0.5, 0.30), sample_rate=96000)
            r_96k = fwd.inspect_wav_dryness(clean_96k)
            self.assertTrue(r_96k["accepted"], msg=r_96k)
            self.assertEqual(r_96k["sample_rate"], 96000)
            self.assertEqual(r_96k["bit_depth"], 32)

            # 3. Clipped WAV (>= 0.999) -> REJECT
            clipped = root / "clipped.wav"
            sig = _make_dry_phrase(48000, 1.0, 0.35)
            sig[len(sig) // 2] = 1.0
            sig[len(sig) // 2 + 1] = -1.0
            _write_pcm16_wav(clipped, sig, sample_rate=48000)
            r_clip = fwd.inspect_wav_dryness(clipped)
            self.assertFalse(r_clip["accepted"])
            self.assertTrue(any(x.startswith("clipped:") for x in r_clip["reasons"]), msg=r_clip)
            self.assertGreater(r_clip["clip_count"], 0)

            # 4. Dead-black silent WAV -> REJECT
            silent = root / "silent.wav"
            _write_pcm16_wav(silent, [0.0] * 48000, sample_rate=48000)
            r_sil = fwd.inspect_wav_dryness(silent)
            self.assertFalse(r_sil["accepted"])
            self.assertTrue(any(x.startswith("silent:") for x in r_sil["reasons"]), msg=r_sil)

            # 5. Low-SR 16 kHz WAV -> REJECT
            low_sr = root / "low_16k.wav"
            _write_pcm16_wav(low_sr, _make_dry_phrase(16000, 1.0, 0.35), sample_rate=16000)
            r_sr = fwd.inspect_wav_dryness(low_sr)
            self.assertFalse(r_sr["accepted"])
            self.assertTrue(any(x.startswith("low_sr:") for x in r_sr["reasons"]), msg=r_sr)

            # 6. Noisy-floor WAV (p10 > -45 dBFS) -> REJECT
            noisy = root / "noisy.wav"
            _write_pcm16_wav(noisy, [0.25 * math.sin(2.0 * math.pi * 440.0 * i / 48000) for i in range(48000)], sample_rate=48000)
            r_noisy = fwd.inspect_wav_dryness(noisy)
            self.assertFalse(r_noisy["accepted"])
            self.assertTrue(any(x.startswith("noisy_floor:") for x in r_noisy["reasons"]), msg=r_noisy)

            # 7. Standalone --inspect CLI folder scan
            audit_json = root / "audit.json"
            proc = subprocess.run(
                [sys.executable, str(FETCH_SCRIPT), "--inspect", str(root), "--manifest-out", str(audit_json)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            audit = json.loads(audit_json.read_text(encoding="utf-8"))
            self.assertEqual(audit["total_scanned"], 6)
            self.assertEqual(audit["accepted"], 2)
            self.assertEqual(audit["rejected"], 4)

    def test_shell_syntax_runner_contract_and_py_compile(self) -> None:
        self.assertTrue(RUNNER_SCRIPT.is_file())
        mode = os.stat(RUNNER_SCRIPT).st_mode
        self.assertTrue(bool(mode & stat.S_IXUSR), msg="Runner script must be executable (+x)")

        proc = subprocess.run(["bash", "-n", str(RUNNER_SCRIPT)], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

        src = RUNNER_SCRIPT.read_text(encoding="utf-8")
        for token in (
            "$HOME/.local/bin/colab",
            "A100 L4 T4",
            "trap cleanup EXIT",
            "train_flow2_conformer.py",
            "train_flow2_v2_meanflow.py",
            "train_flow_acoustic.py",
            "train_flow_human.py",
            "mel.py",
            "fetch_wave2_datasets.py",
            "ursula_flow2_29_best.pt",
            "ursula_flow2_29_mf",
            ".bin.sha256",
            "_report.json",
            "Downloads",
        ):
            self.assertIn(token, src, msg=f"Missing required token in runner script: {token}")

        py_compile.compile(str(FETCH_SCRIPT), doraise=True)
        py_compile.compile(str(TEST_SCRIPT), doraise=True)


if __name__ == "__main__":
    unittest.main()
