#!/usr/bin/env python3
"""Stdlib unit tests for scripts/run_colab_voice_matrix.sh."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "run_colab_voice_matrix.sh"


def run_script(*args: str, env_overrides: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


class TestColabVoiceMatrixScript(unittest.TestCase):
    def test_script_exists_and_executable(self) -> None:
        self.assertTrue(SCRIPT.is_file(), f"Missing {SCRIPT}")
        mode = SCRIPT.stat().st_mode
        self.assertTrue(mode & stat.S_IXUSR, "Script must be executable (chmod +x)")

    def test_bash_syntax_check(self) -> None:
        res = subprocess.run(
            ["bash", "-n", str(SCRIPT)],
            cwd=str(REPO_ROOT),
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=f"bash -n failed:\n{res.stderr}")

    def test_help_documents_all_stages_and_flags(self) -> None:
        res = run_script("--help")
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        out = res.stdout
        for token in (
            "C0",
            "C1",
            "C2",
            "C3",
            "C4",
            "C5",
            "--session",
            "--gpu-order",
            "--stages",
            "--shard-dir",
            "--drive-dir",
            "--public-only",
            "--resume",
            "--with-teacher",
            "--dry-run",
            "--help",
            "ursula-matrix-a100",
            "soma-gpu-rsi",
        ):
            self.assertIn(token, out, f"--help missing {token!r}")

    def test_refuses_sibling_soma_gpu_rsi_session(self) -> None:
        expected = "REFUSED: sibling session soma-gpu-rsi is protected — pick an isolated session name!"
        for bad_session in ("soma-gpu-rsi", "my-soma-gpu-test"):
            with self.subTest(session=bad_session):
                res = run_script("--session", bad_session, "--dry-run")
                self.assertEqual(res.returncode, 2, msg=f"stdout={res.stdout}\nstderr={res.stderr}")
                combined = res.stdout + res.stderr
                self.assertIn(expected, combined)

    def test_dry_run_core_stages_and_safety(self) -> None:
        res = run_script("--dry-run")
        self.assertEqual(res.returncode, 0, msg=f"stdout={res.stdout}\nstderr={res.stderr}")
        out = res.stdout
        for token in (
            "C1",
            "C2",
            "C3",
            "C5",
            "ursula-matrix-a100",
            "trap cleanup EXIT",
            "stop -s",
            "ursula_voxvoc03_80_clean_gan_48k.bin",
            "ursula_ecapa_tiny.bin",
            "ursula_voxvoc03_uni_48k.bin",
            "ursula_voxspeech_prosody.bin",
            "oracle_matrix_v1.json",
            "import mlx.core",
            "--speech-dirs",
            "--wav-dirs",
            "--audit-dir",
            "--out-json",
            "--allow-all-voices",
            "--allow-resample",
            "raw_wavs_clean",
            "raw_wavs_acting",
            "speech_manifest.jsonl",
            "colab_fetch_cinema_speech.py",
            "18-25m",
            "35-45m",
            "40-60m",
            "5m",
            'cd "/content/ursula_matrix/out" && sha256sum "ursula_ecapa_tiny.bin"',
        ):
            self.assertIn(token, out, f"--dry-run missing {token!r}")
        for stale in ("--models-dir", "ursula_voxspeech_v1.bin", "ursula_voxspeech_rpg_v2.bin", "causal_wavehax_v15_uni.mvx1"):
            self.assertNotIn(stale, out, f"stale artifact/flag leaked: {stale!r}")
        self.assertNotIn("Stage C4", out)

    def test_dry_run_c0_wires_cinema_fetcher_and_public_only(self) -> None:
        res = run_script("--dry-run", "--stages", "C0,C1,C2,C3", "--public-only", env_overrides={"FETCH_PROFILE": "quick"})
        self.assertEqual(res.returncode, 0, msg=f"stdout={res.stdout}\nstderr={res.stderr}")
        out = res.stdout
        self.assertIn("colab_fetch_cinema_speech.py", out)
        self.assertIn('--profile "quick"', out)
        self.assertIn('--out-root "/content/ursula_matrix"', out)
        self.assertIn("--public-only", out)
        self.assertIn("--allow-all-voices --allow-resample", out)
        self.assertIn("raw_wavs_clean", out)
        self.assertIn("raw_wavs_acting", out)
        self.assertIn("speech_manifest.jsonl", out)

    def test_dry_run_public_only_with_teacher(self) -> None:
        res = run_script("--dry-run", "--public-only", "--with-teacher")
        self.assertEqual(res.returncode, 0, msg=f"stdout={res.stdout}\nstderr={res.stderr}")
        out = res.stdout
        self.assertIn("C4", out)
        self.assertIn("teacher_barks/manifest.jsonl", out)
        self.assertIn("--emit-colab-script", out)
        self.assertIn("--teacher pocket_tts", out)
        self.assertIn("PUBLIC", out.upper())
        self.assertIn("RESEARCH_LOCAL_ONLY", out)
        self.assertIn("ENABLED", out)

    def test_cross_script_license_and_cli_contract(self) -> None:
        here = Path(__file__).resolve().parent
        gb_src = (here / "generate_rpg_teacher_barks.py").read_text(encoding="utf-8")
        self.assertNotIn('"license_tier": "PUBLIC_OK"', gb_src)
        self.assertIn("--source {{SOURCE_DATASET}}", gb_src)
        oracle_src = (here / "matrix_eval_oracle.py").read_text(encoding="utf-8")
        self.assertIn("shell.rs::VOICE_ANCHORS_22", oracle_src)
        schema = json.loads(
            (here.parent / "docs/megawaves/ursula-voice-matrix-data-colab/SHARD_SCHEMA.json").read_text(encoding="utf-8")
        )
        self.assertIn("utmos", schema["properties"])

    def test_dry_run_warns_when_colab_missing_real_mode_exits_1(self) -> None:
        fake_missing = "/tmp/nonexistent-ursula-colab-cli-bin"
        dry = run_script("--dry-run", env_overrides={"COLAB_BIN": fake_missing})
        self.assertEqual(dry.returncode, 0, msg=dry.stderr)
        self.assertIn("[WARN]", dry.stdout)

        real = run_script(env_overrides={"COLAB_BIN": fake_missing})
        self.assertEqual(real.returncode, 1, msg=f"stdout={real.stdout}\nstderr={real.stderr}")
        self.assertIn("colab CLI not found", real.stderr)

    def test_public_only_refuses_research_local_only_shard_manifest(self) -> None:
        fake_missing = "/tmp/nonexistent-ursula-colab-cli-bin"
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "records": [
                            {
                                "uid": "expresso_01_abc12345",
                                "license_tier": "RESEARCH_LOCAL_ONLY",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            res = run_script(
                "--public-only",
                "--shard-dir",
                tmp,
                env_overrides={"COLAB_BIN": fake_missing},
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("RESEARCH_LOCAL_ONLY", res.stdout + res.stderr)
            self.assertIn("REFUSED", res.stdout + res.stderr)


if __name__ == "__main__":
    unittest.main()
