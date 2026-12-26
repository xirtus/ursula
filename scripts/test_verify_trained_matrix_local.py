#!/usr/bin/env python3
"""Focused stdlib unit tests for scripts/verify_trained_matrix_local.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import verify_trained_matrix_local as vtm  # noqa: E402

SCRIPT_PATH = SCRIPTS_DIR / "verify_trained_matrix_local.py"


class TestVerifyTrainedMatrixLocal(unittest.TestCase):
    def test_default_exact_byte_sizes(self) -> None:
        _, ursspk_bytes = vtm.ursspk01_expected_bytes(*vtm.URSSPK01_DEFAULT_DIMS)
        _, voxspk_bytes = vtm.voxspk01_expected_bytes(*vtm.VOXSPK01_DEFAULT_DIMS)
        voxvoc80_bytes = vtm.voxvoc02_expected_bytes(80, 384, 1152, 10, 7, 7, 1024, 240, 48000, 82, 2052)
        voxvoc128_bytes = vtm.voxvoc02_expected_bytes(128, 384, 1152, 10, 7, 7, 2048, 240, 48000, 130, 4100)

        self.assertEqual(ursspk_bytes, 3_269_176)
        self.assertEqual(voxspk_bytes, 5_000_608)
        self.assertEqual(voxvoc80_bytes, 19_904_720)
        self.assertEqual(voxvoc128_bytes, 21_744_208)

    def test_self_test_cli_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "selftest.json"
            proc = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--self-test", "--out-json", str(out_json)],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertTrue(out_json.is_file())
            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(report["ok"])
            self.assertTrue(report["self_test"]["passed"])
            self.assertEqual(report["self_test"]["failed"], 0)

    def test_verify_models_dir_handles_missing_and_valid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td)
            vtm.build_synthetic_ursspk01(mdir / "ursula_ecapa_tiny.bin", write_sidecar=True)
            vtm.build_synthetic_voxvoc02(mdir / "ursula_voxvoc03_uni_48k.bin", write_sidecar=False)
            # Intentionally omit ursula_voxspeech_prosody.bin and oracle_matrix_v1.json
            res = vtm.verify_models_dir(mdir)
            self.assertFalse(res["has_corruption"])
            self.assertEqual(res["artifacts"]["ursula_ecapa_tiny.bin"]["status"], "OK")
            self.assertEqual(res["artifacts"]["ursula_ecapa_tiny.bin"]["sidecar_status"], "OK")
            self.assertEqual(res["artifacts"]["ursula_voxvoc03_uni_48k.bin"]["status"], "OK")
            self.assertEqual(res["artifacts"]["ursula_voxvoc03_uni_48k.bin"]["sidecar_status"], "MISSING")
            self.assertEqual(res["artifacts"]["ursula_voxspeech_prosody.bin"]["status"], "MISSING")
            self.assertEqual(res["artifacts"]["oracle_matrix_v1.json"]["status"], "MISSING")

    def test_strict_fails_when_artifact_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proc = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--models-dir", td, "--strict"],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            report = json.loads(proc.stdout)
            self.assertFalse(report["ok"])
            self.assertEqual(report["matrix"]["counts"]["MISSING"], 4)

    def test_bad_sidecar_hash_and_malformed_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td)
            vpath = vtm.build_synthetic_voxvoc02(mdir / "ursula_voxvoc03_uni_48k.bin", write_sidecar=True)
            sidecar = Path(f"{vpath}.sha256")
            original = sidecar.read_text(encoding="utf-8")
            # Flip 1 hex digit in sidecar
            bad_char = "0" if original[0] != "0" else "1"
            sidecar.write_text(bad_char + original[1:], encoding="utf-8")
            rec = vtm.verify_artifact(vpath, "voxvoc02")
            self.assertEqual(rec["status"], "BAD_HASH")
            self.assertEqual(rec["sidecar_status"], "BAD_HASH")

            sidecar.write_text("not-a-hash  ursula_voxvoc03_uni_48k.bin\n", encoding="utf-8")
            rec2 = vtm.verify_artifact(vpath, "voxvoc02")
            self.assertEqual(rec2["status"], "BAD_HASH")
            self.assertEqual(rec2["sidecar_status"], "BAD_HASH")

    def test_one_bit_tamper_fails_all_three_formats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            u = vtm.build_synthetic_ursspk01(tmp / "u.bin", write_sidecar=False)
            vtm._flip_one_bit(u, vtm.URSSPK01_HEADER_BYTES + 1)
            self.assertEqual(vtm.verify_artifact(u, "ursspk01")["status"], "BAD_HASH")

            s = vtm.build_synthetic_voxspk01(tmp / "s.bin", write_sidecar=False)
            vtm._flip_one_bit(s, vtm.VOXSPK01_HEADER_BYTES + 1)
            self.assertEqual(vtm.verify_artifact(s, "voxspk01")["status"], "BAD_HASH")

            v = vtm.build_synthetic_voxvoc02(tmp / "v.bin", write_sidecar=True)
            vtm._flip_one_bit(v, vtm.VOXVOC_HEADER_BYTES + 1)
            self.assertEqual(vtm.verify_artifact(v, "voxvoc02")["status"], "BAD_HASH")

    def test_voxvoc02_header_inspection_and_bad_n_fft(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            v = vtm.build_synthetic_voxvoc02(tmp / "v.bin", n_mels=16, n_fft=64, sample_rate=48000, flags=31)
            rec = vtm.verify_artifact(v, "voxvoc02")
            self.assertEqual(rec["status"], "OK")
            hdr = rec["format_check"]["header"]
            self.assertEqual(hdr["n_mels"], 16)
            self.assertEqual(hdr["n_fft"], 64)
            self.assertEqual(hdr["sample_rate"], 48000)
            self.assertEqual(hdr["flags"], 31)
            self.assertEqual(len(hdr["flag_names"]), 5)

            # Corrupt n_fft to non-power-of-two (64 -> 65) in header
            raw = bytearray(v.read_bytes())
            raw[8 + 4 * 6] = 65  # byte offset of n_fft in <8s14I
            bad_v = tmp / "bad_fft.bin"
            bad_v.write_bytes(bytes(raw))
            rec_bad = vtm.verify_artifact(bad_v, "voxvoc02")
            self.assertEqual(rec_bad["status"], "BAD_FORMAT")

    def test_real_shipped_voxvoc02_headers_verify(self) -> None:
        repo_root = SCRIPTS_DIR.parent
        p80 = repo_root / "models" / "ursula_voxvoc03_80_clean_gan_48k.bin"
        if not p80.is_file():
            self.skipTest(f"Missing real model {p80}")
        rec = vtm.verify_artifact(p80, "voxvoc02")
        self.assertEqual(rec["status"], "OK", msg=str(rec))
        self.assertEqual(rec["sidecar_status"], "OK", msg=str(rec))
        hdr = rec["format_check"]["header"]
        self.assertEqual((hdr["n_mels"], hdr["n_fft"], hdr["sample_rate"], hdr["flags"]), (80, 1024, 48000, 31))

    def test_rust_check_skips_cleanly_without_binary_or_build_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = vtm.run_rust_check(
                models_dir=Path(td),
                matrix_result={"artifacts": {}},
                out_dir=None,
                ursula_bin=None,
                build_rust=False,
                repo_root=Path(td),
            )
            self.assertEqual(res["status"], "SKIPPED")
            self.assertEqual(res["checks"]["voice_dna"]["status"], "SKIPPED")
            self.assertEqual(res["checks"]["npc"]["status"], "SKIPPED")

    def test_oracle_json_valid_and_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            good = tmp / "oracle_matrix_v1.json"
            good.write_text(json.dumps({"schema_version": "v1", "summary": {"pass": True}}), encoding="utf-8")
            vtm._write_sidecar(good)
            rec = vtm.verify_artifact(good, "oracle_json", optional=True)
            self.assertEqual(rec["status"], "OK")
            self.assertEqual(rec["sidecar_status"], "OK")
            self.assertEqual(rec["format_check"]["schema_version"], "v1")

            bad = tmp / "bad.json"
            bad.write_text("{not valid json", encoding="utf-8")
            rec_bad = vtm.verify_artifact(bad, "oracle_json", optional=True)
            self.assertEqual(rec_bad["status"], "BAD_FORMAT")


if __name__ == "__main__":
    unittest.main()
