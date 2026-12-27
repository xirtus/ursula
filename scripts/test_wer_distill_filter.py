#!/usr/bin/env python3
"""Unit tests for scripts/wer_distill_filter.py."""

from __future__ import annotations

import array
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import wave

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import wer_distill_filter as wdf  # noqa: E402


def _make_sine(duration_s: float, amp: float = 0.2, freq_hz: float = 220.0, sr: int = 16000) -> list[float]:
    n = int(round(duration_s * sr))
    step = 2.0 * math.pi * freq_hz / float(sr)
    return [amp * math.sin(i * step) for i in range(n)]


def _write_pcm16(path: Path, samples: list[float], sr: int = 16000, channels: int = 1) -> None:
    interleaved: list[int] = []
    for x in samples:
        q = max(-32768, min(32767, int(round(x * 32767.0))))
        for _ in range(channels):
            interleaved.append(q)
    pcm = array.array("h", interleaved)
    if sys.byteorder != "little":
        pcm.byteswap()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _write_pcm24(path: Path, samples: list[float], sr: int = 16000) -> None:
    raw = bytearray()
    for x in samples:
        q = max(-8388608, min(8388607, int(round(x * 8388607.0))))
        if q < 0:
            q += 0x1000000
        raw.extend((q & 0xFF, (q >> 8) & 0xFF, (q >> 16) & 0xFF))
    data = bytes(raw)
    fmt = struct.pack("<HHIIHH", 1, 1, sr, sr * 3, 3, 24)
    riff_size = 4 + (8 + len(fmt)) + (8 + len(data))
    payload = b"RIFF" + struct.pack("<I", riff_size) + b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    path.write_bytes(payload)


def _write_pcm32(path: Path, samples: list[float], sr: int = 16000) -> None:
    arr = array.array("i", (max(-2147483648, min(2147483647, int(round(x * 2147483647.0)))) for x in samples))
    if sys.byteorder != "little":
        arr.byteswap()
    data = arr.tobytes()
    fmt = struct.pack("<HHIIHH", 1, 1, sr, sr * 4, 4, 32)
    riff_size = 4 + (8 + len(fmt)) + (8 + len(data))
    payload = b"RIFF" + struct.pack("<I", riff_size) + b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    path.write_bytes(payload)


def _write_float32(path: Path, samples: list[float], sr: int = 16000) -> None:
    arr = array.array("f", samples)
    if sys.byteorder != "little":
        arr.byteswap()
    data = arr.tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, sr, sr * 4, 4, 32)
    riff_size = 4 + (8 + len(fmt)) + (8 + len(data))
    payload = b"RIFF" + struct.pack("<I", riff_size) + b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    path.write_bytes(payload)


class TestComputeWer(unittest.TestCase):
    def test_exact_match_and_normalization(self) -> None:
        wer, subs, dels, ins, n = wdf.compute_wer(
            "  Don't stop,   it’s  great!  ",
            "'don't' stop it's GREAT?",
        )
        self.assertEqual((wer, subs, dels, ins, n), (0.0, 0, 0, 0, 4))

    def test_substitutions(self) -> None:
        wer, subs, dels, ins, n = wdf.compute_wer(
            "the quick brown fox",
            "the slow brown dog",
        )
        self.assertAlmostEqual(wer, 0.5)
        self.assertEqual((subs, dels, ins, n), (2, 0, 0, 4))

    def test_deletions(self) -> None:
        wer, subs, dels, ins, n = wdf.compute_wer(
            "one two three four five",
            "one three five",
        )
        self.assertAlmostEqual(wer, 0.4)
        self.assertEqual((subs, dels, ins, n), (0, 2, 0, 5))

    def test_insertions_can_exceed_one(self) -> None:
        wer, subs, dels, ins, n = wdf.compute_wer(
            "hello world",
            "well hello there my world friend",
        )
        self.assertAlmostEqual(wer, 2.0)
        self.assertEqual((subs, dels, ins, n), (0, 0, 4, 2))

    def test_empty_reference_handling(self) -> None:
        self.assertEqual(wdf.compute_wer("", ""), (0.0, 0, 0, 0, 0))
        self.assertEqual(wdf.compute_wer("!!!", "   "), (0.0, 0, 0, 0, 0))
        wer, subs, dels, ins, n = wdf.compute_wer("", "extra words here")
        self.assertEqual((wer, subs, dels, ins, n), (1.0, 0, 0, 3, 0))

    def test_empty_hypothesis(self) -> None:
        wer, subs, dels, ins, n = wdf.compute_wer("say something now", "")
        self.assertEqual((wer, subs, dels, ins, n), (1.0, 0, 3, 0, 3))

    def test_contraction_apostrophe_preserved(self) -> None:
        wer_diff, subs, dels, ins, n = wdf.compute_wer("we can't go", "we cant go")
        self.assertAlmostEqual(wer_diff, 1.0 / 3.0)
        self.assertEqual((subs, dels, ins, n), (1, 0, 0, 3))


class TestAcousticQualityGate(unittest.TestCase):
    def test_supported_wav_formats(self) -> None:
        samples = _make_sine(1.5, amp=0.2, freq_hz=440.0, sr=16000)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p16 = root / "pcm16.wav"
            p24 = root / "pcm24.wav"
            p32 = root / "pcm32.wav"
            pf32 = root / "float32.wav"
            pst = root / "stereo16.wav"

            _write_pcm16(p16, samples)
            _write_pcm24(p24, samples)
            _write_pcm32(p32, samples)
            _write_float32(pf32, samples)
            _write_pcm16(pst, samples, channels=2)

            for wav in (p16, p24, p32, pf32, pst):
                m = wdf.measure_wav_quality(wav)
                self.assertAlmostEqual(m["duration_s"], 1.5, places=3)
                self.assertAlmostEqual(m["rms_db"], 20.0 * math.log10(0.2 / math.sqrt(2.0)), delta=0.15)
                self.assertAlmostEqual(m["peak"], 0.2, delta=0.01)
                self.assertEqual(m["clip_ratio"], 0.0)
                self.assertGreater(m["zcr"], 0.04)
                self.assertEqual(m["sil_ratio"], 0.0)
                self.assertEqual(wdf.evaluate_acoustic_gate(m), [])

    def test_rejects_clipped_silent_short_quiet_loud_long(self) -> None:
        sr = 16000
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # Clipped
            p_clip = root / "clipped.wav"
            clipped = [max(-1.0, min(1.0, 2.5 * x)) for x in _make_sine(2.0, amp=0.8, sr=sr)]
            _write_pcm16(p_clip, clipped, sr=sr)
            reasons = wdf.evaluate_acoustic_gate(wdf.measure_wav_quality(p_clip))
            self.assertIn("clipped", reasons)

            # Pure silence
            p_sil = root / "silent.wav"
            _write_pcm16(p_sil, [0.0] * (2 * sr), sr=sr)
            reasons = wdf.evaluate_acoustic_gate(wdf.measure_wav_quality(p_sil))
            self.assertIn("too_silent", reasons)
            self.assertIn("too_quiet", reasons)

            # Mostly silent (> 60% silent frames) but loud enough overall RMS
            p_sparse = root / "sparse.wav"
            sparse = _make_sine(0.6, amp=0.5, sr=sr) + ([0.0] * int(1.4 * sr))
            _write_pcm16(p_sparse, sparse, sr=sr)
            m_sparse = wdf.measure_wav_quality(p_sparse)
            self.assertGreater(m_sparse["sil_ratio"], 0.60)
            self.assertIn("too_silent", wdf.evaluate_acoustic_gate(m_sparse))

            # Too short
            p_short = root / "short.wav"
            _write_pcm16(p_short, _make_sine(0.5, amp=0.2, sr=sr), sr=sr)
            self.assertIn("too_short", wdf.evaluate_acoustic_gate(wdf.measure_wav_quality(p_short)))

            # Too long
            p_long = root / "long.wav"
            _write_pcm16(p_long, _make_sine(15.5, amp=0.2, sr=sr), sr=sr)
            self.assertIn("too_long", wdf.evaluate_acoustic_gate(wdf.measure_wav_quality(p_long)))

            # Too quiet (above silence frame threshold 0.003 so sil_ratio=0, below -36 dB)
            p_quiet = root / "quiet.wav"
            _write_pcm16(p_quiet, _make_sine(2.0, amp=0.01, sr=sr), sr=sr)
            m_quiet = wdf.measure_wav_quality(p_quiet)
            self.assertLess(m_quiet["rms_db"], -36.0)
            self.assertIn("too_quiet", wdf.evaluate_acoustic_gate(m_quiet))

            # Too loud (RMS > -6 dBFS)
            p_loud = root / "loud.wav"
            _write_pcm16(p_loud, _make_sine(2.0, amp=0.9, sr=sr), sr=sr)
            m_loud = wdf.measure_wav_quality(p_loud)
            self.assertGreater(m_loud["rms_db"], -6.0)
            self.assertIn("too_loud", wdf.evaluate_acoustic_gate(m_loud))


class TestManifestFilterAndSelfTest(unittest.TestCase):
    def test_end_to_end_manifest_filter(self) -> None:
        sr = 16000
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            w_good1 = root / "g1.wav"
            w_good2 = root / "g2.wav"
            w_bad_wer = root / "bad_wer.wav"
            w_clip = root / "clip.wav"
            w_short = root / "short.wav"
            w_whisper = root / "whisper.wav"

            _write_pcm16(w_good1, _make_sine(2.0, amp=0.2, sr=sr), sr=sr)
            _write_pcm16(w_good2, _make_sine(2.0, amp=0.2, sr=sr), sr=sr)
            _write_pcm16(w_bad_wer, _make_sine(2.0, amp=0.2, sr=sr), sr=sr)
            _write_pcm16(w_clip, [max(-1.0, min(1.0, 2.0 * x)) for x in _make_sine(2.0, amp=0.8, sr=sr)], sr=sr)
            _write_pcm16(w_short, _make_sine(0.4, amp=0.2, sr=sr), sr=sr)
            _write_pcm16(w_whisper, _make_sine(2.0, amp=0.2, sr=sr), sr=sr)

            in_m = root / "in.jsonl"
            out_m = root / "out.jsonl"
            out_r = root / "report.json"

            rows = [
                {
                    "path": str(w_good1),
                    "source_dataset": "vctk",
                    "text": "The twenty words here are all cleanly spoken so one single error yields exactly five percent word error rate today.",
                    "asr_text": "the twenty words here are all cleanly spoken so one single error yields exactly five percent word error rate today",
                },
                {
                    "path": str(w_good2),
                    "source_dataset": "expresso",
                    "text": "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty",
                    "asr_text": "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen zero",
                },
                {
                    "path": str(w_bad_wer),
                    "source_dataset": "vctk",
                    "text": "one two three four",
                    "asr_text": "one foo bar four",  # WER = 0.50
                },
                {
                    "path": str(w_clip),
                    "source_dataset": "archive_otr",
                    "text": "clean words clipped audio",
                    "asr_text": "clean words clipped audio",  # WER = 0.0
                },
                {
                    "path": str(w_short),
                    "source_dataset": "archive_otr",
                    "text": "too short clip",
                    "asr_text": "too short clip",  # WER = 0.0
                },
                {
                    "path": str(w_whisper),
                    "source_dataset": "expresso",
                    "text": "lazy whisper fallback works",
                    # no asr_text -> filled via injected transcriber
                },
            ]
            in_m.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            called_paths: list[str] = []

            def fake_tx(audio_path: str) -> str:
                called_paths.append(audio_path)
                return "lazy whisper fallback works"

            report = wdf.filter_manifest_for_distill(
                in_m,
                out_m,
                out_r,
                max_wer=0.05,
                transcriber=fake_tx,
            )

            # Whisper should only be called for the single clip lacking asr_text.
            self.assertEqual(called_paths, [str(w_whisper)])

            self.assertEqual(report["total"], 6)
            self.assertEqual(report["accepted"], 3)
            self.assertEqual(report["rejected"], 3)
            self.assertAlmostEqual(report["accept_rate"], 0.5)
            self.assertEqual(report["reject_reasons"]["high_wer"], 1)
            self.assertEqual(report["reject_reasons"]["clipped"], 1)
            self.assertEqual(report["reject_reasons"]["too_short"], 1)

            # Scored WER values: [0.0, 0.05, 0.50, 0.0, 0.0, 0.0] -> mean=0.55/6, p95=0.3875
            self.assertAlmostEqual(report["mean_wer"], 0.55 / 6.0, places=5)
            sorted_wers = sorted([0.0, 0.05, 0.50, 0.0, 0.0, 0.0])
            expected_p95 = sorted_wers[4] + (0.95 * 5 - 4) * (sorted_wers[5] - sorted_wers[4])
            self.assertAlmostEqual(report["p95_wer"], expected_p95, places=5)
            self.assertAlmostEqual(report["accepted_mean_wer"], 0.05 / 3.0, places=5)

            self.assertEqual(report["by_source"]["vctk"]["accepted"], 1)
            self.assertEqual(report["by_source"]["vctk"]["rejected"], 1)
            self.assertEqual(report["by_source"]["expresso"]["accepted"], 2)
            self.assertEqual(report["by_source"]["archive_otr"]["accepted"], 0)
            self.assertEqual(report["by_source"]["archive_otr"]["rejected"], 2)
            self.assertIn("precomputed", report["asr_backends_used"])
            self.assertIn("injected", report["asr_backends_used"])

            # Verify output manifest JSONL contents
            out_lines = [json.loads(ln) for ln in out_m.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(out_lines), 3)
            for rec in out_lines:
                self.assertIn("wer", rec)
                self.assertLessEqual(rec["wer"], 0.05)
                self.assertIn("acoustic_metrics", rec)
                self.assertIn("asr_text", rec)

            # Verify report JSON on disk matches return value
            disk_report = json.loads(out_r.read_text(encoding="utf-8"))
            self.assertEqual(disk_report, report)

    def test_cuda_fallback_candidate_order(self) -> None:
        self.assertEqual(
            wdf._whisper_backend_candidates("auto", cuda_available=True),
            [
                ("faster_whisper", "cuda"),
                ("transformers", "cuda"),
                ("transformers", "cpu"),
                ("faster_whisper", "cpu"),
            ],
        )
        self.assertEqual(
            wdf._whisper_backend_candidates("auto", cuda_available=False),
            [("faster_whisper", "cpu"), ("transformers", "cpu")],
        )

    def test_cli_self_test(self) -> None:
        script = SCRIPT_DIR / "wer_distill_filter.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--self-test"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
        self.assertIn("[WER-FILTER][SELF-TEST] PASS", proc.stdout)

    def test_stdlib_only_import(self) -> None:
        code = (
            "import sys; sys.path.insert(0, %r); import wer_distill_filter; "
            "assert not any(m in sys.modules for m in ('torch', 'faster_whisper', 'transformers', 'numpy'))"
            % str(SCRIPT_DIR)
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
