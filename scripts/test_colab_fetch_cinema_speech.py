#!/usr/bin/env python3
"""Stdlib unit tests for scripts/colab_fetch_cinema_speech.py."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
from unittest import mock
import zipfile

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPT = SCRIPT_DIR / "colab_fetch_cinema_speech.py"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import colab_fetch_cinema_speech as fetcher  # noqa: E402


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(SCRIPT_DIR.parent),
        text=True,
        capture_output=True,
        check=False,
    )


class TestColabFetchCinemaSpeech(unittest.TestCase):
    def test_stdlib_only_imports_at_module_load(self) -> None:
        # Importing the module must not eagerly pull heavy HF/datasets/soundfile packages.
        code = (
            "import sys; sys.path.insert(0, %r); "
            "import colab_fetch_cinema_speech; "
            "bad = [m for m in ('datasets', 'huggingface_hub', 'soundfile', 'pyarrow', 'torch') if m in sys.modules]; "
            "assert not bad, f'eager heavy imports: {bad}'"
        ) % str(SCRIPT_DIR)
        res = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True, check=False)
        self.assertEqual(res.returncode, 0, msg=res.stderr)

    def test_dry_run_firewall_and_profiles(self) -> None:
        for profile in ("quick", "cinema", "full"):
            with self.subTest(profile=profile):
                res = run_cli("--dry-run", "--profile", profile)
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                out = res.stdout
                self.assertIn("raw_wavs_clean", out)
                self.assertIn("raw_wavs_acting", out)
                self.assertIn("speech_manifest.jsonl", out)
                self.assertIn("sanchit-gandhi/vctk", out)
                self.assertIn("ylacombe/expresso", out)
                self.assertIn("parler-tts/libritts_r_filtered", out)
                self.assertIn("xbgoose/ravdess", out)
                self.assertIn("MikhailT/lj-speech", out)
                self.assertIn("GTSinger/GTSinger", out)
                self.assertIn("deepvk/NonverbalTTS", out)
                self.assertIn("niobures/EmoV-DB", out)
                self.assertIn("TTS-AGI/voice-acting-pipeline-output", out)
                self.assertIn("Arsenal/StoryTTS", out)
                self.assertIn("HKUSTAudio/ISCSLP2026-CoT-TTS", out)
                self.assertIn("FreedomIntelligence/ExpressiveSpeech", out)
                self.assertIn("archive.org/otr", out)

    def test_skip_archive_excludes_archive_sources(self) -> None:
        res = run_cli("--dry-run", "--skip-archive")
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertNotIn('"archive_otr"', res.stdout)
        self.assertNotIn('"archive_noir"', res.stdout)
        self.assertNotIn('"archive_librivox"', res.stdout)

    def test_public_only_filters_and_refuses_explicit_research(self) -> None:
        res = run_cli("--dry-run", "--public-only")
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        payload = json.loads(res.stdout[res.stdout.index("{") :])
        tiers = {item["license_tier"] for item in payload["sources"]}
        self.assertEqual(tiers, {"PUBLIC_OK"})
        selected_keys = {item["key"] for item in payload["sources"]}
        self.assertNotIn("archive_otr", selected_keys)
        self.assertNotIn("archive_noir", selected_keys)
        for approved in ("vctk", "libritts_r", "lj_speech", "nonverbal_tts", "archive_librivox"):
            self.assertIn(approved, selected_keys)

        for key in ("archive_otr", "archive_noir"):
            spec = fetcher.SOURCE_REGISTRY[key]
            self.assertEqual(spec.license_tier, "RESEARCH_LOCAL_ONLY")
            self.assertEqual(spec.license_spdx, "Archival-Verify-PD")

        for blocked in ("expresso", "archive_otr", "archive_noir"):
            with self.subTest(blocked=blocked):
                bad = run_cli("--dry-run", "--public-only", "--sources", blocked)
                self.assertEqual(bad.returncode, 2, msg=f"stdout={bad.stdout}\nstderr={bad.stderr}")
                self.assertIn("REFUSED", bad.stderr)
                self.assertIn("RESEARCH_LOCAL_ONLY", bad.stderr)

        approved_csv = "vctk,libritts_r,lj_speech,nonverbal_tts,archive_librivox"
        ok = run_cli("--public-only", "--sources", approved_csv, "--dry-run")
        self.assertEqual(ok.returncode, 0, msg=f"stdout={ok.stdout}\nstderr={ok.stderr}")
        ok_payload = json.loads(ok.stdout[ok.stdout.index("{") :])
        ok_keys = [item["key"] for item in ok_payload["sources"]]
        self.assertEqual(
            ok_keys,
            ["vctk", "libritts_r", "lj_speech", "nonverbal_tts", "archive_librivox"],
        )
        self.assertEqual({item["license_tier"] for item in ok_payload["sources"]}, {"PUBLIC_OK"})
        forbidden = {
            "expresso",
            "ravdess",
            "gtsinger",
            "iscslp_movie_en1",
            "expressive_speech",
            "archive_otr",
            "archive_noir",
            "voice_acting_pipeline",
            "story_tts",
        }
        self.assertTrue(forbidden.isdisjoint(ok_keys))

    def test_self_test_passes(self) -> None:
        res = run_cli("--self-test")
        self.assertEqual(res.returncode, 0, msg=f"stdout={res.stdout}\nstderr={res.stderr}")
        self.assertIn("[SELF-TEST] PASS", res.stdout)

    def test_vad_segmentation_and_65hz_hum_attenuation(self) -> None:
        sr = fetcher.TARGET_SAMPLE_RATE
        sig = fetcher._synth_speech_like_signal(
            sr,
            [(0.4, 3.6), (4.8, 8.2)],
            total_s=9.0,
            amp=0.4,
            noise_amp=0.001,
            hum_amp=0.12,
            hf_amp=0.10,
        )
        # Verify 65 Hz high-pass measurably attenuates 60 Hz hum.
        hum_only = [0.25 * math.sin(2.0 * math.pi * 60.0 * i / sr) for i in range(sr * 2)]
        hum_filt = fetcher._apply_highpass_1st_order(hum_only, sr, 65.0)
        rms_before = fetcher.compute_audio_metrics(hum_only, sr)["rms"]
        rms_after = fetcher.compute_audio_metrics(hum_filt[sr // 2 :], sr)["rms"]
        self.assertLess(rms_after, rms_before * 0.85, "65 Hz high-pass should attenuate 60 Hz hum")

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "radio_drama.wav"
            out = Path(td) / "acting_out"
            fetcher.write_wav_pcm16(src, sig, sr)
            segs, _rej = fetcher.clean_and_segment_audio(
                src,
                out,
                "drama_ep1",
                acoustic_role="acting",
                highpass_hz=65.0,
                prefer_ffmpeg=False,
            )
            self.assertEqual(len(segs), 2)
            for seg in segs:
                self.assertGreaterEqual(seg["duration_s"], 2.0)
                self.assertLessEqual(seg["duration_s"], 12.0)
                self.assertGreaterEqual(seg["snr_db"], fetcher.MIN_SNR_ACTING_DB)
                self.assertTrue(Path(seg["path"]).is_file())

    def test_firewall_rejections_and_clean_vs_acting_snr_gate(self) -> None:
        sr = fetcher.TARGET_SAMPLE_RATE
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "out"

            # Clipped signal (>0.005 clip ratio)
            clipped = root / "clipped.wav"
            fetcher.write_wav_pcm16(clipped, [1.0 if (i % 20) < 10 else -1.0 for i in range(sr * 3)], sr)
            segs, rej = fetcher.clean_and_segment_audio(clipped, out, "c", acoustic_role="clean", prefer_ffmpeg=False)
            self.assertEqual(segs, [])
            self.assertIn("clipped", rej)

            # Silent signal (rms < 0.01)
            silent = root / "silent.wav"
            fetcher.write_wav_pcm16(silent, [0.001 * math.sin(i * 0.05) for i in range(sr * 3)], sr)
            segs, rej = fetcher.clean_and_segment_audio(silent, out, "s", acoustic_role="clean", prefer_ffmpeg=False)
            self.assertEqual(segs, [])
            self.assertIn("silent", rej)

            # Constant music/noise bed (low dynamic SNR)
            bed = root / "music_bed.wav"
            bed_sig = [0.18 * math.sin(2.0 * math.pi * 240.0 * i / sr) + 0.12 * math.sin(2.0 * math.pi * 360.0 * i / sr) for i in range(sr * 4)]
            fetcher.write_wav_pcm16(bed, bed_sig, sr)
            segs, rej = fetcher.clean_and_segment_audio(bed, out, "b", acoustic_role="acting", prefer_ffmpeg=False)
            self.assertEqual(segs, [])
            self.assertIn("low_snr_or_bed", rej)

            # Ultra-narrowband pure low-freq tone rejected on clean role HF check
            narrow = root / "narrow.wav"
            narrow_sig = fetcher._synth_speech_like_signal(
                sr, [(0.3, 3.2)], total_s=3.8, amp=0.45, noise_amp=0.0005, hf_amp=0.0
            )
            fetcher.write_wav_pcm16(narrow, narrow_sig, sr)
            segs, rej = fetcher.clean_and_segment_audio(
                narrow, out, "n", acoustic_role="clean", min_hf_ratio=0.002, prefer_ffmpeg=False
            )
            self.assertEqual(segs, [])
            self.assertIn("ultra_narrowband", rej)

            # Moderate-SNR clip (~13 dB) must be REJECTED by clean (>=16 dB) but ACCEPTED by acting (>=10 dB).
            mid_snr = fetcher._synth_speech_like_signal(
                sr, [(0.3, 3.2)], total_s=4.0, amp=0.45, noise_amp=0.075, hf_amp=0.08
            )
            metrics = fetcher.compute_audio_metrics(mid_snr, sr)
            self.assertGreaterEqual(metrics["snr_est_db"], 10.0)
            self.assertLess(metrics["snr_est_db"], 16.0)
            ok_clean, reason_clean, _ = fetcher.evaluate_segment_firewall(
                mid_snr, sr, acoustic_role="clean"
            )
            ok_acting, reason_acting, _ = fetcher.evaluate_segment_firewall(
                mid_snr, sr, acoustic_role="acting"
            )
            self.assertFalse(ok_clean, f"Expected clean firewall rejection, got {reason_clean} ({metrics})")
            self.assertTrue(ok_acting, f"Expected acting acceptance, got {reason_acting} ({metrics})")

            # Held-out exclusion substrings
            for bad_name in ("spk-fresh-01.wav", "spk_fresh_02.wav", "._mac.wav"):
                bad_p = root / bad_name
                fetcher.write_wav_pcm16(bad_p, mid_snr, sr)
                segs, rej = fetcher.clean_and_segment_audio(bad_p, out, "x", prefer_ffmpeg=False)
                self.assertEqual(segs, [])
                self.assertEqual(rej.get("excluded_path"), 1)

    def test_manifest_schema_contract(self) -> None:
        rec = fetcher.build_manifest_record(
            path="/content/ursula_matrix/raw_wavs_acting/nonverbal_tts/clip_001.wav",
            speaker_id="spk 01!",
            source_dataset="nonverbal_tts",
            channel_tag="nonverbal",
            emotion="amused",
            nonverbal_tags=["laugh", "breath"],
            text="Ha! That was close.",
            duration_s=3.45,
            snr_db=18.2,
            hf_ratio=0.042,
            license_tier="PUBLIC_OK",
            acoustic_role="acting",
            split="train",
        )
        self.assertEqual(set(rec.keys()), set(fetcher.MANIFEST_REQUIRED_FIELDS))
        self.assertEqual(fetcher.validate_manifest_record(rec), [])

        bad = dict(rec)
        bad["acoustic_role"] = "clean"
        bad["snr_db"] = 12.0
        self.assertTrue(fetcher.validate_manifest_record(bad))

    def test_updated_source_specs_l1_l2_l3(self) -> None:
        lj = fetcher.SOURCE_REGISTRY["lj_speech"]
        self.assertEqual(lj.backend, "hf_datasets")
        self.assertEqual(lj.repo_id, "MikhailT/lj-speech")
        self.assertEqual(lj.split_hint, "full")
        self.assertNotIn("keithito/lj_speech", lj.fallback_repos)
        self.assertIn("LJSpeech-1.1.tar.bz2", lj.notes)

        emov = fetcher.SOURCE_REGISTRY["emovdb"]
        self.assertEqual(emov.backend, "hf_repo_files")
        self.assertEqual(emov.repo_id, "niobures/EmoV-DB")
        self.assertEqual(emov.subdir_filter, "emov_db/")
        self.assertIn("Abhinay45/EmovDB", emov.notes)

        story = fetcher.SOURCE_REGISTRY["story_tts"]
        self.assertEqual(story.backend, "hf_zip")
        self.assertEqual(story.repo_id, "Arsenal/StoryTTS")
        self.assertIn("StoryTTS.zip", story.notes)

        self.assertLessEqual(fetcher.ARCHIVE_ITEM_TIMEOUT_S, 25.0)

    def test_zip_member_safety_and_zip_slip_guard(self) -> None:
        def _info(name: str, *, mode: int = 0o100644) -> zipfile.ZipInfo:
            zi = zipfile.ZipInfo("placeholder")
            zi.filename = name  # bypass ZipInfo.__init__ NUL truncation to test our guard directly
            zi.external_attr = mode << 16
            return zi

        self.assertEqual(fetcher.is_safe_zip_member(_info("StoryTTS/ep1/seg001.wav")), (True, "ok"))
        self.assertEqual(fetcher.is_safe_zip_member(_info("StoryTTS/ep1/")), (False, "dir"))
        self.assertEqual(fetcher.is_safe_zip_member(_info("StoryTTS/transcript.txt")), (False, "non_audio"))
        for bad in (
            "../evil.wav",
            "StoryTTS/../../evil.wav",
            "/etc/evil.wav",
            "\\windows\\evil.wav",
            "C:\\evil.wav",
            "StoryTTS/a\x00b.wav",
        ):
            with self.subTest(bad=bad):
                ok, reason = fetcher.is_safe_zip_member(_info(bad))
                self.assertFalse(ok)
                self.assertEqual(reason, "unsafe_path")
        ok_sym, reason_sym = fetcher.is_safe_zip_member(_info("StoryTTS/link.wav", mode=0o120777))
        self.assertFalse(ok_sym)
        self.assertEqual(reason_sym, "unsafe_symlink")
        for excl in ("StoryTTS/spk-fresh-01.wav", "StoryTTS/_fresh_02.wav", "StoryTTS/._mac.wav"):
            ok_ex, reason_ex = fetcher.is_safe_zip_member(_info(excl))
            self.assertFalse(ok_ex)
            self.assertEqual(reason_ex, "excluded_path")

    def test_fetch_hf_zip_source_extracts_valid_and_blocks_unsafe(self) -> None:
        sr = fetcher.TARGET_SAMPLE_RATE
        sig = fetcher._synth_speech_like_signal(
            sr, [(0.3, 3.2)], total_s=3.8, amp=0.45, noise_amp=0.001, hf_amp=0.10
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            good_wav = root / "good.wav"
            fetcher.write_wav_pcm16(good_wav, sig, sr)
            wav_bytes = good_wav.read_bytes()

            zip_path = root / "StoryTTS.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("StoryTTS/ep1/seg001.wav", wav_bytes)
                zf.writestr("../escape.wav", wav_bytes)
                zf.writestr("/abs_escape.wav", wav_bytes)
                zf.writestr("StoryTTS/spk-fresh-holdout.wav", wav_bytes)
                zf.writestr("StoryTTS/transcript.txt", b"hello world")
                sym = zipfile.ZipInfo("StoryTTS/sym.wav")
                sym.external_attr = 0o120777 << 16
                zf.writestr(sym, b"/etc/passwd")

            fake_hf = types.SimpleNamespace(
                list_repo_files=lambda repo_id, repo_type="dataset": ["StoryTTS.zip", "transcript"],
                hf_hub_download=lambda repo_id, filename, repo_type="dataset": str(zip_path),
            )
            out_dir = root / "raw_wavs_acting"
            manifest = root / "speech_manifest.jsonl"
            spec = fetcher.SOURCE_REGISTRY["story_tts"]
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
                added, rej = fetcher.fetch_hf_zip_source(
                    spec,
                    out_dir,
                    manifest,
                    max_clips=5,
                    highpass_hz=65.0,
                    seen_paths=set(),
                    existing_count=0,
                )
            self.assertEqual(added, 1, msg=f"rejects={rej}")
            self.assertEqual(rej.get("unsafe_path"), 2)
            self.assertEqual(rej.get("excluded_path"), 1)
            self.assertEqual(rej.get("unsafe_symlink"), 1)
            self.assertFalse((root.parent / "escape.wav").exists())
            lines = manifest.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            rec = json.loads(lines[0])
            self.assertEqual(fetcher.validate_manifest_record(rec), [])
            self.assertEqual(rec["source_dataset"], "story_tts")

    def test_per_source_timeout_cli_and_deadline_guards(self) -> None:
        # CLI dry-run reflects default (unlimited) and explicit --per-source-timeout.
        res_def = run_cli("--dry-run", "--sources", "story_tts")
        self.assertEqual(res_def.returncode, 0, msg=res_def.stderr)
        self.assertIn("Per-source timeout: unlimited", res_def.stdout)

        res_to = run_cli("--dry-run", "--sources", "story_tts", "--per-source-timeout", "42")
        self.assertEqual(res_to.returncode, 0, msg=res_to.stderr)
        self.assertIn("Per-source timeout: 42.0s", res_to.stdout)

        sr = fetcher.TARGET_SAMPLE_RATE
        sig = fetcher._synth_speech_like_signal(
            sr, [(0.3, 3.2)], total_s=3.8, amp=0.45, noise_amp=0.001, hf_amp=0.10
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav_path = root / "sample.wav"
            fetcher.write_wav_pcm16(wav_path, sig, sr)
            wav_bytes = wav_path.read_bytes()
            out_dir = root / "out"
            manifest = root / "manifest.jsonl"

            # 1. fetch_archive_org_source enforces <=25s timeout and stops cleanly on deadline.
            dl_timeouts: list[float] = []
            meta_calls: list[str] = []
            fake_clock = [100.0]

            def fake_monotonic() -> float:
                return fake_clock[0]

            def fake_get_json(url: str, timeout_s: float = 30.0) -> dict:
                if "advancedsearch.php" in url:
                    return {"response": {"docs": [{"identifier": "item1", "title": "Drama 1"}, {"identifier": "item2", "title": "Drama 2"}]}}
                meta_calls.append(url)
                return {"files": [{"name": "ep1.wav", "size": len(wav_bytes)}]}

            def fake_dl(url: str, dst: Path, max_bytes: int = 120 * 1024 * 1024, timeout_s: float = 25.0, *, deadline: float | None = None) -> bool:
                dl_timeouts.append(timeout_s)
                dst.write_bytes(wav_bytes)
                fake_clock[0] += 60.0  # trip deadline right after first item downloads
                return True

            with (
                mock.patch.object(fetcher.time, "monotonic", side_effect=fake_monotonic),
                mock.patch.object(fetcher, "_http_get_json", side_effect=fake_get_json),
                mock.patch.object(fetcher, "_http_download", side_effect=fake_dl),
            ):
                _added, rej = fetcher.fetch_archive_org_source(
                    fetcher.SOURCE_REGISTRY["archive_otr"],
                    out_dir,
                    manifest,
                    max_clips=10,
                    highpass_hz=65.0,
                    seen_paths=set(),
                    existing_count=0,
                    per_source_timeout=30.0,
                )
            self.assertEqual(rej.get("source_timeout"), 1)
            self.assertEqual(len(meta_calls), 1, "should stop before fetching second item after deadline")
            self.assertTrue(dl_timeouts and all(t <= 25.0 for t in dl_timeouts))

            # 2. fetch_hf_tar_source stops cleanly after first shard trips deadline.
            tar_path = root / "emotion.tar"
            with tarfile.open(tar_path, "w") as tf:
                ti = tarfile.TarInfo("a.wav")
                ti.size = len(wav_bytes)
                import io

                tf.addfile(ti, io.BytesIO(wav_bytes))
            tar_calls: list[str] = []
            fake_clock[0] = 200.0

            def fake_tar_dl(repo_id: str, filename: str, repo_type: str = "dataset") -> str:
                tar_calls.append(filename)
                fake_clock[0] += 50.0
                return str(tar_path)

            fake_hf_tar = types.SimpleNamespace(
                list_repo_files=lambda repo_id, repo_type="dataset": ["emotion_1.tar", "emotion_2.tar"],
                hf_hub_download=fake_tar_dl,
            )
            with (
                mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf_tar}),
                mock.patch.object(fetcher.time, "monotonic", side_effect=fake_monotonic),
            ):
                _added, rej = fetcher.fetch_hf_tar_source(
                    fetcher.SOURCE_REGISTRY["voice_acting_pipeline"],
                    out_dir,
                    manifest,
                    max_clips=10,
                    highpass_hz=65.0,
                    seen_paths=set(),
                    existing_count=0,
                    per_source_timeout=20.0,
                )
            self.assertEqual(rej.get("source_timeout"), 1)
            self.assertEqual(tar_calls, ["emotion_1.tar"])

            # 3. fetch_hf_zip_source stops cleanly before extracting next member.
            zip_path = root / "multi.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("ep/a.wav", wav_bytes)
                zf.writestr("ep/b.wav", wav_bytes)
            fake_clock[0] = 300.0

            def fake_zip_dl(repo_id: str, filename: str, repo_type: str = "dataset") -> str:
                fake_clock[0] += 50.0
                return str(zip_path)

            fake_hf_zip = types.SimpleNamespace(
                list_repo_files=lambda repo_id, repo_type="dataset": ["multi.zip"],
                hf_hub_download=fake_zip_dl,
            )
            with (
                mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf_zip}),
                mock.patch.object(fetcher.time, "monotonic", side_effect=fake_monotonic),
            ):
                added, rej = fetcher.fetch_hf_zip_source(
                    fetcher.SOURCE_REGISTRY["story_tts"],
                    out_dir,
                    manifest,
                    max_clips=10,
                    highpass_hz=65.0,
                    seen_paths=set(),
                    existing_count=0,
                    per_source_timeout=20.0,
                )
            self.assertEqual(added, 0)
            self.assertEqual(rej.get("source_timeout"), 1)

            # 4. fetch_hf_repo_files_source stops cleanly before downloading second file.
            file_calls: list[str] = []
            fake_clock[0] = 400.0

            def fake_file_dl(repo_id: str, filename: str, repo_type: str = "dataset") -> str:
                file_calls.append(filename)
                fake_clock[0] += 50.0
                return str(wav_path)

            fake_hf_files = types.SimpleNamespace(
                list_repo_files=lambda repo_id, repo_type="dataset": ["emov_db/bea/a.wav", "emov_db/bea/b.wav"],
                hf_hub_download=fake_file_dl,
            )
            with (
                mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf_files}),
                mock.patch.object(fetcher.time, "monotonic", side_effect=fake_monotonic),
            ):
                _added, rej = fetcher.fetch_hf_repo_files_source(
                    fetcher.SOURCE_REGISTRY["emovdb"],
                    out_dir,
                    manifest,
                    max_clips=10,
                    highpass_hz=0.0,
                    seen_paths=set(),
                    existing_count=0,
                    per_source_timeout=20.0,
                )
            self.assertEqual(rej.get("source_timeout"), 1)
            self.assertEqual(file_calls, ["emov_db/bea/a.wav"])

    def test_extract_row_text_and_ravdess_statements(self) -> None:
        # libritts_r: skips empty text, prefers text_normalized over text_original
        self.assertEqual(
            fetcher._extract_row_text(
                {
                    "text": "   ",
                    "text_normalized": "  Hello from LibriTTS-R.  ",
                    "text_original": "Raw original.",
                }
            ),
            "Hello from LibriTTS-R.",
        )
        self.assertEqual(
            fetcher._extract_row_text({"text": "", "text_original": "Fallback original."}),
            "Fallback original.",
        )
        # ravdess standard statements (int and zero-padded str)
        self.assertEqual(
            fetcher._extract_row_text({"text": "", "statement": 1}),
            "Kids are talking by the door.",
        )
        self.assertEqual(
            fetcher._extract_row_text({"statement": "01"}),
            "Kids are talking by the door.",
        )
        self.assertEqual(
            fetcher._extract_row_text({"text": None, "statement": 2}),
            "Dogs are sitting by the door.",
        )
        self.assertEqual(
            fetcher._extract_row_text({"statement": "02"}),
            "Dogs are sitting by the door.",
        )
        # lj_speech spoken_text and remaining fallbacks
        self.assertEqual(
            fetcher._extract_row_text({"spoken_text": "Printing, in the only sense."}),
            "Printing, in the only sense.",
        )
        self.assertEqual(
            fetcher._extract_row_text({"utterance": "Watch out!"}),
            "Watch out!",
        )
        self.assertEqual(
            fetcher._extract_row_text({"text": "  ", "caption": None, "statement": False}),
            "",
        )

    def test_native_sr_hz_defaults_overrides_and_validation(self) -> None:
        # Default falls back to SourceSpec.default_native_sr_hz
        expected_defaults = {
            "vctk": 48000,
            "expresso": 48000,
            "libritts_r": 24000,
            "ravdess": 48000,
            "lj_speech": 22050,
            "gtsinger": 48000,
            "nonverbal_tts": 24000,
            "emovdb": 16000,
            "archive_otr": 16000,
            "archive_noir": 16000,
            "archive_librivox": 22050,
        }
        for src_key, expected_sr in expected_defaults.items():
            with self.subTest(source=src_key):
                rec = fetcher.build_manifest_record(
                    path=f"/tmp/{src_key}/clip.wav",
                    speaker_id="spk",
                    source_dataset=src_key,
                    channel_tag=fetcher.SOURCE_REGISTRY[src_key].channel_tag,
                    emotion="neutral",
                    nonverbal_tags=[],
                    text="Test sentence.",
                    duration_s=3.0,
                    snr_db=20.0,
                    hf_ratio=0.02,
                    license_tier=fetcher.SOURCE_REGISTRY[src_key].license_tier,
                    acoustic_role=fetcher.SOURCE_REGISTRY[src_key].acoustic_role,
                    split="train",
                )
                self.assertEqual(rec["native_sr_hz"], expected_sr)
                self.assertEqual(fetcher.validate_manifest_record(rec), [])

        # Explicit native_sr_hz overrides source default
        rec_override = fetcher.build_manifest_record(
            path="/tmp/libritts_r/clip.wav",
            speaker_id="spk",
            source_dataset="libritts_r",
            channel_tag="audiobook",
            emotion="neutral",
            nonverbal_tags=[],
            text="Line.",
            duration_s=3.0,
            snr_db=22.0,
            hf_ratio=0.03,
            native_sr_hz=16000,
            license_tier="PUBLIC_OK",
            acoustic_role="clean",
            split="train",
        )
        self.assertEqual(rec_override["native_sr_hz"], 16000)

        for bad_sr in (0, -16000, True):
            with self.assertRaises(ValueError):
                fetcher.build_manifest_record(
                    path="/tmp/vctk/clip.wav",
                    speaker_id="spk",
                    source_dataset="vctk",
                    channel_tag="studio",
                    emotion="neutral",
                    nonverbal_tags=[],
                    text="Line.",
                    duration_s=3.0,
                    snr_db=22.0,
                    hf_ratio=0.03,
                    native_sr_hz=bad_sr,  # type: ignore[arg-type]
                    license_tier="PUBLIC_OK",
                    acoustic_role="clean",
                    split="train",
                )
            bad_rec = dict(rec_override)
            bad_rec["native_sr_hz"] = bad_sr
            self.assertTrue(any("native_sr_hz" in e for e in fetcher.validate_manifest_record(bad_rec)))

        # Real WAV header probe reads pre-resample rate (22050 Hz)
        with tempfile.TemporaryDirectory() as td:
            wav22 = Path(td) / "sr22k.wav"
            fetcher.write_wav_pcm16(wav22, [0.1] * 2205, 22050)
            self.assertEqual(fetcher._probe_audio_native_sr_hz(wav22), 22050)

    def test_fetch_hf_datasets_preserves_native_sr_and_rich_text(self) -> None:
        sr = 24000
        sig = fetcher._synth_speech_like_signal(
            sr, [(0.3, 3.2)], total_s=3.8, amp=0.45, noise_amp=0.001, hf_amp=0.10
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav_path = root / "uttr.wav"
            fetcher.write_wav_pcm16(wav_path, sig, sr)
            wav_bytes = wav_path.read_bytes()
            rows = [
                {
                    "audio": {"bytes": wav_bytes, "sampling_rate": 24000},
                    "speaker_id": "101",
                    "text": "",
                    "text_normalized": "The rain fell softly all night.",
                },
                {
                    "audio": {"bytes": wav_bytes, "sampling_rate": 48000},
                    "actor": "04",
                    "statement": "02",
                },
            ]

            class _FakeDS:
                def cast_column(self, _col: str, _feat: object) -> "_FakeDS":
                    return self

                def __iter__(self):
                    return iter(rows)

            fake_datasets = types.SimpleNamespace(
                Audio=lambda decode=False: ("Audio", decode),
                load_dataset=lambda *args, **kwargs: _FakeDS(),
            )
            out_dir = root / "raw_wavs_clean"
            manifest = root / "speech_manifest.jsonl"
            with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
                added, _rej = fetcher.fetch_hf_datasets_source(
                    fetcher.SOURCE_REGISTRY["libritts_r"],
                    out_dir,
                    manifest,
                    max_clips=5,
                    highpass_hz=0.0,
                    seen_paths=set(),
                    existing_count=0,
                )
            self.assertEqual(added, 2)
            recs = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(recs[0]["text"], "The rain fell softly all night.")
            self.assertEqual(recs[0]["native_sr_hz"], 24000)
            self.assertEqual(recs[1]["text"], "Dogs are sitting by the door.")
            self.assertEqual(recs[1]["native_sr_hz"], 48000)
            for rec in recs:
                self.assertEqual(fetcher.validate_manifest_record(rec), [])

    def test_needs_whisper_transcript_and_transcribe_missing(self) -> None:
        self.assertTrue(fetcher.needs_whisper_transcript(""))
        self.assertTrue(fetcher.needs_whisper_transcript("   "))
        self.assertTrue(fetcher.needs_whisper_transcript("0000"))
        self.assertTrue(fetcher.needs_whisper_transcript("Show — 09 Episode"))
        self.assertTrue(fetcher.needs_whisper_transcript("track 01", source_dataset="gtsinger"))
        self.assertTrue(fetcher.needs_whisper_transcript("Neutral 1-28 0001", source_dataset="emovdb"))
        self.assertTrue(fetcher.needs_whisper_transcript("Disgust 113-140 0133", source_dataset="emovdb"))
        self.assertTrue(fetcher.needs_whisper_transcript("amused 141 168 0159", source_dataset="emovdb"))
        self.assertFalse(
            fetcher.needs_whisper_transcript("Neutral 1-28 0001", source_dataset="emovdb", transcript_source="whisper")
        )
        self.assertFalse(
            fetcher.needs_whisper_transcript("Happy birthday to everyone here tonight.", source_dataset="emovdb")
        )
        self.assertTrue(fetcher.needs_whisper_transcript("Suspense", source_dataset="archive_otr"))
        self.assertFalse(
            fetcher.needs_whisper_transcript("Suspense", source_dataset="archive_otr", transcript_source="whisper")
        )
        self.assertFalse(fetcher.needs_whisper_transcript("Kids are talking by the door.", source_dataset="ravdess"))
        self.assertFalse(fetcher.needs_whisper_transcript("Good morning, everyone."))

        # Dry-run exposes --whisper-model / --transcribe-missing
        res_dry = run_cli("--dry-run", "--transcribe-missing", "--whisper-model", "base.en")
        self.assertEqual(res_dry.returncode, 0, msg=res_dry.stderr)
        self.assertIn("ENABLED (model=base.en)", res_dry.stdout)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav_empty = root / "empty.wav"
            wav_num = root / "num.wav"
            wav_show = root / "show.wav"
            wav_keep = root / "keep.wav"
            for wp in (wav_empty, wav_num, wav_show, wav_keep):
                fetcher.write_wav_pcm16(wp, [0.1] * 4800, 48000)

            manifest = root / "speech_manifest.jsonl"
            records = [
                fetcher.build_manifest_record(
                    path=wav_empty, speaker_id="s1", source_dataset="nonverbal_tts", channel_tag="nonverbal",
                    emotion="neutral", nonverbal_tags=[], text="", duration_s=3.0, snr_db=18.0, hf_ratio=0.02,
                    license_tier="PUBLIC_OK", acoustic_role="acting", split="train",
                ),
                fetcher.build_manifest_record(
                    path=wav_num, speaker_id="s2", source_dataset="gtsinger", channel_tag="studio",
                    emotion="neutral", nonverbal_tags=[], text="0000", duration_s=3.0, snr_db=22.0, hf_ratio=0.03,
                    license_tier="RESEARCH_LOCAL_ONLY", acoustic_role="clean", split="train",
                ),
                fetcher.build_manifest_record(
                    path=wav_show, speaker_id="s3", source_dataset="archive_otr", channel_tag="radio_drama",
                    emotion="neutral", nonverbal_tags=[], text="Show — 09 Episode", duration_s=3.0, snr_db=14.0, hf_ratio=0.01,
                    license_tier="RESEARCH_LOCAL_ONLY", acoustic_role="acting", split="train",
                ),
                fetcher.build_manifest_record(
                    path=wav_keep, speaker_id="s4", source_dataset="vctk", channel_tag="studio",
                    emotion="neutral", nonverbal_tags=[], text="Please call Stella.", duration_s=3.0, snr_db=25.0, hf_ratio=0.04,
                    license_tier="PUBLIC_OK", acoustic_role="clean", split="train",
                ),
            ]
            manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

            # Missing Whisper libs skip gracefully with warning (no exception).
            import builtins

            real_import = builtins.__import__

            def _block_whisper(name: str, *args, **kwargs):
                if name in ("faster_whisper", "transformers"):
                    raise ImportError(f"blocked {name}")
                return real_import(name, *args, **kwargs)

            with mock.patch.object(builtins, "__import__", side_effect=_block_whisper):
                summary_skip = fetcher.transcribe_missing_manifest(manifest, model_name="small.en")
            self.assertIsNone(summary_skip["backend"])
            self.assertEqual(summary_skip["needed"], 3)
            self.assertEqual(summary_skip["updated"], 0)

            # Injected transcriber fills only the 3 placeholder rows & marks transcript_source="whisper".
            seen_audio: list[str] = []

            def _fake_tx(audio_path: str) -> str:
                seen_audio.append(Path(audio_path).name)
                return f"Verbatim from {Path(audio_path).stem}."

            summary = fetcher.transcribe_missing_manifest(manifest, model_name="small.en", transcriber=_fake_tx)
            self.assertEqual(summary["updated"], 3)
            self.assertEqual(seen_audio, ["empty.wav", "num.wav", "show.wav"])
            out_recs = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(out_recs[0]["text"], "Verbatim from empty.")
            self.assertEqual(out_recs[0]["transcript_source"], "whisper")
            self.assertEqual(out_recs[1]["text"], "Verbatim from num.")
            self.assertEqual(out_recs[1]["transcript_source"], "whisper")
            self.assertEqual(out_recs[2]["text"], "Verbatim from show.")
            self.assertEqual(out_recs[2]["transcript_source"], "whisper")
            self.assertEqual(out_recs[3]["text"], "Please call Stella.")
            self.assertNotIn("transcript_source", out_recs[3])

    def test_per_speaker_cap_interleave_and_disjoint_split(self):
        # 1. Profile defaults cap quick/cinema and leave full unlimited.
        self.assertEqual(fetcher.resolve_max_clips_per_speaker("quick", -1), 12)
        self.assertEqual(fetcher.resolve_max_clips_per_speaker("cinema", -1), 20)
        self.assertEqual(fetcher.resolve_max_clips_per_speaker("full", -1), 0)
        self.assertEqual(fetcher.resolve_max_clips_per_speaker("quick", 5), 5)
        self.assertEqual(fetcher.resolve_max_clips_per_speaker("cinema", 0), 0)

        # 2. Deterministic round-robin interleaving across speakers.
        items = ["a/1", "a/2", "a/3", "b/1", "b/2", "c/1"]
        mixed = fetcher.interleave_by_speaker(items, lambda s: s.split("/")[0])
        self.assertEqual(mixed, ["a/1", "b/1", "c/1", "a/2", "b/2", "a/3"])

        # 3. fetch_hf_datasets_source enforces max_clips_per_speaker so speaker A cannot starve speaker B.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_wav = root / "sample.wav"
            sig = fetcher._synth_speech_like_signal(
                fetcher.TARGET_SAMPLE_RATE,
                [(0.3, 2.5)],
                total_s=3.0,
                amp=0.45,
                noise_amp=0.001,
                hf_amp=0.10,
            )
            fetcher.write_wav_pcm16(src_wav, sig, fetcher.TARGET_SAMPLE_RATE)
            wav_bytes = src_wav.read_bytes()

            rows = [
                {"audio": {"bytes": wav_bytes, "path": f"p225_{i}.wav", "sampling_rate": 48000}, "speaker_id": "p225", "text": f"Clip p225 {i}."}
                for i in range(5)
            ] + [
                {"audio": {"bytes": wav_bytes, "path": f"p226_{i}.wav", "sampling_rate": 48000}, "speaker_id": "p226", "text": f"Clip p226 {i}."}
                for i in range(3)
            ]

            class _FakeVctk:
                def cast_column(self, *args, **kwargs):
                    return self

                def __iter__(self):
                    return iter(rows)

            fake_datasets = types.SimpleNamespace(
                Audio=lambda decode=False: ("audio", decode),
                load_dataset=lambda *args, **kwargs: _FakeVctk(),
            )
            out_dir = root / "raw_wavs_clean"
            manifest = root / "speech_manifest.jsonl"
            with mock.patch.dict(sys.modules, {"datasets": fake_datasets}):
                added, rej = fetcher.fetch_hf_datasets_source(
                    fetcher.SOURCE_REGISTRY["vctk"],
                    out_dir,
                    manifest,
                    max_clips=4,
                    highpass_hz=0.0,
                    seen_paths=set(),
                    existing_count=0,
                    max_clips_per_speaker=2,
                )
            self.assertEqual(added, 4)
            self.assertEqual(rej.get("speaker_cap"), 3)
            recs = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
            spk_counts: dict[str, int] = {}
            for r in recs:
                spk_counts[r["speaker_id"]] = spk_counts.get(r["speaker_id"], 0) + 1
            self.assertEqual(spk_counts, {"vctk_p225": 2, "vctk_p226": 2})

            # 4. All clips of a speaker share the same hash split; explicit disjoint helper enforces speaker separation.
            p225_splits = {r["split"] for r in recs if r["speaker_id"] == "vctk_p225"}
            p226_splits = {r["split"] for r in recs if r["speaker_id"] == "vctk_p226"}
            self.assertEqual(len(p225_splits), 1)
            self.assertEqual(len(p226_splits), 1)

            train_recs, eval_recs = fetcher.split_records_disjoint_speakers(recs, eval_speakers=1)
            train_spks = {r["speaker_id"] for r in train_recs}
            eval_spks = {r["speaker_id"] for r in eval_recs}
            self.assertTrue(train_spks and eval_spks)
            self.assertEqual(train_spks & eval_spks, set())

            with self.assertRaises(ValueError):
                fetcher.split_records_disjoint_speakers([r for r in recs if r["speaker_id"] == "vctk_p225"])

            # 5. Resume counts honor existing speaker counts from disk.
            loaded_spks = fetcher.load_existing_speaker_counts(manifest)
            self.assertEqual(loaded_spks, {"vctk_p225": 2, "vctk_p226": 2})

    def test_multi_segment_vad_clears_inherited_transcript(self) -> None:
        sr = fetcher.TARGET_SAMPLE_RATE
        # Two distinct speech bursts separated by 1.2s silence -> 2 VAD segments.
        sig_multi = fetcher._synth_speech_like_signal(
            sr, [(0.3, 2.3), (3.5, 5.5)], total_s=6.0, amp=0.45, noise_amp=0.001, hf_amp=0.10
        )
        sig_single = fetcher._synth_speech_like_signal(
            sr, [(0.3, 2.3)], total_s=2.8, amp=0.45, noise_amp=0.001, hf_amp=0.10
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav_multi = root / "multi.wav"
            wav_single = root / "single.wav"
            fetcher.write_wav_pcm16(wav_multi, sig_multi, sr)
            fetcher.write_wav_pcm16(wav_single, sig_single, sr)
            manifest = root / "speech_manifest.jsonl"
            out_dir = root / "raw_wavs_clean"
            spec = fetcher.SOURCE_REGISTRY["libritts_r"]
            seen: set[str] = set()

            n_multi, rej_multi = fetcher._save_and_record_source_file(
                src_path=wav_multi,
                out_dir=out_dir,
                manifest_path=manifest,
                spec=spec,
                stem="multi_utt",
                speaker_id="libritts_r_1",
                text="Full sentence covering both halves.",
                highpass_hz=0.0,
                seen_paths=seen,
                remaining=8,
            )
            self.assertGreaterEqual(n_multi, 2, msg=f"rejects={rej_multi}")

            n_single, rej_single = fetcher._save_and_record_source_file(
                src_path=wav_single,
                out_dir=out_dir,
                manifest_path=manifest,
                spec=spec,
                stem="single_utt",
                speaker_id="libritts_r_1",
                text="One short sentence.",
                highpass_hz=0.0,
                seen_paths=seen,
                remaining=8,
            )
            self.assertEqual(n_single, 1, msg=f"rejects={rej_single}")

            recs = [json.loads(ln) for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
            multi_recs = [r for r in recs if "multi_utt" in r["path"]]
            single_recs = [r for r in recs if "single_utt" in r["path"]]
            self.assertTrue(all(r["text"] == "" for r in multi_recs), msg=multi_recs)
            self.assertTrue(all(fetcher.needs_whisper_transcript(r["text"]) for r in multi_recs))
            self.assertEqual([r["text"] for r in single_recs], ["One short sentence."])

    def test_probe_audio_native_sr_uses_soundfile_before_ffprobe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            flac = Path(td) / "clip.flac"
            flac.write_bytes(b"fLaC")
            fake_sf = types.SimpleNamespace(
                info=lambda _p: types.SimpleNamespace(samplerate=24000),
            )
            with mock.patch.dict(sys.modules, {"soundfile": fake_sf}):
                with mock.patch.object(
                    fetcher.subprocess,
                    "run",
                    side_effect=AssertionError("ffprobe must not run when soundfile.info succeeds"),
                ):
                    self.assertEqual(fetcher._probe_audio_native_sr_hz(flac, default_sr=48000), 24000)

            broken_sf = types.SimpleNamespace(
                info=mock.Mock(side_effect=RuntimeError("unreadable header")),
            )
            fake_proc = types.SimpleNamespace(returncode=0, stdout="16000\n")
            with mock.patch.dict(sys.modules, {"soundfile": broken_sf}):
                with mock.patch.object(fetcher.shutil, "which", return_value="/usr/bin/ffprobe"):
                    with mock.patch.object(fetcher.subprocess, "run", return_value=fake_proc) as run_mock:
                        self.assertEqual(fetcher._probe_audio_native_sr_hz(flac, default_sr=48000), 16000)
                        run_mock.assert_called_once()

            zero_sf = types.SimpleNamespace(
                info=lambda _p: types.SimpleNamespace(samplerate=0),
            )
            with mock.patch.dict(sys.modules, {"soundfile": zero_sf}):
                with mock.patch.object(fetcher.shutil, "which", return_value=None):
                    self.assertEqual(fetcher._probe_audio_native_sr_hz(flac, default_sr=44100), 44100)


if __name__ == "__main__":
    unittest.main()
