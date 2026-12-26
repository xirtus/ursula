#!/usr/bin/env python3
"""Unit tests for build_voice_matrix_corpus.py (stdlib unittest only)."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
import wave

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_voice_matrix_corpus as mod  # noqa: E402


def _make_sine_samples(
    duration_s: float = 0.6,
    sample_rate: int = 16000,
    freq_hz: float = 220.0,
    amplitude: float = 0.4,
) -> list[float]:
    n = int(round(duration_s * sample_rate))
    return [amplitude * math.sin(2.0 * math.pi * freq_hz * i / sample_rate) for i in range(n)]


def _write_pcm16_wav(path: Path, samples: list[float], sample_rate: int = 16000, channels: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = bytearray()
    for s in samples:
        clamped = max(-1.0, min(1.0, s))
        v = int(round(clamped * 32767.0))
        packed = struct.pack("<h", v)
        frames.extend(packed * channels)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))


def _write_float32_wav(path: Path, samples: list[float], sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = struct.pack(f"<{len(samples)}f", *samples)
    fmt_chunk = struct.pack("<HHIIHH", 3, 1, sample_rate, sample_rate * 4, 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt_chunk)) + fmt_chunk + b"data" + struct.pack("<I", len(data)) + data
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


class TestBuildVoiceMatrixCorpus(unittest.TestCase):
    def test_registry_integrity(self) -> None:
        required_keys = {
            "expresso",
            "vctk",
            "libritts_r",
            "daps",
            "nonverbal_tts",
            "nvs38k",
            "vocalsound",
            "ravdess",
            "crema_d",
            "esd",
            "emov_db",
            "ljspeech",
            "librivox_drama",
            "librivox_dialect",
            "librivox_hf",
            "otr_drama",
            "movie_en_cot_tts",
            "expressive_speech",
            "voice_acting_pipeline",
            "story_tts",
            "libritts_r_desc",
            "otrr_welles",
            "cinema_noir",
            "gtsinger",
            "vocalset",
            "opensinger",
            "m4singer",
            "synthv_48k",
            "soulx_eval",
            "humaneness_singing",
            "emilia",
            "pocket_teacher",
            "moss_teacher",
        }
        self.assertTrue(required_keys.issubset(mod.DATASET_REGISTRY.keys()))

        for key, spec in mod.DATASET_REGISTRY.items():
            self.assertEqual(spec.key, key)
            self.assertIn(spec.source_type, {"huggingface", "archive_org", "local_dir"})
            self.assertIn(spec.tier, {1, 2, 3, 4})
            self.assertIn(spec.license_tier, mod.VALID_LICENSE_TIERS)
            self.assertIn(spec.acoustic_role, mod.VALID_ACOUSTIC_ROLES)
            self.assertIn(spec.mode, mod.VALID_MODES)
            self.assertTrue(spec.license_spdx.strip(), f"{key} missing SPDX")
            self.assertGreater(spec.sample_rate, 0)
            self.assertTrue(spec.control_axes, f"{key} missing control_axes")
            self.assertEqual(spec.to_dict()["acoustic_role"], spec.acoustic_role)

        # Dead/empty mirrors must be purged from the registry.
        all_repos = {s.repo_id for s in mod.DATASET_REGISTRY.values()}
        self.assertNotIn("mythicinmemory/libritts_r_filtered", all_repos)
        self.assertNotIn("vt57299/vctk", all_repos)

        # Live verified fixes.
        self.assertEqual(mod.DATASET_REGISTRY["libritts_r"].repo_id, "parler-tts/libritts_r_filtered")
        self.assertEqual(mod.DATASET_REGISTRY["libritts_r"].license_tier, "PUBLIC_OK")
        self.assertEqual(mod.DATASET_REGISTRY["libritts_r"].license_spdx, "CC-BY-4.0")
        self.assertEqual(mod.DATASET_REGISTRY["libritts_r"].sample_rate, 24000)

        self.assertEqual(mod.DATASET_REGISTRY["vctk"].repo_id, "sanchit-gandhi/vctk")
        self.assertEqual(mod.DATASET_REGISTRY["vctk"].license_tier, "PUBLIC_OK")
        self.assertEqual(mod.DATASET_REGISTRY["vctk"].license_spdx, "CC-BY-4.0")
        self.assertEqual(mod.DATASET_REGISTRY["vctk"].sample_rate, 48000)

        self.assertEqual(mod.DATASET_REGISTRY["nonverbal_tts"].license_tier, "PUBLIC_OK")
        self.assertEqual(mod.DATASET_REGISTRY["nonverbal_tts"].license_spdx, "Apache-2.0")
        self.assertEqual(mod.DATASET_REGISTRY["emov_db"].license_tier, "PUBLIC_OK")
        self.assertEqual(mod.DATASET_REGISTRY["emov_db"].license_spdx, "MIT")

        # Verified cinema / TV / acting / audiobook / radio drama / descriptions entries.
        expected_new = {
            "movie_en_cot_tts": ("HKUSTAudio/ISCSLP2026-CoT-TTS", "huggingface", 2, "RESEARCH_LOCAL_ONLY", "Other-Verify", "dialogue_mixed", 24000, "prosody_acting"),
            "expressive_speech": ("FreedomIntelligence/ExpressiveSpeech", "huggingface", 2, "RESEARCH_LOCAL_ONLY", "CC-BY-NC-4.0", "dialogue_mixed", 24000, "prosody_acting"),
            "voice_acting_pipeline": ("TTS-AGI/voice-acting-pipeline-output", "huggingface", 2, "PUBLIC_OK", "Apache-2.0", "dialogue_mixed", 24000, "prosody_acting"),
            "story_tts": ("Arsenal/StoryTTS", "huggingface", 3, "RESEARCH_LOCAL_ONLY", "CC-BY-NC-4.0", "dialogue_mixed", 24000, "prosody_acting"),
            "libritts_r_desc": ("parler-tts/libritts_r_filtered-speaker-descriptions", "huggingface", 3, "PUBLIC_OK", "CC-BY-4.0", "speak", 24000, "vocoder_clean"),
            "otrr_welles": ("archive.org/126_Orson_Welles_Radio_Shows", "archive_org", 3, "RESEARCH_LOCAL_ONLY", "Archival-Verify-PD", "dialogue_mixed", 16000, "prosody_acting"),
            "cinema_noir": ("archive.org/cinema-collection-film-noir", "archive_org", 3, "RESEARCH_LOCAL_ONLY", "Archival-Verify-PD", "dialogue_mixed", 16000, "prosody_acting"),
        }
        for key, (repo_id, src_type, tier, lic_tier, spdx, mode, sr, role) in expected_new.items():
            spec = mod.DATASET_REGISTRY[key]
            self.assertEqual(
                (spec.repo_id, spec.source_type, spec.tier, spec.license_tier, spec.license_spdx, spec.mode, spec.sample_rate, spec.acoustic_role),
                (repo_id, src_type, tier, lic_tier, spdx, mode, sr, role),
                f"Mismatch for {key}",
            )
        self.assertEqual(
            mod.DATASET_REGISTRY["otrr_welles"].query,
            "collection:otrr OR identifier:126_Orson_Welles_Radio_Shows",
        )
        self.assertEqual(
            mod.DATASET_REGISTRY["cinema_noir"].query,
            "collection:cinema-collection-film-noir",
        )

        # Acoustic firewall mapping invariants.
        expected_vocoder_clean = {
            "vctk",
            "expresso",
            "daps",
            "ravdess",
            "libritts_r",
            "libritts_r_desc",
            "ljspeech",
            "gtsinger",
            "vocalset",
            "opensinger",
            "m4singer",
            "synthv_48k",
            "soulx_eval",
            "humaneness_singing",
        }
        actual_vocoder_clean = {
            k for k, s in mod.DATASET_REGISTRY.items() if s.acoustic_role == "vocoder_clean"
        }
        self.assertEqual(actual_vocoder_clean, expected_vocoder_clean)

        self.assertEqual(mod.DATASET_REGISTRY["expresso"].license_tier, "RESEARCH_LOCAL_ONLY")
        self.assertEqual(mod.DATASET_REGISTRY["daps"].license_tier, "RESEARCH_LOCAL_ONLY")
        self.assertEqual(mod.DATASET_REGISTRY["otr_drama"].license_tier, "RESEARCH_LOCAL_ONLY")
        self.assertEqual(mod.DATASET_REGISTRY["ljspeech"].license_tier, "PUBLIC_OK")
        self.assertEqual(mod.DATASET_REGISTRY["librivox_drama"].license_tier, "PUBLIC_OK")

    def test_hard_exclusions_and_clip_quality(self) -> None:
        for bad in (
            "/data/foo-fresh-bar.wav",
            "/data/foo_fresh_bar.wav",
            "/data/._appledouble.wav",
            "/data/studio/renders/take1.wav",
        ):
            excluded, hit = mod.is_excluded_path(bad)
            self.assertTrue(excluded, f"Expected exclusion for {bad}")
            self.assertIsNotNone(hit)

        self.assertFalse(mod.is_excluded_path("/data/vctk/p225/p225_001.wav")[0])

        # Too short
        q_short = mod.compute_clip_quality(_make_sine_samples(0.15, 48000), 48000)
        self.assertFalse(q_short["passed"])
        self.assertIn("too_short", q_short["reasons"])

        # Too long
        q_long = mod.compute_clip_quality([0.0] * (48000 * 21), 48000)
        self.assertFalse(q_long["passed"])
        self.assertIn("too_long", q_long["reasons"])

        # Clipped
        clipped = [1.0] * 1000 + _make_sine_samples(0.5, 48000, amplitude=0.3)
        q_clip = mod.compute_clip_quality(clipped, 48000)
        self.assertFalse(q_clip["passed"])
        self.assertIn("clipped", q_clip["reasons"])

        # Non-finite
        q_nan = mod.compute_clip_quality([float("nan")] * 20000, 48000)
        self.assertFalse(q_nan["passed"])
        self.assertIn("non_finite", q_nan["reasons"])

        # Low DNSMOS
        good_samples = _make_sine_samples(0.5, 48000, amplitude=0.4)
        q_low = mod.compute_clip_quality(good_samples, 48000, dnsmos=2.2)
        self.assertFalse(q_low["passed"])
        self.assertIn("low_dnsmos", q_low["reasons"])

        # Valid
        q_ok = mod.compute_clip_quality(good_samples, 48000, dnsmos=3.5)
        self.assertTrue(q_ok["passed"])

    def test_deterministic_split(self) -> None:
        splits = set()
        for i in range(400):
            h = mod.sha256_bytes(f"clip-{i}".encode("utf-8"))
            s1 = mod.deterministic_split(h)
            s2 = mod.deterministic_split(h)
            self.assertEqual(s1, s2)
            self.assertIn(s1, mod.VALID_SPLITS)
            splits.add(s1)
        self.assertEqual(splits, {"train", "val", "test_heldout"})

    def test_public_only_rejects_research_local_sources(self) -> None:
        public_keys = {s.key for s in mod.list_datasets(public_only=True)}
        for blocked in (
            "expresso",
            "daps",
            "otr_drama",
            "otrr_welles",
            "cinema_noir",
            "movie_en_cot_tts",
            "expressive_speech",
            "story_tts",
            "synthv_48k",
        ):
            self.assertNotIn(blocked, public_keys)
        for allowed in ("nonverbal_tts", "emov_db", "voice_acting_pipeline", "libritts_r_desc"):
            self.assertIn(allowed, public_keys)

        with tempfile.TemporaryDirectory() as tmp:
            wav_dir = Path(tmp) / "raw"
            out_dir = Path(tmp) / "shards"
            _write_pcm16_wav(wav_dir / "spk1" / "clip.wav", _make_sine_samples(0.5, 16000), 16000)
            for blocked in ("expresso", "daps", "otr_drama"):
                with self.assertRaises(PermissionError):
                    mod.pack_local_dir_to_shards(
                        wav_dir, blocked, out_dir, public_only=True
                    )
                rc = mod.main(
                    [
                        "--pack-local",
                        str(wav_dir),
                        "--source",
                        blocked,
                        "--out-dir",
                        str(out_dir),
                        "--public-only",
                    ]
                )
                self.assertNotEqual(rc, 0)

    def test_end_to_end_pack_verify_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav_dir = root / "wavs"
            out_dir = root / "shards"

            # 3 valid clips: 16k mono, 24k stereo, 48k mono with sidecars.
            _write_pcm16_wav(wav_dir / "p225" / "a.wav", _make_sine_samples(0.5, 16000, 220.0), 16000)
            (wav_dir / "p225" / "a.txt").write_text("Hello world [sigh]", encoding="utf-8")

            _write_pcm16_wav(
                wav_dir / "p226" / "b.wav",
                _make_sine_samples(0.6, 24000, 330.0),
                24000,
                channels=2,
            )
            (wav_dir / "p226" / "b.json").write_text(
                json.dumps(
                    {
                        "text": "Testing stereo downmix",
                        "emotion": "calm",
                        "nonverbal_tags": ["sigh", "breath"],
                        "dnsmos": 3.4,
                    }
                ),
                encoding="utf-8",
            )

            _write_pcm16_wav(wav_dir / "p227" / "c.wav", _make_sine_samples(0.55, 48000, 440.0), 48000)

            # Bad clips that MUST be excluded.
            _write_pcm16_wav(wav_dir / "p225" / "bad-fresh-take.wav", _make_sine_samples(0.5, 16000), 16000)
            _write_pcm16_wav(wav_dir / "p225" / "bad_fresh_take.wav", _make_sine_samples(0.5, 16000), 16000)
            _write_pcm16_wav(wav_dir / "p225" / "._hidden.wav", _make_sine_samples(0.5, 16000), 16000)
            _write_pcm16_wav(wav_dir / "studio" / "renders" / "out.wav", _make_sine_samples(0.5, 16000), 16000)
            _write_pcm16_wav(wav_dir / "p225" / "short.wav", _make_sine_samples(0.1, 16000), 16000)
            _write_pcm16_wav(wav_dir / "p225" / "clipped.wav", [1.0] * 10000, 16000)
            _write_float32_wav(wav_dir / "p225" / "nan.wav", [float("nan")] * 20000, 48000)

            manifest = mod.pack_local_dir_to_shards(
                wav_dir,
                "vctk",
                out_dir,
                shard_size=2,
                public_only=True,
            )
            self.assertEqual(manifest["clip_count"], 3)
            self.assertEqual(manifest["shard_count"], 2)
            self.assertEqual(manifest["license_tier"], "PUBLIC_OK")
            self.assertEqual(manifest["excluded_counts"]["excluded_path"], 4)
            self.assertEqual(manifest["excluded_counts"]["too_short"], 1)
            self.assertEqual(manifest["excluded_counts"]["clipped"], 1)
            self.assertEqual(manifest["excluded_counts"]["non_finite"], 1)

            manifest_path = out_dir / "manifest.json"
            ok, report = mod.verify_manifest(manifest_path)
            self.assertTrue(ok, f"Expected verify PASS, got errors: {report['errors']}")
            self.assertEqual(report["verified_shards"], 2)
            self.assertEqual(report["verified_clips"], 3)

            # CLI --verify-manifest PASS
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = mod.main(["--verify-manifest", str(manifest_path), "--public-only"])
            self.assertEqual(rc, 0)
            self.assertIn("OK:", buf.getvalue())

            # Tamper one byte inside first shard and verify rejection.
            shard0 = out_dir / manifest["shards"][0]["filename"]
            raw = bytearray(shard0.read_bytes())
            raw[-17] ^= 0xFF
            shard0.write_bytes(bytes(raw))

            ok2, report2 = mod.verify_manifest(manifest_path)
            self.assertFalse(ok2)
            self.assertTrue(any("SHA-256 mismatch" in e for e in report2["errors"]))

            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = mod.main(["--verify-manifest", str(manifest_path)])
            self.assertNotEqual(rc2, 0)

    def test_print_fetch_commands_and_list_datasets(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = mod.main(
                [
                    "--print-fetch-commands",
                    "--tier",
                    "1,3",
                    "--public-only",
                    "--out-dir",
                    "/content/test_raw",
                ]
            )
        self.assertEqual(rc, 0)
        script = buf.getvalue()
        self.assertIn("huggingface-cli download sanchit-gandhi/vctk", script)
        self.assertIn("ia download --search=", script)
        self.assertNotIn("ylacombe/expresso", script)
        self.assertNotIn("old time radio", script)

        buf_json = io.StringIO()
        with contextlib.redirect_stdout(buf_json):
            rc_json = mod.main(["--list-datasets", "--public-only", "--json"])
        self.assertEqual(rc_json, 0)
        items = json.loads(buf_json.getvalue())
        self.assertTrue(items)
        self.assertTrue(all(it["license_tier"] == "PUBLIC_OK" for it in items))

        # Acoustic firewall CLI filtering: vocoder_clean MUST never leak cinema/radio/acting sources.
        buf_vc_json = io.StringIO()
        with contextlib.redirect_stdout(buf_vc_json):
            rc_vc_json = mod.main(["--list-datasets", "--acoustic-role", "vocoder_clean", "--json"])
        self.assertEqual(rc_vc_json, 0)
        vc_items = json.loads(buf_vc_json.getvalue())
        vc_keys = {it["key"] for it in vc_items}
        self.assertTrue(all(it["acoustic_role"] == "vocoder_clean" for it in vc_items))
        for leaked in (
            "cinema_noir",
            "otr_drama",
            "otrr_welles",
            "movie_en_cot_tts",
            "expressive_speech",
            "voice_acting_pipeline",
            "story_tts",
            "librivox_drama",
            "emilia",
        ):
            self.assertNotIn(leaked, vc_keys)
        self.assertIn("vctk", vc_keys)
        self.assertIn("libritts_r", vc_keys)
        self.assertIn("libritts_r_desc", vc_keys)

        buf_vc_fetch = io.StringIO()
        with contextlib.redirect_stdout(buf_vc_fetch):
            rc_vc_fetch = mod.main(
                ["--print-fetch-commands", "--acoustic-role", "vocoder_clean", "--out-dir", "/content/vc_raw"]
            )
        self.assertEqual(rc_vc_fetch, 0)
        vc_script = buf_vc_fetch.getvalue()
        self.assertIn("sanchit-gandhi/vctk", vc_script)
        self.assertIn("parler-tts/libritts_r_filtered", vc_script)
        for forbidden in (
            "cinema_noir",
            "cinema-collection-film-noir",
            "otr_drama",
            "old time radio",
            "otrr_welles",
            "126_Orson_Welles_Radio_Shows",
            "movie_en_cot_tts",
            "ISCSLP2026-CoT-TTS",
        ):
            self.assertNotIn(forbidden, vc_script)

        buf_pa_json = io.StringIO()
        with contextlib.redirect_stdout(buf_pa_json):
            rc_pa_json = mod.main(["--list-datasets", "--acoustic-role", "prosody_acting", "--json"])
        self.assertEqual(rc_pa_json, 0)
        pa_items = json.loads(buf_pa_json.getvalue())
        pa_keys = {it["key"] for it in pa_items}
        self.assertTrue(all(it["acoustic_role"] == "prosody_acting" for it in pa_items))
        for must_have in ("cinema_noir", "otr_drama", "otrr_welles", "movie_en_cot_tts", "expressive_speech", "voice_acting_pipeline", "story_tts"):
            self.assertIn(must_have, pa_keys)
        self.assertNotIn("vctk", pa_keys)
        self.assertNotIn("libritts_r", pa_keys)

    def test_teacher_barks_manifest_jsonl_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            barks_path = root / "barks.jsonl"
            runner_path = root / "run_pocket_teacher.py"
            teacher_out = root / "teacher_barks"
            shards_out = root / "shards"

            # 1) Generate barks + emit Colab pocket_tts runner via generate_rpg_teacher_barks.py.
            gen_script = SCRIPT_DIR / "generate_rpg_teacher_barks.py"
            res_gen = subprocess.run(
                [
                    sys.executable,
                    str(gen_script),
                    "--count",
                    "20",
                    "--seed",
                    "7",
                    "--out",
                    str(barks_path),
                    "--emit-colab-script",
                    str(runner_path),
                    "--teacher",
                    "pocket_tts",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_gen.returncode, 0, res_gen.stderr)

            # 2) Run the emitted Colab runner in dry-run mode to produce WAVs + manifest.jsonl.
            res_run = subprocess.run(
                [
                    sys.executable,
                    str(runner_path),
                    "--barks",
                    str(barks_path),
                    "--out-dir",
                    str(teacher_out),
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_run.returncode, 0, res_run.stderr)
            manifest_jsonl = teacher_out / "manifest.jsonl"
            self.assertTrue(manifest_jsonl.is_file())

            # 3) Pack raw dry-run output directly via CLI --manifest-jsonl and verify.
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_pack = mod.main(
                    [
                        "--pack-local",
                        str(teacher_out),
                        "--source",
                        "pocket_teacher",
                        "--manifest-jsonl",
                        str(manifest_jsonl),
                        "--out-dir",
                        str(shards_out),
                    ]
                )
            self.assertEqual(rc_pack, 0)
            packed_manifest = json.loads(buf.getvalue())
            self.assertGreaterEqual(packed_manifest["clip_count"], 1)
            self.assertEqual(packed_manifest["license_tier"], "RESEARCH_LOCAL_ONLY")
            self.assertEqual(packed_manifest["manifest_jsonl"], str(manifest_jsonl))

            ok, report = mod.verify_manifest(shards_out / "manifest.json")
            self.assertTrue(ok, f"Verify failed: {report['errors']}")

            # 4) Rich metadata roundtrip with distinct waveforms + explicit utmos, emotion,
            #    nonverbal_tags, split, license_tier, plus negative guard cases.
            rich_dir = root / "rich_teacher"
            rich_shards = root / "rich_shards"
            raw_lines = [
                json.loads(line)
                for line in manifest_jsonl.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            sample_a = dict(raw_lines[0])
            sample_b = dict(raw_lines[1])
            _write_pcm16_wav(
                rich_dir / sample_a["wav_relpath"],
                _make_sine_samples(0.6, 48000, 195.0, amplitude=0.35),
                48000,
            )
            sample_a.update(
                {
                    "utmos": 4.21,
                    "emotion": "angry",
                    "nonverbal_tags": ["sigh", "cough"],
                    "split": "val",
                    "license_tier": "RESEARCH_LOCAL_ONLY",
                }
            )
            _write_pcm16_wav(
                rich_dir / sample_b["wav_relpath"],
                _make_sine_samples(0.7, 24000, 275.0, amplitude=0.3),
                24000,
            )
            sample_b.update(
                {
                    "utmos": 3.74,
                    "emotion": "fearful",
                    "nonverbal_tags": ["gasp", "breath"],
                    "split": "test_heldout",
                    "license_tier": "RESEARCH_LOCAL_ONLY",
                }
            )
            bad_fresh = dict(sample_a)
            bad_fresh["wav_relpath"] = "wavs/take-fresh-001.wav"
            bad_escape = dict(sample_a)
            bad_escape["wav_relpath"] = "../escape.wav"
            bad_missing = dict(sample_a)
            bad_missing["wav_relpath"] = "wavs/does_not_exist.wav"
            bad_source = dict(sample_a)
            bad_source["source_dataset"] = "moss_teacher"

            rich_jsonl = rich_dir / "manifest.jsonl"
            rich_jsonl.write_text(
                "\n".join(
                    json.dumps(r)
                    for r in (sample_a, sample_b, bad_fresh, bad_escape, bad_missing, bad_source)
                )
                + "\n",
                encoding="utf-8",
            )

            rich_manifest = mod.pack_local_dir_to_shards(
                rich_dir,
                "pocket_teacher",
                rich_shards,
                manifest_jsonl=rich_jsonl,
            )
            self.assertEqual(rich_manifest["clip_count"], 2)
            self.assertEqual(rich_manifest["excluded_counts"]["excluded_path"], 2)
            self.assertEqual(rich_manifest["excluded_counts"]["missing_wav"], 1)
            self.assertEqual(rich_manifest["excluded_counts"]["source_mismatch"], 1)

            ok_rich, rep_rich = mod.verify_manifest(rich_shards / "manifest.json")
            self.assertTrue(ok_rich, f"Rich verify failed: {rep_rich['errors']}")
            self.assertEqual(rep_rich["verified_clips"], 2)

            # Inspect packed shard JSONs to confirm ALL rich metadata survived verbatim.
            shard_file = rich_shards / rich_manifest["shards"][0]["filename"]
            packed_records: dict[str, dict[str, object]] = {}
            with tarfile.open(shard_file, "r") as tf:
                for member in tf.getmembers():
                    if member.isfile() and member.name.endswith(".json"):
                        fh = tf.extractfile(member)
                        self.assertIsNotNone(fh)
                        rec = json.loads(fh.read().decode("utf-8"))
                        packed_records[str(rec["text"])] = rec

            self.assertIn(sample_a["text"], packed_records)
            rec_a = packed_records[sample_a["text"]]
            self.assertEqual(rec_a["utmos"], 4.21)
            self.assertEqual(rec_a["emotion"], "angry")
            self.assertEqual(rec_a["nonverbal_tags"], ["sigh", "cough"])
            self.assertEqual(rec_a["speaker_id"], sample_a["speaker_id"])
            self.assertEqual(rec_a["license_tier"], "RESEARCH_LOCAL_ONLY")
            self.assertEqual(rec_a["split"], "val")

            self.assertIn(sample_b["text"], packed_records)
            rec_b = packed_records[sample_b["text"]]
            self.assertEqual(rec_b["utmos"], 3.74)
            self.assertEqual(rec_b["emotion"], "fearful")
            self.assertEqual(rec_b["nonverbal_tags"], ["gasp", "breath"])
            self.assertEqual(rec_b["speaker_id"], sample_b["speaker_id"])
            self.assertEqual(rec_b["license_tier"], "RESEARCH_LOCAL_ONLY")
            self.assertEqual(rec_b["split"], "test_heldout")

            # Invalid utmos is rejected by validate_shard_record.
            bad_utmos_rec = dict(rec_a)
            bad_utmos_rec["utmos"] = float("nan")
            self.assertTrue(any("utmos" in e for e in mod.validate_shard_record(bad_utmos_rec)))
            bad_utmos_bool = dict(rec_a)
            bad_utmos_bool["utmos"] = True
            self.assertTrue(any("utmos" in e for e in mod.validate_shard_record(bad_utmos_bool)))

            # --public-only must reject RESEARCH_LOCAL_ONLY teacher source & manifest entry.
            with self.assertRaises(PermissionError):
                mod.pack_local_dir_to_shards(
                    rich_dir,
                    "pocket_teacher",
                    root / "blocked_shards",
                    public_only=True,
                    manifest_jsonl=rich_jsonl,
                )

    def test_emit_fetch_script_valid_bash_and_public_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pub_script = root / "fetch_public.sh"
            all_script = root / "fetch_all.sh"

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_pub = mod.main(
                    [
                        "--emit-fetch-script",
                        str(pub_script),
                        "--tier",
                        "1,3,4",
                        "--public-only",
                        "--out-dir",
                        "/content/matrix_raw",
                    ]
                )
            self.assertEqual(rc_pub, 0)
            self.assertTrue(pub_script.is_file())
            self.assertTrue(bool(os.stat(pub_script).st_mode & stat.S_IXUSR))

            pub_syntax = subprocess.run(["bash", "-n", str(pub_script)], capture_output=True, text=True)
            self.assertEqual(pub_syntax.returncode, 0, pub_syntax.stderr)

            pub_text = pub_script.read_text(encoding="utf-8")
            self.assertIn("PUBLIC_ONLY=1", pub_text)
            self.assertIn("sanchit-gandhi/vctk", pub_text)
            self.assertIn("parler-tts/libritts_r_filtered", pub_text)
            self.assertNotIn("vt57299/vctk", pub_text)
            self.assertNotIn("mythicinmemory/libritts_r_filtered", pub_text)
            self.assertIn("librivox_drama", pub_text)
            self.assertIn("--exclude \"*-fresh-*\"", pub_text)
            self.assertIn("--pack-local", pub_text)
            self.assertIn("--verify-manifest", pub_text)
            self.assertIn("--public-only", pub_text)
            self.assertIn("--resume", pub_text)
            self.assertIn(".download_done", pub_text)
            self.assertIn(".fetch_done", pub_text)
            for blocked in (
                "ylacombe/expresso",
                "old time radio",
                "cinema-collection-film-noir",
                "ISCSLP2026-CoT-TTS",
                "pocket_teacher",
                "moss_teacher",
                "synthv_48k",
                "amphion/Emilia-Dataset",
            ):
                self.assertNotIn(blocked, pub_text)

            # Emitted script with --acoustic-role vocoder_clean must pass bash -n and exclude drama/cinema.
            vc_script_path = root / "fetch_vocoder_clean.sh"
            with contextlib.redirect_stdout(io.StringIO()):
                rc_vc = mod.main(
                    [
                        "--emit-fetch-script",
                        str(vc_script_path),
                        "--acoustic-role",
                        "vocoder_clean",
                        "--out-dir",
                        "/content/vc_raw",
                    ]
                )
            self.assertEqual(rc_vc, 0)
            vc_syntax = subprocess.run(["bash", "-n", str(vc_script_path)], capture_output=True, text=True)
            self.assertEqual(vc_syntax.returncode, 0, vc_syntax.stderr)
            vc_emit_text = vc_script_path.read_text(encoding="utf-8")
            self.assertIn("acoustic_role=vocoder_clean", vc_emit_text)
            for forbidden in ("cinema_noir", "otr_drama", "otrr_welles", "movie_en_cot_tts", "expressive_speech", "story_tts"):
                self.assertNotIn(forbidden, vc_emit_text)

            # Full tier 1-4 script without --public-only must also pass bash -n.
            with contextlib.redirect_stdout(io.StringIO()):
                rc_all = mod.main(
                    [
                        "--emit-fetch-script",
                        str(all_script),
                        "--tier",
                        "1,2,3,4",
                        "--out-dir",
                        "/content/matrix_raw",
                    ]
                )
            self.assertEqual(rc_all, 0)
            self.assertTrue(bool(os.stat(all_script).st_mode & stat.S_IXUSR))
            all_syntax = subprocess.run(["bash", "-n", str(all_script)], capture_output=True, text=True)
            self.assertEqual(all_syntax.returncode, 0, all_syntax.stderr)
            all_text = all_script.read_text(encoding="utf-8")
            self.assertIn("PUBLIC_ONLY=0", all_text)
            self.assertIn("ylacombe/expresso", all_text)
            self.assertIn("pocket_teacher", all_text)

            # --manifest-jsonl without --pack-local must return non-zero.
            with contextlib.redirect_stderr(io.StringIO()):
                rc_bad = mod.main(
                    [
                        "--list-datasets",
                        "--manifest-jsonl",
                        str(root / "m.jsonl"),
                    ]
                )
            self.assertNotEqual(rc_bad, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
