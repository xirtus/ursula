#!/usr/bin/env python3
"""Stdlib unit tests for scripts/prepare_heldout_and_audit.py."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPT = SCRIPT_DIR / "prepare_heldout_and_audit.py"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import prepare_heldout_and_audit as pha  # noqa: E402


def _rec(
    idx: int,
    *,
    speaker_id: str,
    source_dataset: str = "vctk",
    channel_tag: str = "studio",
    acoustic_role: str = "clean",
    text: str | None = None,
    duration_s: float = 3.0,
    native_sr_hz: int | None = None,
    sample_rate: int | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "path": f"raw/{source_dataset}/{speaker_id}_{idx:04d}.wav",
        "speaker_id": speaker_id,
        "source_dataset": source_dataset,
        "channel_tag": channel_tag,
        "emotion": "neutral",
        "nonverbal_tags": [],
        "text": f"Sentence number {idx} spoken clearly." if text is None else text,
        "duration_s": duration_s,
        "snr_db": 28.0,
        "hf_ratio": 0.01,
        "license_tier": "PUBLIC_OK",
        "acoustic_role": acoustic_role,
        "split": "train",
    }
    if native_sr_hz is not None:
        row["native_sr_hz"] = native_sr_hz
    if sample_rate is not None:
        row["sample_rate"] = sample_rate
    return row


class TestPrepareHeldoutAndAudit(unittest.TestCase):
    def test_stdlib_only_imports(self) -> None:
        code = (
            "import sys; sys.path.insert(0, %r); "
            "import prepare_heldout_and_audit; "
            "bad = [m for m in ('numpy', 'torch', 'soundfile', 'datasets', 'huggingface_hub', 'pyarrow') if m in sys.modules]; "
            "assert not bad, f'non-stdlib imports: {bad}'"
        ) % str(SCRIPT_DIR)
        res = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True, check=False)
        self.assertEqual(res.returncode, 0, msg=res.stderr)

    def test_mode_tagging_and_speaker_id_required(self) -> None:
        sung_sources = sorted(pha.SUNG_SOURCES)
        records = [
            _rec(i, speaker_id=f"singer_{i}", source_dataset=src, channel_tag="studio")
            for i, src in enumerate(sung_sources)
        ]
        records.append(_rec(100, speaker_id="custom_s", source_dataset="my_custom_corpus", channel_tag="sing"))
        records.append(_rec(101, speaker_id="spk_vctk", source_dataset="vctk", channel_tag="studio"))
        records.append(_rec(102, speaker_id="spk_otr", source_dataset="archive_otr", channel_tag="radio_drama", acoustic_role="acting"))

        out, report = pha.audit_and_split(records, holdout_speakers=0, holdout_sentences=0, seed=42)
        modes_by_spk = {r["speaker_id"]: r["mode"] for r in out}

        for i in range(len(sung_sources)):
            self.assertEqual(modes_by_spk[f"singer_{i}"], "sung", msg=sung_sources[i])
        self.assertEqual(modes_by_spk["custom_s"], "sung")
        self.assertEqual(modes_by_spk["spk_vctk"], "spoken")
        self.assertEqual(modes_by_spk["spk_otr"], "spoken")
        self.assertEqual(report["counts_by_mode"]["sung"], len(sung_sources) + 1)
        self.assertEqual(report["counts_by_mode"]["spoken"], 2)

        for bad_spk in ("", "   ", None, 123):
            with self.subTest(bad_spk=bad_spk):
                bad = _rec(1, speaker_id="ok")
                bad["speaker_id"] = bad_spk
                with self.assertRaises(ValueError):
                    pha.audit_and_split([bad], holdout_speakers=0, holdout_sentences=0)

    def test_native_sr_hz_preserved_and_inferred(self) -> None:
        records = [
            _rec(0, speaker_id="s0", source_dataset="libritts_r", sample_rate=48000),  # resampled manifest; source wins -> 24000
            _rec(1, speaker_id="s1", source_dataset="vctk"),
            _rec(2, speaker_id="s2", source_dataset="expresso"),
            _rec(3, speaker_id="s3", source_dataset="ravdess"),
            _rec(4, speaker_id="s4", source_dataset="daps"),
            _rec(5, speaker_id="s5", source_dataset="gtsinger"),
            _rec(6, speaker_id="s6", source_dataset="archive_otr"),
            _rec(7, speaker_id="s7", source_dataset="archive_noir"),
            _rec(8, speaker_id="s8", source_dataset="vocalset"),
            _rec(9, speaker_id="s9", source_dataset="vctk", native_sr_hz=24000),  # explicit override preserved
            _rec(10, speaker_id="s10", source_dataset="unlisted_src", sample_rate=32000),
            _rec(11, speaker_id="s11", source_dataset="mystery_src"),
        ]

        out, report = pha.audit_and_split(records, holdout_speakers=0, holdout_sentences=0, seed=7)
        sr_by_spk = {r["speaker_id"]: r["native_sr_hz"] for r in out}

        self.assertEqual(sr_by_spk["s0"], 24000)
        self.assertEqual(sr_by_spk["s1"], 48000)
        self.assertEqual(sr_by_spk["s2"], 48000)
        self.assertEqual(sr_by_spk["s3"], 48000)
        self.assertEqual(sr_by_spk["s4"], 48000)
        self.assertEqual(sr_by_spk["s5"], 48000)
        self.assertEqual(sr_by_spk["s6"], 16000)
        self.assertEqual(sr_by_spk["s7"], 16000)
        self.assertEqual(sr_by_spk["s8"], 44100)
        self.assertEqual(sr_by_spk["s9"], 24000)
        self.assertEqual(sr_by_spk["s10"], 32000)
        self.assertIsNone(sr_by_spk["s11"])

        sr_rep = report["native_sr_hz"]
        self.assertEqual(sr_rep["preserved_count"], 1)
        self.assertEqual(sr_rep["inferred_source_count"], 9)
        self.assertEqual(sr_rep["inferred_metadata_count"], 1)
        self.assertEqual(sr_rep["unknown_count"], 1)
        self.assertEqual(sr_rep["mask_12_24k_count"], 4)  # s0(24k), s6(16k), s7(16k), s9(24k)
        self.assertEqual(sr_rep["below_48k_count"], 6)  # + s8(44.1k), s10(32k)
        self.assertTrue(any("mystery_src" in w for w in report["warnings"]))

    def test_five_speaker_fifty_sentence_leak_free_split_and_determinism(self) -> None:
        records: list[dict[str, object]] = []
        idx = 0
        # 12 clean spoken multi-clip speakers + 2 sung speakers + 1 acting single-clip speaker.
        # Deliberately reuse sentences across speakers (with punctuation/case variation)
        # to verify ALL matching clips move together to test_heldout_sentence.
        shared_pool = [f"The quick brown fox jumps line {k:02d}." for k in range(80)]
        for s in range(12):
            spk = f"vctk:p{s:03d}"
            for j in range(12):
                base_sent = shared_pool[(s * 7 + j) % len(shared_pool)]
                # Alternate punctuation & casing to test normalization.
                text = base_sent.upper().replace(".", "!") if (s + j) % 2 else f"  {base_sent}  "
                records.append(_rec(idx, speaker_id=spk, source_dataset="vctk", text=text))
                idx += 1
        # Add 2 sung multi-clip speakers (should not be preferred over clean spoken speakers).
        for s in range(2):
            for j in range(3):
                records.append(
                    _rec(
                        idx,
                        speaker_id=f"gtsinger:sg{s}",
                        source_dataset="gtsinger",
                        text=f"Sung lyric {s}_{j}",
                    )
                )
                idx += 1
        # Add blank-text nonverbal clips (must not collapse into a single held-out sentence).
        for j in range(4):
            records.append(
                _rec(
                    idx,
                    speaker_id="nonverbal_tts:nv0",
                    source_dataset="nonverbal_tts",
                    channel_tag="nonverbal",
                    acoustic_role="acting",
                    text="   ",
                )
            )
            idx += 1

        out_a, rep_a = pha.audit_and_split(
            records, holdout_speakers=5, holdout_sentences=50, val_ratio=0.1, seed=42
        )
        out_b, rep_b = pha.audit_and_split(
            records, holdout_speakers=5, holdout_sentences=50, val_ratio=0.1, seed=42
        )

        # Determinism
        self.assertEqual([r["split"] for r in out_a], [r["split"] for r in out_b])
        self.assertEqual(rep_a["heldout"], rep_b["heldout"])

        # Exact counts
        self.assertEqual(rep_a["heldout"]["speaker_count"], 5)
        self.assertEqual(rep_a["heldout"]["sentence_count"], 50)
        # All 5 held-out speakers must be preferred clean spoken multi-clip speakers.
        self.assertTrue(all(spk.startswith("vctk:") for spk in rep_a["heldout"]["speakers"]))

        # Complete speaker isolation
        spk_heldout = {r["speaker_id"] for r in out_a if r["split"] == "test_heldout_speaker"}
        spk_train = {r["speaker_id"] for r in out_a if r["split"] == "train"}
        spk_val = {r["speaker_id"] for r in out_a if r["split"] == "val"}
        spk_sent = {r["speaker_id"] for r in out_a if r["split"] == "test_heldout_sentence"}
        self.assertEqual(len(spk_heldout), 5)
        self.assertTrue(spk_heldout.isdisjoint(spk_train))
        self.assertTrue(spk_heldout.isdisjoint(spk_val))
        self.assertTrue(spk_heldout.isdisjoint(spk_sent))
        # Every clip of every held-out speaker went to test_heldout_speaker.
        for r in out_a:
            if r["speaker_id"] in spk_heldout:
                self.assertEqual(r["split"], "test_heldout_speaker")

        # Zero normalized-sentence overlap between test_heldout_sentence and train/val
        sent_heldout = {pha.normalize_sentence(r["text"]) for r in out_a if r["split"] == "test_heldout_sentence"}
        sent_train = {pha.normalize_sentence(r["text"]) for r in out_a if r["split"] == "train"}
        sent_val = {pha.normalize_sentence(r["text"]) for r in out_a if r["split"] == "val"}
        self.assertNotIn("", sent_heldout)
        self.assertEqual(len(sent_heldout), 50)
        self.assertTrue(sent_heldout.isdisjoint(sent_train))
        self.assertTrue(sent_heldout.isdisjoint(sent_val))

        # Train non-empty and leakage audit green
        self.assertGreater(rep_a["counts_by_split"]["train"], 0)
        self.assertTrue(rep_a["leakage_audit"]["passed"])
        self.assertEqual(rep_a["leakage_audit"]["speaker_overlap_heldout_vs_train"], 0)
        self.assertEqual(rep_a["leakage_audit"]["sentence_overlap_heldout_vs_train"], 0)

    def test_tiny_fixture_warns_honestly_and_never_empties_train(self) -> None:
        records = [
            _rec(0, speaker_id="p1", text="One unique line."),
            _rec(1, speaker_id="p1", text="Two unique line."),
            _rec(2, speaker_id="p2", text="Three unique line."),
            _rec(3, speaker_id="p2", text="Four unique line."),
        ]
        out, report = pha.audit_and_split(records, holdout_speakers=5, holdout_sentences=50, seed=42)
        self.assertGreaterEqual(report["counts_by_split"]["train"], 1)
        self.assertEqual(report["heldout"]["speaker_count"], 1)
        self.assertEqual(report["heldout"]["sentence_count"], 1)
        self.assertTrue(any("held-out speaker" in w for w in report["warnings"]))
        self.assertTrue(any("held-out sentence" in w for w in report["warnings"]))
        self.assertTrue(report["leakage_audit"]["passed"])
        self.assertEqual(len(out), 4)

    def test_synthetic_quarantine_default_empty_and_denylist_cli(self) -> None:
        records = [
            _rec(0, speaker_id="v1", source_dataset="vctk", text="Real speaker one."),
            _rec(1, speaker_id="v1", source_dataset="vctk", text="Real speaker two."),
            _rec(2, speaker_id="v2", source_dataset="vctk", text="Real speaker three."),
            _rec(3, speaker_id="v2", source_dataset="vctk", text="Real speaker four."),
            _rec(4, speaker_id="t1", source_dataset="pocket_teacher", acoustic_role="acting", text="AI bark one."),
            _rec(5, speaker_id="t2", source_dataset="moss_teacher", acoustic_role="acting", text="AI bark two."),
            _rec(6, speaker_id="sv1", source_dataset="synthv_48k", text="SynthV lyric."),
        ]

        # Default: empty denylist -> zero quarantined even with --quarantine-synthetic.
        out_default, rep_default = pha.audit_and_split(
            records, holdout_speakers=1, holdout_sentences=1, quarantine_synthetic=True, seed=42
        )
        self.assertEqual(rep_default["totals"]["quarantined_records"], 0)
        self.assertTrue(all(not r["quarantined"] for r in out_default))

        # Flagged but NOT quarantined when flag omitted.
        out_flagged, rep_flagged = pha.audit_and_split(
            records,
            holdout_speakers=0,
            holdout_sentences=0,
            quarantine_synthetic=False,
            synthetic_sources=frozenset({"pocket_teacher", "moss_teacher"}),
            seed=42,
        )
        self.assertEqual(rep_flagged["totals"]["quarantined_records"], 0)
        self.assertEqual(rep_flagged["synthetic_quarantine"]["flagged_not_quarantined_count"], 2)
        self.assertTrue(any(r.get("synthetic_source_flagged") for r in out_flagged))
        self.assertTrue(any("quarantine-synthetic" in w for w in rep_flagged["warnings"]))

        # Full CLI end-to-end with quarantine enabled and JSON report verification.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            in_path = tmp_dir / "speech_manifest.jsonl"
            out_path = tmp_dir / "speech_manifest_audited.jsonl"
            rep_path = tmp_dir / "audit_report.json"
            in_path.write_text(
                "".join(json.dumps(r) + "\n" for r in records),
                encoding="utf-8",
            )
            res = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--manifest",
                    str(in_path),
                    "--out-manifest",
                    str(out_path),
                    "--out-report",
                    str(rep_path),
                    "--holdout-speakers",
                    "1",
                    "--holdout-sentences",
                    "1",
                    "--seed",
                    "42",
                    "--quarantine-synthetic",
                    "--synthetic-sources",
                    "pocket_teacher,moss_teacher",
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertIn("By mode:", res.stdout)
            self.assertIn("By split:", res.stdout)
            self.assertIn("By source:", res.stdout)

            written = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            report = json.loads(rep_path.read_text(encoding="utf-8"))

            self.assertEqual(len(written), len(records))
            quarantined = [r for r in written if r["split"] == "quarantine_synthetic"]
            self.assertEqual(len(quarantined), 2)
            self.assertTrue(all(r["quarantined"] is True for r in quarantined))
            self.assertEqual({r["source_dataset"] for r in quarantined}, {"pocket_teacher", "moss_teacher"})

            # synthv_48k was NOT in denylist, so it remains active and tagged sung.
            sv = [r for r in written if r["source_dataset"] == "synthv_48k"][0]
            self.assertFalse(sv["quarantined"])
            self.assertEqual(sv["mode"], "sung")
            self.assertEqual(sv["native_sr_hz"], 48000)

            # Report structure checks
            self.assertEqual(report["totals"]["quarantined_records"], 2)
            self.assertEqual(report["synthetic_quarantine"]["by_source"], {"moss_teacher": 1, "pocket_teacher": 1})
            self.assertEqual(report["counts_by_source"]["vctk"], 4)
            self.assertEqual(report["counts_by_mode"]["sung"], 1)
            self.assertEqual(report["counts_by_mode"]["spoken"], 6)
            self.assertEqual(report["counts_by_split"]["quarantine_synthetic"], 2)
            self.assertTrue(report["leakage_audit"]["passed"])
            self.assertEqual(report["leakage_audit"]["quarantined_in_active_splits"], 0)


if __name__ == "__main__":
    unittest.main()
