#!/usr/bin/env python3
"""Checks for the things that kept the talking voices from being understood, and for the
cast tool. Needs numpy and torch; nothing is downloaded."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "python")]
import align_and_embed_corpus as align  # noqa: E402
import npc_voices as npc  # noqa: E402
import talk_lexicon  # noqa: E402
import train_ursula_uni_speech_cuda as t  # noqa: E402

NAMES = {v: k for k, v in t._ARPABET_TO_ID.items()}


def tone(hz: float, seconds: float = 1.0) -> np.ndarray:
    x = np.arange(int(48000 * seconds)) / 48000.0
    return (0.2 * np.sign(np.sin(2 * np.pi * hz * x)) * 0.5).astype(np.float32)


class Lexicon(unittest.TestCase):
    def said(self, word: str) -> str:
        return " ".join(NAMES[p] for p, _s in t._word_to_arpabet_stress(word))

    def test_common_words_are_said_right(self):
        for word, want in {
            "police": "P AH L IY S", "knife": "N AY F", "enough": "IH N AH F",
            "money": "M AH N IY", "through": "TH R UW", "stole": "S T OW L",
        }.items():
            self.assertEqual(self.said(word), want, word)

    def test_words_the_dictionary_lacks(self):
        self.assertEqual(talk_lexicon.pronounce("fernbank's")[-1], "S")
        self.assertEqual(self.said("snowcat"), "S N OW K AE T")
        self.assertTrue(self.said("zorblax"))  # made up: the letter rules still answer

    def test_every_sound_in_the_dictionary_is_known_to_the_model(self):
        sounds = {p.rstrip("012") for ways in talk_lexicon.dictionary().values() for w in ways for p in w}
        self.assertLessEqual(sounds, set(t._ARPABET_TO_ID))


class PhoneTokens(unittest.TestCase):
    def test_a_word_is_as_many_tokens_as_it_has_sounds(self):
        ph = np.repeat([39, 26, 2, 20, 39], [10, 12, 16, 14, 8])
        f0 = np.where(ph == 2, 120.0, 0.0).astype(np.float32)
        r = t.phone_targets_from_frames(ph, np.zeros_like(ph), f0, np.arange(len(ph), dtype=np.float32), 0.005)
        self.assertEqual(r["ph"].tolist(), [39, 26, 2, 20, 39])
        np.testing.assert_allclose(r["dur"], [0.05, 0.06, 0.08, 0.07, 0.04], atol=1e-6)
        self.assertEqual(r["vuv"].tolist(), [0, 0, 1, 0, 0])
        self.assertAlmostEqual(float(np.exp(r["lf0"][2])), 120.0, places=2)

    def test_padding_does_not_count(self):
        torch.manual_seed(0)
        m = t.VoxSpeechProsodyTorch(n_mels=128, dim=32, hidden_dim=32, n_blocks=1).eval()
        b = {
            "ph": torch.randint(0, 39, (2, 6)), "st": torch.zeros(2, 6, dtype=torch.long),
            "sk": torch.zeros(2, dtype=torch.long), "em": torch.zeros(2, 8), "sp": torch.randn(2, 256),
            "dur": torch.full((2, 6), 0.07), "lf0": torch.full((2, 6), 5.0), "vuv": torch.ones(2, 6),
            "en": torch.zeros(2, 6),
        }
        mel = torch.zeros(2, 128, 6)
        a = t.voxspeech_loss_fn(m, *b.values(), mel, mel_loss_weight=0.0)[0]
        pad = lambda x, v: torch.cat([x, torch.full((2, 4), v, dtype=x.dtype)], 1)  # noqa: E731
        longer = [pad(b["ph"], 39), pad(b["st"], 0), b["sk"], b["em"], b["sp"], pad(b["dur"], 0.0),
                  pad(b["lf0"], 0.0), pad(b["vuv"], 0.0), pad(b["en"], 0.0)]
        c = t.voxspeech_loss_fn(m, *longer, torch.zeros(2, 128, 10), mel_loss_weight=0.0)[0]
        self.assertAlmostEqual(float(a), float(c), places=5)


class SpeakersArePeople(unittest.TestCase):
    def test_people_in_one_folder_stay_apart(self):
        with tempfile.TemporaryDirectory() as td:
            rows = []
            for who, hz in (("ann", 210), ("bob", 110), ("cy", 90)):
                for k in range(2):
                    p = Path(td) / f"{who}_{k}.wav"  # all in one folder, as the fetcher leaves them
                    t.write_wav_pcm16(p, tone(hz), sr=48000)
                    rows.append({"path": str(p), "speaker_id": who, "source_dataset": "vctk", "split": "train"})
            m = Path(td) / "m.jsonl"
            m.write_text("\n".join(map(json.dumps, rows)))
            d = t._build_speaker_dataset_from_manifest(m)
            self.assertEqual(d["num_speakers"], 3)
            self.assertEqual(sorted(d["spk_ids"].tolist()), [0, 0, 1, 1, 2, 2])


class Cast(unittest.TestCase):
    def people(self, n=20):
        r = np.random.default_rng(1)
        out = []
        for i in range(n):
            e = r.normal(size=256).astype(np.float32)
            out.append({"speaker_emb": e / np.linalg.norm(e), "f0_hz": float(90 + 8 * i), "steady": 0.9, "clips": 20})
        return out

    def test_spread_and_no_twins(self):
        p = self.people()
        p.append(dict(p[3]))  # the same person twice
        c = npc.pick_cast(p, 10)
        self.assertEqual(len(set(c)), 10)
        self.assertFalse(3 in c and 20 in c)
        deep = sum(p[i]["f0_hz"] <= np.median([q["f0_hz"] for q in p]) for i in c)
        self.assertEqual(deep, 5)

    def test_only_sources_a_sold_game_may_use(self):
        rows = [{"source_dataset": s, "speaker_id": "x", "license_tier": lt, "speaker_emb": [1.0] * 256}
                for s, lt in (("expresso", "RESEARCH_LOCAL_ONLY"), ("vctk", "RESEARCH_LOCAL_ONLY"), ("unknown", "PUBLIC_OK"))]
        self.assertEqual(npc.summarize_speakers(rows, 1), [])

    def test_a_line_becomes_sounds_with_pauses(self):
        ph, st, kind = npc.line_to_sounds("Are you following me? Leave.")
        self.assertEqual(int((ph == t._SIL_ID).sum()), 3)
        self.assertEqual(len(ph), len(st))
        self.assertEqual(npc.line_to_sounds("Who took it?")[2], 1)

    def test_pitch_follows_the_voice(self):
        n = 5
        fr = npc.spread_over_frames(np.arange(n), np.zeros(n, int), np.full(n, 0.08), np.full(n, np.log(200.0)),
                                    np.array([1, 1, 0, 1, 1.0]), np.zeros(n), 100.0)
        self.assertEqual(len(fr["f0_hz"]), 80)
        self.assertAlmostEqual(float(fr["f0_hz"][0]), 100.0, places=3)
        self.assertTrue((fr["f0_hz"][32:48] == 0).all())


class Verdict(unittest.TestCase):
    def test_bad_voices_are_named_not_dropped(self):
        lines = ["put the gun down", "are you following me"]
        voices = [{"slug": f"npc-{i:02d}", "speaker_emb": np.eye(4)[i].tolist()} for i in range(4)]
        with tempfile.TemporaryDirectory() as td:
            for i, v in enumerate(voices):
                (Path(td) / v["slug"]).mkdir()
                for k in range(2):
                    w = tone(100 + 10 * i) * (0.0 if i == 3 else 1.0)
                    if i == 0:
                        w[0] = 0.0
                    t.write_wav_pcm16(Path(td) / v["slug"] / f"{k:02d}.wav", w, sr=48000)
            now = {}

            def hear(p):
                now["v"] = int(p.parent.name[-2:])
                return "mumble mumble" if now["v"] == 1 else lines[int(p.stem)]

            def embed(_w):
                return np.eye(4)[0 if now["v"] == 2 else now["v"]]

            r = npc.judge(voices, lines, Path(td), hear, embed, 0.1)
        self.assertEqual([x["ok"] for x in r["rows"]], [True, False, False, False])
        self.assertIn("not understood", r["rows"][1]["faults"][0])
        self.assertTrue(any("more like npc-00" in f for f in r["rows"][2]["faults"]))
        self.assertTrue(any("too quiet" in f for f in r["rows"][3]["faults"]))
        self.assertEqual((r["voices"], r["good"]), (4, 1))

    def test_word_errors(self):
        self.assertEqual(npc.word_errors("Put the gun down.", "put a gun"), (2, 4))

    def test_limit_peak_only_clamps_above_threshold(self):
        quiet = np.array([0.2, -0.5, 0.0], dtype=np.float32)
        np.testing.assert_array_equal(npc.limit_peak(quiet, 0.95), quiet)
        hot = np.array([1.9, -0.95, 0.0], dtype=np.float32)
        np.testing.assert_allclose(npc.limit_peak(hot, 0.95), np.array([0.95, -0.475, 0.0], dtype=np.float32), atol=1e-6)
        np.testing.assert_array_equal(npc.limit_peak(hot, 0.0), hot)
        self.assertEqual(npc.limit_peak(np.array([], dtype=np.float32), 0.95).size, 0)
        bad = np.array([float("inf"), 0.5], dtype=np.float32)
        np.testing.assert_array_equal(npc.limit_peak(bad, 0.95), bad)

    def test_sounds_have_their_times(self):
        ph, _st, _k = npc.line_to_sounds("Get out!")
        n = np.arange(3, 3 + len(ph))
        rows = [r.split(",") for r in npc.sound_times(np.repeat(ph, n)).splitlines()]
        self.assertEqual(rows[0], ["sound", "start_s", "end_s"])
        self.assertEqual([r[0] for r in rows[1:]], ["sil", "g", "eh", "t", "aw", "t", "sil"])
        self.assertAlmostEqual(float(rows[-1][2]), n.sum() * 0.005, places=3)
        for a, b in zip(rows[1:], rows[2:]):
            self.assertEqual(a[2], b[1])

    def test_some_voices_go_from_deep_to_high(self):
        voices = [{"slug": str(i), "f0_hz": h} for i, h in enumerate([200, 90, 150, 110, 230, 130])]
        self.assertEqual([v["f0_hz"] for v in npc.some_voices(voices, 3)], [90, 130, 230])
        self.assertEqual(npc.some_voices(voices, 0), voices)
        self.assertEqual(npc.build_parser().parse_args(["say", "--cast", "c", "--prosody-bin", "p", "--flow-ckpt", "f", "--out", "o"]).voices, 0)

    def test_zero_f0ve_flag_and_conditioning(self):
        fr = {
            "frame_ph": np.array([1, 2, 3, 4], dtype=np.int64),
            "frame_st": np.zeros(4, dtype=np.int64),
            "f0_hz": np.array([110.0, 120.0, 0.0, 130.0], dtype=np.float32),
            "vuv": np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float32),
            "energy": np.array([-4.0, -5.0, -8.0, -6.0], dtype=np.float32),
        }
        f0, vuv, en = npc.resolve_say_conditioning(fr, energy_mean=-5.7716, zero_f0ve=False)
        np.testing.assert_array_equal(f0, fr["f0_hz"])
        np.testing.assert_array_equal(vuv, fr["vuv"])
        np.testing.assert_array_equal(en, fr["energy"])
        f0z, vuvz, enz = npc.resolve_say_conditioning(fr, energy_mean=-5.7716, zero_f0ve=True)
        np.testing.assert_array_equal(f0z, np.zeros(4, dtype=np.float32))
        np.testing.assert_array_equal(vuvz, np.zeros(4, dtype=np.float32))
        np.testing.assert_allclose(enz, np.full(4, -5.7716, dtype=np.float32), atol=1e-6)
        args = npc.build_parser().parse_args([
            "say", "--cast", "c.json", "--prosody-bin", "p.bin",
            "--flow-ckpt", "f.pt", "--out", "o", "--zero-f0ve",
        ])
        self.assertTrue(args.zero_f0ve)
        self.assertEqual(args.cfg_scale, 3.0)
        self.assertEqual(args.ode_steps, 32)


@unittest.skipUnless(__import__("importlib").util.find_spec("pocketsphinx"), "pocketsphinx not installed")
class SphinxAligner(unittest.TestCase):
    def test_stress_comes_from_the_dictionary(self):
        got = align.SphinxPhoneAligner._stressed("police", ["P", "AH", "L", "IY", "S"])
        self.assertEqual(got, [("P", 0), ("AH", 0), ("L", 0), ("IY", 1), ("S", 0)])


if __name__ == "__main__":
    unittest.main()
