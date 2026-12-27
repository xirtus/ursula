#!/usr/bin/env python3
"""Unit tests for scripts/align_and_embed_corpus.py.

Runs cleanly under pure stdlib Python (`python3 -m unittest scripts/test_align_and_embed_corpus.py`)
and additionally validates numpy/mocked-torch integration when NumPy is installed.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock
import wave
import zipfile

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import align_and_embed_corpus as mod  # noqa: E402


LONG_TEXTGRID_EXAMPLE = """File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 0.500
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 0.500
        intervals: size = 1
        intervals [1]:
            xmin = 0
            xmax = 0.500
            text = "hello"
    item [2]:
        class = "IntervalTier"
        name = "phones"
        xmin = 0
        xmax = 0.500
        intervals: size = 6
        intervals [1]:
            xmin = 0.000
            xmax = 0.050
            text = ""
        intervals [2]:
            xmin = 0.050
            xmax = 0.120
            text = "HH"
        intervals [3]:
            xmin = 0.120
            xmax = 0.210
            text = "AH0"
        intervals [4]:
            xmin = 0.210
            xmax = 0.300
            text = "L"
        intervals [5]:
            xmin = 0.300
            xmax = 0.440
            text = "OW1"
        intervals [6]:
            xmin = 0.440
            xmax = 0.500
            text = "sil"
"""

SHORT_TEXTGRID_EXAMPLE = """File type = "ooTextFile"
Object class = "TextGrid"

0
0.25
<exists>
1
"IntervalTier"
"phones"
0
0.25
3
0
0.05
"spn"
0.05
0.175
"AE2"
0.175
0.25
"T"
"""


def _read_npy_from_bytes(blob: bytes):
    """Minimal stdlib .npy v1.0 reader for verifying saved .npz caches without NumPy."""
    assert blob[:6] == b"\x93NUMPY"
    ver = blob[6:8]
    assert ver == b"\x01\x00"
    hlen = struct.unpack_from("<H", blob, 8)[0]
    hdr_text = blob[10 : 10 + hlen].decode("latin-1").strip()
    hdr = ast.literal_eval(hdr_text)
    descr = hdr["descr"]
    shape = hdr["shape"]
    raw = blob[10 + hlen :]
    count = 1
    for dim in shape:
        count *= dim
    fmt = "q" if descr == "<i8" else "f"
    vals = struct.unpack(f"<{count}{fmt}", raw)
    return descr, shape, vals


def _write_dummy_wav(path: Path, sr: int = 16000, n_samples: int = 8000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        samples = [int(8000.0 * math.sin(2.0 * math.pi * 220.0 * i / sr)) for i in range(n_samples)]
        wf.writeframes(struct.pack(f"<{n_samples}h", *samples))


def _unit_vec(seed_offset: int = 1, dim: int = 256):
    raw = [math.sin((i + 1) * (seed_offset + 0.37)) for i in range(dim)]
    nrm = math.sqrt(sum(x * x for x in raw))
    return [x / nrm for x in raw]


class TestTextGridAndFrameAlignment(unittest.TestCase):
    def test_parse_long_textgrid_and_exact_frame_invariant(self):
        intervals = mod.parse_textgrid_string(LONG_TEXTGRID_EXAMPLE)
        self.assertEqual(len(intervals), 6)
        self.assertEqual([iv.phoneme_id for iv in intervals], [39, 15, 2, 20, 24, 39])
        self.assertEqual([iv.stress for iv in intervals], [0, 0, 0, 0, 1, 0])
        self.assertEqual([iv.arpabet for iv in intervals], ["SIL", "HH", "AH0", "L", "OW1", "SIL"])

        # 0.500 s at 48 kHz / hop=240 (200 fps) -> exact T = 100 frames
        fa = mod.build_frame_alignment(intervals, alignment_source="mfa_textgrid", target_frames=100)
        self.assertEqual(fa.n_frames, 100)
        self.assertEqual(sum(fa.phone_durations_frames), 100)
        self.assertEqual(len(fa.frame_phoneme_ids), 100)
        self.assertEqual(len(fa.frame_stress), 100)
        self.assertEqual(fa.phone_durations_frames, [10, 14, 18, 18, 28, 12])
        self.assertEqual(fa.alignment_source, "mfa_textgrid")

        # Verify exact frame assignments (zero overlap, zero shift)
        self.assertEqual(fa.frame_phoneme_ids[:10], [39] * 10)
        self.assertEqual(fa.frame_phoneme_ids[10:24], [15] * 14)
        self.assertEqual(fa.frame_phoneme_ids[24:42], [2] * 18)
        self.assertEqual(fa.frame_stress[24:42], [0] * 18)
        self.assertEqual(fa.frame_phoneme_ids[42:60], [20] * 18)
        self.assertEqual(fa.frame_phoneme_ids[60:88], [24] * 28)
        self.assertEqual(fa.frame_stress[60:88], [1] * 28)
        self.assertEqual(fa.frame_phoneme_ids[88:100], [39] * 12)

    def test_parse_short_textgrid_and_bom(self):
        with tempfile.TemporaryDirectory() as td:
            tg = Path(td) / "short.TextGrid"
            tg.write_bytes(("\ufeff" + SHORT_TEXTGRID_EXAMPLE).encode("utf-8-sig"))
            intervals = mod.parse_textgrid_file(tg)
        self.assertEqual([iv.arpabet for iv in intervals], ["SP", "AE2", "T"])
        self.assertEqual([iv.phoneme_id for iv in intervals], [40, 1, 30])
        self.assertEqual([iv.stress for iv in intervals], [0, 2, 0])
        fa = mod.build_frame_alignment(intervals, alignment_source="mfa_textgrid")
        self.assertEqual(fa.n_frames, 50)
        self.assertEqual(sum(fa.phone_durations_frames), 50)
        self.assertEqual(fa.phone_durations_frames, [10, 25, 15])

    def test_gaps_filled_with_sil_preserving_exact_T(self):
        raw = [(0.05, 0.15, "K"), (0.20, 0.30, "AE1"), (0.30, 0.35, "T")]
        intervals = mod.validate_and_map_intervals(raw)
        fa = mod.build_frame_alignment(intervals, alignment_source="mfa_textgrid", target_frames=80)
        self.assertEqual(fa.phones, ["SIL", "K", "SIL", "AE1", "T", "SIL"])
        self.assertEqual(sum(fa.phone_durations_frames), 80)
        self.assertEqual(fa.phone_durations_frames, [10, 20, 10, 20, 10, 10])

    def test_rejects_overlapping_intervals(self):
        with self.assertRaises(mod.AlignmentError):
            mod.validate_and_map_intervals([(0.0, 0.20, "K"), (0.15, 0.30, "AE1")])

    def test_rejects_unknown_phone_label(self):
        with self.assertRaises(mod.AlignmentError):
            mod.validate_and_map_intervals([(0.0, 0.10, "BOGUS_PHONE")])

    def test_rejects_escaped_quote_handling_and_missing_tier(self):
        with self.assertRaises(mod.AlignmentError):
            mod.parse_textgrid_string(LONG_TEXTGRID_EXAMPLE, tier_name="nonexistent")

    def test_rejects_alignment_longer_than_audio(self):
        intervals = mod.parse_textgrid_string(LONG_TEXTGRID_EXAMPLE)  # 0.500s
        with self.assertRaises(mod.AlignmentError):
            mod.build_frame_alignment(intervals, alignment_source="mfa_textgrid", target_frames=20)

    def test_zero_overlap_matched_slicing(self):
        T = 100
        arrays = {
            "frame_phoneme_ids": list(range(T)),
            "frame_stress": [t % 3 for t in range(T)],
            "mel_128": [[float(m * 1000 + t) for t in range(T)] for m in range(128)],
            "f0": [100.0 + float(t) for t in range(T)],
            "speaker_emb": _unit_vec(7),
        }
        s1 = mod.slice_aligned_segment(arrays, 0, 40)
        s2 = mod.slice_aligned_segment(arrays, 40, 60)
        self.assertEqual(s1["frame_phoneme_ids"] + s2["frame_phoneme_ids"], arrays["frame_phoneme_ids"])
        self.assertEqual(s1["frame_stress"] + s2["frame_stress"], arrays["frame_stress"])
        self.assertEqual(s1["f0"] + s2["f0"], arrays["f0"])
        self.assertEqual(s1["mel_128"][5] + s2["mel_128"][5], arrays["mel_128"][5])
        # Out-of-bounds rejected
        with self.assertRaises(ValueError):
            mod.slice_aligned_segment(arrays, 80, 30)


class TestCTCViterbiAlignment(unittest.TestCase):
    def test_ctc_viterbi_distinct_tokens(self):
        # Vocab: 0=blank, 1=A, 2=B, 3=C
        neg = -10.0
        hi = -0.05
        lp = [
            [hi, neg, neg, neg],  # 0: blank
            [neg, hi, neg, neg],  # 1: A
            [neg, hi, neg, neg],  # 2: A
            [neg, neg, hi, neg],  # 3: B
            [neg, neg, hi, neg],  # 4: B
            [neg, neg, neg, hi],  # 5: C
            [hi, neg, neg, neg],  # 6: blank
        ]
        spans = mod.ctc_viterbi_align_py(lp, [1, 2, 3], blank_id=0)
        self.assertEqual([(s.token_id, s.start_frame, s.end_frame) for s in spans], [(1, 1, 3), (2, 3, 5), (3, 5, 6)])

    def test_ctc_viterbi_repeated_tokens_require_blank(self):
        # Target [1, 1, 2] needs at least 4 frames (1, blank, 1, 2)
        neg = -10.0
        hi = -0.05
        lp = [
            [neg, hi, neg],  # 0: A
            [hi, neg, neg],  # 1: blank
            [neg, hi, neg],  # 2: A
            [neg, neg, hi],  # 3: B
        ]
        spans = mod.ctc_viterbi_align_py(lp, [1, 1, 2], blank_id=0)
        self.assertEqual([(s.token_id, s.start_frame, s.end_frame) for s in spans], [(1, 0, 1), (1, 2, 3), (2, 3, 4)])

        # Too short (3 frames < min 4 for [1, 1, 2]) must fail honestly!
        with self.assertRaises(mod.AlignmentError):
            mod.ctc_viterbi_align_py(lp[:3], [1, 1, 2], blank_id=0)

    def test_ctc_viterbi_impossible_path_fails_honestly(self):
        ninf = float("-inf")
        lp = [[0.0, ninf], [0.0, ninf], [0.0, ninf]]
        with self.assertRaises(mod.AlignmentError):
            mod.ctc_viterbi_align_py(lp, [1], blank_id=0)

    def test_char_spans_to_word_and_phone_intervals(self):
        words = ["hi", "cat"]
        # "hi|cat" -> 6 char spans (2 + 1 sep + 3)
        spans = [
            mod.TokenSpan(0, 1, 2, 4, -0.1),   # h
            mod.TokenSpan(1, 2, 4, 8, -0.1),   # i
            mod.TokenSpan(2, 3, 8, 12, -0.1),  # |
            mod.TokenSpan(3, 4, 12, 14, -0.1), # c
            mod.TokenSpan(4, 5, 14, 18, -0.1), # a
            mod.TokenSpan(5, 6, 18, 20, -0.1), # t
        ]
        w_times = mod._char_spans_to_word_times_s(words, spans, has_sep=True, frame_duration_s=0.02)
        self.assertAlmostEqual(w_times[0][0], 0.04)
        self.assertAlmostEqual(w_times[0][1], 0.16)
        self.assertAlmostEqual(w_times[1][0], 0.24)
        self.assertAlmostEqual(w_times[1][1], 0.40)

        fake_g2p = {
            "hi": [("HH", 15, 0), ("AY1", 5, 1)],
            "cat": [("K", 19, 0), ("AE1", 1, 1), ("T", 30, 0)],
        }
        ivs = mod.word_spans_to_phone_intervals(words, w_times, word_to_phones_fn=lambda w: fake_g2p[w])
        fa = mod.build_frame_alignment(ivs, alignment_source="torchaudio_ctc", target_frames=100)
        self.assertEqual(fa.alignment_source, "torchaudio_ctc")
        self.assertEqual(sum(fa.phone_durations_frames), 100)
        self.assertEqual(fa.phones, ["SIL", "HH", "AY1", "SIL", "K", "AE1", "T", "SIL"])

    def test_mms_fa_empty_sep_normalization(self):
        mms_labels = ("-", "a", "b", "c", "h", "i", "t")
        words, sep = mod._normalize_text_for_ctc("Hi cat!", mms_labels)
        self.assertEqual(words, ["hi", "cat"])
        self.assertEqual(sep, "")
        w2v_labels = ("-", "|", "A", "B", "C", "H", "I", "T")
        words2, sep2 = mod._normalize_text_for_ctc("hi cat", w2v_labels)
        self.assertEqual(words2, ["HI", "CAT"])
        self.assertEqual(sep2, "|")

    def test_phonetic_class_weights_and_plosives_shorter_than_vowels(self):
        # Verify class weight bands
        for p in ("AY", "AW", "OY", "EY", "OW", "AA", "AE", "AO", "EH", "ER", "IY", "UW"):
            self.assertGreaterEqual(mod.PHONEME_DUR_WEIGHT[p], 1.75)
            self.assertLessEqual(mod.PHONEME_DUR_WEIGHT[p], 2.05)
        for p in ("AH", "IH", "UH"):
            self.assertGreaterEqual(mod.PHONEME_DUR_WEIGHT[p], 1.25)
            self.assertLessEqual(mod.PHONEME_DUR_WEIGHT[p], 1.35)
        for p in ("S", "SH", "Z", "ZH", "F", "V", "TH", "DH", "CH", "JH"):
            self.assertGreaterEqual(mod.PHONEME_DUR_WEIGHT[p], 0.95)
            self.assertLessEqual(mod.PHONEME_DUR_WEIGHT[p], 1.20)
        for p in ("M", "N", "NG", "L", "R", "W", "Y"):
            self.assertGreaterEqual(mod.PHONEME_DUR_WEIGHT[p], 0.80)
            self.assertLessEqual(mod.PHONEME_DUR_WEIGHT[p], 1.05)
        self.assertAlmostEqual(mod.PHONEME_DUR_WEIGHT["HH"], 0.70)
        for p in ("P", "T", "K", "B", "D", "G"):
            self.assertGreaterEqual(mod.PHONEME_DUR_WEIGHT[p], 0.48)
            self.assertLessEqual(mod.PHONEME_DUR_WEIGHT[p], 0.62)

        # Verify stress modulation
        self.assertAlmostEqual(
            mod.phoneme_duration_weight("AY1", 1),
            mod.PHONEME_DUR_WEIGHT["AY"] * 1.20,
        )
        self.assertAlmostEqual(
            mod.phoneme_duration_weight("AH0", 0),
            mod.PHONEME_DUR_WEIGHT["AH"] * 0.85,
        )

        # Within a single word, plosives must be strictly shorter than stressed vowels
        fake_g2p = {
            "cat": [("K", 19, 0), ("AE1", 1, 1), ("T", 30, 0)],
            "dog": [("D", 8, 0), ("AO1", 3, 1), ("G", 14, 0)],
            "bat": [("B", 6, 0), ("AE1", 1, 1), ("T", 30, 0)],
            "pat": [("P", 26, 0), ("AE1", 1, 1), ("T", 30, 0)],
        }
        for word, (t0, t1) in (("cat", (0.0, 0.24)), ("dog", (0.0, 0.22)), ("bat", (0.0, 0.18)), ("pat", (0.0, 0.20))):
            ivs = mod.word_spans_to_phone_intervals([word], [(t0, t1)], word_to_phones_fn=lambda w: fake_g2p[w])
            self.assertAlmostEqual(sum(iv.duration_s for iv in ivs), t1 - t0, places=9)
            for iv in ivs:
                self.assertGreaterEqual(iv.duration_s, 0.008 - 1e-12)
            stop_l, vowel, stop_r = ivs
            self.assertLess(stop_l.duration_s, vowel.duration_s)
            self.assertLess(stop_r.duration_s, vowel.duration_s)
            # Even split would be (t1 - t0) / 3; stressed vowel must exceed even split
            self.assertGreater(vowel.duration_s, (t1 - t0) / 3.0)
            self.assertLess(stop_l.duration_s, (t1 - t0) / 3.0)
            self.assertLess(stop_r.duration_s, (t1 - t0) / 3.0)

        # Short word that still allows >= 8 ms per phone enforces floor & exact sum
        ivs_floor = mod.word_spans_to_phone_intervals(["cat"], [(0.0, 0.030)], word_to_phones_fn=lambda w: fake_g2p[w])
        self.assertAlmostEqual(sum(iv.duration_s for iv in ivs_floor), 0.030, places=9)
        for iv in ivs_floor:
            self.assertGreaterEqual(iv.duration_s, 0.008 - 1e-12)

        # Ultra-tiny word (< n * 8 ms) still stays strictly monotonic & exact sum
        ivs_tiny = mod.word_spans_to_phone_intervals(["cat"], [(0.0, 0.015)], word_to_phones_fn=lambda w: fake_g2p[w])
        self.assertAlmostEqual(sum(iv.duration_s for iv in ivs_tiny), 0.015, places=9)
        for iv in ivs_tiny:
            self.assertGreater(iv.duration_s, 0.0)

    def test_energy_boundary_snapping_synthetic_stop_vowel_step(self):
        sr = mod.SAMPLE_RATE
        dur_s = 0.300
        n_samples = int(round(dur_s * sr))
        fake_g2p = {"cat": [("K", 19, 0), ("AE1", 1, 1), ("T", 30, 0)]}
        prior_ivs = mod.word_spans_to_phone_intervals(["cat"], [(0.0, dur_s)], word_to_phones_fn=lambda w: fake_g2p[w])
        b1_prior = prior_ivs[0].xmax
        b2_prior = prior_ivs[1].xmax

        # Place true acoustic steps shifted +10 ms and -10 ms from prior boundaries
        true_b1 = b1_prior + 0.010
        true_b2 = b2_prior - 0.010
        wav = [
            0.50 * math.sin(2.0 * math.pi * 220.0 * i / sr)
            if (true_b1 <= (i / float(sr)) < true_b2)
            else 0.005 * math.sin(2.0 * math.pi * 1200.0 * i / sr)
            for i in range(n_samples)
        ]

        # Test via standalone refine_phone_boundaries_energy (pure Python list)
        snapped = mod.refine_phone_boundaries_energy(prior_ivs, wav, sr=sr)
        self.assertEqual(len(snapped), 3)
        self.assertAlmostEqual(snapped[0].xmin, 0.0, places=9)
        self.assertAlmostEqual(snapped[2].xmax, dur_s, places=9)
        self.assertAlmostEqual(snapped[0].xmax, snapped[1].xmin, places=9)
        self.assertAlmostEqual(snapped[1].xmax, snapped[2].xmin, places=9)
        self.assertAlmostEqual(snapped[0].xmax, true_b1, delta=0.002)
        self.assertAlmostEqual(snapped[1].xmax, true_b2, delta=0.002)
        for iv in snapped:
            self.assertGreaterEqual(iv.duration_s, 0.008 - 1e-12)

        # Test integrated path inside word_spans_to_phone_intervals (default snap_boundaries=True)
        snapped_via_word = mod.word_spans_to_phone_intervals(
            ["cat"],
            [(0.0, dur_s)],
            word_to_phones_fn=lambda w: fake_g2p[w],
            wav_48k=wav,
            sr=sr,
        )
        self.assertAlmostEqual(snapped_via_word[0].xmax, true_b1, delta=0.002)
        self.assertAlmostEqual(snapped_via_word[1].xmax, true_b2, delta=0.002)

        # Max shift clamp: a step +30 ms away must move at most +-15 ms
        far_b1 = b1_prior + 0.030
        wav_far = [
            0.50 * math.sin(2.0 * math.pi * 220.0 * i / sr)
            if (far_b1 <= (i / float(sr)) < true_b2)
            else 0.005 * math.sin(2.0 * math.pi * 1200.0 * i / sr)
            for i in range(n_samples)
        ]
        snapped_far = mod.refine_phone_boundaries_energy(prior_ivs, wav_far, sr=sr)
        self.assertLessEqual(abs(snapped_far[0].xmax - b1_prior), 0.015 + 1e-9)

        # Flat silent waveform must leave boundaries unchanged
        snapped_flat = mod.refine_phone_boundaries_energy(prior_ivs, [0.0] * n_samples, sr=sr)
        self.assertAlmostEqual(snapped_flat[0].xmax, b1_prior, places=9)
        self.assertAlmostEqual(snapped_flat[1].xmax, b2_prior, places=9)

        # Also validate NumPy array input when NumPy is installed
        np = mod._try_import_numpy()
        if np is not None:
            snapped_np = mod.refine_phone_boundaries_energy(prior_ivs, np.asarray(wav, dtype=np.float32), sr=sr)
            self.assertAlmostEqual(snapped_np[0].xmax, true_b1, delta=0.002)
            self.assertAlmostEqual(snapped_np[1].xmax, true_b2, delta=0.002)

    def test_speaking_rate_classification_and_speech_only_metric(self):
        self.assertEqual(mod.classify_speaking_rate(11.49), "slow")
        self.assertEqual(mod.classify_speaking_rate(11.50), "normal")
        self.assertEqual(mod.classify_speaking_rate(15.00), "normal")
        self.assertEqual(mod.classify_speaking_rate(15.01), "fast")

        # 4 speech phones over 0.30s = 13.333 pps ("normal"); SIL/SP/BR excluded
        pids = [39, 15, 2, 20, 24, 40, 41]
        durs = [0.50, 0.05, 0.07, 0.06, 0.12, 0.25, 0.30]
        pps, cls = mod.compute_speaking_rate(pids, durs)
        self.assertAlmostEqual(pps, 4.0 / 0.30, places=3)
        self.assertEqual(cls, "normal")

        # All silence -> 0.0, "slow"
        pps0, cls0 = mod.compute_speaking_rate([39, 40], [0.2, 0.3])
        self.assertEqual((pps0, cls0), (0.0, "slow"))

    def test_speech_span_rate_corrects_ctc_interword_gaps(self):
        # Leading/trailing SIL trimmed; interior CTC gap kept inside speech span.
        # 4 speech phones, active sum = 0.20s (20.0 p/s "fast"), span = 0.32s (12.5 p/s "normal").
        pids = [39, 15, 2, 39, 20, 24, 39]
        durs = [0.40, 0.05, 0.05, 0.12, 0.05, 0.05, 0.50]
        pps_active, cls_active = mod.compute_speaking_rate(pids, durs)
        pps_span, cls_span = mod.compute_speech_span_speaking_rate(pids, durs)
        self.assertAlmostEqual(pps_active, 20.0, places=3)
        self.assertEqual(cls_active, "fast")
        self.assertAlmostEqual(pps_span, 12.5, places=3)
        self.assertEqual(cls_span, "normal")

        # build_frame_alignment uses speech_span_ctc for torchaudio_ctc while keeping speech_only for mfa_textgrid.
        ivs = [
            mod.PhoneInterval(0.00, 0.40, "sil", "SIL", 39, 0),
            mod.PhoneInterval(0.40, 0.45, "HH", "HH", 15, 0),
            mod.PhoneInterval(0.45, 0.50, "AH0", "AH", 2, 0),
            mod.PhoneInterval(0.50, 0.62, "sil", "SIL", 39, 0),
            mod.PhoneInterval(0.62, 0.67, "L", "L", 20, 0),
            mod.PhoneInterval(0.67, 0.72, "OW1", "OW", 24, 1),
            mod.PhoneInterval(0.72, 1.22, "sil", "SIL", 39, 0),
        ]
        fa_ctc = mod.build_frame_alignment(ivs, alignment_source="torchaudio_ctc")
        self.assertEqual(fa_ctc.rate_metric_basis, "speech_span_ctc")
        self.assertAlmostEqual(fa_ctc.phones_per_sec, 12.5, places=2)
        self.assertAlmostEqual(fa_ctc.phones_per_sec_active, 20.0, places=2)
        self.assertEqual(fa_ctc.speaking_rate_class, "normal")

        fa_mfa = mod.build_frame_alignment(ivs, alignment_source="mfa_textgrid")
        self.assertEqual(fa_mfa.rate_metric_basis, "speech_only")
        self.assertAlmostEqual(fa_mfa.phones_per_sec, 20.0, places=2)
        self.assertAlmostEqual(fa_mfa.phones_per_sec_span, 12.5, places=2)


class TestSpeakerBinAndEndToEndPipeline(unittest.TestCase):
    def test_missing_speaker_bin_fails_honestly(self):
        with self.assertRaises(FileNotFoundError):
            mod.C1SpeakerEmbedder("/tmp/does_not_exist_ursula_ecapa_tiny.bin")

    def test_unit_norm_validation_rejects_bad_vectors(self):
        good = _unit_vec(1, 256)
        self.assertEqual(len(mod.validate_unit_norm_embedding(good)), 256)
        with self.assertRaises(ValueError):
            mod.validate_unit_norm_embedding([0.0] * 256)
        with self.assertRaises(ValueError):
            mod.validate_unit_norm_embedding([1.0] * 128)
        bad = list(good)
        bad[0] = float("nan")
        with self.assertRaises(ValueError):
            mod.validate_unit_norm_embedding(bad)

    def test_c1_embedder_with_mocked_torch_and_trainer(self):
        with tempfile.TemporaryDirectory() as td:
            bin_p = Path(td) / "ursula_ecapa_tiny.bin"
            bin_p.write_bytes(b"URSSPK01" + b"\x00" * 128)

            vec = _unit_vec(3, 256)

            class _FakeTensor:
                def __init__(self, data):
                    self.data = data

                def unsqueeze(self, _d):
                    return self

                def to(self, _dev):
                    return self

                def detach(self):
                    return self

                def float(self):
                    return self

                def cpu(self):
                    return self

                def numpy(self):
                    return self

                def tolist(self):
                    return self.data

                def __getitem__(self, _i):
                    return self

            class _FakeMel:
                def __init__(self, **_kw):
                    pass

                def to(self, _dev):
                    return self

                def extract_np(self, _wav):
                    return types.SimpleNamespace(shape=(80, 40))

            class _FakeModel:
                n_mels = 80
                emb_dim = 256

                def eval(self):
                    return self

                def __call__(self, _mel_t):
                    return _FakeTensor(vec)

            fake_no_grad = mock.MagicMock()
            fake_no_grad.__enter__ = mock.MagicMock(return_value=None)
            fake_no_grad.__exit__ = mock.MagicMock(return_value=False)

            fake_torch = types.SimpleNamespace(
                no_grad=lambda: fake_no_grad,
                from_numpy=lambda x: _FakeTensor(x),
            )
            fake_trainer = types.SimpleNamespace(
                resolve_device=lambda _d: "cpu",
                load_ursspk01_bin=lambda _p, verify_sidecar=False, device="cpu": _FakeModel(),
                MelSpectrogramTorch=_FakeMel,
            )

            with mock.patch.object(mod, "_import_trainer", return_value=fake_trainer), mock.patch.object(
                mod, "_try_import_torch", return_value=fake_torch
            ):
                emb_runner = mod.C1SpeakerEmbedder(bin_p, device="cpu")
                out = emb_runner.embed_wav_48k([0.0] * 4800)
                self.assertEqual(len(out), 256)
                norm = math.sqrt(sum(x * x for x in out))
                self.assertAlmostEqual(norm, 1.0, places=5)

    def test_end_to_end_textgrid_pipeline_and_npz_contract(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav_p = root / "clip_01.wav"
            tg_p = root / "clip_01.TextGrid"
            in_manifest = root / "in_manifest.jsonl"
            out_manifest = root / "aligned_manifest.jsonl"
            cache_dir = root / "cache"

            _write_dummy_wav(wav_p, sr=16000, n_samples=8000)  # 0.500s
            tg_p.write_text(LONG_TEXTGRID_EXAMPLE, encoding="utf-8")

            rec = {
                "uid": "clip_01",
                "wav_path": str(wav_p),
                "mode": "spoken",
                "split": "train",
                "speaker_id": "spk_alpha",
                "native_sr_hz": 16000,
                "source_dataset": "libritts_r",
                "text": "hello",
            }
            in_manifest.write_text(json.dumps(rec) + "\n", encoding="utf-8")

            spk_vec = _unit_vec(9, 256)
            fake_embedder = types.SimpleNamespace(embed_wav_48k=lambda _w: spk_vec)

            def _fake_features(_p):
                T = 100
                mel_128 = [[float((m + t) * 0.01) for t in range(T)] for m in range(128)]
                f0 = [180.0 if 10 <= t < 88 else 0.0 for t in range(T)]
                return [0.0] * (T * 240), 16000, mel_128, f0

            summary = mod.align_and_embed_corpus(
                in_manifest=in_manifest,
                out_manifest=out_manifest,
                cache_dir=cache_dir,
                aligner="textgrid",
                textgrid_dir=root,
                feature_extractor=_fake_features,
                speaker_embedder=fake_embedder,
            )
            self.assertEqual(summary["aligned_count"], 1)
            self.assertEqual(summary["failed_count"], 0)

            rows = [json.loads(ln) for ln in out_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 1)
            out = rows[0]

            # Preserved metadata
            for k in ("mode", "split", "speaker_id", "native_sr_hz", "source_dataset", "text"):
                self.assertEqual(out[k], rec[k])

            # Alignment & embedding contract
            self.assertEqual(out["alignment_source"], "mfa_textgrid")
            self.assertEqual(out["phones"], ["SIL", "HH", "AH0", "L", "OW1", "SIL"])
            self.assertEqual(out["phoneme_ids"], [39, 15, 2, 20, 24, 39])
            self.assertEqual(out["word_stress"], [0, 0, 0, 0, 1, 0])
            self.assertEqual(sum(out["phone_durations_frames"]), 100)
            # Speaking rate metrics populated on both record and report summary
            self.assertAlmostEqual(out["phones_per_sec"], 4.0 / 0.39, places=2)
            self.assertEqual(out["speaking_rate_class"], "slow")
            self.assertAlmostEqual(summary["phones_per_sec_mean"], out["phones_per_sec"], places=3)
            self.assertEqual(summary["speaking_rate_class"], "slow")
            self.assertEqual(summary["speaking_rate_counts"], {"slow": 1, "normal": 0, "fast": 0})
            self.assertEqual(len(out["speaker_emb"]), 256)
            self.assertAlmostEqual(math.sqrt(sum(x * x for x in out["speaker_emb"])), 1.0, places=5)
            self.assertEqual(out["n_mels"], 128)

            npz_path = Path(out["frame_phoneme_ids_path"])
            self.assertTrue(npz_path.is_file())
            with zipfile.ZipFile(npz_path, "r") as zf:
                names = set(zf.namelist())
                for req in (
                    "frame_phoneme_ids.npy",
                    "frame_stress.npy",
                    "mel_128.npy",
                    "f0.npy",
                    "speaker_emb.npy",
                    "n_mels.npy",
                ):
                    self.assertIn(req, names)

                if mod._try_import_numpy() is None:
                    d_fp, s_fp, v_fp = _read_npy_from_bytes(zf.read("frame_phoneme_ids.npy"))
                    d_fs, s_fs, v_fs = _read_npy_from_bytes(zf.read("frame_stress.npy"))
                    d_ml, s_ml, _ = _read_npy_from_bytes(zf.read("mel_128.npy"))
                    d_f0, s_f0, _ = _read_npy_from_bytes(zf.read("f0.npy"))
                    d_sp, s_sp, _ = _read_npy_from_bytes(zf.read("speaker_emb.npy"))
                    d_nm, s_nm, v_nm = _read_npy_from_bytes(zf.read("n_mels.npy"))
                    self.assertEqual((d_fp, s_fp), ("<i8", (100,)))
                    self.assertEqual((d_fs, s_fs), ("<i8", (100,)))
                    self.assertEqual((d_ml, s_ml), ("<f4", (128, 100)))
                    self.assertEqual((d_f0, s_f0), ("<f4", (100,)))
                    self.assertEqual((d_sp, s_sp), ("<f4", (256,)))
                    self.assertEqual((d_nm, s_nm, v_nm), ("<i8", (), (128,)))
                    self.assertEqual(v_fp[60], 24)
                    self.assertEqual(v_fs[60], 1)
                else:
                    np = mod._try_import_numpy()
                    z = np.load(npz_path)
                    self.assertEqual(z["frame_phoneme_ids"].shape, (100,))
                    self.assertEqual(z["frame_stress"].shape, (100,))
                    self.assertEqual(z["mel_128"].shape, (128, 100))
                    self.assertEqual(z["f0"].shape, (100,))
                    self.assertEqual(z["speaker_emb"].shape, (256,))
                    self.assertEqual(int(z["n_mels"]), 128)
                    self.assertEqual(int(z["frame_phoneme_ids"][60]), 24)
                    self.assertEqual(int(z["frame_stress"][60]), 1)


if __name__ == "__main__":
    unittest.main()
