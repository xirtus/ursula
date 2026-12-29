#!/usr/bin/env python3
"""Real Forced Aligner + C1 Speaker Embedding Precomputer for Ursula Speech Corpus.

Fixes Claude #889 items #1, #2, and #5:
  1. Real forced alignment (`--aligner mfa|mms_fa|torchaudio_ctc|textgrid`):
     - Zero-dep stdlib Praat `.TextGrid` parser (both long and short text formats)
       mapping ARPAbet phones (stripping stress digits for `phoneme_ids` `0..41`,
       preserving `0/1/2` stress in `word_stress` / `frame_stress`), computing exact
       frame counts at 48 kHz / hop=240 (200 fps), and building frame-aligned arrays
       with the exact invariant `sum(phone_durations_frames) == T`.
     - Automatic GPU CTC forced aligner (`mms_fa` / `torchaudio_ctc`) using
       `torchaudio.pipelines.MMS_FA` or `WAV2VEC2_ASR_BASE_960H` +
       `torchaudio.functional.forced_align` (with pure-stdlib/NumPy Viterbi fallback)
       emitting the identical `.TextGrid`-compatible schema.
     - Never fabricates loudness-weighted durations; fails honestly on mismatch.
  2. Real `C1` speaker embedding (`--speaker-bin <ursula_ecapa_tiny.bin>`):
     - Loads `URSSPK01` via `train_ursula_uni_speech_cuda.load_ursspk01_bin`.
     - Extracts real 80-mel at 48 kHz (resampling non-48 kHz cleanly), runs on
       CUDA/MPS/CPU, verifies unit L2 norm (~1.0), and stores the 256-d `"speaker_emb"`
       directly into every aligned manifest record and per-clip `.npz` cache.
     - Never falls back to a fixed ID-hash speaker vector.
  3. Output contract (`--out-manifest <aligned_manifest.jsonl>`):
     - Preserves `mode`, `split`, `speaker_id`, `native_sr_hz`, `source_dataset`, `text`.
     - Adds `phones`, `phoneme_ids`, `word_stress`, `phone_durations_s`,
       `phone_durations_frames`, `frame_phoneme_ids_path` (`.npz` with exact keys
       `frame_phoneme_ids[T]`, `frame_stress[T]`, `mel_128[128,T]`, `f0[T]`,
       `speaker_emb[256]`, `n_mels=128`), `speaker_emb`, and
       `alignment_source` (`"mfa_textgrid"` | `"torchaudio_ctc"`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import zipfile

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PYTHON_DIR = REPO_ROOT / "python"

# Locked Ursula 48 kHz audio/mel contract (matches train_ursula_uni_speech_cuda.py & mel_128.py)
SAMPLE_RATE = 48000
HOP_LENGTH = 240
FPS = SAMPLE_RATE / float(HOP_LENGTH)  # 200.0 frames/sec (5.0 ms per frame)
N_MELS_ACOUSTIC = 128
N_MELS_SPEAKER = 80
SPEAKER_EMB_DIM = 256
DEFAULT_VOCAB_SIZE = 42
DEFAULT_N_STRESS = 4

# Exact match to train_ursula_uni_speech_cuda._ARPABET_TO_ID & crates/ursula-engine/src/g2p.rs
_ARPABET_TO_ID: Dict[str, int] = {
    "AA": 0, "AE": 1, "AH": 2, "AO": 3, "AW": 4, "AY": 5, "B": 6, "CH": 7,
    "D": 8, "DH": 9, "EH": 10, "ER": 11, "EY": 12, "F": 13, "G": 14, "HH": 15,
    "IH": 16, "IY": 17, "JH": 18, "K": 19, "L": 20, "M": 21, "N": 22, "NG": 23,
    "OW": 24, "OY": 25, "P": 26, "R": 27, "S": 28, "SH": 29, "T": 30, "TH": 31,
    "UH": 32, "UW": 33, "V": 34, "W": 35, "Y": 36, "Z": 37, "ZH": 38,
    "SIL": 39, "SP": 40, "BR": 41,
}
_ID_TO_ARPABET: Dict[int, str] = {v: k for k, v in _ARPABET_TO_ID.items()}
_VOWEL_IDS = frozenset({0, 1, 2, 3, 4, 5, 10, 11, 12, 16, 17, 24, 25, 32, 33})
_SIL_ID = _ARPABET_TO_ID["SIL"]  # 39
_SP_ID = _ARPABET_TO_ID["SP"]    # 40
_BR_ID = _ARPABET_TO_ID["BR"]    # 41
_NON_SPEECH_IDS = frozenset({_SIL_ID, _SP_ID, _BR_ID})

# Articulatory phonetic-class duration priors (relative units) for intra-word phone allocation.
# Keeps short plosives crisp (0.48-0.62) and vowels/diphthongs full (1.25-2.05) instead of
# even-splitting CTC word spans (which stretches stops and clips vowels).
PHONEME_DUR_WEIGHT: Dict[str, float] = {
    # Diphthongs & tense/full vowels (1.75-2.05)
    "AY": 2.05, "AW": 2.05, "OY": 2.05,
    "EY": 1.95, "OW": 1.95,
    "AA": 1.85, "AE": 1.85, "AO": 1.85,
    "EH": 1.75, "ER": 1.80, "IY": 1.85, "UW": 1.85,
    # Lax / reduced vowels (1.25-1.35)
    "AH": 1.25, "IH": 1.30, "UH": 1.35,
    # Fricatives & affricates (0.95-1.20)
    "SH": 1.20, "CH": 1.18, "S": 1.15, "JH": 1.08,
    "ZH": 1.05, "F": 1.05, "TH": 1.05,
    "Z": 1.00, "V": 0.95, "DH": 0.95,
    # Nasals, liquids, glides (0.80-1.05)
    "NG": 1.00, "M": 0.95, "R": 0.95, "L": 0.92, "N": 0.90, "W": 0.85, "Y": 0.80,
    # Aspirate
    "HH": 0.70,
    # Stops / plosives (0.48-0.62)
    "K": 0.62, "P": 0.60, "G": 0.56, "T": 0.52, "B": 0.50, "D": 0.48,
    # Non-speech tokens (fallback)
    "SIL": 1.00, "SP": 0.80, "BR": 1.20,
}

_TENSE_DIPHTHONG_VOWELS = frozenset({
    "AY", "AW", "OY", "EY", "OW", "AA", "AE", "AO", "EH", "ER", "IY", "UW",
})
_LAX_VOWELS = frozenset({"AH", "IH", "UH"})
_VOWEL_BASES = _TENSE_DIPHTHONG_VOWELS | _LAX_VOWELS
_OBSTRUENT_BASES = frozenset({
    "P", "T", "K", "B", "D", "G",
    "S", "SH", "Z", "ZH", "F", "V", "TH", "DH", "CH", "JH",
})

MIN_PHONE_DUR_S = 0.008
BOUNDARY_SNAP_MAX_SHIFT_S = 0.015
SLOW_RATE_THRESHOLD_PPS = 11.5
FAST_RATE_THRESHOLD_PPS = 15.0

# Standard MFA / Praat silence, pause, noise, and breath aliases
_SPECIAL_PHONE_ALIASES: Dict[str, str] = {
    "": "SIL",
    "SIL": "SIL",
    "<SIL>": "SIL",
    "#": "SIL",
    "PAU": "SIL",
    "EPS": "SIL",
    "SP": "SP",
    "<SP>": "SP",
    "SPN": "SP",
    "<SPN>": "SP",
    "UNK": "SP",
    "<UNK>": "SP",
    "OOV": "SP",
    "<OOV>": "SP",
    "BR": "BR",
    "<BR>": "BR",
    "BREATH": "BR",
    "<BREATH>": "BR",
    "INHALE": "BR",
    "EXHALE": "BR",
    "LAUGH": "BR",
    "LAUGHTER": "BR",
    "<LAUGH>": "BR",
    "SIGH": "BR",
    "<SIGH>": "BR",
    "NSN": "BR",
    "NOISE": "BR",
    "<NOISE>": "BR",
    "CG": "BR",
    "LS": "BR",
    "LG": "BR",
}

_PRESERVED_MANIFEST_KEYS = (
    "mode",
    "split",
    "speaker_id",
    "native_sr_hz",
    "source_dataset",
    "text",
)

_PHONE_TIER_CANDIDATES = ("phones", "phone", "phonemes", "phoneme", "arpabet")


class AlignmentError(ValueError):
    """Raised when forced alignment cannot honestly match text to audio."""


@dataclass(frozen=True)
class PhoneInterval:
    """Single non-overlapping phone interval in seconds."""

    xmin: float
    xmax: float
    label: str
    arpabet: str
    phoneme_id: int
    stress: int

    @property
    def duration_s(self) -> float:
        return self.xmax - self.xmin


@dataclass(frozen=True)
class FrameAlignment:
    """Exact frame-level alignment at 48 kHz / hop=240 (200 fps)."""

    phones: List[str]
    phoneme_ids: List[int]
    word_stress: List[int]
    phone_durations_s: List[float]
    phone_durations_frames: List[int]
    frame_phoneme_ids: List[int]
    frame_stress: List[int]
    n_frames: int
    alignment_source: str
    phones_per_sec: float = 0.0
    speaking_rate_class: str = "slow"
    phones_per_sec_active: float = 0.0
    phones_per_sec_span: float = 0.0
    rate_metric_basis: str = "speech_only"


@dataclass(frozen=True)
class TextGridTier:
    """Parsed Praat IntervalTier."""

    name: str
    xmin: float
    xmax: float
    intervals: List[Tuple[float, float, str]]


# ---------------------------------------------------------------------------
# Lazy trainer module loader (keeps TextGrid/CTC/tests zero-dep stdlib!)
# ---------------------------------------------------------------------------
def _import_trainer():
    if str(PYTHON_DIR) not in sys.path:
        sys.path.insert(0, str(PYTHON_DIR))
    import train_ursula_uni_speech_cuda as trainer  # type: ignore

    return trainer


def _try_import_numpy():
    try:
        import numpy as np  # type: ignore

        return np
    except ImportError:
        return None


def _try_import_torch():
    try:
        import torch  # type: ignore

        return torch
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# ARPAbet Phone & Stress Mapping (strict; zero silent corruption)
# ---------------------------------------------------------------------------
def map_arpabet_phone(label: str) -> Tuple[str, int, int]:
    """Map an ARPAbet / MFA phone label to `(canonical_label, phoneme_id, stress)`.

    - Strips trailing stress digits (`0`, `1`, `2`) when computing `phoneme_id` (`0..41`).
    - Preserves `0`/`1`/`2` stress for vowel phones (`0` for consonants/silence/breath).
    - Maps standard MFA silence/pause/breath aliases (`""`, `sil`, `sp`, `spn`, `breath`, ...).
    - Raises `AlignmentError` on unknown/bogus symbols.
    """
    raw = str(label).strip()
    upper = raw.upper()

    alias = _SPECIAL_PHONE_ALIASES.get(upper)
    if alias is not None:
        return alias, _ARPABET_TO_ID[alias], 0

    stress = 0
    base = upper
    if base and base[-1] in ("0", "1", "2"):
        stress = int(base[-1])
        base = base[:-1]
    elif base and base[-1] == "3":
        # Allow emphatic stress marker if ever supplied in custom TextGrids
        stress = 3
        base = base[:-1]

    pid = _ARPABET_TO_ID.get(base)
    if pid is None:
        raise AlignmentError(f"Unknown ARPAbet phone label in alignment: {label!r}")

    if pid in _VOWEL_IDS:
        canonical = f"{base}{stress}" if raw and raw[-1] in ("0", "1", "2", "3") else base
        return canonical, pid, stress
    return base, pid, 0


# ---------------------------------------------------------------------------
# Zero-Dep Stdlib Praat TextGrid Parser (Long & Short Formats)
# ---------------------------------------------------------------------------
_RE_ITEM_HDR = re.compile(r"^\s*item\s*\[\s*(\d+)\s*\]\s*:\s*$", re.IGNORECASE)
_RE_INTERVAL_HDR = re.compile(r"^\s*intervals\s*\[\s*(\d+)\s*\]\s*:\s*$", re.IGNORECASE)
_RE_KV_NUM = re.compile(r"^\s*(xmin|xmax|size)\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*$", re.IGNORECASE)
_RE_KV_STR = re.compile(r'^\s*(class|name|text)\s*=\s*"((?:""|[^"])*)"\s*$', re.IGNORECASE)
_RE_SHORT_STR = re.compile(r'^\s*"((?:""|[^"])*)"\s*$')
_RE_SHORT_NUM = re.compile(r"^\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*$")


def _unescape_praat_str(s: str) -> str:
    return s.replace('""', '"')


def _read_textgrid_text(path: Union[str, Path]) -> str:
    raw = Path(path).read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _parse_textgrid_long(lines: Sequence[str]) -> List[TextGridTier]:
    tiers: List[TextGridTier] = []
    cur_class: Optional[str] = None
    cur_name: Optional[str] = None
    cur_xmin: Optional[float] = None
    cur_xmax: Optional[float] = None
    cur_intervals: List[Tuple[float, float, str]] = []
    in_interval = False
    iv_xmin: Optional[float] = None
    iv_xmax: Optional[float] = None
    iv_text: Optional[str] = None
    in_item = False

    def _flush_interval() -> None:
        nonlocal in_interval, iv_xmin, iv_xmax, iv_text
        if in_interval:
            if iv_xmin is None or iv_xmax is None or iv_text is None:
                raise AlignmentError("Incomplete interval block in TextGrid")
            cur_intervals.append((iv_xmin, iv_xmax, iv_text))
        in_interval = False
        iv_xmin = iv_xmax = None
        iv_text = None

    def _flush_tier() -> None:
        nonlocal in_item, cur_class, cur_name, cur_xmin, cur_xmax, cur_intervals
        _flush_interval()
        if in_item and (cur_class or "").lower() == "intervaltier":
            tiers.append(
                TextGridTier(
                    name=cur_name or "",
                    xmin=0.0 if cur_xmin is None else cur_xmin,
                    xmax=0.0 if cur_xmax is None else cur_xmax,
                    intervals=list(cur_intervals),
                )
            )
        in_item = False
        cur_class = cur_name = None
        cur_xmin = cur_xmax = None
        cur_intervals = []

    for line in lines:
        s = line.strip()
        if not s:
            continue
        if _RE_ITEM_HDR.match(s):
            _flush_tier()
            in_item = True
            continue
        if not in_item:
            continue
        if _RE_INTERVAL_HDR.match(s):
            _flush_interval()
            in_interval = True
            continue
        m_str = _RE_KV_STR.match(s)
        if m_str:
            key, val = m_str.group(1).lower(), _unescape_praat_str(m_str.group(2))
            if in_interval and key == "text":
                iv_text = val
            elif not in_interval and key == "class":
                cur_class = val
            elif not in_interval and key == "name":
                cur_name = val
            continue
        m_num = _RE_KV_NUM.match(s)
        if m_num:
            key, val = m_num.group(1).lower(), float(m_num.group(2))
            if in_interval:
                if key == "xmin":
                    iv_xmin = val
                elif key == "xmax":
                    iv_xmax = val
            else:
                if key == "xmin":
                    cur_xmin = val
                elif key == "xmax":
                    cur_xmax = val

    _flush_tier()
    return tiers


def _parse_textgrid_short(lines: Sequence[str]) -> List[TextGridTier]:
    tokens = [ln.strip() for ln in lines if ln.strip()]
    idx = 0
    n = len(tokens)

    def _expect_num() -> float:
        nonlocal idx
        if idx >= n:
            raise AlignmentError("Unexpected EOF reading number in short TextGrid")
        m = _RE_SHORT_NUM.match(tokens[idx])
        if not m:
            raise AlignmentError(f"Expected number in short TextGrid, got {tokens[idx]!r}")
        idx += 1
        return float(m.group(1))

    def _expect_str() -> str:
        nonlocal idx
        if idx >= n:
            raise AlignmentError("Unexpected EOF reading string in short TextGrid")
        m = _RE_SHORT_STR.match(tokens[idx])
        if not m:
            raise AlignmentError(f"Expected quoted string in short TextGrid, got {tokens[idx]!r}")
        idx += 1
        return _unescape_praat_str(m.group(1))

    # Header: File type, Object class, xmin, xmax, <exists>, size
    if n < 7:
        raise AlignmentError("Short TextGrid too short")
    # Skip File type / Object class lines
    while idx < n and not _RE_SHORT_NUM.match(tokens[idx]):
        idx += 1
    _expect_num()  # global xmin
    _expect_num()  # global xmax
    if idx < n and tokens[idx].lower().startswith("<"):
        idx += 1
    n_tiers = int(round(_expect_num()))

    tiers: List[TextGridTier] = []
    for _ in range(n_tiers):
        tier_class = _expect_str()
        tier_name = _expect_str()
        t_xmin = _expect_num()
        t_xmax = _expect_num()
        size = int(round(_expect_num()))
        if tier_class.lower() == "intervaltier":
            intervals: List[Tuple[float, float, str]] = []
            for _ in range(size):
                ix0 = _expect_num()
                ix1 = _expect_num()
                itxt = _expect_str()
                intervals.append((ix0, ix1, itxt))
            tiers.append(TextGridTier(name=tier_name, xmin=t_xmin, xmax=t_xmax, intervals=intervals))
        elif tier_class.lower() == "texttier":
            for _ in range(size):
                _expect_num()
                _expect_str()
        else:
            raise AlignmentError(f"Unsupported TextGrid tier class: {tier_class!r}")
    return tiers


def parse_textgrid_string(text: str, tier_name: Optional[str] = None) -> List[PhoneInterval]:
    """Parse a Praat `.TextGrid` string (long or short format) into validated `PhoneInterval`s."""
    lines = text.splitlines()
    if not lines:
        raise AlignmentError("Empty TextGrid content")

    is_long = any(_RE_ITEM_HDR.match(ln) or re.match(r"^\s*size\s*=", ln, re.IGNORECASE) for ln in lines)
    tiers = _parse_textgrid_long(lines) if is_long else _parse_textgrid_short(lines)
    if not tiers:
        raise AlignmentError("No IntervalTier found in TextGrid")

    selected: Optional[TextGridTier] = None
    if tier_name:
        want = tier_name.strip().lower()
        for t in tiers:
            if t.name.strip().lower() == want:
                selected = t
                break
        if selected is None:
            available = [t.name for t in tiers]
            raise AlignmentError(f"Requested tier {tier_name!r} not found in TextGrid (available: {available})")
    else:
        for cand in _PHONE_TIER_CANDIDATES:
            for t in tiers:
                if t.name.strip().lower() == cand:
                    selected = t
                    break
            if selected is not None:
                break
        if selected is None:
            raise AlignmentError(
                f"No phone tier found in TextGrid (available tiers: {[t.name for t in tiers]})"
            )

    if not selected.intervals:
        raise AlignmentError(f"Selected TextGrid tier {selected.name!r} has zero intervals")

    return validate_and_map_intervals(selected.intervals)


def parse_textgrid_file(path: Union[str, Path], tier_name: Optional[str] = None) -> List[PhoneInterval]:
    """Read and parse a Praat `.TextGrid` file into validated `PhoneInterval`s."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"TextGrid file not found: {p}")
    return parse_textgrid_string(_read_textgrid_text(p), tier_name=tier_name)


def validate_and_map_intervals(
    raw_intervals: Sequence[Tuple[float, float, str]],
    overlap_tol_s: float = 1e-6,
) -> List[PhoneInterval]:
    """Validate `(xmin, xmax, label)` intervals and map labels to ARPAbet IDs + stress."""
    if not raw_intervals:
        raise AlignmentError("Alignment produced zero intervals")

    out: List[PhoneInterval] = []
    prev_xmax = 0.0
    for idx, (xmin, xmax, label) in enumerate(raw_intervals):
        x0 = float(xmin)
        x1 = float(xmax)
        if not (math.isfinite(x0) and math.isfinite(x1)):
            raise AlignmentError(f"Non-finite interval timestamp at index {idx}: ({x0}, {x1})")
        if x0 < -overlap_tol_s:
            raise AlignmentError(f"Negative interval xmin={x0} at index {idx}")
        x0 = max(0.0, x0)
        if x1 <= x0:
            raise AlignmentError(f"Non-positive interval duration at index {idx}: xmin={x0}, xmax={x1}")
        if idx > 0 and x0 < prev_xmax - overlap_tol_s:
            raise AlignmentError(
                f"Overlapping intervals at index {idx}: prev_xmax={prev_xmax:.6f} > xmin={x0:.6f}"
            )
        if idx > 0 and x0 < prev_xmax:
            x0 = prev_xmax
        canonical, pid, stress = map_arpabet_phone(label)
        out.append(
            PhoneInterval(
                xmin=x0,
                xmax=x1,
                label=label,
                arpabet=canonical,
                phoneme_id=pid,
                stress=stress,
            )
        )
        prev_xmax = x1
    return out


# ---------------------------------------------------------------------------
# Exact Frame-Aligned Conversion (48 kHz / hop=240 = 200 fps, Zero Drift)
# ---------------------------------------------------------------------------
def classify_speaking_rate(phones_per_sec: float) -> str:
    """Classify conversational pacing from speech `phones_per_sec`."""
    if phones_per_sec < SLOW_RATE_THRESHOLD_PPS:
        return "slow"
    if phones_per_sec > FAST_RATE_THRESHOLD_PPS:
        return "fast"
    return "normal"


def compute_speaking_rate(
    phoneme_ids: Sequence[int],
    phone_durations_s: Sequence[float],
) -> Tuple[float, str]:
    """Compute speech-only `(phones_per_sec, speaking_rate_class)` excluding SIL/SP/BR."""
    n_speech = 0
    speech_dur = 0.0
    for pid, dur in zip(phoneme_ids, phone_durations_s):
        if int(pid) in _NON_SPEECH_IDS:
            continue
        d = float(dur)
        if d > 0.0:
            n_speech += 1
            speech_dur += d
    if n_speech == 0 or speech_dur <= 0.0:
        return 0.0, "slow"
    pps = round(n_speech / speech_dur, 3)
    return pps, classify_speaking_rate(pps)


def compute_speech_span_speaking_rate(
    phoneme_ids: Sequence[int],
    phone_durations_s: Sequence[float],
) -> Tuple[float, str]:
    """Compute `(phones_per_sec, speaking_rate_class)` over first-to-last speech span.

    Trims leading and trailing SIL/SP/BR while keeping interior inter-word gaps.
    CTC peak-emission aligners (e.g. ``MMS_FA``) shrink word boxes around spike
    frames and dump onset/release durations into interior SIL, inflating strict
    speech-only ``phones_per_sec`` from ~12–14 p/s to ~20+ p/s.
    """
    speech_indices = [
        i
        for i, (pid, dur) in enumerate(zip(phoneme_ids, phone_durations_s))
        if int(pid) not in _NON_SPEECH_IDS and float(dur) > 0.0
    ]
    if not speech_indices:
        return 0.0, "slow"
    first_i = speech_indices[0]
    last_i = speech_indices[-1]
    span_dur = sum(max(0.0, float(d)) for d in phone_durations_s[first_i : last_i + 1])
    if span_dur <= 0.0:
        return 0.0, "slow"
    pps = round(len(speech_indices) / span_dur, 3)
    return pps, classify_speaking_rate(pps)


def _strip_stress_base(label: str) -> str:
    s = str(label).strip().upper()
    if s and s[-1] in ("0", "1", "2", "3"):
        s = s[:-1]
    return s


def phoneme_duration_weight(label: str, stress: int = 0) -> float:
    """Return articulatory prior duration weight for an ARPAbet phone + stress."""
    base = _strip_stress_base(label)
    w = PHONEME_DUR_WEIGHT.get(base, 1.0)
    if base in _VOWEL_BASES and int(stress) == 1:
        w *= 1.20
    elif base in _LAX_VOWELS and int(stress) == 0:
        w *= 0.85
    return w


def _allocate_weighted_durations(
    total_dur_s: float,
    weights: Sequence[float],
    min_dur_s: float = MIN_PHONE_DUR_S,
) -> List[float]:
    """Water-filling proportional allocation preserving `min_dur_s` and exact sum."""
    n = len(weights)
    if n == 0:
        return []
    if n == 1:
        return [total_dur_s]
    eff_min = min(float(min_dur_s), total_dur_s / float(n))
    w = [max(1e-6, float(x)) for x in weights]
    durs = [0.0] * n
    locked = [False] * n
    remaining = total_dur_s
    while True:
        free = [i for i in range(n) if not locked[i]]
        if not free:
            break
        w_sum = sum(w[i] for i in free)
        newly_locked = False
        for i in free:
            share = remaining * (w[i] / w_sum)
            if share < eff_min:
                durs[i] = eff_min
                locked[i] = True
                remaining -= eff_min
                newly_locked = True
        if not newly_locked:
            for i in free:
                durs[i] = remaining * (w[i] / w_sum)
            break
    diff = total_dur_s - sum(durs)
    if diff != 0.0:
        longest = max(range(n), key=lambda i: durs[i])
        durs[longest] += diff
    return durs


def _window_rms(wav: Any, center: int, half_win: int, np_mod: Any) -> float:
    n = len(wav)
    lo = max(0, center - half_win)
    hi = min(n, center + half_win)
    if hi <= lo:
        return 0.0
    seg = wav[lo:hi]
    if np_mod is not None and hasattr(seg, "dtype"):
        arr = np_mod.asarray(seg, dtype=np_mod.float64)
        return float(np_mod.sqrt(np_mod.mean(arr * arr)))
    sq = 0.0
    for x in seg:
        xf = float(x)
        sq += xf * xf
    return math.sqrt(sq / float(hi - lo))


def refine_phone_boundaries_energy(
    intervals: Sequence[PhoneInterval],
    wav_48k: Any,
    sr: int = SAMPLE_RATE,
    max_shift_s: float = BOUNDARY_SNAP_MAX_SHIFT_S,
    min_dur_s: float = MIN_PHONE_DUR_S,
    win_ms: float = 4.0,
    hop_ms: float = 1.0,
) -> List[PhoneInterval]:
    """Gently snap interior vowel<->stop/fricative boundaries to local RMS transitions.

    Searches within `+-max_shift_s` (default `+-15 ms`) around each touching
    vowel<->obstruent boundary using a short-window RMS gradient, keeping all
    boundaries strictly monotonic, outer endpoints fixed, and every phone
    at least `min_dur_s` (default `8 ms`) whenever the surrounding span permits.
    Pure-Python and NumPy compatible.
    """
    n_iv = len(intervals)
    if n_iv < 2 or wav_48k is None:
        return list(intervals)
    n_samples = len(wav_48k)
    if n_samples == 0 or sr <= 0:
        return list(intervals)

    np_mod = _try_import_numpy()
    win_samples = max(4, int(round(sr * (win_ms * 1e-3))))
    half_win = max(2, win_samples // 2)
    hop_samples = max(1, int(round(sr * (hop_ms * 1e-3))))
    grad_offset_s = 0.5 * (win_ms * 1e-3)
    grad_offset_samples = max(1, int(round(sr * grad_offset_s)))

    # Keep exact copy of mutable boundary endpoints
    xmins = [iv.xmin for iv in intervals]
    xmaxs = [iv.xmax for iv in intervals]

    for i in range(n_iv - 1):
        left = intervals[i]
        right = intervals[i + 1]
        # Only refine touching interior boundaries
        if abs(xmaxs[i] - xmins[i + 1]) > 1e-6:
            continue
        if left.phoneme_id in _NON_SPEECH_IDS or right.phoneme_id in _NON_SPEECH_IDS:
            continue
        l_base = _strip_stress_base(left.arpabet)
        r_base = _strip_stress_base(right.arpabet)
        l_vowel = l_base in _VOWEL_BASES
        r_vowel = r_base in _VOWEL_BASES
        l_obstr = l_base in _OBSTRUENT_BASES
        r_obstr = r_base in _OBSTRUENT_BASES

        if l_obstr and r_vowel:
            direction = 1.0   # rising energy: consonant release -> vowel
        elif l_vowel and r_obstr:
            direction = -1.0  # falling energy: vowel -> consonant closure/frication
        else:
            continue

        b0 = xmaxs[i]
        # Respect strict monotonicity and min_dur_s on both adjacent phones
        lo_t = max(b0 - max_shift_s, xmins[i] + min_dur_s)
        hi_t = min(b0 + max_shift_s, xmaxs[i + 1] - min_dur_s)
        if lo_t >= hi_t:
            continue

        lo_c = max(0, int(round(lo_t * sr)))
        hi_c = min(n_samples - 1, int(round(hi_t * sr)))
        if hi_c <= lo_c:
            continue

        candidates = list(range(lo_c, hi_c + 1, hop_samples))
        if candidates[-1] != hi_c:
            candidates.append(hi_c)

        max_rms = 0.0
        min_rms = float("inf")
        grads: List[Tuple[int, float]] = []
        for c in candidates:
            rms_l = _window_rms(wav_48k, c - grad_offset_samples, half_win, np_mod)
            rms_r = _window_rms(wav_48k, c + grad_offset_samples, half_win, np_mod)
            max_rms = max(max_rms, rms_l, rms_r)
            min_rms = min(min_rms, rms_l, rms_r)
            grads.append((c, direction * (rms_r - rms_l)))

        # Skip flat / silent windows so boundaries never drift on noise
        if (max_rms - min_rms) < 1e-4:
            continue

        best_c = int(round(b0 * sr))
        best_score = float("-inf")
        max_shift_denom = max(max_shift_s, 1e-6)
        grad_norm = max(max_rms - min_rms, 1e-6)
        best_raw_grad = 0.0
        for c, raw_g in grads:
            t_c = c / float(sr)
            prox_penalty = 0.02 * (((t_c - b0) / max_shift_denom) ** 2)
            score = (raw_g / grad_norm) - prox_penalty
            if score > best_score:
                best_score = score
                best_c = c
                best_raw_grad = raw_g

        # Only apply if there is a genuine directional transition
        if best_raw_grad > max(1e-4, 0.05 * max_rms):
            new_b = best_c / float(sr)
            new_b = max(lo_t, min(hi_t, new_b))
            xmaxs[i] = new_b
            xmins[i + 1] = new_b

    return [
        PhoneInterval(
            xmin=xmins[k],
            xmax=xmaxs[k],
            label=iv.label,
            arpabet=iv.arpabet,
            phoneme_id=iv.phoneme_id,
            stress=iv.stress,
        )
        for k, iv in enumerate(intervals)
    ]


def build_frame_alignment(
    intervals: Sequence[PhoneInterval],
    alignment_source: str,
    target_frames: Optional[int] = None,
    sr: int = SAMPLE_RATE,
    hop_length: int = HOP_LENGTH,
    gap_tol_s: float = 1e-4,
    max_end_overflow_s: float = 0.25,
) -> FrameAlignment:
    """Convert non-overlapping `PhoneInterval`s into exact frame-aligned arrays.

    Guarantees:
      - `len(phones) == len(phoneme_ids) == len(word_stress) == len(phone_durations_s) == len(phone_durations_frames)`
      - `sum(phone_durations_frames) == n_frames` (exact!)
      - `len(frame_phoneme_ids) == len(frame_stress) == n_frames`
      - Every frame `0 <= t < n_frames` belongs to exactly one interval (zero overlap, zero gap).
    """
    if not intervals:
        raise AlignmentError("Cannot build frame alignment from empty intervals")
    if alignment_source not in ("mfa_textgrid", "torchaudio_ctc"):
        raise ValueError(f"Invalid alignment_source: {alignment_source!r}")

    fps = float(sr) / float(hop_length)
    max_xmax = intervals[-1].xmax
    if target_frames is None:
        total_frames = int(round(max_xmax * fps))
        if total_frames <= 0:
            raise AlignmentError(f"Alignment duration {max_xmax}s rounds to zero frames at {fps} fps")
    else:
        total_frames = int(target_frames)
        if total_frames <= 0:
            raise AlignmentError(f"target_frames must be > 0, got {total_frames}")
        audio_dur_s = total_frames / fps
        if max_xmax > audio_dur_s + max_end_overflow_s:
            raise AlignmentError(
                f"Alignment end ({max_xmax:.3f}s) exceeds audio duration ({audio_dur_s:.3f}s) "
                f"by more than {max_end_overflow_s:.3f}s"
            )

    # Fill leading and inter-phone gaps with explicit SIL intervals so [0, total_dur] is contiguous
    contiguous: List[PhoneInterval] = []
    cursor = 0.0
    for iv in intervals:
        if iv.xmin - cursor > gap_tol_s:
            contiguous.append(
                PhoneInterval(
                    xmin=cursor,
                    xmax=iv.xmin,
                    label="sil",
                    arpabet="SIL",
                    phoneme_id=_SIL_ID,
                    stress=0,
                )
            )
        contiguous.append(iv)
        cursor = max(cursor, iv.xmax)

    total_dur_s = total_frames / fps
    if total_dur_s - cursor > gap_tol_s:
        contiguous.append(
            PhoneInterval(
                xmin=cursor,
                xmax=total_dur_s,
                label="sil",
                arpabet="SIL",
                phoneme_id=_SIL_ID,
                stress=0,
            )
        )

    phones: List[str] = []
    phoneme_ids: List[int] = []
    word_stress: List[int] = []
    phone_durations_s: List[float] = []
    phone_durations_frames: List[int] = []
    frame_phoneme_ids: List[int] = [0] * total_frames
    frame_stress: List[int] = [0] * total_frames

    prev_f = 0
    last_idx = len(contiguous) - 1
    for i, iv in enumerate(contiguous):
        if i == last_idx:
            end_f = total_frames
        else:
            end_f = int(round(iv.xmax * fps))
            if end_f < prev_f:
                end_f = prev_f
            elif end_f > total_frames:
                end_f = total_frames
        dur_f = end_f - prev_f
        for t in range(prev_f, end_f):
            frame_phoneme_ids[t] = iv.phoneme_id
            frame_stress[t] = iv.stress
        phones.append(iv.arpabet)
        phoneme_ids.append(iv.phoneme_id)
        word_stress.append(iv.stress)
        phone_durations_s.append(round(iv.duration_s, 6))
        phone_durations_frames.append(dur_f)
        prev_f = end_f

    # Verify strict invariants before returning
    assert sum(phone_durations_frames) == total_frames
    assert len(frame_phoneme_ids) == total_frames
    assert len(frame_stress) == total_frames

    pps_active, cls_active = compute_speaking_rate(phoneme_ids, phone_durations_s)
    pps_span, cls_span = compute_speech_span_speaking_rate(phoneme_ids, phone_durations_s)
    if alignment_source in ("torchaudio_ctc", "mms_fa"):
        pps, rate_class, basis = pps_span, cls_span, "speech_span_ctc"
    else:
        pps, rate_class, basis = pps_active, cls_active, "speech_only"

    return FrameAlignment(
        phones=phones,
        phoneme_ids=phoneme_ids,
        word_stress=word_stress,
        phone_durations_s=phone_durations_s,
        phone_durations_frames=phone_durations_frames,
        frame_phoneme_ids=frame_phoneme_ids,
        frame_stress=frame_stress,
        n_frames=total_frames,
        alignment_source=alignment_source,
        phones_per_sec=pps,
        speaking_rate_class=rate_class,
        phones_per_sec_active=pps_active,
        phones_per_sec_span=pps_span,
        rate_metric_basis=basis,
    )


def slice_aligned_segment(
    arrays: Dict[str, Any],
    start_frame: int,
    length: int,
) -> Dict[str, Any]:
    """Zero-overlap matched slicing across `frame_phoneme_ids`, `frame_stress`, `mel_128`, `f0`."""
    s = int(start_frame)
    L = int(length)
    if s < 0 or L <= 0:
        raise ValueError(f"Invalid slice range: start_frame={s}, length={L}")
    e = s + L

    fp = arrays["frame_phoneme_ids"]
    fs = arrays["frame_stress"]
    mel = arrays["mel_128"]
    f0 = arrays["f0"]
    T = len(fp)
    if e > T or len(fs) != T or len(f0) != T:
        raise ValueError(
            f"Aligned slice [{s}:{e}] out of bounds for T={T} "
            f"(stress={len(fs)}, f0={len(f0)})"
        )
    mel_T = len(mel[0]) if not hasattr(mel, "shape") else int(mel.shape[1])
    if mel_T != T:
        raise ValueError(f"mel_128 frame length {mel_T} != frame_phoneme_ids length {T}")

    if hasattr(mel, "shape"):
        mel_slice = mel[:, s:e]
    else:
        mel_slice = [row[s:e] for row in mel]

    out = {
        "frame_phoneme_ids": fp[s:e],
        "frame_stress": fs[s:e],
        "mel_128": mel_slice,
        "f0": f0[s:e],
    }
    if "speaker_emb" in arrays:
        out["speaker_emb"] = arrays["speaker_emb"]
    return out


# ---------------------------------------------------------------------------
# CTC Viterbi Forced Alignment (Stdlib + NumPy + Optional torchaudio Fast Path)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TokenSpan:
    """Aligned target token span `[start_frame, end_frame)` (end exclusive)."""

    token_index: int
    token_id: int
    start_frame: int
    end_frame: int
    score: float


def _ctc_min_frames(token_ids: Sequence[int]) -> int:
    if not token_ids:
        return 0
    repeats = sum(1 for i in range(1, len(token_ids)) if token_ids[i] == token_ids[i - 1])
    return len(token_ids) + repeats


def ctc_viterbi_align_py(
    log_probs: Sequence[Sequence[float]],
    token_ids: Sequence[int],
    blank_id: int = 0,
) -> List[TokenSpan]:
    """Pure-stdlib exact CTC Viterbi forced alignment.

    Args:
        log_probs: `[T, V]` matrix of frame log-probabilities.
        token_ids: `[L]` target token indices (none may equal `blank_id`).
        blank_id: CTC blank symbol index.

    Returns:
        List of `L` strictly ordered, non-overlapping `TokenSpan`s.
    """
    T = len(log_probs)
    L = len(token_ids)
    if L == 0:
        raise AlignmentError("CTC alignment target token_ids is empty")
    if T == 0:
        raise AlignmentError("CTC alignment log_probs has zero frames")
    for tid in token_ids:
        if tid == blank_id:
            raise AlignmentError(f"Target token_ids must not contain blank_id={blank_id}")

    min_t = _ctc_min_frames(token_ids)
    if T < min_t:
        raise AlignmentError(
            f"Audio too short for CTC forced alignment: T={T} < minimum required {min_t} frames for L={L} tokens"
        )

    vocab_size = len(log_probs[0])
    for tid in token_ids:
        if tid < 0 or tid >= vocab_size:
            raise AlignmentError(f"Target token id {tid} out of vocab bounds [0, {vocab_size})")

    # Expanded CTC lattice: [blank, t0, blank, t1, ..., t_{L-1}, blank]
    S = 2 * L + 1
    expanded = [blank_id] * S
    for i, tid in enumerate(token_ids):
        expanded[2 * i + 1] = int(tid)

    neg_inf = float("-inf")
    dp = [neg_inf] * S
    backptr: List[List[int]] = [[0] * S for _ in range(T)]

    dp[0] = float(log_probs[0][expanded[0]])
    dp[1] = float(log_probs[0][expanded[1]])

    for t in range(1, T):
        row = log_probs[t]
        new_dp = [neg_inf] * S
        bp_row = backptr[t]
        for s in range(S):
            emit = float(row[expanded[s]])
            if math.isnan(emit):
                raise AlignmentError(f"NaN in CTC log_probs at frame {t}, token {expanded[s]}")
            best_prev = dp[s]
            best_s = s
            if s > 0 and dp[s - 1] > best_prev:
                best_prev = dp[s - 1]
                best_s = s - 1
            if (
                s >= 2
                and expanded[s] != blank_id
                and expanded[s] != expanded[s - 2]
                and dp[s - 2] > best_prev
            ):
                best_prev = dp[s - 2]
                best_s = s - 2
            if best_prev != neg_inf and emit != neg_inf:
                new_dp[s] = best_prev + emit
            bp_row[s] = best_s
        dp = new_dp

    end_blank = dp[S - 1]
    end_tok = dp[S - 2]
    if end_blank == neg_inf and end_tok == neg_inf:
        raise AlignmentError("CTC Viterbi alignment failed: no finite path from start to end")

    cur_s = (S - 1) if end_blank >= end_tok else (S - 2)
    path = [0] * T
    path[T - 1] = cur_s
    for t in range(T - 1, 0, -1):
        cur_s = backptr[t][cur_s]
        path[t - 1] = cur_s

    # Collapse expanded state path into exact per-token spans [start_frame, end_frame)
    spans: List[Optional[List[int]]] = [None] * L
    scores: List[float] = [0.0] * L
    counts: List[int] = [0] * L
    for t, s in enumerate(path):
        if s % 2 == 1:
            ti = (s - 1) // 2
            if spans[ti] is None:
                spans[ti] = [t, t + 1]
            else:
                spans[ti][1] = t + 1  # type: ignore[index]
            scores[ti] += float(log_probs[t][expanded[s]])
            counts[ti] += 1

    out: List[TokenSpan] = []
    for ti in range(L):
        sp = spans[ti]
        if sp is None or counts[ti] == 0:
            raise AlignmentError(f"CTC alignment dropped target token index {ti} (id={token_ids[ti]})")
        out.append(
            TokenSpan(
                token_index=ti,
                token_id=int(token_ids[ti]),
                start_frame=sp[0],
                end_frame=sp[1],
                score=scores[ti] / float(counts[ti]),
            )
        )
    return out


def ctc_viterbi_align(
    log_probs: Any,
    token_ids: Sequence[int],
    blank_id: int = 0,
) -> List[TokenSpan]:
    """Run CTC forced alignment using `torchaudio.functional.forced_align` or Viterbi fallback."""
    torch = _try_import_torch()
    if torch is not None and isinstance(log_probs, torch.Tensor):
        try:
            import torchaudio.functional as TAF  # type: ignore

            lp = log_probs.detach().float()
            if lp.ndim == 2:
                lp = lp.unsqueeze(0)
            T, V = int(lp.shape[1]), int(lp.shape[2])
            if not token_ids:
                raise AlignmentError("CTC alignment target token_ids is empty")
            min_t = _ctc_min_frames(token_ids)
            if T < min_t:
                raise AlignmentError(
                    f"Audio too short for CTC forced alignment: T={T} < minimum required {min_t} frames"
                )
            targets = torch.tensor([list(token_ids)], dtype=torch.int32, device=lp.device)
            aligned, scores = TAF.forced_align(lp, targets, blank=blank_id)
            tok_spans = TAF.merge_tokens(aligned[0], scores[0].exp(), blank=blank_id)
            if len(tok_spans) != len(token_ids):
                raise AlignmentError(
                    f"torchaudio forced_align returned {len(tok_spans)} spans != {len(token_ids)} targets"
                )
            return [
                TokenSpan(
                    token_index=i,
                    token_id=int(token_ids[i]),
                    start_frame=int(sp.start),
                    end_frame=int(sp.end),
                    score=float(math.log(max(float(sp.score), 1e-12))),
                )
                for i, sp in enumerate(tok_spans)
            ]
        except (ImportError, AttributeError):
            lp_list = log_probs.detach().float().cpu().tolist()
            return ctc_viterbi_align_py(lp_list, token_ids, blank_id=blank_id)

    # NumPy array or Python nested list
    if hasattr(log_probs, "tolist"):
        return ctc_viterbi_align_py(log_probs.tolist(), token_ids, blank_id=blank_id)
    return ctc_viterbi_align_py(log_probs, token_ids, blank_id=blank_id)


# ---------------------------------------------------------------------------
# Text -> CTC Words & Character Spans -> TextGrid-Compatible PhoneIntervals
# ---------------------------------------------------------------------------
_NONVERBAL_TAG_RE = re.compile(r"\[([^\]]{1,32})\]|<([^>]{1,32})>")
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def _normalize_text_for_ctc(text: str, labels: Sequence[str]) -> Tuple[List[str], str]:
    """Normalize text into alignable words matching a CTC bundle vocabulary."""
    cleaned = _NONVERBAL_TAG_RE.sub(" ", str(text or ""))
    label_set = set(labels)
    has_upper = any(ch.isalpha() and ch.isupper() for ch in label_set if len(ch) == 1)
    has_lower = any(ch.isalpha() and ch.islower() for ch in label_set if len(ch) == 1)
    sep = "|" if "|" in label_set else ""

    words: List[str] = []
    for raw_w in _WORD_RE.findall(cleaned):
        w = raw_w.upper() if (has_upper and not has_lower) else raw_w.lower()
        # Keep only characters present in vocabulary (e.g., drop apostrophe if vocab lacks it)
        filt = "".join(ch for ch in w if ch in label_set)
        if filt:
            words.append(filt)
    return words, sep


def _is_vowel_label(label: str) -> bool:
    return _import_trainer()._ARPABET_TO_ID.get(label) in _VOWEL_IDS


def _word_to_phones_with_stress(word: str) -> List[Tuple[str, int, int]]:
    """Convert an English word to `(canonical_arpabet, phoneme_id, stress)` tuples."""
    trainer = _import_trainer()
    pairs = trainer._word_to_arpabet_stress(word)
    out: List[Tuple[str, int, int]] = []
    for pid, stress in pairs:
        base = _ID_TO_ARPABET.get(int(pid), "SP")
        st = int(stress) if int(pid) in _VOWEL_IDS else 0
        canon = f"{base}{st}" if int(pid) in _VOWEL_IDS else base
        out.append((canon, int(pid), st))
    return out


def word_spans_to_phone_intervals(
    words: Sequence[str],
    word_times_s: Sequence[Tuple[float, float]],
    word_to_phones_fn: Optional[Callable[[str], List[Tuple[str, int, int]]]] = None,
    wav_48k: Any = None,
    sr: int = SAMPLE_RATE,
    snap_boundaries: bool = True,
) -> List[PhoneInterval]:
    """Convert real CTC-aligned word spans `(start_s, end_s)` into `PhoneInterval`s.

    Each word's exact acoustic CTC span `[start_s, end_s]` is partitioned using
    articulatory phonetic-class duration weights (`PHONEME_DUR_WEIGHT` with stress
    modulation, floor `>= 8 ms` when word length permits, exact span sum). When
    `wav_48k` is provided and `snap_boundaries=True`, interior vowel<->stop/fricative
    boundaries are gently snapped (within `+-15 ms`) to local RMS transitions while
    preserving strict monotonicity and outer word span endpoints. Inter-word gaps
    are preserved as `SIL`.
    """
    if len(words) != len(word_times_s):
        raise AlignmentError(f"Word count {len(words)} != word span count {len(word_times_s)}")
    if not words:
        raise AlignmentError("No aligned words to convert to phone intervals")

    g2p = word_to_phones_fn or _word_to_phones_with_stress
    raw: List[PhoneInterval] = []
    prev_end = 0.0
    for w, (t0, t1) in zip(words, word_times_s):
        s0 = max(prev_end, float(t0))
        s1 = float(t1)
        if s1 <= s0:
            raise AlignmentError(f"Invalid CTC span for word {w!r}: ({t0}, {t1})")
        phones = g2p(w)
        if not phones:
            raise AlignmentError(f"G2P returned zero phones for aligned word {w!r}")
        if s0 - prev_end > 1e-4:
            raw.append(
                PhoneInterval(
                    xmin=prev_end,
                    xmax=s0,
                    label="sil",
                    arpabet="SIL",
                    phoneme_id=_SIL_ID,
                    stress=0,
                )
            )
        weights = [phoneme_duration_weight(canon, st) for canon, _pid, st in phones]
        durs = _allocate_weighted_durations(s1 - s0, weights, min_dur_s=MIN_PHONE_DUR_S)
        word_ivs: List[PhoneInterval] = []
        cur = s0
        for pi, ((canon, pid, st), dur) in enumerate(zip(phones, durs)):
            nxt = s1 if pi == len(phones) - 1 else (cur + dur)
            word_ivs.append(
                PhoneInterval(
                    xmin=cur,
                    xmax=nxt,
                    label=canon,
                    arpabet=canon,
                    phoneme_id=pid,
                    stress=st,
                )
            )
            cur = nxt
        if snap_boundaries and wav_48k is not None and len(word_ivs) >= 2:
            word_ivs = refine_phone_boundaries_energy(word_ivs, wav_48k, sr=sr)
        raw.extend(word_ivs)
        prev_end = s1
    return raw


def _char_spans_to_word_times_s(
    words: Sequence[str],
    char_spans: Sequence[TokenSpan],
    has_sep: bool,
    frame_duration_s: float,
) -> List[Tuple[float, float]]:
    """Aggregate CTC character `TokenSpan`s back into word `(start_s, end_s)` tuples."""
    word_times: List[Tuple[float, float]] = []
    cursor = 0
    for wi, w in enumerate(words):
        n_chars = len(w)
        if cursor + n_chars > len(char_spans):
            raise AlignmentError(f"CTC character spans exhausted while mapping word {w!r}")
        first = char_spans[cursor]
        last = char_spans[cursor + n_chars - 1]
        t0 = first.start_frame * frame_duration_s
        t1 = last.end_frame * frame_duration_s
        if t1 <= t0:
            raise AlignmentError(f"Zero-length CTC span for word {w!r}: ({t0}, {t1})")
        word_times.append((t0, t1))
        cursor += n_chars
        if has_sep and wi < len(words) - 1:
            cursor += 1
    if cursor != len(char_spans):
        raise AlignmentError(f"Unconsumed CTC character spans: cursor={cursor} != total={len(char_spans)}")
    return word_times


# ---------------------------------------------------------------------------
# Torchaudio GPU CTC Aligner Wrapper (`mms_fa` / `torchaudio_ctc`)
# ---------------------------------------------------------------------------
class TorchaudioCTCAligner:
    """Lazy-loading GPU CTC forced aligner backed by `torchaudio.pipelines`."""

    def __init__(self, backend: str = "torchaudio_ctc", device: str = "auto") -> None:
        if backend not in ("mms_fa", "torchaudio_ctc"):
            raise ValueError(f"Unsupported CTC aligner backend: {backend!r}")
        self.backend = backend
        self.device_arg = device
        self._model = None
        self._labels: Tuple[str, ...] = ()
        self._dictionary: Dict[str, int] = {}
        self._bundle_sr = 16000
        self._device = None
        self._bundle_name = ""

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        trainer = _import_trainer()
        torch = _try_import_torch()
        if torch is None:
            raise RuntimeError(
                f"--aligner {self.backend} requires PyTorch + torchaudio installed (e.g. on Colab GPU)"
            )
        try:
            import torchaudio  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                f"--aligner {self.backend} requires torchaudio installed (pip install torchaudio)"
            ) from exc

        if self.backend == "mms_fa":
            if not hasattr(torchaudio.pipelines, "MMS_FA"):
                raise RuntimeError(
                    "torchaudio.pipelines.MMS_FA is not available in this torchaudio build; "
                    "use --aligner torchaudio_ctc or upgrade torchaudio"
                )
            bundle = torchaudio.pipelines.MMS_FA
            self._bundle_name = "MMS_FA"
        else:
            if hasattr(torchaudio.pipelines, "MMS_FA"):
                bundle = torchaudio.pipelines.MMS_FA
                self._bundle_name = "MMS_FA"
            else:
                bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
                self._bundle_name = "WAV2VEC2_ASR_BASE_960H"

        dev = trainer.resolve_device(self.device_arg)
        model = bundle.get_model().to(dev)
        model.eval()
        labels = tuple(bundle.get_labels())
        self._model = model
        self._labels = labels
        self._dictionary = {c: i for i, c in enumerate(labels)}
        self._bundle_sr = int(bundle.sample_rate)
        self._device = dev

    def align(self, wav_48k: Any, text: str) -> List[PhoneInterval]:
        self._ensure_loaded()
        trainer = _import_trainer()
        torch = _try_import_torch()
        assert torch is not None and self._model is not None

        words, sep = _normalize_text_for_ctc(text, self._labels)
        if not words:
            raise AlignmentError(f"Text has no alignable words for {self._bundle_name}: {text!r}")

        transcript_tokens: List[str] = []
        for wi, w in enumerate(words):
            transcript_tokens.extend(list(w))
            if sep and wi < len(words) - 1:
                transcript_tokens.append(sep)
        target_ids = [self._dictionary[ch] for ch in transcript_tokens]

        blank_id = self._dictionary.get("-", 0)
        if any(tid == blank_id for tid in target_ids):
            # MMS_FA uses '-' as blank (id 0); WAV2VEC2_ASR_BASE_960H uses '-' as blank (id 0) and '|' as word sep
            raise AlignmentError(f"Target transcript contains CTC blank symbol for {self._bundle_name}")

        wav_16k = trainer.resample_to_48k_np(wav_48k, SAMPLE_RATE, self._bundle_sr)
        if len(wav_16k) < 320:
            raise AlignmentError(f"Audio too short for CTC alignment: {len(wav_16k)} samples @ {self._bundle_sr} Hz")

        wav_t = torch.from_numpy(wav_16k).float().unsqueeze(0).to(self._device)
        with torch.inference_mode():
            emissions, _ = self._model(wav_t)
            log_probs = torch.log_softmax(emissions, dim=-1)[0]  # [T_ctc, V]

        audio_dur_s = float(len(wav_16k)) / float(self._bundle_sr)
        frame_dur_s = audio_dur_s / float(max(1, int(log_probs.shape[0])))

        char_spans = ctc_viterbi_align(log_probs, target_ids, blank_id=blank_id)
        word_times = _char_spans_to_word_times_s(words, char_spans, bool(sep), frame_dur_s)
        return word_spans_to_phone_intervals(words, word_times, wav_48k=wav_48k, sr=SAMPLE_RATE)


class SphinxPhoneAligner:
    """Places every single sound, not only every word, with PocketSphinx (MIT/BSD, CPU).

    The CTC aligners above find where each *word* sits and then split the word by rule
    of thumb. This one listens for each sound, so the talking model is taught the right
    sound at the right moment. Its model and dictionary may be used commercially, which
    is not true of the `mms_fa` weights (CC BY-NC).
    """

    FRAME_S = 0.01
    PADS = (3200, 4800, 1600, 6400, 2400, 8000, 800, 0, 3240, 3280, 4000, 5600, 1200, 2000, 7200, 9600)  # silence around the clip, 16 kHz samples

    def __init__(self) -> None:
        self._dec = None

    def _decoder(self):
        if self._dec is None:
            try:
                from pocketsphinx import Decoder  # type: ignore
            except ImportError as exc:
                raise RuntimeError("--aligner sphinx requires `pip install pocketsphinx`") from exc
            self._dec = Decoder(lm=None, loglevel="FATAL", samprate=16000)
        return self._dec

    @staticmethod
    def _stressed(word: str, phones: Sequence[str]) -> List[Tuple[str, int]]:
        """Give the heard sounds of `word` the stress its dictionary entry has."""
        ref = [(canon.rstrip("012"), st) for canon, _pid, st in _word_to_phones_with_stress(word)]
        if [r[0] for r in ref] == list(phones):
            return [(p, st) for p, (_r, st) in zip(phones, ref)]
        ref_v = [st for r, st in ref if _is_vowel_label(r)]
        out: List[Tuple[str, int]] = []
        k = 0
        for p in phones:
            if _is_vowel_label(p):
                out.append((p, ref_v[k] if k < len(ref_v) else 0))
                k += 1
            else:
                out.append((p, 0))
        return out

    def align(self, wav_48k: Any, text: str) -> List[PhoneInterval]:
        np_mod = _try_import_numpy()
        trainer = _import_trainer()
        dec = self._decoder()
        words = [w.strip("'") for w in re.findall(r"[a-z']+", text.lower().replace("\u2019", "'"))]
        words = [w for w in words if w]
        if not words:
            raise AlignmentError(f"Text has no alignable words: {text!r}")
        for w in words:
            if dec.lookup_word(w) is None:
                phones = [canon.rstrip("012") for canon, _pid, _st in _word_to_phones_with_stress(w)]
                if not phones:
                    raise AlignmentError(f"No pronunciation for word {w!r}")
                dec.add_word(w, " ".join(phones), True)
        y = trainer.resample_to_48k_np(wav_48k, SAMPLE_RATE, 16000) * 32767.0
        rng = np_mod.random.default_rng(0)
        segs = None
        used_pad = 0
        for pad in self.PADS:
            noise = [rng.normal(0.0, 4.0, pad) for _ in range(2)]
            pcm = np_mod.concatenate([noise[0], y, noise[1]]).clip(-32768, 32767).astype("<i2").tobytes()
            try:
                dec.set_align_text(" ".join(words))
                for second in (False, True):
                    if second:
                        dec.set_alignment()
                    dec.start_utt()
                    dec.process_raw(pcm, full_utt=True)
                    dec.end_utt()
                ali = dec.get_alignment()
            except RuntimeError:
                continue
            if ali is not None:
                segs = [(w.name, [(p.name, p.start, p.duration) for p in w]) for w in ali]
                used_pad = pad
                break
        if segs is None:
            raise AlignmentError(f"Could not place the sounds of {text!r}")
        shift = used_pad / 16000.0
        total = len(wav_48k) / float(SAMPLE_RATE)
        out: List[PhoneInterval] = []
        cur = 0.0
        heard = 0
        for name, phones in segs:
            word = re.sub(r"\(\d+\)$", "", name)
            silent = word.startswith("<") or word.startswith("[") or phones[0][0] == "SIL"
            heard += 0 if silent else 1
            labels = [("SIL", 0)] * len(phones) if silent else self._stressed(word, [p[0] for p in phones])
            for (_n, start, dur), (label, stress) in zip(phones, labels):
                end = min(total, max(cur, (start + dur) * self.FRAME_S - shift))
                if end - cur < 1e-6:
                    continue
                canon = f"{label}{stress}" if _is_vowel_label(label) else label
                base, pid, st = map_arpabet_phone(canon)
                out.append(
                    PhoneInterval(xmin=cur, xmax=end, label=canon, arpabet=base, phoneme_id=pid, stress=st)
                )
                cur = end
        if heard != len(words) or not out:
            raise AlignmentError(f"Placed {heard} of {len(words)} words of {text!r}")
        return out


# ---------------------------------------------------------------------------
# MFA TextGrid Resolver / Subprocess Wrapper
# ---------------------------------------------------------------------------
def _find_textgrid_for_record(
    rec: Dict[str, Any],
    wav_path: Path,
    textgrid_dir: Optional[Path],
) -> Optional[Path]:
    explicit = rec.get("textgrid_path")
    if explicit:
        p = Path(str(explicit))
        if p.is_file():
            return p
    if textgrid_dir is not None:
        uid = str(rec.get("uid") or "").strip()
        spk = str(rec.get("speaker_id") or "").strip()
        candidates = [
            textgrid_dir / f"{wav_path.stem}.TextGrid",
            textgrid_dir / f"{wav_path.stem}.textgrid",
        ]
        if uid:
            candidates.insert(0, textgrid_dir / f"{uid}.TextGrid")
        if spk:
            candidates.append(textgrid_dir / spk / f"{wav_path.stem}.TextGrid")
        for c in candidates:
            if c.is_file():
                return c
    sidecar = wav_path.with_suffix(".TextGrid")
    if sidecar.is_file():
        return sidecar
    return None


def run_mfa_single_clip(
    wav_path: Path,
    text: str,
    out_dir: Path,
    dictionary: str = "english_us_arpa",
    acoustic_model: str = "english_us_arpa",
) -> Path:
    """Invoke Montreal Forced Aligner CLI (`mfa align`) for a single `(wav, text)` pair."""
    mfa_bin = shutil.which("mfa")
    if mfa_bin is None:
        raise RuntimeError(
            "Montreal Forced Aligner (`mfa`) is not installed on PATH. "
            "Provide precomputed --textgrid-dir or switch to --aligner torchaudio_ctc / mms_fa."
        )
    with tempfile.TemporaryDirectory(prefix="ursula_mfa_") as td:
        corpus = Path(td) / "corpus"
        corpus.mkdir(parents=True, exist_ok=True)
        shutil.copy2(wav_path, corpus / wav_path.name)
        (corpus / f"{wav_path.stem}.lab").write_text(text.strip() + "\n", encoding="utf-8")
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [mfa_bin, "align", str(corpus), dictionary, acoustic_model, str(out_dir), "--clean"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise AlignmentError(f"mfa align failed (rc={proc.returncode}): {proc.stderr.strip()}")
    tg_path = out_dir / f"{wav_path.stem}.TextGrid"
    if not tg_path.is_file():
        raise AlignmentError(f"mfa align succeeded but produced no TextGrid at {tg_path}")
    return tg_path


# ---------------------------------------------------------------------------
# Real C1 Speaker Embedding Extractor (`URSSPK01` / `ursula_ecapa_tiny.bin`)
# ---------------------------------------------------------------------------
def validate_unit_norm_embedding(vec: Sequence[float], expected_dim: int = SPEAKER_EMB_DIM, tol: float = 1e-3) -> List[float]:
    """Validate finite, exact-dimension, unit-L2-norm speaker embedding."""
    if len(vec) != expected_dim:
        raise ValueError(f"Expected speaker embedding dim={expected_dim}, got {len(vec)}")
    out: List[float] = []
    sq = 0.0
    for x in vec:
        xf = float(x)
        if not math.isfinite(xf):
            raise ValueError("Non-finite value in speaker embedding")
        out.append(xf)
        sq += xf * xf
    norm = math.sqrt(sq)
    if abs(norm - 1.0) > tol:
        raise ValueError(f"Speaker embedding is not unit L2 norm: ||emb||_2 = {norm:.6f} (tol={tol})")
    return out


class C1SpeakerEmbedder:
    """Loads `ursula_ecapa_tiny.bin` (`URSSPK01`) and computes real unit-norm 256-d embeddings."""

    def __init__(
        self,
        speaker_bin: Union[str, Path],
        device: str = "auto",
        verify_sidecar: bool = False,
        expected_emb_dim: int = SPEAKER_EMB_DIM,
    ) -> None:
        self.speaker_bin = Path(speaker_bin)
        if not self.speaker_bin.is_file():
            raise FileNotFoundError(f"Speaker encoder binary (--speaker-bin) not found: {self.speaker_bin}")
        if self.speaker_bin.stat().st_size < 56:
            raise ValueError(f"Speaker encoder binary too small/corrupt: {self.speaker_bin}")

        trainer = _import_trainer()
        torch = _try_import_torch()
        if torch is None:
            raise RuntimeError("Real C1 speaker embedding extraction requires PyTorch installed")

        self.device = trainer.resolve_device(device)
        self.model = trainer.load_ursspk01_bin(
            self.speaker_bin,
            verify_sidecar=verify_sidecar,
            device=self.device,
        )
        self.model.eval()
        if int(self.model.n_mels) != N_MELS_SPEAKER:
            raise ValueError(
                f"Expected URSSPK01 n_mels={N_MELS_SPEAKER}, got {self.model.n_mels} in {self.speaker_bin}"
            )
        if int(self.model.emb_dim) != expected_emb_dim:
            raise ValueError(
                f"Expected URSSPK01 emb_dim={expected_emb_dim}, got {self.model.emb_dim} in {self.speaker_bin}"
            )
        self.expected_emb_dim = int(expected_emb_dim)
        self.mel_fn = trainer.MelSpectrogramTorch(
            n_mels=N_MELS_SPEAKER,
            sr=SAMPLE_RATE,
            hop_length=HOP_LENGTH,
        ).to(self.device)
        self._trainer = trainer
        self._torch = torch

    def embed_wav_48k(self, wav_48k: Any) -> List[float]:
        mel_80 = self.mel_fn.extract_np(wav_48k)  # [80, T]
        if mel_80.shape[1] < 4:
            raise ValueError(f"Audio too short for speaker embedding: {mel_80.shape[1]} mel frames")
        with self._torch.no_grad():
            mel_t = self._torch.from_numpy(mel_80).unsqueeze(0).to(self.device)
            emb_t = self.model(mel_t)  # [1, 256]
        emb_np = emb_t[0].detach().float().cpu().numpy().tolist()
        return validate_unit_norm_embedding(emb_np, expected_dim=self.expected_emb_dim)


# ---------------------------------------------------------------------------
# Pure-Stdlib-Compatible `.npz` Writer (uses numpy.savez when installed)
# ---------------------------------------------------------------------------
def _npy_v1_bytes(arr: Any, dtype_str: str, shape: Tuple[int, ...]) -> bytes:
    """Serialize a C-contiguous numeric array into standard NumPy `.npy` v1.0 bytes."""
    if dtype_str == "<i8":
        fmt = "q"
    elif dtype_str == "<f4":
        fmt = "f"
    else:
        raise ValueError(f"Unsupported npy dtype: {dtype_str}")

    if shape == ():
        raw = struct.pack(f"<{fmt}", arr)
    else:
        flat: List[Any] = []
        if len(shape) == 1:
            flat = list(arr)
        elif len(shape) == 2:
            for row in arr:
                flat.extend(row)
        else:
            raise ValueError(f"Unsupported npy ndim for shape={shape}")
        raw = struct.pack(f"<{len(flat)}{fmt}", *flat)

    header_dict = f"{{'descr': '{dtype_str}', 'fortran_order': False, 'shape': {repr(shape)}, }}"
    # Pad header so magic(6) + ver(2) + hlen(2) + len(header) is multiple of 64
    prefix_len = 10
    total_unpadded = prefix_len + len(header_dict.encode("latin-1")) + 1
    pad_len = (64 - (total_unpadded % 64)) % 64
    header_bytes = (header_dict + (" " * pad_len) + "\n").encode("latin-1")
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header_bytes)) + header_bytes + raw


def save_clip_npz(
    dst_path: Union[str, Path],
    frame_phoneme_ids: Sequence[int],
    frame_stress: Sequence[int],
    mel_128: Any,
    f0: Sequence[float],
    speaker_emb: Sequence[float],
    phoneme_ids: Sequence[int],
    word_stress: Sequence[int],
    phone_durations_s: Sequence[float],
    phone_durations_frames: Sequence[int],
) -> Path:
    """Atomically save the aligned per-clip `.npz` cache matching the C3 contract."""
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    T = len(frame_phoneme_ids)
    np = _try_import_numpy()
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.tmp.npz"
    try:
        if np is not None:
            mel_arr = np.asarray(mel_128, dtype=np.float32)
            if mel_arr.shape != (N_MELS_ACOUSTIC, T):
                raise ValueError(f"mel_128 shape {mel_arr.shape} != ({N_MELS_ACOUSTIC}, {T})")
            f0_arr = np.asarray(f0, dtype=np.float32)
            if f0_arr.shape != (T,):
                raise ValueError(f"f0 shape {f0_arr.shape} != ({T},)")
            spk_arr = np.asarray(speaker_emb, dtype=np.float32)
            if spk_arr.shape != (SPEAKER_EMB_DIM,):
                raise ValueError(f"speaker_emb shape {spk_arr.shape} != ({SPEAKER_EMB_DIM},)")
            np.savez(
                tmp,
                frame_phoneme_ids=np.asarray(frame_phoneme_ids, dtype=np.int64),
                frame_stress=np.asarray(frame_stress, dtype=np.int64),
                mel_128=mel_arr,
                f0=f0_arr,
                speaker_emb=spk_arr,
                n_mels=np.asarray(N_MELS_ACOUSTIC, dtype=np.int64),
                phoneme_ids=np.asarray(phoneme_ids, dtype=np.int64),
                word_stress=np.asarray(word_stress, dtype=np.int64),
                phone_durations_s=np.asarray(phone_durations_s, dtype=np.float32),
                phone_durations_frames=np.asarray(phone_durations_frames, dtype=np.int64),
                sample_rate=np.asarray(SAMPLE_RATE, dtype=np.int64),
                hop_length=np.asarray(HOP_LENGTH, dtype=np.int64),
            )
        else:
            # Pure-stdlib standards-compliant .npz archive (readable by numpy.load!)
            if len(mel_128) != N_MELS_ACOUSTIC or any(len(r) != T for r in mel_128):
                raise ValueError(f"mel_128 shape mismatch for ({N_MELS_ACOUSTIC}, {T})")
            if len(f0) != T:
                raise ValueError(f"f0 length {len(f0)} != {T}")
            if len(speaker_emb) != SPEAKER_EMB_DIM:
                raise ValueError(f"speaker_emb length {len(speaker_emb)} != {SPEAKER_EMB_DIM}")
            with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr("frame_phoneme_ids.npy", _npy_v1_bytes(frame_phoneme_ids, "<i8", (T,)))
                zf.writestr("frame_stress.npy", _npy_v1_bytes(frame_stress, "<i8", (T,)))
                zf.writestr("mel_128.npy", _npy_v1_bytes(mel_128, "<f4", (N_MELS_ACOUSTIC, T)))
                zf.writestr("f0.npy", _npy_v1_bytes(f0, "<f4", (T,)))
                zf.writestr("speaker_emb.npy", _npy_v1_bytes(speaker_emb, "<f4", (SPEAKER_EMB_DIM,)))
                zf.writestr("n_mels.npy", _npy_v1_bytes(N_MELS_ACOUSTIC, "<i8", ()))
                zf.writestr("phoneme_ids.npy", _npy_v1_bytes(phoneme_ids, "<i8", (len(phoneme_ids),)))
                zf.writestr("word_stress.npy", _npy_v1_bytes(word_stress, "<i8", (len(word_stress),)))
                zf.writestr("phone_durations_s.npy", _npy_v1_bytes(phone_durations_s, "<f4", (len(phone_durations_s),)))
                zf.writestr("phone_durations_frames.npy", _npy_v1_bytes(phone_durations_frames, "<i8", (len(phone_durations_frames),)))
                zf.writestr("sample_rate.npy", _npy_v1_bytes(SAMPLE_RATE, "<i8", ()))
                zf.writestr("hop_length.npy", _npy_v1_bytes(HOP_LENGTH, "<i8", ()))
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dst


# ---------------------------------------------------------------------------
# Manifest I/O & Main Corpus Processing Pipeline
# ---------------------------------------------------------------------------
def _load_manifest_records(manifest_path: Path) -> List[Dict[str, Any]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Input manifest not found: {manifest_path}")
    if manifest_path.suffix.lower() == ".jsonl":
        records: List[Dict[str, Any]] = []
        for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                records.append(obj)
        return records
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(doc, list):
        return [x for x in doc if isinstance(x, dict)]
    if isinstance(doc, dict):
        out: List[Dict[str, Any]] = []
        for key in ("records", "train", "val", "test_heldout_speaker", "test_heldout_sentence"):
            vals = doc.get(key)
            if isinstance(vals, list):
                out.extend(x for x in vals if isinstance(x, dict))
        return out
    raise ValueError(f"Unsupported manifest structure in {manifest_path}")


def _resolve_wav_path(rec: Dict[str, Any], manifest_dir: Path) -> Path:
    raw = rec.get("path") or rec.get("wav_path") or rec.get("wav_relpath") or ""
    if not raw:
        raise ValueError(f"Manifest record missing wav path: uid={rec.get('uid')!r}")
    p = Path(str(raw))
    if not p.is_absolute():
        p = (manifest_dir / p).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"WAV file not found: {p}")
    return p


def _clip_uid(rec: Dict[str, Any], wav_path: Path, idx: int) -> str:
    uid = str(rec.get("uid") or "").strip()
    if not uid:
        h = hashlib.sha256(str(wav_path).encode("utf-8")).hexdigest()[:8]
        uid = f"{wav_path.stem}_{idx:05d}_{h}"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", uid)


def _default_extract_48k_features(
    wav_path: Path,
    device: str = "auto",
    mel_fn: Optional[Any] = None,
    resolved_device: Optional[Any] = None,
) -> Tuple[Any, int, Any, Any]:
    """Load WAV, resample to 48 kHz, extract `(wav_48k, orig_sr, mel_128[128,T], f0[T])`."""
    trainer = _import_trainer()
    wav, orig_sr = trainer.read_wav_mono_f32(wav_path)
    wav_48k = trainer.resample_to_48k_np(wav, orig_sr, SAMPLE_RATE) if orig_sr != SAMPLE_RATE else wav
    dev = resolved_device if resolved_device is not None else trainer.resolve_device(device)
    if mel_fn is None:
        mel_fn = trainer.MelSpectrogramTorch(n_mels=N_MELS_ACOUSTIC, sr=SAMPLE_RATE, hop_length=HOP_LENGTH).to(dev)
    mel_128 = mel_fn.extract_np(wav_48k)
    if hasattr(trainer, "extract_f0_yin_torch"):
        f0 = trainer.extract_f0_yin_torch(wav_48k, sr=SAMPLE_RATE, hop=HOP_LENGTH, device=dev)
    else:
        f0 = trainer.extract_f0_yin_fast(wav_48k, sr=SAMPLE_RATE, hop=HOP_LENGTH)
    T = min(int(mel_128.shape[1]), int(len(f0)))
    if T <= 0:
        raise AlignmentError(f"Audio produced zero 48 kHz mel/f0 frames: {wav_path}")
    return wav_48k, int(orig_sr), mel_128[:, :T], f0[:T]


def _atomic_write_jsonl(dst: Path, records: Sequence[Dict[str, Any]]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.tmp"
    try:
        with tmp.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def align_and_embed_corpus(
    in_manifest: Union[str, Path],
    out_manifest: Union[str, Path],
    cache_dir: Union[str, Path],
    aligner: str = "torchaudio_ctc",
    speaker_bin: Optional[Union[str, Path]] = None,
    textgrid_dir: Optional[Union[str, Path]] = None,
    tier_name: Optional[str] = None,
    device: str = "auto",
    verify_speaker_sidecar: bool = False,
    skip_failed: bool = False,
    max_clips: int = 0,
    # Dependency-injection hooks for clean unit testing
    feature_extractor: Optional[Callable[[Path], Tuple[Any, int, Any, Any]]] = None,
    speaker_embedder: Optional[Any] = None,
    ctc_aligner: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run real forced alignment + C1 speaker embedding across a manifest corpus."""
    if aligner not in ("mfa", "mms_fa", "torchaudio_ctc", "textgrid", "sphinx"):
        raise ValueError(f"Unsupported --aligner {aligner!r}")

    in_path = Path(in_manifest)
    out_path = Path(out_manifest)
    c_dir = Path(cache_dir)
    c_dir.mkdir(parents=True, exist_ok=True)
    tg_root = Path(textgrid_dir) if textgrid_dir else None

    records = _load_manifest_records(in_path)
    if max_clips > 0:
        records = records[:max_clips]
    if not records:
        raise ValueError(f"Input manifest contains zero records: {in_path}")

    # Validate & instantiate speaker embedder upfront (never silently skip or hash-fallback!)
    embedder = speaker_embedder
    if embedder is None:
        if speaker_bin is None or not str(speaker_bin).strip():
            raise ValueError("--speaker-bin <ursula_ecapa_tiny.bin> is required for real C1 speaker embeddings")
        embedder = C1SpeakerEmbedder(
            speaker_bin=speaker_bin,
            device=device,
            verify_sidecar=verify_speaker_sidecar,
        )

    if feature_extractor is not None:
        feat_fn = feature_extractor
    else:
        trainer = _import_trainer()
        _dev = trainer.resolve_device(device)
        _mel_fn = trainer.MelSpectrogramTorch(n_mels=N_MELS_ACOUSTIC, sr=SAMPLE_RATE, hop_length=HOP_LENGTH).to(_dev)
        feat_fn = lambda p: _default_extract_48k_features(p, device=device, mel_fn=_mel_fn, resolved_device=_dev)

    active_ctc = ctc_aligner
    if aligner in ("mms_fa", "torchaudio_ctc") and active_ctc is None:
        active_ctc = TorchaudioCTCAligner(backend=aligner, device=device)
    if aligner == "sphinx" and active_ctc is None:
        active_ctc = SphinxPhoneAligner()

    aligned_records: List[Dict[str, Any]] = []
    failed: List[Dict[str, str]] = []

    for idx, rec in enumerate(records):
        uid = ""
        try:
            wav_path = _resolve_wav_path(rec, in_path.parent)
            uid = _clip_uid(rec, wav_path, idx)
            text = str(rec.get("text") or "").strip()

            wav_48k, orig_sr, mel_128, f0 = feat_fn(wav_path)
            T = len(f0)
            if T <= 0:
                raise AlignmentError(f"Zero frames extracted for {wav_path}")

            # 1. Real Forced Alignment
            if aligner in ("textgrid", "mfa"):
                tg_path = _find_textgrid_for_record(rec, wav_path, tg_root)
                if tg_path is None:
                    if aligner == "mfa":
                        tg_out = c_dir / "mfa_textgrids" / uid
                        tg_path = run_mfa_single_clip(wav_path, text, tg_out)
                    else:
                        raise FileNotFoundError(
                            f"No TextGrid found for {wav_path} (uid={uid!r}, textgrid_dir={tg_root})"
                        )
                intervals = parse_textgrid_file(tg_path, tier_name=tier_name)
                alignment_source = "mfa_textgrid"
            else:
                if not text:
                    raise AlignmentError(f"Empty transcript for CTC alignment: uid={uid!r}")
                assert active_ctc is not None
                intervals = active_ctc.align(wav_48k, text)
                alignment_source = "torchaudio_ctc"

            fa = build_frame_alignment(
                intervals=intervals,
                alignment_source=alignment_source,
                target_frames=T,
                sr=SAMPLE_RATE,
                hop_length=HOP_LENGTH,
            )

            # 2. Real C1 Speaker Embedding (strictly unit L2 norm; no hash fallback)
            spk_emb_raw = embedder.embed_wav_48k(wav_48k)
            spk_emb = validate_unit_norm_embedding(spk_emb_raw, expected_dim=SPEAKER_EMB_DIM)

            # 3. Save per-clip `.npz` cache
            npz_path = c_dir / f"{uid}.npz"
            save_clip_npz(
                dst_path=npz_path,
                frame_phoneme_ids=fa.frame_phoneme_ids,
                frame_stress=fa.frame_stress,
                mel_128=mel_128,
                f0=f0,
                speaker_emb=spk_emb,
                phoneme_ids=fa.phoneme_ids,
                word_stress=fa.word_stress,
                phone_durations_s=fa.phone_durations_s,
                phone_durations_frames=fa.phone_durations_frames,
            )

            # 4. Build aligned output record preserving required metadata
            out_rec = dict(rec)
            out_rec["uid"] = uid
            out_rec["path"] = str(wav_path)
            out_rec["wav_path"] = str(wav_path)
            for key in _PRESERVED_MANIFEST_KEYS:
                if key == "native_sr_hz":
                    val = rec.get("native_sr_hz")
                    out_rec["native_sr_hz"] = int(val) if (val is not None and int(val) > 0) else int(orig_sr)
                elif key in rec:
                    out_rec[key] = rec[key]
                elif key == "text":
                    out_rec["text"] = text
            out_rec.update(
                {
                    "phones": fa.phones,
                    "phoneme_ids": fa.phoneme_ids,
                    "word_stress": fa.word_stress,
                    "phone_durations_s": fa.phone_durations_s,
                    "phone_durations_frames": fa.phone_durations_frames,
                    "n_frames": fa.n_frames,
                    "sample_rate": SAMPLE_RATE,
                    "hop_length": HOP_LENGTH,
                    "n_mels": N_MELS_ACOUSTIC,
                    "phones_per_sec": fa.phones_per_sec,
                    "phones_per_sec_active": fa.phones_per_sec_active,
                    "phones_per_sec_span": fa.phones_per_sec_span,
                    "rate_metric_basis": fa.rate_metric_basis,
                    "speaking_rate_class": fa.speaking_rate_class,
                    "frame_phoneme_ids_path": str(npz_path),
                    "speaker_emb": spk_emb,
                    "alignment_source": fa.alignment_source,
                }
            )
            aligned_records.append(out_rec)
        except Exception as exc:
            if not skip_failed:
                raise
            failed.append({"index": str(idx), "uid": uid or str(rec.get("uid") or ""), "error": str(exc)})

    _atomic_write_jsonl(out_path, aligned_records)

    pps_values = [float(r["phones_per_sec"]) for r in aligned_records]
    pps_active_values = [float(r.get("phones_per_sec_active", r["phones_per_sec"])) for r in aligned_records]
    pps_span_values = [float(r.get("phones_per_sec_span", r["phones_per_sec"])) for r in aligned_records]
    rate_basis = (
        str(aligned_records[0].get("rate_metric_basis") or "speech_only")
        if aligned_records
        else ("speech_span_ctc" if aligner in ("torchaudio_ctc", "mms_fa", "sphinx") else "speech_only")
    )
    rate_counts = {"slow": 0, "normal": 0, "fast": 0}
    for r in aligned_records:
        rc = str(r.get("speaking_rate_class") or "slow")
        rate_counts[rc] = rate_counts.get(rc, 0) + 1
    pps_mean = round(sum(pps_values) / float(len(pps_values)), 3) if pps_values else 0.0
    pps_active_mean = round(sum(pps_active_values) / float(len(pps_active_values)), 3) if pps_active_values else 0.0
    pps_span_mean = round(sum(pps_span_values) / float(len(pps_span_values)), 3) if pps_span_values else 0.0
    pps_min = round(min(pps_values), 3) if pps_values else 0.0
    pps_max = round(max(pps_values), 3) if pps_values else 0.0

    summary = {
        "in_manifest": str(in_path),
        "out_manifest": str(out_path),
        "cache_dir": str(c_dir),
        "aligner": aligner,
        "aligned_count": len(aligned_records),
        "failed_count": len(failed),
        "phones_per_sec": pps_mean,
        "phones_per_sec_mean": pps_mean,
        "phones_per_sec_active_mean": pps_active_mean,
        "phones_per_sec_span_mean": pps_span_mean,
        "rate_metric_basis": rate_basis,
        "phones_per_sec_min": pps_min,
        "phones_per_sec_max": pps_max,
        "speaking_rate_class": classify_speaking_rate(pps_mean),
        "speaking_rate_counts": rate_counts,
        "failed": failed,
    }
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Real Forced Aligner (MFA TextGrid / GPU CTC) + C1 Speaker Embedding Precomputer"
    )
    p.add_argument("--in-manifest", required=True, type=str, help="Input JSONL/JSON speech manifest")
    p.add_argument("--out-manifest", required=True, type=str, help="Output aligned JSONL manifest path")
    p.add_argument("--cache-dir", required=True, type=str, help="Directory for per-clip aligned .npz files")
    p.add_argument(
        "--aligner",
        choices=["sphinx", "mfa", "mms_fa", "torchaudio_ctc", "textgrid"],
        default="torchaudio_ctc",
        help="Alignment backend (never fabricates loudness-weighted durations)",
    )
    p.add_argument("--textgrid-dir", type=str, default="", help="Directory of MFA .TextGrid files")
    p.add_argument("--tier-name", type=str, default="", help="Optional explicit TextGrid phone tier name")
    p.add_argument(
        "--speaker-bin",
        required=True,
        type=str,
        help="Path to trained URSSPK01 binary (e.g. ursula_ecapa_tiny.bin)",
    )
    p.add_argument("--verify-speaker-sidecar", action="store_true", help="Verify .sha256 sidecar of --speaker-bin")
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    p.add_argument("--skip-failed", action="store_true", help="Record failed clips in summary instead of aborting")
    p.add_argument("--max-clips", type=int, default=0, help="Optional cap on processed clips (0=all)")
    p.add_argument("--report-json", type=str, default="", help="Optional path to write JSON summary report")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = align_and_embed_corpus(
        in_manifest=args.in_manifest,
        out_manifest=args.out_manifest,
        cache_dir=args.cache_dir,
        aligner=args.aligner,
        speaker_bin=args.speaker_bin,
        textgrid_dir=args.textgrid_dir or None,
        tier_name=args.tier_name or None,
        device=args.device,
        verify_speaker_sidecar=bool(args.verify_speaker_sidecar),
        skip_failed=bool(args.skip_failed),
        max_clips=int(args.max_clips),
    )
    if args.report_json:
        rp = Path(args.report_json)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
