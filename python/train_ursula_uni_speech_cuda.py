#!/usr/bin/env python3
"""Ursula Unified Speech + Speaker Cloning PyTorch (CUDA / MPS / CPU) Training Suite.

Pure PyTorch + NumPy + Python stdlib (zero MLX, ONNX, SciPy, Librosa, or SoundFile deps).
Runs identically on Linux NVIDIA CUDA A100/H100 (with optional `--bf16`), Apple Silicon MPS,
and CPU, producing 100% byte-for-byte compatible Ursula self-verifying binary formats:

  1. `EcapaTinyTorch` (`URSSPK01`, `<8s4I` 24B header + 88 FP16 tensors + 32B SHA-256 footer)
     Default sizing (`n_mels=80, channels=256, mfa_dim=512, emb_dim=256, scale=4,
     dilations=[2,3,4], asp_hidden=128`) -> exact `3,269,176` bytes.
     Matches `train_ursula_uni_speech.py::EcapaTinyMLX` & `voice_dna.rs::Ursspk01ModelFile`.

  2. `VoxSpeechProsodyTorch` (`VOXSPK01`, `<8s10I` 48B header + `15 + 9 * n_blocks` mixed
     FP16/FP32 tensors + 32B SHA-256 footer)
     Default sizing (`vocab_size=42, n_stress=4, n_sentence_kinds=6, emotion_dim=8,
     speaker_dim=256, dim=256, hidden_dim=768, n_blocks=6, dw_kernel=7, n_mels=80,
     dilations=[1,2,4,1,2,4]`) -> exact `5,000,608` bytes.
     Strictly left-padded causal (`causal_leak == 0.0` across all 5 heads).
     Matches `train_ursula_uni_speech.py::VoxSpeechProsodyMLX` & `speech_prosody.rs::Voxspk01ModelFile`.

Supports BOTH per-WAV directories / JSONL manifests AND WebDataset `.tar` shard manifests
conforming to `docs/megawaves/ursula-voice-matrix-data-colab/SHARD_SCHEMA.json`.
Auto-excludes `*-fresh-*`, `*_fresh_*`, `._*`, and `studio/renders/`.

Examples:
  # Train speaker encoder (URSSPK01) on CUDA A100 with bf16
  python3 python/train_ursula_uni_speech_cuda.py \\
      --mode speaker --speech-dirs /data/expresso,/data/vctk \\
      --device cuda --bf16 --steps 4000 --batch-size 16 --lr-speaker 1e-3

  # Train speaker encoder from WebDataset shard manifest
  python3 python/train_ursula_uni_speech_cuda.py \\
      --mode speaker --shard-manifest /data/shards/manifest.json \\
      --cache-dir /tmp/ursula_cache --out-dir models/

  # Train causal speech prosody model (VOXSPK01, unified 128-mel, prosody-only by default;
  # acoustic 128-mel synthesis uses Flow matching in scripts/train_speech_flow_128_overfit.py)
  python3 python/train_ursula_uni_speech_cuda.py \\
      --mode speech --speech-manifest /data/npc_distill/manifest.jsonl \\
      --device auto --bf16 --n-mels 128 --steps 8000 --batch-size 16 --lr-speech 5e-4

  # Export deterministic tiny parity fixtures for Rust forward-pass verification
  python3 python/train_ursula_uni_speech_cuda.py --export-parity-fixture /tmp/ursula_fixtures
"""

from __future__ import annotations

import argparse
import atexit
from contextlib import nullcontext
import hashlib
import io
import json
import math
import os
import re
import struct
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import talk_lexicon  # noqa: E402  (needs data/cmudict.dict.gz beside it)

# ---------------------------------------------------------------------------
# Locked Ursula Unified Speech & Speaker Binary Contracts
# ---------------------------------------------------------------------------
URSSPK01_MAGIC = b"URSSPK01"
URSSPK01_HEADER_FMT = "<8s4I"
URSSPK01_HEADER_BYTES = struct.calcsize(URSSPK01_HEADER_FMT)  # 24 bytes

VOXSPK01_MAGIC = b"VOXSPK01"
VOXSPK01_HEADER_FMT = "<8s10I"
VOXSPK01_HEADER_BYTES = struct.calcsize(VOXSPK01_HEADER_FMT)  # 48 bytes

SHA256_FOOTER_BYTES = 32
DEFAULT_VOCAB_SIZE = 42          # Exact match to crates/ursula-engine/src/g2p.rs::PHONEMES
DEFAULT_N_STRESS = 4             # 0=none, 1=primary, 2=secondary, 3=emphatic
DEFAULT_N_SENTENCE_KINDS = 6     # statement, question, exclamation, whisper, command, narrative
DEFAULT_EMOTION_DIM = 8
DEFAULT_SPEAKER_DIM = 256
DEFAULT_SPEECH_MELS = 80
DEFAULT_UNIFIED_MELS = 128
ECAPA_SCALE = 4
ECAPA_DILATIONS = (2, 3, 4)
ECAPA_ASP_HIDDEN = 128
VOXSPK_DILATIONS = (1, 2, 4, 1, 2, 4)
LN_EPS = 1e-5

SAMPLE_RATE = 48000
HOP_LENGTH = 240
LOG_CLAMP_MIN = 1e-5

EXCLUDE_SUBSTRINGS = ("-fresh-", "_fresh_", "._", "studio/renders/")

# Standard ARPAbet 42-phoneme mapping matching g2p.rs fallback for string-only shard records
_ARPABET_TO_ID = {
    "AA": 0, "AE": 1, "AH": 2, "AO": 3, "AW": 4, "AY": 5, "B": 6, "CH": 7,
    "D": 8, "DH": 9, "EH": 10, "ER": 11, "EY": 12, "F": 13, "G": 14, "HH": 15,
    "IH": 16, "IY": 17, "JH": 18, "K": 19, "L": 20, "M": 21, "N": 22, "NG": 23,
    "OW": 24, "OY": 25, "P": 26, "R": 27, "S": 28, "SH": 29, "T": 30, "TH": 31,
    "UH": 32, "UW": 33, "V": 34, "W": 35, "Y": 36, "Z": 37, "ZH": 38,
    "SIL": 39, "SP": 40, "BR": 41,
}


_VOWEL_IDS = frozenset({0, 1, 2, 3, 4, 5, 10, 11, 12, 16, 17, 24, 25, 32, 33})
_SIL_ID = _ARPABET_TO_ID["SIL"]   # 39
_SP_ID = _ARPABET_TO_ID["SP"]     # 40
_BR_ID = _ARPABET_TO_ID["BR"]     # 41

# Nonverbal bracket/angle tags -> control token IDs (0..41)
_TAG_TO_CTRL_ID: Dict[str, int] = {
    "laugh": _BR_ID, "laughter": _BR_ID, "chuckle": _BR_ID, "giggle": _BR_ID,
    "sigh": _BR_ID, "breath": _BR_ID, "breathe": _BR_ID, "inhale": _BR_ID,
    "exhale": _BR_ID, "gasp": _BR_ID, "cough": _BR_ID, "pant": _BR_ID,
    "groan": _BR_ID, "sniff": _BR_ID, "throat_clear": _BR_ID, "throat-clear": _BR_ID,
    "hum": _BR_ID, "snort": _BR_ID, "yawn": _BR_ID, "sob": _BR_ID, "cry": _BR_ID,
    "whisper": _BR_ID, "sing": _BR_ID,
    "pause": _SIL_ID, "silence": _SIL_ID, "sil": _SIL_ID, "sp": _SP_ID,
}

# Unstressed English function words (vowels receive stress=0)
_UNSTRESSED_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "had", "has", "have", "he", "her", "him", "his", "if", "in", "into", "is",
    "it", "me", "my", "of", "on", "or", "our", "she", "so", "than", "that",
    "the", "their", "them", "they", "this", "to", "us", "was", "we", "were",
    "with", "you", "your",
})

# Compact zero-dep English conversational/RPG ARPAbet-42 lexicon
_MINI_EN_LEXICON: Dict[str, Tuple[str, ...]] = {
    "a": ("AH0",), "an": ("AE0", "N"), "and": ("AE0", "N", "D"), "are": ("AA0", "R"),
    "as": ("AE0", "Z"), "at": ("AE0", "T"), "be": ("B", "IY0"), "but": ("B", "AH0", "T"),
    "by": ("B", "AY0"), "can": ("K", "AE1", "N"), "come": ("K", "AH1", "M"),
    "could": ("K", "UH1", "D"), "dark": ("D", "AA1", "R", "K"), "day": ("D", "EY1"),
    "death": ("D", "EH1", "TH"), "do": ("D", "UW1"), "down": ("D", "AW1", "N"),
    "each": ("IY1", "CH"), "even": ("IY1", "V", "AH0", "N"), "fall": ("F", "AO1", "L"),
    "fear": ("F", "IH1", "R"), "feel": ("F", "IY1", "L"), "fire": ("F", "AY1", "ER0"),
    "first": ("F", "ER1", "S", "T"), "for": ("F", "AO0", "R"), "from": ("F", "R", "AH0", "M"),
    "give": ("G", "IH1", "V"), "go": ("G", "OW1"), "goes": ("G", "OW1", "Z"),
    "good": ("G", "UH1", "D"), "had": ("HH", "AE0", "D"), "has": ("HH", "AE0", "Z"),
    "hate": ("HH", "EY1", "T"), "have": ("HH", "AE0", "V"), "he": ("HH", "IY0"),
    "hear": ("HH", "IH1", "R"), "heart": ("HH", "AA1", "R", "T"), "hello": ("HH", "AH0", "L", "OW1"),
    "help": ("HH", "EH1", "L", "P"), "her": ("HH", "ER0"), "here": ("HH", "IH1", "R"),
    "hey": ("HH", "EY1"), "him": ("HH", "IH0", "M"), "his": ("HH", "IH0", "Z"),
    "how": ("HH", "AW1"), "i": ("AY1",), "if": ("IH0", "F"), "in": ("IH0", "N"),
    "into": ("IH0", "N", "T", "UW0"), "is": ("IH0", "Z"), "it": ("IH0", "T"),
    "just": ("JH", "AH1", "S", "T"), "keep": ("K", "IY1", "P"), "king": ("K", "IH1", "NG"),
    "know": ("N", "OW1"), "life": ("L", "AY1", "F"), "light": ("L", "AY1", "T"),
    "like": ("L", "AY1", "K"), "look": ("L", "UH1", "K"), "love": ("L", "AH1", "V"),
    "make": ("M", "EY1", "K"), "many": ("M", "EH1", "N", "IY0"), "me": ("M", "IY0"),
    "more": ("M", "AO1", "R"), "much": ("M", "AH1", "CH"), "my": ("M", "AY0"),
    "never": ("N", "EH1", "V", "ER0"), "night": ("N", "AY1", "T"), "no": ("N", "OW1"),
    "not": ("N", "AA1", "T"), "now": ("N", "AW1"), "of": ("AH0", "V"),
    "off": ("AO1", "F"), "oh": ("OW1",), "on": ("AA0", "N"), "one": ("W", "AH1", "N"),
    "only": ("OW1", "N", "L", "IY0"), "open": ("OW1", "P", "AH0", "N"), "or": ("AO0", "R"),
    "other": ("AH1", "DH", "ER0"), "our": ("AW0", "R"), "out": ("AW1", "T"),
    "over": ("OW1", "V", "ER0"), "pain": ("P", "EY1", "N"), "please": ("P", "L", "IY1", "Z"),
    "queen": ("K", "W", "IY1", "N"), "right": ("R", "AY1", "T"), "run": ("R", "AH1", "N"),
    "said": ("S", "EH1", "D"), "see": ("S", "IY1"), "she": ("SH", "IY0"),
    "so": ("S", "OW0"), "some": ("S", "AH1", "M"), "sorry": ("S", "AA1", "R", "IY0"),
    "speak": ("S", "P", "IY1", "K"), "stay": ("S", "T", "EY1"), "still": ("S", "T", "IH1", "L"),
    "stop": ("S", "T", "AA1", "P"), "take": ("T", "EY1", "K"), "tell": ("T", "EH1", "L"),
    "than": ("DH", "AE0", "N"), "thank": ("TH", "AE1", "NG", "K"),
    "thanks": ("TH", "AE1", "NG", "K", "S"), "that": ("DH", "AE0", "T"),
    "the": ("DH", "AH0"), "their": ("DH", "EH0", "R"), "them": ("DH", "EH0", "M"),
    "then": ("DH", "EH1", "N"), "there": ("DH", "EH1", "R"), "these": ("DH", "IY1", "Z"),
    "they": ("DH", "EY0"), "think": ("TH", "IH1", "NG", "K"), "this": ("DH", "IH0", "S"),
    "through": ("TH", "R", "UW1"), "time": ("T", "AY1", "M"), "to": ("T", "UW0"),
    "two": ("T", "UW1"), "under": ("AH1", "N", "D", "ER0"), "up": ("AH1", "P"),
    "us": ("AH0", "S"), "use": ("Y", "UW1", "Z"), "very": ("V", "EH1", "R", "IY0"),
    "voice": ("V", "OY1", "S"), "wait": ("W", "EY1", "T"), "walk": ("W", "AO1", "K"),
    "was": ("W", "AA0", "Z"), "watch": ("W", "AA1", "CH"), "way": ("W", "EY1"),
    "we": ("W", "IY0"), "well": ("W", "EH1", "L"), "were": ("W", "ER0"),
    "what": ("W", "AH1", "T"), "when": ("W", "EH1", "N"), "where": ("W", "EH1", "R"),
    "which": ("W", "IH1", "CH"), "who": ("HH", "UW1"), "why": ("W", "AY1"),
    "will": ("W", "IH1", "L"), "with": ("W", "IH0", "DH"), "word": ("W", "ER1", "D"),
    "world": ("W", "ER1", "L", "D"), "would": ("W", "UH1", "D"), "write": ("R", "AY1", "T"),
    "yes": ("Y", "EH1", "S"), "you": ("Y", "UW0"), "your": ("Y", "AO0", "R"),
    "zero": ("Z", "IH1", "R", "OW0"),
    "0": ("Z", "IH1", "R", "OW0"), "1": ("W", "AH1", "N"), "2": ("T", "UW1"),
    "3": ("TH", "R", "IY1"), "4": ("F", "AO1", "R"), "5": ("F", "AY1", "V"),
    "6": ("S", "IH1", "K", "S"), "7": ("S", "EH1", "V", "AH0", "N"),
    "8": ("EY1", "T"), "9": ("N", "AY1", "N"),
}

_TEXT_TOKEN_RE = re.compile(
    r"\[[^\]]{1,32}\]|<[^>]{1,32}>|[♪♫]+|\.{2,}|[.,!?;:—–-]|[A-Za-z']+|[0-9]"
)

# Canonical 8-D emotion vectors matching SHARD_SCHEMA.json enums
_EMOTION_TO_VEC: Dict[str, Tuple[float, ...]] = {
    "neutral":   (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "happy":     (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "amused":    (0.8, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0),
    "sad":       (0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "tired":     (0.0, 0.6, 0.0, 0.0, 0.0, 0.0, 0.4, 0.0),
    "sleepy":    (0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.8, 0.0),
    "angry":     (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "shout":     (0.0, 0.0, 0.8, 0.0, 0.4, 0.0, 0.0, 0.4),
    "fearful":   (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    "injured":   (0.0, 0.4, 0.2, 0.7, 0.0, 0.0, 0.0, 0.0),
    "surprised": (0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    "confused":  (0.0, 0.0, 0.0, 0.2, 0.6, 0.0, 0.0, 0.0),
    "disgusted": (0.0, 0.0, 0.2, 0.0, 0.0, 1.0, 0.0, 0.0),
    "bored":     (0.0, 0.3, 0.0, 0.0, 0.0, 0.3, 0.6, 0.0),
    "calm":      (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    "whisper":   (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 1.0),
    "drunk":     (0.3, 0.2, 0.0, 0.0, 0.2, 0.0, 0.5, 0.0),
}


def _word_to_arpabet_stress(word_raw: str) -> List[Tuple[int, int]]:
    """Deterministically convert an English word/digit to `(phoneme_id, stress)` pairs."""
    w = word_raw.lower().strip("'")
    if not w:
        return []
    # The small table keeps unstressed function words; everything else comes from the
    # full pronouncing dictionary. The letter rules below are only for made-up words.
    lex = _MINI_EN_LEXICON.get(w) or talk_lexicon.pronounce(w)
    if lex is not None:
        out: List[Tuple[int, int]] = []
        for sym in lex:
            stress = 0
            if sym and sym[-1] in ("0", "1", "2"):
                stress = int(sym[-1])
                sym = sym[:-1]
            pid = _ARPABET_TO_ID.get(sym, _SIL_ID)
            out.append((pid, stress if pid in _VOWEL_IDS else 0))
        return out

    # Rule-based grapheme -> ARPAbet42 fallback (handles any OOV word)
    w_clean = re.sub(r"[^a-z]", "", w)
    if not w_clean:
        return []
    syms: List[str] = []
    i = 0
    n = len(w_clean)
    while i < n:
        rem = w_clean[i:]
        if rem.startswith("eigh"):
            syms.append("EY"); i += 4; continue
        if rem.startswith("ough"):
            syms.append("OW"); i += 4; continue
        if rem.startswith("tion"):
            syms.extend(["SH", "AH", "N"]); i += 4; continue
        if rem.startswith("sion"):
            syms.extend(["ZH", "AH", "N"]); i += 4; continue
        if rem.startswith("tch"):
            syms.append("CH"); i += 3; continue
        if rem.startswith("dge"):
            syms.append("JH"); i += 3; continue
        if rem.startswith("igh"):
            syms.append("AY"); i += 3; continue
        if rem.startswith("ing") and i + 3 == n:
            syms.extend(["IH", "NG"]); i += 3; continue
        if rem.startswith("air"):
            syms.extend(["EH", "R"]); i += 3; continue
        if rem.startswith("ear"):
            syms.extend(["IH", "R"]); i += 3; continue
        if rem.startswith("are") and i + 3 == n:
            syms.extend(["EH", "R"]); i += 3; continue

        if i + 1 < n:
            dg = w_clean[i : i + 2]
            if dg == "th":
                syms.append("DH" if (i == 0 and w_clean in _UNSTRESSED_WORDS) else "TH"); i += 2; continue
            if dg == "sh":
                syms.append("SH"); i += 2; continue
            if dg == "ch":
                syms.append("CH"); i += 2; continue
            if dg == "ph":
                syms.append("F"); i += 2; continue
            if dg == "ng":
                syms.append("NG"); i += 2; continue
            if dg == "nk":
                syms.extend(["NG", "K"]); i += 2; continue
            if dg == "wh":
                syms.append("W"); i += 2; continue
            if dg == "qu":
                syms.extend(["K", "W"]); i += 2; continue
            if dg == "ck":
                syms.append("K"); i += 2; continue
            if dg == "kn" and i == 0:
                syms.append("N"); i += 2; continue
            if dg == "wr" and i == 0:
                syms.append("R"); i += 2; continue
            if dg in ("ee", "ea"):
                syms.append("IY"); i += 2; continue
            if dg == "oo":
                syms.append("UW"); i += 2; continue
            if dg == "ou":
                syms.append("AW"); i += 2; continue
            if dg == "ow":
                syms.append("OW"); i += 2; continue
            if dg in ("oi", "oy"):
                syms.append("OY"); i += 2; continue
            if dg in ("ai", "ay"):
                syms.append("EY"); i += 2; continue
            if dg in ("au", "aw"):
                syms.append("AO"); i += 2; continue
            if dg in ("er", "ir", "ur"):
                syms.append("ER"); i += 2; continue
            if dg == "ar":
                syms.extend(["AA", "R"]); i += 2; continue
            if dg == "or":
                syms.extend(["AO", "R"]); i += 2; continue
            if dg == "ie":
                syms.append("IY"); i += 2; continue
            if dg == "ei":
                syms.append("EY"); i += 2; continue

        ch = w_clean[i]
        nxt = w_clean[i + 1] if i + 1 < n else ""
        if ch == "a":
            syms.append("AE")
        elif ch == "b":
            syms.append("B")
        elif ch == "c":
            syms.append("S" if nxt in ("e", "i", "y") else "K")
        elif ch == "d":
            syms.append("D")
        elif ch == "e":
            # Drop silent terminal 'e' on multi-syllable/VCe words
            if i == n - 1 and n > 2 and w_clean[i - 1] not in "aeiouy":
                pass
            else:
                syms.append("EH")
        elif ch == "f":
            syms.append("F")
        elif ch == "g":
            syms.append("JH" if nxt in ("e", "i", "y") else "G")
        elif ch == "h":
            syms.append("HH")
        elif ch == "i":
            syms.append("IH")
        elif ch == "j":
            syms.append("JH")
        elif ch == "k":
            syms.append("K")
        elif ch == "l":
            syms.append("L")
        elif ch == "m":
            syms.append("M")
        elif ch == "n":
            syms.append("N")
        elif ch == "o":
            syms.append("OW" if i == n - 1 else "AA")
        elif ch == "p":
            syms.append("P")
        elif ch == "q":
            syms.append("K")
        elif ch == "r":
            syms.append("R")
        elif ch == "s":
            syms.append("S")
        elif ch == "t":
            syms.append("T")
        elif ch == "u":
            syms.append("AH")
        elif ch == "v":
            syms.append("V")
        elif ch == "w":
            syms.append("W")
        elif ch == "x":
            syms.extend(["K", "S"])
        elif ch == "y":
            if i == n - 1:
                syms.append("IY" if n > 2 else "AY")
            else:
                syms.append("Y")
        elif ch == "z":
            syms.append("Z")
        i += 1

    # Collapse repeated adjacent consonants and assign heuristic stress
    ids: List[int] = []
    for sym in syms:
        pid = _ARPABET_TO_ID.get(sym, _SIL_ID)
        if ids and ids[-1] == pid and pid not in _VOWEL_IDS:
            continue
        ids.append(pid)

    is_func = w_clean in _UNSTRESSED_WORDS
    vowel_idx = 0
    out = []
    for pid in ids:
        if pid in _VOWEL_IDS:
            if is_func:
                st = 0
            elif vowel_idx == 0:
                st = 1
            elif vowel_idx % 2 == 0:
                st = 2
            else:
                st = 0
            vowel_idx += 1
            out.append((pid, st))
        else:
            out.append((pid, 0))
    return out


def text_to_phonemes_and_stress(text: str) -> Tuple[np.ndarray, np.ndarray]:
    """Convert English text (with inline tags like `[sigh]`, `[laugh]`, `♪`) to `(ids, stress)`."""
    if not text:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    ph_ids: List[int] = []
    st_ids: List[int] = []
    for tok in _TEXT_TOKEN_RE.findall(str(text)):
        if (tok.startswith("[") and tok.endswith("]")) or (tok.startswith("<") and tok.endswith(">")):
            tag_name = tok[1:-1].strip().lower().replace(" ", "_")
            ctrl = _TAG_TO_CTRL_ID.get(tag_name)
            if ctrl is not None:
                ph_ids.append(ctrl)
                st_ids.append(0)
            else:
                # Unknown tag: fall back to breath control token if expressive-looking
                ph_ids.append(_BR_ID)
                st_ids.append(0)
        elif tok[0] in ("♪", "♫"):
            ph_ids.append(_SP_ID)
            st_ids.append(0)
        elif tok.startswith("..") or tok in (",", ";", ":", "—", "–", "-"):
            ph_ids.append(_SP_ID)
            st_ids.append(0)
        elif tok in (".", "!", "?"):
            ph_ids.append(_SIL_ID)
            st_ids.append(0)
        else:
            pairs = _word_to_arpabet_stress(tok)
            for pid, st in pairs:
                ph_ids.append(int(pid))
                st_ids.append(int(st))
    return (
        np.clip(np.asarray(ph_ids, dtype=np.int64), 0, DEFAULT_VOCAB_SIZE - 1),
        np.clip(np.asarray(st_ids, dtype=np.int64), 0, DEFAULT_N_STRESS - 1),
    )


def text_to_phoneme_ids(text: str) -> np.ndarray:
    """Zero-dep deterministic English text -> valid `0..41` ARPAbet/control phoneme IDs."""
    ph_ids, _ = text_to_phonemes_and_stress(text)
    return ph_ids


def _emotion_to_vec(
    emotion: str = "",
    nonverbal_tags: Optional[Sequence[str]] = None,
    dim: int = DEFAULT_EMOTION_DIM,
) -> np.ndarray:
    base = _EMOTION_TO_VEC.get(str(emotion or "").strip().lower(), _EMOTION_TO_VEC["neutral"])
    vec = np.zeros(dim, dtype=np.float32)
    n = min(dim, len(base))
    vec[:n] = np.asarray(base[:n], dtype=np.float32)
    if nonverbal_tags and dim >= 8:
        tags_l = {str(t).strip().lower() for t in nonverbal_tags}
        if tags_l & {"laugh", "chuckle", "giggle"}:
            vec[0] = max(vec[0], 0.5)
        if tags_l & {"sigh", "groan", "sob"}:
            vec[1] = max(vec[1], 0.4)
        if tags_l & {"gasp", "pant"}:
            vec[4] = max(vec[4], 0.4)
    return vec


def _infer_sentence_kind_id(ent: Dict[str, Any]) -> int:
    if "sentence_kind_id" in ent and ent["sentence_kind_id"] is not None:
        return int(np.clip(int(ent["sentence_kind_id"]), 0, DEFAULT_N_SENTENCE_KINDS - 1))
    emotion = str(ent.get("emotion") or "").strip().lower()
    tags = {str(t).strip().lower() for t in (ent.get("nonverbal_tags") or ())}
    text = str(ent.get("text") or "").strip()
    channel = str(ent.get("channel_tag") or "").strip().lower()
    if emotion == "whisper" or "whisper" in tags:
        return 3
    if text.endswith("?"):
        return 1
    if text.endswith("!") or emotion == "shout":
        return 2
    if emotion == "angry":
        return 4
    if channel in ("audiobook", "narrative", "librivox") or len(text) > 120:
        return 5
    return 0


def _speaker_id_to_fallback_emb(speaker_id: str, dim: int = DEFAULT_SPEAKER_DIM) -> np.ndarray:
    sid = str(speaker_id or "").strip()
    if not sid:
        return np.full(dim, 1.0 / math.sqrt(float(dim)), dtype=np.float32)
    seed_bytes = hashlib.sha256(sid.encode("utf-8")).digest()
    seed = int.from_bytes(seed_bytes[:8], "little")
    v = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-8)
# ---------------------------------------------------------------------------
def resolve_device(device_arg: str = "auto") -> torch.device:
    req = str(device_arg).strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda, but CUDA is not available.")
        return torch.device("cuda")
    if req == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("Requested --device mps, but MPS is not available.")
        return torch.device("mps")
    if req == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported --device {device_arg!r}; expected auto|cuda|mps|cpu")


def _cuda_supports_native_bf16() -> bool:
    """Return True only when CUDA hardware supports native (non-emulated) bf16.

    PyTorch >= 2.3 defaults ``including_emulation=True``, which returns True on
    Turing/T4 (sm_75) and selects emulated bf16 instead of native fp16 tensor cores.
    """
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def make_autocast_ctx(device: torch.device, use_bf16: bool, *, allow_fp16: bool = False):
    if not use_bf16:
        return nullcontext()
    if device.type == "cuda":
        if _cuda_supports_native_bf16():
            return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if allow_fp16:
            return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()
    if device.type == "cpu":
        return torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16)
    if device.type == "mps":
        try:
            with torch.amp.autocast(device_type="mps", dtype=torch.bfloat16):
                pass
            return torch.amp.autocast(device_type="mps", dtype=torch.bfloat16)
        except (TypeError, RuntimeError):
            return nullcontext()
    return nullcontext()


def make_grad_scaler(device: torch.device, use_bf16: bool):
    """Return an enabled CUDA GradScaler only for fp16 fallback (non-bf16 CUDA such as T4)."""
    if use_bf16 and device.type == "cuda" and not _cuda_supports_native_bf16():
        return torch.amp.GradScaler("cuda", enabled=True)
    return None


def compute_sha256_file(path: Union[str, Path], chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(dst: Path, text: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.tmp"
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def write_sha256_sidecar(path: Path) -> Tuple[Path, str]:
    digest = compute_sha256_file(path)
    sidecar = path.with_name(path.name + ".sha256")
    atomic_write_text(sidecar, f"{digest}  {path.name}\n")
    return sidecar, digest


def _atomic_write_bytes_with_footer(
    dst: Path, payload: bytes, write_sidecar: bool = True
) -> Dict[str, Any]:
    """Write `payload + sha256(payload)` atomically, plus optional `.sha256` sidecar."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    digest_bytes = hashlib.sha256(payload).digest()
    full_blob = payload + digest_bytes
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.tmp"
    try:
        with tmp.open("wb") as f:
            f.write(full_blob)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    meta: Dict[str, Any] = {
        "path": str(dst),
        "file_size_bytes": len(full_blob),
        "payload_bytes": len(payload),
        "payload_sha256": digest_bytes.hex(),
    }
    if write_sidecar:
        sidecar_path, file_sha = write_sha256_sidecar(dst)
        meta["sha256"] = file_sha
        meta["sha256_path"] = str(sidecar_path)
    return meta


def _verify_and_strip_sha256_footer(path: Union[str, Path], min_header_bytes: int) -> bytes:
    """Verify 32-byte trailing SHA-256 footer over `data[:-32]`."""
    p = Path(path)
    data = p.read_bytes()
    if len(data) < min_header_bytes + SHA256_FOOTER_BYTES:
        raise ValueError(f"Binary too short ({len(data)} bytes): {p}")
    payload = data[:-SHA256_FOOTER_BYTES]
    expected_digest = data[-SHA256_FOOTER_BYTES:]
    actual_digest = hashlib.sha256(payload).digest()
    if actual_digest != expected_digest:
        raise ValueError(
            f"SHA-256 footer mismatch in {p}: expected {expected_digest.hex()}, "
            f"got {actual_digest.hex()}"
        )
    return payload


def verify_sha256_sidecar(path: Union[str, Path]) -> bool:
    """Verify `<path>.sha256` sidecar if present; returns True on match."""
    p = Path(path)
    sidecar = p.with_name(p.name + ".sha256")
    if not sidecar.is_file():
        return False
    expected = sidecar.read_text(encoding="utf-8").strip().split()[0].lower()
    actual = compute_sha256_file(p).lower()
    if actual != expected:
        raise ValueError(f"SHA-256 sidecar mismatch for {p}: expected {expected}, got {actual}")
    return True


def count_trainable_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    """Numerically safe L2 normalization matching `_l2_normalize` in MLX trainer."""
    x_f32 = x.float()
    sq = torch.sum(x_f32 * x_f32, dim=dim, keepdim=True)
    out = x_f32 / torch.clamp(torch.sqrt(sq + eps), min=eps)
    return out.to(x.dtype)


# ---------------------------------------------------------------------------
# Pure Stdlib WAV I/O, HTK Slaney Log-Mel & Fast FFT-YIN F0 (Zero MLX/SciPy)
# ---------------------------------------------------------------------------
def read_wav_bytes_mono_f32(raw: bytes, source_label: str = "<bytes>") -> Tuple[np.ndarray, int]:
    """Decode PCM16/PCM24/PCM32/IEEE Float32 RIFF WAV bytes into mono float32 [-1, 1]."""
    if len(raw) < 44 or raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Not a valid RIFF WAVE stream: {source_label}")

    pos = 12
    audio_fmt = None
    n_channels = None
    sample_rate = None
    bits_per_sample = None
    data_bytes = None

    while pos + 8 <= len(raw):
        chunk_id = raw[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", raw, pos + 4)[0]
        chunk_start = pos + 8
        chunk_end = min(len(raw), chunk_start + chunk_size)
        if chunk_id == b"fmt " and chunk_size >= 16:
            audio_fmt, n_channels, sample_rate, _byte_rate, _block_align, bits_per_sample = (
                struct.unpack_from("<HHIIHH", raw, chunk_start)
            )
            if audio_fmt == 0xFFFE and chunk_size >= 40:
                audio_fmt = struct.unpack_from("<H", raw, chunk_start + 24)[0]
        elif chunk_id == b"data":
            data_bytes = raw[chunk_start:chunk_end]
        pos = chunk_start + chunk_size + (chunk_size & 1)

    if data_bytes is None or audio_fmt is None or n_channels is None or sample_rate is None:
        raise ValueError(f"Incomplete WAV chunks in {source_label}")

    if audio_fmt == 1 and bits_per_sample == 16:
        arr = np.frombuffer(data_bytes, dtype="<i2").astype(np.float32) / 32768.0
    elif audio_fmt == 1 and bits_per_sample == 24:
        b = np.frombuffer(data_bytes, dtype=np.uint8)
        n_samp = len(b) // 3
        b = b[: n_samp * 3].reshape(n_samp, 3)
        signed = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
        arr = signed.astype(np.float32) / 8388608.0
    elif audio_fmt == 1 and bits_per_sample == 32:
        arr = np.frombuffer(data_bytes, dtype="<i4").astype(np.float32) / 2147483648.0
    elif audio_fmt == 3 and bits_per_sample == 32:
        arr = np.frombuffer(data_bytes, dtype="<f4").astype(np.float32).copy()
    elif audio_fmt == 3 and bits_per_sample == 64:
        arr = np.frombuffer(data_bytes, dtype="<f8").astype(np.float32)
    else:
        raise ValueError(
            f"Unsupported WAV format={audio_fmt}, bits={bits_per_sample} in {source_label}"
        )

    if n_channels > 1:
        n_frames = len(arr) // n_channels
        arr = arr[: n_frames * n_channels].reshape(n_frames, n_channels).mean(axis=1)
    return np.ascontiguousarray(arr, dtype=np.float32), int(sample_rate)


def resample_to_48k_np(
    wav: np.ndarray,
    orig_sr: int,
    target_sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Resample mono float32 audio to `target_sr` (default 48 kHz).

    Uses `scipy.signal.resample_poly` when SciPy is installed and the rational ratio
    is compact; otherwise uses a pitch-preserving pure-NumPy linear interpolation fallback.
    """
    arr = np.ascontiguousarray(np.asarray(wav, dtype=np.float32).reshape(-1), dtype=np.float32)
    in_sr = int(orig_sr)
    out_sr = int(target_sr)
    if in_sr <= 0 or out_sr <= 0:
        raise ValueError(f"Sample rates must be positive, got orig_sr={orig_sr}, target_sr={target_sr}")
    if arr.size == 0 or in_sr == out_sr:
        return arr

    g = math.gcd(in_sr, out_sr)
    up = out_sr // g
    down = in_sr // g
    if up <= 1024 and down <= 1024:
        try:
            from scipy.signal import resample_poly  # type: ignore

            out = resample_poly(arr, up, down)
            return np.ascontiguousarray(out, dtype=np.float32)
        except ImportError:
            pass

    n_out = max(1, int(round(arr.size * (float(out_sr) / float(in_sr)))))
    if arr.size == 1:
        return np.full(n_out, float(arr[0]), dtype=np.float32)
    pos = np.clip(
        np.arange(n_out, dtype=np.float64) * (float(in_sr) / float(out_sr)),
        0.0,
        float(arr.size - 1),
    )
    out = np.interp(pos, np.arange(arr.size, dtype=np.float64), arr.astype(np.float64))
    return np.ascontiguousarray(out, dtype=np.float32)


def read_wav_mono_f32(path: Union[str, Path]) -> Tuple[np.ndarray, int]:
    p = Path(path)
    return read_wav_bytes_mono_f32(p.read_bytes(), source_label=str(p))


def write_wav_pcm16(path: Union[str, Path], wav: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    x = np.clip(np.asarray(wav, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm = np.round(x * 32767.0).astype("<i2").tobytes()
    hdr = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + len(pcm), b"WAVE",
        b"fmt ", 16, 1, 1, sr, sr * 2, 2, 16,
        b"data", len(pcm),
    )
    tmp = p.parent / f".{p.name}.{os.getpid()}.tmp"
    try:
        with tmp.open("wb") as f:
            f.write(hdr)
            f.write(pcm)
        os.replace(tmp, p)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _periodic_hann_np(n_fft: int) -> np.ndarray:
    n = np.arange(n_fft, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / float(n_fft))).astype(np.float32)


def _hz_to_mel_htk(f_hz: Union[np.ndarray, float]) -> Union[np.ndarray, float]:
    return 2595.0 * np.log10(1.0 + np.asarray(f_hz, dtype=np.float64) / 700.0)


def _mel_to_hz_htk(mel: Union[np.ndarray, float]) -> Union[np.ndarray, float]:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def _get_mel_spec_params(n_mels: int) -> Tuple[int, float, float]:
    if n_mels == 128:
        return 2048, 40.0, 20000.0
    if n_mels == 80:
        return 1024, 40.0, 18000.0
    return 2048, 40.0, 20000.0


def build_mel_filterbank_htk_slaney(
    sr: int = SAMPLE_RATE,
    n_fft: int = 1024,
    n_mels: int = 80,
    fmin: float = 40.0,
    fmax: float = 18000.0,
) -> np.ndarray:
    m_min = float(_hz_to_mel_htk(fmin))
    m_max = float(_hz_to_mel_htk(fmax))
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = _mel_to_hz_htk(m_pts)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(n_mels):
        f_left, f_center, f_right = f_pts[m], f_pts[m + 1], f_pts[m + 2]
        lower = (fft_freqs - f_left) / (f_center - f_left)
        upper = (f_right - fft_freqs) / (f_right - f_center)
        tri = np.maximum(0.0, np.minimum(lower, upper))
        enorm = 2.0 / (f_right - f_left)
        fb[m] = tri * enorm
    return fb.astype(np.float32)


class MelSpectrogramTorch(nn.Module):
    """Exact 48 kHz HTK Slaney Log-Mel Spectrogram matching `MelSpectrogramMLX`."""

    def __init__(
        self,
        n_mels: int = DEFAULT_SPEECH_MELS,
        sr: int = SAMPLE_RATE,
        n_fft: Optional[int] = None,
        hop_length: int = HOP_LENGTH,
        fmin: Optional[float] = None,
        fmax: Optional[float] = None,
    ) -> None:
        super().__init__()
        def_n_fft, def_fmin, def_fmax = _get_mel_spec_params(n_mels)
        self.sr = int(sr)
        self.n_mels = int(n_mels)
        self.n_fft = int(def_n_fft if n_fft is None else n_fft)
        self.hop_length = int(hop_length)
        self.fmin = float(def_fmin if fmin is None else fmin)
        self.fmax = float(def_fmax if fmax is None else fmax)
        self.stft_pad = (self.n_fft - self.hop_length) // 2

        fb_np = build_mel_filterbank_htk_slaney(
            sr=self.sr, n_fft=self.n_fft, n_mels=self.n_mels, fmin=self.fmin, fmax=self.fmax
        )
        self.register_buffer("mel_basis", torch.from_numpy(fb_np), persistent=False)
        self.register_buffer("window", torch.from_numpy(_periodic_hann_np(self.n_fft)), persistent=False)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        squeeze_b = False
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
            squeeze_b = True
        y_pad = F.pad(wav.float(), (self.stft_pad, self.stft_pad), mode="reflect")
        spec = torch.stft(
            y_pad,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=False,
            return_complex=True,
        )  # [B, n_bins, T]
        mag = torch.abs(spec)
        mel = torch.matmul(self.mel_basis, mag)  # [B, n_mels, T]
        log_mel = torch.log(torch.clamp(mel, min=LOG_CLAMP_MIN))
        return log_mel[0] if squeeze_b else log_mel

    def extract_np(self, wav_np: np.ndarray) -> np.ndarray:
        arr = np.asarray(wav_np, dtype=np.float32).reshape(-1)
        n_frames = len(arr) // self.hop_length
        if n_frames <= 0:
            return np.zeros((self.n_mels, 0), dtype=np.float32)
        arr = arr[: n_frames * self.hop_length]
        with torch.no_grad():
            t = torch.from_numpy(arr).to(self.mel_basis.device)
            out = self(t)
        return out[:, :n_frames].cpu().numpy().astype(np.float32)


def _clamp_f0_edge_slides(f0: np.ndarray, max_step_st: float = 1.0) -> np.ndarray:
    out = f0.copy()
    n = len(out)
    for t in range(1, n - 1):
        if out[t - 1] <= 40.0 and out[t] > 40.0 and out[t + 1] > 40.0:
            st = abs(12.0 * math.log2(max(out[t], 1e-3) / max(out[t + 1], 1e-3)))
            if st > max_step_st:
                out[t] = out[t + 1]
    for t in range(n - 2, 0, -1):
        if out[t + 1] <= 40.0 and out[t] > 40.0 and out[t - 1] > 40.0:
            st = abs(12.0 * math.log2(max(out[t], 1e-3) / max(out[t - 1], 1e-3)))
            if st > max_step_st:
                out[t] = out[t - 1]
    return out


def extract_f0_yin_fast(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    hop: int = HOP_LENGTH,
    win: int = 2048,
    fmin: float = 55.0,
    fmax: float = 1200.0,
    threshold: float = 0.15,
) -> np.ndarray:
    n_frames = len(wav) // hop
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float32)
    tau_min = max(2, int(sr / fmax))
    half_len = win // 2
    tau_max = min(half_len - 2, int(sr / fmin))
    b_len = half_len + tau_max + 2
    pad = b_len // 2
    x = np.pad(wav.astype(np.float32), (pad, pad), mode="constant")
    n_fft = 1 << int(math.ceil(math.log2(half_len + b_len)))
    taus = np.arange(0, tau_max + 2)
    f0_out = np.zeros(n_frames, dtype=np.float32)

    for t in range(n_frames):
        s0 = t * hop
        b = x[s0 : s0 + b_len]
        if len(b) < b_len:
            continue
        a = b[:half_len]
        e0 = float(np.dot(a, a))
        if e0 < 1e-5 * half_len:
            continue
        fa = np.fft.rfft(a, n=n_fft)
        fb = np.fft.rfft(b, n=n_fft)
        r_ab = np.fft.irfft(np.conj(fa) * fb, n=n_fft)[: tau_max + 2]
        csum = np.concatenate(([0.0], np.cumsum(b.astype(np.float64) ** 2)))
        e1 = csum[taus + half_len] - csum[taus]
        d = np.maximum(0.0, e0 + e1 - 2.0 * r_ab)
        d[0] = 0.0
        cmndf = np.ones_like(d)
        run_sum = np.cumsum(d[1:])
        cmndf[1:] = d[1:] * np.arange(1, len(d)) / np.maximum(run_sum, 1e-12)

        sub = cmndf[tau_min : tau_max + 1]
        hits = np.where(sub < threshold)[0]
        if len(hits) > 0:
            tau = int(hits[0]) + tau_min
            while tau + 1 <= tau_max and cmndf[tau + 1] < cmndf[tau]:
                tau += 1
        else:
            tau = int(np.argmin(sub)) + tau_min
            if cmndf[tau] > 0.42:
                continue

        if 1 <= tau < len(cmndf) - 1:
            y0, y1, y2 = float(cmndf[tau - 1]), float(cmndf[tau]), float(cmndf[tau + 1])
            den = y0 - 2.0 * y1 + y2
            tau_f = tau + 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else float(tau)
        else:
            tau_f = float(tau)
        hz = sr / max(tau_f, 1.0)
        if fmin <= hz <= fmax:
            f0_out[t] = float(hz)

    return _clamp_f0_edge_slides(f0_out)


def extract_f0_yin_torch(
    wav: Union[np.ndarray, torch.Tensor],
    sr: int = SAMPLE_RATE,
    hop: int = HOP_LENGTH,
    win: int = 2048,
    fmin: float = 55.0,
    fmax: float = 1200.0,
    threshold: float = 0.15,
    device: Optional[Union[str, torch.device]] = None,
    chunk_frames: int = 512,
) -> np.ndarray:
    """Batched PyTorch (CUDA/MPS/CPU) YIN matching `extract_f0_yin_fast` numerically."""
    n_samples = int(wav.shape[0]) if hasattr(wav, "shape") else len(wav)
    n_frames = n_samples // hop
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float32)

    dev = torch.device(device) if device is not None else (
        wav.device if isinstance(wav, torch.Tensor) else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    tau_min = max(2, int(sr / fmax))
    half_len = win // 2
    tau_max = min(half_len - 2, int(sr / fmin))
    b_len = half_len + tau_max + 2
    pad = b_len // 2
    n_fft = 1 << int(math.ceil(math.log2(half_len + b_len)))
    n_taus = tau_max + 2

    if isinstance(wav, torch.Tensor):
        x_raw = wav.detach().to(device=dev, dtype=torch.float32).reshape(-1)
    else:
        x_raw = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).to(device=dev)
    x = F.pad(x_raw, (pad, pad), mode="constant", value=0.0)
    frames = x.unfold(0, b_len, hop)
    if frames.shape[0] > n_frames:
        frames = frames[:n_frames]
    eff_frames = int(frames.shape[0])
    if eff_frames <= 0:
        return np.zeros(0, dtype=np.float32)

    # Keep cumsum/energy math in float64 on CUDA/CPU (float32 fallback on MPS, which lacks fp64).
    acc_dtype = torch.float32 if dev.type == "mps" else torch.float64
    lag_idx = torch.arange(1, n_taus, device=dev, dtype=acc_dtype)[None, :]
    tau_arange = torch.arange(0, n_taus, device=dev, dtype=torch.long)
    f0_out = torch.zeros(n_frames, device=dev, dtype=torch.float32)
    step = max(1, int(chunk_frames))

    with torch.no_grad():
        for s0 in range(0, eff_frames, step):
            e0_idx = min(eff_frames, s0 + step)
            b = frames[s0:e0_idx]
            a = b[:, :half_len]
            e0 = (a * a).sum(dim=-1)
            active = e0 >= (1e-5 * half_len)
            if not bool(active.any().item()):
                continue

            fa = torch.fft.rfft(a, n=n_fft, dim=-1)
            fb = torch.fft.rfft(b, n=n_fft, dim=-1)
            r_ab = torch.fft.irfft(torch.conj(fa) * fb, n=n_fft, dim=-1)[:, :n_taus]

            b_acc = b.to(acc_dtype)
            csum = torch.zeros((b.shape[0], b_len + 1), device=dev, dtype=acc_dtype)
            csum[:, 1:] = torch.cumsum(b_acc * b_acc, dim=-1)
            e1 = csum[:, tau_arange + half_len] - csum[:, tau_arange]
            d = torch.clamp(e0.to(acc_dtype)[:, None] + e1 - 2.0 * r_ab.to(acc_dtype), min=0.0)
            d[:, 0] = 0.0

            cmndf = torch.ones_like(d)
            d_tail = d[:, 1:]
            run_sum = torch.cumsum(d_tail, dim=-1)
            cmndf[:, 1:] = d_tail * lag_idx / torch.clamp(run_sum, min=1e-12)

            sub = cmndf[:, tau_min : tau_max + 1]
            # First local minimum below threshold matches the scalar walk identically.
            next_ge = torch.ones_like(sub, dtype=torch.bool)
            if sub.shape[1] > 1:
                next_ge[:, :-1] = sub[:, 1:] >= sub[:, :-1]
            is_dip = (sub < threshold) & next_ge
            has_dip = is_dip.any(dim=-1)
            dip_tau = is_dip.to(torch.int64).argmax(dim=-1) + tau_min

            min_tau = sub.argmin(dim=-1) + tau_min
            min_val = cmndf.gather(1, min_tau[:, None]).squeeze(1)
            voiced = active & (has_dip | (min_val <= 0.42))
            tau = torch.where(has_dip, dip_tau, min_tau)

            can_interp = (tau >= 1) & (tau < n_taus - 1)
            tau_safe = tau.clamp(1, n_taus - 2)
            y0 = cmndf.gather(1, (tau_safe - 1)[:, None]).squeeze(1)
            y1 = cmndf.gather(1, tau_safe[:, None]).squeeze(1)
            y2 = cmndf.gather(1, (tau_safe + 1)[:, None]).squeeze(1)
            den = y0 - 2.0 * y1 + y2
            tau_f = tau.to(acc_dtype)
            interp_ok = can_interp & (den.abs() > 1e-12)
            delta = torch.where(interp_ok, 0.5 * (y0 - y2) / torch.where(interp_ok, den, torch.ones_like(den)), torch.zeros_like(den))
            tau_f = tau_f + delta

            hz = float(sr) / torch.clamp(tau_f, min=1.0)
            valid = voiced & (hz >= fmin) & (hz <= fmax)
            f0_out[s0:e0_idx] = torch.where(valid, hz.to(torch.float32), torch.zeros_like(f0_out[s0:e0_idx]))

    return _clamp_f0_edge_slides(f0_out.detach().cpu().numpy().astype(np.float32, copy=False))


# ---------------------------------------------------------------------------
# Held-Out Fresh-Clip Guard, WAV Dirs, JSONL & WebDataset Shard Manifest Loader
# ---------------------------------------------------------------------------
def is_excluded_path(path: Union[str, Path]) -> bool:
    """Return True if path matches any locked exclusion substring."""
    s = str(path).replace("\\", "/").lower()
    return any(tok in s for tok in EXCLUDE_SUBSTRINGS)


def is_heldout_fresh_clip(path: Union[str, Path]) -> bool:
    """Return True if path is a held-out blind evaluation clip (`-fresh-` or `_fresh_`)."""
    return is_excluded_path(path)


def _encode_phonemes_and_stress(ent: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Encode phoneme IDs (0..41) and word stress (0..3) from explicit fields or text fallback."""
    explicit_st = ent.get("word_stress")
    if "phoneme_ids" in ent and ent["phoneme_ids"]:
        ph = np.clip(np.asarray(ent["phoneme_ids"], dtype=np.int64), 0, DEFAULT_VOCAB_SIZE - 1)
        if explicit_st is not None and len(explicit_st) > 0:
            st = np.clip(np.asarray(explicit_st, dtype=np.int64), 0, DEFAULT_N_STRESS - 1)
        else:
            st = np.zeros(len(ph), dtype=np.int64)
        return ph, st
    if "phonemes" in ent and ent["phonemes"]:
        ids: List[int] = []
        sts: List[int] = []
        for p in ent["phonemes"]:
            raw = str(p).strip().upper()
            st_val = 0
            if raw and raw[-1] in ("0", "1", "2"):
                st_val = int(raw[-1])
                raw = raw[:-1]
            pid = _ARPABET_TO_ID.get(raw, _SIL_ID)
            ids.append(pid)
            sts.append(st_val if pid in _VOWEL_IDS else 0)
        ph = np.asarray(ids, dtype=np.int64)
        if explicit_st is not None and len(explicit_st) > 0:
            st = np.clip(np.asarray(explicit_st, dtype=np.int64), 0, DEFAULT_N_STRESS - 1)
        else:
            st = np.asarray(sts, dtype=np.int64)
        return ph, st

    text = str(ent.get("text") or "").strip()
    tags = ent.get("nonverbal_tags") or []
    prefix_ph: List[int] = []
    prefix_st: List[int] = []
    text_low = text.lower()
    for t in tags:
        tl = str(t).strip().lower()
        if not tl:
            continue
        if f"[{tl}]" not in text_low and f"<{tl}>" not in text_low:
            prefix_ph.append(_TAG_TO_CTRL_ID.get(tl, _BR_ID))
            prefix_st.append(0)
    if text:
        t_ph, t_st = text_to_phonemes_and_stress(text)
        if prefix_ph:
            ph = np.concatenate([np.asarray(prefix_ph, dtype=np.int64), t_ph])
            st = np.concatenate([np.asarray(prefix_st, dtype=np.int64), t_st])
        else:
            ph, st = t_ph, t_st
        if explicit_st is not None and len(explicit_st) > 0:
            st = np.clip(np.asarray(explicit_st, dtype=np.int64), 0, DEFAULT_N_STRESS - 1)
        return ph, st
    if prefix_ph:
        return np.asarray(prefix_ph, dtype=np.int64), np.asarray(prefix_st, dtype=np.int64)
    return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)


def _encode_phonemes(ent: Dict[str, Any]) -> np.ndarray:
    ph, _ = _encode_phonemes_and_stress(ent)
    return ph


def scan_manifest_guard(manifest_path: Union[str, Path]) -> Dict[str, Any]:
    """Scan a JSON or JSONL manifest, excluding held-out/macOS/render artifacts."""
    p = Path(manifest_path)
    if not p.is_file():
        raise FileNotFoundError(f"Manifest not found: {p}")

    train: List[Dict[str, Any]] = []
    val: List[Dict[str, Any]] = []
    rejected_fresh: List[str] = []
    missing = 0

    def _handle_entry(ent: Dict[str, Any], default_split: str = "train") -> None:
        nonlocal missing
        wp = str(ent.get("path") or ent.get("wav_path") or ent.get("wav_relpath") or "")
        if not wp:
            return
        if is_excluded_path(wp):
            rejected_fresh.append(wp)
            return
        if "tar_path" not in ent and not Path(wp).is_file():
            missing += 1
        ent = dict(ent)
        ent.setdefault("_manifest_dir", str(p.parent))
        split = str(ent.get("split", default_split)).lower()
        if split in ("test_heldout", "test", "heldout"):
            rejected_fresh.append(wp)
            return
        if split == "val":
            val.append(ent)
        else:
            train.append(ent)

    if p.suffix.lower() == ".jsonl":
        for raw_line in p.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            _handle_entry(json.loads(line))
    else:
        doc = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(doc, list):
            for ent in doc:
                if isinstance(ent, dict):
                    _handle_entry(ent)
        elif isinstance(doc, dict):
            for ent in doc.get("train", []):
                _handle_entry(ent, "train")
            for ent in doc.get("val", []):
                _handle_entry(ent, "val")
            for ent in doc.get("records", []):
                _handle_entry(ent, "train")

    return {
        "train": train,
        "val": val,
        "rejected_fresh": rejected_fresh,
        "rejected_fresh_count": len(rejected_fresh),
        "missing_count": missing,
    }


def _scan_speaker_wav_dirs(wav_dirs: Sequence[Path]) -> Tuple[List[Tuple[Path, int]], Dict[str, int]]:
    """Discover `(wav_path, speaker_id)` pairs grouped by speaker folder, honoring exclusions."""
    spk_to_id: Dict[str, int] = {}
    items: List[Tuple[Path, int]] = []
    for root in wav_dirs:
        if not root.exists():
            continue
        for wav_p in sorted(root.rglob("*.wav")):
            if is_excluded_path(wav_p):
                continue
            rel_parent = wav_p.parent.relative_to(root) if wav_p.parent != root else Path(root.name)
            spk_key = str(rel_parent.parts[0]) if rel_parent.parts else root.name
            if spk_key not in spk_to_id:
                spk_to_id[spk_key] = len(spk_to_id)
            items.append((wav_p, spk_to_id[spk_key]))
    return items, spk_to_id


def _resolve_shard_tar_paths(manifest_path: Path) -> List[Path]:
    """Parse a `SHARD_SCHEMA.json`-style shard manifest referencing WebDataset `.tar` files."""
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = manifest_path.parent
    raw_entries: List[Any] = []
    if isinstance(doc, list):
        raw_entries = doc
    elif isinstance(doc, dict):
        if "shards" in doc and isinstance(doc["shards"], list):
            raw_entries = doc["shards"]
        elif "tars" in doc and isinstance(doc["tars"], list):
            raw_entries = doc["tars"]
        elif "files" in doc and isinstance(doc["files"], list):
            raw_entries = doc["files"]

    tar_paths: List[Path] = []
    for entry in raw_entries:
        if isinstance(entry, str):
            cand = entry
        elif isinstance(entry, dict):
            cand = str(entry.get("path") or entry.get("tar_path") or entry.get("file") or "")
        else:
            continue
        if not cand or is_excluded_path(cand):
            continue
        tp = Path(cand)
        if not tp.is_absolute():
            tp = (base / tp).resolve()
        if tp.is_file() and tp.suffix in (".tar", ".tgz"):
            tar_paths.append(tp)
    return sorted(dict.fromkeys(tar_paths))


def _is_shard_manifest_json(manifest_path: Union[str, Path]) -> bool:
    """Return True if `manifest_path` is a JSON shard manifest listing `.tar`/`.tgz` archives."""
    p = Path(manifest_path)
    if p.suffix.lower() != ".json" or not p.is_file():
        return False
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if isinstance(doc, dict) and any(k in doc and isinstance(doc[k], list) for k in ("shards", "tars", "files")):
        if not doc.get("train") and not doc.get("records"):
            return True
    return False


def _extract_speech_entries_from_tar_shards(
    tar_paths: Sequence[Path],
    cache_dir: Optional[Path] = None,
    max_clips: int = 0,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Index WebDataset `.tar` shards into speech manifest entries without buffering WAVs in RAM.

    If `cache_dir` is provided, extracted WAVs are cached to `cache_dir/speech_shard_wavs/`.
    Otherwise uncompressed `.tar` members are indexed by `(tar_path, tar_offset, tar_size)` for
    O(1) seek reads at batch time (`.tgz` members fall back to `tar_member`).
    """
    wav_cache = (cache_dir / "speech_shard_wavs") if cache_dir is not None else None
    if wav_cache is not None:
        wav_cache.mkdir(parents=True, exist_ok=True)

    entries: List[Dict[str, Any]] = []
    rejected = 0

    def _materialize_member(
        tp: Path,
        tf: tarfile.TarFile,
        wm: tarfile.TarInfo,
        is_gz: bool,
        uid: str,
    ) -> Dict[str, Any]:
        if wav_cache is not None:
            safe_uid = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{tp.stem}_{uid}")
            dst = wav_cache / f"{safe_uid}.wav"
            if not dst.is_file():
                wf = tf.extractfile(wm)
                if wf is None:
                    return {}
                tmp = dst.parent / f".{dst.name}.{os.getpid()}.tmp"
                try:
                    tmp.write_bytes(wf.read())
                    os.replace(tmp, dst)
                except Exception:
                    tmp.unlink(missing_ok=True)
                    raise
            return {"path": str(dst), "wav_path": str(dst)}
        if not is_gz:
            return {
                "tar_path": str(tp),
                "tar_offset": int(wm.offset_data),
                "tar_size": int(wm.size),
                "tar_member": wm.name,
            }
        return {"tar_path": str(tp), "tar_member": wm.name}

    for tp in tar_paths:
        if is_excluded_path(tp):
            rejected += 1
            continue
        is_gz = tp.name.endswith(".tgz")
        mode = "r:gz" if is_gz else "r:"
        with tarfile.open(tp, mode) as tf:
            wav_members: Dict[str, tarfile.TarInfo] = {}
            json_members: Dict[str, tarfile.TarInfo] = {}
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                if is_excluded_path(m.name):
                    rejected += 1
                    continue
                low = m.name.lower()
                if low.endswith(".wav"):
                    wav_members[m.name] = m
                    wav_members.setdefault(m.name[:-4], m)
                elif low.endswith(".json"):
                    json_members[m.name[:-5]] = m

            seen_wavs = set()
            for stem, jm in sorted(json_members.items()):
                jf = tf.extractfile(jm)
                if jf is None:
                    continue
                meta = json.loads(jf.read().decode("utf-8"))
                split = str(meta.get("split", "train")).lower()
                if split in ("test_heldout", "test", "heldout"):
                    rejected += 1
                    continue
                rel_wav = str(meta.get("wav_relpath") or "")
                wm = wav_members.get(rel_wav) or wav_members.get(stem)
                if wm is None or wm.name in seen_wavs:
                    continue
                if is_excluded_path(wm.name) or is_excluded_path(rel_wav):
                    rejected += 1
                    continue
                seen_wavs.add(wm.name)
                uid = str(meta.get("uid") or stem)
                loc = _materialize_member(tp, tf, wm, is_gz, uid)
                if not loc:
                    continue
                ent: Dict[str, Any] = {
                    "uid": uid,
                    "split": split,
                    "text": str(meta.get("text") or ""),
                    "emotion": str(meta.get("emotion") or "neutral"),
                    "nonverbal_tags": list(meta.get("nonverbal_tags") or []),
                    "speaker_id": str(meta.get("speaker_id") or meta.get("speaker") or tp.stem),
                    "channel_tag": str(meta.get("channel_tag") or meta.get("source_dataset") or ""),
                }
                for key in (
                    "phoneme_ids", "phonemes", "word_stress", "sentence_kind_id",
                    "emotion_vec", "speaker_emb", "speaker_emb_path", "duration_s", "sample_rate",
                    "frame_phoneme_ids_path", "frame_phoneme_ids", "frame_stress",
                    "frame_word_stress", "phone_durations_frames", "phone_durations_s",
                    "frame_durations_s", "frame_durations_frames", "phone_stress",
                ):
                    if key in meta and meta[key] is not None:
                        ent[key] = meta[key]
                ent.update(loc)
                entries.append(ent)
                if max_clips > 0 and len(entries) >= max_clips:
                    break

            if not json_members:
                for name, wm in sorted(wav_members.items()):
                    if not name.lower().endswith(".wav") or wm.name in seen_wavs:
                        continue
                    seen_wavs.add(wm.name)
                    parts = Path(wm.name).parts
                    spk_key = parts[0] if len(parts) > 1 else tp.stem
                    stem = wm.name[:-4]
                    loc = _materialize_member(tp, tf, wm, is_gz, stem)
                    if not loc:
                        continue
                    ent = {
                        "uid": stem,
                        "split": "train",
                        "text": "",
                        "emotion": "neutral",
                        "nonverbal_tags": [],
                        "speaker_id": spk_key,
                        "channel_tag": "",
                    }
                    ent.update(loc)
                    entries.append(ent)
                    if max_clips > 0 and len(entries) >= max_clips:
                        break
        if max_clips > 0 and len(entries) >= max_clips:
            break

    if not entries:
        raise RuntimeError(f"No valid speech WAVs indexed from shard tars: {list(tar_paths)}")
    if verbose:
        mode_lbl = f"cached in {wav_cache}" if wav_cache is not None else "seek-indexed"
        print(
            f"[speech-shards] Indexed {len(entries)} clips from {len(tar_paths)} tars "
            f"({mode_lbl}, rejected={rejected})",
            flush=True,
        )
    return entries


def _read_entry_wav_f32(ent: Dict[str, Any]) -> Optional[Tuple[np.ndarray, int]]:
    """Read mono float32 WAV and original sample rate from a disk path or indexed tar entry."""
    wp_raw = ent.get("path") or ent.get("wav_path") or ""
    if wp_raw:
        wp = Path(str(wp_raw))
        if wp.is_file():
            return read_wav_mono_f32(wp)
    tp_raw = ent.get("tar_path")
    if tp_raw:
        tp = Path(str(tp_raw))
        if not tp.is_file():
            return None
        if "tar_offset" in ent and "tar_size" in ent:
            with tp.open("rb") as f:
                f.seek(int(ent["tar_offset"]))
                raw = f.read(int(ent["tar_size"]))
            return read_wav_bytes_mono_f32(raw, source_label=f"{tp}:{ent.get('tar_member', '')}")
        member_name = str(ent.get("tar_member") or ent.get("wav_relpath") or "")
        if member_name:
            mode = "r:gz" if tp.name.endswith(".tgz") else "r:"
            with tarfile.open(tp, mode) as tf:
                wf = tf.extractfile(member_name)
                if wf is None:
                    return None
                return read_wav_bytes_mono_f32(wf.read(), source_label=f"{tp}:{member_name}")
    return None


def _load_records_from_tar_shards(
    tar_paths: Sequence[Path],
    n_mels: int = DEFAULT_SPEECH_MELS,
    min_frames: int = 16,
    max_clips: int = 0,
    verbose: bool = True,
    resample: bool = True,
) -> Dict[str, Any]:
    """Extract 48 kHz mono WAVs + `SHARD_SCHEMA.json` metadata directly from WebDataset `.tar`s."""
    mel_fn = MelSpectrogramTorch(n_mels=n_mels, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
    mel_chunks: List[np.ndarray] = []
    spk_to_id: Dict[str, int] = {}
    spk_ids: List[int] = []
    fr_off = [0]
    rejected = 0
    kept = 0

    for tp in tar_paths:
        if is_excluded_path(tp):
            rejected += 1
            continue
        mode = "r:gz" if tp.name.endswith(".tgz") else "r:"
        with tarfile.open(tp, mode) as tf:
            members = tf.getmembers()
            wav_members: Dict[str, tarfile.TarInfo] = {}
            json_members: Dict[str, tarfile.TarInfo] = {}
            for m in members:
                if not m.isfile():
                    continue
                if is_excluded_path(m.name):
                    rejected += 1
                    continue
                low = m.name.lower()
                if low.endswith(".wav"):
                    wav_members[m.name] = m
                    stem = m.name[: -4]
                    wav_members.setdefault(stem, m)
                elif low.endswith(".json"):
                    json_members[m.name[: -5]] = m

            seen_wavs = set()
            for stem, jm in sorted(json_members.items()):
                jf = tf.extractfile(jm)
                if jf is None:
                    continue
                meta = json.loads(jf.read().decode("utf-8"))
                split = str(meta.get("split", "train")).lower()
                if split in ("test_heldout", "test", "heldout"):
                    rejected += 1
                    continue
                rel_wav = str(meta.get("wav_relpath") or "")
                wm = wav_members.get(rel_wav) or wav_members.get(stem)
                if wm is None or wm.name in seen_wavs:
                    continue
                if is_excluded_path(wm.name) or is_excluded_path(rel_wav):
                    rejected += 1
                    continue
                seen_wavs.add(wm.name)
                wf = tf.extractfile(wm)
                if wf is None:
                    continue
                try:
                    wav, sr = read_wav_bytes_mono_f32(wf.read(), source_label=f"{tp}:{wm.name}")
                except ValueError:
                    continue
                if sr != SAMPLE_RATE:
                    if not resample:
                        continue
                    wav = resample_to_48k_np(wav, sr, SAMPLE_RATE)
                n_frames = len(wav) // HOP_LENGTH
                if n_frames < min_frames:
                    continue
                wav = wav[: n_frames * HOP_LENGTH]
                peak = float(np.max(np.abs(wav)))
                if peak > 0.999:
                    wav = wav * (0.99 / peak)
                mel = mel_fn.extract_np(wav)
                spk_key = str(meta.get("speaker_id") or meta.get("speaker") or tp.stem)
                if spk_key not in spk_to_id:
                    spk_to_id[spk_key] = len(spk_to_id)
                mel_chunks.append(mel.T)
                spk_ids.append(spk_to_id[spk_key])
                fr_off.append(fr_off[-1] + mel.shape[1])
                kept += 1
                if max_clips > 0 and kept >= max_clips:
                    break

            # Fallback for shards without per-clip JSON sidecars
            if not json_members:
                for name, wm in sorted(wav_members.items()):
                    if not name.lower().endswith(".wav") or wm.name in seen_wavs:
                        continue
                    seen_wavs.add(wm.name)
                    wf = tf.extractfile(wm)
                    if wf is None:
                        continue
                    try:
                        wav, sr = read_wav_bytes_mono_f32(wf.read(), source_label=f"{tp}:{wm.name}")
                    except ValueError:
                        continue
                    if sr != SAMPLE_RATE:
                        if not resample:
                            continue
                        wav = resample_to_48k_np(wav, sr, SAMPLE_RATE)
                    n_frames = len(wav) // HOP_LENGTH
                    if n_frames < min_frames:
                        continue
                    wav = wav[: n_frames * HOP_LENGTH]
                    peak = float(np.max(np.abs(wav)))
                    if peak > 0.999:
                        wav = wav * (0.99 / peak)
                    mel = mel_fn.extract_np(wav)
                    parts = Path(wm.name).parts
                    spk_key = parts[0] if len(parts) > 1 else tp.stem
                    if spk_key not in spk_to_id:
                        spk_to_id[spk_key] = len(spk_to_id)
                    mel_chunks.append(mel.T)
                    spk_ids.append(spk_to_id[spk_key])
                    fr_off.append(fr_off[-1] + mel.shape[1])
                    kept += 1
                    if max_clips > 0 and kept >= max_clips:
                        break
        if max_clips > 0 and kept >= max_clips:
            break

    if not mel_chunks:
        raise RuntimeError(f"No valid 48 kHz WAVs extracted from shard tars: {list(tar_paths)}")

    if verbose:
        print(
            f"[shards] Loaded {kept} clips across {len(spk_to_id)} speakers "
            f"from {len(tar_paths)} tars (rejected={rejected})",
            flush=True,
        )
    return {
        "mel_all": np.concatenate(mel_chunks, axis=0).astype(np.float32),
        "spk_ids": np.asarray(spk_ids, dtype=np.int64),
        "num_speakers": len(spk_to_id),
        "fr_offsets": np.asarray(fr_off, dtype=np.int64),
        "rejected_count": rejected,
    }


class _RawMemmapWriter:
    """Stream `[T_i, n_mels]` float32 chunks straight to disk without host-RAM `np.concatenate`."""

    def __init__(self, n_mels: int, backing_dir: Optional[Path] = None) -> None:
        self.n_mels = int(n_mels)
        self.total_frames = 0
        if backing_dir is not None:
            backing_dir.mkdir(parents=True, exist_ok=True)
        fd, path_str = tempfile.mkstemp(prefix="ursula_spk_mel_", suffix=".f32", dir=str(backing_dir) if backing_dir else None)
        self.path = Path(path_str)
        self._fp = os.fdopen(fd, "wb")
        self._closed = False
        atexit.register(self.cleanup)

    def append(self, mel_t: np.ndarray) -> int:
        arr = np.ascontiguousarray(mel_t, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.n_mels:
            raise ValueError(f"Expected [T, {self.n_mels}] mel chunk, got {arr.shape}")
        self._fp.write(arr.tobytes())
        self.total_frames += int(arr.shape[0])
        return int(arr.shape[0])

    def finish(self) -> np.memmap:
        if not self._closed:
            self._fp.flush()
            self._fp.close()
            self._closed = True
        if self.total_frames <= 0:
            raise RuntimeError("No frames written to speaker memmap")
        return np.memmap(self.path, dtype=np.float32, mode="r", shape=(self.total_frames, self.n_mels))

    def cleanup(self) -> None:
        if not self._closed:
            try:
                self._fp.close()
            except Exception:
                pass
            self._closed = True
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            pass


def _build_speaker_dataset_from_manifest(
    manifest_path: Path,
    n_mels: int = DEFAULT_SPEECH_MELS,
    min_frames: int = 16,
    min_clips: int = 2,
    cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Clips grouped by the person who speaks (`source_dataset` + `speaker_id`).

    Streams mel frames straight into a disk-backed `np.memmap` so large corpora
    never double host RAM in `np.concatenate`.
    """
    people: Dict[str, List[Dict[str, Any]]] = {}
    for ent in scan_manifest_guard(manifest_path)["train"]:
        who = str(ent.get("speaker_id") or ent.get("speaker") or "").strip()
        if who:
            people.setdefault(f"{ent.get('source_dataset') or ''}/{who}", []).append(ent)
    people = {k: v for k, v in people.items() if len(v) >= int(min_clips)}
    if len(people) < 2:
        raise RuntimeError(f"Need at least 2 people with {min_clips}+ clips in {manifest_path}, got {len(people)}")
    mel_fn = MelSpectrogramTorch(n_mels=n_mels, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
    writer = _RawMemmapWriter(n_mels=n_mels, backing_dir=cache_dir)
    ids: List[int] = []
    off = [0]
    try:
        for i, who in enumerate(sorted(people)):
            for ent in people[who]:
                loaded = _read_entry_wav_f32(ent)
                if loaded is None:
                    continue
                wav, sr = loaded
                if sr != SAMPLE_RATE:
                    wav = resample_to_48k_np(wav, sr, SAMPLE_RATE)
                mel = mel_fn.extract_np(wav)
                if mel.shape[1] < min_frames:
                    continue
                n_fr = writer.append(mel.T)
                ids.append(i)
                off.append(off[-1] + n_fr)
        if not ids:
            raise RuntimeError(f"No readable clips in {manifest_path}")
        mel_mmap = writer.finish()
    except Exception:
        writer.cleanup()
        raise
    return {
        "mel_all": mel_mmap,
        "spk_ids": np.asarray(ids, dtype=np.int64),
        "num_speakers": len(people),
        "fr_offsets": np.asarray(off, dtype=np.int64),
        "_mmap_path": str(writer.path),
    }


def _build_speaker_dataset_from_dirs(
    speech_dirs: Sequence[Path],
    n_mels: int = DEFAULT_SPEECH_MELS,
    cache_dir: Optional[Path] = None,
    min_frames: int = 16,
    resample: bool = True,
) -> Dict[str, Any]:
    """Load speech WAVs into disk-backed `np.memmap` with optional disk NPZ cache."""
    cache_file = None
    if cache_dir is not None:
        key_raw = (
            "|".join(sorted(str(d.resolve()) for d in speech_dirs))
            + f"|mels={n_mels}|rs={int(bool(resample))}"
        )
        key = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:12]
        cache_file = cache_dir / f"speaker_mel_{n_mels}_{key}.npz"
        if cache_file.is_file():
            with np.load(cache_file) as z:
                return {
                    "mel_all": z["mel_all"],
                    "spk_ids": z["spk_ids"],
                    "num_speakers": int(z["num_speakers"][0]),
                    "fr_offsets": z["fr_offsets"],
                }

    mel_fn = MelSpectrogramTorch(n_mels=n_mels, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
    entries, spk_map = _scan_speaker_wav_dirs(speech_dirs)
    writer = _RawMemmapWriter(n_mels=n_mels, backing_dir=cache_dir)
    spk_ids: List[int] = []
    fr_off = [0]

    try:
        for wav_p, spk_id in entries:
            try:
                wav, sr = read_wav_mono_f32(wav_p)
            except ValueError:
                continue
            if sr != SAMPLE_RATE:
                if not resample:
                    continue
                wav = resample_to_48k_np(wav, sr, SAMPLE_RATE)
            n_frames = len(wav) // HOP_LENGTH
            if n_frames < min_frames:
                continue
            wav = wav[: n_frames * HOP_LENGTH]
            peak = float(np.max(np.abs(wav)))
            if peak > 0.999:
                wav = wav * (0.99 / peak)
            mel = mel_fn.extract_np(wav)
            n_fr = writer.append(mel.T)
            spk_ids.append(spk_id)
            fr_off.append(fr_off[-1] + n_fr)

        if not spk_ids:
            raise RuntimeError(f"No valid 48 kHz WAVs found under speech dirs: {list(speech_dirs)}")
        mel_mmap = writer.finish()
    except Exception:
        writer.cleanup()
        raise

    data = {
        "mel_all": mel_mmap,
        "spk_ids": np.asarray(spk_ids, dtype=np.int64),
        "num_speakers": len(spk_map),
        "fr_offsets": np.asarray(fr_off, dtype=np.int64),
        "_mmap_path": str(writer.path),
    }
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_file,
            mel_all=data["mel_all"],
            spk_ids=data["spk_ids"],
            num_speakers=np.asarray([data["num_speakers"]], dtype=np.int64),
            fr_offsets=data["fr_offsets"],
        )
    return data


def _merge_speaker_datasets(parts: Sequence[Dict[str, Any]], cache_dir: Optional[Path] = None) -> Dict[str, Any]:
    if len(parts) == 1:
        return parts[0]
    n_mels = int(parts[0]["mel_all"].shape[1])
    total_bytes = sum(int(p["mel_all"].size) * 4 for p in parts)
    use_mmap = any(isinstance(p["mel_all"], np.memmap) for p in parts) or total_bytes > (64 * 1024 * 1024)
    spk_list: List[np.ndarray] = []
    fr_list: List[int] = [0]
    spk_offset = 0
    for p in parts:
        spk_list.append(p["spk_ids"] + spk_offset)
        spk_offset += int(p["num_speakers"])
        prev_fr = fr_list[-1]
        fr_list.extend(int(prev_fr + x) for x in p["fr_offsets"][1:])
    if use_mmap:
        writer = _RawMemmapWriter(n_mels=n_mels, backing_dir=cache_dir)
        chunk_rows = 4096
        try:
            for p in parts:
                m = p["mel_all"]
                for off in range(0, int(m.shape[0]), chunk_rows):
                    writer.append(m[off : off + chunk_rows])
            mel_all: Any = writer.finish()
        except Exception:
            writer.cleanup()
            raise
        return {
            "mel_all": mel_all,
            "spk_ids": np.concatenate(spk_list, axis=0),
            "num_speakers": spk_offset,
            "fr_offsets": np.asarray(fr_list, dtype=np.int64),
            "_mmap_path": str(writer.path),
        }
    return {
        "mel_all": np.concatenate([p["mel_all"] for p in parts], axis=0),
        "spk_ids": np.concatenate(spk_list, axis=0),
        "num_speakers": spk_offset,
        "fr_offsets": np.asarray(fr_list, dtype=np.int64),
    }


# ---------------------------------------------------------------------------
# 1. `EcapaTinyTorch` (~3.27 MB FP16 Zero-Shot Speaker Encoder: 80-mel -> 256-d)
# ---------------------------------------------------------------------------
class SERes2BlockTorch(nn.Module):
    """Exact PyTorch mirror of `SERes2BlockMLX` (channels-last `[B, T, C]`)."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: int = 2,
        scale: int = ECAPA_SCALE,
        se_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        if channels % scale != 0:
            raise ValueError(f"channels ({channels}) must be divisible by scale ({scale})")
        self.channels = int(channels)
        self.scale = int(scale)
        self.width = self.channels // self.scale
        self.se_dim = int(se_dim if se_dim is not None else max(16, channels // 4))
        pad = ((kernel_size - 1) * dilation) // 2

        self.pw1 = nn.Linear(channels, channels)
        self.norm1 = nn.LayerNorm(channels, eps=LN_EPS)
        self.branches = nn.ModuleList(
            [
                nn.Conv1d(
                    self.width,
                    self.width,
                    kernel_size=kernel_size,
                    stride=1,
                    padding=pad,
                    dilation=dilation,
                )
                for _ in range(scale - 1)
            ]
        )
        self.branch_norms = nn.ModuleList(
            [nn.LayerNorm(self.width, eps=LN_EPS) for _ in range(scale - 1)]
        )
        self.pw2 = nn.Linear(channels, channels)
        self.norm2 = nn.LayerNorm(channels, eps=LN_EPS)
        self.se1 = nn.Linear(channels, self.se_dim)
        self.se2 = nn.Linear(self.se_dim, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = F.gelu(self.norm1(self.pw1(x)), approximate="tanh")
        parts = torch.split(h, self.width, dim=-1)
        outs: List[torch.Tensor] = [parts[0]]
        prev: Optional[torch.Tensor] = None
        for i in range(self.scale - 1):
            sp = parts[i + 1] if i == 0 else (parts[i + 1] + prev)
            sp = self.branches[i](sp.transpose(1, 2)).transpose(1, 2)
            sp = F.gelu(self.branch_norms[i](sp), approximate="tanh")
            prev = sp
            outs.append(sp)
        h = torch.cat(outs, dim=-1)
        h = self.norm2(self.pw2(h))
        # Channel Squeeze-and-Excitation
        s = h.mean(dim=1)  # [B, C]
        s = torch.sigmoid(self.se2(F.relu(self.se1(s)))).unsqueeze(1)
        return residual + h * s


class EcapaTinyTorch(nn.Module):
    """Exact PyTorch mirror of `EcapaTinyMLX` (`80-mel -> 256-d` unit-norm timbre vector).

    Default sizing (`n_mels=80, channels=256, mfa_dim=512, emb_dim=256`):
      `1,634,560` parameters -> exact `3,269,176` byte FP16 `URSSPK01` binary.
    """

    def __init__(
        self,
        n_mels: int = DEFAULT_SPEECH_MELS,
        channels: int = 256,
        mfa_dim: int = 512,
        emb_dim: int = DEFAULT_SPEAKER_DIM,
        asp_hidden: int = ECAPA_ASP_HIDDEN,
        scale: int = ECAPA_SCALE,
        dilations: Tuple[int, ...] = ECAPA_DILATIONS,
    ) -> None:
        super().__init__()
        self.n_mels = int(n_mels)
        self.channels = int(channels)
        self.mfa_dim = int(mfa_dim)
        self.emb_dim = int(emb_dim)
        self.asp_hidden = int(asp_hidden)
        self.scale = int(scale)
        self.dilations = tuple(int(d) for d in dilations)
        self.se_dim = max(16, self.channels // 4)

        self.stem = nn.Conv1d(self.n_mels, self.channels, kernel_size=5, stride=1, padding=2)
        self.stem_norm = nn.LayerNorm(self.channels, eps=LN_EPS)
        self.blocks = nn.ModuleList(
            [
                SERes2BlockTorch(
                    self.channels,
                    kernel_size=3,
                    dilation=d,
                    scale=self.scale,
                    se_dim=self.se_dim,
                )
                for d in self.dilations
            ]
        )
        self.mfa = nn.Linear(self.channels * len(self.dilations), self.mfa_dim)
        self.mfa_norm = nn.LayerNorm(self.mfa_dim, eps=LN_EPS)

        # Attentive Statistics Pooling (global mean + std context)
        self.asp_fc1 = nn.Linear(self.mfa_dim * 3, self.asp_hidden)
        self.asp_fc2 = nn.Linear(self.asp_hidden, self.mfa_dim)
        self.pool_norm = nn.LayerNorm(self.mfa_dim * 2, eps=LN_EPS)
        self.proj = nn.Linear(self.mfa_dim * 2, self.emb_dim)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """Compute unit-norm `[B, emb_dim]` speaker embedding from `[B, n_mels, T]` log-mel."""
        if mel.ndim == 2:
            mel = mel.unsqueeze(0)
        if mel.shape[1] != self.n_mels:
            raise ValueError(f"Expected mel channels={self.n_mels}, got {mel.shape[1]}")

        x = self.stem(mel).transpose(1, 2)  # [B, T, channels]
        x = F.gelu(self.stem_norm(x), approximate="tanh")
        feats: List[torch.Tensor] = []
        for blk in self.blocks:
            x = blk(x)
            feats.append(x)
        h = F.gelu(self.mfa_norm(self.mfa(torch.cat(feats, dim=-1))), approximate="tanh")

        # Global mean & std context broadcast across time for Attentive Statistics Pooling
        mu_g = h.mean(dim=1, keepdim=True)
        var_g = ((h - mu_g) ** 2).mean(dim=1, keepdim=True)
        std_g = torch.sqrt(var_g + 1e-6)
        ctx = torch.cat([h, mu_g.expand_as(h), std_g.expand_as(h)], dim=-1)
        attn_logits = self.asp_fc2(torch.tanh(self.asp_fc1(ctx)))  # [B, T, mfa]
        alpha = F.softmax(attn_logits.float(), dim=1).to(h.dtype)
        w_mu = (alpha * h).sum(dim=1)
        w_var = (alpha * (h - w_mu.unsqueeze(1)) ** 2).sum(dim=1)
        w_std = torch.sqrt(torch.clamp(w_var.float(), min=0.0) + 1e-6).to(h.dtype)
        pooled = self.pool_norm(torch.cat([w_mu, w_std], dim=-1))
        emb = self.proj(pooled)
        return _l2_normalize(emb, dim=-1)


class AAMSoftmaxLossTorch(nn.Module):
    """Additive Angular Margin Softmax (ArcFace) speaker classification loss (pure PyTorch)."""

    def __init__(
        self,
        emb_dim: int,
        num_speakers: int,
        scale: float = 30.0,
        margin: float = 0.2,
    ) -> None:
        super().__init__()
        if num_speakers < 2:
            raise ValueError(f"num_speakers must be >= 2, got {num_speakers}")
        self.emb_dim = int(emb_dim)
        self.num_speakers = int(num_speakers)
        self.scale = float(scale)
        self.margin = float(margin)
        self.cos_m = math.cos(self.margin)
        self.sin_m = math.sin(self.margin)
        self.th = math.cos(math.pi - self.margin)
        self.mm = math.sin(math.pi - self.margin) * self.margin
        bound = 1.0 / math.sqrt(self.emb_dim)
        self.weight = nn.Parameter(torch.empty(self.num_speakers, self.emb_dim).uniform_(-bound, bound))

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        x_norm = _l2_normalize(emb.float(), dim=-1)
        w_norm = _l2_normalize(self.weight.float(), dim=-1)
        cos_theta = torch.clamp(torch.matmul(x_norm, w_norm.t()), -1.0 + 1e-7, 1.0 - 1e-7)
        if self.margin > 0.0:
            sin_theta = torch.sqrt(torch.clamp(1.0 - cos_theta * cos_theta, min=1e-7))
            phi = cos_theta * self.cos_m - sin_theta * self.sin_m
            phi = torch.where(cos_theta > self.th, phi, cos_theta - self.mm)
        else:
            phi = cos_theta
        one_hot = F.one_hot(labels.long(), num_classes=self.num_speakers).to(torch.float32)
        logits = self.scale * torch.where(one_hot > 0.5, phi, cos_theta)
        return F.cross_entropy(logits, labels.long())


# ---------------------------------------------------------------------------
# `URSSPK01` FP16 Self-Verifying Binary Export & Load (100% Byte-Exact)
# ---------------------------------------------------------------------------
def compute_expected_ursspk01_bytes(
    n_mels: int,
    channels: int,
    mfa_dim: int,
    emb_dim: int,
    asp_hidden: int = ECAPA_ASP_HIDDEN,
    scale: int = ECAPA_SCALE,
    n_blocks: int = len(ECAPA_DILATIONS),
) -> int:
    width = channels // scale
    se_dim = max(16, channels // 4)
    n_f16 = 0
    n_f16 += channels * n_mels * 5 + channels + 2 * channels
    for _ in range(n_blocks):
        n_f16 += channels * channels + channels + 2 * channels
        n_f16 += (scale - 1) * (width * width * 3 + width + 2 * width)
        n_f16 += channels * channels + channels + 2 * channels
        n_f16 += se_dim * channels + se_dim + channels * se_dim + channels
    n_f16 += mfa_dim * (channels * n_blocks) + mfa_dim + 2 * mfa_dim
    n_f16 += asp_hidden * (mfa_dim * 3) + asp_hidden
    n_f16 += mfa_dim * asp_hidden + mfa_dim
    n_f16 += 2 * (mfa_dim * 2)
    n_f16 += emb_dim * (mfa_dim * 2) + emb_dim
    return URSSPK01_HEADER_BYTES + n_f16 * 2 + SHA256_FOOTER_BYTES


def export_ursspk01_bin(
    model: EcapaTinyTorch,
    out_path: Union[str, Path],
    write_sha256: bool = True,
) -> Dict[str, Any]:
    """Export `EcapaTinyTorch` to byte-exact `URSSPK01` FP16 binary + SHA-256 footer & sidecar.

    PyTorch Conv1d weights are ALREADY `[C_out, C_in, K]`, matching `voice_dna.rs` and
    `train_ursula_uni_speech.py::export_ursspk01_bin` directly with zero transpose.
    """
    header = struct.pack(
        URSSPK01_HEADER_FMT,
        URSSPK01_MAGIC,
        model.n_mels,
        model.channels,
        model.mfa_dim,
        model.emb_dim,
    )
    chunks: List[bytes] = [header]
    n_f16 = 0

    def _p16(t: torch.Tensor) -> None:
        nonlocal n_f16
        a = np.ascontiguousarray(t.detach().float().cpu().numpy(), dtype="<f2")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"Non-finite FP16 value encountered while exporting URSSPK01 tensor {tuple(t.shape)}")
        chunks.append(a.tobytes())
        n_f16 += a.size

    _p16(model.stem.weight)
    _p16(model.stem.bias)
    _p16(model.stem_norm.weight)
    _p16(model.stem_norm.bias)

    for blk in model.blocks:
        _p16(blk.pw1.weight)
        _p16(blk.pw1.bias)
        _p16(blk.norm1.weight)
        _p16(blk.norm1.bias)
        for br, bn in zip(blk.branches, blk.branch_norms):
            _p16(br.weight)
            _p16(br.bias)
            _p16(bn.weight)
            _p16(bn.bias)
        _p16(blk.pw2.weight)
        _p16(blk.pw2.bias)
        _p16(blk.norm2.weight)
        _p16(blk.norm2.bias)
        _p16(blk.se1.weight)
        _p16(blk.se1.bias)
        _p16(blk.se2.weight)
        _p16(blk.se2.bias)

    _p16(model.mfa.weight)
    _p16(model.mfa.bias)
    _p16(model.mfa_norm.weight)
    _p16(model.mfa_norm.bias)

    _p16(model.asp_fc1.weight)
    _p16(model.asp_fc1.bias)
    _p16(model.asp_fc2.weight)
    _p16(model.asp_fc2.bias)
    _p16(model.pool_norm.weight)
    _p16(model.pool_norm.bias)
    _p16(model.proj.weight)
    _p16(model.proj.bias)

    payload = b"".join(chunks)
    expected = compute_expected_ursspk01_bytes(
        model.n_mels,
        model.channels,
        model.mfa_dim,
        model.emb_dim,
        asp_hidden=model.asp_hidden,
        scale=model.scale,
        n_blocks=len(model.blocks),
    )
    if len(payload) + SHA256_FOOTER_BYTES != expected:
        raise RuntimeError(
            f"URSSPK01 byte mismatch: got {len(payload) + SHA256_FOOTER_BYTES}, expected {expected}"
        )
    meta = _atomic_write_bytes_with_footer(Path(out_path), payload, write_sidecar=write_sha256)
    meta.update(
        {
            "magic": URSSPK01_MAGIC.decode("ascii"),
            "n_mels": model.n_mels,
            "channels": model.channels,
            "mfa_dim": model.mfa_dim,
            "emb_dim": model.emb_dim,
            "n_f16_scalars": n_f16,
            "tensor_count": 4 + len(model.blocks) * (4 + (model.scale - 1) * 4 + 8) + 12,
        }
    )
    return meta


def load_ursspk01_bin(
    bin_path: Union[str, Path],
    verify_sidecar: bool = False,
    device: Union[str, torch.device] = "cpu",
) -> EcapaTinyTorch:
    """Load & SHA-256-verify a `URSSPK01` FP16 binary into `EcapaTinyTorch`."""
    if verify_sidecar:
        verify_sha256_sidecar(bin_path)
    payload = _verify_and_strip_sha256_footer(bin_path, URSSPK01_HEADER_BYTES)
    magic, n_mels, channels, mfa_dim, emb_dim = struct.unpack_from(URSSPK01_HEADER_FMT, payload, 0)
    if magic != URSSPK01_MAGIC:
        raise ValueError(f"Invalid URSSPK01 magic {magic!r} in {bin_path}")

    model = EcapaTinyTorch(
        n_mels=n_mels,
        channels=channels,
        mfa_dim=mfa_dim,
        emb_dim=emb_dim,
    )
    cur = URSSPK01_HEADER_BYTES

    def _r16(param: nn.Parameter) -> None:
        nonlocal cur
        shape = tuple(param.shape)
        n = int(np.prod(shape))
        byte_len = n * 2
        if cur + byte_len > len(payload):
            raise ValueError(f"Unexpected EOF reading URSSPK01 f16 {shape} at {cur}")
        arr = np.frombuffer(payload, dtype="<f2", count=n, offset=cur).astype(np.float32).copy()
        cur += byte_len
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite f16 value in URSSPK01 tensor {shape}")
        with torch.no_grad():
            param.copy_(torch.from_numpy(arr.reshape(shape)))

    _r16(model.stem.weight)
    _r16(model.stem.bias)
    _r16(model.stem_norm.weight)
    _r16(model.stem_norm.bias)

    for blk in model.blocks:
        _r16(blk.pw1.weight)
        _r16(blk.pw1.bias)
        _r16(blk.norm1.weight)
        _r16(blk.norm1.bias)
        for br, bn in zip(blk.branches, blk.branch_norms):
            _r16(br.weight)
            _r16(br.bias)
            _r16(bn.weight)
            _r16(bn.bias)
        _r16(blk.pw2.weight)
        _r16(blk.pw2.bias)
        _r16(blk.norm2.weight)
        _r16(blk.norm2.bias)
        _r16(blk.se1.weight)
        _r16(blk.se1.bias)
        _r16(blk.se2.weight)
        _r16(blk.se2.bias)

    _r16(model.mfa.weight)
    _r16(model.mfa.bias)
    _r16(model.mfa_norm.weight)
    _r16(model.mfa_norm.bias)

    _r16(model.asp_fc1.weight)
    _r16(model.asp_fc1.bias)
    _r16(model.asp_fc2.weight)
    _r16(model.asp_fc2.bias)
    _r16(model.pool_norm.weight)
    _r16(model.pool_norm.bias)
    _r16(model.proj.weight)
    _r16(model.proj.bias)

    if cur != len(payload):
        raise ValueError(f"URSSPK01 trailing bytes: read {cur} != payload {len(payload)}")
    return model.to(device)


# ---------------------------------------------------------------------------
# 2. `VoxSpeechProsodyTorch` (Strictly Causal `Mode::Speak` Predictor)
# ---------------------------------------------------------------------------
class CausalConvNeXtBlockTorch(nn.Module):
    """Strictly causal left-padded dilated depthwise ConvNeXt block (`causal_leak == 0.0`)."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        kernel_size: int = 7,
        dilation: int = 1,
        layer_scale_init: float = 1e-2,
    ) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.left_pad = (self.kernel_size - 1) * self.dilation
        self.dwconv = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=self.kernel_size,
            stride=1,
            padding=0,  # Explicit left-only padding enforces strict causality!
            dilation=self.dilation,
            groups=dim,
        )
        self.norm = nn.LayerNorm(dim, eps=LN_EPS)
        self.pwconv1 = nn.Linear(dim, hidden_dim)
        self.pwconv2 = nn.Linear(hidden_dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), float(layer_scale_init), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, dim] -> left-only pad so frame t sees ONLY [t - left_pad .. t]
        h = F.pad(x.transpose(1, 2), (self.left_pad, 0))
        h = self.dwconv(h).transpose(1, 2)
        h = self.norm(h)
        h = F.gelu(self.pwconv1(h), approximate="tanh")
        h = self.pwconv2(h)
        return x + self.gamma * h


class VoxSpeechProsodyTorch(nn.Module):
    """Exact PyTorch mirror of `VoxSpeechProsodyMLX` (strictly causal `Mode::Speak`).

    Default sizing (`vocab_size=42, n_stress=4, n_sentence_kinds=6, emotion_dim=8,
    speaker_dim=256, dim=256, hidden_dim=768, n_blocks=6, dw_kernel=7, n_mels=80`):
      exact `5,000,608` byte mixed FP16/FP32 `VOXSPK01` binary.
    """

    def __init__(
        self,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        n_stress: int = DEFAULT_N_STRESS,
        n_sentence_kinds: int = DEFAULT_N_SENTENCE_KINDS,
        emotion_dim: int = DEFAULT_EMOTION_DIM,
        speaker_dim: int = DEFAULT_SPEAKER_DIM,
        dim: int = 256,
        hidden_dim: int = 768,
        n_blocks: int = 6,
        dw_kernel: int = 7,
        n_mels: int = DEFAULT_SPEECH_MELS,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.n_stress = int(n_stress)
        self.n_sentence_kinds = int(n_sentence_kinds)
        self.emotion_dim = int(emotion_dim)
        self.speaker_dim = int(speaker_dim)
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)
        self.n_blocks = int(n_blocks)
        self.dw_kernel = int(dw_kernel)
        self.n_mels = int(n_mels)

        self.dilations = tuple(VOXSPK_DILATIONS[i % len(VOXSPK_DILATIONS)] for i in range(self.n_blocks))

        self.phoneme_emb = nn.Embedding(self.vocab_size, self.dim)
        self.stress_emb = nn.Embedding(self.n_stress, self.dim)
        self.sentence_emb = nn.Embedding(self.n_sentence_kinds, self.dim)
        self.emotion_proj = nn.Linear(self.emotion_dim, self.dim)
        self.speaker_proj = nn.Linear(self.speaker_dim, self.dim)
        self.in_norm = nn.LayerNorm(self.dim, eps=LN_EPS)

        self.blocks = nn.ModuleList(
            [
                CausalConvNeXtBlockTorch(
                    dim=self.dim,
                    hidden_dim=self.hidden_dim,
                    kernel_size=self.dw_kernel,
                    dilation=d,
                )
                for d in self.dilations
            ]
        )
        self.final_norm = nn.LayerNorm(self.dim, eps=LN_EPS)
        self.prosody_head = nn.Linear(self.dim, 4)  # [raw_dur, log_f0, vuv_logit, energy]
        self.mel_head = nn.Linear(self.dim, self.n_mels)

    @property
    def receptive_field_frames(self) -> int:
        return 1 + sum((self.dw_kernel - 1) * d for d in self.dilations)

    def forward(
        self,
        phoneme_ids: torch.Tensor,
        word_stress: torch.Tensor,
        sentence_kind_id: torch.Tensor,
        emotion_vec: torch.Tensor,
        speaker_emb: torch.Tensor,
        return_logits: bool = False,
    ) -> Dict[str, torch.Tensor]:
        x_tok = self.phoneme_emb(phoneme_ids.long()) + self.stress_emb(word_stress.long())
        cond = (
            self.sentence_emb(sentence_kind_id.long())
            + self.emotion_proj(emotion_vec)
            + self.speaker_proj(_l2_normalize(speaker_emb, dim=-1))
        )
        h = self.in_norm(x_tok + cond.unsqueeze(1))
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)

        pros = self.prosody_head(h)
        duration_s = F.softplus(pros[:, :, 0]) + 1e-4
        log_f0 = pros[:, :, 1]
        vuv_logit = pros[:, :, 2]
        vuv = torch.sigmoid(vuv_logit)
        energy = pros[:, :, 3]
        mel_80 = self.mel_head(h).transpose(1, 2)  # [B, n_mels, T]

        out = {
            "duration_s": duration_s,
            "log_f0": log_f0,
            "vuv": vuv,
            "energy": energy,
            "mel_80": mel_80,
        }
        if return_logits:
            out["vuv_logit"] = vuv_logit
        return out


# ---------------------------------------------------------------------------
# `VOXSPK01` Mixed FP16/FP32 Self-Verifying Binary Export & Load
# ---------------------------------------------------------------------------
def compute_expected_voxspk01_bytes(
    vocab_size: int,
    n_stress: int,
    n_sentence_kinds: int,
    emotion_dim: int,
    speaker_dim: int,
    dim: int,
    hidden_dim: int,
    n_blocks: int,
    dw_kernel: int,
    n_mels: int,
) -> int:
    n_f16 = (
        vocab_size * dim
        + n_stress * dim
        + n_sentence_kinds * dim
        + dim * emotion_dim
        + dim * speaker_dim
        + n_blocks * (dim * dw_kernel + hidden_dim * dim + dim * hidden_dim)
        + 4 * dim
        + n_mels * dim
    )
    n_f32 = (
        dim
        + dim
        + 2 * dim
        + n_blocks * (dim + 2 * dim + hidden_dim + dim + dim)
        + 2 * dim
        + 4
        + n_mels
    )
    return VOXSPK01_HEADER_BYTES + n_f16 * 2 + n_f32 * 4 + SHA256_FOOTER_BYTES


def export_voxspk01_bin(
    model: VoxSpeechProsodyTorch,
    out_path: Union[str, Path],
    write_sha256: bool = True,
) -> Dict[str, Any]:
    """Export `VoxSpeechProsodyTorch` to byte-exact `VOXSPK01` binary + SHA-256 footer & sidecar."""
    header = struct.pack(
        VOXSPK01_HEADER_FMT,
        VOXSPK01_MAGIC,
        model.vocab_size,
        model.n_stress,
        model.n_sentence_kinds,
        model.emotion_dim,
        model.speaker_dim,
        model.dim,
        model.hidden_dim,
        model.n_blocks,
        model.dw_kernel,
        model.n_mels,
    )
    chunks: List[bytes] = [header]
    n_f16 = 0
    n_f32 = 0

    def _p16(t: torch.Tensor) -> None:
        nonlocal n_f16
        a16 = np.ascontiguousarray(t.detach().float().cpu().numpy(), dtype="<f2")
        if not np.all(np.isfinite(a16)):
            raise ValueError(f"Non-finite FP16 value encountered while exporting VOXSPK01 tensor {tuple(t.shape)}")
        chunks.append(a16.tobytes())
        n_f16 += a16.size

    def _p32(t: torch.Tensor) -> None:
        nonlocal n_f32
        a32 = np.ascontiguousarray(t.detach().float().cpu().numpy(), dtype="<f4")
        if not np.all(np.isfinite(a32)):
            raise ValueError(f"Non-finite FP32 value encountered while exporting VOXSPK01 tensor {tuple(t.shape)}")
        chunks.append(a32.tobytes())
        n_f32 += a32.size

    _p16(model.phoneme_emb.weight)
    _p16(model.stress_emb.weight)
    _p16(model.sentence_emb.weight)
    _p16(model.emotion_proj.weight)
    _p32(model.emotion_proj.bias)
    _p16(model.speaker_proj.weight)
    _p32(model.speaker_proj.bias)
    _p32(model.in_norm.weight)
    _p32(model.in_norm.bias)

    for blk in model.blocks:
        _p16(blk.dwconv.weight)  # PyTorch Conv1d is already [dim, 1, dw_kernel]
        _p32(blk.dwconv.bias)
        _p32(blk.norm.weight)
        _p32(blk.norm.bias)
        _p16(blk.pwconv1.weight)
        _p32(blk.pwconv1.bias)
        _p16(blk.pwconv2.weight)
        _p32(blk.pwconv2.bias)
        _p32(blk.gamma)

    _p32(model.final_norm.weight)
    _p32(model.final_norm.bias)
    _p16(model.prosody_head.weight)
    _p32(model.prosody_head.bias)
    _p16(model.mel_head.weight)
    _p32(model.mel_head.bias)

    payload = b"".join(chunks)
    expected = compute_expected_voxspk01_bytes(
        vocab_size=model.vocab_size,
        n_stress=model.n_stress,
        n_sentence_kinds=model.n_sentence_kinds,
        emotion_dim=model.emotion_dim,
        speaker_dim=model.speaker_dim,
        dim=model.dim,
        hidden_dim=model.hidden_dim,
        n_blocks=model.n_blocks,
        dw_kernel=model.dw_kernel,
        n_mels=model.n_mels,
    )
    if len(payload) + SHA256_FOOTER_BYTES != expected:
        raise RuntimeError(
            f"VOXSPK01 byte mismatch: got {len(payload) + SHA256_FOOTER_BYTES}, expected {expected}"
        )
    meta = _atomic_write_bytes_with_footer(Path(out_path), payload, write_sidecar=write_sha256)
    meta.update(
        {
            "magic": VOXSPK01_MAGIC.decode("ascii"),
            "vocab_size": model.vocab_size,
            "dim": model.dim,
            "hidden_dim": model.hidden_dim,
            "n_blocks": model.n_blocks,
            "dw_kernel": model.dw_kernel,
            "n_mels": model.n_mels,
            "receptive_field_frames": model.receptive_field_frames,
            "n_f16_scalars": n_f16,
            "n_f32_scalars": n_f32,
            "tensor_count": 15 + 9 * model.n_blocks,
        }
    )
    return meta


def load_voxspk01_bin(
    bin_path: Union[str, Path],
    verify_sidecar: bool = False,
    device: Union[str, torch.device] = "cpu",
) -> VoxSpeechProsodyTorch:
    """Load & SHA-256-verify a `VOXSPK01` binary into `VoxSpeechProsodyTorch`."""
    if verify_sidecar:
        verify_sha256_sidecar(bin_path)
    payload = _verify_and_strip_sha256_footer(bin_path, VOXSPK01_HEADER_BYTES)
    hdr = struct.unpack_from(VOXSPK01_HEADER_FMT, payload, 0)
    magic = hdr[0]
    if magic != VOXSPK01_MAGIC:
        raise ValueError(f"Invalid VOXSPK01 magic {magic!r} in {bin_path}")
    (
        vocab_size, n_stress, n_sentence_kinds, emotion_dim, speaker_dim,
        dim, hidden_dim, n_blocks, dw_kernel, n_mels,
    ) = hdr[1:]

    model = VoxSpeechProsodyTorch(
        vocab_size=vocab_size,
        n_stress=n_stress,
        n_sentence_kinds=n_sentence_kinds,
        emotion_dim=emotion_dim,
        speaker_dim=speaker_dim,
        dim=dim,
        hidden_dim=hidden_dim,
        n_blocks=n_blocks,
        dw_kernel=dw_kernel,
        n_mels=n_mels,
    )
    cur = VOXSPK01_HEADER_BYTES

    def _r16(param: nn.Parameter) -> None:
        nonlocal cur
        shape = tuple(param.shape)
        n = int(np.prod(shape))
        byte_len = n * 2
        if cur + byte_len > len(payload):
            raise ValueError(f"Unexpected EOF reading VOXSPK01 f16 {shape} at {cur}")
        arr = np.frombuffer(payload, dtype="<f2", count=n, offset=cur).astype(np.float32).copy()
        cur += byte_len
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite f16 value in VOXSPK01 tensor {shape}")
        with torch.no_grad():
            param.copy_(torch.from_numpy(arr.reshape(shape)))

    def _r32(param: nn.Parameter) -> None:
        nonlocal cur
        shape = tuple(param.shape)
        n = int(np.prod(shape))
        byte_len = n * 4
        if cur + byte_len > len(payload):
            raise ValueError(f"Unexpected EOF reading VOXSPK01 f32 {shape} at {cur}")
        arr = np.frombuffer(payload, dtype="<f4", count=n, offset=cur).copy()
        cur += byte_len
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite f32 value in VOXSPK01 tensor {shape}")
        with torch.no_grad():
            param.copy_(torch.from_numpy(arr.reshape(shape)))

    _r16(model.phoneme_emb.weight)
    _r16(model.stress_emb.weight)
    _r16(model.sentence_emb.weight)
    _r16(model.emotion_proj.weight)
    _r32(model.emotion_proj.bias)
    _r16(model.speaker_proj.weight)
    _r32(model.speaker_proj.bias)
    _r32(model.in_norm.weight)
    _r32(model.in_norm.bias)

    for blk in model.blocks:
        _r16(blk.dwconv.weight)
        _r32(blk.dwconv.bias)
        _r32(blk.norm.weight)
        _r32(blk.norm.bias)
        _r16(blk.pwconv1.weight)
        _r32(blk.pwconv1.bias)
        _r16(blk.pwconv2.weight)
        _r32(blk.pwconv2.bias)
        _r32(blk.gamma)

    _r32(model.final_norm.weight)
    _r32(model.final_norm.bias)
    _r16(model.prosody_head.weight)
    _r32(model.prosody_head.bias)
    _r16(model.mel_head.weight)
    _r32(model.mel_head.bias)

    if cur != len(payload):
        raise ValueError(f"VOXSPK01 trailing bytes: read {cur} != payload {len(payload)}")
    return model.to(device)


# ---------------------------------------------------------------------------
# Multi-Task Speech Prosody Loss
# ---------------------------------------------------------------------------
def voxspeech_loss_fn(
    model: VoxSpeechProsodyTorch,
    phoneme_ids: torch.Tensor,
    word_stress: torch.Tensor,
    sentence_kind_id: torch.Tensor,
    emotion_vec: torch.Tensor,
    speaker_emb: torch.Tensor,
    target_duration_s: torch.Tensor,
    target_log_f0: torch.Tensor,
    target_vuv: torch.Tensor,
    target_energy: torch.Tensor,
    target_mel_80: torch.Tensor,
    mel_loss_weight: float = 10.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    out = model(
        phoneme_ids,
        word_stress,
        sentence_kind_id,
        emotion_vec,
        speaker_emb,
        return_logits=True,
    )
    dur = out["duration_s"].float()
    lf0 = out["log_f0"].float()
    vuv_logit = out["vuv_logit"].float()
    eng = out["energy"].float()

    # Phone batches mark padding with a duration of zero. Frame batches have none, so
    # for them every mean below is over all positions, as before.
    real = (target_duration_s.float() > 0.0).float()
    n_real = torch.sum(real).clamp(min=1.0)
    t_dur = torch.clamp(target_duration_s.float(), min=1e-4)
    t_vuv = target_vuv.float()
    voiced_mask = (t_vuv > 0.5).float() * real

    l_dur = torch.sum(real * torch.abs(torch.log(dur) - torch.log(t_dur))) / n_real
    l_f0 = torch.sum(voiced_mask * torch.abs(lf0 - target_log_f0.float())) / (torch.sum(voiced_mask) + 1e-5)
    l_vuv = torch.sum(real * F.binary_cross_entropy_with_logits(vuv_logit, t_vuv, reduction="none")) / n_real
    l_eng = torch.sum(real * torch.abs(eng - target_energy.float())) / n_real
    mel_w = float(mel_loss_weight)
    total = 2.0 * l_dur + 3.0 * l_f0 + 1.0 * l_vuv + 1.5 * l_eng
    if mel_w > 0.0:
        l_mel = torch.mean(torch.abs(out["mel_80"].float() - target_mel_80.float()))
        total = total + mel_w * l_mel
    else:
        with torch.no_grad():
            l_mel = torch.mean(torch.abs(out["mel_80"].detach().float() - target_mel_80.float()))
    return total, {
        "dur": l_dur.detach(),
        "f0": l_f0.detach(),
        "vuv": l_vuv.detach(),
        "energy": l_eng.detach(),
        "mel": l_mel.detach(),
    }


# ---------------------------------------------------------------------------
# PyTorch Training Loops (CUDA / MPS / CPU, Cosine Decay, Resume, BF16)
# ---------------------------------------------------------------------------
def _make_cosine_lr_fn(base_lr: float, total_steps: int, min_ratio: float = 0.05):
    total = max(1, int(total_steps))

    def _lr_lambda(step: int) -> float:
        progress = min(1.0, max(0.0, float(step) / float(total)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return _lr_lambda


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def train_speaker_encoder(
    model: EcapaTinyTorch,
    loss_module: AAMSoftmaxLossTorch,
    batch_fn,
    steps: int,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    grad_clip: float = 5.0,
    log_every: int = 50,
    out_bin: Optional[Path] = None,
    device: Optional[torch.device] = None,
    use_bf16: bool = False,
    resume_ckpt: Optional[Path] = None,
    save_ckpt_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train `EcapaTinyTorch` with `AAMSoftmaxLossTorch` on CUDA / MPS / CPU."""
    dev = device if device is not None else next(model.parameters()).device
    model = model.to(dev)
    loss_module = loss_module.to(dev)
    model.train()
    loss_module.train()

    params = list(model.parameters()) + list(loss_module.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _make_cosine_lr_fn(lr, steps, 0.05))
    start_step = 0

    if resume_ckpt is not None and resume_ckpt.is_file() and resume_ckpt.suffix in (".pt", ".pth"):
        ckpt = torch.load(resume_ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "loss_module" in ckpt and ckpt["loss_module"]["weight"].shape == loss_module.weight.shape:
            loss_module.load_state_dict(ckpt["loss_module"])
        if "optimizer" in ckpt:
            opt.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            sched.load_state_dict(ckpt["scheduler"])
        start_step = int(ckpt.get("step", 0))

    losses: List[float] = []
    grad_norms: List[float] = []
    step_ms: List[float] = []

    for step in range(start_step + 1, steps + 1):
        mel_b, spk_b = batch_fn(step)
        mel_b = mel_b.to(dev, non_blocking=True)
        spk_b = spk_b.to(dev, non_blocking=True)

        _sync_device(dev)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with make_autocast_ctx(dev, use_bf16):
            emb = model(mel_b)
            loss_val = loss_module(emb, spk_b)
        loss_val.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, max_norm=grad_clip)
        opt.step()
        sched.step()
        _sync_device(dev)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        lv = float(loss_val.detach().cpu().item())
        gn = float(gnorm.detach().cpu().item()) if isinstance(gnorm, torch.Tensor) else float(gnorm)
        if not math.isfinite(lv):
            raise FloatingPointError(f"Non-finite speaker loss at step {step}: {lv}")
        losses.append(lv)
        grad_norms.append(gn)
        step_ms.append(dt_ms)

        if step == start_step + 1 or step % log_every == 0 or step == steps:
            print(
                f"[speaker {step:5d}/{steps}] dev={dev.type} bf16={use_bf16} "
                f"aam_loss={lv:.4f} grad_norm={gn:.4f} ({dt_ms:.1f} ms/step)",
                flush=True,
            )

    if save_ckpt_path is not None:
        save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "mode": "speaker",
                "step": int(steps),
                "model": model.state_dict(),
                "loss_module": loss_module.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
            },
            save_ckpt_path,
        )

    export_meta = export_ursspk01_bin(model, out_bin, write_sha256=True) if out_bin is not None else None
    return {
        "mode": "speaker",
        "device": str(dev),
        "bf16": bool(use_bf16),
        "n_mels": model.n_mels,
        "params": count_trainable_parameters(model),
        "steps": int(steps),
        "losses": losses,
        "grad_norms": grad_norms,
        "mean_ms_per_step": round(float(np.mean(step_ms)) if step_ms else 0.0, 2),
        "export": export_meta,
    }


def train_speech_prosody(
    model: VoxSpeechProsodyTorch,
    batch_fn,
    steps: int,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    grad_clip: float = 5.0,
    log_every: int = 50,
    out_bin: Optional[Path] = None,
    device: Optional[torch.device] = None,
    use_bf16: bool = False,
    resume_ckpt: Optional[Path] = None,
    save_ckpt_path: Optional[Path] = None,
    mel_loss_weight: float = 10.0,
    prosody_only: bool = False,
) -> Dict[str, Any]:
    """Train causal `VoxSpeechProsodyTorch` on CUDA / MPS / CPU."""
    eff_mel_w = float(mel_loss_weight)
    if prosody_only and eff_mel_w != 0.0:
        eff_mel_w = 0.0
    dev = device if device is not None else next(model.parameters()).device
    model = model.to(dev)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _make_cosine_lr_fn(lr, steps, 0.05))
    start_step = 0

    if resume_ckpt is not None and resume_ckpt.is_file() and resume_ckpt.suffix in (".pt", ".pth"):
        ckpt = torch.load(resume_ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            opt.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            sched.load_state_dict(ckpt["scheduler"])
        start_step = int(ckpt.get("step", 0))

    losses: List[float] = []
    grad_norms: List[float] = []
    step_ms: List[float] = []

    for step in range(start_step + 1, steps + 1):
        batch = tuple(t.to(dev, non_blocking=True) for t in batch_fn(step))
        _sync_device(dev)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with make_autocast_ctx(dev, use_bf16):
            loss_val, comps = voxspeech_loss_fn(model, *batch, mel_loss_weight=eff_mel_w)
        loss_val.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        opt.step()
        sched.step()
        _sync_device(dev)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        lv = float(loss_val.detach().cpu().item())
        gn = float(gnorm.detach().cpu().item()) if isinstance(gnorm, torch.Tensor) else float(gnorm)
        if not math.isfinite(lv):
            raise FloatingPointError(f"Non-finite speech loss at step {step}: {lv}")
        losses.append(lv)
        grad_norms.append(gn)
        step_ms.append(dt_ms)

        if step == start_step + 1 or step % log_every == 0 or step == steps:
            print(
                f"[speech  {step:5d}/{steps}] dev={dev.type} bf16={use_bf16} n_mels={model.n_mels} "
                f"mel_w={eff_mel_w:.2f} total={lv:.4f} mel={float(comps['mel']):.4f} "
                f"f0={float(comps['f0']):.4f} dur={float(comps['dur']):.4f} "
                f"eng={float(comps['energy']):.4f} vuv={float(comps['vuv']):.4f} "
                f"grad_norm={gn:.4f} ({dt_ms:.1f} ms/step)",
                flush=True,
            )

    if save_ckpt_path is not None:
        save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "mode": "speech",
                "step": int(steps),
                "n_mels": model.n_mels,
                "mel_loss_weight": eff_mel_w,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
            },
            save_ckpt_path,
        )

    export_meta = export_voxspk01_bin(model, out_bin, write_sha256=True) if out_bin is not None else None
    return {
        "mode": "speech",
        "device": str(dev),
        "bf16": bool(use_bf16),
        "n_mels": model.n_mels,
        "mel_loss_weight": eff_mel_w,
        "prosody_only": bool(prosody_only or eff_mel_w == 0.0),
        "params": count_trainable_parameters(model),
        "receptive_field_frames": model.receptive_field_frames,
        "steps": int(steps),
        "losses": losses,
        "grad_norms": grad_norms,
        "mean_ms_per_step": round(float(np.mean(step_ms)) if step_ms else 0.0, 2),
        "export": export_meta,
    }


# ---------------------------------------------------------------------------
# Batch Generators
# ---------------------------------------------------------------------------
def _make_speaker_batch_fn(
    speech_data: Dict[str, Any],
    batch_size: int,
    crop_frames: int,
    rng: np.random.Generator,
):
    mel_all = speech_data["mel_all"]
    fr_off = speech_data["fr_offsets"]
    spk_ids = speech_data["spk_ids"]
    n_clips = len(spk_ids)
    n_mels = mel_all.shape[1]

    def _next(_step: int) -> Tuple[torch.Tensor, torch.Tensor]:
        chosen = rng.integers(0, n_clips, size=batch_size)
        b_mel = np.zeros((batch_size, n_mels, crop_frames), dtype=np.float32)
        b_spk = np.zeros((batch_size,), dtype=np.int64)
        for i, idx in enumerate(chosen):
            fs, fe = int(fr_off[idx]), int(fr_off[idx + 1])
            n_fr = fe - fs
            if n_fr >= crop_frames:
                sf = int(rng.integers(0, n_fr - crop_frames + 1))
                b_mel[i] = mel_all[fs + sf : fs + sf + crop_frames].T
            else:
                b_mel[i, :, :n_fr] = mel_all[fs:fe].T
            b_spk[i] = int(spk_ids[idx])
        return torch.from_numpy(b_mel), torch.from_numpy(b_spk)

    return _next


def _resolve_entry_path(ent: Dict[str, Any], raw_path: str) -> Path:
    p = Path(str(raw_path))
    if p.is_absolute() or p.is_file():
        return p
    mdir = ent.get("_manifest_dir")
    if mdir:
        cand = Path(str(mdir)) / p
        if cand.is_file():
            return cand
    return p


def _expand_run_length_durations_s(frame_ph: np.ndarray, frame_dt: float) -> np.ndarray:
    """Compute exact per-frame segment durations (in seconds) from contiguous aligner runs."""
    n = len(frame_ph)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    out = np.empty(n, dtype=np.float32)
    start = 0
    while start < n:
        val = frame_ph[start]
        end = start + 1
        while end < n and frame_ph[end] == val:
            end += 1
        out[start:end] = max(1e-4, float(end - start) * frame_dt)
        start = end
    return out


def _durations_from_phone_table(
    frame_ph_len: int,
    phone_dur_frames: Optional[np.ndarray],
    phone_dur_s: Optional[np.ndarray],
    frame_dt: float,
    label: str = "<unknown>",
) -> Optional[np.ndarray]:
    if phone_dur_frames is None and phone_dur_s is None:
        return None
    d_frames: Optional[np.ndarray] = None
    d_sec: Optional[np.ndarray] = None
    if phone_dur_frames is not None:
        d_frames = np.asarray(phone_dur_frames, dtype=np.float64).reshape(-1)
        if np.any(d_frames < 0) or not np.all(np.isfinite(d_frames)):
            raise ValueError(f"Entry {label} has negative/non-finite phone_durations_frames")
        d_frames = np.rint(d_frames).astype(np.int64)
    if phone_dur_s is not None:
        d_sec = np.asarray(phone_dur_s, dtype=np.float32).reshape(-1)
        if np.any(d_sec <= 0.0) or not np.all(np.isfinite(d_sec)):
            raise ValueError(f"Entry {label} has non-positive/non-finite phone_durations_s")
        d_sec = np.maximum(1e-4, d_sec)
    if d_frames is not None and d_sec is not None and len(d_frames) != len(d_sec):
        raise ValueError(
            f"Entry {label} phone_durations_frames len={len(d_frames)} != phone_durations_s len={len(d_sec)}"
        )
    if d_frames is None:
        assert d_sec is not None
        d_frames = np.maximum(
            0, np.rint(d_sec.astype(np.float64) / max(frame_dt, 1e-8)).astype(np.int64)
        )
    if d_sec is None:
        d_sec = np.maximum(1e-4, d_frames.astype(np.float32) * frame_dt)
    if len(d_frames) == 0:
        return None
    expanded = np.repeat(d_sec, d_frames).astype(np.float32)
    if len(expanded) != frame_ph_len:
        raise ValueError(
            f"Entry {label} expanded phone durations len={len(expanded)} != frame_phoneme_ids len={frame_ph_len}"
        )
    return expanded


def _import_aligner_module():
    scripts_dir = str(SCRIPT_DIR.parent / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import align_and_embed_corpus as aligner  # type: ignore
    return aligner


def _parse_mfa_json_intervals(json_path: Path, aligner: Any) -> List[Any]:
    """Parse Montreal Forced Aligner JSON (`tiers.phones.entries` or flat `intervals`)."""
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in MFA alignment {json_path}")

    entries: Optional[List[Tuple[float, float, str]]] = None
    tiers = raw.get("tiers")
    if isinstance(tiers, dict):
        tier = None
        for key in ("phones", "phone", "phonemes"):
            if key in tiers and isinstance(tiers[key], dict):
                tier = tiers[key]
                break
        if tier is None:
            for k, v in tiers.items():
                if "phone" in str(k).lower() and isinstance(v, dict):
                    tier = v
                    break
        if tier is None:
            raise ValueError(f"No phone tier found in MFA JSON {json_path} (tiers={list(tiers.keys())})")
        raw_ents = tier.get("entries")
        if not isinstance(raw_ents, list):
            raise ValueError(f"MFA JSON {json_path} phone tier missing list 'entries'")
        entries = []
        for item in raw_ents:
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                raise ValueError(f"Invalid MFA JSON tier entry in {json_path}: {item!r}")
            entries.append((float(item[0]), float(item[1]), str(item[2])))
    elif isinstance(raw.get("intervals"), list):
        entries = []
        for item in raw["intervals"]:
            if not isinstance(item, dict):
                raise ValueError(f"Invalid interval object in {json_path}: {item!r}")
            xmin = item.get("xmin", item.get("start"))
            xmax = item.get("xmax", item.get("end"))
            lbl = item.get("text", item.get("label", item.get("phone", "")))
            if xmin is None or xmax is None:
                raise ValueError(f"Interval missing start/end in {json_path}: {item!r}")
            entries.append((float(xmin), float(xmax), str(lbl)))
    else:
        raise ValueError(
            f"Unsupported MFA JSON schema in {json_path}: expected 'tiers.phones.entries' or 'intervals'"
        )

    if not entries:
        raise ValueError(f"Empty phone interval list in MFA JSON {json_path}")

    for xmin, xmax, _lbl in entries:
        if not (math.isfinite(xmin) and math.isfinite(xmax)) or xmax <= xmin:
            raise ValueError(f"Invalid interval bounds ({xmin}, {xmax}) in {json_path}")
    return aligner.validate_and_map_intervals(entries)


def _load_alignment_intervals(ent: Dict[str, Any]) -> Optional[Tuple[List[Any], str]]:
    """Load real MFA `.TextGrid` or MFA `.json` phone intervals via `align_and_embed_corpus`."""
    label = str(ent.get("uid") or ent.get("path") or ent.get("wav_path") or "<unknown>")
    tg_raw = ent.get("textgrid_path") or ent.get("mfa_textgrid_path")
    if tg_raw:
        tg_path = _resolve_entry_path(ent, str(tg_raw))
        if not tg_path.is_file():
            raise FileNotFoundError(f"TextGrid alignment not found for entry {label}: {tg_path}")
        aligner = _import_aligner_module()
        tier_name = ent.get("textgrid_tier")
        return aligner.parse_textgrid_file(tg_path, tier_name=str(tier_name) if tier_name else None), "mfa_textgrid"

    mj_raw = ent.get("alignment_json_path") or ent.get("mfa_json_path")
    if mj_raw:
        mj_path = _resolve_entry_path(ent, str(mj_raw))
        if not mj_path.is_file():
            raise FileNotFoundError(f"MFA JSON alignment not found for entry {label}: {mj_path}")
        aligner = _import_aligner_module()
        return _parse_mfa_json_intervals(mj_path, aligner), "mfa_textgrid"

    return None


def _build_aligned_targets_from_intervals(
    intervals: Sequence[Any],
    alignment_source: str,
    target_frames: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert real MFA intervals to exact `(frame_ph, frame_st, frame_dur_s)` matching `target_frames`."""
    aligner = _import_aligner_module()
    fa = aligner.build_frame_alignment(
        intervals,
        alignment_source=alignment_source,
        target_frames=int(target_frames),
        sr=SAMPLE_RATE,
        hop_length=HOP_LENGTH,
    )
    frame_ph = np.asarray(fa.frame_phoneme_ids, dtype=np.int64)
    frame_st = np.asarray(fa.frame_stress, dtype=np.int64)
    d_frames = np.asarray(fa.phone_durations_frames, dtype=np.int64)
    d_sec = np.maximum(1e-4, np.asarray(fa.phone_durations_s, dtype=np.float32))
    frame_dur = np.repeat(d_sec, d_frames).astype(np.float32)
    if len(frame_dur) != len(frame_ph):
        raise ValueError(
            f"Interval expansion length {len(frame_dur)} != target_frames {len(frame_ph)}"
        )
    return frame_ph, frame_st, frame_dur


def _validate_and_pack_frame_arrays(
    frame_ph_raw: Any,
    frame_st_raw: Any,
    frame_dur_s_raw: Any,
    frame_dur_f_raw: Any,
    phone_dur_f_raw: Any,
    phone_dur_s_raw: Any,
    frame_dt: float,
    label: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame_ph = np.clip(
        np.asarray(frame_ph_raw, dtype=np.int64).reshape(-1),
        0,
        DEFAULT_VOCAB_SIZE - 1,
    )
    if len(frame_ph) == 0:
        raise ValueError(f"Empty frame_phoneme_ids for entry {label}")

    if frame_st_raw is not None:
        frame_st_arr = np.asarray(frame_st_raw, dtype=np.int64).reshape(-1)
        if len(frame_st_arr) != len(frame_ph):
            raise ValueError(
                f"Entry {label} frame_stress len={len(frame_st_arr)} != frame_phoneme_ids len={len(frame_ph)}"
            )
        frame_st = np.clip(frame_st_arr, 0, DEFAULT_N_STRESS - 1)
    else:
        frame_st = np.zeros(len(frame_ph), dtype=np.int64)

    frame_dur: Optional[np.ndarray] = None
    if frame_dur_s_raw is not None:
        dur_s_arr = np.asarray(frame_dur_s_raw, dtype=np.float32).reshape(-1)
        if len(dur_s_arr) != len(frame_ph):
            raise ValueError(
                f"Entry {label} frame_durations_s len={len(dur_s_arr)} != frame_phoneme_ids len={len(frame_ph)}"
            )
        frame_dur = np.maximum(1e-4, dur_s_arr)
    elif frame_dur_f_raw is not None:
        dur_f_arr = np.asarray(frame_dur_f_raw, dtype=np.float32).reshape(-1)
        if len(dur_f_arr) != len(frame_ph):
            raise ValueError(
                f"Entry {label} frame_durations_frames len={len(dur_f_arr)} != frame_phoneme_ids len={len(frame_ph)}"
            )
        frame_dur = np.maximum(1e-4, dur_f_arr * frame_dt)
    else:
        frame_dur = _durations_from_phone_table(
            len(frame_ph), phone_dur_f_raw, phone_dur_s_raw, frame_dt, label=label
        )
    if frame_dur is None:
        frame_dur = _expand_run_length_durations_s(frame_ph, frame_dt)
    return frame_ph, frame_st, frame_dur


def _load_aligned_frame_targets(
    ent: Dict[str, Any],
    frame_dt: float,
    require_aligned: bool = False,
    target_frames: Optional[int] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return `(frame_ph, frame_st, frame_dur_s)` when an entry carries real alignment.

    Supports:
      1. `frame_phoneme_ids_path` (`.npz` containing `frame_phoneme_ids` and optional
         `frame_stress`, `frame_durations_s`, `frame_durations_frames`,
         `phone_durations_s`, `phone_durations_frames`).
      2. Inline `frame_phoneme_ids` (plus optional `frame_stress` and duration fields).
      3. Inline `phone_durations_frames` / `phone_durations_s` paired with `phoneme_ids`/`phonemes`.
      4. `textgrid_path` / `mfa_textgrid_path` (Praat `.TextGrid`, long or short) or
         `alignment_json_path` / `mfa_json_path` (MFA JSON) via `scripts/align_and_embed_corpus.py`.

    Raises `ValueError` on missing alignment (when `require_aligned=True`) or any length mismatch.
    """
    label = str(ent.get("uid") or ent.get("path") or ent.get("wav_path") or "<unknown>")
    npz_raw = ent.get("frame_phoneme_ids_path")
    if npz_raw:
        npz_path = _resolve_entry_path(ent, str(npz_raw))
        if not npz_path.is_file():
            raise FileNotFoundError(
                f"Alignment NPZ not found for entry {label}: {npz_path}"
            )
        with np.load(npz_path, allow_pickle=False) as z:
            ph_key = None
            for k in ("frame_phoneme_ids", "phoneme_ids_per_frame", "aligned_phoneme_ids"):
                if k in z:
                    ph_key = k
                    break
            if ph_key is None:
                raise ValueError(
                    f"Alignment NPZ {npz_path} for entry {label} missing 'frame_phoneme_ids'"
                )
            st_raw = z["frame_stress"] if "frame_stress" in z else (z["word_stress"] if "word_stress" in z else None)
            dur_s_raw = z["frame_durations_s"] if "frame_durations_s" in z else None
            dur_f_raw = z["frame_durations_frames"] if "frame_durations_frames" in z else None
            pdf = z["phone_durations_frames"] if "phone_durations_frames" in z else ent.get("phone_durations_frames")
            pds = z["phone_durations_s"] if "phone_durations_s" in z else ent.get("phone_durations_s")
            return _validate_and_pack_frame_arrays(
                z[ph_key], st_raw, dur_s_raw, dur_f_raw, pdf, pds, frame_dt, label=f"{label} ({npz_path})"
            )

    inline_fph = ent.get("frame_phoneme_ids")
    if inline_fph is not None and len(inline_fph) > 0:
        raw_fst = ent.get("frame_stress")
        if raw_fst is None:
            raw_fst = ent.get("frame_word_stress")
        dur_s_raw = ent.get("frame_durations_s")
        dur_f_raw = ent.get("frame_durations_frames")
        if dur_s_raw is not None and len(dur_s_raw) == 0:
            dur_s_raw = None
        if dur_f_raw is not None and len(dur_f_raw) == 0:
            dur_f_raw = None
        return _validate_and_pack_frame_arrays(
            inline_fph,
            raw_fst,
            dur_s_raw,
            dur_f_raw,
            ent.get("phone_durations_frames"),
            ent.get("phone_durations_s"),
            frame_dt,
            label=label,
        )

    pdf = ent.get("phone_durations_frames")
    pds = ent.get("phone_durations_s")
    if (pdf is not None and len(pdf) > 0) or (pds is not None and len(pds) > 0):
        ph, st = _encode_phonemes_and_stress(ent)
        if len(ph) == 0:
            raise ValueError(f"Entry {label} has phone durations but no phoneme sequence")
        d_frames: Optional[np.ndarray] = None
        d_sec: Optional[np.ndarray] = None
        if pdf is not None and len(pdf) > 0:
            d_frames_f = np.asarray(pdf, dtype=np.float64).reshape(-1)
            if np.any(d_frames_f < 0) or not np.all(np.isfinite(d_frames_f)):
                raise ValueError(f"Entry {label} has negative/non-finite phone_durations_frames")
            d_frames = np.rint(d_frames_f).astype(np.int64)
        if pds is not None and len(pds) > 0:
            d_sec_f = np.asarray(pds, dtype=np.float32).reshape(-1)
            if np.any(d_sec_f <= 0.0) or not np.all(np.isfinite(d_sec_f)):
                raise ValueError(f"Entry {label} has non-positive/non-finite phone_durations_s")
            d_sec = np.maximum(1e-4, d_sec_f)
        if d_frames is not None and len(d_frames) != len(ph):
            raise ValueError(
                f"Entry {label} phone_durations_frames len={len(d_frames)} != phoneme_ids len={len(ph)}"
            )
        if d_sec is not None and len(d_sec) != len(ph):
            raise ValueError(
                f"Entry {label} phone_durations_s len={len(d_sec)} != phoneme_ids len={len(ph)}"
            )
        if d_frames is None:
            assert d_sec is not None
            d_frames = np.maximum(
                0, np.rint(d_sec.astype(np.float64) / max(frame_dt, 1e-8)).astype(np.int64)
            )
        if d_sec is None:
            d_sec = np.maximum(1e-4, d_frames.astype(np.float32) * frame_dt)
        if int(np.sum(d_frames)) <= 0:
            raise ValueError(f"Entry {label} has invalid/empty phone durations")
        if len(st) != len(ph):
            if len(st) == 0:
                st = np.zeros(len(ph), dtype=np.int64)
            else:
                raise ValueError(
                    f"Entry {label} word_stress len={len(st)} != phoneme_ids len={len(ph)}"
                )
        frame_ph = np.repeat(ph, d_frames).astype(np.int64)
        frame_st = np.repeat(st, d_frames).astype(np.int64)
        frame_dur = np.repeat(d_sec, d_frames).astype(np.float32)
        return frame_ph, frame_st, frame_dur

    iv_loaded = _load_alignment_intervals(ent)
    if iv_loaded is not None:
        intervals, src = iv_loaded
        return _build_aligned_targets_from_intervals(
            intervals,
            alignment_source=src,
            target_frames=target_frames if target_frames is not None else max(1, int(round(intervals[-1].xmax / max(frame_dt, 1e-8)))),
        )

    if require_aligned:
        raise ValueError(
            f"Entry {label} lacks required alignment (--require-aligned): "
            "expected 'frame_phoneme_ids_path', 'frame_phoneme_ids', "
            "'phone_durations_frames', 'phone_durations_s', 'textgrid_path', or 'alignment_json_path'."
        )
    return None


def _resolve_speaker_emb(
    ent: Dict[str, Any],
    dim: int = DEFAULT_SPEAKER_DIM,
    require_speaker_emb: bool = False,
) -> np.ndarray:
    """Resolve a real L2-normalized speaker embedding or fall back only when allowed."""
    label = str(ent.get("uid") or ent.get("path") or ent.get("wav_path") or "<unknown>")
    sp_arr: Optional[np.ndarray] = None
    sp_raw = ent.get("speaker_emb")
    sp_path_raw = ent.get("speaker_emb_path")
    if sp_raw is not None and len(sp_raw) > 0:
        sp_arr = np.asarray(sp_raw, dtype=np.float32).reshape(-1)
    elif sp_path_raw:
        sp_path = _resolve_entry_path(ent, str(sp_path_raw))
        if not sp_path.is_file():
            raise FileNotFoundError(
                f"Speaker embedding file not found for entry {label}: {sp_path}"
            )
        if sp_path.suffix == ".npz":
            with np.load(sp_path, allow_pickle=False) as z:
                k = "speaker_emb" if "speaker_emb" in z else next(iter(z.files))
                sp_arr = np.asarray(z[k], dtype=np.float32).reshape(-1)
        else:
            sp_arr = np.asarray(np.load(sp_path, allow_pickle=False), dtype=np.float32).reshape(-1)

    if sp_arr is not None:
        if not np.all(np.isfinite(sp_arr)):
            raise ValueError(f"Non-finite speaker_emb for entry {label}")
        nrm = float(np.linalg.norm(sp_arr))
        if require_speaker_emb:
            if sp_arr.size != dim:
                raise ValueError(
                    f"Entry {label} speaker_emb has dim={sp_arr.size}, expected {dim} (--require-speaker-emb)"
                )
            if nrm <= 1e-8:
                raise ValueError(
                    f"Entry {label} speaker_emb has zero norm (--require-speaker-emb)"
                )
        out = np.zeros(dim, dtype=np.float32)
        n = min(dim, sp_arr.size)
        out[:n] = sp_arr[:n] / max(nrm, 1e-8)
        return out

    if require_speaker_emb:
        raise ValueError(
            f"Entry {label} lacks required {dim}-d 'speaker_emb' (--require-speaker-emb); "
            "refusing to fall back to a synthetic speaker-ID hash vector."
        )
    return _speaker_id_to_fallback_emb(str(ent.get("speaker_id") or ""), dim=dim)


def validate_speech_entries(
    entries: Sequence[Dict[str, Any]],
    require_aligned: bool = False,
    require_speaker_emb: bool = False,
    frame_dt: float = float(HOP_LENGTH) / float(SAMPLE_RATE),
) -> None:
    """Fail fast before training starts if strict alignment/embedding contracts are violated."""
    if not require_aligned and not require_speaker_emb:
        return
    for ent in entries:
        if require_aligned:
            _load_aligned_frame_targets(ent, frame_dt=frame_dt, require_aligned=True)
        if require_speaker_emb:
            _resolve_speaker_emb(ent, dim=DEFAULT_SPEAKER_DIM, require_speaker_emb=True)


def phone_targets_from_frames(
    frame_ph: np.ndarray,
    frame_st: np.ndarray,
    f0_hz: np.ndarray,
    energy: np.ndarray,
    frame_dt: float,
) -> Dict[str, np.ndarray]:
    """One row per spoken sound: how long it lasts, its pitch, voicing and loudness."""
    T = min(len(frame_ph), len(frame_st), len(f0_hz), len(energy))
    ph = np.asarray(frame_ph[:T], dtype=np.int64)
    st = np.asarray(frame_st[:T], dtype=np.int64)
    cuts = np.flatnonzero((np.diff(ph) != 0) | (np.diff(st) != 0)) + 1
    starts = np.concatenate([[0], cuts]).astype(np.int64)
    ends = np.concatenate([cuts, [T]]).astype(np.int64)
    voiced = np.asarray(f0_hz[:T]) > 40.0
    lf0 = np.zeros(len(starts), dtype=np.float32)
    vuv = np.zeros(len(starts), dtype=np.float32)
    eng = np.zeros(len(starts), dtype=np.float32)
    for i, (a, b) in enumerate(zip(starts, ends)):
        v = voiced[a:b]
        eng[i] = float(np.mean(energy[a:b]))
        if np.mean(v) >= 0.5:
            vuv[i] = 1.0
            lf0[i] = float(np.mean(np.log(f0_hz[a:b][v])))
    return {
        "ph": ph[starts],
        "st": st[starts],
        "dur": ((ends - starts) * float(frame_dt)).astype(np.float32),
        "lf0": lf0,
        "vuv": vuv,
        "energy": eng,
    }


def _make_phone_manifest_batch_fn(
    entries: List[Dict[str, Any]],
    batch_size: int,
    max_phones: int,
    rng: np.random.Generator,
    n_mels: int = DEFAULT_SPEECH_MELS,
    require_speaker_emb: bool = True,
):
    """Batches with one token per spoken sound, which is how the model is asked to speak.

    `Voxspk01ModelFile::infer_phrase` is given "P AH L IY S": five tokens. Training on
    5 ms frames, where the same word is some eighty tokens, taught it a rhythm that never
    comes up when it speaks. Features are measured once and kept in memory.
    """
    mel_fn = MelSpectrogramTorch(n_mels=n_mels, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
    frame_dt = float(HOP_LENGTH) / float(SAMPLE_RATE)
    ready: Dict[int, Dict[str, Any]] = {}

    def _get(i: int) -> Dict[str, Any]:
        if i not in ready:
            ent = entries[i]
            cached_f0: Optional[np.ndarray] = None
            cached_energy: Optional[np.ndarray] = None
            npz_raw = ent.get("frame_phoneme_ids_path")
            if npz_raw:
                npz_path = _resolve_entry_path(ent, str(npz_raw))
                if npz_path.is_file():
                    with np.load(npz_path, allow_pickle=False) as z:
                        if "f0" in z:
                            f0_cand = np.asarray(z["f0"], dtype=np.float32).reshape(-1)
                            if f0_cand.size > 0:
                                cached_f0 = f0_cand
                        if "mel_128" in z:
                            m_arr = z["mel_128"]
                            if m_arr.ndim == 2 and m_arr.shape[0] == n_mels and m_arr.shape[1] > 0:
                                cached_energy = np.asarray(m_arr.mean(axis=0), dtype=np.float32)
            aligned = _load_aligned_frame_targets(ent, frame_dt=frame_dt, require_aligned=True)
            assert aligned is not None
            if cached_f0 is not None and cached_energy is not None:
                f0_arr = cached_f0
                energy_arr = cached_energy
            else:
                loaded = _read_entry_wav_f32(ent)
                if loaded is None:
                    raise FileNotFoundError(f"Could not read WAV for entry {ent.get('uid') or ent.get('path')}")
                wav, sr = loaded
                if sr != SAMPLE_RATE:
                    wav = resample_to_48k_np(wav, sr, SAMPLE_RATE)
                f0_arr = cached_f0 if cached_f0 is not None else extract_f0_yin_fast(wav)
                energy_arr = cached_energy if cached_energy is not None else mel_fn.extract_np(wav).mean(axis=0)
            row: Dict[str, Any] = phone_targets_from_frames(
                aligned[0], aligned[1], f0_arr, energy_arr, frame_dt
            )
            em_raw = ent.get("emotion_vec")
            if em_raw is not None and len(em_raw) > 0:
                em = np.asarray(em_raw, dtype=np.float32)[:DEFAULT_EMOTION_DIM]
            else:
                em = _emotion_to_vec(str(ent.get("emotion") or ""), ent.get("nonverbal_tags"))
            row["em"] = em
            row["sk"] = _infer_sentence_kind_id(ent)
            row["sp"] = _resolve_speaker_emb(
                ent, dim=DEFAULT_SPEAKER_DIM, require_speaker_emb=require_speaker_emb
            )
            ready[i] = row
        return ready[i]

    def _next(_step: int):
        rows = [_get(int(rng.integers(0, len(entries)))) for _ in range(batch_size)]
        # Always from the first sound: the model only looks back, and it always starts there.
        n = min(int(max_phones), max(len(r["ph"]) for r in rows))
        ints = {k: np.zeros((batch_size, n), dtype=np.int64) for k in ("ph", "st")}
        ints["ph"][:] = _SIL_ID
        flts = {k: np.zeros((batch_size, n), dtype=np.float32) for k in ("dur", "lf0", "vuv", "energy")}
        for b, r in enumerate(rows):
            m = min(n, len(r["ph"]))
            for k, arr in {**ints, **flts}.items():
                arr[b, :m] = r[k][:m]
        return (
            torch.from_numpy(ints["ph"]),
            torch.from_numpy(np.clip(ints["st"], 0, DEFAULT_N_STRESS - 1)),
            torch.tensor([r["sk"] for r in rows], dtype=torch.int64),
            torch.from_numpy(np.stack([r["em"] for r in rows]).astype(np.float32)),
            torch.from_numpy(np.stack([r["sp"] for r in rows]).astype(np.float32)),
            torch.from_numpy(flts["dur"]),
            torch.from_numpy(flts["lf0"]),
            torch.from_numpy(flts["vuv"]),
            torch.from_numpy(flts["energy"]),
            torch.zeros((batch_size, n_mels, n), dtype=torch.float32),
        )

    return _next


def _make_speech_manifest_batch_fn(
    entries: List[Dict[str, Any]],
    batch_size: int,
    crop_frames: int,
    rng: np.random.Generator,
    n_mels: int = DEFAULT_SPEECH_MELS,
    resample: bool = True,
    require_aligned: bool = False,
    require_speaker_emb: bool = False,
    max_frame_mismatch: int = 2,
):
    mel_fn = MelSpectrogramTorch(n_mels=n_mels, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
    frame_dt = float(HOP_LENGTH) / float(SAMPLE_RATE)

    def _next(_step: int):
        b_ph = np.zeros((batch_size, crop_frames), dtype=np.int64)
        b_st = np.zeros((batch_size, crop_frames), dtype=np.int64)
        b_sk = np.zeros((batch_size,), dtype=np.int64)
        b_em = np.zeros((batch_size, DEFAULT_EMOTION_DIM), dtype=np.float32)
        b_sp = np.zeros((batch_size, DEFAULT_SPEAKER_DIM), dtype=np.float32)
        b_du = np.full((batch_size, crop_frames), frame_dt, dtype=np.float32)
        b_f0 = np.zeros((batch_size, crop_frames), dtype=np.float32)
        b_vv = np.zeros((batch_size, crop_frames), dtype=np.float32)
        b_en = np.zeros((batch_size, crop_frames), dtype=np.float32)
        b_ml = np.zeros((batch_size, n_mels, crop_frames), dtype=np.float32)

        for b in range(batch_size):
            ent = entries[int(rng.integers(0, len(entries)))]
            label = str(ent.get("uid") or ent.get("path") or ent.get("wav_path") or "<unknown>")
            sp = _resolve_speaker_emb(
                ent, dim=DEFAULT_SPEAKER_DIM, require_speaker_emb=require_speaker_emb
            )
            loaded = _read_entry_wav_f32(ent)
            if loaded is None:
                continue
            wav, sr = loaded
            if sr != SAMPLE_RATE:
                if not resample:
                    continue
                wav = resample_to_48k_np(wav, sr, SAMPLE_RATE)
            mel = mel_fn.extract_np(wav)
            f0 = extract_f0_yin_fast(wav)
            aligned = _load_aligned_frame_targets(
                ent,
                frame_dt=frame_dt,
                require_aligned=require_aligned,
                target_frames=int(mel.shape[1]),
            )

            if aligned is not None:
                frame_ph, frame_st, frame_dur = aligned
                if abs(len(frame_ph) - int(mel.shape[1])) > int(max_frame_mismatch):
                    raise ValueError(
                        f"Entry {label} aligned frame count ({len(frame_ph)}) mismatches "
                        f"mel frame count ({mel.shape[1]}) by more than {max_frame_mismatch} frames"
                    )
                T = min(mel.shape[1], len(f0), len(frame_ph))
                if T <= 0:
                    continue
                if T > crop_frames:
                    s = int(rng.integers(0, T - crop_frames + 1))
                    L = crop_frames
                else:
                    s = 0
                    L = T
                e = s + L
                b_ph[b, :L] = frame_ph[s:e]
                b_st[b, :L] = frame_st[s:e]
                b_du[b, :L] = np.clip(frame_dur[s:e], 1e-4, 2.0).astype(np.float32)
                mel_win = mel[:, s:e]
                f0_win = f0[s:e]
            else:
                T = min(mel.shape[1], len(f0))
                if T <= 0:
                    continue
                if T > crop_frames:
                    s = int(rng.integers(0, T - crop_frames + 1))
                    L = crop_frames
                else:
                    s = 0
                    L = T
                e = s + L
                mel_win = mel[:, s:e]
                f0_win = f0[s:e]
                ph, st = _encode_phonemes_and_stress(ent)
                if len(ph) > 0:
                    if len(ph) < L:
                        align_idx = np.floor(np.arange(L, dtype=np.float64) * (len(ph) / float(L))).astype(np.int64)
                        align_idx = np.clip(align_idx, 0, len(ph) - 1)
                        b_ph[b, :L] = ph[align_idx]
                        if len(st) == len(ph):
                            b_st[b, :L] = st[align_idx]
                        elif len(st) > 0:
                            b_st[b, : min(L, len(st))] = np.clip(st[: min(L, len(st))], 0, DEFAULT_N_STRESS - 1)
                    else:
                        b_ph[b, :L] = ph[:L]
                        if len(st) > 0:
                            b_st[b, : min(L, len(st))] = np.clip(st[: min(L, len(st))], 0, DEFAULT_N_STRESS - 1)
                elif len(st) > 0:
                    b_st[b, : min(L, len(st))] = np.clip(st[: min(L, len(st))], 0, DEFAULT_N_STRESS - 1)

                # Legacy unaligned fallback only (aligned entries always use real aligner durations)
                frame_e_fb = mel_win.mean(axis=0)
                e_min = float(np.min(frame_e_fb))
                e_max = float(np.max(frame_e_fb))
                e_norm = (frame_e_fb - e_min) / max(e_max - e_min, 1e-5)
                if len(ph) > 0:
                    avg_dur = float(np.clip((L * frame_dt) / float(len(ph)), 0.015, 0.16))
                else:
                    avg_dur = frame_dt * 2.0
                weights = 0.6 + 0.8 * e_norm
                b_du[b, :L] = np.clip(avg_dur * weights, 0.005, 0.25).astype(np.float32)

            b_sk[b] = _infer_sentence_kind_id(ent)
            em_raw = ent.get("emotion_vec")
            if em_raw is not None and len(em_raw) > 0:
                em = np.asarray(em_raw, dtype=np.float32)
            else:
                em = _emotion_to_vec(str(ent.get("emotion") or ""), ent.get("nonverbal_tags"))
            b_em[b, : min(DEFAULT_EMOTION_DIM, len(em))] = em[:DEFAULT_EMOTION_DIM]
            b_sp[b] = sp

            b_ml[b, :, :L] = mel_win
            vuv = (f0_win > 40.0).astype(np.float32)
            b_vv[b, :L] = vuv
            b_f0[b, :L] = np.where(vuv > 0.5, np.log(np.maximum(f0_win, 40.0)), 0.0)
            b_en[b, :L] = mel_win.mean(axis=0)

        return (
            torch.from_numpy(b_ph),
            torch.from_numpy(b_st),
            torch.from_numpy(b_sk),
            torch.from_numpy(b_em),
            torch.from_numpy(b_sp),
            torch.from_numpy(b_du),
            torch.from_numpy(b_f0),
            torch.from_numpy(b_vv),
            torch.from_numpy(b_en),
            torch.from_numpy(b_ml),
        )

    return _next


# ---------------------------------------------------------------------------
# Deterministic Parity Fixture Exporter (Python PyTorch <-> Pure Rust)
# ---------------------------------------------------------------------------
def export_parity_fixtures(out_dir: Union[str, Path]) -> Dict[str, Any]:
    """Export tiny deterministic `URSSPK01` & `VOXSPK01` fixtures for Rust parity tests.

    Both fixtures round-trip through FP16 export -> reload before recording expected outputs
    so Rust FP32 forward passes match Python PyTorch FP32 forward passes to `< 1e-5`.
    """
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(2026)

    # 1. Tiny valid URSSPK01 fixture (satisfies all voice_dna.rs header checks)
    ecapa = EcapaTinyTorch(n_mels=80, channels=32, mfa_dim=64, emb_dim=32)
    ecapa.eval()
    ecapa_bin = dst / "ursspk01_fixture.bin"
    ecapa_meta = export_ursspk01_bin(ecapa, ecapa_bin, write_sha256=True)
    ecapa_q = load_ursspk01_bin(ecapa_bin, verify_sidecar=True, device="cpu")
    ecapa_q.eval()

    g_mel = torch.Generator().manual_seed(101)
    mel_in = torch.randn(1, 80, 24, generator=g_mel, dtype=torch.float32) * 0.5
    with torch.no_grad():
        emb_out = ecapa_q(mel_in)

    ecapa_json = dst / "ursspk01_fixture.json"
    atomic_write_text(
        ecapa_json,
        json.dumps(
            {
                "format": "URSSPK01",
                "bin_file": ecapa_bin.name,
                "file_size_bytes": ecapa_meta["file_size_bytes"],
                "payload_sha256": ecapa_meta["payload_sha256"],
                "header": {
                    "n_mels": 80,
                    "channels": 32,
                    "mfa_dim": 64,
                    "emb_dim": 32,
                    "scale": ECAPA_SCALE,
                    "asp_hidden": ECAPA_ASP_HIDDEN,
                    "dilations": list(ECAPA_DILATIONS),
                },
                "input_mel_shape": list(mel_in.shape),
                "input_mel": mel_in.numpy().tolist(),
                "expected_emb_shape": list(emb_out.shape),
                "expected_emb": emb_out.numpy().tolist(),
            },
            indent=2,
        )
        + "\n",
    )

    # 2. Tiny valid VOXSPK01 fixture (satisfies all speech_prosody.rs header checks)
    vox = VoxSpeechProsodyTorch(
        vocab_size=DEFAULT_VOCAB_SIZE,
        n_stress=DEFAULT_N_STRESS,
        n_sentence_kinds=DEFAULT_N_SENTENCE_KINDS,
        emotion_dim=DEFAULT_EMOTION_DIM,
        speaker_dim=32,
        dim=32,
        hidden_dim=64,
        n_blocks=6,
        dw_kernel=7,
        n_mels=80,
    )
    vox.eval()
    vox_bin = dst / "voxspk01_fixture.bin"
    vox_meta = export_voxspk01_bin(vox, vox_bin, write_sha256=True)
    vox_q = load_voxspk01_bin(vox_bin, verify_sidecar=True, device="cpu")
    vox_q.eval()

    g_vox = torch.Generator().manual_seed(202)
    T = 20
    ph = torch.randint(0, DEFAULT_VOCAB_SIZE, (1, T), generator=g_vox, dtype=torch.int64)
    st = torch.randint(0, DEFAULT_N_STRESS, (1, T), generator=g_vox, dtype=torch.int64)
    sk = torch.tensor([2], dtype=torch.int64)
    em = torch.randn(1, DEFAULT_EMOTION_DIM, generator=g_vox, dtype=torch.float32) * 0.5
    sp = torch.randn(1, 32, generator=g_vox, dtype=torch.float32)
    with torch.no_grad():
        vout = vox_q(ph, st, sk, em, sp, return_logits=True)

    vox_json = dst / "voxspk01_fixture.json"
    atomic_write_text(
        vox_json,
        json.dumps(
            {
                "format": "VOXSPK01",
                "bin_file": vox_bin.name,
                "file_size_bytes": vox_meta["file_size_bytes"],
                "payload_sha256": vox_meta["payload_sha256"],
                "header": {
                    "vocab_size": DEFAULT_VOCAB_SIZE,
                    "n_stress": DEFAULT_N_STRESS,
                    "n_sentence_kinds": DEFAULT_N_SENTENCE_KINDS,
                    "emotion_dim": DEFAULT_EMOTION_DIM,
                    "speaker_dim": 32,
                    "dim": 32,
                    "hidden_dim": 64,
                    "n_blocks": 6,
                    "dw_kernel": 7,
                    "n_mels": 80,
                    "dilations": list(VOXSPK_DILATIONS),
                },
                "inputs": {
                    "phoneme_ids": ph.numpy().tolist(),
                    "word_stress": st.numpy().tolist(),
                    "sentence_kind_id": sk.numpy().tolist(),
                    "emotion_vec": em.numpy().tolist(),
                    "speaker_emb": sp.numpy().tolist(),
                },
                "expected_outputs": {k: v.numpy().tolist() for k, v in vout.items()},
            },
            indent=2,
        )
        + "\n",
    )

    return {
        "out_dir": str(dst),
        "ursspk01": {"bin": str(ecapa_bin), "json": str(ecapa_json), "bytes": ecapa_meta["file_size_bytes"]},
        "voxspk01": {"bin": str(vox_bin), "json": str(vox_json), "bytes": vox_meta["file_size_bytes"]},
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Ursula Unified Speech + Speaker Cloning PyTorch (CUDA/MPS/CPU) Trainer"
    )
    p.add_argument("--mode", choices=["speaker", "speech", "all"], default="speaker")
    p.add_argument(
        "--export-parity-fixture",
        type=str,
        default="",
        help="Write tiny deterministic ursspk01_fixture.{bin,json} & voxspk01_fixture.{bin,json} to DIR and exit",
    )

    # Device / precision / checkpointing
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    p.add_argument("--bf16", action="store_true", help="Enable bfloat16 autocast (loss/export remain FP32)")
    p.add_argument("--resume", type=str, default="", help="Resume from .pt checkpoint or .bin weights")
    p.add_argument("--init-bin", type=str, default="", help="Optional initial URSSPK01/VOXSPK01 .bin")
    p.add_argument("--out-name", type=str, default="", help="Optional override output .bin filename")

    # Data inputs
    p.add_argument("--speech-dirs", type=str, default="", help="Comma-separated 48 kHz dry speech WAV dirs")
    p.add_argument("--shard-manifest", type=str, default="", help="SHARD_SCHEMA.json WebDataset .tar manifest")
    p.add_argument("--speech-manifest", type=str, default="", help="JSON/JSONL manifest for speech training")
    p.add_argument("--cache-dir", type=str, default="", help="Optional disk NPZ feature cache directory")
    p.add_argument("--max-clips", type=int, default=0, help="Optional cap on shard clips (0=all)")
    p.add_argument(
        "--allow-sr-resample",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resample non-48 kHz WAVs to 48 kHz instead of skipping (default: on)",
    )

    # Model / Training hyperparams (Stage C3 safe defaults: 128-mel, prosody-only,
    # forced alignment required, real C1 speaker embedding required; acoustic 128-mel
    # uses Flow matching in scripts/train_speech_flow_128_overfit.py)
    p.add_argument(
        "--n-mels",
        type=int,
        default=None,
        choices=[80, 128],
        help="Default: 80 for --mode speaker (the only size the aligner and engine accept), else 128",
    )
    p.add_argument(
        "--tokens",
        choices=["auto", "phone", "frame"],
        default="auto",
        help="What one step of the speech model is: a spoken sound (as when it speaks) or a 5 ms frame. "
        "auto = phone, except for clips without alignment or when its mel head is trained too",
    )
    p.add_argument("--max-phones", type=int, default=160, help="Longest line in sounds for --tokens phone")
    p.add_argument(
        "--prosody-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train VOXSPK01 on duration/log_f0/vuv/energy only (default: on, mel_loss_weight=0.0)",
    )
    p.add_argument(
        "--mel-loss-weight",
        type=float,
        default=None,
        help="Weight on VOXSPK01 L1 mel loss (default: 0.0 when --prosody-only, else 10.0)",
    )
    p.add_argument(
        "--require-aligned",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail fast if any entry lacks aligned frame/phone/TextGrid/MFA-JSON targets (default: on)",
    )
    p.add_argument(
        "--require-speaker-emb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail fast if any entry lacks a real 256-d speaker_emb (default: on)",
    )
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--crop-frames", type=int, default=96)
    p.add_argument("--lr-speaker", type=float, default=1e-3)
    p.add_argument("--lr-speech", type=float, default=5e-4)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default=str(SCRIPT_DIR.parent / "models"))
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.export_parity_fixture:
        res = export_parity_fixtures(args.export_parity_fixture)
        print(json.dumps(res, indent=2), flush=True)
        return 0

    device = resolve_device(args.device)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    rng = np.random.default_rng(int(args.seed))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    resume_path = Path(args.resume) if args.resume else None
    modes = ["speaker", "speech"] if args.mode == "all" else [args.mode]
    speaker_mels = args.n_mels or DEFAULT_SPEECH_MELS
    args.n_mels = args.n_mels or DEFAULT_UNIFIED_MELS
    reports: List[Dict[str, Any]] = []

    for m in modes:
        if m == "speaker":
            parts: List[Dict[str, Any]] = []
            if args.speech_dirs.strip():
                dirs = [Path(s.strip()) for s in args.speech_dirs.split(",") if s.strip()]
                parts.append(
                    _build_speaker_dataset_from_dirs(
                        dirs,
                        n_mels=speaker_mels,
                        cache_dir=cache_dir,
                        resample=bool(args.allow_sr_resample),
                    )
                )
            if args.shard_manifest.strip():
                tars = _resolve_shard_tar_paths(Path(args.shard_manifest))
                if not tars:
                    raise RuntimeError(f"No .tar shards found in {args.shard_manifest}")
                parts.append(
                    _load_records_from_tar_shards(
                        tars,
                        n_mels=speaker_mels,
                        max_clips=args.max_clips,
                        resample=bool(args.allow_sr_resample),
                    )
                )
            if args.speech_manifest.strip() and args.mode == "speaker":
                parts.append(_build_speaker_dataset_from_manifest(Path(args.speech_manifest), n_mels=speaker_mels, cache_dir=cache_dir))
            if not parts:
                raise ValueError(
                    "--speech-manifest, --speech-dirs or --shard-manifest is required for --mode speaker"
                )
            data = _merge_speaker_datasets(parts, cache_dir=cache_dir)

            n_fft, fmin, fmax = _get_mel_spec_params(speaker_mels)
            print(
                f"[config] mode=speaker n_mels={speaker_mels} n_fft={n_fft} "
                f"fmin={fmin} fmax={fmax} hop={HOP_LENGTH} sr={SAMPLE_RATE}",
                flush=True,
            )
            init_bin = args.init_bin or (
                str(resume_path) if resume_path is not None and resume_path.suffix == ".bin" else ""
            )
            if init_bin:
                enc = load_ursspk01_bin(init_bin, device=device)
                if enc.n_mels != speaker_mels:
                    raise ValueError(
                        f"URSSPK01 init binary n_mels={enc.n_mels} mismatches --n-mels={speaker_mels}"
                    )
            else:
                enc = EcapaTinyTorch(n_mels=speaker_mels).to(device)
            aam = AAMSoftmaxLossTorch(enc.emb_dim, max(2, int(data["num_speakers"]))).to(device)

            out_name = args.out_name or "ursula_ecapa_tiny.bin"
            rep = train_speaker_encoder(
                enc,
                aam,
                _make_speaker_batch_fn(data, args.batch_size, args.crop_frames, rng),
                steps=args.steps,
                lr=args.lr_speaker,
                log_every=args.log_every,
                out_bin=out_dir / out_name,
                device=device,
                use_bf16=bool(args.bf16),
                resume_ckpt=resume_path if (resume_path and resume_path.suffix in (".pt", ".pth")) else None,
                save_ckpt_path=out_dir / f"{Path(out_name).stem}.pt" if resume_path else None,
            )
            reports.append(rep)

        elif m == "speech":
            speech_entries: List[Dict[str, Any]] = []
            if args.speech_manifest.strip():
                sm_path = Path(args.speech_manifest)
                if _is_shard_manifest_json(sm_path):
                    tars = _resolve_shard_tar_paths(sm_path)
                    if not tars:
                        raise RuntimeError(f"No .tar shards found in {args.speech_manifest}")
                    speech_entries.extend(
                        _extract_speech_entries_from_tar_shards(
                            tars, cache_dir=cache_dir, max_clips=args.max_clips
                        )
                    )
                else:
                    scan = scan_manifest_guard(sm_path)
                    speech_entries.extend(scan["train"])
            if args.shard_manifest.strip():
                tars = _resolve_shard_tar_paths(Path(args.shard_manifest))
                if not tars:
                    raise RuntimeError(f"No .tar shards found in {args.shard_manifest}")
                speech_entries.extend(
                    _extract_speech_entries_from_tar_shards(
                        tars, cache_dir=cache_dir, max_clips=args.max_clips
                    )
                )
            if not args.speech_manifest.strip() and not args.shard_manifest.strip():
                raise ValueError("--speech-manifest or --shard-manifest is required for --mode speech")
            if not speech_entries:
                raise RuntimeError("No training entries left after filtering exclusions")

            eff_mel_w = (
                float(args.mel_loss_weight)
                if args.mel_loss_weight is not None
                else (0.0 if args.prosody_only else 10.0)
            )
            tokens = args.tokens
            if tokens == "auto":
                tokens = "phone" if eff_mel_w == 0.0 and args.require_aligned else "frame"
            if tokens == "phone" and eff_mel_w > 0.0:
                raise ValueError("The mel head can only be trained with --tokens frame")
            n_fft, fmin, fmax = _get_mel_spec_params(args.n_mels)
            print(
                f"[config] mode=speech tokens={tokens} n_mels={args.n_mels} n_fft={n_fft} "
                f"fmin={fmin} fmax={fmax} hop={HOP_LENGTH} sr={SAMPLE_RATE} "
                f"prosody_only={bool(args.prosody_only)} mel_loss_weight={eff_mel_w:.2f} "
                f"require_aligned={bool(args.require_aligned)} "
                f"require_speaker_emb={bool(args.require_speaker_emb)}",
                flush=True,
            )
            validate_speech_entries(
                speech_entries,
                require_aligned=bool(args.require_aligned),
                require_speaker_emb=bool(args.require_speaker_emb),
            )

            init_bin = args.init_bin or (
                str(resume_path) if resume_path is not None and resume_path.suffix == ".bin" else ""
            )
            if init_bin:
                sp_model = load_voxspk01_bin(init_bin, device=device)
                if sp_model.n_mels != args.n_mels:
                    raise ValueError(
                        f"VOXSPK01 init binary n_mels={sp_model.n_mels} mismatches --n-mels={args.n_mels}"
                    )
            else:
                sp_model = VoxSpeechProsodyTorch(n_mels=args.n_mels).to(device)

            if tokens == "phone":
                batch_fn = _make_phone_manifest_batch_fn(
                    speech_entries,
                    args.batch_size,
                    args.max_phones,
                    rng,
                    n_mels=args.n_mels,
                    require_speaker_emb=bool(args.require_speaker_emb),
                )
            else:
                batch_fn = _make_speech_manifest_batch_fn(
                    speech_entries,
                    args.batch_size,
                    args.crop_frames,
                    rng,
                    n_mels=args.n_mels,
                    resample=bool(args.allow_sr_resample),
                    require_aligned=bool(args.require_aligned),
                    require_speaker_emb=bool(args.require_speaker_emb),
                )
            out_name = args.out_name or "ursula_voxspeech_prosody.bin"
            rep = train_speech_prosody(
                sp_model,
                batch_fn,
                steps=args.steps,
                lr=args.lr_speech,
                log_every=args.log_every,
                out_bin=out_dir / out_name,
                device=device,
                use_bf16=bool(args.bf16),
                resume_ckpt=resume_path if (resume_path and resume_path.suffix in (".pt", ".pth")) else None,
                save_ckpt_path=out_dir / f"{Path(out_name).stem}.pt" if resume_path else None,
                mel_loss_weight=eff_mel_w,
                prosody_only=bool(args.prosody_only),
            )
            reports.append(rep)

    report_path = out_dir / f"ursula_uni_speech_cuda_{args.mode}_report.json"
    atomic_write_text(report_path, json.dumps({"reports": reports}, indent=2) + "\n")
    print(f"[done] Wrote report -> {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
