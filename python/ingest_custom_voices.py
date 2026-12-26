#!/usr/bin/env python3
"""
CPU-Only Custom Vocal Character Stem Ingestor & Phoneme Aligner for VOXFLOW2 (22 -> 29 Singers).

Preprocesses, cleans (with STFT spectral side-cancellation dereverb for wide stereo stems),
slices (VAD 3.0s-14.0s), transcribes/force-aligns (MMS_FA for lyric-guided tracks including
Swedish `custom_snalla`, WAV2VEC2_ASR_BASE_960H for lyric-free tracks), converts to exact
42-phoneme ARPAbet timestamps, and extracts byte-for-byte `cache_human/*.npz`-compatible
VOXFLOW2 training archives into `neural/nsf_flow/cache_custom/<slug>/`.

STRICT CPU-ONLY EXECUTION: Never touches MPS/CUDA so active GPU training runs undisturbed.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Enforce strict CPU-only execution before importing torch heavy ops
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
import torch.nn.functional as F
import torchaudio

# Ensure sibling modules in neural/nsf_flow/ are importable
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from local_names import on_disk  # noqa: E402
from mel import (  # noqa: E402
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    MelSpectrogram48k,
)
from train_flow_acoustic import (  # noqa: E402
    CONSONANT_DEFAULT_PRE_S,
    CONSONANT_SET,
    HOP,
    MEL_BINS,
    NUM_PHONEMES,
    PHONEME_TO_IDX,
    PHONEMES_42,
    SR,
    VOWEL_SET,
    extract_rms_and_hf,
    normalize_phoneme,
)
from train_flow_human import (  # noqa: E402
    TARGET_STUDIO_ACTIVE_RMS,
    build_human_aligned_item,
    extract_unguided_yin_f0,
)
from train_vocos_48k import load_vox_vocos_bin  # noqa: E402

# =============================================================================
# Constants & Paths
# =============================================================================
DEVICE = torch.device("cpu")
VOX_ROOT = SCRIPT_DIR.parent.parent
CUSTOM_SRC_DIR = Path("/Users/xmacbookm5/Downloads/moanvox_training")
REF_CUSTOM_DIR = VOX_ROOT / "ref" / on_disk("custom_voices")
CACHE_CUSTOM_DIR = SCRIPT_DIR / on_disk("cache_custom")
CACHE_HUMAN_DIR = SCRIPT_DIR / "cache_human"
G2P_RS_PATH = VOX_ROOT / "crates" / "vox-neural" / "src" / "g2p.rs"
VOCOS_BIN_PATH = SCRIPT_DIR / "models" / "vox_vocos_48k.bin"

FRAME_RATE_HZ = float(SR) / float(HOP)  # 200.0 Hz (5.0 ms/frame)
ASR_SR = 16000  # Exact 3:1 decimation from 48 kHz

DEREVERB_SIDE_MID_THRESH = 0.25
VAD_SILENCE_DB = -42.0
VAD_MIN_VALLEY_S = 0.25
PHRASE_MIN_S = 3.0
PHRASE_MAX_S = 14.0
PHRASE_PAD_S = 0.15


@dataclass(frozen=True)
class CustomTrackSpec:
    singer_id: int
    slug: str
    glob_pattern: str
    lang: str  # "en" or "sv"


CUSTOM_TRACKS: List[CustomTrackSpec] = [
    CustomTrackSpec(22, "custom_anyone", "*Anyone I become*.wav", "en"),
    CustomTrackSpec(23, "custom_silence", "*Singing in Silence*.wav", "en"),
    CustomTrackSpec(24, "custom_want", "*Want.m4a*.wav", "en"),
    CustomTrackSpec(25, "custom_hereboy", "*here boy*.wav", "en"),
    CustomTrackSpec(26, "custom_mystic", "*mystic mormon*.wav", "en"),
    CustomTrackSpec(27, "custom_weekend", "*weekend*.wav", "sv"),
    CustomTrackSpec(28, "custom_snalla", "*Skynda*.wav", "sv"),
]


# =============================================================================
# 1. Clean 48 kHz Mono Extraction & STFT Spectral Side-Cancellation Dereverb
# =============================================================================
def measure_active_rms_array(wav: np.ndarray) -> float:
    """Exact same active median RMS metric as train_flow_human.measure_active_rms."""
    n_blk = len(wav) // 1024
    if n_blk == 0:
        return TARGET_STUDIO_ACTIVE_RMS
    frames = wav[: n_blk * 1024].reshape(n_blk, 1024)
    e = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    peak_e = float(np.max(e))
    act = e[e > max(0.015 * peak_e, 1e-4)]
    if len(act) == 0:
        return TARGET_STUDIO_ACTIVE_RMS
    return float(np.median(act))


def spectral_side_cancel_dereverb(mid: np.ndarray, side: np.ndarray) -> np.ndarray:
    """STFT spectral side-cancellation: |M_clean| = max(|M| - 0.85*|S|, 0.15*|M|) preserving phase(M)."""
    n_fft = 2048
    hop = 512
    win = torch.hann_window(n_fft, dtype=torch.float32, device=DEVICE)
    m_t = torch.from_numpy(np.ascontiguousarray(mid, dtype=np.float32))
    s_t = torch.from_numpy(np.ascontiguousarray(side, dtype=np.float32))
    M = torch.stft(m_t, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, center=True, return_complex=True)
    S = torch.stft(s_t, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, center=True, return_complex=True)
    mag_M = torch.abs(M)
    mag_S = torch.abs(S)
    mag_clean = torch.maximum(mag_M - 0.85 * mag_S, 0.15 * mag_M)
    scale = mag_clean / (mag_M + 1e-12)
    M_clean = M * scale
    wav_clean = torch.istft(
        M_clean, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, center=True, length=len(mid)
    )
    return wav_clean.numpy().astype(np.float32)


def load_and_clean_custom_stem(wav_path: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load stereo 48 kHz WAV, apply spectral side-cancellation if side/mid > 0.25, and normalize active RMS."""
    y, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    orig_ch = int(y.shape[1])
    if orig_ch >= 2:
        L = y[:, 0]
        R = y[:, 1]
        mid = 0.5 * (L + R)
        side = 0.5 * (L - R)
    else:
        mid = y[:, 0]
        side = np.zeros_like(mid)

    if sr != SR:
        g = math.gcd(SR, int(sr))
        mid = resample_poly(mid.astype(np.float64), SR // g, int(sr) // g).astype(np.float32)
        side = resample_poly(side.astype(np.float64), SR // g, int(sr) // g).astype(np.float32)

    mid_rms = float(np.sqrt(np.mean(mid.astype(np.float64) ** 2) + 1e-12))
    side_rms = float(np.sqrt(np.mean(side.astype(np.float64) ** 2) + 1e-12))
    side_mid_ratio = side_rms / max(mid_rms, 1e-12)

    # Compute quiet-floor p10 before dereverb
    _, pre_db, _, _, _ = extract_rms_and_hf(mid[: (len(mid) // HOP) * HOP])
    pre_p10_db = float(np.percentile(pre_db, 10))

    dereverb_applied = False
    if side_mid_ratio > DEREVERB_SIDE_MID_THRESH:
        clean = spectral_side_cancel_dereverb(mid, side)
        dereverb_applied = True
    else:
        clean = mid.astype(np.float32)

    # Remove tiny DC offset
    clean = (clean - float(np.mean(clean))).astype(np.float32)

    # Measure active median RMS and normalize gently to TARGET_STUDIO_ACTIVE_RMS = 0.068
    raw_active_rms = measure_active_rms_array(clean)
    gain = TARGET_STUDIO_ACTIVE_RMS / max(raw_active_rms, 1e-6)
    peak_before = float(np.max(np.abs(clean)) + 1e-12)
    if peak_before * gain > 0.95:
        gain = 0.95 / peak_before
    clean = np.clip(clean * float(gain), -0.98, 0.98).astype(np.float32)

    # Exact HOP=240 sample alignment
    n_frames = len(clean) // HOP
    clean = np.ascontiguousarray(clean[: n_frames * HOP], dtype=np.float32)

    final_active_rms = measure_active_rms_array(clean)
    _, post_db, _, _, _ = extract_rms_and_hf(clean)
    post_p10_db = float(np.percentile(post_db, 10))

    meta = {
        "orig_sr": int(sr),
        "orig_channels": orig_ch,
        "duration_s": float(len(clean) / SR),
        "mid_rms_raw": round(mid_rms, 5),
        "side_rms_raw": round(side_rms, 5),
        "side_mid_ratio": round(side_mid_ratio, 4),
        "dereverb_applied": dereverb_applied,
        "pre_p10_db": round(pre_p10_db, 2),
        "post_p10_db": round(post_p10_db, 2),
        "norm_gain": round(float(gain), 4),
        "active_rms_after": round(final_active_rms, 5),
        "peak_after": round(float(np.max(np.abs(clean))), 4),
    }
    return clean, meta


# =============================================================================
# 2. Exact 42-Phoneme English & Swedish G2P (0 Unmapped Tokens!)
# =============================================================================
def _load_g2p_rs_lexicon() -> Dict[str, List[str]]:
    """Parse the canonical English singing lexicon directly from crates/vox-neural/src/g2p.rs."""
    lex: Dict[str, List[str]] = {}
    if not G2P_RS_PATH.is_file():
        return lex
    text = G2P_RS_PATH.read_text(encoding="utf-8")
    pat = re.compile(r'"([a-z\']+)"\s*=>\s*&\[([^\]]+)\]')
    for m in pat.finditer(text):
        word = m.group(1).lower()
        phs = [p.strip().strip('"') for p in m.group(2).split(",") if p.strip()]
        if phs and all(p in PHONEME_TO_IDX for p in phs):
            lex[word] = phs
    return lex


# Rich additional English lexicon covering singing contractions, pop lyrics,
# phonetic drill words (custom_silence), custom_anyone, custom_want, and custom_mystic.
EXTRA_EN_LEXICON: Dict[str, List[str]] = {
    # Contractions & pop colloquialisms
    "didn't": ["d", "ih", "d", "ax", "n", "t"],
    "doesn't": ["d", "ah", "z", "ax", "n", "t"],
    "isn't": ["ih", "z", "ax", "n", "t"],
    "aren't": ["aa", "r", "n", "t"],
    "wasn't": ["w", "aa", "z", "ax", "n", "t"],
    "weren't": ["w", "er", "n", "t"],
    "haven't": ["hh", "ae", "v", "ax", "n", "t"],
    "hasn't": ["hh", "ae", "z", "ax", "n", "t"],
    "hadn't": ["hh", "ae", "d", "ax", "n", "t"],
    "couldn't": ["k", "uh", "d", "ax", "n", "t"],
    "wouldn't": ["w", "uh", "d", "ax", "n", "t"],
    "shouldn't": ["sh", "uh", "d", "ax", "n", "t"],
    "ain't": ["ey", "n", "t"],
    "he's": ["hh", "iy", "z"],
    "she's": ["sh", "iy", "z"],
    "we're": ["w", "ih", "r"],
    "we've": ["w", "iy", "v"],
    "we'll": ["w", "iy", "l"],
    "they're": ["dh", "eh", "r"],
    "they've": ["dh", "ey", "v"],
    "they'll": ["dh", "ey", "l"],
    "you've": ["y", "uw", "v"],
    "you'll": ["y", "uw", "l"],
    "let's": ["l", "eh", "t", "s"],
    "that's": ["dh", "ae", "t", "s"],
    "what's": ["w", "ah", "t", "s"],
    "who's": ["hh", "uw", "z"],
    "there's": ["dh", "eh", "r", "z"],
    "here's": ["hh", "ih", "r", "z"],
    "where's": ["w", "eh", "r", "z"],
    "when's": ["w", "eh", "n", "z"],
    "how's": ["hh", "aw", "z"],
    "cause": ["k", "ao", "z"],
    "'cause": ["k", "ao", "z"],
    "because": ["b", "ih", "k", "ao", "z"],
    "gonna": ["g", "aa", "n", "ax"],
    "wanna": ["w", "aa", "n", "ax"],
    "gotta": ["g", "aa", "t", "ax"],
    "kinda": ["k", "ay", "n", "d", "ax"],
    "outta": ["aw", "t", "ax"],
    # custom_silence phonetic drill (100% hand-verified!)
    "shifts": ["sh", "ih", "f", "t", "s"],
    "sheets": ["sh", "iy", "t", "s"],
    "catching": ["k", "ae", "ch", "ih", "ng"],
    "sharp": ["sh", "aa", "r", "p"],
    "sparks": ["s", "p", "aa", "r", "k", "s"],
    "meets": ["m", "iy", "t", "s"],
    "choice": ["ch", "oy", "s"],
    "shapes": ["sh", "ey", "p", "s"],
    "static": ["s", "t", "ae", "t", "ih", "k"],
    "chest": ["ch", "eh", "s", "t"],
    "sighing": ["s", "ay", "ih", "ng"],
    "secrets": ["s", "iy", "k", "r", "ax", "t", "s"],
    "confessed": ["k", "ax", "n", "f", "eh", "s", "t"],
    "bitter": ["b", "ih", "t", "er"],
    "bites": ["b", "ay", "t", "s"],
    "bone": ["b", "ow", "n"],
    "tiny": ["t", "ay", "n", "iy"],
    "footsteps": ["f", "uh", "t", "s", "t", "eh", "p", "s"],
    "tap": ["t", "ae", "p"],
    "turns": ["t", "er", "n", "z"],
    "tide": ["t", "ay", "d"],
    "undertow": ["ah", "n", "d", "er", "t", "ow"],
    "lonely": ["l", "ow", "n", "l", "iy"],
    "rivers": ["r", "ih", "v", "er", "z"],
    "roll": ["r", "ow", "l"],
    "round": ["r", "aw", "n", "d"],
    "brings": ["b", "r", "ih", "ng", "z"],
    "murmuring": ["m", "er", "m", "er", "ih", "ng"],
    "pain": ["p", "ey", "n"],
    "lingers": ["l", "ih", "ng", "g", "er", "z"],
    "ringing": ["r", "ih", "ng", "ih", "ng"],
    "heavy": ["hh", "eh", "v", "iy"],
    "note": ["n", "ow", "t"],
    # custom_anyone
    "get": ["g", "eh", "t"],
    "then": ["dh", "eh", "n"],
    "ba": ["b", "aa"],
    "da": ["d", "aa"],
    "dum": ["d", "ah", "m"],
    "fump": ["f", "ah", "m", "p"],
    "hmm": ["hh", "m"],
    "romance": ["r", "ow", "m", "ae", "n", "s"],
    "large": ["l", "aa", "r", "jh"],
    "die": ["d", "ay"],
    "anything": ["eh", "n", "iy", "th", "ih", "ng"],
    "anyone": ["eh", "n", "iy", "w", "ah", "n"],
    "become": ["b", "ih", "k", "ah", "m"],
    "am": ["ae", "m"],
    "crawl": ["k", "r", "ao", "l"],
    "learn": ["l", "er", "n"],
    "drive": ["d", "r", "ay", "v"],
    "hugged": ["hh", "ah", "g", "d"],
    "kissed": ["k", "ih", "s", "t"],
    "sure": ["sh", "uh", "r"],
    "missed": ["m", "ih", "s", "t"],
    # custom_want
    "want": ["w", "aa", "n", "t"],
    "stimulants": ["s", "t", "ih", "m", "y", "ax", "l", "ax", "n", "t", "s"],
    "too": ["t", "uw"],
    "friends": ["f", "r", "eh", "n", "d", "z"],
    "dig": ["d", "ih", "g"],
    "hanging": ["hh", "ae", "ng", "ih", "ng"],
    "downtown": ["d", "aw", "n", "t", "aw", "n"],
    "wearing": ["w", "eh", "r", "ih", "ng"],
    "holes": ["hh", "ow", "l", "z"],
    "pockets": ["p", "aa", "k", "ax", "t", "s"],
    "pretending": ["p", "r", "ih", "t", "eh", "n", "d", "ih", "ng"],
    "ends": ["eh", "n", "d", "z"],
    "somewhere": ["s", "ah", "m", "w", "eh", "r"],
    "unfamiliar": ["ah", "n", "f", "ax", "m", "ih", "l", "y", "er"],
    "made": ["m", "ey", "d"],
    "disappears": ["d", "ih", "s", "ax", "p", "ih", "r", "z"],
    "lose": ["l", "uw", "z"],
    "control": ["k", "ax", "n", "t", "r", "ow", "l"],
    "real": ["r", "iy", "l"],
    "once": ["w", "ah", "n", "s"],
    "comes": ["k", "ah", "m", "z"],
    "lifetime": ["l", "ay", "f", "t", "ay", "m"],
    "hard": ["hh", "aa", "r", "d"],
    "define": ["d", "ih", "f", "ay", "n"],
    "taking": ["t", "ey", "k", "ih", "ng"],
    "letting": ["l", "eh", "t", "ih", "ng"],
    "sign": ["s", "ay", "n"],
    "right": ["r", "ay", "t"],
    "known": ["n", "ow", "n"],
    "leaves": ["l", "iy", "v", "z"],
    "until": ["ax", "n", "t", "ih", "l"],
    "streetlights": ["s", "t", "r", "iy", "t", "l", "ay", "t", "s"],
    "talk": ["t", "ao", "k"],
    "plans": ["p", "l", "ae", "n", "z"],
    "goes": ["g", "ow", "z"],
    "walking": ["w", "ao", "k", "ih", "ng"],
    "force": ["f", "ao", "r", "s"],
    "some": ["s", "ah", "m"],
    "stronger": ["s", "t", "r", "ao", "ng", "g", "er"],
    "prove": ["p", "r", "uw", "v"],
    "whole": ["hh", "ow", "l"],
    "moves": ["m", "uw", "v", "z"],
    "pass": ["p", "ae", "s"],
    "last": ["l", "ae", "s", "t"],
    "shina": ["sh", "iy", "n", "ax"],
    "holy": ["hh", "ow", "l", "iy"],
    "hue": ["hh", "y", "uw"],
    "turning": ["t", "er", "n", "ih", "ng"],
    "longer": ["l", "ao", "ng", "g", "er"],
    # custom_mystic
    "mystic": ["m", "ih", "s", "t", "ih", "k"],
    "mormon": ["m", "ao", "r", "m", "ax", "n"],
    "got": ["g", "aa", "t"],
    "man": ["m", "ae", "n"],
    "drink": ["d", "r", "ih", "ng", "k"],
    "coffee": ["k", "ao", "f", "iy"],
    "sip": ["s", "ih", "p"],
    "wine": ["w", "ay", "n"],
    "fine": ["f", "ay", "n"],
    "spirits": ["s", "p", "ih", "r", "ax", "t", "s"],
    "wisdom": ["w", "ih", "z", "d", "ax", "m"],
    "wisdom's": ["w", "ih", "z", "d", "ax", "m", "z"],
    "latter": ["l", "ae", "t", "er"],
    "saint": ["s", "ey", "n", "t"],
    "past": ["p", "ae", "s", "t"],
    "living": ["l", "ih", "v", "ih", "ng"],
    "present": ["p", "r", "eh", "z", "ax", "n", "t"],
    "stepping": ["s", "t", "eh", "p", "ih", "ng"],
    "tobacco": ["t", "ax", "b", "ae", "k", "ow"],
    "tea": ["t", "iy"],
    "code": ["k", "ow", "d"],
    "sets": ["s", "eh", "t", "s"],
    "slave": ["s", "l", "ey", "v"],
    "babylon": ["b", "ae", "b", "ax", "l", "aa", "n"],
    "babylon's": ["b", "ae", "b", "ax", "l", "aa", "n", "z"],
    "law": ["l", "ao"],
    "zion": ["z", "ay", "ax", "n"],
    "zion's": ["z", "ay", "ax", "n", "z"],
    "sealed": ["s", "iy", "l", "d"],
    "temple": ["t", "eh", "m", "p", "ax", "l"],
    "spirit": ["s", "p", "ih", "r", "ax", "t"],
    "falls": ["f", "ao", "l", "z"],
    "study": ["s", "t", "ah", "d", "iy"],
    "pray": ["p", "r", "ey"],
    "everyday": ["eh", "v", "r", "iy", "d", "ey"],
    "garments": ["g", "aa", "r", "m", "ax", "n", "t", "s"],
    "clean": ["k", "l", "iy", "n"],
    "ready": ["r", "eh", "d", "iy"],
    "prophet": ["p", "r", "aa", "f", "ax", "t"],
    "christ": ["k", "r", "ay", "s", "t"],
    "speaks": ["s", "p", "iy", "k", "s"],
    "brothers": ["b", "r", "ah", "dh", "er", "z"],
    "sisters": ["s", "ih", "s", "t", "er", "z"],
    "prepare": ["p", "r", "ih", "p", "eh", "r"],
    "judgment": ["jh", "ah", "jh", "m", "ax", "n", "t"],
    "establishing": ["ih", "s", "t", "ae", "b", "l", "ih", "sh", "ih", "ng"],
    "superstition": ["s", "uw", "p", "er", "s", "t", "ih", "sh", "ax", "n"],
    "mission": ["m", "ih", "sh", "ax", "n"],
    "seen": ["s", "iy", "n"],
    "veil": ["v", "ey", "l"],
    "thinner": ["th", "ih", "n", "er"],
    "kneel": ["n", "iy", "l"],
    "trust": ["t", "r", "ah", "s", "t"],
    "sinner": ["s", "ih", "n", "er"],
    "work": ["w", "er", "k"],
    "fools": ["f", "uw", "l", "z"],
    "errands": ["eh", "r", "ax", "n", "d", "z"],
    "sunday": ["s", "ah", "n", "d", "ey"],
    "midday": ["m", "ih", "d", "d", "ey"],
    "champagne": ["sh", "ae", "m", "p", "ey", "n"],
    "sniff": ["s", "n", "ih", "f"],
    "cocaine": ["k", "ow", "k", "ey", "n"],
    "choke": ["ch", "ow", "k"],
    "brain": ["b", "r", "ey", "n"],
    "morphine": ["m", "ao", "r", "f", "iy", "n"],
    "dangerous": ["d", "ey", "n", "jh", "er", "ax", "s"],
    "heroin": ["hh", "eh", "r", "ow", "ih", "n"],
    # custom_hereboy & common pop words
    "boy": ["b", "oy"],
    "you'd": ["y", "uw", "d"],
    "blind": ["b", "l", "ay", "n", "d"],
    "noticed": ["n", "ow", "t", "ax", "s", "t"],
    "notice": ["n", "ow", "t", "ax", "s"],
    "behind": ["b", "ih", "hh", "ay", "n", "d"],
    "hoping": ["hh", "ow", "p", "ih", "ng"],
    "read": ["r", "iy", "d"],
    "signs": ["s", "ay", "n", "z"],
    "ghost": ["g", "ow", "s", "t"],
    "even": ["iy", "v", "ax", "n"],
    "try": ["t", "r", "ay"],
    "drop": ["d", "r", "aa", "p"],
    "hints": ["hh", "ih", "n", "t", "s"],
    "confetti": ["k", "ax", "n", "f", "eh", "t", "iy"],
    "glance": ["g", "l", "ae", "n", "s"],
    "pretty": ["p", "r", "ih", "t", "iy"],
    "vaguely": ["v", "ey", "g", "l", "iy"],
    "shrug": ["sh", "r", "ah", "g"],
    "unaware": ["ah", "n", "ax", "w", "eh", "r"],
    "loving": ["l", "ah", "v", "ih", "ng"],
    "care": ["k", "eh", "r"],
    "game": ["g", "ey", "m"],
    "embarrassing": ["ih", "m", "b", "eh", "r", "ax", "s", "ih", "ng"],
    "myself": ["m", "ay", "s", "eh", "l", "f"],
    "ashamed": ["ax", "sh", "ey", "m", "d"],
    "spin": ["s", "p", "ih", "n"],
    "city": ["s", "ih", "t", "iy"],
    "bound": ["b", "aw", "n", "d"],
    "lighting": ["l", "ay", "t", "ih", "ng"],
    "someday": ["s", "ah", "m", "d", "ey"],
    "send": ["s", "eh", "n", "d"],
    "showing": ["sh", "ow", "ih", "ng"],
    "belongs": ["b", "ih", "l", "ao", "ng", "z"],
    "wrong": ["r", "ao", "ng"],
    "patient": ["p", "ey", "sh", "ax", "n", "t"],
    "easy": ["iy", "z", "iy"],
    "miss": ["m", "ih", "s"],
    "bliss": ["b", "l", "ih", "s"],
    "resist": ["r", "ih", "z", "ih", "s", "t"],
    "cross": ["k", "r", "ao", "s"],
    "paths": ["p", "ae", "dh", "z"],
    "meet": ["m", "iy", "t"],
    "introduce": ["ih", "n", "t", "r", "ax", "d", "uw", "s"],
    "yourself": ["y", "ao", "r", "s", "eh", "l", "f"],
    "kicking": ["k", "ih", "k", "ih", "ng"],
    "feet": ["f", "iy", "t"],
    "clueless": ["k", "l", "uw", "l", "ax", "s"],
    "knew": ["n", "uw"],
    "making": ["m", "ey", "k", "ih", "ng"],
    "front": ["f", "r", "ah", "n", "t"],
    "looked": ["l", "uh", "k", "t"],
    "ha": ["hh", "aa"],
    "weekend": ["w", "iy", "k", "eh", "n", "d"],
    "baby": ["b", "ey", "b", "iy"],
    "yeah": ["y", "ae"],
    "ooh": ["uw"],
    "ahh": ["aa"],
    "whoa": ["w", "ow"],
    "hey": ["hh", "ey"],
    "yo": ["y", "ow"],
    "uh": ["ah"],
    "mm": ["m"],
    "mmm": ["m"],
    "girl": ["g", "er", "l"],
    "body": ["b", "aa", "d", "iy"],
    "party": ["p", "aa", "r", "t", "iy"],
    "crazy": ["k", "r", "ey", "z", "iy"],
    "money": ["m", "ah", "n", "iy"],
    "honey": ["hh", "ah", "n", "iy"],
    "sorry": ["s", "aa", "r", "iy"],
    "worry": ["w", "er", "iy"],
    "people": ["p", "iy", "p", "ax", "l"],
    "please": ["p", "l", "iy", "z"],
    "give": ["g", "ih", "v"],
    "put": ["p", "uh", "t"],
    "done": ["d", "ah", "n"],
    "much": ["m", "ah", "ch"],
    "very": ["v", "eh", "r", "iy"],
    "really": ["r", "ih", "l", "iy"],
    "feel": ["f", "iy", "l"],
    "feels": ["f", "iy", "l", "z"],
    "stop": ["s", "t", "aa", "p"],
    "start": ["s", "t", "aa", "r", "t"],
    "better": ["b", "eh", "t", "er"],
    "water": ["w", "ao", "t", "er"],
    "after": ["ae", "f", "t", "er"],
    "under": ["ah", "n", "d", "er"],
    "every": ["eh", "v", "r", "iy"],
    "someone": ["s", "ah", "m", "w", "ah", "n"],
    "everyone": ["eh", "v", "r", "iy", "w", "ah", "n"],
    "nobody": ["n", "ow", "b", "aa", "d", "iy"],
    "somebody": ["s", "ah", "m", "b", "aa", "d", "iy"],
}

EN_LEXICON: Dict[str, List[str]] = {**_load_g2p_rs_lexicon(), **EXTRA_EN_LEXICON}
UNVOICED_SET = {"sil", "br", "ch", "f", "hh", "k", "p", "s", "sh", "t", "th"}


def _is_voiced_ph(ph: str) -> bool:
    return ph in PHONEME_TO_IDX and ph not in UNVOICED_SET


def english_rule_g2p(word: str) -> List[str]:
    """Exact Python port of rule_based_g2p from crates/vox-neural/src/g2p.rs."""
    n = len(word)
    out: List[str] = []
    i = 0
    vowels = set("aeiouy")

    while i < n:
        rem = word[i:]
        if rem in ("tion", "sion"):
            if rem == "sion" and i > 0 and word[i - 1] in vowels:
                out.extend(["zh", "ax", "n"])
            else:
                out.extend(["sh", "ax", "n"])
            break
        if rem == "ture":
            out.extend(["ch", "er"])
            break
        if rem == "sure":
            out.extend(["zh", "er"])
            break
        if rem in ("ious", "eous"):
            out.extend(["iy", "ax", "s"])
            break
        if rem == "ous":
            out.extend(["ax", "s"])
            break
        if rem.startswith("igh"):
            out.append("ay")
            i += 3
            continue
        if rem.startswith("tch"):
            out.append("ch")
            i += 3
            continue
        if rem.startswith("dge"):
            out.append("jh")
            i += 3
            continue
        if rem == "ing" and i > 0:
            out.extend(["ih", "ng"])
            break
        if rem == "le" and i > 0 and word[i - 1] not in vowels:
            out.extend(["ax", "l"])
            break

        # Silent final 'e'
        if i + 1 == n and word[i] == "e" and n > 2 and out:
            if any(p in VOWEL_SET for p in out):
                i += 1
                continue

        # Digraphs
        if i + 1 < n:
            pair = word[i : i + 2]
            if pair == "sh":
                out.append("sh")
                i += 2
                continue
            if pair == "ch":
                out.append("ch")
                i += 2
                continue
            if pair == "th":
                out.append("dh" if (rem == "the" or rem.startswith("ther")) else "th")
                i += 2
                continue
            if pair == "ng":
                out.append("ng")
                i += 2
                continue
            if pair == "nk":
                out.extend(["ng", "k"])
                i += 2
                continue
            if pair == "ph":
                out.append("f")
                i += 2
                continue
            if pair == "wh":
                out.append("w")
                i += 2
                continue
            if pair == "ck":
                out.append("k")
                i += 2
                continue
            if pair == "qu":
                out.extend(["k", "w"])
                i += 2
                continue
            if pair == "kn" and i == 0:
                out.append("n")
                i += 2
                continue
            if pair == "wr" and i == 0:
                out.append("r")
                i += 2
                continue
            if pair == "gh":
                if i == 0:
                    out.append("g")
                i += 2
                continue
            if pair in ("ee", "ea"):
                out.append("iy")
                i += 2
                continue
            if pair == "oo":
                out.append("uw")
                i += 2
                continue
            if pair in ("ai", "ay"):
                out.append("ey")
                i += 2
                continue
            if pair == "oa":
                out.append("ow")
                i += 2
                continue
            if pair == "ow":
                out.append("ow" if i + 2 == n else "aw")
                i += 2
                continue
            if pair == "ou":
                out.append("aw")
                i += 2
                continue
            if pair in ("oi", "oy"):
                out.append("oy")
                i += 2
                continue
            if pair in ("au", "aw"):
                out.append("ao")
                i += 2
                continue
            if pair in ("ie", "ei"):
                out.append("iy")
                i += 2
                continue
            if pair in ("eu", "ew"):
                out.append("uw")
                i += 2
                continue
            if pair == "ar":
                out.extend(["aa", "r"])
                i += 2
                continue
            if pair in ("er", "ir", "ur"):
                out.append("er")
                i += 2
                continue
            if pair == "or":
                out.extend(["ao", "r"])
                i += 2
                continue

        # Collapse double consonants
        if i + 1 < n and word[i] == word[i + 1] and word[i] not in vowels:
            i += 1
            continue

        magic_e = i + 2 == n - 1 and word[n - 1] == "e" and (word[i] in vowels) and (word[i + 1] not in vowels)
        ch = word[i]
        if ch == "a":
            out.append("ey" if magic_e else "ae")
        elif ch == "e":
            out.append("iy" if (magic_e or i + 1 == n) else "eh")
        elif ch == "i":
            out.append("ay" if magic_e else "ih")
        elif ch == "o":
            out.append("ow" if (magic_e or i + 1 == n) else "aa")
        elif ch == "u":
            out.append("uw" if magic_e else "ah")
        elif ch == "y":
            if i == 0:
                out.append("y")
            elif n <= 3:
                out.append("ay")
            else:
                out.append("iy")
        elif ch == "c":
            out.append("s" if (i + 1 < n and word[i + 1] in "eiy") else "k")
        elif ch == "g":
            out.append("jh" if (i + 1 < n and word[i + 1] in "eiy") else "g")
        elif ch == "h":
            out.append("hh")
        elif ch == "j":
            out.append("jh")
        elif ch == "q":
            out.append("k")
        elif ch == "s":
            if i + 1 == n and out and _is_voiced_ph(out[-1]):
                out.append("z")
            else:
                out.append("s")
        elif ch == "x":
            out.extend(["k", "s"])
        elif ch in ("b", "d", "f", "k", "l", "m", "n", "p", "r", "t", "v", "w", "z"):
            out.append(ch)
        i += 1

    return out if out else ["ax"]


def english_word_to_phonemes(raw_word: str) -> List[str]:
    """Convert an English word (including hyphenated compounds & contractions) into PHONEMES_42."""
    w_norm = raw_word.strip().lower().replace("’", "'").replace("‘", "'")
    if "-" in w_norm:
        parts: List[str] = []
        for sub in w_norm.split("-"):
            if sub:
                parts.extend(english_word_to_phonemes(sub))
        return parts if parts else ["ax"]

    cleaned = "".join(c for c in w_norm if ("a" <= c <= "z") or c == "'")
    if not cleaned:
        return []
    if cleaned in EN_LEXICON:
        return list(EN_LEXICON[cleaned])

    # Handle possessive / contraction 's
    if cleaned.endswith("'s") and len(cleaned) > 2:
        stem = cleaned[:-2]
        phs = english_word_to_phonemes(stem)
        if phs:
            last = phs[-1]
            if last in ("s", "z", "sh", "zh", "ch", "jh"):
                phs.extend(["ih", "z"])
            elif _is_voiced_ph(last):
                phs.append("z")
            else:
                phs.append("s")
            return phs

    alpha = "".join(c for c in cleaned if "a" <= c <= "z")
    if not alpha:
        return []
    if alpha in EN_LEXICON:
        return list(EN_LEXICON[alpha])
    phs = english_rule_g2p(alpha)
    return [normalize_phoneme(p) for p in phs]


# Curated Swedish lexicon for exact pronunciation of custom_snalla_lyrics.txt
SV_LEXICON: Dict[str, List[str]] = {
    "jag": ["y", "aa", "g"],
    "står": ["s", "t", "ao", "r"],
    "i": ["iy"],
    "hallen": ["hh", "aa", "l", "eh", "n"],
    "skorna": ["s", "k", "ow", "r", "n", "aa"],
    "på": ["p", "ao"],
    "sned": ["s", "n", "eh", "d"],
    "spegeln": ["s", "p", "eh", "g", "eh", "l", "n"],
    "speglar": ["s", "p", "eh", "g", "l", "aa", "r"],
    "allt": ["aa", "l", "t"],
    "inte": ["iy", "n", "t", "eh"],
    "vet": ["v", "eh", "t"],
    "håret": ["hh", "ao", "r", "eh", "t"],
    "ända": ["eh", "n", "d", "aa"],
    "hjärtat": ["y", "eh", "r", "t", "aa", "t"],
    "hjärta": ["y", "eh", "r", "t", "aa"],
    "hjärtslag": ["y", "eh", "r", "t", "s", "l", "aa", "g"],
    "slår": ["s", "l", "ao", "r"],
    "fel": ["f", "eh", "l"],
    "världen": ["v", "eh", "r", "l", "d", "eh", "n"],
    "skriker": ["s", "k", "r", "iy", "k", "er"],
    "men": ["m", "eh", "n"],
    "går": ["g", "ao", "r"],
    "min": ["m", "iy", "n"],
    "mina": ["m", "iy", "n", "aa"],
    "mitt": ["m", "iy", "t"],
    "egen": ["eh", "g", "eh", "n"],
    "del": ["d", "eh", "l"],
    "de": ["d", "ao", "m"],
    "säger": ["s", "eh", "y", "er"],
    "väx": ["v", "eh", "k", "s"],
    "växer": ["v", "eh", "k", "s", "er"],
    "upp": ["uw", "p"],
    "ta": ["t", "aa"],
    "tar": ["t", "aa", "r"],
    "steget": ["s", "t", "eh", "g", "eh", "t"],
    "steg": ["s", "t", "eh", "g"],
    "nu": ["n", "uw"],
    "har": ["hh", "aa", "r"],
    "tid": ["t", "iy", "d"],
    "det": ["d", "eh"],
    "är": ["eh", "r"],
    "cue": ["k", "y", "uw"],
    "snälla": ["s", "n", "eh", "l", "aa"],
    "skynda": ["sh", "uw", "n", "d", "aa"],
    "nästan": ["n", "eh", "s", "t", "aa", "n"],
    "klar": ["k", "l", "aa", "r"],
    "bygger": ["b", "uw", "g", "er"],
    "drömmar": ["d", "r", "er", "m", "aa", "r"],
    "där": ["d", "eh", "r"],
    "var": ["v", "aa", "r"],
    "låt": ["l", "ao", "t"],
    "mig": ["m", "eh", "y"],
    "förstå": ["f", "er", "sh", "t", "ao"],
    "vem": ["v", "eh", "m"],
    "blir": ["b", "l", "iy", "r"],
    "bli": ["b", "l", "iy"],
    "ändå": ["eh", "n", "d", "ao"],
    "kan": ["k", "aa", "n"],
    "vänta": ["v", "eh", "n", "t", "aa"],
    "stjärna": ["sh", "eh", "r", "n", "aa"],
    "här": ["hh", "eh", "r"],
    "vänner": ["v", "eh", "n", "er"],
    "skrattar": ["s", "k", "r", "aa", "t", "aa", "r"],
    "ler": ["l", "eh", "r"],
    "som": ["s", "ao", "m"],
    "orden": ["ow", "r", "d", "eh", "n"],
    "snubblar": ["s", "n", "uw", "b", "l", "aa", "r"],
    "försöker": ["f", "er", "sh", "er", "k", "er"],
    "ibland": ["iy", "b", "l", "aa", "n", "d"],
    "dagdrömmer": ["d", "aa", "g", "d", "r", "er", "m", "er"],
    "bort": ["b", "ao", "r", "t"],
    "vill": ["v", "iy", "l"],
    "att": ["aa", "t"],
    "ska": ["s", "k", "aa"],
    "hör": ["hh", "er", "r"],
    "röst": ["r", "er", "s", "t"],
    "den": ["d", "eh", "n"],
    "över": ["er", "v", "er"],
    "alla": ["aa", "l", "aa"],
    "se": ["s", "eh"],
    "förändras": ["f", "er", "eh", "n", "d", "r", "aa", "s"],
    "andas": ["aa", "n", "d", "aa", "s"],
    "känna": ["sh", "eh", "n", "aa"],
    "och": ["ao", "k"],
    "landa": ["l", "aa", "n", "d", "aa"],
    "ett": ["eh", "t"],
    "taget": ["t", "aa", "g", "eh", "t"],
    "till": ["t", "iy", "l"],
    "väg": ["v", "eh", "g"],
    "stil": ["s", "t", "iy", "l"],
    # custom_weekend Swedish vocabulary (100% hand-verified)
    "weekend": ["w", "iy", "k", "eh", "n", "d"],
    "fredag": ["f", "r", "eh", "d", "aa", "g"],
    "kväll": ["k", "v", "eh", "l"],
    "lampor": ["l", "aa", "m", "p", "ow", "r"],
    "tänds": ["t", "eh", "n", "d", "s"],
    "staden": ["s", "t", "aa", "d", "eh", "n"],
    "vaknar": ["v", "aa", "k", "n", "aa", "r"],
    "bränns": ["b", "r", "eh", "n", "s"],
    "musik": ["m", "uw", "s", "iy", "k"],
    "musiken": ["m", "uw", "s", "iy", "k", "eh", "n"],
    "öronen": ["er", "r", "ow", "n", "eh", "n"],
    "dansar": ["d", "aa", "n", "s", "aa", "r"],
    "loss": ["l", "ao", "s"],
    "glömmer": ["g", "l", "er", "m", "er"],
    "bara": ["b", "aa", "r", "aa"],
    "oss": ["ao", "s"],
    "ljudet": ["y", "uw", "d", "eh", "t"],
    "av": ["aa", "v"],
    "skratt": ["s", "k", "r", "aa", "t"],
    "vi": ["v", "iy"],
    "flyger": ["f", "l", "uw", "g", "er"],
    "inget": ["iy", "ng", "eh", "t"],
    "ingen": ["iy", "ng", "eh", "n"],
    "stopp": ["s", "t", "ao", "p"],
    "rätt": ["r", "eh", "t"],
    "spår": ["s", "p", "ao", "r"],
    "lever": ["l", "eh", "v", "er"],
    "bekymmer": ["b", "eh", "sh", "uw", "m", "er"],
    "lämnar": ["l", "eh", "m", "n", "aa", "r"],
    "du": ["d", "uw"],
    "högt": ["hh", "er", "k", "t"],
    "frihet": ["f", "r", "iy", "hh", "eh", "t"],
    "luften": ["l", "uw", "f", "t", "eh", "n"],
    "vårt": ["v", "ao", "r", "t"],
    "vår": ["v", "ao", "r"],
    "kom": ["k", "ao", "m"],
    "känn": ["sh", "eh", "n"],
    "snurrar": ["s", "n", "uw", "r", "aa", "r"],
    "igen": ["iy", "y", "eh", "n"],
    "lördag": ["l", "er", "r", "d", "aa", "g"],
    "morgon": ["m", "ao", "r", "g", "ao", "n"],
    "kaffe": ["k", "aa", "f", "eh"],
    "sol": ["s", "ow", "l"],
    "planer": ["p", "l", "aa", "n", "er"],
    "gör": ["y", "er", "r"],
    "roll": ["r", "ao", "l"],
    "gatorna": ["g", "aa", "t", "ow", "r", "n", "aa"],
    "fylls": ["f", "uw", "l", "s"],
    "springer": ["s", "p", "r", "iy", "ng", "er"],
    "runt": ["r", "uw", "n", "t"],
    "förlora": ["f", "er", "l", "ow", "r", "aa"],
    "livet": ["l", "iy", "v", "eh", "t"],
    "sunt": ["s", "uw", "n", "t"],
    "söndag": ["s", "er", "n", "d", "aa", "g"],
    "hela": ["hh", "eh", "l", "aa"],
    "stan": ["s", "t", "aa", "n"],
    "med": ["m", "eh", "d"],
    "hjärtan": ["y", "eh", "r", "t", "aa", "n"],
    "kallt": ["k", "aa", "l", "t"],
    "pumpar": ["p", "uw", "m", "p", "aa", "r"],
    "faller": ["f", "aa", "l", "er"],
    "ner": ["n", "eh", "r"],
    "mer": ["m", "eh", "r"],
}


def swedish_word_to_phonemes(raw_word: str) -> List[str]:
    """Convert Swedish word into exact 42-phoneme ARPAbet using curated lexicon + Swedish rules."""
    w = unicodedata.normalize("NFC", raw_word.strip().lower())
    w = "".join(c for c in w if c.isalpha())
    if not w:
        return []
    if w in SV_LEXICON:
        return list(SV_LEXICON[w])

    front_vowels = set("ieyäö")
    out: List[str] = []
    i = 0
    n = len(w)
    while i < n:
        rem = w[i:]
        if rem.startswith(("stj", "skj", "sch")):
            out.append("sh")
            i += 3
            continue
        if rem.startswith(("sj", "tj", "kj")):
            out.append("sh")
            i += 2
            continue
        if rem.startswith("sk") and i + 2 < n and w[i + 2] in front_vowels:
            out.append("sh")
            i += 2
            continue
        if rem.startswith(("hj", "dj", "gj", "lj")):
            out.append("y")
            i += 2
            continue
        if rem.startswith("ng"):
            out.append("ng")
            i += 2
            continue
        if rem.startswith("nk"):
            out.extend(["ng", "k"])
            i += 2
            continue
        if rem.startswith("ck"):
            out.append("k")
            i += 2
            continue
        # Collapse double consonants
        if i + 1 < n and w[i] == w[i + 1] and w[i] not in "aeiouyåäö":
            i += 1
            continue

        ch = w[i]
        if ch == "k" and i == 0 and i + 1 < n and w[i + 1] in front_vowels:
            out.append("sh")
        elif ch == "g" and i == 0 and i + 1 < n and w[i + 1] in front_vowels:
            out.append("y")
        elif ch == "j":
            out.append("y")
        elif ch == "å":
            out.append("ao")
        elif ch == "ä":
            out.append("eh")
        elif ch == "ö":
            out.append("er")
        elif ch in ("y", "u"):
            out.append("uw")
        elif ch == "a":
            out.append("aa")
        elif ch == "e":
            out.append("eh")
        elif ch == "i":
            out.append("iy")
        elif ch == "o":
            out.append("ow")
        elif ch == "h":
            out.append("hh")
        elif ch == "x":
            out.extend(["k", "s"])
        elif ch == "c":
            out.append("s" if (i + 1 < n and w[i + 1] in front_vowels) else "k")
        elif ch in ("b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "w", "z"):
            out.append(ch)
        i += 1

    return [normalize_phoneme(p) for p in out] if out else ["aa"]


def word_to_phonemes_42(word: str, lang: str) -> List[str]:
    phs = swedish_word_to_phonemes(word) if lang == "sv" else english_word_to_phonemes(word)
    validated: List[str] = []
    for p in phs:
        np_tok = normalize_phoneme(p)
        assert np_tok in PHONEME_TO_IDX, f"Unmapped phoneme {p!r} -> {np_tok!r}"
        validated.append(np_tok)
    return validated


# =============================================================================
# 3. Lyric Parsing & MMS_FA Forced Alignment (CPU) + WAV2VEC2 ASR (CPU)
# =============================================================================
def _romanize_for_mms_fa(word: str) -> str:
    """Romanize a Swedish or English word to MMS_FA dictionary characters [a-z']."""
    w = unicodedata.normalize("NFC", word.strip().lower())
    w = w.replace("’", "'").replace("‘", "'")
    w = w.replace("å", "a").replace("ä", "a").replace("ö", "o").replace("é", "e").replace("ü", "u")
    return "".join(c for c in w if ("a" <= c <= "z") or c == "'")


_PAREN_SECTION_RE = re.compile(
    r"^\(\s*(?:verse|chorus|pre-?chorus|bridge|mini-?bridge|outro|intro|breakdown|build|final\s+chorus|hook|refrain)"
    r"[^)]*\)$",
    flags=re.IGNORECASE,
)


def parse_lyrics_file(path: Path, keep_parens: bool = True, expand_repeats: bool = True) -> List[Dict[str, Any]]:
    """Parse a lyrics file into ordered word tokens, tagging parenthetical backing tokens & expanding [Nx]/(Nx)."""
    text = path.read_text(encoding="utf-8")
    tokens: List[Dict[str, Any]] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Skip parenthesized section headers like "(Chorus)", "(Verse 1)", "(Bridge / Breakdown)"
        if _PAREN_SECTION_RE.match(line):
            continue

        # Detect trailing bracket repeat like "I'm right here, boy [3x]" BEFORE stripping [...] tags
        line_reps = 1
        m_br_rep = re.search(r"\[(\d+)x\]\s*$", line, flags=re.IGNORECASE)
        if m_br_rep:
            line_reps = int(m_br_rep.group(1)) if expand_repeats else 1
            line = line[: m_br_rep.start()].strip()

        # Remove remaining [Section] tags
        line = re.sub(r"\[[^\]]*\]", " ", line).strip()
        if not line:
            continue

        # Handle "(phrase) (4x)" pattern
        m_rep = re.fullmatch(r"\(([^()]+)\)\s*\((\d+)x\)", line, flags=re.IGNORECASE)
        if m_rep:
            if not keep_parens:
                continue
            phrase = m_rep.group(1)
            reps = int(m_rep.group(2)) if expand_repeats else 1
            for _ in range(reps):
                for raw_w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9'’-]+", phrase):
                    rom = _romanize_for_mms_fa(raw_w)
                    if rom:
                        tokens.append({"raw": raw_w, "mms": rom, "is_paren": True})
            continue

        for _ in range(line_reps):
            # Split line into parenthetical vs main spans
            pos = 0
            for m in re.finditer(r"\(([^()]*)\)", line):
                before = line[pos : m.start()]
                for raw_w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ'’-]+", before):
                    rom = _romanize_for_mms_fa(raw_w)
                    if rom:
                        tokens.append({"raw": raw_w, "mms": rom, "is_paren": False})
                if keep_parens:
                    inner = m.group(1)
                    # Skip bare "(4x)" markers
                    if not re.fullmatch(r"\d+x", inner.strip(), flags=re.IGNORECASE):
                        for raw_w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ'’-]+", inner):
                            rom = _romanize_for_mms_fa(raw_w)
                            if rom:
                                tokens.append({"raw": raw_w, "mms": rom, "is_paren": True})
                pos = m.end()

            tail = line[pos:]
            for raw_w in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ'’-]+", tail):
                rom = _romanize_for_mms_fa(raw_w)
                if rom:
                    tokens.append({"raw": raw_w, "mms": rom, "is_paren": False})

    return tokens


def compute_mms_fa_log_probs_chunked(
    wav_48k: np.ndarray,
    mms_model: torch.nn.Module,
    chunk_s: float = 20.0,
    overlap_s: float = 2.0,
) -> Tuple[torch.Tensor, float]:
    """Run MMS_FA on CPU in seamless overlapping 20s chunks, returning (log_probs [1, T, C], frame_dur_s)."""
    wav_16k = resample_poly(wav_48k.astype(np.float64), 1, 3).astype(np.float32)
    n_samples = len(wav_16k)
    dur_s = len(wav_48k) / float(SR)

    chunk_len = int(round(chunk_s * ASR_SR))
    ov_len = int(round(overlap_s * ASR_SR))
    step_len = chunk_len - ov_len

    if n_samples <= chunk_len + ov_len:
        with torch.inference_mode():
            em, _ = mms_model(torch.from_numpy(wav_16k).unsqueeze(0).to(DEVICE))
            lp = F.log_softmax(em, dim=-1)
        frame_dur_s = dur_s / max(int(lp.shape[1]), 1)
        return lp, frame_dur_s

    pieces: List[torch.Tensor] = []
    start = 0
    while start < n_samples:
        end = min(n_samples, start + chunk_len)
        seg = wav_16k[start:end]
        # Pad tiny final tail so conv frontend never fails
        if len(seg) < 1600:
            seg = np.pad(seg, (0, 1600 - len(seg)))
        with torch.inference_mode():
            em, _ = mms_model(torch.from_numpy(seg).unsqueeze(0).to(DEVICE))
            lp = F.log_softmax(em, dim=-1)

        t_seg = int(lp.shape[1])
        # Compute trim indices for interior overlaps (trim half of overlap on each interior side)
        trim_s = 0.5 * overlap_s
        fps = t_seg / max(len(seg) / float(ASR_SR), 1e-6)
        trim_f = int(round(trim_s * fps))

        f0 = 0 if start == 0 else min(trim_f, t_seg // 3)
        f1 = t_seg if end >= n_samples else max(f0 + 1, t_seg - min(trim_f, t_seg // 3))
        pieces.append(lp[:, f0:f1, :])

        if end >= n_samples:
            break
        start += step_len

    full_lp = torch.cat(pieces, dim=1)
    frame_dur_s = dur_s / max(int(full_lp.shape[1]), 1)
    return full_lp, frame_dur_s


def forced_align_words_mms_fa(
    log_probs: torch.Tensor,
    frame_dur_s: float,
    tokens: List[Dict[str, Any]],
    mms_dict: Dict[str, int],
    lang: str,
) -> List[Dict[str, Any]]:
    """Run torchaudio.functional.forced_align on MMS_FA log_probs and return word spans + confidence."""
    flat_targets: List[int] = []
    word_char_bounds: List[Tuple[int, int, Dict[str, Any]]] = []

    for tok in tokens:
        ids = [mms_dict[c] for c in tok["mms"] if c in mms_dict and mms_dict[c] > 0]
        if not ids:
            continue
        c0 = len(flat_targets)
        flat_targets.extend(ids)
        c1 = len(flat_targets)
        word_char_bounds.append((c0, c1, tok))

    if not flat_targets:
        return []

    t_len = int(log_probs.shape[1])
    if len(flat_targets) >= t_len:
        # Rare safety guard if target sequence exceeds frames
        return []

    targets_t = torch.tensor([flat_targets], dtype=torch.int32, device=DEVICE)
    aligned_tokens, aligned_scores = torchaudio.functional.forced_align(log_probs, targets_t, blank=0)
    spans = torchaudio.functional.merge_tokens(aligned_tokens[0], aligned_scores[0].exp())

    if len(spans) != len(flat_targets):
        # Fallback: align proportionally by span index if merge_tokens count differs slightly
        ratio = len(spans) / max(len(flat_targets), 1)
        out_words: List[Dict[str, Any]] = []
        for c0, c1, tok in word_char_bounds:
            s_i0 = min(len(spans) - 1, max(0, int(round(c0 * ratio))))
            s_i1 = min(len(spans) - 1, max(s_i0, int(round(c1 * ratio)) - 1))
            w0 = float(spans[s_i0].start) * frame_dur_s
            w1 = float(spans[s_i1].end) * frame_dur_s
            score = float(np.mean([spans[k].score for k in range(s_i0, s_i1 + 1)]))
            out_words.append(
                {
                    "word": tok["raw"],
                    "start_s": w0,
                    "end_s": max(w1, w0 + 0.04),
                    "score": score,
                    "is_paren": tok["is_paren"],
                    "phonemes": word_to_phonemes_42(tok["raw"], lang),
                }
            )
        return out_words

    out_words = []
    for c0, c1, tok in word_char_bounds:
        char_spans = spans[c0:c1]
        w0 = float(char_spans[0].start) * frame_dur_s
        w1 = float(char_spans[-1].end) * frame_dur_s
        score = float(np.mean([sp.score for sp in char_spans]))
        out_words.append(
            {
                "word": tok["raw"],
                "start_s": w0,
                "end_s": max(w1, w0 + 0.04),
                "score": score,
                "is_paren": tok["is_paren"],
                "phonemes": word_to_phonemes_42(tok["raw"], lang),
            }
        )
    return out_words


def align_full_track_with_lyrics(
    wav_48k: np.ndarray,
    log_rms_db: np.ndarray,
    lyrics_path: Path,
    lang: str,
    mms_model: torch.nn.Module,
    mms_dict: Dict[str, int],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compute MMS_FA log_probs once and pick the highest-confidence lyric alignment variant."""
    log_probs, frame_dur_s = compute_mms_fa_log_probs_chunked(wav_48k, mms_model)

    toks_full = parse_lyrics_file(lyrics_path, keep_parens=True, expand_repeats=True)
    has_parens = any(t["is_paren"] for t in toks_full)

    def _eval_alignment(words: List[Dict[str, Any]]) -> Tuple[float, float, float]:
        if not words:
            return -1.0, 0.0, 0.0
        scores = [w["score"] for w in words]
        mean_sc = float(np.mean(scores))
        # Fraction of words sitting on genuinely active vocal audio (> -38 dB)
        active_hits = 0
        for w in words:
            f0 = max(0, int(round(w["start_s"] * FRAME_RATE_HZ)))
            f1 = min(len(log_rms_db), max(f0 + 1, int(round(w["end_s"] * FRAME_RATE_HZ))))
            if float(np.max(log_rms_db[f0:f1])) > -38.0:
                active_hits += 1
        active_frac = active_hits / len(words)
        # Combined quality score: reward high CTC prob AND active audio grounding
        quality = mean_sc * (0.5 + 0.5 * active_frac)
        return quality, mean_sc, active_frac

    candidates: List[Tuple[str, List[Dict[str, Any]]]] = []
    if has_parens:
        toks_no_rep = parse_lyrics_file(lyrics_path, keep_parens=True, expand_repeats=False)
        toks_main_1x = parse_lyrics_file(lyrics_path, keep_parens=False, expand_repeats=False)
        toks_main_exp = parse_lyrics_file(lyrics_path, keep_parens=False, expand_repeats=True)
        # Try all 4 combinations of parens x repeats; pick the cleanest alignment!
        seen_lens = set()
        for tag, toks in [
            ("main_1x", toks_main_1x),
            ("main_expanded", toks_main_exp),
            ("with_parens_1x", toks_no_rep),
            ("with_parens_expanded", toks_full),
        ]:
            key = tuple(t["mms"] for t in toks)
            if key in seen_lens:
                continue
            seen_lens.add(key)
            aligned = forced_align_words_mms_fa(log_probs, frame_dur_s, toks, mms_dict, lang)
            candidates.append((tag, aligned))
    else:
        aligned = forced_align_words_mms_fa(log_probs, frame_dur_s, toks_full, mms_dict, lang)
        candidates.append(("exact_lyrics", aligned))

    best_tag = ""
    best_words: List[Dict[str, Any]] = []
    best_q = -1.0
    best_stats: Dict[str, Any] = {}
    for tag, words in candidates:
        q, mean_sc, act_f = _eval_alignment(words)
        print(f"    [Cand] {tag:22s}: words={len(words):4d} mean_ctc={mean_sc:.4f} active_ground={act_f:.3f} q={q:.4f}", flush=True)
        # Slight preference for keeping audible parentheticals if quality is nearly tied
        adj_q = q + (0.010 if tag.startswith("with_parens") and act_f >= 0.90 else 0.0)
        if adj_q > best_q:
            best_q = adj_q
            best_tag = tag
            best_words = words
            best_stats = {
                "variant": tag,
                "n_words": len(words),
                "mean_ctc_score": round(mean_sc, 4),
                "active_grounding_frac": round(act_f, 4),
            }

    # Filter out any individual parenthetical word that landed on dead silence (< -38 dB) with low score
    if has_parens and best_tag.startswith("with_parens"):
        pruned_toks: List[Dict[str, Any]] = []
        dropped = 0
        for w in best_words:
            f0 = max(0, int(round(w["start_s"] * FRAME_RATE_HZ)))
            f1 = min(len(log_rms_db), max(f0 + 1, int(round(w["end_s"] * FRAME_RATE_HZ))))
            max_db = float(np.max(log_rms_db[f0:f1]))
            if w["is_paren"] and (max_db < -38.0 or w["score"] < 0.08):
                dropped += 1
                continue
            pruned_toks.append({"raw": w["word"], "mms": _romanize_for_mms_fa(w["word"]), "is_paren": w["is_paren"]})
        if dropped > 0 and pruned_toks:
            best_words = forced_align_words_mms_fa(log_probs, frame_dur_s, pruned_toks, mms_dict, lang)
            _, mean_sc, act_f = _eval_alignment(best_words)
            best_stats.update(
                {
                    "pruned_silent_parens": dropped,
                    "n_words": len(best_words),
                    "mean_ctc_score": round(mean_sc, 4),
                    "active_grounding_frac": round(act_f, 4),
                }
            )

    return best_words, best_stats


def transcribe_phrase_wav2vec2(
    phrase_wav_48k: np.ndarray,
    asr_model: torch.nn.Module,
    asr_labels: Sequence[str],
    lang: str = "en",
) -> List[Dict[str, Any]]:
    """Run WAV2VEC2_ASR_BASE_960H on CPU and greedy-decode words with exact frame timestamps."""
    wav_16k = resample_poly(phrase_wav_48k.astype(np.float64), 1, 3).astype(np.float32)
    dur_s = len(phrase_wav_48k) / float(SR)

    with torch.inference_mode():
        emissions, _ = asr_model(torch.from_numpy(wav_16k).unsqueeze(0).to(DEVICE))
        probs = F.softmax(emissions[0], dim=-1)  # [T, C]
        pred_ids = torch.argmax(probs, dim=-1).tolist()
        pred_probs = torch.max(probs, dim=-1).values.tolist()

    t_len = len(pred_ids)
    frame_dur_s = dur_s / max(t_len, 1)

    # Collapse CTC runs into character spans (skipping blank=0)
    char_spans: List[Tuple[str, int, int, float]] = []
    prev_id = 0
    cur_start = 0
    cur_scores: List[float] = []

    for i, tok_id in enumerate(pred_ids):
        if tok_id == prev_id:
            if tok_id != 0:
                cur_scores.append(pred_probs[i])
        else:
            if prev_id != 0:
                char_spans.append((asr_labels[prev_id], cur_start, i, float(np.mean(cur_scores))))
            prev_id = tok_id
            cur_start = i
            cur_scores = [pred_probs[i]] if tok_id != 0 else []
    if prev_id != 0:
        char_spans.append((asr_labels[prev_id], cur_start, t_len, float(np.mean(cur_scores))))

    # Group characters into words separated by '|' or > 0.22s silence gaps
    words: List[Dict[str, Any]] = []
    cur_chars: List[str] = []
    cur_w0: Optional[int] = None
    cur_w1: int = 0
    cur_wscores: List[float] = []

    def _flush_word() -> None:
        nonlocal cur_chars, cur_w0, cur_w1, cur_wscores
        if cur_chars and cur_w0 is not None:
            w_text = "".join(cur_chars).lower()
            phs = word_to_phonemes_42(w_text, lang)
            if phs:
                w0 = float(cur_w0) * frame_dur_s
                w1 = max(float(cur_w1) * frame_dur_s, w0 + 0.04)
                words.append(
                    {
                        "word": w_text,
                        "start_s": w0,
                        "end_s": w1,
                        "score": float(np.mean(cur_wscores)) if cur_wscores else 0.5,
                        "is_paren": False,
                        "phonemes": phs,
                    }
                )
        cur_chars = []
        cur_w0 = None
        cur_w1 = 0
        cur_wscores = []

    for ch, f0, f1, sc in char_spans:
        if ch == "|":
            _flush_word()
            continue
        if cur_w0 is not None and (f0 - cur_w1) * frame_dur_s >= 0.22:
            _flush_word()
        if cur_w0 is None:
            cur_w0 = f0
        cur_w1 = f1
        cur_chars.append(ch)
        cur_wscores.append(sc)
    _flush_word()

    return words


# =============================================================================
# 4. VAD Phrase Slicing (3.0s - 14.0s, < -42 dB for >= 0.25s, 0.15s Padding)
# =============================================================================
def slice_phrases_vad(
    wav: np.ndarray,
    log_rms_db: np.ndarray,
    aligned_words: Optional[List[Dict[str, Any]]] = None,
) -> List[Tuple[int, int]]:
    """Slice 48 kHz mono audio into clean 3.0s-14.0s phrases on quiet valleys (< -42 dB for >= 0.25s)."""
    n_frames = len(log_rms_db)
    min_valley_f = int(round(VAD_MIN_VALLEY_S * FRAME_RATE_HZ))  # 50 frames
    pad_f = int(round(PHRASE_PAD_S * FRAME_RATE_HZ))  # 30 frames
    min_phrase_f = int(round(PHRASE_MIN_S * FRAME_RATE_HZ))  # 600 frames
    max_phrase_f = int(round(PHRASE_MAX_S * FRAME_RATE_HZ))  # 2800 frames
    max_core_f = max_phrase_f - 2 * pad_f  # 2740 frames (13.70s)

    # 1. Locate quiet valleys: log_rms_db < -42 dB for >= 0.25s
    quiet = log_rms_db < VAD_SILENCE_DB
    valleys: List[Tuple[int, int]] = []
    i = 0
    while i < n_frames:
        if quiet[i]:
            j = i
            while j < n_frames and quiet[j]:
                j += 1
            if j - i >= min_valley_f:
                valleys.append((i, j))
            i = j
        else:
            i += 1

    # Complement of valleys = raw active vocal islands
    islands: List[Tuple[int, int]] = []
    cursor = 0
    for v0, v1 in valleys:
        if v0 > cursor:
            islands.append((cursor, v0))
        cursor = v1
    if cursor < n_frames:
        islands.append((cursor, n_frames))

    # Drop tiny noise blips (< 0.18s AND peak < -24 dB)
    islands = [
        (a, b)
        for a, b in islands
        if (b - a) >= 36 or float(np.max(log_rms_db[a:b])) > -24.0
    ]

    # Precompute smoothed energy for clean long-island splitting
    kernel = np.ones(15, dtype=np.float32) / 15.0  # 75 ms moving average
    smooth_db = np.convolve(log_rms_db, kernel, mode="same")

    # Precompute inter-word gap frames if full-track word timestamps are available
    word_gap_frames: List[int] = []
    if aligned_words and len(aligned_words) >= 2:
        for k in range(len(aligned_words) - 1):
            g0 = aligned_words[k]["end_s"]
            g1 = aligned_words[k + 1]["start_s"]
            mid_f = int(round(0.5 * (g0 + g1) * FRAME_RATE_HZ))
            if 0 < mid_f < n_frames:
                word_gap_frames.append(mid_f)

    # 2. Split any island longer than max_core_f (13.7s) at best local valley / inter-word gap
    split_islands: List[Tuple[int, int]] = []
    for a, b in islands:
        cur_a = a
        while b - cur_a > max_core_f:
            lo = cur_a + int(round(4.0 * FRAME_RATE_HZ))
            hi = min(b - int(round(3.0 * FRAME_RATE_HZ)), cur_a + int(round(12.5 * FRAME_RATE_HZ)))
            if hi <= lo:
                split_f = cur_a + max_core_f // 2
            else:
                # Prefer an inter-word gap in [lo, hi] with lowest smoothed dB
                cand_gaps = [gf for gf in word_gap_frames if lo <= gf <= hi]
                if cand_gaps:
                    split_f = min(cand_gaps, key=lambda gf: float(smooth_db[gf]))
                else:
                    local_slice = smooth_db[lo:hi]
                    split_f = lo + int(np.argmin(local_slice))
            split_islands.append((cur_a, split_f))
            cur_a = split_f
        if b > cur_a:
            split_islands.append((cur_a, b))

    # 3. Merge short adjacent islands (< 3.0s) when merged <= 13.7s and gap <= 2.8s
    merged: List[Tuple[int, int]] = []
    max_merge_gap_f = int(round(2.8 * FRAME_RATE_HZ))
    for seg in split_islands:
        if not merged:
            merged.append(seg)
            continue
        prev_a, prev_b = merged[-1]
        cur_a, cur_b = seg
        prev_len = prev_b - prev_a
        cur_len = cur_b - cur_a
        gap = cur_a - prev_b
        # Merge if either segment is shorter than 3.0s (or both are short ~3-5s) and combined fits cleanly
        if (prev_len < min_phrase_f or cur_len < min_phrase_f) and gap <= max_merge_gap_f and (cur_b - prev_a) <= max_core_f:
            merged[-1] = (prev_a, cur_b)
        else:
            merged.append(seg)

    # Second pass: try merging any still-short (< 3.0s) segment with its closer neighbor if <= max_core_f
    changed = True
    while changed and len(merged) > 1:
        changed = False
        for idx in range(len(merged)):
            a, b = merged[idx]
            if b - a >= min_phrase_f:
                continue
            left_ok = idx > 0 and (b - merged[idx - 1][0]) <= max_core_f and (a - merged[idx - 1][1]) <= int(4.0 * FRAME_RATE_HZ)
            right_ok = idx + 1 < len(merged) and (merged[idx + 1][1] - a) <= max_core_f and (merged[idx + 1][0] - b) <= int(4.0 * FRAME_RATE_HZ)
            if left_ok and right_ok:
                gap_l = a - merged[idx - 1][1]
                gap_r = merged[idx + 1][0] - b
                if gap_l <= gap_r:
                    merged[idx - 1] = (merged[idx - 1][0], b)
                    merged.pop(idx)
                else:
                    merged[idx + 1] = (a, merged[idx + 1][1])
                    merged.pop(idx)
                changed = True
                break
            elif left_ok:
                merged[idx - 1] = (merged[idx - 1][0], b)
                merged.pop(idx)
                changed = True
                break
            elif right_ok:
                merged[idx + 1] = (a, merged[idx + 1][1])
                merged.pop(idx)
                changed = True
                break

    # 4. Add 0.15s boundary padding (clamped so neighboring phrases never overlap), enforce [3.0s, 14.0s]
    padded: List[Tuple[int, int]] = []
    for idx, (a, b) in enumerate(merged):
        # Skip fragments with negligible active vocal energy (< 0.8s above -38 dB)
        active_f = int(np.sum(log_rms_db[a:b] > -38.0))
        if active_f < int(0.8 * FRAME_RATE_HZ):
            continue

        lo_lim = 0 if idx == 0 else (merged[idx - 1][1] + a) // 2
        hi_lim = n_frames if idx + 1 == len(merged) else (b + merged[idx + 1][0]) // 2

        pa = max(lo_lim, a - pad_f)
        pb = min(hi_lim, b + pad_f)

        # If isolated genuine singing phrase is 2.0s..3.0s, symmetrically pad quiet margins up to 3.0s
        if pb - pa < min_phrase_f and active_f >= int(1.4 * FRAME_RATE_HZ):
            need = min_phrase_f - (pb - pa)
            add_l = min(need // 2, pa - lo_lim)
            add_r = min(need - add_l, hi_lim - pb)
            pa -= add_l
            pb += add_r
            rem = min_phrase_f - (pb - pa)
            if rem > 0:
                extra_l = min(rem, pa - lo_lim)
                pa -= extra_l
                rem -= extra_l
                if rem > 0:
                    pb += min(rem, hi_lim - pb)

        # Clamp strictly to max_phrase_f (14.0s)
        if pb - pa > max_phrase_f:
            pb = pa + max_phrase_f

        if pb - pa >= min_phrase_f:
            padded.append((pa, pb))

    return padded


# =============================================================================
# 5. Acoustic-Guided Phoneme Timestamp Alignment + Breath (`br`) & Silence (`sil`)
# =============================================================================
def build_phrase_phoneme_timeline(
    phrase_wav: np.ndarray,
    words: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Convert phrase-relative word spans [(word, start_s, end_s, phonemes), ...] into
    a dense, monotonic, acoustic-refined 42-phoneme timeline with `br` (breaths) and `sil`.
    """
    n_frames = len(phrase_wav) // HOP
    dur_s = n_frames / FRAME_RATE_HZ
    rms, log_rms_db, _, lf_ratio, zcr = extract_rms_and_hf(phrase_wav)
    _, voiced = extract_unguided_yin_f0(phrase_wav, rms, lf_ratio, zcr, yin_thresh=0.18)

    # 1. Clean & clamp word bounds inside [0, dur_s], ensuring monotonicity
    w_list: List[Dict[str, Any]] = []
    for w in words:
        phs = [p for p in w["phonemes"] if p in PHONEME_TO_IDX and p not in ("sil", "br")]
        if not phs:
            continue
        s0 = max(0.0, min(dur_s - 0.02, float(w["start_s"])))
        s1 = max(s0 + 0.02, min(dur_s, float(w["end_s"])))
        if w_list and s0 < w_list[-1]["end_s"]:
            s0 = w_list[-1]["end_s"]
            if s1 <= s0 + 0.015:
                s1 = min(dur_s, s0 + 0.03)
        if s1 - s0 > 0.015:
            w_list.append({"word": w["word"], "start_s": s0, "end_s": s1, "phonemes": phs})

    # 2. Acoustic-guided boundary refinement:
    #    - Pull word start back up to 0.07s to capture unvoiced plosive/fricative onset (> -36 dB)
    #    - Extend word end forward across sustained sung vowels (> -38 dB & voiced/sonorant)
    for idx, w in enumerate(w_list):
        prev_end = w_list[idx - 1]["end_s"] if idx > 0 else 0.0
        next_start = w_list[idx + 1]["start_s"] if idx + 1 < len(w_list) else dur_s

        # Pull start slightly earlier onto active consonant onset
        f_cur = int(round(w["start_s"] * FRAME_RATE_HZ))
        f_min = max(int(round(prev_end * FRAME_RATE_HZ)), f_cur - 14)  # max 70 ms
        f_new = f_cur
        while f_new > f_min and log_rms_db[f_new - 1] > -36.0:
            f_new -= 1
        w["start_s"] = f_new / FRAME_RATE_HZ

        # Extend end forward through sustained sung vowel / voiced coda
        f_end = int(round(w["end_s"] * FRAME_RATE_HZ))
        f_max = min(n_frames, int(round(next_start * FRAME_RATE_HZ)))
        # Keep extending while voiced or strong active vocal energy (> -36 dB) without hitting a quiet dip
        quiet_run = 0
        f_ext = f_end
        for f in range(f_end, f_max):
            if voiced[f] or log_rms_db[f] > -35.0:
                quiet_run = 0
                f_ext = f + 1
            else:
                quiet_run += 1
                if quiet_run >= 6:  # 30 ms drop -> stop extending
                    break
        w["end_s"] = max(w["end_s"], min(next_start, f_ext / FRAME_RATE_HZ))

    # 3. Distribute phonemes proportionally inside each word's span:
    #    Consonants take ~50-90ms (CONSONANT_DEFAULT_PRE_S), vowels hold sustained duration!
    word_ph_segments: List[Dict[str, Any]] = []
    for w in w_list:
        w0, w1 = w["start_s"], w["end_s"]
        w_dur = max(w1 - w0, 0.02)
        phs = w["phonemes"]
        vowel_idx = [i for i, p in enumerate(phs) if p in VOWEL_SET]
        cons_idx = [i for i, p in enumerate(phs) if p not in VOWEL_SET]

        durs = [0.0] * len(phs)
        if vowel_idx:
            # Nominal consonant durations in [0.045, 0.092]s
            raw_c = [float(np.clip(CONSONANT_DEFAULT_PRE_S.get(phs[i], 0.072), 0.045, 0.092)) for i in cons_idx]
            sum_c = sum(raw_c)
            max_c_budget = 0.50 * w_dur
            if sum_c > max_c_budget and sum_c > 1e-6:
                scale = max_c_budget / sum_c
                raw_c = [max(0.015, d * scale) for d in raw_c]
                sum_c = sum(raw_c)
            for idx_c, d in zip(cons_idx, raw_c):
                durs[idx_c] = d

            v_budget = max(0.015 * len(vowel_idx), w_dur - sum_c)
            v_weights = [0.45 if phs[i] == "ax" else 1.0 for i in vowel_idx]
            # Slightly favor final vowel in a word when phrase-sustained
            if w_dur > 0.45 and len(vowel_idx) >= 2:
                v_weights[-1] *= 1.35
            tot_vw = sum(v_weights)
            for idx_v, vw in zip(vowel_idx, v_weights):
                durs[idx_v] = v_budget * (vw / tot_vw)
        else:
            # Consonant-only interjection (e.g., "hmm" -> ["hh", "m"])
            weights = [1.8 if phs[i] in ("m", "n", "ng", "l", "r", "s", "sh") else 0.7 for i in range(len(phs))]
            tot_w = sum(weights)
            for i, wt in enumerate(weights):
                durs[i] = w_dur * (wt / tot_w)

        # Normalize to match exact [w0, w1]
        tot_d = sum(durs)
        t_cur = w0
        for p, d in zip(phs, durs):
            t_nxt = t_cur + w_dur * (d / max(tot_d, 1e-9))
            word_ph_segments.append({"ph": p, "start_s": t_cur, "end_s": t_nxt, "midi_note": None})
            t_cur = t_nxt
        if word_ph_segments:
            word_ph_segments[-1]["end_s"] = w1

    # 4. Fill gaps with `br` (unvoiced breath intake -42..-22 dB before word onsets),
    #    `aa` (any unaligned sustained voiced vocalise >= 0.25s and > -32 dB), and `sil`.
    def _fill_gap(g0: float, g1: float, before_word: bool) -> List[Dict[str, Any]]:
        if g1 - g0 <= 0.015:
            return []
        f0 = max(0, int(round(g0 * FRAME_RATE_HZ)))
        f1 = min(n_frames, int(round(g1 * FRAME_RATE_HZ)))
        if f1 <= f0:
            return []

        segs: List[Dict[str, Any]] = []
        # Check for long unaligned voiced vocalise (>= 0.25s = 50 frames, > -32 dB)
        voc_mask = voiced[f0:f1] & (log_rms_db[f0:f1] > -32.0)
        # Check for breath intake right before a word start (-42..-22 dB, unvoiced)
        br_span: Optional[Tuple[int, int]] = None
        if before_word:
            scan_start = max(f0, f1 - int(0.45 * FRAME_RATE_HZ))
            br_mask = (~voiced[scan_start:f1]) & (log_rms_db[scan_start:f1] >= -42.0) & (log_rms_db[scan_start:f1] <= -22.0)
            # Find last contiguous run >= 12 frames (60 ms)
            best_run: Optional[Tuple[int, int]] = None
            k = 0
            m_len = len(br_mask)
            while k < m_len:
                if br_mask[k]:
                    j = k
                    while j < m_len and br_mask[j]:
                        j += 1
                    if j - k >= 12:
                        # Clamp max breath duration to 0.35s (70 frames)
                        b_start = scan_start + max(k, j - 70)
                        b_end = scan_start + j
                        best_run = (b_start, b_end)
                    k = j
                else:
                    k += 1
            br_span = best_run

        # Partition [f0, f1] using vocalise runs and optional trailing breath
        events: List[Tuple[int, int, str]] = []
        k = 0
        v_len = len(voc_mask)
        while k < v_len:
            if voc_mask[k]:
                j = k
                while j < v_len and voc_mask[j]:
                    j += 1
                if j - k >= 50:  # >= 0.25s unaligned singing -> vocalise vowel
                    events.append((f0 + k, f0 + j, "aa"))
                k = j
            else:
                k += 1

        if br_span is not None:
            # Ensure breath doesn't overlap any vocalise
            bs, be = br_span
            if not any(not (be <= es or bs >= ee) for es, ee, _ in events):
                events.append((bs, be, "br"))

        events.sort(key=lambda x: x[0])
        cur = f0
        for es, ee, ph in events:
            if es > cur:
                segs.append({"ph": "sil", "start_s": cur / FRAME_RATE_HZ, "end_s": es / FRAME_RATE_HZ, "midi_note": None})
            segs.append({"ph": ph, "start_s": es / FRAME_RATE_HZ, "end_s": ee / FRAME_RATE_HZ, "midi_note": None})
            cur = ee
        if cur < f1:
            segs.append({"ph": "sil", "start_s": cur / FRAME_RATE_HZ, "end_s": f1 / FRAME_RATE_HZ, "midi_note": None})
        return segs

    timeline: List[Dict[str, Any]] = []
    if not w_list:
        timeline.extend(_fill_gap(0.0, dur_s, before_word=False))
        return timeline

    # Reconstruct grouped by word boundaries to run _fill_gap cleanly between words
    cursor_s = 0.0
    seg_ptr = 0
    for w in w_list:
        timeline.extend(_fill_gap(cursor_s, w["start_s"], before_word=True))
        n_ph = len(w["phonemes"])
        timeline.extend(word_ph_segments[seg_ptr : seg_ptr + n_ph])
        seg_ptr += n_ph
        cursor_s = w["end_s"]
    timeline.extend(_fill_gap(cursor_s, dur_s, before_word=False))

    return timeline


# =============================================================================
# 6. Schema Verification & Vocos CPU Copy-Synthesis Sanity Check
# =============================================================================
def verify_npz_schema(npz_paths: List[Path], ref_human_npz: Path) -> Dict[str, Any]:
    """Verify every generated Custom .npz matches cache_human/*.npz schema byte-for-byte."""
    ref = np.load(ref_human_npz, allow_pickle=True)
    ref_keys = sorted(ref.files)
    ref_dtypes = {k: str(ref[k].dtype) for k in ref_keys}
    ref_ndims = {k: int(ref[k].ndim) for k in ref_keys}

    checked = 0
    max_ph_id = 0
    min_ph_id = 999
    for p in npz_paths:
        d = np.load(p, allow_pickle=True)
        keys = sorted(d.files)
        assert keys == ref_keys, f"Key mismatch in {p}: {keys} vs {ref_keys}"
        T = int(d["cur_ph"].shape[0])
        N = int(d["dur_cur_ph"].shape[0])
        assert T >= 100 and N >= 1, f"Empty phrase in {p}: T={T}, N={N}"
        for k in ref_keys:
            a = d[k]
            assert str(a.dtype) == ref_dtypes[k], f"Dtype mismatch for {k} in {p}: {a.dtype} vs {ref_dtypes[k]}"
            assert a.ndim == ref_ndims[k], f"Ndim mismatch for {k} in {p}: {a.ndim} vs {ref_ndims[k]}"
            assert np.all(np.isfinite(a)), f"Non-finite values for {k} in {p}"
        assert d["mel"].shape == (MEL_BINS, T)
        assert d["prosody"].shape == (3, T)
        assert d["scalars"].shape == (T, 10)
        assert d["prev_ph"].shape == (T,) and d["next_ph"].shape == (T,)
        assert d["dur_scalars"].shape == (N, 4) and d["dur_target"].shape == (N,)
        for pk in ("prev_ph", "cur_ph", "next_ph", "dur_prev_ph", "dur_cur_ph", "dur_next_ph"):
            lo = int(np.min(d[pk]))
            hi = int(np.max(d[pk]))
            assert 0 <= lo and hi < NUM_PHONEMES, f"Phoneme index out of range 0..41 in {p}[{pk}]: [{lo}, {hi}]"
            min_ph_id = min(min_ph_id, lo)
            max_ph_id = max(max_ph_id, hi)
        checked += 1

    return {
        "verified_files": checked,
        "reference_human_npz": ref_human_npz.name,
        "keys": ref_keys,
        "dtypes": ref_dtypes,
        "phoneme_id_range": [min_ph_id, max_ph_id],
        "schema_match": True,
    }


def run_vocos_cpu_copysyn_check(
    slug_to_phrase_wav: Dict[str, Tuple[str, np.ndarray]],
    mel_fn: MelSpectrogram48k,
    out_dir: Path,
) -> Dict[str, Any]:
    """Run 6-second phrases from custom_mystic & custom_hereboy through vox_vocos_48k.bin on CPU."""
    if not VOCOS_BIN_PATH.is_file():
        return {"skipped": True, "reason": f"Missing {VOCOS_BIN_PATH}"}

    out_dir.mkdir(parents=True, exist_ok=True)
    vocos = load_vox_vocos_bin(VOCOS_BIN_PATH).to(DEVICE).eval()
    results: Dict[str, Any] = {}

    for slug, (phrase_id, wav_full) in slug_to_phrase_wav.items():
        # Take clean 6.0s window (1200 frames = 288,000 samples)
        target_f = min(len(wav_full) // HOP, 1200)
        wav = np.ascontiguousarray(wav_full[: target_f * HOP], dtype=np.float32)

        rms, log_rms_db, _, lf_ratio, zcr = extract_rms_and_hf(wav)
        f0_hz, voiced = extract_unguided_yin_f0(wav, rms, lf_ratio, zcr, yin_thresh=0.18)

        with torch.inference_mode():
            mel_ref = mel_fn(torch.from_numpy(wav).unsqueeze(0).to(DEVICE), safe_grad=False)  # [1, 80, T]
            f0_t = torch.from_numpy(f0_hz).unsqueeze(0).to(DEVICE)  # [1, T]
            wav_syn_t = vocos(mel_ref, f0_t, deterministic_eval=True, clamp_output=True)
            wav_syn = wav_syn_t.squeeze().cpu().numpy().astype(np.float32)
            # Match exact length
            L = min(len(wav), len(wav_syn))
            wav_r = wav[:L]
            wav_s = wav_syn[:L]
            mel_syn = mel_fn(torch.from_numpy(wav_s).unsqueeze(0).to(DEVICE), safe_grad=False)
            t_m = min(mel_ref.shape[-1], mel_syn.shape[-1])
            diff = (mel_ref[:, :, :t_m] - mel_syn[:, :, :t_m]).abs()
            mel_l1 = float(diff.mean().item())
            act_mask = torch.from_numpy(log_rms_db[:t_m] > -35.0)
            mel_l1_act = float(diff[:, :, act_mask].mean().item()) if act_mask.any() else mel_l1
            # Bins 52..80 correspond roughly to 3.5-18 kHz
            hf_mel_l1 = float(diff[:, 52:, :t_m].mean().item())

        ref_p = out_dir / f"{slug}_ref.wav"
        syn_p = out_dir / f"{slug}_vocos_copysyn.wav"
        sf.write(str(ref_p), wav_r, SR, subtype="PCM_24")
        sf.write(str(syn_p), wav_s, SR, subtype="PCM_24")

        results[slug] = {
            "phrase_id": phrase_id,
            "duration_s": round(L / SR, 2),
            "ref_rms": round(float(np.sqrt(np.mean(wav_r**2) + 1e-12)), 4),
            "syn_rms": round(float(np.sqrt(np.mean(wav_s**2) + 1e-12)), 4),
            "mel_l1": round(mel_l1, 4),
            "mel_l1_active": round(mel_l1_act, 4),
            "hf_mel_l1": round(hf_mel_l1, 4),
            "voiced_pct": round(100.0 * float(np.mean(voiced)), 1),
            "ref_wav": str(ref_p),
            "copysyn_wav": str(syn_p),
        }

    return results


# =============================================================================
# 7. Main End-to-End Ingestion Driver
# =============================================================================
def resolve_custom_wav(spec: CustomTrackSpec) -> Path:
    matches = sorted(CUSTOM_SRC_DIR.glob(spec.glob_pattern))
    if not matches:
        raise FileNotFoundError(f"Could not find Custom WAV for {spec.slug} matching {spec.glob_pattern} in {CUSTOM_SRC_DIR}")
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU-only Custom 7-singer VOXFLOW2 preprocessing & alignment")
    parser.add_argument("--threads", type=int, default=6, help="Max CPU threads for PyTorch (default 6)")
    parser.add_argument("--only", type=str, default="", help="Optional comma-separated slugs to process")
    args = parser.parse_args()

    torch.set_num_threads(max(1, min(args.threads, os.cpu_count() or 4)))
    t_start = time.time()
    print(f"[CustomIngest] Starting CPU-only pipeline (threads={torch.get_num_threads()}, device={DEVICE})", flush=True)

    REF_CUSTOM_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_CUSTOM_DIR.mkdir(parents=True, exist_ok=True)

    # Filter tracks if --only specified
    only_set = {s.strip() for s in args.only.split(",") if s.strip()}
    tracks = [t for t in CUSTOM_TRACKS if (not only_set or t.slug in only_set)]

    # Load CPU models lazily depending on what tracks need
    mel_fn = MelSpectrogram48k().to(DEVICE).eval()
    mms_bundle = torchaudio.pipelines.MMS_FA
    mms_dict = mms_bundle.get_dict()
    mms_model: Optional[torch.nn.Module] = None

    asr_bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    asr_labels = asr_bundle.get_labels()
    asr_model: Optional[torch.nn.Module] = None

    manifest_singers: List[Dict[str, Any]] = []
    all_npz_paths: List[Path] = []
    copysyn_candidates: Dict[str, Tuple[str, np.ndarray]] = {}

    for spec in tracks:
        t0 = time.time()
        src_wav = resolve_custom_wav(spec)
        slug_ref_dir = REF_CUSTOM_DIR / on_disk(spec.slug)
        slug_cache_dir = CACHE_CUSTOM_DIR / on_disk(spec.slug)
        slug_ref_dir.mkdir(parents=True, exist_ok=True)
        slug_cache_dir.mkdir(parents=True, exist_ok=True)

        # Clean stale .npz files in this slug directory so phrase indices stay exact
        for old_npz in slug_cache_dir.glob("*.npz"):
            old_npz.unlink()

        print(f"\n[{spec.slug}] (singer_id={spec.singer_id}, lang={spec.lang}) <- {src_wav.name}", flush=True)

        # Step 1: Clean 48 kHz mono + spectral side-cancellation dereverb + active RMS norm
        wav_clean, audio_meta = load_and_clean_custom_stem(src_wav)
        clean_wav_path = slug_ref_dir / on_disk(f"{spec.slug}_clean.wav")
        sf.write(str(clean_wav_path), wav_clean, SR, subtype="PCM_24")
        print(
            f"  [Clean] dur={audio_meta['duration_s']:.1f}s side/mid={audio_meta['side_mid_ratio']:.3f} "
            f"dereverb={audio_meta['dereverb_applied']} p10={audio_meta['pre_p10_db']:.1f}->{audio_meta['post_p10_db']:.1f}dB "
            f"gain={audio_meta['norm_gain']:.3f} active_rms={audio_meta['active_rms_after']:.4f}",
            flush=True,
        )

        # Extract full-track 200 Hz RMS & HF for VAD slicing
        rms_full, log_rms_db_full, _, lf_ratio_full, zcr_full = extract_rms_and_hf(wav_clean)

        # Step 2/3a: Check for exact lyrics file -> full-track MMS_FA forced alignment
        lyrics_path = REF_CUSTOM_DIR / on_disk(f"{spec.slug}_lyrics.txt")
        full_aligned_words: Optional[List[Dict[str, Any]]] = None
        align_mode = "wav2vec2_asr"
        align_stats: Dict[str, Any] = {}

        if lyrics_path.is_file():
            if mms_model is None:
                print("  [Model] Loading MMS_FA on CPU...", flush=True)
                mms_model = mms_bundle.get_model().to(DEVICE).eval()
            align_mode = "mms_fa_lyrics"
            full_aligned_words, align_stats = align_full_track_with_lyrics(
                wav_clean, log_rms_db_full, lyrics_path, spec.lang, mms_model, mms_dict
            )
            print(
                f"  [MMS_FA] aligned {align_stats.get('n_words', 0)} words "
                f"(variant={align_stats.get('variant')}, score={align_stats.get('mean_ctc_score')}, "
                f"active_grounding={align_stats.get('active_grounding_frac')})",
                flush=True,
            )
        else:
            if asr_model is None:
                print("  [Model] Loading WAV2VEC2_ASR_BASE_960H on CPU...", flush=True)
                asr_model = asr_bundle.get_model().to(DEVICE).eval()

        # Step 2: VAD phrase slicing (3.0s - 14.0s)
        phrase_bounds = slice_phrases_vad(wav_clean, log_rms_db_full, aligned_words=full_aligned_words)
        print(f"  [VAD] Sliced into {len(phrase_bounds)} candidate phrases", flush=True)

        # Step 3 & 4: Per-phrase phoneme alignment + exact VOXFLOW2 .npz extraction
        phrase_records: List[Dict[str, Any]] = []
        voiced_midis: List[np.ndarray] = []
        total_voiced_frames = 0
        total_frames = 0
        total_active_frames = 0
        sample_lyrics_parts: List[str] = []
        saved_idx = 0

        for f0, f1 in phrase_bounds:
            p_wav = np.ascontiguousarray(wav_clean[f0 * HOP : f1 * HOP], dtype=np.float32)
            p_start_s = f0 / FRAME_RATE_HZ
            p_end_s = f1 / FRAME_RATE_HZ
            p_dur_s = (f1 - f0) / FRAME_RATE_HZ

            if full_aligned_words is not None:
                p_words = []
                for w in full_aligned_words:
                    mid_t = 0.5 * (w["start_s"] + w["end_s"])
                    if p_start_s <= mid_t <= p_end_s:
                        p_words.append(
                            {
                                "word": w["word"],
                                "start_s": max(0.0, w["start_s"] - p_start_s),
                                "end_s": min(p_dur_s, w["end_s"] - p_start_s),
                                "score": w["score"],
                                "is_paren": w["is_paren"],
                                "phonemes": w["phonemes"],
                            }
                        )
            else:
                assert asr_model is not None
                p_words = transcribe_phrase_wav2vec2(p_wav, asr_model, asr_labels, lang=spec.lang)

            # Check if MMS_FA phrase alignment had a repeat/lyric mismatch (low CTC or crammed > 11 ph/s)
            # For English tracks, cleanly fall back on that phrase to WAV2VEC2_ASR_BASE_960H so
            # every phoneme timestamp matches the real sung audio!
            phrase_align_src = align_mode
            if full_aligned_words is not None and spec.lang == "en":
                n_raw_ph = sum(len(w["phonemes"]) for w in p_words)
                mean_w_sc = float(np.mean([w["score"] for w in p_words])) if p_words else 0.0
                ph_rate = n_raw_ph / max(p_dur_s, 0.5)
                if (not p_words) or (mean_w_sc < 0.11) or (ph_rate > 11.0):
                    if asr_model is None:
                        print("  [Model] Loading WAV2VEC2_ASR_BASE_960H on CPU for mismatch fallback...", flush=True)
                        asr_model = asr_bundle.get_model().to(DEVICE).eval()
                    asr_words = transcribe_phrase_wav2vec2(p_wav, asr_model, asr_labels, lang=spec.lang)
                    if asr_words:
                        p_words = asr_words
                        phrase_align_src = "wav2vec2_fallback"

            # Build dense 42-phoneme timeline with acoustic boundary refinement + `br` + `sil`
            raw_phonemes = build_phrase_phoneme_timeline(p_wav, p_words)
            sing_phs = [seg for seg in raw_phonemes if seg["ph"] not in ("sil", "br")]
            if len(sing_phs) < 2:
                continue

            # Build exact cache_human/*.npz item via train_flow_human.build_human_aligned_item
            item = build_human_aligned_item(
                singer_id=spec.singer_id,
                wav=p_wav,
                raw_phonemes=raw_phonemes,
                style_technique="sing",
                mel_fn=mel_fn,
            )

            # Check voicing & pitch quality
            uv = item["prosody"][2] > 0.0
            voiced_frac = float(np.mean(uv))
            if voiced_frac < 0.12 or len(item["dur_cur_ph"]) < 2:
                continue

            # Recover voiced F0/MIDI for singer pitch statistics
            p_rms, p_db, _, p_lf, p_zcr = extract_rms_and_hf(p_wav)
            p_f0, p_v = extract_unguided_yin_f0(p_wav, p_rms, p_lf, p_zcr, yin_thresh=0.18)
            if np.any(p_v):
                m_vals = 69.0 + 12.0 * np.log2(p_f0[p_v] / 440.0)
                voiced_midis.append(m_vals)

            phrase_id = f"{spec.slug}_{saved_idx:03d}"
            npz_path = slug_cache_dir / on_disk(f"{phrase_id}.npz")
            tmp_path = npz_path.with_suffix(".tmp.npz")
            np.savez(tmp_path, **item)
            tmp_path.replace(npz_path)
            all_npz_paths.append(npz_path)

            lyric_str = " ".join(w["word"] for w in p_words).strip()
            if lyric_str and len(sample_lyrics_parts) < 3:
                sample_lyrics_parts.append(lyric_str)

            # Pick a crisp ~6-10s phrase for Vocos copy-synthesis sanity check (custom_mystic & custom_hereboy)
            if spec.slug in ("custom_mystic", "custom_hereboy"):
                if p_dur_s >= 6.0 and voiced_frac >= 0.45:
                    if spec.slug not in copysyn_candidates:
                        copysyn_candidates[spec.slug] = (phrase_id, p_wav)

            total_frames += len(uv)
            total_voiced_frames += int(np.sum(uv))
            total_active_frames += int(np.sum(p_db > -38.0))

            phrase_records.append(
                {
                    "phrase_id": phrase_id,
                    "npz_path": str(npz_path),
                    "start_s": round(p_start_s, 3),
                    "end_s": round(p_end_s, 3),
                    "duration_s": round(p_dur_s, 3),
                    "n_frames": int(len(uv)),
                    "n_phonemes": int(len(item["dur_cur_ph"])),
                    "voiced_pct": round(100.0 * voiced_frac, 1),
                    "n_breaths": int(sum(1 for seg in raw_phonemes if seg["ph"] == "br")),
                    "align_src": phrase_align_src,
                    "lyrics": lyric_str,
                }
            )
            saved_idx += 1

        # Fallback candidate if none had voiced_frac >= 0.45
        if spec.slug in ("custom_mystic", "custom_hereboy") and spec.slug not in copysyn_candidates and phrase_records:
            best_pr = max(phrase_records, key=lambda r: (r["duration_s"] >= 6.0, r["voiced_pct"]))
            s0 = int(round(best_pr["start_s"] * SR))
            s1 = int(round(best_pr["end_s"] * SR))
            copysyn_candidates[spec.slug] = (best_pr["phrase_id"], wav_clean[s0:s1])

        all_m = np.concatenate(voiced_midis) if voiced_midis else np.array([60.0], dtype=np.float64)
        med_midi = float(np.median(all_m))
        p05_midi = float(np.percentile(all_m, 5))
        p95_midi = float(np.percentile(all_m, 95))
        clean_minutes = (total_frames / FRAME_RATE_HZ) / 60.0
        active_minutes = (total_active_frames / FRAME_RATE_HZ) / 60.0
        voiced_pct = 100.0 * total_voiced_frames / max(total_frames, 1)

        snippet = " / ".join(sample_lyrics_parts)[:110]
        print(
            f"  [Done] {saved_idx} phrases | {clean_minutes:.2f} min ({active_minutes:.2f} active min) | "
            f"MIDI med={med_midi:.1f} [{p05_midi:.1f}..{p95_midi:.1f}] | voiced={voiced_pct:.1f}% | "
            f"elapsed={time.time() - t0:.1f}s",
            flush=True,
        )
        print(f"  [Lyrics] {snippet}", flush=True)

        manifest_singers.append(
            {
                "singer_id": spec.singer_id,
                "slug": spec.slug,
                "lang": spec.lang,
                "source_wav": str(src_wav),
                "clean_wav": str(clean_wav_path),
                "align_mode": align_mode,
                "align_stats": align_stats,
                "audio_meta": audio_meta,
                "phrase_count": saved_idx,
                "clean_minutes": round(clean_minutes, 3),
                "active_minutes": round(active_minutes, 3),
                "median_midi": round(med_midi, 2),
                "midi_p05": round(p05_midi, 2),
                "midi_p95": round(p95_midi, 2),
                "voiced_pct": round(voiced_pct, 2),
                "sample_lyrics": snippet,
                "phrases": phrase_records,
            }
        )

    # Merge with existing manifest when --only is used so all 7 singers remain present
    manifest_path = REF_CUSTOM_DIR / on_disk("custom_manifest.json")
    if only_set and manifest_path.is_file():
        prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        by_slug = {s["slug"]: s for s in prev_manifest.get("singers", [])}
        for s in manifest_singers:
            by_slug[s["slug"]] = s
        manifest_singers = [by_slug[t.slug] for t in CUSTOM_TRACKS if t.slug in by_slug]
        prev_cs = prev_manifest.get("vocos_cpu_copysyn_check", {})
    else:
        prev_cs = {}

    # Step 5: Byte-for-byte schema verification across ALL Custom .npz files on disk
    all_npz_on_disk = sorted(CACHE_CUSTOM_DIR.glob("*/*.npz"))
    human_npzs = sorted(CACHE_HUMAN_DIR.glob("*.npz"))
    assert human_npzs, f"No reference .npz found in {CACHE_HUMAN_DIR}"
    schema_report = verify_npz_schema(all_npz_on_disk, human_npzs[0])
    print(
        f"\n[Schema] Verified {schema_report['verified_files']} Custom .npz files against {schema_report['reference_human_npz']} "
        f"| phoneme IDs in {schema_report['phoneme_id_range']} | MATCH={schema_report['schema_match']}",
        flush=True,
    )

    # Step 6: Vocos CPU copy-synthesis sanity check on custom_mystic & custom_hereboy
    copysyn_report: Dict[str, Any] = dict(prev_cs) if isinstance(prev_cs, dict) else {}
    if copysyn_candidates:
        print("\n[Vocos CPU Check] Running copy-synthesis on custom_mystic & custom_hereboy...", flush=True)
        new_cs = run_vocos_cpu_copysyn_check(
            copysyn_candidates, mel_fn, REF_CUSTOM_DIR / "copysyn_check"
        )
        copysyn_report.update(new_cs)
        for slug, info in copysyn_report.items():
            if isinstance(info, dict):
                print(
                    f"  [{slug}] phrase={info['phrase_id']} dur={info['duration_s']}s "
                    f"mel_l1={info['mel_l1']:.4f} (act={info['mel_l1_active']:.4f}, hf={info['hf_mel_l1']:.4f}) "
                    f"rms={info['ref_rms']:.4f}->{info['syn_rms']:.4f}",
                    flush=True,
                )

    # Step 7: Save unified manifest
    manifest = {
        "schema_version": "custom_voxflow2_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target_active_rms": TARGET_STUDIO_ACTIVE_RMS,
        "singer_id_offset": 22,
        "total_singers": len(manifest_singers),
        "total_phrases": len(all_npz_on_disk),
        "total_clean_minutes": round(sum(s["clean_minutes"] for s in manifest_singers), 3),
        "total_active_minutes": round(sum(s["active_minutes"] for s in manifest_singers), 3),
        "schema_verification": schema_report,
        "vocos_cpu_copysyn_check": copysyn_report,
        "singers": manifest_singers,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[Manifest] Saved {manifest_path} | Total: {manifest['total_singers']} singers, "
        f"{manifest['total_phrases']} phrases, {manifest['total_clean_minutes']:.2f} min "
        f"({manifest['total_active_minutes']:.2f} active min) in {time.time() - t_start:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
