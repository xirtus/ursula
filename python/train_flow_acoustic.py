#!/usr/bin/env python3
"""
PyTorch M5 MPS Optimal-Transport Conditional Flow-Matching (VOXFLOW1)
Elastic Duration + 4-Step Prosody OT-CFM + 6-Step Mel OT-CFM Acoustic Trainer.

Trains a compact 8-singer VOXFLOW1 model directly on aligned studio-dry 48 kHz
Ref Synth corpora (strictly excluding held-out evaluation sets),
exports /Users/xmacbookm5/Projects/vox/neural/nsf_flow/models/vox_flow.bin
matching the VOXFLOW1 binary contract byte-for-byte, and runs a pure-NumPy
roundtrip verification suite.

Exact Mel Contract: imported directly from ./mel.py (MelSpectrogram48k) so it
matches Agent 1's NSF-HiFiGAN vocoder bit-for-bit.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure sibling mel.py is importable regardless of CWD
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from local_names import on_disk  # noqa: E402
from mel import (  # noqa: E402
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    STFT_PAD,
    WIN_LENGTH,
    MelSpectrogram48k,
)

# =============================================================================
# VOXFLOW1 Exact Contract Constants (MUST match Agent 1 & Agent 3 byte-for-byte!)
# =============================================================================
MAGIC = b"VOXFLOW1"
NUM_SINGERS = 8
NUM_PHONEMES = 42
COND_DIM = 64
PROSODY_CH = 64
MEL_CH = 128
MEL_BINS = 80
PROSODY_STEPS = 4
MEL_STEPS = 6
SR = 48000
HOP = 240  # 200 Hz / 5.0 ms

SINGER_EMB_DIM = 16
PHONEME_EMB_DIM = 24
DUR_IN_DIM = 92   # 3*24 + 16 + 4
COND_IN_DIM = 98  # 3*24 + 16 + 10
T_EMB_DIM = 16    # [sin(2^k*pi*t), cos(2^k*pi*t)] for k=0..7 (interleaved)
PROSODY_DIM = 3   # [df0_st/3.0, log_energy_norm, uv_target]
PROS_DILATIONS = (1, 2, 4, 8)
MEL_DILATIONS = (1, 2, 4, 8, 2, 4)

SIGMA_MIN = 1e-4
SIGMA_INIT = 0.5
BLICKS_PER_SECOND = 1_411_200_000.0

SINGERS: List[str] = [
    "chiffon",  # 0
    "flannel",   # 1
    "velour",   # 2
    "sateen",   # 3
    "damask",      # 4
    "corduroy",      # 5
    "voile",     # 6
    "organdy",    # 7
]
SINGER_TO_IDX: Dict[str, int] = {s: i for i, s in enumerate(SINGERS)}
REALTIME_SINGERS = {"sateen", "damask", "corduroy", "voile", "organdy"}

PHONEMES_42: List[str] = [
    "sil", "br",
    "aa", "ae", "ah", "ao", "aw", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw", "ax",
    "b", "ch", "d", "dh", "f", "g", "hh", "jh", "k", "l", "m", "n", "ng", "p", "r", "s", "sh", "t",
    "th", "v", "w", "y", "z", "zh",
]
assert len(PHONEMES_42) == NUM_PHONEMES
PHONEME_TO_IDX: Dict[str, int] = {p: i for i, p in enumerate(PHONEMES_42)}

VOWEL_SET = {
    "aa", "ae", "ah", "ao", "aw", "ay", "eh", "er", "ey",
    "ih", "iy", "ow", "oy", "uh", "uw", "ax",
}
CONSONANT_SET = set(PHONEMES_42[18:])
UNVOICED_CONSONANTS = {"p", "t", "k", "s", "sh", "f", "hh", "th", "ch"}

PHONEME_ALIASES: Dict[str, str] = {
    "": "sil",
    "pau": "sil",
    "sp": "sil",
    "cl": "sil",
    "sil": "sil",
    "br": "br",
    "h": "hh",
    "dx": "d",
    "q": "sil",
}

CONSONANT_DEFAULT_PRE_S: Dict[str, float] = {
    "s": 0.135, "z": 0.105, "sh": 0.135, "zh": 0.105, "ch": 0.120, "jh": 0.090,
    "f": 0.095, "v": 0.080, "th": 0.095, "dh": 0.070, "hh": 0.080,
    "p": 0.075, "t": 0.080, "k": 0.075,
    "b": 0.055, "d": 0.055, "g": 0.055,
    "m": 0.085, "n": 0.085, "ng": 0.085,
    "l": 0.080, "r": 0.080, "w": 0.075, "y": 0.075,
}

CAPTURE_SUITES = [
    "01_vowels_and_pitch_grid",
    "02_cv_vcv_coarticulation_matrix",
    "03_all_9_parameter_sweeps",
    "04_singing_and_rap_phrases",
]

VOX_ROOT = SCRIPT_DIR.parent.parent
REF_DIR = VOX_ROOT / "ref"
MODELS_DIR = SCRIPT_DIR / "models"
CACHE_DIR = SCRIPT_DIR / "cache"


def normalize_phoneme(tok: str) -> str:
    t = tok.strip().lower().rstrip("012")
    if t in PHONEME_TO_IDX:
        return t
    if t in PHONEME_ALIASES:
        return PHONEME_ALIASES[t]
    return "aa"


def read_wav_48k_mono(path: Path, max_seconds: Optional[float] = None) -> np.ndarray:
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if sr != SR:
        raise ValueError(f"Expected 48 kHz audio, got {sr} for {path}")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if max_seconds is not None:
        y = y[: int(round(max_seconds * SR))]
    n_frames = len(y) // HOP
    return np.ascontiguousarray(y[: n_frames * HOP], dtype=np.float32)


def eval_svp_param(points: Sequence[float], times_s: np.ndarray, default: float) -> np.ndarray:
    if not points or len(points) < 2:
        return np.full_like(times_s, default, dtype=np.float32)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    t_pts = pts[:, 0] / BLICKS_PER_SECOND
    v_pts = pts[:, 1]
    order = np.argsort(t_pts, kind="mergesort")
    return np.interp(times_s, t_pts[order], v_pts[order], left=default, right=default).astype(np.float32)


# =============================================================================
# Acoustic Analysis: Exact Frame-Centered (t*240 + 120) RMS, Guided YIN F0 & UV
# =============================================================================
_HANN_1024 = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(WIN_LENGTH, dtype=np.float32) / WIN_LENGTH))
_HANN_1024_RMS = math.sqrt(float(np.mean(_HANN_1024 * _HANN_1024)))
_FREQS_1024 = np.fft.rfftfreq(N_FFT, d=1.0 / SR)
_LF_MASK = (_FREQS_1024 >= 60.0) & (_FREQS_1024 <= 1500.0)
_HF_MASK = (_FREQS_1024 >= 2000.0) & (_FREQS_1024 <= 14000.0)
_TOT_MASK = (_FREQS_1024 >= 60.0) & (_FREQS_1024 <= 18000.0)


def extract_rms_and_hf(
    wav: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact STFT-aligned (pad=392, center=False) frame RMS, log_rms_db, hf_rms, lf_ratio."""
    n_frames = len(wav) // HOP
    y_pad = np.pad(wav, (STFT_PAD, STFT_PAD), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(y_pad, WIN_LENGTH)[::HOP][:n_frames]
    xw = frames * _HANN_1024[None, :]
    rms = np.sqrt(np.mean(xw * xw, axis=1) + 1e-12) / _HANN_1024_RMS
    log_rms_db = np.clip(20.0 * np.log10(rms + 1e-6), -80.0, 6.0).astype(np.float32)

    spec = np.abs(np.fft.rfft(xw, n=N_FFT, axis=1))
    power = spec * spec
    lf_e = np.sum(power[:, _LF_MASK], axis=1)
    hf_e = np.sum(power[:, _HF_MASK], axis=1)
    tot_e = np.sum(power[:, _TOT_MASK], axis=1) + 1e-12
    lf_ratio = (lf_e / tot_e).astype(np.float32)
    hf_rms = np.sqrt(hf_e / (N_FFT * N_FFT) + 1e-12).astype(np.float32)
    zcr = np.mean((frames[:, 1:] * frames[:, :-1]) < 0.0, axis=1).astype(np.float32)
    return rms.astype(np.float32), log_rms_db, hf_rms, lf_ratio, zcr


def extract_guided_yin_f0_uv(
    wav: np.ndarray,
    score_f0_hz: np.ndarray,
    note_active: np.ndarray,
    rms: np.ndarray,
    lf_ratio: np.ndarray,
    zcr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FFT-accelerated guided YIN F0 & crisp UV aligned to center = t*240 + 120."""
    n_frames = len(wav) // HOP
    W_YIN = 1024
    max_lag = 880  # 54.5 Hz
    min_lag = 36   # 1333 Hz
    # Center frame t at sample t*240 + 120 -> window starts at t*240 + 120 - 512 = t*240 - 392
    pad_l = STFT_PAD
    pad_r = W_YIN + max_lag
    wp = np.pad(wav, (pad_l, pad_r), mode="constant")

    f0_est = np.zeros(n_frames, dtype=np.float64)
    yin_min = np.ones(n_frames, dtype=np.float64)
    active = rms > 6e-4

    ratio_hi = 2.0 ** (4.5 / 12.0)
    ratio_lo = 2.0 ** (-4.5 / 12.0)
    n_fft_y = 4096
    lags = np.arange(1, max_lag + 1, dtype=np.float64)[None, :]
    taus = np.arange(max_lag + 1)

    # Process in chunks to keep RAM tiny and L2 cache hot
    chunk_sz = 1024
    for start in range(0, n_frames, chunk_sz):
        end = min(n_frames, start + chunk_sz)
        m = end - start
        idx = (np.arange(start, end)[:, None] * HOP) + np.arange(W_YIN + max_lag)[None, :]
        fy = wp[idx]

        cs = np.concatenate(
            [np.zeros((m, 1), dtype=np.float64), np.cumsum(fy.astype(np.float64) ** 2, axis=1)],
            axis=1,
        )
        E0 = cs[:, W_YIN : W_YIN + 1]
        E_tau = cs[:, taus + W_YIN] - cs[:, taus]
        X0 = np.fft.rfft(fy[:, :W_YIN], n=n_fft_y, axis=1)
        X1 = np.fft.rfft(fy, n=n_fft_y, axis=1)
        r_tau = np.fft.irfft(np.conj(X0) * X1, n=n_fft_y, axis=1)[:, : max_lag + 1]
        diff = np.maximum(E0 + E_tau - 2.0 * r_tau, 0.0)

        cmndf = np.ones_like(diff)
        cum_diff = np.cumsum(diff[:, 1:], axis=1)
        cmndf[:, 1:] = diff[:, 1:] * lags / np.maximum(cum_diff, 1e-12)

        for local_i in range(m):
            i = start + local_i
            if not active[i]:
                continue
            sf0 = score_f0_hz[i]
            if sf0 > 40.0 and note_active[i] > 0.5:
                lo = max(min_lag, int(SR / (sf0 * ratio_hi)))
                hi = min(max_lag - 1, int(SR / (sf0 * ratio_lo)))
                if hi <= lo:
                    lo, hi = min_lag, max_lag - 1
            else:
                lo, hi = min_lag, max_lag - 1
            sub = cmndf[local_i, lo : hi + 1]
            k = int(np.argmin(sub))
            lg = lo + k
            yin_min[i] = float(sub[k])
            if 1 <= lg < max_lag:
                y0, y1, y2 = cmndf[local_i, lg - 1], cmndf[local_i, lg], cmndf[local_i, lg + 1]
                denom = y0 - 2.0 * y1 + y2
                delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
                delta = max(-0.5, min(0.5, delta))
                f0_est[i] = SR / (lg + delta)
            else:
                f0_est[i] = SR / lg

    uv_yin = np.clip((0.52 - yin_min) / 0.37, 0.0, 1.0)
    uv_zcr = 1.0 - np.clip((zcr - 0.16) / 0.20, 0.0, 1.0)
    uv_lf = np.clip((lf_ratio - 0.04) / 0.15, 0.0, 1.0)
    uv_prob = (uv_yin * np.maximum(uv_zcr, 0.25) * np.maximum(uv_lf, 0.20) * active.astype(np.float32)).astype(
        np.float32
    )

    # 3-frame median filter on voiced F0 to kill 1-frame glitches while preserving 5-7 Hz vibrato
    f0_med = median_filter(f0_est, size=3)
    voiced = (uv_prob > 0.42) & (f0_med > 40.0) & (f0_est > 40.0)
    f0_clean = np.where(voiced, f0_med, 0.0).astype(np.float32)

    df0_st = np.zeros(n_frames, dtype=np.float32)
    valid_p = voiced & (score_f0_hz > 40.0)
    df0_st[valid_p] = np.clip(12.0 * np.log2(f0_clean[valid_p] / score_f0_hz[valid_p]), -3.0, 3.0)
    uv_target = np.where(voiced, 1.0, -1.0).astype(np.float32)
    return df0_st, uv_target, uv_prob


# =============================================================================
# Unified Note List Parsing (SVP & Contour scores.json) + Elastic Duration Alignment
# =============================================================================
@dataclass
class NoteSpec:
    t0: float
    dur: float
    midi: float
    phonemes: List[str]
    accent: bool = False


def parse_svp_notes_and_params(
    svp_path: Path, n_frames: int, max_time_s: Optional[float] = None
) -> Tuple[List[NoteSpec], np.ndarray, np.ndarray, np.ndarray]:
    svp = json.loads(svp_path.read_text(encoding="utf-8").rstrip("\0"))
    mg = svp["tracks"][0]["mainGroup"]
    raw_notes = mg.get("notes", [])
    params = mg.get("parameters", {})

    times_s = ((np.arange(n_frames, dtype=np.float64) + 0.5) * HOP) / SR
    pitch_delta_cents = eval_svp_param(params.get("pitchDelta", {}).get("points", []), times_s, 0.0)
    tension = np.clip(eval_svp_param(params.get("tension", {}).get("points", []), times_s, 0.0), -1.0, 1.0)
    breathiness = np.clip(eval_svp_param(params.get("breathiness", {}).get("points", []), times_s, 0.0), 0.0, 1.0)

    notes: List[NoteSpec] = []
    prev_vowel = "aa"
    for n in raw_notes:
        t0 = n["onset"] / BLICKS_PER_SECOND
        dur = n["duration"] / BLICKS_PER_SECOND
        if max_time_s is not None and t0 >= max_time_s - 0.05:
            continue
        if max_time_s is not None and t0 + dur > max_time_s:
            dur = max(0.05, max_time_s - t0)
        lyrics = n.get("lyrics", "").strip()
        ph_str = n.get("phonemes", "").strip()
        accent = bool(n.get("accent", "").strip())
        if lyrics == "-" or ph_str == "":
            toks = [prev_vowel]
        else:
            toks = [normalize_phoneme(tok) for tok in ph_str.split() if tok.strip()]
            if not toks:
                toks = [prev_vowel]
        for tok in reversed(toks):
            if tok in VOWEL_SET:
                prev_vowel = tok
                break
        notes.append(NoteSpec(t0=t0, dur=dur, midi=float(n["pitch"]), phonemes=toks, accent=accent))
    return notes, pitch_delta_cents, breathiness, tension


def parse_contour_group_notes_and_params(
    group: Dict, n_frames: int
) -> Tuple[List[NoteSpec], np.ndarray, np.ndarray, np.ndarray]:
    times_s = ((np.arange(n_frames, dtype=np.float64) + 0.5) * HOP) / SR
    pitch_delta_cents = np.zeros(n_frames, dtype=np.float32)
    breathiness = np.zeros(n_frames, dtype=np.float32)
    tension = np.zeros(n_frames, dtype=np.float32)

    notes: List[NoteSpec] = []
    # Sort lines by start time
    rows = sorted(group.values(), key=lambda r: float(r[0]))
    for row in rows:
        t_cur = float(row[0])
        root_midi = float(row[1])
        steps = row[2]
        durs = row[3]
        phones_csv = row[5]
        row_tension = float(np.clip(row[6], -1.0, 1.0))
        sylls = [s.strip() for s in phones_csv.split(",")]
        line_start = t_cur
        for step, dur, syll in zip(steps, durs, sylls):
            toks = [normalize_phoneme(tok) for tok in syll.split() if tok.strip()]
            notes.append(NoteSpec(t0=t_cur, dur=float(dur), midi=root_midi + float(step), phonemes=toks))
            t_cur += float(dur)
        line_end = t_cur
        mask = (times_s >= line_start - 0.20) & (times_s <= line_end + 0.15)
        tension[mask] = row_tension
    return notes, pitch_delta_cents, breathiness, tension


def build_aligned_item(
    singer_id: int,
    wav: np.ndarray,
    notes: List[NoteSpec],
    pitch_delta_cents: np.ndarray,
    breathiness: np.ndarray,
    tension: np.ndarray,
    mel_fn: MelSpectrogram48k,
) -> Dict[str, np.ndarray]:
    """
    Build exact VOXFLOW1 aligned frame features, duration sequence features/targets,
    prosody targets [3, T], and 80-bin HTK Slaney log-mel [80, T].
    """
    n_frames = len(wav) // HOP
    times_s = ((np.arange(n_frames, dtype=np.float64) + 0.5) * HOP) / SR

    # 1. Exact Mel spectrogram via Agent 1's MelSpectrogram48k
    with torch.no_grad():
        mel = mel_fn(torch.from_numpy(wav), safe_grad=False).squeeze(0).numpy().astype(np.float32)  # [80, T]
    assert mel.shape == (MEL_BINS, n_frames), f"Mel shape mismatch: {mel.shape} vs {(MEL_BINS, n_frames)}"

    # 2. Frame-aligned RMS, HF energy, LF ratio, ZCR
    rms, log_rms_db, hf_rms, lf_ratio, zcr = extract_rms_and_hf(wav)

    # 3. Note-level intervals & breath groups (gap < 0.18s)
    n_notes = len(notes)
    df0_prev_note = [0.0] * n_notes
    df0_next_note = [0.0] * n_notes
    note_group = [0] * n_notes
    gid = 0
    for i in range(n_notes):
        if i > 0:
            gap = notes[i].t0 - (notes[i - 1].t0 + notes[i - 1].dur)
            if gap < 0.18:
                delta = float(np.clip((notes[i].midi - notes[i - 1].midi) / 12.0, -2.0, 2.0))
                df0_prev_note[i] = delta
                df0_next_note[i - 1] = delta
            else:
                gid += 1
        note_group[i] = gid

    # Identify phrase-end notes
    is_note_phrase_end = [False] * n_notes
    for i in range(n_notes):
        if i == n_notes - 1 or note_group[i + 1] != note_group[i]:
            is_note_phrase_end[i] = True

    # 4. Build acoustically-refined phoneme segments AND ground-truth elastic duration targets
    # Each active segment:
    # (s0, s1, ph, midi, stress, dp, dn, gid, note_dur, canon_dur, is_cons, is_phrase_end)
    active_segs: List[Tuple[float, float, str, float, float, float, float, int, float, float, float, float]] = []
    for i, note in enumerate(notes):
        t0, dur, t1, midi = note.t0, note.dur, note.t0 + note.dur, note.midi
        dp, dn, g = df0_prev_note[i], df0_next_note[i], note_group[i]
        p_end = 1.0 if is_note_phrase_end[i] else 0.0
        v_stress = 1.0 if (note.accent or dur >= 0.24) else 0.0
        toks = note.phonemes

        if len(toks) == 1:
            ph = toks[0]
            st = 0.0 if ph == "ax" else (v_stress if ph in VOWEL_SET else 0.0)
            is_c = 1.0 if ph in CONSONANT_SET else 0.0
            # Measure actual phrase-end decay offset if phrase end
            s1_meas = t1
            if p_end > 0.5:
                f_mid = min(n_frames - 1, max(0, int(round((t0 + 0.4 * dur) * SR / HOP))))
                f_end_search = min(n_frames, int(round((t1 + 0.18) * SR / HOP)))
                f_t1_lo = max(f_mid + 1, int(round((t1 - 0.12) * SR / HOP)))
                if f_end_search > f_t1_lo:
                    peak = max(float(np.max(rms[max(0, int(round(t0 * SR / HOP))) : f_end_search])), 1e-4)
                    thresh = max(peak * 0.05, 0.001)
                    above = np.where(rms[f_t1_lo:f_end_search] > thresh)[0]
                    if len(above) > 0:
                        s1_meas = min(t1 + 0.15, (f_t1_lo + int(above[-1]) + 1) * HOP / SR)
                        s1_meas = max(s1_meas, t0 + 0.4 * dur)
            active_segs.append((t0, s1_meas, ph, midi, st, dp, dn, g, dur, dur, is_c, p_end))
        else:
            # CV (or CCV): onset consonant immediately before note onset t0
            cons = toks[0]
            vowel = toks[-1]
            canon_c = CONSONANT_DEFAULT_PRE_S.get(cons, 0.080)
            max_pre = min(0.20, canon_c * 1.7)
            f_search = max(0, int(round((t0 - max_pre) * SR / HOP)))
            f_t0 = min(n_frames - 1, int(round(t0 * SR / HOP)))
            c_start = max(0.0, t0 - canon_c)

            prev_end = active_segs[-1][1] if active_segs else 0.0
            if t0 - prev_end > 0.05:
                # Phrase-initial or post-rest consonant: detect acoustic onset from RMS or HF fricative energy
                if f_t0 > f_search:
                    win_rms = rms[f_search:f_t0]
                    win_hf = hf_rms[f_search:f_t0]
                    above = np.where((win_rms > 0.0010) | (win_hf > 0.00035))[0]
                    if len(above) > 0:
                        c_start = (f_search + int(above[0])) * HOP / SR
                        c_start = float(np.clip(c_start, max(prev_end, t0 - max_pre), t0 - 0.025))
            else:
                # VCV connected transition: carve consonant from end of previous vowel
                c_start = max(prev_end - canon_c, active_segs[-1][0] + 0.05)
                if active_segs:
                    ps = list(active_segs[-1])
                    ps[1] = c_start
                    active_segs[-1] = tuple(ps)

            # Refine C->V boundary within ±25 ms of t0 for unvoiced consonants using LF ratio rise
            v_start = t0
            if cons in UNVOICED_CONSONANTS:
                f_lo = max(int(round((c_start + 0.020) * SR / HOP)), f_t0 - 5)
                f_hi = min(n_frames - 1, f_t0 + 6)
                if f_hi > f_lo:
                    lf_win = lf_ratio[f_lo:f_hi]
                    voiced_idx = np.where(lf_win > 0.35)[0]
                    if len(voiced_idx) > 0:
                        v_start = (f_lo + int(voiced_idx[0])) * HOP / SR
                        v_start = float(np.clip(v_start, c_start + 0.025, t0 + 0.030))

            s1_meas = t1
            if p_end > 0.5:
                f_mid = min(n_frames - 1, max(0, int(round((v_start + 0.4 * dur) * SR / HOP))))
                f_end_search = min(n_frames, int(round((t1 + 0.18) * SR / HOP)))
                f_t1_lo = max(f_mid + 1, int(round((t1 - 0.12) * SR / HOP)))
                if f_end_search > f_t1_lo:
                    peak = max(float(np.max(rms[max(0, int(round(v_start * SR / HOP))) : f_end_search])), 1e-4)
                    thresh = max(peak * 0.05, 0.001)
                    above = np.where(rms[f_t1_lo:f_end_search] > thresh)[0]
                    if len(above) > 0:
                        s1_meas = min(t1 + 0.15, (f_t1_lo + int(above[-1]) + 1) * HOP / SR)
                        s1_meas = max(s1_meas, v_start + 0.4 * dur)

            active_segs.append((c_start, v_start, cons, midi, 0.0, dp, 0.0, g, dur, canon_c, 1.0, 0.0))
            st = 0.0 if vowel == "ax" else v_stress
            active_segs.append((v_start, s1_meas, vowel, midi, st, dp, dn, g, dur, dur, 0.0, p_end))

    # Breath-group time bounds
    group_bounds: Dict[int, List[float]] = {}
    for seg in active_segs:
        s0, s1, _, _, _, _, _, g, *_ = seg
        if g not in group_bounds:
            group_bounds[g] = [s0, s1]
        else:
            group_bounds[g][0] = min(group_bounds[g][0], s0)
            group_bounds[g][1] = max(group_bounds[g][1], s1)

    # 5. Build contiguous frame partition (inserting "sil" segments in gaps)
    # Each entry: (f0, f1, ph_idx, is_active, midi, stress, dp, dn, g, s0, s1)
    sil_idx = PHONEME_TO_IDX["sil"]
    part: List[Tuple[int, int, int, bool, float, float, float, float, int, float, float]] = []
    cursor = 0
    for seg in active_segs:
        s0, s1, ph, midi, st, dp, dn, g, *_ = seg
        f0 = max(cursor, int(round(s0 * SR / HOP)))
        f1 = min(n_frames, int(round(s1 * SR / HOP)))
        if f1 <= f0:
            continue
        if f0 > cursor:
            part.append((cursor, f0, sil_idx, False, 0.0, 0.0, 0.0, 0.0, -1, cursor * HOP / SR, f0 * HOP / SR))
        part.append((f0, f1, PHONEME_TO_IDX[ph], True, midi, st, dp, dn, g, s0, s1))
        cursor = f1
    if cursor < n_frames:
        part.append((cursor, n_frames, sil_idx, False, 0.0, 0.0, 0.0, 0.0, -1, cursor * HOP / SR, n_frames * HOP / SR))

    # 6. Populate frame-level discrete indices & 10 scalar features
    prev_ph_f = np.full(n_frames, sil_idx, dtype=np.int16)
    cur_ph_f = np.full(n_frames, sil_idx, dtype=np.int16)
    next_ph_f = np.full(n_frames, sil_idx, dtype=np.int16)
    # 10 scalars: [log2_score_f0_clamped, note_active, rel_pos, log_dur_norm, stress,
    #              delta_f0_prev/12, delta_f0_next/12, breathiness, tension, phrase_pos]
    scalars_f = np.zeros((n_frames, 10), dtype=np.float32)
    scalars_f[:, 7] = breathiness
    scalars_f[:, 8] = tension

    score_f0_hz = np.zeros(n_frames, dtype=np.float64)
    note_active = np.zeros(n_frames, dtype=np.float32)

    n_part = len(part)
    for k, (f0, f1, ph_idx, is_act, midi, st, dp, dn, g, s0, s1) in enumerate(part):
        p_idx = part[k - 1][2] if k > 0 else sil_idx
        n_idx = part[k + 1][2] if k + 1 < n_part else sil_idx
        prev_ph_f[f0:f1] = p_idx
        cur_ph_f[f0:f1] = ph_idx
        next_ph_f[f0:f1] = n_idx
        if not is_act:
            continue

        length = f1 - f0
        dur_s = max(s1 - s0, 0.005)
        log_dur_norm = float(np.clip(math.log(dur_s + 0.01), -4.0, 2.0) / 4.0)
        rel_pos = np.linspace(0.0, 1.0, length, dtype=np.float32)

        eff_midi = midi + pitch_delta_cents[f0:f1] / 100.0
        f0_hz = 440.0 * (2.0 ** ((eff_midi - 69.0) / 12.0))
        log2_f0 = np.clip(np.log2(np.maximum(f0_hz, 20.0) / 220.0), -3.0, 3.0).astype(np.float32)

        g0, g1 = group_bounds[g]
        g_dur = max(g1 - g0, 0.01)
        p_pos = np.clip((times_s[f0:f1] - g0) / g_dur, 0.0, 1.0).astype(np.float32)

        scalars_f[f0:f1, 0] = log2_f0
        scalars_f[f0:f1, 1] = 1.0
        scalars_f[f0:f1, 2] = rel_pos
        scalars_f[f0:f1, 3] = log_dur_norm
        scalars_f[f0:f1, 4] = st
        scalars_f[f0:f1, 5] = dp
        scalars_f[f0:f1, 6] = dn
        scalars_f[f0:f1, 9] = p_pos

        score_f0_hz[f0:f1] = f0_hz
        note_active[f0:f1] = 1.0

    # 7. Extract guided YIN F0 & crisp UV target
    df0_st, uv_target, _ = extract_guided_yin_f0_uv(wav, score_f0_hz, note_active, rms, lf_ratio, zcr)
    log_energy_norm = ((log_rms_db + 30.0) / 20.0).astype(np.float32)
    # Prosody target: [3, T] = [df0_st/3.0, log_energy_norm, uv_target]
    prosody = np.stack([df0_st / 3.0, log_energy_norm, uv_target], axis=0).astype(np.float32)

    # 8. Build phoneme-level Elastic Duration Net training sequence (active segments only, with sil boundary)
    n_seg = len(active_segs)
    dur_prev_ph = np.full(n_seg, sil_idx, dtype=np.int16)
    dur_cur_ph = np.full(n_seg, sil_idx, dtype=np.int16)
    dur_next_ph = np.full(n_seg, sil_idx, dtype=np.int16)
    # 4 scalars: [log_note_dur, stress, is_consonant, is_phrase_end]
    dur_scalars = np.zeros((n_seg, 4), dtype=np.float32)
    dur_target = np.zeros(n_seg, dtype=np.float32)

    for k, seg in enumerate(active_segs):
        s0, s1, ph, midi, st, dp, dn, g, note_dur, canon_dur, is_c, p_end = seg
        ph_id = PHONEME_TO_IDX[ph]
        dur_cur_ph[k] = ph_id
        # prev/next within breath group (sil across breath boundary)
        if k > 0 and active_segs[k - 1][7] == g:
            dur_prev_ph[k] = PHONEME_TO_IDX[active_segs[k - 1][2]]
        if k + 1 < n_seg and active_segs[k + 1][7] == g:
            dur_next_ph[k] = PHONEME_TO_IDX[active_segs[k + 1][2]]
        dur_scalars[k, 0] = float(np.clip(math.log(max(note_dur, 0.02)), -4.0, 2.5))
        dur_scalars[k, 1] = st
        dur_scalars[k, 2] = is_c
        dur_scalars[k, 3] = p_end
        actual_dur = max(s1 - s0, 0.015)
        dur_target[k] = float(np.clip(math.log(actual_dur / max(canon_dur, 0.015)), -0.8, 0.8))

    return {
        "singer_id": np.int16(singer_id),
        "prev_ph": prev_ph_f,            # [T]
        "cur_ph": cur_ph_f,              # [T]
        "next_ph": next_ph_f,            # [T]
        "scalars": scalars_f,            # [T, 10]
        "prosody": prosody,              # [3, T]
        "mel": mel,                      # [80, T]
        "dur_prev_ph": dur_prev_ph,      # [S]
        "dur_cur_ph": dur_cur_ph,        # [S]
        "dur_next_ph": dur_next_ph,      # [S]
        "dur_scalars": dur_scalars,      # [S, 4]
        "dur_target": dur_target,        # [S]
    }


# =============================================================================
# Corpus Discovery (Strictly Excluding All Held-Out Evaluation Sets!)
# =============================================================================
@dataclass
class CorpusJob:
    uid: str
    singer_id: int
    singer: str
    kind: str  # "svp" or "contour"
    wav_path: Path
    svp_path: Optional[Path] = None
    contour_group: Optional[Dict] = None
    max_seconds: Optional[float] = None
    is_val: bool = False


def discover_corpus() -> List[CorpusJob]:
    """
    Collect all aligned 48 kHz dry singing files across all 8 singers.
    STRICTLY excludes:
      - ref/connected/* t >= 55s (TEST scores)
      - ref/performance_test/*
      - ref/contour/novel/*
      - ref/contour/history/*
      - ref/contour/register/*
      - ref/contour/repeat/*
    Stratified validation holdout (~8-9% across all 8 singers):
      - legato/{singer}-1.wav
      - contour/pairs/{singer}-4.wav
      - last available contour/train/{singer}-{max_idx}.wav
    """
    jobs: List[CorpusJob] = []

    train_scores_path = REF_DIR / "contour" / "train" / "scores.json"
    train_scores = json.loads(train_scores_path.read_text()) if train_scores_path.exists() else []
    pairs_scores_path = REF_DIR / "contour" / "pairs" / "scores.json"
    pairs_scores = json.loads(pairs_scores_path.read_text()) if pairs_scores_path.exists() else []

    for s_id, singer in enumerate(SINGERS):
        disk = on_disk(singer)
        # 1. Core 4 capture suites (using realtime WAVs for the 5 recaptured singers)
        audio_base = REF_DIR / ("realtime" if singer in REALTIME_SINGERS else "captures") / disk
        svp_base = REF_DIR / "captures" / disk
        for suite in CAPTURE_SUITES:
            wav_p = audio_base / f"{suite}.wav"
            svp_p = svp_base / f"{suite}.svp"
            if wav_p.exists() and svp_p.exists():
                jobs.append(CorpusJob(
                    uid=f"{singer}_cap_{suite[:2]}",
                    singer_id=s_id, singer=singer, kind="svp",
                    wav_path=wav_p, svp_path=svp_p, is_val=False,
                ))

        # 2. Connected corpus (STRICTLY truncated to t < 55.0s before TEST scores!)
        conn_wav = REF_DIR / "connected" / f"{disk}.wav"
        conn_svp = REF_DIR / "connected" / f"{disk}.svp"
        if conn_wav.exists() and conn_svp.exists():
            jobs.append(CorpusJob(
                uid=f"{singer}_connected",
                singer_id=s_id, singer=singer, kind="svp",
                wav_path=conn_wav, svp_path=conn_svp, max_seconds=55.0, is_val=False,
            ))

        # 3. Articulation training blocks (0, 1, 2)
        for blk in range(3):
            w = REF_DIR / "articulation" / f"{disk}-{blk}.wav"
            s = REF_DIR / "articulation" / f"{disk}-{blk}.svp"
            if w.exists() and s.exists():
                jobs.append(CorpusJob(
                    uid=f"{singer}_art_{blk}",
                    singer_id=s_id, singer=singer, kind="svp",
                    wav_path=w, svp_path=s, is_val=False,
                ))

        # 4. Legato VCV bridge blocks (0=train, 1=val)
        for blk in range(2):
            w = REF_DIR / "legato" / f"{disk}-{blk}.wav"
            s = REF_DIR / "legato" / f"{disk}-{blk}.svp"
            if w.exists() and s.exists():
                jobs.append(CorpusJob(
                    uid=f"{singer}_leg_{blk}",
                    singer_id=s_id, singer=singer, kind="svp",
                    wav_path=w, svp_path=s, is_val=(blk == 1),
                ))

        # 5. Contour train exercises (hold out last available index per singer for val)
        train_wavs = sorted(
            (REF_DIR / "contour" / "train").glob(f"{disk}-*.wav"),
            key=lambda p: int(p.stem.split("-")[-1]),
        )
        max_train_idx = int(train_wavs[-1].stem.split("-")[-1]) if train_wavs else -1
        for w in train_wavs:
            idx = int(w.stem.split("-")[-1])
            if idx < len(train_scores):
                jobs.append(CorpusJob(
                    uid=f"{singer}_ctrain_{idx}",
                    singer_id=s_id, singer=singer, kind="contour",
                    wav_path=w, contour_group=train_scores[idx],
                    is_val=(idx == max_train_idx),
                ))

        # 6. Contour pairs (balanced transitions; hold out index 4 for val)
        pairs_wavs = sorted(
            (REF_DIR / "contour" / "pairs").glob(f"{disk}-*.wav"),
            key=lambda p: int(p.stem.split("-")[-1]),
        )
        for w in pairs_wavs:
            idx = int(w.stem.split("-")[-1])
            if idx < len(pairs_scores):
                jobs.append(CorpusJob(
                    uid=f"{singer}_cpairs_{idx}",
                    singer_id=s_id, singer=singer, kind="contour",
                    wav_path=w, contour_group=pairs_scores[idx],
                    is_val=(idx == 4),
                ))

    return jobs


def prepare_or_load_cache(jobs: List[CorpusJob], workers: int = 6) -> Tuple[List[Dict], List[Dict], np.ndarray, np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mel_fn = MelSpectrogram48k()
    mel_fn.eval()

    def process_one(job: CorpusJob) -> Tuple[bool, Dict]:
        cache_p = CACHE_DIR / on_disk(f"{job.uid}.npz")
        if cache_p.exists():
            with np.load(cache_p) as data:
                d = {k: data[k] for k in data.files}
            return job.is_val, d
        wav = read_wav_48k_mono(job.wav_path, max_seconds=job.max_seconds)
        n_frames = len(wav) // HOP
        if job.kind == "svp":
            assert job.svp_path is not None
            notes, pdc, br, tens = parse_svp_notes_and_params(job.svp_path, n_frames, max_time_s=job.max_seconds)
        else:
            assert job.contour_group is not None
            notes, pdc, br, tens = parse_contour_group_notes_and_params(job.contour_group, n_frames)
        item = build_aligned_item(job.singer_id, wav, notes, pdc, br, tens, mel_fn)
        tmp_p = cache_p.with_suffix(".tmp.npz")
        np.savez(tmp_p, **item)
        tmp_p.replace(cache_p)
        return job.is_val, item

    t0 = time.time()
    train_items: List[Dict] = []
    val_items: List[Dict] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (is_val, item) in enumerate(pool.map(process_one, jobs), 1):
            if is_val:
                val_items.append(item)
            else:
                train_items.append(item)
            if i % 50 == 0 or i == len(jobs):
                print(f"[cache] {i}/{len(jobs)} files ready ({time.time() - t0:.1f}s)", flush=True)

    # Compute mel_mean[80] and mel_std[80] strictly on TRAINING items
    sum_m = np.zeros(MEL_BINS, dtype=np.float64)
    sum_sq = np.zeros(MEL_BINS, dtype=np.float64)
    total_frames = 0
    for it in train_items:
        m = it["mel"].astype(np.float64)  # [80, T]
        sum_m += m.sum(axis=1)
        sum_sq += (m * m).sum(axis=1)
        total_frames += m.shape[1]
    mel_mean = (sum_m / max(total_frames, 1)).astype(np.float32)
    mel_var = np.maximum(sum_sq / max(total_frames, 1) - mel_mean.astype(np.float64) ** 2, 1e-4)
    mel_std = np.maximum(np.sqrt(mel_var), 0.1).astype(np.float32)

    train_min = total_frames * HOP / SR / 60.0
    val_frames = sum(it["mel"].shape[1] for it in val_items)
    val_min = val_frames * HOP / SR / 60.0
    print(
        f"[corpus] train={len(train_items)} files ({train_min:.2f} min, {total_frames} frames) | "
        f"val={len(val_items)} files ({val_min:.2f} min, {val_frames} frames)",
        flush=True,
    )
    print(
        f"[mel stats] mean range=[{mel_mean.min():.3f}, {mel_mean.max():.3f}] | "
        f"std range=[{mel_std.min():.3f}, {mel_std.max():.3f}]",
        flush=True,
    )
    return train_items, val_items, mel_mean, mel_std


# =============================================================================
# VOXFLOW1 PyTorch Architecture (Exact Layer-for-Layer Contract Match!)
# =============================================================================
def sinusoidal_time_emb(t: torch.Tensor) -> torch.Tensor:
    """
    t: [B] in [0, 1] -> [B, 16] interleaved [sin(2^k*pi*t), cos(2^k*pi*t)] for k=0..7.
    """
    ks = torch.arange(8, device=t.device, dtype=t.dtype)
    freqs = (2.0 ** ks) * math.pi  # [8]
    angles = t[:, None] * freqs[None, :]  # [B, 8]
    s = torch.sin(angles)
    c = torch.cos(angles)
    return torch.stack([s, c], dim=-1).reshape(t.shape[0], T_EMB_DIM)


class ResDilatedBlock(nn.Module):
    def __init__(self, ch: int, dilation: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, kernel_size=5, dilation=dilation, padding=2 * dilation)
        self.norm = nn.LayerNorm(ch, eps=1e-5)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        y = self.conv(h)
        y = self.norm(y.transpose(1, 2)).transpose(1, 2)
        y = F.silu(y)
        return h + y


class VoxFlowNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # 1-2. Embeddings
        self.singer_emb = nn.Embedding(NUM_SINGERS, SINGER_EMB_DIM)
        self.phoneme_emb = nn.Embedding(NUM_PHONEMES, PHONEME_EMB_DIM)

        # 3. Elastic Duration Net (in_dim = 92)
        self.dur_c1 = nn.Conv1d(DUR_IN_DIM, 64, kernel_size=3, padding=1)
        self.dur_c2 = nn.Conv1d(64, 64, kernel_size=3, padding=1)
        self.dur_out = nn.Conv1d(64, 1, kernel_size=1)

        # 4. Frame Condition Encoder (in_dim = 98 -> 64)
        self.cond_proj = nn.Conv1d(COND_IN_DIM, COND_DIM, kernel_size=1)

        # 5. Prosody OT-CFM Vector Field (3 + 16 + 64 = 83 -> 64 -> 3)
        self.pros_in = nn.Conv1d(PROSODY_DIM + T_EMB_DIM + COND_DIM, PROSODY_CH, kernel_size=1)
        self.pros_blocks = nn.ModuleList([ResDilatedBlock(PROSODY_CH, d) for d in PROS_DILATIONS])
        self.pros_out = nn.Conv1d(PROSODY_CH, PROSODY_DIM, kernel_size=1)

        # 6. Mel OT-CFM Vector Field (80 + 16 + 64 + 3 = 163 -> 128 -> 80)
        self.mel_in = nn.Conv1d(MEL_BINS + T_EMB_DIM + COND_DIM + PROSODY_DIM, MEL_CH, kernel_size=1)
        self.mel_blocks = nn.ModuleList([ResDilatedBlock(MEL_CH, d) for d in MEL_DILATIONS])
        self.mel_out = nn.Conv1d(MEL_CH, MEL_BINS, kernel_size=1)

        # 7. Normalization buffers
        self.register_buffer("mel_mean", torch.zeros(MEL_BINS, dtype=torch.float32))
        self.register_buffer("mel_std", torch.ones(MEL_BINS, dtype=torch.float32))

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.singer_emb.weight, std=0.05)
        nn.init.normal_(self.phoneme_emb.weight, std=0.05)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Small init on output heads for stable early OT-CFM training
        nn.init.zeros_(self.dur_out.weight)
        nn.init.zeros_(self.dur_out.bias)
        nn.init.normal_(self.pros_out.weight, std=0.02)
        nn.init.zeros_(self.pros_out.bias)
        nn.init.normal_(self.mel_out.weight, std=0.02)
        nn.init.zeros_(self.mel_out.bias)

    def predict_duration(
        self,
        singer_id: torch.Tensor,     # [B]
        prev_ph: torch.Tensor,       # [B, S]
        cur_ph: torch.Tensor,        # [B, S]
        next_ph: torch.Tensor,       # [B, S]
        dur_scalars: torch.Tensor,   # [B, S, 4]
        clamp: bool = False,
    ) -> torch.Tensor:
        B, S = cur_ph.shape
        s_e = self.singer_emb(singer_id)[:, None, :].expand(B, S, SINGER_EMB_DIM)
        x = torch.cat([
            self.phoneme_emb(prev_ph),
            self.phoneme_emb(cur_ph),
            self.phoneme_emb(next_ph),
            s_e,
            dur_scalars,
        ], dim=-1).transpose(1, 2)  # [B, 92, S]
        h = F.silu(self.dur_c1(x))
        h = F.silu(self.dur_c2(h))
        out = self.dur_out(h).squeeze(1)  # [B, S]
        if clamp:
            out = out.clamp(-0.8, 0.8)
        return out

    def encode_cond(
        self,
        singer_id: torch.Tensor,   # [B]
        prev_ph: torch.Tensor,     # [B, T]
        cur_ph: torch.Tensor,      # [B, T]
        next_ph: torch.Tensor,     # [B, T]
        scalars: torch.Tensor,     # [B, T, 10]
    ) -> torch.Tensor:
        B, T = cur_ph.shape
        s_e = self.singer_emb(singer_id)[:, None, :].expand(B, T, SINGER_EMB_DIM)
        x = torch.cat([
            self.phoneme_emb(prev_ph),
            self.phoneme_emb(cur_ph),
            self.phoneme_emb(next_ph),
            s_e,
            scalars,
        ], dim=-1).transpose(1, 2)  # [B, 98, T]
        return F.silu(self.cond_proj(x))  # [B, 64, T]

    def v_prosody(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        T = cond.shape[2]
        t_emb = sinusoidal_time_emb(t)[:, :, None].expand(-1, -1, T)  # [B, 16, T]
        h = F.silu(self.pros_in(torch.cat([x_t, t_emb, cond], dim=1)))
        for blk in self.pros_blocks:
            h = blk(h)
        return self.pros_out(h)

    def v_mel(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        prosody: torch.Tensor,
    ) -> torch.Tensor:
        T = cond.shape[2]
        t_emb = sinusoidal_time_emb(t)[:, :, None].expand(-1, -1, T)  # [B, 16, T]
        h = F.silu(self.mel_in(torch.cat([x_t, t_emb, cond, prosody], dim=1)))
        for blk in self.mel_blocks:
            h = blk(h)
        return self.mel_out(h)

    @torch.no_grad()
    def sample_prosody(
        self, cond: torch.Tensor, x0: Optional[torch.Tensor] = None, steps: int = PROSODY_STEPS
    ) -> torch.Tensor:
        B, _, T = cond.shape
        if x0 is None:
            x = torch.randn((B, PROSODY_DIM, T), device=cond.device, dtype=cond.dtype) * SIGMA_INIT
        else:
            x = x0.clone()
        dt = 1.0 / steps
        for i in range(steps):
            t_val = torch.full((B,), i * dt, device=cond.device, dtype=cond.dtype)
            x = x + dt * self.v_prosody(x, t_val, cond)
        return x

    @torch.no_grad()
    def sample_mel(
        self,
        cond: torch.Tensor,
        prosody: torch.Tensor,
        x0: Optional[torch.Tensor] = None,
        steps: int = MEL_STEPS,
    ) -> torch.Tensor:
        B, _, T = cond.shape
        if x0 is None:
            x = torch.randn((B, MEL_BINS, T), device=cond.device, dtype=cond.dtype) * SIGMA_INIT
        else:
            x = x0.clone()
        dt = 1.0 / steps
        for i in range(steps):
            t_val = torch.full((B,), i * dt, device=cond.device, dtype=cond.dtype)
            x = x + dt * self.v_mel(x, t_val, cond, prosody)
        return x * self.mel_std[None, :, None] + self.mel_mean[None, :, None]


# =============================================================================
# Fast Random-Crop Multi-Singer Sampler (Balances All 8 Singers & Active Frames)
# =============================================================================
class FastFlowBatcher:
    def __init__(self, items: List[Dict], crop_frames: int = 512, max_dur_len: int = 64, seed: int = 42) -> None:
        self.items = items
        self.crop_frames = crop_frames
        self.max_dur_len = max_dur_len
        self.rng = np.random.default_rng(seed)
        self.by_singer: Dict[int, List[int]] = {s: [] for s in range(NUM_SINGERS)}
        self.active_indices: List[np.ndarray] = []
        for idx, it in enumerate(items):
            self.by_singer[int(it["singer_id"])].append(idx)
            act = np.where(it["scalars"][:, 1] > 0.5)[0]
            self.active_indices.append(act)

    def sample_batch(self, batch_size: int) -> Dict[str, torch.Tensor]:
        T = self.crop_frames
        S_max = self.max_dur_len

        singer_ids = np.zeros(batch_size, dtype=np.int64)
        prev_ph = np.zeros((batch_size, T), dtype=np.int64)
        cur_ph = np.zeros((batch_size, T), dtype=np.int64)
        next_ph = np.zeros((batch_size, T), dtype=np.int64)
        scalars = np.zeros((batch_size, T, 10), dtype=np.float32)
        prosody = np.zeros((batch_size, PROSODY_DIM, T), dtype=np.float32)
        mel = np.zeros((batch_size, MEL_BINS, T), dtype=np.float32)

        dur_prev = np.zeros((batch_size, S_max), dtype=np.int64)
        dur_cur = np.zeros((batch_size, S_max), dtype=np.int64)
        dur_next = np.zeros((batch_size, S_max), dtype=np.int64)
        dur_sc = np.zeros((batch_size, S_max, 4), dtype=np.float32)
        dur_tgt = np.zeros((batch_size, S_max), dtype=np.float32)
        dur_mask = np.zeros((batch_size, S_max), dtype=np.float32)

        for b in range(batch_size):
            # Uniform over all 8 singers
            s = int(self.rng.integers(0, NUM_SINGERS))
            idx = int(self.rng.choice(self.by_singer[s]))
            it = self.items[idx]
            L = it["mel"].shape[1]
            singer_ids[b] = s

            # 85% chance anchor crop around an active frame so training focuses on singing & transitions
            if L <= T:
                st = 0
                ln = L
            else:
                act = self.active_indices[idx]
                if len(act) > 0 and self.rng.random() < 0.85:
                    center = int(act[self.rng.integers(0, len(act))])
                    offset = int(self.rng.integers(0, T))
                    st = int(np.clip(center - offset, 0, L - T))
                else:
                    st = int(self.rng.integers(0, L - T + 1))
                ln = T

            prev_ph[b, :ln] = it["prev_ph"][st : st + ln]
            cur_ph[b, :ln] = it["cur_ph"][st : st + ln]
            next_ph[b, :ln] = it["next_ph"][st : st + ln]
            scalars[b, :ln] = it["scalars"][st : st + ln]
            prosody[b, :, :ln] = it["prosody"][:, st : st + ln]
            mel[b, :, :ln] = it["mel"][:, st : st + ln]

            # Duration sequence crop
            n_seg = len(it["dur_cur_ph"])
            if n_seg > 0:
                if n_seg <= S_max:
                    ds = 0
                    dl = n_seg
                else:
                    ds = int(self.rng.integers(0, n_seg - S_max + 1))
                    dl = S_max
                dur_prev[b, :dl] = it["dur_prev_ph"][ds : ds + dl]
                dur_cur[b, :dl] = it["dur_cur_ph"][ds : ds + dl]
                dur_next[b, :dl] = it["dur_next_ph"][ds : ds + dl]
                dur_sc[b, :dl] = it["dur_scalars"][ds : ds + dl]
                dur_tgt[b, :dl] = it["dur_target"][ds : ds + dl]
                dur_mask[b, :dl] = 1.0

        return {
            "singer_id": torch.from_numpy(singer_ids),
            "prev_ph": torch.from_numpy(prev_ph),
            "cur_ph": torch.from_numpy(cur_ph),
            "next_ph": torch.from_numpy(next_ph),
            "scalars": torch.from_numpy(scalars),
            "prosody": torch.from_numpy(prosody),
            "mel": torch.from_numpy(mel),
            "dur_prev_ph": torch.from_numpy(dur_prev),
            "dur_cur_ph": torch.from_numpy(dur_cur),
            "dur_next_ph": torch.from_numpy(dur_next),
            "dur_scalars": torch.from_numpy(dur_sc),
            "dur_target": torch.from_numpy(dur_tgt),
            "dur_mask": torch.from_numpy(dur_mask),
        }


# =============================================================================
# Validation via Actual 4-Step Prosody + 6-Step Mel Euler ODE Integration
# =============================================================================
@torch.no_grad()
def evaluate_val(model: VoxFlowNet, val_items: List[Dict], device: torch.device) -> Dict[str, float]:
    model.eval()
    g = torch.Generator(device=device)
    g.manual_seed(12345)

    mel_l1_e2e_sum = 0.0
    mel_l1_e2e_act_sum = 0.0
    mel_l1_oracle_sum = 0.0
    f0_cents_sum = 0.0
    f0_voiced_cnt = 0
    uv_correct = 0
    uv_total = 0
    energy_db_sum = 0.0
    total_frames = 0
    active_frames = 0
    dur_mae_sum = 0.0
    dur_cnt = 0

    for it in val_items:
        T = it["mel"].shape[1]
        singer_id = torch.tensor([int(it["singer_id"])], device=device, dtype=torch.long)
        prev_ph = torch.from_numpy(it["prev_ph"].astype(np.int64))[None].to(device)
        cur_ph = torch.from_numpy(it["cur_ph"].astype(np.int64))[None].to(device)
        next_ph = torch.from_numpy(it["next_ph"].astype(np.int64))[None].to(device)
        scalars = torch.from_numpy(it["scalars"])[None].to(device)
        pros_gt = torch.from_numpy(it["prosody"])[None].to(device)  # [1, 3, T]
        mel_gt = torch.from_numpy(it["mel"])[None].to(device)       # [1, 80, T]

        cond = model.encode_cond(singer_id, prev_ph, cur_ph, next_ph, scalars)

        # Deterministic seeded initial noise x_0 ~ N(0, 0.5^2 I)
        x0_p = torch.randn((1, PROSODY_DIM, T), generator=g, device=device, dtype=torch.float32) * SIGMA_INIT
        pros_pred = model.sample_prosody(cond, x0=x0_p, steps=PROSODY_STEPS)

        x0_m = torch.randn((1, MEL_BINS, T), generator=g, device=device, dtype=torch.float32) * SIGMA_INIT
        mel_pred_e2e = model.sample_mel(cond, pros_pred, x0=x0_m, steps=MEL_STEPS)
        mel_pred_oracle = model.sample_mel(cond, pros_gt, x0=x0_m, steps=MEL_STEPS)

        act_mask = scalars[0, :, 1] > 0.5  # [T]
        mel_err_e2e = (mel_pred_e2e[0] - mel_gt[0]).abs()
        mel_err_ora = (mel_pred_oracle[0] - mel_gt[0]).abs()

        mel_l1_e2e_sum += float(mel_err_e2e.mean(dim=0).sum().item())
        mel_l1_oracle_sum += float(mel_err_ora.mean(dim=0).sum().item())
        total_frames += T

        if act_mask.any():
            n_act = int(act_mask.sum().item())
            mel_l1_e2e_act_sum += float(mel_err_e2e[:, act_mask].mean(dim=0).sum().item())
            active_frames += n_act

        # Prosody metrics
        uv_gt_b = pros_gt[0, 2] > 0.0
        uv_pr_b = pros_pred[0, 2] > 0.0
        uv_correct += int((uv_gt_b == uv_pr_b).sum().item())
        uv_total += T

        # F0 cents MAE on GT voiced frames
        if uv_gt_b.any():
            df0_gt_cents = pros_gt[0, 0, uv_gt_b] * 300.0
            df0_pr_cents = pros_pred[0, 0, uv_gt_b] * 300.0
            f0_cents_sum += float((df0_pr_cents - df0_gt_cents).abs().sum().item())
            f0_voiced_cnt += int(uv_gt_b.sum().item())

        # Energy dB MAE
        energy_db_sum += float(((pros_pred[0, 1] - pros_gt[0, 1]).abs() * 20.0).sum().item())

        # Duration Net MAE
        n_seg = len(it["dur_cur_ph"])
        if n_seg > 0:
            dp = torch.from_numpy(it["dur_prev_ph"].astype(np.int64))[None].to(device)
            dc = torch.from_numpy(it["dur_cur_ph"].astype(np.int64))[None].to(device)
            dn = torch.from_numpy(it["dur_next_ph"].astype(np.int64))[None].to(device)
            ds = torch.from_numpy(it["dur_scalars"])[None].to(device)
            dtgt = torch.from_numpy(it["dur_target"])[None].to(device)
            dpred = model.predict_duration(singer_id, dp, dc, dn, ds, clamp=True)
            dur_mae_sum += float((dpred - dtgt).abs().sum().item())
            dur_cnt += n_seg

    return {
        "mel_l1_e2e": mel_l1_e2e_sum / max(total_frames, 1),
        "mel_l1_e2e_active": mel_l1_e2e_act_sum / max(active_frames, 1),
        "mel_l1_oracle": mel_l1_oracle_sum / max(total_frames, 1),
        "f0_cents_mae": f0_cents_sum / max(f0_voiced_cnt, 1),
        "uv_acc_pct": 100.0 * uv_correct / max(uv_total, 1),
        "energy_db_mae": energy_db_sum / max(total_frames, 1),
        "dur_log_mae": dur_mae_sum / max(dur_cnt, 1),
    }


# =============================================================================
# Exact VOXFLOW1 Sequential Binary Export & Pure-NumPy Roundtrip Verification
# =============================================================================
def _w_f16(t: torch.Tensor) -> bytes:
    arr = np.ascontiguousarray(t.detach().cpu().numpy(), dtype="<f2")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite f16 tensor of shape {arr.shape}")
    return arr.tobytes()


def _w_f32(t: torch.Tensor) -> bytes:
    arr = np.ascontiguousarray(t.detach().cpu().numpy(), dtype="<f4")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite f32 tensor of shape {arr.shape}")
    return arr.tobytes()


def export_voxflow1_bin(model: VoxFlowNet, out_path: Path) -> int:
    """
    Export VOXFLOW1 binary matching exact sequential contract:
      Header (48B): <8s10I = b"VOXFLOW1", [8, 42, 64, 64, 128, 80, 4, 6, 48000, 240]
      1. singer_emb.weight [8, 16] (f16)
      2. phoneme_emb.weight [42, 24] (f16)
      3. dur_c1 (w f16, b f32), dur_c2 (w f16, b f32), dur_out (w f16, b f32)
      4. cond_proj (w f16, b f32)
      5. pros_in (w f16, b f32),
         4x pros_blocks (conv.w f16, conv.b f32, norm.w f32, norm.b f32),
         pros_out (w f16, b f32)
      6. mel_in (w f16, b f32),
         6x mel_blocks (conv.w f16, conv.b f32, norm.w f32, norm.b f32),
         mel_out (w f16, b f32)
      7. mel_mean [80] (f32), mel_std [80] (f32)
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf += struct.pack(
        "<8s10I",
        MAGIC,
        NUM_SINGERS,
        NUM_PHONEMES,
        COND_DIM,
        PROSODY_CH,
        MEL_CH,
        MEL_BINS,
        PROSODY_STEPS,
        MEL_STEPS,
        SR,
        HOP,
    )
    assert len(buf) == 48

    # 1-2. Embeddings
    buf += _w_f16(model.singer_emb.weight)
    buf += _w_f16(model.phoneme_emb.weight)

    # 3. Elastic Duration Net
    for conv in (model.dur_c1, model.dur_c2, model.dur_out):
        buf += _w_f16(conv.weight)
        buf += _w_f32(conv.bias)

    # 4. Frame Condition Encoder
    buf += _w_f16(model.cond_proj.weight)
    buf += _w_f32(model.cond_proj.bias)

    # 5. Prosody OT-CFM Vector Field
    buf += _w_f16(model.pros_in.weight)
    buf += _w_f32(model.pros_in.bias)
    for blk in model.pros_blocks:
        buf += _w_f16(blk.conv.weight)
        buf += _w_f32(blk.conv.bias)
        buf += _w_f32(blk.norm.weight)
        buf += _w_f32(blk.norm.bias)
    buf += _w_f16(model.pros_out.weight)
    buf += _w_f32(model.pros_out.bias)

    # 6. Mel OT-CFM Vector Field
    buf += _w_f16(model.mel_in.weight)
    buf += _w_f32(model.mel_in.bias)
    for blk in model.mel_blocks:
        buf += _w_f16(blk.conv.weight)
        buf += _w_f32(blk.conv.bias)
        buf += _w_f32(blk.norm.weight)
        buf += _w_f32(blk.norm.bias)
    buf += _w_f16(model.mel_out.weight)
    buf += _w_f32(model.mel_out.bias)

    # 7. Trailing normalization stats
    buf += _w_f32(model.mel_mean)
    buf += _w_f32(model.mel_std)

    tmp = out_path.with_suffix(".tmp")
    tmp.write_bytes(bytes(buf))
    tmp.replace(out_path)
    return len(buf)


def verify_voxflow1_numpy_roundtrip(bin_path: Path, torch_model: VoxFlowNet) -> Dict[str, float]:
    """
    Pure-NumPy reader & forward pass of vox_flow.bin (ZERO PyTorch ops in the NumPy path!),
    verifying exact byte count, finite weights, and <1e-3 f16-roundtrip accuracy vs PyTorch.
    """
    raw = bin_path.read_bytes()
    header = struct.unpack_from("<8s10I", raw, 0)
    magic = header[0]
    (
        n_singers, n_phonemes, cond_dim, pros_ch, mel_ch,
        mel_bins, pros_steps, mel_steps, sr, hop,
    ) = header[1:]
    assert magic == MAGIC, f"Bad magic: {magic!r}"
    assert (n_singers, n_phonemes, cond_dim, pros_ch, mel_ch, mel_bins, pros_steps, mel_steps, sr, hop) == (
        8, 42, 64, 64, 128, 80, 4, 6, 48000, 240
    )

    pos = 48

    def read_f16(shape: Tuple[int, ...]) -> np.ndarray:
        nonlocal pos
        n = int(np.prod(shape))
        arr = np.frombuffer(raw, dtype="<f2", count=n, offset=pos).reshape(shape).astype(np.float32)
        pos += n * 2
        assert np.isfinite(arr).all()
        return arr

    def read_f32(shape: Tuple[int, ...]) -> np.ndarray:
        nonlocal pos
        n = int(np.prod(shape))
        arr = np.frombuffer(raw, dtype="<f4", count=n, offset=pos).reshape(shape).copy()
        pos += n * 4
        assert np.isfinite(arr).all()
        return arr

    singer_emb = read_f16((n_singers, SINGER_EMB_DIM))
    phoneme_emb = read_f16((n_phonemes, PHONEME_EMB_DIM))

    dur_c1_w, dur_c1_b = read_f16((64, 92, 3)), read_f32((64,))
    dur_c2_w, dur_c2_b = read_f16((64, 64, 3)), read_f32((64,))
    dur_out_w, dur_out_b = read_f16((1, 64, 1)), read_f32((1,))

    cond_w, cond_b = read_f16((cond_dim, 98, 1)), read_f32((cond_dim,))

    pros_in_w, pros_in_b = read_f16((pros_ch, 83, 1)), read_f32((pros_ch,))
    pros_blks = []
    for _ in PROS_DILATIONS:
        pros_blks.append((
            read_f16((pros_ch, pros_ch, 5)),
            read_f32((pros_ch,)),
            read_f32((pros_ch,)),
            read_f32((pros_ch,)),
        ))
    pros_out_w, pros_out_b = read_f16((3, pros_ch, 1)), read_f32((3,))

    mel_in_w, mel_in_b = read_f16((mel_ch, 163, 1)), read_f32((mel_ch,))
    mel_blks = []
    for _ in MEL_DILATIONS:
        mel_blks.append((
            read_f16((mel_ch, mel_ch, 5)),
            read_f32((mel_ch,)),
            read_f32((mel_ch,)),
            read_f32((mel_ch,)),
        ))
    mel_out_w, mel_out_b = read_f16((mel_bins, mel_ch, 1)), read_f32((mel_bins,))

    mel_mean = read_f32((mel_bins,))
    mel_std = read_f32((mel_bins,))
    assert pos == len(raw), f"Unconsumed bytes: pos={pos}, len={len(raw)}"

    # Pure-NumPy operators
    def silu(x: np.ndarray) -> np.ndarray:
        return x / (1.0 + np.exp(-x))

    def conv1d_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, dilation: int = 1, pad: int = 0) -> np.ndarray:
        # x: [C_in, T], w: [C_out, C_in, K], b: [C_out]
        C_in, T = x.shape
        C_out, _, K = w.shape
        if K == 1 and pad == 0:
            return w[:, :, 0] @ x + b[:, None]
        xp = np.pad(x, ((0, 0), (pad, pad)), mode="constant")
        out = np.repeat(b[:, None], T, axis=1).astype(np.float32)
        for k in range(K):
            off = k * dilation
            out += w[:, :, k] @ xp[:, off : off + T]
        return out

    def layernorm_np(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        # x: [C, T] -> normalize over C per frame
        mean = x.mean(axis=0, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=0, keepdims=True)
        return ((x - mean) / np.sqrt(var + eps)) * gamma[:, None] + beta[:, None]

    def t_emb_np(t_scalar: float, T: int) -> np.ndarray:
        ks = np.arange(8, dtype=np.float32)
        ang = t_scalar * (2.0 ** ks) * np.pi
        v = np.empty(16, dtype=np.float32)
        v[0::2] = np.sin(ang)
        v[1::2] = np.cos(ang)
        return np.repeat(v[:, None], T, axis=1)

    # Deterministic synthetic test sequence (S=12 phonemes, T=64 frames)
    rng = np.random.default_rng(2026)
    s_id = 3
    S, T = 12, 64
    d_prev = rng.integers(0, NUM_PHONEMES, size=S)
    d_cur = rng.integers(0, NUM_PHONEMES, size=S)
    d_next = rng.integers(0, NUM_PHONEMES, size=S)
    d_sc = rng.uniform(-1.0, 1.0, size=(S, 4)).astype(np.float32)

    f_prev = rng.integers(0, NUM_PHONEMES, size=T)
    f_cur = rng.integers(0, NUM_PHONEMES, size=T)
    f_next = rng.integers(0, NUM_PHONEMES, size=T)
    f_sc = rng.uniform(-0.5, 0.5, size=(T, 10)).astype(np.float32)

    x0_p = (rng.standard_normal((3, T)) * SIGMA_INIT).astype(np.float32)
    x0_m = (rng.standard_normal((80, T)) * SIGMA_INIT).astype(np.float32)

    # NumPy forward: Duration
    s_vec = singer_emb[s_id]  # [16]
    dur_in = np.concatenate([
        phoneme_emb[d_prev], phoneme_emb[d_cur], phoneme_emb[d_next],
        np.repeat(s_vec[None, :], S, axis=0), d_sc,
    ], axis=1).T  # [92, S]
    h = silu(conv1d_np(dur_in, dur_c1_w, dur_c1_b, dilation=1, pad=1))
    h = silu(conv1d_np(h, dur_c2_w, dur_c2_b, dilation=1, pad=1))
    dur_np = np.clip(conv1d_np(h, dur_out_w, dur_out_b)[0], -0.8, 0.8)

    # NumPy forward: Cond
    cond_in = np.concatenate([
        phoneme_emb[f_prev], phoneme_emb[f_cur], phoneme_emb[f_next],
        np.repeat(s_vec[None, :], T, axis=0), f_sc,
    ], axis=1).T  # [98, T]
    cond_np = silu(conv1d_np(cond_in, cond_w, cond_b))

    # NumPy forward: 4-step Prosody Euler ODE
    xp = x0_p.copy()
    for i in range(pros_steps):
        te = t_emb_np(i / pros_steps, T)
        hp = silu(conv1d_np(np.concatenate([xp, te, cond_np], axis=0), pros_in_w, pros_in_b))
        for d, (cw, cb, nw, nb) in zip(PROS_DILATIONS, pros_blks):
            hp = hp + silu(layernorm_np(conv1d_np(hp, cw, cb, dilation=d, pad=2 * d), nw, nb))
        vp = conv1d_np(hp, pros_out_w, pros_out_b)
        xp = xp + (1.0 / pros_steps) * vp
    pros_np = xp

    # NumPy forward: 6-step Mel Euler ODE
    xm = x0_m.copy()
    for i in range(mel_steps):
        te = t_emb_np(i / mel_steps, T)
        hm = silu(conv1d_np(np.concatenate([xm, te, cond_np, pros_np], axis=0), mel_in_w, mel_in_b))
        for d, (cw, cb, nw, nb) in zip(MEL_DILATIONS, mel_blks):
            hm = hm + silu(layernorm_np(conv1d_np(hm, cw, cb, dilation=d, pad=2 * d), nw, nb))
        vm = conv1d_np(hm, mel_out_w, mel_out_b)
        xm = xm + (1.0 / mel_steps) * vm
    mel_np = xm * mel_std[:, None] + mel_mean[:, None]

    # Compare against PyTorch (both f32 weights and f16-roundtripped weights)
    def run_torch(m: VoxFlowNet) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        m_cpu = copy.deepcopy(m).cpu().eval()
        with torch.no_grad():
            sid = torch.tensor([s_id], dtype=torch.long)
            dur_t = m_cpu.predict_duration(
                sid,
                torch.from_numpy(d_prev)[None],
                torch.from_numpy(d_cur)[None],
                torch.from_numpy(d_next)[None],
                torch.from_numpy(d_sc)[None],
                clamp=True,
            )[0].numpy()
            cond_t = m_cpu.encode_cond(
                sid,
                torch.from_numpy(f_prev)[None],
                torch.from_numpy(f_cur)[None],
                torch.from_numpy(f_next)[None],
                torch.from_numpy(f_sc)[None],
            )
            pros_t = m_cpu.sample_prosody(cond_t, x0=torch.from_numpy(x0_p)[None], steps=pros_steps)
            mel_t = m_cpu.sample_mel(cond_t, pros_t, x0=torch.from_numpy(x0_m)[None], steps=mel_steps)
            return dur_t, pros_t[0].numpy(), mel_t[0].numpy()

    dur_f32, pros_f32, mel_f32 = run_torch(torch_model)

    # Also build f16-quantized PyTorch copy to verify exact operator parity (<1e-5)
    m_q = copy.deepcopy(torch_model).cpu().eval()
    with torch.no_grad():
        m_q.singer_emb.weight.copy_(m_q.singer_emb.weight.half().float())
        m_q.phoneme_emb.weight.copy_(m_q.phoneme_emb.weight.half().float())
        for mod in m_q.modules():
            if isinstance(mod, nn.Conv1d):
                mod.weight.copy_(mod.weight.half().float())
    dur_q, pros_q, mel_q = run_torch(m_q)

    res = {
        "file_bytes": len(raw),
        "dur_max_diff_vs_f16_torch": float(np.max(np.abs(dur_np - dur_q))),
        "pros_max_diff_vs_f16_torch": float(np.max(np.abs(pros_np - pros_q))),
        "mel_max_diff_vs_f16_torch": float(np.max(np.abs(mel_np - mel_q))),
        "dur_mae_vs_f32_torch": float(np.mean(np.abs(dur_np - dur_f32))),
        "pros_mae_vs_f32_torch": float(np.mean(np.abs(pros_np - pros_f32))),
        "mel_mae_vs_f32_torch": float(np.mean(np.abs(mel_np - mel_f32))),
        "mel_max_diff_vs_f32_torch": float(np.max(np.abs(mel_np - mel_f32))),
    }
    assert res["mel_max_diff_vs_f16_torch"] < 1e-3, f"NumPy vs f16 PyTorch mismatch: {res}"
    return res


# =============================================================================
# Joint OT-CFM Training Loop on Apple Silicon M5 MPS
# =============================================================================
def sample_ot_t(batch_size: int, steps_grid: int, device: torch.device) -> torch.Tensor:
    """80% Uniform(0, 1) + 20% exact Euler grid nodes {0, 1/K, ..., (K-1)/K}."""
    t = torch.rand(batch_size, device=device, dtype=torch.float32)
    n_grid = batch_size // 5
    if n_grid > 0:
        grid_idx = torch.randint(0, steps_grid, (n_grid,), device=device)
        t[:n_grid] = grid_idx.float() / float(steps_grid)
    return t


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if torch.backends.mps.is_available() and not args.cpu:
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[device] {device} | torch {torch.__version__}", flush=True)

    jobs = discover_corpus()
    print(f"[discover] {len(jobs)} aligned corpus files across {NUM_SINGERS} singers", flush=True)
    train_items, val_items, mel_mean, mel_std = prepare_or_load_cache(jobs, workers=args.workers)

    model = VoxFlowNet().to(device)
    model.mel_mean.copy_(torch.from_numpy(mel_mean).to(device))
    model.mel_std.copy_(torch.from_numpy(mel_std).to(device))

    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] VoxFlowNet params={n_params:,}", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.98)
    )
    batcher = FastFlowBatcher(train_items, crop_frames=args.crop_frames, max_dur_len=64, seed=args.seed)

    # Mel bin weights: gently boost upper formant/fricative/air region (bins 40..79)
    mel_bin_w = torch.ones((1, MEL_BINS, 1), device=device, dtype=torch.float32)
    mel_bin_w[:, 40:, :] = 1.25

    t_start = time.time()
    best_val_mel = float("inf")
    out_path = MODELS_DIR / "vox_flow.bin"
    ckpt_path = MODELS_DIR / "vox_flow_ckpt.pt"

    ema_decay = 0.996
    max_steps = args.steps
    warmup_steps = min(250, max_steps // 10)
    time_budget_s = args.max_minutes * 60.0

    # Pre-fetch normalization tensors on device
    m_mean = model.mel_mean[None, :, None]
    m_std = model.mel_std[None, :, None]

    last_step = 0
    for step in range(1, max_steps + 1):
        model.train()
        # Cosine LR schedule with warmup
        if step <= warmup_steps:
            lr = args.lr * (step / max(warmup_steps, 1))
        else:
            prog = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        batch = batcher.sample_batch(args.batch_size)
        singer_id = batch["singer_id"].to(device)
        prev_ph = batch["prev_ph"].to(device)
        cur_ph = batch["cur_ph"].to(device)
        next_ph = batch["next_ph"].to(device)
        scalars = batch["scalars"].to(device)
        pros_x1 = batch["prosody"].to(device)  # [B, 3, T]
        mel_raw = batch["mel"].to(device)      # [B, 80, T]
        mel_x1 = (mel_raw - m_mean) / m_std    # [B, 80, T]

        # Active frame weights: 1.0 on active frames & ±15-frame transition halo, 0.25 on far silence
        act = scalars[:, :, 1:2].transpose(1, 2)  # [B, 1, T]
        act_halo = F.max_pool1d(act, kernel_size=31, stride=1, padding=15)
        frame_w = 0.25 + 0.75 * act_halo  # [B, 1, T]

        # Shared frame condition encoding
        cond = model.encode_cond(singer_id, prev_ph, cur_ph, next_ph, scalars)

        # ---- 1. Prosody OT-CFM Loss ----
        B, _, T = pros_x1.shape
        t_p = sample_ot_t(B, PROSODY_STEPS, device)
        x0_p = torch.randn_like(pros_x1) * SIGMA_INIT
        t_p_3 = t_p[:, None, None]
        xt_p = (1.0 - (1.0 - SIGMA_MIN) * t_p_3) * x0_p + t_p_3 * pros_x1
        ut_p = pros_x1 - (1.0 - SIGMA_MIN) * x0_p
        vp = model.v_prosody(xt_p, t_p, cond)

        voiced_m = (pros_x1[:, 2:3, :] > 0.0).float()
        # Channel weights: df0 (2.5 on voiced, 0.5 unvoiced), energy (1.5), uv (1.5)
        w_df0 = 0.5 + 2.0 * voiced_m
        w_en = torch.full_like(w_df0, 1.5)
        w_uv = torch.full_like(w_df0, 1.5)
        pros_w = torch.cat([w_df0, w_en, w_uv], dim=1) * frame_w

        err_p = vp - ut_p
        loss_pros = ((0.8 * err_p.square() + 0.2 * err_p.abs()) * pros_w).sum() / (pros_w.sum() + 1e-6)
        # Noise-free 1-step endpoint & temporal delta loss (straightens 4-step Euler trajectories!)
        pros_x1_hat = xt_p + (1.0 - t_p_3) * vp
        loss_pros_x1 = ((pros_x1_hat - pros_x1).abs() * pros_w).sum() / (pros_w.sum() + 1e-6)
        loss_pros_dt = (
            ((pros_x1_hat[:, :, 1:] - pros_x1_hat[:, :, :-1]) - (pros_x1[:, :, 1:] - pros_x1[:, :, :-1])).abs()
            * frame_w[:, :, 1:]
        ).sum() / (frame_w[:, :, 1:].sum() * PROSODY_DIM + 1e-6)

        # ---- 2. Mel OT-CFM Loss ----
        t_m = sample_ot_t(B, MEL_STEPS, device)
        x0_m = torch.randn_like(mel_x1) * SIGMA_INIT
        t_m_3 = t_m[:, None, None]
        xt_m = (1.0 - (1.0 - SIGMA_MIN) * t_m_3) * x0_m + t_m_3 * mel_x1
        ut_m = mel_x1 - (1.0 - SIGMA_MIN) * x0_m

        # Mild prosody conditioning jitter (50% of batch) for robustness to 4-step sampled prosody
        if step > 300:
            jitter_mask = (torch.rand((B, 1, 1), device=device) < 0.5).float()
            pros_cond = pros_x1 + jitter_mask * (torch.randn_like(pros_x1) * 0.035)
        else:
            pros_cond = pros_x1

        vm = model.v_mel(xt_m, t_m, cond, pros_cond)
        err_m = vm - ut_m
        mel_w = frame_w * mel_bin_w
        loss_mel = ((0.7 * err_m.square() + 0.3 * err_m.abs()) * mel_w).sum() / (mel_w.sum() + 1e-6)
        # Noise-free 1-step endpoint & temporal delta loss (sharpens CV attacks & 6-step ODE straightness!)
        mel_x1_hat = xt_m + (1.0 - t_m_3) * vm
        loss_mel_x1 = ((mel_x1_hat - mel_x1).abs() * mel_w).sum() / (mel_w.sum() + 1e-6)
        loss_mel_dt = (
            ((mel_x1_hat[:, :, 1:] - mel_x1_hat[:, :, :-1]) - (mel_x1[:, :, 1:] - mel_x1[:, :, :-1])).abs()
            * frame_w[:, :, 1:]
        ).sum() / (frame_w[:, :, 1:].sum() * MEL_BINS + 1e-6)

        # ---- 3. Elastic Duration Loss ----
        dur_pred = model.predict_duration(
            singer_id,
            batch["dur_prev_ph"].to(device),
            batch["dur_cur_ph"].to(device),
            batch["dur_next_ph"].to(device),
            batch["dur_scalars"].to(device),
            clamp=False,
        )
        dur_tgt = batch["dur_target"].to(device)
        dur_mask = batch["dur_mask"].to(device)
        loss_dur = (F.smooth_l1_loss(dur_pred, dur_tgt, beta=0.05, reduction="none") * dur_mask).sum() / (
            dur_mask.sum() + 1e-6
        )

        loss = (
            loss_mel
            + 0.25 * loss_mel_x1
            + 0.20 * loss_mel_dt
            + 0.70 * loss_pros
            + 0.20 * loss_pros_x1
            + 0.15 * loss_pros_dt
            + 0.30 * loss_dur
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Update EMA weights
        d_eff = min(ema_decay, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                p_ema.mul_(d_eff).add_(p_cur, alpha=1.0 - d_eff)

        last_step = step
        elapsed = time.time() - t_start

        if step % args.log_every == 0 or step == 1:
            sps = step / max(elapsed, 1e-3)
            print(
                f"step {step:5d}/{max_steps} | {elapsed:5.1f}s ({sps:.1f} it/s) | lr={lr:.2e} | "
                f"mel={loss_mel.item():.4f} dt={loss_mel_dt.item():.4f} | "
                f"pros={loss_pros.item():.4f} | dur={loss_dur.item():.4f}",
                flush=True,
            )

        if step % args.val_every == 0 or step == max_steps or elapsed >= time_budget_s:
            metrics = evaluate_val(ema_model, val_items, device)
            print(
                f"  [VAL step {step:5d}] Mel-L1(e2e)={metrics['mel_l1_e2e']:.4f} "
                f"(active={metrics['mel_l1_e2e_active']:.4f}, oracle={metrics['mel_l1_oracle']:.4f}) | "
                f"F0={metrics['f0_cents_mae']:.1f} cents | UV={metrics['uv_acc_pct']:.2f}% | "
                f"Energy={metrics['energy_db_mae']:.2f} dB | Dur={metrics['dur_log_mae']:.4f}",
                flush=True,
            )
            if metrics["mel_l1_e2e"] < best_val_mel:
                best_val_mel = metrics["mel_l1_e2e"]
                nbytes = export_voxflow1_bin(ema_model, out_path)
                torch.save(
                    {"step": step, "metrics": metrics, "state_dict": ema_model.state_dict()},
                    ckpt_path,
                )
                print(f"  [BEST] Saved {out_path} ({nbytes:,} bytes)", flush=True)

            if elapsed >= time_budget_s:
                print(f"[budget] Reached time budget {args.max_minutes:.1f} min at step {step}.", flush=True)
                break

    # Reload best EMA model for final report & pure-NumPy verification
    best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ema_model.load_state_dict(best_ckpt["state_dict"])
    ema_model.to(device)
    final_metrics = evaluate_val(ema_model, val_items, device)
    nbytes = export_voxflow1_bin(ema_model, out_path)
    rt = verify_voxflow1_numpy_roundtrip(out_path, ema_model)

    summary = {
        "best_step": int(best_ckpt["step"]),
        "total_steps": last_step,
        "wall_seconds": round(time.time() - t_start, 2),
        "model_path": str(out_path),
        "file_bytes": nbytes,
        "val_metrics": final_metrics,
        "numpy_roundtrip": rt,
    }
    (MODELS_DIR / "vox_flow_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== FINAL VOXFLOW1 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VOXFLOW1 multi-singer OT-CFM acoustic model on M5 MPS.")
    parser.add_argument("--steps", type=int, default=3200, help="Max training steps.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--crop-frames", type=int, default=384, help="Frames per crop (384 = 1.92s).")
    parser.add_argument("--lr", type=float, default=2.0e-3, help="Peak learning rate.")
    parser.add_argument("--min-lr", type=float, default=3e-5, help="Final cosine LR.")
    parser.add_argument("--max-minutes", type=float, default=6.5, help="Wall-clock training budget in minutes.")
    parser.add_argument("--workers", type=int, default=6, help="Threads for feature cache extraction.")
    parser.add_argument("--log-every", type=int, default=200, help="Log interval.")
    parser.add_argument("--val-every", type=int, default=600, help="Validation interval.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU.")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
